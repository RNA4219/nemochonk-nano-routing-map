#!/usr/bin/env python3
"""Model-free composite MoE expert pruning map generator & offline 9-subset analyzer (100% CPU NumPy).

Implements Section 6 & Section 7 of the overnight pruning specification:
  - Converts Frequency (freq), Weighted Output Norm (REAP-style), and Runner-Up Substitution Error
    (RAZOR-style `latent_proxy`) into per-(layer, phase, domain) percentiles (higher = keep).
  - Treats 0 hits and low conditional support (`< min_support`, default 32) as UNKNOWN/ABSTAIN
    (never promotes zero ties to high rank).
  - Protects any expert in the top 10% (`>= protect_top_percentile`) of ANY valid metric in ANY
    protected `(phase, domain)` bucket, recording explicit protection reasons.
  - Prioritizes unanimous bottom-25% candidates with no missing required buckets, separating disputed
    and low-support experts into dedicated lists.
  - Uses exact signed Gram incremental risk `F_ii + 2 * sum_{j in D} F_ij` (position-normalized,
    sign-preserving, explicitly labeled `signed_gram_no_renorm_proxy`) to pick lowest worst-bucket
    marginal risk within each priority tier.
  - Honors budget-unreached contract: never force-drops protected or unverified boundary candidates;
    reports `BUDGET_UNREACHED`, achievable slots, unreached reason, and boundary candidates.
  - Runs offline 9-element subset indexing from `sets/*.npy` (`cooccurrence_9subset_heuristic`, NOT
    claiming full Shapley attribution) with automatic low-discriminability warning.
  - Provides paired bootstrap one-sided 95% CI + Holm multiplicity test for Section 7 non-inferiority.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from overnight_collector import BucketStats, EXPECTED_EXPERTS
from overnight_store import atomic_write_json, atomic_write_text, load_snapshot

MAP_ALGO_VERSION = "nemochonk-composite-pruner/v1"
EXPERT_BYTES_PER_LAYER = 4096 * 384 + 4096 * 24 + 768 * 2048 + 768 * 128


@dataclass
class PruningPolicy:
    """Fixed, JSON-serializable pruning policy (persisted prior to candidate comparison)."""

    min_support: int = 32
    protect_top_percentile: float = 0.90
    unanimous_drop_percentile: float = 0.25
    disputed_spread_threshold: float = 0.35
    min_layer_keep: int = 128
    hard_min_layer_keep: int = 10
    prefill_phase_weight: float = 0.5
    decode_phase_weight: float = 0.5
    protected_buckets: list[str] | None = None
    required_buckets: list[str] | None = None
    protect_basis: str = "any_metric"  # "any_metric" (strict default) or "composite_mean" (same-budget)
    allow_tier2_consensus: bool = True
    allow_tier3_composite_rank: bool = False
    subset9_min_shared_ratio: float = 0.05
    subset9_min_support: int = 32

    def validate(self) -> None:
        if self.hard_min_layer_keep < 10:
            raise ValueError("hard_min_layer_keep must be >= 10 (top-k)")
        if self.min_layer_keep < self.hard_min_layer_keep:
            raise ValueError("min_layer_keep must be >= hard_min_layer_keep")
        if not (0.0 < self.unanimous_drop_percentile < self.protect_top_percentile <= 1.0):
            raise ValueError("Invalid percentile thresholds")
        if self.protect_basis not in ("any_metric", "composite_mean"):
            raise ValueError(f"Invalid protect_basis: {self.protect_basis!r}")

    @classmethod
    def from_json(cls, path: Path) -> "PruningPolicy":
        raw = json.loads(path.read_text(encoding="utf-8"))
        p = cls(**raw)
        p.validate()
        return p


def _average_rank_percentiles(values: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Convert 1D metric values on `valid_mask` into average-rank percentiles in [0, 1].

    Invalid entries (0 hits or low support) become NaN so zero ties are NEVER ranked high.
    If only 1 valid entry exists, returns 0.5 (neutral).
    """
    out = np.full(values.shape, np.nan, dtype=np.float64)
    idx = np.flatnonzero(valid_mask)
    n = len(idx)
    if n == 0:
        return out
    if n == 1:
        out[idx[0]] = 0.5
        return out
    vals = values[idx]
    order = np.argsort(vals, kind="mergesort")
    sorted_vals = vals[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1)
        ranks[i:j] = avg_r / float(n - 1)
        i = j
    out[idx[order]] = ranks
    return out


def _safe_corr(a: np.ndarray, b: np.ndarray) -> dict[str, float | int]:
    m = np.isfinite(a) & np.isfinite(b)
    n = int(m.sum())
    if n < 3:
        return {"n": n, "pearson_r": float("nan"), "spearman_r": float("nan")}
    av, bv = a[m], b[m]
    if av.std() == 0.0 or bv.std() == 0.0:
        return {"n": n, "pearson_r": 0.0, "spearman_r": 0.0}
    pr = float(np.corrcoef(av, bv)[0, 1])
    ra = _average_rank_percentiles(av, np.ones(n, dtype=bool))
    rb = _average_rank_percentiles(bv, np.ones(n, dtype=bool))
    sr = float(np.corrcoef(ra, rb)[0, 1]) if (ra.std() > 0 and rb.std() > 0) else 0.0
    return {"n": n, "pearson_r": round(pr, 4), "spearman_r": round(sr, 4)}


def analyze_9subsets_offline(
    run_dir: Path,
    completed_units: dict[str, dict[str, Any]],
    num_layers: int,
    num_experts: int = EXPECTED_EXPERTS,
    max_positions_per_layer: int | None = None,
) -> dict[str, Any]:
    """Offline 9-element subset indexing from saved sorted uint16 top-10 ID sets.

    Explicitly labeled `cooccurrence_9subset_heuristic` (NOT full Shapley attribution SHAPE).
    For each layer:
      - Counts unique 10-sets and 9-subsets (10 per position).
      - A 9-subset shared by >= 2 distinct 10-sets indicates alternative 10th-expert substitutions.
      - Emits an explicit low-discriminability warning if nearly all 10-sets are unique.
    """
    set_files: list[Path] = []
    for uid, umeta in sorted(completed_units.items()):
        rel = umeta.get("sets_npy_rel")
        if rel and (run_dir / rel).exists():
            set_files.append(run_dir / rel)

    if not set_files:
        return {
            "method": "cooccurrence_9subset_heuristic",
            "is_full_shape_attribution": False,
            "available": False,
            "reason": "no sets/*.npy files found",
        }

    # Stream layer by layer to stay memory-light on CPU
    arrays = [np.load(p, mmap_mode="r", allow_pickle=False) for p in set_files]
    total_pos = sum(int(a.shape[0]) for a in arrays)
    if total_pos == 0:
        return {"method": "cooccurrence_9subset_heuristic", "is_full_shape_attribution": False, "available": False}

    # Per-layer summary and per-expert 9-subset substitutability support
    shared_matches = np.zeros((num_layers, num_experts), dtype=np.int64)
    subset_support = np.zeros((num_layers, num_experts), dtype=np.int64)
    layer_reports = []
    unique_ratios = []

    for l in range(num_layers):
        chunks_l = []
        seen_pos = 0
        for a in arrays:
            rows = np.asarray(a[:, l, :], dtype=np.uint16)
            if max_positions_per_layer is not None and seen_pos + len(rows) > max_positions_per_layer:
                rows = rows[: max(0, max_positions_per_layer - seen_pos)]
            if len(rows) == 0:
                continue
            chunks_l.append(rows)
            seen_pos += len(rows)
            if max_positions_per_layer is not None and seen_pos >= max_positions_per_layer:
                break
        if not chunks_l:
            continue
        mat = np.ascontiguousarray(np.concatenate(chunks_l, axis=0), dtype=np.uint16)  # [N, 10]
        # Vectorized unique 10-sets via fixed-width void view (20 bytes per row)
        row_void = mat.view(np.dtype((np.void, mat.shape[1] * 2))).ravel()
        uniq_v, uniq_idx, set10_cnts = np.unique(row_void, return_index=True, return_counts=True)
        uniq_ids = mat[uniq_idx]  # [U, 10] uint16
        n_u = len(uniq_ids)

        # Build all 10 * U 9-element subsets vectorized: shape [U, 10, 9] -> [10*U, 9]
        sub9_list = []
        dropped_eid_list = []
        occ_cnt_list = []
        cols = np.arange(10)
        for drop_pos in range(10):
            keep_cols = cols[cols != drop_pos]
            sub9_list.append(uniq_ids[:, keep_cols])
            dropped_eid_list.append(uniq_ids[:, drop_pos])
            occ_cnt_list.append(set10_cnts)
        all_sub9 = np.ascontiguousarray(np.concatenate(sub9_list, axis=0), dtype=np.uint16)  # [10*U, 9]
        all_eids = np.concatenate(dropped_eid_list, axis=0).astype(np.int64)
        all_cnts = np.concatenate(occ_cnt_list, axis=0).astype(np.int64)

        sub9_void = all_sub9.view(np.dtype((np.void, 18))).ravel()
        order = np.argsort(sub9_void, kind="mergesort")
        s_void = sub9_void[order]
        s_eids = all_eids[order]
        s_cnts = all_cnts[order]

        # Run-length boundaries where adjacent 9-subsets differ
        n_total_sub9 = len(s_void)
        diff_mask = np.empty(n_total_sub9 + 1, dtype=bool)
        diff_mask[0] = True
        diff_mask[-1] = True
        if n_total_sub9 > 1:
            diff_mask[1:-1] = s_void[1:] != s_void[:-1]
        bounds = np.flatnonzero(diff_mask)
        group_sizes = bounds[1:] - bounds[:-1]
        n_unique_sub9 = len(group_sizes)
        shared_groups = np.flatnonzero(group_sizes >= 2)
        shared_sub9_count = int(len(shared_groups))

        for g_idx in shared_groups:
            a_i = int(bounds[g_idx])
            b_i = int(bounds[g_idx + 1])
            g_eids = s_eids[a_i:b_i]
            g_cnts = s_cnts[a_i:b_i]
            tot_c = int(g_cnts.sum())
            deg = (b_i - a_i) - 1
            for eid_val, c_val in zip(g_eids, g_cnts):
                shared_matches[l, eid_val] += tot_c - int(c_val)
                subset_support[l, eid_val] += deg

        uniq_ratio = n_u / float(max(seen_pos, 1))
        shared_ratio = shared_sub9_count / float(max(n_unique_sub9, 1))
        unique_ratios.append(uniq_ratio)
        layer_reports.append({
            "layer_axis": l,
            "positions_indexed": seen_pos,
            "unique_10sets": int(n_u),
            "unique_10set_ratio": round(uniq_ratio, 5),
            "unique_9subsets": int(n_unique_sub9),
            "shared_9subsets_with_alternatives": shared_sub9_count,
            "shared_9subset_ratio": round(shared_ratio, 5),
        })

    mean_uniq = float(np.mean(unique_ratios))
    mean_shared = float(np.mean([r["shared_9subset_ratio"] for r in layer_reports]))
    low_disc = mean_uniq > 0.95 or mean_shared < 0.02
    warning_msg = (
        f"Low 9-subset discriminability: mean unique 10-set ratio={mean_uniq:.4f}, "
        f"shared 9-subset ratio={mean_shared:.4f}. Not reliable as primary pruning signal."
        if low_disc
        else None
    )

    return {
        "method": "cooccurrence_9subset_heuristic",
        "is_full_shape_attribution": False,
        "available": True,
        "positions_indexed_per_layer": layer_reports[0]["positions_indexed"],
        "mean_unique_10set_ratio": round(mean_uniq, 5),
        "mean_shared_9subset_ratio": round(mean_shared, 5),
        "low_discriminability_warning": warning_msg,
        "layer_summaries": layer_reports,
        # Internal arrays kept separate when serializing JSON
        "_shared_matches": shared_matches,
        "_subset_support": subset_support,
    }


def compute_bucket_metrics(
    buckets: dict[tuple[str, str], BucketStats],
    policy: PruningPolicy,
) -> dict[str, Any]:
    """Compute raw metric values, denominators, valid masks, and percentiles per (phase, domain)."""
    per_bucket: dict[str, dict[str, Any]] = {}
    sample_b = next(iter(buckets.values()))
    nl, ne = sample_b.num_layers, sample_b.num_experts

    for (phase, domain), b in sorted(buckets.items()):
        bkey = f"{phase}:{domain}"
        n_pos = float(b.positions)
        if n_pos <= 0:
            continue

        # 1. Frequency / normalized weight share
        freq_val = b.hits.astype(np.float64) / (10.0 * n_pos)
        weight_val = b.weight_sum / (3.16 * n_pos)
        valid_freq = b.hits > 0

        # 2. REAP-style weighted L2 contribution per position (and mean per hit)
        reap_val = b.norm_sum / n_pos
        valid_reap = b.hits > 0

        # 3. RAZOR-style RMS leave-one-out substitution error (latent_proxy, 768-dim)
        valid_razor = b.razor_obs_count >= policy.min_support
        razor_rms = np.full((nl, ne), np.nan, dtype=np.float64)
        razor_rms[valid_razor] = np.sqrt(
            np.maximum(b.razor_sq_err_sum[valid_razor], 0.0) / b.razor_obs_count[valid_razor]
        )

        # Per-layer percentiles in [0, 1] (higher = more important = keep)
        pct_freq = np.full((nl, ne), np.nan, dtype=np.float64)
        pct_reap = np.full((nl, ne), np.nan, dtype=np.float64)
        pct_razor = np.full((nl, ne), np.nan, dtype=np.float64)
        for l in range(nl):
            pct_freq[l] = _average_rank_percentiles(freq_val[l], valid_freq[l])
            pct_reap[l] = _average_rank_percentiles(reap_val[l], valid_reap[l])
            pct_razor[l] = _average_rank_percentiles(razor_rms[l], valid_razor[l])

        # Normalized signed Gram F = gram_sum / N_b (for HOPE-style marginal set risk)
        gram_norm = b.gram_sum / n_pos

        per_bucket[bkey] = {
            "phase": phase,
            "domain": domain,
            "positions": int(b.positions),
            "denominators": {
                "freq": int(b.positions) * 10,
                "reap": int(b.positions),
                "razor_min_support": int(policy.min_support),
                "gram_norm": int(b.positions),
            },
            "hits": b.hits,
            "razor_obs_count": b.razor_obs_count,
            "raw": {"freq": freq_val, "weight": weight_val, "reap": reap_val, "razor_latent_proxy": razor_rms},
            "valid": {"freq": valid_freq, "reap": valid_reap, "razor_latent_proxy": valid_razor},
            "pct": {"freq": pct_freq, "reap": pct_reap, "razor_latent_proxy": pct_razor},
            "gram_norm": gram_norm,
            "correlations": {
                "freq_vs_reap": _safe_corr(pct_freq.ravel(), pct_reap.ravel()),
                "freq_vs_razor": _safe_corr(pct_freq.ravel(), pct_razor.ravel()),
                "reap_vs_razor": _safe_corr(pct_reap.ravel(), pct_razor.ravel()),
            },
        }
    return per_bucket


def _blended_phase_domain_score(
    per_bucket: dict[str, dict[str, Any]],
    metric_key: str,
    policy: PruningPolicy,
    use_raw: bool = True,
) -> np.ndarray:
    """Domain-balanced prefill + decode blend reproducing existing hybrid score (skips missing buckets)."""
    pf_mats = []
    dc_mats = []
    for bkey, bd in sorted(per_bucket.items()):
        mat = bd["raw"][metric_key] if use_raw else bd["pct"][metric_key]
        # Replace NaN with 0 only for single-metric raw ranking fallback (composite keeps NaN explicit!)
        clean = np.where(np.isfinite(mat), mat, 0.0)
        if bd["phase"] == "prefill":
            pf_mats.append(clean)
        elif bd["phase"] == "decode":
            dc_mats.append(clean)
    if pf_mats and dc_mats:
        return policy.prefill_phase_weight * np.mean(pf_mats, axis=0) + policy.decode_phase_weight * np.mean(dc_mats, axis=0)
    if pf_mats:
        return np.mean(pf_mats, axis=0)
    return np.mean(dc_mats, axis=0)


def _make_simple_map(
    name: str,
    strategy: str,
    scores: np.ndarray,
    layer_ids: list[int],
    avg_keep: int,
    uniform: bool,
    min_layer_keep: int,
    abstain_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    nl, ne = scores.shape
    total_keep = nl * avg_keep
    mask = np.zeros((nl, ne), dtype=bool)
    if uniform:
        for l in range(nl):
            s = scores[l].copy()
            if abstain_mask is not None:
                # Keep abstained experts protected over low-scored known experts
                s = np.where(abstain_mask[l], np.inf, s)
            order = np.argsort(-s, kind="stable")
            mask[l, order[:avg_keep]] = True
        status = "REACHED"
        unreached_reason = None
    else:
        # Respect min_layer_keep and optional abstain protection
        protected = np.zeros((nl, ne), dtype=bool)
        if abstain_mask is not None:
            protected |= abstain_mask
        for l in range(nl):
            order = np.argsort(-scores[l], kind="stable")
            mask[l, order[:min_layer_keep]] = True
        mask |= protected
        rem = total_keep - int(mask.sum())
        if rem < 0:
            # Too many protected/abstained slots; keep them all without force-dropping
            status = "BUDGET_UNREACHED"
            unreached_reason = f"protected/abstained + min_layer_keep slots ({int(mask.sum())}) exceed target {total_keep}"
        else:
            if rem > 0:
                cand_scores = np.where(mask, -np.inf, scores)
                flat_order = np.argsort(-cand_scores.ravel(), kind="stable")
                mask.ravel()[flat_order[:rem]] = True
            status = "REACHED" if int(mask.sum()) == total_keep else "BUDGET_UNREACHED"
            unreached_reason = None if status == "REACHED" else "insufficient eligible experts"

    kept_total = int(mask.sum())
    dropped_total = nl * ne - kept_total
    return {
        "schema": "nemochonk-pruning-map/v3",
        "algo_version": MAP_ALGO_VERSION,
        "name": name,
        "strategy": strategy,
        "target_avg_keep": avg_keep,
        "target_kept_slots": total_keep,
        "achievable_kept_slots": kept_total,
        "budget_status": status,
        "unreached_reason": unreached_reason,
        "dropped_slots": dropped_total,
        "estimated_mxfp4_routed_gib": round(kept_total * EXPERT_BYTES_PER_LAYER / (1024**3), 3),
        "estimated_mxfp4_saved_gib": round(dropped_total * EXPERT_BYTES_PER_LAYER / (1024**3), 3),
        "note_size_estimate": "Weight-size estimate (3,342,336 B/slot); not physical post-pruning measured footprint.",
        "layer_ids": list(layer_ids),
        "per_layer_keep_counts": {str(lid): int(mask[l].sum()) for l, lid in enumerate(layer_ids)},
        "keep_experts": {str(lid): np.flatnonzero(mask[l]).tolist() for l, lid in enumerate(layer_ids)},
        "drop_experts": {str(lid): np.flatnonzero(~mask[l]).tolist() for l, lid in enumerate(layer_ids)},
    }


def build_composite_map(
    per_bucket: dict[str, dict[str, Any]],
    layer_ids: list[int],
    avg_keep: int,
    policy: PruningPolicy,
    use_gram_interaction: bool = True,
    subset9_info: dict[str, Any] | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    """Build composite multi-metric pruning map honoring protection, abstention, and Gram risk."""
    policy.validate()
    bkeys = sorted(per_bucket.keys())
    sample = per_bucket[bkeys[0]]
    nl, ne = sample["hits"].shape
    target_kept = nl * avg_keep
    target_drops = nl * ne - target_kept

    prot_bkeys = policy.protected_buckets if policy.protected_buckets is not None else bkeys
    prot_bkeys = [k for k in prot_bkeys if k in per_bucket]
    req_bkeys = policy.required_buckets if policy.required_buckets is not None else bkeys

    # Determine optional 9-subset metric usability
    use_sub9 = (
        subset9_info is not None
        and subset9_info.get("available")
        and subset9_info.get("low_discriminability_warning") is None
        and subset9_info.get("mean_shared_9subset_ratio", 0.0) >= policy.subset9_min_shared_ratio
        and "_shared_matches" in subset9_info
    )
    pct_sub9 = None
    if use_sub9:
        sm = subset9_info["_shared_matches"].astype(np.float64)
        ss = subset9_info["_subset_support"]
        pct_sub9 = np.full((nl, ne), np.nan, dtype=np.float64)
        for l in range(nl):
            # More alternative matches => more substitutable => LOWER keep importance
            valid_s = ss[l] >= policy.subset9_min_support
            pct_sub9[l] = 1.0 - _average_rank_percentiles(sm[l], valid_s)

    # Classify every (layer, expert) slot
    protected_reasons: dict[tuple[int, int], list[str]] = {}
    abstained_slots: list[dict[str, Any]] = []
    disputed_slots: list[dict[str, Any]] = []
    tier1_candidates: list[tuple[int, int]] = []
    tier2_candidates: list[tuple[int, int]] = []
    tier3_candidates: list[tuple[int, int]] = []
    slot_composite_score = np.full((nl, ne), np.nan, dtype=np.float64)
    slot_meta: dict[tuple[int, int], dict[str, Any]] = {}

    metric_names = ("freq", "reap", "razor_latent_proxy")

    for l in range(nl):
        lid = layer_ids[l]
        for e in range(ne):
            total_hits = sum(int(per_bucket[bk]["hits"][l, e]) for bk in bkeys)
            valid_pcts: list[float] = []
            prot_hits: list[str] = []
            missing_req = False

            for bk in req_bkeys:
                if bk not in per_bucket:
                    missing_req = True
                    continue
                if per_bucket[bk]["hits"][l, e] == 0:
                    missing_req = True

            for bk in bkeys:
                bd = per_bucket[bk]
                bk_pcts: list[float] = []
                for mk in metric_names:
                    v = float(bd["pct"][mk][l, e])
                    if math.isfinite(v):
                        valid_pcts.append(v)
                        bk_pcts.append(v)
                        if policy.protect_basis == "any_metric" and bk in prot_bkeys and v >= policy.protect_top_percentile:
                            prot_hits.append(f"{bk}:{mk}={v:.3f}")
                if policy.protect_basis == "composite_mean" and bk in prot_bkeys and bk_pcts:
                    bk_mean = float(np.mean(bk_pcts))
                    if bk_mean >= policy.protect_top_percentile:
                        prot_hits.append(f"{bk}:composite_mean={bk_mean:.3f}")

            if pct_sub9 is not None and math.isfinite(float(pct_sub9[l, e])):
                v9 = float(pct_sub9[l, e])
                valid_pcts.append(v9)
                if policy.protect_basis == "any_metric" and v9 >= policy.protect_top_percentile:
                    prot_hits.append(f"global:cooccurrence_9subset={v9:.3f}")

            # Check RAZOR support across all buckets
            max_razor_obs = max(int(per_bucket[bk]["razor_obs_count"][l, e]) for bk in bkeys)
            is_zero = total_hits == 0
            is_low_support = (not valid_pcts) or (max_razor_obs < policy.min_support)

            if valid_pcts:
                mean_pct = float(np.mean(valid_pcts))
                spread = float(max(valid_pcts) - min(valid_pcts))
                slot_composite_score[l, e] = mean_pct
            else:
                mean_pct = float("nan")
                spread = float("nan")

            if prot_hits:
                protected_reasons[(l, e)] = prot_hits
                slot_meta[(l, e)] = {
                    "status": "PROTECTED",
                    "reasons": prot_hits,
                    "mean_pct": round(mean_pct, 4) if math.isfinite(mean_pct) else None,
                }
                continue

            if is_zero or is_low_support:
                reason = "zero_observed_unknown" if is_zero else f"low_razor_support<{policy.min_support}_abstain"
                abstained_slots.append({
                    "layer_id": int(lid),
                    "expert_id": int(e),
                    "total_hits": total_hits,
                    "max_razor_obs": max_razor_obs,
                    "reason": reason,
                })
                slot_meta[(l, e)] = {"status": "ABSTAIN_UNKNOWN", "reason": reason}
                continue

            is_disputed = spread > policy.disputed_spread_threshold
            if is_disputed:
                disputed_slots.append({
                    "layer_id": int(lid),
                    "expert_id": int(e),
                    "mean_pct": round(mean_pct, 4),
                    "spread": round(spread, 4),
                    "min_pct": round(min(valid_pcts), 4),
                    "max_pct": round(max(valid_pcts), 4),
                    "total_hits": total_hits,
                })

            all_bottom25 = all(p <= policy.unanimous_drop_percentile for p in valid_pcts)
            if all_bottom25 and not missing_req:
                tier1_candidates.append((l, e))
                slot_meta[(l, e)] = {
                    "status": "TIER1_UNANIMOUS_BOTTOM25",
                    "mean_pct": round(mean_pct, 4),
                    "spread": round(spread, 4),
                }
            elif policy.allow_tier2_consensus and not is_disputed:
                tier2_candidates.append((l, e))
                slot_meta[(l, e)] = {
                    "status": "TIER2_CONSENSUS",
                    "mean_pct": round(mean_pct, 4),
                    "spread": round(spread, 4),
                }
            elif policy.allow_tier3_composite_rank:
                tier3_candidates.append((l, e))
                slot_meta[(l, e)] = {
                    "status": "TIER3_DISPUTED_COMPOSITE_RANK",
                    "mean_pct": round(mean_pct, 4),
                    "spread": round(spread, 4),
                }
            else:
                slot_meta[(l, e)] = {
                    "status": "DISPUTED_BOUNDARY",
                    "mean_pct": round(mean_pct, 4),
                    "spread": round(spread, 4),
                }

    # Vectorized greedy selection within priority tiers using exact Gram marginal risk (when enabled)
    dropped_mask = np.zeros((nl, ne), dtype=bool)
    layer_keep_count = np.full(nl, ne, dtype=np.int64)
    gram_mats = {bk: per_bucket[bk]["gram_norm"] for bk in bkeys}  # each [nl, ne, ne]
    n_bk = len(bkeys)
    gram_stack = np.stack([gram_mats[bk] for bk in bkeys], axis=0)  # [B, nl, ne, ne]
    # marginal_risk[b, l, e] = F^{(b)}[l, e, e] + 2 * sum_{j in D_l} F^{(b)}[l, e, j]
    marginal_risk = np.diagonal(gram_stack, axis1=2, axis2=3).copy()  # [B, nl, ne]
    worst_risk_mat = marginal_risk.max(axis=0)  # [nl, ne]
    comp_score_safe = np.where(np.isfinite(slot_composite_score), slot_composite_score, 1e9)
    drop_records: list[dict[str, Any]] = []

    def _select_from_tier(tier_list: list[tuple[int, int]], tier_label: str, remaining: int) -> int:
        if remaining <= 0 or not tier_list:
            return 0
        eligible = np.zeros((nl, ne), dtype=bool)
        for l_i, e_i in tier_list:
            eligible[l_i, e_i] = True
        picked = 0
        while picked < remaining:
            # Mask out layers at min_layer_keep
            avail = eligible & (layer_keep_count[:, None] > policy.min_layer_keep)
            if not avail.any():
                break
            primary = np.round(worst_risk_mat if use_gram_interaction else comp_score_safe, 9)
            primary_masked = np.where(avail, primary, np.inf)
            min_p = float(primary_masked.min())
            if not math.isfinite(min_p):
                break
            tied = np.argwhere(avail & (primary == min_p))
            if len(tied) == 1:
                l_sel, e_sel = int(tied[0, 0]), int(tied[0, 1])
            else:
                best_t = min(
                    tied,
                    key=lambda ij: (
                        round(float(comp_score_safe[ij[0], ij[1]]), 9),
                        int(layer_ids[ij[0]]),
                        int(ij[1]),
                    ),
                )
                l_sel, e_sel = int(best_t[0]), int(best_t[1])

            best_bucket_risks = (
                {bkeys[bi]: float(marginal_risk[bi, l_sel, e_sel]) for bi in range(n_bk)}
                if use_gram_interaction
                else {}
            )
            eligible[l_sel, e_sel] = False
            dropped_mask[l_sel, e_sel] = True
            layer_keep_count[l_sel] -= 1
            if use_gram_interaction:
                marginal_risk[:, l_sel, :] += 2.0 * gram_stack[:, l_sel, :, e_sel]
                worst_risk_mat[l_sel] = marginal_risk[:, l_sel, :].max(axis=0)
            drop_records.append({
                "layer_id": int(layer_ids[l_sel]),
                "expert_id": int(e_sel),
                "tier": tier_label,
                "composite_pct": round(float(slot_composite_score[l_sel, e_sel]), 5),
                "worst_bucket_risk": round(max(best_bucket_risks.values()), 6) if best_bucket_risks else None,
                "bucket_risks": {bk: round(v, 6) for bk, v in best_bucket_risks.items()} if best_bucket_risks else None,
            })
            picked += 1
        return picked

    dropped_t1 = _select_from_tier(tier1_candidates, "tier1_unanimous_bottom25", target_drops)
    dropped_t2 = _select_from_tier(tier2_candidates, "tier2_consensus", target_drops - dropped_t1)
    dropped_t3 = _select_from_tier(
        tier3_candidates, "tier3_disputed_composite_rank", target_drops - dropped_t1 - dropped_t2
    )
    total_dropped = dropped_t1 + dropped_t2 + dropped_t3
    kept_total = nl * ne - total_dropped

    if total_dropped == target_drops:
        budget_status = "REACHED"
        unreached_reason = None
    else:
        budget_status = "BUDGET_UNREACHED"
        unreached_reason = (
            f"Safe non-protected, non-disputed, sufficient-support pool exhausted after dropping "
            f"{total_dropped}/{target_drops} slots (protected={len(protected_reasons)}, "
            f"abstained={len(abstained_slots)}, disputed={len(disputed_slots)}, min_layer_keep={policy.min_layer_keep}). "
            "Did not force-drop protected or unverified boundary candidates."
        )

    # Cumulative Gram interaction risk per bucket for the dropped set D: sum_{i in D} F_ii + 2 sum_{i<j in D} F_ij
    per_bucket_total_gram_risk: dict[str, float] = {}
    for bk in bkeys:
        tot = 0.0
        for l in range(nl):
            d_idx = np.flatnonzero(dropped_mask[l])
            if len(d_idx):
                sub = gram_mats[bk][l][np.ix_(d_idx, d_idx)]
                tot += float(sub.sum())
        per_bucket_total_gram_risk[bk] = round(tot, 6)

    keep_mask = ~dropped_mask
    boundary_candidates = sorted(
        disputed_slots,
        key=lambda x: (x["mean_pct"], -x["spread"], x["layer_id"], x["expert_id"]),
    )

    map_name = name or (
        f"composite_{'gram' if use_gram_interaction else 'no_gram'}"
        f"{'_9subset' if use_sub9 else ''}_layerwise_k{avg_keep}"
    )
    return {
        "schema": "nemochonk-pruning-map/v3",
        "algo_version": MAP_ALGO_VERSION,
        "name": map_name,
        "strategy": f"composite_{'with_gram' if use_gram_interaction else 'no_gram'}{'_plus_9subset' if use_sub9 else ''}",
        "razor_method_label": "razor_latent_proxy_768d",
        "interaction_risk_method": "signed_gram_no_renorm_proxy" if use_gram_interaction else "disabled",
        "subset9_included": bool(use_sub9),
        "policy": asdict(policy),
        "target_avg_keep": avg_keep,
        "target_kept_slots": target_kept,
        "achievable_kept_slots": int(kept_total),
        "shortfall_slots": int(max(0, target_drops - total_dropped)),
        "budget_status": budget_status,
        "unreached_reason": unreached_reason,
        "dropped_slots": int(total_dropped),
        "dropped_tier1_unanimous_bottom25": int(dropped_t1),
        "dropped_tier2_consensus": int(dropped_t2),
        "dropped_tier3_disputed_composite_rank": int(dropped_t3),
        "protected_slots_count": len(protected_reasons),
        "abstained_unknown_count": len(abstained_slots),
        "disputed_boundary_count": len(disputed_slots),
        "estimated_mxfp4_routed_gib": round(kept_total * EXPERT_BYTES_PER_LAYER / (1024**3), 3),
        "estimated_mxfp4_saved_gib": round(total_dropped * EXPERT_BYTES_PER_LAYER / (1024**3), 3),
        "note_size_estimate": "Weight-size estimate (3,342,336 B/slot); physical checkpoint savings require actual pruning.",
        "cumulative_gram_risk_by_bucket": per_bucket_total_gram_risk,
        "layer_ids": list(layer_ids),
        "per_layer_keep_counts": {str(lid): int(keep_mask[l].sum()) for l, lid in enumerate(layer_ids)},
        "keep_experts": {str(lid): np.flatnonzero(keep_mask[l]).tolist() for l, lid in enumerate(layer_ids)},
        "drop_experts": {str(lid): np.flatnonzero(dropped_mask[l]).tolist() for l, lid in enumerate(layer_ids)},
        "drop_decisions": drop_records,
        "protected_sample_reasons": {
            f"L{layer_ids[l]}:E{e}": r[:4] for (l, e), r in sorted(protected_reasons.items())[:200]
        },
        "abstained_unknown": abstained_slots,
        "boundary_candidates": boundary_candidates,
    }


def generate_all_maps(
    run_dir: Path,
    keep_budgets: list[int],
    policy: PruningPolicy,
    allow_partial: bool = False,
    maps_subdir: str = "maps",
    skip_subset9: bool = False,
) -> dict[str, Any]:
    """Generate baseline, single-metric, and composite maps purely on CPU from a collected run."""
    policy.validate()
    run_json_path = run_dir / "run.json"
    run_status = "UNKNOWN"
    if run_json_path.exists():
        run_status = str(json.loads(run_json_path.read_text(encoding="utf-8")).get("collection_status", "UNKNOWN"))
    if run_status == "PARTIAL" and not allow_partial:
        raise RuntimeError(
            "Run status is PARTIAL. Refusing to generate final maps without explicit `--allow-partial`."
        )
    exploratory_partial = run_status == "PARTIAL"

    buckets, completed_units, meta = load_snapshot(run_dir)
    layer_ids: list[int] = meta["layer_ids"]
    nl = len(layer_ids)
    ne = int(meta["fingerprint"]["router_config"]["num_experts"])

    per_bucket = compute_bucket_metrics(buckets, policy)
    if skip_subset9:
        subset9_info: dict[str, Any] = {
            "method": "cooccurrence_9subset_heuristic",
            "is_full_shape_attribution": False,
            "available": False,
            "reason": "skipped_by_flag",
        }
    else:
        subset9_info = analyze_9subsets_offline(run_dir, completed_units, nl, ne)

    # Single-metric blended scores for apples-to-apples ablation comparison
    s_freq = _blended_phase_domain_score(per_bucket, "freq", policy, use_raw=True)
    s_reap = _blended_phase_domain_score(per_bucket, "reap", policy, use_raw=True)
    s_razor = _blended_phase_domain_score(per_bucket, "razor_latent_proxy", policy, use_raw=True)
    # Abstain mask for razor_only: experts with < min_support in ALL buckets
    razor_abstain = np.ones((nl, ne), dtype=bool)
    for bd in per_bucket.values():
        razor_abstain &= ~bd["valid"]["razor_latent_proxy"]

    maps_dir = run_dir / maps_subdir
    maps_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(maps_dir / "policy.json", asdict(policy))

    all_summaries: list[dict[str, Any]] = []
    diffs_vs_baseline: dict[str, Any] = {}

    for k in keep_budgets:
        variants = [
            _make_simple_map(f"hybrid_freq_uniform_k{k}", "hybrid_freq_uniform", s_freq, layer_ids, k, True, policy.min_layer_keep),
            _make_simple_map(f"hybrid_freq_layerwise_k{k}", "hybrid_freq_layerwise", s_freq, layer_ids, k, False, policy.min_layer_keep),
            _make_simple_map(f"reap_only_layerwise_k{k}", "reap_only_layerwise", s_reap, layer_ids, k, False, policy.min_layer_keep),
            _make_simple_map(f"razor_only_layerwise_k{k}", "razor_only_layerwise", s_razor, layer_ids, k, False, policy.min_layer_keep, abstain_mask=razor_abstain),
            build_composite_map(per_bucket, layer_ids, k, policy, use_gram_interaction=False, subset9_info=None, name=f"composite_no_gram_layerwise_k{k}"),
            build_composite_map(per_bucket, layer_ids, k, policy, use_gram_interaction=True, subset9_info=None, name=f"composite_gram_layerwise_k{k}"),
        ]
        # Optional 9-subset comparison variant when discriminability is sufficient
        if (
            subset9_info.get("available")
            and subset9_info.get("low_discriminability_warning") is None
            and subset9_info.get("mean_shared_9subset_ratio", 0.0) >= policy.subset9_min_shared_ratio
        ):
            variants.append(
                build_composite_map(
                    per_bucket, layer_ids, k, policy, use_gram_interaction=True, subset9_info=subset9_info, name=f"composite_gram_9subset_layerwise_k{k}"
                )
            )

        base_drop = {
            lid: set(variants[1]["drop_experts"][str(lid)]) for lid in layer_ids
        }
        k_diffs = {}
        for m in variants:
            if exploratory_partial:
                m["exploratory_partial"] = True
            atomic_write_json(maps_dir / f"{m['name']}.json", m)

            # Symmetric difference against hybrid_freq_layerwise baseline
            cur_drop = {lid: set(m["drop_experts"][str(lid)]) for lid in layer_ids}
            only_in_cur = sum(len(cur_drop[lid] - base_drop[lid]) for lid in layer_ids)
            only_in_base = sum(len(base_drop[lid] - cur_drop[lid]) for lid in layer_ids)
            overlap = sum(len(cur_drop[lid] & base_drop[lid]) for lid in layer_ids)
            k_diffs[m["name"]] = {
                "dropped_slots": m["dropped_slots"],
                "overlap_with_hybrid_freq_layerwise": overlap,
                "only_in_this_map": only_in_cur,
                "only_in_baseline": only_in_base,
            }
            all_summaries.append({
                "name": m["name"],
                "strategy": m["strategy"],
                "target_avg_keep": k,
                "budget_status": m["budget_status"],
                "achievable_kept_slots": m["achievable_kept_slots"],
                "dropped_slots": m["dropped_slots"],
                "estimated_mxfp4_saved_gib": m["estimated_mxfp4_saved_gib"],
                "unreached_reason": m.get("unreached_reason"),
                "exploratory_partial": exploratory_partial,
            })
        diffs_vs_baseline[f"k{k}"] = k_diffs

    # Serialize clean subset9 summary (without private numpy arrays)
    subset9_public = {k: v for k, v in subset9_info.items() if not k.startswith("_")}
    bucket_corrs = {
        bk: {
            "positions": bd["positions"],
            "denominators": bd["denominators"],
            "correlations": bd["correlations"],
        }
        for bk, bd in sorted(per_bucket.items())
    }

    report = {
        "schema": "nemochonk-overnight-maps-report/v1",
        "algo_version": MAP_ALGO_VERSION,
        "collection_status": run_status,
        "exploratory_partial": exploratory_partial,
        "quality_status": "NOT_EVALUATED",
        "policy": asdict(policy),
        "bucket_metric_correlations": bucket_corrs,
        "subset9_analysis": subset9_public,
        "proxy_calibration": meta.get("proxy_calibration", {}),
        "maps_summary": all_summaries,
        "diffs_vs_hybrid_freq_layerwise": diffs_vs_baseline,
    }
    if maps_subdir == "maps":
        atomic_write_json(run_dir / "report.json", report)
        atomic_write_text(run_dir / "report.md", _render_markdown_report(report, meta))
    else:
        atomic_write_json(maps_dir / "report.json", report)
        atomic_write_text(maps_dir / "report.md", _render_markdown_report(report, meta))
    return report


def _render_markdown_report(report: dict[str, Any], meta: dict[str, Any]) -> str:
    lines = [
        "# NemoChonk Nano Overnight Multi-Metric Pruning Report",
        "",
        f"- **Collection status**: `{report['collection_status']}`"
        + (" (**EXPLORATORY PARTIAL**)" if report["exploratory_partial"] else ""),
        f"- **Quality status**: `{report['quality_status']}` (unpruned single-pass statistics only; post-pruning quality requires separate evaluation)",
        f"- **Algorithm version**: `{report['algo_version']}`",
        f"- **Model revision**: `{meta['fingerprint'].get('model_revision')}`",
        f"- **MoE layers**: `{len(meta['layer_ids'])}` layers × `{meta['fingerprint']['router_config']['num_experts']}` experts (`top-{meta['fingerprint']['router_config']['top_k']}`, `latent=768`, `scale={meta['fingerprint']['router_config']['routed_scale']}`)",
        "",
        "## Per-(Phase, Domain) Observations & Metric Correlations",
        "",
        "| Bucket | Positions | Freq vs REAP (Spearman) | Freq vs RAZOR (Spearman) | REAP vs RAZOR (Spearman) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for bk, info in sorted(report["bucket_metric_correlations"].items()):
        c = info["correlations"]
        lines.append(
            f"| `{bk}` | {info['positions']:,} | {c['freq_vs_reap']['spearman_r']} | "
            f"{c['freq_vs_razor']['spearman_r']} | {c['reap_vs_razor']['spearman_r']} |"
        )
    lines += [
        "",
        "## Generated Candidate Maps (CPU Model-Free)",
        "",
        "| Map | Strategy | Target K | Status | Kept Slots | Dropped | Est. MXFP4 Saved |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for s in report["maps_summary"]:
        lines.append(
            f"| `{s['name']}` | `{s['strategy']}` | {s['target_avg_keep']} | `{s['budget_status']}` | "
            f"{s['achievable_kept_slots']:,} | {s['dropped_slots']:,} | -{s['estimated_mxfp4_saved_gib']:.2f} GiB |"
        )
    sub9 = report["subset9_analysis"]
    lines += [
        "",
        "## Offline 9-Subset Co-Occurrence Check (`cooccurrence_9subset_heuristic`)",
        "",
        f"- Available: `{sub9.get('available')}` (full Shapley attribution: `False`)",
    ]
    if sub9.get("available"):
        lines.append(
            f"- Mean unique 10-set ratio: `{sub9.get('mean_unique_10set_ratio')}`, "
            f"mean shared 9-subset ratio: `{sub9.get('mean_shared_9subset_ratio')}`"
        )
    if sub9.get("low_discriminability_warning"):
        lines.append(f"- **Warning**: {sub9['low_discriminability_warning']}")
    lines.append("")
    return "\n".join(lines)


def paired_bootstrap_noninferiority(
    domain_scores: dict[str, tuple[np.ndarray, np.ndarray]],
    margin: float = 0.01,
    alpha: float = 0.05,
    min_samples_per_domain: int = 30,
    n_bootstrap: int = 2000,
    n_boot: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Section 7 paired bootstrap non-inferiority test with Holm-Bonferroni multiplicity control.

    Args:
        domain_scores: mapping domain -> (baseline_scores, candidate_scores) arrays of identical length
            (higher = better, e.g., accuracy in [0, 1] or pass@1).
        margin: maximum tolerated drop (default 0.01 = 1 percentage point).
        alpha: family-wise one-sided error rate (default 0.05).
    """
    if n_boot is not None:
        n_bootstrap = int(n_boot)
    rng = np.random.default_rng(seed)
    m_domains = len(domain_scores)
    per_domain = {}
    insufficient = []
    p_values: list[tuple[str, float]] = []

    for dom, (base, cand) in sorted(domain_scores.items()):
        base = np.asarray(base, dtype=np.float64)
        cand = np.asarray(cand, dtype=np.float64)
        if base.shape != cand.shape or base.ndim != 1:
            raise ValueError(f"Domain {dom}: mismatched paired arrays {base.shape} vs {cand.shape}")
        n = len(base)
        drop = base - cand  # positive means candidate degraded relative to baseline
        if n < min_samples_per_domain:
            insufficient.append(dom)
            md = round(float(drop.mean()), 5) if n > 0 else None
            per_domain[dom] = {
                "n": n,
                "mean_drop": md,
                "observed_drop": md,
                "status": "DEFERRED_INSUFFICIENT_SAMPLES",
            }
            continue
        idx = rng.integers(0, n, size=(n_bootstrap, n))
        boot_drops = drop[idx].mean(axis=1)
        # One-sided 95% upper bound (and adjusted Bonferroni bound)
        ub_95 = float(np.quantile(boot_drops, 1.0 - alpha))
        ub_adj = float(np.quantile(boot_drops, 1.0 - alpha / max(m_domains, 1)))
        # One-sided bootstrap p-value for H0: true_drop >= margin
        p_val = float((np.sum(boot_drops >= margin) + 1) / (n_bootstrap + 1))
        p_values.append((dom, p_val))
        md = round(float(drop.mean()), 5)
        per_domain[dom] = {
            "n": n,
            "mean_drop": md,
            "observed_drop": md,
            "upper_95_drop": round(ub_95, 5),
            "upper_adj_drop": round(ub_adj, 5),
            "p_value_noninferiority": round(p_val, 5),
            "passes_unadjusted": bool(ub_95 <= margin),
            "status": "PENDING_HOLM",
        }

    # Holm-Bonferroni step-down across domains with sufficient samples
    p_values.sort(key=lambda x: x[1])
    k_tot = len(p_values)
    all_pass = (len(insufficient) == 0) and (k_tot > 0)
    rejected_chain = True
    for rank, (dom, pv) in enumerate(p_values):
        thresh = alpha / float(k_tot - rank)
        ok = rejected_chain and (pv <= thresh)
        if not ok:
            rejected_chain = False
            all_pass = False
        per_domain[dom]["holm_threshold"] = round(thresh, 5)
        per_domain[dom]["passes_holm"] = bool(ok)
        per_domain[dom]["status"] = "NON_INFERIOR" if ok else "NOT_PROVEN_NON_INFERIOR"

    overall = (
        "DEFERRED_INSUFFICIENT_SAMPLES"
        if insufficient
        else ("PASS_NON_INFERIOR" if all_pass else "FAIL_OR_INCONCLUSIVE")
    )
    return {
        "overall_status": overall,
        "overall_non_inferior": bool(all_pass),
        "margin": margin,
        "alpha": alpha,
        "multiplicity_correction": "holm_bonferroni",
        "min_samples_per_domain": min_samples_per_domain,
        "insufficient_domains": insufficient,
        "domains": per_domain,
    }
