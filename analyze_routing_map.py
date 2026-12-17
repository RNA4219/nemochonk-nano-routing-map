#!/usr/bin/env python3
"""Post-process route_map.py outputs into pruning/placement summaries & held-out coverage curves.

Consumes `expert_map.json` from all, dev-prefill, and holdout-prefill runs (produced by
`route_map.py`) and generates:
  - `expert_counts.txt`: Abyss/gist-compatible `layer_id c0 c1 ... c511` table
  - `cold_experts_summary.json`: zero-hit, <100-hit, bottom-K share, prefill vs decode divergence
  - `keep_<K>.json` & `unused_<512-K>_per_layer.json` for K in (480, 448, 416, 384, 320)
  - `holdout_coverage_report.json`: held-out routing coverage by domain, decode coverage,
    and MXFP4 VRAM footprint vs routing coverage curve.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

# Exact MXFP4 bytes per single routed expert in 1 MoE layer of Mistral 5 Nano:
# w1_q (4096*384) + w1_s (4096*24) + w2_q (768*2048) + w2_s (768*128) = 3,342,336 bytes
EXPERT_BYTES_PER_LAYER = 4096 * 384 + 4096 * 24 + 768 * 2048 + 768 * 128


def _get_group(data: dict[str, Any], scope: str, phase: str, domain: str) -> dict[str, Any] | None:
    for g in data["groups"]:
        if g["scope"] == scope and g["phase"] == phase and g["domain"] == domain:
            return g
    return None


def _counts_matrix(group: dict[str, Any]) -> np.ndarray:
    return np.array([row["counts"] for row in group["layers"]], dtype=np.int64)


def _domain_balanced_scores(data: dict[str, Any], phase: str = "prefill") -> np.ndarray:
    """Mean per-domain normalized routing share across all domains (equal domain weighting)."""
    dom_groups = [g for g in data["groups"] if g["scope"] == "phase_domain" and g["phase"] == phase]
    if not dom_groups:
        dom_groups = [g for g in data["groups"] if g["scope"] == "domain"]
    shares = []
    for g in dom_groups:
        m = _counts_matrix(g).astype(np.float64)
        row_sums = np.maximum(m.sum(axis=1, keepdims=True), 1.0)
        shares.append(m / row_sums)
    return np.mean(shares, axis=0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--all-map", type=Path, required=True, help="expert_map.json for full manifest")
    p.add_argument("--dev-map", type=Path, required=True, help="expert_map.json for dev prefill manifest")
    p.add_argument("--holdout-map", type=Path, required=True, help="expert_map.json for holdout prefill manifest")
    p.add_argument("--layer-mapping", type=Path, required=True, help="layer_id_mapping.json")
    p.add_argument("--corpus-manifest", type=Path, required=True, help="corpus_manifest.json")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_data = json.loads(args.all_map.read_text(encoding="utf-8"))
    dev_data = json.loads(args.dev_map.read_text(encoding="utf-8"))
    hold_data = json.loads(args.holdout_map.read_text(encoding="utf-8"))
    layer_mapping = json.loads(args.layer_mapping.read_text(encoding="utf-8"))
    corpus_meta = json.loads(args.corpus_manifest.read_text(encoding="utf-8"))

    layer_ids: list[int] = all_data["layer_ids"]
    n_layers = len(layer_ids)
    n_experts = int(all_data["expert_count"])
    top_k = int(all_data["top_k"])

    g_all = _get_group(all_data, "all", "all", "all")
    assert g_all is not None
    m_all = _counts_matrix(g_all)  # [28, 512]
    total_tokens = int(g_all["token_count"])
    total_visits = int(g_all["routing_visits"])

    g_prefill = _get_group(all_data, "phase", "prefill", "all")
    g_decode = _get_group(all_data, "phase", "decode", "all")
    m_prefill = _counts_matrix(g_prefill) if g_prefill else np.zeros_like(m_all)
    m_decode = _counts_matrix(g_decode) if g_decode else np.zeros_like(m_all)

    # 1. expert_counts.txt (Abyss/gist format)
    lines = []
    for lid, row in zip(layer_ids, m_all):
        lines.append(f"{lid} " + " ".join(str(int(c)) for c in row))
    (args.out_dir / "expert_counts.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. Cold experts summary
    zero_by_layer: dict[str, list[int]] = {}
    under_100_by_layer: dict[str, dict[str, int]] = {}
    bottom_shares: dict[str, float] = {}
    for drop_k in (32, 64, 96, 128, 192):
        s = 0
        for row in m_all:
            s += int(np.sort(row)[:drop_k].sum())
        bottom_shares[f"bottom_{drop_k}_share_pct"] = round(100.0 * s / total_visits, 4)

    for lid, row in zip(layer_ids, m_all):
        z = np.flatnonzero(row == 0).tolist()
        if z:
            zero_by_layer[str(lid)] = z
        u = np.flatnonzero((row > 0) & (row < 100)).tolist()
        if u:
            under_100_by_layer[str(lid)] = {str(eid): int(row[eid]) for eid in u}

    # Prefill vs Decode correlation per layer
    pf_dec_corr = []
    if g_decode is not None and g_decode["token_count"] > 0:
        for i, lid in enumerate(layer_ids):
            a = m_prefill[i].astype(np.float64)
            b = m_decode[i].astype(np.float64)
            if a.std() > 0 and b.std() > 0:
                r = float(np.corrcoef(a, b)[0, 1])
            else:
                r = 0.0
            pf_dec_corr.append({"layer_id": lid, "pearson_r": round(r, 4)})

    domain_breakdown = {}
    for g in all_data["groups"]:
        if g["scope"] == "domain":
            dom = g["domain"]
            tok = int(g["token_count"])
            domain_breakdown[dom] = {
                "tokens": tok,
                "share_pct": round(100.0 * tok / total_tokens, 2),
            }

    # Layer-level inequality stats (Gini / min / max / median)
    layer_stats = []
    for i, lid in enumerate(layer_ids):
        row = np.sort(m_all[i].astype(np.float64))
        n = len(row)
        gini = float((2.0 * np.sum(np.arange(1, n + 1) * row) / (n * np.sum(row))) - (n + 1) / n)
        layer_stats.append({
            "layer_id": lid,
            "min_hits": int(row[0]),
            "p10_hits": int(np.percentile(row, 10)),
            "median_hits": int(np.median(row)),
            "p90_hits": int(np.percentile(row, 90)),
            "max_hits": int(row[-1]),
            "zero_count": int(np.sum(row == 0)),
            "under_100_count": int(np.sum((row > 0) & (row < 100))),
            "gini": round(gini, 4),
            "top_384_share_pct": round(100.0 * float(row[-384:].sum() / row.sum()), 3),
            "top_448_share_pct": round(100.0 * float(row[-448:].sum() / row.sum()), 3),
        })

    cold_summary = {
        "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview (28 MoE layers x 512 experts, top-10, MXFP4)",
        "provenance": all_data["provenance"],
        "total_tokens": total_tokens,
        "prefill_tokens": int(g_prefill["token_count"]) if g_prefill else 0,
        "decode_tokens": int(g_decode["token_count"]) if g_decode else 0,
        "total_routing_visits": total_visits,
        "total_expert_slots": n_layers * n_experts,
        "zero_hit_slots_count": sum(len(v) for v in zero_by_layer.values()),
        "under_100_hit_slots_count": sum(len(v) for v in under_100_by_layer.values()),
        "domain_breakdown": domain_breakdown,
        "bottom_k_shares": bottom_shares,
        "prefill_decode_mean_pearson_r": round(float(np.mean([x["pearson_r"] for x in pf_dec_corr])), 4) if pf_dec_corr else None,
        "prefill_decode_correlation_by_layer": pf_dec_corr,
        "zero_hit_experts_by_layer": zero_by_layer,
        "under_100_hit_experts_by_layer": under_100_by_layer,
        "layer_stats": layer_stats,
        "caveat": "0 hits means not observed in this corpus, not proven permanently unused. Placement/pruning candidates must be validated with perplexity/KL and runtime latency measurements.",
    }
    (args.out_dir / "cold_experts_summary.json").write_text(
        json.dumps(cold_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 3. Domain-balanced rankings learned strictly from DEV prefill, evaluated on HOLDOUT prefill & DECODE
    dev_scores = _domain_balanced_scores(dev_data, phase="prefill")  # [28, 512]
    hold_dom_groups = [g for g in hold_data["groups"] if g["scope"] == "domain"]
    hold_all = _get_group(hold_data, "all", "all", "all")
    assert hold_all is not None
    m_hold_all = _counts_matrix(hold_all)

    keep_budgets = [480, 448, 416, 384, 320, 256]
    coverage_curve = []

    for keep_k in keep_budgets:
        keep_map: dict[str, list[int]] = {}
        unused_map: dict[str, list[int]] = {}
        mask = np.zeros((n_layers, n_experts), dtype=bool)
        for i, lid in enumerate(layer_ids):
            order = np.argsort(-dev_scores[i], kind="stable")
            kept = sorted(int(x) for x in order[:keep_k])
            dropped = sorted(int(x) for x in order[keep_k:])
            keep_map[str(lid)] = kept
            unused_map[str(lid)] = dropped
            mask[i, kept] = True

        # Save keep_<K>.json for key budgets
        if keep_k in (480, 448, 416, 384, 320):
            (args.out_dir / f"keep_{keep_k}_balanced.json").write_text(
                json.dumps(
                    {
                        "schema": "nemochonk-expert-candidates/v1",
                        "selection_basis": "domain-balanced dev prefill only (90% split); candidate ranking, not auto-applied",
                        "keep_per_layer": keep_k,
                        "total_experts_per_layer": n_experts,
                        "layer_ids": layer_ids,
                        "keep_experts": keep_map,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            (args.out_dir / f"unused_{n_experts - keep_k}_per_layer.json").write_text(
                json.dumps(unused_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

        # Evaluate coverage on held-out overall, each held-out domain, and decode!
        hold_overall_cov = float((m_hold_all * mask).sum() / max(m_hold_all.sum(), 1))
        per_dom_cov = {}
        for g in hold_dom_groups:
            md = _counts_matrix(g)
            per_dom_cov[g["domain"]] = round(100.0 * float((md * mask).sum() / max(md.sum(), 1)), 3)
        decode_cov = (
            round(100.0 * float((m_decode * mask).sum() / max(m_decode.sum(), 1)), 3)
            if m_decode.sum() > 0
            else None
        )
        mxfp4_routed_gib = (keep_k * n_layers * EXPERT_BYTES_PER_LAYER) / (1024**3)
        saved_gib = ((n_experts - keep_k) * n_layers * EXPERT_BYTES_PER_LAYER) / (1024**3)

        coverage_curve.append({
            "keep_per_layer": keep_k,
            "drop_per_layer": n_experts - keep_k,
            "keep_ratio_pct": round(100.0 * keep_k / n_experts, 2),
            "routed_mxfp4_gib": round(mxfp4_routed_gib, 2),
            "saved_vram_gib": round(saved_gib, 2),
            "holdout_overall_coverage_pct": round(100.0 * hold_overall_cov, 3),
            "holdout_by_domain_pct": per_dom_cov,
            "decode_coverage_pct": decode_cov,
        })

    holdout_report = {
        "schema": "nemochonk-holdout-coverage/v1",
        "provenance": all_data["provenance"],
        "dev_prefill_tokens": int(_get_group(dev_data, "all", "all", "all")["token_count"]),
        "holdout_prefill_tokens": int(hold_all["token_count"]),
        "decode_tokens": int(g_decode["token_count"]) if g_decode else 0,
        "expert_bytes_per_layer_mxfp4": EXPERT_BYTES_PER_LAYER,
        "full_512_routed_mxfp4_gib": round((n_experts * n_layers * EXPERT_BYTES_PER_LAYER) / (1024**3), 2),
        "coverage_curve": coverage_curve,
        "layer_id_mapping": layer_mapping,
        "corpus_summary": {
            "tokenizer": corpus_meta["tokenizer"],
            "tokenizer_sha256": corpus_meta["tokenizer_sha256"],
            "chunk_len": corpus_meta["chunk_len"],
            "total_prefill_tokens": corpus_meta["total_prefill_tokens"],
            "domains": {k: {kk: vv for kk, vv in v.items() if kk != "npy"} for k, v in corpus_meta["domains"].items()},
            "sources": corpus_meta["sources"],
        },
    }
    (args.out_dir / "holdout_coverage_report.json").write_text(
        json.dumps(holdout_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote summary artifacts to {args.out_dir}", flush=True)
    for row in coverage_curve:
        print(
            f"  keep {row['keep_per_layer']:3d}/512 ({row['routed_mxfp4_gib']:5.2f} GiB, -{row['saved_vram_gib']:5.2f} GiB) -> "
            f"holdout={row['holdout_overall_coverage_pct']:.2f}% | decode={row['decode_coverage_pct']}% | doms={row['holdout_by_domain_pct']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
