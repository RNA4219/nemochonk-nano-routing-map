#!/usr/bin/env python3
"""Strict mathematical & structural verifier for overnight MoE collection runs (100% CPU NumPy)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from overnight_collector import BucketStats, EXPECTED_EXPERTS, EXPECTED_ROUTED_SCALE, EXPECTED_TOP_K
from overnight_store import MISSING_BUCKETS, load_snapshot, sha256_file


def verify_bucket_invariants(
    b: BucketStats,
    top_k: int = EXPECTED_TOP_K,
    routed_scale: float = EXPECTED_ROUTED_SCALE,
) -> list[str]:
    """Return list of invariant violation messages (empty list == all invariants passed)."""
    errors: list[str] = []
    tag = f"({b.phase},{b.domain})"
    if b.positions <= 0:
        errors.append(f"{tag}: observed bucket has non-positive positions={b.positions}")
        return errors

    nl, ne = b.hits.shape
    if ne != b.num_experts:
        errors.append(f"{tag}: expert count mismatch {ne} != {b.num_experts}")

    # 1. Exact sum(hits) == top_k * positions per layer
    layer_hit_sums = b.hits.sum(axis=1)
    expected_visits = int(b.positions) * top_k
    bad_layers = np.flatnonzero(layer_hit_sums != expected_visits)
    if len(bad_layers):
        errors.append(
            f"{tag}: sum(hits) != {expected_visits} on layers {bad_layers.tolist()} "
            f"(got {layer_hit_sums[bad_layers].tolist()})"
        )
    if (b.hits < 0).any():
        errors.append(f"{tag}: negative hits found")

    # 2. sum(g) ≈ routed_scale * positions per layer
    layer_w_sums = b.weight_sum.sum(axis=1)
    expected_w = routed_scale * float(b.positions)
    rel_w_err = np.max(np.abs(layer_w_sums - expected_w) / max(expected_w, 1.0))
    if not np.isfinite(rel_w_err) or rel_w_err > 1e-3:
        errors.append(f"{tag}: sum(g) deviates from {expected_w:.4f} (max rel err={rel_w_err:.6e})")

    # 3. Finite checks on all float arrays
    for arr_name, arr in (
        ("weight_sum", b.weight_sum),
        ("weight_sq_sum", b.weight_sq_sum),
        ("norm_sum", b.norm_sum),
        ("norm_sq_sum", b.norm_sq_sum),
        ("gram_sum", b.gram_sum),
        ("razor_sq_err_sum", b.razor_sq_err_sum),
    ):
        if not np.all(np.isfinite(arr)):
            errors.append(f"{tag}: non-finite values in {arr_name}")

    # 4. Non-negativity on norms and RAZOR errors
    if (b.norm_sum < -1e-9).any() or (b.norm_sq_sum < -1e-9).any():
        errors.append(f"{tag}: negative norm sums detected")
    if (b.razor_sq_err_sum < -1e-9).any():
        errors.append(f"{tag}: negative razor_sq_err_sum detected")
    if (b.razor_obs_count < 0).any() or (b.razor_obs_count > b.hits).any():
        errors.append(f"{tag}: razor_obs_count out of [0, hits] bounds")

    # 5. Gram symmetry and diagonal == norm_sq_sum
    gram_asym = np.max(np.abs(b.gram_sum - np.swapaxes(b.gram_sum, 1, 2)))
    gram_scale = max(float(np.max(np.abs(b.gram_sum))), 1.0)
    if gram_asym / gram_scale > 1e-6:
        errors.append(f"{tag}: gram_sum asymmetry {gram_asym:.6e} (scale={gram_scale:.3e})")

    gram_diag = np.diagonal(b.gram_sum, axis1=1, axis2=2)
    diag_diff = np.max(np.abs(gram_diag - b.norm_sq_sum))
    diag_scale = max(float(np.max(np.abs(b.norm_sq_sum))), 1.0)
    if diag_diff / diag_scale > 1e-4:
        errors.append(
            f"{tag}: diag(gram_sum) != norm_sq_sum (max abs diff={diag_diff:.6e}, rel={diag_diff / diag_scale:.6e})"
        )

    # 6. Co-occurrence exact integer symmetry and diagonal == hits
    if not np.array_equal(b.cooccur, np.swapaxes(b.cooccur, 1, 2)):
        errors.append(f"{tag}: cooccur matrix is not strictly symmetric")
    cooc_diag = np.diagonal(b.cooccur, axis1=1, axis2=2)
    if not np.array_equal(cooc_diag, b.hits):
        errors.append(f"{tag}: diag(cooccur) != hits")
    if (b.cooccur < 0).any():
        errors.append(f"{tag}: negative cooccur counts")

    # 7. Off-diagonal cooccur sum per row == (top_k - 1) * hits
    row_cooc_sum = b.cooccur.sum(axis=2)
    if not np.array_equal(row_cooc_sum, b.hits * top_k):
        errors.append(f"{tag}: cooccur row sum != top_k * hits")

    return errors


def verify_run(
    run_dir: Path,
    route_map_ref: Path | None = None,
    check_sets: bool = True,
) -> dict[str, Any]:
    """Verify an entire overnight run directory and return a structured verification report."""
    errors: list[str] = []
    warnings: list[str] = []

    buckets, completed_units, meta = load_snapshot(run_dir)
    layer_ids = meta["layer_ids"]
    fp = meta["fingerprint"]
    top_k = int(fp["router_config"]["top_k"])
    routed_scale = float(fp["router_config"]["routed_scale"])
    num_experts = int(fp["router_config"]["num_experts"])

    # Verify missing buckets are not silently zero-filled
    for phase, domain in MISSING_BUCKETS:
        binfo = meta["buckets"].get(f"{phase}__{domain}")
        if binfo is None:
            warnings.append(f"Missing bucket metadata entry absent for ({phase}, {domain})")
        elif binfo.get("status") != "missing":
            errors.append(f"Expected ({phase}, {domain}) to be status='missing', got {binfo.get('status')!r}")

    # Verify every observed bucket
    bucket_summaries = {}
    for (phase, domain), b in sorted(buckets.items()):
        b_errs = verify_bucket_invariants(b, top_k=top_k, routed_scale=routed_scale)
        errors.extend(b_errs)
        bucket_summaries[f"{phase}:{domain}"] = {
            "positions": int(b.positions),
            "routing_visits": int(b.positions) * top_k * len(layer_ids),
            "zero_hit_slots": int(np.sum(b.hits == 0)),
            "razor_invalid_total": int(b.razor_invalid_count.sum()),
            "passed": len(b_errs) == 0,
        }

    # Verify saved sorted top-10 ID sets match bucket hits & have no duplicates / out-of-range IDs
    sets_checked = 0
    if check_sets:
        rebuilt_hits: dict[tuple[str, str], np.ndarray] = {}
        rebuilt_pos: dict[tuple[str, str], int] = {}
        for uid, umeta in sorted(completed_units.items()):
            rel_sets = umeta.get("sets_npy_rel")
            if not rel_sets:
                continue
            full_path = run_dir / rel_sets
            if not full_path.exists():
                errors.append(f"Unit {uid}: missing sets file {rel_sets}")
                continue
            actual_sha = sha256_file(full_path)
            if umeta.get("sets_npy_sha256") and actual_sha != umeta["sets_npy_sha256"]:
                errors.append(f"Unit {uid}: sets SHA256 mismatch")
                continue
            arr = np.load(full_path, allow_pickle=False)
            if arr.ndim != 3 or arr.shape[1:] != (len(layer_ids), top_k) or arr.dtype != np.uint16:
                errors.append(f"Unit {uid}: invalid sets shape/dtype {arr.shape}/{arr.dtype}")
                continue
            if len(arr) > 0:
                if int(arr.min()) < 0 or int(arr.max()) >= num_experts:
                    errors.append(f"Unit {uid}: expert ID out of [0, {num_experts - 1}]")
                # Must be strictly ascending (sorted + unique inside top-k)
                if not bool(np.all(arr[..., 1:] > arr[..., :-1])):
                    errors.append(f"Unit {uid}: top-10 IDs are not strictly ascending/unique")

            phase = umeta["phase"]
            row_domains = umeta.get("row_domains")
            if row_domains is None:
                dom = umeta["domain"]
                row_domains = [dom] * len(arr)
            if len(row_domains) != len(arr):
                errors.append(f"Unit {uid}: len(row_domains)={len(row_domains)} != len(arr)={len(arr)}")
                continue
            dom_arr = np.array(row_domains, dtype=object)
            for dom in dict.fromkeys(row_domains):
                idx = np.flatnonzero(dom_arr == dom)
                sub = arr[idx]
                key = (phase, dom)
                if key not in rebuilt_hits:
                    rebuilt_hits[key] = np.zeros((len(layer_ids), num_experts), dtype=np.int64)
                    rebuilt_pos[key] = 0
                rebuilt_pos[key] += len(sub)
                for l in range(len(layer_ids)):
                    rebuilt_hits[key][l] += np.bincount(sub[:, l, :].ravel().astype(np.int64), minlength=num_experts)
            sets_checked += 1

        if sets_checked > 0:
            for key, b in sorted(buckets.items()):
                if key not in rebuilt_hits:
                    errors.append(f"Sets cross-check: bucket {key} absent from saved sets")
                    continue
                if rebuilt_pos[key] != b.positions:
                    errors.append(f"Sets cross-check {key}: positions {rebuilt_pos[key]} != {b.positions}")
                if not np.array_equal(rebuilt_hits[key], b.hits):
                    errors.append(f"Sets cross-check {key}: hits mismatch between snapshot and sets/*.npy")

    # Optional cross-check against existing route_map.py reference (e.g. results_dev/expert_map.json)
    ref_check = None
    if route_map_ref is not None and route_map_ref.exists():
        ref_data = json.loads(route_map_ref.read_text(encoding="utf-8"))
        ref_diffs = {}
        for g in ref_data.get("groups", []):
            if g["scope"] != "phase_domain":
                continue
            key = (g["phase"], g["domain"])
            if key not in buckets:
                continue
            ref_m = np.array([r["counts"] for r in g["layers"]], dtype=np.int64)
            cur_m = buckets[key].hits
            max_abs = int(np.max(np.abs(cur_m - ref_m)))
            total_l1 = int(np.sum(np.abs(cur_m - ref_m)))
            ref_diffs[f"{key[0]}:{key[1]}"] = {
                "ref_tokens": int(g["token_count"]),
                "cur_tokens": int(buckets[key].positions),
                "max_abs_hit_diff": max_abs,
                "total_l1_hit_diff": total_l1,
            }
        ref_check = ref_diffs

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "completed_units_count": len(completed_units),
        "sets_files_verified": sets_checked,
        "total_observed_positions": int(sum(b.positions for b in buckets.values())),
        "buckets": bucket_summaries,
        "route_map_ref_comparison": ref_check,
    }
