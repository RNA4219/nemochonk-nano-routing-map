#!/usr/bin/env python3
"""Aggregate logical MoE expert IDs captured by a runtime. Requires NumPy."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError as e:
                raise ValueError(f"manifest line {no}: invalid JSON") from e
            if not isinstance(record, dict):
                raise ValueError(f"manifest line {no}: expected object")
            yield no, record


def aggregate(path, expert_count, top_k, low_hits, chunk_tokens=4096):
    if not (1 <= top_k <= expert_count and low_hits >= 0 and chunk_tokens >= 1):
        raise ValueError("invalid expert-count, top-k, low-hits or chunk-tokens")
    counters = {}
    token_counts = defaultdict(int)
    coverage = []
    seen = set()
    seen_paths = set()
    layers = provenance = None
    for no, rec in read_jsonl(path):
        phase, domain, trace_id, name = (rec.get(k) for k in ("phase", "domain", "trace_id", "npy"))
        if phase not in ("prefill", "decode"):
            raise ValueError(f"line {no}: phase must be prefill or decode")
        if not all(isinstance(v, str) and v.strip() for v in (domain, trace_id, name)):
            raise ValueError(f"line {no}: missing domain, trace_id or npy")
        if any(c in domain + trace_id for c in "\t\r\n"):
            raise ValueError(f"line {no}: tabs/newlines not allowed in domain or trace_id")
        if trace_id in seen:
            raise ValueError(f"line {no}: duplicate trace_id")
        seen.add(trace_id)
        full = (path.parent / name).resolve()
        if full in seen_paths:
            raise ValueError(f"line {no}: duplicate npy path")
        seen_paths.add(full)
        lr, pr = rec.get("layer_ids"), rec.get("provenance")
        if not isinstance(lr, list) or not lr or any(type(x) is not int or x < 0 for x in lr) or len(set(lr)) != len(lr):
            raise ValueError(f"line {no}: layer_ids must be unique nonnegative integer IDs in array column order")
        if not isinstance(pr, dict) or not all(isinstance(pr.get(k), str) and pr[k].strip() for k in ("model_revision", "runtime_revision", "run_id", "data_kind")) or pr["data_kind"] not in ("model_trace", "synthetic"):
            raise ValueError(f"line {no}: provenance requires model_revision, runtime_revision, run_id, and data_kind=model_trace|synthetic")
        if layers is None:
            layers, provenance = lr, pr
        if layers != lr or provenance != pr:
            raise ValueError(f"line {no}: mix of layer mappings or provenance in one manifest")
        if full.suffix != ".npy":
            raise ValueError(f"line {no}: expected .npy (not .npz)")
        data = np.load(full, mmap_mode="r", allow_pickle=False)
        if data.ndim != 3 or data.shape[1:] != (len(layers), top_k) or data.shape[0] == 0 or not np.issubdtype(data.dtype, np.integer):
            raise ValueError(f"line {no}: expected nonempty integer tensor [tokens,{len(layers)},{top_k}]")
        local = np.zeros((len(layers), expert_count), dtype=np.int64)
        for a in range(0, len(data), chunk_tokens):
            batch = data[a:a + chunk_tokens]
            if int(batch.min()) < 0 or int(batch.max()) >= expert_count:
                raise ValueError(f"line {no}, token offset {a}: expert ID out of range")
            ordered = np.sort(batch, axis=-1)
            if (ordered[..., 1:] == ordered[..., :-1]).any():
                raise ValueError(f"line {no}, token offset {a}: duplicate expert inside top-k")
            for i in range(len(layers)):
                local[i] += np.bincount(batch[:, i, :].ravel().astype(np.int64), minlength=expert_count)
        keys = [("all", "all", "all"), ("phase", phase, "all"), ("domain", "all", domain), ("phase_domain", phase, domain)]
        for key in keys:
            if key not in counters:
                counters[key] = local.copy()
            else:
                counters[key] += local
            token_counts[key] += len(data)
        all_key = keys[0]
        coverage.append({
            "trace_id": trace_id, "appended_tokens": len(data), "total_tokens": token_counts[all_key],
            "experts_observed_total": int(np.count_nonzero(counters[all_key])),
            "experts_observed_by_layer": [int(x) for x in np.count_nonzero(counters[all_key], axis=1)],
        })
    if layers is None:
        raise ValueError("empty manifest")
    groups = []
    for (scope, phase, domain), m in sorted(counters.items()):
        tokens = token_counts[(scope, phase, domain)]
        if not np.all(np.sum(m, axis=1) == tokens * top_k):
            raise ValueError("internal count invariant failed")
        rows = []
        for layer, hits in zip(layers, m):
            rows.append({
                "layer_id": layer, "counts": hits.tolist(),
                "zero_observed": np.flatnonzero(hits == 0).tolist(),
                "low_observed": np.flatnonzero((hits > 0) & (hits <= low_hits)).tolist(),
            })
        groups.append({"scope": scope, "phase": phase, "domain": domain, "token_count": tokens, "routing_visits": tokens * top_k * len(layers), "layers": rows})
    return {
        "schema": "routed-expert-map/v1", "provenance": provenance, "expert_count": expert_count, "top_k": top_k,
        "layer_ids": layers, "low_hits_inclusive": low_hits,
        "zero_observed_means": "not selected by this workload, not proven unused",
        "coverage_unit": "manifest trace, in manifest order", "groups": groups, "cumulative_coverage": coverage,
    }


def write_outputs(output, result):
    output.mkdir(parents=True, exist_ok=False)
    (output / "expert_map.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "expert_counts.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["scope", "phase", "domain", "layer_id", "expert_id", "hits", "tokens", "share_of_layer_routes"])
        for group in result["groups"]:
            n = group["token_count"]
            for row in group["layers"]:
                for eid, hit in enumerate(row["counts"]):
                    w.writerow([group["scope"], group["phase"], group["domain"], row["layer_id"], eid, hit, n, f"{hit / (n * result['top_k']):.9f}"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path, help="new output directory, never overwritten")
    p.add_argument("--experts", type=int, default=512)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--low-hits", type=int, default=100)
    args = p.parse_args()
    try:
        result = aggregate(args.manifest, args.experts, args.top_k, args.low_hits)
        write_outputs(args.output, result)
    except (OSError, ValueError, OverflowError) as e:
        p.exit(2, f"error: {e}\n")
    print(f"{result['provenance']['data_kind']}: {result['cumulative_coverage'][-1]['total_tokens']} tokens")


if __name__ == "__main__":
    main()
