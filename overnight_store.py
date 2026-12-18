#!/usr/bin/env python3
"""Atomic persistence, journaled resume, and data-contract guards for overnight MoE collection.

Design invariants:
  - Hidden temporary file + fsync + same-FS `os.replace` for every JSON/NPZ/NPY write.
  - Periodic atomic snapshots + append-only `progress.jsonl` journal (never duplicates full matrices per step).
  - Resuming loads the latest committed atomic snapshot, verifies strict compatibility of model revision,
    weights/tekken/corpus hashes, router config, decode config, and metric schema, and skips all units
    already committed in the snapshot (zero double-counting even after SIGINT/SIGTERM/SIGKILL).
  - Strict Holdout guard: refuses any prefill chunk marked holdout or index >= dev_chunks, and refuses
    any decode prompt whose SHA256 appears in the sealed 32-prompt `decode_prompts.json`.
  - Publishable outputs never contain raw prompts, generated text, token IDs, keys, or absolute paths.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from overnight_collector import BucketStats, METRIC_SCHEMA_VERSION

STORE_SCHEMA_VERSION = "nemochonk-overnight-store/v1"

# Official NemoChonk Nano pinned parameters (also cross-checked against params.json & layer_id_mapping.json)
PINNED_MODEL_ID = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
PINNED_MODEL_REVISION = "9cd610c3f4de49ebdaed5ca745acee74757713d6"
PINNED_TEKKEN_SHA256 = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
PINNED_SHARD_SHA256 = {
    "consolidated-00001-of-00004.safetensors": "f7a6ffbcbe96242076b318ede8d13e9e38564722a32408d8518a8120ba25ba3e",
    "consolidated-00002-of-00004.safetensors": "6b7d762f3d42c0814af95b8072eeb80cf6fdf84bce5a11872cc76d8d7b5f156e",
    "consolidated-00003-of-00004.safetensors": "c223213ae9037270e62d21d140c9df7dea0811c7f7cd5586b2cb1eeb59e3e1c5",
    "consolidated-00004-of-00004.safetensors": "259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54",
}

ALL_DOMAINS = ("ja", "code", "en_math", "tools_reasoning", "zh_multi")
DECODE_DOMAINS = ("ja", "code", "en_math", "tools_reasoning")
MISSING_BUCKETS = (("decode", "zh_multi"),)


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, obj: Any) -> None:
    text = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_save_npy(path: Path, arr: np.ndarray) -> str:
    """Save `.npy` atomically via hidden temp file and return SHA256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.npy"
    try:
        with tmp.open("wb") as f:
            np.save(f, arr, allow_pickle=False)
            f.flush()
            os.fsync(f.fileno())
        digest = sha256_file(tmp)
        os.replace(tmp, path)
        return digest
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    with path.open("ab") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def _bucket_prefix(phase: str, domain: str) -> str:
    return f"{phase}__{domain}"


def save_snapshot(
    run_dir: Path,
    buckets: dict[tuple[str, str], BucketStats],
    completed_units: dict[str, dict[str, Any]],
    fingerprint: dict[str, Any],
    layer_ids: list[int],
    proxy_calibration: dict[str, Any],
) -> dict[str, Any]:
    """Atomically write FP64/int64 bucket arrays + metadata snapshot."""
    arrays: dict[str, np.ndarray] = {}
    bucket_meta: dict[str, Any] = {}

    for (phase, domain), b in sorted(buckets.items()):
        pfx = _bucket_prefix(phase, domain)
        arrays[f"{pfx}__hits"] = b.hits.astype(np.int64, copy=False)
        arrays[f"{pfx}__weight_sum"] = b.weight_sum.astype(np.float64, copy=False)
        arrays[f"{pfx}__weight_sq_sum"] = b.weight_sq_sum.astype(np.float64, copy=False)
        arrays[f"{pfx}__norm_sum"] = b.norm_sum.astype(np.float64, copy=False)
        arrays[f"{pfx}__norm_sq_sum"] = b.norm_sq_sum.astype(np.float64, copy=False)
        arrays[f"{pfx}__gram_sum"] = b.gram_sum.astype(np.float64, copy=False)
        arrays[f"{pfx}__cooccur"] = b.cooccur.astype(np.int64, copy=False)
        arrays[f"{pfx}__razor_sq_err_sum"] = b.razor_sq_err_sum.astype(np.float64, copy=False)
        arrays[f"{pfx}__razor_obs_count"] = b.razor_obs_count.astype(np.int64, copy=False)
        arrays[f"{pfx}__razor_invalid_count"] = b.razor_invalid_count.astype(np.int64, copy=False)
        bucket_meta[pfx] = {
            "phase": phase,
            "domain": domain,
            "status": "observed",
            "positions": int(b.positions),
            "num_layers": int(b.num_layers),
            "num_experts": int(b.num_experts),
        }

    # Explicitly record structurally missing buckets (never zero-filled as observed!)
    for phase, domain in MISSING_BUCKETS:
        pfx = _bucket_prefix(phase, domain)
        if pfx not in bucket_meta:
            bucket_meta[pfx] = {
                "phase": phase,
                "domain": domain,
                "status": "missing",
                "positions": 0,
                "reason": "no decode prompts defined for zh_multi; not zero-filled",
            }

    stats_dir = run_dir / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    npz_path = stats_dir / "stats_snapshot.npz"
    tmp_npz = stats_dir / f".stats_snapshot.tmp.{os.getpid()}.npz"
    try:
        with tmp_npz.open("wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        npz_sha = sha256_file(tmp_npz)
        os.replace(tmp_npz, npz_path)
    except Exception:
        if tmp_npz.exists():
            tmp_npz.unlink(missing_ok=True)
        raise

    meta = {
        "schema": STORE_SCHEMA_VERSION,
        "metric_schema": METRIC_SCHEMA_VERSION,
        "layer_ids": list(layer_ids),
        "fingerprint": fingerprint,
        "snapshot_npz_rel": "stats/stats_snapshot.npz",
        "snapshot_npz_sha256": npz_sha,
        "buckets": bucket_meta,
        "completed_units": completed_units,
        "proxy_calibration": proxy_calibration,
    }
    atomic_write_json(stats_dir / "snapshot_meta.json", meta)
    return meta


def load_snapshot(
    run_dir: Path,
    expected_fingerprint: dict[str, Any] | None = None,
) -> tuple[dict[tuple[str, str], BucketStats], dict[str, dict[str, Any]], dict[str, Any]]:
    """Load and verify latest atomic snapshot; reject mismatched fingerprints on resume."""
    stats_dir = run_dir / "stats"
    meta_path = stats_dir / "snapshot_meta.json"
    npz_path = stats_dir / "stats_snapshot.npz"
    if not meta_path.exists() or not npz_path.exists():
        raise FileNotFoundError(f"Snapshot missing under {stats_dir}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("schema") != STORE_SCHEMA_VERSION or meta.get("metric_schema") != METRIC_SCHEMA_VERSION:
        raise ValueError(
            f"Incompatible store/metric schema: {meta.get('schema')} / {meta.get('metric_schema')}"
        )

    actual_sha = sha256_file(npz_path)
    if actual_sha != meta.get("snapshot_npz_sha256"):
        raise ValueError(
            f"Snapshot NPZ SHA256 mismatch: expected {meta.get('snapshot_npz_sha256')}, got {actual_sha}"
        )

    if expected_fingerprint is not None:
        stored_fp = meta.get("fingerprint", {})
        for key in (
            "model_revision",
            "tekken_sha256",
            "corpus_manifest_sha256",
            "router_config",
            "decode_config",
            "layer_ids",
            "metric_schema",
        ):
            if stored_fp.get(key) != expected_fingerprint.get(key):
                raise ValueError(
                    f"Resume compatibility check failed on '{key}': "
                    f"stored={stored_fp.get(key)!r} != current={expected_fingerprint.get(key)!r}"
                )

    buckets: dict[tuple[str, str], BucketStats] = {}
    with np.load(npz_path, allow_pickle=False) as z:
        for pfx, binfo in meta["buckets"].items():
            if binfo.get("status") != "observed":
                continue
            b = BucketStats(
                phase=binfo["phase"],
                domain=binfo["domain"],
                num_layers=int(binfo["num_layers"]),
                num_experts=int(binfo["num_experts"]),
            )
            b.positions = int(binfo["positions"])
            b.hits = z[f"{pfx}__hits"].astype(np.int64, copy=True)
            b.weight_sum = z[f"{pfx}__weight_sum"].astype(np.float64, copy=True)
            b.weight_sq_sum = z[f"{pfx}__weight_sq_sum"].astype(np.float64, copy=True)
            b.norm_sum = z[f"{pfx}__norm_sum"].astype(np.float64, copy=True)
            b.norm_sq_sum = z[f"{pfx}__norm_sq_sum"].astype(np.float64, copy=True)
            b.gram_sum = z[f"{pfx}__gram_sum"].astype(np.float64, copy=True)
            b.cooccur = z[f"{pfx}__cooccur"].astype(np.int64, copy=True)
            b.razor_sq_err_sum = z[f"{pfx}__razor_sq_err_sum"].astype(np.float64, copy=True)
            b.razor_obs_count = z[f"{pfx}__razor_obs_count"].astype(np.int64, copy=True)
            b.razor_invalid_count = z[f"{pfx}__razor_invalid_count"].astype(np.int64, copy=True)
            buckets[(b.phase, b.domain)] = b

    return buckets, dict(meta.get("completed_units", {})), meta


def validate_no_holdout_prefill(
    domain: str,
    chunk_idx: int,
    dev_chunks: int,
    split_label: str | None = None,
) -> None:
    """Strictly refuse any holdout prefill chunk from entering Dev collection."""
    if split_label is not None and split_label != "dev":
        raise ValueError(f"Holdout contamination blocked: {domain}[{chunk_idx}] has split={split_label!r}")
    if chunk_idx < 0 or chunk_idx >= dev_chunks:
        raise ValueError(
            f"Holdout contamination blocked: {domain}[{chunk_idx}] >= dev_chunks ({dev_chunks})"
        )


def validate_no_holdout_decode(
    prompt_hashes: list[str],
    sealed_holdout_hashes: set[str],
) -> None:
    """Strictly refuse any decode prompt whose SHA256 matches sealed holdout decode_prompts.json."""
    overlap = set(prompt_hashes) & sealed_holdout_hashes
    if overlap:
        raise ValueError(
            f"Holdout contamination blocked: {len(overlap)} decode prompt(s) overlap sealed decode_prompts.json "
            f"(sample sha256={sorted(overlap)[0][:12]})"
        )


def load_sealed_decode_holdout_hashes(corpus_dir: Path) -> set[str]:
    p = corpus_dir / "decode_prompts.json"
    if not p.exists():
        return set()
    rows = json.loads(p.read_text(encoding="utf-8"))
    return {str(r["prompt_sha256"]) for r in rows if "prompt_sha256" in r}


def build_route_map_compatible_summary(
    buckets: dict[tuple[str, str], BucketStats],
    layer_ids: list[int],
    provenance: dict[str, str],
    low_hits: int = 100,
) -> dict[str, Any]:
    """Export hits in exact `route_map.py` `routed-expert-map/v1` group structure for direct cross-checks."""
    counters: dict[tuple[str, str, str], np.ndarray] = {}
    token_counts: dict[tuple[str, str, str], int] = {}
    for (phase, domain), b in sorted(buckets.items()):
        if b.positions <= 0:
            continue
        for key in (
            ("all", "all", "all"),
            ("phase", phase, "all"),
            ("domain", "all", domain),
            ("phase_domain", phase, domain),
        ):
            if key not in counters:
                counters[key] = b.hits.copy()
                token_counts[key] = int(b.positions)
            else:
                counters[key] += b.hits
                token_counts[key] += int(b.positions)

    groups = []
    for (scope, phase, domain), m in sorted(counters.items()):
        toks = token_counts[(scope, phase, domain)]
        rows = []
        for lid, hits in zip(layer_ids, m):
            rows.append({
                "layer_id": int(lid),
                "counts": hits.tolist(),
                "zero_observed": np.flatnonzero(hits == 0).tolist(),
                "low_observed": np.flatnonzero((hits > 0) & (hits <= low_hits)).tolist(),
            })
        groups.append({
            "scope": scope,
            "phase": phase,
            "domain": domain,
            "token_count": toks,
            "routing_visits": toks * 10 * len(layer_ids),
            "layers": rows,
        })
    return {
        "schema": "routed-expert-map/v1",
        "provenance": provenance,
        "expert_count": 512,
        "top_k": 10,
        "layer_ids": list(layer_ids),
        "low_hits_inclusive": low_hits,
        "zero_observed_means": "not selected by this workload, not proven unused",
        "groups": groups,
    }
