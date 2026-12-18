#!/usr/bin/env python3
"""Overnight single-pass multi-metric MoE collector, verifier, and CPU map generator CLI.

Subcommands (run from repository root):
  python overnight.py preflight --model-dir "$MODEL_DIR" --work-dir "$WORK_DIR" --out "$RUN_DIR"
  python overnight.py collect   --model-dir "$MODEL_DIR" --work-dir "$WORK_DIR" --out "$RUN_DIR" \
                                --budget-seconds 28800 --reserve-seconds 1800 --decode-batch-size 16 --resume
  python overnight.py verify    --run "$RUN_DIR"
  python overnight.py maps      --run "$RUN_DIR" --keep 480 448 416 384
  python overnight.py evaluate  --model-dir "$MODEL_DIR" --work-dir "$WORK_DIR" --run "$RUN_DIR" --eval-set <path>

Exit codes:
  0 = COMPLETE / PASS
  2 = PARTIAL (budget exhausted or interrupted cleanly; atomic snapshot saved and resumable)
  1 = FAILED
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from overnight_collector import (
    EXPECTED_EXPERTS,
    EXPECTED_LATENT_DIM,
    EXPECTED_ROUTED_SCALE,
    EXPECTED_TOP_K,
    METRIC_SCHEMA_VERSION,
    MoEStatsCollector,
)
from overnight_maps import PruningPolicy, generate_all_maps
from overnight_store import (
    ALL_DOMAINS,
    DECODE_DOMAINS,
    PINNED_MODEL_ID,
    PINNED_MODEL_REVISION,
    PINNED_SHARD_SHA256,
    PINNED_TEKKEN_SHA256,
    append_jsonl,
    atomic_save_npy,
    atomic_write_json,
    build_route_map_compatible_summary,
    load_sealed_decode_holdout_hashes,
    load_snapshot,
    save_snapshot,
    sha256_file,
    validate_no_holdout_decode,
    validate_no_holdout_prefill,
)
from overnight_verify import verify_run

REPO_ROOT = Path(__file__).resolve().parent


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_info() -> dict[str, Any]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
            ).strip()
        )
        return {"git_sha": sha, "git_dirty": dirty}
    except Exception:
        env_sha = os.environ.get("NEMOCHONK_GIT_SHA")
        return {"git_sha": env_sha or "unknown", "git_dirty": None}


def _system_telemetry(out_dir: Path, include_gpu: bool = False) -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    try:
        du = shutil.disk_usage(out_dir if out_dir.exists() else out_dir.parent)
        info["disk_free_gib"] = round(du.free / (1024**3), 2)
        info["disk_total_gib"] = round(du.total / (1024**3), 2)
    except Exception:
        pass
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        kv = {}
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                kv[parts[0].rstrip(":")] = int(parts[1])  # KiB
        if "MemAvailable" in kv:
            info["os_mem_available_gib"] = round(kv["MemAvailable"] / (1024**2), 2)
        if "MemTotal" in kv:
            info["os_mem_total_gib"] = round(kv["MemTotal"] / (1024**2), 2)
        if "SwapFree" in kv and "SwapTotal" in kv:
            info["swap_used_gib"] = round((kv["SwapTotal"] - kv["SwapFree"]) / (1024**2), 2)
            info["swap_total_gib"] = round(kv["SwapTotal"] / (1024**2), 2)
    if include_gpu:
        try:
            import torch

            if torch.cuda.is_available():
                info["cuda_device"] = torch.cuda.get_device_name(0)
                info["gpu_mem_allocated_gib"] = round(torch.cuda.memory_allocated(0) / (1024**3), 2)
                info["gpu_mem_peak_gib"] = round(torch.cuda.max_memory_allocated(0) / (1024**3), 2)
        except Exception:
            pass
    return info


def _load_expected_layer_ids() -> list[int]:
    p = REPO_ROOT / "metadata" / "layer_id_mapping.json"
    if not p.exists():
        raise FileNotFoundError("Missing metadata/layer_id_mapping.json in repository root")
    rows = json.loads(p.read_text(encoding="utf-8"))
    return [int(r["layer_id"]) for r in rows]


def _extract_router_config(params: dict[str, Any]) -> dict[str, Any]:
    moe = params["moe"]
    return {
        "num_experts": int(moe["num_experts"]),
        "top_k": int(moe["num_experts_per_tok"]),
        "latent_dim": int(moe["expert_latent_dim"]),
        "expert_hidden_dim": int(moe["expert_hidden_dim"]),
        "routed_scale": float(moe["routed_scale"]),
        "router_bias_space": str(moe["router_bias_space"]),
        "renorm_strategy": str(moe["renorm_strategy"]),
        "use_load_balancing_bias": bool(moe["use_load_balancing_bias"]),
        "shortcut_moe_pos1": bool(moe["shortcut_moe_pos1"]),
        "hybrid_layer_pattern": str(params["hybrid_layer_pattern"]),
    }


def _check_preflight_core(
    model_dir: Path,
    work_dir: Path,
    out_dir: Path,
    verify_shard_sha256: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Model directory checks
    params_path = model_dir / "params.json"
    tekken_path = model_dir / "tekken.json"
    index_path = model_dir / "consolidated.safetensors.index.json"
    router_cfg = None
    tekken_sha = None
    shard_checks = {}

    if not params_path.exists():
        errors.append("Missing params.json in --model-dir")
    else:
        params = json.loads(params_path.read_text(encoding="utf-8"))
        router_cfg = _extract_router_config(params)
        if router_cfg["num_experts"] != EXPECTED_EXPERTS:
            errors.append(f"Expected {EXPECTED_EXPERTS} experts, got {router_cfg['num_experts']}")
        if router_cfg["top_k"] != EXPECTED_TOP_K:
            errors.append(f"Expected top_k={EXPECTED_TOP_K}, got {router_cfg['top_k']}")
        if router_cfg["latent_dim"] != EXPECTED_LATENT_DIM:
            errors.append(f"Expected latent_dim={EXPECTED_LATENT_DIM}, got {router_cfg['latent_dim']}")
        if abs(router_cfg["routed_scale"] - EXPECTED_ROUTED_SCALE) > 1e-6:
            errors.append(f"Expected routed_scale={EXPECTED_ROUTED_SCALE}, got {router_cfg['routed_scale']}")

    if not tekken_path.exists():
        errors.append("Missing tekken.json in --model-dir")
    else:
        tekken_sha = sha256_file(tekken_path)
        if tekken_sha != PINNED_TEKKEN_SHA256:
            errors.append(f"tekken.json SHA256 mismatch: {tekken_sha} != {PINNED_TEKKEN_SHA256}")

    if not index_path.exists():
        errors.append("Missing consolidated.safetensors.index.json in --model-dir")

    for shard_name, expected_sha in PINNED_SHARD_SHA256.items():
        sp = model_dir / shard_name
        if not sp.exists():
            errors.append(f"Missing model shard: {shard_name}")
            shard_checks[shard_name] = {"present": False}
        else:
            entry: dict[str, Any] = {"present": True, "size_bytes": sp.stat().st_size}
            if verify_shard_sha256:
                actual = sha256_file(sp)
                entry["sha256_ok"] = actual == expected_sha
                if not entry["sha256_ok"]:
                    errors.append(f"Shard {shard_name} SHA256 mismatch")
            else:
                entry["sha256_checked"] = False
            shard_checks[shard_name] = entry

    # 2. Layer ID mapping check
    expected_layer_ids = _load_expected_layer_ids()
    if len(expected_layer_ids) != 28:
        errors.append(f"Expected 28 MoE layers in layer_id_mapping.json, got {len(expected_layer_ids)}")

    # 3. Corpus manifest & local .npy checks
    corpus_dir = work_dir / "corpus"
    corpus_mf_path = corpus_dir / "corpus_manifest.json"
    corpus_mf_sha = None
    corpus_checks: dict[str, Any] = {}
    restoration_hint = None

    if not corpus_mf_path.exists():
        errors.append("Missing corpus/corpus_manifest.json under --work-dir")
        restoration_hint = (
            "Corpus not found under --work-dir/corpus. Recreate with:\n"
            "  python build_corpus.py   # mounts /models (tekken.json) and /work (output dir)\n"
            "  python enrich_tools.py   # enriches tools_reasoning with glaive-function-calling-v2\n"
            "Note: regenerated corpora with different SHA256 must be placed in a separate --out run directory."
        )
    else:
        corpus_mf_sha = sha256_file(corpus_mf_path)
        cmf = json.loads(corpus_mf_path.read_text(encoding="utf-8"))
        dev_tok_total = 0
        hold_tok_total = 0
        for dom, dmeta in cmf.get("domains", {}).items():
            npy_path = corpus_dir / dmeta["npy"]
            if not npy_path.exists():
                errors.append(f"Missing corpus file: corpus/{dmeta['npy']}")
                corpus_checks[dom] = {"present": False}
                continue
            actual_sha = sha256_file(npy_path)
            sha_ok = actual_sha == dmeta["sha256"]
            if not sha_ok:
                errors.append(f"Corpus SHA256 mismatch for {dom}: {actual_sha} != {dmeta['sha256']}")
            arr = np.load(npy_path, mmap_mode="r", allow_pickle=False)
            shape_ok = arr.shape == (int(dmeta["chunks"]), int(cmf["chunk_len"]))
            if not shape_ok:
                errors.append(f"Corpus shape mismatch for {dom}: {arr.shape}")
            dev_tok_total += int(dmeta["dev_tokens"])
            hold_tok_total += int(dmeta["holdout_tokens"])
            corpus_checks[dom] = {
                "present": True,
                "sha256_ok": sha_ok,
                "shape": list(arr.shape),
                "dev_chunks": int(dmeta["dev_chunks"]),
                "holdout_chunks": int(dmeta["holdout_chunks"]),
                "dev_tokens": int(dmeta["dev_tokens"]),
            }
        # Compare against published metadata/corpus_manifest.json if present
        pub_mf = REPO_ROOT / "metadata" / "corpus_manifest.json"
        if pub_mf.exists():
            pub_sha = sha256_file(pub_mf)
            if pub_sha != corpus_mf_sha:
                warnings.append(
                    f"work-dir/corpus/corpus_manifest.json SHA256 ({corpus_mf_sha[:12]}) differs from "
                    f"repo metadata/corpus_manifest.json ({pub_sha[:12]}). Treat as a separate run."
                )
        corpus_checks["_totals"] = {
            "prefill_dev_tokens": dev_tok_total,
            "prefill_holdout_tokens_sealed": hold_tok_total,
            "expected_decode_dev_max_tokens": 64 * 255,
            "expected_standard_dev_positions": dev_tok_total + 64 * 255,
        }

    # Check sealed decode holdout prompt hashes
    sealed_dec_hashes = load_sealed_decode_holdout_hashes(corpus_dir)
    if not sealed_dec_hashes:
        warnings.append("corpus/decode_prompts.json not present; decode holdout overlap guard has 0 sealed hashes")

    telem = _system_telemetry(out_dir, include_gpu=False)
    if telem.get("disk_free_gib", 999) < 10.0:
        errors.append(f"Low free disk space ({telem.get('disk_free_gib')} GiB < 10 GiB)")

    report = {
        "schema": "nemochonk-overnight-preflight/v1",
        "timestamp_utc": _utc_now_iso(),
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "git": _git_info(),
        "model": {
            "model_id": PINNED_MODEL_ID,
            "pinned_revision": PINNED_MODEL_REVISION,
            "tekken_sha256": tekken_sha,
            "router_config": router_cfg,
            "shards": shard_checks,
        },
        "layer_ids": expected_layer_ids,
        "corpus": {
            "manifest_sha256": corpus_mf_sha,
            "domains": corpus_checks,
            "sealed_decode_holdout_prompts": len(sealed_dec_hashes),
        },
        "system": telem,
        "restoration_hint": restoration_hint,
    }
    atomic_write_json(out_dir / "preflight.json", report)
    return report


def _build_interleaved_prefill_units(
    corpus_mf: dict[str, Any],
    max_chunks_per_domain: int | None = None,
) -> list[dict[str, Any]]:
    """Build pilot-first + round-robin interleaved prefill Dev schedule (strictly dev_chunks only!)."""
    per_dom_queues: dict[str, list[dict[str, Any]]] = {}
    for dom in ALL_DOMAINS:
        if dom not in corpus_mf["domains"]:
            continue
        dmeta = corpus_mf["domains"][dom]
        n_dev = int(dmeta["dev_chunks"])
        if max_chunks_per_domain is not None:
            n_dev = min(n_dev, max_chunks_per_domain)
        q = []
        for idx in range(n_dev):
            validate_no_holdout_prefill(dom, idx, int(dmeta["dev_chunks"]), "dev")
            q.append({
                "unit_id": f"prefill:{dom}:{idx:04d}",
                "phase": "prefill",
                "domain": dom,
                "chunk_idx": idx,
                "npy_name": dmeta["npy"],
                "expected_positions": int(corpus_mf["chunk_len"]),
            })
        per_dom_queues[dom] = q

    # Round-robin across domains so pilot (first 5 chunks) covers all 5 domains and PARTIAL stays balanced
    schedule: list[dict[str, Any]] = []
    max_len = max((len(q) for q in per_dom_queues.values()), default=0)
    for step in range(max_len):
        for dom in ALL_DOMAINS:
            q = per_dom_queues.get(dom, [])
            if step < len(q):
                schedule.append(q[step])
    return schedule


def _build_decode_dev_units(
    prompts: list[tuple[str, str]],
    decode_batch_size: int,
    sealed_holdout_hashes: set[str],
    max_batches: int | None = None,
) -> list[dict[str, Any]]:
    """Interleave 4 decode domains into balanced batches and guard against holdout prompt overlap."""
    by_dom: dict[str, list[tuple[str, str, str]]] = {d: [] for d in DECODE_DOMAINS}
    all_hashes = []
    for dom, text in prompts:
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        all_hashes.append(h)
        by_dom[dom].append((dom, text, h))
    validate_no_holdout_decode(all_hashes, sealed_holdout_hashes)

    # Interleave ja, code, en_math, tools_reasoning so every batch (including pilot batch 0!) covers all 4 domains
    interleaved: list[tuple[str, str, str]] = []
    max_n = max(len(v) for v in by_dom.values())
    for i in range(max_n):
        for dom in DECODE_DOMAINS:
            if i < len(by_dom[dom]):
                interleaved.append(by_dom[dom][i])

    units: list[dict[str, Any]] = []
    for b_idx, start in enumerate(range(0, len(interleaved), decode_batch_size)):
        if max_batches is not None and b_idx >= max_batches:
            break
        sl = interleaved[start : start + decode_batch_size]
        units.append({
            "unit_id": f"decode:batch_{b_idx:03d}",
            "phase": "decode",
            "batch_idx": b_idx,
            "seed": 3000 + b_idx,
            "items": sl,  # list of (domain, text, sha256)
            "domains": [x[0] for x in sl],
            "prompt_hashes": [x[2] for x in sl],
        })
    return units


def _conservative_unit_eta(times: list[float], default_sec: float) -> tuple[float, str]:
    if not times:
        return default_sec, "prior_default"
    arr = np.asarray(times, dtype=np.float64)
    if len(arr) < 10:
        return float(arr.max() * 1.2), f"max*1.2 (n={len(arr)})"
    return float(np.quantile(arr, 0.90)), f"p90 (n={len(arr)})"


def run_equivalence_check(runner: Any, layer_ids: list[int]) -> dict[str, Any]:
    """Compare collector OFF vs collector ON on a tiny fixed non-Dev input (excluded from Dev stats)."""
    import torch

    fixed_ids = [1, 3, 21424, 7451, 1033, 4]  # fixed synthetic probe, NOT in Dev corpus
    inp = torch.tensor([fixed_ids], dtype=torch.long, device=runner.device)

    # 1. Collector OFF
    runner.set_moe_collector(None)
    t0 = time.monotonic()
    routes_off, logits_off = runner.forward(inp, state_cache=None, is_decode=False, return_logits=True, last_logit_only=False)
    pf_off_s = time.monotonic() - t0
    dec_gen_off = runner.generate_batch_and_capture(
        [fixed_ids], max_new_tokens=8, temperature=1.0, min_p=0.005, seed=777
    )[0]

    # 2. Collector ON (disposable collector; discarded after check!)
    tmp_collector = MoEStatsCollector(layer_ids=layer_ids, proxy_check_samples=4)
    tmp_collector.begin_unit()
    tmp_collector.set_batch_context("prefill", ["probe"] * len(fixed_ids))
    runner.set_moe_collector(tmp_collector)
    t1 = time.monotonic()
    routes_on, logits_on = runner.forward(inp, state_cache=None, is_decode=False, return_logits=True, last_logit_only=False)
    pf_on_s = time.monotonic() - t1
    tmp_collector.commit_unit()

    # Check fixed-seed batched decode with collector ACTIVE during decode steps
    tmp_collector.begin_unit()
    dec_gen_on = runner.generate_batch_and_capture(
        [fixed_ids], max_new_tokens=8, temperature=1.0, min_p=0.005, seed=777, row_domains=["probe"]
    )[0]
    tmp_collector.abort_unit()
    runner.set_moe_collector(None)

    assert logits_off is not None and logits_on is not None
    route_exact = bool(np.array_equal(routes_off, routes_on))
    max_logit_diff = float((logits_off.float() - logits_on.float()).abs().max().item())
    gen_exact = bool(np.array_equal(dec_gen_off, dec_gen_on))

    return {
        "passed": route_exact and max_logit_diff <= 1e-4 and gen_exact,
        "probe_tokens": len(fixed_ids),
        "prefill_routes_exact_match": route_exact,
        "prefill_max_abs_logit_diff": max_logit_diff,
        "fixed_seed_decode_exact_match": gen_exact,
        "tolerance_max_abs_logit_diff": 1e-4,
        "timing_off_sec": round(pf_off_s, 4),
        "timing_on_sec": round(pf_on_s, 4),
        "excluded_from_dev_stats": True,
    }


def run_collection_loop(
    out_dir: Path,
    prefill_units: list[dict[str, Any]],
    decode_units: list[dict[str, Any]],
    run_prefill_unit_fn: Callable[[dict[str, Any], MoEStatsCollector], tuple[int, float]],
    run_decode_unit_fn: Callable[[dict[str, Any], MoEStatsCollector], tuple[int, float]],
    fingerprint: dict[str, Any],
    layer_ids: list[int],
    budget_seconds: float,
    reserve_seconds: float,
    resume: bool,
    resume_mode: str = "same-night",
    snapshot_every: int = 10,
    tile_tokens: int = 256,
    decode_flush_steps: int = 16,
    clock: Callable[[], float] = time.monotonic,
    t_start: float | None = None,
    equivalence_report: dict[str, Any] | None = None,
    load_seconds: float = 0.0,
) -> tuple[int, dict[str, Any]]:
    """Core budget-aware, pilot-first, interrupt-safe collection loop (injectable for CPU mock-clock tests!)."""
    start_ts = clock() if t_start is None else t_start
    out_dir.mkdir(parents=True, exist_ok=True)
    sets_dir = out_dir / "sets"
    sets_dir.mkdir(parents=True, exist_ok=True)
    journal_path = out_dir / "progress.jsonl"

    collector = MoEStatsCollector(
        layer_ids=layer_ids,
        num_experts=int(fingerprint["router_config"]["num_experts"]),
        top_k=int(fingerprint["router_config"]["top_k"]),
        routed_scale=float(fingerprint["router_config"]["routed_scale"]),
        tile_tokens=tile_tokens,
        decode_flush_steps=decode_flush_steps,
    )

    completed_units: dict[str, dict[str, Any]] = {}
    if resume and (out_dir / "stats" / "snapshot_meta.json").exists():
        loaded_buckets, completed_units, snap_meta = load_snapshot(out_dir, expected_fingerprint=fingerprint)
        collector.buckets = loaded_buckets
        collector.proxy_calibration = dict(snap_meta.get("proxy_calibration", {}))
        append_jsonl(journal_path, {
            "event": "resume_loaded",
            "timestamp_utc": _utc_now_iso(),
            "resume_mode": resume_mode,
            "already_completed_units": len(completed_units),
            "budget_seconds": budget_seconds,
            "reserve_seconds": reserve_seconds,
        })

    # Graceful SIGINT / SIGTERM handling
    stop_requested = {"flag": False, "signal": None}

    def _handle_sig(signum: int, _frame: Any) -> None:
        stop_requested["flag"] = True
        stop_requested["signal"] = signum

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
    try:
        signal.signal(signal.SIGINT, _handle_sig)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _handle_sig)
    except ValueError:
        # Running inside non-main thread (e.g. test runner)
        pass

    # Pilot-first ordering: 1 prefill per domain (first len(ALL_DOMAINS) of interleaved prefill_units),
    # then 1 decode batch, then remaining interleaved prefill units, then remaining decode batches.
    n_pilot_pf = min(len(ALL_DOMAINS), len(prefill_units))
    ordered_units: list[dict[str, Any]] = []
    ordered_units.extend(prefill_units[:n_pilot_pf])
    if decode_units:
        ordered_units.append(decode_units[0])
    ordered_units.extend(prefill_units[n_pilot_pf:])
    if len(decode_units) > 1:
        ordered_units.extend(decode_units[1:])

    pf_times: list[float] = []
    dc_times: list[float] = []
    units_since_snap = 0
    stop_reason: str | None = None
    gpu_seconds_total = 0.0

    try:
        for unit in ordered_units:
            uid = unit["unit_id"]
            if uid in completed_units:
                continue
            if stop_requested["flag"]:
                stop_reason = f"signal_{stop_requested['signal']}"
                break

            elapsed = clock() - start_ts
            work_left = budget_seconds - reserve_seconds - elapsed
            is_pf = unit["phase"] == "prefill"
            est_sec, est_basis = _conservative_unit_eta(pf_times if is_pf else dc_times, 10.0 if is_pf else 120.0)
            if work_left < est_sec:
                stop_reason = f"budget_deadline_reached (work_left={work_left:.1f}s < est_next_unit={est_sec:.1f}s [{est_basis}])"
                break

            # Execute unit with OOM tile-size backoff
            while True:
                collector.begin_unit()
                try:
                    if is_pf:
                        n_pos, unit_gpu_s = run_prefill_unit_fn(unit, collector)
                    else:
                        n_pos, unit_gpu_s = run_decode_unit_fn(unit, collector)
                    sets_arr, row_domains = collector.commit_unit()
                    break
                except RuntimeError as e:
                    collector.abort_unit()
                    if "out of memory" in str(e).lower() and collector.tile_tokens > 32:
                        old_tile = collector.tile_tokens
                        collector.tile_tokens = max(32, old_tile // 2)
                        try:
                            import torch
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except Exception:
                            pass
                        append_jsonl(journal_path, {
                            "event": "oom_retry",
                            "timestamp_utc": _utc_now_iso(),
                            "unit_id": uid,
                            "old_tile_tokens": old_tile,
                            "new_tile_tokens": collector.tile_tokens,
                        })
                        continue
                    raise

            if is_pf:
                pf_times.append(unit_gpu_s)
            else:
                dc_times.append(unit_gpu_s)
            gpu_seconds_total += unit_gpu_s

            # Atomically save sorted ascending uint16 top-10 ID sets for this unit
            safe_fname = uid.replace(":", "__") + ".npy"
            sets_rel = f"sets/{safe_fname}"
            sets_sha = None
            if sets_arr is not None:
                sets_sha = atomic_save_npy(out_dir / sets_rel, sets_arr)

            umeta: dict[str, Any] = {
                "unit_id": uid,
                "phase": unit["phase"],
                "positions": int(n_pos),
                "elapsed_unit_sec": round(unit_gpu_s, 3),
                "sets_npy_rel": sets_rel if sets_arr is not None else None,
                "sets_npy_sha256": sets_sha,
                "tile_tokens": collector.tile_tokens,
            }
            if is_pf:
                umeta["domain"] = unit["domain"]
                umeta["chunk_idx"] = unit["chunk_idx"]
            else:
                umeta["batch_idx"] = unit["batch_idx"]
                umeta["seed"] = unit["seed"]
                umeta["prompt_hashes"] = unit["prompt_hashes"]
                umeta["row_domains"] = row_domains

            completed_units[uid] = umeta
            units_since_snap += 1

            # Compute conservative remaining ETA
            rem_pf = sum(1 for u in prefill_units if u["unit_id"] not in completed_units)
            rem_dc = sum(1 for u in decode_units if u["unit_id"] not in completed_units)
            pf_est, pf_basis = _conservative_unit_eta(pf_times, 10.0)
            dc_est, dc_basis = _conservative_unit_eta(dc_times, 120.0)
            eta_sec = rem_pf * pf_est + rem_dc * dc_est

            append_jsonl(journal_path, {
                "event": "unit_completed",
                "timestamp_utc": _utc_now_iso(),
                "unit_id": uid,
                "phase": unit["phase"],
                "positions": int(n_pos),
                "unit_sec": round(unit_gpu_s, 3),
                "elapsed_total_sec": round(clock() - start_ts, 2),
                "remaining_prefill_units": rem_pf,
                "remaining_decode_units": rem_dc,
                "eta_remaining_sec": round(eta_sec, 1),
                "eta_basis": {"prefill": pf_basis, "decode": dc_basis},
            })

            # Periodic atomic snapshot (always right after pilot finishes, every snapshot_every units, and every decode batch)
            if (not is_pf) or (units_since_snap >= snapshot_every) or (len(completed_units) == n_pilot_pf + (1 if decode_units else 0)):
                save_snapshot(out_dir, collector.buckets, completed_units, fingerprint, layer_ids, collector.proxy_calibration)
                units_since_snap = 0
                print(
                    f"[collect] {uid} ({n_pos} pos, {unit_gpu_s:.2f}s) | "
                    f"done={len(completed_units)}/{len(ordered_units)} "
                    f"(rem pf={rem_pf}, dc={rem_dc}) | elapsed={clock() - start_ts:.1f}s | eta={eta_sec:.1f}s",
                    flush=True,
                )

    finally:
        try:
            signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None and hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, prev_sigterm)
        except ValueError:
            pass

    # Final atomic snapshot of all committed units
    save_snapshot(out_dir, collector.buckets, completed_units, fingerprint, layer_ids, collector.proxy_calibration)

    rem_pf_units = [u for u in prefill_units if u["unit_id"] not in completed_units]
    rem_dc_units = [u for u in decode_units if u["unit_id"] not in completed_units]
    is_complete = (len(rem_pf_units) == 0) and (len(rem_dc_units) == 0) and (stop_reason is None)
    status = "COMPLETE" if is_complete else "PARTIAL"
    exit_code = 0 if is_complete else 2

    missing_by_domain: dict[str, int] = {}
    for u in rem_pf_units:
        k = f"prefill:{u['domain']}"
        missing_by_domain[k] = missing_by_domain.get(k, 0) + 1
    if rem_dc_units:
        missing_by_domain["decode:batches"] = len(rem_dc_units)

    pf_est, pf_basis = _conservative_unit_eta(pf_times, 10.0)
    dc_est, dc_basis = _conservative_unit_eta(dc_times, 120.0)
    remaining_eta_sec = len(rem_pf_units) * pf_est + len(rem_dc_units) * dc_est

    # Export route_map.py-compatible hits JSON for direct cross-checking
    rm_summary = build_route_map_compatible_summary(
        collector.buckets,
        layer_ids,
        provenance={
            "model_revision": str(fingerprint["model_revision"]),
            "runtime_revision": str(fingerprint.get("runtime_revision", "overnight-py-triton")),
            "run_id": str(fingerprint["run_id"]),
            "data_kind": str(fingerprint.get("data_kind", "model_trace")),
        },
    )
    atomic_write_json(out_dir / "route_map_compatible_hits.json", rm_summary)

    run_summary = {
        "schema": "nemochonk-overnight-run/v1",
        "timestamp_utc": _utc_now_iso(),
        "collection_status": status,
        "quality_status": "NOT_EVALUATED",
        "exit_code": exit_code,
        "stop_reason": stop_reason,
        "git": _git_info(),
        "fingerprint": fingerprint,
        "timing": {
            "wall_clock_total_sec": round(clock() - start_ts, 2),
            "model_load_sec": round(load_seconds, 2),
            "gpu_forward_sec": round(gpu_seconds_total, 2),
            "budget_seconds": budget_seconds,
            "reserve_seconds": reserve_seconds,
            "resume_mode": resume_mode if resume else "fresh",
            "remaining_eta_sec": round(remaining_eta_sec, 1),
            "eta_basis": {"prefill": pf_basis, "decode": dc_basis},
        },
        "progress": {
            "completed_prefill_units": len(prefill_units) - len(rem_pf_units),
            "total_prefill_units": len(prefill_units),
            "completed_decode_units": len(decode_units) - len(rem_dc_units),
            "total_decode_units": len(decode_units),
            "missing_units_by_bucket": missing_by_domain,
            "observed_positions_by_bucket": {
                f"{p}:{d}": int(b.positions) for (p, d), b in sorted(collector.buckets.items())
            },
            "total_observed_positions": int(sum(b.positions for b in collector.buckets.values())),
        },
        "equivalence_check": equivalence_report,
        "system": _system_telemetry(out_dir, include_gpu=(load_seconds > 0)),
        "resume_command_template": (
            "python overnight.py collect --model-dir \"$MODEL_DIR\" --work-dir \"$WORK_DIR\" "
            "--out \"$RUN_DIR\" --budget-seconds 28800 --reserve-seconds 1800 --decode-batch-size 16 --resume"
        ),
    }
    atomic_write_json(out_dir / "run.json", run_summary)
    return exit_code, run_summary


def cmd_preflight(args: argparse.Namespace) -> int:
    rep = _check_preflight_core(args.model_dir, args.work_dir, args.out, verify_shard_sha256=args.full_sha256)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0 if rep["passed"] else 1


def cmd_verify(args: argparse.Namespace) -> int:
    rep = verify_run(args.run, route_map_ref=args.route_map_ref, check_sets=not args.skip_sets)
    atomic_write_json(args.run / "verify.json", rep)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0 if rep["passed"] else 1


def cmd_maps(args: argparse.Namespace) -> int:
    policy = PruningPolicy.from_json(args.policy) if args.policy else PruningPolicy()
    if args.min_layer_keep is not None:
        policy.min_layer_keep = args.min_layer_keep
    try:
        rep = generate_all_maps(
            args.run,
            keep_budgets=args.keep,
            policy=policy,
            allow_partial=args.allow_partial,
            maps_subdir=args.maps_subdir,
            skip_subset9=args.skip_subset9,
        )
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"Generated {len(rep['maps_summary'])} maps in {args.run / args.maps_subdir} (status={rep['collection_status']})")
    for row in rep["maps_summary"]:
        print(
            f"  {row['name']:38s} | {row['budget_status']:16s} | kept={row['achievable_kept_slots']:5d} "
            f"| dropped={row['dropped_slots']:4d} | -{row['estimated_mxfp4_saved_gib']:.2f} GiB"
        )
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    pf = _check_preflight_core(args.model_dir, args.work_dir, args.out, verify_shard_sha256=False)
    if not pf["passed"]:
        print("Preflight failed:", file=sys.stderr)
        for err in pf["errors"]:
            print(f"  - {err}", file=sys.stderr)
        if pf.get("restoration_hint"):
            print(pf["restoration_hint"], file=sys.stderr)
        return 1

    # Lazy GPU imports ONLY inside collect!
    import torch
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from eval_pruning_kl import NEW_DECODE_DEV_PROMPTS, PrunableML5Runner

    corpus_dir = args.work_dir / "corpus"
    corpus_mf = json.loads((corpus_dir / "corpus_manifest.json").read_text(encoding="utf-8"))
    sealed_dec_hashes = load_sealed_decode_holdout_hashes(corpus_dir)

    max_pf = 1 if args.smoke else None
    max_dc = 1 if args.smoke else None
    prefill_units = _build_interleaved_prefill_units(corpus_mf, max_chunks_per_domain=max_pf)
    decode_units = _build_decode_dev_units(
        NEW_DECODE_DEV_PROMPTS,
        decode_batch_size=args.decode_batch_size,
        sealed_holdout_hashes=sealed_dec_hashes,
        max_batches=max_dc,
    )

    fingerprint = {
        "model_id": PINNED_MODEL_ID,
        "model_revision": PINNED_MODEL_REVISION,
        "runtime_revision": "mistral5-nemochonk-preview-16916ca8-overnight-v1",
        "run_id": args.run_id or args.out.name,
        "data_kind": "model_trace",
        "metric_schema": METRIC_SCHEMA_VERSION,
        "tekken_sha256": pf["model"]["tekken_sha256"],
        "corpus_manifest_sha256": pf["corpus"]["manifest_sha256"],
        "layer_ids": pf["layer_ids"],
        "router_config": pf["model"]["router_config"],
        "decode_config": {
            "decode_batch_size": args.decode_batch_size,
            "decode_max_tokens": args.decode_max_tokens,
            "temperature": 1.0,
            "top_p": 1.0,
            "min_p": 0.005,
            "eos_id": 2,
            "num_prompts": sum(len(u["items"]) for u in decode_units),
            "smoke": bool(args.smoke),
        },
    }

    t_load0 = time.monotonic()
    runner = PrunableML5Runner(args.model_dir, device="cuda")
    load_sec = time.monotonic() - t_load0

    eq_report = None
    if args.verify_equivalence:
        print("[collect] Running collector ON/OFF equivalence check on fixed probe...", flush=True)
        eq_report = run_equivalence_check(runner, pf["layer_ids"])
        print(f"[collect] Equivalence check: {json.dumps(eq_report)}", flush=True)
        if not eq_report["passed"]:
            print("ERROR: Collector ON/OFF equivalence check failed!", file=sys.stderr)
            return 1

    tok = MistralTokenizer.from_file(str(args.model_dir / "tekken.json"))
    inner = tok.instruct_tokenizer.tokenizer

    # Cache memory-mapped prefill arrays per domain
    pf_arrays: dict[str, np.ndarray] = {
        dom: np.load(corpus_dir / dmeta["npy"], mmap_mode="r", allow_pickle=False)
        for dom, dmeta in corpus_mf["domains"].items()
    }

    def _run_prefill(unit: dict[str, Any], collector: MoEStatsCollector) -> tuple[int, float]:
        dom = unit["domain"]
        cidx = unit["chunk_idx"]
        tok_arr = np.asarray(pf_arrays[dom][cidx], dtype=np.int64)
        inp = torch.from_numpy(tok_arr).unsqueeze(0).to(runner.device)
        collector.set_batch_context("prefill", [dom] * len(tok_arr))
        runner.set_moe_collector(collector)
        ts = time.monotonic()
        try:
            runner.forward(inp, state_cache=None, is_decode=False, return_logits=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        finally:
            runner.set_moe_collector(None)
            collector.clear_batch_context()
        return len(tok_arr), time.monotonic() - ts

    def _run_decode(unit: dict[str, Any], collector: MoEStatsCollector) -> tuple[int, float]:
        pids_list = [
            [1, 3] + inner.encode(text, bos=False, eos=False) + [4]
            for _, text, _ in unit["items"]
        ]
        row_domains = list(unit["domains"])
        runner.set_moe_collector(collector)
        ts = time.monotonic()
        try:
            routes_list = runner.generate_batch_and_capture(
                pids_list,
                max_new_tokens=args.decode_max_tokens,
                temperature=1.0,
                min_p=0.005,
                eos_id=2,
                seed=int(unit["seed"]),
                row_domains=row_domains,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        finally:
            runner.set_moe_collector(None)
            collector.clear_batch_context()
        n_obs = sum(int(len(r)) for r in routes_list)
        return n_obs, time.monotonic() - ts

    exit_code, run_summary = run_collection_loop(
        out_dir=args.out,
        prefill_units=prefill_units,
        decode_units=decode_units,
        run_prefill_unit_fn=_run_prefill,
        run_decode_unit_fn=_run_decode,
        fingerprint=fingerprint,
        layer_ids=pf["layer_ids"],
        budget_seconds=args.budget_seconds,
        reserve_seconds=args.reserve_seconds,
        resume=args.resume,
        resume_mode=args.resume_mode,
        snapshot_every=args.snapshot_every,
        tile_tokens=args.tile_tokens,
        decode_flush_steps=args.decode_flush_steps,
        t_start=t0,
        equivalence_report=eq_report,
        load_seconds=load_sec,
    )

    # Always run automatic verification after snapshot commit
    ref_dev = args.work_dir / "results_dev" / "expert_map.json"
    v_rep = verify_run(args.out, route_map_ref=ref_dev if ref_dev.exists() else None, check_sets=True)
    atomic_write_json(args.out / "verify.json", v_rep)
    if not v_rep["passed"]:
        print(f"ERROR: Verification failed with {len(v_rep['errors'])} error(s)!", file=sys.stderr)
        return 1

    # Auto-generate standard maps when COMPLETE (or when --allow-partial-maps is passed)
    if exit_code == 0 or args.allow_partial_maps:
        policy = PruningPolicy.from_json(args.policy) if args.policy else PruningPolicy()
        generate_all_maps(args.out, keep_budgets=args.keep, policy=policy, allow_partial=(exit_code == 2))

    print(
        f"[collect] Finished status={run_summary['collection_status']} exit={exit_code} "
        f"positions={run_summary['progress']['total_observed_positions']:,} "
        f"wall={run_summary['timing']['wall_clock_total_sec']:.1f}s",
        flush=True,
    )
    return exit_code


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Separate P2 / final evaluation command using existing PrunableML5Runner & evaluate_pruning_kl."""
    if not args.eval_chunks_json.exists():
        print(f"error: eval chunks manifest not found: {args.eval_chunks_json}", file=sys.stderr)
        return 1

    import torch
    from eval_pruning_kl import PrunableML5Runner, evaluate_pruning_kl

    eval_spec = json.loads(args.eval_chunks_json.read_text(encoding="utf-8"))
    eval_chunks: list[tuple[str, np.ndarray]] = []
    for entry in eval_spec["chunks"]:
        arr = np.load(Path(args.eval_chunks_json.parent) / entry["npy"], allow_pickle=False)
        eval_chunks.append((str(entry["domain"]), np.asarray(arr[int(entry["index"])], dtype=np.int32)))

    maps_dir = args.run / "maps"
    map_files = [maps_dir / f"{m}.json" for m in args.maps] if args.maps else sorted(maps_dir.glob("*_k*.json"))
    if not map_files:
        print("error: no candidate map JSONs found", file=sys.stderr)
        return 1

    configs: list[tuple[str, np.ndarray]] = []
    for mf in map_files:
        obj = json.loads(mf.read_text(encoding="utf-8"))
        lids = obj["layer_ids"]
        mask = np.zeros((len(lids), 512), dtype=bool)
        for i, lid in enumerate(lids):
            mask[i, obj["keep_experts"][str(lid)]] = True
        configs.append((obj["name"], mask))

    t0 = time.monotonic()
    runner = PrunableML5Runner(args.model_dir, device="cuda")
    t_eval = time.monotonic()
    res = evaluate_pruning_kl(runner, eval_chunks, configs)
    out = {
        "schema": "nemochonk-overnight-eval/v1",
        "timestamp_utc": _utc_now_iso(),
        "eval_split": eval_spec.get("split", "independent"),
        "load_sec": round(t_eval - t0, 2),
        "eval_sec": round(time.monotonic() - t_eval, 2),
        "num_configs": len(configs),
        "kl_results": res,
        "generation_tasks": "NOT_EVALUATED",
    }
    atomic_write_json(args.out, out)
    print(f"Saved evaluation report to {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_pre = sub.add_parser("preflight", help="Verify model, corpus hashes, layer IDs, and system headroom")
    sp_pre.add_argument("--model-dir", type=Path, required=True)
    sp_pre.add_argument("--work-dir", type=Path, required=True)
    sp_pre.add_argument("--out", type=Path, required=True)
    sp_pre.add_argument("--full-sha256", action="store_true", help="Hash all 4 safetensors shards (~60 GiB)")

    sp_col = sub.add_parser("collect", help="Run budget-managed single-pass overnight Dev collection")
    sp_col.add_argument("--model-dir", type=Path, required=True)
    sp_col.add_argument("--work-dir", type=Path, required=True)
    sp_col.add_argument("--out", type=Path, required=True)
    sp_col.add_argument("--budget-seconds", type=float, default=28800.0)
    sp_col.add_argument("--reserve-seconds", type=float, default=1800.0)
    sp_col.add_argument("--decode-batch-size", type=int, default=16)
    sp_col.add_argument("--decode-max-tokens", type=int, default=256)
    sp_col.add_argument("--tile-tokens", type=int, default=256)
    sp_col.add_argument("--decode-flush-steps", type=int, default=16)
    sp_col.add_argument("--snapshot-every", type=int, default=10)
    sp_col.add_argument("--resume", action="store_true")
    sp_col.add_argument("--resume-mode", choices=["same-night", "next-day"], default="same-night")
    sp_col.add_argument("--run-id", type=str, default=None)
    sp_col.add_argument("--keep", type=int, nargs="+", default=[480, 448, 416, 384])
    sp_col.add_argument("--policy", type=Path, default=None)
    sp_col.add_argument("--smoke", action="store_true", help="Run 1 prefill chunk/domain + 1 decode batch only")
    sp_col.add_argument("--verify-equivalence", action="store_true", help="Run collector ON/OFF equivalence check before Dev")
    sp_col.add_argument("--allow-partial-maps", action="store_true")

    sp_ver = sub.add_parser("verify", help="Verify all mathematical invariants and saved top-10 ID sets (CPU)")
    sp_ver.add_argument("--run", type=Path, required=True)
    sp_ver.add_argument("--route-map-ref", type=Path, default=None)
    sp_ver.add_argument("--skip-sets", action="store_true")

    sp_map = sub.add_parser("maps", help="Regenerate single-metric & composite pruning maps on CPU (no GPU/model)")
    sp_map.add_argument("--run", type=Path, required=True)
    sp_map.add_argument("--keep", type=int, nargs="+", default=[480, 448, 416, 384])
    sp_map.add_argument("--policy", type=Path, default=None)
    sp_map.add_argument("--min-layer-keep", type=int, default=None)
    sp_map.add_argument("--maps-subdir", type=str, default="maps")
    sp_map.add_argument("--skip-subset9", action="store_true")
    sp_map.add_argument("--allow-partial", action="store_true")

    sp_ev = sub.add_parser("evaluate", help="Evaluate candidate maps on an independent selection/eval split (GPU)")
    sp_ev.add_argument("--model-dir", type=Path, required=True)
    sp_ev.add_argument("--work-dir", type=Path, required=True)
    sp_ev.add_argument("--run", type=Path, required=True)
    sp_ev.add_argument("--eval-chunks-json", type=Path, required=True)
    sp_ev.add_argument("--maps", type=str, nargs="*", default=None)
    sp_ev.add_argument("--out", type=Path, required=True)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "preflight":
        return cmd_preflight(args)
    if args.cmd == "collect":
        return cmd_collect(args)
    if args.cmd == "verify":
        return cmd_verify(args)
    if args.cmd == "maps":
        return cmd_maps(args)
    if args.cmd == "evaluate":
        return cmd_evaluate(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
