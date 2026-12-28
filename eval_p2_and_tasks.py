#!/usr/bin/env python3
"""P2 candidate selection, targeted boundary-swap search, sealed fresh KL eval,
real 4-domain generation task benchmark, and in-memory physical pruning benchmark.

Strictly separates:
  - Stage A: P2 Selection & Targeted Boundary-Swap Search (uses `selection_split` ONLY)
  - Stage B: Sealed Final Fresh KL / ΔNLL / Top-1 / Top-5 / Coverage (`final_kl_split`,
             separating `tools_official` from `tools_legacy`)
  - Stage C: Real Autoregressive Generation Task Benchmark (`128` items = 32 × 4 domains:
             JA Belebele, Code MBPP sanitized, EN Math GSM8K test, Official Mistral v15 Tools)
             with item-level paired bootstrap 95% one-sided CI + Holm-Bonferroni multiplicity
  - Stage D: Non-destructive in-memory physical expert compaction (actual VRAM & tok/s vs estimate)

All pure-Python graders, parsers, boundary-swap helpers, and physical compaction helpers
are importable without GPU so they are unit-tested on CPU in `tests/test_p2_and_tasks.py`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from overnight_maps import (
    EXPERT_BYTES_PER_LAYER,
    PruningPolicy,
    compute_bucket_metrics,
    paired_bootstrap_noninferiority,
)
from overnight_store import atomic_write_json, atomic_write_text, load_snapshot

BOS_ID = 1
EOS_ID = 2
TOOL_CALLS_ID = 9
ARGS_ID = 32
THINK_START_ID = 34
THINK_END_ID = 35


# ==============================================================================
# Pure-Python / CPU-testable Task Graders & Mistral v15 Tool-Call Parser
# ==============================================================================


def strip_think_tokens(gen_ids: list[int]) -> list[int]:
    """Return token IDs strictly after the last [/THINK] (id=35), or all tokens if absent."""
    if THINK_END_ID in gen_ids:
        last_pos = len(gen_ids) - 1 - gen_ids[::-1].index(THINK_END_ID)
        return gen_ids[last_pos + 1 :]
    return list(gen_ids)


def strip_think_text(text: str) -> str:
    """Fallback text stripper when grading plain decoded strings."""
    if "[/THINK]" in text:
        return text.split("[/THINK]")[-1].strip()
    return text.strip()


def grade_ja_mcqa(decoded_after_think: str, expected_letter: str) -> tuple[bool, str | None]:
    """Parse final A/B/C/D choice from Japanese Belebele response."""
    txt = strip_think_text(decoded_after_think)
    patterns = [
        r"(?:最終回答|回答|答え|正解|Answer)\s*[:：]\s*\*{0,2}\s*([A-D])\b",
        r"\b([A-D])\s*[\.。\)）]?\s*$",
    ]
    pred = None
    for pat in patterns:
        matches = re.findall(pat, txt, flags=re.IGNORECASE | re.MULTILINE)
        if matches:
            pred = matches[-1].upper()
            break
    if pred is None:
        # Last standalone A/B/C/D token in last 3 non-empty lines
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        tail = "\n".join(lines[-3:])
        m = re.findall(r"\b([A-D])\b", tail)
        if m:
            pred = m[-1].upper()
    return (pred == expected_letter.upper()), pred


def grade_gsm8k_numeric(decoded_after_think: str, expected_number: str) -> tuple[bool, str | None]:
    """Extract final numeric answer from GSM8K response and compare numerically."""
    txt = strip_think_text(decoded_after_think)
    patterns = [
        r"(?:Final Answer|final answer|Answer|####)\s*[:：]?\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)",
        r"\\boxed\{\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)\s*\}",
    ]
    pred_str = None
    for pat in patterns:
        matches = re.findall(pat, txt, flags=re.IGNORECASE)
        if matches:
            pred_str = matches[-1].replace(",", "")
            break
    if pred_str is None:
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", txt)
        if nums:
            pred_str = nums[-1].replace(",", "")
    if pred_str is None:
        return False, None
    try:
        gold_val = float(expected_number.replace(",", ""))
        pred_val = float(pred_str)
        ok = math.isfinite(pred_val) and abs(pred_val - gold_val) <= 1e-4 * max(1.0, abs(gold_val))
        return ok, pred_str
    except ValueError:
        return False, pred_str


def extract_python_code(decoded_after_think: str) -> str:
    """Extract Python code block from model output after [/THINK]."""
    txt = strip_think_text(decoded_after_think)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer the last fenced block containing `def `
        for b in reversed(blocks):
            if "def " in b:
                return b.strip()
        return blocks[-1].strip()
    # Fallback: from first `def ` or `import ` line onward
    lines = txt.splitlines()
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith(("def ", "import ", "from ")):
            return "\n".join(lines[i:]).strip()
    return txt.strip()


def grade_mbpp_code(
    decoded_after_think: str,
    test_imports: list[str],
    test_list: list[str],
    timeout_sec: float = 3.0,
) -> tuple[bool, str]:
    """Execute extracted Python code + MBPP unit tests in an isolated subprocess."""
    code = extract_python_code(decoded_after_think)
    if not code:
        return False, "empty_code"
    script_parts = list(test_imports) + [code] + list(test_list)
    full_script = "\n\n".join(script_parts) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(full_script)
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if proc.returncode == 0:
            return True, "pass"
        err = (proc.stderr or proc.stdout or "nonzero").strip().splitlines()
        return False, err[-1][:160] if err else "nonzero"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, f"runner_error:{type(e).__name__}"
    finally:
        tmp_path.unlink(missing_ok=True)


def parse_mistral_v15_tool_call_from_ids(
    gen_ids: list[int],
    decode_fn: Any,
) -> tuple[str | None, dict[str, Any] | None]:
    """Parse official Mistral v15 `[TOOL_CALLS] <name> [ARGS] <json>` directly from generated token IDs."""
    tail = strip_think_tokens(gen_ids)
    # Remove trailing EOS
    while tail and tail[-1] == EOS_ID:
        tail.pop()
    if TOOL_CALLS_ID in tail:
        tc_idx = tail.index(TOOL_CALLS_ID)
        after_tc = tail[tc_idx + 1 :]
        if ARGS_ID in after_tc:
            arg_idx = after_tc.index(ARGS_ID)
            name_ids = after_tc[:arg_idx]
            rest_ids = after_tc[arg_idx + 1 :]
            # Stop at next control token (e.g. another TOOL_CALLS or EOS)
            for stop_i, tid in enumerate(rest_ids):
                if tid in (EOS_ID, TOOL_CALLS_ID):
                    rest_ids = rest_ids[:stop_i]
                    break
            tname = str(decode_fn(name_ids)).strip()
            args_str = str(decode_fn(rest_ids)).strip()
            try:
                args_obj = json.loads(args_str)
                if isinstance(args_obj, dict):
                    return tname, args_obj
            except Exception:
                # Try balanced JSON decode
                try:
                    dec = json.JSONDecoder()
                    pos = args_str.find("{")
                    if pos != -1:
                        args_obj, _ = dec.raw_decode(args_str, pos)
                        if isinstance(args_obj, dict):
                            return tname, args_obj
                except Exception:
                    return tname, None
            return tname, None
    # Fallback: plain JSON tool call text
    txt = str(decode_fn(tail)).strip()
    m = re.search(r'"name"\s*:\s*"([^"]+)"', txt)
    if m:
        tname = m.group(1)
        try:
            dec = json.JSONDecoder()
            pos = txt.find("{")
            if pos != -1:
                obj, _ = dec.raw_decode(txt, pos)
                if isinstance(obj, dict) and isinstance(obj.get("arguments"), dict):
                    return tname, obj["arguments"]
        except Exception:
            pass
        return tname, None
    return None, None


def _normalize_arg_val(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        return v.strip().lower()
    if isinstance(v, dict):
        return {str(k).strip().lower(): _normalize_arg_val(val) for k, val in v.items()}
    if isinstance(v, list):
        return [_normalize_arg_val(x) for x in v]
    return v


def grade_official_tool_call(
    pred_name: str | None,
    pred_args: dict[str, Any] | None,
    expected_name: str,
    expected_args: dict[str, Any],
) -> tuple[bool, bool]:
    """Return `(name_ok, full_exact_ok)` for official tool calling evaluation."""
    name_ok = (pred_name is not None) and (pred_name.strip() == expected_name.strip())
    if not name_ok or not isinstance(pred_args, dict):
        return name_ok, False
    norm_pred = _normalize_arg_val(pred_args)
    norm_exp = _normalize_arg_val(expected_args)
    if set(norm_pred.keys()) != set(norm_exp.keys()):
        return True, False
    for k, ev in norm_exp.items():
        pv = norm_pred[k]
        if isinstance(ev, float) and isinstance(pv, float):
            if abs(ev - pv) > 1e-4:
                return True, False
        elif pv != ev:
            return True, False
    return True, True


# ==============================================================================
# Targeted Boundary-Swap Proposal Logic (CPU-testable, Section 6.6)
# ==============================================================================


def propose_boundary_swap(
    cur_keep_mask: np.ndarray,
    disputed_mask: np.ndarray,
    protected_mask: np.ndarray,
    abstain_mask: np.ndarray,
    restore_priority: np.ndarray,
    drop_priority: np.ndarray,
    swap_size: int = 32,
    min_layer_keep: int = 128,
    tried_restore: set[tuple[int, int]] | None = None,
    tried_drop: set[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, list[tuple[int, int]], list[tuple[int, int]]]:
    """Propose a same-budget swap of `swap_size` disputed dropped experts with kept non-protected experts.

    - Restores `swap_size` currently-dropped disputed slots with HIGHEST `restore_priority`
      (e.g., high RAZOR or REAP score where metrics strongly disagreed).
    - Drops `swap_size` currently-kept non-protected, non-abstained slots with LOWEST `drop_priority`
      while strictly honoring `min_layer_keep` per layer.
    - Guarantees exact same total kept slots!
    """
    nl, ne = cur_keep_mask.shape
    tried_r = tried_restore or set()
    tried_d = tried_drop or set()

    # Candidate restores: currently dropped & disputed
    r_cands = []
    for l, e in np.argwhere((~cur_keep_mask) & disputed_mask):
        li, ei = int(l), int(e)
        if (li, ei) not in tried_r and math.isfinite(float(restore_priority[li, ei])):
            r_cands.append((float(restore_priority[li, ei]), li, ei))
    r_cands.sort(key=lambda x: (-x[0], x[1], x[2]))

    # Candidate drops: currently kept & NOT protected & NOT abstained
    d_cands = []
    for l, e in np.argwhere(cur_keep_mask & (~protected_mask) & (~abstain_mask)):
        li, ei = int(l), int(e)
        if (li, ei) not in tried_d and math.isfinite(float(drop_priority[li, ei])):
            d_cands.append((float(drop_priority[li, ei]), li, ei))
    d_cands.sort(key=lambda x: (x[0], x[1], x[2]))

    new_mask = cur_keep_mask.copy()
    layer_counts = new_mask.sum(axis=1).astype(np.int64)
    restored: list[tuple[int, int]] = []
    dropped: list[tuple[int, int]] = []

    r_idx = 0
    d_idx = 0
    while len(restored) < swap_size and r_idx < len(r_cands) and d_idx < len(d_cands):
        _, rl, re_i = r_cands[r_idx]
        r_idx += 1
        # Find next valid drop respecting min_layer_keep (taking pending restore into account)
        picked_d = None
        while d_idx < len(d_cands):
            _, dl, de_i = d_cands[d_idx]
            d_idx += 1
            if (dl, de_i) == (rl, re_i):
                continue
            eff_count = layer_counts[dl] + (1 if dl == rl else 0)
            if eff_count - 1 < min_layer_keep:
                continue
            picked_d = (dl, de_i)
            break
        if picked_d is None:
            break
        dl, de_i = picked_d
        new_mask[rl, re_i] = True
        new_mask[dl, de_i] = False
        layer_counts[rl] += 1
        layer_counts[dl] -= 1
        restored.append((rl, re_i))
        dropped.append((dl, de_i))

    assert int(new_mask.sum()) == int(cur_keep_mask.sum()), "Swap violated exact budget!"
    return new_mask, restored, dropped


# ==============================================================================
# Non-Destructive In-Memory Physical Expert Compaction (CPU- & GPU-testable!)
# ==============================================================================


def compact_moe_block_tensors_in_memory(
    blk_tensors: dict[str, Any],
    layer_keep_indices: list[int],
) -> dict[str, Any]:
    """Return a compacted tensor dict keeping ONLY `layer_keep_indices` routed experts.

    Slices `gate.weight`, `router_biases`, `experts_w1_q`, `experts_w1_s`,
    `experts_w2_q`, `experts_w2_s` along dim 0 without touching any disk weights.
    """
    import torch

    idx = torch.tensor(layer_keep_indices, dtype=torch.long, device=blk_tensors["gate.weight"].device)
    out = dict(blk_tensors)
    for k in ("gate.weight", "router_biases", "experts_w1_q", "experts_w1_s", "experts_w2_q", "experts_w2_s"):
        out[k] = blk_tensors[k].index_select(0, idx).contiguous()
    return out


# ==============================================================================
# GPU Evaluation Helpers (Lazy torch imports)
# ==============================================================================


def load_mask_from_map_json(path: Path) -> tuple[str, np.ndarray, dict[str, Any]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    lids = obj["layer_ids"]
    mask = np.zeros((len(lids), 512), dtype=bool)
    for i, lid in enumerate(lids):
        mask[i, obj["keep_experts"][str(lid)]] = True
    return str(obj["name"]), mask, obj


def load_chunks_from_manifest(manifest_path: Path) -> list[tuple[str, np.ndarray]]:
    mf = json.loads(manifest_path.read_text(encoding="utf-8"))
    cache: dict[str, np.ndarray] = {}
    out: list[tuple[str, np.ndarray]] = []
    for entry in mf["chunks"]:
        fn = entry["npy"]
        if fn not in cache:
            cache[fn] = np.load(manifest_path.parent / fn, allow_pickle=False)
        out.append((str(entry["domain"]), np.asarray(cache[fn][int(entry["index"])], dtype=np.int32)))
    return out


def evaluate_kl_and_coverage(
    runner: Any,
    eval_chunks: list[tuple[str, np.ndarray]],
    configs: list[tuple[str, np.ndarray]],
    baseline_cache: dict[int, tuple[Any, Any, np.ndarray]] | None = None,
) -> tuple[dict[str, Any], dict[int, tuple[Any, Any, np.ndarray]]]:
    """Evaluate KL(P_orig || P_cand), ΔNLL, Top-1, Top-5, and exact routing coverage per domain.

    Returns `(results_dict, baseline_cache)` so baseline logits/routes can be reused across trials!
    """
    import torch
    import torch.nn.functional as F

    # Chunk-outer-loop uses ZERO extra RAM for logits (only 1 chunk logits in memory at a time!)
    if baseline_cache is None:
        baseline_cache = {}
    runner.set_moe_collector(None)
    all_domains = sorted({d for d, _ in eval_chunks})
    acc: dict[str, dict[str, dict[str, float]]] = {}
    for name, _ in configs:
        acc[name] = {
            d: {
                "positions": 0.0,
                "kl_sum": 0.0,
                "nll_base_sum": 0.0,
                "nll_cand_sum": 0.0,
                "top1_match": 0.0,
                "top5_match": 0.0,
                "route_visits": 0.0,
                "route_kept": 0.0,
            }
            for d in all_domains
        }

    for ci, (dom, tok_arr) in enumerate(eval_chunks):
        inp = torch.from_numpy(tok_arr.astype(np.int64)).unsqueeze(0).to(runner.device)
        targets = inp[0, 1:]  # [L-1]

        runner.set_keep_mask(None)
        routes_b, logits_b = runner.forward(
            inp, state_cache=None, is_decode=False, return_logits=True, last_logit_only=False
        )
        assert logits_b is not None
        logp_b = F.log_softmax(logits_b[0, :-1].float(), dim=-1)  # [L-1, V]
        p_b = logp_b.exp()
        top1_b = logp_b.argmax(dim=-1)
        top5_b = torch.topk(logp_b, k=5, dim=-1).indices
        nll_b = -logp_b.gather(-1, targets.unsqueeze(-1)).squeeze(-1).sum().item()
        n_pos = float(targets.numel())
        # routes_b shape: [1, L, 28, 10] -> [L, 28, 10]
        rb = routes_b[0]

        for name, mask in configs:
            # Exact routing coverage on baseline top-10 routes
            kept_hits = float(mask[np.arange(mask.shape[0])[None, :, None], rb].sum())
            total_visits = float(rb.size)

            runner.set_keep_mask(mask)
            _, logits_c = runner.forward(
                inp, state_cache=None, is_decode=False, return_logits=True, last_logit_only=False
            )
            assert logits_c is not None
            logp_c = F.log_softmax(logits_c[0, :-1].float(), dim=-1)
            kl_sum = (p_b * (logp_b - logp_c)).sum().item()
            nll_c = -logp_c.gather(-1, targets.unsqueeze(-1)).squeeze(-1).sum().item()
            top1_c = logp_c.argmax(dim=-1)
            t1_m = float((top1_c == top1_b).sum().item())
            t5_m = float((top5_b == top1_c.unsqueeze(-1)).any(dim=-1).sum().item())

            d_acc = acc[name][dom]
            d_acc["positions"] += n_pos
            d_acc["kl_sum"] += kl_sum
            d_acc["nll_base_sum"] += nll_b
            d_acc["nll_cand_sum"] += nll_c
            d_acc["top1_match"] += t1_m
            d_acc["top5_match"] += t5_m
            d_acc["route_visits"] += total_visits
            d_acc["route_kept"] += kept_hits

            del logits_c, logp_c
        del logits_b, logp_b, p_b

    runner.set_keep_mask(None)

    def _summarize(bucket_list: list[str], name: str) -> dict[str, Any]:
        pos = sum(acc[name][d]["positions"] for d in bucket_list if d in acc[name])
        if pos <= 0:
            return {}
        kl = sum(acc[name][d]["kl_sum"] for d in bucket_list if d in acc[name]) / pos
        nll_b = sum(acc[name][d]["nll_base_sum"] for d in bucket_list if d in acc[name]) / pos
        nll_c = sum(acc[name][d]["nll_cand_sum"] for d in bucket_list if d in acc[name]) / pos
        t1 = sum(acc[name][d]["top1_match"] for d in bucket_list if d in acc[name]) / pos
        t5 = sum(acc[name][d]["top5_match"] for d in bucket_list if d in acc[name]) / pos
        rv = sum(acc[name][d]["route_visits"] for d in bucket_list if d in acc[name])
        rk = sum(acc[name][d]["route_kept"] for d in bucket_list if d in acc[name])
        return {
            "positions": int(pos),
            "kl_div": round(kl, 6),
            "nll_base": round(nll_b, 6),
            "nll_cand": round(nll_c, 6),
            "delta_nll": round(nll_c - nll_b, 6),
            "top1_match": round(t1, 6),
            "top5_match": round(t5, 6),
            "route_coverage": round(rk / max(rv, 1.0), 6),
        }

    out: dict[str, Any] = {}
    nat4 = [d for d in ("ja", "code", "en_math", "zh_multi") if d in all_domains]
    off5 = [d for d in ("ja", "code", "en_math", "zh_multi", "tools_official") if d in all_domains]
    for name, mask in configs:
        dropped = int((~mask).sum())
        out[name] = {
            "kept_slots": int(mask.sum()),
            "dropped_slots": dropped,
            "est_saved_gib": round(dropped * EXPERT_BYTES_PER_LAYER / (1024**3), 3),
            "per_domain": {d: _summarize([d], name) for d in all_domains},
            "natural4_overall": _summarize(nat4, name),
            "official5_overall": _summarize(off5, name),
            "all_domains_overall": _summarize(all_domains, name),
        }
    return out, baseline_cache


def generate_batch_greedy(
    runner: Any,
    prompt_list: list[list[int]],
    max_new_tokens: int = 320,
    eos_id: int = EOS_ID,
) -> tuple[list[list[int]], list[bool]]:
    """Zero-left-padding greedy batched autoregressive decode on `PrunableML5Runner`."""
    import torch
    import torch.nn.functional as F
    from ml5_capture import (
        clamped_relu2,
        gated_delta_rule_step_torch,
        group_rms_norm_gated_silu,
        wide_read_norm,
        wide_write,
    )

    with torch.inference_mode():
        bsz = len(prompt_list)
        runner.set_moe_collector(None)

        per_seq_caches: list[dict[int, Any]] = []
        first_logits = []
        prompt_lens = []
        for pids in prompt_list:
            c: dict[int, Any] = {}
            inp = torch.tensor([pids], dtype=torch.long, device=runner.device)
            _, lg = runner.forward(inp, state_cache=c, is_decode=False, return_logits=True, last_logit_only=True)
            per_seq_caches.append(c)
            first_logits.append(lg[0, 0])
            prompt_lens.append(len(pids))

        max_plen = max(prompt_lens)
        batched_cache: dict[int, Any] = {}
        for blk in runner.blocks:
            bidx = blk.block_idx
            if blk.mixer_type == "linear_attention":
                batched_cache[bidx] = {
                    "q_conv": torch.cat([c[bidx]["q_conv"] for c in per_seq_caches], dim=0),
                    "k_conv": torch.cat([c[bidx]["k_conv"] for c in per_seq_caches], dim=0),
                    "v_conv": torch.cat([c[bidx]["v_conv"] for c in per_seq_caches], dim=0),
                    "ssm": torch.cat([c[bidx]["ssm"] for c in per_seq_caches], dim=0),
                }
            else:
                ks, vs = [], []
                for i, c in enumerate(per_seq_caches):
                    k_i, v_i = c[bidx]
                    pad_l = max_plen - prompt_lens[i]
                    if pad_l > 0:
                        k_i = F.pad(k_i, (0, 0, pad_l, 0))
                        v_i = F.pad(v_i, (0, 0, pad_l, 0))
                    ks.append(k_i)
                    vs.append(v_i)
                batched_cache[bidx] = (torch.cat(ks, dim=0), torch.cat(vs, dim=0))

        kv_valid = torch.zeros((bsz, max_plen), dtype=torch.bool, device=runner.device)
        for i, pl in enumerate(prompt_lens):
            kv_valid[i, max_plen - pl :] = True

        next_toks = torch.stack(first_logits, dim=0).argmax(dim=-1)  # [B]
        generated: list[list[int]] = [[int(t)] for t in next_toks.tolist()]
        finished = next_toks == eos_id

        for _ in range(max_new_tokens - 1):
            if bool(finished.all().item()):
                break
            kv_valid = torch.cat([kv_valid, torch.ones((bsz, 1), dtype=torch.bool, device=runner.device)], dim=1)
            attn_mask = kv_valid[:, None, None, :]

            step_inp = next_toks.unsqueeze(1)
            x = F.embedding(step_inp, runner.tok_embeddings)
            streams = x.repeat(1, 1, runner.num_streams)

            for blk in runner.blocks:
                t = blk.tensors
                bidx = blk.block_idx
                mixer_in = wide_read_norm(
                    streams, t["attention_connection.reader.read_logit"], t["attention_norm.weight"], runner.norm_eps
                )
                shortcut_in = (
                    wide_read_norm(
                        streams, t["shortcut_moe_reader.read_logit"], t["shortcut_moe_pre_norm.weight"], runner.norm_eps
                    )
                    if blk.ffn_type == "moe"
                    else None
                )
                if blk.mixer_type == "linear_attention":
                    q = F.linear(mixer_in, t["attention.wq.weight"])
                    k = F.linear(mixer_in, t["attention.wk.weight"])
                    v = F.linear(mixer_in, t["attention.wv.weight"])
                    gate = F.linear(mixer_in, t["attention.wo_gate.weight"])
                    decay = F.linear(mixer_in, t["attention.w_decay.weight"])
                    beta_logits = F.linear(mixer_in, t["attention.w_beta.weight"])
                    qw = t["attention.q_conv1d.weight"].reshape(-1, 1, runner.gdp_conv_k)
                    kw = t["attention.k_conv1d.weight"].reshape(-1, 1, runner.gdp_conv_k)
                    vw = t["attention.v_conv1d.weight"].reshape(-1, 1, runner.gdp_conv_k)
                    cstate = batched_cache[bidx]
                    q_win = torch.cat([cstate["q_conv"], q.transpose(1, 2)], dim=-1)
                    k_win = torch.cat([cstate["k_conv"], k.transpose(1, 2)], dim=-1)
                    v_win = torch.cat([cstate["v_conv"], v.transpose(1, 2)], dim=-1)
                    cstate["q_conv"] = q_win[:, :, 1:].contiguous()
                    cstate["k_conv"] = k_win[:, :, 1:].contiguous()
                    cstate["v_conv"] = v_win[:, :, 1:].contiguous()
                    q = F.silu((q_win.float() * qw.squeeze(1).float()).sum(dim=-1)).to(q.dtype).unsqueeze(1)
                    k = F.silu((k_win.float() * kw.squeeze(1).float()).sum(dim=-1)).to(k.dtype).unsqueeze(1)
                    v = F.silu((v_win.float() * vw.squeeze(1).float()).sum(dim=-1)).to(v.dtype).unsqueeze(1)
                    q = q.view(bsz, 1, runner.gdp_qk_heads, runner.gdp_qk_dim)
                    k = k.view(bsz, 1, runner.gdp_qk_heads, runner.gdp_nh, runner.gdp_qk_dim)
                    v = v.view(bsz, 1, runner.gdp_v_heads, runner.gdp_nh, runner.gdp_v_dim)
                    g = -torch.exp(t["attention.decay.A_log"]) * F.softplus(decay.float() + t["attention.decay.dt_bias"])
                    beta = torch.sigmoid(beta_logits.float()).view(bsz, 1, runner.gdp_v_heads, runner.gdp_nh)
                    gdp_out, _ = gated_delta_rule_step_torch(q, k, v, g, beta, cstate["ssm"])
                    gdp_out = gdp_out.reshape(bsz, 1, runner.gdp_v_heads * runner.gdp_v_dim)
                    normed_gdp = group_rms_norm_gated_silu(
                        gdp_out, gate, t["attention.o_norm.weight"], group_size=runner.gdp_v_dim, eps=runner.norm_eps
                    )
                    mixer_out = F.linear(normed_gdp, t["attention.wo.weight"])
                else:
                    q = F.linear(mixer_in, t["attention.wq.weight"]).view(bsz, 1, runner.n_heads, runner.head_dim).transpose(1, 2)
                    k = F.linear(mixer_in, t["attention.wk.weight"]).view(bsz, 1, runner.n_kv_heads, runner.head_dim).transpose(1, 2)
                    v = F.linear(mixer_in, t["attention.wv.weight"]).view(bsz, 1, runner.n_kv_heads, runner.head_dim).transpose(1, 2)
                    kc, vc = batched_cache[bidx]
                    k = torch.cat([kc, k], dim=2)
                    v = torch.cat([vc, v], dim=2)
                    batched_cache[bidx] = (k, v)
                    attn_out = F.scaled_dot_product_attention(
                        q, k, v, attn_mask=attn_mask, scale=runner.head_dim ** -0.5, enable_gqa=True
                    )
                    mixer_out = F.linear(attn_out.transpose(1, 2).reshape(bsz, 1, -1), t["attention.wo.weight"])

                streams = wide_write(
                    streams,
                    mixer_out,
                    t["attention_connection.writer.write_logit"],
                    t["attention_connection.writer.discount.retention_logit"],
                    runner.max_forget,
                )

                if blk.ffn_type != "none":
                    ffn_in = wide_read_norm(
                        streams, t["ffn_connection.reader.read_logit"], t["ffn_norm.weight"], runner.norm_eps
                    )
                    if blk.ffn_type == "dense":
                        h = clamped_relu2(F.linear(ffn_in, t["ffn.ffn.w1.weight"]), runner.clamp_scale)
                        ffn_out = F.linear(h, t["ffn.ffn.w2.weight"])
                    else:
                        assert shortcut_in is not None
                        routed_out, _ = runner._run_moe_routed(blk, shortcut_in)
                        sh_h = clamped_relu2(F.linear(ffn_in, t["shared_experts.w1.weight"]), runner.clamp_scale)
                        shared_out = F.linear(sh_h, t["shared_experts.w2.weight"])
                        ffn_out = routed_out + shared_out
                    streams = wide_write(
                        streams,
                        ffn_out,
                        t["ffn_connection.writer.write_logit"],
                        t["ffn_connection.writer.discount.retention_logit"],
                        runner.max_forget,
                    )

            h_final = wide_read_norm(streams, runner.final_read_logit, runner.final_norm, runner.norm_eps)
            step_logits = F.linear(h_final[:, 0, :].float(), runner.lm_head.float())
            next_toks = step_logits.argmax(dim=-1)
            nt_list = next_toks.tolist()
            fin_list = finished.tolist()
            for i in range(bsz):
                if not fin_list[i]:
                    generated[i].append(int(nt_list[i]))
            finished = finished | (next_toks == eos_id)

        truncated = [not bool(f) for f in finished.tolist()]
        return generated, truncated


def encode_task_prompt(tok: Any, task: dict[str, Any]) -> list[int]:
    """Encode a task item with official Mistral v15 `ChatCompletionRequest(..., reasoning_effort='low')`."""
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.protocol.instruct.tool_calls import Function, Tool

    dom = task["domain"]
    if dom == "ja":
        ch = task["choices"]
        msg = (
            "次の文章を読み、質問に対して最も適切な選択肢を A, B, C, D から1つ選び、"
            "最後に必ず「最終回答: X」（XはA〜Dの1文字）の形式で答えてください。\n\n"
            f"【文章】\n{task['passage']}\n\n"
            f"【質問】\n{task['question']}\n\n"
            f"A: {ch['A']}\nB: {ch['B']}\nC: {ch['C']}\nD: {ch['D']}"
        )
        req = ChatCompletionRequest(reasoning_effort="low", messages=[UserMessage(content=msg)])
        return list(tok.encode_chat_completion(req).tokens)

    if dom == "code":
        sample_assert = task["test_list"][0] if task["test_list"] else ""
        msg = (
            "Write a clean, self-contained Python function that solves the following task.\n"
            "Return ONLY the Python solution inside a ```python ... ``` code block.\n\n"
            f"Task: {task['prompt']}\n"
            f"Required interface example: {sample_assert}"
        )
        req = ChatCompletionRequest(reasoning_effort="low", messages=[UserMessage(content=msg)])
        return list(tok.encode_chat_completion(req).tokens)

    if dom == "en_math":
        msg = (
            "Solve the following math word problem step by step. "
            "End your response with a single line formatted strictly as `Final Answer: <number>`.\n\n"
            f"Problem: {task['question']}"
        )
        req = ChatCompletionRequest(reasoning_effort="low", messages=[UserMessage(content=msg)])
        return list(tok.encode_chat_completion(req).tokens)

    if dom == "tools_official":
        tools = [
            Tool(
                function=Function(
                    name=t["name"],
                    description=t["description"],
                    parameters=t["parameters"],
                )
            )
            for t in task["tools"]
        ]
        req = ChatCompletionRequest(
            tools=tools,
            reasoning_effort="low",
            messages=[UserMessage(content=task["user_prompt"])],
        )
        return list(tok.encode_chat_completion(req).tokens)

    raise ValueError(f"Unknown task domain: {dom}")


def evaluate_generation_tasks(
    runner: Any,
    tok: Any,
    tasks: list[dict[str, Any]],
    configs: list[tuple[str, np.ndarray | None]],
    batch_size: int = 32,
    max_new_tokens: int = 384,
) -> dict[str, Any]:
    """Run all 128 real generation tasks on baseline and locked candidate masks with paired bootstrap CI."""
    inner = tok.instruct_tokenizer.tokenizer
    prompt_ids_all = [encode_task_prompt(tok, t) for t in tasks]
    domains = sorted({t["domain"] for t in tasks})

    per_config_records: dict[str, list[dict[str, Any]]] = {}
    per_config_summary: dict[str, Any] = {}

    for cname, mask in configs:
        t0 = time.monotonic()
        runner.set_keep_mask(mask)
        records: list[dict[str, Any]] = []
        for start in range(0, len(tasks), batch_size):
            sl_tasks = tasks[start : start + batch_size]
            sl_prompts = prompt_ids_all[start : start + batch_size]
            gen_list, trunc_list = generate_batch_greedy(
                runner, sl_prompts, max_new_tokens=max_new_tokens, eos_id=EOS_ID
            )
            for task, g_ids, is_trunc in zip(sl_tasks, gen_list, trunc_list):
                after_think_ids = strip_think_tokens(g_ids)
                # Drop trailing EOS for clean decoding
                clean_ids = [x for x in after_think_ids if x != EOS_ID]
                decoded = inner.decode(clean_ids)
                dom = task["domain"]
                extra: dict[str, Any] = {}
                if dom == "ja":
                    ok, pred = grade_ja_mcqa(decoded, task["expected_answer"])
                    extra["parsed"] = pred is not None
                elif dom == "code":
                    ok, status = grade_mbpp_code(decoded, task["test_imports"], task["test_list"])
                    extra["exec_status"] = status
                elif dom == "en_math":
                    ok, pred = grade_gsm8k_numeric(decoded, task["expected_number"])
                    extra["parsed"] = pred is not None
                elif dom == "tools_official":
                    pname, pargs = parse_mistral_v15_tool_call_from_ids(g_ids, inner.decode)
                    name_ok, full_ok = grade_official_tool_call(
                        pname, pargs, task["expected_tool_name"], task["expected_arguments"]
                    )
                    ok = full_ok
                    extra["tool_name_ok"] = bool(name_ok)
                    extra["tool_args_ok"] = bool(full_ok)
                else:
                    ok = False

                records.append({
                    "task_id": task["task_id"],
                    "domain": dom,
                    "correct": 1.0 if ok else 0.0,
                    "gen_tokens": len(g_ids),
                    "truncated": 1.0 if is_trunc else 0.0,
                    **extra,
                })
        elapsed = time.monotonic() - t0
        per_config_records[cname] = records

        dom_stats: dict[str, Any] = {}
        for d in domains:
            d_recs = [r for r in records if r["domain"] == d]
            n = len(d_recs)
            acc = sum(r["correct"] for r in d_recs) / max(n, 1)
            mean_len = sum(r["gen_tokens"] for r in d_recs) / max(n, 1)
            trunc_rate = sum(r["truncated"] for r in d_recs) / max(n, 1)
            entry = {
                "n_items": n,
                "correct_count": int(sum(r["correct"] for r in d_recs)),
                "accuracy": round(acc, 4),
                "mean_gen_tokens": round(mean_len, 1),
                "truncation_rate": round(trunc_rate, 4),
            }
            if d == "tools_official":
                entry["tool_name_accuracy"] = round(sum(1.0 for r in d_recs if r.get("tool_name_ok")) / max(n, 1), 4)
                entry["tool_full_accuracy"] = round(acc, 4)
            dom_stats[d] = entry

        overall_acc = sum(r["correct"] for r in records) / max(len(records), 1)
        overall_len = sum(r["gen_tokens"] for r in records) / max(len(records), 1)
        overall_trunc = sum(r["truncated"] for r in records) / max(len(records), 1)
        per_config_summary[cname] = {
            "eval_sec": round(elapsed, 2),
            "overall_accuracy": round(overall_acc, 4),
            "overall_correct_count": int(sum(r["correct"] for r in records)),
            "total_items": len(records),
            "overall_mean_gen_tokens": round(overall_len, 1),
            "overall_truncation_rate": round(overall_trunc, 4),
            "per_domain": dom_stats,
        }
        print(
            f"[tasks] {cname:34s} | overall={overall_acc*100:5.1f}% "
            + " | ".join(f"{d}={dom_stats[d]['accuracy']*100:5.1f}%" for d in domains)
            + f" | trunc={overall_trunc*100:4.1f}% | {elapsed:.1f}s",
            flush=True,
        )

    runner.set_keep_mask(None)

    # Paired bootstrap non-inferiority vs baseline_512 (pre-registered margin = 0.01 = 1 pt, alpha = 0.05, Holm)
    base_recs = per_config_records["baseline_512"]
    non_inferiority: dict[str, Any] = {}
    for cname, mask in configs:
        if cname == "baseline_512":
            continue
        cand_recs = per_config_records[cname]
        dom_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for d in domains:
            b_arr = np.array([r["correct"] for r in base_recs if r["domain"] == d], dtype=np.float64)
            c_arr = np.array([r["correct"] for r in cand_recs if r["domain"] == d], dtype=np.float64)
            dom_pairs[d] = (b_arr, c_arr)
        ni = paired_bootstrap_noninferiority(dom_pairs, margin=0.01, alpha=0.05, n_boot=10000, seed=42)
        # Explicitly flag statistical power / sample-size adequacy for 1-pt margin
        min_n = min(len(v[0]) for v in dom_pairs.values())
        one_item_step = 1.0 / max(min_n, 1)
        ni["min_domain_n"] = min_n
        ni["one_item_accuracy_step"] = round(one_item_step, 4)
        if one_item_step > 0.01:
            # At N=32, 1 item = 3.125 pt > 1.0 pt margin -> underpowered to certify 1-pt margin if any item flips!
            ni["power_note"] = (
                f"At N={min_n}/domain (1 item = {one_item_step*100:.2f} pt > 1.00 pt target margin), "
                "this sample size is underpowered to certify a 1-pt non-inferiority margin whenever >=1 item regresses; "
                "non-passing domains with small point deltas should be treated as INCONCLUSIVE_UNDERPOWERED rather than certified."
            )
            if not ni["overall_non_inferior"]:
                # Distinguish clear failure (point drop > margin) vs underpowered inconclusive
                any_clear_fail = any(v["observed_drop"] > 0.01 for v in ni["domains"].values())
                ni["verdict"] = "FAIL_EXCEEDS_MARGIN" if any_clear_fail else "INCONCLUSIVE_UNDERPOWERED"
            else:
                ni["verdict"] = "NON_INFERIOR_ZERO_REGRESSION_NOTE_SMALL_N"
        else:
            ni["verdict"] = "PASS" if ni["overall_non_inferior"] else "FAIL"
        non_inferiority[cname] = ni

    return {
        "protocol": {
            "decoding": "greedy (temperature=0.0), reasoning_effort=low, official mistral_common v15",
            "max_new_tokens": max_new_tokens,
            "batch_size": batch_size,
            "n_items_per_domain": len(tasks) // max(len(domains), 1),
            "total_items": len(tasks),
            "non_inferiority_margin": 0.01,
            "alpha": 0.05,
            "multiplicity_correction": "Holm-Bonferroni across 4 domains",
            "bootstrap_resamples": 10000,
        },
        "configs": per_config_summary,
        "paired_non_inferiority_vs_baseline": non_inferiority,
    }


def benchmark_physical_compaction_in_memory(
    runner: Any,
    keep_mask: np.ndarray,
    probe_tokens: np.ndarray,
    decode_prompts: list[list[int]],
) -> dict[str, Any]:
    """Non-destructively compact GPU expert tensors in-place, verify bit-exactness, measure VRAM & tok/s."""
    import torch

    probe_inp = torch.from_numpy(probe_tokens.astype(np.int64)).unsqueeze(0).to(runner.device)

    # 1. Measure baseline 512/512 memory and throughput
    runner.set_keep_mask(None)
    torch.cuda.synchronize()
    base_alloc_gib = torch.cuda.memory_allocated(0) / (1024**3)
    # Warmup + timed prefill (2,048 tok)
    runner.forward(probe_inp, state_cache=None, is_decode=False, return_logits=False)
    torch.cuda.synchronize()
    t0 = time.monotonic()
    runner.forward(probe_inp, state_cache=None, is_decode=False, return_logits=False)
    torch.cuda.synchronize()
    base_pf_s = time.monotonic() - t0

    t1 = time.monotonic()
    gen_b, _ = generate_batch_greedy(runner, decode_prompts, max_new_tokens=64)
    torch.cuda.synchronize()
    base_dc_s = time.monotonic() - t1
    base_dc_toks = sum(len(g) for g in gen_b)

    # 2. Get masked PrunableML5Runner reference logits for exactness check
    runner.set_keep_mask(keep_mask)
    _, masked_logits = runner.forward(
        probe_inp[:, :128], state_cache=None, is_decode=False, return_logits=True, last_logit_only=False
    )
    assert masked_logits is not None
    masked_logits_cpu = masked_logits.float().cpu()
    del masked_logits
    runner.set_keep_mask(None)

    # 3. Physically compact MoE experts in GPU memory (in-place on runner, never touches disk!)
    for blk in runner.blocks:
        if blk.ffn_type != "moe":
            continue
        assert blk.moe_index is not None
        keep_ids = np.flatnonzero(keep_mask[blk.moe_index]).tolist()
        new_t = compact_moe_block_tensors_in_memory(blk.tensors, keep_ids)
        # Drop old full-512 references before moving on
        blk.tensors.clear()
        blk.tensors.update(new_t)
    # Note: runner.num_experts is used for bincount minlength & loop length; keep max per-layer count
    max_k = int(keep_mask.sum(axis=1).max())
    orig_num_experts = runner.num_experts
    runner.num_experts = max_k
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    comp_alloc_gib = torch.cuda.memory_allocated(0) / (1024**3)

    # 4. Verify bit-exact equivalence between physically compacted runner and masked runner!
    _, comp_logits = runner.forward(
        probe_inp[:, :128], state_cache=None, is_decode=False, return_logits=True, last_logit_only=False
    )
    assert comp_logits is not None
    max_abs_diff = float((comp_logits.float().cpu() - masked_logits_cpu).abs().max().item())
    del comp_logits, masked_logits_cpu

    # 5. Measure physically compacted prefill & decode throughput
    runner.forward(probe_inp, state_cache=None, is_decode=False, return_logits=False)
    torch.cuda.synchronize()
    t2 = time.monotonic()
    runner.forward(probe_inp, state_cache=None, is_decode=False, return_logits=False)
    torch.cuda.synchronize()
    comp_pf_s = time.monotonic() - t2

    t3 = time.monotonic()
    gen_c, _ = generate_batch_greedy(runner, decode_prompts, max_new_tokens=64)
    torch.cuda.synchronize()
    comp_dc_s = time.monotonic() - t3
    comp_dc_toks = sum(len(g) for g in gen_c)

    dropped_slots = int((~keep_mask).sum())
    est_saved_gib = dropped_slots * EXPERT_BYTES_PER_LAYER / (1024**3)
    actual_saved_gib = base_alloc_gib - comp_alloc_gib
    runner.num_experts = orig_num_experts

    return {
        "dropped_slots": dropped_slots,
        "estimated_weight_saved_gib": round(est_saved_gib, 3),
        "baseline_gpu_allocated_gib": round(base_alloc_gib, 3),
        "compacted_gpu_allocated_gib": round(comp_alloc_gib, 3),
        "actual_gpu_vram_saved_gib": round(actual_saved_gib, 3),
        "masked_vs_physical_max_abs_logit_diff": max_abs_diff,
        "prefill_2048_baseline_sec": round(base_pf_s, 3),
        "prefill_2048_compacted_sec": round(comp_pf_s, 3),
        "prefill_baseline_tok_s": round(len(probe_tokens) / max(base_pf_s, 1e-6), 1),
        "prefill_compacted_tok_s": round(len(probe_tokens) / max(comp_pf_s, 1e-6), 1),
        "decode_batch_baseline_sec": round(base_dc_s, 3),
        "decode_batch_compacted_sec": round(comp_dc_s, 3),
        "decode_baseline_tok_s": round(base_dc_toks / max(base_dc_s, 1e-6), 2),
        "decode_compacted_tok_s": round(comp_dc_toks / max(comp_dc_s, 1e-6), 2),
        "note": "In-memory compaction only (disk checkpoint untouched). top-10 remains fixed; speed is measured directly, not assumed.",
    }


def _render_p2_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# NemoChonk Nano P2 Selection, Fresh KL/Task Benchmark & Physical Compaction Report",
        "",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **Model load**: `{report['timing']['model_load_sec']} s` | **Total GPU wall clock**: `{report['timing']['total_wall_sec']} s`",
        "",
        "## Stage A: P2 Selection Split (`selection_v1`, 20,480 pos) & Targeted Boundary-Swap Search",
        "",
        "| Config | Kept | Dropped | Est. Saved | Natural-4 KL | `tools_official` KL | Official-5 KL | Route Cov |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, r in report["stage_a_selection"]["candidates"].items():
        n4 = r["natural4_overall"]
        to = r["per_domain"].get("tools_official", {})
        o5 = r["official5_overall"]
        lines.append(
            f"| `{name}` | {r['kept_slots']:,} | {r['dropped_slots']:,} | -{r['est_saved_gib']:.2f} GiB "
            f"| {n4.get('kl_div')} | {to.get('kl_div')} | {o5.get('kl_div')} | {o5.get('route_coverage', 0)*100:.2f}% |"
        )
    bs = report["stage_a_selection"]["boundary_swap_search"]
    lines += [
        "",
        f"- **Targeted Boundary-Swap Search (`K=448`)**: trials=`{bs['trials_run']}`, accepted=`{bs['accepted_swaps']}`, "
        f"reverted=`{bs['reverted_swaps']}`, start Official-5 KL=`{bs['start_official5_kl']}` -> final=`{bs['final_official5_kl']}` "
        f"(search GPU time=`{bs['search_gpu_sec']} s`, extra chunk forwards=`{bs['additional_chunk_forwards']}`)",
        "",
        "## Stage B: Sealed Final Fresh KL Split (`final_fresh_kl_v1`, 36,864 pos — `tools_official` vs `tools_legacy` separated)",
        "",
        "| Config | Dropped | Natural-4 KL | Natural-4 Top-1 | **`tools_official` KL** | **`tools_legacy` KL** | Official-5 KL | Official-5 ΔNLL | Official-5 Cov |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, r in report["stage_b_final_fresh_kl"].items():
        n4 = r["natural4_overall"]
        to = r["per_domain"].get("tools_official", {})
        tl = r["per_domain"].get("tools_legacy", {})
        o5 = r["official5_overall"]
        lines.append(
            f"| `{name}` | {r['dropped_slots']:,} | {n4.get('kl_div')} | {n4.get('top1_match', 0)*100:.2f}% "
            f"| **{to.get('kl_div')}** | {tl.get('kl_div')} | {o5.get('kl_div')} | {o5.get('delta_nll'):+.4f} | {o5.get('route_coverage', 0)*100:.2f}% |"
        )

    lines += [
        "",
        "## Stage C: Real 4-Domain Generation Task Benchmark (`128` items = 32 × 4, Greedy, Official Mistral v15)",
        "",
        "| Config | Overall | `ja` (Belebele) | `code` (MBPP) | `en_math` (GSM8K) | `tools_official` (Name / Full) | Mean Tok | Trunc | Non-Inf Verdict (1 pt) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    tc = report["stage_c_generation_tasks"]["configs"]
    ni_map = report["stage_c_generation_tasks"]["paired_non_inferiority_vs_baseline"]
    for cname, s in tc.items():
        pd = s["per_domain"]
        to = pd["tools_official"]
        verdict = "BASELINE" if cname == "baseline_512" else ni_map[cname]["verdict"]
        lines.append(
            f"| `{cname}` | {s['overall_accuracy']*100:.1f}% ({s['overall_correct_count']}/{s['total_items']}) "
            f"| {pd['ja']['accuracy']*100:.1f}% | {pd['code']['accuracy']*100:.1f}% | {pd['en_math']['accuracy']*100:.1f}% "
            f"| {to['tool_name_accuracy']*100:.1f}% / {to['tool_full_accuracy']*100:.1f}% "
            f"| {s['overall_mean_gen_tokens']} | {s['overall_truncation_rate']*100:.1f}% | `{verdict}` |"
        )

    phys = report["stage_d_physical_compaction"]
    lines += [
        "",
        "## Stage D: Non-Destructive In-Memory Physical Compaction (`K=448`)",
        "",
        f"- **VRAM**: baseline `{phys['baseline_gpu_allocated_gib']} GiB` -> compacted `{phys['compacted_gpu_allocated_gib']} GiB` "
        f"(actual saved **`-{phys['actual_gpu_vram_saved_gib']} GiB`** vs estimate `-{phys['estimated_weight_saved_gib']} GiB`)",
        f"- **Masked vs Physical max abs logit diff**: `{phys['masked_vs_physical_max_abs_logit_diff']:.6e}`",
        f"- **Prefill 2,048 tok**: `{phys['prefill_baseline_tok_s']} tok/s` -> `{phys['prefill_compacted_tok_s']} tok/s`",
        f"- **Decode batch**: `{phys['decode_baseline_tok_s']} tok/s` -> `{phys['decode_compacted_tok_s']} tok/s`",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True, help="Completed overnight_v1 directory")
    ap.add_argument("--maps-subdir", type=str, default="maps_same_budget")
    ap.add_argument("--fresh-dir", type=Path, required=True, help="Output dir of build_fresh_eval.py")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--swap-trials", type=int, default=6)
    ap.add_argument("--swap-size", type=int, default=32)
    ap.add_argument("--task-batch-size", type=int, default=32)
    ap.add_argument("--task-max-tokens", type=int, default=320)
    args = ap.parse_args()

    import torch
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from eval_pruning_kl import PrunableML5Runner

    t_all0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    maps_dir = args.run_dir / args.maps_subdir

    # Load Dev snapshot metrics purely on CPU for boundary-swap priority vectors
    buckets, _, meta = load_snapshot(args.run_dir)
    policy = PruningPolicy.from_json(maps_dir / "policy.json")
    per_bucket = compute_bucket_metrics(buckets, policy)
    layer_ids = meta["layer_ids"]
    nl, ne = len(layer_ids), 512

    # Compute per-slot mean percentiles for Freq, REAP, RAZOR and spread (for disputed pool!)
    bkeys = sorted(per_bucket.keys())
    pct_freq = np.nanmean(np.stack([per_bucket[bk]["pct"]["freq"] for bk in bkeys], axis=0), axis=0)
    pct_reap = np.nanmean(np.stack([per_bucket[bk]["pct"]["reap"] for bk in bkeys], axis=0), axis=0)
    pct_razor = np.nanmean(np.stack([per_bucket[bk]["pct"]["razor_latent_proxy"] for bk in bkeys], axis=0), axis=0)
    all_27 = np.stack(
        [per_bucket[bk]["pct"][mk] for bk in bkeys for mk in ("freq", "reap", "razor_latent_proxy")],
        axis=0,
    )
    spread_mat = np.nanmax(all_27, axis=0) - np.nanmin(all_27, axis=0)
    disputed_mask = np.isfinite(spread_mat) & (spread_mat > policy.disputed_spread_threshold)

    # Protected & abstained masks matching policy_same_budget_v1
    protected_mask = np.zeros((nl, ne), dtype=bool)
    abstain_mask = np.ones((nl, ne), dtype=bool)
    for bk in bkeys:
        bd = per_bucket[bk]
        bk_mean = np.nanmean(np.stack([bd["pct"]["freq"], bd["pct"]["reap"], bd["pct"]["razor_latent_proxy"]], axis=0), axis=0)
        protected_mask |= np.isfinite(bk_mean) & (bk_mean >= policy.protect_top_percentile)
        abstain_mask &= bd["razor_obs_count"] < policy.min_support

    # Load model ONCE!
    t_load0 = time.monotonic()
    runner = PrunableML5Runner(args.model_dir, device="cuda")
    load_sec = time.monotonic() - t_load0
    tok = MistralTokenizer.from_file(str(args.model_dir / "tekken.json"))

    # ==========================================================================
    # STAGE A: P2 Selection Split + Targeted Boundary-Swap Search
    # ==========================================================================
    print("\n=== STAGE A: P2 Selection Split & Targeted Boundary-Swap Search ===", flush=True)
    t_a0 = time.monotonic()
    sel_chunks = load_chunks_from_manifest(args.fresh_dir / "selection" / "manifest.json")

    sel_map_names = [
        "hybrid_freq_uniform_k448",
        "hybrid_freq_layerwise_k448",
        "reap_only_layerwise_k448",
        "razor_only_layerwise_k448",
        "composite_no_gram_layerwise_k448",
        "composite_gram_layerwise_k448",
        "hybrid_freq_layerwise_k416",
        "reap_only_layerwise_k416",
        "razor_only_layerwise_k416",
        "composite_no_gram_layerwise_k416",
        "composite_gram_layerwise_k416",
    ]
    sel_configs: list[tuple[str, np.ndarray]] = []
    loaded_masks: dict[str, np.ndarray] = {}
    for mname in sel_map_names:
        _, m, _ = load_mask_from_map_json(maps_dir / f"{mname}.json")
        sel_configs.append((mname, m))
        loaded_masks[mname] = m

    sel_res, _ = evaluate_kl_and_coverage(runner, sel_chunks, sel_configs)
    for mname, r in sel_res.items():
        print(
            f"[Stage A] {mname:36s} | Nat4 KL={r['natural4_overall']['kl_div']:.5f} "
            f"| ToolsOff KL={r['per_domain']['tools_official']['kl_div']:.5f} "
            f"| Off5 KL={r['official5_overall']['kl_div']:.5f} | Cov={r['official5_overall']['route_coverage']*100:.2f}%",
            flush=True,
        )

    # Targeted Boundary-Swap Search starting from composite_gram_layerwise_k448 (exact same 1,792 dropped slots!)
    t_sw0 = time.monotonic()
    cur_mask = loaded_masks["composite_gram_layerwise_k448"].copy()
    cur_eval = sel_res["composite_gram_layerwise_k448"]
    start_kl = float(cur_eval["official5_overall"]["kl_div"])
    best_kl = start_kl
    best_dom_kls = {d: float(v["kl_div"]) for d, v in cur_eval["per_domain"].items()}

    # Alternate swap hypotheses on disputed slots:
    # Even trials: trust REAP+Freq over RAZOR (restore disputed slots high in REAP+Freq, drop low in REAP+Freq)
    # Odd trials : trust REAP+RAZOR over Freq (restore disputed slots high in REAP+RAZOR, drop low in REAP+RAZOR)
    priority_schedules = [
        ("reap_heavy", 0.65 * pct_reap + 0.35 * pct_freq, 0.65 * pct_reap + 0.35 * pct_freq),
        ("reap_freq_50_50", 0.50 * pct_reap + 0.50 * pct_freq, 0.50 * pct_reap + 0.50 * pct_freq),
        ("reap_only_signal", pct_reap, pct_reap),
        ("freq_heavy", 0.35 * pct_reap + 0.65 * pct_freq, 0.35 * pct_reap + 0.65 * pct_freq),
        ("reap_razor_70_30", 0.70 * pct_reap + 0.30 * pct_razor, 0.70 * pct_reap + 0.30 * pct_razor),
        ("reap_freq_razor_50_35_15", 0.50 * pct_reap + 0.35 * pct_freq + 0.15 * pct_razor, 0.50 * pct_reap + 0.35 * pct_freq + 0.15 * pct_razor),
    ]
    tried_r: set[tuple[int, int]] = set()
    tried_d: set[tuple[int, int]] = set()
    swap_log: list[dict[str, Any]] = []
    accepted = 0
    reverted = 0
    extra_chunk_fwds = 0

    for ti in range(min(args.swap_trials, len(priority_schedules))):
        label, r_prio, d_prio = priority_schedules[ti]
        cand_mask, restored, dropped = propose_boundary_swap(
            cur_mask,
            disputed_mask,
            protected_mask,
            abstain_mask,
            restore_priority=r_prio,
            drop_priority=d_prio,
            swap_size=args.swap_size,
            min_layer_keep=policy.min_layer_keep,
            tried_restore=tried_r,
            tried_drop=tried_d,
        )
        if not restored:
            break
        trial_res, _ = evaluate_kl_and_coverage(runner, sel_chunks, [(f"swap_{ti}", cand_mask)])
        extra_chunk_fwds += len(sel_chunks)
        ev = trial_res[f"swap_{ti}"]
        cand_kl = float(ev["official5_overall"]["kl_div"])
        cand_dom_kls = {d: float(v["kl_div"]) for d, v in ev["per_domain"].items()}
        max_dom_worse = max(cand_dom_kls[d] - best_dom_kls[d] for d in best_dom_kls)
        ok_accept = (cand_kl < best_kl - 1e-5) and (max_dom_worse <= 0.005)
        for s in restored:
            tried_r.add(s)
        for s in dropped:
            tried_d.add(s)
        if ok_accept:
            cur_mask = cand_mask
            best_kl = cand_kl
            best_dom_kls = cand_dom_kls
            accepted += 1
            status_s = "ACCEPTED"
        else:
            reverted += 1
            status_s = "REVERTED"
        swap_log.append({
            "trial": ti,
            "hypothesis": label,
            "swapped_slots": len(restored),
            "cand_official5_kl": round(cand_kl, 6),
            "delta_kl": round(cand_kl - best_kl if not ok_accept else cand_kl - start_kl, 6),
            "max_domain_worsening": round(max_dom_worse, 6),
            "decision": status_s,
        })
        print(
            f"[BoundarySwap {ti}] {label:26s} | swapped={len(restored)} | Off5 KL={cand_kl:.5f} "
            f"| max_dom_worse={max_dom_worse:+.5f} -> {status_s}",
            flush=True,
        )

    swap_sec = time.monotonic() - t_sw0
    refined_mask = cur_mask
    refined_map_obj = {
        "schema": "nemochonk-pruning-map/v3",
        "name": "boundary_refined_k448",
        "strategy": "composite_gram_plus_boundary_swap",
        "target_avg_keep": 448,
        "kept_slots": int(refined_mask.sum()),
        "dropped_slots": int((~refined_mask).sum()),
        "layer_ids": list(layer_ids),
        "per_layer_keep_counts": {str(lid): int(refined_mask[l].sum()) for l, lid in enumerate(layer_ids)},
        "keep_experts": {str(lid): np.flatnonzero(refined_mask[l]).tolist() for l, lid in enumerate(layer_ids)},
        "drop_experts": {str(lid): np.flatnonzero(~refined_mask[l]).tolist() for l, lid in enumerate(layer_ids)},
    }
    atomic_write_json(maps_dir / "boundary_refined_k448.json", refined_map_obj)
    stage_a_sec = time.monotonic() - t_a0
    atomic_write_json(
        args.out_dir / "stage_a.json",
        {
            "split": "selection_v1",
            "positions": sum(len(c) - 1 for _, c in sel_chunks),
            "stage_a_sec": round(stage_a_sec, 2),
            "candidates": sel_res,
            "boundary_swap_search": {
                "start_map": "composite_gram_layerwise_k448",
                "output_map": "boundary_refined_k448",
                "disputed_pool_size": int(disputed_mask.sum()),
                "swap_size": args.swap_size,
                "trials_run": len(swap_log),
                "accepted_swaps": accepted,
                "reverted_swaps": reverted,
                "start_official5_kl": round(start_kl, 6),
                "final_official5_kl": round(best_kl, 6),
                "search_gpu_sec": round(swap_sec, 2),
                "additional_chunk_forwards": extra_chunk_fwds,
                "trials": swap_log,
            },
        },
    )

    # ==========================================================================
    # STAGE B: Sealed Final Fresh KL Split (18 chunks, 36,864 pos)
    # ==========================================================================
    print("\n=== STAGE B: Sealed Final Fresh KL Split (36,864 pos, tools_official vs tools_legacy) ===", flush=True)
    t_b0 = time.monotonic()
    fin_chunks = load_chunks_from_manifest(args.fresh_dir / "final_kl" / "manifest.json")

    fin_configs: list[tuple[str, np.ndarray]] = [
        ("hybrid_freq_uniform_k448", loaded_masks["hybrid_freq_uniform_k448"]),
        ("hybrid_freq_layerwise_k448", loaded_masks["hybrid_freq_layerwise_k448"]),
        ("reap_only_layerwise_k448", loaded_masks["reap_only_layerwise_k448"]),
        ("razor_only_layerwise_k448", loaded_masks["razor_only_layerwise_k448"]),
        ("composite_no_gram_layerwise_k448", loaded_masks["composite_no_gram_layerwise_k448"]),
        ("composite_gram_layerwise_k448", loaded_masks["composite_gram_layerwise_k448"]),
        ("boundary_refined_k448", refined_mask),
        ("hybrid_freq_layerwise_k416", loaded_masks["hybrid_freq_layerwise_k416"]),
        ("reap_only_layerwise_k416", loaded_masks["reap_only_layerwise_k416"]),
        ("composite_gram_layerwise_k416", loaded_masks["composite_gram_layerwise_k416"]),
    ]
    # Also add K=384 comparison
    for m384 in ("hybrid_freq_layerwise_k384", "reap_only_layerwise_k384", "composite_gram_layerwise_k384"):
        p384 = maps_dir / f"{m384}.json"
        if p384.exists():
            _, mk384, _ = load_mask_from_map_json(p384)
            fin_configs.append((m384, mk384))

    fin_res, _ = evaluate_kl_and_coverage(runner, fin_chunks, fin_configs)
    for cname, r in fin_res.items():
        print(
            f"[Stage B] {cname:34s} | Nat4={r['natural4_overall']['kl_div']:.5f} "
            f"| ToolsOff={r['per_domain']['tools_official']['kl_div']:.5f} "
            f"| ToolsLeg={r['per_domain']['tools_legacy']['kl_div']:.5f} "
            f"| Off5={r['official5_overall']['kl_div']:.5f} | Cov={r['official5_overall']['route_coverage']*100:.2f}%",
            flush=True,
        )
    stage_b_sec = time.monotonic() - t_b0
    atomic_write_json(args.out_dir / "stage_b.json", {"stage_b_sec": round(stage_b_sec, 2), "results": fin_res})

    # ==========================================================================
    # STAGE C: Real 4-Domain Generation Task Benchmark (128 items, Greedy)
    # ==========================================================================
    print("\n=== STAGE C: Real 4-Domain Generation Task Benchmark (128 items, Official v15) ===", flush=True)
    t_c0 = time.monotonic()
    tasks = json.loads((args.fresh_dir / "fresh_tasks_128.json").read_text(encoding="utf-8"))
    task_configs: list[tuple[str, np.ndarray | None]] = [
        ("baseline_512", None),
        ("hybrid_freq_layerwise_k448", loaded_masks["hybrid_freq_layerwise_k448"]),
        ("reap_only_layerwise_k448", loaded_masks["reap_only_layerwise_k448"]),
        ("razor_only_layerwise_k448", loaded_masks["razor_only_layerwise_k448"]),
        ("composite_gram_layerwise_k448", loaded_masks["composite_gram_layerwise_k448"]),
    ]
    if not np.array_equal(refined_mask, loaded_masks["composite_gram_layerwise_k448"]):
        task_configs.append(("boundary_refined_k448", refined_mask))

    task_res = evaluate_generation_tasks(
        runner,
        tok,
        tasks,
        task_configs,
        batch_size=args.task_batch_size,
        max_new_tokens=args.task_max_tokens,
    )
    stage_c_sec = time.monotonic() - t_c0
    atomic_write_json(args.out_dir / "stage_c.json", {"stage_c_sec": round(stage_c_sec, 2), "results": task_res})

    # ==========================================================================
    # STAGE D: Non-Destructive In-Memory Physical Compaction Benchmark (K=448)
    # ==========================================================================
    print("\n=== STAGE D: Non-Destructive In-Memory Physical Compaction Benchmark (K=448) ===", flush=True)
    t_d0 = time.monotonic()
    # Pick best K=448 mask on selection_split (excluding baseline) for physical compaction measurement
    k448_names = [
        "hybrid_freq_layerwise_k448",
        "reap_only_layerwise_k448",
        "razor_only_layerwise_k448",
        "composite_no_gram_layerwise_k448",
        "composite_gram_layerwise_k448",
    ]
    best_sel_name = min(k448_names, key=lambda n: sel_res[n]["official5_overall"]["kl_div"])
    best_sel_kl = sel_res[best_sel_name]["official5_overall"]["kl_div"]
    if best_kl < best_sel_kl:
        phys_mask_name = "boundary_refined_k448"
        phys_mask = refined_mask
    else:
        phys_mask_name = best_sel_name
        phys_mask = loaded_masks[best_sel_name]

    sample_decode_prompts = [encode_task_prompt(tok, t) for t in tasks[:16]]
    phys_res = benchmark_physical_compaction_in_memory(runner, phys_mask, sel_chunks[0][1], sample_decode_prompts)
    phys_res["compacted_mask_name"] = phys_mask_name
    print(f"[Stage D] Physical compaction ({phys_mask_name}): {json.dumps(phys_res)}", flush=True)
    stage_d_sec = time.monotonic() - t_d0

    total_wall = time.monotonic() - t_all0
    full_report = {
        "schema": "nemochonk-p2-and-eval-report/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "timing": {
            "model_load_sec": round(load_sec, 2),
            "stage_a_selection_sec": round(stage_a_sec, 2),
            "stage_b_final_kl_sec": round(stage_b_sec, 2),
            "stage_c_generation_tasks_sec": round(stage_c_sec, 2),
            "stage_d_physical_compaction_sec": round(stage_d_sec, 2),
            "total_wall_sec": round(total_wall, 2),
        },
        "stage_a_selection": {
            "split": "selection_v1",
            "positions": sum(len(c) - 1 for _, c in sel_chunks),
            "candidates": sel_res,
            "boundary_swap_search": {
                "start_map": "composite_gram_layerwise_k448",
                "output_map": "boundary_refined_k448",
                "disputed_pool_size": int(disputed_mask.sum()),
                "swap_size": args.swap_size,
                "trials_run": len(swap_log),
                "accepted_swaps": accepted,
                "reverted_swaps": reverted,
                "start_official5_kl": round(start_kl, 6),
                "final_official5_kl": round(best_kl, 6),
                "search_gpu_sec": round(swap_sec, 2),
                "additional_chunk_forwards": extra_chunk_fwds,
                "trials": swap_log,
            },
        },
        "stage_b_final_fresh_kl": fin_res,
        "stage_c_generation_tasks": task_res,
        "stage_d_physical_compaction": phys_res,
    }
    atomic_write_json(args.out_dir / "p2_and_eval_report.json", full_report)
    atomic_write_text(args.out_dir / "p2_and_eval_report.md", _render_p2_markdown(full_report))
    print(f"\nDONE! Saved P2 + Fresh KL/Task + Physical Compaction report in {total_wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()
