#!/usr/bin/env python3
"""Comprehensive CPU synthetic verification suite for overnight multi-metric pruning pipeline."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ml5_capture import BlockWeights, MistralLarge5NanoRunner, clamped_relu2, dequantize_mxfp4_e8m0_torch, rms_norm
from eval_pruning_kl import PrunableML5Runner
from overnight import (
    _build_decode_dev_units,
    _build_interleaved_prefill_units,
    run_collection_loop,
)
from overnight_collector import BucketStats, MoEStatsCollector, select_runner_up_ids
from overnight_maps import (
    PruningPolicy,
    analyze_9subsets_offline,
    build_composite_map,
    compute_bucket_metrics,
    generate_all_maps,
    paired_bootstrap_noninferiority,
)
from overnight_store import (
    METRIC_SCHEMA_VERSION,
    atomic_save_npy,
    load_snapshot,
    save_snapshot,
    validate_no_holdout_decode,
    validate_no_holdout_prefill,
)
from overnight_verify import verify_bucket_invariants, verify_run


def _synthetic_layer_obs(
    rng: np.random.Generator,
    n_tok: int,
    n_exp: int = 32,
    top_k: int = 10,
    d_lat: int = 16,
    routed_scale: float = 3.16,
    inject_tie: bool = False,
):
    logits = torch.from_numpy(rng.normal(0.0, 1.0, size=(n_tok, n_exp)).astype(np.float32))
    bias = torch.from_numpy(rng.normal(0.0, 0.1, size=(n_exp,)).astype(np.float32))
    scores = torch.sigmoid(logits)
    keys = scores + bias
    if inject_tie:
        # Force an exact tie across experts 8, 9, 10, 11 on token 0
        keys[0, 8:12] = keys[0].max() + 1.0
    topk_ids = torch.topk(keys, k=top_k, dim=-1).indices
    s_sel = scores.gather(-1, topk_ids)
    topk_weights = (s_sel / s_sel.sum(dim=-1, keepdim=True)) * routed_scale
    runner_up = select_runner_up_ids(keys, topk_ids)
    s_r = scores.gather(-1, runner_up.unsqueeze(-1)).squeeze(-1)

    # Unweighted expert outputs f_i [N, K, D] and runner-up f_r [N, D]
    f_sel = torch.from_numpy(rng.normal(0.0, 0.5, size=(n_tok, top_k, d_lat)).astype(np.float32))
    f_r = torch.from_numpy(rng.normal(0.0, 0.5, size=(n_tok, d_lat)).astype(np.float32))
    y_pos = f_sel * topk_weights.unsqueeze(-1)
    return keys, scores, topk_ids, topk_weights, s_sel, runner_up, s_r, f_sel, f_r, y_pos


class TestOvernightPipeline(unittest.TestCase):
    def test_top10_invariance_ties_and_runner_up_excluded(self):
        rng = np.random.default_rng(1)
        keys, scores, topk_ids, topk_weights, s_sel, runner_up, s_r, f_sel, f_r, y_pos = _synthetic_layer_obs(
            rng, n_tok=12, n_exp=32, top_k=10, d_lat=16, inject_tie=True
        )
        # Runner-up must NEVER appear inside topk_ids for any position
        for t in range(12):
            sel_set = set(topk_ids[t].tolist())
            self.assertEqual(len(sel_set), 10)
            self.assertNotIn(int(runner_up[t].item()), sel_set)
            # Runner-up key must be the exact maximum among non-selected experts
            other_max = max(float(keys[t, e].item()) for e in range(32) if e not in sel_set)
            self.assertAlmostEqual(float(keys[t, int(runner_up[t].item())].item()), other_max, places=6)

    def test_razor_10way_matches_direct_recompute(self):
        rng = np.random.default_rng(2)
        n_tok, n_exp, top_k, d_lat = 20, 32, 10, 16
        keys, scores, topk_ids, topk_weights, s_sel, runner_up, s_r, f_sel, f_r, y_pos = _synthetic_layer_obs(
            rng, n_tok=n_tok, n_exp=n_exp, top_k=top_k, d_lat=d_lat
        )
        col = MoEStatsCollector(layer_ids=[3], num_experts=n_exp, top_k=top_k, routed_scale=3.16, tile_tokens=7, proxy_check_samples=0)
        col.begin_unit()
        col.set_batch_context("prefill", ["ja"] * n_tok)
        col.observe_layer(0, topk_ids, topk_weights, s_sel, s_r, y_pos, f_r)
        col.commit_unit()

        b = col.buckets[("prefill", "ja")]
        # Brute-force direct recomputation of all 10 removals per position
        ref_err = np.zeros(n_exp, dtype=np.float64)
        ref_obs = np.zeros(n_exp, dtype=np.int64)
        for t in range(n_tok):
            z = float(s_sel[t].sum().item())
            m = y_pos[t].sum(dim=0).numpy().astype(np.float64)
            sr_val = float(s_r[t].item())
            fr_vec = f_r[t].numpy().astype(np.float64)
            for k in range(top_k):
                eid = int(topk_ids[t, k].item())
                si = float(s_sel[t, k].item())
                fi = f_sel[t, k].numpy().astype(np.float64)
                m_prime = (z * m - 3.16 * si * fi + 3.16 * sr_val * fr_vec) / (z - si + sr_val)
                ref_err[eid] += float(np.sum((m_prime - m) ** 2))
                ref_obs[eid] += 1

        np.testing.assert_array_equal(b.razor_obs_count[0], ref_obs)
        np.testing.assert_allclose(b.razor_sq_err_sum[0], ref_err, rtol=1e-4, atol=1e-5)

    def test_invariants_and_gram_set_difference_identity(self):
        rng = np.random.default_rng(3)
        n_tok, n_exp, top_k, d_lat = 40, 32, 10, 16
        keys, scores, topk_ids, topk_weights, s_sel, runner_up, s_r, f_sel, f_r, y_pos = _synthetic_layer_obs(
            rng, n_tok=n_tok, n_exp=n_exp, top_k=top_k, d_lat=d_lat
        )
        col = MoEStatsCollector(layer_ids=[3], num_experts=n_exp, top_k=top_k, routed_scale=3.16, tile_tokens=11, proxy_check_samples=0)
        col.begin_unit()
        col.set_batch_context("prefill", ["code"] * n_tok)
        col.observe_layer(0, topk_ids, topk_weights, s_sel, s_r, y_pos, f_r)
        col.commit_unit()

        b = col.buckets[("prefill", "code")]
        errs = verify_bucket_invariants(b, top_k=top_k, routed_scale=3.16)
        self.assertEqual(errs, [], f"Unexpected invariant errors: {errs}")

        # Exact set-difference identity: mean_t ||sum_{e in D \cap S_t} y_{t,e}||_2^2 == sum_{i,j in D} F_ij
        F_mat = b.gram_sum[0] / float(n_tok)
        drop_set = [0, 3, 7, 15, 22]
        direct_sq = 0.0
        for t in range(n_tok):
            acc = np.zeros(d_lat, dtype=np.float64)
            for k in range(top_k):
                if int(topk_ids[t, k].item()) in drop_set:
                    acc += y_pos[t, k].numpy().astype(np.float64)
            direct_sq += float(np.sum(acc * acc))
        direct_mean = direct_sq / float(n_tok)

        # Incremental sum of F_ii + 2 * sum_{j in D_prev} F_ij
        inc_sum = 0.0
        cur_d: list[int] = []
        for i in drop_set:
            inc_sum += F_mat[i, i] + 2.0 * sum(F_mat[i, j] for j in cur_d)
            cur_d.append(i)
        self.assertAlmostEqual(inc_sum, direct_mean, places=4)

    def test_mixed_domain_batch_valid_mask_and_split_merge(self):
        rng = np.random.default_rng(4)
        n_tok, n_exp, top_k, d_lat = 24, 32, 10, 16
        keys, scores, topk_ids, topk_weights, s_sel, runner_up, s_r, f_sel, f_r, y_pos = _synthetic_layer_obs(
            rng, n_tok=n_tok, n_exp=n_exp, top_k=top_k, d_lat=d_lat
        )
        domains = ["ja", "code", "en_math", "tools_reasoning"] * 6
        valid = np.array([i % 5 != 0 for i in range(n_tok)], dtype=bool)  # mask out 5 invalid/padding rows

        # 1. Combined mixed-domain batch
        col_all = MoEStatsCollector(layer_ids=[3], num_experts=n_exp, top_k=top_k, tile_tokens=8, proxy_check_samples=0)
        col_all.begin_unit()
        col_all.set_batch_context("decode", domains, valid_mask=valid)
        col_all.observe_layer(0, topk_ids, topk_weights, s_sel, s_r, y_pos, f_r)
        col_all.commit_unit()

        # 2. Split into 2 halves and merge
        col_a = MoEStatsCollector(layer_ids=[3], num_experts=n_exp, top_k=top_k, tile_tokens=5, proxy_check_samples=0)
        col_b = MoEStatsCollector(layer_ids=[3], num_experts=n_exp, top_k=top_k, tile_tokens=5, proxy_check_samples=0)
        for col_part, sl in ((col_a, slice(0, 10)), (col_b, slice(10, 24))):
            col_part.begin_unit()
            col_part.set_batch_context("decode", domains[sl], valid_mask=valid[sl])
            col_part.observe_layer(0, topk_ids[sl], topk_weights[sl], s_sel[sl], s_r[sl], y_pos[sl], f_r[sl])
            col_part.commit_unit()

        merged: dict[tuple[str, str], BucketStats] = {}
        for src in (col_a.buckets, col_b.buckets):
            for k, b in src.items():
                if k not in merged:
                    merged[k] = b.clone()
                else:
                    merged[k].merge_inplace(b)

        self.assertEqual(sum(b.positions for b in col_all.buckets.values()), int(valid.sum()))
        self.assertEqual(set(col_all.buckets.keys()), set(merged.keys()))
        for k in col_all.buckets:
            ba, bm = col_all.buckets[k], merged[k]
            self.assertEqual(ba.positions, bm.positions)
            np.testing.assert_array_equal(ba.hits, bm.hits)
            np.testing.assert_array_equal(ba.cooccur, bm.cooccur)
            np.testing.assert_allclose(ba.gram_sum, bm.gram_sum, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(ba.razor_sq_err_sum, bm.razor_sq_err_sum, rtol=1e-5, atol=1e-6)

    def test_missing_zh_multi_decode_not_zero_filled_and_resume_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            rng = np.random.default_rng(5)
            n_tok, n_exp, top_k = 16, 32, 10
            _, _, ids, w, ss, _, sr, _, fr, yp = _synthetic_layer_obs(rng, n_tok, n_exp, top_k, 8)
            col = MoEStatsCollector(layer_ids=[3], num_experts=n_exp, top_k=top_k, proxy_check_samples=0)
            col.begin_unit()
            col.set_batch_context("prefill", ["zh_multi"] * n_tok)
            col.observe_layer(0, ids, w, ss, sr, yp, fr)
            sets_arr, _ = col.commit_unit()
            sets_sha = atomic_save_npy(run_dir / "sets/u0.npy", sets_arr)

            fp = {
                "model_revision": "rev-a",
                "tekken_sha256": "t-sha",
                "corpus_manifest_sha256": "c-sha",
                "router_config": {"num_experts": n_exp, "top_k": top_k, "routed_scale": 3.16},
                "decode_config": {"decode_batch_size": 16},
                "layer_ids": [3],
                "metric_schema": METRIC_SCHEMA_VERSION,
                "run_id": "test-run",
            }
            comp = {"u0": {"unit_id": "u0", "phase": "prefill", "domain": "zh_multi", "positions": n_tok, "sets_npy_rel": "sets/u0.npy", "sets_npy_sha256": sets_sha}}
            save_snapshot(run_dir, col.buckets, comp, fp, [3], {})

            # Verify missing decode:zh_multi is explicitly status="missing" and NOT in observed buckets
            v = verify_run(run_dir)
            self.assertTrue(v["passed"], v["errors"])
            buckets, _, meta = load_snapshot(run_dir, expected_fingerprint=fp)
            self.assertEqual(meta["buckets"]["decode__zh_multi"]["status"], "missing")
            self.assertNotIn(("decode", "zh_multi"), buckets)

            # Resume with mismatched corpus hash must be rejected
            bad_fp = dict(fp)
            bad_fp["corpus_manifest_sha256"] = "DIFFERENT"
            with self.assertRaisesRegex(ValueError, "Resume compatibility check failed"):
                load_snapshot(run_dir, expected_fingerprint=bad_fp)

    def test_holdout_contamination_rejected(self):
        with self.assertRaisesRegex(ValueError, "Holdout contamination"):
            validate_no_holdout_prefill("ja", chunk_idx=65, dev_chunks=65, split_label="dev")
        with self.assertRaisesRegex(ValueError, "Holdout contamination"):
            validate_no_holdout_prefill("ja", chunk_idx=1, dev_chunks=65, split_label="holdout")
        h = hashlib.sha256(b"secret holdout prompt").hexdigest()
        with self.assertRaisesRegex(ValueError, "Holdout contamination"):
            validate_no_holdout_decode([h], {h})

    def test_mock_clock_deadline_partial_resume_and_maps_policy(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            rng = np.random.default_rng(10)
            n_exp, top_k, d_lat = 32, 10, 8
            layer_ids = [3, 4]

            # Build 4 prefill units + 2 decode units
            prefill_units = [
                {"unit_id": f"prefill:ja:{i:04d}", "phase": "prefill", "domain": "ja", "chunk_idx": i}
                for i in range(4)
            ]
            decode_units = [
                {"unit_id": f"decode:batch_{i:03d}", "phase": "decode", "batch_idx": i, "seed": 3000 + i, "prompt_hashes": [f"h{i}"]}
                for i in range(2)
            ]
            fp = {
                "model_revision": "syn-rev",
                "tekken_sha256": "syn-tek",
                "corpus_manifest_sha256": "syn-cor",
                "router_config": {"num_experts": n_exp, "top_k": top_k, "routed_scale": 3.16},
                "decode_config": {"decode_batch_size": 4},
                "layer_ids": layer_ids,
                "metric_schema": METRIC_SCHEMA_VERSION,
                "run_id": "syn-clock",
                "data_kind": "synthetic",
            }

            now = [0.0]

            def mock_clock() -> float:
                return now[0]

            def run_pf(unit, collector):
                now[0] += 10.0  # each prefill unit takes 10s
                n_tok = 40
                collector.set_batch_context("prefill", [unit["domain"]] * n_tok)
                for l in range(len(layer_ids)):
                    _, _, ids, w, ss, _, sr, _, fr, yp = _synthetic_layer_obs(rng, n_tok, n_exp, top_k, d_lat)
                    collector.observe_layer(l, ids, w, ss, sr, yp, fr)
                collector.clear_batch_context()
                return n_tok, 10.0

            def run_dc(unit, collector):
                now[0] += 15.0  # each decode batch takes 15s
                n_tok = 32
                collector.set_batch_context("decode", ["ja", "code"] * 16)
                for l in range(len(layer_ids)):
                    _, _, ids, w, ss, _, sr, _, fr, yp = _synthetic_layer_obs(rng, n_tok, n_exp, top_k, d_lat)
                    collector.observe_layer(l, ids, w, ss, sr, yp, fr)
                collector.clear_batch_context()
                return n_tok, 15.0

            # Night 1: tight budget = 45s, reserve = 15s -> 30s work window -> must stop cleanly as PARTIAL!
            code1, sum1 = run_collection_loop(
                out_dir=run_dir,
                prefill_units=prefill_units,
                decode_units=decode_units,
                run_prefill_unit_fn=run_pf,
                run_decode_unit_fn=run_dc,
                fingerprint=fp,
                layer_ids=layer_ids,
                budget_seconds=45.0,
                reserve_seconds=15.0,
                resume=False,
                clock=mock_clock,
                t_start=0.0,
                snapshot_every=2,
            )
            self.assertEqual(code1, 2)
            self.assertEqual(sum1["collection_status"], "PARTIAL")
            self.assertGreater(sum1["progress"]["completed_prefill_units"], 0)
            self.assertLess(
                sum1["progress"]["completed_prefill_units"] + sum1["progress"]["completed_decode_units"],
                len(prefill_units) + len(decode_units),
            )

            # Maps MUST refuse PARTIAL unless --allow-partial is set
            pol = PruningPolicy(min_support=2, min_layer_keep=12)
            with self.assertRaisesRegex(RuntimeError, "PARTIAL"):
                generate_all_maps(run_dir, keep_budgets=[24], policy=pol, allow_partial=False)

            # Maps WITH allow_partial=True succeed and tag exploratory_partial=True
            part_rep = generate_all_maps(run_dir, keep_budgets=[24], policy=pol, allow_partial=True)
            self.assertTrue(part_rep["exploratory_partial"])

            # Night 2: resume with ample budget -> completes remaining units with ZERO double-counting!
            now[0] = 0.0
            code2, sum2 = run_collection_loop(
                out_dir=run_dir,
                prefill_units=prefill_units,
                decode_units=decode_units,
                run_prefill_unit_fn=run_pf,
                run_decode_unit_fn=run_dc,
                fingerprint=fp,
                layer_ids=layer_ids,
                budget_seconds=500.0,
                reserve_seconds=20.0,
                resume=True,
                resume_mode="next-day",
                clock=mock_clock,
                t_start=0.0,
                snapshot_every=2,
            )
            self.assertEqual(code2, 0)
            self.assertEqual(sum2["collection_status"], "COMPLETE")
            # Exact total positions: 4 * 40 prefill + 2 * 32 decode = 224 (no double-counting!)
            self.assertEqual(sum2["progress"]["total_observed_positions"], 4 * 40 + 2 * 32)
            v_rep = verify_run(run_dir)
            self.assertTrue(v_rep["passed"], v_rep["errors"])

    def test_budget_unreached_protection_honored(self):
        rng = np.random.default_rng(11)
        n_exp, top_k = 32, 10
        col = MoEStatsCollector(layer_ids=[3, 4], num_experts=n_exp, top_k=top_k, proxy_check_samples=0)
        col.begin_unit()
        col.set_batch_context("prefill", ["ja"] * 200)
        for l in range(2):
            _, _, ids, w, ss, _, sr, _, fr, yp = _synthetic_layer_obs(rng, 200, n_exp, top_k, 8)
            col.observe_layer(l, ids, w, ss, sr, yp, fr)
        col.commit_unit()

        # Strict protection (protect top 50%!) + target avg_keep = 12 => impossible without force-dropping
        pol = PruningPolicy(min_support=2, protect_top_percentile=0.50, unanimous_drop_percentile=0.25, min_layer_keep=10)
        per_bucket = compute_bucket_metrics(col.buckets, pol)
        res = build_composite_map(per_bucket, [3, 4], avg_keep=12, policy=pol, use_gram_interaction=True)
        self.assertEqual(res["budget_status"], "BUDGET_UNREACHED")
        self.assertIsNotNone(res["unreached_reason"])
        self.assertGreater(res["achievable_kept_slots"], res["target_kept_slots"])
        # No protected expert was ever dropped
        for lid_str, dropped in res["drop_experts"].items():
            for eid in dropped:
                self.assertNotIn(f"L{lid_str}:E{eid}", res["protected_sample_reasons"])

    def test_shape_9subset_indexing_and_uniqueness_warning(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            # Case A: All 10-sets unique -> triggers low_discriminability_warning
            arr_uniq = np.stack([np.arange(i, i + 10, dtype=np.uint16) % 64 for i in range(40)])
            arr_uniq = np.sort(arr_uniq, axis=-1)[:, None, :]  # [40, 1, 10]
            atomic_save_npy(run_dir / "sets/u_uniq.npy", arr_uniq)
            r_uniq = analyze_9subsets_offline(run_dir, {"u": {"sets_npy_rel": "sets/u_uniq.npy"}}, num_layers=1, num_experts=64)
            self.assertTrue(r_uniq["available"])
            self.assertFalse(r_uniq["is_full_shape_attribution"])
            self.assertIsNotNone(r_uniq["low_discriminability_warning"])

            # Case B: Repeated 9-subset [0..8] paired with 9 and with 10 -> shared match detected!
            base9 = list(range(9))
            rows = [base9 + [9]] * 15 + [base9 + [10]] * 15
            arr_sh = np.array(rows, dtype=np.uint16)[:, None, :]
            atomic_save_npy(run_dir / "sets/u_sh.npy", arr_sh)
            r_sh = analyze_9subsets_offline(run_dir, {"u": {"sets_npy_rel": "sets/u_sh.npy"}}, num_layers=1, num_experts=64)
            self.assertGreater(r_sh["mean_shared_9subset_ratio"], 0.05)
            self.assertEqual(int(r_sh["_shared_matches"][0, 9]), 15)
            self.assertEqual(int(r_sh["_shared_matches"][0, 10]), 15)

    def test_runner_collector_on_off_bit_exact_cpu(self):
        """Exercise REAL MistralLarge5NanoRunner & PrunableML5Runner _run_moe_routed on packed MXFP4 uint8."""
        torch.manual_seed(99)
        n_exp, top_k, dim, lat, hid = 16, 10, 32, 32, 64
        # Build lightweight mock runner instance without loading 59 GiB disk checkpoint
        runner = object.__new__(PrunableML5Runner)
        runner.device = torch.device("cpu")
        runner.dim = dim
        runner.norm_eps = 1e-5
        runner.clamp_scale = 16.0
        runner.num_experts = n_exp
        runner.top_k = top_k
        runner.routed_scale = 3.16
        runner.expert_hidden_dim = hid
        runner.expert_latent_dim = lat
        runner.router_bias_space = "score"
        runner.num_moe_layers = 1
        runner.keep_mask = None
        runner.moe_collector = None
        runner._buf_w1 = torch.empty((hid, lat), dtype=torch.bfloat16)
        runner._buf_w2 = torch.empty((lat, hid), dtype=torch.bfloat16)

        blk = BlockWeights(
            block_idx=3,
            mixer_type="full_attention",
            ffn_type="moe",
            moe_index=0,
            sublayer_ids=[5, 6],
            tensors={
                "gate.weight": torch.randn(n_exp, dim, dtype=torch.float32) * 0.2,
                "router_biases": torch.randn(n_exp, dtype=torch.float32) * 0.05,
                "routed_expert_down_proj.weight": torch.randn(lat, dim, dtype=torch.bfloat16) * 0.1,
                "routed_expert_norm.weight": torch.ones(lat, dtype=torch.bfloat16),
                "routed_expert_up_proj.weight": torch.randn(dim, lat, dtype=torch.bfloat16) * 0.1,
                "experts_w1_q": torch.randint(0, 256, (n_exp, hid, lat // 2), dtype=torch.uint8),
                "experts_w1_s": torch.full((n_exp, hid, lat // 32), 125, dtype=torch.uint8),
                "experts_w2_q": torch.randint(0, 256, (n_exp, lat, hid // 2), dtype=torch.uint8),
                "experts_w2_s": torch.full((n_exp, lat, hid // 32), 125, dtype=torch.uint8),
            },
        )
        shortcut_in = torch.randn(2, 6, dim, dtype=torch.bfloat16)

        # OFF
        runner.set_moe_collector(None)
        out_off, ids_off = runner._run_moe_routed(blk, shortcut_in)

        # ON
        col = MoEStatsCollector(layer_ids=[3], num_experts=n_exp, top_k=top_k, proxy_check_samples=6)
        col.begin_unit()
        col.set_batch_context("prefill", ["ja"] * 12)
        runner.set_moe_collector(col)
        out_on, ids_on = runner._run_moe_routed(blk, shortcut_in)
        col.commit_unit()

        self.assertTrue(torch.equal(ids_off, ids_on), "topk_ids must be bit-exact with collector ON vs OFF")
        self.assertTrue(torch.equal(out_off, out_on), f"routed_out diff: {(out_off - out_on).abs().max().item()}")
        self.assertEqual(verify_bucket_invariants(col.buckets[("prefill", "ja")], top_k=top_k, routed_scale=3.16), [])
        self.assertIn("3", col.proxy_calibration)

    def test_paired_bootstrap_noninferiority_and_multiplicity(self):
        rng = np.random.default_rng(7)
        # Sufficient samples, zero degradation -> PASS_NON_INFERIOR
        b_ok = rng.integers(0, 2, size=80).astype(float)
        res_pass = paired_bootstrap_noninferiority(
            {"ja": (b_ok, b_ok.copy()), "code": (b_ok, b_ok.copy())},
            margin=0.01,
            alpha=0.05,
            min_samples_per_domain=30,
        )
        self.assertEqual(res_pass["overall_status"], "PASS_NON_INFERIOR")

        # Too few samples -> DEFERRED_INSUFFICIENT_SAMPLES
        res_def = paired_bootstrap_noninferiority(
            {"ja": (b_ok[:10], b_ok[:10])}, margin=0.01, alpha=0.05, min_samples_per_domain=30
        )
        self.assertEqual(res_def["overall_status"], "DEFERRED_INSUFFICIENT_SAMPLES")


if __name__ == "__main__":
    unittest.main()
