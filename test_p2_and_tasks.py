#!/usr/bin/env python3
"""CPU unit tests for Phase 4 (same-budget policies, fresh eval overlap guard,
P2 boundary-swap logic, 4-domain task graders, and in-memory physical MXFP4 compaction).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from build_fresh_eval import verify_zero_overlap_with_existing_corpus
from eval_p2_and_tasks import (
    ARGS_ID,
    EOS_ID,
    THINK_END_ID,
    THINK_START_ID,
    TOOL_CALLS_ID,
    compact_moe_block_tensors_in_memory,
    generate_batch_greedy,
    grade_gsm8k_numeric,
    grade_ja_mcqa,
    grade_mbpp_code,
    grade_official_tool_call,
    parse_mistral_v15_tool_call_from_ids,
    propose_boundary_swap,
)
from overnight_collector import BucketStats
from overnight_maps import PruningPolicy, build_composite_map, compute_bucket_metrics


class TestP2AndTasks(unittest.TestCase):
    def test_same_budget_policy_reaches_exact_budget_and_honors_abstain(self):
        rng = np.random.default_rng(7)
        nl, ne = 4, 32
        buckets = {}
        for phase, dom in (("prefill", "ja"), ("decode", "ja")):
            b = BucketStats(phase=phase, domain=dom, num_layers=nl, num_experts=ne)
            b.positions = 200
            hits = rng.integers(50, 200, size=(nl, ne), dtype=np.int64)
            # Mark expert 0 in layer 0 as low-support (must abstain!)
            hits[0, 0] = 5
            b.hits = hits
            b.weight_sum = hits.astype(np.float64) * 0.3
            b.norm_sum = hits.astype(np.float64) * rng.uniform(0.5, 2.0, size=(nl, ne))
            b.norm_sq_sum = b.norm_sum * 1.5
            # Positive-definite symmetric Gram
            for l in range(nl):
                a = rng.normal(0.0, 0.2, size=(ne, 8))
                g = a @ a.T
                np.fill_diagonal(g, b.norm_sq_sum[l])
                b.gram_sum[l] = g
            b.razor_obs_count = hits.copy()
            b.razor_sq_err_sum = hits.astype(np.float64) * rng.uniform(0.1, 3.0, size=(nl, ne))
            buckets[(phase, dom)] = b

        pol = PruningPolicy(
            min_support=32,
            protect_top_percentile=0.90,
            min_layer_keep=12,
            protect_basis="composite_mean",
            allow_tier2_consensus=True,
            allow_tier3_composite_rank=True,
        )
        per_bucket = compute_bucket_metrics(buckets, pol)
        lids = [3, 4, 5, 7]
        m_gram = build_composite_map(per_bucket, lids, avg_keep=24, policy=pol, use_gram_interaction=True)
        m_nogram = build_composite_map(per_bucket, lids, avg_keep=24, policy=pol, use_gram_interaction=False)

        self.assertEqual(m_gram["budget_status"], "REACHED")
        self.assertEqual(m_gram["achievable_kept_slots"], nl * 24)
        self.assertEqual(m_nogram["achievable_kept_slots"], nl * 24)
        # Expert 0 in layer 3 (axis 0) had support=5 < 32 -> MUST be abstained (kept!)
        self.assertIn(0, m_gram["keep_experts"]["3"])
        self.assertNotIn(0, m_gram["drop_experts"]["3"])
        self.assertEqual(m_gram["abstained_unknown_count"], 1)

    def test_zero_overlap_guard_blocks_exact_and_64tok_subsequence(self):
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            rng = np.random.default_rng(123)
            existing = rng.integers(100, 50000, size=(3, 256), dtype=np.int32)
            np.save(cdir / "prefill_ja.npy", existing)

            # Disjoint new chunks pass
            fresh = rng.integers(60000, 100000, size=(2, 256), dtype=np.int32)
            rep = verify_zero_overlap_with_existing_corpus({"sel_ja": fresh}, cdir, ngram_len=64)
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["token64_window_overlaps"], 0)

            # Exact chunk copy rejected
            with self.assertRaises(ValueError):
                verify_zero_overlap_with_existing_corpus({"bad": existing[:1].copy()}, cdir, ngram_len=64)

            # Embedded 64-token window rejected
            leaked = fresh.copy()
            leaked[0, 64:128] = existing[1, 64:128]
            with self.assertRaises(ValueError):
                verify_zero_overlap_with_existing_corpus({"bad_sub": leaked}, cdir, ngram_len=64)

    def test_propose_boundary_swap_exact_budget_and_constraints(self):
        nl, ne = 4, 32
        keep = np.ones((nl, ne), dtype=bool)
        keep[:, :8] = False  # 24 kept/layer = 96 total
        disputed = np.zeros((nl, ne), dtype=bool)
        disputed[:, :8] = True
        protected = np.zeros((nl, ne), dtype=bool)
        protected[:, 24:] = True
        abstain = np.zeros((nl, ne), dtype=bool)
        abstain[0, 8] = True

        rng = np.random.default_rng(11)
        r_prio = rng.uniform(0.0, 1.0, size=(nl, ne))
        d_prio = rng.uniform(0.0, 1.0, size=(nl, ne))

        new_mask, restored, dropped = propose_boundary_swap(
            keep, disputed, protected, abstain, r_prio, d_prio, swap_size=6, min_layer_keep=20
        )
        self.assertEqual(int(new_mask.sum()), int(keep.sum()))
        self.assertEqual(len(restored), 6)
        self.assertEqual(len(dropped), 6)
        # Protected and abstained slots remain untouched
        self.assertTrue(np.all(new_mask[protected]))
        self.assertTrue(new_mask[0, 8])
        self.assertTrue(np.all(new_mask.sum(axis=1) >= 20))

    def test_all_four_task_graders(self):
        # 1. JA MCQA (Belebele)
        ok, pred = grade_ja_mcqa("思考中...[/THINK]\n文章よりBが正しい。\n最終回答: B", "B")
        self.assertTrue(ok)
        self.assertEqual(pred, "B")
        ok2, _ = grade_ja_mcqa("最終回答: C", "A")
        self.assertFalse(ok2)

        # 2. GSM8K numeric
        ok, pred = grade_gsm8k_numeric("[/THINK]\nTherefore the total is 1,234.\nFinal Answer: $1,234", "1234")
        self.assertTrue(ok)
        self.assertEqual(pred, "1234")
        ok2, _ = grade_gsm8k_numeric("Final Answer: 99", "100")
        self.assertFalse(ok2)

        # 3. MBPP sandboxed code execution
        ok, st = grade_mbpp_code(
            "[/THINK]\n```python\ndef add_two(a, b):\n    return a + b\n```",
            [],
            ["assert add_two(2, 3) == 5", "assert add_two(-1, 1) == 0"],
        )
        self.assertTrue(ok, st)
        ok_bad, _ = grade_mbpp_code("```python\ndef add_two(a, b):\n    return a - b\n```", [], ["assert add_two(2, 3) == 5"])
        self.assertFalse(ok_bad)

        # 4. Official Mistral v15 [TOOL_CALLS] <name> [ARGS] <json> parser + grader
        vocab = {101: "get_weather", 102: '{"city": "Tokyo", "unit": "celsius"}', 103: "thinking"}
        gen_ids = [THINK_START_ID, 103, THINK_END_ID, TOOL_CALLS_ID, 101, ARGS_ID, 102, EOS_ID]
        pname, pargs = parse_mistral_v15_tool_call_from_ids(gen_ids, lambda ids: "".join(vocab.get(i, "") for i in ids))
        name_ok, full_ok = grade_official_tool_call(pname, pargs, "get_weather", {"city": "tokyo", "unit": "celsius"})
        self.assertTrue(name_ok)
        self.assertTrue(full_ok)
        name_ok2, full_ok2 = grade_official_tool_call(pname, {"city": "Osaka", "unit": "celsius"}, "get_weather", {"city": "Tokyo", "unit": "celsius"})
        self.assertTrue(name_ok2)
        self.assertFalse(full_ok2)

    def test_physical_in_memory_mxfp4_compaction_bit_exact(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        from eval_pruning_kl import PrunableML5Runner
        from ml5_capture import BlockWeights

        torch.manual_seed(99)
        E, D, L, H, K = 24, 64, 32, 64, 4
        keep_ids = sorted([0, 2, 3, 5, 7, 9, 10, 11, 13, 15, 16, 18, 20, 22, 23])
        keep_mask = np.zeros((1, E), dtype=bool)
        keep_mask[0, keep_ids] = True

        tensors = {
            "gate.weight": torch.randn(E, D, dtype=torch.float32),
            "router_biases": torch.randn(E, dtype=torch.float32) * 0.1,
            "routed_expert_down_proj.weight": torch.randn(L, D, dtype=torch.bfloat16) * 0.1,
            "routed_expert_norm.weight": torch.ones(L, dtype=torch.bfloat16),
            "routed_expert_up_proj.weight": torch.randn(D, L, dtype=torch.bfloat16) * 0.1,
            "experts_w1_q": torch.randint(0, 256, (E, H, L // 2), dtype=torch.uint8),
            "experts_w1_s": torch.randint(120, 132, (E, H, L // 32), dtype=torch.uint8),
            "experts_w2_q": torch.randint(0, 256, (E, L, H // 2), dtype=torch.uint8),
            "experts_w2_s": torch.randint(120, 132, (E, L, H // 32), dtype=torch.uint8),
        }

        runner = PrunableML5Runner.__new__(PrunableML5Runner)
        runner.device = torch.device("cpu")
        runner.num_moe_layers = 1
        runner.num_experts = E
        runner.top_k = K
        runner.routed_scale = 3.16
        runner.router_bias_space = "score"
        runner.expert_latent_dim = L
        runner.clamp_scale = 7.0
        runner.norm_eps = 1e-5
        runner._buf_w1 = torch.empty((H, L), dtype=torch.bfloat16)
        runner._buf_w2 = torch.empty((L, H), dtype=torch.bfloat16)
        runner.moe_collector = None
        runner.keep_mask = None

        blk_orig = BlockWeights(block_idx=3, mixer_type="full_attention", ffn_type="moe", moe_index=0, sublayer_ids=(5, 6), tensors=tensors)
        x = torch.randn(1, 10, D, dtype=torch.bfloat16)

        # Masked reference
        runner.set_keep_mask(keep_mask)
        out_masked, _ = runner._run_moe_routed(blk_orig, x)

        # Physically compacted tensors (NO mask!)
        runner.set_keep_mask(None)
        comp_tensors = compact_moe_block_tensors_in_memory(tensors, keep_ids)
        blk_comp = BlockWeights(block_idx=3, mixer_type="full_attention", ffn_type="moe", moe_index=0, sublayer_ids=(5, 6), tensors=comp_tensors)
        runner.num_experts = len(keep_ids)
        out_comp, _ = runner._run_moe_routed(blk_comp, x)

        max_diff = float((out_masked.float() - out_comp.float()).abs().max().item())
        self.assertEqual(max_diff, 0.0, f"Expected bit-exact 0.0, got {max_diff}")

    def test_generate_batch_greedy_tiny_end_to_end_cpu(self):
        """Exercise generate_batch_greedy against real PrunableML5Runner forward & tensor keys on CPU."""
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        from eval_pruning_kl import PrunableML5Runner
        from ml5_capture import BlockWeights

        torch.manual_seed(17)
        V, D, S = 32, 16, 3
        n_heads, n_kv, head_dim = 2, 1, 8
        ffn_h = 32

        runner = PrunableML5Runner.__new__(PrunableML5Runner)
        runner.device = torch.device("cpu")
        runner.num_streams = S
        runner.norm_eps = 1e-5
        runner.max_forget = 0.05
        runner.clamp_scale = 7.0
        runner.n_heads = n_heads
        runner.n_kv_heads = n_kv
        runner.head_dim = head_dim
        runner.num_moe_layers = 0
        runner.num_experts = 0
        runner.top_k = 0
        runner.moe_collector = None
        runner.keep_mask = None
        runner.tok_embeddings = torch.randn(V, D, dtype=torch.bfloat16) * 0.1
        runner.final_read_logit = torch.zeros(S, dtype=torch.float32)
        runner.final_norm = torch.ones(D, dtype=torch.bfloat16)
        runner.lm_head = torch.randn(V, D, dtype=torch.bfloat16) * 0.1

        blk = BlockWeights(
            block_idx=0,
            mixer_type="full_attention",
            ffn_type="dense",
            moe_index=None,
            sublayer_ids=(0, 1),
            tensors={
                "attention_connection.reader.read_logit": torch.zeros(S, dtype=torch.float32),
                "attention_norm.weight": torch.ones(D, dtype=torch.bfloat16),
                "attention.wq.weight": torch.randn(n_heads * head_dim, D, dtype=torch.bfloat16) * 0.1,
                "attention.wk.weight": torch.randn(n_kv * head_dim, D, dtype=torch.bfloat16) * 0.1,
                "attention.wv.weight": torch.randn(n_kv * head_dim, D, dtype=torch.bfloat16) * 0.1,
                "attention.wo.weight": torch.randn(D, n_heads * head_dim, dtype=torch.bfloat16) * 0.1,
                "attention_connection.writer.write_logit": torch.zeros(S, dtype=torch.float32),
                "attention_connection.writer.discount.retention_logit": torch.zeros(S, dtype=torch.float32),
                "ffn_connection.reader.read_logit": torch.zeros(S, dtype=torch.float32),
                "ffn_norm.weight": torch.ones(D, dtype=torch.bfloat16),
                "ffn.ffn.w1.weight": torch.randn(ffn_h, D, dtype=torch.bfloat16) * 0.1,
                "ffn.ffn.w2.weight": torch.randn(D, ffn_h, dtype=torch.bfloat16) * 0.1,
                "ffn_connection.writer.write_logit": torch.zeros(S, dtype=torch.float32),
                "ffn_connection.writer.discount.retention_logit": torch.zeros(S, dtype=torch.float32),
            },
        )
        runner.blocks = [blk]
        runner.num_blocks = 1

        gen, trunc = generate_batch_greedy(runner, [[1, 3, 4], [1, 5, 6, 7]], max_new_tokens=4, eos_id=2)
        self.assertEqual(len(gen), 2)
        self.assertEqual(len(trunc), 2)
        for seq in gen:
            self.assertGreaterEqual(len(seq), 1)
            self.assertLessEqual(len(seq), 4)


if __name__ == "__main__":
    unittest.main()
