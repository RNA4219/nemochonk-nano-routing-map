#!/usr/bin/env python3
"""Unit tests verifying mathematical fidelity of ml5_capture against Mistral5-NemoChonk-Preview."""

import unittest

import numpy as np
import torch
import torch.nn.functional as F

from ml5_capture import (
    _E2M1_VALUES,
    _HAS_SGLANG_FLA,
    _HAS_TRITON,
    clamped_relu2,
    dequantize_fp8_weight_to_bf16,
    dequantize_mxfp4_2d,
    dequantize_mxfp4_e8m0_torch,
    gated_delta_product_prefill,
    gated_delta_rule_step_torch,
    group_rms_norm_gated_silu,
    parse_hybrid_layer_pattern,
    sigmoid_bias_routing,
    wide_read_norm,
    wide_write,
)


class TestML5Capture(unittest.TestCase):
    def test_layer_pattern_nano(self):
        pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        mixers, ffns, sub2blk = parse_hybrid_layer_pattern(pat)
        self.assertEqual(len(pat), 72)
        self.assertEqual(len(mixers), 40)
        self.assertEqual(len(sub2blk), 72)
        moe_blocks = [i for i, f in enumerate(ffns) if f == "moe"]
        self.assertEqual(
            moe_blocks,
            [3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37],
        )
        self.assertEqual(len(moe_blocks), 28)
        self.assertEqual(sum(1 for m in mixers if m == "full_attention"), 8)
        self.assertEqual(sum(1 for m in mixers if m == "linear_attention"), 32)
        self.assertEqual(sum(1 for f in ffns if f == "dense"), 4)
        self.assertEqual(sum(1 for f in ffns if f == "none"), 8)

    def test_mxfp4_dequant_exhaustive(self):
        # Exhaustively test all 256 packed byte values across diverse E8M0 exponents
        raw = torch.arange(256, dtype=torch.uint8).view(16, 16)  # 16 rows x 32 elems
        scales = torch.tensor([0, 1, 120, 125, 126, 127, 128, 129, 130, 135, 140, 127, 126, 128, 124, 131], dtype=torch.uint8).view(16, 1)
        ref = dequantize_mxfp4_e8m0_torch(raw, scales, torch.bfloat16)
        # Check manual value for byte 0x75 (lo=5 -> 3.0, hi=7 -> 6.0) at scale=127 (1.0)
        # byte 0x75 = 117 -> row 7 (scale=129 -> 2^2 = 4.0), col 5 -> elems 10, 11
        self.assertAlmostEqual(float(ref[7, 10]), 3.0 * 4.0, places=3)
        self.assertAlmostEqual(float(ref[7, 11]), 6.0 * 4.0, places=3)
        # Row 0 has scale=0 -> must be all zeros
        self.assertTrue(torch.all(ref[0] == 0.0).item())
        if _HAS_TRITON and torch.cuda.is_available():
            out = torch.empty((16, 32), dtype=torch.bfloat16, device="cuda")
            got = dequantize_mxfp4_2d(raw.cuda(), scales.cuda(), out).cpu()
            self.assertTrue(torch.equal(ref, got), f"Max diff: {(ref.float() - got.float()).abs().max()}")

    def test_fp8_dequant(self):
        w = torch.tensor([[1.0, -2.0], [0.5, 4.0]], dtype=torch.float8_e4m3fn)
        s_u8 = torch.tensor([[128], [126]], dtype=torch.uint8)  # 2.0, 0.5
        out = dequantize_fp8_weight_to_bf16(w, s_u8)
        expected = torch.tensor([[2.0, -4.0], [0.25, 2.0]], dtype=torch.bfloat16)
        self.assertTrue(torch.allclose(out, expected))

    def test_sigmoid_bias_routing(self):
        torch.manual_seed(0)
        logits = torch.randn(32, 512, dtype=torch.float32)
        bias = torch.randn(512, dtype=torch.float32) * 0.05
        weights, ids = sigmoid_bias_routing(logits, bias, top_k=10, routed_scale=3.16, bias_space="score")
        self.assertEqual(ids.shape, (32, 10))
        self.assertEqual(weights.shape, (32, 10))
        self.assertTrue(torch.allclose(weights.sum(dim=-1), torch.full((32,), 3.16), atol=1e-5))
        # Unique IDs per token
        s, _ = torch.sort(ids, dim=-1)
        self.assertFalse((s[:, 1:] == s[:, :-1]).any().item())

    def test_clamped_relu2_and_wide_residual(self):
        x = torch.tensor([-10.0, 0.0, 2.0, 100.0], dtype=torch.bfloat16)
        y = clamped_relu2(x, 16.0)
        self.assertEqual(float(y[0]), 0.0)
        self.assertEqual(float(y[1]), 0.0)
        self.assertAlmostEqual(float(y[3]), 256.0, delta=2.0)

        streams = torch.randn(4, 3 * 64, dtype=torch.bfloat16)
        rl = torch.zeros(3)
        wl = torch.zeros(3)
        ret = torch.zeros(3)
        nw = torch.ones(64, dtype=torch.bfloat16)
        normed = wide_read_norm(streams, rl, nw)
        self.assertEqual(normed.shape, (4, 64))
        updated = wide_write(streams, normed, wl, ret, max_forget=0.1)
        self.assertEqual(updated.shape, (4, 3 * 64))

    def test_group_rms_norm_gated_order(self):
        # Verify norm_before_gate=False: norm(x * silu(gate)) * w
        x = torch.randn(2, 5, 128, dtype=torch.bfloat16)
        gate = torch.randn(2, 5, 128, dtype=torch.bfloat16)
        w = torch.randn(128, dtype=torch.bfloat16)
        got = group_rms_norm_gated_silu(x, gate, w, group_size=64, eps=1e-5)
        y = (x.float() * F.silu(gate.float())).view(2, 5, 2, 64)
        ref = (y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + 1e-5)).view(2, 5, 128) * w.float()
        self.assertTrue(torch.allclose(got.float(), ref.to(torch.bfloat16).float(), atol=1e-2))

    def test_gdp_prefill_vs_recurrent_equivalence(self):
        torch.manual_seed(7)
        B, T, H, NH, K, V = 2, 16, 4, 3, 64, 32
        dev = "cuda" if (_HAS_SGLANG_FLA and torch.cuda.is_available()) else "cpu"
        q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device=dev) * 0.5
        k = torch.randn(B, T, H, NH, K, dtype=torch.bfloat16, device=dev) * 0.5
        v = torch.randn(B, T, H, NH, V, dtype=torch.bfloat16, device=dev) * 0.5
        g = -F.softplus(torch.randn(B, T, H, dtype=torch.float32, device=dev)) * 0.1
        beta = torch.sigmoid(torch.randn(B, T, H, NH, dtype=torch.float32, device=dev))

        # 1. All-at-once step reference
        st_ref = torch.zeros(B, H, V, K, dtype=torch.float32, device=dev)
        out_ref, st_ref = gated_delta_rule_step_torch(q, k, v, g, beta, st_ref)

        # 2. Split prefill (0..11) + decode (12..15) using chunk kernel + step decode
        st_split = torch.zeros(B, H, V, K, dtype=torch.float32, device=dev)
        out_pf, st_split = gated_delta_product_prefill(
            q[:, :12], k[:, :12], v[:, :12], g[:, :12], beta[:, :12], st_split
        )
        out_dec, st_split = gated_delta_rule_step_torch(
            q[:, 12:], k[:, 12:], v[:, 12:], g[:, 12:], beta[:, 12:], st_split
        )
        out_split = torch.cat([out_pf, out_dec], dim=1)
        max_out_diff = (out_ref.float() - out_split.float()).abs().max().item()
        max_st_diff = (st_ref - st_split).abs().max().item()
        self.assertLess(max_out_diff, 5e-2, f"GDP output mismatch: {max_out_diff}")
        self.assertLess(max_st_diff, 5e-2, f"GDP state mismatch: {max_st_diff}")


if __name__ == "__main__":
    unittest.main()
