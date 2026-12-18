#!/usr/bin/env python3
"""Exact PyTorch/Triton forward-pass & MoE routing-trace capturer for Mistral 5 Nano MXFP4.

Implements the exact architecture of `mistral/Mistral5-NemoChonk-Preview`
(`vllm/models/mistral/mistral_large5/nvidia/`):
  - 3-stream Wide Residual Connections (`max_forget = 0.1`)
  - 31 Gated DeltaProduct (GDP) linear-attention blocks (causal conv1d k=4 + SiLU,
    3 Householder updates per token, chunked/recurrent gated delta rule with L2 norm,
    Group RMSNormGated with `norm_before_gate=False`, `group_size=64`, `silu`)
  - 8 Sparse MQA (NoPE) full-attention blocks (`n_heads=16, n_kv_heads=1, head_dim=256`,
    exact causal MQA for sequence lengths <= dsa.topk=2048)
  - 4 dense clamped squared-ReLU MLPs (`clamp_scale = 16.0`)
  - 28 Latent Shortcut MoE blocks (512 routed MXFP4 experts, top-10, score-space
    load-balancing bias, `routed_scale = 3.16`, latent_dim = 768, 1 shared expert)

Captures logical routed expert IDs (0..511, `uint16`) across all 28 MoE layers with
strict prefill/decode separation, zero padding contamination, zero shared-expert mixing,
and zero MTP contamination. Outputs `.npy` traces and a `manifest.jsonl` directly
consumable by `route_map.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

try:
    from sglang.kernels.ops.attention.fla.chunk import (
        chunk_gated_delta_rule as _sglang_chunk_gdr,
    )

    _HAS_SGLANG_FLA = True
except Exception:
    _sglang_chunk_gdr = None
    _HAS_SGLANG_FLA = False


# Exact E2M1 LUT matching `vllm/model_executor/layers/quantization/utils/mxfp4_utils.py`
_E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str], list[int]]:
    """Mirror `vllm/models/mistral/common/layer_pattern.py`."""
    mixers: list[str] = []
    ffns: list[str] = []
    sublayer_to_block: list[int] = []
    block = -1
    for idx, ch in enumerate(pattern):
        if ch == "M":
            block += 1
            mixers.append("linear_attention")
            ffns.append("none")
        elif ch == "*":
            block += 1
            mixers.append("full_attention")
            ffns.append("none")
        elif ch == "-" and ffns and ffns[-1] == "none":
            ffns[-1] = "dense"
        elif ch == "E" and ffns and ffns[-1] == "none":
            ffns[-1] = "moe"
        else:
            raise ValueError(f"Unexpected symbol {ch!r} at index {idx} of {pattern!r}")
        sublayer_to_block.append(block)
    return mixers, ffns, sublayer_to_block


def dequantize_mxfp4_e8m0_torch(
    weight: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Reference PyTorch MXFP4 dequantizer identical to vLLM `dequantize_mxfp4_e8m0`."""
    raw = weight.view(torch.uint8)
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=raw.device)
    lo = lut[(raw & 0xF).to(torch.int32)]
    hi = lut[(raw >> 4).to(torch.int32)]
    values = torch.stack((lo, hi), dim=-1).view(*scale.shape, 32)
    # E8M0 uint8 exponent -> float32 power-of-two (exponent 0 -> 0.0, else 2^(e-127))
    sc_i32 = scale.to(torch.int32)
    sc_f32 = torch.where(sc_i32 == 0, torch.zeros_like(sc_i32, dtype=torch.float32), (sc_i32 << 23).view(torch.float32))
    values = values * sc_f32.unsqueeze(-1)
    return values.view(*raw.shape[:-1], -1).to(out_dtype)


if _HAS_TRITON:

    @triton.jit
    def _dequant_mxfp4_2d_kernel(
        w_ptr,
        s_ptr,
        out_ptr,
        total_blocks,
        BLOCK_BLOCKS: tl.constexpr,
    ):
        """Dequantize [N, K//2] uint8 MXFP4 + [N, K//32] uint8 E8M0 -> [N, K] bf16."""
        pid = tl.program_id(0).to(tl.int64)
        blk_ids = pid * BLOCK_BLOCKS + tl.arange(0, BLOCK_BLOCKS).to(tl.int64)
        blk_mask = blk_ids < total_blocks

        # Each 32-element block = 16 bytes in w_ptr, 1 byte in s_ptr, 32 elems in out_ptr
        sc_u8 = tl.load(s_ptr + blk_ids, mask=blk_mask, other=0).to(tl.int32)
        sc_f32 = tl.where(sc_u8 == 0, 0.0, (sc_u8 << 23).to(tl.float32, bitcast=True))

        byte_offs = tl.arange(0, 16)
        raw = tl.load(
            w_ptr + blk_ids[:, None] * 16 + byte_offs[None, :],
            mask=blk_mask[:, None],
            other=0,
        ).to(tl.int32)

        lo_code = raw & 0xF
        hi_code = (raw >> 4) & 0xF

        # Decode 4-bit E2M1 without LUT load:
        # mag_code = code & 7 -> 0:0, 1:0.5, 2:1.0, 3:1.5, 4:2.0, 5:3.0, 6:4.0, 7:6.0
        # For mag_code >= 2: exp = (mag_code >> 1) - 1, mant = mag_code & 1 -> (1.0 + 0.5*mant) * (2^exp)
        # For mag_code < 2: 0.5 * mag_code
        lo_mag = lo_code & 7
        lo_sign = tl.where((lo_code & 8) != 0, -1.0, 1.0)
        lo_exp = (lo_mag >> 1) - 1
        lo_val = tl.where(
            lo_mag < 2,
            lo_mag.to(tl.float32) * 0.5,
            (1.0 + 0.5 * (lo_mag & 1).to(tl.float32)) * tl.exp2(lo_exp.to(tl.float32)),
        ) * lo_sign * sc_f32[:, None]

        hi_mag = hi_code & 7
        hi_sign = tl.where((hi_code & 8) != 0, -1.0, 1.0)
        hi_exp = (hi_mag >> 1) - 1
        hi_val = tl.where(
            hi_mag < 2,
            hi_mag.to(tl.float32) * 0.5,
            (1.0 + 0.5 * (hi_mag & 1).to(tl.float32)) * tl.exp2(hi_exp.to(tl.float32)),
        ) * hi_sign * sc_f32[:, None]

        out_base = out_ptr + blk_ids[:, None] * 32 + byte_offs[None, :] * 2
        tl.store(out_base, lo_val.to(out_ptr.dtype.element_ty), mask=blk_mask[:, None])
        tl.store(out_base + 1, hi_val.to(out_ptr.dtype.element_ty), mask=blk_mask[:, None])


def dequantize_mxfp4_2d(
    weight: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Fast 2D MXFP4 dequantization into pre-allocated `out` [N, K] bf16 buffer."""
    if _HAS_TRITON and weight.is_cuda:
        n, k_half = weight.shape
        k_blocks = k_half // 16
        total_blocks = n * k_blocks
        block_blocks = 32
        grid = ((total_blocks + block_blocks - 1) // block_blocks,)
        _dequant_mxfp4_2d_kernel[grid](
            weight, scale, out, total_blocks, BLOCK_BLOCKS=block_blocks, num_warps=4
        )
        return out
    out.copy_(dequantize_mxfp4_e8m0_torch(weight, scale, out.dtype))
    return out


def dequantize_fp8_weight_to_bf16(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Exact mirror of `dequantize_fp8_weight_to_bf16` in `mistral_large5/nvidia/model.py`."""
    if scale.dtype == torch.uint8:
        sc_i32 = scale.to(torch.int32)
        scale_f32 = torch.where(
            sc_i32 == 0,
            torch.zeros_like(sc_i32, dtype=torch.float32),
            (sc_i32 << 23).view(torch.float32),
        )
    else:
        scale_f32 = scale.float()
    if scale_f32.ndim == 0 or scale_f32.numel() == 1:
        return (weight.float() * scale_f32).to(torch.bfloat16)
    m, n = scale_f32.shape
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    deq = weight.float().view(m, bm, n, bn) * scale_f32.view(m, 1, n, 1)
    return deq.reshape_as(weight).to(torch.bfloat16)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()
    return out.to(weight.dtype)


def group_rms_norm_gated_silu(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, group_size: int = 64, eps: float = 1e-5
) -> torch.Tensor:
    """Exact mirror of `RMSNormGated(..., group_size=64, norm_before_gate=False, activation='silu')`."""
    orig_shape = x.shape
    y = x.float() * F.silu(gate.float())
    yg = y.view(*orig_shape[:-1], -1, group_size)
    yg = yg * torch.rsqrt(yg.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (yg.view(orig_shape) * weight.float()).to(weight.dtype)


def clamped_relu2(x: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
    """Exact mirror of `clamped_relu2` in `mistral_large5/nvidia/moe.py` & `mlp.py`."""
    clamped = (clamp_scale * torch.tanh(x.float() / clamp_scale)).to(x.dtype)
    return torch.relu(clamped).square()


def wide_read_norm(
    streams: torch.Tensor, read_logit: torch.Tensor, norm_weight: torch.Tensor, eps: float = 1e-5
) -> torch.Tensor:
    """Mix 3 wide residual streams and apply RMSNorm (`wide_residual.py`)."""
    num_streams = read_logit.shape[0]
    res = streams.unflatten(-1, (num_streams, -1))
    factors = torch.sigmoid(read_logit.float()).to(res.dtype)
    mixed = torch.matmul(factors, res)
    return rms_norm(mixed, norm_weight, eps)


def wide_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float = 0.1,
) -> torch.Tensor:
    """Update 3 wide residual streams (`WideResidualConnection.write`)."""
    num_streams = write_logit.shape[0]
    res = streams.unflatten(-1, (num_streams, -1))
    shape = (1,) * (res.ndim - 2) + (num_streams, 1)
    w = (2.0 * torch.sigmoid(write_logit.float())).to(res.dtype).view(shape)
    r = (1.0 - max_forget * torch.sigmoid(-retention_logit.float())).to(res.dtype).view(shape)
    return torch.addcmul(res * r, update.to(res.dtype).unsqueeze(-2), w).flatten(-2)


def sigmoid_bias_routing(
    router_logits: torch.Tensor,
    router_biases: torch.Tensor,
    top_k: int = 10,
    routed_scale: float = 3.16,
    bias_space: str = "score",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact mirror of `sigmoid_bias_routing` in `mistral_large5/nvidia/moe.py`."""
    logits = router_logits.float()
    scores = torch.sigmoid(logits)
    bias = router_biases.float()
    keys = logits + bias if bias_space == "logit" else scores + bias
    topk_ids = torch.topk(keys, k=top_k, dim=-1).indices
    topk_weights = scores.gather(-1, topk_ids)
    topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True)) * routed_scale
    return topk_weights, topk_ids


def gated_delta_rule_step_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 step-by-step Gated DeltaProduct update for decode / verification.

    Args:
        q: [B, T, H, K]
        k: [B, T, H, NH, K]
        v: [B, T, H, NH, V]
        g: [B, T, H] float32 log decay
        beta: [B, T, H, NH] float32 update strengths
        state: [B, H, V, K] float32 recurrent state (mutated in place and returned)
    Returns:
        out: [B, T, H, V] bf16
        state: [B, H, V, K] float32
    """
    bsz, seq_len, n_heads, head_k = q.shape
    num_hh = k.shape[3]
    head_v = v.shape[-1]
    scale = head_k ** -0.5
    out = torch.empty((bsz, seq_len, n_heads, head_v), dtype=q.dtype, device=q.device)
    qf = q.float()
    kf = k.float()
    vf = v.float()
    qf = qf * torch.rsqrt(qf.pow(2).sum(dim=-1, keepdim=True) + eps)
    kf = kf * torch.rsqrt(kf.pow(2).sum(dim=-1, keepdim=True) + eps)
    for t in range(seq_len):
        # Apply decay before the token's Householder updates
        decay = torch.exp(g[:, t, :]).view(bsz, n_heads, 1, 1)
        state.mul_(decay)
        for h_idx in range(num_hh):
            kt = kf[:, t, :, h_idx, :]  # [B, H, K]
            vt = vf[:, t, :, h_idx, :]  # [B, H, V]
            bt = beta[:, t, :, h_idx].unsqueeze(-1)  # [B, H, 1]
            # v_pred = state @ kt -> [B, H, V]
            v_pred = torch.einsum("bhvk,bhk->bhv", state, kt)
            delta = (vt - v_pred) * bt
            state.add_(torch.einsum("bhv,bhk->bhvk", delta, kt))
        qt = qf[:, t, :, :]  # [B, H, K]
        ot = torch.einsum("bhvk,bhk->bhv", state, qt) * scale
        out[:, t] = ot.to(q.dtype)
    return out, state


def gated_delta_product_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Gated DeltaProduct prefill via sglang FLA Triton kernel when on CUDA, else Torch."""
    bsz, seq_len, n_heads, head_k = q.shape
    num_hh = k.shape[3]
    head_v = v.shape[-1]
    if _HAS_SGLANG_FLA and q.is_cuda and seq_len > 1:
        # Mirror `_expand_householder_updates` in `gdp.py`, packed as B=1 + cu_seqlens
        steps_per_seq = seq_len * num_hh
        total_steps = bsz * steps_per_seq
        exp_q = q.new_zeros((bsz, seq_len, num_hh, n_heads, head_k))
        exp_q[:, :, -1] = q
        exp_q = exp_q.reshape(1, total_steps, n_heads, head_k).contiguous()

        exp_k = k.permute(0, 1, 3, 2, 4).reshape(1, total_steps, n_heads, head_k).contiguous()
        exp_v = v.permute(0, 1, 3, 2, 4).reshape(1, total_steps, n_heads, head_v).contiguous()

        exp_g = g.new_zeros((bsz, seq_len, num_hh, n_heads))
        exp_g[:, :, 0] = g
        exp_g = exp_g.reshape(1, total_steps, n_heads).contiguous()

        exp_beta = beta.permute(0, 1, 3, 2).reshape(1, total_steps, n_heads).contiguous()
        cu_seqlens = torch.arange(0, total_steps + 1, steps_per_seq, dtype=torch.int64, device=q.device)
        state_indices = torch.arange(bsz, dtype=torch.int64, device=q.device)

        o, _, _ = _sglang_chunk_gdr(
            q=exp_q,
            k=exp_k,
            v=exp_v,
            g=exp_g,
            beta=exp_beta,
            scale=head_k ** -0.5,
            initial_state=state,
            initial_state_indices=state_indices,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=True,
            inplace_update=True,
        )
        out = o.view(bsz, seq_len, num_hh, n_heads, head_v)[:, :, -1].contiguous()
        return out, state
    return gated_delta_rule_step_torch(q, k, v, g, beta, state)


@dataclass
class BlockWeights:
    block_idx: int
    mixer_type: str  # "linear_attention" or "full_attention"
    ffn_type: str    # "none", "dense", or "moe"
    moe_index: int   # 0..27 or -1
    sublayer_ids: list[int]
    tensors: dict[str, torch.Tensor]


class MistralLarge5NanoRunner:
    """Weight-faithful Mistral 5 Nano MXFP4 runner with built-in MoE routing capture."""

    def __init__(self, model_dir: Path, device: str = "cuda"):
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.params = json.loads((self.model_dir / "params.json").read_text(encoding="utf-8"))
        self.dim = int(self.params["dim"])
        self.norm_eps = float(self.params["norm_eps"])
        self.vocab_size = int(self.params["vocab_size"])
        self.n_heads = int(self.params["n_heads"])
        self.n_kv_heads = int(self.params["n_kv_heads"])
        self.head_dim = int(self.params["head_dim"])
        self.clamp_scale = float(self.params["squared_relu_tanh_clamp_scale"])
        self.num_streams = int(self.params["residual"]["wide_residual"]["num_residuals"])
        self.max_forget = float(self.params["residual"]["wide_residual"]["retention"]["max_forget"])

        gdp = self.params["gdp"]
        self.gdp_qk_heads = int(gdp["n_qk_heads"])
        self.gdp_v_heads = int(gdp["n_v_heads"])
        self.gdp_qk_dim = int(gdp["qk_head_dim"])
        self.gdp_v_dim = int(gdp["v_head_dim"])
        self.gdp_conv_k = int(gdp["conv_kernel_size"])
        self.gdp_nh = int(gdp["num_householder"])

        moe = self.params["moe"]
        self.num_experts = int(moe["num_experts"])
        self.top_k = int(moe["num_experts_per_tok"])
        self.routed_scale = float(moe["routed_scale"])
        self.expert_hidden_dim = int(moe["expert_hidden_dim"])
        self.expert_latent_dim = int(moe["expert_latent_dim"])
        self.router_bias_space = str(moe["router_bias_space"])

        pattern = self.params["hybrid_layer_pattern"]
        mixers, ffns, sublayer_to_block = parse_hybrid_layer_pattern(pattern)
        self.mixers = mixers
        self.ffns = ffns
        self.sublayer_to_block = sublayer_to_block
        self.num_blocks = len(mixers)
        self.moe_block_ids = [i for i, f in enumerate(ffns) if f == "moe"]
        self.num_moe_layers = len(self.moe_block_ids)

        # Reusable scratch buffers for single-expert MXFP4 dequantization on GPU
        self._buf_w1 = torch.empty((self.expert_hidden_dim, self.expert_latent_dim), dtype=torch.bfloat16, device=self.device)
        self._buf_w2 = torch.empty((self.expert_latent_dim, self.expert_hidden_dim), dtype=torch.bfloat16, device=self.device)

        self.tok_embeddings: torch.Tensor
        self.final_norm: torch.Tensor
        self.final_read_logit: torch.Tensor
        self.lm_head: torch.Tensor
        self.blocks: list[BlockWeights] = []
        self.moe_collector: Any | None = None
        self._load_weights()

    def set_moe_collector(self, collector: Any | None) -> None:
        self.moe_collector = collector

    def _load_weights(self) -> None:
        from safetensors import safe_open

        t0 = time.monotonic()
        idx_path = self.model_dir / "consolidated.safetensors.index.json"
        weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]

        # Group keys by shard to open each shard once
        by_shard: dict[str, list[str]] = {}
        for k, shard in weight_map.items():
            if k.startswith(("mtp_", "vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.", "mm_embeddings.vision_encoder.", "mm_embeddings.patch_merger.", "mm_embeddings.pre_mm_projector_norm.", "mm_embeddings.vision_language_projection.")):
                continue
            if ".image_tokens_fake_quantizer" in k:
                continue
            by_shard.setdefault(shard, []).append(k)

        # Initialize block containers
        moe_cursor = 0
        block_sublayers: list[list[int]] = [[] for _ in range(self.num_blocks)]
        for sub_idx, blk_idx in enumerate(self.sublayer_to_block):
            block_sublayers[blk_idx].append(sub_idx)
        for blk_idx in range(self.num_blocks):
            m_idx = moe_cursor if self.ffns[blk_idx] == "moe" else -1
            if m_idx >= 0:
                moe_cursor += 1
            self.blocks.append(
                BlockWeights(
                    block_idx=blk_idx,
                    mixer_type=self.mixers[blk_idx],
                    ffn_type=self.ffns[blk_idx],
                    moe_index=m_idx,
                    sublayer_ids=block_sublayers[blk_idx],
                    tensors={},
                )
            )

        # Pre-allocate stacked uint8 MXFP4 expert buffers on GPU for all 28 MoE blocks
        for blk in self.blocks:
            if blk.ffn_type == "moe":
                blk.tensors["experts_w1_q"] = torch.empty(
                    (self.num_experts, self.expert_hidden_dim, self.expert_latent_dim // 2),
                    dtype=torch.uint8,
                    device=self.device,
                )
                blk.tensors["experts_w1_s"] = torch.empty(
                    (self.num_experts, self.expert_hidden_dim, self.expert_latent_dim // 32),
                    dtype=torch.uint8,
                    device=self.device,
                )
                blk.tensors["experts_w2_q"] = torch.empty(
                    (self.num_experts, self.expert_latent_dim, self.expert_hidden_dim // 2),
                    dtype=torch.uint8,
                    device=self.device,
                )
                blk.tensors["experts_w2_s"] = torch.empty(
                    (self.num_experts, self.expert_latent_dim, self.expert_hidden_dim // 32),
                    dtype=torch.uint8,
                    device=self.device,
                )

        # Track FP8 weights and their qscale_weight across shards
        pending_fp8: dict[tuple[int, str], torch.Tensor] = {}
        pending_qscale: dict[tuple[int, str], torch.Tensor] = {}

        def _store_trunk(blk_idx: int, name: str, tensor: torch.Tensor) -> None:
            blk = self.blocks[blk_idx]
            if name.endswith(".qscale_weight"):
                base = name[: -len(".qscale_weight")] + ".weight"
                if (blk_idx, base) in pending_fp8:
                    w = pending_fp8.pop((blk_idx, base))
                    blk.tensors[base] = dequantize_fp8_weight_to_bf16(
                        w.to(self.device), tensor.to(self.device)
                    )
                elif base in blk.tensors:
                    # Weight was already BF16; ignore qscale_weight (matches model.py line 992)
                    pass
                else:
                    pending_qscale[(blk_idx, base)] = tensor.cpu()
                return
            if name.endswith(".qscale_act"):
                return
            if tensor.dtype == torch.float8_e4m3fn:
                if (blk_idx, name) in pending_qscale:
                    sc = pending_qscale.pop((blk_idx, name))
                    blk.tensors[name] = dequantize_fp8_weight_to_bf16(
                        tensor.to(self.device), sc.to(self.device)
                    )
                else:
                    pending_fp8[(blk_idx, name)] = tensor.cpu()
                return
            # Non-FP8 tensor (BF16 / FP32)
            pending_qscale.pop((blk_idx, name), None)
            if name in ("gate.weight", "router_biases", "attention.decay.A_log", "attention.decay.dt_bias") or name.endswith("_logit"):
                blk.tensors[name] = tensor.to(device=self.device, dtype=torch.float32)
            else:
                blk.tensors[name] = tensor.to(device=self.device, dtype=torch.bfloat16)

        loaded_experts = 0
        for shard_name in sorted(by_shard.keys()):
            shard_path = self.model_dir / shard_name
            print(f"[load] Opening {shard_name} ({len(by_shard[shard_name])} tensors)...", flush=True)
            with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
                for key in by_shard[shard_name]:
                    # Skip DSA indexer tensors (exact for seq_len <= 2048)
                    if ".attention.indexer." in key:
                        continue
                    t = sf.get_tensor(key)
                    if key in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
                        self.tok_embeddings = t.to(device=self.device, dtype=torch.bfloat16)
                    elif key == "norm.weight":
                        self.final_norm = t.to(device=self.device, dtype=torch.bfloat16)
                    elif key == "wide_residual_readout.read_logit":
                        self.final_read_logit = t.to(device=self.device, dtype=torch.float32)
                    elif key == "output.weight":
                        self.lm_head = t.to(device=self.device, dtype=torch.bfloat16)
                    elif key.startswith("layers."):
                        parts = key.split(".", 2)
                        sub_idx = int(parts[1])
                        rest = parts[2]
                        blk_idx = self.sublayer_to_block[sub_idx]
                        if rest.startswith("experts."):
                            # experts.<e>.w1.weight | w1.weight_scale | w2.weight | w2.weight_scale
                            ep = rest.split(".")
                            eid = int(ep[1])
                            wname = ep[2]  # w1 or w2
                            kind = ep[3]   # weight or weight_scale
                            dst_key = f"experts_{wname}_{'q' if kind == 'weight' else 's'}"
                            self.blocks[blk_idx].tensors[dst_key][eid].copy_(t.view(torch.uint8), non_blocking=True)
                            loaded_experts += 1
                        else:
                            _store_trunk(blk_idx, rest, t)

        assert not pending_fp8, f"Unpaired FP8 weights remaining: {list(pending_fp8.keys())[:8]}"
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            mem_gb = torch.cuda.memory_allocated(self.device) / (1024**3)
        else:
            mem_gb = 0.0
        print(
            f"[load] Loaded {self.num_blocks} blocks ({self.num_moe_layers} MoE, "
            f"{loaded_experts} expert tensors) in {time.monotonic() - t0:.1f}s | GPU mem = {mem_gb:.2f} GiB",
            flush=True,
        )

    def _run_moe_routed(
        self,
        blk: BlockWeights,
        shortcut_in: torch.Tensor,
        keep_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute routed MoE output and return `(routed_out, topk_ids)`.

        When `self.moe_collector` is None or disabled (and `keep_mask` is None),
        executes the exact original compute path with zero overhead.
        """
        # shortcut_in: [B, L, D] -> flatten to [N, D]
        orig_shape = shortcut_in.shape
        x_flat = shortcut_in.reshape(-1, orig_shape[-1])
        n_tok = x_flat.shape[0]
        t = blk.tensors

        router_logits = F.linear(x_flat.float(), t["gate.weight"])
        collector = self.moe_collector
        collect_on = collector is not None and collector.enabled

        if keep_mask is None and not collect_on:
            topk_weights, topk_ids = sigmoid_bias_routing(
                router_logits,
                t["router_biases"],
                top_k=self.top_k,
                routed_scale=self.routed_scale,
                bias_space=self.router_bias_space,
            )
        else:
            scores = torch.sigmoid(router_logits)
            bias = t["router_biases"].float()
            keys = router_logits + bias if self.router_bias_space == "logit" else scores + bias
            if keep_mask is not None:
                layer_keep = keep_mask[blk.moe_index]
                keys = keys.masked_fill(~layer_keep.unsqueeze(0), float("-inf"))
            topk_ids = torch.topk(keys, k=self.top_k, dim=-1).indices
            s_sel = scores.gather(-1, topk_ids)
            topk_weights = (s_sel / s_sel.sum(dim=-1, keepdim=True)) * self.routed_scale

        # Project to latent space [N, 768]
        routed_in = F.linear(x_flat, t["routed_expert_down_proj.weight"])
        routed_accum = torch.zeros((n_tok, self.expert_latent_dim), dtype=torch.float32, device=self.device)

        flat_eids = topk_ids.reshape(-1)
        flat_weights = topk_weights.reshape(-1)
        flat_tok_idx = torch.arange(n_tok, device=self.device).repeat_interleave(self.top_k)

        order = torch.argsort(flat_eids, stable=True)
        sorted_eids = flat_eids[order]
        sorted_tok_idx = flat_tok_idx[order]
        sorted_weights = flat_weights[order]

        counts = torch.bincount(sorted_eids, minlength=self.num_experts).tolist()
        w1_q = t["experts_w1_q"]
        w1_s = t["experts_w1_s"]
        w2_q = t["experts_w2_q"]
        w2_s = t["experts_w2_s"]

        if not collect_on:
            offset = 0
            for eid, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                tok_slice = sorted_tok_idx[offset : offset + cnt]
                w_slice = sorted_weights[offset : offset + cnt]
                offset += cnt

                xe = routed_in[tok_slice]  # [cnt, 768] bf16
                w1_bf16 = dequantize_mxfp4_2d(w1_q[eid], w1_s[eid], self._buf_w1)
                h = clamped_relu2(F.linear(xe, w1_bf16), self.clamp_scale)
                w2_bf16 = dequantize_mxfp4_2d(w2_q[eid], w2_s[eid], self._buf_w2)
                ye = F.linear(h, w2_bf16).float() * w_slice.unsqueeze(-1)
                routed_accum.index_add_(0, tok_slice, ye)
        else:
            from overnight_collector import select_runner_up_ids

            # Runner-up r strictly excluded from S and NEVER added to routed_accum
            runner_up_ids = select_runner_up_ids(keys, topk_ids)  # [N]
            s_r = scores.gather(-1, runner_up_ids.unsqueeze(-1)).squeeze(-1)  # [N]
            flat_k_idx = torch.arange(self.top_k, device=self.device).repeat(n_tok)
            sorted_k_idx = flat_k_idx[order]

            r_order = torch.argsort(runner_up_ids, stable=True)
            r_sorted_eids = runner_up_ids[r_order]
            r_counts = torch.bincount(r_sorted_eids, minlength=self.num_experts).tolist()

            y_pos = torch.empty((n_tok, self.top_k, self.expert_latent_dim), dtype=torch.float32, device=self.device)
            f_r = torch.empty((n_tok, self.expert_latent_dim), dtype=torch.float32, device=self.device)

            offset = 0
            r_offset = 0
            for eid in range(self.num_experts):
                cnt = counts[eid]
                rcnt = r_counts[eid]
                if cnt == 0 and rcnt == 0:
                    continue
                # Dequantize expert `eid` ONCE and reuse buffers for runner-up if also needed
                w1_bf16 = dequantize_mxfp4_2d(w1_q[eid], w1_s[eid], self._buf_w1)
                w2_bf16 = dequantize_mxfp4_2d(w2_q[eid], w2_s[eid], self._buf_w2)
                if cnt > 0:
                    tok_slice = sorted_tok_idx[offset : offset + cnt]
                    k_slice = sorted_k_idx[offset : offset + cnt]
                    w_slice = sorted_weights[offset : offset + cnt]
                    offset += cnt

                    xe = routed_in[tok_slice]
                    h = clamped_relu2(F.linear(xe, w1_bf16), self.clamp_scale)
                    ye = F.linear(h, w2_bf16).float() * w_slice.unsqueeze(-1)
                    routed_accum.index_add_(0, tok_slice, ye)
                    y_pos[tok_slice, k_slice] = ye
                if rcnt > 0:
                    r_tok_slice = r_order[r_offset : r_offset + rcnt]
                    r_offset += rcnt
                    xr = routed_in[r_tok_slice]
                    hr = clamped_relu2(F.linear(xr, w1_bf16), self.clamp_scale)
                    f_r[r_tok_slice] = F.linear(hr, w2_bf16).float()

            collector.observe_layer(
                moe_index=blk.moe_index,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                s_sel=s_sel,
                s_r=s_r,
                y_pos=y_pos,
                f_r=f_r,
                routed_norm_weight=t["routed_expert_norm.weight"],
                up_proj_weight=t["routed_expert_up_proj.weight"],
                norm_eps=self.norm_eps,
            )

        routed_normed = rms_norm(routed_accum, t["routed_expert_norm.weight"], self.norm_eps)
        routed_out = F.linear(routed_normed, t["routed_expert_up_proj.weight"])
        return routed_out.view(orig_shape), topk_ids.view(*orig_shape[:-1], self.top_k)

    def _run_block(
        self,
        blk: BlockWeights,
        streams: torch.Tensor,
        state_cache: dict[int, Any] | None,
        is_decode: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len, _ = streams.shape
        t = blk.tensors

        mixer_in = wide_read_norm(
            streams,
            t["attention_connection.reader.read_logit"],
            t["attention_norm.weight"],
            self.norm_eps,
        )

        # Shortcut MoE reads from pre-attention residual streams!
        shortcut_in = None
        if blk.ffn_type == "moe":
            shortcut_in = wide_read_norm(
                streams,
                t["shortcut_moe_reader.read_logit"],
                t["shortcut_moe_pre_norm.weight"],
                self.norm_eps,
            )

        if blk.mixer_type == "linear_attention":
            q = F.linear(mixer_in, t["attention.wq.weight"])
            k = F.linear(mixer_in, t["attention.wk.weight"])
            v = F.linear(mixer_in, t["attention.wv.weight"])
            gate = F.linear(mixer_in, t["attention.wo_gate.weight"])
            decay = F.linear(mixer_in, t["attention.w_decay.weight"])
            beta_logits = F.linear(mixer_in, t["attention.w_beta.weight"])

            qw = t["attention.q_conv1d.weight"].reshape(-1, 1, self.gdp_conv_k)
            kw = t["attention.k_conv1d.weight"].reshape(-1, 1, self.gdp_conv_k)
            vw = t["attention.v_conv1d.weight"].reshape(-1, 1, self.gdp_conv_k)

            if state_cache is not None and is_decode:
                # 1-token causal conv1d update using cached last (K-1)=3 raw inputs
                cstate = state_cache[blk.block_idx]
                q_win = torch.cat([cstate["q_conv"], q.transpose(1, 2)], dim=-1)  # [B, D, 4]
                k_win = torch.cat([cstate["k_conv"], k.transpose(1, 2)], dim=-1)
                v_win = torch.cat([cstate["v_conv"], v.transpose(1, 2)], dim=-1)
                cstate["q_conv"] = q_win[:, :, 1:].contiguous()
                cstate["k_conv"] = k_win[:, :, 1:].contiguous()
                cstate["v_conv"] = v_win[:, :, 1:].contiguous()
                q = F.silu((q_win.float() * qw.squeeze(1).float()).sum(dim=-1)).to(q.dtype).unsqueeze(1)
                k = F.silu((k_win.float() * kw.squeeze(1).float()).sum(dim=-1)).to(k.dtype).unsqueeze(1)
                v = F.silu((v_win.float() * vw.squeeze(1).float()).sum(dim=-1)).to(v.dtype).unsqueeze(1)
                ssm_state = cstate["ssm"]
            else:
                q_raw = q.transpose(1, 2)  # [B, D, L]
                k_raw = k.transpose(1, 2)
                v_raw = v.transpose(1, 2)
                if state_cache is not None:
                    pad_len = self.gdp_conv_k - 1
                    def _tail(x_t: torch.Tensor) -> torch.Tensor:
                        if x_t.shape[-1] >= pad_len:
                            return x_t[:, :, -pad_len:].contiguous()
                        z = x_t.new_zeros((bsz, x_t.shape[1], pad_len))
                        z[:, :, -x_t.shape[-1]:] = x_t
                        return z
                    ssm_state = torch.zeros(
                        (bsz, self.gdp_v_heads, self.gdp_v_dim, self.gdp_qk_dim),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    state_cache[blk.block_idx] = {
                        "q_conv": _tail(q_raw),
                        "k_conv": _tail(k_raw),
                        "v_conv": _tail(v_raw),
                        "ssm": ssm_state,
                    }
                else:
                    ssm_state = torch.zeros(
                        (bsz, self.gdp_v_heads, self.gdp_v_dim, self.gdp_qk_dim),
                        dtype=torch.float32,
                        device=self.device,
                    )
                pad = self.gdp_conv_k - 1
                q = F.silu(F.conv1d(q_raw.float(), qw.float(), groups=qw.shape[0], padding=pad)[..., :seq_len]).to(q.dtype).transpose(1, 2)
                k = F.silu(F.conv1d(k_raw.float(), kw.float(), groups=kw.shape[0], padding=pad)[..., :seq_len]).to(k.dtype).transpose(1, 2)
                v = F.silu(F.conv1d(v_raw.float(), vw.float(), groups=vw.shape[0], padding=pad)[..., :seq_len]).to(v.dtype).transpose(1, 2)

            q = q.view(bsz, seq_len, self.gdp_qk_heads, self.gdp_qk_dim)
            k = k.view(bsz, seq_len, self.gdp_qk_heads, self.gdp_nh, self.gdp_qk_dim)
            v = v.view(bsz, seq_len, self.gdp_v_heads, self.gdp_nh, self.gdp_v_dim)
            g = -torch.exp(t["attention.decay.A_log"]) * F.softplus(
                decay.float() + t["attention.decay.dt_bias"]
            )
            beta = torch.sigmoid(beta_logits.float()).view(bsz, seq_len, self.gdp_v_heads, self.gdp_nh)

            if is_decode:
                gdp_out, _ = gated_delta_rule_step_torch(q, k, v, g, beta, ssm_state)
            else:
                gdp_out, _ = gated_delta_product_prefill(q, k, v, g, beta, ssm_state)
            gdp_out = gdp_out.reshape(bsz, seq_len, self.gdp_v_heads * self.gdp_v_dim)
            normed_gdp = group_rms_norm_gated_silu(
                gdp_out, gate, t["attention.o_norm.weight"], group_size=self.gdp_v_dim, eps=self.norm_eps
            )
            mixer_out = F.linear(normed_gdp, t["attention.wo.weight"])
        else:
            # Sparse MQA (NoPE); exact for seq_len <= 2048
            q = F.linear(mixer_in, t["attention.wq.weight"]).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = F.linear(mixer_in, t["attention.wk.weight"]).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = F.linear(mixer_in, t["attention.wv.weight"]).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if state_cache is not None:
                if is_decode:
                    kc, vc = state_cache[blk.block_idx]
                    k = torch.cat([kc, k], dim=2)
                    v = torch.cat([vc, v], dim=2)
                state_cache[blk.block_idx] = (k, v)
            assert k.shape[2] <= 2048, f"Sequence length {k.shape[2]} exceeds exact MQA bound (dsa.topk=2048)"
            attn_out = F.scaled_dot_product_attention(
                q, k, v, is_causal=(seq_len > 1), scale=self.head_dim ** -0.5, enable_gqa=True
            )
            mixer_out = F.linear(
                attn_out.transpose(1, 2).reshape(bsz, seq_len, self.n_heads * self.head_dim),
                t["attention.wo.weight"],
            )

        streams = wide_write(
            streams,
            mixer_out,
            t["attention_connection.writer.write_logit"],
            t["attention_connection.writer.discount.retention_logit"],
            self.max_forget,
        )

        topk_ids_out = None
        if blk.ffn_type != "none":
            ffn_in = wide_read_norm(
                streams,
                t["ffn_connection.reader.read_logit"],
                t["ffn_norm.weight"],
                self.norm_eps,
            )
            if blk.ffn_type == "dense":
                h = clamped_relu2(F.linear(ffn_in, t["ffn.ffn.w1.weight"]), self.clamp_scale)
                ffn_out = F.linear(h, t["ffn.ffn.w2.weight"])
            else:
                assert shortcut_in is not None
                routed_out, topk_ids_out = self._run_moe_routed(blk, shortcut_in)
                sh_h = clamped_relu2(F.linear(ffn_in, t["shared_experts.w1.weight"]), self.clamp_scale)
                shared_out = F.linear(sh_h, t["shared_experts.w2.weight"])
                ffn_out = routed_out + shared_out

            streams = wide_write(
                streams,
                ffn_out,
                t["ffn_connection.writer.write_logit"],
                t["ffn_connection.writer.discount.retention_logit"],
                self.max_forget,
            )

        return streams, topk_ids_out

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        state_cache: dict[int, Any] | None = None,
        is_decode: bool = False,
        return_logits: bool = False,
        last_logit_only: bool = True,
    ) -> tuple[np.ndarray, torch.Tensor | None]:
        """Run forward pass and return `(routing_ids [B, L, 28, 10] uint16, logits|None)`."""
        bsz, seq_len = input_ids.shape
        x = F.embedding(input_ids, self.tok_embeddings)  # [B, L, D]
        streams = x.repeat(1, 1, self.num_streams)  # [B, L, 3*D]

        routes = torch.empty(
            (bsz, seq_len, self.num_moe_layers, self.top_k), dtype=torch.int32, device=self.device
        )
        for blk in self.blocks:
            streams, topk_ids = self._run_block(blk, streams, state_cache, is_decode=is_decode)
            if topk_ids is not None:
                routes[:, :, blk.moe_index, :] = topk_ids

        logits = None
        if return_logits:
            h = wide_read_norm(streams, self.final_read_logit, self.final_norm, self.norm_eps)
            if last_logit_only:
                h = h[:, -1:, :]
            logits = F.linear(h.float(), self.lm_head.float())
        return routes.to(torch.uint16).cpu().numpy(), logits

    @torch.inference_mode()
    def generate_and_capture(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 256,
        temperature: float = 1.0,
        min_p: float = 0.005,
        eos_id: int = 2,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Prefill prompt + autoregressive decode with strict phase separation.

        Returns:
            prefill_routes: [len(prompt_ids), 28, 10] uint16
            decode_routes:  [num_forwarded_decode_tokens, 28, 10] uint16
            generated_ids:  list[int] of generated token IDs
        """
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed)

        cache: dict[int, Any] = {}
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        prefill_routes, logits = self.forward(inp, state_cache=cache, is_decode=False, return_logits=True, last_logit_only=True)
        prefill_routes = prefill_routes[0]  # [P, 28, 10]

        def _sample(step_logits: torch.Tensor) -> int:
            l = step_logits[0, 0]
            if temperature <= 0.0:
                return int(torch.argmax(l).item())
            probs = torch.softmax(l / temperature, dim=-1)
            if min_p > 0.0:
                max_p = probs.max()
                probs = torch.where(probs >= max_p * min_p, probs, torch.zeros_like(probs))
                probs = probs / probs.sum()
            return int(torch.multinomial(probs, num_samples=1, generator=gen).item())

        generated: list[int] = []
        decode_steps: list[np.ndarray] = []
        next_tok = _sample(logits)
        generated.append(next_tok)

        for _ in range(max_new_tokens - 1):
            if next_tok == eos_id:
                break
            step_inp = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
            step_routes, logits = self.forward(step_inp, state_cache=cache, is_decode=True, return_logits=True, last_logit_only=True)
            decode_steps.append(step_routes[0])  # [1, 28, 10]
            next_tok = _sample(logits)
            generated.append(next_tok)

        if decode_steps:
            decode_routes = np.concatenate(decode_steps, axis=0)
        else:
            decode_routes = np.empty((0, self.num_moe_layers, self.top_k), dtype=np.uint16)
        return prefill_routes, decode_routes, generated


def run_sanity_check(runner: MistralLarge5NanoRunner, tekken_path: Path) -> dict[str, Any]:
    """Verify real model coherence and exact routing invariants before bulk capture."""
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tok = MistralTokenizer.from_file(str(tekken_path))
    inner = tok.instruct_tokenizer.tokenizer

    tests = [
        ("math", "How many prime numbers are there below 20? List them and give the count."),
        ("ja", "日本の首都はどこですか？一文で簡潔に答えてください。"),
    ]
    results = []
    for name, text in tests:
        ids = [1, 3] + inner.encode(text, bos=False, eos=False) + [4]
        t0 = time.monotonic()
        pf_r, dec_r, gen_ids = runner.generate_and_capture(
            ids, max_new_tokens=64, temperature=0.0, min_p=0.0, seed=0
        )
        dt = time.monotonic() - t0
        decoded = inner.decode(gen_ids)
        # Strict routing invariants
        assert pf_r.shape == (len(ids), 28, 10), f"Bad prefill shape {pf_r.shape}"
        assert dec_r.ndim == 3 and dec_r.shape[1:] == (28, 10), f"Bad decode shape {dec_r.shape}"
        for arr in (pf_r, dec_r):
            if len(arr):
                assert int(arr.min()) >= 0 and int(arr.max()) < 512
                s = np.sort(arr, axis=-1)
                assert not (s[..., 1:] == s[..., :-1]).any(), "Duplicate expert in top-k!"
        print(f"[sanity:{name}] prefill={len(ids)} tok, decode={len(dec_r)} obs tok ({len(gen_ids)} gen) in {dt:.2f}s", flush=True)
        print(f"  output: {decoded[:240]!r}", flush=True)
        results.append({
            "name": name,
            "prefill_tokens": len(ids),
            "decode_observed_tokens": int(len(dec_r)),
            "generated_tokens": len(gen_ids),
            "elapsed_sec": round(dt, 2),
            "preview": decoded[:200],
        })
    return {"passed": True, "tests": results}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--corpus-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model-revision", type=str, required=True)
    p.add_argument("--runtime-revision", type=str, required=True)
    p.add_argument("--run-id", type=str, default="nemo-nano-mxfp4-500k-01")
    p.add_argument("--batch-size", type=int, default=2, help="Prefill batch size of 2048-tok chunks")
    p.add_argument("--decode-max-tokens", type=int, default=256)
    p.add_argument("--mode", choices=["sanity", "pilot", "full"], default="full")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    traces_dir = args.out_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    runner = MistralLarge5NanoRunner(args.model_dir, device="cuda")

    # Save exact layer ID mapping (vLLM decoder block ID <-> checkpoint sublayer ID)
    layer_mapping = []
    for blk in runner.blocks:
        if blk.ffn_type == "moe":
            layer_mapping.append({
                "moe_axis_index": blk.moe_index,
                "layer_id": blk.block_idx,
                "checkpoint_sublayer_ids": blk.sublayer_ids,
                "checkpoint_weights_sublayer_id": blk.sublayer_ids[0],
                "mixer_type": blk.mixer_type,
            })
    (args.out_dir / "layer_id_mapping.json").write_text(
        json.dumps(layer_mapping, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    sanity = run_sanity_check(runner, args.model_dir / "tekken.json")
    (args.out_dir / "sanity_report.json").write_text(
        json.dumps(sanity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.mode == "sanity":
        return

    corpus_manifest = json.loads((args.corpus_dir / "corpus_manifest.json").read_text(encoding="utf-8"))
    provenance = {
        "model_revision": args.model_revision,
        "runtime_revision": args.runtime_revision,
        "run_id": args.run_id,
        "data_kind": "model_trace",
    }
    layer_ids = runner.moe_block_ids

    manifest_all: list[dict[str, Any]] = []
    manifest_dev: list[dict[str, Any]] = []
    manifest_holdout: list[dict[str, Any]] = []

    # 1. Prefill capture per domain (dev + holdout separated cleanly)
    t_start = time.monotonic()
    total_prefill_tok = 0
    for dom, dmeta in corpus_manifest["domains"].items():
        arr = np.load(args.corpus_dir / dmeta["npy"], allow_pickle=False)  # [C, 2048]
        n_chunks = int(dmeta["chunks"])
        n_dev = int(dmeta["dev_chunks"])
        if args.mode == "pilot":
            # ~5 chunks (~10K tok) per domain for pilot
            n_chunks = min(n_chunks, 6)
            n_dev = max(1, n_chunks - 1)
            arr = arr[:n_chunks]

        dom_routes_dev: list[np.ndarray] = []
        dom_routes_hold: list[np.ndarray] = []
        bs = args.batch_size
        t_dom = time.monotonic()
        for start in range(0, n_chunks, bs):
            end = min(start + bs, n_chunks)
            batch_ids = torch.from_numpy(arr[start:end].astype(np.int64)).to(runner.device)
            batch_routes, _ = runner.forward(batch_ids, state_cache=None, is_decode=False, return_logits=False)
            for local_i, global_i in enumerate(range(start, end)):
                chunk_r = batch_routes[local_i]  # [2048, 28, 10] uint16
                if global_i < n_dev:
                    dom_routes_dev.append(chunk_r)
                else:
                    dom_routes_hold.append(chunk_r)
            total_prefill_tok += (end - start) * arr.shape[1]
            if (end % (bs * 5) == 0) or end == n_chunks:
                elapsed = time.monotonic() - t_start
                tps = total_prefill_tok / max(elapsed, 1e-6)
                print(
                    f"[prefill:{dom}] {end}/{n_chunks} chunks | total={total_prefill_tok:,} tok | {tps:,.0f} tok/s",
                    flush=True,
                )

        # Save per-chunk OR per-domain-split .npy (saving in 4-chunk blocks gives rich cumulative coverage curve!)
        block_sz = 4
        for split_name, chunks_list, target_manifest in (
            ("dev", dom_routes_dev, manifest_dev),
            ("holdout", dom_routes_hold, manifest_holdout),
        ):
            for b_idx in range(0, len(chunks_list), block_sz):
                part = np.concatenate(chunks_list[b_idx : b_idx + block_sz], axis=0)
                trace_id = f"prefill-{dom}-{split_name}-{b_idx // block_sz:03d}"
                rel_npy = f"traces/{trace_id}.npy"
                np.save(args.out_dir / rel_npy, part, allow_pickle=False)
                rec = {
                    "trace_id": trace_id,
                    "npy": rel_npy,
                    "phase": "prefill",
                    "domain": dom,
                    "layer_ids": layer_ids,
                    "provenance": provenance,
                }
                manifest_all.append(rec)
                target_manifest.append(rec)
        print(f"[prefill:{dom}] finished {n_chunks} chunks in {time.monotonic() - t_dom:.1f}s", flush=True)

    # 2. Real autoregressive Decode capture (strictly separated from prefill!)
    decode_prompts = json.loads((args.corpus_dir / "decode_prompts.json").read_text(encoding="utf-8"))
    if args.mode == "pilot":
        decode_prompts = decode_prompts[:8]

    decode_by_domain: dict[str, list[np.ndarray]] = {}
    t_dec = time.monotonic()
    total_dec_tok = 0
    for idx, item in enumerate(decode_prompts):
        dom = item["domain"]
        prompt_ids = item["input_ids"]
        pf_r, dec_r, gen_ids = runner.generate_and_capture(
            prompt_ids,
            max_new_tokens=args.decode_max_tokens,
            temperature=1.0,
            min_p=0.005,
            seed=1000 + idx,
        )
        # Note: prompt prefill of decode prompts is NOT double-counted into prefill corpus;
        # we strictly record ONLY the observed decode steps into phase="decode".
        if len(dec_r) > 0:
            decode_by_domain.setdefault(dom, []).append(dec_r)
            total_dec_tok += len(dec_r)
        if (idx + 1) % 4 == 0 or (idx + 1) == len(decode_prompts):
            dt = time.monotonic() - t_dec
            print(
                f"[decode] {idx+1}/{len(decode_prompts)} prompts | obs_decode_tok={total_dec_tok:,} | {total_dec_tok/max(dt,1e-6):.1f} tok/s",
                flush=True,
            )

    for dom, arrs in sorted(decode_by_domain.items()):
        part = np.concatenate(arrs, axis=0)
        trace_id = f"decode-{dom}-000"
        rel_npy = f"traces/{trace_id}.npy"
        np.save(args.out_dir / rel_npy, part, allow_pickle=False)
        rec = {
            "trace_id": trace_id,
            "npy": rel_npy,
            "phase": "decode",
            "domain": dom,
            "layer_ids": layer_ids,
            "provenance": provenance,
        }
        manifest_all.append(rec)

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    _write_jsonl(args.out_dir / "manifest_all.jsonl", manifest_all)
    _write_jsonl(args.out_dir / "manifest_prefill_dev.jsonl", manifest_dev)
    _write_jsonl(args.out_dir / "manifest_prefill_holdout.jsonl", manifest_holdout)
    print(
        f"[DONE] Prefill={total_prefill_tok:,} tok, Decode={total_dec_tok:,} tok | "
        f"manifests written to {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
