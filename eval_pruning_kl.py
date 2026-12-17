#!/usr/bin/env python3
"""Batched decode_dev capture + Hybrid Prefill/Decode (Uniform & Layer-Aware) map builder + Held-out KL/NLL evaluator.

Zero-leakage protocol:
  - Ranking data (DEV only):
      * prefill_dev: 485,376 tokens (90% split from run_full)
      * decode_dev:  ~16,000 tokens (64 new diverse prompts across ja, code, en_math, tools_reasoning)
  - Evaluation data (strictly unseen HOLDOUT):
      * prefill_holdout: 51,200 tokens (10% split from run_full)
      * decode_holdout:   8,160 tokens (original 32 prompts from run_full)
      * KL / NLL / Top-1 eval: 18,432 unseen positions across all 5 domains
        (2x2048 for ja, code, en_math, tools_reasoning + 1x2048 for zh_multi)

Pruning semantics:
  Physical expert pruning of layer l to surviving set K_l subset of {0..511} is exact:
  router selection keys for dropped experts e not in K_l are masked to -inf BEFORE top-10,
  and the top-10 sigmoid weights over surviving experts are renormalized to routed_scale=3.16.
  This is bit-for-bit identical to removing dropped experts from the checkpoint and shrinking
  gate.weight / router_biases to |K_l| rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ml5_capture import (
    BlockWeights,
    MistralLarge5NanoRunner,
    clamped_relu2,
    dequantize_mxfp4_2d,
    rms_norm,
    wide_read_norm,
    wide_write,
)

EXPERT_BYTES_PER_LAYER = 4096 * 384 + 4096 * 24 + 768 * 2048 + 768 * 128

# 64 NEW prompts (disjoint from the 32 holdout prompts in build_corpus.py!)
NEW_DECODE_DEV_PROMPTS: list[tuple[str, str]] = [
    # ja (16)
    ("ja", "日本の高度経済成長期における産業構造の変化と都市化の影響について、具体例を交えて説明してください。"),
    ("ja", "CRISPR-Cas9を用いたゲノム編集技術の基本原理と、医療応用における倫理的課題を整理してください。"),
    ("ja", "TCPとQUIC（HTTP/3）のハンドシェイク・輻輳制御・ヘッドオブラインブロッキングの違いを比較解説してください。"),
    ("ja", "平安時代の仮名文学の成立が日本語の表現力や文化史に果たした役割について論じてください。"),
    ("ja", "深層学習におけるAttention機構からTransformerへの発展、および長文脈処理の計算量課題を説明してください。"),
    ("ja", "日本の地震防災における耐震・免震・制震構造の違いと、それぞれ適した建築物の特徴を述べてください。"),
    ("ja", "中央銀行による金融緩和政策と金利操作が為替レート・物価・実体経済へ波及する経路を解説してください。"),
    ("ja", "Linuxカーネルの仮想記憶管理（ページテーブル、TLB、Copy-on-Write）の仕組みを分かりやすく説明してください。"),
    ("ja", "光合成の明反応とカルビン回路におけるATPおよびNADPHの役割を段階的に説明してください。"),
    ("ja", "日本語のアクセント体系（東京式・京阪式など）の特徴と、音声合成における韻律制御の難しさを解説してください。"),
    ("ja", "リチウムイオン電池の正極・負極材料の進化と、全固体電池が注目される技術的理由を述べてください。"),
    ("ja", "ソフトウェア開発における継続的インテグレーション（CI）とカナリアリリースの設計原則を整理してください。"),
    ("ja", "日本の農業におけるスマート農業（ドローン・衛星リモートセンシング・自動運転農機）の現状と課題を説明してください。"),
    ("ja", "統計的仮説検定におけるp値、第一種・第二種の過誤、検出力の意味を実例で説明してください。"),
    ("ja", "浮世絵の多色摺り木版画（錦絵）の制作工程と、ジャポニスムとして欧州絵画に与えた影響を解説してください。"),
    ("ja", "コンテナ技術（namespace / cgroups / overlayfs）が仮想マシンと異なる点とセキュリティ上の注意点を述べてください。"),
    # code (16)
    ("code", "Implement a B-Tree (order t) with insert and search in Python, including node splitting and clear type annotations."),
    ("code", "Write a C++20 thread pool with work-stealing or bounded queue, std::jthread, and future-returning submit()."),
    ("code", "Implement a Raft consensus log replication and leader election state machine skeleton in Rust with unit tests."),
    ("code", "Write a Python async rate limiter implementing both Token Bucket and Sliding Window Log algorithms."),
    ("code", "Implement a suffix array and Kasai's LCP array construction in C++ with O(n log n) time complexity."),
    ("code", "Write a TypeScript recursive descent parser and evaluator for arithmetic expressions with variables, precedence, and unary operators."),
    ("code", "Implement consistent hashing with virtual nodes in Go, supporting node add/remove and minimal key remapping."),
    ("code", "Write a CUDA C++ kernel for block-level parallel prefix sum (Blelloch scan) with bank-conflict-free shared memory indexing."),
    ("code", "Implement a persistent (immutable) segment tree in Python supporting point updates and historical range sum queries."),
    ("code", "Write a SQL migration and query set for a double-entry ledger system enforcing balance invariants via constraints and triggers."),
    ("code", "Implement a Bloom filter and Counting Bloom filter in Rust with configurable false-positive rate and optimal hash count."),
    ("code", "Write a Python implementation of the Aho-Corasick multi-pattern string matching automaton with failure links."),
    ("code", "Implement a minimal HTTP/1.1 chunked transfer-encoding parser in Go using io.Reader with strict bounds checks."),
    ("code", "Write a PyTorch custom autograd Function for straight-through estimator (STE) symmetric int8 quantization."),
    ("code", "Implement Tarjan's strongly connected components (SCC) algorithm in TypeScript with iterative DFS to avoid stack overflow."),
    ("code", "Write a Bash + awk log analyzer that computes p50, p95, p99 latencies and error rates per endpoint from nginx access logs."),
    # en_math (16)
    ("en_math", "Prove Euler's totient theorem and use it to compute 7^2026 mod 100 step by step."),
    ("en_math", "State and prove the Spectral Theorem intuition for real symmetric matrices, and explain why eigenvectors of distinct eigenvalues are orthogonal."),
    ("en_math", "Evaluate the integral of x^2 * exp(-x) from 0 to infinity using integration by parts and relate it to the Gamma function."),
    ("en_math", "A bag has 5 red and 7 blue balls. Three balls are drawn without replacement. Compute the exact probability distribution of the number of red balls."),
    ("en_math", "Prove that the harmonic series diverges, and show how the integral test bounds H_n between ln(n+1) and 1 + ln(n)."),
    ("en_math", "Explain Bayes' theorem with a concrete medical screening example where base rate neglect leads to a counterintuitive posterior probability."),
    ("en_math", "Find the eigenvalues, eigenvectors, and matrix exponential exp(tA) for A = [[1, 2], [0, 3]]."),
    ("en_math", "Prove that every finite integral domain is a field, giving each step clearly."),
    ("en_math", "In how many ways can 10 identical coins be distributed among 4 distinct boxes if each box must receive at least 1 coin and at most 5 coins?"),
    ("en_math", "Derive the Black-Scholes PDE intuition from delta hedging and explain what implied volatility smile means."),
    ("en_math", "Compare gradient descent, momentum, and AdamW optimization dynamics on ill-conditioned quadratic bowls."),
    ("en_math", "Prove Cauchy-Schwarz inequality in an inner product space and identify the exact condition for equality."),
    ("en_math", "Solve the differential equation y'' - 4y' + 4y = e^(2x) and find the particular solution with y(0)=1, y'(0)=0."),
    ("en_math", "Explain why floating-point summation loses precision and how Kahan compensated summation bounds the error."),
    ("en_math", "Derive the Shannon entropy of a geometric distribution with parameter p and interpret it in bits."),
    ("en_math", "Show that a connected graph has an Eulerian circuit if and only if every vertex has even degree."),
    # tools_reasoning (16)
    ("tools_reasoning", "Design a JSON tool schema for a database query & schema inspection agent with read-only safety constraints, then walk through a 3-step tool-use plan."),
    ("tools_reasoning", "Five people sit in a row. Alice is not next to Bob. Carol is immediately to the left of Dave. Eve is at one end. Bob is in the middle. Determine all valid seating orders."),
    ("tools_reasoning", "You have a 3-liter jug and a 5-liter jug with unlimited water. Measure exactly 4 liters in the minimum number of steps and prove minimality."),
    ("tools_reasoning", "Write a structured incident-response tool-calling workflow (check_metrics, fetch_logs, inspect_deploy, rollback) for a sudden 5xx spike in a microservice."),
    ("tools_reasoning", "A clock shows 3:15. What is the exact angle in degrees between the hour hand and the minute hand? Generalize to H:M."),
    ("tools_reasoning", "Given tasks A(3h), B(2h, depends on A), C(4h, depends on A), D(2h, depends on B,C), E(1h, depends on C), compute the critical path and earliest/latest start times."),
    ("tools_reasoning", "Design an OpenAI-compatible function calling schema for calendar scheduling with conflict detection and timezone normalization, plus an example call."),
    ("tools_reasoning", "An item's price increases by 25%, then decreases by 20%, then increases by 10%. What is the net percentage change? Verify with an example."),
    ("tools_reasoning", "Convert the IPv4 CIDR block 192.168.42.130/26 into network address, broadcast address, subnet mask, and usable host range."),
    ("tools_reasoning", "You have 12 identical-looking coins, one of which is counterfeit (either heavier or lighter). Outline a 3-weighing balance-scale strategy to identify it."),
    ("tools_reasoning", "Write a JSON schema and step-by-step agent reasoning trace for reconciling mismatched invoices against shipment receipts."),
    ("tools_reasoning", "If 6 machines take 6 minutes to make 6 widgets, how long do 100 machines take to make 100 widgets? Explain the rate invariant."),
    ("tools_reasoning", "A snail climbs 3 meters up a 10-meter well each day and slides down 2 meters each night. On which day does it reach the top?"),
    ("tools_reasoning", "Create a multi-tool debugging plan (search_code, run_test, git_blame, diff_patch) to isolate a flaky concurrency test failure."),
    ("tools_reasoning", "Calculate the exact number of trailing zeros in 100! (100 factorial) and explain why powers of 5 govern the count."),
    ("tools_reasoning", "Three switches outside a closed room control three light bulbs inside. You may enter the room only once. How do you determine which switch controls which bulb?"),
]


class PrunableML5Runner(MistralLarge5NanoRunner):
    """Extends MistralLarge5NanoRunner with:
      1) Fast batched autoregressive decode (`generate_batch_and_capture`)
      2) Exact per-layer surviving-expert mask (`set_keep_mask`) for physical pruning KL/NLL eval
    """

    def __init__(self, model_dir: Path, device: str = "cuda"):
        super().__init__(model_dir, device=device)
        # Optional [28, 512] bool mask on GPU (True = kept, False = pruned)
        self.keep_mask: torch.Tensor | None = None

    def set_keep_mask(self, keep_mask: np.ndarray | None) -> None:
        if keep_mask is None:
            self.keep_mask = None
        else:
            assert keep_mask.shape == (self.num_moe_layers, self.num_experts)
            self.keep_mask = torch.from_numpy(keep_mask.astype(bool)).to(self.device)

    def _run_moe_routed(
        self,
        blk: BlockWeights,
        shortcut_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = shortcut_in.shape
        x_flat = shortcut_in.reshape(-1, orig_shape[-1])
        n_tok = x_flat.shape[0]
        t = blk.tensors

        router_logits = F.linear(x_flat.float(), t["gate.weight"])
        scores = torch.sigmoid(router_logits)
        bias = t["router_biases"].float()
        keys = router_logits + bias if self.router_bias_space == "logit" else scores + bias

        # Apply physical expert pruning mask BEFORE top-10 selection!
        if self.keep_mask is not None:
            layer_keep = self.keep_mask[blk.moe_index]  # [512] bool
            keys = keys.masked_fill(~layer_keep.unsqueeze(0), float("-inf"))

        topk_ids = torch.topk(keys, k=self.top_k, dim=-1).indices
        topk_weights = scores.gather(-1, topk_ids)
        topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True)) * self.routed_scale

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

        offset = 0
        for eid, cnt in enumerate(counts):
            if cnt == 0:
                continue
            tok_slice = sorted_tok_idx[offset : offset + cnt]
            w_slice = sorted_weights[offset : offset + cnt]
            offset += cnt

            xe = routed_in[tok_slice]
            w1_bf16 = dequantize_mxfp4_2d(w1_q[eid], w1_s[eid], self._buf_w1)
            h = clamped_relu2(F.linear(xe, w1_bf16), self.clamp_scale)
            w2_bf16 = dequantize_mxfp4_2d(w2_q[eid], w2_s[eid], self._buf_w2)
            ye = F.linear(h, w2_bf16).float() * w_slice.unsqueeze(-1)
            routed_accum.index_add_(0, tok_slice, ye)

        routed_normed = rms_norm(routed_accum, t["routed_expert_norm.weight"], self.norm_eps)
        routed_out = F.linear(routed_normed, t["routed_expert_up_proj.weight"])
        return routed_out.view(orig_shape), topk_ids.view(*orig_shape[:-1], self.top_k)

    @torch.inference_mode()
    def generate_batch_and_capture(
        self,
        prompt_list: list[list[int]],
        max_new_tokens: int = 256,
        temperature: float = 1.0,
        min_p: float = 0.005,
        eos_id: int = 2,
        seed: int = 2000,
    ) -> list[np.ndarray]:
        """Exact zero-padding batched decode capture.

        Prefills each prompt individually (exact length, zero left-padding!) and then
        stacks the per-layer GDP states + MQA KV caches (with causal padding mask for MQA
        via per-prompt exact attention OR uniform-length prompt alignment? Wait: even simpler!
        Pad prompt KV caches to max_prompt_len with attention mask, OR pad MQA K/V with mask!).
        """
        bsz = len(prompt_list)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed)

        # 1. Exact individual prefill -> gather per-sequence states cleanly (0.5s total for 16 prompts!)
        per_seq_caches: list[dict[int, Any]] = []
        first_logits = []
        prompt_lens = []
        for pids in prompt_list:
            c: dict[int, Any] = {}
            inp = torch.tensor([pids], dtype=torch.long, device=self.device)
            _, lg = self.forward(inp, state_cache=c, is_decode=False, return_logits=True, last_logit_only=True)
            per_seq_caches.append(c)
            first_logits.append(lg[0, 0])  # [V]
            prompt_lens.append(len(pids))

        max_plen = max(prompt_lens)
        # Build unified batched cache
        batched_cache: dict[int, Any] = {}
        for blk in self.blocks:
            bidx = blk.block_idx
            if blk.mixer_type == "linear_attention":
                batched_cache[bidx] = {
                    "q_conv": torch.cat([c[bidx]["q_conv"] for c in per_seq_caches], dim=0),
                    "k_conv": torch.cat([c[bidx]["k_conv"] for c in per_seq_caches], dim=0),
                    "v_conv": torch.cat([c[bidx]["v_conv"] for c in per_seq_caches], dim=0),
                    "ssm": torch.cat([c[bidx]["ssm"] for c in per_seq_caches], dim=0),
                }
            else:
                # Left-pad K/V to max_plen and track valid mask [B, 1, 1, kv_len]
                ks, vs = [], []
                for i, c in enumerate(per_seq_caches):
                    k_i, v_i = c[bidx]  # [1, 1, L_i, 256]
                    pad_l = max_plen - prompt_lens[i]
                    if pad_l > 0:
                        k_i = F.pad(k_i, (0, 0, pad_l, 0))
                        v_i = F.pad(v_i, (0, 0, pad_l, 0))
                    ks.append(k_i)
                    vs.append(v_i)
                batched_cache[bidx] = (torch.cat(ks, dim=0), torch.cat(vs, dim=0))

        # Valid mask for MQA KV cache: False on left-padding positions, True on real prompt + decode positions
        kv_valid = torch.zeros((bsz, max_plen), dtype=torch.bool, device=self.device)
        for i, pl in enumerate(prompt_lens):
            kv_valid[i, max_plen - pl :] = True

        def _sample_batch(step_logits: torch.Tensor) -> torch.Tensor:
            # step_logits: [B, V]
            probs = torch.softmax(step_logits / temperature, dim=-1)
            if min_p > 0.0:
                max_p = probs.max(dim=-1, keepdim=True).values
                probs = torch.where(probs >= max_p * min_p, probs, torch.zeros_like(probs))
                probs = probs / probs.sum(dim=-1, keepdim=True)
            return torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)  # [B]

        next_toks = _sample_batch(torch.stack(first_logits, dim=0))  # [B]
        finished = (next_toks == eos_id)
        per_seq_routes: list[list[np.ndarray]] = [[] for _ in range(bsz)]

        for _ in range(max_new_tokens - 1):
            if bool(finished.all().item()):
                break
            active_mask = (~finished).cpu().numpy()
            # Append True to kv_valid for new step
            kv_valid = torch.cat([kv_valid, torch.ones((bsz, 1), dtype=torch.bool, device=self.device)], dim=1)
            attn_mask = kv_valid[:, None, None, :]  # [B, 1, 1, kv_len]

            step_inp = next_toks.unsqueeze(1)  # [B, 1]
            x = F.embedding(step_inp, self.tok_embeddings)
            streams = x.repeat(1, 1, self.num_streams)
            routes = torch.empty((bsz, 1, self.num_moe_layers, self.top_k), dtype=torch.int32, device=self.device)

            for blk in self.blocks:
                t = blk.tensors
                bidx = blk.block_idx
                mixer_in = wide_read_norm(
                    streams, t["attention_connection.reader.read_logit"], t["attention_norm.weight"], self.norm_eps
                )
                shortcut_in = (
                    wide_read_norm(
                        streams, t["shortcut_moe_reader.read_logit"], t["shortcut_moe_pre_norm.weight"], self.norm_eps
                    )
                    if blk.ffn_type == "moe"
                    else None
                )
                if blk.mixer_type == "linear_attention":
                    # Delegate directly to _run_block's GDP path by reusing _run_block logic for linear_attention
                    streams, topk_ids = self._run_block(blk, streams, batched_cache, is_decode=True)
                    if topk_ids is not None:
                        routes[:, :, blk.moe_index, :] = topk_ids
                    continue
                # Full attention with exact per-sequence kv_valid mask
                q = F.linear(mixer_in, t["attention.wq.weight"]).view(bsz, 1, self.n_heads, self.head_dim).transpose(1, 2)
                k = F.linear(mixer_in, t["attention.wk.weight"]).view(bsz, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
                v = F.linear(mixer_in, t["attention.wv.weight"]).view(bsz, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
                kc, vc = batched_cache[bidx]
                k = torch.cat([kc, k], dim=2)
                v = torch.cat([vc, v], dim=2)
                batched_cache[bidx] = (k, v)
                attn_out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, scale=self.head_dim ** -0.5, enable_gqa=True
                )
                mixer_out = F.linear(
                    attn_out.transpose(1, 2).reshape(bsz, 1, self.n_heads * self.head_dim),
                    t["attention.wo.weight"],
                )
                streams = wide_write(
                    streams,
                    mixer_out,
                    t["attention_connection.writer.write_logit"],
                    t["attention_connection.writer.discount.retention_logit"],
                    self.max_forget,
                )
                if blk.ffn_type != "none":
                    ffn_in = wide_read_norm(
                        streams, t["ffn_connection.reader.read_logit"], t["ffn_norm.weight"], self.norm_eps
                    )
                    if blk.ffn_type == "dense":
                        h = clamped_relu2(F.linear(ffn_in, t["ffn.ffn.w1.weight"]), self.clamp_scale)
                        ffn_out = F.linear(h, t["ffn.ffn.w2.weight"])
                    else:
                        assert shortcut_in is not None
                        routed_out, topk_ids = self._run_moe_routed(blk, shortcut_in)
                        routes[:, :, blk.moe_index, :] = topk_ids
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

            h_final = wide_read_norm(streams, self.final_read_logit, self.final_norm, self.norm_eps)
            step_logits = F.linear(h_final[:, 0, :].float(), self.lm_head.float())  # [B, V]
            routes_np = routes.to(torch.uint16).cpu().numpy()  # [B, 1, 28, 10]
            for i in range(bsz):
                if active_mask[i]:
                    per_seq_routes[i].append(routes_np[i])

            next_toks = _sample_batch(step_logits)
            finished = finished | (next_toks == eos_id)

        out = []
        for i in range(bsz):
            if per_seq_routes[i]:
                out.append(np.concatenate(per_seq_routes[i], axis=0))
            else:
                out.append(np.empty((0, self.num_moe_layers, self.top_k), dtype=np.uint16))
        return out


def compute_scores(counts_by_domain: list[np.ndarray]) -> np.ndarray:
    shares = []
    for m in counts_by_domain:
        m_f = m.astype(np.float64)
        shares.append(m_f / np.maximum(m_f.sum(axis=1, keepdims=True), 1.0))
    return np.mean(shares, axis=0)


def make_uniform_mask(scores: np.ndarray, keep_k: int) -> np.ndarray:
    n_layers, n_exp = scores.shape
    mask = np.zeros((n_layers, n_exp), dtype=bool)
    for l in range(n_layers):
        mask[l, np.argsort(-scores[l], kind="stable")[:keep_k]] = True
    return mask


def make_layerwise_mask(scores: np.ndarray, avg_keep: int, min_per_layer: int = 128) -> np.ndarray:
    """Global-threshold layer-aware mask keeping exact total = n_layers * avg_keep experts."""
    n_layers, n_exp = scores.shape
    total_keep = n_layers * avg_keep
    mask = np.zeros((n_layers, n_exp), dtype=bool)
    # First guarantee min_per_layer top experts in every layer
    for l in range(n_layers):
        mask[l, np.argsort(-scores[l], kind="stable")[:min_per_layer]] = True
    rem = total_keep - int(mask.sum())
    if rem > 0:
        masked_scores = np.where(mask, -1.0, scores)
        flat_top = np.argsort(-masked_scores.ravel(), kind="stable")[:rem]
        mask.ravel()[flat_top] = True
    assert int(mask.sum()) == total_keep
    return mask


@torch.inference_mode()
def evaluate_pruning_kl(
    runner: PrunableML5Runner,
    eval_chunks: list[tuple[str, np.ndarray]],
    configs: list[tuple[str, np.ndarray]],
    logit_chunk_tokens: int = 256,
) -> dict[str, Any]:
    """Exact full-vocab FP32 KL(P_base || P_pruned), Top-1, Top-5, Mean NLL, PPL on held-out chunks."""
    # Accumulators per config (+ baseline)
    stats: dict[str, dict[str, float]] = {
        "baseline_512": {"nll_sum": 0.0, "tokens": 0.0, "kl_sum": 0.0, "top1_sum": 0.0, "top5_sum": 0.0}
    }
    per_domain: dict[str, dict[str, dict[str, float]]] = {"baseline_512": {}}
    for name, _ in configs:
        stats[name] = {"nll_sum": 0.0, "tokens": 0.0, "kl_sum": 0.0, "top1_sum": 0.0, "top5_sum": 0.0}
        per_domain[name] = {}

    t0 = time.monotonic()
    for c_idx, (dom, tok_arr) in enumerate(eval_chunks):
        # tok_arr: [L] int32; predict tok_arr[1:] from positions 0..L-2
        inp = torch.from_numpy(tok_arr[:-1].astype(np.int64)).unsqueeze(0).to(runner.device)  # [1, L-1]
        tgt = torch.from_numpy(tok_arr[1:].astype(np.int64)).to(runner.device)  # [L-1]
        n_pos = int(tgt.shape[0])

        # 1. Baseline 512/512 forward -> keep final hidden states [L-1, D] (~12 MB!)
        runner.set_keep_mask(None)
        _, base_logits_full = runner.forward(inp, state_cache=None, is_decode=False, return_logits=True, last_logit_only=False)
        assert base_logits_full is not None
        base_logits = base_logits_full[0]  # [L-1, V] fp32 (~2.1 GiB)

        # Precompute baseline log_probs, probs, top1, top5, NLL in memory-safe micro-chunks
        base_nll = 0.0
        base_top1_list = []
        base_top5_list = []
        base_logp_chunks = []
        for s in range(0, n_pos, logit_chunk_tokens):
            e = min(s + logit_chunk_tokens, n_pos)
            lg = base_logits[s:e]
            lp = F.log_softmax(lg, dim=-1)
            base_nll += float(F.nll_loss(lp, tgt[s:e], reduction="sum").item())
            top5 = torch.topk(lg, k=5, dim=-1).indices
            base_top1_list.append(top5[:, 0])
            base_top5_list.append(top5)
            base_logp_chunks.append(lp.to(torch.bfloat16))  # store compactly or recompute exact?
        # Keep exact fp32 base_logits directly (only 2.1 GiB out of 63 GiB free!)
        del base_logp_chunks

        stats["baseline_512"]["nll_sum"] += base_nll
        stats["baseline_512"]["tokens"] += n_pos
        stats["baseline_512"]["top1_sum"] += n_pos
        stats["baseline_512"]["top5_sum"] += n_pos
        pd_b = per_domain["baseline_512"].setdefault(dom, {"nll_sum": 0.0, "kl_sum": 0.0, "top1_sum": 0.0, "tokens": 0.0})
        pd_b["nll_sum"] += base_nll
        pd_b["top1_sum"] += n_pos
        pd_b["tokens"] += n_pos

        # 2. Evaluate every pruned configuration against EXACT fp32 baseline logits
        for name, mask in configs:
            runner.set_keep_mask(mask)
            _, pr_logits_full = runner.forward(inp, state_cache=None, is_decode=False, return_logits=True, last_logit_only=False)
            assert pr_logits_full is not None
            pr_logits = pr_logits_full[0]

            c_nll = 0.0
            c_kl = 0.0
            c_top1 = 0.0
            c_top5 = 0.0
            for ci, s in enumerate(range(0, n_pos, logit_chunk_tokens)):
                e = min(s + logit_chunk_tokens, n_pos)
                lp_base = F.log_softmax(base_logits[s:e], dim=-1)
                p_base = lp_base.exp()
                lp_pr = F.log_softmax(pr_logits[s:e], dim=-1)
                # Exact KL(P_base || P_pruned) = sum_v P_base(v) * (log P_base(v) - log P_pruned(v))
                kl_val = (p_base * (lp_base - lp_pr)).sum(dim=-1).clamp_min(0.0).sum().item()
                c_kl += float(kl_val)
                c_nll += float(F.nll_loss(lp_pr, tgt[s:e], reduction="sum").item())
                pr_top1 = torch.argmax(pr_logits[s:e], dim=-1)
                c_top1 += float((pr_top1 == base_top1_list[ci]).sum().item())
                c_top5 += float((pr_top1.unsqueeze(-1) == base_top5_list[ci]).any(dim=-1).sum().item())

            del pr_logits_full, pr_logits
            stats[name]["nll_sum"] += c_nll
            stats[name]["kl_sum"] += c_kl
            stats[name]["top1_sum"] += c_top1
            stats[name]["top5_sum"] += c_top5
            stats[name]["tokens"] += n_pos

            pd_c = per_domain[name].setdefault(dom, {"nll_sum": 0.0, "kl_sum": 0.0, "top1_sum": 0.0, "tokens": 0.0})
            pd_c["nll_sum"] += c_nll
            pd_c["kl_sum"] += c_kl
            pd_c["top1_sum"] += c_top1
            pd_c["tokens"] += n_pos

        del base_logits_full, base_logits
        torch.cuda.empty_cache()
        print(f"[kl_eval] chunk {c_idx+1}/{len(eval_chunks)} ({dom}, {n_pos} pos) done in {time.monotonic() - t0:.1f}s", flush=True)

    runner.set_keep_mask(None)
    summary = {}
    base_mean_nll = stats["baseline_512"]["nll_sum"] / stats["baseline_512"]["tokens"]
    for name, st in stats.items():
        tok = st["tokens"]
        mean_nll = st["nll_sum"] / tok
        mean_kl = st["kl_sum"] / tok
        summary[name] = {
            "eval_positions": int(tok),
            "mean_kl": round(mean_kl, 5),
            "top1_match_pct": round(100.0 * st["top1_sum"] / tok, 3),
            "top5_match_pct": round(100.0 * st["top5_sum"] / tok, 3),
            "mean_nll": round(mean_nll, 5),
            "delta_nll": round(mean_nll - base_mean_nll, 5),
            "ppl": round(math.exp(mean_nll), 4),
            "by_domain": {
                d: {
                    "positions": int(v["tokens"]),
                    "mean_kl": round(v["kl_sum"] / v["tokens"], 5),
                    "top1_match_pct": round(100.0 * v["top1_sum"] / v["tokens"], 3),
                    "mean_nll": round(v["nll_sum"] / v["tokens"], 5),
                }
                for d, v in sorted(per_domain[name].items())
            },
        }
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--decode-batch-size", type=int, default=16)
    p.add_argument("--decode-max-tokens", type=int, default=256)
    p.add_argument("--skip-decode-capture", action="store_true")
    args = p.parse_args()

    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tok = MistralTokenizer.from_file(str(args.model_dir / "tekken.json"))
    inner = tok.instruct_tokenizer.tokenizer

    runner = PrunableML5Runner(args.model_dir, device="cuda")
    layer_ids = runner.moe_block_ids

    out_dir = args.work_dir / "pruning_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    dec_dev_dir = out_dir / "decode_dev_traces"
    dec_dev_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Step 1: Capture 64 new prompts for decode_dev (batched, fast!)
    # ------------------------------------------------------------------
    dec_dev_counts_path = out_dir / "decode_dev_counts.json"
    if not args.skip_decode_capture or not dec_dev_counts_path.exists():
        print(f"[step1] Capturing {len(NEW_DECODE_DEV_PROMPTS)} new decode_dev prompts (batch={args.decode_batch_size})...", flush=True)
        encoded = []
        for dom, text in NEW_DECODE_DEV_PROMPTS:
            pids = [1, 3] + inner.encode(text, bos=False, eos=False) + [4]
            encoded.append((dom, pids))

        t0 = time.monotonic()
        by_dom_counts: dict[str, np.ndarray] = {}
        by_dom_tokens: dict[str, int] = {}
        by_dom_arrays: dict[str, list[np.ndarray]] = {}
        total_tok = 0
        for s in range(0, len(encoded), args.decode_batch_size):
            batch = encoded[s : s + args.decode_batch_size]
            doms = [x[0] for x in batch]
            pids_list = [x[1] for x in batch]
            routes_list = runner.generate_batch_and_capture(
                pids_list,
                max_new_tokens=args.decode_max_tokens,
                temperature=1.0,
                min_p=0.005,
                seed=2000 + s,
            )
            for dom, r_arr in zip(doms, routes_list):
                if len(r_arr) == 0:
                    continue
                # Strict invariant checks
                assert r_arr.shape[1:] == (28, 10)
                assert int(r_arr.min()) >= 0 and int(r_arr.max()) < 512
                sr = np.sort(r_arr, axis=-1)
                assert not (sr[..., 1:] == sr[..., :-1]).any()
                by_dom_arrays.setdefault(dom, []).append(r_arr)
                c = by_dom_counts.setdefault(dom, np.zeros((28, 512), dtype=np.int64))
                for l in range(28):
                    c[l] += np.bincount(r_arr[:, l, :].ravel().astype(np.int64), minlength=512)
                by_dom_tokens[dom] = by_dom_tokens.get(dom, 0) + len(r_arr)
                total_tok += len(r_arr)
            dt = time.monotonic() - t0
            print(
                f"[decode_dev] {min(s + args.decode_batch_size, len(encoded))}/{len(encoded)} prompts | "
                f"obs_tok={total_tok:,} | {total_tok / max(dt, 1e-6):.1f} tok/s",
                flush=True,
            )

        # Save decode_dev traces + manifest for kit compatibility
        dec_manifest = []
        for dom, arrs in sorted(by_dom_arrays.items()):
            part = np.concatenate(arrs, axis=0)
            rel = f"decode_dev_traces/decode-dev-{dom}.npy"
            np.save(out_dir / rel, part, allow_pickle=False)
            dec_manifest.append({
                "trace_id": f"decode-dev-{dom}",
                "npy": rel,
                "phase": "decode",
                "domain": dom,
                "layer_ids": layer_ids,
                "provenance": {
                    "model_revision": "9cd610c3f4de49ebdaed5ca745acee74757713d6",
                    "runtime_revision": "mistral5-nemochonk-preview-16916ca8-py-triton",
                    "run_id": "nemo-nano-mxfp4-decode-dev-01",
                    "data_kind": "model_trace",
                },
            })
        (out_dir / "manifest_decode_dev.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in dec_manifest) + "\n", encoding="utf-8"
        )
        dec_dev_counts_path.write_text(
            json.dumps(
                {
                    "total_tokens": total_tok,
                    "by_domain_tokens": by_dom_tokens,
                    "counts_by_domain": {d: m.tolist() for d, m in sorted(by_dom_counts.items())},
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    else:
        print("[step1] Reusing existing decode_dev_counts.json", flush=True)

    dec_dev_obj = json.loads(dec_dev_counts_path.read_text(encoding="utf-8"))
    dec_dev_dom_mats = [np.array(m, dtype=np.int64) for m in dec_dev_obj["counts_by_domain"].values()]
    s_dec_dev = compute_scores(dec_dev_dom_mats)  # [28, 512]

    # Load dev & holdout prefill maps + original holdout decode map (from run_full)
    dev_map = json.loads((args.work_dir / "results_dev/expert_map.json").read_text(encoding="utf-8"))
    hold_map = json.loads((args.work_dir / "results_holdout/expert_map.json").read_text(encoding="utf-8"))
    all_map = json.loads((args.work_dir / "results_all/expert_map.json").read_text(encoding="utf-8"))

    pf_dev_dom_mats = [
        np.array([r["counts"] for r in g["layers"]], dtype=np.int64)
        for g in dev_map["groups"]
        if g["scope"] == "domain"
    ]
    s_pf_dev = compute_scores(pf_dev_dom_mats)
    s_hybrid = 0.5 * s_pf_dev + 0.5 * s_dec_dev

    m_hold_pf = np.array([r["counts"] for r in next(g for g in hold_map["groups"] if g["scope"] == "all")["layers"]], dtype=np.float64)
    hold_dom_groups = [g for g in hold_map["groups"] if g["scope"] == "domain"]
    m_hold_dec = np.array([r["counts"] for r in next(g for g in all_map["groups"] if g["scope"] == "phase" and g["phase"] == "decode")["layers"]], dtype=np.float64)

    # ------------------------------------------------------------------
    # Step 2: Build Hybrid (Uniform + Layer-Aware) & Prefill-only maps
    # ------------------------------------------------------------------
    maps_dir = out_dir / "maps"
    maps_dir.mkdir(parents=True, exist_ok=True)
    eval_configs: list[tuple[str, np.ndarray]] = []
    coverage_table: list[dict[str, Any]] = []

    def _register(name: str, mask: np.ndarray, kind: str, avg_keep: int, save_json: bool = True) -> None:
        eval_configs.append((name, mask))
        per_layer_k = mask.sum(axis=1).tolist()
        hold_pf_cov = 100.0 * float((m_hold_pf * mask).sum() / m_hold_pf.sum())
        hold_dec_cov = 100.0 * float((m_hold_dec * mask).sum() / m_hold_dec.sum())
        dom_cov = {
            g["domain"]: round(
                100.0
                * float(
                    (np.array([r["counts"] for r in g["layers"]], dtype=np.float64) * mask).sum()
                    / np.array([r["counts"] for r in g["layers"]], dtype=np.float64).sum()
                ),
                3,
            )
            for g in hold_dom_groups
        }
        routed_gib = (int(mask.sum()) * EXPERT_BYTES_PER_LAYER) / (1024**3)
        saved_gib = ((28 * 512 - int(mask.sum())) * EXPERT_BYTES_PER_LAYER) / (1024**3)
        row = {
            "config": name,
            "strategy": kind,
            "avg_keep_per_layer": avg_keep,
            "total_kept_slots": int(mask.sum()),
            "min_layer_keep": int(min(per_layer_k)),
            "max_layer_keep": int(max(per_layer_k)),
            "routed_mxfp4_gib": round(routed_gib, 2),
            "saved_vram_gib": round(saved_gib, 2),
            "holdout_prefill_coverage_pct": round(hold_pf_cov, 3),
            "holdout_decode_coverage_pct": round(hold_dec_cov, 3),
            "holdout_by_domain_pct": dom_cov,
            "per_layer_keep_counts": {str(lid): int(k) for lid, k in zip(layer_ids, per_layer_k)},
        }
        coverage_table.append(row)
        if save_json:
            keep_dict = {str(lid): np.flatnonzero(mask[i]).tolist() for i, lid in enumerate(layer_ids)}
            (maps_dir / f"{name}.json").write_text(
                json.dumps(
                    {
                        "schema": "nemochonk-pruning-map/v2",
                        "config": name,
                        "strategy": kind,
                        "selection_basis": "zero-leakage dev only (prefill_dev 485K tok + decode_dev ~16K tok)",
                        "avg_keep_per_layer": avg_keep,
                        "total_kept_slots": int(mask.sum()),
                        "total_experts_per_layer": 512,
                        "layer_ids": layer_ids,
                        "per_layer_keep_counts": row["per_layer_keep_counts"],
                        "keep_experts": keep_dict,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    for k in (480, 448, 416, 384):
        _register(f"keep_{k}_hybrid_uniform", make_uniform_mask(s_hybrid, k), "hybrid_prefill_decode_uniform", k)
        _register(f"keep_{k}_hybrid_layerwise", make_layerwise_mask(s_hybrid, k, min_per_layer=128), "hybrid_prefill_decode_layerwise", k)
    # A/B control: prefill-only 448 uniform to quantify exact benefit of adding decode_dev + layer-aware!
    _register("keep_448_prefill_only_uniform", make_uniform_mask(s_pf_dev, 448), "prefill_only_uniform", 448, save_json=False)

    print("[step2] Holdout routing coverage (strictly unseen holdout prefill + unseen holdout decode):", flush=True)
    for r in coverage_table:
        print(
            f"  {r['config']:30s} | -{r['saved_vram_gib']:5.2f} GiB | "
            f"hold_pf={r['holdout_prefill_coverage_pct']:6.2f}% | hold_dec={r['holdout_decode_coverage_pct']:6.2f}% | "
            f"range=[{r['min_layer_keep']}..{r['max_layer_keep']}]",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Step 3: Exact Held-out KL / Top-1 / Top-5 / NLL / PPL Evaluation
    # ------------------------------------------------------------------
    corpus_mf = json.loads((args.work_dir / "corpus/corpus_manifest.json").read_text(encoding="utf-8"))
    eval_chunks: list[tuple[str, np.ndarray]] = []
    for dom, dmeta in corpus_mf["domains"].items():
        arr = np.load(args.work_dir / "corpus" / dmeta["npy"], allow_pickle=False)
        n_dev = int(dmeta["dev_chunks"])
        hold_slice = arr[n_dev:]  # strictly unseen holdout chunks!
        take = min(2, len(hold_slice))  # 2x2048 for ja/code/en_math/tools_reasoning, 1x2048 for zh_multi = 9 chunks (18,423 pos)
        for i in range(take):
            eval_chunks.append((dom, hold_slice[i]))

    print(f"[step3] Running exact full-vocab FP32 KL/NLL eval on {len(eval_chunks)} unseen holdout chunks ({sum(len(c)-1 for _, c in eval_chunks):,} positions)...", flush=True)
    kl_results = evaluate_pruning_kl(runner, eval_chunks, eval_configs)

    # Merge coverage + KL results into one clean report
    report = {
        "schema": "nemochonk-pruning-kl-validation/v1",
        "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "model_revision": "9cd610c3f4de49ebdaed5ca745acee74757713d6",
        "runtime_revision": "mistral5-nemochonk-preview-16916ca8-py-triton",
        "pruning_semantics": "exact physical expert pruning (dropped experts masked to -inf before top-10, weights renormalized to routed_scale=3.16)",
        "ranking_data": {
            "prefill_dev_tokens": 485376,
            "decode_dev_tokens": int(dec_dev_obj["total_tokens"]),
            "decode_dev_by_domain": dec_dev_obj["by_domain_tokens"],
            "blend": "0.5 * domain_balanced_prefill_dev + 0.5 * domain_balanced_decode_dev",
        },
        "eval_data": {
            "holdout_prefill_coverage_tokens": 51200,
            "holdout_decode_coverage_tokens": 8160,
            "kl_eval_chunks": len(eval_chunks),
            "kl_eval_positions": int(sum(len(c) - 1 for _, c in eval_chunks)),
        },
        "coverage_table": coverage_table,
        "kl_results": kl_results,
    }
    (out_dir / "pruning_kl_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("\n=== FINAL HELD-OUT KL / TOP-1 / NLL SUMMARY ===", flush=True)
    b = kl_results["baseline_512"]
    print(f"  {'baseline_512':30s} | KL=0.00000 | Top-1=100.00% | Top-5=100.00% | NLL={b['mean_nll']:.5f} (PPL {b['ppl']:.3f})", flush=True)
    for r in coverage_table:
        k = kl_results[r["config"]]
        print(
            f"  {r['config']:30s} | KL={k['mean_kl']:.5f} | Top-1={k['top1_match_pct']:6.2f}% | "
            f"Top-5={k['top5_match_pct']:6.2f}% | NLL={k['mean_nll']:.5f} (dNLL={k['delta_nll']:+.5f}, PPL {k['ppl']:.3f}) | "
            f"hold_pf={r['holdout_prefill_coverage_pct']:.2f}% hold_dec={r['holdout_decode_coverage_pct']:.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
