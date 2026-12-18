#!/usr/bin/env python3
"""Single-pass MoE multi-metric collector for NemoChonk Nano (512 experts, top-10, latent 768).

Collects, in ONE forward pass of the unpruned MXFP4 model (without altering original outputs,
KV/GDP caches, or routing decisions):
  1. Frequency & normalized router weight statistics: hits, sum(g), sum(g^2), positions
  2. Weighted output L2 contribution (REAP-style): sum(||y||_2), sum(||y||_2^2)
  3. Signed pairwise interaction Gram matrix (HOPE-style): sum(<y_i, y_j>) and co-occurrence counts
  4. Leave-one-out runner-up substitution error (RAZOR-style, latent_proxy 768-dim):
       m'_i = (Z * (m - y_i) + routed_scale * s_r * f_r) / (Z - s_i + s_r)
       accumulating ||m'_i - m||_2^2 and valid observation counts
  5. Sorted ascending uint16 top-10 expert ID sets per valid position for offline 9-subset analysis

GPU/PyTorch imports are strictly lazy so CPU-only consumers (verify, maps, preflight) never require CUDA.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

METRIC_SCHEMA_VERSION = "nemochonk-overnight-metrics/v1"
EXPECTED_EXPERTS = 512
EXPECTED_TOP_K = 10
EXPECTED_LATENT_DIM = 768
EXPECTED_ROUTED_SCALE = 3.16


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    if rx.std() == 0.0 or ry.std() == 0.0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


@dataclass
class BucketStats:
    """FP64 / int64 accumulator for one `(phase, domain)` bucket across all MoE layers."""

    phase: str
    domain: str
    num_layers: int
    num_experts: int = EXPECTED_EXPERTS
    positions: int = 0
    hits: np.ndarray = field(init=False)
    weight_sum: np.ndarray = field(init=False)
    weight_sq_sum: np.ndarray = field(init=False)
    norm_sum: np.ndarray = field(init=False)
    norm_sq_sum: np.ndarray = field(init=False)
    gram_sum: np.ndarray = field(init=False)
    cooccur: np.ndarray = field(init=False)
    razor_sq_err_sum: np.ndarray = field(init=False)
    razor_obs_count: np.ndarray = field(init=False)
    razor_invalid_count: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        nl, ne = self.num_layers, self.num_experts
        self.hits = np.zeros((nl, ne), dtype=np.int64)
        self.weight_sum = np.zeros((nl, ne), dtype=np.float64)
        self.weight_sq_sum = np.zeros((nl, ne), dtype=np.float64)
        self.norm_sum = np.zeros((nl, ne), dtype=np.float64)
        self.norm_sq_sum = np.zeros((nl, ne), dtype=np.float64)
        self.gram_sum = np.zeros((nl, ne, ne), dtype=np.float64)
        self.cooccur = np.zeros((nl, ne, ne), dtype=np.int64)
        self.razor_sq_err_sum = np.zeros((nl, ne), dtype=np.float64)
        self.razor_obs_count = np.zeros((nl, ne), dtype=np.int64)
        self.razor_invalid_count = np.zeros((nl, ne), dtype=np.int64)

    def merge_inplace(self, other: "BucketStats") -> None:
        if (self.phase, self.domain) != (other.phase, other.domain):
            raise ValueError(f"Bucket mismatch: {(self.phase, self.domain)} vs {(other.phase, other.domain)}")
        if self.hits.shape != other.hits.shape:
            raise ValueError(f"Shape mismatch: {self.hits.shape} vs {other.hits.shape}")
        self.positions += int(other.positions)
        self.hits += other.hits
        self.weight_sum += other.weight_sum
        self.weight_sq_sum += other.weight_sq_sum
        self.norm_sum += other.norm_sum
        self.norm_sq_sum += other.norm_sq_sum
        self.gram_sum += other.gram_sum
        self.cooccur += other.cooccur
        self.razor_sq_err_sum += other.razor_sq_err_sum
        self.razor_obs_count += other.razor_obs_count
        self.razor_invalid_count += other.razor_invalid_count

    def clone(self) -> "BucketStats":
        b = BucketStats(self.phase, self.domain, self.num_layers, self.num_experts)
        b.merge_inplace(self)
        return b


@dataclass
class BatchContext:
    """Per-forward metadata allowing mixed-domain batches and valid-row masking."""

    phase: str
    row_domains: list[str]
    valid_mask: np.ndarray  # [N] bool
    capture_sets: bool = True


class MoEStatsCollector:
    """Attachable observer for `MistralLarge5NanoRunner` and `PrunableML5Runner`.

    Observational contract:
      - Original top-10 `topk_ids` and `topk_weights` come verbatim from `sigmoid_bias_routing`.
      - Runner-up expert `r` is chosen from the exact same selection keys after masking `topk_ids` to -inf.
      - Runner-up `r` is NEVER added to `routed_accum`, residual streams, KV cache, or logits.
      - Supports staged per-unit staging (`begin_unit` / `commit_unit` / `abort_unit`) so OOM retries
        or interruptions NEVER leave half-accumulated stats or double-count any unit.
    """

    def __init__(
        self,
        layer_ids: list[int],
        num_experts: int = EXPECTED_EXPERTS,
        top_k: int = EXPECTED_TOP_K,
        routed_scale: float = EXPECTED_ROUTED_SCALE,
        tile_tokens: int = 256,
        decode_flush_steps: int = 16,
        proxy_check_samples: int = 64,
    ) -> None:
        self.layer_ids = list(layer_ids)
        self.num_layers = len(layer_ids)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.routed_scale = float(routed_scale)
        self.tile_tokens = max(1, int(tile_tokens))
        self.decode_flush_steps = max(1, int(decode_flush_steps))
        self.proxy_check_samples = max(0, int(proxy_check_samples))

        # Committed FP64/int64 accumulators keyed by (phase, domain)
        self.buckets: dict[tuple[str, str], BucketStats] = {}
        # Staged accumulators for the currently active unit (committed atomically on commit_unit)
        self._staged: dict[tuple[str, str], BucketStats] | None = None
        self._staged_sets: dict[int, list[np.ndarray]] | None = None
        self._staged_row_domains: list[str] | None = None
        self._staged_step_layers: dict[int, list[np.ndarray]] | None = None
        self._unit_active: bool = False
        self._enabled: bool = True

        # Active forward context
        self._ctx: BatchContext | None = None

        # Deferred decode GPU buffers: list of pending mini-batches per moe_index
        self._decode_buf: dict[int, list[dict[str, Any]]] = {i: [] for i in range(self.num_layers)}
        self._decode_step_counter: int = 0

        # Proxy calibration (latent_proxy vs post-RMSNorm+up_proj) collected on small diagnostic sample
        self._proxy_done_layers: set[int] = set()
        self.proxy_calibration: dict[str, Any] = {}

    @property
    def enabled(self) -> bool:
        return self._enabled and self._ctx is not None

    def pause(self) -> None:
        self._enabled = False

    def resume(self) -> None:
        self._enabled = True

    def set_batch_context(
        self,
        phase: str,
        row_domains: list[str],
        valid_mask: np.ndarray | None = None,
        capture_sets: bool = True,
    ) -> None:
        if phase not in ("prefill", "decode"):
            raise ValueError(f"Invalid phase {phase!r}; expected 'prefill' or 'decode'")
        n = len(row_domains)
        if valid_mask is None:
            vm = np.ones(n, dtype=bool)
        else:
            vm = np.asarray(valid_mask, dtype=bool)
            if vm.shape != (n,):
                raise ValueError(f"valid_mask shape {vm.shape} != ({n},)")
        self._ctx = BatchContext(phase=phase, row_domains=list(row_domains), valid_mask=vm, capture_sets=capture_sets)

    def clear_batch_context(self) -> None:
        self._ctx = None

    def begin_unit(self) -> None:
        if self._unit_active:
            raise RuntimeError("A collector unit is already active; commit or abort before starting another")
        self._staged = {}
        self._staged_step_layers = {i: [] for i in range(self.num_layers)}
        self._staged_row_domains = []
        self._decode_buf = {i: [] for i in range(self.num_layers)}
        self._decode_step_counter = 0
        self._unit_active = True

    def abort_unit(self) -> None:
        self._staged = None
        self._staged_step_layers = None
        self._staged_row_domains = None
        self._decode_buf = {i: [] for i in range(self.num_layers)}
        self._decode_step_counter = 0
        self._unit_active = False
        self._ctx = None

    def flush_decode_buffers(self) -> None:
        """Flush any deferred decode mini-batches into the active staged/committed buckets."""
        import torch

        for moe_idx in range(self.num_layers):
            items = self._decode_buf[moe_idx]
            if not items:
                continue
            y_all = torch.cat([it["y_pos"] for it in items], dim=0)
            ids_all = torch.cat([it["topk_ids"] for it in items], dim=0)
            w_all = torch.cat([it["topk_weights"] for it in items], dim=0)
            s_sel_all = torch.cat([it["s_sel"] for it in items], dim=0)
            s_r_all = torch.cat([it["s_r"] for it in items], dim=0)
            f_r_all = torch.cat([it["f_r"] for it in items], dim=0)
            doms_all: list[str] = []
            for it in items:
                doms_all.extend(it["domains"])
            self._decode_buf[moe_idx] = []
            self._accumulate_layer_tensor(
                moe_index=moe_idx,
                phase="decode",
                domains=doms_all,
                y_pos=y_all,
                topk_ids=ids_all,
                topk_weights=w_all,
                s_sel=s_sel_all,
                s_r=s_r_all,
                f_r=f_r_all,
                record_positions=(moe_idx == 0),
            )
        self._decode_step_counter = 0

    def commit_unit(self) -> tuple[np.ndarray | None, list[str]]:
        """Commit staged unit stats into main FP64 accumulators and return `(sorted_top10_sets, row_domains)`."""
        if not self._unit_active or self._staged is None:
            raise RuntimeError("No active unit to commit")
        self.flush_decode_buffers()
        for key, b in self._staged.items():
            if key not in self.buckets:
                self.buckets[key] = b
            else:
                self.buckets[key].merge_inplace(b)

        sets_arr: np.ndarray | None = None
        domains_out = list(self._staged_row_domains or [])
        if self._staged_step_layers is not None and len(self._staged_step_layers[0]) > 0:
            per_layer = [np.concatenate(self._staged_step_layers[i], axis=0) for i in range(self.num_layers)]
            # Shape: [N_valid, num_layers, top_k] uint16 ascending
            sets_arr = np.stack(per_layer, axis=1).astype(np.uint16, copy=False)

        self._staged = None
        self._staged_step_layers = None
        self._staged_row_domains = None
        self._unit_active = False
        self._ctx = None
        return sets_arr, domains_out

    def _get_target_bucket(self, phase: str, domain: str) -> BucketStats:
        store = self._staged if self._unit_active and self._staged is not None else self.buckets
        key = (phase, domain)
        if key not in store:
            store[key] = BucketStats(phase, domain, self.num_layers, self.num_experts)
        return store[key]

    def observe_layer(
        self,
        moe_index: int,
        topk_ids: Any,         # torch.Tensor [N, K] int64/int32
        topk_weights: Any,     # torch.Tensor [N, K] float32 (already normalized & scaled by 3.16)
        s_sel: Any,            # torch.Tensor [N, K] float32 (raw sigmoid scores before bias/norm)
        s_r: Any,              # torch.Tensor [N] float32 (raw sigmoid score of runner-up r)
        y_pos: Any,            # torch.Tensor [N, K, 768] float32 (weighted outputs g_i * f_i)
        f_r: Any,              # torch.Tensor [N, 768] float32 (unweighted runner-up output f_r)
        routed_norm_weight: Any | None = None,
        up_proj_weight: Any | None = None,
        norm_eps: float = 1e-5,
    ) -> None:
        """Record all required metrics for one MoE layer call (zero perturbation to caller)."""
        if not self.enabled:
            return
        import torch

        ctx = self._ctx
        assert ctx is not None
        n_total = int(topk_ids.shape[0])
        if n_total != len(ctx.row_domains):
            raise ValueError(
                f"MoE layer batch size {n_total} != batch context rows {len(ctx.row_domains)} "
                f"(phase={ctx.phase})"
            )

        vm = ctx.valid_mask
        if not vm.any():
            return

        if vm.all():
            valid_domains = ctx.row_domains
            y_v, ids_v, w_v, s_sel_v, s_r_v, f_r_v = y_pos, topk_ids, topk_weights, s_sel, s_r, f_r
        else:
            idx_t = torch.from_numpy(np.flatnonzero(vm)).to(device=topk_ids.device, dtype=torch.long)
            valid_domains = [d for d, ok in zip(ctx.row_domains, vm) if ok]
            y_v = y_pos.index_select(0, idx_t)
            ids_v = topk_ids.index_select(0, idx_t)
            w_v = topk_weights.index_select(0, idx_t)
            s_sel_v = s_sel.index_select(0, idx_t)
            s_r_v = s_r.index_select(0, idx_t)
            f_r_v = f_r.index_select(0, idx_t)

        # Record sorted ascending uint16 top-10 ID sets for offline 9-subset analysis
        if ctx.capture_sets and self._unit_active and self._staged_step_layers is not None:
            sorted_ids = torch.sort(ids_v, dim=-1).values.to(torch.uint16).cpu().numpy()
            self._staged_step_layers[moe_index].append(sorted_ids)
            if moe_index == 0 and self._staged_row_domains is not None:
                self._staged_row_domains.extend(valid_domains)

        # Small diagnostic comparison of latent_proxy vs post-RMSNorm+up_proj error
        if (
            self.proxy_check_samples > 0
            and moe_index not in self._proxy_done_layers
            and routed_norm_weight is not None
            and up_proj_weight is not None
            and int(y_v.shape[0]) >= 4
        ):
            self._run_proxy_calibration(
                moe_index=moe_index,
                y_v=y_v[: self.proxy_check_samples],
                s_sel_v=s_sel_v[: self.proxy_check_samples],
                s_r_v=s_r_v[: self.proxy_check_samples],
                f_r_v=f_r_v[: self.proxy_check_samples],
                routed_norm_weight=routed_norm_weight,
                up_proj_weight=up_proj_weight,
                norm_eps=norm_eps,
            )
            self._proxy_done_layers.add(moe_index)

        # Defer tiny decode steps so we amortize GPU->CPU scatter transfers cleanly
        if ctx.phase == "decode" and int(y_v.shape[0]) <= 64 and self.decode_flush_steps > 1:
            self._decode_buf[moe_index].append({
                "y_pos": y_v.detach(),
                "topk_ids": ids_v.detach(),
                "topk_weights": w_v.detach(),
                "s_sel": s_sel_v.detach(),
                "s_r": s_r_v.detach(),
                "f_r": f_r_v.detach(),
                "domains": valid_domains,
            })
            if moe_index == self.num_layers - 1:
                self._decode_step_counter += 1
                if self._decode_step_counter >= self.decode_flush_steps:
                    self.flush_decode_buffers()
            return

        self._accumulate_layer_tensor(
            moe_index=moe_index,
            phase=ctx.phase,
            domains=valid_domains,
            y_pos=y_v,
            topk_ids=ids_v,
            topk_weights=w_v,
            s_sel=s_sel_v,
            s_r=s_r_v,
            f_r=f_r_v,
            record_positions=(moe_index == 0),
        )

    def _run_proxy_calibration(
        self,
        moe_index: int,
        y_v: Any,
        s_sel_v: Any,
        s_r_v: Any,
        f_r_v: Any,
        routed_norm_weight: Any,
        up_proj_weight: Any,
        norm_eps: float,
    ) -> None:
        import torch
        import torch.nn.functional as F

        with torch.inference_mode():
            m = y_v.sum(dim=1)  # [T, 768]
            z = s_sel_v.sum(dim=1)  # [T]
            den = z.unsqueeze(1) - s_sel_v + s_r_v.unsqueeze(1)  # [T, K]
            valid = (den > 1e-12) & torch.isfinite(den)
            num = z[:, None, None] * (m[:, None, :] - y_v) + (self.routed_scale * s_r_v)[:, None, None] * f_r_v[:, None, :]
            m_prime = num / den.clamp_min(1e-12).unsqueeze(-1)  # [T, K, 768]

            lat_sq = (m_prime - m[:, None, :]).pow(2).sum(dim=-1)  # [T, K]

            def _proj(h: torch.Tensor) -> torch.Tensor:
                hf = h.float()
                hn = hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + norm_eps) * routed_norm_weight.float()
                return F.linear(hn.to(up_proj_weight.dtype), up_proj_weight).float()

            base_proj = _proj(m)  # [T, 3072]
            t_len, k_len, d_lat = m_prime.shape
            alt_proj = _proj(m_prime.reshape(t_len * k_len, d_lat)).view(t_len, k_len, -1)
            proj_sq = (alt_proj - base_proj[:, None, :]).pow(2).sum(dim=-1)

            mask = valid & torch.isfinite(lat_sq) & torch.isfinite(proj_sq)
            x = lat_sq[mask].cpu().numpy().astype(np.float64)
            y = proj_sq[mask].cpu().numpy().astype(np.float64)
            if len(x) >= 4 and x.std() > 0 and y.std() > 0:
                pearson = float(np.corrcoef(x, y)[0, 1])
                spearman = _spearman_corr(x, y)
                ratio = float(np.mean(np.sqrt(y) / np.maximum(np.sqrt(x), 1e-12)))
            else:
                pearson, spearman, ratio = float("nan"), float("nan"), float("nan")
            self.proxy_calibration[str(self.layer_ids[moe_index])] = {
                "samples": int(len(x)),
                "pearson_r_sq_err": round(pearson, 4),
                "spearman_r_sq_err": round(spearman, 4),
                "mean_post_over_latent_l2_ratio": round(ratio, 4),
                "note": "Compares 768-dim latent_proxy error against post-RMSNorm + routed_expert_up_proj 3072-dim error.",
            }

    def _accumulate_layer_tensor(
        self,
        moe_index: int,
        phase: str,
        domains: list[str],
        y_pos: Any,
        topk_ids: Any,
        topk_weights: Any,
        s_sel: Any,
        s_r: Any,
        f_r: Any,
        record_positions: bool,
    ) -> None:
        import torch

        device = y_pos.device
        ne = self.num_experts

        # Group indices by domain (fast path when entire batch has 1 domain, exact split on mixed batches)
        unique_doms = list(dict.fromkeys(domains))
        if len(unique_doms) == 1:
            dom_slices = [(unique_doms[0], None)]
        else:
            dom_arr = np.array(domains, dtype=object)
            dom_slices = [
                (d, torch.from_numpy(np.flatnonzero(dom_arr == d)).to(device=device, dtype=torch.long))
                for d in unique_doms
            ]

        for dom, idx_t in dom_slices:
            if idx_t is None:
                yd, idsd, wd, sd, srd, frd = y_pos, topk_ids, topk_weights, s_sel, s_r, f_r
            else:
                yd = y_pos.index_select(0, idx_t)
                idsd = topk_ids.index_select(0, idx_t)
                wd = topk_weights.index_select(0, idx_t)
                sd = s_sel.index_select(0, idx_t)
                srd = s_r.index_select(0, idx_t)
                frd = f_r.index_select(0, idx_t)

            n_dom = int(yd.shape[0])
            b = self._get_target_bucket(phase, dom)
            if record_positions:
                b.positions += n_dom

            # Per-unit accumulation buffers on device (tiny: ~2 MB total!)
            hits_d = torch.zeros(ne, dtype=torch.int64, device=device)
            w_sum_d = torch.zeros(ne, dtype=torch.float64, device=device)
            w_sq_d = torch.zeros(ne, dtype=torch.float64, device=device)
            n_sum_d = torch.zeros(ne, dtype=torch.float64, device=device)
            n_sq_d = torch.zeros(ne, dtype=torch.float64, device=device)
            gram_d = torch.zeros(ne * ne, dtype=torch.float32, device=device)
            cooc_d = torch.zeros(ne * ne, dtype=torch.int64, device=device)
            rz_err_d = torch.zeros(ne, dtype=torch.float64, device=device)
            rz_obs_d = torch.zeros(ne, dtype=torch.int64, device=device)
            rz_inv_d = torch.zeros(ne, dtype=torch.int64, device=device)

            tile = self.tile_tokens
            for s in range(0, n_dom, tile):
                e = min(s + tile, n_dom)
                yt = yd[s:e].float()       # [T, K, 768]
                idst = idsd[s:e].long()    # [T, K]
                wt = wd[s:e].float()       # [T, K]
                st = sd[s:e].float()       # [T, K]
                srt = srd[s:e].float()     # [T]
                frt = frd[s:e].float()     # [T, 768]

                flat_ids = idst.reshape(-1)
                flat_w = wt.reshape(-1).double()

                # 1. Frequency & normalized router weight sums
                hits_d.scatter_add_(0, flat_ids, torch.ones_like(flat_ids, dtype=torch.int64))
                w_sum_d.scatter_add_(0, flat_ids, flat_w)
                w_sq_d.scatter_add_(0, flat_ids, flat_w * flat_w)

                # 2. Weighted contribution norms (REAP-style)
                sq_norms = (yt * yt).sum(dim=-1)  # [T, K] fp32
                norms = torch.sqrt(sq_norms.clamp_min(0.0))
                n_sum_d.scatter_add_(0, flat_ids, norms.reshape(-1).double())
                n_sq_d.scatter_add_(0, flat_ids, sq_norms.reshape(-1).double())

                # 3. Signed pairwise Gram + co-occurrence via tiled batched matmul [T, K, K]
                g_tile = torch.bmm(yt, yt.transpose(1, 2))  # [T, K, K] fp32
                # Enforce exact tile symmetry before scatter
                g_tile = 0.5 * (g_tile + g_tile.transpose(1, 2))
                pair_idx = (idst.unsqueeze(2) * ne + idst.unsqueeze(1)).reshape(-1)
                gram_d.scatter_add_(0, pair_idx, g_tile.reshape(-1))
                cooc_d.scatter_add_(0, pair_idx, torch.ones_like(pair_idx, dtype=torch.int64))

                # 4. RAZOR single-removal + runner-up promotion (exact 10-way in 768-dim latent_proxy)
                m = yt.sum(dim=1)  # [T, 768]
                z = st.sum(dim=1)  # [T]
                den = z.unsqueeze(1) - st + srt.unsqueeze(1)  # [T, K]
                # m'_i = (Z * m - 3.16 * s_i * f_i + 3.16 * s_r * f_r) / (Z - s_i + s_r)
                # Note y_i = (3.16 * s_i / Z) * f_i => 3.16 * s_i * f_i == Z * y_i identically!
                num = z[:, None, None] * (m[:, None, :] - yt) + (self.routed_scale * srt)[:, None, None] * frt[:, None, :]
                valid_den = (den > 1e-12) & torch.isfinite(den)
                m_prime = num / den.clamp_min(1e-12).unsqueeze(-1)
                diff = m_prime - m[:, None, :]
                sq_err = (diff * diff).sum(dim=-1)  # [T, K]
                valid_obs = valid_den & torch.isfinite(sq_err)
                safe_err = torch.where(valid_obs, sq_err, torch.zeros_like(sq_err))

                rz_err_d.scatter_add_(0, flat_ids, safe_err.reshape(-1).double())
                rz_obs_d.scatter_add_(0, flat_ids, valid_obs.reshape(-1).to(torch.int64))
                rz_inv_d.scatter_add_(0, flat_ids, (~valid_obs).reshape(-1).to(torch.int64))

            # Accumulate into CPU FP64 / int64 bucket
            b.hits[moe_index] += hits_d.cpu().numpy()
            b.weight_sum[moe_index] += w_sum_d.cpu().numpy()
            b.weight_sq_sum[moe_index] += w_sq_d.cpu().numpy()
            b.norm_sum[moe_index] += n_sum_d.cpu().numpy()
            b.norm_sq_sum[moe_index] += n_sq_d.cpu().numpy()
            g_mat = gram_d.view(ne, ne).cpu().numpy().astype(np.float64)
            # Keep exact floating symmetry across FP64 accumulation
            b.gram_sum[moe_index] += 0.5 * (g_mat + g_mat.T)
            c_mat = cooc_d.view(ne, ne).cpu().numpy()
            b.cooccur[moe_index] += c_mat
            b.razor_sq_err_sum[moe_index] += rz_err_d.cpu().numpy()
            b.razor_obs_count[moe_index] += rz_obs_d.cpu().numpy()
            b.razor_invalid_count[moe_index] += rz_inv_d.cpu().numpy()


def select_runner_up_ids(selection_keys: Any, topk_ids: Any) -> Any:
    """Select the single runner-up expert ID r from `selection_keys` excluding `topk_ids`.

    Preserves exact tie-breaking of `sigmoid_bias_routing` (never replaces top-10 with top-11[:10]).
    """
    masked_keys = selection_keys.clone()
    masked_keys.scatter_(-1, topk_ids.long(), float("-inf"))
    return masked_keys.argmax(dim=-1)
