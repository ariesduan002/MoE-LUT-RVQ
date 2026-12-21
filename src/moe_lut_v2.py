"""
MoE-LUT v2: Context-Aware Low-Rank Router Residual + Deterministic STE Discrete LUT.

Designed to close the accuracy gap to full Router-Only Tuning (0.62-0.66 EM)
while preserving MoE-LUT's core system superpowers:
1. 100% frozen base model weights (0-bit SHA-256 mutation).
2. Non-invasive PyTorch forward hooks (compatible with HF 4.x & 5.x MoE routers).
3. Compact per-skill `.bin` artifact (~35-70 KB with int8 factor quantization,
   ~120x smaller than LoRA-r8 and ~60x smaller than Router-Only).
4. Fused O(1) Batch=64 heterogeneous multi-tenant execution via batched `einsum`
   over `(B, S, D) x (B, D, r) x (B, r, E)` + vectorized `uint8` LUT lookup.
"""

from __future__ import annotations

import math
import os
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.moe_lut import ExpertLUTLayer, MoERouterTarget, MoELUTWrapper

LUT_V2_MAGIC = b"MLT2"
LUT_V2_HEADER_FMT = "<4sHHHH"  # magic, num_layers, d_model, num_experts, rank
LUT_V2_HEADER_SIZE = struct.calcsize(LUT_V2_HEADER_FMT)


class ContextAwareLUTLayer(nn.Module):
    """Per-layer MoE-LUT v2 module:
    - Low-rank context-aware router residual: delta_z(x) = scale * (x @ A) @ B + b
    - Optional deterministic STE discrete LUT remapping (`use_discrete_lut`)
    - Per-expert lightweight residual gate `alpha` (initialized to 1.0)

    Initialized strictly to identity (`B=0, b=0, alpha=1, LUT=identity`) so step 0
    produces 0.000000 degradation relative to the frozen base model.
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        rank: int = 2,
        lora_alpha: float = 4.0,
        use_lut: bool = True,
        init_diag_bias: float = 2.5,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_experts = int(num_experts)
        self.rank = int(rank)
        self.scaling = float(lora_alpha) / float(max(rank, 1))
        self.use_lut = bool(use_lut)

        # Low-rank router residual parameters (A: kaiming, B: zero, b: zero -> exact identity at step 0)
        self.router_A = nn.Parameter(torch.empty(self.d_model, self.rank, dtype=torch.float32))
        self.router_B = nn.Parameter(torch.zeros(self.rank, self.num_experts, dtype=torch.float32))
        self.router_bias = nn.Parameter(torch.zeros(self.num_experts, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.router_A, a=math.sqrt(5))

        # Lightweight per-expert routing weight scale (initialized to 1.0)
        self.expert_scale = nn.Parameter(torch.ones(self.num_experts, dtype=torch.float32))

        # Deterministic STE discrete LUT layer
        self.lut = ExpertLUTLayer(num_experts=self.num_experts, init_diag_bias=init_diag_bias)

        # Runtime telemetry
        self.register_buffer(
            "expert_dispatch_counts",
            torch.zeros(self.num_experts, dtype=torch.long),
            persistent=False,
        )
        self.last_load_balance_loss: Optional[torch.Tensor] = None

    def reset_stats(self) -> None:
        self.expert_dispatch_counts.zero_()
        self.last_load_balance_loss = None
        self.lut.reset_stats()

    def _accumulate_counts(self, real_indices: torch.Tensor) -> None:
        with torch.no_grad():
            flat = real_indices.reshape(-1).long()
            counts = torch.bincount(flat, minlength=self.num_experts)
            self.expert_dispatch_counts.add_(counts.to(self.expert_dispatch_counts.device))

    def compute_router_delta(
        self,
        hidden_states: torch.Tensor,
        *,
        mt_A: Optional[torch.Tensor] = None,
        mt_B: Optional[torch.Tensor] = None,
        mt_bias: Optional[torch.Tensor] = None,
        batch_skill_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute input-conditioned low-rank router logit residual `delta_z`.

        Supports both single-tenant `(..., D)` and fused Batch=64 heterogeneous
        multi-tenant execution via batched `einsum`.
        """
        orig_dtype = hidden_states.dtype
        x = hidden_states.float()

        # Fused Heterogeneous Multi-Tenant Path
        if mt_A is not None and mt_B is not None and mt_bias is not None and batch_skill_ids is not None:
            dev = x.device
            s_ids = batch_skill_ids.to(device=dev, dtype=torch.long)
            # Gather per-sample low-rank factors: A_b (B, D, r), B_b (B, r, E), b_b (B, E)
            A_b = mt_A.to(device=dev, dtype=torch.float32)[s_ids]
            B_b = mt_B.to(device=dev, dtype=torch.float32)[s_ids]
            b_b = mt_bias.to(device=dev, dtype=torch.float32)[s_ids]

            if x.ndim == 3:
                # x: (B, S, D)
                h = torch.einsum("bsd,bdr->bsr", x, A_b)
                delta = torch.einsum("bsr,bre->bse", h, B_b) * self.scaling + b_b.unsqueeze(1)
                return delta.to(dtype=orig_dtype)
            elif x.ndim == 2:
                total_tokens = x.shape[0]
                bsz = s_ids.shape[0]
                if total_tokens == bsz:
                    h = torch.einsum("bd,bdr->br", x, A_b)
                    delta = torch.einsum("br,bre->be", h, B_b) * self.scaling + b_b
                    return delta.to(dtype=orig_dtype)
                elif total_tokens % bsz == 0:
                    seq_len = total_tokens // bsz
                    x_3d = x.view(bsz, seq_len, self.d_model)
                    h = torch.einsum("bsd,bdr->bsr", x_3d, A_b)
                    delta = torch.einsum("bsr,bre->bse", h, B_b) * self.scaling + b_b.unsqueeze(1)
                    return delta.view(total_tokens, self.num_experts).to(dtype=orig_dtype)
            raise ValueError(f"Cannot align hidden_states shape {tuple(x.shape)} with batch_skill_ids {tuple(s_ids.shape)}")

        # Single-Tenant Path
        A = self.router_A.to(device=x.device)
        B = self.router_B.to(device=x.device)
        b = self.router_bias.to(device=x.device)
        delta = torch.matmul(torch.matmul(x, A), B) * self.scaling + b
        return delta.to(dtype=orig_dtype)

    def forward_logits(
        self,
        hidden_states: torch.Tensor,
        base_router_logits: torch.Tensor,
        top_k: int,
        *,
        norm_topk_prob: bool = False,
        tau: float = 0.5,
        discrete_only: bool = False,
        mt_context: Optional[Dict[str, torch.Tensor]] = None,
        batch_skill_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute adapted `(new_router_logits, new_topk_weights, new_topk_indices)`."""
        mt_A = mt_context["A"] if mt_context is not None else None
        mt_B = mt_context["B"] if mt_context is not None else None
        mt_bias = mt_context["bias"] if mt_context is not None else None
        mt_scale = mt_context["scale"] if mt_context is not None else None
        mt_luts = mt_context["luts"] if mt_context is not None else None

        delta_z = self.compute_router_delta(
            hidden_states,
            mt_A=mt_A,
            mt_B=mt_B,
            mt_bias=mt_bias,
            batch_skill_ids=batch_skill_ids,
        )
        adapted_logits = base_router_logits + delta_z.to(dtype=base_router_logits.dtype)

        # Standard MoE softmax + top-k selection (differentiable w.r.t. adapted_logits!)
        routing_probs = F.softmax(adapted_logits.float(), dim=-1)
        k = min(top_k, adapted_logits.shape[-1])
        topk_weights, topk_indices = torch.topk(routing_probs, k=k, dim=-1)

        # Optional deterministic STE discrete LUT remapping (no destructive Gumbel noise!)
        if self.use_lut:
            real_ids, ste_weights = self.lut(
                topk_indices,
                topk_weights,
                tau=tau,
                hard=True,
                use_gumbel_noise=False,
                discrete_only=discrete_only,
                multi_tenant_luts=mt_luts,
                batch_skill_ids=batch_skill_ids,
            )
            topk_indices = real_ids
            topk_weights = ste_weights

        # Apply lightweight per-expert residual weight scale
        if mt_scale is not None and batch_skill_ids is not None:
            s_ids = batch_skill_ids.to(device=topk_indices.device, dtype=torch.long)
            scales_b = mt_scale.to(device=topk_indices.device, dtype=torch.float32)[s_ids]  # (B, E)
            if topk_indices.ndim == 3:
                g = scales_b[torch.arange(s_ids.shape[0], device=s_ids.device)[:, None, None], topk_indices.long()]
            else:
                seq_len = topk_indices.shape[0] // s_ids.shape[0]
                tok_s = s_ids.repeat_interleave(seq_len)
                g = mt_scale.to(device=topk_indices.device, dtype=torch.float32)[tok_s[:, None], topk_indices.long()]
            topk_weights = topk_weights * g
        else:
            escale = self.expert_scale.to(device=topk_indices.device)
            topk_weights = topk_weights * escale[topk_indices.long()]

        # Renormalize top-k weights ONLY when the base MoE architecture uses norm_topk_prob=True
        if norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        topk_weights = topk_weights.to(dtype=base_router_logits.dtype)

        # Differentiable load-balancing penalty on adapted routing probabilities
        if self.training:
            p_mean = routing_probs.reshape(-1, self.num_experts).mean(dim=0)
            self.last_load_balance_loss = float(self.num_experts) * torch.sum(p_mean * p_mean) - 1.0

        self._accumulate_counts(topk_indices)
        return adapted_logits, topk_weights, topk_indices


class MoELUTv2Wrapper(nn.Module):
    """Non-invasive wrapper attaching `ContextAwareLUTLayer` to every discovered MoE router."""

    def __init__(
        self,
        model: nn.Module,
        *,
        rank: int = 2,
        lora_alpha: float = 4.0,
        use_lut: bool = True,
        init_diag_bias: float = 2.5,
        tau_start: float = 0.5,
        tau_end: float = 0.1,
        tau_schedule: str = "cosine",
        load_balance_coef: float = 0.01,
        top_k: Optional[int] = None,
        freeze_base_model: bool = True,
        auto_attach: bool = True,
    ) -> None:
        super().__init__()
        self.model = model
        self.rank = int(rank)
        self.lora_alpha = float(lora_alpha)
        self.use_lut = bool(use_lut)
        self.tau_start = float(tau_start)
        self.tau_end = float(tau_end)
        self.tau_schedule = str(tau_schedule)
        self.current_tau = float(tau_start)
        self.load_balance_coef = float(load_balance_coef)
        self.discrete_only = False

        self._mt_buffers: Optional[Dict[str, torch.Tensor]] = None
        self._batch_skill_ids: Optional[torch.Tensor] = None

        if freeze_base_model:
            for p in self.model.parameters():
                p.requires_grad_(False)

        self.router_targets: List[MoERouterTarget] = MoELUTWrapper._discover_routers(
            model, top_k_override=top_k
        )
        if not self.router_targets:
            raise RuntimeError("No MoE router/gate modules discovered in model for MoELUTv2Wrapper.")

        self.num_layers = len(self.router_targets)
        self.num_experts = self.router_targets[0].num_experts
        self.d_model = self._infer_d_model(model, self.router_targets[0].module)
        self.norm_topk_prob = self._infer_norm_topk_prob(model, self.router_targets[0].module)

        self.v2_layers = nn.ModuleList(
            [
                ContextAwareLUTLayer(
                    d_model=self.d_model,
                    num_experts=self.num_experts,
                    rank=self.rank,
                    lora_alpha=self.lora_alpha,
                    use_lut=self.use_lut,
                    init_diag_bias=init_diag_bias,
                )
                for _ in range(self.num_layers)
            ]
        )

        first_param = next(self.router_targets[0].module.parameters(), None)
        if first_param is not None:
            self.v2_layers.to(device=first_param.device)

        self._hook_handles: List[torch.utils.hooks.RemovableHandle] = []
        if auto_attach:
            self.attach()

    @staticmethod
    def _infer_norm_topk_prob(model: nn.Module, gate_mod: nn.Module) -> bool:
        for obj in (gate_mod, getattr(model, "config", None), model):
            if obj is None:
                continue
            val = getattr(obj, "norm_topk_prob", None)
            if isinstance(val, bool):
                return val
        # MockMoERouter normalizes top-k weights to sum to 1.0
        if getattr(gate_mod, "returns_topk_tuple", False):
            return True
        return False

    @staticmethod
    def _infer_d_model(model: nn.Module, gate_mod: nn.Module) -> int:
        for obj in (gate_mod, getattr(model, "config", None)):
            if obj is None:
                continue
            for attr in ("in_features", "hidden_size", "d_model"):
                val = getattr(obj, attr, None)
                if isinstance(val, int) and val > 0:
                    return val
        if hasattr(gate_mod, "weight") and gate_mod.weight is not None and gate_mod.weight.ndim == 2:
            return int(gate_mod.weight.shape[1])
        for sub in gate_mod.modules():
            if isinstance(sub, nn.Linear):
                return int(sub.in_features)
        raise RuntimeError("Could not infer hidden_size (d_model) for MoELUTv2Wrapper.")

    def _make_hook(self, target: MoERouterTarget):
        layer_idx = target.layer_idx
        top_k = target.top_k

        def hook_fn(_module: nn.Module, inputs: Tuple[Any, ...], output: Any) -> Any:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return output
            hidden_states: torch.Tensor = inputs[0]
            v2_layer: ContextAwareLUTLayer = self.v2_layers[layer_idx]

            mt_ctx = None
            if self._mt_buffers is not None and self._batch_skill_ids is not None:
                mt_ctx = {
                    "A": self._mt_buffers["A"][:, layer_idx],
                    "B": self._mt_buffers["B"][:, layer_idx],
                    "bias": self._mt_buffers["bias"][:, layer_idx],
                    "scale": self._mt_buffers["scale"][:, layer_idx],
                    "luts": self._mt_buffers["luts"][:, layer_idx],
                }

            # Case 1: Tuple output (e.g. HF 5.x (router_logits, topk_weights, topk_indices) or Mock (topk_w, topk_i))
            if isinstance(output, tuple):
                out_list = list(output)
                idx_pos = None
                w_pos = None
                logits_pos = None

                for i, item in enumerate(out_list):
                    if isinstance(item, torch.Tensor) and item.dtype in (torch.int32, torch.int64, torch.long, torch.int16):
                        idx_pos = i
                        break
                if idx_pos is not None:
                    ref_shape = out_list[idx_pos].shape
                    for i, item in enumerate(out_list):
                        if i == idx_pos or not isinstance(item, torch.Tensor) or not item.is_floating_point():
                            continue
                        if item.shape == ref_shape and w_pos is None:
                            w_pos = i
                        elif item.shape[-1] == self.num_experts and logits_pos is None:
                            logits_pos = i

                if logits_pos is not None:
                    base_logits = out_list[logits_pos]
                elif idx_pos is not None and w_pos is not None:
                    # Reconstruct sparse base logits from (topk_weights, topk_indices) for 2-tuple routers
                    topk_w = out_list[w_pos]
                    topk_i = out_list[idx_pos]
                    base_logits = torch.full(
                        topk_w.shape[:-1] + (self.num_experts,),
                        fill_value=-10.0,
                        device=topk_w.device,
                        dtype=topk_w.dtype,
                    )
                    base_logits.scatter_(dim=-1, index=topk_i.long(), src=topk_w.clamp_min(1e-6).log())
                else:
                    return output

                new_logits, new_w, new_i = v2_layer.forward_logits(
                    hidden_states,
                    base_logits,
                    top_k=top_k,
                    norm_topk_prob=self.norm_topk_prob,
                    tau=self.current_tau,
                    discrete_only=self.discrete_only,
                    mt_context=mt_ctx,
                    batch_skill_ids=self._batch_skill_ids,
                )
                if logits_pos is not None:
                    out_list[logits_pos] = new_logits
                if w_pos is not None:
                    out_list[w_pos] = new_w.to(dtype=out_list[w_pos].dtype)
                if idx_pos is not None:
                    out_list[idx_pos] = new_i.to(dtype=out_list[idx_pos].dtype)
                return tuple(out_list)

            # Case 2: Raw router_logits Tensor (HF 4.x nn.Linear gate)
            if isinstance(output, torch.Tensor) and output.shape[-1] == self.num_experts:
                new_logits, new_w, new_i = v2_layer.forward_logits(
                    hidden_states,
                    output,
                    top_k=top_k,
                    norm_topk_prob=self.norm_topk_prob,
                    tau=self.current_tau,
                    discrete_only=self.discrete_only,
                    mt_context=mt_ctx,
                    batch_skill_ids=self._batch_skill_ids,
                )
                # Return adapted logits (if LUT is active, scatter top-k into sparse logits)
                if self.use_lut:
                    fill_val = torch.finfo(output.dtype).min / 4.0
                    sparse = torch.full_like(output, fill_value=fill_val)
                    sparse = sparse.scatter(dim=-1, index=new_i.long(), src=new_w.clamp_min(1e-6).log().to(output.dtype))
                    return sparse
                return new_logits

            return output

        return hook_fn

    def attach(self) -> None:
        if self._hook_handles:
            return
        for target in self.router_targets:
            self._hook_handles.append(target.module.register_forward_hook(self._make_hook(target)))

    def detach(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    def update_tau(self, progress: float) -> float:
        p = min(max(float(progress), 0.0), 1.0)
        if self.tau_schedule == "cosine":
            tau = self.tau_end + 0.5 * (self.tau_start - self.tau_end) * (1.0 + math.cos(math.pi * p))
        elif self.tau_schedule == "linear":
            tau = self.tau_start + (self.tau_end - self.tau_start) * p
        else:
            tau = self.tau_start
        self.current_tau = float(tau)
        return self.current_tau

    def get_aux_loss(self) -> torch.Tensor:
        device = self.v2_layers[0].router_A.device
        total_lb = torch.tensor(0.0, device=device)
        count = 0
        for layer in self.v2_layers:
            if layer.last_load_balance_loss is not None:
                total_lb = total_lb + layer.last_load_balance_loss.to(device)
                count += 1
        if count > 0:
            total_lb = total_lb / count
        return self.load_balance_coef * total_lb

    def reset_expert_stats(self) -> None:
        for layer in self.v2_layers:
            layer.reset_stats()

    def get_expert_load_imbalance(self) -> Dict[str, Any]:
        per_layer: List[float] = []
        for layer in self.v2_layers:
            counts = layer.expert_dispatch_counts.float()
            avg = counts.mean().item()
            per_layer.append(float(counts.max().item() / avg) if avg > 0 else 1.0)
        return {
            "mean_max_over_avg": sum(per_layer) / max(len(per_layer), 1),
            "max_layer_imbalance": max(per_layer) if per_layer else 1.0,
            "per_layer_imbalance": per_layer,
        }

    def get_lut_flip_stats(self) -> Dict[str, Any]:
        lut = torch.stack([layer.lut.to_uint8_table() for layer in self.v2_layers], dim=0).long()
        identity = torch.arange(self.num_experts, dtype=torch.long).unsqueeze(0).expand_as(lut)
        flipped = lut != identity
        num_flipped = int(flipped.sum().item())
        total = int(lut.numel())
        return {
            "num_flipped": num_flipped,
            "total_entries": total,
            "flip_rate": round(num_flipped / max(total, 1), 4),
            "per_layer_flip_rate": [round(float(r.float().mean().item()), 4) for r in flipped],
        }

    def set_multi_tenant_context(
        self,
        num_skills: int,
        batch_skill_ids: torch.Tensor,
        device: torch.device,
    ) -> None:
        """Allocate and attach fused Batch=64 heterogeneous multi-tenant v2 skill buffers."""
        self._mt_buffers = {
            "A": torch.randn(num_skills, self.num_layers, self.d_model, self.rank, device=device, dtype=torch.float16) * 0.02,
            "B": torch.randn(num_skills, self.num_layers, self.rank, self.num_experts, device=device, dtype=torch.float16) * 0.02,
            "bias": torch.zeros(num_skills, self.num_layers, self.num_experts, device=device, dtype=torch.float16),
            "scale": torch.ones(num_skills, self.num_layers, self.num_experts, device=device, dtype=torch.float16),
            "luts": torch.randint(0, self.num_experts, (num_skills, self.num_layers, self.num_experts), device=device, dtype=torch.uint8),
        }
        self._batch_skill_ids = batch_skill_ids.to(device=device, dtype=torch.long)

    def clear_multi_tenant_context(self) -> None:
        self._mt_buffers = None
        self._batch_skill_ids = None

    @staticmethod
    def _quantize_int8(tensor: torch.Tensor) -> Tuple[torch.Tensor, float]:
        t = tensor.detach().cpu().float()
        max_abs = float(t.abs().max().item())
        scale = max_abs / 127.0 if max_abs > 0.0 else 1.0
        q = torch.clamp(torch.round(t / scale), -127, 127).to(torch.int8)
        return q, scale

    def get_compact_payload_tensors(self) -> List[torch.Tensor]:
        """Return compact quantized payload tensors (for accurate Hot-Swap H2D benchmarking)."""
        qA_list, qB_list, b_list, s_list, lut_list = [], [], [], [], []
        for layer in self.v2_layers:
            qA, _ = self._quantize_int8(layer.router_A)
            qB, _ = self._quantize_int8(layer.router_B)
            qA_list.append(qA)
            qB_list.append(qB)
            b_list.append(layer.router_bias.detach().cpu().to(torch.float16))
            s_list.append(layer.expert_scale.detach().cpu().to(torch.float16))
            lut_list.append(layer.lut.to_uint8_table())
        return [
            torch.stack(qA_list, dim=0),
            torch.stack(qB_list, dim=0),
            torch.stack(b_list, dim=0),
            torch.stack(s_list, dim=0),
            torch.stack(lut_list, dim=0),
        ]

    def export_v2_bin(self, filepath: Union[str, os.PathLike]) -> int:
        """Export MoE-LUT v2 to a compact int8 + fp16 + uint8 `.bin` file."""
        path = str(filepath)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        header = struct.pack(
            LUT_V2_HEADER_FMT,
            LUT_V2_MAGIC,
            self.num_layers,
            self.d_model,
            self.num_experts,
            self.rank,
        )
        chunks = [header]
        for layer in self.v2_layers:
            qA, sA = self._quantize_int8(layer.router_A)
            qB, sB = self._quantize_int8(layer.router_B)
            chunks.append(struct.pack("<ff", sA, sB))
            chunks.append(qA.contiguous().numpy().tobytes())
            chunks.append(qB.contiguous().numpy().tobytes())
            chunks.append(layer.router_bias.detach().cpu().to(torch.float16).contiguous().numpy().tobytes())
            chunks.append(layer.expert_scale.detach().cpu().to(torch.float16).contiguous().numpy().tobytes())
            chunks.append(layer.lut.to_uint8_table().contiguous().numpy().tobytes())

        payload = b"".join(chunks)
        with open(path, "wb") as f:
            f.write(payload)
        return len(payload)

    @torch.no_grad()
    def load_v2_bin(self, filepath: Union[str, os.PathLike], discrete_only: bool = True) -> None:
        """Load a `.bin` MoE-LUT v2 file and dequantize factors back into layers."""
        with open(filepath, "rb") as f:
            raw = f.read()
        if len(raw) < LUT_V2_HEADER_SIZE:
            raise ValueError(f"Corrupt MoE-LUT v2 file: {filepath}")
        magic, n_layers, d_model, n_experts, rank = struct.unpack(
            LUT_V2_HEADER_FMT, raw[:LUT_V2_HEADER_SIZE]
        )
        if magic != LUT_V2_MAGIC:
            raise ValueError(f"Invalid MoE-LUT v2 magic: {magic!r}")
        if (n_layers, d_model, n_experts, rank) != (self.num_layers, self.d_model, self.num_experts, self.rank):
            raise ValueError(
                f"MoE-LUT v2 shape mismatch: file={(n_layers, d_model, n_experts, rank)}, "
                f"model={(self.num_layers, self.d_model, self.num_experts, self.rank)}"
            )

        offset = LUT_V2_HEADER_SIZE
        nA = d_model * rank
        nB = rank * n_experts
        n_fp16 = n_experts * 2

        for layer in self.v2_layers:
            sA, sB = struct.unpack("<ff", raw[offset : offset + 8])
            offset += 8
            qA = torch.frombuffer(bytearray(raw[offset : offset + nA]), dtype=torch.int8).clone().view(d_model, rank)
            offset += nA
            qB = torch.frombuffer(bytearray(raw[offset : offset + nB]), dtype=torch.int8).clone().view(rank, n_experts)
            offset += nB
            bias = torch.frombuffer(bytearray(raw[offset : offset + n_fp16]), dtype=torch.float16).clone()
            offset += n_fp16
            escale = torch.frombuffer(bytearray(raw[offset : offset + n_fp16]), dtype=torch.float16).clone()
            offset += n_fp16
            lut_u8 = torch.frombuffer(bytearray(raw[offset : offset + n_experts]), dtype=torch.uint8).clone()
            offset += n_experts

            dev = layer.router_A.device
            layer.router_A.copy_(qA.to(device=dev, dtype=torch.float32) * sA)
            layer.router_B.copy_(qB.to(device=dev, dtype=torch.float32) * sB)
            layer.router_bias.copy_(bias.to(device=dev, dtype=torch.float32))
            layer.expert_scale.copy_(escale.to(device=dev, dtype=torch.float32))
            layer.lut.load_uint8_table(lut_u8)

        self.discrete_only = discrete_only

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.v2_layers.parameters() if p.requires_grad]

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.model(*args, **kwargs)
