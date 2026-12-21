"""
Core implementation of MoE-LUT (Mixture-of-Experts Lookup-Table Tuning).

Key properties:
- 100% of base MoE model weights remain frozen (0-bit SHA-256 mutation).
- Non-invasive PyTorch forward hooks intercept router outputs right after
  `topk_indices` selection and before `Token Dispatch`.
- Differentiable training via Gumbel-Softmax + Straight-Through Estimator (STE)
  with an auxiliary load-balancing penalty to prevent expert collapse.
- Ultra-compact deployment: exports per-skill discrete LUT as a pure `uint8`
  `.bin` file (~1-2 KB) with O(1) lookup and heterogeneous multi-tenant batching.
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

LUT_MAGIC = b"MLUT"
LUT_HEADER_FMT = "<4sHH"
LUT_HEADER_SIZE = struct.calcsize(LUT_HEADER_FMT)


def compute_model_weight_hash(
    model: nn.Module,
    exclude_prefixes: Sequence[str] = ("lut_layers", "v2_layers", "moe_lut"),
) -> str:
    """Compute a deterministic SHA-256 digest of all base model weight tensors.

    Used to guarantee 0-bit mutation of frozen base MoE parameters.
    """
    hasher = hashlib.sha256()
    for name, param in sorted(model.named_parameters(), key=lambda x: x[0]):
        if any(name.startswith(p) or f".{p}." in name for p in exclude_prefixes):
            continue
        hasher.update(name.encode("utf-8"))
        tensor_cpu = param.detach().cpu().contiguous()
        # Normalize storage bytes safely across dtypes (including bf16/fp16/uint8)
        raw_bytes = tensor_cpu.view(torch.uint8).numpy().tobytes()
        hasher.update(raw_bytes)
    return hasher.hexdigest()


@dataclass
class MoERouterTarget:
    """Descriptor for an auto-discovered MoE router/gate module."""

    layer_idx: int
    module_name: str
    module: nn.Module
    num_experts: int
    top_k: int
    hook_mode: str  # "tuple_router" | "linear_gate"


class ExpertLUTLayer(nn.Module):
    """Per-layer learnable discrete expert remapping table.

    Maps `logical_expert_id -> real_expert_id` via an `(E, E)` logit matrix
    during training (Gumbel-Softmax + STE) or an O(1) `uint8` table at inference.
    """

    def __init__(
        self,
        num_experts: int,
        init_diag_bias: float = 5.0,
    ) -> None:
        super().__init__()
        if num_experts <= 0 or num_experts > 255:
            raise ValueError(
                f"num_experts must be in [1, 255] for uint8 LUT encoding, got {num_experts}"
            )
        self.num_experts = num_experts
        self.init_diag_bias = init_diag_bias

        # Identity initialization: argmax(logits[i]) == i at step 0
        init_logits = torch.zeros(num_experts, num_experts, dtype=torch.float32)
        init_logits.fill_diagonal_(init_diag_bias)
        self.logits = nn.Parameter(init_logits)

        # Cached discrete uint8 table for zero-overhead inference
        self.register_buffer(
            "discrete_lut",
            torch.arange(num_experts, dtype=torch.uint8),
            persistent=True,
        )

        # Runtime telemetry updated on each forward pass
        self.last_load_balance_loss: Optional[torch.Tensor] = None
        self.last_entropy_loss: Optional[torch.Tensor] = None
        self.register_buffer(
            "expert_dispatch_counts",
            torch.zeros(num_experts, dtype=torch.long),
            persistent=False,
        )

    @torch.no_grad()
    def sync_discrete_lut(self) -> torch.Tensor:
        """Sync the cached uint8 discrete table from current argmax(logits)."""
        table = self.logits.argmax(dim=-1).to(dtype=torch.uint8)
        self.discrete_lut.copy_(table)
        return self.discrete_lut

    def to_uint8_table(self) -> torch.Tensor:
        """Return the `(E,)` uint8 discrete remapping table."""
        return self.logits.detach().argmax(dim=-1).to(dtype=torch.uint8).cpu()

    @torch.no_grad()
    def load_uint8_table(self, table: torch.Tensor, logit_strength: float = 10.0) -> None:
        """Load a `(E,)` uint8 table into both `discrete_lut` and `logits`."""
        if table.ndim != 1 or table.shape[0] != self.num_experts:
            raise ValueError(
                f"Expected table shape ({self.num_experts},), got {tuple(table.shape)}"
            )
        table_u8 = table.to(device=self.discrete_lut.device, dtype=torch.uint8)
        self.discrete_lut.copy_(table_u8)

        new_logits = torch.zeros_like(self.logits)
        row_idx = torch.arange(self.num_experts, device=self.logits.device)
        new_logits[row_idx, table_u8.long()] = logit_strength
        self.logits.copy_(new_logits)

    def reset_stats(self) -> None:
        self.expert_dispatch_counts.zero_()
        self.last_load_balance_loss = None
        self.last_entropy_loss = None

    def _accumulate_counts(self, real_indices: torch.Tensor) -> None:
        with torch.no_grad():
            flat = real_indices.reshape(-1).long()
            counts = torch.bincount(flat, minlength=self.num_experts)
            self.expert_dispatch_counts.add_(counts.to(self.expert_dispatch_counts.device))

    def forward(
        self,
        topk_indices: torch.Tensor,
        topk_weights: Optional[torch.Tensor] = None,
        *,
        tau: float = 1.0,
        hard: bool = True,
        use_gumbel_noise: bool = True,
        discrete_only: bool = False,
        multi_tenant_luts: Optional[torch.Tensor] = None,
        batch_skill_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Remap logical `topk_indices` to physical `real_expert_ids`.

        Args:
            topk_indices: LongTensor of shape `(..., K)` containing logical expert IDs.
            topk_weights: Optional FloatTensor of shape `(..., K)` containing router weights
                or top-k logits. During training, multiplied by an identity-valued STE scale
                factor (`1.0` forward, differentiable backward) so gradients flow into `self.logits`.
            tau: Gumbel-Softmax temperature.
            hard: Whether to apply Straight-Through Estimator (one-hot forward).
            use_gumbel_noise: Add Gumbel(0, 1) noise during training.
            discrete_only: Force pure O(1) uint8 lookup without constructing soft distributions.
            multi_tenant_luts: Optional `(num_skills, E)` uint8 tensor for heterogeneous batching.
            batch_skill_ids: Optional `(batch_size,)` LongTensor mapping each sequence to a skill.

        Returns:
            `(real_expert_ids, ste_topk_weights)`
        """
        orig_dtype = topk_indices.dtype
        idx_long = topk_indices.long()

        # --- Fast Path 1: Heterogeneous Multi-Tenant Batching ---
        if multi_tenant_luts is not None and batch_skill_ids is not None:
            luts = multi_tenant_luts.to(device=idx_long.device)
            skill_ids = batch_skill_ids.to(device=idx_long.device, dtype=torch.long)
            # Align skill_ids with token dimension:
            # Supports (B, S, K) or flattened (B * S, K)
            if idx_long.ndim == 3:
                # idx_long: (B, S, K), skill_ids: (B,) -> (B, 1, 1)
                real_ids = luts[skill_ids[:, None, None], idx_long].to(dtype=orig_dtype)
            elif idx_long.ndim == 2:
                total_tokens = idx_long.shape[0]
                batch_size = skill_ids.shape[0]
                if total_tokens == batch_size:
                    real_ids = luts[skill_ids[:, None], idx_long].to(dtype=orig_dtype)
                elif total_tokens % batch_size == 0:
                    seq_len = total_tokens // batch_size
                    token_skills = skill_ids.repeat_interleave(seq_len)
                    real_ids = luts[token_skills[:, None], idx_long].to(dtype=orig_dtype)
                else:
                    raise ValueError(
                        f"Cannot broadcast batch_skill_ids of length {batch_size} "
                        f"to topk_indices shape {tuple(idx_long.shape)}"
                    )
            else:
                raise ValueError(f"Unsupported topk_indices ndim={idx_long.ndim}")
            self._accumulate_counts(real_ids)
            return real_ids, topk_weights

        # --- Fast Path 2: Pure uint8 Discrete Lookup (Eval / Deployed) ---
        if discrete_only or not self.training:
            lut = self.discrete_lut if discrete_only else self.logits.argmax(dim=-1).to(torch.uint8)
            lut = lut.to(device=idx_long.device)
            real_ids = lut[idx_long].to(dtype=orig_dtype)
            self._accumulate_counts(real_ids)
            return real_ids, topk_weights

        # --- Training Path: Gumbel-Softmax + Straight-Through Estimator (STE) ---
        logits_dev = self.logits.to(device=idx_long.device)
        selected_logits = logits_dev[idx_long]  # (..., K, E)

        if use_gumbel_noise:
            p_ste = F.gumbel_softmax(selected_logits, tau=max(tau, 1e-4), hard=hard, dim=-1)
        else:
            p_soft = F.softmax(selected_logits / max(tau, 1e-4), dim=-1)
            if hard:
                hard_idx = p_soft.argmax(dim=-1, keepdim=True)
                p_hard = torch.zeros_like(p_soft).scatter_(-1, hard_idx, 1.0)
                p_ste = p_hard - p_soft.detach() + p_soft
            else:
                p_ste = p_soft

        real_ids = p_ste.argmax(dim=-1).to(dtype=orig_dtype)
        self._accumulate_counts(real_ids)

        # STE weight coupling:
        # Forward value of `ste_scale` is strictly 1.0 (when hard=True),
        # while backward gradient equals d(p_soft[real_id]) / d(logits),
        # allowing task NLL gradients to train discrete expert routing!
        ste_weights = topk_weights
        if topk_weights is not None:
            hard_mask = F.one_hot(real_ids.long(), num_classes=self.num_experts).to(p_ste.dtype)
            ste_scale = (p_ste * hard_mask).sum(dim=-1).to(dtype=topk_weights.dtype)
            ste_weights = topk_weights * ste_scale

        # Differentiable Load-Balancing Penalty:
        # Effective physical expert marginal distribution: p_real = f_logical @ softmax(W / tau)
        # Minimized at 0.0 when p_real is uniform (1 / E), strongly discouraging expert collapse.
        with torch.no_grad():
            flat_logical = idx_long.reshape(-1)
            logical_counts = torch.bincount(flat_logical, minlength=self.num_experts).float()
            f_logical = logical_counts / logical_counts.sum().clamp_min(1.0)
            f_logical = f_logical.to(device=logits_dev.device, dtype=logits_dev.dtype)

        p_table = F.softmax(logits_dev / max(tau, 1e-4), dim=-1)  # (E, E)
        p_real = torch.matmul(f_logical, p_table)  # (E,)
        lb_loss = float(self.num_experts) * torch.sum(p_real * p_real) - 1.0
        self.last_load_balance_loss = lb_loss

        # Optional per-row entropy regularization
        ent = -(p_table * (p_table.clamp_min(1e-8)).log()).sum(dim=-1).mean()
        self.last_entropy_loss = ent

        return real_ids, ste_weights


class MoELUTWrapper(nn.Module):
    """Non-invasive wrapper that attaches MoE-LUT hooks to any fine-grained MoE model.

    Supports both:
    1. Tuple-returning routers (`MockMoERouter`, DeepSeek `MoEGate`), which return
       `(topk_weights, topk_indices)` or `(router_logits, topk_weights, topk_indices)`.
    2. Linear-gate routers (`Qwen2MoeSparseMoeBlock.gate`, `OLMoESparseMoeBlock.gate`,
       `MixtralSparseMoeBlock.gate`), which return raw `router_logits` of shape `(..., E)`.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        init_diag_bias: float = 5.0,
        tau_start: float = 1.5,
        tau_end: float = 0.2,
        tau_schedule: str = "cosine",
        gumbel_hard: bool = True,
        use_gumbel_noise: bool = True,
        load_balance_coef: float = 0.02,
        entropy_reg_coef: float = 0.0,
        top_k: Optional[int] = None,
        freeze_base_model: bool = True,
        auto_attach: bool = True,
    ) -> None:
        super().__init__()
        self.model = model
        self.tau_start = tau_start
        self.tau_end = tau_end
        self.tau_schedule = tau_schedule
        self.current_tau = tau_start
        self.gumbel_hard = gumbel_hard
        self.use_gumbel_noise = use_gumbel_noise
        self.load_balance_coef = load_balance_coef
        self.entropy_reg_coef = entropy_reg_coef
        self.discrete_only = False

        # Multi-tenant runtime context
        self._multi_tenant_luts: Optional[torch.Tensor] = None  # (S, L, E) uint8
        self._batch_skill_ids: Optional[torch.Tensor] = None    # (B,) long

        # Freeze 100% of base model parameters
        if freeze_base_model:
            for p in self.model.parameters():
                p.requires_grad_(False)

        # Discover MoE router modules
        self.router_targets: List[MoERouterTarget] = self._discover_routers(model, top_k_override=top_k)
        if not self.router_targets:
            raise RuntimeError(
                "No MoE router/gate modules discovered in model. "
                "Ensure the model is a fine-grained MoE architecture."
            )

        self.num_layers = len(self.router_targets)
        self.num_experts = self.router_targets[0].num_experts
        if any(t.num_experts != self.num_experts for t in self.router_targets):
            raise ValueError("All MoE layers must have the same num_experts for uniform uint8 LUT export.")

        # Build one ExpertLUTLayer per discovered MoE layer
        self.lut_layers = nn.ModuleList(
            [
                ExpertLUTLayer(num_experts=self.num_experts, init_diag_bias=init_diag_bias)
                for _ in range(self.num_layers)
            ]
        )

        # Place LUT parameters on the same device as the first router
        first_param = next(self.router_targets[0].module.parameters(), None)
        if first_param is not None:
            self.lut_layers.to(device=first_param.device)

        self._hook_handles: List[torch.utils.hooks.RemovableHandle] = []
        if auto_attach:
            self.attach()

    @staticmethod
    def _infer_top_k(model: nn.Module, parent_module: Optional[nn.Module], override: Optional[int]) -> int:
        if override is not None:
            return int(override)
        for obj in (parent_module, getattr(model, "config", None), model):
            if obj is None:
                continue
            for attr in ("top_k", "num_experts_per_tok", "moe_top_k", "num_selected_experts"):
                val = getattr(obj, attr, None)
                if isinstance(val, int) and val > 0:
                    return val
        return 2

    @staticmethod
    def _infer_num_experts(model: nn.Module, parent_module: Optional[nn.Module], gate_mod: nn.Module) -> Optional[int]:
        for obj in (gate_mod, parent_module, getattr(model, "config", None)):
            if obj is None:
                continue
            for attr in ("num_experts", "n_routed_experts", "num_local_experts", "out_features"):
                val = getattr(obj, attr, None)
                if isinstance(val, int) and val > 0:
                    return val
        if parent_module is not None and hasattr(parent_module, "experts"):
            exp = getattr(parent_module, "experts")
            if isinstance(exp, nn.ModuleList) and len(exp) > 0:
                return len(exp)
        if hasattr(gate_mod, "weight") and getattr(gate_mod, "weight") is not None:
            w = gate_mod.weight
            if hasattr(w, "shape") and len(w.shape) >= 1 and int(w.shape[0]) > 0:
                return int(w.shape[0])
        return None

    @classmethod
    def _discover_routers(
        cls,
        model: nn.Module,
        top_k_override: Optional[int] = None,
    ) -> List[MoERouterTarget]:
        targets: List[MoERouterTarget] = []
        seen_ids = set()

        for name, mod in model.named_modules():
            cls_name = mod.__class__.__name__

            # Pattern 1: Dedicated router module (MockMoERouter, DeepSeek MoEGate, HF 5.x *TopKRouter)
            if (
                getattr(mod, "returns_topk_tuple", False)
                or cls_name in ("MoEGate", "MockMoERouter", "TopKRouter")
                or cls_name.endswith("TopKRouter")
                or cls_name.endswith("MoERouter")
            ):
                if id(mod) in seen_ids:
                    continue
                num_experts = cls._infer_num_experts(model, None, mod)
                if num_experts is None or num_experts <= 0:
                    continue
                top_k = cls._infer_top_k(model, mod, top_k_override)
                targets.append(
                    MoERouterTarget(
                        layer_idx=len(targets),
                        module_name=name,
                        module=mod,
                        num_experts=int(num_experts),
                        top_k=top_k,
                        hook_mode="auto",
                    )
                )
                seen_ids.add(id(mod))
                continue

            # Pattern 2: MoE container block holding `experts` + `gate`/`router`
            has_experts = hasattr(mod, "experts") and isinstance(
                getattr(mod, "experts"), (nn.ModuleList, nn.Module)
            )
            if has_experts:
                gate_attr = None
                for cand in ("gate", "router"):
                    sub = getattr(mod, cand, None)
                    if sub is not None and isinstance(sub, nn.Module) and id(sub) not in seen_ids:
                        gate_attr = (cand, sub)
                        break
                if gate_attr is None:
                    continue
                cand_name, gate_mod = gate_attr
                full_name = f"{name}.{cand_name}" if name else cand_name

                num_experts = cls._infer_num_experts(model, mod, gate_mod)
                if num_experts is None or num_experts <= 0:
                    continue

                top_k = cls._infer_top_k(model, mod, top_k_override)
                targets.append(
                    MoERouterTarget(
                        layer_idx=len(targets),
                        module_name=full_name,
                        module=gate_mod,
                        num_experts=int(num_experts),
                        top_k=top_k,
                        hook_mode="auto",
                    )
                )
                seen_ids.add(id(gate_mod))

        return targets

    def _make_hook(self, target: MoERouterTarget):
        layer_idx = target.layer_idx
        top_k = target.top_k

        def hook_fn(_module: nn.Module, _inputs: Tuple[Any, ...], output: Any) -> Any:
            lut_layer: ExpertLUTLayer = self.lut_layers[layer_idx]
            mt_luts = (
                self._multi_tenant_luts[:, layer_idx, :]
                if self._multi_tenant_luts is not None
                else None
            )

            # Mode A: Tuple-returning routers (MockMoERouter, DeepSeek MoEGate, HF 5.x *TopKRouter)
            # Dynamically locate integer `topk_indices` and matching-shape float `topk_weights`.
            if isinstance(output, tuple):
                out_list = list(output)
                idx_pos: Optional[int] = None
                w_pos: Optional[int] = None

                for i, item in enumerate(out_list):
                    if isinstance(item, torch.Tensor) and item.dtype in (
                        torch.int32,
                        torch.int64,
                        torch.long,
                        torch.int16,
                    ):
                        idx_pos = i
                        break

                if idx_pos is not None:
                    topk_indices = out_list[idx_pos]
                    # Prefer a floating-point tensor with the exact same shape as topk_indices
                    for i, item in enumerate(out_list):
                        if (
                            i != idx_pos
                            and isinstance(item, torch.Tensor)
                            and item.is_floating_point()
                            and item.shape == topk_indices.shape
                        ):
                            w_pos = i
                            break

                    topk_weights = out_list[w_pos] if w_pos is not None else None
                    real_ids, ste_weights = lut_layer(
                        topk_indices,
                        topk_weights,
                        tau=self.current_tau,
                        hard=self.gumbel_hard,
                        use_gumbel_noise=self.use_gumbel_noise,
                        discrete_only=self.discrete_only,
                        multi_tenant_luts=mt_luts,
                        batch_skill_ids=self._batch_skill_ids,
                    )
                    out_list[idx_pos] = real_ids
                    if w_pos is not None and ste_weights is not None:
                        out_list[w_pos] = ste_weights
                    return tuple(out_list)

            # Mode B: Raw `router_logits` Tensor of shape (..., E) (HF 4.x nn.Linear / Linear4bit)
            if isinstance(output, torch.Tensor):
                router_logits = output
                k = min(top_k, router_logits.shape[-1])
                topk_vals, topk_indices = torch.topk(router_logits, k=k, dim=-1)

                # Shift top-k logits so they are strictly positive before STE scaling
                shift = topk_vals.min(dim=-1, keepdim=True).values - 1.0
                pos_vals = topk_vals - shift

                real_ids, ste_pos_vals = lut_layer(
                    topk_indices,
                    pos_vals,
                    tau=self.current_tau,
                    hard=self.gumbel_hard,
                    use_gumbel_noise=self.use_gumbel_noise,
                    discrete_only=self.discrete_only,
                    multi_tenant_luts=mt_luts,
                    batch_skill_ids=self._batch_skill_ids,
                )
                remapped_vals = ste_pos_vals + shift

                fill_val = torch.finfo(router_logits.dtype).min / 4.0
                remapped_logits = torch.full_like(router_logits, fill_value=fill_val)
                remapped_logits = remapped_logits.scatter(dim=-1, index=real_ids.long(), src=remapped_vals)
                return remapped_logits

            return output

        return hook_fn

    def attach(self) -> None:
        """Attach non-invasive forward hooks to all discovered MoE routers."""
        if self._hook_handles:
            return
        for target in self.router_targets:
            handle = target.module.register_forward_hook(self._make_hook(target))
            self._hook_handles.append(handle)

    def detach(self) -> None:
        """Remove all forward hooks, restoring exact unmodified base model behavior."""
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()

    def set_tau(self, tau: float) -> None:
        self.current_tau = float(tau)

    def update_tau(self, progress: float) -> float:
        """Anneal Gumbel-Softmax temperature for `progress in [0.0, 1.0]`."""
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
        """Aggregate load-balancing + entropy regularization loss across all MoE layers."""
        device = self.lut_layers[0].logits.device
        total_lb = torch.tensor(0.0, device=device)
        total_ent = torch.tensor(0.0, device=device)
        count = 0
        for layer in self.lut_layers:
            if layer.last_load_balance_loss is not None:
                total_lb = total_lb + layer.last_load_balance_loss.to(device)
                count += 1
            if layer.last_entropy_loss is not None:
                total_ent = total_ent + layer.last_entropy_loss.to(device)
        if count > 0:
            total_lb = total_lb / count
            total_ent = total_ent / count
        return self.load_balance_coef * total_lb + self.entropy_reg_coef * total_ent

    def reset_expert_stats(self) -> None:
        for layer in self.lut_layers:
            layer.reset_stats()

    def get_expert_load_imbalance(self) -> Dict[str, Any]:
        """Compute per-layer and mean Expert Load Imbalance (`Max / Avg`)."""
        per_layer: List[float] = []
        for layer in self.lut_layers:
            counts = layer.expert_dispatch_counts.float()
            avg = counts.mean().item()
            if avg <= 0.0:
                per_layer.append(1.0)
            else:
                per_layer.append(float(counts.max().item() / avg))
        mean_imbalance = sum(per_layer) / max(len(per_layer), 1)
        return {
            "mean_max_over_avg": mean_imbalance,
            "max_layer_imbalance": max(per_layer) if per_layer else 1.0,
            "per_layer_imbalance": per_layer,
        }

    def set_multi_tenant_context(
        self,
        skill_luts: torch.Tensor,
        batch_skill_ids: torch.Tensor,
    ) -> None:
        """Enable heterogeneous multi-tenant batching.

        Args:
            skill_luts: uint8 tensor of shape `(num_skills, num_layers, num_experts)`.
            batch_skill_ids: LongTensor of shape `(batch_size,)` specifying each sample's skill.
        """
        if skill_luts.ndim != 3 or skill_luts.shape[1:] != (self.num_layers, self.num_experts):
            raise ValueError(
                f"Expected skill_luts shape (S, {self.num_layers}, {self.num_experts}), "
                f"got {tuple(skill_luts.shape)}"
            )
        self._multi_tenant_luts = skill_luts.to(dtype=torch.uint8)
        self._batch_skill_ids = batch_skill_ids.long()

    def clear_multi_tenant_context(self) -> None:
        self._multi_tenant_luts = None
        self._batch_skill_ids = None

    def get_lut_tensor(self) -> torch.Tensor:
        """Return `(num_layers, num_experts)` uint8 LUT tensor on CPU."""
        return torch.stack([layer.to_uint8_table() for layer in self.lut_layers], dim=0)

    def get_lut_flip_stats(self) -> Dict[str, Any]:
        """Measure how many `(layer, logical_expert)` entries have flipped away from identity."""
        lut = self.get_lut_tensor().long()  # (L, E)
        identity = torch.arange(self.num_experts, dtype=torch.long).unsqueeze(0).expand_as(lut)
        flipped_mask = lut != identity
        num_flipped = int(flipped_mask.sum().item())
        total = int(lut.numel())
        per_layer = [round(float(row.float().mean().item()), 4) for row in flipped_mask]
        return {
            "num_flipped": num_flipped,
            "total_entries": total,
            "flip_rate": round(num_flipped / max(total, 1), 4),
            "per_layer_flip_rate": per_layer,
        }

    def export_lut_bin(self, filepath: Union[str, os.PathLike]) -> int:
        """Export discrete LUT to a compact uint8 `.bin` file.

        Binary layout:
            - 4 bytes magic: b"MLUT"
            - 2 bytes uint16: num_layers
            - 2 bytes uint16: num_experts
            - `num_layers * num_experts` bytes: raw uint8 remapping table

        Returns:
            File size in bytes.
        """
        path = str(filepath)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        lut_u8 = self.get_lut_tensor().contiguous().numpy()
        header = struct.pack(LUT_HEADER_FMT, LUT_MAGIC, self.num_layers, self.num_experts)
        payload = lut_u8.tobytes()
        with open(path, "wb") as f:
            f.write(header)
            f.write(payload)
        return len(header) + len(payload)

    @staticmethod
    def read_lut_bin(filepath: Union[str, os.PathLike]) -> torch.Tensor:
        """Read a `.bin` LUT file into a `(num_layers, num_experts)` uint8 tensor."""
        with open(filepath, "rb") as f:
            header = f.read(LUT_HEADER_SIZE)
            if len(header) != LUT_HEADER_SIZE:
                raise ValueError(f"Corrupt LUT file (header too short): {filepath}")
            magic, num_layers, num_experts = struct.unpack(LUT_HEADER_FMT, header)
            if magic != LUT_MAGIC:
                raise ValueError(f"Invalid LUT magic {magic!r} in {filepath}")
            payload = f.read()
        expected_len = num_layers * num_experts
        if len(payload) != expected_len:
            raise ValueError(
                f"Corrupt LUT payload: expected {expected_len} bytes, got {len(payload)}"
            )
        tensor = torch.frombuffer(bytearray(payload), dtype=torch.uint8).clone()
        return tensor.view(num_layers, num_experts)

    def load_lut_bin(self, filepath: Union[str, os.PathLike], discrete_only: bool = True) -> torch.Tensor:
        """Load a `.bin` LUT file directly into this wrapper."""
        table = self.read_lut_bin(filepath)
        if table.shape != (self.num_layers, self.num_experts):
            raise ValueError(
                f"LUT shape mismatch: file has {tuple(table.shape)}, "
                f"model expects ({self.num_layers}, {self.num_experts})"
            )
        for idx, layer in enumerate(self.lut_layers):
            layer.load_uint8_table(table[idx])
        self.discrete_only = discrete_only
        return table

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.lut_layers.parameters() if p.requires_grad]

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.model(*args, **kwargs)
