"""
Unified wrappers for the 4 experimental comparison groups:
1. `base`        : Frozen Base MoE Model (0 trainable params, 0 B adapter)
2. `moe_lut`     : MoE-LUT Discrete Expert Lookup-Table Tuning (~1-2 KB uint8 .bin)
3. `router_only` : Router-Only Tuning (unfreezes only router/gate weights)
4. `lora`        : LoRA (Rank-8) on attention projections (PEFT with pure-PyTorch fallback)
"""

from __future__ import annotations

import math
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from src.moe_lut import MoELUTWrapper
from src.moe_lut_v2 import MoELUTv2Wrapper


def _dir_or_file_size_bytes(path: str) -> int:
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            total += os.path.getsize(os.path.join(root, fname))
    return total


class ManualLoRALinear(nn.Module):
    """Lightweight pure-PyTorch Rank-r LoRA wrapper for offline / Mock CPU testing."""

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base_layer = base_linear
        for p in self.base_layer.parameters():
            p.requires_grad_(False)

        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = float(lora_alpha) / float(r)
        self.dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0 else nn.Identity()

        device = base_linear.weight.device
        dtype = base_linear.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((r, base_linear.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((base_linear.out_features, r), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        lora_out = (self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return base_out + lora_out


class BaselineAdapter(ABC):
    """Common interface for all 4 experimental methods."""

    method_name: str

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    @abstractmethod
    def trainable_parameters(self) -> List[nn.Parameter]:
        ...

    def get_aux_loss(self) -> Optional[torch.Tensor]:
        return None

    def on_step_progress(self, progress: float) -> None:
        pass

    @abstractmethod
    def save_adapter(self, output_dir: str, tag: str = "final") -> Dict[str, Any]:
        """Save adapter artifact and return `{"path": ..., "size_bytes": ...}`."""
        ...

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    def count_total_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())


class BaseBaseline(BaselineAdapter):
    """Group 1: Frozen Base Model (Zero-shot baseline)."""

    method_name = "base"

    def __init__(self, model: nn.Module) -> None:
        super().__init__(model)
        for p in self.model.parameters():
            p.requires_grad_(False)

    def trainable_parameters(self) -> List[nn.Parameter]:
        return []

    def save_adapter(self, output_dir: str, tag: str = "final") -> Dict[str, Any]:
        return {"path": None, "size_bytes": 0}


class MoELUTBaseline(BaselineAdapter):
    """Group 2: MoE-LUT (100% frozen base weights + learnable uint8 LUT)."""

    method_name = "moe_lut"

    def __init__(self, model: nn.Module, lut_cfg: Dict[str, Any]) -> None:
        self.wrapper = MoELUTWrapper(
            model,
            init_diag_bias=float(lut_cfg.get("init_diag_bias", 5.0)),
            tau_start=float(lut_cfg.get("gumbel_tau_start", 1.5)),
            tau_end=float(lut_cfg.get("gumbel_tau_end", 0.2)),
            tau_schedule=str(lut_cfg.get("gumbel_tau_schedule", "cosine")),
            gumbel_hard=bool(lut_cfg.get("gumbel_hard", True)),
            use_gumbel_noise=bool(lut_cfg.get("use_gumbel_noise", True)),
            load_balance_coef=float(lut_cfg.get("load_balance_coef", 0.02)),
            entropy_reg_coef=float(lut_cfg.get("entropy_reg_coef", 0.0)),
            top_k=lut_cfg.get("top_k", None),
            freeze_base_model=True,
            auto_attach=True,
        )
        super().__init__(self.wrapper)

    def trainable_parameters(self) -> List[nn.Parameter]:
        return self.wrapper.trainable_parameters()

    def get_aux_loss(self) -> Optional[torch.Tensor]:
        return self.wrapper.get_aux_loss()

    def on_step_progress(self, progress: float) -> None:
        self.wrapper.update_tau(progress)

    def save_adapter(self, output_dir: str, tag: str = "final") -> Dict[str, Any]:
        os.makedirs(output_dir, exist_ok=True)
        bin_path = os.path.join(output_dir, f"moe_lut_{tag}.bin")
        size_bytes = self.wrapper.export_lut_bin(bin_path)
        return {"path": bin_path, "size_bytes": size_bytes}


class MoELUTv2Baseline(BaselineAdapter):
    """Group 2B: MoE-LUT v2 (100% frozen base weights + Rank-r router residual + deterministic STE LUT)."""

    method_name = "moe_lut_v2"

    def __init__(self, model: nn.Module, v2_cfg: Dict[str, Any]) -> None:
        self.wrapper = MoELUTv2Wrapper(
            model,
            rank=int(v2_cfg.get("rank", 2)),
            lora_alpha=float(v2_cfg.get("lora_alpha", 4.0)),
            use_lut=bool(v2_cfg.get("use_lut", True)),
            init_diag_bias=float(v2_cfg.get("init_diag_bias", 2.5)),
            tau_start=float(v2_cfg.get("gumbel_tau_start", 0.5)),
            tau_end=float(v2_cfg.get("gumbel_tau_end", 0.1)),
            tau_schedule=str(v2_cfg.get("gumbel_tau_schedule", "cosine")),
            load_balance_coef=float(v2_cfg.get("load_balance_coef", 0.01)),
            top_k=v2_cfg.get("top_k", None),
            freeze_base_model=True,
            auto_attach=True,
        )
        super().__init__(self.wrapper)

    def trainable_parameters(self) -> List[nn.Parameter]:
        return self.wrapper.trainable_parameters()

    def get_aux_loss(self) -> Optional[torch.Tensor]:
        return self.wrapper.get_aux_loss()

    def on_step_progress(self, progress: float) -> None:
        self.wrapper.update_tau(progress)

    def save_adapter(self, output_dir: str, tag: str = "final") -> Dict[str, Any]:
        os.makedirs(output_dir, exist_ok=True)
        bin_path = os.path.join(output_dir, f"moe_lut_v2_{tag}.bin")
        size_bytes = self.wrapper.export_v2_bin(bin_path)
        return {"path": bin_path, "size_bytes": size_bytes}


class RouterOnlyBaseline(BaselineAdapter):
    """Group 3: Router-Only Tuning (unfreezes only MoE router/gate weights)."""

    method_name = "router_only"

    def __init__(
        self,
        model: nn.Module,
        unfreeze_patterns: Sequence[str] = ("mlp.gate", "block_sparse_moe.gate", "router"),
    ) -> None:
        super().__init__(model)
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.router_param_names: List[str] = []
        for name, param in self.model.named_parameters():
            if any(pat in name for pat in unfreeze_patterns):
                if param.is_floating_point():
                    param.requires_grad_(True)
                    self.router_param_names.append(name)

        if not self.router_param_names:
            raise RuntimeError(
                f"RouterOnlyBaseline found 0 trainable router parameters matching {unfreeze_patterns}"
            )

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.model.parameters() if p.requires_grad]

    def save_adapter(self, output_dir: str, tag: str = "final") -> Dict[str, Any]:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, f"router_only_{tag}.pt")
        state = {
            name: param.detach().cpu()
            for name, param in self.model.named_parameters()
            if name in self.router_param_names
        }
        torch.save(state, save_path)
        return {"path": save_path, "size_bytes": _dir_or_file_size_bytes(save_path)}


class LoRABaseline(BaselineAdapter):
    """Group 4: LoRA (Rank-8) on attention projections.

    Uses `peft.get_peft_model` when available and compatible with HuggingFace models;
    falls back cleanly to `ManualLoRALinear` on custom/Mock PyTorch models.
    """

    method_name = "lora"

    def __init__(self, model: nn.Module, lora_cfg: Dict[str, Any]) -> None:
        r = int(lora_cfg.get("r", 8))
        lora_alpha = int(lora_cfg.get("lora_alpha", 16))
        lora_dropout = float(lora_cfg.get("lora_dropout", 0.05))
        target_modules = list(lora_cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]))

        self.using_peft = False
        wrapped_model = None

        # Prefer official PEFT on HuggingFace PreTrainedModel instances
        if hasattr(model, "config") and hasattr(model, "prepare_inputs_for_generation"):
            try:
                from peft import LoraConfig, TaskType, get_peft_model

                peft_cfg = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    target_modules=target_modules,
                    bias="none",
                )
                wrapped_model = get_peft_model(model, peft_cfg)
                self.using_peft = True
            except Exception:
                wrapped_model = None

        if wrapped_model is None:
            # Pure-PyTorch fallback for Mock / custom models
            for p in model.parameters():
                p.requires_grad_(False)
            replaced = self._inject_manual_lora(model, target_modules, r, lora_alpha, lora_dropout)
            if replaced == 0:
                raise RuntimeError(
                    f"LoRABaseline could not match any Linear modules in {target_modules}"
                )
            wrapped_model = model

        super().__init__(wrapped_model)

    @staticmethod
    def _inject_manual_lora(
        model: nn.Module,
        target_modules: Sequence[str],
        r: int,
        lora_alpha: int,
        lora_dropout: float,
    ) -> int:
        count = 0
        for parent_name, parent_mod in list(model.named_modules()):
            for child_name, child_mod in list(parent_mod.named_children()):
                if isinstance(child_mod, nn.Linear) and any(
                    child_name == t or child_name.endswith(t) for t in target_modules
                ):
                    setattr(
                        parent_mod,
                        child_name,
                        ManualLoRALinear(child_mod, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout),
                    )
                    count += 1
        return count

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.model.parameters() if p.requires_grad]

    def save_adapter(self, output_dir: str, tag: str = "final") -> Dict[str, Any]:
        os.makedirs(output_dir, exist_ok=True)
        if self.using_peft:
            save_dir = os.path.join(output_dir, f"lora_r8_{tag}")
            self.model.save_pretrained(save_dir)
            return {"path": save_dir, "size_bytes": _dir_or_file_size_bytes(save_dir)}

        save_path = os.path.join(output_dir, f"lora_r8_{tag}.pt")
        state = {
            name: param.detach().cpu()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }
        torch.save(state, save_path)
        return {"path": save_path, "size_bytes": _dir_or_file_size_bytes(save_path)}


def build_baseline(method: str, model: nn.Module, config: Dict[str, Any]) -> BaselineAdapter:
    """Factory to construct one of the 4 experimental comparison groups."""
    method_key = method.lower().strip()
    if method_key == "base":
        return BaseBaseline(model)
    if method_key == "moe_lut":
        return MoELUTBaseline(model, config.get("moe_lut", {}))
    if method_key == "moe_lut_v2":
        return MoELUTv2Baseline(model, config.get("moe_lut_v2", {}))
    if method_key == "router_only":
        ro_cfg = config.get("baselines", {}).get("router_only", {})
        return RouterOnlyBaseline(
            model,
            unfreeze_patterns=ro_cfg.get(
                "unfreeze_patterns", ("mlp.gate", "block_sparse_moe.gate", "router")
            ),
        )
    if method_key == "lora":
        lora_cfg = config.get("baselines", {}).get("lora", {})
        return LoRABaseline(model, lora_cfg)
    raise ValueError(
        f"Unknown method '{method}'. Expected one of: 'base', 'moe_lut', 'router_only', 'lora'."
    )
