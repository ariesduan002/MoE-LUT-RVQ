"""
Standalone Compressed RVQ-LUT Loader for OLMoE (Zero BF16 Expert Loading!).

Loads non-expert weights (embed_tokens, self_attn, layernorm, lm_head, mlp.gate) directly
from HuggingFace safetensors shards while SKIPPING all 13.8 GB BF16 expert tensors, and
mounts StandaloneRVQMoEBlock layers populated from a persisted RVQ checkpoint (.pt).
For 2-bit layers (num_stages == 1), Stage-2 indices are physically PRUNED (not allocated
in GPU VRAM), realizing true standalone 3-bit / 4-bit memory savings!
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.triton_rvq_lut import (
    pack_indices_for_triton,
    rvq_lut_moe_batched_x_gemv,
    rvq_lut_moe_gemv,
)


class _PackedRVQProj(nn.Module):
    """Holds compressed RVQ buffers for one MoE projection (gate, up, or down) with Stage-2 pruning."""

    def __init__(self, q_dict: Dict[str, Any], num_stages: int, compute_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.num_stages = int(num_stages)
        self.orig_shape = tuple(q_dict["orig_shape"])  # (E, N, K)
        E, N, K = self.orig_shape
        self.num_experts = E
        self.out_features = N
        self.in_features = K

        self.register_buffer("w_base", q_dict["w_base"].squeeze(0).to(dtype=compute_dtype).contiguous())  # (N, K)
        self.register_buffer("C1", q_dict["codebooks"][0].to(dtype=torch.float16).contiguous())  # (256, 4)
        self.register_buffer("idx1_col", pack_indices_for_triton(q_dict["indices"][0]))  # (E, K_vec, N) uint8
        self.register_buffer("scales", q_dict["scales"].squeeze(-1).to(dtype=torch.float16).contiguous())  # (E, N)

        if self.num_stages >= 2:
            self.register_buffer("C2", q_dict["codebooks"][1].to(dtype=torch.float16).contiguous())
            self.register_buffer("idx2_col", pack_indices_for_triton(q_dict["indices"][1]))
        else:
            self.C2 = None
            self.idx2_col = None

    def gemv_shared_x(self, x_1d: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        """Compute (K_act, N) for a single token x_1d across K_act active experts using fused Triton kernel."""
        return rvq_lut_moe_gemv(
            x_1d, expert_ids, self.w_base, self.idx1_col, self.C1, self.scales,
            num_stages=self.num_stages, idx2_col=self.idx2_col, C2=self.C2,
        )

    def gemv_per_expert_x(self, x_k: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        """Compute (K_act, N) where each active expert has its own input vector x_k[i]."""
        return rvq_lut_moe_batched_x_gemv(
            x_k, expert_ids, self.w_base, self.idx1_col, self.C1, self.scales,
            num_stages=self.num_stages, idx2_col=self.idx2_col, C2=self.C2,
        )

    def dequant_expert(self, e_id: int, dtype: torch.dtype) -> torch.Tensor:
        """On-the-fly dequantization of ONE active expert (N, K) for batched/prefill GEMM."""
        # idx1_col[e_id]: (K_vec, N) -> transpose to (N, K_vec)
        i1 = self.idx1_col[e_id].transpose(0, 1).long()  # (N, K_vec)
        res = self.C1[i1].reshape(self.out_features, self.in_features).float()
        if self.num_stages >= 2 and self.idx2_col is not None and self.C2 is not None:
            i2 = self.idx2_col[e_id].transpose(0, 1).long()
            res = res + self.C2[i2].reshape(self.out_features, self.in_features).float()
        w = self.w_base.float() + self.scales[e_id].float().unsqueeze(1) * res
        return w.to(dtype=dtype)


class StandaloneRVQMoEBlock(nn.Module):
    """Drop-in replacement for OlmoeSparseMoeBlock with zero BF16 expert weights."""

    def __init__(
        self,
        gate_module: nn.Module,
        layer_dict: Dict[str, Any],
        num_stages: int,
        top_k: int = 8,
        norm_topk_prob: bool = False,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.gate = gate_module
        self.top_k = int(top_k)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.num_stages = int(num_stages)

        # Parse gate, up, down specs from persisted checkpoint format (supports OLMoE & MockMoE w1/w2/w3)
        g_spec = u_spec = d_spec = None
        for sp in layer_dict["param_specs"]:
            if sp.get("split"):
                g_spec, u_spec = sp["g"], sp["u"]
            else:
                key = sp.get("key", sp.get("attr", ""))
                if "down" in key or key == "w2":
                    d_spec = sp["q"]
                elif "gate" in key or key == "w1":
                    g_spec = sp["q"]
                elif "up" in key or key == "w3":
                    u_spec = sp["q"]
        assert g_spec is not None and u_spec is not None and d_spec is not None, f"Missing gate/up/down RVQ specs: {[sp.get('key', sp.get('attr')) for sp in layer_dict['param_specs']]}"

        self.gate_proj = _PackedRVQProj(g_spec, num_stages, compute_dtype=compute_dtype)
        self.up_proj = _PackedRVQProj(u_spec, num_stages, compute_dtype=compute_dtype)
        self.down_proj = _PackedRVQProj(d_spec, num_stages, compute_dtype=compute_dtype)

    def _route(self, hidden_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gate_out = self.gate(hidden_flat)
        if isinstance(gate_out, tuple):
            # Some HF versions return (router_logits, routing_weights, selected_experts) or (weights, indices)
            if len(gate_out) == 3:
                return gate_out[0], gate_out[1], gate_out[2]
            if len(gate_out) == 2 and gate_out[1].dtype in (torch.int32, torch.int64):
                return gate_out[0], gate_out[0], gate_out[1]
            router_logits = gate_out[0]
        else:
            router_logits = gate_out
        routing_weights = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        if self.norm_topk_prob:
            routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
        return router_logits, routing_weights.to(hidden_flat.dtype), selected_experts

    def forward(self, hidden_states: torch.Tensor):
        orig_shape = hidden_states.shape
        hidden_flat = hidden_states.reshape(-1, orig_shape[-1])  # (T, D)
        T, D = hidden_flat.shape
        router_logits, routing_weights, selected_experts = self._route(hidden_flat)

        if T == 1:
            # Fast Fused Triton Precomputed-LUT Decode Path (Batch=1, 1 token)
            x_1d = hidden_flat[0]
            e_ids = selected_experts[0]  # (K_act,)
            w_act = routing_weights[0]   # (K_act,)
            g_out = self.gate_proj.gemv_shared_x(x_1d, e_ids)  # (K_act, d_ff)
            u_out = self.up_proj.gemv_shared_x(x_1d, e_ids)    # (K_act, d_ff)
            h_mid = F.silu(g_out) * u_out                      # (K_act, d_ff)
            d_out = self.down_proj.gemv_per_expert_x(h_mid, e_ids)  # (K_act, D)
            out_1d = (d_out.float() * w_act.float().unsqueeze(-1)).sum(dim=0).to(hidden_states.dtype)
            out = out_1d.view(orig_shape)
        else:
            # Batched / Prefill Path: on-the-fly active-expert dequant + grouped GEMM (0 permanent BF16 expert VRAM!)
            final_hidden = torch.zeros_like(hidden_flat)
            # Group tokens by active expert
            unique_experts = torch.unique(selected_experts).tolist()
            for e_id in unique_experts:
                tok_idx, slot_idx = torch.where(selected_experts == e_id)
                if tok_idx.numel() == 0:
                    continue
                x_e = hidden_flat[tok_idx]  # (n_tok, D)
                wg = self.gate_proj.dequant_expert(e_id, hidden_flat.dtype)
                wu = self.up_proj.dequant_expert(e_id, hidden_flat.dtype)
                wd = self.down_proj.dequant_expert(e_id, hidden_flat.dtype)
                h_e = F.silu(F.linear(x_e, wg)) * F.linear(x_e, wu)
                y_e = F.linear(h_e, wd) * routing_weights[tok_idx, slot_idx].unsqueeze(-1)
                final_hidden.index_add_(0, tok_idx, y_e.to(final_hidden.dtype))
            out = final_hidden.view(orig_shape)

        # Match HF OlmoeSparseMoeBlock return signature (tuple (hidden_states, router_logits) or tensor)
        return out, router_logits


def load_standalone_rvq_olmoe(
    model_name: str,
    rvq_ckpt_path: str,
    stage_list: List[int],
    device: torch.device,
    revision: Optional[str] = None,
) -> nn.Module:
    """
    Truly standalone loader: NEVER loads the 13.8 GB BF16 expert weights into CPU or GPU RAM!
    Streams only non-expert safetensors keys directly to GPU, then mounts StandaloneRVQMoEBlock.
    """
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(model_name, revision=revision, trust_remote_code=True)
    # Build empty skeleton on meta device (0 bytes allocated!)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)

    # Locate cached safetensors shards
    local_dir = Path(snapshot_download(model_name, revision=revision, allow_patterns=["*.safetensors", "*.json"]))
    index_file = local_dir / "model.safetensors.index.json"
    if index_file.exists():
        weight_map = json.loads(index_file.read_text())["weight_map"]
        shard_to_keys: Dict[str, List[str]] = {}
        for k, shard in weight_map.items():
            # SKIP all BF16 expert weights!
            if ".mlp.experts." in k:
                continue
            shard_to_keys.setdefault(shard, []).append(k)
    else:
        shard_files = list(local_dir.glob("*.safetensors"))
        shard_to_keys = {}
        for sf in shard_files:
            with safe_open(sf, framework="pt", device="cpu") as f:
                keys = [k for k in f.keys() if ".mlp.experts." not in k]
            shard_to_keys[sf.name] = keys

    # Stream non-expert tensors directly to GPU in BF16
    non_expert_sd: Dict[str, torch.Tensor] = {}
    for shard_name, keys in shard_to_keys.items():
        with safe_open(local_dir / shard_name, framework="pt", device=str(device)) as f:
            for k in keys:
                t = f.get_tensor(k)
                if t.is_floating_point():
                    t = t.to(dtype=torch.bfloat16)
                non_expert_sd[k] = t

    # Load persisted RVQ checkpoint on CPU, mount layer-by-layer onto GPU, pruning unused Stage-2!
    ckpt = torch.load(rvq_ckpt_path, map_location="cpu", weights_only=False)
    rvq_layers = ckpt["layers"]
    assert len(rvq_layers) == len(stage_list) == len(model.model.layers)

    top_k = getattr(cfg, "num_experts_per_tok", 8)
    norm_topk = getattr(cfg, "norm_topk_prob", False)

    # Materialize non-expert parameters onto GPU via assign=True (replaces meta tensors in-place)
    for l_idx, layer in enumerate(model.model.layers):
        # Replace layer.mlp with StandaloneRVQMoEBlock BEFORE assign, preserving gate weight
        gate_key = f"model.layers.{l_idx}.mlp.gate.weight"
        gate_w = non_expert_sd.pop(gate_key)
        gate_lin = nn.Linear(gate_w.shape[1], gate_w.shape[0], bias=False, device=device, dtype=torch.bfloat16)
        gate_lin.weight = nn.Parameter(gate_w, requires_grad=False)
        rvq_blk = StandaloneRVQMoEBlock(
            gate_module=gate_lin,
            layer_dict=rvq_layers[l_idx],
            num_stages=stage_list[l_idx],
            top_k=top_k,
            norm_topk_prob=norm_topk,
            compute_dtype=torch.bfloat16,
        ).to(device)
        layer.mlp = rvq_blk

    # Assign remaining non-expert weights (embed, attn, norm, lm_head)
    missing, unexpected = model.load_state_dict(non_expert_sd, strict=False, assign=True)
    # Initialize any remaining meta buffers (e.g., rotary inv_freq) on GPU
    for name, buf in list(model.named_buffers()):
        if buf.device.type == "meta":
            parts = name.split(".")
            mod = model
            for p in parts[:-1]:
                mod = getattr(mod, p)
            if hasattr(mod, "inv_freq"):
                # Recompute RoPE inv_freq cleanly
                dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
                base = getattr(cfg, "rope_theta", 10000.0)
                inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
                mod.register_buffer("inv_freq", inv_freq, persistent=False)

    del ckpt, rvq_layers, non_expert_sd
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model.eval()
