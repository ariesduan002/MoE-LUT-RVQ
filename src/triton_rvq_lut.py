"""
Triton Fused Precomputed-LUT GEMV Kernel for Progressive Shared-Codebook RVQ-LUT.

Key Algorithmic & Systems Optimization (T-MAC / Precomputed-LUT Inner Product):
  Instead of gathering 4 weights per uint8 index and performing 4 FMAs per output neuron,
  we exploit linearity of the inner product:
      <x_kv, C_m[idx_m[e, kv, n]]>  ==  T_m[kv, idx_m[e, kv, n]]
  where T_m = x.view(K_vec, 4) @ C_m.T  (shape: [K_vec, 256], ~256 KB — fits hot in L2!).

  Benefits:
    1. 4x fewer LUT gathers & ZERO multiplications inside the main GEMV loop!
    2. Coalesced memory layout: idx_m stored as (E, K_vec, N) uint8 so threads across N
       read contiguous 64-byte/128-byte cache lines.
    3. Zero-copy instant precision switching: num_stages in {1, 2, 3} dispatches to
       specialized Triton kernels reading ONLY idx1 (2-bit), idx1+idx2 (4-bit), or
       idx1+idx2+idx3 (6-bit) from the EXACT SAME GPU buffers!
    4. Shared W_base is computed ONCE per token across all Top-K active experts.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def pack_indices_for_triton(idx: torch.Tensor) -> torch.Tensor:
    """Convert index tensor from (E, N, K_vec) to coalesced (E, K_vec, N) uint8 layout."""
    if idx.ndim != 3:
        raise ValueError(f"Expected 3D index tensor (E, N, K_vec), got {tuple(idx.shape)}")
    return idx.transpose(1, 2).contiguous().to(dtype=torch.uint8)


def rvq_lut_moe_gemv_ref(
    x: torch.Tensor,               # (K,) or (1, K)
    expert_ids: torch.Tensor,      # (K_act,) int64/int32
    w_base: torch.Tensor,          # (N, K) fp16/bf16
    idx1_col: torch.Tensor,        # (E, K_vec, N) uint8
    C1: torch.Tensor,              # (256, 4) fp16
    scales: torch.Tensor,          # (E, N) fp16
    num_stages: int = 2,
    idx2_col: Optional[torch.Tensor] = None,
    C2: Optional[torch.Tensor] = None,
    idx3_col: Optional[torch.Tensor] = None,
    C3: Optional[torch.Tensor] = None,
    scale3: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact PyTorch reference using the Precomputed-LUT inner-product identity.

    Returns tensor of shape (K_act, N) in x.dtype.
    """
    x_1d = x.reshape(-1)
    K = x_1d.shape[0]
    K_vec = K // 4
    N = w_base.shape[0]
    x_vec = x_1d.float().view(K_vec, 4)

    # Shared centroid contribution (computed ONCE for all K_act experts)
    y_base = F.linear(x_1d.float(), w_base.float())  # (N,)

    # Precompute tiny (K_vec, 256) dot-product tables
    T1 = x_vec @ C1.float().t()  # (K_vec, 256)
    T2 = (x_vec @ C2.float().t()) if (num_stages >= 2 and C2 is not None) else None
    T3 = (x_vec @ C3.float().t()) if (num_stages >= 3 and C3 is not None) else None

    kv_arange = torch.arange(K_vec, device=x.device).unsqueeze(1)  # (K_vec, 1)
    outputs = []
    for e_id in expert_ids.tolist():
        i1 = idx1_col[e_id].long()  # (K_vec, N)
        acc12 = T1[kv_arange, i1].sum(dim=0)  # (N,)
        if num_stages >= 2 and idx2_col is not None and T2 is not None:
            i2 = idx2_col[e_id].long()
            acc12 = acc12 + T2[kv_arange, i2].sum(dim=0)
        y_e = y_base + scales[e_id].float() * acc12
        if num_stages >= 3 and idx3_col is not None and T3 is not None:
            i3 = idx3_col[e_id].long()
            acc3 = T3[kv_arange, i3].sum(dim=0)
            s3_e = scale3[e_id].float() if scale3 is not None else scales[e_id].float()
            y_e = y_e + s3_e * acc3
        outputs.append(y_e)

    return torch.stack(outputs, dim=0).to(dtype=x.dtype)


if HAS_TRITON:

    @triton.jit
    def _triton_rvq_lut_moe_gemv_kernel(
        # Precomputed LUT tables: (K_vec, 256) fp16/fp32
        T1_ptr,
        T2_ptr,
        T3_ptr,
        # Coalesced uint8 index planes: (E, K_vec, N)
        idx1_ptr,
        idx2_ptr,
        idx3_ptr,
        # Shared base output y_base: (N,) fp32, scales: (E, N) fp16, scale3: (E, N) fp16
        y_base_ptr,
        scales_ptr,
        scale3_ptr,
        # Active expert indices: (K_act,) int32
        expert_ids_ptr,
        # Output: (K_act, N)
        out_ptr,
        # Dimensions
        N,
        K_vec,
        # Strides for idx (E, K_vec, N)
        stride_idx_e,
        stride_idx_kv,
        stride_idx_n,
        # Strides for scales (E, N)
        stride_s_e,
        stride_s_n,
        # Strides for out (K_act, N)
        stride_o_e,
        stride_o_n,
        # Compile-time constants
        NUM_STAGES: tl.constexpr,
        HAS_SEPARATE_S3: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_KV: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_e = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        e_id = tl.load(expert_ids_ptr + pid_e).to(tl.int64)
        base_idx_off = e_id * stride_idx_e + offs_n[None, :] * stride_idx_n

        acc12 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for kv_start in range(0, K_vec, BLOCK_KV):
            offs_kv = kv_start + tl.arange(0, BLOCK_KV)
            mask_kv = offs_kv < K_vec
            mask_2d = mask_kv[:, None] & mask_n[None, :]

            idx_off = base_idx_off + offs_kv[:, None] * stride_idx_kv
            t_row_off = offs_kv[:, None] * 256

            # Stage 1 (2-bit): ALWAYS read
            i1 = tl.load(idx1_ptr + idx_off, mask=mask_2d, other=0).to(tl.int32)
            v1 = tl.load(T1_ptr + t_row_off + i1, mask=mask_2d, other=0.0).to(tl.float32)
            acc12 += tl.sum(v1, axis=0)

            # Stage 2 (+2-bit -> 4-bit): compiled out completely when NUM_STAGES == 1!
            if NUM_STAGES >= 2:
                i2 = tl.load(idx2_ptr + idx_off, mask=mask_2d, other=0).to(tl.int32)
                v2 = tl.load(T2_ptr + t_row_off + i2, mask=mask_2d, other=0.0).to(tl.float32)
                acc12 += tl.sum(v2, axis=0)

            # Stage 3 (+2-bit -> 6-bit): compiled out completely when NUM_STAGES <= 2!
            if NUM_STAGES >= 3:
                i3 = tl.load(idx3_ptr + idx_off, mask=mask_2d, other=0).to(tl.int32)
                v3 = tl.load(T3_ptr + t_row_off + i3, mask=mask_2d, other=0.0).to(tl.float32)
                acc3 += tl.sum(v3, axis=0)

        y_base = tl.load(y_base_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        s = tl.load(scales_ptr + e_id * stride_s_e + offs_n * stride_s_n, mask=mask_n, other=0.0).to(tl.float32)

        if NUM_STAGES >= 3:
            if HAS_SEPARATE_S3:
                s3 = tl.load(scale3_ptr + e_id * stride_s_e + offs_n * stride_s_n, mask=mask_n, other=0.0).to(tl.float32)
                y = y_base + s * acc12 + s3 * acc3
            else:
                y = y_base + s * (acc12 + acc3)
        else:
            y = y_base + s * acc12

        tl.store(out_ptr + pid_e * stride_o_e + offs_n * stride_o_n, y, mask=mask_n)


def rvq_lut_moe_gemv(
    x: torch.Tensor,               # (K,) or (1, K)
    expert_ids: torch.Tensor,      # (K_act,)
    w_base: torch.Tensor,          # (N, K)
    idx1_col: torch.Tensor,        # (E, K_vec, N) uint8
    C1: torch.Tensor,              # (256, 4) fp16
    scales: torch.Tensor,          # (E, N) fp16
    num_stages: int = 2,
    idx2_col: Optional[torch.Tensor] = None,
    C2: Optional[torch.Tensor] = None,
    idx3_col: Optional[torch.Tensor] = None,
    C3: Optional[torch.Tensor] = None,
    scale3: Optional[torch.Tensor] = None,
    block_n: int = 64,
    block_kv: int = 32,
) -> torch.Tensor:
    """Zero-copy Progressive RVQ-LUT MoE GEMV (dispatches to Triton on CUDA, PyTorch ref on CPU)."""
    if not (HAS_TRITON and x.is_cuda):
        return rvq_lut_moe_gemv_ref(
            x, expert_ids, w_base, idx1_col, C1, scales,
            num_stages=num_stages, idx2_col=idx2_col, C2=C2,
            idx3_col=idx3_col, C3=C3, scale3=scale3,
        )

    x_1d = x.reshape(-1)
    K = x_1d.shape[0]
    K_vec = K // 4
    N = w_base.shape[0]
    K_act = expert_ids.numel()

    # 1. Compute shared centroid base output ONCE for all active experts
    y_base = F.linear(x_1d, w_base).to(dtype=torch.float32)  # (N,)

    # 2. Precompute tiny (K_vec, 256) FP16 dot-product LUTs in < 2 microseconds
    x_vec = x_1d.to(dtype=C1.dtype).view(K_vec, 4)
    T1 = torch.matmul(x_vec, C1.t()).contiguous()  # (K_vec, 256)
    T2 = torch.matmul(x_vec, C2.t()).contiguous() if (num_stages >= 2 and C2 is not None) else T1
    T3 = torch.matmul(x_vec, C3.t()).contiguous() if (num_stages >= 3 and C3 is not None) else T1

    out = torch.empty((K_act, N), device=x.device, dtype=x.dtype)
    exp_i32 = expert_ids.to(dtype=torch.int32).contiguous()

    grid = (triton.cdiv(N, block_n), K_act)
    _triton_rvq_lut_moe_gemv_kernel[grid](
        T1, T2, T3,
        idx1_col,
        idx2_col if idx2_col is not None else idx1_col,
        idx3_col if idx3_col is not None else idx1_col,
        y_base,
        scales,
        scale3 if scale3 is not None else scales,
        exp_i32,
        out,
        N, K_vec,
        idx1_col.stride(0), idx1_col.stride(1), idx1_col.stride(2),
        scales.stride(0), scales.stride(1),
        out.stride(0), out.stride(1),
        NUM_STAGES=num_stages,
        HAS_SEPARATE_S3=(scale3 is not None),
        BLOCK_N=block_n,
        BLOCK_KV=block_kv,
        num_warps=4,
    )
    return out


if HAS_TRITON:

    @triton.jit
    def _triton_rvq_lut_moe_batched_x_gemv_kernel(
        # Precomputed LUT tables per active expert: (K_act, K_vec, 256)
        T1_ptr,
        T2_ptr,
        # Coalesced uint8 index planes: (E, K_vec, N)
        idx1_ptr,
        idx2_ptr,
        # Per-expert base output y_base: (K_act, N) fp32, scales: (E, N) fp16
        y_base_ptr,
        scales_ptr,
        expert_ids_ptr,
        out_ptr,
        N,
        K_vec,
        stride_t_e,
        stride_t_kv,
        stride_idx_e,
        stride_idx_kv,
        stride_idx_n,
        stride_yb_e,
        stride_yb_n,
        stride_s_e,
        stride_s_n,
        stride_o_e,
        stride_o_n,
        NUM_STAGES: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_KV: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_e = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        e_id = tl.load(expert_ids_ptr + pid_e).to(tl.int64)
        base_idx_off = e_id * stride_idx_e + offs_n[None, :] * stride_idx_n
        base_t_off = pid_e * stride_t_e

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for kv_start in range(0, K_vec, BLOCK_KV):
            offs_kv = kv_start + tl.arange(0, BLOCK_KV)
            mask_kv = offs_kv < K_vec
            mask_2d = mask_kv[:, None] & mask_n[None, :]

            idx_off = base_idx_off + offs_kv[:, None] * stride_idx_kv
            t_row_off = base_t_off + offs_kv[:, None] * stride_t_kv

            i1 = tl.load(idx1_ptr + idx_off, mask=mask_2d, other=0).to(tl.int32)
            v1 = tl.load(T1_ptr + t_row_off + i1, mask=mask_2d, other=0.0).to(tl.float32)
            acc += tl.sum(v1, axis=0)

            if NUM_STAGES >= 2:
                i2 = tl.load(idx2_ptr + idx_off, mask=mask_2d, other=0).to(tl.int32)
                v2 = tl.load(T2_ptr + t_row_off + i2, mask=mask_2d, other=0.0).to(tl.float32)
                acc += tl.sum(v2, axis=0)

        y_base = tl.load(y_base_ptr + pid_e * stride_yb_e + offs_n * stride_yb_n, mask=mask_n, other=0.0).to(tl.float32)
        s = tl.load(scales_ptr + e_id * stride_s_e + offs_n * stride_s_n, mask=mask_n, other=0.0).to(tl.float32)
        y = y_base + s * acc
        tl.store(out_ptr + pid_e * stride_o_e + offs_n * stride_o_n, y, mask=mask_n)


def rvq_lut_moe_batched_x_gemv(
    x_per_expert: torch.Tensor,    # (K_act, K)
    expert_ids: torch.Tensor,      # (K_act,)
    w_base: torch.Tensor,          # (N, K)
    idx1_col: torch.Tensor,        # (E, K_vec, N) uint8
    C1: torch.Tensor,              # (256, 4) fp16
    scales: torch.Tensor,          # (E, N) fp16
    num_stages: int = 2,
    idx2_col: Optional[torch.Tensor] = None,
    C2: Optional[torch.Tensor] = None,
    block_n: int = 64,
    block_kv: int = 32,
) -> torch.Tensor:
    """Single-launch Triton GEMV where each active expert has its own input vector (e.g., MoE down_proj)."""
    if not (HAS_TRITON and x_per_expert.is_cuda):
        outs = []
        for k_i in range(x_per_expert.shape[0]):
            outs.append(
                rvq_lut_moe_gemv_ref(
                    x_per_expert[k_i], expert_ids[k_i : k_i + 1], w_base, idx1_col, C1, scales,
                    num_stages=num_stages, idx2_col=idx2_col, C2=C2,
                )[0]
            )
        return torch.stack(outs, dim=0)

    K_act, K = x_per_expert.shape
    K_vec = K // 4
    N = w_base.shape[0]
    y_base = F.linear(x_per_expert, w_base).to(dtype=torch.float32).contiguous()  # (K_act, N)
    x_vec = x_per_expert.to(dtype=C1.dtype).view(K_act, K_vec, 4)
    T1 = torch.matmul(x_vec, C1.t()).contiguous()  # (K_act, K_vec, 256)
    T2 = torch.matmul(x_vec, C2.t()).contiguous() if (num_stages >= 2 and C2 is not None) else T1

    out = torch.empty((K_act, N), device=x_per_expert.device, dtype=x_per_expert.dtype)
    exp_i32 = expert_ids.to(dtype=torch.int32).contiguous()
    grid = (triton.cdiv(N, block_n), K_act)
    _triton_rvq_lut_moe_batched_x_gemv_kernel[grid](
        T1, T2,
        idx1_col,
        idx2_col if idx2_col is not None else idx1_col,
        y_base, scales, exp_i32, out,
        N, K_vec,
        T1.stride(0), T1.stride(1),
        idx1_col.stride(0), idx1_col.stride(1), idx1_col.stride(2),
        y_base.stride(0), y_base.stride(1),
        scales.stride(0), scales.stride(1),
        out.stride(0), out.stride(1),
        NUM_STAGES=num_stages,
        BLOCK_N=block_n,
        BLOCK_KV=block_kv,
        num_warps=4,
    )
    return out
