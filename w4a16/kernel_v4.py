"""v4: 融合 dequant 的 GEMM（prefill 路径）。

相比 v3 的「先反量化成 fp16 权重、再交给 GEMM」：
    - 反量化后的值**只存在于寄存器**，不落 SMEM 也不落显存
    - 省掉 K*N*2 字节的反量化权重写入 + 读回（每层约 12MB）
    - 代价：B tile 的 dequant 在 M/BM 个 tile 中被重复 (M/BM) 次

布局约定（与 quantize.py 一致）：
    qweight : [K, N/8] int32，nibble i (bit 4i) = 输出通道 8*nb + i
    scales  : [K/G, N]，G = 128
    x       : [M, K]           ->  out: [M, N]

关键代数变换：
    out[m, n] = sum_k x[m,k] * q[k,n] * s[g(k), n]
              = sum_g s[g, n] * ( sum_{k in g} x[m,k] * q[k,n] )
    所以 scale 可以在 **每个 K-group 求和之后** 再乘一次，
    不必乘进 [G, N] 的反量化矩阵——省乘法也省寄存器。

列序处理：
    一个 int32 里 8 个 nibble 对应 8 个**相邻但步长为 8 的逻辑列**：
        nibble i -> 通道 8*t + i  (t = word 索引)
    所以按 i 拆成 8 个累加器（每个 [BM, BN/8]），最后 8 次 strided store 写出。
    这样避免在 Triton 里做 interleave/reshape（对非连续张量支持不稳），
    也避免 8 倍冗余的全局加载。
"""
from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _w4a16_gemm_fused_kernel(
    x_ptr, qw_ptr, s_ptr, out_ptr, b_ptr,
    M, K, N,
    stride_xm, stride_xk,
    stride_qk, stride_qn,
    stride_sk, stride_sn,
    stride_om, stride_on,
    HAS_BIAS: tl.constexpr,
    G: tl.constexpr,
    PACK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    BN8: tl.constexpr = BLOCK_N // PACK
    nb0 = pid_n * BN8

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_nb = nb0 + tl.arange(0, BN8)
    offs_k = tl.arange(0, G)

    acc0 = tl.zeros((BLOCK_M, BN8), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, BN8), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, BN8), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_M, BN8), dtype=tl.float32)
    acc4 = tl.zeros((BLOCK_M, BN8), dtype=tl.float32)
    acc5 = tl.zeros((BLOCK_M, BN8), dtype=tl.float32)
    acc6 = tl.zeros((BLOCK_M, BN8), dtype=tl.float32)
    acc7 = tl.zeros((BLOCK_M, BN8), dtype=tl.float32)

    m_mask = offs_m < M
    nb_mask = offs_nb < (N // PACK)

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    qw_ptrs = qw_ptr + offs_k[:, None] * stride_qk + offs_nb[None, :] * stride_qn

    # 该 tile 各 nibble 对应的逻辑列：cols_i = 8*nb + i
    base_cols = nb0 * PACK + tl.arange(0, BN8) * PACK
    col_mask = (base_cols + PACK - 1) < N

    for g in range(0, K // G):
        k_off = g * G
        kmask = (k_off + offs_k) < K

        x_t = tl.load(
            x_ptrs,
            mask=m_mask[:, None] & kmask[None, :],
            other=0.0,
        )
        w = tl.load(
            qw_ptrs,
            mask=kmask[:, None] & nb_mask[None, :],
            other=0,
        )

        s_base = s_ptr + g * stride_sk
        s0 = tl.load(s_base + (base_cols + 0) * stride_sn, mask=col_mask, other=0.0)
        s1 = tl.load(s_base + (base_cols + 1) * stride_sn, mask=col_mask, other=0.0)
        s2 = tl.load(s_base + (base_cols + 2) * stride_sn, mask=col_mask, other=0.0)
        s3 = tl.load(s_base + (base_cols + 3) * stride_sn, mask=col_mask, other=0.0)
        s4 = tl.load(s_base + (base_cols + 4) * stride_sn, mask=col_mask, other=0.0)
        s5 = tl.load(s_base + (base_cols + 5) * stride_sn, mask=col_mask, other=0.0)
        s6 = tl.load(s_base + (base_cols + 6) * stride_sn, mask=col_mask, other=0.0)
        s7 = tl.load(s_base + (base_cols + 7) * stride_sn, mask=col_mask, other=0.0)

        q0 = tl.where(((w >> 0) & 0xF) >= 8, ((w >> 0) & 0xF) - 16, ((w >> 0) & 0xF))
        q1 = tl.where(((w >> 4) & 0xF) >= 8, ((w >> 4) & 0xF) - 16, ((w >> 4) & 0xF))
        q2 = tl.where(((w >> 8) & 0xF) >= 8, ((w >> 8) & 0xF) - 16, ((w >> 8) & 0xF))
        q3 = tl.where(((w >> 12) & 0xF) >= 8, ((w >> 12) & 0xF) - 16, ((w >> 12) & 0xF))
        q4 = tl.where(((w >> 16) & 0xF) >= 8, ((w >> 16) & 0xF) - 16, ((w >> 16) & 0xF))
        q5 = tl.where(((w >> 20) & 0xF) >= 8, ((w >> 20) & 0xF) - 16, ((w >> 20) & 0xF))
        q6 = tl.where(((w >> 24) & 0xF) >= 8, ((w >> 24) & 0xF) - 16, ((w >> 24) & 0xF))
        q7 = tl.where(((w >> 28) & 0xF) >= 8, ((w >> 28) & 0xF) - 16, ((w >> 28) & 0xF))

        acc0 += tl.dot(x_t, q0.to(x_t.dtype)) * s0[None, :]
        acc1 += tl.dot(x_t, q1.to(x_t.dtype)) * s1[None, :]
        acc2 += tl.dot(x_t, q2.to(x_t.dtype)) * s2[None, :]
        acc3 += tl.dot(x_t, q3.to(x_t.dtype)) * s3[None, :]
        acc4 += tl.dot(x_t, q4.to(x_t.dtype)) * s4[None, :]
        acc5 += tl.dot(x_t, q5.to(x_t.dtype)) * s5[None, :]
        acc6 += tl.dot(x_t, q6.to(x_t.dtype)) * s6[None, :]
        acc7 += tl.dot(x_t, q7.to(x_t.dtype)) * s7[None, :]

        x_ptrs += G * stride_xk
        qw_ptrs += G * stride_qk

    out_base = out_ptr + offs_m[:, None] * stride_om

    c0 = base_cols + 0
    o0 = acc0
    if HAS_BIAS:
        o0 = o0 + tl.load(b_ptr + c0, mask=col_mask, other=0.0)[None, :]
    tl.store(out_base + c0[None, :] * stride_on, o0,
             mask=m_mask[:, None] & (c0 < N)[None, :])

    c1 = base_cols + 1
    o1 = acc1
    if HAS_BIAS:
        o1 = o1 + tl.load(b_ptr + c1, mask=col_mask, other=0.0)[None, :]
    tl.store(out_base + c1[None, :] * stride_on, o1,
             mask=m_mask[:, None] & (c1 < N)[None, :])

    c2 = base_cols + 2
    o2 = acc2
    if HAS_BIAS:
        o2 = o2 + tl.load(b_ptr + c2, mask=col_mask, other=0.0)[None, :]
    tl.store(out_base + c2[None, :] * stride_on, o2,
             mask=m_mask[:, None] & (c2 < N)[None, :])

    c3 = base_cols + 3
    o3 = acc3
    if HAS_BIAS:
        o3 = o3 + tl.load(b_ptr + c3, mask=col_mask, other=0.0)[None, :]
    tl.store(out_base + c3[None, :] * stride_on, o3,
             mask=m_mask[:, None] & (c3 < N)[None, :])

    c4 = base_cols + 4
    o4 = acc4
    if HAS_BIAS:
        o4 = o4 + tl.load(b_ptr + c4, mask=col_mask, other=0.0)[None, :]
    tl.store(out_base + c4[None, :] * stride_on, o4,
             mask=m_mask[:, None] & (c4 < N)[None, :])

    c5 = base_cols + 5
    o5 = acc5
    if HAS_BIAS:
        o5 = o5 + tl.load(b_ptr + c5, mask=col_mask, other=0.0)[None, :]
    tl.store(out_base + c5[None, :] * stride_on, o5,
             mask=m_mask[:, None] & (c5 < N)[None, :])

    c6 = base_cols + 6
    o6 = acc6
    if HAS_BIAS:
        o6 = o6 + tl.load(b_ptr + c6, mask=col_mask, other=0.0)[None, :]
    tl.store(out_base + c6[None, :] * stride_on, o6,
             mask=m_mask[:, None] & (c6 < N)[None, :])

    c7 = base_cols + 7
    o7 = acc7
    if HAS_BIAS:
        o7 = o7 + tl.load(b_ptr + c7, mask=col_mask, other=0.0)[None, :]
    tl.store(out_base + c7[None, :] * stride_on, o7,
             mask=m_mask[:, None] & (c7 < N)[None, :])


def w4a16_gemm_v4(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    group_size: int = 128,
    block_m: int = 32,
    block_n: int = 128,
) -> torch.Tensor:
    """y = x @ dequant(qweight, scales).T，反量化融合在 GEMM 内部。

    x: [M, K] fp16/bf16，建议 M >= 16（更小走 v2 GEMV）
    qweight: [K, N/8] int32
    scales:  [K/G, N] fp16/bf16
    """
    assert x.dim() == 2, f"x 必须是 2D，实际 {tuple(x.shape)}"
    M, K = x.shape
    PACK = 8
    N = qweight.shape[1] * PACK
    G = group_size

    assert qweight.shape[0] == K, f"qweight K={qweight.shape[0]} != x K={K}"
    assert scales.shape == (K // G, N), f"scales {tuple(scales.shape)} != {(K // G, N)}"
    assert block_n % PACK == 0 and (block_n // PACK) >= 16, "block_n 必须 >= 128"

    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(N, block_n), triton.cdiv(M, block_m))

    _w4a16_gemm_fused_kernel[grid](
        x, qweight, scales, out, bias if bias is not None else x,
        M, K, N,
        x.stride(0), x.stride(1),
        qweight.stride(0), qweight.stride(1),
        scales.stride(0), scales.stride(1),
        out.stride(0), out.stride(1),
        HAS_BIAS=bias is not None,
        G=G, PACK=PACK,
        BLOCK_M=block_m, BLOCK_N=block_n,
    )
    return out