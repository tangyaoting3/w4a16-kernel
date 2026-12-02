"""v4 融合 GEMM 的正确性 + 性能验证。

用法（在 5090 上）：
    PYTHONPATH=/root/w4a16-kernel python scripts/bench_v4.py
"""
import sys

import torch
import triton

from w4a16.quantize import quantize_sym, dequant_ref
from w4a16.kernel_v4 import w4a16_gemm_v4


def two_stage(x, qw, s):
    """当前 v3 使用的路径：反量化落地 + cuBLAS。"""
    w = dequant_ref(qw, s).to(x.dtype)
    return torch.nn.functional.linear(x, w)


def main():
    torch.manual_seed(0)
    dev = "cuda"
    dtype = torch.float16
    print(f"GPU: {torch.cuda.get_device_name(0)}  dtype={dtype}")

    # ---------- 正确性 ----------
    print("\n=== 正确性 ===")
    ok = True
    for K, N in [(1024, 3072), (1024, 2048), (3072, 1024), (1024, 1024)]:
        for M in [16, 32, 64, 128]:
            w = torch.randn(N, K, device=dev, dtype=dtype) * 0.02
            qw, s = quantize_sym(w)
            x = torch.randn(M, K, device=dev, dtype=dtype)

            ref = two_stage(x, qw, s)
            got = w4a16_gemm_v4(x, qw, s)

            err = (got.float() - ref.float()).abs().max().item()
            rel = err / ref.float().abs().max().item()
            flag = "ok" if rel < 2e-2 else "FAIL"
            if flag == "FAIL":
                ok = False
            print(f"  K={K:5d} N={N:5d} M={M:4d}  max_err={err:.3e}  rel={rel:.2e}  {flag}")

    if not ok:
        print("\n[!] 有形状不通过，先别测性能")
        sys.exit(1)

    # ---------- 性能 ----------
    print("\n=== 性能（单层，us） ===")
    header = f"{'K':>6} {'N':>6} {'M':>5} {'two-stage':>12} {'v4 fused':>12} {'加速':>8}"
    print(header)
    print("-" * len(header))

    for K, N in [(1024, 3072), (1024, 2048), (3072, 1024)]:
        w = torch.randn(N, K, device=dev, dtype=dtype) * 0.02
        qw, s = quantize_sym(w)
        for M in [16, 32, 64, 128, 256]:
            x = torch.randn(M, K, device=dev, dtype=dtype)
            t1 = triton.testing.do_bench(lambda: two_stage(x, qw, s),
                                         warmup=25, rep=100, return_mode="median")
            t2 = triton.testing.do_bench(lambda: w4a16_gemm_v4(x, qw, s),
                                         warmup=25, rep=100, return_mode="median")
            print(f"{K:6d} {N:6d} {M:5d} {t1*1000:11.1f}us {t2*1000:11.1f}us "
                  f"{t1/t2:7.2f}x")

    # ---------- 全模型估算 ----------
    print("\n=== 全模型估算（Qwen3-0.6B: 196 层，平均 N=2304 K=1792，M=128） ===")
    K, N, M = 1792, 2304, 128
    w = torch.randn(N, K, device=dev, dtype=dtype) * 0.02
    qw, s = quantize_sym(w)
    x = torch.randn(M, K, device=dev, dtype=dtype)
    t1 = triton.testing.do_bench(lambda: two_stage(x, qw, s), warmup=25, rep=100,
                                 return_mode="median")
    t2 = triton.testing.do_bench(lambda: w4a16_gemm_v4(x, qw, s), warmup=25, rep=100,
                                 return_mode="median")
    print(f"  单层: two-stage {t1*1000:.1f}us -> v4 {t2*1000:.1f}us")
    print(f"  196 层: {t1*196*1000:.0f}ms -> {t2*196*1000:.0f}ms")


if __name__ == "__main__":
    main()