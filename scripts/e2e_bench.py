"""端到端基准：transformers + 我们的 W4A16 kernel，对比 fp16。

用法（在 GPU 节点上）：
    python scripts/e2e_bench.py --model Qwen/Qwen3-0.6B
    python scripts/e2e_bench.py --model Qwen/Qwen3-0.6B --mode w4a16
    python scripts/e2e_bench.py --model Qwen/Qwen3-0.6B --new-tokens 128

做什么：
    1. 用 transformers 加载模型（bf16）
    2. w4a16 模式下：把 q/k/v/o/gate/up/down 七个 Linear 换成本项目的 kernel 实现
    3. 测 prefill 延迟、逐 token 延迟（TPOT）、生成吞吐、峰值显存
    4. fp16 与 w4a16 都跑一遍，打印对比表

为什么不接 SGLang：
    实验机 torch 版本（2.8/2.5）与 sglang 0.5.23 要求（2.14.1 + CUDA 13）不兼容，
    为了先拿到端到端数据，用最小链路验证 kernel 的真实收益。
"""
from __future__ import annotations

import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from w4a16.kernel_v2 import w4a16_gemv_v2
from w4a16.kernel_v3 import w4a16_gemv_v3
from w4a16.quantize import quantize_sym

TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj",
                   "gate_proj", "up_proj", "down_proj")


class W4A16Linear(torch.nn.Module):
    """用本项目 kernel 替换 nn.Linear。"""

    def __init__(self, base: torch.nn.Linear) -> None:
        super().__init__()
        w = base.weight.data
        qw, sc = quantize_sym(w)                 # [K, N/8] int32, [K/128, N] bf16
        self.register_buffer("qweight", qw.contiguous())
        self.register_buffer("scales", sc.contiguous())
        self.out_features = int(w.shape[0])
        self.bias = base.bias
        self._warned = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        x2 = x.reshape(-1, orig[-1])
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        M = x2.shape[0]

        if M <= 1:
            y = w4a16_gemv_v2(x2, self.qweight, self.scales,
                              split=8, block_k=64, block_nb=32, mode="reshape")
        else:
            y = w4a16_gemv_v3(x2, self.qweight, self.scales,
                              block_k=128, block_n=128, m_tile=32)

        y = y[:, : self.out_features].to(x.dtype)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*orig[:-1], self.out_features)


def replace_linears(model: torch.nn.Module) -> int:
    n = 0
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, torch.nn.Linear):
            continue
        if name.split(".")[-1] not in TARGET_SUFFIXES:
            continue
        if mod.weight.dim() != 2:
            continue

        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        new_mod = W4A16Linear(mod).to(mod.weight.device)
        setattr(parent, child, new_mod)
        n += 1
    return n


def build(model_id: str, mode: str) -> torch.nn.Module:
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="cuda",
        low_cpu_mem_usage=True,
    )
    model.eval()
    if mode == "w4a16":
        n = replace_linears(model)
        print(f"      替换了 {n} 个 Linear")
    return model


def bench(model, tokenizer, prompt_len: int, new_tokens: int) -> dict:
    text = "The quick brown fox jumps over the lazy dog. " * 40
    ids = tokenizer(text, return_tensors="pt").input_ids[:, :prompt_len].cuda()

    gen_kwargs = dict(max_new_tokens=new_tokens, do_sample=False, use_cache=True,
                      pad_token_id=tokenizer.eos_token_id)

    with torch.no_grad():
        model(ids, use_cache=True)                  # warmup
        model.generate(ids, **gen_kwargs)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # prefill
    t0 = time.perf_counter()
    with torch.no_grad():
        model(ids, use_cache=True)
    torch.cuda.synchronize()
    t_prefill = time.perf_counter() - t0

    # 生成
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(ids, **gen_kwargs)
    torch.cuda.synchronize()
    t_gen = time.perf_counter() - t0

    peak_mem = torch.cuda.max_memory_allocated() / 1e9
    n_out = out.shape[1] - ids.shape[1]

    return dict(
        prefill_ms=t_prefill * 1000,
        gen_ms=t_gen * 1000,
        tpot_ms=t_gen / max(n_out, 1) * 1000,
        tok_s=n_out / t_gen,
        peak_gb=peak_mem,
        n_out=n_out,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--mode", choices=["fp16", "w4a16", "both"], default="both")
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--new-tokens", type=int, default=64)
    args = ap.parse_args()

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"torch: {torch.__version__}  transformers: {__import__('transformers').__version__}")
    print(f"模型: {args.model}  prompt_len={args.prompt_len}  new_tokens={args.new_tokens}\n")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    modes = ["fp16", "w4a16"] if args.mode == "both" else [args.mode]

    results = {}
    for mode in modes:
        print(f"[{mode}] 加载模型中 ...")
        model = build(args.model, mode)
        r = bench(model, tokenizer, args.prompt_len, args.new_tokens)
        results[mode] = r
        print(f"      prefill {r['prefill_ms']:.1f} ms | TPOT {r['tpot_ms']:.2f} ms | "
              f"{r['tok_s']:.1f} tok/s | 峰值显存 {r['peak_gb']:.2f} GB\n")
        del model
        torch.cuda.empty_cache()

    print("=" * 72)
    print(f"{'mode':>8} {'prefill(ms)':>12} {'TPOT(ms)':>10} {'tok/s':>9} {'mem(GB)':>9}")
    for mode, r in results.items():
        print(f"{mode:>8} {r['prefill_ms']:>12.1f} {r['tpot_ms']:>10.2f} "
              f"{r['tok_s']:>9.1f} {r['peak_gb']:>9.2f}")

    if len(results) == 2:
        a, b = results["fp16"], results["w4a16"]
        print("-" * 72)
        print(f"TPOT 加速: {a['tpot_ms'] / b['tpot_ms']:.2f}x   "
              f"吞吐加速: {b['tok_s'] / a['tok_s']:.2f}x   "
              f"显存: {a['peak_gb']:.2f} -> {b['peak_gb']:.2f} GB")


if __name__ == "__main__":
    main()