"""把 w4a16 量化方法打进 SGLang 源码树（幂等，可重复执行）。

用法：
    python sglang_patch/apply_patch.py --sglang /root/sglang

做三件事：
    1. 复制 w4a16.py 到 <sglang>/python/sglang/srt/layers/quantization/
    2. 在 BASE_QUANTIZATION_METHODS 列表里加 "w4a16"
    3. 在 get_quantization_config 里加 W4A16Config 分支

重复执行安全：已打过的补丁会跳过。
失败时给出明确提示，不会写出半成品文件。
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path


def find_quant_dir(root: Path) -> Path:
    candidates = [
        root / "python" / "sglang" / "srt" / "layers" / "quantization",
        root / "sglang" / "srt" / "layers" / "quantization",
    ]
    for c in candidates:
        if c.is_dir():
            return c
    sys.exit(
        f"找不到 quantization 目录。\n"
        f"  --sglang 应指向 SGLang 仓库根目录（含 python/ 或 sglang/）\n"
        f"  当前值: {root}\n"
        f"  已尝试: {[str(c) for c in candidates]}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sglang", required=True, help="SGLang 仓库根目录")
    args = ap.parse_args()

    root = Path(args.sglang).resolve()
    qdir = find_quant_dir(root)
    print(f"quantization 目录: {qdir}")

    # ---------- 1) 复制实现文件 ----------
    src = Path(__file__).resolve().parent / "w4a16.py"
    if not src.is_file():
        sys.exit(f"找不到 {src}，请把 w4a16.py 放在 apply_patch.py 旁边")
    shutil.copy2(src, qdir / "w4a16.py")
    print("[1/3] 已复制 w4a16.py")

    init = qdir / "__init__.py"
    if not init.is_file():
        sys.exit(f"找不到 {init}")
    text = init.read_text(encoding="utf-8")
    original = text

    # ---------- 2) 注册方法名 ----------
    if re.search(r'["\']w4a16["\']', text):
        print("[2/3] 方法名已存在，跳过")
    else:
        m = re.search(r"BASE_QUANTIZATION_METHODS\s*(?::[^=]+)?=\s*\[", text)
        if not m:
            print("[2/3] ⚠ 找不到 BASE_QUANTIZATION_METHODS，需手动在列表里加 \"w4a16\",")
        else:
            text = text[: m.end()] + '\n    "w4a16",' + text[m.end():]
            print("[2/3] 已加入 BASE_QUANTIZATION_METHODS")

    # ---------- 3) 注册配置类 ----------
    if "W4A16Config()" in text:
        print("[3/3] 配置分支已存在，跳过")
    else:
        branch_body = (
            'if quantization == "w4a16":\n'
            '    from sglang.srt.layers.quantization.w4a16 import W4A16Config\n'
            "    return W4A16Config()\n"
        )
        m = re.search(r'^([ \t]*)if quantization == ["\']awq["\']', text, re.M)
        if m:
            indent = m.group(1)
            branch = "".join(indent + line + "\n" for line in branch_body.splitlines())
            text = text[: m.start()] + branch + text[m.start():]
            print("[3/3] 已插入配置分支（插在 awq 分支之前）")
        else:
            m2 = re.search(r"def get_quantization_config\([^)]*\)[^:\n]*:\n", text)
            if not m2:
                print("[3/3] ⚠ 找不到 get_quantization_config，需手动加分支")
            else:
                indent = "    "
                branch = "".join(indent + line + "\n" for line in branch_body.splitlines())
                text = text[: m2.end()] + branch + text[m2.end():]
                print("[3/3] 已插入配置分支（插在函数开头，找不到 awq 分支时的兜底）")

    if text != original:
        shutil.copy2(init, init.with_suffix(".py.bak"))
        init.write_text(text, encoding="utf-8")
        print(f"      原文件已备份: {init.with_suffix('.py.bak')}")
    else:
        print("      文件无变化")

    print("\n完成。验证：")
    print(f"  cd {root}/python && python -c \"from sglang.srt.layers.quantization "
          f"import get_quantization_config as g; print(type(g('w4a16')).__name__)\"")
    print("\n如需回滚：")
    print(f"  cp {init.with_suffix('.py.bak')} {init} && rm {qdir / 'w4a16.py'}")


if __name__ == "__main__":
    main()
