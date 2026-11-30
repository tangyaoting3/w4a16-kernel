"""SGLang 接入层：W4A16 量化方法（对称 4bit 权重 / 16bit 激活）。

放置位置：python/sglang/srt/layers/quantization/w4a16.py

本文件按 SGLang main（scheme 重构后）的接口编写：
    LinearMethodBase.create_weights(
        self, layer, input_size_per_partition, output_partition_sizes,
        input_size, output_size, params_dtype, **extra_weight_attrs)
    LinearMethodBase.apply(self, layer, x, bias=None) -> torch.Tensor

设计要点
--------
- 只做 Linear（dense），不碰 MoE / attention
- 按 M 分派 kernel：M=1 走寄存器 GEMV（v2），M>=2 走 tensor core（v3）
- 权重格式见 w4a16-kernel 仓库的 docs/format.md
"""
from __future__ import annotations

from typing import List, Optional

import torch
from torch.nn import Parameter

from sglang.srt.layers.quantization.base_config import (
    LinearMethodBase,
    QuantizationConfig,
)

try:
    from sglang.srt.layers.parameter import set_weight_attrs
except ImportError:  # 不同版本路径不同
    from sglang.srt.utils import set_weight_attrs  # type: ignore


def _w4a16_forward(x: torch.Tensor, qweight: torch.Tensor,
                   scales: torch.Tensor, out_features: int) -> torch.Tensor:
    """按 M 分派 kernel，返回 [M, N] float32。"""
    from w4a16.kernel_v2 import w4a16_gemv_v2
    from w4a16.kernel_v3 import w4a16_gemv_v3

    M = x.shape[0]
    if M <= 1:
        y = w4a16_gemv_v2(x, qweight, scales, split=8, block_k=64,
                          block_nb=32, mode="reshape")
    else:
        y = w4a16_gemv_v3(x, qweight, scales, block_k=128, block_n=128,
                          m_tile=32)
    return y[:, :out_features]


class W4A16Config(QuantizationConfig):
    """对称 4bit 权重量化（无 zero-point）。"""

    def __init__(self, group_size: int = 128, pack_factor: int = 8) -> None:
        super().__init__()
        self.group_size = group_size
        self.pack_factor = pack_factor

    def __repr__(self) -> str:
        return f"W4A16Config(group_size={self.group_size})"

    def get_name(self) -> str:
        return "w4a16"

    def get_supported_act_dtypes(self) -> List[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    @classmethod
    def get_config_filenames(cls) -> List[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> "W4A16Config":
        qc = config.get("quantization_config", {}) or {}
        return cls(
            group_size=int(qc.get("group_size", 128)),
            pack_factor=int(qc.get("pack_factor", 8)),
        )

    def get_quant_method(self, layer, prefix: str = ""):
        from sglang.srt.layers.linear import LinearBase

        if isinstance(layer, LinearBase):
            return W4A16LinearMethod(self)
        return None


class W4A16LinearMethod(LinearMethodBase):
    def __init__(self, quant_config: W4A16Config) -> None:
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        G = self.quant_config.group_size
        PACK = self.quant_config.pack_factor
        K = input_size_per_partition
        N = sum(output_partition_sizes)

        assert K % G == 0, f"K={K} 必须能被 group_size={G} 整除"
        assert N % PACK == 0, f"N={N} 必须能被 pack_factor={PACK} 整除"

        qweight = Parameter(
            torch.empty((K, N // PACK), dtype=torch.int32),
            requires_grad=False,
        )
        layer.register_parameter("qweight", qweight)
        set_weight_attrs(qweight, {**extra_weight_attrs,
                                   "input_dim": 0, "output_dim": 1})

        scales = Parameter(
            torch.empty((K // G, N), dtype=params_dtype),
            requires_grad=False,
        )
        layer.register_parameter("scales", scales)
        set_weight_attrs(scales, {**extra_weight_attrs,
                                  "input_dim": 0, "output_dim": 1})

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """本方案不需要重排权重，保留为 no-op（框架可能调用它）。"""
        return None

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        N = layer.qweight.shape[1] * self.quant_config.pack_factor

        # 有些路径会给 3D 输入 [B, S, K]
        if x.dim() == 3:
            x = x.reshape(-1, x.shape[-1])

        out = _w4a16_forward(x, layer.qweight, layer.scales, N)

        if bias is not None:
            out = out + bias

        return out.to(x.dtype)