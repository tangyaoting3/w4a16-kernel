"""SGLang 接入层：W4A16 量化方法（对称 4bit 权重 / 16bit 激活）。

放置位置：<site-packages>/sglang/srt/layers/quantization/w4a16.py

结构完全复刻同版本的 AWQ（awq/awq.py + awq/schemes/awq_linear.py）：

    W4A16Config.get_quant_method()  →  设置 layer.scheme，返回 W4A16LinearMethod
    W4A16LinearMethod               →  三层转发给 layer.scheme（create/process/apply）
    W4A16LinearScheme               →  真正注册参数、调用 kernel

关键点（之前失败的根因）：
    1. qweight 必须用 PackedvLLMParameter(packed_dim=1, packed_factor=8)，
       这样 linear.py 的 weight_loader 才会调用 adjust_shard_indexes_for_packing，
       把 fused QKV/gate_up 的 shard_size 按 8 折分。
    2. scales 必须用 GroupQuantScaleParameter（不是普通 Parameter）。
    3. layer.scheme 必须在 get_quant_method 里挂上，否则 create_weights 取不到。
"""
from __future__ import annotations

from typing import List, Optional

import torch

from sglang.srt.layers.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)
from sglang.srt.layers.quantization.base_config import (
    LinearMethodBase,
    QuantizationConfig,
)
from sglang.srt.layers.quantization.base_scheme import BaseLinearScheme


def _w4a16_forward(x: torch.Tensor, qweight: torch.Tensor,
                   scales: torch.Tensor, out_features: int) -> torch.Tensor:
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


class W4A16LinearScheme(BaseLinearScheme):
    """真正干活的一层：注册参数 + 前向调 kernel。"""

    # 防御：某些版本的 linear.py 会读这个属性
    requires_weight_loader_v2 = False

    def __init__(self, quant_config: "W4A16Config") -> None:
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        params_dtype: torch.dtype,
        weight_loader,
        **kwargs,
    ):
        G = self.quant_config.group_size
        PACK = self.quant_config.pack_factor

        if input_size_per_partition % G != 0:
            raise ValueError(
                f"input_size={input_size_per_partition} 必须能被 group_size={G} 整除"
            )

        output_size_per_partition = sum(output_partition_sizes)
        if output_size_per_partition % PACK != 0:
            raise ValueError(
                f"output_size={output_size_per_partition} 必须能被 pack_factor={PACK} 整除"
            )

        qweight = PackedvLLMParameter(
            data=torch.empty(
                input_size_per_partition,
                output_size_per_partition // PACK,
                dtype=torch.int32,
            ),
            input_dim=0,
            output_dim=1,
            packed_dim=1,
            packed_factor=PACK,
            weight_loader=weight_loader,
        )

        scales = GroupQuantScaleParameter(
            data=torch.empty(
                input_size_per_partition // G,
                output_size_per_partition,
                dtype=params_dtype,
            ),
            input_dim=0,
            output_dim=1,
            weight_loader=weight_loader,
        )

        # 兼容 0.5.23 linear.py 的 param.pack_factor（上游字段名不一致）
        qweight.pack_factor = PACK
        layer.register_parameter("qweight", qweight)
        layer.register_parameter("scales", scales)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """不需要重排，留空。"""
        return None

    def apply_weights(self, layer: torch.nn.Module, x: torch.Tensor,
                      bias: Optional[torch.Tensor]) -> torch.Tensor:
        N = layer.qweight.shape[1] * self.quant_config.pack_factor

        if x.dim() == 3:
            x = x.reshape(-1, x.shape[-1])

        if x.shape[0] >= 2:
            from w4a16.kernel_v4 import w4a16_gemm_v4
            out = w4a16_gemm_v4(x, layer.qweight, layer.scales)
        else:
            out = _w4a16_forward(x, layer.qweight, layer.scales, N)

        if bias is not None:
            out = out + bias

        return out.to(x.dtype)


class W4A16LinearMethod(LinearMethodBase):
    """纯转发，一行不改地照抄 AWQLinearMethod。"""

    def __init__(self, quant_config: "W4A16Config") -> None:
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
        weight_loader = extra_weight_attrs.get("weight_loader")
        layer.scheme.create_weights(
            layer=layer,
            input_size_per_partition=input_size_per_partition,
            output_partition_sizes=output_partition_sizes,
            input_size=input_size,
            output_size=output_size,
            params_dtype=params_dtype,
            weight_loader=weight_loader,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.scheme.process_weights_after_loading(layer)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor,
              bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        return layer.scheme.apply_weights(layer, x, bias)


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
    def from_config(cls, config) -> "W4A16Config":
        qc = (config or {}).get("quantization_config", {}) or {}
        return cls(
            group_size=int(qc.get("group_size", 128)),
            pack_factor=int(qc.get("pack_factor", 8)),
        )

    def get_scaled_act_names(self) -> List[str]:
        return []

    def get_linear_scheme(self, layer: torch.nn.Module):
        return W4A16LinearScheme(self)

    def get_quant_method(self, layer, prefix: str = ""):
        from sglang.srt.layers.linear import LinearBase

        if isinstance(layer, LinearBase):
            # 关键：先把 scheme 挂到 layer 上，AWQ 就是这么做的
            layer.scheme = self.get_linear_scheme(layer)
            return W4A16LinearMethod(self)
        return None