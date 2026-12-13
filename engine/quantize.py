"""Pure-PyTorch per-channel INT8 weight-only quantization (W8A16)."""

from __future__ import annotations

import gc
from itertools import chain

import torch
import torch.nn as nn
import torch.nn.functional as F


class Int8Linear(nn.Module):
    """Weight-only per-channel INT8 linear layer with on-the-fly dequantization.

    Weights are quantized symmetrically per output channel:
        scale_i = max(|W_i|) / 127
        W_int8_i = round(W_i / scale_i).clamp(-128, 127)

    During forward, activations stay in their native float dtype (FP16/FP32)
    while INT8 weights are cast on the fly and rescaled per output channel.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # nn.Parameter does not support integer tensors, so store quantized weights as buffers.
        self.register_buffer(
            "weight_int8",
            torch.empty((out_features, in_features), dtype=torch.int8, device=device),
        )
        self.register_buffer(
            "scales",
            torch.empty((out_features,), dtype=dtype, device=device),
        )
        if bias:
            self.register_buffer(
                "bias",
                torch.empty((out_features,), dtype=dtype, device=device),
            )
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "Int8Linear":
        """Quantize an existing ``nn.Linear`` layer into an ``Int8Linear`` module."""
        weight = linear.weight.detach()
        orig_dtype = weight.dtype
        device = weight.device

        # Compute per-output-channel absmax scales in float32 for numerical accuracy.
        weight_fp32 = weight.float()
        scales = (weight_fp32.abs().amax(dim=-1) / 127.0).clamp(min=1e-8)
        weight_int8 = (
            torch.round(weight_fp32 / scales.unsqueeze(1))
            .clamp(-128, 127)
            .to(torch.int8)
        )

        qlinear = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            dtype=orig_dtype,
            device=device,
        )
        qlinear.weight_int8.copy_(weight_int8)
        qlinear.scales.copy_(scales.to(orig_dtype))
        if linear.bias is not None:
            qlinear.bias.copy_(linear.bias.detach().to(orig_dtype))

        return qlinear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply weight-only dequantized linear projection: ``(x @ W_int8^T) * scales + bias``."""
        out = F.linear(x, self.weight_int8.to(x.dtype)) * self.scales.to(x.dtype)
        if self.bias is not None:
            out = out + self.bias.to(x.dtype)
        return out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}, "
            f"dtype=int8"
        )


def _replace_linear_modules(
    module: nn.Module,
    exclude_modules: tuple[str, ...],
) -> int:
    """Recursively replace nn.Linear children with Int8Linear; return count replaced."""
    replaced = 0
    for name, child in list(module.named_children()):
        if name in exclude_modules:
            continue
        if isinstance(child, nn.Linear):
            setattr(module, name, Int8Linear.from_linear(child))
            replaced += 1
        else:
            replaced += _replace_linear_modules(child, exclude_modules)
    return replaced


def quantize_model_int8(
    model: nn.Module,
    exclude_modules: tuple[str, ...] = ("lm_head",),
) -> nn.Module:
    """Quantize all eligible ``nn.Linear`` layers in-place to per-channel INT8.

    Args:
        model: Target PyTorch module (e.g., an ``AutoModelForCausalLM``).
        exclude_modules: Child module names to leave in floating point (default: ``("lm_head",)``).

    Returns:
        The quantized model (modified in-place).
    """
    _replace_linear_modules(model, exclude_modules)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model


def get_model_size_mb(model: nn.Module) -> float:
    """Return total memory footprint (in MB) of all unique model parameters and buffers."""
    seen_ids: set[int] = set()
    total_bytes = 0
    for tensor in chain(model.parameters(), model.buffers()):
        tensor_id = id(tensor)
        if tensor_id in seen_ids:
            continue
        seen_ids.add(tensor_id)
        total_bytes += tensor.nelement() * tensor.element_size()
    return total_bytes / (1024.0 * 1024.0)
