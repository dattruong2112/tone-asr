"""Tone-Sensitivity Profiling and Mixed-Precision QAT + ONNX INT8 export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class LayerSensitivity:
    """Measures how much Tone Error Rate (ΔTER) rises when a single module is quantized."""

    module_name: str
    baseline_ter_pct: float
    quantized_ter_pct: float
    param_count: int

    @property
    def delta_ter(self) -> float:
        return round(self.quantized_ter_pct - self.baseline_ter_pct, 4)


def select_fp16_protected_modules(
    sensitivities: list[LayerSensitivity],
    *,
    max_fp16_param_ratio: float = 0.15,
    always_protect: tuple[str, ...] = ("joint",),
) -> list[str]:
    """Select the most tone-sensitive modules to keep in FP16 during Mixed-Precision QAT.

    Modules matching ``always_protect`` (e.g., ``joint`` / TDT Joint Network) are protected
    first, followed by the highest ``delta_ter`` modules until ``max_fp16_param_ratio``
    of total parameters is reached. Remaining modules are quantized to INT8.
    """
    total_params = sum(max(s.param_count, 0) for s in sensitivities)
    if total_params == 0:
        return []

    budget = total_params * max_fp16_param_ratio
    protected: list[str] = []
    used = 0

    for item in sensitivities:
        if any(key in item.module_name.lower() for key in always_protect):
            protected.append(item.module_name)
            used += max(item.param_count, 0)

    ranked = sorted(sensitivities, key=lambda s: s.delta_ter, reverse=True)
    for item in ranked:
        if item.module_name in protected or item.delta_ter <= 0:
            continue
        if used + item.param_count > budget:
            continue
        protected.append(item.module_name)
        used += item.param_count

    return protected


def quantize_onnx_mixed_precision(
    onnx_fp32_path: str | Path,
    onnx_out_path: str | Path,
    *,
    fp16_node_prefixes: list[str],
    eval_fn: Callable[[Path], float] | None = None,
) -> dict[str, object]:
    """Export mixed-precision INT8 ONNX while excluding tone-sensitive FP16 nodes."""
    from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore[import-untyped]

    src = Path(onnx_fp32_path)
    dst = Path(onnx_out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Dynamic INT8 quantization skipping nodes that match protected tone-sensitive prefixes.
    quantize_dynamic(
        model_input=str(src),
        model_output=str(dst),
        weight_type=QuantType.QInt8,
        nodes_to_exclude=fp16_node_prefixes,
    )

    size_mb = round(dst.stat().st_size / (1024 * 1024), 2)
    report: dict[str, object] = {
        "output": str(dst),
        "size_mb": size_mb,
        "protected_prefixes": fp16_node_prefixes,
    }
    if eval_fn is not None:
        report["ter_pct"] = eval_fn(dst)
    return report
