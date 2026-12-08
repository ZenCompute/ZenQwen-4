# SPDX-License-Identifier: Apache-2.0
"""Named RTX 5090 / SM120 acceleration presets for Qwen4-35B-A3B-NVFP4."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PresetConfig:
    name: str
    qsa_mode: str  # "exact" | "fp8_pv" | "off"
    moe_mode: int  # 1 (W4A16 dec + 1L dyn prefill) | 2 (W4A16 dec + ZenMargin 2L prefill) | 0 (off)
    moe_runner_backend: str  # "flashinfer_cutlass" | "marlin"
    description: str

    @property
    def use_qsa(self) -> bool:
        return self.qsa_mode in ("exact", "fp8_pv")

    @property
    def use_fp8_pv(self) -> bool:
        return self.qsa_mode == "fp8_pv"


PRESETS: dict[str, PresetConfig] = {
    "fast": PresetConfig(
        name="fast",
        qsa_mode="exact",
        moe_mode=1,
        moe_runner_backend="flashinfer_cutlass",
        description=(
            "Recommended default: ZenQSA Exact-V (~0.3% rel L2) + ZenMoE Mode 1 "
            "(exact-W4A16 decode + fused W4A4-1L prefill). 1.32-1.42x TTFT, "
            "190 tok/s decode, 13/13 NIAH, 94.31% full GSM8K."
        ),
    ),
    "max": PresetConfig(
        name="max",
        qsa_mode="fp8_pv",
        moe_mode=1,
        moe_runner_backend="flashinfer_cutlass",
        description=(
            "Maximum prefill throughput: ZenQSA FP8-PV (ZenAttention rounded-P) + "
            "ZenMoE Mode 1 (exact-W4A16 decode + fused W4A4-1L prefill)."
        ),
    ),
    "precision": PresetConfig(
        name="precision",
        qsa_mode="exact",
        moe_mode=2,
        moe_runner_backend="flashinfer_cutlass",
        description=(
            "High precision / outlier-hardened: ZenQSA Exact-V + ZenMoE Mode 2 "
            "(exact-W4A16 decode + ZenMargin 2-limb W4A4 prefill, 10x lower error "
            "under 10x heavy-tail outliers). 13/13 NIAH, 93.93% full GSM8K."
        ),
    ),
    "baseline": PresetConfig(
        name="baseline",
        qsa_mode="off",
        moe_mode=0,
        moe_runner_backend="marlin",
        description="Stock SGLang baseline (QSA SM120 off + Marlin W4A16 MoE) for benchmarking.",
    ),
}


def get_preset(name: str) -> PresetConfig:
    key = name.strip().lower()
    if key not in PRESETS:
        valid = ", ".join(PRESETS)
        raise ValueError(f"Unknown preset {name!r}. Valid presets: {valid}")
    return PRESETS[key]
