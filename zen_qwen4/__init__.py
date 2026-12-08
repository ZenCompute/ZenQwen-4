# SPDX-License-Identifier: Apache-2.0
"""ZenQwen-4: One-command SM120 acceleration layer for Qwen4-35B-A3B-NVFP4 on SGLang."""

from zen_qwen4.patch import doctor_report, patch_sglang
from zen_qwen4.presets import PRESETS, PresetConfig, get_preset

__version__ = "0.1.0"

__all__ = [
    "PRESETS",
    "PresetConfig",
    "__version__",
    "doctor_report",
    "get_preset",
    "patch_sglang",
]
