# SPDX-License-Identifier: Apache-2.0
"""Unified SGLang runtime patcher, native-PR detector, extension pre-warmer, and doctor."""

from __future__ import annotations

import logging
import os
from typing import Any

from zen_qwen4.presets import PresetConfig, get_preset

logger = logging.getLogger(__name__)


def _sglang_has_native_qsa() -> bool:
    try:
        from sglang.srt.environ import envs

        return hasattr(envs, "SGLANG_QSA_FP4_KV_SM120_PREFILL")
    except Exception:
        return False


def _sglang_has_native_moe() -> bool:
    try:
        from sglang.srt.environ import envs

        return hasattr(envs, "SGLANG_SM120_NVFP4_MOE_ZEN")
    except Exception:
        return False


def patch_qsa_if_needed(qsa_mode: str) -> str:
    """Activate ZenQSA for the current process unless SGLang already provides native PR #55960."""
    if qsa_mode == "off":
        os.environ["SGLANG_QSA_FP4_KV_SM120_PREFILL"] = "0"
        return "off"

    use_fp8_pv = qsa_mode == "fp8_pv"
    if _sglang_has_native_qsa():
        os.environ["SGLANG_QSA_FP4_KV_SM120_PREFILL"] = "1"
        os.environ["SGLANG_QSA_FP4_KV_SM120_PREFILL_FP8_PV"] = "1" if use_fp8_pv else "0"
        logger.info("ZenQwen-4: using native SGLang QSA SM120 kernel (fp8_pv=%s)", use_fp8_pv)
        return "native"

    import zen_qsa

    zen_qsa.patch_sglang(use_fp8_pv=use_fp8_pv)
    logger.info("ZenQwen-4: activated ZenQSA runtime patch (fp8_pv=%s)", use_fp8_pv)
    return "runtime_patch"


def patch_moe_if_needed(moe_mode: int) -> str:
    """Activate ZenMoE for the current process unless SGLang already provides native PR #56196."""
    if moe_mode <= 0:
        os.environ["SGLANG_SM120_NVFP4_MOE_ZEN"] = "0"
        return "off"

    if _sglang_has_native_moe():
        os.environ["SGLANG_SM120_NVFP4_MOE_ZEN"] = str(moe_mode)
        logger.info("ZenQwen-4: using native SGLang ZenMoE SM120 kernel (mode=%d)", moe_mode)
        return "native"

    import zen_moe

    zen_moe.patch_sglang(mode=moe_mode)
    logger.info("ZenQwen-4: activated ZenMoE runtime patch (mode=%d)", moe_mode)
    return "runtime_patch"


def patch_sglang(preset: str | PresetConfig = "fast") -> dict[str, str]:
    """Patch both QSA sparse prefill (ZenQSA) and NVFP4 SwiGLU MoE (ZenMoE) in SGLang.

    Note: For multi-process ``sglang.launch_server``, prefer ``zen-qwen4 serve`` which
    injects a lightweight ``sitecustomize`` post-import hook into every spawned worker.
    """
    cfg = preset if isinstance(preset, PresetConfig) else get_preset(preset)
    qsa_status = patch_qsa_if_needed(cfg.qsa_mode)
    moe_status = patch_moe_if_needed(cfg.moe_mode)
    return {"preset": cfg.name, "qsa": qsa_status, "moe": moe_status}


def prewarm_extensions(cfg: PresetConfig) -> None:
    """Pre-compile ZenQSA and ZenMoE CUDA extensions once in the parent launcher process.

    Prevents parallel ninja compilation races when SGLang spawns worker subprocesses and
    ensures compiled extensions are cached before CUDA graph capture.
    """
    if cfg.use_qsa and not _sglang_has_native_qsa():
        from zen_qsa.ops import _load_ext, is_sm120_available

        if is_sm120_available():
            print("[ZenQwen-4] Pre-warming ZenQSA SM120 CUDA extension...", flush=True)
            _load_ext()

    if cfg.moe_mode > 0 and not _sglang_has_native_moe():
        from zen_moe.ops import _load_ext, is_sm120_available

        if is_sm120_available():
            print("[ZenQwen-4] Pre-warming ZenMoE SM120 CUDA extension...", flush=True)
            _load_ext()


def doctor_report() -> dict[str, Any]:
    """Collect hardware, CUDA, SGLang, ZenQSA, and ZenMoE readiness diagnostics."""
    info: dict[str, Any] = {}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            cc = torch.cuda.get_device_capability(0)
            info["gpu_name"] = props.name
            info["compute_capability"] = f"{cc[0]}.{cc[1]}"
            info["sm120_supported"] = cc[0] == 12 and cc[1] in (0, 1)
            info["vram_gb"] = round(props.total_memory / (1024**3), 2)
        else:
            info["gpu_name"] = None
            info["sm120_supported"] = False
    except Exception as exc:
        info["torch_error"] = str(exc)

    for pkg in ("zen_qsa", "zen_moe", "sglang", "flashinfer"):
        try:
            mod = __import__(pkg)
            info[pkg] = getattr(mod, "__version__", "installed")
        except Exception as exc:
            info[pkg] = f"missing ({exc})"

    info["sglang_native_qsa_pr55960"] = _sglang_has_native_qsa()
    info["sglang_native_moe_pr56196"] = _sglang_has_native_moe()
    return info
