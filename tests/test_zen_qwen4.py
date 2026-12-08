# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ZenQwen-4 presets, CLI builder, doctor, and sitecustomize auto-hook."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from zen_qwen4 import PRESETS, doctor_report, get_preset
from zen_qwen4.cli import build_serve_command


def test_presets_valid():
    assert set(PRESETS.keys()) == {"fast", "max", "precision", "baseline"}
    fast = get_preset("fast")
    assert fast.qsa_mode == "exact" and fast.moe_mode == 1
    assert fast.use_qsa and not fast.use_fp8_pv

    mx = get_preset("max")
    assert mx.qsa_mode == "fp8_pv" and mx.moe_mode == 1
    assert mx.use_qsa and mx.use_fp8_pv

    prec = get_preset("precision")
    assert prec.qsa_mode == "exact" and prec.moe_mode == 2

    base = get_preset("baseline")
    assert base.qsa_mode == "off" and base.moe_mode == 0
    assert base.moe_runner_backend == "marlin"

    with pytest.raises(ValueError):
        get_preset("nonexistent")


def test_build_serve_command_defaults_and_overrides():
    cfg = get_preset("fast")
    cmd, env = build_serve_command("RadixArk/Qwen4-35B-A3B-NVFP4", cfg, ["--port", "30001"])
    assert "--moe-runner-backend" in cmd
    assert cmd[cmd.index("--moe-runner-backend") + 1] == "flashinfer_cutlass"
    assert "--ple-offload-embedding" in cmd
    assert "--port" in cmd and "30001" in cmd
    assert env["ZEN_QWEN4_ACTIVE"] == "1"
    assert env["ZEN_QWEN4_QSA_MODE"] == "exact"
    assert env["ZEN_QWEN4_MOE_MODE"] == "1"
    assert env["SGLANG_QSA_FP4_KV_SM120_PREFILL"] == "1"
    assert env["SGLANG_QSA_FP4_KV_SM120_PREFILL_FP8_PV"] == "0"
    assert env["SGLANG_SM120_NVFP4_MOE_ZEN"] == "1"

    # Explicit user flags must override RTX 5090 defaults
    cmd2, _ = build_serve_command(
        "/ckpt/qwen4",
        cfg,
        ["--chunked-prefill-size=4096", "--mem-fraction-static", "0.90"],
    )
    assert cmd2.count("--chunked-prefill-size") == 0
    assert "--chunked-prefill-size=4096" in cmd2
    assert cmd2.count("--mem-fraction-static") == 1
    assert cmd2[cmd2.index("--mem-fraction-static") + 1] == "0.90"


def test_sitecustomize_post_import_hook_in_subprocess(tmp_path: Path):
    """Verify _bootstrap/sitecustomize.py intercepts target SGLang imports in a fresh subprocess."""
    fake_pkg = tmp_path / "fake_site"
    # Create fake sglang modules + fake zen_qsa/zen_moe recording patch invocations.
    for rel, content in [
        ("sglang/__init__.py", ""),
        ("sglang/srt/__init__.py", ""),
        ("sglang/srt/environ.py", "class Envs:\n    pass\nenvs = Envs()\n"),
        ("sglang/srt/layers/__init__.py", ""),
        ("sglang/srt/layers/attention/__init__.py", ""),
        (
            "sglang/srt/layers/attention/qwen_sparse_attn_backend.py",
            "LOADED = True\n",
        ),
        ("sglang/srt/layers/moe/__init__.py", ""),
        ("sglang/srt/layers/moe/moe_runner/__init__.py", ""),
        (
            "sglang/srt/layers/moe/moe_runner/flashinfer_cutlass.py",
            "LOADED = True\n",
        ),
        (
            "zen_qsa/__init__.py",
            "CALLED = []\ndef patch_sglang(use_fp8_pv=False):\n    CALLED.append(use_fp8_pv)\n    return True\n",
        ),
        (
            "zen_moe/__init__.py",
            "CALLED = []\ndef patch_sglang(mode=1):\n    CALLED.append(mode)\n    return True\n",
        ),
    ]:
        p = fake_pkg / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)

    repo_root = Path(__file__).resolve().parent.parent
    bootstrap = repo_root / "zen_qwen4" / "_bootstrap"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(bootstrap), str(repo_root), str(fake_pkg)])
    env["ZEN_QWEN4_ACTIVE"] = "1"
    env["ZEN_QWEN4_QSA_MODE"] = "fp8_pv"
    env["ZEN_QWEN4_MOE_MODE"] = "2"

    code = """
import zen_qsa, zen_moe
assert zen_qsa.CALLED == [] and zen_moe.CALLED == []
import sglang.srt.layers.attention.qwen_sparse_attn_backend as qsa_mod
assert zen_qsa.CALLED == [True], f"expected [True], got {zen_qsa.CALLED}"
assert type(qsa_mod.__loader__).__name__ != "_WrappedLoader"
import sglang.srt.layers.moe.moe_runner.flashinfer_cutlass as moe_mod
assert zen_moe.CALLED == [2], f"expected [2], got {zen_moe.CALLED}"
assert type(moe_mod.__loader__).__name__ != "_WrappedLoader"
print("SUBPROCESS_HOOK_OK")
"""
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SUBPROCESS_HOOK_OK" in res.stdout


def test_doctor_report():
    rep = doctor_report()
    assert "sglang_native_qsa_pr55960" in rep
    assert "sglang_native_moe_pr56196" in rep
