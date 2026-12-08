# SPDX-License-Identifier: Apache-2.0
"""Auto-injected sitecustomize hook for ZenQwen-4 multi-process SGLang serving.

Activated only when ``ZEN_QWEN4_ACTIVE=1`` (set by ``zen-qwen4 serve``). Installs a
zero-overhead ``sys.meta_path`` post-import hook so every spawned SGLang subprocess
(scheduler, TP workers, etc.) patches QSA and MoE automatically without editing SGLang.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import os
import sys

_TARGETS = {
    "sglang.srt.layers.attention.qwen_sparse_attn_backend": "qsa",
    "sglang.srt.layers.moe.moe_runner.flashinfer_cutlass": "moe",
}


def _apply_hook(kind: str) -> None:
    if kind == "qsa":
        qsa_mode = os.environ.get("ZEN_QWEN4_QSA_MODE", "exact")
        if qsa_mode != "off":
            from zen_qwen4.patch import patch_qsa_if_needed

            patch_qsa_if_needed(qsa_mode)
    elif kind == "moe":
        moe_mode = int(os.environ.get("ZEN_QWEN4_MOE_MODE", "1"))
        if moe_mode > 0:
            from zen_qwen4.patch import patch_moe_if_needed

            patch_moe_if_needed(moe_mode)


class _ZenQwen4PostImportFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._in_find = False

    def find_spec(self, fullname, path, target=None):
        if self._in_find or fullname not in _TARGETS:
            return None
        self._in_find = True
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._in_find = False
        if spec is None or spec.loader is None:
            return None

        orig_loader = spec.loader
        kind = _TARGETS[fullname]

        class _WrappedLoader(importlib.abc.Loader):
            def create_module(self, s):
                if hasattr(orig_loader, "create_module"):
                    return orig_loader.create_module(s)
                return None

            def exec_module(self, module):
                # Restore the original loader so inspect/pickle/torch see stock metadata.
                module.__loader__ = orig_loader
                if getattr(module, "__spec__", None) is not None:
                    module.__spec__.loader = orig_loader
                orig_loader.exec_module(module)
                _apply_hook(kind)

            def __getattr__(self, name):
                return getattr(orig_loader, name)

        spec.loader = _WrappedLoader()
        return spec


def _chain_other_sitecustomize() -> None:
    """Execute any pre-existing sitecustomize.py further down sys.path."""
    this_file = os.path.realpath(__file__)
    this_dir = os.path.dirname(this_file)
    for entry in list(sys.path):
        if not entry or os.path.realpath(entry) == this_dir:
            continue
        candidate = os.path.join(entry, "sitecustomize.py")
        if os.path.isfile(candidate) and os.path.realpath(candidate) != this_file:
            spec = importlib.util.spec_from_file_location("_user_sitecustomize", candidate)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
            break


if os.environ.get("ZEN_QWEN4_ACTIVE") == "1":
    if not any(isinstance(f, _ZenQwen4PostImportFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _ZenQwen4PostImportFinder())

_chain_other_sitecustomize()
