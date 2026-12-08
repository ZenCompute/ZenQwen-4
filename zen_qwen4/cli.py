# SPDX-License-Identifier: Apache-2.0
"""CLI for ZenQwen-4: serve, doctor, bench, and optional native SGLang installer."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Sequence

from zen_qwen4.patch import doctor_report, prewarm_extensions
from zen_qwen4.presets import PRESETS, PresetConfig, get_preset

DEFAULT_MODEL = "RadixArk/Qwen4-35B-A3B-NVFP4"

# Optimal single-GPU RTX 5090 (32 GB) defaults for Qwen4-35B-A3B-NVFP4.
# Any flag supplied explicitly by the user overrides the default here.
RTX5090_DEFAULT_FLAGS: list[tuple[str, str | None]] = [
    ("--ple-offload-embedding", None),
    ("--mem-fraction-static", "0.86"),
    ("--context-length", "140000"),
    ("--max-total-tokens", "140000"),
    ("--chunked-prefill-size", "8192"),
    ("--cuda-graph-backend-prefill", "disabled"),
]


def _bootstrap_dir() -> str:
    return str(Path(__file__).resolve().parent / "_bootstrap")


def _flag_present(args: Sequence[str], flag: str) -> bool:
    prefix = flag + "="
    return any(a == flag or a.startswith(prefix) for a in args)


def build_serve_command(
    model_path: str,
    cfg: PresetConfig,
    extra_args: Sequence[str],
    *,
    apply_rtx5090_defaults: bool = True,
) -> tuple[list[str], dict[str, str]]:
    """Build ``python -m sglang.launch_server ...`` argv and environment variables."""
    cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", model_path]

    if not _flag_present(extra_args, "--moe-runner-backend"):
        cmd.extend(["--moe-runner-backend", cfg.moe_runner_backend])

    if apply_rtx5090_defaults:
        for flag, val in RTX5090_DEFAULT_FLAGS:
            if not _flag_present(extra_args, flag):
                cmd.append(flag)
                if val is not None:
                    cmd.append(val)

    cmd.extend(extra_args)

    env = os.environ.copy()
    bootstrap = _bootstrap_dir()
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [p for p in existing_pp.split(os.pathsep) if p and p != bootstrap]
    env["PYTHONPATH"] = os.pathsep.join([bootstrap, *pp_parts])

    # Runtime post-import hook controls (for vanilla SGLang without PR #55960 / #56196)
    env["ZEN_QWEN4_ACTIVE"] = "1"
    env["ZEN_QWEN4_PRESET"] = cfg.name
    env["ZEN_QWEN4_QSA_MODE"] = cfg.qsa_mode
    env["ZEN_QWEN4_MOE_MODE"] = str(cfg.moe_mode)

    # Native SGLang env vars (used automatically when PR #55960 / #56196 are present)
    env["SGLANG_QSA_FP4_KV_SM120_PREFILL"] = "1" if cfg.use_qsa else "0"
    env["SGLANG_QSA_FP4_KV_SM120_PREFILL_FP8_PV"] = "1" if cfg.use_fp8_pv else "0"
    env["SGLANG_SM120_NVFP4_MOE_ZEN"] = str(cfg.moe_mode)

    return cmd, env


def _cmd_serve(args: argparse.Namespace, extra_args: list[str]) -> int:
    cfg = get_preset(args.preset)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]

    print(f"[ZenQwen-4] Preset : {cfg.name} (QSA={cfg.qsa_mode}, MoE={cfg.moe_mode})")
    print(f"[ZenQwen-4] Model  : {args.model_path}")

    cmd, env = build_serve_command(
        args.model_path,
        cfg,
        extra_args,
        apply_rtx5090_defaults=not args.no_rtx5090_defaults,
    )

    if args.dry_run:
        print("[ZenQwen-4] Dry-run environment:")
        for k in (
            "PYTHONPATH",
            "ZEN_QWEN4_ACTIVE",
            "ZEN_QWEN4_QSA_MODE",
            "ZEN_QWEN4_MOE_MODE",
            "SGLANG_QSA_FP4_KV_SM120_PREFILL",
            "SGLANG_QSA_FP4_KV_SM120_PREFILL_FP8_PV",
            "SGLANG_SM120_NVFP4_MOE_ZEN",
        ):
            print(f"  {k}={env[k]}")
        print("[ZenQwen-4] Dry-run command:")
        print(" ", " ".join(cmd))
        return 0

    if not args.no_prewarm:
        prewarm_extensions(cfg)

    print("[ZenQwen-4] Launching SGLang:", " ".join(cmd), flush=True)
    os.execvpe(cmd[0], cmd, env)
    return 0


def _cmd_doctor(_args: argparse.Namespace) -> int:
    report = doctor_report()
    print("=== ZenQwen-4 Environment Doctor ===")
    for k, v in report.items():
        print(f"  {k:28s}: {v}")
    print("\nAvailable presets:")
    for name, cfg in PRESETS.items():
        print(f"  {name:10s} — {cfg.description}")
    return 0


def _http_post_json(url: str, payload: dict, timeout: float = 300.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


_SAMPLE_PARAGRAPH = (
    "Modern GPU inference systems co-design tensor core matmuls, sparse attention, "
    "mixture-of-experts routing, and quantized KV caches to maximize both prefill "
    "throughput and low-latency token generation on single-GPU workstations. "
)


def _make_natural_prompt(target_tokens: int, run_id: int) -> str:
    # ~45 tokens per paragraph in Qwen4 tokenizer; unique prefix disables prefix-cache shortcuts.
    reps = max(1, round(target_tokens / 45))
    return f"[Benchmark run {run_id}, target={target_tokens}] " + (_SAMPLE_PARAGRAPH * reps)


def _cmd_bench(args: argparse.Namespace) -> int:
    base = args.url.rstrip("/")
    gen_url = f"{base}/generate"
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    decode_ctxs = [int(x) for x in args.decode_ctx.split(",") if x.strip()]

    # Warmup small + largest chunk shape so JIT/graph caches are hot before timing.
    _http_post_json(
        gen_url,
        {
            "text": _make_natural_prompt(min(max(lengths, default=128), 8192), 0),
            "sampling_params": {"max_new_tokens": 2, "temperature": 0.0},
        },
    )

    print(f"=== ZenQwen-4 End-to-End Benchmark ({base}) ===")
    print(f"\n[1] Prefill TTFT (natural text, max_new_tokens=1, median of {args.runs} runs)")
    for n in lengths:
        times = []
        actual_toks = n
        for r in range(args.runs):
            prompt = _make_natural_prompt(n, r + 1)
            t0 = time.perf_counter()
            res = _http_post_json(
                gen_url,
                {
                    "text": prompt,
                    "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
                },
            )
            times.append(time.perf_counter() - t0)
            actual_toks = res.get("meta_info", {}).get("prompt_tokens", actual_toks)
        med = statistics.median(times)
        tps = actual_toks / med
        print(
            f"  tokens={actual_toks:6d}: median={med*1000:7.1f} ms ({tps:8.0f} tok/s)"
            f"  runs={[round(x*1000, 1) for x in times]}"
        )

    print(f"\n[2] bs=1 Decode Speed (max_new_tokens={args.decode_tokens})")
    for ctx in decode_ctxs:
        # Warmup once at this context length so prefill variance does not skew decode subtraction.
        _http_post_json(
            gen_url,
            {
                "text": _make_natural_prompt(ctx, 50 + ctx),
                "sampling_params": {"max_new_tokens": 2, "temperature": 0.0},
            },
        )
        t0 = time.perf_counter()
        res1 = _http_post_json(
            gen_url,
            {
                "text": _make_natural_prompt(ctx, 100 + ctx),
                "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
            },
        )
        t_prefill = time.perf_counter() - t0
        actual_ctx = res1.get("meta_info", {}).get("prompt_tokens", ctx)

        t0 = time.perf_counter()
        _http_post_json(
            gen_url,
            {
                "text": _make_natural_prompt(ctx, 200 + ctx),
                "sampling_params": {
                    "max_new_tokens": args.decode_tokens + 1,
                    "temperature": 0.0,
                    "ignore_eos": True,
                },
            },
        )
        t_total = time.perf_counter() - t0
        dec_ms = max(t_total - t_prefill, 1e-6) * 1000.0 / args.decode_tokens
        print(f"  ctx={actual_ctx:6d}: {dec_ms:5.2f} ms/tok ({1000.0/dec_ms:6.1f} tok/s)")
    return 0


def _cmd_apply(args: argparse.Namespace) -> int:
    sglang_root = Path(args.sglang_dir).resolve()
    if not (sglang_root / "python/sglang").is_dir():
        print(f"Error: {sglang_root} does not look like an SGLang checkout.", file=sys.stderr)
        return 1

    import zen_moe
    import zen_qsa

    scripts = [
        ("ZenQSA", Path(zen_qsa.__file__).resolve().parent.parent / "integrations/sglang/apply_to_sglang.py"),
        ("ZenMoE", Path(zen_moe.__file__).resolve().parent.parent / "integrations/sglang/apply_to_sglang.py"),
    ]
    for name, script in scripts:
        if not script.is_file():
            print(
                f"Error: {name} source installer not found at {script}. "
                f"Clone https://github.com/ZenCompute/{name} and run its apply_to_sglang.py.",
                file=sys.stderr,
            )
            return 1
        print(f"[ZenQwen-4] Installing {name} into {sglang_root}...")
        subprocess.run([sys.executable, str(script), str(sglang_root)], check=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="zen-qwen4",
        description="One-command SM120 (RTX 5090) SGLang acceleration layer for Qwen4-35B-A3B-NVFP4.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser(
        "serve",
        help="Launch SGLang with ZenQSA + ZenMoE auto-injected into every worker process.",
    )
    p_serve.add_argument(
        "model_path",
        nargs="?",
        default=DEFAULT_MODEL,
        help=f"HF repo ID or local checkpoint path (default: {DEFAULT_MODEL}).",
    )
    p_serve.add_argument(
        "--preset",
        choices=list(PRESETS.keys()),
        default="fast",
        help="Acceleration preset (default: fast).",
    )
    p_serve.add_argument(
        "--no-rtx5090-defaults",
        action="store_true",
        help="Do not inject default 32 GB RTX 5090 SGLang memory/chunk flags.",
    )
    p_serve.add_argument(
        "--no-prewarm",
        action="store_true",
        help="Skip pre-compiling ZenQSA/ZenMoE CUDA extensions before spawning SGLang.",
    )
    p_serve.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved environment and sglang.launch_server command without launching.",
    )

    sub.add_parser("doctor", help="Inspect GPU SM120, CUDA, SGLang, ZenQSA, and ZenMoE readiness.")

    p_bench = sub.add_parser("bench", help="Benchmark TTFT and bs=1 decode against a running server.")
    p_bench.add_argument("--url", default="http://127.0.0.1:30000", help="SGLang server URL.")
    p_bench.add_argument("--lengths", default="8192,32768", help="Comma-separated prefill lengths.")
    p_bench.add_argument("--runs", type=int, default=3, help="Number of timed runs per length.")
    p_bench.add_argument("--decode-ctx", default="2048,8192", help="Comma-separated decode context lengths.")
    p_bench.add_argument("--decode-tokens", type=int, default=64, help="Decode tokens per timing run.")

    p_apply = sub.add_parser(
        "apply",
        help="Install both ZenQSA and ZenMoE native JIT kernels into a local SGLang source checkout.",
    )
    p_apply.add_argument("sglang_dir", help="Path to local SGLang repository.")

    args, extra = parser.parse_known_args(argv)
    if args.command == "serve":
        return _cmd_serve(args, extra)
    if extra:
        parser.error(f"Unrecognized arguments: {' '.join(extra)}")
    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "bench":
        return _cmd_bench(args)
    if args.command == "apply":
        return _cmd_apply(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
