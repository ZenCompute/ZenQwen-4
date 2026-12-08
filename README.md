# ZenQwen-4

**One-command SM120 (RTX 5090 / RTX PRO 6000 Blackwell) acceleration layer for `RadixArk/Qwen4-35B-A3B-NVFP4` on [SGLang](https://github.com/sgl-project/sglang)** — cleanly uniting [**ZenQSA**](https://github.com/ZenCompute/ZenQSA) ([sgl-project/sglang#55960](https://github.com/sgl-project/sglang/pull/55960)) and [**ZenMoE**](https://github.com/ZenCompute/ZenMoE) ([sgl-project/sglang#56196](https://github.com/sgl-project/sglang/pull/56196)) with **zero edits to SGLang**, **zero extra VRAM**, and **zero accuracy loss**.

<p align="center">
  <img src="assets/benchmark_rtx5090.png" alt="ZenQwen-4 RTX 5090 End-to-End Benchmark Summary" width="100%" />
</p>

Running directly on stock unmodified `sgl-project/sglang` (`qwen4` branch) on a single **32 GB RTX 5090**:

- **1.34×–1.44× faster end-to-end Prefill (TTFT)**: **`8K: 416.7 → 289.8 ms` (`-30.5%`)**, **`32K: 1,682.2 → 1,196.8 ms` (`-28.9%`, sub-1.2s!)**, **`64K: 3,410.3 → 2,467.5 ms` (`-27.6%`)**, **`128K: 7,017.5 → 5,256.2 ms` (`-25.1%`, `-1.76 s`)**.
- **Up to `194.6 tok/s` `bs=1` Decode** (`5.14–5.33 ms/tok` across 2K–128K context on latest `qwen4` combining upstream `#55371` native FP4 QSA decode + `ZenMoE` exact-W4A16 decode): eliminates `flashinfer_cutlass`'s `-8.2% to -9.1%` decode regression and beats both Marlin and CUTLASS.
- **Zero weight duplication**: fits the full `23.47 GB` model + **140K KV context** inside 32 GB VRAM.
- **Full quality parity**: **13 / 13 (100%) Needle-in-a-Haystack** (32K / 64K / 128K) and **94.31% (1,244 / 1,319) full GSM8K** (vs `93.78%` baseline).

---

## Quick Start (One Command, Zero Edits to SGLang)

### Requirements
- NVIDIA Blackwell RTX / Workstation GPU (SM120 / SM121, e.g., RTX 5090, RTX PRO 6000 Blackwell)
- CUDA Toolkit >= 12.8 (tested on CUDA 13.0/13.2), PyTorch >= 2.4, SGLang (`qwen4` branch)

### Install

```bash
pip install git+https://github.com/ZenCompute/ZenQwen-4.git
```

*(This automatically installs [`zen-qsa`](https://github.com/ZenCompute/ZenQSA) and [`zen-moe`](https://github.com/ZenCompute/ZenMoE). Zero CUDA source code is duplicated in `ZenQwen-4`.)*

### Verify Your Environment

```bash
zen-qwen4 doctor
```

### Launch Accelerated Qwen4-35B-A3B-NVFP4 on RTX 5090

```bash
# Default `fast` preset: ZenQSA Exact-V + ZenMoE Mode 1 (13/13 NIAH, 94.31% GSM8K)
zen-qwen4 serve RadixArk/Qwen4-35B-A3B-NVFP4 -- --port 30000

# `max` preset: ZenQSA FP8-PV + ZenMoE Mode 1 (sub-1.2s 32K TTFT, 5.25s 128K TTFT)
zen-qwen4 serve RadixArk/Qwen4-35B-A3B-NVFP4 --preset max -- --port 30000

# `precision` preset: ZenQSA Exact-V + ZenMoE Mode 2 (ZenMargin 2-limb, 10x outlier resilience)
zen-qwen4 serve RadixArk/Qwen4-35B-A3B-NVFP4 --preset precision -- --port 30000
```

Any flags after `--` (or unrecognized flags) are forwarded verbatim to `python -m sglang.launch_server` and override the built-in 32 GB RTX 5090 defaults (`--ple-offload-embedding --mem-fraction-static 0.86 --context-length 140000 --max-total-tokens 140000 --chunked-prefill-size 8192 --cuda-graph-backend-prefill disabled`).

### Benchmark a Running Server

```bash
zen-qwen4 bench --url http://127.0.0.1:30000 --lengths 8192,32768 --decode-ctx 2048,8192
```

---

## Verified End-to-End Benchmarks (Single RTX 5090, 32 GB)

Measured on `RadixArk/Qwen4-35B-A3B-NVFP4` (`--disable-radix-cache --chunked-prefill-size 8192 --context-length 140000 --ple-offload-embedding --mem-fraction-static 0.86`):

| Metric | Stock SGLang Baseline<br>(`QSA=0, Marlin`) | Stock SGLang<br>(`flashinfer_cutlass`) | **ZenQwen-4 `precision`**<br>(`Exact-V + ZenMargin 2L`) | **ZenQwen-4 `fast`** *(default)*<br>(`Exact-V + ZenMoE 1L`) | **ZenQwen-4 `max`**<br>(`FP8-PV + ZenMoE 1L`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Model VRAM** | `23.37 GB` | `23.47 GB` | `23.47 GB` | `23.47 GB` | **`23.47 GB`** |
| **8K TTFT** | `416.7 ms` | `308.6 ms` *(+QSA)* | `309.3 ms` (`-25.8%`) | **`290.1 ms`** (`-30.4%`, `1.44×`) | **`289.8 ms`** (**`-30.5%` / `1.44×`**) |
| **32K TTFT** | `1,682.2 ms` | `1,276.4 ms` *(+QSA)* | `1,276.4 ms` (`-24.1%`) | **`1,209.4 ms`** (`-28.1%`, `1.39×`) | **`1,196.8 ms`** (**`-28.9%` / `1.41×`**) |
| **64K TTFT** | `3,410.3 ms` | `2,642.9 ms` *(+QSA)* | `2,631.8 ms` (`-22.8%`) | **`2,497.5 ms`** (`-26.8%`, `1.37×`) | **`2,467.5 ms`** (**`-27.6%` / `1.38×`**) |
| **128K TTFT** | `7,017.5 ms` | `5,607.6 ms` *(+QSA)* | `5,584.6 ms` (`-20.4%`) | **`5,325.4 ms`** (`-24.1%`, `1.32×`) | **`5,256.2 ms`** (**`-25.1%` / `1.34×`, `-1.76 s`**) |
| **`bs=1` Decode @ 2K** | `5.40 ms` (`185.2 t/s`) | `5.84 ms` (`171.2 t/s`, **-8.2%**) | `5.32 ms` (`187.9 t/s`) | **`5.14 ms` (`194.6 t/s`)** | **`5.17 ms` (`193.3 t/s`)** |
| **`bs=1` Decode @ 8K** | `5.40 ms` (`185.4 t/s`) | `5.88 ms` (`170.0 t/s`, **-9.1%**) | `5.31 ms` (`188.3 t/s`) | **`5.16 ms` (`193.8 t/s`)** | **`5.16 ms` (`193.6 t/s`)** |
| **`bs=1` Decode @ 32K** | `5.45 ms` (`183.4 t/s`) | `5.93 ms` (`168.7 t/s`, **-8.7%**) | `5.34 ms` (`187.3 t/s`) | **`5.16 ms` (`193.7 t/s`)** | **`5.19 ms` (`192.8 t/s`)** |
| **`bs=1` Decode @ 128K** | `5.68 ms` (`176.2 t/s`) | `6.16 ms` (`162.4 t/s`, **-8.5%**) | `5.48 ms` (`182.6 t/s`) | **`5.33 ms` (`187.6 t/s`)** | **`5.37 ms` (`186.1 t/s`)** |
| **NIAH (32K/64K/128K)** | `13 / 13` | — | **`13 / 13 (100%)`** | **`13 / 13 (100%)`** | **`13 / 13 (100%)`** *(QSA FP8-PV)* |
| **Full GSM8K (1,319)** | `93.78%` | `95.67%` *(300-prob)* | **`93.93%` (1239/1319)** | **`94.31%` (1244/1319)** | `94.39%` *(QSA FP8-PV)* |

> Note: `fast` and `max` TTFT & `193–195 tok/s` decode columns were measured live via `zen-qwen4 serve` on unmodified stock `sgl-project/sglang:qwen4` (`87c7111d`, which includes upstream `#55371` native SM120 FP4 QSA decode).

---

## How It Works (Clean Zero-Edit Architecture)

`ZenQwen-4` does **not** fork SGLang or duplicate any CUDA kernels:

1. **Extension pre-warming**: `zen-qwen4 serve` pre-compiles/caches `ZenQSA` and `ZenMoE` CUDA extensions once in the parent launcher process before spawning SGLang, preventing multi-process ninja build races and ensuring cached `.so` loads before CUDA graph capture.
2. **Multi-process `sitecustomize` post-import hook**: `zen_qwen4/_bootstrap/sitecustomize.py` installs a zero-overhead `sys.meta_path` hook across SGLang's scheduler and TP worker subprocesses (and chains any existing `sitecustomize.py`).
3. **Automatic native-vs-runtime dispatch**: When `sglang` imports `qwen_sparse_attn_backend` or `flashinfer_cutlass`, `ZenQwen-4` checks whether upstream PRs [#55960](https://github.com/sgl-project/sglang/pull/55960) / [#56196](https://github.com/sgl-project/sglang/pull/56196) are already built into SGLang; if so, it configures their native env vars, and if not, it activates `zen_qsa.patch_sglang()` and `zen_moe.patch_sglang()` seamlessly.
4. **Optional native source-tree install**: Prefer patching your local SGLang checkout directly? Run:
   ```bash
   zen-qwen4 apply /path/to/sglang
   ```

---

## Ecosystem & Related Repos

| Repository | Role | Upstream SGLang PR |
| --- | --- | --- |
| [**ZenQwen-4**](https://github.com/ZenCompute/ZenQwen-4) *(this repo)* | One-command RTX 5090 SGLang launcher, presets, `sitecustomize` worker hook, doctor & benchmark CLI | Combines `#55960` + `#56196` |
| [**ZenQSA**](https://github.com/ZenCompute/ZenQSA) | In-place NVFP4 QSA sparse prefill CUDA kernels (`3.44×–3.90×` QSA speedup) | [sgl-project/sglang#55960](https://github.com/sgl-project/sglang/pull/55960) |
| [**ZenMoE**](https://github.com/ZenCompute/ZenMoE) | Unified SM120 exact-W4A16 decode + fused NVFP4 1L/2L prefill MoE kernels (`4.60×` vs Marlin, `+11%` decode vs CUTLASS) | [sgl-project/sglang#56196](https://github.com/sgl-project/sglang/pull/56196) |
| [**ZenMargin**](https://github.com/ZenCompute/ZenMargin) | Two-limb residual NVFP4 activation quantization (10× lower error under outliers) | — |
| [**ZenAttention**](https://github.com/ZenCompute/ZenAttention) | SM120 FP8-f16acc PV & rounded-P softmax normalization | — |

## License

Apache License 2.0. See [LICENSE](LICENSE).
