# FMA-Exact

[![CI](https://github.com/nylxiperia/fma-exact/actions/workflows/ci.yml/badge.svg)](https://github.com/nylxiperia/fma-exact/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/fma-exact.svg)](https://pypi.org/project/fma-exact/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://pypi.org/project/fma-exact/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/nylxiperia/fma-exact/blob/main/LICENSE)

**Globally certified, intermediate-rounding-aware synthesis of native low-precision FMA polynomial programs (`BF16`, `FP16`, OCP `FP8 E4M3`/`E5M2`) with Level-3 proof trees, Lean 4 soundness, and Blackwell PTX / Triton codegen.**

[Preprint PDF](paper/fma-exact.pdf) · [Proof Trees](results/certs/) · [Lean 4 Proofs](lean/FmaExact.lean) · [B200 Benchmarks](results/b200_benchmarks.json) · [RTX 5070 Benchmarks](results/gpu_microbench.json) · [Certification Method](docs/certification.md)

![Sollya blow-up in native BF16 FMA vs FMA-Exact](paper/figures/fig1_sollya_blowup.png)

![NVIDIA B200 (sm_100) FMA-Exact vs Packed Hardware SFU](paper/figures/fig5_b200_packed_sfu.png)

## Highlights

- **Beats Prior Native Baselines Across the Board**: Improves on all **32/32** BF16 activation benchmarks vs. `arXiv:2610.00049` and `Sollya fpminimax` (**1.429×** median error reduction; all 16 D3–D4 entries proven globally optimal, whereas published `Sollya` coefficients blow up by up to **154×** under native BF16 FMA replay), plus **28/28** globally certified polynomials across `BF16`/`FP16`/`E4M3`/`E5M2` (Horner vs. Estrin).
- **NVIDIA B200 (`sm_100`) Beats Packed Hardware SFU in Both Speed and Accuracy**: On datacenter Blackwell B200 (`sm_100`), hardware packed SFU (`ex2.approx.ftz.bf16x2`, `ex2.approx.f16x2`, `tanh.approx.bf16x2`) saturates at **4.47 Telem/s** on the MUFU pipe. Certified FMA-Exact `exp2` reaches **15.32 Telem/s** (`BF16 D2`, **3.43× faster** and **14.4% lower max error** than `ex2.approx.ftz.bf16x2`, 0 monotonicity decreases), **10.52 Telem/s** (`BF16 D3`, **2.35× faster**, **36.6% lower error**), and **10.53 Telem/s** (`FP16 D3`, **2.36× faster**, **28.2% lower error** than `ex2.approx.f16x2`).
- **Monotone 3-FMA BF16 Sigmoid**: Branch-free `lop3` split-offset synthesis cuts monotone error by **92.75%** (`0.126254` → **`0.009156`**, zero adjacent decreases), globally certified across all 16,576 magnitude splits.
- **Standalone Proof Trees + Lean 4 Soundness**: A 230-line zero-import checker (`scripts/verify_cert.py`) verifies **18/18** compressed Level-3 `.cert` trees (13.8M leaves) in ~31 s; [lean/FmaExact/](lean/FmaExact/) formally proves interval/certificate/junction soundness in pure-Std Lean `v4.37.1` (0 `sorry`, `leanchecker` verified).
- **Live Silicon & Triton Parity Across Datacenter + Consumer Blackwell**: All **9/9** shipped Triton kernels ([generated/triton_kernels.py](generated/triton_kernels.py)) execute on live **NVIDIA B200 (`sm_100`, Triton 3.4.0, CUDA 12.8)** with **0 mismatches** across **229,683** in-domain evaluations against an independent exact integer FMA oracle, complementing **689,052** bit-exact PTX evaluations on RTX 5070 (`sm_120`, `sm_80`/`sm_90`/`sm_120` targets).

## Hardware Benchmarks (NVIDIA B200 `sm_100`)

Measured via [scripts/bench_cloud_gpu.py](scripts/bench_cloud_gpu.py) (raw data in [results/b200_benchmarks.json](results/b200_benchmarks.json), 16.78M elements × 64 register-resident iterations, alternating 7-round CUDA-event medians):

| Kernel | FMA-Exact (T/s) | vs Packed HW SFU | vs FP32 SFU | Max Abs Error (FMA-Exact vs HW SFU) | Monotone Decr. |
| --- | ---: | ---: | ---: | --- | ---: |
| `exp2_bf16_d2` (2 FMAs) | **15.32** | **3.43×** (`ex2.approx.ftz.bf16x2`) | 3.40× | **0.00669** vs `0.00781` (**−14.4%**) | **0** |
| `exp2_bf16_d3` (3 FMAs) | **10.52** | **2.35×** (`ex2.approx.ftz.bf16x2`) | 2.34× | **0.00495** vs `0.00781` (**−36.6%**) | **0** |
| `exp2_fp16_d3` (3 FMAs) | **10.53** | **2.36×** (`ex2.approx.f16x2`) | 2.34× | **0.00070** vs `0.00098` (**−28.2%**) | **0** |
| `sigmoid_bf16_d3` (free) | **10.89** | **2.43×** (`tanh.approx`-sigmoid) | 4.96× | `0.00806` vs `0.00391` | 120 |
| `swish_bf16_d3` (4 FMAs) | **8.50** | **1.91×** (`tanh.approx`-SiLU) | 3.92× | `0.02757` vs `0.01672` | 137 |
| `tanh_bf16_d4` (+ `min.bf16x2`) | **6.52** | **1.46×** (`tanh.approx.bf16x2`) | 1.45× | `0.01016` vs `0.00391` | 90 |
| `sin_bf16_d4_estrin` (5 FMAs) | **6.40** | — | 1.43× | `0.00310` | — |
| `sigmoid_bf16_d3_offset` (`set.ge` + `lop3`) | **4.05** | `0.90×` (`tanh.approx`-sigmoid) | 1.84× | `0.00916` vs `0.00391` | **0** |

**Fused Triton Kernel Engineering Notes (B200 `sm_100`)**:
- **Standalone SwiGLU (`[8192, 14336]` BF16)**: Fused Triton kernels saturate B200 HBM3e bandwidth (~**7.0 TB/s**, **1.99×–2.02×** faster than PyTorch eager `0.202 ms` → `0.101 ms`) regardless of activation choice (`fp32_sfu` / `psfu_tanh` / `fma_exact_d3`); arithmetic savings matter when fused into a **GEMM epilogue** or SFU-bound attention loop, not an HBM-bound standalone elementwise pass.
- **Standard Causal Triton FlashAttention (`8×32×4096×128`)**: Replacing `ex2.approx` with range-reduced FMA-Exact `exp2` **reduces end-to-end attention output error** vs. packed hardware SFU (`mean_err`: **`9.6e-5`** vs. `1.35e-4` in BF16; **`1.12e-5`** vs. `1.67e-5` in FP16, closely tracking FP32 SFU). However, inside a non-warp-specialized FP32-accumulator Triton kernel (453 TFLOP/s), converting `FP32 → BF16x2/FP16x2` + software range reduction + unpacking back to `FP32` adds register-packing overhead (`0.70×` / `0.67×`), confirming that packed 16-bit FMA polynomials deliver their 2×–3.4× speedup when operands **stay in native packed 16-bit registers** (as in CUTLASS/CuTe epilogues or warp-specialized FlashAttention-4 pipelines).
- **Monotone `lop3` Sigmoid Trade-off**: On `sm_90`/`sm_100` when the SFU is uncontended, `0.5 * tanh.approx.bf16x2(0.5 * x) + 0.5` is slightly faster (`4.47` vs. `4.05 T/s`) and lower error than 2-piece `lop3` (`set.ge`); `lop3` remains valuable on `sm_80` (A100, which lacks `tanh.approx.bf16x2`), under heavy SFU contention, or when exact bit-reproducible cross-architecture FMA semantics are required.

## Installation

Ships a prebuilt zero-dependency Rust (`PyO3` + `abi3`) wheel with built-in 60-digit interval enclosures:

```bash
pip install fma-exact
# Optional 80-digit Arb backend (python-flint):
pip install "fma-exact[certified]"
```

## Quickstart

### Python API

```python
import math
import fma_exact

# Synthesize, certify, and emit Blackwell PTX + Triton code
res = fma_exact.synthesize("exp2", (0.0, 0.99609375), fmt="bf16", degree=3, certify=True)
print(res.summary())
assert res.verify("exp2")["ok"]       # bit-exact rational Fraction replay
assert res.verify_cert()["ok"]        # independent Level-3 FMA1 certificate check
ptx = res.to_ptx("sm_120")            # packed fma.rn.bf16x2 PTX (sm_80 / sm_90 / sm_120)
triton_code = res.to_triton()

# Custom callable over arbitrary asymmetric/negative domains
res_custom = fma_exact.synthesize(
    lambda x: math.log1p(math.exp(x)),
    domain=(-1.5, 2.0), fmt="bf16", degree=3, shape="general_horner",
)

# Globally nondecreasing (monotone) synthesis
res_mono = fma_exact.synthesize(
    "sigmoid", (-4.0, 4.0), fmt="bf16", degree=3, shape="centered_odd", monotone=True
)
assert res_mono.verify("sigmoid")["decreases"] == 0
```

### CLI

```bash
fma-exact synth --fn exp2 --domain 0,0.99609375 --fmt bf16 --degree 2 --certify --cert-out exp2_bf16_d2.cert --ptx sm_120
fma-exact synth --expr "1 / (1 + exp(-x))" --domain=-2,2 --fmt e4m3 --degree 3 --mono
fma-exact verify-cert results/certs/exp2_bf16_d2_horner.cert
fma-exact list
```

## Certification Statuses

| Status | Meaning |
| --- | --- |
| `PROVEN_GLOBAL_OPTIMAL` | Exhaustive strict-improvement query proven UNSAT under rigorous interval enclosures across all finite free coefficients |
| `PROVEN_OPTIMAL_IN_BOX` | UNSAT certified within the reported closed ordinal box of radius `R` around the winning tuple |
| `PROVEN_F64_GLOBAL` / `IN_BOX` | Binary64-guided search completed without an independent interval enclosure oracle |
| `HEURISTIC_TIMEOUT` / `INFEASIBLE` | Search deadline reached before UNSAT proof, or proven infeasible |

## Reproducing Proofs & Benchmarks

Requires Rust (`cargo`, edition 2024, zero external crates for `fma-exact`) and Python 3.11+ (optional: Lean `v4.37.1`, Typst 0.15+, Windows NVIDIA driver for GPU scripts):

```bash
# Rust core + Python test suite
cargo test --release -p fma-exact
pytest -v

# Independent rational replay & Level-3 certificate verification
python -B scripts/verify_all.py
python -B scripts/verify_cert.py --self-test

# Lean 4 soundness check
(cd lean && lake build && lake env leanchecker -v FmaExact)

# Full synthesis benchmarks, GPU PTX verification (NVIDIA), and Typst preprint
python -B scripts/run_phase1_suite.py --threads 12
python -B scripts/run_phase2.py --search && python -B scripts/run_phase2.py
python -B scripts/verify_gpu_ptx.py && python -B scripts/bench_gpu_ptx.py
typst compile --root paper paper/main.typ paper/fma-exact.pdf
```

## Repository Layout

- [`crates/fma-exact/`](crates/fma-exact/) & [`crates/fma-exact-py/`](crates/fma-exact-py/) — zero-dependency Rust synthesis/certification core and `PyO3` bindings
- [`python/fma_exact/`](python/fma_exact/) — Python API, built-in interval enclosures, standalone `FMA1` verifier, and CLI
- [`lean/`](lean/) — Lean 4.37.1 formalization of interval/certificate/junction soundness
- [`results/`](results/) & [`generated/`](generated/) — benchmark reports, 18 Level-3 `.cert` proof trees, and emitted PTX/Triton kernels
- [`paper/`](paper/) & [`benchmarks/reference/`](benchmarks/reference/) — self-contained Typst preprint (`fma-exact.pdf`) and upstream Sollya reference baseline

## Acknowledgments & AI Assistance

Developed with collaborative assistance from **Gemini 4 Neon** and **GPT 6.3 Astra** across SOTA gap analysis, solver and proof-tree design, Rust/Python/Lean 4 implementation, independent cross-model adversarial auditing, Blackwell PTX microbenchmarking, and manuscript preparation. All mathematical results, certificates, and releases were independently verified and approved by the author.

## License

MIT License — see [LICENSE](https://github.com/nylxiperia/fma-exact/blob/main/LICENSE). The unmodified upstream reference baseline in `benchmarks/reference/sollya_device_bf16.json` is redistributed under the Apache License 2.0 (see [benchmarks/reference/ATTRIBUTION.md](https://github.com/nylxiperia/fma-exact/blob/main/benchmarks/reference/ATTRIBUTION.md)).
