# FMA-Exact

[![CI](https://github.com/nylxiperia/fma-exact/actions/workflows/ci.yml/badge.svg)](https://github.com/nylxiperia/fma-exact/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/fma-exact.svg)](https://pypi.org/project/fma-exact/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://pypi.org/project/fma-exact/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/nylxiperia/fma-exact/blob/main/LICENSE)

**Globally certified, intermediate-rounding-aware synthesis of native low-precision FMA polynomial programs (`BF16`, `FP16`, OCP `FP8 E4M3`/`E5M2`) with Level-3 proof trees, Lean 4 soundness, and Blackwell PTX / Triton codegen.**

[Preprint PDF](paper/fma-exact.pdf) · [Proof Trees](results/certs/) · [Lean 4 Proofs](lean/FmaExact.lean) · [GPU Benchmarks](results/gpu_microbench.json) · [Certification Method](docs/certification.md)

## Highlights

- **Beats Prior Native Baselines Across the Board**: Improves on all **32/32** BF16 activation benchmarks vs. `arXiv:2610.00049` and `Sollya fpminimax` (**1.429×** median error reduction; all 16 D3–D4 entries proven globally optimal, whereas published `Sollya` coefficients blow up by up to **154×** under native BF16 FMA replay), plus **28/28** globally certified polynomials across `BF16`/`FP16`/`E4M3`/`E5M2` (Horner vs. Estrin).
- **Monotone 3-FMA BF16 Sigmoid**: Branch-free `lop3` split-offset synthesis cuts monotone error by **92.75%** (`0.126254` → **`0.009156`**, zero adjacent decreases), globally certified across all 16,576 magnitude splits.
- **Standalone Proof Trees + Lean 4 Soundness**: A 230-line zero-import checker (`scripts/verify_cert.py`) verifies **18/18** compressed Level-3 `.cert` trees (13.8M leaves) in ~31 s; [lean/FmaExact/](lean/FmaExact/) formally proves interval/certificate/junction soundness in pure-Std Lean `v4.37.1` (0 `sorry`, `leanchecker` verified).
- **Blackwell RTX 5070 (`sm_120`) Hardware Parity & Speedup**: Nine emitted packed-2-lane PTX kernels match Rust and rational Python oracles bit-for-bit across **689,052** outputs (`sm_80`/`sm_90`/`sm_120`, 0 mismatches), achieving up to **4.59×** (`sigmoid D3`), **3.14×** (`exp2 BF16 D2`), **2.21×** (`exp2 FP16 D3`), and **1.41×** (`sin D4` Estrin) over FP32 scalar SFU.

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
