# FMA-Exact

[![CI](https://github.com/nylxiperia/fma-exact/actions/workflows/ci.yml/badge.svg)](https://github.com/nylxiperia/fma-exact/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/fma-exact.svg)](https://pypi.org/project/fma-exact/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://pypi.org/project/fma-exact/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/nylxiperia/fma-exact/blob/main/LICENSE)

Exact, intermediate-rounding-aware synthesis and certification of discrete low-precision FMA polynomial programs (`BF16`, `FP16`, OCP `FP8 E4M3` and `E5M2`) under round-to-nearest-ties-to-even at every arithmetic instruction. A dependency-free Rust core evaluates, contracts, and searches Horner, Estrin, and branch-free `lop3` schedules; Python provides 80-decimal-digit Arb reference enclosures, independent rational `Fraction` replay, and a 230-line standalone certificate checker; Lean 4 formalizes the soundness of the abstract monotone certificate calculus.

[Preprint PDF](paper/fma-exact.pdf) · [Phase 2 report](results/phase2_report.md) · [Phase 2 JSON](results/phase2_summary.json) · [Proof trees](results/certs/) · [Lean 4 proofs](lean/FmaExact.lean) · [RTX 5070 microbench](results/gpu_microbench.json) · [Phase 1 tables](results/phase1_report.md) · [Proof method](docs/certification.md) · [Upstream attribution](benchmarks/reference/ATTRIBUTION.md) · [MIT License](LICENSE)

## Quickstart (Python library & CLI — `v0.2.0`)

`fma-exact` ships a compiled Rust core (`PyO3` + `abi3` wheel) with **zero mandatory Python runtime dependencies**. Pure-Python 60-digit outward-rounded interval enclosures handle built-in certificate generation and verification out of the box (install `fma-exact[certified]` to use `python-flint`/Arb at 80 digits).

```bash
pip install fma-exact
# Optional 80-digit Arb backend:
pip install "fma-exact[certified]"
```

### Python API

```python
import math
import fma_exact

# 1. Synthesize and certify a globally optimal BF16 exp2 polynomial + emit Blackwell PTX
res = fma_exact.synthesize("exp2", (0.0, 0.99609375), fmt="bf16", degree=3, certify=True)
print(res.summary())
assert res.verify("exp2")["ok"]       # bit-exact Python Fraction replay
assert res.verify_cert()["ok"]        # independent Level-3 FMA1 refutation check
ptx = res.to_ptx("sm_120")            # packed fma.rn.bf16x2 PTX (sm_80 / sm_90 / sm_120)
triton_code = res.to_triton()         # Triton inline_asm_elementwise kernel

# 2. Any custom Python callable over arbitrary asymmetric or negative domains
res_custom = fma_exact.synthesize(
    lambda x: math.log1p(math.exp(x)),
    domain=(-1.5, 2.0),
    fmt="bf16",
    degree=3,
    shape="general_horner",
)
print(res_custom.hex_coeffs, res_custom.max_error)

# 3. Globally nondecreasing (monotone) synthesis
res_mono = fma_exact.synthesize(
    "sigmoid", (-4.0, 4.0), fmt="bf16", degree=3, shape="centered_odd", monotone=True
)
assert res_mono.verify("sigmoid")["decreases"] == 0
```

### CLI

```bash
# 1. Built-in function + Level-3 .cert saved to disk + Blackwell PTX
fma-exact synth --fn exp2 --domain 0,0.99609375 --fmt bf16 --degree 2 --certify --cert-out exp2_bf16_d2.cert --ptx sm_120

# 2. Custom safe math expression (use --domain=-lo,hi for negative lower bounds)
fma-exact synth --expr "1 / (1 + exp(-x))" --domain=-2,2 --fmt e4m3 --degree 3 --mono

# 3. Verify any FMA1 .cert file independently
fma-exact verify-cert results/certs/exp2_bf16_d2_horner.cert

# 4. List supported formats, shapes, trees, and built-in functions
fma-exact list
```

## Key results

- **Suite A (32/32 improvements vs `arXiv:2610.00049` and `Sollya fpminimax`)**: On all 32 native BF16 activation entries (8 forward/backward families, degrees 3–6), `fma-exact` improves over both native baselines (overall median gain **1.429×** over the stronger baseline; all 16 D3–D4 entries `PROVEN_GLOBAL_OPTIMAL`, all 16 D5–D6 entries `PROVEN_OPTIMAL_IN_BOX`). Under native BF16 FMA replay, published `Sollya` coefficients blow up by up to **154.0×** across Suite A (`gelu_fwd` D6, and **43.5×** on `sigmoid_fwd` D6).
- **Monotone 3-FMA BF16 sigmoid (`lop3` free-offset)**: Requiring nondecreasing outputs (zero adjacent decreases) raises single-piece D3 error from `0.008064` (120 decreases) to `0.126254`. Selecting a free right offset via branch-free `lop3` at split `2.25` (or `2.5`) reduces nondecreasing error by **92.748%** to **`0.009156`** (zero decreases), globally certified across all 16,576 nonempty magnitude splits and the signed-cubic split-at-zero alternative.
- **Suite C (28/28 globally certified across 4 formats & Horner vs Estrin)**: Covers BF16, FP16 (up to D4), E4M3, and E5M2 on `exp2`, `rsqrt`, `cos`, and `sin`; Estrin globally outperforms Horner on BF16 RoPE `sin` D3/D4 while reducing dependency depth.
- **Independently checkable Level-3 `.cert` proof trees + Lean 4 soundness**: `scripts/verify_cert.py` (230 lines, zero project imports, pure big-integer FMA + Arb) verified **18/18** certificates (13,808,487 leaves, 22,772,652 compressed bytes) in 31.235 s and rejected 6/6 corruption tests. [lean/FmaExact/](lean/FmaExact/) formally proves `eval_horner_in_interval`, `eval_estrin_in_interval`, `inverse_fma_sound`, `checkCert_sound`, and `two_piece_junction_sound` (Lean `v4.37.1`, stdlib only, zero `sorry`, standard axioms only, verified via `leanchecker`).
- **Blackwell RTX 5070 (`sm_120`) bit parity & pure-operator throughput**: Nine emitted packed-2-lane PTX kernels matched both Rust and Python `Fraction` oracles bit-for-bit across **689,052** in-domain hardware outputs (`sm_80`, `sm_90`, `sm_120` targets, zero mismatches). In strictly in-domain 64× register-resident microbenchmarks (`scripts/bench_gpu_ptx.py`, with 50/50 split and signed inputs for `sigmoid`, verified against 32× scaling), emitted PTX achieves **4.59×** (`sigmoid D3` free), **3.14×** (`exp2 BF16 D2`), **2.21×** (`exp2 FP16 D3`), **1.98×** (`exp2 BF16 D3`), **1.45×** (`sigmoid D3 lop3`, **1.31×** with packed clamp), **1.41×** (`sin D4` Estrin, 5 packed FMAs), and **1.22×** (`tanh D4` + cap) over FP32 scalar SFU with packed 16-bit I/O.

## Environment setup

Requires Rust (`cargo`, edition 2024, zero external crates), Python 3.11+ (tested on 3.14), and optionally Lean `v4.37.1` (`elan`) and Typst 0.15+ (with IBM Plex fonts) for rebuilding proofs and the preprint.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$py = Join-Path $PWD '.venv\Scripts\python.exe'
```

## Verification & reproduction

```powershell
# 1. Build and run all 14 pure-Rust core release tests (zero direct crate dependencies)
cargo build --release -p fma-exact
cargo test --release -p fma-exact

# 1b. Build Python wheel locally and run pytest suite (inside .venv)
& $py -m pip install maturin pytest
.\.venv\Scripts\maturin.exe build --release --out dist
& $py -m pip install --force-reinstall dist\*.whl
& $py -m pytest -v

# 2. Independently replay all 400,000 finite + 2,048 special rational FMA tests
#    and all 167 Phase 1 coefficient tuples (4,194,154 native output encodings)
& $py -B scripts/verify_all.py

# 3. Independently verify all 18 Level-3 .cert proof trees + 6 negative corruption tests
& $py -B scripts/verify_cert.py
& $py -B scripts/verify_cert.py --self-test

# 4. Verify Lean 4 formal soundness theorems with leanchecker
Push-Location lean
lake build
lake env leanchecker -v FmaExact
Pop-Location

# 5. Re-run Phase 1 full synthesis suite (~3 min on 12 threads) and Phase 2 exports
& $py -B scripts/run_phase1_suite.py --threads 12
& $py -B scripts/run_phase2.py --search
& $py -B scripts/run_phase2.py

# 6. Windows NVIDIA GPU bit-parity & pure-operator throughput microbenchmark (via nvcuda.dll)
& $py -B scripts/verify_gpu_ptx.py
& $py -B scripts/bench_gpu_ptx.py

# 7. Regenerate all 4 figures and compile the self-contained Typst preprint
& $py -B scripts/make_figures.py
typst compile --root paper paper/main.typ paper/fma-exact.pdf
```

Note on regeneration scope: `scripts/run_phase2.py --search` re-runs the winning split (`2.25`) and the signed-cubic radius-96 proof; full Phase 1 regeneration overwrites `results/phase1_summary.json` and `results/phase1_report.md`. Hardware scripts require a Windows NVIDIA GPU driver (`nvcuda.dll`); Triton wrappers in [generated/triton_kernels.py](generated/triton_kernels.py) are syntax- and emitter-checked without requiring a local Triton runtime.

## Reading certification statuses

- `PROVEN_GLOBAL_OPTIMAL`: exhaustive strict-improvement query returned UNSAT under rigorous interval target enclosures over all finite free coefficients for the specified domain, schedule, and constraints (50 distinct Phase 1 rows, plus Phase 2 joint split proofs).
- `PROVEN_OPTIMAL_IN_BOX`: UNSAT certified under rigorous interval enclosures within the reported closed ordinal box of radius `R` around each winning coefficient (or with `pin_first=True`; all 16 D5/D6 Suite A rows, `R` in 2–180; signed-cubic negative half `R = 96`). All 57 Phase 1 timed-out sub-calls (53 in D5/D6, 1 in D4, 1 in Suite B, 2 in Suite C) are preserved in [results/phase1_summary.json](results/phase1_summary.json).
- `PROVEN_F64_GLOBAL` / `PROVEN_F64_IN_BOX`: binary64-guided search completed without an independent interval enclosure oracle (for arbitrary Python callbacks without `interval_fn`).
- `HEURISTIC_TIMEOUT` / `INFEASIBLE`: search/proof deadline reached before UNSAT proof, or proven no feasible polynomial exists.

## Repository map

- [crates/fma-exact/src](crates/fma-exact/src) — zero-dependency Rust core (`float.rs`, `schedule.rs`, `interval.rs`, `linear.rs`, `search.rs`, `cert.rs`, `codegen.rs`, `main.rs`).
- [crates/fma-exact-py/src](crates/fma-exact-py/src) — thin `PyO3` (`abi3-py39`) Python bindings compiled via `maturin`.
- [crates/fma-exact/tests/certification.rs](crates/fma-exact/tests/certification.rs) — exhaustive FP8/small-box/asymmetric-domain tests, junction checks, and CLI monotonicity regression tests.
- [lean/](lean/) — Lean 4.37.1 formalization of abstract monotone interval/certificate/junction soundness.
- [python/fma_exact](python/fma_exact) — zero-dependency Python API (`api.py`), built-in interval enclosures (`builtins.py`), standalone `FMA1` certificate verifier (`verify.py`), CLI (`cli.py`), plus paper `oracle.py` and `bench.py`.
- [tests/](tests/) — `pytest` suite covering API, CLI, pure-Python vs Arb interval soundness, `.cert` verification, and live Blackwell dynamic PTX parity.
- [scripts/](scripts/) — Phase 1/2 runners, independent replay/certificate verifiers, RTX 5070 PTX verifier & microbenchmark, and figure generator.
- [benchmarks/reference/](benchmarks/reference/) — unmodified upstream `sollya_device_bf16.json` reference and Apache-2.0 attribution.
- [generated/](generated/) — emitted PTX (`ptx_kernels.ptx`) and Triton (`triton_kernels.py`) kernels.
- [results/](results/) — Phase 1/2 reports, JSON summaries, GPU microbenchmark JSON, and 18 compressed Level-3 `.cert` proof trees.
- [paper/](paper/) — self-contained Typst preprint (`main.typ`, `paper.typ`, `paper.mplstyle`, `refs.bib`, figures, and compiled `fma-exact.pdf`).

## Acknowledgments & AI Assistance

This project was developed with collaborative assistance from **Gemini 4 Neon** and **GPT 6.3 Astra** across SOTA gap analysis, solver and proof-tree design, Rust/Python/Lean 4 implementation, independent cross-model adversarial auditing, Blackwell PTX microbenchmarking, and manuscript preparation. All mathematical results, certificates, and releases were independently verified and approved by the author.

## License

MIT License — see [LICENSE](https://github.com/nylxiperia/fma-exact/blob/main/LICENSE). The unmodified upstream reference baseline in `benchmarks/reference/sollya_device_bf16.json` is redistributed under the Apache License 2.0 (see [benchmarks/reference/ATTRIBUTION.md](https://github.com/nylxiperia/fma-exact/blob/main/benchmarks/reference/ATTRIBUTION.md)).
