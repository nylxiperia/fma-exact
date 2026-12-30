# FMA-Exact: Architecture & Phase 1 Specification

## Vision

`fma-exact` is an exact, intermediate-rounding-aware mathematical optimizer and certifier for native low-precision FMA polynomial programs (`fma.rn.bf16`, `fma.rn.f16`, and OCP FP8 `E4M3`/`E5M2`).

Classical minimax tools (`Sollya fpminimax`, `RLibm`, FP64 least squares) optimize in real or FP64 arithmetic and ignore intermediate low-precision FMA rounding—causing up to **154.0× error blow-up** across Suite A (`gelu_fwd` D6, and 43.5× on `sigmoid_fwd` D6) when replayed in native `fma.rn.bf16` (verified directly on `arXiv:2610.00049`'s published `sollya_device_bf16.json`). `fma-exact` optimizes directly over discrete target-format coefficients under bit-exact native FMA semantics, returning globally certified optima or provable lower bounds (UNSAT certificates).

## Phase 1 Core Architecture

### 1. Bit-Exact Low-Precision Arithmetic (`crates/fma-exact/src/float.rs`)
Pure Rust `std` (zero external crate dependencies), exact 64-bit integer mantissa/exponent alignment bounded at 38 positions (preserving exact midpoint perturbation direction) with RN-ties-to-even rounding and zero double-rounding:
- `BF16` (1-8-7: 7 stored fraction bits, 8-bit normal significand, bias 127, subnormals, IEEE RN-ties-to-even)
- `FP16` (1-5-10: 10 stored fraction bits, 11-bit normal significand, bias 15, subnormals, IEEE RN-ties-to-even)
- `FP8E4M3` (OCP 1-4-3: 3 stored fraction bits, bias 7, subnormals, no Inf, NaN `0x7F`/`0xFF`, finite saturation at ±448)
- `FP8E5M2` (OCP 1-5-2: 2 stored fraction bits, bias 15, subnormals, IEEE-style Inf/NaN)

Every format exposes:
- `fma_rn(a, b, c)`, `mul_rn(a, b)`, `add_rn(a, b)`
- Monotonic ordered integer encoding `to_ord(bits)` / `from_ord(ord)` across all finite values
- Exact backward FMA inversion `inverse_fma(u, c, target_span)` via exact binary search over `ord`
- Verified against 100,000 adversarial rational `fractions.Fraction` fuzz tests plus 512 special cases per format (402,048 total).

### 2. Execution Schedules (`crates/fma-exact/src/schedule.rs`)
Support exact bit-level forward evaluation AND backward interval inversion for:
- **Horner shapes matching `arXiv:2610.00049` (`benchmarks/reference/sollya_device_bf16.json`)**:
  - `centered_odd`: `fma(copysign(u, x), Horner(u; c_1..c_D), 0.5)` (used by `sigmoid_fwd`, `swish_bwd`, `gelu_bwd`)
  - `tanh_capped` (and uncapped `odd_factorized`): `copysign(min(abs(mul_rn(u, Horner(u; c_1..c_D))), 1.0), x)` (used by `tanh_fwd`; magnitude cap of 1 inferred from the paper's D4 real-arithmetic reference)
  - `even`: `Horner(u; c_0..c_D)` (used by `sigmoid_bwd`, `tanh_bwd`)
  - `x_times_centered_odd`: `mul_rn(x, fma(copysign(u, x), Horner(u; c_1..c_D), 0.5))` (used by `swish_fwd`, `gelu_fwd`)
  - `exp2_unit`: `fma(u, Horner(u; c_1..c_D), 1.0)` on $u \in [0, 1)$
  - `general_horner`: `Horner(u; c_0..c_D)` on $[a, b]$ (used by `rsqrt`, `log2`, `sin`, `cos`)
- **2-Piece Branch-Free `lop3` Piecewise Horner**:
  - Split at threshold $s \in \mathbb{F}$ (`u < s` uses piece 0, `u >= s` uses piece 1), optional nondecreasing monotonicity across the junction ($p_0(s^-) \le p_1(s)$).
- **Estrin Parallel Tree** (for D2 / D3 / D4).

### 3. Exact Search & Certification Kernel (`crates/fma-exact/src/interval.rs`, `linear.rs`, `search.rs`, `cert.rs`)
- **Exact Bidirectional Interval Propagation (HC4 Contractor)** + outward-rounded pairwise strip elimination + Neumaier fixed-point linear enclosure (`c = P b + (I - P A) c`).
- **Multi-Threaded Branch-and-Bound (`std::thread`)** with CEGIS witness expansion.
- **Level-3 Refutation Certificate Export (`cert.rs`)** verified independently by `scripts/verify_cert.py`.
- **Strict Honesty Labels**: `PROVEN_GLOBAL_OPTIMAL`, `PROVEN_OPTIMAL_IN_BOX`, `IMPROVED_INCUMBENT`.
