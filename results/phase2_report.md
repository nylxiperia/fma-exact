# FMA-Exact | Phase 2, Track 1

The best monotone three-FMA sigmoid reached **0.009156047817423718** maximum absolute error. The independent proof covers both requested forms. All **18 certificates passed**, and the RTX 5070 matched both CPU implementations on **689,052** in-domain outputs across three PTX targets.

[Machine-readable results](phase2_summary.json) · [Reproduction commands](../README.md) · [Certificate format](../docs/certification.md)

## 1. BF16 sigmoid on [−6, 6]

All comparisons use 33,154 encodings, including both zeros. A monotone result has zero adjacent decreases in increasing signed input order. Plateaus are allowed.

| Schedule | Split | Maximum absolute error | Decreases | Proof scope |
| --- | ---: | ---: | ---: | --- |
| Phase 1 centered, unconstrained | — | 0.008064471299374428 | 120 | Global |
| Phase 1 centered, monotone | — | 0.1262536246782093 | 0 | Global |
| Phase 1 fixed 0.5 on both pieces | 2.25 | 0.1223046671 | 0 | Fixed split |
| Free offset, mixed cubic and quadratic | 2.25 | **0.009156047817423718** | **0** | Global over the two forms below |
| Independent signed cubics | 0 | 0.1041995022699435 | 0 | Radius 96 on the negative side |

The mixed schedule reduces the monotone single-piece error by **92.748%**. Its error is **13.536%** above the unconstrained single-piece minimum. The maximum occurs at x = 229/128 (0x3fe5), where the output is 217/256 (0x3f59). The exact error is σ(229/128) − 217/256. The 80-digit Arb computation gives 0.00915604781742371780534568 rounded to 24 significant digits.

### Winning program

For u = |x| choose the following operands with one packed mask and four `lop3.b32` instructions. The same three instructions then evaluate `fma(scale, fma(u, fma(u, C, B), A), 0.5)`. Each FMA rounds once to BF16.

| Region | A | B | C | scale |
| --- | --- | --- | --- | --- |
| u < 2.25 | 0x3e91 | 0xbd62 | 0x3b63 | x |
| u ≥ 2.25 | 0x3e7c | 0x3dbb | 0xbc06 | copysign(1, x) |

A is the left linear coefficient or the right free offset. At the positive join outputs rise from 0.8984375 to 0.91015625. In signed order the negative join rises from 0.08984375 to 0.10302734375. Both zeros produce 0.5. The endpoints produce 0 and 1.

**Complement symmetry.** The two unrounded final FMA arguments give complementary real results. Rounding each side independently breaks exact complementarity for 752 of 16,577 magnitudes. The maximum absolute deviation of the sum from one is 0.001953125. The optimization enforces the specified FMA program and nondecrease. An additional equality constraint on the rounded pair would define a different problem.

### What is certified

The [joint proof](certs/sigmoid_fwd_bf16_d3_offset.cert) refutes strict improvement over every finite BF16 tuple in the mixed form, with every nonempty native magnitude split. It also excludes improvement by two independent cubics evaluated on signed x with the split at zero. The proof makes no claim about arbitrary three-FMA programs, range reductions, or other signed thresholds.

There are 16,576 nonempty magnitude splits. If s ≤ 2.15625 (0x400a), every such program uses its right triple throughout [2.15625, 6] in magnitude. The proof eliminates that triple even without constraints below 2.15625. For larger s the shared left interval is [0, 2.15625]. Its triple is also impossible under strict improvement. For signed cubics, the positive side alone cannot improve the mixed result. The full-domain winner supplies the matching upper bound.

Separate fixed-split searches gave the following results. The Rust solver returned UNSAT for stricter Arb goals at each split. The optimization calls at 3 and 3.5 hit their six-second limits before those separate proof calls. The independent joint tree establishes the minimum across splits. It does not certify each higher fixed-split error separately.

| Magnitude split | 1.5 | 1.75 | 2 | 2.25 | 2.5 | 2.75 | 3 | 3.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Error | 0.02627953 | 0.01913420 | 0.01066885 | 0.00915605 | 0.00915605 | 0.01360958 | 0.04413698 | 0.07270505 |

### Signed cubic experiment

Each region evaluates `fma(x, fma(x, fma(x, c3, c2), c1), c0)`. Both zeros take the nonnegative piece. The four coefficients in increasing power order are `3ee6 3e0c 3c55 3a4f` for x < 0 and `3f0a 3e68 bd31 3b52` for x ≥ 0. This candidate reaches −0.0751953125 at −6 and 1.0390625 at 6. The objective has no output-range restriction or clipping.

Searching the negative half as −P(−u) reflects the even coefficients and the goal intervals. The Rust solver proved UNSAT for strict improvement within 96 ordinal steps of each negative-side coefficient, allowing any positive-side coefficients. An unrestricted negative-side proof timed out at 90 s after 30,174,374 nodes. The signed-only optimum remains open. This timeout does not affect the separate joint proof.

## 2. Level-3 proof replay

[verify_cert.py](../scripts/verify_cert.py) verified **18/18** self-contained files in **31.2347 s** wall time using six workers. Per-file times overlap. Compressed size totals **22,772,652 bytes**. Of **13,808,487 leaves**, 10,514,991 exclude a forward interval and 3,293,496 prove a monotonicity conflict. Every internal node is an explicit partition. The exporter splits through the final coefficient whenever needed.

The checker imports no project code. It reconstructs the reference targets with Arb, checks the winner on the complete input domain and evaluates box corners with exact integer round-to-nearest-even FMA. No linear relaxation, pair contraction, inverse solver, CEGIS state or saved goal is trusted. Six negative checks rejected truncation, trailing data, an invalid midpoint, false forward and monotonicity leaves, and an unknown tag.

| Certificate | Bytes | Leaves | Mono conflicts | Replay s |
| --- | ---: | ---: | ---: | ---: |
| [cos_bf16_d3_horner](certs/cos_bf16_d3_horner.cert) | 236,590 | 144,984 | 0 | 1.8130 |
| [exp2_bf16_d2_horner](certs/exp2_bf16_d2_horner.cert) | 1,629 | 627 | 0 | 0.1216 |
| [exp2_bf16_d3_horner](certs/exp2_bf16_d3_horner.cert) | 27,459 | 12,113 | 0 | 0.2785 |
| [exp2_e4m3_d2_horner](certs/exp2_e4m3_d2_horner.cert) | 303 | 87 | 0 | 0.0019 |
| [exp2_e4m3_d3_horner](certs/exp2_e4m3_d3_horner.cert) | 1,904 | 856 | 0 | 0.0077 |
| [exp2_e5m2_d2_horner](certs/exp2_e5m2_d2_horner.cert) | 357 | 112 | 0 | 0.0018 |
| [exp2_fp16_d2_horner](certs/exp2_fp16_d2_horner.cert) | 615 | 194 | 0 | 0.1053 |
| [exp2_fp16_d3_horner](certs/exp2_fp16_d3_horner.cert) | 9,400 | 4,013 | 0 | 0.1721 |
| [rsqrt_bf16_d2_estrin](certs/rsqrt_bf16_d2_estrin.cert) | 64,236 | 28,116 | 0 | 0.2964 |
| [rsqrt_bf16_d2_horner](certs/rsqrt_bf16_d2_horner.cert) | 56,107 | 24,613 | 0 | 0.2468 |
| [rsqrt_bf16_d3_estrin](certs/rsqrt_bf16_d3_estrin.cert) | 4,181,617 | 2,503,956 | 0 | 22.3770 |
| [rsqrt_bf16_d3_horner](certs/rsqrt_bf16_d3_horner.cert) | 6,020,337 | 3,622,375 | 0 | 30.5600 |
| [sigmoid_fwd_bf16_d3_horner](certs/sigmoid_fwd_bf16_d3_horner.cert) | 26,828 | 11,642 | 0 | 0.4369 |
| [sigmoid_fwd_bf16_d3_horner_mono](certs/sigmoid_fwd_bf16_d3_horner_mono.cert) | 5,486,082 | 3,411,738 | 3,185,996 | 23.5343 |
| [sigmoid_fwd_bf16_d3_offset](certs/sigmoid_fwd_bf16_d3_offset.cert) | 684,917 | 353,026 | 107,500 | 4.1753 |
| [sin_bf16_d3_horner](certs/sin_bf16_d3_horner.cert) | 1,064,426 | 614,534 | 0 | 6.7613 |
| [tanh_fwd_bf16_d3_horner](certs/tanh_fwd_bf16_d3_horner.cert) | 46,321 | 21,460 | 0 | 0.4506 |
| [tanh_fwd_bf16_d4_horner](certs/tanh_fwd_bf16_d4_horner.cert) | 4,863,524 | 3,054,041 | 0 | 27.4065 |

## 3. Blackwell hardware parity

The Windows CUDA driver (API 13.5) JIT-compiled the [PTX](../generated/ptx_kernels.ptx) using `cuModuleLoadDataEx`. All three targets, `sm_80`, `sm_90` and `sm_120`, ran on one **NVIDIA GeForce RTX 5070 Laptop GPU** with compute capability 12.0. No Ampere or Hopper hardware was tested. The [driver script](../scripts/verify_gpu_ptx.py) needs neither nvcc nor PyTorch.

Each target covered **229,684** kernel-input pairs with **100.000%** three-way bit parity. The GPU, Rust integer emulator and independent Python Fraction oracle agreed on every in-domain bit pattern. The test shuffles inputs before packing to exercise independent lane masks. The three-target run took 3.3297 s including oracle work and JIT. This is a correctness measurement, with no throughput claim.

| Kernel | Domain | Inputs per target | Mismatches across targets |
| --- | --- | ---: | ---: |
| BF16 exp2 D2 | [0, 1) | 16,256 | 0 |
| BF16 exp2 D3 | [0, 1) | 16,256 | 0 |
| FP16 exp2 D3 | [0, 1) | 15,360 | 0 |
| BF16 capped tanh D4 | [−2.75, 2.75] | 32,866 | 0 |
| BF16 sigmoid D3, unconstrained | [−6, 6] | 33,154 | 0 |
| BF16 sigmoid D3, monotone | [−6, 6] | 33,154 | 0 |
| BF16 sigmoid D3, free offset | [−6, 6] | 33,154 | 0 |
| BF16 sigmoid D3, signed | [−6, 6] | 33,154 | 0 |
| BF16 sine D4 Estrin | [0, π/2] | 16,330 | 0 |

The [Triton kernels](../generated/triton_kernels.py) use the same inline PTX bodies with one packed int32 word per element. Python syntax and consistency with the emitter passed. Triton was unavailable in the supplied environment, so its compiler and runtime were not exercised.

## Regression checks

All nine release tests passed, including exhaustive FP8 comparisons for both junction forms. Phase 1 verification passed 400,000 rational FMA tests, 2,048 special cases and 4,194,154 native output comparisons across 67 rows and 167 tuples. The Rust workspace remains dependency-free.
