#import "paper.typ": paper, theorem, lemma, definition, algorithm, remark, proof, qed

#show: paper.with(
  title: [FMA-Exact: Globally Certified Optimal Synthesis of Native Low-Precision FMA Polynomial Programs],
  short-title: [FMA-Exact: Certified Native Low-Precision FMA Synthesis],
  authors: (
    (
      name: "Yifan Zhang",
      affiliation: "School of Computer Science, Beijing University of Posts and Telecommunications",
      email: "zhangyifan2025@bupt.edu.cn",
      orcid: "0009-0004-8686-7306",
    ),
  ),
  date: datetime(year: 2027, month: 1, day: 2),
  abstract: [
    Modern GPU architectures scale packed low-precision fused multiply--add (FMA) throughput far faster than special-function units (SFUs), making short native BF16 and FP16 polynomial programs practical replacements for transcendental activations and attention exponentials. Yet classical minimax tools (`Sollya fpminimax`, `RLibm`, and endpoint-constrained FP64 least squares) optimize in real or double-precision arithmetic while ignoring intermediate low-precision FMA rounding. Replaying published `Sollya` coefficients from a recent Blackwell GB200 study (`arXiv:2610.00049`) under bit-exact `fma.rn.bf16` semantics exposes up to a *154.0×* error blow-up across the 32-task activation suite (`gelu_fwd` D6; 46.4× on `swish_fwd` D6; 43.5× on `sigmoid_fwd` D6), where higher-degree polynomials degrade below lower-degree ones. We present *FMA-Exact*, a dependency-free Rust core and Python/Lean certification framework that synthesizes provably optimal discrete polynomial programs directly under bit-exact native FMA semantics (BF16, FP16, OCP FP8 E4M3/E5M2) across Horner, Estrin, and branch-free `lop3` piecewise schedules. Our engine combines bidirectional HC4 interval propagation, exact single-variable backward FMA inversion, outward-rounded pairwise strip elimination, and a rigorous Neumaier fixed-point linear enclosure inside multi-threaded CEGIS branch-and-bound. Across all 32 BF16 activation benchmarks of `arXiv:2610.00049` (8 forward/backward families, degrees 3--6), FMA-Exact improves over both the paper's coefficients and `Sollya fpminimax` on *32/32* entries (overall median gain 1.429× over the stronger native baseline; all 16 D3--D4 entries globally certified, all 16 D5--D6 entries box-certified). On nondecreasing (zero-decrease) 3-FMA BF16 sigmoid, we prove a single-piece lower bound of `0.12625` and reduce the error by *92.75%* (`0.00916`, zero decreases) via a free-offset branch-free `lop3` schedule globally certified across all 16,576 nonempty magnitude splits and the signed-cubic split-at-zero alternative. For 18 representative tasks, FMA-Exact exports self-contained Level-3 refutation trees (`.cert`) verified from scratch by an independent 230-line integer checker, while Lean 4.37.1 machine-checks the soundness of the abstract monotone certificate calculus (`--leanchecker`, zero `sorry`, standard axioms only). Finally, nine emitted PTX and Triton kernels achieve 100.000% bit-exact oracle agreement across 689,052 hardware evaluations on an NVIDIA RTX 5070 (`sm_120`) and 229,683 live Triton evaluations on a datacenter NVIDIA B200 (`sm_100`). On B200, where packed hardware SFU instructions (`ex2.approx.ftz.bf16x2`, `ex2.approx.f16x2`, `tanh.approx.bf16x2`) saturate at 4.47 Telem/s, certified FMA-Exact `exp2` reaches 15.32 Telem/s (3.43× faster and 14.4%--36.6% lower max error than packed hardware `ex2.approx`, zero decreases), alongside transparent fused Triton SwiGLU and FlashAttention evaluations clarifying native 16-bit register residency requirements.
  ],
  keywords: ("Low-Precision Arithmetic", "BF16/FP16/FP8 FMA", "Exact Polynomial Synthesis", "Formal Certification", "Lean 4", "GPU PTX"),
  theme: "classic",
  lang: "en",
  paper-size: "a4",
)

= Introduction

Across recent GPU generations—most visibly on NVIDIA Blackwell—packed low-precision matrix and fused multiply--add (`fma.rn.bf16x2`, `fma.rn.f16x2`) throughput has scaled far faster than transcendental special-function units (SFUs). Recent work on GB200 LLM kernels @hu2026fast demonstrated that replacing native transcendental evaluations with short packed BF16/FP16 polynomial programs improves complete training-step throughput by 2.7% for dense SiLU, 2.9% for tanh-softcapped attention, 8.0% for routed-expert SwiGLU, and 0.3% (7.4% attention forward) for sigmoid attention, alongside separate fractional $2^f$ studies in FlashAttention-4.

Synthesizing accurate *native low-precision FMA* programs, however, exposes a mathematical barrier that classical approximation tools do not address. Minimax libraries such as `Sollya fpminimax` @chevillard2010sollya constrain polynomial coefficients to finite precision via LLL lattice reduction, yet still minimize approximation error in *real arithmetic*. Correctly rounded elementary-function generators target a different regime: `RLibm` @lim2021rlibm @park2025rlibm formulates linear programs over rounding intervals for higher-precision evaluation (such as FP64 or double-double, including rounding-mode-independent polynomials), while `CORE-MATH` @sibidanov2022coremath combines function-specific approximations, accurate fallback paths, and hard-to-round case analysis for correctly rounded standard math libraries. Conversely, evolutionary search frameworks such as `AutoNumerics-Zero` @real2026autonumerics explore executable low-precision programs directly, but provide neither optimality proofs nor infeasibility certificates.

When a polynomial fitted in real arithmetic is executed through a chain of native `fma.rn.bf16` instructions—each rounding its intermediate accumulator to 7 stored fraction bits (8 bits of normal significand precision)—alternating large coefficients incur severe intermediate cancellation. Replaying the published `Sollya fpminimax` coefficients from `arXiv:2610.00049`'s official artifact under bit-exact `fma.rn.bf16` semantics exposes an error blow-up of up to *154.0×* across the 32-task activation suite (`gelu_fwd` D6: `0.000251` real vs `0.03868` native BF16; `swish_fwd` D6: 46.4×; `sigmoid_fwd` D6: 43.5×, `0.000239` vs `0.01041`; `tanh_fwd` D6: 19.5×, `0.000957` vs `0.01863`, see @fig-blowup). Moreover, both published BF16 sigmoid D3 baselines (`arXiv:2610.00049` and `Sollya`, which quantize to the same native tuple) suffer *119* adjacent non-monotonicity regressions under native rounding.

#figure(
  image("figures/fig1_sollya_blowup.pdf", width: 93%),
  caption: [(a) Ratio of actual native `fma.rn.bf16` error to real-arithmetic error claimed by `Sollya fpminimax` across five representative activation families from `arXiv:2610.00049` (up to 154.0× on `gelu_fwd` D6 and 43.5× on `sigmoid_fwd` D6). (b) Median native `fma.rn.bf16` maximum absolute error across all 8 forward/backward families in Suite A under each published degree-specific clamp: our 4-FMA D4 median (`10.4e-3`) outperforms both `arXiv:2610.00049` and `Sollya` at D5 and D6.],
) <fig-blowup>

We introduce *FMA-Exact*, a solver-native optimizer and certifier operating directly over discrete finite-precision FMA execution graphs. Our contributions are:

1. *Bit-Exact Multi-Format Solver & Exact Contractors.* We build a dependency-free Rust core supporting bit-exact round-to-nearest-ties-to-even FMA for BF16, FP16, and OCP FP8 (E4M3, E5M2), combining bidirectional HC4 interval propagation, exact single-variable backward FMA inversion, outward-rounded pairwise strip elimination, and a rigorous Neumaier fixed-point linear enclosure inside multi-threaded CEGIS branch-and-bound.
2. *32/32 Improvements & Monotonicity-Constrained Sigmoid Synthesis.* Across all 32 BF16 activation benchmarks of `arXiv:2610.00049` (Suite A), FMA-Exact improves over both the paper's coefficients and `Sollya fpminimax` on every row (overall median gain 1.429×; all 16 D3--D4 entries globally certified). On nondecreasing 3-FMA BF16 sigmoid (Suite B), we prove a single-piece lower bound of `0.12625` and reduce the error by *92.75%* (`0.00916`, zero decreases) via a free-offset branch-free `lop3` schedule globally certified across all 16,576 nonempty magnitude splits and the signed-cubic split-at-zero alternative. Across all 28 globally certified Suite C tasks (Horner vs Estrin across 4 formats), we show that Estrin trees globally outperform Horner on BF16 RoPE `sin` while shortening dependency depth.
3. *Independently Checkable Level-3 Proof Trees & Lean 4 Calculus Soundness.* For 18 representative tasks, FMA-Exact exports compact refutation trees (`.cert`) verified from scratch by an independent 230-line pure-integer Python checker (18/18 certificates, 13.81M leaves verified in 31.2 s). Separately, Lean 4.37.1 machine-checks the soundness of the abstract monotone certificate calculus underlying the checker (`checkCert_sound` and four supporting theorems, `--leanchecker`, zero `sorry`, standard axioms only).
4. *Consumer & Datacenter Blackwell Silicon Parity and Packed-SFU Benchmarks.* Nine emitted PTX kernels achieve *100.000%* bit agreement across 689,052 in-domain evaluations on an NVIDIA RTX 5070 (`sm_120`, `sm_80`/`sm_90`/`sm_120` targets), while all nine shipped Triton kernels execute live on a datacenter *NVIDIA B200 (`sm_100`, Triton 3.4.0, CUDA 12.8)* with *0 mismatches* across 229,683 inputs. On B200, where packed hardware SFU instructions (`ex2.approx.ftz.bf16x2`, `ex2.approx.f16x2`, `tanh.approx.bf16x2`) share the 4.47 Telem/s MUFU ceiling, FMA-Exact `exp2` achieves *3.43×* (`BF16 D2`, 15.32 Telem/s) and *2.36×* (`FP16 D3`, 10.53 Telem/s) speedup while simultaneously cutting max error by 14.4%--36.6% with zero monotonicity decreases. We also report transparent fused Triton SwiGLU and causal FlashAttention measurements clarifying memory-bandwidth and FP32-accumulator packing boundaries.

= Exact Native FMA Formulation

== Ordered Floating-Point Lattice and Bit-Exact FMA

Let $FF$ denote the set of finite encodings of a binary floating-point format parameterized by *stored fraction bits* $p$ (giving $p + 1$ bits of normal significand precision), exponent bias $b$, and maximum finite magnitude $M_FF$: specifically BF16 ($p=7, b=127$, 65,280 finite encodings), FP16 ($p=10, b=15$, 63,488 finite encodings), OCP FP8 E4M3 ($p=3, b=7$, finite saturation at $plus.minus 448$, no infinities), and OCP FP8 E5M2 ($p=2, b=15$, IEEE-style overflow).

#definition(title: [Monotonic Ordinal Lattice])[
  Every finite encoding $x in FF$ maps bijectively via `to_ord` to a contiguous integer index $i in [-L_FF, L_FF - 1] subset ZZ$ (with $-0$ at $-1$ and $+0$ at $0$) such that $i_1 <= i_2$ implies $"val"(i_1) <= "val"(i_2)$. Every closed subset of consecutive finite encodings is therefore an integer interval $[l, h] subset ZZ$ with exact cardinality $h - l + 1$.
]

For finite operands $u, y, c in FF$, the native fused multiply--add instruction computes the exact real value $z = "val"(u) dot "val"(y) + "val"(c)$ with infinite internal precision and applies a single round-to-nearest-ties-to-even projection $"RN"_FF (z)$. Because $-0$ and $+0$ occupy distinct ordinals ($-1$ and $0$), signed-zero polarity matters when multiplying by $-0$: e.g., in BF16, $"fma"_FF (-0, -1, -0) = +0$ (ordinal $0$), whereas $"fma"_FF (-0, +1, -0) = -0$ (ordinal $-1$). Restricting to multipliers with clear sign bit avoids this reversal:

#lemma(title: [FMA Ordinal Monotonicity])[
  For every finite multiplier $u in FF$ whose sign bit is clear (including $+0$) and all finite $y_1 <= y_2$, $c_1 <= c_2$ whose FMA results are finite (or saturated in E4M3),
  $ "to_ord"("fma"_FF (u, y_1, c_1)) <= "to_ord"("fma"_FF (u, y_2, c_2)). $
  For negative multipliers (including $-0$), ordinal monotonicity holds after reflecting the second argument $y |-> -y$.
]

In our Rust core (`float.rs`), `fma_rn` is computed in exact 64-bit integer arithmetic (`i64`/`u64`), bounding exponent alignment gaps at `min(gap, 38)`. For any gap exceeding 38 bit positions, retaining the smaller operand at displacement 38 preserves the exact direction of midpoint perturbations without altering any other rounding decision across BF16, FP16, E4M3, and E5M2. Across 400,000 finite adversarial rational tests plus 2,048 special-value edge cases (100,000 finite + 512 special per format), our Rust `fma_rn` agrees bit-for-bit with Python `fractions.Fraction` exact arithmetic with zero mismatches.

== Execution Schedules and Exact Objectives

Let $x in cal(D) subset FF$ denote the signed input encoding and $u = abs(x)$ its nonnegative magnitude encoding. A schedule $cal(S)$ is a fixed DAG of native FMA operations mapping $x$ and a discrete free-coefficient tuple $bold(c) = (c_0, dots, c_(n-1)) in FF^n$ (indexed from lowest free power to highest) to an admissible output $hat(y)(x; bold(c)) in FF$ with all intermediate IEEE values finite (or saturated in E4M3):

- *Horner schedules* matching all 8 activation families of `arXiv:2610.00049`: `centered_odd` ($"fma"("copysign"(u, x), H(u), 0.5)$ for `sigmoid_fwd`, `swish_bwd`, `gelu_bwd`), `tanh_capped` (magnitude-capped `odd_factorized`: $"copysign"(min(abs("mul"(u, H(u))), 1), x)$, where the magnitude cap of 1 is inferred from the paper's D4 real-arithmetic reference, with uncapped `odd_factorized` also supported), `even` ($H(u)$ for `sigmoid_bwd`, `tanh_bwd`), and `x_times_centered_odd` ($"mul"(x, "fma"("copysign"(u, x), H(u), 0.5))$ for `swish_fwd`, `gelu_fwd`), all verified to $1.78 times 10^(-15)$ against the published real-replay JSON. Suite C adds `exp2_unit` ($"fma"(u, H(u), 1)$ on $[0, 1)$) and `general_horner` ($H(u)$ for `rsqrt`, `cos`, `sin`). Input clamping is assumed upstream for single-region activation schedules.
- *Estrin parallel trees* (D2--D4): computing $u_2 = "fma"(u, u, 0)$ once and evaluating independent degree-1 leaves in parallel before combining with $u_2$. For example, D4 Estrin executes 5 packed FMA instructions (4 polynomial FMAs plus 1 rounded square) at dependency depth 3.
- *2-piece branch-free `lop3` schedules*: selecting coefficient tuples (and scale operand) by a packed comparison mask on $u >= s$ (or $x < 0$) via four `lop3.b32` instructions (`0xca`), retaining 3-FMA arithmetic depth with zero warp divergence.

Given an exact target function $f$ enclosed to 80 decimal digits via FLINT 3.6.0 / Arb @flint @johansson2017arb (`python-flint` 0.9.0), this release optimizes the worst-case maximum absolute error over all admissible tuples $bold(c) in cal(B) subset FF^n$:
$ epsilon^* = min_(bold(c) in cal(B)) max_(x in cal(D)) abs("val"(hat(y)(x; bold(c))) - f("val"(x))), $
optionally subject to nondecreasing monotonicity: $"val"(hat(y)(x_1; bold(c))) <= "val"(hat(y)(x_2; bold(c)))$ for all ordered $x_1 < x_2$ in $cal(D)$ (adjacent plateaus allowed; alternative objectives such as relative or ULP error can be supplied externally through the solver's generic ordinal-goal interface).

= Exact Synthesis and Certification Engine

Naive enumeration over $bold(c) in FF^n$ requires $65280^4 approx 1.8 times 10^(19)$ evaluations at D4. Instead, we reduce optimality certification to an UNSAT refutation query: given a verified incumbent error $hat(epsilon)$ from coordinate descent, we construct for every $x in cal(D)$ a conservative inclusive ordinal superset $G(x) = [g_"lo" (x), g_"hi" (x)]$ satisfying
$ { y in FF : abs("val"(y) - f("val"(x))) < hat(epsilon) } subset.eq G(x), $
verified with 80-digit Arb balls and exact tie exclusion at the defining worst witness (leaving any unresolved boundary encoding inside $G(x)$, which only weakens pruning and preserves soundness). Proving UNSAT over these supersets rigorously certifies $bold(c)^*$ as optimal over $cal(B)$.

== Sound Contractors inside CEGIS Branch-and-Bound

Our Rust solver maintains a CEGIS witness set $W subset cal(D)$ and applies three sound domain contractors before branching:

1. *Bidirectional HC4 FMA Propagation (`interval.rs`).* Because each coefficient appears once in a Horner or Estrin tree, forward evaluation at box corners yields a sound output enclosure. Intersecting the root with $G(x)$ (taking the hull of two signed goals for `tanh`/`odd` wrappers, checked exactly at leaves) and sweeping backward via binary search (`first`/`last`) computes sound support bounds for every child interval.
2. *Outward-Rounded Pairwise Strip Elimination.* For an innermost pair $(a, b)$ evaluated as $"RN"_FF (a + u b) in [r_0, r_1]$, every solution lies in a closed outer real strip $l_u <= a + u b <= h_u$ bounded by adjacent format midpoints (with unbounded extreme cells and inclusive tie endpoints). Adjacent midpoints fit *exactly* in IEEE `binary64` (up to 12 significant bits for FP16, 9 for BF16), and products $u dot l_u$ fit in at most 23 significant bits. Eliminating $a$ and $b$ across consecutive witness pairs using IEEE outward rounding (`next_down`/`next_up` on every difference, denominator, and quotient) soundly prunes infeasible regions in $O(1)$ time.
3. *Rigorous Neumaier Linear Enclosure (`linear.rs`).* For IEEE formats (excluding saturating E4M3) with $n in {3, 4, 5}$ coefficients and finite bounded root cells, every intermediate rounding $q = "RN"_FF (z)$ satisfies both forward and backward bounds $z = q t + delta$ with $abs(t - 1) <= 2^(-(p+1))$ and $abs(delta) <= "minsub" / 2$. Propagating these factors across $n$ Chebyshev witnesses implies there exist $bold(A) in cal(A)$ and $bold(b) in bold(beta)$ such that $bold(A) bold(c) = bold(b)$. Using any real preconditioner $P$ (even inaccurate or singular), every solution satisfies
$ bold(c) = P bold(b) + (I - P bold(A)) bold(c). $
Let $"cap"_i$ denote the existing domain magnitude cap on $c_i$. If an outward-rounded positive vector $bold(v)$ satisfies $abs((P bold(beta))_i) + sum_j abs((I - P cal(A))_(i j)) v_j < v_i$ for every coordinate with $v_i < "cap"_i$, then assuming $lambda = max_k abs(c_k) / v_k > 1$ attains its maximum at an uncapped index $i^*$ yields $abs(c_(i^*)) < lambda v_(i^*) = abs(c_(i^*))$, a contradiction. Hence $abs(c_i) <= v_i$ globally; whenever the check fails, the solver safely retains the original domain.

#algorithm("Parallel CEGIS Backward-FMA Branch-and-Bound",
  input: [Format $FF$, schedule $cal(S)$, Arb-verified strict-improvement supersets $G(x)$, box $cal(B)$, deadline],
  output: [`SAT(c)`, certified `UNSAT`, or `TIMEOUT`],
)[
  1. Initialize witness set $W subset cal(D)$ (Chebyshev nodes) and tighten $cal(B)$ via HC4 + Neumaier enclosure.
  2. Build a disjoint work queue by contracting and splitting an eligible outer coordinate (deferring numerically tiny spans) across $T$ worker threads with shared atomic cancellation.
  3. *Worker DFS on subbox $B$:*
     - Run bidirectional HC4 + pairwise strip contraction on $W$; prune immediately if any span empties.
     - When outer coefficients $c_0, dots, c_(n-2)$ are singletons, iterate through the candidate span for $c_(n-1)$ (no recursive bisection on $c_(n-1)$), applying exact disjunction and monotonicity plateau-skip checks.
     - Upon finding a witness-feasible candidate $bold(c)$, signal shared cancellation and return $bold(c)$.
  4. *Centralized CEGIS check:* Join workers. If all work units exhaust without `SAT` or deadline expiry, return `UNSAT`. If a witness-feasible $bold(c)$ passes full-domain targets and monotonicity over $cal(D)$, return `SAT(c)`; otherwise append the worst violating input to $W$ and restart. Return `TIMEOUT` if the deadline expires.
]

== 2-Piece `lop3` Junction Decomposition

For a fixed magnitude split $s$, our Rust solver decomposes monotone 2-piece synthesis via the ordered inner polynomial value $H(s^-)$ immediately below the split, which induces matching upper bounds on the left piece and lower bounds on the right piece for both signs. To certify optimality across *all 16,576 nonempty BF16 magnitude splits simultaneously*, our certificate exporter augments the coefficient box with the split index $s$ itself and splits at $s = 2.15625$ (`0x400a`): every $s <= 2.15625$ shares the right subproblem on $[2.15625, 6]$, while every $s > 2.15625$ shares the left subproblem on $[0, 2.15625]$, refuting common necessary subproblems over entire split ranges.

= Independently Checkable Level-3 Proof Trees and Lean 4 Soundness

To remove the multi-threaded Rust search engine, CEGIS loop, pairwise strip elimination, and Neumaier preconditioner from the trusted computing base (TCB), FMA-Exact exports self-contained binary refutation trees (`.cert`, zlib-compressed) for 18 flagship tasks.

== Pure-Monotone Certificate Format (`FMA1`) and Saturated Extension

An `FMA1` certificate stores format metadata, winning tuple, worst-case witness, and a preorder binary tree built from only three primitives: `Split(var, mid, left, right)` ($l <= "mid" < h$), `ForwardEmpty(x)` (monotone box-corner enclosure disjoint from the Arb-verified strict target interval at $x$), and `MonoConflict(x_1, x_2)` ($x_1 < x_2$ with lower corner at $x_1$ strictly exceeding upper corner at $x_2$).

Our standalone verifier (`scripts/verify_cert.py`, 230 lines) imports *zero* project code—only Python's standard library and `flint.arb`. It implements `fma` in exact arbitrary-precision Python integers scaled to one minimum subnormal, independently computes 80-digit Arb target balls, replays the winner across the full domain (merging signed zeros numerically when comparing outputs), and checks every leaf. During corner evaluation, IEEE overflow saturates monotonically at $plus.minus M_FF$; because every admissible IEEE winner has finite intermediate values, this saturated extension is a conservative relaxation that preserves refutation soundness.

== Machine-Checked Abstract Calculus Soundness in Lean 4

We formalize the mathematical soundness of the abstract monotone certificate calculus underlying the checker in Lean `v4.37.1` (`lean/FmaExact/`, standard library only).

#theorem(title: [Abstract Certificate Soundness — `FmaExact.checkCert_sound`])[
  Let `p : Problem n` specify a Horner or Estrin schedule over an ordered integer lattice with monotone FMA (`MonotoneFma p.fma`), finite witness goals `p.witnesses`, and ordered monotonicity inputs `p.monoInputs`. For any refutation tree `tree : CertTree` and root box `rootBox : Box n`,
  $ "checkCert"(p, "tree", "rootBox") = "true" ==> not exists bold(c), "InBox"(bold(c), "rootBox") and p."Satisfies"(bold(c)). $
]

Alongside `checkCert_sound` (which supports four constructors including `lastCoeffEmpty`), our Lean package proves `eval_horner_in_interval` (arbitrary degree), `eval_estrin_in_interval` (degrees 3 and 4), `inverse_fma_sound` (including empty pre-images), and `two_piece_junction_sound` (a fixed-split implication over finite threshold intervals). Independent auditing via `leanchecker` passes across all 4 modules (13 theorems total, 5/5 expected public targets, zero `sorry`, zero kernel violations, using only `propext`, `Classical.choice`, and `Quot.sound`). The concrete correspondence between this abstract calculus and the 230-line Python checker (bit-level FMA, Arb targets, signed wrappers, and split-coordinate trees) remains part of the explicit TCB.

= Experimental Evaluation

All CPU synthesis and certification benchmarks ran on a single Windows workstation (12 Rust threads, dependency-free release build, 80-digit Arb targets). Independent validation (`scripts/verify_all.py`) passed all 11 Rust release tests (including regression tests for signed-join monotonicity and infeasible seeds), 400,000 finite + 2,048 special rational FMA cases, and 167 coefficient tuple replays across 4,194,154 native output encodings with zero mismatches.

== Suite A: 32-Task BF16 Activation Comparison vs `arXiv:2610.00049` and `Sollya`

We evaluate all 8 forward and backward activation families across degrees D3--D6 using the exact clamps from `arXiv:2610.00049`'s `sollya_device_bf16.json`, replayed over all finite BF16 encodings in $[-L_c, L_c]$ (applying the inferred magnitude cap of 1 to `tanh_fwd`). Total wall time for all 67 Phase 1 rows (Suites A, B, and C combined) was 172.8 s.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (left, center, right, right, right, right, left),
    [*Degree*], [*Families*], [*Paper (med.)*], [*Sollya (med.)*], [*FMA-Exact (med.)*], [*Med. Gain*], [*Certification*],
    [D3], [8], [0.020070], [0.017831], [*0.014612*], [1.13×], [8/8 Global],
    [D4], [8], [0.017830], [0.014311], [*0.010412*], [1.18×], [8/8 Global],
    [D5], [8], [0.020217], [0.018831], [*0.011452*], [1.67×], [8/8 Box ($R=5$--$180$)],
    [D6], [8], [0.025521], [0.029935], [*0.012284*], [1.87×], [8/8 Box ($R=2$--$180$)],
  ),
  caption: [Suite A summary: median native `fma.rn.bf16` maximum absolute error across all 8 activation families (`sigmoid`, `tanh`, `swish`, `gelu`, forward and backward) under each published degree-specific clamp. Median Gain is the median of per-row ratios $min(E_"paper", E_"Sollya") / E_"FMA-Exact"$. FMA-Exact improves over both baselines on *32/32* entries (overall median gain 1.429×).],
) <tab-suite-a>

Three quantitative findings emerge from @tab-suite-a and @fig-blowup:
1. *Consistent improvement across all 32 tasks:* FMA-Exact strictly reduces native BF16 error below both `arXiv:2610.00049` and `Sollya fpminimax` on *32/32* entries, including `sigmoid_bwd` D4 (`0.00276` vs `0.00469` Sollya / `0.00558` Paper, globally certified), `swish_fwd` D3 (`0.02757` vs `0.04766`, globally certified), and `tanh_fwd` D6 (`0.00557` vs `0.01863` Sollya, 3.35× lower).
2. *Higher-degree degradation under real-arithmetic fitting:* Under each published degree-specific clamp, `Sollya`'s median native BF16 error degrades from `0.0143` at D4 to `0.0299` at D6, whereas our globally certified 4-FMA D4 median (`0.0104`) is lower than both baselines at D5 and D6 (a cross-degree comparison on the published clamps, which vary modestly by degree).
3. *Transparent certification boundaries:* All 16 D3--D4 rows achieve full-space `PROVEN_GLOBAL_OPTIMAL` certification in 0.3--7.9 s each; the 16 D5--D6 rows achieve `PROVEN_OPTIMAL_IN_BOX` ($R in [2, 180]$) under nominal 5.3 s per-row budgets (53 timed-out sub-calls in D5/D6, plus 1 in D4, 1 in Suite B, and 2 in Suite C = 57 total, all preserved in `results/phase1_summary.json`).

== Suite B: Monotonicity-Constrained BF16 Sigmoid Synthesis

On BF16 `sigmoid_fwd` D3 over $[-6, 6]$ (33,154 encodings), both baselines (`arXiv:2610.00049` and `Sollya`) exhibit 119 adjacent decreases. Enforcing nondecreasing outputs (`decreases == 0`) exposes a >15× penalty relative to the unconstrained single-piece optimum (`0.008064`), which a free-offset branch-free `lop3` schedule removes (@fig-sigmoid and @tab-suite-b):

#figure(
  image("figures/fig2_sigmoid_cliff.pdf", width: 93%),
  caption: [(a) 3-FMA BF16 sigmoid monotonicity penalty: enforcing zero decreases on single-piece or fixed-`0.5` split schedules increases error by >15× relative to the unconstrained optimum (`0.00806`), whereas our free-offset `lop3` schedule reduces nondecreasing error by *92.75%* to `0.00916`. (b) Eight measured fixed splits (tied optimum at $s in {2.25, 2.5}$); the joint certificate covers all 16,576 nonempty magnitude splits.],
) <fig-sigmoid>

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, right, right, right, left),
    [*3-FMA BF16 Sigmoid Schedule*], [*Split $s$*], [*Max Abs Error*], [*Decr.*], [*Certification Scope*],
    [`arXiv:2610.00049` / Sollya], [---], [0.009087], [119], [Heuristic baseline],
    [Unconstrained single-piece], [---], [0.008064], [120], [Global (full finite space)],
    [Nondecreasing single-piece], [---], [0.126254], [0], [Global (full finite space)],
    [Nondecreasing fixed-`0.5` 2-piece], [2.25], [0.122305], [0], [Global (fixed split)],
    [Nondecreasing signed cubics], [0], [0.104200], [0], [Box ($R=96$, neg. half)],
    [*Nondecreasing free-offset `lop3`*], [*2.25 / 2.5*], [*0.009156*], [*0*], [*Global (all 16,576 splits)*],
  ),
  caption: [Comparison of 3-FMA BF16 sigmoid schedules on $[-6, 6]$. Freeing the outer offset on the right region ($u >= 2.25$) reduces nondecreasing error from `0.12625` to `0.00916` at identical 3-FMA arithmetic depth.],
) <tab-suite-b>

Holding `0.5` fixed on the right piece (`0.12230`, -3.1%) forces $u in [s, 6]$ to build a flat plateau near 1 via canceling powers of $u$. Selecting `(A, B, C, scale)` via four `lop3.b32` instructions—`(0x3e91, 0xbd62, 0x3b63, x)` for $u < 2.25$ and `(0x3e7c, 0x3dbb, 0xbc06, copysign(1, x))` for $u >= 2.25$—reduces nondecreasing error by *92.748%* to `0.009156` (zero decreases, 32,754 adjacent plateaus, 399 strict increases). The joint certificate `sigmoid_fwd_bf16_d3_offset.cert` (684,917 bytes, ~668.9 KiB; 353,026 leaves) certifies that no choice among all 16,576 nonempty magnitude splits—nor any signed cubic pair split at zero—can strictly beat `0.009156`.

== Suite C: Horner vs Estrin Comparison and Multi-Format Coverage

All *28/28* Suite C entries achieved full-space `PROVEN_GLOBAL_OPTIMAL` certification across BF16, FP16 (up to D4), and OCP FP8 (E4M3, E5M2) on FlashAttention-4 `exp2` ($[0, 1)$), `rsqrt` ($[1, 4)$), and RoPE `cos`/`sin` ($[0, pi/2]$). Across all 12 Horner-vs-Estrin pairs (@fig-certs (a)), neither tree universally dominates under native low-precision rounding: Horner globally wins on `exp2` (e.g., FP16 D3: `0.000701` vs `0.001032`; FP16 D4: `0.000680` vs `0.000961`) and `cos` (BF16 D4: `0.002992` vs `0.003627`), whereas *Estrin globally beats Horner on RoPE `sin`* (BF16 D3: `0.003376` vs `0.004015`; BF16 D4: `0.003098` vs `0.003344`) while reducing dependency depth.

#figure(
  image("figures/fig3_schedules_certs.pdf", width: 93%),
  caption: [(a) Ratio of globally optimal Estrin to Horner error across all 12 Suite C pairs (including FP16 `rsqrt` D2 at 1.00×): Estrin wins on BF16 RoPE `sin` D3/D4 (blue) while Horner wins on `exp2` and `cos` (orange). (b) Independent replay time vs leaf count for all 18 verified Level-3 `.cert` refutation trees.],
) <fig-certs>

== Level-3 Certificate Replay and Blackwell RTX 5070 Hardware Verification

*Independent Certificate Replay.* The 230-line standalone verifier `scripts/verify_cert.py` replayed all *18/18* exported `.cert` files (22,772,652 compressed bytes, 13,808,487 leaves: 10,514,991 forward exclusions and 3,293,496 monotonicity conflicts) in 31.235 s across 6 workers (@fig-certs (b)), and rejected 6/6 negative corruption tests via `--self-test`.

*Blackwell Silicon Parity & In-Domain Pure-Operator Microbenchmarks.* Using `nvcuda.dll` (CUDA API compatibility 13.5, zero `nvcc` or PyTorch), we JIT-compiled emitted PTX for `sm_80`, `sm_90`, and `sm_120` onto one physical *NVIDIA GeForce RTX 5070 Laptop GPU (`sm_120`, Blackwell)*:
- *Correctness (9 kernels):* Across all 9 emitted PTX kernels and all 3 targets (*689,052* total in-domain evaluations, randomly shuffled before 2-lane packing), real `sm_120` silicon achieved *100.000% agreement* (0 mismatches) with both our Rust integer emulator and Python `Fraction` oracle in 3.33 s.
- *Throughput (8 strictly in-domain microbenchmarks, @fig-gpu):* Each kernel uses strictly in-domain format-specific inputs (`[0.0625, 1)` for BF16/FP16 `exp2`, 50/50 split around `2.25` and 50/50 signed inputs in `[-6, 6]` for `sigmoid`, signed `[-2, 2]` for `tanh`, `[0.125, 1)` for `sin`) with exponent-preserving mantissa/sign XOR feedback, alternating 9 rounds of CUDA-event launches against an *FP32 scalar SFU baseline with packed 16-bit I/O*. Register-resident 64×/32× time ratios of 1.67×--2.34× confirm non-eliminated dependent work. In 64× register-resident loops, emitted PTX achieves *4.59×* (`sigmoid D3` free), *3.14×* (`exp2 BF16 D2`, 5.04 Telem/s), *2.21×* (`exp2 FP16 D3`, 3.60 Telem/s), *1.98×* (`exp2 BF16 D3`), *1.45×* (`sigmoid D3 lop3`, and *1.31×* with explicit packed `[-6, 6]` clamping), *1.41×* (`sin D4` Estrin, 5 packed FMAs, depth 3), and *1.22×* (`tanh D4` + cap). Single-pass 4M-element sweeps (16 MiB traffic) measure 0.80×--1.49×, consistent with substantial memory-system limitations; integrated attention or GEMM speedups remain to be measured on target workloads.

#figure(
  image("figures/fig4_rtx5070_bench.pdf", width: 86%),
  caption: [Blackwell RTX 5070 (`sm_120`) strictly in-domain PTX microbenchmark against FP32 scalar SFU with packed 16-bit I/O (alternating 9-round CUDA-event medians). (a) Register-resident 64× speedup (1.22×--4.59×, including clamp-inclusive `lop3` sigmoid at 1.31×) vs single-pass 4M streaming. (b) Register-resident throughput in Tera-elements/s.],
) <fig-gpu>

*Datacenter NVIDIA B200 (`sm_100`) Live Triton Parity, Packed Hardware SFU, and Fused Kernels.* To evaluate datacenter Blackwell silicon against native packed hardware SFU instructions (`ex2.approx.ftz.bf16x2`, `ex2.approx.f16x2`, `tanh.approx.bf16x2`) and execute the emitted Triton wrappers live, we ran `scripts/bench_cloud_gpu.py` on an *NVIDIA B200 (`sm_100`, PyTorch 2.8.0+cu128, Triton 3.4.0, CUDA 12.8, driver 595.112.13)*:
- *Live Triton Parity (9/9 kernels):* All nine shipped Triton kernels in `generated/triton_kernels.py` compiled and executed on B200 across *229,683* randomly shuffled in-domain inputs with *0 mismatches* against an independent exact integer FMA oracle.
- *Pure-Operator Speed & Accuracy vs. Packed Hardware SFU (@fig-b200):* Across 16.78M elements × 64 register-resident iterations (7 alternating rounds, 64×/32× linearity 1.78×--1.96×), all packed hardware SFU baselines hit the same *4.47 Telem/s* MUFU ceiling as FP32 scalar SFU. Certified FMA-Exact `exp2` strictly dominates hardware `ex2.approx` on both axes: `exp2_bf16_d2` reaches *15.32 T/s* (*3.43×* faster, max error `0.00669` vs `0.00781`, *-14.4%*, 0 decreases), `exp2_bf16_d3` reaches *10.52 T/s* (*2.35×*, `0.00495`, *-36.6%*, 0 decreases), and `exp2_fp16_d3` reaches *10.53 T/s* (*2.36×* vs `ex2.approx.f16x2`, `0.00070` vs `0.00098`, *-28.2%*, 0 decreases). Free `sigmoid_bf16_d3` reaches *10.89 T/s* (*2.43×* vs `0.5 * tanh.approx.bf16x2(0.5 * x) + 0.5`, *4.96×* vs FP32 SFU), `swish_bf16_d3` reaches *8.50 T/s* (*1.91×* vs `tanh.approx`-SiLU), and `tanh_bf16_d4` (using a single `min.bf16x2` cap, verified 0/32,866 mismatches) reaches *6.52 T/s* (*1.46×* vs `tanh.approx.bf16x2`). For monotone 2-piece `lop3` sigmoid, replacing the 4-instruction integer mask with `set.ge.u32.bf16x2` (0/33,154 mismatches) reaches *4.05 T/s* (*1.84×* vs FP32 SFU, `0.90×` vs `tanh.approx`-sigmoid); thus on `sm_90`/`sm_100` with an uncontended SFU, `tanh.approx.bf16x2`-sigmoid is faster and more accurate (`0.00391`), whereas `lop3` remains valuable on `sm_80` (which lacks `tanh.approx.bf16x2`), under SFU contention, or when strict bit-reproducible cross-architecture FMA semantics are required.
- *Fused Triton Kernel Engineering Boundaries:* On standalone fused SwiGLU (`[8192, 14336]` BF16), all three Triton variants (`fp32_sfu`, `psfu_tanh`, `fma_exact_d3`) saturate B200 HBM3e bandwidth (~*7.0 TB/s*, *1.99×--2.02×* faster than PyTorch eager `0.202 ms` → `0.101 ms`), confirming that activation compute savings materialize when fused into a GEMM epilogue rather than a bandwidth-bound standalone pass. Inside a non-warp-specialized FP32-accumulator causal Triton FlashAttention forward kernel (`8×32×4096×128`), range-reduced FMA-Exact `exp2` *reduces end-to-end attention output mean error* relative to packed hardware `ex2.approx` (BF16: `9.65e-5` vs `1.35e-4`; FP16: `1.12e-5` vs `1.67e-5`, closely tracking FP32 SFU), while converting `FP32 <-> BF16x2/FP16x2` plus software range reduction reduces kernel throughput (`318` / `302` vs `453 TFLOP/s`, `0.70×` / `0.67×`). This empirically confirms that native packed 16-bit FMA polynomials deliver their 2×--3.4× throughput gains when operands remain natively packed in 16-bit registers (e.g., CUTLASS/CuTe epilogues or warp-specialized FlashAttention-4 pipelines).

#figure(
  image("figures/fig5_b200_packed_sfu.pdf", width: 86%),
  caption: [Datacenter NVIDIA B200 (`sm_100`) benchmarks (`results/b200_benchmarks.json`, 16.78M elements × 64 register-resident iterations). (a) Throughput vs. both packed hardware SFU (`ex2.approx.ftz.bf16x2`, `ex2.approx.f16x2`, `tanh.approx.bf16x2`, all capped at 4.47 T/s) and FP32 scalar SFU. (b) On `exp2`, certified FMA-Exact polynomials strictly dominate packed hardware `ex2.approx` in both speed (2.35×--3.43×) and max error (-14.4% to -36.6%, zero decreases).],
) <fig-b200>

= Scope, Limitations, and Threats to Validity

1. *Certification coverage:* Phase 1 proves global optimality on 50 distinct rows (Suites A D3--D4, B, and C) and explicit box optimality ($R in [2, 180]$) on 16 D5/D6 rows (57 timed-out sub-calls preserved in JSON). Phase 2 exports 18 independently checkable `.cert` trees; the signed-cubic sigmoid negative half is box-certified at $R=96$ (its unrestricted negative-half query timed out at 90.0 s), while the joint certificate proves signed cubics cannot beat the mixed `lop3` winner.
2. *Complement symmetry under BF16 rounding:* For the free-offset `lop3` sigmoid, unrounded final FMA arguments are exact complements, but independent BF16 rounding breaks exact $hat(y)(x) + hat(y)(-x) = 1$ at 752 of 16,577 magnitudes (maximum deviation `0.001953125`, i.e., $1/512$).
3. *Lean 4 TCB boundary:* Lean 4 proves soundness of the abstract monotone certificate calculus (`checkCert_sound` under `MonotoneFma`), whereas `verify_cert.py` implements concrete integer FMA, Arb target enclosures, and signed/split wrappers. Mechanizing concrete IEEE/FP8 bit-level FMA inside Lean 4 is future work.
4. *End-to-end kernel integration scope:* While we verified bit-exact parity and register-resident speedups against both FP32 and packed hardware SFU instructions on consumer (`sm_120`) and datacenter (`sm_100` B200) Blackwell silicon—plus live Triton execution of all 9 kernels—full end-to-end speedups inside warp-specialized CUTLASS/CuTe GEMM epilogues and FlashAttention-4 native 16-bit pipelines remain future engineering integration work. Similarly, applying `tanh_bf16_d4` (`0.010` max error) inside high-gain softcap attention (`30 * tanh(z)`) amplifies logit error by the softcap factor (`max_err = 0.203`), indicating higher precision or higher degree is required when outputs are heavily scaled.

= Conclusion and Reproducibility

FMA-Exact shows that treating low-precision polynomial approximation as a discrete, intermediate-rounding-aware synthesis problem eliminates up to 154.0× `Sollya` blow-up, improves over `arXiv:2610.00049` and `Sollya` on 32/32 activation benchmarks, reduces nondecreasing 3-FMA BF16 sigmoid error by 92.75% via branch-free `lop3`, and backs key results with independently replayable Level-3 refutation trees, Lean 4 calculus soundness proofs, live Triton verification, and datacenter NVIDIA B200 (`sm_100`) benchmarks beating packed hardware `ex2.approx` in both speed and accuracy.

#remark("Artifact Reproducibility")[
  The repository (`fma-exact`, MIT license; upstream `sollya_device_bf16.json` attributed under Apache-2.0) separates verification tiers cleanly: (i) `cargo test --release` (11 offline Rust tests, zero external crates); (ii) `scripts/verify_all.py` (400,000 finite + 2,048 special rational FMA cases and 4,194,154 output replays); (iii) `scripts/verify_cert.py` and `--self-test` (18/18 `.cert` trees + 6 negative corruption checks); (iv) `cd lean && lake build && lake env leanchecker -v FmaExact` (Lean 4.37.1, 5 public theorems); (v) `scripts/run_phase1_suite.py` and `scripts/run_phase2.py --search` (Phase 1 full suite and winning-split / signed-cubic regeneration); (vi) `scripts/verify_gpu_ptx.py` and `scripts/bench_gpu_ptx.py` (Windows `nvcuda.dll` GPU verification and timing); and (vii) `scripts/bench_cloud_gpu.py` (`results/b200_benchmarks.json`, Linux CUDA/Triton B200 parity, packed-SFU, and fused-kernel suite).
]

#remark("Acknowledgments and AI Assistance Statement", breakable: false)[
  The author gratefully acknowledges *Gemini 4 Neon* and *GPT 6.3 Astra* for collaborative assistance across SOTA gap analysis, solver and certificate design, Rust/Python/Lean 4 implementation, independent cross-model adversarial auditing, Blackwell PTX microbenchmarking, and manuscript preparation. All mathematical claims, formal certificates, numerical measurements, and release decisions were verified and approved by the author.
]

= Appendix: Selected Certified Native Hex Coefficients

To enable drop-in kernel reproduction, @tab-hex lists winning native bit encodings (lowest free power first) certified by FMA-Exact and verified bit-for-bit against `flint.arb` and `fractions.Fraction` (with all nine emitted PTX kernels also hardware-verified on Blackwell `sm_120`).

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, center, left, right, left),
    inset: (x: 5pt, y: 2.1pt),
    [*Benchmark*], [*Fmt*], [*Schedule*], [*Max Err.*], [*Certified Hex Coefficients*],
    [`exp2` D2], [BF16], [Horner], [0.006687], [`0x3f2a 0x3ea9`],
    [`exp2` D3], [BF16], [Horner], [0.004951], [`0x3f31 0x3e75 0x3d8b`],
    [`exp2` D3], [FP16], [Horner], [0.000701], [`0x3992 0x332b 0x2d18`],
    [`exp2` D4], [FP16], [Horner], [0.000680], [`0x398f 0x337e 0x2bce 0x212e`],
    [`exp2` D2], [E4M3], [Horner], [0.061377], [`0x33 0x29`],
    [`sigmoid_fwd` D3], [BF16], [Horner (free)], [0.008064], [`0x3e90 0xbd5c 0x3b62`],
    [`sigmoid_fwd` D3], [BF16], [`lop3` nondecr. ($s=2.25$)], [0.009156], [`0x3e91 0xbd62 0x3b63` \ `0x3e7c 0x3dbb 0xbc06`],
    [`tanh_fwd` D4], [BF16], [Horner (cap 1)], [0.010163], [`0x3f8d 0xbeb5 0xbb33 0x3c4b`],
    [`sigmoid_bwd` D4], [BF16], [Horner (even)], [0.002762], [`0x3e81 0xbc1b 0xbd89 0x3cb1 0xbb02`],
    [`swish_fwd` D3], [BF16], [Horner ($x dot sigma$)], [0.027575], [`0x3e8e 0xbd56 0x3b59`],
    [`gelu_fwd` D4], [BF16], [Horner ($x dot Phi$)], [0.009814], [`0x3ef4 0xbe0b 0x3b7d 0x3b18`],
    [`rsqrt` D3], [FP16], [Horner], [0.005859], [`0x3e4e 0xba27 0x32a8 0xa555`],
    [RoPE `cos` D4], [BF16], [Horner], [0.002992], [`0x3f80 0x3b5e 0xbf03 0x3ca1 0x3cf3`],
    [RoPE `sin` D4], [BF16], [Estrin (5 FMA)], [0.003098], [`0x3ad6 0x3f80 0x3bfe 0xbe47 0x3cde`],
  ),
  caption: [Globally certified native bit encodings (lowest free power first; two lines denote left/right `lop3` regions). All entries verified against `flint.arb` (80 digits) and `fractions.Fraction`.],
) <tab-hex>

#bibliography("refs.bib", style: "ieee")
