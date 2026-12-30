# How Phase 1 certifies a tuple

## Objective and admissibility

Minimize maximum absolute error over the input encodings listed in each row. All free coefficients range over finite native encodings, with distinct signed zeros. The schedules require finite intermediate and final values. An IEEE infinity cannot flow back to a finite result through an FMA with finite coefficients. Zero times infinity produces NaN. The inferred tanh magnitude cap applies to finite results only. E4M3 uses finite saturation.

For the activation families, rows group the two signs of each magnitude. A pair of zeros is included. Only the positive side is used in the nonnegative domains of Suite C. The monotonicity constraint in Suite B is nondecrease. Adjacent equal outputs are allowed, including signed zeros.

## Search and proof are separate

1. Generate the reference functions with Arb at 80 decimal digits. Quantize the decimal reference coefficients directly from rational values. Seed search uses coordinate and two-coordinate neighborhoods with worst-input screening.
2. Use binary64 targets to guide feasibility queries. A search timeout leaves a feasible incumbent. No search return code alone earns a certificate.
3. For the selected tuple, evaluate every input and compute the largest absolute error as an Arb ball. Separate the maximum from the other errors or resolve tied enclosures by an exact identity. At opposite input signs, the even functions agree, tanh is odd, centered targets sum to one, and the two forward products differ by the positive input magnitude.
4. For each input, find an inclusive native interval containing every output with **strictly smaller** error. Binary64 supplies an initial guess. Check the immediately excluded neighbors with Arb and expand if necessary. Monotonicity of distance on either side of the target covers every more distant output. Reject exact ties at the defining witness or its proven symmetric counterpart. An ambiguous endpoint may remain in the interval. This weakens pruning safely.
5. Ask the Rust solver for a tuple satisfying those spans. Only UNSAT proves optimality. Global queries include all finite encodings, even for the high powers. A box query intersects that set with the closed ordinal interval around each reported coefficient. Estrin exp2 pins its constant at one. The single-piece and split problems have separate feasible sets.

## Contractors and branching

An interval is a closed range of native ordinals. Every fixed-input tree node is an FMA of an addend and a scaled child. A forward pass bounds the outputs at the appropriate corners. Backward binary searches use the other child's extremal value as support. This is HC4 on an expression tree with one occurrence per coefficient. Different witnesses share the same coefficient domains. For the absolute-value wrapper the two signed preimages stay separate. Taking their hull during propagation is a relaxation and leaves must satisfy the disjunction.

At a terminal pair of coefficients, expand a rounded result to the midpoints of its two outer rounding cells. Each witness gives a strip in the two unknowns. Eliminate each unknown between adjacent strips with outward rounding. Extreme cells are unbounded. Ties are included on both sides during this pruning step.

The optional initial linear bound in `linear.rs` encloses intermediate rounding by a relative factor within one unit roundoff of one plus an absolute perturbation at most half a subnormal step. This works in both directions for finite IEEE outputs. The bound is disabled for saturating E4M3. A floating-point preconditioner P is used only in the identity

```text
c = P b + (I - P A)c
```

for an interval enclosure of the native evaluation equations. Products and sums for the residual are rounded outwards. A magnitude bound is accepted only after checking componentwise strict inequalities or existing domain caps. Otherwise the solver keeps the original ranges. This does not assume the computed inverse is accurate.

Workers draw disjoint outer subboxes from an atomic queue. Each worker runs depth-first search, with shared cancellation on SAT. Once the outer coefficients are fixed, exact inverse spans determine the final coefficient. For a failed monotone pair the solver can skip a whole plateau of the higher input because increasing the last coefficient can only worsen the violation while that output is fixed. Candidates are checked on the full domain. Failing inputs become new witnesses. A deadline is never an UNSAT answer.

## Two-piece selection

At a given split the coefficient mask picks the right triple when the magnitude reaches the split. The arithmetic depth remains three FMAs. The solver propagates monotonicity across both signed sequences and then searches the ordered polynomial value immediately below the split. Raising this value relaxes the left problem's upper constraint and tightens the right problem's lower constraint. A feasible left tuple supplies its actual rounded outputs for both signed comparisons. An infeasible right problem rules out that threshold and all larger ones. This proves only the specified split. The benchmark samples several splits and makes no assertion about untested splits or actual GPU instruction selection.

## Rechecking

The summary includes every timed call and proof scope. The report states the actual wall time, which can exceed a nominal allocation due to subprocess startup, final verification and fallback proof calls. The verification script checks the proof log and independently evaluates all tuples. It does not constitute a second independent implementation of branch-and-bound. Rerunning the suite repeats the proof searches. The Rust tests also compare with brute-force finite problems.

## Phase 2 independent proof trees

`certify` reads the same strict-better spans as `prove`. Its output starts with a single ASCII line followed by a preorder tree. The Python driver applies zlib compression to the entire stream. The checker accepts either form.

```text
FMA1 FORMAT SHAPE TREE FIRST COUNT COEFFS MONO NAME WORST SPLIT
```

All numeric header fields use decimal raw encodings or counts. COEFFS is comma-separated. WORST includes the sign. SPLIT is zero for a single piece. The header describes the proposition. The checker validates the schedule and domain, recomputes the winner and maximum with Arb, and checks the required monotonicity. It reads no goals or search log. The winner's exact error at WORST defines the open improvement interval. The checker excludes a corner only on the correct side of the target and at least this far away. Exact ties use the same output or a proved target symmetry.

Every record starts with a byte. Multibyte integers are little-endian.

| Tag | Payload | Check |
| --- | --- | --- |
| Variable index | i16 midpoint | Recurse on both inclusive halves in order. Require a proper split. |
| 0x80 | u16 input | Forward interval lies wholly outside the open improvement interval. |
| 0x81 | two u16 inputs | Inputs are strictly ordered and the first output minimum exceeds the second maximum. |

The exporter uses only these three node types. It splits the last coefficient too, so there is no inverse-FMA leaf or implicit narrowing. All free coefficient domains start at the full finite ordinal range. The checker represents each value as an integer multiple of one minimum subnormal and rounds the exact product plus addend once, with ties to even. It merges signed zeros numerically for comparisons. Saturation at overflow extends the function monotonically and agrees with every admissible finite-intermediate tuple. The winner must stay finite for IEEE formats. Tanh bounds the signed product first, uses zero as the lower magnitude if the interval straddles zero, and applies the cap. Negative sigmoid inputs reverse the corner order.

In the free-offset tree, variable 6 ranges from zero through the encoding of 6. Zero denotes the signed split at zero. On that branch the first four variables range independently over a positive-side cubic's coefficients. Failure on nonnegative inputs eliminates every possible negative-side cubic. For positive thresholds variables 0–2 are the centered triple and 3–5 are the offset triple. Each witness must use one piece across the entire threshold subinterval. Splitting after 0x400a gives a common suffix starting at 0x400a on the small-threshold branch and a common prefix ending there on the large-threshold branch. Refuting a necessary subset of constraints suffices. The checker still evaluates both signed joins of the actual winner over the full domain.

The independent checker trusts Python integer arithmetic and python-flint for target enclosures. Its tree logic has no dependency on the Rust evaluator, search, goal construction, or project Python modules.

