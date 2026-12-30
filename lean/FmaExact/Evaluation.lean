import Std

/-!
Closed intervals of native ordinals. The multiplier is a nonnegative input
encoding. Arithmetic, including the separately rounded square in Estrin, is
supplied by the caller. We need no algebraic identities for rounded operations.
-/

namespace FmaExact

structure Span where
  lo : Int
  hi : Int
  deriving Repr, DecidableEq

def Span.Contains (s : Span) (x : Int) : Prop := s.lo ≤ x ∧ x ≤ s.hi

def Span.disjoint (s t : Span) : Bool :=
  decide (s.hi < t.lo ∨ t.hi < s.lo ∨ s.hi < s.lo ∨ t.hi < t.lo)

theorem Span.disjoint_excludes {s t : Span} {x : Int} (d : s.disjoint t = true)
    (hs : s.Contains x) (ht : t.Contains x) : False := by
  unfold disjoint at d
  unfold Contains at hs ht
  have := of_decide_eq_true d
  omega

abbrev Fma := Nat → Int → Int → Int

def MonotoneFma (fma : Fma) : Prop :=
  ∀ (u : Nat) ⦃y₁ y₂ c₁ c₂ : Int⦄, y₁ ≤ y₂ → c₁ ≤ c₂ → fma u y₁ c₁ ≤ fma u y₂ c₂

/-- Degree n means n+1 coefficients, with the constant at index zero. -/
abbrev Coeffs (n : Nat) := Fin (n + 1) → Int
abbrev Box (n : Nat) := Fin (n + 1) → Span

variable {n : Nat}

def InBox (cs : Coeffs n) (B : Box n) : Prop := ∀ i, (B i).Contains (cs i)

def corners (eval : Coeffs n → Int) (B : Box n) : Span :=
  ⟨eval (fun i => (B i).lo), eval (fun i => (B i).hi)⟩

def evalHorner (fma : Fma) (u : Nat) : {d : Nat} → Coeffs d → Int
  | 0, cs => cs 0
  | d+1, cs => fma u (evalHorner fma u (d := d) (fun i => cs i.succ)) (cs 0)

theorem horner_mono {fma : Fma} (hm : MonotoneFma fma) (u : Nat)
    {cs ds : Coeffs n} (h : ∀ i, cs i ≤ ds i) :
    evalHorner fma u cs ≤ evalHorner fma u ds := by
  induction n with
  | zero => exact h 0
  | succ d ih =>
    simp only [evalHorner]
    exact hm u (ih (fun i => h i.succ)) (h 0)

theorem eval_horner_in_interval {fma : Fma} (hm : MonotoneFma fma) (u : Nat)
    {cs : Coeffs n} {B : Box n} (h : InBox cs B) :
    (corners (evalHorner fma u) B).Contains (evalHorner fma u cs) :=
  ⟨horner_mono hm u (fun i => (h i).1), horner_mono hm u (fun i => (h i).2)⟩

inductive Estrin : Nat → Type where
  | cubic : Estrin 3
  | quartic : Estrin 4
  deriving Repr

/-- The high pair is extended by the leading term only in the quartic tree. -/
def evalEstrin (fma : Fma) (square : Nat → Nat) (u : Nat) :
    {d : Nat} → Estrin d → Coeffs d → Int
  | _, .cubic, cs =>
    fma (square u) (fma u (cs 3) (cs 2)) (fma u (cs 1) (cs 0))
  | _, .quartic, cs =>
    fma (square u) (fma (square u) (cs 4) (fma u (cs 3) (cs 2)))
      (fma u (cs 1) (cs 0))

theorem estrin_mono {fma : Fma} (hm : MonotoneFma fma) (square : Nat → Nat)
    (u : Nat) (e : Estrin n) {cs ds : Coeffs n} (h : ∀ i, cs i ≤ ds i) :
    evalEstrin fma square u e cs ≤ evalEstrin fma square u e ds := by
  cases e with
  | cubic =>
    exact hm (square u) (hm u (h 3) (h 2)) (hm u (h 1) (h 0))
  | quartic =>
    exact hm (square u) (hm (square u) (h 4) (hm u (h 3) (h 2))) (hm u (h 1) (h 0))

theorem eval_estrin_in_interval {fma : Fma} (hm : MonotoneFma fma)
    (square : Nat → Nat) (u : Nat) (e : Estrin n) {cs : Coeffs n} {B : Box n}
    (h : InBox cs B) :
    (corners (evalEstrin fma square u e) B).Contains (evalEstrin fma square u e cs) :=
  ⟨estrin_mono hm square u e (fun i => (h i).1),
   estrin_mono hm square u e (fun i => (h i).2)⟩

end FmaExact
