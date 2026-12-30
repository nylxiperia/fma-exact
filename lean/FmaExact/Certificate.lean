import FmaExact.Inverse

/-!
Refutation certificates for the pure monotone fragment. Witnesses are
single closed goals on polynomial outputs. Monotonicity is required on
a separate finite set of input encodings, which can include non-witnesses.
-/

namespace FmaExact

inductive Schedule : Nat → Type where
  | horner {n : Nat} : Schedule n
  | estrin {n : Nat} (e : Estrin n) : Schedule n

structure Witness where
  u : Nat
  goal : Span
  deriving Repr

structure Problem (n : Nat) where
  fma : Fma
  square : Nat → Nat
  schedule : Schedule n
  witnesses : List Witness
  monoInputs : List Nat

variable {n : Nat}

def Problem.eval (p : Problem n) (u : Nat) : Coeffs n → Int :=
  match p.schedule with
  | .horner => evalHorner p.fma u
  | .estrin e => evalEstrin p.fma p.square u e

def Problem.Satisfies (p : Problem n) (cs : Coeffs n) : Prop :=
  (∀ w ∈ p.witnesses, w.goal.Contains (p.eval w.u cs)) ∧
  (∀ x₁ ∈ p.monoInputs, ∀ x₂ ∈ p.monoInputs, x₁ < x₂ → p.eval x₁ cs ≤ p.eval x₂ cs)

theorem Problem.encloses {p : Problem n} (hm : MonotoneFma p.fma) (u : Nat)
    {B : Box n} {cs : Coeffs n} (h : InBox cs B) :
    (corners (p.eval u) B).Contains (p.eval u cs) := by
  unfold eval
  cases p.schedule with
  | horner => exact eval_horner_in_interval hm u h
  | estrin e => exact eval_estrin_in_interval hm p.square u e h

/-- With singleton outer coefficients, only the leading coefficient varies. -/
def fixedOuter (B : Box n) : Bool :=
  decide (∀ i, i ≠ Fin.last n → (B i).lo = (B i).hi)

def withLast (B : Box n) (y : Int) : Coeffs n :=
  fun i => if i = Fin.last n then y else (B i).lo

def lastSpan (p : Problem n) (B : Box n) (w : Witness) : Span :=
  inverse (fun y => p.eval w.u (withLast B y)) (B (Fin.last n)) w.goal

theorem lastSpan_sound {p : Problem n} (hm : MonotoneFma p.fma)
    {B : Box n} {cs : Coeffs n} (h : InBox cs B) (fixed : fixedOuter B = true)
    {w : Witness} (hw : w.goal.Contains (p.eval w.u cs)) :
    (lastSpan p B w).Contains (cs (Fin.last n)) := by
  have mono : Nondecreasing (fun y => p.eval w.u (withLast B y)) := by
    intro x y xy
    have le : ∀ i, withLast B x i ≤ withLast B y i := by
      intro i
      unfold withLast
      split
      · exact xy
      · exact Int.le_refl _
    unfold Problem.eval
    cases p.schedule with
    | horner => exact horner_mono hm w.u le
    | estrin e => exact estrin_mono hm p.square w.u e le
  have eq : withLast B (cs (Fin.last n)) = cs := by
    funext i
    unfold withLast
    split
    · next hi => rw [hi]
    · next hi =>
      unfold fixedOuter at fixed
      have := of_decide_eq_true fixed i hi
      obtain ⟨lb, ub⟩ := h i
      omega
  unfold lastSpan
  rw [inverse_spec mono (h (Fin.last n))]
  exact eq.symm ▸ hw

inductive CertTree where
  | split (var : Nat) (mid : Int) (left right : CertTree)
  | forwardEmpty (witnessIdx : Nat)
  | lastCoeffEmpty (w1 w2 : Nat)
  | monoConflict (x1 x2 : Nat)
  deriving Repr

def leftBox (B : Box n) (i : Fin (n+1)) (mid : Int) : Box n :=
  fun j => if j = i then ⟨(B i).lo, mid⟩ else B j

def rightBox (B : Box n) (i : Fin (n+1)) (mid : Int) : Box n :=
  fun j => if j = i then ⟨mid + 1, (B i).hi⟩ else B j

theorem split_covers {B : Box n} {cs : Coeffs n} (h : InBox cs B)
    (i : Fin (n+1)) (mid : Int) :
    InBox cs (leftBox B i mid) ∨ InBox cs (rightBox B i mid) := by
  by_cases le : cs i ≤ mid
  · left
    intro j
    by_cases eq : j = i
    · subst j
      rw [leftBox, ite_eq_left rfl]
      exact ⟨(h i).1, le⟩
    · rw [leftBox, ite_eq_right eq]
      exact h j
  · right
    intro j
    by_cases eq : j = i
    · subst j
      rw [rightBox, ite_eq_left rfl]
      exact ⟨by change mid + 1 ≤ cs i; omega, (h i).2⟩
    · rw [rightBox, ite_eq_right eq]
      exact h j

/-- Witness references are zero-based indices. Conflict leaves carry actual
input encodings. Reject invalid references and non-progressing splits. -/
def checkCert (p : Problem n) : CertTree → Box n → Bool
  | .split v mid left right, B =>
    if hv : v < n + 1 then
      let i := (⟨v, hv⟩ : Fin (n+1))
      decide ((B i).lo ≤ mid ∧ mid < (B i).hi) &&
        checkCert p left (leftBox B i mid) && checkCert p right (rightBox B i mid)
    else false
  | .forwardEmpty idx, B =>
    match p.witnesses[idx]? with
    | some w => (corners (p.eval w.u) B).disjoint w.goal
    | none => false
  | .lastCoeffEmpty a b, B =>
    match p.witnesses[a]?, p.witnesses[b]? with
    | some w, some v => fixedOuter B && (lastSpan p B w).disjoint (lastSpan p B v)
    | _, _ => false
  | .monoConflict x₁ x₂, B =>
    decide (x₁ ∈ p.monoInputs ∧ x₂ ∈ p.monoInputs ∧ x₁ < x₂ ∧
      (corners (p.eval x₂) B).hi < (corners (p.eval x₁) B).lo)

/-- Every accepted tree refutes the conjunction of all goals and all
ordered input comparisons on the entire root box. -/
theorem checkCert_sound {p : Problem n} (hm : MonotoneFma p.fma)
    (tree : CertTree) (rootBox : Box n) (ok : checkCert p tree rootBox = true) :
    ¬ ∃ cs, InBox cs rootBox ∧ p.Satisfies cs := by
  induction tree generalizing rootBox with
  | split v mid left right ihl ihr =>
    rw [checkCert] at ok
    split at ok
    · next hv =>
      simp only [Bool.and_eq_true] at ok
      rintro ⟨cs, h, sat⟩
      rcases split_covers h ⟨v, hv⟩ mid with hl | hr
      · exact ihl _ ok.1.2 ⟨cs, hl, sat⟩
      · exact ihr _ ok.2 ⟨cs, hr, sat⟩
    · contradiction
  | forwardEmpty idx =>
    rintro ⟨cs, h, sat⟩
    rw [checkCert] at ok
    split at ok
    · next w hw =>
      exact Span.disjoint_excludes ok (Problem.encloses hm w.u h)
        (sat.1 w (List.mem_of_getElem? hw))
    · contradiction
  | lastCoeffEmpty a b =>
    rintro ⟨cs, h, sat⟩
    rw [checkCert] at ok
    split at ok
    · next w v hw hv =>
      rw [Bool.and_eq_true] at ok
      obtain ⟨fixed, disjoint⟩ := ok
      exact Span.disjoint_excludes disjoint
        (lastSpan_sound hm h fixed (sat.1 w (List.mem_of_getElem? hw)))
        (lastSpan_sound hm h fixed (sat.1 v (List.mem_of_getElem? hv)))
    · contradiction
  | monoConflict x₁ x₂ =>
    rintro ⟨cs, h, sat⟩
    rw [checkCert] at ok
    obtain ⟨h₁, h₂, lt, conflict⟩ := of_decide_eq_true ok
    have le := sat.2 x₁ h₁ x₂ h₂ lt
    have lower := (Problem.encloses hm x₁ h).1
    have upper := (Problem.encloses hm x₂ h).2
    omega

end FmaExact
