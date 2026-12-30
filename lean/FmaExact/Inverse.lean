import FmaExact.Evaluation

namespace FmaExact

def Nondecreasing (f : Int → Int) : Prop := ∀ ⦃x y⦄, x ≤ y → f x ≤ f y

/-- Search [l,h) for the first ordinal whose image reaches g, returning h
when there is none. The half-open upper endpoint can be a sentinel. -/
def lowerBound (f : Int → Int) (g l h : Int) : Int :=
  if l < h then
    let m := (l + h) / 2
    if f m < g then lowerBound f g (m+1) h else lowerBound f g l m
  else l
termination_by (h - l).toNat
decreasing_by all_goals omega

theorem lowerBound_spec {f : Int → Int} (hm : Nondecreasing f) (g l h : Int)
    (hlh : l ≤ h) :
    l ≤ lowerBound f g l h ∧ lowerBound f g l h ≤ h ∧
    ∀ y, l ≤ y → y < h → (lowerBound f g l h ≤ y ↔ g ≤ f y) := by
  fun_induction lowerBound f g l h with
  | case1 l h _ m _ ih =>
    obtain ⟨lb, ub, spec⟩ := ih (by omega)
    refine ⟨by omega, ub, ?_⟩
    intro y yl yh
    by_cases ym : y ≤ m
    · have := hm ym
      omega
    · exact spec y (by omega) yh
  | case2 l h _ m _ ih =>
    obtain ⟨lb, ub, spec⟩ := ih (by omega)
    refine ⟨lb, by omega, ?_⟩
    intro y yl yh
    by_cases ym : y < m
    · exact spec y yl ym
    · have := hm (Int.not_lt.mp ym)
      omega
  | case3 => exact ⟨Int.le_refl _, hlh, fun _ _ _ => by omega⟩

/-- Two lower bounds, as in Format::preimage. Missing supports give
sentinels one above or below the closed domain. -/
def inverse (f : Int → Int) (domain goal : Span) : Span :=
  ⟨lowerBound f goal.lo domain.lo (domain.hi + 1),
   lowerBound f (goal.hi + 1) domain.lo (domain.hi + 1) - 1⟩

theorem inverse_spec {f : Int → Int} (hm : Nondecreasing f)
    {domain goal : Span} {y : Int} (hy : domain.Contains y) :
    (inverse f domain goal).Contains y ↔ goal.Contains (f y) := by
  obtain ⟨yl, yh⟩ := hy
  have spec := fun g => (lowerBound_spec hm g domain.lo (domain.hi + 1)
    (by omega)).2.2 y yl (by omega)
  have := spec (goal.hi + 1)
  change lowerBound f goal.lo domain.lo (domain.hi + 1) ≤ y ∧
    y ≤ lowerBound f (goal.hi + 1) domain.lo (domain.hi + 1) - 1 ↔ _
  rw [spec goal.lo]
  unfold Span.Contains
  omega

def LeastGE (f : Int → Int) (domain : Span) (g lo : Int) : Prop :=
  domain.Contains lo ∧ g ≤ f lo ∧ ∀ y, domain.Contains y → g ≤ f y → lo ≤ y

def GreatestLE (f : Int → Int) (domain : Span) (g hi : Int) : Prop :=
  domain.Contains hi ∧ f hi ≤ g ∧ ∀ y, domain.Contains y → f y ≤ g → y ≤ hi

/-- With both supports present the interval between them is exactly the
preimage, including when a jump in the rounded map skips the whole goal. -/
theorem inverse_fma_sound {fma : Fma} {u : Nat} {c lo hi : Int} {domain goal : Span}
    (hm : Nondecreasing (fun y => fma u y c))
    (hl : LeastGE (fun y => fma u y c) domain goal.lo lo)
    (hh : GreatestLE (fun y => fma u y c) domain goal.hi hi) :
    (∀ y, domain.Contains y ∧ goal.Contains (fma u y c) ↔ lo ≤ y ∧ y ≤ hi) ∧
    (lo > hi → ¬ ∃ y, domain.Contains y ∧ goal.Contains (fma u y c)) := by
  have enclose : ∀ y, domain.Contains y ∧ goal.Contains (fma u y c) → lo ≤ y ∧ y ≤ hi :=
    fun y h => ⟨hl.2.2 y h.1 h.2.1, hh.2.2 y h.1 h.2.2⟩
  constructor
  · intro y
    refine ⟨enclose y, ?_⟩
    rintro ⟨ly, yh⟩
    exact ⟨⟨Int.le_trans hl.1.1 ly, Int.le_trans yh hh.1.2⟩,
      Int.le_trans hl.2.1 (hm ly), Int.le_trans (hm yh) hh.2.1⟩
  · rintro h ⟨y, hy⟩
    have := enclose y hy
    omega

end FmaExact
