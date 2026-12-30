import FmaExact.Certificate

/-!
# FmaExact

Soundness of pure monotone interval refutations for Horner and Estrin
polynomials, and the threshold decomposition for a fixed two-piece split.
-/

namespace FmaExact

/-- For a fixed lop3 split, the two goals may include box membership,
witnesses and all within-piece comparisons. The threshold lattice need
only contain the attainable left boundary values. -/
theorem two_piece_junction_sound {L R : Type} (lattice : Span)
    (sPrev s : Nat) (leftGoals : L → Prop) (rightGoals : R → Prop)
    (evalLeft : Nat → L → Int) (evalRight : Nat → R → Int)
    (finiteLeft : ∀ l, leftGoals l → lattice.Contains (evalLeft sPrev l))
    (excluded : ∀ t, lattice.Contains t →
      (¬ ∃ l, leftGoals l ∧ evalLeft sPrev l ≤ t) ∨
      (¬ ∃ r, rightGoals r ∧ t ≤ evalRight s r)) :
    ¬ ∃ l r, leftGoals l ∧ rightGoals r ∧ evalLeft sPrev l ≤ evalRight s r := by
  rintro ⟨l, r, hl, hr, junction⟩
  rcases excluded (evalLeft sPrev l) (finiteLeft l hl) with noLeft | noRight
  · exact noLeft ⟨l, hl, Int.le_refl _⟩
  · exact noRight ⟨r, hr, junction⟩

end FmaExact
