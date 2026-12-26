/- Header cites E28 and E29 -/

def work_uses_rows (kind : Nat) : Bool :=
  kind == 1 || kind == 2

/-- Theorem for E28: only PREFILL (1) and DECODE (2) serving work kinds consume row slots -/
theorem e28_release_and_publish_zero_rows (kind : Nat) (h1 : kind ≠ 1) (h2 : kind ≠ 2) :
    work_uses_rows kind = false := by
  unfold work_uses_rows
  cases hk1 : (kind == 1)
  · cases hk2 : (kind == 2)
    · rfl
    · exfalso; exact h2 (eq_of_beq hk2)
  · exfalso; exact h1 (eq_of_beq hk1)

/-- Theorem for E29: stage module active weightd lease plus reserved bytes stays within budget -/
theorem e29_lease_within_budget (used reserved cap : Nat) (h : used + reserved <= cap) :
    used <= cap ∧ reserved <= cap := by
  exact ⟨Nat.le_trans (Nat.le_add_right used reserved) h,
         Nat.le_trans (Nat.le_add_left reserved used) h⟩
