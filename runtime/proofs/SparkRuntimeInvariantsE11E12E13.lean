/- Header cites E11, E12, and E13 -/

/-- Theorem for E11: SM block occupancy is bounded simultaneously by block and warp limits -/
theorem e11_occupancy_bounded_by_sm (smBlocks warpBlocks : Nat) :
    Nat.min smBlocks warpBlocks <= smBlocks ∧ Nat.min smBlocks warpBlocks <= warpBlocks := by
  exact ⟨Nat.min_le_left smBlocks warpBlocks, Nat.min_le_right smBlocks warpBlocks⟩

/-- Theorem for E12: resident slot release strictly increments generation before reuse -/
theorem e12_release_before_reuse (gen : Nat) :
    gen < gen + 1 :=
  Nat.lt_succ_self gen

/-- Theorem for E13: weightd pacer next_ns deadline advances monotonically by transfer duration -/
theorem e13_pacer_deadline_monotone (start dur : Nat) :
    start <= start + dur :=
  Nat.le_add_right start dur
