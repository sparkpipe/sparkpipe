theorem e49_step_gt (x : Nat) : x + 1 > x := Nat.lt_succ_self x

theorem e49_text_core_step_ge (x : Nat) : x + 1 >= x := Nat.le_succ x

theorem e49_emit_bound_and_sum (cnt cap ovf : Nat) (h : cnt <= cap) :
    (if cnt < cap then cnt + 1 else cnt) <= cap /\
    (if cnt < cap then cnt + 1 else cnt) + (if cnt < cap then ovf else ovf + 1) = cnt + ovf + 1 := by
  split <;> omega

theorem e49_hangul_nfc_bijection (s : Nat) (h0 : 44032 <= s) (h1 : s <= 55203) :
    let idx := s - 44032
    let l := idx / 588
    let v := (idx % 588) / 28
    let t := idx % 28
    44032 + (l * 588 + v * 28 + t) = s /\ l < 19 /\ v < 21 /\ t < 28 := by
  omega

theorem e49_b64_output_bound (quads : Nat) :
    3 * quads <= 4 * quads := by
  omega
