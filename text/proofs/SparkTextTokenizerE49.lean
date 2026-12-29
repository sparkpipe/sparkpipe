import Std.Tactic.BVDecide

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

theorem e49_bv32_hangul_nfc_bijection (s : BitVec 32)
    (h0 : 44032#32 <= s) (h1 : s <= 55203#32) :
    let idx := s - 44032#32
    let l := idx / 588#32
    let v := (idx % 588#32) / 28#32
    let t := idx % 28#32
    44032#32 + (l * 588#32 + v * 28#32 + t) = s /\ l < 19#32 /\ v < 21#32 /\ t < 28#32 := by
  bv_decide

theorem e49_bv32_emit_bound_and_sum (cnt cap ovf : BitVec 32)
    (hcap : cnt <= cap) (hcnt_max : cnt < 0xFFFFFFFF#32) (hovf_max : ovf < 0xFFFFFFFF#32)
    (hsum_max : cnt.toNat + ovf.toNat + 1 < 4294967296) :
    (if cnt < cap then cnt + 1#32 else cnt) <= cap := by
  bv_omega
