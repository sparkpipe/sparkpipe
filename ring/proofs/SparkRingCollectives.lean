theorem e50_two_round_sum (a b : Nat) (h : a <= b) : a + (b - a) = b :=
  Nat.add_sub_of_le h

theorem e50_ring_step_conservation (h t c : Nat) (hc : t <= c) :
    (if t = 0 then h + t else (h + 1) + (t - 1)) = h + t /\
    (if t = 0 then t else t - 1) <= c := by
  split <;> omega

theorem e37_occupancy_step_le (n occ : Nat) (h : occ <= n) :
    (if occ < n then occ + 1 else occ) <= n := by
  split <;> omega

theorem e37_region_sum_monotone (dc dcap ec ecap : Nat) :
    dc * dcap <= dc * dcap + ec * ecap :=
  Nat.le_add_right (dc * dcap) (ec * ecap)

theorem e36_u32_le_roundtrip (w : Nat) (h : w < 4294967296) :
    (w % 256) + 256 * ((w / 256) % 256) + 65536 * ((w / 65536) % 256) + 16777216 * (w / 16777216) = w := by
  omega

theorem e36_rank_index_valid (rk n : Nat) (hn : 2 <= n) (hr : rk < n) :
    rk + 1 <= n /\ 0 < n := by
  omega
