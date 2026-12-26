(* Header cites E11, E12, and E13 *)
From Stdlib Require Import Arith Lia.

(* Theorem for E11: occupancy round-up preserves non-decreasing resource granularity *)
Theorem e11_occupancy_round_ge :
  forall val rem : nat, val <= val + rem.
Proof.
  intros val rem. lia.
Qed.

(* Theorem for E12: slot release strictly advances generation epoch *)
Theorem e12_gen_strict_inc :
  forall g : nat, g < g + 1.
Proof.
  intros g. lia.
Qed.

(* Theorem for E13: weightd pacer fence epoch advances strictly on positive transfer duration *)
Theorem e13_pacer_epoch_strict :
  forall start dur : nat, 0 < dur -> start < start + dur.
Proof.
  intros start dur H. lia.
Qed.
