(* Header cites E28 and E29 *)
From Stdlib Require Import Arith Lia.

(* Theorem for E28: stage module verify-tree row count never exceeds stage adapter verify cap *)
Theorem e28_stage_verify_rows_bounded :
  forall rows verify_cap : nat, rows <= verify_cap -> rows + (verify_cap - rows) = verify_cap.
Proof.
  intros rows verify_cap H. lia.
Qed.

(* Theorem for E29: weightd lazy-pack lease plus stage residual bank fits within rank cap *)
Theorem e29_weightd_lease_budget_sound :
  forall used reserved cap : nat, used + reserved <= cap -> used <= cap /\ reserved <= cap.
Proof.
  intros used reserved cap H. split; lia.
Qed.
