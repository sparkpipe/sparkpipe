From Stdlib Require Import Arith Lia.

Theorem e49_emit_conservation : forall cnt cap ovf : nat,
  cnt < cap -> (cnt + 1) <= cap /\ (cnt + 1) + ovf = cnt + ovf + 1.
Proof. intros cnt cap ovf H. lia. Qed.

Theorem e49_emit_overflow_branch : forall cnt cap ovf : nat,
  cap <= cnt -> cnt + (ovf + 1) = cnt + ovf + 1.
Proof. intros cnt cap ovf H. lia. Qed.

Theorem e49_b64_quad_bound : forall quads : nat,
  3 * quads <= 4 * quads.
Proof. intros quads. lia. Qed.
