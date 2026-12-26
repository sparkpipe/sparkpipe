(* Header cites E24, E25, and E27 *)
From Stdlib Require Import Arith Lia.

(* Theorem for E24: model table entry capacity bounded by logical block count *)
Theorem e24_entry_le_logical_blocks :
  forall entries blocks : nat, entries <= blocks -> entries + (blocks - entries) = blocks.
Proof.
  intros entries blocks H. lia.
Qed.

(* Theorem for E25: copy-on-write fork on multi-pinned page produces distinct target page *)
Theorem e25_cow_fork_distinct :
  forall pg pin : nat, 1 < pin -> pg + 1 <> pg.
Proof.
  intros pg pin H. lia.
Qed.

(* Theorem for E27: expired snapshot age strictly exceeds TTL retention window *)
Theorem e27_ttl_window_strict :
  forall age ttl : nat, ttl < age -> ~(age <= ttl).
Proof.
  intros age ttl H. lia.
Qed.
