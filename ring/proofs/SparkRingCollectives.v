From Stdlib Require Import Arith Lia.

Theorem e50_chunk_conservation : forall total cap : nat,
  cap <= total -> cap + (total - cap) = total.
Proof. intros total cap H. lia. Qed.

Theorem e37_region_monotone : forall dense_b expert_b : nat,
  dense_b <= dense_b + expert_b /\ expert_b <= dense_b + expert_b.
Proof. intros dense_b expert_b. lia. Qed.

Theorem e36_rank_valid_bounds : forall rk n : nat,
  2 <= n -> rk < n -> rk + 1 <= n /\ 1 < n.
Proof. intros rk n Hn Hr. lia. Qed.
