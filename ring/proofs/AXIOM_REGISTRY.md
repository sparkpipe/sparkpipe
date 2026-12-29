# Ring Formal Proof Axiom & Trust-Surface Registry (`BH_V_PROOF`)

- **Unproved `Axiom` / `Parameter` Count**: `0`
- **Incomplete `Admitted` / `admit` / `sorry` Count**: `0`
- **Verification Plane**: Plane-C `m5u2` (Lean 4) and `m5u3` (Rocq 9), `0` jobs on `m5u0..m5u1`.

| Invariant | Lean 4 Theorem (`SparkRingCollectives.lean`) | Rocq 9 Theorem (`SparkRingCollectives.v`) | C11 Lattice Proof | Status |
| :--- | :--- | :--- | :--- | :--- |
| `E36` | `e36_bv32_le_roundtrip`, `e36_u32_le_roundtrip`, `e36_rank_index_valid` | `e36_rank_valid_bounds` | `proof_sparkpipe_ring.c:prove_ring_wire_and_rank` | Discharged (`0` axioms) |
| `E37` | `e37_bv64_region_sum_no_wrap`, `e37_region_sum_monotone`, `e37_occupancy_step_le` | `e37_region_monotone` | `proof_sparkpipe_ring.c:prove_ring_pack_overflow` | Discharged (`0` axioms) |
| `E50` | `e50_bv32_two_round_sum`, `e50_two_round_sum`, `e50_ring_step_conservation` | `e50_chunk_conservation` | `proof_sparkpipe_ring.c:prove_ring_chunk_partition` | Discharged (`0` axioms) |

- **Fixed-Width C11 Semantics (`SP-11`)**: `e36_bv32_le_roundtrip`, `e37_bv64_region_sum_no_wrap`, and `e50_bv32_two_round_sum` model fixed-width `uint32_t` (`BitVec 32`) and `uint64_t` (`BitVec 64`) modular arithmetic under the exact C11 pre-addition guard `expert_bytes <= UINT64_MAX - dense_bytes` enforced by `SparkPackWindowRegionBytes`; unbounded `Nat`/`nat` lemmas serve strictly as arithmetic specification sketches under explicit non-overflow preconditions.
