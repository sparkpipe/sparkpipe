# Cache Formal Proof Axiom & Trust-Surface Registry (`BH_V_PROOF`)

- **Unproved `Axiom` / `Parameter` Count**: `0`
- **Incomplete `Admitted` / `admit` / `sorry` Count**: `0`
- **Verification Plane**: Plane-C `m5u4` (Lean 4) and `m5u5` (Rocq 9), `0` jobs on `m5u0..m5u1`.

| Invariant | Lean 4 Theorem (`SparkCacheInvariantsE24E25E27.lean`) | Rocq 9 Theorem (`SparkCacheInvariantsE24E25E27.v`) | C11 Lattice Proof | Status |
| :--- | :--- | :--- | :--- | :--- |
| `E24` | `e24_bv32_table_entry_clamp`, `e24_table_entry_bound`, `e24_layered_page_disjoint` | `e24_entry_le_logical_blocks` | `proof_cache_table_bounds` | Discharged (`0` axioms) |
| `E25` | `e25_bv32_cow_no_alias`, `e25_cow_no_alias` | `e25_cow_fork_distinct` | `proof_cache_layered_copy_bounds` | Discharged (`0` axioms) |
| `E27` | `e27_bv64_expired_rejected`, `e27_expired_rejected` | `e27_ttl_window_strict` | `proof_cache_layered_copy_bounds` | Discharged (`0` axioms) |

- **Fixed-Width C11 Semantics (`SP-11`)**: `e24_bv32_table_entry_clamp`, `e25_bv32_cow_no_alias` (with explicit `pg < UINT32_MAX` capacity guard), and `e27_bv64_expired_rejected` model fixed-width `uint32_t` (`BitVec 32`) and `uint64_t` (`BitVec 64`) C11 semantics; unbounded `Nat`/`nat` lemmas serve strictly as arithmetic specification sketches under explicit non-overflow preconditions.
