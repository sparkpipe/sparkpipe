# Text Formal Proof Axiom & Trust-Surface Registry (`BH_V_PROOF`)

- **Unproved `Axiom` / `Parameter` Count**: `0`
- **Incomplete `Admitted` / `admit` / `sorry` Count**: `0`
- **Verification Plane**: Plane-C `m5u4` (Lean 4) and `m5u5` (Rocq 9), `0` jobs on `m5u0..m5u1`.

| Invariant | Lean 4 Theorem (`SparkTextTokenizerE49.lean`) | Rocq 9 Theorem (`SparkTextTokenizerE49.v`) | C11 Lattice Proof | Status |
| :--- | :--- | :--- | :--- | :--- |
| `E49` | `e49_emit_bound_and_sum`, `e49_hangul_nfc_bijection`, `e49_step_gt` | `e49_emit_conservation`, `e49_b64_quad_bound` | `proof_sparkpipe_text.c:prove_hangul_bijection` | Discharged (`0` axioms) |

- **Fixed-Width C11 Semantics (`SP-11`)**: `e49_bv32_hangul_nfc_bijection` and `e49_bv32_emit_bound_and_sum` discharge fixed-width 32-bit `uint32_t` (`BitVec 32`) wraparound obligations matching `proof_sparkpipe_text.c`; unbounded `Nat`/`nat` lemmas serve strictly as arithmetic specification sketches under explicit non-overflow preconditions.
