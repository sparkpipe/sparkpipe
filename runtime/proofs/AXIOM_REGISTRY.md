# Runtime Formal Proof Axiom & Trust-Surface Registry (`BH_V_PROOF`)

- **Unproved `Axiom` / `Parameter` Count**: `0`
- **Incomplete `Admitted` / `admit` / `sorry` Count**: `0`
- **Verification Plane**: Plane-C `m5u2` (Lean 4) and `m5u3` (Rocq 9), `0` jobs on `m5u0..m5u1`.

| Invariant | Lean 4 Theorem (`SparkRuntimeInvariantsE11E12E13.lean`) | Rocq 9 Theorem (`SparkRuntimeInvariantsE11E12E13.v`) | C11 Lattice Proof | Status |
| :--- | :--- | :--- | :--- | :--- |
| `E11` | `e11_occupancy_bounded_by_sm` | `e11_occupancy_round_ge` | `proof_runtime_occupancy_lattice` | Discharged (`0` axioms) |
| `E12` | `e12_release_before_reuse` | `e12_gen_strict_inc` | `proof_runtime_occupancy_lattice` | Discharged (`0` axioms) |
| `E13` | `e13_pacer_deadline_monotone` | `e13_pacer_epoch_strict` | `proof_runtime_pacer_and_endpoint` | Discharged (`0` axioms) |
