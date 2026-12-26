# SparkPipe Resident Decode & Speculative Draft Stage Modules Subsystem (`BH_V_SPEC`)

Packages per-model-family TP4/TP8/TP16 resident decode stages and DFlash2/DSpark/MTP draft stages behind the ABI-v40 `SparkModelServingAdapterInterface` and ABI-v8 `SparkStageRunnerModelInterface` contracts.

- **Invariants**: `modules/FAMILY_E_INVARIANTS.md` (`E28`, `E29`) and `modules/MODULES_INVARIANTS.md`.
- **Mechanized Proofs**: `modules/SparkModulesInvariantsE28E29.lean` (Lean 4 on `m5u6`), `modules/SparkModulesInvariantsE28E29.v` (companion `0`-axiom Rocq 9 proof on `m5u7`), and `modules/axk2_tp16_resident_decode_stage/tests/proofs/proof_sparkpipe_modules.c`.
- **Earned Unit Harness**: `modules/axk2_tp16_resident_decode_stage/tests/unit/test_sparkpipe_modules_unit.c` (`>= 80%` `B2` differential mutant detection).
