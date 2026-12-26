# SparkPipe Zero-CUDA NVRM Runtime, Weightd Pacer & Resident Endpoint Subsystem (`BH_V_SPEC`)

Provides direct NVRM ioctl GPU device management and SM occupancy calculation, monotonic `weightd` PCIe/NVMe bandwidth pacing, and resident engine endpoint validation.

- **Invariants**: `runtime/FAMILY_E_INVARIANTS.md` (`E11`, `E12`, `E13`) and `runtime/RUNTIME_INVARIANTS.md`.
- **Mechanized Proofs**: `runtime/proofs/SparkRuntimeInvariantsE11E12E13.lean` (Lean 4 on `m5u2`), `runtime/proofs/SparkRuntimeInvariantsE11E12E13.v` (Rocq 9 on `m5u3`), and `runtime/tests/proofs/proof_sparkpipe_runtime.c`.
- **Earned Unit Harness**: `runtime/tests/unit/test_sparkpipe_runtime_unit.c` (`>= 80%` `B2` differential mutant detection).
