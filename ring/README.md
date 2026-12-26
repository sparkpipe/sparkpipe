# SparkPipe Ring Transport & Collective Subsystem (`BH_V_SPEC`)

Implements deterministic multi-node ring/mesh collective windows, 100GbE RoCEv2 fabric validation, DFT3 little-endian draft-tree transport, and weight-stream RDMA completions.

- **Invariants**: `ring/FAMILY_E_INVARIANTS.md` (`E36`, `E37`, `E50`) and `ring/RING_INVARIANTS.md`.
- **Mechanized Proofs**: `ring/proofs/SparkRingCollectives.lean` (Lean 4), `ring/proofs/SparkRingCollectives.v` (Rocq 9), and `ring/proofs/proof_sparkpipe_ring.c`.
- **Earned Unit Harness**: `ring/tests/unit/test_sparkpipe_ring_unit.c` (`>= 80%` `B2` differential mutant detection).
