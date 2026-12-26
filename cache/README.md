# SparkPipe KV Cache, Layered Page Store & Snapshot Subsystem (`BH_V_SPEC`)

Implements multi-tier resident KV arenas, copy-on-write prefix page sharing, layered device-to-host NVMe page stores, and checksummed 24h TTL snapshot persistence.

- **Invariants**: `cache/FAMILY_E_INVARIANTS.md` (`E24`, `E25`, `E27`) and `cache/CACHE_INVARIANTS.md`.
- **Mechanized Proofs**: `cache/proofs/SparkCacheInvariantsE24E25E27.lean` (Lean 4 on `m5u4`), `cache/proofs/SparkCacheInvariantsE24E25E27.v` (Rocq 9 on `m5u5`), and `cache/tests/proofs/proof_sparkpipe_cache.c`.
- **Earned Unit Harness**: `cache/tests/unit/test_sparkpipe_cache_unit.c` (`>= 80%` `B2` differential mutant detection).
