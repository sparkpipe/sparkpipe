# Family E — Stage Module Strict Lazy-Pack & Expert Residency Invariants (`E28`, `E29`)

Authoritative Family `E` invariant bindings for `modules/` across `BH_V_EXT`, `BH_V_SPEC`, `BH_V_INV`, `BH_V_PROOF`, `BH_V_TEST`, and `BH_V_CODE`.

- **E28.** Strict stage adapter ABI & row-work partition — Stage serving adapters enforce ABI-v40 capability/submission flags, bounded verify-tree row limits (`<= 256`), and exact row-consumption partitioning (`PREFILL`/`DECODE` vs `RELEASE`/`CACHE_PUBLISH`). [proved | spec | code: SparkModelServingWorkKindUsesRows]
- **E29.** Bounded stage expert & KV landing residency — Active `weightd` expert leases, per-row residual banks, compressed/full KV page slots, and shard-aligned Engram landing rows stay strictly within declared per-rank memory budgets. [proved | spec | code: SparkModelServingWorkKindUsesRows]
