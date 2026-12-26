# Stage Module Strict Lazy-Pack & Expert Lease Budget Specification (`BH_V_SPEC`)

1. **Strict Stage Contract & Row-Work Partition (`E28`)**: Stage modules require compile-time contract SHA-256 and ABI-v40 serving flags, and `SparkModelServingWorkKindUsesRows` partitions row-bearing work (`PREFILL`, `DECODE`) from non-row lifecycle operations (`RELEASE`, `CACHE_PUBLISH`).
2. **Bounded Expert & Residual Memory Budgets (`E29`)**: Stage KV slot bytes, residual banks (`SPARK_K3_RESIDUAL_BANK_BYTES_PER_ROW`), speculative verify caps (`<= 256`), and shard-aligned landing row budgets (`SPARK_DSV41_FLASH_STAGE_LANDING_ROWS`) remain bounded within per-rank `weightd` capacity.
