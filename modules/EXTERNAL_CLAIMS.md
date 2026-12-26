# Resident Decode & Draft Stage Modules External Guarantees (`BH_V_EXT`)

Demand-side contracts guaranteed by `modules/` to `inference/stage/`, `runtime/`, and `scheduler/`:

- **EXT-MODULES-001 (`SparkModelServingWorkKindUsesRows`)**: Only `PREFILL` (`1`) and `DECODE` (`2`) work submissions consume stage execution rows; `RELEASE` (`3`), `CACHE_PUBLISH` (`4`), and unknown work kinds consume zero rows (`E28`).
- **EXT-MODULES-002 (`SPARK_K3_SERVING_VERIFY_ROWS`, `SPARK_QWEN38_27B_STAGE_VERIFY_ROWS`, `SPARK_DSV41_FLASH_STAGE_VERIFY_ROWS`)**: Per-stage speculative verify row budgets never exceed `SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE` (`256`), and `SPARK_DSV41_FLASH_STAGE_LANDING_KEYS` / `LANDING_ROWS` preserve 8-key shard-grain alignment (`E28`, `E29`).
- **EXT-MODULES-003 (`e29_lease_within_budget`, `e29_weightd_lease_budget_sound`)**: Active `weightd` expert leases plus reserved stage residual banks stay strictly within per-rank memory budgets (`E29`).
