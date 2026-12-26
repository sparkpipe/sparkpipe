# Modules Subsystem Invariant Ledger (`BH_V_INV`)

- **MODULES-01 (`E28`)**: `SparkModelServingWorkKindUsesRows` returns `1` exclusively for `PREFILL` (`1`) and `DECODE` (`2`) and `0` for `RELEASE` (`3`), `CACHE_PUBLISH` (`4`), and unmapped work kinds.
- **MODULES-02 (`E29`)**: Stage module KV page bytes (`AXK2`, `Qwen3.8-27B`), K3 residual bank bytes, verify row caps (`256`), and DSV4.1-Flash shard-aligned landing keys/rows satisfy exact per-rank budget bounds (`used + reserved <= cap`).
