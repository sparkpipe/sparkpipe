# Cache Subsystem Operational & Verification Scope (`BH_V_EXT`)

- **In-Scope Modules**: `cache/kv_model_table.c`, `cache/kv_cache.c`, `cache/kv_page_cache.c`, `cache/kv_page_store.c`, `cache/kv_page_store_warm.h`, `cache/kv_snapshot.c`, `cache/kv_snapshot_purge.c`, `cache/kv_ledger.c`, `cache/prefix_cache.c`, and `include/sparkpipe/spark_kv_*.h`.
- **Formal & Sanitizer Plane**: Plane-C Lean 4 (`m5u4`) and Rocq 9 (`m5u5`) mechanized proofs (`0` axioms) + strict C11 `-Werror` ASan/UBSan (`0` jobs on `m5u0..m5u1`, `Fleet 5`, `sparkc0`, or cold `omen5090`).
