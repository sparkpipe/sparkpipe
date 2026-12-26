# Cache Subsystem Invariant Ledger (`BH_V_INV`)

- **CACHE-01 (`E24`)**: `SparkKvModelTableValidate` rejects ABI mismatches, null table pointers, zero capacities, and `entry_capacity > logical_block_count`, while `SparkKvBackendInitialize` destroys `page_store` on `SparkKvPageCacheInitialize` error.
- **CACHE-02 (`E25`)**: Copy-on-write page forks (`1 < pin`) never alias the source page (`cow_page pg pin != pg`) and `SparkKvPageStoreCopyLayered` enforces disjoint stride offsets.
- **CACHE-03 (`E27`)**: Snapshot retention rejects expired ages (`86,400,000 < age`) and aborts multi-layer page copies on first non-OK transfer callback.
