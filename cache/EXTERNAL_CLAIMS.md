# KV Cache, Page Store & Snapshot External Guarantees (`BH_V_EXT`)

Demand-side contracts guaranteed by `cache/` to `inference/`, `runtime/`, `scheduler/`, and `modules/`:

- **EXT-CACHE-001 (`SparkKvModelTableValidate`, `SparkKvBackendInitialize`)**: KV model table ABI versions, descriptor sizes, non-zero sequence/entry/bucket capacities, and `entry_capacity <= logical_block_count` bounds fail closed before backend initialization, rolling back `SparkKvPageStoreDestroy` on page-cache failure (`E24`).
- **EXT-CACHE-002 (`SparkKvPageStoreCopyLayered`)**: Layered device-host KV page transfers reject null pointers, invalid directions, out-of-range `physical_page >= page_count`, stride underflows, and 64-bit address/size overflows (`E24`, `E25`).
- **EXT-CACHE-003 (`cow_page`, `ttl_ok`)**: Multi-pinned KV prefix pages fork onto disjoint physical pages without aliasing (`E25`), and expired 24h (`86,400,000 ms`) snapshot entries fail closed (`E27`).
