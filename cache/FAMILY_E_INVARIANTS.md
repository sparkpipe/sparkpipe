# Family E — KV Cache, CoW Residency & Continuation Invariants (`E24`, `E25`, `E27`)

Authoritative Family `E` invariant bindings for `cache/` across `BH_V_EXT`, `BH_V_SPEC`, `BH_V_INV`, `BH_V_PROOF`, `BH_V_TEST`, and `BH_V_CODE`.

- **E24.** Whole-state KV model table & layered page transfer integrity — Model table descriptors enforce exact ABI/size parity and `entry_capacity <= logical_block_count`, backend initialization rolls back partial page-store state on failure, and layered page transfers enforce disjoint physical-page offsets. [proved | spec | code: SparkKvModelTableValidate, SparkKvBackendInitialize, SparkKvPageStoreCopyLayered]
- **E25.** Logical prefix identity and physical copy-on-write residency separation — Multi-pinned KV pages fork onto strictly distinct physical pages without aliasing and layered copies guard stride and address bounds fail-closed. [proved | spec | code: SparkKvPageStoreCopyLayered, SparkKvModelTableValidate]
- **E27.** Deterministic continuation & TTL expiry enforcement — Snapshot retention rejects ages exceeding the 24h TTL window and preserves exact byte counts across multi-layer device/host transfers. [proved | spec | code: SparkKvPageStoreCopyLayered, SparkKvBackendInitialize]
