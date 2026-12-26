# Family E — Ring Transport & Collective Invariants (E36, E37, E50)

Authoritative Family `E` invariant bindings for `ring/` across `BH_V_EXT`, `BH_V_SPEC`, `BH_V_INV`, `BH_V_PROOF`, `BH_V_TEST`, and `BH_V_CODE`.

- **E36.** Deterministic fixed-order collective topology and little-endian DFT3 wire round-trip — Fabric topology validation enforces valid rank bounds (`local_node_index < node_count`, `node_count >= 2`) and 100GbE MTU envelopes, while 32-bit little-endian wire framing reconstructs every word bit-exactly. [proved | spec | code: SparkFabricTopologyValidate, SparkPackWindowInitialize]
- **E37.** Overflow-closed collective pack-window and RDMA deadline arithmetic — Pack-window byte region calculation and RDMA monotonic deadline conversion saturate fail-closed (`UINT64_MAX` or `0u`) whenever 64-bit multiplication or addition would wrap. [proved | spec | code: SparkPackWindowRegionBytes, SparkHiddenTransportRdmaControlDeadlineNs]
- **E50.** Logical-batch-preserving multi-round collective chunk conservation — Multi-round collective chunking decomposes arbitrary non-power-of-two batches `[0, total)` into contiguous disjoint slices whose lengths sum identically to `total` without truncating tail tokens. [proved | spec | code: SparkPackWindowRegionBytes, SparkTpDeviceCollectiveMeshTopology]
