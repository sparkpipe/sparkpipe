# Ring Collective & Transport External Guarantees (`BH_V_EXT`)

Demand-side transport and collective guarantees provided to `inference/`, `runtime/`, and `modules/`:

- **EXT-RING-001 (`SparkPackWindowRegionBytes`, `SparkPackWindowInitialize`)**: Collective pack-window region byte sizing saturates to `UINT64_MAX` on any 64-bit product or sum wrap and rejects undersized or rank-misconfigured descriptors fail-closed (`E37`).
- **EXT-RING-002 (`SparkFabricTopologyValidate`)**: Dual-rail and debug-ring 100GbE fabric configurations enforce ABI version, descriptor size, rank bounds (`2 <= node_count`, `local_node_index < node_count`), 100GbE link speed, and MTU envelope (`E36`).
- **EXT-RING-003 (`SparkHiddenTransportRdmaControlDeadlineNs`)**: Monotonic RDMA control deadline computation returns `0u` on zero timeout or `UINT64_MAX` wrap before entering `poll` (`E37`).
- **EXT-RING-004 (`SparkTpDeviceCollectiveMeshTopology`)**: Multi-round collective chunk schedules partition arbitrary non-power-of-two logical token batches exhaustively and disjointly in deterministic rank order (`E36`, `E50`).
