# Ring Subsystem Invariant Ledger (`BH_V_INV`)

- **RING-01 (`E36`)**: Fabric rank bounds (`2 <= node_count`, `local_node_index < node_count`), 100GbE link speed, MTU bounds, and little-endian `U32` framing identity (`SparkFabricTopologyValidate`).
- **RING-02 (`E37`)**: 64-bit overflow-closed pack-window region byte sizing (`SparkPackWindowRegionBytes`) and RDMA deadline saturation (`SparkHiddenTransportRdmaControlDeadlineNs`).
- **RING-03 (`E50`)**: Exact multi-round collective chunk partition and occupancy bound conservation (`SparkPackWindowInitialize`).
