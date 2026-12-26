# Ring Subsystem Operational & Verification Scope (`BH_V_EXT`)

- **In-Scope Modules**: `ring/transport/pack_window.c`, `fabric_topology.c`, `rdma_control.c`, `rdma.c`, `hidden_transport.c`, `draft_bridge.c`, `draft_server.c`, `tp_device_collective.c`, `weight_stream.c`.
- **Formal & Sanitizer Plane**: Plane-C Lean 4 (`m5u2`) and Rocq 9 (`m5u3`) kernel verification + strict C11 ASan/UBSan (`0` jobs on `m5u0..m5u1`, `Fleet 5`, `Fleet 9`, or cold `omen5090`).
