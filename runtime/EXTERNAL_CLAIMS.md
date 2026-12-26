# Runtime NVRM Occupancy, Weightd Pacer & Resident Endpoint External Guarantees (`BH_V_EXT`)

Demand-side contracts guaranteed by `runtime/` to `inference/`, `modules/`, `node/`, and `deployment/`:

- **EXT-RUNTIME-001 (`SparkModelResidentEndpointValidate`)**: Resident engine UNIX/TCP endpoints enforce ABI version `1`, exact descriptor bytes, zeroed reserved words, mutually exclusive UNIX-vs-TCP transport fields, and `1 <= tcp_port <= 65535` (`E11`).
- **EXT-RUNTIME-002 (`SparkNvrmOccupancy`)**: SM block occupancy strictly respects simultaneous block, warp, 256-register-granularity warp register, and 128-byte-granularity shared-memory ceilings (`E11`, `E12`).
- **EXT-RUNTIME-003 (`SparkWeightdPacerInitialize`, `SparkWeightdPacerTake`)**: Serving-mode `weightd` transfers fail closed with `SPARK_STATUS_CAPACITY_EXCEEDED` and increment `refused_count` when `bytes_per_second == 0`, sleep until `next_ns` when behind deadline, and advance `next_ns` monotonically without 64-bit wrap (`E13`).
