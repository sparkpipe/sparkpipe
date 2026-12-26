# Runtime Subsystem Invariant Ledger (`BH_V_INV`)

- **RUNTIME-01 (`E11`)**: `SparkNvrmOccupancy` returns `0` on null limits, zero threads, `warps > warps_per_sm`, `per_warp > registers_per_sm`, or `per_block > shared_per_sm`, and `SparkModelResidentEndpointValidate` enforces mutually exclusive UNIX/TCP descriptors.
- **RUNTIME-02 (`E12`)**: Resident slot generation epochs advance strictly (`g < g + 1`) across release-before-reuse transitions.
- **RUNTIME-03 (`E13`)**: `SparkWeightdPacerTake` enforces fail-closed refusal when `serving != 0 && bytes_per_second == 0` and monotonic `next_ns` advancement with exact `wait_ns` accounting.
