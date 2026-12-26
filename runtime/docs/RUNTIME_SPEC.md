# Runtime Occupancy, Slot Generation & Weightd Fence Pacing Specification (`BH_V_SPEC`)

1. **Persistent Resident Engine & SM Occupancy (`E11`)**: `SparkModelResidentEndpointValidate` validates resident UNIX/TCP descriptors fail-closed, and `SparkNvrmOccupancy` bounds active blocks per SM by `min(blocks_per_sm, warps_per_sm / warps, reg_blocks, shared_blocks)`.
2. **Release-Precedes-Reuse Generation Monotonicity (`E12`)**: Slot release strictly advances generation epoch `g < g + 1` prior to reassignment.
3. **Monotonic Device/Weightd Deadline Lifetime (`E13`)**: `SparkWeightdPacerTake` enforces `128`-bit intermediate nanosecond scaling `(bytes * 1e9) / bytes_per_second`, saturating `next_ns` at `UINT64_MAX` and sleeping `start - now` when `next_ns > now`.
