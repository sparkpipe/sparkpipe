# Family E — Runtime Persistence, Slot Generation & Fence Lifetime Invariants (`E11`, `E12`, `E13`)

Authoritative Family `E` invariant bindings for `runtime/` across `BH_V_EXT`, `BH_V_SPEC`, `BH_V_INV`, `BH_V_PROOF`, `BH_V_TEST`, and `BH_V_CODE`.

- **E11.** Resident engine endpoint & SM resource bounds — Resident UNIX/TCP endpoints validate ABI/transport exclusivity fail-closed and `SparkNvrmOccupancy` never exceeds per-SM block, warp, register, or shared-memory ceilings. [proved | spec | code: SparkNvrmOccupancy, SparkModelResidentEndpointValidate]
- **E12.** Release precedes reuse — Sequence slot generations advance strictly (`gen < gen + 1`) before slot reassignment. [proved | spec | code: SparkNvrmOccupancy, SparkModelResidentEndpointValidate]
- **E13.** Monotonic device/weightd pacing lifetime — `SparkWeightdPacerTake` refuses zero-rate serving transfers and advances `next_ns` monotonically across every paced transfer. [proved | spec | code: SparkWeightdPacerInitialize, SparkWeightdPacerTake]
