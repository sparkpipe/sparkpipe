# Runtime Subsystem Operational & Verification Scope (`BH_V_EXT`)

- **In-Scope Modules**: `runtime/device/nvrm/nvrm_occupancy.c`, `runtime/spark_weightd_pacer.c`, `runtime/model_resident_endpoint.c`, `runtime/model_continuation_lease.c`, `runtime/chat_template.c`, and `runtime/device/**` (excluding third-party NVRM vendor ioctl headers).
- **Formal & Sanitizer Plane**: Plane-C Lean 4 (`m5u2`) and Rocq 9 (`m5u3`) mechanized proofs (`0` axioms) + strict C11 `-Werror` ASan/UBSan (`0` jobs on `m5u0..m5u1`, `Fleet 5`, `sparkc0`, or cold `omen5090`).
