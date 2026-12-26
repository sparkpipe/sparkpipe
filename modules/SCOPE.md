# Modules Subsystem Operational & Verification Scope (`BH_V_EXT`)

- **In-Scope Modules**: `modules/*_resident_decode_stage/**`, `modules/*_draft_stage/**`, and stage/serving adapter contracts in `include/sparkpipe/spark_model_serving_adapter.h` & `include/sparkpipe/spark_stage_runner_model.h`.
- **Formal & Sanitizer Plane**: Plane-C Lean 4 (`m5u6`) and companion `0`-axiom Rocq 9 (`m5u7`) mechanized proofs + strict C11 `-Werror` ASan/UBSan (`0` jobs on `m5u0..m5u1`, `Fleet 5`, `sparkc0`, `ciscob`, or cold `omen5090`).
