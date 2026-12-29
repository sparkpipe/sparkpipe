# Maintained Technical Documentation

This is the index of the live documentation. Each file is the authority for
one thing. Superseded designs, handoffs and experiment logs are under
[`archive/`](archive/); [`ARCHIVE_INDEX.md`](ARCHIVE_INDEX.md) lists every
archived file with the reason it was archived. Nothing in the archive is
current authority.

## System authorities

- [`../README.md`](../README.md): the system authority, describing the
  system SparkPipe is built to be.
- [`../SPEC.md`](../SPEC.md): the firmware, module library and compiler
  contract.
- [`../sparkpipe_invariants.md`](../sparkpipe_invariants.md): the rules every
  driver must satisfy.
- [`../AGENTS.md`](../AGENTS.md): instructions for agents working in this
  repository.

## Architecture contracts

- [`HARDWARE_TOPOLOGY.md`](HARDWARE_TOPOLOGY.md): sixteen-Spark combined
  fabric and the Mac Studio pool design.
- [`TOPOLOGY_GUIDE.md`](TOPOLOGY_GUIDE.md): placement candidates (TP16,
  PP16, TP4 x PP4 and hybrids) and how to hill-climb them on measured numbers.
- [`MODEL_SUPPORT.md`](MODEL_SUPPORT.md): product model set: checkpoint
  contracts, owner direction, qualification contract.
- [`MODULE_MAP.md`](MODULE_MAP.md): source ownership boundaries.
- [`ENVIRONMENT.md`](ENVIRONMENT.md): every environment variable a process
  reads: the serving path's two-variable handoff, weightd's flag fallbacks,
  tool variables and DEBUG diagnostics.
- [`INFERENCE_OS_DESIGN.md`](INFERENCE_OS_DESIGN.md): device-layer memory
  model for hardware independence.
- [`METAL_BACKEND.md`](METAL_BACKEND.md): kernel launch in the device API,
  the Metal queue and kernel library, the single-device stage runner, the
  precision policy and the single-Studio Qwen3.8-27B gates.
- [`EXPERT_GROUPED_SCHEDULING.md`](EXPERT_GROUPED_SCHEDULING.md):
  expert-grouped continuous batching.

## Implementation contracts

- [`INTERFACE_CONTRACTS.md`](INTERFACE_CONTRACTS.md): caller-visible
  contracts of the shared headers (hidden transport, KV cache, page cache
  and page store, serving adapter, stagepack formats, TP chain ordinals,
  device collective) and of the host RDMA capability set and the batch
  engine failure circuit.
- [`WEIGHTD_DESIGN.md`](WEIGHTD_DESIGN.md): weightd daemon, production
  ownership, lanes, expert residency, client API contracts, daemon
  internals and operator tools. Its
  [Mesh substrate and rendezvous](WEIGHTD_DESIGN.md#mesh-substrate-and-rendezvous)
  section is the TP transport contract.
- [`WEIGHTD_SUPERVISED_STARTUP.md`](WEIGHTD_SUPERVISED_STARTUP.md):
  supervised weightd startup contract.
- [`TP_STREAM_MEMOP_QUALIFICATION.md`](TP_STREAM_MEMOP_QUALIFICATION.md):
  hardware waits, their production status and qualification gaps
  (authoritative for device waits).
- [`EVENT_DRIVEN_PROGRESS.md`](EVENT_DRIVEN_PROGRESS.md): completion events
  and polling in the collective and the API worker.
- [`DRIVER_ACCEPTANCE.md`](DRIVER_ACCEPTANCE.md): driver contract, including
  page and position budgets, the known exception and per-driver gaps.
- [`FAMILY_TEMPLATES.md`](FAMILY_TEMPLATES.md): code shared across forked
  model families, and the rule for sharing it.
- [`KERNEL_PLAYBOOK.md`](KERNEL_PLAYBOOK.md): shared-kernel techniques and
  contract template.
- [`DECODE_REPLAY.md`](DECODE_REPLAY.md): one rank's DeepSeek V4.1 Flash
  decode step on one GPU, for measuring kernel work on it without the fleet.
- [`FUSED_KERNELS.md`](FUSED_KERNELS.md): the fused kernel generator, its
  plans and op catalogue, the bit-exact test it writes, and the fused
  hyper-connection block of the DeepSeek V4.1 Flash decode step.
- [`THE_SKL2_PROGRAMMING_LANGUAGE.md`](THE_SKL2_PROGRAMMING_LANGUAGE.md):
  the `skl2` kernel language manual (`skl2c-1.3`), built-in intrinsics,
  declarative model/primitive manifests, the `skl2/train/` `kLLM 0.1`
  training stack and C11 bridge, and the `kLLM 0.1` -> `1.0` language roadmap.
- [`SKLC_ENCODINGS.md`](SKLC_ENCODINGS.md): `sm_121` (Blackwell) 128-bit SASS
  instruction encodings, CUBIN ELF64 container layout, scheduler timing
  provenance, and `cuobjdump` / `nvdisasm` verification record for
  `skl2/compiler_c/`.
- [`STAGEPACK_NAMING.md`](STAGEPACK_NAMING.md): pack directory and
  runtime-root naming; `tools/stagepack_naming.json` is the machine source.
- [`DATAFILE_NAMING.md`](DATAFILE_NAMING.md): serving recipe datafile and KV
  geometry-hash naming.
- [`DRY_PACKBUILDER_PROPOSAL.md`](DRY_PACKBUILDER_PROPOSAL.md): packer
  consolidation plan.
- [`T1_REFERENCE_COMPARE.md`](T1_REFERENCE_COMPARE.md): T1 reference-decoder
  comparison contract.
- [`VARIANT_GATE.md`](VARIANT_GATE.md): how a precision variant is measured
  against the full-precision lane, what is published and the one thing a
  variant is refused for.
- [`SERVING_FUZZ_COVERAGE.md`](SERVING_FUZZ_COVERAGE.md): serving coverage
  map and runtime contract.
- [`LITELLM_FRONTEND.md`](LITELLM_FRONTEND.md): the LiteLLM door.

## GLM 5.3 Flash

- [`GLM5_NEXT_ROOFLINE.md`](GLM5_NEXT_ROOFLINE.md): GLM 5.3 Flash
  performance, roofline and current measurements.
- [`GLM_PERFORMANCE_GATES.md`](GLM_PERFORMANCE_GATES.md): GLM acceptance
  gates (quality, parity, prefix, throughput receipts).
- [`GLM_LAZY_DRIVER_INTEGRATION.md`](GLM_LAZY_DRIVER_INTEGRATION.md): GLM
  expert residency and lazy loading, including the production pin-all mode.
- [`MIGRATION_GLM5_NEXT_COMMON.md`](MIGRATION_GLM5_NEXT_COMMON.md):
  glm5_next adoption of the common GLM modules.

## Other models

- [`K3_VS_GB10_VLLM.md`](K3_VS_GB10_VLLM.md): K3 against the gb10-vllm
  stack, lever by lever, with SparkPipe's numbers from
  [`PERFORMANCE_STATUS.md`](../PERFORMANCE_STATUS.md).
- [`K3_PREFILL_PLAN.md`](K3_PREFILL_PLAN.md): Kimi K3.1 Pro 1M-token
  prefill: the measured split, the cost model and the levers ranked by
  minutes saved.

## Speculation

- [`SPECULATION_UNIFIED_DESIGN.md`](SPECULATION_UNIFIED_DESIGN.md):
  speculation as built: the batch engine's draft planning, lookup and draft
  model sources, the frame cost model, the draft bridge, control, the
  guarantee and direction.
- [`RTX5090_SPECULATION_NODE.md`](RTX5090_SPECULATION_NODE.md): the hub's
  drafters and draft farm.
- [`TREE_VERIFICATION_DESIGN.md`](TREE_VERIFICATION_DESIGN.md): tree verify
  frames over the production path: node table, slot and position split,
  ancestor attention, path-form `keep_rows`, composition, phases and gates.

## Operations and development

- Site operations are in the private
  [datacenter](https://github.com/sparkpipe/datacenter) repository: the fleet
  release runbook (`operations/FLEET_RELEASE_RUNBOOK.md`, the release and
  operations procedure), incident recovery, new-node bring-up, management
  route failover, the hub host and the fabric (`network/FLEET_FABRIC.md`).
- [`TOOL_REFERENCE.md`](TOOL_REFERENCE.md): purpose, usage and exit codes
  of the standalone pure-C11 and SKL2 tools (hy4 host references and GPU tests,
  mesh registration repros, NVFP4 smokes).
- [`PARALLEL_DRIVER_DEBUG.md`](PARALLEL_DRIVER_DEBUG.md): queue v2 contract
  and PR evidence.
- [`DEVCYCLE.md`](DEVCYCLE.md): queue builds and the shared development
  cycle.
- [`NODE_BASELINE.md`](NODE_BASELINE.md): the OS policy every node runs, why
  each item exists, and the procedure for replacing or adding a node.
- [`HOSTED_DEPENDENCY_AUDIT.md`](HOSTED_DEPENDENCY_AUDIT.md): the release
  gate that fails a hosted release root, node image or running node carrying
  NVIDIA user-space libraries, tools or packages.
- [`HOSTED_NODE_IMAGE.md`](HOSTED_NODE_IMAGE.md): the rented nodes' image,
  its pins, GB10 settings, GPU device nodes and the baseline it carries.
- [`CX7_DMA_INVESTIGATION_2026-10.md`](CX7_DMA_INVESTIGATION_2026-10.md):
  the Lenovo ConnectX-7 completion-timeout and SMMU0 stall investigation
  (dated record: incidents, every crash run, mitigations, implications, open
  experiments).
- [`TP_CUPTI_TRACE.md`](TP_CUPTI_TRACE.md): isolated per-rank CUPTI timing
  trace.
- [`SERVING_RELEASE_RECOVERY_20260924.md`](SERVING_RELEASE_RECOVERY_20260924.md):
  reproducing the `shared-serving-20260922` release (dated record; its
  replay needs an operator maintenance window).

## Changing status

- [`../TECHDEBT.md`](../TECHDEBT.md): unfinished implementation work only.
- [`CODEBASE_AUDIT_2026-11-09.md`](CODEBASE_AUDIT_2026-11-09.md): production
  codebase audit (DRY, footguns, performance architecture), the target
  architecture, the order of work and what has landed.
- [`MEGA_PR_PRODUCT_AUDIT_2026-11-10.md`](MEGA_PR_PRODUCT_AUDIT_2026-11-10.md):
  the mega-PR against the product: what an engineer saves after it, what the
  site promises that is not built, and what to do first.
- [`CODE_AUDIT_2026-11-25.md`](CODE_AUDIT_2026-11-25.md): audit of the code
  merged on 24 and 25 November: what to fix first, kernel exactness, node
  memory, the RDMA send queue, the engine drafter, the site copy and CI.
- [`SKL2_AUDIT_2026-11-29.md`](SKL2_AUDIT_2026-11-29.md): audit of the skl2
  language definition, its compiler and the repository: where the manual and
  the compiler disagree, what it leaves undefined, a scan of the production
  kernels and what verifies them.
- [`PREFILL_ANTICIPATION.md`](PREFILL_ANTICIPATION.md): audit of the context
  packs, the anticipator and the cache controls; where prefill time goes in
  agent sessions; and the proposed design and build order for keeping and
  anticipating exact prefixes.
- [`ROADMAP.md`](ROADMAP.md): the order in which that work closes, with each
  milestone's exit criterion. It now includes M10 (speculation at B1-B64)
  and M11 (drivers in parallel).
- [`../PERFORMANCE_STATUS.md`](../PERFORMANCE_STATUS.md): measurements,
  projections, and target gates only. History:
  [`archive/PERFORMANCE_HISTORY_2026-08.md`](archive/PERFORMANCE_HISTORY_2026-08.md).
- [`RAIS_BENCHMARK.md`](RAIS_BENCHMARK.md): RAIS v1.0 (Roofline-Anchored
  Inference Score) specification, 3-roofline math, 4 pillars / 12 sub-metrics,
  hard binary correctness gates, fleet model weights, and reference CLI tools
  (`tools/rais_score.py`, `tools/rais_bench.py`).
- [`GOALS.md`](GOALS.md): operator directives (topology by measurement, B1
  target, model direction, COMPSEC-17 gate).
- [`HANDOFF_DRIVERS_2026-09-28.md`](HANDOFF_DRIVERS_2026-09-28.md): milestone
  and driver status and open operator questions as of 2026-09-28.

## Evidence and research material

- [`receipts/`](receipts/): JSON receipts cited by the documents above.
- [`research-dspark/DSPARK_VERIFY_LOOP_REPORT.md`](research-dspark/DSPARK_VERIFY_LOOP_REPORT.md):
  notes on the DSpark verify loop. The papers and code it draws on are cited
  by link, for example the DSpark paper (arXiv 2607.05147); copies are not
  kept in the tree.

## History

Earlier versions of this index presented eight archived documents as current
contracts: PAIRED_DUAL_LINK_ALLREDUCE, DSV4_FLASH_TP4_PP4, CODEX_RUNBOOK,
GLM52_B12X_PACK_WORKER_PROTOCOL, GLM52_B12X_RESIDENT_MOE_PACK,
GLM52_SM121_REQUIRED_CUDA_MODULE, K3_PACK_FORMAT_V2 and
K3_WEIGHT_ONLY_MXFP4. They are history; their entries are in
[`ARCHIVE_INDEX.md`](ARCHIVE_INDEX.md).
