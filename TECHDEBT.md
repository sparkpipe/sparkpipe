# SparkPipe Technical Debt

This file contains only unfinished work against the system described in
[`README.md`](README.md) and the contracts in [`SPEC.md`](SPEC.md) and
[`sparkpipe_invariants.md`](sparkpipe_invariants.md). Completed work is
removed rather than retained as a progress diary.

Required behaviour that is not implemented is recorded here as "Left out on
purpose", with the date, what is missing, its consequence and the fleet proof
that closes it; no other way of not implementing a required feature is
accepted. Line citations in the 2026-10-02 entries refer to `b41ed891f`.

## Separately licensed modules

- The site (security page, section 8) and Customer Agreement clause 7.8
  describe separately licensed modules, listed on the website, that run only
  on our machines and send nothing elsewhere. The chat layer reaches only one,
  memory, through a memory-specific connector
  (`tools/serving/memory_connector.py`,
  [MEMORY_PROTOCOL.md](docs/MEMORY_PROTOCOL.md)). Generalize it into a module
  host: modules declared by kind in the chat layer's config, a hello that
  reports each module's name, version, kind and hooks, each hook routed to the
  module that declared it, a fallback per kind when none is reachable, and a
  log of the module name and version that served each request. Memory becomes
  the first kind.
- Until the hub runs the memory program (rollout approved 2026-11-08, gated on
  9 of 20 tuning questions), production chat memory runs from the release
  before #1886.

## Dual-rail topology contract

- The fleet was two switched rails from 2026-11-06 (CRS804 on port 1,
  `cisco0` on port 0, [FLEET_FABRIC.md](https://github.com/sparkpipe/datacenter/blob/main/network/FLEET_FABRIC.md)); there are no
  direct pair links. A fleet now runs on one switch, with an optional second
  switch on the second port, and weightd's mesh uses whichever ports are active
  ([WEIGHTD_DESIGN.md](docs/WEIGHTD_DESIGN.md), *Ports in use*); the lanes'
  control endpoints and tap streams use the first port alone. Replace the
  legacy ring/single-switch/dual-switch topology modes with one schema for one
  or two all-to-all rails, and generate the four-, eight-, and sixteen-Spark
  profiles and the pinned interface, address and communicator tables from it.
- weightd puts a whole peer on one rail: a link takes the second rail when the
  two ranks' parities differ (`SparkWeightdMeshSecondRailPeers`). At sixteen
  ranks that is eight peers against seven. A group of four has two of a rank's
  three peers on one port, and a pair has its one peer on one port while the
  other port idles. Measured on Sparks 0-3 on 2026-11-13: over a 33,792-token
  prefill a rank sent 24.4 GB on the busier port and 12.2 GB on the other, and
  in `mesh_round_bench` a rank waits 0.54-1.06 ms a round for the two peers on
  the busier port, which runs at 10.2-10.5 GB/s, against 0.10-0.18 ms for the
  third. Split each peer's traffic over both rails: two queue pairs a peer and
  alternate publications, which the half-slot positions and tails already keep
  apart.
- Mesh collectives write to all fifteen peers at once. That fifteen-to-one
  incast holds rail 2 all-to-all at 88 of 98 Gb/s a node and gives small
  messages a 0.65-1.3 ms p99 behind PFC pauses. Permutation-scheduled steps
  (rotation or pairwise halving and doubling) measured 98 Gb/s a node and a
  30 us p99. Schedule bulk collectives as permutations, and send
  latency-critical small messages in the rail 2 fast class (traffic class 202).
  The CRS804 has no second lossless class.
- The released agent (`c87ec35c`) defaults the rail 2 device to `rocep1s0f0`,
  which is now down. The `40-rail2.conf` drop-in sets `roceP2p1s0f0` on every
  node; release main's agent, which has that default, and drop the override.
- The hub drafters take taps over the 10 GbE link to sparkf (`10.10.250.2`),
  forwarded through sparkf, because the first port is the only network every
  fleet has. A fleet with the second switch could stream them to the hub's
  second-port address `10.10.201.250` at 100 Gb/s; the lane records would have
  to choose the endpoint by port state, as weightd's mesh does.
- spark2's rail 2 link does not auto-negotiate with `cisco0` `Eth1/5`; both ends
  run forced 100G with RS-FEC (`DS4_RAIL2_FORCED_LINK_RANKS`). Try the cable in
  another switch port to find out which end is at fault.

## Mesh collectives

- Solar Open 2's TP partials stay FP32 on Metal only (2026-11-06). Its
  geometry sets `kTpPartialsF32`: the Metal Ling stage writes the attention,
  KDA, expert and shared partials in FP32 and sums them with
  `SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_F32`. CUDA's Ling
  stage does not read the switch and the device collective has no FP32 sum,
  so Solar on the fleet still rounds every rank's partial, and every
  tensor-parallel expert's slice, to BF16 before the sum; on Metal FP32
  partials cut Solar's paired excess share from 0.036 to 0.026. Closing it
  needs an FP32 all-reduce in the device collective (twice the bytes per
  sum, plain and pair-first), FP32 output projections, expert and shared
  down projections and an FP32 weighted finalize in `ling_stage.cuh` under
  the switch, and Solar's CUDA gate against its flash-form references.
- Prefill sums go pair-first (2026-11-02, unproven on the fleet). The stage
  runner turns a family's BF16 all-reduce into the pair-first all-reduce
  (`SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_ALL_REDUCE_SUM_BF16`, chosen by
  `StageRunnerSumOperation` in `inference/runner/stage_runner.cu`) when the
  dispatch is a prefill and not a verify, the round is not split into begin
  and finish, and the collective takes the size: an even degree of 4 or more
  with peer routes and rank segments above 524,312 values (1,366 rows or more
  at 6,144 wide and 16 ranks). Both prefill lanes of a wave (#1707) share the
  runner's one collective, and each lane carries its own dispatch's rule.
  Every model on the stage runner gets it, K3's own all-reduce rounds
  included; decode, verify frames, graph-captured steps (16 rows or fewer)
  and smaller waves keep the plain all-reduce bit for bit. Pair sums stay in
  fp32 through the group sum (#1740), so a prefill sum has the plain
  all-reduce's one BF16 rounding but adds pairs first. On one GPU with an
  emulated transport (`tp_mesh_hardware_probe --pair-allreduce`) the result
  equals that pairwise fp32 reference element for element at 4, 8 and 16
  ranks and 2,048 and 4,096 rows of 6,144. On the fleet (2026-11-03), with
  pair sums still rounded to BF16, the teacher-forced score against the
  plain all-reduce moved 0.01-0.10 nats per token (GLM 5.3 Flash and
  DeepSeek V4.1 Flash about 0.10, Solar Open 2 0.05, K-EXAONE 2.0 0.02,
  Qwen 3.8 27B 0.01) against a same-build floor of exactly 0; the fp32
  version is still to be scored, and what remains after it is the order
  question below. Open: fleet timing against the plain
  all-reduce (`mesh_round_bench` operation 7 against 1), and the A/B on
  glm-5.3-flash, glm-5.3, deepseek-v4.1-flash, k-exaone-2.0 and solar-open-2
  (decode EXACT, prefill NLL and top-1 within the same-build noise floor,
  LONG_CHARS 200000 prefill faster, no WD-TRANSFER-STUCK), run with the
  pipelined-boundary fix underneath and rerunning the 2026-11-02 GLM
  long-prompt gate that failed without it.

- Every hardware-wait round still crosses weightd's CPU relay once: the GPU
  publishes its payload and doorbell cell, and weightd's doorbell sweep
  (`SparkWeightdMeshDoorbellSweep`, `node/weightd_mesh.c`) posts the RDMA
  writes through its own mlx5dv send queues. Since `af0cc3f8d` the GPU waits
  on the peer tails itself for direct and RSAG rounds
  (`SparkTpMeshHardwareArrivalKernel`). GPU-initiated RDMA is not pursued
  (owner, 2026-10-15): a GB10 SM cannot ring the CX-7 doorbell, and
  GPU-built work requests with a CPU doorbell measured within about 1 us of
  the relay per round, under 1% of a token. The remaining per-round costs
  are the engine's kernels around the wire (publish, arrival, combine).
  Measured on 16 ranks on 2026-10-08: a 132-element all-gather takes 16.1 us,
  and a 7,168-element all-reduce takes about 38 us direct or 33.1 us as
  reduce-scatter plus all-gather.
- Left out on purpose (2026-10-02): The wait mode picks the algorithm, against
  I36. With the stage config's `device_collective.wait_mode` `hardware`
  (`ring/transport/tp_device_collective.c`) every payload runs chunked
  direct rounds through `SparkTpLaunchMeshHardware`, always called with one
  logical row (`:972-983`), and BF16 sums of at least
  `SPARK_TP_MESH_RSAG_MIN_ELEMENTS_WIDE` (10,240) elements at degree 16 or
  more, or `SPARK_TP_MESH_RSAG_MIN_ELEMENTS` (49,152) at degree 4 to 15, run
  reduce-scatter plus all-gather (`SparkTpDeviceCollectivePhases`,
  `:897-911`). With spin wait the capability read returns 0 (`:882-883`). A
  single-sequence payload that fits one slot then takes the host round
  (`SparkTpDeviceCollectiveHostRound`, `:1036-1040`), and everything else runs
  the tree (`SparkTpLaunchMeshTree`, `:984-993`), so one submission runs a
  different algorithm and phase count in each mode. The fix: select from
  degree, operation, datatype, logical batch and payload in both modes. Prove
  it on the fleet with a collective probe that records the same algorithm and
  phase count for every regime-table case in spin and hardware mode, plus GLM
  Full T1 and B16 in both modes.
- The reduce-scatter crossover is a constant, not a measured profile per
  degree, operation and datatype. Measure it on the mesh, retain the profile
  as a release artifact, and select from it.
- The mesh reads only the backend kind, degree, rank, width, rows, the
  operation timeout, the band, the lane, the wait mode and the combine
  callbacks from `SparkTpDeviceCollectiveConfig`. Several pieces predate the
  mesh: the rest of that struct (hosts, ports, identifiers, credits and
  bindings, rails, algorithm masks and thresholds); the stub calls around it
  (`ApplyTopology` copies the degree and wait mode, `ProbeMemoryMode`,
  `CreditBindingRouteCount`, `DumpOperations`); the `device_collective`
  stage-config members that feed them (`StageServingLoadDeviceCollective`,
  `inference/runner/stage_serving_adapter.c`). Remove them together with a
  fleet stage-config migration; the dead `tp_collective` parser is gone. The collective never reads the relay and TP4 combine
  callback fields, though the stage runner still sets the TP4 one
  (`StageRunnerCombineTp4Bf16`, `inference/runner/stage_runner.cu`).
- Left out on purpose (2026-10-02): the TP all-reduce does not use the
  pairwise links for bandwidth. weightd wires a pair QP to `rank XOR 1` since
  #1404, but the production collective sends every exchange over the one
  switched 100G port, so a large all-reduce (6.3M elements = B1024 or a
  prefill wave, 12 MB) takes about 3 ms, bound by that port, and the pair link
  carries only the partner's 1/15 share. The pair-first hierarchy designed in
  `docs/GLM5_NEXT_ROOFLINE.md` (pair reduce-scatter, 8-group reduce-scatter
  and all-gather, pair all-gather; rank-order fp32 sum, bit-exact) is built on
  the unmerged branch `perf/pair-first-allreduce` with a weightd bulk route:
  on 14 ranks with the pair link on its own PCIe x4 it measured 3030 to 2355
  us at 512 rows (-22%), 750 to 715 us at 128 rows, and was slower (142 to 185
  us) at 16 rows and when the pair link shared the switch NIC's x4. The branch
  is quarantined: spark8's root superblock was overwritten with a page of
  process memory during that branch's two-band test on 2026-10-01 16:01Z
  (cause under investigation), and the second x4 pair address is runtime-only
  (no boot unit). Close it by finding that root cause, then merging the
  pair-first all-reduce for payloads of two or more 1M-element chunks, proven
  by a 16-rank fleet ladder and GLM-5.3 Full T1, accuracy gate, B16, B256+ and
  TTFT A/B against the switch-only collective with root-filesystem checksums
  unchanged on every node.
- Left out on purpose (2026-10-02): decode communication is not overlapped
  with compute. Single-sequence prefill waves of 512 rows or more run as two
  half-wave lanes on their own streams, whose collectives overlap the other
  half's compute: `StageRunnerLanesSplit` (`inference/runner/stage_runner.cu`)
  for GLM Full, GLM Flash, the Qwen 3.8 hybrid and the Ling and Gemma stages
  (Solar Open 2 +12% and K-EXAONE 2.0 +8% short-prompt prefill on the fleet,
  tokens identical), and `K3LaunchSlicePair`
  (`model-families/k3/source/slice.cuh`) for K3. K3 also splits some rounds into
  Begin and Finish. Every other decode step and multi-sequence wave is still
  one serial chain (compute, all-reduce, compute), so every collective wait is
  exposed. At B1 on 2026-10-02 a GLM-5.3 Full token took 36.7 ms. Of that,
  12.8 ms (35%) were peer waits over 236 exchanges (p50 52 us, p99 262 us) and
  25.5 ms were kernels, against a 19.4 ms memory floor. At B16 the waits were
  21% of the step, and at large batch the 3 ms bandwidth-bound all-reduces sit
  on the critical path. Every all-reduce is also a barrier, so one rank's
  hiccup stalls all sixteen. Close it by splitting each decode wave into two
  micro-batches whose chains interleave on separate streams. Prove it with B1,
  B16 and B256 fleet A/B runs that report the peer-wait time on the critical
  path per step, keep tokens identical, and measure the split's extra weight
  reads against the hidden wait.
- Left out on purpose (2026-10-02): the mesh region can attach unregistered
  (`MESH-REGISTER-SKIP`, `MESH-DEVICE-ALIAS-IDENTITY`). Both paths now require
  the device to report coherent pageable access through host page tables, and
  fail attach otherwise (lane `mesh/contracts`). Still open: why CUDA refuses
  to host-register a shared weightd's RDMA-registered pages, and a Spark
  measurement of the unregistered path against a registered one
  ([`docs/TP_STREAM_MEMOP_QUALIFICATION.md`](docs/TP_STREAM_MEMOP_QUALIFICATION.md)).
- Hardware waits were deployed fleet-wide without distributed fault
  qualification. The real daemon/NIC path has no receipt for rank skew, a
  missing peer, timeout, cancellation, a failed Begin/End or source-slot
  reuse. The `MESH-REGISTER-SKIP` and `MESH-DEVICE-ALIAS-IDENTITY` paths were
  never exercised on a daemon-owned region, and the production link
  `rocep1s0f1` was not covered by the two-host check
  ([`docs/TP_STREAM_MEMOP_QUALIFICATION.md`](docs/TP_STREAM_MEMOP_QUALIFICATION.md),
  Production status). Qualify GPU cancellation, drain and event-driven mesh
  activity on that path too, so that rearming a wait cannot cancel unrelated
  work on the rank.
- NCCL leftovers after `b31761e`, which deleted the NCCL backend: `tools/qwen38_tp4_nccl_bench.c`,
  and the `nccl` configs in `tests/test_tp_allreduce_fuzz.c`. The enum value
  and the stage-config parser branch are gone.
- Awaiting fleet proof (lane `mesh/contracts`): attach now fails with
  `MESH-CAPABILITY-MISSING` when the local weightd lacks a route the regimes
  use, and the routes are fixed at attach, so no later read of the wait cell
  can change the algorithm. Proof: with one rank on a weightd without the
  bits, attach fails on every rank; the matched fleet passes the hardware
  collective probe and GLM Full T1.
- weightd refuses a `MESH_WRITE` or `MESH_BROADCAST` whose source, destination
  or sequence word lies outside the registered mesh region, with a named log
  line (`SparkWeightdMeshRangeAllowed`, `runtime/spark_weightd.c`). For a
  connection that declared its lane (mesh activity or a lane acquisition), it
  also refuses ranges outside that lane's two bands; a connection that has
  declared no lane gets only the region check. Not yet fleet-proven: a weightd
  fault-injection run on two Sparks whose out-of-range requests are refused
  while in-range rounds stay bit-exact.
- weightd's QP repair resynchronizes PSNs with the peer: a repaired queue pair
  bumps the node's `wire_generation` in its mesh record, the peer re-transitions
  its own queue pairs to PSN 0 and echoes the generation, and the mesh stays
  unready until the echo arrives (`WD-QP-REPAIR`, `WD-QP-RESYNC`,
  `WD-QP-RESYNC-DONE`; record magic MESH0007). Outstanding transfers to the
  peer are failed with `PEER_RESET` before the rewire, and a lane reset clears
  them. Not yet fleet-proven: kill one rank's weightd mid-collective and see
  every peer complete or fail its rounds and rewire without a restart.
- Recorded incident (2026-10-01 and 2026-10-02): on spark8, a PCIe completion
  timeout on a CX-7 function was followed by a stalled SMMU0 command queue
  (`CMD_SYNC timeout`). The NVMe then wrote other processes' pages over the
  root superblock and group descriptors on 10-01, and over four
  group-descriptor blocks on 10-02. Both incidents happened during
  two-collective (two-band) tests, and each was recovered via PXE rescue and
  e2fsck from the backup superblock. Mitigations in force: the DMA guard
  resets a node on the first event on all 16 nodes
  (`tools/devcycle/spark_dma_guard.py`, hub listener
  `spark-dma-guard-listen.service`), each engine runs one collective in
  flight, and the Lenovo nodes run IOMMU identity mode. The owner rejected
  `iommu.strict` (2026-10-02). Still open: the root cause, a report to NVIDIA
  and Canonical, and the untested case of several fast engines prefilling on
  one Lenovo node
  ([`docs/CX7_DMA_INVESTIGATION_2026-10.md`](docs/CX7_DMA_INVESTIGATION_2026-10.md)).
- Awaiting fleet proof (lane `mesh/contracts`): every collective logs
  `MESH-PATH` (operation, path, phases, elements, rows, capture) on each
  regime change and again for each capture (`SparkTpDeviceCollectiveLogPath`,
  `ring/transport/tp_device_collective.c`). `tools/k3_lane.sh`,
  `stage_lane.sh` and `fleet_serve.sh` keep one rank log per run
  through `tools/lane_run_log.sh`. Each run writes `logs/residentd-<run
  id>.log` and refuses to overwrite it; the helper moves an older launcher's
  `residentd.log` aside (or removes the link an older version made), `status`
  reads the newest run log, and `archive` collects and removes the logs.
  `fleet_node_agent.sh` moves a non-empty `residentd.log` aside with a
  timestamp before each start. Proof: a fleet run whose rank logs name the
  path of every chain and survive a second run on the same lane.

## Steady-state decode hot path

- The attention kernels keep the stack frames recorded in `PENDING`
  (`skl2/tools/kernel_spill_audit.py`, 27 instantiations under CUDA 13.0).
  `D41AttendKernel` at two query tiles (DSV4.1's row-parallel attention)
  keeps its 168-byte spill on purpose. Its ten warps (eight consumers, a
  planner and an issuer) cap ptxas at 168 registers, against the 242 it
  needs. Measured cold on one GB10 (CUDA 13.0, 2026-11-23, bytes identical):
  - reloading the query fragments every tile removes the spill, but runs at
    0.72-0.93x at 1-16 rows a rank (decode) and about even at 32-256 rows;
  - keeping half the fragments in registers still needs about 210 registers;
  - two one-tile launches run at 0.65-0.87x on the compressed layers (38 of
    40), though 1.1-1.25x faster on the two window-only layers.

  So the spill is the cheapest measured option at decode while the block
  keeps its 53,760 registers and leaves room for the collectives beside it.
  At one query tile the kernel stages the query in shared memory once a row
  and reads it with ldmatrix, which has room only there (16 KB); its frame
  is the 40-byte table of the precise sine and cosine slow path that the
  RoPE epilogue calls, which runs only for huge angles.
  `LmLatentShardPrefillKernel` (14 entries, six families) runs the same ten
  warps and keeps its query fragments in registers for the whole row (72
  registers at 576 dimensions). Its 32 queries (about 37 KB) do not fit in
  the roughly 15 KB of shared memory left beside its double-buffered key
  rows. Reloading the fragments every step only shrinks its frames (ptxas,
  DSV4.1, CUDA 13.0: 40 to 24 bytes, still spilling, and 32 to 8 bytes) at
  the same 168 registers. A cold timing of the latent prefill across the
  six families comes before any change. The other entries wait for their
  own measurement.
- Accept each hot-path change independently: exact token parity first, then
  at least three unprofiled end-to-end cached-prefill B1 runs. Do not stack
  candidates until the preceding candidate beats the current GLM 5.3 Flash
  TP16 B1 receipt in [`PERFORMANCE_STATUS.md`](PERFORMANCE_STATUS.md)
  (36 tok/s on 2026-09-28).
- The stage runner waits for each wave on residentd's thread.
  `StageRunnerGraphLaunch` synchronizes the stream after every graph replay
  (`SparkTpDeviceCollectiveGraphSettle`,
  `ring/transport/tp_device_collective.c`). `SparkStageRunnerSubmit`
  (`inference/runner/stage_runner.cu`) then synchronizes again to verify the
  deferred rounds and copy the step's tokens before it returns to residentd's
  progress loop (`SparkModelResidentdSubmitAdapter`,
  `node/model_residentd.c`). Move the round checks and token copies into a
  completion path so residentd keeps serving its socket during the replay.
- Prefill waves never run as a graph: the stage runner captures only waves
  with one row per sequence and at most 16 rows (`StageRunnerGraphEligible`,
  `inference/runner/stage_runner.cu`). A decode wave queued behind a prefill
  wave waits for that wave's whole GPU time, because residentd submits one
  wave at a time and the runner returns only when the wave has finished.
  Capture prefill graphs per wave shape, or order decode waves ahead of queued
  prefill waves.
- When the routed experts are not all resident in one fixed pool, the stage
  runner synchronizes the stream on every routed layer to copy the routed
  group offsets to the host before it leases that layer's experts
  (`StageRunnerExpertWeightsService`, `inference/runner/stage_runner.cu`).
  Such a step runs neither as a graph nor as two prefill lanes. In spin wait
  mode every collective round also synchronizes the stream
  (`SparkTpDeviceCollectiveReadControl`,
  `ring/transport/tp_device_collective.c`). Working-set graphs (Model
  residency and storage) remove the unpinned case without pinning every
  expert.
- A resident decode chain feeds each step's tokens to the next step on the
  device (`StageRunnerChainAdvanceKernel`,
  `inference/runner/stage_runner.cu`). But after every step the runner still
  synchronizes the stream to verify the deferred collective rounds and to copy
  that step's tokens and scores to the host (`StageRunnerStepOutputs`), and
  each step is a separate graph launch. Move those checks and copies to the
  end of the chain so K steps are one enqueue or one graph.
- A decode chain runs all of its steps after a lane samples a stop token; the
  engine only bounds a chain to one second of measured steps
  (`SPARK_MODEL_BATCH_CHAIN_BUDGET_NS`, `runtime/model_batch_engine.c`). The
  runner already copies each step's tokens to the host, so it could end the
  chain at a stop token and remove the waste.
- The batch engine ends a decode chain at the nearest block end of any lane in
  the batch (`SparkModelBatchBuildDecodeRows`,
  `runtime/model_batch_engine.c`), so chains shorten as the batch grows. A
  chain never carries a publish or prefix lane (`StageServingChainSteps`,
  `inference/runner/stage_serving_adapter.c`), so each lane's block end is a
  separate publish frame. Publishing block checkpoints from inside a chain
  would keep chains at full length and remove those frames.
- Validation and admission fanout run on the per-frame path (perf-program
  rock R5, from the archived `PERF_PROGRAM2.md`): 12 + 9 `Validate` call
  sites remain on the client paths, and the engine SHA-probes inside
  `Progress`. Move them off the per-frame path.
- A prepare waiting on its snapshot restore answers `PENDING` and the engine
  polls it every 2 ms within the in-flight budget, but there is still no
  completion signal, and a prepare that waits on a park or a full slot table
  answers `BUSY` with the 10 to 200 ms backoff. Close it with a
  restore-complete and park-complete notification from residentd to the
  engine, so a lane is dispatched as soon as its pages are in place.
- The shared runner splits a single-sequence prefill wave into two lanes whose
  collectives overlap the other lane's compute (`StageRunnerLanesStep`,
  `inference/runner/stage_runner.cu`), and K3 pairs its half-waves
  (`K3LaunchSlicePair`, `model-families/k3/source/slice.cuh`). The
  mixture-of-experts families refuse a lane below 1,024 rows (`GLM_LANE_ROWS`,
  `G5N_LANE_ROWS`, `QH_MOE_LANE_ROWS`) because each lane reads every expert
  weight again, which cancelled the overlap on GLM Full (8K prompt: 9,140 ms
  whole, 9,088 ms in two 512-row lanes). GLM 5.3 Flash's 4,096-row waves split
  into two 2,048-row lanes. With two 1,024-row lanes, in a 108,324-token
  prefill (2026-11-01, CUPTI on all 16 ranks), the GPU was busy 97% of the
  time, compute kernels 66% and
  collective kernels 60%, overlapping only 29%: the second lane waited for the
  first lane's whole DSA attention before it started its own. Releasing it
  after the first lane's cache writes, with the first lane at a higher stream
  priority, cut that prefill from 93.0 s to 82.7 s with the same tokens and
  logprobs. Still serial: the lanes take collective turns strictly in
  alternation, so a lane with two rounds ready waits for the other lane's
  turn, and each DSA layer exchanges fp32 attention records (126 KB a row)
  and gathers the queries (63 KB a row) on top of the index scores, which grow
  with the context.

## Prefill

- Prefill reaches at most 5% of the fleet's compute: Kimi K3 prefills an 8K
  prompt at 590 tok/s and a 137,700-token prompt in 299 s
  ([`PERFORMANCE_STATUS.md`](PERFORMANCE_STATUS.md#prefill)). The target is
  80% of the first resource to saturate. The overlap of prefill-wave
  collectives under Mesh collectives is part of it; the prefill accelerators
  under Fleet-hours take the long prompts.
- Routed expert down projections on the grouped skinny path run 1.2 to 2.0
  times slower than the tensor-core GEMM between 128 and 512 rows a wave
  (one GB10, `build/expert_gemm_bench`: K-EXAONE's shape at 512 rows takes
  3.8 ms against 1.9 ms, Solar Open 2's 2.0 ms against 1.2 ms).
  `LmSkinnyGroupedExperts` takes waves of up to 16 rows per expert, and its
  per-lane dot products are slow at the short input of a down projection
  (80 to 128). Moving the crossover changes those waves' rounding; a
  short-input skinny that matches the GEMM keeps it.
- The context-split GQA attention runs tiled on tensor cores for key heads
  up to 256 wide (Solar Open 2, K-EXAONE 2.0, Laguna, Muse Glimmer, MiMo,
  Qwen 3.8 and Gemma 4's sliding layers). Gemma 4's global layers (512-wide
  keys) still take the scalar kernel, which re-reads every key for every row
  and reaches 1 to 2 TFLOP/s per node; a long Gemma 4 prompt is bound by it.
- GLM 5.3 Full prefills a 774,432-token prompt in 2,878 s (BF16, 2026-11-04):
  its 4,096-row waves take 17 to 31 s at 670K to 750K context (130 to 250
  tok/s) against 1,289 tok/s at 7.4K. Waves over 256 rows take the gather
  path, whose attention cost grows with the context; trace one deep wave.
- Hy4 prefills at 123 tok/s (7.4K tokens, 2026-11-04): a 256-row wave takes
  about 2 s on the GPU against 70 ms for a one-row step, so a wave costs 29
  rows' worth where the other models cost about one. A per-row cost
  dominates; profile one wave to find it.
- Only Kimi K3 runs on the shared pass engine (`inference/runner/pass_prefill.cuh`).
  - GLM 5.3 Full, GLM 5.3 Flash and DSV4.1 still prefill in TP16 waves, which
    move every row's hidden state through the GPU mesh collectives at about
    5 GB/s a node (pfbench, 2,048 x 6,144 reduce-scatter in 5.1 ms) and
    re-gather the whole context's latent keys every wave. The weight stream
    all-gathers at 24.8 GB/s a node with the pair link (wsbench, 650 MiB a
    node).
  - Carrying the waves' large collectives on the weight stream would help
    every TP16 model without model code.
  - Moving each model's attention onto the pass engine (rows stay on their
    node, attention weights are streamed, MoE rows go to the resident expert
    slices) would remove the attention collectives and the per-wave re-gather.
  - GLM's TP16 slices are uneven (`kv_a`'s 576 columns are 72 granules, 5 or 4
    a rank), so rank packs differ in layout. Streaming GLM's dense weights
    needs every rank's entry table and broadcasts padded to the largest rank.
- Kimi K3's streamed prefill (lanes whose stage config names
  `streamed_prefill` and whose deployment names
  `streamed_prefill_min_tokens`) takes every prompt token but the last; the
  last runs as a one-row wave that samples. It has three gaps. The deferred span's
  cache blocks are not published, so a later request does not reuse that
  part of the prompt and no mid-prompt checkpoint is kept; publishing them
  needs a sealed-page publish after the streamed prefill writes the pages.
  Other requests on the lane wait while one prompt defers and streams. Beside
  the full resident pack a node has about 11 GB free and runs 2,048 to 4,096
  rows a pass; 16,384 to 32,768 rows a pass (two passes for 1M tokens) need a
  prefill-only lane whose weightd leases experts from a bounded pool, so a
  1M prompt on one 16-node fleet cannot share it with decode. The drafter tap
  stream gets no hidden states for the deferred span, only for the waves
  after it, so a drafter that builds its context from taps drafts without
  the span. The waves after the span (up to 2,048 tokens) took about 36 s a
  wave at 1M context while every routed layer synchronized the stream, read
  the router back and only then leased its experts. They now lease each
  layer's experts ahead of the router, two layers deep, whenever two layers
  fit the pool (`STAGE-LEASE-AHEAD`, docs/WEIGHTD_DESIGN.md), and a resident
  K3 (every group present in a whole-arena pool, as #1725 makes it) takes no
  lease and no per-layer synchronization. Neither has a fleet measurement
  yet: compare the tail-wave time and the K3 1M answer time with main.
- Kimi K3's prefill attention expands the values but keeps the keys latent
  (576 wide), so each head and key pair costs 1,408 FLOPs where expanded
  keys (192 wide) would cost 640. At 250K positions MLA attention is about
  2.0 s of a 3.6 s wave.
- DSV4.1's landing path attends 4 heads per block on tensor cores, padded to
  32 query slots, so 7 of every 8 slots repeat work: 1.5x the scalar kernel
  where 64 heads get 8-11x (docs/KERNEL_PLAYBOOK.md, Latent shard
  attention). A kernel that unions a block's rows' selected keys, the way GLM
  5.3 Full's gathered sparse prefill does, would fill the slots; both DSV4.1
  paths must move together because they agree bit for bit.

## Group sizes and placement by usage

Decided on 2026-11-12. Every CUDA lane runs at TP16 on all sixteen Sparks,
also for models that fit on four, two or one. That costs a single request
nothing it could not have, and it costs the fleet most of its throughput:
one TP16 engine serves where four, eight or sixteen smaller ones could.

The measure is a public four-Spark TP4 release of the same model (its
reference build of 2026-11-07, its page read on 2026-11-12), against DeepSeek
V4.1 Flash on our sixteen:

| | Reference, 4 Sparks | SparkPipe, 4 Sparks | SparkPipe, 16 Sparks |
| --- | ---: | ---: | ---: |
| One stream, no drafts, a token | 31.79 ms prose, 34.75 ms code | 32.2-34.4 ms | 21.5-21.8 ms |
| One stream with drafts | 82.6 tok/s | 71 tok/s over eight prompts (45 to 114) | 62-64 tok/s |
| Eight streams | 207.4 tok/s with drafts | 94 tok/s without, 91 with (seven streams) | 151-153 tok/s with |
| Prefill, 32K prompt | 8,508 tok/s; 8,467 on our nodes 0-3 | 4,511 tok/s | 2,373 tok/s |
| Prefill, 131K prompt | 8,657 tok/s; 8,407 on our nodes 0-3 | 4,224 tok/s | 2,337 tok/s |
| Prefill, 1M prompt | 6,012 tok/s | not run | 1,287 tok/s (814 s) |

The four-Spark column is the lane of 2026-11-12 after its seventh pass
(2026-11-14), with 16,384-row waves, 1 MiB mesh slots, the row-wise work
done once per row, native MXFP8 projections and the shared expert sent as a
route; the README there sets one traced step against the reference's, stage
by stage, on the same four Sparks
(`qualification/dsv41_flash/group4-20261112/`; the first pass prefilled at
1,897 and 1,888 tok/s and its eight streams are the figure shown), the
sixteen-Spark column
that day's production lane, its eight streams the 2026-10-24 sweep and its
1M prompt the 2026-11-01 run. The reference's 21.05 ms, which an earlier
version of this table set against our single stream, is its mean step over
twenty batch shapes. The first goal is to match the reference head to head
on one group of four Sparks; four such groups then give four times its
throughput on one fleet.

### The plan

- **Aligned groups.** A model runs on a group of 16, 8, 4, 2 or 1 nodes:
  0-f; 0-7 or 8-f; 0-3, 4-7, 8-b or c-f; a pair; one node. The pairs are
  the nodes joined by a direct link, where there is one.
- **Weights are sixteenths.** Every pack is cut by consecutive rows, heads
  and vocabulary, so a rank of a group of G nodes holds 16/G consecutive
  sixteenths and every tensor of a wider rank is a concatenation of the
  16-rank slices (a fused tensor, segment by segment; checked on a node for
  Qwen 3.8 27B's 4-rank pack). A node stores only the sixteenths of the
  smallest group it serves. weightd lays each tensor's slices out in rank
  order, so the wider groups a node also serves read the same memory.
- **The KV cache is sixteen position shards.** Rank r of 16 holds the
  positions with position mod 16 = r (`include/sparkpipe/spark_kv_shard.h`),
  which fixes the position's shard for 8, 4 and 2 as well. A cached context
  is stored once on NVMe as those shards, wherever it was last used; the
  hub's prefix index records which nodes hold which shards; a group that
  needs a context it does not hold has it moved, not recomputed (DeepSeek
  V4.1 Flash, 1M tokens: about 3 GB against 814 s of prefill; Qwen 3.8 27B,
  256K tokens: about 17 GB against about 140 s). A context is replicated
  only in GPU memory, and only while several groups use it at once.
- **The same bits at one group size, not across sizes.** The owner dropped
  the goal of the same bits at every group size on 2026-11-14. A group size
  gives the same bits on every run and for every batch, and a round adds the
  ranks' partials in rank order; a group of another size may differ. So a
  model may sum partial results across ranks, as the four-Spark DeepSeek V4.1
  Flash MoE does with one reduce-scatter of partials instead of sending the
  activations so that one rank computes each output whole (about 250 ms of a
  16,384-row wave). A cached context is exactly reusable only at the group
  size that made it, and the KV identity digest keeps naming the shard degree
  (`runtime/stage_kv_binding.c`).
- **Placement follows usage.** How many groups hold a model, and of what
  size, follows demand: a model used now and then sits on one group, a
  model many agents saturate spreads until spreading stops paying. Idle
  nodes are free, so an operation takes every idle node that speeds it up
  at all; nodes two things want go to the one that gains more per GB and
  node-second; a load must be expected to pay for itself before it starts,
  and an eviction waits for demand to stay low. Admission works from a
  ledger of free memory per node, picks the aligned group whose tightest
  node has the most room and keeps large holes for large models.
- **One request, two group sizes.** One stream decodes faster on more
  nodes, because each node reads fewer weight bytes a token (Qwen 3.8 27B
  FP8: 60.1 tok/s on sixteen nodes, 43.7 on eight, 25.7 on four, 14.3 on
  two, 7.9 on one). Many prompts or streams at once go faster on small
  groups: a group of two or more pays the same wire time a wave whatever
  its size, and a single node pays none. The scheduler picks per phase: prefill on small groups in parallel,
  decode on the group size that gives the speed asked for, the KV move in
  between.
- **One prompt across groups.** Tensor parallelism cannot make one prompt's
  prefill much faster at any group size: every round moves about twice the
  hidden payload per rank. Groups that each hold the whole model can take
  consecutive row chunks of the same prompt, each chunk one layer behind the
  one before it, and pass on only that layer's K/V and the recurrent state
  at the chunk boundary, a few MB a chunk a layer. One prompt's prefill then
  grows with the number of groups. Not built and not measured.
- **API.** Placement is managed inside. A request may say what it wants
  (interactive or batch); the holder of a fleet may declare a plan (models
  to keep warm, pins, priorities) and read what is loaded where. No request
  names nodes.

### What exists (branch `topology/group-sizes`)

- Qwen 3.8 27B's module takes its rank count, weight codec, adapter id and KV
  label from the build. The 8-rank, 4-rank and 1-rank adapters compile with
  no stage change; on two ranks a rank's attention rows are wider than a
  collective row, so the gather splits them (`kGatherParts`). The 16-rank
  adapters keep the gated builds' GPU code and read-only data; their host
  code differs only in the line numbers its failure sites record.
- `tools/qwen38_27b_tp16_pack.py --tp-degree 2|4|8` writes group packs whose
  FFN share is the union of consecutive sixteenths.
- `tools/stage_lane.py` and `tools/stage_lane.sh` place a lane of an entry's
  `ranks` on the group that starts at `first_node`; a one-rank lane has no
  collective. Every 16-rank record renders the bytes it rendered before.
- Four four-rank lanes of Qwen 3.8 27B FP8 served at once on the sixteen
  Sparks on 2026-11-12, two two-rank lanes at once, an eight-rank lane and
  a one-rank lane (`qualification/group-sizes-20261112/README.md`). The
  common runner gives a one-rank lane's rounds as local copies.

### Still to build, in order

1. Qwen 3.8 27B FP8 has run at 16, 8, 4, 2 and 1 by one method
   (`qualification/group-sizes-20261112/README.md`): one stream 60.1, 43.7,
   25.7, 14.3 and 7.9 tok/s, the weight read being 48%, 70%, 83%, 92% and
   98% of the token; one prompt's prefill 2,612, 2,532, 1,649, 1,061 and
   785 tok/s. Each doubling up to eight nodes makes a stream 1.7 to 1.8
   times faster and a prompt's prefill 1.35 to 1.55 times faster; sixteen
   adds 1.37 and 1.03. The fleet does most as sixteen one-rank lanes (about
   126 tok/s over sixteen streams, 12.6K tok/s of prefill; a product, not a
   run). Two things hold prefill down. Every group of two to sixteen pays
   0.24 to 0.31 s a 1,024-row wave beyond its share of the compute: the
   rounds move the same rows whatever the number of ranks. And the whole
   model's wave takes 1.2 to 1.3 s on one node, 42 to 46 TFLOPS, a fifth
   of the node's FP8 peak: the FP8 prefill kernels. Do the same for the
   other models that fit a small group. The sizes are options a user picks
   from by these figures, like precisions; none is the one right size.
2. DeepSeek V4.1 Flash on one group of four, against the table above. The
   first lane runs (`dsv41_flash_tp4`, nodes 0-3; the receipt above). The
   module takes its rank count from the build (16, 8 or 4). Under sixteen a
   rank keeps the whole context and attends with its own heads, so the
   query all-gather, the record exchange and the pair gather are gone: a
   layer has the attention all-reduce and the two MoE rounds, the eight
   index layers one more. The model with its 203 GB of engram tables is
   larger than four Sparks' memory, so the group reads engram rows from
   disk (`runtime/row_file.c`), as the reference does; a rank holds a
   76 GB pack and about 83 GiB in all. What is open, in the order the
   traces give:
   - prefill is at 31% to 37% of the reference (22% in the first pass).
     The second pass folds a wave's window as matrix products, sends the
     MoE activations as FP8 codes and reads a wave's engram rows ahead; the
     third reads them with 64 readers in batches, which ended the 44 ms a
     table layer that ranks waited for each other's disks; the fourth lets
     a wave hold 16,384 rows, where the framework stopped at 4,096. Only
     the lower 20 layers run on every row of a wave; the upper 20 run on
     the last rows every 16,384 tokens, where the recurrent state is
     checkpointed: 490 ms each, 9% of the time, and a longer stride is an
     option that makes a shared prefix resume further back. A wave of
     16,384 rows takes about 5.4 s with that tail: 1.6 s in rounds (38
     microseconds a piece of 131 KB a peer), 0.8 s in dense linears, 0.7 s
     in the routed experts (a call reads every expert once, so the larger
     wave pays that a quarter as often a row), 0.5 s in hyper-connection
     mixing. A larger wave costs memory (8.5 GiB a node at 16,384 rows)
     and makes a stream that decodes beside a prefill wait for the whole
     wave, 6.3 s against 2.5 s; the receipt has 4,096, 8,192 and 16,384
     rows side by side. The round pieces are the mesh's, and every model's
     wave pays them: the 0.3 s a wave of step 1. A piece is half a mesh
     slot. Slots of 1 MiB are their own change (weightd IPC ABI 15): on two
     machines outside the fleet a 100G port goes from 8.4-8.7 to 11.2-11.8
     GB/s with them; a lane cannot try them, because the layout belongs to
     the node's released weightd. In a group of four two of a rank's three
     peers share one port, which already runs at 10.2-10.5 GB/s, so there
     the larger slot is bound by that port until weightd splits each peer
     over both rails. Replaying a round as a captured graph and chaining
     its kernels as dependent launches gave 3% each and are not in the
     code;
   - the wave's linears and routed experts multiply in BF16: the stream
     GEMM and the expert cell kernel turn the FP8 and MXFP4 weights into
     BF16 pairs for `LmMmaBf16`, at 40 to 54 TFLOPS. A node's measured
     peaks are 90 TFLOPS in BF16 and 210 in FP8
     ([`PERFORMANCE_STATUS.md`](PERFORMANCE_STATUS.md)), the linears'
     weights are FP8 and their inputs block-scaled FP8, and
     `inference/kernels/mma.cuh` has the block-scaled forms
     (`LmMmaMxf8Mxf8`, `LmMmaMxf8Mxf4`), which no wave kernel uses. Dense
     linears and experts are 1.5 s of a 16,384-row wave's 5.4 s. How the
     reference spends its 1.9 s has not been measured;
   - drafts run on the group lane by configuration (a lane record with
     taps and a draft server, the sixteen-rank lane's drafter): one stream
     decodes at 71 tok/s over eight prompts against 30 without, the same
     text. A verify row costs 5.5 ms, because every rank reads its slice
     of six more experts for it, so a drafted step takes 50 to 80 ms where
     a plain one takes 32, and drafts stop paying by three streams (seven
     streams: 94 tok/s without, 91 with). The lane has no record in
     `deployment/lanes.json` yet;
   - a step of eight streams reads up to eight times a stream's expert
     bytes: 72 to 83 ms;
   - a captured decode step scores the whole window's stride on every
     rank (3 ms a step at 262,144 tokens); the scoring can be split by
     position again while the KV stays whole;
   - with the wave fold four ranks give the corpus token 0.84% less NLL
     than sixteen [-1.56, -0.11] and 1.88% less than the first pass
     [-2.70, -1.07], whose sequential fold gave 1.17% more than sixteen.
     The wave fold rounds each window weight against the window's
     maximum, the sequential fold against a running maximum; why the
     model does better with the first is not established, and the
     sixteen-rank lane still folds sequentially. Which is nearer the
     publisher's code is not measured; the stored reference tokens and T1
     fixtures are of an earlier checkpoint.
3. Rank count as data for every family: the stages that refuse a degree
   other than 16, the packers, the release kit, and a record field for a
   lane's group. weightd keeps the topology a mesh lane was first given
   until it restarts (`SparkWeightdMeshLaneConfigure` in
   `node/weightd_mesh.c` answers another with `SPARK_STATUS_UNSUPPORTED`); a
   free lane has to take a new one.
4. Decide what a group size is numerically, then build it. Today the group
   size changes the result about half as much as FP8 against BF16 does: on
   the 12,800 corpus positions the four-rank and sixteen-rank lanes of the
   same FP8 weights agree on the best token at 99.37%, with a KL lower
   bound of 0.0012 and no position bit-identical, and the four-rank NLL is
   0.08% lower. Either the rounds carry one partial per sixteenth, which
   gives the sixteen-rank bits at every size and keeps its sixteen
   roundings, or each group size is a variant measured on its own
   (`docs/VARIANT_GATE.md`) and a cache moved between sizes mixes two
   approximations that close. The measurements favour the second.
5. weightd: one arena per model built from sixteenth files, shared by every
   group size a node serves; no second copy on NVMe or in memory.
6. The KV index on the hub and the mover between nodes; the KV identity
   without the shard degree.
7. Several engines of one model behind one API name: a router that sends a
   conversation to the group holding its cache.
8. The placement controller: the per-node memory ledger, load and evict by
   demand with hysteresis, the fleet plan and the status view. It replaces
   the swap controller's one-model, one-number admission. Until it exists, a
   start a node cannot hold fails at its first large weight allocation
   (`SparkWeightdNodeMemoryAdmit`,
   [WEIGHTD_DESIGN.md](docs/WEIGHTD_DESIGN.md)) instead of driving the node
   out of memory, as five Sparks did on 2026-11-14. Nothing yet picks a
   group with room, or makes room.
9. The scheduler choosing a group per phase.

Two engines active on one GPU stall each other unless they share a process
or an MPS daemon (Multi-model serving, below); groups of different models
on the same node need that fixed or must not be active at once.

## Placement beyond TP16

The next placement work is the section above. The pipeline items below stay
as recorded debt for models too large for a group.

- GLM 5.3 Flash serves only at TP16. Measure B1 latency and aggregate
  throughput from B8 to B1024 for TP16, TP4 x PP4 and PP16 once each runs,
  and choose placement from those numbers (README, Placement). The items
  below are the TP4 x PP4 work; PP16 needs the same stage-local layer spans
  and boundary forwarding.
- GLM 5.3 Flash runs only as one TP16 stage on the common runner.
  `Glm5NextStage::Open`
  (`model-families/glm5_next/source/glm5_next_stage_model.cuh`) refuses a
  stage count other than one or a TP degree other than 16, and its `Sideband`
  refuses a pipeline boundary. The common adapter refuses a `tp_degree` other
  than the model's (`inference/runner/stage_serving_adapter.c`). The GLM Flash
  adapter
  (`modules/glm53_flash_tp16_resident_decode_stage/source/spark_glm53_flash_tp16_stage_serving.c`)
  declares parallel fanout without
  `SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP`.
  The runner already gives the embedding
  to the first stage and the head to the last (`owns_embedding`,
  `owns_final_head` in `inference/runner/stage_runner.cu`). Complete
  stage-local layer spans and ownership, boundary forwarding and grouped
  collectives in the runner before calling a TP4xPP4 deployment runnable;
  changing the collective degree alone is insufficient. Prove token parity
  through all four pipeline stages.
- Generate the sixteen-rank TP4 x PP4 deployment directly from the final
  hardware and model contracts.
- Keep stage-local weights, KV, communicators, graphs, and workspaces stable
  while switching B1-B1024 execution widths and speculation policy.
- Complete shared-prefix B8 scheduling with asynchronous DSpark proposal work
  and starvation bounds.
- Complete throughput scheduling that forms dense stage-local microbatches from
  a larger dynamic agent population without request-wide lockstep.

## Model residency and storage

- Expert pools were hand-set per lane record until #1725, and the Kimi K3
  value was wrong in the costly direction. Measured 2026-11-02: every K3 rank
  pack is 100,255,758,720 bytes, above the record's 99,568,941,440-byte pool,
  so weightd built a 47,478-slot pool (99.57 GB) and every engine loaded its
  own 9.85 GB spine beside it (`WD-SPINE-PRIVATE`): 109.4 GB per node, about
  9.16 GB more than the whole arena (47,806 chunks, 100.26 GB) that holds
  every expert chunk with the spine shared. That is where K3's cold start
  ended with 1.3-1.8 GB available on four nodes and earlyoom killed weightd
  or the engine. The GLM 5.3 (52 GiB), GLM 5.3 Flash (32 GiB) and A.X K2
  (52 GiB) pools sat above their packs, so weightd already mapped those
  whole arenas and wasted nothing; the 256 MB pools of spine-only models held
  128 slots they never used. Pools are now planned from each pack's
  `PACK.experts` ([WEIGHTD_DESIGN.md](docs/WEIGHTD_DESIGN.md#pool-sizing)):
  the whole arena without a cap, one slot for a pack without expert ranges,
  and `expert_pool_cap_bytes` only for a lane that streams experts on
  purpose. Open until #1725's fleet gate shows K3 in whole-arena mode on all
  16 nodes with the 9.16 GB returned.
- Store the replicated spine losslessly compressed (DFloat11 idea, Zhang et
  al. 2025, `LeanModels/DFloat11`): BF16 sign and mantissa stay raw and the
  8-bit exponent is Huffman-coded, so the spine shrinks to about 70% while
  every decoded weight stays bit-identical. The spine is replicated on all 16
  ranks, so each GB saved per rank frees 16 GB of fleet memory for KV and
  expert residency. Write our own encoder (pack time) and GPU decoder (a
  lookup-table decode into the layer's BF16 working buffer just before its
  GEMM/GEMV, overlapped with the previous layer), reading only the paper;
  no code from the repository. Gate: weights decode bit-exact against the
  BF16 pack, logits identical, and B1/B16 decode tok/s within noise of the
  uncompressed spine. An unfused decode adds a write and read of each layer's
  BF16 weights per step, which can cost more than the bytes saved on
  memory-bound decode. If the gate fails, try decoding inside the GEMV.
- No runner graph relocates. The common runner (`StageRunnerGraphCapture` in
  `inference/runner/stage_runner.cu`) captures its graphs again in every
  engine, nothing stores a captured graph for reuse, and the captured pointers
  must never move; the unwired relocation code was deleted.
- Working-set graphs. Because no runner graph relocates, the common runner
  captures decode graphs only after weightd reports every expert group present
  in a fixed pool (`StageRunnerCheckResident`, `STAGE-RESIDENT`,
  `StageRunnerGraphEligible` in `inference/runner/stage_runner.cu`). With a
  bounded expert pool it runs eager waves that lease each layer's routed
  experts. Full residency breaks I29's bounded residency, and the memory it
  holds is unavailable to co-resident drivers. On top of relocation, capture
  over a leased working set and send a miss to an explicit, reported refill.
  Exit: graph decode on a bounded expert working set for GLM-5.3 Flash,
  GLM-5.3 Full and K3, with the same greedy tokens as the fully resident build
  ([`docs/WEIGHTD_DESIGN.md`](docs/WEIGHTD_DESIGN.md#open-relocatable-graphs)).
- The swap controller (`tools/serving/model_swap.py`) and the chat layer
  (`tools/serving/chat_frontend.py`) keep every configured model addressable.
  `/v1/models` lists them all, `/v1/sparkpipe/status` reports the active model
  and the swap state, and a request for an inactive model waits in its warm
  queue while the controller swaps it in. Neither reports, before a swap is
  attempted, whether an inactive model can be swapped in (its packs present on
  all 16 nodes and its projected memory free). A swap to a model that cannot
  load fails only at that point.
- Enforce the internal NVMe tiers as validated directories with byte budgets
  on the existing root filesystem (owner 2026-10-03: no repartitioning). KV
  has its tier: each deployment node names its `kv_partition`, residentd
  refuses KV directories off it, and the node's own KV on disk shares one
  500 GB quota in the node ledger
  ([`docs/INTERFACE_CONTRACTS.md`](docs/INTERFACE_CONTRACTS.md#includesparkpipespark_kv_ledgerh)). The ledger counts only
  KV, not free space: the active model shard tier (1 TB), user scratch and the
  pair mirror have no ledger of their own, so a partition that holds less
  free space than the quota fails KV writes with `ENOSPC` (refused, never
  partial). Close it with a startup check per tier that the partition can
  hold every tier's quota at once.
- A running lane reserves its whole worst-case spill backing in the node KV
  quota (logical pages less one sequence, 15 to 96 GiB per lane), although the
  file is sparse and a lane whose pool grows parks little. Two follow-ups:
  - the ledger should count backing pages as they park, not the maximum, so
    the reservation does not evict snapshot files it never needs;
  - the arena parks before the pool grows (`SparkStageKvBindingPoolTick` grows
    after it sees evictions), so a long fill writes pages to NVMe while device
    memory is free; growing before parking, when weightd has unlent chunks,
    keeps those pages resident.
- The node KV quota is in code and host tests only
  ([`docs/INTERFACE_CONTRACTS.md`](docs/INTERFACE_CONTRACTS.md#includesparkpipespark_kv_ledgerh)). Close it on the fleet:
  two lanes on one node fill the 500 GB, the ledger's `used_bytes` stays at or
  under the quota, the lane holding the oldest files frees them for the other
  (`freed ... of the ... bytes the node KV quota asked`), a stopped lane's
  oldest files are deleted for a running one (`was closed and held the node's
  oldest KV`), and no lane logs `refused a ... file for the node KV quota`
  while snapshot files remain. Eviction is oldest first to the minute for a
  stopped lane (its files are cut by one-minute age buckets) and exact for a
  running one.
- Reserve at least 1 TB of every external NVMe for direct rank-local model
  access and combine the remaining capacity into the selected striped,
  failure-aware model-data pool.
- Measure and close at least 20 Gb/s useful reads from the pooled model store
  for complete rank-shard promotion workloads.
- The swap controller (`tools/serving/model_swap.py`) promotes one model on
  demand. It stops the other models, releases their KV pools, starts the
  target's engines and waits for every rank. It warms weights where the model
  has a warm step and serves the model only once its API connects every rank.
  On the current build every catalog model swaps in: the medians of the swaps
  logged on 2026-10-13 and 2026-10-14 run from 16 s (Gemma 4, Muse Glimmer) to
  38 s for GLM-5.3 Full and 46 s for K3 (`~/sparkpipe-swap/swap.log` on the
  hub; README, Models). Still open: thirteen catalog models in
  `deployment/hub/model_swap.json` have no warm step. Nothing holds a swap to
  60 seconds (the rank wait alone allows 300 s), and K3 took up to 79 s on
  2026-10-14 with a CPU tenant loading every node. A failed swap leaves no
  model serving because the previous one is already stopped. Close it with a
  bound that fails a swap past 60 seconds and a failed start that leaves the
  previous model serving.
- A model swap waits at most `drain_seconds` (30 s by default) for the stopped
  model's live requests (`drain` in `tools/serving/model_swap.py`) and then
  stops its engines, so a reply still running at that point fails instead of
  resuming when the model returns. The KV side is the next item. Close it by
  holding such requests, with their resumable KV and positions, across the
  swap, proven by a fleet run that swaps away mid-reply and back and completes
  the reply with tokens equal to an uninterrupted run.
- KV survives model eviction and reactivation in code. Destroying the binding
  first saves every published, unsaved chain to the snapshot store
  (`SparkStageKvBindingSaveAtDestroy`, bounded by
  `SPARK_STAGE_KV_DESTROY_SAVE_TIMEOUT_NS`), and parked prefix pages queue
  their saves when they spill. The swap controller drops a stopped model's
  weightd KV pool (`KV_POOL_DROP`), so a reactivated model restores its
  prefixes from the snapshot store. The 2026-10-08 swap cycle restored 4,224
  cached tokens of a 4.2K document on every return
  ([`docs/LITELLM_FRONTEND.md`](docs/LITELLM_FRONTEND.md)). Only the return to
  K3 compared output, and GLM-5.3 Full ran its pre-runner build. Close it on
  the common-runner GLM-5.3 Full: publish a prompt, swap away and back, resend
  it, and see `cached_tokens > 0` with tokens identical to the first run.
- The KV page store reserves its whole backing quota at open (`fallocate`),
  so a full partition or a quota larger than the free space fails the load
  with `CAPACITY_EXCEEDED`, and each deployment node names its `kv_partition`:
  residentd refuses a backing or snapshot directory on another filesystem, or
  a partition on tmpfs, ramfs, NFS, Ceph, FUSE, CIFS/SMB or 9p. The Sparks
  keep KV on the root NVMe (`/`), so the check does not separate KV from the
  OS. Close it on one Spark by loading a deployment whose backing directory is
  on `/mnt/model-warm` (Ceph) and seeing the refusal.
- Left out on purpose (2026-10-02): GLM-5.3 Flash splits its latent KV and
  indexer keys by context at the adapter's TP degree (`context_shard` in
  `modules/glm53_flash_tp16_resident_decode_stage/source/spark_glm53_flash_tp16_stage_serving.c`).
  `SparkKvShardValid` (`include/sparkpipe/spark_kv_shard.h`) accepts degrees 2
  and 4, but the stage runs only at TP16, so the split has never run at degree
  4 and a TP4xPP4 deployment cannot hold 1/16 of the KV per node. Close it
  with the TP4xPP4 runtime above, proven by a TP4xPP4 fleet run with T1 parity
  in which each rank holds 1/4 of its group's latent KV and indexer keys.
- KV pools resize by chunk inside the node's KV limit with resident demand
  (`runtime/stage_kv_binding.c` pool policy, weightd `KV_POOL_RESIZE`/
  `KV_POOL_STATUS`), and `tests/test_stage_kv_pool_resize.c` moves chunks
  between two bindings in one process under the CUDA stub. Not yet proven on
  the fleet: close it with two co-resident engines on one Spark (two GLM Flash
  lanes on a shared reserve) whose `kv pool grew` and `kv pool shrank` lines
  follow the load, with identical outputs to unshared runs and no
  `KV-PARK-FAILED`.
- Left out on purpose (2026-10-03): GLM-5.3 Full splits every sequence's
  latent KV and DSA index keys across the 16 ranks by context, where the owner
  of position p is p % tp (`context_shard` in
  `modules/glm53_full_tp16_resident_decode_stage/source/spark_glm53_full_tp16_stage_serving.c`,
  `GlmModel::Open` in `model-families/glm52/source/glm52_stage.cuh`). The
  stage runs only as one TP16 stage with 4 heads per rank and a row capacity
  that is a multiple of 16. The split is not yet fleet-proven on the common
  runner. It closes with a TP16 fleet run that shows, on every rank,
  `context_shard=<rank>/16` in the binding line and the stage's sizing line
  (`scatter_units`, `gather_latent`, `select_rows`), passes T1 and the
  accuracy A/B against the bf16 floor, and measures B1, B16, 16K and 128K TTFT
  against 0b5371e. Known costs that stay after the proof: decode waves
  (scatter mode) add a query all-gather and a partial all-to-all per layer,
  with the index candidates riding the gather on the full-indexer layers.
  Folding the query into the projection gather and sending bf16 partials are
  the planned cuts. Decode attention is not bit-exact against the replicated
  split kernel, because the summation order differs; the host and device
  oracles compare against the replica-view shard math
  (`tests/cuda/index_shard_cuda.cu`, `tests/host_cuda/index_shard_host.cu`).
  Prefill waves (gather mode) carry one sequence and exchange the latent keys
  of the whole earlier context. A row digest folded into a MAX all-reduce per
  wave fails the request loudly if any rank's local rows differ. Still open:
  fetching only the selected union's latents, once its size is measured on the
  fleet. Scatter waves are capped at 64 rows (`GLM_SCATTER_ROWS`).
- Cross-engine shared prefix pages are in code
  ([`docs/KV_SHARED_PREFIX.md`](docs/KV_SHARED_PREFIX.md)):
  - weightd's `--kv-shared-window-bytes` gives each KV layout a window
    that every binding of that layout maps after its private pages;
  - new pages come from the window, and published prefixes are found
    through a shared index in weightd's memfd;
  - engines read their peers' prefix indexes
    (`model_api --peer-runtime-root`).

  Still open:
  - Bindings with recurrent state (GLM Flash, K3) keep their prefixes
    private, because their prefix state lives in a per-engine state store.
    Close it by keeping the state record in the window too.
  - Window pages are never spilled. A reclaimed slot's prefix survives
    only through its owners' snapshot saves.
  - The window size is one node-wide byte count per layout.
  - Fleet proof: two GLM Full lanes on one node, where the second lane's
    prompt hits the first lane's prefix with no extra device pages and
    identical tokens.

## KV tiers

- A node's disk budget for KV is the quota in its KV ledger
  (`~/.sparkpipe-kv-ledger`, `cache/kv_ledger.c`), which the spill store and
  the snapshot store share; at the quota the oldest snapshot files are
  purged. Only weightd sets it (`SPARK_KV_NODE_QUOTA_BYTES`, 500 GB), and no
  deployment field does. A node without weightd, such as a Studio, keeps
  whatever quota its ledger file was made with, and a fleet node's 1 TB
  budget is not what the code applies. On 7 Nov the snapshot store of a
  Studio benchmark filled the internal disk to 98% before its quota mattered,
  so the quota was set by hand and the store moved to the scratch volume.
  Carry the budget in the deployment (a node field read by residentd and
  passed to the binding's ledger open), proven by a run that stays under it.

- weightd's release of detached KV pools after an hour without an owner has
  no fleet proof yet. Proof: swap a model away and see
  `reason=detached_retention` an hour later, and the model's cache come back
  from its snapshot store when it returns. The retired API directories on
  the hub keep prefix index files that no engine opens; they need deleting
  by hand.

- Nothing deletes cached request state for its age (2026-11-21), so every
  node's KV store fills to its quota and stays there. Open with that:
  - the quota path has fleet proof only at 8 GiB per rank (above), and now
    carries every eviction;
  - a store's open scan and its index now hold a full quota of files, about
    4.1M at fleet page sizes: measure the scan time at lane start and the
    index memory on a full node;
  - `DELETE /v1/cache` does not reach the engine's tiers. The serving layer
    deletes its own stores and answers `not_deleted: engine_cache` (#1789);
  - nothing writes the working-state directive, and nothing restores a fleet
    to the base image when a hold ends (#1789, E19);
  - a kept session's newest turn is still unsaved until something reads it,
    and an engine that is killed loses it (design stage 2 in
    `docs/PREFILL_ANTICIPATION.md`).

- Left out on purpose (2026-10-04): JIT-KV W3
  (`docs/archive/JIT_KV_RESPONSE.md:47-49`) is partly done. The slot file, the
  lane pager and the header-only `LmCache` are deleted, and every driver
  serves through the binding's two stores: the per-engine spill page store
  (`cache/kv_page_store.c`, digest-checked, quota reserved at open) and the
  persistent snapshot store (`cache/kv_snapshot.c`). A parked prefix page
  whose entry a request has read and that is not yet saved queues its
  snapshot save when the arena parks it (`SparkStageKvBindingPark`,
  `SparkKvPageCacheSaveParked`), and the save reads the spill copy; an unread
  prefix page is dropped instead of parked. Still left: the spill store is an `O_TMPFILE` file, so
  pages of running sequences cannot be reused after a restart.
  The NVMe tier, the topology switch and the external provider client are
  deleted. Close the rest by making the spill store write the snapshot format,
  proven on the fleet by a spill, a residentd restart and a restore that hits
  through the snapshot store alone.
- Oversubscription is fleet-unproven. The engine admits lanes up to the
  physical pages, and the arena parks the pages of lanes outside the running
  wave one at a time through the page store and brings them back when the
  lane rejoins, so a lane is parked and restored page by page rather than as
  one contiguous transfer. Close it with a fleet backpressure run at 2x device
  pages where parked lanes restore bit-exact at B1 and B16.
- One K3 page write on spark8 failed with an I/O error on 2026-11-01
  (`KV-SNAPSHOT write status=4 tokens=64832`). The other fifteen ranks wrote
  the same chain without error, and the kernel logged nothing. The step and
  errno were not logged then, so the cause is unknown. The write path now
  logs both, and the cache saves a failed page again. Close it with the errno
  from the next occurrence, or a fleet fill of at least 1M tokens per rank in
  which no write fails.
- The streamed (pass) prefill keeps no state on the 16,384-token stride
  inside its pass. Only its prompt checkpoint, one token before the end,
  carries one. A prompt that diverges from a published one before that
  checkpoint therefore recomputes from the newest state before the
  divergence, which for a single long turn is token 0. An example is an
  edited message in one long turn. The pass already holds those states:
  `K3StreamedKdaNode` composes the gathered node summaries in order, so every
  rank has its own head shard's state at each node boundary, and the gathered
  convolution tails give the windows there. Close it by capturing the states
  at the node boundaries that land on the stride, staging each through the
  binding as the checkpoint of its page, and reporting them in the
  completion so the API marks those blocks resumable.
- The KV snapshot tier is proven on the fleet only at its old 8 GiB budget.
  The hub API's `kv_store_report` lines up to 2026-11-01 show restores from
  it with no misses: K3 restored 16,241 pages (about 1.04M tokens) on one rank
  in 7.2 s and 13,257 pages in 2.2 s, GLM-5.3 Full made 620 restores and
  DeepSeek V4.1 Flash restored 4,212 pages. K3 had filled its 8 GiB per rank
  (about ten 500K-token conversations, at roughly 1.9 KB per token per rank).
  The store now spreads its files over 256 identity shards, because one ext4
  directory without `large_dir` refuses new names near 1.8 million entries
  (`index full, reach max htree level :2` on lenovo7 and spark0); links a page
  to its parent and its orphans through one hash chain instead of a scan of
  the index (a write cost 13.6 ms at 1.8 million files, 1.5 ms now); scans
  the shards on eight threads; and shares the node KV quota. A lenovo7
  bench with cold caches opened 2.27 million K3-sized files in 3.0 s with a
  431 MB index and 4.53 million in 7.6 s with 952 MB. Every lane now shares
  the node's 500 GB quota instead of a budget of its own. Not yet proven
  on the fleet: a K3 store past 8 GiB that restores an older 500K
  conversation with `cached_tokens` covering it and tokens equal to an
  uninterrupted run; a K3 -> GLM -> K3 swap that restores a 270K conversation
  in under 15 s; a node at its quota that keeps the newest conversations
  whole while older ones go tip-first; and the first open that removes the
  previous layout's flat files.
- Crash recovery of the KV snapshot store has not run on the fleet. The store
  writes each file to a `.kvs-writing-` temporary, fsyncs, renames and fsyncs
  the directory, and its open deletes leftover temporaries; the binding opens
  it in production, but no kill-during-write case has run. Close it on the
  fleet: kill -9 residentd on one rank while saves are queued, restart it, and
  check that no `.kvs-writing-` file remains, `removed_temporary_count`
  equals the leftovers, and the resent prompt restores with tokens identical
  to an uninterrupted run.
- Eviction now prefers entries the snapshot store already holds (or cannot
  hold, or that no request has read), and queues a save for the older read,
  unsaved entries it passes over (`SparkKvPageCacheSelectVictim`,
  `cache/kv_page_cache.c`), so a saved prefix evicted from the device and
  logical pools restores from the snapshot store. When no safe entry is in the
  scan window the oldest read, unsaved entry is still discarded (counted as
  `evicted_unsaved` in the store close line) rather than stalling admission on
  the save thread. Close it on the fleet with a run at 2x device pages where
  `evicted_unsaved` stays zero and an evicted prompt that a second request
  read restores with `cached_tokens` covering it and tokens equal to an
  uninterrupted run.
- Spilled prefixes on the common binding reach the snapshot store: a parked
  page of a read, unsaved prefix entry queues its save from the spill copy,
  and a release queues the read part of its chain. Every driver now serves
  through the binding (`inference/runner/stage_serving_adapter.c`). Not yet
  fleet-proven: close it with a prompt that a second request read, spilled
  before a kill -9 of residentd, that hits after the restart with tokens equal
  to an uninterrupted run.
- KV eviction follows request priority and deadline.
  - Prefix-cache entries rank by the highest priority of the requests that
    published or reused them, then by whether the snapshot store holds
    them, then by age (`SparkKvPageCacheSelectVictim`,
    `SparkKvPageCacheResidentVictim`).
  - Each admission stamps its lanes' pages with the wave's priority and
    deadline, and a sequence's release clears them.
  - The arena parks the lowest priority first, then the latest deadline,
    then by reuse value and recency
    (`SparkKvCacheBlockIsBetterEvictionVictim`).

  Two limits remain: a page shared across waves keeps the stamp of the
  last admission that used it, and the deadline is the wave's latest.
  Not yet fleet-proven: close it with an oversubscribed run with two
  priority classes, where the higher class keeps its hits and its TTFT
  stays flat.
- A full backing store queues new work instead of failing it. The page
  cache first relieves backing: it releases an idle restored page's record
  or evicts an unused entry. If the store is still full (`KV-BACKING-FULL`)
  for an admission whose lanes are all new sequences, and a live sequence
  outside the wave could free backing, the lane transactions answer `BUSY`
  (`SparkKvLaneTransactionsPrepare`, `cache/kv_page_cache.c`). The engine
  then retries with backoff inside the in-flight budget; the binding's
  arena line counts these as `backing_full_queued`. Two cases still answer
  `CAPACITY_EXCEEDED`: nothing outside the wave is live, or a running lane
  needs backing for its growth or restore. Waiting there could leave waves
  stalled on each other for the whole budget. Not yet fleet-proven: close
  it with a one-Spark run on a small backing quota where new requests wait
  and complete as running ones finish, and no running request fails.
- KV NVMe writes are metered, not limited. Every engine on the common binding
  counts every spill and snapshot write to disk and raises one
  `KV-WRITE-ALERT` per hour above 20 GiB/hour
  (`include/sparkpipe/spark_kv_write_meter.h`). Until 2026-11-18 the meter
  also counted each recurrent state copied into the in-memory state store,
  so its totals on models with recurrent layers overstated disk writes; a
  memory-backed page store is no longer metered. The alert shows in
  `kv_store_report` and as `kv_write_alert_rank` on `/health`, but nothing
  forwards it beyond the API's `/health` yet. Close it with a Spark run that
  writes past the threshold and shows the alert line, the report fields and
  the health rank.
- KV disk writes follow reads (2026-11-18,
  [`docs/INTERFACE_CONTRACTS.md`](docs/INTERFACE_CONTRACTS.md#disk-writes-follow-reads)).
  A serving engine used to save every published prefix and its newest
  recurrent state, and to spill every prefix page the device pushed out,
  whether or not any request would read it again. Two single-node
  Qwen3.8-27B engines under batches of distinct long prompts wrote their KV
  disks at 3.7 and 1.1 GB a minute and had restored no page from their
  snapshot stores. Now a prefix reaches disk only once another request has
  read it; an unread prefix is dropped, with a fingerprint so that its first
  return is saved; engine close still saves everything. Host tests cover it
  (`tests/test_kv_snapshot.c`, `tests/test_kv_cache.c`,
  `tests/test_stage_kv_binding.c`). Not yet measured on a running engine:
  close it with a before-and-after run of the same load on one host that
  shows the disk write rate, `save_pages`, `spill_write_bytes`,
  `unread_discards` and `unread_returns`, and a multi-turn conversation whose
  turns keep `cached_tokens` covering the previous turn.
- Recurrent state is checkpointed sparsely (`cache_checkpoint_token_count` in
  the adapter descriptor; K3 every 16384 tokens, GLM Flash every 4096). The
  engine publishes every block as KV but keeps state only at stride multiples,
  at the last block boundary of a prompt and at a finished reply's last
  computed token, and it resumes only at those points. The binding sizes the
  state store from the backing budget (`SparkStageKvBindingStateBudget`). A
  stateful publish that deduplicates onto an existing stateless entry keeps
  the stateless entry, so that checkpoint is lost and the next resume
  recomputes (`stateful_dedup_lost_count`); the store has no record move
  between logical pages. Follow-up turns resumed after the previous reply on
  K3 and GLM Flash on the fleet on 2026-10-07 (b3d47b07f, before the common
  runner). Close it with a record move in `SparkKvPageStore` and a repeat of
  the follow-up-turn fleet run on the common-runner builds.
- A store whose parks fail degrades to recompute-only prefix reuse.
  - The first last-resort park failure (`KV-PARK-STALLED`) logs
    `KV-STORE-DEGRADED` (`cache/kv_cache.c`).
  - From then on, the page cache discards unused prefix pages instead of
    spilling them (`SparkKvPageCacheDiscardInsteadOfSpill`), so they are
    recomputed on their next use.
  - New work whose admission still stalls waits for running sequences
    (`BUSY`).
  - The next successful park logs `KV-STORE-RECOVERED`.
  - The binding's arena line reports `degraded`, `degraded_entries`,
    `degraded_discards` and `park_stall_queued`.

  A running lane that needs a park still fails with `IO_ERROR`, and
  snapshot saves to the same disk fail on their own. Not yet
  fleet-proven: close it on one Spark by remounting the backing directory
  read-only mid-run; requests should keep completing through recompute,
  and the log should show the degrade and the recovery.

## Prefix reuse (I23)

Prefix reuse is required and non-compliant adapters are refused at load
([`docs/DRIVER_ACCEPTANCE.md`](docs/DRIVER_ACCEPTANCE.md), Prefix reuse is
required).

The load check reads only the `PREFIX_REUSE` descriptor bit
(`runtime/model_serving_adapter.c`,
`SparkDescriptorCheckRequiredCacheOperations`) and asks for no I27 proof.
Production replies report prefix hits (`cached_tokens` above zero in the hub
chat log, 2026-10-14), but no adapter on the stage runner has passed a fleet
I27 session. GLM Full is listed under the common-code debt below; these
adapters also need one:

- ling3 (`modules/ling3_resident_decode_stage`) attends through the common
  binding's page tables and stores its KDA state and convolution window per
  cached prefix through the recurrent-state hook (`RecurrentCopy`,
  `model-families/ling/source/ling_stage.cuh`), but has no fleet I27 proof.
- laguna (`modules/laguna_tp16_resident_decode_stage`) restores prefixes
  through the common stage binding
  (`inference/runner/stage_serving_adapter.c`, `runtime/stage_kv_binding.c`)
  with real page tables and separate logical and physical page capacity, but
  has no fleet I27 proof: cold vs warm token parity at B1 and B16 on its TP16
  lane.

Related common-code debt:

- Left out on purpose (2026-10-02): the publish of a reply's final partial
  block has no fleet proof, and multi-token chains that stop early never
  publish their tail. A completed request with an unpublished tail queues
  `CACHE_PUBLISH` before its release when its last step's tokens were all
  accepted (`runtime/model_batch_engine.c`,
  `SparkModelBatchHandleDecodeCompletion`). The stage serving adapter serves
  the publish-only frame through `SparkStageKvBindingPublishFrame`
  (`inference/runner/stage_serving_adapter.c`, `runtime/stage_kv_binding.c`),
  and every adapter declares `CACHE_PUBLISH`
  (`runtime/model_serving_adapter.c`,
  `SparkDescriptorCheckRequiredCacheOperations`). When a decode chain of a
  model with recurrent state (GLM Flash, K3, Ling, the Qwen 3.8 hybrids) stops
  on EOS mid-chain, the stage runner has already run the remaining chain steps
  (`inference/runner/stage_runner.cu`). The lane's recurrent state then
  belongs to a later position, so the tail stays unpublished and a follow-up
  turn recomputes it. Close the chain case by capturing or rolling back
  recurrent state to the tail through the binding's recurrent-state hook
  (`SparkStageKvBindingRecurrentCapture`). Prove both cases with fleet I27
  sessions whose second turn extends a reply that ended on EOS mid-block, with
  `cached_tokens` covering the whole first reply and tokens identical to an
  uncached run.
- Left out on purpose (2026-10-02): residentd's slot claim checks slot
  ownership and the lane's request id, generation and sequence id
  (`node/model_residentd.c`), not position continuity. Every adapter now
  checks continuity through the common `SparkStageKvBindingContinuity`
  (`inference/runner/stage_serving_adapter.c`), but no fleet run has shown it.
  It is closed by a fleet run in which a skipped-position submission to a GLM
  Full lane gets an explicit continuity error.
- Left out on purpose (2026-10-02): GLM Full declares prefix reuse
  (`modules/glm53_full_tp16_resident_decode_stage/source/spark_glm53_full_tp16_stage_serving.c`,
  `PREFIX_REUSE`) and restores prefixes through the common binding
  (`inference/runner/stage_serving_adapter.c`, `runtime/stage_kv_binding.c`),
  but no fleet I27 session has passed at TP16. Run `tools/i27_session.py`
  against the GLM Full TP16 API with `--restart-command` and
  `--writeback-fault-command` hooks and pin its PASS receipt. It covers B1 and
  B16 cold/warm parity, a copy-on-write mid-block prefix, abort mid-prefill,
  eviction and recompute, residentd restart and a failed write-back. Each case
  runs against an uninterrupted control with identical tokens and
  `cached_tokens` above zero on every expected hit, plus exact T1.
- Left out on purpose (2026-10-02): the engine keeps its prefix index across
  rank-session changes and reloads it from `prefix_index_path` at start, but
  no fleet run has shown a restored prefix after a residentd restart. Fleet
  proof: publish a 4K prompt, restart residentd on all ranks, resend it, and
  see `cached_tokens` equal to the published prefix with tokens identical to
  the first run.

## Dynamic batching

- Kimi K3 and GLM 5.3 Full serve at most 8 sequences at once and GLM 5.3
  Flash 16. GLM Flash's shared batch scheduler selects arbitrary counts up to
  its configured limit; a power-of-two kernel bucket is not an admission rule.
  The GLM deployments set active and resident capacity to 16 or less
  (`deployment/glm5_next_tp16/model_resident.json` and the GLM records in
  `deployment/lanes.json`), while the stage
  serving adapter allows up to `SPARK_STAGE_SERVING_MAX_LANES` (128). KV is
  paged from the weightd pool through `runtime/stage_kv_binding.c`, so a
  sequence no longer reserves its full context. Qualify explicit larger
  capacities with arrivals/completions and memory gates before raising the
  limit.
- Making a page resident when the resident pool is full still scans every
  resident slot for a victim instead of taking the least recently used
  unreferenced entry; pool fullness, retained pages, evictions and spill
  traffic are now reported in the API's `kv_store_report`.
- Prewarm the decode graphs a deployment admits at load. The stage runner
  captures a graph per row count the first time that count runs, and only up
  to 16 rows with one row per sequence (`STAGE_RUNNER_GRAPH_ROWS`,
  `StageRunnerGraphEligible`, `StageRunnerStep` in
  `inference/runner/stage_runner.cu`). The first wave at each count pays the
  capture, and wider waves run eager.
- Qualify mixed arrivals, priorities, prompt lengths, shared prefixes, cache
  pressure, cancellation, and starvation bounds.
- Priority and deadline reach admission, prefill and decode scheduling (the
  batch engine selects by priority, then earliest `deadline_ms`, and a prefill
  or decode submission carries its latest lane deadline to residentd as
  remaining time), and KV eviction ranks by request priority. Priority 2 and
  above is interactive and runs first; background work yields to it (README
  "Interactive first"). Still open:
  speculation, gang scheduling and KV snapshot I/O ignore both; the binding's
  restore worker and saver run in queue order (`runtime/stage_kv_binding.c`).
- Interactive first (#1794): what is left after the priority classes, the
  two kept sequences, background yielding, `DELETE /v1/requests/{id}` and the
  10 ms disconnect poll.
  - Fleet-only: the one-step bound on Fleet 1 with a warm-up, a batch job and
    a Function running; a disconnect and a DELETE freeing the sequence under
    load, during a prefill; two members flooding requests (C8).
  - A cancel during an interactive streamed prefill waits for the whole
    streamed span (minutes at 1M tokens), because the ranks cannot stop a
    streamed submission. Cancelling inside a wave needs a rank-side abort.
  - A client learns a request's id only from `X-SparkPipe-Request`, which a
    stream sends when it opens and a non-streamed reply sends at the end. A
    request still waiting for a sequence, or a non-streamed one, can be
    cancelled by DELETE only by a caller that has its id from elsewhere;
    `GET /v1/requests` lists finished requests only.
  - Interactive arrivals beyond the two kept sequences wait for a running
    request to finish: a running background request is never preempted.
  - The gateway's per-account request limit (`LIMITS["gateway"]`, 6,000
    requests per 10 minutes in `tools/sparkpipe_pay.py`) answers 429 `busy`
    at once, which contradicts the Fleet API's rule that a holder's only
    refusal for load is 429 after 60 s; 64 agents turning every 6 s pass it.
    Exempting a holder's inference requests is a decision for the owner.
- Dense projections above sixteen rows (`LM_SKINNY_ROWS_WIDE`,
  `inference/kernels/skinny.cuh`) leave the skinny kernel for tensor-core GEMM
  with a different accumulation order. The tensor-core latent attention for
  wide waves (`inference/kernels/attn_shard_prefill.cuh`) also sums in a
  different order from the per-row decode kernel. Prefill and batched-decode
  logits are therefore not bitwise equal to B1. Extend the row-blocked kernels
  that keep the skinny order wherever they match the tensor-core throughput.
- No gate checks batch invariance. The COMPSEC-17 run of 2026-09-28
  (`qualification/ds4_eval/runs/glm5-next-tp16-20260928-dd3526b-thinkoff/REPORT.md`)
  sent the same 17 prompts concurrently four times: each run differed from
  the sequential completions in one or two cases, and the runs differed from
  each other. Add a gate that replays a fixed prompt set sequentially and
  concurrently and requires byte-identical completions, and run it with
  every serving release until the batch kernels pass it.
- Restore hints are fleet-unproven. When the engine first finds a cached
  prefix for a queued request, it sends every rank a `CACHE_HINT` (resident
  IPC kind `CACHE_HINT`). residentd hands it to the adapter's `cache_hint`,
  and the stage serving adapter (`StageServingCacheHint`,
  `inference/runner/stage_serving_adapter.c`) passes it to the binding as a
  `CACHE_HINT` admission. The admission queues the restore so it runs while
  the request waits for dispatch. Close it on the fleet: a queued request
  whose prefix was evicted to the snapshot store shows a TTFT that drops by
  the restore time against a run with hints dropped.
- A prefix-cache hit reuses KV and KDA state computed however the source
  request ran: one-row prefill for prompt tokens, batched decode rows for
  generated ones. Until batched rows equal B1, a warm and a cold run of the
  same prompt can differ (#1230). Make them equal, or keep checkpoints of
  generated tokens out of reuse for verified requests.
- GLM Flash: no GPU test compares a replayed stage-runner decode graph's
  logits (`StageRunnerStep`, `inference/runner/stage_runner.cu`) with an eager
  wave's at the same context. `tests/test_glm5_next_graph_regime.py` checks
  only `spark_glm5_next_graph_regime.h`, which no production code includes.
  Add the logits comparison to the CUDA validation at contexts 63, 64, 2,048,
  2,049 and 4,099.
- Restore bandwidth is bounded only by construction: one binding worker reads
  restores one job at a time, so restore reads never exceed one sequential
  stream per engine, but nothing measures the drive or admits against it.
  Close it on the fleet with a burst of spilled-prefix requests whose restore
  bytes per second stay at or under the drive's measured rate while the decode
  step time of running lanes is unchanged.

## Model contracts

- Add an exact checkpoint-derived contract for MiniMax H3; `model_contracts/`
  has none.
- `model_contracts/glm53_full_authoritative.json` carries no rope theta or
  interleave flags, so `tools/generate_recipe.py` reads them for the GLM Full
  recipes from `spark_glm52_model.h`. Add them to the contract's geometry at
  its next re-freeze (a contract edit changes the `CONTRACT_SHA256` every GLM
  Full build pins) and read them from there.
- Retain independent numerical, transport, memory, and performance gates for
  every model and precision route.
- GLM 5.3 Full serves Z.ai's FP8 release (`glm53full.fp8lin.tp16`), and the
  BF16 release fits one fleet. #1558 builds the stage with BF16 codecs on the
  BF16 packs (`glm53full.bf16.tp16`) and scores both against the CT-short
  corpus through the API; its result decides the served precision.
- `model_contracts/glm53_full_authoritative.json`'s top-level `model_id` names
  `RadixArk/GLM-5.3-NVFP4`, which no lane serves, and
  `tools/glm52_model_contract.py --print-build-identity bf16` prints the FP8
  revision. Re-freeze the contract with the served source on top and give each
  codec its own source's revision.
- K3's BF16-activation/MXFP4-weight expert paths run in production. Decode
  uses the skinny experts. Wide waves use `LmCellMmaExperts`
  (`inference/kernels/cell_mma.cuh`) and `LmGemmKernel<LmBf16Format, LmMxfp4>`
  (`model-families/k3/source/unity.cu`), with UE8M0 scales decoded in the load
  and the route build in `inference/kernels/route.cuh`. Only the skinny path
  has a device test against an f64 reference
  (`tests/cuda/skinny_mxfp4_cuda.cu`); the host tests stand a shim in for
  `LmCellMmaExperts`. Qualify the tensor-core expert paths and the full expert
  path (route, gate/up, down, combine) against a dequantised reference at
  prefill widths.
- Two stages still bind pack tensors without checking each one's bytes against
  the stage geometry, so a pack built for another geometry would bind and the
  kernels would read past its tensors. The Qwen 3.8 hybrid stage
  (`model-families/qwen38/source/qwen38_hybrid_stage.cuh`) checks name and
  dtype only. K3 (`modules/k3_resident_decode_stage`) checks that each tensor
  is present and reads its rank dimensions from one layer per kind. Every
  other stage checks every tensor: GLM, glm5_next and DSV4.1 check the whole
  pack directory at open, and Ling, Gemma, hy4 and mimo26 check each bind's
  bytes.

## Korean models

The sources are pinned. All three serve.

- **K-EXAONE 2.0** (`LGAI-EXAONE/K-EXAONE-2.0-750B-A37B@fec0c8dd`, BF16, 1.50 TB): 78 layers with 64 query and 8 KV heads of 128; 20 layers attend globally without position encoding, 57 a 128-token window and one a 4,096-token window; 256 routed experts (top 8) plus one shared, after two dense layers; one MTP layer. Its DSpark drafter is `model-dspark.safetensors` of `LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-DSpark@e42409db`, whose other files are the base weights.
  - **Serving:** contract, driver (`kexaone2` on the Gemma stage), packs and lane 11.
  - **Measured:** 27.3 tok/s at B1 without speculation (median of eight runs) and 324 tok/s prefill at 6,850 tokens, with every expert split over the ranks by rows. It was 23.5 and 23.7 in the same hold before the grouped skinny kernel stopped launching a task per local expert: the down projection ran 24,576 blocks per layer, 768 of them with work, and took 158 us against 63 us for the gate and up projections, which move the same bytes. Giving each rank 16 whole experts measured 12.0 and 273: a token's 8 experts landed unevenly. Both layouts score the same on the A/B corpus (McNemar p 0.39). The cp.async expert gather and grouped skinny batches (#1633) took prefill on a 7.7K prompt from 364 to 539 tok/s in both rounds of one hold (16K needle 43.4 to 30.2 s, 64K 223.6 to 170.4 s), captures token-identical.
  - **Missing:**
    - The numpy reference (`tools/kexaone2_reference.py`) agrees with the served tokens of the whole-expert layout at all 92 positions of six prompts (served logprobs within 0.11, median under 0.005). The rows layout agrees at 91 of 92 positions (logprobs within 0.153, median under 0.005). It flips one near tie, at `python_is_prime` token 4: the served margin there is 0.006. The reference itself is unstable at that position: with the same four preceding tokens, its margin was 0.107 when it scored the whole-expert capture and 0.28 when it scored the rows capture, which differs only in later tokens and so in matrix shapes. The position is sensitive to rounding in both implementations, so it is not a served-path error. That shape dependence was the reference's: BLAS picks its summation order by matrix shape. The K-EXAONE, A.X K2, Ling and Solar references now accumulate every product in f64 before rounding and round attention probabilities to bf16 as the publisher does, so a prompt's numbers no longer depend on the other prompts or on later tokens; the 92-position comparison has to be re-scored with them. With reasoning off the model answers 17 × 23 as 401 in the reference too, so the UI smoke's one miss is the model's answer.
    - Speculation from the request's own context verifies drafts in frames: a whole-file rewrite runs at 190.9 tok/s against 19.4 without speculation, with identical output (3,703 of 4,186 drafts kept). Its MTP layer and the DSpark drafter are not wired.
- **A.X K2** (`skt/A.X-K2@d0805cfd`, block-128 FP8, the precision it was trained in, 0.69 TB): 61 layers of latent attention (query rank 1,536, KV rank 512) with top-2,048 sparse attention through a 64-head indexer, a gated attention output and a gated norm; 256 routed experts (top 8) plus one shared; YaRN to 256K. Drafter `skt/A.X-K2-DSpark@0b278334`. GLM 5.3 Full has the same attention and expert design.
  - **Serving:** contract, tokenizer split, driver (`axk2` on the GLM stage, with its options for the query gate, gated norms, index rope and ReLU, YaRN and grouped routing), FP8 packer, numpy reference and lane 3. Answers are right in English and Korean, including a 3,076-token passkey past the indexer's 2,048 tokens.
  - **Measured (main fc764057b, 10-27):** 26.8 tok/s at B1 without speculation and 1,234 tok/s prefill at 8K, in one hold with the previous lane build (26.9 and 1,152). The low-rank gate split (#1597) and the expert top-k sized to the expert count (#1598) took B1 from 23.8; the hardware bf16 conversion (#1602) took back the 6.4% of prefill the NaN-safe software rounding had cost.
  - **Expert routing masks unselected groups with −inf.**
    - The publisher's `modeling_axk2.py` fills the experts of the unselected groups with 0.0 before the top-8, as the DeepSeek-V3 HF code does. At layers 24, 34 and 36 every routing bias is negative (layer 24: −1.64 to −1.50), so every allowed expert scores below zero. With 0.0-fill, the router then takes 8 experts from the unselected groups, tied at 0.0, in whatever order the top-k breaks ties.
    - DeepSeek's own gate and Megatron mask with −inf.
    - Teacher-forced on the A/B corpus (20 documents, 640 positions, the same engine and firmware but for the mask), −inf predicts the next token correctly at 63.9% of positions against 58.8% with 0.0-fill. Only −inf is right at 49 positions, only 0.0-fill at 16 (McNemar p = 5e-5), and −inf gives the true token 0.17 nats more log-probability per position.
    - The lane serves −inf since 2026-10-26 14:55Z. The numpy reference masks the same way.
  - **Reference:** with both masking with −inf, the served tokens agree with the numpy reference at all 122 positions, served logprobs within 0.31 (median under 0.005). Under 0.0-fill, the Korean contract prompt had disagreed at 3 to 5 of 48 positions, and which positions moved with how the reference batched its prompts.
  - **Missing:**
    - Speculation with the DSpark drafter is not wired.
- **Solar Open 2** (`upstage/Solar-Open2-250B@9190fbe6`, BF16, 0.50 TB): 48 layers, three linear-attention layers (short convolution 4, 64 heads) for each GQA layer, no position encoding, 320 routed experts (top 8) plus one shared, 1M context. The Upstage Solar License asks that derivatives be named Solar and show "Built with Solar".
  - **Serving:** contract, tokenizer (the C tokenizer matches HF on 306 mixed English, Korean, code and emoji texts), driver (`solar_open2` on the Ling stage, with its options for gated GQA without position encoding over position-sharded KV, the low-rank decay and output gates, the doubled write gate and 1e-5 norms), BF16 packer, numpy reference and lane 4. Answers are right in English and Korean, including a 3,076-token passkey; the UI smoke passes 6 of 6, tool calls included.
  - **Measured:** 61.2 tok/s at B1 without speculation (median of eight runs), 1,025 tok/s prefill at 6K. The grouped expert kernel's routed-row grid (#1584) took it from 56.2 and 56.6 to 60.4 and 62.5 in one hold, capture unchanged. The cp.async expert gather and grouped skinny batches (#1633) took prefill on an 8.1K prompt from 995 and 1,000 to 1,476 and 1,489 tok/s in one hold (16K needle 18.1 to 13.0 s, 64K 105.5 to 83.9 s), captures token-identical. Every routed expert is split over the 16 ranks by rows, 80 real rows per rank. Same-hold A/B on 2026-10-26: 47.0 and 47.4 tok/s with the 80 rows zero-padded to 128 against 57.0 and 56.4 at 80 rows; prefill on an 8.1K prompt 972 and 973 against 1,003 and 994 tok/s. Earlier layouts measured 41.1 tok/s with 20 whole experts per rank. The 80-row pack is 31.5 GB per rank, against 49.6 GB padded.
  - **Speculation:** drafts from the request's own context are verified in frames. The Ling stage saves each KDA layer's convolution input, decay and write gate during a verify step and replays them for the kept rows (`keep_rows`). A whole-file rewrite runs at 513.7 tok/s against 44.3 without speculation, both including prefill, with identical output. Without speculation the six reference prompts' tokens and logprobs are byte-identical to the reference-checked capture.
  - The decay follows the fla kernel the publisher's fast path calls, lower bound × sigmoid(exp(A_log) · (g + dt_bias)); the publisher's torch fallback computes −exp(A_log) · softplus(g + dt_bias) clamped at the bound, which is a different function.
  - **Missing:**
    - The lane serves 256K; the model's 1M needs the max-context gate.
    - The shared expert's 80 rows per rank are still zero-padded to 128: its prefill runs on the stream GEMM, which needs a whole number of 64-element k-tiles. The weight-only TMA GEMM takes a zero-filled tail and carries the routed experts at 80 rows; the stream GEMM has no tail path.
    - The rest of the step is the per-layer fixed cost (collectives and latency-bound small kernels), not graph launches: a GB10 graph node costs 0.4 to 0.7 us, about 1 ms over the 1,708 nodes of a decode step.
    - No drafter is wired.

Each needs, in order: the checkpoint contract, the driver on the common stage runner, the packer emitter and packs, a lane record, the release gates and qualification, speculation with its drafter, then the perf climb that every core model gets.

## Speculation

- The hub's drafters still run in Python (`tools/block_draftd.py`), one
  process per lane. `build/sparkpipe_draftd` is the C replacement: one
  process per GPU, DFT3 and tap stream in C. It serves only the host replay
  drafter so far. The engine drafters (the K3.1 Pro and DSV4.1 DSparks and
  the Qwen3.8-27B DSpine, from the packs `tools/drafter_pack.py` cuts) and
  weightd on the hub come next; K3's DFlash2 drafter retires with its lane
  (#1910).
- weightd's held packs bind drafters on a device without unified memory
  through exported host memory (`SparkDeviceMemoryCreateHost`). The CUDA
  backend has it; nvrm's, a system-memory object exported through the NV0000
  path, is the runtime track's next item and builds on 64 KiB pages for
  objects from 4 GiB (#2084). Until then a held bind on nvrm is refused. A
  held pack is released only when weightd exits.
- The K3.1 Pro DSpark module (`modules/k31_dspark_draft_stage/`) drafts in
  5.1 ms at 100 context positions on the 5090: the block forward takes 3.5 ms
  and the heads 1.7 ms. The forward's weights (4.52 GB) take 2.53 ms to read
  at the card's 1.79 TB/s, so the forward runs at 1.4x its floor. Suspects:
  - the bandwidth of the 7-row GEMMs;
  - the query and value kernels: one 256-thread block per head, 96 blocks,
    bound by latency;
  - the norms, which run on 7 blocks.

  Device graphs do not close the gap. Capturing the forward and the heads gave
  byte-identical drafts at the same times (median forward 3.483 against 3.489
  ms, draft 5.141 against 5.144 ms), because the host queues a draft's ~100
  launches in 0.12 ms while the GPU works for 5 ms. With a busy thread
  on the draft server's core, both builds wait the same for the wake after the
  stream sync. The work is per-kernel time.
- Tree frames serve only where the stage maps keys per path: Solar Open 2
  on CUDA and Qwen3.8-27B on Metal. Kimi K3, DeepSeek V4.1 Flash, GLM 5.3 and
  A.X K2 need per-path key mapping in MLA and DSA selection; K-EXAONE 2.0,
  Gemma 4 and MiMo share the GQA kernels that take the mapping, but their
  stages lack the relocation and the capability
  (`docs/TREE_VERIFICATION_DESIGN.md`, phases P3 and P5).
- One draft model per lane. A second drafter on a lane waits for the
  agreement between two drafters on recorded streams, which bounds what its
  branches can add.
- A draft is asked when its frame is built, so the frame waits for the
  answer up to `wait_ms`. Asking one round ahead, while the previous frame
  runs, is not built.
- Speculation serves on every model in the README model table, whose
  adapters declare `SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATIVE_VERIFY`.
  Still to do:
  - verify frames for Motif 3 once it serves;
  - MiMo V2.6 speculates from the request's own context only: its 3-layer MTP
    head (F32 in the checkpoint) and the DFlash draft model it ships in
    `dflash/` are not packed or wired as drafters;
  - FP8 projections in verify frames above 16 rows run no faster than the
    16-row launches they replaced (0.97-1.10x, `tools/exact_dense_rows_bench.cu`):
    every 16-row block decodes the FP8 weights again, and that decode, not
    DRAM, bounds the kernel. bf16 projections run 2-3x faster and MXFP8
    1.1-2.3x. A skinny variant that decodes each weight tile once into shared
    memory for all row blocks of a frame, keeping the per-row sums, would help
    GLM 5.3 Full and A.X K2 long frames;
  - Ling 3.0 Flash's checkpoint carries one MTP layer (`model.layers.42`); the
    pack drops it, so Ling 3.0 verifies only context-lookup drafts;
  - graphs for verify frames that carry several sequences: the runner
    captures a graph for one row per sequence or for one sequence's verify
    frame (`StageRunnerGraphEligible` in `inference/runner/stage_runner.cu`),
    so shared verify frames run eager;
  - show that plain prompts with no matches lose no speed beyond noise on
    every model that speculates; every verify-capable stage now reproduces
    one-row decode bit for bit (`tests/test_gemma4_verify_frames.cu`,
    `tests/test_ling_verify_frames.cu`, `tests/test_glm52_verify_frames.cu`,
    `tests/test_hy4_verify_frames.cu`, `tests/test_qwen38_verify_frames.cu`,
    `tests/test_mimo26_verify_frames.cu`, and the K3 and DeepSeek V4.1 Flash
    tests), so speculative output is judged EXACT against output without
    speculation.

## Packaging and provenance

- Precision variants (README, Packs and Models; the Fleet List's "Choosing a
  precision"): only each model's default precision serves. Still to build:
  - one lane record, swap entry, chat-layer and LiteLLM name and Open WebUI
    entry per variant, first for the packs already on every node: GLM 5.3
    FP8, GLM 5.3 Flash FP8 and NVFP4, Qwen 3.8 27B FP8, Qwen 3.8 Flash NVFP4.
    Qwen 3.8 27B FP8 has them as `qwen3.8-27b-fp8`, with its own KV label,
    and its figures are measured
    (`qualification/qwen38_27b/fp8-variant-20261112/`): decode 23% faster,
    prefill 14% slower, 1.5 GiB a node less; NLL +0.28% [+0.13, +0.45];
    next-token accuracy 0.18 points lower on short contexts and 0.72 deep in
    a long one; ds4-eval 92 at 79 against 74, the whole difference in GPQA
    Diamond (23 against 18 of 25), with the same 92 answers token for token
    in three orders of the cases and a repeat. The owner decided on
    2026-11-12 that a
    variant is offered with its measured figures for the user to choose by,
    and refused only when it does not repeat itself
    (`docs/VARIANT_GATE.md`). The record is not deployed, and the Fleet
    List's row is the owner's to publish; the Fleet List's wording that a
    variant is measured and offered is PR 1930. Its hub drafter is not
    wired: the
    variant drafts from the request's own context only, and the drafter of
    `qwen3.8-27b` has not been measured on FP8 hidden states;
  - the shared quantizing packer (FP8 in 128-wide blocks, NVFP4 in 16-wide
    blocks with FP8 scales) for models with no publisher or community
    variant: K-EXAONE 2.0, Solar Open 2, Gemma 4, Ling 3.0, Laguna, Muse
    Glimmer and the 4-bit variants of GLM 5.3, Qwen 3.8 27B, A.X K2, HY4 and
    MiMo;
  - the families whose stages still hard-code their formats (Kimi K3,
    DeepSeek V4.1 Flash, HY4, MiMo, Gemma 4, Ling 3.0, Laguna, Solar Open 2,
    K-EXAONE 2.0, Muse Glimmer) moved onto the codec layer, one PR a family,
    and a dry-law check that no stage or packer names a format;
  - the Fleet List's per-variant speed, accuracy and cache capacity
    generated from the measurement's receipts instead of written by hand.
    The measurement itself exists (`tools/ab_api_score.py`,
    `docs/VARIANT_GATE.md`: paired NLL and distribution comparison, the
    depth comparison, ds4-eval 92 by family and over several runs). It asks
    one request a scored position; prompt log-probs from one prefill pass
    would score a corpus in the time of prefilling it;
  - an EXL3 codec on both backends, once a survey shows which models have
    good EXL3 builds;
  - Qwen 3.8 Max's FP8 default needs two fleets (the pipeline item under
    Placement beyond TP16).
- The GLM 5.3 Flash stage registers its expert arena with weightd under the
  FP8 checkpoint's revision (`WeightdRevision()` in
  `spark_glm53_flash_tp16_stage_model.h` returns `84c6a6aa…`) in the BF16
  build too, so the swap controller's warm has to name that revision for the
  BF16 lane (`tests/test_glm53_flash_warm_identity.py`). Take the revision
  from the build's `GLM53_FLASH_MODEL_REVISION`, as GLM 5.3 Full's stage
  does, and move the warm to `f12e0fe1…` in the same change.
- DeepSeek V4.1 Flash, the one dense lane, still reaches its pack and its
  engram shard through links under its lane root (`packs/rankN.spstage`,
  `packs/engram.spengram`, `packs/engram_tables.bin`) beside 16-byte
  zero-range manifests, against the rule that lanes name real weight files.
  On 2026-11-04 the release precheck found the pack links gone on all 16
  nodes; they were recreated so the release could ship. Because the pack sits
  in `packs/`, its digest is the lane's single `packs/pack.sha256` (residentd
  reads exactly one), a rule `lane.sh start` and `tools/release_packs.py`
  carry for this one lane. #1723 and #1736 name the real files and keep the
  zero-range manifests and the engram files in the pack directory, which
  removes the rule.
- Lanes below the precision the README promises (publisher precision whenever
  it fits one fleet). None of them has an accuracy-equivalence result, so none
  may stay below it:
  - Qwen 3.8 Max serves a vetted NVFP4 build because the vendor's FP8 experts
    (about 170 GB per rank) do not fit one fleet; it moves to FP8 once two
    fleets serve it as two pipeline stages.
  - Each switch is gated on next-token accuracy and NLL over natural text
    (coord `sprint-1102/nllkit`) against the lane it replaces, plus decode and
    prefill speed.
- License follow-ups (2026-10-18; the code is Apache-2.0 and NOTICE covers
  every third-party file kept in the tree):
  - The HY4 reference tools and module were first written against
    AngelSlim's hyv4 patch, which states no license. NOTICE now credits the
    MIT implementation llama.cpp merged at 49c0dc82 (src/models/hy-v4.cpp);
    a line-by-line check of the tools and module against it is open.
  - The serving obligations of each model license (K3's display and revenue
    conditions, the Qwen 3.8 licenses, OpenMDW for Laguna, the NVIDIA Open
    Model Agreement for NVIDIA checkpoints) are not yet written down in one
    place.
  - The ds4-eval fixtures keep GPQA questions in plain text, which GPQA's
    dataset card asks users not to publish; a decision on keeping only ids
    is open.
- Add the upstream implementation commit to stage-pack provenance at the next
  pack format revision.
- Publish one synchronized pack-environment manifest for Python, CUDA, and
  model conversion dependencies.
- Merge the TP16 packers' core (`tools/spark_named_pack.py`) into the common
  packer core the stage packers and `tools/k3_pack.py` use, move the
  rank-pack, checkpoint and finish code each `tools/*_tp16_pack.py` repeats
  onto it, and give all packers one CLI
  ([`docs/DRY_PACKBUILDER_PROPOSAL.md`](docs/DRY_PACKBUILDER_PROPOSAL.md)),
  each step gated on byte identity with the existing packs.

## Driver consolidation

- Every stage-runner model, K3 included, resets every runner slot and the KV
  binding on a client reset and refuses stale-generation submissions
  (`StageServingReset` and the `reset_generation` check in
  `inference/runner/stage_serving_adapter.c`), but no fleet run has proved it:
  run a client reconnect after a completed request, after which a request on
  the same slot matches a fresh-process run token for token.
- The stage runner is one driver per model and takes any row count up to its
  `max_input_row_count`, but it captures its per-row-count decode graphs (1 to
  16 rows, `STAGE_RUNNER_GRAPH_ROWS` in `inference/runner/stage_runner.cu`) on
  the first step of each row count, so the first request at a new batch width
  pays the capture. Prewarm them at load.

## Runtime completion

- Fleet agent restart order. `ensure_weightd` in `tools/fleet_node_agent.sh`
  starts a replacement weightd as soon as it finds none, while the node's
  residentd may still run. On the nvrm flavour the engine's mesh waits spin
  until their deadline once weightd is gone, and the new weightd's first
  GPU work then cannot switch them out: Xid 109
  ([`docs/NVRM_BACKEND.md`](docs/NVRM_BACKEND.md), compute exclusivity).
  Fix: when no weightd owns the node and a residentd runs, drain the roots
  (`drain_root`) and start weightd only after the last residentd exits; add
  the case to `tests/test_weightd_supervision.py`.
- nvrm system memory objects of 4 GiB or more in 2 MiB pages, mapped
  through the unified-memory external range, have no GPU mapping for the
  64 KiB at object offset 4 GiB - 64 KiB. A write there takes Xid 31
  (`FAULT_PTE`). This was found on GB10 with open module 580.178.04.
  - #2084 works around it: such objects take 64 KiB pages, which cost
    nothing measurable on GB10.
  - The cause is not known. Our calls pass 64-bit sizes, and the open
    paths read 64-bit clean; `docs/NVRM_BACKEND.md` names the files and
    lines.
  - Once the cause is found, 2 MiB pages can come back for large objects.
    `make SPARKPIPE_DEVICE=nvrm nvrm-large-transfers` checks 8, 10.5 and
    16 GiB.
- nvrm on a discrete GPU keeps each channel's fence in host memory. A plain
  launch's host acquire polls it across PCIe, so plain launches on the hub's
  RTX 5090 still leave 2.0 us between chained kernels, against CUDA's 1.0 to
  1.1 us (dependent launches: 0.70 us).
  - Moving the fence to BAR1-mapped video memory costs more than it saves
    today: `NvrmSlot` reads the fence on every launch, about 3 us through
    BAR1, and host submission of 136 launches rose from 79 to 484-565 us.
  - First read the fence only when the slot ring needs room, or keep a copy
    in host memory. Then move the acquire target to video memory and
    measure with `make nvrm-chain-gap`
    ([`docs/NVRM_BACKEND.md`](docs/NVRM_BACKEND.md), the hub's RTX 5090).
- nvrm drafters on the hub's RTX 5090 still take 19% (K3.1), 24% (Qwen
  DSpine) and 119% (DSV4.1) more time per proposal than CUDA once launch
  slots live in video memory, with identical drafts. The gap is per-kernel
  GPU time, which the empty-kernel chain does not show. Next to measure on
  these kernels: the code image (constant banks beyond bank 0 included) and
  local memory in video memory, one switch per use as for the slots.
- K3.1 drafter ingest on nvrm copies pageable host memory through the 8 MiB
  staging buffer, and each staged copy waits for its queue. On the hub's
  RTX 5090 the copies cost 604 us of host time per ingest call, against 9 us
  on CUDA. Stage without waiting for the queue, for example through a ring
  of staging chunks that the copy engine's semaphore releases.
- nvrm memory of 4 GiB or more in 2 GiB pieces of 2 MiB pages (branch
  `device/nvrm-large-pieces`, held, not landed). On GB10 it streams large
  buffers as fast as CUDA: 24 GiB at 236.8-237.4 GB/s against 226.5-227.6 on
  main and 236.5-240.2 on CUDA, and 51.5 GiB read-only at 239.4-240.7 against
  226.1-227.4 and 235.9-236.2. But it costs the Qwen3.8-27B BF16 TP1 decode
  about 1.7 points against CUDA, for a reason not found yet: nvrm against
  CUDA at p50 is +4.6 to +5.0% with pieces and +3.1 to +3.2% without, with
  identical outputs (spark1, 2026-11-22). It lands only once that cost is
  explained and gone.
- nvrm co-tenancy. Serving on nvrm needs compute exclusivity
  ([NVRM_BACKEND.md](docs/NVRM_BACKEND.md), "Compute exclusivity while
  serving"): another process's compute work beside a spinning mesh wait
  takes Xid 109 and faults the engine. If a GPU must ever be shared while
  serving, bound the SM waits and continue long ones on the host:
  - Every SM wait on a cross-device flag in `spark_tp_mesh_kernels.cuh`
    spins for at most 100 ms, so a context switch waits at most about
    100 ms plus a kernel tail.
  - A host semaphore acquire takes its payload from the push segment, and
    programs replay their segments, while the tags change every round. So
    each program gets one wait counter: a host release at its head resets
    it to 0, and wait site i is followed by an acquire of counter >= i
    (`ACQ_CIRC_GEQ`, `ACQUIRE_SWITCH_TSG_EN`, so the channel group yields
    while it waits). On the fast path the wait does `atomicMax(counter,i)`
    when its data is there.
  - A wait that reaches the bound writes its site and tag into a
    host-visible ring, leaves the error word clear and exits. A watcher
    thread in residentd polls the same tails from the CPU and raises the
    counter when they land. The deadline of seconds moves to the watcher,
    which raises the same mesh fault, and a cancel raises the counter so
    the guard kernels poison as today.
  - Cost: each wait site becomes a chain head instead of a latched
    dependent boundary, about 2.1-3.5 us against 0.5-0.6 us
    (`make SPARKPIPE_DEVICE=nvrm nvrm-step-chain`, 2026-11-22), or 2-3 us a
    wait site a step. A four-node DSV4.1 step has low hundreds of them, so
    the fast path would lose most of the 1% speed budget; exclusivity
    costs nothing.
- Device programs on Metal: the Metal backend refuses `SparkDeviceProgramRecord` with `SPARK_STATUS_UNSUPPORTED`
  and clears `SPARK_DEVICE_PROPERTY_PROGRAMS`, so callers launch eagerly there. The device-layer replay the host
  backend uses would serve Metal too, but it has not run on Metal hardware. To enable it: set the property again,
  return `SPARK_STATUS_OK` from the Metal `SparkDeviceBackendProgramBegin`, and pass `tests/test_device_contract.c`'s
  program sections on a Mac with Metal.
- `tools/tp_mesh_hardware_probe.cu --reduce-scatter` (sixteen ranks in one
  process, CPU-copy daemon) has faulted four times on GB10, on three hosts
  (lenovo7 twice, spark1, lenovo8), with Xid 31, an MMU `FAULT_PTE` on a
  `VIRT_WRITE` from `GPCCLIENT_T1`. The first three came while other processes
  on the node were running GPU work; the fourth (lenovo8, open module
  580.178.04, 2026-11-22 06:40:57Z, `GPCCLIENT_T1_7`) came with no other
  compute process on the GPU, so concurrent work is not needed. The cause is
  open.
  - Each fault address lay above a 4 GiB-aligned base, outside every probe
    allocation: `0xd0000` above it the first three times, `0xf5000` the fourth.
    The device buffers sit in 512 MiB chunks at base + 2, 2.5 and 3 GiB.
  - The recorded failing case, on spark1 and again on lenovo8, was the first
    tp=16 pipelined reduce-scatter (segment = staging capacity + 148), run
    eagerly right after a graph case.
  - Its only kernel with local memory is `SparkTpMeshHardwarePieceKernel`: an
    8-byte stack frame with 4 bytes of spill stores, at 128 registers under
    `__launch_bounds__(128,4)`.
  - With the GPU to itself, one process at a time, 63 runs were clean:
    - 10 of the probe as built;
    - 10 with the piece kernel at residency 3 (168 registers, no stack frame);
    - 10 with `cudaLimitStackSize` set explicitly to its default, 1024;
    - 5 × 20 iterations of a tp=2 then tp=16 pipelined pair;
    - 3 × 20 iterations of the failing graph-to-eager transition;
    - 10 beside a second process running 1 ms spin kernels;
    - 10 beside a second process allocating, filling and freeing 1 GiB in a
      loop.
  - Next: loop the whole test on spark1, every mode in order as the GPU gate
    runs it, to measure the rate; then test the piece kernel without a stack
    frame: summing the peers in batches of four keeps residency 4 at 110
    registers with the same summation order.
  - Until it is fixed, `tests/test_tp_mesh_hardware_probe.py` is parked: the
    GPU test gate leaves it out and names it on a `PARKED` line, and the test
    skips unless `SPARK_RUN_PARKED=1` asks for it. Run it only on request, on
    spark1.
- A submission that fails residentd's cache validation is retried until its
  deadline, and every attempt resets the session on all ranks: on 2026-10-14
  two GLM-5.3 Full requests with a 60 s and a 3 s deadline (failing on the
  deadline mismatch fixed in `cache/kv_page_cache.c`) caused about 2,950
  session resets on spark0, roughly 50 a second, until their deadlines ran out
  (`model_residentd session_reset ... abort=validation_failed`,
  `runtime/model_batch_engine.c`). A request without a deadline would retry
  for the engine's in-flight budget. Fail the request after a small number of
  validation failures of the same route, report the cause to the client, and
  prove it on one Spark with an injected validation failure: the request fails
  with its cause and the rank resets once.
- A client that hangs up mid-reply is cancelled and drained in the host tests
  (`test_model_api_text` client disconnect: four abandoned streams reach zero
  live requests within 10 s and the engine keeps serving); a release that a
  missing rank cannot take is bounded by the engine's in-flight budget, and
  that rank's slots are cleared by the session reset on its reconnect. Not yet
  fleet-proven: drop clients mid-stream under load on a GLM Full lane and see
  `live_requests` return to zero with every resident slot free.
- A failed residentd route whose driver cache abort also fails resets the
  rank's session: residentd drops the client and resets every lane before the
  next hello, and only a failed reset stops it so its unit restarts. An abort
  that finds the lanes already empty succeeds, and an abort answered BUSY is
  retried for 5 s. Still open: a per-slot driver reset, so one slot recovers
  without dropping the other live sequences on that rank.
- The stage runner returns a weightd lease failure (`NO_LANE`, `EVICT_DENIED`)
  from a non-resident expert lease (`StageRunnerExpertWeightsService` in
  `inference/runner/stage_runner.cu`) unmapped, and `StageServingSubmit` in
  `inference/runner/stage_serving_adapter.c` returns it as the submit status,
  which residentd's IPC cannot encode (`runtime/model_resident_ipc.c` refuses
  statuses above `UNSUPPORTED`). `SparkModelServingCompletionStatus` and
  `SparkModelServingCompletionStatusStateless` in
  `include/sparkpipe/spark_model_serving_adapter.h` are called only by tests.
  Recurrent lane state (KDA, GDN) advances layer by layer and is restored only
  after a prefix attach (`SparkStageKvBindingRecurrentRestore` in
  `runtime/stage_kv_binding.c`), so a retried frame would run on half-updated
  state. Map the failure in the adapter to `CAPACITY_EXCEEDED` for models with
  recurrent state, restore the lanes' recurrent state before a retried frame,
  then map it to `BUSY` for every model.
- Pipeline-parallel stages no longer wedge after a failure on another rank in
  the host tests: the hidden transport has a `cancel` operation (ABI 6), and
  residentd cancels a route's transfer when the route is abandoned, its client
  generation changed or its deadline expired. A route cancelled while waiting
  for input fails through the failed-route path, which aborts its committed
  cache transaction, so the session reset can run. The in-tree test transport
  has a peer mode (`SPARK_TEST_TRANSPORT_PEER_DIRECTORY`) in which a receive
  completes only after the peer sent, and `test_model_pipeline_client` proves
  the reconnect with it. Not yet fleet-proven: fail one stage of a K3
  TP4xPP4 lane mid-run and see the next stage log `ROUTE-TRANSPORT-CANCEL`
  and the lane serve again after the engine reconnects.
- Produce one immutable qualification bundle for a release candidate with
  `tools/qualification_bundle.py`: merged commit, release generation, package
  and driver hashes, all-rank identities, token stream, accuracy, performance,
  route counters and drained queue state. No release has one yet.
- Rank loss is reported but not fleet-proven: `/health` answers 503
  `degraded` with `connected_ranks` and `missing_rank` while a rank is gone or
  a failure is latched, a held request retries only within the engine's
  in-flight budget and fails naming the missing rank, and a latched failure
  stays until the rank session changes. Close it with a fleet run that stops
  one rank's residentd mid-run: `/health` turns degraded, held requests fail
  at their deadline, and new requests complete once the rank returns.

## Serving API

- Client setup (#1788), before launch:
  - The SparkPipe plugin for Claude Code, which setup installs, is not built. The site describes it.
    - `sparkpipe setup claude-code` writes the settings, the stream idle timeout and the MCP entry.
    - It has no plugin to install, and the MCP server it registers (`/mcp`, #1805) is not served yet.
  - The client release check is not scheduled. `tools/client_release_check.py` runs a scripted 3-turn session per tool and writes JSON. Nothing runs it daily against staging or shows its result on the status page.
  - Not yet run on the fleet: a 50-turn Claude Code task with `run` and `search_code` (H1); Codex and OpenCode sessions (H2, H4).
  - OpenCode's title and summary requests run at interactive priority, because OpenCode sends no request class.

- `text/tokenizer.c` knows split regexes only by exact string: the GLM
  digit-run pattern, the Qwen letter-and-mark pattern, the DeepSeek
  digit/ideograph sequence (V4.1 Flash, Hy4), the letter-class patterns (MiMo,
  Qwen3.8-27b nvfp4, Ling, the last with possessive quantifiers), laguna's
  leading newline-run split, muse-glimmer's cased letters and Motif's
  multi-word cased letters. Any other pre-tokenizer fails the load with an
  error naming the file. gemma4's
  `Replace` plus `Split " "` loads: the split is a no-op once the normalizer
  has replaced every space, but this has not been checked against gemma4's own
  file.
- Added tokens implement `lstrip` (Motif's whitespace-run tokens absorb the
  whitespace before them, as Hugging Face does). An added token with `rstrip`
  or `single_word` fails the load; no served model declares either. A
  metaspace model whose character has no vocabulary entry and no complete
  byte fallback fails the encode, where Hugging Face emits one `unk` per
  character or drops it; Gemma 4, the only metaspace model, has every byte
  token, so no served model reaches it.
- The tokenizer implements the `NFC` normalizer (Ling, Qwen3.8, MiMo) and
  the metaspace `Replace`. Any other normalizer (`Sequence`, `NFKC`,
  `Lowercase`, another `Replace`) fails the load with an error. Implement
  one when a model declares it.
- Sampled rows take a second, eager head pass after the step: the full-vocab
  BF16 head (`StageRunnerDistribution` in `inference/runner/stage_runner.cu`)
  instead of the certified FP8 head greedy rows use (`StageRunnerHeadRows`),
  outside the step's CUDA graph, because the certified screen prunes with
  un-noised bounds. Noise the screen bounds and capture the sampling pass in
  the step graph to lift both.
- Laguna returned no reasoning with reasoning on (release qualifications of
  `e05394f94` and `1d89e0377`, 2026-10-14); find out why it does not
  reason when asked. GLM-5.3 Full, GLM-5.3 Flash, Muse Glimmer and Qwen 3.8
  Max have no reasoning-off switch in their templates: the chat layer
  refuses `reasoning_effort: minimal` for them with a 400 naming the efforts
  they take, and `/v1/models` lists every model's `reasoning_efforts`.
- The device KV pool grows on demand into what the resident model leaves
  of the node ([`docs/LANES.md`](docs/LANES.md),
  [`docs/WEIGHTD_DESIGN.md`](docs/WEIGHTD_DESIGN.md#kv-pools-and-the-shared-budget)),
  in code and host tests only. Close it on the fleet: for glm-5.3-flash,
  glm-5.3, deepseek-v4.1-flash, kimi-k3, qwen3.8-27b and gemma-4-31b, fill
  KV with long prompts until the pool stops growing, record `/health`
  `kv_capacity_tokens` and the minimum `MemAvailable` over the 16 nodes
  (above the margin, no earlyoom kill), and see `release_compare` EXACT 6/6
  against main. The renderer's projections (`kv_physical_page_capacity`
  times the KV block) are 86.3M tokens for GLM-5.3 Flash, 9.6M for GLM-5.3,
  354M for DeepSeek V4.1 Flash, 7.8M for K3, 24.6M for Qwen 3.8 27B and 1.8M
  for Gemma 4 31B; none is measured.
- The batch scheduler admits against an engine's maximum device pages (what
  the model could hold alone on the node), not its pool's live capacity, and
  the rendered physical capacity takes the model's `node_memory_bytes` from
  `tools/stage_lane.py` as its footprint. Two engines on one node can so be
  promised more pages together than the node holds; their pools then stall
  and evict instead of growing. Close it by sending each rank's live pool
  capacity to the scheduler and admitting against the smallest rank's,
  proven by two co-resident engines filling KV with no `KV-PARK-FAILED`.
- Every device KV page is a logical page, so a lane's host page tables
  (page cache, arena, store index) now scale with the node budget's pages,
  up to 2.86M pages for Ling 3.0 Flash, instead of with
  `sequences * kv_pages`. Measure that host memory on the fleet, and allocate
  those tables as the pool grows if it matters.
- KV on disk still has per-lane maxima: `kv_backing_bytes` and
  `kv_snapshot_bytes` in every record (2.45 TB over 19 lanes) and the
  512 GiB `kv_partition_reserve_bytes` free-space floor. Owner decision
  (2026-11-02): one node-wide 500 GB quota for the node's own KV (backing and
  snapshots), shared by every lane, oldest first under the retention rule;
  the pair partner's 500 GB mirror stays with the working-state code and is
  not counted. Close it by replacing the three settings with that quota in
  `cache/kv_page_store.c`, `cache/kv_snapshot.c` and the lane records, proven
  by two lanes on one node whose combined KV stays under 500 GB while each
  evicts its oldest files.
- A public API key that asks for a public model that is not loaded starts
  the swap, as any caller does. One key that alternates two models keeps the
  fleet swapping and pushes the owner's model out after each reply. No key
  has a concurrency cap, and nothing limits how often a key may
  start a swap. Which public requests may swap the fleet is an owner
  decision (serve only the loaded model to keys, or a lower activation
  priority and a per-key swap rate).
- Repositories and context packs (#1800) are code and host tests only
  (`tests/test_context_packs.py`). `deployment/hub/chat_frontend.json` has
  no `repositories` section yet, so the hub serves no `/v1/repos`, `/git/`
  or `/v1/packs`. Close it by adding the section with a directory on the
  hub's local NVMe under `/srv/workspace`. Then run Gate D: the Customer Zero
  task list with and without a 300K-token pack on K3, with turns, tokens read
  through tools, wall time and decode speed in `PERFORMANCE_STATUS.md`. On
  the same run, measure that a refresh after a one-file push prefills only
  from the 16,384-token checkpoint before that file (`resume_tokens` 16384
  in K3's model entry).
- Pack warm-ups are one-token completions, as chat memory's are, until E5's
  `commit_only` lands; `Frontend.warm_prefix` is the seam it replaces.
- Templates render tool declarations ahead of the messages, so a pack's
  stored prefix is shared only by requests with the same tool set. Warm-ups
  cover the last four tool sets seen on the pack, and the first session with
  a new tool set prefills the pack once. Putting the pack ahead of the tool
  block needs a per-template slot; that is the rest of C9's template mapping.
  A template that refuses a second system turn answers such a pack request
  with 400 `invalid_messages`.
- `POST /v1/tokenize` ignores the pack of a `<model>+<pack>` name;
  `count_tokens` includes it.
- Still to build for #1800:
  - the tree-sitter and semantic indexes (P3);
  - pack trees and resume-boundary padding (P10);
  - `+auto` (P12);
  - session evidence (C12);
  - the `pack.warm` notice as a webhook, which today is only a log line;
  - `/` in pack names at the gateway;
  - repository quotas (#1798).
- Repositories and packs are deleted by the chat layer's wipe mark, like
  the replay store. `tools/working_state_scan.py` is on the
  unmerged #1692. When it lands, add the repository areas to the scan as a
  storage place (`.last-use` per area), and follow its separate
  `storage_wiped` rule for `repos/`.
- `cache_creation_input_tokens` is 0 on Messages: `sparkpipe_model_api`
  reports the prompt length and the matched prefix, not the prompt tokens
  the engine commits (`cache_published_token_count` in
  `runtime/model_batch_engine.c`, which on a recurrent model is reusable
  only at its checkpoints). Close it by carrying the committed, reusable
  count in the batch engine's event and the engine's usage, proven by a
  turn whose next turn's cached count equals what the first reported as
  created.
- Claude Code 2.1.308's stream watchdog counts a `ping` for only 30
  heartbeats in a row, then aborts 300 s later, so a cold prefill longer
  than about 10 minutes fails unless `sparkpipe setup claude-code` sets
  `CLAUDE_STREAM_IDLE_TIMEOUT_MS` (§3.3 of `docs/FLEET_API.md`). Prove it
  on Fleet 1 with a 10-minute prefill from a real Claude Code, streamed and
  not, and Codex's with `stream_idle_timeout_ms` 600000.
- The Messages and Responses WebSocket and HTTP paths are tested against
  recorded client shapes and a scripted engine only. Fleet-only: a 150K
  turn after a 2-hour pause, 100 recorded `count_tokens` against the
  engine, and WebSocket against HTTP turn times on Fleet 1 from the
  `turn_ms` records.
- The WebSocket reads one `response.create` at a time, so a second one
  waits for the turn before it, and a client that hangs up mid-prefill is
  noticed at the next 10-second keep-alive. `generate: false` keeps the
  input on the connection but does not prefill it into the engine.
- `GET /v1/responses/{id}/input_items` and `POST /v1/responses/{id}/cancel`
  are not served; nothing runs in the background to cancel.

## Fleet-hours

Of the fleet-hours product in `README.md`, the tree has the terms (`site/terms/`, published by `tools/site_terms.py`), the Fleet List, the privacy policy, the price and rate table `site/pricing.js`, the checkout and account pages `site/buy.html`, `site/account.html` and `site/market.html`, the payment service `tools/sparkpipe_pay.py` (`docs/PAYMENTS.md`) and the market `tools/sparkpipe_market.py` (`docs/FLEET_BOOKINGS.md`). They open email accounts, record the acceptance of the Customer Agreement, take card, stablecoin and SWIFT payments, issue HC in a hash-chained ledger, book Hours, Weeks and the waitlist, and email receipts.

- **Measure gateway_capacity on the VPS and set it.** The gateway now refuses to start without `SPARKPIPE_GATEWAY_CAPACITY`, and neither `/etc/sparkpipe-pay/env` nor the sandbox's env has it yet. Measure it with `tools/gateway_capacity_check.py` against the sandbox on the VPS (`docs/PAYMENTS.md`, before the systemctl commands) and set both files before this release is deployed, or the live gateway stops at its next restart. Until it is measured, holders' share of the gateway (`docs/FLEET_API.md` §17) is only as good as the number written there.

- **Accounts.** Email accounts signed in to with 6-digit codes and a 30-day session cookie; acceptance of the Customer Agreement is a box recorded with the texts' SHA-256 hashes, the time, IP address and browser. Still missing: business details beyond the company name and automatic sanctions screening; the business check (company documents, owners of 25% or more) with its 720-hour holding limit, kept by hand in `approved.json`; recovery email addresses; changing the account email.
- **Payments.** USDC and USDT through CoinPayments are built (`docs/PAYMENTS.md`). Still missing: refunds of VAT that was not owed, and VAT invoices: tax invoices for Korean businesses and zero-rating evidence for wires. The business check list (`approved.json`) and the signed agreements (`agreements.json`) on the VPS are kept by hand.
- **Ledger.** The payment service's `ledger.jsonl` chains every order, invoice, payment and issue of hours. Still missing: reservations, displacement, credits and consumption in it, a published daily root and per-customer proofs. Until consumption is recorded, the 168- and 720-hour holding limits count every unexpired hour issued. Balances must come only from replaying it.
- **Reservations.** One writer, the per-fleet calendar and its API, the 7-day hourly horizon, displacement of hourly hours more than 6 hours ahead with an email, consumption and expiry.
- **Fleet access.** Access tokens scoped to an account's reserved hours, the gate in front of the fleet that admits only the current hour's customer, the customer-facing API (sparkpipe.ai has no API today), and loading the reserved model before the hour starts.
- **`availability.txt`.** Generated from the calendar and fleet state every 30 seconds.
- **Credits.** Automatic credits for downtime over 15 minutes and for performance below the threshold, from the fleet's own records.
- **Won payments.** Electronic tax invoices (세금계산서) issued for each won order, matching of incoming bank transfers to orders, and won amounts in the ledger beside the hours they buy.
- **Korean site.** The checkout and account pages (`site/buy.html`, `account.html`, `market.html`) are English only. The Korean address list behind the language redirect (`tools/site_kr_networks.py`, `docs/LITELLM_FRONTEND.md`) is rebuilt by hand; APNIC changes it daily, so it needs a monthly refresh job.
- **ESTIMATED values on sparkpipe.ai.** The site shows projections marked ESTIMATED (the home page Speed and Roadmap sections, `fleets.html#estimates`). Each is replaced by a fleet measurement, with its receipt in `PERFORMANCE_STATUS.md`:
  - prefill accelerators: boxes of four RTX 5080 cards (PCIe reduce inside a box, 100 Gb/s per box over the 32-port 400 Gb/s switch) prefilling a 128K-token prompt, with 4 / 8 boxes: Kimi K3 37 / 18 s, Qwen 3.8 Max 4-bit 35 / 17 s, K-EXAONE 2.0 35 / 18 s, A.X K2 16 / 8 s; a 1M-token Kimi K3 prompt in about 17 / 9 minutes. Assumes weights streamed once per prompt at 85% of 50 / 100 GB/s, cards at 40% of dense peak (FP8 450, BF16 225 TFLOPS) including attention, and short prompts kept on the fleet. Needs the boxes, the switch and an accelerator prefill path;
  - decode estimates take a token's time as each node's share of the weights at the measured 245 GB/s plus 0.44 ms per layer, the fixed cost Kimi K3 measures (GLM 5.3 measures 0.31 ms). Fleet 1: K-EXAONE 2.0 19 tok/s, A.X K2 28. Lowering the per-layer cost raises every figure, and the site follows each measurement;
  - Qwen 3.8 Max's 4-bit build serves at 10.4 tok/s on Fleet 1, which the per-layer model does not explain;
  - speculation at 1.5 times plain decode on agent coding turns, as measured on short edits; tree drafts carry no estimate until they are built and measured;
  - each candidate model also needs a driver, qualification and a license check: K-EXAONE 2.0, A.X K2 and Solar Open 2 (see Korean models), Nemotron 3 Ultra, Inkling (BF16 across two fleets, or an FP8 build that passes the accuracy A/B) and Muse Spark Open (gated license under review). Nemotron 3 Ultra and Muse Spark Open get site estimates once their layer counts and formats are checked against the per-layer model.
- **LiteLLM door limits.** LiteLLM consumes a request's `priority` for its own scheduler and does not forward it, so the batch engine's priorities do not cross the door. The LAN door on port 4000 has no accounts, keys, quotas or spend logs.

## SparkPipe Chat

- **AI label on downloaded chats.** Copied replies end with the bilingual AI label (`ui.watermark`); chats downloaded as files carry none, and Open WebUI v0.12.0 has no setting for it.
- **Notice before sign-up.** Open WebUI's sign-up page cannot show text. The AI and privacy notice appears on the waiting screen right after sign-up, before the account is approved or used.
- **Field search.** None of README's field search exists. Each field is an Open WebUI tool beside `tools/serving/open_webui/tools/github.py`, shown as a checkbox and attached per chat, and every answer cites the documents it used. Sources to evaluate first: Korean statutes and court decisions (the national law information center's open API), EU law (EUR-Lex), US federal law (eCFR and the Federal Register), medicine (PubMed), Korean company filings (Open DART) and patents (KIPRIS). A tool whose source is abroad sends the query out of Korea and must say so before the user ticks it.
- **Memory switch state.** The toolbar shows the memory setting it last sent from this browser; a `/memory` typed by hand or sent from another device is not reflected. A chat-layer endpoint that reports a chat's memory settings would let the toolbar read the real state.
- **Local mode needs an account.** Local mode reaches the models through the user's Open WebUI session; access by API key without an account is #1549.
- **Tunnel port 18080.** `sparkpipe-ai-door` forwards VPS 127.0.0.1:18080 to the hub's port 4001, where nothing listens, and the VPS key may listen on 18080. Removing both is an SSH change for the owner.

## Production qualification

- Fold the engine-evidence checks of the closed end-to-end suite (#1491) into the release qualification: assert `cached_prompt_tokens`, `stale_prefix_recomputes`, `status` and `finish_reason` from each request's `request_measurements` line, so prefix sharing, KV restore and park/resume pass only on engine evidence.
- `scripts/release_rollout.sh` captures the old and the new build through the
  live prefix cache, so a capture can be served from KV another build wrote:
  in the 2026-10-25 release most old captures read their long prompts from
  cache entries of earlier builds. Clear the model's cached state on every
  node before each capture and fail the comparison unless every capture
  reports `cached_tokens` 0.
- `tools/sparkpipe_weightd_vmm_verify.sh` prints `SKIP` and exits 0 when CUDA
  or a GPU is missing, so a receipt run on the wrong host reads as a pass.
  Make both cases exit nonzero with the named reason.
- Repeat accepted transport and model measurements from clean merged `main`,
  rebuild the exact release on Spark hardware, and retain all receipts.
- Close exact-checkpoint numerical parity and end-to-end service gates for each
  model before reporting it production-ready.
- The GLM 5.3 Full and Flash weight warms in `deployment/hub/model_swap.json`
  are written by hand with the checkpoint revision as a literal, not rendered
  from the lane records like A.X K2's (`expert_warm` in `tools/stage_lane.py`),
  and `tests/test_lane_records.py` compares only the keys a record renders,
  so they escape it. Without the warm a GLM lane runs on expert leases with
  no CUDA graphs until one prefill touches every expert: 4.4 against 28
  tok/s B1 for GLM 5.3 Full in the 2026-11-04 gates, whose controller config
  has no warm. Render both from the records with the revision their adapter
  builds use, and give gate controller configs the same warms.
- The BF16 GLM 5.3 Full and Flash paths are compared only with the FP8 lanes
  (Full: 2,190 positions, +0.0068 ± 0.0049 nats, KL 0.042), and BF16 did not
  score better there. Check a few layers of each BF16 stage against
  `tools/glm52_transformers_stage_reference.py` on the BF16 checkpoint.
- Hy4 runs on the common runner (`modules/hy4_tp16_resident_decode_stage`,
  `model-families/hy4/source/hy4_stage.cuh`) and serves as `hy4-preview`, but
  it is not checked against a reference. The one teacher-forced run of
  `tools/hy4_reference.py` (2026-10-11, before the epsilon fix `c723234a3` and
  the round-to-nearest-even mesh sum) agreed on 426 of 433 served tokens, with
  six hard disagreements beyond near ties (story, translate, science,
  long_recall), and its report is not in the tree. Rerun the reference on the
  current build, explain or fix every hard disagreement, and pin the passing
  report under `qualification/hy4/`.

## Fleet and queue tooling

Found while verifying [`datacenter:operations/FLEET_RELEASE_RUNBOOK.md`](https://github.com/sparkpipe/datacenter/blob/main/operations/FLEET_RELEASE_RUNBOOK.md)
and the multidev docs on 2026-09-28. Line numbers are in
`tools/fleet_node_agent.sh` unless another file is named.

- `sparkpipe-hub-route.service` stays
  a runtime step, but only `datacenter:operations/FLEET_RELEASE_RUNBOOK.md` (section 1)
  describes it: `datacenter:operations/INCIDENT_RECOVERY_PLAYBOOK.md` does not list it and
  `tools/fleet_post_reboot.sh` does not check the route.
- `tools/devcycle/lane_assignments.json` and `lane_budget_calc.py` still
  assume 8 developer lanes; the mesh has 4, and the lane records use 0 to 2.
  Replace both with the lane allocator of lane B04 (TD287/TD288).
- weightd sizes a KV pool against `MemAvailable` with a fixed 2.5 GiB of
  runtime headroom, but a rank's state budget is populated only as waves touch
  it: GLM 5.3's rank holds 9.75 GiB of GPU memory when idle and about 3 GiB
  more under its first long prompt, which left 0.8 GiB above `earlyoom`'s 2%
  before 2026-11-13 and nothing once the mesh region grew (IPC ABI 15). The
  mesh went back to its old size under ABI 16 and is 256 MiB larger from ABI
  17 (four slots a rank), so about 0.55 GiB remains; the sizing is still a guess. A rank
  should tell weightd its state budget, or touch it before the KV pool
  attaches.
- Every mesh band is pinned at daemon start. Registering a lane's bands when
  the lane is reserved would let the lane count follow the records again.
- Awaiting fleet proof (lane `lanes/direct-pack-paths`): lanes name their
  weight files directly (docs/LANES.md, Weight files). `stage_lane.sh` and
  `k3_lane.sh` setup no longer link packs, refuse a missing or linked weight
  file and delete every link under the lane root; `lane_run_log.sh` no longer
  links `residentd.log`; the swap entries' warm commands read the pack from
  `config/adapter.json`; `tools/lane_pack_files.py` lists every lane's files;
  `lane_config.py audit` reports each link. Fleet step before the gate:
  DeepSeek V4.1 Flash's pack directory
  `~/sparkdata/dsv41flash-1017.mxfp4.tp16.xs/packs` does not yet hold what
  the engine opens beside the pack. The hub's source copy of
  `rank<r>.spstage.experts` is a 61,440-group slice manifest (2,949,136
  bytes; the node copies were placed from it), while the engine attaches the
  pack whole and refuses anything but a zero-range manifest; the engram shard
  (`engram/engram.rank<r>.spengram`), its digest and `engram_tables.bin` sit in
  `~/sparkdata/dsv41flash-1017.mxfp4.tp16`. Until the directory is
  completed, setup refuses that lane and names the first missing file. Proof:
  setup of every lane, `release_compare` EXACT on every model against the
  linked layout, `find ~/stage-lanes ~/k3-lanes -type l` empty on all 16,
  and an audit with no `LINK` line.
- Awaiting the owner's first prune (lane `tools/node-pack-prune`):
  `tools/node_pack_prune.py` lists every file under a node's `sparkdata`
  that no lane record, swap command, live config, agent root or keep-list
  entry (`deployment/sparkdata_keep.json`) uses, and `--delete` removes them
  on the owner's order, refusing open and recently modified entries and
  every entry on a node that lacks a file a record names. The lead's
  2026-11-02 dry run (`prune_packs.sh`) found 643 to 725 GB per node. Until
  the DeepSeek V4.1 Flash pack directory step of `lanes/direct-pack-paths`
  runs, every node lacks the engram files the record names, so the tool
  reports them `MISSING` and deletes nothing there; the engram shards still
  sit in `dsv41flash-1017.mxfp4.tp16` and would otherwise look unused. The
  open-file check sees only the processes of the user that runs it, and
  the nodes' `~/KEEP` files are not read: the repository's keep list
  replaces them.
- Awaiting fleet proof (lane `lanes/no-weight-links-2`): no tool links a
  weight file or a configuration (`tests/test_no_weight_links.py` holds the
  tree to it; the only link sites left are the CUDA toolkit alias in
  `tools/install_cuda13_compile_only_debian13.sh`, the systemd mask in
  `tools/devcycle/ds4_spark_brickproof.py` and the source checkout of the
  archived release replay `tools/replay_shared_serving_release.py`, whose
  archived `stage-assets.sh` reads it). Deployments name each rank's own
  `config/stage_<RR>.json`; `fleet_node_agent.sh`, `fleet_serve.sh` and
  `lag_t1_launch.sh` refuse a rank whose node names anything else or a
  linked file, and delete an older `config/stage.json` link before a
  start; `fleet_serve.sh` now sees a refused start (the check and the run
  log guard ran in the background before). The A/B `root-check` refuses any link
  under an arm root and a pack named any other way. The dead DSV4 dev cycle
  (`tools/devcycle.sh`, `bbench.sh`), the GLM 5.2 `r3flash_exact_cell.sh`
  and the one-off `glm5_next_pack_swap.sh` are gone. Fleet step before the
  new agent ships: every agent-managed or `fleet_serve` root's
  `model_resident.json` must name `config/stage_<RR>.json` per rank (the
  agent holds the root in `blocked-config` otherwise); the A/B window
  scripts must render absolute pack paths and copy `packs/<pack>.sha256`.
- The Ceph canary (`tools/hub/ceph_canary.py`) only records problems on the
  hub. They reach a person only while a session runs its `watch` command
  from the workstation. Nothing sends mail or a push on its own, and the
  hub's own outage shows only as the watcher's stale-state exit.

## Hardware independence

- Rented nodes carry no NVIDIA user-space software: the engine, weightd and
  the mesh run on a device backend over the open kernel module, on a node
  image without NVIDIA's user-space packages.
  [`tools/hosted_dependency_audit.py`](tools/hosted_dependency_audit.py)
  ([`docs/HOSTED_DEPENDENCY_AUDIT.md`](docs/HOSTED_DEPENDENCY_AUDIT.md)) is
  the gate for release roots, node images and running nodes.
  `make hosted-release-gate` and `HOSTED=1 scripts/release_build.sh` refuse
  a release root with any finding outside
  [`tools/hosted_release_debt.json`](tools/hosted_release_debt.json), which
  may only shrink and is empty, and the kit's `--deploy` run refuses a root
  that mixes device backends. A hosted root ships the nvrm builds of
  `sparkpipe_weightd`, `weightd_warm`, `weightdctl`,
  `sparkpipe_model_residentd`, the RDMA transport and every serving adapter
  under their usual paths, with the nvrm device library and the tensor map
  build image the adapters' TMA maps need, and no CUDA library. The hub's
  API also loads an adapter for its descriptor, so the hub ships them too.

  `sparkpipe_model_api`, `sparkpipe_tokenize_prompt`,
  `sparkpipe_model_batch`, `weightd_receipt` and the node agent link no CUDA
  library: the global `LDFLAGS` no longer add `-lcuda`. Still to build:
  - that device backend;
  - a build flavour that links neither library;
  - weightd on nvrm on a node. weightd's memory goes through the device layer
    ([`docs/DEVICE_SHARED_MEMORY.md`](docs/DEVICE_SHARED_MEMORY.md)), and
    the RDMA transport links the flavour's device library instead of the
    driver.
    - `make SPARKPIPE_DEVICE=nvrm nvrm-weightd` builds weightd's three
      programs with no CUDA library. They have not run on a GPU yet.
    - The nvrm flavour builds residentd, the transport and every adapter.
      Every adapter's model kernel image loads on nvrm, but the stage
      runner's still calls device `printf`, which only the CUDA driver
      provides, and the stage runner's graph capture has no nvrm equivalent
      yet, so no adapter serves on nvrm.
- The node image ([`docs/HOSTED_NODE_IMAGE.md`](docs/HOSTED_NODE_IMAGE.md))
  builds and passes the audit, but no node boots it yet. Still to build:
  - a disk install that has run on a node:
    [`install_disk.sh`](tools/hosted_image/install_disk.sh) installs onto a
    node's disk and keeps `/home`. Its dry run, `make hosted-disk-dryrun`,
    passes on a partitioned disk-image file: install, rollback, the refusal
    while a set-aside directory exists, a second install and the audit gate.
    It has not yet installed onto a node's disk, and no disk it installed
    has booted. It carries the node's `/var/lib/tailscale`, so a reimaged
    node rejoins the tailnet as itself; the dry run checks the copy;
  - a new node's first tailnet login:
    [`tools/tailscale_join.sh`](tools/tailscale_join.sh)
    ([`docs/TAILSCALE_JOIN.md`](docs/TAILSCALE_JOIN.md)) logs a node in
    from an auth-key file with no browser. It has run only against fake
    commands. It needs the tailnet's tag and a reusable, pre-approved key or
    an OAuth client before it can run on a node;
  - proving it on a spare Spark and on a four-node group against the
    factory OS.

  These node and hub functions call `nvidia-smi` or DGX OS tools, which the
  image does not carry, and need replacements:
  - the hub's GPU clock cap (`nvidia-smi -lgc`) and the post-reboot clock
    check;
  - the baseline audit's GPU check;
  - the node telemetry monitor;
  - the queue's GPU process listing;
  - GPU persistence (the factory OS runs `nvidia-persistenced`);
  - `mlnx_qos`, which sets RoCE trust, PFC and buffers in
    `sparkpipe-roce-qos`, the rail 2 fabric script and the agent's mesh
    check.
- The device API (`include/sparkpipe/spark_device.h`, `runtime/device/`)
  has buffers in the five spaces, register and map_file, queues, events and
  kernel launch, with host, CUDA and Metal backends built as one shared
  library each. The contract tests, the Metal stage runner and the common
  serving path use it: the stage serving adapter, the KV binding and its
  copy-on-write copier allocate, copy and wait only through it, and the CUDA
  stage runner adopts its execution stream as a device queue.
  Production modules call the CUDA runtime directly and own their streams,
  graphs and allocations; move them behind the device layer so a module
  target can be `host.*`, `metal.*` or `rocm.*`. The CUDA backend then needs
  kernel launch (it refuses kernel libraries today) and graph capture and
  replay.
- The nvrm backend (`runtime/device/nvrm/`,
  [`docs/NVRM_BACKEND.md`](docs/NVRM_BACKEND.md)) has its generated headers
  from the pinned open kernel module releases (580.178.04 for the Sparks,
  595.84 for the hub's RTX 5090) and open-gpu-doc, the
  `SPARKPIPE_DEVICE=cuda|nvrm` build flavour, a cubin parser and a QMD
  version 5 packer tested on release-built kernels, device open, memory
  and kernel launch below the backend entries, and backend entries for
  initialization, every memory space, registered, file-backed and
  pageable memory, copy-engine copies and fills, queues (one GPFIFO ring
  each, compute and copy ordered on a 64-bit timeline), events, waits
  between queues, host callbacks and timing; the device contract passes on
  GB10 and memory bandwidth is at par with `cudaMalloc`. The barrier count a kernel needs is
  not read from its cubin yet (the packer takes it as an input). Kernel libraries (cubins with PTX parameter
  manifests) load and launch through the device layer with the parameter
  block as constants. Missing: the kernel registration entry points and
  the hosted LM_LAUNCH template that map nvcc's host stubs to those
  kernels; command lists replacing graphs; memory shared with weightd;
  TMA descriptors; fault reports (a hung queue is waited on forever).
  Host-backed memory registers 4 KiB pages and reads 18% slower than
  device memory. On the hub's RTX 5090 the backend runs the whole GPU gate
  with device-private and shared memory in video memory, and host-pinned
  and shared-coherent memory in write-back system memory with 2 MiB pages
  from 2 MiB up, which the copy engine fills from video memory at
  42.4 GB/s against 22.7 GB/s for host memory in 4 KiB pages (the link's
  floor is 63.0 GB/s). That kind has three costs:
  - The module maps its memory into the process with every 4 KiB page
    present but clean (`vm_insert_page` when the process maps it), so the
    CPU sets a page's dirty bit on the first store to it: about 0.24 us a
    page, with no page fault (`ru_minflt` does not move). A fresh buffer's
    first CPU pass therefore writes at about half speed (`memcpy` 11.5
    against 21.5 GB/s in 2 MiB pages, 7.5 against 18.4 in 4 KiB pages;
    `pread` into it 7.1 against 11.1), and later passes at full speed.
    Every kind the module maps for the CPU pays this whatever its page
    size or caching. Host memory does not, because the module pins it with
    write faults, which leave each page dirty; anonymous shared memory
    populated by reads pays the same. One store to each page (16 ms for
    256 MiB) moves the cost but does not remove it.
  - Allocations under 2 MiB keep 4 KiB pages. A drafter step's transfers
    (up to 16 rows of taps, 819,200 bytes) time as before; from 2 MiB
    pages the 16-row upload would take 20.7 us instead of 25.0.
  - Each allocation keeps a descriptor of the control device open for its
    CPU mapping, and the module allocates the memory without charging the
    process's memory cgroup, so a lane's memory limit does not count its
    host-pinned or shared-coherent buffers on a discrete GPU.
  Production modules call the CUDA runtime directly
  (above), so even a complete backend serves nothing until they move
  behind the device layer or a GPU API of our own.
- nvrm stream priorities. The nvrm GPU front reports one stream priority:
  `SparkGpuDeviceGetStreamPriorityRange` answers 0 to 0, as CUDA does for a
  context without priorities, and refuses any other priority. So the
  residentd's execution stream and the stage runner's lanes run at the
  priority of every other stream. Every queue's compute channel sits in one
  channel group, which the GPU schedules as a whole.
  - Real priorities would give the prioritized queues a channel group of
    their own at a higher interleave level and timeslice, through the open
    module's channel-group controls in `ctrl/ctrla06c.h` (open-gpu-kernel-modules
    580.178.04): `NVA06C_CTRL_CMD_SET_INTERLEAVE_LEVEL` (`NVA06C_CTRL_INTERLEAVE_LEVEL_LOW`,
    `_MEDIUM`, `_HIGH`) and `NVA06C_CTRL_CMD_SET_TIMESLICE` (`timesliceUs`).
  - Whether work in two channel groups still overlaps on the compute engine,
    or the groups take turns, is not known; the measurement must show it.
  - Proof: at M8, decode step time on nvrm under mixed prefill and decode,
    with the decode queues in a group of their own against today's single
    group. If priority matters there, it becomes an M8 item.
- The stage-runner model interface
  (`include/sparkpipe/spark_stage_runner_model.h`) still passes queues and
  device addresses type-erased: `void *stream` in `step`, `recurrent_copy`,
  `reset_slot` and `sideband`, and raw pointers in `SparkStageRunnerStep` and
  `SparkStageRunnerKv`. The Metal model reads them as a `SparkDeviceQueue *`
  and device addresses. Convert them to `SparkDeviceQueue *` and
  `SparkDeviceAddress` in one ABI change with every consumer.
- The stage-runner API (`include/sparkpipe/spark_stage_runner.h`) still
  carries a CUDA stream type-erased: `SparkStageRunnerConfiguration.execution_stream`,
  which the stage serving adapter forwards from residentd. A device runner
  runs on its own queue and has no use for it. Pass `SparkDeviceQueue *`
  there in the same ABI change. `SparkStageRunnerRecurrentCopy` already
  takes the runner's queue.
- The KV binding's weightd pool path calls weightd's CUDA VMM client
  (`runtime/spark_weightd_kv_pool.c`). The Metal serving adapter links
  `runtime/spark_weightd_absent.c` instead, whose calls answer
  `SPARK_STATUS_UNSUPPORTED`; `sparkpipe_model_residentd` and
  `sparkpipe_model_api` on Darwin still compile weightd and the module
  common against the CUDA stub (`PENDING_BUILD` in
  `tests/test_device_neutral.py`). A runner that maps its own pack gets a
  fixed pool, one device buffer: no shared prefix window between engines,
  no reattach across a restart (the snapshot store still restores prefixes)
  and no resizing against the node budget. Moving KV pool sizing onto the
  device layer (the `make_resident`/`evict` bullet below) gives both sources
  one sizing path.
- The Metal kernels (`inference/kernels/metal/`) implement the operations of
  the CUDA kernels (`inference/kernels/`) a second time, in Metal. The
  formulas they share are moving into `inference/kernels/kernel_math.cuh`
  ([`docs/METAL_BACKEND.md`](docs/METAL_BACKEND.md#shared-kernel-math)):
  bf16 conversion, sigmoid and SiLU (29 CUDA copies), softplus with the
  gated-delta decay, the head-gate softplus, the tanh GeLU, the softcap,
  the RMS scale, the residual add before a norm (`SparkMathResidualSum`),
  the gain after a rounded norm (`SparkMathNormGainRounded`),
  the rotary rotation, the KDA layers' bounded decay
  (`SparkMathBoundedDecay`) and the clamped GLU (`SparkMathClampedGlu`,
  `LmSiluMulLimitKernel`) are there. Still a copy per kernel or per backend:
  - `LingSiluClampPackedKernel` writes the clamped GLU out: it clamps the up
    value before the SiLU, and calling `SparkMathClampedGlu` reorders those
    instructions (same values, different code), so it keeps its text until
    a CUDA change with its own qualification takes the shared one;
  - the gate-limited GLU (`SparkMathGateLimitedGlu`, K-EXAONE's last 16
    layers: the gate clamped above before the SiLU, the up value to
    `+-limit`) is Metal's; CUDA's `LmSiluMulGateLimitKernel` and
    `LmSwigluPackedValue` (every MoE stage) compute the same values, but
    calling the shared function loads the up value before the gate's clamp
    and changes their PTX, so they keep their text the same way;
  - rotary angles (CUDA's `__powf(theta, -2i/d)` in the kernel against
    Metal's host table in double), the delta-rule cell update,
    online-softmax merges and the log-probability reduction;
  - expressions that differ inside a backend, each a numerical change that
    needs the affected model's gate: the experts' tanh GeLU
    (`SparkMathGeluTanhScaleFirst`, shared by both backends) multiplies
    `0.044715 * g * g * g` from the left, while the dense one (and PyTorch)
    cube first; on BF16 inputs the two round to the same BF16 GeLU for
    every value in FP32 with NumPy's tanh (a one-ulp difference in the
    inner argument for 260 inputs never reaches the rounded output), so
    only the code text differs; the
    head-gate softplus (`SparkMathSoftplusGate`) uses `log1p(exp(x))`, the
    gated delta `__logf(1 + __expf(x))`. The causal convolution's swish is
    `SparkMathSwishFast` (`x * sigmoid(x)`) on both backends;
  - attention softmax: both backends rescale at every new maximum. A
    Metal-only margin of 8 (from #1605, tried as 9daff83ca and reverted)
    moved the running maximum only past it: Gemma 4 31B then passed the
    paired test (+0.92 / +1.65 sigma), but Gemma 4 26B (+3.86 against A) and
    Qwen3.8-27B (+3.79 against B) fell outside it and Muse Glimmer stayed
    outside (+3.14 against A). With CUDA's rescale, 31B (+4.8 / +4.3) and Muse
    (+3.37 against A) fail the paired test; the attention arithmetic that
    takes all four through, on both backends, is still open;
  - the norms against the publishers: the residual add before a norm
    rounds to BF16 first on both backends (`SparkMathResidualSum` in CUDA's
    `LmFusedResidualRmsNormKernel` and Metal's `spark_rmsnorm_residual`), as
    the publishers' eager `residual + hidden_states` does, and the gain
    follows each publisher: Ling, Laguna, K-EXAONE, Solar Open 2, GLM 5.3,
    A.X K2, Kimi K3 and Motif 3 round the normed value before the BF16 gain
    (`weight * x.to(bf16)`, `SparkMathNormGainRounded`, `kNormRoundFirst`),
    Gemma 4, Muse Glimmer, Qwen 3.8 and DeepSeek V4.1 Flash round once, and
    MiMo, HY4 and GLM 5.3 Flash already ran the twice-rounding BF16 norm.
    Motif 3's publisher keeps its q-lora norm in FP32 and multiplies it
    into `wq_b` in FP32; both backends round that norm once to BF16
    (`SparkDeviceLatentAttentionShape.query_norm_once`), and its
    hyper-connection site does not round the normed streams before the mix
    as the reference's `bf16(w bf16(x r))` does. Its reference rounds the
    normalised attention probabilities to BF16 (the publisher's eager form),
    where both backends now round the unnormalised weights (its flash form). The
    multi-floor gate fails Motif at TP8 at +3.71 standard errors after the
    norm changes (+2.77 before), with Metal's KL 1.03 to 1.09 times the
    floors. Metal's paired excess is +0.017 for Solar Open 2 and +0.025
    for Motif, which suggests one systematic difference remains.
    Until then both backends normalised the FP32 sum and rounded the gain
    once everywhere, and `tools/glm52_reference.py` and
    `tools/k3_reference.py` had copied that order. The attention output
    gate rounds its sigmoid to BF16 before it scales the output where the
    publisher's code does (Qwen 3.5's `attn_output * torch.sigmoid(gate)`
    on a BF16 gate, the Ling family's `sigmoid(g.float()).type_as(h)`):
    Qwen 3.8 and Solar Open 2 now do, as the Gemma family already did.
    Still different from the publishers: Kimi K3's MLA gate (the publisher
    rounds the sigmoid) and its KDA gate (the publisher's
    `FusedRMSNormGated` rounds `x r w sigmoid(g)` once, where both backends
    round the norm and then the gate) keep their order until K3's reference
    can be recomputed with them. The attention weights take the publishers'
    default form on both backends (FlashAttention-2, which Kimi K3's config
    pins and SDPA picks; DeepSeek's `sparse_attn`): each weight `exp(s - m)`
    against the running maximum is rounded to BF16 before it multiplies the
    values, while the running sum adds the FP32 weight
    (`SparkMathAttentionValueWeight`; CUDA's tiled GQA and sharded latent
    prefill already did, the unsharded latent prefill does in
    sparkpipe/sparkpipe#1743). The references still differ until they are
    recomputed in that form: Ling, K-EXAONE, Solar and Motif round the
    normalised probabilities as the eager path does, MiMo, Laguna and Gemma
    keep them in FP32. `tests/cuda/gqa_shard_cuda.cu` checks the rounding
    of the context-split GQA kernels (where the flash and exact forms round
    to different BF16 outputs, over 99% of the outputs take the flash
    form's), and `test_metal_kernels` checks Metal's; the latent decode
    probes still check only against exact attention within their bounds
    and against each other. At Solar Open 2's layer 0 (GQA, no residual add before it) Metal's
    output was 2.5e-3 of its norm from reference a against an a/b floor of
    8.3e-5; giving the reference the backends' choice at the gain, the
    probabilities and the gate brought it to 1.75e-3, and the rest is not
    located yet;
  - exp flavor: CUDA kernels use `__expf` in some places and `expf` in
    others. On the M5 Ultra GPU, `metal::exp` and `metal::fast::exp` are the
    same hardware approximation: bitwise identical over the float range and
    on every special value, up to 3.9e-6 relative from the exact value on
    [-87, 10), denormals flushed. So Metal already computes the fast flavor
    everywhere. Swapping the attention softmax to `fast::exp` changes only the
    AIR intrinsic (`air.exp.f32` to `air.fast_exp.f32`) and with it how the
    compiler schedules the arithmetic around it, and that alone moved the
    paired test by 2 to 4 sigma: Gemma 4 31B +4.8 to +2.0, Muse Glimmer +3.37
    to -1.3, MiMo +3.49 to +2.23 (all to passing), Gemma 4 26B with free
    routing +0.85 to +5.1 and Qwen3.8-27B +2.0 to +4.0 (both to failing). The
    paired test of the models near its limit is within reach of
    reduction-order noise; the code keeps `exp`. The gate's floor now
    carries that noise: reference variant h (`tools/reference_device_error.py`)
    adds a GPU's measured exp and tanh error, and its matrix unit's FP32
    accumulation error, to variant b's reduction order,
    because the floor of reduction order alone (a against b) failed the
    reference itself run on a second CPU (Gemma 4 31B, paired +4.20 / +3.33);
    the gate now judges every candidate against all three variants a, b
    and h, each the reference in turn ([`docs/METAL_BACKEND.md`](docs/METAL_BACKEND.md)),
    and the references that hold only a and h are getting b;
  Kernel bodies (the schedules) stay per backend.
- HY4's gate references hold a b that never split a matrix product
  (2026-11-07). From f06f138b7, which gave `tools/hy4_reference.py` its b
  variant, until 6e9f4b535, the tool set its product chunk to 1,024 and then
  overwrote it with its 32 MiB read size, so b reversed the reductions and the
  expert order but took every product whole, as a does. Metal's HY4 gate
  (`hy4-ref-fl`: +1.30 sigma on the 512-position rule, KL 1.05, 0.99 and 1.03
  times the floors) judged against that b. Its floors sat close together (a to
  b 0.0291 nats, a to h 0.0275, b to h 0.0314), so the missing product-order
  noise did not visibly tighten them, but HY4 is not proven until b and h are
  recomputed with the fixed tool (h now also carries the GPU accumulation
  error) and Metal's HY4 logits are re-judged against them. CUDA's HY4 has no
  reference-floor gate yet (its entry under Production qualification).
- Prefill attention follows FlashAttention-2's plain forward on Metal and
  in most references, not yet on CUDA (2026-11-07). FA2 walks a row's
  64-key tiles from the diagonal back to the first key, unsplit whenever
  the launch fills the GPU (`num_splits_heuristic`), which Metal follows. CUDA's prefill kernels all walk forward: `LmGqaShardTiledKernel`
  (64-key tiles to head size 192, 32 above; Solar, Gemma 4, K-EXAONE,
  Laguna, Muse, MiMo, Qwen 3.8, K3), `LmLatentShardPrefillKernel` and
  `LmLatentAttentionPrefillKernel` (32), `LmAttentionBlockPartialKernel`
  (64, K3 streamed) and `LmExpandedGatherPrefillKernel` (16), and under
  tensor parallelism each rank walks its own strided share of the keys
  (`SparkKvShardLocalPosition`) before the merge. Closing it needs the
  shared walk (`SparkMathFlashTiles`, `SparkMathFlashTile`) on whole rows
  of keys, the PTX changes qualified on the fleet, and the CUDA gates
  against references with the tiled walk. The references with attention
  sinks or sparse selection (MiMo, HY4, DeepSeek V4.1, A.X K2) and the Qwen
  3.8 27B C reference still take one maximum per row; each takes the walk
  at its next gate, after checking which kernel its publisher runs.
- GLM 5.3 Flash's Metal gate passed on a hand-written prompt format, not the
  publisher's (2026-11-07). Its gate prompts are assembled from
  `model-families/glm5_next/chat_template.json` (a newline after each role
  tag, thinking closed with an empty block); the publisher's
  `chat_template.jinja` at 46a050be renders a single user turn as
  `[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>...<|assistant|><think>`.
  Closing it: render the gate prompts from that jinja, record the template's
  revision and sha256 in `gate_prompts.json` and every gate receipt, recompute
  references a, b and h on them and re-gate Metal.
- Every family runs one schedule for all backends
  ([`docs/FAMILY_SCHEDULES.md`](docs/FAMILY_SCHEDULES.md)); Gemma 4 (with
  Laguna S 2.1 on its pre-norm path), the Qwen 3.8 hybrid, MiMo 2.6 and Ling 3
  have a Metal backend. Still open: the GLM 5.3 Full and A.X
  K2 geometries stay in their `.cu` files until `LmRopePairing` and the
  stagepack geometry hooks have a device-neutral home, and K3 and DeepSeek
  V4.1 Flash keep their geometry as macros (`model-families/k3/source/config.h`,
  the `D41_*` defines) rather than a geometry struct. The CUDA backends still
  carry one copy of an operation per family: GQA attention with its gather,
  split and pack-slot kernels in Gemma, MiMo, Ling and Qwen, and the routed
  experts in six families.
- Add rank, island and link-class descriptors and derive collective
  decomposition from the link matrix instead of a configured backend.
- Keep the host backend as a CI oracle for common policy, not only for
  kernels. The Metal backend is qualified on one M5 Ultra for the device
  contract, every kernel Qwen3.8-27B and Gemma 4 26B A4B use, and those two
  models end to end ([`docs/METAL_BACKEND.md`](docs/METAL_BACKEND.md)); no
  other model and no multi-Studio topology is.
- KV and weights share weightd's per-node ceiling in code
  ([`docs/WEIGHTD_DESIGN.md`](docs/WEIGHTD_DESIGN.md#kv-pools-and-the-shared-budget)):
  KV borrows what the attached weights' budgets leave of the ceiling
  (`SparkWeightdKvLimit`), a KV grow reclaims cold weights
  (`SparkWeightdKvMakeRoom`), and new weights release detached pools above
  the reserve but never an owned one (`SparkWeightdServerReclaimCold`). Not
  yet fleet-proven. Close it with a weightd release on all 16 nodes, the
  production models switched through the controller with `release_compare`
  EXACT 6/6 against the previous weightd, and `maxctx.sh` at native context
  for Gemma 4 31B (262,144) and Laguna S 2.1, MiMo V2.6 Flash and MiMo V2.6
  Pro (1,048,576): each lane starts, finds a needle near the end, and logs no
  earlyoom kill or weightd refusal. Until then those four records stay at
  32,768 positions and `tests/test_lane_records.py` bounds every record's
  physical pages by the reserve; after the proof that rule becomes per model
  (physical pages within the ceiling less the model's weights).
- Left out on purpose (2026-10-02): KV pages still enter the arena through
  `SparkKvCacheArenaMarkBlockResident` (`cache/kv_cache.c`), and the device
  API (`include/sparkpipe/spark_device.h`) has no `make_resident`/`evict`,
  while `docs/INFERENCE_OS_DESIGN.md` requires one for both. weightd sizes KV
  pools (`runtime/spark_weightd_kv_pool.c`, driven from
  `runtime/stage_kv_binding.c`) and evicts expert leases by its own rules.
  Close it by building `make_resident`/`evict` in the device layer and moving
  KV pool sizing and weightd lease eviction onto it, proven on the fleet by a
  run where KV growth and expert demand both resolve through that one
  operation against one logged node budget.

## Mac Studio deployment

The design is in
[`docs/HARDWARE_TOPOLOGY.md`](docs/HARDWARE_TOPOLOGY.md#mac-studio-pool); the
Metal backend and the single-Studio stage are in
[`docs/METAL_BACKEND.md`](docs/METAL_BACKEND.md).

- Serve the single-Studio stage. `inference/runner/device_stage_runner.c`
  runs Qwen3.8-27B on one M5 Ultra through the stage-runner model interface,
  but no serving process hosts it: `model_residentd` and the stage serving
  adapter are CUDA builds. A served Studio replica still needs:
  - a device-backend serving adapter that drives the device runner from the
    batch engine, with admission, continuous batching, cancellation and
    release in common code (I02, I18-I20);
  - JIT and prefix KV reuse (I23-I27): the runner holds one identity page
    table over a fixed pool and no page store, so every request recomputes
    its prompt. Its pages must come from the common page cache with
    copy-on-write prefixes, and cached request state from the snapshot tiers
    under the retention invariant;
  - state save and restore: the model's `recurrent_copy` packs its recurrent
    state in the CUDA model's order, but no runner path exports or restores a
    sequence's KV pages and state, and decode after a restore has not been
    compared with uninterrupted decode;
  - generation policy: EOS from deployment metadata (I49), stop tokens and
    sampling beyond greedy;
  - weight residency: the runner maps the pack in its own process; weightd,
    the arena that survives a code-only redeploy, is CUDA VMM only;
  - a lane record, model description and swap-controller entry for the
    Studio target (`metal.apple10`);
  - one frame driver. Until the batch engine drives the device runner,
    `tools/metal_stage_run.c` assembles its own frame requests; the choice
    itself, including the probe rule that took Metal prose from a 0.5% loss
    to a 0.4% gain, is `SparkSpeculationFrameChoose` for both.
- Map the numerics gate's resolution at BF16. The gate now judges the Studio
  stage against the reference's own reduction-order floor (mean KL at most
  2 times, top-1 disagreement at most 1.5 times, a paired block test at 3
  standard errors, both reference variants), and it passes Metal while
  failing two controls by wide margins: two output rows of `ffn_down`
  swapped in all 64 layers (4.4 times the floor's KL, paired test at 95
  standard errors) and a whole tensor offset by one row (15 times, 188).
  What it cannot see: the same two-row swap in one layer only
  (`layers.31.ffn_down`; 0.79 and 1.00 times the floor's KL, paired test at
  -4.8 and +0.2 standard errors), a fault whose effect on the output is
  smaller than BF16 rounding noise. Between those two sizes the threshold is
  not measured; controls at 2, 8 and 32 layers, and more positions to shrink
  the block standard error, would place it
  ([`qualification/metal/qwen38_27b/`](qualification/metal/qwen38_27b/)).
- Batch past the per-sequence state on a Studio. Decode reads the weights
  once per step for up to 64 rows, but per-sequence work then dominates: at
  B64 the gated delta rule reads and writes 3.1 MB of FP32 state per layer
  and sequence (about 27 ms of a 145 ms step) and decode attention reads each
  KV head once per query head (about 14 ms at 1,100 positions). A delta-rule
  kernel near the state's streaming bound and a decode attention that serves
  a KV head's query heads from one read raise B32 and B64; above 64 rows the
  projections fall to the prefill GEMM, which reads the weights once per 128
  rows. Prefill and decode mixed in one step are not measured (I18, I19,
  I21), and speculative verify frames have no cost curve yet.
- Long verify frames: each device model declares its projection family
  (`SparkDeviceStageShape.projection`, owner decision 2026-10-27).
  Qwen3.8-27B takes row tiles, so a 32-row verify frame costs 72 ms against
  a 55 ms one-row step and every batch row has its solo bits, at a B1 cost
  of 20.1 to 18.2 tok/s; Gemma 4 26B A4B keeps the GEMV (B1 92.7 tok/s,
  32-row frame 68 ms in eight-row passes), since row tiles would cost it 18%
  of B1 and 19% of its Korean summary for 13% on the rewrite
  ([`docs/METAL_BACKEND.md`](docs/METAL_BACKEND.md#decode-and-prefill-by-row-count)).
  The row-tile kernel's one-row cost is the lever: 7 to 9% above the GEMV on
  large matrices and 35 to 110% on small ones (6144 x 5120: 69 against 51
  us; 5120 x 96: 59 against 28), the split reduce's second dispatch and the
  threadgroup weight staging being most of it; an 8-row tile, other split
  counts and weights read straight from device memory did not close it, and
  an in-kernel reduce by the last split gave wrong sums. A one-row cost at
  the GEMV's would let every model take row tiles. A GEMV holding 16 to 64
  rows per pass in the one-row order is exact but capped at 6 to 7 TFLOPS
  of SIMT FP32 (a 32-row Qwen frame of at least 230 ms).
  Verify frames over several sequences in one step, and speculation through
  a served request (the serving adapter is CUDA), are not built.
- Close the B1 gap to the streaming roofline (81.8%, 18.12 of 22.16 tok/s on
  row tiles; 90.4% with the one-row GEMV). The row tiles' one-row cost is
  the first lever (above); with the GEMV the projections stream at about
  1,100 GB/s, and the rest of the 49.8 ms step
  is about 710 dependent dispatches with a floor of about 5 us each, the
  residual RMSNorm (14 us a call, 128 calls; it loads 2 bytes per thread per
  step), the two-kernel delta rule (33 us) and the convolution (9 us). The
  levers are fewer dispatches: the norm in the next projection's prologue,
  convolution, preparation and delta rule as one kernel, rotary embedding
  with the KV store, and the gate projection in the same launch as the mix
  projection (it has 96 outputs and runs at 105 GB/s on its own).
- The kernel library builds with Metal 4.0 and its prefill GEMM uses the
  Metal 4 tensor operations, so it loads only on Apple family 10 GPUs (M5).
  Another Studio generation needs its own qualified kernel set.
- A model larger than the Studio's memory (Laguna's eight TP8 packs on one
  M5 Ultra) pages from the SSD, and the cyclic layer order defeats the
  page cache: a decode step pages in about 130 GB, 15 s per token. Pinning
  a fixed share of the layers resident (wired, or kept by `madvise`) and
  streaming only the rest would read about the overflow per step; until
  then a simulation decodes a sample of positions
  (`--decode-positions`). A segmented pack now binds page spans and its
  BF16 experts only their routes' experts; with the earlier 2 GiB windows
  Solar Open 2's decode step read the whole 502 GB pack (about 110 s per
  token at 4.6 GB/s). The FP4 routed experts bind one expert per launch in
  a segmented pack (`SparkDeviceRoutedFfn`), so they page only their routes'
  experts too.
- Routed FP4 experts (MXFP4 in MiMo V2.6 Flash, NVFP4 in Qwen 3.8 Flash)
  still take one GEMV per route in prefill, re-reading the expert for every
  row: MiMo prefills at about 50 tokens per second, and its gate's B64 ladder
  spends most of an hour in batched prefill. BF16 experts group their routes
  by expert above 64 rows (`ExpertsGroupedFfn`); the FP4 formats need a
  grouped GEMM with the block-scaled operand (CUDA dequantizes the tile to
  BF16 before the MMA). The grouping also reads the step's routes back to the
  host after a queue wait; a device-side sort and a grouped GEMM over an
  offset table would drop that sync.
- Device stages exist for the Gemma 4 family (Gemma 4 26B A4B and 31B, Muse
  Glimmer 30B, Laguna S 2.1, K-EXAONE 2.0), Qwen 3.8 (27B BF16 and FP8, 3.8
  Flash Next), MiMo V2.6 (Flash, Pro), Ling 3 (Ling 3.0 Flash and Fin,
  Solar Open 2), HY4, GLM 5.3 Flash and the GLM 5.2 family (GLM 5.3 Full,
  A.X K2). Each is its family's Metal backend placed on the model's
  geometry at TP 1, 2, 4 or 8 (`model-families/<family>/device/`, over the
  device stage and layer kinds in `inference/runner/device_stage_model.c`
  and `device_layers.c`), plus its packs and gates; the models larger than
  one Studio gate at TP8 on one Studio with the packs paged from the SSD.
  Gates pass for Gemma 4 26B, Qwen3.8-27B (both codecs), Qwen 3.8 Flash,
  Ling 3.0 Flash, Ling 3.0 Flash Fin, GLM 5.3 Flash (on the hand-written
  prompt format; the re-gate on the publisher's follows) and A.X K2; the paired
  test fails, by the worse leg, for Gemma 4 31B (+4.8 sigma), Muse Glimmer
  (+3.4), MiMo Flash (+5.2), MiMo Pro (+5.8), Laguna (+3.3), K-EXAONE 2.0
  (+8.5), HY4 (+4.1) and Solar Open 2 (+5.1); GLM 5.3 Full waits for its
  reference and Kimi K3 for its pack and reference. DeepSeek V4.1 Flash
  passes against references a and h (KL 1.10 and 0.98 times the floor's,
  paired +2.0 and +1.2 sigma). The Metal backend for Qwen 3.8 Max is in
  progress.
- HY4 on the Studio (`HyDevice<Hy4Device>`): the DSA indexer (`index_q`,
  `index_k` with its LayerNorm, the ReLU-weighted head scores, the exact
  top-2,048 per rank and over the gathered candidates, the second KV pool
  of 128-wide keys) is not built, so the stage refuses a row past position
  2,047; below that the indexer keeps every key and attention is dense. The
  latent KV slot stores the 512-wide latent a second time as the value (1,088
  elements per slot where CUDA keeps 576), and the rope's inverse
  frequencies come from a double-precision table where CUDA's kernel
  computes `__powf`.
- GLM 5.3 Flash on the Studio (`Glm5NextDevice<Glm53FlashDevice>`): the DSA
  indexer (`index_q`, `index_k` with its LayerNorm, the pooled key scores
  with the compressor gate and position embedding, the top 512 of 4-key
  pools, the index key pool) is not built, so the stage refuses a row past
  position 2,047, below which every pool is selected and attention is
  dense. The rope-free latent slot stores the 512-wide latent twice, as the
  key and as the value (CUDA keeps it once and reads it as both), and the
  latent attention is not sharded by context across ranks: each rank
  attends its own heads over the whole context. The MTP layer is not
  packed.
- K-EXAONE 2.0 on the Studio (`GemmaDevice<Kexaone2Device>`, TP8 paged from
  the SSD) passes the gate's KL (0.91x / 0.68x of the floor) and top-1 (1.10x /
  1.02x) tests and fails the paired test (+6.18 / +8.52 sigma). Its references
  a and b differ only in the routed experts' FP32 summation order, so the
  floor is tight: per-prompt KL means of 0.002 to 0.012 and medians of 1e-4 to
  2e-3, against 0.15 to 0.43 means for Gemma 4 26B. Metal's means are as small
  (0.003 to 0.010, top-1 agreement 0.97 to 0.99) and its median sits 10 to 35%
  above the floor's on every prompt, which puts most positions above the floor
  and the paired share far past 0.5.
- GLM 5.3 Full on the Studio (`Glm52Device<Glm53FullDevice>`): the DSA
  indexer is not built either (rows past position 2,047 refused) and the
  MTP layer is not packed. The rope's inverse frequencies come from a
  double-precision table, as the teacher's, where CUDA's kernels compute
  `__powf` (about 1e-6 relative, 1e-3 rad by position 2,000). Its geometry
  is the shared model constants plus a
  Metal-side `Geometry` with the layer count and first routed layer, because
  `Glm53FullGeometry` still lives in the CUDA module's `.cu`. A.X K2
  (`Glm52Device<Axk2Device>`) reads `Axk2Dimensions` from its module header,
  which the CUDA `Axk2Geometry` also takes its values from; its indexer
  (64 heads, ReLU scores, half-split rope) is not built either.
- Kimi K3 on the Studio (`K3Device`): the latent attention layers run `q_b`,
  round, then multiply each head by `mla_uk` (kv_b's key rows) and round
  again, as the teacher does, where CUDA's pack folds the key rows into the
  query weight and rounds once; the latent slot stores the 512-wide latent
  as key and value (1,088 elements where CUDA keeps 576). With
  `kExpertCells` false the schedule's `ResidentMoe` phases carry the
  expert-cells meaning (gather the latent slices, then all-reduce the
  3,584-wide expert sum, CUDA's production arithmetic), not CUDA's own
  `ResidentMoe` split by latent input, and every rank scores all 896
  experts where CUDA scores 112 per rank and gathers them.
- Qwen 3.8 Flash Next on the Studio (`QwenDevice<Qwen38FlashDevice>`):
  - the QSA indexer is not built, so the stage refuses contexts past 2,048
    positions. Below 2,052 the indexer keeps every block and attention is
    dense, so nothing is lost there; longer contexts need the index key pool,
    the block-key and tail kernels, the score and top-512 selection and a
    block mask in the attention kernels;
  - speculation replays the n-gram conv window and token history for the
    kept rows from the verify step's saved conv input; it is exact only if
    a speculative run's tokens equal plain decoding's, which the gate checks
    once the indexer lets speculation prompts run past 2,050 positions;
  - route overrides (pinned routes) are refused for its experts;
  - the NVFP4 experts take CUDA's skinny decode arithmetic at every row
    count; CUDA switches to a BF16-dequantised GEMM once a step routes more
    than 16 rows per expert (820 rows at TP1), so long prefill chunks differ
    from CUDA by that operand rounding, and run slower than a grouped GEMM.
- Qwen 3.8 Max on the Studio (`QwenDevice<Qwen38MaxDevice<TP>>`):
  - not gated yet: its TP8 pack and FP32 reference wait for hub capacity,
    and the 1.44 TB of packs for room on the Studio's model disk;
  - two attention layouts for one geometry: the Metal packs hold windows of
    the fused projection (`attn_rank_heads` 0), CUDA's TP16 packs each
    rank's own heads (`kRankHeads`), from two packers (the Metal one reads
    the checkpoint, `tools/qwen38_max_tp16_convert.py` the SPQ8 rank packs).
    One packer writing the geometry's layout at every degree needs the Metal
    gather to reorder rank-head rows;
  - the attention is head-parallel, so every rank stores the whole KV and
    norms and rotates all 64 query heads before attending its own; CUDA
    shards the context;
  - route overrides (pinned routes) are refused for its experts, and the
    NVFP4 experts keep CUDA's skinny decode arithmetic at every row count,
    as for Flash Next;
  - the MTP layer is not packed, and there are no speculation prompts:
    the TP8 gate leaves out speculation, the batch ladder and the benchmark.
- FP8 projections between 3 and 16 rows. `SparkOpsLinearFp8` keeps CUDA's
  skinny arithmetic up to 16 rows (`LM_SKINNY_ROWS_WIDE`) on the FP8 GEMV,
  in passes of eight rows. Qwen3.8-27B FP8 beats its BF16 pack up to B4 (30.2
  against 18.1 tok/s at B1, 90.7 against 68.5 at B4) but trails at B16 (123
  against 230), where the BF16 row tiles run on the tensor operations, and
  speculative verify frames gain less than on BF16. An FP8 row-tile kernel
  on the tensor operations that keeps the per-chunk scale would close it.
- The NaN check in the shared BF16 conversion (abce321a5) costs Gemma 4
  26B A4B's B1 decode about 0.9% on the Studio (91.5 to 91.6 tok/s against
  92.2 to 92.5 without it, interleaved runs), since every BF16 store now
  compares and selects. Metal's own `bfloat` conversion cannot replace it:
  `build/test_metal_bf16_convert` runs all 2^32 FP32 inputs and finds the
  shared conversion exact, but the hardware one differs on 16,711,678
  non-NaN inputs (it flushes subnormals, from `0x00008001`) as well as on
  the NaNs, so the software path stays. A cheaper exact formulation, or
  fewer BF16 stores (the B1 dispatch work), is what is left.
- Gemma 4 26B A4B on the Studio:
  - experts run as one GEMV per route (`spark_gemv_routed`): a prefill chunk
    or a batch reads an expert once for every row routed to it, not once per
    step. Prefill (1,100 tok/s) and the batch ladder need routes grouped by
    expert into one skinny or tensor-unit GEMM per expert;
  - B1 decode runs at 63.9% of its 7.88 GB-per-token roofline (92.73 of
    145.0 tok/s); the attention layers and the per-layer small kernels
    (three per-head norms, the KV store, the router norm, top-k and combine)
    are the rest, for the B1 dispatch work;
  - the KV pool holds the full context for the 25 sliding-window layers,
    which only ever read their last 1,024 positions: at 256K positions that
    is 52 GB of the Studio's 256 GB for nothing. A windowed attention layer
    should take its pages from a ring of `window / page + 1` pages per
    sequence, indexed by position modulo the ring;
  - both backends fold the route weight into the activation before the down
    projection (`bf16(bf16(gelu(g)) u w)`), where the publisher applies it
    after: transformers' eager `Gemma4TextExperts` (and this reference)
    rounds each weighted expert output and sums in BF16 in ascending expert
    order, and its default `grouped_mm` sums the weighted outputs in FP32
    and rounds once. A reference in the backends' form sits 1.31 times the
    floor from the eager one, one in `grouped_mm`'s 1.03 times. Metal in
    `grouped_mm`'s form (`spark_route_combine_weighted`, CUDA's
    `LmMoeLocalWeightedFinalizeKernel`) moved its pinned runs further from
    the eager references (pinned multi-floor +0.39 and +3.78 sigma against
    +0.52 and +0.78), so it is not taken; aligning both backends and the
    reference with `grouped_mm` together is still open. The experts' and the
    dense GeLU forms give the same BF16 values;
  - speculation is exact (every run's tokens equal plain decode's on six
    prompts) and takes the rewrite from 92 to 323 tok/s, but a frame costs
    more than a step from two rows on, so the first probe in a match class
    is one draft and costs 0.1 to 0.3% on text the lookup cannot predict.
    The cost model should price a probe by the expected acceptance of its
    match length instead of capping it;
  - the numerics gate checks the arithmetic with every layer's experts pinned
    to reference A's choice, because FP32 reduction order alone flips the
    BF16 router's top 8 at a growing share of rows (7 of 160 rows at layer 1,
    63 at layer 29) and so moves free-route logits as far as a corrupted
    tensor does. Metal's own top-k is checked by the kernel test only; how
    often it agrees with the reference's choice in a pinned run, against
    how often b's does, is not measured;
  - at three to eight rows a Gemma batch takes the row tiles with their
    split reduce, which are slower here than the row-exact GEMV passes: the
    exact-rows ladder decodes B4 and B8 at 235.5 and 311.4 tok/s against
    206.2 and 291.8 on the fast path, and its tokens are each sequence's
    solo tokens. Taking the GEMV passes for three to eight rows in the GEMV
    family would make B3 to B8 both faster and identical to solo decode;
    it needs Gemma's ladder gate re-run.
- DeepSeek V4.1 Flash on Metal (`model-families/dsv41_flash/device/`) is the
  dense path only:
  - the sparse-attention indexer is not built, so a row at position 512 or
    later is refused. It needs the index keys beside the compressed keys,
    the 32-head ReLU-weighted scores, an exact top 512 with CUDA's tie
    order, the selection reused by the layers between index sources and the
    candidate-block prefilter past 16,384 compressed keys;
  - the window keys of every layer sit in the paged pool for every position
    (2 KB per position per layer), not in a 128-row ring per sequence;
  - `SparkOpsAttentionExtra` runs the decode kernel for every row count, so
    prefill walks 128-key partitions one key per SIMD group instead of the
    tensor-unit blocks;
  - `Begin` waits for the queue once per step to read the engram ids and
    copies the 48 rows per token from the 203 GB table file on the host; at
    TP8 in one process every rank reads the same rows;
  - verify frames and `keep_rows` are not wired (the compressor's carried
    pair is not replayed), so speculation is refused;
  - each rank rounds its routed sum plus its shared slice to BF16 before the
    BF16 all-reduce; the publisher all-reduces the routed sum in FP32 and
    rounds once after the shared expert;
  - the compressed rope table comes from `SparkRopeYarnRampTable`, not from
    CUDA's `D41FrequencyKernel` op order, and the software E4M3 and E2M1
    rounders are checked against an enumerated grid, not against the PTX
    conversions on a GPU;
  - the indexer weights and the dspark blocks are not packed;
  - the TP8 gate passes with Metal at +2.3 and +2.9 sigma on the paired test
    (the limit is 3), further from the floor than the other TP8 models.
    Each rank's BF16 partials of `o_b` and of the MoE before the all-reduce
    are extra roundings the references do not have; a TP1 gate, or an FP32
    all-reduce, would show whether they are the whole difference.
- Motif 3 on Metal (`model-families/motif/device/`):
  - the latent attention keeps the whole latent on every rank and attends
    the rank's heads, where CUDA shards the context (gathered queries,
    partial records, an all-to-all merge), so the softmax merge order
    differs;
  - the window layers' inverse frequencies come from the host in double
    precision, not CUDA's per-pair `__powf`;
  - the dense MLP and the shared expert run on their owner rank and the
    other ranks add zeros, as CUDA; each rank's partial rounds to BF16 before
    the BF16 all-reduce;
  - the MTP layer is not packed, so speculation is refused;
  - the CUDA driver is a first draft on `drivers/motif3`, and the Metal
    operations follow it (`LmPolyNormMulKernel`, `LmDifferentialGateKernel`,
    `MotifHcPolicy`, `LmMoeLocalWeightedFinalizeKernel`); the PolyNorm,
    differential-gate and mHC gate formulas are shared through
    `kernel_math.cuh`, the weighted finalize is not.
- Define hardware profiles for one to eight Studios: memory, bandwidth, the
  Thunderbolt 5 island wiring, the bridge to the Sparks, power, and storage.
- Add Thunderbolt 5 RDMA as a link class. Apple's verbs API (TN3205) offers
  only send and receive, on at most ten unreliable-connection queue pairs,
  with no hardware acknowledgements and no routing, so the transport must
  detect loss, retransmit, and forward between islands itself.
- Place models on the pool: one replica per Studio when the model fits, TP
  inside an island, TP4 x PP2 across the islands.
- Serve disaggregated: a Spark TP group prefills and streams the KV cache
  layer by layer to a Studio group, which decodes. This needs one KV wire
  format per model, and the resumable request moves with its cache.
- Run PP2 across hardware classes once routes waiting on transport input can
  be cancelled when a peer rank fails.
- Measure each bridge on a Studio pool: Studio 10GbE into the fabric;
  IP over Thunderbolt from a Studio to the hub, on that host's
  controller; the host's ConnectX-6 into the CRS804. Record the winners as
  named link classes in the deployment JSON.
- Stand up reference nodes for every hardware combination the provider
  network sells (Studios alone, and Spark prefill with Studio decode),
  because different kernels produce different bits.
- Validate office power, cooling, startup, failure recovery, and service
  operations as part of the deployment receipt.

## Incremental expansion

- Automate expansion from 4 to 8 to 16 Sparks while preserving package
  identities, catalog state, priority policy, and resumable request metadata.
- Generate model placement and storage rebalance plans before nodes join the
  ready set; never improvise redistribution in the request path.
- Support adding Mac Studios one at a time, as standalone replicas or as the
  decode pool of a Spark fleet, under the same API and scheduler.
- Retain upgrade and rollback receipts so a failed expansion returns to the
  prior ready deployment without mixed topology state.

## Multi-model serving (parallel inference on shared Sparks)

One model holds a fleet at a time, and loading another takes about a
minute (79 s for Kimi K3). Several models sharing a fleet's Sparks need the
items below.

- Two lanes in two processes on one GPU stall each other. Each process's
  collective waits spin on the GPU, and the GPU time-slices between
  processes, so a 1024 x 7168 reduce-scatter round that takes 1.47 ms on one
  lane takes 10.97 ms on each of two concurrent lanes, for the production
  pipelined reduce-scatter and for pair-first alike. Under a per-user MPS
  daemon the two lanes take 2.53 ms (pipelined) and 2.12 ms (pair-first)
  per round, and one lane is unchanged at 1.47 ms (2026-10-26, 16 ranks,
  interleaved plain and MPS arms, no AER). The mesh is not the cause: the
  nodes logged no repairs and no completion errors. Fix by starting MPS with
  each lane launch (runtime only; one client's fault ends every client of
  that daemon) or by hosting the lanes in one process, and gate it with two
  concurrent lanes of one model and with two co-resident models.

- Pair-first all-gather wins wherever it applies. On link A with 16 ranks
  (2026-10-26, two interleaved passes agreeing within 0.2%), a 7168-element
  row all-gather per round went from 707 to 568 us at 32 rows (-20%), 2776
  to 2108 us at 128 rows and 43276 to 32696 us at 2048 rows (-24%); at 16
  rows it is not pipelined and both arms take 366 us. At the production slot
  size a pipelined all-gather always has three or more chunks, so
  `SparkTpMeshGatherPairFirst` picks pair-first at every size that gains.
  K3 speculative decode never reaches it: a 256-row verify frame gathers
  114,688 elements per rank, below the pipelining threshold.

- Lane-priority over-subscription policy: the explicit `EVICT` request
  enforces lane order (`SparkWeightdServerOnEvict` in
  `runtime/spark_weightd.c` denies a requester lane that is not below the
  target lane), but only `tools/multi_dev_smoke.c` sends it. The eviction an
  acquire triggers (`SparkWeightdServerReclaimCold`,
  `SparkWeightdServerEvictColdGroups`) takes the least recently used arena and
  group with no lane awareness. Required rule: lane X may swap in only by
  evicting weights whose owning lane is greater than X; when the evictable set
  belongs to a lane currently executing, wait for its batch boundary, then
  evict; when nothing greater than X is resident, the acquire errors rather
  than thrashes.
- Load bandwidth fairness is enforced but not yet configured or measured.
  weightd paces pack streams, spine preloads and expert lease loads with one
  token bucket (`runtime/spark_weightd_pacer.c`) while a connection of
  another process has had its lane active within the last second (an engine's
  own transport connection never paces its own expert loads), at
  `--load-pace-bytes-per-second` (`SPARK_WEIGHTD_LOAD_PACE_BYTES_PER_SECOND`).
  Without the setting such a load is refused, so the fleet agent's
  environment must carry the value before a second model loads beside a
  serving one. Close it with a fleet run that loads a pack beside a serving
  GLM Full lane and shows the serving lane's B1 step time unchanged and the
  load's bytes per second at the cap.
- weightd serves one queued request at a time on its worker. Mesh activity,
  writes and status run on the main loop, so a pinned serving engine keeps
  running while another engine's pack loads; but expert lease acquires and
  releases and KV pool status and resize calls of every other engine wait
  behind the whole load (and the pacer lengthens that wait). Required: loads
  run off the request path, with the arena table locked against them, so
  lease and KV pool requests are answered during a load. Prove it with a host
  test where a lease acquire on one arena completes while another connection's
  attach is still streaming.
- Output chunking for GPU fairness: decode chains hold the GPU for whole
  tokens and cross-model sharing relies on driver time-slicing (no MPS).
  Required: bounded output quanta analogous to prefill chunks so a lane
  cannot lock the GPU for many tokens.
- Pause and resume of output batches: token-boundary resume is structural
  (sequence positions, prefix cache, the NVMe snapshot tier in
  `cache/kv_snapshot.c`, reply checkpoints marked by
  `SparkPrefixCacheMarkResume` in `runtime/model_batch_engine.c`), but there
  is no pause/resume API. A paused request must be sent again and reuses only
  what the prefix cache kept, and active-KV protection is transaction-scoped
  (`SparkKvPageCacheBeginPinnedLaneTransaction`, `cache/kv_page_cache.c`)
  rather than batch-scoped. Required: resume without recomputation, with
  boundary-flushed KV protected from eviction until the batch completes.
- Same-model multi-engine ran end-to-end once, on the deleted glm5_next
  module: on 2026-10-03 eight GLM-5.3 Flash TP16 engines on lanes 1-5 and 7-9
  shared one pinned-expert arena per node and gave token-identical outputs. It
  has not run on the common stage runner (`inference/runner/stage_runner.cu`),
  and the MTP-debug use case has never been exercised.
- Device allocation budgets are incomplete. GB10 `MemoryMax` does not
  contain every CUDA allocation, and the driver ledger omits some direct
  allocations and graph and context overhead. Enforce complete budgets
  before co-resident drivers rely on them.

## SKL2 language, compiler, and training stack (kLLM 0.1 to 1.0)

- **Silicon disassembly and hardware numerical qualification of `skl2c-1.3`
  training opcodes and `skl2/train/` kernels.** The `skl2c-1.3` ISA encoders
  for `UTMALDG.2D`, `SYNCS` mbarriers (`EXCH.64`, `ARRIVE.TRANS64`,
  `PHASECHK.TRANS64.TRYWAIT`), global floating-point atomics and reductions
  (`ATOMG.E.ADD.{F32,BF16x2}`, `REDG.E.ADD.{F32,BF16x2}`), and `F2FP.E2M1`
  FP4 packing (`skl2/compiler_c/sklc_isa_sm121.c`,
  `skl2/compiler_c/sklc_codegen.c`), together with all 16 `kLLM 0.1` training
  kernels (`skl2/train/train_*.skl2`), are verified only by the host SASS bit
  simulator (`tests/test_skl2c.py`) and the C99 CPU execution backend
  (`tests/test_skl2_cpu_exec.py`). None of those new training opcodes or
  backward/optimizer kernels have run on GB10 (`sm_121a`) or RTX 5090
  (`sm_120a`) silicon yet, so an opcode-modifier bit mismatch or descriptor
  hazard would fault at first hardware launch. Close with: (1) zero
  unknown/illegal instructions under CUDA 13.0 `cuobjdump --dump-sass` and
  `nvdisasm -c` on `skl2_train.cubin` for both `sm_121a` and `sm_120a`; and
  (2) a live GB10 + RTX 5090 `nvrm` execution receipt checking all 16
  `skl2/train/` kernels and a 2D TMA tile-load smoke kernel against FP64 /
  PyTorch autograd references under `compute-sanitizer` (0 memory, race, or
  sync hazards).
- **Incomplete `spark_megatron_skl2_bridge` launchers, build target, and
  external `kLLM 0.1` trainer FFI.** `skl2/train/spark_megatron_skl2_bridge.h`
  and `skl2/train/spark_megatron_skl2_bridge.c` load all 16 `Skl2TrainKernelId`
  symbols from `skl2_train.cubin` (`Skl2TrainBridgeOpen`), but expose typed
  `Skl2TrainLaunch*` wrappers for only 8 of them (`fused_chunked_vocab_ce_kl_bwd`,
  `adamw_master_f32_repack_mxfp`, `flash_mla_fwd_train`,
  `flash_mla_bwd_dkv_dq`, `grouped_moe_bwd_dx_mxfp8`,
  `grouped_moe_bwd_dw_splitk`, `mesh_allreduce_sum_f32`,
  `mesh_reduce_scatter_sum_f32`). The remaining 8 kernels (`swiglu_bwd_bf16`,
  `rope_bwd_exact`, `fused_residual_rmsnorm_bwd_f32`,
  `moe_combine_unpermute_bwd`, `moe_expert_count_hist_256`,
  `moe_router_bias_update_auxfree`, `recurrent_gdn_kda_bwd`,
  `mxfp8_transpose_quant_k128`) have no C11 launcher wrappers, `Makefile` does
  not yet build an embedded `skl2_train` bundle/archive alongside `./build/skl2c`,
  and no Python/C++ dlopen shim connects Megatron / DeepSeek / Nemotron
  `kLLM 0.1` runs to the bridge. Close by adding typed launchers for all 16
  kernels (generated or verified against `--emit-c-header` constant-bank
  offsets), adding the `Makefile` build + CI size/ABI check under
  `SKL2_TRAIN_CEILING` (`tests/test_code_size.py`), and running an end-to-end
  `kLLM 0.1` micro-step on GB10 through the bridge with matching loss and
  parameter updates.
- **Reference-grade attention, GDN/KDA, and grouped-MoE backward geometry in
  `skl2/train/`.** To fit the initial `kLLM 0.1` bring-up budget, three
  backward families in `skl2/train/` use single-warp or fixed-dimension
  schedules that leave most Blackwell Tensor Core throughput unused at full
  model widths:
  - `flash_mla_train_tpl` (`skl2/train/train_attn_bwd.skl2`) runs two warps
    per `(query, head)` at fixed `D = 64` scalar dot products and accumulates
    `dK`/`dV` with global `redg_add_f32`, which will contend across queries at
    small `kv_heads` and does not yet tile `512`-wide MLA latent + `64`-wide
    decoupled RoPE heads on `HMMA`/`QMMA.SF`;
  - `recurrent_gdn_kda_bwd` (`skl2/train/train_attn_bwd.skl2`) walks tokens
    sequentially in reverse (`1` warp, `D <= 32`) rather than the `64`-token
    WY-factorized chunk-parallel backward needed to keep Tensor Cores busy on
    Qwen 3.8 / KDA hybrid layers;
  - `grouped_moe_bwd_dx_mxfp8` and `grouped_moe_bwd_dw_splitk`
    (`skl2/train/train_gemm_bwd.skl2`) compute `16x8` single-warp `QMMA.SF`
    tiles without multi-warp `128x128` double-buffered shared-memory staging
    or `OMMA.SF` MXFP4 backward variants.
  Close by upgrading all three to multi-warp Tensor Core tiled kernels
  (workspace-reduced deterministic `dK`/`dV` for `512+64` Flash-MLA,
  `64`-token WY chunk-parallel GDN/KDA backward, and `128x128` pipelined
  grouped-MoE `dX`/`dW`), proven on GB10 at >=70% of CUDA/CUTLASS backward
  TFLOP/s with FP64-checked gradients.
- **`skl2` language and `skl2c` compiler extensions required for `kLLM 1.0`
  ([`docs/THE_SKL2_PROGRAMMING_LANGUAGE.md`](docs/THE_SKL2_PROGRAMMING_LANGUAGE.md),
  §9.2).** `skl2c-1.3` (`skl2/compiler_c/skl2_parse.c`,
  `skl2/compiler_c/skl2_lower.c`, `skl2/compiler_c/sklc_codegen.c`) still lacks
  four language-level mechanisms promised for native `kLLM 1.0` training and
  high-occupancy Blackwell kernels:
  1. first-class `tmap` kernel parameters wired to host `CUtensorMap` encoding
      in `include/sparkpipe/spark_device.h`, plus `tma_load_{1d,3d}`,
     `tma_store_2d` (`UTMASTG`), and `tma_red_add_2d` (TMA atomic tile
     reduction for split-K `dW` epilogues without per-lane `REDG` traffic);
  2. named partial-CTA warp-group barriers (`bar_arrive(id, count)` /
     `bar_wait(id, count)` over hardware barriers `1..15`) so producer TMA
     warps and consumer `QMMA.SF`/`OMMA.SF` warps overlap without full-CTA
     `BAR.SYNC 0` stalls;
  3. hardware stochastic-rounding `.RS` `F2FP` FP8/FP4 pack intrinsics (taking
     a hardware/Philox entropy register instead of software mantissa
     perturbation) and a single-pass dual-layout (`1x32` rowwise + `32x1`
     shared-memory transposed columnwise) Hadamard `MXFP8`/`MXFP4` quantizer;
  4. declarative `@train_pair` forward / saved-activation / backward contracts
     in `skl2/models/families.skl2` that verify saved tensor shapes/dtypes at
     compile time and emit matched forward + backward + optimizer C99 bundles.
  Close with `skl2c` frontend/lowering/ISA support, negative diagnostic tests
  in `tests/test_skl2c.py`, CPU-exec parity in `tests/test_skl2_cpu_exec.py`,
  and GB10 `nvdisasm` + execution receipts.
- **Writable `SPARK_WEIGHTD_ARENA_TRAINABLE` VMM leases, deterministic RoCE
  gradient collectives, and `kLLM 1.0` native heads.**
  `SPARK_WEIGHTD_ARENA_TRAINABLE` is validated in
  `skl2/train/spark_megatron_skl2_bridge.c`, but `node/weightd.c` and
  `runtime/spark_weightd.c` still export weight arenas read-only; updating
  serving weights after an optimizer step therefore requires reloading packs
  instead of letting `adamw_master_f32_repack_mxfp` repack live `MXFP8`/`MXFP4`
  pages in place. Likewise, `mesh_allreduce_sum_f32` and
  `mesh_reduce_scatter_sum_f32` (`skl2/train/train_collective.skl2`) currently
  read peer device pointers passed in a `blob[128, 8]` parameter rather than
  scheduling multi-node dual-rail RoCE RDMA rounds and ZeRO-1 all-gathers over
  `node/weightd_mesh.c`, and `skl2/train/` has no kernels yet for `kLLM 1.0`
  sparse Engram / fast-weight episodic adapter updates or Lc0 counterfactual
  value/policy heads. Close by implementing gated writable VMM leases in
  `weightd` (writable only on an authorized training lane at step boundaries,
  read-only to serving lanes), wiring rank-ordered bit-deterministic multi-node
  `FP32` reduce-scatter / all-gather / expert all-to-all over `weightd_mesh`,
  adding the Engram/fast-weight and Lc0 head backward kernels, and proving
  zero-reload rollout -> AdamW repack -> bit-identical serving decode across a
  16-Spark fleet.
- **Closing the balanced SM121 `cmetric` gap from `93.76` to `110.0` (`+10%`
  over CUDA 13.0).** Wave 19 lifted the runtime-weighted SASS code-generation
  score across all 1,535 inference kernels (`tests/cmetric_lib.py`) from
  `83.9` to `93.76` (`100.0` = CUDA `ptxas 13.0.88` parity), which still leaves
  `skl2` `6.24` points short of CUDA parity and `16.24` points short of the
  `110.0` target (`>= 57.3` fleet RAIS against the `52.15` CUDA Wave-9
  baseline). The remaining gap sits in four concrete compiler/kernel
  bottlenecks:
  1. attention register-pressure cliffs in `skl2/kernels/attention.skl2`
     (`sh_gqa_shard_tiled_*` at 106–112 regs vs. 96 target;
     `sh_attn_latent_prefill_512_*` at 134–168 regs vs. 128 target), capping
     SM121 warp occupancy during decode and long-context prefill;
  2. recurrent state-loop register footprint in
     `skl2/kernels/recurrent.skl2` (`sh_delta_rule_chunk_*` at 98–104 regs vs.
     64–80 target);
  3. residual vector `MOV` copy overhead in `skl2/compiler_c/sklc_codegen.c`
     from non-coalesced phi/register-array bank copies around unrolled MMA and
     pipeline boundaries;
  4. single-stage `LDGSTS` synchronization stalls in
     `skl2/kernels/moe_mma.skl2` and `skl2/kernels/mma_gemm.skl2`, which do not
     yet overlap `TMA` B-tile streaming with warp-specialized
     `QMMA.SF`/`OMMA.SF` consumer warps.
  Close by landing live-range splitting + global copy coalescing in
  `skl2/compiler_c/sklc_codegen.c` and refactoring the attention, recurrent,
  and grouped-MoE kernels until `tests/cmetric_lib.py` reaches `>= 110.0` with
  0 spills and fleet RAIS beats the `52.15` CUDA baseline by `>= 10%` on GB10.
