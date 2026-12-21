# Apple Metal 4.0, `skl2` MSL Backend & M5 Ultra TB5 RDMA — Developer Handoff

**Last Updated:** `2026-12-21`
**Pushed Feature Branch on `origin`:** `feat/metal-m5u-tb5-rdma` (rebased onto `origin/main` `579b2373d`; PR URL: `https://github.com/sparkpipe/sparkpipe/pull/new/feat/metal-m5u-tb5-rdma`)
**Primary Backend & Compiler Targets:** [`skl2/compiler_c/sklc_metal.c`](../skl2/compiler_c/sklc_metal.c), [`runtime/device/metal/device_metal.m`](../runtime/device/metal/device_metal.m), [`inference/runner/device_collective_tb5.c`](../inference/runner/device_collective_tb5.c)
**Qualification & Scoring Tooling:** [`tools/metal_stage_run.c`](../tools/metal_stage_run.c), [`tools/tb5_allreduce_bench.c`](../tools/tb5_allreduce_bench.c), [`tools/devcycle/m5u_door.sh`](../tools/devcycle/m5u_door.sh), [`tools/devcycle/m5u_fleet_validate.sh`](../tools/devcycle/m5u_fleet_validate.sh), [`tools/devcycle/metal_to_rais_jsonl.py`](../tools/devcycle/metal_to_rais_jsonl.py), [`tools/rais_score.py`](../tools/rais_score.py)
**Companion Handoffs:** [`docs/RAIS_56_HANDOFF.md`](RAIS_56_HANDOFF.md), [`docs/SKL2_CMETRIC_HANDOFF.md`](SKL2_CMETRIC_HANDOFF.md), [`docs/METAL_BACKEND.md`](METAL_BACKEND.md)

## 1. Executive Snapshot

This branch brings the Apple Silicon Metal 4.0 execution stack (`skl2c --arch metal4.0` + DRY C11 device stage drivers + Thunderbolt 5 collective transport) to full 56-model RAIS v1.2 structural parity and live M5 Ultra cluster execution:

| Area | Current State on `feat/metal-m5u-tb5-rdma` | Verification Receipt / Gate | Next Milestone |
| :--- | :--- | :--- | :--- |
| **`skl2c --arch metal4.0`** | **Complete (`SKL2M1` MSL bundle)** | [`tests/test_skl2_metal.py`](../tests/test_skl2_metal.py) + live M5U `NormSkl2_m5u.skl2bin` (`790 KiB`) | Lower `hmma`/`qmma`/`omma` to `simdgroup_matrix` / Metal 4 tensor ops |
| **Metal 4.0 Kernel & Device Gates** | **`308 / 308 PASS` on live M5 Ultra (`m5u1`)** | `test_metal_kernels` (`linear_routed_nvfp4` err/tol `0.000`), `test_device_contract_metal`, `test_metal_bf16_convert` | Maintain `0.000` gate parity across multi-rank stage runs |
| **56-Model RAIS v1.2 Stage Coverage** | **`56 / 56` wired (`TP={1,2,4,8}`, `TP=7` rejected)** | [`tests/test_metal_all56_stages.py`](../tests/test_metal_all56_stages.py) (`RunTeacher` row-stride + `KeepRows` verified) | Stage `.pack` shards on M5U nodes (`0/56 -> 56/56` live runs) |
| **TB5 Multi-Node Collective (`m5u1..m5u7`)** | **End-to-end `TP=2, 4, 7` PASS (LAN TCP fallback)** | [`tests/test_tb5_rdma_wave.py`](../tests/test_tb5_rdma_wave.py) + live `tb5_allreduce_bench` (`6.23 / 8.26 / 2.64 Gbps` @ `64 MiB`) | Fix `rdma_enX` `Tb5PostRecv` `rc=-12` (`-ENOMEM`) for native 80 Gbps TB5 RDMA |
| **7x M5 Ultra RAIS v1.2 Scorecard** | **Converter & `7x-m5-ultra` profile wired (`null` live score)** | [`tests/test_metal_to_rais_jsonl.py`](../tests/test_metal_to_rais_jsonl.py) (`covered_rais=28.86` fixture gate) | First live `score_7xm5u.json` receipt once `.pack` shards land |
| **Authored Code-Size Ceilings** | `inference=166,445`, `skl2=34,095`, `tools=41,837`, `total=243,705` | [`tests/test_code_size.py`](../tests/test_code_size.py), `max CCN = 65` ([`tests/test_complexity_ceiling.py`](../tests/test_complexity_ceiling.py)) | Ratchet flat or downward (`0` headroom on `feat/metal-m5u-tb5-rdma`) |

## 2. Architecture & Source Map

### A. `skl2` Metal 4.0 Compiler Backend (`--arch metal4.0`)
- [`skl2/compiler_c/sklc_metal.c`](../skl2/compiler_c/sklc_metal.c), [`skl2/compiler_c/skl2c_main.c`](../skl2/compiler_c/skl2c_main.c), [`skl2/compiler_c/sklc_elf.c`](../skl2/compiler_c/sklc_elf.c), [`skl2/compiler_c/skl2_common.h`](../skl2/compiler_c/skl2_common.h):
  - Lowers `.skl2` ASTs to Metal Shading Language (MSL) packaged in `SKL2M1` `.skl2bin` bundles with parameter layout manifests (`offset`, `size`, `is_ptr`, `is_blob`), static/dynamic `threadgroup` shared-memory sizing, and device spill buffers (`> 24 KiB` static SMEM spills cleanly to `_smem_spill [[buffer(1)]]`).
  - Supports warp/subwarp primitives (`simd_shuffle`, `simd_shuffle_xor`, `simd_sum`, `simd_max`, `simd_or` ballot, `oct_*` / `quad_*`), async `ldgsts128` / `tma_load_2d` / `mbar_*` parity emulation, 32-bit and 64-bit device atomics (`add`, `max`, `exch`, `cas`, `bf16x2`), and `hmma16816_bf16` / `hmma1688_tf32` / `qmma_mxf8` / `omma_mxf4`.

### B. Metal 4.0 Runtime & Hand-Written Kernel Library
- [`runtime/device/metal/device_metal.m`](../runtime/device/metal/device_metal.m):
  - Unified-memory `MTLStorageModeShared` buffer allocation exposing zero-copy host pointers via `SparkDeviceHostOf`, runtime `.metallib` / bundled MSL source compilation (`MTLLanguageVersion4_0` with fallback), and `SKL2M1` kernel loading.
- [`inference/kernels/metal/`](../inference/kernels/metal):
  - Updated `attention.metal`, `collective.metal`, `elementwise.metal`, `gemm.metal`, `gemv.metal`, `hyper.metal`, `indexer.metal`, `kernel_params.h`, `ngram.metal`, `norm.metal`, `recurrent.metal`, and `sample.metal`.
  - **Key numerical fix verified on M5 Ultra silicon**: `spark_gemv_nvfp4_routed` in [`inference/kernels/metal/gemv.metal`](../inference/kernels/metal/gemv.metal) loads per-expert global scale and group E4M3 scales in packed layout order (`global[expert]` + `scale[row, group]`), bringing all three `linear_routed_nvfp4` shapes in [`tests/test_metal_kernels.c`](../tests/test_metal_kernels.c) to `0.000` worst error/tolerance (`308/308` tests passing).

### C. All 56 RAIS v1.2 Model Device Stages (`TP={1,2,4,8}`)
- Shared DRY runners: [`inference/runner/device_stage_model.c`](../inference/runner/device_stage_model.c), [`inference/runner/device_stage_runner.c`](../inference/runner/device_stage_runner.c), [`inference/runner/device_serving_runner.c`](../inference/runner/device_serving_runner.c), [`inference/runner/device_layers.c`](../inference/runner/device_layers.c), [`inference/runner/device_ops.c`](../inference/runner/device_ops.c), and CLI harness [`tools/metal_stage_run.c`](../tools/metal_stage_run.c).
- 15 newly added device stages + 10 updated multi-TP device stages cover every model in [`site/models-catalog.json`](../site/models-catalog.json):
  - **New device stages**: `beam` (`beam_device_stage.c`), `dsv4_pro` (`dsv4_pro_device_stage.c`), `ergo` (`ergo_device_stage.c`), `ernie55` (`ernie55_device_stage.c`), `gigachat4` (`gigachat4_device_stage.c`), `hy4_flash` (`hy4_flash_device_stage.c`), `inkling2` (`inkling2_device_stage.c`), `keye_vl` (`keye_vl_device_stage.c`), `longcat` (`longcat_device_stage.c`), `minimax_m3` (`minimax_m3_device_stage.c`), `mistral4` (`mistral4_device_stage.c`), `muse_spark` (`muse_spark_device_stage.c`), `nemotron_h` (`nemotron_h_device_stage.c`), `raon1` (`raon1_device_stage.c`), and `step5` (`step5_device_stage.c`).
  - **Updated device stages**: `dsv41_flash` (including `D41KeepRows` speculative tree KV compaction), `gemma4`, `glm52`, `glm5_next`, `hy4`, `k3`, `ling`, `mimo26`, `motif`, and `qwen38`.
  - Every model supports `TP in {1, 2, 4, 8}` and explicitly rejects non-power-of-two `TP=7`.

### D. Thunderbolt 5 Collective & RDMA Engine
- [`inference/runner/device_collective_tb5.c`](../inference/runner/device_collective_tb5.c) & [`tools/tb5_allreduce_bench.c`](../tools/tb5_allreduce_bench.c):
  - Zero-copy unified-memory staging (`SparkDeviceHostOf`) when buffers reside in `SPARK_DEVICE_SPACE_SHARED_COHERENT`.
  - Parses `/etc/sparkpipe/m5u_rdma_topology.json` (or `SPARK_TB5_TOPOLOGY_JSON`) to map logical node hostnames / LAN IPs to per-chord `/30` TB5 interfaces and `rdma_enX` verbs devices, with two-phase `K8 - e` missing-chord relay striping (`SPARK_TB5_MISSING_CHORD=u:v`).
  - Dynamically `dlopen`s `librdma.dylib` / `libibverbs.dylib` with zero compile-time library dependency and falls back cleanly to non-blocking `TCP_NODELAY` `poll()` sockets when any peer lacks an active RDMA QP.

## 3. Live 7x M5 Ultra Hardware Findings & Ranked Next Steps

### Priority 1 — Unblock Native 80 Gbps `AppleThunderboltRDMA` (`fail=recv rc=-12`)

Live diagnostics across `m5u1..m5u7` uncovered four macOS `AppleThunderboltRDMA` behaviors (three already fixed in `feat/metal-m5u-tb5-rdma`, one final step remaining):

1. **RDMA-mode TB5 interfaces drop IPv4/TCP (Fixed)**:
   - When `rdma_ctl` enables RDMA on TB5 ports (`en2..en7`, `UP,RUNNING`, MTU `9000` with `/30` IPv4 assigned), macOS drops IP/ICMP/TCP packets (`100%` packet loss on `/30` IPs). Blocking `connect()` previously hung for the 75–90 s macOS TCP SYN timeout.
   - `Tb5DialHost` / `Tb5ConnectPeer` now uses non-blocking `connect()` + `350 ms` `poll()` (3 retries on `/30` IP) and automatically falls back to `fallback_ips` (10 GbE LAN) for the TCP control/handshake channel while keeping `ctx->rdma_devs[peer]` (`rdma_enX`) for RDMA data QPs.
2. **macOS SDK `infiniband/verbs.h` ABI alignment (Fixed)**:
   - `sizeof(struct ibv_send_wr) == 128` (`Tb5IbvSendWr.pad[11]`).
   - `sizeof(struct ibv_qp_attr) == 144` (8-byte aligned because `union ibv_gid` contains `uint64_t` members; fixed via `typedef union Tb5IbvGid { uint8_t raw[16]; uint64_t u64[2]; } Tb5IbvGid;`, fixing the prior 140-byte truncation).
3. **`AppleThunderboltRDMA` QP state transition order (Fixed)**:
   - Matching Apple's `jaccl::Connection` (`link_layer == 100`, `qp_type = 3` UC, `sgid_index = 1`, `path_mtu = 3` = `1024 B`, 4096 B send frame alignment), `Tb5NegotiateRdmaPeer` transitions `INIT (mask=0x39)` -> `RTR (mask=0x101181)` -> `RTS (mask=0x10001)` **before** posting receive WRs.
4. **Remaining root-caused blocker — `Tb5PostRecv` returns `rc = -12` (`-ENOMEM`)**:
   - With the 144-byte `Tb5IbvQpAttr` and post-RTS ordering deployed, live `tb5_bench` (`TP=2` on `m5u1..m5u2`) logged:
     ```text
     tb5_rdma r=0 p=1 dev=rdma_en2 fail=recv rc=-12 err=2 loc=1 rem=1 qpt=3 tb=1 sgid=1 mtu=3/3
     ```
   - Notice what **succeeded (`rc = 0`)**: `ibv_open_device("rdma_en2")`, `ibv_alloc_pd`, `ibv_create_cq(64)`, `ibv_reg_mr` (`4` send + `8` recv `512 KiB` page-aligned slots), `ibv_create_qp` (`qp_type = 3` UC), `ibv_modify_qp(INIT)`, `ibv_modify_qp(RTR)`, and `ibv_modify_qp(RTS)`.
   - The failure occurs inside the post-RTS loop `for (s = 0; s < TB5_RDMA_RQ_SLOTS; s++) Tb5PostRecv(...)` with `-12` (`-ENOMEM`), causing clean fallback to 10 GbE LAN TCP (`64 MiB` allreduce baseline: `TP=2` `86.1 ms` / `6.23 Gbps`, `TP=4` `97.4 ms` / `8.26 Gbps`, `TP=7` `348.5 ms` / `2.64 Gbps`).
   - **Exact fix procedure**:
     1. Log which slot index `s` fails in `Tb5PostRecv`, along with `qia.cap.max_recv_wr`, `qia.cap.max_send_wr`, `qia.cap.max_recv_sge` (mutated in-place by `ibv_create_qp`) and `pa.max_msg_sz` from `ibv_query_port`.
     2. Check whether `AppleThunderboltRDMA` rejects `rs.length = TB5_RDMA_SLOT` (`524,288` B > `pa.max_msg_sz` or > UC MTU/ring buffer limit) or caps `max_recv_wr < 8` (when `qia.cap = {32, 32, 1, 1, 0}` is clamped by the driver).
     3. Clamp per-WR slot size to `min(TB5_RDMA_SLOT, pa.max_msg_sz)` (or `64 KiB` / `16 KiB` matching `jaccl::MeshGroup::allocate_buffers`) and `rq_slots = min(TB5_RDMA_RQ_SLOTS, qia.cap.max_recv_wr)`, then re-run:
        ```bash
        bash tools/devcycle/m5u_door.sh enqueue tb5_bench 2 48300 0 none
        ```
     4. Verify `tb5_rdma ... fail=` disappears, `IOConnectUnmapMemory failed` vanishes, and `TP=2, 4, 7` `64 MiB` bus bandwidth jumps from `4–8 Gbps` (10 GbE TCP) to `40–70+ Gbps` (Thunderbolt 5 RDMA).

### Priority 2 — Stage `.pack` Shards Onto M5 Ultra Nodes (`0/56 -> 56/56` Live RAIS Bring-Up)

All 56 models currently exit cleanly with `exit_code: 2` (`reason: "pack_missing"`).

1. **TP degree mapping on 7 vs. 8 M5 Ultra nodes**:
   - Every SparkPipe device stage requires `TP in {1, 2, 4, 8}`.
   - On the 7-node `7x-m5-ultra` fleet (~`512 GiB` unified RAM/node), [`tools/devcycle/m5u_fleet_validate.sh`](../tools/devcycle/m5u_fleet_validate.sh) (`plan_model_execution`) maps models by total weight footprint:
     - `<= 150 GiB` -> `TP=1`
     - `150..340 GiB` -> `TP=2`
     - `> 340 GiB` -> `TP=4` (with `--stream-weights` automatically enabled when `weight_gib / tp > 180 GiB`)
   - Running `--all --parallel-pack` packs all 7 nodes concurrently without overlap: `TP=4` models run on nodes `0..3` (`port 47100`), `TP=2` models on nodes `4..5` (`port 47200`), and `TP=1` models on node `6` (`port 47300`). Once an 8th M5 Ultra node joins (`8x-m5-ultra`), `TP=8` unlocks full-fleet execution (including `SPARK_TB5_MISSING_CHORD=u:v` if one TB5 cable chord is absent).
2. **Pack staging convention**:
   - Stage sharded packs using `sparkcp` (see [`docs/FLEET_COPY.md`](FLEET_COPY.md)) into `~/models/<slug>.tp<TP>/*rank0{0..TP-1}.pack` (or `/opt/sparkpipe/models/`) on the corresponding M5 Ultra ranks.
   - Start with 2–3 fast `TP=1` / `TP=2` smoke models (`qwen3.8-27b`, `gemma-4-31b`, `deepseek-v4.1-flash`) via:
     ```bash
     bash tools/devcycle/m5u_door.sh enqueue validate_model qwen3.8-27b --tp 1
     bash tools/devcycle/m5u_door.sh enqueue score
     ```

### Priority 3 — High-ROI Metal 4.0 Kernel & Collective Optimizations

Once native TB5 RDMA and initial `.pack` scores are live, rank improvements by `dRAIS` from `score_7xm5u.json` (`fleet_roi_top`):

1. **`simdgroup_matrix` / Metal 4 Tensor Ops in [`skl2/compiler_c/sklc_metal.c`](../skl2/compiler_c/sklc_metal.c)**:
   - `skl2_hmma16816_bf16`, `skl2_hmma1688_tf32`, `skl2_qmma_mxf8`, and `skl2_omma_mxf4` currently execute lane-exact `simd_shuffle` + scalar `fma` loops for 100% bit/numerical bring-up fidelity. Lowering `16x8x16` warp tiles onto Apple GPU `simdgroup_matrix<float, 8, 8>` / `bfloat` hardware matrix units is the single largest `P4` prefill and `P3` batch throughput multiplier across `.skl2`-backed kernels.
2. **Direct Unified-Memory `ibv_reg_mr` in [`inference/runner/device_collective_tb5.c`](../inference/runner/device_collective_tb5.c)**:
   - `Tb5Exchange` already extracts zero-copy unified-memory pointers (`direct_in`, `direct_out`) via `SparkDeviceHostOf`, but `Tb5RdmaWave` still copies slices into pre-registered `512 KiB` `rp->send_buf` / `rp->recv_buf` MRs. Caching `ibv_reg_mr` over the persistent `SparkDeviceStage` collective arena eliminates both `memcpy`s on the critical decode allreduce path.
3. **Verify-Row & Speculative Tree Throughput (`P2`)**:
   - Audit multi-row speculative tree verification (`rows = 8..32`) in `inference/kernels/metal/gemv.metal` and `gemm.metal` so small-M verify dispatches select simdgroup-tiled GEMM rather than single-row GEMV loops, and fuse compressed-KV gather/attention for MLA/DSA models (`deepseek-v4.1-flash`, `deepseek-v4-pro`, `kimi-k3.1-pro`, `glm-5.3`).

## 4. Offline `.door` Watcher Workflow & Hard Repository Gates

### A. Host Watcher & Offline `.door` Queue
Cluster commands are executed asynchronously by the host `LaunchAgent` (`ai.sparkpipe.m5u-watcher`, running [`tools/devcycle/m5u_fleet_watcher.sh`](../tools/devcycle/m5u_fleet_watcher.sh)), which reads cluster node topology from the sibling `datacenter` checkout (`datacenter:config/m5u_cluster.json`). Sandboxed or offline agents interact exclusively through [`tools/devcycle/m5u_door.sh`](../tools/devcycle/m5u_door.sh) without network or SSH prompts:

```bash
# 1. Inspect watcher heartbeat, kernel gates, TB5 benchmark summary, and per-model status:
bash tools/devcycle/m5u_door.sh status

# 2. Enqueue targeted cluster jobs (drained every ~3s by ai.sparkpipe.m5u-watcher):
bash tools/devcycle/m5u_door.sh enqueue test_kernels
bash tools/devcycle/m5u_door.sh enqueue tb5_bench 2 48300 0 none
bash tools/devcycle/m5u_door.sh enqueue validate_model qwen3.8-27b
bash tools/devcycle/m5u_door.sh enqueue score

# 3. Install or restart the host LaunchAgent (run once from a regular macOS terminal if daemon_live is false):
bash tools/devcycle/m5u_door.sh install-daemon
```

### B. Mandatory Pre-PR Verification Checklist
Every change to C, Metal, `skl2`, or devcycle scripts must obey all repository laws in [`AGENTS.md`](../AGENTS.md):
- **Zero comments** (`//` or `/* */`) in any `.c`, `.h`, `.m`, `.metal`, `.cu`, `.skl2`, `.sh`, or `Makefile` outside `tests/`.
- **Zero site material** (facility hostnames, LAN/Tailscale IPs, or personal home paths) in `sparkpipe`; keep cluster inventories in `datacenter`.
- **Zero raw byte-multiplier or direct byte-count literals** in `memcpy` / `strncmp` / `SparkDeviceCopy` (`sizeof(...)` only).
- **Tight code-size and complexity ceilings**: `feat/metal-m5u-tb5-rdma` is pinned to exact line counts (`INFERENCE_CEILING = 166,445`, `SKL2_CEILING = 34,095`, `TOOLS_CEILING = 41,837`, `CEILING = 241,905`, `max CCN <= 65`), so compact surrounding lines whenever adding logic.

Run this full offline gate suite before committing or pushing:

```bash
python3 tests/test_no_source_comments.py
python3 tests/test_code_size.py
python3 tests/test_complexity_ceiling.py
python3 tests/test_memory_contracts.py
python3 tests/test_python_syntax.py
python3 tests/test_ci_lanes.py
python3 tests/test_sources_exist.py
python3 tests/test_unlinked_components.py
python3 tests/test_dry_law.py
python3 tests/test_device_neutral.py
python3 tests/test_must_work_targets.py
python3 tools/hosted_release_gate.py shrink origin/main
bash tools/source_package_gate.sh HEAD

# Metal / SKL2 / TB5 / RAIS unit gates:
python3 tests/test_skl2_metal.py
python3 tests/test_tb5_rdma_wave.py
python3 tests/test_metal_all56_stages.py
python3 tests/test_metal_to_rais_jsonl.py
```

When pushing or opening/updating a PR from a non-sandboxed terminal, always authenticate through [`tools/sparkpipe_github_pat.sh`](../tools/sparkpipe_github_pat.sh) so the `sparkpipe` identity is used against `origin`:

```bash
tools/sparkpipe_github_pat.sh gh api user --jq .login   # expected: sparkpipe
tools/sparkpipe_github_pat.sh git push -u origin feat/metal-m5u-tb5-rdma
tools/sparkpipe_github_pat.sh gh pr create --repo sparkpipe/sparkpipe --base main --head feat/metal-m5u-tb5-rdma
```
