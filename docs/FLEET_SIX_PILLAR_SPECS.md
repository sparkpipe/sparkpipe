# SparkPipe & Centaur Fleet Operational Specifications (`BH_V_SPEC`)

Authoritative zero-ambiguity operational specifications for Family `F` (`F1..F10`) and coupled deployment/swapper invariants (`E4`, `E31..E34`, `T6`, `M12`). Every threshold in `tools/fleet/ops_hardware_policy.json` and `tools/devcycle/spark_fleet_pillars.h` is defined below with zero undocumented magic constants.

## 1. Brickproof Zero-CUDA, Zero-RAID & Zero-Symlink Baseline (`F1`, `F2`)

1. **Fleet Scope:** Applies across all `208` Spark GB10 nodes (`192` datacenter Sparks across `pod_1_2`..`pod_b_c` + `16` office `fleet0` Sparks, accounting for RMA/OOBE roster guards and `3` Lenovo GB10 helpers `lenovo7..lenovo9`), `8` Apple M5 Ultras (`m5u0..m5u7`), `100G` Spine nodes (`quad5090-1`, `quad5090-2`, `rtx5090`), and cold-tier `omen5090`.
2. **Zero-CUDA & Zero-RAID Gate (`fleet_verify_node_baseline`):**
   - `cuda_lib_count == 0`: ELF `DT_NEEDED`, `/proc/<pid>/maps`, and deployment receipts carry zero references to `libcuda`, `libcudart`, `libcublas`, `libnvrtc`, or `libnccl`. All GPU compute executes via Direct-NVRM + `SKL2` (`sm_121a` / `sm_120a`) or Metal 4 (`m5u0..m5u1`).
   - `raid_mount_count == 0`: Hot serving, weight packs, and staging roots never mount or traverse MD/RAID5 cold volumes.
   - **Boot & Memory Guards:** `multi-user.target` default (`plymouth-quit-wait.service` masked); vendor OTA/firmware units masked or drop-in disabled (`dgx-dashboard-admin.service`, `nvidia-spark-mlnx-firmware-manager.service`); `spark-dma-guard` armed; SBSA watchdog `10m`/`5m`; key-only SSH on `:22` and `:2222` (`>= 2` user keys + root recovery key); `hugepages_1g >= 104`; `mem_total_kb >= 127,000,000`; `vm.dirty_bytes <= 4,096 MiB` (`> 0`); `vm.dirty_background_bytes <= 512 MiB` (`> 0`).
3. **Zero-Symlink & Zero-Hardlink Data Rule (`fleet_verify_no_symlinks`):**
   - Every data, pack, manifest, scratch, or release artifact path must be canonical absolute (`is_absolute == 1`, `has_parent_traversal == 0`), carry `hardlink_nlink == 1`, and carry `symlink_hops == 0` with a verified 64-hex SHA-256 digest (`has_sha256_digest == 1`).
   - The sole permitted symbolic link (`symlink_hops == 1`) is a system toolkit's own alias strictly outside all data, lane, scratch, and release roots (`is_system_toolkit_alias == 1 && inside_data_or_release_root == 0`).

## 2. Unified Hardware & Cgroup Reservation Ledger (`F3`, `E31`, `E32`)

1. **Single Authoritative Capacity Ceiling (`spark_ledger_reserve`, `spark_ledger_audit_live`):**
   - Per-Spark reservable memory ceiling is `SP_SPARK_RESERVABLE_MIB = 114,688 MiB` (`122,880 MiB` minimum host total minus `8,192 MiB` OS/driver headroom).
   - Both transient `spark_queue` jobs (`1 <= ttl_sec <= 900`, i.e. `<= 15 min`) and persistent serving engines (`is_persistent_engine == 1`) allocate from the same `queue_mem_mib + persistent_mem_mib <= 114,688 MiB` budget and disjoint 64-bit `port_conflict_mask`.
   - An empty queue (`active_queue_jobs == 0`) never implies idle hardware when `persistent_mem_mib > 0` or `untracked_gpu_procs > 0`.
2. **Device-Lifetime-Verified Release & Timeout Fencing (`spark_ledger_release_verified`, `fleet_cgroup_reconcile_ledger`):**
   - Releasing a reservation requires matching `owner_generation == ledger.generation`, `cgroup_procs_alive == 0`, `active_device_ops == 0`, and `observation_timed_out == 0`.
   - If `observation_timed_out != 0`, `cgroup_procs_alive != 0`, `active_device_ops != 0`, or `orphan_device_ops != 0`, the ledger refuses to free memory and transitions immediately to `fenced = 1` until operator/doctor reconciliation completes.

## 3. Zero-Drift Release `MANIFEST` Provenance & Independent Gates (`F4`, `E33`, `E34`)

1. **Cryptographic Provenance (`spark_manifest_verify_digest`, `fleet_verify_release_manifest`):**
   - Every deployment and `spark_queue.py sync` build requires `worktree_dirty == 0`, `touches_refactor_freeze == 0` (`/opt/sparkpipe` and `/srv/workspace/*` untouched), `is_copied_hotpatch == 0`, a lowercase 40-hex `git_commit_hex`, and exact 64-hex lowercase SHA-256 matches on both `MANIFEST` (`manifest_digest`) and weight packs (`pack_digest`) with `artifact_bytes > 0`.
2. **Independent Parallel Qualification (`fleet_verify_independent_gates`):**
   - GitHub CI gates (`ci_gate_pass`) and pinned Spark hardware tests (`spark_hw_gate_pass`) execute in parallel without serializing hardware testing behind merge; promotion requires `ci_gate_pass == 1 && spark_hw_gate_pass == 1 && serial_waiver_attempted == 0`.

## 4. Monotonic Thermal, NVMe, Breaker & `2,000 MHz` Power-Cap Contract (`F5`, `E4`)

| Parameter | Canonical Value | Enforcement & Transition Contract |
| --- | --- | --- |
| `spark_gpu_clock_cap_mhz` | `2,000 MHz` (`[1,500..2,000]`) | Mandatory runtime & soak GPU clock ceiling; `> 2,000 MHz` rejected (`E4`, `F5`). |
| `gb10_hysteresis_recover_c` | `88.0 C` (`880 dc`) | Cooling hysteresis floor required before exiting `PREEMPT_SHED` (or `HARD_CUTOFF` with `explicit_reset == 1`). |
| `gb10_preempt_shed_c` | `91.0 C` (`910 dc`) | Enters `PREEMPT_SHED`: blocks new admission (`admit_new_work = 0`), sheds background jobs (`shed_background = 1`), steps target clock to `1,500 MHz`. |
| `gb10_thermal_cutoff_c` | `93.0 C` (`930 dc`) | Enters latched `HARD_CUTOFF`: triggers immediate workload stop (`emergency_stop = 1`, `target_clock_mhz = 0`); retired `72.0 C` clamp rejected. |
| `gb10_vbios_max_operating_c` | `95.0 C` (`96.0 C` Lenovo) | Hardware VBIOS `T.Limit`; `tlimit_margin_dc <= 0` immediately trips `HARD_CUTOFF`. |
| `nvme_composite_guard_c` / `wctemp` | `70.0 C` / `83.0 C` | `nvme_composite_dc >= 700` or `nvme_wctemp_dc >= 830` immediately trips `HARD_CUTOFF`. |
| `dc_spark_breaker_ceiling_kw` | `120.0 kW` (`1,200 dkw`) | Aggregate `single_hot_tunnel` (`pod_1_2`..`pod_b_c`) wall power `< 120.0 kW` (`< 150.0 kW` facility). |
| `disk_utilization_ceiling_pct` | `85.00%` (`8,500 bp`) | Root `/` utilization ceiling across all fleet and Spine hosts. |

## 5. Dual-Slot `< 1.8 s` (`<= 1,800 ms`) Atomic Weight-Flip State Machine (`T6`)

1. **Slots & Invariants (`spark_actor_slot_flip`):**
   - Each actor/serving slice maintains two physical weight slots `slot in {0, 1}` with one `active_slot`, `active_pack_hash`, `active_generation`, and monotonic `rollback_count`.
2. **Transition Law:**
   - **Stage:** Candidate pack stages exclusively into `inactive_slot = 1 - active_slot` while `active_slot` continues serving undisturbed.
   - **Verify:** Commit preconditions require `target_slot == 1 - active_slot`, `expected_shards > 0`, `staged_shards == expected_shards`, `checksum_verified == 1`, `quiesce_verified == 1`, `candidate_pack_hash != 0`, and `flip_elapsed_ms <= 1,800 ms`.
   - **Atomic Commit vs. Rollback:** When all preconditions hold, `(active_slot, active_pack_hash, active_generation)` transitions atomically to `(1 - active_slot, candidate_pack_hash, active_generation + 1)`. On any violation (partial shard transfer, SHA-256 mismatch, unquiesced lane, or `flip_elapsed_ms > 1,800 ms`), `rollback_count` increments by `1` and `(active_slot, active_pack_hash, active_generation)` remains bit-identical to its pre-flip state (`0` half-loaded weight exposure).

## 6. `omen5090` Cold-Archival Isolation Protocol (`F6`, `M12`)

1. **Zero Hot Listeners (`fleet_verify_omen5090_cold`):** `omen5090` maintains `hot_serving_listeners == 0`, `mcp_listeners == 0`, `draftd_listeners == 0`, `spine_100g_routes == 0`, and `unexpected_tcp_ports == 0` (only SSH `:22`, local DNS `:53`, and Tailscale control sockets permitted).
2. **`flock`-Serialized `dcraid5` Sync (`memcore_cold_archive_flock_sync`):** Cold `.zst` CAS archival onto `omen5090` `dcraid5` proceeds iff `omen_hot_listeners == 0`, `flock_exclusive_held == 1`, `active_writers == 0`, `zst_digest_verified == 1`, `is_append_only == 1`, and `seq_id > last_seq_id`.

## 7. Production Lane Fencing, M5-Ultra Partition & Tool-Mediator MCP (`F7`, `F8`, `F9`, `F10`)

1. **Protected Lanes (`fleet_policy_check_protected_lanes`):** Physical `Fleet 5` (`ciscob` odd ports, `kllm-5.4-fleet5`) and static serving leases block soak/disruptive preemption; `lenovo9` (`pod_b_c`, `Table_11`) blocks high-intensity prefill (`high_intensity_prefill_allowed = false`).
2. **M5-Ultra Role Partition (`fleet_schedule_apple_role`):** `m5u0..m5u1` (`idx in {0, 1}`) accept only `SP_M5U_WORK_SKL2_METAL` (`1`); `m5u2..m5u7` (`idx in {2..7}`) accept only `SP_M5U_WORK_PLANEC_FORMAL` (`2`).
3. **Audited Tool-Mediator MCP & Bounded Telemetry (`mcp_mediator_dispatch_audited`, `mcp_shadow_manager_emit_digest`):** Rejects unleased, expired (`now_sec > lease_expiry_sec`), `refactor_freeze`-touching, or sealed-referee-touching dispatches; replays of `(seq_id, req_hash)` return the cached tamper-evident `receipt_hash` with `replayed = 1` and `0` extra side effects; shadow-manager digests clamp deterministically to `<= 960` UTF-8 bytes.
