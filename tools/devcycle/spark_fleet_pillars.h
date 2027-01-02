#ifndef SPARKPIPE_FLEET_PILLARS_H
#define SPARKPIPE_FLEET_PILLARS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SP_FLEET_OK 0
#define SP_FLEET_ERR_ARG (-1)
#define SP_FLEET_ERR_BASELINE (-2)
#define SP_FLEET_ERR_SYMLINK (-3)
#define SP_FLEET_ERR_LEDGER (-4)
#define SP_FLEET_ERR_RELEASE (-5)
#define SP_FLEET_ERR_MANIFEST (-6)
#define SP_FLEET_ERR_BUDGET (-7)
#define SP_FLEET_ERR_THERMAL (-8)
#define SP_FLEET_ERR_COLD_ISO (-9)
#define SP_FLEET_ERR_LANE_FENCE (-10)
#define SP_FLEET_ERR_M5U_ROLE (-11)
#define SP_FLEET_ERR_MCP_AUDIT (-12)
#define SP_FLEET_ERR_GATE_SPLIT (-13)
#define SP_FLEET_ERR_SWAP_ROLLBACK (-14)

#define SP_SPARK_MIN_HUGEPAGES_1G 104u
#define SP_SPARK_MIN_MEMTOTAL_KB 127000000ULL
#define SP_SPARK_MAX_DIRTY_MIB 4096u
#define SP_SPARK_MAX_DIRTY_BG_MIB 512u
#define SP_SPARK_RESERVABLE_MIB 114688u
#define SP_SPARK_HOST_TOTAL_MIN_MIB 122880u
#define SP_SPARK_MAX_TASK_TTL_SEC 900u
#define SP_SPARK_GPU_CLOCK_CAP_MHZ 2000u
#define SP_SPARK_GPU_CLOCK_MIN_MHZ 1500u
#define SP_THERM_HYST_RECOVER_DC 880
#define SP_THERM_PREEMPT_SHED_DC 910
#define SP_THERM_HARD_CUTOFF_DC 930
#define SP_THERM_RETIRED_CUTOFF_DC 720
#define SP_NVME_GUARD_CUTOFF_DC 700
#define SP_NVME_WCTEMP_STOP_DC 830
#define SP_DC_SPARK_BREAKER_DKW 1200u
#define SP_FACILITY_BREAKER_DKW 1500u
#define SP_DISK_CEILING_BP 8500u
#define SP_DUAL_SLOT_MAX_FLIP_MS 1800u
#define SP_MCP_MAX_DIGEST_BYTES 960u

#define SP_THERM_NORMAL 0u
#define SP_THERM_PREEMPT_SHED 1u
#define SP_THERM_HARD_CUTOFF 2u

#define SP_M5U_WORK_SKL2_METAL 1u
#define SP_M5U_WORK_PLANEC_FORMAL 2u

typedef struct {
    uint64_t mem_total_kb;
    uint32_t cuda_lib_count;
    uint32_t raid_mount_count;
    uint32_t hugepages_1g;
    uint32_t dirty_bytes_mib;
    uint32_t dirty_bg_mib;
    uint8_t headless_multi_user;
    uint8_t ota_units_masked;
    uint8_t dma_guard_armed;
    uint8_t watchdog_armed;
    uint8_t ssh_key_only_22_2222;
} SparkNodeBaselineCheck;

typedef struct {
    uint32_t symlink_hops;
    uint32_t hardlink_nlink;
    uint8_t is_absolute;
    uint8_t has_parent_traversal;
    uint8_t has_sha256_digest;
    uint8_t is_system_toolkit_alias;
    uint8_t inside_data_or_release_root;
} SparkSymlinkPathCheck;

typedef struct {
    uint64_t generation;
    uint64_t port_conflict_mask;
    uint32_t queue_mem_mib;
    uint32_t persistent_mem_mib;
    uint16_t active_queue_jobs;
    uint16_t active_persistent_engines;
    uint8_t fenced;
} SparkFleetNodeLedger;

typedef struct {
    uint64_t port_mask;
    uint32_t mem_mib;
    uint32_t ttl_sec;
    uint8_t is_persistent_engine;
} SparkLedgerReq;

typedef struct {
    uint32_t host_total_mib;
    uint32_t observed_cgroup_mib;
    uint16_t untracked_gpu_procs;
    uint16_t orphan_device_ops;
    uint8_t observation_timed_out;
    uint8_t queue_cgroup_empty;
} SparkLiveCgroupObs;

typedef struct {
    uint64_t owner_generation;
    uint64_t released_port_mask;
    uint32_t released_mem_mib;
    uint16_t cgroup_procs_alive;
    uint16_t active_device_ops;
    uint8_t is_persistent_engine;
    uint8_t observation_timed_out;
} SparkReleaseEvidence;

typedef struct {
    char expected_sha256[65];
    char observed_sha256[65];
    uint64_t artifact_bytes;
} SparkManifestDigestCheck;

typedef struct {
    char git_commit_hex[41];
    SparkManifestDigestCheck manifest_digest;
    SparkManifestDigestCheck pack_digest;
    uint8_t worktree_dirty;
    uint8_t touches_refactor_freeze;
    uint8_t is_copied_hotpatch;
} SparkReleaseAuditInput;

typedef struct {
    uint32_t hugepages_1g;
    uint32_t disk_used_bp;
    uint32_t gpu_clock_cap_mhz;
    uint32_t dc_breaker_dkw;
    uint32_t facility_breaker_dkw;
    int32_t configured_cutoff_dc;
    uint8_t hidden_debug_clamp;
} SparkDeploymentBudget;

typedef struct {
    int32_t gpu_temp_dc;
    int32_t tlimit_margin_dc;
    int32_t nvme_composite_dc;
    int32_t nvme_wctemp_dc;
    uint32_t gpu_clock_cap_mhz;
    uint32_t dc_breaker_dkw;
    uint32_t facility_breaker_dkw;
    uint8_t explicit_reset;
} SparkThermalSample;

typedef struct {
    uint32_t next_state;
    uint32_t target_clock_mhz;
    uint8_t admit_new_work;
    uint8_t shed_background;
    uint8_t emergency_stop;
} SparkThermalDecision;

typedef struct {
    uint32_t hot_serving_listeners;
    uint32_t mcp_listeners;
    uint32_t draftd_listeners;
    uint32_t spine_100g_routes;
    uint32_t unexpected_tcp_ports;
} SparkOmenColdAudit;

typedef struct {
    uint64_t last_seq_id;
    uint64_t committed_cas_objects;
    uint32_t active_writers;
} SparkColdArchiveState;

typedef struct {
    uint64_t seq_id;
    uint32_t omen_hot_listeners;
    uint8_t flock_exclusive_held;
    uint8_t zst_digest_verified;
    uint8_t is_append_only;
} SparkColdSyncReq;

typedef struct {
    uint8_t is_fleet5_node;
    uint8_t has_protected_lease;
    uint8_t is_prefill_excluded_node;
    uint8_t is_disruptive_or_soak;
    uint8_t is_high_intensity_prefill;
} SparkProtectedLaneReq;

typedef struct {
    uint64_t last_seq_id;
    uint64_t last_req_hash;
    uint64_t last_receipt_hash;
    uint64_t side_effect_count;
} SparkMcpMediatorState;

typedef struct {
    uint64_t seq_id;
    uint64_t req_hash;
    uint64_t now_sec;
    uint64_t lease_expiry_sec;
    uint8_t lease_valid;
    uint8_t touches_refactor_freeze;
    uint8_t touches_sealed_referee;
} SparkMcpDispatchReq;

typedef struct {
    uint64_t receipt_hash;
    uint64_t side_effect_count;
    uint8_t replayed;
} SparkMcpDispatchOut;

typedef struct {
    uint64_t digest_seq;
    uint32_t emitted_bytes;
    uint8_t clamped;
    char payload[SP_MCP_MAX_DIGEST_BYTES + 1u];
} SparkMcpDigestFrame;

typedef struct {
    uint64_t active_generation;
    uint64_t active_pack_hash;
    uint32_t active_slot;
    uint32_t rollback_count;
} SparkDualSlotState;

typedef struct {
    uint64_t candidate_pack_hash;
    uint32_t target_slot;
    uint32_t expected_shards;
    uint32_t staged_shards;
    uint32_t flip_elapsed_ms;
    uint8_t checksum_verified;
    uint8_t quiesce_verified;
} SparkDualSlotFlipReq;

int32_t fleet_verify_node_baseline(const SparkNodeBaselineCheck *chk);
int32_t fleet_verify_no_symlinks(const SparkSymlinkPathCheck *chk);
int32_t spark_ledger_reserve(SparkFleetNodeLedger *ledger, const SparkLedgerReq *req);
int32_t spark_ledger_audit_live(const SparkFleetNodeLedger *ledger, const SparkLiveCgroupObs *obs);
int32_t spark_ledger_release_verified(SparkFleetNodeLedger *ledger, const SparkReleaseEvidence *ev);
int32_t fleet_cgroup_reconcile_ledger(SparkFleetNodeLedger *ledger, const SparkLiveCgroupObs *obs);
int32_t spark_manifest_verify_digest(const SparkManifestDigestCheck *chk);
int32_t fleet_verify_release_manifest(const SparkReleaseAuditInput *in);
int32_t spark_deployment_validate_budget(const SparkDeploymentBudget *budget);
int32_t fleet_thermal_governor_step(
    uint32_t prev_state,
    const SparkThermalSample *sample,
    SparkThermalDecision *out);
int32_t fleet_verify_omen5090_cold(const SparkOmenColdAudit *audit);
int32_t memcore_cold_archive_flock_sync(
    SparkColdArchiveState *state,
    const SparkColdSyncReq *req);
int32_t fleet_policy_check_protected_lanes(const SparkProtectedLaneReq *req);
int32_t fleet_schedule_apple_role(uint32_t m5u_index, uint32_t work_kind);
int32_t mcp_mediator_dispatch_audited(
    SparkMcpMediatorState *state,
    const SparkMcpDispatchReq *req,
    SparkMcpDispatchOut *out);
int32_t mcp_shadow_manager_emit_digest(
    uint64_t prev_seq,
    const char *raw_text,
    size_t raw_len,
    SparkMcpDigestFrame *out);
int32_t fleet_verify_independent_gates(
    uint8_t ci_gate_pass,
    uint8_t spark_hw_gate_pass,
    uint8_t serial_waiver_attempted);
int32_t spark_actor_slot_flip(
    SparkDualSlotState *state,
    const SparkDualSlotFlipReq *req);

#ifdef __cplusplus
}
#endif

#endif
