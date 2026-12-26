#include <assert.h>
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../../tools/devcycle/spark_fleet_pillars.c"

static void test_f1_brickproof_node_baseline(void) {
    SparkNodeBaselineCheck ok = {
        SP_SPARK_MIN_MEMTOTAL_KB, 0u, 0u, SP_SPARK_MIN_HUGEPAGES_1G,
        SP_SPARK_MAX_DIRTY_MIB, SP_SPARK_MAX_DIRTY_BG_MIB,
        1u, 1u, 1u, 1u, 1u
    };
    SparkNodeBaselineCheck bad;
    assert(fleet_verify_node_baseline(NULL) == SP_FLEET_ERR_ARG);
    assert(fleet_verify_node_baseline(&ok) == SP_FLEET_OK);

    bad = ok; bad.cuda_lib_count = 1u;
    assert(fleet_verify_node_baseline(&bad) == SP_FLEET_ERR_BASELINE);
    bad = ok; bad.raid_mount_count = 1u;
    assert(fleet_verify_node_baseline(&bad) == SP_FLEET_ERR_BASELINE);
    bad = ok; bad.headless_multi_user = 0u;
    assert(fleet_verify_node_baseline(&bad) == SP_FLEET_ERR_BASELINE);
    bad = ok; bad.ota_units_masked = 0u;
    assert(fleet_verify_node_baseline(&bad) == SP_FLEET_ERR_BASELINE);
    bad = ok; bad.dma_guard_armed = 0u;
    assert(fleet_verify_node_baseline(&bad) == SP_FLEET_ERR_BASELINE);
    bad = ok; bad.watchdog_armed = 0u;
    assert(fleet_verify_node_baseline(&bad) == SP_FLEET_ERR_BASELINE);
    bad = ok; bad.ssh_key_only_22_2222 = 0u;
    assert(fleet_verify_node_baseline(&bad) == SP_FLEET_ERR_BASELINE);
    bad = ok; bad.hugepages_1g = 103u;
    assert(fleet_verify_node_baseline(&bad) == SP_FLEET_ERR_BASELINE);
    bad = ok; bad.mem_total_kb = SP_SPARK_MIN_MEMTOTAL_KB - 1ULL;
    assert(fleet_verify_node_baseline(&bad) == SP_FLEET_ERR_BASELINE);
    bad = ok; bad.dirty_bytes_mib = 0u;
    assert(fleet_verify_node_baseline(&bad) == SP_FLEET_ERR_BASELINE);
    bad = ok; bad.dirty_bytes_mib = 4097u;
    assert(fleet_verify_node_baseline(&bad) == SP_FLEET_ERR_BASELINE);
    bad = ok; bad.dirty_bg_mib = 0u;
    assert(fleet_verify_node_baseline(&bad) == SP_FLEET_ERR_BASELINE);
    bad = ok; bad.dirty_bg_mib = 513u;
    assert(fleet_verify_node_baseline(&bad) == SP_FLEET_ERR_BASELINE);
}

static void test_f2_strict_no_symlinks(void) {
    SparkSymlinkPathCheck ok = { 0u, 1u, 1u, 0u, 1u, 0u, 1u };
    SparkSymlinkPathCheck sys_alias = { 1u, 1u, 1u, 0u, 0u, 1u, 0u };
    SparkSymlinkPathCheck bad;
    assert(fleet_verify_no_symlinks(NULL) == SP_FLEET_ERR_ARG);
    assert(fleet_verify_no_symlinks(&ok) == SP_FLEET_OK);
    assert(fleet_verify_no_symlinks(&sys_alias) == SP_FLEET_OK);

    bad = ok; bad.is_absolute = 0u;
    assert(fleet_verify_no_symlinks(&bad) == SP_FLEET_ERR_SYMLINK);
    bad = ok; bad.has_parent_traversal = 1u;
    assert(fleet_verify_no_symlinks(&bad) == SP_FLEET_ERR_SYMLINK);
    bad = ok; bad.hardlink_nlink = 2u;
    assert(fleet_verify_no_symlinks(&bad) == SP_FLEET_ERR_SYMLINK);
    bad = ok; bad.hardlink_nlink = 0u;
    assert(fleet_verify_no_symlinks(&bad) == SP_FLEET_ERR_SYMLINK);
    bad = ok; bad.has_sha256_digest = 0u;
    assert(fleet_verify_no_symlinks(&bad) == SP_FLEET_ERR_SYMLINK);
    bad = ok; bad.symlink_hops = 1u;
    assert(fleet_verify_no_symlinks(&bad) == SP_FLEET_ERR_SYMLINK);
    bad = sys_alias; bad.inside_data_or_release_root = 1u;
    assert(fleet_verify_no_symlinks(&bad) == SP_FLEET_ERR_SYMLINK);
    bad = sys_alias; bad.symlink_hops = 2u;
    assert(fleet_verify_no_symlinks(&bad) == SP_FLEET_ERR_SYMLINK);
}

static void test_f3_e31_e32_resource_ledger_and_cgroup_release(void) {
    SparkFleetNodeLedger l;
    SparkLedgerReq p_req = { 0x03ULL, 80000u, 0u, 1u };
    SparkLedgerReq q_req = { 0x04ULL, 34688u, 900u, 0u };
    SparkLedgerReq bad_req;
    SparkLiveCgroupObs obs = { 122880u, 114688u, 0u, 0u, 0u, 0u };
    SparkLiveCgroupObs bad_obs;
    SparkReleaseEvidence ev;

    memset(&l, 0, sizeof(l));
    assert(spark_ledger_reserve(NULL, &p_req) == SP_FLEET_ERR_ARG);
    assert(spark_ledger_reserve(&l, NULL) == SP_FLEET_ERR_ARG);
    assert(spark_ledger_reserve(&l, &p_req) == SP_FLEET_OK);
    assert(l.persistent_mem_mib == 80000u && l.active_persistent_engines == 1u && l.generation == 1ULL);

    bad_req = q_req; bad_req.ttl_sec = 0u;
    assert(spark_ledger_reserve(&l, &bad_req) == SP_FLEET_ERR_LEDGER);
    bad_req = q_req; bad_req.ttl_sec = 901u;
    assert(spark_ledger_reserve(&l, &bad_req) == SP_FLEET_ERR_LEDGER);
    bad_req = q_req; bad_req.mem_mib = 0u;
    assert(spark_ledger_reserve(&l, &bad_req) == SP_FLEET_ERR_LEDGER);
    bad_req = q_req; bad_req.port_mask = 0x02ULL;
    assert(spark_ledger_reserve(&l, &bad_req) == SP_FLEET_ERR_LEDGER);
    bad_req = q_req; bad_req.mem_mib = 34689u;
    assert(spark_ledger_reserve(&l, &bad_req) == SP_FLEET_ERR_LEDGER);

    assert(spark_ledger_reserve(&l, &q_req) == SP_FLEET_OK);
    assert(l.queue_mem_mib == 34688u && l.active_queue_jobs == 1u && l.generation == 2ULL);

    assert(spark_ledger_audit_live(NULL, &obs) == SP_FLEET_ERR_ARG);
    assert(spark_ledger_audit_live(&l, &obs) == SP_FLEET_OK);
    bad_obs = obs; bad_obs.host_total_mib = 122879u;
    assert(spark_ledger_audit_live(&l, &bad_obs) == SP_FLEET_ERR_LEDGER);
    bad_obs = obs; bad_obs.untracked_gpu_procs = 1u;
    assert(spark_ledger_audit_live(&l, &bad_obs) == SP_FLEET_ERR_LEDGER);
    bad_obs = obs; bad_obs.orphan_device_ops = 1u;
    assert(spark_ledger_audit_live(&l, &bad_obs) == SP_FLEET_ERR_LEDGER);
    bad_obs = obs; bad_obs.observed_cgroup_mib = 114689u;
    assert(spark_ledger_audit_live(&l, &bad_obs) == SP_FLEET_ERR_LEDGER);

    memset(&ev, 0, sizeof(ev));
    ev.owner_generation = 1ULL;
    ev.released_mem_mib = 34688u;
    ev.released_port_mask = 0x04ULL;
    assert(spark_ledger_release_verified(&l, &ev) == SP_FLEET_ERR_RELEASE);

    ev.owner_generation = 2ULL;
    assert(spark_ledger_release_verified(&l, &ev) == SP_FLEET_OK);
    assert(l.queue_mem_mib == 0u && l.active_queue_jobs == 0u &&
        l.persistent_mem_mib == 80000u && l.generation == 3ULL);

    assert(spark_ledger_reserve(&l, &q_req) == SP_FLEET_OK);
    obs.queue_cgroup_empty = 1u;
    obs.observed_cgroup_mib = 80000u;
    assert(fleet_cgroup_reconcile_ledger(&l, &obs) == SP_FLEET_OK);
    assert(l.queue_mem_mib == 0u && l.active_queue_jobs == 0u && l.persistent_mem_mib == 80000u);

    ev.owner_generation = l.generation;
    ev.is_persistent_engine = 1u;
    ev.released_mem_mib = 80000u;
    ev.active_device_ops = 1u;
    assert(spark_ledger_release_verified(&l, &ev) == SP_FLEET_ERR_RELEASE);
    assert(l.fenced == 1u);
    assert(spark_ledger_audit_live(&l, &obs) == SP_FLEET_ERR_LEDGER);

    l.fenced = 0u;
    bad_obs = obs; bad_obs.observation_timed_out = 1u;
    assert(fleet_cgroup_reconcile_ledger(&l, &bad_obs) == SP_FLEET_ERR_RELEASE);
    assert(l.fenced == 1u);
}

static void test_f4_e33_release_manifest_provenance(void) {
    static const char k_sha_a[65] = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    static const char k_sha_b[65] = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
    static const char k_git[41] = "17cd8299dd37358761eb07fe53dd08ceab0468e3";
    SparkReleaseAuditInput in;
    SparkReleaseAuditInput bad;

    memset(&in, 0, sizeof(in));
    memcpy(in.git_commit_hex, k_git, sizeof(k_git));
    memcpy(in.manifest_digest.expected_sha256, k_sha_a, sizeof(k_sha_a));
    memcpy(in.manifest_digest.observed_sha256, k_sha_a, sizeof(k_sha_a));
    in.manifest_digest.artifact_bytes = 4096ULL;
    memcpy(in.pack_digest.expected_sha256, k_sha_b, sizeof(k_sha_b));
    memcpy(in.pack_digest.observed_sha256, k_sha_b, sizeof(k_sha_b));
    in.pack_digest.artifact_bytes = 12857353806ULL;

    assert(spark_manifest_verify_digest(NULL) == SP_FLEET_ERR_ARG);
    assert(spark_manifest_verify_digest(&in.manifest_digest) == SP_FLEET_OK);
    assert(fleet_verify_release_manifest(NULL) == SP_FLEET_ERR_ARG);
    assert(fleet_verify_release_manifest(&in) == SP_FLEET_OK);

    bad = in; bad.worktree_dirty = 1u;
    assert(fleet_verify_release_manifest(&bad) == SP_FLEET_ERR_MANIFEST);
    bad = in; bad.touches_refactor_freeze = 1u;
    assert(fleet_verify_release_manifest(&bad) == SP_FLEET_ERR_MANIFEST);
    bad = in; bad.is_copied_hotpatch = 1u;
    assert(fleet_verify_release_manifest(&bad) == SP_FLEET_ERR_MANIFEST);
    bad = in; bad.git_commit_hex[5] = 'G';
    assert(fleet_verify_release_manifest(&bad) == SP_FLEET_ERR_MANIFEST);
    bad = in; bad.manifest_digest.artifact_bytes = 0ULL;
    assert(fleet_verify_release_manifest(&bad) == SP_FLEET_ERR_MANIFEST);
    bad = in; bad.pack_digest.observed_sha256[63] = '1';
    assert(fleet_verify_release_manifest(&bad) == SP_FLEET_ERR_MANIFEST);
    bad = in; bad.pack_digest.expected_sha256[0] = 'A';
    assert(fleet_verify_release_manifest(&bad) == SP_FLEET_ERR_MANIFEST);
}

static void test_f5_e4_thermal_governor_and_budget(void) {
    SparkDeploymentBudget b = { 104u, 8500u, 2000u, 1199u, 1499u, 930, 0u };
    SparkDeploymentBudget bb;
    SparkThermalSample s = { 820, 130, 520, 520, 2000u, 980u, 1280u, 0u };
    SparkThermalSample bs;
    SparkThermalDecision d;

    assert(spark_deployment_validate_budget(NULL) == SP_FLEET_ERR_ARG);
    assert(spark_deployment_validate_budget(&b) == SP_FLEET_OK);
    bb = b; bb.hidden_debug_clamp = 1u;
    assert(spark_deployment_validate_budget(&bb) == SP_FLEET_ERR_BUDGET);
    bb = b; bb.configured_cutoff_dc = 720;
    assert(spark_deployment_validate_budget(&bb) == SP_FLEET_ERR_BUDGET);
    bb = b; bb.configured_cutoff_dc = 920;
    assert(spark_deployment_validate_budget(&bb) == SP_FLEET_ERR_BUDGET);
    bb = b; bb.hugepages_1g = 0u;
    assert(spark_deployment_validate_budget(&bb) == SP_FLEET_ERR_BUDGET);
    bb = b; bb.hugepages_1g = 105u;
    assert(spark_deployment_validate_budget(&bb) == SP_FLEET_ERR_BUDGET);
    bb = b; bb.disk_used_bp = 8501u;
    assert(spark_deployment_validate_budget(&bb) == SP_FLEET_ERR_BUDGET);
    bb = b; bb.gpu_clock_cap_mhz = 2200u;
    assert(spark_deployment_validate_budget(&bb) == SP_FLEET_ERR_BUDGET);
    bb = b; bb.dc_breaker_dkw = 1200u;
    assert(spark_deployment_validate_budget(&bb) == SP_FLEET_ERR_BUDGET);
    bb = b; bb.facility_breaker_dkw = 1500u;
    assert(spark_deployment_validate_budget(&bb) == SP_FLEET_ERR_BUDGET);

    assert(fleet_thermal_governor_step(3u, &s, &d) == SP_FLEET_ERR_ARG);
    bs = s; bs.gpu_clock_cap_mhz = 2001u;
    assert(fleet_thermal_governor_step(SP_THERM_NORMAL, &bs, &d) == SP_FLEET_ERR_THERMAL);
    bs = s; bs.gpu_clock_cap_mhz = 1499u;
    assert(fleet_thermal_governor_step(SP_THERM_NORMAL, &bs, &d) == SP_FLEET_ERR_THERMAL);

    s.gpu_temp_dc = 909;
    assert(fleet_thermal_governor_step(SP_THERM_NORMAL, &s, &d) == SP_FLEET_OK);
    assert(d.next_state == SP_THERM_NORMAL && d.admit_new_work == 1u && d.target_clock_mhz == 2000u);

    s.gpu_temp_dc = 910;
    assert(fleet_thermal_governor_step(SP_THERM_NORMAL, &s, &d) == SP_FLEET_OK);
    assert(d.next_state == SP_THERM_PREEMPT_SHED && d.admit_new_work == 0u &&
        d.shed_background == 1u && d.emergency_stop == 0u);

    s.gpu_temp_dc = 880;
    assert(fleet_thermal_governor_step(SP_THERM_PREEMPT_SHED, &s, &d) == SP_FLEET_OK);
    assert(d.next_state == SP_THERM_PREEMPT_SHED && d.admit_new_work == 0u);

    s.gpu_temp_dc = 879;
    assert(fleet_thermal_governor_step(SP_THERM_PREEMPT_SHED, &s, &d) == SP_FLEET_OK);
    assert(d.next_state == SP_THERM_NORMAL && d.admit_new_work == 1u);

    s.gpu_temp_dc = 930;
    assert(fleet_thermal_governor_step(SP_THERM_PREEMPT_SHED, &s, &d) == SP_FLEET_OK);
    assert(d.next_state == SP_THERM_HARD_CUTOFF && d.emergency_stop == 1u && d.target_clock_mhz == 0u);

    s.gpu_temp_dc = 750;
    s.explicit_reset = 0u;
    assert(fleet_thermal_governor_step(SP_THERM_HARD_CUTOFF, &s, &d) == SP_FLEET_OK);
    assert(d.next_state == SP_THERM_HARD_CUTOFF);

    s.gpu_temp_dc = 880;
    s.explicit_reset = 1u;
    assert(fleet_thermal_governor_step(SP_THERM_HARD_CUTOFF, &s, &d) == SP_FLEET_OK);
    assert(d.next_state == SP_THERM_HARD_CUTOFF);

    s.gpu_temp_dc = 879;
    s.explicit_reset = 1u;
    assert(fleet_thermal_governor_step(SP_THERM_HARD_CUTOFF, &s, &d) == SP_FLEET_OK);
    assert(d.next_state == SP_THERM_NORMAL && d.admit_new_work == 1u);

    bs = s; bs.nvme_composite_dc = 700;
    assert(fleet_thermal_governor_step(SP_THERM_NORMAL, &bs, &d) == SP_FLEET_OK &&
        d.next_state == SP_THERM_HARD_CUTOFF);
    bs = s; bs.nvme_wctemp_dc = 830;
    assert(fleet_thermal_governor_step(SP_THERM_NORMAL, &bs, &d) == SP_FLEET_OK &&
        d.next_state == SP_THERM_HARD_CUTOFF);
    bs = s; bs.tlimit_margin_dc = 0;
    assert(fleet_thermal_governor_step(SP_THERM_NORMAL, &bs, &d) == SP_FLEET_OK &&
        d.next_state == SP_THERM_HARD_CUTOFF);
    bs = s; bs.dc_breaker_dkw = 1200u;
    assert(fleet_thermal_governor_step(SP_THERM_NORMAL, &bs, &d) == SP_FLEET_OK &&
        d.next_state == SP_THERM_HARD_CUTOFF);
    bs = s; bs.facility_breaker_dkw = 1500u;
    assert(fleet_thermal_governor_step(SP_THERM_NORMAL, &bs, &d) == SP_FLEET_OK &&
        d.next_state == SP_THERM_HARD_CUTOFF);
}

static void test_f6_m12_omen5090_cold_archive_isolation(void) {
    SparkOmenColdAudit ok = { 0u, 0u, 0u, 0u, 0u };
    SparkOmenColdAudit bad;
    SparkColdArchiveState st = { 10ULL, 4ULL, 0u };
    SparkColdSyncReq rq = { 11ULL, 0u, 1u, 1u, 1u };
    SparkColdSyncReq brq;

    assert(fleet_verify_omen5090_cold(NULL) == SP_FLEET_ERR_ARG);
    assert(fleet_verify_omen5090_cold(&ok) == SP_FLEET_OK);
    bad = ok; bad.hot_serving_listeners = 1u;
    assert(fleet_verify_omen5090_cold(&bad) == SP_FLEET_ERR_COLD_ISO);
    bad = ok; bad.mcp_listeners = 1u;
    assert(fleet_verify_omen5090_cold(&bad) == SP_FLEET_ERR_COLD_ISO);
    bad = ok; bad.draftd_listeners = 1u;
    assert(fleet_verify_omen5090_cold(&bad) == SP_FLEET_ERR_COLD_ISO);
    bad = ok; bad.spine_100g_routes = 1u;
    assert(fleet_verify_omen5090_cold(&bad) == SP_FLEET_ERR_COLD_ISO);
    bad = ok; bad.unexpected_tcp_ports = 1u;
    assert(fleet_verify_omen5090_cold(&bad) == SP_FLEET_ERR_COLD_ISO);

    assert(memcore_cold_archive_flock_sync(&st, &rq) == SP_FLEET_OK);
    assert(st.last_seq_id == 11ULL && st.committed_cas_objects == 5ULL);
    assert(memcore_cold_archive_flock_sync(&st, &rq) == SP_FLEET_ERR_COLD_ISO);

    brq = rq; brq.seq_id = 12ULL; brq.omen_hot_listeners = 1u;
    assert(memcore_cold_archive_flock_sync(&st, &brq) == SP_FLEET_ERR_COLD_ISO);
    brq = rq; brq.seq_id = 12ULL; brq.flock_exclusive_held = 0u;
    assert(memcore_cold_archive_flock_sync(&st, &brq) == SP_FLEET_ERR_COLD_ISO);
    brq = rq; brq.seq_id = 12ULL; brq.zst_digest_verified = 0u;
    assert(memcore_cold_archive_flock_sync(&st, &brq) == SP_FLEET_ERR_COLD_ISO);
    brq = rq; brq.seq_id = 12ULL; brq.is_append_only = 0u;
    assert(memcore_cold_archive_flock_sync(&st, &brq) == SP_FLEET_ERR_COLD_ISO);
    st.active_writers = 1u;
    brq = rq; brq.seq_id = 12ULL;
    assert(memcore_cold_archive_flock_sync(&st, &brq) == SP_FLEET_ERR_COLD_ISO);
}

static void test_f7_f8_e34_protected_lanes_m5u_and_independent_gates(void) {
    SparkProtectedLaneReq r = { 0u, 0u, 0u, 1u, 1u };
    SparkProtectedLaneReq b;
    uint32_t i;

    assert(fleet_policy_check_protected_lanes(NULL) == SP_FLEET_ERR_ARG);
    assert(fleet_policy_check_protected_lanes(&r) == SP_FLEET_OK);
    b = r; b.is_fleet5_node = 1u;
    assert(fleet_policy_check_protected_lanes(&b) == SP_FLEET_ERR_LANE_FENCE);
    b = r; b.has_protected_lease = 1u;
    assert(fleet_policy_check_protected_lanes(&b) == SP_FLEET_ERR_LANE_FENCE);
    b = r; b.is_prefill_excluded_node = 1u; b.is_disruptive_or_soak = 0u;
    assert(fleet_policy_check_protected_lanes(&b) == SP_FLEET_ERR_LANE_FENCE);
    b.is_high_intensity_prefill = 0u;
    assert(fleet_policy_check_protected_lanes(&b) == SP_FLEET_OK);

    for (i = 0u; i <= 1u; ++i) {
        assert(fleet_schedule_apple_role(i, SP_M5U_WORK_SKL2_METAL) == SP_FLEET_OK);
        assert(fleet_schedule_apple_role(i, SP_M5U_WORK_PLANEC_FORMAL) == SP_FLEET_ERR_M5U_ROLE);
    }
    for (i = 2u; i <= 7u; ++i) {
        assert(fleet_schedule_apple_role(i, SP_M5U_WORK_PLANEC_FORMAL) == SP_FLEET_OK);
        assert(fleet_schedule_apple_role(i, SP_M5U_WORK_SKL2_METAL) == SP_FLEET_ERR_M5U_ROLE);
    }
    assert(fleet_schedule_apple_role(8u, SP_M5U_WORK_PLANEC_FORMAL) == SP_FLEET_ERR_M5U_ROLE);

    assert(fleet_verify_independent_gates(1u, 1u, 0u) == SP_FLEET_OK);
    assert(fleet_verify_independent_gates(0u, 1u, 0u) == SP_FLEET_ERR_GATE_SPLIT);
    assert(fleet_verify_independent_gates(1u, 0u, 0u) == SP_FLEET_ERR_GATE_SPLIT);
    assert(fleet_verify_independent_gates(1u, 1u, 1u) == SP_FLEET_ERR_GATE_SPLIT);
}

static void test_f9_f10_mcp_mediator_and_bounded_digest(void) {
    SparkMcpMediatorState st;
    SparkMcpDispatchReq rq = { 1ULL, 0x99ULL, 50ULL, 50ULL, 1u, 0u, 0u };
    SparkMcpDispatchReq brq;
    SparkMcpDispatchOut out1, out2;
    SparkMcpDigestFrame df;
    char buf[1100];

    memset(&st, 0, sizeof(st));
    assert(mcp_mediator_dispatch_audited(&st, &rq, &out1) == SP_FLEET_OK);
    assert(out1.replayed == 0u && out1.side_effect_count == 1ULL && out1.receipt_hash != 0ULL);
    assert(mcp_mediator_dispatch_audited(&st, &rq, &out2) == SP_FLEET_OK);
    assert(out2.replayed == 1u && out2.side_effect_count == 1ULL && out2.receipt_hash == out1.receipt_hash);

    brq = rq; brq.req_hash = 0x98ULL;
    assert(mcp_mediator_dispatch_audited(&st, &brq, &out2) == SP_FLEET_ERR_MCP_AUDIT);

    rq.seq_id = 2ULL; rq.req_hash = 0xAAULL;
    assert(mcp_mediator_dispatch_audited(&st, &rq, &out2) == SP_FLEET_OK);
    assert(out2.side_effect_count == 2ULL && out2.receipt_hash != out1.receipt_hash);

    brq = rq; brq.seq_id = 1ULL;
    assert(mcp_mediator_dispatch_audited(&st, &brq, &out2) == SP_FLEET_ERR_MCP_AUDIT);
    brq = rq; brq.seq_id = 3ULL; brq.lease_valid = 0u;
    assert(mcp_mediator_dispatch_audited(&st, &brq, &out2) == SP_FLEET_ERR_MCP_AUDIT);
    brq = rq; brq.seq_id = 3ULL; brq.now_sec = 51ULL;
    assert(mcp_mediator_dispatch_audited(&st, &brq, &out2) == SP_FLEET_ERR_MCP_AUDIT);
    brq = rq; brq.seq_id = 3ULL; brq.touches_refactor_freeze = 1u;
    assert(mcp_mediator_dispatch_audited(&st, &brq, &out2) == SP_FLEET_ERR_MCP_AUDIT);
    brq = rq; brq.seq_id = 3ULL; brq.touches_sealed_referee = 1u;
    assert(mcp_mediator_dispatch_audited(&st, &brq, &out2) == SP_FLEET_ERR_MCP_AUDIT);

    memset(buf, 'z', sizeof(buf));
    assert(mcp_shadow_manager_emit_digest(4ULL, buf, 960u, &df) == SP_FLEET_OK);
    assert(df.emitted_bytes == 960u && df.clamped == 0u && df.digest_seq == 5ULL);
    assert(mcp_shadow_manager_emit_digest(5ULL, buf, 961u, &df) == SP_FLEET_OK);
    assert(df.emitted_bytes == 960u && df.clamped == 1u && df.digest_seq == 6ULL && df.payload[960] == '\0');
}

static void test_t6_dual_slot_atomic_weight_flip(void) {
    SparkDualSlotState st = { 7ULL, 0x111ULL, 0u, 0u };
    SparkDualSlotFlipReq rq = { 0x222ULL, 1u, 53u, 53u, 1800u, 1u, 1u };
    SparkDualSlotFlipReq brq;

    assert(spark_actor_slot_flip(NULL, &rq) == SP_FLEET_ERR_ARG);
    brq = rq; brq.target_slot = 0u;
    assert(spark_actor_slot_flip(&st, &brq) == SP_FLEET_ERR_SWAP_ROLLBACK);
    assert(st.active_slot == 0u && st.active_generation == 7ULL && st.rollback_count == 1u);

    brq = rq; brq.staged_shards = 52u;
    assert(spark_actor_slot_flip(&st, &brq) == SP_FLEET_ERR_SWAP_ROLLBACK);
    assert(st.active_slot == 0u && st.rollback_count == 2u);

    brq = rq; brq.expected_shards = 0u; brq.staged_shards = 0u;
    assert(spark_actor_slot_flip(&st, &brq) == SP_FLEET_ERR_SWAP_ROLLBACK);
    assert(st.rollback_count == 3u);

    brq = rq; brq.checksum_verified = 0u;
    assert(spark_actor_slot_flip(&st, &brq) == SP_FLEET_ERR_SWAP_ROLLBACK);
    assert(st.rollback_count == 4u);

    brq = rq; brq.quiesce_verified = 0u;
    assert(spark_actor_slot_flip(&st, &brq) == SP_FLEET_ERR_SWAP_ROLLBACK);
    assert(st.rollback_count == 5u);

    brq = rq; brq.candidate_pack_hash = 0ULL;
    assert(spark_actor_slot_flip(&st, &brq) == SP_FLEET_ERR_SWAP_ROLLBACK);
    assert(st.rollback_count == 6u);

    brq = rq; brq.flip_elapsed_ms = 1801u;
    assert(spark_actor_slot_flip(&st, &brq) == SP_FLEET_ERR_SWAP_ROLLBACK);
    assert(st.active_slot == 0u && st.active_pack_hash == 0x111ULL && st.rollback_count == 7u);

    assert(spark_actor_slot_flip(&st, &rq) == SP_FLEET_OK);
    assert(st.active_slot == 1u && st.active_pack_hash == 0x222ULL && st.active_generation == 8ULL);
}

int main(void) {
    test_f1_brickproof_node_baseline();
    test_f2_strict_no_symlinks();
    test_f3_e31_e32_resource_ledger_and_cgroup_release();
    test_f4_e33_release_manifest_provenance();
    test_f5_e4_thermal_governor_and_budget();
    test_f6_m12_omen5090_cold_archive_isolation();
    test_f7_f8_e34_protected_lanes_m5u_and_independent_gates();
    test_f9_f10_mcp_mediator_and_bounded_digest();
    test_t6_dual_slot_atomic_weight_flip();
    printf("PASS test_fleet_sysadmin_pillars (F1..F10, E4, E31..E34, T6, M12)\n");
    return 0;
}
