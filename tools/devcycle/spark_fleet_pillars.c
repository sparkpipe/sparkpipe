#include "spark_fleet_pillars.h"
#include <string.h>

static int32_t is_lower_hex_n(const char *s, size_t expected_len) {
    size_t i;
    if (s == NULL) {
        return 0;
    }
    for (i = 0u; i < expected_len; ++i) {
        char c = s[i];
        int32_t digit = (c >= '0' && c <= '9') ? 1 : 0;
        int32_t alpha = (c >= 'a' && c <= 'f') ? 1 : 0;
        if ((digit | alpha) == 0) {
            return 0;
        }
    }
    return s[expected_len] == '\0' ? 1 : 0;
}

static int32_t equal_fixed_hex64(const char *a, const char *b) {
    size_t i;
    uint8_t diff = 0u;
    for (i = 0u; i < 64u; ++i) {
        diff |= (uint8_t)((uint8_t)a[i] ^ (uint8_t)b[i]);
    }
    return diff == 0u ? 1 : 0;
}

static int32_t baseline_flags_ok(const SparkNodeBaselineCheck *chk) {
    if (chk->headless_multi_user == 0u || chk->ota_units_masked == 0u) {
        return 0;
    }
    if (chk->dma_guard_armed == 0u || chk->watchdog_armed == 0u) {
        return 0;
    }
    return chk->ssh_key_only_22_2222 != 0u ? 1 : 0;
}

int32_t fleet_verify_node_baseline(const SparkNodeBaselineCheck *chk) {
    if (chk == NULL) {
        return SP_FLEET_ERR_ARG;
    }
    if (chk->cuda_lib_count != 0u || chk->raid_mount_count != 0u) {
        return SP_FLEET_ERR_BASELINE;
    }
    if (baseline_flags_ok(chk) == 0) {
        return SP_FLEET_ERR_BASELINE;
    }
    if (chk->hugepages_1g < SP_SPARK_MIN_HUGEPAGES_1G || chk->mem_total_kb < SP_SPARK_MIN_MEMTOTAL_KB) {
        return SP_FLEET_ERR_BASELINE;
    }
    if (chk->dirty_bytes_mib == 0u || chk->dirty_bytes_mib > SP_SPARK_MAX_DIRTY_MIB) {
        return SP_FLEET_ERR_BASELINE;
    }
    if (chk->dirty_bg_mib == 0u || chk->dirty_bg_mib > SP_SPARK_MAX_DIRTY_BG_MIB) {
        return SP_FLEET_ERR_BASELINE;
    }
    return SP_FLEET_OK;
}

int32_t fleet_verify_no_symlinks(const SparkSymlinkPathCheck *chk) {
    if (chk == NULL) {
        return SP_FLEET_ERR_ARG;
    }
    if (chk->is_absolute == 0u || chk->has_parent_traversal != 0u) {
        return SP_FLEET_ERR_SYMLINK;
    }
    if (chk->hardlink_nlink != 1u) {
        return SP_FLEET_ERR_SYMLINK;
    }
    if (chk->symlink_hops == 0u) {
        return chk->has_sha256_digest != 0u ? SP_FLEET_OK : SP_FLEET_ERR_SYMLINK;
    }
    if (chk->symlink_hops == 1u && chk->is_system_toolkit_alias != 0u) {
        return chk->inside_data_or_release_root == 0u ? SP_FLEET_OK : SP_FLEET_ERR_SYMLINK;
    }
    return SP_FLEET_ERR_SYMLINK;
}

int32_t spark_ledger_reserve(SparkFleetNodeLedger *ledger, const SparkLedgerReq *req) {
    uint64_t total_after;
    if (ledger == NULL || req == NULL) {
        return SP_FLEET_ERR_ARG;
    }
    if (ledger->fenced != 0u || req->mem_mib == 0u) {
        return SP_FLEET_ERR_LEDGER;
    }
    if (req->is_persistent_engine == 0u && (req->ttl_sec == 0u || req->ttl_sec > SP_SPARK_MAX_TASK_TTL_SEC)) {
        return SP_FLEET_ERR_LEDGER;
    }
    if ((ledger->port_conflict_mask & req->port_mask) != 0ULL) {
        return SP_FLEET_ERR_LEDGER;
    }
    total_after = (uint64_t)ledger->queue_mem_mib + (uint64_t)ledger->persistent_mem_mib + (uint64_t)req->mem_mib;
    if (total_after > (uint64_t)SP_SPARK_RESERVABLE_MIB) {
        return SP_FLEET_ERR_LEDGER;
    }
    if (req->is_persistent_engine != 0u) {
        if (ledger->active_persistent_engines == UINT16_MAX) {
            return SP_FLEET_ERR_LEDGER;
        }
        ledger->persistent_mem_mib += req->mem_mib;
        ledger->active_persistent_engines = (uint16_t)(ledger->active_persistent_engines + 1u);
    } else {
        if (ledger->active_queue_jobs == UINT16_MAX) {
            return SP_FLEET_ERR_LEDGER;
        }
        ledger->queue_mem_mib += req->mem_mib;
        ledger->active_queue_jobs = (uint16_t)(ledger->active_queue_jobs + 1u);
    }
    ledger->port_conflict_mask |= req->port_mask;
    ledger->generation += 1ULL;
    return SP_FLEET_OK;
}

int32_t spark_ledger_audit_live(const SparkFleetNodeLedger *ledger, const SparkLiveCgroupObs *obs) {
    uint64_t reserved;
    if (ledger == NULL || obs == NULL) {
        return SP_FLEET_ERR_ARG;
    }
    if (ledger->fenced != 0u || obs->observation_timed_out != 0u) {
        return SP_FLEET_ERR_LEDGER;
    }
    if (obs->host_total_mib < SP_SPARK_HOST_TOTAL_MIN_MIB || obs->untracked_gpu_procs != 0u) {
        return SP_FLEET_ERR_LEDGER;
    }
    if (obs->orphan_device_ops != 0u) {
        return SP_FLEET_ERR_LEDGER;
    }
    reserved = (uint64_t)ledger->queue_mem_mib + (uint64_t)ledger->persistent_mem_mib;
    if (reserved > (uint64_t)SP_SPARK_RESERVABLE_MIB ||
        (uint64_t)obs->observed_cgroup_mib > (uint64_t)SP_SPARK_RESERVABLE_MIB) {
        return SP_FLEET_ERR_LEDGER;
    }
    return SP_FLEET_OK;
}

int32_t spark_ledger_release_verified(SparkFleetNodeLedger *ledger, const SparkReleaseEvidence *ev) {
    if (ledger == NULL || ev == NULL) {
        return SP_FLEET_ERR_ARG;
    }
    if (ev->observation_timed_out != 0u || ev->cgroup_procs_alive != 0u || ev->active_device_ops != 0u) {
        ledger->fenced = 1u;
        return SP_FLEET_ERR_RELEASE;
    }
    if (ev->owner_generation != ledger->generation || ev->released_mem_mib == 0u) {
        return SP_FLEET_ERR_RELEASE;
    }
    if ((ledger->port_conflict_mask & ev->released_port_mask) != ev->released_port_mask) {
        return SP_FLEET_ERR_RELEASE;
    }
    if (ev->is_persistent_engine != 0u) {
        if (ledger->active_persistent_engines == 0u || ledger->persistent_mem_mib < ev->released_mem_mib) {
            return SP_FLEET_ERR_RELEASE;
        }
        ledger->persistent_mem_mib -= ev->released_mem_mib;
        ledger->active_persistent_engines = (uint16_t)(ledger->active_persistent_engines - 1u);
    } else {
        if (ledger->active_queue_jobs == 0u || ledger->queue_mem_mib < ev->released_mem_mib) {
            return SP_FLEET_ERR_RELEASE;
        }
        ledger->queue_mem_mib -= ev->released_mem_mib;
        ledger->active_queue_jobs = (uint16_t)(ledger->active_queue_jobs - 1u);
    }
    ledger->port_conflict_mask &= ~ev->released_port_mask;
    ledger->generation += 1ULL;
    return SP_FLEET_OK;
}

int32_t fleet_cgroup_reconcile_ledger(SparkFleetNodeLedger *ledger, const SparkLiveCgroupObs *obs) {
    if (ledger == NULL || obs == NULL) {
        return SP_FLEET_ERR_ARG;
    }
    if (obs->observation_timed_out != 0u || obs->orphan_device_ops != 0u || obs->untracked_gpu_procs != 0u) {
        ledger->fenced = 1u;
        return SP_FLEET_ERR_RELEASE;
    }
    if (obs->queue_cgroup_empty != 0u && ledger->active_queue_jobs > 0u) {
        ledger->queue_mem_mib = 0u;
        ledger->active_queue_jobs = 0u;
        if (ledger->active_persistent_engines == 0u) {
            ledger->port_conflict_mask = 0ULL;
        }
        ledger->generation += 1ULL;
    }
    return spark_ledger_audit_live(ledger, obs);
}

int32_t spark_manifest_verify_digest(const SparkManifestDigestCheck *chk) {
    if (chk == NULL) {
        return SP_FLEET_ERR_ARG;
    }
    if (chk->artifact_bytes == 0ULL) {
        return SP_FLEET_ERR_MANIFEST;
    }
    if (is_lower_hex_n(chk->expected_sha256, 64u) == 0 || is_lower_hex_n(chk->observed_sha256, 64u) == 0) {
        return SP_FLEET_ERR_MANIFEST;
    }
    return equal_fixed_hex64(chk->expected_sha256, chk->observed_sha256) != 0 ? SP_FLEET_OK : SP_FLEET_ERR_MANIFEST;
}

int32_t fleet_verify_release_manifest(const SparkReleaseAuditInput *in) {
    if (in == NULL) {
        return SP_FLEET_ERR_ARG;
    }
    if (in->worktree_dirty != 0u || in->touches_refactor_freeze != 0u || in->is_copied_hotpatch != 0u) {
        return SP_FLEET_ERR_MANIFEST;
    }
    if (is_lower_hex_n(in->git_commit_hex, 40u) == 0) {
        return SP_FLEET_ERR_MANIFEST;
    }
    if (spark_manifest_verify_digest(&in->manifest_digest) != SP_FLEET_OK) {
        return SP_FLEET_ERR_MANIFEST;
    }
    return spark_manifest_verify_digest(&in->pack_digest);
}

int32_t spark_deployment_validate_budget(const SparkDeploymentBudget *budget) {
    if (budget == NULL) {
        return SP_FLEET_ERR_ARG;
    }
    if (budget->hidden_debug_clamp != 0u || budget->configured_cutoff_dc == SP_THERM_RETIRED_CUTOFF_DC) {
        return SP_FLEET_ERR_BUDGET;
    }
    if (budget->hugepages_1g == 0u || budget->hugepages_1g > SP_SPARK_MIN_HUGEPAGES_1G) {
        return SP_FLEET_ERR_BUDGET;
    }
    if (budget->disk_used_bp > SP_DISK_CEILING_BP || budget->gpu_clock_cap_mhz != SP_SPARK_GPU_CLOCK_CAP_MHZ) {
        return SP_FLEET_ERR_BUDGET;
    }
    if (budget->dc_breaker_dkw >= SP_DC_SPARK_BREAKER_DKW ||
        budget->facility_breaker_dkw >= SP_FACILITY_BREAKER_DKW) {
        return SP_FLEET_ERR_BUDGET;
    }
    if (budget->configured_cutoff_dc != SP_THERM_HARD_CUTOFF_DC) {
        return SP_FLEET_ERR_BUDGET;
    }
    return SP_FLEET_OK;
}

static int32_t thermal_hard_trip(const SparkThermalSample *s) {
    if (s->gpu_temp_dc >= SP_THERM_HARD_CUTOFF_DC || s->tlimit_margin_dc <= 0) {
        return 1;
    }
    if (s->nvme_composite_dc >= SP_NVME_GUARD_CUTOFF_DC || s->nvme_wctemp_dc >= SP_NVME_WCTEMP_STOP_DC) {
        return 1;
    }
    if (s->dc_breaker_dkw >= SP_DC_SPARK_BREAKER_DKW || s->facility_breaker_dkw >= SP_FACILITY_BREAKER_DKW) {
        return 1;
    }
    return 0;
}

int32_t fleet_thermal_governor_step(
    uint32_t prev_state,
    const SparkThermalSample *sample,
    SparkThermalDecision *out) {
    int32_t latched_cutoff;
    if (sample == NULL || out == NULL || prev_state > SP_THERM_HARD_CUTOFF) {
        return SP_FLEET_ERR_ARG;
    }
    memset(out, 0, sizeof(*out));
    if (sample->gpu_clock_cap_mhz < SP_SPARK_GPU_CLOCK_MIN_MHZ ||
        sample->gpu_clock_cap_mhz > SP_SPARK_GPU_CLOCK_CAP_MHZ) {
        return SP_FLEET_ERR_THERMAL;
    }
    latched_cutoff = (prev_state == SP_THERM_HARD_CUTOFF &&
        (sample->explicit_reset == 0u || sample->gpu_temp_dc >= SP_THERM_HYST_RECOVER_DC)) ? 1 : 0;
    if (latched_cutoff != 0 || thermal_hard_trip(sample) != 0) {
        out->next_state = SP_THERM_HARD_CUTOFF;
        out->target_clock_mhz = 0u;
        out->admit_new_work = 0u;
        out->shed_background = 1u;
        out->emergency_stop = 1u;
        return SP_FLEET_OK;
    }
    if (sample->gpu_temp_dc >= SP_THERM_PREEMPT_SHED_DC ||
        (prev_state == SP_THERM_PREEMPT_SHED && sample->gpu_temp_dc >= SP_THERM_HYST_RECOVER_DC)) {
        out->next_state = SP_THERM_PREEMPT_SHED;
        out->target_clock_mhz = SP_SPARK_GPU_CLOCK_MIN_MHZ;
        out->admit_new_work = 0u;
        out->shed_background = 1u;
        out->emergency_stop = 0u;
        return SP_FLEET_OK;
    }
    out->next_state = SP_THERM_NORMAL;
    out->target_clock_mhz = sample->gpu_clock_cap_mhz;
    out->admit_new_work = 1u;
    out->shed_background = 0u;
    out->emergency_stop = 0u;
    return SP_FLEET_OK;
}

int32_t fleet_verify_omen5090_cold(const SparkOmenColdAudit *audit) {
    if (audit == NULL) {
        return SP_FLEET_ERR_ARG;
    }
    if (audit->hot_serving_listeners != 0u || audit->mcp_listeners != 0u || audit->draftd_listeners != 0u) {
        return SP_FLEET_ERR_COLD_ISO;
    }
    if (audit->spine_100g_routes != 0u || audit->unexpected_tcp_ports != 0u) {
        return SP_FLEET_ERR_COLD_ISO;
    }
    return SP_FLEET_OK;
}

int32_t memcore_cold_archive_flock_sync(
    SparkColdArchiveState *state,
    const SparkColdSyncReq *req) {
    if (state == NULL || req == NULL) {
        return SP_FLEET_ERR_ARG;
    }
    if (req->omen_hot_listeners != 0u || req->flock_exclusive_held == 0u || state->active_writers != 0u) {
        return SP_FLEET_ERR_COLD_ISO;
    }
    if (req->zst_digest_verified == 0u || req->is_append_only == 0u || req->seq_id <= state->last_seq_id) {
        return SP_FLEET_ERR_COLD_ISO;
    }
    state->last_seq_id = req->seq_id;
    state->committed_cas_objects += 1ULL;
    return SP_FLEET_OK;
}

int32_t fleet_policy_check_protected_lanes(const SparkProtectedLaneReq *req) {
    if (req == NULL) {
        return SP_FLEET_ERR_ARG;
    }
    if ((req->is_fleet5_node != 0u || req->has_protected_lease != 0u) && req->is_disruptive_or_soak != 0u) {
        return SP_FLEET_ERR_LANE_FENCE;
    }
    if (req->is_prefill_excluded_node != 0u && req->is_high_intensity_prefill != 0u) {
        return SP_FLEET_ERR_LANE_FENCE;
    }
    return SP_FLEET_OK;
}

int32_t fleet_schedule_apple_role(uint32_t m5u_index, uint32_t work_kind) {
    if (m5u_index > 7u) {
        return SP_FLEET_ERR_M5U_ROLE;
    }
    if (m5u_index <= 1u) {
        return work_kind == SP_M5U_WORK_SKL2_METAL ? SP_FLEET_OK : SP_FLEET_ERR_M5U_ROLE;
    }
    return work_kind == SP_M5U_WORK_PLANEC_FORMAL ? SP_FLEET_OK : SP_FLEET_ERR_M5U_ROLE;
}

static uint64_t mix_receipt_u64(uint64_t prev_receipt, uint64_t seq_id, uint64_t req_hash) {
    uint64_t h = 1469598103934665603ULL;
    h = (h ^ prev_receipt) * 1099511628211ULL;
    h = (h ^ seq_id) * 1099511628211ULL;
    h = (h ^ req_hash) * 1099511628211ULL;
    return h == 0ULL ? 1ULL : h;
}

int32_t mcp_mediator_dispatch_audited(
    SparkMcpMediatorState *state,
    const SparkMcpDispatchReq *req,
    SparkMcpDispatchOut *out) {
    if (state == NULL || req == NULL || out == NULL) {
        return SP_FLEET_ERR_ARG;
    }
    if (req->lease_valid == 0u || req->now_sec > req->lease_expiry_sec) {
        return SP_FLEET_ERR_MCP_AUDIT;
    }
    if (req->touches_refactor_freeze != 0u || req->touches_sealed_referee != 0u || req->seq_id == 0ULL) {
        return SP_FLEET_ERR_MCP_AUDIT;
    }
    if (req->seq_id == state->last_seq_id) {
        if (req->req_hash != state->last_req_hash) {
            return SP_FLEET_ERR_MCP_AUDIT;
        }
        out->receipt_hash = state->last_receipt_hash;
        out->side_effect_count = state->side_effect_count;
        out->replayed = 1u;
        return SP_FLEET_OK;
    }
    if (req->seq_id < state->last_seq_id) {
        return SP_FLEET_ERR_MCP_AUDIT;
    }
    state->last_seq_id = req->seq_id;
    state->last_req_hash = req->req_hash;
    state->side_effect_count += 1ULL;
    state->last_receipt_hash = mix_receipt_u64(state->last_receipt_hash, req->seq_id, req->req_hash);
    out->receipt_hash = state->last_receipt_hash;
    out->side_effect_count = state->side_effect_count;
    out->replayed = 0u;
    return SP_FLEET_OK;
}

int32_t mcp_shadow_manager_emit_digest(
    uint64_t prev_seq,
    const char *raw_text,
    size_t raw_len,
    SparkMcpDigestFrame *out) {
    size_t copy_len;
    size_t i;
    if (out == NULL || (raw_len > 0u && raw_text == NULL)) {
        return SP_FLEET_ERR_ARG;
    }
    copy_len = raw_len;
    out->clamped = 0u;
    if (copy_len > (size_t)SP_MCP_MAX_DIGEST_BYTES) {
        copy_len = (size_t)SP_MCP_MAX_DIGEST_BYTES;
        while (copy_len > 0u && ((uint8_t)raw_text[copy_len] & 0xC0u) == 0x80u) {
            copy_len -= 1u;
        }
        out->clamped = 1u;
    }
    for (i = 0u; i < copy_len; ++i) {
        out->payload[i] = raw_text[i];
    }
    out->payload[copy_len] = '\0';
    out->emitted_bytes = (uint32_t)copy_len;
    out->digest_seq = prev_seq + 1ULL;
    return SP_FLEET_OK;
}

int32_t fleet_verify_independent_gates(
    uint8_t ci_gate_pass,
    uint8_t spark_hw_gate_pass,
    uint8_t serial_waiver_attempted) {
    if (serial_waiver_attempted != 0u) {
        return SP_FLEET_ERR_GATE_SPLIT;
    }
    if (ci_gate_pass == 0u || spark_hw_gate_pass == 0u) {
        return SP_FLEET_ERR_GATE_SPLIT;
    }
    return SP_FLEET_OK;
}

int32_t spark_actor_slot_flip(
    SparkDualSlotState *state,
    const SparkDualSlotFlipReq *req) {
    uint32_t inactive_slot;
    if (state == NULL || req == NULL || state->active_slot > 1u) {
        return SP_FLEET_ERR_ARG;
    }
    inactive_slot = 1u - state->active_slot;
    if (req->target_slot != inactive_slot || req->expected_shards == 0u ||
        req->staged_shards != req->expected_shards) {
        state->rollback_count += 1u;
        return SP_FLEET_ERR_SWAP_ROLLBACK;
    }
    if (req->checksum_verified == 0u || req->quiesce_verified == 0u || req->candidate_pack_hash == 0ULL) {
        state->rollback_count += 1u;
        return SP_FLEET_ERR_SWAP_ROLLBACK;
    }
    if (req->flip_elapsed_ms > SP_DUAL_SLOT_MAX_FLIP_MS) {
        state->rollback_count += 1u;
        return SP_FLEET_ERR_SWAP_ROLLBACK;
    }
    state->active_slot = inactive_slot;
    state->active_pack_hash = req->candidate_pack_hash;
    state->active_generation += 1ULL;
    return SP_FLEET_OK;
}
