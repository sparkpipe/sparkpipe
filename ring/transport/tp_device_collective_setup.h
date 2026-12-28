#ifndef SPARK_TP_DEVICE_COLLECTIVE_SETUP_H
#define SPARK_TP_DEVICE_COLLECTIVE_SETUP_H

#include "tp_device_collective_internal.h"

static inline SparkTpDeviceCollectiveImplementation *tp_collective_create_state(void)
{
    uint64_t cur = atomic_load_explicit(&g_tp_slot_mask, memory_order_acquire);
    while (cur != UINT64_MAX) {
        uint32_t idx = (uint32_t)__builtin_ctzll(~cur);
        uint64_t bit = UINT64_C(1) << idx;
        if (atomic_compare_exchange_weak_explicit(
                &g_tp_slot_mask, &cur, cur | bit, memory_order_acq_rel, memory_order_acquire)) {
            memset(&g_tp_slots[idx], 0, sizeof(g_tp_slots[idx]));
            return &g_tp_slots[idx];
        }
    }
    return 0;
}

static inline void tp_collective_destroy_state(SparkTpDeviceCollectiveImplementation *imp)
{
    if (imp >= &g_tp_slots[0] && imp < &g_tp_slots[SPARK_TP_COLLECTIVE_POOL_CAP]) {
        uint32_t idx = (uint32_t)(imp - &g_tp_slots[0]);
        atomic_fetch_and_explicit(&g_tp_slot_mask, ~(UINT64_C(1) << idx), memory_order_release);
    }
}

static inline SparkStatus tp_ensure_f32_scratch(SparkTpDeviceCollectiveImplementation *imp, uint64_t min_bytes)
{
    float *scratch = 0;
    int32_t res;
    if (min_bytes == UINT64_C(0) || imp->f32_scratch_bytes >= min_bytes)
        return SPARK_STATUS_OK;
    res = SparkGpuMalloc((void **)&scratch, (size_t)min_bytes);
    if (res != 0)
        SPARK_FAIL(res == 2 ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_IO_ERROR);
    if (imp->f32_scratch != 0)
        (void)SparkGpuFree(imp->f32_scratch);
    imp->f32_scratch = scratch;
    imp->f32_scratch_bytes = min_bytes;
    return SPARK_STATUS_OK;
}

static inline uint32_t tp_pageable_coherent(void)
{
    int32_t device = 0;
    int32_t pageable = 0;
    int32_t host_tables = 0;
    if (SparkGpuGetDevice(&device) != 0)
        return 0u;
    if (SparkGpuDeviceGetAttribute(&pageable, SPARK_GPU_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS, device) != 0)
        return 0u;
    if (SparkGpuDeviceGetAttribute(
            &host_tables, SPARK_GPU_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES, device) != 0)
        return 0u;
    return pageable == 1 && host_tables == 1 ? 1u : 0u;
}

static inline void tp_release_region(SparkTpDeviceCollectiveImplementation *imp)
{
    SparkTpDeviceCollectiveImplementation *owner;
    SparkTpDeviceCollectiveImplementation **link;
    int32_t result = 0;
    uint8_t *buf = imp->mesh_buffer;

    if (buf == 0)
        return;
    tp_reg_lock_acquire();
    link = &g_tp_reg_owners;
    while (*link != 0 && *link != imp)
        link = &(*link)->registration_next;
    if (*link != 0) {
        owner = g_tp_reg_owners;
        while (owner != 0) {
            if (owner != imp && owner->mesh_buffer == buf)
                break;
            owner = owner->registration_next;
        }
        if (owner == 0 && imp->mesh_registered != 0u)
            result = SparkGpuHostUnregister(buf);
        *link = imp->registration_next;
    }
    imp->registration_next = 0;
    imp->mesh_buffer = 0;
    imp->mesh_device = 0;
    imp->mesh_registered = 0u;
    tp_reg_lock_release();
    if (result != 0) {
        fprintf(stderr, "MESH-UNREGISTER-WARN ptr=%p cuda=%" PRId32 " (%s); unlinked owner\n",
            (void *)buf, result, SparkGpuGetErrorString(result));
    }
}

static inline SparkStatus tp_publish_base(
    SparkTpDeviceCollectiveImplementation *imp,
    uint64_t offset,
    uint64_t value)
{
    volatile uint64_t *cell = (volatile uint64_t *)(imp->mesh_buffer + offset);
    cell[1] = imp->packed_rank_map;
    cell[2] = imp->tp_degree;
    __sync_synchronize();
    cell[0] = value;
    return SparkWeightdClientMeshBroadcast(
        imp->client, imp->physical_peer_mask, offset + 8u, offset + 8u, 16u, value, offset, imp->round_timeout_ns);
}

static inline SparkStatus tp_validate_base(
    SparkTpDeviceCollectiveImplementation *imp,
    volatile uint64_t *cell)
{
    __sync_synchronize();
    if (cell[1] == imp->packed_rank_map && cell[2] == imp->tp_degree)
        return SPARK_STATUS_OK;
    fprintf(stderr, "MESH-TOPOLOGY-MISMATCH rank=%u local=%016" PRIx64 "/%u peer=%016" PRIx64 "/%" PRIu64 "\n",
        imp->tp_rank, imp->packed_rank_map, imp->tp_degree, (uint64_t)cell[1], (uint64_t)cell[2]);
    SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
}

static inline SparkStatus tp_rebase_root(
    SparkTpDeviceCollectiveImplementation *imp,
    uint32_t band_index,
    uint64_t base_offset,
    volatile uint64_t *base_cell,
    uint32_t use_broadcast)
{
    uint64_t high = imp->round_seq;
    uint64_t base;
    if ((*base_cell >> SPARK_TP_DEVICE_COLLECTIVE_WAVE_STRIDE_BITS) > SPARK_TP_DEVICE_COLLECTIVE_CHAIN_ID_MASK ||
        (imp->round_seq >> SPARK_TP_DEVICE_COLLECTIVE_WAVE_STRIDE_BITS) > SPARK_TP_DEVICE_COLLECTIVE_CHAIN_ID_MASK) {
        fprintf(stderr, "CKEY-RESET rank=0 poisoned epoch cell=%" PRIu64 " round_seq=%" PRIu64 "\n",
            (uint64_t)*base_cell, imp->round_seq);
        *base_cell = UINT64_C(0);
        imp->round_seq = UINT64_C(0);
        imp->base_seen = UINT64_C(0);
        high = UINT64_C(0);
    }
    if (*base_cell > high)
        high = *base_cell;
    base = ((high / SPARK_TP_DEVICE_COLLECTIVE_WAVE_STRIDE) + UINT64_C(1)) * SPARK_TP_DEVICE_COLLECTIVE_WAVE_STRIDE;
    fprintf(stderr,
        "CKEY-REBASE rank=%u band=%u base=%" PRIu64 " high=%" PRIu64 " round_seq=%" PRIu64 " cell_before=%" PRIu64 "\n",
        imp->tp_rank, band_index, base, high, imp->round_seq, (uint64_t)*base_cell);
    base_cell[1] = imp->packed_rank_map;
    base_cell[2] = imp->tp_degree;
    __sync_synchronize();
    *base_cell = base;
    if (use_broadcast != 0u) {
        __sync_synchronize();
        SparkStatus status = tp_publish_base(imp, base_offset, base);
        if (status != SPARK_STATUS_OK)
            return status;
    }
    imp->base_seen = base;
    return SPARK_STATUS_OK;
}

static inline SparkStatus tp_rebase_peer(
    SparkTpDeviceCollectiveImplementation *imp,
    volatile uint64_t *base_cell,
    volatile uint64_t *cancel_cell,
    uint64_t deadline)
{
    uint64_t marker = imp->base_seen;
    while (*base_cell == marker) {
        if (tp_cancel_read(cancel_cell) != imp->cancel_seen) {
            fprintf(stderr, "REBASE-CANCEL-QUIET rank=%u cell=%" PRIu64 " marker=%" PRIu64 "\n",
                imp->tp_rank, (uint64_t)*base_cell, marker);
            return SPARK_STATUS_BUSY;
        }
        if (SparkMonotonicNs() >= deadline) {
            fprintf(stderr, "REBASE-TIMEOUT-QUIET rank=%u cell=%" PRIu64 " marker=%" PRIu64 "\n",
                imp->tp_rank, (uint64_t)*base_cell, marker);
            return SPARK_STATUS_BUSY;
        }
    }
    SparkStatus status = tp_validate_base(imp, base_cell);
    if (status != SPARK_STATUS_OK)
        return status;
    imp->base_seen = *base_cell;
    return SPARK_STATUS_OK;
}

static inline SparkStatus tp_rebase(SparkTpDeviceCollectiveImplementation *imp, uint32_t use_broadcast)
{
    uint32_t band_index = tp_band_idx(imp);
    uint64_t base_offset = tp_base_cell_off(band_index);
    volatile uint64_t *base_cell = (volatile uint64_t *)(imp->mesh_buffer + base_offset);
    volatile uint64_t *cancel_cell = tp_cancel_cell(imp, band_index);
    uint64_t deadline = SparkMonotonicNs() + imp->round_timeout_ns;
    SparkStatus status;

    imp->cancel_seen = tp_cancel_read(cancel_cell);
    imp->cancel_expected_seeded = 0u;
    if (imp->tp_rank == 0u)
        status = tp_rebase_root(imp, band_index, base_offset, base_cell, use_broadcast);
    else
        status = tp_rebase_peer(imp, base_cell, cancel_cell, deadline);
    if (status != SPARK_STATUS_OK)
        return status;
    imp->round_seq = imp->base_seen - UINT64_C(1);
    imp->round_wave_limit = imp->base_seen + SPARK_TP_DEVICE_COLLECTIVE_WAVE_STRIDE;
    imp->round_rebased = 1u;
    return SPARK_STATUS_OK;
}

static inline uint64_t tp_wave_epoch(const SparkTpDeviceCollectiveImplementation *imp, uint64_t request_id)
{
    uint64_t mix = imp->packed_rank_map ^ ((uint64_t)imp->tp_degree << 59u);
    mix ^= mix >> 33u;
    mix *= UINT64_C(0xff51afd7ed558ccd);
    mix ^= mix >> 33u;
    return UINT64_C(1) + mix % SPARK_TP_DEVICE_COLLECTIVE_EPOCH_KEYS + request_id;
}

static inline SparkStatus tp_seed_epoch(
    SparkTpDeviceCollectiveImplementation *imp,
    uint64_t epoch,
    void *queue)
{
    uint64_t *seed = (uint64_t *)(uintptr_t)(imp->published_host_cell + SPARK_TP_MESH_ROUND_CONTROL_WORDS);
    uint8_t *control = (uint8_t *)imp->round_control;
    void *target = queue != 0 ? queue : (imp->active_stream_valid != 0u ? imp->active_stream : 0);
    const size_t first = SPARK_TP_MESH_ROUND_CONTROL_WORD_CANCEL_EXPECTED;
    const size_t count = SPARK_TP_MESH_ROUND_CONTROL_WORD_SHIPPED_CELL - first;

    imp->cancel_seen = tp_cancel_read(tp_cancel_cell(imp, tp_band_idx(imp)));
    memset(seed + first, 0, count * sizeof(uint64_t));
    seed[SPARK_TP_MESH_ROUND_CONTROL_WORD_CANCEL_EXPECTED] = imp->cancel_seen;
    seed[SPARK_TP_MESH_ROUND_CONTROL_WORD_EPOCH] = epoch;
    if (target != 0) {
        if (SparkGpuMemcpyAsync(
                control + first * sizeof(uint64_t),
                seed + first,
                count * sizeof(uint64_t),
                SPARK_GPU_COPY_HOST_TO_DEVICE,
                target) != 0)
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        imp->seed_stream = target;
    } else if (SparkGpuMemcpy(
            control + first * sizeof(uint64_t),
            seed + first,
            count * sizeof(uint64_t),
            SPARK_GPU_COPY_HOST_TO_DEVICE) != 0) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    imp->chain_epoch = epoch;
    imp->round_index = UINT64_C(0);
    imp->cell_mirror = UINT64_C(0);
    imp->capture_rounds = 0u;
    imp->deferred_rounds = 0u;
    imp->pair_only_streak = 0u;
    imp->cancel_expected_seeded = 1u;
    imp->cancel_expected_value = imp->cancel_seen;
    imp->stats_cached = 0u;
    imp->settle_queued = 0u;
    return SPARK_STATUS_OK;
}

static inline SparkStatus tp_discard_unready_cells(SparkTpDeviceCollectiveImplementation *imp)
{
    void **allocations[2] = {&imp->round_control, &imp->arrival_ring};
    const char *phases[2] = {"free-control", "free-arrival"};
    SparkStatus status = SPARK_STATUS_OK;

    for (uint32_t i = 0u; i < 2u; i++) {
        if (*allocations[i] == 0)
            continue;
        int32_t result = SparkGpuFree(*allocations[i]);
        if (result == 0) {
            *allocations[i] = 0;
        } else {
            fprintf(stderr, "[MESH-CELLS-FAIL] rank=%u phase=%s cuda=%" PRId32 " (%s)\n",
                imp->tp_rank, phases[i], result, SparkGpuGetErrorString(result));
            status = SPARK_STATUS_IO_ERROR;
        }
    }
    return status;
}

static inline int32_t tp_alloc_cell_buffers(SparkTpDeviceCollectiveImplementation *imp, const char **phase_out)
{
    int32_t res;
    *phase_out = "alloc-arrival";
    res = SparkGpuMalloc(&imp->arrival_ring, 256u * sizeof(uint64_t));
    if (res != 0)
        return res;
    *phase_out = "zero-arrival";
    res = SparkGpuMemset(imp->arrival_ring, 0, 256u * sizeof(uint64_t));
    if (res != 0)
        return res;
    *phase_out = "alloc-control";
    res = SparkGpuMalloc(&imp->round_control, SPARK_TP_MESH_ROUND_CONTROL_BYTES);
    if (res != 0)
        return res;
    *phase_out = "zero-control";
    return SparkGpuMemset(imp->round_control, 0, SPARK_TP_MESH_ROUND_CONTROL_BYTES);
}

static inline int32_t tp_seed_cell_words(
    SparkTpDeviceCollectiveImplementation *imp,
    uint64_t seed,
    const char **phase_out)
{
    uint8_t *control = (uint8_t *)imp->round_control;
    uint64_t zero_epoch = UINT64_C(0);
    uint32_t band = tp_band_idx(imp);
    uint64_t shipped = imp->hardware_wait != 0u && imp->mesh_device != 0
        ? (uint64_t)(uintptr_t)(imp->mesh_device + SPARK_WEIGHTD_MESH_SHIPPED_ENTRY(band, imp->tp_rank))
        : 0u;
    uint64_t cancel = imp->hardware_wait != 0u && imp->mesh_device != 0
        ? (uint64_t)(uintptr_t)(imp->mesh_device + tp_cancel_cell_off(band))
        : 0u;
    int32_t res;

    *phase_out = "seed-round-tag";
    res = SparkGpuMemcpy(control + SPARK_TP_MESH_ROUND_CONTROL_WORD_ROUND_SEQ * sizeof(uint64_t),
        &imp->publish_ack_prev, sizeof(uint64_t), SPARK_GPU_COPY_HOST_TO_DEVICE);
    if (res != 0)
        return res;
    *phase_out = "seed-sequence";
    res = SparkGpuMemcpy(control + SPARK_TP_MESH_ROUND_CONTROL_WORD_SEQ * sizeof(uint64_t),
        &seed, sizeof(uint64_t), SPARK_GPU_COPY_HOST_TO_DEVICE);
    if (res != 0)
        return res;
    *phase_out = "seed-epoch";
    res = SparkGpuMemcpy(control + SPARK_TP_MESH_ROUND_CONTROL_WORD_EPOCH * sizeof(uint64_t),
        &zero_epoch, sizeof(uint64_t), SPARK_GPU_COPY_HOST_TO_DEVICE);
    if (res != 0)
        return res;
    *phase_out = "seed-shipped-cell";
    res = SparkGpuMemcpy(control + SPARK_TP_MESH_ROUND_CONTROL_WORD_SHIPPED_CELL * sizeof(uint64_t),
        &shipped, sizeof(uint64_t), SPARK_GPU_COPY_HOST_TO_DEVICE);
    if (res == 0)
        res = SparkGpuMemcpy(control + SPARK_TP_MESH_ROUND_CONTROL_WORD_CANCEL_CELL * sizeof(uint64_t),
            &cancel, sizeof(uint64_t), SPARK_GPU_COPY_HOST_TO_DEVICE);
    if (res != 0)
        return res;
    *phase_out = "alloc-readback";
    return SparkGpuHostAlloc((void **)&imp->published_host_cell, 2u * SPARK_TP_MESH_ROUND_CONTROL_BYTES, 0u);
}

static inline SparkStatus tp_ensure_cells(SparkTpDeviceCollectiveImplementation *imp)
{
    const char *phase = "init";
    uint64_t seed = imp->round_seq;
    int32_t res;
    uint8_t *control;

    if (imp->published_host_cell != 0)
        return SPARK_STATUS_OK;
    if (tp_discard_unready_cells(imp) != SPARK_STATUS_OK)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    res = tp_alloc_cell_buffers(imp, &phase);
    if (res == 0)
        res = tp_seed_cell_words(imp, seed, &phase);
    if (res != 0) {
        fprintf(stderr, "[MESH-CELLS-FAIL] rank=%u phase=%s cuda=%" PRId32 " (%s)\n",
            imp->tp_rank, phase, res, SparkGpuGetErrorString(res));
        (void)tp_discard_unready_cells(imp);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    control = (uint8_t *)imp->round_control;
    imp->round_seq_device = control + SPARK_TP_MESH_ROUND_CONTROL_WORD_ROUND_SEQ * sizeof(uint64_t);
    imp->cancel_expected = control + SPARK_TP_MESH_ROUND_CONTROL_WORD_CANCEL_EXPECTED * sizeof(uint64_t);
    imp->seq_cell = control + SPARK_TP_MESH_ROUND_CONTROL_WORD_SEQ * sizeof(uint64_t);
    imp->epoch_cell = control + SPARK_TP_MESH_ROUND_CONTROL_WORD_EPOCH * sizeof(uint64_t);
    imp->error_word = control + SPARK_TP_MESH_ROUND_CONTROL_WORD_ERROR * sizeof(uint64_t);
    imp->diag_word = control + SPARK_TP_MESH_ROUND_CONTROL_WORD_DIAG * sizeof(uint64_t);
    imp->cell_mirror = seed;
    return SPARK_STATUS_OK;
}
#define SparkTpDeviceCollectiveEnsureCells tp_ensure_cells

static inline SparkStatus tp_alloc_pair_share(SparkTpDeviceCollectiveImplementation *imp)
{
    const uint64_t elements = (uint64_t)imp->max_active_sequence_count * imp->local_hidden_dimension / imp->tp_degree;
    if (imp->tp_degree < 4u || (imp->tp_degree & 1u) != 0u)
        return SPARK_STATUS_OK;
    if (imp->pair_share != 0 || imp->pair_link == 0u)
        return SPARK_STATUS_OK;
    if (SparkGpuMalloc((void **)&imp->pair_share, (size_t)(elements * sizeof(uint16_t))) != 0) {
        imp->pair_share = 0;
        fprintf(stderr,
            "MESH-PAIR-SHARE-FAIL rank=%u bytes=%" PRIu64 ": the pair-first all-reduce share does not fit\n",
            imp->tp_rank, elements * (uint64_t)sizeof(uint16_t));
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    imp->pair_share_elements = elements;
    return SPARK_STATUS_OK;
}

static inline SparkStatus tp_map_staging(SparkTpDeviceCollectiveImplementation *imp)
{
    SparkWeightdClient *target = imp->lane_client != 0 ? imp->lane_client : imp->client;
    SparkStatus status = SparkWeightdClientMeshStagingMap(target, &imp->staging_mapping, imp->round_timeout_ns);
    if (status != SPARK_STATUS_OK) {
        imp->staging_mapping = 0;
        fprintf(stderr, "MESH-STAGING-MAP-FAIL rank=%u status=%" PRId32 ": staging export failed\n",
            imp->tp_rank, (int32_t)status);
        return status;
    }
    if (tp_pageable_coherent() == 0u) {
        int32_t res = SparkGpuHostRegister(
            imp->staging_mapping,
            (size_t)SPARK_WEIGHTD_MESH_STAGING_BYTES,
            SPARK_GPU_HOST_REGISTER_PORTABLE | SPARK_GPU_HOST_REGISTER_MAPPED);
        if (res != 0) {
            fprintf(stderr,
                "MESH-STAGING-REGISTER-FAIL rank=%u ptr=%p staging_bytes=%" PRIu64 " cuda=%" PRId32 " (%s)\n",
                imp->tp_rank, imp->staging_mapping, (uint64_t)SPARK_WEIGHTD_MESH_STAGING_BYTES,
                res, SparkGpuGetErrorString(res));
            (void)munmap(imp->staging_mapping, SPARK_WEIGHTD_MESH_STAGING_BYTES);
            imp->staging_mapping = 0;
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
        imp->staging_registered = 1u;
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus tp_validate_hw_req(const SparkWeightdMeshWaitRequest *req)
{
    if (req->request_id == UINT64_MAX)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    if (req->version != 0u && req->version != SPARK_WEIGHTD_MESH_WAIT_VERSION)
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    if (req->request_id != 0u && req->ready != 1u)
        return SPARK_STATUS_BUSY;
    return SPARK_STATUS_OK;
}

static inline SparkStatus tp_prepare_hw_staging(SparkTpDeviceCollectiveImplementation *imp, uint32_t band)
{
    int32_t result;
    if (imp->staging_device != 0)
        return tp_alloc_pair_share(imp);
    if (imp->staging_mapping == 0) {
        SparkStatus st = tp_map_staging(imp);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    result = SparkTpMeshLaunchersRegistered->hardware_prepare(imp->staging_mapping, (void **)&imp->staging_device);
    if (result == 0) {
        imp->slice_routes = SPARK_TP_MESH_ROUTES_SLICE | SPARK_TP_MESH_ROUTES_PEER;
        fprintf(stderr, "MESH-PEER-ROUTES rank=%u band=%u staging_bytes=%" PRIu64 "\n",
            imp->tp_rank, band, (uint64_t)SPARK_WEIGHTD_MESH_STAGING_BYTES);
        return tp_alloc_pair_share(imp);
    }
    imp->staging_device = 0;
    fprintf(stderr, "MESH-WAIT-PREPARE-FAIL rank=%u cuda=%" PRId32 " (%s)\n",
        imp->tp_rank, result, SparkGpuGetErrorString(result));
    SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}

static inline SparkStatus tp_prepare_hw(SparkTpDeviceCollectiveImplementation *imp)
{
    uint32_t band;
    uint64_t caps;
    SparkStatus st;
    SparkWeightdMeshWaitRequest *req;

    if (imp->hardware_wait == 0u)
        return SPARK_STATUS_OK;
    band = tp_band_idx(imp);
    req = (SparkWeightdMeshWaitRequest *)(imp->mesh_buffer + SPARK_WEIGHTD_MESH_WAIT_ENTRY(band, imp->tp_rank));
    st = tp_validate_hw_req(req);
    if (st != SPARK_STATUS_OK)
        return st;
    if (imp->mesh_device == 0) {
        int32_t result = SparkTpMeshLaunchersRegistered->hardware_prepare(imp->mesh_buffer, (void **)&imp->mesh_device);
        if (result != 0) {
            imp->mesh_device = 0;
            fprintf(stderr, "MESH-WAIT-PREPARE-FAIL rank=%u cuda=%" PRId32 " (%s)\n",
                imp->tp_rank, result, SparkGpuGetErrorString(result));
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
    }
    caps = __atomic_load_n(&req->capabilities, __ATOMIC_ACQUIRE);
    if ((caps & SPARK_WEIGHTD_MESH_CAPABILITIES) != SPARK_WEIGHTD_MESH_CAPABILITIES) {
        fprintf(stderr, "MESH-CAPABILITY-MISSING rank=%u band=%u have=%" PRIx64 " need=%" PRIx64 "\n",
            imp->tp_rank, band, caps, (uint64_t)SPARK_WEIGHTD_MESH_CAPABILITIES);
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    }
    imp->pair_link = (caps & SPARK_WEIGHTD_MESH_CAPABILITY_PAIR_LINK) != 0u ? 1u : 0u;
    return tp_prepare_hw_staging(imp, band);
}

static inline SparkStatus tp_acquire_lane(
    const SparkTpDeviceCollectiveConfig *cfg,
    SparkTpDeviceCollectiveImplementation *imp)
{
    SparkStatus status;
    uint32_t lane = 0u;
    SparkWeightdClient *owner = cfg->mesh_lane_client;

    status = SparkTpMeshTopo(cfg->tp_rank, cfg->tp_degree, cfg->mesh_ranks, &imp->mesh_topology);
    if (status != SPARK_STATUS_OK)
        return status;
    for (uint32_t i = 0u; i < cfg->tp_degree; i++) {
        uint32_t physical = imp->mesh_topology.physical_ranks[i];
        imp->packed_rank_map |= (uint64_t)physical << (4u * i);
        if (i != cfg->tp_rank)
            imp->physical_peer_mask |= (uint32_t)(UINT64_C(1) << physical);
    }
    if (owner == 0) {
        if (cfg->mesh_lane != SPARK_WEIGHTD_LANE_NONE && cfg->mesh_lane >= SPARK_WEIGHTD_MESH_MAX_LANES)
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        owner = imp->client;
        status = SparkWeightdClientLaneAcquire(
            owner, cfg->mesh_lane, &imp->mesh_topology, &lane, imp->round_timeout_ns);
        if (status != SPARK_STATUS_OK)
            return status;
    }
    status = SparkWeightdClientLaneBind(owner, imp->client, cfg->mesh_band_index, &imp->mesh_topology, &lane);
    if (status != SPARK_STATUS_OK)
        return status;
    imp->lane_client = owner;
    imp->mesh_band_index = cfg->mesh_band_index;
    imp->band_base = (uint64_t)(2u * lane + cfg->mesh_band_index) *
        SPARK_WEIGHTD_MESH_SLOT_BYTES * SPARK_WEIGHTD_MESH_SLOTS_PER_BAND;
    fprintf(stderr, "MESH-LANE rank=%u lane=%u band=%u ownership=%s\n",
        imp->tp_rank, lane, 2u * lane + cfg->mesh_band_index, owner == imp->client ? "owned" : "borrowed");
    fprintf(stderr, "MESH-TOPOLOGY rank=%u degree=%u physical=%u map=%016" PRIx64 " peers=%04x\n",
        cfg->tp_rank, cfg->tp_degree, imp->mesh_topology.physical_ranks[cfg->tp_rank],
        imp->packed_rank_map, imp->physical_peer_mask);
    return SPARK_STATUS_OK;
}

static inline void tp_clear_band_tails(SparkTpDeviceCollectiveImplementation *imp)
{
    uint32_t band_index = tp_band_idx(imp);
    volatile uint64_t *entry = (volatile uint64_t *)(
        imp->mesh_buffer + SPARK_WEIGHTD_MESH_DOORBELL_ENTRY(band_index, imp->tp_rank));

    for (uint32_t peer = 0u; peer < SPARK_WEIGHTD_MESH_RANKS_PER_BAND; peer++) {
        volatile uint64_t *pe = (volatile uint64_t *)(
            imp->mesh_buffer + SPARK_WEIGHTD_MESH_DOORBELL_ENTRY(band_index, peer));
        if (pe[0] > imp->round_seq)
            imp->round_seq = pe[0];
        if (pe[SPARK_WEIGHTD_MESH_DOORBELL_ALT_WORDS] > imp->round_seq)
            imp->round_seq = pe[SPARK_WEIGHTD_MESH_DOORBELL_ALT_WORDS];
    }
    for (uint32_t peer = 0u; peer < SPARK_WEIGHTD_MESH_RANKS_PER_BAND; peer++) {
        for (uint64_t parity = 0u; parity < SPARK_WEIGHTD_MESH_SLOTS_PER_RANK; parity++)
            *(volatile uint64_t *)(tp_peer_slot(imp, peer, parity) + imp->slot_bytes - 8u) = UINT64_C(0);
    }
    __sync_synchronize();
    imp->publish_ack_prev = entry[0] > entry[SPARK_WEIGHTD_MESH_DOORBELL_ALT_WORDS]
        ? entry[0]
        : entry[SPARK_WEIGHTD_MESH_DOORBELL_ALT_WORDS];
    imp->base_seen = *(volatile uint64_t *)(imp->mesh_buffer + tp_base_cell_off(band_index));
}

static inline SparkStatus tp_validate_create_cfg(const SparkTpDeviceCollectiveConfig *cfg)
{
    if (cfg->abi_version != SPARK_TP_DEVICE_COLLECTIVE_ABI_VERSION)
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    if (cfg->tp_degree == 0u || cfg->tp_degree > SPARK_TP_DEVICE_COLLECTIVE_MAX_DEGREE ||
        cfg->tp_rank >= cfg->tp_degree)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (cfg->local_hidden_dimension == 0u || cfg->max_active_sequence_count == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (cfg->operation_timeout_milli == 0u || cfg->mesh_band_index >= 2u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (cfg->backend_kind != SPARK_TP_DEVICE_COLLECTIVE_BACKEND_HIDDEN_TRANSPORT)
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    if (SparkTpMeshLaunchersRegistered == 0) {
        fprintf(stderr, "tp device collective refused: no mesh launchers registered\n");
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    }
    if (cfg->weightd_socket_path == 0 || cfg->weightd_socket_path[0] == '\0') {
        fprintf(stderr, "tp device collective refused: the configuration names no weightd socket\n");
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (cfg->wait_mode != SPARK_TP_DEVICE_COLLECTIVE_WAIT_SPIN &&
        cfg->wait_mode != SPARK_TP_DEVICE_COLLECTIVE_WAIT_HARDWARE) {
        fprintf(stderr, "MESH-WAIT-CONFIG-FAIL value=%u expected=spin|hardware\n", cfg->wait_mode);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

static inline void tp_destroy_gpu_buffers(SparkTpDeviceCollectiveImplementation *imp)
{
    if (imp->round_control != 0) {
        (void)SparkGpuFree(imp->round_control);
        imp->round_control = 0;
        imp->seq_cell = 0;
        imp->epoch_cell = 0;
        imp->round_seq_device = 0;
        imp->error_word = 0;
        imp->diag_word = 0;
        imp->cancel_expected = 0;
    }
    if (imp->arrival_ring != 0) {
        (void)SparkGpuFree(imp->arrival_ring);
        imp->arrival_ring = 0;
    }
    if (imp->f32_scratch != 0) {
        (void)SparkGpuFree(imp->f32_scratch);
        imp->f32_scratch = 0;
    }
    if (imp->pair_share != 0) {
        (void)SparkGpuFree(imp->pair_share);
        imp->pair_share = 0;
    }
    if (imp->published_host_cell != 0) {
        (void)SparkGpuFreeHost((void *)imp->published_host_cell);
        imp->published_host_cell = 0;
    }
}

static inline void tp_destroy_mappings(SparkTpDeviceCollectiveImplementation *imp)
{
    if (imp->owned_mesh_mapping != 0) {
        (void)munmap(imp->owned_mesh_mapping, SPARK_WEIGHTD_MESH_REGION_BYTES);
        imp->owned_mesh_mapping = 0;
    }
    if (imp->staging_registered != 0u) {
        (void)SparkGpuHostUnregister(imp->staging_mapping);
        imp->staging_registered = 0u;
    }
    if (imp->staging_mapping != 0) {
        (void)munmap(imp->staging_mapping, SPARK_WEIGHTD_MESH_STAGING_BYTES);
        imp->staging_mapping = 0;
    }
    imp->staging_device = 0;
}

#endif
