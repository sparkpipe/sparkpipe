#ifndef SPARK_TP_DEVICE_COLLECTIVE_INTERNAL_H
#define SPARK_TP_DEVICE_COLLECTIVE_INTERNAL_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "sparkpipe/spark_tp_device_collective.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_status.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_weightd.h"
#include "../../model-families/common/include/sparkpipe/spark_tp_mesh_round_control.h"
#include "sparkpipe/spark_gpu.h"
#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <sched.h>
#include <semaphore.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define SPARK_TP_COLLECTIVE_POOL_CAP 64u
extern const SparkTpMeshLaunchers *SparkTpMeshLaunchersRegistered;

_Static_assert(sizeof(SparkTpMeshRoundControl) == SPARK_TP_MESH_ROUND_CONTROL_BYTES, "round control size");
_Static_assert(offsetof(SparkTpMeshRoundControl, seq) ==
    SPARK_TP_MESH_ROUND_CONTROL_WORD_SEQ * sizeof(uint64_t), "seq word");
_Static_assert(offsetof(SparkTpMeshRoundControl, epoch) ==
    SPARK_TP_MESH_ROUND_CONTROL_WORD_EPOCH * sizeof(uint64_t), "epoch word");
_Static_assert(offsetof(SparkTpMeshRoundControl, round_seq) ==
    SPARK_TP_MESH_ROUND_CONTROL_WORD_ROUND_SEQ * sizeof(uint64_t), "round_seq word");
_Static_assert(offsetof(SparkTpMeshRoundControl, error_word) ==
    SPARK_TP_MESH_ROUND_CONTROL_WORD_ERROR * sizeof(uint64_t), "error word");
_Static_assert(offsetof(SparkTpMeshRoundControl, diag_word) ==
    SPARK_TP_MESH_ROUND_CONTROL_WORD_DIAG * sizeof(uint64_t), "diag word");
_Static_assert(offsetof(SparkTpMeshRoundControl, fault_phase) ==
    SPARK_TP_MESH_ROUND_CONTROL_WORD_FAULT_PHASE * sizeof(uint64_t), "fault phase word");
_Static_assert(offsetof(SparkTpMeshRoundControl, fault_hits) ==
    SPARK_TP_MESH_ROUND_CONTROL_WORD_FAULT_HITS * sizeof(uint64_t), "fault hits word");
_Static_assert(offsetof(SparkTpMeshRoundControl, guard_poisons) ==
    SPARK_TP_MESH_ROUND_CONTROL_WORD_GUARD_POISONS * sizeof(uint64_t), "guard poison word");
_Static_assert(SPARK_TP_MESH_ROUND_CONTROL_WORD_GUARD_POISONS + 1u ==
    SPARK_TP_MESH_ROUND_CONTROL_WORD_FAULT_PHASE + SPARK_TP_MESH_ROUND_CONTROL_RECORD_WORDS, "record words");
_Static_assert(offsetof(SparkTpMeshRoundControl, cancel_expected) ==
    SPARK_TP_MESH_ROUND_CONTROL_WORD_CANCEL_EXPECTED * sizeof(uint64_t), "cancel word");
_Static_assert(offsetof(SparkTpMeshRoundControl, shipped_cell) ==
    SPARK_TP_MESH_ROUND_CONTROL_WORD_SHIPPED_CELL * sizeof(uint64_t), "shipped cell word");
_Static_assert(offsetof(SparkTpMeshRoundControl, cancel_cell) ==
    SPARK_TP_MESH_ROUND_CONTROL_WORD_CANCEL_CELL * sizeof(uint64_t), "cancel cell word");
_Static_assert(offsetof(SparkTpMeshRoundControl, round_seq_prior) ==
    SPARK_TP_MESH_ROUND_CONTROL_WORD_ROUND_SEQ_PRIOR * sizeof(uint64_t), "prior round tag word");
_Static_assert(offsetof(SparkTpMeshRoundControl, first_arrival_ns) ==
    SPARK_TP_MESH_ROUND_CONTROL_WORD_FIRST_ARRIVAL_NS * sizeof(uint64_t), "first arrival word");

#define SPARK_TP_DEVICE_COLLECTIVE_STAGING_SETS (SPARK_WEIGHTD_MESH_SLOTS_PER_RANK * 16u)
#define SPARK_TP_COMPLETION_CAP 1024u
#define SPARK_TP_DEVICE_COLLECTIVE_WAVE_STRIDE_BITS 10u
#define SPARK_TP_DEVICE_COLLECTIVE_WAVE_STRIDE (UINT64_C(1) << SPARK_TP_DEVICE_COLLECTIVE_WAVE_STRIDE_BITS)
#define SPARK_TP_DEVICE_COLLECTIVE_ROUND_SPIN_TIMEOUT_NS (UINT64_C(120) * UINT64_C(1000000000))

typedef struct SparkTpDeviceCollectiveStagingSet {
    uint64_t seq;
    uint64_t bytes;
    uint64_t slot;
} SparkTpDeviceCollectiveStagingSet;

typedef struct SparkTpCompletionSlot {
    _Atomic uint64_t seq;
    SparkStatus status;
    uint64_t ordinal;
    SparkTpDeviceCollectiveSubmission submission;
} SparkTpCompletionSlot;

typedef struct SparkTpDeviceCollectiveImplementation {
    SparkWeightdClient *client;
    SparkWeightdClient *lane_client;
    uint32_t mesh_band_index;
    SparkWeightdMeshTopology mesh_topology;
    uint32_t physical_peer_mask;
    uint64_t packed_rank_map;
    uint64_t mesh_activity_generation;
    uint32_t mesh_activity_active;
    uint32_t active_stream_valid;
    SparkDeviceQueue *active_stream;
    SparkDeviceQueue *seed_stream;
    uint8_t *mesh_buffer;
    void *owned_mesh_mapping;
    uint8_t *mesh_device;
    void *staging_mapping;
    uint8_t *staging_device;
    uint32_t staging_registered;
    uint32_t hardware_wait;
    struct SparkTpDeviceCollectiveImplementation *registration_next;
    uint32_t mesh_registered;
    uint32_t slice_routes;
    uint32_t path_logged[SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16 + 1u];
    uint64_t band_base;
    uint64_t slot_bytes;
    uint64_t round_timeout_ns;
    uint64_t round_seq;
    uint64_t base_seen;
    uint64_t round_wave_limit;
    uint64_t chain_key;
    uint64_t chain_epoch;
    uint64_t round_index;
    uint64_t cancel_epoch;
    uint64_t publish_ack_prev;
    SparkTpDeviceCollectiveStagingSet staging[SPARK_TP_DEVICE_COLLECTIVE_STAGING_SETS];
    void *round_control;
    SparkTpMeshRoundControl round_control_host;
    void *seq_cell;
    void *epoch_cell;
    void *round_seq_device;
    void *error_word;
    void *diag_word;
    void *arrival_ring;
    void *cancel_expected;
    volatile uint64_t *published_host_cell;
    uint32_t capture_armed;
    uint32_t pair_gather;
    uint32_t pair_link;
    uint32_t pair_first;
    uint32_t pair_only_streak;
    uint32_t round_rebased;
    uint32_t cancel_expected_seeded;
    uint32_t stats_cached;
    uint32_t settle_queued;
    uint64_t cancel_expected_value;
    uint64_t cell_mirror;
    uint32_t capture_rounds;
    uint32_t capture_parity;
    uint32_t split_state;
    uint32_t split_operation;
    SparkTpDeviceCollectiveSubmission split_submission;
    uint64_t deferred_rounds;
    uint64_t cancel_seen;
    uint32_t round_deadline_ms;
    pthread_t completion_thread;
    uint32_t completion_thread_live;
    uint32_t comp_sem_ready;
    _Atomic uint32_t completion_stop;
    _Atomic uint32_t comp_reserved;
    _Atomic uint64_t comp_tail;
    uint64_t comp_head;
    sem_t comp_sem;
    SparkTpCompletionSlot comp_ring[SPARK_TP_COMPLETION_CAP];
    SparkTpDeviceCollectiveCombineBf16Function combine_bf16;
    SparkTpDeviceCollectiveCombineU64MaxFunction combine_u64_max;
    SparkTpDeviceCollectiveCombineFusedBf16Function combine_fused_bf16;
    SparkTpDeviceCollectiveCombineGatherBf16Function combine_gather_bf16;
    float *f32_scratch;
    uint64_t f32_scratch_bytes;
    uint16_t *pair_share;
    uint64_t pair_share_elements;
    uint32_t max_active_sequence_count;
    void *combine_context;
    uint32_t tp_rank;
    uint32_t tp_degree;
    uint32_t local_hidden_dimension;
    uint64_t round_ns_total;
    uint64_t round_count;
} SparkTpDeviceCollectiveImplementation;

extern _Atomic uint32_t g_tp_reg_lock;
extern SparkTpDeviceCollectiveImplementation *g_tp_reg_owners;
extern _Atomic uint64_t g_tp_slot_mask;
extern SparkTpDeviceCollectiveImplementation g_tp_slots[SPARK_TP_COLLECTIVE_POOL_CAP];

static inline void tp_reg_lock_acquire(void)
{
    while (atomic_exchange_explicit(&g_tp_reg_lock, 1u, memory_order_acquire) != 0u)
        sched_yield();
}

static inline void tp_reg_lock_release(void)
{
    atomic_store_explicit(&g_tp_reg_lock, 0u, memory_order_release);
}

static inline uint64_t tp_base_cell_off(uint32_t band_index)
{
    return SPARK_WEIGHTD_MESH_DOORBELL_OFFSET +
        (SPARK_WEIGHTD_MESH_DOORBELL_CELL_BASE + 2u * band_index) * SPARK_WEIGHTD_MESH_DOORBELL_ENTRY_BYTES;
}

static inline uint64_t tp_cancel_cell_off(uint32_t band_index)
{
    return SPARK_WEIGHTD_MESH_DOORBELL_OFFSET +
        (SPARK_WEIGHTD_MESH_DOORBELL_CELL_CANCEL + 2u * band_index) * SPARK_WEIGHTD_MESH_DOORBELL_ENTRY_BYTES;
}

static inline uint32_t tp_band_idx(const SparkTpDeviceCollectiveImplementation *imp)
{
    return (uint32_t)(imp->band_base / (SPARK_WEIGHTD_MESH_SLOT_BYTES * SPARK_WEIGHTD_MESH_SLOTS_PER_BAND));
}

static inline uint64_t tp_spin_budget_ns(const SparkTpDeviceCollectiveImplementation *imp)
{
    return imp->round_timeout_ns < SPARK_TP_DEVICE_COLLECTIVE_ROUND_SPIN_TIMEOUT_NS
        ? imp->round_timeout_ns
        : SPARK_TP_DEVICE_COLLECTIVE_ROUND_SPIN_TIMEOUT_NS;
}

static inline uint8_t *tp_peer_slot(const SparkTpDeviceCollectiveImplementation *imp, uint32_t rank, uint64_t parity)
{
    return imp->mesh_buffer + imp->band_base +
        ((uint64_t)rank * SPARK_WEIGHTD_MESH_SLOTS_PER_RANK + parity) * imp->slot_bytes;
}

static inline volatile uint64_t *tp_cancel_cell(const SparkTpDeviceCollectiveImplementation *imp, uint32_t band_index)
{
    return (volatile uint64_t *)(imp->mesh_buffer + tp_cancel_cell_off(band_index));
}

static inline uint32_t tp_row_elems(
    const SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub)
{
    return sub->row_elements != 0u ? sub->row_elements : imp->local_hidden_dimension;
}

static inline uint32_t tp_deferred(
    const SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub)
{
    if (imp->capture_armed != 0u || imp->hardware_wait == 0u || sub->completion_function != 0)
        return 0u;
    return (sub->flags & SPARK_TP_DEVICE_COLLECTIVE_SUBMISSION_STREAM_ORDERED_COMPLETION) != 0u ? 1u : 0u;
}

static inline void tp_invoke_completion(
    const SparkTpDeviceCollectiveSubmission *sub,
    uint64_t ordinal,
    SparkStatus status)
{
    SparkTpDeviceCollectiveCompletion completion;
    if (sub->completion_function == 0)
        return;
    memset(&completion, 0, sizeof(completion));
    completion.abi_version = SPARK_TP_DEVICE_COLLECTIVE_ABI_VERSION;
    completion.descriptor_bytes = sizeof(completion);
    completion.status = status;
    completion.slot_index = sub->slot_index;
    completion.ordinal = ordinal;
    completion.credit_index = 0u;
    completion.generation = ordinal + 1u;
    sub->completion_function(sub->completion_context, &completion);
}

static inline int32_t tp_comp_init(SparkTpDeviceCollectiveImplementation *imp)
{
    for (uint32_t i = 0u; i < SPARK_TP_COMPLETION_CAP; ++i)
        atomic_init(&imp->comp_ring[i].seq, (uint64_t)i);
    atomic_init(&imp->completion_stop, 0u);
    atomic_init(&imp->comp_reserved, 0u);
    atomic_init(&imp->comp_tail, 0u);
    imp->comp_head = 0u;
    if (sem_init(&imp->comp_sem, 0, 0u) != 0)
        return -1;
    imp->comp_sem_ready = 1u;
    return 0;
}

static inline uint32_t tp_comp_reserve(SparkTpDeviceCollectiveImplementation *imp)
{
    uint32_t cur = atomic_load_explicit(&imp->comp_reserved, memory_order_acquire);
    while (cur < SPARK_TP_COMPLETION_CAP) {
        if (atomic_compare_exchange_weak_explicit(
                &imp->comp_reserved, &cur, cur + 1u, memory_order_acq_rel, memory_order_acquire))
            return 1u;
    }
    return 0u;
}

static inline void tp_comp_unreserve(SparkTpDeviceCollectiveImplementation *imp)
{
    atomic_fetch_sub_explicit(&imp->comp_reserved, 1u, memory_order_acq_rel);
}

static inline void tp_comp_publish(
    SparkTpDeviceCollectiveImplementation *imp,
    const SparkTpDeviceCollectiveSubmission *sub,
    SparkStatus status)
{
    uint64_t pos = atomic_fetch_add_explicit(&imp->comp_tail, 1u, memory_order_acq_rel);
    SparkTpCompletionSlot *slot = &imp->comp_ring[pos & (SPARK_TP_COMPLETION_CAP - 1u)];
    while (atomic_load_explicit(&slot->seq, memory_order_acquire) != pos)
        sched_yield();
    slot->submission = *sub;
    slot->ordinal = sub->ordinal;
    slot->status = status;
    atomic_store_explicit(&slot->seq, pos + 1u, memory_order_release);
    (void)sem_post(&imp->comp_sem);
}

static inline void *tp_comp_worker(void *argument)
{
    SparkTpDeviceCollectiveImplementation *imp = (SparkTpDeviceCollectiveImplementation *)argument;
    for (;;) {
        while (sem_wait(&imp->comp_sem) != 0) {
            if (errno != EINTR)
                return 0;
        }
        uint64_t pos = imp->comp_head;
        SparkTpCompletionSlot *slot = &imp->comp_ring[pos & (SPARK_TP_COMPLETION_CAP - 1u)];
        if (atomic_load_explicit(&slot->seq, memory_order_acquire) == pos + 1u) {
            SparkTpDeviceCollectiveSubmission sub = slot->submission;
            uint64_t ord = slot->ordinal;
            SparkStatus st = slot->status;
            imp->comp_head = pos + 1u;
            atomic_store_explicit(&slot->seq, pos + SPARK_TP_COMPLETION_CAP, memory_order_release);
            atomic_fetch_sub_explicit(&imp->comp_reserved, 1u, memory_order_acq_rel);
            tp_invoke_completion(&sub, ord, st);
        } else if (atomic_load_explicit(&imp->completion_stop, memory_order_acquire) != 0u) {
            break;
        }
    }
    return 0;
}

static inline void tp_comp_stop_join(SparkTpDeviceCollectiveImplementation *imp)
{
    if (imp->completion_thread_live != 0u) {
        atomic_store_explicit(&imp->completion_stop, 1u, memory_order_release);
        (void)sem_post(&imp->comp_sem);
        (void)pthread_join(imp->completion_thread, 0);
        imp->completion_thread_live = 0u;
    }
    if (imp->comp_sem_ready != 0u) {
        (void)sem_destroy(&imp->comp_sem);
        imp->comp_sem_ready = 0u;
    }
}

static inline SparkStatus tp_stream_terminal(SparkDeviceQueue *stream)
{
    int32_t result = SparkGpuStreamQuery(stream);
    if (result == SPARK_GPU_ERROR_NOT_READY)
        return SPARK_STATUS_BUSY;
    if (result != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    return SPARK_STATUS_OK;
}

static inline SparkStatus tp_begin_activity(SparkTpDeviceCollectiveImplementation *imp)
{
    SparkStatus status;
    if (atomic_load_explicit(&imp->completion_stop, memory_order_acquire) != 0u)
        return SPARK_STATUS_BUSY;
    if (imp->mesh_activity_active != 0u)
        return SPARK_STATUS_OK;
    if (imp->mesh_activity_generation == UINT64_MAX)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    status = SparkWeightdClientMeshActivity(
        imp->client, ++imp->mesh_activity_generation, 1u, imp->round_timeout_ns);
    if (status == SPARK_STATUS_OK)
        imp->mesh_activity_active = 1u;
    return status;
}

static inline SparkStatus tp_use_stream(SparkTpDeviceCollectiveImplementation *imp, SparkDeviceQueue *stream)
{
    SparkStatus status;
    if (imp->seed_stream != 0 && imp->seed_stream != stream && SparkGpuStreamSynchronize(imp->seed_stream) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    imp->seed_stream = 0;
    if (imp->active_stream_valid != 0u && imp->active_stream != stream) {
        status = tp_stream_terminal(imp->active_stream);
        if (status != SPARK_STATUS_OK)
            return status;
    }
    status = tp_begin_activity(imp);
    if (status == SPARK_STATUS_OK) {
        imp->active_stream = stream;
        imp->active_stream_valid = 1u;
    }
    return status;
}

static inline SparkStatus tp_end_activity(SparkTpDeviceCollectiveImplementation *imp)
{
    SparkStatus status;
    if (imp->mesh_activity_active == 0u)
        return SPARK_STATUS_OK;
    status = SparkWeightdClientMeshActivity(
        imp->client, imp->mesh_activity_generation, 0u, imp->round_timeout_ns);
    if (status == SPARK_STATUS_OK) {
        imp->mesh_activity_active = 0u;
        imp->active_stream = 0;
        imp->seed_stream = 0;
        imp->active_stream_valid = 0u;
    }
    return status;
}

static const uint64_t g_tp_mesh_record_zero[SPARK_TP_MESH_ROUND_CONTROL_RECORD_WORDS] = {
    0u, 0u, 0u, 0u, 0u, 0u
};

static inline void tp_report_records(SparkTpDeviceCollectiveImplementation *imp, volatile uint64_t *words)
{
    if (SparkTpMeshRecordPrint(stderr, imp->tp_rank, words) == 0u)
        return;
    for (uint32_t i = 0u; i < SPARK_TP_MESH_ROUND_CONTROL_RECORD_WORDS; i++)
        words[SPARK_TP_MESH_ROUND_CONTROL_WORD_FAULT_PHASE + i] = 0u;
    if (SparkGpuMemcpy(
            (uint8_t *)imp->round_control + SPARK_TP_MESH_ROUND_CONTROL_WORD_FAULT_PHASE * sizeof(uint64_t),
            g_tp_mesh_record_zero,
            sizeof(g_tp_mesh_record_zero),
            SPARK_GPU_COPY_HOST_TO_DEVICE) != 0) {
        fprintf(stderr, "MESH-RECORD-CLEAR-FAIL rank=%u cuda=%s\n",
            imp->tp_rank, SparkGpuGetErrorString(SparkGpuGetLastError()));
    }
}
#define SparkTpDeviceCollectiveReportRecords tp_report_records

static inline SparkStatus tp_read_control(SparkTpDeviceCollectiveImplementation *imp, SparkDeviceQueue *stream)
{
    if (SparkGpuMemcpyAsync(
            (void *)imp->published_host_cell,
            imp->round_control,
            SPARK_TP_MESH_ROUND_CONTROL_BYTES,
            SPARK_GPU_COPY_DEVICE_TO_HOST,
            stream) != 0 ||
        SparkGpuStreamSynchronize(stream) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    tp_report_records(imp, imp->published_host_cell);
    memcpy(&imp->round_control_host, (const void *)imp->published_host_cell, sizeof(imp->round_control_host));
    imp->publish_ack_prev = imp->round_control_host.round_seq;
    imp->cell_mirror = imp->round_control_host.seq;
    imp->round_seq = imp->round_control_host.seq;
    return SPARK_STATUS_OK;
}

#endif
