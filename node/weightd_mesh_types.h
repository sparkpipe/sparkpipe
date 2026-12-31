#ifndef SPARKPIPE_NODE_WEIGHTD_MESH_TYPES_H
#define SPARKPIPE_NODE_WEIGHTD_MESH_TYPES_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "sparkpipe/spark_status.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_weightd_mesh_hybrid.h"
#include "sparkpipe/spark_latency_histogram.h"
#include "sparkpipe/spark_sha256.h"
#include <infiniband/verbs.h>
#include <infiniband/mlx5dv.h>
#include <endian.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static inline uint32_t node_cpu_capacity(uint32_t cpu)
{
    char p[96], b[32];
    int32_t fd;
    ssize_t n;
    snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%u/cpu_capacity", cpu);
    fd = open(p, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return 0u;
    n = read(fd, b, sizeof b - 1u);
    close(fd);
    if (n <= 0)
        return 0u;
    b[n] = '\0';
    return (uint32_t)strtoul(b, 0, 10);
}


#define SPARK_WEIGHTD_MESH_PEERS (SPARK_WEIGHTD_MESH_RANKS_PER_BAND - 1u)
#define SPARK_WEIGHTD_MESH_CQ_ENTRIES 16384u
#define SPARK_WEIGHTD_MESH_SEND_CAPACITY 64u
#define SPARK_WEIGHTD_MESH_SQ_SLOTS 2048u
#define SPARK_WEIGHTD_MESH_MAGIC UINT64_C(0x4d45534830303131)
#define SPARK_WEIGHTD_MESH_PORTS 2u
#define SPARK_WEIGHTD_MESH_PORT_PENDING 0u
#define SPARK_WEIGHTD_MESH_PORT_UP 1u
#define SPARK_WEIGHTD_MESH_PORT_UNUSED 2u
#define SPARK_WEIGHTD_MESH_LAYOUT_TWO_PORTS 1u
#define SPARK_WEIGHTD_MESH_LAYOUT_ONE_PORT 2u
#define SPARK_WEIGHTD_MESH_LAYOUT_DEGRADED 3u
#define SPARK_WEIGHTD_MESH_DORMANT_AFTER_NS 20000000ULL
#define SPARK_WEIGHTD_MESH_DORMANT_POLL_NS INT64_C(200000)
#define SPARK_WEIGHTD_MESH_FULL_SCAN_NS 1000000u
#define SPARK_WEIGHTD_MESH_ACTIVE_FULL_SCAN_NS 25000000ULL
#define SPARK_WEIGHTD_MESH_STUCK_LIVE_SWEEPS 100000u
#define SPARK_WEIGHTD_MESH_STUCK_LOG_NS 1000000000u
#define SPARK_WEIGHTD_MESH_REPAIR_INTERVAL_NS 10000000ULL
#define SPARK_WEIGHTD_MESH_STATS_NS 10000000000ULL
#define SPARK_WEIGHTD_MESH_TIMING_PEER_TEXT 80u
#define SPARK_WEIGHTD_MESH_DEFAULT_DIR "/tmp/weightd-mesh"
#define SPARK_WEIGHTD_MESH_ADDRESS_POLL_NS INT64_C(250000000)
#define SPARK_WEIGHTD_MESH_SQ_WAIT_POLLS 64u
#define SPARK_WEIGHTD_MESH_HYBRID_REVOKE_NS 50000000ULL
#define SPARK_WEIGHTD_MESH_HYBRID_ALLOC_MAX 128u
#define SPARK_WEIGHTD_MESH_TRANSFER_ID (1ULL << 63u)
#define SPARK_WEIGHTD_MESH_RPC_CHAINED (1ULL << 62u)
#define SPARK_WEIGHTD_MESH_INLINE_BYTES 28u
#define SPARK_WEIGHTD_MESH_INLINE_MAX_BYTES 912u
#define SPARK_WEIGHTD_MESH_QPN_MAP_BITS 6u
#define SPARK_WEIGHTD_MESH_QPN_MAP_SIZE (1u << SPARK_WEIGHTD_MESH_QPN_MAP_BITS)
#define SPARK_WEIGHTD_MESH_QPN_MAP_EMPTY 0xffu
#define SPARK_WEIGHTD_MESH_QPN_MAP_COLLISION 0xfeu
#define SPARK_WEIGHTD_MESH_TRANSFER_FAILED 1u
#define SPARK_WEIGHTD_MESH_TRANSFER_PEER_RESET 2u
#define SPARK_WEIGHTD_MESH_RPC_EPOCH_SHIFT 8u
#define SPARK_WEIGHTD_MESH_CELLS (SPARK_WEIGHTD_MESH_BANDS * SPARK_WEIGHTD_MESH_RANKS_PER_BAND)
#define SPARK_WEIGHTD_MESH_RECORDS (2u * SPARK_WEIGHTD_MESH_CELLS)
#define SPARK_WEIGHTD_MESH_RECORD_OF(index, seq) (2u * (index) + (uint32_t)((seq) & 1u))

_Static_assert(SPARK_WEIGHTD_MESH_PEERS * 4u <= 64u, "mesh completion bitmap capacity");
_Static_assert(SPARK_WEIGHTD_MESH_PEERS * SPARK_WEIGHTD_MESH_SEND_CAPACITY < SPARK_WEIGHTD_MESH_CQ_ENTRIES,
    "mesh send completions fit CQ");
_Static_assert(2u * SPARK_WEIGHTD_MESH_BANDS * SPARK_WEIGHTD_MESH_RANKS_PER_BAND <= 1024u,
    "mesh completion identity capacity");

typedef struct SparkWeightdMeshQpInfo {
    uint32_t qp_number, remote_qpn;
    uint16_t lid;
    uint8_t gid[16];
    uint32_t rkey;
    uint64_t remote_addr;
} SparkWeightdMeshQpInfo;

typedef struct SparkWeightdMeshRecord {
    uint64_t magic;
    uint32_t rank, send_qpn[SPARK_WEIGHTD_MESH_PEERS], recv_qpn[SPARK_WEIGHTD_MESH_PEERS], rkey;
    uint64_t recv_addr;
    uint16_t lid;
    uint8_t gid[16];
    uint32_t rank_mask;
    uint64_t boot_ns;
    uint32_t pair_rkey;
    uint16_t pair_lid;
    uint8_t pair_gid[16];
    uint64_t wire_generation, seen_generation[SPARK_WEIGHTD_MESH_PEERS];
    uint32_t pair_send_qpn[SPARK_WEIGHTD_MESH_PEERS], pair_recv_qpn[SPARK_WEIGHTD_MESH_PEERS], ports, switched_pair;
    uint8_t hmac[SPARK_SHA256_DIGEST_BYTES];
} SparkWeightdMeshRecord;

typedef struct SparkWeightdMeshPort {
    const char *name, *logged;
    struct ibv_context *context;
    uint32_t sgid_index, state;
    uint16_t lid;
    uint8_t gid[16];
} SparkWeightdMeshPort;

typedef struct SparkWeightdMeshTransfer {
    uint64_t seq, generation, pending;
    uint32_t failed, reset_peer, chained;
    uint8_t chained_writes[SPARK_WEIGHTD_MESH_PEERS];
} SparkWeightdMeshTransfer;

typedef struct SparkWeightdMeshTiming {
    SparkLatencyHistogram post, ship, credit, gate, start, lag[SPARK_WEIGHTD_MESH_RANKS];
    uint64_t last[SPARK_WEIGHTD_MESH_RANKS], start_last[SPARK_WEIGHTD_MESH_RANKS],
        excess_ns[SPARK_WEIGHTD_MESH_RANKS], self, start_self, worst_ns, worst_tag;
    uint32_t worst_closer;
    uint64_t route_count, route_ns, route_max_ns, ring_barriers;
} SparkWeightdMeshTiming;

typedef struct SparkWeightdMeshSendQueue {
    uint8_t *buffer;
    volatile uint32_t *record;
    volatile uint64_t *doorbell;
    uint64_t ring_word;
    uint32_t depth, mask, qpn, produced, retired, completed, completion_queue, combining_bytes, bf_offset,
        max_inline, wr_issued, wr_retired, sq_shm_off, dbrec_shm_off;
    uint64_t wr_id[SPARK_WEIGHTD_MESH_SQ_SLOTS];
    uint8_t wqe_bbs[SPARK_WEIGHTD_MESH_SQ_SLOTS];
} SparkWeightdMeshSendQueue;

typedef struct SparkWeightdMeshCompletionQueue {
    uint8_t *buffer;
    volatile uint32_t *record;
    uint32_t count, size, consumed;
} SparkWeightdMeshCompletionQueue;

typedef struct SparkWeightdMeshPlanPeer {
    uint8_t peer, target;
    uint16_t pad;
    uint32_t rkey_be, recv_lkey_be, staging_lkey_be, qpn_shifted;
    uint64_t remote_base, staging_peer_off;
} SparkWeightdMeshPlanPeer;

typedef struct SparkWeightdMeshLanePlan {
    uint32_t valid, degree, local_rank, all_peers_mask, peer_count, min_max_inline;
    SparkWeightdMeshPlanPeer peers[SPARK_WEIGHTD_MESH_PEERS];
} SparkWeightdMeshLanePlan;

typedef struct SparkWeightdMeshShmAllocEntry {
    uint32_t offset, bytes;
    uint8_t in_use, is_dbr;
    uint16_t pad;
} SparkWeightdMeshShmAllocEntry;

typedef struct SparkWeightdMeshShmSlab {
    uint8_t *base;
    uint64_t bytes;
    uint32_t page_size, dbr_cursor, sq_cursor, entry_count;
    int32_t fd;
    char path[SPARK_WEIGHTD_MESH_HYBRID_SHM_PATH_BYTES];
    SparkWeightdMeshShmAllocEntry entries[SPARK_WEIGHTD_MESH_HYBRID_ALLOC_MAX];
} SparkWeightdMeshShmSlab;

typedef struct SparkWeightdMeshHybridDeferred {
    uint64_t seq, slot, bytes;
    uint32_t lane, band, rank, peer_mask, is_peer, is_inline;
    uint8_t inline_data[SPARK_WEIGHTD_MESH_PEERS][SPARK_WEIGHTD_MESH_INLINE_MAX_BYTES + 8u];
} SparkWeightdMeshHybridDeferred;

typedef struct SparkWeightdMesh {
    struct ibv_context *context;
    struct ibv_pd *protection_domain;
    struct ibv_mr *recv_mr, *staging_mr;
    struct ibv_cq *cq;
    struct ibv_qp *send_qps[SPARK_WEIGHTD_MESH_PEERS], *recv_qps[SPARK_WEIGHTD_MESH_PEERS];
    SparkWeightdMeshSendQueue send_queues[SPARK_WEIGHTD_MESH_PEERS];
    SparkWeightdMeshCompletionQueue completion_queues[2];
    SparkWeightdMeshQpInfo qp_info[SPARK_WEIGHTD_MESH_PEERS];
    void *recv_buffer, *staging_buffer;
    int32_t memfd, staging_memfd;
    uint64_t boot_ns, record_check_ns, artifact_check_ns;
    uint16_t lid;
    uint8_t gid[16];
    uint64_t wired_boot_ns[SPARK_WEIGHTD_MESH_PEERS], wire_generation,
        peer_generation_seen[SPARK_WEIGHTD_MESH_PEERS], resync_generation[SPARK_WEIGHTD_MESH_PEERS], stat_resyncs,
        invalid_boot_ns[SPARK_WEIGHTD_MESH_PEERS], failed_boot_ns[SPARK_WEIGHTD_MESH_PEERS];
    uint32_t send_pending[SPARK_WEIGHTD_MESH_PEERS], send_pending_total, rpc_pending[SPARK_WEIGHTD_MESH_PEERS],
        wire_epoch[SPARK_WEIGHTD_MESH_PEERS];
    uint64_t peer_resets[SPARK_WEIGHTD_MESH_PEERS], send_ok, send_err, send_err_window, quiesce_until_ns;
    uint32_t degraded_logged;
    uint64_t send_logged, seq_storage;
    struct ibv_mr *seq_mr, *burn_mrs[8];
    uint64_t doorbell_posted[SPARK_WEIGHTD_MESH_BANDS * SPARK_WEIGHTD_MESH_RANKS_PER_BAND];
    uint32_t doorbell_stuck[SPARK_WEIGHTD_MESH_BANDS * SPARK_WEIGHTD_MESH_RANKS_PER_BAND];
    uint64_t doorbell_seen_seq[SPARK_WEIGHTD_MESH_BANDS * SPARK_WEIGHTD_MESH_RANKS_PER_BAND],
        doorbell_seen_ns[SPARK_WEIGHTD_MESH_BANDS * SPARK_WEIGHTD_MESH_RANKS_PER_BAND],
        doorbell_logged_ns[SPARK_WEIGHTD_MESH_BANDS * SPARK_WEIGHTD_MESH_RANKS_PER_BAND], ship_log_count, ship_log_key;
    uint32_t ship_log_key_budget;
    SparkWeightdMeshTransfer transfers[SPARK_WEIGHTD_MESH_RECORDS];
    uint64_t issued[SPARK_WEIGHTD_MESH_CELLS], wait_seen[SPARK_WEIGHTD_MESH_DOORBELL_RANK_CELLS],
        wait_terminal[SPARK_WEIGHTD_MESH_DOORBELL_RANK_CELLS], wait_started[SPARK_WEIGHTD_MESH_DOORBELL_RANK_CELLS],
        publish_seq[SPARK_WEIGHTD_MESH_RECORDS], publish_ns[SPARK_WEIGHTD_MESH_RECORDS],
        post_ns[SPARK_WEIGHTD_MESH_RECORDS], arrived[SPARK_WEIGHTD_MESH_DOORBELL_RANK_CELLS],
        arrival_ns[SPARK_WEIGHTD_MESH_DOORBELL_RANK_CELLS], previous_arrival_ns[SPARK_WEIGHTD_MESH_DOORBELL_RANK_CELLS];
    uint32_t last_peer[SPARK_WEIGHTD_MESH_DOORBELL_RANK_CELLS];
    SparkWeightdMeshTiming timing;
    uint32_t activity_owners, repair_pending;
    uint64_t repair_ns, stat_trywire, stat_record_failures, stat_record_invalid, stat_wire_failures, stat_rewires,
        stat_unready, stat_repairs, stat_peer_resets, stat_peer_reset_bits, stat_lane_resets, stat_sq_full_waits;
    uint32_t lane_busy_logged[SPARK_WEIGHTD_MESH_MAX_LANES];
    uint64_t stat_logged_ns, work_ns, full_scan_ns;
    uint32_t lane_activity[SPARK_WEIGHTD_MESH_MAX_LANES], configured_lane_mask;
    SparkWeightdMeshTopology lane_topology[SPARK_WEIGHTD_MESH_MAX_LANES];
    uint32_t mesh_active, mesh_ready, local_rank, rank_mask, sgid_index, traffic_class;
    struct ibv_context *pair_context;
    struct ibv_pd *pair_protection_domain;
    struct ibv_mr *pair_recv_mr, *pair_staging_mr, *pair_seq_mr;
    struct ibv_cq *pair_cq;
    uint32_t second_rail, switched_pair, pair_slot_peers, pair_sgid_index;
    uint16_t pair_lid;
    uint8_t pair_gid[16];
    uint32_t ports, home_port;
    const char *port_name[SPARK_WEIGHTD_MESH_PORTS];
    struct ibv_qp *slot_send_qps[2][SPARK_WEIGHTD_MESH_PEERS];
    struct ibv_qp *slot_recv_qps[2][SPARK_WEIGHTD_MESH_PEERS];
    struct ibv_td *slot_send_tds[2][SPARK_WEIGHTD_MESH_PEERS];
    struct ibv_pd *slot_send_pds[2][SPARK_WEIGHTD_MESH_PEERS];
    uint32_t slot_send_inline[2][SPARK_WEIGHTD_MESH_PEERS], peer_link_flags[SPARK_WEIGHTD_MESH_PEERS],
        peer_layout[SPARK_WEIGHTD_MESH_PEERS], peer_state[SPARK_WEIGHTD_MESH_PEERS],
        peer_record_status[SPARK_WEIGHTD_MESH_PEERS], peer_qp_flags[SPARK_WEIGHTD_MESH_PEERS],
        peer_cq_err_since_ok[SPARK_WEIGHTD_MESH_PEERS];
    uint64_t peer_record_boot_ns[SPARK_WEIGHTD_MESH_PEERS], peer_since_ns[SPARK_WEIGHTD_MESH_PEERS],
        peer_last_ok_ns[SPARK_WEIGHTD_MESH_PEERS], peer_last_err_ns[SPARK_WEIGHTD_MESH_PEERS], mesh_generation,
        ready_since_ns;
    uint32_t ready_write_logged;
    uint8_t ring_order[SPARK_WEIGHTD_MESH_PEERS];
    uint32_t ring_count, bf_all_unique;
    uint8_t qpn_map[2][SPARK_WEIGHTD_MESH_QPN_MAP_SIZE];
    SparkWeightdMeshLanePlan lane_plan[SPARK_WEIGHTD_MESH_MAX_LANES];
    SparkWeightdMeshShmSlab hybrid_shm;
    uint32_t hybrid_active, hybrid_verify, hybrid_owner_lane, hybrid_owner_band, hybrid_grant_gen;
    uint64_t hybrid_shm_gen;
    uint8_t hybrid_lane_capable[SPARK_WEIGHTD_MESH_MAX_LANES];
    uint64_t stat_hybrid_rings, stat_hybrid_revokes;
#define SPARK_WEIGHTD_MESH_HYBRID_DEFERRED_CAP (2u * SPARK_WEIGHTD_MESH_MAX_LANES)
    SparkWeightdMeshHybridDeferred hybrid_deferred[SPARK_WEIGHTD_MESH_HYBRID_DEFERRED_CAP];
    uint32_t hybrid_deferred_count, hybrid_quarantined;
    uint8_t hybrid_wqe_stage[SPARK_WEIGHTD_MESH_PEERS][15u * 64u];
} SparkWeightdMesh;

typedef struct {
    SparkWeightdMeshRecord records[SPARK_WEIGHTD_MESH_PEERS];
    uint32_t force_wire[SPARK_WEIGHTD_MESH_PEERS], repair[SPARK_WEIGHTD_MESH_PEERS], port[SPARK_WEIGHTD_MESH_PEERS],
        changed, wired;
} SparkWeightdMeshWirePlan;

typedef struct {
    uint64_t slot_base, offset, length;
    uint32_t record, band, peer, target;
} WmPeerSpan;

typedef struct {
    uint64_t wr_id, local_addr, remote_offset;
    uint32_t peer, signaled, lkey, length;
} WmSqOp;

typedef struct {
    const char *ifn, *mdir, *pifn;
    uint32_t rank, sgid, rmask, psgid, tc;
} WmInitSpec;

typedef struct {
    uint64_t seq, slot, bytes, now_ns;
    uint32_t band, rank;
} WmSlotReq;

typedef struct {
    uint64_t source_offset, remote_offset, seq_value, seq_remote_offset;
    uint32_t peer_rank_mask, length;
} WmBcastSpec;

#ifdef SPARK_WEIGHTD_MESH_DIR
static const char *weightd_mesh_dir = SPARK_WEIGHTD_MESH_DIR;
#else
static const char *weightd_mesh_dir = SPARK_WEIGHTD_MESH_DEFAULT_DIR;
#endif
static uint64_t weightd_mesh_address_wait_ns = 120000000000ULL;
static uint64_t weightd_mesh_port_grace_ns = 10000000000ULL;
static uint64_t weightd_mesh_sq_wait_ns = 2000000ULL;
static uint64_t weightd_mesh_hybrid_revoke_ns = SPARK_WEIGHTD_MESH_HYBRID_REVOKE_NS;
static uint64_t weightd_mesh_boot_phase_ns;
static uint32_t weightd_mesh_second_rail = 0u;
static uint64_t SparkWeightdMeshNextTransferGeneration;
static SparkWeightdMesh weightd_mesh = {
    .memfd = -1,
    .staging_memfd = -1,
    .hybrid_shm = {.fd = -1},
};

static pthread_mutex_t SparkWeightdMeshWireLock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t SparkWeightdMeshActivityCondition = PTHREAD_COND_INITIALIZER;
static pthread_once_t wm_cond_once = PTHREAD_ONCE_INIT;
static void wm_cond_init_once(void)
{
    pthread_condattr_t a;
    if (!pthread_condattr_init(&a)) {
        pthread_condattr_setclock(&a, CLOCK_MONOTONIC);
        pthread_cond_init(&SparkWeightdMeshActivityCondition, &a);
        pthread_condattr_destroy(&a);
    }
}
static void wm_cond_ready(void)
{
    pthread_once(&wm_cond_once, wm_cond_init_once);
}
static uint32_t SparkWeightdMeshWireWaiters;
static uint32_t SparkWeightdMeshDoorbellRunning;
static uint32_t SparkWeightdMeshDoorbellStop;
static __thread uint32_t SparkWeightdMeshPollingThread;

#if defined(__aarch64__)
static inline void wm_dma_store_barrier(void) { __asm__ volatile("dmb oshst" ::: "memory"); }
static inline void wm_store_barrier(void) { __asm__ volatile("dsb st" ::: "memory"); }
static inline void wm_full_barrier(void) { __asm__ volatile("dsb sy" ::: "memory"); }
static inline void wm_load_barrier(void) { __asm__ volatile("dmb oshld" ::: "memory"); }
static inline void wm_cpu_relax(void) { __asm__ volatile("yield"); }
#elif defined(__x86_64__)
static inline void wm_dma_store_barrier(void) { __asm__ volatile("sfence" ::: "memory"); }
static inline void wm_store_barrier(void) { __asm__ volatile("sfence" ::: "memory"); }
static inline void wm_full_barrier(void) { __asm__ volatile("mfence" ::: "memory"); }
static inline void wm_load_barrier(void) { __asm__ volatile("lfence" ::: "memory"); }
static inline void wm_cpu_relax(void) { __builtin_ia32_pause(); }
#else
#error "weightd_mesh requires aarch64 or x86_64"
#endif

static inline void wm_ring_write(uint8_t *ring, size_t rbytes, size_t off, const void *src, size_t len)
{
    size_t first = off + len <= rbytes ? len : rbytes - off;
    memcpy(ring + off, src, first);
    if (len > first)
        memcpy(ring, (const uint8_t *)src + first, len - first);
}

static inline void wm_ring_read(const uint8_t *ring, size_t rbytes, size_t off, void *dst, size_t len)
{
    size_t first = off + len <= rbytes ? len : rbytes - off;
    memcpy(dst, ring + off, first);
    if (len > first)
        memcpy((uint8_t *)dst + first, ring, len - first);
}

#define WM_ZA(a) memset((a), 0, sizeof(a))
#define WM_SQ(p) (&weightd_mesh.send_queues[(p)])
#define WM_TR(p) (&weightd_mesh.transfers[(p)])
#define WM_LP(p) (&weightd_mesh.lane_plan[(p)])
#define wm_wire_rel() ((void)pthread_mutex_unlock(&SparkWeightdMeshWireLock))
#define WM_PE(p) for ((p) = 0u; (p) < SPARK_WEIGHTD_MESH_PEERS; (p)++)
#define WM_NOW SparkMonotonicNs()
#define WM_WUL wm_wire_rel()
#define WM_WLK wm_wire_acquire()
#define WM_CHG wm_changed()

#define wm_use_second_rail() ((void)(weightd_mesh_second_rail = 1u))
#define wm_ready_path(p, b) ((void)snprintf((p), (size_t)(b), "%s/.ready", weightd_mesh_dir))

static volatile uint64_t *wm_doorbell_at(uint32_t index, uint32_t alternate)
{
    uint64_t base = alternate
        ? SPARK_WEIGHTD_MESH_DOORBELL_ALT_OFFSET
        : SPARK_WEIGHTD_MESH_DOORBELL_OFFSET;
    return (volatile uint64_t *)((uint8_t *)weightd_mesh.recv_buffer + base +
        (uint64_t)index * SPARK_WEIGHTD_MESH_DOORBELL_ENTRY_BYTES);
}

static inline uint32_t wm_peer_rank(uint32_t peer)
{
    return peer < weightd_mesh.local_rank ? peer : peer + 1u;
}

static uint32_t wm_cell_failed(uint32_t idx)
{
    return WM_TR(2u * idx)->failed || WM_TR(2u * idx + 1u)->failed;
}

static uint32_t wm_cell_pending(uint32_t idx)
{
    return WM_TR(2u * idx)->pending || WM_TR(2u * idx + 1u)->pending;
}

static const SparkWeightdMeshTransfer *wm_cell_failure(uint32_t idx)
{
    const SparkWeightdMeshTransfer *a = WM_TR(2u * idx), *b = a + 1u;
    return (a->failed && (!b->failed || a->seq <= b->seq)) ? a : (b->failed ? b : 0);
}

static uint32_t wm_is_pair_peer(uint32_t peer)
{
    return weightd_mesh.pair_protection_domain && peer < SPARK_WEIGHTD_MESH_PEERS &&
        ((weightd_mesh.pair_slot_peers >> peer) & 1u);
}

#define wm_peer_mr(p, sw, pr) (wm_is_pair_peer(p) ? (pr) : (sw))

static const char *wm_port_name(uint32_t port)
{
    return (port < SPARK_WEIGHTD_MESH_PORTS && weightd_mesh.port_name[port])
        ? weightd_mesh.port_name[port] : (port ? "port1" : "port0");
}

static void wm_ports_text(uint32_t ports, char *text, size_t bytes)
{
    if (!(ports & 3u))
        snprintf(text, bytes, "none");
    else
        snprintf(text, bytes, "%s%s%s", (ports & 1u) ? wm_port_name(0u) : "",
            (ports & 3u) == 3u ? "+" : "", (ports & 2u) ? wm_port_name(1u) : "");
}

static uint32_t wm_link_ports(uint32_t peer_rank, uint32_t rem_sw)
{
    return (weightd_mesh.switched_pair && rem_sw) || peer_rank == (weightd_mesh.local_rank ^ 1u) ? 3u : 1u;
}

static uint32_t wm_peer_port(uint32_t peer, uint32_t common)
{
    return common == 3u
        ? ((SparkWeightdMeshSecondRailPeers(weightd_mesh.local_rank, weightd_mesh.rank_mask) >> peer) & 1u)
        : (common == 2u);
}

static uint32_t wm_degraded_mask(void)
{
    uint32_t mask = 0u;
    SP_FOR(peer, SPARK_WEIGHTD_MESH_PEERS) {
        if (SP_AL(&weightd_mesh.peer_state[peer]) == SPARK_WEIGHTD_MESH_PEER_WIRED &&
            (SP_AL(&weightd_mesh.peer_link_flags[peer]) & SPARK_WEIGHTD_MESH_PEER_QP_DEGRADED))
            mask |= 1u << wm_peer_rank(peer);
    }
    return mask;
}

static void wm_fill_record(SparkWeightdMeshRecord *r)
{
    *r = (SparkWeightdMeshRecord){
        .magic = SPARK_WEIGHTD_MESH_MAGIC, .rank = weightd_mesh.local_rank,
        .rank_mask = weightd_mesh.rank_mask, .boot_ns = weightd_mesh.boot_ns,
        .rkey = weightd_mesh.recv_mr ? weightd_mesh.recv_mr->rkey : 0u,
        .recv_addr = (uint64_t)(uintptr_t)weightd_mesh.recv_buffer, .lid = weightd_mesh.lid,
        .pair_rkey = weightd_mesh.pair_recv_mr ? weightd_mesh.pair_recv_mr->rkey : 0u,
        .pair_lid = weightd_mesh.pair_lid, .wire_generation = weightd_mesh.wire_generation,
        .ports = weightd_mesh.ports, .switched_pair = weightd_mesh.switched_pair};
    memcpy(r->gid, weightd_mesh.gid, sizeof r->gid);
    memcpy(r->pair_gid, weightd_mesh.pair_gid, sizeof r->pair_gid);
    SP_FOR(p, SPARK_WEIGHTD_MESH_PEERS) {
        r->send_qpn[p] = weightd_mesh.slot_send_qps[0][p] ? weightd_mesh.slot_send_qps[0][p]->qp_num : 0u;
        r->recv_qpn[p] = weightd_mesh.slot_recv_qps[0][p] ? weightd_mesh.slot_recv_qps[0][p]->qp_num : 0u;
        r->pair_send_qpn[p] = weightd_mesh.slot_send_qps[1][p] ? weightd_mesh.slot_send_qps[1][p]->qp_num : 0u;
        r->pair_recv_qpn[p] = weightd_mesh.slot_recv_qps[1][p] ? weightd_mesh.slot_recv_qps[1][p]->qp_num : 0u;
        r->seen_generation[p] = weightd_mesh.peer_generation_seen[p];
    }
}

static uint64_t wm_realtime_ns(void)
{
    struct timespec now;
    return clock_gettime(CLOCK_REALTIME, &now) ? 0u : (uint64_t)now.tv_sec * 1000000000ULL + (uint64_t)now.tv_nsec;
}

#define wm_changed() ((void)__atomic_add_fetch(&weightd_mesh.mesh_generation, 1u, __ATOMIC_RELAXED))

static void wm_peer_set(uint32_t peer, uint32_t state, uint32_t rec_st)
{
    SP_AS(&weightd_mesh.peer_record_status[peer], rec_st);
    if (SP_AL(&weightd_mesh.peer_state[peer]) != state) {
        SP_AS(&weightd_mesh.peer_since_ns[peer], SparkMonotonicNs());
        SP_AS(&weightd_mesh.peer_state[peer], state);
        wm_changed();
    }
}

#endif
