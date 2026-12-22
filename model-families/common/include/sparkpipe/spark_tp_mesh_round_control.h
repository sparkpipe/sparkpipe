#pragma once
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define SPARK_TP_MESH_ROUND_CONTROL_WORDS 46u
#define SPARK_TP_MESH_ROUND_CONTROL_BYTES (SPARK_TP_MESH_ROUND_CONTROL_WORDS * sizeof(uint64_t))
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_SLOT_CURSOR 0u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_ROUNDS_TOTAL 1u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_ROUNDS_DONE 2u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_ROUND_SEQ 3u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_CANCEL_EXPECTED 4u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_DEADLINE_NS 5u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_SEQ 6u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_EPOCH 7u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_ERROR 8u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_DIAG 9u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_SOURCE_WAIT_NS 10u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_PEER_WAIT_NS 11u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_COPY_NS 12u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_COMBINE_NS 13u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_WAIT_STARTED_NS 14u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_MATH_STARTED_NS 15u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_MATH_FINISHED_NS 16u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_MATH_BLOCKS_DONE 17u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_PUBLISH_BLOCKS_DONE 18u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_PUBLISH_STARTED_NS 19u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_SHIPPED_CELL 20u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_CANCEL_CELL 21u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_FIRST_ARRIVAL_NS 22u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_PEER_ARRIVAL_NS 23u
#define SPARK_TP_MESH_ROUND_CONTROL_PEERS 16u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_ROUND_SEQ_PRIOR (SPARK_TP_MESH_ROUND_CONTROL_WORD_PEER_ARRIVAL_NS + \
    SPARK_TP_MESH_ROUND_CONTROL_PEERS)
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_FAULT_PHASE 40u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_FAULT_PEER 41u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_FAULT_WANT 42u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_FAULT_SEEN 43u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_FAULT_HITS 44u
#define SPARK_TP_MESH_ROUND_CONTROL_WORD_GUARD_POISONS 45u
#define SPARK_TP_MESH_ROUND_CONTROL_RECORD_WORDS 6u
#define SPARK_TP_MESH_FAULT_NONE 0u
#define SPARK_TP_MESH_FAULT_SHIP_ACK 1u
#define SPARK_TP_MESH_FAULT_PEER_WAIT 2u
#define SPARK_TP_MESH_ROUND_LOOP_DECISION_GO 0u
#define SPARK_TP_MESH_ROUND_LOOP_DECISION_CANCEL 1u
#define SPARK_TP_MESH_ROUND_LOOP_DECISION_TIMEOUT 2u
#define SPARK_TP_MESH_PIPELINE_LEAD 1u
#define SPARK_TP_MESH_PIPELINE_NONE UINT64_MAX
#define SPARK_TP_MESH_PIPELINE_MARKER_BYTES 8u
#define SPARK_TP_MESH_RSAG_MIN_ELEMENTS 49152u
#define SPARK_TP_MESH_RSAG_MIN_ELEMENTS_WIDE 10240u
#define SPARK_TP_MESH_RSAG_WIDE_DEGREE 16u
#define SPARK_TP_MESH_OPERATION_ALL_GATHER 0u
#define SPARK_TP_MESH_OPERATION_SLICE_GATHER 7u
#define SPARK_TP_MESH_OPERATION_ALL_TO_ALL 3u
#define SPARK_TP_MESH_OPERATION_REDUCE_SCATTER 4u
#define SPARK_TP_MESH_OPERATION_PAIR_GATHER 8u
#define SPARK_TP_MESH_RSAG_MIN_DEGREE 4u
#define SPARK_TP_MESH_ROUTES_SLICE 1u
#define SPARK_TP_MESH_ROUTES_PEER 2u
#define SPARK_TP_MESH_ROUTES_PAIR 4u
#define SPARK_TP_MESH_ROUTES_PAIR_FIRST 8u
#define SPARK_TP_MESH_PAIR_FIRST_GATHER_EXTRA_ROUNDS 4u

typedef struct SparkTpMeshRoundControl
{
    uint64_t slot_cursor, rounds_total, rounds_done, round_seq, cancel_expected, deadline_ns, seq, epoch, error_word,
        diag_word;
    uint64_t source_wait_ns, peer_wait_ns, copy_ns, combine_ns, wait_started_ns, math_started_ns, math_finished_ns;
    uint64_t math_blocks_done, publish_blocks_done, publish_started_ns, shipped_cell, cancel_cell, first_arrival_ns;
    uint64_t peer_arrival_ns[SPARK_TP_MESH_ROUND_CONTROL_PEERS];
    uint64_t round_seq_prior, fault_phase, fault_peer, fault_want, fault_seen, fault_hits, guard_poisons;
} SparkTpMeshRoundControl;

static inline uint32_t SparkTpMeshRecordPrint(FILE *out, uint32_t rank, const volatile uint64_t *w)
{
    const uint64_t phase = w[SPARK_TP_MESH_ROUND_CONTROL_WORD_FAULT_PHASE],
        hits = w[SPARK_TP_MESH_ROUND_CONTROL_WORD_FAULT_HITS],
        poisons = w[SPARK_TP_MESH_ROUND_CONTROL_WORD_GUARD_POISONS];
    if ( phase == SPARK_TP_MESH_FAULT_NONE && hits == 0u && poisons == 0u ) return 0u;
    if ( phase == SPARK_TP_MESH_FAULT_SHIP_ACK )
        fprintf(out, "MESH-ROUNDLOOP-TIMEOUT rank=%u phase=ship-ack want=%" PRIu64 " got=%" PRIu64 "\n",
            rank, (uint64_t)w[SPARK_TP_MESH_ROUND_CONTROL_WORD_FAULT_WANT],
            (uint64_t)w[SPARK_TP_MESH_ROUND_CONTROL_WORD_FAULT_SEEN]);
    else if ( phase == SPARK_TP_MESH_FAULT_PEER_WAIT )
        fprintf(out, "MESH-ROUNDLOOP-TIMEOUT rank=%u phase=peer-wait peer=%u want=%u got=%u\n",
            rank, (uint32_t)w[SPARK_TP_MESH_ROUND_CONTROL_WORD_FAULT_PEER],
            (uint32_t)w[SPARK_TP_MESH_ROUND_CONTROL_WORD_FAULT_WANT],
            (uint32_t)w[SPARK_TP_MESH_ROUND_CONTROL_WORD_FAULT_SEEN]);
    if ( hits > 1u )
        fprintf(out, "MESH-ROUNDLOOP-TIMEOUT rank=%u hits=%" PRIu64 "\n", rank, (uint64_t)hits);
    if ( poisons != 0u )
        fprintf(out, "MESH-GUARD-POISON rank=%u\n", rank);
    if ( poisons > 1u )
        fprintf(out, "MESH-GUARD-POISON rank=%u hits=%" PRIu64 "\n", rank, (uint64_t)poisons);
    return 1u;
}
static inline uint32_t SparkTpMeshTreeLevels(uint32_t d) {
    uint32_t l = 0u;
    while ( (1u << l) < d ) l++;
    return l;
}
static inline uint64_t SparkTpMeshDirectCapacity(uint64_t sb,
    uint32_t op) { return ((sb - 16u) / (op == 2u ? 8u : 2u)) & ~UINT64_C(3); }
static inline uint64_t SparkTpMeshDirectLocalElements(uint64_t n, uint32_t d,
    uint32_t op) { return op == 0u ? n / d : n; }
static inline uint64_t SparkTpMeshDirectChunks(uint64_t n, uint32_t d, uint32_t op,
    uint64_t sb) { return (SparkTpMeshDirectLocalElements(n,d,op) - 1u) / SparkTpMeshDirectCapacity(sb,op) + 1u; }
static inline uint32_t SparkTpMeshDirectPipelined(uint64_t n, uint32_t d, uint32_t op,
    uint64_t sb) { return op == 0u && d != 0u &&
    SparkTpMeshDirectLocalElements(n,d,op) > SparkTpMeshDirectCapacity(sb,op) ? 1u : 0u; }
static inline uint64_t SparkTpMeshPipelineChunks(uint64_t n, uint64_t hb) {
    const uint64_t c = hb / 2u;
    return c == 0u || n == 0u ? 0u : (n - 1u) / c + 1u;
}
static inline uint64_t SparkTpMeshPairFirstScatterWidth(uint64_t hb) { return hb / sizeof(float); }
static inline uint64_t SparkTpMeshPairFirstScatterChunks(uint64_t seg, uint64_t hb) {
    const uint64_t w = SparkTpMeshPairFirstScatterWidth(hb);
    return w == 0u || seg == 0u ? 0u : (seg - 1u) / w + 1u;
}
static inline uint64_t SparkTpMeshPipelineEarly(uint64_t r,
    uint64_t rs) { return r == 0u && rs > 1u ? 1u : SPARK_TP_MESH_PIPELINE_NONE; }
static inline uint64_t SparkTpMeshPipelineLate(uint64_t r,
    uint64_t rs) { return rs >= 3u && r + 2u <= rs - 2u ? r + 2u : r + 2u == rs ? rs - 1u :
    SPARK_TP_MESH_PIPELINE_NONE; }
static inline uint64_t SparkTpMeshPipelineTaken(uint64_t l,
    uint64_t d) { return l >= d ? l - d : SPARK_TP_MESH_PIPELINE_NONE; }
static inline uint32_t SparkTpMeshDirectPhasesPerChunk(uint64_t n, uint32_t d, uint32_t op,
    uint32_t sr) { return sr != 0u && op == 1u && d >= SPARK_TP_MESH_RSAG_MIN_DEGREE && n >= (d >=
    SPARK_TP_MESH_RSAG_WIDE_DEGREE ? SPARK_TP_MESH_RSAG_MIN_ELEMENTS_WIDE : SPARK_TP_MESH_RSAG_MIN_ELEMENTS) ? 2u :
    1u; }
static inline uint64_t SparkTpMeshAllToAllSliceElements(uint64_t sb,
    uint32_t d) { return d == 0u || sb <= 16u ? 0u : (((sb - 16u) / d) & ~UINT64_C(15)) / 2u; }
static inline uint64_t SparkTpMeshAllToAllChunks(uint64_t n, uint32_t d, uint64_t sb) {
    const uint64_t s = SparkTpMeshAllToAllSliceElements(sb,d);
    return s == 0u || n == 0u ? 0u : (n - 1u) / s + 1u;
}
static inline uint64_t SparkTpMeshAllToAllPeerChunks(uint64_t n, uint64_t ssb) {
    const uint64_t s = ssb / 2u;
    return s == 0u || n == 0u ? 0u : (n - 1u) / s + 1u;
}
static inline uint32_t SparkTpMeshAllToAllPipelined(uint64_t n,
    uint64_t hb) { return SparkTpMeshPipelineChunks(n,hb) >= 3u ? 1u : 0u; }
static inline uint64_t SparkTpMeshDirectPeerCapacity(uint32_t d,
    uint64_t ssb) { return (uint64_t)d * ((ssb / 2u) & ~UINT64_C(3)); }
static inline uint32_t SparkTpMeshDirectStaged(uint64_t sb, uint64_t ssb, uint32_t d, uint64_t n, uint32_t op,
    uint32_t rs, uint32_t lr, uint32_t sr)
{
    const uint32_t peer = SparkTpMeshDirectPhasesPerChunk(n,d,op,sr) == 2u && (sr & SPARK_TP_MESH_ROUTES_PEER) != 0u ?
        1u : 0u;
    const uint64_t cap = peer != 0u ? SparkTpMeshDirectPeerCapacity(d,ssb) : SparkTpMeshDirectCapacity(sb,op);
    return (op == SPARK_TP_MESH_OPERATION_ALL_GATHER || op == 1u) && rs == 1u && lr == 1u &&
        SparkTpMeshDirectLocalElements(n,d,op) <= cap ? 1u : 0u;
}
static inline uint64_t SparkTpMeshScatterCapacity(uint64_t ssb) { return (ssb / 2u) & ~UINT64_C(3); }
static inline uint64_t SparkTpMeshScatterChunks(uint64_t n, uint32_t d,
    uint64_t ssb) { return (n / d - 1u) / SparkTpMeshScatterCapacity(ssb) + 1u; }
static inline uint32_t SparkTpMeshScatterPipelined(uint64_t n, uint32_t d,
    uint64_t hb) { return d != 0u && SparkTpMeshPipelineChunks(n / d,hb) >= 3u ? 1u : 0u; }
static inline uint32_t SparkTpMeshScatterPairFirst(uint64_t n, uint32_t d,
    uint64_t hb) { return d >= 4u && (d & 1u) == 0u && SparkTpMeshScatterPipelined(n,d,hb) != 0u ? 1u : 0u; }
static inline uint32_t SparkTpMeshGatherPairFirst(uint64_t n, uint32_t d, uint64_t sb,
    uint64_t hb) { return d >= 4u && (d & 1u) == 0u && n % d == 0u && (n / d) % 4u == 0u &&
    SparkTpMeshDirectPipelined(n,d,SPARK_TP_MESH_OPERATION_ALL_GATHER,sb) != 0u && SparkTpMeshPipelineChunks(n / d,
        hb) >=
    3u ? 1u : 0u; }
static inline uint32_t SparkTpMeshAllReducePairFirst(uint64_t n, uint32_t d, uint64_t sb,
    uint64_t hb) { return d != 0u && n % (4u * (uint64_t)d) == 0u && SparkTpMeshScatterPairFirst(n,d,hb) != 0u &&
    SparkTpMeshGatherPairFirst(n,d,sb,hb) != 0u ? 1u : 0u; }
static inline uint64_t SparkTpMeshRsagSlice(uint64_t n, uint32_t d) { return ((n + d - 1u) / d + 3u) & ~UINT64_C(3); }
static inline uint32_t SparkTpMeshTreeRoute(uint32_t rank, uint32_t d, uint32_t phase)
{
    const uint32_t levels = SparkTpMeshTreeLevels(d), red = phase < levels,
        step = 1u << (red != 0u ? phase : 2u * levels - phase - 1u), res = rank % (2u * step);
    const uint32_t peer = res == 0u && rank + step < d ? rank + step : res == step ? rank - step : UINT32_MAX;
    return peer == UINT32_MAX ? 0u : (res == step) == (red != 0u) ? (peer + 1u) << 16u : peer + 1u;
}
