#pragma once

#include <stdint.h>

#include "sparkpipe/spark_status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_SPECULATION_LOOKUP_UNKNOWN_TOKEN UINT32_MAX
#define SPARK_SPECULATION_LOOKUP_NO_POSITION UINT32_MAX

typedef struct {
	uint32_t lane_count;
	uint32_t lane_capacity;
	uint32_t min_match;
	uint32_t max_match;
	uint32_t *tokens;
	uint32_t *lengths;
	uint64_t *sequence_ids;
} SparkSpeculationLookupDraft;

typedef struct {
	uint32_t match_length;
	uint32_t source_end;
} SparkSpeculationLookupMatch;

typedef struct {
	uint32_t gram;
	uint32_t bucket_mask;
	uint32_t capacity;
	uint32_t length;
	uint32_t *heads;
	uint32_t *chain;
} SparkSpeculationLookupIndex;

typedef struct {
	uint64_t sequence_id;
	uint64_t position;
	const uint32_t *token_ids;
	uint32_t token_count;
} SparkSpeculationLookupSpan;

typedef struct {
	uint32_t *heads;
	uint32_t bucket_count;
	uint32_t *chain;
	uint32_t capacity;
	uint32_t gram;
} SparkSpeculationLookupBindSpec;

typedef struct {
	const uint32_t *history;
	const uint32_t *tail;
	uint32_t tail_length;
	uint32_t max_match;
	uint32_t candidate_limit;
} SparkSpeculationLookupTailSpec;

typedef struct {
	const uint32_t *history;
	uint32_t max_match;
	uint32_t candidate_limit;
	SparkSpeculationLookupMatch *matches_out;
	uint32_t match_capacity;
} SparkSpeculationLookupRankSpec;

SparkStatus SparkSpeculationLookupDraftInitialize(
    SparkSpeculationLookupDraft *draft, uint32_t lane_count, uint32_t lane_capacity,
    uint32_t min_match, uint32_t max_match);
void SparkSpeculationLookupDraftDestroy(SparkSpeculationLookupDraft *draft);
SparkStatus SparkSpeculationLookupObserve(
    SparkSpeculationLookupDraft *draft, uint32_t lane, const SparkSpeculationLookupSpan *span);
#define SparkSpeculationLookupDraftObserve(draft, lane, seq_id, pos, toks, cnt) \
    SparkSpeculationLookupObserve((draft), (lane), &(const SparkSpeculationLookupSpan){ \
        (seq_id), (pos), (toks), (cnt) })
SparkStatus SparkSpeculationLookupDraftFind(
    const SparkSpeculationLookupDraft *draft, uint32_t lane, uint64_t anchor_position,
    SparkSpeculationLookupMatch *match_out);
SparkStatus SparkSpeculationBindIndex(
    SparkSpeculationLookupIndex *index, const SparkSpeculationLookupBindSpec *spec);
#define SparkSpeculationLookupIndexBind(idx, hds, bcnt, chn, cap, grm) \
    SparkSpeculationBindIndex((idx), &(const SparkSpeculationLookupBindSpec){ \
        (hds), (bcnt), (chn), (cap), (grm) })
void SparkSpeculationLookupIndexReset(SparkSpeculationLookupIndex *index);
SparkStatus SparkSpeculationLookupIndexAppend(
    SparkSpeculationLookupIndex *index, const uint32_t *history, uint32_t length);
SparkStatus SparkSpeculationLookupIndexFind(
    const SparkSpeculationLookupIndex *index, const uint32_t *history, uint32_t max_match,
    uint32_t candidate_limit, SparkSpeculationLookupMatch *match_out);
SparkStatus SparkSpeculationFindTail(
    const SparkSpeculationLookupIndex *index, const SparkSpeculationLookupTailSpec *spec,
    SparkSpeculationLookupMatch *match_out);
#define SparkSpeculationLookupIndexFindTail(idx, hist, tl, tlen, maxm, clim, out) \
    SparkSpeculationFindTail((idx), &(const SparkSpeculationLookupTailSpec){ \
        (hist), (tl), (tlen), (maxm), (clim) }, (out))
SparkStatus SparkSpeculationFindRanked(
    const SparkSpeculationLookupIndex *index, const SparkSpeculationLookupRankSpec *spec,
    uint32_t *match_count_out);
#define SparkSpeculationLookupIndexFindRanked(idx, hist, maxm, clim, mout, mcap, mcnt) \
    SparkSpeculationFindRanked((idx), &(const SparkSpeculationLookupRankSpec){ \
        (hist), (maxm), (clim), (mout), (mcap) }, (mcnt))

#ifdef __cplusplus
}
#endif
