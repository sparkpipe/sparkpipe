#include "sparkpipe/spark_speculation_lookup_draft.h"

#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

#include "sparkpipe/spark_error_site.h"

#define SPARK_SPECULATION_LOOKUP_MATCH_LIMIT 64u
#define SLD_POOL_SLOTS 16u
#define SLD_MAX_LANES 1024u
#define SLD_SLOT_WORDS 262144u

typedef struct {
    _Atomic uint32_t in_use;
    uint32_t lengths[SLD_MAX_LANES];
    uint64_t sequence_ids[SLD_MAX_LANES];
    uint32_t tokens[SLD_SLOT_WORDS];
} SldArenaSlot;

typedef struct {
    const uint32_t *history;
    uint32_t history_len;
    const uint32_t *tail;
    uint32_t tail_len;
} SldTailView;

static SldArenaSlot s_sld_pool[SLD_POOL_SLOTS];

static void sld_free_draft(SparkSpeculationLookupDraft *draft)
{
    for (uint32_t idx = 0u; idx < SLD_POOL_SLOTS; ++idx) {
        if (draft->tokens == s_sld_pool[idx].tokens) {
            memset(s_sld_pool[idx].lengths, 0, sizeof(s_sld_pool[idx].lengths));
            memset(s_sld_pool[idx].sequence_ids, 0, sizeof(s_sld_pool[idx].sequence_ids));
            atomic_store_explicit(&s_sld_pool[idx].in_use, 0u, memory_order_release);
            break;
        }
    }
    memset(draft, 0, sizeof(*draft));
}

static SparkStatus sld_alloc_draft(
    SparkSpeculationLookupDraft *draft, uint32_t lane_count, uint32_t lane_capacity)
{
    if (lane_count > SLD_MAX_LANES || (uint64_t)lane_count * lane_capacity > SLD_SLOT_WORDS)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    for (uint32_t idx = 0u; idx < SLD_POOL_SLOTS; ++idx) {
        uint32_t expected = 0u;
        if (atomic_compare_exchange_strong_explicit(
                &s_sld_pool[idx].in_use, &expected, 1u,
                memory_order_acquire, memory_order_relaxed)) {
            SldArenaSlot *slot = &s_sld_pool[idx];
            memset(slot->lengths, 0, 4ULL * lane_count);
            memset(slot->sequence_ids, 0, 8ULL * lane_count);
            draft->tokens = slot->tokens;
            draft->lengths = slot->lengths;
            draft->sequence_ids = slot->sequence_ids;
            return SPARK_STATUS_OK;
        }
    }
    SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
}

SparkStatus SparkSpeculationLookupDraftInitialize(SparkSpeculationLookupDraft *draft,
    uint32_t lane_count, uint32_t lane_capacity, uint32_t min_match, uint32_t max_match)
{
    if (!draft) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(draft, 0, sizeof(*draft));
    if (!lane_count || lane_capacity < 2u || !min_match)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (min_match > max_match || max_match > SPARK_SPECULATION_LOOKUP_MATCH_LIMIT)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    const SparkStatus status = sld_alloc_draft(draft, lane_count, lane_capacity);
    if (status != SPARK_STATUS_OK) return status;
    draft->lane_count = lane_count;
    draft->lane_capacity = lane_capacity;
    draft->min_match = min_match;
    draft->max_match = max_match;
    return SPARK_STATUS_OK;
}

void SparkSpeculationLookupDraftDestroy(SparkSpeculationLookupDraft *draft)
{
    if (draft) sld_free_draft(draft);
}

SparkStatus SparkSpeculationLookupObserve(
    SparkSpeculationLookupDraft *draft, uint32_t lane, const SparkSpeculationLookupSpan *span)
{
    if (!draft || !draft->tokens || !span || !span->token_ids)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (!span->token_count || lane >= draft->lane_count)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (span->position > draft->lane_capacity || span->token_count > draft->lane_capacity - span->position)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    for (uint32_t idx = 0u; idx < span->token_count; ++idx)
        if (span->token_ids[idx] == SPARK_SPECULATION_LOOKUP_UNKNOWN_TOKEN)
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    uint32_t *history = draft->tokens + (uint64_t)lane * draft->lane_capacity;
    if (draft->sequence_ids[lane] != span->sequence_id || !span->position) {
        draft->sequence_ids[lane] = span->sequence_id;
        draft->lengths[lane] = 0u;
    }
    for (uint32_t idx = draft->lengths[lane]; idx < span->position; ++idx)
        history[idx] = SPARK_SPECULATION_LOOKUP_UNKNOWN_TOKEN;
    memcpy(history + span->position, span->token_ids, 4ULL * span->token_count);
    draft->lengths[lane] = (uint32_t)span->position + span->token_count;
    return SPARK_STATUS_OK;
}

static uint32_t sld_scan_match(const uint32_t *history, uint32_t anchor, uint32_t end, uint32_t max_match)
{
    uint32_t length = 0u;
    while (length < max_match && length < end) {
        const uint32_t tok = history[anchor - length];
        if (tok == SPARK_SPECULATION_LOOKUP_UNKNOWN_TOKEN || history[end - 1u - length] != tok)
            break;
        ++length;
    }
    return length;
}

SparkStatus SparkSpeculationLookupDraftFind(const SparkSpeculationLookupDraft *draft,
    uint32_t lane, uint64_t anchor_position, SparkSpeculationLookupMatch *match_out)
{
    if (!draft || !draft->tokens || !match_out || lane >= draft->lane_count)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    match_out->match_length = 0u;
    match_out->source_end = 0u;
    const uint32_t *history = draft->tokens + (uint64_t)lane * draft->lane_capacity;
    if (anchor_position >= draft->lengths[lane] ||
        history[anchor_position] == SPARK_SPECULATION_LOOKUP_UNKNOWN_TOKEN)
        return SPARK_STATUS_NOT_FOUND;
    const uint32_t anchor = (uint32_t)anchor_position;
    uint32_t best_length = 0u, best_end = 0u;
    for (uint32_t end = anchor; end > 0u && best_length < draft->max_match; --end) {
        const uint32_t length = sld_scan_match(history, anchor, end, draft->max_match);
        if (length > best_length) {
            best_length = length;
            best_end = end - 1u;
        }
    }
    if (best_length >= draft->min_match) {
        match_out->match_length = best_length;
        match_out->source_end = best_end;
    }
    return SPARK_STATUS_OK;
}

static inline uint32_t sld_hash3(uint32_t t0, uint32_t t1, uint32_t t2, uint32_t mask)
{
    uint64_t hash = (0xcbf29ce484222325ULL ^ t0) * 0x100000001b3ULL;
    hash = ((hash ^ (hash >> 29u)) ^ t1) * 0x100000001b3ULL;
    hash = ((hash ^ (hash >> 29u)) ^ t2) * 0x100000001b3ULL;
    return (uint32_t)(hash ^ (hash >> 29u)) & mask;
}

static uint32_t sld_index_bucket(const SparkSpeculationLookupIndex *index, const uint32_t *gram_tokens)
{
    if (index->gram == 3u)
        return sld_hash3(gram_tokens[0], gram_tokens[1], gram_tokens[2], index->bucket_mask);
    uint64_t hash = 0xcbf29ce484222325ULL;
    for (uint32_t tok = 0u; tok < index->gram; ++tok) {
        hash = (hash ^ gram_tokens[tok]) * 0x100000001b3ULL;
        hash ^= hash >> 29u;
    }
    return (uint32_t)hash & index->bucket_mask;
}

static inline uint32_t sld_match_gram(const uint32_t *history, uint32_t end, const uint32_t *target, uint32_t gram)
{
    if (gram == 3u)
        return history[end] == target[2] && history[end - 1u] == target[1] && history[end - 2u] == target[0];
    return memcmp(history + end + 1u - gram, target, 4ULL * gram) == 0;
}

SparkStatus SparkSpeculationBindIndex(
    SparkSpeculationLookupIndex *index, const SparkSpeculationLookupBindSpec *spec)
{
    if (!index) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(index, 0, sizeof(*index));
    if (!spec || !spec->heads || !spec->chain || !spec->bucket_count)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if ((spec->bucket_count & (spec->bucket_count - 1u)) != 0u || spec->capacity < 2u ||
        spec->capacity == SPARK_SPECULATION_LOOKUP_NO_POSITION)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (!spec->gram || spec->gram > SPARK_SPECULATION_LOOKUP_MATCH_LIMIT || spec->gram >= spec->capacity)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    index->gram = spec->gram;
    index->bucket_mask = spec->bucket_count - 1u;
    index->capacity = spec->capacity;
    index->heads = spec->heads;
    index->chain = spec->chain;
    SparkSpeculationLookupIndexReset(index);
    return SPARK_STATUS_OK;
}

void SparkSpeculationLookupIndexReset(SparkSpeculationLookupIndex *index)
{
    if (!index || !index->heads) return;
    memset(index->heads, 0xff, 4ULL * (index->bucket_mask + 1ULL));
    index->length = 0u;
}

SparkStatus SparkSpeculationLookupIndexAppend(
    SparkSpeculationLookupIndex *index, const uint32_t *history, uint32_t length)
{
    if (!index || !index->heads || !history || length < index->length)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (length > index->capacity) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    for (uint32_t end = index->length; end < length; ++end) {
        if (end + 1u < index->gram) continue;
        const uint32_t bucket = sld_index_bucket(index, history + end + 1u - index->gram);
        index->chain[end] = index->heads[bucket];
        index->heads[bucket] = end;
    }
    index->length = length;
    return SPARK_STATUS_OK;
}

static inline uint32_t sld_tail_token(const SldTailView *view, uint32_t back)
{
    if (back < view->tail_len) return view->tail[view->tail_len - 1u - back];
    return view->history[view->history_len - 1u - (back - view->tail_len)];
}

static uint32_t sld_tail_match_len(const SldTailView *view, uint32_t end, uint32_t gram, uint32_t max_match)
{
    const uint32_t combined = view->history_len + view->tail_len;
    uint32_t length = gram;
    while (length < max_match && length <= end && length < combined) {
        if (view->history[end - length] != sld_tail_token(view, length)) break;
        ++length;
    }
    return length;
}

static uint32_t sld_tail_candidate_len(const SparkSpeculationLookupIndex *index,
    const SldTailView *view, const uint32_t *last, uint32_t end, uint32_t max_match)
{
    if (end + 1u >= index->length || sld_match_gram(view->history, end, last, index->gram) == 0u)
        return 0u;
    return sld_tail_match_len(view, end, index->gram, max_match);
}

static void sld_scan_tail(const SparkSpeculationLookupIndex *index, const SldTailView *view,
    const uint32_t *last, const SparkSpeculationLookupTailSpec *spec, SparkSpeculationLookupMatch *out)
{
    const uint32_t combined = view->history_len + view->tail_len;
    uint32_t best_len = 0u, best_end = 0u, probe = 0u;
    uint32_t end = index->heads[sld_index_bucket(index, last)];
    for (uint32_t steps = 0u;
        end != SPARK_SPECULATION_LOOKUP_NO_POSITION && steps < spec->candidate_limit && best_len < spec->max_match;
        ++steps, end = index->chain[end]) {
        if (best_len >= index->gram &&
            (best_len > end || best_len >= combined || view->history[end - best_len] != probe))
            continue;
        const uint32_t len = sld_tail_candidate_len(index, view, last, end, spec->max_match);
        if (len > best_len) {
            best_len = len;
            best_end = end;
            probe = (best_len < spec->max_match && best_len < combined) ? sld_tail_token(view, best_len) : 0u;
        }
    }
    out->match_length = best_len;
    out->source_end = best_end;
}

SparkStatus SparkSpeculationFindTail(const SparkSpeculationLookupIndex *index,
    const SparkSpeculationLookupTailSpec *spec, SparkSpeculationLookupMatch *match_out)
{
    if (!index || !index->heads || !spec)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (!spec->history || !match_out)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (!spec->tail && spec->tail_length != 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (spec->max_match < index->gram || spec->max_match > SPARK_SPECULATION_LOOKUP_MATCH_LIMIT ||
        !spec->candidate_limit)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    match_out->match_length = 0u;
    match_out->source_end = 0u;
    const uint32_t combined = index->length + spec->tail_length;
    if (index->length <= index->gram || combined < index->gram) return SPARK_STATUS_NOT_FOUND;
    const SldTailView view = {spec->history, index->length, spec->tail, spec->tail_length};
    uint32_t last[SPARK_SPECULATION_LOOKUP_MATCH_LIMIT];
    for (uint32_t tok = 0u; tok < index->gram; ++tok)
        last[tok] = sld_tail_token(&view, index->gram - 1u - tok);
    sld_scan_tail(index, &view, last, spec, match_out);
    return match_out->match_length != 0u ? SPARK_STATUS_OK : SPARK_STATUS_NOT_FOUND;
}

static uint32_t sld_anchor_match_len(
    const uint32_t *history, uint32_t anchor, uint32_t end, uint32_t gram, uint32_t max_match)
{
    uint32_t length = gram;
    while (length < max_match && length <= end && history[end - length] == history[anchor - length])
        ++length;
    return length;
}

static void sld_insert_ranked(SparkSpeculationLookupMatch *matches, uint32_t capacity,
    uint32_t *count_io, uint32_t length, uint32_t end)
{
    const uint32_t count = *count_io;
    uint32_t place = 0u;
    while (place < count && matches[place].match_length >= length) ++place;
    if (place >= capacity) return;
    const uint32_t top = count < capacity ? count : capacity - 1u;
    for (uint32_t slot = top; slot > place; --slot) matches[slot] = matches[slot - 1u];
    matches[place] = (SparkSpeculationLookupMatch){length, end};
    if (count < capacity) *count_io = count + 1u;
}

static uint32_t sld_rank_cand_len(const SparkSpeculationLookupIndex *index,
    const SparkSpeculationLookupRankSpec *spec, uint32_t anchor, uint32_t end, uint32_t min_len)
{
    const uint32_t *anchor_gram = spec->history + anchor + 1u - index->gram;
    if (end >= anchor) return 0u;
    if (min_len != 0u && (min_len > end || spec->history[end - min_len] != spec->history[anchor - min_len]))
        return 0u;
    if (sld_match_gram(spec->history, end, anchor_gram, index->gram) == 0u) return 0u;
    return sld_anchor_match_len(spec->history, anchor, end, index->gram, spec->max_match);
}

static uint32_t sld_scan_ranked(const SparkSpeculationLookupIndex *index,
    const SparkSpeculationLookupRankSpec *spec)
{
    const uint32_t anchor = index->length - 1u;
    const uint32_t *anchor_gram = spec->history + anchor + 1u - index->gram;
    uint32_t count = 0u, min_len = 0u, end = index->heads[sld_index_bucket(index, anchor_gram)];
    for (uint32_t steps = 0u;
        end != SPARK_SPECULATION_LOOKUP_NO_POSITION && steps < spec->candidate_limit && min_len < spec->max_match;
        ++steps, end = index->chain[end]) {
        const uint32_t len = sld_rank_cand_len(index, spec, anchor, end, min_len);
        if (len != 0u) {
            sld_insert_ranked(spec->matches_out, spec->match_capacity, &count, len, end);
            min_len = count == spec->match_capacity ? spec->matches_out[spec->match_capacity - 1u].match_length : 0u;
        }
    }
    return count;
}

SparkStatus SparkSpeculationFindRanked(const SparkSpeculationLookupIndex *index,
    const SparkSpeculationLookupRankSpec *spec, uint32_t *match_count_out)
{
    if (!index || !index->heads || !spec || !match_count_out)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (!spec->history || !spec->matches_out || !spec->match_capacity)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (spec->max_match < index->gram || spec->max_match > SPARK_SPECULATION_LOOKUP_MATCH_LIMIT ||
        !spec->candidate_limit)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    *match_count_out = 0u;
    if (index->length <= index->gram) return SPARK_STATUS_NOT_FOUND;
    *match_count_out = sld_scan_ranked(index, spec);
    return *match_count_out != 0u ? SPARK_STATUS_OK : SPARK_STATUS_NOT_FOUND;
}

SparkStatus SparkSpeculationLookupIndexFind(const SparkSpeculationLookupIndex *index,
    const uint32_t *history, uint32_t max_match, uint32_t candidate_limit,
    SparkSpeculationLookupMatch *match_out)
{
    uint32_t count = 0u;
    if (!match_out) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    match_out->match_length = 0u;
    match_out->source_end = 0u;
    const SparkSpeculationLookupRankSpec spec = {history, max_match, candidate_limit, match_out, 1u};
    return SparkSpeculationFindRanked(index, &spec, &count);
}
