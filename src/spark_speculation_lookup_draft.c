#include "sparkpipe/spark_speculation_lookup_draft.h"

#include <stdatomic.h>
#include <stdbool.h>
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
    const uint32_t *history, *tail;
    uint32_t history_len, tail_len;
} SldTailView;

static SldArenaSlot s_sld_pool[SLD_POOL_SLOTS];

static void sld_free_draft(SparkSpeculationLookupDraft *draft)
{
    for (uint32_t idx = 0u; idx < SLD_POOL_SLOTS; ++idx) {
        SldArenaSlot *sl = &s_sld_pool[idx];
        if (draft->tokens == sl->tokens) {
            memset(sl->lengths, 0, sizeof(sl->lengths));
            memset(sl->sequence_ids, 0, sizeof(sl->sequence_ids));
            atomic_store_explicit(&sl->in_use, 0u, memory_order_release);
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
        SldArenaSlot *slot = &s_sld_pool[idx];
        uint32_t expected = 0u;
        if (atomic_compare_exchange_strong_explicit(
                &slot->in_use, &expected, 1u, memory_order_acquire, memory_order_relaxed)) {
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
    if (!lane_count || lane_capacity < 2u || !min_match) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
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

static bool sld_span_ok(const SparkSpeculationLookupDraft *d, uint32_t lane, const SparkSpeculationLookupSpan *s)
{
    if (!d || !d->tokens || !s || !s->token_ids) return false;
    return s->token_count && lane < d->lane_count;
}

SparkStatus SparkSpeculationLookupObserve(
    SparkSpeculationLookupDraft *draft, uint32_t lane, const SparkSpeculationLookupSpan *span)
{
    if (!sld_span_ok(draft, lane, span)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    const uint32_t cap = draft->lane_capacity, cnt = span->token_count;
    const uint64_t pos = span->position;
    if (pos > cap || cnt > cap - pos) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    for (uint32_t idx = 0u; idx < cnt; ++idx)
        if (span->token_ids[idx] == SPARK_SPECULATION_LOOKUP_UNKNOWN_TOKEN)
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    uint32_t *history = draft->tokens + (uint64_t)lane * cap;
    if (draft->sequence_ids[lane] != span->sequence_id || !pos) {
        draft->sequence_ids[lane] = span->sequence_id;
        draft->lengths[lane] = 0u;
    }
    for (uint32_t idx = draft->lengths[lane]; idx < pos; ++idx)
        history[idx] = SPARK_SPECULATION_LOOKUP_UNKNOWN_TOKEN;
    memcpy(history + pos, span->token_ids, 4ULL * cnt);
    draft->lengths[lane] = (uint32_t)pos + cnt;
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
    *match_out = (SparkSpeculationLookupMatch){0};
    const uint32_t *history = draft->tokens + (uint64_t)lane * draft->lane_capacity;
    if (anchor_position >= draft->lengths[lane] ||
        history[anchor_position] == SPARK_SPECULATION_LOOKUP_UNKNOWN_TOKEN)
        return SPARK_STATUS_NOT_FOUND;
    const uint32_t anchor = (uint32_t)anchor_position, max_m = draft->max_match;
    uint32_t best_length = 0u, best_end = 0u;
    for (uint32_t end = anchor; end > 0u && best_length < max_m; --end) {
        const uint32_t length = sld_scan_match(history, anchor, end, max_m);
        if (length > best_length) {
            best_length = length;
            best_end = end - 1u;
        }
    }
    if (best_length >= draft->min_match) *match_out = (SparkSpeculationLookupMatch){best_length, best_end};
    return SPARK_STATUS_OK;
}

static uint32_t sld_index_bucket(const SparkSpeculationLookupIndex *index, const uint32_t *gram_tokens)
{
    uint64_t hash = 0xcbf29ce484222325ULL;
    for (uint32_t tok = 0u; tok < index->gram; ++tok) {
        hash = (hash ^ gram_tokens[tok]) * 0x100000001b3ULL;
        hash ^= hash >> 29u;
    }
    return (uint32_t)hash & index->bucket_mask;
}

static inline bool sld_match_gram(const uint32_t *history, uint32_t end, const uint32_t *target, uint32_t gram)
{
    return memcmp(history + end + 1u - gram, target, 4ULL * gram) == 0;
}

static bool sld_bind_ok(const SparkSpeculationLookupBindSpec *s)
{
    if (!s || !s->heads || !s->chain || !s->bucket_count) return false;
    if ((s->bucket_count & (s->bucket_count - 1u)) || s->capacity < 2u ||
        s->capacity == SPARK_SPECULATION_LOOKUP_NO_POSITION) return false;
    return s->gram && s->gram <= SPARK_SPECULATION_LOOKUP_MATCH_LIMIT && s->gram < s->capacity;
}

SparkStatus SparkSpeculationBindIndex(
    SparkSpeculationLookupIndex *index, const SparkSpeculationLookupBindSpec *spec)
{
    if (!index) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(index, 0, sizeof(*index));
    if (!sld_bind_ok(spec)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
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
    const uint32_t g = index->gram;
    for (uint32_t end = index->length; end < length; ++end) {
        if (end + 1u < g) continue;
        const uint32_t bucket = sld_index_bucket(index, history + end + 1u - g);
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
    if (end + 1u >= index->length || !sld_match_gram(view->history, end, last, index->gram))
        return 0u;
    return sld_tail_match_len(view, end, index->gram, max_match);
}

static void sld_scan_tail(const SparkSpeculationLookupIndex *index, const SldTailView *view,
    const uint32_t *last, const SparkSpeculationLookupTailSpec *spec, SparkSpeculationLookupMatch *out)
{
    const uint32_t combined = view->history_len + view->tail_len, g = index->gram, max_m = spec->max_match;
    uint32_t best_len = 0u, best_end = 0u, probe = 0u, end = index->heads[sld_index_bucket(index, last)];
    for (uint32_t steps = 0u;
        end != SPARK_SPECULATION_LOOKUP_NO_POSITION && steps < spec->candidate_limit && best_len < max_m;
        ++steps, end = index->chain[end]) {
        if (best_len >= g && (best_len > end || best_len >= combined || view->history[end - best_len] != probe))
            continue;
        const uint32_t len = sld_tail_candidate_len(index, view, last, end, max_m);
        if (len > best_len) {
            best_len = len;
            best_end = end;
            probe = best_len < max_m && best_len < combined ? sld_tail_token(view, best_len) : 0u;
        }
    }
    *out = (SparkSpeculationLookupMatch){best_len, best_end};
}

static bool sld_tail_ok(const SparkSpeculationLookupIndex *idx, const SparkSpeculationLookupTailSpec *s,
    const SparkSpeculationLookupMatch *out)
{
    if (!idx || !idx->heads || !s || !out) return false;
    if (!s->history || (!s->tail && s->tail_length)) return false;
    return s->max_match >= idx->gram && s->max_match <= SPARK_SPECULATION_LOOKUP_MATCH_LIMIT && s->candidate_limit;
}

SparkStatus SparkSpeculationFindTail(const SparkSpeculationLookupIndex *index,
    const SparkSpeculationLookupTailSpec *spec, SparkSpeculationLookupMatch *match_out)
{
    if (!sld_tail_ok(index, spec, match_out)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    *match_out = (SparkSpeculationLookupMatch){0};
    const uint32_t len = index->length, g = index->gram;
    if (len <= g || len + spec->tail_length < g) return SPARK_STATUS_NOT_FOUND;
    const SldTailView view = {spec->history, spec->tail, len, spec->tail_length};
    uint32_t last[SPARK_SPECULATION_LOOKUP_MATCH_LIMIT];
    for (uint32_t tok = 0u; tok < g; ++tok) last[tok] = sld_tail_token(&view, g - 1u - tok);
    sld_scan_tail(index, &view, last, spec, match_out);
    return match_out->match_length ? SPARK_STATUS_OK : SPARK_STATUS_NOT_FOUND;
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
    const uint32_t *h = spec->history, g = index->gram;
    if (end >= anchor) return 0u;
    if (min_len && (min_len > end || h[end - min_len] != h[anchor - min_len])) return 0u;
    if (!sld_match_gram(h, end, h + anchor + 1u - g, g)) return 0u;
    return sld_anchor_match_len(h, anchor, end, g, spec->max_match);
}

static uint32_t sld_scan_ranked(const SparkSpeculationLookupIndex *index,
    const SparkSpeculationLookupRankSpec *spec)
{
    const uint32_t anchor = index->length - 1u, cap = spec->match_capacity;
    const uint32_t *anchor_gram = spec->history + anchor + 1u - index->gram;
    uint32_t count = 0u, min_len = 0u, end = index->heads[sld_index_bucket(index, anchor_gram)];
    for (uint32_t steps = 0u;
        end != SPARK_SPECULATION_LOOKUP_NO_POSITION && steps < spec->candidate_limit && min_len < spec->max_match;
        ++steps, end = index->chain[end]) {
        const uint32_t len = sld_rank_cand_len(index, spec, anchor, end, min_len);
        if (len) {
            sld_insert_ranked(spec->matches_out, cap, &count, len, end);
            min_len = count == cap ? spec->matches_out[cap - 1u].match_length : 0u;
        }
    }
    return count;
}

static bool sld_ranked_ok(const SparkSpeculationLookupIndex *idx, const SparkSpeculationLookupRankSpec *s,
    const uint32_t *cnt)
{
    if (!idx || !idx->heads || !s || !cnt) return false;
    if (!s->history || !s->matches_out || !s->match_capacity) return false;
    return s->max_match >= idx->gram && s->max_match <= SPARK_SPECULATION_LOOKUP_MATCH_LIMIT && s->candidate_limit;
}

SparkStatus SparkSpeculationFindRanked(const SparkSpeculationLookupIndex *index,
    const SparkSpeculationLookupRankSpec *spec, uint32_t *match_count_out)
{
    if (!sld_ranked_ok(index, spec, match_count_out)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    *match_count_out = 0u;
    if (index->length <= index->gram) return SPARK_STATUS_NOT_FOUND;
    *match_count_out = sld_scan_ranked(index, spec);
    return *match_count_out ? SPARK_STATUS_OK : SPARK_STATUS_NOT_FOUND;
}

SparkStatus SparkSpeculationLookupIndexFind(const SparkSpeculationLookupIndex *index,
    const uint32_t *history, uint32_t max_match, uint32_t candidate_limit,
    SparkSpeculationLookupMatch *match_out)
{
    uint32_t count = 0u;
    if (!match_out) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    *match_out = (SparkSpeculationLookupMatch){0};
    const SparkSpeculationLookupRankSpec spec = {history, max_match, candidate_limit, match_out, 1u};
    return SparkSpeculationFindRanked(index, &spec, &count);
}
