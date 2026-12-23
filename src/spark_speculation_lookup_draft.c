#include "sparkpipe/spark_speculation_lookup_draft.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_error_site.h"

#define SPARK_SPECULATION_LOOKUP_MATCH_LIMIT 64u

static void sld_free_draft(SparkSpeculationLookupDraft *draft) {
    free(draft->tokens);
    free(draft->lengths);
    free(draft->sequence_ids);
    memset(draft, 0, sizeof(*draft));
}

static SparkStatus sld_alloc_draft(SparkSpeculationLookupDraft *draft, uint32_t lane_count, uint32_t lane_capacity) {
    draft->tokens = (uint32_t *)malloc((size_t)lane_count * lane_capacity * sizeof(uint32_t));
    draft->lengths = (uint32_t *)calloc(lane_count, sizeof(uint32_t));
    draft->sequence_ids = (uint64_t *)calloc(lane_count, sizeof(uint64_t));
    if (draft->tokens == NULL || draft->lengths == NULL || draft->sequence_ids == NULL) {
        sld_free_draft(draft);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkSpeculationLookupDraftInitialize(SparkSpeculationLookupDraft *draft, uint32_t lane_count,
                                                  uint32_t lane_capacity, uint32_t min_match, uint32_t max_match) {
    if (draft == NULL) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(draft, 0, sizeof(*draft));
    if (lane_count == 0u || lane_capacity < 2u || min_match == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (min_match > max_match || max_match > SPARK_SPECULATION_LOOKUP_MATCH_LIMIT) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if ((uint64_t)lane_count * lane_capacity > (uint64_t)SIZE_MAX / sizeof(uint32_t)) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    SparkStatus status = sld_alloc_draft(draft, lane_count, lane_capacity);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    draft->lane_count = lane_count;
    draft->lane_capacity = lane_capacity;
    draft->min_match = min_match;
    draft->max_match = max_match;
    return SPARK_STATUS_OK;
}

void SparkSpeculationLookupDraftDestroy(SparkSpeculationLookupDraft *draft) {
    if (draft == NULL) {
        return;
    }
    sld_free_draft(draft);
}

SparkStatus SparkSpeculationLookupDraftObserve(SparkSpeculationLookupDraft *draft, uint32_t lane, uint64_t sequence_id,
                                               uint64_t position, const uint32_t *token_ids, uint32_t token_count) {
    if (draft == NULL || draft->tokens == NULL || token_ids == NULL) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (token_count == 0u || lane >= draft->lane_count) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (position > draft->lane_capacity || token_count > draft->lane_capacity - position) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    for (uint32_t index = 0u; index < token_count; index++) {
        if (token_ids[index] == SPARK_SPECULATION_LOOKUP_UNKNOWN_TOKEN) {
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
    }
    uint32_t *history = draft->tokens + (uint64_t)lane * draft->lane_capacity;
    if (draft->sequence_ids[lane] != sequence_id || position == 0u) {
        draft->sequence_ids[lane] = sequence_id;
        draft->lengths[lane] = 0u;
    }
    for (uint32_t index = draft->lengths[lane]; index < position; index++) {
        history[index] = SPARK_SPECULATION_LOOKUP_UNKNOWN_TOKEN;
    }
    memcpy(history + position, token_ids, (size_t)token_count * sizeof(uint32_t));
    draft->lengths[lane] = (uint32_t)position + token_count;
    return SPARK_STATUS_OK;
}

static uint32_t sld_scan_match(const uint32_t *history, uint32_t anchor, uint32_t end, uint32_t max_match) {
    uint32_t length = 0u;
    while (length < max_match && length < end) {
        uint32_t tok = history[anchor - length];
        if (tok == SPARK_SPECULATION_LOOKUP_UNKNOWN_TOKEN || history[end - 1u - length] != tok) {
            break;
        }
        length++;
    }
    return length;
}

SparkStatus SparkSpeculationLookupDraftFind(const SparkSpeculationLookupDraft *draft, uint32_t lane,
                                            uint64_t anchor_position, SparkSpeculationLookupMatch *match_out) {
    if (draft == NULL || draft->tokens == NULL || match_out == NULL || lane >= draft->lane_count) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    match_out->match_length = 0u;
    match_out->source_end = 0u;
    const uint32_t *history = draft->tokens + (uint64_t)lane * draft->lane_capacity;
    if (anchor_position >= draft->lengths[lane] || history[anchor_position] == SPARK_SPECULATION_LOOKUP_UNKNOWN_TOKEN) {
        return SPARK_STATUS_NOT_FOUND;
    }
    uint32_t anchor = (uint32_t)anchor_position;
    uint32_t best_length = 0u;
    uint32_t best_end = 0u;
    for (uint32_t end = anchor; end > 0u && best_length < draft->max_match; end--) {
        uint32_t length = sld_scan_match(history, anchor, end, draft->max_match);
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

static inline uint32_t sld_hash3(uint32_t t0, uint32_t t1, uint32_t t2, uint32_t mask) {
    uint64_t hash = UINT64_C(0xcbf29ce484222325);
    hash ^= t0;
    hash *= UINT64_C(0x100000001b3);
    hash ^= hash >> 29;
    hash ^= t1;
    hash *= UINT64_C(0x100000001b3);
    hash ^= hash >> 29;
    hash ^= t2;
    hash *= UINT64_C(0x100000001b3);
    hash ^= hash >> 29;
    return (uint32_t)hash & mask;
}

static uint32_t sld_index_bucket(const SparkSpeculationLookupIndex *index, const uint32_t *gram_tokens) {
    if (index->gram == 3u) {
        return sld_hash3(gram_tokens[0], gram_tokens[1], gram_tokens[2], index->bucket_mask);
    }
    uint64_t hash = UINT64_C(0xcbf29ce484222325);
    for (uint32_t token = 0u; token < index->gram; token++) {
        hash ^= gram_tokens[token];
        hash *= UINT64_C(0x100000001b3);
        hash ^= hash >> 29;
    }
    return (uint32_t)hash & index->bucket_mask;
}

static inline uint32_t sld_gram_equal(const uint32_t *a, const uint32_t *b, uint32_t gram) {
    for (uint32_t i = gram; i-- > 0u;) {
        if (a[i] != b[i]) {
            return 0u;
        }
    }
    return 1u;
}

static inline uint32_t sld_match_gram(const uint32_t *history, uint32_t end, const uint32_t *target, uint32_t gram) {
    if (gram == 3u) {
        return history[end] == target[2] && history[end - 1u] == target[1] && history[end - 2u] == target[0];
    }
    return sld_gram_equal(history + end + 1u - gram, target, gram);
}

SparkStatus SparkSpeculationLookupIndexBind(SparkSpeculationLookupIndex *index, uint32_t *heads, uint32_t bucket_count,
                                            uint32_t *chain, uint32_t capacity, uint32_t gram) {
    if (index == NULL) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(index, 0, sizeof(*index));
    if (heads == NULL || chain == NULL || bucket_count == 0u || (bucket_count & (bucket_count - 1u)) != 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (capacity < 2u || capacity == SPARK_SPECULATION_LOOKUP_NO_POSITION) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (gram == 0u || gram > SPARK_SPECULATION_LOOKUP_MATCH_LIMIT || gram >= capacity) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    index->gram = gram;
    index->bucket_mask = bucket_count - 1u;
    index->capacity = capacity;
    index->heads = heads;
    index->chain = chain;
    SparkSpeculationLookupIndexReset(index);
    return SPARK_STATUS_OK;
}

void SparkSpeculationLookupIndexReset(SparkSpeculationLookupIndex *index) {
    if (index == NULL || index->heads == NULL) {
        return;
    }
    memset(index->heads, 0xff, ((size_t)index->bucket_mask + 1u) * sizeof(uint32_t));
    index->length = 0u;
}

static void sld_append_gram3(SparkSpeculationLookupIndex *index, const uint32_t *history, uint32_t length) {
    uint32_t start = index->length > 2u ? index->length : 2u;
    if (start >= length) {
        return;
    }
    uint32_t *heads = index->heads;
    uint32_t *chain = index->chain;
    uint32_t mask = index->bucket_mask;
    uint32_t t0 = history[start - 2u];
    uint32_t t1 = history[start - 1u];
    for (uint32_t end = start; end < length; end++) {
        uint32_t t2 = history[end];
        uint32_t bucket = sld_hash3(t0, t1, t2, mask);
        chain[end] = heads[bucket];
        heads[bucket] = end;
        t0 = t1;
        t1 = t2;
    }
}

SparkStatus SparkSpeculationLookupIndexAppend(SparkSpeculationLookupIndex *index, const uint32_t *history,
                                              uint32_t length) {
    if (index == NULL || index->heads == NULL || history == NULL || length < index->length) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (length > index->capacity) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    if (index->gram == 3u) {
        sld_append_gram3(index, history, length);
        index->length = length;
        return SPARK_STATUS_OK;
    }
    uint32_t *heads = index->heads;
    uint32_t *chain = index->chain;
    for (uint32_t end = index->length; end < length; end++) {
        if (end + 1u < index->gram) {
            continue;
        }
        uint32_t bucket = sld_index_bucket(index, history + end + 1u - index->gram);
        chain[end] = heads[bucket];
        heads[bucket] = end;
    }
    index->length = length;
    return SPARK_STATUS_OK;
}

typedef struct SldTailView {
    const uint32_t *history;
    uint32_t history_len;
    const uint32_t *tail;
    uint32_t tail_len;
} SldTailView;

static inline uint32_t sld_tail_token(const SldTailView *view, uint32_t back) {
    if (back < view->tail_len) {
        return view->tail[view->tail_len - 1u - back];
    }
    return view->history[view->history_len - 1u - (back - view->tail_len)];
}

static uint32_t sld_tail_match_len(const SldTailView *view, uint32_t end, uint32_t gram, uint32_t max_match) {
    uint32_t combined = view->history_len + view->tail_len;
    uint32_t length = gram;
    while (length < max_match && length <= end && length < combined) {
        if (view->history[end - length] != sld_tail_token(view, length)) {
            break;
        }
        length++;
    }
    return length;
}

SparkStatus SparkSpeculationLookupIndexFindTail(const SparkSpeculationLookupIndex *index, const uint32_t *history,
                                                const uint32_t *tail, uint32_t tail_length, uint32_t max_match,
                                                uint32_t candidate_limit, SparkSpeculationLookupMatch *match_out) {
    if (index == NULL || index->heads == NULL || history == NULL || match_out == NULL) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if ((tail == NULL && tail_length != 0u) || max_match < index->gram ||
        max_match > SPARK_SPECULATION_LOOKUP_MATCH_LIMIT || candidate_limit == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    match_out->match_length = 0u;
    match_out->source_end = 0u;
    uint32_t gram = index->gram;
    uint32_t combined = index->length + tail_length;
    if (index->length <= gram || combined < gram) {
        return SPARK_STATUS_NOT_FOUND;
    }
    SldTailView view = {history, index->length, tail, tail_length};
    uint32_t last[SPARK_SPECULATION_LOOKUP_MATCH_LIMIT];
    for (uint32_t token = 0u; token < gram; token++) {
        last[token] = sld_tail_token(&view, gram - 1u - token);
    }
    uint32_t best_length = 0u;
    uint32_t best_end = 0u;
    uint32_t probe_token = 0u;
    uint32_t end = index->heads[sld_index_bucket(index, last)];
    for (uint32_t steps = 0u;
         end != SPARK_SPECULATION_LOOKUP_NO_POSITION && steps < candidate_limit && best_length < max_match;
         steps++, end = index->chain[end]) {
        if (end + 1u >= index->length) {
            continue;
        }
        if (best_length >= gram &&
            (best_length > end || best_length >= combined || history[end - best_length] != probe_token)) {
            continue;
        }
        if (sld_match_gram(history, end, last, gram) == 0u) {
            continue;
        }
        uint32_t length = sld_tail_match_len(&view, end, gram, max_match);
        if (length > best_length) {
            best_length = length;
            best_end = end;
            if (best_length < max_match && best_length < combined) {
                probe_token = sld_tail_token(&view, best_length);
            }
        }
    }
    if (best_length == 0u) {
        return SPARK_STATUS_NOT_FOUND;
    }
    match_out->match_length = best_length;
    match_out->source_end = best_end;
    return SPARK_STATUS_OK;
}

static uint32_t sld_anchor_match_len(const uint32_t *history, uint32_t anchor, uint32_t end, uint32_t gram,
                                     uint32_t max_match) {
    uint32_t length = gram;
    while (length < max_match && length <= end && history[end - length] == history[anchor - length]) {
        length++;
    }
    return length;
}

static void sld_insert_ranked(SparkSpeculationLookupMatch *matches, uint32_t capacity, uint32_t *count_io,
                              uint32_t length, uint32_t end) {
    uint32_t count = *count_io;
    uint32_t place = 0u;
    while (place < count && matches[place].match_length >= length) {
        place++;
    }
    if (place >= capacity) {
        return;
    }
    uint32_t top = count < capacity ? count : capacity - 1u;
    for (uint32_t slot = top; slot > place; slot--) {
        matches[slot] = matches[slot - 1u];
    }
    matches[place].match_length = length;
    matches[place].source_end = end;
    if (count < capacity) {
        *count_io = count + 1u;
    }
}

SparkStatus SparkSpeculationLookupIndexFindRanked(const SparkSpeculationLookupIndex *index, const uint32_t *history,
                                                  uint32_t max_match, uint32_t candidate_limit,
                                                  SparkSpeculationLookupMatch *matches_out, uint32_t match_capacity,
                                                  uint32_t *match_count_out) {
    if (index == NULL || index->heads == NULL || history == NULL || matches_out == NULL) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (match_count_out == NULL || match_capacity == 0u || max_match < index->gram) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (max_match > SPARK_SPECULATION_LOOKUP_MATCH_LIMIT || candidate_limit == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    *match_count_out = 0u;
    uint32_t gram = index->gram;
    if (index->length <= gram) {
        return SPARK_STATUS_NOT_FOUND;
    }
    uint32_t anchor = index->length - 1u;
    const uint32_t *anchor_gram = history + anchor + 1u - gram;
    uint32_t count = 0u;
    uint32_t min_len = 0u;
    uint32_t probe_token = 0u;
    uint32_t end = index->heads[sld_index_bucket(index, anchor_gram)];
    for (uint32_t steps = 0u; end != SPARK_SPECULATION_LOOKUP_NO_POSITION && steps < candidate_limit;
         steps++, end = index->chain[end]) {
        if (end >= anchor) {
            continue;
        }
        if (count == match_capacity && min_len >= max_match) {
            break;
        }
        if (count == match_capacity && (min_len > end || history[end - min_len] != probe_token)) {
            continue;
        }
        if (sld_match_gram(history, end, anchor_gram, gram) == 0u) {
            continue;
        }
        uint32_t length = sld_anchor_match_len(history, anchor, end, gram, max_match);
        sld_insert_ranked(matches_out, match_capacity, &count, length, end);
        if (count == match_capacity) {
            min_len = matches_out[match_capacity - 1u].match_length;
            if (min_len < max_match) {
                probe_token = history[anchor - min_len];
            }
        }
    }
    *match_count_out = count;
    return count != 0u ? SPARK_STATUS_OK : SPARK_STATUS_NOT_FOUND;
}

SparkStatus SparkSpeculationLookupIndexFind(const SparkSpeculationLookupIndex *index, const uint32_t *history,
                                            uint32_t max_match, uint32_t candidate_limit,
                                            SparkSpeculationLookupMatch *match_out) {
    if (index == NULL || index->heads == NULL || history == NULL || match_out == NULL) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (max_match < index->gram || max_match > SPARK_SPECULATION_LOOKUP_MATCH_LIMIT || candidate_limit == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    match_out->match_length = 0u;
    match_out->source_end = 0u;
    uint32_t gram = index->gram;
    if (index->length <= gram) {
        return SPARK_STATUS_NOT_FOUND;
    }
    uint32_t anchor = index->length - 1u;
    const uint32_t *anchor_gram = history + anchor + 1u - gram;
    uint32_t best_length = 0u;
    uint32_t best_end = 0u;
    uint32_t probe_token = 0u;
    uint32_t end = index->heads[sld_index_bucket(index, anchor_gram)];
    for (uint32_t steps = 0u;
         end != SPARK_SPECULATION_LOOKUP_NO_POSITION && steps < candidate_limit && best_length < max_match;
         steps++, end = index->chain[end]) {
        if (end >= anchor) {
            continue;
        }
        if (best_length >= gram && (best_length > end || history[end - best_length] != probe_token)) {
            continue;
        }
        if (sld_match_gram(history, end, anchor_gram, gram) == 0u) {
            continue;
        }
        uint32_t length = sld_anchor_match_len(history, anchor, end, gram, max_match);
        if (length > best_length) {
            best_length = length;
            best_end = end;
            if (best_length < max_match) {
                probe_token = history[anchor - best_length];
            }
        }
    }
    if (best_length == 0u) {
        return SPARK_STATUS_NOT_FOUND;
    }
    match_out->match_length = best_length;
    match_out->source_end = best_end;
    return SPARK_STATUS_OK;
}
