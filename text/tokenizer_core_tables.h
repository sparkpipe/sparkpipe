#ifndef SPARKPIPE_TOKENIZER_CORE_TABLES_H
#define SPARKPIPE_TOKENIZER_CORE_TABLES_H

#include "sparkpipe/spark_tokenizer.h"

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "spark_filesystem.h"
#include "sparkpipe/spark_json.h"

#define SPARK_TOKENIZER_EMPTY_BUCKET UINT32_MAX
#define SPARK_TOKENIZER_INITIAL_BYTE_SYMBOL_BYTES 4u
#define SPARK_TOKENIZER_HASH_LOAD_FACTOR 2u
#define SPARK_TOKENIZER_MERGE_HEAP_CAPACITY_FACTOR 4u
#define SPARK_TOKENIZER_MERGE_HEAP_CAPACITY_SLACK 16u
#define SPARK_TOKENIZER_SYMBOL_NONE UINT32_MAX
#define SPARK_TOKENIZER_METASPACE_TEXT "\xe2\x96\x81"
#define SPARK_TOKENIZER_METASPACE_BYTES 3u
#define SPARK_TOKENIZER_BYTE_FALLBACK_PREFIX "<0x"
#define SPARK_TOKENIZER_BYTE_FALLBACK_PREFIX_BYTES \
    ((uint32_t)(sizeof(SPARK_TOKENIZER_BYTE_FALLBACK_PREFIX) - 1u))
#define SPARK_TOKENIZER_COMPILED_MAX_VOCABULARY (SPARK_TOKENIZER_MAX_TOKEN_ID + 1u)
#define SPARK_TOKENIZER_COMPILED_MAX_MERGE_PAIRS (SPARK_TOKENIZER_MAX_TOKEN_ID + 1u)
#define SPARK_TOKENIZER_COMPILED_MAX_SPECIAL_TOKENS 1048576u
#define SPARK_TOKENIZER_COMPILED_MAX_TEXT_BYTES 1048576u

#define SPARK_TOKENIZER_SPLIT_MODE_NONE 0u
#define SPARK_TOKENIZER_SPLIT_MODE_BYTE_LEVEL 1u
#define SPARK_TOKENIZER_SPLIT_MODE_LETTERS_AND_MARKS 2u
#define SPARK_TOKENIZER_SPLIT_MODE_DIGIT_RUNS 3u
#define SPARK_TOKENIZER_SPLIT_MODE_LETTERS 4u
#define SPARK_TOKENIZER_SPLIT_MODE_DIGIT_IDEOGRAPH_SEQUENCE 5u
#define SPARK_TOKENIZER_SPLIT_MODE_CASED_LETTERS 6u
#define SPARK_TOKENIZER_SPLIT_MODE_NEWLINE_LETTERS 7u
#define SPARK_TOKENIZER_SPLIT_MODE_PHRASE_LETTERS 8u
#define SPARK_TOKENIZER_SPLIT_MODE_IDEOGRAPH_LETTERS 9u
#define SPARK_TOKENIZER_SPLIT_MODE_CASED_WORDS 10u
#define SPARK_TOKENIZER_SPLIT_MODE_CASED_SINGLE_DIGIT 11u
#define SPARK_TOKENIZER_SPLIT_MODE_IDEOGRAPH_PHRASE 12u
#define SPARK_TOKENIZER_SPLIT_MODE_RIGHT_DIGIT_IDEOGRAPH_SEQUENCE 13u
#define SPARK_TOKENIZER_SPLIT_MODE_CASED_RIGHT_DIGITS 14u

typedef struct TokTextSpan {
    const char *text;
    uint32_t bytes;
} TokTextSpan;

typedef struct TokStringTableRef {
    SparkTokenizerStringEntry *entries;
    uint32_t *buckets;
    uint32_t bucket_count;
} TokStringTableRef;

static uint32_t tok_next_pow2(uint32_t value)
{
    uint32_t p = 1u;
    while (p < value && p <= UINT32_MAX / 2u)
        p <<= 1u;
    return p;
}

static uint32_t tok_hash_bytes(const char *text, uint32_t text_bytes)
{
    uint32_t h = 2166136261u;
    uint32_t i;
    for (i = 0u; i < text_bytes; ++i) {
        h ^= (uint8_t)text[i];
        h *= 16777619u;
    }
    return h;
}

static uint32_t tok_hash_pair(uint32_t left_id, uint32_t right_id)
{
    uint32_t h = 2166136261u;
    h = (h ^ left_id) * 16777619u;
    h = (h ^ right_id) * 16777619u;
    return h;
}

static char *tok_dup_bytes_alloc(const char *text, uint32_t text_bytes)
{
    char *copy;
    if (text == 0 && text_bytes != 0u)
        return 0;
    copy = (char *)malloc((size_t)text_bytes + 1u);
    if (copy == 0)
        return 0;
    if (text_bytes != 0u)
        memcpy(copy, text, text_bytes);
    copy[text_bytes] = '\0';
    return copy;
}

static uint32_t tok_byte_direct(uint32_t v)
{
    if (v >= 33u && v <= 126u)
        return 1u;
    if (v >= 161u && v <= 172u)
        return 1u;
    return (v >= 174u && v <= 255u) ? 1u : 0u;
}

static uint32_t tok_byte_to_cp(uint32_t byte_value)
{
    uint32_t cand;
    uint32_t next_cp = 256u;
    if (tok_byte_direct(byte_value) != 0u)
        return byte_value;
    for (cand = 0u; cand <= byte_value; ++cand) {
        if (tok_byte_direct(cand) == 0u) {
            if (cand == byte_value)
                return next_cp;
            next_cp += 1u;
        }
    }
    return byte_value;
}

static uint32_t tok_cp_to_byte(uint32_t code_point, uint8_t *byte_out)
{
    uint32_t cand;
    uint32_t next_cp = 256u;
    if (byte_out == 0)
        return 0u;
    if (tok_byte_direct(code_point) != 0u) {
        *byte_out = (uint8_t)code_point;
        return 1u;
    }
    for (cand = 0u; cand <= 255u; ++cand) {
        if (tok_byte_direct(cand) == 0u) {
            if (code_point == next_cp) {
                *byte_out = (uint8_t)cand;
                return 1u;
            }
            next_cp += 1u;
        }
    }
    return 0u;
}

static uint32_t tok_is_utf8_cont(uint8_t b)
{
    return (b & 0xc0u) == 0x80u ? 1u : 0u;
}

static uint32_t tok_decode_utf8_multi(
    const uint8_t *p, uint32_t rem, uint32_t *step_out, uint32_t *cp_out)
{
    uint8_t b0 = p[0];
    if ((b0 & 0xe0u) == 0xc0u && rem >= 2u && tok_is_utf8_cont(p[1])) {
        uint32_t cp = ((uint32_t)(b0 & 0x1fu) << 6u) | (uint32_t)(p[1] & 0x3fu);
        if (cp < 0x80u)
            return 0u;
        *cp_out = cp;
        *step_out = 2u;
        return 1u;
    }
    if ((b0 & 0xf0u) == 0xe0u && rem >= 3u &&
        (tok_is_utf8_cont(p[1]) & tok_is_utf8_cont(p[2])) != 0u) {
        uint32_t cp = ((uint32_t)(b0 & 0x0fu) << 12u) |
            ((uint32_t)(p[1] & 0x3fu) << 6u) | (uint32_t)(p[2] & 0x3fu);
        if (cp < 0x800u || (cp >= 0xd800u && cp <= 0xdfffu))
            return 0u;
        *cp_out = cp;
        *step_out = 3u;
        return 1u;
    }
    if ((b0 & 0xf8u) == 0xf0u && rem >= 4u &&
        (tok_is_utf8_cont(p[1]) & tok_is_utf8_cont(p[2]) & tok_is_utf8_cont(p[3])) != 0u) {
        uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18u) |
            ((uint32_t)(p[1] & 0x3fu) << 12u) |
            ((uint32_t)(p[2] & 0x3fu) << 6u) | (uint32_t)(p[3] & 0x3fu);
        if (cp < 0x10000u || cp > 0x10ffffu)
            return 0u;
        *cp_out = cp;
        *step_out = 4u;
        return 1u;
    }
    return 0u;
}

static uint32_t tok_read_utf8_cp(
    const char *text, uint32_t text_bytes, uint32_t *pos, uint32_t *cp_out)
{
    uint32_t step = 0u;
    uint8_t b0;
    if (text == 0 || pos == 0 || cp_out == 0)
        return 0u;
    if (*pos >= text_bytes)
        return 0u;
    b0 = (uint8_t)text[*pos];
    if (b0 < 0x80u) {
        *cp_out = b0;
        *pos += 1u;
        return 1u;
    }
    if (!tok_decode_utf8_multi((const uint8_t *)text + *pos, text_bytes - *pos, &step, cp_out))
        return 0u;
    *pos += step;
    return 1u;
}

static uint32_t tok_append_utf8_cp(char *dst, uint32_t cp)
{
    if (cp <= 0x7fu) {
        dst[0] = (char)cp;
        return 1u;
    }
    if (cp <= 0x7ffu) {
        dst[0] = (char)(0xc0u | (cp >> 6u));
        dst[1] = (char)(0x80u | (cp & 0x3fu));
        return 2u;
    }
    dst[0] = (char)(0xe0u | (cp >> 12u));
    dst[1] = (char)(0x80u | ((cp >> 6u) & 0x3fu));
    dst[2] = (char)(0x80u | (cp & 0x3fu));
    return 3u;
}

static void tok_init_buckets(uint32_t *buckets, uint32_t count)
{
    uint32_t i;
    if (buckets == 0)
        return;
    for (i = 0u; i < count; ++i)
        buckets[i] = SPARK_TOKENIZER_EMPTY_BUCKET;
}

static SparkStatus tok_str_table_alloc(
    SparkTokenizerStringEntry **entries_out, uint32_t **buckets_out,
    uint32_t *bucket_count_out, uint32_t entry_count)
{
    SparkTokenizerStringEntry *entries;
    uint32_t *buckets;
    uint32_t bcount;
    if (entries_out == 0 || buckets_out == 0 || bucket_count_out == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    *entries_out = 0;
    *buckets_out = 0;
    *bucket_count_out = 0u;
    if (entry_count == 0u)
        return SPARK_STATUS_OK;
    if (entry_count > (UINT32_MAX / 2u - 1u) / SPARK_TOKENIZER_HASH_LOAD_FACTOR)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    bcount = tok_next_pow2(entry_count * SPARK_TOKENIZER_HASH_LOAD_FACTOR + 1u);
    if (bcount == 0u)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    entries = (SparkTokenizerStringEntry *)calloc(entry_count, sizeof(*entries));
    buckets = (uint32_t *)malloc((size_t)bcount * sizeof(*buckets));
    if (entries == 0 || buckets == 0) {
        free(entries);
        free(buckets);
        return SPARK_STATUS_INTERNAL_ERROR;
    }
    tok_init_buckets(buckets, bcount);
    *entries_out = entries;
    *buckets_out = buckets;
    *bucket_count_out = bcount;
    return SPARK_STATUS_OK;
}

static SparkTokenizerStringEntry *tok_str_table_find(
    const TokStringTableRef *tbl, const char *text, uint32_t text_bytes)
{
    uint32_t idx;
    if (tbl->entries == 0 || tbl->buckets == 0 || tbl->bucket_count == 0u || text == 0)
        return 0;
    idx = tbl->buckets[tok_hash_bytes(text, text_bytes) & (tbl->bucket_count - 1u)];
    while (idx != SPARK_TOKENIZER_EMPTY_BUCKET) {
        SparkTokenizerStringEntry *e = &tbl->entries[idx];
        if (e->text_bytes == text_bytes && memcmp(e->text, text, text_bytes) == 0)
            return e;
        idx = e->next_index;
    }
    return 0;
}

static SparkStatus tok_str_table_insert_alloc(
    const TokStringTableRef *tbl, uint32_t entry_idx, TokTextSpan key, uint32_t value)
{
    uint32_t b_idx;
    SparkTokenizerStringEntry *e;
    if (tbl->entries == 0 || tbl->buckets == 0 || tbl->bucket_count == 0u || key.text == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (tok_str_table_find(tbl, key.text, key.bytes) != 0)
        return SPARK_STATUS_DUPLICATE;
    e = &tbl->entries[entry_idx];
    e->text = tok_dup_bytes_alloc(key.text, key.bytes);
    if (e->text == 0)
        return SPARK_STATUS_INTERNAL_ERROR;
    e->text_bytes = key.bytes;
    e->value = value;
    b_idx = tok_hash_bytes(key.text, key.bytes) & (tbl->bucket_count - 1u);
    e->next_index = tbl->buckets[b_idx];
    tbl->buckets[b_idx] = entry_idx;
    return SPARK_STATUS_OK;
}

static SparkStatus tok_merge_table_alloc(SparkTokenizer *tok, uint32_t cap)
{
    if (tok == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    tok->fast_merge_pair_count = 0u;
    tok->fast_merge_pairs = 0;
    tok->fast_merge_buckets = 0;
    tok->fast_merge_bucket_count = 0u;
    if (cap == 0u)
        return SPARK_STATUS_OK;
    if (cap > (UINT32_MAX / 2u - 1u) / SPARK_TOKENIZER_HASH_LOAD_FACTOR)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    tok->fast_merge_bucket_count = tok_next_pow2(cap * SPARK_TOKENIZER_HASH_LOAD_FACTOR + 1u);
    if (tok->fast_merge_bucket_count == 0u)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    tok->fast_merge_pairs =
        (SparkTokenizerFastMergePair *)calloc(cap, sizeof(*tok->fast_merge_pairs));
    tok->fast_merge_buckets =
        (uint32_t *)malloc((size_t)tok->fast_merge_bucket_count * sizeof(*tok->fast_merge_buckets));
    if (tok->fast_merge_pairs == 0 || tok->fast_merge_buckets == 0) {
        free(tok->fast_merge_pairs);
        free(tok->fast_merge_buckets);
        tok->fast_merge_pairs = 0;
        tok->fast_merge_buckets = 0;
        tok->fast_merge_bucket_count = 0u;
        return SPARK_STATUS_INTERNAL_ERROR;
    }
    tok_init_buckets(tok->fast_merge_buckets, tok->fast_merge_bucket_count);
    return SPARK_STATUS_OK;
}

static SparkTokenizerFastMergePair *tok_merge_table_find(
    const SparkTokenizer *tok, uint32_t left_id, uint32_t right_id)
{
    uint32_t idx;
    if (tok == 0 || tok->fast_merge_pairs == 0 || tok->fast_merge_buckets == 0)
        return 0;
    if (tok->fast_merge_bucket_count == 0u)
        return 0;
    idx = tok->fast_merge_buckets[
        tok_hash_pair(left_id, right_id) & (tok->fast_merge_bucket_count - 1u)];
    while (idx != SPARK_TOKENIZER_EMPTY_BUCKET) {
        SparkTokenizerFastMergePair *e = &tok->fast_merge_pairs[idx];
        if (e->left_token_id == left_id && e->right_token_id == right_id)
            return e;
        idx = e->next_index;
    }
    return 0;
}

static SparkStatus tok_merge_table_insert(
    SparkTokenizer *tok, uint32_t left_id, uint32_t right_id, uint32_t merged_id, uint32_t rank)
{
    uint32_t b_idx;
    SparkTokenizerFastMergePair *e;
    if (tok == 0 || tok->fast_merge_pairs == 0 || tok->fast_merge_buckets == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (tok->fast_merge_bucket_count == 0u)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (tok_merge_table_find(tok, left_id, right_id) != 0)
        return SPARK_STATUS_DUPLICATE;
    e = &tok->fast_merge_pairs[tok->fast_merge_pair_count];
    e->left_token_id = left_id;
    e->right_token_id = right_id;
    e->merged_token_id = merged_id;
    e->rank = rank;
    b_idx = tok_hash_pair(left_id, right_id) & (tok->fast_merge_bucket_count - 1u);
    e->next_index = tok->fast_merge_buckets[b_idx];
    tok->fast_merge_buckets[b_idx] = tok->fast_merge_pair_count;
    tok->fast_merge_pair_count += 1u;
    return SPARK_STATUS_OK;
}

static void tok_reset_state(SparkTokenizer *tok)
{
    uint32_t i;
    if (tok == 0)
        return;
    memset(tok, 0, sizeof(*tok));
    tok->abi_version = SPARK_TOKENIZER_ABI_VERSION;
    tok->descriptor_bytes = SPARK_TOKENIZER_DESCRIPTOR_BYTES;
    tok->model_kind = SPARK_TOKENIZER_BPE_MODEL_KIND_BYTE_LEVEL;
    tok->byte_level_use_regex = 1u;
    for (i = 0u; i < SPARK_TOKENIZER_BYTE_COUNT; ++i)
        tok->byte_token_ids[i] = SPARK_TOKENIZER_NO_TOKEN_ID;
}

static void tok_state_destroy(SparkTokenizer *tok)
{
    uint32_t i;
    if (tok == 0)
        return;
    for (i = 0u; tok->vocabulary_entries != 0 && i < tok->vocabulary_count; ++i)
        free(tok->vocabulary_entries[i].text);
    for (i = 0u; tok->merge_entries != 0 && i < tok->merge_count; ++i)
        free(tok->merge_entries[i].text);
    for (i = 0u; tok->special_tokens != 0 && i < tok->special_token_count; ++i)
        free(tok->special_tokens[i].text);
    free(tok->vocabulary_entries);
    free(tok->vocabulary_buckets);
    free(tok->merge_entries);
    free(tok->merge_buckets);
    free(tok->fast_merge_pairs);
    free(tok->fast_merge_buckets);
    free(tok->special_tokens);
    free(tok->token_text_by_id);
    free(tok->token_text_bytes_by_id);
    tok_reset_state(tok);
}

static void tok_encoding_reset(SparkTokenizerEncoding *enc)
{
    uint32_t cap;
    uint32_t *ids;
    if (enc == 0)
        return;
    cap = enc->token_capacity;
    ids = enc->token_ids;
    memset(enc, 0, sizeof(*enc));
    enc->abi_version = SPARK_TOKENIZER_ABI_VERSION;
    enc->descriptor_bytes = SPARK_TOKENIZER_ENCODING_DESCRIPTOR_BYTES;
    enc->token_capacity = cap;
    enc->token_ids = ids;
}

static void tok_ws_reset(SparkTokenizerWorkspace *ws)
{
    if (ws == 0)
        return;
    memset(ws, 0, sizeof(*ws));
    ws->abi_version = SPARK_TOKENIZER_ABI_VERSION;
    ws->descriptor_bytes = SPARK_TOKENIZER_WORKSPACE_DESCRIPTOR_BYTES;
}

static void tok_ws_destroy(SparkTokenizerWorkspace *ws)
{
    if (ws == 0)
        return;
    free(ws->symbol_token_ids);
    free(ws->previous_symbol_indices);
    free(ws->next_symbol_indices);
    free(ws->symbol_generations);
    free(ws->merge_heap);
    free(ws->piece_cache_entries);
    free(ws->piece_cache_token_pool);
    tok_ws_reset(ws);
}

static SparkStatus tok_ws_cache_alloc(SparkTokenizerWorkspace *ws)
{
    if (ws->piece_cache_entries != 0 && ws->piece_cache_token_pool != 0)
        return SPARK_STATUS_OK;
    ws->piece_cache_slot_count = SPARK_TOKENIZER_PIECE_CACHE_SLOT_COUNT;
    ws->piece_cache_token_capacity = SPARK_TOKENIZER_PIECE_CACHE_TOKEN_CAPACITY;
    ws->piece_cache_token_used = 0u;
    ws->piece_cache_entries = (SparkTokenizerPieceCacheEntry *)calloc(
        (uint64_t)ws->piece_cache_slot_count, sizeof(*ws->piece_cache_entries));
    ws->piece_cache_token_pool = (uint32_t *)malloc(
        (uint64_t)ws->piece_cache_token_capacity * sizeof(*ws->piece_cache_token_pool));
    if (ws->piece_cache_entries == 0 || ws->piece_cache_token_pool == 0) {
        free(ws->piece_cache_entries);
        free(ws->piece_cache_token_pool);
        ws->piece_cache_entries = 0;
        ws->piece_cache_token_pool = 0;
        return SPARK_STATUS_INTERNAL_ERROR;
    }
    return SPARK_STATUS_OK;
}

#define SPARK_TOKENIZER_MAX_SYMBOLS \
    ((UINT32_MAX - SPARK_TOKENIZER_MERGE_HEAP_CAPACITY_SLACK) / \
        SPARK_TOKENIZER_MERGE_HEAP_CAPACITY_FACTOR)

static uint64_t tok_ws_need_heap(uint32_t syms)
{
    return (uint64_t)syms * SPARK_TOKENIZER_MERGE_HEAP_CAPACITY_FACTOR +
        SPARK_TOKENIZER_MERGE_HEAP_CAPACITY_SLACK;
}

static int32_t tok_ws_syms_ready(const SparkTokenizerWorkspace *ws, uint32_t need)
{
    if (ws == 0 || need == 0u || need > SPARK_TOKENIZER_MAX_SYMBOLS)
        return 0;
    if (ws->maximum_symbol_count < need || ws->maximum_symbol_count > SPARK_TOKENIZER_MAX_SYMBOLS)
        return 0;
    if ((uint64_t)ws->heap_capacity < tok_ws_need_heap(need))
        return 0;
    if (ws->symbol_token_ids == 0 || ws->previous_symbol_indices == 0 || ws->next_symbol_indices == 0)
        return 0;
    return (ws->symbol_generations != 0 && ws->merge_heap != 0) ? 1 : 0;
}

static void tok_ws_syms_free(SparkTokenizerWorkspace *ws)
{
    free(ws->symbol_token_ids);
    free(ws->previous_symbol_indices);
    free(ws->next_symbol_indices);
    free(ws->symbol_generations);
    free(ws->merge_heap);
    ws->symbol_token_ids = 0;
    ws->previous_symbol_indices = 0;
    ws->next_symbol_indices = 0;
    ws->symbol_generations = 0;
    ws->merge_heap = 0;
    ws->maximum_symbol_count = 0u;
    ws->heap_capacity = 0u;
}

static SparkStatus tok_ws_syms_alloc(SparkTokenizerWorkspace *ws, uint32_t max_syms)
{
    uint32_t heap_cap;
    if (ws == 0 || max_syms == 0u)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (max_syms > SPARK_TOKENIZER_MAX_SYMBOLS)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    if (tok_ws_syms_ready(ws, max_syms))
        return SPARK_STATUS_OK;
    tok_ws_syms_free(ws);
    heap_cap = (uint32_t)tok_ws_need_heap(max_syms);
    ws->symbol_token_ids = (uint32_t *)malloc((uint64_t)max_syms * sizeof(uint32_t));
    ws->previous_symbol_indices = (uint32_t *)malloc((uint64_t)max_syms * sizeof(uint32_t));
    ws->next_symbol_indices = (uint32_t *)malloc((uint64_t)max_syms * sizeof(uint32_t));
    ws->symbol_generations = (uint32_t *)malloc((uint64_t)max_syms * sizeof(uint32_t));
    ws->merge_heap = (SparkTokenizerMergeCandidate *)malloc((uint64_t)heap_cap * sizeof(*ws->merge_heap));
    ws->maximum_symbol_count = max_syms;
    ws->heap_capacity = heap_cap;
    if (!tok_ws_syms_ready(ws, max_syms)) {
        tok_ws_syms_free(ws);
        return SPARK_STATUS_INTERNAL_ERROR;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus tok_ws_init(SparkTokenizerWorkspace *ws, uint32_t max_syms)
{
    SparkStatus st;
    if (ws == 0 || max_syms == 0u)
        return SPARK_STATUS_INVALID_ARGUMENT;
    tok_ws_destroy(ws);
    ws->abi_version = SPARK_TOKENIZER_ABI_VERSION;
    ws->descriptor_bytes = SPARK_TOKENIZER_WORKSPACE_DESCRIPTOR_BYTES;
    st = tok_ws_syms_alloc(ws, max_syms);
    if (st == SPARK_STATUS_OK)
        st = tok_ws_cache_alloc(ws);
    if (st != SPARK_STATUS_OK)
        tok_ws_destroy(ws);
    return st;
}

static int32_t tok_valid_handle(const SparkTokenizer *tok)
{
    if (tok == 0 || tok->abi_version != SPARK_TOKENIZER_ABI_VERSION)
        return 0;
    return tok->descriptor_bytes == SPARK_TOKENIZER_DESCRIPTOR_BYTES ? 1 : 0;
}

static SparkStatus tok_find_token_id(
    const SparkTokenizer *tok, const char *text, uint32_t text_bytes, uint32_t *id_out)
{
    TokStringTableRef tbl;
    SparkTokenizerStringEntry *e;
    uint32_t i;
    if (!tok_valid_handle(tok) || text == 0 || id_out == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    *id_out = 0u;
    tbl = (TokStringTableRef){
        tok->vocabulary_entries, tok->vocabulary_buckets, tok->vocabulary_bucket_count,
    };
    e = tok_str_table_find(&tbl, text, text_bytes);
    if (e != 0) {
        *id_out = e->value;
        return SPARK_STATUS_OK;
    }
    for (i = 0u; i < tok->special_token_count; ++i) {
        const SparkTokenizerSpecialToken *sp = &tok->special_tokens[i];
        if (sp->text_bytes == text_bytes && memcmp(sp->text, text, text_bytes) == 0) {
            *id_out = sp->token_id;
            return SPARK_STATUS_OK;
        }
    }
    return SPARK_STATUS_NOT_FOUND;
}

#endif
