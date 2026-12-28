#ifndef SPARKPIPE_TOKENIZER_BPE_H
#define SPARKPIPE_TOKENIZER_BPE_H

#include "tokenizer_compiled_io.h"

typedef struct TokSpecialHit {
	uint32_t token_id, matched_bytes;
	uint32_t strip_left;
} TokSpecialHit;

typedef struct TokIdSpan {
    uint32_t *ids;
    uint32_t cap;
    uint32_t count;
    uint32_t invalid;
} TokIdSpan;

static SparkStatus tok_emit_token(SparkTokenizerEncoding *enc, uint32_t token_id)
{
    if (enc == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (enc->token_count < enc->token_capacity)
        enc->token_ids[enc->token_count++] = token_id;
    else
        enc->overflow_token_count += 1u;
    return SPARK_STATUS_OK;
}

static uint32_t tok_find_special_at(
    const SparkTokenizer *tok, TokTextSpan rem, uint32_t match_special, TokSpecialHit *hit)
{
    uint32_t i;
    if (tok == 0 || rem.text == 0 || hit == 0)
        return 0u;
    for (i = 0u; i < tok->special_token_count; ++i) {
        const SparkTokenizerSpecialToken *sp = &tok->special_tokens[i];
        int32_t allowed = (sp->is_special == 0u || match_special != 0u) ? 1 : 0;
        if (allowed != 0 && sp->text_bytes <= rem.bytes &&
            memcmp(rem.text, sp->text, sp->text_bytes) == 0) {
            hit->token_id = sp->token_id;
            hit->matched_bytes = sp->text_bytes;
            hit->strip_left = sp->strip_left;
            return 1u;
        }
    }
    return 0u;
}

static uint32_t tok_is_whitespace(uint32_t v)
{
    static const uint32_t singles[7] = {
        0x20u, 0x85u, 0xA0u, 0x1680u, 0x2028u, 0x2029u, 0x202Fu,
    };
    uint32_t i;
    if ((v >= 0x09u && v <= 0x0Du) || (v >= 0x2000u && v <= 0x200Au))
        return 1u;
    if (v == 0x205Fu || v == 0x3000u)
        return 1u;
    for (i = 0u; i < 7u; ++i) {
        if (v == singles[i])
            return 1u;
    }
    return 0u;
}

static uint32_t tok_strip_left_start(const char *text, uint32_t floor_pos, uint32_t pos)
{
    while (pos > floor_pos) {
        uint32_t start = pos - 1u;
        uint32_t cur;
        uint32_t cp = 0u;
        while (start > floor_pos && ((uint8_t)text[start] & 0xC0u) == 0x80u)
            start -= 1u;
        cur = start;
        if (tok_read_utf8_cp(text, pos, &cur, &cp) == 0u || cur != pos)
            break;
        if (!tok_is_whitespace(cp))
            break;
        pos = start;
    }
    return pos;
}

static int32_t tok_cmp_merge_cand(
    const SparkTokenizerMergeCandidate *l, const SparkTokenizerMergeCandidate *r)
{
    if (l->rank != r->rank)
        return l->rank < r->rank ? -1 : 1;
    if (l->left_symbol_index != r->left_symbol_index)
        return l->left_symbol_index < r->left_symbol_index ? -1 : 1;
    return 0;
}

static void tok_heap_swap(SparkTokenizerMergeCandidate *l, SparkTokenizerMergeCandidate *r)
{
    SparkTokenizerMergeCandidate tmp = *l;
    *l = *r;
    *r = tmp;
}

static SparkStatus tok_heap_push(
    SparkTokenizerWorkspace *ws, const SparkTokenizerMergeCandidate *cand)
{
    uint32_t idx;
    if (ws == 0 || cand == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (ws->merge_heap_count >= ws->heap_capacity)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    idx = ws->merge_heap_count++;
    ws->merge_heap[idx] = *cand;
    while (idx > 0u) {
        uint32_t p = (idx - 1u) / 2u;
        if (tok_cmp_merge_cand(&ws->merge_heap[idx], &ws->merge_heap[p]) >= 0)
            break;
        tok_heap_swap(&ws->merge_heap[idx], &ws->merge_heap[p]);
        idx = p;
    }
    return SPARK_STATUS_OK;
}

static uint32_t tok_heap_pop(
    SparkTokenizerWorkspace *ws, SparkTokenizerMergeCandidate *cand_out)
{
    uint32_t idx = 0u;
    if (ws == 0 || cand_out == 0 || ws->merge_heap_count == 0u)
        return 0u;
    *cand_out = ws->merge_heap[0u];
    ws->merge_heap_count -= 1u;
    if (ws->merge_heap_count == 0u)
        return 1u;
    ws->merge_heap[0u] = ws->merge_heap[ws->merge_heap_count];
    for (;;) {
        uint32_t l = idx * 2u + 1u;
        uint32_t r = l + 1u;
        uint32_t best = l;
        if (l >= ws->merge_heap_count)
            break;
        if (r < ws->merge_heap_count &&
            tok_cmp_merge_cand(&ws->merge_heap[r], &ws->merge_heap[l]) < 0)
            best = r;
        if (tok_cmp_merge_cand(&ws->merge_heap[idx], &ws->merge_heap[best]) <= 0)
            break;
        tok_heap_swap(&ws->merge_heap[idx], &ws->merge_heap[best]);
        idx = best;
    }
    return 1u;
}

static int32_t tok_can_lookup_rev_pair(
    const SparkTokenizer *tok, uint32_t l_id, uint32_t r_id)
{
    if (tok == 0 || tok->token_text_by_id == 0 || tok->token_text_bytes_by_id == 0)
        return 0;
    if (l_id > tok->maximum_token_id || r_id > tok->maximum_token_id)
        return 0;
    return (tok->token_text_by_id[l_id] != 0 && tok->token_text_by_id[r_id] != 0) ? 1 : 0;
}

static SparkStatus tok_find_rank_merge_alloc(
    const SparkTokenizer *tok, uint32_t l_id, uint32_t r_id, uint32_t *merged_out)
{
    char inline_key[SPARK_TOKENIZER_MAX_MERGE_KEY_INLINE_BYTES];
    char *key = inline_key;
    uint32_t l_b;
    uint32_t r_b;
    uint32_t m_id = 0u;
    SparkStatus st;
    if (merged_out == 0 || !tok_can_lookup_rev_pair(tok, l_id, r_id))
        return SPARK_STATUS_NOT_FOUND;
    l_b = tok->token_text_bytes_by_id[l_id];
    r_b = tok->token_text_bytes_by_id[r_id];
    if ((uint64_t)l_b + (uint64_t)r_b > UINT32_MAX)
        return SPARK_STATUS_NOT_FOUND;
    if ((uint64_t)l_b + (uint64_t)r_b > sizeof(inline_key)) {
        key = (char *)malloc((size_t)l_b + (size_t)r_b);
        if (key == 0)
            return SPARK_STATUS_INTERNAL_ERROR;
    }
    memcpy(key, tok->token_text_by_id[l_id], l_b);
    memcpy(key + l_b, tok->token_text_by_id[r_id], r_b);
    st = tok_find_token_id(tok, key, l_b + r_b, &m_id);
    if (key != inline_key)
        free(key);
    if (st != SPARK_STATUS_OK)
        return SPARK_STATUS_NOT_FOUND;
    *merged_out = m_id;
    return SPARK_STATUS_OK;
}

static SparkStatus tok_push_pair_cand(
    const SparkTokenizer *tok, SparkTokenizerWorkspace *ws, uint32_t l_idx)
{
    uint32_t r_idx;
    SparkTokenizerMergeCandidate cand;
    if (l_idx == SPARK_TOKENIZER_SYMBOL_NONE)
        return SPARK_STATUS_OK;
    r_idx = ws->next_symbol_indices[l_idx];
    if (r_idx == SPARK_TOKENIZER_SYMBOL_NONE)
        return SPARK_STATUS_OK;
    if (tok->rank_ordered_merges != 0u) {
        uint32_t m_id = 0u;
        SparkStatus st = tok_find_rank_merge_alloc(
            tok, ws->symbol_token_ids[l_idx], ws->symbol_token_ids[r_idx], &m_id);
        if (st == SPARK_STATUS_NOT_FOUND)
            return SPARK_STATUS_OK;
        if (st != SPARK_STATUS_OK)
            return st;
        cand = (SparkTokenizerMergeCandidate){
            m_id, l_idx, ws->symbol_generations[l_idx], ws->symbol_generations[r_idx],
        };
        return tok_heap_push(ws, &cand);
    }
    {
        SparkTokenizerFastMergePair *mp = tok_merge_table_find(
            tok, ws->symbol_token_ids[l_idx], ws->symbol_token_ids[r_idx]);
        if (mp == 0)
            return SPARK_STATUS_OK;
        cand = (SparkTokenizerMergeCandidate){
            mp->rank, l_idx, ws->symbol_generations[l_idx], ws->symbol_generations[r_idx],
        };
        return tok_heap_push(ws, &cand);
    }
}

static uint64_t tok_piece_hash(const char *text, uint32_t bytes)
{
    uint64_t h = UINT64_C(1469598103934665603);
    uint32_t i;
    for (i = 0u; i < bytes; ++i) {
        h ^= (uint8_t)text[i];
        h *= UINT64_C(1099511628211);
    }
    return h == SPARK_TOKENIZER_PIECE_CACHE_EMPTY_HASH ? 1u : h;
}

static SparkTokenizerPieceCacheEntry *tok_piece_cache_lookup(
    SparkTokenizerWorkspace *ws, const char *text, uint32_t bytes, uint64_t hash)
{
    uint32_t mask = ws->piece_cache_slot_count - 1u;
    uint32_t slot = (uint32_t)(hash & mask);
    uint32_t probes = 0u;
    while (probes < ws->piece_cache_slot_count) {
        SparkTokenizerPieceCacheEntry *e = &ws->piece_cache_entries[slot];
        if (e->hash == SPARK_TOKENIZER_PIECE_CACHE_EMPTY_HASH)
            return e;
        if (e->hash == hash && e->piece_bytes == bytes && memcmp(e->piece, text, bytes) == 0)
            return e;
        slot = (slot + 1u) & mask;
        probes += 1u;
    }
    return 0;
}

static int32_t tok_resolve_cand_merge(
    const SparkTokenizer *tok, const SparkTokenizerWorkspace *ws,
    uint32_t sym_count, const SparkTokenizerMergeCandidate *cand, uint32_t *merged_out)
{
    uint32_t l = cand->left_symbol_index;
    uint32_t r;
    if (l >= sym_count || ws->symbol_generations[l] != cand->left_generation)
        return 0;
    r = ws->next_symbol_indices[l];
    if (r == SPARK_TOKENIZER_SYMBOL_NONE || ws->symbol_generations[r] != cand->right_generation)
        return 0;
    if (tok->rank_ordered_merges != 0u) {
        uint32_t m_id = 0u;
        if (tok_find_rank_merge_alloc(
            tok, ws->symbol_token_ids[l], ws->symbol_token_ids[r], &m_id) != SPARK_STATUS_OK)
            return 0;
        if (m_id != cand->rank)
            return 0;
        *merged_out = m_id;
        return 1;
    }
    {
        SparkTokenizerFastMergePair *mp = tok_merge_table_find(
            tok, ws->symbol_token_ids[l], ws->symbol_token_ids[r]);
        if (mp == 0 || mp->rank != cand->rank)
            return 0;
        *merged_out = mp->merged_token_id;
        return 1;
    }
}

static SparkStatus tok_apply_sym_merge(
    const SparkTokenizer *tok, SparkTokenizerWorkspace *ws, uint32_t l, uint32_t m_id)
{
    uint32_t r = ws->next_symbol_indices[l];
    uint32_t next_idx = ws->next_symbol_indices[r];
    SparkStatus st;
    ws->symbol_token_ids[l] = m_id;
    ws->next_symbol_indices[l] = next_idx;
    if (next_idx != SPARK_TOKENIZER_SYMBOL_NONE)
        ws->previous_symbol_indices[next_idx] = l;
    ws->symbol_generations[l] += 1u;
    ws->symbol_generations[r] += 1u;
    st = tok_push_pair_cand(tok, ws, ws->previous_symbol_indices[l]);
    if (st == SPARK_STATUS_OK)
        st = tok_push_pair_cand(tok, ws, l);
    return st;
}

static SparkStatus tok_merge_symbols(
    const SparkTokenizer *tok, SparkTokenizerWorkspace *ws, uint32_t sym_count, TokIdSpan *out)
{
    uint32_t i;
    uint32_t live = sym_count;
    uint32_t emitted = 0u;
    SparkStatus st;
    for (i = 0u; i + 1u < sym_count; ++i) {
        st = tok_push_pair_cand(tok, ws, i);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    while (live > 1u) {
        SparkTokenizerMergeCandidate cand;
        uint32_t m_id = 0u;
        if (!tok_heap_pop(ws, &cand))
            break;
        if (!tok_resolve_cand_merge(tok, ws, sym_count, &cand, &m_id))
            continue;
        live -= 1u;
        st = tok_apply_sym_merge(tok, ws, cand.left_symbol_index, m_id);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    for (i = 0u; i != SPARK_TOKENIZER_SYMBOL_NONE; i = ws->next_symbol_indices[i]) {
        if (emitted >= out->cap)
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        out->ids[emitted++] = ws->symbol_token_ids[i];
    }
    out->count = emitted;
    return SPARK_STATUS_OK;
}

static void tok_init_sym_links(SparkTokenizerWorkspace *ws, uint32_t sym_count)
{
    uint32_t i;
    for (i = 0u; i < sym_count; ++i) {
        ws->previous_symbol_indices[i] = i == 0u ? SPARK_TOKENIZER_SYMBOL_NONE : i - 1u;
        ws->next_symbol_indices[i] = i + 1u < sym_count ? i + 1u : SPARK_TOKENIZER_SYMBOL_NONE;
        ws->symbol_generations[i] = 1u;
    }
}

static void tok_hash_byte_glyph(TokTextSpan piece, uint32_t *hash_out, uint64_t *bytes_out)
{
    uint32_t h = 2166136261u;
    uint64_t total = 0u;
    uint32_t i;
    for (i = 0u; i < piece.bytes; ++i) {
        char u8[4];
        uint32_t n = tok_append_utf8_cp(u8, tok_byte_to_cp((uint8_t)piece.text[i]));
        uint32_t k;
        for (k = 0u; k < n; ++k) {
            h ^= (uint8_t)u8[k];
            h *= 16777619u;
        }
        total += n;
    }
    *hash_out = h;
    *bytes_out = total;
}

static int32_t tok_eq_byte_glyph(TokTextSpan piece, const char *cand, uint32_t cand_bytes)
{
    uint32_t off = 0u;
    uint32_t i;
    if (cand == 0)
        return 0;
    for (i = 0u; i < piece.bytes; ++i) {
        char u8[4];
        uint32_t n = tok_append_utf8_cp(u8, tok_byte_to_cp((uint8_t)piece.text[i]));
        if (cand_bytes - off < n || memcmp(cand + off, u8, n) != 0)
            return 0;
        off += n;
    }
    return off == cand_bytes ? 1 : 0;
}

static int32_t tok_find_vocab_glyph(
    const SparkTokenizer *tok, TokTextSpan piece, uint32_t hash, uint32_t gbytes, uint32_t *id_out)
{
    uint32_t idx;
    if (tok->vocabulary_entries == 0 || tok->vocabulary_buckets == 0 ||
        tok->vocabulary_bucket_count == 0u)
        return 0;
    idx = tok->vocabulary_buckets[hash & (tok->vocabulary_bucket_count - 1u)];
    while (idx != SPARK_TOKENIZER_EMPTY_BUCKET) {
        const SparkTokenizerStringEntry *e = &tok->vocabulary_entries[idx];
        if (e->text_bytes == gbytes && tok_eq_byte_glyph(piece, e->text, gbytes)) {
            *id_out = e->value;
            return 1;
        }
        idx = e->next_index;
    }
    return 0;
}

static int32_t tok_find_piece_glyph_id(
    const SparkTokenizer *tok, TokTextSpan piece, uint32_t *id_out)
{
    uint32_t hash = 0u;
    uint64_t gbytes64 = 0u;
    uint32_t gbytes;
    uint32_t i;
    if (!tok_valid_handle(tok))
        return 0;
    tok_hash_byte_glyph(piece, &hash, &gbytes64);
    if (gbytes64 > UINT32_MAX)
        return 0;
    gbytes = (uint32_t)gbytes64;
    if (tok_find_vocab_glyph(tok, piece, hash, gbytes, id_out))
        return 1;
    for (i = 0u; i < tok->special_token_count; ++i) {
        const SparkTokenizerSpecialToken *sp = &tok->special_tokens[i];
        if (sp->text_bytes == gbytes && tok_eq_byte_glyph(piece, sp->text, gbytes)) {
            *id_out = sp->token_id;
            return 1;
        }
    }
    return 0;
}

static SparkStatus tok_encode_piece_uncached(
    const SparkTokenizer *tok, TokTextSpan piece, SparkTokenizerWorkspace *ws, TokIdSpan *out)
{
    uint32_t i;
    uint32_t sym_count = 0u;
    out->count = 0u;
    out->invalid = 0u;
    if (piece.bytes == 0u)
        return SPARK_STATUS_OK;
    if (tok->ignore_merges != 0u) {
        uint32_t whole_id = 0u;
        if (tok_find_piece_glyph_id(tok, piece, &whole_id)) {
            if (out->cap == 0u)
                return SPARK_STATUS_CAPACITY_EXCEEDED;
            out->ids[0u] = whole_id;
            out->count = 1u;
            return SPARK_STATUS_OK;
        }
    }
    if (piece.bytes > ws->maximum_symbol_count)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    ws->merge_heap_count = 0u;
    for (i = 0u; i < piece.bytes; ++i) {
        uint32_t tid = tok->byte_token_ids[(uint8_t)piece.text[i]];
        if (tid != SPARK_TOKENIZER_NO_TOKEN_ID)
            ws->symbol_token_ids[sym_count++] = tid;
    }
    tok_init_sym_links(ws, sym_count);
    if (sym_count == 0u)
        return SPARK_STATUS_OK;
    return tok_merge_symbols(tok, ws, sym_count, out);
}

static SparkStatus tok_emit_id_list(
    SparkTokenizerEncoding *enc, const uint32_t *ids, uint32_t count)
{
    uint32_t i;
    SparkStatus st = SPARK_STATUS_OK;
    for (i = 0u; st == SPARK_STATUS_OK && i < count; ++i)
        st = tok_emit_token(enc, ids[i]);
    return st;
}

static int32_t tok_piece_cacheable(
    uint32_t bytes, uint32_t flags, const SparkTokenizerWorkspace *ws)
{
    if (bytes > SPARK_TOKENIZER_PIECE_CACHE_INLINE_BYTES)
        return 0;
    if ((flags & SPARK_TOKENIZER_ENCODE_FLAG_DISABLE_PIECE_CACHE) != 0u)
        return 0;
    return (ws->piece_cache_entries != 0 && ws->piece_cache_token_pool != 0) ? 1 : 0;
}

static SparkStatus tok_encode_byte_piece(
    const SparkTokenizer *tok, TokTextSpan piece, uint32_t flags,
    SparkTokenizerWorkspace *ws, SparkTokenizerEncoding *enc)
{
    TokIdSpan out = {ws->symbol_token_ids, ws->maximum_symbol_count, 0u, 0u};
    SparkTokenizerPieceCacheEntry *e = 0;
    uint64_t h = 0u;
    SparkStatus st;
    if (piece.bytes == 0u)
        return SPARK_STATUS_OK;
    if (tok_piece_cacheable(piece.bytes, flags, ws)) {
        h = tok_piece_hash(piece.text, piece.bytes);
        e = tok_piece_cache_lookup(ws, piece.text, piece.bytes, h);
        if (e != 0 && e->hash != SPARK_TOKENIZER_PIECE_CACHE_EMPTY_HASH)
            return tok_emit_id_list(enc, &ws->piece_cache_token_pool[e->token_offset],
                e->token_count);
    }
    st = tok_encode_piece_uncached(tok, piece, ws, &out);
    if (out.invalid != 0u)
        enc->invalid_segment_count += 1u;
    if (st != SPARK_STATUS_OK)
        return st;
    st = tok_emit_id_list(enc, ws->symbol_token_ids, out.count);
    if (st == SPARK_STATUS_OK && e != 0 &&
        out.count <= ws->piece_cache_token_capacity - ws->piece_cache_token_used) {
        uint32_t start = ws->piece_cache_token_used;
        memcpy(&ws->piece_cache_token_pool[start],
            ws->symbol_token_ids, (size_t)out.count * sizeof(uint32_t));
        e->hash = h;
        e->piece_bytes = piece.bytes;
        e->token_offset = start;
        e->token_count = out.count;
        memcpy(e->piece, piece.text, piece.bytes);
        ws->piece_cache_token_used = start + out.count;
    }
    return st;
}

#endif
