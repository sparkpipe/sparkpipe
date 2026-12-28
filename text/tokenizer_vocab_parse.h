#ifndef SPARKPIPE_TOKENIZER_VOCAB_PARSE_H
#define SPARKPIPE_TOKENIZER_VOCAB_PARSE_H

#include "tokenizer_core_tables.h"

typedef struct TokScratchBuf {
    char *heap;
    uint32_t heap_cap;
    char fixed[1024];
} TokScratchBuf;

static char *tok_scratch_ensure_alloc(TokScratchBuf *sb, uint64_t need)
{
    if (need <= sizeof(sb->fixed))
        return sb->fixed;
    if (need > UINT32_MAX)
        return 0;
    if ((uint32_t)need <= sb->heap_cap)
        return sb->heap;
    uint64_t next_cap = sb->heap_cap != 0u ? (uint64_t)sb->heap_cap * 2u : 2048u;
    if (next_cap < need)
        next_cap = need;
    if (next_cap > UINT32_MAX)
        next_cap = need;
    char *grown = (char *)realloc(sb->heap, (size_t)next_cap);
    if (grown == 0)
        return 0;
    sb->heap = grown;
    sb->heap_cap = (uint32_t)next_cap;
    return sb->heap;
}

static void tok_scratch_release(TokScratchBuf *sb)
{
    free(sb->heap);
    sb->heap = 0;
    sb->heap_cap = 0u;
}

static SparkStatus tok_decode_json_scratch_alloc(const SparkJsonDocument *doc,
    int32_t tok_idx, TokScratchBuf *sb, const char **text_out, uint32_t *len_out)
{
    if (!SparkJsonTokenIsType(doc, tok_idx, SPARK_JSON_TOKEN_STRING))
        return SPARK_STATUS_PARSE_ERROR;
    const SparkJsonToken *jt = &doc->tokens[tok_idx];
    if (jt->start < 0 || jt->end < jt->start)
        return SPARK_STATUS_PARSE_ERROR;
    uint32_t cap = (uint32_t)(jt->end - jt->start) + 1u;
    char *dst = tok_scratch_ensure_alloc(sb, cap);
    if (dst == 0)
        return SPARK_STATUS_INTERNAL_ERROR;
    uint32_t dec_len = 0u;
    SparkStatus st = SparkJsonDecodeBytes(doc, tok_idx, dst, cap, &dec_len);
    if (st != SPARK_STATUS_OK)
        return SPARK_STATUS_PARSE_ERROR;
    *text_out = dst;
    *len_out = dec_len;
    return SPARK_STATUS_OK;
}

static int32_t tok_json_next_child(
    const SparkJsonDocument *doc, int32_t parent_idx, int32_t prev_idx)
{
    int32_t idx;
    if (doc == 0 || parent_idx < 0)
        return -1;
    idx = prev_idx + 1;
    while (idx >= 0 && (uint32_t)idx < doc->token_count) {
        if (doc->tokens[idx].parent == parent_idx)
            return idx;
        idx += 1;
    }
    return -1;
}

static uint32_t tok_json_obj_count(const SparkJsonDocument *doc, int32_t obj_idx)
{
    if (!SparkJsonTokenIsType(doc, obj_idx, SPARK_JSON_TOKEN_OBJECT))
        return 0u;
    return doc->tokens[obj_idx].child_count / 2u;
}

static SparkStatus tok_vocab_entry_insert_alloc(SparkTokenizer *tok,
    const SparkJsonDocument *doc, int32_t key_idx, uint32_t entry_idx, TokScratchBuf *sb)
{
    int32_t val_idx = tok_json_next_child(doc, doc->tokens[key_idx].parent, key_idx);
    uint32_t token_id = 0u;
    uint32_t token_len = 0u;
    const char *token_text = 0;
    if (val_idx < 0 || SparkJsonGetUInt32(doc, val_idx, &token_id) != SPARK_STATUS_OK)
        return SPARK_STATUS_PARSE_ERROR;
    if (token_id > SPARK_TOKENIZER_MAX_TOKEN_ID)
        return SPARK_STATUS_PARSE_ERROR;
    SparkStatus st = tok_decode_json_scratch_alloc(doc, key_idx, sb, &token_text, &token_len);
    if (st != SPARK_STATUS_OK)
        return st;
    TokStringTableRef tbl = {
        tok->vocabulary_entries, tok->vocabulary_buckets, tok->vocabulary_bucket_count,
    };
    st = tok_str_table_insert_alloc(
        &tbl, entry_idx, (TokTextSpan){token_text, token_len}, token_id);
    if (st == SPARK_STATUS_OK && token_id > tok->maximum_token_id)
        tok->maximum_token_id = token_id;
    return st;
}

static SparkStatus tok_parse_vocab_alloc(
    SparkTokenizer *tok, const SparkJsonDocument *doc, int32_t vocab_idx)
{
    int32_t key_idx;
    uint32_t entry_idx = 0u;
    if (tok == 0 || !SparkJsonTokenIsType(doc, vocab_idx, SPARK_JSON_TOKEN_OBJECT))
        return SPARK_STATUS_INVALID_ARGUMENT;
    tok->vocabulary_count = tok_json_obj_count(doc, vocab_idx);
    SparkStatus st = tok_str_table_alloc(&tok->vocabulary_entries, &tok->vocabulary_buckets,
        &tok->vocabulary_bucket_count, tok->vocabulary_count);
    if (st != SPARK_STATUS_OK)
        return st;
    TokScratchBuf sb = {0};
    key_idx = tok_json_next_child(doc, vocab_idx, vocab_idx);
    while (key_idx >= 0) {
        int32_t val_idx = tok_json_next_child(doc, vocab_idx, key_idx);
        st = tok_vocab_entry_insert_alloc(tok, doc, key_idx, entry_idx, &sb);
        if (st != SPARK_STATUS_OK) {
            tok_scratch_release(&sb);
            return st;
        }
        entry_idx += 1u;
        key_idx = tok_json_next_child(doc, vocab_idx, val_idx);
    }
    tok_scratch_release(&sb);
    return entry_idx == tok->vocabulary_count ? SPARK_STATUS_OK : SPARK_STATUS_PARSE_ERROR;
}

static uint64_t tok_hash_vocab_entry(uint64_t digest, const SparkTokenizerStringEntry *e)
{
    digest = (digest ^ e->value) * UINT64_C(1099511628211);
    if (e->text == 0)
        return digest;
    for (uint32_t b = 0u; b < e->text_bytes; ++b)
        digest = (digest ^ (uint8_t)e->text[b]) * UINT64_C(1099511628211);
    return digest;
}

static SparkStatus tok_index_rev_entry(
    SparkTokenizer *tok, const SparkTokenizerStringEntry *e)
{
    if (e->text == 0 || e->value > tok->maximum_token_id)
        return SPARK_STATUS_OK;
    if (tok->token_text_by_id[e->value] != 0)
        return SPARK_STATUS_DUPLICATE;
    tok->token_text_by_id[e->value] = e->text;
    tok->token_text_bytes_by_id[e->value] = e->text_bytes;
    return SPARK_STATUS_OK;
}

static uint64_t tok_hash_special_entry(uint64_t digest, const SparkTokenizerSpecialToken *sp)
{
    uint32_t flags = (sp->is_special & 1u) | ((sp->strip_left & 1u) << 1u);
    digest = (digest ^ sp->token_id) * UINT64_C(1099511628211);
    digest = (digest ^ flags) * UINT64_C(1099511628211);
    if (sp->text == 0)
        return digest;
    for (uint32_t b = 0u; b < sp->text_bytes; ++b)
        digest = (digest ^ (uint8_t)sp->text[b]) * UINT64_C(1099511628211);
    return digest;
}

static SparkStatus tok_index_rev_special(
    SparkTokenizer *tok, const SparkTokenizerSpecialToken *sp)
{
    const char *cur;
    if (sp->text == 0 || sp->token_id > tok->maximum_token_id)
        return SPARK_STATUS_OK;
    cur = tok->token_text_by_id[sp->token_id];
    if (cur != 0) {
        if (tok->token_text_bytes_by_id[sp->token_id] == sp->text_bytes &&
            memcmp(cur, sp->text, sp->text_bytes) == 0)
            return SPARK_STATUS_OK;
        return SPARK_STATUS_DUPLICATE;
    }
    tok->token_text_by_id[sp->token_id] = sp->text;
    tok->token_text_bytes_by_id[sp->token_id] = sp->text_bytes;
    return SPARK_STATUS_OK;
}

static SparkStatus tok_build_rev_vocab_alloc(SparkTokenizer *tok)
{
    static uint64_t gen_counter;
    if (tok == 0 || (tok->vocabulary_count == 0u && tok->special_token_count == 0u))
        return SPARK_STATUS_INVALID_ARGUMENT;
    uint64_t slot_count = (uint64_t)tok->maximum_token_id + 1u;
    if (slot_count == 0u || slot_count > SIZE_MAX / sizeof(*tok->token_text_by_id))
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    tok->token_text_by_id = (char **)calloc((size_t)slot_count, sizeof(*tok->token_text_by_id));
    tok->token_text_bytes_by_id =
        (uint32_t *)calloc((size_t)slot_count, sizeof(*tok->token_text_bytes_by_id));
    if (tok->token_text_by_id == 0 || tok->token_text_bytes_by_id == 0)
        return SPARK_STATUS_INTERNAL_ERROR;
    uint64_t digest = UINT64_C(1469598103934665603) ^
        (__atomic_add_fetch(&gen_counter, 1u, __ATOMIC_RELAXED) * UINT64_C(1099511628211));
    for (uint32_t i = 0u; i < tok->vocabulary_count; ++i) {
        SparkTokenizerStringEntry *e = &tok->vocabulary_entries[i];
        digest = tok_hash_vocab_entry(digest, e);
        SparkStatus st = tok_index_rev_entry(tok, e);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    for (uint32_t i = 0u; i < tok->special_token_count; ++i) {
        SparkTokenizerSpecialToken *sp = &tok->special_tokens[i];
        digest = tok_hash_special_entry(digest, sp);
        SparkStatus st = tok_index_rev_special(tok, sp);
        if (st != SPARK_STATUS_OK)
            return st;
    }
#ifdef SPARK_TOK_HAS_CACHE_DIGEST
    tok->cache_digest = digest != 0u ? digest : 1u;
#else
    (void)digest;
#endif
    return SPARK_STATUS_OK;
}

static SparkStatus tok_build_byte_tokens(SparkTokenizer *tok)
{
    if (tok == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    for (uint32_t b = 0u; b < SPARK_TOKENIZER_BYTE_COUNT; ++b) {
        char enc[SPARK_TOKENIZER_INITIAL_BYTE_SYMBOL_BYTES];
        uint32_t id = 0u;
        tok->byte_token_ids[b] = SPARK_TOKENIZER_NO_TOKEN_ID;
        if (tok->model_kind == SPARK_TOKENIZER_BPE_MODEL_KIND_METASPACE) {
            char fb[8];
            uint32_t n = (uint32_t)snprintf(fb, sizeof(fb), "<0x%02X>", b);
            if (tok_find_token_id(tok, fb, n, &id) == SPARK_STATUS_OK)
                tok->byte_token_ids[b] = id;
            continue;
        }
        uint32_t n = tok_append_utf8_cp(enc, tok_byte_to_cp(b));
        if (tok_find_token_id(tok, enc, n, &id) == SPARK_STATUS_OK)
            tok->byte_token_ids[b] = id;
        else if (tok->has_unk_token != 0u)
            tok->byte_token_ids[b] = tok->unk_token_id;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus tok_decode_merge_arr_alloc(const SparkJsonDocument *doc,
    int32_t arr_idx, TokScratchBuf *sb, TokTextSpan *span_out)
{
    if (SparkJsonGetArrayElementCount(doc, arr_idx) != 2u)
        return SPARK_STATUS_PARSE_ERROR;
    int32_t l_idx = SparkJsonGetArrayElement(doc, arr_idx, 0u);
    int32_t r_idx = SparkJsonGetArrayElement(doc, arr_idx, 1u);
    if (!SparkJsonTokenIsType(doc, l_idx, SPARK_JSON_TOKEN_STRING) ||
        !SparkJsonTokenIsType(doc, r_idx, SPARK_JSON_TOKEN_STRING))
        return SPARK_STATUS_PARSE_ERROR;
    const SparkJsonToken *lt = &doc->tokens[l_idx];
    const SparkJsonToken *rt = &doc->tokens[r_idx];
    if (lt->start < 0 || lt->end < lt->start || rt->start < 0 || rt->end < rt->start)
        return SPARK_STATUS_PARSE_ERROR;
    uint64_t l_cap = (uint64_t)(uint32_t)(lt->end - lt->start) + 1u;
    uint64_t r_cap = (uint64_t)(uint32_t)(rt->end - rt->start) + 1u;
    if (l_cap + r_cap > UINT32_MAX)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    char *dst = tok_scratch_ensure_alloc(sb, l_cap + r_cap);
    if (dst == 0)
        return SPARK_STATUS_INTERNAL_ERROR;
    uint32_t l_len = 0u;
    uint32_t r_len = 0u;
    if (SparkJsonDecodeBytes(doc, l_idx, dst, (uint32_t)l_cap, &l_len) != SPARK_STATUS_OK)
        return SPARK_STATUS_PARSE_ERROR;
    dst[l_len] = ' ';
    if (SparkJsonDecodeBytes(doc, r_idx, dst + l_len + 1u, (uint32_t)r_cap, &r_len) !=
        SPARK_STATUS_OK)
        return SPARK_STATUS_PARSE_ERROR;
    *span_out = (TokTextSpan){dst, l_len + 1u + r_len};
    return SPARK_STATUS_OK;
}

static SparkStatus tok_extract_merge_span_alloc(const SparkJsonDocument *doc,
    int32_t m_idx, TokScratchBuf *sb, TokTextSpan *span_out)
{
    if (!SparkJsonTokenIsType(doc, m_idx, SPARK_JSON_TOKEN_STRING))
        return tok_decode_merge_arr_alloc(doc, m_idx, sb, span_out);
    const char *txt = 0;
    uint32_t len = 0u;
    SparkStatus st = tok_decode_json_scratch_alloc(doc, m_idx, sb, &txt, &len);
    if (st != SPARK_STATUS_OK)
        return st;
    if (memchr(txt, ' ', len) == 0)
        return SPARK_STATUS_PARSE_ERROR;
    *span_out = (TokTextSpan){txt, len};
    return SPARK_STATUS_OK;
}

static SparkStatus tok_parse_merges_alloc(
    SparkTokenizer *tok, const SparkJsonDocument *doc, int32_t merges_idx)
{
    uint32_t idx = 0u;
    if (tok == 0 || !SparkJsonTokenIsType(doc, merges_idx, SPARK_JSON_TOKEN_ARRAY))
        return SPARK_STATUS_INVALID_ARGUMENT;
    tok->merge_count = SparkJsonGetArrayElementCount(doc, merges_idx);
    SparkStatus st = tok_str_table_alloc(&tok->merge_entries, &tok->merge_buckets,
        &tok->merge_bucket_count, tok->merge_count);
    if (st != SPARK_STATUS_OK)
        return st;
    TokStringTableRef tbl = {tok->merge_entries, tok->merge_buckets, tok->merge_bucket_count};
    TokScratchBuf sb = {0};
    for (int32_t child = tok_json_next_child(doc, merges_idx, merges_idx);
        child >= 0 && idx < tok->merge_count;
        child = tok_json_next_child(doc, merges_idx, child)) {
        TokTextSpan key = {0, 0u};
        st = tok_extract_merge_span_alloc(doc, child, &sb, &key);
        if (st != SPARK_STATUS_OK) {
            tok_scratch_release(&sb);
            return st;
        }
        st = tok_str_table_insert_alloc(&tbl, idx, key, idx);
        idx += 1u;
        if (st != SPARK_STATUS_OK && st != SPARK_STATUS_DUPLICATE) {
            tok_scratch_release(&sb);
            return st;
        }
    }
    tok_scratch_release(&sb);
    return idx == tok->merge_count ? SPARK_STATUS_OK : SPARK_STATUS_PARSE_ERROR;
}

static SparkStatus tok_register_merge_entry_alloc(
    SparkTokenizer *tok, const SparkTokenizerStringEntry *me, TokScratchBuf *sb)
{
    uint32_t sep = 0u;
    uint32_t l_id = 0u;
    uint32_t r_id = 0u;
    uint32_t m_id = 0u;
    if (me->text == 0)
        return SPARK_STATUS_OK;
    while (sep < me->text_bytes && me->text[sep] != ' ')
        sep += 1u;
    if (sep == 0u || sep >= me->text_bytes)
        return SPARK_STATUS_OK;
    if (tok_find_token_id(tok, me->text, sep, &l_id) != SPARK_STATUS_OK)
        return SPARK_STATUS_OK;
    uint32_t r_bytes = me->text_bytes - sep - 1u;
    if (tok_find_token_id(tok, me->text + sep + 1u, r_bytes, &r_id) != SPARK_STATUS_OK)
        return SPARK_STATUS_OK;
    uint32_t m_bytes = me->text_bytes - 1u;
    char *m_txt = tok_scratch_ensure_alloc(sb, (uint64_t)m_bytes + 1u);
    if (m_txt == 0)
        return SPARK_STATUS_INTERNAL_ERROR;
    memcpy(m_txt, me->text, sep);
    memcpy(m_txt + sep, me->text + sep + 1u, r_bytes);
    m_txt[m_bytes] = '\0';
    if (tok_find_token_id(tok, m_txt, m_bytes, &m_id) != SPARK_STATUS_OK)
        return SPARK_STATUS_OK;
    SparkStatus st = tok_merge_table_insert(tok, l_id, r_id, m_id, me->value);
    return st == SPARK_STATUS_DUPLICATE ? SPARK_STATUS_OK : st;
}

static SparkStatus tok_build_merge_pairs_alloc(SparkTokenizer *tok)
{
    if (tok == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    SparkStatus st = tok_merge_table_alloc(tok, tok->merge_count);
    TokScratchBuf sb = {0};
    for (uint32_t i = 0u; st == SPARK_STATUS_OK && i < tok->merge_count; ++i)
        st = tok_register_merge_entry_alloc(tok, &tok->merge_entries[i], &sb);
    tok_scratch_release(&sb);
    return st;
}

static SparkStatus tok_check_false_member(
    const SparkJsonDocument *doc, int32_t obj_idx, const char *name)
{
    int32_t m = SparkJsonFindObjectMember(doc, obj_idx, name);
    bool val = false;
    if (m < 0)
        return SPARK_STATUS_OK;
    if (SparkJsonGetBoolean(doc, m, &val) != SPARK_STATUS_OK || val)
        return SPARK_STATUS_UNSUPPORTED;
    return SPARK_STATUS_OK;
}

static SparkStatus tok_parse_one_added_alloc(
    SparkTokenizer *tok, const SparkJsonDocument *doc, int32_t obj_idx)
{
    int32_t id_m = SparkJsonFindObjectMember(doc, obj_idx, "id");
    int32_t ct_m = SparkJsonFindObjectMember(doc, obj_idx, "content");
    int32_t sp_m = SparkJsonFindObjectMember(doc, obj_idx, "special");
    int32_t ls_m = SparkJsonFindObjectMember(doc, obj_idx, "lstrip");
    bool is_sp = false;
    bool strip_l = false;
    uint32_t id = 0u;
    uint32_t len = 0u;
    char *content = 0;
    if (sp_m >= 0 && SparkJsonGetBoolean(doc, sp_m, &is_sp) != SPARK_STATUS_OK)
        return SPARK_STATUS_PARSE_ERROR;
    if (id_m < 0 || ct_m < 0)
        return SPARK_STATUS_OK;
    if (ls_m >= 0 && SparkJsonGetBoolean(doc, ls_m, &strip_l) != SPARK_STATUS_OK)
        return SPARK_STATUS_PARSE_ERROR;
    if (tok_check_false_member(doc, obj_idx, "rstrip") != SPARK_STATUS_OK ||
        tok_check_false_member(doc, obj_idx, "single_word") != SPARK_STATUS_OK)
        return SPARK_STATUS_UNSUPPORTED;
    if (SparkJsonGetUInt32(doc, id_m, &id) != SPARK_STATUS_OK || id > SPARK_TOKENIZER_MAX_TOKEN_ID)
        return SPARK_STATUS_PARSE_ERROR;
    if (SparkJsonCopyStringBytes(doc, ct_m, &content, &len) != SPARK_STATUS_OK)
        return SPARK_STATUS_PARSE_ERROR;
    if (len == 0u) {
        free(content);
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    SparkTokenizerSpecialToken *dst = &tok->special_tokens[tok->special_token_count++];
    dst->text = content;
    dst->text_bytes = len;
    dst->token_id = id;
    dst->is_special = is_sp ? 1u : 0u;
    dst->strip_left = strip_l ? 1u : 0u;
    if (id > tok->maximum_token_id)
        tok->maximum_token_id = id;
    return SPARK_STATUS_OK;
}

static SparkStatus tok_parse_added_tokens_alloc(
    SparkTokenizer *tok, const SparkJsonDocument *doc, int32_t arr_idx)
{
    if (arr_idx < 0 || !SparkJsonTokenIsType(doc, arr_idx, SPARK_JSON_TOKEN_ARRAY))
        return SPARK_STATUS_OK;
    uint32_t count = SparkJsonGetArrayElementCount(doc, arr_idx);
    if (count == 0u)
        return SPARK_STATUS_OK;
    size_t elem_cnt = (size_t)count;
    if (elem_cnt > SIZE_MAX / sizeof(*tok->special_tokens))
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    tok->special_tokens =
        (SparkTokenizerSpecialToken *)calloc(elem_cnt, sizeof(*tok->special_tokens));
    if (tok->special_tokens == 0)
        return SPARK_STATUS_INTERNAL_ERROR;
    uint32_t i = 0u;
    for (int32_t obj_idx = tok_json_next_child(doc, arr_idx, arr_idx);
        obj_idx >= 0 && i < count;
        obj_idx = tok_json_next_child(doc, arr_idx, obj_idx), ++i) {
        if (SparkJsonTokenIsType(doc, obj_idx, SPARK_JSON_TOKEN_OBJECT)) {
            SparkStatus st = tok_parse_one_added_alloc(tok, doc, obj_idx);
            if (st != SPARK_STATUS_OK)
                return st;
        }
    }
    return SPARK_STATUS_OK;
}

static uint32_t tok_special_precedes(
    const SparkTokenizerSpecialToken *left, const SparkTokenizerSpecialToken *right)
{
    if (left->text_bytes != right->text_bytes)
        return left->text_bytes > right->text_bytes ? 1u : 0u;
    return left->token_id < right->token_id ? 1u : 0u;
}

static void tok_sort_special_tokens(SparkTokenizer *tok)
{
    if (tok == 0 || tok->special_token_count <= 1u)
        return;
    SparkTokenizerSpecialToken *arr = tok->special_tokens;
    uint32_t n = tok->special_token_count;
    uint32_t gap = 1u;
    while (gap < n / 3u)
        gap = gap * 3u + 1u;
    for (; gap > 0u; gap /= 3u) {
        for (uint32_t i = gap; i < n; ++i) {
            SparkTokenizerSpecialToken cur = arr[i];
            uint32_t j = i;
            while (j >= gap && tok_special_precedes(&cur, &arr[j - gap])) {
                arr[j] = arr[j - gap];
                j -= gap;
            }
            arr[j] = cur;
        }
    }
}

static uint32_t tok_json_find_bool_rec(
    const SparkJsonDocument *doc, int32_t idx, const char *name, bool *out);

static uint32_t tok_json_find_bool_obj(
    const SparkJsonDocument *doc, int32_t idx, const char *name, bool *out)
{
    int32_t m = SparkJsonFindObjectMember(doc, idx, name);
    if (m >= 0 && SparkJsonGetBoolean(doc, m, out) == SPARK_STATUS_OK)
        return 1u;
    int32_t k = tok_json_next_child(doc, idx, idx);
    while (k >= 0) {
        int32_t v = tok_json_next_child(doc, idx, k);
        if (v < 0)
            break;
        if (tok_json_find_bool_rec(doc, v, name, out) != 0u)
            return 1u;
        k = tok_json_next_child(doc, idx, v);
    }
    return 0u;
}

static uint32_t tok_json_find_bool_rec(
    const SparkJsonDocument *doc, int32_t idx, const char *name, bool *out)
{
    if (SparkJsonTokenIsType(doc, idx, SPARK_JSON_TOKEN_OBJECT))
        return tok_json_find_bool_obj(doc, idx, name, out);
    if (!SparkJsonTokenIsType(doc, idx, SPARK_JSON_TOKEN_ARRAY))
        return 0u;
    uint32_t n = SparkJsonGetArrayElementCount(doc, idx);
    for (uint32_t i = 0u; i < n; ++i) {
        if (tok_json_find_bool_rec(doc, SparkJsonGetArrayElement(doc, idx, i), name, out) != 0u)
            return 1u;
    }
    return 0u;
}

#endif
