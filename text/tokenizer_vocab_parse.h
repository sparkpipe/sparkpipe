#ifndef SPARKPIPE_TOKENIZER_VOCAB_PARSE_H
#define SPARKPIPE_TOKENIZER_VOCAB_PARSE_H

#include "tokenizer_core_tables.h"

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

static SparkStatus tok_vocab_entry_insert_alloc(
    SparkTokenizer *tok, const SparkJsonDocument *doc,
    int32_t key_idx, int32_t val_idx, uint32_t entry_idx)
{
    uint32_t token_id = 0u;
    char *token_text = 0;
    TokStringTableRef tbl;
    SparkStatus st;
    if (val_idx < 0 || SparkJsonGetUInt32(doc, val_idx, &token_id) != SPARK_STATUS_OK)
        return SPARK_STATUS_PARSE_ERROR;
    if (token_id > SPARK_TOKENIZER_MAX_TOKEN_ID ||
        SparkJsonCopyString(doc, key_idx, &token_text) != SPARK_STATUS_OK)
        return SPARK_STATUS_PARSE_ERROR;
    tbl = (TokStringTableRef){
        tok->vocabulary_entries, tok->vocabulary_buckets, tok->vocabulary_bucket_count,
    };
    st = tok_str_table_insert_alloc(
        &tbl, entry_idx, (TokTextSpan){token_text, (uint32_t)strlen(token_text)}, token_id);
    free(token_text);
    if (st == SPARK_STATUS_OK && token_id > tok->maximum_token_id)
        tok->maximum_token_id = token_id;
    return st;
}

static SparkStatus tok_parse_vocab_alloc(
    SparkTokenizer *tok, const SparkJsonDocument *doc, int32_t vocab_idx)
{
    int32_t key_idx;
    uint32_t entry_idx = 0u;
    SparkStatus st;
    if (tok == 0 || !SparkJsonTokenIsType(doc, vocab_idx, SPARK_JSON_TOKEN_OBJECT))
        return SPARK_STATUS_INVALID_ARGUMENT;
    tok->vocabulary_count = tok_json_obj_count(doc, vocab_idx);
    st = tok_str_table_alloc(&tok->vocabulary_entries, &tok->vocabulary_buckets,
        &tok->vocabulary_bucket_count, tok->vocabulary_count);
    if (st != SPARK_STATUS_OK)
        return st;
    key_idx = tok_json_next_child(doc, vocab_idx, vocab_idx);
    while (key_idx >= 0) {
        int32_t val_idx = tok_json_next_child(doc, vocab_idx, key_idx);
        st = tok_vocab_entry_insert_alloc(tok, doc, key_idx, val_idx, entry_idx);
        if (st != SPARK_STATUS_OK)
            return st;
        entry_idx += 1u;
        key_idx = tok_json_next_child(doc, vocab_idx, val_idx);
    }
    return entry_idx == tok->vocabulary_count ? SPARK_STATUS_OK : SPARK_STATUS_PARSE_ERROR;
}

static SparkStatus tok_build_rev_vocab_alloc(SparkTokenizer *tok)
{
    static uint64_t gen_counter;
    uint32_t i;
    uint64_t digest;
    if (tok == 0 || tok->vocabulary_count == 0u)
        return SPARK_STATUS_INVALID_ARGUMENT;
    tok->token_text_by_id =
        (char **)calloc((uint64_t)tok->maximum_token_id + 1u, sizeof(*tok->token_text_by_id));
    tok->token_text_bytes_by_id = (uint32_t *)calloc(
        (uint64_t)tok->maximum_token_id + 1u, sizeof(*tok->token_text_bytes_by_id));
    if (tok->token_text_by_id == 0 || tok->token_text_bytes_by_id == 0)
        return SPARK_STATUS_INTERNAL_ERROR;
    digest = UINT64_C(1469598103934665603) ^
        (__atomic_add_fetch(&gen_counter, 1u, __ATOMIC_RELAXED) * UINT64_C(1099511628211));
    for (i = 0u; i < tok->vocabulary_count; ++i) {
        SparkTokenizerStringEntry *e = &tok->vocabulary_entries[i];
        uint32_t b;
        digest = (digest ^ e->value) * UINT64_C(1099511628211);
        for (b = 0u; e->text != 0 && b < e->text_bytes; ++b)
            digest = (digest ^ (uint8_t)e->text[b]) * UINT64_C(1099511628211);
        if (e->text != 0 && e->value <= tok->maximum_token_id) {
            tok->token_text_by_id[e->value] = e->text;
            tok->token_text_bytes_by_id[e->value] = e->text_bytes;
        }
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
    uint32_t b;
    if (tok == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    for (b = 0u; b < SPARK_TOKENIZER_BYTE_COUNT; ++b) {
        char enc[SPARK_TOKENIZER_INITIAL_BYTE_SYMBOL_BYTES];
        uint32_t n;
        uint32_t id = 0u;
        tok->byte_token_ids[b] = SPARK_TOKENIZER_NO_TOKEN_ID;
        if (tok->model_kind == SPARK_TOKENIZER_BPE_MODEL_KIND_METASPACE) {
            char fb[8];
            n = (uint32_t)snprintf(fb, sizeof(fb), "<0x%02X>", b);
            if (tok_find_token_id(tok, fb, n, &id) == SPARK_STATUS_OK)
                tok->byte_token_ids[b] = id;
            continue;
        }
        n = tok_append_utf8_cp(enc, tok_byte_to_cp(b));
        if (tok_find_token_id(tok, enc, n, &id) == SPARK_STATUS_OK)
            tok->byte_token_ids[b] = id;
        else if (tok->has_unk_token != 0u)
            tok->byte_token_ids[b] = tok->unk_token_id;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus tok_make_merge_key_alloc(
    TokTextSpan left, TokTextSpan right, char **key_out, uint32_t *bytes_out)
{
    char *key;
    uint64_t total;
    if (key_out == 0 || bytes_out == 0 || left.text == 0 || right.text == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    *key_out = 0;
    *bytes_out = 0u;
    total = (uint64_t)left.bytes + 1u + right.bytes;
    if (total > UINT32_MAX)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    key = (char *)malloc((size_t)total + 1u);
    if (key == 0)
        return SPARK_STATUS_INTERNAL_ERROR;
    memcpy(key, left.text, left.bytes);
    key[left.bytes] = ' ';
    memcpy(key + left.bytes + 1u, right.text, right.bytes);
    key[total] = '\0';
    *key_out = key;
    *bytes_out = (uint32_t)total;
    return SPARK_STATUS_OK;
}

static SparkStatus tok_parse_merge_str_alloc(
    const char *text, uint32_t bytes, char **key_out, uint32_t *bytes_out)
{
    uint32_t i;
    if (text == 0 || key_out == 0 || bytes_out == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    for (i = 0u; i < bytes; ++i) {
        if (text[i] == ' ') {
            TokTextSpan l = {text, i};
            TokTextSpan r = {text + i + 1u, bytes - i - 1u};
            return tok_make_merge_key_alloc(l, r, key_out, bytes_out);
        }
    }
    return SPARK_STATUS_PARSE_ERROR;
}

static SparkStatus tok_parse_merge_arr_alloc(
    const SparkJsonDocument *doc, int32_t arr_idx, char **key_out, uint32_t *bytes_out)
{
    int32_t l_idx;
    int32_t r_idx;
    char *l_txt = 0;
    char *r_txt = 0;
    SparkStatus st;
    if (SparkJsonGetArrayElementCount(doc, arr_idx) != 2u)
        return SPARK_STATUS_PARSE_ERROR;
    l_idx = SparkJsonGetArrayElement(doc, arr_idx, 0u);
    r_idx = SparkJsonGetArrayElement(doc, arr_idx, 1u);
    if (SparkJsonCopyString(doc, l_idx, &l_txt) != SPARK_STATUS_OK)
        return SPARK_STATUS_PARSE_ERROR;
    if (SparkJsonCopyString(doc, r_idx, &r_txt) != SPARK_STATUS_OK) {
        free(l_txt);
        return SPARK_STATUS_PARSE_ERROR;
    }
    st = tok_make_merge_key_alloc(
        (TokTextSpan){l_txt, (uint32_t)strlen(l_txt)},
        (TokTextSpan){r_txt, (uint32_t)strlen(r_txt)},
        key_out, bytes_out);
    free(l_txt);
    free(r_txt);
    return st;
}

static SparkStatus tok_extract_one_merge_alloc(
    const SparkJsonDocument *doc, int32_t m_idx, char **key_out, uint32_t *bytes_out)
{
    char *m_txt = 0;
    SparkStatus st;
    if (!SparkJsonTokenIsType(doc, m_idx, SPARK_JSON_TOKEN_STRING))
        return tok_parse_merge_arr_alloc(doc, m_idx, key_out, bytes_out);
    if (SparkJsonCopyString(doc, m_idx, &m_txt) != SPARK_STATUS_OK)
        return SPARK_STATUS_PARSE_ERROR;
    st = tok_parse_merge_str_alloc(m_txt, (uint32_t)strlen(m_txt), key_out, bytes_out);
    free(m_txt);
    return st;
}

static SparkStatus tok_parse_merges_alloc(
    SparkTokenizer *tok, const SparkJsonDocument *doc, int32_t merges_idx)
{
    uint32_t idx = 0u;
    int32_t child;
    TokStringTableRef tbl;
    SparkStatus st;
    if (tok == 0 || !SparkJsonTokenIsType(doc, merges_idx, SPARK_JSON_TOKEN_ARRAY))
        return SPARK_STATUS_INVALID_ARGUMENT;
    tok->merge_count = SparkJsonGetArrayElementCount(doc, merges_idx);
    st = tok_str_table_alloc(&tok->merge_entries, &tok->merge_buckets,
        &tok->merge_bucket_count, tok->merge_count);
    if (st != SPARK_STATUS_OK)
        return st;
    tbl = (TokStringTableRef){tok->merge_entries, tok->merge_buckets, tok->merge_bucket_count};
    for (child = tok_json_next_child(doc, merges_idx, merges_idx);
        child >= 0 && idx < tok->merge_count;
        child = tok_json_next_child(doc, merges_idx, child)) {
        char *key = 0;
        uint32_t key_b = 0u;
        st = tok_extract_one_merge_alloc(doc, child, &key, &key_b);
        if (st != SPARK_STATUS_OK)
            return st;
        st = tok_str_table_insert_alloc(&tbl, idx, (TokTextSpan){key, key_b}, idx);
        free(key);
        idx += 1u;
        if (st != SPARK_STATUS_OK && st != SPARK_STATUS_DUPLICATE)
            return st;
    }
    return idx == tok->merge_count ? SPARK_STATUS_OK : SPARK_STATUS_PARSE_ERROR;
}

static SparkStatus tok_register_merge_key_alloc(
    SparkTokenizer *tok, const SparkTokenizerStringEntry *me)
{
    uint32_t sep = 0u;
    uint32_t l_id = 0u;
    uint32_t r_id = 0u;
    uint32_t m_id = 0u;
    uint32_t m_bytes;
    char *m_txt;
    SparkStatus st;
    if (me->text == 0)
        return SPARK_STATUS_OK;
    while (sep < me->text_bytes && me->text[sep] != ' ')
        sep += 1u;
    if (sep == 0u || sep >= me->text_bytes)
        return SPARK_STATUS_OK;
    if (tok_find_token_id(tok, me->text, sep, &l_id) != SPARK_STATUS_OK)
        return SPARK_STATUS_OK;
    if (tok_find_token_id(tok, me->text + sep + 1u, me->text_bytes - sep - 1u, &r_id) !=
        SPARK_STATUS_OK)
        return SPARK_STATUS_OK;
    m_bytes = me->text_bytes - 1u;
    m_txt = (char *)malloc((size_t)m_bytes + 1u);
    if (m_txt == 0)
        return SPARK_STATUS_INTERNAL_ERROR;
    memcpy(m_txt, me->text, sep);
    memcpy(m_txt + sep, me->text + sep + 1u, me->text_bytes - sep - 1u);
    m_txt[m_bytes] = '\0';
    st = tok_find_token_id(tok, m_txt, m_bytes, &m_id);
    free(m_txt);
    if (st != SPARK_STATUS_OK)
        return SPARK_STATUS_OK;
    st = tok_merge_table_insert(tok, l_id, r_id, m_id, me->value);
    return st == SPARK_STATUS_DUPLICATE ? SPARK_STATUS_OK : st;
}

static SparkStatus tok_build_merge_pairs_alloc(SparkTokenizer *tok)
{
    uint32_t i;
    SparkStatus st;
    if (tok == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    st = tok_merge_table_alloc(tok, tok->merge_count);
    for (i = 0u; st == SPARK_STATUS_OK && i < tok->merge_count; ++i)
        st = tok_register_merge_key_alloc(tok, &tok->merge_entries[i]);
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
    uint32_t len;
    char *content = 0;
    SparkTokenizerSpecialToken *dst;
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
    if (SparkJsonCopyString(doc, ct_m, &content) != SPARK_STATUS_OK)
        return SPARK_STATUS_PARSE_ERROR;
    len = (uint32_t)strlen(content);
    if (len == 0u) {
        free(content);
        return SPARK_STATUS_SCHEMA_ERROR;
    }
    dst = &tok->special_tokens[tok->special_token_count++];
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
    uint32_t count;
    uint32_t i = 0u;
    int32_t obj_idx;
    if (arr_idx < 0 || !SparkJsonTokenIsType(doc, arr_idx, SPARK_JSON_TOKEN_ARRAY))
        return SPARK_STATUS_OK;
    count = SparkJsonGetArrayElementCount(doc, arr_idx);
    tok->special_tokens =
        (SparkTokenizerSpecialToken *)calloc(count, sizeof(*tok->special_tokens));
    if (count != 0u && tok->special_tokens == 0)
        return SPARK_STATUS_INTERNAL_ERROR;
    for (obj_idx = tok_json_next_child(doc, arr_idx, arr_idx);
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

static int32_t tok_cmp_special_desc(const void *left, const void *right)
{
    const SparkTokenizerSpecialToken *l = (const SparkTokenizerSpecialToken *)left;
    const SparkTokenizerSpecialToken *r = (const SparkTokenizerSpecialToken *)right;
    if (l->text_bytes != r->text_bytes)
        return l->text_bytes > r->text_bytes ? -1 : 1;
    if (l->token_id == r->token_id)
        return 0;
    return l->token_id < r->token_id ? -1 : 1;
}

static void tok_sort_special_tokens(SparkTokenizer *tok)
{
    if (tok == 0 || tok->special_token_count <= 1u)
        return;
    qsort(tok->special_tokens, tok->special_token_count,
        sizeof(*tok->special_tokens), tok_cmp_special_desc);
}

static uint32_t tok_json_find_bool_rec(
    const SparkJsonDocument *doc, int32_t idx, const char *name, bool *out);

static uint32_t tok_json_find_bool_obj(
    const SparkJsonDocument *doc, int32_t idx, const char *name, bool *out)
{
    int32_t m = SparkJsonFindObjectMember(doc, idx, name);
    int32_t k;
    if (m >= 0 && SparkJsonGetBoolean(doc, m, out) == SPARK_STATUS_OK)
        return 1u;
    k = tok_json_next_child(doc, idx, idx);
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
    uint32_t n;
    uint32_t i;
    if (SparkJsonTokenIsType(doc, idx, SPARK_JSON_TOKEN_OBJECT))
        return tok_json_find_bool_obj(doc, idx, name, out);
    if (!SparkJsonTokenIsType(doc, idx, SPARK_JSON_TOKEN_ARRAY))
        return 0u;
    n = SparkJsonGetArrayElementCount(doc, idx);
    for (i = 0u; i < n; ++i) {
        if (tok_json_find_bool_rec(doc, SparkJsonGetArrayElement(doc, idx, i), name, out) != 0u)
            return 1u;
    }
    return 0u;
}

#endif
