#define SPARK_TOK_HAS_CACHE_DIGEST 1
#include "tokenizer_split_seq.h"

static SparkStatus tok_encode_norm_seg(
    const SparkTokenizer *tok, TokTextSpan seg, uint32_t flags,
    SparkTokenizerWorkspace *ws, SparkTokenizerEncoding *enc)
{
    uint32_t pos = 0u;
    uint32_t bound = 0u;
    if (seg.bytes == 0u)
        return SPARK_STATUS_OK;
    if (tok->model_kind == SPARK_TOKENIZER_BPE_MODEL_KIND_METASPACE)
        return tok_encode_metaspace_seg(tok, seg, ws, enc);
    if (tok->byte_level_use_regex == SPARK_TOKENIZER_SPLIT_MODE_NONE ||
        (flags & SPARK_TOKENIZER_ENCODE_FLAG_DISABLE_REGEX_PRETOKENIZATION) != 0u)
        return tok_encode_byte_piece(tok, seg, flags, ws, enc);
    while (pos < seg.bytes) {
        TokPieceOut pc = {0u, 0u};
        SparkStatus st;
        if (!tok_next_split_piece(tok->byte_level_use_regex, seg, pos, &bound, &pc)) {
            enc->invalid_segment_count += 1u;
            return SPARK_STATUS_PARSE_ERROR;
        }
        st = tok_encode_byte_piece(
            tok, (TokTextSpan){seg.text + pc.start, pc.bytes}, flags, ws, enc);
        if (st != SPARK_STATUS_OK) {
            enc->invalid_segment_count += 1u;
            return st;
        }
        pos = pc.start + pc.bytes;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus tok_encode_reg_seg_alloc(
    const SparkTokenizer *tok, TokTextSpan seg, uint32_t flags,
    SparkTokenizerWorkspace *ws, SparkTokenizerEncoding *enc)
{
    char *norm = 0;
    uint32_t norm_b = 0u;
    uint32_t i = 0u;
    SparkStatus st;
    if (tok->normalizer_nfc == 0u)
        return tok_encode_norm_seg(tok, seg, flags, ws, enc);
    while (i < seg.bytes && (uint8_t)seg.text[i] < 0x80u)
        i += 1u;
    if (i == seg.bytes)
        return tok_encode_norm_seg(tok, seg, flags, ws, enc);
    st = tok_norm_nfc_alloc(seg.text, seg.bytes, &norm, &norm_b);
    if (st == SPARK_STATUS_OK && ws->maximum_symbol_count < norm_b + 1u)
        st = tok_ws_syms_alloc(ws, norm_b + 1u);
    if (st == SPARK_STATUS_OK)
        st = tok_encode_norm_seg(tok, (TokTextSpan){norm, norm_b}, flags, ws, enc);
    else
        enc->invalid_segment_count += 1u;
    free(norm);
    return st;
}

static void tok_ws_bind(SparkTokenizerWorkspace *ws, const SparkTokenizer *tok)
{
    uint64_t owner = tok->cache_digest != 0u
        ? tok->cache_digest : ((uint64_t)(uintptr_t)tok | UINT64_C(1));
    if (ws->bound_tokenizer_digest == owner)
        return;
    if ((ws->bound_tokenizer_digest != 0u || ws->piece_cache_token_used != 0u) &&
        ws->piece_cache_entries != 0 && ws->piece_cache_slot_count != 0u) {
        memset(ws->piece_cache_entries, 0,
            (size_t)ws->piece_cache_slot_count * sizeof(*ws->piece_cache_entries));
    }
    ws->piece_cache_token_used = 0u;
    ws->bound_tokenizer_digest = owner;
}

static int32_t tok_valid_encode_args(
    const SparkTokenizer *tok, TokTextSpan src, uint32_t flags,
    const SparkTokenizerWorkspace *ws, const SparkTokenizerEncoding *enc)
{
    if (!tok_valid_handle(tok) || (src.text == 0 && src.bytes != 0u))
        return 0;
    if ((flags & ~SPARK_TOKENIZER_ENCODE_KNOWN_FLAGS) != 0u || ws == 0 || enc == 0)
        return 0;
    if (ws->abi_version != SPARK_TOKENIZER_ABI_VERSION ||
        ws->descriptor_bytes != SPARK_TOKENIZER_WORKSPACE_DESCRIPTOR_BYTES)
        return 0;
    if (enc->abi_version != SPARK_TOKENIZER_ABI_VERSION ||
        enc->descriptor_bytes != SPARK_TOKENIZER_ENCODING_DESCRIPTOR_BYTES)
        return 0;
    return (enc->token_ids != 0 || enc->token_capacity == 0u) ? 1 : 0;
}

static SparkStatus tok_encode_segments_loop(
    const SparkTokenizer *tok, TokTextSpan src, uint32_t flags,
    SparkTokenizerWorkspace *ws, SparkTokenizerEncoding *enc)
{
    uint32_t pos = 0u;
    uint32_t seg_start = 0u;
    uint32_t match_sp = (flags & SPARK_TOKENIZER_ENCODE_FLAG_DISABLE_SPECIAL_TOKEN_MATCH) == 0u
        ? 1u : 0u;
    SparkStatus st;
    while (pos < src.bytes) {
        TokSpecialHit hit = {0u, 0u, 0u};
        if (!tok_find_special_at(tok, (TokTextSpan){src.text + pos, src.bytes - pos},
            match_sp, &hit)) {
            pos += 1u;
            continue;
        }
        {
            uint32_t end_pos = hit.strip_left != 0u
                ? tok_strip_left_start(src.text, seg_start, pos) : pos;
            st = tok_encode_reg_seg_alloc(
                tok, (TokTextSpan){src.text + seg_start, end_pos - seg_start}, flags, ws, enc);
            if (st == SPARK_STATUS_OK)
                st = tok_emit_token(enc, hit.token_id);
            if (st != SPARK_STATUS_OK)
                return st;
            pos += hit.matched_bytes;
            seg_start = pos;
        }
    }
    return tok_encode_reg_seg_alloc(
        tok, (TokTextSpan){src.text + seg_start, src.bytes - seg_start}, flags, ws, enc);
}

static SparkStatus tok_encode_with_ws(
    const SparkTokenizer *tok, TokTextSpan src, uint32_t flags,
    SparkTokenizerWorkspace *ws, SparkTokenizerEncoding *enc)
{

    int32_t want_ps;
    SparkStatus st;
    if (!tok_valid_encode_args(tok, src, flags, ws, enc))
        return SPARK_STATUS_INVALID_ARGUMENT;
    st = tok_ws_syms_alloc(ws, src.bytes + 1u);
    if (st == SPARK_STATUS_OK)
        st = tok_ws_cache_alloc(ws);
    if (st != SPARK_STATUS_OK)
        return st;
    tok_ws_bind(ws, tok);
    enc->token_count = 0u;
    enc->overflow_token_count = 0u;
    enc->invalid_segment_count = 0u;
    want_ps = (((flags & SPARK_TOKENIZER_ENCODE_FLAG_ADD_PREFIX_SPACE) != 0u ||
        tok->add_prefix_space != 0u) && (src.bytes == 0u || src.text[0] != ' ')) ? 1 : 0;
    if (want_ps != 0) {
        st = tok_encode_reg_seg_alloc(tok, (TokTextSpan){" ", 1u}, flags, ws, enc);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    st = tok_encode_segments_loop(tok, src, flags, ws, enc);
    if (st != SPARK_STATUS_OK)
        return st;
    return enc->overflow_token_count == 0u ? SPARK_STATUS_OK : SPARK_STATUS_CAPACITY_EXCEEDED;
}

typedef struct SparkTokenizerBatchWorker {
    const SparkTokenizer *tokenizer;
    const char *const *texts;
    const uint32_t *text_bytes;
    uint32_t first_text_index;
    uint32_t text_count;
    uint32_t encode_flags;
    uint32_t *token_ids;
    uint32_t token_stride;
    uint32_t *token_counts;
    uint32_t *overflow_token_counts;
    uint32_t *invalid_segment_counts;
    SparkStatus status;
} SparkTokenizerBatchWorker;

static void *tok_batch_worker_main(void *argument)
{
    SparkTokenizerBatchWorker *w = (SparkTokenizerBatchWorker *)argument;
    SparkTokenizerWorkspace ws;
    uint32_t i;
    uint32_t max_b = 1u;
    SparkStatus final_st;
    tok_ws_reset(&ws);
    for (i = 0u; i < w->text_count; ++i) {
        uint32_t idx = w->first_text_index + i;
        if (w->text_bytes[idx] + 1u > max_b)
            max_b = w->text_bytes[idx] + 1u;
    }
    final_st = tok_ws_init(&ws, max_b);
    for (i = 0u; final_st == SPARK_STATUS_OK && i < w->text_count; ++i) {
        uint32_t idx = w->first_text_index + i;
        SparkTokenizerEncoding enc;
        SparkStatus st;
        memset(&enc, 0, sizeof(enc));
        enc.abi_version = SPARK_TOKENIZER_ABI_VERSION;
        enc.descriptor_bytes = SPARK_TOKENIZER_ENCODING_DESCRIPTOR_BYTES;
        enc.token_capacity = w->token_stride;
        enc.token_ids = &w->token_ids[(uint64_t)idx * w->token_stride];
        st = tok_encode_with_ws(w->tokenizer,
            (TokTextSpan){w->texts[idx], w->text_bytes[idx]}, w->encode_flags, &ws, &enc);
        w->token_counts[idx] = enc.token_count;
        w->overflow_token_counts[idx] = enc.overflow_token_count;
        if (w->invalid_segment_counts != 0)
            w->invalid_segment_counts[idx] = enc.invalid_segment_count;
        if (st != SPARK_STATUS_OK && final_st == SPARK_STATUS_OK)
            final_st = st;
    }
    tok_ws_destroy(&ws);
    w->status = final_st;
    return 0;
}

static int32_t tok_valid_batch_cfg(const SparkTokenizerBatchEncodeConfiguration *cfg)
{
    if (cfg->texts == 0 || cfg->text_bytes == 0)
        return 0;
    if (cfg->token_counts == 0 || cfg->overflow_token_counts == 0)
        return 0;
    if (cfg->token_ids == 0 && cfg->token_stride != 0u)
        return 0;
    return (cfg->text_count == 0u || cfg->token_stride != 0u) ? 1 : 0;
}

static void tok_fill_worker_slice(
    SparkTokenizerBatchWorker *w, const SparkTokenizer *tok,
    const SparkTokenizerBatchEncodeConfiguration *cfg, uint32_t first, uint32_t count)
{
    memset(w, 0, sizeof(*w));
    w->tokenizer = tok;
    w->texts = cfg->texts;
    w->text_bytes = cfg->text_bytes;
    w->first_text_index = first;
    w->text_count = count;
    w->encode_flags = cfg->encode_flags;
    w->token_ids = cfg->token_ids;
    w->token_stride = cfg->token_stride;
    w->token_counts = cfg->token_counts;
    w->overflow_token_counts = cfg->overflow_token_counts;
    w->invalid_segment_counts = cfg->invalid_segment_counts;
    w->status = SPARK_STATUS_OK;
}

static SparkStatus tok_join_batch_workers(
    SparkTokenizerBatchWorker *workers, pthread_t *threads, uint32_t launched, SparkStatus st)
{
    uint32_t i;
    for (i = 0u; i < launched; ++i) {
        if (pthread_join(threads[i], 0) != 0 && st == SPARK_STATUS_OK)
            st = SPARK_STATUS_INTERNAL_ERROR;
        if (workers[i].status != SPARK_STATUS_OK && st == SPARK_STATUS_OK)
            st = workers[i].status;
    }
    return st;
}

static SparkStatus tok_encode_batch_alloc(
    const SparkTokenizer *tok, const SparkTokenizerBatchEncodeConfiguration *cfg)
{
    SparkTokenizerBatchWorker *workers;
    pthread_t *threads;
    uint32_t wcount = cfg->worker_count == 0u
        ? SPARK_TOKENIZER_MAX_PARALLEL_WORKER_COUNT : cfg->worker_count;
    uint32_t i;
    uint32_t launched = 0u;
    uint32_t next_idx = 0u;
    SparkStatus final_st = SPARK_STATUS_OK;
    if (!tok_valid_batch_cfg(cfg))
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (cfg->text_count == 0u)
        return SPARK_STATUS_OK;
    if (wcount > cfg->text_count)
        wcount = cfg->text_count;
    if (wcount <= 1u) {
        SparkTokenizerBatchWorker single;
        tok_fill_worker_slice(&single, tok, cfg, 0u, cfg->text_count);
        (void)tok_batch_worker_main(&single);
        return single.status;
    }
    workers = (SparkTokenizerBatchWorker *)calloc(wcount, sizeof(*workers));
    threads = (pthread_t *)calloc(wcount, sizeof(*threads));
    if (workers == 0 || threads == 0) {
        free(workers);
        free(threads);
        return SPARK_STATUS_INTERNAL_ERROR;
    }
    for (i = 0u; i < wcount; ++i) {
        uint32_t n = cfg->text_count / wcount + (i < (cfg->text_count % wcount) ? 1u : 0u);
        tok_fill_worker_slice(&workers[i], tok, cfg, next_idx, n);
        if (pthread_create(&threads[i], 0, tok_batch_worker_main, &workers[i]) != 0) {
            final_st = SPARK_STATUS_INTERNAL_ERROR;
            break;
        }
        launched += 1u;
        next_idx += n;
    }
    final_st = tok_join_batch_workers(workers, threads, launched, final_st);
    free(workers);
    free(threads);
    return final_st;
}

typedef struct TokOutBuf {
	char *text;
	uint32_t cap, len;
} TokOutBuf;

static const SparkTokenizerSpecialToken *tok_find_added_by_id(
    const SparkTokenizer *tok, uint32_t token_id)
{
    uint32_t i;
    if (tok == 0)
        return 0;
    for (i = 0u; i < tok->special_token_count; ++i) {
        if (tok->special_tokens[i].token_id == token_id)
            return &tok->special_tokens[i];
    }
    return 0;
}

static SparkStatus tok_append_raw_tok(TokTextSpan piece, TokOutBuf *out)
{
    if (piece.text == 0 || out == 0 || out->text == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if ((uint64_t)out->len + piece.bytes + 1u > out->cap)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    memcpy(out->text + out->len, piece.text, piece.bytes);
    out->len += piece.bytes;
    return SPARK_STATUS_OK;
}

static SparkStatus tok_decode_byte_tok(TokTextSpan piece, TokOutBuf *out)
{
    uint32_t pos = 0u;
    if (piece.text == 0 || out == 0 || out->text == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    while (pos < piece.bytes) {
        uint32_t cp = 0u;
        uint8_t b = 0u;
        if (tok_read_utf8_cp(piece.text, piece.bytes, &pos, &cp) == 0u ||
            tok_cp_to_byte(cp, &b) == 0u)
            return SPARK_STATUS_PARSE_ERROR;
        if (out->len + 1u >= out->cap)
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        out->text[out->len++] = (char)b;
    }
    return SPARK_STATUS_OK;
}

static uint32_t tok_hex_nibble(uint8_t ch, uint8_t *val)
{
    if (ch >= '0' && ch <= '9') {
        *val = (uint8_t)(ch - '0');
        return 1u;
    }
    if (ch >= 'A' && ch <= 'F') {
        *val = (uint8_t)(ch - 'A' + 10u);
        return 1u;
    }
    return 0u;
}

static int32_t tok_parse_byte_fallback_tok(TokTextSpan piece, uint8_t *byte_out)
{
    uint8_t hi = 0u;
    uint8_t lo = 0u;
    if (piece.bytes != 6u || piece.text[5] != '>')
        return 0;
    if (memcmp(piece.text, SPARK_TOKENIZER_BYTE_FALLBACK_PREFIX,
        SPARK_TOKENIZER_BYTE_FALLBACK_PREFIX_BYTES) != 0)
        return 0;
    if (!tok_hex_nibble((uint8_t)piece.text[3], &hi) ||
        !tok_hex_nibble((uint8_t)piece.text[4], &lo))
        return 0;
    *byte_out = (uint8_t)((hi << 4u) | lo);
    return 1;
}

static SparkStatus tok_decode_metaspace_tok(TokTextSpan piece, TokOutBuf *out)
{
    uint32_t pos = 0u;
    uint8_t fb = 0u;
    if (tok_parse_byte_fallback_tok(piece, &fb)) {
        if (out->len + 1u >= out->cap)
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        out->text[out->len++] = (char)fb;
        return SPARK_STATUS_OK;
    }
    while (pos < piece.bytes) {
        if (out->len + 1u >= out->cap)
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        if (pos + SPARK_TOKENIZER_METASPACE_BYTES <= piece.bytes &&
            memcmp(piece.text + pos, SPARK_TOKENIZER_METASPACE_TEXT,
                SPARK_TOKENIZER_METASPACE_BYTES) == 0) {
            out->text[out->len++] = ' ';
            pos += SPARK_TOKENIZER_METASPACE_BYTES;
        } else {
            out->text[out->len++] = piece.text[pos++];
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus tok_decode_one_id(
    const SparkTokenizer *tok, uint32_t token_id, uint32_t flags, TokOutBuf *out)
{
    const SparkTokenizerSpecialToken *added = tok_find_added_by_id(tok, token_id);
    int32_t is_meta = tok->model_kind == SPARK_TOKENIZER_BPE_MODEL_KIND_METASPACE ? 1 : 0;
    if (added != 0) {
        TokTextSpan sp = {added->text, added->text_bytes};
        if ((flags & SPARK_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS) != 0u &&
            added->is_special != 0u)
            return SPARK_STATUS_OK;
        if (added->is_special == 0u && is_meta != 0)
            return tok_decode_metaspace_tok(sp, out);
        return tok_append_raw_tok(sp, out);
    }
    if (token_id > tok->maximum_token_id || tok->token_text_by_id == 0 ||
        tok->token_text_bytes_by_id == 0 || tok->token_text_by_id[token_id] == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    {
        TokTextSpan piece = {
            tok->token_text_by_id[token_id], tok->token_text_bytes_by_id[token_id],
        };
        return is_meta != 0 ? tok_decode_metaspace_tok(piece, out) : tok_decode_byte_tok(piece, out);
    }
}

static SparkStatus tok_decode_all_ids(
    const SparkTokenizer *tok, const uint32_t *ids, uint32_t count,
    uint32_t flags, TokOutBuf *out)
{
    uint32_t i;
    if (!tok_valid_handle(tok) || ids == 0 || out->text == 0 || out->cap == 0u)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if ((flags & ~SPARK_TOKENIZER_DECODE_KNOWN_FLAGS) != 0u)
        return SPARK_STATUS_INVALID_ARGUMENT;
    out->text[0] = '\0';
    for (i = 0u; i < count; ++i) {
        SparkStatus st = tok_decode_one_id(tok, ids[i], flags, out);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    out->text[out->len] = '\0';
    return SPARK_STATUS_OK;
}

void SparkTokenizerReset(SparkTokenizer *tokenizer)
{
    tok_reset_state(tokenizer);
}

void SparkTokenizerDestroy(SparkTokenizer *tokenizer)
{
    tok_state_destroy(tokenizer);
}

void SparkTokenizerEncodingReset(SparkTokenizerEncoding *encoding)
{
    tok_encoding_reset(encoding);
}

void SparkTokenizerWorkspaceReset(SparkTokenizerWorkspace *workspace)
{
    tok_ws_reset(workspace);
}

void SparkTokenizerWorkspaceDestroy(SparkTokenizerWorkspace *workspace)
{
    tok_ws_destroy(workspace);
}

SparkStatus SparkTokenizerWorkspaceInitialize(
    SparkTokenizerWorkspace *workspace, uint32_t maximum_symbol_count)
{
    return tok_ws_init(workspace, maximum_symbol_count);
}

SparkStatus SparkTokenizerFindTokenId(
    const SparkTokenizer *tokenizer, const char *text, uint32_t text_bytes, uint32_t *token_id_out)
{
    return tok_find_token_id(tokenizer, text, text_bytes, token_id_out);
}

SparkStatus SparkTokenizerNormalizeNfcUtf8(
    const char *text, uint32_t text_bytes, char **normalized_out, uint32_t *normalized_bytes_out)
{
    return tok_norm_nfc_alloc(text, text_bytes, normalized_out, normalized_bytes_out);
}

SparkStatus SparkTokenizerLoadHuggingFaceJson(
    SparkTokenizer *tokenizer, const SparkTokenizerHuggingFaceJsonConfiguration *configuration)
{
    return tok_load_hf_json_alloc(tokenizer, configuration);
}

SparkStatus SparkTokenizerLoadTiktokenRanks(
    SparkTokenizer *tokenizer, const SparkTokenizerTiktokenRanksConfiguration *configuration)
{
    return tok_load_tiktoken_alloc(tokenizer, configuration);
}

SparkStatus SparkTokenizerSaveCompiledFile(
    const SparkTokenizer *tokenizer, const SparkTokenizerCompiledFileConfiguration *configuration)
{
    return tok_save_compiled(tokenizer, configuration);
}

SparkStatus SparkTokenizerLoadCompiledFile(
    SparkTokenizer *tokenizer, const SparkTokenizerCompiledFileConfiguration *configuration)
{
    return tok_load_compiled_alloc(tokenizer, configuration);
}

SparkStatus SparkTokenizerSplitUtf8(
    const SparkTokenizer *tokenizer, const char *text, uint32_t text_bytes,
    uint32_t *piece_ends, uint32_t piece_capacity, uint32_t *piece_count_out)
{
    return tok_split_utf8(
        tokenizer, (TokTextSpan){text, text_bytes}, piece_ends, piece_capacity, piece_count_out);
}

SparkStatus SparkTokenizerEncodeUtf8WithWorkspace(
    const SparkTokenizer *tokenizer, const char *text, uint32_t text_bytes,
    uint32_t encode_flags, SparkTokenizerWorkspace *workspace, SparkTokenizerEncoding *encoding)
{
    return tok_encode_with_ws(
        tokenizer, (TokTextSpan){text, text_bytes}, encode_flags, workspace, encoding);
}

SparkStatus SparkTokenizerEncodeUtf8(
    const SparkTokenizer *tokenizer, const char *text, uint32_t text_bytes,
    uint32_t encode_flags, SparkTokenizerEncoding *encoding)
{
    SparkTokenizerWorkspace ws;
    SparkStatus st;
    uint32_t max_syms = text_bytes + 1u;
    if (encoding == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    tok_ws_reset(&ws);
    if (max_syms == 0u)
        max_syms = 1u;
    st = tok_ws_init(&ws, max_syms);
    if (st == SPARK_STATUS_OK)
        st = tok_encode_with_ws(tokenizer, (TokTextSpan){text, text_bytes}, encode_flags, &ws, encoding);
    tok_ws_destroy(&ws);
    return st;
}

SparkStatus SparkTokenizerEncodeBatchUtf8(
    const SparkTokenizer *tokenizer, const char *const *texts, const uint32_t *text_bytes,
    uint32_t text_count, uint32_t encode_flags, uint32_t *token_ids, uint32_t token_stride,
    uint32_t *token_counts, uint32_t *overflow_token_counts)
{
    SparkTokenizerBatchEncodeConfiguration cfg = {
        .abi_version = SPARK_TOKENIZER_ABI_VERSION,
        .descriptor_bytes = SPARK_TOKENIZER_BATCH_ENCODE_CONFIGURATION_DESCRIPTOR_BYTES,
        .texts = texts,
        .text_bytes = text_bytes,
        .text_count = text_count,
        .encode_flags = encode_flags,
        .token_ids = token_ids,
        .token_stride = token_stride,
        .token_counts = token_counts,
        .overflow_token_counts = overflow_token_counts,
        .invalid_segment_counts = 0,
        .worker_count = text_count >= 2u ? SPARK_TOKENIZER_MAX_PARALLEL_WORKER_COUNT : 1u,
    };
    return tok_encode_batch_alloc(tokenizer, &cfg);
}

SparkStatus SparkTokenizerEncodeBatchUtf8Configured(
    const SparkTokenizer *tokenizer, const SparkTokenizerBatchEncodeConfiguration *configuration)
{
    if (configuration == 0 || configuration->abi_version != SPARK_TOKENIZER_ABI_VERSION ||
        configuration->descriptor_bytes !=
            SPARK_TOKENIZER_BATCH_ENCODE_CONFIGURATION_DESCRIPTOR_BYTES)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (configuration->reserved0 != 0u || configuration->reserved1 != 0u)
        return SPARK_STATUS_INVALID_ARGUMENT;
    return tok_encode_batch_alloc(tokenizer, configuration);
}

SparkStatus SparkTokenizerDecodeTokenIds(
    const SparkTokenizer *tokenizer, const uint32_t *token_ids, uint32_t token_count,
    uint32_t decode_flags, char *text, uint32_t text_capacity, uint32_t *text_bytes_out)
{
    TokOutBuf out = {text, text_capacity, 0u};
    SparkStatus st;
    if (text_bytes_out != 0)
        *text_bytes_out = 0u;
    st = tok_decode_all_ids(tokenizer, token_ids, token_count, decode_flags, &out);
    if (st == SPARK_STATUS_OK && text_bytes_out != 0)
        *text_bytes_out = out.len;
    return st;
}
