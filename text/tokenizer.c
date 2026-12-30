#define SPARK_TOK_HAS_CACHE_DIGEST 1
#include "tokenizer_split_seq.h"

static SparkStatus tok_encode_norm_seg(
    const SparkTokenizer *tok, TokTextSpan seg, uint32_t flags,
    SparkTokenizerWorkspace *ws, SparkTokenizerEncoding *enc)
{
    uint32_t pos = 0u, bound = 0u;
    if (!seg.bytes)
        return SPARK_STATUS_OK;
    if (tok->model_kind == SPARK_TOKENIZER_BPE_MODEL_KIND_METASPACE)
        return tok_encode_metaspace_seg(tok, seg, ws, enc);
    if (tok->byte_level_use_regex == SPARK_TOKENIZER_SPLIT_MODE_NONE ||
        (flags & SPARK_TOKENIZER_ENCODE_FLAG_DISABLE_REGEX_PRETOKENIZATION))
        return tok_encode_byte_piece(tok, seg, flags, ws, enc);
    while (pos < seg.bytes) {
        TokPieceOut pc = {0u, 0u};
        SparkStatus st;
        if (!tok_next_split_piece(tok->byte_level_use_regex, seg, pos, &bound, &pc)) {
            enc->invalid_segment_count++;
            return SPARK_STATUS_PARSE_ERROR;
        }
        st = tok_encode_byte_piece(
            tok, (TokTextSpan){seg.text + pc.start, pc.bytes}, flags, ws, enc);
        if (st != SPARK_STATUS_OK) {
            enc->invalid_segment_count++;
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
    uint32_t norm_b = 0u, i = 0u;
    SparkStatus st;
    if (!tok->normalizer_nfc)
        return tok_encode_norm_seg(tok, seg, flags, ws, enc);
    while (i < seg.bytes && (uint8_t)seg.text[i] < 0x80u)
        i++;
    if (i == seg.bytes)
        return tok_encode_norm_seg(tok, seg, flags, ws, enc);
    st = tok_norm_nfc_alloc(seg.text, seg.bytes, &norm, &norm_b);
    if (st == SPARK_STATUS_OK && (uint64_t)norm_b + 1u > SPARK_TOKENIZER_MAX_SYMBOLS)
        st = SPARK_STATUS_CAPACITY_EXCEEDED;
    if (st == SPARK_STATUS_OK)
        st = tok_ws_syms_alloc(ws, norm_b + 1u);
    if (st == SPARK_STATUS_OK)
        st = tok_encode_norm_seg(tok, (TokTextSpan){norm, norm_b}, flags, ws, enc);
    else
        enc->invalid_segment_count++;
    free(norm);
    return st;
}

static void tok_ws_bind(SparkTokenizerWorkspace *ws, const SparkTokenizer *tok)
{
    uint64_t owner = tok->cache_digest
        ? tok->cache_digest : ((uint64_t)(uintptr_t)tok | UINT64_C(1));
    if (ws->bound_tokenizer_digest == owner)
        return;
    if ((ws->bound_tokenizer_digest || ws->piece_cache_token_used) &&
        ws->piece_cache_entries && ws->piece_cache_slot_count)
        memset(ws->piece_cache_entries, 0,
            (size_t)ws->piece_cache_slot_count * sizeof(*ws->piece_cache_entries));
    ws->piece_cache_token_used = 0u;
    ws->bound_tokenizer_digest = owner;
}

static int32_t tok_valid_encode_args(
    const SparkTokenizer *tok, TokTextSpan src, uint32_t flags,
    const SparkTokenizerWorkspace *ws, const SparkTokenizerEncoding *enc)
{
    if (!tok_valid_handle(tok) || (!src.text && src.bytes))
        return 0;
    if ((flags & ~SPARK_TOKENIZER_ENCODE_KNOWN_FLAGS) || !ws || !enc)
        return 0;
    if (ws->abi_version != SPARK_TOKENIZER_ABI_VERSION ||
        ws->descriptor_bytes != SPARK_TOKENIZER_WORKSPACE_DESCRIPTOR_BYTES)
        return 0;
    if (enc->abi_version != SPARK_TOKENIZER_ABI_VERSION ||
        enc->descriptor_bytes != SPARK_TOKENIZER_ENCODING_DESCRIPTOR_BYTES)
        return 0;
    return enc->token_ids || !enc->token_capacity;
}

static SparkStatus tok_encode_segments_loop(
    const SparkTokenizer *tok, TokTextSpan src, uint32_t flags,
    SparkTokenizerWorkspace *ws, SparkTokenizerEncoding *enc)
{
    uint32_t pos = 0u, seg_start = 0u;
    uint32_t match_sp = !(flags & SPARK_TOKENIZER_ENCODE_FLAG_DISABLE_SPECIAL_TOKEN_MATCH);
    while (pos < src.bytes) {
        TokSpecialHit hit = {0u, 0u, 0u};
        uint32_t end_pos;
        SparkStatus st;
        if (!tok_find_special_at(tok, (TokTextSpan){src.text + pos, src.bytes - pos},
            match_sp, &hit)) {
            pos++;
            continue;
        }
        end_pos = hit.strip_left ? tok_strip_left_start(src.text, seg_start, pos) : pos;
        st = tok_encode_reg_seg_alloc(
            tok, (TokTextSpan){src.text + seg_start, end_pos - seg_start}, flags, ws, enc);
        if (st == SPARK_STATUS_OK)
            st = tok_emit_token(enc, hit.token_id);
        if (st != SPARK_STATUS_OK)
            return st;
        pos += hit.matched_bytes;
        seg_start = pos;
    }
    return tok_encode_reg_seg_alloc(
        tok, (TokTextSpan){src.text + seg_start, src.bytes - seg_start}, flags, ws, enc);
}

static SparkStatus tok_encode_with_ws(
    const SparkTokenizer *tok, TokTextSpan src, uint32_t flags,
    SparkTokenizerWorkspace *ws, SparkTokenizerEncoding *enc)
{
    SparkStatus st;
    int32_t want_ps;
    if (!tok_valid_encode_args(tok, src, flags, ws, enc))
        return SPARK_STATUS_INVALID_ARGUMENT;
    if ((uint64_t)src.bytes + 1u > SPARK_TOKENIZER_MAX_SYMBOLS)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    st = tok_ws_syms_alloc(ws, src.bytes + 1u);
    if (st == SPARK_STATUS_OK)
        st = tok_ws_cache_alloc(ws);
    if (st != SPARK_STATUS_OK)
        return st;
    tok_ws_bind(ws, tok);
    enc->token_count = 0u;
    enc->overflow_token_count = 0u;
    enc->invalid_segment_count = 0u;
    want_ps = (flags & SPARK_TOKENIZER_ENCODE_FLAG_ADD_PREFIX_SPACE) || tok->add_prefix_space;
    if (want_ps && (!src.bytes || src.text[0] != ' ')) {
        st = tok_encode_reg_seg_alloc(tok, (TokTextSpan){" ", 1u}, flags, ws, enc);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    st = tok_encode_segments_loop(tok, src, flags, ws, enc);
    if (st != SPARK_STATUS_OK)
        return st;
    return !enc->overflow_token_count ? SPARK_STATUS_OK : SPARK_STATUS_CAPACITY_EXCEEDED;
}

typedef struct SparkTokenizerBatchWorker {
    const SparkTokenizer *tokenizer;
    const char *const *texts;
    const uint32_t *text_bytes;
    uint32_t first_text_index, text_count, encode_flags, token_stride;
    uint32_t *token_ids, *token_counts, *overflow_token_counts, *invalid_segment_counts;
    SparkStatus status;
} SparkTokenizerBatchWorker;

static void *tok_batch_worker_main(void *argument)
{
    SparkTokenizerBatchWorker *w = argument;
    SparkTokenizerWorkspace ws;
    uint32_t i, max_b = 1u;
    SparkStatus final_st;
    tok_ws_reset(&ws);
    final_st = SPARK_STATUS_OK;
    for (i = 0u; i < w->text_count; ++i) {
        uint32_t tb = w->text_bytes[w->first_text_index + i];
        if ((uint64_t)tb + 1u > SPARK_TOKENIZER_MAX_SYMBOLS)
            final_st = SPARK_STATUS_CAPACITY_EXCEEDED;
        else if (tb + 1u > max_b)
            max_b = tb + 1u;
    }
    if (final_st == SPARK_STATUS_OK)
        final_st = tok_ws_init(&ws, max_b);
    for (i = 0u; final_st == SPARK_STATUS_OK && i < w->text_count; ++i) {
        uint32_t idx = w->first_text_index + i;
        SparkTokenizerEncoding enc = {
            .abi_version = SPARK_TOKENIZER_ABI_VERSION,
            .descriptor_bytes = SPARK_TOKENIZER_ENCODING_DESCRIPTOR_BYTES,
            .token_ids = &w->token_ids[(uint64_t)idx * w->token_stride],
            .token_capacity = w->token_stride,
        };
        SparkStatus st = tok_encode_with_ws(w->tokenizer,
            (TokTextSpan){w->texts[idx], w->text_bytes[idx]}, w->encode_flags, &ws, &enc);
        w->token_counts[idx] = enc.token_count;
        w->overflow_token_counts[idx] = enc.overflow_token_count;
        if (w->invalid_segment_counts)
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
    if (!cfg->texts || !cfg->text_bytes || !cfg->token_counts || !cfg->overflow_token_counts)
        return 0;
    if (!cfg->token_ids && cfg->token_stride)
        return 0;
    return !cfg->text_count || cfg->token_stride;
}

static void tok_fill_worker_slice(
    SparkTokenizerBatchWorker *w, const SparkTokenizer *tok,
    const SparkTokenizerBatchEncodeConfiguration *cfg, uint32_t first, uint32_t count)
{
    *w = (SparkTokenizerBatchWorker){
        tok, cfg->texts, cfg->text_bytes, first, count, cfg->encode_flags, cfg->token_stride,
        cfg->token_ids, cfg->token_counts, cfg->overflow_token_counts,
        cfg->invalid_segment_counts, SPARK_STATUS_OK
    };
}

static SparkStatus tok_join_batch_workers(
    SparkTokenizerBatchWorker *workers, pthread_t *threads, uint32_t launched, SparkStatus st)
{
    uint32_t i;
    for (i = 0u; i < launched; ++i) {
        if (pthread_join(threads[i], 0) && st == SPARK_STATUS_OK)
            st = SPARK_STATUS_INTERNAL_ERROR;
        if (workers[i].status != SPARK_STATUS_OK && st == SPARK_STATUS_OK)
            st = workers[i].status;
    }
    return st;
}

static SparkStatus tok_encode_batch(
    const SparkTokenizer *tok, const SparkTokenizerBatchEncodeConfiguration *cfg)
{
    SparkTokenizerBatchWorker workers[SPARK_TOKENIZER_MAX_PARALLEL_WORKER_COUNT];
    pthread_t threads[SPARK_TOKENIZER_MAX_PARALLEL_WORKER_COUNT];
    uint32_t wcount = cfg->worker_count
        ? cfg->worker_count : SPARK_TOKENIZER_MAX_PARALLEL_WORKER_COUNT;
    uint32_t i, launched = 0u, next_idx = 0u;
    SparkStatus final_st = SPARK_STATUS_OK;
    if (!tok_valid_batch_cfg(cfg))
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (!cfg->text_count)
        return SPARK_STATUS_OK;
    if (wcount > SPARK_TOKENIZER_MAX_PARALLEL_WORKER_COUNT)
        wcount = SPARK_TOKENIZER_MAX_PARALLEL_WORKER_COUNT;
    if (wcount > cfg->text_count)
        wcount = cfg->text_count;
    if (wcount <= 1u) {
        tok_fill_worker_slice(&workers[0], tok, cfg, 0u, cfg->text_count);
        tok_batch_worker_main(&workers[0]);
        return workers[0].status;
    }
    for (i = 0u; i < wcount; ++i) {
        uint32_t n = cfg->text_count / wcount + (i < cfg->text_count % wcount);
        tok_fill_worker_slice(&workers[i], tok, cfg, next_idx, n);
        if (pthread_create(&threads[i], 0, tok_batch_worker_main, &workers[i])) {
            final_st = SPARK_STATUS_INTERNAL_ERROR;
            break;
        }
        launched++;
        next_idx += n;
    }
    return tok_join_batch_workers(workers, threads, launched, final_st);
}

typedef struct TokOutBuf {
    char *text;
    uint32_t cap, len;
} TokOutBuf;

static const SparkTokenizerSpecialToken *tok_find_added_by_id(
    const SparkTokenizer *tok, uint32_t token_id)
{
    uint32_t i;
    if (!tok)
        return 0;
    for (i = 0u; i < tok->special_token_count; ++i)
        if (tok->special_tokens[i].token_id == token_id)
            return &tok->special_tokens[i];
    return 0;
}

static SparkStatus tok_append_raw_tok(TokTextSpan piece, TokOutBuf *out)
{
    if (!piece.text || !out || !out->text)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if ((uint64_t)out->len + piece.bytes + 1u > out->cap)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    memcpy(out->text + out->len, piece.text, piece.bytes);
    out->len += piece.bytes;
    return SPARK_STATUS_OK;
}

static SparkStatus tok_decode_byte_tok(TokTextSpan piece, TokOutBuf *out)
{
    uint32_t pos = 0u, cp = 0u;
    uint8_t b = 0u;
    if (!piece.text || !out || !out->text)
        return SPARK_STATUS_INVALID_ARGUMENT;
    while (pos < piece.bytes) {
        if (!tok_read_utf8_cp(piece.text, piece.bytes, &pos, &cp) || !tok_cp_to_byte(cp, &b))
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
    uint8_t hi = 0u, lo = 0u;
    if (piece.bytes != 6u || piece.text[5] != '>')
        return 0;
    if (memcmp(piece.text, SPARK_TOKENIZER_BYTE_FALLBACK_PREFIX,
        SPARK_TOKENIZER_BYTE_FALLBACK_PREFIX_BYTES))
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
            !memcmp(piece.text + pos, SPARK_TOKENIZER_METASPACE_TEXT,
                SPARK_TOKENIZER_METASPACE_BYTES)) {
            out->text[out->len++] = ' ';
            pos += SPARK_TOKENIZER_METASPACE_BYTES;
        } else
            out->text[out->len++] = piece.text[pos++];
    }
    return SPARK_STATUS_OK;
}

static SparkStatus tok_decode_one_id(
    const SparkTokenizer *tok, uint32_t id, uint32_t flags, TokOutBuf *out)
{
    const SparkTokenizerSpecialToken *added = tok_find_added_by_id(tok, id);
    int32_t is_meta = tok->model_kind == SPARK_TOKENIZER_BPE_MODEL_KIND_METASPACE;
    TokTextSpan piece;
    if (added) {
        uint8_t fb = 0u;
        piece = (TokTextSpan){added->text, added->text_bytes};
        if (is_meta && tok->byte_fallback != 0u && tok_parse_byte_fallback_tok(piece, &fb))
            return tok_decode_metaspace_tok(piece, out);
        if ((flags & SPARK_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS) && added->is_special)
            return SPARK_STATUS_OK;
        return (!added->is_special && is_meta)
            ? tok_decode_metaspace_tok(piece, out) : tok_append_raw_tok(piece, out);
    }
    if (id > tok->maximum_token_id || !tok->token_text_by_id ||
        !tok->token_text_bytes_by_id || !tok->token_text_by_id[id])
        return SPARK_STATUS_INVALID_ARGUMENT;
    piece = (TokTextSpan){tok->token_text_by_id[id], tok->token_text_bytes_by_id[id]};
    return is_meta ? tok_decode_metaspace_tok(piece, out) : tok_decode_byte_tok(piece, out);
}

static SparkStatus tok_decode_all_ids(
    const SparkTokenizer *tok, const uint32_t *ids, uint32_t count,
    uint32_t flags, TokOutBuf *out)
{
    uint32_t i;
    if (!tok_valid_handle(tok) || !ids || !out->text)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (!out->cap || (flags & ~SPARK_TOKENIZER_DECODE_KNOWN_FLAGS))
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

void SparkTokenizerReset(SparkTokenizer *tok) { tok_reset_state(tok); }
void SparkTokenizerDestroy(SparkTokenizer *tok) { tok_state_destroy(tok); }
void SparkTokenizerEncodingReset(SparkTokenizerEncoding *enc) { tok_encoding_reset(enc); }
void SparkTokenizerWorkspaceReset(SparkTokenizerWorkspace *ws) { tok_ws_reset(ws); }
void SparkTokenizerWorkspaceDestroy(SparkTokenizerWorkspace *ws) { tok_ws_destroy(ws); }

SparkStatus SparkTokenizerWorkspaceInitialize(SparkTokenizerWorkspace *ws, uint32_t max_sym)
{
    return tok_ws_init(ws, max_sym);
}

SparkStatus SparkTokenizerFindTokenId(
    const SparkTokenizer *tok, const char *text, uint32_t bytes, uint32_t *id_out)
{
    return tok_find_token_id(tok, text, bytes, id_out);
}

SparkStatus SparkTokNormalizeNfc(
    const char *text, uint32_t bytes, char **out, uint32_t *bytes_out)
{
    return tok_norm_nfc_alloc(text, bytes, out, bytes_out);
}

SparkStatus SparkTokLoadHfJson(
    SparkTokenizer *tok, const SparkTokenizerHuggingFaceJsonConfiguration *cfg)
{
    return tok_load_hf_json_alloc(tok, cfg);
}

SparkStatus SparkTokenizerLoadTiktokenRanks(
    SparkTokenizer *tok, const SparkTokenizerTiktokenRanksConfiguration *cfg)
{
    return tok_load_tiktoken_alloc(tok, cfg);
}

SparkStatus SparkTokenizerSaveCompiledFile(
    const SparkTokenizer *tok, const SparkTokenizerCompiledFileConfiguration *cfg)
{
    return tok_save_compiled(tok, cfg);
}

SparkStatus SparkTokenizerLoadCompiledFile(
    SparkTokenizer *tok, const SparkTokenizerCompiledFileConfiguration *cfg)
{
    return tok_load_compiled_alloc(tok, cfg);
}

SparkStatus SparkTokSplit(
    const SparkTokenizer *tok, SparkTokSpanArg src, uint32_t *ends, uint32_t cap, uint32_t *cnt)
{
    return tok_split_utf8(tok, (TokTextSpan){src.s, src.n}, ends, cap, cnt);
}

SparkStatus SparkTokEncodeWs(
    const SparkTokenizer *tok, SparkTokSpanArg src, uint32_t flags,
    SparkTokenizerWorkspace *ws, SparkTokenizerEncoding *enc)
{
    return tok_encode_with_ws(tok, (TokTextSpan){src.s, src.n}, flags, ws, enc);
}

SparkStatus SparkTokenizerEncodeUtf8(
    const SparkTokenizer *tok, const char *text, uint32_t bytes,
    uint32_t flags, SparkTokenizerEncoding *enc)
{
    SparkTokenizerWorkspace ws;
    SparkStatus st;
    if (!enc)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if ((uint64_t)bytes + 1u > SPARK_TOKENIZER_MAX_SYMBOLS)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    uint32_t max_syms = bytes + 1u;
    tok_ws_reset(&ws);
    st = tok_ws_init(&ws, max_syms);
    if (st == SPARK_STATUS_OK)
        st = tok_encode_with_ws(tok, (TokTextSpan){text, bytes}, flags, &ws, enc);
    tok_ws_destroy(&ws);
    return st;
}

SparkStatus SparkTokEncodeBatchCfg(
    const SparkTokenizer *tok, const SparkTokenizerBatchEncodeConfiguration *cfg)
{
    if (!cfg || cfg->abi_version != SPARK_TOKENIZER_ABI_VERSION ||
        cfg->descriptor_bytes != SPARK_TOKENIZER_BATCH_ENCODE_CONFIGURATION_DESCRIPTOR_BYTES)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (cfg->reserved0 || cfg->reserved1)
        return SPARK_STATUS_INVALID_ARGUMENT;
    return tok_encode_batch(tok, cfg);
}

SparkStatus SparkTokDecodeIds(
    const SparkTokenizer *tok, const uint32_t *ids, uint32_t cnt,
    uint32_t flags, SparkTokOutArg arg)
{
    TokOutBuf out = {arg.s, arg.cap, 0u};
    SparkStatus st;
    if (arg.out)
        *arg.out = 0u;
    st = tok_decode_all_ids(tok, ids, cnt, flags, &out);
    if (st == SPARK_STATUS_OK && arg.out)
        *arg.out = out.len;
    return st;
}
