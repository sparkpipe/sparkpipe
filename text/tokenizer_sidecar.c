#include "sparkpipe/spark_tokenizer_sidecar.h"
#include "sparkpipe/spark_error_site.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SPARK_TOKENIZER_SIDECAR_DETECT_BYTES 8u
#define SPARK_TOKENIZER_SIDECAR_PAIR_BITS 1024u
#define SPARK_TOKENIZER_SIDECAR_PAIR_WORDS (SPARK_TOKENIZER_SIDECAR_PAIR_BITS / 64u)

typedef struct SparkTokenizerSpecialFilter {
    uint64_t first_mask[4];
    uint64_t single_mask[4];
    uint64_t pair_bloom[SPARK_TOKENIZER_SIDECAR_PAIR_WORDS];
    uint32_t match_special;
    uint32_t active_count;
} SparkTokenizerSpecialFilter;

typedef struct TokSpecialHit {
    uint32_t token_id;
    uint32_t matched_bytes;
    uint32_t strip_left;
} TokSpecialHit;

typedef struct TokScanState {
    const SparkTokenizer *orig_tok;
    SparkTokenizer fast_tok;
    SparkTokenizerSpecialFilter filter;
    const char *text;
    uint32_t text_bytes;
    uint32_t encode_flags;
    uint32_t seg_flags;
    SparkTokenizerWorkspace *workspace;
    SparkTokenizerEncoding *encoding;
} TokScanState;

static uint32_t tok_has_compiled_magic(const uint8_t *bytes)
{
    uint64_t magic = 0u;
    uint32_t index;
    for (index = 0u; index < SPARK_TOKENIZER_SIDECAR_DETECT_BYTES; ++index) {
        magic |= (uint64_t)bytes[index] << (8u * index);
    }
    return magic == SPARK_TOKENIZER_COMPILED_FILE_MAGIC ? 1u : 0u;
}

void SparkTokenizerSidecarReset(SparkTokenizerSidecar *sidecar)
{
    if (sidecar == 0) {
        return;
    }
    memset(sidecar, 0, sizeof(*sidecar));
    sidecar->abi_version = SPARK_TOKENIZER_SIDECAR_ABI_VERSION;
    sidecar->descriptor_bytes = SPARK_TOKENIZER_SIDECAR_DESCRIPTOR_BYTES;
}

void SparkTokenizerSidecarUnload(SparkTokenizerSidecar *sidecar)
{
    if (sidecar == 0) {
        return;
    }
    SparkTokenizerDestroy(&sidecar->tokenizer);
    SparkTokenizerSidecarReset(sidecar);
}

static SparkStatus tok_detect_format(const char *asset_path, uint32_t *format_out)
{
    FILE *file = fopen(asset_path, "rb");
    uint8_t prefix[SPARK_TOKENIZER_SIDECAR_DETECT_BYTES];
    size_t read_bytes;

    if (file == 0) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    read_bytes = fread(prefix, 1u, sizeof(prefix), file);
    fclose(file);
    if (read_bytes == 0u) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (prefix[0] == (uint8_t)'{') {
        *format_out = SPARK_TOKENIZER_SIDECAR_FORMAT_HUGGINGFACE_JSON;
        return SPARK_STATUS_OK;
    }
    if (read_bytes >= sizeof(prefix) && tok_has_compiled_magic(prefix) != 0u) {
        *format_out = SPARK_TOKENIZER_SIDECAR_FORMAT_COMPILED;
        return SPARK_STATUS_OK;
    }
    *format_out = SPARK_TOKENIZER_SIDECAR_FORMAT_TIKTOKEN_RANKS;
    return SPARK_STATUS_OK;
}

static SparkStatus tok_load_by_format(
    SparkTokenizerSidecar *sidecar,
    const SparkTokenizerSidecarConfiguration *cfg)
{
    if (cfg->format == SPARK_TOKENIZER_SIDECAR_FORMAT_HUGGINGFACE_JSON) {
        SparkTokenizerHuggingFaceJsonConfiguration hf;
        memset(&hf, 0, sizeof(hf));
        hf.abi_version = SPARK_TOKENIZER_ABI_VERSION;
        hf.descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
        hf.tokenizer_json_path = cfg->asset_path;
        return SparkTokenizerLoadHuggingFaceJson(&sidecar->tokenizer, &hf);
    }
    if (cfg->format == SPARK_TOKENIZER_SIDECAR_FORMAT_TIKTOKEN_RANKS) {
        SparkTokenizerTiktokenRanksConfiguration tk;
        memset(&tk, 0, sizeof(tk));
        tk.abi_version = SPARK_TOKENIZER_ABI_VERSION;
        tk.descriptor_bytes = SPARK_TOKENIZER_TIKTOKEN_RANKS_CONFIGURATION_DESCRIPTOR_BYTES;
        tk.ranks_path = cfg->asset_path;
        return SparkTokenizerLoadTiktokenRanks(&sidecar->tokenizer, &tk);
    }
    if (cfg->format == SPARK_TOKENIZER_SIDECAR_FORMAT_COMPILED) {
        SparkTokenizerCompiledFileConfiguration cf;
        memset(&cf, 0, sizeof(cf));
        cf.abi_version = SPARK_TOKENIZER_ABI_VERSION;
        cf.descriptor_bytes = SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES;
        cf.compiled_tokenizer_path = cfg->asset_path;
        return SparkTokenizerLoadCompiledFile(&sidecar->tokenizer, &cf);
    }
    SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
}

static uint32_t tok_load_cfg_valid(
    const SparkTokenizerSidecar *sidecar,
    const SparkTokenizerSidecarConfiguration *cfg)
{
    if (sidecar == 0 || cfg == 0 || cfg->abi_version != SPARK_TOKENIZER_SIDECAR_ABI_VERSION) {
        return 0u;
    }
    if (cfg->descriptor_bytes != SPARK_TOKENIZER_SIDECAR_CONFIGURATION_DESCRIPTOR_BYTES) {
        return 0u;
    }
    if (cfg->asset_path == 0 || cfg->asset_path[0] == '\0') {
        return 0u;
    }
    return cfg->format <= SPARK_TOKENIZER_SIDECAR_FORMAT_COMPILED ? 1u : 0u;
}

static uint32_t tok_max_vocab_bytes(const SparkTokenizer *tok)
{
    uint32_t max_bytes = 0u;
    uint32_t id;
    if (tok->token_text_bytes_by_id == 0 || tok->token_text_by_id == 0) {
        return 0u;
    }
    for (id = 0u; id <= tok->maximum_token_id; ++id) {
        if (tok->token_text_by_id[id] != 0 && tok->token_text_bytes_by_id[id] > max_bytes) {
            max_bytes = tok->token_text_bytes_by_id[id];
        }
    }
    return max_bytes;
}

static uint32_t tok_max_piece_bytes(const SparkTokenizer *tok)
{
    uint32_t max_bytes = tok_max_vocab_bytes(tok);
    uint32_t idx;
    if (tok->special_tokens == 0) {
        return max_bytes;
    }
    for (idx = 0u; idx < tok->special_token_count; ++idx) {
        if (tok->special_tokens[idx].text_bytes > max_bytes) {
            max_bytes = tok->special_tokens[idx].text_bytes;
        }
    }
    return max_bytes;
}

SparkStatus SparkTokenizerSidecarLoad(
    SparkTokenizerSidecar *sidecar,
    const SparkTokenizerSidecarConfiguration *configuration)
{
    SparkTokenizerSidecarConfiguration loaded;
    uint32_t format;
    SparkStatus status;

    if (tok_load_cfg_valid(sidecar, configuration) == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    SparkTokenizerSidecarReset(sidecar);
    format = configuration->format;
    if (format == SPARK_TOKENIZER_SIDECAR_FORMAT_AUTO) {
        status = tok_detect_format(configuration->asset_path, &format);
        if (status != SPARK_STATUS_OK) {
            return status;
        }
    }
    loaded = *configuration;
    loaded.format = format;
    status = tok_load_by_format(sidecar, &loaded);
    if (status != SPARK_STATUS_OK) {
        SparkTokenizerSidecarReset(sidecar);
        return status;
    }
    sidecar->format = format;
    sidecar->maximum_token_text_bytes = tok_max_piece_bytes(&sidecar->tokenizer);
    return SPARK_STATUS_OK;
}

static uint32_t tok_is_space(uint32_t cp)
{
    if ((cp >= 0x09u && cp <= 0x0Du) || cp == 0x20u) {
        return 1u;
    }
    if (cp == 0x85u || cp == 0xA0u || cp == 0x1680u) {
        return 1u;
    }
    if ((cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u || cp == 0x2029u) {
        return 1u;
    }
    return (cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) ? 1u : 0u;
}

static uint32_t tok_decode_prev_cp(
    const char *text, uint32_t start, uint32_t len, uint32_t *cp_out)
{
    uint8_t b0 = (uint8_t)text[start];
    if (len == 1u && b0 < 0x80u) {
        *cp_out = b0;
        return 1u;
    }
    if (len == 2u && b0 >= 0xC2u && b0 <= 0xDFu) {
        *cp_out = (((uint32_t)b0 & 0x1Fu) << 6) | ((uint8_t)text[start + 1u] & 0x3Fu);
        return 1u;
    }
    if (len == 3u && b0 >= 0xE0u && b0 <= 0xEFu) {
        uint8_t b1 = (uint8_t)text[start + 1u];
        if ((b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 >= 0xA0u)) {
            return 0u;
        }
        *cp_out = (((uint32_t)b0 & 0x0Fu) << 12) |
            (((uint32_t)b1 & 0x3Fu) << 6) |
            ((uint8_t)text[start + 2u] & 0x3Fu);
        return 1u;
    }
    return 0u;
}

static uint32_t tok_strip_left(const char *text, uint32_t floor, uint32_t position)
{
    while (position > floor) {
        uint32_t start = position - 1u;
        uint32_t cp = 0u;
        while (start > floor && ((uint8_t)text[start] & 0xC0u) == 0x80u) {
            start -= 1u;
        }
        if (tok_decode_prev_cp(text, start, position - start, &cp) == 0u ||
            tok_is_space(cp) == 0u) {
            break;
        }
        position = start;
    }
    return position;
}

static void tok_build_filter(
    const SparkTokenizer *tokenizer,
    uint32_t match_special,
    SparkTokenizerSpecialFilter *filter)
{
    uint32_t index;
    memset(filter, 0, sizeof(*filter));
    filter->match_special = match_special;
    for (index = 0u; index < tokenizer->special_token_count; ++index) {
        const SparkTokenizerSpecialToken *tok = &tokenizer->special_tokens[index];
        uint8_t b0;
        if (tok->text == 0 || tok->text_bytes == 0u) {
            continue;
        }
        if (tok->is_special != 0u && match_special == 0u) {
            continue;
        }
        filter->active_count += 1u;
        b0 = (uint8_t)tok->text[0];
        filter->first_mask[b0 >> 6] |= 1ull << (b0 & 63u);
        if (tok->text_bytes == 1u) {
            filter->single_mask[b0 >> 6] |= 1ull << (b0 & 63u);
        } else {
            uint32_t slot = ((uint32_t)b0 * 31u + (uint8_t)tok->text[1]) &
                (SPARK_TOKENIZER_SIDECAR_PAIR_BITS - 1u);
            filter->pair_bloom[slot >> 6] |= 1ull << (slot & 63u);
        }
    }
}

static uint32_t tok_bloom_passes(
    const SparkTokenizerSpecialFilter *filter,
    const char *text,
    uint32_t text_bytes,
    uint32_t pos)
{
    uint8_t b0 = (uint8_t)text[pos];
    uint32_t slot;
    if ((filter->first_mask[b0 >> 6] & (1ull << (b0 & 63u))) == 0u) {
        return 0u;
    }
    if ((filter->single_mask[b0 >> 6] & (1ull << (b0 & 63u))) != 0u) {
        return 1u;
    }
    if (pos + 1u >= text_bytes) {
        return 0u;
    }
    slot = ((uint32_t)b0 * 31u + (uint8_t)text[pos + 1u]) &
        (SPARK_TOKENIZER_SIDECAR_PAIR_BITS - 1u);
    return (filter->pair_bloom[slot >> 6] & (1ull << (slot & 63u))) != 0u ? 1u : 0u;
}

static uint32_t tok_token_matches(
    const SparkTokenizerSpecialToken *tok,
    uint32_t match_special,
    const char *at,
    uint32_t rem)
{
    if (tok->is_special != 0u && match_special == 0u) {
        return 0u;
    }
    if (tok->text == 0 || tok->text_bytes == 0u || tok->text_bytes > rem) {
        return 0u;
    }
    if ((uint8_t)tok->text[0] != (uint8_t)at[0]) {
        return 0u;
    }
    return memcmp(at, tok->text, tok->text_bytes) == 0 ? 1u : 0u;
}

static uint32_t tok_match_special(
    const TokScanState *st, uint32_t pos, TokSpecialHit *hit)
{
    uint32_t rem, index;
    if (tok_bloom_passes(&st->filter, st->text, st->text_bytes, pos) == 0u) {
        return 0u;
    }
    rem = st->text_bytes - pos;
    for (index = 0u; index < st->orig_tok->special_token_count; ++index) {
        const SparkTokenizerSpecialToken *tok = &st->orig_tok->special_tokens[index];
        if (tok_token_matches(tok, st->filter.match_special, st->text + pos, rem) != 0u) {
            hit->token_id = tok->token_id;
            hit->matched_bytes = tok->text_bytes;
            hit->strip_left = tok->strip_left;
            return 1u;
        }
    }
    return 0u;
}

static SparkStatus tok_append_seg(
    TokScanState *st, const char *seg_text, uint32_t seg_bytes)
{
    SparkTokenizerEncoding seg;
    SparkStatus status;
    uint32_t rem = 0u;

    if (seg_bytes == 0u) {
        return SPARK_STATUS_OK;
    }
    SparkTokenizerEncodingReset(&seg);
    if (st->encoding->token_count < st->encoding->token_capacity) {
        rem = st->encoding->token_capacity - st->encoding->token_count;
    }
    seg.token_capacity = rem;
    seg.token_ids = rem != 0u ? st->encoding->token_ids + st->encoding->token_count : 0;
    status = SparkTokenizerEncodeUtf8WithWorkspace(
        &st->fast_tok, seg_text, seg_bytes, st->seg_flags, st->workspace, &seg);
    if (status != SPARK_STATUS_OK && status != SPARK_STATUS_CAPACITY_EXCEEDED) {
        return status;
    }
    st->encoding->token_count += seg.token_count;
    st->encoding->overflow_token_count += seg.overflow_token_count;
    st->encoding->invalid_segment_count += seg.invalid_segment_count;
    return SPARK_STATUS_OK;
}

static uint32_t tok_sidecar_valid(const SparkTokenizerSidecar *sidecar)
{
    if (sidecar == 0 || sidecar->abi_version != SPARK_TOKENIZER_SIDECAR_ABI_VERSION) {
        return 0u;
    }
    if (sidecar->descriptor_bytes != SPARK_TOKENIZER_SIDECAR_DESCRIPTOR_BYTES) {
        return 0u;
    }
    return sidecar->format != SPARK_TOKENIZER_SIDECAR_FORMAT_AUTO ? 1u : 0u;
}

static uint32_t tok_can_scan_specials(
    const SparkTokenizerSidecar *sidecar,
    const SparkTokEncodeReq *req,
    const SparkTokenizerEncoding *enc)
{
    if (req->text == 0 || req->text_bytes == 0u || sidecar->tokenizer.special_token_count == 0u) {
        return 0u;
    }
    if ((req->encode_flags & ~SPARK_TOKENIZER_ENCODE_KNOWN_FLAGS) != 0u) {
        return 0u;
    }
    if (req->workspace == 0 || req->workspace->abi_version != SPARK_TOKENIZER_ABI_VERSION ||
        req->workspace->descriptor_bytes != SPARK_TOKENIZER_WORKSPACE_DESCRIPTOR_BYTES) {
        return 0u;
    }
    if (enc == 0 || enc->abi_version != SPARK_TOKENIZER_ABI_VERSION ||
        enc->descriptor_bytes != SPARK_TOKENIZER_ENCODING_DESCRIPTOR_BYTES) {
        return 0u;
    }
    return (enc->token_ids == 0 && enc->token_capacity != 0u) ? 0u : 1u;
}

static SparkStatus tok_begin_special_stream(TokScanState *st)
{
    uint32_t want_prefix =
        (st->encode_flags & SPARK_TOKENIZER_ENCODE_FLAG_ADD_PREFIX_SPACE) != 0u ||
        st->orig_tok->add_prefix_space != 0u;
    st->fast_tok.add_prefix_space = 0u;
    st->encoding->token_count = 0u;
    st->encoding->overflow_token_count = 0u;
    st->encoding->invalid_segment_count = 0u;
    if (want_prefix != 0u && st->text[0] != ' ') {
        return tok_append_seg(st, " ", 1u);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus tok_emit_special_hit(
    TokScanState *st,
    const TokSpecialHit *hit,
    uint32_t *started,
    uint32_t seg_start,
    uint32_t pos)
{
    SparkStatus status;
    uint32_t seg_end;
    if (*started == 0u) {
        *started = 1u;
        status = tok_begin_special_stream(st);
        if (status != SPARK_STATUS_OK) {
            return status;
        }
    }
    seg_end = hit->strip_left != 0u ? tok_strip_left(st->text, seg_start, pos) : pos;
    status = tok_append_seg(st, st->text + seg_start, seg_end - seg_start);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    if (st->encoding->token_count < st->encoding->token_capacity) {
        st->encoding->token_ids[st->encoding->token_count++] = hit->token_id;
    } else {
        st->encoding->overflow_token_count += 1u;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus tok_run_special_scan(TokScanState *st, uint32_t *started_out)
{
    uint32_t pos = 0u, seg_start = 0u, started = 0u;
    SparkStatus status;
    while (pos < st->text_bytes) {
        TokSpecialHit hit = {0u, 0u, 0u};
        if (tok_match_special(st, pos, &hit) == 0u) {
            pos += 1u;
            continue;
        }
        status = tok_emit_special_hit(st, &hit, &started, seg_start, pos);
        if (status != SPARK_STATUS_OK) {
            return status;
        }
        pos += hit.matched_bytes;
        seg_start = pos;
    }
    *started_out = started;
    if (started == 0u) {
        return SPARK_STATUS_OK;
    }
    status = tok_append_seg(st, st->text + seg_start, st->text_bytes - seg_start);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    return st->encoding->overflow_token_count != 0u
        ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_OK;
}

SparkStatus SparkTokSidecarEncode(
    const SparkTokenizerSidecar *sidecar,
    const SparkTokEncodeReq *req,
    SparkTokenizerEncoding *encoding)
{
    TokScanState st;
    uint32_t match_special, started = 0u;
    SparkStatus status;

    if (tok_sidecar_valid(sidecar) == 0u || req == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (tok_can_scan_specials(sidecar, req, encoding) == 0u) {
        return SparkTokenizerEncodeUtf8WithWorkspace(
            &sidecar->tokenizer, req->text, req->text_bytes,
            req->encode_flags, req->workspace, encoding);
    }
    match_special =
        (req->encode_flags & SPARK_TOKENIZER_ENCODE_FLAG_DISABLE_SPECIAL_TOKEN_MATCH) == 0u
        ? 1u : 0u;
    st.orig_tok = &sidecar->tokenizer;
    st.fast_tok = sidecar->tokenizer;
    st.fast_tok.special_token_count = 0u;
    tok_build_filter(&sidecar->tokenizer, match_special, &st.filter);
    if (st.filter.active_count == 0u) {
        return SparkTokenizerEncodeUtf8WithWorkspace(
            &st.fast_tok, req->text, req->text_bytes,
            req->encode_flags, req->workspace, encoding);
    }
    st.text = req->text;
    st.text_bytes = req->text_bytes;
    st.encode_flags = req->encode_flags;
    st.seg_flags = req->encode_flags & ~SPARK_TOKENIZER_ENCODE_FLAG_ADD_PREFIX_SPACE;
    st.workspace = req->workspace;
    st.encoding = encoding;
    status = tok_run_special_scan(&st, &started);
    if (started == 0u) {
        return SparkTokenizerEncodeUtf8WithWorkspace(
            &st.fast_tok, req->text, req->text_bytes,
            req->encode_flags, req->workspace, encoding);
    }
    return status;
}

static uint32_t tok_find_stop_limit(const SparkTokDecodeReq *req)
{
    uint32_t idx, sidx;
    if (req->stop_token_count == 0u) {
        return req->token_count;
    }
    for (idx = 0u; idx < req->token_count; ++idx) {
        for (sidx = 0u; sidx < req->stop_token_count; ++sidx) {
            if (req->stop_token_ids[sidx] == req->token_ids[idx]) {
                return idx;
            }
        }
    }
    return req->token_count;
}

SparkStatus SparkTokSidecarDecode(
    const SparkTokenizerSidecar *sidecar,
    const SparkTokDecodeReq *req,
    uint32_t *text_bytes_out)
{
    uint32_t effective_count;
    if (text_bytes_out != 0) {
        *text_bytes_out = 0u;
    }
    if (tok_sidecar_valid(sidecar) == 0u || req == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if ((req->token_count != 0u && req->token_ids == 0) ||
        (req->stop_token_count != 0u && req->stop_token_ids == 0)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    effective_count = tok_find_stop_limit(req);
    return SparkTokenizerDecodeTokenIds(
        &sidecar->tokenizer, req->token_ids, effective_count,
        req->decode_flags, req->text, req->text_capacity, text_bytes_out);
}
