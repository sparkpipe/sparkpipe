#ifndef SPARKPIPE_TOKENIZER_COMPILED_IO_H
#define SPARKPIPE_TOKENIZER_COMPILED_IO_H

#include "tokenizer_hf_schema.h"

static TokStringTableRef tok_compiled_vocab_ref(const SparkTokenizer *t)
{
    TokStringTableRef r;
    r.entries = t->vocabulary_entries;
    r.buckets = t->vocabulary_buckets;
    r.bucket_count = t->vocabulary_bucket_count;
    return r;
}

static int32_t tok_b64_val(uint8_t ch)
{
    if (ch >= 'A' && ch <= 'Z')
        return (int32_t)(ch - 'A');
    if (ch >= 'a' && ch <= 'z')
        return 26 + (int32_t)(ch - 'a');
    if (ch >= '0' && ch <= '9')
        return 52 + (int32_t)(ch - '0');
    if (ch == '+')
        return 62;
    if (ch == '/')
        return 63;
    return -1;
}

static SparkStatus tok_b64_decode(
    TokTextSpan src, uint8_t *decoded, uint32_t cap, uint32_t *out_bytes)
{
    uint32_t out_idx = 0u, buf = 0u, bits = 0u;
    if (!src.text || !decoded || !out_bytes || !src.bytes)
        return SPARK_STATUS_PARSE_ERROR;
    if (src.bytes & 3u)
        return SPARK_STATUS_PARSE_ERROR;
    uint32_t body = src.bytes;
    if (src.text[body - 1u] == '=')
        body -= 1u + (uint32_t)(src.text[body - 2u] == '=');
    for (uint32_t i = 0u; i < body; ++i) {
        int32_t val = tok_b64_val((uint8_t)src.text[i]);
        if (val < 0)
            return SPARK_STATUS_PARSE_ERROR;
        buf = (buf << 6u) | (uint32_t)val;
        bits += 6u;
        if (bits >= 8u) {
            if (out_idx >= cap)
                return SPARK_STATUS_CAPACITY_EXCEEDED;
            bits -= 8u;
            decoded[out_idx++] = (uint8_t)((buf >> bits) & 0xffu);
        }
    }
    if (!out_idx || (buf & ((1u << bits) - 1u)))
        return SPARK_STATUS_PARSE_ERROR;
    *out_bytes = out_idx;
    return SPARK_STATUS_OK;
}

static char *tok_read_whole_file_alloc(const char *path, uint32_t *bytes_out)
{
    FILE *file;
    int64_t fbytes;
    char *buf;
    if (!path || !bytes_out)
        return 0;
    file = fopen(path, "rb");
    if (!file)
        return 0;
    if (fseek(file, 0, SEEK_END)) {
        fclose(file);
        return 0;
    }
    fbytes = (int64_t)ftell(file);
    if (fbytes < 0 || (uint64_t)fbytes >= UINT32_MAX || fseek(file, 0, SEEK_SET)) {
        fclose(file);
        return 0;
    }
    buf = (char *)malloc((size_t)fbytes + 1u);
    if (!buf) {
        fclose(file);
        return 0;
    }
    if (fread(buf, 1u, (size_t)fbytes, file) != (size_t)fbytes) {
        free(buf);
        fclose(file);
        return 0;
    }
    fclose(file);
    buf[fbytes] = '\0';
    *bytes_out = (uint32_t)fbytes;
    return buf;
}

static int32_t tok_valid_file_cfg_hdr(
    const SparkTokenizer *tok, const char *path, uint32_t abi,
    uint32_t bytes_ok, uint32_t reserved_or)
{
    if (!tok || !path || abi != SPARK_TOKENIZER_ABI_VERSION || !bytes_ok)
        return 0;
    return reserved_or == 0u ? 1 : 0;
}

static int32_t tok_valid_tiktoken_cfg(
    const SparkTokenizer *tok, const SparkTokenizerTiktokenRanksConfiguration *cfg)
{
    return cfg ? tok_valid_file_cfg_hdr(tok, cfg->ranks_path, cfg->abi_version,
        cfg->descriptor_bytes == SPARK_TOKENIZER_TIKTOKEN_RANKS_CONFIGURATION_DESCRIPTOR_BYTES,
        cfg->reserved0 | cfg->reserved1) : 0;
}

static uint32_t tok_count_nonempty_lines(const char *text, uint32_t bytes)
{
    uint32_t cur = 0u, lines = 0u;
    while (cur < bytes) {
        uint32_t end = cur;
        while (end < bytes && text[end] != '\n')
            end += 1u;
        if (end > cur)
            lines += 1u;
        cur = end + 1u;
    }
    return lines;
}

static int32_t tok_parse_tiktoken_rank(const char *text, uint32_t start, uint32_t end, uint32_t *out)
{
    char rank_txt[16u];
    uint32_t rlen = 0u, cur;
    char *ep = 0;
    uint64_t rank;
    for (cur = start; cur < end; ++cur) {
        if (text[cur] == ' ' || text[cur] == '\r' || rlen + 1u >= sizeof(rank_txt))
            break;
        rank_txt[rlen++] = text[cur];
    }
    rank_txt[rlen] = '\0';
    if (rank_txt[0] < '0' || rank_txt[0] > '9')
        return 0;
    rank = (uint64_t)strtoull(rank_txt, &ep, 10);
    if (ep == rank_txt || *ep != '\0' || rank > SPARK_TOKENIZER_MAX_TOKEN_ID)
        return 0;
    *out = (uint32_t)rank;
    return 1;
}

static SparkStatus tok_tiktoken_insert_line_alloc(
    SparkTokenizer *tok, const char *text, uint32_t cur, uint32_t line_end)
{
    uint32_t piece_end = cur;
    uint8_t raw[SPARK_TOKENIZER_MAX_MERGE_KEY_INLINE_BYTES];
    uint32_t raw_n = 0u;
    char glyph[SPARK_TOKENIZER_MAX_MERGE_KEY_INLINE_BYTES * 4u];
    uint32_t glyph_n = 0u, b, token_id = 0u;
    TokStringTableRef tbl;
    SparkStatus st;
    while (piece_end < line_end && text[piece_end] != ' ')
        piece_end += 1u;
    if (piece_end == cur || piece_end == line_end || ((piece_end - cur) % 4u) != 0u)
        return SPARK_STATUS_PARSE_ERROR;
    st = tok_b64_decode(
        (TokTextSpan){text + cur, piece_end - cur}, raw, (uint32_t)sizeof(raw), &raw_n);
    if (st)
        return st;
    if (!tok_parse_tiktoken_rank(text, piece_end + 1u, line_end, &token_id))
        return SPARK_STATUS_PARSE_ERROR;
    for (b = 0u; b < raw_n; ++b)
        glyph_n += tok_append_utf8_cp(glyph + glyph_n, tok_byte_to_cp(raw[b]));
    tbl = tok_compiled_vocab_ref(tok);
    st = tok_str_table_insert_alloc(
        &tbl, tok->vocabulary_count, (TokTextSpan){glyph, glyph_n}, token_id);
    if (st == SPARK_STATUS_DUPLICATE)
        return SPARK_STATUS_PARSE_ERROR;
    if (st)
        return st;
    tok->vocabulary_count += 1u;
    if (token_id > tok->maximum_token_id)
        tok->maximum_token_id = token_id;
    return SPARK_STATUS_OK;
}

static SparkStatus tok_load_tiktoken_alloc(
    SparkTokenizer *tok, const SparkTokenizerTiktokenRanksConfiguration *cfg)
{
    char *file_txt;
    uint32_t file_b = 0u, lines, cur = 0u;
    SparkStatus st;
    if (!tok_valid_tiktoken_cfg(tok, cfg))
        return SPARK_STATUS_INVALID_ARGUMENT;
    tok_reset_state(tok);
    file_txt = tok_read_whole_file_alloc(cfg->ranks_path, &file_b);
    if (!file_txt)
        return SPARK_STATUS_IO_ERROR;
    lines = tok_count_nonempty_lines(file_txt, file_b);
    st = tok_str_table_alloc(&tok->vocabulary_entries, &tok->vocabulary_buckets,
        &tok->vocabulary_bucket_count, lines);
    while (!st && cur < file_b) {
        uint32_t end = cur;
        while (end < file_b && file_txt[end] != '\n')
            end += 1u;
        if (end > cur)
            st = tok_tiktoken_insert_line_alloc(tok, file_txt, cur, end);
        cur = end + 1u;
    }
    free(file_txt);
    if (!st && (tok->vocabulary_count != lines || !lines))
        st = SPARK_STATUS_PARSE_ERROR;
    if (!st) {
        tok->rank_ordered_merges = 1u;
        tok->ignore_merges = 0u;
        st = tok_build_byte_tokens(tok);
    }
    if (!st)
        st = tok_build_rev_vocab_alloc(tok);
    if (st)
        tok_state_destroy(tok);
    return st;
}

static SparkStatus tok_bin_write_quad(FILE *file, uint64_t val)
{
    return fwrite(&val, sizeof(val), 1u, file) == 1u ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static SparkStatus tok_bin_read_quad(FILE *file, uint64_t *out)
{
    if (!out)
        return SPARK_STATUS_INVALID_ARGUMENT;
    return fread(out, sizeof(*out), 1u, file) == 1u ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static SparkStatus tok_bin_write_word(FILE *file, uint32_t val)
{
    return fwrite(&val, sizeof(val), 1u, file) == 1u ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static SparkStatus tok_bin_read_word(FILE *file, uint32_t *out)
{
    if (!out)
        return SPARK_STATUS_INVALID_ARGUMENT;
    return fread(out, sizeof(*out), 1u, file) == 1u ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static SparkStatus tok_bin_write_bytes(FILE *file, const char *text, uint32_t bytes)
{
    if (!bytes)
        return SPARK_STATUS_OK;
    return fwrite(text, 1u, bytes, file) == bytes ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static SparkStatus tok_bin_read_bytes_alloc(FILE *file, uint32_t bytes, char **out)
{
    char *text;
    if (!out)
        return SPARK_STATUS_INVALID_ARGUMENT;
    *out = 0;
    if (bytes > SPARK_TOKENIZER_COMPILED_MAX_TEXT_BYTES)
        return SPARK_STATUS_SCHEMA_ERROR;
    text = (char *)malloc((size_t)bytes + 1u);
    if (!text)
        return SPARK_STATUS_INTERNAL_ERROR;
    if (bytes && fread(text, 1u, bytes, file) != bytes) {
        free(text);
        return SPARK_STATUS_IO_ERROR;
    }
    text[bytes] = '\0';
    *out = text;
    return SPARK_STATUS_OK;
}

static int32_t tok_valid_compiled_cfg(
    const SparkTokenizer *tok, const SparkTokenizerCompiledFileConfiguration *cfg)
{
    return cfg ? tok_valid_file_cfg_hdr(tok, cfg->compiled_tokenizer_path, cfg->abi_version,
        cfg->descriptor_bytes == SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES,
        cfg->reserved0 | cfg->reserved1) : 0;
}

static SparkStatus tok_write_word_list(FILE *file, const uint32_t *vals, uint32_t count)
{
    uint32_t i;
    SparkStatus st = SPARK_STATUS_OK;
    for (i = 0u; !st && i < count; ++i)
        st = tok_bin_write_word(file, vals[i]);
    return st;
}

static SparkStatus tok_save_compiled_sections(FILE *file, const SparkTokenizer *tok)
{
    uint32_t i;
    SparkStatus st = SPARK_STATUS_OK;
    for (i = 0u; !st && i < tok->vocabulary_count; ++i) {
        const SparkTokenizerStringEntry *e = &tok->vocabulary_entries[i];
        uint32_t hdr[2] = {e->value, e->text_bytes};
        st = tok_write_word_list(file, hdr, 2u);
        if (!st)
            st = tok_bin_write_bytes(file, e->text, e->text_bytes);
    }
    for (i = 0u; !st && i < tok->fast_merge_pair_count; ++i) {
        const SparkTokenizerFastMergePair *p = &tok->fast_merge_pairs[i];
        uint32_t row[4] = {p->left_token_id, p->right_token_id, p->merged_token_id, p->rank};
        st = tok_write_word_list(file, row, 4u);
    }
    for (i = 0u; !st && i < tok->special_token_count; ++i) {
        const SparkTokenizerSpecialToken *sp = &tok->special_tokens[i];
        uint32_t hdr[3] = {sp->token_id, sp->is_special | (sp->strip_left << 1u), sp->text_bytes};
        st = tok_write_word_list(file, hdr, 3u);
        if (!st)
            st = tok_bin_write_bytes(file, sp->text, sp->text_bytes);
    }
    return st;
}

static SparkStatus tok_save_compiled(
    const SparkTokenizer *tok, const SparkTokenizerCompiledFileConfiguration *cfg)
{
    FILE *file;
    SparkStatus st;
    uint32_t hdr[14];
    if (!tok_valid_handle(tok) || !tok_valid_compiled_cfg(tok, cfg))
        return SPARK_STATUS_INVALID_ARGUMENT;
    file = fopen(cfg->compiled_tokenizer_path, "wb");
    if (!file)
        return SPARK_STATUS_IO_ERROR;
    hdr[0] = SPARK_TOKENIZER_COMPILED_FILE_VERSION;
    hdr[1] = tok->model_kind;
    hdr[2] = tok->add_prefix_space;
    hdr[3] = tok->byte_fallback;
    hdr[4] = tok->has_unk_token;
    hdr[5] = tok->unk_token_id;
    hdr[6] = tok->maximum_token_id;
    hdr[7] = tok->byte_level_use_regex;
    hdr[8] = tok->ignore_merges;
    hdr[9] = tok->rank_ordered_merges;
    hdr[10] = tok->normalizer_nfc;
    hdr[11] = tok->vocabulary_count;
    hdr[12] = tok->fast_merge_pair_count;
    hdr[13] = tok->special_token_count;
    st = tok_bin_write_quad(file, SPARK_TOKENIZER_COMPILED_FILE_MAGIC);
    if (!st)
        st = tok_write_word_list(file, hdr, 14u);
    if (!st)
        st = tok_save_compiled_sections(file, tok);
    if (fclose(file) && !st)
        st = SPARK_STATUS_IO_ERROR;
    if (st)
        (void)remove(cfg->compiled_tokenizer_path);
    return st;
}

typedef struct TokCompiledHeader {
	uint32_t version, vocab_count, merge_count, special_count;
} TokCompiledHeader;

static SparkStatus tok_read_word_list(FILE *file, uint32_t *vals, uint32_t count)
{
    uint32_t i;
    SparkStatus st = SPARK_STATUS_OK;
    for (i = 0u; !st && i < count; ++i)
        st = tok_bin_read_word(file, &vals[i]);
    return st;
}

static SparkStatus tok_validate_compiled_flags(
    const SparkTokenizer *tok, const TokCompiledHeader *hdr)
{
    int32_t kind_ok = (tok->model_kind == SPARK_TOKENIZER_BPE_MODEL_KIND_BYTE_LEVEL ||
        tok->model_kind == SPARK_TOKENIZER_BPE_MODEL_KIND_METASPACE) ? 1 : 0;
    if (!kind_ok || tok->add_prefix_space > 1u || tok->byte_fallback > 1u || tok->has_unk_token > 1u)
        return SPARK_STATUS_SCHEMA_ERROR;
    if (tok->byte_level_use_regex > SPARK_TOKENIZER_SPLIT_MODE_CASED_RIGHT_DIGITS)
        return SPARK_STATUS_PARSE_ERROR;
    if (tok->ignore_merges > 1u || tok->rank_ordered_merges > 1u || tok->normalizer_nfc > 1u)
        return SPARK_STATUS_SCHEMA_ERROR;
    if ((!hdr->vocab_count && (!hdr->special_count || hdr->merge_count)) ||
        tok->maximum_token_id > SPARK_TOKENIZER_MAX_TOKEN_ID)
        return SPARK_STATUS_SCHEMA_ERROR;
    if (tok->has_unk_token && tok->unk_token_id > tok->maximum_token_id)
        return SPARK_STATUS_SCHEMA_ERROR;
    if (hdr->vocab_count > SPARK_TOKENIZER_COMPILED_MAX_VOCABULARY ||
        hdr->merge_count > SPARK_TOKENIZER_COMPILED_MAX_MERGE_PAIRS ||
        hdr->special_count > SPARK_TOKENIZER_COMPILED_MAX_SPECIAL_TOKENS)
        return SPARK_STATUS_SCHEMA_ERROR;
    return SPARK_STATUS_OK;
}

static SparkStatus tok_read_compiled_hdr(
    FILE *file, SparkTokenizer *tok, TokCompiledHeader *hdr)
{
    uint64_t magic = 0u;
    uint32_t core[7], counts[3];
    SparkStatus st = tok_bin_read_quad(file, &magic);
    if (!st)
        st = tok_bin_read_word(file, &hdr->version);
    if (st)
        return st;
    if (magic != SPARK_TOKENIZER_COMPILED_FILE_MAGIC ||
        (hdr->version != SPARK_TOKENIZER_COMPILED_FILE_VERSION &&
            hdr->version != SPARK_TOKENIZER_COMPILED_FILE_TIKTOKEN_VERSION))
        return SPARK_STATUS_SCHEMA_ERROR;
    st = tok_read_word_list(file, core, 7u);
    if (st)
        return st;
    tok->model_kind = core[0];
    tok->add_prefix_space = core[1];
    tok->byte_fallback = core[2];
    tok->has_unk_token = core[3];
    tok->unk_token_id = core[4];
    tok->maximum_token_id = core[5];
    tok->byte_level_use_regex = core[6];
    if (hdr->version == SPARK_TOKENIZER_COMPILED_FILE_VERSION) {
        uint32_t ext[3];
        st = tok_read_word_list(file, ext, 3u);
        if (st)
            return st;
        tok->ignore_merges = ext[0];
        tok->rank_ordered_merges = ext[1];
        tok->normalizer_nfc = ext[2];
    } else {
        tok->ignore_merges = 0u;
        tok->rank_ordered_merges = 1u;
        tok->normalizer_nfc = 0u;
    }
    st = tok_read_word_list(file, counts, 3u);
    if (st)
        return st;
    hdr->vocab_count = counts[0];
    hdr->merge_count = counts[1];
    hdr->special_count = counts[2];
    return tok_validate_compiled_flags(tok, hdr);
}

static SparkStatus tok_read_vocab_row_alloc(
    FILE *file, const SparkTokenizer *tok, TokStringTableRef *tbl, uint32_t i, TokScratchBuf *sb)
{
    uint32_t hdr[2] = {0u, 0u};
    SparkStatus st = tok_read_word_list(file, hdr, 2u);
    if (st)
        return st;
    if (hdr[0] > tok->maximum_token_id || hdr[1] > SPARK_TOKENIZER_COMPILED_MAX_TEXT_BYTES)
        return SPARK_STATUS_SCHEMA_ERROR;
    char *txt = tok_scratch_ensure_alloc(sb, (uint64_t)hdr[1] + 1u);
    if (!txt)
        return SPARK_STATUS_INTERNAL_ERROR;
    if (hdr[1] && fread(txt, 1u, hdr[1], file) != hdr[1])
        return SPARK_STATUS_IO_ERROR;
    txt[hdr[1]] = 0;
    st = tok_str_table_insert_alloc(tbl, i, (TokTextSpan){txt, hdr[1]}, hdr[0]);
    return st == SPARK_STATUS_DUPLICATE ? SPARK_STATUS_SCHEMA_ERROR : st;
}

static SparkStatus tok_read_compiled_vocab_alloc(FILE *file, SparkTokenizer *tok, uint32_t count)
{
    TokScratchBuf sb = {0};
    tok->vocabulary_count = count;
    SparkStatus st = tok_str_table_alloc(&tok->vocabulary_entries, &tok->vocabulary_buckets,
        &tok->vocabulary_bucket_count, count);
    TokStringTableRef tbl = tok_compiled_vocab_ref(tok);
    for (uint32_t i = 0u; !st && i < count; ++i)
        st = tok_read_vocab_row_alloc(file, tok, &tbl, i, &sb);
    tok_scratch_release(&sb);
    return st;
}

static SparkStatus tok_read_compiled_merges_alloc(FILE *file, SparkTokenizer *tok, uint32_t count)
{
    uint32_t i;
    SparkStatus st = tok_merge_table_alloc(tok, count);
    for (i = 0u; !st && i < count; ++i) {
        uint32_t row[4] = {0u, 0u, 0u, 0u};
        st = tok_read_word_list(file, row, 4u);
        if (!st &&
            (row[0] > tok->maximum_token_id || row[1] > tok->maximum_token_id ||
                row[2] > tok->maximum_token_id))
            st = SPARK_STATUS_SCHEMA_ERROR;
        if (!st) {
            st = tok_merge_table_insert(tok, row[0], row[1], row[2], row[3]);
            if (st == SPARK_STATUS_DUPLICATE)
                st = SPARK_STATUS_SCHEMA_ERROR;
        }
    }
    return st;
}

static SparkStatus tok_read_compiled_specials_alloc(FILE *file, SparkTokenizer *tok, uint32_t count)
{
    uint32_t i;
    SparkStatus st = SPARK_STATUS_OK;
    if (!count)
        return SPARK_STATUS_OK;
    tok->special_tokens =
        (SparkTokenizerSpecialToken *)calloc(count, sizeof(*tok->special_tokens));
    if (!tok->special_tokens)
        return SPARK_STATUS_INTERNAL_ERROR;
    tok->special_token_count = count;
    for (i = 0u; !st && i < count; ++i) {
        uint32_t hdr[3] = {0u, 0u, 0u};
        char *txt = 0;
        st = tok_read_word_list(file, hdr, 3u);
        if (!st &&
            (hdr[0] > tok->maximum_token_id || hdr[1] > 3u || !hdr[2]))
            st = SPARK_STATUS_SCHEMA_ERROR;
        if (!st)
            st = tok_bin_read_bytes_alloc(file, hdr[2], &txt);
        if (!st) {
            tok->special_tokens[i].token_id = hdr[0];
            tok->special_tokens[i].is_special = hdr[1] & 1u;
            tok->special_tokens[i].strip_left = hdr[1] >> 1u;
            tok->special_tokens[i].text_bytes = hdr[2];
            tok->special_tokens[i].text = txt;
        }
    }
    return st;
}

static SparkStatus tok_load_compiled_alloc(
    SparkTokenizer *tok, const SparkTokenizerCompiledFileConfiguration *cfg)
{
    FILE *file;
    TokCompiledHeader hdr;
    SparkStatus st;
    if (!tok_valid_compiled_cfg(tok, cfg))
        return SPARK_STATUS_INVALID_ARGUMENT;
    tok_reset_state(tok);
    file = fopen(cfg->compiled_tokenizer_path, "rb");
    if (!file)
        return SPARK_STATUS_IO_ERROR;
    st = tok_read_compiled_hdr(file, tok, &hdr);
    if (!st)
        st = tok_read_compiled_vocab_alloc(file, tok, hdr.vocab_count);
    if (!st)
        st = tok_read_compiled_merges_alloc(file, tok, hdr.merge_count);
    if (!st)
        st = tok_read_compiled_specials_alloc(file, tok, hdr.special_count);
    if (!st && fgetc(file) != EOF)
        st = SPARK_STATUS_SCHEMA_ERROR;
    if (!st && ferror(file))
        st = SPARK_STATUS_IO_ERROR;
    if (!st)
        st = tok_build_byte_tokens(tok);
    if (!st)
        st = tok_build_rev_vocab_alloc(tok);
    if (fclose(file) && !st)
        st = SPARK_STATUS_IO_ERROR;
    if (st)
        tok_state_destroy(tok);
    else
        tok_sort_special_tokens(tok);
    return st;
}

#endif
