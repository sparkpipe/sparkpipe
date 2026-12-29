#ifndef SPARKPIPE_TOKENIZER_COMPILED_IO_H
#define SPARKPIPE_TOKENIZER_COMPILED_IO_H

#include <fcntl.h>
#include <inttypes.h>
#include <unistd.h>
#include "tokenizer_hf_schema.h"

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
    uint32_t i;
    uint32_t out_idx = 0u;
    uint32_t buf = 0u;
    uint32_t bits = 0u;
    uint32_t body;
    if (src.text == 0 || out_bytes == 0 || src.bytes == 0u || (src.bytes % 4u) != 0u)
        return SPARK_STATUS_PARSE_ERROR;
    body = src.bytes;
    while (body > src.bytes - 2u && src.text[body - 1u] == '=')
        body -= 1u;
    for (i = 0u; i < body; ++i) {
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
    if (out_idx == 0u)
        return SPARK_STATUS_PARSE_ERROR;
    *out_bytes = out_idx;
    return SPARK_STATUS_OK;
}

static char *tok_read_whole_file_alloc(const char *path, uint32_t *bytes_out)
{
    FILE *file;
    int64_t fbytes;
    char *buf;
    if (path == 0 || bytes_out == 0)
        return 0;
    file = fopen(path, "rb");
    if (file == 0)
        return 0;
    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        return 0;
    }
    fbytes = (int64_t)ftell(file);
    if (fbytes < 0 || (uint64_t)fbytes >= UINT32_MAX || fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        return 0;
    }
    buf = (char *)malloc((size_t)fbytes + 1u);
    if (buf == 0) {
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

static int32_t tok_valid_tiktoken_cfg(
    const SparkTokenizer *tok, const SparkTokenizerTiktokenRanksConfiguration *cfg)
{
    if (tok == 0 || cfg == 0 || cfg->ranks_path == 0)
        return 0;
    if (cfg->abi_version != SPARK_TOKENIZER_ABI_VERSION ||
        cfg->descriptor_bytes != SPARK_TOKENIZER_TIKTOKEN_RANKS_CONFIGURATION_DESCRIPTOR_BYTES)
        return 0;
    return (cfg->reserved0 == 0u && cfg->reserved1 == 0u) ? 1 : 0;
}

static uint32_t tok_count_nonempty_lines(const char *text, uint32_t bytes)
{
    uint32_t cur = 0u;
    uint32_t lines = 0u;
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
    uint32_t rlen = 0u;
    uint32_t cur;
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
    uint32_t glyph_n = 0u;
    uint32_t b;
    uint32_t token_id = 0u;
    TokStringTableRef tbl;
    SparkStatus st;
    while (piece_end < line_end && text[piece_end] != ' ')
        piece_end += 1u;
    if (piece_end == cur || piece_end == line_end || ((piece_end - cur) % 4u) != 0u)
        return SPARK_STATUS_PARSE_ERROR;
    st = tok_b64_decode(
        (TokTextSpan){text + cur, piece_end - cur}, raw, (uint32_t)sizeof(raw), &raw_n);
    if (st != SPARK_STATUS_OK)
        return st;
    if (!tok_parse_tiktoken_rank(text, piece_end + 1u, line_end, &token_id))
        return SPARK_STATUS_PARSE_ERROR;
    for (b = 0u; b < raw_n; ++b)
        glyph_n += tok_append_utf8_cp(glyph + glyph_n, tok_byte_to_cp(raw[b]));
    tbl = (TokStringTableRef){
        tok->vocabulary_entries, tok->vocabulary_buckets, tok->vocabulary_bucket_count,
    };
    st = tok_str_table_insert_alloc(
        &tbl, tok->vocabulary_count, (TokTextSpan){glyph, glyph_n}, token_id);
    if (st == SPARK_STATUS_DUPLICATE)
        return SPARK_STATUS_PARSE_ERROR;
    if (st != SPARK_STATUS_OK)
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
    uint32_t file_b = 0u;
    uint32_t lines;
    uint32_t cur = 0u;
    SparkStatus st;
    if (!tok_valid_tiktoken_cfg(tok, cfg))
        return SPARK_STATUS_INVALID_ARGUMENT;
    tok_reset_state(tok);
    file_txt = tok_read_whole_file_alloc(cfg->ranks_path, &file_b);
    if (file_txt == 0)
        return SPARK_STATUS_IO_ERROR;
    lines = tok_count_nonempty_lines(file_txt, file_b);
    st = tok_str_table_alloc(&tok->vocabulary_entries, &tok->vocabulary_buckets,
        &tok->vocabulary_bucket_count, lines);
    while (st == SPARK_STATUS_OK && cur < file_b) {
        uint32_t end = cur;
        while (end < file_b && file_txt[end] != '\n')
            end += 1u;
        if (end > cur)
            st = tok_tiktoken_insert_line_alloc(tok, file_txt, cur, end);
        cur = end + 1u;
    }
    free(file_txt);
    if (st == SPARK_STATUS_OK && (tok->vocabulary_count != lines || lines == 0u))
        st = SPARK_STATUS_PARSE_ERROR;
    if (st == SPARK_STATUS_OK) {
        tok->rank_ordered_merges = 1u;
        tok->ignore_merges = 0u;
        st = tok_build_byte_tokens(tok);
    }
    if (st == SPARK_STATUS_OK)
        st = tok_build_rev_vocab_alloc(tok);
    if (st != SPARK_STATUS_OK)
        tok_state_destroy(tok);
    return st;
}

static SparkStatus tok_write_le(FILE *file, uint64_t val, size_t width)
{
    uint8_t b[8];
    size_t i;
    for (i = 0u; i < width; ++i)
        b[i] = (uint8_t)((val >> (8u * i)) & 0xffu);
    return fwrite(b, 1u, width, file) == width ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static SparkStatus tok_read_le(FILE *file, uint64_t *out, size_t width)
{
    uint8_t b[8];
    uint64_t v = 0u;
    size_t i;
    if (out == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (fread(b, 1u, width, file) != width)
        return SPARK_STATUS_IO_ERROR;
    for (i = 0u; i < width; ++i)
        v |= ((uint64_t)b[i]) << (8u * i);
    *out = v;
    return SPARK_STATUS_OK;
}

static SparkStatus tok_bin_write_quad(FILE *file, uint64_t val)
{
    return tok_write_le(file, val, sizeof(val));
}

static SparkStatus tok_bin_read_quad(FILE *file, uint64_t *out)
{
    return tok_read_le(file, out, sizeof(*out));
}

static SparkStatus tok_bin_write_word(FILE *file, uint32_t val)
{
    return tok_write_le(file, val, sizeof(val));
}

static SparkStatus tok_bin_read_word(FILE *file, uint32_t *out)
{
    uint64_t v = 0u;
    SparkStatus st;
    if (out == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    st = tok_read_le(file, &v, sizeof(*out));
    if (st == SPARK_STATUS_OK)
        *out = (uint32_t)v;
    return st;
}

static SparkStatus tok_bin_write_bytes(FILE *file, const char *text, uint32_t bytes)
{
    if (bytes == 0u)
        return SPARK_STATUS_OK;
    return fwrite(text, 1u, bytes, file) == bytes ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static SparkStatus tok_bin_read_bytes_alloc(FILE *file, uint32_t bytes, char **out)
{
    char *text;
    if (out == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    *out = 0;
    if (bytes > SPARK_TOKENIZER_COMPILED_MAX_TEXT_BYTES)
        return SPARK_STATUS_SCHEMA_ERROR;
    text = (char *)malloc((size_t)bytes + 1u);
    if (text == 0)
        return SPARK_STATUS_INTERNAL_ERROR;
    if (bytes != 0u && fread(text, 1u, bytes, file) != bytes) {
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
    if (tok == 0 || cfg == 0 || cfg->compiled_tokenizer_path == 0)
        return 0;
    if (cfg->abi_version != SPARK_TOKENIZER_ABI_VERSION ||
        cfg->descriptor_bytes != SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES)
        return 0;
    return (cfg->reserved0 == 0u && cfg->reserved1 == 0u) ? 1 : 0;
}

static SparkStatus tok_write_word_list(FILE *file, const uint32_t *vals, uint32_t count)
{
    uint32_t i;
    SparkStatus st = SPARK_STATUS_OK;
    for (i = 0u; st == SPARK_STATUS_OK && i < count; ++i)
        st = tok_bin_write_word(file, vals[i]);
    return st;
}

static SparkStatus tok_save_compiled_sections(FILE *file, const SparkTokenizer *tok)
{
    uint32_t i;
    SparkStatus st = SPARK_STATUS_OK;
    for (i = 0u; st == SPARK_STATUS_OK && i < tok->vocabulary_count; ++i) {
        const SparkTokenizerStringEntry *e = &tok->vocabulary_entries[i];
        uint32_t hdr[2] = {e->value, e->text_bytes};
        st = tok_write_word_list(file, hdr, 2u);
        if (st == SPARK_STATUS_OK)
            st = tok_bin_write_bytes(file, e->text, e->text_bytes);
    }
    for (i = 0u; st == SPARK_STATUS_OK && i < tok->fast_merge_pair_count; ++i) {
        const SparkTokenizerFastMergePair *p = &tok->fast_merge_pairs[i];
        uint32_t row[4] = {p->left_token_id, p->right_token_id, p->merged_token_id, p->rank};
        st = tok_write_word_list(file, row, 4u);
    }
    for (i = 0u; st == SPARK_STATUS_OK && i < tok->special_token_count; ++i) {
        const SparkTokenizerSpecialToken *sp = &tok->special_tokens[i];
        uint32_t hdr[3] = {sp->token_id, sp->is_special | (sp->strip_left << 1u), sp->text_bytes};
        st = tok_write_word_list(file, hdr, 3u);
        if (st == SPARK_STATUS_OK)
            st = tok_bin_write_bytes(file, sp->text, sp->text_bytes);
    }
    return st;
}

static SparkStatus tok_open_tmp_file(
    const char *dst_path, char *tmp_out, size_t tmp_cap, int32_t *fd_out, FILE **file_out)
{
    static uint64_t TokTmpSeq;
    int32_t fd;
    int32_t n = snprintf(tmp_out, tmp_cap, "%s.tmp.%" PRId64 ".%" PRIu64,
        dst_path, (int64_t)getpid(), __atomic_add_fetch(&TokTmpSeq, 1u, __ATOMIC_RELAXED));
    if (n < 0 || (size_t)n >= tmp_cap)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    fd = open(tmp_out, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd < 0)
        return SPARK_STATUS_IO_ERROR;
    *file_out = fdopen(fd, "wb");
    if (*file_out == 0) {
        (void)close(fd);
        (void)unlink(tmp_out);
        return SPARK_STATUS_IO_ERROR;
    }
    *fd_out = fd;
    return SPARK_STATUS_OK;
}

static SparkStatus tok_finish_tmp_file(
    FILE *file, int32_t fd, const char *tmp_path, const char *dst_path, SparkStatus st)
{
    int32_t synced = (fflush(file) == 0 && fsync(fd) == 0) ? 1 : 0;
    int32_t closed = fclose(file) == 0 ? 1 : 0;
    if ((!synced || !closed) && st == SPARK_STATUS_OK)
        st = SPARK_STATUS_IO_ERROR;
    if (st == SPARK_STATUS_OK && rename(tmp_path, dst_path) != 0)
        st = SPARK_STATUS_IO_ERROR;
    if (st != SPARK_STATUS_OK)
        (void)unlink(tmp_path);
    return st;
}

static SparkStatus tok_save_compiled(
    const SparkTokenizer *tok, const SparkTokenizerCompiledFileConfiguration *cfg)
{
    char tmp_path[SPARK_INTERNAL_PATH_BYTES];
    FILE *file = 0;
    int32_t fd = -1;
    SparkStatus st;
    uint32_t hdr[14];
    if (!tok_valid_handle(tok) || !tok_valid_compiled_cfg(tok, cfg))
        return SPARK_STATUS_INVALID_ARGUMENT;
    st = tok_open_tmp_file(cfg->compiled_tokenizer_path, tmp_path, sizeof(tmp_path), &fd, &file);
    if (st != SPARK_STATUS_OK)
        return st;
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
    if (st == SPARK_STATUS_OK)
        st = tok_write_word_list(file, hdr, 14u);
    if (st == SPARK_STATUS_OK)
        st = tok_save_compiled_sections(file, tok);
    return tok_finish_tmp_file(file, fd, tmp_path, cfg->compiled_tokenizer_path, st);
}

typedef struct TokCompiledHeader {
	uint32_t version, vocab_count;
	uint32_t merge_count, special_count;
} TokCompiledHeader;

static SparkStatus tok_read_word_list(FILE *file, uint32_t *vals, uint32_t count)
{
    uint32_t i;
    SparkStatus st = SPARK_STATUS_OK;
    for (i = 0u; st == SPARK_STATUS_OK && i < count; ++i)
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
    if ((hdr->vocab_count == 0u && hdr->special_count == 0u) ||
        tok->maximum_token_id > SPARK_TOKENIZER_MAX_TOKEN_ID)
        return SPARK_STATUS_SCHEMA_ERROR;
    if (tok->has_unk_token != 0u && tok->unk_token_id > tok->maximum_token_id)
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
    uint32_t core[7];
    uint32_t counts[3];
    SparkStatus st = tok_bin_read_quad(file, &magic);
    if (st == SPARK_STATUS_OK)
        st = tok_bin_read_word(file, &hdr->version);
    if (st != SPARK_STATUS_OK)
        return st;
    if (magic != SPARK_TOKENIZER_COMPILED_FILE_MAGIC ||
        (hdr->version != SPARK_TOKENIZER_COMPILED_FILE_VERSION &&
            hdr->version != SPARK_TOKENIZER_COMPILED_FILE_TIKTOKEN_VERSION))
        return SPARK_STATUS_SCHEMA_ERROR;
    st = tok_read_word_list(file, core, 7u);
    if (st != SPARK_STATUS_OK)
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
        if (st != SPARK_STATUS_OK)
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
    if (st != SPARK_STATUS_OK)
        return st;
    hdr->vocab_count = counts[0];
    hdr->merge_count = counts[1];
    hdr->special_count = counts[2];
    return tok_validate_compiled_flags(tok, hdr);
}

static SparkStatus tok_read_compiled_vocab_alloc(FILE *file, SparkTokenizer *tok, uint32_t count)
{
    uint32_t i;
    TokStringTableRef tbl;
    SparkStatus st;
    tok->vocabulary_count = count;
    st = tok_str_table_alloc(&tok->vocabulary_entries, &tok->vocabulary_buckets,
        &tok->vocabulary_bucket_count, count);
    tbl = (TokStringTableRef){
        tok->vocabulary_entries, tok->vocabulary_buckets, tok->vocabulary_bucket_count,
    };
    for (i = 0u; st == SPARK_STATUS_OK && i < count; ++i) {
        uint32_t hdr[2] = {0u, 0u};
        char *txt = 0;
        st = tok_read_word_list(file, hdr, 2u);
        if (st == SPARK_STATUS_OK && hdr[0] > tok->maximum_token_id)
            st = SPARK_STATUS_SCHEMA_ERROR;
        if (st == SPARK_STATUS_OK)
            st = tok_bin_read_bytes_alloc(file, hdr[1], &txt);
        if (st == SPARK_STATUS_OK) {
            st = tok_str_table_insert_alloc(&tbl, i, (TokTextSpan){txt, hdr[1]}, hdr[0]);
            free(txt);
        }
    }
    return st;
}

static SparkStatus tok_read_compiled_merges_alloc(FILE *file, SparkTokenizer *tok, uint32_t count)
{
    uint32_t i;
    SparkStatus st = tok_merge_table_alloc(tok, count);
    for (i = 0u; st == SPARK_STATUS_OK && i < count; ++i) {
        uint32_t row[4] = {0u, 0u, 0u, 0u};
        st = tok_read_word_list(file, row, 4u);
        if (st == SPARK_STATUS_OK &&
            (row[0] > tok->maximum_token_id || row[1] > tok->maximum_token_id ||
                row[2] > tok->maximum_token_id))
            st = SPARK_STATUS_SCHEMA_ERROR;
        if (st == SPARK_STATUS_OK)
            st = tok_merge_table_insert(tok, row[0], row[1], row[2], row[3]);
    }
    return st;
}

static SparkStatus tok_read_compiled_specials_alloc(FILE *file, SparkTokenizer *tok, uint32_t count)
{
    uint32_t i;
    SparkStatus st = SPARK_STATUS_OK;
    if (count == 0u)
        return SPARK_STATUS_OK;
    tok->special_tokens =
        (SparkTokenizerSpecialToken *)calloc(count, sizeof(*tok->special_tokens));
    if (tok->special_tokens == 0)
        return SPARK_STATUS_INTERNAL_ERROR;
    tok->special_token_count = count;
    for (i = 0u; st == SPARK_STATUS_OK && i < count; ++i) {
        uint32_t hdr[3] = {0u, 0u, 0u};
        char *txt = 0;
        st = tok_read_word_list(file, hdr, 3u);
        if (st == SPARK_STATUS_OK &&
            (hdr[0] > tok->maximum_token_id || hdr[1] > 3u || hdr[2] == 0u))
            st = SPARK_STATUS_SCHEMA_ERROR;
        if (st == SPARK_STATUS_OK)
            st = tok_bin_read_bytes_alloc(file, hdr[2], &txt);
        if (st == SPARK_STATUS_OK) {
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
    if (file == 0)
        return SPARK_STATUS_IO_ERROR;
    st = tok_read_compiled_hdr(file, tok, &hdr);
    if (st == SPARK_STATUS_OK)
        st = tok_read_compiled_vocab_alloc(file, tok, hdr.vocab_count);
    if (st == SPARK_STATUS_OK)
        st = tok_read_compiled_merges_alloc(file, tok, hdr.merge_count);
    if (st == SPARK_STATUS_OK)
        st = tok_read_compiled_specials_alloc(file, tok, hdr.special_count);
    if (st == SPARK_STATUS_OK)
        st = tok_build_byte_tokens(tok);
    if (st == SPARK_STATUS_OK)
        st = tok_build_rev_vocab_alloc(tok);
    if (fclose(file) != 0 && st == SPARK_STATUS_OK)
        st = SPARK_STATUS_IO_ERROR;
    if (st != SPARK_STATUS_OK)
        tok_state_destroy(tok);
    else
        tok_sort_special_tokens(tok);
    return st;
}

#endif
