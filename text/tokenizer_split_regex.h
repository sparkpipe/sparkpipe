#ifndef SPARKPIPE_TOKENIZER_SPLIT_REGEX_H
#define SPARKPIPE_TOKENIZER_SPLIT_REGEX_H

#include "tokenizer_bpe.h"
#include "unicode_case_tables.h"
#include "unicode_class_tables.h"

#define SPARK_TOKENIZER_CASED_SET_UPPER 1u
#define SPARK_TOKENIZER_CASED_SET_LOWER 2u
#define SPARK_TOKENIZER_CASED_PREFIX 4u
#define SPARK_TOKENIZER_CASED_SYMBOL 8u
#define SPARK_TOKENIZER_CASED_NUMBER 16u
#define SPARK_TOKENIZER_CASED_SPACE 32u
#define SPARK_TOKENIZER_CASED_VALID 64u

typedef struct TokPieceOut {
    uint32_t start;
    uint32_t bytes;
} TokPieceOut;

typedef struct TokClassScan {
	uint32_t mask, max_cps;
	uint32_t end, last_start;
} TokClassScan;

static const uint8_t TOK_ASCII_CLASS[128] = {
    4, 4, 4, 4, 4, 4, 4, 4, 4, 1, 1, 1, 1, 1, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    1, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4,
    4, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4,
    4, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4,
};

static uint8_t tok_ascii_lower(uint8_t c)
{
    return (c >= 'A' && c <= 'Z') ? (uint8_t)(c - 'A' + 'a') : c;
}

static uint32_t tok_match_contraction(
    const char *text, uint32_t text_bytes, uint32_t pos, uint32_t *bytes_out)
{
    uint8_t c1;
    uint8_t c2;
    if (bytes_out == 0 || pos + 1u >= text_bytes || text[pos] != '\'')
        return 0u;
    c1 = tok_ascii_lower((uint8_t)text[pos + 1u]);
    if (c1 == 's' || c1 == 't') {
        *bytes_out = 2u;
        return 1u;
    }
    if (c1 == 'm' || c1 == 'd') {
        *bytes_out = 2u;
        return 1u;
    }
    if (pos + 2u >= text_bytes)
        return 0u;
    c2 = tok_ascii_lower((uint8_t)text[pos + 2u]);
    if (c1 == 'l' && c2 == 'l') {
        *bytes_out = 3u;
        return 1u;
    }
    if (c2 == 'e' && (c1 == 'r' || c1 == 'v')) {
        *bytes_out = 3u;
        return 1u;
    }
    return 0u;
}

static uint32_t SparkTokenizerCodepointClass(
    const char *text, uint32_t text_bytes, uint32_t position, uint32_t *length_out)
{
    uint8_t lead;
    uint32_t val = 0u;
    uint32_t low = 0u;
    uint32_t high = SPARK_UNICODE_CLASS_RANGE_COUNT;
    if (position >= text_bytes) {
        *length_out = 0u;
        return 0u;
    }
    lead = (uint8_t)text[position];
    if (lead < 0x80u) {
        uint8_t k = TOK_ASCII_CLASS[lead];
        *length_out = 1u;
        if (k == SPARK_UNICODE_CLASS_OTHER && lead > 0x20u && lead < 0x7Fu)
            return SPARK_UNICODE_CLASS_PUNCTUATION;
        return k;
    }
    *length_out = SparkUnicodeDecodeUtf8((const uint8_t *)text, text_bytes, position, &val);
    if (*length_out == 0u)
        return 0u;
    while (low < high) {
        uint32_t mid = low + (high - low) / 2u;
        if (g_spark_unicode_class_ranges[mid][0] <= val)
            low = mid + 1u;
        else
            high = mid;
    }
    if (low > 0u && g_spark_unicode_class_ranges[low - 1u][1] >= val)
        return g_spark_unicode_class_ranges[low - 1u][2];
    return SPARK_UNICODE_CLASS_OTHER;
}

static uint32_t tok_scan_class_run(
    const char *text, uint32_t text_bytes, uint32_t pos, TokClassScan *sc)
{
    uint32_t count = 0u;
    uint32_t last_start = pos;
    while (pos < text_bytes && count < sc->max_cps) {
        uint32_t len = 0u;
        uint32_t k = SparkTokenizerCodepointClass(text, text_bytes, pos, &len);
        if (k == 0u)
            return 0u;
        if ((sc->mask & (1u << k)) == 0u)
            break;
        last_start = pos;
        pos += len;
        count += 1u;
    }
    sc->end = pos;
    sc->last_start = last_start;
    return 1u;
}

static uint32_t tok_match_cs_contraction(
    const char *text, uint32_t text_bytes, uint32_t pos, uint32_t *bytes_out)
{
    static const char *const sfx[7] = {"s", "t", "re", "ve", "m", "ll", "d"};
    uint32_t i;
    if (pos >= text_bytes || text[pos] != '\'')
        return 0u;
    for (i = 0u; i < 7u; ++i) {
        uint32_t n = (uint32_t)strlen(sfx[i]);
        if (n <= text_bytes - pos - 1u && memcmp(text + pos + 1u, sfx[i], n) == 0) {
            *bytes_out = n + 1u;
            return 1u;
        }
    }
    return 0u;
}

static uint32_t tok_regex_class_mask(uint32_t klass)
{
    uint32_t other = (1u << SPARK_UNICODE_CLASS_OTHER) |
        (1u << SPARK_UNICODE_CLASS_MARK) | (1u << SPARK_UNICODE_CLASS_PUNCTUATION);
    if (klass == SPARK_UNICODE_CLASS_LETTER ||
        klass == SPARK_UNICODE_CLASS_NUMBER ||
        klass == SPARK_UNICODE_CLASS_SPACE)
        return 1u << klass;
    return other;
}

static uint32_t tok_next_regex_piece(
    TokTextSpan src, uint32_t pos, TokPieceOut *out)
{
    uint32_t klass;
    uint32_t len = 0u;
    uint32_t cur = pos;
    TokClassScan sc;
    if (src.text == 0 || out == 0 || pos >= src.bytes)
        return 0u;
    out->start = pos;
    out->bytes = 0u;
    if (tok_match_cs_contraction(src.text, src.bytes, pos, &out->bytes))
        return 1u;
    klass = SparkTokenizerCodepointClass(src.text, src.bytes, pos, &len);
    if (klass == 0u)
        return 0u;
    if (src.text[pos] == ' ' && pos + 1u < src.bytes) {
        uint32_t nlen = 0u;
        uint32_t nk = SparkTokenizerCodepointClass(src.text, src.bytes, pos + 1u, &nlen);
        if (nk == 0u)
            return 0u;
        if (nk != SPARK_UNICODE_CLASS_SPACE) {
            cur = pos + 1u;
            klass = nk;
        }
    }
    sc = (TokClassScan){tok_regex_class_mask(klass), UINT32_MAX, 0u, 0u};
    if (!tok_scan_class_run(src.text, src.bytes, cur, &sc))
        return 0u;
    if (klass == SPARK_UNICODE_CLASS_SPACE && sc.end < src.bytes && sc.last_start > pos)
        sc.end = sc.last_start;
    out->bytes = sc.end - pos;
    return out->bytes != 0u ? 1u : 0u;
}

static uint32_t tok_match_folded_contraction(
    const char *text, uint32_t text_bytes, uint32_t pos, uint32_t *bytes_out)
{
    if (pos + 2u < text_bytes && text[pos] == '\'' &&
        (uint8_t)text[pos + 1u] == 0xC5u && (uint8_t)text[pos + 2u] == 0xBFu) {
        *bytes_out = 3u;
        return 1u;
    }
    return tok_match_contraction(text, text_bytes, pos, bytes_out);
}

static uint32_t tok_scan_space_piece(
    const char *text, uint32_t text_bytes, uint32_t pos, uint32_t *bytes_out)
{
    TokClassScan sc = {1u << SPARK_UNICODE_CLASS_SPACE, UINT32_MAX, 0u, 0u};
    uint32_t nl;
    uint32_t stop;
    if (!tok_scan_class_run(text, text_bytes, pos, &sc))
        return 0u;
    nl = sc.end;
    while (nl > pos && text[nl - 1u] != '\r' && text[nl - 1u] != '\n')
        nl -= 1u;
    if (nl > pos)
        stop = nl;
    else if (sc.end < text_bytes && sc.last_start > pos)
        stop = sc.last_start;
    else
        stop = sc.end;
    *bytes_out = stop - pos;
    return 1u;
}

static uint32_t tok_scan_symbol_crlf(
    TokTextSpan src, uint32_t pos, uint32_t scan_from, uint32_t sym_mask, uint32_t *bytes_out)
{
    TokClassScan sc = {sym_mask, UINT32_MAX, 0u, 0u};
    if (!tok_scan_class_run(src.text, src.bytes, scan_from, &sc))
        return 0u;
    while (sc.end < src.bytes && (src.text[sc.end] == '\r' || src.text[sc.end] == '\n'))
        sc.end += 1u;
    *bytes_out = sc.end - pos;
    return 1u;
}

static int32_t tok_can_prefix_word(uint8_t lead, uint32_t k)
{
    if (lead == '\r' || lead == '\n')
        return 0;
    return k != SPARK_UNICODE_CLASS_NUMBER ? 1 : 0;
}

static uint32_t tok_scan_mask_len(
    TokTextSpan src, uint32_t pos, uint32_t from, uint32_t mask, uint32_t max_cps)
{
    TokClassScan sc = {mask, max_cps, 0u, 0u};
    if (!tok_scan_class_run(src.text, src.bytes, from, &sc))
        return 0u;
    return sc.end - pos;
}

static uint32_t tok_peek_two_classes(
    TokTextSpan src, uint32_t pos, uint32_t *len_out, uint32_t *nk_out)
{
    uint32_t k = SparkTokenizerCodepointClass(src.text, src.bytes, pos, len_out);
    uint32_t nlen = 0u;
    *nk_out = 0u;
    if (k == 0u)
        return 0u;
    if (pos + *len_out < src.bytes) {
        *nk_out = SparkTokenizerCodepointClass(src.text, src.bytes, pos + *len_out, &nlen);
        if (*nk_out == 0u)
            return 0u;
    }
    return k;
}

static int32_t tok_ext_is_letter_start(uint32_t lmask, uint32_t k, uint32_t nk, uint8_t lead)
{
    if ((lmask & (1u << k)) != 0u)
        return 1;
    return (tok_can_prefix_word(lead, k) && (lmask & (1u << nk)) != 0u) ? 1 : 0;
}

static uint32_t tok_ext_tail_piece(
    TokTextSpan src, uint32_t pos, uint32_t smask, uint32_t k, uint32_t nk)
{
    uint32_t bytes = 0u;
    uint8_t lead = (uint8_t)src.text[pos];
    int32_t sym_hit = ((smask & (1u << k)) != 0u ||
        (lead == ' ' && (smask & (1u << nk)) != 0u)) ? 1 : 0;
    if (sym_hit != 0)
        return tok_scan_symbol_crlf(src, pos, lead == ' ' ? pos + 1u : pos, smask, &bytes)
            ? bytes : 0u;
    if (k == SPARK_UNICODE_CLASS_SPACE && tok_scan_space_piece(src.text, src.bytes, pos, &bytes))
        return bytes;
    return 0u;
}

static uint32_t tok_next_ext_piece(
    TokTextSpan src, uint32_t pos, uint32_t digit_max, uint32_t marks_letters, TokPieceOut *out)
{
    uint32_t lmask = (1u << SPARK_UNICODE_CLASS_LETTER) |
        (marks_letters != 0u ? (1u << SPARK_UNICODE_CLASS_MARK) : 0u);
    uint32_t smask = (1u << SPARK_UNICODE_CLASS_OTHER) | (1u << SPARK_UNICODE_CLASS_PUNCTUATION) |
        (marks_letters != 0u ? 0u : (1u << SPARK_UNICODE_CLASS_MARK));
    uint32_t len = 0u;
    uint32_t nk = 0u;
    uint32_t k;
    if (src.text == 0 || out == 0 || pos >= src.bytes)
        return 0u;
    out->start = pos;
    out->bytes = 0u;
    if (tok_match_folded_contraction(src.text, src.bytes, pos, &out->bytes))
        return 1u;
    k = tok_peek_two_classes(src, pos, &len, &nk);
    if (k == 0u)
        return 0u;
    if (tok_ext_is_letter_start(lmask, k, nk, (uint8_t)src.text[pos])) {
        uint32_t from = (lmask & (1u << k)) != 0u ? pos : pos + len;
        out->bytes = tok_scan_mask_len(src, pos, from, lmask, UINT32_MAX);
        return out->bytes != 0u ? 1u : 0u;
    }
    if (k == SPARK_UNICODE_CLASS_NUMBER) {
        out->bytes = tok_scan_mask_len(src, pos, pos, 1u << SPARK_UNICODE_CLASS_NUMBER, digit_max);
        return out->bytes != 0u ? 1u : 0u;
    }
    out->bytes = tok_ext_tail_piece(src, pos, smask, k, nk);
    return out->bytes != 0u ? 1u : 0u;
}

static uint32_t tok_letter_case(uint32_t value)
{
    uint32_t low = 0u;
    uint32_t high = SPARK_UNICODE_CASE_RANGE_COUNT;
    while (low < high) {
        uint32_t mid = low + (high - low) / 2u;
        if (g_spark_unicode_case_ranges[mid][0] <= value)
            low = mid + 1u;
        else
            high = mid;
    }
    if (low > 0u && g_spark_unicode_case_ranges[low - 1u][1] >= value)
        return g_spark_unicode_case_ranges[low - 1u][2];
    return 0u;
}

static uint32_t tok_cased_letter_bits(uint32_t k, uint32_t val)
{
    if (k == SPARK_UNICODE_CLASS_MARK)
        return SPARK_TOKENIZER_CASED_SET_UPPER | SPARK_TOKENIZER_CASED_SET_LOWER;
    if (k != SPARK_UNICODE_CLASS_LETTER)
        return 0u;
    {
        uint32_t lc = tok_letter_case(val);
        uint32_t up = lc != SPARK_UNICODE_CASE_LOWER ? SPARK_TOKENIZER_CASED_SET_UPPER : 0u;
        uint32_t lo = lc != SPARK_UNICODE_CASE_UPPER ? SPARK_TOKENIZER_CASED_SET_LOWER : 0u;
        return up | lo;
    }
}

static uint32_t tok_cased_flags(
    const char *text, uint32_t text_bytes, uint32_t pos, uint32_t *len_out)
{
    uint32_t k = SparkTokenizerCodepointClass(text, text_bytes, pos, len_out);
    uint32_t val = 0u;
    uint32_t flags = SPARK_TOKENIZER_CASED_VALID;
    if (k == 0u)
        return 0u;
    val = (uint8_t)text[pos];
    if (val >= 0x80u && SparkUnicodeDecodeUtf8((const uint8_t *)text, text_bytes, pos, &val) == 0u)
        return 0u;
    flags |= tok_cased_letter_bits(k, val);
    flags |= (k == SPARK_UNICODE_CLASS_NUMBER) ? SPARK_TOKENIZER_CASED_NUMBER : 0u;
    flags |= (k == SPARK_UNICODE_CLASS_SPACE) ? SPARK_TOKENIZER_CASED_SPACE : 0u;
    if (k != SPARK_UNICODE_CLASS_LETTER && k != SPARK_UNICODE_CLASS_NUMBER) {
        flags |= (val != '\r' && val != '\n') ? SPARK_TOKENIZER_CASED_PREFIX : 0u;
        flags |= (k != SPARK_UNICODE_CLASS_SPACE) ? SPARK_TOKENIZER_CASED_SYMBOL : 0u;
    }
    return flags;
}

static uint32_t tok_cased_run(
    TokTextSpan src, uint32_t pos, uint32_t set_mask, uint32_t *end_out, uint32_t *last_low_out)
{
    *last_low_out = 0u;
    while (pos < src.bytes) {
        uint32_t len = 0u;
        uint32_t f = tok_cased_flags(src.text, src.bytes, pos, &len);
        if (f == 0u)
            return 0u;
        if ((f & set_mask) == 0u)
            break;
        pos += len;
        if ((f & SPARK_TOKENIZER_CASED_SET_LOWER) != 0u)
            *last_low_out = pos;
    }
    *end_out = pos;
    return 1u;
}

static uint32_t tok_cased_letters(
    TokTextSpan src, uint32_t start, uint32_t lower_req, uint32_t *end_out)
{
    uint32_t up_end = 0u;
    uint32_t low_end = 0u;
    uint32_t last_low = 0u;
    uint32_t unused = 0u;
    uint32_t len = 0u;
    uint32_t f = 0u;
    if (start >= src.bytes)
        return 1u;
    if (!tok_cased_run(src, start, SPARK_TOKENIZER_CASED_SET_UPPER, &up_end, &last_low))
        return 0u;
    if (up_end < src.bytes) {
        f = tok_cased_flags(src.text, src.bytes, up_end, &len);
        if (f == 0u)
            return 0u;
    }
    if (lower_req == 0u && up_end == start)
        return 1u;
    if ((f & SPARK_TOKENIZER_CASED_SET_LOWER) != 0u) {
        if (!tok_cased_run(src, up_end, SPARK_TOKENIZER_CASED_SET_LOWER, &low_end, &unused))
            return 0u;
        *end_out = low_end;
        return 2u;
    }
    if (lower_req != 0u) {
        if (last_low == 0u)
            return 1u;
        *end_out = last_low;
        return 2u;
    }
    *end_out = up_end;
    return 2u;
}

static uint32_t tok_scan_phrase_words(TokTextSpan src, uint32_t cur)
{
    while (cur < src.bytes) {
        uint32_t llen = 0u;
        if (SparkTokenizerCodepointClass(src.text, src.bytes, cur, &llen) !=
            SPARK_UNICODE_CLASS_LETTER)
            break;
        cur += llen;
        while (cur < src.bytes) {
            uint32_t mlen = 0u;
            if (SparkTokenizerCodepointClass(src.text, src.bytes, cur, &mlen) !=
                SPARK_UNICODE_CLASS_MARK)
                break;
            cur += mlen;
        }
        if (cur + 1u < src.bytes && src.text[cur] == ' ') {
            uint32_t alen = 0u;
            if (SparkTokenizerCodepointClass(src.text, src.bytes, cur + 1u, &alen) ==
                SPARK_UNICODE_CLASS_LETTER)
                cur += 1u;
        }
    }
    return cur;
}

static uint32_t tok_scan_phrase_sym(
    TokTextSpan src, uint32_t pos, uint32_t from, uint32_t smask, uint32_t *bytes_out)
{
    TokClassScan sc = {smask, UINT32_MAX, 0u, 0u};
    if (!tok_scan_class_run(src.text, src.bytes, from, &sc))
        return 0u;
    if (sc.end < src.bytes) {
        char ch = src.text[sc.end];
        if (ch == '\r' || ch == '\n' || ch == '/')
            sc.end += 1u;
    }
    *bytes_out = sc.end - pos;
    return 1u;
}

static uint32_t tok_next_phrase_piece(TokTextSpan src, uint32_t pos, TokPieceOut *out)
{
    uint32_t smask = (1u << SPARK_UNICODE_CLASS_OTHER) |
        (1u << SPARK_UNICODE_CLASS_PUNCTUATION) | (1u << SPARK_UNICODE_CLASS_MARK);
    uint32_t len = 0u;
    uint32_t nk = 0u;
    uint32_t k;
    if (src.text == 0 || out == 0 || pos >= src.bytes)
        return 0u;
    out->start = pos;
    out->bytes = 0u;
    if (tok_match_folded_contraction(src.text, src.bytes, pos, &out->bytes))
        return 1u;
    k = tok_peek_two_classes(src, pos, &len, &nk);
    uint8_t lead;
    if (k == 0u)
        return 0u;
    lead = (uint8_t)src.text[pos];
    if (k == SPARK_UNICODE_CLASS_LETTER ||
        (tok_can_prefix_word(lead, k) && nk == SPARK_UNICODE_CLASS_LETTER)) {
        uint32_t from = k == SPARK_UNICODE_CLASS_LETTER ? pos : pos + len;
        out->bytes = tok_scan_phrase_words(src, from) - pos;
        return 1u;
    }
    if (k == SPARK_UNICODE_CLASS_NUMBER) {
        out->bytes = len;
        return 1u;
    }
    if ((smask & (1u << k)) != 0u || (lead == ' ' && (smask & (1u << nk)) != 0u))
        return tok_scan_phrase_sym(
            src, pos, (smask & (1u << k)) != 0u ? pos : pos + 1u, smask, &out->bytes);
    return k == SPARK_UNICODE_CLASS_SPACE
        ? tok_scan_space_piece(src.text, src.bytes, pos, &out->bytes) : 0u;
}

static uint32_t tok_extend_cased_words(
    TokTextSpan src, uint32_t mode, uint32_t lower_req, uint32_t *end_inout)
{
    uint32_t end = *end_inout;
    uint32_t contr = 0u;
    while ((mode & 1u) != 0u && end + 1u < src.bytes && src.text[end] == ' ') {
        uint32_t wend = 0u;
        uint32_t w = tok_cased_letters(src, end + 1u, lower_req, &wend);
        if (w == 0u)
            return 0u;
        if (w != 2u)
            break;
        end = wend;
    }
    if ((mode & 2u) == 0u && tok_match_folded_contraction(src.text, src.bytes, end, &contr))
        end += contr;
    *end_inout = end;
    return 1u;
}

static int32_t tok_is_slash_crlf(char ch)
{
    return (ch == '\r' || ch == '\n' || ch == '/') ? 1 : 0;
}

static uint32_t tok_try_cased_alt(
    TokTextSpan src, uint32_t pfx_start, uint32_t mode, uint32_t lower_req, TokPieceOut *out)
{
    uint32_t start = pfx_start;
    for (;;) {
        uint32_t end = 0u;
        uint32_t m = tok_cased_letters(src, start, lower_req, &end);
        if (m == 0u)
            return 0u;
        if (m == 2u) {
            if (!tok_extend_cased_words(src, mode, lower_req, &end))
                return 0u;
            out->bytes = end - out->start;
            return 2u;
        }
        if (start == out->start)
            return 1u;
        start = out->start;
    }
}

static uint32_t tok_scan_cased_sym_loop(TokTextSpan src, uint32_t start, uint32_t *end_out)
{
    uint32_t end = start;
    while (end < src.bytes) {
        uint32_t nlen = 0u;
        uint32_t nf = tok_cased_flags(src.text, src.bytes, end, &nlen);
        if (nf == 0u)
            return 0u;
        if ((nf & SPARK_TOKENIZER_CASED_SYMBOL) == 0u)
            break;
        end += nlen;
    }
    while (end < src.bytes && tok_is_slash_crlf(src.text[end]))
        end += 1u;
    *end_out = end;
    return 1u;
}

static uint32_t tok_scan_cased_symbols(
    TokTextSpan src, uint32_t pos, uint32_t flags, uint32_t *bytes_out)
{
    uint32_t start = pos;
    uint32_t end = 0u;
    if (src.text[pos] == ' ' && pos + 1u < src.bytes) {
        uint32_t nlen = 0u;
        uint32_t nf = tok_cased_flags(src.text, src.bytes, pos + 1u, &nlen);
        if (nf == 0u)
            return 0u;
        if ((nf & SPARK_TOKENIZER_CASED_SYMBOL) != 0u)
            start = pos + 1u;
    }
    if (start == pos && (flags & SPARK_TOKENIZER_CASED_SYMBOL) == 0u)
        return 1u;
    if (!tok_scan_cased_sym_loop(src, start, &end))
        return 0u;
    *bytes_out = end - pos;
    return 2u;
}

static uint32_t tok_right_digit_end(
    TokTextSpan src, uint32_t next, uint32_t nd_flags, uint32_t *end_out);

static uint32_t tok_scan_cased_number(
    TokTextSpan src, uint32_t pos, uint32_t len, uint32_t mode, uint32_t *bytes_out)
{
    uint32_t end = 0u;
    if ((mode & 4u) != 0u) {
        if (!tok_right_digit_end(src, pos + len, 1u, &end))
            return 0u;
        *bytes_out = end - pos;
        return 1u;
    }
    *bytes_out = tok_scan_mask_len(
        src, pos, pos, 1u << SPARK_UNICODE_CLASS_NUMBER, (mode & 2u) != 0u ? 1u : 3u);
    return *bytes_out != 0u ? 1u : 0u;
}

static uint32_t tok_next_cased_piece(
    TokTextSpan src, uint32_t pos, uint32_t mode, TokPieceOut *out)
{
    uint32_t len = 0u;
    uint32_t flags;
    uint32_t pfx;
    uint32_t alt;
    uint32_t sym_rc;
    if (src.text == 0 || out == 0 || pos >= src.bytes)
        return 0u;
    out->start = pos;
    out->bytes = 0u;
    flags = tok_cased_flags(src.text, src.bytes, pos, &len);
    if (flags == 0u)
        return 0u;
    pfx = (flags & SPARK_TOKENIZER_CASED_PREFIX) != 0u ? pos + len : pos;
    for (alt = 0u; alt < 2u; ++alt) {
        uint32_t rc = tok_try_cased_alt(src, pfx, mode, alt == 0u ? 1u : 0u, out);
        if (rc == 0u)
            return 0u;
        if (rc == 2u)
            return 1u;
    }
    if ((flags & SPARK_TOKENIZER_CASED_NUMBER) != 0u)
        return tok_scan_cased_number(src, pos, len, mode, &out->bytes);
    sym_rc = tok_scan_cased_symbols(src, pos, flags, &out->bytes);
    if (sym_rc != 1u)
        return sym_rc == 2u ? 1u : 0u;
    return (flags & SPARK_TOKENIZER_CASED_SPACE) != 0u
        ? tok_scan_space_piece(src.text, src.bytes, pos, &out->bytes) : 0u;
}

static SparkStatus tok_append_metaspace_cp(
    const SparkTokenizer *tok, TokTextSpan seg, uint32_t cp,
    SparkTokenizerWorkspace *ws, uint32_t *sym_count)
{
    uint32_t tid = 0u;
    uint32_t i;
    SparkStatus st = (cp == (uint32_t)' ')
        ? tok_find_token_id(tok, SPARK_TOKENIZER_METASPACE_TEXT,
            SPARK_TOKENIZER_METASPACE_BYTES, &tid)
        : tok_find_token_id(tok, seg.text, seg.bytes, &tid);
    if (st == SPARK_STATUS_OK) {
        if (*sym_count >= ws->maximum_symbol_count)
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        ws->symbol_token_ids[(*sym_count)++] = tid;
        return SPARK_STATUS_OK;
    }
    for (i = 0u; i < seg.bytes; ++i) {
        tid = tok->byte_fallback != 0u
            ? tok->byte_token_ids[(uint8_t)seg.text[i]] : SPARK_TOKENIZER_NO_TOKEN_ID;
        if (tid == SPARK_TOKENIZER_NO_TOKEN_ID && tok->has_unk_token != 0u) {
            tid = tok->unk_token_id;
            i = seg.bytes - 1u;
        }
        if (tid == SPARK_TOKENIZER_NO_TOKEN_ID)
            return SPARK_STATUS_NOT_FOUND;
        if (*sym_count >= ws->maximum_symbol_count)
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        ws->symbol_token_ids[(*sym_count)++] = tid;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus tok_encode_metaspace_seg(
    const SparkTokenizer *tok, TokTextSpan src,
    SparkTokenizerWorkspace *ws, SparkTokenizerEncoding *enc)
{
    uint32_t pos = 0u;
    uint32_t sym_count = 0u;
    TokIdSpan out;
    SparkStatus st;
    ws->merge_heap_count = 0u;
    while (pos < src.bytes) {
        uint32_t start = pos;
        uint32_t cp = 0u;
        if (tok_read_utf8_cp(src.text, src.bytes, &pos, &cp) == 0u) {
            enc->invalid_segment_count += 1u;
            return SPARK_STATUS_PARSE_ERROR;
        }
        st = tok_append_metaspace_cp(
            tok, (TokTextSpan){src.text + start, pos - start}, cp, ws, &sym_count);
        if (st != SPARK_STATUS_OK) {
            if (st == SPARK_STATUS_NOT_FOUND)
                enc->invalid_segment_count += 1u;
            return st;
        }
    }
    tok_init_sym_links(ws, sym_count);
    if (sym_count == 0u)
        return SPARK_STATUS_OK;
    out = (TokIdSpan){ws->symbol_token_ids, ws->maximum_symbol_count, 0u, 0u};
    st = tok_merge_symbols(tok, ws, sym_count, &out);
    if (st != SPARK_STATUS_OK)
        return st;
    return tok_emit_id_list(enc, ws->symbol_token_ids, out.count);
}

#endif
