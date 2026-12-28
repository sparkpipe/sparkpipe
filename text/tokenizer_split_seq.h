#ifndef SPARKPIPE_TOKENIZER_SPLIT_SEQ_H
#define SPARKPIPE_TOKENIZER_SPLIT_SEQ_H

#include "tokenizer_split_regex.h"

#define SPARK_TOKENIZER_SEQUENCE_DIGIT_GROUP 3u

static uint32_t tok_seq_class_at(
    const char *text, uint32_t end, uint32_t pos, uint32_t *next_out, uint32_t *cp_out)
{
    uint32_t len = 0u;
    uint32_t cp;
    uint32_t k = SparkTokenizerCodepointClass(text, end, pos, &len);
    if (k == 0u)
        return 0u;
    cp = (uint8_t)text[pos];
    if (len > 1u)
        (void)SparkUnicodeDecodeUtf8((const uint8_t *)text, end, pos, &cp);
    *next_out = pos + len;
    *cp_out = cp;
    return k;
}

static uint32_t tok_is_ideo_or_kana(uint32_t cp)
{
    if (cp >= 0x4E00u && cp <= 0x9FA5u)
        return 1u;
    return (cp >= 0x3040u && cp <= 0x30FFu) ? 1u : 0u;
}

static uint32_t tok_seq_scan_mask(
    const char *text, uint32_t end, uint32_t pos, uint32_t class_mask)
{
    uint32_t next = 0u;
    uint32_t cp = 0u;
    while (pos < end && (class_mask & (1u << tok_seq_class_at(text, end, pos, &next, &cp))) != 0u)
        pos = next;
    return pos;
}

static int32_t tok_is_ascii_alpha(uint32_t cp)
{
    return ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) ? 1 : 0;
}

static uint32_t tok_seq_space_end(const char *text, uint32_t end, uint32_t pos)
{
    uint32_t run_end = tok_seq_scan_mask(text, end, pos, 1u << SPARK_UNICODE_CLASS_SPACE);
    uint32_t last_start = pos;
    uint32_t last_nl = 0u;
    uint32_t cur;
    uint32_t next = 0u;
    uint32_t cp = 0u;
    for (cur = pos; cur < run_end; cur = next) {
        last_start = cur;
        if (text[cur] == '\r' || text[cur] == '\n')
            last_nl = cur + 1u;
        (void)tok_seq_class_at(text, end, cur, &next, &cp);
    }
    if (last_nl != 0u)
        return last_nl;
    return (run_end == end || last_start == pos) ? run_end : last_start;
}

static int32_t tok_seq_can_prefix_letter(uint32_t cp, uint32_t k)
{
    if (cp == '\r' || cp == '\n')
        return 0;
    return (k != SPARK_UNICODE_CLASS_LETTER && k != SPARK_UNICODE_CLASS_PUNCTUATION) ? 1 : 0;
}

static uint32_t tok_seq_punct_run_end(TokTextSpan seg, uint32_t cur)
{
    uint32_t run_end = tok_seq_scan_mask(seg.text, seg.bytes, cur,
        1u << SPARK_UNICODE_CLASS_PUNCTUATION);
    if (run_end <= cur)
        return 0u;
    while (run_end < seg.bytes && (seg.text[run_end] == '\r' || seg.text[run_end] == '\n'))
        run_end += 1u;
    return run_end;
}

static uint32_t tok_seq_match_at(const char *text, uint32_t end, uint32_t pos)
{
    uint32_t next = 0u;
    uint32_t after = 0u;
    uint32_t cp = 0u;
    uint32_t fol = 0u;
    uint32_t lmask = (1u << SPARK_UNICODE_CLASS_LETTER) | (1u << SPARK_UNICODE_CLASS_MARK);
    uint32_t k = tok_seq_class_at(text, end, pos, &next, &cp);
    uint32_t nk = next < end ? tok_seq_class_at(text, end, next, &after, &fol) : 0u;
    uint32_t run_end;
    int32_t ascii_punct = (cp < 0x80u && k == SPARK_UNICODE_CLASS_PUNCTUATION) ? 1 : 0;
    if (ascii_punct != 0 && next < end && tok_is_ascii_alpha(fol)) {
        run_end = next;
        while (run_end < end && tok_is_ascii_alpha((uint8_t)text[run_end]))
            run_end += 1u;
        return run_end;
    }
    if (tok_seq_can_prefix_letter(cp, k) && (lmask & (1u << nk)) != 0u)
        return tok_seq_scan_mask(text, end, next, lmask);
    if ((lmask & (1u << k)) != 0u)
        return tok_seq_scan_mask(text, end, pos, lmask);
    run_end = tok_seq_punct_run_end((TokTextSpan){text, end},
        (cp == ' ' && nk == SPARK_UNICODE_CLASS_PUNCTUATION) ? next : pos);
    if (run_end != 0u)
        return run_end;
    return k == SPARK_UNICODE_CLASS_SPACE ? tok_seq_space_end(text, end, pos) : 0u;
}

static uint32_t tok_is_decimal_digit(uint32_t cp)
{
    static const uint32_t nd10[70] = {
        0x660u, 0x6F0u, 0x7C0u, 0x966u, 0x9E6u, 0xA66u, 0xAE6u, 0xB66u, 0xBE6u, 0xC66u,
        0xCE6u, 0xD66u, 0xDE6u, 0xE50u, 0xED0u, 0xF20u, 0x1040u, 0x1090u, 0x17E0u, 0x1810u,
        0x1946u, 0x19D0u, 0x1A80u, 0x1A90u, 0x1B50u, 0x1BB0u, 0x1C40u, 0x1C50u, 0xA620u, 0xA8D0u,
        0xA900u, 0xA9D0u, 0xA9F0u, 0xAA50u, 0xABF0u, 0xFF10u, 0x104A0u, 0x10D30u, 0x10D40u, 0x11066u,
        0x110F0u, 0x11136u, 0x111D0u, 0x112F0u, 0x11450u, 0x114D0u, 0x11650u, 0x116C0u, 0x116D0u, 0x116DAu,
        0x11730u, 0x118E0u, 0x11950u, 0x11BF0u, 0x11C50u, 0x11D50u, 0x11DA0u, 0x11F50u, 0x16130u, 0x16A60u,
        0x16AC0u, 0x16B50u, 0x16D70u, 0x1CCF0u, 0x1E140u, 0x1E2F0u, 0x1E4F0u, 0x1E5F1u, 0x1E950u, 0x1FBF0u,
    };
    uint32_t lo = 0u;
    uint32_t hi = 70u;
    if (cp < 0x80u)
        return (cp >= '0' && cp <= '9') ? 1u : 0u;
    if (cp >= 0x1D7CEu && cp <= 0x1D7FFu)
        return 1u;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1u;
        if (nd10[mid] <= cp)
            lo = mid + 1u;
        else
            hi = mid;
    }
    return (lo > 0u && cp - nd10[lo - 1u] < 10u) ? 1u : 0u;
}

static uint32_t tok_right_digit_end(
    TokTextSpan src, uint32_t next, uint32_t nd_flags, uint32_t *end_out)
{
    uint32_t nd_only = (nd_flags & 2u) != 0u ? 1u : 0u;
    uint32_t is_nd = nd_flags & 1u;
    uint32_t count = 1u;
    uint32_t ends[3] = {next, next, next};
    uint32_t cur = next;
    while (cur < src.bytes) {
        uint32_t cp = 0u;
        uint32_t step_next = 0u;
        uint32_t k = tok_seq_class_at(src.text, src.bytes, cur, &step_next, &cp);
        if (k == 0u)
            return 0u;
        if (k != SPARK_UNICODE_CLASS_NUMBER)
            break;
        if (nd_only != 0u && tok_is_decimal_digit(cp) != is_nd)
            break;
        if (count < 3u)
            ends[count] = step_next;
        count += 1u;
        cur = step_next;
    }
    *end_out = (nd_only == 0u || is_nd != 0u) ? ends[(count - 1u) % 3u] : cur;
    return 1u;
}

static uint32_t tok_digit_seq_piece(
    TokTextSpan src, uint32_t pos, uint32_t next, uint32_t cp, uint32_t right_digits)
{
    uint32_t bound = next;
    uint32_t i;
    if (right_digits != 0u) {
        if (!tok_right_digit_end(src, next, 2u | tok_is_decimal_digit(cp), &bound))
            return 0u;
        return bound - pos;
    }
    for (i = 1u; i < SPARK_TOKENIZER_SEQUENCE_DIGIT_GROUP && bound < src.bytes; ++i) {
        uint32_t n2 = 0u;
        if (tok_seq_class_at(src.text, src.bytes, bound, &n2, &cp) !=
            SPARK_UNICODE_CLASS_NUMBER)
            break;
        bound = n2;
    }
    return bound - pos;
}

static uint32_t tok_next_digit_ideo_piece(
    TokTextSpan src, uint32_t pos, uint32_t right_digits, TokPieceOut *out)
{
    uint32_t next = 0u;
    uint32_t cp = 0u;
    uint32_t bound;
    uint32_t cur;
    uint32_t ideo;
    uint32_t k = tok_seq_class_at(src.text, src.bytes, pos, &next, &cp);
    if (k == 0u)
        return 0u;
    out->start = pos;
    if (k == SPARK_UNICODE_CLASS_NUMBER) {
        out->bytes = tok_digit_seq_piece(src, pos, next, cp, right_digits);
        return out->bytes != 0u ? 1u : 0u;
    }
    ideo = tok_is_ideo_or_kana(cp);
    bound = next;
    while (bound < src.bytes) {
        uint32_t n2 = 0u;
        k = tok_seq_class_at(src.text, src.bytes, bound, &n2, &cp);
        if (k == 0u)
            return 0u;
        if (k == SPARK_UNICODE_CLASS_NUMBER || tok_is_ideo_or_kana(cp) != ideo)
            break;
        bound = n2;
    }
    cur = tok_seq_match_at(src.text, bound, pos);
    if (cur == 0u) {
        cur = next;
        while (cur < bound && tok_seq_match_at(src.text, bound, cur) == 0u)
            (void)tok_seq_class_at(src.text, bound, cur, &cur, &cp);
    }
    out->bytes = cur - pos;
    return 1u;
}

static uint32_t tok_newline_run_at(const char *text, uint32_t bytes, uint32_t pos)
{
    if (pos < bytes && text[pos] == '\n')
        return 1u;
    if (pos + 1u < bytes && text[pos] == '\r' && text[pos + 1u] == '\n')
        return 2u;
    return 0u;
}

static uint32_t tok_ideo_run_end(const char *text, uint32_t bytes, uint32_t pos)
{
    uint32_t next = 0u;
    uint32_t cp = 0u;
    uint32_t ideo;
    if (tok_seq_class_at(text, bytes, pos, &next, &cp) == 0u)
        return pos;
    ideo = tok_is_ideo_or_kana(cp);
    while (next < bytes) {
        uint32_t cur = 0u;
        if (tok_seq_class_at(text, bytes, next, &cur, &cp) == 0u || tok_is_ideo_or_kana(cp) != ideo)
            break;
        next = cur;
    }
    return next;
}

static uint32_t tok_newline_piece_end(const char *text, uint32_t bytes, uint32_t pos)
{
    for (;;) {
        uint32_t step = tok_newline_run_at(text, bytes, pos);
        if (step == 0u)
            break;
        pos += step;
    }
    while (pos < bytes && tok_newline_run_at(text, bytes, pos) == 0u)
        pos += 1u;
    return pos;
}

static uint32_t tok_scan_non_ideo_word(TokTextSpan src, uint32_t pos, uint32_t *end_out)
{
    uint32_t cur = pos;
    while (cur < src.bytes) {
        uint32_t next = 0u;
        uint32_t cp = 0u;
        uint32_t k = tok_seq_class_at(src.text, src.bytes, cur, &next, &cp);
        if (k == 0u)
            return 0u;
        if (k != SPARK_UNICODE_CLASS_LETTER || tok_is_ideo_or_kana(cp))
            break;
        cur = next;
        while (cur < src.bytes) {
            k = tok_seq_class_at(src.text, src.bytes, cur, &next, &cp);
            if (k == 0u)
                return 0u;
            if (k != SPARK_UNICODE_CLASS_MARK)
                break;
            cur = next;
        }
    }
    *end_out = cur;
    return cur > pos ? 2u : 1u;
}

static uint32_t tok_scan_ideo_run(TokTextSpan src, uint32_t pos, uint32_t cur, uint32_t *bytes_out)
{
    while (cur < src.bytes) {
        uint32_t next = 0u;
        uint32_t cp = 0u;
        if (tok_seq_class_at(src.text, src.bytes, cur, &next, &cp) == 0u)
            return 0u;
        if (!tok_is_ideo_or_kana(cp))
            break;
        cur = next;
    }
    *bytes_out = cur - pos;
    return 1u;
}

static uint32_t tok_scan_non_ideo_phrase(
    TokTextSpan src, uint32_t pos, uint32_t word_start, uint32_t *bytes_out)
{
    uint32_t cur = 0u;
    if (tok_scan_non_ideo_word(src, word_start, &cur) != 2u)
        return 0u;
    while (cur + 1u < src.bytes && src.text[cur] == ' ') {
        uint32_t wend = 0u;
        uint32_t w = tok_scan_non_ideo_word(src, cur + 1u, &wend);
        if (w == 0u)
            return 0u;
        if (w != 2u)
            break;
        cur = wend;
    }
    *bytes_out = cur - pos;
    return 1u;
}

static int32_t tok_is_plain_letter(uint32_t k, uint32_t cp)
{
    return (k == SPARK_UNICODE_CLASS_LETTER && !tok_is_ideo_or_kana(cp)) ? 1 : 0;
}

static uint32_t tok_scan_ideo_sym_tail(
    TokTextSpan src, uint32_t pos, uint32_t from, uint32_t smask, uint32_t *bytes_out)
{
    TokClassScan sc = {smask, UINT32_MAX, 0u, 0u};
    if (!tok_scan_class_run(src.text, src.bytes, from, &sc))
        return 0u;
    while (sc.end < src.bytes && tok_is_slash_crlf(src.text[sc.end]))
        sc.end += 1u;
    *bytes_out = sc.end - pos;
    return 1u;
}

typedef struct TokSeqLook2 {
	uint32_t k, next;
	uint32_t cp;
	uint32_t nk;
	uint32_t nend;
	uint32_t ncp;
} TokSeqLook2;

static int32_t tok_peek_seq_two(TokTextSpan src, uint32_t pos, TokSeqLook2 *lk)
{
    memset(lk, 0, sizeof(*lk));
    lk->k = tok_seq_class_at(src.text, src.bytes, pos, &lk->next, &lk->cp);
    if (lk->k == 0u)
        return 0;
    if (lk->next < src.bytes) {
        lk->nk = tok_seq_class_at(src.text, src.bytes, lk->next, &lk->nend, &lk->ncp);
        if (lk->nk == 0u)
            return 0;
    }
    return 1;
}

static uint32_t tok_ideo_num_or_sym(
    TokTextSpan src, uint32_t pos, const TokSeqLook2 *lk, uint32_t *bytes_out)
{
    uint32_t smask = (1u << SPARK_UNICODE_CLASS_OTHER) |
        (1u << SPARK_UNICODE_CLASS_PUNCTUATION) | (1u << SPARK_UNICODE_CLASS_MARK);
    if (lk->k == SPARK_UNICODE_CLASS_NUMBER) {
        uint32_t end = 0u;
        if (!tok_right_digit_end(src, lk->next, 1u, &end))
            return 0u;
        *bytes_out = end - pos;
        return 1u;
    }
    if ((smask & (1u << lk->k)) != 0u || (lk->cp == ' ' && (smask & (1u << lk->nk)) != 0u))
        return tok_scan_ideo_sym_tail(
            src, pos, (smask & (1u << lk->k)) != 0u ? pos : lk->next, smask, bytes_out);
    return lk->k == SPARK_UNICODE_CLASS_SPACE
        ? tok_scan_space_piece(src.text, src.bytes, pos, bytes_out) : 0u;
}

static uint32_t tok_next_ideo_phrase_piece(TokTextSpan src, uint32_t pos, TokPieceOut *out)
{
    TokSeqLook2 lk;
    int32_t ideo_hit;
    int32_t word_hit;
    if (src.text == 0 || out == 0 || pos >= src.bytes || !tok_peek_seq_two(src, pos, &lk))
        return 0u;
    out->start = pos;
    out->bytes = 0u;
    ideo_hit = (tok_is_ideo_or_kana(lk.cp) ||
        (lk.cp == ' ' && lk.nk != 0u && tok_is_ideo_or_kana(lk.ncp))) ? 1 : 0;
    if (ideo_hit != 0)
        return tok_scan_ideo_run(
            src, pos, tok_is_ideo_or_kana(lk.cp) ? lk.next : lk.nend, &out->bytes);
    word_hit = (tok_is_plain_letter(lk.k, lk.cp) ||
        (lk.cp == ' ' && tok_is_plain_letter(lk.nk, lk.ncp))) ? 1 : 0;
    if (word_hit != 0)
        return tok_scan_non_ideo_phrase(src, pos, lk.cp == ' ' ? lk.next : pos, &out->bytes);
    return tok_ideo_num_or_sym(src, pos, &lk, &out->bytes);
}

static uint32_t tok_next_cased_mode_piece(
    uint32_t mode, TokTextSpan src, uint32_t pos, TokPieceOut *out)
{
    uint32_t cased_flags = 0u;
    if (mode == SPARK_TOKENIZER_SPLIT_MODE_CASED_WORDS)
        cased_flags = 1u;
    else if (mode == SPARK_TOKENIZER_SPLIT_MODE_CASED_SINGLE_DIGIT)
        cased_flags = 2u;
    else if (mode == SPARK_TOKENIZER_SPLIT_MODE_CASED_RIGHT_DIGITS)
        cased_flags = 6u;
    return tok_next_cased_piece(src, pos, cased_flags, out);
}

static uint32_t tok_next_bounded_ext_piece(
    uint32_t mode, TokTextSpan src, uint32_t pos, uint32_t *bound, TokPieceOut *out)
{
    if (mode == SPARK_TOKENIZER_SPLIT_MODE_NEWLINE_LETTERS) {
        if (pos >= *bound)
            *bound = tok_newline_piece_end(src.text, src.bytes, pos);
        return tok_next_ext_piece((TokTextSpan){src.text, *bound}, pos, 1u, 0u, out);
    }
    if (pos >= *bound)
        *bound = tok_ideo_run_end(src.text, src.bytes, pos);
    if (*bound <= pos)
        return 0u;
    return tok_next_ext_piece((TokTextSpan){src.text, *bound}, pos, 1u, 0u, out);
}

static uint32_t tok_next_split_piece(
    uint32_t mode, TokTextSpan src, uint32_t pos, uint32_t *bound, TokPieceOut *out)
{
    if (mode == SPARK_TOKENIZER_SPLIT_MODE_NONE) {
        out->start = pos;
        out->bytes = src.bytes - pos;
        return 1u;
    }
    if (mode == SPARK_TOKENIZER_SPLIT_MODE_BYTE_LEVEL)
        return tok_next_regex_piece(src, pos, out);
    if (mode == SPARK_TOKENIZER_SPLIT_MODE_LETTERS_AND_MARKS)
        return tok_next_ext_piece(src, pos, 1u, 1u, out);
    if (mode == SPARK_TOKENIZER_SPLIT_MODE_DIGIT_RUNS)
        return tok_next_ext_piece(src, pos, 3u, 0u, out);
    if (mode == SPARK_TOKENIZER_SPLIT_MODE_LETTERS)
        return tok_next_ext_piece(src, pos, 1u, 0u, out);
    if (mode == SPARK_TOKENIZER_SPLIT_MODE_DIGIT_IDEOGRAPH_SEQUENCE ||
        mode == SPARK_TOKENIZER_SPLIT_MODE_RIGHT_DIGIT_IDEOGRAPH_SEQUENCE) {
        uint32_t right = mode == SPARK_TOKENIZER_SPLIT_MODE_RIGHT_DIGIT_IDEOGRAPH_SEQUENCE ? 1u : 0u;
        return tok_next_digit_ideo_piece(src, pos, right, out);
    }
    if (mode == SPARK_TOKENIZER_SPLIT_MODE_CASED_LETTERS ||
        mode == SPARK_TOKENIZER_SPLIT_MODE_CASED_WORDS ||
        mode == SPARK_TOKENIZER_SPLIT_MODE_CASED_SINGLE_DIGIT ||
        mode == SPARK_TOKENIZER_SPLIT_MODE_CASED_RIGHT_DIGITS)
        return tok_next_cased_mode_piece(mode, src, pos, out);
    if (mode == SPARK_TOKENIZER_SPLIT_MODE_PHRASE_LETTERS)
        return tok_next_phrase_piece(src, pos, out);
    if (mode == SPARK_TOKENIZER_SPLIT_MODE_IDEOGRAPH_PHRASE)
        return tok_next_ideo_phrase_piece(src, pos, out);
    if (mode == SPARK_TOKENIZER_SPLIT_MODE_NEWLINE_LETTERS ||
        mode == SPARK_TOKENIZER_SPLIT_MODE_IDEOGRAPH_LETTERS)
        return tok_next_bounded_ext_piece(mode, src, pos, bound, out);
    return 0u;
}

static uint32_t tok_next_metaspace_piece(TokTextSpan src, uint32_t pos, TokPieceOut *out)
{
    uint32_t cur = pos;
    uint32_t cp = 0u;
    if (tok_read_utf8_cp(src.text, src.bytes, &cur, &cp) == 0u)
        return 0u;
    while (cur < src.bytes) {
        uint32_t next = cur;
        if (tok_read_utf8_cp(src.text, src.bytes, &next, &cp) == 0u)
            return 0u;
        if (cp == (uint32_t)' ' || cp == 0x2581u)
            break;
        cur = next;
    }
    out->start = pos;
    out->bytes = cur - pos;
    return 1u;
}

static SparkStatus tok_split_utf8(
    const SparkTokenizer *tok, TokTextSpan src,
    uint32_t *piece_ends, uint32_t piece_cap, uint32_t *count_out)
{
    uint32_t pos = 0u;
    uint32_t count = 0u;
    uint32_t bound = 0u;
    if (!tok_valid_handle(tok) || count_out == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if ((src.text == 0 && src.bytes != 0u) || (piece_ends == 0 && piece_cap != 0u))
        return SPARK_STATUS_INVALID_ARGUMENT;
    *count_out = 0u;
    while (pos < src.bytes) {
        TokPieceOut pc = {0u, 0u};
        uint32_t ok = tok->model_kind == SPARK_TOKENIZER_BPE_MODEL_KIND_METASPACE
            ? tok_next_metaspace_piece(src, pos, &pc)
            : tok_next_split_piece(tok->byte_level_use_regex, src, pos, &bound, &pc);
        if (ok == 0u || pc.bytes == 0u)
            return SPARK_STATUS_PARSE_ERROR;
        if (count >= piece_cap)
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        pos = pc.start + pc.bytes;
        piece_ends[count++] = pos;
    }
    *count_out = count;
    return SPARK_STATUS_OK;
}

#endif
