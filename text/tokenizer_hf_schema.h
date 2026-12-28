#ifndef SPARKPIPE_TOKENIZER_HF_SCHEMA_H
#define SPARKPIPE_TOKENIZER_HF_SCHEMA_H

#include "tokenizer_nfc.h"

#define SPARK_TOKENIZER_SPLIT_VARIANT_NONE 0u
#define SPARK_TOKENIZER_SPLIT_VARIANT_EXTENDED 1u
#define SPARK_TOKENIZER_SPLIT_VARIANT_EXTENDED_DIGIT_RUNS 2u
#define SPARK_TOKENIZER_SPLIT_VARIANT_LETTERS 3u
#define SPARK_TOKENIZER_SPLIT_VARIANT_CASED 4u
#define SPARK_TOKENIZER_SPLIT_VARIANT_PHRASE 5u
#define SPARK_TOKENIZER_SPLIT_VARIANT_CASED_WORDS 6u
#define SPARK_TOKENIZER_SPLIT_VARIANT_CASED_SINGLE_DIGIT 7u
#define SPARK_TOKENIZER_SPLIT_VARIANT_IDEOGRAPH_PHRASE 8u
#define SPARK_TOKENIZER_SPLIT_VARIANT_CASED_RIGHT_DIGITS 9u
#define SPARK_TOKENIZER_SEQUENCE_SPLIT_COUNT 3u

static const char TOK_PAT_EXTENDED[] =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}|"
    " ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static const char TOK_PAT_EXTENDED_DIGIT_RUNS[] =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}|"
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static const char TOK_PAT_CASED[] =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static const char TOK_PAT_CASED_SINGLE_DIGIT[] =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|"
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|"
    "\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static const char TOK_PAT_CASED_RIGHT_DIGITS[] =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|"
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|"
    "\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}|"
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static const char TOK_PAT_CASED_WORDS[] =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
    "(?: [\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+)*"
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
    "(?: [\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*)*"
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static const char TOK_PAT_LETTER[] =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|"
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static const char TOK_PAT_PHRASE[] =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?(?:\\p{L}\\p{M}*(?: \\p{L}\\p{M}*)*)+|"
    "\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]?|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+";
static const char TOK_PAT_LETTER_POSSESSIVE[] =
    "'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|\\p{N}|"
    " ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+";
static const char TOK_PAT_IDEOGRAPH_PHRASE[] =
    " ?[一-龥぀-ゟ゠-ヿ]+| ?(?:(?:(?![一-龥぀-ゟ゠-ヿ])\\p{L})\\p{M}*)+"
    "(?: (?:(?:(?![一-龥぀-ゟ゠-ヿ])\\p{L})\\p{M}*)+)*|"
    "\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|"
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static const char TOK_PAT_NEWLINE_RUN[] = "(?:\\r?\\n)+(?!\\r?\\n)";

static const char *const TOK_PAT_RIGHT_DIGITS[3] = {
    "\\p{Nd}{1,510}(?=(?>\\p{Nd}{510})*(?:\\P{Nd}|$))|\\G\\p{Nd}{510}",
    "\\A\\p{Nd}{1,2}(?=\\p{Nd}{3}+\\z)",
    "\\A\\p{Nd}{3}|\\G\\p{Nd}{3}",
};

static const char *const TOK_PAT_DIGIT_IDEO_SEQ[SPARK_TOKENIZER_SEQUENCE_SPLIT_COUNT] = {
    "\\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|"
    "[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|"
    "\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
};

static uint32_t tok_json_type_is(const SparkJsonDocument *doc, int32_t idx, const char *type)
{
    int32_t m;
    if (idx < 0 || !SparkJsonTokenIsType(doc, idx, SPARK_JSON_TOKEN_OBJECT))
        return 0u;
    m = SparkJsonFindObjectMember(doc, idx, "type");
    return (m >= 0 && SparkJsonStringEquals(doc, m, type)) ? 1u : 0u;
}

static uint32_t tok_json_split_variant(const SparkJsonDocument *doc, int32_t idx)
{
    static const struct {
        const char *pat;
        uint32_t variant;
    } table[] = {
        {TOK_PAT_EXTENDED, SPARK_TOKENIZER_SPLIT_VARIANT_EXTENDED},
        {TOK_PAT_LETTER, SPARK_TOKENIZER_SPLIT_VARIANT_LETTERS},
        {TOK_PAT_LETTER_POSSESSIVE, SPARK_TOKENIZER_SPLIT_VARIANT_LETTERS},
        {TOK_PAT_EXTENDED_DIGIT_RUNS, SPARK_TOKENIZER_SPLIT_VARIANT_EXTENDED_DIGIT_RUNS},
        {TOK_PAT_CASED, SPARK_TOKENIZER_SPLIT_VARIANT_CASED},
        {TOK_PAT_PHRASE, SPARK_TOKENIZER_SPLIT_VARIANT_PHRASE},
        {TOK_PAT_CASED_WORDS, SPARK_TOKENIZER_SPLIT_VARIANT_CASED_WORDS},
        {TOK_PAT_CASED_SINGLE_DIGIT, SPARK_TOKENIZER_SPLIT_VARIANT_CASED_SINGLE_DIGIT},
        {TOK_PAT_IDEOGRAPH_PHRASE, SPARK_TOKENIZER_SPLIT_VARIANT_IDEOGRAPH_PHRASE},
        {TOK_PAT_CASED_RIGHT_DIGITS, SPARK_TOKENIZER_SPLIT_VARIANT_CASED_RIGHT_DIGITS},
    };
    int32_t pat_idx;
    size_t i;
    if (!tok_json_type_is(doc, idx, "Split"))
        return SPARK_TOKENIZER_SPLIT_VARIANT_NONE;
    pat_idx = SparkJsonFindObjectMember(doc, idx, "pattern");
    if (pat_idx >= 0 && SparkJsonTokenIsType(doc, pat_idx, SPARK_JSON_TOKEN_OBJECT))
        pat_idx = SparkJsonFindObjectMember(doc, pat_idx, "Regex");
    if (pat_idx < 0)
        return SPARK_TOKENIZER_SPLIT_VARIANT_NONE;
    for (i = 0u; i < sizeof(table) / sizeof(table[0]); ++i) {
        if (SparkJsonStringEquals(doc, pat_idx, table[i].pat))
            return table[i].variant;
    }
    return SPARK_TOKENIZER_SPLIT_VARIANT_NONE;
}

static uint32_t tok_json_no_prefix_space(const SparkJsonDocument *doc, int32_t idx)
{
    int32_t m = SparkJsonFindObjectMember(doc, idx, "add_prefix_space");
    bool add_ps = true;
    if (m < 0)
        return 1u;
    return (SparkJsonGetBoolean(doc, m, &add_ps) == SPARK_STATUS_OK && !add_ps) ? 1u : 0u;
}

static uint32_t tok_json_is_split_behav(
    const SparkJsonDocument *doc, int32_t idx, const char *behavior, const char *pattern)
{
    int32_t m;
    bool invert = true;
    if (!tok_json_type_is(doc, idx, "Split"))
        return 0u;
    m = SparkJsonFindObjectMember(doc, idx, "behavior");
    if (m < 0 || !SparkJsonStringEquals(doc, m, behavior))
        return 0u;
    m = SparkJsonFindObjectMember(doc, idx, "invert");
    if (m < 0 || SparkJsonGetBoolean(doc, m, &invert) != SPARK_STATUS_OK || invert)
        return 0u;
    m = SparkJsonFindObjectMember(doc, idx, "pattern");
    if (m >= 0 && SparkJsonTokenIsType(doc, m, SPARK_JSON_TOKEN_OBJECT))
        m = SparkJsonFindObjectMember(doc, m, "Regex");
    return (m >= 0 && SparkJsonStringEquals(doc, m, pattern)) ? 1u : 0u;
}

static uint32_t tok_json_seq_byte_tail(
    const SparkJsonDocument *doc, int32_t pre_idx, uint32_t exp_count, int32_t *elems_out)
{
    int32_t elems;
    int32_t tail;
    int32_t m;
    bool use_regex = true;
    if (!tok_json_type_is(doc, pre_idx, "Sequence"))
        return 0u;
    elems = SparkJsonFindObjectMember(doc, pre_idx, "pretokenizers");
    if (elems < 0 || !SparkJsonTokenIsType(doc, elems, SPARK_JSON_TOKEN_ARRAY))
        return 0u;
    if (SparkJsonGetArrayElementCount(doc, elems) != exp_count)
        return 0u;
    tail = SparkJsonGetArrayElement(doc, elems, exp_count - 1u);
    if (!tok_json_type_is(doc, tail, "ByteLevel") || !tok_json_no_prefix_space(doc, tail))
        return 0u;
    m = SparkJsonFindObjectMember(doc, tail, "use_regex");
    if (m < 0 || SparkJsonGetBoolean(doc, m, &use_regex) != SPARK_STATUS_OK || use_regex)
        return 0u;
    *elems_out = elems;
    return 1u;
}

static uint32_t tok_is_digit_ideo_seq(const SparkJsonDocument *doc, int32_t pre_idx)
{
    int32_t elems = -1;
    uint32_t i;
    if (!tok_json_seq_byte_tail(doc, pre_idx, SPARK_TOKENIZER_SEQUENCE_SPLIT_COUNT + 1u, &elems))
        return 0u;
    for (i = 0u; i < SPARK_TOKENIZER_SEQUENCE_SPLIT_COUNT; ++i) {
        int32_t el = SparkJsonGetArrayElement(doc, elems, i);
        if (!tok_json_is_split_behav(doc, el, "Isolated", TOK_PAT_DIGIT_IDEO_SEQ[i]))
            return 0u;
    }
    return 1u;
}

static uint32_t tok_is_right_digit_seq(const SparkJsonDocument *doc, int32_t pre_idx)
{
    int32_t elems = -1;
    int32_t digits;
    int32_t m;
    bool indiv = true;
    uint32_t i;
    if (!tok_json_seq_byte_tail(doc, pre_idx, 7u, &elems))
        return 0u;
    digits = SparkJsonGetArrayElement(doc, elems, 0u);
    if (!tok_json_type_is(doc, digits, "Digits"))
        return 0u;
    m = SparkJsonFindObjectMember(doc, digits, "individual_digits");
    if (m < 0 || SparkJsonGetBoolean(doc, m, &indiv) != SPARK_STATUS_OK || indiv)
        return 0u;
    for (i = 0u; i < 3u; ++i) {
        int32_t el = SparkJsonGetArrayElement(doc, elems, 1u + i);
        if (!tok_json_is_split_behav(doc, el, "Isolated", TOK_PAT_RIGHT_DIGITS[i]))
            return 0u;
    }
    if (!tok_json_is_split_behav(
        doc, SparkJsonGetArrayElement(doc, elems, 4u), "Isolated", TOK_PAT_DIGIT_IDEO_SEQ[1]))
        return 0u;
    return tok_json_is_split_behav(
        doc, SparkJsonGetArrayElement(doc, elems, 5u), "Isolated", TOK_PAT_DIGIT_IDEO_SEQ[2]);
}

static uint32_t tok_is_ideo_letters_seq(const SparkJsonDocument *doc, int32_t pre_idx)
{
    int32_t elems = -1;
    if (!tok_json_seq_byte_tail(doc, pre_idx, 3u, &elems))
        return 0u;
    if (!tok_json_is_split_behav(
        doc, SparkJsonGetArrayElement(doc, elems, 0u), "Isolated", TOK_PAT_DIGIT_IDEO_SEQ[1]))
        return 0u;
    return tok_json_is_split_behav(
        doc, SparkJsonGetArrayElement(doc, elems, 1u), "Isolated", TOK_PAT_LETTER);
}

static uint32_t tok_is_nl_letters_seq(const SparkJsonDocument *doc, int32_t pre_idx)
{
    int32_t elems = -1;
    if (!tok_json_seq_byte_tail(doc, pre_idx, 3u, &elems))
        return 0u;
    if (!tok_json_is_split_behav(
        doc, SparkJsonGetArrayElement(doc, elems, 0u), "MergedWithNext", TOK_PAT_NEWLINE_RUN))
        return 0u;
    return tok_json_is_split_behav(
        doc, SparkJsonGetArrayElement(doc, elems, 1u), "Isolated", TOK_PAT_LETTER);
}

static uint32_t tok_json_has_ext_split(
    const SparkJsonDocument *doc, int32_t pre_idx, uint32_t *variant_out)
{
    int32_t elems;
    uint32_t count;
    uint32_t i;
    uint32_t v;
    if (pre_idx < 0)
        return 0u;
    v = tok_json_split_variant(doc, pre_idx);
    if (v != SPARK_TOKENIZER_SPLIT_VARIANT_NONE) {
        if (variant_out != 0)
            *variant_out = v;
        return 1u;
    }
    elems = SparkJsonFindObjectMember(doc, pre_idx, "pretokenizers");
    if (elems < 0 || !SparkJsonTokenIsType(doc, elems, SPARK_JSON_TOKEN_ARRAY))
        return 0u;
    count = SparkJsonGetArrayElementCount(doc, elems);
    for (i = 0u; i < count; ++i) {
        v = tok_json_split_variant(doc, SparkJsonGetArrayElement(doc, elems, i));
        if (v != SPARK_TOKENIZER_SPLIT_VARIANT_NONE) {
            if (variant_out != 0)
                *variant_out = v;
            return 1u;
        }
    }
    return 0u;
}

static uint32_t tok_json_is_metaspace_norm(const SparkJsonDocument *doc, int32_t root_idx)
{
    int32_t norm_idx = SparkJsonFindObjectMember(doc, root_idx, "normalizer");
    int32_t pat_idx;
    int32_t str_idx;
    int32_t ct_idx;
    if (!tok_json_type_is(doc, norm_idx, "Replace"))
        return 0u;
    pat_idx = SparkJsonFindObjectMember(doc, norm_idx, "pattern");
    ct_idx = SparkJsonFindObjectMember(doc, norm_idx, "content");
    if (pat_idx < 0 || ct_idx < 0)
        return 0u;
    str_idx = SparkJsonFindObjectMember(doc, pat_idx, "String");
    if (str_idx < 0 || !SparkJsonStringEquals(doc, str_idx, " "))
        return 0u;
    return SparkJsonStringEquals(doc, ct_idx, SPARK_TOKENIZER_METASPACE_TEXT) ? 1u : 0u;
}

static uint32_t tok_json_is_null_free(const SparkJsonDocument *doc, int32_t idx)
{
    char *text = 0;
    uint32_t bytes = 0u;
    uint32_t is_null;
    if (!SparkJsonTokenIsType(doc, idx, SPARK_JSON_TOKEN_PRIMITIVE))
        return 0u;
    if (SparkJsonCopyRawValue(doc, idx, &text, &bytes) != SPARK_STATUS_OK)
        return 0u;
    is_null = strcmp(text, "null") == 0 ? 1u : 0u;
    free(text);
    return is_null;
}

static uint32_t tok_json_is_byte_level(
    const SparkJsonDocument *doc, int32_t idx, uint32_t req_no_regex)
{
    int32_t m;
    bool use_regex = true;
    if (!tok_json_type_is(doc, idx, "ByteLevel"))
        return 0u;
    m = SparkJsonFindObjectMember(doc, idx, "use_regex");
    if (m >= 0 && SparkJsonGetBoolean(doc, m, &use_regex) != SPARK_STATUS_OK)
        return 0u;
    return (req_no_regex == 0u || !use_regex) ? 1u : 0u;
}

static uint32_t tok_json_is_known_split(const SparkJsonDocument *doc, int32_t idx)
{
    int32_t beh;
    int32_t inv_m;
    bool invert = false;
    if (tok_json_split_variant(doc, idx) == SPARK_TOKENIZER_SPLIT_VARIANT_NONE)
        return 0u;
    beh = SparkJsonFindObjectMember(doc, idx, "behavior");
    inv_m = SparkJsonFindObjectMember(doc, idx, "invert");
    if (beh < 0 || inv_m < 0 || SparkJsonGetBoolean(doc, inv_m, &invert) != SPARK_STATUS_OK)
        return 0u;
    if (SparkJsonStringEquals(doc, beh, "Isolated") && !invert)
        return 1u;
    return (SparkJsonStringEquals(doc, beh, "Removed") && invert) ? 1u : 0u;
}

static uint32_t tok_is_two_stage_seq(const SparkJsonDocument *doc, int32_t pre_idx)
{
    int32_t elems;
    int32_t e0;
    int32_t e1;
    if (!tok_json_type_is(doc, pre_idx, "Sequence"))
        return 0u;
    elems = SparkJsonFindObjectMember(doc, pre_idx, "pretokenizers");
    if (elems < 0 || !SparkJsonTokenIsType(doc, elems, SPARK_JSON_TOKEN_ARRAY))
        return 0u;
    if (SparkJsonGetArrayElementCount(doc, elems) != 2u)
        return 0u;
    e0 = SparkJsonGetArrayElement(doc, elems, 0u);
    e1 = SparkJsonGetArrayElement(doc, elems, 1u);
    if (!tok_json_is_known_split(doc, e0) || !tok_json_is_byte_level(doc, e1, 1u))
        return 0u;
    return tok_json_no_prefix_space(doc, e1);
}

static uint32_t tok_metaspace_pre_ok(const SparkJsonDocument *doc, int32_t pre_idx)
{
    int32_t pat = SparkJsonFindObjectMember(doc, pre_idx, "pattern");
    if (pat >= 0 && SparkJsonTokenIsType(doc, pat, SPARK_JSON_TOKEN_OBJECT))
        pat = SparkJsonFindObjectMember(doc, pat, "String");
    if (!tok_json_type_is(doc, pre_idx, "Split") || pat < 0)
        return 0u;
    return SparkJsonStringEquals(doc, pat, " ") ? 1u : 0u;
}

static uint32_t tok_json_pre_supported(
    const SparkJsonDocument *doc, int32_t pre_idx, uint32_t metaspace)
{
    if (pre_idx < 0 || tok_json_is_null_free(doc, pre_idx) != 0u)
        return 1u;
    if (metaspace != 0u)
        return tok_metaspace_pre_ok(doc, pre_idx);
    if (tok_json_is_byte_level(doc, pre_idx, 0u) || tok_json_is_known_split(doc, pre_idx))
        return 1u;
    if (tok_is_digit_ideo_seq(doc, pre_idx) || tok_is_right_digit_seq(doc, pre_idx))
        return 1u;
    if (tok_is_ideo_letters_seq(doc, pre_idx) || tok_is_nl_letters_seq(doc, pre_idx))
        return 1u;
    return tok_is_two_stage_seq(doc, pre_idx);
}

static uint32_t tok_json_norm_supported(const SparkJsonDocument *doc, int32_t root_idx)
{
    int32_t norm_idx = SparkJsonFindObjectMember(doc, root_idx, "normalizer");
    if (norm_idx < 0 || tok_json_is_null_free(doc, norm_idx) != 0u)
        return 1u;
    if (tok_json_type_is(doc, norm_idx, "Sequence")) {
        int32_t arr = SparkJsonFindObjectMember(doc, norm_idx, "normalizers");
        if (arr >= 0 && SparkJsonTokenIsType(doc, arr, SPARK_JSON_TOKEN_ARRAY) &&
            SparkJsonGetArrayElementCount(doc, arr) == 0u)
            return 1u;
    }
    if (tok_json_type_is(doc, norm_idx, "NFC"))
        return 1u;
    return tok_json_is_metaspace_norm(doc, root_idx);
}

static uint32_t tok_variant_to_split_mode(uint32_t v)
{
    static const uint32_t map[10] = {
        2u,
        2u,
        3u,
        4u,
        SPARK_TOKENIZER_SPLIT_MODE_CASED_LETTERS,
        SPARK_TOKENIZER_SPLIT_MODE_PHRASE_LETTERS,
        SPARK_TOKENIZER_SPLIT_MODE_CASED_WORDS,
        SPARK_TOKENIZER_SPLIT_MODE_CASED_SINGLE_DIGIT,
        SPARK_TOKENIZER_SPLIT_MODE_IDEOGRAPH_PHRASE,
        SPARK_TOKENIZER_SPLIT_MODE_CASED_RIGHT_DIGITS,
    };
    return v < 10u ? map[v] : 2u;
}

static void tok_hf_apply_flags(
    SparkTokenizer *tok, const SparkJsonDocument *doc, int32_t root_idx, int32_t model_idx)
{
    bool byte_fb = false;
    bool add_ps = false;
    bool use_rx = true;
    bool ign_m = false;
    int32_t m = SparkJsonFindObjectMember(doc, model_idx, "byte_fallback");
    int32_t pre_idx = SparkJsonFindObjectMember(doc, root_idx, "pre_tokenizer");
    int32_t norm_idx = SparkJsonFindObjectMember(doc, root_idx, "normalizer");
    uint32_t split_v = SPARK_TOKENIZER_SPLIT_VARIANT_NONE;
    if (m >= 0)
        (void)SparkJsonGetBoolean(doc, m, &byte_fb);
    tok->byte_fallback = byte_fb ? 1u : 0u;
    if (pre_idx >= 0) {
        (void)tok_json_find_bool_rec(doc, pre_idx, "add_prefix_space", &add_ps);
        (void)tok_json_find_bool_rec(doc, pre_idx, "use_regex", &use_rx);
    }
    tok->add_prefix_space = add_ps ? 1u : 0u;
    tok->byte_level_use_regex = use_rx ? 1u : 0u;
    tok->normalizer_nfc = tok_json_type_is(doc, norm_idx, "NFC");
    m = SparkJsonFindObjectMember(doc, model_idx, "ignore_merges");
    if (m >= 0)
        (void)SparkJsonGetBoolean(doc, m, &ign_m);
    tok->ignore_merges = ign_m ? 1u : 0u;
    tok->rank_ordered_merges = 0u;
    if (tok_json_has_ext_split(doc, pre_idx, &split_v) != 0u)
        tok->byte_level_use_regex = tok_variant_to_split_mode(split_v);
    if (tok_is_digit_ideo_seq(doc, pre_idx) != 0u)
        tok->byte_level_use_regex = SPARK_TOKENIZER_SPLIT_MODE_DIGIT_IDEOGRAPH_SEQUENCE;
    if (tok_is_right_digit_seq(doc, pre_idx) != 0u)
        tok->byte_level_use_regex = SPARK_TOKENIZER_SPLIT_MODE_RIGHT_DIGIT_IDEOGRAPH_SEQUENCE;
    if (tok_is_nl_letters_seq(doc, pre_idx) != 0u)
        tok->byte_level_use_regex = SPARK_TOKENIZER_SPLIT_MODE_NEWLINE_LETTERS;
    if (tok_is_ideo_letters_seq(doc, pre_idx) != 0u)
        tok->byte_level_use_regex = SPARK_TOKENIZER_SPLIT_MODE_IDEOGRAPH_LETTERS;
    if (tok->model_kind == SPARK_TOKENIZER_BPE_MODEL_KIND_METASPACE) {
        tok->add_prefix_space = 0u;
        tok->byte_level_use_regex = 0u;
    }
}

static void tok_hf_resolve_unk_free(
    SparkTokenizer *tok, const SparkJsonDocument *doc, int32_t model_idx)
{
    int32_t unk_idx = SparkJsonFindObjectMember(doc, model_idx, "unk_token");
    char *unk_txt = 0;
    uint32_t unk_len = 0u;
    uint32_t unk_id = 0u;
    tok->has_unk_token = 0u;
    tok->unk_token_id = 0u;
    if (unk_idx < 0 || SparkJsonCopyStringBytes(doc, unk_idx, &unk_txt, &unk_len) != SPARK_STATUS_OK)
        return;
    if (tok_find_token_id(tok, unk_txt, unk_len, &unk_id) == SPARK_STATUS_OK) {
        tok->has_unk_token = 1u;
        tok->unk_token_id = unk_id;
    }
    free(unk_txt);
}

static int32_t tok_valid_hf_cfg(
    const SparkTokenizer *tok, const SparkTokenizerHuggingFaceJsonConfiguration *cfg)
{
    if (tok == 0 || cfg == 0 || cfg->tokenizer_json_path == 0)
        return 0;
    if (cfg->abi_version != SPARK_TOKENIZER_ABI_VERSION ||
        cfg->descriptor_bytes != SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES)
        return 0;
    return (cfg->reserved0 == 0u && cfg->reserved1 == 0u) ? 1 : 0;
}

static SparkStatus tok_hf_build_tables_alloc(
    SparkTokenizer *tok, const SparkJsonDocument *doc,
    int32_t root_idx, int32_t model_idx, const char *path)
{
    int32_t vocab_idx = SparkJsonFindObjectMember(doc, model_idx, "vocab");
    int32_t merges_idx = SparkJsonFindObjectMember(doc, model_idx, "merges");
    int32_t added_idx = SparkJsonFindObjectMember(doc, root_idx, "added_tokens");
    SparkStatus st;
    if (vocab_idx < 0 || merges_idx < 0)
        return SPARK_STATUS_PARSE_ERROR;
    st = tok_parse_vocab_alloc(tok, doc, vocab_idx);
    if (tok_json_is_metaspace_norm(doc, root_idx) != 0u)
        tok->model_kind = SPARK_TOKENIZER_BPE_MODEL_KIND_METASPACE;
    if (st == SPARK_STATUS_OK) {
        st = tok_parse_added_tokens_alloc(tok, doc, added_idx);
        if (st == SPARK_STATUS_UNSUPPORTED)
            fprintf(stderr, "tokenizer %s: an added token uses rstrip or single_word, "
                "which this tokenizer does not implement; encoding it would differ "
                "from Hugging Face\n", path);
    }
    if (st == SPARK_STATUS_OK)
        tok_hf_resolve_unk_free(tok, doc, model_idx);
    if (st == SPARK_STATUS_OK)
        st = tok_build_byte_tokens(tok);
    if (st == SPARK_STATUS_OK)
        st = tok_parse_merges_alloc(tok, doc, merges_idx);
    if (st == SPARK_STATUS_OK)
        st = tok_build_merge_pairs_alloc(tok);
    if (st == SPARK_STATUS_OK)
        st = tok_build_rev_vocab_alloc(tok);
    return st;
}

static SparkStatus tok_load_hf_json_alloc(
    SparkTokenizer *tok, const SparkTokenizerHuggingFaceJsonConfiguration *cfg)
{
    SparkJsonDocument doc;
    int32_t root_idx;
    int32_t model_idx;
    int32_t pre_idx;
    uint32_t norm_ok;
    uint32_t is_meta;
    SparkStatus st;
    if (!tok_valid_hf_cfg(tok, cfg))
        return SPARK_STATUS_INVALID_ARGUMENT;
    tok_reset_state(tok);
    SparkJsonDocumentReset(&doc);
    st = SparkJsonLoadFile(cfg->tokenizer_json_path, &doc);
    if (st != SPARK_STATUS_OK)
        return st;
    root_idx = SparkJsonGetRootToken(&doc);
    model_idx = SparkJsonFindObjectMember(&doc, root_idx, "model");
    st = model_idx < 0 ? SPARK_STATUS_PARSE_ERROR
        : tok_hf_build_tables_alloc(tok, &doc, root_idx, model_idx, cfg->tokenizer_json_path);
    if (st != SPARK_STATUS_OK) {
        SparkJsonDocumentDestroy(&doc);
        tok_state_destroy(tok);
        return st;
    }
    tok_hf_apply_flags(tok, &doc, root_idx, model_idx);
    pre_idx = SparkJsonFindObjectMember(&doc, root_idx, "pre_tokenizer");
    norm_ok = tok_json_norm_supported(&doc, root_idx);
    is_meta = tok->model_kind == SPARK_TOKENIZER_BPE_MODEL_KIND_METASPACE ? 1u : 0u;
    if (norm_ok == 0u || tok_json_pre_supported(&doc, pre_idx, is_meta) == 0u) {
        fprintf(stderr, "tokenizer %s: its %s is not one this tokenizer implements; "
            "encoding it would differ from Hugging Face\n",
            cfg->tokenizer_json_path, norm_ok != 0u ? "pre_tokenizer" : "normalizer");
        SparkJsonDocumentDestroy(&doc);
        tok_state_destroy(tok);
        return SPARK_STATUS_PARSE_ERROR;
    }
    tok_sort_special_tokens(tok);
    SparkJsonDocumentDestroy(&doc);
    return SPARK_STATUS_OK;
}

#endif
