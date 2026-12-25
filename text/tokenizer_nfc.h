#ifndef SPARKPIPE_TOKENIZER_NFC_H
#define SPARKPIPE_TOKENIZER_NFC_H

#include "tokenizer_vocab_parse.h"
#include "unicode_nfc_tables.h"

static uint32_t tok_nfc_class(uint32_t value)
{
    uint32_t low = 0u;
    uint32_t high = SPARK_UNICODE_NFC_COMBINING_COUNT;
    while (low < high) {
        uint32_t mid = low + (high - low) / 2u;
        if (g_spark_unicode_nfc_combining[mid][0] < value)
            low = mid + 1u;
        else
            high = mid;
    }
    if (low < SPARK_UNICODE_NFC_COMBINING_COUNT && g_spark_unicode_nfc_combining[low][0] == value)
        return g_spark_unicode_nfc_combining[low][1];
    return 0u;
}

static uint32_t tok_nfc_decompose(uint32_t value, uint32_t *output)
{
    uint32_t low = 0u;
    uint32_t high = SPARK_UNICODE_NFC_DECOMPOSITION_COUNT;
    if (value >= 0xAC00u && value <= 0xD7A3u) {
        uint32_t idx = value - 0xAC00u;
        output[0] = 0x1100u + idx / 588u;
        output[1] = 0x1161u + (idx % 588u) / 28u;
        if (idx % 28u == 0u)
            return 2u;
        output[2] = 0x11A7u + idx % 28u;
        return 3u;
    }
    while (low < high) {
        uint32_t mid = low + (high - low) / 2u;
        if (g_spark_unicode_nfc_decomposition_index[mid][0] < value)
            low = mid + 1u;
        else
            high = mid;
    }
    if (low < SPARK_UNICODE_NFC_DECOMPOSITION_COUNT &&
        g_spark_unicode_nfc_decomposition_index[low][0] == value) {
        uint32_t len = g_spark_unicode_nfc_decomposition_index[low][2];
        uint32_t off = g_spark_unicode_nfc_decomposition_index[low][1];
        memcpy(output, &g_spark_unicode_nfc_decomposition_pool[off], len * sizeof(uint32_t));
        return len;
    }
    output[0] = value;
    return 1u;
}

static uint32_t tok_nfc_compose_hangul(uint32_t first, uint32_t second)
{
    int32_t is_l = (first >= 0x1100u && first < 0x1113u) ? 1 : 0;
    int32_t is_v = (second >= 0x1161u && second < 0x1176u) ? 1 : 0;
    int32_t is_lv;
    if (is_l != 0 && is_v != 0)
        return 0xAC00u + ((first - 0x1100u) * 21u + (second - 0x1161u)) * 28u;
    is_lv = (first >= 0xAC00u && first <= 0xD7A3u && (first - 0xAC00u) % 28u == 0u) ? 1 : 0;
    if (is_lv != 0 && second > 0x11A7u && second < 0x11C3u)
        return first + second - 0x11A7u;
    return 0u;
}

static uint32_t tok_nfc_compose(uint32_t first, uint32_t second)
{
    uint32_t low = 0u;
    uint32_t high = SPARK_UNICODE_NFC_COMPOSITION_COUNT;
    uint32_t hangul = tok_nfc_compose_hangul(first, second);
    if (hangul != 0u)
        return hangul;
    while (low < high) {
        uint32_t mid = low + (high - low) / 2u;
        const uint32_t *e = g_spark_unicode_nfc_composition[mid];
        if (e[0] < first || (e[0] == first && e[1] < second))
            low = mid + 1u;
        else
            high = mid;
    }
    if (low < SPARK_UNICODE_NFC_COMPOSITION_COUNT &&
        g_spark_unicode_nfc_composition[low][0] == first &&
        g_spark_unicode_nfc_composition[low][1] == second)
        return g_spark_unicode_nfc_composition[low][2];
    return 0u;
}

static uint32_t tok_utf8_lead_len(uint32_t lead, uint32_t *val_out, uint32_t *min_out)
{
    if (lead >= 0xC2u && lead <= 0xDFu) {
        *val_out = lead & 0x1Fu;
        *min_out = 0x80u;
        return 2u;
    }
    if (lead >= 0xE0u && lead <= 0xEFu) {
        *val_out = lead & 0x0Fu;
        *min_out = 0x800u;
        return 3u;
    }
    if (lead >= 0xF0u && lead <= 0xF4u) {
        *val_out = lead & 0x07u;
        *min_out = 0x10000u;
        return 4u;
    }
    return 0u;
}

static uint32_t SparkUnicodeDecodeUtf8(
    const uint8_t *text, uint32_t text_bytes, uint32_t position, uint32_t *value_out)
{
    uint32_t lead;
    uint32_t len;
    uint32_t val = 0u;
    uint32_t min_cp = 0u;
    uint32_t i;
    if (position >= text_bytes)
        return 0u;
    lead = text[position];
    if (lead < 0x80u) {
        *value_out = lead;
        return 1u;
    }
    len = tok_utf8_lead_len(lead, &val, &min_cp);
    if (len == 0u || len > text_bytes - position)
        return 0u;
    for (i = 1u; i < len; ++i) {
        uint32_t cont = text[position + i];
        if ((cont & 0xC0u) != 0x80u)
            return 0u;
        val = (val << 6u) | (cont & 0x3Fu);
    }
    if (val < min_cp || val > 0x10FFFFu || (val >= 0xD800u && val <= 0xDFFFu))
        return 0u;
    *value_out = val;
    return len;
}

static uint32_t tok_unicode_encode_utf8(uint32_t value, char *output)
{
    if (value < 0x80u) {
        output[0] = (char)value;
        return 1u;
    }
    if (value < 0x800u) {
        output[0] = (char)(0xC0u | (value >> 6u));
        output[1] = (char)(0x80u | (value & 0x3Fu));
        return 2u;
    }
    if (value < 0x10000u) {
        output[0] = (char)(0xE0u | (value >> 12u));
        output[1] = (char)(0x80u | ((value >> 6u) & 0x3Fu));
        output[2] = (char)(0x80u | (value & 0x3Fu));
        return 3u;
    }
    output[0] = (char)(0xF0u | (value >> 18u));
    output[1] = (char)(0x80u | ((value >> 12u) & 0x3Fu));
    output[2] = (char)(0x80u | ((value >> 6u) & 0x3Fu));
    output[3] = (char)(0x80u | (value & 0x3Fu));
    return 4u;
}

static void tok_nfc_reorder(uint32_t *values, uint32_t count)
{
    uint32_t i;
    for (i = 1u; i < count; ++i) {
        uint32_t val = values[i];
        uint32_t klass = tok_nfc_class(val);
        uint32_t cur = i;
        if (klass == 0u)
            continue;
        while (cur > 0u) {
            uint32_t prev = tok_nfc_class(values[cur - 1u]);
            if (prev == 0u || prev <= klass)
                break;
            values[cur] = values[cur - 1u];
            cur -= 1u;
        }
        values[cur] = val;
    }
}

static uint32_t tok_nfc_compose_all(uint32_t *values, uint32_t count)
{
    uint32_t starter = 0u;
    uint32_t last_class;
    uint32_t written = 1u;
    uint32_t i;
    if (count == 0u)
        return 0u;
    last_class = tok_nfc_class(values[0]) == 0u ? 0u : 256u;
    for (i = 1u; i < count; ++i) {
        uint32_t val = values[i];
        uint32_t klass = tok_nfc_class(val);
        uint32_t comp = tok_nfc_compose(values[starter], val);
        int32_t can_join = (last_class < klass || last_class == 0u) ? 1 : 0;
        if (comp != 0u && can_join != 0 && last_class != 256u) {
            values[starter] = comp;
            continue;
        }
        if (klass == 0u)
            starter = written;
        last_class = klass;
        values[written++] = val;
    }
    return written;
}

static SparkStatus tok_norm_nfc_alloc(
    const char *text, uint32_t text_bytes, char **norm_out, uint32_t *bytes_out)
{
    uint32_t max_in = UINT32_MAX /
        (SPARK_UNICODE_NFC_UTF8_MAX_BYTES * SPARK_UNICODE_NFC_MAX_CODEPOINTS_PER_BYTE);
    uint32_t *values;
    uint32_t count = 0u;
    uint32_t pos = 0u;
    uint32_t written = 0u;
    uint32_t i;
    size_t out_cap = 1u;
    char scratch[SPARK_UNICODE_NFC_UTF8_MAX_BYTES];
    char *output;
    if (norm_out == 0 || bytes_out == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if ((text == 0 && text_bytes != 0u) || text_bytes > max_in)
        return SPARK_STATUS_INVALID_ARGUMENT;
    *norm_out = 0;
    *bytes_out = 0u;
    values = (uint32_t *)malloc(((size_t)text_bytes * SPARK_UNICODE_NFC_MAX_CODEPOINTS_PER_BYTE +
        SPARK_UNICODE_NFC_MAX_DECOMPOSITION) * sizeof(uint32_t));
    if (values == 0)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    while (pos < text_bytes) {
        uint32_t cp = 0u;
        uint32_t step = SparkUnicodeDecodeUtf8((const uint8_t *)text, text_bytes, pos, &cp);
        if (step == 0u) {
            free(values);
            return SPARK_STATUS_PARSE_ERROR;
        }
        count += tok_nfc_decompose(cp, values + count);
        pos += step;
    }
    tok_nfc_reorder(values, count);
    count = tok_nfc_compose_all(values, count);
    for (i = 0u; i < count; ++i)
        out_cap += tok_unicode_encode_utf8(values[i], scratch);
    output = (char *)malloc(out_cap);
    if (output == 0) {
        free(values);
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    for (i = 0u; i < count; ++i)
        written += tok_unicode_encode_utf8(values[i], output + written);
    output[written] = '\0';
    free(values);
    *norm_out = output;
    *bytes_out = written;
    return SPARK_STATUS_OK;
}

#endif
