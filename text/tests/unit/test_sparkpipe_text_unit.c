#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "../../tokenizer_split_regex.h"
#include "tokenizer_split_seq.h"

static void test_emit_and_whitespace(void) {
    uint32_t ids[2] = {0u, 0u};
    SparkTokenizerEncoding enc;
    memset(&enc, 0, sizeof(enc));
    enc.token_ids = ids;
    enc.token_capacity = 2u;
    assert(tok_emit_token(0, 7u) == SPARK_STATUS_INVALID_ARGUMENT);
    assert(tok_emit_token(&enc, 11u) == SPARK_STATUS_OK);
    assert(tok_emit_token(&enc, 22u) == SPARK_STATUS_OK);
    assert(tok_emit_token(&enc, 33u) == SPARK_STATUS_OK);
    assert(enc.token_count == 2u && enc.overflow_token_count == 1u);
    assert(ids[0] == 11u && ids[1] == 22u);
    assert(tok_is_whitespace(0x20u) == 1u);
    assert(tok_is_whitespace(0x09u) == 1u);
    assert(tok_is_whitespace(0x3000u) == 1u);
    assert(tok_is_whitespace((uint32_t)'A') == 0u);
}

static void test_b64_decode_guards(void) {
    uint8_t out[8];
    uint32_t n = 0u;
    assert(tok_b64_val((uint8_t)'A') == 0);
    assert(tok_b64_val((uint8_t)'Z') == 25);
    assert(tok_b64_val((uint8_t)'a') == 26);
    assert(tok_b64_val((uint8_t)'0') == 52);
    assert(tok_b64_val((uint8_t)'+') == 62);
    assert(tok_b64_val((uint8_t)'/') == 63);
    assert(tok_b64_val((uint8_t)'?') == -1);
    assert(tok_b64_decode((TokTextSpan){"QUJD", 4u}, out, 8u, &n) == SPARK_STATUS_OK);
    assert(n == 3u && memcmp(out, "ABC", 3u) == 0);
    assert(tok_b64_decode((TokTextSpan){"QUI=", 4u}, out, 8u, &n) == SPARK_STATUS_OK);
    assert(n == 2u && memcmp(out, "AB", 2u) == 0);
    assert(tok_b64_decode((TokTextSpan){"QUJD", 3u}, out, 8u, &n) == SPARK_STATUS_PARSE_ERROR);
    assert(tok_b64_decode((TokTextSpan){"QU?D", 4u}, out, 8u, &n) == SPARK_STATUS_PARSE_ERROR);
    assert(tok_b64_decode((TokTextSpan){"QUJD", 4u}, out, 2u, &n) == SPARK_STATUS_CAPACITY_EXCEEDED);
}

static void test_nfc_and_contractions(void) {
    uint32_t jamo[4] = {0u, 0u, 0u, 0u};
    uint32_t nb = 0u;
    assert(tok_nfc_decompose(0xAC00u, jamo) == 2u);
    assert(jamo[0] == 0x1100u && jamo[1] == 0x1161u);
    assert(tok_nfc_decompose(0xAC01u, jamo) == 3u);
    assert(jamo[2] == 0x11A8u);
    assert(tok_ascii_lower((uint8_t)'Z') == (uint8_t)'z');
    assert(tok_ascii_lower((uint8_t)'a') == (uint8_t)'a');
    assert(tok_match_contraction("'S", 2u, 0u, &nb) == 1u && nb == 2u);
    assert(tok_match_contraction("'LL", 3u, 0u, &nb) == 1u && nb == 3u);
    assert(tok_match_contraction("'VE", 3u, 0u, &nb) == 1u && nb == 3u);
    assert(tok_match_contraction("'X", 2u, 0u, &nb) == 0u);
}

int main(void) {
    test_emit_and_whitespace();
    test_b64_decode_guards();
    test_nfc_and_contractions();
    printf("test_sparkpipe_text_unit: PASS\n");
    return 0;
}
