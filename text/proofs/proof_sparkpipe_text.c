#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include "../tokenizer_split_regex.h"
#include "tokenizer_split_seq.h"

static int32_t prove_hangul_bijection(uint64_t *checks) {
    uint32_t cp;
    for (cp = 0xAC00u; cp <= 0xD7A3u; ++cp) {
        uint32_t out[4] = {0u, 0u, 0u, 0u};
        uint32_t n = tok_nfc_decompose(cp, out);
        uint32_t t_off = (n == 3u) ? (out[2] - 0x11A7u) : 0u;
        uint32_t rec = 0xAC00u + (out[0] - 0x1100u) * 588u + (out[1] - 0x1161u) * 28u + t_off;
        (*checks) += 1u;
        if ((n != 2u && n != 3u) || rec != cp) {
            return 0;
        }
    }
    return 1;
}

static int32_t prove_emit_conservation(uint64_t *checks) {
    uint32_t buf[4] = {0u, 0u, 0u, 0u};
    SparkTokenizerEncoding enc;
    uint32_t step;
    memset(&enc, 0, sizeof(enc));
    enc.token_ids = buf;
    enc.token_capacity = 4u;
    for (step = 0u; step < 10u; ++step) {
        if (tok_emit_token(&enc, step + 100u) != SPARK_STATUS_OK) {
            return 0;
        }
        (*checks) += 1u;
        if (enc.token_count > 4u || enc.token_count + enc.overflow_token_count != step + 1u) {
            return 0;
        }
    }
    return 1;
}

int main(void) {
    uint64_t checks = 0u;
    if (!prove_hangul_bijection(&checks)) {
        return 1;
    }
    if (!prove_emit_conservation(&checks)) {
        return 2;
    }
    printf("TEXT_FAMILY_E_PROVED checks=%" PRIu64 " E49\n", checks);
    return 0;
}
