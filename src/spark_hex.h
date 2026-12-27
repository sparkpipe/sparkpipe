#ifndef SPARK_HEX_H
#define SPARK_HEX_H

#include <stddef.h>
#include <stdint.h>

static inline void spark_hex_encode_lower(const uint8_t *digest, size_t digest_bytes, char *hex)
{
    static const char k_hex_digits[] = "0123456789abcdef";
    size_t idx;

    if (digest == 0 || hex == 0) {
        return;
    }
    for (idx = 0u; idx < digest_bytes; ++idx) {
        hex[idx * 2u] = k_hex_digits[digest[idx] >> 4u];
        hex[idx * 2u + 1u] = k_hex_digits[digest[idx] & 0x0fu];
    }
    hex[digest_bytes * 2u] = '\0';
}

#endif
