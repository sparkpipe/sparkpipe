#ifndef SPARKPIPE_SPARK_DRY_H
#define SPARKPIPE_SPARK_DRY_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_status.h"

#define SP_CHK(s, c) do { (s) = (c); if (s) return (s); } while (0)
#define SP_FOR(i, n) for (uint32_t i = 0u; (i) < (n); (i)++)
#define SP_FE(v, n) for ((v) = 0u; (v) < (n); (v)++)
#define SP_Z0(x) memset(&(x), 0, sizeof(x))
#define SP_AL(p) __atomic_load_n((p), __ATOMIC_ACQUIRE)
#define SP_AS(p, v) __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#define SP_RLX(p) __atomic_load_n((p), __ATOMIC_RELAXED)
#define SP_SRX(p, v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#define SP_ARR_CHK(b) ((void)sizeof(char[1 - 2 * __builtin_types_compatible_p(__typeof__(b), __typeof__(&(b)[0]))]))
#define SP_SN(b, ...) (SP_ARR_CHK(b), snprintf((b), sizeof(b), __VA_ARGS__))
#define SP_ERR(...) ((void)fprintf(stderr, __VA_ARGS__))

typedef struct SparkHmacSha256 {
    SparkSha256Context in;
    uint8_t opad[64];
} SparkHmacSha256;

static inline void spark_hmac_init(SparkHmacSha256 *h, const void *key, size_t klen)
{
    uint8_t kb[64] = {0}, ipad[64];
    if (klen > sizeof kb) {
        SparkSha256Initialize(&h->in);
        SparkSha256Update(&h->in, key, klen);
        SparkSha256Finalize(&h->in, kb);
    } else if (klen) {
        memcpy(kb, key, klen);
    }
    SP_FOR(i, 64u) {
        ipad[i] = (uint8_t)(kb[i] ^ 0x36u);
        h->opad[i] = (uint8_t)(kb[i] ^ 0x5cu);
    }
    SparkSha256Initialize(&h->in);
    SparkSha256Update(&h->in, ipad, sizeof ipad);
}

#define spark_hmac_update(h, d, n) SparkSha256Update(&(h)->in, (d), (n))

static inline void spark_hmac_final(SparkHmacSha256 *h, uint8_t out[32])
{
    uint8_t mid[32];
    SparkSha256Finalize(&h->in, mid);
    SparkSha256Initialize(&h->in);
    SparkSha256Update(&h->in, h->opad, sizeof h->opad);
    SparkSha256Update(&h->in, mid, sizeof mid);
    SparkSha256Finalize(&h->in, out);
}

static inline void spark_hmac_sha256(const void *k, size_t kl, const void *m, size_t ml, uint8_t out[32])
{
    SparkHmacSha256 h;
    spark_hmac_init(&h, k, kl);
    spark_hmac_update(&h, m, ml);
    spark_hmac_final(&h, out);
}

static inline uint32_t spark_ct_eq32(const uint8_t a[32], const uint8_t b[32])
{
    uint32_t d = 0u;
    SP_FOR(i, 32u)
        d |= a[i] ^ b[i];
    return !d;
}

#endif
