#pragma once

#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    uint32_t state[8];
    uint32_t count_lo;
    uint32_t count_hi;
    uint8_t block[64];
    size_t block_len;
} RegistrarBlake2s;

static const uint32_t REGISTRAR_B2S_IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};

static const uint64_t REGISTRAR_B2S_SIGMA[10] = {
    0xFEDCBA9876543210ULL, 0x357B20C16DF984AEULL,
    0x491763EADF250C8BULL, 0x8F04A562EBCD1397ULL,
    0xD386CB1EFA427509ULL, 0x91EF57D438B0A6C2ULL,
    0xB8293670A4DEF15CULL, 0xA2684F05931CE7BDULL,
    0x5A417D2C803B9EF6ULL, 0x0DC3E9BF5167482AULL
};

static inline uint32_t registrar_rotr32(uint32_t word, uint32_t bits)
{
    return (word >> bits) | (word << (32u - bits));
}

static void registrar_b2s_mix(
    uint32_t *work,
    uint32_t quad,
    uint32_t msg_x,
    uint32_t msg_y)
{
    uint32_t *va = &work[quad & 15u];
    uint32_t *vb = &work[(quad >> 4u) & 15u];
    uint32_t *vc = &work[(quad >> 8u) & 15u];
    uint32_t *vd = &work[(quad >> 12u) & 15u];
    *va += *vb + msg_x;
    *vd = registrar_rotr32(*vd ^ *va, 16u);
    *vc += *vd;
    *vb = registrar_rotr32(*vb ^ *vc, 12u);
    *va += *vb + msg_y;
    *vd = registrar_rotr32(*vd ^ *va, 8u);
    *vc += *vd;
    *vb = registrar_rotr32(*vb ^ *vc, 7u);
}

static void registrar_b2s_rounds(uint32_t *work, const uint32_t *words)
{
    static const uint32_t LANES[8] = {
        0xC840u, 0xD951u, 0xEA62u, 0xFB73u,
        0xFA50u, 0xCB61u, 0xD872u, 0xE943u
    };
    size_t round_idx;
    uint32_t lane_idx;
    for (round_idx = 0u; round_idx < 10u; round_idx++) {
        uint64_t schedule = REGISTRAR_B2S_SIGMA[round_idx];
        for (lane_idx = 0u; lane_idx < 8u; lane_idx++) {
            uint32_t idx_x = (uint32_t)((schedule >> (lane_idx * 8u)) & 15u);
            uint32_t idx_y = (uint32_t)((schedule >> (lane_idx * 8u + 4u)) & 15u);
            registrar_b2s_mix(work, LANES[lane_idx], words[idx_x], words[idx_y]);
        }
    }
}

static void registrar_b2s_compress(RegistrarBlake2s *ctx, uint32_t last_flag)
{
    uint32_t words[16];
    uint32_t work[16];
    size_t idx;
    memcpy(words, ctx->block, sizeof(words));
    for (idx = 0u; idx < 8u; idx++) {
        work[idx] = ctx->state[idx];
        work[idx + 8u] = REGISTRAR_B2S_IV[idx];
    }
    work[12] ^= ctx->count_lo;
    work[13] ^= ctx->count_hi;
    work[14] ^= last_flag;
    registrar_b2s_rounds(work, words);
    for (idx = 0u; idx < 8u; idx++)
        ctx->state[idx] ^= work[idx] ^ work[idx + 8u];
}

static void registrar_b2s_init(
    RegistrarBlake2s *ctx,
    const uint8_t *key_bytes,
    size_t key_len)
{
    memset(ctx, 0, sizeof(*ctx));
    memcpy(ctx->state, REGISTRAR_B2S_IV, sizeof(REGISTRAR_B2S_IV));
    ctx->state[0] ^= 0x01010020u ^ ((uint32_t)key_len << 8u);
    if (key_len > 0u) {
        memcpy(ctx->block, key_bytes, key_len);
        ctx->block_len = 64u;
    }
}

static void registrar_b2s_update(
    RegistrarBlake2s *ctx,
    const uint8_t *input,
    size_t input_len)
{
    size_t idx;
    for (idx = 0u; idx < input_len; idx++) {
        if (ctx->block_len == 64u) {
            ctx->count_lo += 64u;
            if (ctx->count_lo < 64u) ctx->count_hi++;
            registrar_b2s_compress(ctx, 0u);
            ctx->block_len = 0u;
        }
        ctx->block[ctx->block_len++] = input[idx];
    }
}

static void registrar_b2s_final(RegistrarBlake2s *ctx, uint8_t *digest32)
{
    uint32_t rem = (uint32_t)ctx->block_len;
    ctx->count_lo += rem;
    if (ctx->count_lo < rem) ctx->count_hi++;
    while (ctx->block_len < 64u)
        ctx->block[ctx->block_len++] = 0u;
    registrar_b2s_compress(ctx, 0xFFFFFFFFu);
    memcpy(digest32, ctx->state, sizeof(ctx->state));
}

static void registrar_mac_hex(
    const uint8_t *key_bytes,
    size_t key_len,
    const char *msg,
    size_t msg_len,
    char *hex65)
{
    static const char HEX_DIGITS[] = "0123456789abcdef";
    uint8_t digest[32];
    RegistrarBlake2s ctx;
    size_t idx;
    registrar_b2s_init(&ctx, key_bytes, key_len);
    registrar_b2s_update(&ctx, (const uint8_t *)msg, msg_len);
    registrar_b2s_final(&ctx, digest);
    for (idx = 0u; idx < 32u; idx++) {
        hex65[idx * 2u] = HEX_DIGITS[(digest[idx] >> 4u) & 15u];
        hex65[idx * 2u + 1u] = HEX_DIGITS[digest[idx] & 15u];
    }
    hex65[64] = '\0';
}

static int32_t registrar_verify_mac(const char *got_hex, const char *want_hex)
{
    uint32_t diff = 0u;
    size_t idx;
    for (idx = 0u; idx < 64u; idx++) {
        if (got_hex[idx] == '\0') return 0;
        diff |= (uint32_t)((uint8_t)got_hex[idx] ^ (uint8_t)want_hex[idx]);
    }
    return (got_hex[64] == '\0' && diff == 0u) ? 1 : 0;
}
