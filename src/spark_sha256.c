#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_error_site.h"

#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stdalign.h>
#include <stdatomic.h>
#include "spark_hex.h"
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#define SPARK_SHA256_BLOCK_BYTES 64u
#define SPARK_SHA256_ROUND_COUNT 64u
#define SPARK_SHA256_PIPE_BUF_BYTES 32768u
#define SPARK_SHA256_PIPE_BUFFERS 2u

static const uint32_t SparkSha256RoundConstants[SPARK_SHA256_ROUND_COUNT] =
{
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static uint32_t rotr_u32(uint32_t value, uint32_t bits)
{
    return (value >> bits) | (value << (32u - bits));
}

static uint32_t load_be_u32(const uint8_t *bytes)
{
    return ((uint32_t)bytes[0] << 24u) | ((uint32_t)bytes[1] << 16u) |
           ((uint32_t)bytes[2] << 8u) | (uint32_t)bytes[3];
}

static void store_be_u64(uint8_t *bytes, uint64_t value)
{
    for (uint32_t idx = 0u; idx < 8u; ++idx)
        bytes[7u - idx] = (uint8_t)(value >> (idx * 8u));
}

static void sha256_expand_words(
    uint32_t words[SPARK_SHA256_ROUND_COUNT],
    const uint8_t block[SPARK_SHA256_BLOCK_BYTES])
{
    uint32_t r;
    for (r = 0u; r < 16u; ++r)
        words[r] = load_be_u32(block + (r * 4u));
    for (r = 16u; r < SPARK_SHA256_ROUND_COUNT; ++r) {
        uint32_t s0 = rotr_u32(words[r - 15u], 7u) ^
            rotr_u32(words[r - 15u], 18u) ^ (words[r - 15u] >> 3u);
        uint32_t s1 = rotr_u32(words[r - 2u], 17u) ^
            rotr_u32(words[r - 2u], 19u) ^ (words[r - 2u] >> 10u);
        words[r] = words[r - 16u] + s0 + words[r - 7u] + s1;
    }
}

static void sha256_transform(
    uint32_t state[8],
    const uint8_t block[SPARK_SHA256_BLOCK_BYTES])
{
    uint32_t words[SPARK_SHA256_ROUND_COUNT], w[8], r;

    sha256_expand_words(words, block);
    memcpy(w, state, sizeof(w));
    for (r = 0u; r < SPARK_SHA256_ROUND_COUNT; ++r) {
        uint32_t s1 = rotr_u32(w[4], 6u) ^ rotr_u32(w[4], 11u) ^ rotr_u32(w[4], 25u);
        uint32_t ch = (w[4] & w[5]) ^ ((~w[4]) & w[6]);
        uint32_t t1 = w[7] + s1 + ch + SparkSha256RoundConstants[r] + words[r];
        uint32_t s0 = rotr_u32(w[0], 2u) ^ rotr_u32(w[0], 13u) ^ rotr_u32(w[0], 22u);
        uint32_t maj = (w[0] & w[1]) ^ (w[0] & w[2]) ^ (w[1] & w[2]);
        w[7] = w[6];
        w[6] = w[5];
        w[5] = w[4];
        w[4] = w[3] + t1;
        w[3] = w[2];
        w[2] = w[1];
        w[1] = w[0];
        w[0] = t1 + s0 + maj;
    }
    for (r = 0u; r < 8u; ++r)
        state[r] += w[r];
}

static void blocks_portable(uint32_t state[8], const uint8_t *data, size_t block_count)
{
    while (block_count != 0u) {
        sha256_transform(state, data);
        data += SPARK_SHA256_BLOCK_BYTES;
        block_count--;
    }
}

typedef void (*SparkSha256BlocksFn)(uint32_t state[8], const uint8_t *data, size_t block_count);

#if defined(__aarch64__) && defined(__ARM_NEON) && \
    (defined(__GNUC__) || defined(__clang__))
static SparkSha256BlocksFn g_transform_blocks = blocks_portable;
#include <arm_neon.h>
#if defined(__GNUC__) && !defined(__clang__)
#define SPARK_SHA256_SHA2_TARGET __attribute__((target("arch=armv8-a+sha2")))
#else
#define SPARK_SHA256_SHA2_TARGET __attribute__((target("sha2")))
#endif

SPARK_SHA256_SHA2_TARGET
static void blocks_arm_neon(uint32_t state[8], const uint8_t *data, size_t block_count)
{
    while (block_count != 0u) {
        uint32x4_t save_a = vld1q_u32(state), save_e = vld1q_u32(state + 4u);
        uint32x4_t abcd = save_a, efgh = save_e, m[4];
        size_t q;
        for (q = 0u; q < 16u; ++q) {
            uint32x4_t msg, prev = abcd;
            if (q < 4u) {
                m[q] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + q * 16u)));
            } else {
                uint32x4_t p = vsha256su0q_u32(m[q & 3u], m[(q + 1u) & 3u]);
                m[q & 3u] = vsha256su1q_u32(p, m[(q + 2u) & 3u], m[(q + 3u) & 3u]);
            }
            msg = vaddq_u32(m[q & 3u], vld1q_u32(SparkSha256RoundConstants + q * 4u));
            abcd = vsha256hq_u32(abcd, efgh, msg);
            efgh = vsha256h2q_u32(efgh, prev, msg);
        }
        vst1q_u32(state, vaddq_u32(abcd, save_a));
        vst1q_u32(state + 4u, vaddq_u32(efgh, save_e));
        data += 64u;
        block_count--;
    }
}

#if defined(__APPLE__)
#include <sys/sysctl.h>
static int32_t cpu_has_arm_sha(void)
{
    int32_t value = 0;
    size_t value_size = sizeof(value);
    return sysctlbyname("hw.optional.arm.FEAT_SHA256", &value, &value_size, 0, 0) == 0 &&
           value == 1;
}
#elif defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_SHA2
#define HWCAP_SHA2 (1u << 6)
#endif
static int32_t cpu_has_arm_sha(void)
{
    return ((uint64_t)getauxval(AT_HWCAP) & (uint64_t)HWCAP_SHA2) != 0u ? 1 : 0;
}
#else
static int32_t cpu_has_arm_sha(void)
{
    return 0;
}
#endif

static SparkSha256BlocksFn select_block_fn(void)
{
    static atomic_uint_fast32_t selected;
    uint_fast32_t expected = 0u;
    if (atomic_compare_exchange_strong(&selected, &expected, 1u))
        if (cpu_has_arm_sha() != 0) g_transform_blocks = blocks_arm_neon;
    return g_transform_blocks;
}
#else
static SparkSha256BlocksFn select_block_fn(void)
{
    return blocks_portable;
}
#endif

void SparkSha256Initialize(SparkSha256Context *context)
{
    static const uint32_t Iv[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    if (context == 0) return;
    memset(context, 0, sizeof(*context));
    memcpy(context->state, Iv, sizeof(Iv));
}

void SparkSha256Update(SparkSha256Context *context, const void *data, size_t data_bytes)
{
    const uint8_t *input;
    size_t rem;

    if (context == 0 || data == 0 || data_bytes == 0u) return;
    input = (const uint8_t *)data;
    rem = data_bytes;
    context->total_bytes += (uint64_t)data_bytes;

    if (context->block_bytes != 0u) {
        size_t avail = SPARK_SHA256_BLOCK_BYTES - context->block_bytes, copy_n = rem < avail ? rem : avail;
        memcpy(context->block + context->block_bytes, input, copy_n);
        context->block_bytes += (uint32_t)copy_n;
        input += copy_n;
        rem -= copy_n;
        if (context->block_bytes == SPARK_SHA256_BLOCK_BYTES) {
            sha256_transform(context->state, context->block);
            context->block_bytes = 0u;
        }
    }
    if (rem >= SPARK_SHA256_BLOCK_BYTES) {
        size_t blocks = rem / SPARK_SHA256_BLOCK_BYTES;
        select_block_fn()(context->state, input, blocks);
        input += blocks * SPARK_SHA256_BLOCK_BYTES;
        rem -= blocks * SPARK_SHA256_BLOCK_BYTES;
    }
    if (rem != 0u) {
        memcpy(context->block, input, rem);
        context->block_bytes = (uint32_t)rem;
    }
}

void SparkSha256Finalize(
    SparkSha256Context *context,
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
    uint64_t total_bits;
    uint32_t idx;

    if (context == 0 || digest == 0) return;
    total_bits = context->total_bytes * 8u;
    context->block[context->block_bytes++] = 0x80u;
    if (context->block_bytes > 56u) {
        memset(context->block + context->block_bytes, 0,
            SPARK_SHA256_BLOCK_BYTES - context->block_bytes);
        sha256_transform(context->state, context->block);
        context->block_bytes = 0u;
    }
    memset(context->block + context->block_bytes, 0, 56u - context->block_bytes);
    store_be_u64(context->block + 56u, total_bits);
    sha256_transform(context->state, context->block);

    for (idx = 0u; idx < 32u; ++idx)
        digest[idx] = (uint8_t)(context->state[idx >> 2u] >> ((3u - (idx & 3u)) * 8u));
    memset(context, 0, sizeof(*context));
}

void SparkSha256FormatHex(
    const uint8_t digest[SPARK_SHA256_DIGEST_BYTES],
    char hex[SPARK_SHA256_HEX_BYTES])
{
    spark_hex_encode_lower(digest, SPARK_SHA256_DIGEST_BYTES, hex);
}

SparkStatus SparkSha256Bytes(
    const void *data,
    size_t data_bytes,
    char hex[SPARK_SHA256_HEX_BYTES])
{
    SparkSha256Context context;
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES];

    if ((data == 0 && data_bytes != 0u) || hex == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkSha256Initialize(&context);
    SparkSha256Update(&context, data, data_bytes);
    SparkSha256Finalize(&context, digest);
    SparkSha256FormatHex(digest, hex);
    return SPARK_STATUS_OK;
}

#define SPARK_SHA256_STREAM_ACTIVE 0
#define SPARK_SHA256_STREAM_EOF 1
#define SPARK_SHA256_STREAM_ERROR 2

typedef struct SparkSha256FilePipeline {
    int32_t fd;
    pthread_t reader_thread;
    alignas(64) _Atomic uint64_t filled_count;
    alignas(64) _Atomic uint64_t hashed_count;
    alignas(64) _Atomic int32_t stream_state;
    uint8_t buffers[SPARK_SHA256_PIPE_BUFFERS][SPARK_SHA256_PIPE_BUF_BYTES];
    size_t buffer_bytes[SPARK_SHA256_PIPE_BUFFERS];
} SparkSha256FilePipeline;

static void sha256_spsc_pause(uint32_t *spins)
{
    if (*spins < 64u) {
        *spins += 1u;
        atomic_signal_fence(memory_order_seq_cst);
        return;
    }
    *spins = 0u;
    (void)sched_yield();
}

static size_t pread_pipe_slot(SparkSha256FilePipeline *pipe, uint64_t fill_idx, int32_t *next_state)
{
    uint8_t *dst = pipe->buffers[fill_idx % SPARK_SHA256_PIPE_BUFFERS];
    uint64_t base_off = fill_idx * (uint64_t)SPARK_SHA256_PIPE_BUF_BYTES;
    size_t read_bytes = 0u;

    *next_state = SPARK_SHA256_STREAM_ACTIVE;
    if (base_off > (uint64_t)INT64_MAX - (uint64_t)SPARK_SHA256_PIPE_BUF_BYTES) {
        *next_state = SPARK_SHA256_STREAM_ERROR;
        return 0u;
    }
    while (read_bytes < (size_t)SPARK_SHA256_PIPE_BUF_BYTES) {
        ssize_t chunk = pread(pipe->fd, dst + read_bytes,
            (size_t)SPARK_SHA256_PIPE_BUF_BYTES - read_bytes,
            (off_t)(base_off + read_bytes));
        if (chunk > 0) {
            read_bytes += (size_t)chunk;
            continue;
        }
        if (chunk < 0 && errno == EINTR) {
            continue;
        }
        *next_state = chunk < 0 ? SPARK_SHA256_STREAM_ERROR : SPARK_SHA256_STREAM_EOF;
        break;
    }
    return read_bytes;
}

static void *pipe_reader_main(void *argument)
{
    SparkSha256FilePipeline *pipe = (SparkSha256FilePipeline *)argument;
    uint64_t fill_idx = 0u;

    for (;;) {
        uint32_t spins = 0u;
        int32_t next_state = SPARK_SHA256_STREAM_ACTIVE;
        size_t got;
        while (fill_idx - atomic_load_explicit(&pipe->hashed_count, memory_order_acquire) >=
               SPARK_SHA256_PIPE_BUFFERS) {
            sha256_spsc_pause(&spins);
        }
        got = pread_pipe_slot(pipe, fill_idx, &next_state);
        pipe->buffer_bytes[fill_idx % SPARK_SHA256_PIPE_BUFFERS] = got;
        fill_idx += 1u;
        atomic_store_explicit(&pipe->filled_count, fill_idx, memory_order_release);
        if (next_state != SPARK_SHA256_STREAM_ACTIVE) {
            atomic_store_explicit(&pipe->stream_state, next_state, memory_order_release);
        }
        if (next_state != SPARK_SHA256_STREAM_ACTIVE) {
            break;
        }
    }
    return 0;
}

static bool wait_next_filled_slot(SparkSha256FilePipeline *pipe, uint64_t hash_idx)
{
    uint32_t spins = 0u;

    for (;;) {
        if (atomic_load_explicit(&pipe->filled_count, memory_order_acquire) > hash_idx) {
            return true;
        }
        if (atomic_load_explicit(&pipe->stream_state, memory_order_acquire) != SPARK_SHA256_STREAM_ACTIVE) {
            return atomic_load_explicit(&pipe->filled_count, memory_order_acquire) > hash_idx;
        }
        sha256_spsc_pause(&spins);
    }
}

static void drain_pipe_chunks(SparkSha256FilePipeline *pipe, SparkSha256Context *ctx)
{
    uint64_t hash_idx = 0u;
    void *reader_res = 0;

    while (wait_next_filled_slot(pipe, hash_idx)) {
        size_t slot = (size_t)(hash_idx % SPARK_SHA256_PIPE_BUFFERS);
        size_t bytes = pipe->buffer_bytes[slot];
        if (bytes > 0u) {
            SparkSha256Update(ctx, pipe->buffers[slot], bytes);
        }
        hash_idx += 1u;
        atomic_store_explicit(&pipe->hashed_count, hash_idx, memory_order_release);
    }
    (void)pthread_join(pipe->reader_thread, &reader_res);
}

static void read_pipe_sync(SparkSha256FilePipeline *pipe, SparkSha256Context *ctx)
{
    uint64_t slot = 0u;
    int32_t st = SPARK_SHA256_STREAM_ACTIVE;

    while (st == SPARK_SHA256_STREAM_ACTIVE) {
        size_t got = pread_pipe_slot(pipe, slot, &st);
        if (got > 0u) {
            SparkSha256Update(ctx, pipe->buffers[slot % SPARK_SHA256_PIPE_BUFFERS], got);
        }
        slot += 1u;
    }
    atomic_store_explicit(&pipe->stream_state, st, memory_order_relaxed);
}

static SparkStatus hash_file_piped(int32_t fd, SparkSha256Context *context)
{
    SparkSha256FilePipeline pipe;
    int32_t final_state;

    if (fd < 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(&pipe, 0, sizeof(pipe));
    pipe.fd = fd;
    atomic_init(&pipe.filled_count, 0u);
    atomic_init(&pipe.hashed_count, 0u);
    atomic_init(&pipe.stream_state, SPARK_SHA256_STREAM_ACTIVE);
    if (pthread_create(&pipe.reader_thread, 0, pipe_reader_main, &pipe) == 0) {
        drain_pipe_chunks(&pipe, context);
    } else {
        read_pipe_sync(&pipe, context);
    }
    final_state = atomic_load_explicit(&pipe.stream_state, memory_order_acquire);
    if (final_state == SPARK_SHA256_STREAM_ERROR) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkSha256File(const char *path, char hex[SPARK_SHA256_HEX_BYTES])
{
    FILE *file;
    SparkSha256Context context;
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
    SparkStatus status;

    if (path == 0 || hex == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    file = fopen(path, "rb");
    if (file == 0) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    SparkSha256Initialize(&context);
    status = hash_file_piped((int32_t)fileno(file), &context);
    if (fclose(file) != 0 && status == SPARK_STATUS_OK) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    if (status != SPARK_STATUS_OK) return status;
    SparkSha256Finalize(&context, digest);
    SparkSha256FormatHex(digest, hex);
    return SPARK_STATUS_OK;
}

static bool is_lower_hex_char(char c)
{
    if (c >= '0' && c <= '9') return true;
    return c >= 'a' && c <= 'f';
}

bool SparkSha256ValidHex(const char *hex)
{
    uint32_t idx;

    if (hex == 0 || strlen(hex) != SPARK_SHA256_HEX_BYTES - 1u) return false;
    for (idx = 0u; idx < SPARK_SHA256_HEX_BYTES - 1u; ++idx)
        if (!is_lower_hex_char(hex[idx])) return false;
    return true;
}

static int32_t hex_nibble(char value)
{
    if (value >= '0' && value <= '9') return (int32_t)(value - '0');
    if (value >= 'a' && value <= 'f') return (int32_t)(value - 'a' + 10);
    return -1;
}

SparkStatus SparkSha256ParseHex(
    const char *hex,
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
    uint8_t parsed[SPARK_SHA256_DIGEST_BYTES];
    uint32_t idx;

    if (hex == 0 || digest == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    for (idx = 0u; idx < SPARK_SHA256_DIGEST_BYTES; ++idx) {
        int32_t high = hex_nibble(hex[2u * idx]);
        int32_t low = hex_nibble(hex[2u * idx + 1u]);
        if (high < 0 || low < 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        parsed[idx] = (uint8_t)((high << 4) | low);
    }
    memcpy(digest, parsed, sizeof(parsed));
    return SPARK_STATUS_OK;
}
