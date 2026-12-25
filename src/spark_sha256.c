#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_error_site.h"

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define SPARK_SHA256_BLOCK_BYTES 64u
#define SPARK_SHA256_ROUND_COUNT 64u
#define SPARK_SHA256_PIPELINE_BUFFER_BYTES (4ull * 1024ull * 1024ull)
#define SPARK_SHA256_PIPELINE_BUFFERS 2u

static const uint32_t ShaRoundK[SPARK_SHA256_ROUND_COUNT] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static uint32_t ShaRotr(uint32_t value, uint32_t bits)
{
    return (value >> bits) | (value << (32u - bits));
}

static uint32_t ShaLoadBe(const uint8_t *bytes)
{
    return ((uint32_t)bytes[0] << 24u) | ((uint32_t)bytes[1] << 16u) | ((uint32_t)bytes[2] << 8u) | (uint32_t)bytes[3];
}

static void ShaStoreBe(uint8_t *bytes, uint64_t value)
{
    uint32_t index;
    for (index = 0u; index < 8u; ++index) {
        bytes[7u - index] = (uint8_t)(value & 0xffu);
        value >>= 8u;
    }
}

static void ShaSchedule(uint32_t words[SPARK_SHA256_ROUND_COUNT], const uint8_t block[SPARK_SHA256_BLOCK_BYTES])
{
    uint32_t i;
    for (i = 0u; i < 16u; ++i)
        words[i] = ShaLoadBe(block + (i * 4u));
    for (i = 16u; i < SPARK_SHA256_ROUND_COUNT; ++i) {
        uint32_t s0 = ShaRotr(words[i - 15u], 7u) ^ ShaRotr(words[i - 15u], 18u) ^ (words[i - 15u] >> 3u);
        uint32_t s1 = ShaRotr(words[i - 2u], 17u) ^ ShaRotr(words[i - 2u], 19u) ^ (words[i - 2u] >> 10u);
        words[i] = words[i - 16u] + s0 + words[i - 7u] + s1;
    }
}

static void ShaTransform(uint32_t state[8], const uint8_t block[SPARK_SHA256_BLOCK_BYTES])
{
    uint32_t words[SPARK_SHA256_ROUND_COUNT];
    uint32_t w[8];
    uint32_t i;

    ShaSchedule(words, block);
    memcpy(w, state, sizeof(w));
    for (i = 0u; i < SPARK_SHA256_ROUND_COUNT; ++i) {
        uint32_t s1 = ShaRotr(w[4], 6u) ^ ShaRotr(w[4], 11u) ^ ShaRotr(w[4], 25u);
        uint32_t ch = (w[4] & w[5]) ^ ((~w[4]) & w[6]);
        uint32_t t1 = w[7] + s1 + ch + ShaRoundK[i] + words[i];
        uint32_t s0 = ShaRotr(w[0], 2u) ^ ShaRotr(w[0], 13u) ^ ShaRotr(w[0], 22u);
        uint32_t maj = (w[0] & w[1]) ^ (w[0] & w[2]) ^ (w[1] & w[2]);
        uint32_t t2 = s0 + maj;
        w[7] = w[6];
        w[6] = w[5];
        w[5] = w[4];
        w[4] = w[3] + t1;
        w[3] = w[2];
        w[2] = w[1];
        w[1] = w[0];
        w[0] = t1 + t2;
    }
    for (i = 0u; i < 8u; ++i)
        state[i] += w[i];
}

static void ShaBlocksPortable(uint32_t state[8], const uint8_t *data, size_t block_count)
{
    while (block_count != 0u) {
        ShaTransform(state, data);
        data += SPARK_SHA256_BLOCK_BYTES;
        block_count--;
    }
}

typedef void (*ShaBlocksFn)(uint32_t state[8], const uint8_t *data, size_t block_count);

#if defined(__aarch64__) && defined(__ARM_NEON) && (defined(__GNUC__) || defined(__clang__))
static ShaBlocksFn g_transform_blocks = ShaBlocksPortable;
#include <arm_neon.h>
#if defined(__GNUC__) && !defined(__clang__)
#define SPARK_SHA256_SHA2_TARGET __attribute__((target("arch=armv8-a+sha2")))
#else
#define SPARK_SHA256_SHA2_TARGET __attribute__((target("sha2")))
#endif

SPARK_SHA256_SHA2_TARGET
static void ShaBlocksArm(uint32_t state[8], const uint8_t *data, size_t block_count)
{
    uint32x4_t m[4];
    size_t quad;

    while (block_count != 0u) {
        const uint32_t *constants = ShaRoundK;
        uint32x4_t save_abcd = vld1q_u32(state);
        uint32x4_t save_efgh = vld1q_u32(state + 4u);
        uint32x4_t abcd = save_abcd;
        uint32x4_t efgh = save_efgh;
        m[0] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data)));
        m[1] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 16u)));
        m[2] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 32u)));
        m[3] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 48u)));
#define SPARK_SHA256_SHA2_ROUND(message_quad)                                  \
        do {                                                                   \
            uint32x4_t msg = vaddq_u32((message_quad), vld1q_u32(constants));  \
            uint32x4_t prev = abcd;                                            \
            constants += 4u;                                                   \
            abcd = vsha256hq_u32(abcd, efgh, msg);                             \
            efgh = vsha256h2q_u32(efgh, prev, msg);                            \
        } while (0)
        SPARK_SHA256_SHA2_ROUND(m[0]);
        SPARK_SHA256_SHA2_ROUND(m[1]);
        SPARK_SHA256_SHA2_ROUND(m[2]);
        SPARK_SHA256_SHA2_ROUND(m[3]);
        for (quad = 4u; quad < 16u; ++quad) {
            uint32x4_t part = vsha256su0q_u32(m[quad & 3u], m[(quad + 1u) & 3u]);
            m[quad & 3u] = vsha256su1q_u32(part, m[(quad + 2u) & 3u], m[(quad + 3u) & 3u]);
            SPARK_SHA256_SHA2_ROUND(m[quad & 3u]);
        }
#undef SPARK_SHA256_SHA2_ROUND
        vst1q_u32(state, vaddq_u32(abcd, save_abcd));
        vst1q_u32(state + 4u, vaddq_u32(efgh, save_efgh));
        data += 64u;
        block_count--;
    }
}

#if defined(__APPLE__)
#include <sys/sysctl.h>
static int32_t ShaHasArm(void)
{
    int32_t value = 0;
    size_t value_size = sizeof(value);
    return sysctlbyname("hw.optional.arm.FEAT_SHA256", &value, &value_size, 0, 0) == 0 && value == 1;
}
#elif defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_SHA2
#define HWCAP_SHA2 (1u << 6)
#endif
static int32_t ShaHasArm(void)
{
    return (getauxval(AT_HWCAP) & (uint64_t)HWCAP_SHA2) != 0u;
}
#else
static int32_t ShaHasArm(void)
{
    return 0;
}
#endif

static ShaBlocksFn ShaPickBlocks(void)
{
    static atomic_uint selected;
    uint32_t expected = 0u;
    if (atomic_compare_exchange_strong(&selected, &expected, 1u) && ShaHasArm())
        g_transform_blocks = ShaBlocksArm;
    return g_transform_blocks;
}
#else
static ShaBlocksFn ShaPickBlocks(void)
{
    return ShaBlocksPortable;
}
#endif

void SparkSha256Initialize(SparkSha256Context *context)
{
    if (context == 0) return;
    context->state[0] = 0x6a09e667u;
    context->state[1] = 0xbb67ae85u;
    context->state[2] = 0x3c6ef372u;
    context->state[3] = 0xa54ff53au;
    context->state[4] = 0x510e527fu;
    context->state[5] = 0x9b05688cu;
    context->state[6] = 0x1f83d9abu;
    context->state[7] = 0x5be0cd19u;
    context->total_bytes = 0u;
    context->block_bytes = 0u;
    memset(context->block, 0, sizeof(context->block));
}

void SparkSha256Update(SparkSha256Context *context, const void *data, size_t data_bytes)
{
    const uint8_t *input = (const uint8_t *)data;
    size_t rem = data_bytes;

    if (context == 0 || data == 0 || data_bytes == 0u) return;
    context->total_bytes += (uint64_t)data_bytes;
    if (context->block_bytes != 0u) {
        size_t avail = SPARK_SHA256_BLOCK_BYTES - context->block_bytes;
        size_t take = rem < avail ? rem : avail;
        memcpy(context->block + context->block_bytes, input, take);
        context->block_bytes += (uint32_t)take;
        input += take;
        rem -= take;
        if (context->block_bytes == SPARK_SHA256_BLOCK_BYTES) {
            ShaTransform(context->state, context->block);
            context->block_bytes = 0u;
        }
    }
    if (rem >= SPARK_SHA256_BLOCK_BYTES) {
        size_t blocks = rem / SPARK_SHA256_BLOCK_BYTES;
        ShaPickBlocks()(context->state, input, blocks);
        input += blocks * SPARK_SHA256_BLOCK_BYTES;
        rem -= blocks * SPARK_SHA256_BLOCK_BYTES;
    }
    if (rem != 0u) {
        memcpy(context->block, input, rem);
        context->block_bytes = (uint32_t)rem;
    }
}

void SparkSha256Finalize(SparkSha256Context *context, uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
    uint64_t total_bits;
    uint32_t i;

    if (context == 0 || digest == 0) return;
    total_bits = context->total_bytes * 8u;
    context->block[context->block_bytes++] = 0x80u;
    if (context->block_bytes > 56u) {
        memset(context->block + context->block_bytes, 0, SPARK_SHA256_BLOCK_BYTES - context->block_bytes);
        ShaTransform(context->state, context->block);
        context->block_bytes = 0u;
    }
    memset(context->block + context->block_bytes, 0, 56u - context->block_bytes);
    ShaStoreBe(context->block + 56u, total_bits);
    ShaTransform(context->state, context->block);
    for (i = 0u; i < 8u; ++i) {
        digest[(i * 4u) + 0u] = (uint8_t)(context->state[i] >> 24u);
        digest[(i * 4u) + 1u] = (uint8_t)(context->state[i] >> 16u);
        digest[(i * 4u) + 2u] = (uint8_t)(context->state[i] >> 8u);
        digest[(i * 4u) + 3u] = (uint8_t)context->state[i];
    }
    memset(context, 0, sizeof(*context));
}

void SparkSha256DigestToHex(const uint8_t digest[SPARK_SHA256_DIGEST_BYTES], char hex[SPARK_SHA256_HEX_BYTES])
{
    static const char HexDigits[] = "0123456789abcdef";
    uint32_t i;

    if (digest == 0 || hex == 0) return;
    for (i = 0u; i < SPARK_SHA256_DIGEST_BYTES; ++i) {
        hex[i * 2u] = HexDigits[digest[i] >> 4u];
        hex[(i * 2u) + 1u] = HexDigits[digest[i] & 0x0fu];
    }
    hex[SPARK_SHA256_HEX_BYTES - 1u] = '\0';
}

SparkStatus SparkSha256Bytes(const void *data, size_t data_bytes, char hex[SPARK_SHA256_HEX_BYTES])
{
    SparkSha256Context context;
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES];

    if ((data == 0 && data_bytes != 0u) || hex == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkSha256Initialize(&context);
    SparkSha256Update(&context, data, data_bytes);
    SparkSha256Finalize(&context, digest);
    SparkSha256DigestToHex(digest, hex);
    return SPARK_STATUS_OK;
}

typedef struct ShaPipe {
    int32_t fd;
    pthread_t reader;
    int32_t started;
    pthread_mutex_t mutex;
    pthread_cond_t progress;
    uint8_t *buffers[SPARK_SHA256_PIPELINE_BUFFERS];
    size_t bytes[SPARK_SHA256_PIPELINE_BUFFERS];
    uint64_t filled;
    uint64_t hashed;
    int32_t eof;
    int32_t failure;
} ShaPipe;

static size_t ShaReadChunk(ShaPipe *pipe, uint64_t fill_index)
{
    size_t got = 0u;
    uint8_t *buf = pipe->buffers[fill_index % SPARK_SHA256_PIPELINE_BUFFERS];
    while (got < (size_t)SPARK_SHA256_PIPELINE_BUFFER_BYTES) {
        off_t off = (off_t)(fill_index * SPARK_SHA256_PIPELINE_BUFFER_BYTES + got);
        ssize_t n = pread(pipe->fd, buf + got, (size_t)SPARK_SHA256_PIPELINE_BUFFER_BYTES - got, off);
        if (n > 0) {
            got += (size_t)n;
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0)
            pipe->failure = 1;
        else
            pipe->eof = 1;
        break;
    }
    return got;
}

static void *ShaPipeReader(void *argument)
{
    ShaPipe *pipe = (ShaPipe *)argument;
    uint64_t fill_index = 0u;

    for (;;) {
        size_t got;
        pthread_mutex_lock(&pipe->mutex);
        while (pipe->failure == 0 && fill_index >= pipe->hashed + SPARK_SHA256_PIPELINE_BUFFERS)
            pthread_cond_wait(&pipe->progress, &pipe->mutex);
        pthread_mutex_unlock(&pipe->mutex);
        if (pipe->failure != 0) break;
        got = ShaReadChunk(pipe, fill_index);
        pthread_mutex_lock(&pipe->mutex);
        pipe->bytes[fill_index % SPARK_SHA256_PIPELINE_BUFFERS] = got;
        pipe->filled = fill_index + 1u;
        pthread_cond_broadcast(&pipe->progress);
        pthread_mutex_unlock(&pipe->mutex);
        if (pipe->eof != 0 || pipe->failure != 0) break;
        fill_index++;
    }
    return 0;
}

static void ShaPipeConsume(ShaPipe *pipe, SparkSha256Context *context)
{
    uint64_t hash_index = 0u;
    for (;;) {
        const uint8_t *data;
        size_t bytes;
        pthread_mutex_lock(&pipe->mutex);
        while (pipe->hashed == pipe->filled && pipe->eof == 0 && pipe->failure == 0)
            pthread_cond_wait(&pipe->progress, &pipe->mutex);
        if (pipe->hashed == pipe->filled) {
            pthread_mutex_unlock(&pipe->mutex);
            break;
        }
        data = pipe->buffers[hash_index % SPARK_SHA256_PIPELINE_BUFFERS];
        bytes = pipe->bytes[hash_index % SPARK_SHA256_PIPELINE_BUFFERS];
        pthread_mutex_unlock(&pipe->mutex);
        SparkSha256Update(context, data, bytes);
        hash_index++;
        pthread_mutex_lock(&pipe->mutex);
        pipe->hashed = hash_index;
        pthread_cond_broadcast(&pipe->progress);
        pthread_mutex_unlock(&pipe->mutex);
    }
}

static void ShaPipeFallback(ShaPipe *pipe, SparkSha256Context *context)
{
    uint8_t *buf = pipe->buffers[0];
    uint64_t idx = 0u;

    if (buf == 0) {
        pipe->failure = 1;
        return;
    }
    for (;;) {
        off_t off = (off_t)(idx * SPARK_SHA256_PIPELINE_BUFFER_BYTES);
        ssize_t n = pread(pipe->fd, buf, (size_t)SPARK_SHA256_PIPELINE_BUFFER_BYTES, off);
        if (n > 0) {
            SparkSha256Update(context, buf, (size_t)n);
            idx++;
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) pipe->failure = 1;
        break;
    }
}

static SparkStatus ShaHashFd(int32_t fd, SparkSha256Context *context)
{
    ShaPipe pipe;
    int32_t i;

    memset(&pipe, 0, sizeof(pipe));
    if (pthread_mutex_init(&pipe.mutex, 0) != 0) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    if (pthread_cond_init(&pipe.progress, 0) != 0) {
        pthread_mutex_destroy(&pipe.mutex);
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    pipe.fd = fd;
    for (i = 0; i < (int32_t)SPARK_SHA256_PIPELINE_BUFFERS; i++) {
        pipe.buffers[i] = (uint8_t *)malloc((size_t)SPARK_SHA256_PIPELINE_BUFFER_BYTES);
        if (pipe.buffers[i] == 0) pipe.failure = 1;
    }
    if (pipe.failure == 0 && pthread_create(&pipe.reader, 0, ShaPipeReader, &pipe) == 0)
        pipe.started = 1;
    if (pipe.started != 0) {
        void *res = 0;
        ShaPipeConsume(&pipe, context);
        (void)pthread_join(pipe.reader, &res);
    } else if (pipe.failure == 0) {
        ShaPipeFallback(&pipe, context);
    }
    for (i = 0; i < (int32_t)SPARK_SHA256_PIPELINE_BUFFERS; i++)
        free(pipe.buffers[i]);
    pthread_cond_destroy(&pipe.progress);
    pthread_mutex_destroy(&pipe.mutex);
    return pipe.failure != 0 ? SPARK_STATUS_IO_ERROR : SPARK_STATUS_OK;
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
    status = ShaHashFd(fileno(file), &context);
    if (fclose(file) != 0 && status == SPARK_STATUS_OK) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    if (status != SPARK_STATUS_OK) return status;
    SparkSha256Finalize(&context, digest);
    SparkSha256DigestToHex(digest, hex);
    return SPARK_STATUS_OK;
}

bool ShaHexIsValid(const char *hex)
{
    uint32_t i;

    if (hex == 0 || strlen(hex) != SPARK_SHA256_HEX_BYTES - 1u) return false;
    for (i = 0u; i < SPARK_SHA256_HEX_BYTES - 1u; ++i) {
        char c = hex[i];
        int32_t is_digit = c >= '0' && c <= '9';
        int32_t is_lower = c >= 'a' && c <= 'f';
        if (!is_digit && !is_lower) return false;
    }
    return true;
}

static int32_t ShaHexNibble(char value)
{
    if (value >= '0' && value <= '9') return value - '0';
    if (value >= 'a' && value <= 'f') return value - 'a' + 10;
    return -1;
}

SparkStatus ShaShaHexDigest(const char *hex, uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
    uint8_t parsed[SPARK_SHA256_DIGEST_BYTES];
    uint32_t i;

    if (hex == 0 || digest == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    for (i = 0u; i < SPARK_SHA256_DIGEST_BYTES; ++i) {
        int32_t high = ShaHexNibble(hex[2u * i]);
        int32_t low = ShaHexNibble(hex[2u * i + 1u]);
        if (high < 0 || low < 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        parsed[i] = (uint8_t)((high << 4) | low);
    }
    memcpy(digest, parsed, sizeof(parsed));
    return SPARK_STATUS_OK;
}
