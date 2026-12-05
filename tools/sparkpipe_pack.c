#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "spark_filesystem.h"
#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_named_pack.h"
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_status.h"

#define SP_PACK_HDR_SIZE 16u
#define SP_ST_PREFIX_SIZE 8u
#define SP_MAX_SHAPE_DIMS 8u
#define SP_NAME_CAP 256u
#define SP_PATH_CAP 4096u
#define SP_FP8_E4M3_GROUP 128u
#define SP_MX_GROUP 32u
#define SP_NVFP4_GROUP 16u
#define SP_FP8_E4M3_MAX 448.0f
#define SP_FP4_E2M1_MAX 6.0f
#define SP_MAX_TP_DEGREE 64u

typedef enum SpCodec
{
    SP_CODEC_BF16 = 0,
    SP_CODEC_FP8_E4M3 = 1,
    SP_CODEC_MXFP8 = 2,
    SP_CODEC_MXFP4 = 3,
    SP_CODEC_NVFP4 = 4
} SpCodec;

typedef enum SpSrcDtype
{
    SP_DTYPE_UNKNOWN = 0,
    SP_DTYPE_F32 = 1,
    SP_DTYPE_BF16 = 2,
    SP_DTYPE_F16 = 3,
    SP_DTYPE_F8_E4M3 = 4,
    SP_DTYPE_U8 = 5,
    SP_DTYPE_I32 = 6,
    SP_DTYPE_I64 = 7
} SpSrcDtype;

typedef enum SpShardMode
{
    SP_SHARD_REPLICATED = 0,
    SP_SHARD_ROW = 1,
    SP_SHARD_COL = 2,
    SP_SHARD_GROUP_ROW = 3,
    SP_SHARD_AXIS0_3D = 4
} SpShardMode;

typedef struct SpMappedFile
{
    char path[SP_PATH_CAP];
    char name[SP_NAME_CAP];
    int fd;
    size_t file_size;
    const uint8_t *base;
    uint64_t data_offset;
    SparkJsonDocument header_doc;
} SpMappedFile;

typedef struct SpTensorMeta
{
    char name[SP_NAME_CAP];
    size_t shard_index;
    SpSrcDtype dtype;
    uint32_t ndim;
    uint64_t shape[SP_MAX_SHAPE_DIMS];
    uint64_t data_begin;
    uint64_t data_end;
} SpTensorMeta;

typedef struct SpCheckpoint
{
    SpMappedFile *shards;
    size_t shard_count;
    size_t shard_cap;
    SpTensorMeta *tensors;
    size_t tensor_count;
    size_t tensor_cap;
} SpCheckpoint;

typedef struct SpOutTensor
{
    char name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    char kind[SPARK_NAMED_PACK_MAX_KIND_BYTES];
    uint64_t offset;
    uint64_t payload_size;
    uint32_t shape_count;
    uint32_t shape[SPARK_NAMED_PACK_MAX_SHAPE];
    bool has_global_scale;
    float global_scale;
} SpOutTensor;

typedef struct SpRankWriter
{
    uint32_t rank;
    char final_path[SP_PATH_CAP];
    char payload_path[SP_PATH_CAP + 16];
    FILE *payload_fp;
    uint64_t payload_offset;
    SpOutTensor *entries;
    size_t entry_count;
    size_t entry_cap;
    bool skip;
} SpRankWriter;

typedef struct SpShardRule
{
    char substr[SP_NAME_CAP];
    SpShardMode mode;
} SpShardRule;

typedef struct SpContract
{
    char model_id[SP_NAME_CAP];
    uint32_t hidden_dimension;
    uint32_t layer_count;
    uint32_t vocabulary_size;
    uint32_t mtp_layers;
    uint32_t experts;
    uint32_t top_k;
    uint32_t intermediate;
    uint32_t moe_intermediate;
    bool is_step5;
    SpCodec default_codec;
    bool has_default_codec;
    SpShardRule *rules;
    size_t rule_count;
} SpContract;

typedef struct SpSpan
{
    uint64_t begin;
    uint64_t end;
} SpSpan;

static uint64_t SpReadU64Le(const uint8_t *ptr)
{
    uint64_t value = 0u;
    uint32_t i;
    for (i = 0u; i < sizeof(uint64_t); ++i)
    {
        value |= (uint64_t)ptr[i] << (i * 8u);
    }
    return value;
}

static void SpWriteU32Le(uint8_t *ptr, uint32_t value)
{
    uint32_t i;
    for (i = 0u; i < sizeof(uint32_t); ++i)
    {
        ptr[i] = (uint8_t)((value >> (i * 8u)) & 0xffu);
    }
}

static void SpWriteU64Le(uint8_t *ptr, uint64_t value)
{
    uint32_t i;
    for (i = 0u; i < sizeof(uint64_t); ++i)
    {
        ptr[i] = (uint8_t)((value >> (i * 8u)) & 0xffu);
    }
}

static uint32_t SpReadU32Bits(float value)
{
    uint32_t bits = 0u;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static float SpFromU32Bits(uint32_t bits)
{
    float value = 0.0f;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static float SpBf16ToF32(uint16_t raw)
{
    return SpFromU32Bits((uint32_t)raw << 16u);
}

static uint16_t SpF32ToBf16(float value)
{
    uint32_t bits = SpReadU32Bits(value);
    uint32_t exp = (bits >> 23u) & 0xffu;
    uint32_t frac = bits & 0x7fffffu;
    if (exp == 0xffu && frac != 0u)
    {
        return (uint16_t)((bits >> 16u) | 0x0040u);
    }
    uint32_t lsb = (bits >> 16u) & 1u;
    bits += 0x7fffu + lsb;
    return (uint16_t)(bits >> 16u);
}

static float SpF16ToF32(uint16_t raw)
{
    uint32_t sign = ((uint32_t)(raw >> 15u)) << 31u;
    uint32_t exp = (raw >> 10u) & 0x1fu;
    uint32_t frac = raw & 0x3ffu;
    if (exp == 0u)
    {
        if (frac == 0u)
        {
            return SpFromU32Bits(sign);
        }
        while ((frac & 0x400u) == 0u)
        {
            frac <<= 1u;
            exp -= 1u;
        }
        exp += 1u;
        frac &= ~0x400u;
    }
    else if (exp == 31u)
    {
        return SpFromU32Bits(sign | 0x7f800000u | (frac << 13u));
    }
    return SpFromU32Bits(sign | ((exp + 112u) << 23u) | (frac << 13u));
}

static float SpFp8E4M3ToF32(uint8_t raw)
{
    uint32_t sign = ((uint32_t)(raw >> 7u)) << 31u;
    uint32_t exp = (raw >> 3u) & 0xfu;
    uint32_t mant = raw & 0x7u;
    if (exp == 15u && mant == 7u)
    {
        return SpFromU32Bits(sign | 0x7fc00000u);
    }
    if (exp == 0u)
    {
        if (mant == 0u)
        {
            return SpFromU32Bits(sign);
        }
        float val = ldexpf((float)mant, -9);
        return sign ? -val : val;
    }
    float val = ldexpf(1.0f + (float)mant / 8.0f, (int)exp - 7);
    return sign ? -val : val;
}

static uint8_t SpF32ToFp8E4M3(float value)
{
    if (isnan(value))
    {
        return 0x7fu;
    }
    uint8_t sign = (SpReadU32Bits(value) >> 31u) ? 0x80u : 0x00u;
    float abs_v = fabsf(value);
    if (abs_v >= SP_FP8_E4M3_MAX)
    {
        return (uint8_t)(sign | 0x7eu);
    }
    if (abs_v == 0.0f)
    {
        return sign;
    }
    int exp = 0;
    float frac = frexpf(abs_v, &exp);
    int unbiased = exp - 1;
    if (unbiased < -6)
    {
        float scaled = ldexpf(abs_v, 9);
        int q = (int)nearbyintf(scaled);
        if (q <= 0)
        {
            return sign;
        }
        if (q >= 8)
        {
            return (uint8_t)(sign | 0x08u);
        }
        return (uint8_t)(sign | (uint8_t)q);
    }
    float mant_f = (frac * 2.0f - 1.0f) * 8.0f;
    int mant = (int)nearbyintf(mant_f);
    int biased = unbiased + 7;
    if (mant >= 8)
    {
        mant = 0;
        biased += 1;
    }
    if (biased >= 15 && mant >= 7)
    {
        biased = 15;
        mant = 6;
    }
    if (biased > 15)
    {
        return (uint8_t)(sign | 0x7eu);
    }
    return (uint8_t)(sign | ((uint8_t)biased << 3u) | (uint8_t)mant);
}

static uint8_t SpF32ToUe8m0(float scale)
{
    if (!(scale > 0.0f) || isinf(scale) || isnan(scale))
    {
        return 0x7fu;
    }
    int exp = 0;
    float frac = frexpf(scale, &exp);
    int e = exp - 1;
    if (frac > 0.5f)
    {
        e += 1;
    }
    int biased = e + 127;
    if (biased < 0)
    {
        biased = 0;
    }
    if (biased > 254)
    {
        biased = 254;
    }
    return (uint8_t)biased;
}

static float SpUe8m0ToF32(uint8_t raw)
{
    return ldexpf(1.0f, (int)raw - 127);
}

static uint8_t SpF32ToFp4E2M1(float value)
{
    static const float table[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    uint8_t sign = (SpReadU32Bits(value) >> 31u) ? 0x08u : 0x00u;
    float abs_v = fabsf(value);
    uint8_t best = 0u;
    float best_err = fabsf(abs_v - table[0]);
    uint8_t i;
    for (i = 1u; i < 8u; ++i)
    {
        float err = fabsf(abs_v - table[i]);
        if (err < best_err || (err == best_err && (i & 1u) == 0u))
        {
            best_err = err;
            best = i;
        }
    }
    return (uint8_t)(sign | best);
}

static const char *SpCodecName(SpCodec codec)
{
    switch (codec)
    {
        case SP_CODEC_BF16: return "bf16";
        case SP_CODEC_FP8_E4M3: return "fp8_e4m3";
        case SP_CODEC_MXFP8: return "mxfp8";
        case SP_CODEC_MXFP4: return "mxfp4";
        case SP_CODEC_NVFP4: return "nvfp4";
    }
    return "bf16";
}

static bool SpParseCodec(const char *text, SpCodec *out)
{
    if (strcmp(text, "bf16") == 0 || strcmp(text, "BF16") == 0)
    {
        *out = SP_CODEC_BF16;
        return true;
    }
    if (strcmp(text, "fp8") == 0 || strcmp(text, "fp8_e4m3") == 0 || strcmp(text, "FP8_E4M3") == 0)
    {
        *out = SP_CODEC_FP8_E4M3;
        return true;
    }
    if (strcmp(text, "mxfp8") == 0 || strcmp(text, "MXFP8") == 0)
    {
        *out = SP_CODEC_MXFP8;
        return true;
    }
    if (strcmp(text, "mxfp4") == 0 || strcmp(text, "MXFP4") == 0)
    {
        *out = SP_CODEC_MXFP4;
        return true;
    }
    if (strcmp(text, "nvfp4") == 0 || strcmp(text, "NVFP4") == 0)
    {
        *out = SP_CODEC_NVFP4;
        return true;
    }
    return false;
}

static SpSrcDtype SpParseSrcDtype(const char *dtype)
{
    if (strcmp(dtype, "F32") == 0) return SP_DTYPE_F32;
    if (strcmp(dtype, "BF16") == 0) return SP_DTYPE_BF16;
    if (strcmp(dtype, "F16") == 0) return SP_DTYPE_F16;
    if (strcmp(dtype, "F8_E4M3") == 0) return SP_DTYPE_F8_E4M3;
    if (strcmp(dtype, "U8") == 0 || strcmp(dtype, "I8") == 0 || strcmp(dtype, "F8_E8M0") == 0) return SP_DTYPE_U8;
    if (strcmp(dtype, "I32") == 0) return SP_DTYPE_I32;
    if (strcmp(dtype, "I64") == 0) return SP_DTYPE_I64;
    return SP_DTYPE_UNKNOWN;
}

static const char *SpSrcDtypeName(SpSrcDtype dtype)
{
    switch (dtype)
    {
        case SP_DTYPE_F32: return "F32";
        case SP_DTYPE_BF16: return "BF16";
        case SP_DTYPE_F16: return "F16";
        case SP_DTYPE_F8_E4M3: return "F8_E4M3";
        case SP_DTYPE_U8: return "U8";
        case SP_DTYPE_I32: return "I32";
        case SP_DTYPE_I64: return "I64";
        case SP_DTYPE_UNKNOWN: break;
    }
    return "UNKNOWN";
}

static size_t SpSrcDtypeWidth(SpSrcDtype dtype)
{
    switch (dtype)
    {
        case SP_DTYPE_F32: return sizeof(float);
        case SP_DTYPE_BF16: return sizeof(uint16_t);
        case SP_DTYPE_F16: return sizeof(uint16_t);
        case SP_DTYPE_F8_E4M3: return sizeof(uint8_t);
        case SP_DTYPE_U8: return sizeof(uint8_t);
        case SP_DTYPE_I32: return sizeof(int32_t);
        case SP_DTYPE_I64: return sizeof(int64_t);
        case SP_DTYPE_UNKNOWN: break;
    }
    return 0u;
}

static float SpLoadElementF32(const uint8_t *base, SpSrcDtype dtype, size_t idx)
{
    if (dtype == SP_DTYPE_F32)
    {
        float v = 0.0f;
        memcpy(&v, base + idx * sizeof(float), sizeof(v));
        return v;
    }
    if (dtype == SP_DTYPE_BF16)
    {
        uint16_t raw = 0u;
        memcpy(&raw, base + idx * sizeof(uint16_t), sizeof(raw));
        return SpBf16ToF32(raw);
    }
    if (dtype == SP_DTYPE_F16)
    {
        uint16_t raw = 0u;
        memcpy(&raw, base + idx * sizeof(uint16_t), sizeof(raw));
        return SpF16ToF32(raw);
    }
    if (dtype == SP_DTYPE_F8_E4M3)
    {
        return SpFp8E4M3ToF32(base[idx]);
    }
    if (dtype == SP_DTYPE_U8)
    {
        return (float)base[idx];
    }
    return 0.0f;
}

static int SpCmpStrPtr(const void *a, const void *b)
{
    const char *const *sa = (const char *const *)a;
    const char *const *sb = (const char *const *)b;
    return strcmp(*sa, *sb);
}

static int SpCmpTensorMeta(const void *a, const void *b)
{
    const SpTensorMeta *ta = (const SpTensorMeta *)a;
    const SpTensorMeta *tb = (const SpTensorMeta *)b;
    return strcmp(ta->name, tb->name);
}

static int SpCmpSpan(const void *a, const void *b)
{
    const SpSpan *sa = (const SpSpan *)a;
    const SpSpan *sb = (const SpSpan *)b;
    if (sa->begin < sb->begin) return -1;
    if (sa->begin > sb->begin) return 1;
    if (sa->end < sb->end) return -1;
    if (sa->end > sb->end) return 1;
    return 0;
}

static bool SpHasSuffix(const char *str, const char *suffix)
{
    size_t sl = strlen(str);
    size_t fl = strlen(suffix);
    return sl >= fl && strcmp(str + sl - fl, suffix) == 0;
}

static int32_t SpNextChildToken(const SparkJsonDocument *doc, int32_t parent, int32_t after)
{
    int32_t i;
    for (i = after + 1; i < (int32_t)doc->token_count; ++i)
    {
        if (doc->tokens[i].parent == parent)
        {
            return i;
        }
        if (doc->tokens[i].start >= doc->tokens[parent].end)
        {
            break;
        }
    }
    return -1;
}

static void SpCheckpointDestroy(SpCheckpoint *ckpt)
{
    size_t i;
    for (i = 0u; i < ckpt->shard_count; ++i)
    {
        SparkJsonDocumentDestroy(&ckpt->shards[i].header_doc);
        if (ckpt->shards[i].base != 0 && ckpt->shards[i].file_size > 0u)
        {
            (void)munmap((void *)ckpt->shards[i].base, ckpt->shards[i].file_size);
        }
        if (ckpt->shards[i].fd >= 0)
        {
            (void)close(ckpt->shards[i].fd);
        }
    }
    free(ckpt->shards);
    free(ckpt->tensors);
    memset(ckpt, 0, sizeof(*ckpt));
}

static bool SpIsSafeName(const char *s)
{
    const char *p;
    if (s == 0 || s[0] == '\0') return false;
    if (strcmp(s, ".") == 0 || strcmp(s, "..") == 0) return false;
    if (strstr(s, "..") != 0) return false;
    for (p = s; *p != '\0'; ++p)
    {
        if (*p == '/' || *p == '\\' || (unsigned char)*p < 0x20u) return false;
    }
    return true;
}

static bool SpCheckpointAddShard(SpCheckpoint *ckpt, const char *dir_path, const char *shard_name)
{
    char full_path[SP_PATH_CAP];
    struct stat st;
    int fd;
    void *mapped;
    uint64_t hdr_len;
    size_t shard_idx;
    SpMappedFile *mf;
    SparkStatus status;
    int32_t root;
    int32_t key_tok;

    if (!SpIsSafeName(shard_name))
    {
        fprintf(stderr, "sparkpipe_pack: unsafe shard name %s\n", shard_name != 0 ? shard_name : "(null)");
        return false;
    }
    if (SparkJoinPath(dir_path, shard_name, full_path, (uint32_t)sizeof(full_path)) != SPARK_STATUS_OK)
    {
        fprintf(stderr, "sparkpipe_pack: path too long for shard %s\n", shard_name);
        return false;
    }
    fd = open(full_path, O_RDONLY);
    if (fd < 0)
    {
        fprintf(stderr, "sparkpipe_pack: open failed for %s: %s\n", full_path, strerror(errno));
        return false;
    }
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)SP_ST_PREFIX_SIZE)
    {
        fprintf(stderr, "sparkpipe_pack: invalid safetensors file %s\n", full_path);
        (void)close(fd);
        return false;
    }
    mapped = mmap(0, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED)
    {
        fprintf(stderr, "sparkpipe_pack: mmap failed for %s: %s\n", full_path, strerror(errno));
        (void)close(fd);
        return false;
    }
    hdr_len = SpReadU64Le((const uint8_t *)mapped);
    if (hdr_len == 0u || hdr_len > (uint64_t)st.st_size - SP_ST_PREFIX_SIZE)
    {
        fprintf(stderr, "sparkpipe_pack: corrupt safetensors header length in %s\n", full_path);
        (void)munmap(mapped, (size_t)st.st_size);
        (void)close(fd);
        return false;
    }
    if (ckpt->shard_count == ckpt->shard_cap)
    {
        size_t next_cap = ckpt->shard_cap == 0u ? 8u : ckpt->shard_cap * 2u;
        SpMappedFile *grown = (SpMappedFile *)realloc(ckpt->shards, next_cap * sizeof(*grown));
        if (grown == 0)
        {
            (void)munmap(mapped, (size_t)st.st_size);
            (void)close(fd);
            return false;
        }
        ckpt->shards = grown;
        ckpt->shard_cap = next_cap;
    }
    shard_idx = ckpt->shard_count++;
    mf = &ckpt->shards[shard_idx];
    memset(mf, 0, sizeof(*mf));
    (void)SparkCopyString(mf->path, (uint32_t)sizeof(mf->path), full_path);
    (void)SparkCopyString(mf->name, (uint32_t)sizeof(mf->name), shard_name);
    mf->fd = fd;
    mf->file_size = (size_t)st.st_size;
    mf->base = (const uint8_t *)mapped;
    mf->data_offset = SP_ST_PREFIX_SIZE + hdr_len;
    SparkJsonDocumentReset(&mf->header_doc);
    status = SparkJsonParseText((const char *)(mf->base + SP_ST_PREFIX_SIZE), (size_t)hdr_len, &mf->header_doc);
    if (status != SPARK_STATUS_OK)
    {
        fprintf(stderr, "sparkpipe_pack: invalid JSON header in %s\n", full_path);
        return false;
    }
    root = SparkJsonGetRootToken(&mf->header_doc);
    if (!SparkJsonTokenIsType(&mf->header_doc, root, SPARK_JSON_TOKEN_OBJECT))
    {
        fprintf(stderr, "sparkpipe_pack: header root is not JSON object in %s\n", full_path);
        return false;
    }
    key_tok = SpNextChildToken(&mf->header_doc, root, root);
    while (key_tok >= 0)
    {
        int32_t val_tok = SpNextChildToken(&mf->header_doc, root, key_tok);
        char *tname = 0;
        if (val_tok < 0)
        {
            return false;
        }
        if (SparkJsonCopyString(&mf->header_doc, key_tok, &tname) != SPARK_STATUS_OK)
        {
            return false;
        }
        if (strcmp(tname, "__metadata__") != 0)
        {
            int32_t dtype_tok = SparkJsonFindObjectMember(&mf->header_doc, val_tok, "dtype");
            int32_t shape_tok = SparkJsonFindObjectMember(&mf->header_doc, val_tok, "shape");
            int32_t offs_tok = SparkJsonFindObjectMember(&mf->header_doc, val_tok, "data_offsets");
            char *dtype_str = 0;
            uint32_t ndim;
            uint32_t d;
            uint64_t b_off = 0u;
            uint64_t e_off = 0u;
            SpTensorMeta *tm;

            if (dtype_tok < 0 || shape_tok < 0 || offs_tok < 0 ||
                SparkJsonCopyString(&mf->header_doc, dtype_tok, &dtype_str) != SPARK_STATUS_OK)
            {
                free(tname);
                free(dtype_str);
                fprintf(stderr, "sparkpipe_pack: malformed tensor entry in %s\n", full_path);
                return false;
            }
            if (SparkJsonGetArrayElementCount(&mf->header_doc, offs_tok) != 2u ||
                SparkJsonGetUInt64(&mf->header_doc, SparkJsonGetArrayElement(&mf->header_doc, offs_tok, 0u), &b_off) != SPARK_STATUS_OK ||
                SparkJsonGetUInt64(&mf->header_doc, SparkJsonGetArrayElement(&mf->header_doc, offs_tok, 1u), &e_off) != SPARK_STATUS_OK ||
                b_off > e_off || e_off > (uint64_t)mf->file_size - mf->data_offset)
            {
                fprintf(stderr, "sparkpipe_pack: out-of-range data_offsets for %s in %s\n", tname, shard_name);
                free(tname);
                free(dtype_str);
                return false;
            }
            ndim = SparkJsonGetArrayElementCount(&mf->header_doc, shape_tok);
            if (ndim > SP_MAX_SHAPE_DIMS)
            {
                free(tname);
                free(dtype_str);
                fprintf(stderr, "sparkpipe_pack: shape rank exceeds limit for %s\n", tname);
                return false;
            }
            if (ckpt->tensor_count == ckpt->tensor_cap)
            {
                size_t next_cap = ckpt->tensor_cap == 0u ? 64u : ckpt->tensor_cap * 2u;
                SpTensorMeta *grown = (SpTensorMeta *)realloc(ckpt->tensors, next_cap * sizeof(*grown));
                if (grown == 0)
                {
                    free(tname);
                    free(dtype_str);
                    return false;
                }
                ckpt->tensors = grown;
                ckpt->tensor_cap = next_cap;
            }
            tm = &ckpt->tensors[ckpt->tensor_count++];
            memset(tm, 0, sizeof(*tm));
            (void)SparkCopyString(tm->name, (uint32_t)sizeof(tm->name), tname);
            tm->shard_index = shard_idx;
            tm->dtype = SpParseSrcDtype(dtype_str);
            tm->ndim = ndim;
            for (d = 0u; d < ndim; ++d)
            {
                int32_t dim_tok = SparkJsonGetArrayElement(&mf->header_doc, shape_tok, d);
                if (dim_tok < 0 || SparkJsonGetUInt64(&mf->header_doc, dim_tok, &tm->shape[d]) != SPARK_STATUS_OK)
                {
                    free(tname);
                    free(dtype_str);
                    return false;
                }
            }
            tm->data_begin = mf->data_offset + b_off;
            tm->data_end = mf->data_offset + e_off;
            free(dtype_str);
        }
        free(tname);
        key_tok = SpNextChildToken(&mf->header_doc, root, val_tok);
    }
    return true;
}

static bool SpCheckpointLoad(const char *dir_path, SpCheckpoint *ckpt)
{
    char index_path[SP_PATH_CAP];
    char **shard_names = 0;
    size_t shard_name_count = 0u;
    size_t shard_name_cap = 0u;
    size_t i;
    bool ok = true;
    bool has_index = false;
    SparkJsonDocument idx_doc;
    int32_t wmap = -1;

    memset(ckpt, 0, sizeof(*ckpt));
    SparkJsonDocumentReset(&idx_doc);
    if (SparkJoinPath(dir_path, "model.safetensors.index.json", index_path, (uint32_t)sizeof(index_path)) == SPARK_STATUS_OK &&
        SparkPathExists(index_path))
    {
        int32_t root;
        int32_t key_tok;

        has_index = true;
        if (SparkJsonLoadFile(index_path, &idx_doc) != SPARK_STATUS_OK)
        {
            fprintf(stderr, "sparkpipe_pack: failed to parse %s\n", index_path);
            return false;
        }
        root = SparkJsonGetRootToken(&idx_doc);
        wmap = SparkJsonFindObjectMember(&idx_doc, root, "weight_map");
        if (wmap < 0 || !SparkJsonTokenIsType(&idx_doc, wmap, SPARK_JSON_TOKEN_OBJECT))
        {
            fprintf(stderr, "sparkpipe_pack: missing weight_map in %s\n", index_path);
            SparkJsonDocumentDestroy(&idx_doc);
            return false;
        }
        key_tok = SpNextChildToken(&idx_doc, wmap, wmap);
        while (key_tok >= 0)
        {
            int32_t val_tok = SpNextChildToken(&idx_doc, wmap, key_tok);
            char *sname = 0;
            bool seen = false;
            if (val_tok < 0 || SparkJsonCopyString(&idx_doc, val_tok, &sname) != SPARK_STATUS_OK)
            {
                free(sname);
                ok = false;
                break;
            }
            for (i = 0u; i < shard_name_count; ++i)
            {
                if (strcmp(shard_names[i], sname) == 0)
                {
                    seen = true;
                    break;
                }
            }
            if (!seen)
            {
                if (shard_name_count == shard_name_cap)
                {
                    size_t nc = shard_name_cap == 0u ? 8u : shard_name_cap * 2u;
                    char **grown = (char **)realloc(shard_names, nc * sizeof(*grown));
                    if (grown == 0)
                    {
                        free(sname);
                        ok = false;
                        break;
                    }
                    shard_names = grown;
                    shard_name_cap = nc;
                }
                shard_names[shard_name_count++] = sname;
            }
            else
            {
                free(sname);
            }
            key_tok = SpNextChildToken(&idx_doc, wmap, val_tok);
        }
    }
    else
    {
        DIR *dir = opendir(dir_path);
        struct dirent *ent;
        if (dir == 0)
        {
            fprintf(stderr, "sparkpipe_pack: cannot open directory %s: %s\n", dir_path, strerror(errno));
            return false;
        }
        while ((ent = readdir(dir)) != 0)
        {
            if (SpHasSuffix(ent->d_name, ".safetensors"))
            {
                char *copy = (char *)malloc(strlen(ent->d_name) + 1u);
                if (copy == 0)
                {
                    ok = false;
                    break;
                }
                memcpy(copy, ent->d_name, strlen(ent->d_name) + 1u);
                if (shard_name_count == shard_name_cap)
                {
                    size_t nc = shard_name_cap == 0u ? 8u : shard_name_cap * 2u;
                    char **grown = (char **)realloc(shard_names, nc * sizeof(*grown));
                    if (grown == 0)
                    {
                        free(copy);
                        ok = false;
                        break;
                    }
                    shard_names = grown;
                    shard_name_cap = nc;
                }
                shard_names[shard_name_count++] = copy;
            }
        }
        (void)closedir(dir);
    }

    if (ok && shard_name_count == 0u)
    {
        fprintf(stderr, "sparkpipe_pack: no .safetensors files found in %s\n", dir_path);
        ok = false;
    }
    if (ok)
    {
        qsort(shard_names, shard_name_count, sizeof(*shard_names), SpCmpStrPtr);
        for (i = 0u; i < shard_name_count; ++i)
        {
            if (!SpCheckpointAddShard(ckpt, dir_path, shard_names[i]))
            {
                ok = false;
                break;
            }
        }
    }
    for (i = 0u; i < shard_name_count; ++i)
    {
        free(shard_names[i]);
    }
    free(shard_names);
    if (ok && ckpt->tensor_count > 1u)
        qsort(ckpt->tensors, ckpt->tensor_count, sizeof(*ckpt->tensors), SpCmpTensorMeta);
    if (ok && has_index) {
        int32_t kt = SpNextChildToken(&idx_doc, wmap, wmap);
        while (kt >= 0) {
            int32_t vt = SpNextChildToken(&idx_doc, wmap, kt);
            char *tn = 0, *sn = 0;
            SpTensorMeta key;
            const SpTensorMeta *f;
            if (vt < 0 || SparkJsonCopyString(&idx_doc, kt, &tn) != SPARK_STATUS_OK || SparkJsonCopyString(&idx_doc, vt, &sn) != SPARK_STATUS_OK) { free(tn); free(sn); ok = false; break; }
            memset(&key, 0, sizeof(key));
            (void)SparkCopyString(key.name, (uint32_t)sizeof(key.name), tn);
            f = (const SpTensorMeta *)bsearch(&key, ckpt->tensors, ckpt->tensor_count, sizeof(*ckpt->tensors), SpCmpTensorMeta);
            if (f == 0 || strcmp(ckpt->shards[f->shard_index].name, sn) != 0) {
                fprintf(stderr, "sparkpipe_pack: weight_map mismatch for %s (index=%s, loaded=%s)\n", tn, sn, f != 0 ? ckpt->shards[f->shard_index].name : "<missing>");
                free(tn); free(sn); ok = false; break;
            }
            free(tn); free(sn);
            kt = SpNextChildToken(&idx_doc, wmap, vt);
        }
    }
    if (has_index) SparkJsonDocumentDestroy(&idx_doc);
    if (!ok) { SpCheckpointDestroy(ckpt); return false; }
    return true;
}

static bool SpContractLoad(const char *path, SpContract *contract)
{
    SparkJsonDocument doc;
    int32_t root;
    int32_t tok;
    int32_t model_obj;
    int32_t prec_obj;
    int32_t rules_obj;

    memset(contract, 0, sizeof(*contract));
    SparkJsonDocumentReset(&doc);
    if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK)
    {
        fprintf(stderr, "sparkpipe_pack: failed to load contract %s\n", path);
        return false;
    }
    root = SparkJsonGetRootToken(&doc);
    tok = SparkJsonFindObjectMember(&doc, root, "model_id");
    if (tok >= 0)
    {
        char *s = 0;
        if (SparkJsonCopyString(&doc, tok, &s) == SPARK_STATUS_OK)
        {
            (void)SparkCopyString(contract->model_id, (uint32_t)sizeof(contract->model_id), s);
            free(s);
        }
    }
    model_obj = SparkJsonFindObjectMember(&doc, root, "model");
    if (model_obj >= 0)
    {
        int32_t f;
        f = SparkJsonFindObjectMember(&doc, model_obj, "hidden_dimension");
        if (f >= 0) (void)SparkJsonGetUInt32(&doc, f, &contract->hidden_dimension);
        f = SparkJsonFindObjectMember(&doc, model_obj, "layer_count");
        if (f >= 0) (void)SparkJsonGetUInt32(&doc, f, &contract->layer_count);
        f = SparkJsonFindObjectMember(&doc, model_obj, "vocabulary_size");
        if (f >= 0) (void)SparkJsonGetUInt32(&doc, f, &contract->vocabulary_size);
    }
    tok = SparkJsonFindObjectMember(&doc, root, "model_type");
    if (tok >= 0)
    {
        char *mt = 0;
        if (SparkJsonCopyString(&doc, tok, &mt) == SPARK_STATUS_OK)
        {
            contract->is_step5 = (strcmp(mt, "step5") == 0);
            free(mt);
        }
    }
    if (contract->is_step5)
    {
        int32_t f;
        f = SparkJsonFindObjectMember(&doc, root, "hidden_size");
        if (f >= 0) (void)SparkJsonGetUInt32(&doc, f, &contract->hidden_dimension);
        f = SparkJsonFindObjectMember(&doc, root, "num_hidden_layers");
        if (f >= 0) (void)SparkJsonGetUInt32(&doc, f, &contract->layer_count);
        f = SparkJsonFindObjectMember(&doc, root, "vocab_size");
        if (f >= 0) (void)SparkJsonGetUInt32(&doc, f, &contract->vocabulary_size);
        f = SparkJsonFindObjectMember(&doc, root, "num_nextn_predict_layers");
        if (f >= 0) (void)SparkJsonGetUInt32(&doc, f, &contract->mtp_layers);
        f = SparkJsonFindObjectMember(&doc, root, "moe_num_experts");
        if (f >= 0) (void)SparkJsonGetUInt32(&doc, f, &contract->experts);
        f = SparkJsonFindObjectMember(&doc, root, "moe_top_k");
        if (f >= 0) (void)SparkJsonGetUInt32(&doc, f, &contract->top_k);
        f = SparkJsonFindObjectMember(&doc, root, "intermediate_size");
        if (f >= 0) (void)SparkJsonGetUInt32(&doc, f, &contract->intermediate);
        f = SparkJsonFindObjectMember(&doc, root, "moe_intermediate_size");
        if (f >= 0) (void)SparkJsonGetUInt32(&doc, f, &contract->moe_intermediate);
    }
    prec_obj = SparkJsonFindObjectMember(&doc, root, "precision");
    if (prec_obj >= 0)
    {
        int32_t wf = SparkJsonFindObjectMember(&doc, prec_obj, "weight_format");
        if (wf >= 0)
        {
            char *s = 0;
            if (SparkJsonCopyString(&doc, wf, &s) == SPARK_STATUS_OK)
            {
                if (SpParseCodec(s, &contract->default_codec))
                {
                    contract->has_default_codec = true;
                }
                free(s);
            }
        }
    }
    rules_obj = SparkJsonFindObjectMember(&doc, root, "shard_rules");
    if (rules_obj >= 0 && SparkJsonTokenIsType(&doc, rules_obj, SPARK_JSON_TOKEN_OBJECT))
    {
        int32_t key_tok = SpNextChildToken(&doc, rules_obj, rules_obj);
        size_t cap = 0u;
        while (key_tok >= 0)
        {
            int32_t val_tok = SpNextChildToken(&doc, rules_obj, key_tok);
            char *k = 0;
            char *v = 0;
            if (val_tok < 0)
            {
                break;
            }
            if (SparkJsonCopyString(&doc, key_tok, &k) == SPARK_STATUS_OK &&
                SparkJsonCopyString(&doc, val_tok, &v) == SPARK_STATUS_OK)
            {
                SpShardMode mode = SP_SHARD_REPLICATED;
                if (strcmp(v, "row") == 0) mode = SP_SHARD_ROW;
                else if (strcmp(v, "col") == 0) mode = SP_SHARD_COL;
                if (contract->rule_count == cap)
                {
                    size_t nc = cap == 0u ? 8u : cap * 2u;
                    SpShardRule *grown = (SpShardRule *)realloc(contract->rules, nc * sizeof(*grown));
                    if (grown != 0)
                    {
                        contract->rules = grown;
                        cap = nc;
                    }
                }
                if (contract->rule_count < cap)
                {
                    SpShardRule *r = &contract->rules[contract->rule_count++];
                    (void)SparkCopyString(r->substr, (uint32_t)sizeof(r->substr), k);
                    r->mode = mode;
                }
            }
            free(k);
            free(v);
            key_tok = SpNextChildToken(&doc, rules_obj, val_tok);
        }
    }
    SparkJsonDocumentDestroy(&doc);
    return true;
}

static void SpContractDestroy(SpContract *contract)
{
    free(contract->rules);
    memset(contract, 0, sizeof(*contract));
}

static SpShardMode SpClassifyShard(const SpContract *contract, const SpTensorMeta *tm, uint32_t tp)
{
    size_t i;
    if (tp <= 1u || tm->ndim < 2u)
    {
        return SP_SHARD_REPLICATED;
    }
    for (i = 0u; i < contract->rule_count; ++i)
    {
        if (strstr(tm->name, contract->rules[i].substr) != 0)
        {
            return contract->rules[i].mode;
        }
    }
    if (strstr(tm->name, "o_proj") != 0 ||
        strstr(tm->name, "out_proj") != 0 ||
        strstr(tm->name, "down_proj") != 0 ||
        strstr(tm->name, ".w2.") != 0)
    {
        return SP_SHARD_COL;
    }
    if (strstr(tm->name, "q_proj") != 0 ||
        strstr(tm->name, "k_proj") != 0 ||
        strstr(tm->name, "v_proj") != 0 ||
        strstr(tm->name, "gate_proj") != 0 ||
        strstr(tm->name, "up_proj") != 0 ||
        strstr(tm->name, "embed_tokens") != 0 ||
        strstr(tm->name, "lm_head") != 0 ||
        strstr(tm->name, ".w1.") != 0 ||
        strstr(tm->name, ".w3.") != 0)
    {
        return SP_SHARD_ROW;
    }
    return SP_SHARD_REPLICATED;
}

static int SpCmdInspect(int argc, char **argv)
{
    const char *dir_path = 0;
    bool json_mode = false;
    int i;
    SpCheckpoint ckpt;
    uint64_t total_payload = 0u;
    size_t idx;

    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--json") == 0)
        {
            json_mode = true;
        }
        else if (dir_path == 0)
        {
            dir_path = argv[i];
        }
        else
        {
            fprintf(stderr, "sparkpipe_pack inspect: unexpected argument %s\n", argv[i]);
            return 2;
        }
    }
    if (dir_path == 0)
    {
        fprintf(stderr, "usage: sparkpipe_pack inspect <safetensors_dir> [--json]\n");
        return 2;
    }
    if (!SpCheckpointLoad(dir_path, &ckpt))
    {
        return 1;
    }
    for (idx = 0u; idx < ckpt.tensor_count; ++idx)
    {
        total_payload += ckpt.tensors[idx].data_end - ckpt.tensors[idx].data_begin;
    }
    if (json_mode)
    {
        printf("{\"shards\":%zu,\"tensors\":%zu,\"payload_bytes\":%llu,\"entries\":[",
            ckpt.shard_count, ckpt.tensor_count, (unsigned long long)total_payload);
        for (idx = 0u; idx < ckpt.tensor_count; ++idx)
        {
            const SpTensorMeta *tm = &ckpt.tensors[idx];
            uint32_t d;
            char *esc = SparkJsonEscapeString(tm->name);
            printf("%s{\"name\":\"%s\",\"dtype\":\"%s\",\"shard\":\"%s\",\"bytes\":%llu,\"shape\":[",
                idx == 0u ? "" : ",",
                esc != 0 ? esc : "",
                SpSrcDtypeName(tm->dtype),
                ckpt.shards[tm->shard_index].name,
                (unsigned long long)(tm->data_end - tm->data_begin));
            free(esc);
            for (d = 0u; d < tm->ndim; ++d)
            {
                printf("%s%llu", d == 0u ? "" : ",", (unsigned long long)tm->shape[d]);
            }
            printf("]}");
        }
        printf("]}\n");
    }
    else
    {
        printf("shards=%zu tensors=%zu payload_bytes=%llu\n",
            ckpt.shard_count, ckpt.tensor_count, (unsigned long long)total_payload);
        for (idx = 0u; idx < ckpt.tensor_count; ++idx)
        {
            const SpTensorMeta *tm = &ckpt.tensors[idx];
            uint32_t d;
            printf("  %-52s %-8s [", tm->name, SpSrcDtypeName(tm->dtype));
            for (d = 0u; d < tm->ndim; ++d)
            {
                printf("%s%llu", d == 0u ? "" : ",", (unsigned long long)tm->shape[d]);
            }
            printf("] bytes=%llu shard=%s\n",
                (unsigned long long)(tm->data_end - tm->data_begin),
                ckpt.shards[tm->shard_index].name);
        }
    }
    SpCheckpointDestroy(&ckpt);
    return 0;
}

static bool SpVerifySidecarSha(const char *pack_path, const char computed_hex[SPARK_SHA256_HEX_BYTES])
{
    char sidecar_path[SP_PATH_CAP];
    char *text = 0;
    size_t text_len = 0u;
    size_t hex_len = SPARK_SHA256_HEX_BYTES - 1u;

    if (snprintf(sidecar_path, sizeof(sidecar_path), "%s.sha256", pack_path) >= (int)sizeof(sidecar_path))
    {
        return false;
    }
    if (!SparkPathExists(sidecar_path))
    {
        return true;
    }
    if (SparkReadEntireFile(sidecar_path, &text, &text_len) != SPARK_STATUS_OK)
    {
        fprintf(stderr, "sparkpipe_pack verify: failed to read %s\n", sidecar_path);
        return false;
    }
    if (text_len < hex_len || memcmp(text, computed_hex, hex_len) != 0)
    {
        fprintf(stderr, "sparkpipe_pack verify: sha256 mismatch against %s\n", sidecar_path);
        free(text);
        return false;
    }
    free(text);
    return true;
}

static int SpCmdVerify(int argc, char **argv)
{
    const char *pack_path = 0;
    const char *contract_path = 0;
    int i;
    SparkNamedPack pack;
    SparkStatus status;
    int fd;
    uint8_t hdr[SP_PACK_HDR_SIZE];
    uint64_t manifest_len;
    char *manifest_buf;
    SparkJsonDocument doc;
    int32_t root;
    int32_t tensors_tok;
    int32_t key_tok;
    SpSpan *spans = 0;
    size_t span_count = 0u;
    size_t span_cap = 0u;
    size_t s;
    char sha_hex[SPARK_SHA256_HEX_BYTES];
    uint32_t cfg_tp = 0u;

    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--contract") == 0 && i + 1 < argc)
        {
            contract_path = argv[++i];
        }
        else if (pack_path == 0)
        {
            pack_path = argv[i];
        }
        else
        {
            fprintf(stderr, "sparkpipe_pack verify: unexpected argument %s\n", argv[i]);
            return 2;
        }
    }
    if (pack_path == 0)
    {
        fprintf(stderr, "usage: sparkpipe_pack verify <stagepack> [--contract <json>]\n");
        return 2;
    }
    status = SparkNamedPackOpen(pack_path, SPARK_NAMED_PACK_MAGIC, SPARK_NAMED_PACK_VERSION,
        SPARK_NAMED_PACK_ALIGNMENT, &pack);
    if (status != SPARK_STATUS_OK)
    {
        fprintf(stderr, "sparkpipe_pack verify: SparkNamedPackOpen failed (%s) for %s\n",
            SparkStatusToString(status), pack_path);
        return 1;
    }
    fd = open(pack_path, O_RDONLY);
    if (fd < 0 || pread(fd, hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr))
    {
        fprintf(stderr, "sparkpipe_pack verify: failed to read header of %s\n", pack_path);
        if (fd >= 0) (void)close(fd);
        SparkNamedPackClose(&pack);
        return 1;
    }
    manifest_len = SpReadU64Le(hdr + sizeof(uint64_t));
    manifest_buf = (char *)malloc((size_t)manifest_len + 1u);
    if (manifest_buf == 0 ||
        pread(fd, manifest_buf, (size_t)manifest_len, (off_t)sizeof(hdr)) != (ssize_t)manifest_len)
    {
        free(manifest_buf);
        (void)close(fd);
        SparkNamedPackClose(&pack);
        return 1;
    }
    manifest_buf[manifest_len] = '\0';
    (void)close(fd);

    SparkJsonDocumentReset(&doc);
    if (SparkJsonParseText(manifest_buf, (size_t)manifest_len, &doc) != SPARK_STATUS_OK)
    {
        fprintf(stderr, "sparkpipe_pack verify: manifest JSON parse failed\n");
        free(manifest_buf);
        SparkNamedPackClose(&pack);
        return 1;
    }
    free(manifest_buf);
    root = SparkJsonGetRootToken(&doc);
    tensors_tok = SparkJsonFindObjectMember(&doc, root, "tensors");
    if (tensors_tok < 0 || !SparkJsonTokenIsType(&doc, tensors_tok, SPARK_JSON_TOKEN_OBJECT))
    {
        fprintf(stderr, "sparkpipe_pack verify: missing tensors object\n");
        SparkJsonDocumentDestroy(&doc);
        SparkNamedPackClose(&pack);
        return 1;
    }
    key_tok = SpNextChildToken(&doc, tensors_tok, tensors_tok);
    while (key_tok >= 0)
    {
        int32_t val_tok = SpNextChildToken(&doc, tensors_tok, key_tok);
        char *tname = 0;
        SparkNamedPackEntry entry;
        if (val_tok < 0 || SparkJsonCopyString(&doc, key_tok, &tname) != SPARK_STATUS_OK)
        {
            free(tname);
            free(spans);
            SparkJsonDocumentDestroy(&doc);
            SparkNamedPackClose(&pack);
            return 1;
        }
        status = SparkNamedPackEntryLoad(&pack, tname, &entry);
        if (status != SPARK_STATUS_OK)
        {
            fprintf(stderr, "sparkpipe_pack verify: invalid entry %s (%s)\n", tname, SparkStatusToString(status));
            free(tname);
            free(spans);
            SparkJsonDocumentDestroy(&doc);
            SparkNamedPackClose(&pack);
            return 1;
        }
        if ((entry.payload_offset % SPARK_NAMED_PACK_ALIGNMENT) != 0u)
        {
            fprintf(stderr, "sparkpipe_pack verify: unaligned tensor %s at offset %llu\n",
                tname, (unsigned long long)entry.payload_offset);
            free(tname);
            free(spans);
            SparkJsonDocumentDestroy(&doc);
            SparkNamedPackClose(&pack);
            return 1;
        }
        if (span_count == span_cap)
        {
            size_t nc = span_cap == 0u ? 64u : span_cap * 2u;
            SpSpan *grown = (SpSpan *)realloc(spans, nc * sizeof(*grown));
            if (grown == 0)
            {
                free(tname);
                free(spans);
                SparkJsonDocumentDestroy(&doc);
                SparkNamedPackClose(&pack);
                return 1;
            }
            spans = grown;
            span_cap = nc;
        }
        spans[span_count].begin = entry.payload_offset;
        spans[span_count].end = entry.payload_offset + entry.bytes;
        span_count += 1u;
        free(tname);
        key_tok = SpNextChildToken(&doc, tensors_tok, val_tok);
    }
    if (span_count > 1u)
    {
        qsort(spans, span_count, sizeof(*spans), SpCmpSpan);
        for (s = 1u; s < span_count; ++s)
        {
            if (spans[s].begin < spans[s - 1u].end)
            {
                fprintf(stderr, "sparkpipe_pack verify: overlapping payload ranges at %llu\n",
                    (unsigned long long)spans[s].begin);
                free(spans);
                SparkJsonDocumentDestroy(&doc);
                SparkNamedPackClose(&pack);
                return 1;
            }
        }
    }
    free(spans);

    if (contract_path != 0)
    {
        SpContract contract;
        uint32_t cfg_val = 0u;
        if (!SpContractLoad(contract_path, &contract))
        {
            SparkJsonDocumentDestroy(&doc);
            SparkNamedPackClose(&pack);
            return 1;
        }
        if (contract.hidden_dimension != 0u &&
            SparkNamedPackConfigU32(&pack, "hidden_dimension", &cfg_val) == SPARK_STATUS_OK &&
            cfg_val != contract.hidden_dimension)
        {
            fprintf(stderr, "sparkpipe_pack verify: hidden_dimension mismatch (%u vs contract %u)\n",
                cfg_val, contract.hidden_dimension);
            SpContractDestroy(&contract);
            SparkJsonDocumentDestroy(&doc);
            SparkNamedPackClose(&pack);
            return 1;
        }
        if (contract.layer_count != 0u &&
            SparkNamedPackConfigU32(&pack, "layer_count", &cfg_val) == SPARK_STATUS_OK &&
            cfg_val != contract.layer_count)
        {
            fprintf(stderr, "sparkpipe_pack verify: layer_count mismatch (%u vs contract %u)\n",
                cfg_val, contract.layer_count);
            SpContractDestroy(&contract);
            SparkJsonDocumentDestroy(&doc);
            SparkNamedPackClose(&pack);
            return 1;
        }
        if (contract.vocabulary_size != 0u &&
            SparkNamedPackConfigU32(&pack, "vocabulary_size", &cfg_val) == SPARK_STATUS_OK &&
            cfg_val != contract.vocabulary_size)
        {
            fprintf(stderr, "sparkpipe_pack verify: vocabulary_size mismatch (%u vs contract %u)\n",
                cfg_val, contract.vocabulary_size);
            SpContractDestroy(&contract);
            SparkJsonDocumentDestroy(&doc);
            SparkNamedPackClose(&pack);
            return 1;
        }
        SpContractDestroy(&contract);
    }

    (void)SparkNamedPackConfigU32(&pack, "tp_degree", &cfg_tp);
    SparkJsonDocumentDestroy(&doc);
    SparkNamedPackClose(&pack);

    status = SparkSha256File(pack_path, sha_hex);
    if (status != SPARK_STATUS_OK)
    {
        fprintf(stderr, "sparkpipe_pack verify: sha256 failed for %s\n", pack_path);
        return 1;
    }
    if (!SpVerifySidecarSha(pack_path, sha_hex))
    {
        return 1;
    }
    printf("PASS %s tensors=%zu tp=%u bytes=%llu sha256=%s\n",
        pack_path, span_count, cfg_tp, (unsigned long long)pack.file_bytes, sha_hex);
    return 0;
}

static bool SpWriterAppendChunks(
    SpRankWriter *w,
    const char *name,
    const char *kind,
    const uint32_t *shape,
    uint32_t shape_count,
    const void *const *chunks,
    const size_t *sizes,
    size_t chunk_count)
{
    uint64_t pad, total = 0u;
    uint8_t zeros[SPARK_NAMED_PACK_ALIGNMENT];
    SpOutTensor *e;
    size_t i;

    if (w->skip) return true;
    if (strlen(name) >= SPARK_NAMED_PACK_MAX_NAME_BYTES ||
        strlen(kind) >= SPARK_NAMED_PACK_MAX_KIND_BYTES ||
        shape_count > SPARK_NAMED_PACK_MAX_SHAPE)
    {
        fprintf(stderr, "sparkpipe_pack: tensor metadata exceeds SPNP limits for %s\n", name);
        return false;
    }
    pad = (SPARK_NAMED_PACK_ALIGNMENT - (w->payload_offset % SPARK_NAMED_PACK_ALIGNMENT)) % SPARK_NAMED_PACK_ALIGNMENT;
    if (pad > 0u)
    {
        memset(zeros, 0, sizeof(zeros));
        if (fwrite(zeros, sizeof(uint8_t), (size_t)pad, w->payload_fp) != (size_t)pad)
        {
            return false;
        }
        w->payload_offset += pad;
    }
    for (i = 0u; i < chunk_count; ++i)
    {
        if (sizes[i] > 0u && fwrite(chunks[i], sizeof(uint8_t), sizes[i], w->payload_fp) != sizes[i])
        {
            return false;
        }
        total += (uint64_t)sizes[i];
    }
    if (w->entry_count == w->entry_cap)
    {
        size_t nc = w->entry_cap == 0u ? 64u : w->entry_cap * 2u;
        SpOutTensor *grown = (SpOutTensor *)realloc(w->entries, nc * sizeof(*grown));
        if (grown == 0)
        {
            return false;
        }
        w->entries = grown;
        w->entry_cap = nc;
    }
    e = &w->entries[w->entry_count++];
    memset(e, 0, sizeof(*e));
    (void)SparkCopyString(e->name, (uint32_t)sizeof(e->name), name);
    (void)SparkCopyString(e->kind, (uint32_t)sizeof(e->kind), kind);
    e->offset = w->payload_offset;
    e->payload_size = total;
    e->shape_count = shape_count;
    if (shape_count > 0u)
    {
        memcpy(e->shape, shape, shape_count * sizeof(uint32_t));
    }
    w->payload_offset += total;
    return true;
}

static bool SpWriterAppendEntry(
    SpRankWriter *w,
    const char *name,
    const char *kind,
    const uint32_t *shape,
    uint32_t shape_count,
    const void *data,
    size_t data_size,
    bool has_global_scale,
    float global_scale)
{
    const void *chunks[1] = { data };
    const size_t sizes[1] = { data_size };
    if (w->skip) return true;
    if (!SpWriterAppendChunks(w, name, kind, shape, shape_count, chunks, sizes, data_size > 0u ? 1u : 0u))
    {
        return false;
    }
    w->entries[w->entry_count - 1u].has_global_scale = has_global_scale;
    w->entries[w->entry_count - 1u].global_scale = global_scale;
    return true;
}

static bool SpAppendStr(char **buf, size_t *len, size_t *cap, const char *text)
{
    size_t add = strlen(text);
    if (*len + add + 1u > *cap)
    {
        size_t nc = *cap == 0u ? 4096u : *cap * 2u;
        while (nc < *len + add + 1u)
        {
            nc *= 2u;
        }
        char *grown = (char *)realloc(*buf, nc);
        if (grown == 0)
        {
            return false;
        }
        *buf = grown;
        *cap = nc;
    }
    memcpy(*buf + *len, text, add + 1u);
    *len += add;
    return true;
}

static void SpWriterCleanupPayload(SpRankWriter *w)
{
    if (w->payload_fp != 0) { (void)fclose(w->payload_fp); w->payload_fp = 0; }
    if (w->payload_path[0] != '\0') (void)unlink(w->payload_path);
}

static bool SpWriterFinalizeRaw(SpRankWriter *w, const char *config_obj_json, const char *codec_name)
{
    char *json = 0;
    size_t jlen = 0u, jcap = 0u, i;
    char tmp[512];
    FILE *out_fp = 0, *in_fp = 0;
    uint8_t hdr[SP_PACK_HDR_SIZE], pad_zeros[SPARK_NAMED_PACK_ALIGNMENT], copy_chunk[65536];
    uint64_t base_pos, pad;
    char sha_hex[SPARK_SHA256_HEX_BYTES];
    char sidecar_path[SP_PATH_CAP + 128u], sidecar_line[SP_PATH_CAP + 128u];
    const char *base_name;

    if (fflush(w->payload_fp) != 0) { SpWriterCleanupPayload(w); return false; }
    if (fclose(w->payload_fp) != 0) { w->payload_fp = 0; (void)unlink(w->payload_path); return false; }
    w->payload_fp = 0;

    snprintf(tmp, sizeof(tmp),
        "{\"format\":{\"magic\":%u,\"version\":%u,\"alignment\":%u,\"codec\":\"%s\"},\"config\":",
        SPARK_NAMED_PACK_MAGIC, SPARK_NAMED_PACK_VERSION, SPARK_NAMED_PACK_ALIGNMENT, codec_name);
    if (!SpAppendStr(&json, &jlen, &jcap, tmp) ||
        !SpAppendStr(&json, &jlen, &jcap, config_obj_json) ||
        !SpAppendStr(&json, &jlen, &jcap, ",\"tensors\":{")) goto fail;
    for (i = 0u; i < w->entry_count; ++i)
    {
        const SpOutTensor *e = &w->entries[i];
        char *esc_name = SparkJsonEscapeString(e->name);
        uint32_t d;
        if (esc_name == 0) goto fail;
        if (!SpAppendStr(&json, &jlen, &jcap, i == 0u ? "\"" : ",\"") || !SpAppendStr(&json, &jlen, &jcap, esc_name))
        {
            free(esc_name);
            goto fail;
        }
        free(esc_name);
        snprintf(tmp, sizeof(tmp), "\":{\"offset\":%llu,\"bytes\":%llu,\"align\":%u,\"kind\":\"%s\",\"shape\":[",
            (unsigned long long)e->offset, (unsigned long long)e->payload_size,
            SPARK_NAMED_PACK_ALIGNMENT, e->kind);
        if (!SpAppendStr(&json, &jlen, &jcap, tmp)) goto fail;
        for (d = 0u; d < e->shape_count; ++d)
        {
            snprintf(tmp, sizeof(tmp), "%s%u", d == 0u ? "" : ",", e->shape[d]);
            if (!SpAppendStr(&json, &jlen, &jcap, tmp)) goto fail;
        }
        if (e->has_global_scale) snprintf(tmp, sizeof(tmp), "],\"global_scale\":%.9g}", (double)e->global_scale);
        else snprintf(tmp, sizeof(tmp), "]}");
        if (!SpAppendStr(&json, &jlen, &jcap, tmp)) goto fail;
    }
    if (!SpAppendStr(&json, &jlen, &jcap, "}}")) goto fail;

    out_fp = fopen(w->final_path, "wb");
    if (out_fp == 0) goto fail;
    SpWriteU32Le(hdr, SPARK_NAMED_PACK_MAGIC);
    SpWriteU32Le(hdr + sizeof(uint32_t), SPARK_NAMED_PACK_VERSION);
    SpWriteU64Le(hdr + sizeof(uint64_t), (uint64_t)jlen);
    if (fwrite(hdr, sizeof(uint8_t), sizeof(hdr), out_fp) != sizeof(hdr) ||
        fwrite(json, sizeof(uint8_t), jlen, out_fp) != jlen) goto fail;
    free(json);
    json = 0;

    base_pos = (uint64_t)sizeof(hdr) + (uint64_t)jlen;
    pad = (SPARK_NAMED_PACK_ALIGNMENT - (base_pos % SPARK_NAMED_PACK_ALIGNMENT)) % SPARK_NAMED_PACK_ALIGNMENT;
    if (pad > 0u)
    {
        memset(pad_zeros, 0, sizeof(pad_zeros));
        if (fwrite(pad_zeros, sizeof(uint8_t), (size_t)pad, out_fp) != (size_t)pad) goto fail;
    }

    in_fp = fopen(w->payload_path, "rb");
    if (in_fp == 0) goto fail;
    for (;;)
    {
        size_t got = fread(copy_chunk, sizeof(uint8_t), sizeof(copy_chunk), in_fp);
        if (got > 0u && fwrite(copy_chunk, sizeof(uint8_t), got, out_fp) != got) goto fail;
        if (got < sizeof(copy_chunk))
        {
            if (ferror(in_fp)) goto fail;
            break;
        }
    }
    (void)fclose(in_fp);
    in_fp = 0;
    if (fflush(out_fp) != 0 || fsync(fileno(out_fp)) != 0 || fclose(out_fp) != 0)
    {
        out_fp = 0;
        (void)unlink(w->payload_path);
        return false;
    }
    out_fp = 0;
    (void)unlink(w->payload_path);

    if (SparkSha256File(w->final_path, sha_hex) != SPARK_STATUS_OK) return false;
    base_name = strrchr(w->final_path, '/');
    base_name = base_name != 0 ? base_name + 1 : w->final_path;
    snprintf(sidecar_path, sizeof(sidecar_path), "%s.sha256", w->final_path);
    snprintf(sidecar_line, sizeof(sidecar_line), "%s  %s\n", sha_hex, base_name);
    if (SparkWriteEntireFile(sidecar_path, sidecar_line, strlen(sidecar_line)) != SPARK_STATUS_OK) return false;
    SpWriteU32Le(hdr, 0x58504557u);
    SpWriteU32Le(hdr + sizeof(uint32_t), 2u);
    SpWriteU32Le(hdr + sizeof(uint32_t) * 2u, 0u);
    SpWriteU32Le(hdr + sizeof(uint32_t) * 3u, 0u);
    snprintf(sidecar_path, sizeof(sidecar_path), "%s.experts", w->final_path);
    return SparkWriteEntireFile(sidecar_path, hdr, sizeof(hdr)) == SPARK_STATUS_OK;

fail:
    free(json);
    if (in_fp != 0) (void)fclose(in_fp);
    if (out_fp != 0) (void)fclose(out_fp);
    SpWriterCleanupPayload(w);
    return false;
}

static bool SpWriterFinalizeWithConfig(SpRankWriter *w, const char *config_json, SpCodec codec)
{
    return SpWriterFinalizeRaw(w, config_json, SpCodecName(codec));
}

static bool SpWriterFinalizeJson(SpRankWriter *w, const char *config_fields, const char *codec_name)
{
    char *wrapped = 0;
    size_t wlen = 0u, wcap = 0u;
    bool ok = SpAppendStr(&wrapped, &wlen, &wcap, "{") && SpAppendStr(&wrapped, &wlen, &wcap, config_fields) && SpAppendStr(&wrapped, &wlen, &wcap, "}");
    if (ok) ok = SpWriterFinalizeRaw(w, wrapped, codec_name);
    else SpWriterCleanupPayload(w);
    free(wrapped);
    return ok;
}

static bool SpWriterFinalize(SpRankWriter *w, const SpContract *contract, uint32_t tp, SpCodec codec)
{
    char cfg[512];
    if (contract->is_step5)
    {
        snprintf(cfg, sizeof(cfg),
            "{\"tp_degree\":%u,\"tp_rank\":%u,\"rank\":%u,\"hidden\":%u,\"hidden_dimension\":%u,"
            "\"layers\":%u,\"layer_count\":%u,\"vocab\":%u,\"vocabulary_size\":%u,\"experts\":%u,"
            "\"top_k\":%u,\"intermediate\":%u,\"moe_intermediate\":%u,\"mtp_layers\":%u}",
            tp, w->rank, w->rank, contract->hidden_dimension, contract->hidden_dimension,
            contract->layer_count, contract->layer_count, contract->vocabulary_size, contract->vocabulary_size,
            contract->experts, contract->top_k, contract->intermediate, contract->moe_intermediate, contract->mtp_layers);
    }
    else
    {
        snprintf(cfg, sizeof(cfg),
            "{\"tp_degree\":%u,\"rank\":%u,\"hidden_dimension\":%u,\"layer_count\":%u,\"vocabulary_size\":%u}",
            tp, w->rank, contract->hidden_dimension, contract->layer_count, contract->vocabulary_size);
    }
    return SpWriterFinalizeWithConfig(w, cfg, codec);
}

static bool SpPackTensorSlice(
    SpRankWriter *w,
    const char *name,
    const float *vals,
    uint32_t rows,
    uint32_t cols,
    bool is_2d,
    SpCodec codec)
{
    uint32_t shape[2];
    uint32_t shape_count = is_2d ? 2u : 1u;
    size_t count = (size_t)rows * (size_t)cols;

    if (is_2d)
    {
        shape[0] = rows;
        shape[1] = cols;
    }
    else
    {
        shape[0] = cols;
    }

    if (!is_2d || codec == SP_CODEC_BF16)
    {
        uint16_t *out = (uint16_t *)malloc(count * sizeof(*out));
        size_t i;
        bool ok;
        if (out == 0)
        {
            return false;
        }
        for (i = 0u; i < count; ++i)
        {
            out[i] = SpF32ToBf16(vals[i]);
        }
        ok = SpWriterAppendEntry(w, name, "bf16", shape, shape_count, out, count * sizeof(*out), false, 0.0f);
        free(out);
        return ok;
    }

    if (codec == SP_CODEC_FP8_E4M3)
    {
        uint32_t groups = (cols + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
        uint8_t *q = (uint8_t *)malloc(count * sizeof(*q));
        float *scales = (float *)malloc((size_t)rows * (size_t)groups * sizeof(*scales));
        uint32_t r;
        uint32_t g;
        char scale_name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
        uint32_t sshape[2];
        bool ok;

        if (q == 0 || scales == 0)
        {
            free(q);
            free(scales);
            return false;
        }
        for (r = 0u; r < rows; ++r)
        {
            for (g = 0u; g < groups; ++g)
            {
                uint32_t c0 = g * SP_FP8_E4M3_GROUP;
                uint32_t c1 = c0 + SP_FP8_E4M3_GROUP;
                uint32_t c;
                float amax = 0.0f;
                float scale;
                float inv;
                if (c1 > cols) c1 = cols;
                for (c = c0; c < c1; ++c)
                {
                    float a = fabsf(vals[(size_t)r * (size_t)cols + (size_t)c]);
                    if (a > amax) amax = a;
                }
                scale = amax > 0.0f ? (amax / SP_FP8_E4M3_MAX) : 1.0f;
                inv = 1.0f / scale;
                scales[(size_t)r * (size_t)groups + (size_t)g] = scale;
                for (c = c0; c < c1; ++c)
                {
                    q[(size_t)r * (size_t)cols + (size_t)c] = SpF32ToFp8E4M3(vals[(size_t)r * (size_t)cols + (size_t)c] * inv);
                }
            }
        }
        snprintf(scale_name, sizeof(scale_name), "%s.scale", name);
        sshape[0] = rows;
        sshape[1] = groups;
        ok = SpWriterAppendEntry(w, name, "fp8_e4m3", shape, 2u, q, count * sizeof(*q), false, 0.0f) &&
             SpWriterAppendEntry(w, scale_name, "f32", sshape, 2u, scales,
                 (size_t)rows * (size_t)groups * sizeof(*scales), false, 0.0f);
        free(q);
        free(scales);
        return ok;
    }

    if (codec == SP_CODEC_MXFP8)
    {
        uint32_t groups = (cols + SP_MX_GROUP - 1u) / SP_MX_GROUP;
        uint8_t *q = (uint8_t *)malloc(count * sizeof(*q));
        uint8_t *scales = (uint8_t *)malloc((size_t)rows * (size_t)groups * sizeof(*scales));
        uint32_t r;
        uint32_t g;
        char scale_name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
        uint32_t sshape[2];
        bool ok;

        if (q == 0 || scales == 0)
        {
            free(q);
            free(scales);
            return false;
        }
        for (r = 0u; r < rows; ++r)
        {
            for (g = 0u; g < groups; ++g)
            {
                uint32_t c0 = g * SP_MX_GROUP;
                uint32_t c1 = c0 + SP_MX_GROUP;
                uint32_t c;
                float amax = 0.0f;
                uint8_t ue;
                float inv;
                if (c1 > cols) c1 = cols;
                for (c = c0; c < c1; ++c)
                {
                    float a = fabsf(vals[(size_t)r * (size_t)cols + (size_t)c]);
                    if (a > amax) amax = a;
                }
                ue = SpF32ToUe8m0(amax > 0.0f ? (amax / SP_FP8_E4M3_MAX) : 1.0f);
                scales[(size_t)r * (size_t)groups + (size_t)g] = ue;
                inv = 1.0f / SpUe8m0ToF32(ue);
                for (c = c0; c < c1; ++c)
                {
                    q[(size_t)r * (size_t)cols + (size_t)c] = SpF32ToFp8E4M3(vals[(size_t)r * (size_t)cols + (size_t)c] * inv);
                }
            }
        }
        snprintf(scale_name, sizeof(scale_name), "%s.scale", name);
        sshape[0] = rows;
        sshape[1] = groups;
        ok = SpWriterAppendEntry(w, name, "mxfp8", shape, 2u, q, count * sizeof(*q), false, 0.0f) &&
             SpWriterAppendEntry(w, scale_name, "ue8m0", sshape, 2u, scales,
                 (size_t)rows * (size_t)groups * sizeof(*scales), false, 0.0f);
        free(q);
        free(scales);
        return ok;
    }

    if (codec == SP_CODEC_MXFP4)
    {
        uint32_t packed_cols = (cols + 1u) / 2u;
        uint32_t groups = (cols + SP_MX_GROUP - 1u) / SP_MX_GROUP;
        uint8_t *q = (uint8_t *)calloc((size_t)rows * (size_t)packed_cols, sizeof(*q));
        uint8_t *scales = (uint8_t *)malloc((size_t)rows * (size_t)groups * sizeof(*scales));
        uint32_t r;
        uint32_t g;
        char scale_name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
        uint32_t sshape[2];
        uint32_t pshape[2];
        bool ok;

        if (q == 0 || scales == 0)
        {
            free(q);
            free(scales);
            return false;
        }
        for (r = 0u; r < rows; ++r)
        {
            for (g = 0u; g < groups; ++g)
            {
                uint32_t c0 = g * SP_MX_GROUP;
                uint32_t c1 = c0 + SP_MX_GROUP;
                uint32_t c;
                float amax = 0.0f;
                uint8_t ue;
                float inv;
                if (c1 > cols) c1 = cols;
                for (c = c0; c < c1; ++c)
                {
                    float a = fabsf(vals[(size_t)r * (size_t)cols + (size_t)c]);
                    if (a > amax) amax = a;
                }
                ue = SpF32ToUe8m0(amax > 0.0f ? (amax / SP_FP4_E2M1_MAX) : 1.0f);
                scales[(size_t)r * (size_t)groups + (size_t)g] = ue;
                inv = 1.0f / SpUe8m0ToF32(ue);
                for (c = c0; c < c1; ++c)
                {
                    uint8_t nib = SpF32ToFp4E2M1(vals[(size_t)r * (size_t)cols + (size_t)c] * inv);
                    size_t dst_idx = (size_t)r * (size_t)packed_cols + (size_t)(c / 2u);
                    if ((c & 1u) == 0u)
                    {
                        q[dst_idx] |= nib;
                    }
                    else
                    {
                        q[dst_idx] |= (uint8_t)(nib << 4u);
                    }
                }
            }
        }
        snprintf(scale_name, sizeof(scale_name), "%s.scale", name);
        pshape[0] = rows;
        pshape[1] = packed_cols;
        sshape[0] = rows;
        sshape[1] = groups;
        ok = SpWriterAppendEntry(w, name, "mxfp4", pshape, 2u, q,
                 (size_t)rows * (size_t)packed_cols * sizeof(*q), false, 0.0f) &&
             SpWriterAppendEntry(w, scale_name, "ue8m0", sshape, 2u, scales,
                 (size_t)rows * (size_t)groups * sizeof(*scales), false, 0.0f);
        free(q);
        free(scales);
        return ok;
    }

    {
        uint32_t packed_cols = (cols + 1u) / 2u;
        uint32_t groups = (cols + SP_NVFP4_GROUP - 1u) / SP_NVFP4_GROUP;
        uint8_t *q = (uint8_t *)calloc((size_t)rows * (size_t)packed_cols, sizeof(*q));
        uint8_t *scales = (uint8_t *)malloc((size_t)rows * (size_t)groups * sizeof(*scales));
        size_t i;
        float global_amax = 0.0f;
        float global_scale;
        uint32_t r;
        uint32_t g;
        char scale_name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
        uint32_t sshape[2];
        uint32_t pshape[2];
        bool ok;

        if (q == 0 || scales == 0)
        {
            free(q);
            free(scales);
            return false;
        }
        for (i = 0u; i < count; ++i)
        {
            float a = fabsf(vals[i]);
            if (a > global_amax) global_amax = a;
        }
        global_scale = global_amax > 0.0f ? (global_amax / (SP_FP4_E2M1_MAX * SP_FP8_E4M3_MAX)) : 1.0f;
        for (r = 0u; r < rows; ++r)
        {
            for (g = 0u; g < groups; ++g)
            {
                uint32_t c0 = g * SP_NVFP4_GROUP;
                uint32_t c1 = c0 + SP_NVFP4_GROUP;
                uint32_t c;
                float amax = 0.0f;
                float raw_s;
                uint8_t fp8_s;
                float eff_s;
                float inv;
                if (c1 > cols) c1 = cols;
                for (c = c0; c < c1; ++c)
                {
                    float a = fabsf(vals[(size_t)r * (size_t)cols + (size_t)c]);
                    if (a > amax) amax = a;
                }
                raw_s = amax > 0.0f ? (amax / (SP_FP4_E2M1_MAX * global_scale)) : 1.0f;
                fp8_s = SpF32ToFp8E4M3(raw_s);
                scales[(size_t)r * (size_t)groups + (size_t)g] = fp8_s;
                eff_s = SpFp8E4M3ToF32(fp8_s) * global_scale;
                inv = eff_s > 0.0f ? (1.0f / eff_s) : 1.0f;
                for (c = c0; c < c1; ++c)
                {
                    uint8_t nib = SpF32ToFp4E2M1(vals[(size_t)r * (size_t)cols + (size_t)c] * inv);
                    size_t dst_idx = (size_t)r * (size_t)packed_cols + (size_t)(c / 2u);
                    if ((c & 1u) == 0u)
                    {
                        q[dst_idx] |= nib;
                    }
                    else
                    {
                        q[dst_idx] |= (uint8_t)(nib << 4u);
                    }
                }
            }
        }
        snprintf(scale_name, sizeof(scale_name), "%s.scale", name);
        pshape[0] = rows;
        pshape[1] = packed_cols;
        sshape[0] = rows;
        sshape[1] = groups;
        ok = SpWriterAppendEntry(w, name, "nvfp4", pshape, 2u, q,
                 (size_t)rows * (size_t)packed_cols * sizeof(*q), true, global_scale) &&
             SpWriterAppendEntry(w, scale_name, "fp8_e4m3", sshape, 2u, scales,
                 (size_t)rows * (size_t)groups * sizeof(*scales), false, 0.0f);
        free(q);
        free(scales);
        return ok;
    }
}

static bool SpMakeDirs(const char *path)
{
    char buf[SP_PATH_CAP];
    size_t len = strlen(path);
    size_t i;

    if (len == 0u || len >= sizeof(buf))
    {
        return false;
    }
    memcpy(buf, path, len + 1u);
    for (i = 1u; i < len; ++i)
    {
        if (buf[i] == '/')
        {
            buf[i] = '\0';
            if (mkdir(buf, 0755) != 0 && errno != EEXIST)
            {
                return false;
            }
            buf[i] = '/';
        }
    }
    if (mkdir(buf, 0755) != 0 && errno != EEXIST)
    {
        return false;
    }
    return true;
}

typedef struct SpStep5Rule
{
    const char *src_suffix;
    const char *dst_suffix;
    SpShardMode mode;
    bool cast_f32_to_bf16;
} SpStep5Rule;

static const SpStep5Rule kSpStep5LayerRules[] = {
    { "input_layernorm.weight", "attn_norm", SP_SHARD_REPLICATED, false },
    { "post_attention_layernorm.weight", "mlp_norm", SP_SHARD_REPLICATED, false },
    { "self_attn.q_proj.weight", "attn.q_proj", SP_SHARD_ROW, false },
    { "self_attn.k_proj.weight", "attn.k_proj", SP_SHARD_GROUP_ROW, false },
    { "self_attn.v_proj.weight", "attn.v_proj", SP_SHARD_GROUP_ROW, false },
    { "self_attn.g_proj.weight", "attn.g_proj", SP_SHARD_ROW, false },
    { "self_attn.o_proj.weight", "attn.o_proj", SP_SHARD_COL, false },
    { "self_attn.q_norm.weight", "attn.q_norm", SP_SHARD_REPLICATED, false },
    { "self_attn.k_norm.weight", "attn.k_norm", SP_SHARD_REPLICATED, false },
    { "self_attn.ssmax_s", "attn.ssmax_s", SP_SHARD_ROW, false },
    { "self_attn.sparse_indexer_q.weight", "attn.indexer_q", SP_SHARD_GROUP_ROW, false },
    { "self_attn.sparse_indexer_q_norm.weight", "attn.indexer_q_norm", SP_SHARD_REPLICATED, false },
    { "self_attn.sparse_indexer_k.weight", "attn.indexer_k", SP_SHARD_REPLICATED, false },
    { "self_attn.sparse_indexer_k_norm.weight", "attn.indexer_k_norm_w", SP_SHARD_REPLICATED, false },
    { "self_attn.sparse_indexer_k_norm.bias", "attn.indexer_k_norm_b", SP_SHARD_REPLICATED, false },
    { "self_attn.sparse_indexer_z.weight", "attn.indexer_z", SP_SHARD_REPLICATED, false },
    { "self_attn.sparse_indexer_w.weight", "attn.indexer_w", SP_SHARD_GROUP_ROW, true },
    { "mlp.gate_proj.weight", "mlp.gate_proj", SP_SHARD_ROW, false },
    { "mlp.up_proj.weight", "mlp.up_proj", SP_SHARD_ROW, false },
    { "mlp.down_proj.weight", "mlp.down_proj", SP_SHARD_COL, false },
    { "moe.gate.weight", "moe.gate", SP_SHARD_REPLICATED, false },
    { "moe.router_bias", "moe.router_bias", SP_SHARD_REPLICATED, false },
    { "moe.gate_proj.weight", "moe.w1", SP_SHARD_AXIS0_3D, false },
    { "moe.gate_proj.weight_scale_inv", "moe.w1.scale", SP_SHARD_AXIS0_3D, false },
    { "moe.up_proj.weight", "moe.w3", SP_SHARD_AXIS0_3D, false },
    { "moe.up_proj.weight_scale_inv", "moe.w3.scale", SP_SHARD_AXIS0_3D, false },
    { "moe.down_proj.weight", "moe.w2", SP_SHARD_AXIS0_3D, false },
    { "moe.down_proj.weight_scale_inv", "moe.w2.scale", SP_SHARD_AXIS0_3D, false },
    { "share_expert.gate_proj.weight", "share.gate_proj", SP_SHARD_ROW, false },
    { "share_expert.up_proj.weight", "share.up_proj", SP_SHARD_ROW, false },
    { "share_expert.down_proj.weight", "share.down_proj", SP_SHARD_COL, false },
    { "enorm.weight", "mtp.enorm", SP_SHARD_REPLICATED, false },
    { "hnorm.weight", "mtp.hnorm", SP_SHARD_REPLICATED, false },
    { "eh_proj.weight", "mtp.eh_proj", SP_SHARD_REPLICATED, false },
    { "shared_head.norm.weight", "mtp.head_norm", SP_SHARD_REPLICATED, false },
    { "shared_head.output.weight", "mtp.head_output", SP_SHARD_ROW, false }
};

static const char *SpStep5KindForDtype(SpSrcDtype dtype)
{
    if (dtype == SP_DTYPE_F32) return "f32";
    if (dtype == SP_DTYPE_BF16) return "bf16";
    if (dtype == SP_DTYPE_F8_E4M3) return "fp8_e4m3";
    return "u8";
}

static bool SpStep5MapTensor(const char *src_name, char *dst_name, size_t dst_cap, SpShardMode *mode, bool *cast_bf16)
{
    unsigned long layer = 0u;
    const char *rest = 0;
    size_t i;
    *cast_bf16 = false;
    if (strcmp(src_name, "model.embed_tokens.weight") == 0)
    {
        (void)snprintf(dst_name, dst_cap, "embed");
        *mode = SP_SHARD_ROW;
        return true;
    }
    if (strcmp(src_name, "model.norm.weight") == 0)
    {
        (void)snprintf(dst_name, dst_cap, "head_norm");
        *mode = SP_SHARD_REPLICATED;
        return true;
    }
    if (strcmp(src_name, "lm_head.weight") == 0)
    {
        (void)snprintf(dst_name, dst_cap, "head");
        *mode = SP_SHARD_ROW;
        return true;
    }
    if (strncmp(src_name, "model.layers.", sizeof("model.layers.") - 1u) != 0) return false;
    {
        char *endp = 0;
        layer = strtoul(src_name + sizeof("model.layers.") - 1u, &endp, 10);
        if (endp == src_name + sizeof("model.layers.") - 1u || *endp != '.') return false;
        rest = endp + 1u;
    }
    if (strncmp(rest, "transformer.", sizeof("transformer.") - 1u) == 0) rest += sizeof("transformer.") - 1u;
    for (i = 0u; i < sizeof(kSpStep5LayerRules) / sizeof(kSpStep5LayerRules[0]); ++i)
    {
        if (strcmp(rest, kSpStep5LayerRules[i].src_suffix) == 0)
        {
            (void)snprintf(dst_name, dst_cap, "layers.%lu.%s", layer, kSpStep5LayerRules[i].dst_suffix);
            *mode = kSpStep5LayerRules[i].mode;
            *cast_bf16 = kSpStep5LayerRules[i].cast_f32_to_bf16;
            return true;
        }
    }
    return false;
}

static bool SpStep5EmitSlice(SpRankWriter *w, const char *name, SpSrcDtype dtype, bool cast_bf16,
    const uint32_t *shape, uint32_t ndim, const uint8_t *raw, size_t elem_count, size_t elem_width)
{
    if (!cast_bf16 || dtype != SP_DTYPE_F32)
    {
        return SpWriterAppendEntry(w, name, SpStep5KindForDtype(dtype), shape, ndim, raw, elem_count * elem_width, false, 0.0f);
    }
    uint16_t *bf = (uint16_t *)malloc(elem_count * sizeof(*bf));
    size_t k;
    bool ok;
    if (bf == 0) return false;
    for (k = 0u; k < elem_count; ++k) bf[k] = SpF32ToBf16(SpLoadElementF32(raw, SP_DTYPE_F32, k));
    ok = SpWriterAppendEntry(w, name, "bf16", shape, ndim, bf, elem_count * sizeof(*bf), false, 0.0f);
    free(bf);
    return ok;
}

static bool SpStep5WriteCol2D(SpRankWriter *writers, uint32_t tp, const char *dst_name, const SpTensorMeta *tm,
    const uint8_t *raw, size_t width, bool cast_bf16)
{
    uint32_t rows, cols, scols, out_shape[2], r, row;
    uint8_t *buf;
    bool ok;
    if (tp == 0u || tm->ndim != 2u || tm->shape[0] == 0u || tm->shape[0] > UINT32_MAX || tm->shape[1] == 0u || tm->shape[1] > UINT32_MAX || (tm->shape[1] % tp) != 0u)
        return false;
    rows = (uint32_t)tm->shape[0]; cols = (uint32_t)tm->shape[1]; scols = cols / tp;
    out_shape[0] = rows; out_shape[1] = scols;
    buf = (uint8_t *)malloc((size_t)rows * (size_t)scols * width);
    ok = buf != 0;
    for (r = 0u; ok && r < tp; ++r)
    {
        for (row = 0u; row < rows; ++row)
        {
            const uint8_t *src = raw + ((size_t)row * cols + (size_t)r * scols) * width;
            memcpy(buf + (size_t)row * scols * width, src, (size_t)scols * width);
        }
        ok = SpStep5EmitSlice(&writers[r], dst_name, tm->dtype, cast_bf16, out_shape, 2u, buf, (size_t)rows * scols, width);
    }
    free(buf);
    return ok;
}

static bool SpStep5WriteTensor(SpRankWriter *writers, uint32_t tp, const SpTensorMeta *tm, const uint8_t *raw, uint64_t total_elems)
{
    char dst_name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    SpShardMode mode = SP_SHARD_REPLICATED;
    bool cast_bf16 = false;
    uint32_t shape[SPARK_NAMED_PACK_MAX_SHAPE], r, d;
    size_t width = SpSrcDtypeWidth(tm->dtype);
    if (strncmp(tm->name, "vision_model.", sizeof("vision_model.") - 1u) == 0 || strncmp(tm->name, "vit_large_projector.", sizeof("vit_large_projector.") - 1u) == 0)
        return true;
    if (!SpStep5MapTensor(tm->name, dst_name, sizeof(dst_name), &mode, &cast_bf16))
    {
        fprintf(stderr, "sparkpipe_pack: unmapped Step 5 tensor %s\n", tm->name);
        return false;
    }
    if (tp == 0u || tm->ndim == 0u || tm->ndim > SPARK_NAMED_PACK_MAX_SHAPE) return false;
    for (d = 0u; d < tm->ndim; ++d) { if (tm->shape[d] == 0u || tm->shape[d] > UINT32_MAX) return false; shape[d] = (uint32_t)tm->shape[d]; }
    if (tp <= 1u || mode == SP_SHARD_REPLICATED)
    {
        for (r = 0u; r < tp; ++r)
            if (!SpStep5EmitSlice(&writers[r], dst_name, tm->dtype, cast_bf16, shape, tm->ndim, raw, (size_t)total_elems, width))
                return false;
        return true;
    }
    if (mode == SP_SHARD_COL) return SpStep5WriteCol2D(writers, tp, dst_name, tm, raw, width, cast_bf16);
    {
        const uint32_t groups = (mode == SP_SHARD_GROUP_ROW && tp > 4u) ? 4u : tp;
        if ((tp % groups) != 0u || (shape[0] % groups) != 0u) return false;
        const uint32_t rpg = tp / groups, slice0 = shape[0] / groups;
        const size_t slice_elems = (size_t)(total_elems / groups);
        shape[0] = slice0;
        for (r = 0u; r < tp; ++r)
        {
            const uint8_t *src = raw + (size_t)(r / rpg) * slice_elems * width;
            if (!SpStep5EmitSlice(&writers[r], dst_name, tm->dtype, cast_bf16, shape, tm->ndim, src, slice_elems, width))
                return false;
        }
    }
    return true;
}

static int SpCmpTensorKey(const void *key, const void *elem)
{
    return strcmp((const char *)key, ((const SpTensorMeta *)elem)->name);
}

static const SpTensorMeta *SpFindTensor(const SpCheckpoint *ckpt, const char *name)
{
    return (const SpTensorMeta *)bsearch(name, ckpt->tensors, ckpt->tensor_count, sizeof(*ckpt->tensors), SpCmpTensorKey);
}

static const SpTensorMeta *SpNeedTensor(const SpCheckpoint *ckpt, const char *name)
{
    const SpTensorMeta *tm = SpFindTensor(ckpt, name);
    if (tm == 0) fprintf(stderr, "sparkpipe_pack: missing tensor %s\n", name);
    return tm;
}
#define SpR1Need SpNeedTensor

static bool SpIsFloatDtype(SpSrcDtype d)
{
    return d == SP_DTYPE_F32 || d == SP_DTYPE_BF16 || d == SP_DTYPE_F16;
}

static uint64_t SpR1Elems(const SpTensorMeta *tm)
{
    uint64_t n = 1u;
    uint32_t d;
    if (tm == 0) return 0u;
    for (d = 0u; d < tm->ndim; ++d)
    {
        if (tm->shape[d] != 0u && n > UINT64_MAX / tm->shape[d]) return UINT64_MAX;
        n *= tm->shape[d];
    }
    return n;
}

static bool SpTensorShapeSpan(const SpTensorMeta *tm, uint32_t out_shape[SPARK_NAMED_PACK_MAX_SHAPE], uint64_t *out_elems)
{
    const size_t w = tm != 0 ? SpSrcDtypeWidth(tm->dtype) : 0u;
    uint64_t elems = 1u;
    uint32_t d;
    if (tm == 0 || w == 0u || tm->ndim > SPARK_NAMED_PACK_MAX_SHAPE) return false;
    for (d = 0u; d < tm->ndim; ++d)
    {
        if (tm->shape[d] > UINT32_MAX || (tm->shape[d] != 0u && elems > UINT64_MAX / tm->shape[d])) return false;
        if (out_shape != 0) out_shape[d] = (uint32_t)tm->shape[d];
        elems *= tm->shape[d];
    }
    if (elems > UINT64_MAX / w || (tm->data_end - tm->data_begin) != elems * w) return false;
    if (out_elems != 0) *out_elems = elems;
    return true;
}

static const uint8_t *SpRawBytes(const SpCheckpoint *ckpt, const SpTensorMeta *tm, uint64_t expected_bytes)
{
    if (tm == 0) return 0;
    if ((tm->data_end - tm->data_begin) != expected_bytes)
    {
        fprintf(stderr, "sparkpipe_pack: tensor %s bytes=%llu expected=%llu\n",
            tm->name, (unsigned long long)(tm->data_end - tm->data_begin), (unsigned long long)expected_bytes);
        return 0;
    }
    return ckpt->shards[tm->shard_index].base + tm->data_begin;
}

static const uint8_t *SpTensorTypedRaw(const SpCheckpoint *ckpt, const SpTensorMeta *tm, uint64_t elems, bool allow_fp8)
{
    const size_t w = tm != 0 ? SpSrcDtypeWidth(tm->dtype) : 0u;
    const bool ok_dt = tm != 0 && (SpIsFloatDtype(tm->dtype) || (allow_fp8 && tm->dtype == SP_DTYPE_F8_E4M3));
    if (!ok_dt || w == 0u || elems > UINT64_MAX / w || SpR1Elems(tm) != elems || (tm->data_end - tm->data_begin) != elems * w)
    {
        if (tm != 0) fprintf(stderr, "sparkpipe_pack: bad tensor dtype or shape for %s\n", tm->name);
        return 0;
    }
    return ckpt->shards[tm->shard_index].base + tm->data_begin;
}

static const uint8_t *SpNeedFloatRaw(const SpCheckpoint *ckpt, const char *name, uint64_t elems, const SpTensorMeta **out_tm)
{
    const SpTensorMeta *tm = SpNeedTensor(ckpt, name);
    const uint8_t *raw = SpTensorTypedRaw(ckpt, tm, elems, false);
    if (raw != 0 && out_tm != 0) *out_tm = tm;
    return raw;
}

static bool SpLoadScalarF32(const SpCheckpoint *ckpt, const SpTensorMeta *tm, float *out)
{
    const uint8_t *raw = SpTensorTypedRaw(ckpt, tm, 1u, false);
    float v;
    if (raw == 0) return false;
    v = SpLoadElementF32(raw, tm->dtype, 0u);
    if (!isfinite(v)) return false;
    *out = v;
    return true;
}

static bool SpValidateJsonObject(const char *raw, size_t len)
{
    SparkJsonDocument doc;
    int32_t root;
    bool ok;
    SparkJsonDocumentReset(&doc);
    if (raw == 0 || len == 0u || SparkJsonParseText(raw, len, &doc) != SPARK_STATUS_OK) return false;
    root = SparkJsonGetRootToken(&doc);
    ok = root >= 0 && SparkJsonTokenIsType(&doc, root, SPARK_JSON_TOKEN_OBJECT);
    SparkJsonDocumentDestroy(&doc);
    return ok;
}

static bool SpR1JsonU32(const SparkJsonDocument *doc, int32_t obj, const char *key, uint32_t *out)
{
    int32_t tok = obj >= 0 ? SparkJsonFindObjectMember(doc, obj, key) : -1;
    uint64_t u = 0u;
    if (tok < 0) return true;
    if (SparkJsonGetUInt64(doc, tok, &u) != SPARK_STATUS_OK || u > UINT32_MAX) return false;
    *out = (uint32_t)u;
    return true;
}

static bool SpR1JsonF32(const SparkJsonDocument *doc, int32_t obj, const char *key, float *out)
{
    int32_t tok = obj >= 0 ? SparkJsonFindObjectMember(doc, obj, key) : -1;
    float fv = 0.0f;
    if (tok < 0) return true;
    if (SparkJsonGetFloat(doc, tok, &fv) != SPARK_STATUS_OK || !isfinite(fv)) return false;
    *out = fv;
    return true;
}

static bool SpParseArgU32(const char *s, uint32_t *out)
{
    char *ep = 0;
    unsigned long v;
    if (s == 0 || s[0] == '\0' || s[0] == '-' || s[0] == '+') return false;
    errno = 0;
    v = strtoul(s, &ep, 10);
    if (errno != 0 || ep == s || *ep != '\0' || v > UINT32_MAX) return false;
    *out = (uint32_t)v;
    return true;
}

static bool SpParseRankArg(const char *s, int32_t *out)
{
    uint32_t rk = 0u;
    if (!SpParseArgU32(s, &rk) || rk > (uint32_t)INT32_MAX) return false;
    *out = (int32_t)rk;
    return true;
}

#define SpR1Raw SpNeedFloatRaw

static bool SpR1CopyBf16Rows(const SpCheckpoint *ckpt, const char *src_name, uint32_t src_rows, uint32_t cols,
    uint32_t row0, uint32_t rows, uint16_t *dst)
{
    const SpTensorMeta *tm = 0;
    const uint8_t *raw = SpNeedFloatRaw(ckpt, src_name, (uint64_t)src_rows * cols, &tm);
    uint32_t r, c, avail;
    if (raw == 0) return false;
    memset(dst, 0, (size_t)rows * cols * sizeof(uint16_t));
    if (row0 >= src_rows) return true;
    avail = (src_rows - row0 > rows) ? rows : (src_rows - row0);
    if (tm->dtype == SP_DTYPE_BF16)
    {
        memcpy(dst, raw + (size_t)row0 * cols * sizeof(uint16_t), (size_t)avail * cols * sizeof(uint16_t));
        return true;
    }
    for (r = 0u; r < avail; ++r)
        for (c = 0u; c < cols; ++c)
            dst[(size_t)r * cols + c] = SpF32ToBf16(SpLoadElementF32(raw, tm->dtype, (size_t)(row0 + r) * cols + c));
    return true;
}

static bool SpR1EmitBf16Rows(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src_name, const char *dst_name,
    uint32_t src_rows, uint32_t cols, uint32_t row0, uint32_t rows, bool is_1d)
{
    uint16_t *buf = (uint16_t *)malloc((size_t)rows * cols * sizeof(uint16_t));
    uint32_t sh[2] = { rows, cols };
    bool ok = buf != 0 && SpR1CopyBf16Rows(ckpt, src_name, src_rows, cols, row0, rows, buf) &&
              SpWriterAppendEntry(w, dst_name, "bf16", sh, is_1d ? 1u : 2u, buf, (size_t)rows * cols * sizeof(uint16_t), false, 0.0f);
    free(buf);
    return ok;
}

static bool SpInk2EmitBf16RowSlice(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src, const char *dst,
    uint32_t total_rows, uint32_t cols, uint32_t r0, uint32_t nrows)
{
    const SpTensorMeta *tm = 0;
    const uint8_t *raw;
    uint32_t sh[2] = { nrows, cols };
    if (r0 > total_rows || nrows > total_rows - r0) return false;
    raw = SpNeedFloatRaw(ckpt, src, (uint64_t)total_rows * cols, &tm);
    if (raw == 0) return false;
    if (tm->dtype == SP_DTYPE_BF16)
        return SpWriterAppendEntry(w, dst, "bf16", sh, 2u, raw + (size_t)r0 * cols * sizeof(uint16_t), (size_t)nrows * cols * sizeof(uint16_t), false, 0.0f);
    return SpR1EmitBf16Rows(w, ckpt, src, dst, total_rows, cols, r0, nrows, false);
}

static bool SpR1EmitBf16Cols(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src_name, const char *dst_name,
    uint32_t rows, uint32_t src_cols, uint32_t col0, uint32_t cols)
{
    const SpTensorMeta *tm = 0;
    const uint8_t *raw = SpNeedFloatRaw(ckpt, src_name, (uint64_t)rows * src_cols, &tm);
    uint16_t *buf;
    uint32_t sh[2] = { rows, cols }, r, c, avail = 0u;
    bool ok;
    if (raw == 0 || (buf = (uint16_t *)calloc((size_t)rows * cols, sizeof(uint16_t))) == 0) return false;
    if (col0 < src_cols) avail = (src_cols - col0 > cols) ? cols : (src_cols - col0);
    for (r = 0u; r < rows && avail > 0u; ++r)
    {
        if (tm->dtype == SP_DTYPE_BF16) memcpy(buf + (size_t)r * cols, raw + ((size_t)r * src_cols + col0) * sizeof(uint16_t), (size_t)avail * sizeof(uint16_t));
        else for (c = 0u; c < avail; ++c) buf[(size_t)r * cols + c] = SpF32ToBf16(SpLoadElementF32(raw, tm->dtype, (size_t)r * src_cols + col0 + c));
    }
    ok = SpWriterAppendEntry(w, dst_name, "bf16", sh, 2u, buf, (size_t)rows * cols * sizeof(uint16_t), false, 0.0f);
    free(buf);
    return ok;
}

static bool SpR1EmitF32(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src_name, const char *dst_name,
    uint32_t src_elems, uint32_t off, uint32_t d0, uint32_t d1)
{
    const SpTensorMeta *tm = 0;
    const uint8_t *raw = SpNeedFloatRaw(ckpt, src_name, (uint64_t)src_elems, &tm);
    const uint64_t cnt64 = (uint64_t)d0 * (d1 != 0u ? d1 : 1u);
    uint32_t sh[2] = { d0, d1 }, cnt = (uint32_t)cnt64, i, avail = 0u;
    float *buf;
    bool ok;
    if (raw == 0 || cnt64 > UINT32_MAX || (buf = (float *)calloc(cnt, sizeof(float))) == 0) return false;
    if (off < src_elems) avail = (src_elems - off > cnt) ? cnt : (src_elems - off);
    for (i = 0u; i < avail; ++i) buf[i] = SpLoadElementF32(raw, tm->dtype, (size_t)(off + i));
    ok = SpWriterAppendEntry(w, dst_name, "f32", sh, d1 != 0u ? 2u : 1u, buf, (size_t)cnt * sizeof(float), false, 0.0f);
    free(buf);
    return ok;
}

static bool SpEmitTranspose(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src, const char *dst,
    uint32_t src_r, uint32_t src_c, bool to_bf16)
{
    const SpTensorMeta *tm = 0;
    const uint8_t *raw = SpNeedFloatRaw(ckpt, src, (uint64_t)src_r * src_c, &tm);
    const size_t eb = to_bf16 ? sizeof(uint16_t) : sizeof(float), tot = (size_t)src_r * src_c;
    uint8_t *buf;
    uint32_t sh[2] = { src_c, src_r }, r, c;
    bool ok;
    if (raw == 0 || (buf = (uint8_t *)malloc(tot * eb)) == 0) return false;
    for (r = 0u; r < src_r; ++r)
        for (c = 0u; c < src_c; ++c)
        {
            const float v = SpLoadElementF32(raw, tm->dtype, (size_t)r * src_c + c);
            if (to_bf16) { uint16_t b = SpF32ToBf16(v); memcpy(buf + ((size_t)c * src_r + r) * sizeof(uint16_t), &b, sizeof(b)); }
            else memcpy(buf + ((size_t)c * src_r + r) * sizeof(float), &v, sizeof(v));
        }
    ok = SpWriterAppendEntry(w, dst, to_bf16 ? "bf16" : "f32", sh, 2u, buf, tot * eb, false, 0.0f);
    free(buf);
    return ok;
}

typedef struct SpJsonU32Field { const char *key; uint32_t *dst; } SpJsonU32Field;
static bool SpJsonU32Fields(const SparkJsonDocument *doc, int32_t obj, const SpJsonU32Field *f, size_t n) {
    for (size_t i = 0u; i < n; ++i) if (!SpR1JsonU32(doc, obj, f[i].key, f[i].dst)) return false;
    return true; }
static bool SpComputeYarnInvFreq(uint32_t rope_dim, double base, double orig, double fac, double bfast, double bslow, bool gate_gt1, float out[64]) {
    const uint32_t half = rope_dim / 2u;
    const double d = (double)rope_dim, pi2 = 6.28318530717958647692;
    if (rope_dim < 2u || (rope_dim % 2u) != 0u || half > 64u || !isfinite(base) || base <= 1.0 ||
        !isfinite(orig) || orig <= 0.0 || !isfinite(fac) || fac <= 0.0 || !isfinite(bfast) || bfast <= 0.0 || !isfinite(bslow) || bslow <= 0.0 || bfast < bslow) return false;
    double lo = floor(d * log(orig / (bfast * pi2)) / (2.0 * log(base))), hi = ceil(d * log(orig / (bslow * pi2)) / (2.0 * log(base)));
    if (lo < 0.0) lo = 0.0; else if (lo > d - 1.0) lo = d - 1.0;
    if (hi < 0.0) hi = 0.0; else if (hi > d - 1.0) hi = d - 1.0;
    if (hi <= lo) hi = lo + 0.001;
    for (uint32_t p = 0u; p < half; ++p) {
        const double inv = 1.0 / pow(base, (2.0 * (double)p) / d), rr = ((double)p - lo) / (hi - lo), ramp = rr < 0.0 ? 0.0 : (rr > 1.0 ? 1.0 : rr);
        out[p] = (float)((!gate_gt1 || fac > 1.0) ? ((inv / fac) * ramp + inv * (1.0 - ramp)) : inv);
        if (!isfinite(out[p])) return false; }
    return true; }

static bool SpEmitMlaKvB(SpRankWriter *w, const SpCheckpoint *ckpt, const char *w_name, const char *s_name,
    const char *dst_uk, const char *dst_uv, uint32_t heads, uint32_t h0, uint32_t lh, uint32_t qk_nope, uint32_t v_dim, uint32_t latent)
{
    const SpTensorMeta *tw = SpNeedTensor(ckpt, w_name), *ts = s_name != 0 ? SpFindTensor(ckpt, s_name) : 0;
    const uint32_t per_h = qk_nope + v_dim, tot_r = heads * per_h, blk = SP_FP8_E4M3_GROUP;
    const uint32_t sc_r = (tot_r + blk - 1u) / blk, sc_c = (latent + blk - 1u) / blk;
    const uint8_t *wr, *sr = 0;
    uint16_t *uk = 0, *uv = 0;
    uint32_t sh_uk[3] = { lh, latent, qk_nope }, sh_uv[3] = { lh, v_dim, latent }, h, i, j;
    bool ok;
    if (tw == 0 || h0 > heads || lh > heads - h0) return false;
    wr = SpTensorTypedRaw(ckpt, tw, (uint64_t)tot_r * latent, s_name != 0);
    if (wr == 0 || (tw->dtype == SP_DTYPE_F8_E4M3 && (sr = SpTensorTypedRaw(ckpt, ts, (uint64_t)sc_r * sc_c, false)) == 0)) return false;
    uk = (uint16_t *)malloc((size_t)lh * latent * qk_nope * sizeof(uint16_t));
    uv = (uint16_t *)malloc((size_t)lh * v_dim * latent * sizeof(uint16_t));
    ok = (uk != 0 && uv != 0);
    for (h = 0u; ok && h < lh; ++h)
    {
        const uint32_t rb = (h0 + h) * per_h;
        for (i = 0u; i < qk_nope; ++i)
            for (j = 0u; j < latent; ++j)
            {
                float v = SpLoadElementF32(wr, tw->dtype, (size_t)(rb + i) * latent + j);
                if (sr != 0) v *= SpLoadElementF32(sr, ts->dtype, (size_t)((rb + i) / blk) * sc_c + (j / blk));
                uk[((size_t)h * latent + j) * qk_nope + i] = SpF32ToBf16(v);
            }
        for (i = 0u; i < v_dim; ++i)
            for (j = 0u; j < latent; ++j)
            {
                float v = SpLoadElementF32(wr, tw->dtype, (size_t)(rb + qk_nope + i) * latent + j);
                if (sr != 0) v *= SpLoadElementF32(sr, ts->dtype, (size_t)((rb + qk_nope + i) / blk) * sc_c + (j / blk));
                uv[((size_t)h * v_dim + i) * latent + j] = SpF32ToBf16(v);
            }
    }
    ok = ok && SpWriterAppendEntry(w, dst_uk, "bf16", sh_uk, 3u, uk, (size_t)lh * latent * qk_nope * sizeof(uint16_t), false, 0.0f) &&
         SpWriterAppendEntry(w, dst_uv, "bf16", sh_uv, 3u, uv, (size_t)lh * v_dim * latent * sizeof(uint16_t), false, 0.0f);
    free(uk); free(uv);
    return ok;
}

static bool SpE55EmitDsaKvB(SpRankWriter *w, const SpCheckpoint *ckpt, const char *pfx, const char *dst_uk, const char *dst_uv,
    uint32_t heads, uint32_t h0, uint32_t lh, uint32_t qk_nope, uint32_t v_dim, uint32_t latent)
{
    char wn[SP_NAME_CAP + 24], sn[SP_NAME_CAP + 24];
    snprintf(wn, sizeof(wn), "%s.weight", pfx);
    snprintf(sn, sizeof(sn), "%s.weight_scale_inv", pfx);
    if (SpFindTensor(ckpt, sn) == 0) snprintf(sn, sizeof(sn), "%s.weight_scale", pfx);
    return SpEmitMlaKvB(w, ckpt, wn, sn, dst_uk, dst_uv, heads, h0, lh, qk_nope, v_dim, latent);
}

static bool SpNemIsNemotronConfig(const char *source_dir);
static int SpPackNemotronRun(const char *source_dir, const char *out_dir, const char *pack_name, uint32_t tp, int32_t only_rank);
#include "sparkpipe_pack_nemotron_sigma.h"

static int SpCmdPack(int argc, char **argv)
{
    const char *contract_path = 0;
    const char *source_dir = 0;
    const char *out_dir = 0;
    const char *pack_name = "stagepack";
    const char *codec_arg = 0;
    uint32_t tp = 1u;
    int i;
    SpContract contract;
    SpCheckpoint ckpt;
    SpCodec codec = SP_CODEC_BF16;
    SpRankWriter *writers = 0;
    uint32_t r;
    size_t ti;
    bool ok = true;

    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--contract") == 0 && i + 1 < argc)
        {
            contract_path = argv[++i];
        }
        else if (strcmp(argv[i], "--source") == 0 && i + 1 < argc)
        {
            source_dir = argv[++i];
        }
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc)
        {
            out_dir = argv[++i];
        }
        else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc)
        {
            if (!SpParseArgU32(argv[++i], &tp) || tp < 1u || tp > SP_MAX_TP_DEGREE)
            {
                fprintf(stderr, "sparkpipe_pack pack: invalid --tp value\n");
                return 2;
            }
        }
        else if (strcmp(argv[i], "--codec") == 0 && i + 1 < argc)
        {
            codec_arg = argv[++i];
        }
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc)
        {
            pack_name = argv[++i];
        }
        else
        {
            fprintf(stderr, "sparkpipe_pack pack: unexpected argument %s\n", argv[i]);
            return 2;
        }
    }
    if (source_dir != 0 && out_dir != 0 && SpIsSafeName(pack_name) && SpNemIsNemotronConfig(source_dir))
    {
        return SpPackNemotronRun(source_dir, out_dir, pack_name, tp, -1);
    }
    if (source_dir != 0 && out_dir != 0 && contract_path == 0 && SpNsigIsSourceDir(source_dir))
    {
        if (!SpIsSafeName(pack_name))
        {
            fprintf(stderr, "sparkpipe_pack pack: invalid --name %s\n", pack_name);
            return 2;
        }
        return SpPackNemotronSigma(source_dir, out_dir, pack_name);
    }
    if (contract_path == 0 || source_dir == 0 || out_dir == 0)
    {
        fprintf(stderr, "usage: sparkpipe_pack pack --contract <json> --source <dir> --out <dir> --tp <N> [--codec <bf16|fp8_e4m3|mxfp8|mxfp4|nvfp4>] [--name <prefix>]\n");
        return 2;
    }
    if (!SpIsSafeName(pack_name))
    {
        fprintf(stderr, "sparkpipe_pack pack: invalid --name %s\n", pack_name);
        return 2;
    }
    if (!SpContractLoad(contract_path, &contract))
    {
        return 1;
    }
    if (codec_arg != 0)
    {
        if (!SpParseCodec(codec_arg, &codec))
        {
            fprintf(stderr, "sparkpipe_pack pack: unknown codec %s\n", codec_arg);
            SpContractDestroy(&contract);
            return 2;
        }
    }
    else if (contract.has_default_codec)
    {
        codec = contract.default_codec;
    }
    if (!SpCheckpointLoad(source_dir, &ckpt))
    {
        SpContractDestroy(&contract);
        return 1;
    }
    if (!SpMakeDirs(out_dir))
    {
        fprintf(stderr, "sparkpipe_pack pack: failed to create output dir %s\n", out_dir);
        SpCheckpointDestroy(&ckpt);
        SpContractDestroy(&contract);
        return 1;
    }

    writers = (SpRankWriter *)calloc(tp, sizeof(*writers));
    if (writers == 0)
    {
        SpCheckpointDestroy(&ckpt);
        SpContractDestroy(&contract);
        return 1;
    }
    for (r = 0u; r < tp; ++r)
    {
        writers[r].rank = r;
        snprintf(writers[r].final_path, sizeof(writers[r].final_path),
            "%s/%s.tp%u.rank%02u.pack", out_dir, pack_name, tp, r);
        snprintf(writers[r].payload_path, sizeof(writers[r].payload_path),
            "%s/%s.tp%u.rank%02u.pack.payload", out_dir, pack_name, tp, r);
        writers[r].payload_fp = fopen(writers[r].payload_path, "wb");
        if (writers[r].payload_fp == 0)
        {
            fprintf(stderr, "sparkpipe_pack pack: failed to create %s\n", writers[r].payload_path);
            ok = false;
            break;
        }
    }

    for (ti = 0u; ok && ti < ckpt.tensor_count; ++ti)
    {
        const SpTensorMeta *tm = &ckpt.tensors[ti];
        const uint8_t *raw = ckpt.shards[tm->shard_index].base + tm->data_begin;
        uint64_t total_elems = 1u;
        uint32_t d;
        uint32_t rows = 1u;
        uint32_t cols = 1u;
        bool is_2d = false;
        SpShardMode mode;
        uint64_t width = (uint64_t)SpSrcDtypeWidth(tm->dtype);
        uint64_t span_bytes = tm->data_end - tm->data_begin;

        if (width == 0u || (!contract.is_step5 && !SpIsFloatDtype(tm->dtype)))
        {
            fprintf(stderr, "sparkpipe_pack pack: unsupported dtype for tensor %s\n", tm->name);
            ok = false;
            break;
        }
        for (d = 0u; d < tm->ndim; ++d)
        {
            if (tm->shape[d] > 0u && total_elems > UINT64_MAX / tm->shape[d])
            {
                fprintf(stderr, "sparkpipe_pack pack: shape overflow for tensor %s\n", tm->name);
                ok = false;
                break;
            }
            total_elems *= tm->shape[d];
        }
        if (!ok) break;
        if (total_elems > UINT64_MAX / width || total_elems * width != span_bytes ||
            (!contract.is_step5 && total_elems > (uint64_t)(SIZE_MAX / sizeof(float))))
        {
            fprintf(stderr, "sparkpipe_pack pack: byte size mismatch for tensor %s\n", tm->name);
            ok = false;
            break;
        }
        if (contract.is_step5)
        {
            ok = SpStep5WriteTensor(writers, tp, tm, raw, total_elems);
            continue;
        }
        if (tm->ndim == 2u)
        {
            if (tm->shape[0] > UINT32_MAX || tm->shape[1] > UINT32_MAX)
            {
                fprintf(stderr, "sparkpipe_pack pack: 2D shape exceeds u32 for tensor %s\n", tm->name);
                ok = false;
                break;
            }
            rows = (uint32_t)tm->shape[0];
            cols = (uint32_t)tm->shape[1];
            is_2d = true;
        }
        else
        {
            if (total_elems > UINT32_MAX)
            {
                fprintf(stderr, "sparkpipe_pack pack: 1D shape exceeds u32 for tensor %s\n", tm->name);
                ok = false;
                break;
            }
            rows = 1u;
            cols = (uint32_t)total_elems;
            is_2d = false;
        }
        mode = SpClassifyShard(&contract, tm, tp);
        if (mode == SP_SHARD_ROW && (rows % tp) != 0u)
        {
            mode = SP_SHARD_REPLICATED;
        }
        if (mode == SP_SHARD_COL && (cols % tp) != 0u)
        {
            mode = SP_SHARD_REPLICATED;
        }

        if (mode == SP_SHARD_REPLICATED)
        {
            float *vals = (float *)malloc((size_t)total_elems * sizeof(*vals));
            size_t k;
            if (vals == 0)
            {
                ok = false;
                break;
            }
            for (k = 0u; k < (size_t)total_elems; ++k)
            {
                vals[k] = SpLoadElementF32(raw, tm->dtype, k);
            }
            for (r = 0u; ok && r < tp; ++r)
            {
                ok = SpPackTensorSlice(&writers[r], tm->name, vals, rows, cols, is_2d, codec);
            }
            free(vals);
        }
        else if (mode == SP_SHARD_ROW)
        {
            uint32_t shard_rows = rows / tp;
            size_t slice_elems = (size_t)shard_rows * (size_t)cols;
            float *slice = (float *)malloc(slice_elems * sizeof(*slice));
            if (slice == 0)
            {
                ok = false;
                break;
            }
            for (r = 0u; ok && r < tp; ++r)
            {
                size_t base_elem = (size_t)r * slice_elems;
                size_t k;
                for (k = 0u; k < slice_elems; ++k)
                {
                    slice[k] = SpLoadElementF32(raw, tm->dtype, base_elem + k);
                }
                ok = SpPackTensorSlice(&writers[r], tm->name, slice, shard_rows, cols, true, codec);
            }
            free(slice);
        }
        else
        {
            uint32_t shard_cols = cols / tp;
            size_t slice_elems = (size_t)rows * (size_t)shard_cols;
            float *slice = (float *)malloc(slice_elems * sizeof(*slice));
            if (slice == 0)
            {
                ok = false;
                break;
            }
            for (r = 0u; ok && r < tp; ++r)
            {
                uint32_t row;
                uint32_t col;
                uint32_t col0 = r * shard_cols;
                for (row = 0u; row < rows; ++row)
                {
                    for (col = 0u; col < shard_cols; ++col)
                    {
                        size_t src_idx = (size_t)row * (size_t)cols + (size_t)(col0 + col);
                        slice[(size_t)row * (size_t)shard_cols + (size_t)col] = SpLoadElementF32(raw, tm->dtype, src_idx);
                    }
                }
                ok = SpPackTensorSlice(&writers[r], tm->name, slice, rows, shard_cols, true, codec);
            }
            free(slice);
        }
    }

    for (r = 0u; r < tp; ++r)
    {
        if (ok)
        {
            ok = SpWriterFinalize(&writers[r], &contract, tp, codec);
            if (ok)
            {
                printf("WROTE %s tensors=%zu\n", writers[r].final_path, writers[r].entry_count);
            }
        }
        else if (writers[r].payload_fp != 0)
        {
            (void)fclose(writers[r].payload_fp);
            (void)unlink(writers[r].payload_path);
        }
        free(writers[r].entries);
    }
    free(writers);
    SpCheckpointDestroy(&ckpt);
    SpContractDestroy(&contract);
    return ok ? 0 : 1;
}

#include "sparkpipe_pack_dflash2.h"
#include "sparkpipe_pack_minimax_m3.h"
#include "sparkpipe_pack_nemotron.h"

static bool SpErgoEmitF32ToBf16RowShard(SpRankWriter *writers, uint32_t tp, const char *out_name,
    const uint8_t *raw, uint32_t rows, uint32_t cols)
{
    uint32_t srows, r, shape[2];
    size_t elems, k;
    uint16_t *buf;
    bool ok;
    if (raw == 0 || rows == 0u || cols == 0u || (rows % tp) != 0u) return false;
    srows = rows / tp; shape[0] = srows; shape[1] = cols;
    elems = (size_t)srows * (size_t)cols;
    buf = (uint16_t *)malloc(elems * sizeof(uint16_t));
    ok = buf != 0;
    for (r = 0u; ok && r < tp; ++r)
    {
        for (k = 0u; k < elems; ++k) buf[k] = SpF32ToBf16(SpLoadElementF32(raw, SP_DTYPE_F32, (size_t)r * elems + k));
        ok = SpWriterAppendEntry(&writers[r], out_name, "bf16", shape, 2u, buf, elems * sizeof(uint16_t), false, 0.0f);
    }
    free(buf);
    return ok;
}

static bool SpErgoEmitBf16Shard(SpRankWriter *writers, uint32_t tp, const char *out_name,
    const uint8_t *raw, uint32_t rows, uint32_t cols, SpShardMode mode, bool transpose)
{
    uint32_t out_r = transpose ? cols : rows, out_c = transpose ? rows : cols, r;
    if (raw == 0 || rows == 0u || cols == 0u) return false;
    if (mode == SP_SHARD_REPLICATED)
    {
        uint32_t shape[2] = { out_r, out_c }, i, j;
        size_t elems = (size_t)out_r * (size_t)out_c;
        uint16_t *tmp = transpose ? (uint16_t *)malloc(elems * sizeof(uint16_t)) : 0;
        const void *ptr = raw;
        bool ok = !transpose || tmp != 0;
        if (ok && transpose)
        {
            for (i = 0u; i < rows; ++i)
                for (j = 0u; j < cols; ++j)
                    memcpy(&tmp[(size_t)j * rows + i], raw + ((size_t)i * cols + j) * sizeof(uint16_t), sizeof(uint16_t));
            ptr = tmp;
        }
        for (r = 0u; ok && r < tp; ++r)
            ok = SpWriterAppendEntry(&writers[r], out_name, "bf16", shape, 2u, ptr, elems * sizeof(uint16_t), false, 0.0f);
        free(tmp);
        return ok;
    }
    if (mode == SP_SHARD_ROW)
    {
        uint32_t sr, shape[2];
        size_t elems;
        uint16_t *buf;
        bool ok;
        if ((out_r % tp) != 0u) return false;
        sr = out_r / tp; shape[0] = sr; shape[1] = out_c;
        elems = (size_t)sr * (size_t)out_c;
        buf = transpose ? (uint16_t *)malloc(elems * sizeof(uint16_t)) : 0;
        ok = !transpose || buf != 0;
        for (r = 0u; ok && r < tp; ++r)
        {
            const void *ptr = raw + (size_t)r * elems * sizeof(uint16_t);
            if (transpose)
            {
                uint32_t i, j, c0 = r * sr;
                for (i = 0u; i < sr; ++i)
                    for (j = 0u; j < out_c; ++j)
                        memcpy(&buf[(size_t)i * out_c + j], raw + ((size_t)j * cols + (c0 + i)) * sizeof(uint16_t), sizeof(uint16_t));
                ptr = buf;
            }
            ok = SpWriterAppendEntry(&writers[r], out_name, "bf16", shape, 2u, ptr, elems * sizeof(uint16_t), false, 0.0f);
        }
        free(buf);
        return ok;
    }
    if ((out_c % tp) != 0u) return false;
    {
        uint32_t sc = out_c / tp, shape[2] = { out_r, sc }, i, j;
        size_t elems = (size_t)out_r * (size_t)sc;
        uint16_t *buf = (uint16_t *)malloc(elems * sizeof(uint16_t));
        bool ok = buf != 0;
        for (r = 0u; ok && r < tp; ++r)
        {
            uint32_t k0 = r * sc;
            for (i = 0u; i < out_r; ++i)
            {
                if (transpose)
                    for (j = 0u; j < sc; ++j)
                        memcpy(&buf[(size_t)i * sc + j], raw + ((size_t)(k0 + j) * cols + i) * sizeof(uint16_t), sizeof(uint16_t));
                else
                    memcpy(buf + (size_t)i * sc, raw + ((size_t)i * cols + k0) * sizeof(uint16_t), (size_t)sc * sizeof(uint16_t));
            }
            ok = SpWriterAppendEntry(&writers[r], out_name, "bf16", shape, 2u, buf, elems * sizeof(uint16_t), false, 0.0f);
        }
        free(buf);
        return ok;
    }
}

static bool SpErgoEmitAxis0Raw(SpRankWriter *writers, uint32_t tp, const char *out_name, const char *kind,
    const uint8_t *raw, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t ndim, size_t elem_bytes)
{
    uint32_t s0, r, shape[3];
    size_t slice_bytes;
    if (raw == 0 || d0 == 0u || d1 == 0u || (ndim == 3u && d2 == 0u) || (d0 % tp) != 0u) return false;
    s0 = d0 / tp; shape[0] = s0; shape[1] = d1; shape[2] = d2;
    slice_bytes = (size_t)s0 * (size_t)d1 * (ndim == 3u ? (size_t)d2 : 1u) * elem_bytes;
    for (r = 0u; r < tp; ++r)
        if (!SpWriterAppendEntry(&writers[r], out_name, kind, shape, ndim, raw + (size_t)r * slice_bytes, slice_bytes, false, 0.0f))
            return false;
    return true;
}

static bool SpErgoPackOneTensor(SpRankWriter *writers, uint32_t tp, const SpCheckpoint *ckpt, const SpTensorMeta *tm)
{
    static const struct { const char *src; const char *dst; } kRepF32[] = {
        { "attention_norm.weight", "input_norm" }, { "post_attention_norm.weight", "post_attn_norm" },
        { "post_attention_residual.scale", "post_attn_res_scale" }, { "ffn_norm.weight", "ffn_norm" },
        { "post_ffn_norm.weight", "post_ffn_norm" }, { "post_ffn_residual.scale", "post_ffn_res_scale" },
        { "attention.q_norm.weight", "q_norm" }, { "attention.k_norm.weight", "k_norm" },
        { "feed_forward.router_bias", "router_bias" }, { "feed_forward.shared_expert_output_norm.scale", "shared_output_norm" }
    };
    static const struct { const char *src; const char *dst; SpShardMode mode; bool tr; } kBf16Proj[] = {
        { "attention.wqkv.weight", "attn_qkv", SP_SHARD_ROW, false }, { "attention.wo.weight", "attn_out", SP_SHARD_COL, false },
        { "feed_forward.up.weight", "ffn_up", SP_SHARD_ROW, false }, { "feed_forward.down.weight", "ffn_down", SP_SHARD_COL, false },
        { "feed_forward.gate_kernel", "router", SP_SHARD_REPLICATED, true },
        { "feed_forward.shared_up_proj", "shared_up", SP_SHARD_ROW, true }, { "feed_forward.shared_down_proj", "shared_down", SP_SHARD_COL, true }
    };
    static const struct { const char *src; const char *dst; const char *kind; SpSrcDtype dt; uint32_t ndim; size_t eb; } kMoeRaw[] = {
        { "feed_forward.up_proj", "moe_up", "mxfp4_e2m1", SP_DTYPE_U8, 3u, 1u },
        { "feed_forward.up_proj_scale", "moe_up.scale", "e8m0", SP_DTYPE_U8, 3u, 1u },
        { "feed_forward.down_proj", "moe_down", "mxfp4_e2m1", SP_DTYPE_U8, 3u, 1u },
        { "feed_forward.down_proj_scale", "moe_down.scale", "e8m0", SP_DTYPE_U8, 3u, 1u },
        { "feed_forward.expert_output_norm.scale", "expert_output_norm", "f32", SP_DTYPE_F32, 2u, sizeof(float) }
    };
    const uint8_t *raw = ckpt->shards[tm->shard_index].base + tm->data_begin;
    uint32_t sh[SPARK_NAMED_PACK_MAX_SHAPE] = { 0u }, layer = 0u, r;
    const char *rest = 0;
    char out_name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    size_t k;
    unsigned long ul;
    if (strcmp(tm->name, "tok_embeddings.weight") == 0)
        return tm->dtype == SP_DTYPE_F32 && tm->ndim == 2u && SpTensorShapeSpan(tm, sh, 0) &&
               SpErgoEmitF32ToBf16RowShard(writers, tp, "embed", raw, sh[0], sh[1]);
    if (strcmp(tm->name, "output.weight") == 0)
        return tm->dtype == SP_DTYPE_BF16 && tm->ndim == 2u && SpTensorShapeSpan(tm, sh, 0) &&
               SpErgoEmitBf16Shard(writers, tp, "head", raw, sh[0], sh[1], SP_SHARD_ROW, false);
    if (strcmp(tm->name, "norm.weight") == 0)
    {
        if (tm->dtype != SP_DTYPE_F32 || tm->ndim != 1u || !SpTensorShapeSpan(tm, sh, 0) || sh[0] == 0u) return false;
        for (r = 0u; r < tp; ++r)
            if (!SpWriterAppendEntry(&writers[r], "head_norm", "f32", sh, 1u, raw, (size_t)sh[0] * sizeof(float), false, 0.0f)) return false;
        return true;
    }
    if (strncmp(tm->name, "layers.", sizeof("layers.") - 1u) != 0) return true;
    if (tm->name[7] < '0' || tm->name[7] > '9') return false;
    errno = 0;
    ul = strtoul(tm->name + 7, (char **)&rest, 10);
    if (errno != 0 || rest == 0 || rest[0] != '.' || ul > UINT32_MAX) return false;
    layer = (uint32_t)ul;
    ++rest;
    for (k = 0u; k < sizeof(kRepF32) / sizeof(kRepF32[0]); ++k)
        if (strcmp(rest, kRepF32[k].src) == 0)
        {
            if (tm->dtype != SP_DTYPE_F32 || tm->ndim != 1u || !SpTensorShapeSpan(tm, sh, 0) || sh[0] == 0u) return false;
            snprintf(out_name, sizeof(out_name), "layers.%u.%s", layer, kRepF32[k].dst);
            for (r = 0u; r < tp; ++r)
                if (!SpWriterAppendEntry(&writers[r], out_name, "f32", sh, 1u, raw, (size_t)sh[0] * sizeof(float), false, 0.0f)) return false;
            return true;
        }
    for (k = 0u; k < sizeof(kBf16Proj) / sizeof(kBf16Proj[0]); ++k)
        if (strcmp(rest, kBf16Proj[k].src) == 0)
        {
            snprintf(out_name, sizeof(out_name), "layers.%u.%s", layer, kBf16Proj[k].dst);
            return tm->dtype == SP_DTYPE_BF16 && tm->ndim == 2u && SpTensorShapeSpan(tm, sh, 0) &&
                   SpErgoEmitBf16Shard(writers, tp, out_name, raw, sh[0], sh[1], kBf16Proj[k].mode, kBf16Proj[k].tr);
        }
    for (k = 0u; k < sizeof(kMoeRaw) / sizeof(kMoeRaw[0]); ++k)
        if (strcmp(rest, kMoeRaw[k].src) == 0)
        {
            snprintf(out_name, sizeof(out_name), "layers.%u.%s", layer, kMoeRaw[k].dst);
            return tm->dtype == kMoeRaw[k].dt && tm->ndim == kMoeRaw[k].ndim && SpTensorShapeSpan(tm, sh, 0) &&
                   SpErgoEmitAxis0Raw(writers, tp, out_name, kMoeRaw[k].kind, raw, sh[0], sh[1], kMoeRaw[k].ndim == 3u ? sh[2] : 1u, kMoeRaw[k].ndim, kMoeRaw[k].eb);
        }
    return true;
}

static int SpCmdPackErgo(int argc, char **argv)
{
    const char *source_dir = 0, *out_dir = 0, *pack_name = "ergo";
    uint32_t tp = 16u, r;
    int i;
    SpCheckpoint ckpt;
    SpRankWriter *writers = 0;
    size_t ti;
    bool ok = true, aok = true;
    memset(&ckpt, 0, sizeof(ckpt));
    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) pack_name = argv[++i];
        else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc) aok = aok && SpParseArgU32(argv[++i], &tp);
        else { fprintf(stderr, "sparkpipe_pack pack-ergo: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!aok || !source_dir || !out_dir || !SpIsSafeName(pack_name) || tp == 0u || tp > SP_MAX_TP_DEGREE || (256u % tp) != 0u)
    {
        fprintf(stderr, "usage: sparkpipe_pack pack-ergo --source <dir> --out <dir> [--tp 16] [--name ergo]\n");
        return 2;
    }
    if (!SpCheckpointLoad(source_dir, &ckpt) || !SpMakeDirs(out_dir)) { SpCheckpointDestroy(&ckpt); return 1; }
    writers = (SpRankWriter *)calloc(tp, sizeof(*writers));
    if (writers == 0) { SpCheckpointDestroy(&ckpt); return 1; }
    for (r = 0u; r < tp; ++r)
    {
        int nf = snprintf(writers[r].final_path, sizeof(writers[r].final_path), "%s/%s.mxfp4.tp%u.rank%u.sp", out_dir, pack_name, tp, r);
        int np = snprintf(writers[r].payload_path, sizeof(writers[r].payload_path), "%s/%s.mxfp4.tp%u.rank%u.sp.payload", out_dir, pack_name, tp, r);
        writers[r].rank = r;
        if (nf <= 0 || (size_t)nf >= sizeof(writers[r].final_path) || np <= 0 || (size_t)np >= sizeof(writers[r].payload_path) ||
            (writers[r].payload_fp = fopen(writers[r].payload_path, "wb")) == 0) { ok = false; break; }
    }
    for (ti = 0u; ok && ti < ckpt.tensor_count; ++ti)
        ok = SpErgoPackOneTensor(writers, tp, &ckpt, &ckpt.tensors[ti]);
    for (r = 0u; r < tp; ++r)
    {
        if (ok)
        {
            char cfg[512];
            snprintf(cfg, sizeof(cfg),
                "{\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":8192,\"layers\":64,\"full_layers\":16,"
                "\"vocab_rows\":%u,\"dense_rows\":%u,\"shared_rows\":%u,\"sliding_window\":512,"
                "\"experts\":256,\"local_experts\":%u,\"expert_first\":%u,\"top_k\":8,\"moe_intermediate\":4096}",
                tp, r, 262144u / tp, 32768u / tp, 8192u / tp, 256u / tp, r * (256u / tp));
            ok = SpWriterFinalizeWithConfig(&writers[r], cfg, SP_CODEC_MXFP4);
            if (ok) printf("WROTE %s tensors=%zu\n", writers[r].final_path, writers[r].entry_count);
        }
        if (!ok) SpWriterCleanupPayload(&writers[r]);
        free(writers[r].entries);
    }
    free(writers);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}

static int SpCmdPackErgoDspark(int argc, char **argv)
{
    const char *source_dir = 0, *target_dir = 0, *out_dir = 0, *pack_name = "ergodspark";
    int i, nc, nf, np;
    SpCheckpoint draft_ckpt, target_ckpt;
    SpRankWriter w;
    char cfg_path[SP_PATH_CAP], *cfg_raw = 0, *cfg_wrap = 0;
    size_t cfg_len = 0u, wlen = 0u, wcap = 0u, ti;
    bool ok;
    memset(&draft_ckpt, 0, sizeof(draft_ckpt));
    memset(&target_ckpt, 0, sizeof(target_ckpt));
    memset(&w, 0, sizeof(w));
    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--target") == 0 && i + 1 < argc) target_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) pack_name = argv[++i];
        else { fprintf(stderr, "sparkpipe_pack pack-ergo-dspark: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!source_dir || !target_dir || !out_dir || !SpIsSafeName(pack_name))
    {
        fprintf(stderr, "usage: sparkpipe_pack pack-ergo-dspark --source <drafter_dir> --target <ergo_dir> --out <dir> [--name ergodspark]\n");
        return 2;
    }
    nc = snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", source_dir);
    nf = snprintf(w.final_path, sizeof(w.final_path), "%s/%s.bf16.tp1.rank0.sp", out_dir, pack_name);
    np = snprintf(w.payload_path, sizeof(w.payload_path), "%s/%s.bf16.tp1.rank0.sp.payload", out_dir, pack_name);
    if (nc <= 0 || (size_t)nc >= sizeof(cfg_path) || nf <= 0 || (size_t)nf >= sizeof(w.final_path) || np <= 0 || (size_t)np >= sizeof(w.payload_path) ||
        SparkReadEntireFile(cfg_path, &cfg_raw, &cfg_len) != SPARK_STATUS_OK || !SpValidateJsonObject(cfg_raw, cfg_len) ||
        !SpCheckpointLoad(source_dir, &draft_ckpt) || !SpCheckpointLoad(target_dir, &target_ckpt) || !SpMakeDirs(out_dir))
    {
        free(cfg_raw); SpCheckpointDestroy(&draft_ckpt); SpCheckpointDestroy(&target_ckpt); return 1;
    }
    w.payload_fp = fopen(w.payload_path, "wb");
    ok = (w.payload_fp != 0);
    if (ok)
    {
        const SpTensorMeta *emb = SpFindTensor(&target_ckpt, "tok_embeddings.weight");
        const SpTensorMeta *hd = SpFindTensor(&target_ckpt, "output.weight");
        ok = emb != 0 && hd != 0 && emb->ndim == 2u && hd->ndim == 2u &&
             emb->shape[0] > 0u && emb->shape[1] > 0u && hd->shape[0] > 0u && hd->shape[1] > 0u &&
             SpDflash2EmitTargetBf16(&w, &target_ckpt, emb, "target.embed") &&
             SpDflash2EmitTargetBf16(&w, &target_ckpt, hd, "target.head");
    }
    for (ti = 0u; ok && ti < draft_ckpt.tensor_count; ++ti)
    {
        const SpTensorMeta *tm = &draft_ckpt.tensors[ti];
        const char *kind = SpDflash2SrcKind(tm->dtype);
        uint32_t sh[SPARK_NAMED_PACK_MAX_SHAPE];
        uint64_t elems = 0u;
        ok = kind != 0 && tm->ndim > 0u && SpTensorShapeSpan(tm, sh, &elems) && elems > 0u &&
             SpWriterAppendEntry(&w, tm->name, kind, sh, tm->ndim,
                 draft_ckpt.shards[tm->shard_index].base + tm->data_begin, (size_t)(tm->data_end - tm->data_begin), false, 0.0f);
    }
    ok = ok && SpAppendStr(&cfg_wrap, &wlen, &wcap, "{\"checkpoint_config\":") &&
         SpAppendStr(&cfg_wrap, &wlen, &wcap, cfg_raw) && SpAppendStr(&cfg_wrap, &wlen, &wcap, "}");
    if (ok) ok = SpWriterFinalizeWithConfig(&w, cfg_wrap, SP_CODEC_BF16);
    if (!ok) SpWriterCleanupPayload(&w);
    if (ok) printf("WROTE %s tensors=%zu\n", w.final_path, w.entry_count);
    free(cfg_wrap); free(cfg_raw); free(w.entries);
    SpCheckpointDestroy(&draft_ckpt); SpCheckpointDestroy(&target_ckpt);
    return ok ? 0 : 1;
}

static bool SpMsEmitF32Norm(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src_name, const char *dst_name, uint32_t dim, float scale)
{
    const SpTensorMeta *tm = 0;
    const uint8_t *raw = SpNeedFloatRaw(ckpt, src_name, (uint64_t)dim, &tm);
    float *buf;
    uint32_t i, shape[1] = { dim };
    bool ok;
    if (!raw || !(buf = (float *)malloc((size_t)dim * sizeof(float)))) return false;
    for (i = 0u; i < dim; ++i) buf[i] = SpLoadElementF32(raw, tm->dtype, i) * scale;
    ok = SpWriterAppendEntry(w, dst_name, "f32", shape, 1u, buf, (size_t)dim * sizeof(float), false, 0.0f);
    free(buf);
    return ok;
}

static bool SpMsEmitResAb(SpRankWriter *w, const SpCheckpoint *ckpt, const char *src_name, const char *dst_name, uint32_t dim)
{
    const SpTensorMeta *tm = 0;
    const uint8_t *raw = SpNeedFloatRaw(ckpt, src_name, (uint64_t)dim, &tm);
    float *ab;
    uint32_t i, shape[2] = { 2u, dim };
    bool ok;
    if (!raw || !(ab = (float *)malloc(2u * (size_t)dim * sizeof(float)))) return false;
    for (i = 0u; i < dim; ++i)
    {
        const double gv = (double)SpLoadElementF32(raw, tm->dtype, i) / 0.3;
        const double beta = 1.0 / (1.0 + exp(-gv));
        const double one_m_beta = 1.0 / (1.0 + exp(gv));
        const double sq = one_m_beta * (1.0 + beta);
        ab[i] = (float)sqrt(sq > 1.0e-3 ? sq : 1.0e-3);
        ab[dim + i] = (float)beta;
    }
    ok = SpWriterAppendEntry(w, dst_name, "f32", shape, 2u, ab, 2u * (size_t)dim * sizeof(float), false, 0.0f);
    free(ab);
    return ok;
}

static bool SpMsEmitQkvGate(SpRankWriter *w, const SpCheckpoint *ckpt, uint32_t layer, uint32_t rank, uint32_t tp)
{
    char nq[SP_NAME_CAP], nk[SP_NAME_CAP], nv[SP_NAME_CAP], ng[SP_NAME_CAP], dst_n[SP_NAME_CAP];
    const uint32_t H = 8192u, q_r = 8192u / tp, kv_r = 1024u / tp, total_r = 2u * q_r + 2u * kv_r;
    uint16_t *buf = (uint16_t *)malloc((size_t)total_r * H * sizeof(uint16_t));
    uint32_t shape[2] = { total_r, H };
    bool ok;
    if (!buf) return false;
    snprintf(nq, sizeof(nq), "model.language_model.layers.%u.self_attn.q_proj.weight", layer);
    snprintf(nk, sizeof(nk), "model.language_model.layers.%u.self_attn.k_proj.weight", layer);
    snprintf(nv, sizeof(nv), "model.language_model.layers.%u.self_attn.v_proj.weight", layer);
    snprintf(ng, sizeof(ng), "model.language_model.layers.%u.self_attn.gate_proj.weight", layer);
    snprintf(dst_n, sizeof(dst_n), "layers.%u.self_attn.qkv_gate_proj", layer);
    ok = SpR1CopyBf16Rows(ckpt, nq, 8192u, H, rank * q_r, q_r, buf) &&
         SpR1CopyBf16Rows(ckpt, nk, 1024u, H, rank * kv_r, kv_r, buf + (size_t)q_r * H) &&
         SpR1CopyBf16Rows(ckpt, nv, 1024u, H, rank * kv_r, kv_r, buf + (size_t)(q_r + kv_r) * H) &&
         SpR1CopyBf16Rows(ckpt, ng, 8192u, H, rank * q_r, q_r, buf + (size_t)(q_r + 2u * kv_r) * H) &&
         SpWriterAppendEntry(w, dst_n, "bf16", shape, 2u, buf, (size_t)total_r * H * sizeof(uint16_t), false, 0.0f);
    free(buf);
    return ok;
}

static bool SpMsEmitExperts(SpRankWriter *w, const SpCheckpoint *ckpt, uint32_t layer, uint32_t rank, uint32_t tp)
{
    char ngu[SP_NAME_CAP], ndn[SP_NAME_CAP], n1[SP_NAME_CAP], n3[SP_NAME_CAP], n2[SP_NAME_CAP];
    const uint32_t loc = 256u / tp, e0 = rank * loc, M = 4096u, I = 4096u;
    const bool is_bf16 = (layer == 0u || layer == 61u);
    const SpTensorMeta *tgu, *tdn;
    snprintf(ngu, sizeof(ngu), "model.language_model.layers.%u.mlp.experts.gate_up_proj", layer);
    snprintf(ndn, sizeof(ndn), "model.language_model.layers.%u.mlp.experts.down_proj", layer);
    snprintf(n1, sizeof(n1), "layers.%u.mlp.w1", layer);
    snprintf(n3, sizeof(n3), "layers.%u.mlp.w3", layer);
    snprintf(n2, sizeof(n2), "layers.%u.mlp.w2", layer);
    tgu = SpNeedTensor(ckpt, ngu); tdn = SpNeedTensor(ckpt, ndn);
    if (!tgu || !tdn) return false;
    if (is_bf16)
    {
        const size_t half_b = (size_t)I * M * sizeof(uint16_t), e_b = 2u * half_b;
        const uint8_t *gu_raw = tgu->dtype == SP_DTYPE_BF16 ? SpRawBytes(ckpt, tgu, 256ull * e_b) : 0;
        const uint8_t *dn_raw = tdn->dtype == SP_DTYPE_BF16 ? SpRawBytes(ckpt, tdn, 256ull * half_b) : 0;
        uint8_t *w1 = (uint8_t *)malloc((size_t)loc * half_b);
        uint8_t *w3 = (uint8_t *)malloc((size_t)loc * half_b);
        uint32_t e, sh[3] = { loc, I, M };
        bool ok;
        if (!gu_raw || !dn_raw || !w1 || !w3) { free(w1); free(w3); return false; }
        for (e = 0u; e < loc; ++e)
        {
            memcpy(w1 + (size_t)e * half_b, gu_raw + (size_t)(e0 + e) * e_b, half_b);
            memcpy(w3 + (size_t)e * half_b, gu_raw + (size_t)(e0 + e) * e_b + half_b, half_b);
        }
        ok = SpWriterAppendEntry(w, n1, "bf16", sh, 3u, w1, (size_t)loc * half_b, false, 0.0f) &&
             SpWriterAppendEntry(w, n3, "bf16", sh, 3u, w3, (size_t)loc * half_b, false, 0.0f) &&
             SpWriterAppendEntry(w, n2, "bf16", sh, 3u, dn_raw + (size_t)e0 * half_b, (size_t)loc * half_b, false, 0.0f);
        free(w1); free(w3);
        return ok;
    }
    {
        char ngus[SP_NAME_CAP], ngus2[SP_NAME_CAP], ndns[SP_NAME_CAP], ndns2[SP_NAME_CAP], ns1[SP_NAME_CAP], ns3[SP_NAME_CAP], ns2[SP_NAME_CAP];
        const SpTensorMeta *tgus, *tgus2, *tdns, *tdns2;
        const size_t half_b = (size_t)I * (M / 2u), sc_half_b = (size_t)I * (M / 16u), sc_blob_b = (size_t)loc * sizeof(float) + (size_t)loc * sc_half_b;
        const uint8_t *gu_raw, *dn_raw, *gus_raw, *dns_raw, *gus2_b, *dns2_b;
        uint8_t *w1 = (uint8_t *)malloc((size_t)loc * half_b), *w3 = (uint8_t *)malloc((size_t)loc * half_b);
        uint8_t *s1 = (uint8_t *)malloc(sc_blob_b), *s3 = (uint8_t *)malloc(sc_blob_b), *s2 = (uint8_t *)malloc(sc_blob_b);
        uint32_t e, sh_w[3] = { loc, I, M / 2u }, sh_s[1] = { (uint32_t)sc_blob_b };
        bool ok;
        snprintf(ngus, sizeof(ngus), "model.language_model.layers.%u.mlp.experts.gate_up_proj_weight_scale", layer);
        snprintf(ngus2, sizeof(ngus2), "model.language_model.layers.%u.mlp.experts.gate_up_proj_weight_scale_2", layer);
        snprintf(ndns, sizeof(ndns), "model.language_model.layers.%u.mlp.experts.down_proj_weight_scale", layer);
        snprintf(ndns2, sizeof(ndns2), "model.language_model.layers.%u.mlp.experts.down_proj_weight_scale_2", layer);
        snprintf(ns1, sizeof(ns1), "layers.%u.mlp.w1_scale", layer); snprintf(ns3, sizeof(ns3), "layers.%u.mlp.w3_scale", layer); snprintf(ns2, sizeof(ns2), "layers.%u.mlp.w2_scale", layer);
        tgus = SpNeedTensor(ckpt, ngus); tgus2 = SpNeedTensor(ckpt, ngus2); tdns = SpNeedTensor(ckpt, ndns); tdns2 = SpNeedTensor(ckpt, ndns2);
        gu_raw = tgu->dtype == SP_DTYPE_U8 ? SpRawBytes(ckpt, tgu, 256ull * 2u * half_b) : 0;
        dn_raw = tdn->dtype == SP_DTYPE_U8 ? SpRawBytes(ckpt, tdn, 256ull * half_b) : 0;
        gus_raw = (tgus && tgus->dtype == SP_DTYPE_U8) ? SpRawBytes(ckpt, tgus, 256ull * 2u * sc_half_b) : 0;
        dns_raw = (tdns && tdns->dtype == SP_DTYPE_U8) ? SpRawBytes(ckpt, tdns, 256ull * sc_half_b) : 0;
        gus2_b = SpTensorTypedRaw(ckpt, tgus2, 512u, false);
        dns2_b = SpTensorTypedRaw(ckpt, tdns2, 256u, false);
        if (!gu_raw || !dn_raw || !gus_raw || !dns_raw || !gus2_b || !dns2_b || !w1 || !w3 || !s1 || !s3 || !s2)
        {
            free(w1); free(w3); free(s1); free(s3); free(s2);
            return false;
        }
        for (e = 0u; e < loc; ++e)
        {
            const size_t ge = (size_t)(e0 + e), gs_idx = ge + ge, gu_e_b = half_b + half_b, sc_e_b = sc_half_b + sc_half_b;
            const float g1 = SpLoadElementF32(gus2_b, tgus2->dtype, gs_idx);
            const float g3 = SpLoadElementF32(gus2_b, tgus2->dtype, gs_idx + 1u);
            const float g2 = SpLoadElementF32(dns2_b, tdns2->dtype, ge);
            memcpy(w1 + (size_t)e * half_b, gu_raw + ge * gu_e_b, half_b);
            memcpy(w3 + (size_t)e * half_b, gu_raw + ge * gu_e_b + half_b, half_b);
            memcpy(s1 + (size_t)e * sizeof(float), &g1, sizeof(float));
            memcpy(s3 + (size_t)e * sizeof(float), &g3, sizeof(float));
            memcpy(s2 + (size_t)e * sizeof(float), &g2, sizeof(float));
            memcpy(s1 + (size_t)loc * sizeof(float) + (size_t)e * sc_half_b, gus_raw + ge * sc_e_b, sc_half_b);
            memcpy(s3 + (size_t)loc * sizeof(float) + (size_t)e * sc_half_b, gus_raw + ge * sc_e_b + sc_half_b, sc_half_b);
            memcpy(s2 + (size_t)loc * sizeof(float) + (size_t)e * sc_half_b, dns_raw + ge * sc_half_b, sc_half_b);
        }
        ok = SpWriterAppendEntry(w, n1, "u8", sh_w, 3u, w1, (size_t)loc * half_b, false, 0.0f) &&
             SpWriterAppendEntry(w, ns1, "u8", sh_s, 1u, s1, sc_blob_b, false, 0.0f) &&
             SpWriterAppendEntry(w, n3, "u8", sh_w, 3u, w3, (size_t)loc * half_b, false, 0.0f) &&
             SpWriterAppendEntry(w, ns3, "u8", sh_s, 1u, s3, sc_blob_b, false, 0.0f) &&
             SpWriterAppendEntry(w, n2, "u8", sh_w, 3u, dn_raw + (size_t)e0 * half_b, (size_t)loc * half_b, false, 0.0f) &&
             SpWriterAppendEntry(w, ns2, "u8", sh_s, 1u, s2, sc_blob_b, false, 0.0f);
        free(w1); free(w3); free(s1); free(s3); free(s2);
        return ok;
    }
}

static bool SpMsPackRank(const SpCheckpoint *ckpt, const char *out_dir, const char *pack_name, uint32_t tp, uint32_t rank)
{
    SpRankWriter w;
    char cfg[512], sn[SP_NAME_CAP], dn[SP_NAME_CAP];
    const uint32_t H = 8192u, M = 4096u, V = 202048u, vr = V / tp;
    uint32_t l;
    int n1, n2;
    bool ok;
    memset(&w, 0, sizeof(w));
    w.rank = rank;
    n1 = snprintf(w.final_path, sizeof(w.final_path), "%s/%s.nvfp4.tp%u.rank%02u.sp", out_dir, pack_name, tp, rank);
    n2 = snprintf(w.payload_path, sizeof(w.payload_path), "%s/%s.nvfp4.tp%u.rank%02u.sp.payload", out_dir, pack_name, tp, rank);
    if (n1 <= 0 || (size_t)n1 >= sizeof(w.final_path) || n2 <= 0 || (size_t)n2 >= sizeof(w.payload_path)) return false;
    w.payload_fp = fopen(w.payload_path, "wb");
    if (!w.payload_fp) return false;
    ok = SpInk2EmitBf16RowSlice(&w, ckpt, "model.language_model.embed_tokens.weight", "embed", V, H, rank * vr, vr) &&
         SpMsEmitF32Norm(&w, ckpt, "model.language_model.norm.weight", "head_norm", H, 1.0f) &&
         SpInk2EmitBf16RowSlice(&w, ckpt, "lm_head.weight", "head", V, H, rank * vr, vr);
    for (l = 0u; ok && l < 62u; ++l)
    {
        snprintf(sn, sizeof(sn), "model.language_model.layers.%u.input_layernorm.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.input_layernorm", l);
        ok = ok && SpMsEmitF32Norm(&w, ckpt, sn, dn, H, 1.0f);
        snprintf(sn, sizeof(sn), "model.language_model.layers.%u.pre_feedforward_layernorm.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.pre_ffn_norm", l);
        ok = ok && SpMsEmitF32Norm(&w, ckpt, sn, dn, H, 1.0f);
        snprintf(sn, sizeof(sn), "model.language_model.layers.%u.mlp.pre_expert_norm.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.pre_expert_norm", l);
        ok = ok && SpMsEmitF32Norm(&w, ckpt, sn, dn, M, 1.0f);
        snprintf(sn, sizeof(sn), "model.language_model.layers.%u.mlp.experts.post_expert_norm.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.post_expert_norm", l);
        ok = ok && SpMsEmitF32Norm(&w, ckpt, sn, dn, M, 1.0f);
        snprintf(sn, sizeof(sn), "model.language_model.layers.%u.post_feedforward_layernorm.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.post_ffn_norm", l);
        ok = ok && SpMsEmitF32Norm(&w, ckpt, sn, dn, H, 1.0f);
        snprintf(sn, sizeof(sn), "model.language_model.layers.%u.post_attention_residual_gate.gate", l);
        snprintf(dn, sizeof(dn), "layers.%u.attn_res_ab", l);
        ok = ok && SpMsEmitResAb(&w, ckpt, sn, dn, H);
        snprintf(sn, sizeof(sn), "model.language_model.layers.%u.post_feedforward_residual_gate.gate", l);
        snprintf(dn, sizeof(dn), "layers.%u.ffn_res_ab", l);
        ok = ok && SpMsEmitResAb(&w, ckpt, sn, dn, H);
        ok = ok && SpMsEmitQkvGate(&w, ckpt, l, rank, tp);
        snprintf(sn, sizeof(sn), "model.language_model.layers.%u.self_attn.o_proj.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.self_attn.o_proj", l);
        ok = ok && SpR1EmitBf16Cols(&w, ckpt, sn, dn, H, H, rank * (H / tp), H / tp);
        snprintf(sn, sizeof(sn), "model.language_model.layers.%u.mlp.gate.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.mlp.router_w", l);
        ok = ok && SpMsEmitF32Norm(&w, ckpt, sn, dn, 256u * H, 0.17677669529663687f);
        snprintf(sn, sizeof(sn), "model.language_model.layers.%u.mlp.gate.e_score_correction_bias", l);
        snprintf(dn, sizeof(dn), "layers.%u.mlp.router_bias", l);
        ok = ok && SpMsEmitF32Norm(&w, ckpt, sn, dn, 256u, 1.0f);
        snprintf(sn, sizeof(sn), "model.language_model.layers.%u.mlp.pre_expert_proj.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.mlp.pre_expert_proj", l);
        ok = ok && SpInk2EmitBf16RowSlice(&w, ckpt, sn, dn, M, H, rank * (M / tp), M / tp);
        snprintf(sn, sizeof(sn), "model.language_model.layers.%u.mlp.post_expert_proj.weight", l);
        snprintf(dn, sizeof(dn), "layers.%u.mlp.post_expert_proj", l);
        ok = ok && SpInk2EmitBf16RowSlice(&w, ckpt, sn, dn, H, M, rank * (H / tp), H / tp);
        ok = ok && SpMsEmitExperts(&w, ckpt, l, rank, tp);
    }
    snprintf(cfg, sizeof(cfg),
        "{\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":8192,\"layers\":62,\"vocab\":202048,\"heads\":128,\"kv_heads\":16,\"head_dim\":64,\"sliding_window\":2048,\"moe_hidden\":4096,\"moe_inter\":4096,\"experts\":256,\"top_k\":8}",
        tp, rank);
    if (ok) ok = SpWriterFinalizeWithConfig(&w, cfg, SP_CODEC_NVFP4);
    if (!ok) SpWriterCleanupPayload(&w);
    if (ok) printf("WROTE %s tensors=%zu\n", w.final_path, w.entry_count);
    free(w.entries);
    return ok;
}

static int SpCmdPackMuseSpark(int argc, char **argv)
{
    const char *source_dir = 0, *out_dir = 0, *pack_name = "musespark";
    uint32_t tp = 16u;
    int32_t single_rank = -1;
    int i;
    SpCheckpoint ckpt;
    bool ok = true, aok = true;
    memset(&ckpt, 0, sizeof(ckpt));
    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) pack_name = argv[++i];
        else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc) aok = aok && SpParseArgU32(argv[++i], &tp);
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) aok = aok && SpParseRankArg(argv[++i], &single_rank);
        else { fprintf(stderr, "sparkpipe_pack pack-muse-spark: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!aok || !source_dir || !out_dir || (tp != 16u && tp != 1u) || single_rank >= (int32_t)tp || !SpIsSafeName(pack_name))
    {
        fprintf(stderr, "usage: sparkpipe_pack pack-muse-spark --source <dir> --out <dir> [--tp 16] [--rank R] [--name <prefix>]\n");
        return 2;
    }
    if (!SpCheckpointLoad(source_dir, &ckpt)) return 1;
    if (!SpMakeDirs(out_dir)) { SpCheckpointDestroy(&ckpt); return 1; }
    if (single_rank >= 0) ok = SpMsPackRank(&ckpt, out_dir, pack_name, tp, (uint32_t)single_rank);
    else for (uint32_t r = 0u; ok && r < tp; ++r) ok = SpMsPackRank(&ckpt, out_dir, pack_name, tp, r);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}

static int SpCmdPackMuseSparkDrafter(int argc, char **argv)
{
    const char *source_dir = 0, *target_dir = 0, *out_dir = 0, *pack_name = "musesparkdraft";
    int i, nc, nf, np;
    char cfg_path[SP_PATH_CAP], *cfg_raw = 0, *cfg_wrap = 0;
    size_t cfg_len = 0u, wlen = 0u, wcap = 0u, ti;
    SpCheckpoint draft_ckpt, target_ckpt;
    SpRankWriter w;
    bool has_head = false, ok = true;
    memset(&draft_ckpt, 0, sizeof(draft_ckpt)); memset(&target_ckpt, 0, sizeof(target_ckpt)); memset(&w, 0, sizeof(w));
    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--target-source") == 0 && i + 1 < argc) target_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) pack_name = argv[++i];
        else { fprintf(stderr, "sparkpipe_pack pack-muse-spark-drafter: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!source_dir || !target_dir || !out_dir || !SpIsSafeName(pack_name))
    {
        fprintf(stderr, "usage: sparkpipe_pack pack-muse-spark-drafter --source <dir> --target-source <dir> --out <dir> [--name <prefix>]\n");
        return 2;
    }
    nc = snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", source_dir);
    nf = snprintf(w.final_path, sizeof(w.final_path), "%s/%s.bf16.tp1.rank0.sp", out_dir, pack_name);
    np = snprintf(w.payload_path, sizeof(w.payload_path), "%s/%s.bf16.tp1.rank0.sp.payload", out_dir, pack_name);
    if (nc <= 0 || (size_t)nc >= sizeof(cfg_path) || nf <= 0 || (size_t)nf >= sizeof(w.final_path) || np <= 0 || (size_t)np >= sizeof(w.payload_path) ||
        SparkReadEntireFile(cfg_path, &cfg_raw, &cfg_len) != SPARK_STATUS_OK || !SpValidateJsonObject(cfg_raw, cfg_len) ||
        !SpCheckpointLoad(source_dir, &draft_ckpt) || !SpCheckpointLoad(target_dir, &target_ckpt) || !SpMakeDirs(out_dir))
    {
        free(cfg_raw); SpCheckpointDestroy(&draft_ckpt); SpCheckpointDestroy(&target_ckpt); return 1;
    }
    w.payload_fp = fopen(w.payload_path, "wb");
    ok = (w.payload_fp != 0);
    for (ti = 0u; ok && ti < draft_ckpt.tensor_count; ++ti)
    {
        const SpTensorMeta *tm = &draft_ckpt.tensors[ti];
        const uint8_t *raw = draft_ckpt.shards[tm->shard_index].base + tm->data_begin;
        uint32_t sh[SPARK_NAMED_PACK_MAX_SHAPE];
        const char *kind = tm->dtype == SP_DTYPE_I64 ? "i64" : (tm->dtype == SP_DTYPE_F32 ? "f32" : (tm->dtype == SP_DTYPE_BF16 ? "bf16" : 0));
        if (strcmp(tm->name, "lm_head.weight") == 0) has_head = true;
        ok = kind != 0 && SpTensorShapeSpan(tm, sh, 0) &&
             SpWriterAppendEntry(&w, tm->name, kind, sh, tm->ndim, raw, (size_t)(tm->data_end - tm->data_begin), false, 0.0f);
    }
    ok = ok && SpInk2EmitBf16RowSlice(&w, &target_ckpt, "model.language_model.embed_tokens.weight", "target.embed", 202048u, 8192u, 0u, 202048u);
    if (ok && !has_head) ok = SpInk2EmitBf16RowSlice(&w, &target_ckpt, "lm_head.weight", "target.head", 202048u, 8192u, 0u, 202048u);
    ok = ok && SpAppendStr(&cfg_wrap, &wlen, &wcap, "{\"checkpoint_config\":") &&
         SpAppendStr(&cfg_wrap, &wlen, &wcap, cfg_raw) && SpAppendStr(&cfg_wrap, &wlen, &wcap, "}");
    if (ok) ok = SpWriterFinalizeWithConfig(&w, cfg_wrap, SP_CODEC_BF16);
    if (!ok) SpWriterCleanupPayload(&w);
    if (ok) printf("WROTE %s tensors=%zu\n", w.final_path, w.entry_count);
    free(cfg_raw); free(cfg_wrap); free(w.entries);
    SpCheckpointDestroy(&draft_ckpt); SpCheckpointDestroy(&target_ckpt);
    return ok ? 0 : 1;
}

#include "sparkpipe_pack_raon1.h"
#include "sparkpipe_pack_inkling2.h"
#include "sparkpipe_pack_mistral4.h"
#include "sparkpipe_pack_ernie55.h"
#include "sparkpipe_pack_gigachat4.h"
#include "sparkpipe_pack_hy4_flash.h"
#include "sparkpipe_pack_beam.h"
#include "sparkpipe_pack_keye_vl.h"
#include "sparkpipe_pack_qwen4.h"
#include "sparkpipe_pack_ling.h"

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        fprintf(stderr, "usage: sparkpipe_pack <inspect|verify|pack|pack-ergo|pack-ergo-dspark|pack-muse-spark|pack-muse-spark-drafter|pack-minimax-m3|pack-minimax-m3-dflash2|pack-dflash2|pack-qwen4|pack-qwen38|pack-ling|pack-nemotron|pack-nemotron-sigma|pack-raon1|pack-inkling2|pack-mistral4|pack-mistral4-dspark|pack-ernie55|pack-ernie55-dspark|pack-gigachat4|pack-gigachat4-mtp|pack-hy4-flash|pack-beam|pack-keye-vl> [options]\n");
        return 2;
    }
    if (strcmp(argv[1], "inspect") == 0) return SpCmdInspect(argc - 2, argv + 2);
    if (strcmp(argv[1], "verify") == 0) return SpCmdVerify(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack") == 0) return SpCmdPack(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-ergo") == 0) return SpCmdPackErgo(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-ergo-dspark") == 0) return SpCmdPackErgoDspark(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-muse-spark") == 0) return SpCmdPackMuseSpark(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-muse-spark-drafter") == 0) return SpCmdPackMuseSparkDrafter(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-minimax-m3") == 0) return SpCmdPackMinimaxM3(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-minimax-m3-dflash2") == 0) return SpCmdPackMinimaxM3Dflash2(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-dflash2") == 0) return SpCmdPackDflash2(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-qwen4") == 0 || strcmp(argv[1], "pack-qwen38") == 0) return SpCmdPackQwen4(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-ling") == 0) return SpCmdPackLing(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-nemotron") == 0) return SpCmdPackNemotron(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-nemotron-sigma") == 0) return SpCmdPackNemotronSigma(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-raon1") == 0) return SpCmdPackRaon1(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-inkling2") == 0) return SpCmdPackInkling2(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-mistral4") == 0) return SpCmdPackMistral4(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-mistral4-dspark") == 0) return SpCmdPackMistral4Dspark(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-ernie55") == 0) return SpCmdPackErnie55(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-ernie55-dspark") == 0) return SpCmdPackErnie55Dspark(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-gigachat4") == 0) return SpCmdPackGigaChat4(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-gigachat4-mtp") == 0) return SpCmdPackGigaChat4Mtp(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-hy4-flash") == 0) return SpCmdPackHy4Flash(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-beam") == 0) return SpCmdPackBeam(argc - 2, argv + 2);
    if (strcmp(argv[1], "pack-keye-vl") == 0) return SpCmdPackKeyeVl(argc - 2, argv + 2);
    fprintf(stderr, "sparkpipe_pack: unknown subcommand '%s'\n", argv[1]);
    return 2;
}
