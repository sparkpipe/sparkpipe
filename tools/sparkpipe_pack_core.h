#pragma once

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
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
#include "sparkpipe/spark_weight_codec.h"

#define SpBf16ToF32 SpBfFloat
#define SpF32ToBf16 SpToBf
#define SpFp8E4M3ToF32 SpFpQuarter
#define SpF32ToFp8E4M3 SpToQuarter
#define SpF32ToUe8m0 SpToExp
#define SpUe8m0ToF32 SpExpFloat
#define SpF32ToFp4E2M1 SpToNib
#define SpR1JsonU32 SpRaonUint
#define SpR1JsonF32 SpRaonFlt
#define SpR1CopyBf16Rows SpRaonCopy
#define SpR1EmitBf16Rows SpRaonRows
#define SpInk2EmitBf16RowSlice SpInkSlice
#define SpR1EmitBf16Cols SpRaonCols
#define SpR1EmitF32 SpRaonOutFlt
#define SpE55EmitDsaKvB SpErnieKv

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

typedef enum SpCodec {
	SP_CODEC_BF16 = 0,
	SP_CODEC_FP8_E4M3 = 1,
	SP_CODEC_MXFP8 = 2,
	SP_CODEC_MXFP4 = 3,
	SP_CODEC_NVFP4 = 4
} SpCodec;

typedef enum SpSrcDtype {
	SP_DTYPE_UNKNOWN = 0,
	SP_DTYPE_F32 = 1,
	SP_DTYPE_BF16 = 2,
	SP_DTYPE_F16 = 3,
	SP_DTYPE_F8_E4M3 = 4,
	SP_DTYPE_U8 = 5,
	SP_DTYPE_I32 = 6,
	SP_DTYPE_I64 = 7
} SpSrcDtype;

typedef enum SpShardMode {
	SP_SHARD_REPLICATED = 0,
	SP_SHARD_ROW = 1,
	SP_SHARD_COL = 2,
	SP_SHARD_GROUP_ROW = 3,
	SP_SHARD_AXIS0_3D = 4
} SpShardMode;

typedef struct SpMappedFile {
	char path[SP_PATH_CAP];
	char name[SP_NAME_CAP];
	int32_t fd;
	size_t file_size;
	const uint8_t *base;
	uint64_t data_offset;
	SparkJsonDocument header_doc;
} SpMappedFile;

typedef struct SpTensorMeta {
	char name[SP_NAME_CAP];
	size_t shard_index;
	SpSrcDtype dtype;
	uint32_t ndim;
	uint64_t shape[SP_MAX_SHAPE_DIMS];
	uint64_t data_begin;
	uint64_t data_end;
} SpTensorMeta;

typedef struct SpCheckpoint {
	SpMappedFile *shards;
	size_t shard_count;
	size_t shard_cap;
	SpTensorMeta *tensors;
	size_t tensor_count;
	size_t tensor_cap;
} SpCheckpoint;

typedef struct SpOutTensor {
	char name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	char kind[SPARK_NAMED_PACK_MAX_KIND_BYTES];
	uint64_t offset;
	uint64_t payload_size;
	uint32_t shape_count;
	uint32_t shape[SPARK_NAMED_PACK_MAX_SHAPE];
	bool has_global_scale;
	float global_scale;
} SpOutTensor;

typedef struct SpRankWriter {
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

typedef struct SpShardRule {
	char substr[SP_NAME_CAP];
	SpShardMode mode;
} SpShardRule;

typedef struct SpContract {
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

typedef struct SpSpan {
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
static float SpBfFloat(uint16_t raw)
{
    return SpFromU32Bits((uint32_t)raw << 16u);
}
static uint16_t SpToBf(float value)
{
    uint32_t bits = SpReadU32Bits(value);
    uint32_t exp = (bits >> 23u) & 0xffu;
    uint32_t frac = bits & 0x7fffffu;
    if (exp == 0xffu && frac)
    {
        return (uint16_t)((bits >> 16u) | 0x0040u);
    }
    uint32_t lsb = (bits >> 16u) & 1u;
    bits += 0x7fffu + lsb;
    return (uint16_t)(bits >> 16u);
}
static float SpHalfFloat(uint16_t raw)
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
static float SpFpQuarter(uint8_t raw)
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
    float val = ldexpf(1.0f + (float)mant / 8.0f, (int32_t)exp - 7);
    return sign ? -val : val;
}
static uint8_t SpToQuarter(float value)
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
    int32_t exp = 0;
    float frac = frexpf(abs_v, &exp);
    int32_t unbiased = exp - 1;
    if (unbiased < -6)
    {
        float scaled = ldexpf(abs_v, 9);
        int32_t q = (int32_t)nearbyintf(scaled);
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
    int32_t mant = (int32_t)nearbyintf(mant_f);
    int32_t biased = unbiased + 7;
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
static uint8_t SpToExp(float scale)
{
    if (!(scale > 0.0f) || isinf(scale) || isnan(scale))
    {
        return 0x7fu;
    }
    int32_t exp = 0;
    float frac = frexpf(scale, &exp);
    int32_t e = exp - 1;
    if (frac > 0.5f)
    {
        e += 1;
    }
    int32_t biased = e + 127;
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
static float SpExpFloat(uint8_t raw)
{
    return ldexpf(1.0f, (int32_t)raw - 127);
}
static uint8_t SpToNib(float value)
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
        return SpBfFloat(raw);
    }
    if (dtype == SP_DTYPE_F16)
    {
        uint16_t raw = 0u;
        memcpy(&raw, base + idx * sizeof(uint16_t), sizeof(raw));
        return SpHalfFloat(raw);
    }
    if (dtype == SP_DTYPE_F8_E4M3)
    {
        return SpFpQuarter(base[idx]);
    }
    if (dtype == SP_DTYPE_U8)
    {
        return (float)base[idx];
    }
    return 0.0f;
}

static int32_t SpCmpStrPtr(const void *a, const void *b)
{
    const char *const *sa = (const char *const *)a;
    const char *const *sb = (const char *const *)b;
    return strcmp(*sa, *sb);
}

static int32_t SpCmpTensorMeta(const void *a, const void *b)
{
    const SpTensorMeta *ta = (const SpTensorMeta *)a;
    const SpTensorMeta *tb = (const SpTensorMeta *)b;
    return strcmp(ta->name, tb->name);
}

static int32_t SpCmpSpan(const void *a, const void *b)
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


static bool SpJsonStr(const SparkJsonDocument *doc, int32_t tok, char *buf, uint32_t cap)
{
	uint32_t n = 0u;
	if (tok < 0 || SparkJsonDecodeToBuffer(doc, tok, buf, cap, &n) != SPARK_STATUS_OK || n >= cap)
		return false;
	buf[n] = '\0';
	return true;
}

static void *sp_vec_grow_alloc(void *ptr, size_t cnt, size_t *cap, size_t esz, size_t init_c)
{
	if (cnt < *cap)
		return ptr;
	const size_t nc = *cap == 0u ? init_c : *cap * 2u;
	void *g = realloc(ptr, nc * esz);
	if (g != 0)
		*cap = nc;
	return g;
}

static void sp_checkpoint_destroy(SpCheckpoint *ckpt)
{
	for (size_t i = 0u; i < ckpt->shard_count; ++i) {
		SparkJsonDocumentDestroy(&ckpt->shards[i].header_doc);
		if (ckpt->shards[i].base && ckpt->shards[i].file_size > 0u)
			(void)munmap((void *)ckpt->shards[i].base, ckpt->shards[i].file_size);
		if (ckpt->shards[i].fd >= 0)
			(void)close(ckpt->shards[i].fd);
	}
	free(ckpt->shards);
	free(ckpt->tensors);
	memset(ckpt, 0, sizeof(*ckpt));
}
#define SpCheckpointDestroy sp_checkpoint_destroy

static bool SpIsSafeName(const char *s)
{
	if (s == 0 || s[0] == '\0' || strcmp(s, ".") == 0 || strstr(s, "..") != 0)
		return false;
	for (const char *p = s; *p != '\0'; ++p)
		if (*p == '/' || *p == '\\' || (uint8_t)*p < 0x20u)
			return false;
	return true;
}

static bool SpParseArgU32(const char *s, uint32_t *out)
{
	char *ep = 0;
	if (s == 0 || s[0] == '\0' || s[0] == '-' || s[0] == '+')
		return false;
	errno = 0;
	const uint64_t v = strtoull(s, &ep, 10);
	if (errno != 0 || ep == s || *ep != '\0' || v > UINT32_MAX)
		return false;
	*out = (uint32_t)v;
	return true;
}

static bool SpParseRankArg(const char *s, int32_t *out)
{
	uint32_t rk = 0u;
	if (!SpParseArgU32(s, &rk) || rk > (uint32_t)INT32_MAX)
		return false;
	*out = (int32_t)rk;
	return true;
}

static bool SpMakeDirs(const char *path)
{
	char buf[SP_PATH_CAP];
	const size_t len = strlen(path);
	if (len == 0u || len >= sizeof(buf))
		return false;
	memcpy(buf, path, len + 1u);
	for (size_t i = 1u; i < len; ++i) {
		if (buf[i] != '/')
			continue;
		buf[i] = '\0';
		const bool ok = mkdir(buf, 0755) == 0 || errno == EEXIST;
		buf[i] = '/';
		if (!ok)
			return false;
	}
	return mkdir(buf, 0755) == 0 || errno == EEXIST;
}

static void SpWriterCleanupPayload(SpRankWriter *w);
static bool SpWriterFinalizeWithConfig(SpRankWriter *w, const char *config_json, SpCodec codec);
#include "sparkpipe_pack_arena.h"

static SpPackArena g_sp_core_ar;

static SpMappedFile *SpMapShardFile(SpCheckpoint *ckpt, const char *dir_path, const char *shard_name)
{
	char full_path[SP_PATH_CAP];
	struct stat st;
	if (!SpIsSafeName(shard_name)) {
		fprintf(stderr, "sparkpipe_pack: unsafe shard name %s\n", shard_name ? shard_name : "(null)");
		return 0;
	}
	if (SparkJoinPath(dir_path, shard_name, full_path, (uint32_t)sizeof(full_path)) != SPARK_STATUS_OK) {
		fprintf(stderr, "sparkpipe_pack: path too long for shard %s\n", shard_name);
		return 0;
	}
	const int32_t fd = open(full_path, O_RDONLY);
	if (fd < 0 || fstat(fd, &st) != 0 || st.st_size < (off_t)SP_ST_PREFIX_SIZE) {
		fprintf(stderr, "sparkpipe_pack: invalid safetensors file %s\n", full_path);
		if (fd >= 0)
			(void)close(fd);
		return 0;
	}
	void *mapped = mmap(0, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
	const uint64_t hdr_len = mapped != MAP_FAILED ? SpReadU64Le((const uint8_t *)mapped) : 0u;
	SpMappedFile *grown = (mapped != MAP_FAILED && hdr_len > 0u &&
		hdr_len <= (uint64_t)st.st_size - SP_ST_PREFIX_SIZE)
		? (SpMappedFile *)sp_vec_grow_alloc(ckpt->shards, ckpt->shard_count,
			&ckpt->shard_cap, sizeof(*grown), 8u) : 0;
	if (grown == 0) {
		fprintf(stderr, "sparkpipe_pack: corrupt safetensors header length in %s\n", full_path);
		if (mapped != MAP_FAILED)
			(void)munmap(mapped, (size_t)st.st_size);
		(void)close(fd);
		return 0;
	}
	ckpt->shards = grown;
	SpMappedFile *mf = &ckpt->shards[ckpt->shard_count++];
	memset(mf, 0, sizeof(*mf));
	(void)SparkCopyString(mf->path, (uint32_t)sizeof(mf->path), full_path);
	(void)SparkCopyString(mf->name, (uint32_t)sizeof(mf->name), shard_name);
	mf->fd = fd;
	mf->file_size = (size_t)st.st_size;
	mf->base = (const uint8_t *)mapped;
	mf->data_offset = SP_ST_PREFIX_SIZE + hdr_len;
	return mf;
}

static bool SpReadOffsets(const SparkJsonDocument *doc, int32_t offs_tok,
	uint64_t max_off, uint64_t out[2])
{
	if (offs_tok < 0 || SparkJsonGetArrayElementCount(doc, offs_tok) != 2u)
		return false;
	const int32_t t0 = SparkJsonGetArrayElement(doc, offs_tok, 0u);
	const int32_t t1 = SparkJsonGetArrayElement(doc, offs_tok, 1u);
	if (SparkJsonGetUInt64(doc, t0, &out[0]) != SPARK_STATUS_OK ||
		SparkJsonGetUInt64(doc, t1, &out[1]) != SPARK_STATUS_OK)
		return false;
	return out[0] <= out[1] && out[1] <= max_off;
}

static bool SpAddShardTensor(SpCheckpoint *ckpt, size_t shard_idx, const char *tname, int32_t val_tok)
{
	const SpMappedFile *mf = &ckpt->shards[shard_idx];
	const SparkJsonDocument *doc = &mf->header_doc;
	const int32_t dtype_tok = SparkJsonFindObjectMember(doc, val_tok, "dtype");
	const int32_t shape_tok = SparkJsonFindObjectMember(doc, val_tok, "shape");
	const int32_t offs_tok = SparkJsonFindObjectMember(doc, val_tok, "data_offsets");
	char dtype_str[32];
	uint64_t offs[2] = { 0u, 0u };
	if (shape_tok < 0 || !SpJsonStr(doc, dtype_tok, dtype_str, (uint32_t)sizeof(dtype_str))) {
		fprintf(stderr, "sparkpipe_pack: malformed tensor entry in %s\n", mf->path);
		return false;
	}
	if (!SpReadOffsets(doc, offs_tok, (uint64_t)mf->file_size - mf->data_offset, offs)) {
		fprintf(stderr, "sparkpipe_pack: out-of-range data_offsets for %s in %s\n", tname, mf->name);
		return false;
	}
	const uint32_t ndim = SparkJsonGetArrayElementCount(doc, shape_tok);
	SpTensorMeta *grown = ndim <= SP_MAX_SHAPE_DIMS
		? (SpTensorMeta *)sp_vec_grow_alloc(ckpt->tensors, ckpt->tensor_count,
			&ckpt->tensor_cap, sizeof(*grown), 64u) : 0;
	if (grown == 0)
		return false;
	ckpt->tensors = grown;
	SpTensorMeta *tm = &ckpt->tensors[ckpt->tensor_count++];
	memset(tm, 0, sizeof(*tm));
	(void)SparkCopyString(tm->name, (uint32_t)sizeof(tm->name), tname);
	tm->shard_index = shard_idx;
	tm->dtype = SpParseSrcDtype(dtype_str);
	tm->ndim = ndim;
	for (uint32_t d = 0u; d < ndim; ++d) {
		const int32_t dt = SparkJsonGetArrayElement(doc, shape_tok, d);
		if (dt < 0 || SparkJsonGetUInt64(doc, dt, &tm->shape[d]) != SPARK_STATUS_OK)
			return false;
	}
	tm->data_begin = mf->data_offset + offs[0];
	tm->data_end = mf->data_offset + offs[1];
	return true;
}

static bool SpCheckpointAddShard(SpCheckpoint *ckpt, const char *dir_path, const char *shard_name)
{
	SpMappedFile *mf = SpMapShardFile(ckpt, dir_path, shard_name);
	if (mf == 0)
		return false;
	const size_t shard_idx = ckpt->shard_count - 1u;
	SparkJsonDocumentReset(&mf->header_doc);
	const uint64_t hdr_len = mf->data_offset - SP_ST_PREFIX_SIZE;
	if (SparkJsonParseText((const char *)(mf->base + SP_ST_PREFIX_SIZE),
		(size_t)hdr_len, &mf->header_doc) != SPARK_STATUS_OK)
		return false;
	const int32_t root = SparkJsonGetRootToken(&mf->header_doc);
	if (!SparkJsonTokenIsType(&mf->header_doc, root, SPARK_JSON_TOKEN_OBJECT))
		return false;
	for (int32_t kt = SpNextChildToken(&mf->header_doc, root, root); kt >= 0; ) {
		const int32_t vt = SpNextChildToken(&mf->header_doc, root, kt);
		char tname[SP_NAME_CAP];
		if (vt < 0 || !SpJsonStr(&mf->header_doc, kt, tname, (uint32_t)sizeof(tname)))
			return false;
		if (strcmp(tname, "__metadata__") != 0 && !SpAddShardTensor(ckpt, shard_idx, tname, vt))
			return false;
		kt = SpNextChildToken(&mf->header_doc, root, vt);
	}
	return true;
}

typedef struct SpNameList {
	char **items;
	char *pool;
	size_t pool_used;
	size_t pool_cap;
	size_t count;
	size_t cap;
} SpNameList;

static bool SpNameListAdd(SpNameList *list, const char *name)
{
	for (size_t i = 0u; i < list->count; ++i)
		if (strcmp(list->items[i], name) == 0)
			return true;
	const size_t n = strlen(name) + 1u;
	if (list->count >= list->cap || n > list->pool_cap - list->pool_used)
		return false;
	char *dst = list->pool + list->pool_used;
	memcpy(dst, name, n);
	list->pool_used += n;
	list->items[list->count++] = dst;
	return true;
}

static bool SpCollectIndexShards(const SparkJsonDocument *doc, int32_t wmap, SpNameList *list)
{
	for (int32_t kt = SpNextChildToken(doc, wmap, wmap); kt >= 0; ) {
		const int32_t vt = SpNextChildToken(doc, wmap, kt);
		char sname[SP_NAME_CAP];
		if (vt < 0 || !SpJsonStr(doc, vt, sname, (uint32_t)sizeof(sname)) || !SpNameListAdd(list, sname))
			return false;
		kt = SpNextChildToken(doc, wmap, vt);
	}
	return true;
}

static bool SpCollectDirShards(const char *dir_path, SpNameList *list)
{
	DIR *dir = opendir(dir_path);
	if (dir == 0) {
		fprintf(stderr, "sparkpipe_pack: cannot open directory %s: %s\n", dir_path, strerror(errno));
		return false;
	}
	bool ok = true;
	for (;;) {
		const struct dirent *ent = readdir(dir);
		if (ent == 0)
			break;
		if (SpHasSuffix(ent->d_name, ".safetensors") && !SpNameListAdd(list, ent->d_name)) {
			ok = false;
			break;
		}
	}
	(void)closedir(dir);
	return ok;
}

static bool SpVerifyIndexMap(const SparkJsonDocument *doc, int32_t wmap, const SpCheckpoint *ckpt)
{
	for (int32_t kt = SpNextChildToken(doc, wmap, wmap); kt >= 0; ) {
		const int32_t vt = SpNextChildToken(doc, wmap, kt);
		SpTensorMeta key;
		char sn[SP_NAME_CAP];
		memset(&key, 0, sizeof(key));
		if (vt < 0 || !SpJsonStr(doc, kt, key.name, (uint32_t)sizeof(key.name)) ||
			!SpJsonStr(doc, vt, sn, (uint32_t)sizeof(sn)))
			return false;
		const SpTensorMeta *f = (const SpTensorMeta *)bsearch(
			&key, ckpt->tensors, ckpt->tensor_count, sizeof(*ckpt->tensors), SpCmpTensorMeta);
		if (f == 0 || strcmp(ckpt->shards[f->shard_index].name, sn) != 0) {
			fprintf(stderr, "sparkpipe_pack: weight_map mismatch for %s (index=%s, loaded=%s)\n",
				key.name, sn, f ? ckpt->shards[f->shard_index].name : "<missing>");
			return false;
		}
		kt = SpNextChildToken(doc, wmap, vt);
	}
	return true;
}

static bool SpLoadShardsFromList(SpCheckpoint *ckpt, const char *dir_path, SpNameList *list)
{
	if (list->count == 0u) {
		fprintf(stderr, "sparkpipe_pack: no .safetensors files found in %s\n", dir_path);
		return false;
	}
	qsort(list->items, list->count, sizeof(*list->items), SpCmpStrPtr);
	for (size_t i = 0u; i < list->count; ++i)
		if (!SpCheckpointAddShard(ckpt, dir_path, list->items[i]))
			return false;
	if (ckpt->tensor_count > 1u)
		qsort(ckpt->tensors, ckpt->tensor_count, sizeof(*ckpt->tensors), SpCmpTensorMeta);
	return true;
}

static bool SpCheckpointLoad(const char *dir_path, SpCheckpoint *ckpt)
{
	char index_path[SP_PATH_CAP];
	const size_t max_sh = 4096u, pool_b = max_sh * SP_NAME_CAP;
	uint8_t *slab = (uint8_t *)sp_pack_arena_take(&g_sp_core_ar, max_sh * sizeof(char *) + pool_b, false);
	memset(ckpt, 0, sizeof(*ckpt));
	if (slab == 0)
		return false;
	SpNameList list = { (char **)(void *)slab, (char *)(slab + max_sh * sizeof(char *)), 0u, pool_b, 0u, max_sh };
	SparkJsonDocument idx_doc;
	SparkJsonDocumentReset(&idx_doc);
	const bool has_index = SparkJoinPath(dir_path, "model.safetensors.index.json",
		index_path, (uint32_t)sizeof(index_path)) == SPARK_STATUS_OK && SparkPathExists(index_path);
	int32_t wmap = -1;
	bool ok = true;
	if (has_index) {
		ok = SparkJsonLoadFile(index_path, &idx_doc) == SPARK_STATUS_OK;
		if (ok)
			wmap = SparkJsonFindObjectMember(&idx_doc, SparkJsonGetRootToken(&idx_doc), "weight_map");
		ok = ok && wmap >= 0 && SparkJsonTokenIsType(&idx_doc, wmap, SPARK_JSON_TOKEN_OBJECT) &&
			SpCollectIndexShards(&idx_doc, wmap, &list);
	} else {
		ok = SpCollectDirShards(dir_path, &list);
	}
	ok = ok && SpLoadShardsFromList(ckpt, dir_path, &list);
	if (ok && has_index)
		ok = SpVerifyIndexMap(&idx_doc, wmap, ckpt);
	if (has_index)
		SparkJsonDocumentDestroy(&idx_doc);
	sp_pack_arena_put(&g_sp_core_ar, slab);
	if (!ok)
		sp_checkpoint_destroy(ckpt);
	return ok;
}

typedef struct SpJsonU32Field {
	const char *key;
	uint32_t *dst;
} SpJsonU32Field;

static bool SpRaonUint(const SparkJsonDocument *doc, int32_t obj, const char *key, uint32_t *out)
{
	const int32_t tok = obj >= 0 ? SparkJsonFindObjectMember(doc, obj, key) : -1;
	uint64_t u = 0u;
	if (tok < 0)
		return true;
	if (SparkJsonGetUInt64(doc, tok, &u) != SPARK_STATUS_OK || u > UINT32_MAX)
		return false;
	*out = (uint32_t)u;
	return true;
}

static bool SpRaonFlt(const SparkJsonDocument *doc, int32_t obj, const char *key, float *out)
{
	const int32_t tok = obj >= 0 ? SparkJsonFindObjectMember(doc, obj, key) : -1;
	float fv = 0.0f;
	if (tok < 0)
		return true;
	if (SparkJsonGetFloat(doc, tok, &fv) != SPARK_STATUS_OK || !isfinite(fv))
		return false;
	*out = fv;
	return true;
}

static bool SpJsonU32Fields(const SparkJsonDocument *doc, int32_t obj, const SpJsonU32Field *f, size_t n)
{
	for (size_t i = 0u; i < n; ++i)
		if (!SpRaonUint(doc, obj, f[i].key, f[i].dst))
			return false;
	return true;
}

static void SpLoadContractRules(const SparkJsonDocument *doc, int32_t rules_obj, SpContract *c)
{
	if (rules_obj < 0 || !SparkJsonTokenIsType(doc, rules_obj, SPARK_JSON_TOKEN_OBJECT))
		return;
	size_t cap = 0u;
	for (int32_t kt = SpNextChildToken(doc, rules_obj, rules_obj); kt >= 0; ) {
		const int32_t vt = SpNextChildToken(doc, rules_obj, kt);
		char k[SP_NAME_CAP], v[32];
		if (vt < 0)
			break;
		SpShardRule *g = (SpJsonStr(doc, kt, k, (uint32_t)sizeof(k)) &&
			SpJsonStr(doc, vt, v, (uint32_t)sizeof(v)))
			? (SpShardRule *)sp_vec_grow_alloc(c->rules, c->rule_count, &cap, sizeof(*g), 8u) : 0;
		if (g != 0) {
			c->rules = g;
			SpShardRule *r = &c->rules[c->rule_count++];
			(void)SparkCopyString(r->substr, (uint32_t)sizeof(r->substr), k);
			r->mode = strcmp(v, "col") == 0 ? SP_SHARD_COL : SP_SHARD_REPLICATED;
			if (strcmp(v, "row") == 0)
				r->mode = SP_SHARD_ROW;
		}
		kt = SpNextChildToken(doc, rules_obj, vt);
	}
}

static bool SpContractLoad(const char *path, SpContract *c)
{
	SparkJsonDocument doc;
	char buf[SP_NAME_CAP];
	memset(c, 0, sizeof(*c));
	SparkJsonDocumentReset(&doc);
	if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) {
		fprintf(stderr, "sparkpipe_pack: failed to load contract %s\n", path);
		return false;
	}
	const int32_t root = SparkJsonGetRootToken(&doc);
	(void)SpJsonStr(&doc, SparkJsonFindObjectMember(&doc, root, "model_id"),
		c->model_id, (uint32_t)sizeof(c->model_id));
	const int32_t mobj = SparkJsonFindObjectMember(&doc, root, "model");
	const SpJsonU32Field mf[] = {
		{ "hidden_dimension", &c->hidden_dimension },
		{ "layer_count", &c->layer_count },
		{ "vocabulary_size", &c->vocabulary_size },
	};
	(void)SpJsonU32Fields(&doc, mobj, mf, 3u);
	if (SpJsonStr(&doc, SparkJsonFindObjectMember(&doc, root, "model_type"), buf, (uint32_t)sizeof(buf)))
		c->is_step5 = (strcmp(buf, "step5") == 0);
	if (c->is_step5) {
		const SpJsonU32Field sf[] = {
			{ "hidden_size", &c->hidden_dimension }, { "num_hidden_layers", &c->layer_count },
			{ "vocab_size", &c->vocabulary_size }, { "num_nextn_predict_layers", &c->mtp_layers },
			{ "moe_num_experts", &c->experts }, { "moe_top_k", &c->top_k },
			{ "intermediate_size", &c->intermediate }, { "moe_intermediate_size", &c->moe_intermediate },
		};
		(void)SpJsonU32Fields(&doc, root, sf, sizeof(sf) / sizeof(sf[0]));
	}
	const int32_t pobj = SparkJsonFindObjectMember(&doc, root, "precision");
	const int32_t wf = pobj >= 0 ? SparkJsonFindObjectMember(&doc, pobj, "weight_format") : -1;
	if (SpJsonStr(&doc, wf, buf, (uint32_t)sizeof(buf)) && SpParseCodec(buf, &c->default_codec))
		c->has_default_codec = true;
	SpLoadContractRules(&doc, SparkJsonFindObjectMember(&doc, root, "shard_rules"), c);
	SparkJsonDocumentDestroy(&doc);
	return true;
}

static void sp_contract_destroy(SpContract *c)
{
	free(c->rules);
	memset(c, 0, sizeof(*c));
}
#define SpContractDestroy sp_contract_destroy

static SpShardMode SpClassifyShard(const SpContract *c, const SpTensorMeta *tm, uint32_t tp)
{
	static const char *const kCol[] = { "o_proj", "out_proj", "down_proj", ".w2." };
	static const char *const kRow[] = {
		"q_proj", "k_proj", "v_proj", "gate_proj", "up_proj",
		"embed_tokens", "lm_head", ".w1.", ".w3."
	};
	if (tp <= 1u || tm->ndim < 2u)
		return SP_SHARD_REPLICATED;
	for (size_t i = 0u; i < c->rule_count; ++i)
		if (strstr(tm->name, c->rules[i].substr) != 0)
			return c->rules[i].mode;
	for (size_t i = 0u; i < sizeof(kCol) / sizeof(kCol[0]); ++i)
		if (strstr(tm->name, kCol[i]) != 0)
			return SP_SHARD_COL;
	for (size_t i = 0u; i < sizeof(kRow) / sizeof(kRow[0]); ++i)
		if (strstr(tm->name, kRow[i]) != 0)
			return SP_SHARD_ROW;
	return SP_SHARD_REPLICATED;
}
