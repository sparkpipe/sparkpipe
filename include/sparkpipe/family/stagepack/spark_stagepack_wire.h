#pragma once

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/types.h>

#include "sparkpipe/spark_weight_codec.h"

#define SPARK_STAGEPACK_WIRE_GLOBAL_LAYER UINT32_MAX
#define SPARK_STAGEPACK_WIRE_ALIGNMENT 256u
#define SPARK_STAGEPACK_WIRE_REVISION_BYTES 65u
#define SPARK_STAGEPACK_WIRE_SHA256_BYTES 32u
#define SPW_K1(fn, gx, s, ...) fn((gx), 1u, 1u, 0u, 1u, (s), __VA_ARGS__)
#define SPW_K2(fn, gx, gy, s, ...) fn((gx), (gy), 1u, 0u, 1u, (s), __VA_ARGS__)
#define SPW_KN(k, n) (((uint64_t)(uint32_t)(k) << 32u) | (uint32_t)(n))

typedef struct SparkStagePackWireHeader {
    uint32_t magic, format_version, header_bytes, directory_entry_bytes, codec_abi_version, flags;
    uint32_t tensor_count, stage_count, stage_index, first_layer_index, layer_count, total_layer_count;
    uint32_t hidden_dimension, vocab_count, routed_expert_count;
    uint32_t linear_weight_codec, expert_weight_codec, kv_cache_codec;
    union {
        uint32_t reserved0;
        uint32_t tp_degree;
    };
    union {
        uint32_t reserved1;
        uint32_t tp_rank;
    };
    uint64_t directory_offset, file_bytes;
    char model_revision[SPARK_STAGEPACK_WIRE_REVISION_BYTES];
    uint8_t contract_sha256[SPARK_STAGEPACK_WIRE_SHA256_BYTES];
    uint8_t source_config_sha256[SPARK_STAGEPACK_WIRE_SHA256_BYTES];
    uint8_t pack_recipe_sha256[SPARK_STAGEPACK_WIRE_SHA256_BYTES];
} SparkStagePackWireHeader;

typedef struct SparkStagePackWireEntry {
    uint32_t tensor_kind, layer_index, payload_type, weight_codec, scale_encoding, group_count, rows, columns;
    uint64_t payload_offset, payload_bytes, scale_offset, scale_bytes;
} SparkStagePackWireEntry;

typedef struct SparkStagePackWireShape {
    uint32_t payload_type, weight_codec, scale_encoding, group_count, rows, columns;
} SparkStagePackWireShape;

static inline uint32_t spw_span_ok(uint64_t off, uint64_t bytes, uint64_t min_off, uint64_t lim)
{
    if (off < min_off || off % SPARK_STAGEPACK_WIRE_ALIGNMENT != 0u)
        return 0u;
    return (uint32_t)(off <= lim && bytes <= lim - off);
}

static inline uint32_t spw_overlap(uint64_t ao, uint64_t ab, uint64_t bo, uint64_t bb)
{
    if (ab == 0u || bb == 0u)
        return 0u;
    return (uint32_t)(ao < bo + bb && bo < ao + ab);
}

static inline uint32_t spw_entries_overlap(const SparkStagePackWireEntry *a, const SparkStagePackWireEntry *b)
{
    if (spw_overlap(a->payload_offset, a->payload_bytes, b->payload_offset, b->payload_bytes) != 0u ||
        spw_overlap(a->payload_offset, a->payload_bytes, b->scale_offset, b->scale_bytes) != 0u)
        return 1u;
    return (uint32_t)(spw_overlap(a->scale_offset, a->scale_bytes, b->payload_offset, b->payload_bytes) != 0u ||
        spw_overlap(a->scale_offset, a->scale_bytes, b->scale_offset, b->scale_bytes) != 0u);
}

static inline int32_t spw_entry_bounds(
    const SparkStagePackWireEntry *e,
    uint64_t payload,
    uint64_t scale,
    uint64_t min_off,
    uint64_t file_bytes)
{
    if (payload == 0u || e->payload_bytes != payload || e->scale_bytes != scale)
        return -4;
    if (spw_span_ok(e->payload_offset, e->payload_bytes, min_off, file_bytes) == 0u)
        return -4;
    if (scale == 0u)
        return e->scale_offset == 0u ? 0 : -5;
    return spw_span_ok(e->scale_offset, e->scale_bytes, min_off, file_bytes) != 0u ? 0 : -5;
}

static inline uint32_t spw_hdr_abi_ok(const SparkStagePackWireHeader *h, uint32_t magic, uint32_t ver)
{
    if (h->magic != magic || h->format_version != ver || h->header_bytes != sizeof(*h))
        return 0u;
    return (uint32_t)(h->directory_entry_bytes == sizeof(SparkStagePackWireEntry) &&
        h->codec_abi_version == SPARK_WEIGHT_CODEC_ABI_VERSION);
}

static inline uint32_t spw_hdr_geom_ok(
    const SparkStagePackWireHeader *h,
    uint32_t layers,
    uint32_t hidden,
    uint32_t vocab,
    uint32_t experts)
{
    if (h->stage_count != 1u || h->stage_index != 0u || h->first_layer_index != 0u || h->layer_count != layers)
        return 0u;
    if (h->total_layer_count != layers || h->hidden_dimension != hidden)
        return 0u;
    return (uint32_t)(h->vocab_count == vocab && h->routed_expert_count == experts);
}

static inline uint32_t spw_dir_ok(const SparkStagePackWireHeader *h, uint64_t file_bytes, uint64_t *dir_end_out)
{
    uint64_t eb = (uint64_t)h->tensor_count * sizeof(SparkStagePackWireEntry);
    if (h->file_bytes != file_bytes || h->directory_offset < h->header_bytes)
        return 0u;
    if (h->directory_offset % SPARK_STAGEPACK_WIRE_ALIGNMENT != 0u || h->directory_offset > file_bytes)
        return 0u;
    if (eb > file_bytes - h->directory_offset)
        return 0u;
    if (dir_end_out != 0)
        *dir_end_out = h->directory_offset + eb;
    return 1u;
}

static inline uint32_t spw_hex_nibble(char ch)
{
    if (ch >= '0' && ch <= '9')
        return (uint32_t)(ch - '0');
    return (ch >= 'a' && ch <= 'f') ? (uint32_t)(ch - 'a' + 10) : 16u;
}

static inline uint32_t spw_hex_sha256(const char *t, uint8_t d[SPARK_STAGEPACK_WIRE_SHA256_BYTES])
{
    if (!t || !d || strlen(t) != 2u * SPARK_STAGEPACK_WIRE_SHA256_BYTES)
        return 0u;
    for (uint32_t i = 0u; i < SPARK_STAGEPACK_WIRE_SHA256_BYTES; ++i) {
        uint32_t hi = spw_hex_nibble(t[2u * i]);
        uint32_t lo = spw_hex_nibble(t[2u * i + 1u]);
        if (hi > 15u || lo > 15u)
            return 0u;
        d[i] = (uint8_t)((hi << 4u) | lo);
    }
    return 1u;
}

static inline uint32_t spw_bytes_zero(const uint8_t *b, uint32_t n)
{
    if (n != 0u && !b)
        return 0u;
    for (uint32_t i = 0u; i < n; ++i)
        if (b[i] != 0u)
            return 0u;
    return 1u;
}
