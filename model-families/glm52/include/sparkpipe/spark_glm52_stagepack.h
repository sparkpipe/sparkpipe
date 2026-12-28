#pragma once

#include <stdint.h>
#include <string.h>

#include "sparkpipe/spark_glm52_model.h"
#include "sparkpipe/spark_weight_codec.h"
#define SPARK_FAMILY_CAMEL Glm52
#define SPARK_FAMILY_UPPER GLM52
#define SPARK_FAMILY_LOWER glm52

#include "sparkpipe/family/spark_family.h"

#define SPARK_GLM52_STAGEPACK_MAGIC UINT32_C(0x32534c47)
#define SPARK_GLM52_STAGEPACK_FORMAT_VERSION 3u
#define SPARK_GLM52_STAGEPACK_GLOBAL_LAYER UINT32_MAX
#define SPARK_GLM52_STAGEPACK_ALIGNMENT_BYTES 256u
#define SPARK_GLM52_STAGEPACK_MODEL_REVISION_BYTES 65u
#define SPARK_GLM52_STAGEPACK_SHA256_BYTES 32u
#define SPARK_GLM52_STAGEPACK_FLAG_MTP UINT32_C(0x00000001)
#define SPARK_GLM52_STAGEPACK_KNOWN_FLAGS SPARK_GLM52_STAGEPACK_FLAG_MTP

typedef enum SparkGlm52StagePackPayloadType {
    SPARK_GLM52_STAGEPACK_PAYLOAD_BF16 = 1,
    SPARK_GLM52_STAGEPACK_PAYLOAD_F32 = 2,
    SPARK_GLM52_STAGEPACK_PAYLOAD_U32 = 3,
    SPARK_GLM52_STAGEPACK_PAYLOAD_PACKED_WEIGHT = 4
} SparkGlm52StagePackPayloadType;

typedef enum SparkGlm52StagePackTensorKind {
    SPARK_GLM52_STAGEPACK_TENSOR_EMBEDDING = 0,
    SPARK_GLM52_STAGEPACK_TENSOR_FINAL_NORM = 1,
    SPARK_GLM52_STAGEPACK_TENSOR_LM_HEAD = 2,
    SPARK_GLM52_STAGEPACK_TENSOR_ATTN_NORM = 3,
    SPARK_GLM52_STAGEPACK_TENSOR_Q_A = 4,
    SPARK_GLM52_STAGEPACK_TENSOR_Q_A_NORM = 5,
    SPARK_GLM52_STAGEPACK_TENSOR_Q_B = 6,
    SPARK_GLM52_STAGEPACK_TENSOR_KV_A = 7,
    SPARK_GLM52_STAGEPACK_TENSOR_KV_A_NORM = 8,
    SPARK_GLM52_STAGEPACK_TENSOR_KV_B_KEY_TRANSPOSED = 9,
    SPARK_GLM52_STAGEPACK_TENSOR_KV_B_VALUE = 10,
    SPARK_GLM52_STAGEPACK_TENSOR_ATTN_OUTPUT = 11,
    SPARK_GLM52_STAGEPACK_TENSOR_POST_ATTN_NORM = 12,
    SPARK_GLM52_STAGEPACK_TENSOR_INDEX_Q = 13,
    SPARK_GLM52_STAGEPACK_TENSOR_INDEX_K = 14,
    SPARK_GLM52_STAGEPACK_TENSOR_INDEX_HEAD = 15,
    SPARK_GLM52_STAGEPACK_TENSOR_INDEX_NORM_WEIGHT = 16,
    SPARK_GLM52_STAGEPACK_TENSOR_INDEX_NORM_BIAS = 17,
    SPARK_GLM52_STAGEPACK_TENSOR_DENSE_GATE_UP = 18,
    SPARK_GLM52_STAGEPACK_TENSOR_DENSE_DOWN = 19,
    SPARK_GLM52_STAGEPACK_TENSOR_ROUTER = 20,
    SPARK_GLM52_STAGEPACK_TENSOR_ROUTER_CORRECTION = 21,
    SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_UP_GATE = 22,
    SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_DOWN = 23,
    SPARK_GLM52_STAGEPACK_TENSOR_SHARED_GATE_UP = 24,
    SPARK_GLM52_STAGEPACK_TENSOR_SHARED_DOWN = 25,
    SPARK_GLM52_STAGEPACK_TENSOR_ATTN_NORM_GATE_DOWN = 26,
    SPARK_GLM52_STAGEPACK_TENSOR_ATTN_NORM_GATE_UP = 27,
    SPARK_GLM52_STAGEPACK_TENSOR_POST_NORM_GATE_DOWN = 28,
    SPARK_GLM52_STAGEPACK_TENSOR_POST_NORM_GATE_UP = 29,
    SPARK_GLM52_STAGEPACK_TENSOR_KIND_COUNT = 30
} SparkGlm52StagePackTensorKind;

typedef struct SparkGlm52StagePackHeader {
    uint32_t magic;
    uint32_t format_version;
    uint32_t header_bytes;
    uint32_t directory_entry_bytes;
    uint32_t codec_abi_version;
    uint32_t flags;
    uint32_t tensor_count;
    uint32_t stage_count;
    uint32_t stage_index;
    uint32_t first_layer_index;
    uint32_t layer_count;
    uint32_t total_layer_count;
    uint32_t hidden_dimension;
    uint32_t vocab_count;
    uint32_t routed_expert_count;
    uint32_t linear_weight_codec;
    uint32_t expert_weight_codec;
    uint32_t kv_cache_codec;
    uint32_t reserved0;
    uint32_t reserved1;
    uint64_t directory_offset;
    uint64_t file_bytes;
    char model_revision[SPARK_GLM52_STAGEPACK_MODEL_REVISION_BYTES];
    uint8_t contract_sha256[SPARK_GLM52_STAGEPACK_SHA256_BYTES];
    uint8_t source_config_sha256[SPARK_GLM52_STAGEPACK_SHA256_BYTES];
    uint8_t pack_recipe_sha256[SPARK_GLM52_STAGEPACK_SHA256_BYTES];
} SparkGlm52StagePackHeader;

typedef struct SparkGlm52StagePackEntry {
    uint32_t tensor_kind;
    uint32_t layer_index;
    uint32_t payload_type;
    uint32_t weight_codec;
    uint32_t scale_encoding;
    uint32_t group_count;
    uint32_t rows;
    uint32_t columns;
    uint64_t payload_offset;
    uint64_t payload_bytes;
    uint64_t scale_offset;
    uint64_t scale_bytes;
} SparkGlm52StagePackEntry;

typedef struct SparkGlm52StagePackTensorShape {
    uint32_t payload_type;
    uint32_t weight_codec;
    uint32_t scale_encoding;
    uint32_t group_count;
    uint32_t rows;
    uint32_t columns;
} SparkGlm52StagePackTensorShape;

typedef struct SparkGlm52StagePackGeometry {
    uint32_t layers;
    uint32_t first_routed_layer;
    uint32_t hidden;
    uint32_t vocab;
    uint32_t heads;
    uint32_t query_a;
    uint32_t query_input;
    uint32_t query_head;
    uint32_t nope;
    uint32_t value;
    uint32_t latent;
    uint32_t rope;
    uint32_t index_heads;
    uint32_t index_dim;
    uint32_t dense_intermediate;
    uint32_t expert_intermediate;
    uint32_t experts;
    uint32_t norm_gate_rank;
    uint32_t (*has_indexer)(uint32_t layer_index);
} SparkGlm52StagePackGeometry;

#define SPARK_GLM52_STAGEPACK_HEADER_BYTES ((uint32_t)sizeof(SparkGlm52StagePackHeader))
#define SPARK_GLM52_STAGEPACK_ENTRY_BYTES ((uint32_t)sizeof(SparkGlm52StagePackEntry))

static inline uint32_t SparkGlmPackFullIdx(uint32_t layer_index)
{
    uint32_t grp = SPARK_GLM52_MODEL_DSA_INDEX_SHARE_GROUP_LAYER_COUNT;
    return (layer_index < 3u || (layer_index >= 6u && ((layer_index - 6u) % grp) == 0u))
        ? 1u : 0u;
}

static inline uint32_t SparkGlmPackIsIdx(uint32_t tensor_kind)
{
    return (tensor_kind >= SPARK_GLM52_STAGEPACK_TENSOR_INDEX_Q &&
        tensor_kind <= SPARK_GLM52_STAGEPACK_TENSOR_INDEX_NORM_BIAS) ? 1u : 0u;
}

static inline uint32_t SparkGlmPackIsGate(uint32_t tensor_kind)
{
    return (tensor_kind >= SPARK_GLM52_STAGEPACK_TENSOR_ATTN_NORM_GATE_DOWN &&
        tensor_kind <= SPARK_GLM52_STAGEPACK_TENSOR_POST_NORM_GATE_UP) ? 1u : 0u;
}

static inline uint32_t SparkGlmPackShardsRows(uint32_t tensor_kind)
{
    switch (tensor_kind) {
    case SPARK_GLM52_STAGEPACK_TENSOR_EMBEDDING:
    case SPARK_GLM52_STAGEPACK_TENSOR_LM_HEAD:
    case SPARK_GLM52_STAGEPACK_TENSOR_Q_B:
    case SPARK_GLM52_STAGEPACK_TENSOR_DENSE_GATE_UP:
    case SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_UP_GATE:
    case SPARK_GLM52_STAGEPACK_TENSOR_SHARED_GATE_UP:
        return 1u;
    default:
        return 0u;
    }
}

#include "sparkpipe/family/stagepack/spark_stagepack_shape_bf16.h"
#include "sparkpipe/family/stagepack/spark_stagepack_glm.h"
#include "sparkpipe/family/stagepack/spark_stagepack_tp_shards_cols.h"

static inline uint32_t SparkGlmPackIsLinear(uint32_t tensor_kind)
{
    switch (tensor_kind) {
    case SPARK_GLM52_STAGEPACK_TENSOR_Q_A:
    case SPARK_GLM52_STAGEPACK_TENSOR_Q_B:
    case SPARK_GLM52_STAGEPACK_TENSOR_KV_A:
    case SPARK_GLM52_STAGEPACK_TENSOR_ATTN_OUTPUT:
    case SPARK_GLM52_STAGEPACK_TENSOR_INDEX_Q:
    case SPARK_GLM52_STAGEPACK_TENSOR_INDEX_K:
    case SPARK_GLM52_STAGEPACK_TENSOR_DENSE_GATE_UP:
    case SPARK_GLM52_STAGEPACK_TENSOR_DENSE_DOWN:
    case SPARK_GLM52_STAGEPACK_TENSOR_SHARED_GATE_UP:
    case SPARK_GLM52_STAGEPACK_TENSOR_SHARED_DOWN:
        return 1u;
    default:
        return 0u;
    }
}

static inline uint32_t sg52_norm_gate_ok(
    const SparkGlm52StagePackGeometry *g,
    uint32_t kind,
    uint32_t is_dense_layer)
{
    uint32_t post_gate = (kind == SPARK_GLM52_STAGEPACK_TENSOR_POST_NORM_GATE_DOWN ||
        kind == SPARK_GLM52_STAGEPACK_TENSOR_POST_NORM_GATE_UP) ? 1u : 0u;
    if (g->norm_gate_rank == 0u) {
        return 0u;
    }
    return (post_gate != 0u && is_dense_layer != 0u) ? 0u : 1u;
}

static inline int32_t sg52_check_layer(
    const SparkGlm52StagePackGeometry *g,
    uint32_t kind,
    uint32_t layer)
{
    uint32_t global = SparkGlm52StagePackKindIsGlobal(kind);
    uint32_t is_dense_layer = layer < g->first_routed_layer ? 1u : 0u;
    if ((global != 0u && layer != SPARK_GLM52_STAGEPACK_GLOBAL_LAYER) ||
        (global == 0u && layer >= g->layers)) {
        return -2;
    }
    if (SparkGlmPackIsIdx(kind) != 0u && g->has_indexer(layer) == 0u) {
        return -3;
    }
    if (SparkGlmPackIsGate(kind) != 0u &&
        sg52_norm_gate_ok(g, kind, is_dense_layer) == 0u) {
        return -9;
    }
    if (SparkGlm52StagePackKindIsDense(kind) != is_dense_layer &&
        (SparkGlm52StagePackKindIsDense(kind) != 0u ||
         SparkGlm52StagePackKindIsRouted(kind) != 0u)) {
        return -4;
    }
    return 0;
}

static inline int32_t sg52_expert_shape(
    const SparkGlm52StagePackGeometry *g,
    uint32_t kind,
    uint32_t expert_codec,
    SparkGlm52StagePackTensorShape *shape)
{
    uint32_t is_up = kind == SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_UP_GATE ? 1u : 0u;
    uint32_t rows = is_up != 0u ? 2u * g->expert_intermediate : g->hidden;
    uint32_t cols = is_up != 0u ? g->hidden : g->expert_intermediate;
    if (expert_codec == SPARK_WEIGHT_CODEC_BF16) {
        SparkGlm52StagePackShapeBf16(shape, g->experts, rows, cols);
        return 0;
    }
    if (expert_codec < SPARK_WEIGHT_CODEC_INT6 ||
        expert_codec > SPARK_WEIGHT_CODEC_MXFP4_E2M1) {
        return -5;
    }
    shape->payload_type = SPARK_GLM52_STAGEPACK_PAYLOAD_PACKED_WEIGHT;
    shape->weight_codec = expert_codec;
    shape->scale_encoding = SparkWeightCodecScaleEncoding(expert_codec);
    shape->group_count = g->experts;
    shape->rows = rows;
    shape->columns = cols;
    return 0;
}

static inline int32_t sg52_attn_shape(
    const SparkGlm52StagePackGeometry *g,
    uint32_t kind,
    SparkGlm52StagePackTensorShape *s)
{
    switch (kind) {
    case SPARK_GLM52_STAGEPACK_TENSOR_EMBEDDING:
    case SPARK_GLM52_STAGEPACK_TENSOR_LM_HEAD:
        SparkGlm52StagePackShapeBf16(s, 1u, g->vocab, g->hidden);
        return 0;
    case SPARK_GLM52_STAGEPACK_TENSOR_FINAL_NORM:
    case SPARK_GLM52_STAGEPACK_TENSOR_ATTN_NORM:
    case SPARK_GLM52_STAGEPACK_TENSOR_POST_ATTN_NORM:
        SparkGlm52StagePackShapeBf16(s, 1u, 1u, g->hidden);
        return 0;
    case SPARK_GLM52_STAGEPACK_TENSOR_Q_A:
        SparkGlm52StagePackShapeBf16(s, 1u, g->query_a, g->hidden);
        return 0;
    case SPARK_GLM52_STAGEPACK_TENSOR_Q_A_NORM:
        SparkGlm52StagePackShapeBf16(s, 1u, 1u, g->query_a);
        return 0;
    case SPARK_GLM52_STAGEPACK_TENSOR_Q_B:
        SparkGlm52StagePackShapeBf16(s, 1u, g->heads * g->query_head, g->query_input);
        return 0;
    case SPARK_GLM52_STAGEPACK_TENSOR_KV_A:
        SparkGlm52StagePackShapeBf16(s, 1u, g->latent + g->rope, g->hidden);
        return 0;
    case SPARK_GLM52_STAGEPACK_TENSOR_KV_A_NORM:
        SparkGlm52StagePackShapeBf16(s, 1u, 1u, g->latent);
        return 0;
    case SPARK_GLM52_STAGEPACK_TENSOR_KV_B_KEY_TRANSPOSED:
        SparkGlm52StagePackShapeBf16(s, g->heads, g->latent, g->nope);
        return 0;
    case SPARK_GLM52_STAGEPACK_TENSOR_KV_B_VALUE:
        SparkGlm52StagePackShapeBf16(s, g->heads, g->value, g->latent);
        return 0;
    case SPARK_GLM52_STAGEPACK_TENSOR_ATTN_OUTPUT:
        SparkGlm52StagePackShapeBf16(s, 1u, g->hidden, g->heads * g->value);
        return 0;
    default:
        return 1;
    }
}

static inline int32_t sg52_ffn_idx_shape(
    const SparkGlm52StagePackGeometry *g,
    uint32_t kind,
    uint32_t expert_codec,
    SparkGlm52StagePackTensorShape *s)
{
    switch (kind) {
    case SPARK_GLM52_STAGEPACK_TENSOR_INDEX_Q:
        SparkGlm52StagePackShapeBf16(s, 1u, g->index_heads * g->index_dim, g->query_a);
        return 0;
    case SPARK_GLM52_STAGEPACK_TENSOR_INDEX_K:
        SparkGlm52StagePackShapeBf16(s, 1u, g->index_dim, g->hidden);
        return 0;
    case SPARK_GLM52_STAGEPACK_TENSOR_INDEX_HEAD:
        SparkGlm52StagePackShapeBf16(s, 1u, g->index_heads, g->hidden);
        return 0;
    case SPARK_GLM52_STAGEPACK_TENSOR_INDEX_NORM_WEIGHT:
    case SPARK_GLM52_STAGEPACK_TENSOR_INDEX_NORM_BIAS:
        SparkGlm52StagePackShapeBf16(s, 1u, 1u, g->index_dim);
        return 0;
    case SPARK_GLM52_STAGEPACK_TENSOR_DENSE_GATE_UP:
        SparkGlm52StagePackShapeBf16(s, 1u, 2u * g->dense_intermediate, g->hidden);
        return 0;
    case SPARK_GLM52_STAGEPACK_TENSOR_DENSE_DOWN:
        SparkGlm52StagePackShapeBf16(s, 1u, g->hidden, g->dense_intermediate);
        return 0;
    case SPARK_GLM52_STAGEPACK_TENSOR_ROUTER:
        SparkGlm52StagePackShapeBf16(s, 1u, g->experts, g->hidden);
        return 0;
    case SPARK_GLM52_STAGEPACK_TENSOR_ROUTER_CORRECTION:
        s->payload_type = SPARK_GLM52_STAGEPACK_PAYLOAD_F32;
        s->group_count = 1u;
        s->rows = 1u;
        s->columns = g->experts;
        return 0;
    case SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_UP_GATE:
    case SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_DOWN:
        return sg52_expert_shape(g, kind, expert_codec, s);
    case SPARK_GLM52_STAGEPACK_TENSOR_SHARED_GATE_UP:
        SparkGlm52StagePackShapeBf16(s, 1u, 2u * g->expert_intermediate, g->hidden);
        return 0;
    case SPARK_GLM52_STAGEPACK_TENSOR_SHARED_DOWN:
        SparkGlm52StagePackShapeBf16(s, 1u, g->hidden, g->expert_intermediate);
        return 0;
    case SPARK_GLM52_STAGEPACK_TENSOR_ATTN_NORM_GATE_DOWN:
    case SPARK_GLM52_STAGEPACK_TENSOR_POST_NORM_GATE_DOWN:
        SparkGlm52StagePackShapeBf16(s, 1u, g->norm_gate_rank, g->hidden);
        return 0;
    case SPARK_GLM52_STAGEPACK_TENSOR_ATTN_NORM_GATE_UP:
    case SPARK_GLM52_STAGEPACK_TENSOR_POST_NORM_GATE_UP:
        SparkGlm52StagePackShapeBf16(s, 1u, g->hidden, g->norm_gate_rank);
        return 0;
    default:
        return -6;
    }
}

static inline int32_t sg52_apply_codec_tp(
    uint32_t kind,
    uint32_t linear_codec,
    uint32_t tp_degree,
    SparkGlm52StagePackTensorShape *s)
{
    if (SparkGlmPackIsLinear(kind) != 0u &&
        linear_codec != SPARK_WEIGHT_CODEC_BF16) {
        if (linear_codec != SPARK_WEIGHT_CODEC_FP8_E4M3) {
            return -8;
        }
        s->payload_type = SPARK_GLM52_STAGEPACK_PAYLOAD_PACKED_WEIGHT;
        s->weight_codec = linear_codec;
        s->scale_encoding = SparkWeightCodecScaleEncoding(linear_codec);
    }
    if (SparkGlmPackShardsRows(kind) != 0u) {
        if (s->rows == 0u || s->rows % tp_degree != 0u) {
            return -7;
        }
        s->rows /= tp_degree;
    }
    if (SparkGlm52StagePackTpShardsCols(kind) != 0u) {
        if (s->columns == 0u || s->columns % tp_degree != 0u) {
            return -7;
        }
        s->columns /= tp_degree;
    }
    return 0;
}

typedef struct SparkGlmPackShapeReq {
    uint32_t tensor_kind;
    uint32_t layer_index;
    uint32_t linear_codec;
    uint32_t expert_codec;
    uint32_t tp_degree;
} SparkGlmPackShapeReq;

static inline int32_t SparkGlmPackShapeFor(
    const SparkGlm52StagePackGeometry *g,
    SparkGlmPackShapeReq req,
    SparkGlm52StagePackTensorShape *shape)
{
    int32_t rc;
    if (g == 0 || shape == 0 ||
        req.tensor_kind >= SPARK_GLM52_STAGEPACK_TENSOR_KIND_COUNT || req.tp_degree == 0u) {
        return -1;
    }
    memset(shape, 0, sizeof(*shape));
    rc = sg52_check_layer(g, req.tensor_kind, req.layer_index);
    if (rc != 0) {
        return rc;
    }
    rc = sg52_attn_shape(g, req.tensor_kind, shape);
    if (rc > 0) {
        rc = sg52_ffn_idx_shape(g, req.tensor_kind, req.expert_codec, shape);
    }
    if (rc != 0) {
        return rc;
    }
    return sg52_apply_codec_tp(req.tensor_kind, req.linear_codec, req.tp_degree, shape);
}

static inline const SparkGlm52StagePackGeometry *SparkGlmPackGeometry(void)
{
    static const SparkGlm52StagePackGeometry geometry = {
        SPARK_GLM52_MODEL_LAYER_COUNT,
        SPARK_GLM52_MODEL_FIRST_ROUTED_LAYER,
        SPARK_GLM52_MODEL_HIDDEN_DIMENSION,
        SPARK_GLM52_MODEL_OUTPUT_VOCAB_COUNT,
        SPARK_GLM52_MODEL_HEAD_COUNT,
        SPARK_GLM52_MODEL_QUERY_A_DIMENSION,
        SPARK_GLM52_MODEL_QUERY_A_DIMENSION,
        SPARK_GLM52_MODEL_QK_HEAD_DIMENSION,
        SPARK_GLM52_MODEL_QK_NOPE_HEAD_DIMENSION,
        SPARK_GLM52_MODEL_VALUE_HEAD_DIMENSION,
        SPARK_GLM52_MODEL_LATENT_DIMENSION,
        SPARK_GLM52_MODEL_ROPE_DIMENSION,
        SPARK_GLM52_MODEL_DSA_INDEX_HEAD_COUNT,
        SPARK_GLM52_MODEL_DSA_INDEX_HEAD_DIMENSION,
        SPARK_GLM52_MODEL_DENSE_INTERMEDIATE_DIMENSION,
        SPARK_GLM52_MODEL_MOE_INTERMEDIATE_DIMENSION,
        SPARK_GLM52_MODEL_MOE_EXPERT_COUNT,
        0u,
        SparkGlmPackFullIdx
    };
    return &geometry;
}

static inline int32_t SparkGlmPackShape(
    SparkGlmPackShapeReq req,
    SparkGlm52StagePackTensorShape *shape)
{
    return SparkGlmPackShapeFor(SparkGlmPackGeometry(), req, shape);
}

#define SparkGlm52StagePackLayerHasFullIndexer SparkGlmPackFullIdx
#define SparkGlm52StagePackKindIsIndexer SparkGlmPackIsIdx
#define SparkGlm52StagePackKindIsNormGate SparkGlmPackIsGate
#define SparkGlm52StagePackTpShardsRows SparkGlmPackShardsRows
#define SparkGlm52StagePackKindIsLinear SparkGlmPackIsLinear
#define SparkGlm52StagePackGeometryGlm52 SparkGlmPackGeometry
#ifdef __cplusplus
#define SparkGlm52StagePackExpectedShapeFor(geo, tk, li, lc, ec, tp, sh) \
    SparkGlmPackShapeFor((geo), SparkGlmPackShapeReq{(tk), (li), (lc), (ec), (tp)}, (sh))
#define SparkGlm52StagePackExpectedShape(tk, li, lc, ec, tp, sh) \
    SparkGlmPackShape(SparkGlmPackShapeReq{(tk), (li), (lc), (ec), (tp)}, (sh))
#else
#define SparkGlm52StagePackExpectedShapeFor(geo, tk, li, lc, ec, tp, sh) \
    SparkGlmPackShapeFor((geo), (SparkGlmPackShapeReq){(tk), (li), (lc), (ec), (tp)}, (sh))
#define SparkGlm52StagePackExpectedShape(tk, li, lc, ec, tp, sh) \
    SparkGlmPackShape((SparkGlmPackShapeReq){(tk), (li), (lc), (ec), (tp)}, (sh))
#endif
