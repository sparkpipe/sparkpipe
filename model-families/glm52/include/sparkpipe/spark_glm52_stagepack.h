#pragma once

#include <stdint.h>
#include <string.h>

#include "sparkpipe/family/stagepack/spark_stagepack_wire.h"
#include "sparkpipe/spark_glm52_model.h"
#include "sparkpipe/spark_weight_codec.h"
#define SPARK_FAMILY_CAMEL Glm52
#define SPARK_FAMILY_UPPER GLM52
#define SPARK_FAMILY_LOWER glm52

#include "sparkpipe/family/spark_family.h"

#define SPARK_GLM52_STAGEPACK_MAGIC UINT32_C(0x32534c47)
#define SPARK_GLM52_STAGEPACK_FORMAT_VERSION 3u
#define SPARK_GLM52_STAGEPACK_GLOBAL_LAYER SPARK_STAGEPACK_WIRE_GLOBAL_LAYER
#define SPARK_GLM52_STAGEPACK_ALIGNMENT_BYTES SPARK_STAGEPACK_WIRE_ALIGNMENT
#define SPARK_GLM52_STAGEPACK_MODEL_REVISION_BYTES SPARK_STAGEPACK_WIRE_REVISION_BYTES
#define SPARK_GLM52_STAGEPACK_SHA256_BYTES SPARK_STAGEPACK_WIRE_SHA256_BYTES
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

typedef SparkStagePackWireHeader SparkGlm52StagePackHeader;
typedef SparkStagePackWireEntry SparkGlm52StagePackEntry;
typedef SparkStagePackWireShape SparkGlm52StagePackTensorShape;

typedef struct SparkGlm52StagePackGeometry {
    uint32_t layers, first_routed_layer, hidden, vocab, heads, query_a, query_input, query_head, nope, value;
    uint32_t latent, rope, index_heads, index_dim, dense_intermediate, expert_intermediate, experts, norm_gate_rank;
    uint32_t (*has_indexer)(uint32_t layer_index);
} SparkGlm52StagePackGeometry;

typedef struct SparkGlmPackShapeReq {
    uint32_t tensor_kind, layer_index, linear_codec, expert_codec, tp_degree;
} SparkGlmPackShapeReq;

#define SPARK_GLM52_STAGEPACK_HEADER_BYTES ((uint32_t)sizeof(SparkGlm52StagePackHeader))
#define SPARK_GLM52_STAGEPACK_ENTRY_BYTES ((uint32_t)sizeof(SparkGlm52StagePackEntry))

static inline uint32_t SparkGlmPackFullIdx(uint32_t layer_index)
{
    uint32_t grp = SPARK_GLM52_MODEL_DSA_INDEX_SHARE_GROUP_LAYER_COUNT;
    return (uint32_t)(layer_index < 3u || (layer_index >= 6u && ((layer_index - 6u) % grp) == 0u));
}

static inline uint32_t SparkGlmPackIsIdx(uint32_t kind)
{
    return (uint32_t)(kind >= SPARK_GLM52_STAGEPACK_TENSOR_INDEX_Q &&
        kind <= SPARK_GLM52_STAGEPACK_TENSOR_INDEX_NORM_BIAS);
}

static inline uint32_t SparkGlmPackIsGate(uint32_t kind)
{
    return (uint32_t)(kind >= SPARK_GLM52_STAGEPACK_TENSOR_ATTN_NORM_GATE_DOWN &&
        kind <= SPARK_GLM52_STAGEPACK_TENSOR_POST_NORM_GATE_UP);
}

static inline uint32_t SparkGlmPackShardsRows(uint32_t kind)
{
    uint32_t mask = (1u << 0u) | (1u << 2u) | (1u << 6u) | (1u << 18u) | (1u << 22u) | (1u << 24u);
    return kind < SPARK_GLM52_STAGEPACK_TENSOR_KIND_COUNT ? ((mask >> kind) & 1u) : 0u;
}

static inline uint32_t SparkGlmPackIsLinear(uint32_t kind)
{
    uint32_t mask = (1u << 4u) | (1u << 6u) | (1u << 7u) | (1u << 11u) | (1u << 13u) |
        (1u << 14u) | (1u << 18u) | (1u << 19u) | (1u << 24u) | (1u << 25u);
    return kind < SPARK_GLM52_STAGEPACK_TENSOR_KIND_COUNT ? ((mask >> kind) & 1u) : 0u;
}

#include "sparkpipe/family/stagepack/spark_stagepack_shape_bf16.h"
#include "sparkpipe/family/stagepack/spark_stagepack_glm.h"
#include "sparkpipe/family/stagepack/spark_stagepack_tp_shards_cols.h"

static inline int32_t sg_check_layer(const SparkGlm52StagePackGeometry *g, uint32_t kind, uint32_t layer)
{
    uint32_t global = SparkGlm52StagePackKindIsGlobal(kind), dense = (uint32_t)(layer < g->first_routed_layer);
    uint32_t kind_dense = SparkGlm52StagePackKindIsDense(kind);
    if ((global && layer != SPARK_GLM52_STAGEPACK_GLOBAL_LAYER) || (global == 0u && layer >= g->layers))
        return -2;
    if (SparkGlmPackIsIdx(kind) != 0u && g->has_indexer(layer) == 0u)
        return -3;
    if (SparkGlmPackIsGate(kind) != 0u &&
        (g->norm_gate_rank == 0u || (kind >= SPARK_GLM52_STAGEPACK_TENSOR_POST_NORM_GATE_DOWN && dense)))
        return -9;
    if (kind_dense != dense && (kind_dense || SparkGlm52StagePackKindIsRouted(kind) != 0u))
        return -4;
    return 0;
}

#define SG_1(c) {1u, 1u, (c)}
#define SG_H(r) {1u, (r), g->hidden}
#define SG_M(r, c) {1u, (r), (c)}
static inline int32_t sg_base_shape(
    const SparkGlm52StagePackGeometry *g,
    uint32_t kind,
    uint32_t expert_codec,
    SparkGlm52StagePackTensorShape *s)
{
    const uint32_t d[SPARK_GLM52_STAGEPACK_TENSOR_KIND_COUNT][3] = {
        SG_H(g->vocab), SG_1(g->hidden), SG_H(g->vocab), SG_1(g->hidden), SG_H(g->query_a), SG_1(g->query_a),
        SG_M(g->heads * g->query_head, g->query_input), SG_H(g->latent + g->rope), SG_1(g->latent),
        {g->heads, g->latent, g->nope}, {g->heads, g->value, g->latent}, SG_M(g->hidden, g->heads * g->value),
        SG_1(g->hidden), SG_M(g->index_heads * g->index_dim, g->query_a), SG_H(g->index_dim),
        SG_H(g->index_heads), SG_1(g->index_dim), SG_1(g->index_dim), SG_H(2u * g->dense_intermediate),
        SG_M(g->hidden, g->dense_intermediate), SG_H(g->experts), SG_1(g->experts),
        {g->experts, 2u * g->expert_intermediate, g->hidden}, {g->experts, g->hidden, g->expert_intermediate},
        SG_H(2u * g->expert_intermediate), SG_M(g->hidden, g->expert_intermediate),
        SG_H(g->norm_gate_rank), SG_M(g->hidden, g->norm_gate_rank),
        SG_H(g->norm_gate_rank), SG_M(g->hidden, g->norm_gate_rank)
    };
    SparkGlm52StagePackShapeBf16(s, d[kind][0], d[kind][1], d[kind][2]);
    if (kind == SPARK_GLM52_STAGEPACK_TENSOR_ROUTER_CORRECTION) {
        s->payload_type = SPARK_GLM52_STAGEPACK_PAYLOAD_F32;
        s->weight_codec = SPARK_WEIGHT_CODEC_NONE;
    } else if ((kind == SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_UP_GATE ||
        kind == SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_DOWN) && expert_codec != SPARK_WEIGHT_CODEC_BF16) {
        if (expert_codec < SPARK_WEIGHT_CODEC_INT6 || expert_codec > SPARK_WEIGHT_CODEC_MXFP4_E2M1)
            return -5;
        s->payload_type = SPARK_GLM52_STAGEPACK_PAYLOAD_PACKED_WEIGHT;
        s->weight_codec = expert_codec;
        s->scale_encoding = SparkWeightCodecScaleEncoding(expert_codec);
    }
    return 0;
}
#undef SG_1
#undef SG_H
#undef SG_M

static inline int32_t sg_apply_codec_tp(
    uint32_t kind,
    uint32_t linear_codec,
    uint32_t tp_degree,
    SparkGlm52StagePackTensorShape *s)
{
    if (SparkGlmPackIsLinear(kind) != 0u && linear_codec != SPARK_WEIGHT_CODEC_BF16) {
        if (linear_codec != SPARK_WEIGHT_CODEC_FP8_E4M3)
            return -8;
        s->payload_type = SPARK_GLM52_STAGEPACK_PAYLOAD_PACKED_WEIGHT;
        s->weight_codec = linear_codec;
        s->scale_encoding = SparkWeightCodecScaleEncoding(linear_codec);
    }
    uint32_t *dim = SparkGlmPackShardsRows(kind) != 0u ? &s->rows
        : (SparkGlm52StagePackTpShardsCols(kind) != 0u ? &s->columns : 0);
    if (dim != 0) {
        if (*dim == 0u || *dim % tp_degree != 0u)
            return -7;
        *dim /= tp_degree;
    }
    return 0;
}

static inline int32_t SparkGlmPackShapeFor(
    const SparkGlm52StagePackGeometry *g,
    SparkGlmPackShapeReq req,
    SparkGlm52StagePackTensorShape *shape)
{
    if (!g || !shape || req.tensor_kind >= SPARK_GLM52_STAGEPACK_TENSOR_KIND_COUNT || req.tp_degree == 0u)
        return -1;
    *shape = (SparkGlm52StagePackTensorShape){0};
    int32_t rc = sg_check_layer(g, req.tensor_kind, req.layer_index);
    if (rc == 0)
        rc = sg_base_shape(g, req.tensor_kind, req.expert_codec, shape);
    return rc != 0 ? rc : sg_apply_codec_tp(req.tensor_kind, req.linear_codec, req.tp_degree, shape);
}

static inline const SparkGlm52StagePackGeometry *SparkGlmPackGeometry(void)
{
    static const SparkGlm52StagePackGeometry geometry = {
        SPARK_GLM52_MODEL_LAYER_COUNT, SPARK_GLM52_MODEL_FIRST_ROUTED_LAYER,
        SPARK_GLM52_MODEL_HIDDEN_DIMENSION, SPARK_GLM52_MODEL_OUTPUT_VOCAB_COUNT,
        SPARK_GLM52_MODEL_HEAD_COUNT, SPARK_GLM52_MODEL_QUERY_A_DIMENSION,
        SPARK_GLM52_MODEL_QUERY_A_DIMENSION, SPARK_GLM52_MODEL_QK_HEAD_DIMENSION,
        SPARK_GLM52_MODEL_QK_NOPE_HEAD_DIMENSION, SPARK_GLM52_MODEL_VALUE_HEAD_DIMENSION,
        SPARK_GLM52_MODEL_LATENT_DIMENSION, SPARK_GLM52_MODEL_ROPE_DIMENSION,
        SPARK_GLM52_MODEL_DSA_INDEX_HEAD_COUNT, SPARK_GLM52_MODEL_DSA_INDEX_HEAD_DIMENSION,
        SPARK_GLM52_MODEL_DENSE_INTERMEDIATE_DIMENSION, SPARK_GLM52_MODEL_MOE_INTERMEDIATE_DIMENSION,
        SPARK_GLM52_MODEL_MOE_EXPERT_COUNT, 0u, SparkGlmPackFullIdx
    };
    return &geometry;
}

static inline int32_t SparkGlmPackShape(SparkGlmPackShapeReq req, SparkGlm52StagePackTensorShape *shape)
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
