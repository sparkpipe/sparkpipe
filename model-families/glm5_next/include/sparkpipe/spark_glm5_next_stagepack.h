#ifndef SPARKPIPE_SPARK_GLM5_NEXT_STAGEPACK_H
#define SPARKPIPE_SPARK_GLM5_NEXT_STAGEPACK_H

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "sparkpipe/family/stagepack/spark_stagepack_wire.h"
#include "sparkpipe/spark_glm5_next_model.h"
#include "sparkpipe/spark_weight_codec.h"

#define GLM5_NEXT_PACK_MAGIC UINT32_C(0x33584C47)
#define GLM5_NEXT_PACK_VERSION 1u
#define GLM5_NEXT_PACK_GLOBAL_LAYER SPARK_STAGEPACK_WIRE_GLOBAL_LAYER
#define GLM5_NEXT_PACK_ALIGNMENT SPARK_STAGEPACK_WIRE_ALIGNMENT
#define GLM5_NEXT_PACK_FLAG_MTP UINT32_C(0x00000001)
#define GLM5_NEXT_PACK_MAX_TENSORS 2048u
#define GLM5_NEXT_SPLIT_NONE 0u
#define GLM5_NEXT_SPLIT_ROWS 1u
#define GLM5_NEXT_SPLIT_COLUMNS 2u

enum {
    GLM5_NEXT_PAYLOAD_BF16 = 1,
    GLM5_NEXT_PAYLOAD_F32 = 2,
    GLM5_NEXT_PAYLOAD_U32 = 3,
    GLM5_NEXT_PAYLOAD_PACKED = 4
};

enum {
    GLM5_NEXT_T_EMBEDDING = 0,
    GLM5_NEXT_T_FINAL_NORM,
    GLM5_NEXT_T_LM_HEAD,
    GLM5_NEXT_T_ATTN_NORM,
    GLM5_NEXT_T_Q_A,
    GLM5_NEXT_T_Q_A_NORM,
    GLM5_NEXT_T_Q_B,
    GLM5_NEXT_T_KV_A,
    GLM5_NEXT_T_KV_A_NORM,
    GLM5_NEXT_T_KV_B_KEY_T,
    GLM5_NEXT_T_KV_B_VALUE,
    GLM5_NEXT_T_ATTN_OUTPUT,
    GLM5_NEXT_T_POST_ATTN_NORM,
    GLM5_NEXT_T_INDEX_Q,
    GLM5_NEXT_T_INDEX_K,
    GLM5_NEXT_T_INDEX_HEAD,
    GLM5_NEXT_T_INDEX_NORM_WEIGHT,
    GLM5_NEXT_T_INDEX_NORM_BIAS,
    GLM5_NEXT_T_DENSE_GATE_UP,
    GLM5_NEXT_T_DENSE_DOWN,
    GLM5_NEXT_T_ROUTER,
    GLM5_NEXT_T_ROUTER_CORRECTION,
    GLM5_NEXT_T_EXPERT_UP_GATE,
    GLM5_NEXT_T_EXPERT_DOWN,
    GLM5_NEXT_T_SHARED_GATE_UP,
    GLM5_NEXT_T_SHARED_DOWN,
    GLM5_NEXT_T_KDA_QKV_BETA,
    GLM5_NEXT_T_KDA_DECAY_GATE_DOWN,
    GLM5_NEXT_T_KDA_DECAY_UP,
    GLM5_NEXT_T_KDA_GATE_UP,
    GLM5_NEXT_T_KDA_Q_CONV,
    GLM5_NEXT_T_KDA_K_CONV,
    GLM5_NEXT_T_KDA_V_CONV,
    GLM5_NEXT_T_KDA_DECAY_BIAS,
    GLM5_NEXT_T_KDA_HEAD_LOG_SCALE,
    GLM5_NEXT_T_KDA_OUT_NORM,
    GLM5_NEXT_T_KDA_OUT,
    GLM5_NEXT_T_HC_ATTN_FN,
    GLM5_NEXT_T_HC_ATTN_BASE,
    GLM5_NEXT_T_HC_ATTN_SCALE,
    GLM5_NEXT_T_HC_FFN_FN,
    GLM5_NEXT_T_HC_FFN_BASE,
    GLM5_NEXT_T_HC_FFN_SCALE,
    GLM5_NEXT_T_INDEX_COMPRESS_APE,
    GLM5_NEXT_T_INDEX_COMPRESS_GATE,
    GLM5_NEXT_T_MTP_EH_PROJ,
    GLM5_NEXT_T_MTP_ENORM,
    GLM5_NEXT_T_MTP_HNORM,
    GLM5_NEXT_T_MTP_SHARED_NORM,
    GLM5_NEXT_T_COUNT
};

typedef SparkStagePackWireHeader Glm5NextPackHeader;
typedef SparkStagePackWireEntry Glm5NextPackEntry;

static inline uint32_t gn_dsa_kind(uint32_t kind)
{
    if ((kind >= GLM5_NEXT_T_Q_A && kind <= GLM5_NEXT_T_ATTN_OUTPUT) ||
        (kind >= GLM5_NEXT_T_INDEX_Q && kind <= GLM5_NEXT_T_INDEX_NORM_BIAS))
        return 1u;
    return (uint32_t)(kind == GLM5_NEXT_T_INDEX_COMPRESS_APE || kind == GLM5_NEXT_T_INDEX_COMPRESS_GATE);
}

static inline uint32_t gn_layer_kind_ok(uint32_t kind, uint32_t layer, uint32_t mtp)
{
    uint32_t dense = (uint32_t)(layer < SPARK_GLM5_NEXT_MODEL_FIRST_ROUTED_LAYER);
    if (kind >= GLM5_NEXT_T_HC_ATTN_FN && kind <= GLM5_NEXT_T_HC_FFN_SCALE)
        return (uint32_t)(mtp == 0u);
    if (kind >= GLM5_NEXT_T_MTP_EH_PROJ && kind <= GLM5_NEXT_T_MTP_SHARED_NORM)
        return mtp;
    if (kind == GLM5_NEXT_T_DENSE_GATE_UP || kind == GLM5_NEXT_T_DENSE_DOWN)
        return (uint32_t)(dense && mtp == 0u);
    if (kind >= GLM5_NEXT_T_ROUTER && kind <= GLM5_NEXT_T_SHARED_DOWN)
        return (uint32_t)(dense == 0u);
    return 1u;
}

static inline uint32_t gn_kind_allowed(uint32_t kind, uint32_t layer)
{
    uint32_t mtp = (uint32_t)(layer == SPARK_GLM5_NEXT_MODEL_MTP_LAYER_INDEX);
    if (kind <= GLM5_NEXT_T_LM_HEAD)
        return (uint32_t)(layer == GLM5_NEXT_PACK_GLOBAL_LAYER);
    if (layer > SPARK_GLM5_NEXT_MODEL_MTP_LAYER_INDEX)
        return 0u;
    if (gn_dsa_kind(kind) != 0u)
        return (uint32_t)(mtp || (layer < SPARK_GLM5_NEXT_MODEL_LAYER_COUNT &&
            !SPARK_GLM5_NEXT_MODEL_LAYER_IS_KDA(layer)));
    if (kind >= GLM5_NEXT_T_KDA_QKV_BETA && kind <= GLM5_NEXT_T_KDA_OUT)
        return (uint32_t)(layer < SPARK_GLM5_NEXT_MODEL_LAYER_COUNT && SPARK_GLM5_NEXT_MODEL_LAYER_IS_KDA(layer));
    return gn_layer_kind_ok(kind, layer, mtp);
}

#define GN_H SPARK_GLM5_NEXT_MODEL_HIDDEN_DIMENSION
#define GN_B0(r, c) {1u, 1u, (r), (c), 0u}
#define GN_B1(c) {1u, 1u, 1u, (c), 0u}
#define GN_BR(r, c) {1u, 1u, (r), (c), 1u}
#define GN_BC(r, c) {1u, 1u, (r), (c), 2u}
#define GN_F0(r, c) {2u, 1u, (r), (c), 0u}
#define GN_H0(r) {1u, 1u, (r), GN_H, 0u}
#define GN_HR(r) {1u, 1u, (r), GN_H, 1u}
#define GN_HC(c) {1u, 1u, GN_H, (c), 2u}
static const uint32_t gn_shape_table[GLM5_NEXT_T_COUNT][5] = {
    GN_HR(SPARK_GLM5_NEXT_MODEL_OUTPUT_VOCAB_COUNT), GN_B1(GN_H),
    GN_HR(SPARK_GLM5_NEXT_MODEL_OUTPUT_VOCAB_COUNT), GN_B1(GN_H),
    GN_H0(SPARK_GLM5_NEXT_MODEL_MLA_QUERY_A_DIMENSION), GN_B1(SPARK_GLM5_NEXT_MODEL_MLA_QUERY_A_DIMENSION),
    GN_BR(SPARK_GLM5_NEXT_MODEL_MLA_QUERY_B_DIMENSION, SPARK_GLM5_NEXT_MODEL_MLA_QUERY_A_DIMENSION),
    GN_H0(SPARK_GLM5_NEXT_MODEL_MLA_KV_A_DIMENSION), GN_B1(SPARK_GLM5_NEXT_MODEL_MLA_LATENT_DIMENSION),
    {1u, SPARK_GLM5_NEXT_MODEL_MLA_HEAD_COUNT, SPARK_GLM5_NEXT_MODEL_MLA_LATENT_DIMENSION,
        SPARK_GLM5_NEXT_MODEL_MLA_QK_NOPE_HEAD_DIMENSION, 0u},
    {1u, SPARK_GLM5_NEXT_MODEL_MLA_HEAD_COUNT, SPARK_GLM5_NEXT_MODEL_MLA_VALUE_HEAD_DIMENSION,
        SPARK_GLM5_NEXT_MODEL_MLA_LATENT_DIMENSION, 0u},
    GN_HC(SPARK_GLM5_NEXT_MODEL_MLA_ATTENTION_PROJECTION_DIMENSION), GN_B1(GN_H),
    GN_B0(SPARK_GLM5_NEXT_MODEL_INDEX_QUERY_DIMENSION, SPARK_GLM5_NEXT_MODEL_MLA_QUERY_A_DIMENSION),
    GN_H0(SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_DIMENSION), GN_H0(SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_COUNT),
    GN_B1(SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_DIMENSION), GN_B1(SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_DIMENSION),
    GN_HR(2u * SPARK_GLM5_NEXT_MODEL_DENSE_INTERMEDIATE_DIMENSION),
    GN_HC(SPARK_GLM5_NEXT_MODEL_DENSE_INTERMEDIATE_DIMENSION),
    GN_H0(SPARK_GLM5_NEXT_MODEL_MOE_EXPERT_COUNT), GN_F0(1u, SPARK_GLM5_NEXT_MODEL_MOE_EXPERT_COUNT),
    {4u, SPARK_GLM5_NEXT_MODEL_MOE_EXPERT_COUNT, 2u * SPARK_GLM5_NEXT_MODEL_MOE_INTERMEDIATE_DIMENSION, GN_H, 1u},
    {4u, SPARK_GLM5_NEXT_MODEL_MOE_EXPERT_COUNT, GN_H, SPARK_GLM5_NEXT_MODEL_MOE_INTERMEDIATE_DIMENSION, 2u},
    GN_HR(2u * SPARK_GLM5_NEXT_MODEL_MOE_INTERMEDIATE_DIMENSION),
    GN_HC(SPARK_GLM5_NEXT_MODEL_MOE_INTERMEDIATE_DIMENSION),
    GN_HR(3u * SPARK_GLM5_NEXT_MODEL_KDA_QKV_DIMENSION + SPARK_GLM5_NEXT_MODEL_KDA_HEAD_COUNT),
    GN_H0(2u * SPARK_GLM5_NEXT_MODEL_KDA_LOW_RANK_GATE_BOTTLENECK),
    GN_BR(SPARK_GLM5_NEXT_MODEL_KDA_QKV_DIMENSION, SPARK_GLM5_NEXT_MODEL_KDA_LOW_RANK_GATE_BOTTLENECK),
    GN_BR(SPARK_GLM5_NEXT_MODEL_KDA_QKV_DIMENSION, SPARK_GLM5_NEXT_MODEL_KDA_LOW_RANK_GATE_BOTTLENECK),
    GN_BR(SPARK_GLM5_NEXT_MODEL_KDA_QKV_DIMENSION, SPARK_GLM5_NEXT_MODEL_KDA_SHORT_CONV_KERNEL),
    GN_BR(SPARK_GLM5_NEXT_MODEL_KDA_QKV_DIMENSION, SPARK_GLM5_NEXT_MODEL_KDA_SHORT_CONV_KERNEL),
    GN_BR(SPARK_GLM5_NEXT_MODEL_KDA_QKV_DIMENSION, SPARK_GLM5_NEXT_MODEL_KDA_SHORT_CONV_KERNEL),
    {2u, 1u, 1u, SPARK_GLM5_NEXT_MODEL_KDA_QKV_DIMENSION, 2u},
    {2u, 1u, 1u, SPARK_GLM5_NEXT_MODEL_KDA_HEAD_COUNT, 2u},
    GN_F0(1u, SPARK_GLM5_NEXT_MODEL_KDA_HEAD_KEY_DIMENSION), GN_HC(SPARK_GLM5_NEXT_MODEL_KDA_QKV_DIMENSION),
    GN_F0(SPARK_GLM5_NEXT_MODEL_HC_MIX_DIMENSION, SPARK_GLM5_NEXT_MODEL_HC_FN_COLUMNS),
    GN_F0(1u, SPARK_GLM5_NEXT_MODEL_HC_MIX_DIMENSION), GN_F0(1u, SPARK_GLM5_NEXT_MODEL_HC_SCALE_COUNT),
    GN_F0(SPARK_GLM5_NEXT_MODEL_HC_MIX_DIMENSION, SPARK_GLM5_NEXT_MODEL_HC_FN_COLUMNS),
    GN_F0(1u, SPARK_GLM5_NEXT_MODEL_HC_MIX_DIMENSION), GN_F0(1u, SPARK_GLM5_NEXT_MODEL_HC_SCALE_COUNT),
    GN_F0(SPARK_GLM5_NEXT_MODEL_INDEX_KPOOL, SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_DIMENSION),
    GN_H0(SPARK_GLM5_NEXT_MODEL_INDEX_HEAD_DIMENSION), GN_B0(GN_H, 2u * GN_H),
    GN_B1(GN_H), GN_B1(GN_H), GN_B1(GN_H)
};
#undef GN_H
#undef GN_B0
#undef GN_B1
#undef GN_BR
#undef GN_BC
#undef GN_F0
#undef GN_H0
#undef GN_HR
#undef GN_HC

static inline int32_t gn_split_dim(uint32_t sp, uint32_t tp_degree, uint32_t *rows, uint32_t *cols)
{
    uint32_t *dim = sp == GLM5_NEXT_SPLIT_ROWS ? rows : 0;
    if (sp == GLM5_NEXT_SPLIT_COLUMNS)
        dim = cols;
    if (!dim)
        return 0;
    if (*dim % tp_degree != 0u)
        return -2;
    *dim /= tp_degree;
    return 0;
}

static inline int32_t gn_entry_check(
    const Glm5NextPackEntry *e,
    uint32_t expert_codec,
    uint32_t tp_degree,
    uint64_t file_bytes)
{
    if (tp_degree == 0u || e->tensor_kind >= GLM5_NEXT_T_COUNT ||
        gn_kind_allowed(e->tensor_kind, e->layer_index) == 0u)
        return -1;
    const uint32_t *sh = gn_shape_table[e->tensor_kind];
    uint32_t pt = sh[0], grp = sh[1], rows = sh[2], cols = sh[3];
    if (gn_split_dim(sh[4], tp_degree, &rows, &cols) != 0)
        return -2;
    bool pk = pt == GLM5_NEXT_PAYLOAD_PACKED;
    uint32_t codec = pt == GLM5_NEXT_PAYLOAD_BF16 ? SPARK_WEIGHT_CODEC_BF16 : SPARK_WEIGHT_CODEC_NONE;
    if (pk)
        codec = expert_codec;
    uint32_t enc = pk ? SparkWeightCodecScaleEncoding(expert_codec) : SPARK_WEIGHT_SCALE_ENCODING_NONE;
    bool meta_ok = e->payload_type == pt && e->weight_codec == codec && e->scale_encoding == enc;
    if (!meta_ok || e->group_count != grp || e->rows != rows || e->columns != cols)
        return -3;
    uint64_t eb = pt == GLM5_NEXT_PAYLOAD_BF16 ? 2u : 4u;
    uint64_t pay = pk ? SparkWeightCodecPayloadBytes(codec, (uint64_t)grp * rows, cols)
        : (uint64_t)grp * rows * cols * eb;
    uint64_t scale = pk ? SparkWeightCodecScaleBytes(codec, grp, rows, cols) : 0u;
    return spw_entry_bounds(e, pay, scale, 0u, file_bytes);
}

#define Glm5NextPackKindAllowed gn_kind_allowed
#define Glm5NextPackEntryCheck gn_entry_check

#endif
