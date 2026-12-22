#pragma once
#include <stdint.h>
#include "sparkpipe/spark_head_screen.h"
#include "sparkpipe/spark_gpu.h"
#include "inference/kernels/head_skl2.h"

#define SPARK_LM_CTA_THREADS 256u
#define SPARK_LM_CTA_WARPS 8u
#define SPARK_LM_HEAD_CERTIFIED_FP8_THREADS 1024u
#define SPARK_LM_HEAD_CERTIFIED_FP8_WARPS 32u
#define SPARK_LM_HEAD_CERTIFIED_FP8_ROWS 8u

static inline SparkGpuError SparkLmHostLaunchHeadCertifiedFp8Quantize(
    SparkGpuStream stream,
    const void *head_bf16,
    uint8_t *shadow_payload,
    float *shadow_scale_f32,
    float *cert_norm_f32,
    uint32_t candidate_count,
    uint32_t hidden_dimension)
{
    uint32_t blocks;
    if (head_bf16 == 0 || shadow_payload == 0 || shadow_scale_f32 == 0 ||
        cert_norm_f32 == 0 || candidate_count == 0u || hidden_dimension == 0u ||
        (hidden_dimension % SPARK_HEAD_CERTIFIED_FP8_GROUP_SIZE) != 0u) {
        return SPARK_GPU_ERROR_INVALID_VALUE;
    }
    blocks = (candidate_count + SPARK_LM_CTA_WARPS - 1u) / SPARK_LM_CTA_WARPS;
    return HEAD_SKL2_LAUNCH(
        0u, HEADSKL2_head_certified_fp8_quantize_256, blocks, 1u,
        SPARK_LM_CTA_THREADS, 0u, stream, SG_P(head_bf16), SG_P(shadow_payload),
        SG_P(shadow_scale_f32), SG_P(cert_norm_f32),
        SG_U32(candidate_count), SG_U32(hidden_dimension));
}

typedef struct SparkLmHeadCertifiedFp8Scratch {
    float *coarse_scores;
    float *bounds;
    float *hidden_norms;
    float *partial_scores;
    uint32_t *partial_candidates;
} SparkLmHeadCertifiedFp8Scratch;

static inline SparkLmHeadCertifiedFp8Scratch SparkLmHeadCertifiedFp8ScratchView(
    void *scratch,
    uint32_t vocabulary_count,
    uint32_t hidden_dimension)
{
    SparkLmHeadCertifiedFp8Scratch view;
    view.coarse_scores = (float *)scratch;
    view.bounds = view.coarse_scores + vocabulary_count;
    view.hidden_norms = view.bounds + vocabulary_count;
    view.partial_scores = view.hidden_norms +
        (hidden_dimension / SPARK_HEAD_CERTIFIED_FP8_GROUP_SIZE);
    view.partial_candidates = (uint32_t *)(view.partial_scores +
        SPARK_HEAD_CERTIFIED_FP8_PARTIAL_COUNT);
    return view;
}

static inline SparkGpuError SparkLmHostLaunchHeadCertifiedFp8B1WithScore(
    SparkGpuStream stream,
    const void *hidden_bf16,
    const void *head_weight_bf16,
    const uint8_t *shadow_payload,
    const float *shadow_scale_f32,
    const float *cert_norm_f32,
    void *scratch,
    uint32_t *candidate_ids,
    uint32_t *candidate_count,
    uint32_t *output_token_id,
    float *output_score,
    uint32_t candidate_offset,
    uint32_t row_count,
    uint32_t vocabulary_count,
    uint32_t hidden_dimension)
{
    uint32_t groups = hidden_dimension / SPARK_HEAD_CERTIFIED_FP8_GROUP_SIZE;
    uint32_t norm_blocks = (groups + SPARK_LM_CTA_WARPS - 1u) / SPARK_LM_CTA_WARPS;
    uint32_t score_blocks =
        (vocabulary_count + SPARK_LM_HEAD_CERTIFIED_FP8_WARPS - 1u) /
        SPARK_LM_HEAD_CERTIFIED_FP8_WARPS;
    SparkLmHeadCertifiedFp8Scratch view;
    SparkGpuError err;
    if (hidden_bf16 == 0 || head_weight_bf16 == 0 || shadow_payload == 0 ||
        shadow_scale_f32 == 0 || cert_norm_f32 == 0 || scratch == 0 ||
        candidate_ids == 0 || candidate_count == 0 || output_token_id == 0 ||
        output_score == 0 || row_count != 1u || vocabulary_count == 0u ||
        hidden_dimension == 0u || (hidden_dimension % 256u) != 0u) {
        return SPARK_GPU_ERROR_INVALID_VALUE;
    }
    view = SparkLmHeadCertifiedFp8ScratchView(scratch, vocabulary_count, hidden_dimension);
    err = HEAD_SKL2_LAUNCH(
        0u, HEADSKL2_head_certified_hidden_norm_256, norm_blocks, 1u,
        SPARK_LM_CTA_THREADS, 0u, stream, SG_P(hidden_bf16),
        SG_P(view.hidden_norms), SG_U32(hidden_dimension));
    if (err != SPARK_GPU_SUCCESS) {
        return err;
    }
    err = HEAD_SKL2_LAUNCH(
        0u, HEADSKL2_head_certified_fp8_score_1024, score_blocks, 1u,
        SPARK_LM_HEAD_CERTIFIED_FP8_THREADS, 0u, stream, SG_P(hidden_bf16),
        SG_P(shadow_payload), SG_P(shadow_scale_f32), SG_P(cert_norm_f32),
        SG_P(view.hidden_norms), SG_P(view.coarse_scores), SG_P(view.bounds),
        SG_U32(vocabulary_count), SG_U32(hidden_dimension));
    if (err != SPARK_GPU_SUCCESS) {
        return err;
    }
    err = HEAD_SKL2_LAUNCH(
        0u, HEADSKL2_head_certified_screen_256, 1u, 1u, SPARK_LM_CTA_THREADS,
        0u, stream, SG_P(view.coarse_scores), SG_P(view.bounds),
        SG_P(candidate_ids), SG_P(candidate_count), SG_U32(vocabulary_count));
    if (err != SPARK_GPU_SUCCESS) {
        return err;
    }
    err = HEAD_SKL2_LAUNCH(
        0u, HEADSKL2_head_certified_rescore_f32_bf16,
        SPARK_HEAD_CERTIFIED_FP8_PARTIAL_COUNT, 1u, SPARK_LM_CTA_THREADS,
        (size_t)hidden_dimension * sizeof(float), stream, SG_P(hidden_bf16),
        SG_P(head_weight_bf16), SG_P(candidate_ids), SG_P(candidate_count),
        SG_P(view.partial_scores), SG_P(view.partial_candidates),
        SG_U32(hidden_dimension));
    if (err != SPARK_GPU_SUCCESS) {
        return err;
    }
    return HEAD_SKL2_LAUNCH(
        0u, HEADSKL2_head_certified_reduce_f32, 1u, 1u, SPARK_LM_CTA_THREADS,
        0u, stream, SG_P(view.partial_scores), SG_P(view.partial_candidates),
        SG_P(output_token_id), SG_P(output_score), SG_U32(candidate_offset));
}

typedef struct SlmFp8RowCtx {
    SparkGpuStream stream;
    const void *hidden_bf16;
    const uint8_t *shadow_payload;
    const float *shadow_scale_f32;
    const float *cert_norm_f32;
    void *scratch;
    uint64_t row_floats;
    uint32_t row_count;
    uint32_t vocab_count;
    uint32_t hidden_dim;
} SlmFp8RowCtx;

static inline SparkGpuError slm_launch_fp8_score_mma(
    const SlmFp8RowCtx *ctx,
    const SparkLmHeadCertifiedFp8Scratch *view)
{
    uint32_t nb = (ctx->vocab_count + 63u) / 64u;
    uint32_t kid = ctx->row_count <= 16u ? HEADSKL2_head_certified_fp8_score_mma_16x64 :
        (ctx->row_count <= 32u ? HEADSKL2_head_certified_fp8_score_mma_32x64 :
         HEADSKL2_head_certified_fp8_score_mma_64x64);
    uint32_t tile = ctx->row_count <= 16u ? 16u : (ctx->row_count <= 32u ? 32u : 64u);
    uint32_t thr = ctx->row_count <= 16u ? 128u : 256u;
    uint32_t grid = ((ctx->row_count + tile - 1u) / tile) * nb;
    return HEAD_SKL2_LAUNCH(
        0u, kid, grid, 1u, thr, 0u, ctx->stream, SG_P(ctx->hidden_bf16),
        SG_P(ctx->shadow_payload), SG_P(ctx->shadow_scale_f32),
        SG_P(ctx->cert_norm_f32), SG_P(view->hidden_norms),
        SG_P(view->coarse_scores), SG_P(view->bounds), SG_U64(ctx->row_floats),
        SG_U32(ctx->row_count), SG_U32(ctx->vocab_count), SG_U32(ctx->hidden_dim));
}

static inline SparkGpuError slm_launch_fp8_score_rows(const SlmFp8RowCtx *ctx)
{
    uint32_t score_blocks =
        (ctx->vocab_count + SPARK_LM_HEAD_CERTIFIED_FP8_WARPS - 1u) /
        SPARK_LM_HEAD_CERTIFIED_FP8_WARPS;
    uint32_t first;
    uint32_t rows;
    for (first = 0u; first < ctx->row_count; first += rows) {
        SparkLmHeadCertifiedFp8Scratch v;
        const uint16_t *h_ptr =
            (const uint16_t *)ctx->hidden_bf16 + (uint64_t)first * ctx->hidden_dim;
        SparkGpuError err;
        rows = ctx->row_count - first < SPARK_LM_HEAD_CERTIFIED_FP8_ROWS
            ? ctx->row_count - first : SPARK_LM_HEAD_CERTIFIED_FP8_ROWS;
        v = SparkLmHeadCertifiedFp8ScratchView(
            (float *)ctx->scratch + first * ctx->row_floats,
            ctx->vocab_count, ctx->hidden_dim);
        err = HEAD_SKL2_LAUNCH(
            0u, HEADSKL2_head_certified_fp8_score_rows_1024, score_blocks, 1u,
            SPARK_LM_HEAD_CERTIFIED_FP8_THREADS, 0u, ctx->stream, SG_P(h_ptr),
            SG_P(ctx->shadow_payload), SG_P(ctx->shadow_scale_f32),
            SG_P(ctx->cert_norm_f32), SG_P(v.hidden_norms), SG_P(v.coarse_scores),
            SG_P(v.bounds), SG_U64(ctx->row_floats), SG_U32(rows),
            SG_U32(ctx->vocab_count), SG_U32(ctx->hidden_dim));
        if (err != SPARK_GPU_SUCCESS) {
            return err;
        }
    }
    return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError SparkLmHostLaunchHeadCertifiedFp8RowsWithScore(
    SparkGpuStream stream,
    const void *hidden_bf16,
    const void *head_weight_bf16,
    const uint8_t *shadow_payload,
    const float *shadow_scale_f32,
    const float *cert_norm_f32,
    void *scratch,
    uint32_t *candidate_ids,
    uint32_t *candidate_count,
    uint32_t *output_token_id,
    float *output_score,
    uint32_t candidate_offset,
    uint32_t row_count,
    uint32_t vocabulary_count,
    uint32_t hidden_dimension)
{
    uint32_t groups = hidden_dimension / SPARK_HEAD_CERTIFIED_FP8_GROUP_SIZE;
    uint32_t norm_blocks = (groups + SPARK_LM_CTA_WARPS - 1u) / SPARK_LM_CTA_WARPS;
    uint32_t partial_count = row_count <= 4u ? SPARK_HEAD_CERTIFIED_FP8_PARTIAL_COUNT :
        (row_count <= 16u ? 32u : 16u);
    uint64_t row_floats =
        SparkHeadCertifiedFp8ScratchBytes(vocabulary_count, hidden_dimension) / sizeof(float);
    SlmFp8RowCtx ctx = {
        stream, hidden_bf16, shadow_payload, shadow_scale_f32, cert_norm_f32,
        scratch, row_floats, row_count, vocabulary_count, hidden_dimension
    };
    SparkLmHeadCertifiedFp8Scratch view;
    SparkGpuError err;
    if (row_count == 1u) {
        return SparkLmHostLaunchHeadCertifiedFp8B1WithScore(
            stream, hidden_bf16, head_weight_bf16, shadow_payload,
            shadow_scale_f32, cert_norm_f32, scratch, candidate_ids,
            candidate_count, output_token_id, output_score, candidate_offset,
            1u, vocabulary_count, hidden_dimension);
    }
    if (hidden_bf16 == 0 || head_weight_bf16 == 0 || shadow_payload == 0 ||
        shadow_scale_f32 == 0 || cert_norm_f32 == 0 || scratch == 0 ||
        candidate_ids == 0 || candidate_count == 0 || output_token_id == 0 ||
        output_score == 0 || row_count == 0u || vocabulary_count == 0u ||
        hidden_dimension == 0u || (hidden_dimension % 256u) != 0u) {
        return SPARK_GPU_ERROR_INVALID_VALUE;
    }
    view = SparkLmHeadCertifiedFp8ScratchView(scratch, vocabulary_count, hidden_dimension);
    err = HEAD_SKL2_LAUNCH(
        0u, HEADSKL2_head_certified_hidden_norm_batched_256, norm_blocks, row_count,
        SPARK_LM_CTA_THREADS, 0u, stream, SG_P(hidden_bf16),
        SG_P(view.hidden_norms), SG_U64(row_floats),
        SG_U32(hidden_dimension), SG_U32(row_count));
    if (err != SPARK_GPU_SUCCESS) {
        return err;
    }
    if (row_count > SPARK_LM_HEAD_CERTIFIED_FP8_ROWS && (hidden_dimension % 64u) == 0u) {
        err = slm_launch_fp8_score_mma(&ctx, &view);
    } else {
        err = slm_launch_fp8_score_rows(&ctx);
    }
    if (err != SPARK_GPU_SUCCESS) {
        return err;
    }
    err = HEAD_SKL2_LAUNCH(
        0u, HEADSKL2_head_certified_screen_batched_512, 1u, row_count, 512u, 0u,
        stream, SG_P(view.coarse_scores), SG_P(view.bounds), SG_U64(row_floats),
        SG_P(candidate_ids), SG_P(candidate_count),
        SG_U32(vocabulary_count), SG_U32(row_count));
    if (err != SPARK_GPU_SUCCESS) {
        return err;
    }
    err = HEAD_SKL2_LAUNCH(
        0u, HEADSKL2_head_certified_rescore_batched_f32_bf16, partial_count,
        row_count, SPARK_LM_CTA_THREADS, (size_t)hidden_dimension * sizeof(float),
        stream, SG_P(hidden_bf16), SG_P(head_weight_bf16), SG_P(candidate_ids),
        SG_P(candidate_count), SG_P(view.partial_scores),
        SG_P(view.partial_candidates), SG_U64(row_floats),
        SG_U32(vocabulary_count), SG_U32(hidden_dimension), SG_U32(row_count));
    if (err != SPARK_GPU_SUCCESS) {
        return err;
    }
    return HEAD_SKL2_LAUNCH(
        0u, HEADSKL2_head_certified_reduce_batched_f32, 1u, row_count,
        SPARK_LM_CTA_THREADS, 0u, stream, SG_P(view.partial_scores),
        SG_P(view.partial_candidates), SG_U64(row_floats), SG_P(output_token_id),
        SG_P(output_score), SG_U32(candidate_offset),
        SG_U32(partial_count), SG_U32(row_count));
}
