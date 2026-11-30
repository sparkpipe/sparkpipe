#pragma once
#include <cstdio>
#include "inference/kernels/gemm.cuh"
#include "runtime/launch.h"
#include "sparkpipe/spark_weight_codec.h"
#include <stdint.h>
#include <string.h>
#include "sparkpipe/spark_gpu.h"

template<class Format>
static int32_t LmGemmValidateScaleTensor(
    const LmScaleTensor *scale,
    uint32_t required_group_count,
    uint32_t required_row_count,
    uint32_t required_input_dimension)
{
    if (LmScaleTensorIsValid(scale) == 0u)
        return LM_LAUNCH_ERR_SHAPE;
    if (Format::kScaleGroup == 0u)
        return scale->encoding == LM_SCALE_ENCODING_NONE ? LM_LAUNCH_OK : LM_LAUNCH_ERR_SHAPE;
    if (scale->encoding == LM_SCALE_ENCODING_NONE ||
        scale->group_count != required_group_count ||
        scale->row_count != required_row_count ||
        scale->input_dimension != required_input_dimension ||
        scale->k_group_size != Format::kScaleGroup)
        return LM_LAUNCH_ERR_SHAPE;
    return LM_LAUNCH_OK;
}

template<
    class FormatA,
    class FormatB,
    uint32_t TILE_N,
    uint32_t TILE_K,
    uint32_t STAGES,
    uint32_t WARPS,
    bool INDIRECT_A = false,
    uint32_t ACTIVATION_CODEC = SPARK_ACTIVATION_CODEC_NONE,
    bool INTERLEAVED_B = false>
static int32_t LmGemmLaunchAsymmetric(
    LmGemmArguments *args,
    const void *activation_bytes,
    const void *weight_bytes,
    uint32_t packed_rows,
    uint32_t tokens,
    uint32_t top_k,
    uint32_t group_count,
    uint32_t input_dimension,
    uint32_t output_dimension,
    uint32_t multiprocessors,
    bool grouped,
    SparkGpuStream stream)
{
    LmLaunchShape shape;
    LmLaunchPlan plan;
    int32_t status;
    constexpr bool k_tail = !INDIRECT_A && ACTIVATION_CODEC == SPARK_ACTIVATION_CODEC_NONE && !INTERLEAVED_B &&
        FormatA::kScaleGroup == 0u && FormatB::kScaleGroup == 0u;

    static_assert(
        FormatA::kMmaM == FormatB::kMmaM &&
        FormatA::kMmaN == FormatB::kMmaN &&
        FormatA::kMmaK == FormatB::kMmaK,
        "both operands must decode into the same MMA geometry");
    if (args == 0 || activation_bytes == 0 || weight_bytes == 0 ||
        packed_rows == 0u || tokens == 0u || top_k == 0u ||
        group_count == 0u || input_dimension == 0u ||
        output_dimension == 0u || multiprocessors == 0u ||
        args->group_row_offset == 0)
        return LM_LAUNCH_ERR_SHAPE;
    if constexpr ( INDIRECT_A )
    {
        if ( grouped == false || args->source_row_map == 0 || args->source_row_count != tokens )
            return LM_LAUNCH_ERR_SHAPE;
    }
    else if ( args->source_row_map != 0 || args->source_row_count != 0u )
        return LM_LAUNCH_ERR_SHAPE;
    if constexpr ( INTERLEAVED_B )
    {
        if ( (TILE_K != 128u && TILE_K != 32u) || (TILE_N % 16u) != 0u ||
            (input_dimension % TILE_K) != 0u || (output_dimension % 16u) != 0u )
            return LM_LAUNCH_ERR_SHAPE;
    }
    if (grouped)
    {
        uint64_t expected_packed_rows = (uint64_t)tokens * top_k;
        if (group_count <= 1u || args->group_tile_prefix == 0 ||
            expected_packed_rows != packed_rows)
            return LM_LAUNCH_ERR_SHAPE;
    }
    else if (group_count != 1u || top_k != 1u || packed_rows != tokens ||
        args->prefix_built != 0u)
        return LM_LAUNCH_ERR_SHAPE;
    if ((args->output_bf16 == 0) == (args->output_f32 == 0))
    {
        fprintf(stderr, "sparkpipe_gemm: output plane unset in=%u out=%u\n",
            input_dimension, output_dimension);
        return LM_LAUNCH_ERR_OUTPUT;
    }
    if (args->output_f32 != 0 && args->accumulate_bf16 != 0)
    {
        fprintf(stderr, "sparkpipe_gemm: f32 output with bf16 accumulate in=%u out=%u\n",
            input_dimension, output_dimension);
        return LM_LAUNCH_ERR_OUTPUT;
    }
    if (args->output_row_stride == 0u)
        args->output_row_stride = output_dimension;
    if (args->output_column_offset > args->output_row_stride ||
        output_dimension > args->output_row_stride - args->output_column_offset)
    {
        fprintf(stderr, "sparkpipe_gemm: output slice out=%u offset=%u stride=%u in=%u\n",
            output_dimension, args->output_column_offset,
            args->output_row_stride, input_dimension);
        return LM_LAUNCH_ERR_OUTPUT;
    }
    status = LmGemmValidateScaleTensor<FormatA>(
        &args->scale_a, 1u, INDIRECT_A ? tokens : packed_rows, input_dimension);
    if (status != LM_LAUNCH_OK)
        return status;
    if constexpr ( !INTERLEAVED_B )
    {
        status = LmGemmValidateScaleTensor<FormatB>(
            &args->scale_b, group_count, output_dimension, input_dimension);
        if (status != LM_LAUNCH_OK)
            return status;
    }
    if (!k_tail && (input_dimension % TILE_K) != 0u)
        return LM_LAUNCH_ERR_SHAPE;
    if ( ACTIVATION_CODEC != SPARK_ACTIVATION_CODEC_NONE &&
        (input_dimension % SparkActivationCodecGroupSize(ACTIVATION_CODEC)) != 0u )
        return LM_LAUNCH_ERR_SHAPE;

    memset(&shape, 0, sizeof(shape));
    shape.tokens = tokens;
    shape.top_k = top_k;
    shape.expert_count = group_count;
    shape.input_dimension = input_dimension;
    shape.output_dimension = output_dimension;
    shape.stored_bits = FormatB::kStoredBits;
    shape.stored_bits_a = FormatA::kStoredBits;
    shape.tile_n = TILE_N;
    shape.tile_k = TILE_K;
    shape.stages = STAGES;
    shape.interleaved_b = INTERLEAVED_B ? 1u : 0u;
    shape.k_tail = k_tail ? 1u : 0u;
    status = LmLaunchPlanBuild(&shape, multiprocessors, &plan);
    if (status != LM_LAUNCH_OK)
        return status;

    args->group_count = group_count;
    args->input_dimension = input_dimension;
    args->output_dimension = output_dimension;
    args->activation_bytes = activation_bytes;
    if (group_count > 1u && args->prefix_built == 0u)
    {
        const uint32_t shift = plan.tile_m == 64u ? 6u : (plan.tile_m == 32u ? 5u : 4u);
        if (LmLinearSkl2Launch(LINEARSKL2_std_gemm_build_tile_prefix_32, 1u, 32u, stream,
            args->group_row_offset, args->group_tile_prefix, shift,
            (output_dimension + TILE_N - 1u) / TILE_N, group_count) != SPARK_GPU_SUCCESS)
            return LM_LAUNCH_ERR_LAUNCH;
    }
    const uint32_t n_tiles = (output_dimension + 63u) / 64u;
    uint32_t slots = 1u;
    dim3 grid(n_tiles, (packed_rows + 63u) / 64u, 1u);
    uint32_t mode_flags = 0u;
    uint32_t rows_or_groups = packed_rows;
    if (grouped)
    {
        slots = (uint32_t)(((uint64_t)packed_rows + (uint64_t)group_count * 64u - 1u) / ((uint64_t)group_count * 64u));
        if (slots < 1u)
            slots = 1u;
        if (slots > 8u)
            slots = 8u;
        grid = dim3(n_tiles, group_count, slots);
        mode_flags = 1u | (slots << 8u);
        rows_or_groups = group_count;
    }
    const uint32_t *src_map = INDIRECT_A ? args->source_row_map : (const uint32_t *)0;
    const uint32_t src_cnt = INDIRECT_A ? args->source_row_count : 0u;
    if constexpr ( INTERLEAVED_B )
    {
        struct { const void *p[16]; } segs;
        memset(&segs, 0, sizeof(segs));
        segs.p[0] = weight_bytes;
        const uint64_t grp_bytes = (uint64_t)(input_dimension / TILE_K) * (output_dimension / 16u) * 17u * (TILE_K / 2u);
        return LmLinearSkl2Launch(LINEARSKL2_std_cell_mma_128, grid, 128u, stream,
            segs, (const uint16_t *)activation_bytes, (uint16_t *)args->output_bf16, (float *)args->output_f32,
            (uint16_t *)args->accumulate_bf16, args->group_row_offset, src_map, args->frame_error,
            grp_bytes, (uint64_t)0u, 0u, 0u, 0u, TILE_K, mode_flags, rows_or_groups, src_cnt,
            input_dimension, output_dimension, args->output_row_stride, args->output_column_offset) == SPARK_GPU_SUCCESS
            ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
    }
    const uint32_t w_grp_chunks = (uint32_t)(((uint64_t)output_dimension * input_dimension * FormatB::kStoredBits / 8u) >> 4u);
    return LmLinearSkl2Launch(LmLinearSkl2Ids<FormatB>::kGemm, grid, 128u, stream,
        (const uint8_t *)weight_bytes, (const uint16_t *)activation_bytes,
        (uint16_t *)args->output_bf16, (float *)args->output_f32, (uint16_t *)args->accumulate_bf16,
        (const uint8_t *)args->scale_b.data, (const float *)args->scale_b.global_data,
        args->group_row_offset, src_map, args->frame_error,
        w_grp_chunks, (uint32_t)args->scale_b.group_stride_entries, (uint32_t)args->scale_b.row_group_stride_entries,
        args->scale_b.row_group_size != 0u ? args->scale_b.row_group_size : 1u,
        mode_flags, rows_or_groups, src_cnt,
        input_dimension, output_dimension, args->output_row_stride, args->output_column_offset) == SPARK_GPU_SUCCESS
        ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

template<
    class WeightFormat,
    uint32_t TILE_N,
    uint32_t STAGES,
    uint32_t WARPS,
    bool INDIRECT_A,
    uint32_t ACTIVATION_CODEC>
static int32_t LmGemmWeightOnlyLaunchMode(
    LmGemmArguments *args,
    const void *activation_bf16,
    const void *weight_bytes,
    uint32_t packed_rows,
    uint32_t tokens,
    uint32_t top_k,
    uint32_t group_count,
    uint32_t input_dimension,
    uint32_t output_dimension,
    uint32_t multiprocessors,
    bool grouped,
    SparkGpuStream stream)
{
    constexpr uint32_t tile_k =
        LmTileKIsTmaLoadable(64u,LmBf16Format::kStoredBits,LmBf16Format::kTmaSwizzle) &&
        LmTileKIsTmaLoadable(64u,WeightFormat::kStoredBits,WeightFormat::kTmaSwizzle) ? 64u :
        LmTileKIsTmaLoadable(128u,LmBf16Format::kStoredBits,LmBf16Format::kTmaSwizzle) &&
        LmTileKIsTmaLoadable(128u,WeightFormat::kStoredBits,WeightFormat::kTmaSwizzle) ? 128u : 256u;
    return LmGemmLaunchAsymmetric<
        LmBf16Format, WeightFormat, TILE_N, tile_k, STAGES, WARPS, INDIRECT_A, ACTIVATION_CODEC>(
            args, activation_bf16, weight_bytes, packed_rows, tokens, top_k, group_count,
            input_dimension, output_dimension, multiprocessors, grouped, stream);
}

template<
    class WeightFormat,
    uint32_t TILE_N,
    uint32_t STAGES,
    uint32_t WARPS,
    uint32_t ACTIVATION_CODEC = SPARK_ACTIVATION_CODEC_NONE>
static int32_t LmGemmWeightOnlyLaunch(
    LmGemmArguments *args,
    const void *activation_bf16,
    const void *weight_bytes,
    uint32_t packed_rows,
    uint32_t tokens,
    uint32_t top_k,
    uint32_t group_count,
    uint32_t input_dimension,
    uint32_t output_dimension,
    uint32_t multiprocessors,
    bool grouped,
    SparkGpuStream stream)
{
    return LmGemmWeightOnlyLaunchMode<WeightFormat,TILE_N,STAGES,WARPS,false,ACTIVATION_CODEC>(
        args, activation_bf16, weight_bytes, packed_rows, tokens, top_k, group_count,
        input_dimension, output_dimension, multiprocessors, grouped, stream);
}

template<
    class WeightFormat,
    uint32_t TILE_N,
    uint32_t STAGES,
    uint32_t WARPS,
    uint32_t ACTIVATION_CODEC = SPARK_ACTIVATION_CODEC_NONE>
static int32_t LmGemmWeightOnlyIndirectLaunch(
    LmGemmArguments *args,
    const void *activation_bf16,
    const void *weight_bytes,
    uint32_t packed_rows,
    uint32_t tokens,
    uint32_t top_k,
    uint32_t group_count,
    uint32_t input_dimension,
    uint32_t output_dimension,
    uint32_t multiprocessors,
    SparkGpuStream stream)
{
    return LmGemmWeightOnlyLaunchMode<WeightFormat,TILE_N,STAGES,WARPS,true,ACTIVATION_CODEC>(
        args, activation_bf16, weight_bytes, packed_rows, tokens, top_k, group_count,
        input_dimension, output_dimension, multiprocessors, true, stream);
}

template<
    class WeightFormat,
    uint32_t TILE_N,
    uint32_t STAGES,
    uint32_t WARPS,
    uint32_t TILE_K = 128u>
static int32_t LmGemmWeightOnlyInterleavedLaunch(
    LmGemmArguments *args,
    const void *activation_bf16,
    const void *weight_bytes,
    uint32_t packed_rows,
    uint32_t tokens,
    uint32_t top_k,
    uint32_t group_count,
    uint32_t input_dimension,
    uint32_t output_dimension,
    uint32_t multiprocessors,
    bool grouped,
    SparkGpuStream stream)
{
    return LmGemmLaunchAsymmetric<
        LmBf16Format, WeightFormat, TILE_N, TILE_K, STAGES, WARPS,
        false, SPARK_ACTIVATION_CODEC_NONE, true>(
        args, activation_bf16, weight_bytes, packed_rows, tokens, top_k, group_count,
        input_dimension, output_dimension, multiprocessors, grouped, stream);
}

template<
    class WeightFormat,
    uint32_t TILE_N,
    uint32_t STAGES,
    uint32_t WARPS,
    uint32_t TILE_K = 128u>
static int32_t LmGemmWeightOnlyIndirectInterleavedLaunch(
    LmGemmArguments *args,
    const void *activation_bf16,
    const void *weight_bytes,
    uint32_t packed_rows,
    uint32_t tokens,
    uint32_t top_k,
    uint32_t group_count,
    uint32_t input_dimension,
    uint32_t output_dimension,
    uint32_t multiprocessors,
    SparkGpuStream stream)
{
    return LmGemmLaunchAsymmetric<
        LmBf16Format, WeightFormat, TILE_N, TILE_K, STAGES, WARPS,
        true, SPARK_ACTIVATION_CODEC_NONE, true>(
        args, activation_bf16, weight_bytes, packed_rows, tokens, top_k, group_count,
        input_dimension, output_dimension, multiprocessors, true, stream);
}

template<
    class Format,
    uint32_t TILE_N,
    uint32_t TILE_K,
    uint32_t STAGES,
    uint32_t WARPS>
static int32_t LmGemmLaunch(
    LmGemmArguments *args,
    const void *activation_bytes,
    const void *weight_bytes,
    uint32_t packed_rows,
    uint32_t tokens,
    uint32_t top_k,
    uint32_t group_count,
    uint32_t input_dimension,
    uint32_t output_dimension,
    uint32_t multiprocessors,
    bool grouped,
    SparkGpuStream stream)
{
    return LmGemmLaunchAsymmetric<Format, Format, TILE_N, TILE_K, STAGES, WARPS>(
        args, activation_bytes, weight_bytes, packed_rows, tokens, top_k, group_count,
        input_dimension, output_dimension, multiprocessors, grouped, stream);
}

template<class Format, uint32_t TILE_N, uint32_t STAGES, uint32_t WARPS>
static int32_t LmGemmLaunchTileK(
    LmGemmArguments *args,
    const void *activation_bytes,
    const void *weight_bytes,
    uint32_t packed_rows,
    uint32_t tokens,
    uint32_t top_k,
    uint32_t group_count,
    uint32_t input_dimension,
    uint32_t output_dimension,
    uint32_t multiprocessors,
    bool grouped,
    SparkGpuStream stream)
{
    uint32_t tile_k = LmGemmSelectTileK(Format::kTileK, input_dimension);
    if ( tile_k == Format::kTileK )
        return LmGemmLaunch<Format,TILE_N,Format::kTileK,STAGES,WARPS>(
            args, activation_bytes, weight_bytes, packed_rows, tokens, top_k,
            group_count, input_dimension, output_dimension, multiprocessors,
            grouped, stream);
    if ( tile_k == 32u )
        return LmGemmLaunch<Format,TILE_N,32u,STAGES,WARPS>(
            args, activation_bytes, weight_bytes, packed_rows, tokens, top_k,
            group_count, input_dimension, output_dimension, multiprocessors,
            grouped, stream);
    return LM_LAUNCH_ERR_SHAPE;
}
