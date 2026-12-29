#pragma once

#define K3_RMS_NORM_SIG \
	const uint16_t *src, const void *w, uint16_t *dst, uint32_t rows, \
	uint32_t dim, uint32_t stride, double eps, SparkGpuStream stream

static inline int32_t K3RmsNorm(K3_RMS_NORM_SIG)
{
	return NormSkl2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream,
			src, 0, w, 0, dst, dim, stride, (float)eps) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t K3EnsureNormed(
	const K3LayerBuffers *b, const void *norm_w, uint32_t rows, SparkGpuStream stream)
{
	if ( b->normed_ready )
		return LM_LAUNCH_OK;
#if defined(LM_GPU_LAUNCH_ACTIVE)
	LmWeightPrefetchNote(stream, norm_w, (uint64_t)K3_HIDDEN * sizeof(uint16_t));
#endif
	return K3RmsNorm(b->hidden_bf16, norm_w, b->normed_bf16, rows, K3_HIDDEN, K3_HIDDEN, K3_RMS_EPSILON, stream);
}

#define K3_SKINNY_TARGET_SIG \
	LmSkinnyDenseTarget *t, const void *w, uint16_t *bf16, float *f32, \
	uint32_t dim, uint32_t stride, uint32_t col_off

static inline void K3SkinnyTargetSet(K3_SKINNY_TARGET_SIG)
{
	*t = (LmSkinnyDenseTarget){
		.weight = w, .scale = LmScaleTensorNone(), .output_bf16 = bf16, .output_f32 = f32,
		.output_dimension = dim, .output_row_stride = stride, .output_column_offset = col_off
	};
}

static inline uint32_t K3CanFuseShared(const K3LayerBuffers *b, uint32_t rows)
{
#if defined(LM_GPU_LAUNCH_ACTIVE)
	uint32_t in_dim = K3_RANK_DIM(b, routed_up_input, K3_ROUTED_EXPERT_HIDDEN);
	uint32_t ok = b->fuse_shared_out && K3_EXPERT_CELLS(b) && b->tp_sharded && !b->routed_up_scale;
	uint32_t wave = b->shared_out_bf16 && (rows > 64u || b->prefill_wave) && !b->row_invariant;
	uint32_t al = !(in_dim % 32u) && LmIsAligned16(b->latent_bf16) && LmIsAligned16(b->routed_up_weight);
	return ok && wave && al && LmIsAligned16(b->shared_out_bf16) && LmIsAligned16(b->hidden_bf16);
#else
	(void)b;
	(void)rows;
	return 0u;
#endif
}
#define K3CanFuseRoutedUpShared K3CanFuseShared

static inline uint32_t K3ExpertCellKernel(const K3LayerBuffers *b, uint32_t in_dim, uint32_t out_dim)
{
	return b->expert_interleave && LmSkinnyCellShapeFits(in_dim, out_dim, b->expert_tile_k) != 0u;
}

#define K3_SKINNY_ROWS_SIG \
	const void *weight, const uint16_t *source, uint16_t *dst_bf16, float *dst_f32, \
	uint32_t rows, uint32_t in_dim, uint32_t out_dim, uint32_t split, SparkGpuStream stream

static inline int32_t K3SkinnyRows(K3_SKINNY_ROWS_SIG)
{
	return LmSkinnyDenseEntry(&(const LmSkinnyCallReq){
		LM_FMT_BF16, weight, LmScaleTensorNone(), source, dst_bf16, dst_f32, 0, 0, rows,
		0u, 0u, 0u, 0u, in_dim, out_dim, 0u, 0u, 1u, split != 0u, stream
	});
}

#if defined(LM_GPU_LAUNCH_ACTIVE)
typedef struct K3ExactSplitArgs
{
	K3SplitKTarget t[2];
	const uint16_t *activation;
	uint32_t rows, input_dim, count, pad[7];
} K3ExactSplitArgs;

K3_LAYER_ASSERT(sizeof(K3SplitKTarget) == 40u && sizeof(K3ExactSplitArgs) == 128u &&
	offsetof(K3ExactSplitArgs, activation) == 80u && offsetof(K3ExactSplitArgs, rows) == 88u &&
	offsetof(K3ExactSplitArgs, input_dim) == 92u && offsetof(K3ExactSplitArgs, count) == 96u,
	"K3ExactSplitArgs layout matches skl2 blob[128, 8]");

#define K3_EXACT_SPLIT_SIG \
	const LmSkinnyDenseTarget *targets, uint32_t count, const uint16_t *activation, \
	uint32_t rows, uint32_t input_dimension, SparkGpuStream stream

static inline int32_t K3ExactSplitLaunch(K3_EXACT_SPLIT_SIG)
{
	uint32_t in_ok = targets && activation && count && count <= 2u && rows &&
		!(input_dimension & 7u) && input_dimension / 8u >= LM_SKINNY_SPLIT_WARPS * 32u && LmIsAligned16(activation);
	if ( !in_ok )
		return LmSkinnyDenseMultiC(LM_FMT_BF16, targets, count, activation, rows,
			input_dimension, stream, 1u, 1u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
	K3ExactSplitArgs args = { .activation = activation, .rows = rows, .input_dim = input_dimension, .count = count };
	uint32_t total_tasks = 0u;
	for ( uint32_t p = 0u; p < count; ++p )
	{
		uint32_t tok = targets[p].weight && LmIsAligned16(targets[p].weight) &&
			targets[p].output_dimension && (targets[p].output_bf16 || targets[p].output_f32);
		if ( !tok )
			return LmSkinnyDenseMultiC(LM_FMT_BF16, targets, count, activation, rows,
				input_dimension, stream, 1u, 1u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
		args.t[p].weight = targets[p].weight;
		args.t[p].out_bf16 = targets[p].output_bf16;
		args.t[p].out_f32 = targets[p].output_f32;
		args.t[p].n = targets[p].output_dimension;
		args.t[p].stride = targets[p].output_row_stride ? targets[p].output_row_stride : targets[p].output_dimension;
		args.t[p].col_offset = targets[p].output_column_offset;
		args.t[p].first_tile = total_tasks;
		total_tasks += (targets[p].output_dimension + 3u) / 4u;
		LmWeightPrefetchNote(stream, args.t[p].weight, (uint64_t)args.t[p].n * input_dimension * sizeof(uint16_t));
	}
	return K3Skl2_k3_exact_split_8x4_256(total_tasks, (rows + 7u) / 8u, 1u, 0u, 1u, stream, &args) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
#define K3ExactSplitMultiLaunch K3ExactSplitLaunch

#define K3_SPLITK_ONE_SIG \
	const void *w, uint16_t *out, uint32_t n, const uint16_t *act, float *scratch, \
	uint32_t rows, uint32_t k, uint32_t split_k, uint16_t *situ_out, SparkGpuStream stream

static inline int32_t K3SplitKOne(K3_SPLITK_ONE_SIG)
{
	K3SplitKTarget st[1] = { { .weight = w, .out_bf16 = out, .n = n, .stride = n } };
	return K3SplitK(st, 1u, act, scratch, rows, k, split_k, situ_out, stream);
}

#define K3_ROW_DISPATCH_4(rows, f1, f4, f8, f16, ...) \
	((rows) == 1u ? f1(__VA_ARGS__) : (rows) <= 4u ? f4(__VA_ARGS__) : (rows) <= 8u ? f8(__VA_ARGS__) : f16(__VA_ARGS__))
#endif

static inline uint32_t K3ProjectStreams(uint32_t in_dim, const uint16_t *acc)
{
	return !acc && !(in_dim % K3_STREAM_INPUT_MULTIPLE);
}

#define K3_PROJECT_ACC_SIG \
	const K3LayerBuffers *b, const uint16_t *source, const void *weight, const void *weight_scale, \
	uint16_t *destination, uint16_t *accumulate, uint32_t rows, uint32_t input_dimension, \
	uint32_t output_dimension, uint32_t multiprocessors, SparkGpuStream stream

static inline int32_t K3ProjectAcc(K3_PROJECT_ACC_SIG)
{
	int32_t status;
	if ( weight_scale )
		LM_LAUNCH_REFUSE("k3 projection: a %u x %u projection came with a weight scale; "
			"K3 projections are unquantised and experts go weight-only\n",
			output_dimension, input_dimension);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	uint32_t wide = !accumulate && !b->prefill_wave && rows > LM_SKINNY_ROWS_WIDE && rows <= 64u &&
		!b->row_invariant && output_dimension >= 2048u && !(output_dimension & 1u) && !(input_dimension & 7u) &&
		LmIsAligned16(source) && LmIsAligned16(weight) && LmIsAligned16(destination);
	if ( wide )
		return K3WideMmaLaunch(weight, source, destination, rows, input_dimension, output_dimension, stream);
#endif
	if ( !accumulate && ((rows <= LM_SKINNY_ROWS_WIDE && !b->prefill_wave) || b->row_invariant) )
	{
		status = K3SkinnyRows(weight, source, destination, 0, rows, input_dimension, output_dimension, 0u, stream);
		if ( status != LM_LAUNCH_ERR_SHAPE )
			return status;
		LM_LAUNCH_REFUSE("k3 projection: the skinny kernel refused %u rows of a %u x %u projection; "
			"waves of up to %u rows and row-invariant waves "
			"run on it, so the weight and activation need 16-byte alignment and an input that is a multiple of 8\n",
			rows, output_dimension, input_dimension, LM_SKINNY_ROWS_WIDE);
	}
#if defined(LM_GPU_LAUNCH_ACTIVE)
	LmWeightPrefetchNote(stream, weight, (uint64_t)output_dimension * input_dimension * sizeof(uint16_t));
#endif
	if ( K3ProjectStreams(input_dimension, accumulate) )
	{
		status = LmStreamGemmDenseC(LM_FMT_BF16, weight, LmScaleTensorNone(), source, destination,
			0, rows, input_dimension, output_dimension, 0u, 0u, multiprocessors, stream);
		if ( status != LM_LAUNCH_ERR_SHAPE )
			return status;
		LM_LAUNCH_REFUSE("k3 projection: the stream GEMM refused %u rows of a %u x %u projection; "
			"prefill waves with an input that is a multiple "
			"of %u run on it, so the output must be even and the operands 16-byte aligned\n",
			rows, output_dimension, input_dimension, K3_STREAM_INPUT_MULTIPLE);
	}
	LmGemmArguments gemm = {
		.scale_a = LmScaleTensorNone(), .scale_b = LmScaleTensorNone(),
		.group_row_offset = b->dense_row_offset, .group_tile_prefix = b->dense_tile_prefix,
		.output_bf16 = destination, .accumulate_bf16 = accumulate
	};
	uint32_t tk = LmGemmSelectTileK(64u, input_dimension);
	status = (tk != 64u && tk != 32u) ? LM_LAUNCH_ERR_SHAPE :
		LmGemmLaunchAsymmetricC(LM_FMT_BF16, LM_FMT_BF16, K3_LAYER_TILE_N, tk, K3_LAYER_STAGES, 0u,
			SPARK_ACTIVATION_CODEC_NONE, 0u, &gemm, source, weight, rows, rows, 1u, 1u,
			input_dimension, output_dimension, multiprocessors, 0u, stream);
	if ( status == LM_LAUNCH_ERR_SHAPE || status == LM_LAUNCH_ERR_TILE )
		LM_LAUNCH_REFUSE("k3 projection: the tiled GEMM refused %u rows of a %u x %u projection; "
			"accumulating prefill waves run on it, so the input "
			"must be a multiple of %u\n", rows, output_dimension, input_dimension, K3_TILED_INPUT_MULTIPLE);
	return status;
}

#define K3_PROJECT_SIG \
	const K3LayerBuffers *b, const uint16_t *src, const void *w, const void *ws, uint16_t *dst, \
	uint32_t rows, uint32_t in_dim, uint32_t out_dim, uint32_t mps, SparkGpuStream stream

static inline int32_t K3ProjectC(K3_PROJECT_SIG)
{
	return K3ProjectAcc(b, src, w, ws, dst, 0, rows, in_dim, out_dim, mps, stream);
}

static inline uint32_t K3VecGrid2(uint32_t dim, const void *a, const void *b)
{
	return K3VecGrid3(dim, a, b, 0);
}

static inline int32_t K3SharedUp(
	const K3LayerBuffers *b, uint32_t rows, uint16_t *intermediate, uint32_t mps, SparkGpuStream stream)
{
	uint32_t w1_rows = K3_RANK_DIM(b, shared_w1_rows, K3_SHARED_INTERMEDIATE * 2u);
	uint32_t ch = K3_RANK_DIM(b, shared_w2_input, K3_SHARED_INTERMEDIATE);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	uint32_t al = !b->shared_w1_scale && w1_rows == ch * 2u && !(ch & 1u) &&
		LmIsAligned16(b->shared_w1_weight) && LmIsAligned16(b->normed_bf16) && LmIsAligned16(intermediate);
	if ( al )
	{
		if ( (rows > 64u || b->prefill_wave) && !b->row_invariant )
			return K3SharedMma(b->shared_w1_weight, b->normed_bf16, intermediate, rows, ch, stream);
		uint32_t spk = !b->prefill_wave && rows > LM_SKINNY_ROWS_WIDE && rows <= 64u &&
			!b->row_invariant && b->gate_up_bf16 && !(ch % 16u);
		if ( spk )
			return K3SplitKOne(b->shared_w1_weight, 0, w1_rows,
				b->normed_bf16, (float *)b->gate_up_bf16, rows, K3_HIDDEN, 4u, intermediate, stream);
		uint32_t sk_ok = (rows <= LM_SKINNY_ROWS_WIDE && !b->prefill_wave) || b->row_invariant;
		if ( sk_ok )
		{
			LmWeightPrefetchNote(stream, b->shared_w1_weight, (uint64_t)w1_rows * K3_HIDDEN * sizeof(uint16_t));
			return K3_ROW_DISPATCH_4(rows, K3Skl2_k3_shared_w1_situ_skinny_r1,
					K3Skl2_k3_shared_w1_situ_skinny_r4, K3Skl2_k3_shared_w1_situ_skinny_r8,
					K3Skl2_k3_shared_w1_situ_skinny_r16, ch, (rows + 15u) / 16u, 1u, 0u, 1u, stream,
					b->shared_w1_weight, b->normed_bf16, intermediate, rows, K3_HIDDEN, ch,
					K3_SITU_BETA, K3_SITU_LINEAR_BETA) == SPARK_GPU_SUCCESS
				? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		}
	}
#endif
	int32_t s = K3ProjectC(b, b->normed_bf16, b->shared_w1_weight, b->shared_w1_scale,
		b->gate_up_bf16, rows, K3_HIDDEN, w1_rows, mps, stream);
	if ( s != LM_LAUNCH_OK )
		return s;
	return NormSkl2_lm_situ_mul_pdl(rows, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, intermediate,
			ch, (uint64_t)ch, K3_SITU_BETA, K3_SITU_LINEAR_BETA, 1u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
#define K3LayerSharedUpC K3SharedUp

static inline int32_t K3SharedDown(
	const K3LayerBuffers *b, uint32_t rows, const uint16_t *intermediate, uint32_t mps, SparkGpuStream stream)
{
	return K3ProjectAcc(b, intermediate, b->shared_w2_weight, b->shared_w2_scale, b->shared_out_bf16,
		b->tp_sharded ? 0 : b->attnres_partial_bf16, rows,
		K3_RANK_DIM(b, shared_w2_input, K3_SHARED_INTERMEDIATE), K3_HIDDEN, mps, stream);
}
#define K3LayerSharedDownC K3SharedDown

static inline int32_t K3MoeOutput(
	const K3LayerBuffers *b, uint32_t rows, uint32_t mps, SparkGpuStream stream)
{
	int32_t s;
	uint32_t in_dim = K3_RANK_DIM(b, routed_up_input, K3_ROUTED_EXPERT_HIDDEN);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	uint32_t mma_ok = b->tp_sharded && !b->routed_up_scale && (rows > 64u || b->prefill_wave) &&
		!b->row_invariant && !(in_dim % 32u) && LmIsAligned16(b->latent_bf16) &&
		LmIsAligned16(b->routed_up_weight) && LmIsAligned16(b->hidden_bf16);
	if ( mma_ok )
		s = K3RoutedUpMma(b->routed_up_weight, b->latent_bf16,
			K3CanFuseShared(b, rows) ? b->shared_out_bf16 : 0, b->hidden_bf16, rows, in_dim, K3_HIDDEN, stream);
	else
#endif
		s = K3ProjectAcc(b, b->latent_bf16, b->routed_up_weight, b->routed_up_scale, b->hidden_bf16,
			b->tp_sharded ? 0 : b->attnres_partial_bf16, rows, in_dim, K3_HIDDEN, mps, stream);
	if ( s != LM_LAUNCH_OK || K3_EXPERT_CELLS(b) )
		return s;
	s = K3SharedUp(b, rows, b->intermediate_bf16, mps, stream);
	return s != LM_LAUNCH_OK ? s : K3SharedDown(b, rows, b->intermediate_bf16, mps, stream);
}
#define K3LayerMoeOutputC K3MoeOutput

#if defined(LM_GPU_LAUNCH_ACTIVE)
static inline int32_t K3MoeCellsFast(
	const K3LayerBuffers *b, uint32_t rows, uint32_t packed_rows, uint32_t ch, SparkGpuStream stream)
{
	uint32_t al = b->expert_tile_k == LM_SKINNY_CELL_TILE_K && b->group_tile_prefix_w1 &&
		packed_rows <= 65535u && packed_rows == rows * K3_TOP_K && !(ch % LM_SKINNY_CELL_TILE_K) &&
		LmSkinnyAligned(b->expert_w1_weight) && LmSkinnyAligned(b->expert_w2_weight) &&
		LmSkinnyAligned(b->latent_full_bf16) && LmSkinnyAligned(b->gate_up_bf16) &&
		LmSkinnyAligned(b->intermediate_bf16) && LmSkinnyAligned(b->latent_bf16);
	if ( !al )
		return -999;
	if ( (rows > LM_SKINNY_ROWS_WIDE || b->prefill_wave) && !b->row_invariant && !(ch % (LM_SKINNY_CELL_NEURONS * 4u)) )
		return K3CellsMma(b->expert_w1_weight, b->expert_w2_weight, b->latent_full_bf16, b->gate_up_bf16,
			b->intermediate_bf16, b->latent_bf16, b->group_row_offset, b->route_source_token,
			b->route_packed_row, b->route_weight, b->group_tile_prefix_w1, rows, packed_rows, ch, stream);
	if ( ((rows <= LM_SKINNY_ROWS_WIDE && !b->prefill_wave) || b->row_invariant) && !(ch % LM_SKINNY_CELL_NEURONS) )
		return K3CellsSkinny(b->expert_w1_weight, b->expert_w2_weight, b->latent_full_bf16, b->gate_up_bf16,
			b->intermediate_bf16, b->latent_bf16, b->group_row_offset, b->route_expert, b->route_source_token,
			b->route_packed_row, b->route_weight, b->group_tile_prefix_w1, rows, packed_rows, ch, stream);
	return -999;
}
#endif

#define K3_MOE_CELLS_SIG \
	const K3LayerBuffers *b, uint32_t rows, uint32_t packed_rows, \
	uint32_t mps, SparkGpuStream stream, uint32_t phase

static inline int32_t K3MoeCells(K3_MOE_CELLS_SIG)
{
	uint32_t slice = K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN), ch = b->expert_w1_output / 2u;
	if ( !b->tp_sharded || !b->expert_interleave || b->expert_w2_input != ch )
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( !phase )
		return K3ProjectC(b, b->normed_bf16, b->routed_down_weight, b->routed_down_scale,
			b->latent_bf16, rows, K3_HIDDEN, slice, mps, stream);
#if defined(LM_GPU_LAUNCH_ACTIVE)
	int32_t fast = K3MoeCellsFast(b, rows, packed_rows, ch, stream);
	if ( fast != -999 )
		return fast;
#endif
	uint32_t mma = (rows > LM_SKINNY_ROWS_WIDE || b->prefill_wave) && !b->row_invariant;
	int32_t s = mma
		? LmCellMmaExperts(b->expert_w1_weight, b->latent_full_bf16, b->gate_up_bf16, b->group_row_offset,
			b->route_source_token, K3_EXPERTS, packed_rows, 0u, K3_ROUTED_EXPERT_HIDDEN,
			b->expert_w1_output, b->expert_tile_k, stream)
		: LmSkinnyCellExperts(b->expert_w1_weight, b->latent_full_bf16, b->gate_up_bf16, b->group_row_offset,
			b->route_source_token, K3_EXPERTS, packed_rows, rows, 0u, K3_ROUTED_EXPERT_HIDDEN,
			b->expert_w1_output, b->expert_tile_k, stream);
	if ( s != LM_LAUNCH_OK )
		return s;
	if ( NormSkl2_lm_situ_mul_pdl(packed_rows, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16,
				ch, (uint64_t)ch, K3_SITU_BETA, K3_SITU_LINEAR_BETA, 1u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	s = mma
		? LmCellMmaExperts(b->expert_w2_weight, b->intermediate_bf16, b->gate_up_bf16, b->group_row_offset,
			0, K3_EXPERTS, packed_rows, 1u, ch, K3_ROUTED_EXPERT_HIDDEN, b->expert_tile_k, stream)
		: LmSkinnyCellExperts(b->expert_w2_weight, b->intermediate_bf16, b->gate_up_bf16, b->group_row_offset,
			0, K3_EXPERTS, packed_rows, rows, 1u, ch, K3_ROUTED_EXPERT_HIDDEN, b->expert_tile_k, stream);
	if ( s != LM_LAUNCH_OK )
		return s;
	return NormSkl2_lm_moe_finalize_pdl(K3VecGrid2(K3_ROUTED_EXPERT_HIDDEN, b->gate_up_bf16, b->latent_bf16),
			LmLaunchGridRows(rows), 1u, 0u, 1u, stream, b->gate_up_bf16, b->route_packed_row,
			b->route_weight, b->latent_bf16, rows, K3_TOP_K, K3_ROUTED_EXPERT_HIDDEN) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
#define K3LayerMoeCellsC K3MoeCells

static inline int32_t K3DenseMlpBody(
	const K3LayerBuffers *b, uint32_t rows, uint16_t *dst, uint32_t mps, SparkGpuStream stream)
{
	uint32_t mid = K3_RANK_DIM(b, dense_down_input, K3_DENSE_INTERMEDIATE);
	int32_t st = K3ProjectC(b, b->normed_bf16, b->dense_gate_up_weight, b->dense_gate_up_scale, b->gate_up_bf16,
		rows, K3_HIDDEN, K3_RANK_DIM(b, dense_gate_up_rows, K3_DENSE_INTERMEDIATE * 2u), mps, stream);
	if ( st != LM_LAUNCH_OK )
		return st;
	if ( NormSkl2_lm_situ_mul_pdl(rows, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16,
				mid, (uint64_t)mid, K3_SITU_BETA, K3_SITU_LINEAR_BETA, 1u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return K3ProjectAcc(b, b->intermediate_bf16, b->dense_down_weight, b->dense_down_scale, dst,
		b->tp_sharded ? 0 : b->attnres_partial_bf16, rows, mid, K3_HIDDEN, mps, stream);
}
#define K3LayerDenseMlpBodyC K3DenseMlpBody

static inline int32_t K3DenseMlp(const K3LayerBuffers *b, uint32_t rows, uint32_t mps, SparkGpuStream stream)
{
	int32_t st = K3EnsureNormed(b, b->mlp_norm_weight, rows, stream);
	return st != LM_LAUNCH_OK ? st : K3DenseMlpBody(b, rows, b->hidden_bf16, mps, stream);
}
#define K3LayerDenseMlpC K3DenseMlp

#define K3_HEAD_SIG \
	const K3LayerBuffers *b, const void *head_norm_weight, const void *head_weight, \
	const uint32_t *token_ids, uint32_t vocabulary, uint32_t rows, SparkGpuStream stream

static inline int32_t K3Head(K3_HEAD_SIG)
{
	uint32_t tiles = (vocabulary + K3_HEAD_TILE - 1u) / K3_HEAD_TILE;
	if ( NormSkl2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream,
				b->hidden_bf16, 0, head_norm_weight, 0, b->normed_bf16,
				K3_HIDDEN, K3_HIDDEN, K3_RMS_EPSILON) != SPARK_GPU_SUCCESS ||
			LmHeadCandidateC(1u, tiles, rows, stream, b->normed_bf16, head_weight, token_ids,
				b->head_candidate_score, b->head_candidate_token, K3_HIDDEN, vocabulary) != SPARK_GPU_SUCCESS ||
			LmHeadCommitC(1u, rows, stream, b->head_candidate_score, b->head_candidate_token,
				tiles, b->output_token, b->output_score) != SPARK_GPU_SUCCESS ||
			SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t K3ProjShapeFits(const char *name, uint32_t in_dim, uint32_t out_dim)
{
	if ( !in_dim || !out_dim || in_dim % K3_TILED_INPUT_MULTIPLE )
		LM_LAUNCH_REFUSE("k3 projection %s: this rank's %u x %u slice has an input that is not a nonzero multiple of %u, "
			"so neither the skinny kernel nor a prefill GEMM can run it; reshard the pack\n",
			name, out_dim, in_dim, K3_TILED_INPUT_MULTIPLE);
	if ( !(in_dim % K3_STREAM_INPUT_MULTIPLE) && (out_dim & 1u) )
		LM_LAUNCH_REFUSE("k3 projection %s: this rank's %u x %u slice takes the stream GEMM for prefill, "
			"which needs an even output; reshard the pack\n", name, out_dim, in_dim);
	return LM_LAUNCH_OK;
}

static inline int32_t K3ProjShapes(const K3LayerBuffers *b)
{
	K3_LAYER_ASSERT(K3_HIDDEN % K3_STREAM_INPUT_MULTIPLE == 0u && K3_Q_LORA_RANK % K3_STREAM_INPUT_MULTIPLE == 0u &&
		K3_KDA_KEY_DIM % K3_STREAM_INPUT_MULTIPLE == 0u && K3_KDA_KEY_DIM % 2u == 0u && K3_Q_LORA_RANK % 2u == 0u &&
		K3_MLA_KV_A_DIM % 2u == 0u && K3_INDEX_DIM % 2u == 0u && K3_INDEX_QUERY % 2u == 0u && K3_INDEX_HEADS % 2u == 0u,
		"stream GEMM shape invariants");
	static const char *const nm[14] = {
		"kda_qkv_beta", "kda_gate", "kda_decay_up", "kda_out", "mla_q_up", "mla_gate", "mla_out",
		"mla_q_b", "shared_w1", "shared_w2", "routed_up", "routed_down", "dense_gate_up", "dense_down"
	};
	const uint32_t ins[14] = {
		K3_HIDDEN, K3_HIDDEN, K3_KDA_KEY_DIM, K3_RANK_DIM(b, kda_out_input, K3_KDA_V_DIM),
		K3_Q_LORA_RANK, K3_HIDDEN, K3_RANK_DIM(b, mla_out_input, K3_MLA_OUT_DIM), K3_Q_LORA_RANK,
		K3_HIDDEN, K3_RANK_DIM(b, shared_w2_input, K3_SHARED_INTERMEDIATE),
		K3_RANK_DIM(b, routed_up_input, K3_ROUTED_EXPERT_HIDDEN), K3_HIDDEN,
		K3_HIDDEN, K3_RANK_DIM(b, dense_down_input, K3_DENSE_INTERMEDIATE)
	};
	const uint32_t outs[14] = {
		K3_RANK_DIM(b, kda_qkvb_rows, K3_KDA_QKVB_FUSED_ROWS), K3_RANK_DIM(b, kda_gate_rows, K3_KDA_V_DIM),
		K3_RANK_DIM(b, kda_decay_up_rows, K3_KDA_QK_DIM), K3_HIDDEN,
		K3_RANK_DIM(b, mla_q_up_rows, K3_MLA_Q_DIM), K3_RANK_DIM(b, mla_gate_rows, K3_MLA_OUT_DIM),
		K3_HIDDEN, K3_RANK_DIM(b, mla_heads_rank, K3_MLA_HEADS) * K3_MHA_QK,
		K3_RANK_DIM(b, shared_w1_rows, K3_SHARED_INTERMEDIATE * 2u), K3_HIDDEN,
		K3_HIDDEN, K3_RANK_DIM(b, routed_down_rows, K3_ROUTED_EXPERT_HIDDEN),
		K3_RANK_DIM(b, dense_gate_up_rows, K3_DENSE_INTERMEDIATE * 2u), K3_HIDDEN
	};
	for ( uint32_t i = 0u; i < 14u; i++ )
	{
		int32_t st = K3ProjShapeFits(nm[i], ins[i], outs[i]);
		if ( st != LM_LAUNCH_OK )
			return st;
	}
	return LM_LAUNCH_OK;
}
#define K3ProjectionShapes K3ProjShapes
