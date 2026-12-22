#ifndef SPARKPIPE_GEMMA4_STAGE_MLP_HELPERS_H
#define SPARKPIPE_GEMMA4_STAGE_MLP_HELPERS_H

typedef struct GemmaMlpCtx
{
	GemmaState *state;
	const GemmaConfig *cfg;
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
	const GemmaLayer *layer;
	uint32_t rows;
	uint32_t ffn;
	uint32_t exact;
	uint32_t act_mode;
	bool prefill;
	bool has_rt;
	bool fused_rt;
	bool done;
} GemmaMlpCtx;

static inline uint32_t GemmaActMode(const GemmaConfig *cfg, const GemmaLayer *layer)
{
	if (cfg->gelu_mlp != 0u)
		return 0u;
	if (layer->swiglu_limit != (float)INFINITY)
		return 2u;
	return 1u;
}

static inline uint32_t GemmaSkinnyBucket(uint32_t rows)
{
	if (rows == 1u)
		return 0u;
	if (rows <= 4u)
		return 1u;
	if (rows <= 8u)
		return 2u;
	return 3u;
}

static inline void GemmaMlpInitCtx(GemmaMlpCtx *ctx, GemmaState *state,
	const SparkStageRunnerStep *step, SparkGpuStream stream, const GemmaLayer *layer)
{
	const GemmaConfig *cfg = GemmaCfg(state);
	ctx->state = state;
	ctx->cfg = cfg;
	ctx->step = step;
	ctx->stream = stream;
	ctx->layer = layer;
	ctx->rows = step->rows;
	ctx->ffn = layer->ffn_rows;
	ctx->exact = step->commit == 0u ? 1u : 0u;
	ctx->act_mode = GemmaActMode(cfg, layer);
	ctx->prefill = CudaStagePrefillWave(step);
	ctx->has_rt = cfg->moe != 0u && cfg->sigmoid_router != 0u && layer->router_proj != 0;
	ctx->fused_rt = false;
	ctx->done = false;
	state->router_fused_done = 0u;
}

static inline uint32_t GemmaRouterTileM(uint32_t rows)
{
	if (rows <= 16u)
		return 16u;
	if (rows <= 32u)
		return 32u;
	return 64u;
}

static inline uint32_t GemmaRouterThreads(uint32_t rows)
{
	if (rows <= 16u)
		return 64u;
	if (rows <= 32u)
		return 128u;
	return 256u;
}

static inline uint32_t GemmaRouterTileId(uint32_t rows)
{
	if (rows <= 16u)
		return (uint32_t)GEMMA4SKL2_g4_dense_gu_rt_mma_16x32;
	if (rows <= 32u)
		return (uint32_t)GEMMA4SKL2_g4_dense_gu_rt_mma_32x32;
	return (uint32_t)GEMMA4SKL2_g4_dense_gu_rt_mma_64x32;
}

static inline SparkStatus GemmaMlpRouterFloat(GemmaMlpCtx *ctx)
{
	const GemmaConfig *cfg = ctx->cfg;
	const bool rows_ok = ctx->prefill || ctx->rows >= 64u;
	const bool shape_ok = (ctx->ffn & 31u) == 0u && (cfg->experts & 1u) == 0u;
	if (!rows_ok || !shape_ok)
		return SPARK_STATUS_OK;
	const uint32_t tm = GemmaRouterTileM(ctx->rows);
	const uint32_t th = GemmaRouterThreads(ctx->rows);
	const uint32_t id = GemmaRouterTileId(ctx->rows);
	if (GemmaLaunchGateUpActMma(tm, 32u, th, 0u, true, id,
		ctx->layer->gate_up, ctx->layer->router_proj, ctx->state->normed,
		ctx->state->intermediate, ctx->state->router_probs, ctx->rows,
		cfg->hidden, ctx->ffn, cfg->experts, ctx->act_mode,
		ctx->layer->swiglu_limit, ctx->stream) != LM_LAUNCH_OK)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	ctx->state->router_fused_done = 1u;
	ctx->done = true;
	return SPARK_STATUS_OK;
}

static inline void GemmaMlpRouterDual(GemmaMlpCtx *ctx)
{
	const GemmaConfig *cfg = ctx->cfg;
	const uint32_t gu = 2u * ctx->ffn;
	const uint32_t ex = cfg->experts;
	const bool align16 = (gu + ex <= 1024u) && (gu & 15u) == 0u && (ex & 15u) == 0u;
	const bool align32 = (gu & 31u) == 0u && (ex & 31u) == 0u;
	if (!align16 && !align32)
		return;
	if (GemmaDualDenseMma(ctx->layer->gate_up, ctx->layer->router_proj, ctx->state->normed,
		ctx->state->gate_up, ctx->state->router_logits, ctx->rows,
		cfg->hidden, gu, ex, ctx->stream) == LM_LAUNCH_OK)
	{
		ctx->fused_rt = true;
		ctx->state->router_fused_done = 1u;
	}
}

static inline SparkStatus GemmaMlpTryRouter(GemmaMlpCtx *ctx)
{
	const bool wave_ok = ctx->prefill || (ctx->exact == 0u && ctx->rows > 8u);
	if (!ctx->has_rt || !wave_ok || (ctx->cfg->hidden & 63u) != 0u)
		return SPARK_STATUS_OK;
	if (ctx->cfg->router_float != 0u)
		return GemmaMlpRouterFloat(ctx);
	GemmaMlpRouterDual(ctx);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaMlpSkinnySplit(GemmaMlpCtx *ctx)
{
	static const uint32_t kRm[4] = { 1u, 4u, 8u, 16u };
	static const uint32_t kId[4] = {
		GEMMA4SKL2_g4_exact_split_gu_r1, GEMMA4SKL2_g4_exact_split_gu_r4,
		GEMMA4SKL2_g4_exact_split_gu_r8, GEMMA4SKL2_g4_exact_split_gu_r16
	};
	const GemmaConfig *cfg = ctx->cfg;
	const bool rt = ctx->has_rt && cfg->experts <= LM_SKINNY_SPLIT_MAX_OUTPUTS;
	const uint32_t idx = GemmaSkinnyBucket(ctx->rows);
	const uint32_t rm = kRm[idx];
	const uint32_t npg = (rm == 4u || rm == 8u) ? 2u : 1u;
	const uint32_t rt_nt = rt ? (cfg->experts + 2u * npg - 1u) / (2u * npg) : 0u;
	const uint32_t nt = (ctx->ffn + npg - 1u) / npg + rt_nt;
	const uint32_t rt_ex = rt ? cfg->experts : 0u;
	const uint32_t use_lg = (rt && cfg->router_float == 0u) ? 1u : 0u;
	const uint32_t use_pr = (rt && cfg->router_float != 0u) ? 1u : 0u;
	const SparkGpuArg a[12] = {
		SparkGpuArgP(ctx->layer->gate_up),
		SparkGpuArgP(rt ? ctx->layer->router_proj : 0),
		SparkGpuArgP(ctx->state->normed),
		SparkGpuArgP(ctx->state->intermediate),
		SparkGpuArgP(use_lg != 0u ? ctx->state->router_logits : 0),
		SparkGpuArgP(use_pr != 0u ? ctx->state->router_probs : 0),
		SparkGpuArgU32(ctx->rows),
		SparkGpuArgU32(cfg->hidden),
		SparkGpuArgU32(ctx->ffn),
		SparkGpuArgU32(rt_ex),
		SparkGpuArgU32(ctx->act_mode),
		SparkGpuArgF32(ctx->layer->swiglu_limit)
	};
	const uint32_t grid_y = (ctx->rows + rm - 1u) / rm;
	if (Gemma4Skl2LaunchArgs(kId[idx], nt, grid_y, 1u, GM_THREADS, 1u, 0u, ctx->stream, a, 12u)
		!= SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if (rt)
		ctx->state->router_fused_done = 1u;
	ctx->done = true;
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaMlpSkinnyAct(GemmaMlpCtx *ctx)
{
	static const uint32_t kId[4] = {
		GEMMA4SKL2_g4_exact_gate_up_act_r1, GEMMA4SKL2_g4_exact_gate_up_act_r4,
		GEMMA4SKL2_g4_exact_gate_up_act_r8, GEMMA4SKL2_g4_exact_gate_up_act_r16
	};
	const uint32_t idx = GemmaSkinnyBucket(ctx->rows);
	const SparkGpuArg a[8] = {
		SparkGpuArgP(ctx->layer->gate_up),
		SparkGpuArgP(ctx->state->normed),
		SparkGpuArgP(ctx->state->intermediate),
		SparkGpuArgU32(ctx->rows),
		SparkGpuArgU32(ctx->cfg->hidden),
		SparkGpuArgU32(ctx->ffn),
		SparkGpuArgU32(ctx->act_mode),
		SparkGpuArgF32(ctx->layer->swiglu_limit)
	};
	const uint32_t grid_x = (ctx->ffn + 3u) / 4u;
	if (Gemma4Skl2LaunchArgs(kId[idx], grid_x, 1u, 1u, 128u, 1u, 0u, ctx->stream, a, 8u)
		!= SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	ctx->done = true;
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaMlpTrySkinny(GemmaMlpCtx *ctx)
{
	const bool row_ok = ctx->rows <= 8u || ctx->exact != 0u;
	const bool gate_ok = !ctx->done && !ctx->fused_rt && !ctx->prefill;
	if (!gate_ok || !row_ok || (ctx->cfg->hidden & 7u) != 0u)
		return SPARK_STATUS_OK;
	const uint32_t gu = 2u * ctx->ffn;
	if (gu <= LM_SKINNY_SPLIT_MAX_OUTPUTS && ctx->cfg->hidden >= 2048u)
		return GemmaMlpSkinnySplit(ctx);
	if (gu > LM_SKINNY_SPLIT_MAX_OUTPUTS && ctx->cfg->hidden >= 256u && ctx->rows <= 16u)
		return GemmaMlpSkinnyAct(ctx);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaMlpDenseMma(GemmaMlpCtx *ctx)
{
	const uint32_t rows = ctx->rows;
	const uint32_t ffn = ctx->ffn;
	uint32_t tm = 16u;
	uint32_t tn = 16u;
	uint32_t th = 32u;
	uint32_t smem = 0u;
	uint32_t id = (uint32_t)GEMMA4SKL2_g4_dense_gu_mma_16x16;
	if (rows > 128u)
	{
		if (ffn >= 512u && (ffn & 63u) == 0u)
		{
			tm = 128u;
			tn = 64u;
			th = 256u;
			smem = 3u * 256u * 128u;
			id = (uint32_t)GEMMA4SKL2_g4_dense_gu_mma_128x64;
		}
		else
		{
			tm = 64u;
			tn = 16u;
			th = 128u;
			id = (uint32_t)GEMMA4SKL2_g4_dense_gu_mma_64x16;
		}
	}
	else if (rows > 64u && ffn >= 512u && (ffn & 31u) == 0u)
	{
		tm = 64u;
		tn = 32u;
		th = 128u;
		smem = 3u * 128u * 128u;
		id = (uint32_t)GEMMA4SKL2_g4_dense_gu_mma_64x32;
	}
	else if (rows > 16u)
	{
		tm = 32u;
		tn = 16u;
		th = 64u;
		id = (uint32_t)GEMMA4SKL2_g4_dense_gu_mma_32x16;
	}
	if (GemmaLaunchGateUpActMma(tm, tn, th, smem, false, id, ctx->layer->gate_up, 0,
		ctx->state->normed, ctx->state->intermediate, 0, rows, ctx->cfg->hidden, ffn,
		0u, ctx->act_mode, ctx->layer->swiglu_limit, ctx->stream) != LM_LAUNCH_OK)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	ctx->done = true;
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaMlpTryDenseMma(GemmaMlpCtx *ctx)
{
	const bool gate_ok = !ctx->done && !ctx->fused_rt;
	const bool wave_ok = ctx->prefill || (ctx->exact == 0u && ctx->rows > 8u);
	const bool size_ok = ctx->ffn < 512u || ctx->rows > 64u;
	const bool align_ok = (ctx->ffn & 15u) == 0u && (ctx->cfg->hidden & 63u) == 0u;
	if (!gate_ok || !wave_ok || !size_ok || !align_ok)
		return SPARK_STATUS_OK;
	return GemmaMlpDenseMma(ctx);
}

static inline SparkStatus GemmaMlpFallback(GemmaMlpCtx *ctx)
{
	const GemmaConfig *cfg = ctx->cfg;
	if (!ctx->fused_rt)
	{
		if (GemmaProject(ctx->layer->gate_up, ctx->state->normed, ctx->state->gate_up, 0,
			ctx->rows, cfg->hidden, 2u * ctx->ffn, ctx->step, ctx->stream) != LM_LAUNCH_OK)
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const float limit = ctx->act_mode == 2u ? ctx->layer->swiglu_limit : (float)INFINITY;
	if (Gemma4Skl2_g4_gate_up_act_256(LmVecBlocksC(ctx->ffn, GM_THREADS), ctx->rows, 1u, 0u,
		1u, ctx->stream, ctx->state->gate_up, ctx->state->intermediate, ctx->ffn,
		ctx->act_mode, limit) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

#endif
