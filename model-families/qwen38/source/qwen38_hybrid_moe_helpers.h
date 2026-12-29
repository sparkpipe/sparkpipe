#pragma once

typedef struct QwenMoeCtx
{
	QwenHybridState *state;
	const QwenHybridLayer *layer;
	const SparkStageRunnerStep *step;
	const QwenHybridConfig *c;
	const uint16_t *normed;
	SparkGpuStream stream;
	uint32_t first, rows, sms, routes, exact, mean;
	bool prefill, multi_sh, wide;
	LmWeightFormat efmt;
} QwenMoeCtx;

static inline SparkStatus QwenMoeProjectInit(const QwenMoeCtx *x)
{
	const QwenHybridConfig *c = x->c;
	const QwenHybridLayer *l = x->layer;
	QwenHybridState *s = x->state;
	if ( x->multi_sh )
	{
		LmSkinnyDenseTarget t[3] = {
			StageBf16TgtStride(l->moe_router, s->router_logits, c->experts),
			StageBf16TgtStride(l->moe_shared_gate_up, s->shared_gate_up, 2u * c->shared_rows),
			StageBf16TgtStride(l->moe_shared_gate, s->shared_logit, 1u)
		};
		STG_LM(LmSkinnyDenseMultiC(
			LM_FMT_BF16, t, 3u, x->normed, x->rows, c->hidden, x->stream, x->exact, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u));
		return SPARK_STATUS_OK;
	}
	STG_LM(QwenProject(LM_FMT_BF16, l->moe_router, 0, x->normed, s->router_logits, x->rows, c->hidden, c->experts,
		x->exact, x->sms, x->stream, x->prefill));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenMoeRoute(const QwenMoeCtx *x)
{
	const QwenHybridConfig *c = x->c;
	QwenHybridState *s = x->state;
	uint32_t tm = LmLaunchGroupedTileM(x->rows, c->top_k, c->local_experts + 1u),
		n_up = (c->moe_inter + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N,
		n_dn = (c->hidden + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	if ( c->experts <= LM_TOPK_WARP_PER_LANE * LM_WARP_LANES && x->routes <= 32u )
	{
		STG_GPU(QwenSkl2_moe_route_small_256(
			S1D(1u, x->stream), s->router_logits, x->rows, c->experts, c->top_k, s->expert_first,
			c->local_experts, x->step->route_fault, s->route_expert, s->route_weight, s->route_global,
			s->group_row_offset, s->route_packed_row, s->route_source_token, s->packed_expert,
			s->packed_weight, tm, n_up, s->tile_prefix_up, n_dn, s->tile_prefix_down));
		return SPARK_STATUS_OK;
	}
	if ( c->experts <= LM_TOPK_WARP_PER_LANE * LM_WARP_LANES )
		STG_GPU(QwenSkl2_moe_softmax_topk_local_256(
			S1D(x->rows, x->stream), s->router_logits, c->experts, c->top_k, s->expert_first,
			c->local_experts, x->step->route_fault, s->route_expert, s->route_weight, s->route_global));
	else
	{
		STG_GPU(LmRouterSoftmaxLaunchC(s->router_logits, s->router_probs, x->rows, c->experts, x->stream));
		STG_GPU(LmTopkRouteLaunchC(
			x->rows, c->top_k, 1u, LM_TOPK_SCORE_IDENTITY, s->router_probs, c->experts,
			s->route_expert, s->route_weight, 0, 0, 1.0f, x->step->route_fault, x->stream));
		STG_GPU(LmRouteLocalLaunch(
			s->route_expert, s->route_weight, s->route_global, x->routes, s->expert_first, c->local_experts, x->stream));
	}
	STG_GPU(QwenSkl2_moe_route_build_packed_256(
		S1D(1u, x->stream), s->route_expert, s->route_weight, x->routes, c->top_k, c->local_experts + 1u,
		s->group_row_offset, s->route_packed_row, s->route_source_token, s->packed_expert, s->packed_weight,
		tm, n_up, s->tile_prefix_up, n_dn, s->tile_prefix_down));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenMoeNvfp4Prefill(const QwenMoeCtx *x)
{
	const QwenHybridConfig *c = x->c;
	const QwenHybridLayer *l = x->layer;
	QwenHybridState *s = x->state;
	static const uint32_t kU[3] = { QWENSKL2_moe_nvfp4_w1w3_m16, QWENSKL2_moe_nvfp4_w1w3_m32,
		QWENSKL2_moe_nvfp4_w1w3_m48 };
	static const uint32_t kD[3] = { QWENSKL2_moe_nvfp4_w2_m16, QWENSKL2_moe_nvfp4_w2_m32, QWENSKL2_moe_nvfp4_w2_m48 };
	uint32_t mi = x->rows <= 128u ? 0u : (x->rows < 512u ? 1u : 2u);
	SparkGpuArg ua[12] = {
		SGP(l->moe_w1), SGP(l->moe_w1_scale), SGP(l->moe_w3), SGP(l->moe_w3_scale), SGP(x->normed),
		SGP(s->packed_weight), SGP(s->expert_act), SGP(s->group_row_offset), SGP(s->route_source_token),
		SGU(c->local_experts), SGU(c->hidden), SGU(c->moe_inter)
	};
	SparkGpuArg da[12] = {
		SGP(l->moe_w2), SGP(l->moe_w2_scale), SGP(0), SGP(0), SGP(s->expert_act), SGP(0),
		SGP(s->expert_out), SGP(s->group_row_offset), SGP(0),
		SGU(c->local_experts), SGU(c->moe_inter), SGU(c->hidden)
	};
	uint32_t gu = c->local_experts * ((c->moe_inter + 63u) / 64u), gd = c->local_experts * ((c->hidden + 127u) / 128u);
	STG_GPU(QwenSkl2LaunchArgs(kU[mi], SLA1(gu, 256u, x->stream, ua, 12u)));
	STG_GPU(QwenSkl2LaunchArgs(kD[mi], SLA1(gd, 256u, x->stream, da, 12u)));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenMoeNvfp4Skinny(const QwenMoeCtx *x, uint32_t ub, uint32_t db)
{
	const QwenHybridConfig *c = x->c;
	const QwenHybridLayer *l = x->layer;
	QwenHybridState *s = x->state;
	static const uint32_t kU[6] = {
		QWENSKL2_moe_nvfp4_skinny_w1w3_batched_l8, QWENSKL2_moe_nvfp4_skinny_w1w3_batched_l16,
		QWENSKL2_moe_nvfp4_skinny_w1w3_batched_l32, QWENSKL2_moe_nvfp4_skinny_w1w3_single_l8,
		QWENSKL2_moe_nvfp4_skinny_w1w3_single_l16, QWENSKL2_moe_nvfp4_skinny_w1w3_single_l32
	};
	uint32_t sg = x->rows == 1u ? 1u : 0u, gy = sg ? x->routes : c->local_experts, pb = QH_THREADS / (8u << ub);
	SparkGpuArg ua[12] = {
		SGP(l->moe_w1), SGP(l->moe_w1_scale), SGP(l->moe_w3), SGP(l->moe_w3_scale),
		SGP(x->normed), SGP(s->packed_weight), SGP(s->group_row_offset),
		SGP(sg ? s->packed_expert : s->route_source_token), SGP(s->expert_act),
		SGU(c->hidden), SGU(c->moe_inter), SGU(c->local_experts)
	};
	STG_GPU(QwenSkl2LaunchArgs(kU[sg * 3u + ub], SLA2((c->moe_inter + pb - 1u) / pb, gy, QH_THREADS, x->stream, ua, 12u)));
	static const uint32_t kD[6] = {
		QWENSKL2_moe_nvfp4_skinny_w2_batched_l8, QWENSKL2_moe_nvfp4_skinny_w2_batched_l16,
		QWENSKL2_moe_nvfp4_skinny_w2_batched_l32, QWENSKL2_moe_nvfp4_skinny_w2_single_l8,
		QWENSKL2_moe_nvfp4_skinny_w2_single_l16, QWENSKL2_moe_nvfp4_skinny_w2_single_l32
	};
	SparkGpuArg da[9] = {
		SGP(l->moe_w2), SGP(l->moe_w2_scale), SGP(s->expert_act), SGP(s->group_row_offset),
		sg ? SGP(s->packed_expert) : SGP(s->expert_out), sg ? SGP(s->expert_out) : SGU(c->moe_inter),
		SGU(sg ? c->moe_inter : c->hidden), SGU(sg ? c->hidden : c->local_experts), SGU(c->local_experts)
	};
	uint32_t spb = (QH_THREADS / (8u << db)) * 4u;
	STG_GPU(QwenSkl2LaunchArgs(kD[sg * 3u + db], SLA2((c->hidden + spb - 1u) / spb, gy, QH_THREADS, x->stream, da, sg
		? 9u : 8u)));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenMoeBf16Prefill(const QwenMoeCtx *x)
{
	const QwenHybridConfig *c = x->c;
	const QwenHybridLayer *l = x->layer;
	QwenHybridState *s = x->state;
	static const uint32_t kU[3] = { QWENSKL2_moe_bf16_mma_w1w3_16x64, QWENSKL2_moe_bf16_mma_w1w3_32x64,
		QWENSKL2_moe_bf16_mma_w1w3_64x64 };
	static const uint32_t kD[3] = { QWENSKL2_moe_bf16_mma_w2_16x64, QWENSKL2_moe_bf16_mma_w2_32x64,
		QWENSKL2_moe_bf16_mma_w2_64x128 };
	uint32_t mi = x->mean <= 16u ? 0u : (x->mean <= 32u ? 1u : 2u), thr = !mi ? 128u : 256u;
	SparkGpuArg ua[10] = {
		SGP(l->moe_w1), SGP(l->moe_w3), SGP(x->normed), SGP(s->packed_weight), SGP(s->group_row_offset),
		SGP(s->route_source_token), SGP(s->expert_act), SGU(c->local_experts), SGU(c->hidden), SGU(c->moe_inter)
	};
	SparkGpuArg da[7] = {
		SGP(l->moe_w2), SGP(s->expert_act), SGP(s->group_row_offset), SGP(s->expert_out),
		SGU(c->local_experts), SGU(c->moe_inter), SGU(c->hidden)
	};
	STG_GPU(QwenSkl2LaunchArgs(kU[mi], SLA1(x->sms * (!mi ? 4u : 2u), thr, x->stream, ua, 10u)));
	STG_GPU(QwenSkl2LaunchArgs(kD[mi], SLA1(x->sms * (!mi ? 3u : 2u), thr, x->stream, da, 7u)));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenMoeBf16Skinny(const QwenMoeCtx *x)
{
	const QwenHybridConfig *c = x->c;
	const QwenHybridLayer *l = x->layer;
	QwenHybridState *s = x->state;
	uint32_t w2c = c->moe_inter >> 3u, lb = (w2c >= 16u ? 1u : 0u) + ((w2c >= 32u && (w2c & 31u) == 0u) ? 1u : 0u),
		sg = (x->rows == 1u && c->local_experts > 64u) ? 1u : 0u, gy = sg ? x->routes : c->local_experts,
		div = 128u / (8u << lb);
	__typeof__(QwenSkl2_moe_bf16_skinny_w1w3_single) *fn = sg
		? QwenSkl2_moe_bf16_skinny_w1w3_single : QwenSkl2_moe_bf16_skinny_w1w3_batched;
	STG_GPU(fn(S2D((c->moe_inter + 3u) / 4u, gy, x->stream), (const uint16_t *)l->moe_w1, (const uint16_t *)l->moe_w3,
		x->normed, s->packed_weight, s->group_row_offset, sg ? s->packed_expert : s->route_source_token,
		s->expert_act, c->hidden, c->moe_inter, c->local_experts));
	static const uint32_t kW2[6] = {
		QWENSKL2_moe_bf16_skinny_w2_batched_l8, QWENSKL2_moe_bf16_skinny_w2_batched_l16,
		QWENSKL2_moe_bf16_skinny_w2_batched_l32, QWENSKL2_moe_bf16_skinny_w2_single_l8,
		QWENSKL2_moe_bf16_skinny_w2_single_l16, QWENSKL2_moe_bf16_skinny_w2_single_l32
	};
	SparkGpuArg da[8] = {
		SGP(l->moe_w2), SGP(s->expert_act), SGP(s->group_row_offset), SGP(s->expert_out),
		SGU(c->moe_inter), SGU(c->hidden), SGU(c->local_experts), SGU(c->local_experts)
	};
	if ( sg )
	{
		da[3] = SGP(s->packed_expert);
		da[4] = SGP(s->expert_out);
		da[5] = SGU(c->moe_inter);
		da[6] = SGU(c->hidden);
	}
	STG_GPU(QwenSkl2LaunchArgs(kW2[sg * 3u + lb], SLA2((c->hidden + div - 1u) / div, gy, 128u, x->stream, da, 7u + sg)));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenMoeGenericUp(const QwenMoeCtx *x, const LmLocalExpertRoutes *er)
{
	const QwenHybridConfig *c = x->c;
	const QwenHybridLayer *l = x->layer;
	QwenHybridState *s = x->state;
	LmScaleTensor w1s = LmWeightCodecScaleTensorC(c->expert_codec, l->moe_w1_scale, c->local_experts, c->moe_inter,
		c->hidden);
	LmScaleTensor w3s = LmWeightCodecScaleTensorC(c->expert_codec, l->moe_w3_scale, c->local_experts, c->moe_inter,
		c->hidden);
	if ( x->wide )
	{
		STG_LM(LmStreamGemmGroupedC(x->efmt, l->moe_w1, w1s, x->normed, s->expert_gate, s->group_row_offset,
			s->route_source_token, c->local_experts, x->routes, c->hidden, c->moe_inter, x->sms, x->stream));
		STG_LM(LmStreamGemmGroupedC(x->efmt, l->moe_w3, w3s, x->normed, s->expert_up, s->group_row_offset,
			s->route_source_token, c->local_experts, x->routes, c->hidden, c->moe_inter, x->sms, x->stream));
	}
	else
	{
		STG_LM(LmLocalExpertsUpC(x->efmt, er, l->moe_w1, w1s, x->normed, s->expert_gate, c->hidden, c->moe_inter, x->stream,
			x->exact));
		STG_LM(LmLocalExpertsUpC(x->efmt, er, l->moe_w3, w3s, x->normed, s->expert_up, c->hidden, c->moe_inter, x->stream,
			x->exact));
	}
	STG_GPU(QwenSkl2_moe_swiglu_packed_256(
		S2D(LmGridBlocksC(c->moe_inter, QH_THREADS), x->routes, x->stream), s->expert_gate, s->expert_up,
		s->packed_weight, s->group_row_offset, c->local_experts, s->expert_act, c->moe_inter));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenMoeGenericExperts(const QwenMoeCtx *x)
{
	const QwenHybridConfig *c = x->c;
	const QwenHybridLayer *l = x->layer;
	QwenHybridState *s = x->state;
	LmLocalExpertRoutes er = StageExpertRoutes(s, x->rows, c->top_k, c->local_experts, x->sms);
	STG_OK(QwenMoeGenericUp(x, &er));
	LmScaleTensor w2s = LmWeightCodecScaleTensorC(c->expert_codec, l->moe_w2_scale, c->local_experts, c->hidden,
		c->moe_inter);
	int32_t sd = x->wide
		? LmStreamGemmGroupedC(x->efmt, l->moe_w2, w2s, s->expert_act, s->expert_out, s->group_row_offset, 0,
			c->local_experts, x->routes, c->moe_inter, c->hidden, x->sms, x->stream)
		: LmLocalExpertsDownC(x->efmt, &er, l->moe_w2, w2s, s->expert_act, s->expert_out, c->moe_inter, c->hidden, x->stream,
			x->exact);
	STG_LM(sd);
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenMoeSharedPrep(const QwenMoeCtx *x, bool *sh_act)
{
	if ( x->multi_sh ) return SPARK_STATUS_OK;
	const QwenHybridConfig *c = x->c;
	const QwenHybridLayer *l = x->layer;
	QwenHybridState *s = x->state;
	if ( c->shared_rows <= 256u && (c->hidden % 256u) == 0u )
	{
		uint32_t tm = x->rows > 16u ? 32u : 16u, gx = ((x->rows + tm - 1u) / tm) * ((c->shared_rows + 15u) / 16u);
		uint32_t kid = tm == 32u
			? QWENSKL2_qwen_shared_gate_up_swiglu_wide_32 : QWENSKL2_qwen_shared_gate_up_swiglu_wide_16;
		SparkGpuArg a[6] = { SGP(l->moe_shared_gate_up), SGP(x->normed), SGP(s->shared_act), SGU(x->rows), SGU(c->hidden),
			SGU(c->shared_rows) };
		STG_GPU(QwenSkl2LaunchArgs(kid, gx, 1u, 1u, 128u, 1u, 8u * (tm + 32u) * 128u, x->stream, a, 6u));
		*sh_act = true;
	}
	else STG_LM(QwenProject(LM_FMT_BF16, l->moe_shared_gate_up, 0, x->normed, s->shared_gate_up, x->rows, c->hidden,
		2u * c->shared_rows, x->exact, x->sms, x->stream, x->prefill));
	STG_GPU(QwenSkl2_stage_row_dot_pdl_bf16x8(S1D(x->rows, x->stream), x->normed, l->moe_shared_gate, s->shared_logit,
		c->hidden));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenMoeFinalize(const QwenMoeCtx *x, bool sh_act)
{
	const QwenHybridConfig *c = x->c;
	QwenHybridState *s = x->state;
	uint16_t *out = s->partial + (uint64_t)x->first * c->hidden;
	if ( c->shared_rows <= 128u && (c->shared_rows & 7u) == 0u && c->top_k <= LM_MOE_LOCAL_MAX_TOPK && x->multi_sh )
	{
		LmWeightPrefetchNote(x->stream, x->layer->moe_shared_down, (uint64_t)c->hidden * c->shared_rows * 2u);
		uint32_t sl = (c->shared_rows >> 3u) >= 16u ? 16u : 8u, div = 128u / sl;
		uint32_t kid = sl == 16u ? QWENSKL2_moe_shared_down_finalize_l16
			: QWENSKL2_moe_shared_down_finalize_l8;
		SparkGpuArg fa[12] = {
			SGP(s->expert_out), SGP(s->route_packed_row), SGP(s->route_expert), SGP(s->shared_gate_up),
			SGP(x->layer->moe_shared_down), SGP(s->shared_logit), SGP(out), SGU(x->rows), SGU(c->hidden),
			SGU(c->shared_rows), SGU(c->top_k), SGU(c->local_experts)
		};
		STG_GPU(QwenSkl2LaunchArgs(kid, SLA2((c->hidden + div - 1u) / div, x->rows, 128u, x->stream, fa, 12u)));
		return SPARK_STATUS_OK;
	}
	if ( !sh_act )
		STG_GPU(QwenSkl2_swiglu_pdl_exact_bf16x8(S1D(x->rows, x->stream), s->shared_gate_up, s->shared_act, c->shared_rows));
	STG_OK(CudaStageLaunched());
	STG_LM(QwenProject(LM_FMT_BF16, x->layer->moe_shared_down, 0, s->shared_act, s->shared_out, x->rows, c->shared_rows,
		c->hidden, x->exact, x->sms, x->stream, x->prefill));
	STG_GPU(QwenSkl2_moe_local_finalize_gated_256(
		S2D(LmVecBlocksC(c->hidden, QH_THREADS), x->rows, x->stream), s->expert_out, s->route_packed_row,
		s->route_expert, s->shared_out, s->shared_logit, out, c->top_k, c->local_experts, c->hidden));
	return SPARK_STATUS_OK;
}
