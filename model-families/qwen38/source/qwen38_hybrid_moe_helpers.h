#ifndef SPARKPIPE_QWEN38_HYBRID_MOE_HELPERS_H
#define SPARKPIPE_QWEN38_HYBRID_MOE_HELPERS_H

#include <stdbool.h>
#include <stdint.h>

typedef struct QwenMoeCtx
{
	QwenHybridState *state;
	const QwenHybridLayer *layer;
	const SparkStageRunnerStep *step;
	const QwenHybridConfig *c;
	const uint16_t *normed;
	SparkGpuStream stream;
	uint32_t first;
	uint32_t rows;
	uint32_t sms;
	uint32_t routes;
	uint32_t exact;
	uint32_t mean;
	bool prefill;
	bool multi_sh;
	bool wide;
	LmWeightFormat efmt;
} QwenMoeCtx;

static inline SparkStatus QwenMoeProjectInit(const QwenMoeCtx *x)
{
	const QwenHybridConfig *c = x->c;
	const QwenHybridLayer *layer = x->layer;
	QwenHybridState *state = x->state;
	if ( x->multi_sh )
	{
		const LmSkinnyDenseTarget t[3] = {
			{ layer->moe_router, state->router_logits, 0, c->experts, c->experts, 0u, LmScaleTensorNone() },
			{ layer->moe_shared_gate_up, state->shared_gate_up, 0,
				2u * c->shared_rows, 2u * c->shared_rows, 0u, LmScaleTensorNone() },
			{ layer->moe_shared_gate, state->shared_logit, 0, 1u, 1u, 0u, LmScaleTensorNone() }
		};
		if ( LmSkinnyDenseMultiC(LM_FMT_BF16, t, 3u, x->normed, x->rows, c->hidden,
				x->stream, x->exact, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u) != LM_LAUNCH_OK )
		{
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		return SPARK_STATUS_OK;
	}
	if ( QwenProject(LM_FMT_BF16, layer->moe_router, 0, x->normed, state->router_logits,
			x->rows, c->hidden, c->experts, x->exact, x->sms, x->stream, x->prefill) != LM_LAUNCH_OK )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenMoeRouteLarge(
	const QwenMoeCtx *x, uint32_t tile_m, uint32_t n_up, uint32_t n_dn)
{
	const QwenHybridConfig *c = x->c;
	QwenHybridState *state = x->state;
	SparkGpuStream stream = x->stream;
	if ( c->experts <= LM_TOPK_WARP_PER_LANE * LM_WARP_LANES )
	{
		if ( QwenSkl2_moe_softmax_topk_local_256(x->rows, 1u, 1u, 0u, 1u, stream,
				state->router_logits, c->experts, c->top_k, state->expert_first,
				c->local_experts, x->step->route_fault, state->route_expert,
				state->route_weight, state->route_global) != SPARK_GPU_SUCCESS )
		{
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	else if ( LmRouterSoftmaxLaunchC(state->router_logits, state->router_probs,
			x->rows, c->experts, stream) != SPARK_GPU_SUCCESS ||
		LmTopkRouteLaunchC(x->rows, c->top_k, 1u, LM_TOPK_SCORE_IDENTITY,
			state->router_probs, c->experts, state->route_expert, state->route_weight,
			0, 0, 1.0f, x->step->route_fault, stream) != SPARK_GPU_SUCCESS ||
		LmRouteLocalLaunch(state->route_expert, state->route_weight, state->route_global,
			x->routes, state->expert_first, c->local_experts, stream) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( QwenSkl2_moe_route_build_packed_256(1u, 1u, 1u, 0u, 1u, stream,
			state->route_expert, state->route_weight, x->routes, c->top_k,
			c->local_experts + 1u, state->group_row_offset, state->route_packed_row,
			state->route_source_token, state->packed_expert, state->packed_weight,
			tile_m, n_up, state->tile_prefix_up, n_dn, state->tile_prefix_down) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenMoeRoute(const QwenMoeCtx *x)
{
	const QwenHybridConfig *c = x->c;
	QwenHybridState *state = x->state;
	const uint32_t tile_m = LmLaunchGroupedTileM(x->rows, c->top_k, c->local_experts + 1u);
	const uint32_t n_up = (c->moe_inter + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const uint32_t n_dn = (c->hidden + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	if ( c->experts <= LM_TOPK_WARP_PER_LANE * LM_WARP_LANES && x->routes <= 32u )
	{
		if ( QwenSkl2_moe_route_small_256(1u, 1u, 1u, 0u, 1u, x->stream,
				state->router_logits, x->rows, c->experts, c->top_k, state->expert_first,
				c->local_experts, x->step->route_fault, state->route_expert,
				state->route_weight, state->route_global, state->group_row_offset,
				state->route_packed_row, state->route_source_token, state->packed_expert,
				state->packed_weight, tile_m, n_up, state->tile_prefix_up,
				n_dn, state->tile_prefix_down) != SPARK_GPU_SUCCESS )
		{
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		return SPARK_STATUS_OK;
	}
	return QwenMoeRouteLarge(x, tile_m, n_up, n_dn);
}

static inline SparkStatus QwenMoeNvfp4Prefill(const QwenMoeCtx *x)
{
	const QwenHybridConfig *c = x->c;
	const QwenHybridLayer *layer = x->layer;
	QwenHybridState *state = x->state;
	static const uint32_t kU[3] = {
		QWENSKL2_moe_nvfp4_w1w3_m16,
		QWENSKL2_moe_nvfp4_w1w3_m32,
		QWENSKL2_moe_nvfp4_w1w3_m48
	};
	static const uint32_t kD[3] = {
		QWENSKL2_moe_nvfp4_w2_m16,
		QWENSKL2_moe_nvfp4_w2_m32,
		QWENSKL2_moe_nvfp4_w2_m48
	};
	uint32_t mi = 2u;
	if ( x->rows <= 128u )
	{
		mi = 0u;
	}
	else if ( x->rows < 512u )
	{
		mi = 1u;
	}
	const SparkGpuArg ua[12] = {
		SparkGpuArgP(layer->moe_w1), SparkGpuArgP(layer->moe_w1_scale),
		SparkGpuArgP(layer->moe_w3), SparkGpuArgP(layer->moe_w3_scale),
		SparkGpuArgP(x->normed), SparkGpuArgP(state->packed_weight),
		SparkGpuArgP(state->expert_act), SparkGpuArgP(state->group_row_offset),
		SparkGpuArgP(state->route_source_token), SparkGpuArgU32(c->local_experts),
		SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->moe_inter)
	};
	const SparkGpuArg da[12] = {
		SparkGpuArgP(layer->moe_w2), SparkGpuArgP(layer->moe_w2_scale),
		SparkGpuArgP(0), SparkGpuArgP(0),
		SparkGpuArgP(state->expert_act), SparkGpuArgP(0),
		SparkGpuArgP(state->expert_out), SparkGpuArgP(state->group_row_offset),
		SparkGpuArgP(0), SparkGpuArgU32(c->local_experts),
		SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden)
	};
	const uint32_t gu = c->local_experts * ((c->moe_inter + 63u) / 64u);
	const uint32_t gd = c->local_experts * ((c->hidden + 127u) / 128u);
	if ( QwenSkl2LaunchArgs(kU[mi], gu, 1u, 1u, 256u, 1u, 0u, x->stream, ua, 12u) != SPARK_GPU_SUCCESS ||
		QwenSkl2LaunchArgs(kD[mi], gd, 1u, 1u, 256u, 1u, 0u, x->stream, da, 12u) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenNvfp4SkinnyDown(
	const QwenMoeCtx *x, uint32_t sg, uint32_t db, uint32_t gy)
{
	const QwenHybridConfig *c = x->c;
	const QwenHybridLayer *layer = x->layer;
	QwenHybridState *state = x->state;
	const uint32_t dn_spb = (QH_THREADS / (8u << db)) * 4u;
	static const uint32_t kD[2][3] = {
		{ QWENSKL2_moe_nvfp4_skinny_w2_batched_l8, QWENSKL2_moe_nvfp4_skinny_w2_batched_l16,
			QWENSKL2_moe_nvfp4_skinny_w2_batched_l32 },
		{ QWENSKL2_moe_nvfp4_skinny_w2_single_l8, QWENSKL2_moe_nvfp4_skinny_w2_single_l16,
			QWENSKL2_moe_nvfp4_skinny_w2_single_l32 }
	};
	const SparkGpuArg da_s[9] = {
		SparkGpuArgP(layer->moe_w2), SparkGpuArgP(layer->moe_w2_scale),
		SparkGpuArgP(state->expert_act), SparkGpuArgP(state->group_row_offset),
		SparkGpuArgP(state->packed_expert), SparkGpuArgP(state->expert_out),
		SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden),
		SparkGpuArgU32(c->local_experts)
	};
	const SparkGpuArg da_b[8] = {
		SparkGpuArgP(layer->moe_w2), SparkGpuArgP(layer->moe_w2_scale),
		SparkGpuArgP(state->expert_act), SparkGpuArgP(state->group_row_offset),
		SparkGpuArgP(state->expert_out), SparkGpuArgU32(c->moe_inter),
		SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->local_experts)
	};
	const uint32_t gx_d = (c->hidden + dn_spb - 1u) / dn_spb;
	const SparkGpuArg *da = sg ? da_s : da_b;
	const uint32_t dn = sg ? 9u : 8u;
	if ( QwenSkl2LaunchArgs(kD[sg][db], gx_d, gy, 1u, QH_THREADS, 1u, 0u, x->stream, da, dn) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenMoeNvfp4Skinny(const QwenMoeCtx *x, uint32_t ub, uint32_t db)
{
	const QwenHybridConfig *c = x->c;
	const QwenHybridLayer *layer = x->layer;
	QwenHybridState *state = x->state;
	const uint32_t up_pb = QH_THREADS / (8u << ub);
	static const uint32_t kU[2][3] = {
		{ QWENSKL2_moe_nvfp4_skinny_w1w3_batched_l8, QWENSKL2_moe_nvfp4_skinny_w1w3_batched_l16,
			QWENSKL2_moe_nvfp4_skinny_w1w3_batched_l32 },
		{ QWENSKL2_moe_nvfp4_skinny_w1w3_single_l8, QWENSKL2_moe_nvfp4_skinny_w1w3_single_l16,
			QWENSKL2_moe_nvfp4_skinny_w1w3_single_l32 }
	};
	const uint32_t sg = (x->rows == 1u) ? 1u : 0u;
	const uint32_t gy = sg ? x->routes : c->local_experts;
	const uint32_t *idx_ptr = sg ? state->packed_expert : state->route_source_token;
	const SparkGpuArg ua[12] = {
		SparkGpuArgP(layer->moe_w1), SparkGpuArgP(layer->moe_w1_scale),
		SparkGpuArgP(layer->moe_w3), SparkGpuArgP(layer->moe_w3_scale),
		SparkGpuArgP(x->normed), SparkGpuArgP(state->packed_weight),
		SparkGpuArgP(state->group_row_offset), SparkGpuArgP(idx_ptr),
		SparkGpuArgP(state->expert_act), SparkGpuArgU32(c->hidden),
		SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->local_experts)
	};
	const uint32_t gx_u = (c->moe_inter + up_pb - 1u) / up_pb;
	if ( QwenSkl2LaunchArgs(kU[sg][ub], gx_u, gy, 1u, QH_THREADS, 1u, 0u, x->stream, ua, 12u) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return QwenNvfp4SkinnyDown(x, sg, db, gy);
}

static inline SparkStatus QwenMoeBf16Prefill(const QwenMoeCtx *x)
{
	const QwenHybridConfig *c = x->c;
	const QwenHybridLayer *layer = x->layer;
	QwenHybridState *state = x->state;
	const uint16_t *w1 = (const uint16_t *)layer->moe_w1;
	const uint16_t *w3 = (const uint16_t *)layer->moe_w3;
	const uint16_t *w2 = (const uint16_t *)layer->moe_w2;
	static const uint32_t kU[3] = {
		QWENSKL2_moe_bf16_mma_w1w3_16x64,
		QWENSKL2_moe_bf16_mma_w1w3_32x64,
		QWENSKL2_moe_bf16_mma_w1w3_64x64
	};
	static const uint32_t kD[3] = {
		QWENSKL2_moe_bf16_mma_w2_16x64,
		QWENSKL2_moe_bf16_mma_w2_32x64,
		QWENSKL2_moe_bf16_mma_w2_64x128
	};
	uint32_t mi = 2u;
	if ( x->mean <= 16u )
	{
		mi = 0u;
	}
	else if ( x->mean <= 32u )
	{
		mi = 1u;
	}
	const uint32_t thr = x->mean <= 16u ? 128u : 256u;
	const uint32_t gu = x->mean <= 16u ? x->sms * 4u : x->sms * 2u;
	const uint32_t gd = x->mean <= 16u ? x->sms * 3u : x->sms * 2u;
	const SparkGpuArg ua[10] = {
		SparkGpuArgP(w1), SparkGpuArgP(w3),
		SparkGpuArgP(x->normed), SparkGpuArgP(state->packed_weight),
		SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->route_source_token),
		SparkGpuArgP(state->expert_act), SparkGpuArgU32(c->local_experts),
		SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->moe_inter)
	};
	const SparkGpuArg da[7] = {
		SparkGpuArgP(w2), SparkGpuArgP(state->expert_act),
		SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->expert_out),
		SparkGpuArgU32(c->local_experts), SparkGpuArgU32(c->moe_inter),
		SparkGpuArgU32(c->hidden)
	};
	if ( QwenSkl2LaunchArgs(kU[mi], gu, 1u, 1u, thr, 1u, 0u, x->stream, ua, 10u) != SPARK_GPU_SUCCESS ||
		QwenSkl2LaunchArgs(kD[mi], gd, 1u, 1u, thr, 1u, 0u, x->stream, da, 7u) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenBf16SkinnyDown(const QwenMoeCtx *x, uint32_t sg, uint32_t lb)
{
	const QwenHybridConfig *c = x->c;
	QwenHybridState *state = x->state;
	const uint16_t *w2 = (const uint16_t *)x->layer->moe_w2;
	const uint32_t w2_div = 128u / (8u << lb);
	const uint32_t w2b = (c->hidden + w2_div - 1u) / w2_div;
	static const uint32_t kW2[2][3] = {
		{ QWENSKL2_moe_bf16_skinny_w2_batched_l8, QWENSKL2_moe_bf16_skinny_w2_batched_l16,
			QWENSKL2_moe_bf16_skinny_w2_batched_l32 },
		{ QWENSKL2_moe_bf16_skinny_w2_single_l8, QWENSKL2_moe_bf16_skinny_w2_single_l16,
			QWENSKL2_moe_bf16_skinny_w2_single_l32 }
	};
	const SparkGpuArg ds[8] = {
		SparkGpuArgP(w2), SparkGpuArgP(state->expert_act),
		SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->packed_expert),
		SparkGpuArgP(state->expert_out), SparkGpuArgU32(c->moe_inter),
		SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->local_experts)
	};
	const SparkGpuArg db[7] = {
		SparkGpuArgP(w2), SparkGpuArgP(state->expert_act),
		SparkGpuArgP(state->group_row_offset), SparkGpuArgP(state->expert_out),
		SparkGpuArgU32(c->moe_inter), SparkGpuArgU32(c->hidden),
		SparkGpuArgU32(c->local_experts)
	};
	const uint32_t gy = sg ? x->routes : c->local_experts;
	const SparkGpuArg *da = sg ? ds : db;
	const uint32_t dn = sg ? 8u : 7u;
	if ( QwenSkl2LaunchArgs(kW2[sg][lb], w2b, gy, 1u, 128u, 1u, 0u, x->stream, da, dn) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenMoeBf16Skinny(const QwenMoeCtx *x)
{
	const QwenHybridConfig *c = x->c;
	const QwenHybridLayer *layer = x->layer;
	QwenHybridState *state = x->state;
	const uint16_t *w1 = (const uint16_t *)layer->moe_w1;
	const uint16_t *w3 = (const uint16_t *)layer->moe_w3;
	const uint32_t w1b = (c->moe_inter + 3u) / 4u;
	const uint32_t w2c = c->moe_inter >> 3u;
	uint32_t lb = 0u;
	if ( w2c >= 32u && (w2c % 32u) == 0u )
	{
		lb = 2u;
	}
	else if ( w2c >= 16u )
	{
		lb = 1u;
	}
	const uint32_t sg = (x->rows == 1u && c->local_experts > 64u) ? 1u : 0u;
	SparkGpuError e1;
	if ( sg != 0u )
	{
		e1 = QwenSkl2_moe_bf16_skinny_w1w3_single(w1b, x->routes, 1u, 0u, 1u, x->stream,
			w1, w3, x->normed, state->packed_weight, state->group_row_offset,
			state->packed_expert, state->expert_act, c->hidden, c->moe_inter, c->local_experts);
	}
	else
	{
		e1 = QwenSkl2_moe_bf16_skinny_w1w3_batched(w1b, c->local_experts, 1u, 0u, 1u, x->stream,
			w1, w3, x->normed, state->packed_weight, state->group_row_offset,
			state->route_source_token, state->expert_act, c->hidden, c->moe_inter, c->local_experts);
	}
	if ( e1 != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return QwenBf16SkinnyDown(x, sg, lb);
}

static inline SparkStatus QwenMoeGenericUp(const QwenMoeCtx *x, const LmLocalExpertRoutes *er)
{
	const QwenHybridConfig *c = x->c;
	const QwenHybridLayer *layer = x->layer;
	QwenHybridState *state = x->state;
	const LmScaleTensor w1s = LmWeightCodecScaleTensorC(
		c->expert_codec, layer->moe_w1_scale, c->local_experts, c->moe_inter, c->hidden);
	const LmScaleTensor w3s = LmWeightCodecScaleTensorC(
		c->expert_codec, layer->moe_w3_scale, c->local_experts, c->moe_inter, c->hidden);
	int32_t s1, s3;
	if ( x->wide )
	{
		s1 = LmStreamGemmGroupedC(x->efmt, layer->moe_w1, w1s, x->normed, state->expert_gate,
			state->group_row_offset, state->route_source_token, c->local_experts, x->routes,
			c->hidden, c->moe_inter, x->sms, x->stream);
		s3 = LmStreamGemmGroupedC(x->efmt, layer->moe_w3, w3s, x->normed, state->expert_up,
			state->group_row_offset, state->route_source_token, c->local_experts, x->routes,
			c->hidden, c->moe_inter, x->sms, x->stream);
	}
	else
	{
		s1 = LmLocalExpertsUpC(x->efmt, er, layer->moe_w1, w1s, x->normed,
			state->expert_gate, c->hidden, c->moe_inter, x->stream, x->exact);
		s3 = LmLocalExpertsUpC(x->efmt, er, layer->moe_w3, w3s, x->normed,
			state->expert_up, c->hidden, c->moe_inter, x->stream, x->exact);
	}
	if ( s1 != LM_LAUNCH_OK || s3 != LM_LAUNCH_OK ||
		QwenSkl2_moe_swiglu_packed_256(LmGridBlocksC(c->moe_inter, QH_THREADS), x->routes,
			1u, 0u, 1u, x->stream, state->expert_gate, state->expert_up, state->packed_weight,
			state->group_row_offset, c->local_experts, state->expert_act, c->moe_inter) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenMoeGenericExperts(const QwenMoeCtx *x)
{
	const QwenHybridConfig *c = x->c;
	const QwenHybridLayer *layer = x->layer;
	QwenHybridState *state = x->state;
	const LmLocalExpertRoutes er = {
		state->group_row_offset, state->route_source_token, state->tile_prefix_up,
		state->tile_prefix_down, x->rows, x->routes, c->top_k, c->local_experts, x->sms
	};
	SparkStatus st = QwenMoeGenericUp(x, &er);
	if ( st != SPARK_STATUS_OK )
	{
		return st;
	}
	const LmScaleTensor w2s = LmWeightCodecScaleTensorC(
		c->expert_codec, layer->moe_w2_scale, c->local_experts, c->hidden, c->moe_inter);
	int32_t sd;
	if ( x->wide )
	{
		sd = LmStreamGemmGroupedC(x->efmt, layer->moe_w2, w2s, state->expert_act, state->expert_out,
			state->group_row_offset, 0, c->local_experts, x->routes,
			c->moe_inter, c->hidden, x->sms, x->stream);
	}
	else
	{
		sd = LmLocalExpertsDownC(x->efmt, &er, layer->moe_w2, w2s, state->expert_act,
			state->expert_out, c->moe_inter, c->hidden, x->stream, x->exact);
	}
	if ( sd != LM_LAUNCH_OK )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenMoeSharedPrep(const QwenMoeCtx *x, bool *sh_act)
{
	const QwenHybridConfig *c = x->c;
	const QwenHybridLayer *layer = x->layer;
	QwenHybridState *state = x->state;
	if ( x->multi_sh )
	{
		return SPARK_STATUS_OK;
	}
	if ( c->shared_rows <= 256u && (c->hidden % 256u) == 0u )
	{
		const uint32_t tm = x->rows > 16u ? 32u : 16u;
		const uint32_t kid = tm == 32u
			? (uint32_t)QWENSKL2_qwen_shared_gate_up_swiglu_wide_32
			: (uint32_t)QWENSKL2_qwen_shared_gate_up_swiglu_wide_16;
		const uint32_t gx = ((x->rows + tm - 1u) / tm) * ((c->shared_rows + 15u) / 16u);
		const SparkGpuArg a[6] = {
			SparkGpuArgP(layer->moe_shared_gate_up), SparkGpuArgP(x->normed),
			SparkGpuArgP(state->shared_act), SparkGpuArgU32(x->rows),
			SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->shared_rows)
		};
		if ( QwenSkl2LaunchArgs(kid, gx, 1u, 1u, 128u, 1u, 8u * (tm + 32u) * 128u,
				x->stream, a, 6u) != SPARK_GPU_SUCCESS )
		{
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		*sh_act = true;
	}
	else if ( QwenProject(LM_FMT_BF16, layer->moe_shared_gate_up, 0, x->normed, state->shared_gate_up,
			x->rows, c->hidden, 2u * c->shared_rows, x->exact, x->sms, x->stream, x->prefill) != LM_LAUNCH_OK )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( QwenSkl2_stage_row_dot_pdl_bf16x8(x->rows, 1u, 1u, 0u, 1u, x->stream, x->normed,
			layer->moe_shared_gate, state->shared_logit, c->hidden) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenMoeFinalizeFused(const QwenMoeCtx *x, uint16_t *out)
{
	const QwenHybridConfig *c = x->c;
	const QwenHybridLayer *layer = x->layer;
	QwenHybridState *state = x->state;
	LmWeightPrefetchNote(x->stream, layer->moe_shared_down,
		(uint64_t)c->hidden * c->shared_rows * sizeof(uint16_t));
	const uint32_t sl = (c->shared_rows >> 3u) >= 16u ? 16u : 8u;
	const uint32_t kid = sl == 16u
		? (uint32_t)QWENSKL2_moe_shared_down_finalize_l16
		: (uint32_t)QWENSKL2_moe_shared_down_finalize_l8;
	const uint32_t gx = (c->hidden + (128u / sl) - 1u) / (128u / sl);
	const SparkGpuArg fa[12] = {
		SparkGpuArgP(state->expert_out), SparkGpuArgP(state->route_packed_row),
		SparkGpuArgP(state->route_expert), SparkGpuArgP(state->shared_gate_up),
		SparkGpuArgP(layer->moe_shared_down), SparkGpuArgP(state->shared_logit),
		SparkGpuArgP(out), SparkGpuArgU32(x->rows), SparkGpuArgU32(c->hidden),
		SparkGpuArgU32(c->shared_rows), SparkGpuArgU32(c->top_k),
		SparkGpuArgU32(c->local_experts)
	};
	if ( QwenSkl2LaunchArgs(kid, gx, x->rows, 1u, 128u, 1u, 0u, x->stream, fa, 12u) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenMoeFinalize(const QwenMoeCtx *x, bool sh_act)
{
	const QwenHybridConfig *c = x->c;
	const QwenHybridLayer *layer = x->layer;
	QwenHybridState *state = x->state;
	uint16_t *out = state->partial + (uint64_t)x->first * c->hidden;
	const bool fused_shape = c->shared_rows <= 128u && (c->shared_rows & 7u) == 0u;
	if ( fused_shape && c->top_k <= LM_MOE_LOCAL_MAX_TOPK && x->multi_sh )
	{
		return QwenMoeFinalizeFused(x, out);
	}
	if ( !sh_act && QwenSkl2_swiglu_pdl_exact_bf16x8(x->rows, 1u, 1u, 0u, 1u, x->stream,
			state->shared_gate_up, state->shared_act, c->shared_rows) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( CudaStageLaunched() != SPARK_STATUS_OK ||
		QwenProject(LM_FMT_BF16, layer->moe_shared_down, 0, state->shared_act, state->shared_out,
			x->rows, c->shared_rows, c->hidden, x->exact, x->sms, x->stream, x->prefill) != LM_LAUNCH_OK ||
		QwenSkl2_moe_local_finalize_gated_256(LmVecBlocksC(c->hidden, QH_THREADS), x->rows, 1u, 0u, 1u,
			x->stream, state->expert_out, state->route_packed_row, state->route_expert,
			state->shared_out, state->shared_logit, out, c->top_k,
			c->local_experts, c->hidden) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

#endif
