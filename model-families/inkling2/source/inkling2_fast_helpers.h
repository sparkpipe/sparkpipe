#pragma once

typedef struct Ink2MultiCtx {
	const uint16_t *src;
	uint32_t K;
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
} Ink2MultiCtx;

static inline SparkStatus Ink2MultiProj(
	const LmSkinnyDenseTarget *t, uint32_t cnt, const Ink2MultiCtx *ctx)
{
	const uint32_t rows = ctx->step->rows;
	if ( rows <= 8u && (ctx->K & 7u) == 0u )
	{
		const int32_t st = LmSkinnyDenseMultiC(
			LM_FMT_BF16, t, cnt, ctx->src, rows, ctx->K, ctx->stream,
			0u, 0u, cnt, 0, 0, 0, 0u);
		return st == LM_LAUNCH_OK ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	for ( uint32_t i = 0u; i < cnt; ++i )
	{
		if ( Ink2Linear((const uint16_t *)t[i].weight, ctx->src, t[i].output_bf16,
				rows, ctx->K, t[i].output_dimension, ctx->step, ctx->stream) != SPARK_STATUS_OK )
			return SPARK_STATUS_INTERNAL_ERROR;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2MsgFgGain(
	Inkling2State *s, const Inkling2CtrlWeights *ctrl,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const LmSkinnyDenseTarget t[2] = {
		{ ctrl->forget, s->gate_fg_bf16, 0, INK2_HIDDEN, INK2_HIDDEN, 0u, LmScaleTensorNone() },
		{ ctrl->gain, s->gate_mg_bf16, 0, INK2_HIDDEN, INK2_HIDDEN, 0u, LmScaleTensorNone() },
	};
	const Ink2MultiCtx ctx = { s->gate_low_bf16, INK2_GATE_RANK, step, stream };
	return Ink2MultiProj(t, 2u, &ctx);
}

static inline SparkStatus Ink2AttnProjs(
	Inkling2State *s, const Inkling2Layer *L,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const LmSkinnyDenseTarget t[4] = {
		{ L->q_proj, s->q_bf16, 0, INK2_Q_WIDTH, INK2_Q_WIDTH, 0u, LmScaleTensorNone() },
		{ L->r_proj, s->rel_bf16, 0, INK2_R_WIDTH, INK2_R_WIDTH, 0u, LmScaleTensorNone() },
		{ L->sink_proj, s->sink_bf16, 0, INK2_LOCAL_HEADS, INK2_LOCAL_HEADS, 0u, LmScaleTensorNone() },
		{ L->gate_attn, s->gate_attn_bf16, 0, INK2_Q_WIDTH, INK2_Q_WIDTH, 0u, LmScaleTensorNone() },
	};
	const Ink2MultiCtx ctx = { s->q_in_bf16, INK2_HIDDEN, step, stream };
	return Ink2MultiProj(t, 4u, &ctx);
}

static inline SparkStatus Ink2KvPairProj(
	const uint16_t *const w[2], uint16_t *const dst[2], const uint16_t *in_bf16,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t dyn_w = INK2_LOCAL_KV_HEADS * INK2_SCONV_KERNEL;
	const LmSkinnyDenseTarget t[2] = {
		{ w[0], dst[0], 0, INK2_KV_WIDTH, INK2_KV_WIDTH, 0u, LmScaleTensorNone() },
		{ w[1], dst[1], 0, dyn_w, dyn_w, 0u, LmScaleTensorNone() },
	};
	const Ink2MultiCtx ctx = { in_bf16, INK2_HIDDEN, step, stream };
	return Ink2MultiProj(t, 2u, &ctx);
}

typedef struct Ink2UpDesc {
	const void *w1;
	const void *s1;
	const void *w3;
	const void *s3;
	const void *act;
	const void *ridx;
	void *out;
	uint32_t experts;
	uint32_t hidden;
	uint32_t inter;
	float gcap;
	float ucap;
	uint32_t pad;
} Ink2UpDesc;

typedef struct Ink2DnDesc {
	const void *w2;
	const void *s2;
	const void *inter_act;
	const void *ridx;
	const void *rwt;
	void *out;
	uint32_t experts;
	uint32_t top_k;
	uint32_t hidden;
	uint32_t inter;
} Ink2DnDesc;

_Static_assert(sizeof(Ink2UpDesc) == 80u, "ink2 up desc");
_Static_assert(sizeof(Ink2DnDesc) == 64u, "ink2 dn desc");

static inline SparkStatus Ink2MoeSingle(
	Inkling2State *s, const Inkling2Layer *L, SparkGpuStream stream)
{
	const Ink2UpDesc ud = {
		L->moe_w1, L->moe_w1_scale, L->moe_w3, L->moe_w3_scale,
		s->q_in_bf16, s->route_idx, s->moe_inter_bf16,
		INK2_LOCAL_EXPERTS, INK2_HIDDEN, INK2_INTER,
		INK2_GATE_CAP, INK2_UP_CAP, 0u
	};
	const Ink2DnDesc dd = {
		L->moe_w2, L->moe_w2_scale, s->moe_inter_bf16, s->route_idx,
		s->route_wt, s->proj_bf16, INK2_LOCAL_EXPERTS, INK2_TOP_K,
		INK2_HIDDEN, INK2_INTER
	};
	const uint32_t gy = (INK2_INTER + 7u) >> 3u;
	const SparkGpuError e1 = L->is_mxfp8 != 0u
		? Inkling2Skl2_ink2_up_mxfp(INK2_TOP_K, gy, 1u, 0u, 1u, stream, &ud)
		: Inkling2Skl2_ink2_up_nvfp(INK2_TOP_K, gy, 1u, 0u, 1u, stream, &ud);
	const SparkGpuError e2 = e1 != SPARK_GPU_SUCCESS ? e1 : (L->is_mxfp8 != 0u
		? Inkling2Skl2_ink2_dn_mxfp(INK2_HIDDEN, 1u, 1u, 0u, 1u, stream, &dd)
		: Inkling2Skl2_ink2_dn_nvfp(INK2_HIDDEN, 1u, 1u, 0u, 1u, stream, &dd));
	if ( e2 != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2MoeSmall(
	Inkling2State *s, const Inkling2Layer *L,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t rows = step->rows;
	if ( rows == 1u && step->commit != 0u )
		return Ink2MoeSingle(s, L, stream);
	const uint32_t gy = (INK2_INTER + 31u) / 32u;
	const uint32_t hy = (INK2_HIDDEN + 15u) / 16u;
	const SparkGpuError e1 = L->is_mxfp8 != 0u
		? Inkling2Skl2_ink2_moe_mxfp8_w1w3(rows * INK2_TOP_K, gy, 1u, 0u, 1u, stream,
			L->moe_w1, L->moe_w1_scale, L->moe_w3, L->moe_w3_scale, s->q_in_bf16,
			s->route_idx, s->moe_inter_bf16, rows, INK2_LOCAL_EXPERTS, INK2_TOP_K,
			INK2_HIDDEN, INK2_INTER, INK2_GATE_CAP, INK2_UP_CAP)
		: Inkling2Skl2_ink2_moe_nvfp4_w1w3(rows * INK2_TOP_K, gy, 1u, 0u, 1u, stream,
			L->moe_w1, L->moe_w1_scale, L->moe_w3, L->moe_w3_scale, s->q_in_bf16,
			s->route_idx, s->moe_inter_bf16, rows, INK2_LOCAL_EXPERTS, INK2_TOP_K,
			INK2_HIDDEN, INK2_INTER, INK2_GATE_CAP, INK2_UP_CAP);
	const SparkGpuError e2 = e1 != SPARK_GPU_SUCCESS ? e1 : (L->is_mxfp8 != 0u
		? Inkling2Skl2_ink2_moe_mxfp8_w2_acc(rows, hy, 1u, 0u, 1u, stream,
			L->moe_w2, L->moe_w2_scale, s->moe_inter_bf16, s->route_idx, s->route_wt,
			s->proj_bf16, rows, INK2_LOCAL_EXPERTS, INK2_TOP_K, INK2_HIDDEN, INK2_INTER)
		: Inkling2Skl2_ink2_moe_nvfp4_w2_acc(rows, hy, 1u, 0u, 1u, stream,
			L->moe_w2, L->moe_w2_scale, s->moe_inter_bf16, s->route_idx, s->route_wt,
			s->proj_bf16, rows, INK2_LOCAL_EXPERTS, INK2_TOP_K, INK2_HIDDEN, INK2_INTER));
	if ( e2 != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2MoeMma(
	Inkling2State *s, const Inkling2Layer *L, uint32_t r, uint32_t u, SparkGpuStream sm)
{
	static const uint8_t kId[12] = {
		INKLING2SKL2_ink2_moe_nvfp4_mma_w1w3_m16, INKLING2SKL2_ink2_moe_nvfp4_mma_w1w3_m32,
		INKLING2SKL2_ink2_moe_nvfp4_mma_w1w3_m64, INKLING2SKL2_ink2_moe_nvfp4_mma_w2_m16,
		INKLING2SKL2_ink2_moe_nvfp4_mma_w2_m32, INKLING2SKL2_ink2_moe_nvfp4_mma_w2_m64,
		INKLING2SKL2_ink2_moe_mxfp8_mma_w1w3_m16, INKLING2SKL2_ink2_moe_mxfp8_mma_w1w3_m32,
		INKLING2SKL2_ink2_moe_mxfp8_mma_w1w3_m64, INKLING2SKL2_ink2_moe_mxfp8_mma_w2_m16,
		INKLING2SKL2_ink2_moe_mxfp8_mma_w2_m32, INKLING2SKL2_ink2_moe_mxfp8_mma_w2_m64
	};
	const uint32_t le = INK2_LOCAL_EXPERTS;
	uint32_t ti = r >= 128u ? 1u : 0u;
	if ( r >= 512u ) ti = 2u;
	const void *w1s[2] = { L->moe_w2, L->moe_w1 }, *s1s[2] = { L->moe_w2_scale, L->moe_w1_scale };
	const void *w3s[2] = { L->moe_w2, L->moe_w3 }, *s3s[2] = { L->moe_w2_scale, L->moe_w3_scale };
	const void *ins[2] = { s->moe_inter_bf16, s->q_in_bf16 };
	const void *ous[2] = { s->moe_packed_out, s->moe_inter_bf16 };
	const uint32_t ks[2] = { INK2_INTER, INK2_HIDDEN }, ns[2] = { INK2_HIDDEN, INK2_INTER };
	const uint32_t gxs[2] = { le * ((INK2_HIDDEN + 127u) / 128u), le * ((INK2_INTER + 63u) / 64u) };
	const float gcs[2] = { 0.0f, INK2_GATE_CAP }, ucs[2] = { 0.0f, INK2_UP_CAP };
	const void *ptrs[8] = { w1s[u], s1s[u], w3s[u], s3s[u], ins[u], ous[u], s->group_row_offset, s->route_source_token };
	const uint32_t u32s[3] = { le, ks[u], ns[u] };
	SparkGpuArg a[13];
	StagePackPtrs(a, ptrs, 8u);
	StagePackU32s(a + 8, u32s, 3u);
	a[11] = SGF(gcs[u]);
	a[12] = SGF(ucs[u]);
	const uint32_t idx = (L->is_mxfp8 ? 6u : 0u) + (u ? 0u : 3u) + ti;
	STG_GPU(Inkling2Skl2LaunchArgs(kId[idx], gxs[u], 1u, 1u, 256u, 1u, 0u, sm, a, 13u));
	return SPARK_STATUS_OK;
}
