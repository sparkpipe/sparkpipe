#pragma once

typedef struct GmGuMmaReq
{
	uint32_t tm, tn, threads, smem, id, rows, K, ffn_rows, experts, act_mode;
	bool router;
	float limit;
	const uint16_t *gu_w, *rt_w, *act;
	uint16_t *out_inter;
	float *rt_f32;
	SparkGpuStream stream;
} GmGuMmaReq;

static inline int32_t GmGateUpMma(const GmGuMmaReq *r)
{
	uint32_t nt = (r->ffn_rows + r->tn - 1u) / r->tn + (r->router ? (r->experts + r->tn - 1u) / r->tn : 0u);
	LmWeightPrefetchNote(r->stream, r->gu_w, (uint64_t)2u * r->ffn_rows * r->K * sizeof(uint16_t));
	if ( r->router && r->rt_w )
		LmWeightPrefetchNote(r->stream, r->rt_w, (uint64_t)r->experts * r->K * sizeof(uint16_t));
	const SparkGpuArg a[11] = {
		SGP(r->gu_w), SGP(r->rt_w), SGP(r->act), SGP(r->out_inter), SGP(r->rt_f32),
		SGU(r->rows), SGU(r->K), SGU(r->ffn_rows), SGU(r->experts), SGU(r->act_mode), SGF(r->limit)
	};
	return Gemma4Skl2LaunchArgs(
		r->id, (r->rows + r->tm - 1u) / r->tm, nt, 1u, r->threads, 1u, r->smem, r->stream, a, 11u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline uint32_t GmRowBucket(uint32_t rows)
{
	if ( rows == 1u ) return 0u;
	if ( rows <= 4u ) return 1u;
	return rows <= 8u ? 2u : 3u;
}

static inline SparkStatus GmMlpFusedRt(
	GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step,
	SparkGpuStream stream, uint32_t act_mode)
{
	const GemmaConfig *c = GemmaCfg(s);
	uint32_t rows = step->rows, ffn = l->ffn_rows;
	bool pw = CudaStagePrefillWave(step);
	if ( c->router_float )
	{
		if ( !(pw || rows >= 64u) || ((ffn & 31u) | (c->experts & 1u)) != 0u ) return SPARK_STATUS_NOT_FOUND;
		uint32_t bi = rows <= 16u ? 0u : (rows <= 32u ? 1u : 2u);
		static const uint32_t kIds[3] = {
			GEMMA4SKL2_g4_dense_gu_rt_mma_16x32,
			GEMMA4SKL2_g4_dense_gu_rt_mma_32x32,
			GEMMA4SKL2_g4_dense_gu_rt_mma_64x32
		};
		const GmGuMmaReq req = {
			16u << bi, 32u, 64u << bi, 0u, kIds[bi], rows, c->hidden, ffn, c->experts, act_mode,
			true, l->swiglu_limit, (const uint16_t *)l->gate_up, l->router_proj,
			s->normed, s->intermediate, s->router_probs, stream
		};
		STG_LM(GmGateUpMma(&req));
		s->router_fused_done = 1u;
		return SPARK_STATUS_OK;
	}
	uint32_t gu = 2u * ffn;
	bool sm_al = (gu + c->experts <= 1024u) && (((gu | c->experts) & 15u) == 0u),
		lg_al = ((gu | c->experts) & 31u) == 0u;
	if ( (sm_al || lg_al) && GemmaDualDenseMma(
		(const uint16_t *)l->gate_up, l->router_proj, s->normed,
		s->gate_up, s->router_logits, rows, c->hidden, gu, c->experts, stream) == LM_LAUNCH_OK )
		s->router_fused_done = 1u;
	return SPARK_STATUS_NOT_FOUND;
}

static inline SparkStatus GmMlpSplitGu(
	GemmaState *s, const GemmaLayer *l, uint32_t rows, uint32_t act_mode, SparkGpuStream stream)
{
	static const uint32_t kRm[4] = { 1u, 4u, 8u, 16u };
	static const uint32_t kId[4] = {
		GEMMA4SKL2_g4_exact_split_gu_r1, GEMMA4SKL2_g4_exact_split_gu_r4,
		GEMMA4SKL2_g4_exact_split_gu_r8, GEMMA4SKL2_g4_exact_split_gu_r16
	};
	const GemmaConfig *c = GemmaCfg(s);
	bool has_sig = c->moe && c->sigmoid_router,
		rt = has_sig && l->router_proj && c->experts <= LM_SKINNY_SPLIT_MAX_OUTPUTS;
	uint32_t idx = GmRowBucket(rows);
	uint32_t rm = kRm[idx];
	uint32_t npg = (rm == 4u || rm == 8u) ? 2u : 1u,
		nt = (l->ffn_rows + npg - 1u) / npg + (rt ? (c->experts + 2u * npg - 1u) / (2u * npg) : 0u);
	const SparkGpuArg a[12] = {
		SGP(l->gate_up), SGP(rt ? l->router_proj : 0), SGP(s->normed), SGP(s->intermediate),
		SGP(rt && !c->router_float ? s->router_logits : 0),
		SGP(rt && c->router_float ? s->router_probs : 0),
		SGU(rows), SGU(c->hidden), SGU(l->ffn_rows), SGU(rt ? c->experts : 0u), SGU(act_mode), SGF(l->swiglu_limit)
	};
	STG_GPU(Gemma4Skl2LaunchArgs(kId[idx], SLA2(nt, (rows + rm - 1u) / rm, GM_THREADS, stream, a, 12u)));
	if ( rt ) s->router_fused_done = 1u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus GmMlpTryExact(
	GemmaState *s, const GemmaLayer *l, uint32_t rows, uint32_t act_mode, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(s);
	if ( (c->hidden & 7u) != 0u ) return SPARK_STATUS_NOT_FOUND;
	if ( 2u * l->ffn_rows <= LM_SKINNY_SPLIT_MAX_OUTPUTS && c->hidden >= 2048u )
		return GmMlpSplitGu(s, l, rows, act_mode, stream);
	if ( 2u * l->ffn_rows > LM_SKINNY_SPLIT_MAX_OUTPUTS && c->hidden >= 256u && rows <= 16u )
	{
		static const uint32_t kId[4] = {
			GEMMA4SKL2_g4_exact_gate_up_act_r1, GEMMA4SKL2_g4_exact_gate_up_act_r4,
			GEMMA4SKL2_g4_exact_gate_up_act_r8, GEMMA4SKL2_g4_exact_gate_up_act_r16
		};
		const SparkGpuArg a[8] = {
			SGP(l->gate_up), SGP(s->normed), SGP(s->intermediate),
			SGU(rows), SGU(c->hidden), SGU(l->ffn_rows), SGU(act_mode), SGF(l->swiglu_limit)
		};
		STG_GPU(Gemma4Skl2LaunchArgs(kId[GmRowBucket(rows)], SLA1((l->ffn_rows + 3u) / 4u, 128u, stream, a, 8u)));
		return SPARK_STATUS_OK;
	}
	return SPARK_STATUS_NOT_FOUND;
}

static inline SparkStatus GmMlpDenseMma(
	GemmaState *s, const GemmaLayer *l, uint32_t rows, uint32_t act_mode, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(s);
	uint32_t ffn = l->ffn_rows;
	if ( (ffn >= 512u && rows <= 64u) || ((ffn & 15u) | (c->hidden & 63u)) != 0u ) return SPARK_STATUS_NOT_FOUND;
	GmGuMmaReq r = {
		16u, 16u, 32u, 0u, GEMMA4SKL2_g4_dense_gu_mma_16x16, rows, c->hidden, ffn, 0u,
		act_mode, false, l->swiglu_limit, (const uint16_t *)l->gate_up, 0, s->normed, s->intermediate, 0, stream
	};
	if ( rows > 128u && ffn >= 512u && (ffn & 63u) == 0u )
	{
		r.tm = 128u;
		r.tn = 64u;
		r.threads = 256u;
		r.smem = 98304u;
		r.id = GEMMA4SKL2_g4_dense_gu_mma_128x64;
	}
	else if ( rows > 128u )
	{
		r.tm = 64u;
		r.threads = 128u;
		r.id = GEMMA4SKL2_g4_dense_gu_mma_64x16;
	}
	else if ( rows > 64u && ffn >= 512u && (ffn & 31u) == 0u )
	{
		r.tm = 64u;
		r.tn = 32u;
		r.threads = 128u;
		r.smem = 49152u;
		r.id = GEMMA4SKL2_g4_dense_gu_mma_64x32;
	}
	else if ( rows > 16u )
	{
		r.tm = 32u;
		r.threads = 64u;
		r.id = GEMMA4SKL2_g4_dense_gu_mma_32x16;
	}
	STG_LM(GmGateUpMma(&r));
	return SPARK_STATUS_OK;
}

static inline SparkStatus GmMlpBf16Fast(
	GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step,
	SparkGpuStream stream, uint32_t act_mode)
{
	const GemmaConfig *c = GemmaCfg(s);
	uint32_t rows = step->rows;
	bool pw = CudaStagePrefillWave(step), wide = pw || (step->commit && rows > 8u),
		has_rt = c->moe && c->sigmoid_router && l->router_proj;
	if ( has_rt && wide && (c->hidden & 63u) == 0u )
	{
		SparkStatus fs = GmMlpFusedRt(s, l, step, stream, act_mode);
		if ( fs != SPARK_STATUS_NOT_FOUND || s->router_fused_done ) return fs;
	}
	if ( !pw && (rows <= 8u || !step->commit) )
	{
		SparkStatus es = GmMlpTryExact(s, l, rows, act_mode, stream);
		if ( es != SPARK_STATUS_NOT_FOUND ) return es;
	}
	return wide ? GmMlpDenseMma(s, l, rows, act_mode, stream) : SPARK_STATUS_NOT_FOUND;
}

static inline SparkStatus GemmaMlp(
	GemmaState *s, const SparkStageRunnerStep *step, SparkGpuStream stream, const GemmaLayer *l)
{
	const GemmaConfig *c = GemmaCfg(s);
	uint32_t rows = step->rows, ffn = l->ffn_rows, clamped = l->swiglu_limit != (float)INFINITY ? 2u : 1u,
		act_mode = c->gelu_mlp ? 0u : clamped;
	s->router_fused_done = 0u;
	SparkStatus fast = s->linear_codec == SPARK_WEIGHT_CODEC_BF16
		? GmMlpBf16Fast(s, l, step, stream, act_mode) : SPARK_STATUS_NOT_FOUND;
	if ( fast && fast != SPARK_STATUS_NOT_FOUND ) return fast;
	bool done = fast == SPARK_STATUS_OK;
	if ( !done && !s->router_fused_done )
	{
		int32_t gf = GemmaFfnDecode(s, l, step, act_mode, stream);
		STG_REQ(gf != 0, SPARK_STATUS_INTERNAL_ERROR);
		done = gf > 0;
	}
	if ( !done )
	{
		if ( !s->router_fused_done )
		{
			STG_LM(GemmaProject(
				s->linear_codec, l->gate_up, l->gu_s, s->normed,
				s->gate_up, 0, rows, c->hidden, 2u * ffn, step, stream));
		}
		STG_GPU(Gemma4Skl2_g4_gate_up_act_256(S2D(LmVecBlocksC(ffn, GM_THREADS), rows, stream), s->gate_up, s->intermediate,
			ffn, act_mode, act_mode == 2u ? l->swiglu_limit : (float)INFINITY));
	}
	STG_LM(GemmaProject(
		s->linear_codec, l->down, l->dn_s, s->intermediate,
		s->partial, 0, rows, ffn, c->hidden, step, stream));
	return SPARK_STATUS_OK;
}

static inline uint32_t GmMoeTileM(uint32_t mean, bool allow_128, uint32_t hi_thresh)
{
	if ( allow_128 && mean >= hi_thresh ) return 128u;
	if ( mean >= 22u ) return 64u;
	return mean >= 10u ? 32u : 16u;
}

static inline int32_t GmMoeUpMma(
	const GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step, bool gelu, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(s);
	uint32_t mean = (step->rows * c->top_k + c->experts - 1u) / c->experts,
		tm = GmMoeTileM(mean, c->local_experts < 64u, 50u);
	if ( Gemma4Skl2_glm52_build_tile_prefix_32(S1D(1u, stream), s->group_row_offset, s->tile_prefix_up,
		CudaStageTileShift(tm), c->moe_inter / 64u, c->local_experts) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	static const uint32_t kIds[4] = {
		GEMMA4SKL2_g4_moe_mma_w1_act_m16, GEMMA4SKL2_g4_moe_mma_w1_act_m32,
		GEMMA4SKL2_g4_moe_mma_w1_act_m64, GEMMA4SKL2_g4_moe_mma_w1_act_m128
	};
	uint32_t smem = (tm == 64u ? 2u : 3u) * (tm + 128u) * 128u;
	const SparkGpuArg a[13] = {
		SGP(l->moe_w1), SGP(l->moe_w3), SGP(!gelu ? s->normed : s->moe_normed), SGP(s->packed_weight),
		SGP(s->group_row_offset), SGP(s->tile_prefix_up), SGP(s->route_source_token), SGP(s->expert_act),
		SGU(c->local_experts), SGU(c->hidden), SGU(c->moe_inter), SGU((uint32_t)(gelu)), SGF(l->swiglu_limit)
	};
	return Gemma4Skl2LaunchArgs(
		kIds[CudaStageTileShift(tm) - 4u], CudaStagePersistentBlocks(step->multiprocessors, smem),
		1u, 1u, tm == 16u ? 128u : 256u, 1u, smem, stream, a, 13u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t GmMoeDownK128(
	const GemmaState *s, const GemmaLayer *l, uint32_t tm, uint32_t sms, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(s);
	if ( Gemma4Skl2_glm52_build_tile_prefix_32(S1D(1u, stream), s->group_row_offset, s->tile_prefix_down,
		CudaStageTileShift(tm), c->hidden / 128u, c->local_experts) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	static const uint32_t kK128[3] = {
		GEMMA4SKL2_glm52_moe_mma_w2_k128_bf16_m16,
		GEMMA4SKL2_glm52_moe_mma_w2_k128_bf16_m32,
		GEMMA4SKL2_glm52_moe_mma_w2_k128_bf16_m64
	};
	uint32_t smem = 2u * (tm + 128u) * 128u;
	const SparkGpuArg a[10] = {
		SGP(l->moe_w2), SGP(s->expert_act), SGP(s->group_row_offset), SGP(s->tile_prefix_down),
		SGP(s->expert_out), SGU(0u), SGU(c->hidden / 128u),
		SGU(c->local_experts == c->experts ? 1u : 0u), SGU(c->hidden), SGU(c->local_experts)
	};
	return Gemma4Skl2LaunchArgs(
		kK128[CudaStageTileShift(tm) - 4u], CudaStagePersistentBlocks(sms, smem),
		1u, 1u, 256u, 1u, smem, stream, a, 10u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t GmMoeDownMma(
	const GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(s);
	uint32_t mean = (step->rows * c->top_k + c->experts - 1u) / c->experts;
	bool h128 = (c->hidden & 127u) == 0u;
	uint32_t tm = GmMoeTileM(mean, c->moe_inter != 128u && h128, 96u);
	if ( c->moe_inter == 128u && h128 ) return GmMoeDownK128(s, l, tm, step->multiprocessors, stream);
	uint32_t tn = (tm >= 64u && h128) ? 128u : 64u;
	if ( Gemma4Skl2_glm52_build_tile_prefix_32(S1D(1u, stream), s->group_row_offset, s->tile_prefix_down,
		CudaStageTileShift(tm), c->hidden / tn, c->local_experts) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	uint32_t id = tn == 128u ? GEMMA4SKL2_g4_moe_mma_w2_64x128 : GEMMA4SKL2_g4_moe_mma_w2_64x64;
	if ( tm != 64u )
	{
		uint32_t sub = tm == 32u
			? GEMMA4SKL2_g4_moe_mma_w2_32x64 : GEMMA4SKL2_g4_moe_mma_w2_16x64;
		id = tm == 128u ? GEMMA4SKL2_g4_moe_mma_w2_128x128 : sub;
	}
	uint32_t smem = (tm == 64u ? 2u : 3u) * (tm + tn) * 128u;
	const SparkGpuArg a[9] = {
		SGP(l->moe_w2), SGP(s->expert_act), SGP(s->group_row_offset), SGP(s->tile_prefix_down),
		SGP(s->expert_out), SGU(c->local_experts), SGU(c->moe_inter), SGU(c->hidden),
		SGU(c->local_experts == c->experts ? 1u : 0u)
	};
	return Gemma4Skl2LaunchArgs(
		id, CudaStagePersistentBlocks(step->multiprocessors, smem),
		1u, 1u, tm == 16u ? 128u : 256u, 1u, smem, stream, a, 9u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline SparkStatus GmMoeRouteSmall(
	GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step, bool sig, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(s);
	bool f32_rt = sig && c->router_float;
	uint32_t tile_m = LmLaunchGroupedTileM(step->rows, c->top_k, c->local_experts + 1u),
		n_up = (c->moe_inter + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N,
		n_dn = (c->hidden + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	const void *p_lo[2] = {
		f32_rt ? (const void *)s->router_probs : (const void *)s->router_logits,
		sig ? l->expert_bias : l->expert_scale
	};
	const void *p_hi[8] = {
		step->route_fault, s->route_expert, s->route_weight, s->route_global,
		s->group_row_offset, s->route_packed_row, s->route_source_token, s->packed_weight
	};
	uint32_t u_lo[5] = { step->rows, c->experts, c->top_k, s->expert_first, c->local_experts };
	SparkGpuArg a[22];
	StagePackPtrs(a, p_lo, 2u);
	StagePackU32s(a + 2, u_lo, 5u);
	a[7] = SGF(c->routed_scale);
	a[8] = SGU(f32_rt ? 0u : 1u);
	StagePackPtrs(a + 9, p_hi, 8u);
	a[17] = SGU(tile_m);
	a[18] = SGU(n_up);
	a[19] = SGP(s->tile_prefix_up);
	a[20] = SGU(n_dn);
	a[21] = SGP(s->tile_prefix_down);
	uint32_t kid = sig
		? GEMMA4SKL2_g4_moe_sigmoid_route_small_256
		: GEMMA4SKL2_g4_moe_softmax_route_small_256;
	STG_GPU(Gemma4Skl2LaunchArgs(kid, SLA1(1u, GM_THREADS, stream, a, 22u)));
	return SPARK_STATUS_OK;
}

static inline SparkStatus GmMoeRoute(
	GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step, bool sig, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(s);
	uint32_t routes = step->rows * c->top_k;
	if ( routes <= 256u ) return GmMoeRouteSmall(s, l, step, sig, stream);
	bool f32_rt = sig && c->router_float;
	uint32_t warps = GM_THREADS / LM_WARP_LANES;
	const SparkGpuArg a[12] = {
		SGP(f32_rt ? (const void *)s->router_probs : (const void *)s->router_logits),
		SGP(sig ? l->expert_bias : l->expert_scale),
		SGU(step->rows), SGU(c->experts), SGU(c->top_k), SGU(s->expert_first), SGU(c->local_experts),
		SGF(c->routed_scale), SGU(f32_rt ? 0u : 1u),
		SGP(step->route_fault), SGP(s->route_expert), SGP(s->route_weight)
	};
	uint32_t kid = sig
		? GEMMA4SKL2_g4_moe_sigmoid_topk_local_256
		: GEMMA4SKL2_g4_moe_softmax_topk_local_256;
	STG_GPU(Gemma4Skl2LaunchArgs(kid, SLA1((step->rows + warps - 1u) / warps, GM_THREADS, stream, a, 12u)));
	uint32_t tile_m = LmLaunchGroupedTileM(step->rows, c->top_k, c->local_experts + 1u),
		n_up = (c->moe_inter + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N,
		n_dn = (c->hidden + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	STG_GPU(Gemma4Skl2_moe_route_build_packed_256(S1D(1u, stream), s->route_expert, s->route_weight, routes, c->top_k,
		c->local_experts + 1u, s->group_row_offset, s->route_packed_row, s->route_source_token, s->route_global,
		s->packed_weight, tile_m, n_up, s->tile_prefix_up, n_dn, s->tile_prefix_down));
	return SPARK_STATUS_OK;
}

static inline SparkStatus GmMoeBatchOne(
	GemmaState *s, const GemmaLayer *l, bool sig, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(s);
	bool hw = c->moe_inter == 128u;
	const SparkGpuArg wa[11] = {
		SGP(l->moe_w2), SGP(s->expert_act), SGP(s->route_packed_row), SGP(s->route_expert),
		SGP(sig ? s->partial : 0), SGP(s->partial + c->hidden), SGU(c->top_k),
		SGU(c->local_experts), SGU(c->moe_inter), SGU(c->hidden), SGU((uint32_t)(sig))
	};
	STG_GPU(Gemma4Skl2_g4_moe_b1_w1_w3_act_128(S2D((c->moe_inter + 7u) / 8u, c->top_k, stream), l->moe_w1, l->moe_w3, sig
		? s->normed : s->moe_normed, s->packed_weight, s->route_global, s->group_row_offset, s->expert_act, c->local_experts,
		c->hidden, c->moe_inter, !sig, l->swiglu_limit));
	uint32_t step_h = hw ? 32u : 8u;
	uint32_t kid = hw
		? GEMMA4SKL2_g4_moe_b1_w2_fin_hw_128 : GEMMA4SKL2_g4_moe_b1_w2_fin_fw_128;
	STG_GPU(Gemma4Skl2LaunchArgs(kid, SLA1((c->hidden + step_h - 1u) / step_h, 128u, stream, wa, 11u)));
	return SPARK_STATUS_OK;
}

static inline bool GmIsFastMoe(const SparkStageRunnerStep *step, uint32_t mean, bool pw)
{
	if ( !step->commit ) return true;
	return !pw && (step->rows <= 8u || mean <= 3u);
}

static inline SparkStatus GmMoeDispatchUp(
	GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step, bool sig, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(s);
	uint32_t rows = step->rows,
		routes = rows * c->top_k;
	uint32_t mean = (routes + c->experts - 1u) / c->experts;
	bool pw = CudaStagePrefillWave(step), fast = GmIsFastMoe(step, mean, pw),
		ex_bf16 = s->expert_codec == SPARK_WEIGHT_CODEC_BF16 && c->local_experts <= 256u,
		wide = !fast && (pw || rows >= 16u || routes >= 128u);
	if ( ex_bf16 && wide && ((c->hidden | c->moe_inter) & 63u) == 0u )
	{
		STG_LM(GmMoeUpMma(s, l, step, !sig, stream));
		return SPARK_STATUS_OK;
	}
	if ( ex_bf16 && c->hidden >= 256u )
	{
		const SparkGpuArg ea[11] = {
			SGP(l->moe_w1), SGP(l->moe_w3), SGP(sig ? s->normed : s->moe_normed), SGP(s->packed_weight),
			SGP(s->group_row_offset), SGP(s->route_source_token), SGP(s->expert_act),
			SGU(c->hidden), SGU(c->moe_inter), SGU((uint32_t)(!sig)), SGF(l->swiglu_limit)
		};
		uint32_t kid = mean <= 1u
			? GEMMA4SKL2_g4_moe_exact_w1_w3_r4 : GEMMA4SKL2_g4_moe_exact_w1_w3_r8;
		STG_GPU(Gemma4Skl2LaunchArgs(kid, SLA2((c->moe_inter + 7u) / 8u, c->local_experts, 128u, stream, ea, 11u)));
		return SPARK_STATUS_OK;
	}
	return GemmaMoeUpFallback(s, l, step, (uint32_t)(!sig) | (sig ? 2u : 0u), stream);
}

static inline SparkStatus GmMoeDispatchDown(
	GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(s);
	uint32_t rows = step->rows,
		routes = rows * c->top_k;
	uint32_t mean = (routes + c->experts - 1u) / c->experts;
	bool pw = CudaStagePrefillWave(step), fast = GmIsFastMoe(step, mean, pw),
		ex_bf16 = s->expert_codec == SPARK_WEIGHT_CODEC_BF16 && c->local_experts <= 256u,
		wide_dn = !fast && (pw || routes >= 8u);
	if ( ex_bf16 && wide_dn && ((c->moe_inter | c->hidden) & 63u) == 0u )
	{
		STG_LM(GmMoeDownMma(s, l, step, stream));
		return SPARK_STATUS_OK;
	}
	if ( ex_bf16 && fast && c->moe_inter == 128u )
	{
		STG_GPU(Gemma4Skl2_g4_moe_exact_w2_k128_256(S2D((c->hidden + 63u) / 64u, c->local_experts, stream), l->moe_w2,
			s->expert_act, s->group_row_offset, s->expert_out, c->hidden));
		return SPARK_STATUS_OK;
	}
	if ( ex_bf16 && fast && c->moe_inter >= 256u && c->moe_inter <= 2048u )
	{
		STG_GPU(Gemma4Skl2_g4_moe_exact_w2_gen_128(
			(c->hidden + 7u) / 8u, c->local_experts, 1u, 16u * c->moe_inter, 1u, stream,
			l->moe_w2, s->expert_act, s->group_row_offset, s->expert_out,
			c->moe_inter, c->hidden, mean <= 8u ? 1u : 0u));
		return SPARK_STATUS_OK;
	}
	LmLocalExpertRoutes er = StageExpertRoutes(s, step->rows, c->top_k, c->local_experts, step->multiprocessors);
	STG_LM(GemmaExpertProjection(
		s->expert_codec, &er, l->moe_w2, l->w2_s,
		s->expert_act, s->expert_out, 1u, c->moe_inter, c->hidden, step, stream));
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaRunExperts(
	GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step, SparkGpuStream stream, bool sig)
{
	const GemmaConfig *c = GemmaCfg(s);
	uint32_t rows = step->rows;
	bool done = sig && s->router_fused_done, f32_rt = sig && c->router_float;
	if ( sig ) s->router_fused_done = 0u;
	if ( !done ) STG_LM(GemmaProject(SPARK_WEIGHT_CODEC_BF16, l->router_proj, 0, sig ? s->normed : s->attn_full,
		f32_rt ? 0 : s->router_logits, f32_rt ? s->router_probs : 0, rows, c->hidden, c->experts, step, stream));
	int32_t mn = GemmaExpertDecode(s, l, step, !!sig, stream);
	STG_REQ(mn != 0, SPARK_STATUS_INTERNAL_ERROR);
	if ( mn > 0 ) return SPARK_STATUS_OK;
	STG_OK(GmMoeRoute(s, l, step, sig, stream));
	if ( s->expert_codec == SPARK_WEIGHT_CODEC_BF16 && !CudaStagePrefillWave(step) && rows == 1u )
		return GmMoeBatchOne(s, l, sig, stream);
	STG_OK(GmMoeDispatchUp(s, l, step, sig, stream));
	STG_OK(GmMoeDispatchDown(s, l, step, stream));
	uint32_t gx = rows >= step->multiprocessors ? 1u : LmVecBlocksC(c->hidden, GM_THREADS),
		flags = (uint32_t)(sig) | (c->local_experts == c->experts ? 2u : 0u);
	STG_GPU(Gemma4Skl2_g4_moe_local_finalize_256(S2D(gx, rows, stream), s->expert_out, s->route_packed_row,
		s->route_expert, sig ? s->partial : 0, s->partial + (uint64_t)rows * c->hidden, c->top_k, c->local_experts,
		c->hidden, flags));
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaNorm(
	GemmaState *s, const GemmaFrame *f, const uint16_t *src, const float *w, bool add)
{
	const GemmaConfig *c = GemmaCfg(s);
	uint32_t flags = (c->norm_round_first ? 1u : 0u) | (add ? 2u : 0u);
	STG_GPU(Gemma4Skl2_g4_add_rms_norm_256(S1D(f->step->rows, f->stream), src, add ? f->step->hidden_bf16 : 0,
		w, s->normed, c->hidden, c->norm_epsilon, flags));
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaAllReduce(
	GemmaState *s, const SparkStageRunnerStep *step, SparkGpuStream stream, GemmaBranch b, uint32_t blocks)
{
	uint16_t *rows = GemmaBranchRows(s, step, b);
	return CudaStageRound(
		GemmaBaseC(s), stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16,
		blocks * step->rows, 0u, rows, rows);
}

static inline SparkStatus GemmaStepBegin(
	void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	GemmaState *s = (GemmaState *)model;
	GemmaFrame *f = (GemmaFrame *)frame_void;
	const CudaStageState *base = GemmaBaseC(s);
	const GemmaConfig *c = GemmaCfg(s);
	SparkGpuStream stream = (SparkGpuStream)queue;
	STG_OK(CudaStageCheckTreeBeginC(step, false, 0));
	STG_REQ(step && step->rows && step->rows <= base->max_rows, SPARK_STATUS_INVALID_ARGUMENT);
	STG_REQ(step->sequences && step->sequences <= base->slots, SPARK_STATUS_INVALID_ARGUMENT);
	f->step = step;
	f->stream = stream;
	s->router_fused_done = 0u;
	if ( c->embed_norm )
	{
		STG_GPU(NormSkl2_head_rmsnorm_f32_pdl_bf16(S2D(1u, step->rows, stream), step->hidden_bf16, 0, step->hidden_bf16,
			step->rows, 1u, c->hidden, c->norm_epsilon, 1.0f));
	}
	else if ( c->embed_scale != 1.0f )
	{
		uint64_t width = (uint64_t)step->rows * c->hidden;
		STG_GPU(NormSkl2_lm_scale_elements_bf16_pdl(S1D(LmVecBlocksC(width, GM_THREADS), stream), step->hidden_bf16, width,
			c->embed_scale));
	}
	return GemmaNorm(s, f, step->hidden_bf16, s->layers[0].input_norm, false);
}

static inline SparkStatus GmPreNormFfn(
	GemmaState *s, const GemmaFrame *f, const GemmaLayer *l, uint32_t index, const float *next_norm)
{
	const GemmaConfig *c = GemmaCfg(s);
	bool moe = c->moe && index >= c->first_moe_layer;
	const GemmaBranch ffn = moe ? GEMMA_EXPERT_BRANCH : GEMMA_ATTENTION_BRANCH;
	STG_OK(GemmaNorm(s, f, GemmaBranchRows(s, f->step, GEMMA_ATTENTION_BRANCH), l->pre_ff_norm, true));
	STG_OK(GemmaMlp(s, f->step, f->stream, l));
	if ( moe && c->sigmoid_router ) STG_OK(GemmaRunExperts(s, l, f->step, f->stream, true));
	STG_OK(GemmaAllReduce(s, f->step, f->stream, ffn, 1u));
	if ( next_norm ) return GemmaNorm(s, f, GemmaBranchRows(s, f->step, ffn), next_norm, true);
	uint64_t elems = (uint64_t)f->step->rows * c->hidden;
	STG_GPU(NormSkl2_add_elements_pdl_exact_bf16x8(S1D(LmVecBlocksC(elems, GM_THREADS), f->stream), f->step->hidden_bf16,
		GemmaBranchRows(s, f->step, ffn), elems));
	return SPARK_STATUS_OK;
}

static inline SparkStatus GmPostNormFfn(
	GemmaState *s, const GemmaFrame *f, const GemmaLayer *l, const float *next_norm)
{
	const GemmaConfig *c = GemmaCfg(s);
	const SparkStageRunnerStep *step = f->step;
	bool triple = c->moe && !c->sigmoid_router;
	uint32_t rf = !!c->norm_round_first;
	float sc = triple ? (float)(1.0 / sqrt((double)c->hidden)) : 1.0f;
	STG_GPU(Gemma4Skl2_g4_post_norm_add_next_256(S1D(step->rows, f->stream), step->hidden_bf16, s->partial,
		l->post_attn_norm, 0, l->pre_ff_norm, s->normed, triple ? l->router_scale : 0, triple ? s->attn_full : 0, triple
		? l->pre_ff_norm_2 : 0, triple ? s->moe_normed : 0, c->hidden, c->post_epsilon, c->norm_epsilon, sc, rf | (triple
		? 4u : 0u)));
	STG_OK(GemmaMlp(s, step, f->stream, l));
	if ( c->moe ) STG_OK(GemmaRunExperts(s, l, step, f->stream, false));
	STG_OK(GemmaAllReduce(s, step, f->stream, GEMMA_ATTENTION_BRANCH, c->moe ? 2u : 1u));
	uint16_t *nd = next_norm ? s->normed : 0;
	SparkGpuError pe = c->moe
		? Gemma4Skl2_g4_moe_combine_next_256(S1D(step->rows, f->stream), step->hidden_bf16, s->partial,
			s->partial + (uint64_t)step->rows * c->hidden, l->post_ff_norm_1, l->post_ff_norm_2, l->post_ff_norm,
			l->layer_scalar, next_norm, nd, c->hidden, c->post_epsilon, c->norm_epsilon, rf)
		: Gemma4Skl2_g4_post_norm_add_next_256(S1D(step->rows, f->stream), step->hidden_bf16, s->partial, l->post_ff_norm,
			c->layer_scalar ? l->layer_scalar : 0, next_norm, nd, 0, 0, 0, 0, c->hidden, c->post_epsilon, c->norm_epsilon, 1.0f,
			rf | (c->layer_scalar ? 2u : 0u));
	STG_GPU(pe);
	return SPARK_STATUS_OK;
}
