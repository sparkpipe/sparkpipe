#pragma once

static inline int32_t LgExpertProj(
	LingState *s, const LmLocalExpertRoutes *er, LingWeight w, uint16_t *up_dst, const LingFrame *f)
{
	const LingConfig *c = LingCfg(s);
	bool down = up_dst == 0;
	const uint16_t *src = down ? s->expert_act : s->normed;
	uint16_t *dst = down ? s->expert_out : up_dst;
	uint32_t in_dim = down ? c->moe_inter : c->hidden, out_dim = down ? c->hidden : c->moe_inter,
		exact = !f->step->commit;
	const LmWeightFormat fmt = LmWeightCodecFormatC(w.codec);
	const LmScaleTensor sc = LgScaleOf(w, c->local_experts, out_dim, in_dim);
	uint32_t min_r = c->local_experts == c->experts ? 64u : 32u;
	bool want_s = CudaStagePrefillWave(f->step) || er->rows >= min_r;
	if ( w.codec != SPARK_WEIGHT_CODEC_MXFP4_E2M1 && !exact && want_s )
	{
		uint32_t el = (uint32_t)(((uint64_t)er->routes * c->local_experts + c->experts - 1u) / c->experts);
		int32_t st = LmStreamGemmGroupedC(
			fmt, w.weight, sc, src, dst, er->group_row_offset, down ? 0 : er->route_source_token,
			er->local_experts, el > 0u ? el : 1u, in_dim, out_dim, er->multiprocessors, f->stream);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
	}
	return down
		? LmLocalExpertsDownC(fmt, er, w.weight, sc, src, dst, in_dim, out_dim, f->stream, exact)
		: LmLocalExpertsUpC(fmt, er, w.weight, sc, src, dst, in_dim, out_dim, f->stream, exact);
}

#define LgMoeSiluFlags(c) (((c)->ffn_silu_rounded ? 1u : 0u) | (!(c)->expert_weight_after_down ? 2u : 0u))

static inline uint32_t LgMoeTileIdx(uint32_t mean)
{
	if ( mean > 32u ) return 2u;
	return mean > 16u ? 1u : 0u;
}

static inline void LgExactMoeUp(
	LingState *s, const LingLayer *l, uint32_t routes, float rlim, SparkGpuStream st)
{
	const LingConfig *c = LingCfg(s);
	uint32_t max_act = routes < c->local_experts ? routes : c->local_experts;
	bool small_i = c->moe_inter <= 128u;
	uint32_t thr = small_i ? 128u : LG_THREADS;
	bool fp8 = l->moe_w1.scale != 0;
	uint32_t cpg = small_i ? 1u : 2u;
	if ( fp8 ) cpg = (!small_i && routes <= 256u) ? 2u : 1u;
	uint32_t cols = (thr / 32u) * cpg;
	static const uint32_t kFp8Id[3] = {
		LINGSKL2_ling_moe_exact_w1w3_fp8_128_c1,
		LINGSKL2_ling_moe_exact_w1w3_fp8_256_c1,
		LINGSKL2_ling_moe_exact_w1w3_fp8_256_c2
	};
	uint32_t fp8_idx = small_i ? 0u : (cpg == 2u ? 2u : 1u);
	uint32_t bf_id = small_i
		? LINGSKL2_ling_moe_exact_w1w3_bf16_128_c1 : LINGSKL2_ling_moe_exact_w1w3_bf16_256_c2;
	const void *ptrs[10] = {
		l->moe_w1.weight, l->moe_w1.scale, l->moe_w3.weight, l->moe_w3.scale, s->normed,
		s->packed_weight, s->active_experts, s->group_row_offset, s->route_source_token, s->expert_act
	};
	SparkGpuArg a[14];
	StagePackPtrs(a, ptrs, 10u);
	a[10] = SGU(c->hidden);
	a[11] = SGU(c->moe_inter);
	a[12] = SGU(LgMoeSiluFlags(c));
	a[13] = SGF(rlim);
	(void)LingSkl2LaunchArgs(fp8 ? kFp8Id[fp8_idx] : bf_id, SLA2((c->moe_inter + cols - 1u) / cols, max_act, thr, st, a,
		14u));
}

static inline void LgExactMoeDown(
	LingState *s, const LingLayer *l, uint32_t routes, SparkGpuStream st)
{
	const LingConfig *c = LingCfg(s);
	uint32_t max_act = routes < c->local_experts ? routes : c->local_experts;
	bool fp8 = l->moe_w2.scale != 0;
	uint32_t chunks = fp8 ? (c->moe_inter / 16u) : (c->moe_inter / 8u),
		li = chunks >= 32u ? 2u : (chunks >= 16u ? 1u : 0u), lanes = 8u << li, cpg = c->moe_inter <= 128u ? 1u : 2u;
	if ( fp8 ) cpg = (c->moe_inter > 128u && routes <= 256u) ? 2u : 1u;
	uint32_t cols = (LG_THREADS / lanes) * cpg;
	static const uint32_t kBfId[3] = {
		LINGSKL2_ling_moe_exact_w2_bf16_l8_c1,
		LINGSKL2_ling_moe_exact_w2_bf16_l16_c1,
		LINGSKL2_ling_moe_exact_w2_bf16_l32_c2
	};
	static const uint32_t kFpId[3] = {
		LINGSKL2_ling_moe_exact_w2_fp8_l8_c1,
		LINGSKL2_ling_moe_exact_w2_fp8_l32_c1,
		LINGSKL2_ling_moe_exact_w2_fp8_l32_c2
	};
	uint32_t fp_idx = !li ? 0u : (cpg == 2u ? 2u : 1u);
	const SparkGpuArg a[8] = {
		SGP(l->moe_w2.weight), SGP(l->moe_w2.scale), SGP(s->expert_act), SGP(s->active_experts),
		SGP(s->group_row_offset), SGP(s->expert_out), SGU(c->moe_inter), SGU(c->hidden)
	};
	(void)LingSkl2LaunchArgs(fp8 ? kFpId[fp_idx] : kBfId[li], SLA2((c->hidden + cols - 1u) / cols, max_act, LG_THREADS,
		st, a, 8u));
}

static inline bool LgMmaUpScaled(
	LingState *s, const LingLayer *l, const uint32_t meta[2], float rlim, SparkGpuStream st)
{
	const LingConfig *c = LingCfg(s);
	if ( (c->hidden % 128u) != 0u || (c->moe_inter % 64u) != 0u || c->moe_inter > 768u ) return false;
	uint32_t ti = LgMoeTileIdx((meta[0] + c->local_experts - 1u) / c->local_experts);
	uint32_t tm = 16u << ti,
		sh = 3u * (tm * 256u + 16384u);
	static const uint32_t kId[3] = {
		LINGSKL2_ling_moe_mma_w1w3_fp8_m16,
		LINGSKL2_ling_moe_mma_w1w3_fp8_m32,
		LINGSKL2_ling_moe_mma_w1w3_fp8_m64
	};
	const void *ptrs[10] = {
		l->moe_w1.weight, l->moe_w1.scale, l->moe_w3.weight, l->moe_w3.scale, s->normed,
		s->packed_weight, s->group_row_offset, s->tile_prefix_up, s->route_source_token, s->expert_act
	};
	SparkGpuArg a[15];
	StagePackPtrs(a, ptrs, 10u);
	a[10] = SGU(c->local_experts);
	a[11] = SGU(c->hidden);
	a[12] = SGU(c->moe_inter);
	a[13] = SGU(LgMoeSiluFlags(c));
	a[14] = SGF(rlim);
	if ( LingSkl2_glm52_build_tile_prefix_32(S1D(1u, st), s->group_row_offset, s->tile_prefix_up, CudaStageTileShift(tm),
		c->moe_inter / 64u, c->local_experts) != SPARK_GPU_SUCCESS ) return false;
	return LingSkl2LaunchArgs(
		kId[ti], CudaStagePersistentBlocks(meta[1], sh), 1u, 1u, 256u, 1u, sh, st, a, 15u) == SPARK_GPU_SUCCESS;
}

static inline bool LgMmaMoeUp(
	LingState *s, const LingLayer *l, const uint32_t meta[2], float rlim, SparkGpuStream st)
{
	if ( l->moe_w1.scale ) return LgMmaUpScaled(s, l, meta, rlim, st);
	const LingConfig *c = LingCfg(s);
	bool n80 = c->moe_inter == 80u;
	if ( (c->hidden % 64u) != 0u || (!n80 && (c->moe_inter % 64u) != 0u) ) return false;
	uint32_t ti = LgMoeTileIdx((meta[0] + c->local_experts - 1u) / c->local_experts);
	uint32_t tm = 16u << ti,
		sh = n80 ? 2u * ((tm + 160u) * 128u + 16u) : 3u * (tm + 128u) * 128u;
	uint32_t thr = tm == 16u ? 128u : 256u;
	if ( n80 ) thr = tm == 64u ? 320u : 160u;
	static const uint32_t kId[2][3] = {
		{
			LINGSKL2_ling_moe_mma_w1w3_bf16_m16, LINGSKL2_ling_moe_mma_w1w3_bf16_m32,
			LINGSKL2_ling_moe_mma_w1w3_bf16_m64
		},
		{
			LINGSKL2_ling_moe_mma_w1w3_n80_m16, LINGSKL2_ling_moe_mma_w1w3_n80_m32,
			LINGSKL2_ling_moe_mma_w1w3_n80_m64
		}
	};
	const void *ptrs[8] = {
		l->moe_w1.weight, l->moe_w3.weight, s->normed, s->packed_weight,
		s->group_row_offset, s->tile_prefix_up, s->route_source_token, s->expert_act
	};
	SparkGpuArg a[13];
	StagePackPtrs(a, ptrs, 8u);
	a[8] = SGU(c->local_experts);
	a[9] = SGU(c->hidden);
	a[10] = SGU(c->moe_inter);
	a[11] = SGU(LgMoeSiluFlags(c));
	a[12] = SGF(rlim);
	if ( LingSkl2_glm52_build_tile_prefix_32(S1D(1u, st), s->group_row_offset, s->tile_prefix_up, CudaStageTileShift(tm),
		n80 ? 1u : c->moe_inter / 64u, c->local_experts) != SPARK_GPU_SUCCESS ) return false;
	return LingSkl2LaunchArgs(
		kId[n80 ? 1u : 0u][ti], CudaStagePersistentBlocks(meta[1], sh),
		1u, 1u, thr, 1u, sh, st, a, 13u) == SPARK_GPU_SUCCESS;
}

static inline bool LgSolarRunSlice(
	LingState *s, const LingLayer *l, const LingFrame *f, const uint32_t sl[4])
{
	const LingConfig *c = LingCfg(s);
	static const uint32_t kId[3] = {
		LINGSKL2_ling_moe_mma_w2_k80_m16, LINGSKL2_ling_moe_mma_w2_k80_m32, LINGSKL2_ling_moe_mma_w2_k80_m64
	};
	uint32_t tm = 16u << sl[0];
	uint32_t sh = (tm + 64u) * 160u,
		thr = tm == 16u ? 128u : 256u;
	const SparkGpuArg wa[9] = {
		SGP(l->moe_w2.weight), SGP(s->expert_act), SGP(s->group_row_offset),
		SGP(s->tile_prefix_down), SGP(s->expert_out), SGU(c->local_experts),
		SGU(c->hidden), SGU(sl[1]), SGU(sl[2])
	};
	uint32_t blks = CudaStagePersistentBlocks(f->step->multiprocessors, sh);
	if ( LingSkl2LaunchArgs(kId[sl[0]], blks, 1u, 1u, thr, 1u, sh, f->stream, wa, 9u) != SPARK_GPU_SUCCESS )
		return false;
	return LingSkl2_ling_moe_finalize_warp_slice_128(S1D((sl[3] + 3u) / 4u, f->stream), s->expert_out,
		s->route_packed_row, s->route_expert, s->route_weight, s->shared_out, s->partial, sl[3], c->local_experts, sl[1],
		sl[2], c->hidden, !!c->expert_weight_after_down) == SPARK_GPU_SUCCESS;
}

static inline bool LgSolarMoeDown(
	LingState *s, const LingLayer *l, const LingFrame *f, uint32_t routes)
{
	const LingConfig *c = LingCfg(s);
	if ( c->moe_inter != 80u || (c->hidden % 64u) != 0u ) return false;
	uint32_t ti = LgMoeTileIdx((routes + c->local_experts - 1u) / c->local_experts),
		raw = ((uint32_t)((10u * 1024u * 1024u) / ((uint64_t)routes * 2u)) / 256u) * 256u, prev = 0u;
	uint32_t low = raw < 256u ? 256u : raw;
	uint32_t scols = (uint64_t)routes * c->hidden * 2u <= 16u * 1024u * 1024u ? c->hidden : (low > c->hidden ? c->hidden
		: low);
	for ( uint32_t cb = 0u; cb < c->hidden; cb += scols )
	{
		uint32_t cur = c->hidden - cb < scols ? c->hidden - cb : scols;
		if ( cur != prev && LingSkl2_glm52_build_tile_prefix_32(S1D(1u, f->stream), s->group_row_offset, s->tile_prefix_down,
			CudaStageTileShift(16u << ti), cur / 64u, c->local_experts) != SPARK_GPU_SUCCESS ) return false;
		prev = cur;
		uint32_t sl[4] = { ti, cb, cur, f->step->rows };
		if ( !LgSolarRunSlice(s, l, f, sl) ) return false;
	}
	return true;
}

static inline SparkStatus LgMoeRoute(LingState *s, const LingFrame *f, const LingLayer *l)
{
	const LingConfig *c = LingCfg(s);
	uint32_t rows = f->step->rows,
		routes = rows * c->top_k;
	const LmSkinnyDenseTarget rt[2] = {
		(LmSkinnyDenseTarget){ l->router, 0, s->router_logits, c->experts, 0u, 0u, LmScaleTensorNone() },
		StageBf16Tgt(l->shared_gate_up, s->shared_gate_up, 2u * c->shared_rows)
	};
	STG_LM(LgNormMulti(s, rt, 2u, f));
	if ( routes <= 32u )
	{
		STG_GPU(LingSkl2_ling_group_route_small_256(S1D(1u, f->stream), s->router_logits, l->expert_bias, rows, c->experts,
			c->groups, c->topk_groups, s->expert_first, c->local_experts, c->route_scale, f->step->route_fault, s->route_expert,
			s->route_weight, s->route_global, s->group_row_offset, s->route_packed_row, s->route_source_token, s->packed_weight,
			s->active_experts));
		return SPARK_STATUS_OK;
	}
	uint32_t wpb = LG_THREADS / LM_WARP_LANES;
	STG_GPU(LingSkl2_ling_group_topk_256(S1D((rows + wpb - 1u) / wpb, f->stream), s->router_logits, l->expert_bias, rows,
		c->experts, c->groups, c->topk_groups, s->expert_first, c->local_experts, c->route_scale, f->step->route_fault,
		s->route_expert, s->route_weight));
	STG_GPU(LingSkl2_ling_route_build_256(S1D(1u, f->stream), s->route_expert, s->route_weight, routes, c->local_experts,
		c->top_k, s->group_row_offset, s->route_packed_row, s->route_source_token, s->packed_weight, s->route_global,
		s->active_experts));
	return SPARK_STATUS_OK;
}

static inline SparkStatus LgSmallMoeFin(
	LingState *s, const LingFrame *f, const LingLayer *l, float slim)
{
	const LingConfig *c = LingCfg(s);
	bool fp8 = l->moe_w1.scale != 0;
	uint32_t chunks = fp8 ? (c->moe_inter / 16u) : (c->moe_inter / 8u),
		li = chunks >= 32u ? 2u : (chunks >= 16u ? 1u : 0u), grps = LG_THREADS / (8u << li);
	static const uint32_t kFinId[6] = {
		LINGSKL2_ling_moe_small_w2_fin_bf16_l8, LINGSKL2_ling_moe_small_w2_fin_bf16_l16,
		LINGSKL2_ling_moe_small_w2_fin_bf16_l32, LINGSKL2_ling_moe_small_w2_fin_fp8_l8,
		LINGSKL2_ling_moe_small_w2_fin_fp8_l16, LINGSKL2_ling_moe_small_w2_fin_fp8_l32
	};
	uint32_t w2f = (c->ffn_silu_rounded ? 1u : 0u) | (c->expert_weight_after_down ? 4u : 0u);
	const void *ptrs[9] = {
		l->moe_w2.weight, fp8 ? l->moe_w2.scale : 0, s->expert_act, s->route_packed_row,
		s->route_expert, s->route_weight, s->shared_gate_up, l->shared_down, s->partial
	};
	uint32_t uvals[5] = { c->moe_inter, c->hidden, c->shared_rows, c->local_experts, w2f };
	SparkGpuArg da[15];
	StagePackPtrs(da, ptrs, 9u);
	StagePackU32s(da + 9, uvals, 5u);
	da[14] = SGF(slim);
	STG_GPU(LingSkl2LaunchArgs(kFinId[(fp8 ? 3u : 0u) + li], SLA2((c->hidden + 2u * grps - 1u) / (2u * grps),
		f->step->rows, LG_THREADS, f->stream, da, 15u)));
	return SPARK_STATUS_OK;
}

static inline SparkStatus LgTrySmallMoe(
	LingState *s, const LingFrame *f, const LingLayer *l, const float lim[2], bool *done)
{
	*done = false;
	const LingConfig *c = LingCfg(s);
	uint32_t rows = f->step->rows, max_r = c->local_experts < c->experts ? 8u : 4u;
	if ( CudaStagePrefillWave(f->step) || rows > max_r ) return SPARK_STATUS_OK;
	if ( (!l->moe_w1.scale) != (!l->moe_w3.scale) ) return SPARK_STATUS_OK;
	if ( (!l->moe_w1.scale) != (!l->moe_w2.scale) ) return SPARK_STATUS_OK;
	bool fp8 = l->moe_w1.scale != 0;
	if ( fp8 && ((c->hidden % LG_FP8_BLOCK) != 0u || (c->moe_inter % LG_FP8_BLOCK) != 0u) ) return SPARK_STATUS_OK;
	uint32_t routes = rows * c->top_k;
	if ( !fp8 && c->local_experts == c->experts )
	{
		STG_GPU(LingSkl2_ling_moe_packed_w1w3_bf16_256(S2D((c->moe_inter + 15u) / 16u, routes, f->stream), l->moe_w1.weight,
			l->moe_w3.weight, s->normed, s->packed_weight, s->route_global, s->route_source_token, s->group_row_offset,
			s->expert_act, c->hidden, c->moe_inter, c->local_experts, LgMoeSiluFlags(c), lim[0]));
	}
	else LgExactMoeUp(s, l, routes, lim[0], f->stream);
	STG_OK(LgSmallMoeFin(s, f, l, lim[1]));
	*done = true;
	return SPARK_STATUS_OK;
}

static inline SparkStatus LgMoeDispatchUp(
	LingState *s, const LingFrame *f, const LingLayer *l,
	const LmLocalExpertRoutes *er, const float meta_f[2])
{
	const LingConfig *c = LingCfg(s);
	bool mxfp4 = meta_f[1] != 0.0f;
	bool pw = CudaStagePrefillWave(f->step);
	uint32_t exp_loc = (uint32_t)(((uint64_t)er->routes * c->local_experts + c->experts - 1u) / c->experts);
	bool loc_fit = c->local_experts == c->experts ? er->rows <= 64u : exp_loc <= c->local_experts,
		exact_moe = !pw && (!f->step->commit || loc_fit),
		solar_mma = f->step->commit && c->moe_inter == 80u && (pw || er->rows >= 256u), fused = false;
	if ( !mxfp4 && (!l->moe_w1.scale) == (!l->moe_w3.scale) )
	{
		uint32_t mma_meta[2] = { exp_loc, f->step->multiprocessors };
		if ( !exact_moe && (c->moe_inter != 80u || solar_mma) )
			fused = LgMmaMoeUp(s, l, mma_meta, meta_f[0], f->stream);
		if ( !fused && exact_moe && (!l->moe_w1.scale || (c->hidden % LG_FP8_BLOCK) == 0u) )
		{
			LgExactMoeUp(s, l, er->routes, meta_f[0], f->stream);
			fused = true;
		}
	}
	if ( fused ) return SPARK_STATUS_OK;
	STG_LM(LgExpertProj(s, er, l->moe_w1, s->expert_gate, f));
	STG_LM(LgExpertProj(s, er, l->moe_w3, s->expert_up, f));
	STG_GPU(LingSkl2_ling_silu_clamp_packed_256(S2D(LmVecBlocksC(c->moe_inter, LG_THREADS), er->routes, f->stream),
		s->expert_gate, s->expert_up, s->packed_weight, s->group_row_offset, c->local_experts, s->expert_act, c->moe_inter,
		LgMoeSiluFlags(c), meta_f[0]));
	return SPARK_STATUS_OK;
}

static inline SparkStatus LgMoeDispatchDown(
	LingState *s, const LingFrame *f, const LingLayer *l, const LmLocalExpertRoutes *er, bool mxfp4)
{
	const LingConfig *c = LingCfg(s);
	uint32_t rows = er->rows, routes = er->routes;
	bool pw = CudaStagePrefillWave(f->step);
	uint32_t exp_loc = (uint32_t)(((uint64_t)routes * c->local_experts + c->experts - 1u) / c->experts);
	bool loc_fit = c->local_experts == c->experts ? rows <= 64u : exp_loc <= c->local_experts,
		exact_moe = !pw && (!f->step->commit || loc_fit),
		sol_shape = !mxfp4 && f->step->commit && c->moe_inter == 80u,
		try_sol = sol_shape && (pw || rows >= 256u) && !l->moe_w2.scale;
	if ( try_sol && LgSolarMoeDown(s, l, f, routes) )
		return SPARK_STATUS_OK;
	if ( !mxfp4 && exact_moe && (!l->moe_w2.scale || (c->moe_inter % LG_FP8_BLOCK) == 0u) )
		LgExactMoeDown(s, l, routes, f->stream);
	else STG_LM(LgExpertProj(s, er, l->moe_w2, 0, f));
	STG_GPU(LingSkl2_ling_moe_local_finalize_256(S2D(LmVecBlocksC(c->hidden, LG_THREADS), rows, f->stream), s->expert_out,
		s->route_packed_row, s->route_expert, s->route_weight, s->shared_out, s->partial, c->top_k, c->local_experts,
		c->hidden, !!c->expert_weight_after_down));
	return SPARK_STATUS_OK;
}

static inline SparkStatus LingExperts(
	LingState *s, const LingFrame *f, const LingLayer *l, uint32_t index)
{
	const LingConfig *c = LingCfg(s);
	uint32_t rows = f->step->rows;
	float rl = c->routed_limit ? c->routed_limit(index) : 0.0f,
		sl = c->shared_limit ? c->shared_limit(index) : 0.0f;
	float lim[2] = { rl > 0.0f ? rl : (float)INFINITY, sl > 0.0f ? sl : (float)INFINITY };
	STG_OK(LgMoeRoute(s, f, l));
	bool m1 = l->moe_w1.codec == SPARK_WEIGHT_CODEC_MXFP4_E2M1;
	bool mxfp4 = m1 || l->moe_w3.codec == SPARK_WEIGHT_CODEC_MXFP4_E2M1 ||
		l->moe_w2.codec == SPARK_WEIGHT_CODEC_MXFP4_E2M1;
	if ( !mxfp4 )
	{
		bool done = false;
		STG_OK(LgTrySmallMoe(s, f, l, lim, &done));
		if ( done ) return SPARK_STATUS_OK;
	}
	STG_GPU(LingSkl2_ling_silu_mul_limit_256(S1D(rows, f->stream), s->shared_gate_up, s->shared_act, c->shared_rows,
		!!c->ffn_silu_rounded, lim[1]));
	STG_LM(LgLinTgt(c, StageBf16Tgt(l->shared_down, s->shared_out, c->hidden), s->shared_act, c->shared_rows, f));
	LmLocalExpertRoutes er = StageExpertRoutes(s, rows, c->top_k, c->local_experts, f->step->multiprocessors);
	float up_meta[2] = { lim[0], mxfp4 ? 1.0f : 0.0f };
	STG_OK(LgMoeDispatchUp(s, f, l, &er, up_meta));
	return LgMoeDispatchDown(s, f, l, &er, mxfp4);
}
