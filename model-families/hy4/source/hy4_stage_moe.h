#pragma once

typedef struct HyMoeCtx
{
	HyState *st;
	const HyFrame *fr;
	const HyLayer *ly;
	const HyConfig *g;
	const SparkStageRunnerStep *step;
	SparkGpuStream sm;
	const uint16_t *moe_in;
	uint32_t rows, routes, exact, moe_h, force_stream, sms, expected_local;
	bool latent_moe, fp8_f32;
} HyMoeCtx;

static inline uint32_t HyMoeTileIdx(uint32_t mean)
{
	if ( mean > 40u ) return 3u;
	if ( mean > 24u ) return 2u;
	return mean > 10u ? 1u : 0u;
}

static inline SparkStatus HyMoeFusedRun(
	const HyMoeCtx *c, uint32_t id, uint32_t sh, uint64_t tb, bool w2)
{
	const HyState *st = c->st;
	const HyLayer *ly = c->ly;
	const HyConfig *g = c->g;
	uint32_t blk = CudaStagePersistentBlocks(c->sms, sh);
	if ( tb < blk ) blk = (uint32_t)tb;
	if ( w2 )
	{
		SparkGpuArg a2[8];
		const void *p2[5] = { ly->moe_w2.weight, ly->moe_w2.scale, st->expert_act, st->group_row_offset, st->expert_out };
		const uint32_t u2[3] = { g->local_experts, g->moe_inter, c->moe_h };
		StagePackPtrs(a2, p2, 5u);
		StagePackU32s(a2 + 5, u2, 3u);
		STG_GPU(Hy4Skl2LaunchArgs(id, blk, 1u, 1u, 256u, 1u, sh, c->sm, a2, 8u));
		return SPARK_STATUS_OK;
	}
	SparkGpuArg a1[13];
	const void *p1[9] = {
		ly->moe_w1.weight, ly->moe_w1.scale, ly->moe_w3.weight, ly->moe_w3.scale,
		c->moe_in, st->packed_weight, st->route_source_token, st->group_row_offset, st->expert_act
	};
	const uint32_t u1[3] = { g->local_experts, c->moe_h, g->moe_inter };
	StagePackPtrs(a1, p1, 9u);
	StagePackU32s(a1 + 9, u1, 3u);
	a1[12] = SGF(g->swiglu_limit);
	STG_GPU(Hy4Skl2LaunchArgs(id, blk, 1u, 1u, 256u, 1u, sh, c->sm, a1, 13u));
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyMoeFusedPair(const HyMoeCtx *c)
{
	const HyConfig *g = c->g;
	uint32_t idx = HyMoeTileIdx((c->expected_local + g->local_experts - 1u) / g->local_experts);
	uint32_t fi = c->fp8_f32 ? 1u : 0u, ex = (g->local_experts + 1u) * 4u;
	static const uint32_t kTm[4] = { 16u, 32u, 64u, 96u }, kTn2[4] = { 128u, 128u, 128u, 64u };
	static const uint32_t kSt1[4] = { 2u, 2u, 3u, 2u }, kSt2[4] = { 2u, 2u, 3u, 3u };
	static const uint32_t kId1[2][4] = {
		{ HY4SKL2_hy4_moe_mma_w1w3_mxfp8_m16, HY4SKL2_hy4_moe_mma_w1w3_mxfp8_m32,
			HY4SKL2_hy4_moe_mma_w1w3_mxfp8_m64, HY4SKL2_hy4_moe_mma_w1w3_mxfp8_m96 },
		{ HY4SKL2_hy4_moe_mma_w1w3_fp8_m16, HY4SKL2_hy4_moe_mma_w1w3_fp8_m32,
			HY4SKL2_hy4_moe_mma_w1w3_fp8_m64, HY4SKL2_hy4_moe_mma_w1w3_fp8_m96 }
	};
	static const uint32_t kId2[2][4] = {
		{ HY4SKL2_hy4_moe_mma_w2_mxfp8_m16, HY4SKL2_hy4_moe_mma_w2_mxfp8_m32,
			HY4SKL2_hy4_moe_mma_w2_mxfp8_m64, HY4SKL2_hy4_moe_mma_w2_mxfp8_m96 },
		{ HY4SKL2_hy4_moe_mma_w2_fp8_m16, HY4SKL2_hy4_moe_mma_w2_fp8_m32,
			HY4SKL2_hy4_moe_mma_w2_fp8_m64, HY4SKL2_hy4_moe_mma_w2_fp8_m96 }
	};
	uint32_t tm = kTm[idx], tn2 = kTn2[idx];
	uint64_t tiles = (uint64_t)c->expected_local / tm + g->local_experts;
	STG_OK(HyMoeFusedRun(c, kId1[fi][idx], kSt1[idx] * (tm * 256u + 16384u) + ex, tiles * (g->moe_inter / 64u), false));
	return HyMoeFusedRun(c, kId2[fi][idx], kSt2[idx] * (tm * 256u + tn2 * 128u) + ex, tiles * (c->moe_h / tn2), true);
}
static inline SparkStatus HySharedFfn(const HyMoeCtx *c)
{
	HyState *st = c->st;
	const HyLayer *ly = c->ly;
	if ( !CudaStagePrefillUnified(c->step) && (c->rows <= 8u || c->exact) )
	{
		uint32_t blk = (st->shared_rows + 1u) / 2u;
		if ( ly->shared_gate_up.codec == HY_CODEC_BF16 )
			STG_GPU(Hy4Skl2_hy4_shared_gate_up_silu_bf16_64(S1D(blk, c->sm),
				ly->shared_gate_up.weight, st->normed, st->shared_act, c->g->hidden, st->shared_rows, c->rows));
		else
			STG_GPU((ly->shared_gate_up.codec == HY_CODEC_FP8_BLOCK128
				? Hy4Skl2_hy4_shared_gate_up_silu_fp8_64 : Hy4Skl2_hy4_shared_gate_up_silu_mxfp8_64)(
				S1D(blk, c->sm), ly->shared_gate_up.weight, ly->shared_gate_up.scale,
				st->normed, st->shared_act, c->g->hidden, st->shared_rows, c->rows));
	}
	else
	{
		STG_LM(HyLinear(&ly->shared_gate_up, st->normed, st->shared_gate_up,
			c->rows, c->g->hidden, 2u * st->shared_rows, c->step, c->sm, 0u));
		STG_GPU(Hy4Skl2_ling_silu_mul_limit_256(S1D(c->rows, c->sm),
			st->shared_gate_up, st->shared_act, st->shared_rows, 0u, INFINITY));
	}
	STG_LM(HyLinear(&ly->shared_down, st->shared_act, st->shared_out,
		c->rows, st->shared_rows, c->g->hidden, c->step, c->sm, 0u));
	return SPARK_STATUS_OK;
}
static inline SparkStatus HyMoeRoute(const HyMoeCtx *c)
{
	HyState *st = c->st;
	const HyConfig *g = c->g;
	const HyLayer *ly = c->ly;
	uint32_t tm = LmLaunchGroupedTileM(c->rows, g->top_k, g->local_experts + 1u),
		n_up = (g->moe_inter + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N,
		n_dn = (c->moe_h + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
	if ( c->routes <= 32u && g->top_k <= 8u )
	{
		STG_GPU(Hy4Skl2_hy4_sigmoid_route_small_256(S1D(1u, c->sm),
			st->router_logits, ly->router_bias, c->rows, g->experts,
			st->expert_first, g->local_experts, g->route_scale, c->step->route_fault,
			st->route_expert, st->route_weight, st->route_global, st->group_row_offset,
			st->route_packed_row, st->route_source_token, st->packed_weight,
			tm, n_up, st->tile_prefix_up, n_dn, st->tile_prefix_down));
		return SPARK_STATUS_OK;
	}
	if ( g->top_k > 8u )
	{
		STG_GPU(Hy4Skl2_hy4_flash_sigmoid_topk16_32(S1D(c->rows, c->sm),
			st->router_logits, ly->router_bias, c->rows, g->experts, g->top_k,
			st->expert_first, g->local_experts, g->route_scale,
			st->route_expert, st->route_weight));
	}
	else
	{
		uint32_t warps = HY_THREADS / LM_WARP_LANES;
		STG_GPU(Hy4Skl2_ling_group_topk_256(S1D((c->rows + warps - 1u) / warps, c->sm),
			st->router_logits, ly->router_bias, c->rows, g->experts, 1u, 1u,
			st->expert_first, g->local_experts, g->route_scale, c->step->route_fault,
			st->route_expert, st->route_weight));
	}
	STG_GPU(Hy4Skl2_moe_route_build_packed_256(S1D(1u, c->sm),
		st->route_expert, st->route_weight, c->routes, g->top_k, g->local_experts + 1u,
		st->group_row_offset, st->route_packed_row, st->route_source_token,
		st->route_global, st->packed_weight, tm, n_up, st->tile_prefix_up, n_dn, st->tile_prefix_down));
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyMoeFast(const HyMoeCtx *c, bool *done)
{
	static __typeof__(Hy4Skl2_hy4_moe_small_w2_finalize_mxfp8_l16_128) *const kSm[2][2] = {
		{ Hy4Skl2_hy4_moe_small_w2_finalize_mxfp8_l16_128, Hy4Skl2_hy4_moe_small_w2_finalize_mxfp8_l32_128 },
		{ Hy4Skl2_hy4_moe_small_w2_finalize_fp8_l16_128, Hy4Skl2_hy4_moe_small_w2_finalize_fp8_l32_128 }
	};
	
	static __typeof__(Hy4Skl2_hy4_moe_fast_w2_mxfp8_l16_128) *const kW2[2][2] = {
		{ Hy4Skl2_hy4_moe_fast_w2_mxfp8_l16_128, Hy4Skl2_hy4_moe_fast_w2_mxfp8_l32_128 },
		{ Hy4Skl2_hy4_moe_fast_w2_fp8_l16_128, Hy4Skl2_hy4_moe_fast_w2_fp8_l32_128 }
	};
	const HyState *st = c->st;
	const HyLayer *ly = c->ly;
	const HyConfig *g = c->g;
	uint32_t pblk = c->sms * 4u, lanes = (g->moe_inter / 16u) >= 32u ? 32u : 16u;
	uint32_t fi = c->fp8_f32 ? 1u : 0u, li = lanes == 32u ? 1u : 0u;
	STG_GPU((c->fp8_f32 ? Hy4Skl2_hy4_moe_fast_w1w3_fp8_128 : Hy4Skl2_hy4_moe_fast_w1w3_mxfp8_128)(
		S1D(pblk, c->sm), ly->moe_w1.weight, ly->moe_w1.scale, ly->moe_w3.weight, ly->moe_w3.scale,
		c->moe_in, st->packed_weight, st->route_source_token, st->group_row_offset,
		st->expert_act, g->local_experts, c->moe_h, g->moe_inter, c->rows, g->swiglu_limit));
	if ( c->rows == 1u && !c->latent_moe )
	{
		uint32_t cols = (128u / lanes) * 4u;
		*done = true;
		STG_GPU(kSm[fi][li](S1D((c->moe_h + cols - 1u) / cols, c->sm), ly->moe_w2.weight, ly->moe_w2.scale,
			st->expert_act, st->route_packed_row, st->route_expert, st->shared_out, st->partial,
			g->top_k, g->local_experts, g->moe_inter, c->moe_h));
		return SPARK_STATUS_OK;
	}
	STG_GPU(kW2[fi][li](S1D(pblk, c->sm), ly->moe_w2.weight, ly->moe_w2.scale,
		st->expert_act, st->group_row_offset, st->expert_out, g->local_experts, g->moe_inter, c->moe_h));
	return SPARK_STATUS_OK;
}
static inline int32_t HyExpertProj(const HyMoeCtx *c, const LmLocalExpertRoutes *er, uint32_t which)
{
	const HyConfig *g = c->g;
	const HyState *st = c->st;
	const HyLayer *ly = c->ly;
	bool down = which == 2u;
	const HyScaled *const ws[3] = { &ly->moe_w1, &ly->moe_w3, &ly->moe_w2 };
	uint16_t *const outs[3] = { st->expert_gate, st->expert_up, st->expert_out };
	const HyScaled *w = ws[which];
	const uint16_t *act = down ? st->expert_act : c->moe_in;
	uint16_t *out = outs[which];
	uint32_t in_dim = down ? g->moe_inter : c->moe_h;
	uint32_t out_dim = down ? c->moe_h : g->moe_inter;
	LmWeightFormat fmt = HyToFormat(w->codec);
	LmScaleTensor sc = HyScales(w, g->local_experts, out_dim, in_dim);
	if ( !c->exact && (er->rows >= 16u || c->force_stream != 0u) )
	{
		const uint32_t *rmap = down ? (const uint32_t *)0 : er->route_source_token;
		int32_t rc = LmStreamGemmGroupedC(fmt, w->weight, sc, act, out, er->group_row_offset,
			rmap, er->local_experts, c->expected_local, in_dim, out_dim, er->multiprocessors, c->sm);
		if ( rc != LM_LAUNCH_ERR_SHAPE ) return rc;
	}
	return down
		? LmLocalExpertsDownC(fmt, er, w->weight, sc, act, out, in_dim, out_dim, c->sm, c->exact)
		: LmLocalExpertsUpC(fmt, er, w->weight, sc, act, out, in_dim, out_dim, c->sm, c->exact);
}

static inline SparkStatus HyMoeFinalize(const HyMoeCtx *c, bool fb)
{
	if ( fb )
	{
		const HyState *st = c->st;
		const HyConfig *g = c->g;
		LmLocalExpertRoutes er = StageExpertRoutes(st, c->rows, g->top_k, g->local_experts, c->step->multiprocessors);
		STG_LM(HyExpertProj(c, &er, 0u));
		STG_LM(HyExpertProj(c, &er, 1u));
		STG_GPU(Hy4Skl2_ling_silu_clamp_packed_256(S2D(LmVecBlocksC(g->moe_inter, HY_THREADS), c->routes, c->sm),
			st->expert_gate, st->expert_up, st->packed_weight, st->group_row_offset, g->local_experts, st->expert_act,
				g->moe_inter, 6u, g->swiglu_limit));
		STG_LM(HyExpertProj(c, &er, 2u));
	}
	HyState *st = c->st;
	const HyConfig *g = c->g;
	if ( c->latent_moe )
	{
		uint32_t elems = c->rows * g->hidden;
		STG_GPU(Hy4Skl2_g4_moe_local_finalize_256(
			S2D(LmVecBlocksC(c->moe_h, HY_THREADS), c->rows, c->sm),
			st->expert_out, st->route_packed_row, st->route_expert,
			st->routed_latent, st->routed_latent, g->top_k, g->local_experts, c->moe_h, 0u));
		STG_LM(HyDense16(c->ly->moe_up_proj, st->routed_latent, st->partial, 0,
			c->rows, c->moe_h, g->hidden, c->step, c->sm, 0u));
		STG_GPU(Hy4Skl2_hy4_flash_add_bf16_256(
			S1D((elems + HY_THREADS - 1u) / HY_THREADS, c->sm),
			st->partial, st->shared_out, elems));
		return SPARK_STATUS_OK;
	}
	STG_GPU(Hy4Skl2_ling_moe_local_finalize_256(
		S2D(LmVecBlocksC(g->hidden, HY_THREADS), c->rows, c->sm),
		st->expert_out, st->route_packed_row, st->route_expert, 0,
		st->shared_out, st->partial, g->top_k, g->local_experts, g->hidden, 0u));
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyExperts(HyState *st, const HyFrame *fr, const HyLayer *ly)
{
	const HyConfig *g = HyCfg(st);
	const SparkStageRunnerStep *step = fr->step;
	uint32_t rows = step->rows, routes = rows * g->top_k, c1 = ly->moe_w1.codec;
	bool uq = c1 != HY_CODEC_BF16 && c1 == ly->moe_w3.codec && c1 == ly->moe_w2.codec;
	HyMoeCtx c = {
		st, fr, ly, g, step, fr->stream, st->normed, rows, routes,
		step->commit == 0u ? 1u : 0u, HyMoeHidden(g),
		CudaStagePrefillUnified(step) ? 1u : 0u,
		step->multiprocessors ? step->multiprocessors : 48u,
		(uint32_t)(((uint64_t)routes * g->local_experts + g->experts - 1u) / g->experts),
		g->moe_hidden != 0u, c1 == HY_CODEC_FP8_BLOCK128
	};
	STG_LM(HyDense16(ly->router, st->normed, 0, st->router_logits, rows, g->hidden, g->experts, step, c.sm, 0u));
	STG_OK(HyMoeRoute(&c));
	STG_OK(HySharedFfn(&c));
	if ( c.latent_moe )
	{
		STG_LM(HyDense16(ly->moe_down_proj, st->normed, st->routed_in, 0,
			rows, g->hidden, c.moe_h, step, c.sm, 0u));
		c.moe_in = st->routed_in;
	}
	bool done = false, fb = false;
	if ( uq && !c.force_stream && (c.exact || rows <= 8u) )
		STG_OK(HyMoeFast(&c, &done));
	else if ( uq && !c.exact )
		STG_OK(HyMoeFusedPair(&c));
	else fb = true;
	return done ? SPARK_STATUS_OK : HyMoeFinalize(&c, fb);
}

static inline SparkStatus HyEngramHash(const HyState *st, const HyFrame *fr, const HyLayer *ly)
{
	const SparkStageRunnerStep *step = fr->step;
	uint32_t rows = step->rows, blk = (rows + 63u) / 64u, hpo = HyCfg(st)->engram_heads_per_order;
	STG_REQ(step->token_ids != 0, SPARK_STATUS_INVALID_ARGUMENT);
	if ( step->tree )
	{
		STG_GPU(Hy4Skl2_d41_tree_ngram_hash_64(S1D(blk, fr->stream), step->token_ids, st->engram_lookup_table,
			step->positions, step->parent_rows, step->recurrent_index, st->engram_history, 4u, ly->engram_mult,
			ly->engram_primes, ly->engram_offsets, st->engram_ids, rows, 2u, hpo, st->engram_pad_compressed));
		return SPARK_STATUS_OK;
	}
	STG_GPU(Hy4Skl2_ngram_hash_64(S1D(blk, fr->stream), step->token_ids, st->engram_lookup_table, step->positions,
		st->row_lane, st->row_ordinal, step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index,
		st->engram_history, 4u, ly->engram_mult, ly->engram_primes, ly->engram_offsets, st->engram_ids,
		rows, 2u, hpo, st->engram_pad_compressed, 0xFFFFFFFFu, 99u));
	return SPARK_STATUS_OK;
}
static inline SparkStatus HyEngram(HyState *st, const HyFrame *fr, const HyLayer *ly)
{
	const HyConfig *g = HyCfg(st);
	const CudaStageState *base = HyBaseC(st);
	const SparkStageRunnerStep *step = fr->step;
	SparkGpuStream sm = fr->stream;
	uint32_t rows = step->rows, th = HyEngramTotalHeads(g), lh = HyEngramLocalHeads(g),
		hd = g->engram_head_dim, lcols = lh * hd, hf = base->tp_rank * lh;
	STG_OK(HyEngramHash(st, fr, ly));
	if ( ly->engram_table_codec == HY_CODEC_FP8_BLOCK128 )
		STG_GPU(Hy4Skl2_hy4_flash_engram_gather_norm_fp8_128(S2D(rows, lh, sm),
			st->engram_ids, ly->engram_table, ly->engram_table_scale,
			ly->engram_head_norms, st->engram_local, hf, lh, th, hd));
	else
		STG_GPU(Hy4Skl2_hy4_flash_engram_gather_norm_bf16_128(S2D(rows, lh, sm),
			st->engram_ids, ly->engram_table, ly->engram_head_norms,
			st->engram_local, hf, lh, th, hd));
	const uint16_t *src = st->engram_local;
	if ( base->tp_degree > 1u )
	{
		uint32_t units = (uint32_t)(((uint64_t)rows * lcols + g->hidden - 1u) / g->hidden);
		STG_OK(CudaStageRound(base, sm, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
			units, 0u, st->engram_local, st->gathered));
		STG_GPU(Hy4Skl2_hy4_flash_engram_unpack_256(S2D(rows, base->tp_degree, sm),
			st->gathered, st->engram_embed, rows, base->tp_degree, lcols,
			(uint64_t)units * g->hidden));
		src = st->engram_embed;
	}
	STG_LM(HyDense16(ly->engram_kv_w, src, st->engram_kv, 0,
		rows, HyEngramWidth(g), (g->streams + 1u) * g->hidden, step, sm, 0u));
	STG_GPU(Hy4Skl2_hy4_flash_engram_gate_add_256(S1D(rows, sm),
		st->streams, st->engram_kv, ly->engram_kv_b, ly->engram_norm_k, ly->engram_norm_q,
		ly->engram_pre_gamma, ly->engram_hc_scales, step->token_ids,
		rows, g->hidden, g->streams, g->engram_pad_id));
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyHyperStep(
	HyState *st, const HyFrame *fr, const HyLayer *ly, HyHyperPart part, bool has_post)
{
	const HyConfig *g = HyCfg(st);
	bool ffn = part == HY_FFN_PART;
	uint32_t rows = fr->step->rows, h = g->hidden, dgx = rows <= 16u ? rows : (rows + 7u) / 8u;
	const float *fn = ffn ? ly->mlp_hc_fn : ly->attn_hc_fn, *sc = ffn ? ly->mlp_hc_scale : ly->attn_hc_scale,
		*bs = ffn ? ly->mlp_hc_base : ly->attn_hc_base;
	const uint16_t *nw = ffn ? ly->post_norm : ly->input_norm;
	if ( g->streams == 4u && !(h % (HY_THREADS * 8u)) && rows > 512u )
	{
		if ( has_post )
			STG_GPU(Hy4Skl2_hy4_hc_fused_single_pass_p1(rows, 1u, 1u, 8u * h, 1u, fr->stream,
				st->streams, st->hc_post, st->partial, fn, bs, sc, st->hc_post, nw, st->normed,
				h, g->epsilon, g->hc_epsilon, g->hc_magnitude));
		else
			STG_GPU(Hy4Skl2_hy4_hc_fused_single_pass_p0(rows, 1u, 1u, 8u * h, 1u, fr->stream,
				st->streams, fn, bs, sc, st->hc_post, nw, st->normed,
				h, g->epsilon, g->hc_epsilon, g->hc_magnitude));
		return SPARK_STATUS_OK;
	}
	float *hb = rows <= LM_HC_MIX_SPLIT_ROWS ? st->hc_partial : (float *)st->expert_out;
#define HY_HCD(k, ...) STG_GPU(Hy4Skl2_hy4_hc_post_dot_##k(S2D(dgx, 16u, fr->stream), st->streams, __VA_ARGS__))
	if ( has_post && rows <= 16u ) HY_HCD(small_p1, st->hc_post, st->partial, fn, hb, h);
	else if ( has_post ) HY_HCD(tile_p1, st->hc_post, st->partial, fn, hb, h, rows);
	else if ( rows <= 16u ) HY_HCD(small_p0, fn, hb, h);
	else HY_HCD(tile_p0, fn, hb, h, rows);
#undef HY_HCD
	STG_GPU(Hy4Skl2_hy4_hc_mix_norm_256(S1D(rows, fr->stream),
		st->streams, hb, bs, sc, st->hc_post, nw, st->normed, h, g->epsilon, g->hc_epsilon, g->hc_magnitude));
	return SPARK_STATUS_OK;
}
static inline SparkStatus HyGlobalTensors(void *model, CudaStageTensors *t)
{
	HyState *s = (HyState *)model;
	const HyConfig *g = HyCfg(s);
	const StageNamedSpan f32s[] = {
		{ "head_hc_fn", (uint64_t)g->streams * HyResidual(g), &s->head_hc_fn },
		{ "head_hc_base", g->streams, &s->head_hc_base },
		{ "head_hc_scale", 1u, &s->head_hc_scale }
	};
	StageAddF32Table(t, f32s, 3u);
	if ( g->engram_layers )
		CudaStageTensorsAdd(t, "engram_lookup_table", "u32", (uint64_t)g->vocab * 4u,
			(const void **)&s->engram_lookup_table, 0u);
	return SPARK_STATUS_OK;
}

typedef struct HyScaledSpec
{
	HyScaled *field;
	uint64_t rows;
	uint32_t cols;
	const char *name;
} HyScaledSpec;

static inline SparkStatus HyAddScaledBatch(
	HyState *s, CudaStageTensors *t, uint32_t idx, const HyScaledSpec *arr, size_t n)
{
	const HyConfig *g = HyCfg(s);
	for ( size_t i = 0u; i < n; ++i )
	{
		const HyScaledSpec *sp = &arr[i];
		char full[SPARK_NAMED_PACK_MAX_NAME_BYTES];
		SparkNamedPackEntry e;
		snprintf(full, sizeof(full), "layers.%u.%s", idx, sp->name);
		if ( SparkNamedPackEntryLoad(&s->pack.pack, full, &e) == SPARK_STATUS_OK && !strcmp(e.kind, "bf16") )
		{
			sp->field->codec = HY_CODEC_BF16;
			sp->field->scale = 0;
			StageAddBf16(t, sp->name, sp->rows * sp->cols, &sp->field->weight);
			continue;
		}
		if ( SparkNamedPackEntryLoad(&s->pack.pack, full, &e) == SPARK_STATUS_OK && !strcmp(e.kind, "fp8_e4m3") )
		{
			sp->field->codec = HY_CODEC_FP8_BLOCK128;
			STG_OK(CudaStageTensorsAddFp8BlockChecked(t, g->tag, idx, sp->name,
				sp->rows, sp->cols, HY_FP8_BLOCK, &sp->field->weight, &sp->field->scale));
			continue;
		}
		if ( sp->cols % HY_SCALE_GROUP != 0u )
		{
			fprintf(stderr, "%s: layer %u %s has %u columns, not whole %u-column scale groups\n",
				g->tag, idx, sp->name, sp->cols, HY_SCALE_GROUP);
			SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
		}
		sp->field->codec = HY_CODEC_MXFP8;
		CudaStageTensorsAdd(t, sp->name, "fp8", sp->rows * sp->cols, &sp->field->weight, 0u);
		CudaStageTensorsAddScaled(t, sp->name, "_scale", "u8",
			sp->rows * (sp->cols / HY_SCALE_GROUP), &sp->field->scale, 0u);
	}
	return SPARK_STATUS_OK;
}
static inline SparkStatus HyLayerIdxTensors(HyState *s, CudaStageTensors *t, uint32_t idx, HyLayer *ly)
{
	const HyConfig *g = HyCfg(s);
	if ( HyIndexerLayer(idx) )
	{
		const HyScaledSpec isc[] = {
			{ &ly->index_q, HyIndexWidth(g), g->q_lora, "index_q" },
			{ &ly->index_k, g->index_dim, g->hidden, "index_k" }
		};
		STG_OK(HyAddScaledBatch(s, t, idx, isc, 2u));
		StageAddF32(t, "index_k_norm", g->index_dim, &ly->index_k_norm);
		StageAddBf16(t, "index_weights", (uint64_t)g->index_heads * g->hidden, &ly->index_weights);
		if ( g->index_kpool > 1u )
		{
			uint64_t dd = (uint64_t)g->index_dim * g->index_dim;
			StageAddBf16(t, "index_tok_norm", g->index_dim, &ly->index_tok_norm);
			StageAddF32(t, "index_k_val", dd, &ly->index_k_val);
			StageAddF32(t, "index_k_gate", dd, &ly->index_k_gate);
			StageAddF32(t, "index_ape", (uint64_t)g->index_kpool * g->index_dim, &ly->index_ape);
		}
		else
			StageAddF32(t, "index_k_bias", g->index_dim, &ly->index_k_bias);
	}
	return SPARK_STATUS_OK;
}
static inline SparkStatus HyLayerEngramTensors(
	HyState *s, CudaStageTensors *t, uint32_t idx, HyLayer *ly, int32_t eslot)
{
	STG_OK(HyLayerIdxTensors(s, t, idx, ly));
	if ( eslot < 0 ) return SPARK_STATUS_OK;
	const HyConfig *g = HyCfg(s);
	uint64_t erows = s->engram_table_rows[eslot], res = HyResidual(g);
	uint32_t th = HyEngramTotalHeads(g), lh = HyEngramLocalHeads(g), ew = HyEngramWidth(g);
	char ename[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	SparkNamedPackEntry ee;
	snprintf(ename, sizeof(ename), "layers.%u.engram_table", idx);
	if ( SparkNamedPackEntryLoad(&s->pack.pack, ename, &ee) == SPARK_STATUS_OK && !strcmp(ee.kind, "bf16") )
	{
		ly->engram_table_codec = HY_CODEC_BF16;
		ly->engram_table_scale = 0;
		StageAddBf16(t, "engram_table", erows * g->engram_head_dim, &ly->engram_table);
	}
	else
	{
		ly->engram_table_codec = HY_CODEC_FP8_BLOCK128;
		CudaStageTensorsAdd(t, "engram_table", "fp8", erows * g->engram_head_dim, &ly->engram_table, 0u);
		StageAddF32(t, "engram_table_scale", erows, &ly->engram_table_scale);
	}
	StageAddI64(t, "engram_mult", 3u, &ly->engram_mult);
	StageAddI64(t, "engram_primes", th, &ly->engram_primes);
	StageAddI64(t, "engram_offsets", th, &ly->engram_offsets);
	const StageNamedSpan bf[] = {
		{ "engram_head_norms", (uint64_t)lh * g->engram_head_dim, &ly->engram_head_norms },
		{ "engram_kv_w", (uint64_t)(g->streams + 1u) * g->hidden * ew, &ly->engram_kv_w },
		{ "engram_kv_b", (uint64_t)(g->streams + 1u) * g->hidden, &ly->engram_kv_b },
		{ "engram_norm_k", res, &ly->engram_norm_k },
		{ "engram_norm_q", res, &ly->engram_norm_q },
		{ "engram_pre_gamma", g->hidden, &ly->engram_pre_gamma },
		{ "engram_hc_scales", res, &ly->engram_hc_scales }
	};
	StageAddBf16Table(t, bf, 7u);
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyLayerAttnTensors(HyState *s, CudaStageTensors *t, uint32_t idx, HyLayer *ly)
{
	const HyConfig *g = HyCfg(s);
	uint32_t rh = HyLayerRankHeads(g, idx), res = HyResidual(g);
	const StageNamedSpan hc_f32[] = {
		{ "attn_hc_fn", (uint64_t)2u * g->streams * res, &ly->attn_hc_fn },
		{ "attn_hc_base", 2u * g->streams, &ly->attn_hc_base },
		{ "attn_hc_scale", 2u, &ly->attn_hc_scale },
		{ "mlp_hc_fn", (uint64_t)2u * g->streams * res, &ly->mlp_hc_fn },
		{ "mlp_hc_base", 2u * g->streams, &ly->mlp_hc_base },
		{ "mlp_hc_scale", 2u, &ly->mlp_hc_scale },
		{ "sinks", HyLayerHeads(g, idx), &ly->sinks }
	};
	const StageNamedSpan base_bf[] = {
		{ "input_norm", g->hidden, &ly->input_norm },
		{ "post_norm", g->hidden, &ly->post_norm },
		{ "q_norm", g->q_lora, &ly->q_norm },
		{ "kv_norm", g->latent, &ly->kv_norm },
		{ "uk", (uint64_t)rh * g->latent * g->nope, &ly->uk },
		{ "uv", (uint64_t)rh * g->value_dim * g->latent, &ly->uv }
	};
	StageAddF32Table(t, hc_f32, 7u);
	StageAddBf16Table(t, base_bf, 6u);
	if ( g->sandwich_norm )
	{
		StageAddBf16(t, "attn_post_norm", g->hidden, &ly->attn_post_norm);
		StageAddBf16(t, "mlp_post_norm", g->hidden, &ly->mlp_post_norm);
	}
	const HyScaledSpec sc[] = {
		{ &ly->q_a, g->q_lora, g->hidden, "q_a" },
		{ &ly->q_b, (uint64_t)rh * HyQkDim(g), g->q_lora, "q_b" },
		{ &ly->kv_a, HySlot(g), g->hidden, "kv_a" },
		{ &ly->gate, (uint64_t)rh * g->value_dim, g->hidden, "gate" },
		{ &ly->out, g->hidden, rh * g->value_dim, "out" }
	};
	STG_OK(HyAddScaledBatch(s, t, idx, sc, 5u));
	return SPARK_STATUS_OK;
}

static inline SparkStatus HyLayerTensors(void *model, uint32_t idx, CudaStageTensors *t)
{
	HyState *s = (HyState *)model;
	const HyConfig *g = HyCfg(s);
	HyLayer *ly = &s->layers[idx];
	STG_OK(HyLayerAttnTensors(s, t, idx, ly));
	if ( idx < g->dense_layers )
	{
		const HyScaledSpec dsc[] = {
			{ &ly->ffn_gate_up, 2u * (uint64_t)s->ffn_rows, g->hidden, "ffn_gate_up" },
			{ &ly->ffn_down, g->hidden, s->ffn_rows, "ffn_down" }
		};
		STG_OK(HyAddScaledBatch(s, t, idx, dsc, 2u));
	}
	else
	{
		uint32_t mh = HyMoeHidden(g);
		StageAddBf16(t, "router", (uint64_t)g->experts * g->hidden, &ly->router);
		StageAddF32(t, "router_bias", g->experts, &ly->router_bias);
		if ( g->moe_hidden )
		{
			StageAddBf16(t, "moe_down_proj", (uint64_t)mh * g->hidden, &ly->moe_down_proj);
			StageAddBf16(t, "moe_up_proj", (uint64_t)g->hidden * mh, &ly->moe_up_proj);
		}
		const HyScaledSpec msc[] = {
			{ &ly->moe_w1, (uint64_t)g->local_experts * g->moe_inter, mh, "moe_w1" },
			{ &ly->moe_w3, (uint64_t)g->local_experts * g->moe_inter, mh, "moe_w3" },
			{ &ly->moe_w2, (uint64_t)g->local_experts * mh, g->moe_inter, "moe_w2" },
			{ &ly->shared_gate_up, 2u * (uint64_t)s->shared_rows, g->hidden, "shared_gate_up" },
			{ &ly->shared_down, g->hidden, s->shared_rows, "shared_down" }
		};
		STG_OK(HyAddScaledBatch(s, t, idx, msc, 5u));
	}
	int32_t eslot = HyEngramSlot(g, idx);
	return HyLayerEngramTensors(s, t, idx, ly, eslot);
}
