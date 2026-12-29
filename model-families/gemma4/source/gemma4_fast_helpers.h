#pragma once

typedef struct GemmaPrepDesc
{
	const uint16_t *gathered;
	const float *q_norm, *k_norm;
	const uint32_t *pos, *spos, *seq;
	const float *inv_freq;
	uint16_t *query;
	uint32_t heads, kvh, local_v, rope_w, rot_pairs;
	float eps, q_mul, rope_scale;
	uint32_t flags, pad;
} GemmaPrepDesc;

static inline GemmaPrepDesc GemmaPrepFill(
	const GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step, uint32_t meta)
{
	const GemmaConfig *c = GemmaCfg(s);
	bool full = (meta & 1u) != 0u, qkw = c->qk_norm_weighted != 0u;
	const float *inv = s->full_inv_freq + (c->full_dim / 2u);
	uint32_t h = c->sliding_heads, kvh = c->sliding_kv_heads, fs = GemmaSlidingFused(c), rw = c->sliding_dim, rp = 0u;
	float rs = 1.0f;
	if ( full )
	{
		inv = s->full_inv_freq;
		h = c->full_heads;
		kvh = c->full_kv_heads;
		fs = GemmaFullFused(c);
		rw = GemmaFullRopeWidth(c);
		rp = c->full_rope_pairs;
		rs = c->full_rope_scale;
	}
	return (GemmaPrepDesc){
		s->attn_gathered, qkw ? l->q_norm : 0, qkw ? l->k_norm : 0,
		step->positions, step->tree ? step->slots : step->positions, step->sequence_of_row,
		inv, s->query, h, kvh, fs >> 3u, rw, rp, c->norm_epsilon, c->query_multiply, rs, meta >> 1u, 0u
	};
}

static inline int32_t GemmaPrepDirect(
	const GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step, uint32_t meta, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	bool full = (meta & 1u) != 0u;
	uint32_t hd = full ? c->full_dim : c->sliding_dim;
	if ( GemmaBaseC(s)->tp_degree != 1u || step->rows != 1u ) return -1;
	if ( hd != 128u && hd != 256u && hd != 512u ) return -1;
	static const uint32_t kId[3] = { GEMMA4SKL2_g4_prep_d128, GEMMA4SKL2_g4_prep_d256, GEMMA4SKL2_g4_prep_d512 };
	const LmKvShardView *view = full ? &s->full_views[l->kv_index] : &s->sliding_views[l->kv_index];
	GemmaPrepDesc d = GemmaPrepFill(s, l, step, meta);
	SparkGpuArg ga[2] = { SGB(view, 56u, 8u), SGB(&d, 104u, 8u) };
	return Gemma4Skl2LaunchArgs(kId[GemmaHdIdx(hd)], SLA1(d.heads + 2u * d.kvh, 32u, st, ga, 2u))
		== SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline uint32_t GemmaAttnSplits(uint32_t ctx, uint32_t win, uint32_t heads, uint32_t hd, uint64_t cap)
{
	uint32_t eff = (win && (!ctx || win < ctx)) ? win : ctx;
	if ( eff <= 256u || !heads ) return 1u;
	uint32_t sp = eff >> 7u;
	if ( sp > 32u ) sp = 32u;
	if ( heads * sp > 340u ) sp = 340u / heads;
	uint64_t max_sp = cap / ((uint64_t)heads * (hd + 4u));
	if ( (uint64_t)sp > max_sp ) sp = (uint32_t)max_sp;
	return sp > 1u ? sp : 1u;
}

static inline int32_t GemmaAttnSplitLaunch(
	const GemmaState *s, const SparkGpuArg *ga, uint32_t hd, uint32_t meta, SparkGpuStream st)
{
	static const uint32_t kSk[3] = { GEMMA4SKL2_g4_ask_128, GEMMA4SKL2_g4_ask_256, GEMMA4SKL2_g4_ask_512 };
	static const uint32_t kRd[3] = { GEMMA4SKL2_g4_ared_128, GEMMA4SKL2_g4_ared_256, GEMMA4SKL2_g4_ared_512 };
	uint32_t heads = meta & 0xFFFFu, splits = meta >> 16u, hi = GemmaHdIdx(hd);
	if ( Gemma4Skl2LaunchArgs(kSk[hi], SLA2(heads, splits, 256u, st, ga, 2u)) != SPARK_GPU_SUCCESS ) return 0;
	SparkGpuArg ra[4] = { SGP(s->send), SGP(s->merged), SGU(heads), SGU(splits) };
	return Gemma4Skl2LaunchArgs(kRd[hi], SLA1(heads, 32u, st, ra, 4u)) == SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline int32_t GemmaAttnDirect(
	const GemmaState *s, const SparkStageRunnerStep *step, const LmKvShardView *view, uint32_t meta, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	bool full = (meta & 1u) != 0u;
	uint32_t win = meta >> 1u, hd = full ? c->full_dim : c->sliding_dim,
		heads = full ? c->full_heads : c->sliding_heads, kvh = full ? c->full_kv_heads : c->sliding_kv_heads;
	if ( GemmaBaseC(s)->tp_degree != 1u || step->rows != 1u || step->tree ) return -1;
	if ( c->page_slots != 64u || (heads % kvh) != 0u ) return -1;
	if ( hd != 128u && hd != 256u && hd != 512u ) return -1;
	uint32_t splits = GemmaAttnSplits(step->context, win, heads, hd, s->record_stride);
	struct
	{
		const uint16_t *query;
		const uint32_t *seq_of_row, *ctx_len, *row_pos;
		void *dst;
		uint32_t heads, kvh, group, window;
		float attn_scale;
		uint32_t splits;
	} d = {
		s->query, step->sequence_of_row, step->context_length, step->positions,
		splits > 1u ? (void *)s->send : (void *)s->merged, heads, kvh, heads / kvh, win, c->attention_scale, splits
	};
	SparkGpuArg ga[2] = { SGB(view, 56u, 8u), SGB(&d, 64u, 8u) };
	if ( splits > 1u ) return GemmaAttnSplitLaunch(s, ga, hd, heads | (splits << 16u), st);
	static const uint32_t kId[3] = { GEMMA4SKL2_g4_attn_d128, GEMMA4SKL2_g4_attn_d256, GEMMA4SKL2_g4_attn_d512 };
	return Gemma4Skl2LaunchArgs(kId[GemmaHdIdx(hd)], SLA1(heads, 256u, st, ga, 2u)) == SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline SparkStatus GemmaAttnShard(
	const GemmaState *s, const SparkStageRunnerStep *step, const LmKvShardView *view, uint32_t meta, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	bool full = (meta & 1u) != 0u;
	uint32_t win = meta >> 1u, hd = full ? c->full_dim : c->sliding_dim,
		heads = full ? c->full_heads : c->sliding_heads, kvh = full ? c->full_kv_heads : c->sliding_kv_heads,
		deg = GemmaBaseC(s)->tp_degree, rows = step->rows, grp = heads / kvh,
		fid = (heads % kvh == 0u) ? GemmaGqaDecodeId(hd, grp) : GEMMA4SKL2_COUNT;
	bool row_ok = rows >= 16u && rows <= 64u && rows * kvh >= 64u;
	if ( fid != GEMMA4SKL2_COUNT && step->commit && !step->tree && row_ok )
	{
		SparkGpuArg da[14] = {
			SGB(view, 56u, 8u), SGP(s->query), SGP(step->sequence_of_row), SGP(step->context_length),
			SGP(step->positions), SGF(c->attention_scale), SGP(s->send), SparkGpuArgU64(s->record_stride),
			SGU(rows), SGU(win), SGU(kvh), SGU(heads),
			SGU(LmGqaShardWidth(heads, hd, deg)), SGU(LmGqaShardRecordFloats(heads, hd, deg))
		};
		STG_GPU(Gemma4Skl2LaunchArgs(fid, SLA2(rows, kvh, grp * 32u, st, da, 14u)));
		return SPARK_STATUS_OK;
	}
	uint32_t sb = 4u * kvh * hd;
	STG_GPU(LmGqaShardPartialLaunchC(
		c->page_slots, c->page_slots * sb, sb, kvh, hd, hd, LmKvShardToAnyView(*view), s->query, heads,
		step->sequence_of_row, step->context_length, step->positions, c->attention_scale, s->send,
		s->record_stride, rows, st, 0, 0u, 1u, win,
		step->tree ? step->fork_positions : 0, step->tree ? step->slot_offsets : 0));
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaAttnDecode(
	const GemmaState *s, const SparkStageRunnerStep *step, const LmKvShardView *view, uint32_t meta, SparkGpuStream st)
{
	int32_t tp1 = GemmaAttnDirect(s, step, view, meta, st);
	if ( tp1 > 0 ) return SPARK_STATUS_OK;
	STG_REQ(tp1 != 0, SPARK_STATUS_INTERNAL_ERROR);
	STG_OK(GemmaAttnShard(s, step, view, meta, st));
	const CudaStageState *base = GemmaBaseC(s);
	const GemmaConfig *c = GemmaCfg(s);
	bool full = (meta & 1u) != 0u;
	uint32_t hd = full ? c->full_dim : c->sliding_dim, heads = full ? c->full_heads : c->sliding_heads,
		units = (uint32_t)((s->record_stride * 4u) / ((uint64_t)c->hidden * 2u));
	STG_OK(CudaStageRound(base, st, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, units, 0u, s->send, s->received));
	STG_GPU(LmGqaShardMergeLaunchC(
		hd, s->received, s->record_stride, base->tp_degree, heads, base->tp_rank, s->merged, step->rows, st, 0));
	return SPARK_STATUS_OK;
}

static inline int32_t GmFfnQuantRow(
	const GemmaState *s, const GemmaLayer *l, uint32_t act_mode, bool fp8, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	uint32_t ffn = l->ffn_rows;
	struct
	{
		const void *w, *sc, *gs;
		const uint16_t *act;
		uint16_t *out;
		uint32_t k_dim, ffn, act_mode;
		float limit;
		uint32_t pad[2];
	} d = {
		l->gate_up, fp8 ? l->gu_s : (const uint8_t *)l->gu_s + 4u, fp8 ? 0 : l->gu_s,
		s->normed, s->intermediate, c->hidden, ffn, act_mode,
		act_mode == 2u ? l->swiglu_limit : (float)INFINITY, { 0u, 0u }
	};
	SparkGpuArg ga[1] = { SGB(&d, 64u, 8u) };
	bool sk4 = ffn <= 4096u && (c->hidden >> (fp8 ? 4u : 5u)) >= 64u;
	static const uint32_t kId[4] = {
		GEMMA4SKL2_g4_ffn_nvfp, GEMMA4SKL2_g4_ffn_nv_sk, GEMMA4SKL2_g4_ffn_fp8, GEMMA4SKL2_g4_ffn_fp_sk
	};
	uint32_t gx = sk4 ? ((ffn + 1u) >> 1u) : ((ffn + 7u) >> 3u);
	return Gemma4Skl2LaunchArgs(kId[(fp8 ? 2u : 0u) + (uint32_t)(sk4)], SLA1(gx, 256u, st, ga, 1u))
		== SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline bool GmFfnMmaAligned(const GemmaState *s, const GemmaLayer *l)
{
	if ( (l->ffn_rows & 1u) != 0u || !l->gu_s ) return false;
	if ( (((uintptr_t)l->gate_up | (uintptr_t)s->normed) & 15u) != 0u ) return false;
	return (((uintptr_t)l->gu_s | (uintptr_t)s->intermediate) & 3u) == 0u;
}

static inline int32_t GemmaFfnNvfpMma(
	const GemmaState *s, const GemmaLayer *l, uint32_t rows, uint32_t act_mode, SparkGpuStream st)
{
	if ( !GmFfnMmaAligned(s, l) ) return -1;
	const GemmaConfig *c = GemmaCfg(s);
	uint32_t ffn = l->ffn_rows;
	const uint8_t *w = (const uint8_t *)l->gate_up, *sc = (const uint8_t *)l->gu_s + 4u;
	uint64_t w_off = (uint64_t)ffn * (c->hidden >> 1u), s_off = (uint64_t)ffn * (c->hidden >> 4u);
	LmWeightPrefetchNote(st, w, w_off * 2u);
	StageDenseGuNvfpBlob d = {
		w, w + w_off, sc, sc + s_off, l->gu_s, l->gu_s, s->normed, 0, 0, 0, s->intermediate,
		rows, c->hidden, ffn, 1u, act_mode, act_mode == 2u ? l->swiglu_limit : (float)INFINITY
	};
	SparkGpuArg ga[1] = { SGB(&d, 112u, 8u) };
	return Gemma4Skl2LaunchArgs(GEMMA4SKL2_dense_gu_nvfp, SLA2((ffn + 63u) >> 6u, (rows + 63u) >> 6u, 256u, st, ga, 1u))
		== SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline int32_t GemmaFfnFp8Mma(
	const GemmaState *s, const GemmaLayer *l, uint32_t rows, uint32_t act_mode, SparkGpuStream st)
{
	if ( !GmFfnMmaAligned(s, l) ) return -1;
	const GemmaConfig *c = GemmaCfg(s);
	uint32_t ffn = l->ffn_rows;
	LmWeightPrefetchNote(st, l->gate_up, (uint64_t)2u * ffn * c->hidden);
	StageFp8GuMmaBlob d = {
		l->gate_up, l->gu_s, s->normed, s->intermediate, rows, c->hidden, ffn,
		act_mode, act_mode == 2u ? l->swiglu_limit : (float)INFINITY, 0u
	};
	SparkGpuArg ga[1] = { SGB(&d, 56u, 8u) };
	return Gemma4Skl2LaunchArgs(
		GEMMA4SKL2_g4_fp8_gu_mma, (rows + 31u) >> 5u, (ffn + 63u) >> 6u, 1u, 256u, 1u, 49152u, st, ga, 1u)
		== SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline int32_t GemmaFfnDecode(
	const GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step, uint32_t act_mode, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	bool nv4 = s->linear_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1, fp8 = s->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3;
	if ( step->rows >= 16u )
	{
		if ( nv4 && (c->hidden & 63u) == 0u ) return GemmaFfnNvfpMma(s, l, step->rows, act_mode, st);
		if ( fp8 && (c->hidden & 127u) == 0u ) return GemmaFfnFp8Mma(s, l, step->rows, act_mode, st);
		return -1;
	}
	if ( step->rows != 1u || CudaStagePrefillWave(step) ) return -1;
	if ( nv4 && (c->hidden & 31u) == 0u ) return GmFfnQuantRow(s, l, act_mode, false, st);
	if ( fp8 && (c->hidden & 127u) == 0u ) return GmFfnQuantRow(s, l, act_mode, true, st);
	return -1;
}

static inline int32_t GemmaRouteTopk(
	const GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step, uint32_t sig, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	if ( !sig && c->experts <= 128u )
	{
		struct
		{
			const uint16_t *logits;
			const float *aux_f32;
			uint32_t *fault, *out_exp;
			float *out_wt;
			uint32_t experts, top_k, expert_first, local_experts, pad[2];
		} rd = {
			s->router_logits, l->expert_scale, step->route_fault, s->route_expert, s->route_weight,
			c->experts, c->top_k, s->expert_first, c->local_experts, { 0u, 0u }
		};
		SparkGpuArg ra[1] = { SGB(&rd, 64u, 8u) };
		return Gemma4Skl2LaunchArgs(GEMMA4SKL2_g4_route_b1, SLA1(1u, 32u, st, ra, 1u))
			== SPARK_GPU_SUCCESS ? 1 : 0;
	}
	bool f32_in = sig && c->router_float;
	SparkGpuArg a[12] = {
		SGP(f32_in ? (const void *)s->router_probs : (const void *)s->router_logits),
		SGP(sig ? l->expert_bias : l->expert_scale), SGU(1u), SGU(c->experts), SGU(c->top_k),
		SGU(s->expert_first), SGU(c->local_experts), SGF(c->routed_scale), SGU(f32_in ? 0u : 1u),
		SGP(step->route_fault), SGP(s->route_expert), SGP(s->route_weight)
	};
	uint32_t kid = sig
		? GEMMA4SKL2_g4_moe_sigmoid_topk_local_256 : GEMMA4SKL2_g4_moe_softmax_topk_local_256;
	return Gemma4Skl2LaunchArgs(kid, SLA1(1u, 256u, st, a, 12u)) == SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline int32_t GemmaExpertUp(const GemmaState *s, const GemmaLayer *l, uint32_t sig, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	uint64_t gs_off = (uint64_t)c->local_experts * 4u;
	struct
	{
		const void *w1, *w3, *s1, *s3, *gs1, *gs3;
		const uint32_t *re;
		const uint16_t *act;
		const float *rw;
		uint16_t *out;
		uint32_t k_dim, n_dim, loc_e, is_gelu;
		float limit;
		uint32_t pad;
	} d1 = {
		l->moe_w1, l->moe_w3, (const uint8_t *)l->w1_s + gs_off, (const uint8_t *)l->w3_s + gs_off,
		l->w1_s, l->w3_s, s->route_expert, sig ? s->normed : s->moe_normed, s->route_weight,
		s->expert_act, c->hidden, c->moe_inter, c->local_experts, !sig, l->swiglu_limit, 0u
	};
	SparkGpuArg ga[1] = { SGB(&d1, 104u, 8u) };
	return Gemma4Skl2LaunchArgs(GEMMA4SKL2_moe_up_nvfp, SLA2((c->moe_inter + 7u) >> 3u, c->top_k, 256u, st, ga, 1u))
		== SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline int32_t GemmaExpertDecode(
	const GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step, uint32_t sig, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	if ( s->expert_codec != SPARK_WEIGHT_CODEC_NVFP4_E2M1 || step->rows != 1u || CudaStagePrefillWave(step) ) return -1;
	if ( c->top_k > 16u || ((c->hidden | c->moe_inter) & 31u) != 0u ) return -1;
	if ( GemmaRouteTopk(s, l, step, sig, st) == 0 || GemmaExpertUp(s, l, sig, st) == 0 ) return 0;
	struct
	{
		const void *w2, *s2, *gs2;
		const uint16_t *act;
		const uint32_t *re;
		const float *rw;
		const uint16_t *sh;
		uint16_t *out;
		uint32_t top_k, loc_e, inter, hid, flags, pad;
	} d2 = {
		l->moe_w2, (const uint8_t *)l->w2_s + (uint64_t)c->local_experts * 4u, l->w2_s, s->expert_act,
		s->route_expert, s->route_weight, sig ? s->partial : 0, s->partial + c->hidden,
		c->top_k, c->local_experts, c->moe_inter, c->hidden, !!sig, 0u
	};
	SparkGpuArg ga[1] = { SGB(&d2, 88u, 8u) };
	return Gemma4Skl2LaunchArgs(GEMMA4SKL2_moe_dn_nvfp, SLA1(c->hidden, 256u, st, ga, 1u)) == SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline int32_t GemmaMoeNvfpPrefillUp(
	const GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step, uint32_t mflags, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	uint32_t routes = step->rows * c->top_k;
	const uint16_t *act = (mflags & 2u) != 0u ? s->normed : s->moe_normed;
	if ( s->expert_codec != SPARK_WEIGHT_CODEC_NVFP4_E2M1 || !step->commit ) return -1;
	if ( routes <= LM_SKINNY_GROUPED_MAX_MEAN_ROWS * c->local_experts ) return -1;
	if ( (c->hidden & 63u) != 0u || (c->moe_inter & 1u) != 0u || !c->moe_inter ) return -1;
	if ( (((uintptr_t)l->moe_w1 | (uintptr_t)l->moe_w3 | (uintptr_t)act | (uintptr_t)s->expert_act) & 15u) != 0u )
		return -1;
	uint64_t gs_off = (uint64_t)c->local_experts * 4u;
	uint32_t slots = LmCellMmaRowSlots(routes, c->local_experts);
	StageDenseGuNvfpBlob d = {
		l->moe_w1, l->moe_w3, (const uint8_t *)l->w1_s + gs_off, (const uint8_t *)l->w3_s + gs_off,
		l->w1_s, l->w3_s, act, s->packed_weight, s->group_row_offset, s->route_source_token,
		s->expert_act, c->local_experts, c->hidden, c->moe_inter, slots, mflags & 1u, l->swiglu_limit
	};
	SparkGpuArg ga[1] = { SGB(&d, 112u, 8u) };
	return Gemma4Skl2LaunchArgs(
		GEMMA4SKL2_moe_gu_nvfp, (c->moe_inter + 63u) >> 6u, c->local_experts, slots, 256u, 1u, 0u, st, ga, 1u)
		== SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline SparkStatus GemmaMoeUpFallback(
	const GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step, uint32_t mflags, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	uint32_t routes = step->rows * c->top_k;
	const uint16_t *act = (mflags & 2u) != 0u ? s->normed : s->moe_normed;
	int32_t nv = GemmaMoeNvfpPrefillUp(s, l, step, mflags, st);
	if ( nv > 0 ) return SPARK_STATUS_OK;
	STG_REQ(nv != 0, SPARK_STATUS_INTERNAL_ERROR);
	LmLocalExpertRoutes er = StageExpertRoutes(s, step->rows, c->top_k, c->local_experts, step->multiprocessors);
	STG_LM(GemmaExpertProjection(s->expert_codec, &er, l->moe_w1, l->w1_s, act, s->expert_gate, 0u, c->hidden,
		c->moe_inter, step, st));
	STG_LM(GemmaExpertProjection(s->expert_codec, &er, l->moe_w3, l->w3_s, act, s->expert_up, 0u, c->hidden, c->moe_inter,
		step, st));
	STG_GPU(Gemma4Skl2_g4_moe_act_packed_256(
		S2D(LmVecBlocksC(c->moe_inter, GM_THREADS), routes, st), s->expert_gate, s->expert_up,
		s->packed_weight, s->group_row_offset, c->local_experts, s->expert_act, c->moe_inter, mflags & 1u, l->swiglu_limit));
	return SPARK_STATUS_OK;
}
