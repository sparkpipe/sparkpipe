#pragma once

typedef struct GemmaPrepDesc {
	const uint16_t *gathered;
	const float *q_norm;
	const float *k_norm;
	const uint32_t *pos;
	const uint32_t *spos;
	const uint32_t *seq;
	const float *inv_freq;
	uint16_t *query;
	uint32_t heads;
	uint32_t kvh;
	uint32_t local_v;
	uint32_t rope_w;
	uint32_t rot_pairs;
	float eps;
	float q_mul;
	float rope_scale;
	uint32_t flags;
	uint32_t pad;
} GemmaPrepDesc;

static inline GemmaPrepDesc GemmaPrepFill(
	const GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step, uint32_t meta)
{
	const GemmaConfig *c = GemmaCfg(s);
	GemmaPrepDesc d;
	memset(&d, 0, sizeof(d));
	d.gathered = s->attn_gathered;
	if ( c->qk_norm_weighted != 0u ) {
		d.q_norm = l->q_norm;
		d.k_norm = l->k_norm;
	}
	d.pos = step->positions;
	d.spos = step->tree != 0u ? step->slots : step->positions;
	d.seq = step->sequence_of_row;
	d.query = s->query;
	d.eps = c->norm_epsilon;
	d.q_mul = c->query_multiply;
	d.flags = meta >> 1u;
	if ( (meta & 1u) != 0u ) {
		d.inv_freq = s->full_inv_freq;
		d.heads = c->full_heads;
		d.kvh = c->full_kv_heads;
		d.local_v = GemmaFullFused(c) >> 3u;
		d.rope_w = GemmaFullRopeWidth(c);
		d.rot_pairs = c->full_rope_pairs;
		d.rope_scale = c->full_rope_scale;
	} else {
		d.inv_freq = s->full_inv_freq + (c->full_dim / 2u);
		d.heads = c->sliding_heads;
		d.kvh = c->sliding_kv_heads;
		d.local_v = GemmaSlidingFused(c) >> 3u;
		d.rope_w = c->sliding_dim;
		d.rope_scale = 1.0f;
	}
	return d;
}

static inline int32_t GemmaPrepDirect(
	const GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step,
	uint32_t meta, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	const uint32_t full = meta & 1u;
	const uint32_t hd = full != 0u ? c->full_dim : c->sliding_dim;
	if ( GemmaBaseC(s)->tp_degree != 1u || step->rows != 1u )
		return -1;
	if ( hd != 128u && hd != 256u && hd != 512u )
		return -1;
	const LmKvShardView *view = full != 0u ? &s->full_views[l->kv_index] : &s->sliding_views[l->kv_index];
	const uint32_t kid = hd == 128u ? (uint32_t)GEMMA4SKL2_g4_prep_d128
		: (hd == 256u ? (uint32_t)GEMMA4SKL2_g4_prep_d256 : (uint32_t)GEMMA4SKL2_g4_prep_d512);
	const GemmaPrepDesc d = GemmaPrepFill(s, l, step, meta);
	const SparkGpuArg ga[2] = { SparkGpuArgBuf(view, 56u, 8u), SparkGpuArgBuf(&d, 104u, 8u) };
	return Gemma4Skl2LaunchArgs(kid, d.heads + 2u * d.kvh, 1u, 1u, 32u, 1u, 0u, st, ga, 2u)
		== SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline uint32_t GemmaAttnSplits(
	uint32_t ctx, uint32_t win, uint32_t heads, uint32_t hd, uint64_t cap)
{
	uint32_t eff = ctx;
	if ( win != 0u && (eff == 0u || win < eff) )
		eff = win;
	if ( eff <= 256u || heads == 0u )
		return 1u;
	uint32_t sp = eff >> 7u;
	if ( sp > 32u )
		sp = 32u;
	if ( heads * sp > 340u )
		sp = 340u / heads;
	const uint64_t max_sp = cap / ((uint64_t)heads * (hd + 4u));
	if ( (uint64_t)sp > max_sp )
		sp = (uint32_t)max_sp;
	return sp > 1u ? sp : 1u;
}

static inline int32_t GemmaAttnSplitLaunch(
	const GemmaState *s, const SparkGpuArg *ga, uint32_t hd, uint32_t meta, SparkGpuStream st)
{
	const uint32_t heads = meta & 0xFFFFu;
	const uint32_t splits = meta >> 16u;
	const uint32_t sk_id = hd == 128u ? (uint32_t)GEMMA4SKL2_g4_ask_128
		: (hd == 256u ? (uint32_t)GEMMA4SKL2_g4_ask_256 : (uint32_t)GEMMA4SKL2_g4_ask_512);
	const uint32_t rd_id = hd == 128u ? (uint32_t)GEMMA4SKL2_g4_ared_128
		: (hd == 256u ? (uint32_t)GEMMA4SKL2_g4_ared_256 : (uint32_t)GEMMA4SKL2_g4_ared_512);
	if ( Gemma4Skl2LaunchArgs(sk_id, heads, splits, 1u, 256u, 1u, 0u, st, ga, 2u) != SPARK_GPU_SUCCESS )
		return 0;
	const SparkGpuArg ra[4] = {
		SparkGpuArgP(s->send), SparkGpuArgP(s->merged), SparkGpuArgU32(heads), SparkGpuArgU32(splits)
	};
	return Gemma4Skl2LaunchArgs(rd_id, heads, 1u, 1u, 32u, 1u, 0u, st, ra, 4u) == SPARK_GPU_SUCCESS
		? 1 : 0;
}

static inline int32_t GemmaAttnDirect(
	const GemmaState *s, const SparkStageRunnerStep *step,
	const LmKvShardView *view, uint32_t meta, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	const uint32_t full = meta & 1u;
	const uint32_t win = meta >> 1u;
	const uint32_t hd = full != 0u ? c->full_dim : c->sliding_dim;
	const uint32_t heads = full != 0u ? c->full_heads : c->sliding_heads;
	const uint32_t kvh = full != 0u ? c->full_kv_heads : c->sliding_kv_heads;
	if ( GemmaBaseC(s)->tp_degree != 1u || step->rows != 1u || step->tree != 0u )
		return -1;
	if ( c->page_slots != 64u || (heads % kvh) != 0u )
		return -1;
	if ( hd != 128u && hd != 256u && hd != 512u )
		return -1;
	const uint32_t splits = GemmaAttnSplits(step->context, win, heads, hd, s->record_stride);
	struct {
		const uint16_t *query;
		const uint32_t *seq_of_row;
		const uint32_t *ctx_len;
		const uint32_t *row_pos;
		void *dst;
		uint32_t heads;
		uint32_t kvh;
		uint32_t group;
		uint32_t window;
		float attn_scale;
		uint32_t splits;
	} d = {
		s->query, step->sequence_of_row, step->context_length, step->positions,
		splits > 1u ? (void *)s->send : (void *)s->merged, heads, kvh, heads / kvh,
		win, c->attention_scale, splits
	};
	const SparkGpuArg ga[2] = { SparkGpuArgBuf(view, 56u, 8u), SparkGpuArgBuf(&d, 64u, 8u) };
	if ( splits > 1u )
		return GemmaAttnSplitLaunch(s, ga, hd, heads | (splits << 16u), st);
	const uint32_t kid = hd == 128u ? (uint32_t)GEMMA4SKL2_g4_attn_d128
		: (hd == 256u ? (uint32_t)GEMMA4SKL2_g4_attn_d256 : (uint32_t)GEMMA4SKL2_g4_attn_d512);
	return Gemma4Skl2LaunchArgs(kid, heads, 1u, 1u, 256u, 1u, 0u, st, ga, 2u) == SPARK_GPU_SUCCESS
		? 1 : 0;
}

static inline SparkStatus GemmaAttnShard(
	const GemmaState *state, const SparkStageRunnerStep *step,
	const LmKvShardView *view, uint32_t meta, SparkGpuStream stream)
{
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t full = meta & 1u, window = meta >> 1u;
	const uint32_t hd = full != 0u ? c->full_dim : c->sliding_dim;
	const uint32_t heads = full != 0u ? c->full_heads : c->sliding_heads;
	const uint32_t kvh = full != 0u ? c->full_kv_heads : c->sliding_kv_heads;
	const uint32_t degree = GemmaBaseC(state)->tp_degree, rows = step->rows, group = heads / kvh;
	const uint32_t fast_id = (heads % kvh == 0u) ? GemmaGqaDecodeId(hd, group) : (uint32_t)GEMMA4SKL2_COUNT;
	const bool row_ok = rows >= 16u && rows <= 64u && rows * kvh >= 64u;
	const bool fast_ok = fast_id != (uint32_t)GEMMA4SKL2_COUNT && step->commit != 0u && step->tree == 0u;
	if ( fast_ok && row_ok )
	{
		const SparkGpuArg da[14] = {
			SparkGpuArgBuf(view, 56u, 8u), SparkGpuArgP(state->query),
			SparkGpuArgP(step->sequence_of_row), SparkGpuArgP(step->context_length),
			SparkGpuArgP(step->positions), SparkGpuArgF32(c->attention_scale),
			SparkGpuArgP(state->send), SparkGpuArgU64(state->record_stride), SparkGpuArgU32(rows),
			SparkGpuArgU32(window), SparkGpuArgU32(kvh), SparkGpuArgU32(heads),
			SparkGpuArgU32(LmGqaShardWidth(heads, hd, degree)),
			SparkGpuArgU32(LmGqaShardRecordFloats(heads, hd, degree))
		};
		return Gemma4Skl2LaunchArgs(fast_id, rows, kvh, 1u, group * 32u, 1u, 0u, stream, da, 14u)
			== SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	return LmGqaShardPartialLaunchC(c->page_slots,
		c->page_slots * 2u * kvh * hd * (uint32_t)sizeof(uint16_t),
		2u * kvh * hd * (uint32_t)sizeof(uint16_t), kvh, hd, hd,
		LmKvShardToAnyView(*view), state->query, heads, step->sequence_of_row,
		step->context_length, step->positions, c->attention_scale, state->send,
		state->record_stride, rows, stream, 0, 0u, 1u, window,
		step->tree ? step->fork_positions : 0, step->tree ? step->slot_offsets : 0) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus GemmaAttnDecode(
	const GemmaState *state, const SparkStageRunnerStep *step,
	const LmKvShardView *view, uint32_t meta, SparkGpuStream stream)
{
	const int32_t tp1 = GemmaAttnDirect(state, step, view, meta, stream);
	if ( tp1 > 0 )
		return SPARK_STATUS_OK;
	if ( tp1 == 0 )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus st = GemmaAttnShard(state, step, view, meta, stream);
	if ( st != SPARK_STATUS_OK )
		return st;
	const CudaStageState *base = GemmaBaseC(state);
	const GemmaConfig *c = GemmaCfg(state);
	const uint32_t full = meta & 1u;
	const uint32_t hd = full != 0u ? c->full_dim : c->sliding_dim;
	const uint32_t heads = full != 0u ? c->full_heads : c->sliding_heads;
	const uint64_t units = (state->record_stride * sizeof(float)) / ((uint64_t)c->hidden * sizeof(uint16_t));
	st = CudaStageRound(
		base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
		(uint32_t)units, 0u, state->send, state->received);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( LmGqaShardMergeLaunchC(hd, state->received, state->record_stride, base->tp_degree, heads,
		base->tp_rank, state->merged, step->rows, stream, 0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline int32_t GemmaFfnNvfp(
	const GemmaState *s, const GemmaLayer *l, uint32_t act_mode, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	const uint32_t ffn = l->ffn_rows;
	const uint8_t *sc = (const uint8_t *)l->gu_s + sizeof(float);
	struct {
		const void *w;
		const void *sc;
		const void *gs;
		const uint16_t *act;
		uint16_t *out;
		uint32_t k_dim;
		uint32_t ffn;
		uint32_t act_mode;
		float limit;
		uint32_t pad[2];
	} d = {
		l->gate_up, sc, l->gu_s, s->normed, s->intermediate,
		c->hidden, ffn, act_mode,
		act_mode == 2u ? l->swiglu_limit : (float)INFINITY, { 0u, 0u }
	};
	const SparkGpuArg ga[1] = { SparkGpuArgBuf(&d, 64u, 8u) };
	const bool sk4 = ffn <= 4096u && (c->hidden >> 5u) >= 64u;
	const uint32_t kid = sk4 ? (uint32_t)GEMMA4SKL2_g4_ffn_nv_sk : (uint32_t)GEMMA4SKL2_g4_ffn_nvfp;
	const uint32_t gx = sk4 ? ((ffn + 1u) >> 1u) : ((ffn + 7u) >> 3u);
	return Gemma4Skl2LaunchArgs(kid, gx, 1u, 1u, 256u, 1u, 0u, st, ga, 1u)
		== SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline int32_t GemmaFfnFp8(
	const GemmaState *s, const GemmaLayer *l, uint32_t act_mode, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	const uint32_t ffn = l->ffn_rows;
	struct {
		const void *w;
		const void *sc;
		const void *gs;
		const uint16_t *act;
		uint16_t *out;
		uint32_t k_dim;
		uint32_t ffn;
		uint32_t act_mode;
		float limit;
		uint32_t pad[2];
	} d = {
		l->gate_up, l->gu_s, 0, s->normed, s->intermediate,
		c->hidden, ffn, act_mode,
		act_mode == 2u ? l->swiglu_limit : (float)INFINITY, { 0u, 0u }
	};
	const SparkGpuArg ga[1] = { SparkGpuArgBuf(&d, 64u, 8u) };
	const bool sk4 = ffn <= 4096u && (c->hidden >> 4u) >= 64u;
	const uint32_t kid = sk4 ? (uint32_t)GEMMA4SKL2_g4_ffn_fp_sk : (uint32_t)GEMMA4SKL2_g4_ffn_fp8;
	const uint32_t gx = sk4 ? ((ffn + 1u) >> 1u) : ((ffn + 7u) >> 3u);
	return Gemma4Skl2LaunchArgs(kid, gx, 1u, 1u, 256u, 1u, 0u, st, ga, 1u)
		== SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline int32_t GemmaFfnNvfpMma(
	const GemmaState *s, const GemmaLayer *l, uint32_t rows,
	uint32_t act_mode, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	const uint32_t ffn = l->ffn_rows;
	if ( (ffn & 1u) != 0u || l->gu_s == 0 )
		return -1;
	if ( (((uintptr_t)l->gate_up | (uintptr_t)s->normed) & 15u) != 0u )
		return -1;
	if ( (((uintptr_t)l->gu_s | (uintptr_t)s->intermediate) & 3u) != 0u )
		return -1;
	const uint8_t *w = (const uint8_t *)l->gate_up;
	const uint8_t *sc = (const uint8_t *)l->gu_s + sizeof(float);
	const uint64_t w_off = (uint64_t)ffn * (c->hidden >> 1u);
	const uint64_t s_off = (uint64_t)ffn * (c->hidden >> 4u);
	LmWeightPrefetchNote(st, w, w_off * 2u);
	struct {
		const void *w1;
		const void *w3;
		const void *sc1;
		const void *sc3;
		const void *gs1;
		const void *gs3;
		const void *act;
		const void *wt;
		const void *gro;
		const void *rsrc;
		void *out;
		uint32_t rows;
		uint32_t k_dim;
		uint32_t n_dim;
		uint32_t slots;
		uint32_t mode;
		float limit;
	} d = {
		w, w + w_off, sc, sc + s_off, l->gu_s, l->gu_s, s->normed,
		0, 0, 0, s->intermediate, rows, c->hidden, ffn, 1u, act_mode,
		act_mode == 2u ? l->swiglu_limit : (float)INFINITY
	};
	const SparkGpuArg ga[1] = { SparkGpuArgBuf(&d, 112u, 8u) };
	return Gemma4Skl2LaunchArgs(GEMMA4SKL2_dense_gu_nvfp,
		(ffn + 63u) >> 6u, (rows + 63u) >> 6u, 1u, 256u, 1u, 0u, st, ga, 1u)
		== SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline int32_t GemmaFfnFp8Mma(
	const GemmaState *s, const GemmaLayer *l, uint32_t rows,
	uint32_t act_mode, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	const uint32_t ffn = l->ffn_rows;
	if ( (ffn & 1u) != 0u || l->gu_s == 0 )
		return -1;
	if ( (((uintptr_t)l->gate_up | (uintptr_t)s->normed) & 15u) != 0u )
		return -1;
	if ( (((uintptr_t)l->gu_s | (uintptr_t)s->intermediate) & 3u) != 0u )
		return -1;
	LmWeightPrefetchNote(st, l->gate_up, (uint64_t)2u * ffn * c->hidden);
	struct {
		const void *weight;
		const void *scale;
		const uint16_t *act;
		uint16_t *out_inter;
		uint32_t rows;
		uint32_t k_dim;
		uint32_t ffn_rows;
		uint32_t act_mode;
		float limit;
		uint32_t pad;
	} d = {
		l->gate_up, l->gu_s, s->normed, s->intermediate, rows, c->hidden, ffn,
		act_mode, act_mode == 2u ? l->swiglu_limit : (float)INFINITY, 0u
	};
	const SparkGpuArg ga[1] = { SparkGpuArgBuf(&d, 56u, 8u) };
	return Gemma4Skl2LaunchArgs(GEMMA4SKL2_g4_fp8_gu_mma,
		(rows + 31u) >> 5u, (ffn + 63u) >> 6u, 1u, 256u, 1u, 49152u, st, ga, 1u)
		== SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline int32_t GemmaFfnDecode(
	const GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step,
	uint32_t act_mode, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	if ( step->rows >= 16u )
	{
		if ( s->linear_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 && (c->hidden & 63u) == 0u )
			return GemmaFfnNvfpMma(s, l, step->rows, act_mode, st);
		if ( s->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 && (c->hidden & 127u) == 0u )
			return GemmaFfnFp8Mma(s, l, step->rows, act_mode, st);
		return -1;
	}
	if ( step->rows != 1u || CudaStagePrefillWave(step) )
		return -1;
	if ( s->linear_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 && (c->hidden & 31u) == 0u )
		return GemmaFfnNvfp(s, l, act_mode, st);
	if ( s->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 && (c->hidden & 127u) == 0u )
		return GemmaFfnFp8(s, l, act_mode, st);
	return -1;
}

static inline int32_t GemmaRouteTopk(
	const GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step,
	uint32_t sigmoid, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	if ( sigmoid == 0u && c->experts <= 128u )
	{
		struct {
			const uint16_t *logits;
			const float *aux_f32;
			uint32_t *fault;
			uint32_t *out_exp;
			float *out_wt;
			uint32_t experts;
			uint32_t top_k;
			uint32_t expert_first;
			uint32_t local_experts;
			uint32_t pad[2];
		} rd = {
			s->router_logits, l->expert_scale, step->route_fault,
			s->route_expert, s->route_weight, c->experts, c->top_k,
			s->expert_first, c->local_experts, { 0u, 0u }
		};
		const SparkGpuArg ra[1] = { SparkGpuArgBuf(&rd, 64u, 8u) };
		return Gemma4Skl2LaunchArgs(
			GEMMA4SKL2_g4_route_b1, 1u, 1u, 1u, 32u, 1u, 0u, st, ra, 1u)
			== SPARK_GPU_SUCCESS ? 1 : 0;
	}
	const void *logits_ptr = (sigmoid != 0u && c->router_float != 0u)
		? (const void *)s->router_probs : (const void *)s->router_logits;
	const float *aux_f32 = sigmoid != 0u ? l->expert_bias : l->expert_scale;
	const uint32_t bf16_in = (sigmoid != 0u && c->router_float != 0u) ? 0u : 1u;
	const SparkGpuArg a[12] = {
		SparkGpuArgP(logits_ptr), SparkGpuArgP(aux_f32), SparkGpuArgU32(1u),
		SparkGpuArgU32(c->experts), SparkGpuArgU32(c->top_k),
		SparkGpuArgU32(s->expert_first), SparkGpuArgU32(c->local_experts),
		SparkGpuArgF32(c->routed_scale), SparkGpuArgU32(bf16_in),
		SparkGpuArgP(step->route_fault), SparkGpuArgP(s->route_expert),
		SparkGpuArgP(s->route_weight)
	};
	const uint32_t kid = sigmoid != 0u
		? (uint32_t)GEMMA4SKL2_g4_moe_sigmoid_topk_local_256
		: (uint32_t)GEMMA4SKL2_g4_moe_softmax_topk_local_256;
	return Gemma4Skl2LaunchArgs(kid, 1u, 1u, 1u, 256u, 1u, 0u, st, a, 12u)
		== SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline int32_t GemmaExpertUp(
	const GemmaState *s, const GemmaLayer *l, uint32_t sigmoid, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	const uint64_t gs_off = (uint64_t)c->local_experts * sizeof(float);
	const uint16_t *act_in = sigmoid != 0u ? s->normed : s->moe_normed;
	struct {
		const void *w1;
		const void *w3;
		const void *s1;
		const void *s3;
		const void *gs1;
		const void *gs3;
		const uint32_t *re;
		const uint16_t *act;
		const float *rw;
		uint16_t *out;
		uint32_t k_dim;
		uint32_t n_dim;
		uint32_t loc_e;
		uint32_t is_gelu;
		float limit;
		uint32_t pad;
	} d1 = {
		l->moe_w1, l->moe_w3, (const uint8_t *)l->w1_s + gs_off,
		(const uint8_t *)l->w3_s + gs_off, l->w1_s, l->w3_s,
		s->route_expert, act_in, s->route_weight, s->expert_act,
		c->hidden, c->moe_inter, c->local_experts, sigmoid == 0u ? 1u : 0u,
		l->swiglu_limit, 0u
	};
	const SparkGpuArg ga1[1] = { SparkGpuArgBuf(&d1, 104u, 8u) };
	return Gemma4Skl2LaunchArgs(
		GEMMA4SKL2_moe_up_nvfp, (c->moe_inter + 7u) >> 3u, c->top_k, 1u,
		256u, 1u, 0u, st, ga1, 1u) == SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline int32_t GemmaExpertDown(
	const GemmaState *s, const GemmaLayer *l, uint32_t sigmoid, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	const uint64_t gs_off = (uint64_t)c->local_experts * sizeof(float);
	struct {
		const void *w2;
		const void *s2;
		const void *gs2;
		const uint16_t *act;
		const uint32_t *re;
		const float *rw;
		const uint16_t *sh;
		uint16_t *out;
		uint32_t top_k;
		uint32_t loc_e;
		uint32_t inter;
		uint32_t hid;
		uint32_t flags;
		uint32_t pad;
	} d2 = {
		l->moe_w2, (const uint8_t *)l->w2_s + gs_off, l->w2_s, s->expert_act,
		s->route_expert, s->route_weight, sigmoid != 0u ? s->partial : 0,
		s->partial + c->hidden, c->top_k, c->local_experts, c->moe_inter,
		c->hidden, sigmoid != 0u ? 1u : 0u, 0u
	};
	const SparkGpuArg ga2[1] = { SparkGpuArgBuf(&d2, 88u, 8u) };
	return Gemma4Skl2LaunchArgs(
		GEMMA4SKL2_moe_dn_nvfp, c->hidden, 1u, 1u,
		256u, 1u, 0u, st, ga2, 1u) == SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline int32_t GemmaExpertDecode(
	const GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step,
	uint32_t sigmoid, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	if ( s->expert_codec != SPARK_WEIGHT_CODEC_NVFP4_E2M1 || step->rows != 1u || CudaStagePrefillWave(step) )
		return -1;
	if ( c->top_k > 16u || (c->hidden & 31u) != 0u || (c->moe_inter & 31u) != 0u )
		return -1;
	if ( GemmaRouteTopk(s, l, step, sigmoid, st) == 0 )
		return 0;
	if ( GemmaExpertUp(s, l, sigmoid, st) == 0 )
		return 0;
	return GemmaExpertDown(s, l, sigmoid, st);
}

static inline int32_t GemmaMoeNvfpPrefillUp(
	const GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step,
	uint32_t mode_flags, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	const uint32_t routes = step->rows * c->top_k;
	const uint16_t *act = (mode_flags & 2u) != 0u ? s->normed : s->moe_normed;
	if ( s->expert_codec != SPARK_WEIGHT_CODEC_NVFP4_E2M1 || step->commit == 0u )
		return -1;
	if ( routes <= LM_SKINNY_GROUPED_MAX_MEAN_ROWS * c->local_experts )
		return -1;
	if ( (c->hidden & 63u) != 0u || (c->moe_inter & 1u) != 0u || c->moe_inter == 0u )
		return -1;
	const uintptr_t al = (uintptr_t)l->moe_w1 | (uintptr_t)l->moe_w3
		| (uintptr_t)act | (uintptr_t)s->expert_act;
	if ( (al & 15u) != 0u )
		return -1;
	const uint64_t gs_off = (uint64_t)c->local_experts * sizeof(float);
	const uint32_t slots = LmCellMmaRowSlots(routes, c->local_experts);
	struct {
		const void *w1, *w3, *s1, *s3, *gs1, *gs3;
		const uint16_t *act;
		const float *pw;
		const uint32_t *gro, *rsrc;
		uint16_t *out;
		uint32_t groups, in_dim, out_dim, slots, act_mode;
		float limit;
	} d = {
		l->moe_w1, l->moe_w3, (const uint8_t *)l->w1_s + gs_off,
		(const uint8_t *)l->w3_s + gs_off, l->w1_s, l->w3_s,
		act, s->packed_weight, s->group_row_offset, s->route_source_token,
		s->expert_act, c->local_experts, c->hidden, c->moe_inter,
		slots, mode_flags & 1u, l->swiglu_limit
	};
	const SparkGpuArg ga[1] = { SparkGpuArgBuf(&d, 112u, 8u) };
	return Gemma4Skl2LaunchArgs(
		GEMMA4SKL2_moe_gu_nvfp, (c->moe_inter + 63u) >> 6u, c->local_experts, slots,
		256u, 1u, 0u, st, ga, 1u) == SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline SparkStatus GemmaMoeUpFallback(
	const GemmaState *s, const GemmaLayer *l, const SparkStageRunnerStep *step,
	uint32_t mode_flags, SparkGpuStream st)
{
	const GemmaConfig *c = GemmaCfg(s);
	const uint32_t routes = step->rows * c->top_k;
	const uint16_t *act = (mode_flags & 2u) != 0u ? s->normed : s->moe_normed;
	const int32_t nv = GemmaMoeNvfpPrefillUp(s, l, step, mode_flags, st);
	if ( nv > 0 ) return SPARK_STATUS_OK;
	if ( nv == 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const LmLocalExpertRoutes er = {
		s->group_row_offset, s->route_source_token, s->tile_prefix_up,
		s->tile_prefix_down, step->rows, routes, c->top_k, c->local_experts,
		step->multiprocessors
	};
	const int32_t e1 = GemmaExpertProjection(
		s->expert_codec, &er, l->moe_w1, l->w1_s, act,
		s->expert_gate, 0u, c->hidden, c->moe_inter, step, st);
	const int32_t e3 = e1 == LM_LAUNCH_OK ? GemmaExpertProjection(
		s->expert_codec, &er, l->moe_w3, l->w3_s, act,
		s->expert_up, 0u, c->hidden, c->moe_inter, step, st) : e1;
	if ( e3 != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint32_t blk = LmVecBlocksC(c->moe_inter, GM_THREADS);
	if ( Gemma4Skl2_g4_moe_act_packed_256(
			blk, routes, 1u, 0u, 1u, st, s->expert_gate, s->expert_up,
			s->packed_weight, s->group_row_offset, c->local_experts,
			s->expert_act, c->moe_inter, mode_flags & 1u,
			l->swiglu_limit) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}
