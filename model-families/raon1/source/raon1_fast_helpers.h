#pragma once

static inline SparkStatus RaonXNormMulti(
	const Raon1State *s, const LmSkinnyDenseTarget *t,
	uint32_t cnt, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const uint32_t rows = step->rows;
	const uint32_t K = s->cfg.hidden;
	if ( rows <= 16u && !CudaStagePrefillWave(step) )
	{
		const int32_t st = LmSkinnyDenseMultiC(
			LM_FMT_BF16, t, cnt, s->x_norm, rows, K, stream, 0u, 0u, cnt, 0, 0, 0, 0u);
		return st == LM_LAUNCH_OK ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	for ( uint32_t i = 0u; i < cnt; ++i )
	{
		if ( Raon1Linear((const uint16_t *)t[i].weight, s->x_norm, t[i].output_bf16,
				rows, K, t[i].output_dimension, step, stream) != SPARK_STATUS_OK )
			return SPARK_STATUS_INTERNAL_ERROR;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1RdaProj(
	Raon1State *s, const Raon1Layer *L,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const Raon1Config *c = &s->cfg;
	const uint32_t rows = step->rows;
	const uint32_t lh = c->local_rda_heads;
	const uint32_t proj = lh * 128u;
	const uint32_t ch = 3u * proj;
	const LmSkinnyDenseTarget rda_t[4] = {
		{ L->rda_qkv, s->qkv_raw, 0, ch, ch, 0u, LmScaleTensorNone() },
		{ L->rda_fa, s->f_lat, 0, 128u, 128u, 0u, LmScaleTensorNone() },
		{ L->rda_bw, s->bw_raw, 0, 2u * lh, 2u * lh, 0u, LmScaleTensorNone() },
		{ L->rda_g, s->rda_g, 0, proj, proj, 0u, LmScaleTensorNone() },
	};
	if ( RaonXNormMulti(s, rda_t, 4u, step, stream) != SPARK_STATUS_OK ||
		Raon1Linear(L->rda_fb, s->f_lat, s->decay_raw, rows, 128u, proj, step, stream) != SPARK_STATUS_OK )
		return SPARK_STATUS_INTERNAL_ERROR;
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1MlaProj(
	Raon1State *s, const Raon1Layer *L,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const Raon1Config *c = &s->cfg;
	const uint32_t lh = c->local_mla_heads;
	const LmSkinnyDenseTarget mla_t[3] = {
		{ L->mla_qa, s->q_lat, 0, c->q_lora, c->q_lora, 0u, LmScaleTensorNone() },
		{ L->mla_kva, s->kv_full, 0, R1_KV_SLOT, R1_KV_SLOT, 0u, LmScaleTensorNone() },
		{ L->mla_g, s->mla_g, 0, lh * 128u, lh * 128u, 0u, LmScaleTensorNone() },
	};
	return RaonXNormMulti(s, mla_t, 3u, step, stream);
}

typedef struct Raon1GluArgs {
	const uint16_t *wg;
	const uint16_t *wu;
	uint32_t inter;
} Raon1GluArgs;

static inline uint32_t Raon1MlaSplits(uint32_t rows, uint32_t context)
{
	if ( rows > R1_MLA_SPLIT_ROWS || context <= 64u )
		return 1u;
	const uint32_t div = rows <= 4u ? 128u : 256u;
	const uint32_t sp = (context + div - 1u) / div;
	return sp > R1_MLA_MAX_SPLITS ? R1_MLA_MAX_SPLITS : sp;
}

static inline int32_t Raon1GluMma(
	Raon1State *s, const Raon1GluArgs *g,
	uint32_t rows, SparkGpuStream stream)
{
	const Raon1Config *c = &s->cfg;
	const uint32_t inter = g->inter;
	if ( rows < 16u || (c->hidden & 63u) != 0u || (inter & 1u) != 0u )
		return -1;
	if ( (((uintptr_t)g->wg | (uintptr_t)g->wu | (uintptr_t)s->x_norm) & 15u) != 0u )
		return -1;
	if ( ((uintptr_t)s->mlp_act & 3u) != 0u )
		return -1;
	LmWeightPrefetchNote(stream, g->wg, (uint64_t)inter * c->hidden * sizeof(uint16_t));
	LmWeightPrefetchNote(stream, g->wu, (uint64_t)inter * c->hidden * sizeof(uint16_t));
	struct {
		const uint16_t *w_gate;
		const uint16_t *w_up;
		const uint16_t *act;
		uint16_t *out_bf16;
		uint32_t rows;
		uint32_t hidden;
		uint32_t inter;
		float beta;
		float lin_beta;
		uint32_t pad[3];
	} d = {
		g->wg, g->wu, s->x_norm, s->mlp_act, rows, c->hidden, inter,
		c->use_situ != 0u ? R1_SITU_BETA : 0.0f,
		c->use_situ != 0u ? R1_SITU_LIN_BETA : 0.0f, { 0u, 0u, 0u }
	};
	const SparkGpuArg ga[1] = { SparkGpuArgBuf(&d, 64u, 8u) };
	const uint32_t kid = c->use_situ != 0u
		? (uint32_t)RAON1SKL2_raon1_situ_mma : (uint32_t)RAON1SKL2_raon1_silu_mma;
	return Raon1Skl2LaunchArgs(kid, (inter + 63u) >> 6u, (rows + 63u) >> 6u, 1u,
		256u, 1u, 49152u, stream, ga, 1u) == SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline int32_t Raon1DenseUp(
	Raon1State *s, const Raon1GluArgs *g,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	if ( step->commit == 0u )
		return -1;
	if ( step->rows == 1u && !CudaStagePrefillWave(step) )
	{
		const Raon1Config *c = &s->cfg;
		const uint32_t fg = (g->inter + 3u) >> 2u;
		const SparkGpuError fe = c->use_situ != 0u
			? Raon1Skl2_raon1_situ_glu(fg, 1u, 1u, 0u, 1u, stream, g->wg, g->wu, s->x_norm,
				s->mlp_act, c->hidden, g->inter, R1_SITU_BETA, R1_SITU_LIN_BETA)
			: Raon1Skl2_raon1_silu_glu(fg, 1u, 1u, 0u, 1u, stream, g->wg, g->wu, s->x_norm,
				s->mlp_act, c->hidden, g->inter, 0.0f, 0.0f);
		return fe == SPARK_GPU_SUCCESS ? 1 : 0;
	}
	return Raon1GluMma(s, g, step->rows, stream);
}

static inline SparkStatus Raon1MoeSingle(
	Raon1State *s, const Raon1Layer *L, SparkGpuStream stream)
{
	const Raon1Config *c = &s->cfg;
	struct {
		const uint8_t *w1, *s1, *w3, *s3;
		const uint16_t *act;
		const uint32_t *route_idx;
		uint16_t *out_inter;
		uint32_t local_experts, hidden, inter;
		float beta, lin_beta;
		uint32_t pad;
	} ud = {
		L->moe_w1, L->moe_s1, L->moe_w3, L->moe_s3, s->x_norm,
		s->route_idx, s->moe_inter, c->local_experts, c->hidden,
		c->moe_inter, R1_SITU_BETA, R1_SITU_LIN_BETA, 0u
	};
	struct {
		const uint8_t *w2, *s2;
		const uint16_t *inter_bf16;
		const uint32_t *route_idx;
		const float *route_wt;
		const uint16_t *shared_bf16;
		uint16_t *out_bf16;
		uint32_t local_experts, top_k, hidden, inter;
	} dd = {
		L->moe_w2, L->moe_s2, s->moe_inter, s->route_idx, s->route_wt,
		s->shared_out, s->branch_out, c->local_experts, c->top_k,
		c->hidden, c->moe_inter
	};
	const SparkGpuArg ua[1] = { SparkGpuArgBuf(&ud, 80u, 8u) };
	const SparkGpuArg da[1] = { SparkGpuArgBuf(&dd, 72u, 8u) };
	if ( Raon1Skl2LaunchArgs((uint32_t)RAON1SKL2_raon1_up_mxfp,
			(c->moe_inter + 7u) >> 3u, c->top_k, 1u, 256u, 1u, 0u, stream, ua, 1u) != SPARK_GPU_SUCCESS ||
		Raon1Skl2LaunchArgs((uint32_t)RAON1SKL2_raon1_dn_mxfp,
			c->hidden, 1u, 1u, 256u, 1u, 0u, stream, da, 1u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

typedef struct Raon1RdaDesc {
	float *state_pool;
	const uint16_t *qkv_buf, *decay_buf, *bw_buf;
	const float *a_log, *dt_bias;
	uint16_t *out_bf16;
	const uint32_t *rec_idx, *seq_of_row, *seq_row_begin, *seq_row_indices, *row_count;
	uint32_t sequences, heads, commit, pad;
} Raon1RdaDesc;

static inline SparkGpuError Raon1RdaLaunch(
	const Raon1RdaDesc *d, SparkGpuStream stream)
{
	const SparkGpuArg a[1] = { SparkGpuArgBuf(d, 112u, 8u) };
	return Raon1Skl2LaunchArgs((uint32_t)RAON1SKL2_raon1_rda_fast,
		d->heads, d->sequences, 8u, 128u, 1u, 0u, stream, a, 1u);
}

static inline SparkStatus Raon1MlaFast(
	Raon1State *s, const LmKvShardView *view,
	const SparkStageRunnerStep *step, uint32_t splits, SparkGpuStream stream)
{
	const Raon1Config *c = &s->cfg;
	const uint32_t rows = step->rows, lh = c->local_mla_heads;
	struct {
		const uint16_t *q_abs;
		const uint32_t *seq_of_row, *ctx_len, *row_pos;
		void *out_ptr;
		uint32_t rows, heads, splits;
		float qk_scale;
		uint32_t pad0, pad1;
	} d = {
		s->q_abs, step->sequence_of_row, step->context_length,
		step->positions, splits > 1u ? (void *)s->mla_partials : (void *)s->o_lat,
		rows, lh, splits, c->qk_scale, 0u, 0u
	};
	const SparkGpuArg a[2] = { SparkGpuArgBuf(view, 56u, 8u), SparkGpuArgBuf(&d, 64u, 8u) };
	const uint32_t kid = splits > 1u
		? (uint32_t)RAON1SKL2_raon1_mla_sk_fast : (uint32_t)RAON1SKL2_raon1_mla_pf_fast;
	if ( Raon1Skl2LaunchArgs(kid, rows, lh, splits, 256u, 1u, 0u, stream, a, 2u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( splits > 1u && Raon1Skl2_raon1_mla_reduce_256(rows, lh, 1u, 0u, 1u, stream,
			s->mla_partials, s->o_lat, rows, lh, splits) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1MlaRun(
	Raon1State *s, const LmKvShardView *view,
	const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const Raon1Config *c = &s->cfg;
	const uint32_t rows = step->rows, lh = c->local_mla_heads;
	const uint32_t splits = Raon1MlaSplits(rows, step->context);
	if ( view->shard.degree <= 1u && step->tree == 0u )
		return Raon1MlaFast(s, view, step, splits, stream);
	const uint32_t *fk = step->tree != 0u ? step->fork_positions : 0;
	const uint32_t *so = step->tree != 0u ? step->slot_offsets : 0;
	if ( splits > 1u )
	{
		if ( Raon1Skl2_raon1_mla_splitk_256(rows, lh, splits, 0u, 1u, stream,
				view, s->q_abs, step->sequence_of_row, step->context_length, step->positions, fk, so,
				s->mla_partials, rows, lh, splits, c->qk_scale) != SPARK_GPU_SUCCESS ||
			Raon1Skl2_raon1_mla_reduce_256(rows, lh, 1u, 0u, 1u, stream,
				s->mla_partials, s->o_lat, rows, lh, splits) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( Raon1Skl2_raon1_mla_prefill_256(rows, lh, 1u, 0u, 1u, stream,
			view, s->q_abs, step->sequence_of_row, step->context_length, step->positions, fk, so,
			s->o_lat, rows, lh, c->qk_scale) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}
