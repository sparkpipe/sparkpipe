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

static inline SparkStatus Raon1GluB1(
	Raon1State *s, const uint16_t *wg, const uint16_t *wu,
	uint32_t inter, SparkGpuStream stream)
{
	const Raon1Config *c = &s->cfg;
	const uint32_t fg = (inter + 3u) >> 2u;
	const SparkGpuError fe = c->use_situ != 0u
		? Raon1Skl2_raon1_situ_glu(fg, 1u, 1u, 0u, 1u, stream, wg, wu, s->x_norm,
			s->mlp_act, c->hidden, inter, R1_SITU_BETA, R1_SITU_LIN_BETA)
		: Raon1Skl2_raon1_silu_glu(fg, 1u, 1u, 0u, 1u, stream, wg, wu, s->x_norm,
			s->mlp_act, c->hidden, inter, 0.0f, 0.0f);
	if ( fe != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}
