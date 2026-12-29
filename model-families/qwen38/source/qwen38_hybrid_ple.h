#pragma once

static inline SparkStatus QwenAttention(
	QwenHybridState *s, const QwenHybridFrame *f, const QwenHybridLayer *l)
{
	QwenAttnCtx a;
	STG_OK(QwenAttnInit(&a, s, f, l));
	STG_OK(QwenAttnSetup(&a));
	QwenAttnPlan(&a);
	return QwenPrefillFits(&a) ? QwenPrefillRun(&a) : QwenDecodeRun(&a);
}

static inline SparkStatus QwRunMoe(
	QwenHybridState *s, const QwenHybridLayer *l, const QwenHybridFrame *f, uint32_t first, uint32_t rows)
{
	const QwenHybridConfig *c = QwenCfg(s);
	uint32_t routes = rows * c->top_k,
		exact = QwenExact(f->step);
	bool pw = CudaStagePrefillWave(f->step);
	const QwenMoeCtx x = {
		s, l, f->step, c, s->normed + (uint64_t)first * c->hidden, f->stream, first, rows,
		f->step->multiprocessors, routes, exact, (routes + c->experts - 1u) / c->experts, pw,
		!pw && (rows < LM_SKINNY_ROWS_WIDE || exact),
		pw || (!exact && rows > LM_SKINNY_ROWS_WIDE),
		LmWeightCodecFormatC(c->expert_codec)
	};
	STG_OK(QwenMoeProjectInit(&x));
	STG_OK(QwenMoeRoute(&x));
	bool nv4_al = (c->hidden % 128u) == 0u && (c->moe_inter % 128u) == 0u,
		bf_al = ((c->hidden | c->moe_inter) & 63u) == 0u && c->local_experts <= 256u;
	if ( c->expert_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 && nv4_al )
	{
		STG_OK(x.wide
			? QwenMoeNvfp4Prefill(&x)
			: QwenMoeNvfp4Skinny(&x, QwenLaneBucket(c->hidden >> 5u), QwenLaneBucket(c->moe_inter >> 5u)));
	}
	else if ( c->expert_codec == SPARK_WEIGHT_CODEC_BF16 && bf_al )
		STG_OK(x.wide ? QwenMoeBf16Prefill(&x) : QwenMoeBf16Skinny(&x));
	else STG_OK(QwenMoeGenericExperts(&x));
	bool sh_act = false;
	STG_OK(QwenMoeSharedPrep(&x, &sh_act));
	return QwenMoeFinalize(&x, sh_act);
}

#define QwenMoe(s, l, step, first, rows, st) \
	QwRunMoe((s), (l), &(QwenHybridFrame){ (step), (st) }, (first), (rows))

static inline SparkStatus QwFfnLaunchMma(
	const QwenHybridState *s, const QwenHybridFrame *f, const SparkGpuArg *a, bool *done)
{
	static const uint32_t kIds[4] = {
		QWENSKL2_qwen_bf16_fused_swiglu_mma_16x64, QWENSKL2_qwen_bf16_fused_swiglu_mma_32x64,
		QWENSKL2_qwen_bf16_fused_swiglu_mma_64x32, QWENSKL2_qwen_bf16_fused_swiglu_mma_128x64
	};
	uint32_t rows = f->step->rows, idx = rows <= 16u ? 0u : (rows <= 32u ? 1u : (rows <= 96u ? 2u : 3u));
	bool sm16 = rows <= 16u && s->ffn_rows < 1280u && (QwenCfg(s)->hidden % 256u) == 0u;
	uint32_t tm = 16u << idx, tn = sm16 ? 16u : (idx == 2u ? 32u : 64u),
		sh = sm16 ? 49152u : (idx == 3u ? 3u * 256u * 128u : 0u);
	uint32_t kid = sm16 ? QWENSKL2_qwen_shared_gate_up_swiglu_wide_16 : kIds[idx];
	uint32_t gx = ((rows + tm - 1u) / tm) * ((s->ffn_rows + tn - 1u) / tn);
	STG_GPU(QwenSkl2LaunchArgs(kid, gx, 1u, 1u, idx == 0u ? 128u : 256u, 1u, sh, f->stream, a, 6u));
	*done = true;
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwFfnTryBfMma(
	QwenHybridState *s, const QwenHybridFrame *f, const QwenHybridLayer *l, bool *done)
{
	*done = false;
	const QwenHybridConfig *c = QwenCfg(s);
	uint32_t rows = f->step->rows;
	bool pw = CudaStagePrefillWave(f->step),
		use_mma = (pw || (QwenExact(f->step) == 0u && rows >= LM_SKINNY_ROWS_WIDE)) && (c->hidden % 64u) == 0u,
		exact_r = rows >= 2u && rows <= 32u;
	if ( !use_mma && !exact_r ) return SPARK_STATUS_OK;
	const SparkGpuArg a[6] = {
		SGP(l->ffn_gate_up), SGP(s->normed), SGP(s->intermediate), SGU(rows), SGU(c->hidden), SGU(s->ffn_rows)
	};
	LmWeightPrefetchNote(f->stream, l->ffn_gate_up, (uint64_t)2u * s->ffn_rows * c->hidden * 2u);
	if ( use_mma ) return QwFfnLaunchMma(s, f, a, done);
	static const uint32_t kEx[4] = {
		QWENSKL2_qwen_exact_bf16_gate_up_swiglu_w1x4_r4_n4,
		QWENSKL2_qwen_exact_bf16_gate_up_swiglu_w2x4_r4_n4,
		QWENSKL2_qwen_exact_bf16_gate_up_swiglu_w4x2_r4_n4,
		QWENSKL2_qwen_exact_bf16_gate_up_swiglu_w4x2_r8_n2
	};
	uint32_t ri = QwRowBucket(rows), tn = rows <= 8u ? 16u : (rows <= 16u ? 8u : 4u);
	STG_GPU(QwenSkl2LaunchArgs(kEx[ri], SLA1((s->ffn_rows + tn - 1u) / tn, rows <= 4u ? 128u : 256u, f->stream, a, 6u)));
	*done = true;
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenFfn(
	QwenHybridState *s, const QwenHybridFrame *f, const QwenHybridLayer *l)
{
	const QwenHybridConfig *c = QwenCfg(s);
	SparkGpuStream st = f->stream;
	uint32_t rows = f->step->rows, exact = QwenExact(f->step), sms = f->step->multiprocessors,
		hid = c->hidden, ffn = s->ffn_rows, lb = s->linear_bytes;
	if ( c->moe ) return QwRunMoe(s, l, f, 0u, rows);
	bool pw = CudaStagePrefillWave(f->step), nv4 = s->linear_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1,
		quant = nv4 || lb == 1u, fused = false;
	if ( rows == 1u && !pw )
	{
		QwenQuantSwigluDesc qd = { l->ffn_gate_up, l->ffn_gate_up_scale, 0, s->normed, s->intermediate, hid, ffn };
		if ( lb == 2u ) fused = LmSkinnySwigluC(LM_FMT_BF16, l->ffn_gate_up, s->normed, s->intermediate, hid, ffn, st)
			== LM_LAUNCH_OK;
		else if ( quant ) fused = QwenQuantSwigluRun(&qd, !nv4, st);
	}
	bool bf_ok = lb == 2u && hid >= 256u && ((hid & 7u) | (ffn & 1u)) == 0u;
	if ( !fused && bf_ok ) STG_OK(QwFfnTryBfMma(s, f, l, &fused));
	if ( !fused && quant )
	{
		StageFp8GuMmaBlob fd = {
			l->ffn_gate_up, l->ffn_gate_up_scale, s->normed, s->intermediate, rows, hid, ffn, 0u, 0.0f, 0u
		};
		fused = nv4 ? QwenNvfpGuRun(&fd, st) : QwenFp8SwigluRun(&fd, st);
	}
	if ( !fused )
	{
		STG_LM(QwenLinear(s, l->ffn_gate_up, l->ffn_gate_up_scale, s->normed, s->gate_up, rows, hid, 2u * ffn, exact, sms,
			st, pw));
		STG_GPU(QwenSwigluRun(s->gate_up, s->intermediate, rows, ffn, st));
	}
	STG_OK(CudaStageLaunched());
	STG_LM(QwenLinear(s, l->ffn_down, l->ffn_down_scale, s->intermediate, s->partial, rows, ffn, hid, exact, sms, st, pw));
	return SPARK_STATUS_OK;
}

typedef struct QwHcReq
{
	float *norm;
	const uint16_t *down, *up, *inject;
	uint16_t *mixed;
} QwHcReq;

static inline SparkStatus QwHcSkinny(
	QwenHybridState *s, const QwenHybridFrame *f, const SparkGpuArg *da, const SparkGpuArg *ua, bool has_inj)
{
	const QwenHybridConfig *c = QwenCfg(s);
	uint32_t rows = f->step->rows, res_w = QwenResidual(c);
	static const uint32_t kDn[9] = {
		QWENSKL2_hc_down_gate_inject_skinny_t32_r1, QWENSKL2_hc_down_gate_inject_skinny_t32_r4,
		QWENSKL2_hc_down_gate_inject_skinny_t32_r8, QWENSKL2_hc_down_gate_inject_skinny_t128_r1,
		QWENSKL2_hc_down_gate_inject_skinny_t128_r4, QWENSKL2_hc_down_gate_inject_skinny_t128_r8,
		QWENSKL2_hc_down_gate_inject_skinny_t256_r1, QWENSKL2_hc_down_gate_inject_skinny_t256_r4,
		QWENSKL2_hc_down_gate_inject_skinny_t256_r8
	};
	static const uint32_t kUp[6] = {
		QWENSKL2_hc_up_mix_skinny_r4_l8, QWENSKL2_hc_up_mix_skinny_r4_l16, QWENSKL2_hc_up_mix_skinny_r4_l32,
		QWENSKL2_hc_up_mix_skinny_r1_l8, QWENSKL2_hc_up_mix_skinny_r1_l16, QWENSKL2_hc_up_mix_skinny_r1_l32
	};
	uint32_t ti = res_w >= 1024u ? 1u : 0u;
	if ( res_w >= 2048u ) ti = 2u;
	uint32_t ri = rows <= 4u ? 1u : 2u;
	if ( rows == 1u ) ri = 0u;
	uint32_t th = !ti ? 32u : (128u << (ti - 1u)), rg = !ri ? 1u : (4u << (ri - 1u)),
		lb = QwenLaneBucket(c->hc_low_rank >> 3u), grp = QH_THREADS / (8u << lb), cb = (c->hidden + grp - 1u) / grp;
	uint32_t dnx = (c->hc_low_rank + (has_inj ? c->streams : 0u)) * ((rows + rg - 1u) / rg);
	STG_GPU(QwenSkl2LaunchArgs(kDn[ti * 3u + ri], SLA1(dnx, th, f->stream, da, 9u)));
	uint32_t upx = rows == 1u ? cb : cb * ((rows + 3u) / 4u);
	STG_GPU(QwenSkl2LaunchArgs(kUp[(rows == 1u ? 3u : 0u) + lb], SLA1(upx, QH_THREADS, f->stream, ua, 8u)));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwHcMma(
	QwenHybridState *s, const QwenHybridFrame *f, const SparkGpuArg *da, const SparkGpuArg *ua, bool has_inj)
{
	const QwenHybridConfig *c = QwenCfg(s);
	uint32_t rows = f->step->rows, res_w = QwenResidual(c);
	static const uint32_t kUp[4] = {
		QWENSKL2_qwen_hc_up_mix_mma_16, QWENSKL2_qwen_hc_up_mix_mma_32,
		QWENSKL2_qwen_hc_up_mix_mma_64, QWENSKL2_qwen_hc_up_mix_mma_128
	};
	static const uint32_t kDn[4] = {
		QWENSKL2_qwen_hc_down_gate_mma_64x64, QWENSKL2_qwen_hc_down_gate_inject_mma_64x64,
		QWENSKL2_qwen_hc_down_gate_mma_32x32, QWENSKL2_qwen_hc_down_gate_inject_mma_32x32
	};
	bool u32 = ((res_w % 256u) == 0u) ? (rows <= 160u) : (rows <= 32u);
	uint32_t tdn = u32 ? 32u : 64u, ui = (rows > 16u || (res_w % 256u) != 0u) ? 1u : 0u;
	if ( rows > 32u ) ui = rows >= 128u ? 3u : 2u;
	uint32_t utm = 16u << ui, cols = c->hc_low_rank + (has_inj ? c->streams : 0u),
		dnx = ((rows + tdn - 1u) / tdn) * ((cols + tdn - 1u) / tdn);
	uint32_t dnid = kDn[(u32 ? 2u : 0u) + (uint32_t)(has_inj)];
	STG_GPU(QwenSkl2LaunchArgs(dnid, SLA1(dnx, 128u, f->stream, da, 9u)));
	STG_GPU(QwenSkl2LaunchArgs(kUp[ui], SLA1(((rows + utm - 1u) / utm) * (c->hidden / 64u), ui == 3u ? 256u : 128u,
		f->stream, ua, 8u)));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwHcNorm(QwenHybridState *s, const QwenHybridFrame *f, const float *norm)
{
	const QwenHybridConfig *c = QwenCfg(s);
	uint32_t rows = f->step->rows, hb = QwenHiddenBucket(c->hidden);
	if ( s->hc_pending_inject )
	{
		static const uint32_t kIn[3] = {
			QWENSKL2_hc_inject_norm_256_w2048, QWENSKL2_hc_inject_norm_256_w4096, QWENSKL2_hc_inject_norm_256_w8192
		};
		s->hc_pending_inject = 0u;
		SparkGpuArg ia[8] = {
			SGP(s->residual), SGP(s->partial), SGP(s->hc_inject), SGP(norm),
			SGP(s->hc_normed), SGU(c->streams), SGU(c->hidden), SGF(QH_EPSILON)
		};
		STG_GPU(QwenSkl2LaunchArgs(kIn[hb], SLA2(c->streams, rows, QH_THREADS, f->stream, ia, 8u)));
		return SPARK_STATUS_OK;
	}
	static const uint32_t kGn[3] = {
		QWENSKL2_hc_group_rmsnorm_256_w2048, QWENSKL2_hc_group_rmsnorm_256_w4096, QWENSKL2_hc_group_rmsnorm_256_w8192
	};
	SparkGpuArg ga[6] = {
		SGP(s->residual), SGP(norm), SGP(s->hc_normed), SGU(c->streams), SGU(c->hidden), SGF(QH_EPSILON)
	};
	STG_GPU(QwenSkl2LaunchArgs(kGn[hb], SLA2(c->streams, rows, QH_THREADS, f->stream, ga, 6u)));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwHcFallback(QwenHybridState *s, const QwenHybridFrame *f, const QwHcReq *h)
{
	const QwenHybridConfig *c = QwenCfg(s);
	uint32_t rows = f->step->rows, exact = QwenExact(f->step), res_w = QwenResidual(c), sms = f->step->multiprocessors;
	bool pw = CudaStagePrefillWave(f->step);
	uint64_t lr_el = (uint64_t)rows * c->hc_low_rank;
	STG_LM(QwenProject(LM_FMT_BF16, h->down, 0, s->hc_normed, s->hc_low, rows, res_w, c->hc_low_rank, exact, sms,
		f->stream, pw));
	STG_GPU(QwenSkl2_hc_gate_256(S1D(LmVecBlocksC(lr_el, QH_THREADS), f->stream), s->hc_low, lr_el, (float)c->streams));
	STG_LM(QwenProject(LM_FMT_BF16, h->up, 0, s->hc_low, s->hc_up, rows, c->hc_low_rank, res_w, exact, sms, f->stream,
		pw));
	STG_GPU(QwenSkl2_hc_mix_vec_256(S1D(rows, f->stream), s->hc_up, s->hc_normed, h->mixed, c->streams, c->hidden));
	if ( h->inject )
		STG_GPU(QwenSkl2_hc_inject_weights_vec_256(S1D(rows, f->stream), s->hc_normed, h->inject, s->hc_inject, c->streams,
			c->hidden));
	return CudaStageLaunched();
}

static inline SparkStatus QwHcPre(QwenHybridState *s, const QwenHybridFrame *f, const QwHcReq *h)
{
	const QwenHybridConfig *c = QwenCfg(s);
	if ( !QwenIsHyper(c) ) return CudaStageLaunched();
	uint32_t rows = f->step->rows, res_w = QwenResidual(c);
	STG_OK(QwHcNorm(s, f, h->norm));
	SparkGpuArg da[9] = {
		SGP(h->down), SGP(h->inject), SGP(s->hc_normed), SGP(s->hc_low),
		SGP(h->inject ? s->hc_inject : 0), SGU(rows), SGU(c->streams), SGU(c->hidden), SGU(c->hc_low_rank)
	};
	SparkGpuArg ua[8] = {
		SGP(h->up), SGP(s->hc_low), SGP(s->hc_normed), SGP(h->mixed),
		SGU(rows), SGU(c->streams), SGU(c->hidden), SGU(c->hc_low_rank)
	};
	if ( !CudaStagePrefillWave(f->step) && (rows < LM_SKINNY_ROWS_WIDE || QwenExact(f->step) != 0u) )
	{
		STG_OK(QwHcSkinny(s, f, da, ua, h->inject));
		return CudaStageLaunched();
	}
	if ( ((res_w | c->hc_low_rank | c->hidden) % 64u) == 0u )
	{
		STG_OK(QwHcMma(s, f, da, ua, h->inject));
		return CudaStageLaunched();
	}
	return QwHcFallback(s, f, h);
}

static inline SparkStatus QwenHcInject(QwenHybridState *s, uint32_t rows, SparkGpuStream st)
{
	const QwenHybridConfig *c = QwenCfg(s);
	STG_GPU(QwenSkl2_hc_inject_256(S2D(LmVecBlocksC(QwenResidual(c), QH_THREADS), rows, st), s->residual, s->partial,
		s->hc_inject, c->streams, c->hidden));
	return CudaStageLaunched();
}

static inline SparkStatus QwPleRecur(
	QwenHybridState *s, const QwenHybridFrame *f, const uint16_t *conv_in, const uint32_t *kept, uint32_t commit)
{
	const QwenHybridConfig *c = QwenCfg(s);
	const SparkStageRunnerStep *step = f->step;
	STG_GPU(LmCausalConvLaunchC(
		c->ple_conv, LM_CONV_SWISH, 0u, c->ple_dilation, s->ple_window, step->recurrent_index,
		step->sequence_row_begin, kept, conv_in, s->ple_conv_weight, s->ple_conv_out,
		QwenResidual(c), step->sequences, commit, step->sequence_row_indices, step->rows, f->stream, 0));
	STG_GPU(QwenSkl2_ngram_history_64(S1D((step->sequences + 63u) / 64u, f->stream), step->token_ids, 0,
		step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index, s->ple_history, QH_PLE_HISTORY,
		step->sequences, c->ple_orders, commit, kept));
	return CudaStageLaunched();
}

static inline SparkStatus QwPleGroupNorm(
	const QwenHybridConfig *c, const uint16_t *src, const float *w, uint16_t *dst, const QwenHybridFrame *f)
{
	static const uint32_t kGn[3] = {
		QWENSKL2_hc_group_rmsnorm_256_w2048, QWENSKL2_hc_group_rmsnorm_256_w4096, QWENSKL2_hc_group_rmsnorm_256_w8192
	};
	const SparkGpuArg a[6] = { SGP(src), SGP(w), SGP(dst), SGU(c->streams), SGU(c->hidden), SGF(QH_EPSILON) };
	STG_GPU(QwenSkl2LaunchArgs(kGn[QwenHiddenBucket(c->hidden)], SLA2(c->streams, f->step->rows, QH_THREADS, f->stream, a,
		6u)));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwPleNorms(QwenHybridState *s, const QwenHybridFrame *f)
{
	const QwenHybridConfig *c = QwenCfg(s);
	uint32_t rows = f->step->rows;
	if ( (c->hidden & 7u) == 0u && c->hidden <= QH_THREADS * LM_RMS_NORM_STAGED )
	{
		static const uint32_t kP[3] = {
			QWENSKL2_ple_key_query_gate_norm_256_w2048,
			QWENSKL2_ple_key_query_gate_norm_256_w4096,
			QWENSKL2_ple_key_query_gate_norm_256_w8192
		};
		const void *ptrs[8] = {
			s->ple_key, s->residual, s->ple_value, s->ple_norm_key,
			s->ple_norm_query, s->ple_norm_conv, s->ple_gated, s->ple_conv_in
		};
		SparkGpuArg pa[11];
		StagePackPtrs(pa, ptrs, 8u);
		pa[8] = SGU(c->streams);
		pa[9] = SGU(c->hidden);
		pa[10] = SGF(QH_EPSILON);
		STG_GPU(QwenSkl2LaunchArgs(kP[QwenHiddenBucket(c->hidden)], SLA2(c->streams, rows, QH_THREADS, f->stream, pa, 11u)));
		return SPARK_STATUS_OK;
	}
	STG_OK(QwPleGroupNorm(c, s->ple_key, s->ple_norm_key, s->ple_key, f));
	STG_OK(QwPleGroupNorm(c, s->residual, s->ple_norm_query, s->ple_query, f));
	STG_GPU(QwenSkl2_hc_key_gate_256(S2D(c->streams, rows, f->stream), s->ple_key, s->ple_query, s->ple_value,
		s->ple_gated, c->streams, c->hidden));
	return QwPleGroupNorm(c, s->ple_gated, s->ple_norm_conv, s->ple_conv_in, f);
}

static inline SparkStatus QwPleGatherEmbed(QwenHybridState *s, const QwenHybridFrame *f)
{
	const QwenHybridConfig *c = QwenCfg(s);
	const SparkStageRunnerStep *step = f->step;
	uint32_t rows = step->rows, pcols = QwenPleColumns(c);
	STG_GPU(QwenSkl2_ngram_hash_64(
		S1D((rows + 63u) / 64u, f->stream), step->token_ids, 0, step->positions,
		s->row_lane, s->row_ordinal, step->sequence_row_begin, step->sequence_row_indices,
		step->recurrent_index, s->ple_history, QH_PLE_HISTORY, s->ple_multipliers,
		s->ple_vocab_sizes, s->ple_offsets, s->ple_ids, rows, c->ple_orders,
		c->ple_heads_per_order, c->ple_eos, c->ple_eos, 1u));
	SparkGpuError gerr = c->ple_table_codec == SPARK_WEIGHT_CODEC_BF16
		? QwenSkl2_ngram_gather_bf16_256(
			S2D(rows, pcols, f->stream), s->ple_ids, s->ple_table, 0,
			s->ple_embed, s->ple_table_first, s->ple_table_rows, pcols, c->ple_head_dim)
		: QwenSkl2_ngram_gather_scaled_256(
			S2D(rows, pcols, f->stream), s->ple_ids, s->ple_table, (const uint8_t *)s->ple_table_scale,
			s->ple_embed, s->ple_table_first, s->ple_table_rows, pcols, c->ple_head_dim);
	STG_GPU(gerr);
	STG_OK(CudaStageLaunched());
	return CudaStageRound(
		QwenBaseC(s), f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16,
		rows, 0u, s->ple_embed, s->ple_embed);
}

static inline SparkStatus QwenPle(QwenHybridState *s, const QwenHybridFrame *f)
{
	const QwenHybridConfig *c = QwenCfg(s);
	const CudaStageState *base = QwenBaseC(s);
	const SparkStageRunnerStep *step = f->step;
	uint32_t rows = step->rows, exact = QwenExact(step), res_w = QwenResidual(c), pcols = QwenPleColumns(c);
	STG_REQ(step->token_ids != 0, SPARK_STATUS_INVALID_ARGUMENT);
	if ( s->hc_pending_inject )
	{
		s->hc_pending_inject = 0u;
		STG_OK(QwenHcInject(s, rows, f->stream));
	}
	(void)pcols;
	CudaStageRowState(base, c->ple_layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	STG_OK(QwPleGatherEmbed(s, f));
	bool pw = CudaStagePrefillWave(step);
	if ( !pw && (rows < LM_SKINNY_ROWS_WIDE || exact) )
	{
		const QwenBf16Part parts[2] = {
			{ s->ple_key_weight, s->ple_key, res_w, 0u },
			{ s->ple_value_weight, s->ple_value, c->hidden, 0u }
		};
		uint32_t rke[3] = { rows, c->hidden, exact };
		STG_LM(QwMultiOrSkinny(parts, 2u, s->ple_embed, rke, f->stream));
	}
	else
	{
		STG_LM(QwenProject(LM_FMT_BF16, s->ple_key_weight, 0, s->ple_embed, s->ple_key, rows, c->hidden, res_w, exact,
			step->multiprocessors, f->stream, pw));
		STG_LM(QwenProject(LM_FMT_BF16, s->ple_value_weight, 0, s->ple_embed, s->ple_value, rows, c->hidden, c->hidden,
			exact, step->multiprocessors, f->stream, pw));
	}
	STG_OK(QwPleNorms(s, f));
	uint64_t elems = (uint64_t)rows * res_w;
	if ( !step->commit && SparkGpuMemcpyAsync(
		s->replay_ple, s->ple_conv_in, elems * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, f->stream)
			!= SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	STG_OK(QwPleRecur(s, f, s->ple_conv_in, 0, step->commit));
	STG_GPU(QwenSkl2_hc_add_256(S1D(LmVecBlocksC(elems, QH_THREADS), f->stream), s->residual, s->ple_gated,
		s->ple_conv_out, elems));
	CudaStageRowState(base, c->ple_layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	return CudaStageLaunched();
}

static inline SparkStatus QwenRmsNorm(QwenHybridState *s, const QwenHybridFrame *f, const float *w, bool add)
{
	const QwenHybridConfig *c = QwenCfg(s);
	uint16_t *h = f->step->hidden_bf16;
	uint32_t rows = f->step->rows;
	if ( c->hidden == 5120u )
	{
		SparkGpuError e5 = add
			? QwenSkl2_fused_residual_rmsnorm_pdl_exact_5120_bf16x8(S1D(rows, f->stream), h, s->partial, w, s->normed,
				QH_EPSILON)
			: QwenSkl2_rmsnorm_pdl_exact_5120_bf16x8(S1D(rows, f->stream), h, 0, w, s->normed, QH_EPSILON);
		STG_GPU(e5);
		return SPARK_STATUS_OK;
	}
	if ( c->hidden == 2560u )
	{
		STG_GPU(add ? QwenSkl2_qwen_res_rms_fast(S1D(rows, f->stream), h, s->partial, w, s->normed, QH_EPSILON)
			: QwenSkl2_qwen_rms_fast(S1D(rows, f->stream), h, 0, w, s->normed, QH_EPSILON));
		return SPARK_STATUS_OK;
	}
	STG_GPU(QwenSkl2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8(S1D(rows, f->stream), h, add ? s->partial : 0, w,
		add ? h : 0, s->normed, c->hidden, c->hidden, QH_EPSILON));
	return SPARK_STATUS_OK;
}

static inline void QwAddHcTensors(const QwenHybridConfig *c, CudaStageTensors *t, QwenHybridLayer *l)
{
	uint64_t rw = QwenResidual(c);
	for ( uint32_t p = 0u; p < 2u; ++p )
	{
		const char *px = !p ? "attn_hc_" : "mlp_hc_";
		char nm[SPARK_NAMED_PACK_MAX_NAME_BYTES];
		snprintf(nm, sizeof(nm), "%snorm", px);
		StageAddF32(t, nm, rw, &l->hc_norm[p]);
		snprintf(nm, sizeof(nm), "%sdown", px);
		StageAddBf16(t, nm, (uint64_t)c->hc_low_rank * rw, &l->hc_down[p]);
		snprintf(nm, sizeof(nm), "%sup", px);
		StageAddBf16(t, nm, rw * c->hc_low_rank, &l->hc_up[p]);
		snprintf(nm, sizeof(nm), "%sinject", px);
		StageAddBf16(t, nm, (uint64_t)c->streams * rw, &l->hc_inject[p]);
	}
}

static inline void QwAddPleTensors(QwenHybridState *s, CudaStageTensors *t)
{
	const QwenHybridConfig *c = QwenCfg(s);
	uint64_t rw = QwenResidual(c), pc = QwenPleColumns(c);
	const StageNamedSpan bf[3] = {
		{ "ple_key", rw * c->hidden, &s->ple_key_weight },
		{ "ple_value", (uint64_t)c->hidden * c->hidden, &s->ple_value_weight },
		{ "ple_conv", rw * c->ple_conv, &s->ple_conv_weight }
	};
	const StageNamedSpan f32[3] = {
		{ "ple_norm_key", rw, &s->ple_norm_key },
		{ "ple_norm_query", rw, &s->ple_norm_query },
		{ "ple_norm_conv", rw, &s->ple_norm_conv }
	};
	StageAddBf16Table(t, bf, 3u);
	StageAddF32Table(t, f32, 3u);
	s->ple_table_scale = 0;
	bool bf_tbl = c->ple_table_codec == SPARK_WEIGHT_CODEC_BF16;
	CudaStageTensorsAdd(
		t, "ple_table", bf_tbl ? "bf16" : "fp8_e4m3",
		(uint64_t)s->ple_table_rows * c->ple_head_dim * (bf_tbl ? 2u : 1u), (const void **)&s->ple_table, 0u);
	if ( !bf_tbl ) StageAddF32(t, "ple_table_scale", 1u, &s->ple_table_scale);
	StageAddI64(t, "ple_multipliers", c->ple_orders + 1u, &s->ple_multipliers);
	StageAddI64(t, "ple_vocab_sizes", pc, &s->ple_vocab_sizes);
	StageAddI64(t, "ple_offsets", pc, &s->ple_offsets);
}

static inline SparkStatus QwenTapPlan(void *m, const SparkStageRunnerTapPlan *p)
{
	STG_REQ(m != 0, SPARK_STATUS_INVALID_ARGUMENT);
	QwenHybridState *s = (QwenHybridState *)m;
	const QwenHybridConfig *c = QwenCfg(s);
	const char *desc = QwenIsHyper(c)
		? "layer outputs are the mean of the hyper-connection streams"
		: "a layer output is its residual after the feed-forward add";
	return CudaStageTapPlanApplyC(c->tag, desc, p, s->tap_output, c->layers, &s->tap_slab, &s->tap_stride, 0);
}

static inline uint32_t QwenGraphKey(void *m, const SparkStageRunnerStep *step)
{
	const QwenHybridState *s = (const QwenHybridState *)m;
	const QwenHybridConfig *c = QwenCfg(s);
	if ( s->dump ) return 0u;
	bool vshape = !step->commit && !step->last_rows_only && step->sequences == 1u;
	if ( vshape && step->rows > 1u && step->rows <= c->verify_rows )
		return (step->tree && !QwenTreeVerify(c)) ? 0u : 2u;
	return 1u;
}

static inline SparkStatus QwKeepLayer(
	QwenHybridState *s, const SparkStageRunnerStep *step, const uint32_t *kept, uint32_t i, SparkGpuStream st)
{
	const CudaStageState *base = QwenBaseC(s);
	const QwenHybridConfig *c = QwenCfg(s);
	const QwenHybridLayer *l = &s->layers[i];
	if ( !QwenIsAttn(c, i) )
	{
		uint64_t rep = (uint64_t)l->recurrent_index * c->verify_rows;
		const QwRecurReq rr = {
			l, step, s->replay_qkv + rep * s->gdn_channels,
			s->replay_ba + rep * 2u * s->gdn_heads, kept, 0, st, 1u, 0u
		};
		return QwGdnRecur(s, &rr);
	}
	if ( QwenIsIndexer(c) )
	{
		const uint16_t *rsrc = s->replay_index + (uint64_t)l->kv_index * c->verify_rows * c->index_dim;
		uint16_t *tail = s->index_tail + (uint64_t)l->kv_index * base->slots * QwenIndexTail(c) * c->index_dim;
		STG_GPU(QwenSkl2_index_tail_128(S1D(step->sequences, st), rsrc, tail, step->positions, step->sequence_row_begin,
			step->sequence_row_indices, step->recurrent_index, 1u, kept, c->index_dim, c->index_ratio));
		return CudaStageLaunched();
	}
	if ( !step->tree ) return SPARK_STATUS_OK;
	uint32_t sb = QwenKvSlotBytes(c);
	CudaStageRowState(base, l->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	SparkGpuError me = LmKvShardPathMoveLaunchC(
		s->kv_views[l->kv_index], step->sequence_of_row, step->sequence_row_indices, kept,
		step->slots, c->verify_rows, 2u * QwenKvWidth(c), c->page_slots, c->page_slots * sb, sb, st);
	CudaStageRowState(base, l->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	STG_GPU(me);
	return CudaStageLaunched();
}

static inline SparkStatus QwenKeepRows(
	void *m, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	QwenHybridState *s = (QwenHybridState *)m;
	const CudaStageState *base = QwenBaseC(s);
	const QwenHybridConfig *c = QwenCfg(s);
	SparkGpuStream st = (SparkGpuStream)stream_void;
	STG_REQ(c->verify_rows && kept && !step->commit, SPARK_STATUS_INVALID_ARGUMENT);
	STG_REQ(step->rows && step->rows <= c->verify_rows, SPARK_STATUS_INVALID_ARGUMENT);
	STG_REQ(step->sequences && step->sequences <= base->slots, SPARK_STATUS_INVALID_ARGUMENT);
	STG_REQ(!QwenIsPle(c) || step->token_ids, SPARK_STATUS_INVALID_ARGUMENT);
	if ( step->tree )
	{
		STG_REQ(QwenTreeVerify(c) && step->sequences == 1u, SPARK_STATUS_INVALID_ARGUMENT);
		STG_REQ(step->slots && step->sequence_row_indices, SPARK_STATUS_INVALID_ARGUMENT);
	}
	for ( uint32_t i = 0u; i < c->layers; ++i ) STG_OK(QwKeepLayer(s, step, kept, i, st));
	if ( !QwenIsPle(c) ) return SPARK_STATUS_OK;
	const QwenHybridFrame f = { step, st };
	return QwPleRecur(s, &f, s->replay_ple, kept, 1u);
}

typedef struct QwPairBind
{
	const char *nm;
	const uint8_t **w;
	const void **sc;
	uint64_t r, col;
} QwPairBind;

static inline void QwAddLinear(const QwenHybridState *s, CudaStageTensors *t, const QwPairBind *b)
{
	uint32_t cd = s->linear_codec;
	CudaStageTensorsAdd(t, b->nm, s->linear_kind, SparkWeightCodecPayloadBytes(cd, b->r, b->col), (const void **)b->w, 0u);
	*b->sc = 0;
	if ( cd != SPARK_WEIGHT_CODEC_BF16 )
	{
		const char *sk = cd == SPARK_WEIGHT_CODEC_NVFP4_E2M1 ? "ue4m3_f32_global" : "f32";
		CudaStageTensorsAddScaled(t, b->nm, ".scale", sk, SparkWeightCodecScaleBytes(cd, 1u, b->r, b->col), b->sc, 0u);
	}
}

static inline void QwAddExpert(const QwenHybridConfig *c, CudaStageTensors *t, const QwPairBind *b)
{
	bool sc = LmWeightCodecScaleEncodingC(c->expert_codec) != LM_SCALE_ENCODING_NONE;
	CudaStageTensorsAdd(
		t, b->nm, sc ? "nvfp4_e2m1" : "bf16",
		SparkWeightCodecPayloadBytes(c->expert_codec, c->local_experts * b->r, b->col), (const void **)b->w, 0u);
	*b->sc = 0;
	if ( sc )
	{
		CudaStageTensorsAddScaled(
			t, b->nm, ".scale", "ue4m3_f32_global",
			SparkWeightCodecScaleBytes(c->expert_codec, c->local_experts, b->r, b->col), b->sc, 0u);
	}
}

static inline SparkStatus QwenGlobalTensorsFn(void *m, CudaStageTensors *t)
{
	QwenHybridState *s = (QwenHybridState *)m;
	const QwenHybridConfig *c = QwenCfg(s);
	if ( QwenIsHyper(c) )
	{
		uint64_t rw = QwenResidual(c);
		StageAddF32(t, "final_hc_norm", rw, &s->final_hc_norm);
		StageAddBf16(t, "final_hc_down", (uint64_t)c->hc_low_rank * rw, &s->final_hc_down);
		StageAddBf16(t, "final_hc_up", rw * c->hc_low_rank, &s->final_hc_up);
	}
	return SPARK_STATUS_OK;
}

static inline void QwAddFfnTensors(const QwenHybridState *s, CudaStageTensors *t, QwenHybridLayer *l)
{
	const QwenHybridConfig *c = QwenCfg(s);
	if ( c->moe )
	{
		StageAddBf16(t, "moe_router", (uint64_t)c->experts * c->hidden, &l->moe_router);
		QwPairBind ew[3] = {
			{ "moe_w1", &l->moe_w1, (const void **)&l->moe_w1_scale, c->moe_inter, c->hidden },
			{ "moe_w3", &l->moe_w3, (const void **)&l->moe_w3_scale, c->moe_inter, c->hidden },
			{ "moe_w2", &l->moe_w2, (const void **)&l->moe_w2_scale, c->hidden, c->moe_inter }
		};
		for ( size_t i = 0u; i < 3u; ++i ) QwAddExpert(c, t, &ew[i]);
		StageAddBf16(t, "moe_shared_gate_up", (uint64_t)2u * c->shared_rows * c->hidden, &l->moe_shared_gate_up);
		StageAddBf16(t, "moe_shared_down", (uint64_t)c->hidden * c->shared_rows, &l->moe_shared_down);
		StageAddBf16(t, "moe_shared_gate", c->hidden, &l->moe_shared_gate);
		return;
	}
	QwPairBind fw[2] = {
		{ "ffn_gate_up", &l->ffn_gate_up, &l->ffn_gate_up_scale, 2u * s->ffn_rows, c->hidden },
		{ "ffn_down", &l->ffn_down, &l->ffn_down_scale, c->hidden, s->ffn_rows }
	};
	QwAddLinear(s, t, &fw[0]);
	QwAddLinear(s, t, &fw[1]);
}

static inline SparkStatus QwenLayerTensorsFn(void *m, uint32_t index, CudaStageTensors *t)
{
	QwenHybridState *s = (QwenHybridState *)m;
	const QwenHybridConfig *c = QwenCfg(s);
	QwenHybridLayer *l = &s->layers[index];
	bool attn = QwenIsAttn(c, index);
	QwAddFfnTensors(s, t, l);
	const QwPairBind mw = {
		attn ? "attn_qkv" : "gdn_qkvz", &l->mix_weight, &l->mix_scale,
		attn ? (QwenQkvWidth(c) / c->tp_degree) : (2u * s->gdn_qk + 2u * s->gdn_v), c->hidden
	};
	const QwPairBind ow = {
		attn ? "attn_out" : "gdn_out", &l->out_weight, &l->out_scale,
		c->hidden, attn ? (QwenQWidth(c) / c->tp_degree) : s->gdn_v
	};
	QwAddLinear(s, t, &mw);
	QwAddLinear(s, t, &ow);
	if ( QwenIsHyper(c) ) QwAddHcTensors(c, t, l);
	else
	{
		StageAddF32(t, "input_norm", c->hidden, &l->input_norm);
		StageAddF32(t, "post_norm", c->hidden, &l->post_norm);
	}
	if ( QwenIsPle(c) && index == c->ple_layer ) QwAddPleTensors(s, t);
	if ( attn )
	{
		StageAddF32(t, "attn_q_norm", c->head_dim, &l->q_norm);
		StageAddF32(t, "attn_k_norm", c->head_dim, &l->k_norm);
		if ( QwenIsIndexer(c) )
		{
			StageAddBf16(t, "attn_index_qk", (uint64_t)QwenIndexWidth(c) * c->hidden, &l->index_qk);
			StageAddF32(t, "attn_index_q_norm", c->index_dim, &l->index_q_norm);
			StageAddF32(t, "attn_index_k_norm", c->index_dim, &l->index_k_norm);
		}
		return SPARK_STATUS_OK;
	}
	StageAddBf16(t, "gdn_ba", (uint64_t)2u * s->gdn_heads * c->hidden, &l->gdn_ba);
	StageAddBf16(t, "gdn_conv", (uint64_t)s->gdn_channels * QH_CONV, &l->gdn_conv);
	StageAddBf16(t, "gdn_norm", QH_VALUE_DIM, &l->gdn_norm);
	StageAddF32(t, "gdn_a_log", s->gdn_heads, &l->gdn_a_log);
	StageAddF32(t, "gdn_dt_bias", s->gdn_heads, &l->gdn_dt_bias);
	return SPARK_STATUS_OK;
}
