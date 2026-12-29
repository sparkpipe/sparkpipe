#pragma once

typedef struct QwRecurReq
{
	const QwenHybridLayer *l;
	const SparkStageRunnerStep *step;
	const uint16_t *qkv, *ba;
	const uint32_t *kept;
	uint16_t *replay_out;
	SparkGpuStream st;
	uint32_t commit, qkv_stride;
} QwRecurReq;

static inline SparkStatus QwGdnPrefill(QwenHybridState *s, const QwRecurReq *r, uint8_t *pool, uint16_t *win)
{
	const SparkStageRunnerStep *step = r->step;
	SparkGpuStream st = r->st;
	const uint32_t *ri = step->recurrent_index, *srb = step->sequence_row_begin, *sri = step->sequence_row_indices;
	uint32_t seqs = step->sequences, heads = s->gdn_heads, ch = s->gdn_channels, gqk = s->gdn_qk, gv = s->gdn_v,
		istride = r->qkv_stride ? r->qkv_stride : ch, ef = QwenGdnEdgeFlags(step);
	QwenConv128Desc cd = {
		win, ri, srb, r->kept, r->qkv, r->l->gdn_conv, s->query_heads, s->key_heads, s->value,
		sri, gqk, gv, istride, seqs, 1u, 0u
	};
	STG_GPU(QwenConv128Run(&cd, step->rows, ch, st));
	STG_REQ(SparkGpuPeekAtLastError() == SPARK_GPU_SUCCESS && seqs && heads, SPARK_STATUS_INTERNAL_ERROR);
	QwenEdgeDesc ed = {
		pool, ri, srb, r->kept, step->positions, s->query_heads, s->key_heads, s->value, r->ba,
		r->l->gdn_a_log, r->l->gdn_dt_bias, s->mixed, sri, (uint32_t)s->gdn_state_bytes,
		gqk / QH_KEY_DIM, heads, seqs, r->commit, 1u
	};
	if ( ef & 1u ) STG_GPU(QwenEdgeRun(&ed, 1u, st));
	if ( ef & 4u )
	{
		uint64_t sms = step->multiprocessors ? step->multiprocessors : 48u, bc = (uint64_t)seqs * heads;
		uint32_t tr = (heads <= 8u || bc * 8u <= sms) ? 0u
			: ((heads <= 12u || bc * 4u <= sms) ? 1u : ((heads <= 24u || bc < sms) ? 2u : 3u));
		STG_GPU(QwenGdnChunkRun(&ed, tr, st));
	}
	if ( ef & 2u ) STG_GPU(QwenEdgeRun(&ed, 0u, st));
	return CudaStageLaunched();
}

static inline SparkStatus QwGdnConvDecode(QwenHybridState *s, const QwRecurReq *r, uint16_t *win)
{
	const SparkStageRunnerStep *step = r->step;
	SparkGpuStream st = r->st;
	const uint32_t *ri = step->recurrent_index, *srb = step->sequence_row_begin, *sri = step->sequence_row_indices;
	uint32_t rows = step->rows, seqs = step->sequences, heads = s->gdn_heads, ch = s->gdn_channels,
		istride = r->qkv_stride ? r->qkv_stride : ch, gb = (heads + 7u) / 8u;
	if ( rows <= LM_CAUSAL_CONV_SERIAL_ROWS * seqs )
	{
		uint32_t cb = (ch + QH_THREADS - 1u) / QH_THREADS;
		STG_GPU(QwenSkl2_qwen_gdn_conv_split_serial_4_128_pdl(S2D(seqs, cb + gb, st), win, ri, srb, r->kept, r->qkv,
			r->l->gdn_conv, r->ba, r->l->gdn_a_log, r->l->gdn_dt_bias, s->query_heads, s->key_heads, s->value,
			s->retention, s->write_gate, r->replay_out, s->gdn_qk, s->gdn_v, heads, istride, cb, seqs, r->commit, sri));
	}
	else
	{
		uint32_t tb = (ch + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS;
		STG_GPU(QwenSkl2_gdn_conv_split_tiled_4_128_pdl(S2D(seqs, tb, st), win, ri, srb, r->kept, r->qkv,
			r->l->gdn_conv, s->query_heads, s->key_heads, s->value, r->replay_out, s->gdn_qk, s->gdn_v, heads,
			istride, seqs, r->commit, sri));
		STG_GPU(QwenSkl2_qwen_gdn_gate_only_128_pdl(S2D(gb, rows, st), r->ba, r->l->gdn_a_log, r->l->gdn_dt_bias,
			s->retention, s->write_gate, heads, rows));
	}
	STG_GPU(SparkGpuPeekAtLastError());
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwGdnRecur(QwenHybridState *s, const QwRecurReq *r)
{
	const SparkStageRunnerStep *step = r->step;
	const QwenHybridLayer *l = r->l;
	SparkGpuStream st = r->st;
	const uint32_t *ri = step->recurrent_index, *srb = step->sequence_row_begin, *sri = step->sequence_row_indices,
		*kp = r->kept;
	uint32_t rows = step->rows, seqs = step->sequences, cm = r->commit, gh = s->gdn_heads,
		sb = (uint32_t)s->gdn_state_bytes;
	uint64_t sl = (uint64_t)l->recurrent_index * QwenBaseC(s)->slots;
	uint8_t *pool = s->gdn_state + sl * sb;
	uint16_t *win = s->gdn_window + sl * (s->gdn_window_bytes >> 1u);
	bool tr = step->tree && !cm, cpw = cm && !kp && CudaStagePrefillWave(step);
	if ( !tr && cpw ) return QwGdnPrefill(s, r, pool, win);
	if ( tr )
	{
		STG_GPU(LmCausalConvLaunchC(QH_CONV, LM_CONV_SWISH, 0u, 1u, win, ri, srb, kp, r->qkv, l->gdn_conv,
			s->qkv, s->gdn_channels, seqs, cm, sri, rows, st, step->parent_rows));
		STG_GPU(QwenSkl2_qwen_gdn_split_expand_gate_256_128_pdl(S1D(rows, st), s->qkv, r->ba, l->gdn_a_log,
			l->gdn_dt_bias, s->query_heads, s->key_heads, s->value, s->retention, s->write_gate, s->gdn_qk,
			s->gdn_v, gh, rows));
	}
	else STG_OK(QwGdnConvDecode(s, r, win));
	STG_GPU(LmDeltaRuleLaunchC(QH_VALUE_DIM, rows, pool, sb, ri, srb, kp, s->query_heads, s->key_heads, s->value,
		s->retention, s->write_gate, s->mixed, gh, 1u, seqs, cm, sri, st, tr ? step->state_loads : 0,
		tr ? step->state_saves : 0, tr ? s->gdn_snapshots : 0));
	return CudaStageLaunched();
}

static inline SparkStatus QwGdnSkinnyProj(
	QwenHybridState *s, const QwenHybridFrame *f, const QwenHybridLayer *l, uint16_t * const dsts[2])
{
	const QwenHybridConfig *c = QwenCfg(s);
	uint32_t rows = f->step->rows, exact = QwenExact(f->step);
	if ( s->linear_bytes == 2u )
	{
		const QwenBf16Part parts[3] = {
			{ (const uint16_t *)l->mix_weight, dsts[0], s->gdn_channels, 0u },
			{ (const uint16_t *)(l->mix_weight + (uint64_t)s->gdn_channels * c->hidden * 2u), s->z, s->gdn_v, 0u },
			{ l->gdn_ba, dsts[1], 2u * s->gdn_heads, 0u }
		};
		uint32_t rke[3] = { rows, c->hidden, exact };
		STG_LM(QwMultiOrSkinny(parts, 3u, s->normed, rke, f->stream));
		return SPARK_STATUS_OK;
	}
	const float *ms = (const float *)l->mix_scale;
	const LmScaleTensor sc0 = LmScaleTensorBuild(
		ms, LM_SCALE_ENCODING_F32, 1u, s->gdn_channels, c->hidden, 1u, QH_SCALE_K);
	const LmScaleTensor sc1 = LmScaleTensorBuild(
		ms + (uint64_t)s->gdn_channels * (c->hidden / QH_SCALE_K),
		LM_SCALE_ENCODING_F32, 1u, s->gdn_v, c->hidden, 1u, QH_SCALE_K);
	const LmSkinnyDenseTarget t[2] = {
		StageScaledTgt(l->mix_weight, dsts[0], s->gdn_channels, sc0),
		StageScaledTgt(l->mix_weight + (uint64_t)s->gdn_channels * c->hidden, s->z, s->gdn_v, sc1)
	};
	STG_LM(LmSkinnyDenseMultiC(
		LM_FMT_FP8, t, 2u, s->normed, rows, c->hidden, f->stream,
		exact, 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u));
	STG_LM(QwenProject(
		LM_FMT_BF16, l->gdn_ba, 0, s->normed, dsts[1],
		rows, c->hidden, 2u * s->gdn_heads, exact, f->step->multiprocessors, f->stream, false));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwGdnProject(
	QwenHybridState *s, const QwenHybridFrame *f, const QwenHybridLayer *l,
	uint16_t * const dsts[2], uint32_t flags)
{
	if ( (flags & 1u) != 0u ) return QwGdnSkinnyProj(s, f, l, dsts);
	const QwenHybridConfig *c = QwenCfg(s);
	uint32_t rows = f->step->rows, exact = QwenExact(f->step), sms = f->step->multiprocessors;
	bool pw = CudaStagePrefillWave(f->step);
	uint32_t qkvz_w = s->gdn_channels + s->gdn_v;
	if ( (flags & 2u) != 0u )
	{
		STG_LM(QwenLinear(s, l->mix_weight, l->mix_scale, s->normed, s->gdn_qkvz, rows, c->hidden, qkvz_w, exact, sms,
			f->stream, pw));
	}
	else if ( (flags & 4u) != 0u )
	{
		STG_LM(QwenLinear(s, l->mix_weight, l->mix_scale, s->normed, s->gdn_qkvz, rows, c->hidden, qkvz_w, exact, sms,
			f->stream, pw));
		STG_GPU(LmSplit2RowsLaunch(s->gdn_qkvz, dsts[0], s->z, rows, s->gdn_channels, s->gdn_v, f->stream));
	}
	else
	{
		const uint8_t *zw = l->mix_weight + (uint64_t)s->gdn_channels * c->hidden * s->linear_bytes;
		const float *zs = l->mix_scale ? (const float *)l->mix_scale + (uint64_t)s->gdn_channels * (c->hidden / QH_SCALE_K)
			: 0;
		STG_LM(QwenLinear(s, l->mix_weight, l->mix_scale, s->normed, dsts[0], rows, c->hidden, s->gdn_channels, exact, sms,
			f->stream, pw));
		STG_LM(QwenLinear(s, zw, zs, s->normed, s->z, rows, c->hidden, s->gdn_v, exact, sms, f->stream, pw));
	}
	STG_LM(QwenProject(LM_FMT_BF16, l->gdn_ba, 0, s->normed, dsts[1], rows, c->hidden, 2u * s->gdn_heads, exact, sms,
		f->stream, pw));
	return SPARK_STATUS_OK;
}

static inline uint32_t QwGdnModeFlags(const QwenHybridState *s, const SparkStageRunnerStep *step)
{
	uint32_t rows = step->rows, exact = QwenExact(step);
	bool pw = CudaStagePrefillWave(step), nv4 = s->linear_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1,
		fp8_b1 = !nv4 && s->linear_bytes == 1u && rows == 1u && !pw,
		wide_f = (pw || rows >= LM_SKINNY_ROWS_WIDE) && !exact,
		fused = (nv4 || fp8_b1 || wide_f) && !step->tree,
		skinny = !nv4 && !fp8_b1 && !pw && (rows < LM_SKINNY_ROWS_WIDE || exact);
	return (uint32_t)(skinny) | (fused ? 2u : 0u) | (nv4 ? 4u : 0u);
}

static inline SparkStatus QwenGdn(QwenHybridState *s, const QwenHybridFrame *f, const QwenHybridLayer *l)
{
	const QwenHybridConfig *c = QwenCfg(s);
	const CudaStageState *base = QwenBaseC(s);
	const SparkStageRunnerStep *step = f->step;
	uint32_t rows = step->rows, exact = QwenExact(step), qkvz_w = s->gdn_channels + s->gdn_v,
		pflags = QwGdnModeFlags(s, step);
	bool pw = CudaStagePrefillWave(step), fused = (pflags & 2u) != 0u;
	uint64_t rep = (uint64_t)l->recurrent_index * c->verify_rows;
	uint16_t *qkv_dst = !step->commit ? s->replay_qkv + rep * s->gdn_channels : s->qkv;
	uint16_t *ba_dst = !step->commit ? s->replay_ba + rep * 2u * s->gdn_heads : s->ba;
	uint16_t * const dsts[2] = { qkv_dst, ba_dst };
	STG_OK(QwGdnProject(s, f, l, dsts, pflags));
	const QwRecurReq rr = {
		l, step, fused ? s->gdn_qkvz : qkv_dst, ba_dst, 0,
		(fused && !step->commit) ? (s->replay_qkv + rep * s->gdn_channels) : 0,
		f->stream, step->commit, fused ? qkvz_w : 0u
	};
	CudaStageRowState(base, l->recurrent_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	SparkStatus rst = QwGdnRecur(s, &rr);
	CudaStageRowState(base, l->recurrent_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	STG_OK(rst);
	const QwenHeadNormDesc hnd = {
		s->mixed, fused ? s->gdn_qkvz : s->z, l->gdn_norm, s->mixed,
		rows, s->gdn_heads, fused ? qkvz_w : s->gdn_v, fused ? s->gdn_channels : 0u
	};
	STG_GPU(QwenHeadNormRun(&hnd, c->gdn_sigmoid_gate != 0u, f->stream));
	STG_LM(QwenLinear(
		s, l->out_weight, l->out_scale, s->mixed, s->partial,
		rows, s->gdn_v, c->hidden, exact, step->multiprocessors, f->stream, pw));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwIdxPrepFast(
	QwenHybridState *s, const QwenHybridLayer *l, const QwenHybridFrame *f,
	const SparkGpuArg *qa, uint32_t flags)
{
	const QwenHybridConfig *c = QwenCfg(s);
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream st = f->stream;
	uint32_t rows = step->rows, exact = QwenExact(step), hid = c->hidden, idim = c->index_dim,
		q_dim = c->index_heads * idim, idx_b = QwenIndexBlocks(c), qblk = c->index_heads <= 4u ? 128u : QH_THREADS,
		qid = c->index_heads <= 4u ? QWENSKL2_index_q_prep_qonly_128 : QWENSKL2_index_q_prep_qonly_256;
	bool force_s = (flags & 1u) != 0u, host_d = (flags & 2u) != 0u;
	if ( !host_d && !force_s && (rows < LM_SKINNY_ROWS_WIDE || exact) )
	{
		STG_GPU(QwenSkl2_index_qk_exact_skip_128(S2D((QwenIndexWidth(c) + 7u) >> 3u, (rows + 7u) >> 3u, st),
			l->index_qk, s->normed, s->index_qk, s->index_key, step->sequence_of_row, step->context_length,
			step->positions, rows, hid, q_dim, idim, c->index_ratio, idx_b));
		STG_GPU(QwenSkl2LaunchArgs(qid, SLA1(rows, qblk, st, qa, 15u)));
		return SPARK_STATUS_OK;
	}
	STG_LM(QwenProject(LM_FMT_BF16, l->index_qk + (uint64_t)q_dim * hid, 0, s->normed, s->index_key,
		rows, hid, idim, exact, step->multiprocessors, st, force_s));
	if ( host_d ) return SPARK_STATUS_OK;
	SparkGpuArg ma[11] = {
		SGP(l->index_qk), SGP(s->normed), SGP(s->index_qk), SGP(step->sequence_of_row), SGP(step->context_length),
		SGP(step->positions), SGU(rows), SGU(hid), SGU(q_dim), SGU(c->index_ratio), SGU(idx_b)
	};
	uint32_t mid = rows > 32u ? QWENSKL2_index_q_mma_skip_64x64 : QWENSKL2_index_q_mma_skip_32x64;
	STG_GPU(QwenSkl2LaunchArgs(mid, SLA2(q_dim / 64u, (rows + (rows > 32u ? 63u : 31u)) >> (rows > 32u ? 6u : 5u),
		QH_THREADS,
		st, ma, 11u)));
	STG_GPU(QwenSkl2LaunchArgs(qid, SLA1(rows, qblk, st, qa, 15u)));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwIdxPrepSlow(
	QwenHybridState *s, const QwenHybridLayer *l, const QwenHybridFrame *f,
	const SparkGpuArg *qa, bool force_s)
{
	const QwenHybridConfig *c = QwenCfg(s);
	const SparkStageRunnerStep *step = f->step;
	uint32_t rows = step->rows,
		q_dim = c->index_heads * c->index_dim;
	STG_LM(QwenProject(
		LM_FMT_BF16, l->index_qk, 0, s->normed, s->index_qk, rows, c->hidden,
		QwenIndexWidth(c), QwenExact(step), step->multiprocessors, f->stream, force_s));
	bool prep_ok = c->index_dim <= 256u && (c->index_dim & 7u) == 0u;
	if ( prep_ok && c->index_heads + 1u <= QH_THREADS / LM_WARP_LANES && c->rope_dim == 64u )
	{
		STG_GPU(QwenSkl2LaunchArgs(QWENSKL2_index_q_prep_256, SLA1(rows, QH_THREADS, f->stream, qa, 15u)));
		return SPARK_STATUS_OK;
	}
	STG_GPU(LmSplit2RowsLaunch(s->index_qk, s->index_query, s->index_key, rows, q_dim, c->index_dim, f->stream));
	STG_GPU(NormSkl2_head_rmsnorm_f32_pdl_bf16(S2D(c->index_heads, rows, f->stream), s->index_query, l->index_q_norm,
		s->index_query, rows, c->index_heads, c->index_dim, QH_EPSILON, 1.0f));
	STG_GPU(LmRopePerHeadLaunchC(
		LM_ROPE_HALF_SPLIT, LM_ROPE_FP32, s->index_query, step->positions, c->index_heads,
		c->index_dim, c->rope_dim, c->rope_theta, 0, 1.0f, 0u, rows, f->stream));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwIdxStore(
	QwenHybridState *s, const QwenHybridLayer *l, const SparkStageRunnerStep *step, SparkGpuStream st, float rstep)
{
	const QwenHybridConfig *c = QwenCfg(s);
	uint16_t *tail = s->index_tail + (uint64_t)l->kv_index * QwenBaseC(s)->slots * QwenIndexTail(c) * c->index_dim;
	const void *bptrs[7] = {
		step->sequence_of_row, step->positions, s->row_lane, s->row_ordinal,
		step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index
	};
	uint32_t bu[4] = { c->index_dim, c->index_ratio, QwenIndexPageSlots(c), c->rope_dim };
	SparkGpuArg ba[17];
	ba[0] = SGP(s->index_key);
	ba[1] = SGP(tail);
	ba[2] = SGP(l->index_k_norm);
	ba[3] = SGB(&s->index_views[l->kv_index], 56u, 8u);
	StagePackPtrs(ba + 4, bptrs, 7u);
	StagePackU32s(ba + 11, bu, 4u);
	ba[15] = SGF(rstep);
	ba[16] = SGF(QH_EPSILON);
	uint32_t bid = c->index_dim == 64u
		? QWENSKL2_index_block_store_64 : QWENSKL2_index_block_store_128;
	STG_GPU(QwenSkl2LaunchArgs(bid, SLA1(step->rows, c->index_dim, st, ba, 17u)));
	STG_GPU(QwenSkl2_index_tail_128(
		S1D(step->sequences, st), s->index_key, tail, step->positions,
		step->sequence_row_begin, step->sequence_row_indices, step->recurrent_index,
		step->commit, 0, c->index_dim, c->index_ratio));
	return CudaStageLaunched();
}

static inline SparkStatus QwIdxPrep(
	QwenHybridState *s, const QwenHybridLayer *l,
	const SparkStageRunnerStep *step, SparkGpuStream st, uint32_t flags)
{
	const QwenHybridConfig *c = QwenCfg(s);
	const QwenHybridFrame f = { step, st };
	uint32_t q_dim = c->index_heads * c->index_dim;
	float rstep = -2.0f * log2f(c->rope_theta) / (float)c->rope_dim;
	const void *qptrs[7] = {
		s->index_qk, l->index_q_norm, step->positions, step->sequence_of_row,
		step->context_length, s->index_query, s->index_key
	};
	uint32_t qu[6] = {
		step->rows, c->index_heads, c->index_dim, c->rope_dim, c->index_ratio, QwenIndexBlocks(c)
	};
	SparkGpuArg qa[15];
	StagePackPtrs(qa, qptrs, 7u);
	StagePackU32s(qa + 7, qu, 6u);
	qa[13] = SGF(rstep);
	qa[14] = SGF(QH_EPSILON);
	bool d_ok = c->index_dim <= 256u && (c->index_dim & 7u) == 0u && c->rope_dim == 64u,
		h_ok = c->index_heads + 1u <= QH_THREADS / LM_WARP_LANES,
		fast = d_ok && h_ok && ((c->hidden | q_dim) % 64u) == 0u;
	STG_OK(fast ? QwIdxPrepFast(s, l, &f, qa, flags) : QwIdxPrepSlow(s, l, &f, qa, (flags & 1u) != 0u));
	if ( !step->commit )
	{
		uint16_t *rdst = s->replay_index + (uint64_t)l->kv_index * c->verify_rows * c->index_dim;
		if ( SparkGpuMemcpyAsync(
			rdst, s->index_key, (uint64_t)step->rows * c->index_dim * sizeof(uint16_t),
			SPARK_GPU_COPY_DEVICE_TO_DEVICE, st) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return QwIdxStore(s, l, step, st, rstep);
}

#define QwenIndexPrepare(s, l, step, st, fs, hd) \
	QwIdxPrep((s), (l), (step), (st), ((fs) ? 1u : 0u) | ((hd) ? 2u : 0u))

static inline SparkStatus QwIdxSelGathered(
	QwenHybridState *s, const QwenHybridLayer *l, const QwenHybridFrame *f, const uint32_t m[3])
{
	const QwenHybridConfig *c = QwenCfg(s);
	SparkGpuStream st = f->stream;
	const uint32_t *pos = f->step->positions;
	uint32_t rows = f->step->rows, deg = QwenBaseC(s)->tp_degree, tb = m[0], ml = m[1],
		cr = m[2] < rows ? m[2] : rows, ib = QwenIndexBlocks(c), idim = c->index_dim, ir = c->index_ratio,
		sid = c->index_heads == 4u
			? QWENSKL2_index_gathered_score_h4_256 : QWENSKL2_index_gathered_score_gen_256;
	uint16_t *pb = (uint16_t *)s->index_candidates, *kb = (uint16_t *)s->index_gathered;
	float *scores = (float *)((uint8_t *)kb + ((deg * ml * idim * 2ULL + 63ULL) & ~63ULL)),
		sc = 1.0f / sqrtf(idim);
	STG_GPU(QwenSkl2_index_pack_local_keys_256(S1D(ml, st), &s->index_views[l->kv_index],
		f->step->sequence_of_row, tb, ml, deg > 1u ? pb : kb, idim, QwenIndexPageSlots(c)));
	STG_OK(CudaStageLaunched());
	if ( deg > 1u )
		STG_OK(CudaStageRoundNoWire(QwenBaseC(s), st, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, ml, idim, pb, kb));
	for ( uint32_t first = 0u; first < rows; first += cr )
	{
		uint32_t cnt = rows - first < cr ? rows - first : cr, gx = (tb + 255u) >> 8u;
		SparkGpuArg ga[14] = {
			SGP(kb), SGU(ml), SGU(deg), SGP(s->index_query), SGP(pos), SGU(first), SGU(cnt), SGU(tb),
			SGP(scores), SGF(sc), SGU(c->index_heads), SGU(idim), SGU(ir), SGU(ib)
		};
		STG_GPU(QwenSkl2LaunchArgs(sid, SLA2(gx, cnt, QH_THREADS, st, ga, 14u)));
		STG_GPU(QwenSkl2_index_local_mask_from_scores_256(S1D(cnt, st), scores, tb, pos, first, cnt,
			s->index_mask, s->index_mask_words, ir, ib));
	}
	return CudaStageLaunched();
}

static inline SparkStatus QwIdxSelSharded(
	QwenHybridState *s, const QwenHybridLayer *l, const SparkStageRunnerStep *step, SparkGpuStream st)
{
	const QwenHybridConfig *c = QwenCfg(s);
	const CudaStageState *base = QwenBaseC(s);
	const LmKvShardView *view = &s->index_views[l->kv_index];
	uint32_t rows = step->rows, idx_b = QwenIndexBlocks(c);
	SparkGpuArg sa[14] = {
		SGB(view, 56u, 8u), SGP(s->index_query), SGP(step->sequence_of_row), SGP(step->context_length),
		SGP(step->positions), SGP(s->index_scores), SGP(s->index_candidates), SGU(s->index_local_stride),
		SGF(1.0f / sqrtf((float)c->index_dim)), SGU(c->index_heads), SGU(c->index_dim),
		SGU(c->index_ratio), SGU(idx_b), SGU(QwenIndexPageSlots(c))
	};
	uint32_t sid = c->index_heads == 4u
		? QWENSKL2_index_score_sharded_h4_256 : QWENSKL2_index_score_sharded_gen_256;
	STG_GPU(QwenSkl2LaunchArgs(sid, SLA2((s->index_local_stride + QH_THREADS - 1u) / QH_THREADS, rows, QH_THREADS, st, sa,
		14u)));
	STG_GPU(QwenSkl2_index_local_topk_pack_256(
		S1D(rows, st), view->shard.degree, view->shard.rank, view->shard.grain,
		s->index_scores, s->index_local_stride, step->sequence_of_row, step->context_length,
		step->positions, s->index_local_selected, s->index_candidates, c->index_ratio, idx_b));
	STG_OK(CudaStageLaunched());
	STG_OK(CudaStageRoundNoWire(
		base, st, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		rows, idx_b * 4u, s->index_candidates, s->index_gathered));
	STG_GPU(QwenSkl2_index_gathered_select_mask_256(
		S1D(rows, st), s->index_gathered, (uint32_t)((uint64_t)rows * idx_b),
		base->tp_degree, step->sequence_of_row, step->context_length, step->positions,
		s->index_mask, s->index_mask_words, c->index_ratio, idx_b));
	return CudaStageLaunched();
}

static inline SparkStatus QwIdxSel(
	QwenHybridState *s, const QwenHybridLayer *l,
	const SparkStageRunnerStep *step, SparkGpuStream st, uint32_t flags)
{
	if ( (flags & 2u) != 0u ) return SPARK_STATUS_OK;
	const QwenHybridConfig *c = QwenCfg(s);
	const CudaStageState *base = QwenBaseC(s);
	uint32_t rows = step->rows, deg = base->tp_degree, idx_b = QwenIndexBlocks(c);
	const LmKvShardView *view = &s->index_views[l->kv_index];
	bool pu = (flags & 1u) != 0u;
	uint32_t tot_b = (pu ? step->gather_context : 0u) / c->index_ratio,
		max_l = tot_b > idx_b ? SparkKvShardGatherKeys(view->shard, tot_b) : 0u;
	uint64_t cand_cap = (uint64_t)base->max_rows * idx_b * 8u,
		gath_cap = (uint64_t)deg * cand_cap;
	uint64_t pack_b = (uint64_t)max_l * c->index_dim * 2u,
		keys_b = ((uint64_t)deg * pack_b + 63u) & ~(uint64_t)63u;
	uint64_t score_f = gath_cap > keys_b ? (gath_cap - keys_b) / 4u : 0u;
	bool cap_ok = max_l && max_l <= base->max_rows && pack_b <= cand_cap && score_f >= tot_b,
		dim_ok = c->index_dim <= c->hidden && ((c->index_heads * c->index_dim) & 7u) == 0u;
	if ( pu && tot_b > idx_b && cap_ok && dim_ok )
	{
		const QwenHybridFrame f = { step, st };
		uint32_t meta[3] = { tot_b, max_l, (uint32_t)(score_f / tot_b) };
		return QwIdxSelGathered(s, l, &f, meta);
	}
	(void)rows;
	return QwIdxSelSharded(s, l, step, st);
}

#define QwenIndexSelect(s, l, step, st, pu, hd) \
	QwIdxSel((s), (l), (step), (st), ((pu) ? 1u : 0u) | ((hd) ? 2u : 0u))

typedef struct QwenScanCtx
{
	QwenPrefillSeqPlan *plan;
	uint32_t grain, degree, max_seq_rows, max_seq_prior, max_seq_peer, max_seq_total_ctx;
} QwenScanCtx;

static inline void QwVisitPrefill(void *v, const StagePrefillRun *r)
{
	QwenScanCtx *x = (QwenScanCtx *)v;
	QwenPrefillSeqPlan *p = x->plan;
	uint32_t idx = r->index, total = r->old_ctx + r->len, b1 = (r->old_ctx + x->grain - 1u) / x->grain,
		peerk = r->old_ctx ? (((b1 + x->degree - 1u) / x->degree) * x->grain) : 0u;
	p->seq_id[idx] = r->seq_id;
	p->row_begin[idx] = r->row0;
	p->row_len[idx] = r->len;
	p->old_ctx[idx] = r->old_ctx;
	p->prior_off[idx] = p->total_prior;
	p->peer_off[idx] = p->total_peer;
	p->peer_keys[idx] = peerk;
	p->total_prior += r->old_ctx;
	p->total_peer += peerk;
	if ( r->len > x->max_seq_rows ) x->max_seq_rows = r->len;
	if ( r->old_ctx > x->max_seq_prior ) x->max_seq_prior = r->old_ctx;
	if ( peerk > x->max_seq_peer ) x->max_seq_peer = peerk;
	if ( total > x->max_seq_total_ctx ) x->max_seq_total_ctx = total;
}
