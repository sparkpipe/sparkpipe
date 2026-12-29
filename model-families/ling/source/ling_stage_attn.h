#pragma once

static inline void LgKdaGates(
	LingState *s, const LingLayer *l, const LingFrame *f, bool replay, bool beta_fused)
{
	const LingConfig *c = LingCfg(s);
	uint32_t rows = f->step->rows;
	const void *ptrs[10] = {
		s->decay_logit, l->kda_dt_bias, l->kda_a_log, s->beta, l->kda_beta, s->normed,
		s->retention, s->write_gate, replay ? LingReplayRetention(s, l) : 0,
		replay ? LingReplayWriteGate(s, l) : 0
	};
	uint32_t uvals[5] = {
		LingKdaWidth(c), LingKdaRankHeads(c), c->hidden, rows, !!c->kda_doubled_beta
	};
	SparkGpuArg a[16];
	StagePackPtrs(a, ptrs, 10u);
	StagePackU32s(a + 10, uvals, 5u);
	a[15] = SGF(c->kda_lower_bound);
	uint32_t kid = beta_fused
		? LINGSKL2_ling_kda_gates_beta_256 : LINGSKL2_ling_kda_gates_64;
	(void)LingSkl2LaunchArgs(kid, SLA1(rows, beta_fused ? LG_THREADS : 64u, f->stream, a, 16u));
}

static inline SparkStatus LgKdaProjectRank(
	LingState *s, const LingFrame *f, const LingLayer *l, uint16_t *qkv_dst)
{
	const LingConfig *c = LingCfg(s);
	uint32_t rows = f->step->rows, kda_w = LingKdaWidth(c);
	const LmSkinnyDenseTarget t[4] = {
		StageBf16Tgt(l->kda_qkv.weight, qkv_dst, LingKdaChannels(c)),
		StageBf16Tgt(l->kda_beta, s->beta, LingKdaRankHeads(c)),
		StageBf16Tgt(l->kda_f_a.weight, s->kda_low_f, c->kda_rank),
		StageBf16Tgt(l->kda_g_a.weight, s->kda_low_g, c->kda_rank)
	};
	STG_LM(LgNormMulti(s, t, 4u, f));
	bool can_pair = !CudaStagePrefillWave(f->step) && rows <= 8u && c->kda_rank == 128u;
	if ( can_pair && !l->kda_f.scale && !l->kda_g.scale )
	{
		uint32_t bx = (kda_w + 7u) / 8u;
		SparkGpuError err = rows == 1u
			? LingSkl2_ling_kda_low_rank_pair_r1(
				S2D(bx, 2u, f->stream), l->kda_f.weight, s->kda_low_f, s->decay_logit,
				l->kda_g.weight, s->kda_low_g, s->kda_gate, rows, kda_w)
			: LingSkl2_ling_kda_low_rank_pair_r4(
				bx, (rows + 3u) / 4u, 2u, 0u, 1u, f->stream, l->kda_f.weight, s->kda_low_f,
				s->decay_logit, l->kda_g.weight, s->kda_low_g, s->kda_gate, rows, kda_w);
		STG_GPU(err);
		return SPARK_STATUS_OK;
	}
	uint32_t io[2] = { c->kda_rank, kda_w };
	STG_LM(LgLinWeight(l->kda_f, s->kda_low_f, s->decay_logit, io, f));
	STG_LM(LgLinWeight(l->kda_g, s->kda_low_g, s->kda_gate, io, f));
	return SPARK_STATUS_OK;
}

static inline SparkStatus LgKdaProject(
	LingState *s, const LingFrame *f, const LingLayer *l, uint16_t *qkv_dst, bool *beta_fused)
{
	const LingConfig *c = LingCfg(s);
	if ( c->kda_rank ) return LgKdaProjectRank(s, f, l, qkv_dst);
	uint32_t kda_ch = LingKdaChannels(c), kda_w = LingKdaWidth(c), kda_rh = LingKdaRankHeads(c);
	if ( l->kda_qkv.scale )
	{
		const LmSkinnyDenseTarget t[3] = {
			LgScaledTgt(l->kda_qkv, qkv_dst, kda_ch, c->hidden),
			LgScaledTgt(l->kda_f, s->decay_logit, kda_w, c->hidden),
			LgScaledTgt(l->kda_g, s->kda_gate, kda_w, c->hidden)
		};
		STG_LM(LgNormMultiScaled(s, t, 3u, f));
		if ( kda_rh <= 8u ) *beta_fused = true;
		else STG_LM(LgLinTgt(c, StageBf16Tgt(l->kda_beta, s->beta, kda_rh), s->normed, c->hidden, f));
		return SPARK_STATUS_OK;
	}
	const LmSkinnyDenseTarget t[4] = {
		StageBf16Tgt(l->kda_qkv.weight, qkv_dst, kda_ch),
		StageBf16Tgt(l->kda_beta, s->beta, kda_rh),
		StageBf16Tgt(l->kda_f.weight, s->decay_logit, kda_w),
		StageBf16Tgt(l->kda_g.weight, s->kda_gate, kda_w)
	};
	STG_LM(LgNormMulti(s, t, 4u, f));
	return SPARK_STATUS_OK;
}

static inline SparkStatus LgKdaSerialPrep(
	LingState *s, const LingFrame *f, const LingLayer *l, uint16_t *win, uint32_t flags)
{
	const LingConfig *c = LingCfg(s);
	const SparkStageRunnerStep *step = f->step;
	uint32_t seqs = step->sequences, kda_ch = LingKdaChannels(c), kda_w = LingKdaWidth(c),
		rsum = c->kda_conv_rounded_sum ? 1u : 0u, cblks = (kda_ch + LG_THREADS - 1u) / LG_THREADS;
	bool replay = (flags & 1u) != 0u, beta_fused = (flags & 2u) != 0u;
	if ( step->tree )
	{
		STG_GPU(LingSkl2_ling_kda_conv_split_serial_256(S2D(seqs, cblks, f->stream), win, step->recurrent_index,
			step->sequence_row_begin, 0, replay ? LingReplayQkv(s, l) : s->qkv, l->kda_conv, s->query, s->key,
			s->value, kda_ch, kda_w, seqs, step->commit, rsum, step->sequence_row_indices, step->parent_rows));
		LgKdaGates(s, l, f, replay, beta_fused);
		return SPARK_STATUS_OK;
	}
	uint32_t pf = (beta_fused ? 2u : 0u) | (rsum << 2u) | (c->kda_doubled_beta ? 8u : 0u);
	STG_GPU(LingSkl2_ling_kda_prep_serial_256(S2D(seqs, cblks + (kda_w + LG_THREADS - 1u) / LG_THREADS, f->stream),
		win, step->recurrent_index, step->sequence_row_begin, step->sequence_row_indices, s->qkv, l->kda_conv,
		s->decay_logit, l->kda_dt_bias, l->kda_a_log, s->beta, l->kda_beta, s->normed, s->query, s->key, s->value,
		s->retention, s->write_gate, replay ? LingReplayQkv(s, l) : 0, replay ? LingReplayRetention(s, l) : 0,
		replay ? LingReplayWriteGate(s, l) : 0, kda_ch, kda_w, LingKdaRankHeads(c), c->hidden, seqs, step->rows,
		step->commit, pf, c->kda_lower_bound));
	return SPARK_STATUS_OK;
}

static inline SparkStatus LgKdaConvPrep(
	LingState *s, const LingFrame *f, const LingLayer *l, uint16_t *win, uint32_t flags)
{
	const LingConfig *c = LingCfg(s);
	const SparkStageRunnerStep *step = f->step;
	uint32_t rows = step->rows, seqs = step->sequences, kda_ch = LingKdaChannels(c), kda_w = LingKdaWidth(c);
	if ( step->tree || rows <= LM_CAUSAL_CONV_SERIAL_ROWS * seqs )
		return LgKdaSerialPrep(s, f, l, win, flags);
	uint32_t rsum = c->kda_conv_rounded_sum ? 1u : 0u, cblks = (kda_ch + LG_THREADS - 1u) / LG_THREADS;
	bool replay = (flags & 1u) != 0u, beta_fused = (flags & 2u) != 0u,
		fast_pu = CudaStagePrefillUnified(step) && !replay && !beta_fused;
	if ( fast_pu && !step->sequence_row_indices && rows >= 256u )
	{
		STG_GPU(LingSkl2_ling_kda_conv_gates_prefill_256(S2D((rows + 31u) / 32u, cblks + 1u, f->stream), win,
			step->recurrent_index, s->qkv, l->kda_conv, s->decay_logit, l->kda_dt_bias, l->kda_a_log, s->beta,
			s->query, s->key, s->value, s->retention, s->write_gate, kda_ch, kda_w, LingKdaRankHeads(c), rows,
			rsum | (c->kda_doubled_beta ? 2u : 0u), c->kda_lower_bound));
		STG_GPU(LingSkl2_ling_kda_window_commit_256(S1D(cblks, f->stream), win, step->recurrent_index, s->qkv, kda_ch, rows));
		return SPARK_STATUS_OK;
	}
	uint32_t tblks = (kda_ch + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS;
	STG_GPU(LingSkl2_ling_kda_conv_split_tiled_256(S2D(seqs, tblks, f->stream), win, step->recurrent_index,
		step->sequence_row_begin, 0, s->qkv, l->kda_conv, s->query, s->key, s->value, replay ? LingReplayQkv(s, l) : 0,
		kda_ch, kda_w, seqs, step->commit, rsum, step->sequence_row_indices));
	LgKdaGates(s, l, f, replay, beta_fused);
	return SPARK_STATUS_OK;
}

static inline SparkStatus LgKdaFinishOut(LingState *s, const LingFrame *f, const LingLayer *l)
{
	const LingConfig *c = LingCfg(s);
	uint32_t rows = f->step->rows, kda_w = LingKdaWidth(c), kda_rh = LingKdaRankHeads(c);
	bool out_ok = !l->kda_out.scale || (kda_w % LG_FP8_BLOCK) == 0u;
	if ( kda_w <= 1024u && !CudaStagePrefillWave(f->step) && rows <= 8u && out_ok )
	{
		LgGateOut go = { s->kda_mixed, s->kda_gate, l->kda_norm, l->kda_out };
		return LgStagedGateOut(s, f, &go, kda_w, !!c->kda_norm_round_once);
	}
	uint32_t th = rows * kda_rh, gx = (th + 3u) / 4u;
	SparkGpuError nerr = c->kda_norm_round_once
		? LingSkl2_ling_kda_norm_gate_once_128(S1D(gx, f->stream), s->kda_mixed, s->kda_gate, l->kda_norm, kda_rh,
			c->norm_epsilon, rows)
		: LingSkl2_ling_kda_norm_gate_128(S1D(gx, f->stream), s->kda_mixed, s->kda_gate, l->kda_norm, kda_rh,
			c->norm_epsilon, rows);
	STG_GPU(nerr);
	uint32_t io[2] = { kda_w, c->hidden };
	STG_LM(LgLinWeight(l->kda_out, s->kda_mixed, s->partial, io, f));
	return SPARK_STATUS_OK;
}

static inline SparkStatus LingKda(LingState *s, const LingFrame *f, const LingLayer *l)
{
	const CudaStageState *base = LingBaseC(s);
	const LingConfig *c = LingCfg(s);
	const SparkStageRunnerStep *step = f->step;
	uint32_t rows = step->rows, kda_rh = LingKdaRankHeads(c);
	bool pw = CudaStagePrefillWave(step), replay = c->verify_rows && !step->commit;
	STG_REQ(step->commit || (c->verify_rows && rows <= c->verify_rows), SPARK_STATUS_CAPACITY_EXCEEDED);
	uint16_t *qkv_dst = (step->tree && replay) ? LingReplayQkv(s, l) : s->qkv;
	bool beta_fused = false;
	STG_OK(LgKdaProject(s, f, l, qkv_dst, &beta_fused));
	uint8_t *pool = s->kda_state + (uint64_t)l->recurrent_index * base->slots * s->kda_state_bytes;
	uint16_t *win = s->kda_window + (uint64_t)l->recurrent_index * base->slots * (s->kda_window_bytes / 2u);
	CudaStageRowState(base, l->recurrent_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	STG_OK(LgKdaConvPrep(s, f, l, win, (uint32_t)(replay) | (beta_fused ? 2u : 0u)));
	bool tr = step->tree != 0u;
	SparkGpuError derr = pw
		? LmDeltaRuleChunkLaunchC(
			c->kda_dim, pool, (uint32_t)s->kda_state_bytes, step->recurrent_index,
			step->sequence_row_begin, 0, s->query, s->key, s->value, s->retention, s->write_gate,
			s->kda_mixed, kda_rh, 1u, step->sequences, step->commit, step->sequence_row_indices, f->stream)
		: LmDeltaRuleLaunchC(
			c->kda_dim, rows, pool, (uint32_t)s->kda_state_bytes, step->recurrent_index,
			step->sequence_row_begin, 0, s->query, s->key, s->value, s->retention, s->write_gate,
			s->kda_mixed, kda_rh, 1u, step->sequences, step->commit, step->sequence_row_indices,
			f->stream, tr ? step->state_loads : 0, tr ? step->state_saves : 0, tr ? s->kda_snapshots : 0);
	STG_GPU(derr);
	CudaStageRowState(base, l->recurrent_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	return LgKdaFinishOut(s, f, l);
}

typedef struct LingScanCtx
{
	LingGqaPrefillSeqPlan *plan;
	SparkKvShard shard;
	uint32_t degree, total_ctx_sum, max_chunks;
} LingScanCtx;

static inline void LgVisitPrefill(void *vctx, const StagePrefillRun *r)
{
	LingScanCtx *x = (LingScanCtx *)vctx;
	LingGqaPrefillSeqPlan *p = x->plan;
	uint32_t idx = r->index;
	uint32_t peer_keys = (x->degree > 1u && r->old_ctx)
		? SparkKvShardGatherKeys(x->shard, r->old_ctx) : 0u;
	uint32_t nc = (r->old_ctx + r->len + 511u) / 512u;
	p->seq_id[idx] = r->seq_id;
	p->row_begin[idx] = r->row0;
	p->row_len[idx] = r->len;
	p->old_ctx[idx] = r->old_ctx;
	p->prior_off[idx] = p->total_prior;
	p->peer_off[idx] = p->total_peer;
	p->peer_keys[idx] = peer_keys;
	p->ctx_off[idx] = x->total_ctx_sum;
	p->total_prior += r->old_ctx;
	p->total_peer += peer_keys;
	x->total_ctx_sum += r->old_ctx + r->len;
	if ( nc > x->max_chunks ) x->max_chunks = nc;
}

static inline SparkStatus LgMlaProjectLora(LingState *s, const LingFrame *f, const LingLayer *l)
{
	const LingConfig *c = LingCfg(s);
	uint32_t mla_rh = LingMlaRankHeads(c), slot = LingSlot(c);
	if ( l->mla_q_a.scale && l->mla_kv_a.scale )
	{
		const LmSkinnyDenseTarget t[2] = {
			LgScaledTgt(l->mla_q_a, s->mla_q_resid, c->q_lora, c->hidden),
			LgScaledTgt(l->mla_kv_a, s->mla_kv, slot, c->hidden)
		};
		STG_LM(LgNormMultiScaled(s, t, 2u, f));
	}
	else
	{
		uint32_t qa_io[2] = { c->hidden, c->q_lora };
		uint32_t kv_io[2] = { c->hidden, slot };
		STG_LM(LgLinWeight(l->mla_q_a, s->normed, s->mla_q_resid, qa_io, f));
		STG_LM(LgLinWeight(l->mla_kv_a, s->normed, s->mla_kv, kv_io, f));
	}
	STG_LM(LgLinTgt(c, StageBf16Tgt(l->mla_gate, s->mla_gate, mla_rh), s->normed, c->hidden, f));
	SparkGpuError qerr = c->norm_round_first
		? LingSkl2_fused_residual_rmsnorm_f32_round_pdl_bf16x8(S1D(f->step->rows, f->stream), s->mla_q_resid, 0,
			l->mla_q_norm, 0, s->mla_q_resid, c->q_lora, c->q_lora, c->norm_epsilon)
		: LingSkl2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8(S1D(f->step->rows, f->stream), s->mla_q_resid, 0,
			l->mla_q_norm, 0, s->mla_q_resid, c->q_lora, c->q_lora, c->norm_epsilon);
	STG_GPU(qerr);
	uint32_t qb_io[2] = { c->q_lora, mla_rh * LingQkDim(c) };
	STG_LM(LgLinWeight(l->mla_q_b, s->mla_q_resid, s->mla_q, qb_io, f));
	return SPARK_STATUS_OK;
}

static inline SparkStatus LgMlaProject(LingState *s, const LingFrame *f, const LingLayer *l)
{
	const LingConfig *c = LingCfg(s);
	uint32_t mla_rh = LingMlaRankHeads(c), qk = LingQkDim(c), slot = LingSlot(c),
		qw = mla_rh * qk;
	if ( c->q_lora ) return LgMlaProjectLora(s, f, l);
	if ( l->mla_q.scale && l->mla_kv_a.scale )
	{
		const LmSkinnyDenseTarget t[2] = {
			LgScaledTgt(l->mla_q, s->mla_q, qw, c->hidden),
			LgScaledTgt(l->mla_kv_a, s->mla_kv, slot, c->hidden)
		};
		STG_LM(LgNormMultiScaled(s, t, 2u, f));
		STG_LM(LgLinTgt(c, StageBf16Tgt(l->mla_gate, s->mla_gate, mla_rh), s->normed, c->hidden, f));
		return SPARK_STATUS_OK;
	}
	if ( !l->mla_q.scale && !l->mla_kv_a.scale )
	{
		const LmSkinnyDenseTarget t[3] = {
			StageBf16Tgt(l->mla_q.weight, s->mla_q, qw),
			StageBf16Tgt(l->mla_kv_a.weight, s->mla_kv, slot),
			StageBf16Tgt(l->mla_gate, s->mla_gate, mla_rh)
		};
		STG_LM(LgNormMulti(s, t, 3u, f));
		return SPARK_STATUS_OK;
	}
	uint32_t q_io[2] = { c->hidden, qw };
	uint32_t kv_io[2] = { c->hidden, slot };
	STG_LM(LgLinWeight(l->mla_q, s->normed, s->mla_q, q_io, f));
	STG_LM(LgLinWeight(l->mla_kv_a, s->normed, s->mla_kv, kv_io, f));
	STG_LM(LgLinTgt(c, StageBf16Tgt(l->mla_gate, s->mla_gate, mla_rh), s->normed, c->hidden, f));
	return SPARK_STATUS_OK;
}

static inline SparkStatus LgMlaPriorKv(
	LingState *s, const LingFrame *f, const LmKvShardView *view,
	const LingGqaPrefillSeqPlan *p, uint32_t pack_u)
{
	if ( !p->total_prior ) return SPARK_STATUS_OK;
	const CudaStageState *base = LingBaseC(s);
	uint32_t deg = base->tp_degree, use_sr = p->count == 1u ? 1u : 0u;
	uint16_t *kv_all = (uint16_t *)s->attn_received;
	if ( deg <= 1u )
	{
		for ( uint32_t i = 0u; i < p->count; ++i )
		{
			if ( p->old_ctx[i] == 0u ) continue;
			STG_GPU(LingSkl2_ling_mla_direct_prior_kv_128(S1D((p->old_ctx[i] + 3u) / 4u, f->stream), view,
				f->step->sequence_of_row, kv_all, p->seq_id[i], use_sr, p->old_ctx[i], p->ctx_off[i]));
		}
		return SPARK_STATUS_OK;
	}
	for ( uint32_t i = 0u; i < p->count; ++i )
	{
		if ( p->peer_keys[i] == 0u ) continue;
		STG_GPU(LingSkl2_ling_mla_pack_prior_kv_128(S1D((p->peer_keys[i] + 3u) / 4u, f->stream), view,
			f->step->sequence_of_row, s->attn_send, p->seq_id[i], use_sr, p->old_ctx[i], p->ctx_off[i], p->peer_off[i],
			p->peer_keys[i]));
	}
	STG_OK(CudaStageRoundNoWire(
		base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		pack_u, 0u, s->attn_send, s->mla_gathered));
	uint64_t rstride = (uint64_t)pack_u * LingCfg(s)->hidden * 2u;
	for ( uint32_t i = 0u; i < p->count; ++i )
	{
		if ( p->peer_keys[i] == 0u ) continue;
		STG_GPU(LingSkl2_ling_mla_unpack_prior_kv_128(S2D((p->peer_keys[i] + 3u) / 4u, deg, f->stream), view->shard.degree,
			view->shard.grain, s->mla_gathered, rstride, kv_all, p->seq_id[i], use_sr, p->old_ctx[i], p->ctx_off[i],
			p->peer_off[i], p->peer_keys[i]));
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus LgMlaPrepLocal(
	LingState *s, const LingFrame *f, const LingLayer *l, const LingGqaPrefillSeqPlan *p)
{
	const CudaStageState *base = LingBaseC(s);
	const LingConfig *c = LingCfg(s);
	const SparkStageRunnerStep *step = f->step;
	uint32_t mla_rh = LingMlaRankHeads(c), qk = LingQkDim(c);
	const LmKvShardView *view = &s->kv_views[l->kv_index];
	uint16_t *kv_all = (uint16_t *)s->attn_received;
	uint32_t use_sr = p->count == 1u ? 1u : 0u;
	for ( uint32_t i = 0u; i < p->count; ++i )
	{
		STG_GPU(LingSkl2_ling_gather_meta_32(S1D(1u, f->stream), step->sequence_of_row, p->seq_id[i], use_sr, p->ctx_off[i],
			p->old_ctx[i] + p->row_len[i], s->gather_offset, s->gather_total_ctx));
	}
	uint32_t rf = !!c->norm_round_first;
	float l2t = log2f(c->rope_theta);
	CudaStageRowState(base, l->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	SparkGpuError perr = (mla_rh <= 7u && (c->rope / 2u) <= 32u)
		? LingSkl2_ling_mla_prep_store_local_fast_256(S1D(step->rows, f->stream), s->mla_q, s->mla_kv, l->mla_kv_norm,
			step->positions, step->sequence_of_row, view, s->mla_query, kv_all, s->gather_offset, s->gather_total_ctx, mla_rh,
			qk, c->nope, rf, c->norm_epsilon, l2t)
		: LingSkl2_ling_mla_prep_store_local_256(S2D(mla_rh + 1u, step->rows, f->stream), s->mla_q, s->mla_kv,
			l->mla_kv_norm, step->positions, step->sequence_of_row, view, s->mla_query, kv_all, s->gather_offset,
			s->gather_total_ctx, mla_rh, qk, c->nope, rf, c->norm_epsilon, l2t);
	CudaStageRowState(base, l->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	STG_GPU(perr);
	return CudaStageLaunched();
}

static inline SparkStatus LgMlaPrefill(
	LingState *s, const LingFrame *f, const LingLayer *l,
	const LingGqaPrefillSeqPlan *p, const uint32_t meta[2])
{
	const LingConfig *c = LingCfg(s);
	const SparkStageRunnerStep *step = f->step;
	uint32_t mla_rh = LingMlaRankHeads(c), slot = LingSlot(c), rec = LingRecord(c), kv_sb = LingKvSlotBytes(c);
	const LmKvShardView *view = &s->kv_views[l->kv_index];
	STG_OK(LgMlaPrepLocal(s, f, l, p));
	STG_OK(LgMlaPriorKv(s, f, view, p, meta[0]));
	SparkKvShard flat = { 1u, 0u, 1u };
	LmKvShardGatherAllView all_v;
	STG_REQ(LmKvShardGatherAllViewInitC(
		&all_v, c->page_slots, 1u, view->pages, flat, (const uint8_t *)s->attn_received,
		(uint64_t)meta[1] * kv_sb, s->gather_offset, s->gather_total_ctx) == 0, SPARK_STATUS_INTERNAL_ERROR);
	LmWeightPrefetchNote(f->stream, l->mla_uv, (uint64_t)mla_rh * c->value_dim * c->latent * 2u);
	float scale = 1.0f / sqrtf((float)LingQkDim(c));
	for ( uint32_t i = 0u; i < p->count; ++i )
	{
		uint32_t r0 = p->row_begin[i];
		STG_GPU(LmLatentGatherPrefillLaunchC(
			c->page_slots, c->page_slots * kv_sb, kv_sb, c->latent, c->rope,
			LmKvShardGatherAllToAnyView(all_v), s->mla_query + (uint64_t)r0 * mla_rh * slot,
			mla_rh, step->sequence_of_row + r0, step->context_length, step->positions + r0,
			scale, s->attn_send + (uint64_t)r0 * mla_rh * rec, p->row_len[i], f->stream));
	}
	STG_GPU(LmLatentShardMergeLaunchC(
		c->latent, s->attn_send, (uint64_t)step->rows * mla_rh * rec, 1u, mla_rh, s->mla_latent, step->rows, f->stream, 0));
	return SPARK_STATUS_OK;
}

static inline SparkStatus LgMlaPrefRows(LingState *s, const LingFrame *f, const LmKvShardView *v, uint64_t ps)
{
	const CudaStageState *b = LingBaseC(s);
	const LingConfig *c = LingCfg(s);
	const SparkStageRunnerStep *st = f->step;
	uint32_t r = st->rows, rh = LingMlaRankHeads(c), sb = LingKvSlotBytes(c);
	STG_GPU(LmLatentShardPrefillRowsLaunchC(c->page_slots, c->page_slots * sb, sb, c->latent, c->rope, 1u,
		LmKvShardToAnyView(*v), s->mla_gathered, (uint64_t)r * rh * LingSlot(c), rh, rh * v->shard.degree,
		st->sequence_of_row, st->context_length, st->positions, 1.0f / sqrtf((float)LingQkDim(c)),
		s->attn_send, ps, r, 1u, 0u, f->stream, LmLatentShardDenseC(rh, 0, 0)));
	STG_OK(CudaStageRound(b, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
		(uint32_t)(ps / (c->hidden >> 1u)), 0u, s->attn_send, s->attn_received));
	STG_GPU(LmLatentShardMergeLaunchC(c->latent, s->attn_received, ps, b->tp_degree, rh,
		s->mla_latent, r, f->stream, 0));
	return SPARK_STATUS_OK;
}

static inline SparkStatus LgMlaDecode(
	LingState *s, const LingFrame *f, const LingLayer *l, uint64_t pstride)
{
	const CudaStageState *base = LingBaseC(s);
	const LingConfig *c = LingCfg(s);
	const SparkStageRunnerStep *step = f->step;
	uint32_t rows = step->rows, deg = base->tp_degree, mla_rh = LingMlaRankHeads(c), qk = LingQkDim(c),
		slot = LingSlot(c), kv_sb = LingKvSlotBytes(c);
	const LmKvShardView *view = &s->kv_views[l->kv_index];
	CudaStageRowState(base, l->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	SparkGpuError perr = LingSkl2_ling_mla_prep_store_256(S2D(mla_rh + 1u, rows, f->stream), s->mla_q, s->mla_kv,
		l->mla_kv_norm, step->positions, step->tree ? step->slots : step->positions, step->sequence_of_row, view,
		s->mla_query, mla_rh, qk, c->nope, !!c->norm_round_first, c->norm_epsilon, log2f(c->rope_theta));
	CudaStageRowState(base, l->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	STG_GPU(perr);
	STG_OK(CudaStageLaunched());
	STG_OK(CudaStageAllGather(base, f->stream, rows, mla_rh * slot, c->hidden, s->mla_query, s->mla_gathered));
	uint64_t qst = (uint64_t)rows * mla_rh * slot, rec_u = c->hidden >> 1u;
	float sc = 1.0f / sqrtf((float)qk);
	LmWeightPrefetchNote(f->stream, l->mla_uv, (uint64_t)mla_rh * c->value_dim * c->latent * 2u);
	if ( rows >= LM_LATENT_SHARD_PREFILL_MIN_ROWS && step->commit && !((mla_rh * deg) % LM_LATENT_SHARD_QUERIES) )
		return LgMlaPrefRows(s, f, view, pstride);
	CudaStageLatentSpec ls = { c->page_slots, c->page_slots * kv_sb, kv_sb, c->latent, c->rope, slot,
		mla_rh, mla_rh * view->shard.degree, 0u, sc, qst, pstride, rec_u, 0u, s->mla_gathered, 0, 0, 0, 0,
		s->attn_send, s->attn_received, s->mla_latent, 0, 0, 0 };
	return CudaStageLatentShardAttend(base, f, view, &ls);
}

static inline SparkStatus LgMlaFinishOut(LingState *s, const LingFrame *f, const LingLayer *l)
{
	const LingConfig *c = LingCfg(s);
	uint32_t rows = f->step->rows, mla_rh = LingMlaRankHeads(c), exact = !f->step->commit;
	bool pw = CudaStagePrefillWave(f->step);
	STG_GPU(LmPerHeadProjectChainLaunchC(
		c->latent, c->value_dim, c->latent, 0u, c->value_dim, s->mla_latent,
		l->mla_uv, s->mla_value, mla_rh, rows, f->stream, exact, !!pw));
	uint32_t vw = mla_rh * c->value_dim, th = rows * mla_rh;
	bool out_ok = !l->mla_out.scale || (vw % LG_FP8_BLOCK) == 0u;
	if ( vw <= 1024u && !pw && rows <= 8u && out_ok )
	{
		LgGateOut go = { s->mla_value, s->mla_gate, 0, l->mla_out };
		return LgStagedGateOut(s, f, &go, vw, 2u);
	}
	STG_GPU(LingSkl2_ling_mla_head_gate_128(S1D((th + 7u) / 8u, f->stream), s->mla_value, s->mla_gate, th, c->value_dim));
	uint32_t out_io[2] = { vw, c->hidden };
	STG_LM(LgLinWeight(l->mla_out, s->mla_value, s->partial, out_io, f));
	return SPARK_STATUS_OK;
}

static inline SparkStatus LingMla(LingState *s, const LingFrame *f, const LingLayer *l)
{
	const CudaStageState *base = LingBaseC(s);
	const LingConfig *c = LingCfg(s);
	const SparkStageRunnerStep *step = f->step;
	uint32_t rows = step->rows, deg = base->tp_degree, exact = !step->commit,
		mla_rh = LingMlaRankHeads(c), slot = LingSlot(c);
	bool pw = CudaStagePrefillWave(step);
	uint64_t unit_b = (uint64_t)c->hidden * 2u,
		rec_u = unit_b / 4u;
	uint64_t pstride = ((uint64_t)rows * mla_rh * LingRecord(c) + rec_u - 1u) / rec_u * rec_u;
	STG_REQ(base->kv_attached && pstride <= s->partial_stride, SPARK_STATUS_INVALID_ARGUMENT);
	STG_OK(LgMlaProject(s, f, l));
	STG_GPU(LmPerHeadProjectChainLaunchC(
		c->nope, c->latent, LingQkDim(c), 0u, slot, s->mla_q, l->mla_uk,
		s->mla_query, mla_rh, rows, f->stream, exact, !!pw));
	LingGqaPrefillSeqPlan plan;
	memset(&plan, 0, sizeof(plan));
	LingScanCtx scan = { &plan, s->kv_views[l->kv_index].shard, deg, 0u, 1u };
	bool scan_ok = pw && StageScanPrefill(step, LG_PREFILL_MAX_SEQS, &plan.count, LgVisitPrefill, &scan);
	uint32_t kv_sb = LingKvSlotBytes(c);
	uint32_t pack_u = (deg > 1u && plan.total_peer)
		? (uint32_t)(((uint64_t)plan.total_peer * kv_sb + unit_b - 1u) / unit_b) : 0u;
	uint64_t rstride = (uint64_t)pack_u * unit_b,
		rcap = (uint64_t)deg * s->partial_stride * 4u;
	bool fits = (uint64_t)scan.total_ctx_sum * kv_sb <= rcap && rstride <= rcap;
	uint64_t gcap = (uint64_t)deg * base->max_rows * mla_rh * slot * 2u;
	if ( scan_ok && fits && (uint64_t)deg * rstride <= gcap )
	{
		uint32_t meta[2] = { pack_u, scan.total_ctx_sum };
		STG_OK(LgMlaPrefill(s, f, l, &plan, meta));
	}
	else STG_OK(LgMlaDecode(s, f, l, pstride));
	return LgMlaFinishOut(s, f, l);
}

static inline SparkStatus LgGqaPriorKv(
	LingState *s, const LingFrame *f, const LmKvShardView *view,
	const LingGqaPrefillSeqPlan *p, const uint32_t m[4])
{
	const CudaStageState *base = LingBaseC(s);
	const LingConfig *c = LingCfg(s);
	uint32_t deg = base->tp_degree, sr = p->count == 1u ? 1u : 0u, kvh = c->gqa_kv_heads, grp = c->gqa_heads / kvh;
	uint16_t *kv_p = (uint16_t *)s->attn_send;
	uint64_t a2a_s = (uint64_t)m[3] * c->hidden * 2u;
	for ( uint32_t i = 0u; i < p->count; ++i )
	{
		uint32_t pk = p->peer_keys[i];
		if ( pk )
			STG_GPU(LingSkl2_ling_gqa_pack_prior_kv_128(S2D((pk + 3u) / 4u, deg, f->stream), view,
				f->step->sequence_of_row, s->attn_send, p->seq_id[i], sr, p->old_ctx[i], p->prior_off[i],
				p->peer_off[i], pk, kvh, m[0], m[2], p->total_peer, grp, a2a_s));
	}
	STG_OK(CudaStageRound(base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, m[3], 0u, s->attn_send,
		s->attn_received));
	for ( uint32_t i = 0u; i < p->count; ++i )
	{
		uint32_t pk = p->peer_keys[i];
		if ( pk )
			STG_GPU(LingSkl2_ling_gqa_unpack_prior_kv_128(S2D((pk + 3u) / 4u, deg, f->stream), view->shard.degree,
				view->shard.grain, s->attn_received, a2a_s, kv_p, p->seq_id[i], sr, p->old_ctx[i], p->prior_off[i],
				p->peer_off[i], pk, kvh, m[1], m[2], p->total_prior, p->total_peer));
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus LgGqaPrefillAttn(
	LingState *s, const LingFrame *f, const LingGqaPrefillSeqPlan *p, const uint32_t m[5])
{
	const CudaStageState *base = LingBaseC(s);
	const LingConfig *c = LingCfg(s);
	uint32_t rows = f->step->rows, rh = m[0], kv0 = m[1], q0 = base->tp_rank * rh, grp = c->gqa_heads / c->gqa_kv_heads;
	const uint16_t *kv_p = (const uint16_t *)s->attn_send;
	float sc = 1.0f / sqrtf((float)c->gqa_head_dim);
	if ( m[4] > 1u
		&& (uint64_t)m[4] * rows * rh * (c->gqa_head_dim + 2u) <= (uint64_t)base->tp_degree * s->partial_stride )
	{
		for ( uint32_t i = 0u; i < p->count; ++i )
			STG_GPU(LingSkl2_ling_gqa_local_prefill_attn_chunked_64(rh, (p->row_len[i] + 15u) / 16u, m[4], 0u, 1u,
				f->stream, s->gqa_query, kv_p, s->gqa_slot, f->step->positions, s->gqa_gate, p->row_begin[i],
				p->row_len[i], p->old_ctx[i], p->prior_off[i], p->total_prior, rows, rh, q0, grp, kv0, m[4], sc,
				s->gqa_merged, s->attn_received));
		STG_GPU(LingSkl2_ling_gqa_local_prefill_merge_gate_128(S2D(rh, rows, f->stream), s->attn_received,
			f->step->positions, s->gqa_gate, rows, rh, m[4], sc, s->gqa_merged));
		return SPARK_STATUS_OK;
	}
	for ( uint32_t i = 0u; i < p->count; ++i )
		STG_GPU(LingSkl2_ling_gqa_local_prefill_attn_64(S2D(rh, (p->row_len[i] + 15u) / 16u, f->stream), s->gqa_query,
			kv_p, s->gqa_slot, f->step->positions, s->gqa_gate, p->row_begin[i], p->row_len[i], p->old_ctx[i],
			p->prior_off[i], p->total_prior, rows, rh, q0, grp, kv0, 1u, sc, s->gqa_merged, 0));
	return SPARK_STATUS_OK;
}

static inline SparkStatus LgGqaPrefill(
	LingState *s, const LingFrame *f, const LingLayer *l,
	const LingGqaPrefillSeqPlan *p, const uint32_t m[5])
{
	const CudaStageState *base = LingBaseC(s);
	const LingConfig *c = LingCfg(s);
	uint32_t rows = f->step->rows, rh = m[0], ltv = rh * (c->gqa_head_dim >> 3u) + (LingSlot(c) >> 3u);
	const LmKvShardView *view = &s->kv_views[l->kv_index];
	CudaStageRowState(base, l->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	STG_GPU(LingSkl2_ling_gqa_prep_store_local_256(S2D((ltv + LG_THREADS - 1u) / LG_THREADS, rows, f->stream),
		s->gqa_gathered, f->step->positions, f->step->sequence_of_row, view, s->gqa_query, s->gqa_slot, rows,
		LingGqaRankFused(c) >> 3u, LingGqaWidth(c) >> 3u, c->gqa_kv_heads, base->tp_rank * rh, rh, m[1], m[2]));
	CudaStageRowState(base, l->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( p->total_prior && base->tp_degree <= 1u )
	{
		for ( uint32_t i = 0u; i < p->count; ++i )
			if ( p->old_ctx[i] != 0u )
				STG_GPU(LingSkl2_ling_gqa_direct_prior_kv_128(S2D((p->old_ctx[i] + 3u) / 4u, m[2], f->stream), view,
					f->step->sequence_of_row, (uint16_t *)s->attn_send, p->seq_id[i], p->count == 1u ? 1u : 0u,
					p->old_ctx[i], p->prior_off[i], c->gqa_kv_heads, m[1], m[2], p->total_prior));
	}
	else if ( p->total_prior ) STG_OK(LgGqaPriorKv(s, f, view, p, m));
	STG_OK(LgGqaPrefillAttn(s, f, p, m));
	STG_LM(LgLinTgt(c, StageBf16Tgt(l->gqa_out, s->partial, c->hidden), s->gqa_merged, LingGqaRankWidth(c), f));
	return SPARK_STATUS_OK;
}

static inline SparkStatus LgGqaDecode(
	LingState *s, const LingFrame *f, const LingLayer *l, uint64_t pstride)
{
	const CudaStageState *base = LingBaseC(s);
	const LingConfig *c = LingCfg(s);
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream st = f->stream;
	uint32_t rows = step->rows, gw = LingGqaWidth(c), gsb = LingKvSlotBytes(c),
		hd = c->gqa_head_dim, rw = LingGqaRankWidth(c);
	const LmKvShardView *view = &s->kv_views[l->kv_index];
	CudaStageRowState(base, l->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	STG_GPU(LingSkl2_ling_gqa_prep_store_256(S2D((((gw + LingSlot(c)) >> 3u) + LG_THREADS - 1u) / LG_THREADS, rows, st),
		s->gqa_gathered, step->tree ? step->slots : step->positions, step->sequence_of_row, view, s->gqa_query, rows,
		LingGqaRankFused(c) >> 3u, gw >> 3u, c->gqa_kv_heads));
	CudaStageRowState(base, l->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	CudaStageGqaSpec gs = { c->page_slots, c->page_slots * gsb, gsb, c->gqa_kv_heads, hd, hd, c->gqa_heads, 0u,
		(uint32_t)(pstride / (c->hidden >> 1u)), 1.0f / sqrtf((float)hd), pstride,
		s->gqa_query, s->attn_send, s->attn_received };
	STG_OK(CudaStageGqaShardAttend(base, f, view, &gs));
	STG_GPU(LmGqaShardMergeLaunchC(hd, s->attn_received, pstride, base->tp_degree, c->gqa_heads, base->tp_rank,
		s->gqa_merged, rows, st, 0));
	if ( rw <= 1024u && !CudaStagePrefillWave(step) && rows <= 8u )
		return LgStagedGateOut(s, f, &(LgGateOut){ s->gqa_merged, s->gqa_gate, 0, { l->gqa_out, 0, 0u } }, rw, 3u);
	STG_GPU(LingSkl2_ling_output_gate_256(S1D(rows, st), s->gqa_merged, s->gqa_gate, rw));
	STG_LM(LgLinTgt(c, StageBf16Tgt(l->gqa_out, s->partial, c->hidden), s->gqa_merged, rw, f));
	return SPARK_STATUS_OK;
}

static inline SparkStatus LingGqa(LingState *s, const LingFrame *f, const LingLayer *l)
{
	const CudaStageState *base = LingBaseC(s);
	const LingConfig *c = LingCfg(s);
	const SparkStageRunnerStep *step = f->step;
	uint32_t rows = step->rows, deg = base->tp_degree, gh = c->gqa_heads, hd = c->gqa_head_dim, hid = c->hidden,
		rf = LingGqaRankFused(c), rh = gh / deg, grp = gh / c->gqa_kv_heads, q0 = base->tp_rank * rh, kv0 = q0 / grp,
		lkvh = ((q0 + rh - 1u) / grp) - kv0 + 1u;
	uint64_t ub = hid * 2ULL, ru = hid >> 1u, cap = deg * s->partial_stride * 4ULL,
		pstride = (rows * (uint64_t)LmGqaShardRecordFloats(gh, hd, deg) + ru - 1u) / ru * ru;
	STG_REQ(base->kv_attached && pstride <= s->partial_stride, SPARK_STATUS_INVALID_ARGUMENT);
	LmSkinnyDenseTarget t[2] = {
		StageBf16Tgt(l->gqa_qkv, s->gqa_local, rf), StageBf16Tgt(l->gqa_gate, s->gqa_gate, LingGqaRankWidth(c))
	};
	STG_LM(LgNormMulti(s, t, 2u, f));
	STG_OK(CudaStageAllGather(base, f->stream, rows, rf, hid, s->gqa_local, s->gqa_gathered));
	LingGqaPrefillSeqPlan plan = { 0 };
	LingScanCtx scan = { &plan, s->kv_views[l->kv_index].shard, deg, 0u, 1u };
	bool g_ok = CudaStagePrefillWave(step) && hd == 128u && (grp % rh == 0u || rh % grp == 0u);
	if ( g_ok && StageScanPrefill(step, LG_PREFILL_MAX_SEQS, &plan.count, LgVisitPrefill, &scan) )
	{
		uint64_t ksb = 4ULL * hd;
		uint32_t au = (deg > 1u && plan.total_peer) ? (uint32_t)((lkvh * plan.total_peer * ksb + ub - 1u) / ub) : 0u;
		if ( lkvh * plan.total_prior * ksb <= cap && deg * au * ub <= cap )
			return LgGqaPrefill(s, f, l, &plan, (const uint32_t[5]){ rh, kv0, lkvh, au, scan.max_chunks });
	}
	return LgGqaDecode(s, f, l, pstride);
}
