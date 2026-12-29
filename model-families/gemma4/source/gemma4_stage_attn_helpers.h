#pragma once

#define GmPrefKvTile(hd) ((hd) <= 128u ? 64u : 32u)
#define GmPrefWarps(hd) ((hd) <= 128u ? 4u : 2u)

static inline uint32_t GmPrefAttnId(uint32_t hd, uint32_t qw, bool chunked)
{
	uint32_t c = !!chunked;
	if ( hd == 128u )
	{
		static const uint32_t k128[2][2] = {
			{ GEMMA4SKL2_g4_local_prefill_attn_128_q2, GEMMA4SKL2_g4_local_prefill_attn_128_q2_c },
			{ GEMMA4SKL2_g4_local_prefill_attn_128_q4, GEMMA4SKL2_g4_local_prefill_attn_128_q4_c }
		};
		return k128[qw == 2u ? 0u : 1u][c];
	}
	if ( hd == 256u )
	{
		static const uint32_t k256[3][2] = {
			{ GEMMA4SKL2_g4_local_prefill_attn_256_q1, GEMMA4SKL2_g4_local_prefill_attn_256_q1_c },
			{ GEMMA4SKL2_g4_local_prefill_attn_256_q2, GEMMA4SKL2_g4_local_prefill_attn_256_q2_c },
			{ GEMMA4SKL2_g4_local_prefill_attn_256_q4, GEMMA4SKL2_g4_local_prefill_attn_256_q4_c }
		};
		uint32_t idx = qw == 1u ? 0u : 1u;
		return k256[qw == 4u ? 2u : idx][c];
	}
	static const uint32_t k512[2][2] = {
		{ GEMMA4SKL2_g4_local_prefill_attn_512_q1, GEMMA4SKL2_g4_local_prefill_attn_512_q1_c },
		{ GEMMA4SKL2_g4_local_prefill_attn_512_q2, GEMMA4SKL2_g4_local_prefill_attn_512_q2_c }
	};
	return k512[qw == 1u ? 0u : 1u][c];
}

typedef struct GmPrefScanCtx
{
	GemmaPrefillSeqPlan *plan;
	uint32_t window, kv_tile_align, grain, degree, max_seq_rows, max_seq_prior, max_seq_peer;
} GmPrefScanCtx;

static inline void GmVisitPrefill(void *vctx, const StagePrefillRun *r)
{
	GmPrefScanCtx *x = (GmPrefScanCtx *)vctx;
	GemmaPrefillSeqPlan *p = x->plan;
	uint32_t s = r->index;
	bool clip = x->window && r->old_ctx + 1u > x->window;
	uint32_t wb = (clip ? (r->old_ctx + 1u - x->window) : 0u) & ~(x->kv_tile_align - 1u),
		pk = r->old_ctx > wb ? r->old_ctx - wb : 0u, b0 = wb / x->grain, b1 = (r->old_ctx + x->grain - 1u) / x->grain;
	uint32_t peerk = pk ? (((b1 - b0 + x->degree - 1u) / x->degree) * x->grain) : 0u;
	p->seq_id[s] = r->seq_id;
	p->row_begin[s] = r->row0;
	p->row_len[s] = r->len;
	p->old_ctx[s] = r->old_ctx;
	p->win_begin[s] = wb;
	p->b0[s] = b0;
	p->prior_off[s] = p->total_prior;
	p->prior_keys[s] = pk;
	p->peer_off[s] = p->total_peer;
	p->peer_keys[s] = peerk;
	p->total_prior += pk;
	p->total_peer += peerk;
	if ( r->len > x->max_seq_rows ) x->max_seq_rows = r->len;
	if ( pk > x->max_seq_prior ) x->max_seq_prior = pk;
	if ( peerk > x->max_seq_peer ) x->max_seq_peer = peerk;
}

typedef struct GmAttnEnv
{
	GemmaState *s;
	const GemmaLayer *l;
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
	bool full, pw, has_gate, lin_bf16;
	uint32_t hd, kvh, heads, local_rows, width, exact, prep_flags, gate_out,
		rank_heads, group, q_first, kv_first, local_kvh, window;
} GmAttnEnv;

static inline bool GmTryDualQkv(const GmAttnEnv *e, const GemmaConfig *c)
{
	bool wave_ok = e->pw || (!e->exact && e->step->rows > 8u),
		even_n = ((e->local_rows | e->gate_out) & 1u) == 0u,
		hg_ok = !c->head_gate || e->step->rows <= 128u || e->local_rows < 640u;
	if ( !wave_ok || (c->hidden & 63u) != 0u || !even_n || !hg_ok ) return false;
	return GemmaDualDenseMma(
		(const uint16_t *)e->l->qkv, (const uint16_t *)e->l->gate, e->s->normed,
		e->s->attn_local, e->s->gate_logits, e->step->rows, c->hidden,
		e->local_rows, e->gate_out, e->stream) == LM_LAUNCH_OK;
}

static inline bool GmTryFusedQkvGate(const GmAttnEnv *e)
{
	if ( !e->has_gate || !e->lin_bf16 ) return false;
	const GemmaConfig *c = GemmaCfg(e->s);
	if ( GmTryDualQkv(e, c) ) return true;
	uint32_t rows = e->step->rows;
	if ( e->pw || (rows > 8u && !e->exact) ) return false;
	bool sp = e->local_rows <= LM_SKINNY_SPLIT_MAX_OUTPUTS && e->gate_out <= LM_SKINNY_SPLIT_MAX_OUTPUTS;
	if ( sp && rows >= 2u && c->hidden >= 2048u && (c->hidden & 7u) == 0u )
	{
		SparkGpuError err = rows <= 8u
			? Gemma4Skl2_g4_exact_split_dense_r8_b4(S1D((e->local_rows + 3u) / 4u + (e->gate_out + 3u) / 4u, e->stream),
				e->l->qkv, e->l->gate, e->s->normed, e->s->attn_local, 0, e->s->gate_logits, 0, rows, c->hidden, e->local_rows,
				e->gate_out)
			: Gemma4Skl2_g4_exact_split_dense_r16_b2(S2D((e->local_rows + 1u) / 2u + (e->gate_out + 1u) / 2u,
				(rows + 15u) / 16u, e->stream), e->l->qkv, e->l->gate, e->s->normed, e->s->attn_local, 0, e->s->gate_logits, 0,
				rows, c->hidden, e->local_rows, e->gate_out);
		return err == SPARK_GPU_SUCCESS;
	}
	bool wd = e->local_rows > LM_SKINNY_SPLIT_MAX_OUTPUTS && e->gate_out > LM_SKINNY_SPLIT_MAX_OUTPUTS;
	if ( !sp && !wd ) return false;
	const LmSkinnyDenseTarget t[2] = {
		StageBf16TgtStride(e->l->qkv, e->s->attn_local, e->local_rows),
		StageBf16TgtStride(e->l->gate, e->s->gate_logits, e->gate_out)
	};
	return LmSkinnyDenseMultiC(
		LM_FMT_BF16, t, 2u, e->s->normed, rows, c->hidden, e->stream,
		e->exact, sp ? 2u : 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u) == LM_LAUNCH_OK;
}

static inline uint32_t GmMaxChunks(const GemmaPrefillSeqPlan *plan, uint32_t kv_chunk)
{
	uint32_t max_c = 1u;
	for ( uint32_t i = 0u; i < plan->count; ++i )
	{
		uint32_t c0 = plan->win_begin[i] / kv_chunk;
		uint32_t c1 = (plan->old_ctx[i] + plan->row_len[i] - 1u) / kv_chunk + 1u;
		if ( c1 > c0 && c1 - c0 > max_c ) max_c = c1 - c0;
	}
	return max_c;
}

static inline SparkStatus GmPrefillMerge(
	const GmAttnEnv *e, const GemmaPrefillSeqPlan *plan, const uint32_t cfg_u[4], uint32_t max_rows)
{
	static const uint32_t kMerge[3] = {
		GEMMA4SKL2_g4_local_prefill_merge_128,
		GEMMA4SKL2_g4_local_prefill_merge_256,
		GEMMA4SKL2_g4_local_prefill_merge_512
	};
	const SparkGpuArg m[13] = {
		SGP(e->s->received), SGP(e->step->positions), SGB(plan, 2572u, 4u), SGP(e->s->gate_logits),
		SGU(e->step->rows), SGU(e->rank_heads), SGU(e->window), SGU(cfg_u[0]), SGU(cfg_u[1]),
		SGF(GemmaCfg(e->s)->attention_scale), SGU(cfg_u[2]), SGU(cfg_u[3]), SGP(e->s->merged)
	};
	STG_GPU(Gemma4Skl2LaunchArgs(
		kMerge[GemmaHdIdx(e->hd)], e->rank_heads, max_rows, plan->count,
		e->hd / 2u, 1u, 0u, e->stream, m, 13u));
	return SPARK_STATUS_OK;
}

static inline void GmPackPrefAttnArgs(
	const GmAttnEnv *e, const GemmaPrefillSeqPlan *plan, const uint32_t cfg_u[4], bool sk, SparkGpuArg a[19])
{
	const GemmaConfig *c = GemmaCfg(e->s);
	const SparkGpuArg tmp[19] = {
		SGP(e->s->query), SGP((uint16_t *)e->s->send), SGP(e->s->slot), SGP(e->step->positions),
		SGB(plan, 2572u, 4u), SGU(e->step->rows), SGU(e->rank_heads), SGU(e->q_first),
		SGU(e->group), SGU(e->kv_first), SGU(e->window), SGF(c->attention_scale),
		SGP(sk ? 0 : e->s->gate_logits), SGU(sk ? 0u : cfg_u[2]), SGU(sk ? 0u : cfg_u[3]),
		SGP(sk ? 0 : e->s->merged), SGU(sk ? cfg_u[0] / GmPrefKvTile(e->hd) : 0u), SGU(sk ? cfg_u[1] : 1u),
		SGP(sk ? e->s->received : 0)
	};
	memcpy(a, tmp, sizeof(tmp));
}

static inline SparkStatus GmLaunchPrefill(
	const GmAttnEnv *e, const GemmaPrefillSeqPlan *plan,
	uint32_t max_rows, bool fuse_gate, uint64_t cap_b)
{
	const GemmaConfig *c = GemmaCfg(e->s);
	uint32_t hd = e->hd, kv_chunk = hd == 512u ? 1024u : (hd == 256u ? 256u : 512u),
		g_stride = c->head_gate ? GemmaGateRows(c, e->full) : (e->rank_heads * hd);
	uint32_t max_c = GmMaxChunks(plan, kv_chunk);
	uint64_t need = (uint64_t)max_c * GemmaBaseC(e->s)->max_rows * e->rank_heads * (hd + 2u) * 4u;
	bool sk = max_c > 1u && need <= cap_b;
	uint32_t gm = c->output_gate ? 1u : 0u;
	if ( !gm && c->head_gate ) gm = 2u;
	uint32_t cfg_u[4] = { kv_chunk, max_c, g_stride, fuse_gate ? gm : 0u };
	uint32_t z_mult = plan->count * (sk ? max_c : 1u),
		qw = GemmaPrefQWarps(hd, max_rows, e->rank_heads * z_mult, GmPrefWarps(hd), e->step->multiprocessors);
	uint32_t vw = hd <= 128u ? 1u : (hd / 128u), tile = GmPrefKvTile(hd),
		sh = 4u * tile * hd + (vw > 1u ? qw * vw * (tile / 2u) * 128u : 0u);
	SparkGpuArg a[19];
	GmPackPrefAttnArgs(e, plan, cfg_u, sk, a);
	uint32_t qb = (max_rows + qw * 16u - 1u) / (qw * 16u);
	STG_GPU(Gemma4Skl2LaunchArgs(
		GmPrefAttnId(hd, qw, sk), e->rank_heads, qb, z_mult, qw * vw * 32u, 1u, sh, e->stream, a, 19u));
	return sk ? GmPrefillMerge(e, plan, cfg_u, max_rows) : SPARK_STATUS_OK;
}

static inline SparkStatus GmPriorKvSync(
	const GmAttnEnv *e, const LmKvShardView *view,
	const GmPrefScanCtx *scan, uint32_t a2a_u, uint64_t a2a_s)
{
	const GemmaPrefillSeqPlan *plan = scan->plan;
	if ( !plan->total_prior ) return SPARK_STATUS_OK;
	uint32_t deg = GemmaBaseC(e->s)->tp_degree;
	uint16_t *kv_prior = (uint16_t *)e->s->send;
	if ( deg == 1u )
	{
		STG_GPU(Gemma4Skl2_g4_prior_kv_direct_256(
			(scan->max_seq_prior + 7u) / 8u, e->local_kvh, plan->count, 0u, 1u, e->stream,
			view, e->step->sequence_of_row, plan, e->kv_first, e->local_kvh, e->kvh, e->hd >> 3u, kv_prior));
		return SPARK_STATUS_OK;
	}
	STG_GPU(Gemma4Skl2_g4_prior_kv_pack_256(
		(scan->max_seq_peer + 7u) / 8u, deg, plan->count, 0u, 1u, e->stream,
		view, e->step->sequence_of_row, plan, e->rank_heads, e->group,
		e->local_kvh, e->kvh, e->hd >> 3u, a2a_s, e->s->send));
	STG_OK(CudaStageRound(
		GemmaBaseC(e->s), e->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
		a2a_u, 0u, e->s->send, e->s->received));
	STG_GPU(Gemma4Skl2_g4_prior_kv_unpack_256(
		(scan->max_seq_peer + 7u) / 8u, deg, plan->count, 0u, 1u, e->stream,
		view->shard.degree, view->shard.grain, e->s->received, a2a_s, plan, e->local_kvh, e->hd >> 3u, kv_prior));
	return SPARK_STATUS_OK;
}

static inline SparkStatus GmRunPrefillAttn(
	const GmAttnEnv *e, const LmKvShardView *view,
	const GmPrefScanCtx *scan, const uint64_t a2a[3], bool fuse_gate)
{
	static const uint32_t kPrepLoc[3] = {
		GEMMA4SKL2_g4_attn_prep_store_local_128,
		GEMMA4SKL2_g4_attn_prep_store_local_256,
		GEMMA4SKL2_g4_attn_prep_store_local_512
	};
	const GemmaConfig *c = GemmaCfg(e->s);
	const float *inv = e->full ? e->s->full_inv_freq : e->s->full_inv_freq + (c->full_dim / 2u);
	const void *ptrs[7] = {
		e->s->attn_gathered, c->qk_norm_weighted ? e->l->q_norm : 0, c->qk_norm_weighted ? e->l->k_norm : 0,
		e->step->positions, e->step->positions, e->step->sequence_of_row, inv
	};
	uint32_t uvals[11] = {
		e->step->rows, e->heads, e->kvh, c->tp_degree, e->local_rows >> 3u, e->q_first, e->rank_heads,
		e->kv_first, e->local_kvh, e->full ? GemmaFullRopeWidth(c) : e->hd, e->full ? c->full_rope_pairs : 0u
	};
	SparkGpuArg pa[25];
	StagePackPtrs(pa, ptrs, 7u);
	pa[7] = SGB(view, 56u, 8u);
	pa[8] = SGP(e->s->query);
	pa[9] = SGP(e->s->slot);
	StagePackU32s(pa + 10, uvals, 11u);
	pa[21] = SGF(c->norm_epsilon);
	pa[22] = SGF(c->query_multiply);
	pa[23] = SGF(e->full ? c->full_rope_scale : 1.0f);
	pa[24] = SGU(e->prep_flags);
	CudaStageRowState(GemmaBaseC(e->s), e->l->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	const SparkGpuError pe = Gemma4Skl2LaunchArgs(kPrepLoc[GemmaHdIdx(e->hd)], SLA1(e->step->rows, 128u, e->stream, pa,
		25u));
	CudaStageRowState(GemmaBaseC(e->s), e->l->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	STG_GPU(pe);
	STG_OK(GmPriorKvSync(e, view, scan, (uint32_t)a2a[0], a2a[1]));
	return GmLaunchPrefill(e, scan->plan, scan->max_seq_rows, fuse_gate, a2a[2]);
}

static inline SparkGpuError GmPrepDecodeFallback(const GmAttnEnv *e, const LmKvShardView *view)
{
	static const uint32_t kPrep[3] = {
		GEMMA4SKL2_g4_attn_prep_store_128,
		GEMMA4SKL2_g4_attn_prep_store_256,
		GEMMA4SKL2_g4_attn_prep_store_512
	};
	const GemmaConfig *c = GemmaCfg(e->s);
	const float *inv = e->full ? e->s->full_inv_freq : e->s->full_inv_freq + (c->full_dim / 2u);
	bool qkw = c->qk_norm_weighted != 0u;
	const void *ptrs[7] = {
		e->s->attn_gathered, qkw ? e->l->q_norm : 0, qkw ? e->l->k_norm : 0,
		e->step->positions, e->step->tree ? e->step->slots : e->step->positions,
		e->step->sequence_of_row, inv
	};
	uint32_t uvals[7] = {
		e->step->rows, e->heads, e->kvh, c->tp_degree, e->local_rows >> 3u,
		e->full ? GemmaFullRopeWidth(c) : e->hd, e->full ? c->full_rope_pairs : 0u
	};
	SparkGpuArg pa[20];
	StagePackPtrs(pa, ptrs, 7u);
	pa[7] = SGB(view, 56u, 8u);
	pa[8] = SGP(e->s->query);
	StagePackU32s(pa + 9, uvals, 7u);
	pa[16] = SGF(c->norm_epsilon);
	pa[17] = SGF(c->query_multiply);
	pa[18] = SGF(e->full ? c->full_rope_scale : 1.0f);
	pa[19] = SGU(e->prep_flags);
	uint32_t warps = GM_THREADS / LM_WARP_LANES;
	return Gemma4Skl2LaunchArgs(kPrep[GemmaHdIdx(e->hd)], SLA2((e->heads + 2u * e->kvh + warps - 1u) / warps,
		e->step->rows, GM_THREADS, e->stream, pa, 20u));
}

static inline bool GmTryExactGateOut(const GmAttnEnv *e)
{
	const GemmaConfig *c = GemmaCfg(e->s);
	uint32_t rows = e->step->rows;
	bool fast_r = !e->pw && (rows <= 8u || e->exact),
		fast_w = e->width >= 256u && e->width <= 1024u && (e->width & 7u) == 0u;
	if ( !e->lin_bf16 || !fast_r || !fast_w ) return false;
	static const uint32_t kGateId[3] = {
		GEMMA4SKL2_g4_exact_gate_out_r1, GEMMA4SKL2_g4_exact_gate_out_r4, GEMMA4SKL2_g4_exact_gate_out_r8
	};
	const SparkGpuArg a[10] = {
		SGP(e->s->merged), SGP(e->s->gate_logits), SGP(e->l->out), SGP(e->s->partial),
		SGU(rows), SGU(e->width), SGU(c->hidden), SGU(e->hd),
		SGU(e->gate_out), SGU(c->head_gate ? 1u : 0u)
	};
	uint32_t idx = rows == 1u ? 0u : (rows <= 4u ? 1u : 2u);
	return Gemma4Skl2LaunchArgs(kGateId[idx], SLA2((c->hidden + 15u) / 16u, rows <= 4u ? 1u : (rows + 7u) / 8u, 128u,
		e->stream, a, 10u)) == SPARK_GPU_SUCCESS;
}

static inline SparkStatus GmFinishAttnOut(const GmAttnEnv *e, bool gate_done, bool gate_applied)
{
	const GemmaConfig *c = GemmaCfg(e->s);
	uint32_t rows = e->step->rows;
	if ( e->has_gate && !gate_applied )
	{
		uint32_t gc = c->output_gate ? e->s->linear_codec : SPARK_WEIGHT_CODEC_BF16;
		if ( !gate_done )
		{
			STG_LM(GemmaProject(
				gc, e->l->gate, e->l->gate_s, e->s->normed, e->s->gate_logits,
				0, rows, c->hidden, e->gate_out, e->step, e->stream));
		}
		if ( GmTryExactGateOut(e) ) return SPARK_STATUS_OK;
		SparkGpuError ge = c->output_gate
			? Gemma4Skl2_g4_output_gate_round_256(S1D(rows, e->stream), e->s->merged, e->s->gate_logits, e->width)
			: Gemma4Skl2_g4_head_gate_bcast_128(S1D(rows, e->stream), e->s->merged, e->s->gate_logits, e->width / e->hd, e->hd,
				e->gate_out);
		STG_GPU(ge);
	}
	STG_LM(GemmaProject(
		e->s->linear_codec, e->l->out, e->l->out_s, e->s->merged,
		e->s->partial, 0, rows, e->width, c->hidden, e->step, e->stream));
	return SPARK_STATUS_OK;
}

static inline GmAttnEnv GmBuildAttnEnv(
	GemmaState *s, const SparkStageRunnerStep *step, SparkGpuStream stream, const GemmaLayer *l, bool full)
{
	const GemmaConfig *c = GemmaCfg(s);
	const CudaStageState *base = GemmaBaseC(s);
	uint32_t deg = base->tp_degree, hd = full ? c->full_dim : c->sliding_dim,
		kvh = full ? c->full_kv_heads : c->sliding_kv_heads, heads = full ? c->full_heads : c->sliding_heads,
		qw = full ? GemmaFullQ(c) : GemmaSlidingQ(c), fused = full ? GemmaFullFused(c) : GemmaSlidingFused(c),
		rh = heads / deg, grp = heads / kvh;
	uint32_t q0 = base->tp_rank * rh,
		kv0 = q0 / grp;
	return (GmAttnEnv){
		s, l, step, stream, full, CudaStagePrefillWave(step), c->output_gate || c->head_gate,
		s->linear_codec == SPARK_WEIGHT_CODEC_BF16, hd, kvh, heads, fused / deg, qw / deg,
		!step->commit, (((uint32_t)!!c->qk_norm_weighted) | (!!c->norm_round_first << 1u) | (!!c->value_norm << 2u) |
		((uint32_t)(full && c->key_is_value) << 3u) |
		((uint32_t)(!full || c->full_rope) << 4u) | ((uint32_t)!!c->skip_qk_norm << 5u)),
		c->output_gate ? (qw / deg) : GemmaGateRows(c, full),
		rh, grp, q0, kv0, (q0 + rh - 1u) / grp - kv0 + 1u, full ? 0u : l->window
	};
}

static inline bool GmBuildPrefillPlan(
	const GmAttnEnv *e, const LmKvShardView *view, GemmaPrefillSeqPlan *plan, GmPrefScanCtx *scan, uint64_t a2a[3])
{
	uint32_t deg = GemmaBaseC(e->s)->tp_degree;
	uint64_t unit_b = (uint64_t)GemmaCfg(e->s)->hidden * 2u,
		cap_b = (uint64_t)deg * e->s->record_stride * 4u;
	memset(plan, 0, sizeof(*plan));
	*scan = (GmPrefScanCtx){ plan, e->window, GmPrefKvTile(e->hd), view->shard.grain, deg, 0u, 0u, 0u };
	if ( !e->pw || (e->hd % 64u) != 0u || (deg > 1u && (e->heads % deg) != 0u) ) return false;
	if ( deg > 1u && (e->group % e->rank_heads) != 0u && (e->rank_heads % e->group) != 0u ) return false;
	if ( !StageScanPrefill(e->step, GM_PREFILL_MAX_SEQS, &plan->count, GmVisitPrefill, scan) ) return false;
	uint64_t peer_b = (uint64_t)plan->total_peer * e->local_kvh * e->hd * 4u;
	uint32_t a2a_u = (deg > 1u && plan->total_prior) ? (uint32_t)((peer_b + unit_b - 1u) / unit_b) : 0u;
	a2a[0] = a2a_u;
	a2a[1] = (uint64_t)a2a_u * unit_b;
	a2a[2] = cap_b;
	return (uint64_t)deg * a2a[1] <= cap_b && (uint64_t)e->local_kvh * plan->total_prior * e->hd * 4u <= cap_b;
}

static inline SparkStatus GemmaAttention(
	GemmaState *s, const SparkStageRunnerStep *step, SparkGpuStream stream, const GemmaLayer *l, bool full)
{
	const GemmaConfig *c = GemmaCfg(s);
	const CudaStageState *base = GemmaBaseC(s);
	const GmAttnEnv e = GmBuildAttnEnv(s, step, stream, l, full);
	uint64_t unit_b = (uint64_t)c->hidden * 2u,
		rec_b = (uint64_t)step->rows * LmGqaShardRecordFloats(e.heads, e.hd, base->tp_degree) * 4u;
	uint64_t stride = ((rec_b + unit_b - 1u) / unit_b) * (unit_b / 4u);
	STG_REQ(base->kv_attached && stride <= s->record_stride, SPARK_STATUS_INVALID_ARGUMENT);
	bool gate_done = GmTryFusedQkvGate(&e);
	if ( !gate_done )
	{
		STG_LM(GemmaProject(
			s->linear_codec, l->qkv, l->qkv_s, s->normed, s->attn_local,
			0, step->rows, c->hidden, e.local_rows, step, stream));
	}
	STG_OK(CudaStageAllGather(base, stream, step->rows, e.local_rows, c->hidden, s->attn_local, s->attn_gathered));
	const LmKvShardView *view = full ? &s->full_views[l->kv_index] : &s->sliding_views[l->kv_index];
	GemmaPrefillSeqPlan plan;
	GmPrefScanCtx scan;
	uint64_t a2a[3];
	bool local_ok = GmBuildPrefillPlan(&e, view, &plan, &scan, a2a),
		gate_applied = local_ok && e.has_gate && gate_done;
	if ( local_ok ) STG_OK(GmRunPrefillAttn(&e, view, &scan, a2a, gate_applied));
	else
	{
		CudaStageRowState(GemmaBaseC(s), l->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		int32_t pd = GemmaPrepDirect(s, l, step, (uint32_t)full | (e.prep_flags << 1u), stream);
		SparkGpuError pe = pd > 0 ? SPARK_GPU_SUCCESS : (pd < 0 ? GmPrepDecodeFallback(&e, view) : SPARK_GPU_ERROR_UNKNOWN);
		CudaStageRowState(GemmaBaseC(s), l->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		STG_GPU(pe);
		STG_OK(GemmaAttnDecode(s, step, view, (uint32_t)full | (e.window << 1u), stream));
	}
	return GmFinishAttnOut(&e, gate_done, gate_applied);
}
