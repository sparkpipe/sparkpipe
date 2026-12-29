#include "dsv41_dspark_pack.h"

static SparkStatus Ds41Linear(Ds41State *st, const Ds41Matrix *m, const uint16_t *in, uint16_t *out, uint64_t ro)
{
	const uint32_t rows = (uint32_t)(ro >> 32u), outs = (uint32_t)ro;
	for ( uint32_t f = 0u; f < rows; f += DS41_LINEAR_ROWS ) {
		const uint32_t part = rows - f < DS41_LINEAR_ROWS ? rows - f : DS41_LINEAR_ROWS;
		if ( DsparkSkinnyMxfp8(m->weight, m->rows_scale, in + (uint64_t)f * m->columns,
			out + (uint64_t)f * outs, part, m->columns, outs, DS41_QDQ, st->stream) != SPARK_STATUS_OK )
			return SPARK_STATUS_INTERNAL_ERROR;
	}
	return SPARK_STATUS_OK;
}
#define DS41_LIN(st, m, outs, in, out, rows) Ds41Linear((st), (m), (in), (out), DS41_RC((rows), (outs)))
static SparkGpuError Ds41Qdq(Ds41State *st, const uint16_t *in, uint16_t *out, uint64_t rp, uint64_t pt)
{
	const uint32_t r = (uint32_t)(rp >> 32u), p = (uint32_t)rp;
	const uint32_t pw = (uint32_t)(pt >> 32u), tpm = (uint32_t)pt;
	const uint64_t blks = ((uint64_t)r * p * pw / DS41_QDQ + DSPARK_WARPS - 1u) / DSPARK_WARPS;
	const uint32_t grid = blks < 4u * st->multiprocessors ? (uint32_t)blks : 4u * st->multiprocessors;
	return DS41_DK(qdq_transpose_256, grid, 1u, DSPARK_THREADS, st->stream, DA_P(in), DSPARK_Z0, DA_P(out), DA_U32(r),
		DA_U32(p), DA_U32(pw), DA_U32(tpm));
}
#define DS41_QDQ_RUN(st, in, out, r, p, pw, tpm) \
	Ds41Qdq((st), (in), (out), DS41_RC((r), (p)), DS41_RC((pw), (tpm)))
static SparkStatus Ds41IngestRows(DsparkRingSequence *seq, uint32_t rows, void *ctx)
{
	Ds41State *st = (Ds41State *)ctx;
	SparkStatus s = DS41_QDQ_RUN(st, st->dev->taps, st->dev->taps_quant, rows, 1u, DS41_TAP_WIDTH, 0u) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	if ( s == SPARK_STATUS_OK )
		s = DS41_LIN(st, &st->main_proj, DS41_HIDDEN, st->dev->taps_quant, st->dev->main_raw, rows);
	if ( s == SPARK_STATUS_OK && DS41_DK(rms_qdq_256, rows, 1u, DSPARK_THREADS, st->stream, DSPARK_SDP(main_raw),
		DSPARK_Z0, DSPARK_Z0, DA_P(st->main_norm), DSPARK_SDP(main_quant),
		DSPARK_Z0, DA_U32(DS41_HIDDEN), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS )
		s = SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t stg = 0u; stg < DS41_STAGES && s == SPARK_STATUS_OK; stg++ ) {
		s = DS41_LIN(st, &st->stages[stg].wkv, DS41_HEAD_DIM, st->dev->main_quant, st->dev->key_raw, rows);
		if ( s == SPARK_STATUS_OK && DS41_DK(key_rows_256, rows, 1u, DSPARK_THREADS, st->stream, DSPARK_SDP(key_raw),
		DA_P(st->stages[stg].kv_norm), DSPARK_SDP(rope_inverse), DSPARK_SDP(positions),
			DA_P(seq->cache + (uint64_t)stg * DS41_STAGE_RING), DSPARK_Z0, DA_U32(DS41_HEAD_DIM), DA_U32(DS41_ROPE),
			DSPARK_F0, DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS )
			s = SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( s == SPARK_STATUS_OK && SparkGpuGetLastError() != SPARK_GPU_SUCCESS )
		s = SPARK_STATUS_INTERNAL_ERROR;
	return DsparkSettle(st->stream, s);
}
static SparkStatus Ds41Ingest(void *o, const SparkTapStreamReaderFrame *fr)
{
	Ds41State *st = (Ds41State *)o;
	return DsparkRingIngestFrame(&st->ring, DS41_TAPS, DS41_HIDDEN, DS41_INGEST_ROWS, fr, st->host->taps,
		st->host->positions, st->dev->taps, st->dev->positions, st->stream, &st->frames, &st->rows, Ds41IngestRows, st);
}
static SparkStatus Ds41AttnTail(Ds41State *st, uint32_t stg, uint32_t rg)
{
	Ds41Dev *f = st->dev;
	const Ds41Stage *d = &st->stages[stg];
	const SparkGpuStream sm = st->stream;
	const uint64_t *rp = DsparkDevPtrAddr(&f->draft.ring);
	if ( DS41_DK(attn_256, DS41_HEADS, DS41_BLOCK, DSPARK_THREADS, sm,
		DSPARK_FP(q), DSPARK_FP(kv), DA_P(rp), DSPARK_FP(draft.valid), DA_P(d->sink), DSPARK_FP(attended),
		DA_U32(stg), DA_F32(st->softmax_scale)) != SPARK_GPU_SUCCESS ||
		DS41_DK(rope_256, rg, 1u, DSPARK_THREADS, sm,
		DSPARK_FP(attended), DSPARK_Z0, DSPARK_SDP(rope_inverse), DSPARK_FP(draft.positions), DSPARK_Z0, DSPARK_Z0,
		DA_U32(DS41_BLOCK), DA_U32(DS41_HEADS), DA_F32(-1.0f), DSPARK_F0) != SPARK_GPU_SUCCESS ||
		DS41_QDQ_RUN(st, f->attended, f->grouped, DS41_BLOCK, DS41_GROUPS, DS41_GROUP_WIDTH, 1u) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	if ( DS41_DK(wo_a_256, DS41_O_RANK / DSPARK_WARPS, DS41_GROUPS, DSPARK_THREADS, sm, DA_P(d->wo_a.weight),
		DA_P(d->wo_a.rows_scale), DSPARK_FP(grouped), DSPARK_FP(projected)) != SPARK_GPU_SUCCESS ||
		DS41_QDQ_RUN(st, f->projected, f->projected_quant, DS41_BLOCK, DS41_GROUPS, DS41_O_RANK, 0u) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	return DS41_LIN(st, &d->wo_b, DS41_HIDDEN, f->projected_quant, f->attn_out, DS41_BLOCK);
}
static SparkStatus Ds41Attention(Ds41State *st, uint32_t stg)
{
	Ds41Dev *f = st->dev;
	const Ds41Stage *d = &st->stages[stg];
	const SparkGpuStream sm = st->stream;
	const uint32_t rg = (DS41_BLOCK * DS41_HEADS * (DS41_ROPE / 2u) + DSPARK_THREADS - 1u) / DSPARK_THREADS;
	SparkStatus s = DS41_LIN(st, &d->wq_a, DS41_QUERY_RANK, f->xq, f->q_raw, DS41_BLOCK);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( DS41_DK(rms_qdq_256, DS41_BLOCK, 1u, DSPARK_THREADS, sm,
		DSPARK_FP(q_raw), DSPARK_Z0, DSPARK_Z0, DA_P(d->q_norm), DSPARK_FP(q_quant), DSPARK_Z0,
		DA_U32(DS41_QUERY_RANK), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	s = DS41_LIN(st, &d->wq_b, DS41_QUERY_WIDTH, f->q_quant, f->q, DS41_BLOCK);
	if ( s == SPARK_STATUS_OK )
		s = DS41_LIN(st, &d->wkv, DS41_HEAD_DIM, f->xq, f->kv_raw, DS41_BLOCK);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( DS41_DK(rope_256, rg, 1u, DSPARK_THREADS, sm,
		DSPARK_FP(q), DSPARK_Z0, DSPARK_SDP(rope_inverse), DSPARK_FP(draft.positions), DSPARK_Z0, DSPARK_Z0,
		DA_U32(DS41_BLOCK), DA_U32(DS41_HEADS), DA_F32(1.0f), DSPARK_F0) != SPARK_GPU_SUCCESS ||
		DS41_DK(key_rows_256, DS41_BLOCK, 1u, DSPARK_THREADS, sm,
		DSPARK_FP(kv_raw), DA_P(d->kv_norm), DSPARK_SDP(rope_inverse), DSPARK_FP(draft.positions),
		DSPARK_Z0, DSPARK_FP(kv), DA_U32(DS41_HEAD_DIM), DA_U32(DS41_ROPE), DSPARK_F0,
		DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	return Ds41AttnTail(st, stg, rg);
}
static SparkStatus Ds41MoeShared(Ds41State *st, const Ds41Stage *d)
{
	Ds41Dev *f = st->dev;
	const SparkGpuStream sm = st->stream;
	const uint32_t sg = (DS41_BLOCK * DS41_MOE / DS41_QDQ + DSPARK_WARPS - 1u) / DSPARK_WARPS;
	SparkStatus s = DS41_LIN(st, &d->shared_w1, DS41_MOE, f->xq, f->shared_gate, DS41_BLOCK);
	if ( s == SPARK_STATUS_OK )
		s = DS41_LIN(st, &d->shared_w3, DS41_MOE, f->xq, f->shared_up, DS41_BLOCK);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( DS41_DK(swiglu_qdq_256, sg, 1u, DSPARK_THREADS, sm,
		DSPARK_FP(shared_gate), DSPARK_FP(shared_up), DSPARK_Z0, DSPARK_FP(shared_hidden),
		DA_U32(DS41_MOE), DA_U32(DS41_BLOCK), DA_F32(st->swiglu_limit)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	s = DS41_LIN(st, &d->shared_w2, DS41_HIDDEN, f->shared_hidden, f->shared_out, DS41_BLOCK);
	if ( s != SPARK_STATUS_OK )
		return s;
	return DS41_DK(moe_sum_256, DS41_HIDDEN / DSPARK_THREADS, DS41_BLOCK, DSPARK_THREADS, sm, DSPARK_FP(pair_down),
		DSPARK_FP(shared_out), DSPARK_FP(moe_out),
		DA_U32(DS41_HIDDEN), DSPARK_U0, DSPARK_U0, DSPARK_U0) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}
static SparkStatus Ds41Moe(Ds41State *st, uint32_t stg)
{
	Ds41Dev *f = st->dev;
	const Ds41Stage *d = &st->stages[stg];
	const SparkGpuStream sm = st->stream;
	const uint32_t pg = (DS41_PAIRS * DS41_MOE / DS41_QDQ + DSPARK_WARPS - 1u) / DSPARK_WARPS;
	if ( DS41_DK(gate_score_256, DS41_EXPERTS / DSPARK_WARPS, 1u, DSPARK_THREADS, sm, DSPARK_FP(x), DA_P(d->gate),
		DSPARK_FP(gate_scores)) != SPARK_GPU_SUCCESS ||
		DS41_DK(gate_top_160, 1u, 1u, DS41_BLOCK * DSPARK_WARP, sm,
		DSPARK_FP(gate_scores), DA_P(d->gate_bias), DA_F32(st->route_scale), DSPARK_FP(route_expert),
		DSPARK_FP(route_weight), DSPARK_FP(route_plan.expert), DSPARK_FP(route_plan.count),
		DA_P(&f->route_plan.pairs[0][0])) != SPARK_GPU_SUCCESS ||
		DS41_DK(expert_up_256, DS41_PAIRS, DS41_MOE / DS41_EXPERT_NEURONS, DSPARK_THREADS, sm, DSPARK_FP(xq),
		DA_P(d->experts), DSPARK_FP(route_plan.expert),
		DSPARK_FP(route_plan.count), DA_P(&f->route_plan.pairs[0][0]), DSPARK_FP(pair_gate),
		DSPARK_FP(pair_up)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	if ( DS41_DK(swiglu_qdq_256, pg, 1u, DSPARK_THREADS, sm,
		DSPARK_FP(pair_gate), DSPARK_FP(pair_up), DSPARK_FP(route_weight), DSPARK_FP(pair_hidden),
		DA_U32(DS41_MOE), DA_U32(DS41_PAIRS), DA_F32(st->swiglu_limit)) != SPARK_GPU_SUCCESS ||
		DS41_DK(expert_down_256, DS41_PAIRS, DS41_HIDDEN / DS41_EXPERT_NEURONS, DSPARK_THREADS, sm,
		DSPARK_FP(pair_hidden), DA_P(d->experts), DSPARK_FP(route_plan.expert),
		DSPARK_FP(route_plan.count), DA_P(&f->route_plan.pairs[0][0]), DSPARK_FP(pair_down),
		DSPARK_FP(pair_down)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	return Ds41MoeShared(st, d);
}
typedef struct Ds41MixReq {
	const uint16_t *streams;
	const float *fn, *sc, *base;
	float *pre, *post, *comb;
} Ds41MixReq;
static SparkStatus Ds41Mixes(Ds41State *st, const Ds41MixReq *r)
{
	return DSPARK_SKL2_1D(NORM, NORMSKL2_hc_sinkhorn_partial_4_256, 8u, (DS41_BLOCK + 15u) / 16u, DSPARK_THREADS,
		st->stream, DA_P(r->streams), DA_P(r->fn), DSPARK_SDP(mix_partials),
		DA_U32(DS41_HIDDEN), DA_U32(DS41_BLOCK)) == SPARK_GPU_SUCCESS &&
		DSPARK_SKL2_1D(NORM, NORMSKL2_hc_sinkhorn_row_4_32, DS41_BLOCK, 1u, DSPARK_WARP, st->stream,
		DSPARK_SDP(mix_partials), DA_P(r->sc), DA_P(r->base), DA_P(r->pre), DA_P(r->post), DA_P(r->comb),
		DA_U32(DS41_HIDDEN), DA_F32(st->epsilon), DA_U32(DS41_SINKHORN), DA_F32(st->hc_epsilon)) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}
static SparkStatus Ds41RunStageFfn(Ds41State *st, uint32_t stg, uint32_t *cur_i, const float **pre)
{
	Ds41Dev *f = st->dev;
	const Ds41Stage *d = &st->stages[stg];
	const SparkGpuStream sm = st->stream;
	uint16_t *cur = f->streams[*cur_i], *nxt = f->streams[1u - *cur_i];
	const Ds41MixReq mf = { cur, d->hc_ffn_fn, d->hc_ffn_scale, d->hc_ffn_base, f->ffn_pre[stg % 2u], f->ffn_post,
		f->ffn_comb };
	SparkStatus s = Ds41Mixes(st, &mf);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( DS41_DK(collapse_rms_qdq_256, DS41_BLOCK, 1u, DSPARK_THREADS, sm,
		DA_P(cur), DSPARK_FP(attn_pre), DA_P(d->ffn_norm), DSPARK_FP(x), DSPARK_FP(xq), DA_U32(DS41_HIDDEN),
		DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	s = Ds41Moe(st, stg);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( DS41_DK(hc_post_256, DS41_HIDDEN / DSPARK_THREADS, DS41_BLOCK, DSPARK_THREADS, sm, DSPARK_FP(moe_out),
		DA_P(cur), DSPARK_FP(ffn_post), DSPARK_FP(ffn_comb),
		DA_P(nxt), DA_U32(DS41_HIDDEN)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	*cur_i = 1u - *cur_i;
	*pre = f->ffn_pre[stg % 2u];
	return SPARK_STATUS_OK;
}
static SparkStatus Ds41RunStage(Ds41State *st, uint32_t stg, uint32_t *cur_i, const float **pre)
{
	Ds41Dev *f = st->dev;
	const Ds41Stage *d = &st->stages[stg];
	const SparkGpuStream sm = st->stream;
	uint16_t *cur = f->streams[*cur_i], *nxt = f->streams[1u - *cur_i];
	const Ds41MixReq ma = { cur, d->hc_attn_fn, d->hc_attn_scale, d->hc_attn_base, f->attn_pre, f->attn_post,
		f->attn_comb };
	SparkStatus s = Ds41Mixes(st, &ma);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( DS41_DK(collapse_rms_qdq_256, DS41_BLOCK, 1u, DSPARK_THREADS, sm,
		DA_P(cur), DA_P(*pre), DA_P(d->attn_norm), DSPARK_Z0, DSPARK_FP(xq), DA_U32(DS41_HIDDEN),
		DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	s = Ds41Attention(st, stg);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( DS41_DK(hc_post_256, DS41_HIDDEN / DSPARK_THREADS, DS41_BLOCK, DSPARK_THREADS, sm, DSPARK_FP(attn_out),
		DA_P(cur), DSPARK_FP(attn_post), DSPARK_FP(attn_comb),
		DA_P(nxt), DA_U32(DS41_HIDDEN)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	*cur_i = 1u - *cur_i;
	return Ds41RunStageFfn(st, stg, cur_i, pre);
}
static SparkStatus Ds41RunForward(Ds41State *st, uint32_t stages, const uint16_t **s_out, const float **p_out)
{
	Ds41Dev *f = st->dev;
	const SparkGpuStream sm = st->stream;
	const float *pre = f->pre_initial;
	uint32_t cur_i = 0u;
	SparkStatus s = SPARK_STATUS_OK;
	if ( DS41_DK(embed_hc4_256, DS41_BLOCK, 1u, DSPARK_THREADS, sm,
		DA_P(st->embed), DA_P(&f->draft.anchor), DA_P(&f->draft.noise), DSPARK_FP(streams[0]),
		DA_U32(DS41_HIDDEN)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t stg = 0u; stg < stages && s == SPARK_STATUS_OK; stg++ )
		s = Ds41RunStage(st, stg, &cur_i, &pre);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( s_out != 0 )
		*s_out = f->streams[cur_i];
	if ( p_out != 0 )
		*p_out = pre;
	if ( stages < DS41_STAGES )
		return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	if ( DS41_DK(collapse_rms_256, DS41_BLOCK, 1u, DSPARK_THREADS, sm,
		DSPARK_FP(streams[cur_i]), DA_P(pre), DA_P(st->final_norm), DSPARK_FP(hidden), DSPARK_FP(normed),
		DA_U32(DS41_HIDDEN), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	s = DsparkGemmF32(st->head, f->normed, f->logits, DS41_BLOCK, DS41_HIDDEN, DS41_VOCAB, st->multiprocessors, sm);
	return s != SPARK_STATUS_OK ? s : (SparkGpuGetLastError() == SPARK_GPU_SUCCESS 
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR);
}
static SparkStatus Ds41Branches(Ds41State *st, uint32_t blks, uint32_t drafts)
{
	Ds41Dev *f = st->dev;
	const SparkGpuStream sm = st->stream;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_branch_select_32, 1u, 1u, DSPARK_WARP, 0u, sm,
		DA_P(&f->draft.drafts), DSPARK_FP(picks.tokens), DSPARK_FP(picks.alt_tokens), DSPARK_FP(picks.alt_scores),
		DSPARK_FP(picks.branch_fork), DSPARK_FP(picks.branch_len), DA_P(&f->picks.branch_tokens[0][0]),
		DA_P(&f->picks.branch_scores[0][0]), DA_U32(DS41_BLOCK), DA_U32(DS41_BRANCHES), DA_U32(DS41_BRANCH_LEN),
		DA_F32(SPARK_DRAFT_TREE_DEFAULT_MIN_SCORE)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t off = 1u; off < DS41_BRANCH_LEN && off < drafts; off++ ) {
		if ( DS41_DK(branch_row_256, blks, 1u, DSPARK_THREADS, sm,
			DA_P(&f->draft.greedy), DA_P(&f->draft.inverse_temperature), DSPARK_FP(picks.branch_fork),
			DA_P(&f->picks.branch_tokens[0][0]), DSPARK_FP(picks.branch_keys), DSPARK_FP(logits),
			DA_P(st->markov_embed), DA_P(st->markov_head), DA_P(st->softmax_partials), DA_U32(off),
		DA_U32(drafts)) != SPARK_GPU_SUCCESS ||
			DS41_DK(branch_reduce_256, DS41_BRANCHES, 1u, DSPARK_THREADS, sm,
			DA_P(&f->draft.greedy), DA_P(&f->draft.inverse_temperature), DSPARK_FP(picks.branch_fork),
			DSPARK_FP(picks.branch_len), DA_P(&f->picks.branch_tokens[0][0]), DA_P(&f->picks.branch_scores[0][0]),
			DSPARK_FP(picks.branch_keys), DA_P(st->softmax_partials), DA_U32(off), DA_U32(drafts),
		DA_U32(blks)) != SPARK_GPU_SUCCESS )
			return SPARK_STATUS_INTERNAL_ERROR;
	}
	return SPARK_STATUS_OK;
}
static SparkStatus Ds41HeadSteps(Ds41State *st, uint32_t greedy, uint32_t blks)
{
	Ds41Dev *f = st->dev;
	const SparkGpuStream sm = st->stream;
	for ( uint32_t step = 0u; step < DS41_BLOCK; step++ ) {
		if ( DS41_DK(markov_row_256, blks, 1u, DSPARK_THREADS, sm,
			DA_P(&f->draft.anchor), DA_P(&f->draft.greedy), DA_P(&f->draft.tree),
			DA_P(&f->draft.inverse_temperature), DSPARK_FP(picks.keys), DSPARK_FP(picks.alt_keys),
			DSPARK_FP(picks.tokens), DSPARK_FP(logits), DA_P(st->markov_embed), DA_P(st->markov_head),
			DSPARK_FP(row), DA_P(st->softmax_partials), DA_U32(step)) != SPARK_GPU_SUCCESS )
			return SPARK_STATUS_INTERNAL_ERROR;
		if ( greedy != 0u )
			continue;
		if ( Ds41TopkSample(st) != SPARK_GPU_SUCCESS ||
			DS41_DK(sample_1024, 1u, 1u, DSPARK_PICK_THREADS, sm,
			DA_P(&f->draft.seed), DSPARK_FP(draft.positions), DA_P(&f->draft.top_k),
			DA_P(&f->draft.inverse_temperature), DA_P(&f->draft.nucleus), DSPARK_FP(row),
			DSPARK_FP(candidates), DA_P(st->softmax_partials + (uint64_t)step * 2u * blks),
			DSPARK_FP(picks.tokens), DSPARK_FP(picks.alt_tokens), DSPARK_FP(picks.alt_scores),
			DA_U32(step), DA_U32(blks)) != SPARK_GPU_SUCCESS )
			return SPARK_STATUS_INTERNAL_ERROR;
	}
	return SPARK_STATUS_OK;
}
static SparkStatus Ds41Heads(Ds41State *st, uint32_t greedy, uint32_t drafts, uint32_t tree)
{
	Ds41Dev *f = st->dev;
	const SparkGpuStream sm = st->stream;
	const uint32_t blks = 4u * st->multiprocessors;
	if ( SparkGpuMemsetAsync(&f->picks, 0, sizeof(Ds41Picks), sm) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_IO_ERROR;
	if ( Ds41HeadSteps(st, greedy, blks) != SPARK_STATUS_OK )
		return SPARK_STATUS_INTERNAL_ERROR;
	if ( DS41_DK(confidence_256, DS41_BLOCK, 1u, DSPARK_THREADS, sm,
		DA_P(&f->draft.anchor), DA_P(&f->draft.greedy), DA_P(&f->draft.tree),
		DSPARK_FP(picks.keys), DSPARK_FP(picks.alt_keys), DSPARK_FP(picks.tokens), DSPARK_FP(picks.scores),
		DSPARK_FP(picks.alt_tokens), DSPARK_FP(picks.alt_scores), DSPARK_FP(hidden), DA_P(st->markov_embed),
		DA_P(st->confidence), DA_P(st->softmax_partials), DA_U32(blks)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	if ( tree != 0u && drafts >= 2u && Ds41Branches(st, blks, drafts) != SPARK_STATUS_OK )
		return SPARK_STATUS_INTERNAL_ERROR;
	if ( SparkGpuMemcpyAsync(&st->host->picks, &f->picks, sizeof(Ds41Picks), SPARK_GPU_COPY_DEVICE_TO_HOST,
		sm) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_IO_ERROR;
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}
typedef struct Ds41DraftReq {
	const DsparkRingSequence *seq;
	uint64_t pos;
	uint32_t anchor, tree, drafts;
	const SparkRowSampling *samp;
} Ds41DraftReq;
static SparkStatus Ds41FillDraft(Ds41State *st, const Ds41DraftReq *r)
{
	if ( !st || !r || r->anchor >= DS41_VOCAB || r->pos > UINT32_MAX - DS41_BLOCK )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( !st->host )
		return SPARK_STATUS_INVALID_ARGUMENT;
	Ds41Draft *d = &st->host->draft;
	memset(d, 0, sizeof(*d));
	d->ring = r->seq->cache;
	for ( uint32_t i = 0u; i < DS41_BLOCK; i++ )
		d->positions[i] = (uint32_t)(r->pos + i);
	for ( uint32_t sl = 0u; sl < DS41_WINDOW; sl++ ) {
		const int64_t h = r->seq->positions[sl];
		d->valid[sl] = h >= 0 && h < (int64_t)r->pos && h >= (int64_t)r->pos - (int64_t)DS41_WINDOW ? 1u : 0u;
	}
	d->anchor = r->anchor;
	d->noise = st->noise_token;
	d->greedy = r->samp->inverse_temperature > 0.0f ? 0u : 1u;
	d->tree = r->tree;
	d->drafts = r->drafts;
	d->seed = r->samp->seed;
	d->inverse_temperature = r->samp->inverse_temperature;
	d->nucleus = r->samp->nucleus < 1.0f ? r->samp->nucleus : 0.0f;
	d->top_k = r->samp->top_k;
	return SPARK_STATUS_OK;
}
static SparkStatus Ds41Prepare(Ds41State *st, const DsparkRingSequence *seq, uint32_t anchor, uint64_t pos,
	const SparkRowSampling *samp)
{
	const Ds41DraftReq dr = { seq, pos, anchor, 1u, DS41_BLOCK, samp };
	SparkStatus s = Ds41FillDraft(st, &dr);
	if ( s != SPARK_STATUS_OK )
		return s;
	return SparkGpuMemcpyAsync((&st->dev->draft), (&st->host->draft), sizeof(Ds41Draft),
		SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}
static SparkStatus Ds41Close(void *o)
{
	Ds41State *st = (Ds41State *)o;
	if ( st == 0 )
		return SPARK_STATUS_OK;
	void *bufs[] = { st->dev, st->rings };
	void *hbufs[] = { st->host };
	return SparkDraftStageClose(st, st->stream, &st->graphs, 0, bufs, 2u, hbufs, 1u, st->pack, &st->ring, 0);
}
static SparkStatus Ds41InitCb(void *o, const SparkDrafterModuleLane *l)
{
	Ds41State *st = (Ds41State *)o;
	SparkStatus s = Ds41Weights(st, l->pack_path);
	if ( s == SPARK_STATUS_OK )
		s = Ds41Scratch(st, l->context_bytes);
	return s == SPARK_STATUS_OK ? Ds41Tables(st) : s;
}
SPARK_DRAFT_STAGE_RING_OPEN(Ds41, Ds41State, DS41_RING_BYTES,
	"lane %s: the pack %s is not a DeepSeek V4.1 Flash DSpark pack this module reads", Ds41Close, Ds41InitCb)
static SparkStatus Ds41CopyCb(DsparkRingSequence *d, const DsparkRingSequence *src, uint32_t slot, uint32_t n,
	void *ctx)
{
	Ds41State *st = (Ds41State *)ctx;
	const size_t b = (size_t)n * DS41_HEAD_DIM * sizeof(uint16_t);
	for ( uint32_t stg = 0u; stg < DS41_STAGES; stg++ ) {
		const uint64_t off = (uint64_t)stg * DS41_STAGE_RING + (uint64_t)slot * DS41_HEAD_DIM;
		if ( SparkGpuMemcpyAsync(d->cache + off, src->cache + off, b, SPARK_GPU_COPY_DEVICE_TO_DEVICE,
		st->stream) != SPARK_GPU_SUCCESS )
			return SPARK_STATUS_IO_ERROR;
	}
	return SPARK_STATUS_OK;
}
typedef struct Ds41ReplayCtx {
	Ds41State *state;
	uint32_t greedy, drafts, tree;
} Ds41ReplayCtx;
static SparkStatus Ds41ReplayCb(void *o)
{
	Ds41ReplayCtx *rc = (Ds41ReplayCtx *)o;
	Ds41State *st = rc->state;
	if ( SparkGpuMemcpyAsync((&st->dev->draft), (&st->host->draft), sizeof(Ds41Draft),
		SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_IO_ERROR;
	SparkStatus s = Ds41RunForward(st, DS41_STAGES, (const uint16_t **)0, (const float **)0);
	return s == SPARK_STATUS_OK ? Ds41Heads(st, rc->greedy, rc->drafts, rc->tree) : s;
}
static SparkStatus Ds41Propose(
	void *o, const SparkDraftServerRequest *req, SparkDraftBridgeNode *nodes, uint32_t cap, uint32_t *count)
{
	Ds41State *st = (Ds41State *)o;
	DsparkRingSequence *seq = 0;
	SparkDraftProposePlan plan;
	const uint64_t first = req->position > DS41_WINDOW ? req->position - DS41_WINDOW : 0u;
	SparkStatus s = SparkDraftStageProposeRingBegin(&st->ring, req, first, DS41_BLOCK, cap,
		st->stream, Ds41CopyCb, st, &seq, &plan, count);
	if ( s != SPARK_STATUS_OK )
		return s;
	const uint32_t greedy = req->sampling.inverse_temperature > 0.0f ? 0u : 1u;
	const Ds41DraftReq dr = { seq, req->position, req->anchor_token_id, plan.tree, plan.drafts, &req->sampling };
	s = Ds41FillDraft(st, &dr);
	if ( s == SPARK_STATUS_OK ) {
		Ds41ReplayCtx rc = { st, greedy, plan.drafts, plan.tree };
		const uint64_t key = ((uint64_t)greedy << 32u) | ((uint64_t)plan.tree << 16u) | (uint64_t)plan.drafts;
		s = SparkDrafterGraphRun(&st->graphs, st->stream, key, Ds41ReplayCb, &rc);
	}
	s = DsparkSettle(st->stream, s);
	if ( s != SPARK_STATUS_OK )
		return s;
	const Ds41Picks *p = (&st->host->picks);
	*count = DsparkPackMarkovTree(req->anchor_token_id, plan.source, p->tokens, p->scores, p->alt_tokens,
		p->alt_scores, p->branch_fork, p->branch_len, &p->branch_tokens[0][0], &p->branch_scores[0][0],
		DS41_BRANCHES, DS41_BRANCH_LEN, plan.tree, plan.drafts, plan.requested, plan.limit, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}
SPARK_DRAFT_STAGE_EXPORT(ds41, "dsv41-dspark", Ds41Open, Ds41Ingest, Ds41Propose, Ds41Close)
__attribute__((visibility("default"))) SparkStatus spark_dsv41_dspark_ring(
	void *o, uint64_t id, uint16_t *k, int64_t *pos)
{
	Ds41State *st = (Ds41State *)o;
	const DsparkRingSequence *seq = st != 0 ? DsparkRingLive(&st->ring, id) : 0;
	if ( seq == 0 || k == 0 || pos == 0 )
		return SPARK_STATUS_NOT_FOUND;
	memcpy(pos, seq->positions, (size_t)DS41_WINDOW * sizeof(int64_t));
	return DsparkReadback(k, seq->cache, DS41_RING_BYTES);
}
#define DS41_DIAG_EXPORTS(FWD_FN, TRC_FN) \
	__attribute__((visibility("default"))) SparkStatus FWD_FN( \
		void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint16_t *h, float *logits, uint64_t *ns) \
	{ \
		Ds41State *st = (Ds41State *)o; \
		const DsparkRingSequence *seq = st != 0 ? DsparkRingLive(&st->ring, id) : 0; \
		const uint64_t t0 = SparkMonotonicNs(); \
		SparkRowSampling gr; \
		if ( seq == 0 ) \
			return SPARK_STATUS_NOT_FOUND; \
		memset(&gr, 0, sizeof(gr)); \
		SparkStatus s = Ds41Prepare(st, seq, anchor, pos, &gr); \
		if ( s == SPARK_STATUS_OK ) \
			s = Ds41RunForward(st, DS41_STAGES, (const uint16_t **)0, (const float **)0); \
		s = DsparkSettle(st->stream, s); \
		if ( ns != 0 ) \
			*ns = SparkMonotonicNs() - t0; \
		if ( s == SPARK_STATUS_OK && h != 0 ) \
			s = DsparkReadback(h, st->dev->hidden, (size_t)DS41_BLOCK * DS41_HIDDEN * sizeof(uint16_t)); \
		return s == SPARK_STATUS_OK && logits != 0 \
			? DsparkReadback(logits, st->dev->logits, (size_t)DS41_BLOCK * DS41_VOCAB * sizeof(float)) : s; \
	} \
	__attribute__((visibility("default"))) SparkStatus TRC_FN( \
		void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint32_t stages, uint16_t *streams, float *pre) \
	{ \
		Ds41State *st = (Ds41State *)o; \
		const DsparkRingSequence *seq = st != 0 ? DsparkRingLive(&st->ring, id) : 0; \
		const uint16_t *sa = 0; \
		const float *pa = 0; \
		SparkRowSampling gr; \
		if ( seq == 0 || streams == 0 || pre == 0 || stages > DS41_STAGES ) \
			return SPARK_STATUS_INVALID_ARGUMENT; \
		memset(&gr, 0, sizeof(gr)); \
		SparkStatus s = Ds41Prepare(st, seq, anchor, pos, &gr); \
		if ( s == SPARK_STATUS_OK ) \
			s = Ds41RunForward(st, stages, &sa, &pa); \
		s = DsparkSettle(st->stream, s); \
		if ( s == SPARK_STATUS_OK ) \
			s = DsparkReadback(streams, sa, (size_t)DS41_BLOCK * DS41_HC_FLAT * sizeof(uint16_t)); \
		return s == SPARK_STATUS_OK ? DsparkReadback(pre, pa, (size_t)DS41_BLOCK * DS41_HC * sizeof(float)) : s; \
	}
DS41_DIAG_EXPORTS(spark_dsv41_dspark_forward, spark_dsv41_dspark_trace)
