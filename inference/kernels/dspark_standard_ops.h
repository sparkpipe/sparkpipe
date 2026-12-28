#ifndef SPARKPIPE_DSPARK_STANDARD_OPS_H
#define SPARKPIPE_DSPARK_STANDARD_OPS_H

static inline uint64_t DsparkStdLayerKv(const DsparkStandardConfig *c)
{
	return (uint64_t)c->kv_heads * (c->window + c->block) * c->head_dim;
}

static inline uint64_t DsparkStdPageHalf(const DsparkStandardConfig *c)
{
	return (uint64_t)c->kv_heads * c->page_positions * c->head_dim;
}

static inline uint64_t DsparkStdPageBytes(const DsparkStandardConfig *c)
{
	return (uint64_t)c->layers * 2u * DsparkStdPageHalf(c) * sizeof(uint16_t);
}

static inline uint64_t DsparkStdSeqElements(const DsparkStandardConfig *c)
{
	return 2u * (uint64_t)c->layers * DsparkStdLayerKv(c);
}

static inline uint32_t DsparkStdPartialSplits(const DsparkStandardConfig *c)
{
	if (c->paged) {
		return c->splits_max;
	}
	return c->split_keys != 0u ? (c->window + c->split_keys - 1u) / c->split_keys : 0u;
}

static inline uint16_t *DsparkStdPagedKeySlot(
	const DsparkStandardConfig *c,
	const DsparkPagedSequence *s,
	uint32_t l,
	uint32_t h,
	uint64_t pos)
{
	const uint64_t layer_off = (uint64_t)l * 2u * DsparkStdPageHalf(c);
	const uint64_t head_off = ((uint64_t)h * c->page_positions + (pos % c->page_positions)) * c->head_dim;
	return s->pages[pos / c->page_positions] + layer_off + head_off;
}

static inline SparkStatus DsparkStdPlainWeights(
	DsparkStandardState *st,
	const SparkJsonDocument *doc,
	uint64_t base)
{
	const DsparkStandardConfig *c = st->cfg;
	const uint32_t tw = c->taps * c->hidden;
	const DsparkBf16Spec plain[] = {
		{ c->name_fc, (uint64_t)c->hidden * tw, &st->fc },
		{ c->name_hidden_norm, c->hidden, &st->hidden_norm },
		{ c->name_norm, c->hidden, &st->norm },
		{ "target.embed", (uint64_t)c->vocab * c->hidden, &st->embed },
		{ "target.head", (uint64_t)c->draft_vocab * c->hidden, &st->head },
		{ c->name_markov_w1, (uint64_t)c->vocab * c->markov, &st->markov_previous },
		{ c->name_markov_w2, (uint64_t)c->draft_vocab * c->markov, &st->markov_next },
		{ c->name_conf_w, c->hidden + c->markov, &st->confidence_weight },
		{ c->name_conf_b, 1u, &st->confidence_bias },
	};
	SparkStatus status = DsparkLoadBf16Table(
		st->pack, doc, base, c->log_tag, plain, (uint32_t)(sizeof(plain) / sizeof(plain[0])));
	if (c->draft_vocab != c->vocab && status == SPARK_STATUS_OK) {
		const void *d2t = 0;
		status = DsparkTensorBytes(
			st->pack, doc, base, c->log_tag, "d2t", (uint64_t)c->draft_vocab * sizeof(int64_t), &d2t);
		if (status == SPARK_STATUS_OK) {
			st->d2t = (const int64_t *)d2t;
		}
	}
	return status;
}

static inline SparkStatus DsparkStdLayerWeights(
	DsparkStandardState *st,
	const SparkJsonDocument *doc,
	uint64_t base,
	uint32_t l)
{
	const DsparkStandardConfig *c = st->cfg;
	const uint32_t qw = c->heads * c->head_dim;
	const uint32_t kvw = c->kv_heads * c->head_dim;
	DsparkStandardLayer *w = &st->layers[l];
	const DsparkBf16Spec ts[] = {
		{ "input_layernorm.weight", c->hidden, &w->input_norm },
		{ "post_attention_layernorm.weight", c->hidden, &w->post_norm },
		{ "self_attn.q_proj.weight", (uint64_t)qw * c->hidden, &w->q },
		{ "self_attn.k_proj.weight", (uint64_t)kvw * c->hidden, &w->k },
		{ "self_attn.v_proj.weight", (uint64_t)kvw * c->hidden, &w->v },
		{ "self_attn.o_proj.weight", (uint64_t)c->hidden * qw, &w->o },
		{ "self_attn.q_norm.weight", c->head_dim, &w->q_norm },
		{ "self_attn.k_norm.weight", c->head_dim, &w->k_norm },
		{ "mlp.gate_proj.weight", (uint64_t)c->mlp * c->hidden, &w->gate },
		{ "mlp.up_proj.weight", (uint64_t)c->mlp * c->hidden, &w->up },
		{ "mlp.down_proj.weight", (uint64_t)c->hidden * c->mlp, &w->down },
	};
	return DsparkLoadPrefixedBf16Table(
		st->pack, doc, base, c->log_tag, c->layer_prefix_fmt, l, ts, (uint32_t)(sizeof(ts) / sizeof(ts[0])));
}

static inline uint32_t DsparkStdPoolAlloc(DsparkStandardState *st, uint64_t ctx_b)
{
	const DsparkStandardConfig *c = st->cfg;
	DsparkStandardForward *f = &st->forward;
	const uint32_t kvw = c->kv_heads * c->head_dim;
	if (!c->paged) {
		if (!DsparkRingPoolInit(&st->ring, c->window, c->sequences_max, ctx_b, DsparkStdSeqElements(c), &st->caches)) {
			return 0u;
		}
	} else {
		DsparkPagedPoolConfig(
			&st->paged, c->page_positions, c->pages_max, DsparkStdPageBytes(c),
			c->sequences_max, c->runs_max, ctx_b);
		if (!DSPARK_HOST(f->host_pages, c->pages_max) || !DSPARK_DEVICE(f->pages, c->pages_max)) {
			return 0u;
		}
		if (!DSPARK_DEVICE(f->k_roped, c->block * kvw)) {
			return 0u;
		}
	}
	if (c->attn_kind != DSPARK_ATTN_RING_SINGLE_PASS) {
		const uint64_t pn = (uint64_t)c->heads * DsparkStdPartialSplits(c) * c->block * (c->head_dim + 2u);
		if (!DSPARK_DEVICE(f->partials, pn)) {
			return 0u;
		}
	}
	return 1u;
}

static inline uint32_t DsparkStdIngestAlloc(DsparkStandardState *st)
{
	const DsparkStandardConfig *c = st->cfg;
	DsparkStandardForward *f = &st->forward;
	const uint32_t tw = c->taps * c->hidden;
	const uint32_t kvw = c->kv_heads * c->head_dim;
	const uint64_t h_rows = (uint64_t)c->ingest_rows * c->hidden;
	if (!DSPARK_HOST(st->host_taps, (size_t)c->ingest_rows * tw) || !DSPARK_HOST(st->host_positions, c->ingest_rows)) {
		return 0u;
	}
	if (!DSPARK_HOST(f->host_draft, 1u) || !DSPARK_HOST(f->host_picks, 1u)) {
		return 0u;
	}
	if (!DSPARK_DEVICE(st->taps, (uint64_t)c->ingest_rows * tw) || !DSPARK_DEVICE(st->positions, c->ingest_rows)) {
		return 0u;
	}
	if (!DSPARK_DEVICE(st->features_raw, h_rows) || !DSPARK_DEVICE(st->features, h_rows)) {
		return 0u;
	}
	if (!DSPARK_DEVICE(st->keys_raw, (uint64_t)c->ingest_rows * kvw) ||
		!DSPARK_DEVICE(st->values_raw, (uint64_t)c->ingest_rows * kvw)) {
		return 0u;
	}
	return (DSPARK_DEVICE(f->draft, 1u) && DSPARK_DEVICE(f->picks, 1u)) ? 1u : 0u;
}

static inline uint32_t DsparkStdBlockAlloc(DsparkStandardState *st)
{
	const DsparkStandardConfig *c = st->cfg;
	DsparkStandardForward *f = &st->forward;
	const uint32_t qw = c->heads * c->head_dim;
	const uint32_t kvw = c->kv_heads * c->head_dim;
	const uint32_t bh = c->block * c->hidden;
	const uint32_t bm = c->block * c->mlp;
	if (!DSPARK_DEVICE(f->hidden, bh) || !DSPARK_DEVICE(f->x, bh) || !DSPARK_DEVICE(f->y, bh)) {
		return 0u;
	}
	if (!DSPARK_DEVICE(f->q, c->block * qw) || !DSPARK_DEVICE(f->q_roped, c->block * qw)) {
		return 0u;
	}
	if (!DSPARK_DEVICE(f->k, c->block * kvw) || !DSPARK_DEVICE(f->v, c->block * kvw)) {
		return 0u;
	}
	if (!DSPARK_DEVICE(f->attended, c->block * qw) || !DSPARK_DEVICE(f->projected, bh) ||
		!DSPARK_DEVICE(f->residual, bh)) {
		return 0u;
	}
	if (!DSPARK_DEVICE(f->gate, bm) || !DSPARK_DEVICE(f->up, bm) || !DSPARK_DEVICE(f->act, bm) ||
		!DSPARK_DEVICE(f->mlp, bh)) {
		return 0u;
	}
	if (!DSPARK_DEVICE(f->logits, (uint64_t)c->block * c->draft_vocab) ||
		SparkDrafterTopkBf16Alloc(&f->topk_ws, c->block) != SPARK_STATUS_OK) {
		return 0u;
	}
	return (DSPARK_DEVICE(f->candidates, c->block * c->candidates) &&
		DSPARK_DEVICE(f->markov_row, c->branches * c->candidates)) ? 1u : 0u;
}

static inline SparkStatus DsparkStdIngestRing(
	DsparkStandardState *st,
	DsparkRingSequence *seq,
	uint32_t l,
	uint32_t rows)
{
	const DsparkStandardConfig *c = st->cfg;
	const uint32_t kvw = c->kv_heads * c->head_dim;
	const uint32_t cols = c->window + c->block;
	const uint64_t lkv = DsparkStdLayerKv(c);
	const float gain = c->use_rope_gain ? st->rope_gain : 1.0f;
	uint16_t *k_dst = seq->cache + (uint64_t)(2u * l) * lkv;
	uint16_t *v_dst = seq->cache + (uint64_t)(2u * l + 1u) * lkv;
	if (DsparkLaunchHeadNormRopeRing(
			c->head_threads, c->head_dim, c->window, cols, c->head_norm_mode,
			st->keys_raw, st->layers[l].k_norm, st->rope_inverse, gain,
			st->positions, rows, c->kv_heads, st->epsilon, (uint16_t *)0, k_dst,
			(const uint64_t *)0, (const uint32_t *)0, 0ull, 1u, st->stream) != SPARK_GPU_SUCCESS ||
		DsparkLaunchStoreValuesRing(
			kvw, c->head_dim, c->window, cols, st->values_raw, st->positions,
			(const uint64_t *)0, (const uint32_t *)0, 0ull, v_dst, rows, st->stream) != SPARK_GPU_SUCCESS) {
		return SPARK_STATUS_INTERNAL_ERROR;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkStdIngestPaged(DsparkStandardState *st, uint32_t l, uint32_t rows)
{
	const DsparkStandardConfig *c = st->cfg;
	const uint32_t kvw = c->kv_heads * c->head_dim;
	const uint64_t ph = DsparkStdPageHalf(c);
	const uint64_t pl = 2u * ph;
	if (DSPARK_DRAFTERS(
			DRAFTERSSKL2_draft_head_norm_rope_paged_128, rows * c->kv_heads, 1u, c->head_dim, 0u, st->stream,
			DA_P(st->keys_raw), DA_P(st->layers[l].k_norm), DA_P(st->rope_inverse), DA_P(st->positions),
			DA_P(0), DA_P(st->forward.pages), DA_P(0), DA_P(0), DA_U64((uint64_t)l * pl),
			DA_U32(c->kv_heads), DA_U32(c->head_dim), DA_U32(c->page_positions), DA_U32(c->page_positions),
			DA_U32(c->head_norm_mode), DA_U32(0u), DA_F32(1.0f), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(
			DRAFTERSSKL2_draft_store_values_paged_256, rows, 1u, DSPARK_THREADS, 0u, st->stream,
			DA_P(st->values_raw), DA_P(st->positions), DA_P(0), DA_P(0), DA_P(st->forward.pages),
			DA_U64((uint64_t)l * pl + ph), DA_U32(kvw), DA_U32(c->head_dim),
			DA_U32(c->page_positions), DA_U32(c->page_positions)) != SPARK_GPU_SUCCESS) {
		return SPARK_STATUS_INTERNAL_ERROR;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkStdIngestLayer(
	DsparkStandardState *st,
	DsparkRingSequence *seq,
	uint32_t l,
	uint32_t rows)
{
	const DsparkStandardConfig *c = st->cfg;
	const uint32_t kvw = c->kv_heads * c->head_dim;
	SparkStatus s = DsparkGemm(
		st->layers[l].k, st->features, st->keys_raw, rows, c->hidden, kvw, st->multiprocessors, st->stream);
	if (s == SPARK_STATUS_OK) {
		s = DsparkGemm(
			st->layers[l].v, st->features, st->values_raw, rows, c->hidden, kvw, st->multiprocessors, st->stream);
	}
	if (s != SPARK_STATUS_OK) {
		return s;
	}
	return !c->paged ? DsparkStdIngestRing(st, seq, l, rows) : DsparkStdIngestPaged(st, l, rows);
}

static inline SparkGpuError DsparkStdRingSplitPart(
	DsparkStandardState *st,
	uint64_t ko,
	uint64_t vo,
	uint32_t splits)
{
	const DsparkStandardConfig *c = st->cfg;
	DsparkStandardForward *f = &st->forward;
	const uint64_t *cp = (const uint64_t *)(const void *)&f->draft->cache;
	const uint32_t cols = c->window + c->block;
	const uint32_t pspl = DsparkStdPartialSplits(c);
	const uint32_t qgrp = (c->heads / c->kv_heads) / c->attn_q_group;
	const uint64_t lkv = DsparkStdLayerKv(c);
	if (c->attn_kind == DSPARK_ATTN_RING_SPLIT_MHA64) {
		return DSPARK_DRAFTERS(
			DRAFTERSSKL2_draft_ring_split_mha64_256, c->heads, splits, c->block * DSPARK_WARP, 0u, st->stream,
			DA_P(f->q_roped), DA_P(cp), DA_P(&f->draft->start), DA_P(&f->draft->block_at),
			DA_P(&f->draft->masked), DA_P(f->draft->valid), DA_P(f->partials), DA_U64(ko), DA_U64(vo),
			DA_U32(c->heads), DA_U32(cols), DA_U32(c->split_keys), DA_U32(pspl), DA_F32(st->softmax_scale));
	}
	return DSPARK_DRAFTERS(
		DRAFTERSSKL2_draft_split_gqa128_ring_256, c->kv_heads * qgrp, splits, DSPARK_THREADS, 0u, st->stream,
		DA_P(f->q_roped), DA_P(cp), DA_P(&f->draft->start), DA_P(&f->draft->block_at),
		DA_P(&f->draft->masked), DA_P(f->draft->valid), DA_P(0), DA_P(f->partials), DA_U64(ko), DA_U64(lkv),
		DA_U32(c->heads), DA_U32(c->kv_heads), DA_U32(qgrp), DA_U32(c->block), DA_U32(cols),
		DA_U32(c->split_keys), DA_U32(pspl), DA_F32(st->softmax_scale));
}

static inline SparkStatus DsparkStdRingAttnSplit(
	DsparkStandardState *st,
	uint64_t ko,
	uint64_t vo,
	uint32_t splits)
{
	const DsparkStandardConfig *c = st->cfg;
	DsparkStandardForward *f = &st->forward;
	const uint64_t *cp = (const uint64_t *)(const void *)&f->draft->cache;
	const uint32_t cols = c->window + c->block;
	const uint32_t pspl = DsparkStdPartialSplits(c);
	if (splits != 0u && DsparkStdRingSplitPart(st, ko, vo, splits) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if (DsparkLaunchAttentionMerge(
			c->heads, c->kv_heads, c->block, cols, c->head_dim, pspl, c->causal, false, false,
			f->q_roped, (const uint16_t *)0, (const uint16_t *)0, ko, vo, cp,
			&f->draft->block_at, &f->draft->splits, st->softmax_scale,
			f->partials, f->attended, st->stream) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkStdRingPrep(DsparkStandardState *st, uint32_t l, uint64_t ko, uint64_t vo)
{
	const DsparkStandardConfig *c = st->cfg;
	DsparkStandardForward *f = &st->forward;
	const DsparkStandardLayer *w = &st->layers[l];
	const uint64_t *cp = (const uint64_t *)(const void *)&f->draft->cache;
	const uint32_t kvw = c->kv_heads * c->head_dim;
	const uint32_t cols = c->window + c->block;
	const float gain = c->use_rope_gain ? st->rope_gain : 1.0f;
	if (DsparkLaunchHeadNormRopeRing(
			c->head_threads, c->head_dim, c->window, cols, c->head_norm_mode,
			f->q, w->q_norm, st->rope_inverse, gain, f->draft->positions, c->block, c->heads,
			st->epsilon, f->q_roped, (uint16_t *)0, cp, &f->draft->block_at, 0ull, 0u, st->stream) != SPARK_GPU_SUCCESS ||
		DsparkLaunchHeadNormRopeRing(
			c->head_threads, c->head_dim, c->window, cols, c->head_norm_mode,
			f->k, w->k_norm, st->rope_inverse, gain, f->draft->positions, c->block, c->kv_heads,
			st->epsilon, (uint16_t *)0, (uint16_t *)0, cp, &f->draft->block_at, ko, 0u, st->stream) != SPARK_GPU_SUCCESS ||
		DsparkLaunchStoreValuesRing(
			kvw, c->head_dim, c->window, cols, f->v, (const uint32_t *)0,
			cp, &f->draft->block_at, vo, (uint16_t *)0, c->block, st->stream) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkStdRingAttn(DsparkStandardState *st, uint32_t l, uint32_t splits)
{
	const DsparkStandardConfig *c = st->cfg;
	DsparkStandardForward *f = &st->forward;
	const uint64_t *cp = (const uint64_t *)(const void *)&f->draft->cache;
	const uint32_t cols = c->window + c->block;
	const uint64_t lkv = DsparkStdLayerKv(c);
	const uint64_t ko = (uint64_t)(2u * l) * lkv;
	const uint64_t vo = ko + lkv;
	if (DsparkStdRingPrep(st, l, ko, vo) != SPARK_STATUS_OK) {
		return SPARK_STATUS_INTERNAL_ERROR;
	}
	if (c->attn_kind == DSPARK_ATTN_RING_SPLIT_MHA64 || c->attn_kind == DSPARK_ATTN_RING_SPLIT_GQA128) {
		return DsparkStdRingAttnSplit(st, ko, vo, splits);
	}
	if (c->attn_kind == DSPARK_ATTN_RING_SINGLE_PASS &&
		DSPARK_DRAFTERS(
			DRAFTERSSKL2_draft_ring_single_pass_160, c->heads, 1u, c->block * DSPARK_WARP, 0u, st->stream,
			DA_P(f->q_roped), DA_P(cp), DA_P(&f->draft->start), DA_P(&f->draft->block_at),
			DA_P(&f->draft->masked), DA_P(f->draft->valid), DA_P(f->attended), DA_U64(ko), DA_U64(lkv),
			DA_U32(c->heads), DA_U32(cols), DA_F32(st->softmax_scale)) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkStdPagedNormRope(DsparkStandardState *st, uint32_t l)
{
	const DsparkStandardConfig *c = st->cfg;
	DsparkStandardForward *f = &st->forward;
	const DsparkStandardLayer *w = &st->layers[l];
	if (DSPARK_DRAFTERS(
			DRAFTERSSKL2_draft_head_norm_rope_paged_128, c->block * c->heads, 1u, c->head_dim, 0u, st->stream,
			DA_P(f->q), DA_P(w->q_norm), DA_P(st->rope_inverse), DA_P(f->draft->positions), DA_P(f->q_roped),
			DA_P(0), DA_P(0), DA_P(0), DA_U64(0ull), DA_U32(c->heads), DA_U32(c->head_dim),
			DA_U32(c->page_positions), DA_U32(c->page_positions), DA_U32(c->head_norm_mode),
			DA_U32(0u), DA_F32(1.0f), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(
			DRAFTERSSKL2_draft_head_norm_rope_paged_128, c->block * c->kv_heads, 1u, c->head_dim, 0u, st->stream,
			DA_P(f->k), DA_P(w->k_norm), DA_P(st->rope_inverse), DA_P(f->draft->positions), DA_P(f->k_roped),
			DA_P(0), DA_P(0), DA_P(0), DA_U64(0ull), DA_U32(c->kv_heads), DA_U32(c->head_dim),
			DA_U32(c->page_positions), DA_U32(c->page_positions), DA_U32(c->head_norm_mode),
			DA_U32(0u), DA_F32(1.0f), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkStdPagedAttn(DsparkStandardState *st, uint32_t l, uint32_t splits)
{
	const DsparkStandardConfig *c = st->cfg;
	DsparkStandardForward *f = &st->forward;
	const uint64_t ph = DsparkStdPageHalf(c);
	const uint64_t pl = 2u * ph;
	const uint32_t qgrp = (c->heads / c->kv_heads) / c->attn_q_group;
	if (DsparkStdPagedNormRope(st, l) != SPARK_STATUS_OK) {
		return SPARK_STATUS_INTERNAL_ERROR;
	}
	if (splits != 0u &&
		DSPARK_DRAFTERS(
			DRAFTERSSKL2_draft_split_gqa128_paged_256, c->kv_heads * qgrp, splits, DSPARK_THREADS, 0u, st->stream,
			DA_P(f->q_roped), DA_P(f->pages), DA_P(&f->draft->held), DA_P(&f->draft->split_rows),
			DA_P(&f->draft->runs), DA_P(f->draft->run_first), DA_P(f->draft->run_position), DA_P(f->partials),
			DA_U64((uint64_t)l * pl), DA_U64(ph), DA_U32(c->heads), DA_U32(c->kv_heads), DA_U32(qgrp),
			DA_U32(c->block), DA_U32(c->page_positions), DA_U32(0u), DA_U32(c->splits_max),
			DA_F32(st->softmax_scale)) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if (DsparkLaunchAttentionMerge(
			c->heads, c->kv_heads, c->block, 0u, c->head_dim, c->splits_max, false, true, false,
			f->q_roped, f->k_roped, f->v, 0ull, 0ull, (const uint64_t *)0, (const uint32_t *)0,
			&f->draft->splits, st->softmax_scale, f->partials, f->attended, st->stream) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkStdLayerFinish(DsparkStandardState *st, uint32_t l, uint32_t layers)
{
	const DsparkStandardConfig *c = st->cfg;
	DsparkStandardForward *f = &st->forward;
	if (l + 1u < layers || layers == c->layers) {
		const uint16_t *nw = l + 1u < layers ? st->layers[l + 1u].input_norm : st->norm;
		uint16_t *dst = l + 1u < layers ? f->x : f->y;
		if (DsparkLaunchResidualRmsBf16(
				c->round_rms, f->residual, f->mlp, nw, f->hidden, dst,
				c->block, c->hidden, st->epsilon, st->stream) != SPARK_GPU_SUCCESS) {
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	} else if (DsparkLaunchResidual(
			f->residual, f->mlp, f->hidden, 2u * st->multiprocessors, c->block * c->hidden, st->stream) !=
		SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkStdLayerMlp(DsparkStandardState *st, uint32_t l, uint32_t layers)
{
	const DsparkStandardConfig *c = st->cfg;
	DsparkStandardForward *f = &st->forward;
	const DsparkStandardLayer *w = &st->layers[l];
	const uint32_t qw = c->heads * c->head_dim;
	SparkStatus s = DsparkGemm(w->o, f->attended, f->projected, c->block, qw, c->hidden, st->multiprocessors, st->stream);
	if (s != SPARK_STATUS_OK) {
		return s;
	}
	if (DsparkLaunchResidualRmsBf16(
			c->round_rms, f->hidden, f->projected, w->post_norm, f->residual, f->x,
			c->block, c->hidden, st->epsilon, st->stream) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	s = DsparkGemm(w->gate, f->x, f->gate, c->block, c->hidden, c->mlp, st->multiprocessors, st->stream);
	if (s == SPARK_STATUS_OK) {
		s = DsparkGemm(w->up, f->x, f->up, c->block, c->hidden, c->mlp, st->multiprocessors, st->stream);
	}
	if (s != SPARK_STATUS_OK) {
		return s;
	}
	if (DsparkLaunchSwiglu(f->gate, f->up, f->act, 2u * st->multiprocessors, c->block * c->mlp, st->stream) !=
		SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	s = DsparkGemm(w->down, f->act, f->mlp, c->block, c->mlp, c->hidden, st->multiprocessors, st->stream);
	if (s != SPARK_STATUS_OK) {
		return s;
	}
	return DsparkStdLayerFinish(st, l, layers);
}

static inline SparkStatus DsparkStdForwardLayer(
	DsparkStandardState *st,
	uint32_t l,
	uint32_t layers,
	uint32_t splits)
{
	const DsparkStandardConfig *c = st->cfg;
	DsparkStandardForward *f = &st->forward;
	const DsparkStandardLayer *w = &st->layers[l];
	const uint32_t qw = c->heads * c->head_dim;
	const uint32_t kvw = c->kv_heads * c->head_dim;
	SparkStatus s = DsparkGemm(w->q, f->x, f->q, c->block, c->hidden, qw, st->multiprocessors, st->stream);
	if (s == SPARK_STATUS_OK) {
		s = DsparkGemm(w->k, f->x, f->k, c->block, c->hidden, kvw, st->multiprocessors, st->stream);
	}
	if (s == SPARK_STATUS_OK) {
		s = DsparkGemm(w->v, f->x, f->v, c->block, c->hidden, kvw, st->multiprocessors, st->stream);
	}
	if (s != SPARK_STATUS_OK) {
		return s;
	}
	s = !c->paged ? DsparkStdRingAttn(st, l, splits) : DsparkStdPagedAttn(st, l, splits);
	return s == SPARK_STATUS_OK ? DsparkStdLayerMlp(st, l, layers) : s;
}

#endif
