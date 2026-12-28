#ifndef SPARKPIPE_DSPARK_STANDARD_TRANSFORMER_H
#define SPARKPIPE_DSPARK_STANDARD_TRANSFORMER_H

#include "inference/runner/draft_stage.h"

#define DSPARK_STD_MAX_LAYERS 8u
#define DSPARK_STD_MAX_BLOCK 16u
#define DSPARK_STD_MAX_WINDOW 8192u
#define DSPARK_STD_MAX_RUNS 256u
#define DSPARK_STD_MAX_BRANCHES 2u
#define DSPARK_STD_MAX_BRANCH_LEN 2u

typedef enum DsparkAttnKind
{
	DSPARK_ATTN_RING_SPLIT_MHA64 = 0,
	DSPARK_ATTN_RING_SPLIT_GQA128 = 1,
	DSPARK_ATTN_RING_SINGLE_PASS = 2,
	DSPARK_ATTN_PAGED_GQA128 = 3
} DsparkAttnKind;

typedef struct DsparkStandardLayer
{
	const uint16_t *input_norm, *post_norm, *q, *k, *v, *o, *q_norm, *k_norm, *gate, *up, *down;
} DsparkStandardLayer;

typedef struct DsparkStandardDraft
{
	uint64_t seed;
	uint16_t *cache;
	uint32_t positions[DSPARK_STD_MAX_BLOCK], anchor, mask, position, top_k;
	float inverse_temperature, nucleus, scale;
	uint32_t start, block_at, held, splits, split_rows, drafts, masked, runs;
	uint32_t run_first[DSPARK_STD_MAX_RUNS], run_position[DSPARK_STD_MAX_RUNS];
	uint8_t valid[DSPARK_STD_MAX_WINDOW];
} DsparkStandardDraft;

typedef struct DsparkStandardPicks
{
	uint32_t tokens[DSPARK_STD_MAX_BLOCK], alt_tokens[DSPARK_STD_MAX_BLOCK];
	float scores[DSPARK_STD_MAX_BLOCK], alt_scores[DSPARK_STD_MAX_BLOCK];
	uint32_t branch_fork[DSPARK_STD_MAX_BRANCHES], branch_len[DSPARK_STD_MAX_BRANCHES];
	uint32_t branch_tokens[DSPARK_STD_MAX_BRANCHES][DSPARK_STD_MAX_BRANCH_LEN];
	float branch_scores[DSPARK_STD_MAX_BRANCHES][DSPARK_STD_MAX_BRANCH_LEN];
} DsparkStandardPicks;

typedef struct DsparkStandardState DsparkStandardState;

typedef struct DsparkStandardConfig
{
	uint32_t hidden, taps, layers, heads, kv_heads, head_dim, head_threads, mlp, block, sliding, window;
	uint32_t vocab, draft_vocab, markov, candidates, branches, branch_len, ingest_rows, split_keys;
	uint32_t attn_tile, attn_q_group, sequences_max, page_positions, pages_max, splits_max, split_rows_min, runs_max;
	bool paged, round_rms, use_rope_gain, causal;
	DsparkNormMode head_norm_mode;
	DsparkAttnKind attn_kind;
	const char *log_tag, *bad_pack_fmt, *name_fc, *name_hidden_norm, *name_norm;
	const char *name_markov_w1, *name_markov_w2, *name_conf_w, *name_conf_b, *layer_prefix_fmt;
	SparkStatus (*check_shape)(DsparkStandardState *state, const SparkJsonDocument *document);
} DsparkStandardConfig;

typedef struct DsparkStandardForward
{
	DsparkStandardDraft *host_draft, *draft;
	uint16_t **host_pages, **pages;
	DsparkStandardPicks *host_picks, *picks;
	uint16_t *hidden, *x, *q, *q_roped, *k, *k_roped, *v, *attended, *projected, *residual;
	uint16_t *gate, *up, *act, *mlp, *y, *logits;
	float *partials, *markov_row;
	SparkDrafterTopkBf16Workspace topk_ws;
	uint32_t *candidates;
} DsparkStandardForward;

struct DsparkStandardState
{
	SparkWeightdLazyPack *pack;
	SparkGpuStream stream;
	const DsparkStandardConfig *cfg;
	SparkDrafterGraphCache graphs;
	uint32_t multiprocessors, mask_token;
	float epsilon, rope_gain, softmax_scale, *rope_inverse;
	const uint16_t *fc, *hidden_norm, *norm, *embed, *head, *markov_previous, *markov_next;
	const uint16_t *confidence_weight, *confidence_bias;
	const int64_t *d2t;
	DsparkStandardLayer layers[DSPARK_STD_MAX_LAYERS];
	DsparkStandardForward forward;
	uint16_t *host_taps, *taps, *features_raw, *features, *keys_raw, *values_raw, *caches;
	uint32_t *host_positions, *positions;
	DsparkRingPool ring;
	DsparkPagedPool paged;
	uint64_t frames, rows;
};

#include "inference/kernels/dspark_standard_ops.h"

static inline SparkStatus DsparkStandardWeights(DsparkStandardState *st, const char *path)
{
	const DsparkStandardConfig *c = st->cfg;
	SparkJsonDocument doc;
	uint64_t base = 0u;
	SparkStatus status;
	uint32_t l;
	memset(&doc, 0, sizeof(doc));
	status = DsparkLoadManifest(path, &doc, &base);
	if (status == SPARK_STATUS_OK) {
		status = c->check_shape(st, &doc);
	}
	if (status == SPARK_STATUS_OK) {
		status = DsparkStdPlainWeights(st, &doc, base);
	}
	for (l = 0u; l < c->layers && status == SPARK_STATUS_OK; l++) {
		status = DsparkStdLayerWeights(st, &doc, base, l);
	}
	SparkJsonDocumentDestroy(&doc);
	return status;
}

static inline SparkStatus DsparkStandardScratch(DsparkStandardState *st, uint64_t ctx_b)
{
	int32_t mps = 0;
	if (DsparkStdPoolAlloc(st, ctx_b) == 0u) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if (SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if (DsparkStdIngestAlloc(st) == 0u || DsparkStdBlockAlloc(st) == 0u) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	st->multiprocessors = (uint32_t)mps;
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkStandardIngestRows(DsparkStandardState *st, DsparkRingSequence *seq, uint32_t rows)
{
	const DsparkStandardConfig *c = st->cfg;
	uint32_t l;
	SparkStatus status = DsparkGemm(
		st->fc, st->taps, st->features_raw, rows, c->taps * c->hidden, c->hidden, st->multiprocessors, st->stream);
	if (status == SPARK_STATUS_OK &&
		DsparkLaunchRmsBf16(
			c->round_rms, st->features_raw, st->hidden_norm, st->features,
			rows, c->hidden, st->epsilon, st->stream) != SPARK_GPU_SUCCESS) {
		status = SPARK_STATUS_INTERNAL_ERROR;
	}
	for (l = 0u; l < c->layers && status == SPARK_STATUS_OK; l++) {
		status = DsparkStdIngestLayer(st, seq, l, rows);
	}
	if (status == SPARK_STATUS_OK && SparkGpuGetLastError() != SPARK_GPU_SUCCESS) {
		status = SPARK_STATUS_INTERNAL_ERROR;
	}
	return DsparkSettle(st->stream, status);
}

static inline SparkStatus DsparkStandardRingIngestCb(DsparkRingSequence *s, uint32_t part, void *ctx)
{
	return DsparkStandardIngestRows((DsparkStandardState *)ctx, s, part);
}

static inline SparkStatus DsparkStandardPagedWriteCb(DsparkPagedSequence *s, uint64_t f, uint32_t part, void *ctx)
{
	(void)s;
	(void)f;
	return DsparkStandardIngestRows((DsparkStandardState *)ctx, (DsparkRingSequence *)0, part);
}

static inline SparkStatus DsparkStandardPagedBeforeCb(DsparkPagedSequence *s, void *ctx)
{
	DsparkStandardState *st = (DsparkStandardState *)ctx;
	const size_t copy_b = (size_t)s->page_count * sizeof(*st->forward.host_pages);
	uint32_t p;
	for (p = 0u; p < s->page_count; p++) {
		st->forward.host_pages[p] = s->pages[p];
	}
	if (SparkGpuMemcpyAsync(
			st->forward.pages, st->forward.host_pages, copy_b,
			SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS) {
		(void)SparkGpuStreamSynchronize(st->stream);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkStandardIngest(void *opaque, const SparkTapStreamReaderFrame *fr)
{
	DsparkStandardState *st = (DsparkStandardState *)opaque;
	const DsparkStandardConfig *c = st->cfg;
	if (!c->paged) {
		return DsparkRingIngestFrame(
			&st->ring, c->taps, c->hidden, c->ingest_rows, fr, st->host_taps, st->host_positions,
			st->taps, st->positions, st->stream, &st->frames, &st->rows, DsparkStandardRingIngestCb, st);
	}
	return DsparkPagedIngestFrame(
		&st->paged, c->taps, c->hidden, c->ingest_rows, fr, st->host_taps, st->host_positions,
		st->taps, st->positions, st->stream, &st->frames, &st->rows,
		DsparkStandardPagedBeforeCb, DsparkStandardPagedWriteCb, st);
}

typedef struct DsparkStdPrepReq
{
	DsparkRingSequence *rseq;
	const DsparkPagedSequence *pseq;
	const SparkRowSampling *samp;
	uint64_t pos, chk;
	uint32_t anchor, drafts;
} DsparkStdPrepReq;

static inline void DsparkStdDraftFill(DsparkStandardState *st, DsparkStandardDraft *d, const DsparkStdPrepReq *r)
{
	const DsparkStandardConfig *c = st->cfg;
	uint32_t i;
	for (i = 0u; i < c->block; i++) {
		d->positions[i] = (uint32_t)(r->pos + i);
	}
	d->anchor = r->anchor;
	d->mask = st->mask_token;
	d->position = (uint32_t)r->pos;
	d->drafts = r->drafts;
	d->scale = (r->samp != 0 && r->samp->inverse_temperature > 0.0f) ? r->samp->inverse_temperature : 1.0f;
	if (r->samp != 0) {
		d->seed = r->samp->seed;
		d->top_k = r->samp->top_k;
		d->inverse_temperature = r->samp->inverse_temperature;
		d->nucleus = r->samp->nucleus < 1.0f ? r->samp->nucleus : 0.0f;
	}
}

static inline SparkStatus DsparkStdPrepRing(DsparkStandardState *st, const DsparkStdPrepReq *r, uint32_t *spl_out)
{
	const DsparkStandardConfig *c = st->cfg;
	DsparkStandardDraft *d = st->forward.host_draft;
	uint32_t spl = 0u;
	if (r->anchor >= c->vocab || c->block > UINT32_MAX || r->pos > UINT32_MAX - c->block) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(d, 0, offsetof(DsparkStandardDraft, valid));
	d->cache = r->rseq->cache;
	DsparkStdDraftFill(st, d, r);
	DsparkRingSpan(
		c->window, c->block, c->sliding, false, r->rseq, r->chk, r->pos,
		&d->start, &d->block_at, &d->masked, d->valid, c->window);
	if (c->split_keys != 0u) {
		spl = (d->block_at - d->start + c->split_keys - 1u) / c->split_keys;
		d->splits = spl;
	}
	if (spl_out != 0) {
		*spl_out = spl;
	}
	if (SparkGpuMemcpyAsync(
			st->forward.draft, d, offsetof(DsparkStandardDraft, valid) + c->window,
			SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkStdPrepPaged(DsparkStandardState *st, const DsparkStdPrepReq *r, uint32_t *spl_out)
{
	const DsparkStandardConfig *c = st->cfg;
	DsparkStandardForward *f = &st->forward;
	const uint32_t pages = r->pseq != 0 ? r->pseq->page_count : 0u;
	const uint64_t cap_pos = (uint64_t)c->pages_max * c->page_positions;
	const uint64_t slide = c->sliding > c->block ? (uint64_t)(c->sliding - c->block) : 0u;
	const uint64_t from_pos = (slide != 0u && r->pos > slide) ? (r->pos - slide) : 0u;
	uint32_t held = 0u;
	uint32_t spl = 0u;
	uint32_t sr = 0u;
	uint32_t p;
	SparkStatus status;
	if (r->anchor >= c->vocab || c->block > cap_pos || r->pos > cap_pos - c->block) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(f->host_draft, 0, offsetof(DsparkStandardDraft, valid));
	status = DsparkPagedBuildRunsFrom(
		&st->paged, r->pseq, from_pos, r->pos,
		&f->host_draft->runs, f->host_draft->run_first, f->host_draft->run_position, &held);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	DsparkStdDraftFill(st, f->host_draft, r);
	DsparkPagedComputeSplits(held, c->split_rows_min, c->splits_max, c->attn_tile, &spl, &sr);
	f->host_draft->held = held;
	f->host_draft->splits = spl;
	f->host_draft->split_rows = sr;
	for (p = 0u; p < pages; p++) {
		f->host_pages[p] = r->pseq->pages[p];
	}
	if (SparkGpuMemcpyAsync(
			f->draft, f->host_draft, offsetof(DsparkStandardDraft, valid),
			SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS ||
		(pages != 0u && SparkGpuMemcpyAsync(
			f->pages, f->host_pages, (size_t)pages * sizeof(*f->host_pages),
			SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS)) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	*spl_out = spl;
	return SPARK_STATUS_OK;
}

#define DsparkStandardPrepareRing(st, rseq, anc, pos, chk, smp, drf, out) \
	DsparkStdPrepRing((st), &(const DsparkStdPrepReq){ (rseq), 0, (smp), (pos), (chk), (anc), (drf) }, (out))

#define DsparkStandardPreparePaged(st, pseq, anc, pos, smp, drf, out) \
	DsparkStdPrepPaged((st), &(const DsparkStdPrepReq){ 0, (pseq), (smp), (pos), 0u, (anc), (drf) }, (out))

static inline SparkStatus DsparkStandardRunForward(DsparkStandardState *st, uint32_t layers, uint32_t splits)
{
	const DsparkStandardConfig *c = st->cfg;
	DsparkStandardForward *f = &st->forward;
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t l;
	if (DsparkLaunchEmbedBf16(
			st->embed, &f->draft->anchor, &f->draft->mask, f->hidden, c->block, c->hidden, st->stream) !=
			SPARK_GPU_SUCCESS ||
		DsparkLaunchRmsBf16(
			c->round_rms, f->hidden, st->layers[0].input_norm, f->x,
			c->block, c->hidden, st->epsilon, st->stream) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	for (l = 0u; l < layers && status == SPARK_STATUS_OK; l++) {
		status = DsparkStdForwardLayer(st, l, layers, splits);
	}
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus DsparkStandardHeads(DsparkStandardState *st, uint32_t bsteps, uint32_t tree_en)
{
	const DsparkStandardConfig *c = st->cfg;
	DsparkStandardForward *f = &st->forward;
	const DsparkMarkovShape sh = {
		c->block, c->hidden, c->vocab, c->draft_vocab, c->markov,
		c->candidates, c->branches, DSPARK_STD_MAX_BRANCH_LEN, c->draft_vocab != c->vocab
	};
	DsparkStandardDraft *dr = f->draft;
	DsparkStandardPicks *pk = f->picks;
	const DsparkMarkovDraftView dv = {
		&dr->seed, &dr->anchor, &dr->position, &dr->top_k,
		&dr->inverse_temperature, &dr->nucleus, &dr->drafts, &dr->scale
	};
	const DsparkMarkovPicksView pv = {
		pk->tokens, pk->scores, pk->alt_tokens, pk->alt_scores,
		pk->branch_fork, pk->branch_len,
		pk->branch_tokens[0], pk->branch_scores[0],
		pk, f->host_picks, sizeof(*pk)
	};
	return DsparkLaunchMarkovHeads(
		&sh, st->head, f->y, f->logits, &f->topk_ws, f->candidates, f->markov_row,
		st->markov_previous, st->markov_next, st->d2t, st->confidence_weight, st->confidence_bias,
		&dv, &pv, bsteps, tree_en, st->multiprocessors, st->stream);
}

static inline SparkStatus DsparkStandardClose(void *opaque)
{
	DsparkStandardState *st = (DsparkStandardState *)opaque;
	DsparkStandardForward *f;
	if (st == 0) {
		return SPARK_STATUS_OK;
	}
	f = &st->forward;
	void *bufs[] = {
		st->caches, st->taps, st->positions, st->features_raw, st->features,
		st->keys_raw, st->values_raw, st->rope_inverse,
		f->draft, f->pages, f->picks, f->hidden, f->x, f->q, f->q_roped, f->k, f->k_roped, f->v,
		f->partials, f->attended, f->projected, f->residual, f->gate, f->up, f->act, f->mlp, f->y,
		f->logits, f->candidates, f->markov_row
	};
	void *hbufs[] = { st->host_taps, st->host_positions, f->host_draft, f->host_picks, (void *)f->host_pages };
	DsparkPagedPool *paged_pool = (st->cfg != 0 && st->cfg->paged) ? &st->paged : 0;
	return SparkDraftStageClose(
		st, st->stream, &st->graphs, &f->topk_ws,
		bufs, (uint32_t)(sizeof(bufs) / sizeof(bufs[0])),
		hbufs, (uint32_t)(sizeof(hbufs) / sizeof(hbufs[0])),
		st->pack, &st->ring, paged_pool);
}

static inline SparkStatus DsparkStandardInitCb(void *opaque, const SparkDrafterModuleLane *lane)
{
	DsparkStandardState *st = (DsparkStandardState *)opaque;
	SparkStatus s = DsparkStandardWeights(st, lane->pack_path);
	if (s == SPARK_STATUS_OK) {
		s = DsparkStandardScratch(st, lane->context_bytes);
	}
	return s == SPARK_STATUS_OK ? DsparkSettle(st->stream, SPARK_STATUS_OK) : s;
}

static inline uint32_t DsparkStandardCapCb(const void *opaque)
{
	return ((const DsparkStandardState *)opaque)->ring.capacity;
}

static inline DsparkStandardState *dspark_std_open_alloc(const DsparkStandardConfig *cfg)
{
	DsparkStandardState *st = (DsparkStandardState *)calloc(1u, sizeof(*st));
	if (st != 0) {
		st->cfg = cfg;
	}
	return st;
}

static inline SparkStatus DsparkStandardOpen(
	const DsparkStandardConfig *cfg,
	const SparkDrafterModuleLane *lane,
	void **state_out,
	SparkDrafterModuleBind *bind)
{
	DsparkStandardState *st = dspark_std_open_alloc(cfg);
	const uint64_t min_ctx = cfg->paged ? DsparkStdPageBytes(cfg) : DsparkStdSeqElements(cfg) * sizeof(uint16_t);
	const char *cap_msg = cfg->paged
		? "lane %s has a context cap below one context page"
		: "lane %s has a context cap below one sequence's window";
	return DsparkDrafterOpen(
		lane, min_ctx, cap_msg, cfg->bad_pack_fmt, !cfg->paged, state_out, bind, st,
		st != 0 ? &st->pack : 0, st != 0 ? &st->stream : 0,
		DsparkStandardClose, DsparkStandardInitCb, DsparkStandardCapCb);
}

static inline SparkStatus DsparkStandardRingCopyCb(
	DsparkRingSequence *d,
	const DsparkRingSequence *s,
	uint32_t slot,
	uint32_t n,
	void *ctx)
{
	const DsparkStandardState *st = (const DsparkStandardState *)ctx;
	const DsparkStandardConfig *c = st->cfg;
	return DsparkRingCopyKvRange(
		c->layers, c->kv_heads, c->window + c->block, c->head_dim, d, s, slot, n, st->stream);
}

static inline SparkStatus DsparkStdCopyPageSpan(
	DsparkStandardState *st,
	DsparkPagedSequence *d,
	const DsparkPagedSequence *s,
	uint64_t at,
	uint64_t stop)
{
	const DsparkStandardConfig *c = st->cfg;
	const uint64_t half = DsparkStdPageHalf(c);
	const size_t bytes = (size_t)(stop - at) * c->head_dim * sizeof(uint16_t);
	uint32_t l;
	uint32_t h;
	for (l = 0u; l < c->layers; l++) {
		for (h = 0u; h < c->kv_heads; h++) {
			uint16_t *dk = DsparkStdPagedKeySlot(c, d, l, h, at);
			const uint16_t *sk = DsparkStdPagedKeySlot(c, s, l, h, at);
			if (SparkGpuMemcpyAsync(dk, sk, bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS ||
				SparkGpuMemcpyAsync(dk + half, sk + half, bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, st->stream) !=
					SPARK_GPU_SUCCESS) {
				SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			}
		}
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkStandardPagedCopyCb(
	DsparkPagedSequence *d,
	const DsparkPagedSequence *s,
	uint64_t at,
	uint64_t end,
	void *ctx)
{
	DsparkStandardState *st = (DsparkStandardState *)ctx;
	const DsparkStandardConfig *c = st->cfg;
	while (at < end) {
		const uint64_t next_b = (at / c->page_positions + 1u) * c->page_positions;
		const uint64_t stop = end < next_b ? end : next_b;
		SparkStatus err = DsparkStdCopyPageSpan(st, d, s, at, stop);
		if (err != SPARK_STATUS_OK) {
			return err;
		}
		at = stop;
	}
	return SPARK_STATUS_OK;
}

typedef struct DsparkStandardReplayCtx
{
	DsparkStandardState *state;
	uint32_t splits, branch_steps, tree_enabled;
} DsparkStandardReplayCtx;

static inline SparkStatus DsparkStandardReplayCb(void *opaque)
{
	DsparkStandardReplayCtx *rc = (DsparkStandardReplayCtx *)opaque;
	SparkStatus in = DsparkStandardRunForward(rc->state, rc->state->cfg->layers, rc->splits);
	return in == SPARK_STATUS_OK ? DsparkStandardHeads(rc->state, rc->branch_steps, rc->tree_enabled) : in;
}

static inline uint32_t DsparkStdPackPicks(
	const DsparkStandardState *st,
	uint32_t anchor_id,
	const SparkDraftProposePlan *plan,
	SparkDraftBridgeNode *nodes)
{
	const DsparkStandardConfig *c = st->cfg;
	const DsparkStandardPicks *p = st->forward.host_picks;
	return DsparkPackMarkovTree(
		anchor_id, plan->source, p->tokens, p->scores, p->alt_tokens, p->alt_scores,
		p->branch_fork, p->branch_len, &p->branch_tokens[0][0], &p->branch_scores[0][0],
		c->branches, DSPARK_STD_MAX_BRANCH_LEN, plan->tree, plan->drafts, plan->requested, plan->limit, nodes);
}

static inline SparkStatus DsparkStandardPropose(
	void *opaque,
	const SparkDraftServerRequest *req,
	SparkDraftBridgeNode *nodes,
	uint32_t cap,
	uint32_t *count)
{
	DsparkStandardState *st = (DsparkStandardState *)opaque;
	const DsparkStandardConfig *c = st->cfg;
	DsparkRingSequence *rseq = 0;
	DsparkPagedSequence *pseq = 0;
	SparkDraftProposePlan plan;
	uint32_t spl = 0u;
	uint32_t tree_en;
	uint32_t bsteps;
	SparkStatus status;
	if (!c->paged) {
		const uint64_t win_from = req->position > c->window ? req->position - c->window : 0u;
		status = SparkDraftStageProposeRingBegin(
			&st->ring, req, win_from, c->block, cap, st->stream, DsparkStandardRingCopyCb, st, &rseq, &plan, count);
	} else {
		status = SparkDraftStageProposePagedBegin(
			&st->paged, req, c->block, cap, st->stream, DsparkStandardPagedCopyCb, st, &pseq, &plan, count);
	}
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	tree_en = (plan.tree != 0u && plan.drafts >= 2u) ? 1u : 0u;
	bsteps = plan.drafts < c->branch_len ? plan.drafts : c->branch_len;
	if (!c->paged) {
		status = DsparkStandardPrepareRing(
			st, rseq, req->anchor_token_id, req->position, plan.checked, &req->sampling, plan.drafts, &spl);
	} else {
		status = DsparkStandardPreparePaged(
			st, pseq, req->anchor_token_id, req->position, &req->sampling, plan.drafts, &spl);
	}
	if (status == SPARK_STATUS_OK) {
		DsparkStandardReplayCtx rc = { st, spl, bsteps, tree_en };
		const uint64_t key = ((uint64_t)spl << 16u) | ((uint64_t)tree_en << 8u) | (uint64_t)bsteps;
		status = SparkDrafterGraphRun(&st->graphs, st->stream, key, DsparkStandardReplayCb, &rc);
	}
	status = DsparkSettle(st->stream, status);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	*count = DsparkStdPackPicks(st, req->anchor_token_id, &plan, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

typedef struct DsparkStdCacheReq
{
	uint64_t id, first;
	uint32_t layer, cnt;
	uint16_t *k, *v;
	int64_t *pos;
} DsparkStdCacheReq;

static inline SparkStatus DsparkStdCacheRingRun(void *o, const DsparkStdCacheReq *r)
{
	DsparkStandardState *st = (DsparkStandardState *)o;
	if (st == 0) {
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	return DsparkRingCacheReadback(
		&st->ring, st->cfg->layers, DsparkStdLayerKv(st->cfg), r->id, r->layer, r->k, r->v, r->pos);
}

static inline uint32_t DsparkStdCachePagedBad(
	DsparkStandardState *st,
	const DsparkPagedSequence *s,
	const DsparkStdCacheReq *r)
{
	const DsparkStandardConfig *c = st != 0 ? st->cfg : 0;
	if (s == 0 || c == 0 || r->layer >= c->layers) {
		return 1u;
	}
	if (r->cnt != 0u && (r->k == 0 || r->v == 0)) {
		return 1u;
	}
	return !DsparkPagedSpanHeld(&st->paged, s, r->first, r->cnt) ? 1u : 0u;
}

static inline SparkStatus DsparkStdCachePagedRun(void *o, const DsparkStdCacheReq *r)
{
	DsparkStandardState *st = (DsparkStandardState *)o;
	const DsparkStandardConfig *c = st != 0 ? st->cfg : 0;
	const DsparkPagedSequence *s = st != 0 ? DsparkPagedFind(&st->paged, r->id, 0u) : 0;
	uint64_t at = r->first;
	const uint64_t end = r->first + r->cnt;
	if (DsparkStdCachePagedBad(st, s, r) != 0u) {
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	while (at < end) {
		const uint64_t next_b = (at / c->page_positions + 1u) * c->page_positions;
		const uint64_t stop = end < next_b ? end : next_b;
		const size_t bytes = (size_t)(stop - at) * c->head_dim * sizeof(uint16_t);
		uint32_t h;
		for (h = 0u; h < c->kv_heads; h++) {
			const uint64_t dst = ((uint64_t)h * r->cnt + (at - r->first)) * c->head_dim;
			const uint16_t *sk = DsparkStdPagedKeySlot(c, s, r->layer, h, at);
			if (DsparkReadback(r->k + dst, sk, bytes) != SPARK_STATUS_OK ||
				DsparkReadback(r->v + dst, sk + DsparkStdPageHalf(c), bytes) != SPARK_STATUS_OK) {
				SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			}
		}
		at = stop;
	}
	return SPARK_STATUS_OK;
}

#define DsparkStandardCacheRing(o, id, l, k, v, pos) \
	DsparkStdCacheRingRun((o), &(const DsparkStdCacheReq){ (id), 0u, (l), 0u, (k), (v), (pos) })

#define DsparkStandardCachePaged(o, id, l, first, cnt, k, v) \
	DsparkStdCachePagedRun((o), &(const DsparkStdCacheReq){ (id), (first), (l), (cnt), (k), (v), 0 })

typedef struct DsparkStdDiagReq
{
	uint64_t id, pos;
	uint32_t anchor, layers;
	uint16_t *out;
	uint64_t *ns;
} DsparkStdDiagReq;

static inline SparkStatus DsparkStdRunDiag(DsparkStandardState *st, const DsparkStdDiagReq *r, SparkStatus miss)
{
	const DsparkStandardConfig *c = st != 0 ? st->cfg : 0;
	uint32_t spl = 0u;
	SparkStatus status;
	if (c == 0) {
		SPARK_FAIL(miss);
	}
	if (!c->paged) {
		DsparkRingSequence *s = DsparkRingLive(&st->ring, r->id);
		SparkRowSampling greedy;
		uint64_t chk;
		if (s == 0) {
			SPARK_FAIL(miss);
		}
		memset(&greedy, 0, sizeof(greedy));
		chk = DsparkRingCheckedFrom(c->window, s, r->pos > c->window ? r->pos - c->window : 0u, r->pos);
		status = DsparkStandardPrepareRing(st, s, r->anchor, r->pos, chk, &greedy, 0u, &spl);
	} else {
		const DsparkPagedSequence *s = DsparkPagedFind(&st->paged, r->id, 0u);
		if (s == 0) {
			SPARK_FAIL(miss);
		}
		status = DsparkStandardPreparePaged(st, s, r->anchor, r->pos, 0, 0u, &spl);
	}
	if (status == SPARK_STATUS_OK) {
		status = DsparkStandardRunForward(st, r->layers, spl);
	}
	return DsparkSettle(st->stream, status);
}

static inline SparkStatus DsparkStdFwdDiag(void *o, const DsparkStdDiagReq *r)
{
	DsparkStandardState *st = (DsparkStandardState *)o;
	const uint64_t t0 = SparkMonotonicNs();
	DsparkStdDiagReq sub = *r;
	SparkStatus s;
	sub.layers = st != 0 ? st->cfg->layers : 0u;
	s = DsparkStdRunDiag(st, &sub, SPARK_STATUS_NOT_FOUND);
	if (r->ns != 0) {
		*r->ns = SparkMonotonicNs() - t0;
	}
	if (s == SPARK_STATUS_OK && r->out != 0) {
		return DsparkReadback(r->out, st->forward.y, (size_t)st->cfg->block * st->cfg->hidden * sizeof(uint16_t));
	}
	return s;
}

static inline SparkStatus DsparkStdTraceDiag(void *o, const DsparkStdDiagReq *r)
{
	DsparkStandardState *st = (DsparkStandardState *)o;
	SparkStatus s;
	if (st == 0 || r->out == 0 || r->layers == 0u || r->layers > st->cfg->layers) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	s = DsparkStdRunDiag(st, r, SPARK_STATUS_INVALID_ARGUMENT);
	if (s != SPARK_STATUS_OK) {
		return s;
	}
	return DsparkReadback(r->out, st->forward.hidden, (size_t)st->cfg->block * st->cfg->hidden * sizeof(uint16_t));
}

#define DsparkStandardForwardDiag(o, id, anc, pos, y, ns) \
	DsparkStdFwdDiag((o), &(const DsparkStdDiagReq){ (id), (pos), (anc), 0u, (y), (ns) })

#define DsparkStandardTraceDiag(o, id, anc, pos, lyr, h) \
	DsparkStdTraceDiag((o), &(const DsparkStdDiagReq){ (id), (pos), (anc), (lyr), (h), 0 })

#endif
