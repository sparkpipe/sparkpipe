#ifndef SPARKPIPE_DSPARK_STANDARD_TRANSFORMER_H
#define SPARKPIPE_DSPARK_STANDARD_TRANSFORMER_H

#include "inference/kernels/dspark_draft_stage_common.h"

#define DSPARK_STD_MAX_LAYERS 8u
#define DSPARK_STD_MAX_BLOCK 16u
#define DSPARK_STD_MAX_WINDOW 8192u
#define DSPARK_STD_MAX_RUNS 256u
#define DSPARK_STD_MAX_BRANCHES 2u
#define DSPARK_STD_MAX_BRANCH_LEN 4u

typedef enum DsparkAttnKind { DSPARK_ATTN_RING_SPLIT_MHA64 = 0, DSPARK_ATTN_RING_SPLIT_GQA128 = 1, DSPARK_ATTN_RING_SINGLE_PASS = 2, DSPARK_ATTN_PAGED_GQA128 = 3 } DsparkAttnKind;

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
	uint32_t tokens[DSPARK_STD_MAX_BLOCK];
	float scores[DSPARK_STD_MAX_BLOCK];
	uint32_t alt_tokens[DSPARK_STD_MAX_BLOCK];
	float alt_scores[DSPARK_STD_MAX_BLOCK];
	uint32_t branch_fork[DSPARK_STD_MAX_BRANCHES], branch_len[DSPARK_STD_MAX_BRANCHES];
	uint32_t branch_tokens[DSPARK_STD_MAX_BRANCHES][DSPARK_STD_MAX_BRANCH_LEN];
	float branch_scores[DSPARK_STD_MAX_BRANCHES][DSPARK_STD_MAX_BRANCH_LEN];
} DsparkStandardPicks;

typedef struct DsparkStandardState DsparkStandardState;

typedef struct DsparkStandardConfig
{
	uint32_t hidden, taps, layers, heads, kv_heads, head_dim, head_threads, mlp, block, sliding, window, vocab, draft_vocab, markov, candidates;
	uint32_t branches, branch_len, ingest_rows, split_keys, attn_tile, attn_q_group, sequences_max, page_positions, pages_max, splits_max, split_rows_min, runs_max;
	bool paged, round_rms, use_rope_gain, causal;
	DsparkNormMode head_norm_mode;
	DsparkAttnKind attn_kind;
	const char *log_tag, *bad_pack_fmt, *name_fc, *name_hidden_norm, *name_norm, *name_markov_w1, *name_markov_w2, *name_conf_w, *name_conf_b, *layer_prefix_fmt;
	SparkStatus (*check_shape)(DsparkStandardState *state, const SparkJsonDocument *document);
} DsparkStandardConfig;

typedef struct DsparkStandardForward
{
	DsparkStandardDraft *host_draft, *draft;
	uint16_t **host_pages, **pages;
	DsparkStandardPicks *host_picks, *picks;
	uint16_t *hidden, *x, *q, *q_roped, *k, *k_roped, *v, *attended, *projected, *residual, *gate, *up, *act, *mlp, *y, *logits;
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
	const uint16_t *fc, *hidden_norm, *norm, *embed, *head, *markov_previous, *markov_next, *confidence_weight, *confidence_bias;
	const int64_t *d2t;
	DsparkStandardLayer layers[DSPARK_STD_MAX_LAYERS];
	DsparkStandardForward forward;
	uint16_t *host_taps, *taps, *features_raw, *features, *keys_raw, *values_raw, *caches;
	uint32_t *host_positions, *positions;
	DsparkRingPool ring;
	DsparkPagedPool paged;
	uint64_t frames, rows;
};

static inline uint64_t DsparkStdLayerKv(const DsparkStandardConfig *c) { return (uint64_t)c->kv_heads * (c->window + c->block) * c->head_dim; }
static inline uint64_t DsparkStdPageHalf(const DsparkStandardConfig *c) { return (uint64_t)c->kv_heads * c->page_positions * c->head_dim; }
static inline uint64_t DsparkStdPageBytes(const DsparkStandardConfig *c) { return (uint64_t)c->layers * 2u * DsparkStdPageHalf(c) * sizeof(uint16_t); }
static inline uint64_t DsparkStdSeqElements(const DsparkStandardConfig *c) { return 2u * (uint64_t)c->layers * DsparkStdLayerKv(c); }
static inline uint32_t DsparkStdPartialSplits(const DsparkStandardConfig *c) { return c->paged ? c->splits_max : (c->split_keys != 0u ? (c->window + c->split_keys - 1u) / c->split_keys : 0u); }

static inline uint16_t *DsparkStdPagedKeySlot(const DsparkStandardConfig *c, const DsparkPagedSequence *s, uint32_t l, uint32_t h, uint64_t pos)
{ return s->pages[pos / c->page_positions] + (uint64_t)l * 2u * DsparkStdPageHalf(c) + ((uint64_t)h * c->page_positions + (pos % c->page_positions)) * c->head_dim; }

static inline SparkStatus DsparkStandardWeights(DsparkStandardState *state, const char *pack_path)
{
	const DsparkStandardConfig *c = state->cfg;
	const uint32_t tap_width = c->taps * c->hidden, q_width = c->heads * c->head_dim, kv_width = c->kv_heads * c->head_dim;
	SparkJsonDocument document;
	uint64_t payload_base = 0u;
	SparkStatus status;
	memset(&document, 0, sizeof(document));
	status = DsparkLoadManifest(pack_path, &document, &payload_base);
	if ( status == SPARK_STATUS_OK ) status = c->check_shape(state, &document);
	if ( status == SPARK_STATUS_OK )
	{
		const DsparkBf16Spec plain[] = {
			{c->name_fc, (uint64_t)c->hidden * tap_width, &state->fc}, {c->name_hidden_norm, c->hidden, &state->hidden_norm},
			{c->name_norm, c->hidden, &state->norm}, {"target.embed", (uint64_t)c->vocab * c->hidden, &state->embed},
			{"target.head", (uint64_t)c->draft_vocab * c->hidden, &state->head}, {c->name_markov_w1, (uint64_t)c->vocab * c->markov, &state->markov_previous},
			{c->name_markov_w2, (uint64_t)c->draft_vocab * c->markov, &state->markov_next}, {c->name_conf_w, c->hidden + c->markov, &state->confidence_weight},
			{c->name_conf_b, 1u, &state->confidence_bias},
		};
		status = DsparkLoadBf16Table(state->pack, &document, payload_base, c->log_tag, plain, (uint32_t)(sizeof(plain) / sizeof(plain[0])));
	}
	if ( c->draft_vocab != c->vocab && status == SPARK_STATUS_OK )
	{
		const void *d2t_slice = 0;
		status = DsparkTensorBytes(state->pack, &document, payload_base, c->log_tag, "d2t", (uint64_t)c->draft_vocab * sizeof(int64_t), &d2t_slice);
		if ( status == SPARK_STATUS_OK ) state->d2t = (const int64_t *)d2t_slice;
	}
	for ( uint32_t l = 0u; l < c->layers && status == SPARK_STATUS_OK; l++ )
	{
		DsparkStandardLayer *w = &state->layers[l];
		const DsparkBf16Spec tensors[] = {
			{"input_layernorm.weight", c->hidden, &w->input_norm}, {"post_attention_layernorm.weight", c->hidden, &w->post_norm},
			{"self_attn.q_proj.weight", (uint64_t)q_width * c->hidden, &w->q}, {"self_attn.k_proj.weight", (uint64_t)kv_width * c->hidden, &w->k},
			{"self_attn.v_proj.weight", (uint64_t)kv_width * c->hidden, &w->v}, {"self_attn.o_proj.weight", (uint64_t)c->hidden * q_width, &w->o},
			{"self_attn.q_norm.weight", c->head_dim, &w->q_norm}, {"self_attn.k_norm.weight", c->head_dim, &w->k_norm},
			{"mlp.gate_proj.weight", (uint64_t)c->mlp * c->hidden, &w->gate}, {"mlp.up_proj.weight", (uint64_t)c->mlp * c->hidden, &w->up},
			{"mlp.down_proj.weight", (uint64_t)c->hidden * c->mlp, &w->down},
		};
		status = DsparkLoadPrefixedBf16Table(state->pack, &document, payload_base, c->log_tag, c->layer_prefix_fmt, l, tensors, (uint32_t)(sizeof(tensors) / sizeof(tensors[0])));
	}
	SparkJsonDocumentDestroy(&document);
	return status;
}

static inline SparkStatus DsparkStandardScratch(DsparkStandardState *state, uint64_t context_bytes)
{
	const DsparkStandardConfig *c = state->cfg;
	const uint32_t tap_width = c->taps * c->hidden, q_width = c->heads * c->head_dim, kv_width = c->kv_heads * c->head_dim;
	DsparkStandardForward *f = &state->forward;
	int multiprocessors = 0;
	if ( !c->paged )
	{
		if ( !DsparkRingPoolInit(&state->ring, c->window, c->sequences_max, context_bytes, DsparkStdSeqElements(c), &state->caches) )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	else
	{
		DsparkPagedPoolConfig(&state->paged, c->page_positions, c->pages_max, DsparkStdPageBytes(c), c->sequences_max, c->runs_max, context_bytes);
		if ( !DSPARK_HOST(f->host_pages, c->pages_max) || !DSPARK_DEVICE(f->pages, c->pages_max) || !DSPARK_DEVICE(f->k_roped, c->block * kv_width) )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ( c->attn_kind != DSPARK_ATTN_RING_SINGLE_PASS &&
		!DSPARK_DEVICE(f->partials, (uint64_t)c->heads * DsparkStdPartialSplits(c) * c->block * (c->head_dim + 2u)) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( SparkGpuDeviceGetAttribute(&multiprocessors, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS ||
		!DSPARK_HOST(state->host_taps, (size_t)c->ingest_rows * tap_width) || !DSPARK_HOST(state->host_positions, c->ingest_rows) ||
		!DSPARK_HOST(f->host_draft, 1u) || !DSPARK_HOST(f->host_picks, 1u) ||
		!DSPARK_DEVICE(state->taps, (uint64_t)c->ingest_rows * tap_width) || !DSPARK_DEVICE(state->positions, c->ingest_rows) ||
		!DSPARK_DEVICE(state->features_raw, (uint64_t)c->ingest_rows * c->hidden) || !DSPARK_DEVICE(state->features, (uint64_t)c->ingest_rows * c->hidden) ||
		!DSPARK_DEVICE(state->keys_raw, (uint64_t)c->ingest_rows * kv_width) || !DSPARK_DEVICE(state->values_raw, (uint64_t)c->ingest_rows * kv_width) ||
		!DSPARK_DEVICE(f->draft, 1u) || !DSPARK_DEVICE(f->picks, 1u) || !DSPARK_DEVICE(f->hidden, c->block * c->hidden) ||
		!DSPARK_DEVICE(f->x, c->block * c->hidden) || !DSPARK_DEVICE(f->q, c->block * q_width) || !DSPARK_DEVICE(f->q_roped, c->block * q_width) ||
		!DSPARK_DEVICE(f->k, c->block * kv_width) || !DSPARK_DEVICE(f->v, c->block * kv_width) || !DSPARK_DEVICE(f->attended, c->block * q_width) ||
		!DSPARK_DEVICE(f->projected, c->block * c->hidden) || !DSPARK_DEVICE(f->residual, c->block * c->hidden) ||
		!DSPARK_DEVICE(f->gate, c->block * c->mlp) || !DSPARK_DEVICE(f->up, c->block * c->mlp) || !DSPARK_DEVICE(f->act, c->block * c->mlp) ||
		!DSPARK_DEVICE(f->mlp, c->block * c->hidden) || !DSPARK_DEVICE(f->y, c->block * c->hidden) ||
		!DSPARK_DEVICE(f->logits, (uint64_t)c->block * c->draft_vocab) || SparkDrafterTopkBf16Alloc(&f->topk_ws, c->block) != SPARK_STATUS_OK ||
		!DSPARK_DEVICE(f->candidates, c->block * c->candidates) || !DSPARK_DEVICE(f->markov_row, c->branches * c->candidates) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	state->multiprocessors = (uint32_t)multiprocessors;
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkStandardIngestRows(DsparkStandardState *state, DsparkRingSequence *sequence, uint32_t rows)
{
	const DsparkStandardConfig *c = state->cfg;
	const uint32_t kv_width = c->kv_heads * c->head_dim, columns = c->window + c->block;
	const uint64_t layer_kv = DsparkStdLayerKv(c), page_half = DsparkStdPageHalf(c), page_layer = 2u * page_half;
	const float gain = c->use_rope_gain ? state->rope_gain : 1.0f;
	SparkStatus status = DsparkGemm(state->fc, state->taps, state->features_raw, rows, c->taps * c->hidden, c->hidden, state->multiprocessors, state->stream);
	if ( status == SPARK_STATUS_OK &&
		DsparkLaunchRmsBf16(c->round_rms, state->features_raw, state->hidden_norm, state->features, rows, c->hidden, state->epsilon, state->stream) != SPARK_GPU_SUCCESS )
		status = SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t l = 0u; l < c->layers && status == SPARK_STATUS_OK; l++ )
	{
		status = DsparkGemm(state->layers[l].k, state->features, state->keys_raw, rows, c->hidden, kv_width, state->multiprocessors, state->stream);
		if ( status == SPARK_STATUS_OK )
			status = DsparkGemm(state->layers[l].v, state->features, state->values_raw, rows, c->hidden, kv_width, state->multiprocessors, state->stream);
		if ( status != SPARK_STATUS_OK ) break;
		if ( !c->paged )
		{
			if ( DsparkLaunchHeadNormRopeRing(c->head_threads, c->head_dim, c->window, columns, c->head_norm_mode, state->keys_raw,
					state->layers[l].k_norm, state->rope_inverse, gain, state->positions, rows, c->kv_heads, state->epsilon, (uint16_t *)0,
					sequence->cache + (uint64_t)(2u * l) * layer_kv, (const uint64_t *)0, (const uint32_t *)0, 0ull, 1u, state->stream) != SPARK_GPU_SUCCESS ||
				DsparkLaunchStoreValuesRing(kv_width, c->head_dim, c->window, columns, state->values_raw, state->positions, (const uint64_t *)0,
					(const uint32_t *)0, 0ull, sequence->cache + (uint64_t)(2u * l + 1u) * layer_kv, rows, state->stream) != SPARK_GPU_SUCCESS )
				status = SPARK_STATUS_INTERNAL_ERROR;
		}
		else if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_head_norm_rope_paged_128, rows * c->kv_heads, 1u, c->head_dim, 0u, state->stream,
				DA_P(state->keys_raw), DA_P(state->layers[l].k_norm), DA_P(state->rope_inverse), DA_P(state->positions), DA_P(0),
				DA_P(state->forward.pages), DA_P(0), DA_P(0), DA_U64((uint64_t)l * page_layer), DA_U32(c->kv_heads), DA_U32(c->head_dim),
				DA_U32(c->page_positions), DA_U32(c->page_positions), DA_U32(DSPARK_NORM_BF16_OUT), DA_U32(0u), DA_F32(1.0f), DA_F32(state->epsilon)) != SPARK_GPU_SUCCESS ||
			DSPARK_DRAFTERS(DRAFTERSSKL2_draft_store_values_paged_256, rows, 1u, DSPARK_THREADS, 0u, state->stream,
				DA_P(state->values_raw), DA_P(state->positions), DA_P(0), DA_P(0), DA_P(state->forward.pages), DA_U64((uint64_t)l * page_layer + page_half),
				DA_U32(kv_width), DA_U32(c->head_dim), DA_U32(c->page_positions), DA_U32(c->page_positions)) != SPARK_GPU_SUCCESS )
			status = SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( status == SPARK_STATUS_OK && SparkGpuGetLastError() != SPARK_GPU_SUCCESS ) status = SPARK_STATUS_INTERNAL_ERROR;
	return DsparkSettle(state->stream, status);
}

static inline SparkStatus DsparkStandardRingIngestCb(DsparkRingSequence *s, uint32_t part, void *ctx) { return DsparkStandardIngestRows((DsparkStandardState *)ctx, s, part); }
static inline SparkStatus DsparkStandardPagedWriteCb(DsparkPagedSequence *s, uint64_t first, uint32_t part, void *ctx) { (void)s; (void)first; return DsparkStandardIngestRows((DsparkStandardState *)ctx, (DsparkRingSequence *)0, part); }

static inline SparkStatus DsparkStandardPagedBeforeCb(DsparkPagedSequence *s, void *ctx)
{
	DsparkStandardState *st = (DsparkStandardState *)ctx;
	for ( uint32_t p = 0u; p < s->page_count; p++ ) st->forward.host_pages[p] = s->pages[p];
	if ( SparkGpuMemcpyAsync(st->forward.pages, st->forward.host_pages, (size_t)s->page_count * sizeof(*st->forward.host_pages),
			SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS )
		{ (void)SparkGpuStreamSynchronize(st->stream); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkStandardIngest(void *opaque, const SparkTapStreamReaderFrame *frame)
{
	DsparkStandardState *st = (DsparkStandardState *)opaque;
	const DsparkStandardConfig *c = st->cfg;
	if ( !c->paged )
		return DsparkRingIngestFrame(&st->ring, c->taps, c->hidden, c->ingest_rows, frame, st->host_taps, st->host_positions,
			st->taps, st->positions, st->stream, &st->frames, &st->rows, DsparkStandardRingIngestCb, st);
	return DsparkPagedIngestFrame(&st->paged, c->taps, c->hidden, c->ingest_rows, frame, st->host_taps, st->host_positions,
		st->taps, st->positions, st->stream, &st->frames, &st->rows, DsparkStandardPagedBeforeCb, DsparkStandardPagedWriteCb, st);
}

static inline SparkStatus DsparkStandardPrepareRing(DsparkStandardState *st, DsparkRingSequence *seq, uint32_t anchor, uint64_t pos,
	uint64_t checked, const SparkRowSampling *samp, uint32_t drafts, uint32_t *splits_out)
{
	const DsparkStandardConfig *c = st->cfg;
	DsparkStandardDraft *d = st->forward.host_draft;
	uint32_t splits = 0u;
	if ( anchor >= c->vocab || pos + c->block > UINT32_MAX ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(d, 0, offsetof(DsparkStandardDraft, valid));
	d->cache = seq->cache;
	for ( uint32_t r = 0u; r < c->block; r++ ) d->positions[r] = (uint32_t)(pos + r);
	d->anchor = anchor; d->mask = st->mask_token; d->position = (uint32_t)pos; d->seed = samp->seed;
	d->inverse_temperature = samp->inverse_temperature; d->nucleus = samp->nucleus < 1.0f ? samp->nucleus : 0.0f;
	d->scale = samp->inverse_temperature > 0.0f ? samp->inverse_temperature : 1.0f; d->top_k = samp->top_k; d->drafts = drafts;
	DsparkRingSpan(c->window, c->block, c->sliding, false, seq, checked, pos, &d->start, &d->block_at, &d->masked, d->valid, c->window);
	if ( c->split_keys != 0u ) { splits = (d->block_at - d->start + c->split_keys - 1u) / c->split_keys; d->splits = splits; }
	if ( splits_out != 0 ) *splits_out = splits;
	if ( SparkGpuMemcpyAsync(st->forward.draft, d, offsetof(DsparkStandardDraft, valid) + c->window, SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkStandardPreparePaged(DsparkStandardState *st, const DsparkPagedSequence *seq, uint32_t anchor,
	uint64_t pos, const SparkRowSampling *samp, uint32_t drafts, uint32_t *splits_out)
{
	const DsparkStandardConfig *c = st->cfg;
	DsparkStandardForward *f = &st->forward;
	const uint32_t pages = seq != 0 ? seq->page_count : 0u;
	uint32_t held = 0u, splits = 0u, split_rows = 0u;
	SparkStatus status;
	if ( anchor >= c->vocab || pos + c->block > (uint64_t)c->pages_max * c->page_positions ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(f->host_draft, 0, offsetof(DsparkStandardDraft, valid));
	status = DsparkPagedBuildRuns(&st->paged, seq, pos, &f->host_draft->runs, f->host_draft->run_first, f->host_draft->run_position, &held);
	if ( status != SPARK_STATUS_OK ) return status;
	for ( uint32_t r = 0u; r < c->block; r++ ) f->host_draft->positions[r] = (uint32_t)(pos + r);
	f->host_draft->anchor = anchor; f->host_draft->mask = st->mask_token; f->host_draft->position = (uint32_t)pos;
	f->host_draft->scale = (samp != 0 && samp->inverse_temperature > 0.0f) ? samp->inverse_temperature : 1.0f;
	if ( samp != 0 ) { f->host_draft->seed = samp->seed; f->host_draft->top_k = samp->top_k; f->host_draft->inverse_temperature = samp->inverse_temperature; f->host_draft->nucleus = samp->nucleus < 1.0f ? samp->nucleus : 0.0f; }
	if ( held != 0u )
	{
		splits = (held + c->split_rows_min - 1u) / c->split_rows_min;
		splits = splits > c->splits_max ? c->splits_max : splits;
		split_rows = ((held + splits - 1u) / splits + c->attn_tile - 1u) / c->attn_tile * c->attn_tile;
		splits = (held + split_rows - 1u) / split_rows;
	}
	f->host_draft->held = held; f->host_draft->splits = splits; f->host_draft->split_rows = split_rows; f->host_draft->drafts = drafts;
	for ( uint32_t p = 0u; p < pages; p++ ) f->host_pages[p] = seq->pages[p];
	if ( SparkGpuMemcpyAsync(f->draft, f->host_draft, offsetof(DsparkStandardDraft, valid), SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS ||
		(pages != 0u && SparkGpuMemcpyAsync(f->pages, f->host_pages, (size_t)pages * sizeof(*f->host_pages), SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS) )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	*splits_out = splits;
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkStandardRunForward(DsparkStandardState *st, uint32_t layers, uint32_t splits)
{
	const DsparkStandardConfig *c = st->cfg;
	DsparkStandardForward *f = &st->forward;
	const SparkGpuStream s = st->stream;
	const uint32_t qw = c->heads * c->head_dim, kvw = c->kv_heads * c->head_dim, cols = c->window + c->block;
	const uint64_t lkv = DsparkStdLayerKv(c), phalf = DsparkStdPageHalf(c), player = 2u * phalf;
	const uint32_t qgrp = (c->heads / c->kv_heads) / c->attn_q_group, psplits = DsparkStdPartialSplits(c);
	const float gain = c->use_rope_gain ? st->rope_gain : 1.0f;
	const uint64_t *cptr = (const uint64_t *)(const void *)&f->draft->cache;
	SparkStatus status = SPARK_STATUS_OK;
	if ( DsparkLaunchEmbedBf16(st->embed, &f->draft->anchor, &f->draft->mask, f->hidden, c->block, c->hidden, s) != SPARK_GPU_SUCCESS ||
		DsparkLaunchRmsBf16(c->round_rms, f->hidden, st->layers[0].input_norm, f->x, c->block, c->hidden, st->epsilon, s) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t l = 0u; l < layers && status == SPARK_STATUS_OK; l++ )
	{
		const DsparkStandardLayer *w = &st->layers[l];
		status = DsparkGemm(w->q, f->x, f->q, c->block, c->hidden, qw, st->multiprocessors, s);
		if ( status == SPARK_STATUS_OK ) status = DsparkGemm(w->k, f->x, f->k, c->block, c->hidden, kvw, st->multiprocessors, s);
		if ( status == SPARK_STATUS_OK ) status = DsparkGemm(w->v, f->x, f->v, c->block, c->hidden, kvw, st->multiprocessors, s);
		if ( status != SPARK_STATUS_OK ) break;
		if ( !c->paged )
		{
			const uint64_t koff = (uint64_t)(2u * l) * lkv, voff = koff + lkv;
			if ( DsparkLaunchHeadNormRopeRing(c->head_threads, c->head_dim, c->window, cols, c->head_norm_mode, f->q, w->q_norm, st->rope_inverse, gain,
					f->draft->positions, c->block, c->heads, st->epsilon, f->q_roped, (uint16_t *)0, cptr, &f->draft->block_at, 0ull, 0u, s) != SPARK_GPU_SUCCESS ||
				DsparkLaunchHeadNormRopeRing(c->head_threads, c->head_dim, c->window, cols, c->head_norm_mode, f->k, w->k_norm, st->rope_inverse, gain,
					f->draft->positions, c->block, c->kv_heads, st->epsilon, (uint16_t *)0, (uint16_t *)0, cptr, &f->draft->block_at, koff, 0u, s) != SPARK_GPU_SUCCESS ||
				DsparkLaunchStoreValuesRing(kvw, c->head_dim, c->window, cols, f->v, (const uint32_t *)0, cptr, &f->draft->block_at, voff, (uint16_t *)0, c->block, s) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( c->attn_kind == DSPARK_ATTN_RING_SPLIT_MHA64 )
			{
				if ( (splits != 0u && DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ring_split_mha64_256, c->heads, splits, c->block * DSPARK_WARP, 0u, s,
						DA_P(f->q_roped), DA_P(cptr), DA_P(&f->draft->start), DA_P(&f->draft->block_at), DA_P(&f->draft->masked), DA_P(f->draft->valid),
						DA_P(f->partials), DA_U64(koff), DA_U64(voff), DA_U32(c->heads), DA_U32(cols), DA_U32(c->split_keys), DA_U32(psplits), DA_F32(st->softmax_scale)) != SPARK_GPU_SUCCESS) ||
					DsparkLaunchAttentionMerge(c->heads, c->kv_heads, c->block, cols, c->head_dim, psplits, c->causal, false, false, f->q_roped,
						(const uint16_t *)0, (const uint16_t *)0, koff, voff, cptr, &f->draft->block_at, &f->draft->splits, st->softmax_scale, f->partials, f->attended, s) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else if ( c->attn_kind == DSPARK_ATTN_RING_SPLIT_GQA128 )
			{
				if ( (splits != 0u && DSPARK_DRAFTERS(DRAFTERSSKL2_draft_split_gqa128_ring_256, c->kv_heads * qgrp, splits, DSPARK_THREADS, 0u, s,
						DA_P(f->q_roped), DA_P(cptr), DA_P(&f->draft->start), DA_P(&f->draft->block_at), DA_P(&f->draft->masked), DA_P(f->draft->valid),
						DA_P(0), DA_P(f->partials), DA_U64(koff), DA_U64(lkv), DA_U32(c->heads), DA_U32(c->kv_heads), DA_U32(qgrp), DA_U32(c->block),
						DA_U32(cols), DA_U32(c->split_keys), DA_U32(psplits), DA_F32(st->softmax_scale)) != SPARK_GPU_SUCCESS) ||
					DsparkLaunchAttentionMerge(c->heads, c->kv_heads, c->block, cols, c->head_dim, psplits, c->causal, false, false, f->q_roped,
						(const uint16_t *)0, (const uint16_t *)0, koff, voff, cptr, &f->draft->block_at, &f->draft->splits, st->softmax_scale, f->partials, f->attended, s) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else if ( c->attn_kind == DSPARK_ATTN_RING_SINGLE_PASS &&
				DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ring_single_pass_160, c->heads, 1u, c->block * DSPARK_WARP, 0u, s,
					DA_P(f->q_roped), DA_P(cptr), DA_P(&f->draft->start), DA_P(&f->draft->block_at), DA_P(&f->draft->masked), DA_P(f->draft->valid),
					DA_P(f->attended), DA_U64(koff), DA_U64(lkv), DA_U32(c->heads), DA_U32(cols), DA_F32(st->softmax_scale)) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_head_norm_rope_paged_128, c->block * c->heads, 1u, c->head_dim, 0u, s,
				DA_P(f->q), DA_P(w->q_norm), DA_P(st->rope_inverse), DA_P(f->draft->positions), DA_P(f->q_roped), DA_P(0), DA_P(0), DA_P(0),
				DA_U64(0ull), DA_U32(c->heads), DA_U32(c->head_dim), DA_U32(c->page_positions), DA_U32(c->page_positions), DA_U32(DSPARK_NORM_BF16_OUT),
				DA_U32(0u), DA_F32(1.0f), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS ||
			DSPARK_DRAFTERS(DRAFTERSSKL2_draft_head_norm_rope_paged_128, c->block * c->kv_heads, 1u, c->head_dim, 0u, s,
				DA_P(f->k), DA_P(w->k_norm), DA_P(st->rope_inverse), DA_P(f->draft->positions), DA_P(f->k_roped), DA_P(0), DA_P(0), DA_P(0),
				DA_U64(0ull), DA_U32(c->kv_heads), DA_U32(c->head_dim), DA_U32(c->page_positions), DA_U32(c->page_positions), DA_U32(DSPARK_NORM_BF16_OUT),
				DA_U32(0u), DA_F32(1.0f), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS ||
			(splits != 0u && DSPARK_DRAFTERS(DRAFTERSSKL2_draft_split_gqa128_paged_256, c->kv_heads * qgrp, splits, DSPARK_THREADS, 0u, s,
				DA_P(f->q_roped), DA_P(f->pages), DA_P(&f->draft->held), DA_P(&f->draft->split_rows), DA_P(&f->draft->runs), DA_P(f->draft->run_first),
				DA_P(f->draft->run_position), DA_P(f->partials), DA_U64((uint64_t)l * player), DA_U64(phalf), DA_U32(c->heads), DA_U32(c->kv_heads),
				DA_U32(qgrp), DA_U32(c->block), DA_U32(c->page_positions), DA_U32(0u), DA_U32(c->splits_max), DA_F32(st->softmax_scale)) != SPARK_GPU_SUCCESS) ||
			DsparkLaunchAttentionMerge(c->heads, c->kv_heads, c->block, 0u, c->head_dim, c->splits_max, false, true, false, f->q_roped, f->k_roped, f->v,
				0ull, 0ull, (const uint64_t *)0, (const uint32_t *)0, &f->draft->splits, st->softmax_scale, f->partials, f->attended, s) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		status = DsparkGemm(w->o, f->attended, f->projected, c->block, qw, c->hidden, st->multiprocessors, s);
		if ( status != SPARK_STATUS_OK ) break;
		if ( DsparkLaunchResidualRmsBf16(c->round_rms, f->hidden, f->projected, w->post_norm, f->residual, f->x, c->block, c->hidden, st->epsilon, s) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		status = DsparkGemm(w->gate, f->x, f->gate, c->block, c->hidden, c->mlp, st->multiprocessors, s);
		if ( status == SPARK_STATUS_OK ) status = DsparkGemm(w->up, f->x, f->up, c->block, c->hidden, c->mlp, st->multiprocessors, s);
		if ( status != SPARK_STATUS_OK ) break;
		if ( DsparkLaunchSwiglu(f->gate, f->up, f->act, 2u * st->multiprocessors, c->block * c->mlp, s) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		status = DsparkGemm(w->down, f->act, f->mlp, c->block, c->mlp, c->hidden, st->multiprocessors, s);
		if ( status != SPARK_STATUS_OK ) break;
		if ( l + 1u < layers )
		{
			if ( DsparkLaunchResidualRmsBf16(c->round_rms, f->residual, f->mlp, st->layers[l + 1u].input_norm, f->hidden, f->x, c->block, c->hidden, st->epsilon, s) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( layers == c->layers )
		{
			if ( DsparkLaunchResidualRmsBf16(c->round_rms, f->residual, f->mlp, st->norm, f->hidden, f->y, c->block, c->hidden, st->epsilon, s) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( DsparkLaunchResidual(f->residual, f->mlp, f->hidden, 2u * st->multiprocessors, c->block * c->hidden, s) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( status != SPARK_STATUS_OK ) return status;
	if ( SparkGpuGetLastError() != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkStandardHeads(DsparkStandardState *st, uint32_t branch_steps, uint32_t tree_enabled)
{
	const DsparkStandardConfig *c = st->cfg;
	DsparkStandardForward *f = &st->forward;
	const DsparkMarkovShape shape = { c->block, c->hidden, c->vocab, c->draft_vocab, c->markov, c->candidates, c->branches, DSPARK_STD_MAX_BRANCH_LEN, c->draft_vocab != c->vocab };
	const DsparkMarkovDraftView dv = { &f->draft->seed, &f->draft->anchor, &f->draft->position, &f->draft->top_k, &f->draft->inverse_temperature, &f->draft->nucleus, &f->draft->drafts, &f->draft->scale };
	const DsparkMarkovPicksView pv = { f->picks->tokens, f->picks->scores, f->picks->alt_tokens, f->picks->alt_scores, f->picks->branch_fork, f->picks->branch_len, &f->picks->branch_tokens[0][0], &f->picks->branch_scores[0][0], f->picks, f->host_picks, sizeof(*f->picks) };
	return DsparkLaunchMarkovHeads(&shape, st->head, f->y, f->logits, &f->topk_ws, f->candidates, f->markov_row, st->markov_previous, st->markov_next, st->d2t, st->confidence_weight, st->confidence_bias, &dv, &pv, branch_steps, tree_enabled, st->multiprocessors, st->stream);
}

static inline SparkStatus DsparkStandardClose(void *opaque)
{
	DsparkStandardState *st = (DsparkStandardState *)opaque;
	SparkStatus status = SPARK_STATUS_OK;
	if ( st == 0 ) return SPARK_STATUS_OK;
	if ( st->stream != 0 ) (void)SparkGpuStreamSynchronize(st->stream);
	SparkDrafterGraphCacheDestroy(&st->graphs);
	if ( st->cfg != 0 && st->cfg->paged ) DsparkPagedFreeAll(&st->paged);
	{
		DsparkStandardForward *f = &st->forward;
		void *buffers[] = { f->draft, f->pages, f->picks, f->hidden, f->x, f->q, f->q_roped, f->k, f->k_roped, f->v, f->partials, f->attended, f->projected, f->residual, f->gate, f->up, f->act, f->mlp, f->y, f->logits, f->candidates, f->markov_row, st->caches, st->taps, st->positions, st->features_raw, st->features, st->keys_raw, st->values_raw, st->rope_inverse };
		void *host_buffers[] = { f->host_draft, (void *)f->host_pages, f->host_picks, st->host_taps, st->host_positions };
		SparkDrafterTopkBf16Free(&f->topk_ws);
		DsparkFreeDeviceBuffers(buffers, (uint32_t)(sizeof(buffers) / sizeof(buffers[0])));
		DsparkFreeHostBuffers(host_buffers, (uint32_t)(sizeof(host_buffers) / sizeof(host_buffers[0])));
	}
	if ( st->stream != 0 ) (void)SparkGpuStreamDestroy(st->stream);
	if ( st->pack != 0 ) status = SparkWeightdLazyPackDestroy(st->pack);
	DsparkRingPoolDestroy(&st->ring);
	free(st);
	return status;
}

static inline SparkStatus DsparkStandardInitCb(void *opaque, const SparkDrafterModuleLane *lane)
{
	DsparkStandardState *st = (DsparkStandardState *)opaque;
	SparkStatus status = DsparkStandardWeights(st, lane->pack_path);
	if ( status == SPARK_STATUS_OK ) status = DsparkStandardScratch(st, lane->context_bytes);
	if ( status == SPARK_STATUS_OK ) status = DsparkSettle(st->stream, SPARK_STATUS_OK);
	return status;
}

static inline uint32_t DsparkStandardCapCb(const void *opaque) { return ((const DsparkStandardState *)opaque)->ring.capacity; }

static inline SparkStatus DsparkStandardOpen(const DsparkStandardConfig *cfg, const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind)
{
	DsparkStandardState *st = (DsparkStandardState *)calloc(1u, sizeof(*st));
	if ( st != 0 ) st->cfg = cfg;
	return DsparkDrafterOpen(lane, cfg->paged ? DsparkStdPageBytes(cfg) : DsparkStdSeqElements(cfg) * sizeof(uint16_t),
		cfg->paged ? "lane %s has a context cap below one context page" : "lane %s has a context cap below one sequence's window",
		cfg->bad_pack_fmt, !cfg->paged, state_out, bind, st, st != 0 ? &st->pack : 0, st != 0 ? &st->stream : 0,
		DsparkStandardClose, DsparkStandardInitCb, DsparkStandardCapCb);
}

static inline SparkStatus DsparkStandardRingCopyCb(DsparkRingSequence *d, const DsparkRingSequence *s, uint32_t slot, uint32_t n, void *ctx)
{ const DsparkStandardState *st = (const DsparkStandardState *)ctx; const DsparkStandardConfig *c = st->cfg; return DsparkRingCopyKvRange(c->layers, c->kv_heads, c->window + c->block, c->head_dim, d, s, slot, n, st->stream); }

static inline SparkStatus DsparkStandardPagedCopyCb(DsparkPagedSequence *d, const DsparkPagedSequence *s, uint64_t at, uint64_t end, void *ctx)
{
	DsparkStandardState *st = (DsparkStandardState *)ctx;
	const DsparkStandardConfig *c = st->cfg;
	const uint64_t half = DsparkStdPageHalf(c);
	while ( at < end )
	{
		const uint64_t stop = end < (at / c->page_positions + 1u) * c->page_positions ? end : (at / c->page_positions + 1u) * c->page_positions;
		const size_t bytes = (size_t)(stop - at) * c->head_dim * sizeof(uint16_t);
		for ( uint32_t l = 0u; l < c->layers; l++ )
			for ( uint32_t h = 0u; h < c->kv_heads; h++ )
			{
				uint16_t *dk = DsparkStdPagedKeySlot(c, d, l, h, at);
				const uint16_t *sk = DsparkStdPagedKeySlot(c, s, l, h, at);
				if ( SparkGpuMemcpyAsync(dk, sk, bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS ||
					SparkGpuMemcpyAsync(dk + half, sk + half, bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			}
		at = stop;
	}
	return SPARK_STATUS_OK;
}

typedef struct DsparkStandardReplayCtx { DsparkStandardState *state; uint32_t splits, branch_steps, tree_enabled; } DsparkStandardReplayCtx;
static inline SparkStatus DsparkStandardReplayCb(void *opaque)
{
	DsparkStandardReplayCtx *rc = (DsparkStandardReplayCtx *)opaque;
	SparkStatus inner = DsparkStandardRunForward(rc->state, rc->state->cfg->layers, rc->splits);
	return inner == SPARK_STATUS_OK ? DsparkStandardHeads(rc->state, rc->branch_steps, rc->tree_enabled) : inner;
}

static inline SparkStatus DsparkStandardPropose(void *opaque, const SparkDraftServerRequest *req, SparkDraftBridgeNode *nodes, uint32_t cap, uint32_t *count)
{
	DsparkStandardState *st = (DsparkStandardState *)opaque;
	const DsparkStandardConfig *c = st->cfg;
	const uint32_t source = req->speculator_mask & (~req->speculator_mask + 1u);
	const uint32_t requested = req->depth < req->max_depth ? req->depth : req->max_depth;
	const uint32_t limit = req->node_capacity != 0u && req->node_capacity < cap ? req->node_capacity : cap;
	uint32_t drafts = requested, splits = 0u;
	DsparkRingSequence *rseq = 0;
	DsparkPagedSequence *pseq = 0;
	uint64_t checked = 0u;
	SparkStatus status;
	*count = 0u;
	if ( limit == 0u ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( !c->paged )
	{
		const uint64_t first = req->position > c->window ? req->position - c->window : 0u;
		checked = first;
		status = DsparkRingPrepareProposeContext(&st->ring, req, first, st->stream, &rseq, &checked, DsparkStandardRingCopyCb, st);
		if ( status != SPARK_STATUS_OK ) return status;
	}
	else
	{
		pseq = DsparkPagedFind(&st->paged, req->sequence_id, 0u);
		if ( DsparkPagedCovers(&st->paged, pseq, req->position) == 0u ) return SPARK_DRAFTER_MODULE_PROPOSE_AWAIT_TAPS;
		if ( pseq != 0 && DsparkPagedComplete(&st->paged, pseq, req->position) == 0u )
		{
			status = DsparkPagedFillFromDonors(&st->paged, pseq, req, DsparkStandardPagedCopyCb, st);
			if ( status != SPARK_STATUS_OK ) return DsparkSettle(st->stream, status);
		}
		if ( pseq != 0 && DsparkPagedTokensMatch(&st->paged, pseq, req) == 0u ) return DsparkSettle(st->stream, SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT);
	}
	drafts = drafts < c->block ? drafts : c->block;
	drafts = drafts < limit - 1u ? drafts : limit - 1u;
	{
		const uint32_t tree = limit > (requested > drafts ? requested : drafts) + 1u ? 1u : 0u;
		const uint32_t tree_enabled = tree != 0u && drafts >= 2u ? 1u : 0u;
		const uint32_t branch_steps = drafts < c->branch_len ? drafts : c->branch_len;
		status = !c->paged ? DsparkStandardPrepareRing(st, rseq, req->anchor_token_id, req->position, checked, &req->sampling, drafts, &splits)
			: DsparkStandardPreparePaged(st, pseq, req->anchor_token_id, req->position, &req->sampling, drafts, &splits);
		if ( status == SPARK_STATUS_OK )
		{
			DsparkStandardReplayCtx rc = { st, splits, branch_steps, tree_enabled };
			status = SparkDrafterGraphRun(&st->graphs, st->stream, ((uint64_t)splits << 16u) | ((uint64_t)tree_enabled << 8u) | (uint64_t)branch_steps, DsparkStandardReplayCb, &rc);
		}
		status = DsparkSettle(st->stream, status);
		if ( status != SPARK_STATUS_OK ) return status;
		{
			const DsparkStandardPicks *p = st->forward.host_picks;
			*count = DsparkPackMarkovTree(req->anchor_token_id, source, p->tokens, p->scores, p->alt_tokens, p->alt_scores,
				p->branch_fork, p->branch_len, &p->branch_tokens[0][0], &p->branch_scores[0][0], c->branches, DSPARK_STD_MAX_BRANCH_LEN,
				tree, drafts, requested, limit, nodes);
		}
	}
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

static inline SparkStatus DsparkStandardCacheRing(void *opaque, uint64_t sequence_id, uint32_t layer, uint16_t *keys, uint16_t *values, int64_t *positions)
{
	DsparkStandardState *st = (DsparkStandardState *)opaque;
	if ( st == 0 ) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	return DsparkRingCacheReadback(&st->ring, st->cfg->layers, DsparkStdLayerKv(st->cfg), sequence_id, layer, keys, values, positions);
}

static inline SparkStatus DsparkStandardCachePaged(void *opaque, uint64_t sequence_id, uint32_t layer, uint64_t first, uint32_t count, uint16_t *keys, uint16_t *values)
{
	DsparkStandardState *st = (DsparkStandardState *)opaque;
	const DsparkStandardConfig *c = st != 0 ? st->cfg : 0;
	const DsparkPagedSequence *s = st != 0 ? DsparkPagedFind(&st->paged, sequence_id, 0u) : 0;
	uint64_t at = first, end = first + count;
	if ( s == 0 || c == 0 || layer >= c->layers || keys == 0 || values == 0 || end > s->held_end ) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	while ( at < end )
	{
		const uint64_t stop = end < (at / c->page_positions + 1u) * c->page_positions ? end : (at / c->page_positions + 1u) * c->page_positions;
		const size_t bytes = (size_t)(stop - at) * c->head_dim * sizeof(uint16_t);
		for ( uint32_t h = 0u; h < c->kv_heads; h++ )
		{
			const uint64_t dst = ((uint64_t)h * count + (at - first)) * c->head_dim;
			const uint16_t *sk = DsparkStdPagedKeySlot(c, s, layer, h, at);
			if ( DsparkReadback(keys + dst, sk, bytes) != SPARK_STATUS_OK || DsparkReadback(values + dst, sk + DsparkStdPageHalf(c), bytes) != SPARK_STATUS_OK )
				SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		at = stop;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DsparkStandardRunDiag(DsparkStandardState *st, uint64_t seq_id, uint32_t anchor, uint64_t pos, uint32_t layers, SparkStatus missing)
{
	const DsparkStandardConfig *c = st != 0 ? st->cfg : 0;
	uint32_t splits = 0u;
	SparkStatus status;
	if ( c == 0 ) SPARK_FAIL(missing);
	if ( !c->paged )
	{
		DsparkRingSequence *s = DsparkRingLive(&st->ring, seq_id);
		const uint64_t first = pos > c->window ? pos - c->window : 0u;
		SparkRowSampling greedy;
		if ( s == 0 ) SPARK_FAIL(missing);
		memset(&greedy, 0, sizeof(greedy));
		status = DsparkStandardPrepareRing(st, s, anchor, pos, DsparkRingCheckedFrom(c->window, s, first, pos), &greedy, 0u, &splits);
	}
	else
	{
		const DsparkPagedSequence *s = DsparkPagedFind(&st->paged, seq_id, 0u);
		if ( s == 0 ) SPARK_FAIL(missing);
		status = DsparkStandardPreparePaged(st, s, anchor, pos, 0, 0u, &splits);
	}
	if ( status == SPARK_STATUS_OK ) status = DsparkStandardRunForward(st, layers, splits);
	return DsparkSettle(st->stream, status);
}

static inline SparkStatus DsparkStandardForwardDiag(void *opaque, uint64_t seq_id, uint32_t anchor, uint64_t pos, uint16_t *y, uint64_t *elapsed_ns)
{
	DsparkStandardState *st = (DsparkStandardState *)opaque;
	const uint64_t started = SparkMonotonicNs();
	SparkStatus status = DsparkStandardRunDiag(st, seq_id, anchor, pos, st != 0 ? st->cfg->layers : 0u, SPARK_STATUS_NOT_FOUND);
	if ( elapsed_ns != 0 ) *elapsed_ns = SparkMonotonicNs() - started;
	if ( status == SPARK_STATUS_OK && y != 0 ) status = DsparkReadback(y, st->forward.y, (size_t)st->cfg->block * st->cfg->hidden * sizeof(uint16_t));
	return status;
}

static inline SparkStatus DsparkStandardTraceDiag(void *opaque, uint64_t seq_id, uint32_t anchor, uint64_t pos, uint32_t layers, uint16_t *hidden)
{
	DsparkStandardState *st = (DsparkStandardState *)opaque;
	SparkStatus status;
	if ( st == 0 || hidden == 0 || layers == 0u || layers > st->cfg->layers ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = DsparkStandardRunDiag(st, seq_id, anchor, pos, layers, SPARK_STATUS_INVALID_ARGUMENT);
	if ( status == SPARK_STATUS_OK ) status = DsparkReadback(hidden, st->forward.hidden, (size_t)st->cfg->block * st->cfg->hidden * sizeof(uint16_t));
	return status;
}

#endif
