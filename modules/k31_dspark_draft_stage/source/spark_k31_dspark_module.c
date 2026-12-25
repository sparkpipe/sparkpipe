#include "inference/runner/draft_stage.h"

#define K31_HIDDEN 7168u
#define K31_TAPS 5u
#define K31_TAP_WIDTH (K31_TAPS * K31_HIDDEN)
#define K31_LAYERS 5u
#define K31_KV_RANK 512u
#define K31_ROPE 64u
#define K31_LATENT (K31_KV_RANK + K31_ROPE)
#define K31_HEADS 96u
#define K31_NOPE 128u
#define K31_VALUE 128u
#define K31_QK (K31_NOPE + K31_ROPE)
#define K31_QUERY_RANK 1536u
#define K31_MLP 14336u
#define K31_BLOCK 7u
#define K31_BRANCHES 2u
#define K31_BRANCH_LEN 4u
#define K31_VOCAB 163840u
#define K31_QUERIES (K31_BLOCK * K31_HEADS)
#define K31_MARKOV 512u
#define K31_CANDIDATES 2048u
#define K31_CONFIDENCE (K31_HIDDEN + K31_MARKOV)
#define K31_PAGE_POSITIONS 4096u
#define K31_PAGE_BYTES ((uint64_t)K31_LAYERS * K31_PAGE_POSITIONS * K31_LATENT * sizeof(uint16_t))
#define K31_PAGES_MAX 4096u
#define K31_SEQUENCES_MAX 64u
#define K31_INGEST_ROWS 256u
#define K31_ROW_BYTES (K31_LATENT * sizeof(uint16_t))
#define K31_ATTN_THREADS 256u
#define K31_ATTN_QUERIES 32u
#define K31_ATTN_TILE 32u
#define K31_ATTN_STRIDE (K31_ATTN_TILE + 8u)
#define K31_ATTN_TILES (K31_QUERIES / K31_ATTN_QUERIES)
#define K31_ATTN_SHARED_BYTES (2u * K31_ATTN_TILE * K31_ROW_BYTES + 2u * K31_ATTN_QUERIES * K31_ATTN_STRIDE * sizeof(float) + K31_ATTN_QUERIES * K31_ATTN_STRIDE * sizeof(uint16_t) + 3u * K31_ATTN_QUERIES * sizeof(float) + 2u * K31_ATTN_TILE * sizeof(void *))
#define K31_MERGE_THREADS 128u
#define K31_SPLITS_MAX 8u
#define K31_SPLIT_ROWS_MIN 1024u
#define K31_RUNS_MAX 256u
#define K31_LOG2E 1.4426950408889634

typedef struct K31Layer { const uint16_t *kv_a, *kv_a_norm, *input_norm, *post_norm, *q_a, *q_a_norm, *q_b, *kv_b, *o_proj, *gate, *up, *down; } K31Layer;
typedef struct K31Picks { uint32_t tokens[K31_BLOCK]; float scores[K31_BLOCK]; uint32_t alt_tokens[K31_BLOCK]; float alt_scores[K31_BLOCK]; uint32_t branch_fork[K31_BRANCHES], branch_len[K31_BRANCHES], branch_tokens[K31_BRANCHES][K31_BRANCH_LEN]; float branch_scores[K31_BRANCHES][K31_BRANCH_LEN]; } K31Picks;
typedef struct K31Draft { uint64_t seed; uint32_t anchor, mask, position, top_k; float inverse_temperature, nucleus, scale; uint32_t held, splits, split_rows, drafts, positions[K31_BLOCK], runs, run_first[K31_RUNS_MAX], run_position[K31_RUNS_MAX]; } K31Draft;

typedef struct K31Forward
{
	K31Draft *host_draft, *draft; const uint16_t **host_pages, **pages; uint16_t **block_destinations;
	float *residual, *queries_f32, *partials, *stats, *latent, *markov_row;
	uint16_t *x, *q_a_raw, *q_a, *q, *latent_raw, *block_rows, *queries, *values, *attention, *gate, *up, *act, *mlp, *y, *logits;
	SparkDrafterTopkBf16Workspace topk_ws; uint32_t *candidates; K31Picks *picks, *host_picks;
} K31Forward;

typedef struct K31State
{
	SparkWeightdLazyPack *pack; SparkGpuStream stream; uint32_t multiprocessors, mask_token;
	float epsilon, rope_gain, attention_scale, *rope_inverse;
	const uint16_t *context_proj, *context_norm, *embed, *final_norm, *head, *markov_previous, *markov_next, *confidence_weight, *confidence_bias;
	K31Layer layers[K31_LAYERS]; K31Forward forward; SparkDrafterGraphCache graphs;
	uint16_t **ingest_rows, **host_ingest_rows, *host_taps, *taps, *features_raw, *features, *latent_raw;
	uint32_t *positions, *host_positions; DsparkPagedPool paged; uint64_t frames, rows;
} K31State;

static SparkStatus K31ShapeAndRope(K31State *st, const SparkJsonDocument *doc)
{
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config"), ckpt = DsparkMember(doc, cfg, "checkpoint_config"), rope = DsparkMember(doc, ckpt, "rope_parameters");
	const DsparkExpectedU64 exp[] = {
		{ckpt, "hidden_size", K31_HIDDEN}, {ckpt, "num_attention_heads", K31_HEADS}, {ckpt, "q_lora_rank", K31_QUERY_RANK},
		{ckpt, "kv_lora_rank", K31_KV_RANK}, {ckpt, "qk_nope_head_dim", K31_NOPE}, {ckpt, "qk_rope_head_dim", K31_ROPE},
		{ckpt, "v_head_dim", K31_VALUE}, {ckpt, "intermediate_size", K31_MLP}, {ckpt, "num_hidden_layers", K31_LAYERS},
		{ckpt, "num_target_layers", K31_TAPS}, {ckpt, "block_size", K31_BLOCK}, {ckpt, "vocab_size", K31_VOCAB},
		{ckpt, "draft_vocab_size", K31_VOCAB}, {ckpt, "markov_rank", K31_MARKOV},
	};
	float host[K31_ROPE / 2u];
	SparkStatus s = DsparkCheckU64Table(doc, "k31 dspark", exp, (uint32_t)(sizeof(exp) / sizeof(exp[0])));
	if ( s == SPARK_STATUS_OK ) s = DsparkGetU32Bound(doc, ckpt, "mask_token_id", K31_VOCAB, &st->mask_token);
	if ( s != SPARK_STATUS_OK || rope < 0 ) return s != SPARK_STATUS_OK ? s : SPARK_STATUS_SCHEMA_ERROR;
	const double base = DsparkGetFloatOpt(doc, rope, "rope_theta", 10000.0f), factor = DsparkGetFloatOpt(doc, rope, "factor", 1.0f);
	const double orig = DsparkGetFloatOpt(doc, rope, "original_max_position_embeddings", 4096.0f);
	const double fast = DsparkGetFloatOpt(doc, rope, "beta_fast", 32.0f), slow = DsparkGetFloatOpt(doc, rope, "beta_slow", 1.0f);
	const double msc = DsparkGetFloatOpt(doc, rope, "mscale", 1.0f), mall = DsparkGetFloatOpt(doc, rope, "mscale_all_dim", 0.0f);
	const double attn = DsparkGetFloatOpt(doc, rope, "attn_factor", 1.0f);
	st->epsilon = DsparkGetFloatOpt(doc, ckpt, "rms_norm_eps", 1e-6f);
	DsparkFillYarnHost(host, K31_ROPE / 2u, K31_ROPE, base, factor, orig, fast, slow);
	st->rope_gain = (float)(DsparkYarnScale(factor, msc) / DsparkYarnScale(factor, mall) * attn);
	st->attention_scale = (float)(DsparkYarnScale(factor, mall) * DsparkYarnScale(factor, mall) / sqrt((double)K31_QK) * K31_LOG2E);
	if ( SparkGpuMalloc((void **)&st->rope_inverse, sizeof(host)) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(st->rope_inverse, host, sizeof(host), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_CAPACITY_EXCEEDED;
	return SPARK_STATUS_OK;
}

static SparkStatus K31Weights(K31State *st, const char *path)
{
	SparkJsonDocument doc; uint64_t base = 0u; SparkStatus s; memset(&doc, 0, sizeof(doc));
	s = DsparkLoadManifest(path, &doc, &base);
	if ( s == SPARK_STATUS_OK ) s = K31ShapeAndRope(st, &doc);
	if ( s == SPARK_STATUS_OK )
	{
		const DsparkBf16Spec plain[] = {
			{"context_proj.weight", (uint64_t)K31_HIDDEN * K31_TAP_WIDTH, &st->context_proj}, {"context_norm.weight", K31_HIDDEN, &st->context_norm},
			{"final_norm.weight", K31_HIDDEN, &st->final_norm}, {"target.embed", (uint64_t)K31_VOCAB * K31_HIDDEN, &st->embed},
			{"target.head", (uint64_t)K31_VOCAB * K31_HIDDEN, &st->head}, {"markov_head.markov_w1.weight", (uint64_t)K31_VOCAB * K31_MARKOV, &st->markov_previous},
			{"markov_head.markov_w2.weight", (uint64_t)K31_VOCAB * K31_MARKOV, &st->markov_next}, {"confidence_head.proj.weight", K31_CONFIDENCE, &st->confidence_weight},
			{"confidence_head.proj.bias", 1u, &st->confidence_bias},
		};
		s = DsparkLoadBf16Table(st->pack, &doc, base, "k31 dspark", plain, (uint32_t)(sizeof(plain) / sizeof(plain[0])));
	}
	for ( uint32_t l = 0u; l < K31_LAYERS && s == SPARK_STATUS_OK; l++ )
	{
		K31Layer *w = &st->layers[l];
		const DsparkBf16Spec ts[] = {
			{"self_attn.kv_a_proj_with_mqa.weight", (uint64_t)K31_LATENT * K31_HIDDEN, &w->kv_a}, {"self_attn.kv_a_layernorm.weight", K31_KV_RANK, &w->kv_a_norm},
			{"input_layernorm.weight", K31_HIDDEN, &w->input_norm}, {"post_attention_layernorm.weight", K31_HIDDEN, &w->post_norm},
			{"self_attn.q_a_proj.weight", (uint64_t)K31_QUERY_RANK * K31_HIDDEN, &w->q_a}, {"self_attn.q_a_layernorm.weight", K31_QUERY_RANK, &w->q_a_norm},
			{"self_attn.q_b_proj.weight", (uint64_t)K31_HEADS * K31_QK * K31_QUERY_RANK, &w->q_b},
			{"self_attn.kv_b_proj.weight", (uint64_t)K31_HEADS * (K31_NOPE + K31_VALUE) * K31_KV_RANK, &w->kv_b},
			{"self_attn.o_proj.weight", (uint64_t)K31_HIDDEN * K31_HEADS * K31_VALUE, &w->o_proj}, {"mlp.gate_proj.weight", (uint64_t)K31_MLP * K31_HIDDEN, &w->gate},
			{"mlp.up_proj.weight", (uint64_t)K31_MLP * K31_HIDDEN, &w->up}, {"mlp.down_proj.weight", (uint64_t)K31_HIDDEN * K31_MLP, &w->down},
		};
		s = DsparkLoadPrefixedBf16Table(st->pack, &doc, base, "k31 dspark", "layers.%u.%s", l, ts, (uint32_t)(sizeof(ts) / sizeof(ts[0])));
	}
	SparkJsonDocumentDestroy(&doc);
	return s;
}

static SparkStatus K31Scratch(K31State *st)
{
	K31Forward *f = &st->forward; uint16_t *dests[K31_BLOCK]; int mps = 0;
	if ( SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS ||
		!DSPARK_HOST(st->host_taps, (size_t)K31_INGEST_ROWS * K31_TAP_WIDTH) || !DSPARK_HOST(st->host_positions, K31_INGEST_ROWS) ||
		!DSPARK_HOST(st->host_ingest_rows, (size_t)K31_LAYERS * K31_INGEST_ROWS) ||
		!DSPARK_HOST(f->host_draft, 1u) || !DSPARK_HOST(f->host_pages, K31_PAGES_MAX) || !DSPARK_HOST(f->host_picks, 1u) ||
		!DSPARK_DEVICE(st->taps, (uint64_t)K31_INGEST_ROWS * K31_TAP_WIDTH) || !DSPARK_DEVICE(st->features_raw, (uint64_t)K31_INGEST_ROWS * K31_HIDDEN) ||
		!DSPARK_DEVICE(st->features, (uint64_t)K31_INGEST_ROWS * K31_HIDDEN) || !DSPARK_DEVICE(st->latent_raw, (uint64_t)K31_INGEST_ROWS * K31_LATENT) ||
		!DSPARK_DEVICE(st->positions, K31_INGEST_ROWS) || !DSPARK_DEVICE(st->ingest_rows, (uint64_t)K31_LAYERS * K31_INGEST_ROWS) ||
		!DSPARK_DEVICE(f->draft, 1u) || !DSPARK_DEVICE(f->pages, K31_PAGES_MAX) || !DSPARK_DEVICE(f->block_destinations, K31_BLOCK) ||
		!DSPARK_DEVICE(f->residual, K31_BLOCK * K31_HIDDEN) || !DSPARK_DEVICE(f->x, K31_BLOCK * K31_HIDDEN) || !DSPARK_DEVICE(f->q_a_raw, K31_BLOCK * K31_QUERY_RANK) ||
		!DSPARK_DEVICE(f->q_a, K31_BLOCK * K31_QUERY_RANK) || !DSPARK_DEVICE(f->q, K31_BLOCK * K31_HEADS * K31_QK) || !DSPARK_DEVICE(f->latent_raw, K31_BLOCK * K31_LATENT) ||
		!DSPARK_DEVICE(f->block_rows, K31_BLOCK * K31_LATENT) || !DSPARK_DEVICE(f->queries, (uint64_t)K31_QUERIES * K31_LATENT) || !DSPARK_DEVICE(f->queries_f32, (uint64_t)K31_QUERIES * K31_LATENT) ||
		!DSPARK_DEVICE(f->partials, (uint64_t)K31_SPLITS_MAX * K31_QUERIES * K31_KV_RANK) || !DSPARK_DEVICE(f->stats, (uint64_t)K31_SPLITS_MAX * K31_QUERIES * 2u) ||
		!DSPARK_DEVICE(f->latent, (uint64_t)K31_QUERIES * K31_KV_RANK) || !DSPARK_DEVICE(f->values, K31_BLOCK * K31_HEADS * K31_VALUE) ||
		!DSPARK_DEVICE(f->attention, K31_BLOCK * K31_HIDDEN) || !DSPARK_DEVICE(f->gate, K31_BLOCK * K31_MLP) || !DSPARK_DEVICE(f->up, K31_BLOCK * K31_MLP) ||
		!DSPARK_DEVICE(f->act, K31_BLOCK * K31_MLP) || !DSPARK_DEVICE(f->mlp, K31_BLOCK * K31_HIDDEN) || !DSPARK_DEVICE(f->y, K31_BLOCK * K31_HIDDEN) ||
		!DSPARK_DEVICE(f->logits, (uint64_t)K31_BLOCK * K31_VOCAB) || SparkDrafterTopkBf16Alloc(&f->topk_ws, K31_BLOCK) != SPARK_STATUS_OK ||
		!DSPARK_DEVICE(f->candidates, K31_BLOCK * K31_CANDIDATES) || !DSPARK_DEVICE(f->markov_row, K31_BRANCHES * K31_CANDIDATES) || !DSPARK_DEVICE(f->picks, 1u) )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	for ( uint32_t r = 0u; r < K31_BLOCK; r++ ) dests[r] = f->block_rows + (uint64_t)r * K31_LATENT;
	if ( SparkGpuMemcpy(f->block_destinations, dests, sizeof(dests), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_IO_ERROR;
	st->multiprocessors = (uint32_t)mps;
	return SPARK_STATUS_OK;
}

static uint16_t *K31Row(const DsparkPagedSequence *s, uint32_t l, uint64_t pos)
{ return s->pages[pos / K31_PAGE_POSITIONS] + ((uint64_t)l * K31_PAGE_POSITIONS + pos % K31_PAGE_POSITIONS) * K31_LATENT; }

static SparkStatus K31WriteRows(DsparkPagedSequence *seq, uint64_t first, uint32_t rows, void *ctx)
{
	K31State *st = (K31State *)ctx; SparkStatus s = SPARK_STATUS_OK;
	for ( uint32_t l = 0u; l < K31_LAYERS; l++ ) for ( uint32_t r = 0u; r < rows; r++ ) st->host_ingest_rows[(uint64_t)l * rows + r] = K31Row(seq, l, first + r);
	if ( SparkGpuMemcpyAsync(st->ingest_rows, st->host_ingest_rows, (size_t)K31_LAYERS * rows * sizeof(uint16_t *), SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_IO_ERROR;
	if ( s == SPARK_STATUS_OK ) s = DsparkGemm(st->context_proj, st->taps, st->features_raw, rows, K31_TAP_WIDTH, K31_HIDDEN, st->multiprocessors, st->stream);
	if ( s == SPARK_STATUS_OK && DsparkLaunchRmsBf16(false, st->features_raw, st->context_norm, st->features, rows, K31_HIDDEN, st->epsilon, st->stream) != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t l = 0u; l < K31_LAYERS && s == SPARK_STATUS_OK; l++ )
	{
		s = DsparkGemm(st->layers[l].kv_a, st->features, st->latent_raw, rows, K31_HIDDEN, K31_LATENT, st->multiprocessors, st->stream);
		if ( s == SPARK_STATUS_OK && DSPARK_DRAFTERS(DRAFTERSSKL2_draft_k31_latent_rows_256, rows, 1u, DSPARK_THREADS, 0u, st->stream, DA_P(st->latent_raw), DA_P(st->layers[l].kv_a_norm), DA_P(st->rope_inverse), DA_P(st->positions), DA_P(st->ingest_rows + (uint64_t)l * rows), DA_P(0), DA_U32(K31_KV_RANK), DA_U32(K31_ROPE), DA_F32(st->rope_gain), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	}
	return DsparkSettle(st->stream, s);
}

static SparkStatus K31Ingest(void *o, const SparkTapStreamReaderFrame *fr)
{ K31State *st = (K31State *)o; return DsparkPagedIngestFrame(&st->paged, K31_TAPS, K31_HIDDEN, K31_INGEST_ROWS, fr, st->host_taps, st->host_positions, st->taps, st->positions, st->stream, &st->frames, &st->rows, 0, K31WriteRows, st); }

static SparkStatus K31LayerForward(K31State *st, uint32_t l, uint32_t splits)
{
	K31Forward *f = &st->forward; const K31Layer *w = &st->layers[l]; const SparkGpuStream sm = st->stream; SparkStatus s;
	if ( DsparkLaunchRmsF32(f->residual, l == 0u ? (const uint16_t *)0 : f->mlp, w->input_norm, f->x, K31_BLOCK, K31_HIDDEN, st->epsilon, sm) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	s = DsparkGemm(w->q_a, f->x, f->q_a_raw, K31_BLOCK, K31_HIDDEN, K31_QUERY_RANK, st->multiprocessors, sm);
	if ( s == SPARK_STATUS_OK ) s = DsparkGemm(w->kv_a, f->x, f->latent_raw, K31_BLOCK, K31_HIDDEN, K31_LATENT, st->multiprocessors, sm);
	if ( s != SPARK_STATUS_OK ) return s;
	if ( DsparkLaunchRmsBf16(false, f->q_a_raw, w->q_a_norm, f->q_a, K31_BLOCK, K31_QUERY_RANK, st->epsilon, sm) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	if ( (s = DsparkGemm(w->q_b, f->q_a, f->q, K31_BLOCK, K31_QUERY_RANK, K31_HEADS * K31_QK, st->multiprocessors, sm)) != SPARK_STATUS_OK ) return s;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_k31_query_64, K31_HEADS * 4u, 1u, 64u, 0u, sm, DA_P(f->q), DA_P(w->kv_b), DA_P(st->rope_inverse), DA_P(f->draft->positions), DA_P(f->queries), DA_P(f->queries_f32), DA_F32(st->rope_gain)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_k31_latent_rows_256, K31_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->latent_raw), DA_P(w->kv_a_norm), DA_P(st->rope_inverse), DA_P(f->draft->positions), DA_P(f->block_destinations), DA_P(0), DA_U32(K31_KV_RANK), DA_U32(K31_ROPE), DA_F32(st->rope_gain), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS ||
		(splits != 0u && DSPARK_DRAFTERS(DRAFTERSSKL2_draft_k31_ctx_attn_256, K31_ATTN_TILES, splits, K31_ATTN_THREADS, K31_ATTN_SHARED_BYTES, sm, DA_P(f->queries), DA_P(f->pages), DA_P(&f->draft->held), DA_P(&f->draft->split_rows), DA_P(&f->draft->runs), DA_P(f->draft->run_first), DA_P(f->draft->run_position), DA_P(f->partials), DA_P(f->stats), DA_U64((uint64_t)l * K31_PAGE_POSITIONS * K31_LATENT), DA_F32(st->attention_scale)) != SPARK_GPU_SUCCESS) ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_k31_attn_merge_128, K31_QUERIES, 1u, K31_MERGE_THREADS, 0u, sm, DA_P(f->partials), DA_P(f->stats), DA_P(&f->draft->splits), DA_P(f->queries_f32), DA_P(f->block_rows), DA_P(f->latent), DA_F32(st->attention_scale)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_k31_value_128, K31_HEADS * 4u, 1u, 128u, 0u, sm, DA_P(f->latent), DA_P(w->kv_b), DA_P(f->values)) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	if ( (s = DsparkGemm(w->o_proj, f->values, f->attention, K31_BLOCK, K31_HEADS * K31_VALUE, K31_HIDDEN, st->multiprocessors, sm)) != SPARK_STATUS_OK ) return s;
	if ( DsparkLaunchRmsF32(f->residual, f->attention, w->post_norm, f->x, K31_BLOCK, K31_HIDDEN, st->epsilon, sm) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	s = DsparkGemm(w->gate, f->x, f->gate, K31_BLOCK, K31_HIDDEN, K31_MLP, st->multiprocessors, sm);
	if ( s == SPARK_STATUS_OK ) s = DsparkGemm(w->up, f->x, f->up, K31_BLOCK, K31_HIDDEN, K31_MLP, st->multiprocessors, sm);
	if ( s != SPARK_STATUS_OK ) return s;
	if ( DsparkLaunchSwiglu(f->gate, f->up, f->act, st->multiprocessors, K31_BLOCK * K31_MLP, sm) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	return DsparkGemm(w->down, f->act, f->mlp, K31_BLOCK, K31_MLP, K31_HIDDEN, st->multiprocessors, sm);
}

static SparkStatus K31ForwardReplay(K31State *st, uint32_t layers, uint32_t splits)
{
	K31Forward *f = &st->forward; SparkStatus s = SPARK_STATUS_OK;
	if ( DsparkLaunchEmbedF32(st->embed, &f->draft->anchor, &f->draft->mask, f->residual, K31_BLOCK, K31_HIDDEN, st->stream) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t l = 0u; l < layers && s == SPARK_STATUS_OK; l++ ) s = K31LayerForward(st, l, splits);
	if ( s == SPARK_STATUS_OK && layers == K31_LAYERS && DsparkLaunchRmsF32(f->residual, f->mlp, st->final_norm, f->y, K31_BLOCK, K31_HIDDEN, st->epsilon, st->stream) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	return s;
}

static SparkStatus K31PrepareForward(K31State *st, const DsparkPagedSequence *seq, uint32_t anchor, uint64_t pos, uint32_t layers, const SparkRowSampling *samp, uint32_t drafts, uint32_t *spl_out)
{
	K31Forward *f = &st->forward; const uint32_t pages = seq != 0 ? seq->page_count : 0u; uint32_t held = 0u, spl = 0u, sr = 0u; SparkStatus s;
	if ( anchor >= K31_VOCAB || pos + K31_BLOCK > (uint64_t)K31_PAGES_MAX * K31_PAGE_POSITIONS || layers == 0u || layers > K31_LAYERS ) return SPARK_STATUS_INVALID_ARGUMENT;
	if ( (s = DsparkPagedBuildRuns(&st->paged, seq, pos, &f->host_draft->runs, f->host_draft->run_first, f->host_draft->run_position, &held)) != SPARK_STATUS_OK ) return s;
	for ( uint32_t r = 0u; r < K31_BLOCK; r++ ) f->host_draft->positions[r] = (uint32_t)(pos + r);
	for ( uint32_t p = 0u; p < pages; p++ ) f->host_pages[p] = seq->pages[p];
	DsparkPagedComputeSplits(held, K31_SPLIT_ROWS_MIN, K31_SPLITS_MAX, K31_ATTN_TILE, &spl, &sr);
	K31Draft *d = f->host_draft;
	d->anchor = anchor; d->mask = st->mask_token; d->position = (uint32_t)pos; d->held = held; d->splits = spl; d->split_rows = sr; d->drafts = drafts;
	d->seed = samp != 0 ? samp->seed : 0u; d->top_k = samp != 0 ? samp->top_k : 0u; d->inverse_temperature = samp != 0 ? samp->inverse_temperature : 0.0f;
	d->nucleus = samp != 0 ? samp->nucleus : 0.0f; d->scale = (samp != 0 && samp->inverse_temperature > 0.0f) ? samp->inverse_temperature : 1.0f;
	if ( SparkGpuMemcpyAsync(f->draft, d, sizeof(K31Draft), SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS ||
		(pages != 0u && SparkGpuMemcpyAsync(f->pages, f->host_pages, (size_t)pages * sizeof(*f->host_pages), SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS) ) return SPARK_STATUS_IO_ERROR;
	*spl_out = spl;
	return SPARK_STATUS_OK;
}

static SparkStatus K31ForwardRun(K31State *st, const DsparkPagedSequence *seq, uint32_t anchor, uint64_t pos, uint32_t layers)
{
	uint32_t spl = 0u; SparkStatus s = K31PrepareForward(st, seq, anchor, pos, layers, 0, K31_BLOCK, &spl);
	if ( s == SPARK_STATUS_OK ) s = K31ForwardReplay(st, layers, spl);
	return s == SPARK_STATUS_OK && SparkGpuGetLastError() != SPARK_GPU_SUCCESS ? SPARK_STATUS_INTERNAL_ERROR : s;
}

static SparkStatus K31Close(void *o)
{
	K31State *st = (K31State *)o; if ( st == 0 ) return SPARK_STATUS_OK;
	K31Forward *f = &st->forward;
	void *bufs[] = { f->draft, f->pages, f->block_destinations, f->residual, f->x, f->q_a_raw, f->q_a, f->q, f->latent_raw, f->block_rows, f->queries, f->queries_f32, f->partials, f->stats, f->latent, f->values, f->attention, f->gate, f->up, f->act, f->mlp, f->y, f->logits, f->candidates, f->markov_row, f->picks, st->taps, st->features_raw, st->features, st->latent_raw, st->positions, st->ingest_rows, st->rope_inverse };
	void *hbufs[] = { f->host_draft, f->host_picks, (void *)f->host_pages, st->host_taps, st->host_positions, (void *)st->host_ingest_rows };
	return SparkDraftStageClose(st, st->stream, &st->graphs, &f->topk_ws, bufs, (uint32_t)(sizeof(bufs) / sizeof(bufs[0])), hbufs, (uint32_t)(sizeof(hbufs) / sizeof(hbufs[0])), st->pack, 0, &st->paged);
}

static SparkStatus K31InitCb(void *o, const SparkDrafterModuleLane *l)
{
	K31State *st = (K31State *)o;
	DsparkPagedPoolConfig(&st->paged, K31_PAGE_POSITIONS, K31_PAGES_MAX, K31_PAGE_BYTES, K31_SEQUENCES_MAX, K31_RUNS_MAX, l->context_bytes);
	SparkStatus s = K31Weights(st, l->pack_path);
	return s == SPARK_STATUS_OK ? K31Scratch(st) : s;
}

static SparkStatus K31Open(const SparkDrafterModuleLane *l, void **out, SparkDrafterModuleBind *b)
{
	K31State *st = (K31State *)calloc(1u, sizeof(*st));
	return DsparkDrafterOpen(l, K31_PAGE_BYTES, "lane %s has a context cap below one context page", "lane %s: the pack %s is not a K3.1 Pro DSpark pack this module reads", false, out, b, st, st != 0 ? &st->pack : 0, st != 0 ? &st->stream : 0, K31Close, K31InitCb, 0);
}

static SparkStatus K31CopyRowsCb(DsparkPagedSequence *d, const DsparkPagedSequence *s, uint64_t at, uint64_t end, void *ctx)
{
	K31State *st = (K31State *)ctx;
	while ( at < end )
	{
		const uint64_t pend = (at / K31_PAGE_POSITIONS + 1u) * K31_PAGE_POSITIONS, stop = end < pend ? end : pend;
		for ( uint32_t l = 0u; l < K31_LAYERS; l++ )
			if ( SparkGpuMemcpyAsync(K31Row(d, l, at), K31Row(s, l, at), (size_t)(stop - at) * K31_ROW_BYTES, SPARK_GPU_COPY_DEVICE_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_IO_ERROR;
		at = stop;
	}
	return SPARK_STATUS_OK;
}

typedef struct K31ReplayCtx { K31State *state; uint32_t splits, branch_steps, tree_enabled; } K31ReplayCtx;

static SparkStatus K31ReplayCb(void *o)
{
	K31ReplayCtx *rc = (K31ReplayCtx *)o; K31State *st = rc->state;
	SparkStatus s = K31ForwardReplay(st, K31_LAYERS, rc->splits);
	if ( s != SPARK_STATUS_OK ) return s;
	K31Forward *f = &st->forward;
	const DsparkMarkovShape sh = { K31_BLOCK, K31_HIDDEN, K31_VOCAB, K31_VOCAB, K31_MARKOV, K31_CANDIDATES, K31_BRANCHES, K31_BRANCH_LEN, false };
	const DsparkMarkovDraftView dv = { &f->draft->seed, &f->draft->anchor, &f->draft->position, &f->draft->top_k, &f->draft->inverse_temperature, &f->draft->nucleus, &f->draft->drafts, &f->draft->scale };
	const DsparkMarkovPicksView pv = { f->picks->tokens, f->picks->scores, f->picks->alt_tokens, f->picks->alt_scores, f->picks->branch_fork, f->picks->branch_len, &f->picks->branch_tokens[0][0], &f->picks->branch_scores[0][0], f->picks, f->host_picks, sizeof(K31Picks) };
	return DsparkLaunchMarkovHeads(&sh, st->head, f->y, f->logits, &f->topk_ws, f->candidates, f->markov_row, st->markov_previous, st->markov_next, (const int64_t *)0, st->confidence_weight, st->confidence_bias, &dv, &pv, rc->branch_steps, rc->tree_enabled, st->multiprocessors, st->stream);
}

static SparkStatus K31Propose(void *o, const SparkDraftServerRequest *req, SparkDraftBridgeNode *nodes, uint32_t cap, uint32_t *count)
{
	K31State *st = (K31State *)o; DsparkPagedSequence *seq = 0; SparkDraftProposePlan plan; uint32_t spl = 0u;
	SparkStatus s = SparkDraftStageProposePagedBegin(&st->paged, req, K31_BLOCK, cap, st->stream, K31CopyRowsCb, st, &seq, &plan, count);
	if ( s != SPARK_STATUS_OK ) return s;
	const uint32_t bsteps = plan.tree != 0u ? (plan.drafts < K31_BRANCH_LEN ? plan.drafts : K31_BRANCH_LEN) : 0u, tree_en = plan.tree != 0u && bsteps >= 2u ? 1u : 0u;
	s = K31PrepareForward(st, seq, req->anchor_token_id, req->position, K31_LAYERS, &req->sampling, plan.drafts, &spl);
	if ( s == SPARK_STATUS_OK ) { K31ReplayCtx rc = { st, spl, bsteps, tree_en }; s = SparkDrafterGraphRun(&st->graphs, st->stream, ((uint64_t)spl << 8u) | ((uint64_t)plan.tree << 4u) | (uint64_t)bsteps, K31ReplayCb, &rc); }
	s = DsparkSettle(st->stream, s);
	if ( s != SPARK_STATUS_OK ) return s;
	const K31Picks *p = st->forward.host_picks;
	*count = DsparkPackMarkovTree(req->anchor_token_id, plan.source, p->tokens, p->scores, p->alt_tokens, p->alt_scores, p->branch_fork, p->branch_len, &p->branch_tokens[0][0], &p->branch_scores[0][0], K31_BRANCHES, K31_BRANCH_LEN, plan.tree, plan.drafts, plan.requested, plan.limit, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

SPARK_DRAFT_STAGE_EXPORT(k31, "k31-dspark", K31Open, K31Ingest, K31Propose, K31Close)

__attribute__((visibility("default"))) SparkStatus spark_k31_dspark_context_rows(void *o, uint64_t id, uint32_t l, uint64_t first, uint32_t cnt, uint16_t *host)
{
	K31State *st = (K31State *)o; DsparkPagedSequence *seq = st != 0 ? DsparkPagedFind(&st->paged, id, 0u) : 0;
	if ( cnt != 0u && host == 0 ) return SPARK_STATUS_INVALID_ARGUMENT;
	if ( seq == 0 || l >= K31_LAYERS || !DsparkPagedSpanHeld(&st->paged, seq, first, cnt) ) return SPARK_STATUS_NOT_FOUND;
	for ( uint32_t r = 0u; r < cnt; r++ ) if ( DsparkReadback(host + (uint64_t)r * K31_LATENT, K31Row(seq, l, first + r), K31_LATENT * sizeof(uint16_t)) != SPARK_STATUS_OK ) return SPARK_STATUS_IO_ERROR;
	return SPARK_STATUS_OK;
}

__attribute__((visibility("default"))) SparkStatus spark_k31_dspark_block_rows(void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint16_t *host, uint64_t *ns)
{
	K31State *st = (K31State *)o; const DsparkPagedSequence *seq = st != 0 ? DsparkPagedFind(&st->paged, id, 0u) : 0; const uint64_t t0 = SparkMonotonicNs();
	if ( st == 0 ) return SPARK_STATUS_INVALID_ARGUMENT;
	SparkStatus s = DsparkSettle(st->stream, K31ForwardRun(st, seq, anchor, pos, K31_LAYERS));
	if ( ns != 0 ) *ns = SparkMonotonicNs() - t0;
	return s == SPARK_STATUS_OK && host != 0 ? DsparkReadback(host, st->forward.y, (size_t)K31_BLOCK * K31_HIDDEN * sizeof(uint16_t)) : s;
}

__attribute__((visibility("default"))) SparkStatus spark_k31_dspark_block_trace(void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint32_t layers, float *q, float *lat, uint16_t *blk)
{
	K31State *st = (K31State *)o; const DsparkPagedSequence *seq = st != 0 ? DsparkPagedFind(&st->paged, id, 0u) : 0;
	if ( st == 0 || q == 0 || lat == 0 || blk == 0 ) return SPARK_STATUS_INVALID_ARGUMENT;
	SparkStatus s = DsparkSettle(st->stream, K31ForwardRun(st, seq, anchor, pos, layers));
	if ( s == SPARK_STATUS_OK ) s = DsparkReadback(q, st->forward.queries_f32, (size_t)K31_QUERIES * K31_LATENT * sizeof(float));
	if ( s == SPARK_STATUS_OK ) s = DsparkReadback(lat, st->forward.latent, (size_t)K31_QUERIES * K31_KV_RANK * sizeof(float));
	return s == SPARK_STATUS_OK ? DsparkReadback(blk, st->forward.block_rows, (size_t)K31_BLOCK * K31_LATENT * sizeof(uint16_t)) : s;
}
