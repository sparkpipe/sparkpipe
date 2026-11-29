#include "inference/kernels/dspark_draft_stage_common.h"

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
#define K31_ATTN_SHARED_BYTES (2u * K31_ATTN_TILE * K31_ROW_BYTES + 2u * K31_ATTN_QUERIES * K31_ATTN_STRIDE * sizeof(float) + \
	K31_ATTN_QUERIES * K31_ATTN_STRIDE * sizeof(uint16_t) + 3u * K31_ATTN_QUERIES * sizeof(float) + 2u * K31_ATTN_TILE * sizeof(void *))
#define K31_MERGE_THREADS 128u
#define K31_SPLITS_MAX 8u
#define K31_SPLIT_ROWS_MIN 1024u
#define K31_RUNS_MAX 256u
#define K31_LOG2E 1.4426950408889634

typedef struct K31Layer
{
	const uint16_t *kv_a;
	const uint16_t *kv_a_norm;
	const uint16_t *input_norm;
	const uint16_t *post_norm;
	const uint16_t *q_a;
	const uint16_t *q_a_norm;
	const uint16_t *q_b;
	const uint16_t *kv_b;
	const uint16_t *o_proj;
	const uint16_t *gate;
	const uint16_t *up;
	const uint16_t *down;
} K31Layer;

typedef struct K31Picks
{
	uint32_t tokens[K31_BLOCK];
	float scores[K31_BLOCK];
	uint32_t alt_tokens[K31_BLOCK];
	float alt_scores[K31_BLOCK];
	uint32_t branch_fork[K31_BRANCHES];
	uint32_t branch_len[K31_BRANCHES];
	uint32_t branch_tokens[K31_BRANCHES][K31_BRANCH_LEN];
	float branch_scores[K31_BRANCHES][K31_BRANCH_LEN];
} K31Picks;

typedef struct K31Draft
{
	uint64_t seed;
	uint32_t anchor;
	uint32_t mask;
	uint32_t position;
	uint32_t top_k;
	float inverse_temperature;
	float nucleus;
	float scale;
	uint32_t held;
	uint32_t splits;
	uint32_t split_rows;
	uint32_t drafts;
	uint32_t positions[K31_BLOCK];
	uint32_t runs;
	uint32_t run_first[K31_RUNS_MAX];
	uint32_t run_position[K31_RUNS_MAX];
} K31Draft;

typedef struct K31Forward
{
	K31Draft *host_draft;
	K31Draft *draft;
	const uint16_t **host_pages;
	const uint16_t **pages;
	uint16_t **block_destinations;
	float *residual;
	uint16_t *x;
	uint16_t *q_a_raw;
	uint16_t *q_a;
	uint16_t *q;
	uint16_t *latent_raw;
	uint16_t *block_rows;
	uint16_t *queries;
	float *queries_f32;
	float *partials;
	float *stats;
	float *latent;
	uint16_t *values;
	uint16_t *attention;
	uint16_t *gate;
	uint16_t *up;
	uint16_t *act;
	uint16_t *mlp;
	uint16_t *y;
	uint16_t *logits;
	SparkDrafterTopkBf16Workspace topk_ws;
	uint32_t *candidates;
	float *markov_row;
	K31Picks *picks;
	K31Picks *host_picks;
} K31Forward;

typedef struct K31State
{
	SparkWeightdLazyPack *pack;
	SparkGpuStream stream;
	uint32_t multiprocessors;
	uint32_t mask_token;
	float epsilon;
	float rope_gain;
	float attention_scale;
	float *rope_inverse;
	const uint16_t *context_proj;
	const uint16_t *context_norm;
	const uint16_t *embed;
	const uint16_t *final_norm;
	const uint16_t *head;
	const uint16_t *markov_previous;
	const uint16_t *markov_next;
	const uint16_t *confidence_weight;
	const uint16_t *confidence_bias;
	K31Layer layers[K31_LAYERS];
	K31Forward forward;
	SparkDrafterGraphCache graphs;
	uint16_t **ingest_rows;
	uint16_t *host_taps;
	uint16_t *taps;
	uint16_t *features_raw;
	uint16_t *features;
	uint16_t *latent_raw;
	uint32_t *positions;
	uint32_t *host_positions;
	DsparkPagedPool paged;
	uint64_t frames;
	uint64_t rows;
} K31State;

static float K31ConfigFloat(const SparkJsonDocument *document, int32_t object, const char *name, float fallback)
{
	const int32_t token = DsparkMember(document, object, name);
	float value = fallback;
	if ( token >= 0 )
		(void)SparkJsonGetFloat(document, token, &value);
	return value;
}

static SparkStatus K31ShapeAndRope(K31State *state, const SparkJsonDocument *document)
{
	const int32_t config = DsparkMember(document, SparkJsonGetRootToken(document), "config");
	const int32_t checkpoint = DsparkMember(document, config, "checkpoint_config");
	const int32_t rope = DsparkMember(document, checkpoint, "rope_parameters");
	const int32_t mask = DsparkMember(document, checkpoint, "mask_token_id");
	const DsparkExpectedU64 expected[] = {
		{checkpoint, "hidden_size", K31_HIDDEN}, {checkpoint, "num_attention_heads", K31_HEADS}, {checkpoint, "q_lora_rank", K31_QUERY_RANK},
		{checkpoint, "kv_lora_rank", K31_KV_RANK}, {checkpoint, "qk_nope_head_dim", K31_NOPE}, {checkpoint, "qk_rope_head_dim", K31_ROPE},
		{checkpoint, "v_head_dim", K31_VALUE}, {checkpoint, "intermediate_size", K31_MLP}, {checkpoint, "num_hidden_layers", K31_LAYERS},
		{checkpoint, "num_target_layers", K31_TAPS}, {checkpoint, "block_size", K31_BLOCK}, {checkpoint, "vocab_size", K31_VOCAB},
		{checkpoint, "draft_vocab_size", K31_VOCAB}, {checkpoint, "markov_rank", K31_MARKOV},
	};
	uint64_t value = 0u;
	float host[K31_ROPE / 2u];
	SparkStatus status = DsparkCheckU64Table(document, "k31 dspark", expected, (uint32_t)(sizeof(expected) / sizeof(expected[0])));
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( mask < 0 || SparkJsonGetUInt64(document, mask, &value) != SPARK_STATUS_OK || value >= K31_VOCAB || rope < 0 )
		return SPARK_STATUS_SCHEMA_ERROR;
	state->mask_token = (uint32_t)value;
	{
		const double base = K31ConfigFloat(document, rope, "rope_theta", 10000.0f), factor = K31ConfigFloat(document, rope, "factor", 1.0f);
		const double original = K31ConfigFloat(document, rope, "original_max_position_embeddings", 4096.0f);
		const double fast = K31ConfigFloat(document, rope, "beta_fast", 32.0f), slow = K31ConfigFloat(document, rope, "beta_slow", 1.0f);
		const double mscale = K31ConfigFloat(document, rope, "mscale", 1.0f), mscale_all = K31ConfigFloat(document, rope, "mscale_all_dim", 0.0f);
		const double attention = K31ConfigFloat(document, rope, "attn_factor", 1.0f), dimension = (double)K31_ROPE;
		double low = floor(dimension * log(original / (fast * 2.0 * DSPARK_PI)) / (2.0 * log(base)));
		double high = ceil(dimension * log(original / (slow * 2.0 * DSPARK_PI)) / (2.0 * log(base)));
		state->epsilon = K31ConfigFloat(document, checkpoint, "rms_norm_eps", 1e-6f);
		low = low < 0.0 ? 0.0 : low;
		high = high > dimension - 1.0 ? dimension - 1.0 : high;
		if ( low == high )
			high += 0.001;
		for ( uint32_t pair = 0u; pair < K31_ROPE / 2u; pair++ )
		{
			const double extrapolated = 1.0 / pow(base, (2.0 * pair) / dimension);
			double ramp = ((double)pair - low) / (high - low);
			ramp = ramp < 0.0 ? 0.0 : ramp > 1.0 ? 1.0 : ramp;
			host[pair] = (float)(extrapolated / factor * ramp + extrapolated * (1.0 - ramp));
		}
		state->rope_gain = (float)(DsparkYarnScale(factor, mscale) / DsparkYarnScale(factor, mscale_all) * attention);
		state->attention_scale = (float)(DsparkYarnScale(factor, mscale_all) * DsparkYarnScale(factor, mscale_all) / sqrt((double)K31_QK) * K31_LOG2E);
	}
	if ( SparkGpuMalloc((void **)&state->rope_inverse, sizeof(host)) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(state->rope_inverse, host, sizeof(host), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	return SPARK_STATUS_OK;
}

static SparkStatus K31Weights(K31State *state, const char *pack_path)
{
	SparkJsonDocument document;
	uint64_t payload_base = 0u;
	SparkStatus status;
	memset(&document, 0, sizeof(document));
	status = DsparkLoadManifest(pack_path, &document, &payload_base);
	if ( status == SPARK_STATUS_OK )
		status = K31ShapeAndRope(state, &document);
	if ( status == SPARK_STATUS_OK )
	{
		const DsparkBf16Spec plain[] = {
			{"context_proj.weight", (uint64_t)K31_HIDDEN * K31_TAP_WIDTH, &state->context_proj},
			{"context_norm.weight", K31_HIDDEN, &state->context_norm},
			{"final_norm.weight", K31_HIDDEN, &state->final_norm},
			{"target.embed", (uint64_t)K31_VOCAB * K31_HIDDEN, &state->embed},
			{"target.head", (uint64_t)K31_VOCAB * K31_HIDDEN, &state->head},
			{"markov_head.markov_w1.weight", (uint64_t)K31_VOCAB * K31_MARKOV, &state->markov_previous},
			{"markov_head.markov_w2.weight", (uint64_t)K31_VOCAB * K31_MARKOV, &state->markov_next},
			{"confidence_head.proj.weight", K31_CONFIDENCE, &state->confidence_weight},
			{"confidence_head.proj.bias", 1u, &state->confidence_bias},
		};
		status = DsparkLoadBf16Table(state->pack, &document, payload_base, "k31 dspark", plain, (uint32_t)(sizeof(plain) / sizeof(plain[0])));
	}
	for ( uint32_t layer = 0u; layer < K31_LAYERS && status == SPARK_STATUS_OK; layer++ )
	{
		K31Layer *w = &state->layers[layer];
		const DsparkBf16Spec tensors[] = {
			{"self_attn.kv_a_proj_with_mqa.weight", (uint64_t)K31_LATENT * K31_HIDDEN, &w->kv_a},
			{"self_attn.kv_a_layernorm.weight", K31_KV_RANK, &w->kv_a_norm},
			{"input_layernorm.weight", K31_HIDDEN, &w->input_norm},
			{"post_attention_layernorm.weight", K31_HIDDEN, &w->post_norm},
			{"self_attn.q_a_proj.weight", (uint64_t)K31_QUERY_RANK * K31_HIDDEN, &w->q_a},
			{"self_attn.q_a_layernorm.weight", K31_QUERY_RANK, &w->q_a_norm},
			{"self_attn.q_b_proj.weight", (uint64_t)K31_HEADS * K31_QK * K31_QUERY_RANK, &w->q_b},
			{"self_attn.kv_b_proj.weight", (uint64_t)K31_HEADS * (K31_NOPE + K31_VALUE) * K31_KV_RANK, &w->kv_b},
			{"self_attn.o_proj.weight", (uint64_t)K31_HIDDEN * K31_HEADS * K31_VALUE, &w->o_proj},
			{"mlp.gate_proj.weight", (uint64_t)K31_MLP * K31_HIDDEN, &w->gate},
			{"mlp.up_proj.weight", (uint64_t)K31_MLP * K31_HIDDEN, &w->up},
			{"mlp.down_proj.weight", (uint64_t)K31_HIDDEN * K31_MLP, &w->down},
		};
		status = DsparkLoadPrefixedBf16Table(state->pack, &document, payload_base, "k31 dspark", "layers.%u.%s", layer, tensors,
			(uint32_t)(sizeof(tensors) / sizeof(tensors[0])));
	}
	SparkJsonDocumentDestroy(&document);
	return status;
}

static SparkStatus K31Scratch(K31State *state)
{
	K31Forward *f = &state->forward;
	uint16_t *destinations[K31_BLOCK];
	int multiprocessors = 0;
	if ( SparkGpuDeviceGetAttribute(&multiprocessors, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS ||
		!DSPARK_HOST(state->host_taps, (size_t)K31_INGEST_ROWS * K31_TAP_WIDTH) || !DSPARK_HOST(state->host_positions, K31_INGEST_ROWS) ||
		!DSPARK_HOST(f->host_draft, 1u) || !DSPARK_HOST(f->host_pages, K31_PAGES_MAX) || !DSPARK_HOST(f->host_picks, 1u) ||
		!DSPARK_DEVICE(state->taps, (uint64_t)K31_INGEST_ROWS * K31_TAP_WIDTH) ||
		!DSPARK_DEVICE(state->features_raw, (uint64_t)K31_INGEST_ROWS * K31_HIDDEN) ||
		!DSPARK_DEVICE(state->features, (uint64_t)K31_INGEST_ROWS * K31_HIDDEN) ||
		!DSPARK_DEVICE(state->latent_raw, (uint64_t)K31_INGEST_ROWS * K31_LATENT) || !DSPARK_DEVICE(state->positions, K31_INGEST_ROWS) ||
		!DSPARK_DEVICE(state->ingest_rows, (uint64_t)K31_LAYERS * K31_INGEST_ROWS) || !DSPARK_DEVICE(f->draft, 1u) ||
		!DSPARK_DEVICE(f->pages, K31_PAGES_MAX) || !DSPARK_DEVICE(f->block_destinations, K31_BLOCK) ||
		!DSPARK_DEVICE(f->residual, K31_BLOCK * K31_HIDDEN) || !DSPARK_DEVICE(f->x, K31_BLOCK * K31_HIDDEN) ||
		!DSPARK_DEVICE(f->q_a_raw, K31_BLOCK * K31_QUERY_RANK) || !DSPARK_DEVICE(f->q_a, K31_BLOCK * K31_QUERY_RANK) ||
		!DSPARK_DEVICE(f->q, K31_BLOCK * K31_HEADS * K31_QK) || !DSPARK_DEVICE(f->latent_raw, K31_BLOCK * K31_LATENT) ||
		!DSPARK_DEVICE(f->block_rows, K31_BLOCK * K31_LATENT) || !DSPARK_DEVICE(f->queries, (uint64_t)K31_QUERIES * K31_LATENT) ||
		!DSPARK_DEVICE(f->queries_f32, (uint64_t)K31_QUERIES * K31_LATENT) ||
		!DSPARK_DEVICE(f->partials, (uint64_t)K31_SPLITS_MAX * K31_QUERIES * K31_KV_RANK) ||
		!DSPARK_DEVICE(f->stats, (uint64_t)K31_SPLITS_MAX * K31_QUERIES * 2u) ||
		!DSPARK_DEVICE(f->latent, (uint64_t)K31_QUERIES * K31_KV_RANK) || !DSPARK_DEVICE(f->values, K31_BLOCK * K31_HEADS * K31_VALUE) ||
		!DSPARK_DEVICE(f->attention, K31_BLOCK * K31_HIDDEN) || !DSPARK_DEVICE(f->gate, K31_BLOCK * K31_MLP) ||
		!DSPARK_DEVICE(f->up, K31_BLOCK * K31_MLP) || !DSPARK_DEVICE(f->act, K31_BLOCK * K31_MLP) ||
		!DSPARK_DEVICE(f->mlp, K31_BLOCK * K31_HIDDEN) || !DSPARK_DEVICE(f->y, K31_BLOCK * K31_HIDDEN) ||
		!DSPARK_DEVICE(f->logits, (uint64_t)K31_BLOCK * K31_VOCAB) || SparkDrafterTopkBf16Alloc(&f->topk_ws, K31_BLOCK) != SPARK_STATUS_OK ||
		!DSPARK_DEVICE(f->candidates, K31_BLOCK * K31_CANDIDATES) || !DSPARK_DEVICE(f->markov_row, K31_BRANCHES * K31_CANDIDATES) ||
		!DSPARK_DEVICE(f->picks, 1u) )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	for ( uint32_t row = 0u; row < K31_BLOCK; row++ )
		destinations[row] = f->block_rows + (uint64_t)row * K31_LATENT;
	if ( SparkGpuMemcpy(f->block_destinations, destinations, sizeof(destinations), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_IO_ERROR;
	state->multiprocessors = (uint32_t)multiprocessors;
	return SPARK_STATUS_OK;
}

static uint16_t *K31Row(const DsparkPagedSequence *sequence, uint32_t layer, uint64_t position)
{
	uint16_t *page = sequence->pages[position / K31_PAGE_POSITIONS];
	return page + ((uint64_t)layer * K31_PAGE_POSITIONS + position % K31_PAGE_POSITIONS) * K31_LATENT;
}

static SparkStatus K31WriteRows(DsparkPagedSequence *sequence, uint64_t first, uint32_t rows, void *ctx)
{
	K31State *state = (K31State *)ctx;
	uint16_t *host_rows[K31_LAYERS * K31_INGEST_ROWS];
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t layer = 0u; layer < K31_LAYERS; layer++ )
		for ( uint32_t row = 0u; row < rows; row++ )
			host_rows[(uint64_t)layer * rows + row] = K31Row(sequence, layer, first + row);
	if ( SparkGpuMemcpyAsync(state->ingest_rows, host_rows, (size_t)K31_LAYERS * rows * sizeof(uint16_t *), SPARK_GPU_COPY_HOST_TO_DEVICE,
			state->stream) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_IO_ERROR;
	status = DsparkGemm(state->context_proj, state->taps, state->features_raw, rows, K31_TAP_WIDTH, K31_HIDDEN, state->multiprocessors, state->stream);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( DsparkLaunchRmsBf16(false, state->features_raw, state->context_norm, state->features, rows, K31_HIDDEN, state->epsilon, state->stream) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t layer = 0u; layer < K31_LAYERS && status == SPARK_STATUS_OK; layer++ )
	{
		status = DsparkGemm(state->layers[layer].kv_a, state->features, state->latent_raw, rows, K31_HIDDEN, K31_LATENT, state->multiprocessors,
			state->stream);
		if ( status == SPARK_STATUS_OK && DSPARK_DRAFTERS(DRAFTERSSKL2_draft_k31_latent_rows_256, rows, 1u, DSPARK_THREADS, 0u, state->stream,
				DA_P(state->latent_raw), DA_P(state->layers[layer].kv_a_norm), DA_P(state->rope_inverse), DA_P(state->positions),
				DA_P(state->ingest_rows + (uint64_t)layer * rows), DA_P(0), DA_U32(K31_KV_RANK), DA_U32(K31_ROPE),
				DA_F32(state->rope_gain), DA_F32(state->epsilon)) != SPARK_GPU_SUCCESS )
			status = SPARK_STATUS_INTERNAL_ERROR;
	}
	return DsparkSettle(state->stream, status);
}

static SparkStatus K31Ingest(void *opaque, const SparkTapStreamReaderFrame *frame)
{
	K31State *state = (K31State *)opaque;
	return DsparkPagedIngestFrame(&state->paged, K31_TAPS, K31_HIDDEN, K31_INGEST_ROWS, frame, state->host_taps, state->host_positions,
		state->taps, state->positions, state->stream, &state->frames, &state->rows, 0, K31WriteRows, state);
}

static SparkStatus K31LayerForward(K31State *state, uint32_t layer, uint32_t splits)
{
	K31Forward *f = &state->forward;
	const K31Layer *w = &state->layers[layer];
	const uint32_t *positions = f->draft->positions;
	const SparkGpuStream stream = state->stream;
	SparkStatus status;
	if ( DsparkLaunchRmsF32(f->residual, layer == 0u ? (const uint16_t *)0 : f->mlp, w->input_norm, f->x, K31_BLOCK, K31_HIDDEN, state->epsilon, stream) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	status = DsparkGemm(w->q_a, f->x, f->q_a_raw, K31_BLOCK, K31_HIDDEN, K31_QUERY_RANK, state->multiprocessors, stream);
	if ( status == SPARK_STATUS_OK )
		status = DsparkGemm(w->kv_a, f->x, f->latent_raw, K31_BLOCK, K31_HIDDEN, K31_LATENT, state->multiprocessors, stream);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( DsparkLaunchRmsBf16(false, f->q_a_raw, w->q_a_norm, f->q_a, K31_BLOCK, K31_QUERY_RANK, state->epsilon, stream) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	status = DsparkGemm(w->q_b, f->q_a, f->q, K31_BLOCK, K31_QUERY_RANK, K31_HEADS * K31_QK, state->multiprocessors, stream);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_k31_query_64, K31_HEADS * 4u, 1u, 64u, 0u, stream, DA_P(f->q), DA_P(w->kv_b),
			DA_P(state->rope_inverse), DA_P(positions), DA_P(f->queries), DA_P(f->queries_f32), DA_F32(state->rope_gain)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_k31_latent_rows_256, K31_BLOCK, 1u, DSPARK_THREADS, 0u, stream, DA_P(f->latent_raw), DA_P(w->kv_a_norm),
			DA_P(state->rope_inverse), DA_P(positions), DA_P(f->block_destinations), DA_P(0), DA_U32(K31_KV_RANK), DA_U32(K31_ROPE),
			DA_F32(state->rope_gain), DA_F32(state->epsilon)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	if ( splits != 0u && DSPARK_DRAFTERS(DRAFTERSSKL2_draft_k31_ctx_attn_256, K31_ATTN_TILES, splits, K31_ATTN_THREADS, K31_ATTN_SHARED_BYTES, stream,
			DA_P(f->queries), DA_P(f->pages), DA_P(&f->draft->held), DA_P(&f->draft->split_rows), DA_P(&f->draft->runs),
			DA_P(f->draft->run_first), DA_P(f->draft->run_position), DA_P(f->partials), DA_P(f->stats),
			DA_U64((uint64_t)layer * K31_PAGE_POSITIONS * K31_LATENT), DA_F32(state->attention_scale)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_k31_attn_merge_128, K31_QUERIES, 1u, K31_MERGE_THREADS, 0u, stream, DA_P(f->partials), DA_P(f->stats),
			DA_P(&f->draft->splits), DA_P(f->queries_f32), DA_P(f->block_rows), DA_P(f->latent), DA_F32(state->attention_scale)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_k31_value_128, K31_HEADS * 4u, 1u, 128u, 0u, stream, DA_P(f->latent), DA_P(w->kv_b),
			DA_P(f->values)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	status = DsparkGemm(w->o_proj, f->values, f->attention, K31_BLOCK, K31_HEADS * K31_VALUE, K31_HIDDEN, state->multiprocessors, stream);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( DsparkLaunchRmsF32(f->residual, f->attention, w->post_norm, f->x, K31_BLOCK, K31_HIDDEN, state->epsilon, stream) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	status = DsparkGemm(w->gate, f->x, f->gate, K31_BLOCK, K31_HIDDEN, K31_MLP, state->multiprocessors, stream);
	if ( status == SPARK_STATUS_OK )
		status = DsparkGemm(w->up, f->x, f->up, K31_BLOCK, K31_HIDDEN, K31_MLP, state->multiprocessors, stream);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( DsparkLaunchSwiglu(f->gate, f->up, f->act, state->multiprocessors, K31_BLOCK * K31_MLP, stream) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	return DsparkGemm(w->down, f->act, f->mlp, K31_BLOCK, K31_MLP, K31_HIDDEN, state->multiprocessors, stream);
}

static SparkStatus K31ForwardReplay(K31State *state, uint32_t layers, uint32_t splits)
{
	K31Forward *f = &state->forward;
	SparkStatus status = SPARK_STATUS_OK;
	if ( DsparkLaunchEmbedF32(state->embed, &f->draft->anchor, &f->draft->mask, f->residual, K31_BLOCK, K31_HIDDEN, state->stream) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t layer = 0u; layer < layers && status == SPARK_STATUS_OK; layer++ )
		status = K31LayerForward(state, layer, splits);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( layers == K31_LAYERS &&
		DsparkLaunchRmsF32(f->residual, f->mlp, state->final_norm, f->y, K31_BLOCK, K31_HIDDEN, state->epsilon, state->stream) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	return SPARK_STATUS_OK;
}

static SparkStatus K31PrepareForward(K31State *state, const DsparkPagedSequence *sequence, uint32_t anchor_token, uint64_t position, uint32_t layers,
	const SparkRowSampling *sampling, uint32_t drafts, uint32_t *splits_out)
{
	K31Forward *f = &state->forward;
	const uint32_t pages = sequence != 0 ? sequence->page_count : 0u;
	uint32_t held = 0u, splits = 0u, split_rows = 0u;
	SparkStatus status;
	if ( anchor_token >= K31_VOCAB || position + K31_BLOCK > (uint64_t)K31_PAGES_MAX * K31_PAGE_POSITIONS || layers == 0u || layers > K31_LAYERS )
		return SPARK_STATUS_INVALID_ARGUMENT;
	status = DsparkPagedBuildRuns(&state->paged, sequence, position, &f->host_draft->runs, f->host_draft->run_first, f->host_draft->run_position, &held);
	if ( status != SPARK_STATUS_OK )
		return status;
	for ( uint32_t row = 0u; row < K31_BLOCK; row++ )
		f->host_draft->positions[row] = (uint32_t)(position + row);
	for ( uint32_t page = 0u; page < pages; page++ )
		f->host_pages[page] = sequence->pages[page];
	if ( held != 0u )
	{
		splits = (held + K31_SPLIT_ROWS_MIN - 1u) / K31_SPLIT_ROWS_MIN;
		splits = splits > K31_SPLITS_MAX ? K31_SPLITS_MAX : splits;
		split_rows = ((held + splits - 1u) / splits + K31_ATTN_TILE - 1u) / K31_ATTN_TILE * K31_ATTN_TILE;
		splits = (held + split_rows - 1u) / split_rows;
	}
	f->host_draft->anchor = anchor_token;
	f->host_draft->mask = state->mask_token;
	f->host_draft->position = (uint32_t)position;
	f->host_draft->held = held;
	f->host_draft->splits = splits;
	f->host_draft->split_rows = split_rows;
	f->host_draft->drafts = drafts;
	if ( sampling != 0 )
	{
		f->host_draft->seed = sampling->seed;
		f->host_draft->top_k = sampling->top_k;
		f->host_draft->inverse_temperature = sampling->inverse_temperature;
		f->host_draft->nucleus = sampling->nucleus;
		f->host_draft->scale = sampling->inverse_temperature > 0.0f ? sampling->inverse_temperature : 1.0f;
	}
	else
	{
		f->host_draft->seed = 0u;
		f->host_draft->top_k = 0u;
		f->host_draft->inverse_temperature = 0.0f;
		f->host_draft->nucleus = 0.0f;
		f->host_draft->scale = 1.0f;
	}
	if ( SparkGpuMemcpyAsync(f->draft, f->host_draft, sizeof(K31Draft), SPARK_GPU_COPY_HOST_TO_DEVICE, state->stream) != SPARK_GPU_SUCCESS ||
		(pages != 0u && SparkGpuMemcpyAsync(f->pages, f->host_pages, (size_t)pages * sizeof(*f->host_pages), SPARK_GPU_COPY_HOST_TO_DEVICE,
			state->stream) != SPARK_GPU_SUCCESS) )
		return SPARK_STATUS_IO_ERROR;
	*splits_out = splits;
	return SPARK_STATUS_OK;
}

static SparkStatus K31ForwardRun(K31State *state, const DsparkPagedSequence *sequence, uint32_t anchor_token, uint64_t position, uint32_t layers)
{
	uint32_t splits = 0u;
	SparkStatus status = K31PrepareForward(state, sequence, anchor_token, position, layers, 0, K31_BLOCK, &splits);
	if ( status == SPARK_STATUS_OK )
		status = K31ForwardReplay(state, layers, splits);
	if ( status == SPARK_STATUS_OK && SparkGpuGetLastError() != SPARK_GPU_SUCCESS )
		status = SPARK_STATUS_INTERNAL_ERROR;
	return status;
}

static SparkStatus K31Close(void *opaque)
{
	K31State *state = (K31State *)opaque;
	SparkStatus status = SPARK_STATUS_OK;
	if ( state == 0 )
		return SPARK_STATUS_OK;
	if ( state->stream != 0 )
		(void)SparkGpuStreamSynchronize(state->stream);
	SparkDrafterGraphCacheDestroy(&state->graphs);
	DsparkPagedFreeAll(&state->paged);
	{
		K31Forward *f = &state->forward;
		void *buffers[] = {
			f->draft, f->pages, f->block_destinations, f->residual, f->x, f->q_a_raw, f->q_a, f->q, f->latent_raw, f->block_rows, f->queries,
			f->queries_f32, f->partials, f->stats, f->latent, f->values, f->attention, f->gate, f->up, f->act, f->mlp, f->y, f->logits,
			f->candidates, f->markov_row, f->picks, state->taps, state->features_raw, state->features, state->latent_raw, state->positions,
			state->ingest_rows, state->rope_inverse,
		};
		void *host_buffers[] = { f->host_draft, f->host_picks, (void *)f->host_pages, state->host_taps, state->host_positions };
		DsparkFreeDeviceBuffers(buffers, (uint32_t)(sizeof(buffers) / sizeof(buffers[0])));
		SparkDrafterTopkBf16Free(&f->topk_ws);
		DsparkFreeHostBuffers(host_buffers, (uint32_t)(sizeof(host_buffers) / sizeof(host_buffers[0])));
	}
	if ( state->stream != 0 )
		(void)SparkGpuStreamDestroy(state->stream);
	if ( state->pack != 0 )
		status = SparkWeightdLazyPackDestroy(state->pack);
	free(state);
	return status;
}

static SparkStatus K31InitCb(void *opaque, const SparkDrafterModuleLane *lane)
{
	K31State *state = (K31State *)opaque;
	SparkStatus status;
	DsparkPagedPoolConfig(&state->paged, K31_PAGE_POSITIONS, K31_PAGES_MAX, K31_PAGE_BYTES, K31_SEQUENCES_MAX, K31_RUNS_MAX, lane->context_bytes);
	status = K31Weights(state, lane->pack_path);
	if ( status == SPARK_STATUS_OK )
		status = K31Scratch(state);
	return status;
}

static SparkStatus K31Open(const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind)
{
	K31State *state = (K31State *)calloc(1u, sizeof(*state));
	return DsparkDrafterOpen(lane, K31_PAGE_BYTES, "lane %s has a context cap below one context page",
		"lane %s: the pack %s is not a K3.1 Pro DSpark pack this module reads", false, state_out, bind, state,
		state != 0 ? &state->pack : 0, state != 0 ? &state->stream : 0, K31Close, K31InitCb, 0);
}

static SparkStatus K31CopyRowsCb(DsparkPagedSequence *dst, const DsparkPagedSequence *src, uint64_t at, uint64_t end, void *ctx)
{
	K31State *state = (K31State *)ctx;
	while ( at < end )
	{
		const uint64_t page_end = (at / K31_PAGE_POSITIONS + 1u) * K31_PAGE_POSITIONS, stop = end < page_end ? end : page_end;
		for ( uint32_t layer = 0u; layer < K31_LAYERS; layer++ )
			if ( SparkGpuMemcpyAsync(K31Row(dst, layer, at), K31Row(src, layer, at), (size_t)(stop - at) * K31_ROW_BYTES,
					SPARK_GPU_COPY_DEVICE_TO_DEVICE, state->stream) != SPARK_GPU_SUCCESS )
				return SPARK_STATUS_IO_ERROR;
		at = stop;
	}
	return SPARK_STATUS_OK;
}

typedef struct K31ReplayCtx
{
	K31State *state;
	uint32_t splits;
	uint32_t branch_steps;
	uint32_t tree_enabled;
} K31ReplayCtx;

static SparkStatus K31ReplayCb(void *opaque)
{
	K31ReplayCtx *rc = (K31ReplayCtx *)opaque;
	K31State *state = rc->state;
	SparkStatus inner = K31ForwardReplay(state, K31_LAYERS, rc->splits);
	if ( inner == SPARK_STATUS_OK )
	{
		K31Forward *f = &state->forward;
		const DsparkMarkovShape shape = { K31_BLOCK, K31_HIDDEN, K31_VOCAB, K31_VOCAB, K31_MARKOV, K31_CANDIDATES, K31_BRANCHES,
			K31_BRANCH_LEN, false };
		const DsparkMarkovDraftView dv = { &f->draft->seed, &f->draft->anchor, &f->draft->position, &f->draft->top_k,
			&f->draft->inverse_temperature, &f->draft->nucleus, &f->draft->drafts, &f->draft->scale };
		const DsparkMarkovPicksView pv = { f->picks->tokens, f->picks->scores, f->picks->alt_tokens, f->picks->alt_scores,
			f->picks->branch_fork, f->picks->branch_len, &f->picks->branch_tokens[0][0], &f->picks->branch_scores[0][0],
			f->picks, f->host_picks, sizeof(K31Picks) };
		inner = DsparkLaunchMarkovHeads(&shape, state->head, f->y, f->logits, &f->topk_ws, f->candidates, f->markov_row,
			state->markov_previous, state->markov_next, (const int64_t *)0, state->confidence_weight, state->confidence_bias,
			&dv, &pv, rc->branch_steps, rc->tree_enabled, state->multiprocessors, state->stream);
	}
	return inner;
}

static SparkStatus K31Propose(void *opaque, const SparkDraftServerRequest *request, SparkDraftBridgeNode *nodes, uint32_t capacity, uint32_t *count)
{
	K31State *state = (K31State *)opaque;
	DsparkPagedSequence *sequence = DsparkPagedFind(&state->paged, request->sequence_id, 0u);
	const uint32_t source = request->speculator_mask & (~request->speculator_mask + 1u);
	const uint32_t requested = request->depth < request->max_depth ? request->depth : request->max_depth;
	const uint32_t limit = request->node_capacity != 0u && request->node_capacity < capacity ? request->node_capacity : capacity;
	uint32_t drafts = requested;
	SparkStatus status;
	*count = 0u;
	if ( limit == 0u )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	if ( DsparkPagedCovers(&state->paged, sequence, request->position) == 0u )
		return SPARK_DRAFTER_MODULE_PROPOSE_AWAIT_TAPS;
	if ( sequence != 0 && DsparkPagedComplete(&state->paged, sequence, request->position) == 0u )
	{
		status = DsparkPagedFillFromDonors(&state->paged, sequence, request, K31CopyRowsCb, state);
		if ( status != SPARK_STATUS_OK )
			return SPARK_STATUS_IO_ERROR;
	}
	if ( sequence != 0 && DsparkPagedTokensMatch(&state->paged, sequence, request) == 0u )
		return SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT;
	drafts = drafts < K31_BLOCK ? drafts : K31_BLOCK;
	drafts = drafts < limit - 1u ? drafts : limit - 1u;
	{
		const uint32_t tree = limit > (requested > drafts ? requested : drafts) + 1u ? 1u : 0u;
		const uint32_t branch_steps = tree != 0u ? (drafts < K31_BRANCH_LEN ? drafts : K31_BRANCH_LEN) : 0u;
		const uint32_t tree_enabled = tree != 0u && branch_steps >= 2u ? 1u : 0u;
		uint32_t splits = 0u;
		status = K31PrepareForward(state, sequence, request->anchor_token_id, request->position, K31_LAYERS, &request->sampling, drafts, &splits);
		if ( status == SPARK_STATUS_OK )
		{
			K31ReplayCtx rc = { state, splits, branch_steps, tree_enabled };
			const uint64_t key = ((uint64_t)splits << 8u) | ((uint64_t)tree << 4u) | (uint64_t)branch_steps;
			status = SparkDrafterGraphRun(&state->graphs, state->stream, key, K31ReplayCb, &rc);
		}
		status = DsparkSettle(state->stream, status);
		if ( status != SPARK_STATUS_OK )
			return status;
		{
			const K31Picks *p = state->forward.host_picks;
			*count = DsparkPackMarkovTree(request->anchor_token_id, source, p->tokens, p->scores, p->alt_tokens, p->alt_scores,
				p->branch_fork, p->branch_len, &p->branch_tokens[0][0], &p->branch_scores[0][0], K31_BRANCHES, K31_BRANCH_LEN,
				tree, drafts, requested, limit, nodes);
		}
	}
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

static const SparkDrafterModuleInterface k31_interface = {
	SPARK_DRAFTER_MODULE_ABI_VERSION, (uint32_t)sizeof(SparkDrafterModuleInterface), "k31-dspark",
	K31Open, K31Ingest, K31Propose, K31Close,
};

__attribute__((visibility("default"))) const SparkDrafterModuleInterface *spark_drafter_module_interface(void)
{
	return &k31_interface;
}

__attribute__((visibility("default"))) SparkStatus spark_k31_dspark_context_rows(void *opaque, uint64_t sequence_id, uint32_t layer,
	uint64_t first, uint32_t count, uint16_t *host)
{
	K31State *state = (K31State *)opaque;
	DsparkPagedSequence *sequence = state != 0 ? DsparkPagedFind(&state->paged, sequence_id, 0u) : 0;
	if ( sequence == 0 || layer >= K31_LAYERS || first + count > sequence->held_end )
		return SPARK_STATUS_NOT_FOUND;
	for ( uint32_t row = 0u; row < count; row++ )
		if ( DsparkReadback(host + (uint64_t)row * K31_LATENT, K31Row(sequence, layer, first + row), K31_LATENT * sizeof(uint16_t)) != SPARK_STATUS_OK )
			return SPARK_STATUS_IO_ERROR;
	return SPARK_STATUS_OK;
}

__attribute__((visibility("default"))) SparkStatus spark_k31_dspark_block_rows(void *opaque, uint64_t sequence_id, uint32_t anchor_token,
	uint64_t position, uint16_t *host, uint64_t *elapsed_ns)
{
	K31State *state = (K31State *)opaque;
	const DsparkPagedSequence *sequence = state != 0 ? DsparkPagedFind(&state->paged, sequence_id, 0u) : 0;
	const uint64_t started = SparkMonotonicNs();
	SparkStatus status;
	if ( state == 0 )
		return SPARK_STATUS_INVALID_ARGUMENT;
	status = K31ForwardRun(state, sequence, anchor_token, position, K31_LAYERS);
	status = DsparkSettle(state->stream, status);
	if ( elapsed_ns != 0 )
		*elapsed_ns = SparkMonotonicNs() - started;
	if ( status == SPARK_STATUS_OK && host != 0 )
		status = DsparkReadback(host, state->forward.y, (size_t)K31_BLOCK * K31_HIDDEN * sizeof(uint16_t));
	return status;
}

__attribute__((visibility("default"))) SparkStatus spark_k31_dspark_block_trace(void *opaque, uint64_t sequence_id, uint32_t anchor_token,
	uint64_t position, uint32_t layers, float *queries, float *latent, uint16_t *block)
{
	K31State *state = (K31State *)opaque;
	const DsparkPagedSequence *sequence = state != 0 ? DsparkPagedFind(&state->paged, sequence_id, 0u) : 0;
	SparkStatus status;
	if ( state == 0 || queries == 0 || latent == 0 || block == 0 )
		return SPARK_STATUS_INVALID_ARGUMENT;
	status = K31ForwardRun(state, sequence, anchor_token, position, layers);
	status = DsparkSettle(state->stream, status);
	if ( status == SPARK_STATUS_OK )
		status = DsparkReadback(queries, state->forward.queries_f32, (size_t)K31_QUERIES * K31_LATENT * sizeof(float));
	if ( status == SPARK_STATUS_OK )
		status = DsparkReadback(latent, state->forward.latent, (size_t)K31_QUERIES * K31_KV_RANK * sizeof(float));
	if ( status == SPARK_STATUS_OK )
		status = DsparkReadback(block, state->forward.block_rows, (size_t)K31_BLOCK * K31_LATENT * sizeof(uint16_t));
	return status;
}
