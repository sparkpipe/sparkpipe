#ifndef SPARKPIPE_DSPARK_STANDARD_TRANSFORMER_CUH
#define SPARKPIPE_DSPARK_STANDARD_TRANSFORMER_CUH

#include "inference/kernels/dspark_draft_stage_common.cuh"

enum DsparkAttnKind
{
	DSPARK_ATTN_RING_SPLIT_MHA64 = 0,
	DSPARK_ATTN_RING_SPLIT_GQA128 = 1,
	DSPARK_ATTN_RING_SINGLE_PASS = 2,
	DSPARK_ATTN_PAGED_GQA128 = 3,
};

struct DsparkStandardLayer
{
	const uint16_t *input_norm;
	const uint16_t *post_norm;
	const uint16_t *q;
	const uint16_t *k;
	const uint16_t *v;
	const uint16_t *o;
	const uint16_t *q_norm;
	const uint16_t *k_norm;
	const uint16_t *gate;
	const uint16_t *up;
	const uint16_t *down;
};

template<uint32_t BLOCK, uint32_t WINDOW>
struct DsparkRingDraft
{
	uint64_t seed;
	uint16_t *cache;
	uint32_t positions[BLOCK];
	uint32_t anchor;
	uint32_t mask;
	uint32_t position;
	uint32_t top_k;
	float inverse_temperature;
	float nucleus;
	float scale;
	uint32_t start;
	uint32_t block_at;
	uint32_t splits;
	uint32_t drafts;
	uint32_t masked;
	uint8_t valid[WINDOW];
};

template<uint32_t BLOCK, uint32_t RUNS_MAX>
struct DsparkPagedDraft
{
	uint64_t seed;
	uint32_t positions[BLOCK];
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
	uint32_t runs;
	uint32_t run_first[RUNS_MAX];
	uint32_t run_position[RUNS_MAX];
};

template<typename Cfg>
struct DsparkStandardEngine
{
	static constexpr uint32_t TAP_WIDTH = Cfg::TAPS * Cfg::HIDDEN;
	static constexpr uint32_t HALF = Cfg::HEAD_DIM / 2u;
	static constexpr uint32_t Q_WIDTH = Cfg::HEADS * Cfg::HEAD_DIM;
	static constexpr uint32_t KV_WIDTH = Cfg::KV_HEADS * Cfg::HEAD_DIM;
	static constexpr uint32_t GROUP = Cfg::HEADS / Cfg::KV_HEADS;
	static constexpr uint32_t ATTN_Q_GROUPS = GROUP / Cfg::ATTN_Q_GROUP;
	static constexpr uint32_t CONFIDENCE = Cfg::HIDDEN + Cfg::MARKOV;
	static constexpr uint32_t COLUMNS = Cfg::WINDOW + Cfg::BLOCK;
	static constexpr uint64_t LAYER_KV = (uint64_t)Cfg::KV_HEADS * COLUMNS * Cfg::HEAD_DIM;
	static constexpr uint64_t SEQ_ELEMENTS = 2u * Cfg::LAYERS * LAYER_KV;
	static constexpr uint64_t SEQ_BYTES = SEQ_ELEMENTS * sizeof(uint16_t);
	static constexpr uint64_t PAGE_HALF_LAYER = (uint64_t)Cfg::KV_HEADS * Cfg::PAGE_POSITIONS * Cfg::HEAD_DIM;
	static constexpr uint64_t PAGE_LAYER = 2u * PAGE_HALF_LAYER;
	static constexpr uint64_t PAGE_BYTES = (uint64_t)Cfg::LAYERS * PAGE_LAYER * sizeof(uint16_t);
	static constexpr uint32_t PARTIAL_SPLITS = Cfg::PAGED ? Cfg::SPLITS_MAX : (Cfg::SPLIT_KEYS != 0u ? (Cfg::WINDOW + Cfg::SPLIT_KEYS - 1u) / Cfg::SPLIT_KEYS : 0u);
	static constexpr bool HAS_PARTIALS = Cfg::ATTN_KIND != DSPARK_ATTN_RING_SINGLE_PASS;
	static constexpr bool HAS_D2T = Cfg::DRAFT_VOCAB != Cfg::VOCAB;

	using Draft = typename std::conditional<Cfg::PAGED, DsparkPagedDraft<Cfg::BLOCK, Cfg::RUNS_MAX>, DsparkRingDraft<Cfg::BLOCK, Cfg::WINDOW>>::type;
	using Picks = DsparkMarkovPicks<Cfg::BLOCK, Cfg::BRANCHES, Cfg::BRANCH_LEN>;
	using RingPool = DsparkRingPool<Cfg::WINDOW, Cfg::SEQUENCES_MAX>;
	using RingSeq = DsparkRingSequence<Cfg::WINDOW>;
	using PagedPool = DsparkPagedPool<Cfg::PAGE_POSITIONS, Cfg::PAGES_MAX, PAGE_BYTES, Cfg::PAGED ? Cfg::SEQUENCES_MAX : 1u, Cfg::RUNS_MAX>;

	struct Forward
	{
		Draft *host_draft;
		Draft *draft;
		uint16_t **host_pages;
		uint16_t **pages;
		Picks *host_picks;
		Picks *picks;
		uint16_t *hidden;
		uint16_t *x;
		uint16_t *q;
		uint16_t *q_roped;
		uint16_t *k;
		uint16_t *k_roped;
		uint16_t *v;
		float *partials;
		uint16_t *attended;
		uint16_t *projected;
		uint16_t *residual;
		uint16_t *gate;
		uint16_t *up;
		uint16_t *act;
		uint16_t *mlp;
		uint16_t *y;
		uint16_t *logits;
		SparkDrafterTopkBf16Workspace topk_ws;
		uint32_t *candidates;
		float *markov_row;
	};

	struct State
	{
		SparkWeightdLazyPack *pack;
		SparkGpuStream stream;
		SparkDrafterGraphCache graphs;
		uint32_t multiprocessors;
		uint32_t mask_token;
		float epsilon;
		float rope_gain;
		float softmax_scale;
		float *rope_inverse;
		const uint16_t *fc;
		const uint16_t *hidden_norm;
		const uint16_t *norm;
		const uint16_t *embed;
		const uint16_t *head;
		const int64_t *d2t;
		const uint16_t *markov_previous;
		const uint16_t *markov_next;
		const uint16_t *confidence_weight;
		const uint16_t *confidence_bias;
		DsparkStandardLayer layers[Cfg::LAYERS];
		Forward forward;
		uint16_t *host_taps;
		uint32_t *host_positions;
		uint16_t *taps;
		uint32_t *positions;
		uint16_t *features_raw;
		uint16_t *features;
		uint16_t *keys_raw;
		uint16_t *values_raw;
		uint16_t *caches;
		RingPool ring;
		PagedPool paged;
		uint64_t frames;
		uint64_t rows;
	};

	static uint16_t *RingKeys(const RingSeq *sequence, uint32_t layer)
	{
		return sequence->cache + (uint64_t)(2u * layer) * LAYER_KV;
	}

	static uint16_t *RingValues(const RingSeq *sequence, uint32_t layer)
	{
		return sequence->cache + (uint64_t)(2u * layer + 1u) * LAYER_KV;
	}

	static uint16_t *PagedKeySlot(const DsparkPagedSequence *sequence, uint32_t layer, uint32_t kv_head, uint64_t position)
	{
		uint16_t *page = sequence->pages[position / Cfg::PAGE_POSITIONS];
		return page + (uint64_t)layer * PAGE_LAYER + ((uint64_t)kv_head * Cfg::PAGE_POSITIONS + (position % Cfg::PAGE_POSITIONS)) * Cfg::HEAD_DIM;
	}

	static uint16_t *PagedValSlot(const DsparkPagedSequence *sequence, uint32_t layer, uint32_t kv_head, uint64_t position)
	{
		return PagedKeySlot(sequence, layer, kv_head, position) + PAGE_HALF_LAYER;
	}

	static SparkStatus Weights(State *state, const char *pack_path)
	{
		SparkJsonDocument document;
		uint64_t payload_base = 0u;
		SparkStatus status;
		memset(&document, 0, sizeof(document));
		status = DsparkLoadManifest(pack_path, &document, &payload_base);
		if ( status == SPARK_STATUS_OK )
			status = Cfg::CheckShape(state, &document);
		if ( status == SPARK_STATUS_OK )
		{
			const DsparkBf16Spec plain[] = {
				{Cfg::NAME_FC, (uint64_t)Cfg::HIDDEN * TAP_WIDTH, &state->fc},
				{Cfg::NAME_HIDDEN_NORM, Cfg::HIDDEN, &state->hidden_norm},
				{Cfg::NAME_NORM, Cfg::HIDDEN, &state->norm},
				{"target.embed", (uint64_t)Cfg::VOCAB * Cfg::HIDDEN, &state->embed},
				{"target.head", (uint64_t)Cfg::DRAFT_VOCAB * Cfg::HIDDEN, &state->head},
				{Cfg::NAME_MARKOV_W1, (uint64_t)Cfg::VOCAB * Cfg::MARKOV, &state->markov_previous},
				{Cfg::NAME_MARKOV_W2, (uint64_t)Cfg::DRAFT_VOCAB * Cfg::MARKOV, &state->markov_next},
				{Cfg::NAME_CONF_W, CONFIDENCE, &state->confidence_weight},
				{Cfg::NAME_CONF_B, 1u, &state->confidence_bias},
			};
			status = DsparkLoadBf16Table(state->pack, &document, payload_base, Cfg::LOG_TAG, plain, (uint32_t)(sizeof(plain) / sizeof(plain[0])));
		}
		if constexpr ( HAS_D2T )
		{
			if ( status == SPARK_STATUS_OK )
			{
				const void *d2t_slice = 0;
				status = DsparkTensorBytes(state->pack, &document, payload_base, Cfg::LOG_TAG, "d2t", (uint64_t)Cfg::DRAFT_VOCAB * sizeof(int64_t),
					&d2t_slice);
				if ( status == SPARK_STATUS_OK )
					state->d2t = (const int64_t *)d2t_slice;
			}
		}
		for ( uint32_t layer = 0u; layer < Cfg::LAYERS && status == SPARK_STATUS_OK; layer++ )
		{
			DsparkStandardLayer *weights = &state->layers[layer];
			const DsparkBf16Spec tensors[] = {
				{"input_layernorm.weight", Cfg::HIDDEN, &weights->input_norm},
				{"post_attention_layernorm.weight", Cfg::HIDDEN, &weights->post_norm},
				{"self_attn.q_proj.weight", (uint64_t)Q_WIDTH * Cfg::HIDDEN, &weights->q},
				{"self_attn.k_proj.weight", (uint64_t)KV_WIDTH * Cfg::HIDDEN, &weights->k},
				{"self_attn.v_proj.weight", (uint64_t)KV_WIDTH * Cfg::HIDDEN, &weights->v},
				{"self_attn.o_proj.weight", (uint64_t)Cfg::HIDDEN * Q_WIDTH, &weights->o},
				{"self_attn.q_norm.weight", Cfg::HEAD_DIM, &weights->q_norm},
				{"self_attn.k_norm.weight", Cfg::HEAD_DIM, &weights->k_norm},
				{"mlp.gate_proj.weight", (uint64_t)Cfg::MLP * Cfg::HIDDEN, &weights->gate},
				{"mlp.up_proj.weight", (uint64_t)Cfg::MLP * Cfg::HIDDEN, &weights->up},
				{"mlp.down_proj.weight", (uint64_t)Cfg::HIDDEN * Cfg::MLP, &weights->down},
			};
			status = DsparkLoadPrefixedBf16Table(state->pack, &document, payload_base, Cfg::LOG_TAG, Cfg::LAYER_PREFIX_FMT, layer, tensors,
				(uint32_t)(sizeof(tensors) / sizeof(tensors[0])));
		}
		SparkJsonDocumentDestroy(&document);
		return status;
	}

	static SparkStatus Scratch(State *state, uint64_t context_bytes)
	{
		Forward *forward = &state->forward;
		int multiprocessors = 0;
		if constexpr ( !Cfg::PAGED )
		{
			if ( !state->ring.Init(context_bytes, SEQ_ELEMENTS, &state->caches) )
				SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		else
		{
			state->paged.context_bytes = context_bytes;
			if ( !DsparkAllocHost(&forward->host_pages, Cfg::PAGES_MAX) || !DSPARK_DEVICE(forward->pages, Cfg::PAGES_MAX) ||
				!DSPARK_DEVICE(forward->k_roped, Cfg::BLOCK * KV_WIDTH) )
				SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		}
		if constexpr ( HAS_PARTIALS )
			if ( !DSPARK_DEVICE(forward->partials, (uint64_t)Cfg::HEADS * PARTIAL_SPLITS * Cfg::BLOCK * (Cfg::HEAD_DIM + 2u)) )
				SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		if ( SparkGpuDeviceGetAttribute(&multiprocessors, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS ||
			!DsparkAllocHost(&state->host_taps, (size_t)Cfg::INGEST_ROWS * TAP_WIDTH) ||
			!DsparkAllocHost(&state->host_positions, Cfg::INGEST_ROWS) ||
			!DsparkAllocHost(&forward->host_draft, 1u) || !DsparkAllocHost(&forward->host_picks, 1u) ||
			!DSPARK_DEVICE(state->taps, (uint64_t)Cfg::INGEST_ROWS * TAP_WIDTH) || !DSPARK_DEVICE(state->positions, Cfg::INGEST_ROWS) ||
			!DSPARK_DEVICE(state->features_raw, (uint64_t)Cfg::INGEST_ROWS * Cfg::HIDDEN) ||
			!DSPARK_DEVICE(state->features, (uint64_t)Cfg::INGEST_ROWS * Cfg::HIDDEN) ||
			!DSPARK_DEVICE(state->keys_raw, (uint64_t)Cfg::INGEST_ROWS * KV_WIDTH) ||
			!DSPARK_DEVICE(state->values_raw, (uint64_t)Cfg::INGEST_ROWS * KV_WIDTH) || !DSPARK_DEVICE(forward->draft, 1u) ||
			!DSPARK_DEVICE(forward->picks, 1u) || !DSPARK_DEVICE(forward->hidden, Cfg::BLOCK * Cfg::HIDDEN) ||
			!DSPARK_DEVICE(forward->x, Cfg::BLOCK * Cfg::HIDDEN) || !DSPARK_DEVICE(forward->q, Cfg::BLOCK * Q_WIDTH) ||
			!DSPARK_DEVICE(forward->q_roped, Cfg::BLOCK * Q_WIDTH) || !DSPARK_DEVICE(forward->k, Cfg::BLOCK * KV_WIDTH) ||
			!DSPARK_DEVICE(forward->v, Cfg::BLOCK * KV_WIDTH) || !DSPARK_DEVICE(forward->attended, Cfg::BLOCK * Q_WIDTH) ||
			!DSPARK_DEVICE(forward->projected, Cfg::BLOCK * Cfg::HIDDEN) || !DSPARK_DEVICE(forward->residual, Cfg::BLOCK * Cfg::HIDDEN) ||
			!DSPARK_DEVICE(forward->gate, Cfg::BLOCK * Cfg::MLP) || !DSPARK_DEVICE(forward->up, Cfg::BLOCK * Cfg::MLP) ||
			!DSPARK_DEVICE(forward->act, Cfg::BLOCK * Cfg::MLP) || !DSPARK_DEVICE(forward->mlp, Cfg::BLOCK * Cfg::HIDDEN) ||
			!DSPARK_DEVICE(forward->y, Cfg::BLOCK * Cfg::HIDDEN) || !DSPARK_DEVICE(forward->logits, (uint64_t)Cfg::BLOCK * Cfg::DRAFT_VOCAB) ||
			SparkDrafterTopkBf16Alloc(&forward->topk_ws, Cfg::BLOCK) != SPARK_STATUS_OK ||
			!DSPARK_DEVICE(forward->candidates, Cfg::BLOCK * Cfg::CANDIDATES) ||
			!DSPARK_DEVICE(forward->markov_row, Cfg::BRANCHES * Cfg::CANDIDATES) )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		state->multiprocessors = (uint32_t)multiprocessors;
		return SPARK_STATUS_OK;
	}

	static SparkStatus IngestRows(State *state, RingSeq *sequence, uint32_t rows)
	{
		const float gain = Cfg::USE_ROPE_GAIN ? state->rope_gain : 1.0f;
		SparkStatus status = DsparkGemm(state->fc, state->taps, state->features_raw, rows, TAP_WIDTH, Cfg::HIDDEN, state->multiprocessors,
			state->stream);
		if ( status == SPARK_STATUS_OK &&
			DsparkLaunchRmsBf16(Cfg::ROUND_RMS, state->features_raw, state->hidden_norm, state->features, rows, Cfg::HIDDEN, state->epsilon,
				state->stream) != SPARK_GPU_SUCCESS )
			status = SPARK_STATUS_INTERNAL_ERROR;
		for ( uint32_t layer = 0u; layer < Cfg::LAYERS && status == SPARK_STATUS_OK; layer++ )
		{
			status = DsparkGemm(state->layers[layer].k, state->features, state->keys_raw, rows, Cfg::HIDDEN, KV_WIDTH, state->multiprocessors,
				state->stream);
			if ( status == SPARK_STATUS_OK )
				status = DsparkGemm(state->layers[layer].v, state->features, state->values_raw, rows, Cfg::HIDDEN, KV_WIDTH, state->multiprocessors,
					state->stream);
			if ( status != SPARK_STATUS_OK )
				break;
			if constexpr ( !Cfg::PAGED )
			{
				if ( DsparkLaunchHeadNormRopeRing<Draft>(Cfg::HEAD_THREADS, Cfg::HEAD_DIM, Cfg::WINDOW, COLUMNS, Cfg::HEAD_NORM_MODE, state->keys_raw,
						state->layers[layer].k_norm, state->rope_inverse, gain, state->positions, rows, Cfg::KV_HEADS, state->epsilon, (uint16_t *)0,
						RingKeys(sequence, layer), (const Draft *)0, 0ull, 1u, state->stream) != SPARK_GPU_SUCCESS ||
					DsparkLaunchStoreValuesRing<Draft>(KV_WIDTH, Cfg::HEAD_DIM, Cfg::WINDOW, COLUMNS, state->values_raw, state->positions,
						(const Draft *)0, 0ull, RingValues(sequence, layer), rows, state->stream) != SPARK_GPU_SUCCESS )
					status = SPARK_STATUS_INTERNAL_ERROR;
			}
			else
			{
				if ( DraftersSkl2Launch(DRAFTERSSKL2_draft_head_norm_rope_paged_128, rows * Cfg::KV_HEADS, Cfg::HEAD_DIM, 0u, state->stream,
						state->keys_raw, state->layers[layer].k_norm, state->rope_inverse, state->positions, (uint16_t *)0, state->forward.pages,
						(const uint64_t *)0, (const uint32_t *)0, (uint64_t)layer * PAGE_LAYER, (uint32_t)Cfg::KV_HEADS, (uint32_t)Cfg::HEAD_DIM,
						(uint32_t)Cfg::PAGE_POSITIONS, (uint32_t)Cfg::PAGE_POSITIONS, (uint32_t)DSPARK_NORM_BF16_OUT, 0u, 1.0f, state->epsilon) !=
						SPARK_GPU_SUCCESS ||
					DraftersSkl2Launch(DRAFTERSSKL2_draft_store_values_paged_256, rows, DSPARK_THREADS, 0u, state->stream, state->values_raw,
						state->positions, (const uint64_t *)0, (const uint32_t *)0, state->forward.pages,
						(uint64_t)layer * PAGE_LAYER + PAGE_HALF_LAYER, (uint32_t)KV_WIDTH, (uint32_t)Cfg::HEAD_DIM, (uint32_t)Cfg::PAGE_POSITIONS,
						(uint32_t)Cfg::PAGE_POSITIONS) != SPARK_GPU_SUCCESS )
					status = SPARK_STATUS_INTERNAL_ERROR;
			}
		}
		if ( status == SPARK_STATUS_OK && SparkGpuGetLastError() != SPARK_GPU_SUCCESS )
			status = SPARK_STATUS_INTERNAL_ERROR;
		return DsparkSettle(state->stream, status);
	}

	static SparkStatus Ingest(void *opaque, const SparkTapStreamReaderFrame *frame)
	{
		State *state = (State *)opaque;
		if constexpr ( !Cfg::PAGED )
			return state->ring.template IngestFrame<Cfg::TAPS, Cfg::HIDDEN, Cfg::INGEST_ROWS>(frame, state->host_taps, state->host_positions,
				state->taps, state->positions, state->stream, &state->frames, &state->rows,
				[&](RingSeq *sequence, uint32_t part) { return IngestRows(state, sequence, part); });
		else
			return state->paged.template IngestFrame<Cfg::TAPS, Cfg::HIDDEN, Cfg::INGEST_ROWS>(frame, state->host_taps, state->host_positions,
				state->taps, state->positions, state->stream, &state->frames, &state->rows,
				[&](DsparkPagedSequence *sequence) -> SparkStatus {
					for ( uint32_t page = 0u; page < sequence->page_count; page++ )
						state->forward.host_pages[page] = sequence->pages[page];
					if ( SparkGpuMemcpyAsync(state->forward.pages, state->forward.host_pages,
							(size_t)sequence->page_count * sizeof(*state->forward.host_pages), SPARK_GPU_COPY_HOST_TO_DEVICE, state->stream) !=
						SPARK_GPU_SUCCESS )
					{
						(void)SparkGpuStreamSynchronize(state->stream);
						SPARK_FAIL(SPARK_STATUS_IO_ERROR);
					}
					return SPARK_STATUS_OK;
				},
				[&](DsparkPagedSequence *, uint64_t, uint32_t part) { return IngestRows(state, (RingSeq *)0, part); });
	}

	static SparkStatus PrepareRing(State *state, RingSeq *sequence, uint32_t anchor, uint64_t position, uint64_t checked,
		const SparkRowSampling *sampling, uint32_t drafts, uint32_t *splits_out)
	{
		Draft *draft = state->forward.host_draft;
		uint32_t splits = 0u;
		if ( anchor >= Cfg::VOCAB || position + Cfg::BLOCK > UINT32_MAX )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		memset(draft, 0, offsetof(Draft, valid));
		draft->cache = sequence->cache;
		for ( uint32_t row = 0u; row < Cfg::BLOCK; row++ )
			draft->positions[row] = (uint32_t)(position + row);
		draft->anchor = anchor;
		draft->mask = state->mask_token;
		draft->position = (uint32_t)position;
		draft->seed = sampling->seed;
		draft->inverse_temperature = sampling->inverse_temperature;
		draft->nucleus = sampling->nucleus < 1.0f ? sampling->nucleus : 0.0f;
		draft->scale = sampling->inverse_temperature > 0.0f ? sampling->inverse_temperature : 1.0f;
		draft->top_k = sampling->top_k;
		draft->drafts = drafts;
		RingPool::template Span<Cfg::BLOCK, Cfg::SLIDING, false>(sequence, checked, position, draft);
		if constexpr ( Cfg::SPLIT_KEYS != 0u )
		{
			const uint32_t span = draft->block_at - draft->start;
			splits = (span + Cfg::SPLIT_KEYS - 1u) / Cfg::SPLIT_KEYS;
			draft->splits = splits;
		}
		if ( splits_out != 0 )
			*splits_out = splits;
		if ( SparkGpuMemcpyAsync(state->forward.draft, draft, sizeof(*draft), SPARK_GPU_COPY_HOST_TO_DEVICE, state->stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus PreparePaged(State *state, const DsparkPagedSequence *sequence, uint32_t anchor, uint64_t position,
		const SparkRowSampling *sampling, uint32_t drafts, uint32_t *splits_out)
	{
		Forward *forward = &state->forward;
		const SparkGpuStream stream = state->stream;
		const uint32_t pages = sequence != 0 ? sequence->page_count : 0u;
		uint32_t held = 0u, splits = 0u, split_rows = 0u;
		SparkStatus status;
		if ( anchor >= Cfg::VOCAB || position + Cfg::BLOCK > (uint64_t)Cfg::PAGES_MAX * Cfg::PAGE_POSITIONS )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		memset(forward->host_draft, 0, sizeof(*forward->host_draft));
		status = PagedPool::BuildRuns(sequence, position, forward->host_draft, &held);
		if ( status != SPARK_STATUS_OK )
			return status;
		for ( uint32_t row = 0u; row < Cfg::BLOCK; row++ )
			forward->host_draft->positions[row] = (uint32_t)(position + row);
		forward->host_draft->anchor = anchor;
		forward->host_draft->mask = state->mask_token;
		forward->host_draft->position = (uint32_t)position;
		if ( sampling != 0 )
		{
			forward->host_draft->seed = sampling->seed;
			forward->host_draft->top_k = sampling->top_k;
			forward->host_draft->inverse_temperature = sampling->inverse_temperature;
			forward->host_draft->nucleus = sampling->nucleus < 1.0f ? sampling->nucleus : 0.0f;
			forward->host_draft->scale = sampling->inverse_temperature > 0.0f ? sampling->inverse_temperature : 1.0f;
		}
		else
			forward->host_draft->scale = 1.0f;
		if ( held != 0u )
		{
			splits = (held + Cfg::SPLIT_ROWS_MIN - 1u) / Cfg::SPLIT_ROWS_MIN;
			splits = splits > Cfg::SPLITS_MAX ? Cfg::SPLITS_MAX : splits;
			split_rows = ((held + splits - 1u) / splits + Cfg::ATTN_TILE - 1u) / Cfg::ATTN_TILE * Cfg::ATTN_TILE;
			splits = (held + split_rows - 1u) / split_rows;
		}
		forward->host_draft->held = held;
		forward->host_draft->splits = splits;
		forward->host_draft->split_rows = split_rows;
		forward->host_draft->drafts = drafts;
		for ( uint32_t page = 0u; page < pages; page++ )
			forward->host_pages[page] = sequence->pages[page];
		if ( SparkGpuMemcpyAsync(forward->draft, forward->host_draft, sizeof(Draft), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
			(pages != 0u && SparkGpuMemcpyAsync(forward->pages, forward->host_pages, (size_t)pages * sizeof(*forward->host_pages),
				SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS) )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		*splits_out = splits;
		return SPARK_STATUS_OK;
	}

	static SparkStatus RunForward(State *state, uint32_t layers, uint32_t splits)
	{
		Forward *forward = &state->forward;
		const SparkGpuStream stream = state->stream;
		const float gain = Cfg::USE_ROPE_GAIN ? state->rope_gain : 1.0f;
		const uint32_t *positions = DsparkFieldPtr<uint32_t>(forward->draft, offsetof(Draft, positions));
		SparkStatus status = SPARK_STATUS_OK;
		if ( DsparkLaunchEmbedBf16(state->embed, forward->draft, forward->hidden, Cfg::BLOCK, Cfg::HIDDEN, stream) != SPARK_GPU_SUCCESS ||
			DsparkLaunchRmsBf16(Cfg::ROUND_RMS, forward->hidden, state->layers[0].input_norm, forward->x, Cfg::BLOCK, Cfg::HIDDEN, state->epsilon,
				stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		for ( uint32_t layer = 0u; layer < layers && status == SPARK_STATUS_OK; layer++ )
		{
			const DsparkStandardLayer *weights = &state->layers[layer];
			status = DsparkGemm(weights->q, forward->x, forward->q, Cfg::BLOCK, Cfg::HIDDEN, Q_WIDTH, state->multiprocessors, stream);
			if ( status == SPARK_STATUS_OK )
				status = DsparkGemm(weights->k, forward->x, forward->k, Cfg::BLOCK, Cfg::HIDDEN, KV_WIDTH, state->multiprocessors, stream);
			if ( status == SPARK_STATUS_OK )
				status = DsparkGemm(weights->v, forward->x, forward->v, Cfg::BLOCK, Cfg::HIDDEN, KV_WIDTH, state->multiprocessors, stream);
			if ( status != SPARK_STATUS_OK )
				break;
			if constexpr ( !Cfg::PAGED )
			{
				const uint64_t keys_offset = (uint64_t)(2u * layer) * LAYER_KV;
				const uint64_t values_offset = (uint64_t)(2u * layer + 1u) * LAYER_KV;
				const uint64_t *cache_ptr = DsparkFieldPtr<uint64_t>(forward->draft, offsetof(Draft, cache));
				const uint32_t *start_ptr = DsparkFieldPtr<uint32_t>(forward->draft, offsetof(Draft, start));
				const uint32_t *block_at_ptr = DsparkFieldPtr<uint32_t>(forward->draft, offsetof(Draft, block_at));
				const uint32_t *masked_ptr = DsparkFieldPtr<uint32_t>(forward->draft, offsetof(Draft, masked));
				const uint8_t *valid_ptr = DsparkFieldPtr<uint8_t>(forward->draft, offsetof(Draft, valid));
				if ( DsparkLaunchHeadNormRopeRing<Draft>(Cfg::HEAD_THREADS, Cfg::HEAD_DIM, Cfg::WINDOW, COLUMNS, Cfg::HEAD_NORM_MODE, forward->q,
						weights->q_norm, state->rope_inverse, gain, positions, Cfg::BLOCK, Cfg::HEADS, state->epsilon, forward->q_roped,
						(uint16_t *)0, forward->draft, 0ull, 0u, stream) != SPARK_GPU_SUCCESS ||
					DsparkLaunchHeadNormRopeRing<Draft>(Cfg::HEAD_THREADS, Cfg::HEAD_DIM, Cfg::WINDOW, COLUMNS, Cfg::HEAD_NORM_MODE, forward->k,
						weights->k_norm, state->rope_inverse, gain, positions, Cfg::BLOCK, Cfg::KV_HEADS, state->epsilon, (uint16_t *)0,
						(uint16_t *)0, forward->draft, keys_offset, 0u, stream) != SPARK_GPU_SUCCESS ||
					DsparkLaunchStoreValuesRing<Draft>(KV_WIDTH, Cfg::HEAD_DIM, Cfg::WINDOW, COLUMNS, forward->v, (const uint32_t *)0, forward->draft,
						values_offset, (uint16_t *)0, Cfg::BLOCK, stream) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				if constexpr ( Cfg::ATTN_KIND == DSPARK_ATTN_RING_SPLIT_MHA64 )
				{
					if ( splits != 0u &&
						DraftersSkl2Launch(DRAFTERSSKL2_draft_ring_split_mha64_256, dim3(Cfg::HEADS, splits), Cfg::BLOCK * DSPARK_WARP, 0u, stream,
							forward->q_roped, cache_ptr, start_ptr, block_at_ptr, masked_ptr, valid_ptr, forward->partials, keys_offset,
							values_offset, (uint32_t)Cfg::HEADS, (uint32_t)COLUMNS, (uint32_t)Cfg::SPLIT_KEYS, (uint32_t)PARTIAL_SPLITS,
							state->softmax_scale) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
					if ( DsparkLaunchAttentionMerge<Cfg::HEADS, Cfg::KV_HEADS, Cfg::BLOCK, COLUMNS, Cfg::HEAD_DIM, PARTIAL_SPLITS, Cfg::CAUSAL, false,
							false, Draft>(forward->q_roped, (const uint16_t *)0, (const uint16_t *)0, keys_offset, values_offset, forward->draft,
							state->softmax_scale, forward->partials, forward->attended, stream) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
				else if constexpr ( Cfg::ATTN_KIND == DSPARK_ATTN_RING_SPLIT_GQA128 )
				{
					if ( splits != 0u &&
						DraftersSkl2Launch(DRAFTERSSKL2_draft_split_gqa128_ring_256, dim3(Cfg::KV_HEADS * ATTN_Q_GROUPS, splits), DSPARK_THREADS, 0u,
							stream, forward->q_roped, cache_ptr, start_ptr, block_at_ptr, masked_ptr, valid_ptr, (const uint32_t *)0,
							forward->partials, keys_offset, (uint64_t)LAYER_KV, (uint32_t)Cfg::HEADS, (uint32_t)Cfg::KV_HEADS,
							(uint32_t)ATTN_Q_GROUPS, (uint32_t)Cfg::BLOCK, (uint32_t)COLUMNS, (uint32_t)Cfg::SPLIT_KEYS, (uint32_t)PARTIAL_SPLITS,
							state->softmax_scale) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
					if ( DsparkLaunchAttentionMerge<Cfg::HEADS, Cfg::KV_HEADS, Cfg::BLOCK, COLUMNS, Cfg::HEAD_DIM, PARTIAL_SPLITS, Cfg::CAUSAL, false,
							false, Draft>(forward->q_roped, (const uint16_t *)0, (const uint16_t *)0, keys_offset, values_offset, forward->draft,
							state->softmax_scale, forward->partials, forward->attended, stream) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
				else if constexpr ( Cfg::ATTN_KIND == DSPARK_ATTN_RING_SINGLE_PASS )
				{
					if ( DraftersSkl2Launch(DRAFTERSSKL2_draft_ring_single_pass_160, Cfg::HEADS, Cfg::BLOCK * DSPARK_WARP, 0u, stream,
							forward->q_roped, cache_ptr, start_ptr, block_at_ptr, masked_ptr, valid_ptr, forward->attended, keys_offset,
							(uint64_t)LAYER_KV, (uint32_t)Cfg::HEADS, (uint32_t)COLUMNS, state->softmax_scale) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
			}
			else
			{
				if ( DraftersSkl2Launch(DRAFTERSSKL2_draft_head_norm_rope_paged_128, Cfg::BLOCK * Cfg::HEADS, Cfg::HEAD_DIM, 0u, stream, forward->q,
						weights->q_norm, state->rope_inverse, positions, forward->q_roped, (uint16_t *const *)0, (const uint64_t *)0,
						(const uint32_t *)0, 0ull, (uint32_t)Cfg::HEADS, (uint32_t)Cfg::HEAD_DIM, (uint32_t)Cfg::PAGE_POSITIONS,
						(uint32_t)Cfg::PAGE_POSITIONS, (uint32_t)DSPARK_NORM_BF16_OUT, 0u, 1.0f, state->epsilon) != SPARK_GPU_SUCCESS ||
					DraftersSkl2Launch(DRAFTERSSKL2_draft_head_norm_rope_paged_128, Cfg::BLOCK * Cfg::KV_HEADS, Cfg::HEAD_DIM, 0u, stream, forward->k,
						weights->k_norm, state->rope_inverse, positions, forward->k_roped, (uint16_t *const *)0, (const uint64_t *)0,
						(const uint32_t *)0, 0ull, (uint32_t)Cfg::KV_HEADS, (uint32_t)Cfg::HEAD_DIM, (uint32_t)Cfg::PAGE_POSITIONS,
						(uint32_t)Cfg::PAGE_POSITIONS, (uint32_t)DSPARK_NORM_BF16_OUT, 0u, 1.0f, state->epsilon) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				if ( splits != 0u &&
					DraftersSkl2Launch(DRAFTERSSKL2_draft_split_gqa128_paged_256, dim3(Cfg::KV_HEADS * ATTN_Q_GROUPS, splits), DSPARK_THREADS, 0u,
						stream, forward->q_roped, forward->pages, DsparkFieldPtr<uint32_t>(forward->draft, offsetof(Draft, held)),
						DsparkFieldPtr<uint32_t>(forward->draft, offsetof(Draft, split_rows)),
						DsparkFieldPtr<uint32_t>(forward->draft, offsetof(Draft, runs)),
						DsparkFieldPtr<uint32_t>(forward->draft, offsetof(Draft, run_first)),
						DsparkFieldPtr<uint32_t>(forward->draft, offsetof(Draft, run_position)), forward->partials, (uint64_t)layer * PAGE_LAYER,
						(uint64_t)PAGE_HALF_LAYER, (uint32_t)Cfg::HEADS, (uint32_t)Cfg::KV_HEADS, (uint32_t)ATTN_Q_GROUPS, (uint32_t)Cfg::BLOCK,
						(uint32_t)Cfg::PAGE_POSITIONS, 0u, (uint32_t)Cfg::SPLITS_MAX, state->softmax_scale) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				if ( DsparkLaunchAttentionMerge<Cfg::HEADS, Cfg::KV_HEADS, Cfg::BLOCK, 0u, Cfg::HEAD_DIM, Cfg::SPLITS_MAX, false, true, false, Draft>(
						forward->q_roped, forward->k_roped, forward->v, 0ull, 0ull, forward->draft, state->softmax_scale, forward->partials,
						forward->attended, stream) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			status = DsparkGemm(weights->o, forward->attended, forward->projected, Cfg::BLOCK, Q_WIDTH, Cfg::HIDDEN, state->multiprocessors, stream);
			if ( status != SPARK_STATUS_OK )
				break;
			if ( DsparkLaunchResidualRmsBf16(Cfg::ROUND_RMS, forward->hidden, forward->projected, weights->post_norm, forward->residual, forward->x,
					Cfg::BLOCK, Cfg::HIDDEN, state->epsilon, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			status = DsparkGemm(weights->gate, forward->x, forward->gate, Cfg::BLOCK, Cfg::HIDDEN, Cfg::MLP, state->multiprocessors, stream);
			if ( status == SPARK_STATUS_OK )
				status = DsparkGemm(weights->up, forward->x, forward->up, Cfg::BLOCK, Cfg::HIDDEN, Cfg::MLP, state->multiprocessors, stream);
			if ( status != SPARK_STATUS_OK )
				break;
			if ( DsparkLaunchSwiglu(forward->gate, forward->up, forward->act, 2u * state->multiprocessors, Cfg::BLOCK * Cfg::MLP, stream) !=
				SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			status = DsparkGemm(weights->down, forward->act, forward->mlp, Cfg::BLOCK, Cfg::MLP, Cfg::HIDDEN, state->multiprocessors, stream);
			if ( status != SPARK_STATUS_OK )
				break;
			if ( layer + 1u < layers )
			{
				if ( DsparkLaunchResidualRmsBf16(Cfg::ROUND_RMS, forward->residual, forward->mlp, state->layers[layer + 1u].input_norm,
						forward->hidden, forward->x, Cfg::BLOCK, Cfg::HIDDEN, state->epsilon, stream) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else if ( layers == Cfg::LAYERS )
			{
				if ( DsparkLaunchResidualRmsBf16(Cfg::ROUND_RMS, forward->residual, forward->mlp, state->norm, forward->hidden, forward->y,
						Cfg::BLOCK, Cfg::HIDDEN, state->epsilon, stream) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			else if ( DsparkLaunchResidual(forward->residual, forward->mlp, forward->hidden, 2u * state->multiprocessors, Cfg::BLOCK * Cfg::HIDDEN,
					stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( status != SPARK_STATUS_OK )
			return status;
		if ( SparkGpuGetLastError() != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus Heads(State *state, uint32_t branch_steps, uint32_t tree_enabled)
	{
		Forward *forward = &state->forward;
		return DsparkLaunchMarkovHeads<Cfg::BLOCK, Cfg::HIDDEN, Cfg::VOCAB, Cfg::DRAFT_VOCAB, Cfg::MARKOV, Cfg::CANDIDATES, Cfg::SAMPLED,
			Cfg::BRANCHES, HAS_D2T, Draft, Picks>(state->head, forward->y, forward->logits, &forward->topk_ws, forward->candidates,
			forward->markov_row, state->markov_previous, state->markov_next, state->d2t, state->confidence_weight, state->confidence_bias,
			forward->draft, forward->picks, forward->host_picks, branch_steps, tree_enabled, state->multiprocessors, state->stream);
	}

	static SparkStatus Close(void *opaque)
	{
		State *state = (State *)opaque;
		SparkStatus status = SPARK_STATUS_OK;
		if ( state == 0 )
			return SPARK_STATUS_OK;
		if ( state->stream != 0 )
			(void)SparkGpuStreamSynchronize(state->stream);
		SparkDrafterGraphCacheDestroy(&state->graphs);
		if constexpr ( Cfg::PAGED )
			state->paged.FreeAll();
		{
			Forward *f = &state->forward;
			void *buffers[] = {
				f->draft, f->pages, f->picks, f->hidden, f->x, f->q, f->q_roped, f->k, f->k_roped, f->v, f->partials, f->attended, f->projected,
				f->residual, f->gate, f->up, f->act, f->mlp, f->y, f->logits, f->candidates, f->markov_row, state->caches, state->taps,
				state->positions, state->features_raw, state->features, state->keys_raw, state->values_raw, state->rope_inverse,
			};
			void *host_buffers[] = { f->host_draft, (void *)f->host_pages, f->host_picks, state->host_taps, state->host_positions };
			SparkDrafterTopkBf16Free(&f->topk_ws);
			DsparkFreeDeviceBuffers(buffers, (uint32_t)(sizeof(buffers) / sizeof(buffers[0])));
			DsparkFreeHostBuffers(host_buffers, (uint32_t)(sizeof(host_buffers) / sizeof(host_buffers[0])));
		}
		if ( state->stream != 0 )
			(void)SparkGpuStreamDestroy(state->stream);
		if ( state->pack != 0 )
			status = SparkWeightdLazyPackDestroy(state->pack);
		free(state->ring.sequences);
		free(state);
		return status;
	}

	static SparkStatus Open(const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind)
	{
		return DsparkDrafterOpen<State>(lane, Cfg::PAGED ? PAGE_BYTES : SEQ_BYTES,
			Cfg::PAGED ? "lane %s has a context cap below one context page" : "lane %s has a context cap below one sequence's window",
			Cfg::BAD_PACK_FMT, !Cfg::PAGED, state_out, bind, Close,
			[&](State *state) -> SparkStatus {
				SparkStatus status = Weights(state, lane->pack_path);
				if ( status == SPARK_STATUS_OK )
					status = Scratch(state, lane->context_bytes);
				if ( status == SPARK_STATUS_OK )
					status = DsparkSettle(state->stream, SPARK_STATUS_OK);
				return status;
			},
			[](const State *state) { return state->ring.capacity; });
	}

	static SparkStatus Propose(void *opaque, const SparkDraftServerRequest *request, SparkDraftBridgeNode *nodes, uint32_t capacity, uint32_t *count)
	{
		State *state = (State *)opaque;
		const uint32_t source = request->speculator_mask & (~request->speculator_mask + 1u);
		const uint32_t requested = request->depth < request->max_depth ? request->depth : request->max_depth;
		const uint32_t limit = request->node_capacity != 0u && request->node_capacity < capacity ? request->node_capacity : capacity;
		uint32_t drafts = requested, splits = 0u;
		SparkStatus status;
		*count = 0u;
		if ( limit == 0u )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		RingSeq *ring_seq = 0;
		DsparkPagedSequence *paged_seq = 0;
		uint64_t checked = 0u;
		if constexpr ( !Cfg::PAGED )
		{
			const uint64_t first = request->position > Cfg::WINDOW ? request->position - Cfg::WINDOW : 0u;
			checked = first;
			status = state->ring.PrepareProposeContext(request, first, state->stream, &ring_seq, &checked,
				[&](RingSeq *dst, const RingSeq *src, uint32_t slot, uint32_t n) {
					return RingPool::template CopyKvRange<Cfg::LAYERS, Cfg::KV_HEADS, COLUMNS, Cfg::HEAD_DIM>(dst, src, slot, n, state->stream);
				});
			if ( status != SPARK_STATUS_OK )
				return status;
		}
		else
		{
			paged_seq = state->paged.Find(request->sequence_id, 0u);
			if ( PagedPool::Covers(paged_seq, request->position) == 0u )
				return SPARK_DRAFTER_MODULE_PROPOSE_AWAIT_TAPS;
			if ( paged_seq != 0 && PagedPool::Complete(paged_seq, request->position) == 0u )
			{
				status = state->paged.FillFromDonors(paged_seq, request,
					[&](DsparkPagedSequence *dst, const DsparkPagedSequence *src, uint64_t at, uint64_t end) -> SparkStatus {
						while ( at < end )
						{
							const uint64_t page_end = (at / Cfg::PAGE_POSITIONS + 1u) * Cfg::PAGE_POSITIONS;
							const uint64_t stop = end < page_end ? end : page_end;
							const size_t bytes = (size_t)(stop - at) * Cfg::HEAD_DIM * sizeof(uint16_t);
							for ( uint32_t layer = 0u; layer < Cfg::LAYERS; layer++ )
								for ( uint32_t head = 0u; head < Cfg::KV_HEADS; head++ )
									if ( SparkGpuMemcpyAsync(PagedKeySlot(dst, layer, head, at), PagedKeySlot(src, layer, head, at), bytes,
											SPARK_GPU_COPY_DEVICE_TO_DEVICE, state->stream) != SPARK_GPU_SUCCESS ||
										SparkGpuMemcpyAsync(PagedValSlot(dst, layer, head, at), PagedValSlot(src, layer, head, at), bytes,
											SPARK_GPU_COPY_DEVICE_TO_DEVICE, state->stream) != SPARK_GPU_SUCCESS )
										SPARK_FAIL(SPARK_STATUS_IO_ERROR);
							at = stop;
						}
						return SPARK_STATUS_OK;
					});
				if ( status != SPARK_STATUS_OK )
					return DsparkSettle(state->stream, status);
			}
			if ( paged_seq != 0 && PagedPool::TokensMatch(paged_seq, request) == 0u )
				return DsparkSettle(state->stream, SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT);
		}
		drafts = drafts < Cfg::BLOCK ? drafts : Cfg::BLOCK;
		drafts = drafts < limit - 1u ? drafts : limit - 1u;
		{
			const uint32_t tree = limit > (requested > drafts ? requested : drafts) + 1u ? 1u : 0u;
			const uint32_t tree_enabled = tree != 0u && drafts >= 2u ? 1u : 0u;
			const uint32_t branch_steps = drafts < Cfg::BRANCH_LEN ? drafts : Cfg::BRANCH_LEN;
			if constexpr ( !Cfg::PAGED )
				status = PrepareRing(state, ring_seq, request->anchor_token_id, request->position, checked, &request->sampling, drafts, &splits);
			else
				status = PreparePaged(state, paged_seq, request->anchor_token_id, request->position, &request->sampling, drafts, &splits);
			if ( status == SPARK_STATUS_OK )
			{
				const uint64_t graph_key = ((uint64_t)splits << 16u) | ((uint64_t)tree_enabled << 8u) | (uint64_t)branch_steps;
				status = SparkDrafterGraphRun(&state->graphs, state->stream, graph_key, [&]() -> SparkStatus {
					SparkStatus inner = RunForward(state, Cfg::LAYERS, splits);
					if ( inner == SPARK_STATUS_OK )
						inner = Heads(state, branch_steps, tree_enabled);
					return inner;
				});
			}
			status = DsparkSettle(state->stream, status);
			if ( status != SPARK_STATUS_OK )
				return status;
			*count = DsparkPackMarkovTree<Cfg::BLOCK, Cfg::BRANCHES>(request->anchor_token_id, source, state->forward.host_picks, tree, drafts,
				requested, limit, nodes);
		}
		return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
	}

	static SparkStatus CacheRing(void *opaque, uint64_t sequence_id, uint32_t layer, uint16_t *keys, uint16_t *values, int64_t *positions)
	{
		State *state = (State *)opaque;
		if ( state == 0 )
			SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
		return state->ring.template CacheReadback<Cfg::LAYERS, LAYER_KV>(sequence_id, layer, keys, values, positions);
	}

	static SparkStatus CachePaged(void *opaque, uint64_t sequence_id, uint32_t layer, uint64_t first, uint32_t count, uint16_t *keys,
		uint16_t *values)
	{
		State *state = (State *)opaque;
		const DsparkPagedSequence *sequence = state != 0 ? state->paged.Find(sequence_id, 0u) : 0;
		uint64_t at = first, end = first + count;
		if ( sequence == 0 || layer >= Cfg::LAYERS || keys == 0 || values == 0 || end > sequence->held_end )
			SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
		while ( at < end )
		{
			const uint64_t page_end = (at / Cfg::PAGE_POSITIONS + 1u) * Cfg::PAGE_POSITIONS, stop = end < page_end ? end : page_end;
			const size_t bytes = (size_t)(stop - at) * Cfg::HEAD_DIM * sizeof(uint16_t);
			for ( uint32_t head = 0u; head < Cfg::KV_HEADS; head++ )
			{
				const uint64_t dst = ((uint64_t)head * count + (at - first)) * Cfg::HEAD_DIM;
				if ( DsparkReadback(keys + dst, PagedKeySlot(sequence, layer, head, at), bytes) != SPARK_STATUS_OK ||
					DsparkReadback(values + dst, PagedValSlot(sequence, layer, head, at), bytes) != SPARK_STATUS_OK )
					SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			}
			at = stop;
		}
		return SPARK_STATUS_OK;
	}

	static SparkStatus RunDiag(State *state, uint64_t sequence_id, uint32_t anchor, uint64_t position, uint32_t layers, SparkStatus missing_status)
	{
		uint32_t splits = 0u;
		SparkStatus status;
		if constexpr ( !Cfg::PAGED )
		{
			RingSeq *sequence = state != 0 ? state->ring.Live(sequence_id) : 0;
			const uint64_t first = position > Cfg::WINDOW ? position - Cfg::WINDOW : 0u;
			SparkRowSampling greedy;
			if ( sequence == 0 )
				SPARK_FAIL(missing_status);
			memset(&greedy, 0, sizeof(greedy));
			status = PrepareRing(state, sequence, anchor, position, RingPool::CheckedFrom(sequence, first, position), &greedy, 0u, &splits);
		}
		else
		{
			const DsparkPagedSequence *sequence = state != 0 ? state->paged.Find(sequence_id, 0u) : 0;
			if ( state == 0 || sequence == 0 )
				SPARK_FAIL(missing_status);
			status = PreparePaged(state, sequence, anchor, position, 0, 0u, &splits);
		}
		if ( status == SPARK_STATUS_OK )
			status = RunForward(state, layers, splits);
		return DsparkSettle(state->stream, status);
	}

	static SparkStatus ForwardDiag(void *opaque, uint64_t sequence_id, uint32_t anchor, uint64_t position, uint16_t *y, uint64_t *elapsed_ns)
	{
		State *state = (State *)opaque;
		const uint64_t started = SparkMonotonicNs();
		SparkStatus status = RunDiag(state, sequence_id, anchor, position, Cfg::LAYERS, SPARK_STATUS_NOT_FOUND);
		if ( elapsed_ns != 0 )
			*elapsed_ns = SparkMonotonicNs() - started;
		if ( status == SPARK_STATUS_OK && y != 0 )
			status = DsparkReadback(y, state->forward.y, (size_t)Cfg::BLOCK * Cfg::HIDDEN * sizeof(uint16_t));
		return status;
	}

	static SparkStatus TraceDiag(void *opaque, uint64_t sequence_id, uint32_t anchor, uint64_t position, uint32_t layers, uint16_t *hidden)
	{
		State *state = (State *)opaque;
		SparkStatus status;
		if ( state == 0 || hidden == 0 || layers == 0u || layers > Cfg::LAYERS )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		status = RunDiag(state, sequence_id, anchor, position, layers, SPARK_STATUS_INVALID_ARGUMENT);
		if ( status == SPARK_STATUS_OK )
			status = DsparkReadback(hidden, state->forward.hidden, (size_t)Cfg::BLOCK * Cfg::HIDDEN * sizeof(uint16_t));
		return status;
	}

	static const SparkDrafterModuleInterface *Interface()
	{
		static const SparkDrafterModuleInterface iface = {
			SPARK_DRAFTER_MODULE_ABI_VERSION,
			(uint32_t)sizeof(SparkDrafterModuleInterface),
			Cfg::INTERFACE_NAME,
			Open,
			Ingest,
			Propose,
			Close,
		};
		return &iface;
	}
};

#endif
