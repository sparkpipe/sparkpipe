#include "inference/kernels/dspark_draft_stage_common.cuh"

#define Q38_HIDDEN 5120u
#define Q38_TAPS 5u
#define Q38_TAP_WIDTH (Q38_TAPS * Q38_HIDDEN)
#define Q38_LAYERS 5u
#define Q38_HEADS 32u
#define Q38_KV_HEADS 8u
#define Q38_HEAD_DIM 128u
#define Q38_HALF (Q38_HEAD_DIM / 2u)
#define Q38_GROUP (Q38_HEADS / Q38_KV_HEADS)
#define Q38_Q_WIDTH (Q38_HEADS * Q38_HEAD_DIM)
#define Q38_KV_WIDTH (Q38_KV_HEADS * Q38_HEAD_DIM)
#define Q38_MLP 17408u
#define Q38_BLOCK 16u
#define Q38_DRAFTS (Q38_BLOCK - 1u)
#define Q38_SLIDING 8192u
#define Q38_WINDOW (Q38_SLIDING - Q38_BLOCK)
#define Q38_COLUMNS (Q38_WINDOW + Q38_BLOCK)
#define Q38_VOCAB 248320u
#define Q38_CODE 1024u
#define Q38_RANK 512u
#define Q38_PACKED (3u * Q38_RANK)
#define Q38_LANES 16u
#define Q38_BRANCH_LEN 4u
#define Q38_POOL 64u
#define Q38_EARLY (Q38_LAYERS - 1u)
#define Q38_INGEST_ROWS 256u
#define Q38_SPLIT_KEYS 256u
#define Q38_SPLITS ((Q38_WINDOW + Q38_SPLIT_KEYS - 1u) / Q38_SPLIT_KEYS)
#define Q38_QUERIES (Q38_GROUP * Q38_BLOCK)
#define Q38_ATTENTION_TILE 32u
#define Q38_STREAM_OUTPUTS 4096u
#define Q38_ATTENTION_THREADS (Q38_GROUP * DSPARK_WARP)
#define Q38_SEQUENCES_MAX 256u
#define Q38_LAYER_KV ((uint64_t)Q38_KV_HEADS * Q38_COLUMNS * Q38_HEAD_DIM)
#define Q38_SEQUENCE_ELEMENTS (2u * Q38_LAYERS * Q38_LAYER_KV)
#define Q38_SEQUENCE_BYTES (Q38_SEQUENCE_ELEMENTS * sizeof(uint16_t))
#define Q38_CONFIDENCE_FLOOR 1e-6f
#define Q38_TINY 1.1754943508222875e-38f

typedef struct Q38Layer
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
	const uint16_t *read;
	const uint16_t *write;
} Q38Layer;

using Q38Sequence = DsparkRingSequence<Q38_WINDOW>;
using Q38RingPool = DsparkRingPool<Q38_WINDOW, Q38_SEQUENCES_MAX>;

typedef struct Q38Draft
{
	uint16_t *cache;
	uint64_t seed;
	uint32_t positions[Q38_BLOCK];
	uint32_t anchor;
	uint32_t mask;
	uint32_t greedy;
	uint32_t top_k;
	float inverse_temperature;
	float nucleus;
	uint32_t start;
	uint32_t block_at;
	uint32_t masked;
	uint32_t splits;
	uint32_t tree;
	uint8_t valid[Q38_WINDOW];
} Q38Draft;

typedef struct Q38Picks
{
	uint32_t tokens[Q38_DRAFTS];
	float scores[Q38_DRAFTS];
	uint32_t branch_tokens[Q38_DRAFTS][Q38_BRANCH_LEN];
	float branch_scores[Q38_DRAFTS][Q38_BRANCH_LEN];
} Q38Picks;

typedef struct Q38Forward
{
	Q38Draft *host_draft;
	Q38Draft *draft;
	Q38Picks *host_picks;
	Q38Picks *picks;
	float *hidden_f32;
	uint16_t *hidden;
	uint16_t *x;
	uint16_t *q;
	uint16_t *q_roped;
	uint16_t *k;
	uint16_t *v;
	float *partials;
	uint16_t *attended;
	uint16_t *projected;
	uint16_t *residual;
	uint16_t *gate;
	uint16_t *up;
	uint16_t *act;
	uint16_t *mlp;
	uint16_t *raw;
	float *rms;
	uint16_t *bridge_normed;
	uint16_t *codes_projected;
	uint16_t *codes;
	uint16_t *packed;
	uint16_t *message;
	uint16_t *delta;
	uint16_t *normed;
	uint16_t *y;
	uint16_t *base;
	SparkDrafterTopkBf16Workspace topk_ws;
	uint32_t *pooled;
	uint32_t *candidates;
	uint32_t *table;
	uint32_t *alt_table;
	float *confidence;
	float *alt_confidence;
	float *refined_table;
} Q38Forward;

typedef struct Q38State
{
	SparkWeightdLazyPack *pack;
	SparkGpuStream stream;
	uint32_t multiprocessors;
	uint32_t mask_token;
	float epsilon;
	float bridge_epsilon;
	float softmax_scale;
	float *rope_inverse;
	const uint16_t *fc;
	const uint16_t *hidden_norm;
	const uint16_t *norm;
	const uint16_t *embed;
	const uint16_t *head;
	const uint16_t *codebook;
	const uint16_t *gate_bias;
	const uint16_t *bridge_gate;
	const uint16_t *bridge_sender;
	const uint16_t *bridge_value;
	Q38Layer layers[Q38_LAYERS];
	uint16_t *packed_weight;
	uint16_t *write_transposed;
	uint16_t *tg;
	uint16_t *tsv;
	Q38Forward forward;
	SparkDrafterGraphCache graphs;
	uint16_t *host_taps;
	uint32_t *host_positions;
	uint16_t *taps;
	uint32_t *positions;
	uint16_t *features_raw;
	uint16_t *features;
	uint16_t *keys_raw;
	uint16_t *values_raw;
	uint16_t *caches;
	Q38RingPool ring;
	uint64_t frames;
	uint64_t rows;
} Q38State;

static SparkStatus Q38Shape(Q38State *state, const SparkJsonDocument *document)
{
	const int32_t config = DsparkMember(document, SparkJsonGetRootToken(document), "config");
	const int32_t checkpoint = DsparkMember(document, config, "checkpoint_config");
	const int32_t dflash = DsparkMember(document, checkpoint, "dflash_config");
	const int32_t bridge = DsparkMember(document, dflash, "selected_prefix_code_bridge");
	const int32_t second = DsparkMember(document, checkpoint, "code_bridge_second_pass");
	const int32_t rope = DsparkMember(document, checkpoint, "rope_parameters");
	const DsparkExpectedU64 expected[] = {
		{checkpoint, "hidden_size", Q38_HIDDEN}, {checkpoint, "num_hidden_layers", Q38_LAYERS}, {checkpoint, "num_attention_heads", Q38_HEADS},
		{checkpoint, "num_key_value_heads", Q38_KV_HEADS}, {checkpoint, "head_dim", Q38_HEAD_DIM}, {checkpoint, "intermediate_size", Q38_MLP},
		{checkpoint, "block_size", Q38_BLOCK}, {checkpoint, "sliding_window", Q38_SLIDING}, {checkpoint, "vocab_size", Q38_VOCAB},
		{bridge, "code_size", Q38_CODE}, {bridge, "rank", Q38_RANK}, {second, "head_topk", Q38_LANES}, {second, "first_exact", Q38_LAYERS - 1u},
	};
	uint64_t value = 0u;
	float theta = 0.0f;
	int32_t token;
	SparkStatus status = DsparkCheckU64Table(document, "qwen38 dspine", expected, (uint32_t)(sizeof(expected) / sizeof(expected[0])));
	if ( status != SPARK_STATUS_OK )
		return status;
	token = DsparkMember(document, dflash, "mask_token_id");
	if ( token < 0 || SparkJsonGetUInt64(document, token, &value) != SPARK_STATUS_OK || value >= Q38_VOCAB )
		return SPARK_STATUS_SCHEMA_ERROR;
	state->mask_token = (uint32_t)value;
	token = DsparkMember(document, checkpoint, "rms_norm_eps");
	if ( token < 0 || SparkJsonGetFloat(document, token, &state->epsilon) != SPARK_STATUS_OK )
		return SPARK_STATUS_SCHEMA_ERROR;
	token = DsparkMember(document, bridge, "eps");
	if ( token < 0 || SparkJsonGetFloat(document, token, &state->bridge_epsilon) != SPARK_STATUS_OK )
		return SPARK_STATUS_SCHEMA_ERROR;
	token = DsparkMember(document, rope, "rope_theta");
	if ( token < 0 || SparkJsonGetFloat(document, token, &theta) != SPARK_STATUS_OK )
		return SPARK_STATUS_SCHEMA_ERROR;
	state->softmax_scale = (float)(1.0 / sqrt((double)Q38_HEAD_DIM));
	if ( SparkGpuMalloc((void **)&state->rope_inverse, Q38_HALF * sizeof(float)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	return DsparkUploadRopeTable(state->rope_inverse, Q38_HALF, Q38_HEAD_DIM, theta, state->stream);
}

static SparkStatus Q38Weights(Q38State *state, const char *pack_path)
{
	SparkJsonDocument document;
	uint64_t payload_base = 0u;
	const uint16_t *early = 0, *last_read = 0, *writes = 0;
	SparkStatus status;
	memset(&document, 0, sizeof(document));
	status = DsparkLoadManifest(pack_path, &document, &payload_base);
	if ( status == SPARK_STATUS_OK )
		status = Q38Shape(state, &document);
	if ( status == SPARK_STATUS_OK )
	{
		const DsparkBf16Spec plain[] = {
			{"fc.weight", (uint64_t)Q38_HIDDEN * Q38_TAP_WIDTH, &state->fc}, {"hidden_norm.weight", Q38_HIDDEN, &state->hidden_norm},
			{"norm.weight", Q38_HIDDEN, &state->norm}, {"target.embed", (uint64_t)Q38_VOCAB * Q38_HIDDEN, &state->embed},
			{"target.head", (uint64_t)Q38_VOCAB * Q38_HIDDEN, &state->head},
			{"selected_prefix_bridge.codebook", (uint64_t)Q38_VOCAB * Q38_CODE, &state->codebook},
			{"selected_prefix_bridge.early_read_weights", (uint64_t)Q38_EARLY * Q38_CODE * Q38_HIDDEN, &early},
			{"selected_prefix_bridge.read_weight", (uint64_t)Q38_CODE * Q38_HIDDEN, &last_read},
			{"selected_prefix_bridge.feature_write_weights", (uint64_t)Q38_LAYERS * Q38_HIDDEN * Q38_RANK, &writes},
			{"selected_prefix_bridge.gate.weight", (uint64_t)Q38_RANK * Q38_CODE, &state->bridge_gate},
			{"selected_prefix_bridge.gate.bias", Q38_RANK, &state->gate_bias},
			{"selected_prefix_bridge.predecessor_gate.weight", (uint64_t)Q38_RANK * Q38_CODE, &state->bridge_sender},
			{"selected_prefix_bridge.prev.weight", (uint64_t)Q38_RANK * Q38_CODE, &state->bridge_value},
		};
		status = DsparkLoadBf16Table(state->pack, &document, payload_base, "qwen38 dspine", plain, (uint32_t)(sizeof(plain) / sizeof(plain[0])));
	}
	for ( uint32_t layer = 0u; layer < Q38_LAYERS && status == SPARK_STATUS_OK; layer++ )
	{
		Q38Layer *w = &state->layers[layer];
		const DsparkBf16Spec tensors[] = {
			{"input_layernorm.weight", Q38_HIDDEN, &w->input_norm}, {"post_attention_layernorm.weight", Q38_HIDDEN, &w->post_norm},
			{"self_attn.q_proj.weight", (uint64_t)Q38_Q_WIDTH * Q38_HIDDEN, &w->q}, {"self_attn.k_proj.weight", (uint64_t)Q38_KV_WIDTH * Q38_HIDDEN, &w->k},
			{"self_attn.v_proj.weight", (uint64_t)Q38_KV_WIDTH * Q38_HIDDEN, &w->v}, {"self_attn.o_proj.weight", (uint64_t)Q38_HIDDEN * Q38_Q_WIDTH, &w->o},
			{"self_attn.q_norm.weight", Q38_HEAD_DIM, &w->q_norm}, {"self_attn.k_norm.weight", Q38_HEAD_DIM, &w->k_norm},
			{"mlp.gate_proj.weight", (uint64_t)Q38_MLP * Q38_HIDDEN, &w->gate}, {"mlp.up_proj.weight", (uint64_t)Q38_MLP * Q38_HIDDEN, &w->up},
			{"mlp.down_proj.weight", (uint64_t)Q38_HIDDEN * Q38_MLP, &w->down},
		};
		status = DsparkLoadPrefixedBf16Table(state->pack, &document, payload_base, "qwen38 dspine", "layers.%u.%s", layer, tensors,
			(uint32_t)(sizeof(tensors) / sizeof(tensors[0])));
		if ( status == SPARK_STATUS_OK )
		{
			w->read = layer < Q38_EARLY ? early + (uint64_t)layer * Q38_CODE * Q38_HIDDEN : last_read;
			w->write = writes + (uint64_t)layer * Q38_HIDDEN * Q38_RANK;
		}
	}
	SparkJsonDocumentDestroy(&document);
	return status;
}

static SparkStatus Q38Gemm(Q38State *state, const uint16_t *weight, const uint16_t *input, uint16_t *output, uint32_t rows, uint32_t input_dimension,
	uint32_t output_dimension)
{
	if ( rows == Q38_BLOCK && output_dimension >= Q38_STREAM_OUTPUTS )
		return LmStreamGemmDense<LmBf16Format>(weight, LmScaleTensorNone(), input, output, (float *)0, rows, input_dimension, output_dimension, 0u, 0u,
			state->multiprocessors, state->stream) == LM_LAUNCH_OK ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	return DsparkGemm(weight, input, output, rows, input_dimension, output_dimension, state->multiprocessors, state->stream);
}

static SparkStatus Q38Tables(Q38State *state)
{
	const uint32_t chunk = 8192u;
	uint16_t *scaled = 0;
	SparkStatus status = SPARK_STATUS_OK;
	if ( !DSPARK_DEVICE(state->packed_weight, (uint64_t)Q38_PACKED * Q38_CODE) || !DSPARK_DEVICE(state->write_transposed, (uint64_t)Q38_RANK * Q38_HIDDEN) ||
		!DSPARK_DEVICE(state->tg, (uint64_t)Q38_VOCAB * Q38_RANK) || !DSPARK_DEVICE(state->tsv, (uint64_t)Q38_VOCAB * 2u * Q38_RANK) ||
		!DSPARK_DEVICE(scaled, (uint64_t)chunk * Q38_HIDDEN) )
	{
		(void)SparkGpuFree(scaled);
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	if ( SparkGpuMemcpyAsync(state->packed_weight, state->bridge_gate, (size_t)Q38_RANK * Q38_CODE * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE,
		state->stream) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpyAsync(state->packed_weight + (uint64_t)Q38_RANK * Q38_CODE, state->bridge_sender, (size_t)Q38_RANK * Q38_CODE * sizeof(uint16_t),
		SPARK_GPU_COPY_DEVICE_TO_DEVICE, state->stream) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpyAsync(state->packed_weight + 2u * (uint64_t)Q38_RANK * Q38_CODE, state->bridge_value, (size_t)Q38_RANK * Q38_CODE * sizeof(uint16_t),
		SPARK_GPU_COPY_DEVICE_TO_DEVICE, state->stream) != SPARK_GPU_SUCCESS )
		status = SPARK_STATUS_IO_ERROR;
	if ( status == SPARK_STATUS_OK &&
		DraftersSkl2Launch(DRAFTERSSKL2_draft_q38_transpose_256, 4u * state->multiprocessors, DSPARK_THREADS, 0u, state->stream,
			state->layers[Q38_LAYERS - 1u].write, (const uint16_t *)0, state->write_transposed, (uint32_t)Q38_HIDDEN, (uint32_t)Q38_RANK, 0ull,
			0.0f) != SPARK_GPU_SUCCESS )
		status = SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t first = 0u; first < Q38_VOCAB && status == SPARK_STATUS_OK; first += chunk )
	{
		const uint32_t rows = Q38_VOCAB - first < chunk ? Q38_VOCAB - first : chunk;
		if ( DraftersSkl2Launch(DRAFTERSSKL2_draft_q38_scaled_rows_256, 4u * state->multiprocessors, DSPARK_THREADS, 0u, state->stream,
				state->head + (uint64_t)first * Q38_HIDDEN, state->norm, scaled, (uint32_t)Q38_HIDDEN, 0u, (uint64_t)rows * Q38_HIDDEN, 1.0f) !=
			SPARK_GPU_SUCCESS )
		{
			status = SPARK_STATUS_INTERNAL_ERROR;
			break;
		}
		status = Q38Gemm(state, state->write_transposed, scaled, state->tg + (uint64_t)first * Q38_RANK, rows, Q38_HIDDEN, Q38_RANK);
		if ( status != SPARK_STATUS_OK )
			break;
		if ( DraftersSkl2Launch(DRAFTERSSKL2_draft_q38_scaled_rows_256, 4u * state->multiprocessors, DSPARK_THREADS, 0u, state->stream,
				state->codebook + (uint64_t)first * Q38_CODE, (const uint16_t *)0, scaled, (uint32_t)Q38_CODE, 0u, (uint64_t)rows * Q38_CODE,
				sqrtf((float)Q38_CODE)) != SPARK_GPU_SUCCESS )
		{
			status = SPARK_STATUS_INTERNAL_ERROR;
			break;
		}
		status = Q38Gemm(state, state->packed_weight + (uint64_t)Q38_RANK * Q38_CODE, scaled, state->tsv + (uint64_t)first * 2u * Q38_RANK, rows,
			Q38_CODE, 2u * Q38_RANK);
	}
	status = DsparkSettle(state->stream, status);
	(void)SparkGpuFree(scaled);
	return status;
}

static SparkStatus Q38Scratch(Q38State *state, uint64_t context_bytes)
{
	Q38Forward *f = &state->forward;
	int multiprocessors = 0;
	if ( !state->ring.Init(context_bytes, Q38_SEQUENCE_ELEMENTS, &state->caches) ||
		SparkGpuDeviceGetAttribute(&multiprocessors, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS ||
		!DsparkAllocHost(&state->host_taps, (size_t)Q38_INGEST_ROWS * Q38_TAP_WIDTH) ||
		!DsparkAllocHost(&state->host_positions, Q38_INGEST_ROWS) || !DsparkAllocHost(&f->host_draft, 1u) ||
		!DsparkAllocHost(&f->host_picks, 1u) ||
		!DSPARK_DEVICE(state->taps, (uint64_t)Q38_INGEST_ROWS * Q38_TAP_WIDTH) || !DSPARK_DEVICE(state->positions, Q38_INGEST_ROWS) ||
		!DSPARK_DEVICE(state->features_raw, (uint64_t)Q38_INGEST_ROWS * Q38_HIDDEN) ||
		!DSPARK_DEVICE(state->features, (uint64_t)Q38_INGEST_ROWS * Q38_HIDDEN) ||
		!DSPARK_DEVICE(state->keys_raw, (uint64_t)Q38_INGEST_ROWS * Q38_KV_WIDTH) ||
		!DSPARK_DEVICE(state->values_raw, (uint64_t)Q38_INGEST_ROWS * Q38_KV_WIDTH) || !DSPARK_DEVICE(f->draft, 1u) || !DSPARK_DEVICE(f->picks, 1u) ||
		!DSPARK_DEVICE(f->hidden_f32, Q38_BLOCK * Q38_HIDDEN) || !DSPARK_DEVICE(f->hidden, Q38_BLOCK * Q38_HIDDEN) ||
		!DSPARK_DEVICE(f->x, Q38_BLOCK * Q38_HIDDEN) || !DSPARK_DEVICE(f->q, Q38_BLOCK * Q38_Q_WIDTH) ||
		!DSPARK_DEVICE(f->q_roped, Q38_BLOCK * Q38_Q_WIDTH) || !DSPARK_DEVICE(f->k, Q38_BLOCK * Q38_KV_WIDTH) ||
		!DSPARK_DEVICE(f->v, Q38_BLOCK * Q38_KV_WIDTH) ||
		!DSPARK_DEVICE(f->partials, (uint64_t)Q38_KV_HEADS * Q38_SPLITS * Q38_QUERIES * (Q38_HEAD_DIM + 2u)) ||
		!DSPARK_DEVICE(f->attended, Q38_BLOCK * Q38_Q_WIDTH) || !DSPARK_DEVICE(f->projected, Q38_BLOCK * Q38_HIDDEN) ||
		!DSPARK_DEVICE(f->residual, Q38_BLOCK * Q38_HIDDEN) || !DSPARK_DEVICE(f->gate, Q38_BLOCK * Q38_MLP) ||
		!DSPARK_DEVICE(f->up, Q38_BLOCK * Q38_MLP) || !DSPARK_DEVICE(f->act, Q38_BLOCK * Q38_MLP) ||
		!DSPARK_DEVICE(f->mlp, Q38_BLOCK * Q38_HIDDEN) || !DSPARK_DEVICE(f->raw, Q38_BLOCK * Q38_HIDDEN) ||
		!DSPARK_DEVICE(f->rms, Q38_BLOCK) || !DSPARK_DEVICE(f->bridge_normed, Q38_BLOCK * Q38_HIDDEN) ||
		!DSPARK_DEVICE(f->codes_projected, Q38_BLOCK * Q38_CODE) || !DSPARK_DEVICE(f->codes, Q38_BLOCK * Q38_CODE) ||
		!DSPARK_DEVICE(f->packed, Q38_BLOCK * Q38_PACKED) || !DSPARK_DEVICE(f->message, Q38_BLOCK * Q38_RANK) ||
		!DSPARK_DEVICE(f->delta, Q38_BLOCK * Q38_HIDDEN) || !DSPARK_DEVICE(f->normed, Q38_BLOCK * Q38_HIDDEN) ||
		!DSPARK_DEVICE(f->y, Q38_BLOCK * Q38_HIDDEN) || !DSPARK_DEVICE(f->base, (uint64_t)Q38_BLOCK * Q38_VOCAB) ||
		SparkDrafterTopkBf16Alloc(&f->topk_ws, Q38_DRAFTS) != SPARK_STATUS_OK || !DSPARK_DEVICE(f->pooled, Q38_DRAFTS * Q38_POOL) ||
		!DSPARK_DEVICE(f->candidates, Q38_DRAFTS * Q38_LANES) || !DSPARK_DEVICE(f->table, Q38_DRAFTS * Q38_LANES) ||
		!DSPARK_DEVICE(f->alt_table, Q38_DRAFTS * Q38_LANES) || !DSPARK_DEVICE(f->confidence, Q38_DRAFTS * Q38_LANES) ||
		!DSPARK_DEVICE(f->alt_confidence, Q38_DRAFTS * Q38_LANES) || !DSPARK_DEVICE(f->refined_table, Q38_DRAFTS * Q38_LANES * Q38_LANES) )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	state->multiprocessors = (uint32_t)multiprocessors;
	return SPARK_STATUS_OK;
}

static uint16_t *Q38Keys(const Q38Sequence *sequence, uint32_t layer)
{
	return sequence->cache + (uint64_t)(2u * layer) * Q38_LAYER_KV;
}

static uint16_t *Q38Values(const Q38Sequence *sequence, uint32_t layer)
{
	return sequence->cache + (uint64_t)(2u * layer + 1u) * Q38_LAYER_KV;
}

static SparkStatus Q38IngestRows(Q38State *state, Q38Sequence *sequence, uint32_t rows)
{
	SparkStatus status = Q38Gemm(state, state->fc, state->taps, state->features_raw, rows, Q38_TAP_WIDTH, Q38_HIDDEN);
	if ( status == SPARK_STATUS_OK &&
		DsparkLaunchRmsBf16(false, state->features_raw, state->hidden_norm, state->features, rows, Q38_HIDDEN, state->epsilon, state->stream) !=
			SPARK_GPU_SUCCESS )
		status = SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t layer = 0u; layer < Q38_LAYERS && status == SPARK_STATUS_OK; layer++ )
	{
		status = Q38Gemm(state, state->layers[layer].k, state->features, state->keys_raw, rows, Q38_HIDDEN, Q38_KV_WIDTH);
		if ( status == SPARK_STATUS_OK )
			status = Q38Gemm(state, state->layers[layer].v, state->features, state->values_raw, rows, Q38_HIDDEN, Q38_KV_WIDTH);
		if ( status != SPARK_STATUS_OK )
			break;
		if ( DsparkLaunchHeadNormRopeRing<Q38Draft>(Q38_HEAD_DIM, Q38_HEAD_DIM, Q38_WINDOW, Q38_COLUMNS, DSPARK_NORM_BF16_OUT, state->keys_raw,
				state->layers[layer].k_norm, state->rope_inverse, 1.0f, state->positions, rows, Q38_KV_HEADS, state->epsilon, (uint16_t *)0,
				Q38Keys(sequence, layer), (const Q38Draft *)0, 0ull, 1u, state->stream) != SPARK_GPU_SUCCESS ||
			DsparkLaunchStoreValuesRing<Q38Draft>(Q38_KV_WIDTH, Q38_HEAD_DIM, Q38_WINDOW, Q38_COLUMNS, state->values_raw, state->positions,
				(const Q38Draft *)0, 0ull, Q38Values(sequence, layer), rows, state->stream) != SPARK_GPU_SUCCESS )
			status = SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( status == SPARK_STATUS_OK && SparkGpuGetLastError() != SPARK_GPU_SUCCESS )
		status = SPARK_STATUS_INTERNAL_ERROR;
	return DsparkSettle(state->stream, status);
}

static SparkStatus Q38Ingest(void *opaque, const SparkTapStreamReaderFrame *frame)
{
	Q38State *state = (Q38State *)opaque;
	return state->ring.IngestFrame<Q38_TAPS, Q38_HIDDEN, Q38_INGEST_ROWS>(frame, state->host_taps, state->host_positions, state->taps,
		state->positions, state->stream, &state->frames, &state->rows,
		[&](Q38Sequence *sequence, uint32_t part) { return Q38IngestRows(state, sequence, part); });
}

static SparkStatus Q38Prepare(Q38State *state, Q38Sequence *sequence, uint32_t anchor, uint64_t position, uint64_t checked,
	const SparkRowSampling *sampling, uint32_t tree, uint32_t *splits_out)
{
	Q38Draft *draft = state->forward.host_draft;
	uint32_t splits;
	if ( anchor >= Q38_VOCAB || position + Q38_BLOCK > UINT32_MAX )
		return SPARK_STATUS_INVALID_ARGUMENT;
	memset(draft, 0, offsetof(Q38Draft, valid));
	draft->cache = sequence->cache;
	for ( uint32_t row = 0u; row < Q38_BLOCK; row++ )
		draft->positions[row] = (uint32_t)(position + row);
	draft->anchor = anchor;
	draft->mask = state->mask_token;
	draft->greedy = sampling->inverse_temperature > 0.0f ? 0u : 1u;
	draft->seed = sampling->seed;
	draft->inverse_temperature = sampling->inverse_temperature;
	draft->nucleus = sampling->nucleus < 1.0f ? sampling->nucleus : 0.0f;
	draft->top_k = sampling->top_k;
	draft->tree = tree;
	Q38RingPool::Span<Q38_BLOCK, Q38_SLIDING, false>(sequence, checked, position, draft);
	splits = (draft->block_at - draft->start + Q38_SPLIT_KEYS - 1u) / Q38_SPLIT_KEYS;
	draft->splits = splits;
	if ( splits_out != 0 )
		*splits_out = splits;
	return SparkGpuMemcpyAsync(state->forward.draft, draft, sizeof(*draft), SPARK_GPU_COPY_HOST_TO_DEVICE, state->stream) == SPARK_GPU_SUCCESS ?
		SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static SparkStatus Q38Bridge(Q38State *state, uint32_t layer, uint16_t *output)
{
	Q38Forward *f = &state->forward;
	const SparkGpuStream stream = state->stream;
	SparkStatus status;
	if ( DraftersSkl2Launch(DRAFTERSSKL2_draft_q38_res_bridge_scale_256, Q38_BLOCK, DSPARK_THREADS, 0u, stream, f->residual, f->mlp,
			(const uint16_t *)0, f->rms, f->raw, f->bridge_normed, (uint32_t)Q38_HIDDEN, state->bridge_epsilon) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	status = Q38Gemm(state, state->layers[layer].read, f->bridge_normed, f->codes_projected, Q38_BLOCK, Q38_HIDDEN, Q38_CODE);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( DraftersSkl2Launch(DRAFTERSSKL2_draft_q38_bridge_codes_256, Q38_BLOCK, DSPARK_THREADS, 0u, stream, f->codes_projected, state->codebook,
			(const float *)0, DsparkFieldPtr<uint32_t>(f->draft, offsetof(Q38Draft, anchor)), f->codes, (uint16_t *)0, (uint32_t)Q38_CODE, 0u, 0.0f,
			state->bridge_epsilon) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	status = Q38Gemm(state, state->packed_weight, f->codes, f->packed, Q38_BLOCK, Q38_CODE, Q38_PACKED);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( DraftersSkl2Launch(DRAFTERSSKL2_draft_q38_bridge_msg_256, Q38_BLOCK, DSPARK_THREADS, 0u, stream, f->packed, state->gate_bias,
			(const uint16_t *)0, f->message, (uint32_t)Q38_RANK, 0u, 0.0f) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	status = Q38Gemm(state, state->layers[layer].write, f->message, f->delta, Q38_BLOCK, Q38_RANK, Q38_HIDDEN);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( DraftersSkl2Launch(DRAFTERSSKL2_draft_q38_bridge_out_256, Q38_BLOCK, DSPARK_THREADS, 0u, stream, f->raw, f->rms, f->delta, output,
			(uint32_t)Q38_HIDDEN, 0u, 0.0f) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	return SPARK_STATUS_OK;
}

static SparkStatus Q38RunForward(Q38State *state, uint32_t layers, uint32_t splits)
{
	Q38Forward *f = &state->forward;
	const SparkGpuStream stream = state->stream;
	const uint32_t *positions = DsparkFieldPtr<uint32_t>(f->draft, offsetof(Q38Draft, positions));
	const uint64_t *cache_ptr = DsparkFieldPtr<uint64_t>(f->draft, offsetof(Q38Draft, cache));
	const uint32_t *start_ptr = DsparkFieldPtr<uint32_t>(f->draft, offsetof(Q38Draft, start));
	const uint32_t *block_at_ptr = DsparkFieldPtr<uint32_t>(f->draft, offsetof(Q38Draft, block_at));
	const uint32_t *masked_ptr = DsparkFieldPtr<uint32_t>(f->draft, offsetof(Q38Draft, masked));
	const uint8_t *valid_ptr = DsparkFieldPtr<uint8_t>(f->draft, offsetof(Q38Draft, valid));
	SparkStatus status = SPARK_STATUS_OK;
	if ( DsparkLaunchEmbedF32(state->embed, f->draft, f->hidden_f32, Q38_BLOCK, Q38_HIDDEN, stream) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t layer = 0u; layer < layers && status == SPARK_STATUS_OK; layer++ )
	{
		const Q38Layer *w = &state->layers[layer];
		const uint64_t keys_offset = (uint64_t)(2u * layer) * Q38_LAYER_KV;
		const uint64_t values_offset = (uint64_t)(2u * layer + 1u) * Q38_LAYER_KV;
		if ( (layer == 0u ? DsparkLaunchRmsF32(f->hidden_f32, (const uint16_t *)0, w->input_norm, f->x, Q38_BLOCK, Q38_HIDDEN, state->epsilon, stream)
				: DsparkLaunchRmsBf16(true, f->hidden, w->input_norm, f->x, Q38_BLOCK, Q38_HIDDEN, state->epsilon, stream)) != SPARK_GPU_SUCCESS )
			return SPARK_STATUS_INTERNAL_ERROR;
		status = Q38Gemm(state, w->q, f->x, f->q, Q38_BLOCK, Q38_HIDDEN, Q38_Q_WIDTH);
		if ( status == SPARK_STATUS_OK )
			status = Q38Gemm(state, w->k, f->x, f->k, Q38_BLOCK, Q38_HIDDEN, Q38_KV_WIDTH);
		if ( status == SPARK_STATUS_OK )
			status = Q38Gemm(state, w->v, f->x, f->v, Q38_BLOCK, Q38_HIDDEN, Q38_KV_WIDTH);
		if ( status != SPARK_STATUS_OK )
			break;
		if ( DsparkLaunchHeadNormRopeRing<Q38Draft>(Q38_HEAD_DIM, Q38_HEAD_DIM, Q38_WINDOW, Q38_COLUMNS, DSPARK_NORM_BF16_OUT, f->q, w->q_norm,
				state->rope_inverse, 1.0f, positions, Q38_BLOCK, Q38_HEADS, state->epsilon, f->q_roped, (uint16_t *)0, f->draft, 0ull, 0u, stream) !=
				SPARK_GPU_SUCCESS ||
			DsparkLaunchHeadNormRopeRing<Q38Draft>(Q38_HEAD_DIM, Q38_HEAD_DIM, Q38_WINDOW, Q38_COLUMNS, DSPARK_NORM_BF16_OUT, f->k, w->k_norm,
				state->rope_inverse, 1.0f, positions, Q38_BLOCK, Q38_KV_HEADS, state->epsilon, (uint16_t *)0, (uint16_t *)0, f->draft, keys_offset,
				0u, stream) != SPARK_GPU_SUCCESS ||
			DsparkLaunchStoreValuesRing<Q38Draft>(Q38_KV_WIDTH, Q38_HEAD_DIM, Q38_WINDOW, Q38_COLUMNS, f->v, (const uint32_t *)0, f->draft,
				values_offset, (uint16_t *)0, Q38_BLOCK, stream) != SPARK_GPU_SUCCESS )
			return SPARK_STATUS_INTERNAL_ERROR;
		if ( splits != 0u &&
			DraftersSkl2Launch(DRAFTERSSKL2_draft_q38_attn_split_128, dim3(Q38_KV_HEADS, splits), Q38_ATTENTION_THREADS, 0u, stream, f->q_roped,
				cache_ptr, start_ptr, block_at_ptr, masked_ptr, valid_ptr, f->partials, keys_offset, values_offset, state->softmax_scale) !=
				SPARK_GPU_SUCCESS )
			return SPARK_STATUS_INTERNAL_ERROR;
		if ( DsparkLaunchAttentionMerge<Q38_HEADS, Q38_KV_HEADS, Q38_BLOCK, Q38_COLUMNS, Q38_HEAD_DIM, Q38_SPLITS, true, false, true, Q38Draft>(
				f->q_roped, (const uint16_t *)0, (const uint16_t *)0, keys_offset, values_offset, f->draft, state->softmax_scale, f->partials,
				f->attended, stream) != SPARK_GPU_SUCCESS )
			return SPARK_STATUS_INTERNAL_ERROR;
		status = Q38Gemm(state, w->o, f->attended, f->projected, Q38_BLOCK, Q38_Q_WIDTH, Q38_HIDDEN);
		if ( status != SPARK_STATUS_OK )
			break;
		if ( DraftersSkl2Launch(DRAFTERSSKL2_draft_q38_res_rms_256, Q38_BLOCK, DSPARK_THREADS, 0u, stream, f->hidden,
				layer == 0u ? f->hidden_f32 : (const float *)0, f->projected, w->post_norm, f->residual, f->x, (uint32_t)Q38_HIDDEN,
				state->epsilon) != SPARK_GPU_SUCCESS )
			return SPARK_STATUS_INTERNAL_ERROR;
		status = Q38Gemm(state, w->gate, f->x, f->gate, Q38_BLOCK, Q38_HIDDEN, Q38_MLP);
		if ( status == SPARK_STATUS_OK )
			status = Q38Gemm(state, w->up, f->x, f->up, Q38_BLOCK, Q38_HIDDEN, Q38_MLP);
		if ( status != SPARK_STATUS_OK )
			break;
		if ( DsparkLaunchSwiglu(f->gate, f->up, f->act, 2u * state->multiprocessors, Q38_BLOCK * Q38_MLP, stream) != SPARK_GPU_SUCCESS )
			return SPARK_STATUS_INTERNAL_ERROR;
		status = Q38Gemm(state, w->down, f->act, f->mlp, Q38_BLOCK, Q38_MLP, Q38_HIDDEN);
		if ( status != SPARK_STATUS_OK )
			break;
		status = Q38Bridge(state, layer, f->hidden);
	}
	if ( status != SPARK_STATUS_OK || layers < Q38_LAYERS )
		return status;
	if ( DraftersSkl2Launch(DRAFTERSSKL2_draft_dual_rms_256, Q38_BLOCK, DSPARK_THREADS, 0u, stream, f->hidden, (const uint16_t *)0,
			(const uint16_t *)0, state->norm, f->normed, f->y, (uint32_t)Q38_HIDDEN, state->epsilon) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	status = Q38Gemm(state, state->head, f->y, f->base, Q38_BLOCK, Q38_HIDDEN, Q38_VOCAB);
	if ( status != SPARK_STATUS_OK )
		return status;
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus Q38Heads(Q38State *state, uint32_t greedy)
{
	Q38Forward *f = &state->forward;
	const SparkGpuStream stream = state->stream;
	const uint32_t *anchor_ptr = DsparkFieldPtr<uint32_t>(f->draft, offsetof(Q38Draft, anchor));
	SparkStatus status = SparkDrafterTopkBf16Launch(f->base + Q38_VOCAB, Q38_DRAFTS, Q38_VOCAB, Q38_POOL, &f->topk_ws, f->pooled, stream);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( DraftersSkl2Launch(DRAFTERSSKL2_draft_q38_pool_256, Q38_DRAFTS, DSPARK_THREADS, 0u, stream, f->pooled, f->normed, state->head,
			f->candidates) != SPARK_GPU_SUCCESS ||
		DraftersSkl2Launch(DRAFTERSSKL2_draft_q38_greedy_table_256, Q38_DRAFTS, DSPARK_THREADS, 0u, stream, anchor_ptr, f->candidates, f->raw,
			f->rms, f->packed, state->norm, state->head, state->tg, state->tsv, state->gate_bias, f->table, f->alt_table, f->confidence,
			f->alt_confidence) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	if ( greedy == 0u &&
		DraftersSkl2Launch(DRAFTERSSKL2_draft_q38_refined_256, Q38_DRAFTS * Q38_LANES, DSPARK_THREADS, 0u, stream, anchor_ptr, f->candidates, f->raw,
			f->rms, f->packed, state->codebook, state->bridge_sender, state->bridge_value, state->gate_bias, state->layers[Q38_LAYERS - 1u].write,
			state->norm, state->head, f->refined_table, state->epsilon) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	if ( DraftersSkl2Launch(DRAFTERSSKL2_draft_q38_chain_32, 1u, DSPARK_WARP, 0u, stream, DsparkFieldPtr<uint64_t>(f->draft, offsetof(Q38Draft, seed)),
			DsparkFieldPtr<uint32_t>(f->draft, offsetof(Q38Draft, positions)), DsparkFieldPtr<uint32_t>(f->draft, offsetof(Q38Draft, greedy)),
			DsparkFieldPtr<uint32_t>(f->draft, offsetof(Q38Draft, top_k)),
			DsparkFieldPtr<float>(f->draft, offsetof(Q38Draft, inverse_temperature)),
			DsparkFieldPtr<float>(f->draft, offsetof(Q38Draft, nucleus)), DsparkFieldPtr<uint32_t>(f->draft, offsetof(Q38Draft, tree)),
			f->candidates, f->table, f->alt_table, f->confidence, f->alt_confidence, f->refined_table,
			DsparkFieldMutPtr<uint32_t>(f->picks, offsetof(Q38Picks, tokens)), DsparkFieldMutPtr<float>(f->picks, offsetof(Q38Picks, scores)),
			DsparkFieldMutPtr<uint32_t>(f->picks, offsetof(Q38Picks, branch_tokens)),
			DsparkFieldMutPtr<float>(f->picks, offsetof(Q38Picks, branch_scores))) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	if ( SparkGpuMemcpyAsync(f->host_picks, f->picks, sizeof(Q38Picks), SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_IO_ERROR;
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus Q38Close(void *opaque)
{
	Q38State *state = (Q38State *)opaque;
	SparkStatus status = SPARK_STATUS_OK;
	if ( state == 0 )
		return SPARK_STATUS_OK;
	if ( state->stream != 0 )
		(void)SparkGpuStreamSynchronize(state->stream);
	SparkDrafterGraphCacheDestroy(&state->graphs);
	{
		Q38Forward *f = &state->forward;
		void *buffers[] = {
			f->draft, f->picks, f->hidden_f32, f->hidden, f->x, f->q, f->q_roped, f->k, f->v, f->partials, f->attended, f->projected, f->residual,
			f->gate, f->up, f->act, f->mlp, f->raw, f->rms, f->bridge_normed, f->codes_projected, f->codes, f->packed, f->message, f->delta,
			f->normed, f->y, f->base, f->pooled, f->candidates, f->table, f->alt_table, f->confidence, f->alt_confidence, f->refined_table,
			state->caches, state->taps, state->positions, state->features_raw, state->features, state->keys_raw, state->values_raw,
			state->packed_weight, state->write_transposed, state->tg, state->tsv, state->rope_inverse,
		};
		void *host_buffers[] = { f->host_draft, f->host_picks, state->host_taps, state->host_positions };
		DsparkFreeDeviceBuffers(buffers, (uint32_t)(sizeof(buffers) / sizeof(buffers[0])));
		SparkDrafterTopkBf16Free(&f->topk_ws);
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

static SparkStatus Q38Open(const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind)
{
	return DsparkDrafterOpen<Q38State>(lane, Q38_SEQUENCE_BYTES, "lane %s has a context cap below one sequence's window",
		"lane %s: the pack %s is not a Qwen3.8-27B DSpine pack this module reads", true, state_out, bind, Q38Close,
		[&](Q38State *state) -> SparkStatus {
			SparkStatus status = Q38Weights(state, lane->pack_path);
			if ( status == SPARK_STATUS_OK )
				status = Q38Scratch(state, lane->context_bytes);
			if ( status == SPARK_STATUS_OK )
				status = Q38Tables(state);
			return status;
		},
		[](const Q38State *state) { return state->ring.capacity; });
}

static SparkStatus Q38Propose(void *opaque, const SparkDraftServerRequest *request, SparkDraftBridgeNode *nodes, uint32_t capacity, uint32_t *count)
{
	Q38State *state = (Q38State *)opaque;
	const uint32_t source = request->speculator_mask & (~request->speculator_mask + 1u);
	const uint64_t first = request->position > Q38_WINDOW ? request->position - Q38_WINDOW : 0u;
	const uint32_t requested = request->depth < request->max_depth ? request->depth : request->max_depth;
	const uint32_t limit = request->node_capacity != 0u && request->node_capacity < capacity ? request->node_capacity : capacity;
	uint32_t drafts = requested, splits = 0u;
	Q38Sequence *sequence = 0;
	uint64_t checked = first;
	SparkStatus status;
	*count = 0u;
	if ( limit == 0u )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	status = state->ring.PrepareProposeContext(request, first, state->stream, &sequence, &checked,
		[&](Q38Sequence *dst, const Q38Sequence *src, uint32_t slot, uint32_t n) {
			return Q38RingPool::CopyKvRange<Q38_LAYERS, Q38_KV_HEADS, Q38_COLUMNS, Q38_HEAD_DIM>(dst, src, slot, n, state->stream);
		});
	if ( status != SPARK_STATUS_OK )
		return status;
	drafts = drafts < Q38_DRAFTS ? drafts : Q38_DRAFTS;
	drafts = drafts < limit - 1u ? drafts : limit - 1u;
	{
		const uint32_t tree = limit > (requested > drafts ? requested : drafts) + 1u ? 1u : 0u;
		const uint32_t greedy = request->sampling.inverse_temperature > 0.0f ? 0u : 1u;
		status = Q38Prepare(state, sequence, request->anchor_token_id, request->position, checked, &request->sampling, tree, &splits);
		if ( status == SPARK_STATUS_OK )
		{
			const uint64_t key = ((uint64_t)splits << 1u) | (uint64_t)greedy;
			status = SparkDrafterGraphRun(&state->graphs, state->stream, key, [&]() -> SparkStatus {
				SparkStatus inner = Q38RunForward(state, Q38_LAYERS, splits);
				if ( inner == SPARK_STATUS_OK )
					inner = Q38Heads(state, greedy);
				return inner;
			});
		}
		status = DsparkSettle(state->stream, status);
		if ( status != SPARK_STATUS_OK )
			return status;
		*count = DsparkPackGridTree<Q38_DRAFTS, Q38_BRANCH_LEN>(request->anchor_token_id, source, state->forward.host_picks, tree, drafts, requested,
			limit, nodes);
	}
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

static const SparkDrafterModuleInterface q38_interface = {
	SPARK_DRAFTER_MODULE_ABI_VERSION,
	(uint32_t)sizeof(SparkDrafterModuleInterface),
	"qwen38-dspine",
	Q38Open,
	Q38Ingest,
	Q38Propose,
	Q38Close,
};

extern "C" __attribute__((visibility("default"))) const SparkDrafterModuleInterface *spark_drafter_module_interface(void)
{
	return &q38_interface;
}

extern "C" __attribute__((visibility("default"))) SparkStatus spark_qwen38_dspine_cache(void *opaque, uint64_t sequence_id, uint32_t layer,
	uint16_t *keys, uint16_t *values, int64_t *positions)
{
	Q38State *state = (Q38State *)opaque;
	if ( state == 0 )
		return SPARK_STATUS_NOT_FOUND;
	return state->ring.CacheReadback<Q38_LAYERS, Q38_LAYER_KV>(sequence_id, layer, keys, values, positions);
}

static SparkStatus Q38RunDiag(Q38State *state, uint64_t sequence_id, uint32_t anchor, uint64_t position, uint32_t layers, uint32_t run_heads,
	SparkStatus missing)
{
	Q38Sequence *sequence = state != 0 ? state->ring.Live(sequence_id) : 0;
	const uint64_t first = position > Q38_WINDOW ? position - Q38_WINDOW : 0u;
	uint32_t splits = 0u;
	SparkRowSampling greedy;
	SparkStatus status;
	if ( sequence == 0 )
		return missing;
	memset(&greedy, 0, sizeof(greedy));
	status = Q38Prepare(state, sequence, anchor, position, Q38RingPool::CheckedFrom(sequence, first, position), &greedy, 0u, &splits);
	if ( status == SPARK_STATUS_OK )
		status = Q38RunForward(state, layers, splits);
	if ( status == SPARK_STATUS_OK && run_heads != 0u )
		status = Q38Heads(state, 1u);
	return DsparkSettle(state->stream, status);
}

extern "C" __attribute__((visibility("default"))) SparkStatus spark_qwen38_dspine_forward(void *opaque, uint64_t sequence_id, uint32_t anchor,
	uint64_t position, uint16_t *y, uint16_t *normed, uint32_t *candidates, uint64_t *elapsed_ns)
{
	Q38State *state = (Q38State *)opaque;
	const uint64_t started = SparkMonotonicNs();
	SparkStatus status = Q38RunDiag(state, sequence_id, anchor, position, Q38_LAYERS, 1u, SPARK_STATUS_NOT_FOUND);
	if ( elapsed_ns != 0 )
		*elapsed_ns = SparkMonotonicNs() - started;
	if ( status == SPARK_STATUS_OK && y != 0 )
		status = DsparkReadback(y, state->forward.y, (size_t)Q38_BLOCK * Q38_HIDDEN * sizeof(uint16_t));
	if ( status == SPARK_STATUS_OK && normed != 0 )
		status = DsparkReadback(normed, state->forward.normed, (size_t)Q38_BLOCK * Q38_HIDDEN * sizeof(uint16_t));
	if ( status == SPARK_STATUS_OK && candidates != 0 )
		status = DsparkReadback(candidates, state->forward.candidates, (size_t)Q38_DRAFTS * Q38_LANES * sizeof(uint32_t));
	return status;
}

extern "C" __attribute__((visibility("default"))) SparkStatus spark_qwen38_dspine_trace(void *opaque, uint64_t sequence_id, uint32_t anchor,
	uint64_t position, uint32_t layers, uint16_t *hidden)
{
	Q38State *state = (Q38State *)opaque;
	SparkStatus status;
	if ( state == 0 || hidden == 0 || layers == 0u || layers > Q38_LAYERS )
		return SPARK_STATUS_INVALID_ARGUMENT;
	status = Q38RunDiag(state, sequence_id, anchor, position, layers, 0u, SPARK_STATUS_INVALID_ARGUMENT);
	if ( status == SPARK_STATUS_OK )
		status = DsparkReadback(hidden, state->forward.hidden, (size_t)Q38_BLOCK * Q38_HIDDEN * sizeof(uint16_t));
	return status;
}
