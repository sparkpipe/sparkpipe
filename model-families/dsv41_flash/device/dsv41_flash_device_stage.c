#include <fcntl.h>
#include <math.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <unistd.h>

#include "inference/runner/device_indexer.h"
#include "inference/runner/device_stage_c.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_dsv41_flash_device_stage.h"
#include "sparkpipe/spark_dsv41_flash_family.h"
#include "sparkpipe/spark_rope_plan.h"

#define DD_ALIGNMENT 128u
#define DD_TAG "sparkpipe_dsv41_flash_device"
#define DD_HIDDEN SPARK_DSV41_FLASH_MODEL_HIDDEN_DIMENSION
#define DD_LAYERS SPARK_DSV41_FLASH_MODEL_LAYER_COUNT
#define DD_VOCAB SPARK_DSV41_FLASH_MODEL_OUTPUT_VOCAB_COUNT
#define DD_HEAD_DIM SPARK_DSV41_FLASH_MODEL_HEAD_DIMENSION
#define DD_ROPE SPARK_DSV41_FLASH_MODEL_QK_ROPE_HEAD_DIMENSION
#define DD_Q_LORA SPARK_DSV41_FLASH_MODEL_QUERY_LORA_RANK
#define DD_O_LORA SPARK_DSV41_FLASH_MODEL_OUTPUT_LORA_RANK
#define DD_GROUP_INPUT SPARK_DSV41_FLASH_MODEL_OUTPUT_GROUP_INPUT_DIMENSION
#define DD_EXPERTS SPARK_DSV41_FLASH_MODEL_MOE_ROUTED_EXPERT_COUNT
#define DD_TOP_K SPARK_DSV41_FLASH_MODEL_MOE_EXPERTS_PER_TOKEN
#define DD_MOE_INTER SPARK_DSV41_FLASH_MODEL_MOE_INTERMEDIATE_DIMENSION
#define DD_STREAMS SPARK_DSV41_FLASH_MODEL_HC_MULT
#define DD_RESIDUAL (DD_STREAMS * DD_HIDDEN)
#define DD_ORDERS (SPARK_DSV41_FLASH_MODEL_ENGRAM_MAX_NGRAM_SIZE - 1u)
#define DD_ENGRAM_HEADS SPARK_DSV41_FLASH_MODEL_ENGRAM_HEAD_COUNT
#define DD_ENGRAM_COLUMNS (DD_ORDERS * DD_ENGRAM_HEADS)
#define DD_ENGRAM_DIM SPARK_DSV41_FLASH_MODEL_ENGRAM_HEAD_DIMENSION
#define DD_ENGRAM_SCALES (DD_ENGRAM_DIM / SPARK_MXFP8_GROUP)
#define DD_ENGRAM_EMBED (DD_ENGRAM_COLUMNS * DD_ENGRAM_DIM)
#define DD_ENGRAM_KV ((DD_STREAMS + 1u) * DD_HIDDEN)
#define DD_ENGRAMS SPARK_DSV41_FLASH_MODEL_ENGRAM_MODULE_COUNT
#define DD_CACHES SPARK_DSV41_FLASH_MODEL_KV_SOURCE_COUNT
#define DD_DENSE_KEYS SPARK_DSV41_FLASH_MODEL_INDEX_TOP_K
#define DD_INDEX_HEADS SPARK_DSV41_FLASH_MODEL_INDEX_HEAD_COUNT
#define DD_INDEX_DIM SPARK_DSV41_FLASH_MODEL_INDEX_HEAD_DIMENSION
#define DD_INDEX_WIDTH (DD_INDEX_HEADS * DD_INDEX_DIM)
#define DD_CANDIDATE_BLOCK SPARK_DSV41_FLASH_MODEL_CANDIDATE_BLOCK_SIZE
#define DD_CANDIDATE_BLOCKS SPARK_DSV41_FLASH_MODEL_CANDIDATE_TOPK_BLOCKS
#define DD_CANDIDATE_KEYS (DD_CANDIDATE_BLOCKS * DD_CANDIDATE_BLOCK)
#define DD_CANDIDATE_SOURCE SPARK_DSV41_FLASH_MODEL_CANDIDATE_SOURCE_LAYER
#define DD_EPSILON SPARK_DSV41_FLASH_MODEL_RMS_NORM_EPSILON

_Static_assert(SPARK_DSV41_FLASH_MODEL_OUTPUT_GROUP_COUNT % 8u == 0u, "a rank holds whole output groups");
_Static_assert((DD_MOE_INTER / 8u) % SPARK_MXFP8_GROUP == 0u && (DD_ENGRAM_KV / 8u) % SPARK_MXFP8_GROUP == 0u, "rank slices hold whole 32-wide scale groups");
_Static_assert(DD_INDEX_HEADS <= SPARK_INDEXER_MAX_HEADS && DD_INDEX_DIM <= SPARK_INDEXER_MAX_HEAD_DIM && DD_DENSE_KEYS <= SPARK_INDEXER_MAX_TOPK,
	"the indexer fits the shared indexer's heads, head width and top-k");
_Static_assert(DD_CANDIDATE_BLOCKS <= SPARK_INDEXER_MAX_TOPK && DD_CANDIDATE_BLOCK != 0u, "the candidate blocks fit the shared top-k");
_Static_assert(DD_INDEX_DIM > DD_ROPE && DD_INDEX_DIM % 32u == 0u, "an index head ropes its last 64 dimensions and rounds in 32-wide FP4 blocks");

typedef struct D41Variant { uint32_t tp_degree, heads, query_width, groups, output_width, local_experts, shared_rows, engram_kv_local; } D41Variant;
typedef struct D41EngramTable { const uint8_t *payload, *scale; uint64_t rows; } D41EngramTable;
typedef struct D41EngramCall { struct D41State *state; uint32_t rows; } D41EngramCall;
typedef struct D41TensorBind { const char *name, *kind; uint64_t bytes; SparkTensor *out; } D41TensorBind;
typedef struct D41WeightBind { const char *name; uint32_t rows, cols; SparkDeviceWeight *out; } D41WeightBind;

typedef struct D41Layer
{
	SparkDeviceHyper hyper[2];
	SparkTensor norm[2], q_norm, kv_norm, sinks, c_kv, c_gate, c_norm, idx_k, idx_k_norm, idx_weights, router, router_bias, engram_query, engram_key;
	SparkDeviceWeight q_a, q_b, kv, o_a, o_b, idx_q_b, shared_gate_up, shared_down, engram_kv;
	SparkDeviceExpertMatrix gate, up, down;
} D41Layer;

typedef struct D41State
{
	SparkDeviceStageBase base;
	const D41Variant *v;
	D41Layer layers[DD_LAYERS];
	SparkTensor final_norm, token_map, multipliers, primes, offsets;
	SparkHeadRopeParams query_rope[2], key_rope[2], output_rope[2], index_query_rope, index_key_rope;
	SparkTensor streams, pre, post, comb, mixed, normed, quantized, partial, shared_out, router_logits;
	SparkTensor q_latent, q_normed, query, kv, attended, records, wo_a_out, compressed_kv, compressed_score, pooled, latent;
	SparkTensor index_key, index_query, index_weights, index_scores, selected, candidate_blocks, candidates;
	SparkTensor store[2], rope[2], last[2], keep_kv, keep_score, engram_embed, engram_local, engram_lanes, engram_gathered;
	SparkDeviceFfnScratch ffn;
	SparkDeviceExpertsScratch experts;
	SparkDeviceBuffer engram_ids, engram_payload, engram_scale, engram_local_ids, pre_init;
	uint32_t *host_last, engram_pad, engram_rows[DD_ENGRAMS], engram_open;
	D41EngramCall *engram_calls;
	_Atomic uint32_t engram_error;
	D41EngramTable engram[DD_ENGRAMS];
	SparkNamedPack engram_pack;
	int engram_fd;
	void *engram_map;
	uint64_t engram_bytes;
} D41State;

static uint32_t D41RatioSlot(uint32_t ratio) { return ratio == 2u ? 0u : 1u; }
static uint32_t D41EngramLayer(uint32_t which) { return which == 0u ? SPARK_DSV41_FLASH_MODEL_ENGRAM_LAYER_0 : SPARK_DSV41_FLASH_MODEL_ENGRAM_LAYER_1; }
static void D41PreInit(void *raw, const void *variant) { D41State *s = (D41State *)raw; s->v = (const D41Variant *)variant; s->engram_fd = -1; atomic_store_explicit(&s->engram_error, 0u, memory_order_relaxed); }

static SparkIndexerShape D41IndexShape(uint32_t ratio)
{
	return (SparkIndexerShape){ .heads = DD_INDEX_HEADS, .head_dimension = DD_INDEX_DIM, .key_norm = SPARK_INDEXER_NORM_NONE,
		.key_norm_epsilon = DD_EPSILON, .score_scale = 1.0f, .topk = DD_DENSE_KEYS, .key_ratio = ratio,
		.query_stride = DD_INDEX_WIDTH, .weight_stride = DD_INDEX_HEADS, .heads_in_order = 1u, .round_bf16 = 1u, .key_stride = DD_INDEX_DIM };
}

static SparkHeadRopeParams D41TailRope(uint32_t heads, uint32_t width, const float *table, float sign)
{
	SparkHeadRopeParams p = { .heads = heads, .head_dimension = DD_ROPE, .rope_dimension = DD_ROPE, .input_stride = heads * width,
		.output_stride = heads * width, .input_offset = width - DD_ROPE, .input_head_stride = width, .output_head_stride = width,
		.plain = 1u, .interleaved = 1u, .scale = 1.0f };
	for ( uint32_t pair = 0u; pair < DD_ROPE / 2u; pair++ ) p.inverse_frequency[pair] = sign * table[pair];
	return p;
}

static void D41Shapes(void *raw)
{
	D41State *s = (D41State *)raw;
	const D41Variant *v = s->v;
	const SparkIndexerShape index = D41IndexShape(1u);
	s->base.shape = (SparkDeviceStageShape){
		.tag = DD_TAG, .hidden = DD_HIDDEN, .vocab = DD_VOCAB, .layers = DD_LAYERS, .kv_layers = DD_LAYERS + DD_CACHES,
		.kv_heads = 1u, .kv_head_dimension = DD_HEAD_DIM, .pack_alignment = DD_ALIGNMENT, .epsilon = DD_EPSILON,
		.projection = SPARK_PROJECTION_GEMV, .prenormed_head = 1u, .index_layers = DD_CACHES,
		.index_page_bytes = SparkIndexerCacheBytes(&index, 1u, SPARK_DEVICE_RUNNER_PAGE_SLOTS) };
	for ( uint32_t yarn = 0u; yarn < 2u; yarn++ )
	{
		float table[SPARK_KERNEL_ROPE_PAIRS];
		if ( yarn != 0u )
			SparkRopeYarnRampTable(table, DD_ROPE, SPARK_DSV41_FLASH_MODEL_COMPRESS_ROPE_THETA, SPARK_DSV41_FLASH_MODEL_YARN_FACTOR,
				(float)SPARK_DSV41_FLASH_MODEL_YARN_BETA_FAST, (float)SPARK_DSV41_FLASH_MODEL_YARN_BETA_SLOW,
				SPARK_DSV41_FLASH_MODEL_YARN_ORIGINAL_MAX_POSITION_EMBEDDINGS);
		else
			for ( uint32_t pair = 0u; pair < DD_ROPE / 2u; pair++ )
				table[pair] = 1.0f / powf(SPARK_DSV41_FLASH_MODEL_ROPE_THETA, (float)(2u * pair) / (float)DD_ROPE);
		s->query_rope[yarn] = D41TailRope(v->heads, DD_HEAD_DIM, table, 1.0f);
		s->key_rope[yarn] = D41TailRope(1u, DD_HEAD_DIM, table, 1.0f);
		s->output_rope[yarn] = D41TailRope(v->heads, DD_HEAD_DIM, table, -1.0f);
		if ( yarn != 0u ) { s->index_query_rope = D41TailRope(DD_INDEX_HEADS, DD_INDEX_DIM, table, 1.0f); s->index_key_rope = D41TailRope(1u, DD_INDEX_DIM, table, 1.0f); }
	}
}

static uint32_t D41ScratchSlices(void *raw, SparkDeviceStageSlice *slices) {
	D41State *s = (D41State *)raw; const D41Variant *v = s->v;
	const uint32_t max_pos = s->base.stage.max_positions, pos = max_pos < DD_DENSE_KEYS ? max_pos : DD_DENSE_KEYS;
	const uint32_t dense = max_pos < DD_CANDIDATE_KEYS ? max_pos : DD_CANDIDATE_KEYS, stride = SparkIndexerScoreStride(max_pos);
	const uint64_t r = s->base.stage.max_rows, h = DD_HIDDEN, t = r * sizeof(uint32_t), parts = 2u * (((uint64_t)pos + 127u) / 128u);
	const uint64_t kv_keep = (uint64_t)(DD_CACHES - 1u) * s->base.stage.verify_rows * DD_HEAD_DIM * sizeof(float);
	const uint64_t rec = SparkDeviceStageMax(SparkOpsAttentionScratchBytes(s->base.stage.max_rows, v->heads, DD_HEAD_DIM, pos), r * v->heads * parts * (DD_HEAD_DIM + 2u) * sizeof(float));
	const uint64_t sf = SparkDeviceStageMax(r * SparkIndexerScoreStride(dense), (uint64_t)stride);
	const uint64_t bf = SparkDeviceStageMax(sf / DD_CANDIDATE_BLOCK + r * SPARK_INDEXER_SCORE_ALIGN, (uint64_t)SparkIndexerBlockStride(stride, DD_CANDIDATE_BLOCK));
	const uint64_t dequant = SparkDeviceStageMax(SparkDeviceStageMax(SparkDeviceStageMax((uint64_t)DD_Q_LORA * DD_HIDDEN, (uint64_t)v->query_width * DD_Q_LORA), (uint64_t)DD_INDEX_WIDTH * DD_Q_LORA),
		SparkDeviceStageMax((uint64_t)DD_HIDDEN * v->output_width, SparkDeviceStageMax((uint64_t)2u * v->shared_rows * DD_HIDDEN, (uint64_t)v->engram_kv_local * DD_ENGRAM_EMBED)));
	const SparkDeviceStageSlice plan[] = {
		{ r * DD_RESIDUAL * 2u, &s->streams }, { r * DD_STREAMS * sizeof(float), &s->pre }, { r * DD_STREAMS * sizeof(float), &s->post },
		{ r * DD_STREAMS * DD_STREAMS * sizeof(float), &s->comb }, { r * h * 2u, &s->mixed }, { r * h * 2u, &s->normed },
		{ r * h * 2u, &s->quantized }, { r * h * 2u, &s->partial }, { r * h * 2u, &s->shared_out },
		{ r * DD_EXPERTS * sizeof(float), &s->router_logits }, { r * DD_Q_LORA * 2u, &s->q_latent }, { r * DD_Q_LORA * 2u, &s->q_normed },
		{ r * v->query_width * 2u, &s->query }, { r * DD_HEAD_DIM * 2u, &s->kv }, { r * v->query_width * 2u, &s->attended },
		{ rec, &s->records }, { r * v->output_width * 2u, &s->wo_a_out }, { r * DD_HEAD_DIM * sizeof(float), &s->compressed_kv },
		{ r * DD_HEAD_DIM * sizeof(float), &s->compressed_score }, { r * DD_HEAD_DIM * 2u, &s->pooled }, { r * DD_HEAD_DIM * 2u, &s->latent },
		{ r * DD_INDEX_DIM * 2u, &s->index_key }, { r * DD_INDEX_WIDTH * 2u, &s->index_query }, { r * DD_INDEX_HEADS * sizeof(float), &s->index_weights },
		{ sf * sizeof(float), &s->index_scores }, { SparkIndexerSelectedBytes(s->base.stage.max_rows, DD_DENSE_KEYS), &s->selected },
		{ bf * sizeof(float), &s->candidate_blocks }, { SparkIndexerSelectedBytes(s->base.stage.max_rows, DD_CANDIDATE_BLOCKS), &s->candidates },
		{ t, &s->store[0] }, { t, &s->store[1] }, { t, &s->rope[0] }, { t, &s->rope[1] }, { t, &s->last[0] }, { t, &s->last[1] },
		{ kv_keep, &s->keep_kv }, { kv_keep, &s->keep_score }, { r * DD_ENGRAM_EMBED * 2u, &s->engram_embed }, { r * v->engram_kv_local * 2u, &s->engram_local },
		{ (uint64_t)v->tp_degree * r * v->engram_kv_local * 2u, &s->engram_lanes }, { r * DD_ENGRAM_KV * 2u, &s->engram_gathered },
		{ r * 2u * v->shared_rows * 2u, &s->ffn.gate_up }, { r * v->shared_rows * 2u, &s->ffn.act }, { dequant * 2u, &s->base.stage.dequant }
	};
	return SparkDeviceStageAppendRoutedScratch(&s->experts, r * DD_TOP_K, DD_MOE_INTER, h, slices, SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan));
}

static uint32_t D41RecurrentPools(const void *raw, SparkDeviceStageRecurrentPlan *pools) {
	(void)raw; pools[0] = (SparkDeviceStageRecurrentPlan){ DD_CACHES - 1u, 2u * DD_HEAD_DIM * sizeof(float) };
	pools[1] = (SparkDeviceStageRecurrentPlan){ 1u, (DD_ORDERS + 1u) * sizeof(int32_t) }; return 2u;
}

static SparkStatus D41Configure(void *raw, const SparkStageRunnerModelOpen *request)
{
	D41State *s = (D41State *)raw;
	const D41Variant *v = s->v;
	const SparkDeviceStageConfigValue cfg[] = { { "hidden", DD_HIDDEN }, { "layers", DD_LAYERS }, { "vocab", DD_VOCAB },
		{ "vocab_rows", SparkCeilDivU32(DD_VOCAB, v->tp_degree) }, { "heads", v->heads }, { "experts", DD_EXPERTS }, { "local_experts", v->local_experts },
		{ "top_k", DD_TOP_K }, { "shared_rows", v->shared_rows } };
	SparkStatus status = SparkDeviceStageExpectConfig(&s->base.stage, cfg, sizeof(cfg) / sizeof(cfg[0]));
	(void)request;
	if ( status == SPARK_STATUS_OK && (SparkNamedPackConfigU32(&s->base.stage.pack, "engram_pad", &s->engram_pad) != SPARK_STATUS_OK ||
		SparkNamedPackConfigU32(&s->base.stage.pack, "engram_rows_0", &s->engram_rows[0]) != SPARK_STATUS_OK ||
		SparkNamedPackConfigU32(&s->base.stage.pack, "engram_rows_1", &s->engram_rows[1]) != SPARK_STATUS_OK) )
		status = SparkDeviceStageRefuse(&s->base.stage, SPARK_STATUS_PARSE_ERROR, "the pack configuration lacks the engram pad id or table rows");
	return status;
}

static SparkStatus D41AfterReserve(void *raw, const SparkStageRunnerModelOpen *request)
{
	D41State *s = (D41State *)raw;
	SparkDeviceStage *st = &s->base.stage;
	const char *rank_path = request->configuration->rank_pack_path, *slash = strrchr(rank_path, '/');
	char path[1024], name[64];
	uint32_t rows[DD_ENGRAMS] = { 0u, 0u };
	if ( snprintf(path, sizeof(path), "%.*s%s", slash != 0 ? (int)(slash - rank_path) + 1 : 0, rank_path, "dsv41_flash.engram.pack") >= (int)sizeof(path) )
		return SparkDeviceStageRefuse(st, SPARK_STATUS_INVALID_ARGUMENT, "the engram table path is too long");
	if ( SparkNamedPackOpen(path, SPARK_NAMED_PACK_MAGIC, SPARK_NAMED_PACK_VERSION, DD_ALIGNMENT, &s->engram_pack) != SPARK_STATUS_OK )
	{
		fprintf(stderr, "%s: cannot open the engram tables %s beside the rank pack\n", s->base.shape.tag, path);
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	s->engram_open = 1u;
	s->engram_bytes = s->engram_pack.file_bytes;
	if ( SparkNamedPackConfigU32(&s->engram_pack, "engram_rows_0", &rows[0]) != SPARK_STATUS_OK ||
		SparkNamedPackConfigU32(&s->engram_pack, "engram_rows_1", &rows[1]) != SPARK_STATUS_OK ||
		rows[0] != s->engram_rows[0] || rows[1] != s->engram_rows[1] )
		return SparkDeviceStageRefuse(st, SPARK_STATUS_TARGET_MISMATCH, "the engram tables are not this checkpoint's two engram modules");
	if ( (s->engram_fd = open(path, O_RDONLY)) < 0 ) return SparkDeviceStageRefuse(st, SPARK_STATUS_IO_ERROR, "cannot read the engram tables");
	if ( (s->engram_map = mmap(0, (size_t)s->engram_bytes, PROT_READ, MAP_SHARED, s->engram_fd, 0)) == MAP_FAILED )
	{
		s->engram_map = 0;
		return SparkDeviceStageRefuse(st, SPARK_STATUS_IO_ERROR, "cannot map the engram tables");
	}
	for ( uint32_t w = 0u; w < DD_ENGRAMS; w++ )
	{
		SparkNamedPackEntry payload, scale;
		snprintf(name, sizeof(name), "engram.%u.payload", w);
		if ( SparkNamedPackEntryLoad(&s->engram_pack, name, &payload) != SPARK_STATUS_OK || strcmp(payload.kind, "fp8") != 0 ||
			payload.bytes != (uint64_t)rows[w] * DD_ENGRAM_DIM )
			return SparkDeviceStageRefuse(st, SPARK_STATUS_SCHEMA_ERROR, "an engram table lacks its fp8 rows");
		snprintf(name, sizeof(name), "engram.%u.scale", w);
		if ( SparkNamedPackEntryLoad(&s->engram_pack, name, &scale) != SPARK_STATUS_OK || strcmp(scale.kind, "e8m0") != 0 ||
			scale.bytes != (uint64_t)rows[w] * DD_ENGRAM_SCALES )
			return SparkDeviceStageRefuse(st, SPARK_STATUS_SCHEMA_ERROR, "an engram table lacks its e8m0 scales");
		s->engram[w] = (D41EngramTable){ (const uint8_t *)s->engram_map + s->engram_pack.payload_base + payload.payload_offset,
			(const uint8_t *)s->engram_map + s->engram_pack.payload_base + scale.payload_offset, rows[w] };
	}
	return SPARK_STATUS_OK;
}

static void D41Close(void *model) {
	D41State *s = (D41State *)model;
	if ( s == 0 ) return;
	if ( s->engram_calls != 0 || s->engram_ids.handle != 0u ) (void)SparkDeviceSynchronize(SPARK_DEVICE_WAIT_FOREVER);
	if ( s->engram_map != 0 ) munmap(s->engram_map, (size_t)s->engram_bytes);
	if ( s->engram_fd >= 0 ) close(s->engram_fd);
	if ( s->engram_open != 0u ) SparkNamedPackClose(&s->engram_pack);
	SparkDeviceBuffer *bufs[] = { &s->engram_ids, &s->engram_payload, &s->engram_scale, &s->engram_local_ids, &s->pre_init };
	for ( uint32_t i = 0u; i < 5u; i++ ) if ( bufs[i]->handle != 0u ) (void)SparkDeviceFree(bufs[i]);
	free(s->engram_calls); free(s->host_last); SparkDeviceStageClose(model);
}

static SparkStatus D41BindTensors(SparkDeviceStage *st, const SparkStageRunnerDeviceWeights *w, uint32_t l, const D41TensorBind *b, uint32_t n)
{ SparkStatus s = SPARK_STATUS_OK; for ( uint32_t i = 0u; i < n && s == SPARK_STATUS_OK; i++ ) s = SparkDeviceStageLayerTensor(st, w, l, b[i].name, b[i].kind, b[i].bytes, b[i].out); return s; }
static SparkStatus D41BindLayerWeights(SparkDeviceStage *st, const SparkStageRunnerDeviceWeights *w, uint32_t l, const D41WeightBind *b, uint32_t n)
{ SparkStatus s = SPARK_STATUS_OK; for ( uint32_t i = 0u; i < n && s == SPARK_STATUS_OK; i++ ) s = SparkDeviceStageLayerWeight(st, w, l, b[i].name, b[i].rows, b[i].cols, b[i].out); return s; }

static SparkStatus D41BindLayer(D41State *s, const SparkStageRunnerDeviceWeights *w, uint32_t i)
{
	const D41Variant *v = s->v;
	SparkDeviceStage *st = &s->base.stage;
	D41Layer *l = &s->layers[i];
	const D41TensorBind t[] = {
		{ "attn_norm", "f32", DD_HIDDEN * sizeof(float), &l->norm[D41_ATTENTION_PART] },
		{ "ffn_norm", "f32", DD_HIDDEN * sizeof(float), &l->norm[D41_FFN_PART] },
		{ "q_norm", "f32", DD_Q_LORA * sizeof(float), &l->q_norm }, { "kv_norm", "f32", DD_HEAD_DIM * sizeof(float), &l->kv_norm },
		{ "sinks", "f32", (uint64_t)v->heads * sizeof(float), &l->sinks },
		{ "router", "bf16", (uint64_t)DD_EXPERTS * DD_HIDDEN * 2u, &l->router }, { "router_bias", "f32", DD_EXPERTS * sizeof(float), &l->router_bias } };
	const D41WeightBind wb[] = {
		{ "q_a", DD_Q_LORA, DD_HIDDEN, &l->q_a }, { "q_b", v->query_width, DD_Q_LORA, &l->q_b }, { "kv", DD_HEAD_DIM, DD_HIDDEN, &l->kv },
		{ "o_a", v->output_width, DD_GROUP_INPUT, &l->o_a }, { "o_b", DD_HIDDEN, v->output_width, &l->o_b },
		{ "shared_gate_up", 2u * v->shared_rows, DD_HIDDEN, &l->shared_gate_up }, { "shared_down", DD_HIDDEN, v->shared_rows, &l->shared_down } };
	SparkStatus status = SparkDeviceStageBindLayerHyper(st, w, i, "attn_hc", "_", SPARK_HC_COMB_MIXES, DD_RESIDUAL, 3u, &l->hyper[D41_ATTENTION_PART]);
	SPARK_TRY(status, SparkDeviceStageBindLayerHyper(st, w, i, "ffn_hc", "_", SPARK_HC_COMB_MIXES, DD_RESIDUAL, 3u, &l->hyper[D41_FFN_PART]));
	SPARK_TRY(status, D41BindTensors(st, w, i, t, 7u));
	SPARK_TRY(status, D41BindLayerWeights(st, w, i, wb, 7u));
	if ( status == SPARK_STATUS_OK && D41KvSource(i) != 0u )
	{
		const D41TensorBind ct[] = { { "c_kv", "bf16", (uint64_t)DD_HEAD_DIM * DD_HIDDEN * 2u, &l->c_kv },
			{ "c_norm", "f32", DD_HEAD_DIM * sizeof(float), &l->c_norm },
			{ "idx_k", "bf16", (uint64_t)DD_INDEX_DIM * DD_HEAD_DIM * 2u, &l->idx_k }, { "idx_k_norm", "f32", DD_INDEX_DIM * sizeof(float), &l->idx_k_norm } };
		status = D41BindTensors(st, w, i, ct, 4u);
		if ( status == SPARK_STATUS_OK && D41Ratio(i) == 2u )
			status = SparkDeviceStageLayerTensor(st, w, i, "c_gate", "bf16", (uint64_t)DD_HEAD_DIM * DD_HIDDEN * 2u, &l->c_gate);
	}
	if ( status == SPARK_STATUS_OK && D41IndexSource(i) != 0u )
	{
		status = SparkDeviceStageLayerWeight(st, w, i, "idx_q_b", DD_INDEX_WIDTH, DD_Q_LORA, &l->idx_q_b);
		SPARK_TRY(status, SparkDeviceStageLayerTensor(st, w, i, "idx_weights", "bf16", (uint64_t)DD_INDEX_HEADS * DD_HIDDEN * 2u, &l->idx_weights));
	}
	SPARK_TRY(status, SparkDeviceStageBindExpertMxfp4(st, w, i, "moe_w1", ".", v->local_experts, DD_TOP_K, DD_MOE_INTER, DD_HIDDEN, SPARK_MXFP4_GROUP, &l->gate));
	SPARK_TRY(status, SparkDeviceStageBindExpertMxfp4(st, w, i, "moe_w3", ".", v->local_experts, DD_TOP_K, DD_MOE_INTER, DD_HIDDEN, SPARK_MXFP4_GROUP, &l->up));
	SPARK_TRY(status, SparkDeviceStageBindExpertMxfp4(st, w, i, "moe_w2", ".", v->local_experts, DD_TOP_K, DD_HIDDEN, DD_MOE_INTER, SPARK_MXFP4_GROUP, &l->down));
	if ( status != SPARK_STATUS_OK || D41EngramIndex(i) < 0 ) return status;
	const D41TensorBind et[] = { { "engram_query", "bf16", (uint64_t)DD_STREAMS * DD_HIDDEN * 2u, &l->engram_query },
		{ "engram_key", "bf16", (uint64_t)DD_STREAMS * DD_HIDDEN * 2u, &l->engram_key } };
	status = SparkDeviceStageLayerWeight(st, w, i, "engram_kv", v->engram_kv_local, DD_ENGRAM_EMBED, &l->engram_kv);
	SPARK_TRY(status, D41BindTensors(st, w, i, et, 2u));
	return status;
}

static SparkStatus D41BindWeights(void *raw, const SparkStageRunnerDeviceWeights *weights)
{
	D41State *s = (D41State *)raw;
	SparkDeviceStage *st = &s->base.stage;
	const uint64_t rows = st->max_rows, slots = rows * DD_ENGRAM_COLUMNS;
	const D41TensorBind globals[] = {
		{ "final_norm", "f32", DD_HIDDEN * sizeof(float), &s->final_norm },
		{ "engram.token_map", "i32", (uint64_t)DD_VOCAB * sizeof(int32_t), &s->token_map },
		{ "engram.multipliers", "i64", (uint64_t)DD_ENGRAMS * (DD_ORDERS + 1u) * sizeof(int64_t), &s->multipliers },
		{ "engram.primes", "i64", (uint64_t)DD_ENGRAMS * DD_ENGRAM_COLUMNS * sizeof(int64_t), &s->primes },
		{ "engram.offsets", "i64", (uint64_t)DD_ENGRAMS * DD_ENGRAM_COLUMNS * sizeof(int64_t), &s->offsets } };
	const struct { SparkDeviceBuffer *buf; uint64_t bytes; const char *owner; } shared[] = {
		{ &s->engram_ids, DD_ENGRAMS * slots * sizeof(int64_t), "dsv41 engram ids" },
		{ &s->engram_payload, DD_ENGRAMS * slots * DD_ENGRAM_DIM, "dsv41 engram rows" },
		{ &s->engram_scale, DD_ENGRAMS * slots * DD_ENGRAM_SCALES, "dsv41 engram scales" },
		{ &s->engram_local_ids, slots * sizeof(int64_t), "dsv41 engram row ids" },
		{ &s->pre_init, rows * DD_STREAMS * sizeof(float), "dsv41 first collapse" } };
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < 5u && status == SPARK_STATUS_OK; i++ )
		status = SparkDeviceStageTensor(st, weights, globals[i].name, globals[i].kind, globals[i].bytes, globals[i].out);
	for ( uint32_t i = 0u; i < DD_LAYERS && status == SPARK_STATUS_OK; i++ ) status = D41BindLayer(s, weights, i);
	if ( status != SPARK_STATUS_OK ) return status;
	for ( uint32_t i = 0u; i < 5u && status == SPARK_STATUS_OK; i++ )
	{
		status = SparkDeviceAllocate(shared[i].buf, SPARK_DEVICE_SPACE_SHARED_COHERENT, shared[i].bytes, shared[i].owner);
		if ( status == SPARK_STATUS_OK ) memset(shared[i].buf->host, 0, (size_t)shared[i].bytes);
	}
	if ( status != SPARK_STATUS_OK )
		return SparkDeviceStageRefuse(st, status, "cannot allocate the engram staging and the first collapse weights");
	for ( uint64_t slot = 0u; slot < slots; slot++ ) ((int64_t *)s->engram_local_ids.host)[slot] = (int64_t)slot;
	for ( uint64_t row = 0u; row < rows; row++ ) ((float *)s->pre_init.host)[row * DD_STREAMS] = 1.0f;
	if ( (s->host_last = (uint32_t *)calloc((size_t)rows, sizeof(uint32_t))) == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( (s->engram_calls = (D41EngramCall *)calloc((size_t)(rows + 1u), sizeof(D41EngramCall))) == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint64_t r = 0u; r <= rows; r++ ) s->engram_calls[r] = (D41EngramCall){ s, (uint32_t)r };
	return SPARK_STATUS_OK;
}

static SparkHcParams D41HcParams(const SparkDeviceFrame *f) {
	return (SparkHcParams){ .rows = f->t.rows, .streams = DD_STREAMS, .width = DD_HIDDEN, .mixes = SPARK_HC_COMB_MIXES,
		.norm_epsilon = DD_EPSILON, .hc_epsilon = SPARK_DSV41_FLASH_MODEL_HC_EPS, .post_magnitude = 2.0f, .iterations = SPARK_DSV41_FLASH_MODEL_HC_SINKHORN_ITERATIONS };
}
static SparkNgramParams D41NgramParams(const D41State *s, const SparkDeviceFrame *f) {
	return (SparkNgramParams){ .rows = f->t.rows, .sequences = f->t.sequences.sequences, .orders = DD_ORDERS, .heads = DD_ENGRAM_HEADS,
		.pad_token = (int32_t)s->engram_pad, .block_token = -1, .block_from = 0u, .history_stride = DD_ORDERS + 1u, .head_dimension = DD_ENGRAM_DIM,
		.commit = f->t.sequences.commit, .table_rows = (uint64_t)f->t.rows * DD_ENGRAM_COLUMNS };
}
static SparkStatus D41Linear(D41State *s, const SparkDeviceFrame *f, SparkTensor x, uint32_t xs, const SparkDeviceWeight *w, SparkTensor y, uint32_t ys, uint32_t in, uint32_t out)
{ return SparkDeviceLinearWeight(&s->base.stage, f->queue, x, xs, w, y, ys, f->t.rows, in, out); }
static SparkStatus D41Norm(D41State *s, const SparkDeviceFrame *f, SparkTensor in, SparkTensor w, SparkTensor out, uint32_t width)
{ const SparkNormParams p = SparkDeviceStageNormParams(f->t.rows, width, DD_EPSILON); return SparkOpsRmsNormResidual(s->base.stage.ops, f->queue, in, 0, w, out, &p); }
static SparkStatus D41Qdq(D41State *s, const SparkDeviceFrame *f, SparkTensor in, SparkTensor out, uint32_t w, uint32_t fmt)
{ const SparkQdqParams p = { .rows = f->t.rows, .width = w, .input_stride = w, .output_stride = w, .format = fmt }; return SparkOpsBlockQdq(s->base.stage.ops, f->queue, in, out, &p); }
static SparkTensor D41SliceRows(SparkTensor t, uint32_t first, uint32_t count, uint64_t row_bytes) { return SparkTensorSlice(t, (uint64_t)first * row_bytes, (uint64_t)count * row_bytes); }
static SparkTensor D41EngramSlice(const SparkDeviceBuffer *b, uint32_t which, uint64_t per_row, uint64_t max_rows, uint32_t rows) { return SparkTensorAt(b, (uint64_t)which * max_rows * per_row, (uint64_t)rows * per_row); }
static SparkTensor D41KeepSlice(const D41State *s, SparkTensor t, uint32_t c) { const uint64_t b = (uint64_t)s->base.stage.verify_rows * DD_HEAD_DIM * sizeof(float); return SparkTensorSlice(t, (uint64_t)c * b, b); }
static SparkStatus D41Tail(D41State *s, const SparkDeviceFrame *f, const SparkHeadRopeParams *base, SparkTensor rows, SparkTensor pos) {
	SparkHeadRopeParams p = *base; const uint64_t off = (uint64_t)base->input_offset * sizeof(uint16_t); p.rows = f->t.rows;
	return SparkOpsHeadRmsNormRope(s->base.stage.ops, f->queue, rows, pos, pos, SparkTensorSlice(rows, off, rows.bytes - off), &p);
}
static SparkStatus D41Store(D41State *s, const SparkDeviceFrame *f, uint32_t kv_layer, SparkTensor rows, SparkTensor pos, uint32_t skip) {
	SparkOpsPaged paged = SparkDeviceStagePaged(&s->base.stage, &f->t, kv_layer);
	const SparkKvParams p = { .rows = f->t.rows, .kv_heads = 1u, .head_dimension = DD_HEAD_DIM, .key_stride = DD_HEAD_DIM, .value_stride = DD_HEAD_DIM,
		.page_slots = paged.page_slots, .pages_per_sequence = paged.pages_per_sequence, .pool_pages = paged.pool_pages, .skip = skip };
	paged.positions = pos; return SparkOpsKvStore(s->base.stage.ops, f->queue, &paged, rows, rows, &p);
}
static SparkStatus D41CheckEngramError(D41State *s) {
	return atomic_exchange_explicit(&s->engram_error, 0u, memory_order_acq_rel) != 0u ?
		SparkDeviceStageRefuse(&s->base.stage, SPARK_STATUS_INTERNAL_ERROR, "an engram hash left its module's table") : SPARK_STATUS_OK;
}

static void D41EngramFetch(void *raw)
{
	const D41EngramCall *call = (const D41EngramCall *)raw;
	D41State *s = call->state;
	const uint32_t rows = call->rows;
	const uint64_t max_rows = s->base.stage.max_rows;
	for ( uint32_t w = 0u; w < DD_ENGRAMS; w++ )
	{
		const int64_t *ids = (const int64_t *)s->engram_ids.host + (uint64_t)w * max_rows * DD_ENGRAM_COLUMNS;
		uint8_t *payload = (uint8_t *)s->engram_payload.host + (uint64_t)w * max_rows * DD_ENGRAM_COLUMNS * DD_ENGRAM_DIM;
		uint8_t *scale = (uint8_t *)s->engram_scale.host + (uint64_t)w * max_rows * DD_ENGRAM_COLUMNS * DD_ENGRAM_SCALES;
		for ( uint64_t slot = 0u; slot < (uint64_t)rows * DD_ENGRAM_COLUMNS; slot++ )
			if ( ids[slot] >= 0 && (uint64_t)ids[slot] < s->engram[w].rows )
			{
				memcpy(payload + slot * DD_ENGRAM_DIM, s->engram[w].payload + (uint64_t)ids[slot] * DD_ENGRAM_DIM, DD_ENGRAM_DIM);
				memcpy(scale + slot * DD_ENGRAM_SCALES, s->engram[w].scale + (uint64_t)ids[slot] * DD_ENGRAM_SCALES, DD_ENGRAM_SCALES);
			}
			else
			{
				memset(payload + slot * DD_ENGRAM_DIM, 0, DD_ENGRAM_DIM);
				memset(scale + slot * DD_ENGRAM_SCALES, 0, DD_ENGRAM_SCALES);
				atomic_store_explicit(&s->engram_error, 1u, memory_order_release);
			}
	}
}

static SparkStatus D41EngramRows(D41State *s, const SparkDeviceFrame *f)
{
	const uint32_t rows = f->t.rows;
	const uint64_t max_rows = s->base.stage.max_rows;
	const SparkNgramParams p = D41NgramParams(s, f);
	const SparkTensor history = SparkDeviceStageRecurrent(&s->base.stage, 1u, 0u);
	SparkStatus status = SPARK_STATUS_OK;
	if ( rows > max_rows ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t w = 0u; w < DD_ENGRAMS && status == SPARK_STATUS_OK; w++ )
		status = SparkOpsNgramHashMapped(s->base.stage.ops, f->queue, f->t.token_ids, s->token_map, f->t.positions, &f->t.sequences, history,
			D41SliceRows(s->multipliers, w, 1u, (DD_ORDERS + 1u) * sizeof(int64_t)), D41SliceRows(s->primes, w, 1u, DD_ENGRAM_COLUMNS * sizeof(int64_t)),
			D41SliceRows(s->offsets, w, 1u, DD_ENGRAM_COLUMNS * sizeof(int64_t)),
			D41EngramSlice(&s->engram_ids, w, DD_ENGRAM_COLUMNS * sizeof(int64_t), max_rows, rows), &p);
	SPARK_TRY(status, SparkDeviceQueueHostCallback(f->queue, D41EngramFetch, &s->engram_calls[rows]));
	return status;
}

static SparkStatus D41Begin(void *raw, const SparkStageRunnerStep *step, void *queue, void *raw_frame)
{
	D41State *s = (D41State *)raw;
	SparkDeviceFrame *f = (SparkDeviceFrame *)raw_frame;
	SparkStatus status = D41CheckEngramError(s);
	SPARK_TRY(status, SparkDeviceStageBeginFrame(&s->base.stage, step, queue, f));
	for ( uint32_t r = 0u; status == SPARK_STATUS_OK && r < f->t.rows; r++ )
		s->host_last[r] = f->t.host_positions[r] >= 1u ? (f->t.host_positions[r] + 1u) / 2u - 1u : SPARK_KV_SKIP;
	if ( status == SPARK_STATUS_OK && f->t.token_ids.bytes == 0u )
		status = SparkDeviceStageRefuse(&s->base.stage, SPARK_STATUS_INVALID_ARGUMENT, "the engram hash needs the step's token ids");
	if ( status != SPARK_STATUS_OK ) return status;
	status = SparkDeviceStageHyperExpand(&s->base.stage, f->queue, f->t.hidden, s->streams, f->t.rows, DD_STREAMS, DD_HIDDEN);
	SPARK_TRY(status, SparkDeviceCopy(f->queue, s->pre.range, SparkTensorAt(&s->pre_init, 0u, 0u).range, (uint64_t)f->t.rows * DD_STREAMS * sizeof(float)));
	for ( uint32_t ratio = 1u; status == SPARK_STATUS_OK && ratio <= 2u; ratio++ )
	{
		const uint32_t slot = D41RatioSlot(ratio);
		const SparkCompressParams p = { .rows = f->t.rows, .ratio = ratio };
		status = SparkOpsCompressedPositions(s->base.stage.ops, f->queue, f->t.positions, s->store[slot], s->rope[slot], s->last[slot], &p);
	}
	SPARK_TRY(status, D41EngramRows(s, f));
	return status;
}

static SparkStatus D41LayerRows(void *raw, void *raw_frame, uint32_t index) { (void)raw; (void)raw_frame; (void)index; return SPARK_STATUS_OK; }
static uint32_t D41HasRows(const void *raw_frame) { return ((const SparkDeviceFrame *)raw_frame)->t.rows != 0u ? 1u : 0u; }
static SparkStatus D41Tap(void *raw, void *raw_frame, uint32_t index) { (void)raw; (void)raw_frame; (void)index; return SPARK_STATUS_OK; }
static void D41LayerEnd(void *raw, void *raw_frame, uint32_t index, SparkStatus status)
{ (void)raw_frame; if ( status != SPARK_STATUS_OK ) fprintf(stderr, "%s: layer %u failed status=%d\n", ((D41State *)raw)->base.shape.tag, index, (int)status); }

static SparkStatus D41Engram(void *raw, void *raw_frame, uint32_t which)
{
	D41State *s = (D41State *)raw; const SparkDeviceFrame *f = (const SparkDeviceFrame *)raw_frame;
	const D41Variant *v = s->v; const D41Layer *l = &s->layers[D41EngramLayer(which)];
	const uint32_t rows = f->t.rows; const uint64_t max_rows = s->base.stage.max_rows;
	const SparkNgramParams p = D41NgramParams(s, f);
	const SparkGateParams gate = { .rows = rows, .streams = DD_STREAMS, .width = DD_HIDDEN, .epsilon = DD_EPSILON, .floor = 1e-6f };
	SparkTensor kv = s->engram_local;
	SparkStatus status = D41CheckEngramError(s);
	SPARK_TRY(status, SparkOpsNgramGatherE8m0(s->base.stage.ops, f->queue, SparkTensorAt(&s->engram_local_ids, 0u, p.table_rows * sizeof(int64_t)),
		D41EngramSlice(&s->engram_payload, which, DD_ENGRAM_COLUMNS * DD_ENGRAM_DIM, max_rows, rows),
		D41EngramSlice(&s->engram_scale, which, DD_ENGRAM_COLUMNS * DD_ENGRAM_SCALES, max_rows, rows), s->engram_embed, &p));
	SPARK_TRY(status, D41Qdq(s, f, s->engram_embed, s->engram_embed, DD_ENGRAM_EMBED, SPARK_QDQ_FP8));
	SPARK_TRY(status, D41Linear(s, f, s->engram_embed, DD_ENGRAM_EMBED, &l->engram_kv, s->engram_local, v->engram_kv_local, DD_ENGRAM_EMBED, v->engram_kv_local));
	if ( status == SPARK_STATUS_OK && v->tp_degree > 1u )
		status = SparkDeviceStageGatherRows(&s->base.stage, f->queue, s->engram_local, s->engram_lanes, kv = s->engram_gathered, rows, v->engram_kv_local);
	SPARK_TRY(status, SparkOpsStreamKeyGate(s->base.stage.ops, f->queue, s->streams, kv, l->engram_query, l->engram_key, &gate));
	return status;
}

static SparkStatus D41HyperMix(void *raw, void *raw_frame, uint32_t i, D41Part part)
{
	D41State *s = (D41State *)raw; const SparkDeviceFrame *f = (const SparkDeviceFrame *)raw_frame;
	const SparkDeviceHyper *h = &s->layers[i].hyper[part]; const SparkHcParams p = D41HcParams(f);
	return SparkOpsHcSiteLagged(s->base.stage.ops, f->queue, s->streams, h->fn, h->base, h->scale, s->pre, s->post, s->comb, s->mixed, &p);
}

static SparkStatus D41CollapseNorm(void *raw, void *raw_frame, uint32_t i, D41Part part)
{
	D41State *s = (D41State *)raw; const SparkDeviceFrame *f = (const SparkDeviceFrame *)raw_frame;
	SparkStatus status = D41Norm(s, f, s->mixed, s->layers[i].norm[part], s->normed, DD_HIDDEN);
	SPARK_TRY(status, D41Qdq(s, f, s->normed, s->quantized, DD_HIDDEN, SPARK_QDQ_FP8));
	return status;
}

static SparkStatus D41IndexCache(D41State *s, uint32_t cache, const SparkIndexerShape *shape, SparkIndexerCache *out)
{
	*out = SparkDeviceStageIndexCache(&s->base.stage, cache);
	return (out->pool.bytes == 0u || SparkIndexerCacheBytes(shape, out->pool_pages, out->page_slots) > out->pool.bytes) ?
		SparkDeviceStageRefuse(&s->base.stage, SPARK_STATUS_INVALID_ARGUMENT, "the index-key pool is not attached or does not hold a cache's pages") :
		SPARK_STATUS_OK;
}

static SparkStatus D41Compress(D41State *s, const SparkDeviceFrame *f, uint32_t i) {
	const D41Layer *l = &s->layers[i];
	const uint32_t ratio = D41Ratio(i), cache_id = D41CacheIndex(i), slot = D41RatioSlot(ratio), keep = ratio == 2u && f->t.sequences.commit == 0u;
	const SparkTensor ckv = keep ? D41KeepSlice(s, s->keep_kv, cache_id) : s->compressed_kv, csc = keep ? D41KeepSlice(s, s->keep_score, cache_id) : s->compressed_score;
	const SparkCompressParams p = { .rows = f->t.rows, .sequences = f->t.sequences.sequences, .width = DD_HEAD_DIM, .ratio = ratio, .state_stride = 2u * DD_HEAD_DIM, .commit = f->t.sequences.commit };
	const SparkIndexerShape shape = D41IndexShape(ratio);
	SparkIndexerCache cache;
	SparkStatus status = SparkDeviceStageLinearF32(&s->base.stage, f->queue, s->normed, l->c_kv, ckv, f->t.rows, DD_HIDDEN, DD_HEAD_DIM);
	if ( status == SPARK_STATUS_OK && ratio == 2u ) status = SparkDeviceStageLinearF32(&s->base.stage, f->queue, s->normed, l->c_gate, csc, f->t.rows, DD_HIDDEN, DD_HEAD_DIM);
	SPARK_TRY(status, SparkOpsKvCompress(s->base.stage.ops, f->queue, ckv, csc, ratio == 2u ? SparkDeviceStageRecurrent(&s->base.stage, 0u, cache_id) : ckv, &f->t.sequences, f->t.positions, s->pooled, &p));
	SPARK_TRY(status, D41Norm(s, f, s->pooled, l->c_norm, s->latent, DD_HEAD_DIM));
	SPARK_TRY(status, SparkDeviceLinear(&s->base.stage, f->queue, s->latent, DD_HEAD_DIM, l->idx_k, s->index_key, DD_INDEX_DIM, f->t.rows, DD_HEAD_DIM, DD_INDEX_DIM));
	SPARK_TRY(status, D41Norm(s, f, s->index_key, l->idx_k_norm, s->index_key, DD_INDEX_DIM));
	SPARK_TRY(status, D41Tail(s, f, &s->index_key_rope, s->index_key, s->rope[slot]));
	SPARK_TRY(status, D41Qdq(s, f, s->index_key, s->index_key, DD_INDEX_DIM, SPARK_QDQ_FP4_POW2));
	SPARK_TRY(status, D41IndexCache(s, cache_id, &shape, &cache));
	SPARK_TRY(status, SparkIndexerStoreKeys(s->base.stage.ops, f->queue, &cache, s->index_key, 0, 0, 0, f->t.sequence_of_row, s->rope[slot], s->store[slot], &shape, f->t.rows));
	SPARK_TRY(status, D41Tail(s, f, &s->key_rope[1], s->latent, s->rope[slot]));
	SPARK_TRY(status, D41Qdq(s, f, s->latent, s->latent, DD_HEAD_DIM, SPARK_QDQ_FP4));
	SPARK_TRY(status, D41Store(s, f, DD_LAYERS + cache_id, s->latent, s->store[slot], 1u));
	return status;
}

static uint32_t D41Longest(const SparkDeviceFrame *f, uint32_t ratio)
{
	uint32_t best = 0u;
	for ( uint32_t r = 0u; ratio != 0u && r < f->t.rows; r++ )
		if ( (f->t.host_positions[r] + 1u) / ratio > best ) best = (f->t.host_positions[r] + 1u) / ratio;
	return best;
}

static SparkStatus D41Select(D41State *s, const SparkDeviceFrame *f, uint32_t i)
{
	const D41Layer *l = &s->layers[i];
	const uint32_t ratio = D41Ratio(i), rows = f->t.rows;
	const uint32_t candidates = D41Longest(f, D41Ratio(DD_CANDIDATE_SOURCE)) > DD_CANDIDATE_KEYS && i >= DD_CANDIDATE_SOURCE ? 1u : 0u;
	const SparkIndexerShape shape = D41IndexShape(ratio);
	SparkIndexerCache cache;
	SparkDeviceOps *ops = s->base.stage.ops;
	SparkStatus status = D41Linear(s, f, s->q_normed, DD_Q_LORA, &l->idx_q_b, s->index_query, DD_INDEX_WIDTH, DD_Q_LORA, DD_INDEX_WIDTH);
	SPARK_TRY(status, D41Tail(s, f, &s->index_query_rope, s->index_query, f->t.positions));
	SPARK_TRY(status, D41Qdq(s, f, s->index_query, s->index_query, DD_INDEX_WIDTH, SPARK_QDQ_FP4_POW2));
	SPARK_TRY(status, SparkDeviceStageLinearEx(&s->base.stage, f->queue, s->normed, l->idx_weights, s->index_weights, rows, DD_HIDDEN, DD_INDEX_HEADS, 0u));
	SPARK_TRY(status, SparkOpsScaleRows(ops, f->queue, s->index_weights, (uint64_t)rows * DD_INDEX_HEADS,
		(float)(pow((double)DD_INDEX_DIM, -0.5) * pow((double)DD_INDEX_HEADS, -0.5))));
	SPARK_TRY(status, D41IndexCache(s, D41CacheIndex(i), &shape, &cache));
	if ( status != SPARK_STATUS_OK ) return status;
	const uint32_t stride = SparkIndexerScoreStride(D41Longest(f, ratio)), blocks = SparkIndexerBlockStride(stride, DD_CANDIDATE_BLOCK);
	const uint64_t sf = stride == 0u ? 0u : s->index_scores.bytes / ((uint64_t)stride * sizeof(float));
	const uint64_t bf = blocks == 0u ? 0u : s->candidate_blocks.bytes / ((uint64_t)blocks * sizeof(float)), fit = sf < bf ? sf : bf;
	if ( fit == 0u ) return SparkDeviceStageRefuse(&s->base.stage, SPARK_STATUS_CAPACITY_EXCEEDED, "the index score buffer cannot hold one row's compressed keys");
	for ( uint32_t first = 0u; status == SPARK_STATUS_OK && first < rows; )
	{
		const uint32_t n = (uint64_t)(rows - first) < fit ? rows - first : (uint32_t)fit;
		const SparkTensor pos = D41SliceRows(f->t.positions, first, n, sizeof(uint32_t));
		const SparkTensor scores = SparkTensorSlice(s->index_scores, 0u, SparkIndexerScoreBytes(n, stride));
		const SparkTensor chosen = SparkTensorSlice(s->candidates, SparkIndexerSelectedBytes(first, DD_CANDIDATE_BLOCKS),
			SparkIndexerSelectedBytes(n, DD_CANDIDATE_BLOCKS));
		status = SparkIndexerScore(ops, f->queue, &cache, D41SliceRows(s->index_query, first, n, DD_INDEX_WIDTH * sizeof(uint16_t)),
			D41SliceRows(s->index_weights, first, n, DD_INDEX_HEADS * sizeof(uint16_t)), D41SliceRows(f->t.sequence_of_row, first, n, sizeof(uint32_t)),
			pos, scores, &shape, n, stride);
		if ( status == SPARK_STATUS_OK && candidates != 0u && i == DD_CANDIDATE_SOURCE )
			status = SparkIndexerCandidateBlocks(ops, f->queue, scores, pos, SparkTensorSlice(s->candidate_blocks, 0u, (uint64_t)n * blocks * sizeof(float)),
				chosen, &shape, n, stride, DD_CANDIDATE_BLOCK, blocks, DD_CANDIDATE_BLOCKS);
		else if ( status == SPARK_STATUS_OK && candidates != 0u )
			status = SparkIndexerApplyCandidates(ops, f->queue, scores, pos, chosen, &shape, n, stride, DD_CANDIDATE_BLOCK, DD_CANDIDATE_BLOCKS);
		SPARK_TRY(status, SparkIndexerTopk(ops, f->queue, scores, SparkTensorSlice(s->selected, SparkIndexerSelectedBytes(first, DD_DENSE_KEYS),
			SparkIndexerSelectedBytes(n, DD_DENSE_KEYS)), n, stride, DD_DENSE_KEYS));
		first += n;
	}
	return status;
}

static SparkStatus D41Attend(D41State *s, const SparkDeviceFrame *f, uint32_t i)
{
	const D41Variant *v = s->v; const D41Layer *l = &s->layers[i];
	const uint32_t ratio = D41Ratio(i), rows = f->t.rows;
	SparkOpsPaged paged = SparkDeviceStagePaged(&s->base.stage, &f->t, i);
	const SparkAttentionParams base = { .rows = rows, .heads = v->heads, .kv_heads = 1u, .head_dimension = DD_HEAD_DIM,
		.page_slots = paged.page_slots, .pages_per_sequence = paged.pages_per_sequence, .pool_pages = paged.pool_pages,
		.query_stride = v->query_width, .output_stride = v->query_width, .scale = 1.0f / sqrtf((float)DD_HEAD_DIM),
		.row_exact = s->base.stage.step_exact, .has_sinks = 1u, .window = SPARK_DSV41_FLASH_MODEL_SLIDING_WINDOW };
	if ( ratio == 0u )
		return SparkOpsAttention(s->base.stage.ops, f->queue, &paged, s->query, s->query, &l->sinks, s->records, s->attended,
			&base, f->t.host_positions, f->t.host_sequence_of_row);
	SparkOpsPaged extra = SparkDeviceStagePaged(&s->base.stage, &f->t, DD_LAYERS + D41CacheIndex(i));
	extra.positions = s->last[D41RatioSlot(ratio)];
	if ( D41Longest(f, ratio) <= DD_DENSE_KEYS )
		return SparkOpsAttentionExtra(s->base.stage.ops, f->queue, &paged, &extra, s->query, &l->sinks, s->records, s->attended, &base,
			f->t.host_positions, ratio == 2u ? s->host_last : f->t.host_positions);
	const uint64_t qrow = (uint64_t)v->query_width * sizeof(uint16_t), srow = SparkIndexerSelectedBytes(1u, DD_DENSE_KEYS);
	const uint64_t per_row = SparkIndexerAttentionExtraScratchBytes(1u, v->heads, D41Longest(f, 1u), base.window, DD_DENSE_KEYS);
	const uint64_t fit = per_row == 0u ? 0u : s->records.bytes / per_row;
	if ( fit == 0u )
		return SparkDeviceStageRefuse(&s->base.stage, SPARK_STATUS_CAPACITY_EXCEEDED,
			"the attention records cannot hold one row's window partitions and its selected compressed keys");
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t first = 0u; status == SPARK_STATUS_OK && first < rows; )
	{
		const uint32_t n = (uint64_t)(rows - first) < fit ? rows - first : (uint32_t)fit;
		SparkOpsPaged win = paged, comp = extra;
		SparkAttentionParams p = base;
		win.sequence_of_row = comp.sequence_of_row = D41SliceRows(f->t.sequence_of_row, first, n, sizeof(uint32_t));
		win.positions = win.slots = D41SliceRows(f->t.positions, first, n, sizeof(uint32_t));
		comp.positions = D41SliceRows(extra.positions, first, n, sizeof(uint32_t));
		p.rows = n;
		status = SparkIndexerAttentionExtra(s->base.stage.ops, f->queue, &win, &comp, D41SliceRows(s->query, first, n, qrow), &l->sinks,
			D41SliceRows(s->selected, first, n, srow), DD_DENSE_KEYS, s->records, D41SliceRows(s->attended, first, n, qrow), &p, f->t.host_positions + first);
		first += n;
	}
	return status;
}

static SparkStatus D41Attention(void *raw, void *raw_frame, uint32_t i)
{
	D41State *s = (D41State *)raw; const SparkDeviceFrame *f = (const SparkDeviceFrame *)raw_frame;
	const D41Variant *v = s->v; const D41Layer *l = &s->layers[i];
	const uint32_t table = D41Ratio(i) > 0u ? 1u : 0u;
	SparkStatus status = D41Linear(s, f, s->quantized, DD_HIDDEN, &l->q_a, s->q_latent, DD_Q_LORA, DD_HIDDEN, DD_Q_LORA);
	SPARK_TRY(status, D41Norm(s, f, s->q_latent, l->q_norm, s->q_normed, DD_Q_LORA));
	SPARK_TRY(status, D41Qdq(s, f, s->q_normed, s->q_normed, DD_Q_LORA, SPARK_QDQ_FP8));
	SPARK_TRY(status, D41Linear(s, f, s->q_normed, DD_Q_LORA, &l->q_b, s->query, v->query_width, DD_Q_LORA, v->query_width));
	SPARK_TRY(status, D41Tail(s, f, &s->query_rope[table], s->query, f->t.positions));
	SPARK_TRY(status, D41Linear(s, f, s->quantized, DD_HIDDEN, &l->kv, s->kv, DD_HEAD_DIM, DD_HIDDEN, DD_HEAD_DIM));
	SPARK_TRY(status, D41Norm(s, f, s->kv, l->kv_norm, s->kv, DD_HEAD_DIM));
	SPARK_TRY(status, D41Tail(s, f, &s->key_rope[table], s->kv, f->t.positions));
	SPARK_TRY(status, D41Qdq(s, f, s->kv, s->kv, DD_HEAD_DIM, SPARK_QDQ_FP8));
	SPARK_TRY(status, D41Store(s, f, i, s->kv, f->t.positions, 0u));
	if ( status == SPARK_STATUS_OK && D41KvSource(i) != 0u ) status = D41Compress(s, f, i);
	if ( status == SPARK_STATUS_OK && D41IndexSource(i) != 0u && D41Longest(f, D41Ratio(i)) > DD_DENSE_KEYS ) status = D41Select(s, f, i);
	SPARK_TRY(status, D41Attend(s, f, i));
	SPARK_TRY(status, D41Tail(s, f, &s->output_rope[table], s->attended, f->t.positions));
	SPARK_TRY(status, D41Qdq(s, f, s->attended, s->attended, v->query_width, SPARK_QDQ_FP8));
	for ( uint32_t g = 0u; g < v->groups && status == SPARK_STATUS_OK; g++ )
	{
		SparkDeviceWeight part = l->o_a;
		const uint64_t vals = (uint64_t)DD_O_LORA * DD_GROUP_INPUT, scales = vals / SPARK_MXFP8_GROUP;
		part.values = SparkTensorSlice(l->o_a.values, g * vals, vals);
		part.scale = SparkTensorSlice(l->o_a.scale, g * scales, scales);
		status = D41Linear(s, f, SparkTensorSlice(s->attended, (uint64_t)g * DD_GROUP_INPUT * sizeof(uint16_t),
			s->attended.bytes - (uint64_t)g * DD_GROUP_INPUT * sizeof(uint16_t)), v->query_width, &part,
			SparkTensorSlice(s->wo_a_out, (uint64_t)g * DD_O_LORA * sizeof(uint16_t), s->wo_a_out.bytes - (uint64_t)g * DD_O_LORA * sizeof(uint16_t)),
			v->output_width, DD_GROUP_INPUT, DD_O_LORA);
	}
	SPARK_TRY(status, D41Qdq(s, f, s->wo_a_out, s->wo_a_out, v->output_width, SPARK_QDQ_FP8));
	SPARK_TRY(status, D41Linear(s, f, s->wo_a_out, v->output_width, &l->o_b, s->partial, DD_HIDDEN, v->output_width, DD_HIDDEN));
	return status;
}

static SparkStatus D41AttentionReduce(void *raw, void *raw_frame, uint32_t i)
{ D41State *s = (D41State *)raw; const SparkDeviceFrame *f = (const SparkDeviceFrame *)raw_frame; (void)i; return SparkDeviceStageAllReduce(&s->base.stage, f->queue, s->partial, f->t.rows); }
static SparkStatus D41HyperPost(void *raw, void *raw_frame, D41Part part)
{ D41State *s = (D41State *)raw; const SparkDeviceFrame *f = (const SparkDeviceFrame *)raw_frame; const SparkHcParams p = D41HcParams(f); (void)part; return SparkOpsHcPostCombF32(s->base.stage.ops, f->queue, s->streams, s->post, s->comb, s->partial, &p); }
static SparkStatus D41Finish(void *raw, void *raw_frame, uint32_t i)
{ D41State *s = (D41State *)raw; const SparkDeviceFrame *f = (const SparkDeviceFrame *)raw_frame; SparkDeviceStageLayerDone(&s->base.stage, i); return SparkDeviceStageDumpRows(&s->base.stage, f->queue, &f->t, s->streams, DD_RESIDUAL, i); }

static SparkStatus D41Moe(void *raw, void *raw_frame, uint32_t i)
{
	D41State *s = (D41State *)raw; const SparkDeviceFrame *f = (const SparkDeviceFrame *)raw_frame;
	const D41Variant *v = s->v; const D41Layer *l = &s->layers[i];
	const uint32_t rows = f->t.rows, shared = v->shared_rows;
	const SparkDeviceRoutedFfnShape ffn = { v->local_experts, DD_TOP_K, DD_MOE_INTER, SPARK_GATED_SILU_GATE_LIMIT, 1u,
		SPARK_DSV41_FLASH_MODEL_SWIGLU_LIMIT, 0.0f, 0u };
	const SparkSiluMulParams gated = { .rows = rows, .dimension = shared, .input_stride = 2u * shared, .output_stride = shared,
		.limit = SPARK_DSV41_FLASH_MODEL_SWIGLU_LIMIT };
	SparkRouteParams route;
	SparkStatus status = SparkDeviceStageRouteSigmoid(&s->base.stage, f->queue, s->normed, l->router, l->router_bias, s->router_logits, &s->experts,
		rows, DD_HIDDEN, DD_EXPERTS, v->local_experts, DD_TOP_K, v->tp_degree, SPARK_DSV41_FLASH_MODEL_MOE_ROUTED_SCALING_FACTOR, 1u, 0u, 0u,
		SPARK_ROUTE_SCORE_SQRT_SOFTPLUS, DD_HIDDEN, &route);
	SPARK_TRY(status, SparkDeviceRoutedFfnQdq(&s->base.stage, f->queue, &ffn, rows, &l->gate, &l->up, &l->down, &s->experts, s->quantized));
	SPARK_TRY(status, D41Linear(s, f, s->quantized, DD_HIDDEN, &l->shared_gate_up, s->ffn.gate_up, 2u * shared, DD_HIDDEN, 2u * shared));
	SPARK_TRY(status, SparkOpsGatedMul(s->base.stage.ops, f->queue, s->ffn.gate_up, s->ffn.act, &gated, SPARK_GATED_SILU_GATE_LIMIT));
	SPARK_TRY(status, D41Qdq(s, f, s->ffn.act, s->ffn.act, shared, SPARK_QDQ_FP8));
	SPARK_TRY(status, D41Linear(s, f, s->ffn.act, shared, &l->shared_down, s->shared_out, DD_HIDDEN, shared, DD_HIDDEN));
	SPARK_TRY(status, SparkOpsRouteCombineShared(s->base.stage.ops, f->queue, s->experts.out, s->shared_out, s->partial, &route));
	SPARK_TRY(status, SparkDeviceStageAllReduce(&s->base.stage, f->queue, s->partial, rows));
	return status;
}

static SparkStatus D41End(void *raw, void *raw_frame, SparkStatus status) {
	D41State *s = (D41State *)raw; const SparkDeviceFrame *f = (const SparkDeviceFrame *)raw_frame;
	if ( status != SPARK_STATUS_OK ) return status;
	const SparkHcParams p = D41HcParams(f); const SparkNgramParams h = D41NgramParams(s, f);
	status = SparkOpsHcCollapse(s->base.stage.ops, f->queue, s->streams, s->pre, s->mixed, &p);
	SPARK_TRY(status, D41Norm(s, f, s->mixed, s->final_norm, f->t.hidden, DD_HIDDEN));
	SPARK_TRY(status, SparkOpsNgramHistoryMapped(s->base.stage.ops, f->queue, f->t.token_ids, 0, s->token_map, &f->t.sequences, SparkDeviceStageRecurrent(&s->base.stage, 1u, 0u), &h));
	SPARK_TRY(status, D41CheckEngramError(s));
	return status;
}

static SparkStatus D41KeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *queue) {
	D41State *s = (D41State *)model; SparkDeviceStage *st = &s->base.stage;
	SparkDeviceStepTensors frame; SparkDeviceKeepTensors keep;
	SparkStatus status = SparkDeviceStageStepTables(st, step, &frame);
	SPARK_TRY(status, SparkDeviceStageKeepTables(st, step, kept, &keep));
	if ( status != SPARK_STATUS_OK || keep.rows == 0u ) return status;
	const SparkCompressParams cp = { .rows = keep.rows, .sequences = keep.sequences.sequences, .width = DD_HEAD_DIM, .ratio = 2u, .state_stride = 2u * DD_HEAD_DIM, .commit = 1u };
	const SparkNgramParams np = { .rows = keep.rows, .sequences = keep.sequences.sequences, .orders = DD_ORDERS, .heads = DD_ENGRAM_HEADS,
		.pad_token = (int32_t)s->engram_pad, .block_token = -1, .history_stride = DD_ORDERS + 1u, .head_dimension = DD_ENGRAM_DIM, .commit = 1u };
	for ( uint32_t c = 0u; c < DD_CACHES - 1u && status == SPARK_STATUS_OK; c++ )
		status = SparkOpsKvCompressSave(st->ops, queue, D41KeepSlice(s, s->keep_kv, c), D41KeepSlice(s, s->keep_score, c), SparkDeviceStageRecurrent(st, 0u, c), &keep.sequences, frame.positions, &keep.kept_rows, &cp);
	SPARK_TRY(status, SparkOpsNgramHistoryMapped(st->ops, queue, frame.token_ids, &keep.kept_rows, s->token_map, &keep.sequences, SparkDeviceStageRecurrent(st, 1u, 0u), &np));
	return status;
}

static const D41ScheduleOps d41_schedule = { 0u, D41Begin, 0, 0, D41LayerRows, D41HasRows, D41Engram, D41HyperMix, D41CollapseNorm,
	D41Attention, D41AttentionReduce, D41HyperPost, D41Moe, D41Tap, D41Finish, D41LayerEnd, D41End };
static SparkStatus D41Step(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue) { SparkDeviceFrame f; return D41ScheduleRun(&d41_schedule, model, step, queue, &f); }
static const SparkDeviceStageSpec d41_spec = { sizeof(D41State), 0u, D41PreInit, D41Shapes, D41Configure, D41RecurrentPools, D41ScratchSlices, D41AfterReserve, D41BindWeights, 0, 0 };
static SparkStatus D41BindDevice(void *model, const SparkStageRunnerDeviceWeights *w, SparkStageRunnerModelGeometry *g) { return SparkDeviceStageModelBindDevice(&d41_spec, model, w, g); }
#define DD_VARIANT(tp) { (tp), SPARK_DSV41_FLASH_MODEL_ATTENTION_HEAD_COUNT / (tp), (SPARK_DSV41_FLASH_MODEL_ATTENTION_HEAD_COUNT / (tp)) * DD_HEAD_DIM, \
	SPARK_DSV41_FLASH_MODEL_OUTPUT_GROUP_COUNT / (tp), (SPARK_DSV41_FLASH_MODEL_OUTPUT_GROUP_COUNT / (tp)) * DD_O_LORA, DD_EXPERTS / (tp), DD_MOE_INTER / (tp), DD_ENGRAM_KV / (tp) }
static const D41Variant d41_variants[4] = { DD_VARIANT(1u), DD_VARIANT(2u), DD_VARIANT(4u), DD_VARIANT(8u) };
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkDsv41FlashDeviceStageModelAt, D41, flash, DD_TAG, "deepseek-v4.1-flash", &d41_spec, d41_variants, D41Close, D41Step, D41KeepRows, D41BindDevice)
