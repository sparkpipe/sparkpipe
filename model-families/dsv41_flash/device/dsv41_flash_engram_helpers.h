#pragma once

#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "inference/runner/device_indexer.h"
#include "sparkpipe/spark_device_stage_common.h"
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

typedef struct D41Variant
{
	uint32_t tp_degree, heads;
	uint32_t query_width, groups;
	uint32_t output_width, local_experts;
	uint32_t shared_rows, engram_kv_local;
} D41Variant;

typedef struct D41EngramTable
{
	const uint8_t *payload;
	const uint8_t *scale;
	uint64_t rows;
} D41EngramTable;

typedef struct D41EngramCall
{
	struct D41State *state;
	uint32_t rows;
} D41EngramCall;

typedef struct D41Layer
{
	SparkDeviceHyper hyper[2];
	SparkTensor norm[2], q_norm;
	SparkTensor kv_norm, sinks;
	SparkTensor c_kv, c_gate;
	SparkTensor c_norm, idx_k;
	SparkTensor idx_k_norm, idx_weights;
	SparkTensor router, router_bias;
	SparkTensor engram_query, engram_key;
	SparkDeviceWeight q_a, q_b;
	SparkDeviceWeight kv, o_a;
	SparkDeviceWeight o_b, idx_q_b;
	SparkDeviceWeight shared_gate_up, shared_down, engram_kv;
	SparkDeviceExpertMatrix gate, up, down;
} D41Layer;

typedef struct D41State
{
	SparkDeviceStageBase base;
	const D41Variant *v;
	D41Layer layers[DD_LAYERS];
	SparkTensor final_norm, token_map;
	SparkTensor multipliers, primes, offsets;
	SparkHeadRopeParams query_rope[2];
	SparkHeadRopeParams key_rope[2];
	SparkHeadRopeParams output_rope[2];
	SparkHeadRopeParams index_query_rope;
	SparkHeadRopeParams index_key_rope;
	SparkTensor streams, pre;
	SparkTensor post, comb;
	SparkTensor mixed, normed;
	SparkTensor quantized, partial;
	SparkTensor shared_out, router_logits;
	SparkTensor q_latent, q_normed;
	SparkTensor query, kv;
	SparkTensor attended, records;
	SparkTensor wo_a_out, compressed_kv;
	SparkTensor compressed_score, pooled;
	SparkTensor latent, index_key;
	SparkTensor index_query, index_weights;
	SparkTensor index_scores, selected;
	SparkTensor candidate_blocks, candidates;
	SparkTensor store[2], rope[2];
	SparkTensor last[2], keep_kv;
	SparkTensor keep_score, engram_embed;
	SparkTensor engram_local, engram_lanes, engram_gathered;
	SparkDeviceFfnScratch ffn;
	SparkDeviceExpertsScratch experts;
	SparkDeviceBuffer engram_ids, engram_payload;
	SparkDeviceBuffer engram_scale, engram_local_ids;
	SparkDeviceBuffer pre_init, engram_fault;
	uint32_t *host_last;
	uint32_t engram_pad, engram_rows[DD_ENGRAMS], engram_open;
	D41EngramCall *engram_calls;
	_Atomic uint32_t engram_error;
	D41EngramTable engram[DD_ENGRAMS];
	SparkNamedPack engram_pack;
	int32_t engram_fd;
	void *engram_map;
	uint64_t engram_bytes;
} D41State;

static inline uint32_t D41RatioSlot(uint32_t ratio)
{
	return ratio == 2u ? 0u : 1u;
}

static inline uint32_t D41EngramLayer(uint32_t which)
{
	return which == 0u
		? SPARK_DSV41_FLASH_MODEL_ENGRAM_LAYER_0
		: SPARK_DSV41_FLASH_MODEL_ENGRAM_LAYER_1;
}

static inline SparkIndexerShape D41IndexShape(uint32_t ratio)
{
	return (SparkIndexerShape){
		.heads = DD_INDEX_HEADS,
		.head_dimension = DD_INDEX_DIM,
		.key_norm = SPARK_INDEXER_NORM_NONE,
		.key_norm_epsilon = DD_EPSILON,
		.score_scale = 1.0f,
		.topk = DD_DENSE_KEYS,
		.key_ratio = ratio,
		.query_stride = DD_INDEX_WIDTH,
		.weight_stride = DD_INDEX_HEADS,
		.heads_in_order = 1u,
		.round_bf16 = 1u,
		.key_stride = DD_INDEX_DIM
	};
}

static inline SparkHeadRopeParams D41TailRope(
	uint32_t heads,
	uint32_t width,
	const float *table,
	float sign)
{
	const SdsTailRopeSpec spec = { heads, width, DD_ROPE, table, sign };
	return SdsTailRope(&spec);
}

static inline SparkStatus D41BuildEngramPath(
	SparkDeviceStage *st,
	const char *rank_path,
	char *path,
	size_t cap)
{
	const char *slash = strrchr(rank_path, '/');
	const char *suffix = "dsv41_flash.engram.pack";
	size_t prefix_len = slash ? (size_t)(slash - rank_path) + 1u : 0u;
	size_t suffix_len = strlen(suffix);
	if ( prefix_len + suffix_len >= cap )
	{
		return SparkDeviceStageRefuse(
			st, SPARK_STATUS_INVALID_ARGUMENT, "the engram table path is too long");
	}
	if ( prefix_len )
		memcpy(path, rank_path, prefix_len);

	memcpy(path + prefix_len, suffix, suffix_len + 1u);
	return SPARK_STATUS_OK;
}

static inline uint32_t D41PackSpanOk(const D41State *s, const SparkNamedPackEntry *e, uint64_t want)
{
	if ( want == 0u || e->bytes != want || s->engram_pack.payload_base > s->engram_bytes )
		return 0u;
	uint64_t avail = s->engram_bytes - s->engram_pack.payload_base;
	return e->payload_offset <= avail && want <= avail - e->payload_offset ? 1u : 0u;
}

static inline SparkStatus D41VerifyEngramEntry(D41State *s, uint32_t w, uint32_t table_rows)
{
	SparkDeviceStage *st = &s->base.stage;
	SparkNamedPackEntry payload, scale;
	char name[64];
	snprintf(name, sizeof(name), "engram.%u.payload", w);
	if ( s->engram_map == 0 || SparkNamedPackEntryLoad(&s->engram_pack, name, &payload)
			|| strcmp(payload.kind, "fp8") || !D41PackSpanOk(s, &payload, (uint64_t)table_rows * DD_ENGRAM_DIM) )
		return SparkDeviceStageRefuse(st, SPARK_STATUS_SCHEMA_ERROR, "an engram table lacks its fp8 rows");
	snprintf(name, sizeof(name), "engram.%u.scale", w);
	if ( SparkNamedPackEntryLoad(&s->engram_pack, name, &scale)
			|| strcmp(scale.kind, "e8m0") || !D41PackSpanOk(s, &scale, (uint64_t)table_rows * DD_ENGRAM_SCALES) )
		return SparkDeviceStageRefuse(st, SPARK_STATUS_SCHEMA_ERROR, "an engram table lacks its e8m0 scales");
	const uint8_t *base_ptr = (const uint8_t *)s->engram_map + s->engram_pack.payload_base;
	s->engram[w] = (D41EngramTable){ base_ptr + payload.payload_offset, base_ptr + scale.payload_offset, table_rows };
	return SPARK_STATUS_OK;
}

static inline SparkStatus D41MapEngramFile(D41State *s, const char *path)
{
	SparkDeviceStage *st = &s->base.stage;
	s->engram_fd = open(path, O_RDONLY);
	struct stat sb;
	if ( s->engram_fd < 0 || s->engram_bytes == 0u || fstat(s->engram_fd, &sb) )
		return SparkDeviceStageRefuse(st, SPARK_STATUS_IO_ERROR, "cannot read the engram tables");
	if ( sb.st_size < 0 || (uint64_t)sb.st_size < s->engram_bytes )
		return SparkDeviceStageRefuse(st, SPARK_STATUS_IO_ERROR, "the engram tables are truncated");
	s->engram_map = mmap(0, (size_t)s->engram_bytes, PROT_READ, MAP_SHARED, s->engram_fd, 0);
	if ( s->engram_map == MAP_FAILED )
	{
		s->engram_map = 0;
		return SparkDeviceStageRefuse(
			st, SPARK_STATUS_IO_ERROR, "cannot map the engram tables");
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus D41OpenEngramTables(
	D41State *s,
	const SparkStageRunnerModelOpen *request)
{
	SparkDeviceStage *st = &s->base.stage;
	char path[1024];
	uint32_t rows[DD_ENGRAMS] = { 0u, 0u };
	SparkStatus status = D41BuildEngramPath(
		st, request->configuration->rank_pack_path, path, sizeof(path));
	if ( status )
		return status;

	if ( SparkNamedPackOpen(
		path, SPARK_NAMED_PACK_MAGIC, SPARK_NAMED_PACK_VERSION,
		DD_ALIGNMENT, &s->engram_pack) )
	{
		fprintf(stderr, "%s: cannot open the engram tables %s beside the rank pack\n",
			s->base.shape.tag, path);
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	s->engram_open = 1u;
	s->engram_bytes = s->engram_pack.file_bytes;
	bool bad_r0 = SparkNamedPackConfigU32(&s->engram_pack, "engram_rows_0", &rows[0]);
	bool bad_r1 = SparkNamedPackConfigU32(&s->engram_pack, "engram_rows_1", &rows[1]);
	if ( bad_r0 || bad_r1 || rows[0] != s->engram_rows[0] || rows[1] != s->engram_rows[1] )
	{
		return SparkDeviceStageRefuse(
			st, SPARK_STATUS_TARGET_MISMATCH,
			"the engram tables are not this checkpoint's two engram modules");
	}
	status = D41MapEngramFile(s, path);
	for ( uint32_t w = 0u; w < DD_ENGRAMS && !status; w++ )
		status = D41VerifyEngramEntry(s, w, rows[w]);

	return status;
}

static inline void d41_engram_host_free(D41State *s)
{
	free(s->engram_calls);
	free(s->host_last);
	s->engram_calls = 0;
	s->host_last = 0;
}

static inline SparkStatus d41_engram_host_alloc(D41State *s, uint64_t rows)
{
	s->host_last = (uint32_t *)calloc((size_t)rows, sizeof(uint32_t));
	if ( s->host_last == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);

	s->engram_calls = (D41EngramCall *)calloc((size_t)(rows + 1u), sizeof(D41EngramCall));
	if ( s->engram_calls == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);

	for ( uint64_t r = 0u; r <= rows; r++ )
	{
		s->engram_calls[r] = (D41EngramCall){ s, (uint32_t)r };
	}
	return SPARK_STATUS_OK;
}

static inline uint32_t D41AppendCoreSlices(D41State *s, SparkDeviceStageSlice *slices)
{
	const D41Variant *v = s->v;
	uint32_t max_pos = s->base.stage.max_positions;
	uint32_t pos = max_pos < DD_DENSE_KEYS ? max_pos : DD_DENSE_KEYS;
	uint64_t r = s->base.stage.max_rows;
	uint64_t h = DD_HIDDEN;
	uint64_t parts = 2u * (((uint64_t)pos + 127u) / 128u);
	uint64_t rec = SparkDeviceStageMax(
		SparkOpsAttentionScratchBytes(s->base.stage.max_rows, v->heads, DD_HEAD_DIM, pos),
		r * v->heads * parts * (DD_HEAD_DIM + 2u) * sizeof(float));
	const SparkDeviceStageSlice plan[] = {
		{ r * DD_RESIDUAL * 2u, &s->streams },
		{ r * DD_STREAMS * sizeof(float), &s->pre },
		{ r * DD_STREAMS * sizeof(float), &s->post },
		{ r * DD_STREAMS * DD_STREAMS * sizeof(float), &s->comb },
		{ r * h * 2u, &s->mixed },
		{ r * h * 2u, &s->normed },
		{ r * h * 2u, &s->quantized },
		{ r * h * 2u, &s->partial },
		{ r * h * 2u, &s->shared_out },
		{ r * DD_EXPERTS * sizeof(float), &s->router_logits },
		{ r * DD_Q_LORA * 2u, &s->q_latent },
		{ r * DD_Q_LORA * 2u, &s->q_normed },
		{ r * v->query_width * 2u, &s->query },
		{ r * DD_HEAD_DIM * 2u, &s->kv },
		{ r * v->query_width * 2u, &s->attended },
		{ rec, &s->records },
		{ r * v->output_width * 2u, &s->wo_a_out },
		{ r * DD_HEAD_DIM * sizeof(float), &s->compressed_kv },
		{ r * DD_HEAD_DIM * sizeof(float), &s->compressed_score },
		{ r * DD_HEAD_DIM * 2u, &s->pooled },
		{ r * DD_HEAD_DIM * 2u, &s->latent }
	};
	return SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan);
}

static inline uint32_t D41AppendEngramSlices(
	D41State *s,
	SparkDeviceStageSlice *slices,
	uint32_t count)
{
	const D41Variant *v = s->v;
	uint64_t r = s->base.stage.max_rows;
	uint64_t dq_a = SparkDeviceStageMax(
		SparkDeviceStageMax((uint64_t)DD_Q_LORA * DD_HIDDEN, (uint64_t)v->query_width * DD_Q_LORA),
		(uint64_t)DD_INDEX_WIDTH * DD_Q_LORA);
	uint64_t dq_b = SparkDeviceStageMax(
		(uint64_t)DD_HIDDEN * v->output_width,
		SparkDeviceStageMax(
			(uint64_t)2u * v->shared_rows * DD_HIDDEN,
			(uint64_t)v->engram_kv_local * DD_ENGRAM_EMBED));
	uint64_t dequant = SparkDeviceStageMax(dq_a, dq_b);
	const SparkDeviceStageSlice plan[] = {
		{ r * DD_ENGRAM_EMBED * 2u, &s->engram_embed },
		{ r * v->engram_kv_local * 2u, &s->engram_local },
		{ (uint64_t)v->tp_degree * r * v->engram_kv_local * 2u, &s->engram_lanes },
		{ r * DD_ENGRAM_KV * 2u, &s->engram_gathered },
		{ r * 2u * v->shared_rows * 2u, &s->ffn.gate_up },
		{ r * v->shared_rows * 2u, &s->ffn.act },
		{ dequant * 2u, &s->base.stage.dequant }
	};
	return SPARK_DEVICE_STAGE_APPEND_SLICES(slices, count, plan);
}

static inline uint32_t D41AppendIndexSlices(
	D41State *s,
	SparkDeviceStageSlice *slices,
	uint32_t count)
{
	uint32_t max_pos = s->base.stage.max_positions;
	uint32_t dense = max_pos < DD_CANDIDATE_KEYS ? max_pos : DD_CANDIDATE_KEYS;
	uint32_t stride = SparkIndexerScoreStride(max_pos);
	uint64_t r = s->base.stage.max_rows;
	uint64_t t = r * sizeof(uint32_t);
	uint64_t kv_keep =
		(uint64_t)(DD_CACHES - 1u) * s->base.stage.verify_rows * DD_HEAD_DIM * sizeof(float);
	uint64_t sf = SparkDeviceStageMax(r * SparkIndexerScoreStride(dense), (uint64_t)stride);
	uint64_t bf = SparkDeviceStageMax(
		sf / DD_CANDIDATE_BLOCK + r * SPARK_INDEXER_SCORE_ALIGN,
		(uint64_t)SparkIndexerBlockStride(stride, DD_CANDIDATE_BLOCK));
	const SparkDeviceStageSlice plan[] = {
		{ r * DD_INDEX_DIM * 2u, &s->index_key },
		{ r * DD_INDEX_WIDTH * 2u, &s->index_query },
		{ r * DD_INDEX_HEADS * sizeof(float), &s->index_weights },
		{ sf * sizeof(float), &s->index_scores },
		{ SparkIndexerSelectedBytes(s->base.stage.max_rows, DD_DENSE_KEYS), &s->selected },
		{ bf * sizeof(float), &s->candidate_blocks },
		{ SparkIndexerSelectedBytes(s->base.stage.max_rows, DD_CANDIDATE_BLOCKS), &s->candidates },
		{ t, &s->store[0] }, { t, &s->store[1] },
		{ t, &s->rope[0] }, { t, &s->rope[1] },
		{ t, &s->last[0] }, { t, &s->last[1] },
		{ kv_keep, &s->keep_kv }, { kv_keep, &s->keep_score }
	};
	count = SPARK_DEVICE_STAGE_APPEND_SLICES(slices, count, plan);
	return D41AppendEngramSlices(s, slices, count);
}

static inline SparkStatus D41BindLayerExtra(
	D41State *s,
	const SparkStageRunnerDeviceWeights *w,
	uint32_t i)
{
	const D41Variant *v = s->v;
	SparkDeviceStage *st = &s->base.stage;
	D41Layer *l = &s->layers[i];
	SparkStatus status = SPARK_STATUS_OK;
	if ( D41KvSource(i) )
	{
		const SdsTensorSpec ct[] = {
			{ "c_kv", "bf16", (uint64_t)DD_HEAD_DIM * DD_HIDDEN * 2u, &l->c_kv },
			{ "c_norm", "f32", DD_HEAD_DIM * 4u, &l->c_norm },
			{ "idx_k", "bf16", (uint64_t)DD_INDEX_DIM * DD_HEAD_DIM * 2u, &l->idx_k },
			{ "idx_k_norm", "f32", DD_INDEX_DIM * 4u, &l->idx_k_norm }
		};
		status = SdsBindLayerTensors(st, w, i, ct, 4u);
		if ( !status && D41Ratio(i) == 2u )
		{
			status = SparkDeviceStageLayerTensor(
				st, w, i, "c_gate", "bf16", (uint64_t)DD_HEAD_DIM * DD_HIDDEN * 2u, &l->c_gate);
		}
	}
	if ( !status && D41IndexSource(i) )
	{
		status = SparkDeviceStageLayerWeight(st, w, i, "idx_q_b", DD_INDEX_WIDTH, DD_Q_LORA, &l->idx_q_b);
		SPARK_TRY(status, SparkDeviceStageLayerTensor(
			st, w, i, "idx_weights", "bf16", (uint64_t)DD_INDEX_HEADS * DD_HIDDEN * 2u, &l->idx_weights));
	}
	if ( status || D41EngramIndex(i) < 0 )
		return status;

	const SdsTensorSpec et[] = {
		{ "engram_query", "bf16", (uint64_t)DD_STREAMS * DD_HIDDEN * 2u, &l->engram_query },
		{ "engram_key", "bf16", (uint64_t)DD_STREAMS * DD_HIDDEN * 2u, &l->engram_key }
	};
	status = SparkDeviceStageLayerWeight(st, w, i, "engram_kv", v->engram_kv_local, DD_ENGRAM_EMBED, &l->engram_kv);
	SPARK_TRY(status, SdsBindLayerTensors(st, w, i, et, 2u));
	return status;
}

static inline SparkStatus D41BindLayerMoe(
	SparkDeviceStage *st,
	const SparkStageRunnerDeviceWeights *w,
	uint32_t i,
	uint32_t local_experts,
	D41Layer *l)
{
	SparkStatus status = SparkDeviceStageBindExpertMxfp4(
		st, w, i, "moe_w1", ".", local_experts, DD_TOP_K,
		DD_MOE_INTER, DD_HIDDEN, SPARK_MXFP4_GROUP, &l->gate);
	SPARK_TRY(status, SparkDeviceStageBindExpertMxfp4(
		st, w, i, "moe_w3", ".", local_experts, DD_TOP_K,
		DD_MOE_INTER, DD_HIDDEN, SPARK_MXFP4_GROUP, &l->up));
	SPARK_TRY(status, SparkDeviceStageBindExpertMxfp4(
		st, w, i, "moe_w2", ".", local_experts, DD_TOP_K,
		DD_HIDDEN, DD_MOE_INTER, SPARK_MXFP4_GROUP, &l->down));
	return status;
}

static inline SparkStatus D41BindLayer(
	D41State *s,
	const SparkStageRunnerDeviceWeights *w,
	uint32_t i)
{
	const D41Variant *v = s->v;
	SparkDeviceStage *st = &s->base.stage;
	D41Layer *l = &s->layers[i];
	const SdsTensorSpec t[] = {
		{ "attn_norm", "f32", DD_HIDDEN * 4u, &l->norm[D41_ATTENTION_PART] },
		{ "ffn_norm", "f32", DD_HIDDEN * 4u, &l->norm[D41_FFN_PART] },
		{ "q_norm", "f32", DD_Q_LORA * 4u, &l->q_norm },
		{ "kv_norm", "f32", DD_HEAD_DIM * 4u, &l->kv_norm },
		{ "sinks", "f32", (uint64_t)v->heads * 4u, &l->sinks },
		{ "router", "bf16", (uint64_t)DD_EXPERTS * DD_HIDDEN * 2u, &l->router },
		{ "router_bias", "f32", DD_EXPERTS * 4u, &l->router_bias }
	};
	const SdsWeightSpec wb[] = {
		{ "q_a", DD_Q_LORA, DD_HIDDEN, &l->q_a },
		{ "q_b", v->query_width, DD_Q_LORA, &l->q_b },
		{ "kv", DD_HEAD_DIM, DD_HIDDEN, &l->kv },
		{ "o_a", v->output_width, DD_GROUP_INPUT, &l->o_a },
		{ "o_b", DD_HIDDEN, v->output_width, &l->o_b },
		{ "shared_gate_up", 2u * v->shared_rows, DD_HIDDEN, &l->shared_gate_up },
		{ "shared_down", DD_HIDDEN, v->shared_rows, &l->shared_down }
	};
	SparkStatus status = SparkDeviceStageBindLayerHyper(
		st, w, i, "attn_hc", "_", SPARK_HC_COMB_MIXES, DD_RESIDUAL, 3u, &l->hyper[D41_ATTENTION_PART]);
	SPARK_TRY(status, SparkDeviceStageBindLayerHyper(
		st, w, i, "ffn_hc", "_", SPARK_HC_COMB_MIXES, DD_RESIDUAL, 3u, &l->hyper[D41_FFN_PART]));
	SPARK_TRY(status, SdsBindLayerTensors(st, w, i, t, 7u));
	SPARK_TRY(status, SdsBindLayerWeights(st, w, i, wb, 7u));
	SPARK_TRY(status, D41BindLayerMoe(st, w, i, v->local_experts, l));
	SPARK_TRY(status, D41BindLayerExtra(s, w, i));
	return status;
}

static inline SparkNgramParams D41NgramParams(const D41State *s, const SparkDeviceFrame *f)
{
	return (SparkNgramParams){
		.rows = f->t.rows,
		.sequences = f->t.sequences.sequences,
		.orders = DD_ORDERS,
		.heads = DD_ENGRAM_HEADS,
		.pad_token = (int32_t)s->engram_pad,
		.block_token = -1,
		.block_from = 0u,
		.history_stride = DD_ORDERS + 1u,
		.head_dimension = DD_ENGRAM_DIM,
		.commit = f->t.sequences.commit,
		.table_rows = (uint64_t)f->t.rows * DD_ENGRAM_COLUMNS
	};
}

static inline SparkTensor D41SliceRows(
	SparkTensor t,
	uint32_t first,
	uint32_t count,
	uint64_t row_bytes)
{
	return SparkTensorSlice(t, (uint64_t)first * row_bytes, (uint64_t)count * row_bytes);
}

static inline SparkTensor D41EngramSlice(
	const SparkDeviceBuffer *b,
	uint32_t which,
	uint64_t per_row,
	uint64_t max_rows,
	uint32_t rows)
{
	return SparkTensorAt(b, (uint64_t)which * max_rows * per_row, (uint64_t)rows * per_row);
}

static inline void D41CopyEngramSlot(
	D41State *s,
	uint32_t w,
	int64_t row_id,
	uint8_t *payload_dst,
	uint8_t *scale_dst)
{
	const uint8_t *src_p = s->engram[w].payload;
	const uint8_t *src_s = s->engram[w].scale;
	if ( src_p && src_s )
	{
		if ( row_id >= 0 && (uint64_t)row_id < s->engram[w].rows )
		{
			uint64_t idx = (uint64_t)row_id;
			memcpy(payload_dst, src_p + idx * DD_ENGRAM_DIM, DD_ENGRAM_DIM);
			memcpy(scale_dst, src_s + idx * DD_ENGRAM_SCALES, DD_ENGRAM_SCALES);
			return;
		}
	}
	memset(payload_dst, 0, DD_ENGRAM_DIM * sizeof(*payload_dst));
	memset(scale_dst, 0, DD_ENGRAM_SCALES * sizeof(*scale_dst));
	atomic_store_explicit(&s->engram_error, 1u, memory_order_release);
}

static inline uint32_t D41EngramHostReady(const D41State *s, uint32_t rows)
{
	if ( rows > s->base.stage.max_rows )
		return 0u;

	if ( s->engram_ids.host == 0 || s->engram_payload.host == 0 )
		return 0u;

	return s->engram_scale.host ? 1u : 0u;
}

static inline void D41EngramFetch(void *raw)
{
	const D41EngramCall *call = raw;
	D41State *s = call ? call->state : 0;
	if ( s == 0 )
		return;

	if ( D41EngramHostReady(s, call->rows) == 0u )
	{
		atomic_store_explicit(&s->engram_error, 1u, memory_order_release);
		return;
	}
	uint64_t total_slots = (uint64_t)call->rows * DD_ENGRAM_COLUMNS;
	uint64_t max_slots = s->base.stage.max_rows * DD_ENGRAM_COLUMNS;
	for ( uint32_t w = 0u; w < DD_ENGRAMS; w++ )
	{
		const int64_t *ids = (const int64_t *)s->engram_ids.host + (uint64_t)w * max_slots;
		uint8_t *payload = (uint8_t *)s->engram_payload.host + (uint64_t)w * max_slots * DD_ENGRAM_DIM;
		uint8_t *scale = (uint8_t *)s->engram_scale.host + (uint64_t)w * max_slots * DD_ENGRAM_SCALES;
		for ( uint64_t slot = 0u; slot < total_slots; slot++ )
		{
			D41CopyEngramSlot(
				s, w, ids[slot],
				payload + slot * DD_ENGRAM_DIM,
				scale + slot * DD_ENGRAM_SCALES);
		}
	}
}

static inline SparkStatus D41CheckEngramError(D41State *s)
{
	if ( s == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( atomic_exchange_explicit(&s->engram_error, 0u, memory_order_acq_rel) )
		return SparkDeviceStageRefuse(&s->base.stage, SPARK_STATUS_INTERNAL_ERROR,
			"an engram hash left its module's table");
	return SPARK_STATUS_OK;
}

static inline SparkStatus D41SyncEngramFault(D41State *s, SparkDeviceQueue *q, uint32_t fault)
{
	const SparkDeviceStage *st = &s->base.stage;
	if ( st->tp_degree > 1u && st->services && st->services->round )
	{
		if ( s->engram_fault.host == 0 )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		uint64_t *w = (uint64_t *)s->engram_fault.host;
		void *dev = s->engram_fault.device ? (void *)(uintptr_t)s->engram_fault.device : (void *)w;
		*w = fault ? 1ull : 0ull;
		SparkStatus rs = st->services->round(st->services->context, q,
			SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_MAX_U64,
			SPARK_STAGE_RUNNER_ROUND_ALL, 1u, 1u, dev, dev);
		SPARK_TRY(rs, SparkDeviceQueueWait(q, SPARK_DEVICE_WAIT_FOREVER));
		if ( rs )
			return rs;
		fault = *w != 0ull ? 1u : fault;
	}
	if ( fault )
		return SparkDeviceStageRefuse(&s->base.stage, SPARK_STATUS_INTERNAL_ERROR,
			"an engram hash left its module's table");
	return SPARK_STATUS_OK;
}

static inline SparkStatus D41EngramRows(D41State *s, const SparkDeviceFrame *f)
{
	if ( s == 0 || f == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	uint32_t rows = f->t.rows;
	if ( rows == 0u )
		return D41CheckEngramError(s);
	uint64_t max_rows = s->base.stage.max_rows;
	if ( f->queue == 0 || rows > max_rows || s->engram_pad >= DD_VOCAB )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( f->t.sequences.sequences == 0u
			|| (s->base.stage.slots && f->t.sequences.sequences > s->base.stage.slots) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( s->engram_calls == 0 )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);

	const SparkNgramParams p = D41NgramParams(s, f);
	const SparkTensor history = SparkDeviceStageRecurrent(&s->base.stage, 1u, 0u);
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t w = 0u; w < DD_ENGRAMS && !status; w++ )
	{
		status = SparkOpsNgramHashMapped(
			s->base.stage.ops, f->queue, f->t.token_ids, s->token_map,
			f->t.positions, &f->t.sequences, history,
			D41SliceRows(s->multipliers, w, 1u, (DD_ORDERS + 1u) * sizeof(int64_t)),
			D41SliceRows(s->primes, w, 1u, DD_ENGRAM_COLUMNS * sizeof(int64_t)),
			D41SliceRows(s->offsets, w, 1u, DD_ENGRAM_COLUMNS * sizeof(int64_t)),
			D41EngramSlice(&s->engram_ids, w, DD_ENGRAM_COLUMNS * sizeof(int64_t), max_rows, rows),
			&p);
	}
	SPARK_TRY(status, SparkDeviceQueueWait(f->queue, SPARK_DEVICE_WAIT_FOREVER));
	if ( !status )
	{
		D41EngramFetch(&s->engram_calls[rows]);
		uint32_t err = atomic_exchange_explicit(&s->engram_error, 0u, memory_order_acq_rel);
		status = D41SyncEngramFault(s, f->queue, err);
	}
	return status;
}

static inline void D41Shapes(void *raw)
{
	D41State *s = raw;
	const D41Variant *v = s->v;
	const SparkIndexerShape index = D41IndexShape(1u);
	s->base.shape = (SparkDeviceStageShape){
		.tag = DD_TAG,
		.hidden = DD_HIDDEN,
		.vocab = DD_VOCAB,
		.layers = DD_LAYERS,
		.kv_layers = DD_LAYERS + DD_CACHES,
		.kv_heads = 1u,
		.kv_head_dimension = DD_HEAD_DIM,
		.pack_alignment = DD_ALIGNMENT,
		.epsilon = DD_EPSILON,
		.projection = SPARK_PROJECTION_GEMV,
		.prenormed_head = 1u,
		.index_layers = DD_CACHES,
		.index_page_bytes = SparkIndexerCacheBytes(&index, 1u, SPARK_DEVICE_RUNNER_PAGE_SLOTS)
	};
	for ( uint32_t yarn = 0u; yarn < 2u; yarn++ )
	{
		float table[SPARK_KERNEL_ROPE_PAIRS];
		if ( yarn )
		{
			SparkRopeYarnRampTable(
				table, DD_ROPE, SPARK_DSV41_FLASH_MODEL_COMPRESS_ROPE_THETA,
				SPARK_DSV41_FLASH_MODEL_YARN_FACTOR,
				(float)SPARK_DSV41_FLASH_MODEL_YARN_BETA_FAST,
				(float)SPARK_DSV41_FLASH_MODEL_YARN_BETA_SLOW,
				SPARK_DSV41_FLASH_MODEL_YARN_ORIGINAL_MAX_POSITION_EMBEDDINGS);
		}
		else
		{
			for ( uint32_t pair = 0u; pair < DD_ROPE / 2u; pair++ )
			{
				table[pair] = 1.0f / powf(
					SPARK_DSV41_FLASH_MODEL_ROPE_THETA,
					(float)(2u * pair) / (float)DD_ROPE);
			}
		}
		s->query_rope[yarn] = D41TailRope(v->heads, DD_HEAD_DIM, table, 1.0f);
		s->key_rope[yarn] = D41TailRope(1u, DD_HEAD_DIM, table, 1.0f);
		s->output_rope[yarn] = D41TailRope(v->heads, DD_HEAD_DIM, table, -1.0f);
		if ( yarn )
		{
			s->index_query_rope = D41TailRope(DD_INDEX_HEADS, DD_INDEX_DIM, table, 1.0f);
			s->index_key_rope = D41TailRope(1u, DD_INDEX_DIM, table, 1.0f);
		}
	}
}

static inline SparkStatus D41Configure(void *raw, const SparkStageRunnerModelOpen *request)
{
	D41State *s = raw;
	const D41Variant *v = s->v;
	const SparkDeviceStageConfigValue cfg[] = {
		{ "hidden", DD_HIDDEN }, { "layers", DD_LAYERS }, { "vocab", DD_VOCAB },
		{ "vocab_rows", SparkCeilDivU32(DD_VOCAB, v->tp_degree) },
		{ "heads", v->heads }, { "experts", DD_EXPERTS },
		{ "local_experts", v->local_experts }, { "top_k", DD_TOP_K },
		{ "shared_rows", v->shared_rows }
	};
	SparkNamedPack *pack = &s->base.stage.pack;
	SparkStatus status = SparkDeviceStageExpectConfig(
		&s->base.stage, cfg, (uint32_t)(sizeof(cfg) / sizeof(cfg[0])));
	(void)request;
	if ( !status )
	{
		bool ok_pad = SparkNamedPackConfigU32(pack, "engram_pad", &s->engram_pad) == SPARK_STATUS_OK;
		bool ok_r0 = SparkNamedPackConfigU32(pack, "engram_rows_0", &s->engram_rows[0]) == SPARK_STATUS_OK;
		bool ok_r1 = SparkNamedPackConfigU32(pack, "engram_rows_1", &s->engram_rows[1]) == SPARK_STATUS_OK;
		if ( !ok_pad || !ok_r0 || !ok_r1 )
		{
			status = SparkDeviceStageRefuse(
				&s->base.stage, SPARK_STATUS_PARSE_ERROR,
				"the pack configuration lacks the engram pad id or table rows");
		}
	}
	return status;
}


static inline SparkStatus D41AllocEngramShared(D41State *s)
{
	SparkDeviceStage *st = &s->base.stage;
	uint64_t rows = st->max_rows;
	uint64_t slots = rows * DD_ENGRAM_COLUMNS;
	typedef struct
	{
		SparkDeviceBuffer *buf;
		uint64_t bytes;
		const char *owner;
	} D41SharedSpec;
	const D41SharedSpec shared[] = {
		{ &s->engram_ids, DD_ENGRAMS * slots * sizeof(int64_t), "dsv41 engram ids" },
		{ &s->engram_payload, DD_ENGRAMS * slots * DD_ENGRAM_DIM, "dsv41 engram rows" },
		{ &s->engram_scale, DD_ENGRAMS * slots * DD_ENGRAM_SCALES, "dsv41 engram scales" },
		{ &s->engram_local_ids, slots * sizeof(int64_t), "dsv41 engram row ids" },
		{ &s->pre_init, rows * DD_STREAMS * sizeof(float), "dsv41 first collapse" },
		{ &s->engram_fault, sizeof(uint64_t), "dsv41 engram fault" }
	};
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < 6u && !status; i++ )
	{
		status = SparkDeviceAllocate(
			shared[i].buf, SPARK_DEVICE_SPACE_SHARED_COHERENT,
			shared[i].bytes, shared[i].owner);
		if ( !status )
			memset(shared[i].buf->host, 0, (size_t)shared[i].bytes);

	}
	if ( status )
	{
		return SparkDeviceStageRefuse(
			st, status, "cannot allocate the engram staging and the first collapse weights");
	}
	for ( uint64_t slot = 0u; slot < slots; slot++ )
		((int64_t *)s->engram_local_ids.host)[slot] = (int64_t)slot;

	for ( uint64_t row = 0u; row < rows; row++ )
		((float *)s->pre_init.host)[row * DD_STREAMS] = 1.0f;

	return d41_engram_host_alloc(s, rows);
}

static inline SparkStatus D41BindWeights(void *raw, const SparkStageRunnerDeviceWeights *weights)
{
	D41State *s = raw;
	SparkDeviceStage *st = &s->base.stage;
	const SdsTensorSpec globals[] = {
		{ "final_norm", "f32", DD_HIDDEN * sizeof(float), &s->final_norm },
		{ "engram.token_map", "i32", (uint64_t)DD_VOCAB * sizeof(int32_t), &s->token_map },
		{ "engram.multipliers", "i64", (uint64_t)DD_ENGRAMS * (DD_ORDERS + 1u) * sizeof(int64_t), &s->multipliers },
		{ "engram.primes", "i64", (uint64_t)DD_ENGRAMS * DD_ENGRAM_COLUMNS * sizeof(int64_t), &s->primes },
		{ "engram.offsets", "i64", (uint64_t)DD_ENGRAMS * DD_ENGRAM_COLUMNS * sizeof(int64_t), &s->offsets }
	};
	SparkStatus status = SdsBindGlobalTensors(st, weights, globals, 5u);
	for ( uint32_t i = 0u; i < DD_LAYERS && !status; i++ )
		status = D41BindLayer(s, weights, i);

	if ( status )
		return status;

	return D41AllocEngramShared(s);
}
