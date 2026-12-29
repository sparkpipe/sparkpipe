#pragma once

#include <stdint.h>

#include "sparkpipe/spark_model_serving_adapter.h"
#include "sparkpipe/spark_stage_kv_binding.h"
#include "sparkpipe/spark_stage_runner.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_STAGE_SERVING_MAX_LANES 128u
#define SPARK_STAGE_SERVING_MAX_ROWS 16384u
#define SPARK_STAGE_SERVING_MULTIPROCESSORS 48u
#define SPARK_STAGE_SERVING_CHAIN_TOKENS SPARK_MODEL_SERVING_ADAPTER_MAX_TOKENS_PER_SEQUENCE
#define SPARK_STAGE_SERVING_DRAFT_TOKENS 15u
#define SPARK_STAGE_SERVING_VERIFY_MAX SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE
#define SPARK_STAGE_SERVING_SPEC_MAX (SPARK_STAGE_SERVING_VERIFY_MAX - 1u)

typedef struct SparkStageServingModel {
	const char *adapter_id, *model_id, *model_revision, *program, *contract_sha256, *module_tag;
	const SparkStageRunnerModelInterface *(*runner_model)(void);
	uint32_t tp_degree, layer_count, hidden, linear_weight_codec, expert_weight_codec;
	uint32_t max_rows, verify_rows, tree_slot_grain, speculative_tokens;
	uint32_t cache_block_token_count, cache_checkpoint_token_count;
	void (*kv_layout)(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv);
	uint32_t (*collective_sequences)(uint32_t rows, uint32_t tp_degree);
} SparkStageServingModel;

const SparkModelServingAdapterInterface *SparkStageServingAdapterInterface(const SparkStageServingModel *model);
const SparkModelServingAdapterDescriptor *SparkStageServingDescriptor(void);

static inline void SparkStageKvSetShard(SparkStageKvConfiguration *kv, uint32_t degree, uint32_t rank, uint32_t grain)
{
	kv->context_shard.degree = degree;
	kv->context_shard.rank = rank;
	kv->context_shard.grain = grain;
}

static inline void SparkStageKvSetRegion2(SparkStageKvConfiguration *kv, uint32_t layout, uint64_t layer_page_bytes,
	uint32_t layer_count)
{
	kv->region_count = SPARK_STAGE_KV_MAX_REGIONS;
	kv->regions[1].layout = layout;
	kv->regions[1].layer_page_bytes = layer_page_bytes;
	kv->regions[1].layer_count = layer_count;
}

static inline void SparkStageKvInitFull(SparkStageKvConfiguration *kv, uint32_t tp_rank, uint32_t tp_degree,
	uint64_t page_bytes, uint32_t layer_count, uint32_t head_count, uint32_t qk_dim, uint32_t v_dim)
{
	if (!kv)
		return;
	SparkKvCacheCapacityRequest *c = &kv->capacity_request;
	if (!layer_count || !head_count || (!qk_dim && !v_dim) || qk_dim > UINT32_MAX - v_dim) {
		kv->arena_head_dim = 0u;
		c->layer_count = 0u;
		return;
	}
	kv->regions[0].layout = SPARK_STAGE_KV_REGION_LAYER_MAJOR;
	kv->regions[0].layer_page_bytes = page_bytes;
	kv->arena_kv_head_count = head_count;
	kv->arena_head_dim = qk_dim + v_dim;
	kv->arena_bytes_per_scalar = sizeof(uint16_t);
	c->abi_version = SPARK_KV_CACHE_ABI_VERSION;
	c->descriptor_bytes = SPARK_KV_CACHE_CAPACITY_REQUEST_DESCRIPTOR_BYTES;
	c->layout = SPARK_KV_CACHE_LAYOUT_FULL_KEY_VALUE;
	c->layer_count = layer_count;
	c->head_count = head_count;
	c->query_key_head_dimension = qk_dim;
	c->value_head_dimension = v_dim;
	c->bytes_per_scalar = sizeof(uint16_t);
	SparkStageKvSetShard(kv, tp_degree ? tp_degree : 1u, tp_rank, 1u);
}

static inline void SparkStageKvInitCompressed(SparkStageKvConfiguration *kv, uint32_t tp_rank, uint32_t tp_degree,
	uint32_t layout0, uint64_t page_bytes, uint32_t arena_head_dim, uint32_t layer_count, uint32_t latent_dim,
	uint32_t rope_dim, uint32_t fp8_scale_block)
{
	if (!kv)
		return;
	SparkKvCacheCapacityRequest *c = &kv->capacity_request;
	if (!layer_count || !arena_head_dim || !latent_dim || latent_dim > UINT32_MAX - rope_dim) {
		kv->arena_head_dim = 0u;
		c->layer_count = 0u;
		return;
	}
	kv->regions[0].layout = layout0;
	kv->regions[0].layer_page_bytes = page_bytes;
	kv->arena_kv_head_count = 1u;
	kv->arena_head_dim = arena_head_dim;
	kv->arena_bytes_per_scalar = sizeof(uint16_t);
	c->abi_version = SPARK_KV_CACHE_ABI_VERSION;
	c->descriptor_bytes = SPARK_KV_CACHE_CAPACITY_REQUEST_DESCRIPTOR_BYTES;
	c->layout = fp8_scale_block
		? SPARK_KV_CACHE_LAYOUT_COMPRESSED_KEY_VALUE_FP8_E4M3
		: SPARK_KV_CACHE_LAYOUT_COMPRESSED_KEY_VALUE;
	c->layer_count = layer_count;
	c->compressed_dimension = latent_dim;
	c->position_dimension = rope_dim;
	c->bytes_per_scalar = sizeof(uint16_t);
	c->fp8_scale_block_size = fp8_scale_block;
	SparkStageKvSetShard(kv, tp_degree ? tp_degree : 1u, tp_rank, 1u);
}

static inline void SparkStageKvSetIndex(SparkStageKvConfiguration *kv, uint64_t page_bytes, uint32_t layer_count,
	uint32_t dim, uint32_t bytes_per_scalar)
{
	SparkStageKvSetRegion2(kv, SPARK_STAGE_KV_REGION_LAYER_MAJOR, page_bytes, layer_count);
	kv->capacity_request.index_key_layer_count = layer_count;
	kv->capacity_request.index_key_dimension = dim;
	kv->capacity_request.index_key_bytes_per_scalar = bytes_per_scalar;
}

static inline uint32_t SparkStageCollectiveWidthRows(uint32_t rows, uint32_t width, uint32_t hidden)
{
	if (!hidden)
		return 0u;
	const uint64_t prod = (uint64_t)rows * width;
	const uint64_t gath = prod > UINT64_MAX - (hidden - 1u) ? (prod / hidden + 1u) : ((prod + hidden - 1u) / hidden);
	const uint64_t best = gath > rows ? gath : rows;
	return best >= UINT32_MAX ? UINT32_MAX : (uint32_t)best + 1u;
}

static inline uint32_t SparkStageCollectiveSameRows(uint32_t rows, uint32_t tp_degree)
{
	(void)tp_degree;
	return rows;
}

static inline uint32_t SparkStageCollectivePlusOne(uint32_t rows, uint32_t tp_degree)
{
	(void)tp_degree;
	return rows >= UINT32_MAX ? UINT32_MAX : rows + 1u;
}

static inline uint32_t SparkStageCollectiveDoubleRows(uint32_t rows, uint32_t tp_degree)
{
	(void)tp_degree;
	return rows > (UINT32_MAX - 1u) / 2u ? UINT32_MAX : 2u * rows + 1u;
}

static inline uint32_t SparkStageCollectiveShareRows(uint32_t rows, uint32_t tp_degree)
{
	if (tp_degree <= 1u)
		return rows;
	const uint64_t s = (((uint64_t)rows + tp_degree - 1u) / tp_degree) * tp_degree;
	const uint64_t d = SparkStageCollectiveDoubleRows(rows, tp_degree);
	return (s > d ? s : d) >= UINT32_MAX ? UINT32_MAX : (uint32_t)(s > d ? s : d);
}

static inline uint32_t SparkStageServingValid(const SparkStageServingModel *m)
{
	return m && m->layer_count && m->cache_block_token_count && m->tp_degree && m->kv_layout;
}

#define SPARK_STAGE_SERVING_EXPORT(model) \
	const SparkModelServingAdapterInterface *SparkModelServingAdapterGetInterface(void) \
	{ return SparkStageServingValid(&(model)) ? SparkStageServingAdapterInterface(&(model)) : 0; }

#define SPARK_STAGE_COLLECTIVE_WIDTH_FN(fn, w, h) \
	static uint32_t fn(uint32_t rows, uint32_t tp) \
	{ \
		(void)tp; \
		return SparkStageCollectiveWidthRows(rows, w, h); \
	}

#define SPARK_STAGE_KV_FN(fn, ...) \
	static void fn(uint32_t r, uint32_t d, SparkStageKvConfiguration *kv) { __VA_ARGS__; }

#define SPARK_STAGE_KV_FULL_FN(fn, p, l, h, qk, v) \
	SPARK_STAGE_KV_FN(fn, SparkStageKvInitFull(kv, r, d, p, l, h, qk, v))

#define SPARK_STAGE_KV_SPLIT_FN(fn, p0, l0, h0, qk, v, p1, l1) \
	SPARK_STAGE_KV_FN(fn, SparkStageKvInitFull(kv, r, d, p0, l0, h0, qk, v); \
		SparkStageKvSetRegion2(kv, SPARK_STAGE_KV_REGION_LAYER_MAJOR, p1, l1))

#define SPARK_STAGE_KV_COMP_FN(fn, lay, p, s, l, lat, rp) \
	SPARK_STAGE_KV_FN(fn, SparkStageKvInitCompressed(kv, r, d, lay, p, s, l, lat, rp, 0u))

#define SPARK_STAGE_KV_COMP_IDX_FN(fn, lay, kp, s, kl, lat, rp, ip, il, id) \
	SPARK_STAGE_KV_FN(fn, SparkStageKvInitCompressed(kv, r, d, lay, kp, s, kl, lat, rp, 0u); \
		SparkStageKvSetIndex(kv, ip, il, id, 2u))

#define SPARK_STAGE_SERVING_DEFINE(a, b, c, d, e, f, g, h, i, j, k, l, mr, vr, gr, sp, bk, ck, kv, sq) \
	const SparkModelServingAdapterInterface *SparkModelServingAdapterGetInterface(void) \
	{ \
		static const SparkStageServingModel m = { \
			a, b, c, d, e, f, g, h, i, j, k, l, mr, vr, gr, sp, bk, ck, kv, sq \
		}; \
		return SparkStageServingValid(&m) ? SparkStageServingAdapterInterface(&m) : 0; \
	}

#define SPARK_STAGE_SERVING_STD_2K(a, b, c, d, e, f, g, h, i, j, k, l, gr, bk, kv, sq) \
	SPARK_STAGE_SERVING_DEFINE(a, b, c, d, e, f, g, h, i, j, k, l, 2048u, SPARK_STAGE_SERVING_VERIFY_MAX, gr, \
		SPARK_STAGE_SERVING_SPEC_MAX, bk, 16384u, kv, sq)

#ifdef __cplusplus
}
#endif
