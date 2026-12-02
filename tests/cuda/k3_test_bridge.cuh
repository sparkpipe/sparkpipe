#include "tests/cuda/legacy_cpp_shims.cuh"
#pragma once

#if defined(SPARKPIPE_K3_FAST_H)
template<class Geometry>
static inline SparkGpuError K3ExpandedGatherPrefillSourcesLaunch(
	LmKvShardGatherView cache, uint32_t source_count, uint64_t source_stride, const uint8_t *values, uint64_t value_stride,
	const uint16_t *query_bf16, uint32_t heads, const uint32_t *sequence_of_row, const uint32_t *context_length,
	const uint32_t *row_position, float qk_scale, float *partials, uint64_t partial_rank_stride, uint32_t rows, SparkGpuStream stream)
{
	return K3ExpandedGatherPrefillSourcesLaunchC(Geometry::kSlotBytes, Geometry::kPageSlots, cache, source_count, source_stride, values, value_stride,
		query_bf16, heads, sequence_of_row, context_length, row_position, qk_scale, partials, partial_rank_stride, rows, stream);
}

template<class Geometry>
static inline SparkGpuError K3ExpandedGatherPrefillLaunch(
	LmKvShardGatherView cache, const uint8_t *values, const uint16_t *query_bf16, uint32_t heads,
	const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position,
	float qk_scale, float *partials, uint32_t rows, SparkGpuStream stream)
{
	return K3ExpandedGatherPrefillLaunchC(Geometry::kSlotBytes, Geometry::kPageSlots, cache, values, query_bf16, heads,
		sequence_of_row, context_length, row_position, qk_scale, partials, rows, stream);
}
#endif

#if defined(SPARKPIPE_K3_LAYER_H)
typedef LmKvGeometry<K3_GLOBAL_KV_SLOT_BYTES, K3_GLOBAL_KV_PAGE_SLOTS, true> K3GlobalKv;
typedef LmKvGeometry<K3_INDEX_KV_SLOT_BYTES, K3_INDEX_KV_PAGE_SLOTS, true> K3IndexKv;

template<class Format>
static inline int32_t K3LayerKda(const K3LayerBuffers *b, uint32_t rows, uint32_t sequences, uint32_t commit,
	uint16_t *partial_accumulate, uint32_t multiprocessors, SparkGpuStream stream)
{ return K3LayerKdaC(b, rows, sequences, commit, partial_accumulate, multiprocessors, stream); }

template<class Format, class Geometry>
static inline int32_t K3LayerMlaQuery(const K3LayerBuffers *b, uint32_t rows, uint32_t multiprocessors, SparkGpuStream stream)
{ return K3LayerMlaQueryC(b, rows, multiprocessors, stream); }

template<class Format, class Geometry>
static inline int32_t K3LayerMla(const K3LayerBuffers *b, uint32_t rows, uint32_t context, uint16_t *partial_accumulate, uint32_t multiprocessors, SparkGpuStream stream)
{ return K3LayerMlaC(b, rows, context, partial_accumulate, multiprocessors, stream); }

template<class Format>
static inline int32_t K3LayerLatentMoe(const K3LayerBuffers *b, uint32_t rows, uint32_t packed_rows, uint32_t multiprocessors, SparkGpuStream stream, uint32_t phase = 0u)
{ return K3LayerLatentMoeC(b, rows, packed_rows, multiprocessors, stream, phase); }

template<class Format>
static inline int32_t K3LayerDenseMlp(const K3LayerBuffers *b, uint32_t rows, uint32_t multiprocessors, SparkGpuStream stream)
{ return K3LayerDenseMlpC(b, rows, multiprocessors, stream); }

template<class Format>
static inline int32_t K3LayerSharedUp(const K3LayerBuffers *b, uint32_t rows, uint16_t *intermediate, uint32_t multiprocessors, SparkGpuStream stream)
{ return K3LayerSharedUpC(b, rows, intermediate, multiprocessors, stream); }

template<class Format>
static inline int32_t K3LayerSharedDown(const K3LayerBuffers *b, uint32_t rows, const uint16_t *intermediate, uint32_t multiprocessors, SparkGpuStream stream)
{ return K3LayerSharedDownC(b, rows, intermediate, multiprocessors, stream); }
#endif

#if defined(SPARKPIPE_K3_SLICE_H)
template<class Format, class Geometry>
static inline int32_t K3LaunchSlice(const K3LayerWeights *weights, const K3SliceState *state, K3LayerBuffers *buffers,
	uint32_t first_layer, uint32_t layer_count, uint32_t rows, uint32_t sequences, uint32_t commit,
	uint32_t packed_rows, uint32_t context, uint32_t multiprocessors, SparkGpuStream stream)
{ return K3LaunchSliceC(weights, state, buffers, first_layer, layer_count, rows, sequences, commit, packed_rows, context, multiprocessors, stream); }

template<class Format, class Geometry>
static inline int32_t K3LaunchSlicePair(const K3LayerWeights *weights, const K3SliceState *state, K3LayerBuffers *a, K3LayerBuffers *b,
	uint32_t first_layer, uint32_t layer_count, uint32_t rows_a, uint32_t rows_b, uint32_t commit, uint32_t multiprocessors, SparkGpuStream stream)
{ return K3LaunchSlicePairC(weights, state, a, b, first_layer, layer_count, rows_a, rows_b, commit, multiprocessors, stream); }

template<class Format>
static inline int32_t K3FoldAccepted(const K3LayerWeights *weights, const K3SliceState *state, K3LayerBuffers *buffers,
	uint32_t first_layer, uint32_t layer_count, uint32_t sequences, const uint32_t *verify_row_begin,
	const uint32_t *verify_row_indices, const uint32_t *accepted, uint32_t slab_rows, uint32_t multiprocessors, SparkGpuStream stream)
{ return K3FoldAcceptedC(weights, state, buffers, first_layer, layer_count, sequences, verify_row_begin, verify_row_indices, accepted, slab_rows, multiprocessors, stream); }
#endif

#if defined(SPARKPIPE_K3_STREAMED_H)
template<uint32_t HEADS, class Geometry = K3GlobalKv>
using K3StreamedHeadKv = LmKvGeometry<K3_STREAMED_HEAD_KV_SLOT_BYTES(HEADS), Geometry::kPageSlots, true>;

template<class Format>
static inline int32_t K3StreamedMoe(K3LayerBuffers *b, const K3LayerWeights *shards, uint32_t shard_count, uint32_t members,
	const K3StreamedJoin *join, float *latent_accumulator,
	uint32_t rows, uint32_t packed_rows, uint32_t multiprocessors, SparkGpuStream stream)
{ return K3StreamedMoeC(b, shards, shard_count, members, join, latent_accumulator, rows, packed_rows, multiprocessors, stream); }

template<class Format>
static inline int32_t K3StreamedKda(K3LayerBuffers *b, const K3LayerWeights *shards, const K3StreamedKdaState *states, uint32_t shard_count,
	uint16_t *partial, float *hidden_accumulator, uint32_t boundary, uint32_t rows, uint32_t sequences, uint32_t multiprocessors, SparkGpuStream stream)
{ return K3StreamedKdaC(b, shards, states, shard_count, partial, hidden_accumulator, boundary, rows, sequences, multiprocessors, stream); }

template<class Format>
static inline int32_t K3StreamedKdaNode(K3LayerBuffers *b, const K3LayerWeights *shards, const K3StreamedKdaState *states, uint32_t shard_count,
	const K3StreamedKdaExchange *x, uint16_t *partial, const K3StreamedJoin *join, uint32_t boundary, uint32_t rows, uint32_t multiprocessors, SparkGpuStream stream)
{ return K3StreamedKdaNodeC(b, shards, states, shard_count, x, partial, join, boundary, rows, multiprocessors, stream); }

template<class Format, class Geometry, uint32_t HEADS>
static inline int32_t K3StreamedMla(K3LayerBuffers *b, const K3LayerWeights *shards, uint32_t shard_count,
	const K3StreamedMlaScratch *scratch, uint16_t *partial, float *hidden_accumulator, uint32_t boundary, uint32_t rows, uint32_t key_count, uint32_t multiprocessors, SparkGpuStream stream)
{ return K3StreamedMlaC(HEADS, b, shards, shard_count, scratch, partial, hidden_accumulator, boundary, rows, key_count, multiprocessors, stream); }

template<class Format, class Geometry, uint32_t HEADS>
static inline int32_t K3StreamedMlaNode(K3LayerBuffers *b, const K3LayerWeights *shards, uint32_t shard_count,
	const K3StreamedMlaExchange *x, uint16_t *partial, const K3StreamedJoin *join, uint32_t boundary, uint32_t rows, uint32_t multiprocessors, SparkGpuStream stream)
{ return K3StreamedMlaNodeC(HEADS, b, shards, shard_count, x, partial, join, boundary, rows, multiprocessors, stream); }

template<class Format, class Geometry, uint32_t HEADS>
static inline int32_t K3StreamedSlice(K3LayerBuffers *b, const K3LayerWeights *weights, const K3StreamedKdaState *states, uint32_t shard_count,
	const K3StreamedKdaExchange *kda, const K3StreamedMlaExchange *mla, const K3StreamedJoin *join,
	uint32_t first_layer, uint32_t layer_count, uint16_t *partial, float *latent_accumulator, float *hidden_accumulator,
	uint32_t rows, uint32_t packed_rows, uint32_t multiprocessors, SparkGpuStream stream)
{ return K3StreamedSliceC(HEADS, b, weights, states, shard_count, kda, mla, join, first_layer, layer_count, partial, latent_accumulator, hidden_accumulator, rows, packed_rows, multiprocessors, stream); }
#endif
