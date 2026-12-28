#pragma once

#include <stdint.h>

#include "sparkpipe/spark_k3_llm_defines.h"

typedef struct SparkK3PoolSizing
{
	uint32_t first_layer;
	uint32_t layer_count;
	uint32_t mla_layer_count;
	uint32_t kda_layer_count;
	uint64_t kda_slot_bytes_per_sequence;
	uint64_t mla_bytes_per_token;
} SparkK3PoolSizing;

static inline uint32_t SparkK3IsMla(uint32_t layer_index)
{
	return SPARK_K3_MODEL_LAYER_IS_MLA(layer_index);
}

static inline uint32_t SparkK3SliceMla(uint32_t first_layer, uint32_t layer_count)
{
	uint32_t count = 0u;
	for (uint32_t layer = first_layer; layer < first_layer + layer_count; layer++)
		if (SparkK3IsMla(layer))
			count++;
	return count;
}

#define SPARK_K3_SLICE_NO_LAYER UINT32_MAX

typedef struct SparkK3SliceKindLayers
{
	uint32_t kda;
	uint32_t mla;
	uint32_t routed;
	uint32_t dense;
} SparkK3SliceKindLayers;

static inline void SparkK3SliceKinds(uint32_t first_layer,
	uint32_t layer_count, SparkK3SliceKindLayers *kinds)
{
	kinds->kda = SPARK_K3_SLICE_NO_LAYER;
	kinds->mla = SPARK_K3_SLICE_NO_LAYER;
	kinds->routed = SPARK_K3_SLICE_NO_LAYER;
	kinds->dense = SPARK_K3_SLICE_NO_LAYER;
	for (uint32_t layer = first_layer; layer < first_layer + layer_count; layer++) {
		if (SparkK3IsMla(layer)) {
			if (kinds->mla == SPARK_K3_SLICE_NO_LAYER)
				kinds->mla = layer;
		} else if (kinds->kda == SPARK_K3_SLICE_NO_LAYER) {
			kinds->kda = layer;
		}
		if (layer < SPARK_K3_MODEL_FIRST_ROUTED_LAYER) {
			if (kinds->dense == SPARK_K3_SLICE_NO_LAYER)
				kinds->dense = layer;
		} else if (kinds->routed == SPARK_K3_SLICE_NO_LAYER) {
			kinds->routed = layer;
		}
	}
}

static inline void SparkK3SlicePool(uint32_t first_layer,
	uint32_t layer_count, SparkK3PoolSizing *sizing)
{
	uint32_t mla = SparkK3SliceMla(first_layer, layer_count);
	uint32_t kda = layer_count - mla;
	const uint64_t kda_state_per_layer = SPARK_K3_MODEL_KDA_STATE_BYTES_PER_LAYER;
	const uint64_t kda_conv_per_layer = SPARK_K3_MODEL_KDA_CONV_WINDOW_BYTES_PER_LAYER;
	const uint64_t mla_entry_per_layer =
		(uint64_t)SPARK_K3_MODEL_MLA_CACHE_TOKEN_ELEMENTS * SPARK_K3_KV_BYTES_PER_SCALAR;
	sizing->first_layer = first_layer;
	sizing->layer_count = layer_count;
	sizing->mla_layer_count = mla;
	sizing->kda_layer_count = kda;
	sizing->kda_slot_bytes_per_sequence = (uint64_t)kda * (kda_state_per_layer + kda_conv_per_layer);
	sizing->mla_bytes_per_token = (uint64_t)mla * mla_entry_per_layer;
}

#define SPARK_K3_SLOT_POOL_STATE 0u
#define SPARK_K3_SLOT_POOL_Q_WINDOW 1u
#define SPARK_K3_SLOT_POOL_K_WINDOW 2u
#define SPARK_K3_SLOT_POOL_V_WINDOW 3u
#define SPARK_K3_SLOT_POOLS 4u
#define SPARK_K3_SLOT_RESET_SPANS_MAX \
	(SPARK_K3_MODEL_KDA_LAYER_COUNT * SPARK_K3_SLOT_POOLS)

typedef struct SparkK3SlotResetSpan
{
	uint32_t pool;
	uint64_t offset;
	uint64_t bytes;
} SparkK3SlotResetSpan;

typedef struct SparkK3KdaRankLayout
{
	uint32_t heads;
	uint64_t state_slot_bytes;
	uint64_t qk_window_slot_bytes;
	uint64_t v_window_slot_bytes;
} SparkK3KdaRankLayout;

static inline uint32_t SparkK3KdaLayout(uint32_t tp_degree, SparkK3KdaRankLayout *layout)
{
	const uint64_t kernel = SPARK_K3_MODEL_KDA_CONV_KERNEL;
	const uint64_t scalar = SPARK_K3_KV_BYTES_PER_SCALAR;
	if (layout == 0 || tp_degree == 0u || SPARK_K3_MODEL_KDA_HEAD_COUNT % tp_degree != 0u)
		return 0u;
	layout->heads = SPARK_K3_MODEL_KDA_HEAD_COUNT / tp_degree;
	layout->state_slot_bytes = (uint64_t)layout->heads *
		SPARK_K3_MODEL_KDA_HEAD_KEY_DIMENSION *
		SPARK_K3_MODEL_KDA_HEAD_VALUE_DIMENSION *
		SPARK_K3_MODEL_KDA_STATE_ELEMENT_BYTES;
	layout->qk_window_slot_bytes = (uint64_t)layout->heads *
		SPARK_K3_MODEL_KDA_HEAD_KEY_DIMENSION * kernel * scalar;
	layout->v_window_slot_bytes = (uint64_t)layout->heads *
		SPARK_K3_MODEL_KDA_HEAD_VALUE_DIMENSION * kernel * scalar;
	return 1u;
}

typedef struct SparkK3RankStateBytes
{
	uint64_t kda_state;
	uint64_t kda_windows;
	uint64_t total;
} SparkK3RankStateBytes;

static inline uint32_t SparkK3StateBytes(uint32_t kda_layer_count,
	uint32_t sequences, uint32_t tp_degree, SparkK3RankStateBytes *bytes)
{
	SparkK3KdaRankLayout layout;
	if (bytes == 0 || sequences == 0u || SparkK3KdaLayout(tp_degree, &layout) == 0u)
		return 0u;
	bytes->kda_state = (uint64_t)kda_layer_count * sequences * layout.state_slot_bytes;
	bytes->kda_windows = (uint64_t)kda_layer_count * sequences *
		(2u * layout.qk_window_slot_bytes + layout.v_window_slot_bytes);
	bytes->total = bytes->kda_state + bytes->kda_windows;
	return 1u;
}

typedef struct SparkK3ResetSpec
{
	uint32_t kda_layer_count;
	uint32_t sequences;
	uint32_t tp_degree;
	uint32_t slot;
} SparkK3ResetSpec;

static inline uint32_t SparkK3ResetSpans(
	SparkK3ResetSpec spec, SparkK3SlotResetSpan *spans, uint32_t capacity)
{
	SparkK3KdaRankLayout layout;
	uint64_t state_layer;
	uint64_t qk_layer;
	uint64_t v_layer;
	uint32_t count = 0u;
	if (spans == 0 || spec.sequences == 0u || spec.slot >= spec.sequences)
		return 0u;
	if (SparkK3KdaLayout(spec.tp_degree, &layout) == 0u ||
		spec.kda_layer_count > SPARK_K3_MODEL_KDA_LAYER_COUNT ||
		capacity < spec.kda_layer_count * SPARK_K3_SLOT_POOLS)
		return 0u;
	state_layer = (uint64_t)spec.sequences * layout.state_slot_bytes;
	qk_layer = (uint64_t)spec.sequences * layout.qk_window_slot_bytes;
	v_layer = (uint64_t)spec.sequences * layout.v_window_slot_bytes;
	for (uint32_t layer = 0u; layer < spec.kda_layer_count; layer++) {
		spans[count].pool = SPARK_K3_SLOT_POOL_STATE;
		spans[count].offset = (uint64_t)layer * state_layer + (uint64_t)spec.slot * layout.state_slot_bytes;
		spans[count++].bytes = layout.state_slot_bytes;
		spans[count].pool = SPARK_K3_SLOT_POOL_Q_WINDOW;
		spans[count].offset = (uint64_t)layer * qk_layer + (uint64_t)spec.slot * layout.qk_window_slot_bytes;
		spans[count++].bytes = layout.qk_window_slot_bytes;
		spans[count].pool = SPARK_K3_SLOT_POOL_K_WINDOW;
		spans[count].offset = (uint64_t)layer * qk_layer + (uint64_t)spec.slot * layout.qk_window_slot_bytes;
		spans[count++].bytes = layout.qk_window_slot_bytes;
		spans[count].pool = SPARK_K3_SLOT_POOL_V_WINDOW;
		spans[count].offset = (uint64_t)layer * v_layer + (uint64_t)spec.slot * layout.v_window_slot_bytes;
		spans[count++].bytes = layout.v_window_slot_bytes;
	}
	return count;
}

#define SparkK3LayerIsMla SparkK3IsMla
#define SparkK3MlaLayersInSlice SparkK3SliceMla
#define SparkK3SliceKindLayersFor SparkK3SliceKinds
#define SparkK3PoolSizingForSlice SparkK3SlicePool
#define SparkK3KdaRankLayoutFor SparkK3KdaLayout
#define SparkK3RankStateBytesFor SparkK3StateBytes
#ifdef __cplusplus
#define SparkK3SlotResetSpans(kda_layers, seqs, tp_deg, slot_idx, spans_out, cap) \
	SparkK3ResetSpans(SparkK3ResetSpec{(kda_layers), (seqs), (tp_deg), (slot_idx)}, (spans_out), (cap))
#else
#define SparkK3SlotResetSpans(kda_layers, seqs, tp_deg, slot_idx, spans_out, cap) \
	SparkK3ResetSpans((SparkK3ResetSpec){(kda_layers), (seqs), (tp_deg), (slot_idx)}, (spans_out), (cap))
#endif
