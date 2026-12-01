#pragma once

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/launch.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_expert_planes.h"
#include "sparkpipe/spark_kv_shard.h"
#include "sparkpipe/spark_rope_plan.h"
#include "sparkpipe/spark_row_layout.h"
#include "sparkpipe/spark_stage_runner_model.h"
#include "sparkpipe/spark_tp_device_collective.h"
#include "sparkpipe/spark_weight_codec.h"
#include "sparkpipe/spark_weightd_lazy_pack.h"
#include "sparkpipe/spark_weightd_manifest.h"
#include "inference/runner/stage_model_gpu.h"
#include "sparkpipe/spark_glm52_family.h"
#include "sparkpipe/spark_glm52_stagepack.h"
#include "inference/kernels/attn.cuh"
#include "inference/kernels/attn_prefill.cuh"
#include "inference/kernels/attn_shard.cuh"
#include "inference/kernels/attn_shard_prefill.cuh"
#include "inference/kernels/attn_split.h"
#include "inference/kernels/formats/bf16.h"
#include "inference/kernels/head.cuh"
#include "inference/kernels/index_score.cuh"
#include "inference/kernels/index_select.cuh"
#include "inference/kernels/index_shard.cuh"
#include "inference/kernels/kv.cuh"
#include "inference/kernels/kv_shard.cuh"
#include "inference/kernels/norm.cuh"
#include "inference/kernels/project.cuh"
#include "inference/kernels/project_chain.cuh"
#include "inference/kernels/route.cuh"
#include "inference/kernels/skinny.cuh"
#include "inference/kernels/stream_gemm.cuh"
#include "inference/kernels/topk.cuh"
#include "inference/kernels/topk_exact.cuh"
#include "inference/kernels/topk_exact_plan.h"
#include "inference/kernels/topk_warp.cuh"
#include "inference/kernels/weight_codec.h"
#include "glm52_row_shard.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_glm52_embedded.h"

#ifdef __cplusplus
#define GLM_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define GLM_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

#define GLM_THREADS 256u
#define GLM_PAGE_SLOTS 64u
#define GLM_GRANULE 8u
#define GLM_TILE_N 128u
#define GLM_TILE_STAGES 2u
#define GLM_TILE_WARPS 8u
#define GLM_STREAM_EXPERT_ROWS 256u
#define GLM_STREAM_EXPERT_BF16_ROWS 512u
#define GLM_STREAM_EXPERT_W2_ROWS 128u
#define GLM_CANDIDATE_BYTES 8u
#define GLM_SCATTER_ROWS 256u
#define GLM_PREFILL_HEADS 4u
#define GLM_PREFILL_QUERIES 32u
#define GLM_PREFILL_BLOCK_ROWS (GLM_PREFILL_QUERIES / GLM_PREFILL_HEADS)
#define GLM_PREFILL_SPANS 8u
#define GLM_PREFILL_TABLE_BLOCKS(rows) (((rows) + GLM_PREFILL_BLOCK_ROWS - 1u) / GLM_PREFILL_BLOCK_ROWS + GLM_PREFILL_SPANS)
#define GLM_PLAN_ARRAYS 3u
#define GLM_PLAN_WORDS 2u
#define GLM_DIGESTS 1u
#define GLM_DIGEST_WORDS (3u * GLM_DIGESTS)
#define GLM_ERROR_WORDS 6u
#define GLM_SPLIT_THRESHOLD 64u
#define GLM_TENSOR_KINDS SPARK_GLM52_STAGEPACK_TENSOR_KIND_COUNT
#define GLM_MAX_TENSORS 2048u
#define GLM_MAX_LAYERS 128u

typedef struct GlmConfig
{
	uint32_t tp_degree, index_layers, linear_codec, expert_codec;
	uint32_t hidden, layers, first_routed, vocab, heads, latent, rope, nope, value, query_a, selected, max_positions;
	uint32_t index_heads, index_dim, experts, top_k, expert_inter, dense_inter;
	uint32_t query_gate, query_concat, norm_gate_rank, expert_groups, top_groups, rope_original_positions;
	uint32_t norm_round_first, rope_rounded_terms;
	LmRopePairing index_pairing;
	float rms_epsilon, index_epsilon, index_scale, rope_theta, qk_scale, routed_scale, rope_factor, rope_beta_fast, rope_beta_slow;
	uint32_t (*full_indexer)(uint32_t layer);
	const SparkGlm52StagePackGeometry *(*pack_geometry)(void);
	const char *tag, *report_tag, *weightd_model, *revision, *contract;
} GlmConfig;

typedef struct GlmLinearWeight { const uint8_t *weight; const float *scale; } GlmLinearWeight;

typedef struct GlmLayer
{
	const uint16_t *attn_norm, *q_a_norm, *kv_a_norm, *kv_b_key, *kv_b_value, *post_norm;
	const uint16_t *index_head, *index_norm_weight, *index_norm_bias, *router;
	const uint16_t *attn_gate_down, *attn_gate_up, *post_gate_down, *post_gate_up;
	const float *router_bias;
	GlmLinearWeight q_a, q_b, kv_a, o_proj, index_q, index_k, dense_gate_up, dense_down, shared_gate_up, shared_down;
	uint64_t up_gate_payload, up_gate_scale, down_payload, down_scale;
	uint32_t index_ordinal;
} GlmLayer;

typedef struct GlmBuffers
{
	const GlmConfig *cfg;
	uint32_t tp_degree, tp_rank, row_exact, attn_heads, q_b_rows, attn_output_columns;
	uint32_t dense_gate_up_rows, dense_intermediate, expert_w1_rows, expert_intermediate, shared_gate_up_rows, shared_intermediate;
	const GlmLayer *weights;
	const void *expert_w1_weight, *expert_w1_scale, *expert_w2_weight, *expert_w2_scale;
	uint16_t *hidden_bf16, *residual_bf16, *normed_bf16, *q_compressed_bf16, *q_input_bf16;
	uint32_t prenormed;
	const float *rope_table;
	uint16_t *q_bf16, *query_latent_bf16, *query_rope_bf16, *index_query_bf16, *index_key_bf16;
	float *index_head_weight, *router_logits, *selection_scores, *gate_bottleneck, *route_weight;
	uint16_t *kv_slot_bf16, *attention_latent_bf16, *attention_value_bf16, *attention_out_bf16;
	uint16_t *gate_up_bf16, *intermediate_bf16, *expert_out_bf16, *shared_out_bf16;
	uint32_t *route_expert, *route_fault, *route_source_token, *route_packed_row, *group_row_offset, *group_tile_prefix_w1, *group_tile_prefix_w2;
	LmKvView cache, index_cache, cache_gathered;
	const uint32_t *sequence_of_row, *context_length, *positions, *row_positions, *slots, *fork_positions, *slot_offsets;
	uint32_t *selected_positions, selected_position_count;
	uint64_t selection_floats, prefill_union_entries, topk_scratch_entries;
	uint32_t *prefill_union_positions, *prefill_union_counts, *topk_scratch_positions;
	uint8_t *prefill_union_masks;
	float *topk_scratch_values;
	uint32_t single_sequence_rows, prefill_table_blocks;
	const uint32_t *prefill_block_table;
	uint16_t *projection_gather_bf16, *projection_local_bf16;
	SparkKvShard kv_shard;
	LmKvShardView cache_shard, index_shard;
	uint8_t *kv_gather_latent_pack, *kv_gather_latent_tail;
	uint32_t *kv_select_local, kv_select_keep, kv_select_rows, kv_gather_old_keys;
	uint64_t *kv_select_candidates;
	const uint32_t *kv_gather_sequences, *kv_gather_offset, *kv_gather_old_bound, *kv_gather_rows_zero, *kv_gather_context_word;
	unsigned long long *kv_gather_digest;
	uint16_t *shard_send_bf16;
	const uint16_t *shard_received_bf16;
	uint64_t shard_candidate_offset, shard_rank_stride_bytes, shard_partial_stride, shard_coop_floats;
	float *shard_partials, *shard_partials_received;
	uint32_t *shard_split_done, shard_split_done_count, *index_bitmaps, index_bitmap_words, index_bitmap_rows;
	LmKvAccessError *index_error;
} GlmBuffers;

typedef struct GlmWave
{
	uint32_t first, rows, context, ordered, exact, gather, old_bound;
	uint32_t query_units, indexing_units, partial_units, select_keep, select_slice, select_rows;
	uint64_t candidate_offset;
	SparkKvShardSectionLayout latent;
} GlmWave;

typedef struct GlmRegime { const uint32_t *positions; uint32_t max_positions, selected; } GlmRegime;

typedef struct GlmState
{
	CudaStageState base;
	const GlmConfig *cfg;
	SparkGpuStageSpec spec;
	uint32_t heads, scatter_rows, max_positions, selection_rows, entry_count;
	uint64_t topk_entries, union_entries, file_bytes, latent_bytes, tail_slot;
	uint32_t query_units_max, indexing_units_max, partial_units_max, select_rows_max;
	SparkGlm52StagePackHeader header;
	SparkGlm52StagePackEntry entries[GLM_MAX_TENSORS];
	SparkKvShard shard;
	SparkKvShardSectionLayout latent_max;
	GlmLayer layers[GLM_MAX_LAYERS];
	uint64_t w1_offset[GLM_MAX_LAYERS], w2_offset[GLM_MAX_LAYERS];
	const uint16_t *final_norm;
	uint16_t *hidden, *residual, *normed, *row_share, *row_normed, *q_compressed, *q_input, *q, *query_latent, *query_rope;
	uint16_t *index_query, *index_key, *kv_slot, *attention_latent, *attention_value, *attention_out;
	uint16_t *projection_local, *projection_gather, *gate_up, *intermediate, *expert_out, *shared_out, *shard_send, *shard_received, *tap_slab;
	float *rope_table, *index_head, *router_logits, *selection_scores, *gate_bottleneck, *topk_values, *route_weight, *shard_partials, *shard_partials_received;
	uint32_t *selected, *topk_positions, *route_expert, *route_fault, *route_source, *route_packed;
	uint32_t *group_offset, *tile_prefix_w1, *tile_prefix_w2, *positions, *wave_slots, *order, *padded_positions, *padded_slots;
	uint32_t *context_lengths, *block_table, *union_positions, *union_counts, *shard_split_done, shard_split_done_count;
	uint8_t *union_masks, *latent_pack, *latent_pool, *kv_pool, *index_pool;
	uint32_t *index_bitmaps, *latent_remap, *select_local, *select_merged, *rows_zero, *plan;
	uint64_t *select_candidates, *select_received, shard_coop_floats, kv_layer_stride, index_layer_stride, steps, waves, gather_waves, tap_stride;
	unsigned long long *digest;
	uint32_t *host_order, *host_positions, *host_slots, *host_staging;
	LmKvAccessError *error_words, *error_device;
	const uint32_t *page_table;
	uint32_t page_table_stride, pool_page_count, sequence_count, taps;
	int16_t tap_output[GLM_MAX_LAYERS];
} GlmState;

typedef struct GlmFrame
{
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
	uint32_t ordered, exact, first;
	GlmRegime regime;
	GlmWave wave;
	uint16_t *hidden;
	const uint32_t *positions, *slots;
	GlmBuffers b;
} GlmFrame;

static inline uint64_t GlmGcdU64(uint64_t a, uint64_t b) { while ( b != 0u ) { uint64_t t = a % b; a = b; b = t; } return a; }
static inline uint32_t Glm52TileShift(uint32_t tm) { return tm == 64u ? 6u : (tm == 32u ? 5u : 4u); }
static inline uint32_t Glm52MoePersistentBlocks(uint32_t sms, uint32_t sh) { return sh <= 49152u ? sms * 2u : sms; }
static inline uint32_t GlmSlot(const GlmConfig *c) { return c->latent + c->rope; }
static inline uint32_t GlmSlotBytes(const GlmConfig *c) { return GlmSlot(c) * 2u; }
static inline uint32_t GlmIndexQuery(const GlmConfig *c) { return c->index_heads * c->index_dim; }
static inline uint64_t GlmUnitBytes(const GlmConfig *c) { return (uint64_t)c->hidden * 2u; }
static inline uint32_t GlmSlotAlign(const GlmConfig *c) { return (uint32_t)(GlmSlotBytes(c) / GlmGcdU64(GlmUnitBytes(c), GlmSlotBytes(c))); }
static inline uint32_t GlmPartialFloats(const GlmConfig *c) { return c->latent + 2u; }
static inline uint32_t GlmQueryHead(const GlmConfig *c) { return c->nope + c->rope + c->query_gate; }
static inline uint32_t GlmQueryInput(const GlmConfig *c) { return c->query_concat != 0u ? 2u * c->query_a : c->query_a; }
static inline uint32_t GlmMlpScratchInter(const GlmConfig *c) { return c->top_k * c->expert_inter > c->dense_inter ? c->top_k * c->expert_inter : c->dense_inter; }
static inline uint32_t GlmRopeTable(const GlmConfig *c) { return c->rope_factor > 1.0f ? 1u : 0u; }
static inline uint32_t GlmKvPageBytes(const GlmConfig *c) { return GlmSlotBytes(c) * GLM_PAGE_SLOTS * c->layers; }
static inline uint32_t GlmIndexKvSlotBytes(const GlmConfig *c) { return c->index_dim * 2u; }
static inline uint32_t GlmIndexKvPageBytes(const GlmConfig *c) { return GlmIndexKvSlotBytes(c) * GLM_PAGE_SLOTS; }
static inline uint32_t GlmFullIndexerC(const GlmConfig *c, uint32_t layer) { return c->full_indexer(layer); }
static inline uint32_t GlmLinearScaledC(const GlmConfig *c) { return LmWeightCodecScaleEncodingC(c->linear_codec) != LM_SCALE_ENCODING_NONE ? 1u : 0u; }
static inline uint32_t GlmExpertScaledC(const GlmConfig *c) { return LmWeightCodecScaleEncodingC(c->expert_codec) != LM_SCALE_ENCODING_NONE ? 1u : 0u; }
static inline uint32_t GlmStreamExpertW1RowsC(const GlmConfig *c)
{
	const uint32_t mg = (LM_SKINNY_GROUPED_MAX_MEAN_ROWS * c->experts) / c->top_k;
	const uint32_t t = c->expert_codec == SPARK_WEIGHT_CODEC_BF16 ? GLM_STREAM_EXPERT_BF16_ROWS : GLM_STREAM_EXPERT_ROWS;
	return t <= mg + 1u ? t : mg + 1u;
}

static inline void GlmProjectionSlice(uint32_t total, uint32_t tp_degree, uint32_t tp_rank, uint32_t *first, uint32_t *count)
{
	const uint32_t g = total / GLM_GRANULE, base = g / tp_degree, extra = g % tp_degree;
	*count = GLM_GRANULE * (base + (tp_rank < extra ? 1u : 0u));
	*first = GLM_GRANULE * (tp_rank * base + (tp_rank < extra ? tp_rank : extra));
}
static inline uint32_t GlmProjectionSliceMax(uint32_t total, uint32_t tp_degree) { return GLM_GRANULE * ((total / GLM_GRANULE + tp_degree - 1u) / tp_degree); }
static inline uint32_t GlmProjectionSliceWidthC(const GlmConfig *c, uint32_t d) { return GlmProjectionSliceMax(c->query_a, d) + GlmProjectionSliceMax(GlmSlot(c), d); }
static inline uint32_t GlmUnitsC(const GlmConfig *c, uint64_t bytes) { const uint64_t u = GlmUnitBytes(c); return (uint32_t)((bytes + u - 1u) / u); }
static inline uint32_t GlmShardIndexingC(const GlmConfig *c, uint32_t layer, uint32_t ctx) { return GlmFullIndexerC(c, layer) != 0u && ctx > c->selected ? 1u : 0u; }
static inline uint32_t GlmShardKeepC(const GlmConfig *c, SparkKvShard sh, uint32_t ctx) { const uint32_t s = SparkKvShardGatherKeys(sh, ctx); return s < c->selected ? s : c->selected; }
static inline uint32_t GlmIndexerChunkRows(uint64_t sf, uint32_t rows, uint32_t stride) { const uint64_t f = sf / stride; return f < rows ? (uint32_t)f : rows; }

static inline int32_t GlmLaunched(void)
{
	if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t GlmSkinnyC(LmWeightFormat fmt, const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *ob, float *of,
	uint32_t rows, uint32_t k, uint32_t n, uint32_t os, uint32_t oc, SparkGpuStream s,
	const uint32_t *ss, const uint32_t *scl, const uint32_t *sp, uint32_t sm)
{
	LmSkinnyArguments a;
	memset(&a, 0, sizeof(a));
	a.weight = (const uint8_t *)w; a.activation = act; a.output_bf16 = ob; a.output_f32 = of; a.scale = sc;
	a.rows = rows; a.input_dimension = k; a.output_dimension = n; a.output_row_stride = os != 0u ? os : n; a.output_column_offset = oc;
	a.skip_sequence_of_row = ss; a.skip_context_length = scl; a.skip_row_position = sp; a.skip_max_context = sm;
	return LmSkinnyLaunchC(fmt, &a, s, 1u, 1u);
}

static inline int32_t GlmExactLinearLaunchC(LmWeightFormat fmt, const uint16_t *act, const void *w, const float *sc, uint16_t *ob, float *of,
	uint32_t rows, uint32_t k, uint32_t n, uint32_t os, uint32_t oc, uint32_t allow_split, SparkGpuStream stream)
{
	const uint32_t is_fp8 = fmt == LM_FMT_FP8 ? 1u : 0u, elems = is_fp8 ? 16u : 8u;
	if ( !LmIsAligned16(act) || !LmIsAligned16(w) || (k % elems) != 0u ) return LM_LAUNCH_ERR_SHAPE;
	const uint32_t stride = os != 0u ? os : n, chunks = k / elems, use_f32 = of != 0 ? 1u : 0u;
	if ( allow_split != 0u && n <= LM_SKINNY_SPLIT_MAX_OUTPUTS && chunks >= LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES )
	{
		const uint32_t bn = is_fp8 ? 2u : 4u, gx = (n + bn - 1u) / bn, gy = (rows + 7u) / 8u;
		const SparkGpuError e = is_fp8
			? Glm52Skl2_glm52_exact_split_fp8_256(gx, gy, 1u, 0u, 1u, stream, w, sc, act, ob, of, rows, k, n, stride, oc, use_f32)
			: Glm52Skl2_glm52_exact_split_bf16_256(gx, gy, 1u, 0u, 1u, stream, w, act, ob, of, rows, k, n, stride, oc, use_f32);
		return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	if ( chunks < 8u ) return LM_LAUNCH_ERR_SHAPE;
	const uint32_t gx = (n + 3u) / 4u, gy = (rows + 63u) / 64u;
	SparkGpuError e;
	if ( is_fp8 )
		e = chunks >= 32u ? Glm52Skl2_glm52_exact_linear_fp8_l32_r8(gx, gy, 1u, 0u, 1u, stream, w, sc, act, ob, of, rows, k, n, stride, oc, use_f32)
			: (chunks >= 16u ? Glm52Skl2_glm52_exact_linear_fp8_l16_r4(gx, gy, 1u, 0u, 1u, stream, w, sc, act, ob, of, rows, k, n, stride, oc, use_f32)
			: Glm52Skl2_glm52_exact_linear_fp8_l8_r2(gx, gy, 1u, 0u, 1u, stream, w, sc, act, ob, of, rows, k, n, stride, oc, use_f32));
	else
		e = chunks >= 32u ? Glm52Skl2_glm52_exact_linear_bf16_l32_r8(gx, gy, 1u, 0u, 1u, stream, w, act, ob, of, rows, k, n, stride, oc, use_f32)
			: (chunks >= 16u ? Glm52Skl2_glm52_exact_linear_bf16_l16_r4(gx, gy, 1u, 0u, 1u, stream, w, act, ob, of, rows, k, n, stride, oc, use_f32)
			: Glm52Skl2_glm52_exact_linear_bf16_l8_r2(gx, gy, 1u, 0u, 1u, stream, w, act, ob, of, rows, k, n, stride, oc, use_f32));
	return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline GlmLinearWeight GlmLinearRowsC(const GlmConfig *c, GlmLinearWeight w, uint32_t first_row, uint32_t k)
{
	const LmFormatMeta t = LmFormatInfo(LmWeightCodecFormatC(c->linear_codec));
	w.weight += (uint64_t)first_row * k * t.stored_bits / 8u;
	if ( GlmLinearScaledC(c) != 0u ) w.scale += (uint64_t)first_row * ((k + t.scale_group - 1u) / t.scale_group);
	return w;
}

static inline LmScaleTensor GlmLinearScaleC(const GlmConfig *c, GlmLinearWeight w, uint32_t k, uint32_t n)
{
	return LmWeightCodecScaleTensorC(c->linear_codec, w.scale, 1u, n, k);
}

static inline int32_t GlmLinearBf16Into(const uint16_t *act, const void *w, uint16_t *ob, float *of, uint32_t rows,
	uint32_t k, uint32_t n, uint32_t os, uint32_t oc, uint32_t sms, uint32_t row_exact, SparkGpuStream stream, uint32_t force_stream)
{
	if ( !act || !w || (ob == 0) == (of == 0) || !rows || !k || !n || !sms ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( row_exact != 0u && rows > LM_SKINNY_ROWS_WIDE )
	{
		const int32_t st = GlmExactLinearLaunchC(LM_FMT_BF16, act, w, 0, ob, of, rows, k, n, os, oc, 1u, stream);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
	}
	if ( (rows <= LM_SKINNY_ROWS_WIDE && force_stream == 0u) || row_exact != 0u )
		return GlmSkinnyC(LM_FMT_BF16, w, LmScaleTensorNone(), act, ob, of, rows, k, n, os, oc, stream, 0, 0, 0, 0u);
	return LmStreamGemmDenseC(LM_FMT_BF16, w, LmScaleTensorNone(), act, ob, of, rows, k, n, os, oc, sms, stream);
}

static inline int32_t GlmLinearC(const GlmConfig *c, const uint16_t *act, GlmLinearWeight w, uint16_t *out, uint32_t rows,
	uint32_t k, uint32_t n, uint32_t os, uint32_t oc, uint32_t sms, uint32_t row_exact, SparkGpuStream stream, uint32_t force_stream)
{
	const LmWeightFormat fmt = LmWeightCodecFormatC(c->linear_codec);
	const LmScaleTensor sc = GlmLinearScaleC(c, w, k, n);
	const uint32_t scaled = GlmLinearScaledC(c);
	if ( !act || !w.weight || (scaled != 0u && !w.scale) || !out || !rows || !k || !n || !sms ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( row_exact != 0u && rows > LM_SKINNY_ROWS_WIDE && (c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 || c->linear_codec == SPARK_WEIGHT_CODEC_BF16) )
	{
		const int32_t st = GlmExactLinearLaunchC(fmt, act, w.weight, scaled ? w.scale : 0, out, 0, rows, k, n, os, oc, 1u, stream);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
	}
	if ( (rows <= LM_SKINNY_ROWS_WIDE && force_stream == 0u) || row_exact != 0u )
		return GlmSkinnyC(fmt, w.weight, sc, act, out, 0, rows, k, n, os, oc, stream, 0, 0, 0, 0u);
	return LmStreamGemmDenseC(fmt, w.weight, sc, act, out, 0, rows, k, n, os, oc, sms, stream);
}

static inline void GlmFusedResidualNorm(const GlmConfig *c, uint32_t rows, SparkGpuStream stream,
	const uint16_t *in, const uint16_t *res, const uint16_t *w, uint16_t *res_out, uint16_t *out)
{
	if ( c->norm_round_first != 0u )
		(void)NormSkl2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, in, res, w, res_out, out, c->hidden, c->hidden, c->rms_epsilon);
	else
		(void)NormSkl2_fused_residual_rmsnorm_bf16_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, in, res, w, res_out, out, c->hidden, c->hidden, c->rms_epsilon);
}

static inline int32_t GlmNormGateC(const GlmConfig *c, uint16_t *rows_bf16, const uint16_t *down, const uint16_t *up, float *bn, uint32_t rows, SparkGpuStream stream)
{
	if ( c->norm_gate_rank != 0u && down != 0 && up != 0 && rows != 0u )
	{
		if ( !bn ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		if ( c->norm_gate_rank == 16u && (c->hidden & 7u) == 0u && LmIsAligned16(rows_bf16) && LmIsAligned16(down) && LmIsAligned16(up) )
		{
			const uint32_t ax = (c->hidden + GLM_THREADS - 1u) / GLM_THREADS, ry = rows <= 2u ? rows : (rows <= 4u ? 1u : (rows + 7u) / 8u);
			const SparkGpuError e1 = rows <= 2u
				? Glm52Skl2_glm52_low_rank_gate_down_r1(c->norm_gate_rank, ry, 1u, 0u, 1u, stream, rows_bf16, down, bn, rows, c->hidden)
				: (rows <= 4u
					? Glm52Skl2_glm52_low_rank_gate_down_r4(c->norm_gate_rank, ry, 1u, 0u, 1u, stream, rows_bf16, down, bn, rows, c->hidden)
					: Glm52Skl2_glm52_low_rank_gate_down_r8(c->norm_gate_rank, ry, 1u, 0u, 1u, stream, rows_bf16, down, bn, rows, c->hidden));
			const SparkGpuError e2 = rows <= 2u
				? Glm52Skl2_glm52_low_rank_gate_apply_r1(ax, ry, 1u, 0u, 1u, stream, rows_bf16, bn, up, rows, c->hidden)
				: (rows <= 4u
					? Glm52Skl2_glm52_low_rank_gate_apply_r4(ax, ry, 1u, 0u, 1u, stream, rows_bf16, bn, up, rows, c->hidden)
					: Glm52Skl2_glm52_low_rank_gate_apply_r8(ax, ry, 1u, 0u, 1u, stream, rows_bf16, bn, up, rows, c->hidden));
			if ( e1 != SPARK_GPU_SUCCESS || e2 != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return LM_LAUNCH_OK;
		}
		(void)NormSkl2_lm_low_rank_gate_down_pdl(c->norm_gate_rank, rows, 1u, 0u, 1u, stream, rows_bf16, down, bn, c->hidden, c->norm_gate_rank);
		(void)NormSkl2_lm_low_rank_gate_apply_pdl((c->hidden + 255u) / 256u, rows, 1u, 0u, 1u, stream, rows_bf16, bn, up, c->hidden, c->norm_gate_rank);
	}
	return GlmLaunched();
}

static inline int32_t GlmMoeMmaW1ActLaunchC(const GlmBuffers *b, uint32_t packed_rows, uint32_t sms, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	const uint32_t mean = (packed_rows + c->experts - 1u) / c->experts, tm = mean >= 22u ? 64u : (mean >= 10u ? 32u : 16u);
	if ( Glm52Skl2_glm52_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream, b->group_row_offset, b->group_tile_prefix_w1, Glm52TileShift(tm), 2u, c->experts) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( c->expert_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 )
	{
		const uint32_t sh = 3u * (tm * 256u + 16384u), bl = Glm52MoePersistentBlocks(sms, sh);
		const SparkGpuError e = tm == 64u
			? Glm52Skl2_glm52_moe_mma_w1_act_fp8_m64(bl, 1u, 1u, sh, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->group_tile_prefix_w1, b->route_source_token, b->intermediate_bf16, c->hidden, c->experts)
			: (tm == 32u
				? Glm52Skl2_glm52_moe_mma_w1_act_fp8_m32(bl, 1u, 1u, sh, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->group_tile_prefix_w1, b->route_source_token, b->intermediate_bf16, c->hidden, c->experts)
				: Glm52Skl2_glm52_moe_mma_w1_act_fp8_m16(bl, 1u, 1u, sh, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->group_tile_prefix_w1, b->route_source_token, b->intermediate_bf16, c->hidden, c->experts));
		if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else
	{
		const uint32_t sh = 3u * (tm * 128u + 16384u), bl = Glm52MoePersistentBlocks(sms, sh);
		const SparkGpuError e = tm == 64u
			? Glm52Skl2_glm52_moe_mma_w1_act_bf16_m64(bl, 1u, 1u, sh, 1u, stream, b->expert_w1_weight, b->normed_bf16, b->group_row_offset, b->group_tile_prefix_w1, b->route_source_token, b->intermediate_bf16, c->hidden, c->experts)
			: (tm == 32u
				? Glm52Skl2_glm52_moe_mma_w1_act_bf16_m32(bl, 1u, 1u, sh, 1u, stream, b->expert_w1_weight, b->normed_bf16, b->group_row_offset, b->group_tile_prefix_w1, b->route_source_token, b->intermediate_bf16, c->hidden, c->experts)
				: Glm52Skl2_glm52_moe_mma_w1_act_bf16_m16(bl, 1u, 1u, sh, 1u, stream, b->expert_w1_weight, b->normed_bf16, b->group_row_offset, b->group_tile_prefix_w1, b->route_source_token, b->intermediate_bf16, c->hidden, c->experts));
		if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}

static inline int32_t GlmMoeMmaW2LaunchSliceC(const GlmBuffers *b, uint32_t sms, uint32_t tm, uint32_t col_tile_begin, uint32_t slice_n_tiles, uint32_t stream_out, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	if ( c->expert_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 )
	{
		const uint32_t sh = 2u * (tm * 256u + 16384u), bl = Glm52MoePersistentBlocks(sms, sh);
		const SparkGpuError e = tm == 64u
			? Glm52Skl2_glm52_moe_mma_w2_k128_fp8_m64(bl, 1u, 1u, sh, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->group_tile_prefix_w2, b->expert_out_bf16, col_tile_begin * 128u, slice_n_tiles, stream_out, c->hidden, c->experts)
			: (tm == 32u
				? Glm52Skl2_glm52_moe_mma_w2_k128_fp8_m32(bl, 1u, 1u, sh, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->group_tile_prefix_w2, b->expert_out_bf16, col_tile_begin * 128u, slice_n_tiles, stream_out, c->hidden, c->experts)
				: Glm52Skl2_glm52_moe_mma_w2_k128_fp8_m16(bl, 1u, 1u, sh, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->group_tile_prefix_w2, b->expert_out_bf16, col_tile_begin * 128u, slice_n_tiles, stream_out, c->hidden, c->experts));
		if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else
	{
		const uint32_t sh = 2u * (tm * 128u + 16384u), bl = Glm52MoePersistentBlocks(sms, sh);
		const SparkGpuError e = tm == 64u
			? Glm52Skl2_glm52_moe_mma_w2_k128_bf16_m64(bl, 1u, 1u, sh, 1u, stream, b->expert_w2_weight, b->intermediate_bf16, b->group_row_offset, b->group_tile_prefix_w2, b->expert_out_bf16, col_tile_begin * 128u, slice_n_tiles, stream_out, c->hidden, c->experts)
			: (tm == 32u
				? Glm52Skl2_glm52_moe_mma_w2_k128_bf16_m32(bl, 1u, 1u, sh, 1u, stream, b->expert_w2_weight, b->intermediate_bf16, b->group_row_offset, b->group_tile_prefix_w2, b->expert_out_bf16, col_tile_begin * 128u, slice_n_tiles, stream_out, c->hidden, c->experts)
				: Glm52Skl2_glm52_moe_mma_w2_k128_bf16_m16(bl, 1u, 1u, sh, 1u, stream, b->expert_w2_weight, b->intermediate_bf16, b->group_row_offset, b->group_tile_prefix_w2, b->expert_out_bf16, col_tile_begin * 128u, slice_n_tiles, stream_out, c->hidden, c->experts));
		if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}

static inline int32_t GlmMoeMmaW2K128LaunchC(const GlmBuffers *b, uint32_t packed_rows, uint32_t sms, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	const uint32_t total_nt = c->hidden / 128u, mean = (packed_rows + c->experts - 1u) / c->experts;
	const uint32_t tm = mean >= 22u ? 64u : (mean >= 10u ? 32u : 16u);
	if ( Glm52Skl2_glm52_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream, b->group_row_offset, b->group_tile_prefix_w2, Glm52TileShift(tm), total_nt, c->experts) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return GlmMoeMmaW2LaunchSliceC(b, sms, tm, 0u, total_nt, 1u, stream);
}

static inline int32_t GlmMoeMmaW2K128SlicedFinalizeLaunchC(const GlmBuffers *b, uint32_t rows, uint32_t packed_rows, uint32_t sms, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	const uint32_t total_nt = c->hidden / 128u, mean = (packed_rows + c->experts - 1u) / c->experts;
	const uint32_t tm = mean >= 22u ? 64u : (mean >= 10u ? 32u : 16u);
	uint32_t snt = (uint32_t)((12u * 1024u * 1024u) / ((uint64_t)packed_rows * 128u * sizeof(uint16_t))), prev = 0u;
	if ( snt < 1u ) snt = 1u;
	if ( snt > total_nt ) snt = total_nt;
	for ( uint32_t ct = 0u; ct < total_nt; ct += snt )
	{
		const uint32_t cur = total_nt - ct < snt ? total_nt - ct : snt;
		if ( cur != prev )
		{
			if ( Glm52Skl2_glm52_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream, b->group_row_offset, b->group_tile_prefix_w2, Glm52TileShift(tm), cur, c->experts) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			prev = cur;
		}
		const int32_t st = GlmMoeMmaW2LaunchSliceC(b, sms, tm, ct, cur, 0u, stream);
		if ( st != LM_LAUNCH_OK ) return st;
		if ( Glm52Skl2_glm52_moe_finalize_add_slice_128((rows + 3u) / 4u, 1u, 1u, 0u, 1u, stream, b->expert_out_bf16, b->route_packed_row, b->route_weight,
			b->shared_out_bf16, b->hidden_bf16, rows, ct * 128u, cur * 128u, c->hidden) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LM_LAUNCH_OK;
}

static inline int32_t GlmPrefillQkvIndexMmaLaunchC(const GlmBuffers *b, GlmLinearWeight q_a, uint32_t q_count, GlmLinearWeight kv_a, uint32_t kv_count,
	uint32_t width, uint32_t query_max, uint32_t with_ik, uint32_t rows, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	const uint32_t is_fp8 = c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
	const uint32_t tm = rows >= 48u ? 64u : (rows >= 20u ? 32u : 16u), sh = 3u * (tm * (is_fp8 ? 256u : 128u) + 8192u);
	const uint32_t nt = (q_count + 63u) / 64u + (kv_count + 63u) / 64u + (with_ik != 0u ? (c->index_dim + 63u) / 64u : 0u);
	const uint32_t gy = (rows + tm - 1u) / tm;
	const uint8_t *ik_w = with_ik != 0u ? b->weights->index_k.weight : 0;
	const float *ik_s = with_ik != 0u ? b->weights->index_k.scale : 0;
	SparkGpuError e;
	if ( is_fp8 )
		e = tm == 64u ? Glm52Skl2_glm52_prefill_qkv_idx_fp8_m64(nt, gy, 1u, sh, 1u, stream, b->normed_bf16, q_a.weight, q_a.scale, q_count, kv_a.weight, kv_a.scale, kv_count, ik_w, ik_s, with_ik, c->index_dim, b->projection_local_bf16, width, query_max, b->index_key_bf16, rows, c->hidden)
			: (tm == 32u ? Glm52Skl2_glm52_prefill_qkv_idx_fp8_m32(nt, gy, 1u, sh, 1u, stream, b->normed_bf16, q_a.weight, q_a.scale, q_count, kv_a.weight, kv_a.scale, kv_count, ik_w, ik_s, with_ik, c->index_dim, b->projection_local_bf16, width, query_max, b->index_key_bf16, rows, c->hidden)
			: Glm52Skl2_glm52_prefill_qkv_idx_fp8_m16(nt, gy, 1u, sh, 1u, stream, b->normed_bf16, q_a.weight, q_a.scale, q_count, kv_a.weight, kv_a.scale, kv_count, ik_w, ik_s, with_ik, c->index_dim, b->projection_local_bf16, width, query_max, b->index_key_bf16, rows, c->hidden));
	else
		e = tm == 64u ? Glm52Skl2_glm52_prefill_qkv_idx_bf16_m64(nt, gy, 1u, sh, 1u, stream, b->normed_bf16, q_a.weight, q_a.scale, q_count, kv_a.weight, kv_a.scale, kv_count, ik_w, ik_s, with_ik, c->index_dim, b->projection_local_bf16, width, query_max, b->index_key_bf16, rows, c->hidden)
			: (tm == 32u ? Glm52Skl2_glm52_prefill_qkv_idx_bf16_m32(nt, gy, 1u, sh, 1u, stream, b->normed_bf16, q_a.weight, q_a.scale, q_count, kv_a.weight, kv_a.scale, kv_count, ik_w, ik_s, with_ik, c->index_dim, b->projection_local_bf16, width, query_max, b->index_key_bf16, rows, c->hidden)
			: Glm52Skl2_glm52_prefill_qkv_idx_bf16_m16(nt, gy, 1u, sh, 1u, stream, b->normed_bf16, q_a.weight, q_a.scale, q_count, kv_a.weight, kv_a.scale, kv_count, ik_w, ik_s, with_ik, c->index_dim, b->projection_local_bf16, width, query_max, b->index_key_bf16, rows, c->hidden));
	if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t GlmPrefillIndexHeadMmaLaunchC(const GlmConfig *c, const uint16_t *w, const uint16_t *act, float *out, uint32_t rows, SparkGpuStream stream)
{
	SparkGpuError e;
	if ( c->index_heads == 32u )
	{
		const uint32_t tm = rows >= 48u ? 64u : 32u, sh = 3u * (tm + 32u) * 128u, gx = (rows + tm - 1u) / tm;
		e = tm == 64u ? Glm52Skl2_glm52_prefill_idx_head_mma_64x32(gx, 1u, 1u, sh, 1u, stream, w, act, out, rows, c->hidden)
			: Glm52Skl2_glm52_prefill_idx_head_mma_32x32(gx, 1u, 1u, sh, 1u, stream, w, act, out, rows, c->hidden);
	}
	else
	{
		const uint32_t tm = rows >= 48u ? 64u : (rows >= 20u ? 32u : 16u), sh = 3u * (tm + c->index_heads) * 128u, gx = (rows + tm - 1u) / tm;
		e = tm == 64u ? Glm52Skl2_glm52_prefill_idx_head_mma_64x64(gx, 1u, 1u, sh, 1u, stream, w, act, out, rows, c->hidden)
			: (tm == 32u ? Glm52Skl2_glm52_prefill_idx_head_mma_32x64(gx, 1u, 1u, sh, 1u, stream, w, act, out, rows, c->hidden)
			: Glm52Skl2_glm52_prefill_idx_head_mma_16x64(gx, 1u, 1u, sh, 1u, stream, w, act, out, rows, c->hidden));
	}
	if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t GlmIndexerKeysC(const GlmBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream, uint32_t index_k_done)
{
	const GlmConfig *c = b->cfg;
	if ( index_k_done == 0u )
	{
		const int32_t st = GlmLinearC(c, b->normed_bf16, b->weights->index_k, b->index_key_bf16, rows, c->hidden, c->index_dim, c->index_dim, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
		if ( st != LM_LAUNCH_OK ) return st;
	}
	if ( (c->index_dim & 7u) == 0u && c->index_dim == 128u && c->rope == 64u &&
		LmIsAligned16(b->index_key_bf16) && LmIsAligned16(b->weights->index_norm_weight) && LmIsAligned16(b->weights->index_norm_bias) )
	{
		const uint32_t flags = (c->index_pairing == LM_ROPE_HALF_SPLIT ? 1u : 0u) | (GlmRopeTable(c) ? 2u : 0u) | (c->rope_rounded_terms ? 4u : 0u);
		if ( Glm52Skl2_glm52_index_key_norm_rope_store_32(rows, 1u, 1u, 0u, 1u, stream, b->index_key_bf16, b->weights->index_norm_weight, b->weights->index_norm_bias,
			b->positions, b->rope_table, &b->index_shard, b->sequence_of_row, b->slots != 0 ? b->slots : b->positions, log2f(c->rope_theta), c->index_epsilon, flags) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return LM_LAUNCH_OK;
	}
	(void)NormSkl2_lm_layer_norm_bf16_pdl(rows, 1u, 1u, 0u, 1u, stream, b->index_key_bf16, b->weights->index_norm_weight, b->weights->index_norm_bias, b->index_key_bf16, c->index_dim, c->index_dim, c->index_epsilon);
	if ( LmRopeLaunchC(c->index_pairing, GlmRopeTable(c), c->rope_rounded_terms ? LM_ROPE_ROUNDED_TERMS : LM_ROPE_FP32,
		b->index_key_bf16, b->positions, rows, c->index_dim, 0u, c->rope, c->rope_theta, b->rope_table, stream) != SPARK_GPU_SUCCESS ||
		LmKvShardStoreLaunchC(b->index_shard, b->index_key_bf16, b->sequence_of_row, b->slots != 0 ? b->slots : b->positions, rows, c->index_dim, GLM_PAGE_SLOTS, GlmIndexKvPageBytes(c), GlmIndexKvSlotBytes(c), stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return GlmLaunched();
}

static inline int32_t GlmIndexerQueryC(const GlmBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream, uint32_t dense_limit, uint32_t index_q_done)
{
	const GlmConfig *c = b->cfg;
	const uint32_t idx_q = GlmIndexQuery(c);
	const uint32_t idx_flags = (c->index_pairing == LM_ROPE_HALF_SPLIT ? 1u : 0u) | (GlmRopeTable(c) ? 2u : 0u) | (c->rope_rounded_terms ? 4u : 0u);
	int32_t status = LM_LAUNCH_OK;
	if ( dense_limit != 0u )
	{
		if ( index_q_done == 0u )
		{
			if ( (c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 || c->linear_codec == SPARK_WEIGHT_CODEC_BF16) && c->query_a % 128u == 0u && idx_q % 64u == 0u &&
				LmIsAligned16(b->weights->index_q.weight) && LmIsAligned16(b->q_compressed_bf16) )
			{
				SparkGpuError err;
				if ( b->single_sequence_rows == 0u && (rows <= 16u || b->row_exact != 0u) )
					err = c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3
						? Glm52Skl2_glm52_index_q_exact_skip_fp8_128(idx_q / 8u, (rows + 7u) / 8u, 1u, 0u, 1u, stream, b->weights->index_q.weight, b->weights->index_q.scale, b->q_compressed_bf16, b->index_query_bf16, b->sequence_of_row, b->context_length, b->row_positions, rows, c->query_a, idx_q, dense_limit)
						: Glm52Skl2_g5n_index_q_exact_skip_128(idx_q / 8u, (rows + 7u) / 8u, 1u, 0u, 1u, stream, b->weights->index_q.weight, b->q_compressed_bf16, b->index_query_bf16, b->sequence_of_row, b->context_length, b->row_positions, rows, c->query_a, idx_q, dense_limit);
				else
					err = c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3
						? Glm52Skl2_glm52_index_q_mma_skip_fp8_32x64(idx_q / 64u, (rows + 31u) / 32u, 1u, 0u, 1u, stream, b->weights->index_q.weight, b->weights->index_q.scale, b->q_compressed_bf16, b->index_query_bf16, b->sequence_of_row, b->context_length, b->row_positions, rows, c->query_a, idx_q, dense_limit)
						: Glm52Skl2_g5n_index_q_mma_skip_32x64(idx_q / 64u, (rows + 31u) / 32u, 1u, 0u, 1u, stream, b->weights->index_q.weight, b->q_compressed_bf16, b->index_query_bf16, b->sequence_of_row, b->context_length, b->row_positions, rows, c->query_a, idx_q, dense_limit);
				status = err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
			}
			else if ( rows == 1u )
				status = GlmSkinnyC(LmWeightCodecFormatC(c->linear_codec), b->weights->index_q.weight, GlmLinearScaleC(c, b->weights->index_q, c->query_a, idx_q),
					b->q_compressed_bf16, b->index_query_bf16, 0, rows, c->query_a, idx_q, idx_q, 0u, stream, b->sequence_of_row, b->context_length, b->row_positions, dense_limit);
			else
				status = GlmLinearC(c, b->q_compressed_bf16, b->weights->index_q, b->index_query_bf16, rows, c->query_a, idx_q, idx_q, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
		}
		if ( status == LM_LAUNCH_OK )
		{
			if ( LmIsAligned16(b->weights->index_head) && LmIsAligned16(b->normed_bf16) )
				status = Glm52Skl2_glm52_index_head_skip_256(c->index_heads, (rows + 7u) / 8u, 1u, 0u, 1u, stream, b->weights->index_head, b->normed_bf16, b->index_head_weight, b->sequence_of_row, b->context_length, b->row_positions, rows, c->hidden, c->index_heads, dense_limit) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
			else
				status = GlmLinearBf16Into(b->normed_bf16, b->weights->index_head, 0, b->index_head_weight, rows, c->hidden, c->index_heads, c->index_heads, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
		}
		if ( status != LM_LAUNCH_OK ) return status;
		if ( Glm52Skl2_glm52_index_query_rope_skip_256(rows, (c->index_heads + 7u) / 8u, 1u, 0u, 1u, stream, b->index_query_bf16, b->positions, b->rope_table,
			b->sequence_of_row, b->context_length, b->row_positions, dense_limit, c->index_heads, log2f(c->rope_theta), idx_flags) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return LM_LAUNCH_OK;
	}
	if ( index_q_done == 0u )
		status = GlmLinearC(c, b->q_compressed_bf16, b->weights->index_q, b->index_query_bf16, rows, c->query_a, idx_q, idx_q, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
	if ( status == LM_LAUNCH_OK )
	{
		if ( c->hidden % 64u == 0u && (c->index_heads == 32u || c->index_heads == 64u) && b->single_sequence_rows != 0u && b->row_exact == 0u &&
			LmIsAligned16(b->weights->index_head) && LmIsAligned16(b->normed_bf16) )
			status = GlmPrefillIndexHeadMmaLaunchC(c, b->weights->index_head, b->normed_bf16, b->index_head_weight, rows, stream);
		else
			status = GlmLinearBf16Into(b->normed_bf16, b->weights->index_head, 0, b->index_head_weight, rows, c->hidden, c->index_heads, c->index_heads, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
	}
	if ( status != LM_LAUNCH_OK ) return status;
	if ( Glm52Skl2_glm52_index_query_rope_skip_256(rows, (c->index_heads + 7u) / 8u, 1u, 0u, 1u, stream, b->index_query_bf16, b->positions, b->rope_table,
		0, 0, 0, 0u, c->index_heads, log2f(c->rope_theta), idx_flags) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t GlmIndexerScoreC(const GlmBuffers *b, LmKvShardView pages, uint32_t rows, uint32_t score_stride, uint32_t keep, uint32_t *selected, uint64_t *candidates, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	const uint32_t chunk_rows = GlmIndexerChunkRows(b->selection_floats, rows, score_stride), idx_q = GlmIndexQuery(c);
	const float qk_scale = c->index_scale / sqrtf((float)c->index_heads);
	for ( uint32_t first = 0u; first < rows; first += chunk_rows )
	{
		const uint32_t count = rows - first < chunk_rows ? rows - first : chunk_rows;
		if ( LmWeightedSparseScoreLaunchC(GLM_PAGE_SLOTS, GlmIndexKvSlotBytes(c), c->index_heads, c->index_dim, 0u, 1u, 0, pages,
			b->index_query_bf16 + (uint64_t)first * idx_q, b->index_head_weight + (uint64_t)first * c->index_heads, b->sequence_of_row + first,
			b->context_length, b->row_positions != 0 ? b->row_positions + first : 0, count, score_stride, qk_scale, b->selection_scores, stream, 0, 0, 0u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		if ( candidates != 0 && keep == score_stride )
		{
			if ( Glm52Skl2_glm52_index_pack_direct_256((score_stride + GLM_THREADS - 1u) / GLM_THREADS, count, 1u, 0u, 1u, stream,
				b->kv_shard.degree, b->kv_shard.rank, b->kv_shard.grain, b->selection_scores, score_stride, count, candidates + (uint64_t)first * keep) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			continue;
		}
		if ( LmTopkExactLaunchC(b->selection_scores, count, score_stride, keep, LM_TOPK_EXACT_CHUNK, LM_TOPK_EXACT_CHUNKED_ROWS,
			b->topk_scratch_values, b->topk_scratch_positions, b->topk_scratch_entries, selected + (uint64_t)first * keep, stream, 0, 0, 0, 0u, 1u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		if ( candidates != 0 && LmIndexShardCandidatePackLaunchC(b->kv_shard, b->selection_scores, score_stride,
			selected + (uint64_t)first * keep, keep, count, candidates + (uint64_t)first * keep, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return GlmLaunched();
}

static inline int32_t GlmIndexerScoreSelectC(const GlmBuffers *b, uint32_t rows, uint32_t score_stride, uint32_t keep, void *candidates, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	const uint32_t chunk_rows = GlmIndexerChunkRows(b->selection_floats, rows, score_stride), idx_q = GlmIndexQuery(c);
	const float qk_scale = c->index_scale / sqrtf((float)c->index_heads);
	for ( uint32_t first = 0u; first < rows; first += chunk_rows )
	{
		const uint32_t count = rows - first < chunk_rows ? rows - first : chunk_rows;
		const uint32_t *fp = b->fork_positions != 0 ? b->fork_positions + first : 0, *op = b->slot_offsets != 0 ? b->slot_offsets + first : 0;
		SparkGpuError err;
		if ( count >= LM_INDEX_SCORE_WARPS && fp == 0 )
		{
			const uint32_t ry = (count + LM_INDEX_SCORE_WARPS - 1u) / LM_INDEX_SCORE_WARPS;
			const uint32_t mt = (score_stride + LM_INDEX_SCORE_TILE_POSITIONS - 1u) / LM_INDEX_SCORE_TILE_POSITIONS, tgx = (96u + ry - 1u) / ry;
			const uint32_t gx = mt < tgx ? (mt > 0u ? mt : 1u) : tgx;
			err = c->index_heads == 32u
				? Glm52Skl2_glm52_index_score_skip_h32_r8(gx, ry, 1u, 0u, 1u, stream, b->index_query_bf16 + (uint64_t)first * idx_q, b->index_head_weight + (uint64_t)first * c->index_heads, &b->index_shard, b->sequence_of_row + first, b->context_length, b->row_positions + first, count, score_stride, qk_scale, b->selection_scores, fp, op, c->selected)
				: Glm52Skl2_glm52_index_score_skip_h64_r8(gx, ry, 1u, 0u, 1u, stream, b->index_query_bf16 + (uint64_t)first * idx_q, b->index_head_weight + (uint64_t)first * c->index_heads, &b->index_shard, b->sequence_of_row + first, b->context_length, b->row_positions + first, count, score_stride, qk_scale, b->selection_scores, fp, op, c->selected);
		}
		else
		{
			const uint32_t mb = (score_stride + LM_INDEX_SCORE_WARPS * LM_INDEX_SCORE_TILE_POSITIONS - 1u) / (LM_INDEX_SCORE_WARPS * LM_INDEX_SCORE_TILE_POSITIONS);
			const uint32_t tgx = (48u + count - 1u) / count, cgx = tgx < 16u ? 16u : tgx, gx = mb < cgx ? (mb > 0u ? mb : 1u) : cgx;
			err = c->index_heads == 32u
				? Glm52Skl2_glm52_index_score_skip_h32_r1(gx, count, 1u, 0u, 1u, stream, b->index_query_bf16 + (uint64_t)first * idx_q, b->index_head_weight + (uint64_t)first * c->index_heads, &b->index_shard, b->sequence_of_row + first, b->context_length, b->row_positions + first, count, score_stride, qk_scale, b->selection_scores, fp, op, c->selected)
				: Glm52Skl2_glm52_index_score_skip_h64_r1(gx, count, 1u, 0u, 1u, stream, b->index_query_bf16 + (uint64_t)first * idx_q, b->index_head_weight + (uint64_t)first * c->index_heads, &b->index_shard, b->sequence_of_row + first, b->context_length, b->row_positions + first, count, score_stride, qk_scale, b->selection_scores, fp, op, c->selected);
		}
		if ( err != SPARK_GPU_SUCCESS || LmIndexSelectLocalLaunchC(b->kv_shard, b->selection_scores, score_stride, b->sequence_of_row + first, b->context_length,
			b->row_positions + first, keep, c->selected, count, (uint64_t *)candidates + (uint64_t)first * keep, b->index_error, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return GlmLaunched();
}

static inline int32_t GlmAttentionProjectC(const GlmBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream, uint32_t *index_k_done, uint32_t with_index_k)
{
	const GlmConfig *c = b->cfg;
	const LmWeightFormat fmt = LmWeightCodecFormatC(c->linear_codec);
	uint32_t q_first, q_count, kv_first, kv_count, width, query_max;
	int32_t status = LM_LAUNCH_OK;
	if ( index_k_done != 0 ) *index_k_done = 0u;
	if ( b->prenormed == 0u )
	{
		GlmFusedResidualNorm(c, rows, stream, b->hidden_bf16, b->residual_bf16, b->weights->attn_norm, b->residual_bf16, b->normed_bf16);
		if ( GlmNormGateC(c, b->normed_bf16, b->weights->attn_gate_down, b->weights->attn_gate_up, b->gate_bottleneck, rows, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	GlmProjectionSlice(c->query_a, b->tp_degree, b->tp_rank, &q_first, &q_count);
	GlmProjectionSlice(GlmSlot(c), b->tp_degree, b->tp_rank, &kv_first, &kv_count);
	width = GlmProjectionSliceWidthC(c, b->tp_degree);
	query_max = GlmProjectionSliceMax(c->query_a, b->tp_degree);
	if ( (c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 || c->linear_codec == SPARK_WEIGHT_CODEC_BF16) && c->hidden % 128u == 0u &&
		b->single_sequence_rows != 0u && b->row_exact == 0u && q_count != 0u && kv_count != 0u && LmIsAligned16(b->normed_bf16) && LmIsAligned16(b->projection_local_bf16) )
	{
		const GlmLinearWeight q_a = GlmLinearRowsC(c, b->weights->q_a, q_first, c->hidden), kv_a = GlmLinearRowsC(c, b->weights->kv_a, kv_first, c->hidden);
		if ( LmIsAligned16(q_a.weight) && LmIsAligned16(kv_a.weight) )
		{
			const uint32_t fuse_ik = (with_index_k != 0u && b->weights->index_k.weight != 0 && (!GlmLinearScaledC(c) || b->weights->index_k.scale != 0) &&
				b->index_key_bf16 != 0 && LmIsAligned16(b->weights->index_k.weight) && LmIsAligned16(b->index_key_bf16)) ? 1u : 0u;
			status = GlmPrefillQkvIndexMmaLaunchC(b, q_a, q_count, kv_a, kv_count, width, query_max, fuse_ik, rows, stream);
			if ( status == LM_LAUNCH_OK && fuse_ik != 0u && index_k_done != 0 ) *index_k_done = 1u;
			return status;
		}
	}
	if ( q_count != 0u && kv_count != 0u && ((rows <= LM_SKINNY_ROWS_WIDE && b->single_sequence_rows == 0u) || b->row_exact != 0u) )
	{
		const GlmLinearWeight q_a = GlmLinearRowsC(c, b->weights->q_a, q_first, c->hidden), kv_a = GlmLinearRowsC(c, b->weights->kv_a, kv_first, c->hidden);
		const uint32_t fuse_ik = (with_index_k != 0u && b->weights->index_k.weight != 0 && (!GlmLinearScaledC(c) || b->weights->index_k.scale != 0) &&
			b->index_key_bf16 != 0 && q_count + kv_count + c->index_dim <= LM_SKINNY_SPLIT_MAX_OUTPUTS) ? 1u : 0u;
		const uint32_t tc = fuse_ik != 0u ? 3u : 2u;
		LmSkinnyDenseTarget targets[3];
		memset(targets, 0, sizeof(targets));
		targets[0].weight = q_a.weight; targets[0].output_bf16 = b->projection_local_bf16; targets[0].output_dimension = q_count; targets[0].output_row_stride = width; targets[0].scale = GlmLinearScaleC(c, q_a, c->hidden, q_count);
		targets[1].weight = kv_a.weight; targets[1].output_bf16 = b->projection_local_bf16; targets[1].output_dimension = kv_count; targets[1].output_row_stride = width; targets[1].output_column_offset = query_max; targets[1].scale = GlmLinearScaleC(c, kv_a, c->hidden, kv_count);
		targets[2].weight = b->weights->index_k.weight; targets[2].output_bf16 = b->index_key_bf16; targets[2].output_dimension = c->index_dim; targets[2].output_row_stride = c->index_dim; targets[2].scale = GlmLinearScaleC(c, b->weights->index_k, c->hidden, c->index_dim);
		if ( b->row_exact != 0u && rows > LM_SKINNY_ROWS_WIDE && (c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 || c->linear_codec == SPARK_WEIGHT_CODEC_BF16) )
		{
			const uint32_t allow_split = q_count + kv_count + (fuse_ik != 0u ? c->index_dim : 0u) <= LM_SKINNY_SPLIT_MAX_OUTPUTS ? 1u : 0u;
			status = LM_LAUNCH_OK;
			for ( uint32_t t = 0u; t < tc && status == LM_LAUNCH_OK; ++t )
				status = GlmExactLinearLaunchC(fmt, b->normed_bf16, targets[t].weight, GlmLinearScaledC(c) ? (const float *)targets[t].scale.data : 0,
					targets[t].output_bf16, targets[t].output_f32, rows, c->hidden, targets[t].output_dimension, targets[t].output_row_stride, targets[t].output_column_offset, allow_split, stream);
			if ( status != LM_LAUNCH_ERR_SHAPE ) { if ( status == LM_LAUNCH_OK && fuse_ik != 0u && index_k_done != 0 ) *index_k_done = 1u; return status; }
		}
		status = LmSkinnyDenseMultiC(fmt, targets, tc, b->normed_bf16, rows, c->hidden, stream, rows > LM_SKINNY_ROWS_WIDE ? 1u : 0u, 1u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
		if ( status != LM_LAUNCH_ERR_SHAPE ) { if ( status == LM_LAUNCH_OK && fuse_ik != 0u && index_k_done != 0 ) *index_k_done = 1u; return status; }
		LM_LAUNCH_REFUSE("%s projection: fused q_a/kv_a refused %u rows\n", c->tag, rows);
	}
	if ( q_count != 0u )
		status = GlmLinearC(c, b->normed_bf16, GlmLinearRowsC(c, b->weights->q_a, q_first, c->hidden), b->projection_local_bf16, rows, c->hidden, q_count, width, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
	if ( status == LM_LAUNCH_OK && kv_count != 0u )
		status = GlmLinearC(c, b->normed_bf16, GlmLinearRowsC(c, b->weights->kv_a, kv_first, c->hidden), b->projection_local_bf16, rows, c->hidden, kv_count, width, query_max, sms, b->row_exact, stream, b->single_sequence_rows);
	return status;
}

static inline int32_t GlmAttentionPrologueC(const GlmBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream, uint16_t *packed_query,
	uint32_t store_kv, uint32_t fuse_index_q, uint32_t dense_limit, uint32_t *index_q_done)
{
	const GlmConfig *c = b->cfg;
	const LmWeightFormat fmt = LmWeightCodecFormatC(c->linear_codec);
	const uint32_t slot = GlmSlot(c), idx_q = GlmIndexQuery(c), q_head = GlmQueryHead(c), q_in = GlmQueryInput(c);
	const uint32_t use_tbl = GlmRopeTable(c), rnd_terms = c->rope_rounded_terms ? 1u : 0u;
	const uint32_t proj_flags = (c->query_concat ? 1u : 0u) | (c->norm_round_first ? 2u : 0u) | (use_tbl ? 4u : 0u) | (rnd_terms ? 8u : 0u);
	const float log2_theta = log2f(c->rope_theta);
	const uint32_t lin_elems = 128u / LmFormatInfo(fmt).stored_bits;
	int32_t status = LM_LAUNCH_OK;
	if ( index_q_done != 0 ) *index_q_done = 0u;
	if ( Glm52Skl2_glm52_projection_norm_256(rows, 2u, 1u, 0u, 1u, stream, b->projection_gather_bf16, b->weights->q_a_norm, b->weights->kv_a_norm,
		b->positions, b->q_compressed_bf16, b->kv_slot_bf16, rows, b->tp_degree, GlmProjectionSliceWidthC(c, b->tp_degree), GlmProjectionSliceMax(c->query_a, b->tp_degree),
		c->query_a, c->latent, slot, log2_theta, c->rms_epsilon, b->q_input_bf16, b->rope_table, &b->cache_shard, b->sequence_of_row,
		b->slots != 0 ? b->slots : b->positions, store_kv, GLM_PAGE_SLOTS * c->layers, proj_flags) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( !c->query_concat && fuse_index_q != 0u && (rows == 1u || dense_limit == 0u) && ((rows <= LM_SKINNY_ROWS_WIDE && b->single_sequence_rows == 0u) || b->row_exact != 0u) &&
		b->weights->index_q.weight != 0 && (!GlmLinearScaledC(c) || b->weights->index_q.scale != 0) && b->index_query_bf16 != 0 &&
		((b->q_b_rows > LM_SKINNY_SPLIT_MAX_OUTPUTS && idx_q > LM_SKINNY_SPLIT_MAX_OUTPUTS) || c->query_a / lin_elems < LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES) )
	{
		LmSkinnyDenseTarget targets[2];
		memset(targets, 0, sizeof(targets));
		targets[0].weight = b->weights->q_b.weight; targets[0].output_bf16 = b->q_bf16; targets[0].output_dimension = b->q_b_rows; targets[0].output_row_stride = b->q_b_rows; targets[0].scale = GlmLinearScaleC(c, b->weights->q_b, c->query_a, b->q_b_rows);
		targets[1].weight = b->weights->index_q.weight; targets[1].output_bf16 = b->index_query_bf16; targets[1].output_dimension = idx_q; targets[1].output_row_stride = idx_q; targets[1].scale = GlmLinearScaleC(c, b->weights->index_q, c->query_a, idx_q);
		const uint32_t skip_part = (dense_limit != 0u && rows == 1u) ? 1u : LM_SKINNY_MULTI_MAX;
		status = LM_LAUNCH_ERR_SHAPE;
		if ( b->row_exact != 0u && rows > LM_SKINNY_ROWS_WIDE && (c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 || c->linear_codec == SPARK_WEIGHT_CODEC_BF16) )
		{
			status = GlmExactLinearLaunchC(fmt, b->q_compressed_bf16, b->weights->q_b.weight, GlmLinearScaledC(c) ? b->weights->q_b.scale : 0, b->q_bf16, 0, rows, c->query_a, b->q_b_rows, b->q_b_rows, 0u, 0u, stream);
			if ( status == LM_LAUNCH_OK )
				status = GlmExactLinearLaunchC(fmt, b->q_compressed_bf16, b->weights->index_q.weight, GlmLinearScaledC(c) ? b->weights->index_q.scale : 0, b->index_query_bf16, 0, rows, c->query_a, idx_q, idx_q, 0u, 0u, stream);
		}
		if ( status == LM_LAUNCH_ERR_SHAPE )
			status = LmSkinnyDenseMultiC(fmt, targets, 2u, b->q_compressed_bf16, rows, c->query_a, stream, rows > LM_SKINNY_ROWS_WIDE ? 1u : 0u, 0u, skip_part, b->sequence_of_row, b->context_length, b->row_positions, dense_limit);
		if ( status == LM_LAUNCH_OK ) { if ( index_q_done != 0 ) *index_q_done = 1u; }
		else if ( status != LM_LAUNCH_ERR_SHAPE ) return status;
		else status = GlmLinearC(c, b->q_compressed_bf16, b->weights->q_b, b->q_bf16, rows, q_in, b->q_b_rows, b->q_b_rows, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
	}
	else
		status = GlmLinearC(c, c->query_concat ? b->q_input_bf16 : b->q_compressed_bf16, b->weights->q_b, b->q_bf16, rows, q_in, b->q_b_rows, b->q_b_rows, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
	if ( status != LM_LAUNCH_OK ) return status;
	const uint16_t *kv_w = b->weights->kv_b_key + (uint64_t)b->tp_rank * b->attn_heads * c->latent * c->nope;
	if ( packed_query != 0 )
	{
		if ( c->nope % 64u == 0u && c->latent % 16u == 0u && b->single_sequence_rows == 0u && rows == 1u && (c->latent / 16u) * b->attn_heads >= 48u )
		{
			if ( Glm52Skl2_glm52_kv_b_key_rope_b1_32(c->latent / 16u, b->attn_heads, 1u, 0u, 1u, stream, b->q_bf16, kv_w, b->positions, b->rope_table, packed_query, c->nope, c->latent, q_head, use_tbl, rnd_terms, log2_theta) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return LM_LAUNCH_OK;
		}
		if ( c->latent % 16u == 0u && b->single_sequence_rows == 0u && rows > 1u && (rows <= 8u || b->row_exact != 0u) )
		{
			const uint32_t gx = c->latent / 16u, gy = b->attn_heads;
			const SparkGpuError e = rows == 2u
				? Glm52Skl2_glm52_kv_b_key_rope_chain_r2(gx, gy, 1u, 0u, 1u, stream, b->q_bf16, kv_w, b->positions, b->rope_table, packed_query, b->attn_heads, rows, c->nope, c->latent, q_head, use_tbl, rnd_terms, log2_theta)
				: (rows <= 4u
					? Glm52Skl2_glm52_kv_b_key_rope_chain_r4(gx, gy, 1u, 0u, 1u, stream, b->q_bf16, kv_w, b->positions, b->rope_table, packed_query, b->attn_heads, rows, c->nope, c->latent, q_head, use_tbl, rnd_terms, log2_theta)
					: (rows <= 8u
						? Glm52Skl2_glm52_kv_b_key_rope_chain_r8(gx, gy, 1u, 0u, 1u, stream, b->q_bf16, kv_w, b->positions, b->rope_table, packed_query, b->attn_heads, rows, c->nope, c->latent, q_head, use_tbl, rnd_terms, log2_theta)
						: Glm52Skl2_glm52_kv_b_key_rope_chain_multi(gx, gy, 1u, 0u, 1u, stream, b->q_bf16, kv_w, b->positions, b->rope_table, packed_query, b->attn_heads, rows, c->nope, c->latent, q_head, use_tbl, rnd_terms, log2_theta)));
			if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return LM_LAUNCH_OK;
		}
		if ( c->rope == 64u && b->attn_heads == 4u )
		{
			if ( Glm52Skl2_glm52_prefill_extract_rope_256((rows + 1u) / 2u, 1u, 1u, 0u, 1u, stream, b->q_bf16, packed_query, b->positions, b->rope_table, rows, q_head, c->nope, slot, c->latent, log2_theta, use_tbl | (rnd_terms << 1u)) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		}
		else if ( LmExtractRopePerHeadLaunchC(LM_ROPE_INTERLEAVED, use_tbl, rnd_terms ? LM_ROPE_ROUNDED_TERMS : LM_ROPE_FP32, b->q_bf16, packed_query, b->positions, b->attn_heads, q_head, c->nope, c->rope, c->rope_theta, b->rope_table, slot, c->latent, rows, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		if ( LmPerHeadProjectChainLaunchC(c->nope, c->latent, q_head, 0u, slot, b->q_bf16, kv_w, packed_query, b->attn_heads, rows, stream, b->row_exact, b->single_sequence_rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return LM_LAUNCH_OK;
	}
	if ( c->rope == 64u && b->attn_heads == 4u )
	{
		if ( Glm52Skl2_glm52_prefill_extract_rope_256((rows + 1u) / 2u, 1u, 1u, 0u, 1u, stream, b->q_bf16, b->query_rope_bf16, b->positions, b->rope_table, rows, q_head, c->nope, c->rope, 0u, log2_theta, use_tbl | (rnd_terms << 1u)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else if ( LmExtractRopePerHeadLaunchC(LM_ROPE_INTERLEAVED, use_tbl, rnd_terms ? LM_ROPE_ROUNDED_TERMS : LM_ROPE_FP32, b->q_bf16, b->query_rope_bf16, b->positions, b->attn_heads, q_head, c->nope, c->rope, c->rope_theta, b->rope_table, 0u, 0u, rows, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( LmPerHeadProjectChainLaunchC(c->nope, c->latent, q_head, 0u, c->latent, b->q_bf16, kv_w, b->query_latent_bf16, b->attn_heads, rows, stream, b->row_exact, b->single_sequence_rows) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t GlmAttentionOutputC(const GlmBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	const uint16_t *kv_v = b->weights->kv_b_value + (uint64_t)b->tp_rank * b->attn_heads * c->value * c->latent;
	const uint32_t q_head = GlmQueryHead(c), gate_off = c->nope + c->rope, has_gate = c->query_gate != 0u ? 1u : 0u;
	uint32_t gated = 0u;
	if ( c->latent % 64u == 0u && c->value % 16u == 0u )
	{
		if ( b->single_sequence_rows == 0u && rows == 1u && c->query_gate != 0u )
		{
			if ( Glm52Skl2_glm52_kv_b_value_b1_gate_32(c->value / 16u, b->attn_heads, 1u, 0u, 1u, stream, b->attention_latent_bf16, kv_v, b->q_bf16, b->attention_value_bf16, c->latent, c->value, q_head, gate_off, has_gate) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			gated = 1u;
		}
		else if ( b->single_sequence_rows == 0u && rows > 1u && (rows <= 8u || b->row_exact != 0u) && (c->query_gate != 0u || rows > 8u) )
		{
			const uint32_t gx = c->value / 16u, gy = b->attn_heads;
			const SparkGpuError e = rows == 2u
				? Glm52Skl2_glm52_kv_b_value_chain_r2(gx, gy, 1u, 0u, 1u, stream, b->attention_latent_bf16, kv_v, b->q_bf16, b->attention_value_bf16, b->attn_heads, rows, c->latent, c->value, q_head, gate_off, has_gate)
				: (rows <= 4u
					? Glm52Skl2_glm52_kv_b_value_chain_r4(gx, gy, 1u, 0u, 1u, stream, b->attention_latent_bf16, kv_v, b->q_bf16, b->attention_value_bf16, b->attn_heads, rows, c->latent, c->value, q_head, gate_off, has_gate)
					: Glm52Skl2_glm52_kv_b_value_chain_r8(gx, gy, 1u, 0u, 1u, stream, b->attention_latent_bf16, kv_v, b->q_bf16, b->attention_value_bf16, b->attn_heads, rows, c->latent, c->value, q_head, gate_off, has_gate));
			if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			gated = 1u;
		}
		else if ( c->query_gate != 0u && c->value % 64u == 0u && b->row_exact == 0u && (b->single_sequence_rows != 0u || rows > 8u) )
		{
			if ( Glm52Skl2_glm52_kv_b_value_mma_gate_128(c->value / 64u, b->attn_heads, (rows + 63u) / 64u, 0u, 1u, stream, b->attention_latent_bf16, kv_v, b->q_bf16, b->attention_value_bf16, b->attn_heads, rows, c->latent, c->value, q_head, gate_off, has_gate) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			gated = 1u;
		}
	}
	if ( gated == 0u )
	{
		if ( LmPerHeadProjectChainLaunchC(c->latent, c->value, c->latent, 0u, c->value, b->attention_latent_bf16, kv_v, b->attention_value_bf16, b->attn_heads, rows, stream, b->row_exact, b->single_sequence_rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		if ( c->query_gate != 0u )
			(void)NormSkl2_lm_head_sigmoid_gate_pdl(rows, b->attn_heads, 1u, 0u, 1u, stream, b->attention_value_bf16, b->q_bf16, c->value, b->attn_heads, q_head, gate_off);
	}
	return GlmLinearC(c, b->attention_value_bf16, b->weights->o_proj, b->attention_out_bf16, rows, b->attn_output_columns, c->hidden, c->hidden, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
}

static inline int32_t GlmShardStoreAllC(const GlmBuffers *b, uint32_t rows, uint32_t layer, uint32_t sms, SparkGpuStream stream,
	uint16_t *packed_query, uint32_t index_k_done, uint32_t fuse_index_q, uint32_t dense_limit, uint32_t *index_q_done)
{
	int32_t st = GlmAttentionPrologueC(b, rows, sms, stream, packed_query, 1u, fuse_index_q, dense_limit, index_q_done);
	if ( st == LM_LAUNCH_OK && GlmFullIndexerC(b->cfg, layer) != 0u ) st = GlmIndexerKeysC(b, rows, sms, stream, index_k_done);
	return st;
}

static inline int32_t GlmShardScatterPreC(const GlmBuffers *b, uint32_t rows, uint32_t ctx, uint32_t layer, uint32_t sms, SparkGpuStream stream, uint32_t index_k_done)
{
	const GlmConfig *c = b->cfg;
	const uint32_t indexing = GlmShardIndexingC(c, layer, ctx);
	uint32_t iq_done = 0u;
	int32_t st = GlmShardStoreAllC(b, rows, layer, sms, stream, b->shard_send_bf16, index_k_done, indexing, c->selected, &iq_done);
	if ( st == LM_LAUNCH_OK && indexing != 0u )
	{
		st = GlmIndexerQueryC(b, rows, sms, stream, c->selected, iq_done);
		if ( st == LM_LAUNCH_OK )
			st = GlmIndexerScoreSelectC(b, rows, SparkKvShardGatherKeys(b->kv_shard, ctx), GlmShardKeepC(c, b->kv_shard, ctx), (uint8_t *)b->shard_send_bf16 + b->shard_candidate_offset, stream);
	}
	return st;
}

static inline int32_t GlmShardScatterMidC(const GlmBuffers *b, uint32_t rows, uint32_t ctx, uint32_t layer, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	if ( GlmShardIndexingC(c, layer, ctx) != 0u )
	{
		const uint32_t keep = GlmShardKeepC(c, b->kv_shard, ctx), cr = b->index_bitmap_rows < rows ? b->index_bitmap_rows : rows;
		const uint64_t *cands = (const uint64_t *)((const uint8_t *)b->shard_received_bf16 + b->shard_candidate_offset);
		for ( uint32_t first = 0u; first < rows; first += cr )
		{
			const uint32_t count = rows - first < cr ? rows - first : cr;
			if ( LmIndexSelectMergeLaunchC(cands + (uint64_t)first * keep, b->shard_rank_stride_bytes / sizeof(uint64_t), b->kv_shard, keep,
				b->sequence_of_row + first, b->context_length, b->row_positions + first, c->selected, c->selected, count, b->index_bitmap_words,
				b->index_bitmaps, b->selected_positions + (uint64_t)first * c->selected, b->index_error, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		}
	}
	if ( LmLatentShardAttendCoopLaunchC(GLM_PAGE_SLOTS, GlmKvPageBytes(c), GlmSlotBytes(c), c->latent, c->rope, LmKvShardToAnyView(b->cache_shard),
		b->shard_received_bf16, b->shard_rank_stride_bytes / sizeof(uint16_t), b->attn_heads, b->sequence_of_row, b->context_length, b->row_positions,
		ctx > c->selected ? b->selected_positions : 0, c->selected, c->selected, c->qk_scale, (float *)b->expert_out_bf16, b->shard_coop_floats,
		b->shard_split_done, b->shard_split_done_count, b->shard_partials, b->shard_partial_stride, rows, stream, b->fork_positions, b->slot_offsets, LM_LATENT_SHARD_COOP_CHUNK_TILES) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t GlmShardScatterPostC(const GlmBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	if ( LmLatentShardMergeLaunchC(b->cfg->latent, b->shard_partials_received, b->shard_partial_stride, b->kv_shard.degree, b->attn_heads, b->attention_latent_bf16, rows, stream, 0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return GlmAttentionOutputC(b, rows, sms, stream);
}

static inline int32_t GlmShardGatherPreC(const GlmBuffers *b, uint32_t rows, uint32_t ctx, uint32_t layer, uint32_t sms, SparkGpuStream stream, uint32_t index_k_done)
{
	const GlmConfig *c = b->cfg;
	const uint32_t indexing = GlmShardIndexingC(c, layer, ctx);
	int32_t st = GlmShardStoreAllC(b, rows, layer, sms, stream, 0, index_k_done, 0u, 0u, 0);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( SparkGpuMemcpyAsync(b->kv_gather_latent_tail, b->kv_slot_bf16, (size_t)rows * GlmSlotBytes(c), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
		Glm52Skl2_glm52_row_digest_256(rows, 1u, 1u, 0u, 1u, stream, b->kv_slot_bf16, GlmSlot(c), b->positions, rows, (uint64_t)layer, b->kv_gather_digest) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( indexing != 0u )
	{
		st = GlmIndexerQueryC(b, b->kv_select_rows, sms, stream, 0u, 0u);
		if ( st == LM_LAUNCH_OK )
			st = GlmIndexerScoreC(b, b->index_shard, b->kv_select_rows, SparkKvShardGatherKeys(b->kv_shard, ctx), b->kv_select_keep, b->kv_select_local, b->kv_select_candidates, stream);
		if ( st != LM_LAUNCH_OK ) return st;
	}
	if ( b->kv_gather_old_keys == 0u ) return LM_LAUNCH_OK;
	if ( LmKvShardGatherPackRangeLaunchC(b->cache_shard, b->kv_gather_sequences, b->kv_gather_offset, b->kv_gather_old_bound, 1u, 0u, LM_KV_SHARD_KEYS_ALL,
		b->kv_gather_old_keys, b->kv_gather_latent_pack, GLM_PAGE_SLOTS, GlmKvPageBytes(c), GlmSlotBytes(c), stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t GlmShardGatherPostC(const GlmBuffers *b, uint32_t rows, uint32_t ctx, uint32_t sms, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	const uint32_t *sel = ctx > c->selected ? b->selected_positions : 0;
	const uint32_t sel_cnt = ctx > c->selected ? b->selected_position_count : 0u;
	if ( (b->single_sequence_rows != 0u || b->prefill_block_table != 0) && (rows > LM_SKINNY_ROWS || b->single_sequence_rows != 0u) )
	{
		if ( sel == 0 )
		{
			if ( LmLatentAttentionPrefillLaunchC(1u, GlmSlotBytes(c), GlmSlotBytes(c), GLM_PREFILL_QUERIES, b->query_latent_bf16, b->query_rope_bf16, b->cache_gathered,
				b->kv_gather_rows_zero, b->row_positions, b->attn_heads, c->qk_scale, b->attention_latent_bf16, rows, b->prefill_block_table, b->prefill_table_blocks, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return GlmAttentionOutputC(b, rows, sms, stream);
		}
		if ( b->prefill_union_positions != 0 )
		{
			if ( LmLatentAttentionSparsePrefillLaunchC(1u, GlmSlotBytes(c), GlmSlotBytes(c), c->selected, GLM_PREFILL_QUERIES, b->query_latent_bf16, b->query_rope_bf16, b->cache_gathered,
				b->kv_gather_rows_zero, b->row_positions, b->attn_heads, c->qk_scale, b->attention_latent_bf16, rows, b->prefill_block_table, b->prefill_table_blocks,
				sel, sel_cnt, b->prefill_union_positions, b->prefill_union_masks, b->prefill_union_counts, b->prefill_union_entries, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return GlmAttentionOutputC(b, rows, sms, stream);
		}
	}
	SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
}

static inline int32_t GlmDenseMlpC(const GlmBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	if ( b->prenormed == 0u )
	{
		GlmFusedResidualNorm(c, rows, stream, b->attention_out_bf16, b->residual_bf16, b->weights->post_norm, b->residual_bf16, b->normed_bf16);
		if ( GlmNormGateC(c, b->normed_bf16, b->weights->post_gate_down, b->weights->post_gate_up, b->gate_bottleneck, rows, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	const int32_t st = GlmLinearC(c, b->normed_bf16, b->weights->dense_gate_up, b->gate_up_bf16, rows, c->hidden, b->dense_gate_up_rows, b->dense_gate_up_rows, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
	if ( st != LM_LAUNCH_OK ) return st;
	(void)NormSkl2_lm_silu_mul_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, b->dense_intermediate, 0u);
	return GlmLinearC(c, b->intermediate_bf16, b->weights->dense_down, b->hidden_bf16, rows, b->dense_intermediate, c->hidden, c->hidden, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
}

static inline int32_t GlmMoeRouteC(const GlmBuffers *b, uint32_t rows, uint32_t packed_rows, uint32_t sms, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	int32_t st;
	if ( b->prenormed == 0u )
	{
		GlmFusedResidualNorm(c, rows, stream, b->attention_out_bf16, b->residual_bf16, b->weights->post_norm, b->residual_bf16, b->normed_bf16);
		if ( GlmNormGateC(c, b->normed_bf16, b->weights->post_gate_down, b->weights->post_gate_up, b->gate_bottleneck, rows, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	st = GlmLinearBf16Into(b->normed_bf16, b->weights->router, 0, b->router_logits, rows, c->hidden, c->experts, c->experts, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( GlmLaunched() != LM_LAUNCH_OK ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( !b->route_fault ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( c->expert_groups > 1u )
	{
		if ( c->experts <= LM_TOPK_SMALL_LIMIT && c->top_k <= LM_TOPK_SELECT_ROUNDS && rows <= 2u && packed_rows <= LM_ROUTE_SMALL_MAX )
		{
			const uint32_t tm = LmLaunchGroupedTileM(rows, c->top_k, c->experts);
			const uint32_t tu = (b->expert_w1_rows + GLM_TILE_N - 1u) / GLM_TILE_N, td = (c->hidden + GLM_TILE_N - 1u) / GLM_TILE_N;
			if ( Glm52Skl2_glm52_grouped_topk_route_small_256(1u, 1u, 1u, 0u, 1u, stream, b->router_logits, b->weights->router_bias, c->routed_scale, b->route_fault,
				rows, c->experts, c->expert_groups, c->top_groups, b->route_expert, b->route_weight, b->group_row_offset, b->route_packed_row, b->route_source_token,
				tm, tu, b->group_tile_prefix_w1, td, b->group_tile_prefix_w2) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return LM_LAUNCH_OK;
		}
		if ( LmTopkSmallLaunchC(rows, b->router_logits, c->experts, c->top_k, 1u, c->expert_groups, c->top_groups, LM_TOPK_SCORE_SIGMOID,
			b->route_expert, b->route_weight, b->weights->router_bias, 0, c->routed_scale, b->route_fault, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		st = LmRouteBuildC(c->experts, b->route_expert, rows, packed_rows, c->top_k, b->group_row_offset, b->route_packed_row, b->route_source_token,
			b->expert_w1_rows, c->hidden, GLM_TILE_N, GLM_TILE_N, b->group_tile_prefix_w1, b->group_tile_prefix_w2, stream);
	}
	else
		st = LmTopkRouteBuildC(c->experts, c->top_k, 1u, LM_TOPK_SCORE_SIGMOID, b->router_logits, b->weights->router_bias, 0, c->routed_scale, b->route_fault,
			rows, packed_rows, b->route_expert, b->route_weight, b->group_row_offset, b->route_packed_row, b->route_source_token,
			b->expert_w1_rows, c->hidden, GLM_TILE_N, b->group_tile_prefix_w1, b->group_tile_prefix_w2, stream);
	return st != LM_LAUNCH_OK ? st : GlmLaunched();
}

static inline int32_t GlmExpertsProjectC(const GlmBuffers *b, const void *w, const void *sc_data, const uint16_t *in, uint16_t *out,
	uint32_t rows, uint32_t packed_rows, uint32_t mode, uint32_t k, uint32_t n, uint32_t sms, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	const LmWeightFormat fmt = LmWeightCodecFormatC(c->expert_codec);
	const LmScaleTensor sc = LmWeightCodecScaleTensorC(c->expert_codec, sc_data, c->experts, n, k);
	const uint32_t stream_rows = mode == 1u ? GLM_STREAM_EXPERT_W2_ROWS : GlmStreamExpertW1RowsC(c);
	int32_t st;
	if ( b->row_exact != 0u )
		return LmSkinnyGroupedExpertsC(fmt, w, sc, in, out, b->group_row_offset, b->route_source_token, c->experts, packed_rows, mode, k, n, stream, 1u);
	if ( b->single_sequence_rows != 0u || rows >= stream_rows )
	{
		st = LmStreamGemmGroupedC(fmt, w, sc, in, out, b->group_row_offset, mode == 0u ? b->route_source_token : 0, c->experts, packed_rows, k, n, sms, stream);
		return st != LM_LAUNCH_OK ? st : GlmLaunched();
	}
	st = rows == 1u
		? LmSkinnyExpertsC(fmt, w, sc, in, out, b->route_expert, b->route_packed_row, packed_rows, c->top_k, mode, k, n, stream)
		: LmSkinnyGroupedExpertsC(fmt, w, sc, in, out, b->group_row_offset, b->route_source_token, c->experts, packed_rows, mode, k, n, stream, 0u);
	if ( st == LM_LAUNCH_ERR_SHAPE ) LM_LAUNCH_REFUSE("%s experts: skinny kernel refused %s for %u rows\n", c->tag, mode == 0u ? "w1" : "w2", rows);
	return st != LM_LAUNCH_OK ? st : GlmLaunched();
}

static inline int32_t GlmMoeSharedProjectC(const GlmBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	int32_t st;
	if ( (c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 || c->linear_codec == SPARK_WEIGHT_CODEC_BF16) &&
		c->hidden % 128u == 0u && c->hidden / 16u >= LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES &&
		b->single_sequence_rows == 0u && rows <= 4u && b->shared_intermediate == 128u &&
		b->weights->shared_gate_up.weight != 0 && (!GlmLinearScaledC(c) || b->weights->shared_gate_up.scale != 0) &&
		LmIsAligned16(b->weights->shared_gate_up.weight) && LmIsAligned16(b->normed_bf16) && LmIsAligned16(b->intermediate_bf16) )
	{
		const SparkGpuError e = c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3
			? Glm52Skl2_glm52_shared_w1_act_tile_fp8_r4(b->shared_intermediate / 2u, 1u, 1u, 0u, 1u, stream, b->weights->shared_gate_up.weight, b->weights->shared_gate_up.scale, b->normed_bf16, b->intermediate_bf16, rows, c->hidden)
			: Glm52Skl2_glm52_shared_w1_act_tile_bf16_r4(b->shared_intermediate / 2u, 1u, 1u, 0u, 1u, stream, b->weights->shared_gate_up.weight, b->normed_bf16, b->intermediate_bf16, rows, c->hidden);
		if ( e != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return GlmLinearC(c, b->intermediate_bf16, b->weights->shared_down, b->shared_out_bf16, rows, b->shared_intermediate, c->hidden, c->hidden, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
	}
	const uint32_t sh_stream = b->single_sequence_rows != 0u || (c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 && b->row_exact == 0u && rows >= 16u) ? 1u : 0u;
	st = GlmLinearC(c, b->normed_bf16, b->weights->shared_gate_up, b->gate_up_bf16, rows, c->hidden, b->shared_gate_up_rows, b->shared_gate_up_rows, 0u, sms, b->row_exact, stream, sh_stream);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( b->shared_intermediate == 128u && LmIsAligned16(b->gate_up_bf16) && LmIsAligned16(b->intermediate_bf16) )
	{
		if ( Glm52Skl2_glm52_silu_mul_packed128_256((rows + 15u) / 16u, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else
		(void)NormSkl2_lm_silu_mul_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, b->shared_intermediate, 0u);
	return GlmLinearC(c, b->intermediate_bf16, b->weights->shared_down, b->shared_out_bf16, rows, b->shared_intermediate, c->hidden, c->hidden, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
}

static inline int32_t GlmMoeExpertsC(const GlmBuffers *b, uint32_t rows, uint32_t packed_rows, uint32_t sms, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	const uint32_t fin_gx = (c->hidden / LM_MOE_FINALIZE_ADD_ELEMENTS + 127u) / 128u;
	if ( ((c->expert_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 && c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3) ||
		(c->expert_codec == SPARK_WEIGHT_CODEC_BF16 && c->linear_codec == SPARK_WEIGHT_CODEC_BF16)) &&
		c->hidden % 128u == 0u && c->hidden / 16u >= LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES &&
		b->single_sequence_rows == 0u && rows == 1u && b->expert_intermediate == 128u && b->shared_intermediate == 128u &&
		b->expert_w1_weight && (!GlmExpertScaledC(c) || b->expert_w1_scale) && b->expert_w2_weight && (!GlmExpertScaledC(c) || b->expert_w2_scale) &&
		b->weights->shared_gate_up.weight && (!GlmLinearScaledC(c) || b->weights->shared_gate_up.scale) &&
		b->weights->shared_down.weight && (!GlmLinearScaledC(c) || b->weights->shared_down.scale) &&
		LmIsAligned16(b->expert_w1_weight) && LmIsAligned16(b->expert_w2_weight) &&
		LmIsAligned16(b->weights->shared_gate_up.weight) && LmIsAligned16(b->weights->shared_down.weight) && LmIsAligned16(b->normed_bf16) )
	{
		const uint32_t w1_bl = c->top_k * (b->expert_intermediate / LM_SKINNY_SPLIT_WARPS) + b->shared_intermediate / 2u;
		SparkGpuError e1, e2;
		if ( c->expert_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 )
		{
			e1 = Glm52Skl2_glm52_moe_b1_w1_act_fp8(w1_bl, 1u, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->weights->shared_gate_up.weight, b->weights->shared_gate_up.scale, b->normed_bf16, b->route_expert, b->intermediate_bf16, b->gate_up_bf16, b->expert_intermediate, c->hidden);
			e2 = Glm52Skl2_glm52_moe_b1_w2_finalize_fp8(c->hidden / 32u, 1u, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->weights->shared_down.weight, b->weights->shared_down.scale, b->intermediate_bf16, b->gate_up_bf16, b->route_expert, b->route_weight, b->hidden_bf16, c->hidden);
		}
		else
		{
			e1 = Glm52Skl2_glm52_moe_b1_w1_act_bf16(w1_bl, 1u, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->weights->shared_gate_up.weight, b->normed_bf16, b->route_expert, b->intermediate_bf16, b->gate_up_bf16, b->expert_intermediate, c->hidden);
			e2 = Glm52Skl2_glm52_moe_b1_w2_finalize_bf16(c->hidden / 16u, 1u, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->weights->shared_down.weight, b->intermediate_bf16, b->gate_up_bf16, b->route_expert, b->route_weight, b->hidden_bf16, c->hidden);
		}
		if ( e1 != SPARK_GPU_SUCCESS || e2 != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return LM_LAUNCH_OK;
	}
	int32_t st = LM_LAUNCH_OK;
	if ( (c->expert_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 || c->expert_codec == SPARK_WEIGHT_CODEC_BF16) && c->hidden % 128u == 0u &&
		(rows > 1u || b->single_sequence_rows != 0u) && b->expert_intermediate == 128u &&
		b->expert_w1_weight && (!GlmExpertScaledC(c) || b->expert_w1_scale) && b->expert_w2_weight && (!GlmExpertScaledC(c) || b->expert_w2_scale) &&
		LmIsAligned16(b->expert_w1_weight) && LmIsAligned16(b->expert_w2_weight) && LmIsAligned16(b->normed_bf16) &&
		LmIsAligned16(b->intermediate_bf16) && LmIsAligned16(b->expert_out_bf16) )
	{
		const uint32_t is_fp8 = c->expert_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
		const uint32_t w2_mma = b->row_exact == 0u && (b->single_sequence_rows != 0u || rows >= GLM_STREAM_EXPERT_W2_ROWS) ? 1u : 0u;
		const uint32_t w2_sliced = w2_mma != 0u && (uint64_t)packed_rows * c->hidden * sizeof(uint16_t) > 16u * 1024u * 1024u ? 1u : 0u;
		if ( w2_sliced != 0u ) { st = GlmMoeSharedProjectC(b, rows, sms, stream); if ( st != LM_LAUNCH_OK ) return st; }
		if ( b->row_exact == 0u && (b->single_sequence_rows != 0u || rows >= GlmStreamExpertW1RowsC(c)) )
		{
			st = GlmMoeMmaW1ActLaunchC(b, packed_rows, sms, stream);
			if ( st == LM_LAUNCH_ERR_SHAPE )
			{
				st = GlmExpertsProjectC(b, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->gate_up_bf16, rows, packed_rows, 0u, c->hidden, b->expert_w1_rows, sms, stream);
				if ( st == LM_LAUNCH_OK && Glm52Skl2_glm52_silu_mul_packed128_256((packed_rows + 15u) / 16u, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, packed_rows) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			}
		}
		else
		{
			const SparkGpuError e = is_fp8
				? Glm52Skl2_glm52_moe_exact_w1_act_fp8(b->expert_intermediate / 4u, c->experts, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->route_source_token, b->intermediate_bf16, c->hidden)
				: Glm52Skl2_glm52_moe_exact_w1_act_bf16(b->expert_intermediate / 4u, c->experts, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->route_source_token, b->intermediate_bf16, c->hidden);
			st = e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		}
		if ( st != LM_LAUNCH_OK ) return st;
		if ( w2_sliced != 0u ) return GlmMoeMmaW2K128SlicedFinalizeLaunchC(b, rows, packed_rows, sms, stream);
		if ( w2_mma != 0u ) st = GlmMoeMmaW2K128LaunchC(b, packed_rows, sms, stream);
		else if ( rows <= 8u ) st = GlmExpertsProjectC(b, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->expert_out_bf16, rows, packed_rows, 1u, b->expert_intermediate, c->hidden, sms, stream);
		else
		{
			const SparkGpuError e = is_fp8
				? Glm52Skl2_glm52_moe_exact_w2_fp8(c->hidden / 64u, c->experts, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->expert_out_bf16, c->hidden)
				: Glm52Skl2_glm52_moe_exact_w2_bf16(c->hidden / 32u, c->experts, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->expert_out_bf16, c->hidden);
			st = e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		}
		if ( st != LM_LAUNCH_OK ) return st;
		st = GlmMoeSharedProjectC(b, rows, sms, stream);
		if ( st != LM_LAUNCH_OK ) return st;
		if ( Glm52Skl2_glm52_moe_finalize_add_128(fin_gx, rows, 1u, 0u, 1u, stream, b->expert_out_bf16, b->route_packed_row, b->route_weight, b->shared_out_bf16, b->hidden_bf16, rows, c->hidden) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return LM_LAUNCH_OK;
	}
	st = GlmMoeSharedProjectC(b, rows, sms, stream);
	if ( st == LM_LAUNCH_OK ) st = GlmExpertsProjectC(b, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->gate_up_bf16, rows, packed_rows, 0u, c->hidden, b->expert_w1_rows, sms, stream);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( b->expert_intermediate == 128u && LmIsAligned16(b->gate_up_bf16) && LmIsAligned16(b->intermediate_bf16) )
	{
		if ( Glm52Skl2_glm52_silu_mul_packed128_256((packed_rows + 15u) / 16u, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, packed_rows) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	else
		(void)NormSkl2_lm_silu_mul_pdl_bf16x8(packed_rows, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, b->expert_intermediate, 0u);
	st = GlmExpertsProjectC(b, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->expert_out_bf16, rows, packed_rows, 1u, b->expert_intermediate, c->hidden, sms, stream);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( Glm52Skl2_glm52_moe_finalize_add_128(fin_gx, rows, 1u, 0u, 1u, stream, b->expert_out_bf16, b->route_packed_row, b->route_weight, b->shared_out_bf16, b->hidden_bf16, rows, c->hidden) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline void GlmScatterSizes(const GlmState *s, uint32_t rows, uint32_t *qu, uint32_t *iu, uint32_t *pu, uint64_t *co)
{
	const GlmConfig *c = s->cfg;
	const uint64_t q = (uint64_t)rows * s->heads * GlmSlot(c) * sizeof(uint16_t);
	*co = q; *qu = GlmUnitsC(c, q);
	*iu = GlmUnitsC(c, q + (uint64_t)rows * c->selected * GLM_CANDIDATE_BYTES);
	*pu = GlmUnitsC(c, (uint64_t)rows * s->heads * GlmPartialFloats(c) * sizeof(float));
}

static inline SparkKvShardSectionLayout GlmGatherLayout(const GlmState *s, uint32_t old_bound)
{
	const GlmConfig *c = s->cfg;
	const uint32_t align = GlmSlotAlign(c);
	return SparkKvShardSectionLayoutBuild(SparkKvShardGatherKeys(s->shard, old_bound), GlmSlotBytes(c), GlmUnitBytes(c), align, s->base.max_rows / align * align);
}

static inline uint32_t GlmSelectionRegime(void *ctx, uint32_t row)
{
	const GlmRegime *r = (const GlmRegime *)ctx;
	return r->positions[row] + 1u > r->selected ? 1u : 0u;
}

static inline uint32_t GlmOldBound(const uint32_t *pos, uint32_t rows)
{
	uint32_t first = pos[0], end = pos[0] + 1u, contig = 1u;
	for ( uint32_t r = 1u; r < rows; ++r )
	{
		if ( pos[r] < pos[r - 1u] ) return UINT32_MAX;
		if ( pos[r] - pos[r - 1u] > 1u ) contig = 0u;
		end = pos[r] + 1u;
	}
	return contig != 0u ? first : end;
}

static inline uint64_t GlmPlan(void *model, uint8_t *base, uint32_t lane)
{
	GlmState *s = (GlmState *)model;
	const GlmConfig *c = s->cfg;
	const uint64_t rows = s->base.max_rows, packed = rows * c->top_k, deg = s->base.tp_degree;
	const uint64_t share = (rows + deg - 1u) / deg, hidden = share * deg * c->hidden * sizeof(uint16_t);
	const uint64_t width = GlmProjectionSliceWidthC(c, s->base.tp_degree), heads = s->heads;
	const uint64_t coop_min = (uint64_t)((c->heads + LM_LATENT_SHARD_QUERIES - 1u) / LM_LATENT_SHARD_QUERIES) * LM_LATENT_SHARD_COOP_MAX_SPLITS * LM_LATENT_SHARD_QUERIES * LM_LATENT_SHARD_RECORD_FLOATS(c->latent) * sizeof(float);
	const uint64_t eo_b = packed * c->hidden * sizeof(uint16_t);
	(void)lane;
	const CudaStageSlice plan[] = {
		{ (void **)&s->hidden, hidden }, { (void **)&s->residual, hidden }, { (void **)&s->normed, hidden },
		{ (void **)&s->row_share, share * c->hidden * sizeof(uint16_t) }, { (void **)&s->row_normed, share * c->hidden * sizeof(uint16_t) },
		{ (void **)&s->q_compressed, rows * c->query_a * sizeof(uint16_t) },
		{ (void **)&s->q_input, c->query_concat ? rows * GlmQueryInput(c) * sizeof(uint16_t) : 0u },
		{ (void **)&s->q, rows * heads * GlmQueryHead(c) * sizeof(uint16_t) },
		{ (void **)&s->query_latent, rows * heads * c->latent * sizeof(uint16_t) }, { (void **)&s->query_rope, rows * heads * c->rope * sizeof(uint16_t) },
		{ (void **)&s->index_query, rows * GlmIndexQuery(c) * sizeof(uint16_t) }, { (void **)&s->index_key, rows * c->index_dim * sizeof(uint16_t) },
		{ (void **)&s->index_head, rows * c->index_heads * sizeof(float) }, { (void **)&s->kv_slot, rows * GlmSlot(c) * sizeof(uint16_t) },
		{ (void **)&s->attention_latent, rows * heads * c->latent * sizeof(uint16_t) }, { (void **)&s->attention_value, rows * heads * c->value * sizeof(uint16_t) },
		{ (void **)&s->attention_out, hidden }, { (void **)&s->projection_local, rows * width * sizeof(uint16_t) }, { (void **)&s->projection_gather, deg * rows * width * sizeof(uint16_t) },
		{ (void **)&s->gate_up, rows * (2u * GlmMlpScratchInter(c) / deg) * sizeof(uint16_t) }, { (void **)&s->intermediate, rows * (GlmMlpScratchInter(c) / deg) * sizeof(uint16_t) },
		{ (void **)&s->expert_out, eo_b > coop_min ? eo_b : coop_min }, { (void **)&s->shared_out, hidden },
		{ (void **)&s->router_logits, rows * c->experts * sizeof(float) }, { (void **)&s->selection_scores, (uint64_t)s->selection_rows * s->max_positions * sizeof(float) },
		{ (void **)&s->gate_bottleneck, rows * c->norm_gate_rank * sizeof(float) }, { (void **)&s->selected, rows * c->selected * sizeof(uint32_t) },
		{ (void **)&s->topk_values, s->topk_entries * sizeof(float) }, { (void **)&s->topk_positions, s->topk_entries * sizeof(uint32_t) },
		{ (void **)&s->route_expert, packed * sizeof(uint32_t) }, { (void **)&s->route_weight, packed * sizeof(float) },
		{ (void **)&s->route_source, packed * sizeof(uint32_t) }, { (void **)&s->route_packed, packed * sizeof(uint32_t) },
		{ (void **)&s->group_offset, (c->experts + 1u) * sizeof(uint32_t) }, { (void **)&s->tile_prefix_w1, (c->experts + 1u) * sizeof(uint32_t) }, { (void **)&s->tile_prefix_w2, (c->experts + 1u) * sizeof(uint32_t) },
		{ (void **)&s->positions, rows * sizeof(uint32_t) }, { (void **)&s->wave_slots, rows * sizeof(uint32_t) }, { (void **)&s->order, rows * sizeof(uint32_t) },
		{ (void **)&s->padded_positions, (uint64_t)s->select_rows_max * sizeof(uint32_t) }, { (void **)&s->padded_slots, (uint64_t)s->select_rows_max * sizeof(uint32_t) },
		{ (void **)&s->context_lengths, (uint64_t)s->base.slots * sizeof(uint32_t) }, { (void **)&s->block_table, (uint64_t)GLM_PREFILL_TABLE_BLOCKS(s->base.max_rows) * sizeof(uint32_t) },
		{ (void **)&s->union_positions, s->union_entries * sizeof(uint32_t) }, { (void **)&s->union_masks, s->union_entries * sizeof(uint8_t) },
		{ (void **)&s->union_counts, s->union_entries != 0u ? (uint64_t)GLM_PREFILL_TABLE_BLOCKS(s->base.max_rows) * sizeof(uint32_t) : 0u },
		{ (void **)&s->shard_send, (uint64_t)s->indexing_units_max * GlmUnitBytes(c) }, { (void **)&s->shard_received, deg * s->indexing_units_max * GlmUnitBytes(c) },
		{ (void **)&s->shard_partials, deg * s->partial_units_max * GlmUnitBytes(c) }, { (void **)&s->shard_partials_received, deg * s->partial_units_max * GlmUnitBytes(c) },
		{ (void **)&s->shard_split_done, (uint64_t)s->scatter_rows * ((c->heads + LM_LATENT_SHARD_QUERIES - 1u) / LM_LATENT_SHARD_QUERIES) * sizeof(uint32_t) },
		{ (void **)&s->index_bitmaps, (uint64_t)s->scatter_rows * 2u * LmIndexSelectBitmapWords(s->max_positions) * sizeof(uint32_t) },
		{ (void **)&s->latent_pack, s->latent_bytes }, { (void **)&s->latent_pool, deg * s->latent_bytes + rows * GlmSlotBytes(c) },
		{ (void **)&s->latent_remap, (uint64_t)s->max_positions * sizeof(uint32_t) },
		{ (void **)&s->select_local, (uint64_t)s->select_rows_max * c->selected * sizeof(uint32_t) },
		{ (void **)&s->select_candidates, (uint64_t)s->select_rows_max * c->selected * sizeof(uint64_t) },
		{ (void **)&s->select_received, (uint64_t)s->select_rows_max * c->selected * sizeof(uint64_t) },
		{ (void **)&s->select_merged, (uint64_t)s->select_rows_max / deg * c->selected * sizeof(uint32_t) },
		{ (void **)&s->rows_zero, rows * sizeof(uint32_t) },
		{ (void **)&s->plan, ((uint64_t)GLM_PLAN_ARRAYS * s->base.slots + GLM_PLAN_WORDS) * sizeof(uint32_t) },
		{ (void **)&s->digest, GLM_DIGEST_WORDS * sizeof(unsigned long long) },
	};
	return CUDA_STAGE_PLACE(plan, base);
}

static inline SparkStatus GlmSize(GlmState *s)
{
	const GlmConfig *c = s->cfg;
	uint64_t co;
	s->selection_rows = LmTopkExactSelectionRows(s->base.max_rows, s->max_positions);
	s->topk_entries = LmTopkExactScratchEntries(s->selection_rows, s->max_positions, c->selected);
	s->union_entries = s->max_positions > c->selected ? LmPrefillSparseUnionEntriesC(GLM_PREFILL_QUERIES, GLM_PREFILL_TABLE_BLOCKS(s->base.max_rows), GLM_PREFILL_HEADS, c->selected) : 0u;
	GlmScatterSizes(s, s->scatter_rows, &s->query_units_max, &s->indexing_units_max, &s->partial_units_max, &co);
	s->latent_max = GlmGatherLayout(s, s->max_positions);
	if ( s->latent_max.chunks == 0u ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->latent_bytes = (uint64_t)s->latent_max.chunks * s->latent_max.chunk_bytes;
	s->tail_slot = s->base.tp_degree * s->latent_bytes / s->latent_max.slot_bytes;
	s->select_rows_max = (s->base.max_rows + s->base.tp_degree - 1u) / s->base.tp_degree * s->base.tp_degree;
	const uint64_t packed = (uint64_t)s->base.max_rows * c->top_k;
	const uint64_t min_coop = (uint64_t)((c->heads + LM_LATENT_SHARD_QUERIES - 1u) / LM_LATENT_SHARD_QUERIES) * LM_LATENT_SHARD_COOP_MAX_SPLITS * LM_LATENT_SHARD_QUERIES * LM_LATENT_SHARD_RECORD_FLOATS(c->latent) * sizeof(float);
	const uint64_t eo_b = packed * c->hidden * sizeof(uint16_t);
	s->shard_coop_floats = (eo_b > min_coop ? eo_b : min_coop) / sizeof(float);
	s->shard_split_done_count = s->scatter_rows * ((c->heads + LM_LATENT_SHARD_QUERIES - 1u) / LM_LATENT_SHARD_QUERIES);
	s->base.arena_bytes = GlmPlan(s, 0, 0u);
	return SPARK_STATUS_OK;
}

static inline uint32_t GlmContractBytes(const char *text, uint8_t digest[SPARK_GLM52_STAGEPACK_SHA256_BYTES])
{
	if ( strlen(text) != 2u * SPARK_GLM52_STAGEPACK_SHA256_BYTES ) return 0u;
	for ( uint32_t i = 0u; i < SPARK_GLM52_STAGEPACK_SHA256_BYTES; ++i )
	{
		uint32_t v = 0u;
		for ( uint32_t n = 0u; n < 2u; ++n )
		{
			const char ch = text[2u * i + n];
			const uint32_t d = ch >= '0' && ch <= '9' ? (uint32_t)(ch - '0') : (ch >= 'a' && ch <= 'f' ? (uint32_t)(ch - 'a' + 10) : 16u);
			if ( d > 15u ) return 0u;
			v = v * 16u + d;
		}
		digest[i] = (uint8_t)v;
	}
	return 1u;
}

static inline uint32_t GlmBytesZero(const uint8_t *b, uint32_t n) { for ( uint32_t i = 0u; i < n; ++i ) if ( b[i] != 0u ) return 0u; return 1u; }
static inline uint32_t GlmRangesOverlap(uint64_t a, uint64_t ab, uint64_t b, uint64_t bb) { return ab != 0u && bb != 0u && a < b + bb && b < a + ab ? 1u : 0u; }
static inline SparkStatus GlmPackFail(const char *tag, const char *path, const char *reason) { fprintf(stderr, "%s: pack %s refused: %s\n", tag, path, reason); SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR); }

static inline SparkStatus GlmPackRead(GlmState *s, const char *path)
{
	const GlmConfig *c = s->cfg;
	SparkGlm52StagePackHeader *h = &s->header;
	uint8_t contract[SPARK_GLM52_STAGEPACK_SHA256_BYTES];
	uint64_t layer_seen[GLM_MAX_LAYERS], global_seen = 0u, dir_end;
	FILE *file = fopen(path, "rb");
	long end;
	if ( !file ) return GlmPackFail(c->tag, path, "cannot open");
	memset(layer_seen, 0, sizeof(layer_seen));
	if ( fread(h, 1u, sizeof(*h), file) != sizeof(*h) || fseek(file, 0, SEEK_END) != 0 || (end = ftell(file)) <= 0 ) { fclose(file); return GlmPackFail(c->tag, path, "header unreadable"); }
	s->file_bytes = (uint64_t)end;
	if ( h->magic != SPARK_GLM52_STAGEPACK_MAGIC || h->format_version != SPARK_GLM52_STAGEPACK_FORMAT_VERSION || h->header_bytes != SPARK_GLM52_STAGEPACK_HEADER_BYTES ||
		h->directory_entry_bytes != SPARK_GLM52_STAGEPACK_ENTRY_BYTES || h->codec_abi_version != SPARK_WEIGHT_CODEC_ABI_VERSION )
		{ fclose(file); return GlmPackFail(c->tag, path, "not version 3 glm52 stage pack"); }
	if ( (h->flags & ~SPARK_GLM52_STAGEPACK_KNOWN_FLAGS) != 0u || (h->flags & SPARK_GLM52_STAGEPACK_FLAG_MTP) != 0u )
		{ fclose(file); return GlmPackFail(c->tag, path, "MTP or unknown flags"); }
	if ( SparkGlm52StagePackHeaderTpDegree(h) != s->base.tp_degree || SparkGlm52StagePackHeaderTpRank(h) != s->base.tp_rank ||
		h->tensor_count == 0u || h->tensor_count > GLM_MAX_TENSORS || h->stage_count != 1u || h->stage_index != 0u || h->first_layer_index != 0u ||
		h->layer_count != c->layers || h->total_layer_count != c->layers || h->hidden_dimension != c->hidden || h->vocab_count != c->vocab || h->routed_expert_count != c->experts )
		{ fclose(file); SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH); }
	if ( h->linear_weight_codec != c->linear_codec || h->expert_weight_codec != c->expert_codec || h->kv_cache_codec != SPARK_WEIGHT_CODEC_BF16 )
		{ fclose(file); return GlmPackFail(c->tag, path, "codec mismatch"); }
	if ( GlmContractBytes(c->contract, contract) == 0u || memcmp(h->contract_sha256, contract, sizeof(contract)) != 0 ||
		h->model_revision[SPARK_GLM52_STAGEPACK_MODEL_REVISION_BYTES - 1u] != '\0' || strcmp(h->model_revision, c->revision) != 0 ||
		GlmBytesZero(h->source_config_sha256, sizeof(h->source_config_sha256)) != 0u || GlmBytesZero(h->pack_recipe_sha256, sizeof(h->pack_recipe_sha256)) != 0u )
		{ fclose(file); return GlmPackFail(c->tag, path, "contract or revision mismatch"); }
	dir_end = h->directory_offset + (uint64_t)h->tensor_count * h->directory_entry_bytes;
	if ( h->file_bytes != s->file_bytes || h->directory_offset < h->header_bytes || h->directory_offset % SPARK_GLM52_STAGEPACK_ALIGNMENT_BYTES != 0u ||
		dir_end > s->file_bytes || fseek(file, (long)h->directory_offset, SEEK_SET) != 0 || fread(s->entries, h->directory_entry_bytes, h->tensor_count, file) != h->tensor_count )
		{ fclose(file); return GlmPackFail(c->tag, path, "directory out of bounds"); }
	fclose(file);
	s->entry_count = h->tensor_count;
	const SparkGlm52StagePackGeometry *pg = c->pack_geometry();
	for ( uint32_t i = 0u; i < s->entry_count; ++i )
	{
		const SparkGlm52StagePackEntry *e = &s->entries[i];
		SparkGlm52StagePackTensorShape sh;
		if ( SparkGlm52StagePackExpectedShapeFor(pg, e->tensor_kind, e->layer_index, c->linear_codec, c->expert_codec, s->base.tp_degree, &sh) < 0 ||
			e->payload_type != sh.payload_type || e->weight_codec != sh.weight_codec || e->scale_encoding != sh.scale_encoding ||
			e->group_count != sh.group_count || e->rows != sh.rows || e->columns != sh.columns )
			return GlmPackFail(c->tag, path, "unexpected tensor shape");
		const uint64_t pay = SparkGlm52StagePackExpectedPayloadBytes(&sh), sc = SparkGlm52StagePackExpectedScaleBytes(&sh);
		if ( pay == 0u || e->payload_bytes != pay || e->scale_bytes != sc || e->payload_offset % SPARK_GLM52_STAGEPACK_ALIGNMENT_BYTES != 0u ||
			e->payload_offset < dir_end || e->payload_offset > s->file_bytes || e->payload_bytes > s->file_bytes - e->payload_offset ||
			(sc == 0u && e->scale_offset != 0u) || (sc != 0u && (e->scale_offset % SPARK_GLM52_STAGEPACK_ALIGNMENT_BYTES != 0u || e->scale_offset < dir_end || e->scale_offset > s->file_bytes || e->scale_bytes > s->file_bytes - e->scale_offset)) )
			return GlmPackFail(c->tag, path, "bad tensor offsets");
		const uint64_t bit = UINT64_C(1) << e->tensor_kind;
		if ( e->layer_index == SPARK_GLM52_STAGEPACK_GLOBAL_LAYER )
			{ if ( (global_seen & bit) != 0u ) return GlmPackFail(c->tag, path, "duplicate global"); global_seen |= bit; }
		else
			{ if ( (layer_seen[e->layer_index] & bit) != 0u ) return GlmPackFail(c->tag, path, "duplicate layer tensor"); layer_seen[e->layer_index] |= bit; }
		for ( uint32_t j = 0u; j < i; ++j )
		{
			const SparkGlm52StagePackEntry *r = &s->entries[j];
			if ( GlmRangesOverlap(e->payload_offset, e->payload_bytes, r->payload_offset, r->payload_bytes) ||
				GlmRangesOverlap(e->payload_offset, e->payload_bytes, r->scale_offset, r->scale_bytes) ||
				GlmRangesOverlap(e->scale_offset, e->scale_bytes, r->payload_offset, r->payload_bytes) ||
				GlmRangesOverlap(e->scale_offset, e->scale_bytes, r->scale_offset, r->scale_bytes) )
				return GlmPackFail(c->tag, path, "overlapping tensors");
		}
		if ( GlmRangesOverlap(e->payload_offset, e->payload_bytes, e->scale_offset, e->scale_bytes) ) return GlmPackFail(c->tag, path, "payload overlaps scale");
	}
	if ( global_seen != ((UINT64_C(1) << SPARK_GLM52_STAGEPACK_TENSOR_EMBEDDING) | (UINT64_C(1) << SPARK_GLM52_STAGEPACK_TENSOR_FINAL_NORM) | (UINT64_C(1) << SPARK_GLM52_STAGEPACK_TENSOR_LM_HEAD)) )
		return GlmPackFail(c->tag, path, "missing global tensor");
	for ( uint32_t l = 0u; l < c->layers; ++l )
	{
		uint64_t exp = 0u; SparkGlm52StagePackTensorShape sh;
		for ( uint32_t k = SPARK_GLM52_STAGEPACK_TENSOR_ATTN_NORM; k < GLM_TENSOR_KINDS; ++k )
			if ( SparkGlm52StagePackExpectedShapeFor(pg, k, l, c->linear_codec, c->expert_codec, s->base.tp_degree, &sh) == 0 ) exp |= UINT64_C(1) << k;
		if ( layer_seen[l] != exp ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline const SparkGlm52StagePackEntry *GlmFindEntry(const GlmState *s, uint32_t kind, uint32_t layer)
{
	for ( uint32_t i = 0u; i < s->entry_count; ++i )
		if ( s->entries[i].tensor_kind == kind && s->entries[i].layer_index == layer ) return &s->entries[i];
	return 0;
}

static inline void GlmStaging(GlmState *s, uint32_t *st)
{
	s->host_staging = st; s->host_order = st; s->host_positions = st + s->base.max_rows; s->host_slots = s->host_positions + s->base.max_rows;
}

static inline void GlmRelease(void *model)
{
	GlmState *s = (GlmState *)model;
	if ( s->rope_table != 0 ) (void)SparkGpuFree(s->rope_table);
	if ( s->host_staging != 0 ) (void)SparkGpuFreeHost(s->host_staging);
	if ( s->error_words != 0 ) (void)SparkGpuFreeHost(s->error_words);
}

static inline SparkStatus GlmArrange(void *model)
{
	GlmState *s = (GlmState *)model;
	const GlmConfig *c = s->cfg;
	uint32_t ord = 0u;
	for ( uint32_t l = 0u; l < c->layers; ++l ) s->layers[l].index_ordinal = GlmFullIndexerC(c, l) != 0u ? ord++ : UINT32_MAX;
	if ( ord != c->index_layers || !s->final_norm ) { fprintf(stderr, "%s: %u indexer layers bound, need %u\n", c->tag, ord, c->index_layers); SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH); }
	return SPARK_STATUS_OK;
}

static inline SparkStatus GlmUpload(void *model)
{
	GlmState *s = (GlmState *)model;
	const GlmConfig *c = s->cfg;
	if ( SparkGpuHostAlloc((void **)&s->host_staging, 3u * (uint64_t)s->base.max_rows * sizeof(uint32_t) + 64u, SPARK_GPU_HOST_ALLOC_PORTABLE) != SPARK_GPU_SUCCESS )
		{ s->host_staging = 0; SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	GlmStaging(s, s->host_staging);
	if ( SparkGpuHostAlloc((void **)&s->error_words, SPARK_STAGE_RUNNER_LANES * sizeof(LmKvAccessError), SPARK_GPU_HOST_ALLOC_PORTABLE | SPARK_GPU_HOST_ALLOC_MAPPED) != SPARK_GPU_SUCCESS )
		{ s->error_words = 0; SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	memset(s->error_words, 0, SPARK_STAGE_RUNNER_LANES * sizeof(LmKvAccessError));
	if ( SparkGpuHostGetDevicePointer((void **)&s->error_device, s->error_words, 0u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	s->base.kv_error = s->error_device;
	if ( GlmRopeTable(c) != 0u )
	{
		float freqs[128];
		const size_t bytes = (size_t)(c->rope / 2u) * sizeof(float);
		SparkRopeYarnRampTable(freqs, c->rope, c->rope_theta, c->rope_factor, c->rope_beta_fast, c->rope_beta_slow, c->rope_original_positions);
		if ( SparkGpuMalloc((void **)&s->rope_table, bytes) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpy(s->rope_table, freqs, bytes, SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ( s->shard_split_done != 0 && s->shard_split_done_count != 0u &&
		SparkGpuMemset(s->shard_split_done, 0, (size_t)s->shard_split_done_count * sizeof(uint32_t)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	fprintf(stderr, "%s rank=%u arena_bytes=%llu rows=%u slots=%u positions=%u scatter_units=%u/%u/%u gather_latent=%u x %u units select_rows=%u\n",
		c->tag, s->base.tp_rank, (unsigned long long)s->base.arena_bytes, s->base.max_rows, s->base.slots, s->max_positions,
		s->query_units_max, s->indexing_units_max, s->partial_units_max, s->latent_max.chunks, s->latent_max.chunk_units, s->select_rows_max);
	return SPARK_STATUS_OK;
}

static inline void GlmInitSpec(GlmState *s, const GlmConfig *c)
{
	memset(&s->spec, 0, sizeof(s->spec));
	s->cfg = c; s->base.spec = &s->spec;
	s->spec.tag = c->tag; s->spec.report_tag = c->report_tag; s->spec.cfg = c;
	s->spec.tp_degree = c->tp_degree; s->spec.hidden = c->hidden; s->spec.vocab = c->vocab; s->spec.layers = c->layers;
	s->spec.epsilon = c->rms_epsilon; s->spec.state_bytes = (uint32_t)sizeof(GlmState);
	s->spec.plan = GlmPlan; s->spec.arrange = GlmArrange; s->spec.upload = GlmUpload; s->spec.release = GlmRelease;
}

static inline SparkStatus GlmOpenWith(const GlmConfig *c, const SparkStageRunnerModelOpen *request, void **model_out, SparkStageRunnerModelGeometry *geometry)
{
	const SparkStageRunnerConfiguration *conf = request != 0 ? request->configuration : 0;
	GlmState *s;
	SparkStatus st;
	if ( !conf || !request->services || !model_out || !geometry || conf->stage_count != 1u || conf->tp_degree != c->tp_degree ||
		conf->max_input_row_count == 0u || conf->max_input_row_count % c->tp_degree != 0u || conf->state_budget_bytes == 0u || conf->kv_pages_per_sequence == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	s = (GlmState *)calloc(1u, sizeof(*s));
	if ( !s ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	GlmInitSpec(s, c);
	s->base.services = request->services; s->base.tp_degree = conf->tp_degree; s->base.tp_rank = conf->tp_rank;
	s->base.max_rows = conf->max_input_row_count;
	s->base.slots = conf->resident_sequence_capacity > conf->max_active_sequence_count ? conf->resident_sequence_capacity : conf->max_active_sequence_count;
	for ( uint32_t l = 0u; l < c->layers; ++l ) s->tap_output[l] = -1;
	s->heads = c->heads / s->base.tp_degree;
	s->scatter_rows = s->base.max_rows < GLM_SCATTER_ROWS ? s->base.max_rows : GLM_SCATTER_ROWS;
	if ( (uint64_t)conf->kv_pages_per_sequence * GLM_PAGE_SLOTS > c->max_positions ) { free(s); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	s->max_positions = conf->kv_pages_per_sequence * GLM_PAGE_SLOTS;
	s->shard.degree = s->base.tp_degree; s->shard.rank = s->base.tp_rank; s->shard.grain = 1u;
	if ( s->heads != GLM_PREFILL_HEADS || SparkKvShardValid(s->shard, GLM_PAGE_SLOTS) == 0u ) { free(s); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	{
		const uint32_t w1s = GlmStreamExpertW1RowsC(c), below = s->base.max_rows < w1s ? s->base.max_rows : w1s - 1u;
		if ( (uint64_t)below * c->top_k > (uint64_t)LM_SKINNY_GROUPED_MAX_MEAN_ROWS * c->experts ) { free(s); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	}
	st = GlmPackRead(s, conf->rank_pack_path);
	if ( st == SPARK_STATUS_OK ) st = GlmSize(s);
	if ( st == SPARK_STATUS_OK && s->base.arena_bytes > conf->state_budget_bytes ) st = SPARK_STATUS_CAPACITY_EXCEEDED;
	if ( st != SPARK_STATUS_OK ) { free(s); return st; }
	memset(geometry, 0, sizeof(*geometry));
	const SparkGlm52StagePackEntry *em = GlmFindEntry(s, SPARK_GLM52_STAGEPACK_TENSOR_EMBEDDING, SPARK_GLM52_STAGEPACK_GLOBAL_LAYER);
	const SparkGlm52StagePackEntry *nm = GlmFindEntry(s, SPARK_GLM52_STAGEPACK_TENSOR_FINAL_NORM, SPARK_GLM52_STAGEPACK_GLOBAL_LAYER);
	const SparkGlm52StagePackEntry *hd = GlmFindEntry(s, SPARK_GLM52_STAGEPACK_TENSOR_LM_HEAD, SPARK_GLM52_STAGEPACK_GLOBAL_LAYER);
	geometry->hidden = c->hidden; geometry->vocab = c->vocab; geometry->total_layers = c->layers; geometry->first_layer = 0u; geometry->layer_count = c->layers;
	geometry->rms_epsilon = c->rms_epsilon; geometry->pack_bytes = s->file_bytes;
	geometry->embed_offset = em->payload_offset; geometry->embed_bytes = em->payload_bytes; geometry->embed_rows = em->rows;
	geometry->head_norm_offset = nm->payload_offset; geometry->head_norm_bytes = nm->payload_bytes;
	geometry->head_offset = hd->payload_offset; geometry->head_bytes = hd->payload_bytes; geometry->head_rows = hd->rows;
	geometry->head_norm_f32 = 0u; geometry->head_prenormed = 1u;
	geometry->kv_layer_count = c->layers; geometry->kv_layer_page_bytes = (uint64_t)GLM_PAGE_SLOTS * GlmSlotBytes(c);
	geometry->kv_second_layer_count = c->index_layers; geometry->kv_second_layer_page_bytes = GlmIndexKvPageBytes(c);
	geometry->kv_shard = s->shard; geometry->tree_verify = 1u; geometry->tree_slot_grain = s->shard.degree * s->shard.grain;
	geometry->experts = c->experts; geometry->top_k = c->top_k;
	for ( uint32_t l = c->first_routed; l < c->layers; ++l )
	{
		s->w1_offset[l] = GlmFindEntry(s, SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_UP_GATE, l)->payload_offset;
		s->w2_offset[l] = GlmFindEntry(s, SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_DOWN, l)->payload_offset;
	}
	geometry->expert_w1_offset = s->w1_offset; geometry->expert_w2_offset = s->w2_offset;
	*model_out = s;
	return SPARK_STATUS_OK;
}

static inline SparkStatus GlmManifestCheck(void *model, const struct SparkWeightdManifest *manifest)
{
	const GlmState *s = (const GlmState *)model;
	uint64_t covered = 0u;
	for ( uint32_t i = 0u; i < s->entry_count; ++i )
	{
		const SparkGlm52StagePackEntry *e = &s->entries[i];
		if ( e->tensor_kind != SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_UP_GATE && e->tensor_kind != SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_DOWN ) continue;
		const SparkStatus st = SparkExpertPlanesCovered(manifest, e->tensor_kind, e->layer_index, e->weight_codec, e->scale_encoding,
			e->group_count, e->payload_offset, e->payload_bytes, e->scale_offset, e->scale_bytes, &covered);
		if ( st != SPARK_STATUS_OK ) return st;
	}
	if ( covered != manifest->range_count ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

static inline GlmLinearWeight *GlmLinearField(GlmLayer *l, uint32_t kind)
{
	switch ( kind )
	{
	case SPARK_GLM52_STAGEPACK_TENSOR_Q_A: return &l->q_a; case SPARK_GLM52_STAGEPACK_TENSOR_Q_B: return &l->q_b;
	case SPARK_GLM52_STAGEPACK_TENSOR_KV_A: return &l->kv_a; case SPARK_GLM52_STAGEPACK_TENSOR_ATTN_OUTPUT: return &l->o_proj;
	case SPARK_GLM52_STAGEPACK_TENSOR_INDEX_Q: return &l->index_q; case SPARK_GLM52_STAGEPACK_TENSOR_INDEX_K: return &l->index_k;
	case SPARK_GLM52_STAGEPACK_TENSOR_DENSE_GATE_UP: return &l->dense_gate_up; case SPARK_GLM52_STAGEPACK_TENSOR_DENSE_DOWN: return &l->dense_down;
	case SPARK_GLM52_STAGEPACK_TENSOR_SHARED_GATE_UP: return &l->shared_gate_up; case SPARK_GLM52_STAGEPACK_TENSOR_SHARED_DOWN: return &l->shared_down;
	default: return 0;
	}
}

static inline SparkStatus GlmBind(void *model, SparkWeightdLazyPack *lp, SparkStageRunnerModelGeometry *geometry)
{
	GlmState *s = (GlmState *)model;
	const GlmConfig *c = s->cfg;
	const uint32_t scaled = GlmLinearScaledC(c);
	(void)geometry;
	for ( uint32_t i = 0u; i < s->entry_count; ++i )
	{
		const SparkGlm52StagePackEntry *e = &s->entries[i];
		GlmLayer *l = e->layer_index != SPARK_GLM52_STAGEPACK_GLOBAL_LAYER ? &s->layers[e->layer_index] : 0;
		const void *p = 0, *sc = 0;
		if ( e->tensor_kind == SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_UP_GATE ) { l->up_gate_payload = e->payload_offset; l->up_gate_scale = e->scale_offset; continue; }
		if ( e->tensor_kind == SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_DOWN ) { l->down_payload = e->payload_offset; l->down_scale = e->scale_offset; continue; }
		if ( e->tensor_kind == SPARK_GLM52_STAGEPACK_TENSOR_EMBEDDING || e->tensor_kind == SPARK_GLM52_STAGEPACK_TENSOR_LM_HEAD ) continue;
		if ( SparkGlm52StagePackKindIsLinear(e->tensor_kind) != 0u )
		{
			GlmLinearWeight *f = GlmLinearField(l, e->tensor_kind);
			if ( !f || e->weight_codec != c->linear_codec || (e->scale_bytes != 0u ? 1u : 0u) != scaled ||
				SparkWeightdLazyPackSlice(lp, e->payload_offset, e->payload_bytes, &p) != SPARK_STATUS_OK || !p ||
				(scaled != 0u && (SparkWeightdLazyPackSlice(lp, e->scale_offset, e->scale_bytes, &sc) != SPARK_STATUS_OK || !sc)) )
				SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
			f->weight = (const uint8_t *)p; f->scale = (const float *)sc;
			continue;
		}
		if ( SparkWeightdLazyPackSlice(lp, e->payload_offset, e->payload_bytes, &p) != SPARK_STATUS_OK || !p ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		switch ( e->tensor_kind )
		{
		case SPARK_GLM52_STAGEPACK_TENSOR_FINAL_NORM: s->final_norm = (const uint16_t *)p; break;
		case SPARK_GLM52_STAGEPACK_TENSOR_ATTN_NORM: l->attn_norm = (const uint16_t *)p; break;
		case SPARK_GLM52_STAGEPACK_TENSOR_Q_A_NORM: l->q_a_norm = (const uint16_t *)p; break;
		case SPARK_GLM52_STAGEPACK_TENSOR_KV_A_NORM: l->kv_a_norm = (const uint16_t *)p; break;
		case SPARK_GLM52_STAGEPACK_TENSOR_KV_B_KEY_TRANSPOSED: l->kv_b_key = (const uint16_t *)p; break;
		case SPARK_GLM52_STAGEPACK_TENSOR_KV_B_VALUE: l->kv_b_value = (const uint16_t *)p; break;
		case SPARK_GLM52_STAGEPACK_TENSOR_POST_ATTN_NORM: l->post_norm = (const uint16_t *)p; break;
		case SPARK_GLM52_STAGEPACK_TENSOR_INDEX_HEAD: l->index_head = (const uint16_t *)p; break;
		case SPARK_GLM52_STAGEPACK_TENSOR_INDEX_NORM_WEIGHT: l->index_norm_weight = (const uint16_t *)p; break;
		case SPARK_GLM52_STAGEPACK_TENSOR_INDEX_NORM_BIAS: l->index_norm_bias = (const uint16_t *)p; break;
		case SPARK_GLM52_STAGEPACK_TENSOR_ROUTER: l->router = (const uint16_t *)p; break;
		case SPARK_GLM52_STAGEPACK_TENSOR_ROUTER_CORRECTION: l->router_bias = (const float *)p; break;
		case SPARK_GLM52_STAGEPACK_TENSOR_ATTN_NORM_GATE_DOWN: l->attn_gate_down = (const uint16_t *)p; break;
		case SPARK_GLM52_STAGEPACK_TENSOR_ATTN_NORM_GATE_UP: l->attn_gate_up = (const uint16_t *)p; break;
		case SPARK_GLM52_STAGEPACK_TENSOR_POST_NORM_GATE_DOWN: l->post_gate_down = (const uint16_t *)p; break;
		case SPARK_GLM52_STAGEPACK_TENSOR_POST_NORM_GATE_UP: l->post_gate_up = (const uint16_t *)p; break;
		default: SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
	}
	return SparkGpuStageAllocate(&s->spec, s);
}

static inline SparkStatus GlmAttachKv(void *model, const SparkStageRunnerKv *kv)
{
	GlmState *s = (GlmState *)model;
	const GlmConfig *c = s->cfg;
	if ( !kv || !kv->pool || !kv->page_table || kv->pool_page_count == 0u || kv->sequence_count == 0u ||
		kv->page_table_stride < s->max_positions / GLM_PAGE_SLOTS || s->shard.degree == 0u ||
		kv->second_layer_stride_bytes < (uint64_t)kv->pool_page_count * (GlmIndexKvPageBytes(c) / s->shard.degree) ||
		kv->layer_count != c->layers || kv->layer_page_bytes != (uint64_t)GLM_PAGE_SLOTS * GlmSlotBytes(c) ||
		kv->layer_stride_bytes != (uint64_t)GLM_PAGE_SLOTS * GlmSlotBytes(c) / s->base.tp_degree || !kv->second_pool ||
		kv->second_layer_count != c->index_layers || kv->second_layer_page_bytes != GlmIndexKvPageBytes(c) || kv->sequence_count > s->base.slots ||
		kv->context_shard.degree != s->shard.degree || kv->context_shard.rank != s->shard.rank || kv->context_shard.grain != s->shard.grain )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	s->kv_pool = kv->pool; s->kv_layer_stride = kv->layer_stride_bytes; s->index_pool = kv->second_pool; s->index_layer_stride = kv->second_layer_stride_bytes;
	s->page_table = kv->page_table; s->page_table_stride = kv->page_table_stride; s->pool_page_count = kv->pool_page_count; s->sequence_count = kv->sequence_count;
	s->base.kv_attached = 1u;
	return SPARK_STATUS_OK;
}

static inline void GlmView(const GlmState *s, LmKvView *v, uint8_t *pool)
{
	v->pool = pool; v->page_table = s->page_table; v->page_table_stride = s->page_table_stride;
	v->sequence_count = s->sequence_count; v->pool_page_count = s->pool_page_count; v->access_error = s->base.kv_error;
}

static inline void GlmBindLayer(const GlmState *s, const GlmWave *w, uint32_t layer, uint16_t *hidden, const uint32_t *pos, const uint32_t *slots, GlmBuffers *b)
{
	const GlmConfig *c = s->cfg;
	const GlmLayer *lw = &s->layers[layer];
	memset(b, 0, sizeof(*b));
	b->cfg = c; b->tp_degree = s->base.tp_degree; b->tp_rank = s->base.tp_rank; b->row_exact = w->exact;
	b->attn_heads = s->heads; b->q_b_rows = s->heads * GlmQueryHead(c); b->attn_output_columns = s->heads * c->value;
	b->dense_gate_up_rows = 2u * c->dense_inter / s->base.tp_degree; b->dense_intermediate = c->dense_inter / s->base.tp_degree;
	b->expert_w1_rows = 2u * c->expert_inter / s->base.tp_degree; b->expert_intermediate = c->expert_inter / s->base.tp_degree;
	b->shared_gate_up_rows = 2u * c->expert_inter / s->base.tp_degree; b->shared_intermediate = c->expert_inter / s->base.tp_degree;
	b->weights = lw; b->hidden_bf16 = hidden; b->residual_bf16 = s->residual; b->normed_bf16 = s->normed;
	b->q_compressed_bf16 = s->q_compressed; b->q_input_bf16 = s->q_input; b->rope_table = s->rope_table;
	b->q_bf16 = s->q; b->query_latent_bf16 = s->query_latent; b->query_rope_bf16 = s->query_rope;
	b->index_query_bf16 = s->index_query; b->index_key_bf16 = s->index_key; b->index_head_weight = s->index_head;
	b->kv_slot_bf16 = s->kv_slot; b->attention_latent_bf16 = s->attention_latent; b->attention_value_bf16 = s->attention_value; b->attention_out_bf16 = s->attention_out;
	b->gate_up_bf16 = s->gate_up; b->intermediate_bf16 = s->intermediate; b->expert_out_bf16 = s->expert_out; b->shared_out_bf16 = s->shared_out;
	b->router_logits = s->router_logits; b->selection_scores = s->selection_scores; b->gate_bottleneck = s->gate_bottleneck;
	b->route_expert = s->route_expert; b->route_fault = s->route_fault; b->route_weight = s->route_weight;
	b->route_source_token = s->route_source; b->route_packed_row = s->route_packed;
	b->group_row_offset = s->group_offset; b->group_tile_prefix_w1 = s->tile_prefix_w1; b->group_tile_prefix_w2 = s->tile_prefix_w2;
	b->sequence_of_row = slots; b->context_length = s->context_lengths; b->positions = pos; b->row_positions = pos;
	b->selected_positions = s->selected; b->selected_position_count = c->selected; b->selection_floats = (uint64_t)s->selection_rows * s->max_positions;
	b->prefill_union_positions = s->union_positions; b->prefill_union_masks = s->union_masks; b->prefill_union_counts = s->union_counts; b->prefill_union_entries = s->union_entries;
	b->topk_scratch_values = s->topk_values; b->topk_scratch_positions = s->topk_positions; b->topk_scratch_entries = s->topk_entries;
	b->single_sequence_rows = w->ordered; b->prefill_block_table = w->ordered ? s->block_table : 0; b->prefill_table_blocks = w->ordered ? GLM_PREFILL_TABLE_BLOCKS(w->rows) : 0u;
	b->projection_local_bf16 = s->projection_local; b->projection_gather_bf16 = s->projection_gather;
	GlmView(s, &b->cache, s->kv_pool + (uint64_t)layer * s->kv_layer_stride);
	if ( lw->index_ordinal != UINT32_MAX ) GlmView(s, &b->index_cache, s->index_pool + (uint64_t)lw->index_ordinal * s->index_layer_stride);
	b->kv_shard = s->shard; b->cache_shard.pages = b->cache; b->cache_shard.shard = s->shard; b->index_shard.pages = b->index_cache; b->index_shard.shard = s->shard;
	if ( w->gather != 0u )
	{
		b->kv_gather_latent_pack = s->latent_pack; b->kv_gather_latent_tail = s->latent_pool + s->tail_slot * GlmSlotBytes(c);
		b->kv_select_local = s->select_local; b->kv_select_candidates = s->select_candidates; b->kv_select_keep = w->select_keep; b->kv_select_rows = w->select_rows;
		b->kv_gather_sequences = s->plan; b->kv_gather_offset = s->plan + s->base.slots; b->kv_gather_old_bound = s->plan + 2u * s->base.slots;
		b->kv_gather_rows_zero = s->rows_zero; b->kv_gather_context_word = s->plan + 3u * s->base.slots + 1u; b->kv_gather_digest = s->digest;
		b->kv_gather_old_keys = (uint32_t)w->latent.keys;
		b->cache_gathered.pool = s->latent_pool; b->cache_gathered.page_table = s->latent_remap; b->cache_gathered.page_table_stride = s->max_positions;
		b->cache_gathered.sequence_count = 1u; b->cache_gathered.pool_page_count = (uint32_t)(s->tail_slot + s->base.max_rows); b->cache_gathered.access_error = s->base.kv_error;
		return;
	}
	b->shard_send_bf16 = s->shard_send; b->shard_candidate_offset = w->candidate_offset; b->shard_received_bf16 = s->shard_received;
	b->shard_rank_stride_bytes = (uint64_t)(GlmShardIndexingC(c, layer, w->context) ? w->indexing_units : w->query_units) * GlmUnitBytes(c);
	b->shard_partials = s->shard_partials; b->shard_partials_received = s->shard_partials_received;
	b->shard_partial_stride = (uint64_t)w->partial_units * (GlmUnitBytes(c) / sizeof(float));
	b->shard_split_done = s->shard_split_done; b->shard_split_done_count = s->shard_split_done_count; b->shard_coop_floats = s->shard_coop_floats;
	b->index_bitmaps = s->index_bitmaps; b->index_bitmap_words = LmIndexSelectBitmapWords(s->max_positions); b->index_bitmap_rows = s->scatter_rows; b->index_error = s->base.kv_error;
}

static inline SparkStatus GlmFail(const GlmState *s, const char *site, uint32_t layer, int32_t code)
{
	fprintf(stderr, "%s: %s failed layer=%u code=%d cuda=%s\n", s->cfg->tag, site, layer, code, SparkGpuGetErrorString(SparkGpuGetLastError()));
	SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
}

static inline uint32_t GlmRowSharded(const GlmWave *w) { return w->ordered != 0u && w->rows >= GLM_ROW_SHARD_ROWS ? 1u : 0u; }

static inline SparkStatus GlmRowShard(GlmState *s, const GlmWave *w, uint32_t layer, const uint16_t *partial, const uint16_t *weight,
	uint32_t keep_residual, const uint16_t *gd, const uint16_t *gu, SparkGpuStream stream)
{
	const GlmConfig *c = s->cfg;
	const GlmRowShare row = GlmRowShareOf(w->rows, s->base.tp_degree, s->base.tp_rank);
	SparkStatus st = CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16, row.share * s->base.tp_degree, 0u, partial, s->row_share);
	if ( st != SPARK_STATUS_OK ) return st;
	GlmRowShareNormC(c->norm_round_first, &row, s->row_share, s->residual, weight, keep_residual, s->row_normed, c->hidden, c->rms_epsilon, stream);
	if ( GlmLaunched() != LM_LAUNCH_OK || GlmNormGateC(c, s->row_normed, gd, gu, s->gate_bottleneck, row.count, stream) != LM_LAUNCH_OK )
		return GlmFail(s, "row shard norm", layer, LM_LAUNCH_ERR_LAUNCH);
	return CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, row.share, 0u, s->row_normed, s->normed);
}

static inline uint32_t GlmFrameShape(const SparkStageRunnerStep *step)
{
	const uint32_t limit = step->commit == 0u ? SPARK_STAGE_RUNNER_GRAPH_ROWS : LM_SKINNY_ROWS;
	return step->last_rows_only == 0u && step->sequences == 1u && step->rows > 1u && step->rows <= limit && (step->tree == 0u || step->commit == 0u) ? 1u : 0u;
}

static inline uint32_t GlmGraphKey(void *model, const SparkStageRunnerStep *step)
{
	(void)model;
	if ( step->last_rows_only != 0u ) return 0u;
	if ( step->rows == step->sequences && step->tree == 0u ) return 1u;
	if ( GlmFrameShape(step) != 0u ) return 2u;
	return step->commit == 0u && step->rows > step->sequences && step->tree == 0u ? 1u : 0u;
}

static inline SparkStatus GlmStepBegin(void *model, const SparkStageRunnerStep *step, void *frame_void, void *stream_void)
{
	GlmState *s = (GlmState *)model;
	GlmFrame *f = (GlmFrame *)frame_void;
	SparkGpuStream stream = (SparkGpuStream)stream_void;
	const uint32_t rows = step->rows, exact = step->commit == 0u ? 1u : 0u;
	const uint32_t ordered = exact == 0u && (step->last_rows_only != 0u || (rows != step->sequences && (GlmFrameShape(step) == 0u || step->graph_key != 2u))) ? 1u : 0u;
	s->route_fault = step->route_fault;
	memset(f, 0, sizeof(*f));
	f->step = step; f->stream = stream; f->ordered = ordered; f->exact = exact;
	if ( rows == 0u || rows > s->base.max_rows || step->sequences > s->base.slots || s->base.kv_attached == 0u || !step->positions || !step->sequence_of_row ||
		(ordered != 0u && (!step->host_positions || !step->host_sequence_of_row)) ||
		(step->tree != 0u && (step->commit != 0u || step->sequences != 1u || !step->slots || !step->fork_positions || !step->slot_offsets)) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( ordered != 0u )
	{
		if ( SparkRowLayoutLaneMajorOrder(rows, step->host_sequence_of_row, s->host_order) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		for ( uint32_t r = 0u; r < rows; ++r ) { s->host_positions[r] = step->host_positions[s->host_order[r]]; s->host_slots[r] = step->host_sequence_of_row[s->host_order[r]]; }
		if ( SparkGpuMemcpyAsync(s->order, s->host_order, (size_t)rows * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(s->positions, s->host_positions, (size_t)rows * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(s->wave_slots, s->host_slots, (size_t)rows * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		f->regime.positions = s->host_positions; f->regime.max_positions = s->max_positions; f->regime.selected = s->cfg->selected;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus GlmStepWave(void *model, void *frame_void, void *stream_void, uint32_t *more)
{
	GlmState *s = (GlmState *)model;
	GlmFrame *f = (GlmFrame *)frame_void;
	const GlmConfig *c = s->cfg;
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream stream = (SparkGpuStream)stream_void;
	GlmWave *w = &f->wave;
	f->first += w->rows;
	*more = f->first < step->rows ? 1u : 0u;
	if ( *more == 0u ) return SPARK_STATUS_OK;
	memset(w, 0, sizeof(*w));
	w->first = f->first; w->ordered = f->ordered; w->exact = f->exact;
	w->rows = f->ordered != 0u
		? SparkRowLayoutPackedSpanWaveRowCount(f->first, step->rows, s->host_slots, GlmSelectionRegime, &f->regime, s->base.max_rows, 1u)
		: (step->rows - f->first < s->scatter_rows ? step->rows - f->first : s->scatter_rows);
	if ( w->rows == 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( w->ordered == 0u )
	{
		w->context = s->max_positions;
		GlmScatterSizes(s, w->rows, &w->query_units, &w->indexing_units, &w->partial_units, &w->candidate_offset);
	}
	else
	{
		for ( uint32_t r = 0u; r < w->rows; ++r ) if ( s->host_positions[w->first + r] + 1u > w->context ) w->context = s->host_positions[w->first + r] + 1u;
		w->gather = 1u;
		const uint32_t ob = GlmOldBound(s->host_positions + w->first, w->rows);
		w->old_bound = ob != UINT32_MAX ? ob : w->context;
		w->latent = GlmGatherLayout(s, w->old_bound);
		w->select_keep = GlmShardKeepC(c, s->shard, w->context);
		w->select_slice = (w->rows + s->base.tp_degree - 1u) / s->base.tp_degree;
		w->select_rows = w->select_slice * s->base.tp_degree;
	}
	const uint32_t rows = w->rows;
	uint16_t *hidden; const uint32_t *pos, *slots;
	if ( w->ordered != 0u )
	{
		hidden = s->hidden; pos = s->positions + w->first; slots = s->wave_slots + w->first;
		(void)NormSkl2_lm_gather_rows_pdl_bf16x8(1u, rows, 1u, 0u, 1u, stream, step->hidden_bf16, s->order + w->first, hidden, rows, c->hidden);
	}
	else
	{
		hidden = step->hidden_bf16 + (uint64_t)w->first * c->hidden; pos = step->positions + w->first; slots = step->sequence_of_row + w->first;
	}
	if ( SparkGpuMemsetAsync(s->residual, 0, (size_t)rows * c->hidden * sizeof(uint16_t), stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( Glm52Skl2_glm52_wave_context_32(1u, 1u, 1u, 0u, 1u, stream, slots, pos, s->context_lengths, rows) != SPARK_GPU_SUCCESS ) return GlmFail(s, "wave metadata", 0u, LM_LAUNCH_ERR_LAUNCH);
	if ( w->gather != 0u )
	{
		if ( Glm52Skl2_glm52_gather_plan_32(1u, 1u, 1u, 0u, 1u, stream, slots, pos, rows, s->base.slots, s->plan, s->base.kv_error) != SPARK_GPU_SUCCESS ||
			SparkGpuMemsetAsync(s->digest, 0, GLM_DIGESTS * sizeof(unsigned long long), stream) != SPARK_GPU_SUCCESS ||
			LmKvShardRemapLaunchC(s->shard, w->latent, s->plan + 3u * s->base.slots, s->max_positions, s->latent_remap, stream) != SPARK_GPU_SUCCESS ||
			LmKvRowsRemapLaunchC(pos, rows, (uint32_t)s->tail_slot, s->max_positions, s->latent_remap, s->base.kv_error, stream) != SPARK_GPU_SUCCESS )
			return GlmFail(s, "gather plan", 0u, LM_LAUNCH_ERR_LAUNCH);
	}
	if ( w->ordered != 0u )
	{
		LmKvView cache; GlmView(s, &cache, s->kv_pool);
		if ( LmPrefillBlockTableLaunchC(GLM_PREFILL_HEADS, GLM_PREFILL_QUERIES, cache, slots, rows, s->block_table, GLM_PREFILL_TABLE_BLOCKS(rows), 0, GLM_PREFILL_SPANS, stream) != SPARK_GPU_SUCCESS )
			return GlmFail(s, "prefill block table", 0u, LM_LAUNCH_ERR_LAUNCH);
	}
	if ( w->gather != 0u && w->select_rows > rows )
	{
		if ( Glm52Skl2_glm52_pad_rows_256(1u, 1u, 1u, 0u, 1u, stream, pos, slots, s->padded_positions, s->padded_slots, rows, w->select_rows) != SPARK_GPU_SUCCESS )
			return GlmFail(s, "wave metadata", 0u, LM_LAUNCH_ERR_LAUNCH);
		pos = s->padded_positions; slots = s->padded_slots;
	}
	if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) return GlmFail(s, "wave metadata", 0u, LM_LAUNCH_ERR_LAUNCH);
	f->hidden = hidden; f->positions = pos; f->slots = slots;
	return SPARK_STATUS_OK;
}

static inline SparkStatus GlmStepLayer(void *model, void *frame_void, uint32_t layer, void *queue)
{
	GlmState *s = (GlmState *)model;
	GlmFrame *f = (GlmFrame *)frame_void;
	const GlmConfig *c = s->cfg;
	const GlmWave *w = &f->wave;
	const uint32_t rows = w->rows, sharded = GlmRowSharded(w), sms = f->step->multiprocessors;
	SparkGpuStream stream = f->stream;
	GlmBuffers *b = &f->b;
	uint32_t index_k_done = 0u;
	SparkStatus st;
	int32_t code;
	(void)queue;
	GlmBindLayer(s, w, layer, f->hidden, f->positions, f->slots, b);
	if ( f->step->tree != 0u ) { b->slots = f->step->slots + w->first; b->fork_positions = f->step->fork_positions + w->first; b->slot_offsets = f->step->slot_offsets + w->first; }
	b->prenormed = sharded != 0u && layer != 0u ? 1u : 0u;
	code = GlmAttentionProjectC(b, rows, sms, stream, &index_k_done, GlmFullIndexerC(c, layer));
	if ( code != LM_LAUNCH_OK ) return GlmFail(s, "attention projection", layer, code);
	st = CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, GlmProjectionSliceWidthC(c, s->base.tp_degree), s->projection_local, s->projection_gather);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( w->gather != 0u )
	{
		CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		code = GlmShardGatherPreC(b, rows, w->context, layer, sms, stream, index_k_done);
		CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( code != LM_LAUNCH_OK ) return GlmFail(s, "gather pre", layer, code);
		if ( GlmShardIndexingC(c, layer, w->context) != 0u )
		{
			const uint64_t rc = (uint64_t)w->select_slice * w->select_keep;
			if ( w->context > s->max_positions ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
			const uint32_t cr = GlmIndexerChunkRows(b->selection_floats, w->select_slice, w->context);
			st = CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, 2u * w->select_slice, 2u * w->select_keep, s->select_candidates, s->select_received);
			if ( st != SPARK_STATUS_OK ) return st;
			for ( uint32_t first = 0u; first < w->select_slice; first += cr )
			{
				const uint32_t cnt = w->select_slice - first < cr ? w->select_slice - first : cr;
				if ( LmIndexShardCandidateScatterLaunchC(s->select_received + (uint64_t)first * w->select_keep, rc, s->base.tp_degree, w->select_keep, cnt, w->context, s->selection_scores, stream) != SPARK_GPU_SUCCESS ||
					LmTopkExactLaunchC(s->selection_scores, cnt, w->context, c->selected, LM_TOPK_EXACT_CHUNK, LM_TOPK_EXACT_CHUNKED_ROWS, s->topk_values, s->topk_positions, s->topk_entries, s->select_merged + (uint64_t)first * c->selected, stream, 0, 0, 0, 0u, 1u) != SPARK_GPU_SUCCESS )
					return GlmFail(s, "kv select merge", layer, LM_LAUNCH_ERR_LAUNCH);
			}
			st = CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, w->select_slice, 2u * c->selected, s->select_merged, s->selected);
			if ( st != SPARK_STATUS_OK ) return st;
		}
		for ( uint32_t ch = 0u; st == SPARK_STATUS_OK && ch < w->latent.chunks; ++ch )
			st = CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, w->latent.chunk_units, 0u,
				s->latent_pack + (uint64_t)ch * w->latent.chunk_bytes, s->latent_pool + (uint64_t)ch * s->base.tp_degree * w->latent.chunk_bytes);
		if ( st != SPARK_STATUS_OK ) return st;
		code = GlmShardGatherPostC(b, rows, w->context, sms, stream);
		if ( code != LM_LAUNCH_OK ) return GlmFail(s, "gather post", layer, code);
	}
	else
	{
		CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		code = GlmShardScatterPreC(b, rows, w->context, layer, sms, stream, index_k_done);
		if ( code != LM_LAUNCH_OK ) return GlmFail(s, "scatter pre", layer, code);
		st = CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, GlmShardIndexingC(c, layer, w->context) ? w->indexing_units : w->query_units, 0u, s->shard_send, s->shard_received);
		if ( st != SPARK_STATUS_OK ) return st;
		code = GlmShardScatterMidC(b, rows, w->context, layer, stream);
		CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( code != LM_LAUNCH_OK ) return GlmFail(s, "scatter mid", layer, code);
		st = CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, w->partial_units, 0u, s->shard_partials, s->shard_partials_received);
		if ( st != SPARK_STATUS_OK ) return st;
		code = GlmShardScatterPostC(b, rows, sms, stream);
		if ( code != LM_LAUNCH_OK ) return GlmFail(s, "scatter post", layer, code);
	}
	st = sharded != 0u ? GlmRowShard(s, w, layer, s->attention_out, s->layers[layer].post_norm, 1u, s->layers[layer].post_gate_down, s->layers[layer].post_gate_up, stream)
		: CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, rows, 0u, s->attention_out, s->attention_out);
	if ( st != SPARK_STATUS_OK ) return st;
	b->prenormed = sharded;
	if ( layer >= c->first_routed )
	{
		const uint32_t packed = rows * c->top_k;
		const void *w1 = 0, *w2 = 0;
		code = GlmMoeRouteC(b, rows, packed, sms, stream);
		if ( code != LM_LAUNCH_OK ) return GlmFail(s, "moe route", layer, code);
		st = s->base.services->expert_weights(s->base.services->context, layer, s->group_offset, packed, &w1, &w2);
		if ( st != SPARK_STATUS_OK || !w1 || !w2 ) return st != SPARK_STATUS_OK ? st : SPARK_STATUS_INTERNAL_ERROR;
		b->expert_w1_weight = w1; b->expert_w1_scale = GlmExpertScaledC(c) ? (const uint8_t *)w1 - s->w1_offset[layer] + s->layers[layer].up_gate_scale : 0;
		b->expert_w2_weight = w2; b->expert_w2_scale = GlmExpertScaledC(c) ? (const uint8_t *)w2 - s->w2_offset[layer] + s->layers[layer].down_scale : 0;
		code = GlmMoeExpertsC(b, rows, packed, sms, stream);
	}
	else
		code = GlmDenseMlpC(b, rows, sms, stream);
	if ( code != LM_LAUNCH_OK ) return GlmFail(s, "mlp", layer, code);
	const uint32_t last = layer + 1u == c->layers ? 1u : 0u;
	const uint32_t keep = last == 0u || (s->taps != 0u && s->tap_output[layer] >= 0) ? 1u : 0u;
	st = sharded != 0u
		? GlmRowShard(s, w, layer, f->hidden, last ? s->final_norm : s->layers[layer + 1u].attn_norm, keep, last ? 0 : s->layers[layer + 1u].attn_gate_down, last ? 0 : s->layers[layer + 1u].attn_gate_up, stream)
		: CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, rows, 0u, f->hidden, f->hidden);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( s->taps != 0u && s->tap_output[layer] >= 0 )
	{
		const uint64_t eo = (uint64_t)s->tap_output[layer] * c->hidden;
		const uint32_t gx = (c->hidden + GLM_THREADS - 1u) / GLM_THREADS;
		if ( sharded != 0u )
		{
			const GlmRowShare row = GlmRowShareOf(rows, s->base.tp_degree, s->base.tp_rank);
			st = CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, row.share, 0u, s->residual + (uint64_t)s->base.tp_rank * row.share * c->hidden, s->hidden);
			if ( st == SPARK_STATUS_OK && s->tap_slab != 0 )
				st = Glm52Skl2_glm52_tap_scatter_256(gx, rows, 1u, 0u, 1u, stream, s->hidden, 0, s->order + w->first, s->tap_slab + (uint64_t)f->step->dispatch_row_offset * s->tap_stride + eo, rows, c->hidden, s->tap_stride) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
		}
		else if ( s->tap_slab != 0 )
		{
			if ( w->ordered != 0u )
				st = Glm52Skl2_glm52_tap_scatter_add_256(gx, rows, 1u, 0u, 1u, stream, s->residual, f->hidden, s->order + w->first, s->tap_slab + (uint64_t)f->step->dispatch_row_offset * s->tap_stride + eo, rows, c->hidden, s->tap_stride) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
			else
				st = NormSkl2_lm_add_rows_strided_pdl_bf16x8(gx, rows, 1u, 0u, 1u, stream, s->residual, f->hidden, s->tap_slab + (uint64_t)(f->step->dispatch_row_offset + w->first) * s->tap_stride + eo, rows, c->hidden, s->tap_stride) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
		}
	}
	if ( st == SPARK_STATUS_OK ) CudaStageLayerDone(&s->base, layer);
	return st;
}

static inline SparkStatus GlmStepWaveEnd(void *model, void *frame_void, void *stream_void)
{
	GlmState *s = (GlmState *)model;
	GlmFrame *f = (GlmFrame *)frame_void;
	const GlmConfig *c = s->cfg;
	const GlmWave *w = &f->wave;
	SparkGpuStream stream = (SparkGpuStream)stream_void;
	const uint32_t rows = w->rows;
	SparkStatus st;
	if ( w->gather != 0u )
	{
		if ( Glm52Skl2_glm52_row_digest_finish_32(1u, 1u, 1u, 0u, 1u, stream, s->digest, GLM_DIGESTS, s->digest + GLM_DIGESTS) != SPARK_GPU_SUCCESS ) return GlmFail(s, "kv digest", c->layers, LM_LAUNCH_ERR_LAUNCH);
		st = CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_MAX_U64, 2u * GLM_DIGESTS, 0u, s->digest + GLM_DIGESTS, s->digest + GLM_DIGESTS);
		if ( st != SPARK_STATUS_OK ) return st;
		if ( Glm52Skl2_glm52_row_digest_check_32(1u, 1u, 1u, 0u, 1u, stream, s->digest + GLM_DIGESTS, GLM_DIGESTS, s->base.kv_error) != SPARK_GPU_SUCCESS ) return GlmFail(s, "kv digest check", c->layers, LM_LAUNCH_ERR_LAUNCH);
	}
	if ( GlmRowSharded(w) == 0u ) GlmFusedResidualNorm(c, rows, stream, f->hidden, s->residual, s->final_norm, 0, s->normed);
	if ( w->ordered != 0u )
		(void)NormSkl2_lm_scatter_rows_pdl_bf16x8(1u, rows, 1u, 0u, 1u, stream, s->normed, s->order + w->first, f->step->hidden_bf16, rows, c->hidden);
	else if ( SparkGpuMemcpyAsync(f->hidden, s->normed, (size_t)rows * c->hidden * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) return GlmFail(s, "final norm", c->layers, LM_LAUNCH_ERR_LAUNCH);
	s->waves++; s->gather_waves += w->gather;
	return SPARK_STATUS_OK;
}

static inline SparkStatus GlmStepEnd(void *model, void *frame_void, SparkStatus status, void *stream_void)
{
	GlmState *s = (GlmState *)model;
	GlmFrame *f = (GlmFrame *)frame_void;
	(void)stream_void;
	if ( status != SPARK_STATUS_OK ) return status;
	s->steps++;
	if ( f->ordered != 0u && SparkGpuStreamSynchronize(f->stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GlmStep(void *model, const SparkStageRunnerStep *step, void *stream_void)
{
	GlmState *s = (GlmState *)model;
	GlmFrame frame;
	uint32_t more = 0u;
	SparkStatus st = GlmStepBegin(model, step, &frame, stream_void);
	if ( st != SPARK_STATUS_OK ) return st;
	for ( st = GlmStepWave(model, &frame, stream_void, &more); st == SPARK_STATUS_OK && more != 0u; st = GlmStepWave(model, &frame, stream_void, &more) )
	{
		for ( uint32_t l = 0u; l < s->cfg->layers && st == SPARK_STATUS_OK; ++l ) st = GlmStepLayer(model, &frame, l, stream_void);
		if ( st == SPARK_STATUS_OK ) st = GlmStepWaveEnd(model, &frame, stream_void);
	}
	return GlmStepEnd(model, &frame, st, stream_void);
}

static inline SparkStatus GlmCheckErrors(void *model)
{
	const GlmState *s = (const GlmState *)model;
	SparkStatus st = SPARK_STATUS_OK;
	for ( uint32_t lane = 0u; s->error_words != 0 && lane < SPARK_STAGE_RUNNER_LANES; ++lane )
	{
		const volatile LmKvAccessError *e = s->error_words + lane;
		if ( e->error_code == 0u ) continue;
		fprintf(stderr, "%s: KV access error lane=%u code=%u kind=%u row=%u seq=%u pos=%u page=%u\n", s->cfg->tag, lane, e->error_code, e->access_kind, e->row, e->sequence, e->position, e->page);
		st = SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( st != SPARK_STATUS_OK ) SPARK_FAIL(st);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GlmKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, void *stream_void)
{
	GlmState *s = (GlmState *)model;
	const GlmConfig *c = s->cfg;
	SparkGpuStream stream = (SparkGpuStream)stream_void;
	const SparkStatus st = CudaStageKeepRowsCheck(&s->base, step, kept);
	if ( st != SPARK_STATUS_OK || step->tree == 0u ) return st;
	for ( uint32_t l = 0u; l < c->layers; ++l )
	{
		LmKvShardView v;
		memset(&v, 0, sizeof(v));
		v.shard = s->shard;
		GlmView(s, &v.pages, s->kv_pool + (uint64_t)l * s->kv_layer_stride);
		if ( LmKvShardPathMoveLaunchC(v, step->sequence_of_row, step->sequence_row_indices, kept, step->slots, step->rows, GlmSlot(c), GLM_PAGE_SLOTS, GlmKvPageBytes(c), GlmSlotBytes(c), stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		if ( s->layers[l].index_ordinal != UINT32_MAX )
		{
			GlmView(s, &v.pages, s->index_pool + (uint64_t)s->layers[l].index_ordinal * s->index_layer_stride);
			if ( LmKvShardPathMoveLaunchC(v, step->sequence_of_row, step->sequence_row_indices, kept, step->slots, step->rows, c->index_dim, GLM_PAGE_SLOTS, GlmIndexKvPageBytes(c), GlmIndexKvSlotBytes(c), stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	}
	if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GlmTapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	GlmState *s = (GlmState *)model;
	if ( !s ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return CudaStageTapPlanApplyC(s->cfg->tag, "a layer output is its residual after the feed-forward add", plan, s->tap_output, s->cfg->layers, &s->tap_slab, &s->tap_stride, &s->taps);
}

static inline void GlmReport(void *model, uint32_t rank)
{
	const GlmState *s = (const GlmState *)model;
	CudaStageReportField fields[4];
	fields[0].name = "steps"; fields[0].value = s->steps;
	fields[1].name = "waves"; fields[1].value = s->waves;
	fields[2].name = "gather_waves"; fields[2].value = s->gather_waves;
	fields[3].name = "arena_bytes"; fields[3].value = s->base.arena_bytes;
	CudaStageReport(s->cfg->report_tag, rank, fields, 4u);
}

static inline void GlmFillInterface(SparkStageRunnerModelInterface *iface, const GlmConfig *c,
	SparkStatus (*open_fn)(const SparkStageRunnerModelOpen *, void **, SparkStageRunnerModelGeometry *))
{
	memset(iface, 0, sizeof(*iface));
	iface->abi_version = SPARK_STAGE_RUNNER_MODEL_ABI_VERSION;
	iface->tag = c->tag; iface->weightd_model = c->weightd_model; iface->weightd_revision = c->revision;
	iface->open = open_fn; iface->manifest_check = GlmManifestCheck; iface->bind = GlmBind; iface->close = SparkGpuStageClose;
	iface->attach_kv = GlmAttachKv; iface->step = GlmStep; iface->check = GlmCheckErrors; iface->graph_key = GlmGraphKey;
	iface->keep_rows = GlmKeepRows; iface->tap_plan = GlmTapPlan; iface->probe_buffers = SparkGpuStageProbeBuffers;
	iface->sideband = SparkGpuStageUnsupportedSideband; iface->report = GlmReport;
	iface->begin = GlmStepBegin; iface->wave = GlmStepWave; iface->layer = GlmStepLayer; iface->wave_end = GlmStepWaveEnd; iface->end = GlmStepEnd;
	iface->frame_bytes = (uint32_t)sizeof(GlmFrame);
}
