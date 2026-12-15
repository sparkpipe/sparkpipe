#pragma once

#include <math.h>
#include <assert.h>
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
#include "inference/kernels/attn.h"
#include "inference/kernels/attn_prefill.h"
#include "inference/kernels/attn_shard.h"
#include "inference/kernels/attn_shard_prefill.h"
#include "inference/kernels/attn_split.h"
#include "inference/kernels/formats/bf16.h"
#include "inference/kernels/head.h"
#include "inference/kernels/index_score.h"
#include "inference/kernels/index_select.h"
#include "inference/kernels/index_shard.h"
#include "inference/kernels/kv.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/norm.h"
#include "inference/kernels/project.h"
#include "inference/kernels/project_chain.h"
#include "inference/kernels/route.h"
#include "inference/kernels/skinny.h"
#include "inference/kernels/stream_gemm.h"
#include "inference/kernels/topk.h"
#include "inference/kernels/topk_exact.h"
#include "inference/kernels/topk_exact_plan.h"
#include "inference/kernels/topk_warp.h"
#include "inference/kernels/weight_codec.h"
#include "inference/kernels/weight_prefetch.h"
#include "glm52_row_shard.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_glm52_embedded.h"

#define GLM_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#define GLM_THREADS 256u
#define GLM_PAGE_SLOTS 64u
#define GLM_GRANULE 8u
#define GLM_TILE_N 128u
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
#define GLM_TENSOR_KINDS SPARK_GLM52_STAGEPACK_TENSOR_KIND_COUNT
#define GLM_MAX_TENSORS 2048u
#define GLM_MAX_LAYERS 128u

typedef struct GlmConfig
{
	uint32_t tp_degree, index_layers, linear_codec, expert_codec;
	uint32_t hidden, layers, first_routed, vocab, heads, latent, rope, nope, value, query_a, selected, max_positions;
	uint32_t index_heads, index_dim, experts, top_k, expert_inter, dense_inter;
	uint32_t query_gate, query_concat, norm_gate_rank, expert_groups, top_groups, rope_original_positions, norm_round_first, rope_rounded_terms;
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
	const uint16_t *index_head, *index_norm_weight, *index_norm_bias, *router, *attn_gate_down, *attn_gate_up, *post_gate_down, *post_gate_up;
	const float *router_bias;
	GlmLinearWeight q_a, q_b, kv_a, o_proj, index_q, index_k, dense_gate_up, dense_down, shared_gate_up, shared_down;
	uint64_t up_gate_payload, up_gate_scale, down_payload, down_scale;
	uint32_t index_ordinal;
} GlmLayer;

typedef struct GlmBuffers
{
	const GlmConfig *cfg;
	uint32_t tp_degree, tp_rank, row_exact, attn_heads, q_b_rows, attn_output_columns;
	uint32_t dense_gate_up_rows, dense_intermediate, expert_w1_rows, expert_intermediate, shared_gate_up_rows, shared_intermediate, prenormed;
	const GlmLayer *weights;
	const void *expert_w1_weight, *expert_w1_scale, *expert_w2_weight, *expert_w2_scale;
	const float *rope_table;
	uint16_t *hidden_bf16, *residual_bf16, *normed_bf16, *q_compressed_bf16, *q_input_bf16, *q_bf16, *query_latent_bf16, *query_rope_bf16, *index_query_bf16, *index_key_bf16;
	float *index_head_weight, *router_logits, *selection_scores, *gate_bottleneck, *route_weight;
	uint16_t *kv_slot_bf16, *attention_latent_bf16, *attention_value_bf16, *attention_out_bf16, *gate_up_bf16, *intermediate_bf16, *expert_out_bf16, *shared_out_bf16;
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
	uint32_t first, rows, context, ordered, exact, gather, old_bound, query_units, indexing_units, partial_units, select_keep, select_slice, select_rows;
	uint64_t candidate_offset;
	SparkKvShardSectionLayout latent;
} GlmWave;

typedef struct GlmRegime { const uint32_t *positions; uint32_t max_positions, selected; } GlmRegime;

typedef struct GlmState
{
	CudaStageState base;
	const GlmConfig *cfg;
	SparkGpuStageSpec spec;
	uint32_t heads, scatter_rows, max_positions, selection_rows, entry_count, query_units_max, indexing_units_max, partial_units_max, select_rows_max;
	uint64_t topk_entries, union_entries, file_bytes, latent_bytes, tail_slot;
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
	const uint32_t *page_table;
	uint32_t page_table_stride, pool_page_count, sequence_count, taps;
	int16_t tap_output[GLM_MAX_LAYERS];
} GlmState;

typedef struct GlmFrame { const SparkStageRunnerStep *step; SparkGpuStream stream; uint32_t ordered, exact, first; GlmRegime regime; GlmWave wave; uint16_t *hidden; const uint32_t *positions, *slots; GlmBuffers b; } GlmFrame;

static inline uint64_t GlmGcdU64(uint64_t a, uint64_t b) { while ( b ) { uint64_t t = a % b; a = b; b = t; } return a; }
static inline uint32_t GlmSlot(const GlmConfig *c) { return c->latent + c->rope; }
static inline uint32_t GlmSlotBytes(const GlmConfig *c) { return GlmSlot(c) * 2u; }
static inline uint32_t GlmIndexQuery(const GlmConfig *c) { return c->index_heads * c->index_dim; }
static inline uint64_t GlmUnitBytes(const GlmConfig *c) { return (uint64_t)c->hidden * 2u; }
static inline uint32_t GlmSlotAlign(const GlmConfig *c) { return (uint32_t)(GlmSlotBytes(c) / GlmGcdU64(GlmUnitBytes(c), GlmSlotBytes(c))); }
static inline uint32_t GlmQueryHead(const GlmConfig *c) { return c->nope + c->rope + c->query_gate; }
static inline uint32_t GlmQueryInput(const GlmConfig *c) { return c->query_concat ? 2u * c->query_a : c->query_a; }
static inline uint32_t GlmMlpScratchInter(const GlmConfig *c) { return c->top_k * c->expert_inter > c->dense_inter ? c->top_k * c->expert_inter : c->dense_inter; }
static inline uint32_t GlmRopeTable(const GlmConfig *c) { return c->rope_factor > 1.0f ? 1u : 0u; }
static inline uint32_t GlmKvPageBytes(const GlmConfig *c) { return GlmSlotBytes(c) * GLM_PAGE_SLOTS * c->layers; }
static inline uint32_t GlmIndexKvSlotBytes(const GlmConfig *c) { return c->index_dim * 2u; }
static inline uint32_t GlmIndexKvPageBytes(const GlmConfig *c) { return GlmIndexKvSlotBytes(c) * GLM_PAGE_SLOTS; }
static inline uint32_t GlmLinearScaledC(const GlmConfig *c) { return LmWeightCodecScaleEncodingC(c->linear_codec) != LM_SCALE_ENCODING_NONE ? 1u : 0u; }
static inline uint32_t GlmExpertScaledC(const GlmConfig *c) { return LmWeightCodecScaleEncodingC(c->expert_codec) != LM_SCALE_ENCODING_NONE ? 1u : 0u; }
static inline uint32_t GlmStreamExpertW1RowsC(const GlmConfig *c) { const uint32_t mg = (LM_SKINNY_GROUPED_MAX_MEAN_ROWS * c->experts) / c->top_k, t = c->expert_codec == SPARK_WEIGHT_CODEC_BF16 ? GLM_STREAM_EXPERT_BF16_ROWS : GLM_STREAM_EXPERT_ROWS; return t <= mg + 1u ? t : mg + 1u; }
static inline void GlmProjectionSlice(uint32_t tot, uint32_t d, uint32_t r, uint32_t *f, uint32_t *cnt) { const uint32_t g = tot / GLM_GRANULE, b = g / d, ex = g % d; *cnt = GLM_GRANULE * (b + (r < ex ? 1u : 0u)); *f = GLM_GRANULE * (r * b + (r < ex ? r : ex)); }
static inline uint32_t GlmProjectionSliceMax(uint32_t tot, uint32_t d) { return GLM_GRANULE * ((tot / GLM_GRANULE + d - 1u) / d); }
static inline uint32_t GlmProjectionSliceWidthC(const GlmConfig *c, uint32_t d) { return GlmProjectionSliceMax(c->query_a, d) + GlmProjectionSliceMax(GlmSlot(c), d); }
static inline uint32_t GlmUnitsC(const GlmConfig *c, uint64_t b) { const uint64_t u = GlmUnitBytes(c); return (uint32_t)((b + u - 1u) / u); }
static inline uint32_t GlmShardIndexingC(const GlmConfig *c, uint32_t l, uint32_t ctx) { return c->full_indexer(l) && ctx > c->selected ? 1u : 0u; }
static inline uint32_t GlmShardKeepC(const GlmConfig *c, SparkKvShard sh, uint32_t ctx) { const uint32_t s = SparkKvShardGatherKeys(sh, ctx); return s < c->selected ? s : c->selected; }
static inline uint32_t GlmIndexerChunkRows(uint64_t sf, uint32_t rows, uint32_t st) { const uint64_t f = sf / st; return f < rows ? (uint32_t)f : rows; }
static inline int32_t GlmLaunched(void) { if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH); return LM_LAUNCH_OK; }

static inline int32_t GlmSkinnyC(LmWeightFormat fmt, const void *w, LmScaleTensor sc, const uint16_t *act, uint16_t *ob, float *of,
	uint32_t rows, uint32_t k, uint32_t n, uint32_t os, uint32_t oc, SparkGpuStream s, const uint32_t *ss, const uint32_t *scl, const uint32_t *sp, uint32_t sm)
{
	LmSkinnyArguments a;
	memset(&a, 0, sizeof(a));
	a.weight = (const uint8_t *)w; a.activation = act; a.output_bf16 = ob; a.output_f32 = of; a.scale = sc;
	a.rows = rows; a.input_dimension = k; a.output_dimension = n; a.output_row_stride = os ? os : n; a.output_column_offset = oc;
	a.skip_sequence_of_row = ss; a.skip_context_length = scl; a.skip_row_position = sp; a.skip_max_context = sm;
	return LmSkinnyLaunchC(fmt, &a, s, 1u, 1u);
}

static inline int32_t GlmExactLinearLaunchC(LmWeightFormat fmt, const uint16_t *act, const void *w, const float *sc, uint16_t *ob, float *of,
	uint32_t rows, uint32_t k, uint32_t n, uint32_t os, uint32_t oc, uint32_t allow_split, SparkGpuStream stream)
{
	const uint32_t fp8 = fmt == LM_FMT_FP8 ? 1u : 0u, elems = fp8 ? 16u : 8u;
	if ( !LmIsAligned16(act) || !LmIsAligned16(w) || (k % elems) != 0u ) return LM_LAUNCH_ERR_SHAPE;
	const uint32_t st = os ? os : n, ch = k / elems, f32 = of ? 1u : 0u; LmWeightPrefetchNote(stream, w, (uint64_t)n * k * (fp8 ? 1u : 2u));
	if ( allow_split && n <= LM_SKINNY_SPLIT_MAX_OUTPUTS && ch >= LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES )
	{
		const uint32_t gx = (n + (fp8 ? 1u : 3u)) / (fp8 ? 2u : 4u), gy = (rows + 7u) / 8u;
		const SparkGpuError e = fp8 ? Glm52Skl2_glm52_exact_split_fp8_256(gx, gy, 1u, 0u, 1u, stream, w, sc, act, ob, of, rows, k, n, st, oc, f32)
			: Glm52Skl2_glm52_exact_split_bf16_256(gx, gy, 1u, 0u, 1u, stream, w, act, ob, of, rows, k, n, st, oc, f32);
		return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	if ( ch < 8u ) return LM_LAUNCH_ERR_SHAPE;
	const uint32_t ci = ch >= 32u ? 2u : (ch >= 16u ? 1u : 0u), gx = (n + 3u) / 4u, gy = (rows + 63u) / 64u;
	static const uint32_t kIds[2][3] = {
		{ GLM52SKL2_glm52_exact_linear_bf16_l8_r2, GLM52SKL2_glm52_exact_linear_bf16_l16_r4, GLM52SKL2_glm52_exact_linear_bf16_l32_r8 },
		{ GLM52SKL2_glm52_exact_linear_fp8_l8_r2, GLM52SKL2_glm52_exact_linear_fp8_l16_r4, GLM52SKL2_glm52_exact_linear_fp8_l32_r8 }
	};
	const SparkGpuArg af[11] = { SparkGpuArgP(w), SparkGpuArgP(sc), SparkGpuArgP(act), SparkGpuArgP(ob), SparkGpuArgP(of), SparkGpuArgU32(rows), SparkGpuArgU32(k), SparkGpuArgU32(n), SparkGpuArgU32(st), SparkGpuArgU32(oc), SparkGpuArgU32(f32) };
	const SparkGpuArg ab[10] = { SparkGpuArgP(w), SparkGpuArgP(act), SparkGpuArgP(ob), SparkGpuArgP(of), SparkGpuArgU32(rows), SparkGpuArgU32(k), SparkGpuArgU32(n), SparkGpuArgU32(st), SparkGpuArgU32(oc), SparkGpuArgU32(f32) };
	return Glm52Skl2LaunchArgs(kIds[fp8][ci], gx, gy, 1u, 256u, 1u, 0u, stream, fp8 ? af : ab, fp8 ? 11u : 10u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline GlmLinearWeight GlmLinearRowsC(const GlmConfig *c, GlmLinearWeight w, uint32_t first_row, uint32_t k)
{
	const LmFormatMeta t = LmFormatInfo(LmWeightCodecFormatC(c->linear_codec));
	w.weight += (uint64_t)first_row * k * t.stored_bits / 8u;
	if ( GlmLinearScaledC(c) ) w.scale += (uint64_t)first_row * ((k + t.scale_group - 1u) / t.scale_group);
	return w;
}

static inline LmScaleTensor GlmLinearScaleC(const GlmConfig *c, GlmLinearWeight w, uint32_t k, uint32_t n) { return LmWeightCodecScaleTensorC(c->linear_codec, w.scale, 1u, n, k); }

static inline int32_t GlmLinearDispatch(LmWeightFormat fmt, const void *w, LmScaleTensor sc, const float *sc_f, const uint16_t *act, uint16_t *ob, float *of,
	uint32_t rows, uint32_t k, uint32_t n, uint32_t os, uint32_t oc, uint32_t sms, uint32_t exact, SparkGpuStream s, uint32_t force_stream)
{
	if ( !act || !w || (ob == 0) == (of == 0) || !rows || !k || !n || !sms ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( exact && rows > LM_SKINNY_ROWS_WIDE && (fmt == LM_FMT_BF16 || fmt == LM_FMT_FP8) )
	{
		const int32_t st = GlmExactLinearLaunchC(fmt, act, w, sc_f, ob, of, rows, k, n, os, oc, 1u, s);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
	}
	if ( (rows <= LM_SKINNY_ROWS_WIDE && !force_stream) || exact ) return GlmSkinnyC(fmt, w, sc, act, ob, of, rows, k, n, os, oc, s, 0, 0, 0, 0u);
	return LmStreamGemmDenseC(fmt, w, sc, act, ob, of, rows, k, n, os, oc, sms, s);
}

static inline int32_t GlmLinearBf16Into(const uint16_t *act, const void *w, uint16_t *ob, float *of, uint32_t rows, uint32_t k, uint32_t n, uint32_t os, uint32_t oc, uint32_t sms, uint32_t ex, SparkGpuStream s, uint32_t fs)
{
	return GlmLinearDispatch(LM_FMT_BF16, w, LmScaleTensorNone(), 0, act, ob, of, rows, k, n, os, oc, sms, ex, s, fs);
}

static inline int32_t GlmLinearC(const GlmConfig *c, const uint16_t *act, GlmLinearWeight w, uint16_t *out, uint32_t rows, uint32_t k, uint32_t n, uint32_t os, uint32_t oc, uint32_t sms, uint32_t ex, SparkGpuStream s, uint32_t fs)
{
	if ( GlmLinearScaledC(c) && !w.scale ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return GlmLinearDispatch(LmWeightCodecFormatC(c->linear_codec), w.weight, GlmLinearScaleC(c, w, k, n), GlmLinearScaledC(c) ? w.scale : 0, act, out, 0, rows, k, n, os, oc, sms, ex, s, fs);
}

static inline SparkGpuError GlmFusedResidualNorm(const GlmConfig *c, uint32_t rows, SparkGpuStream s, const uint16_t *in, const uint16_t *res, const uint16_t *w, uint16_t *ro, uint16_t *out)
{
	if ( c->norm_round_first ) return NormSkl2_fused_residual_rmsnorm_bf16_round_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, s, in, res, w, ro, out, c->hidden, c->hidden, c->rms_epsilon);
	return NormSkl2_fused_residual_rmsnorm_bf16_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, s, in, res, w, ro, out, c->hidden, c->hidden, c->rms_epsilon);
}

static inline int32_t GlmNormGateC(const GlmConfig *c, uint16_t *r_bf16, const uint16_t *down, const uint16_t *up, float *bn, uint32_t rows, SparkGpuStream s)
{
	if ( c->norm_gate_rank && down && up && rows )
	{
		if ( !bn ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
		if ( c->norm_gate_rank == 16u && (c->hidden & 7u) == 0u && LmIsAligned16(r_bf16) && LmIsAligned16(down) && LmIsAligned16(up) )
		{
			const uint32_t ax = (c->hidden + GLM_THREADS - 1u) / GLM_THREADS, ry = rows <= 2u ? rows : (rows <= 4u ? 1u : (rows + 7u) / 8u), ri = rows <= 2u ? 0u : (rows <= 4u ? 1u : 2u);
			static const uint32_t kDn[3] = { GLM52SKL2_glm52_low_rank_gate_down_r1, GLM52SKL2_glm52_low_rank_gate_down_r4, GLM52SKL2_glm52_low_rank_gate_down_r8 };
			static const uint32_t kAp[3] = { GLM52SKL2_glm52_low_rank_gate_apply_r1, GLM52SKL2_glm52_low_rank_gate_apply_r4, GLM52SKL2_glm52_low_rank_gate_apply_r8 };
			const SparkGpuArg da[5] = { SparkGpuArgP(r_bf16), SparkGpuArgP(down), SparkGpuArgP(bn), SparkGpuArgU32(rows), SparkGpuArgU32(c->hidden) };
			const SparkGpuArg aa[5] = { SparkGpuArgP(r_bf16), SparkGpuArgP(bn), SparkGpuArgP(up), SparkGpuArgU32(rows), SparkGpuArgU32(c->hidden) };
			if ( Glm52Skl2LaunchArgs(kDn[ri], c->norm_gate_rank, ry, 1u, 256u, 1u, 0u, s, da, 5u) != SPARK_GPU_SUCCESS ||
				Glm52Skl2LaunchArgs(kAp[ri], ax, ry, 1u, 256u, 1u, 0u, s, aa, 5u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return LM_LAUNCH_OK;
		}
		if ( NormSkl2_lm_low_rank_gate_down_pdl(c->norm_gate_rank, rows, 1u, 0u, 1u, s, r_bf16, down, bn, c->hidden, c->norm_gate_rank) != SPARK_GPU_SUCCESS ||
			NormSkl2_lm_low_rank_gate_apply_pdl((c->hidden + 255u) / 256u, rows, 1u, 0u, 1u, s, r_bf16, bn, up, c->hidden, c->norm_gate_rank) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return GlmLaunched();
}

static inline int32_t GlmMoeMmaW1ActLaunchC(const GlmBuffers *b, uint32_t packed, uint32_t sms, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	const uint32_t ci = c->expert_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 ? 2u : (c->expert_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u);
	const uint32_t mean = (packed + c->experts - 1u) / c->experts, tm = mean >= 22u ? 64u : (mean >= 10u ? 32u : 16u);
	const uint32_t sh = ci == 2u ? (tm == 64u ? 2u : 3u) * (tm * 256u + 8192u) : 3u * (tm * (ci ? 256u : 128u) + 16384u);
	if ( Glm52Skl2_glm52_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream, b->group_row_offset, b->group_tile_prefix_w1, CudaStageTileShift(tm), 2u, c->experts) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	static const uint32_t kIds[3][3] = {
		{ GLM52SKL2_glm52_moe_mma_w1_act_bf16_m16, GLM52SKL2_glm52_moe_mma_w1_act_bf16_m32, GLM52SKL2_glm52_moe_mma_w1_act_bf16_m64 },
		{ GLM52SKL2_glm52_moe_mma_w1_act_fp8_m16, GLM52SKL2_glm52_moe_mma_w1_act_fp8_m32, GLM52SKL2_glm52_moe_mma_w1_act_fp8_m64 },
		{ GLM52SKL2_glm52_moe_mma_w1_act_nvfp4_m16, GLM52SKL2_glm52_moe_mma_w1_act_nvfp4_m32, GLM52SKL2_glm52_moe_mma_w1_act_nvfp4_m64 }
	};
	const SparkGpuArg af[9] = { SparkGpuArgP(b->expert_w1_weight), SparkGpuArgP(b->expert_w1_scale), SparkGpuArgP(b->normed_bf16), SparkGpuArgP(b->group_row_offset), SparkGpuArgP(b->group_tile_prefix_w1), SparkGpuArgP(b->route_source_token), SparkGpuArgP(b->intermediate_bf16), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->experts) };
	const SparkGpuArg ab[8] = { SparkGpuArgP(b->expert_w1_weight), SparkGpuArgP(b->normed_bf16), SparkGpuArgP(b->group_row_offset), SparkGpuArgP(b->group_tile_prefix_w1), SparkGpuArgP(b->route_source_token), SparkGpuArgP(b->intermediate_bf16), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->experts) };
	return Glm52Skl2LaunchArgs(kIds[ci][CudaStageTileShift(tm) - 4u], CudaStagePersistentBlocks(sms, sh), 1u, 1u, (!ci && tm == 16u) ? 128u : 256u, 1u, sh, stream, ci ? af : ab, ci ? 9u : 8u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t GlmMoeMmaW2LaunchSliceC(const GlmBuffers *b, uint32_t sms, uint32_t tm, uint32_t ct, uint32_t snt, uint32_t sout, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	const uint32_t ci = c->expert_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 ? 2u : (c->expert_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u);
	const uint32_t sh = 2u * (tm * (ci ? 256u : 128u) + (ci == 2u ? 8192u : 16384u));
	static const uint32_t kIds[3][3] = {
		{ GLM52SKL2_glm52_moe_mma_w2_k128_bf16_m16, GLM52SKL2_glm52_moe_mma_w2_k128_bf16_m32, GLM52SKL2_glm52_moe_mma_w2_k128_bf16_m64 },
		{ GLM52SKL2_glm52_moe_mma_w2_k128_fp8_m16, GLM52SKL2_glm52_moe_mma_w2_k128_fp8_m32, GLM52SKL2_glm52_moe_mma_w2_k128_fp8_m64 },
		{ GLM52SKL2_glm52_moe_mma_w2_k128_nvfp4_m16, GLM52SKL2_glm52_moe_mma_w2_k128_nvfp4_m32, GLM52SKL2_glm52_moe_mma_w2_k128_nvfp4_m64 }
	};
	const SparkGpuArg af[11] = { SparkGpuArgP(b->expert_w2_weight), SparkGpuArgP(b->expert_w2_scale), SparkGpuArgP(b->intermediate_bf16), SparkGpuArgP(b->group_row_offset), SparkGpuArgP(b->group_tile_prefix_w2), SparkGpuArgP(b->expert_out_bf16), SparkGpuArgU32(ct * 128u), SparkGpuArgU32(snt), SparkGpuArgU32(sout), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->experts) };
	const SparkGpuArg ab[10] = { SparkGpuArgP(b->expert_w2_weight), SparkGpuArgP(b->intermediate_bf16), SparkGpuArgP(b->group_row_offset), SparkGpuArgP(b->group_tile_prefix_w2), SparkGpuArgP(b->expert_out_bf16), SparkGpuArgU32(ct * 128u), SparkGpuArgU32(snt), SparkGpuArgU32(sout), SparkGpuArgU32(c->hidden), SparkGpuArgU32(c->experts) };
	return Glm52Skl2LaunchArgs(kIds[ci][CudaStageTileShift(tm) - 4u], CudaStagePersistentBlocks(sms, sh), 1u, 1u, 256u, 1u, sh, stream, ci ? af : ab, ci ? 11u : 10u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t GlmIndexerKeysC(const GlmBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream, uint32_t ik_done)
{
	const GlmConfig *c = b->cfg;
	if ( !ik_done ) { const int32_t st = GlmLinearC(c, b->normed_bf16, b->weights->index_k, b->index_key_bf16, rows, c->hidden, c->index_dim, c->index_dim, 0u, sms, b->row_exact, stream, b->single_sequence_rows); if ( st != LM_LAUNCH_OK ) return st; }
	if ( (c->index_dim & 7u) == 0u && c->index_dim == 128u && c->rope == 64u && LmIsAligned16(b->index_key_bf16) && LmIsAligned16(b->weights->index_norm_weight) && LmIsAligned16(b->weights->index_norm_bias) )
	{
		const uint32_t flags = (c->index_pairing == LM_ROPE_HALF_SPLIT ? 1u : 0u) | (GlmRopeTable(c) ? 2u : 0u) | (c->rope_rounded_terms ? 4u : 0u);
		return Glm52Skl2_glm52_index_key_norm_rope_store_32(rows, 1u, 1u, 0u, 1u, stream, b->index_key_bf16, b->weights->index_norm_weight, b->weights->index_norm_bias, b->positions, b->rope_table, &b->index_shard, b->sequence_of_row, b->slots ? b->slots : b->positions, log2f(c->rope_theta), c->index_epsilon, flags) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	if ( NormSkl2_lm_layer_norm_bf16_pdl(rows, 1u, 1u, 0u, 1u, stream, b->index_key_bf16, b->weights->index_norm_weight, b->weights->index_norm_bias, b->index_key_bf16, c->index_dim, c->index_dim, c->index_epsilon) != SPARK_GPU_SUCCESS ||
		LmRopeLaunchC(c->index_pairing, GlmRopeTable(c), c->rope_rounded_terms ? LM_ROPE_ROUNDED_TERMS : LM_ROPE_FP32, b->index_key_bf16, b->positions, rows, c->index_dim, 0u, c->rope, c->rope_theta, b->rope_table, stream) != SPARK_GPU_SUCCESS ||
		LmKvShardStoreLaunchC(b->index_shard, b->index_key_bf16, b->sequence_of_row, b->slots ? b->slots : b->positions, rows, c->index_dim, GLM_PAGE_SLOTS, GlmIndexKvPageBytes(c), GlmIndexKvSlotBytes(c), stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return GlmLaunched();
}

static inline int32_t GlmIndexerQueryC(const GlmBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream, uint32_t dl, uint32_t iq_done)
{
	const GlmConfig *c = b->cfg;
	const uint32_t iq = GlmIndexQuery(c), flags = (c->index_pairing == LM_ROPE_HALF_SPLIT ? 1u : 0u) | (GlmRopeTable(c) ? 2u : 0u) | (c->rope_rounded_terms ? 4u : 0u);
	int32_t st = LM_LAUNCH_OK;
	if ( !iq_done )
	{
		if ( dl && (c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 || c->linear_codec == SPARK_WEIGHT_CODEC_BF16) && c->query_a % 128u == 0u && iq % 64u == 0u && LmIsAligned16(b->weights->index_q.weight) && LmIsAligned16(b->q_compressed_bf16) )
		{
			const bool fp8 = c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3;
			LmWeightPrefetchNote(stream, b->weights->index_q.weight, (uint64_t)iq * c->query_a * (fp8 ? 1u : 2u));
			const SparkGpuError e = (!b->single_sequence_rows && (rows <= 16u || b->row_exact))
				? (fp8 ? Glm52Skl2_glm52_index_q_exact_skip_fp8_128(iq / 8u, (rows + 7u) / 8u, 1u, 0u, 1u, stream, b->weights->index_q.weight, b->weights->index_q.scale, b->q_compressed_bf16, b->index_query_bf16, b->sequence_of_row, b->context_length, b->row_positions, rows, c->query_a, iq, dl)
					: Glm52Skl2_g5n_index_q_exact_skip_128(iq / 8u, (rows + 7u) / 8u, 1u, 0u, 1u, stream, b->weights->index_q.weight, b->q_compressed_bf16, b->index_query_bf16, b->sequence_of_row, b->context_length, b->row_positions, rows, c->query_a, iq, dl))
				: (fp8 ? Glm52Skl2_glm52_index_q_mma_skip_fp8_32x64(iq / 64u, (rows + 31u) / 32u, 1u, 0u, 1u, stream, b->weights->index_q.weight, b->weights->index_q.scale, b->q_compressed_bf16, b->index_query_bf16, b->sequence_of_row, b->context_length, b->row_positions, rows, c->query_a, iq, dl)
					: Glm52Skl2_g5n_index_q_mma_skip_32x64(iq / 64u, (rows + 31u) / 32u, 1u, 0u, 1u, stream, b->weights->index_q.weight, b->q_compressed_bf16, b->index_query_bf16, b->sequence_of_row, b->context_length, b->row_positions, rows, c->query_a, iq, dl));
			st = e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		}
		else if ( dl && rows == 1u )
			st = GlmSkinnyC(LmWeightCodecFormatC(c->linear_codec), b->weights->index_q.weight, GlmLinearScaleC(c, b->weights->index_q, c->query_a, iq), b->q_compressed_bf16, b->index_query_bf16, 0, rows, c->query_a, iq, iq, 0u, stream, b->sequence_of_row, b->context_length, b->row_positions, dl);
		else st = GlmLinearC(c, b->q_compressed_bf16, b->weights->index_q, b->index_query_bf16, rows, c->query_a, iq, iq, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
	}
	if ( st == LM_LAUNCH_OK )
	{
		if ( dl && LmIsAligned16(b->weights->index_head) && LmIsAligned16(b->normed_bf16) )
		{ LmWeightPrefetchNote(stream, b->weights->index_head, (uint64_t)c->index_heads * c->hidden * sizeof(uint16_t)); st = Glm52Skl2_glm52_index_head_skip_256(c->index_heads, (rows + 7u) / 8u, 1u, 0u, 1u, stream, b->weights->index_head, b->normed_bf16, b->index_head_weight, b->sequence_of_row, b->context_length, b->row_positions, rows, c->hidden, c->index_heads, dl) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH; }
		else if ( !dl && c->hidden % 64u == 0u && (c->index_heads == 32u || c->index_heads == 64u) && b->single_sequence_rows && !b->row_exact && LmIsAligned16(b->weights->index_head) && LmIsAligned16(b->normed_bf16) )
		{
			LmWeightPrefetchNote(stream, b->weights->index_head, (uint64_t)c->index_heads * c->hidden * sizeof(uint16_t));
			const uint32_t tm = rows >= 48u ? 64u : ((c->index_heads == 32u || rows >= 20u) ? 32u : 16u), sh = 3u * (tm + c->index_heads) * 128u, gx = (rows + tm - 1u) / tm;
			const uint32_t kid = c->index_heads == 32u ? (tm == 64u ? (uint32_t)GLM52SKL2_glm52_prefill_idx_head_mma_64x32 : (uint32_t)GLM52SKL2_glm52_prefill_idx_head_mma_32x32)
				: (tm == 64u ? (uint32_t)GLM52SKL2_glm52_prefill_idx_head_mma_64x64 : (tm == 32u ? (uint32_t)GLM52SKL2_glm52_prefill_idx_head_mma_32x64 : (uint32_t)GLM52SKL2_glm52_prefill_idx_head_mma_16x64));
			const SparkGpuArg a[5] = { SparkGpuArgP(b->weights->index_head), SparkGpuArgP(b->normed_bf16), SparkGpuArgP(b->index_head_weight), SparkGpuArgU32(rows), SparkGpuArgU32(c->hidden) };
			st = Glm52Skl2LaunchArgs(kid, gx, 1u, 1u, 128u, 1u, sh, stream, a, 5u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		}
		else st = GlmLinearBf16Into(b->normed_bf16, b->weights->index_head, 0, b->index_head_weight, rows, c->hidden, c->index_heads, c->index_heads, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
	}
	if ( st != LM_LAUNCH_OK ) return st;
	if ( Glm52Skl2_glm52_index_query_rope_skip_256(rows, (c->index_heads + 7u) / 8u, 1u, 0u, 1u, stream, b->index_query_bf16, b->positions, b->rope_table, dl ? b->sequence_of_row : 0, dl ? b->context_length : 0, dl ? b->row_positions : 0, dl, c->index_heads, log2f(c->rope_theta), flags) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t GlmAttentionProjectC(const GlmBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream, uint32_t *ik_done, uint32_t with_ik)
{
	const GlmConfig *c = b->cfg;
	const LmWeightFormat fmt = LmWeightCodecFormatC(c->linear_codec);
	uint32_t qf, qc, kvf, kvc;
	int32_t st = LM_LAUNCH_OK;
	if ( ik_done ) *ik_done = 0u;
	if ( !b->prenormed )
	{
		if ( GlmFusedResidualNorm(c, rows, stream, b->hidden_bf16, b->residual_bf16, b->weights->attn_norm, b->residual_bf16, b->normed_bf16) != SPARK_GPU_SUCCESS ||
			GlmNormGateC(c, b->normed_bf16, b->weights->attn_gate_down, b->weights->attn_gate_up, b->gate_bottleneck, rows, stream) != LM_LAUNCH_OK ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	GlmProjectionSlice(c->query_a, b->tp_degree, b->tp_rank, &qf, &qc);
	GlmProjectionSlice(GlmSlot(c), b->tp_degree, b->tp_rank, &kvf, &kvc);
	const uint32_t w = GlmProjectionSliceWidthC(c, b->tp_degree), qm = GlmProjectionSliceMax(c->query_a, b->tp_degree);
	if ( (c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 || c->linear_codec == SPARK_WEIGHT_CODEC_BF16) && c->hidden % 128u == 0u && b->single_sequence_rows && !b->row_exact && qc && kvc && LmIsAligned16(b->normed_bf16) && LmIsAligned16(b->projection_local_bf16) )
	{
		const GlmLinearWeight qa = GlmLinearRowsC(c, b->weights->q_a, qf, c->hidden), kva = GlmLinearRowsC(c, b->weights->kv_a, kvf, c->hidden);
		if ( LmIsAligned16(qa.weight) && LmIsAligned16(kva.weight) )
		{
			const uint32_t fik = (with_ik && b->weights->index_k.weight && (!GlmLinearScaledC(c) || b->weights->index_k.scale) && b->index_key_bf16 && LmIsAligned16(b->weights->index_k.weight) && LmIsAligned16(b->index_key_bf16)) ? 1u : 0u;
			const uint32_t fp8 = c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u, tm = rows >= 48u ? 64u : (rows >= 20u ? 32u : 16u);
			const uint32_t sh = 3u * (tm * (fp8 ? 256u : 128u) + 8192u), nt = (qc + 63u) / 64u + (kvc + 63u) / 64u + (fik ? (c->index_dim + 63u) / 64u : 0u);
			static const uint32_t kIds[2][3] = {
				{ GLM52SKL2_glm52_prefill_qkv_idx_bf16_m16, GLM52SKL2_glm52_prefill_qkv_idx_bf16_m32, GLM52SKL2_glm52_prefill_qkv_idx_bf16_m64 },
				{ GLM52SKL2_glm52_prefill_qkv_idx_fp8_m16, GLM52SKL2_glm52_prefill_qkv_idx_fp8_m32, GLM52SKL2_glm52_prefill_qkv_idx_fp8_m64 }
			};
			LmWeightPrefetchNote(stream, qa.weight, (uint64_t)qc * c->hidden * (fp8 ? 1u : 2u)); LmWeightPrefetchNote(stream, kva.weight, (uint64_t)kvc * c->hidden * (fp8 ? 1u : 2u));
			if ( fik ) LmWeightPrefetchNote(stream, b->weights->index_k.weight, (uint64_t)c->index_dim * c->hidden * (fp8 ? 1u : 2u));
			const SparkGpuArg a[17] = { SparkGpuArgP(b->normed_bf16), SparkGpuArgP(qa.weight), SparkGpuArgP(qa.scale), SparkGpuArgU32(qc), SparkGpuArgP(kva.weight), SparkGpuArgP(kva.scale), SparkGpuArgU32(kvc), SparkGpuArgP(fik ? b->weights->index_k.weight : 0), SparkGpuArgP(fik ? b->weights->index_k.scale : 0), SparkGpuArgU32(fik), SparkGpuArgU32(c->index_dim), SparkGpuArgP(b->projection_local_bf16), SparkGpuArgU32(w), SparkGpuArgU32(qm), SparkGpuArgP(b->index_key_bf16), SparkGpuArgU32(rows), SparkGpuArgU32(c->hidden) };
			if ( Glm52Skl2LaunchArgs(kIds[fp8][CudaStageTileShift(tm) - 4u], nt, (rows + tm - 1u) / tm, 1u, (!fp8 && tm == 16u) ? 128u : 256u, 1u, sh, stream, a, 17u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			if ( fik && ik_done ) *ik_done = 1u;
			return LM_LAUNCH_OK;
		}
	}
	if ( qc && kvc && ((rows <= LM_SKINNY_ROWS_WIDE && !b->single_sequence_rows) || b->row_exact) )
	{
		const GlmLinearWeight qa = GlmLinearRowsC(c, b->weights->q_a, qf, c->hidden), kva = GlmLinearRowsC(c, b->weights->kv_a, kvf, c->hidden);
		const uint32_t fik = (with_ik && b->weights->index_k.weight && (!GlmLinearScaledC(c) || b->weights->index_k.scale) && b->index_key_bf16 && qc + kvc + c->index_dim <= LM_SKINNY_SPLIT_MAX_OUTPUTS) ? 1u : 0u;
		const uint32_t tc = fik ? 3u : 2u;
		LmSkinnyDenseTarget t[3];
		memset(t, 0, sizeof(t));
		t[0].weight = qa.weight; t[0].output_bf16 = b->projection_local_bf16; t[0].output_dimension = qc; t[0].output_row_stride = w; t[0].scale = GlmLinearScaleC(c, qa, c->hidden, qc);
		t[1].weight = kva.weight; t[1].output_bf16 = b->projection_local_bf16; t[1].output_dimension = kvc; t[1].output_row_stride = w; t[1].output_column_offset = qm; t[1].scale = GlmLinearScaleC(c, kva, c->hidden, kvc);
		t[2].weight = b->weights->index_k.weight; t[2].output_bf16 = b->index_key_bf16; t[2].output_dimension = c->index_dim; t[2].output_row_stride = c->index_dim; t[2].scale = GlmLinearScaleC(c, b->weights->index_k, c->hidden, c->index_dim);
		if ( b->row_exact && rows > LM_SKINNY_ROWS_WIDE && (c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 || c->linear_codec == SPARK_WEIGHT_CODEC_BF16) )
		{
			const uint32_t as = qc + kvc + (fik ? c->index_dim : 0u) <= LM_SKINNY_SPLIT_MAX_OUTPUTS ? 1u : 0u;
			for ( uint32_t i = 0u; i < tc && st == LM_LAUNCH_OK; ++i )
				st = GlmExactLinearLaunchC(fmt, b->normed_bf16, t[i].weight, GlmLinearScaledC(c) ? (const float *)t[i].scale.data : 0, t[i].output_bf16, t[i].output_f32, rows, c->hidden, t[i].output_dimension, t[i].output_row_stride, t[i].output_column_offset, as, stream);
			if ( st != LM_LAUNCH_ERR_SHAPE ) { if ( st == LM_LAUNCH_OK && fik && ik_done ) *ik_done = 1u; return st; }
		}
		st = LmSkinnyDenseMultiC(fmt, t, tc, b->normed_bf16, rows, c->hidden, stream, rows > LM_SKINNY_ROWS_WIDE ? 1u : 0u, 1u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
		if ( st != LM_LAUNCH_ERR_SHAPE ) { if ( st == LM_LAUNCH_OK && fik && ik_done ) *ik_done = 1u; return st; }
		LM_LAUNCH_REFUSE("%s projection: fused q_a/kv_a refused %u rows\n", c->tag, rows);
	}
	if ( qc ) st = GlmLinearC(c, b->normed_bf16, GlmLinearRowsC(c, b->weights->q_a, qf, c->hidden), b->projection_local_bf16, rows, c->hidden, qc, w, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
	if ( st == LM_LAUNCH_OK && kvc ) st = GlmLinearC(c, b->normed_bf16, GlmLinearRowsC(c, b->weights->kv_a, kvf, c->hidden), b->projection_local_bf16, rows, c->hidden, kvc, w, qm, sms, b->row_exact, stream, b->single_sequence_rows);
	return st;
}

static inline int32_t GlmAttentionPrologueC(const GlmBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream, uint16_t *pq, uint32_t store_kv, uint32_t fuse_iq, uint32_t dl, uint32_t *iq_done)
{
	const GlmConfig *c = b->cfg;
	const LmWeightFormat fmt = LmWeightCodecFormatC(c->linear_codec);
	const uint32_t slot = GlmSlot(c), iq = GlmIndexQuery(c), qh = GlmQueryHead(c), qin = GlmQueryInput(c);
	const uint32_t ut = GlmRopeTable(c), rt = c->rope_rounded_terms ? 1u : 0u;
	const float l2t = log2f(c->rope_theta);
	int32_t st = LM_LAUNCH_OK;
	if ( iq_done ) *iq_done = 0u;
	if ( Glm52Skl2_glm52_projection_norm_256(rows, 2u, 1u, 0u, 1u, stream, b->projection_gather_bf16, b->weights->q_a_norm, b->weights->kv_a_norm, b->positions, b->q_compressed_bf16, b->kv_slot_bf16, rows, b->tp_degree, GlmProjectionSliceWidthC(c, b->tp_degree), GlmProjectionSliceMax(c->query_a, b->tp_degree), c->query_a, c->latent, slot, l2t, c->rms_epsilon, b->q_input_bf16, b->rope_table, &b->cache_shard, b->sequence_of_row, b->slots ? b->slots : b->positions, store_kv, GLM_PAGE_SLOTS * c->layers, (c->query_concat ? 1u : 0u) | (c->norm_round_first ? 2u : 0u) | (ut ? 4u : 0u) | (rt ? 8u : 0u)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( !c->query_concat && fuse_iq && (rows == 1u || !dl) && ((rows <= LM_SKINNY_ROWS_WIDE && !b->single_sequence_rows) || b->row_exact) && b->weights->index_q.weight && (!GlmLinearScaledC(c) || b->weights->index_q.scale) && b->index_query_bf16 && ((b->q_b_rows > LM_SKINNY_SPLIT_MAX_OUTPUTS && iq > LM_SKINNY_SPLIT_MAX_OUTPUTS) || c->query_a / (128u / LmFormatInfo(fmt).stored_bits) < LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES) )
	{
		LmSkinnyDenseTarget t[2];
		memset(t, 0, sizeof(t));
		t[0].weight = b->weights->q_b.weight; t[0].output_bf16 = b->q_bf16; t[0].output_dimension = b->q_b_rows; t[0].output_row_stride = b->q_b_rows; t[0].scale = GlmLinearScaleC(c, b->weights->q_b, c->query_a, b->q_b_rows);
		t[1].weight = b->weights->index_q.weight; t[1].output_bf16 = b->index_query_bf16; t[1].output_dimension = iq; t[1].output_row_stride = iq; t[1].scale = GlmLinearScaleC(c, b->weights->index_q, c->query_a, iq);
		st = LM_LAUNCH_ERR_SHAPE;
		if ( b->row_exact && rows > LM_SKINNY_ROWS_WIDE && (c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 || c->linear_codec == SPARK_WEIGHT_CODEC_BF16) )
		{
			st = GlmExactLinearLaunchC(fmt, b->q_compressed_bf16, b->weights->q_b.weight, GlmLinearScaledC(c) ? b->weights->q_b.scale : 0, b->q_bf16, 0, rows, c->query_a, b->q_b_rows, b->q_b_rows, 0u, 0u, stream);
			if ( st == LM_LAUNCH_OK ) st = GlmExactLinearLaunchC(fmt, b->q_compressed_bf16, b->weights->index_q.weight, GlmLinearScaledC(c) ? b->weights->index_q.scale : 0, b->index_query_bf16, 0, rows, c->query_a, iq, iq, 0u, 0u, stream);
		}
		if ( st == LM_LAUNCH_ERR_SHAPE ) st = LmSkinnyDenseMultiC(fmt, t, 2u, b->q_compressed_bf16, rows, c->query_a, stream, rows > LM_SKINNY_ROWS_WIDE ? 1u : 0u, 0u, (dl && rows == 1u) ? 1u : LM_SKINNY_MULTI_MAX, b->sequence_of_row, b->context_length, b->row_positions, dl);
		if ( st == LM_LAUNCH_OK ) { if ( iq_done ) *iq_done = 1u; }
		else if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
		else st = GlmLinearC(c, b->q_compressed_bf16, b->weights->q_b, b->q_bf16, rows, qin, b->q_b_rows, b->q_b_rows, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
	}
	else st = GlmLinearC(c, c->query_concat ? b->q_input_bf16 : b->q_compressed_bf16, b->weights->q_b, b->q_bf16, rows, qin, b->q_b_rows, b->q_b_rows, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
	if ( st != LM_LAUNCH_OK ) return st;
	const uint16_t *kv_w = b->weights->kv_b_key + (uint64_t)b->tp_rank * b->attn_heads * c->latent * c->nope; LmWeightPrefetchNote(stream, kv_w, (uint64_t)b->attn_heads * c->latent * c->nope * sizeof(uint16_t));
	if ( pq )
	{
		if ( c->nope % 64u == 0u && c->nope <= 256u && c->rope == 64u && c->latent % 16u == 0u && !b->single_sequence_rows && rows == 1u && (c->latent / 16u) * b->attn_heads >= 48u )
		{ return Glm52Skl2_glm52_kv_b_key_rope_b1_32(c->latent / 16u, b->attn_heads, 1u, 0u, 1u, stream, b->q_bf16, kv_w, b->positions, b->rope_table, pq, c->nope, c->latent, qh, ut, rt, l2t) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH; }
		if ( c->nope % 8u == 0u && c->nope <= 200u && c->rope == 64u && c->latent % 16u == 0u && !b->single_sequence_rows && rows > 1u && (rows <= 16u || b->row_exact) )
		{
			static const uint32_t kIds[4] = { GLM52SKL2_glm52_kv_b_key_rope_chain_r2, GLM52SKL2_glm52_kv_b_key_rope_chain_r4, GLM52SKL2_glm52_kv_b_key_rope_chain_r8, GLM52SKL2_glm52_kv_b_key_rope_chain_multi };
			static const uint32_t kTh[4] = { 32u, 64u, 128u, 128u };
			const uint32_t ri = rows == 2u ? 0u : (rows <= 4u ? 1u : (rows <= 8u ? 2u : 3u));
			const SparkGpuArg a[13] = { SparkGpuArgP(b->q_bf16), SparkGpuArgP(kv_w), SparkGpuArgP(b->positions), SparkGpuArgP(b->rope_table), SparkGpuArgP(pq), SparkGpuArgU32(b->attn_heads), SparkGpuArgU32(rows), SparkGpuArgU32(c->nope), SparkGpuArgU32(c->latent), SparkGpuArgU32(qh), SparkGpuArgU32(ut), SparkGpuArgU32(rt), SparkGpuArgF32(l2t) };
			return Glm52Skl2LaunchArgs(kIds[ri], c->latent / 16u, b->attn_heads, 1u, kTh[ri], 1u, 0u, stream, a, 13u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		}
	}
	uint16_t *rope_dst = pq ? pq : b->query_rope_bf16, *lat_dst = pq ? pq : b->query_latent_bf16;
	const uint32_t rope_str = pq ? slot : c->rope, rope_off = pq ? c->latent : 0u, lat_str = pq ? slot : c->latent;
	if ( c->rope == 64u && b->attn_heads == 4u )
	{ if ( Glm52Skl2_glm52_prefill_extract_rope_256((rows + 1u) / 2u, 1u, 1u, 0u, 1u, stream, b->q_bf16, rope_dst, b->positions, b->rope_table, rows, qh, c->nope, rope_str, rope_off, l2t, ut | (rt << 1u)) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH); }
	else if ( LmExtractRopePerHeadLaunchC(LM_ROPE_INTERLEAVED, ut, rt ? LM_ROPE_ROUNDED_TERMS : LM_ROPE_FP32, b->q_bf16, rope_dst, b->positions, b->attn_heads, qh, c->nope, c->rope, c->rope_theta, b->rope_table, pq ? slot : 0u, rope_off, rows, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( LmPerHeadProjectChainLaunchC(c->nope, c->latent, qh, 0u, lat_str, b->q_bf16, kv_w, lat_dst, b->attn_heads, rows, stream, b->row_exact, b->single_sequence_rows) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return LM_LAUNCH_OK;
}

static inline int32_t GlmAttentionOutputC(const GlmBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	const uint16_t *kv_v = b->weights->kv_b_value + (uint64_t)b->tp_rank * b->attn_heads * c->value * c->latent; LmWeightPrefetchNote(stream, kv_v, (uint64_t)b->attn_heads * c->value * c->latent * sizeof(uint16_t));
	const uint32_t qh = GlmQueryHead(c), go = c->nope + c->rope, hg = c->query_gate ? 1u : 0u;
	uint32_t gated = 0u;
	if ( c->latent % 64u == 0u && c->latent <= 512u && c->value % 16u == 0u )
	{
		if ( !b->single_sequence_rows && rows == 1u )
		{ if ( Glm52Skl2_glm52_kv_b_value_b1_gate_32(c->value / 16u, b->attn_heads, 1u, 0u, 1u, stream, b->attention_latent_bf16, kv_v, b->q_bf16, b->attention_value_bf16, c->latent, c->value, qh, go, hg) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH); gated = 1u; }
		else if ( !b->single_sequence_rows && rows > 1u && (rows <= 8u || b->row_exact) )
		{
			static const uint32_t kIds[3] = { GLM52SKL2_glm52_kv_b_value_chain_r2, GLM52SKL2_glm52_kv_b_value_chain_r4, GLM52SKL2_glm52_kv_b_value_chain_r8 };
			static const uint32_t kTh[3] = { 64u, 128u, 128u };
			const uint32_t ri = rows == 2u ? 0u : (rows <= 4u ? 1u : 2u);
			const SparkGpuArg a[11] = { SparkGpuArgP(b->attention_latent_bf16), SparkGpuArgP(kv_v), SparkGpuArgP(b->q_bf16), SparkGpuArgP(b->attention_value_bf16), SparkGpuArgU32(b->attn_heads), SparkGpuArgU32(rows), SparkGpuArgU32(c->latent), SparkGpuArgU32(c->value), SparkGpuArgU32(qh), SparkGpuArgU32(go), SparkGpuArgU32(hg) };
			if ( Glm52Skl2LaunchArgs(kIds[ri], c->value / 16u, b->attn_heads, 1u, kTh[ri], 1u, 0u, stream, a, 11u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			gated = 1u;
		}
		else if ( c->query_gate && c->value % 64u == 0u && !b->row_exact && (b->single_sequence_rows || rows > 8u) )
		{ if ( Glm52Skl2_glm52_kv_b_value_mma_gate_128(c->value / 64u, b->attn_heads, (rows + 63u) / 64u, 0u, 1u, stream, b->attention_latent_bf16, kv_v, b->q_bf16, b->attention_value_bf16, b->attn_heads, rows, c->latent, c->value, qh, go, hg) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH); gated = 1u; }
	}
	if ( !gated )
	{
		if ( LmPerHeadProjectChainLaunchC(c->latent, c->value, c->latent, 0u, c->value, b->attention_latent_bf16, kv_v, b->attention_value_bf16, b->attn_heads, rows, stream, b->row_exact, b->single_sequence_rows) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		if ( c->query_gate && NormSkl2_lm_head_sigmoid_gate_pdl(rows, b->attn_heads, 1u, 0u, 1u, stream, b->attention_value_bf16, b->q_bf16, c->value, b->attn_heads, qh, go) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return GlmLinearC(c, b->attention_value_bf16, b->weights->o_proj, b->attention_out_bf16, rows, b->attn_output_columns, c->hidden, c->hidden, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
}

static inline int32_t GlmShardScatterPreC(const GlmBuffers *b, uint32_t rows, uint32_t ctx, uint32_t layer, uint32_t sms, SparkGpuStream stream, uint32_t ik_done)
{
	const GlmConfig *c = b->cfg;
	const uint32_t idx = GlmShardIndexingC(c, layer, ctx);
	uint32_t iq_done = 0u;
	int32_t st = GlmAttentionPrologueC(b, rows, sms, stream, b->shard_send_bf16, 1u, idx, c->selected, &iq_done);
	if ( st == LM_LAUNCH_OK && c->full_indexer(layer) && ik_done < 2u ) st = GlmIndexerKeysC(b, rows, sms, stream, ik_done);
	if ( st == LM_LAUNCH_OK && idx ) st = GlmIndexerQueryC(b, rows, sms, stream, c->selected, iq_done);
	if ( st == LM_LAUNCH_OK && idx )
	{
		const uint32_t ss = SparkKvShardGatherKeys(b->kv_shard, ctx), keep = GlmShardKeepC(c, b->kv_shard, ctx), cr = GlmIndexerChunkRows(b->selection_floats, rows, ss), iq = GlmIndexQuery(c);
		const float qks = c->index_scale / sqrtf((float)c->index_heads);
		void *cands = (uint8_t *)b->shard_send_bf16 + b->shard_candidate_offset;
		for ( uint32_t first = 0u; first < rows; first += cr )
		{
			const uint32_t cnt = rows - first < cr ? rows - first : cr;
			const uint32_t *fp = b->fork_positions ? b->fork_positions + first : 0, *op = b->slot_offsets ? b->slot_offsets + first : 0;
			SparkGpuError e;
			if ( cnt >= LM_INDEX_SCORE_WARPS && !fp )
			{
				const uint32_t ry = (cnt + LM_INDEX_SCORE_WARPS - 1u) / LM_INDEX_SCORE_WARPS, mt = (ss + LM_INDEX_SCORE_TILE_POSITIONS - 1u) / LM_INDEX_SCORE_TILE_POSITIONS, tgx = (96u + ry - 1u) / ry, gx = mt < tgx ? (mt ? mt : 1u) : tgx;
				e = c->index_heads == 32u ? Glm52Skl2_glm52_index_score_skip_h32_r8(gx, ry, 1u, 0u, 1u, stream, b->index_query_bf16 + (uint64_t)first * iq, b->index_head_weight + (uint64_t)first * c->index_heads, &b->index_shard, b->sequence_of_row + first, b->context_length, b->row_positions + first, cnt, ss, qks, b->selection_scores, fp, op, c->selected)
					: Glm52Skl2_glm52_index_score_skip_h64_r8(gx, ry, 1u, 0u, 1u, stream, b->index_query_bf16 + (uint64_t)first * iq, b->index_head_weight + (uint64_t)first * c->index_heads, &b->index_shard, b->sequence_of_row + first, b->context_length, b->row_positions + first, cnt, ss, qks, b->selection_scores, fp, op, c->selected);
			}
			else
			{
				const uint32_t mb = (ss + LM_INDEX_SCORE_WARPS * LM_INDEX_SCORE_TILE_POSITIONS - 1u) / (LM_INDEX_SCORE_WARPS * LM_INDEX_SCORE_TILE_POSITIONS), tgx = (48u + cnt - 1u) / cnt, cgx = tgx < 16u ? 16u : tgx, gx = mb < cgx ? (mb ? mb : 1u) : cgx;
				e = c->index_heads == 32u ? Glm52Skl2_glm52_index_score_skip_h32_r1(gx, cnt, 1u, 0u, 1u, stream, b->index_query_bf16 + (uint64_t)first * iq, b->index_head_weight + (uint64_t)first * c->index_heads, &b->index_shard, b->sequence_of_row + first, b->context_length, b->row_positions + first, cnt, ss, qks, b->selection_scores, fp, op, c->selected)
					: Glm52Skl2_glm52_index_score_skip_h64_r1(gx, cnt, 1u, 0u, 1u, stream, b->index_query_bf16 + (uint64_t)first * iq, b->index_head_weight + (uint64_t)first * c->index_heads, &b->index_shard, b->sequence_of_row + first, b->context_length, b->row_positions + first, cnt, ss, qks, b->selection_scores, fp, op, c->selected);
			}
			if ( e != SPARK_GPU_SUCCESS || LmIndexSelectLocalLaunchC(b->kv_shard, b->selection_scores, ss, b->sequence_of_row + first, b->context_length, b->row_positions + first, keep, c->selected, cnt, (uint64_t *)cands + (uint64_t)first * keep, b->index_error, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		}
		st = GlmLaunched();
	}
	return st;
}

static inline int32_t GlmShardScatterMidC(const GlmBuffers *b, uint32_t rows, uint32_t ctx, uint32_t layer, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	if ( GlmShardIndexingC(c, layer, ctx) )
	{
		const uint32_t keep = GlmShardKeepC(c, b->kv_shard, ctx), cr = b->index_bitmap_rows < rows ? b->index_bitmap_rows : rows;
		const uint64_t *cands = (const uint64_t *)((const uint8_t *)b->shard_received_bf16 + b->shard_candidate_offset);
		for ( uint32_t first = 0u; first < rows; first += cr )
			if ( LmIndexSelectMergeLaunchC(cands + (uint64_t)first * keep, b->shard_rank_stride_bytes / 8u, b->kv_shard, keep, b->sequence_of_row + first, b->context_length, b->row_positions + first, c->selected, c->selected, rows - first < cr ? rows - first : cr, b->index_bitmap_words, b->index_bitmaps, b->selected_positions + (uint64_t)first * c->selected, b->index_error, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	return LmLatentShardAttendCoopLaunchC(GLM_PAGE_SLOTS, GlmKvPageBytes(c), GlmSlotBytes(c), c->latent, c->rope, LmKvShardToAnyView(b->cache_shard), b->shard_received_bf16, b->shard_rank_stride_bytes / 2u, b->attn_heads, b->sequence_of_row, b->context_length, b->row_positions, ctx > c->selected ? b->selected_positions : 0, c->selected, c->selected, c->qk_scale, (float *)b->expert_out_bf16, b->shard_coop_floats, b->shard_split_done, b->shard_split_done_count, b->shard_partials, b->shard_partial_stride, rows, stream, b->fork_positions, b->slot_offsets, LM_LATENT_SHARD_COOP_CHUNK_TILES) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t GlmShardGatherPreC(const GlmBuffers *b, uint32_t rows, uint32_t ctx, uint32_t layer, uint32_t sms, SparkGpuStream stream, uint32_t ik_done)
{
	const GlmConfig *c = b->cfg;
	int32_t st = GlmAttentionPrologueC(b, rows, sms, stream, 0, 1u, 0u, 0u, 0);
	if ( st == LM_LAUNCH_OK && c->full_indexer(layer) ) st = GlmIndexerKeysC(b, rows, sms, stream, ik_done);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( SparkGpuMemcpyAsync(b->kv_gather_latent_tail, b->kv_slot_bf16, (size_t)rows * GlmSlotBytes(c), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
		Glm52Skl2_glm52_row_digest_256(rows, 1u, 1u, 0u, 1u, stream, b->kv_slot_bf16, GlmSlot(c), b->positions, rows, (uint64_t)layer, b->kv_gather_digest) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( GlmShardIndexingC(c, layer, ctx) )
	{
		if ( (st = GlmIndexerQueryC(b, b->kv_select_rows, sms, stream, 0u, 0u)) != LM_LAUNCH_OK ) return st;
		const uint32_t ss = SparkKvShardGatherKeys(b->kv_shard, ctx), cr = GlmIndexerChunkRows(b->selection_floats, b->kv_select_rows, ss), iq = GlmIndexQuery(c);
		const float qks = c->index_scale / sqrtf((float)c->index_heads);
		for ( uint32_t first = 0u; first < b->kv_select_rows; first += cr )
		{
			const uint32_t cnt = b->kv_select_rows - first < cr ? b->kv_select_rows - first : cr;
			if ( LmWeightedSparseScoreLaunchC(GLM_PAGE_SLOTS, GlmIndexKvSlotBytes(c), c->index_heads, c->index_dim, 0u, 1u, 0, b->index_shard, b->index_query_bf16 + (uint64_t)first * iq, b->index_head_weight + (uint64_t)first * c->index_heads, b->sequence_of_row + first, b->context_length, b->row_positions ? b->row_positions + first : 0, cnt, ss, qks, b->selection_scores, stream, 0, 0, 0u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			if ( b->kv_select_candidates && b->kv_select_keep == ss )
			{ if ( Glm52Skl2_glm52_index_pack_direct_256((ss + GLM_THREADS - 1u) / GLM_THREADS, cnt, 1u, 0u, 1u, stream, b->kv_shard.degree, b->kv_shard.rank, b->kv_shard.grain, b->selection_scores, ss, cnt, b->kv_select_candidates + (uint64_t)first * b->kv_select_keep) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH); continue; }
			if ( LmTopkExactLaunchC(b->selection_scores, cnt, ss, b->kv_select_keep, LM_TOPK_EXACT_CHUNK, LM_TOPK_EXACT_CHUNKED_ROWS, b->topk_scratch_values, b->topk_scratch_positions, b->topk_scratch_entries, b->kv_select_local + (uint64_t)first * b->kv_select_keep, stream, 0, 0, 0, 0u, 1u) != SPARK_GPU_SUCCESS ||
				(b->kv_select_candidates && LmIndexShardCandidatePackLaunchC(b->kv_shard, b->selection_scores, ss, b->kv_select_local + (uint64_t)first * b->kv_select_keep, b->kv_select_keep, cnt, b->kv_select_candidates + (uint64_t)first * b->kv_select_keep, stream) != SPARK_GPU_SUCCESS) )
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		}
		if ( GlmLaunched() != LM_LAUNCH_OK ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	}
	if ( !b->kv_gather_old_keys ) return LM_LAUNCH_OK;
	return LmKvShardGatherPackRangeLaunchC(b->cache_shard, b->kv_gather_sequences, b->kv_gather_offset, b->kv_gather_old_bound, 1u, 0u, LM_KV_SHARD_KEYS_ALL, b->kv_gather_old_keys, b->kv_gather_latent_pack, GLM_PAGE_SLOTS, GlmKvPageBytes(c), GlmSlotBytes(c), stream) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t GlmShardGatherPostC(const GlmBuffers *b, uint32_t rows, uint32_t ctx, uint32_t sms, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	const uint32_t *sel = ctx > c->selected ? b->selected_positions : 0;
	if ( (b->single_sequence_rows || b->prefill_block_table) && (rows > LM_SKINNY_ROWS || b->single_sequence_rows) )
	{
		if ( !sel )
		{
			if ( LmLatentAttentionPrefillLaunchC(1u, GlmSlotBytes(c), GlmSlotBytes(c), GLM_PREFILL_QUERIES, b->query_latent_bf16, b->query_rope_bf16, b->cache_gathered, b->kv_gather_rows_zero, b->row_positions, b->attn_heads, c->qk_scale, b->attention_latent_bf16, rows, b->prefill_block_table, b->prefill_table_blocks, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return GlmAttentionOutputC(b, rows, sms, stream);
		}
		if ( b->prefill_union_positions )
		{
			if ( LmLatentAttentionSparsePrefillLaunchC(1u, GlmSlotBytes(c), GlmSlotBytes(c), c->selected, GLM_PREFILL_QUERIES, b->query_latent_bf16, b->query_rope_bf16, b->cache_gathered, b->kv_gather_rows_zero, b->row_positions, b->attn_heads, c->qk_scale, b->attention_latent_bf16, rows, b->prefill_block_table, b->prefill_table_blocks, sel, b->selected_position_count, b->prefill_union_positions, b->prefill_union_masks, b->prefill_union_counts, b->prefill_union_entries, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return GlmAttentionOutputC(b, rows, sms, stream);
		}
	}
	SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
}

static inline int32_t GlmPostNormGate(const GlmBuffers *b, uint32_t rows, SparkGpuStream stream)
{
	if ( b->prenormed ) return LM_LAUNCH_OK;
	if ( GlmFusedResidualNorm(b->cfg, rows, stream, b->attention_out_bf16, b->residual_bf16, b->weights->post_norm, b->residual_bf16, b->normed_bf16) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return GlmNormGateC(b->cfg, b->normed_bf16, b->weights->post_gate_down, b->weights->post_gate_up, b->gate_bottleneck, rows, stream);
}

static inline int32_t GlmDenseMlpC(const GlmBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	if ( GlmPostNormGate(b, rows, stream) != LM_LAUNCH_OK ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	const int32_t st = GlmLinearC(c, b->normed_bf16, b->weights->dense_gate_up, b->gate_up_bf16, rows, c->hidden, b->dense_gate_up_rows, b->dense_gate_up_rows, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( NormSkl2_lm_silu_mul_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, b->dense_intermediate, 0u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return GlmLinearC(c, b->intermediate_bf16, b->weights->dense_down, b->hidden_bf16, rows, b->dense_intermediate, c->hidden, c->hidden, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
}

static inline uint32_t GlmMoeFusedReady(const GlmBuffers *b, uint32_t rows)
{
	const GlmConfig *c = b->cfg;
	return (((c->expert_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 && c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3) || ((c->expert_codec == SPARK_WEIGHT_CODEC_BF16 || c->expert_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1) && c->linear_codec == SPARK_WEIGHT_CODEC_BF16)) &&
		c->hidden % 128u == 0u && c->hidden / 16u >= LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES && !b->single_sequence_rows && rows >= 1u && rows <= (c->linear_codec == SPARK_WEIGHT_CODEC_BF16 ? 4u : 8u) && c->top_k == 8u && b->expert_intermediate == 128u && b->shared_intermediate == 128u &&
		b->expert_w1_weight && (!GlmExpertScaledC(c) || b->expert_w1_scale) && b->expert_w2_weight && (!GlmExpertScaledC(c) || b->expert_w2_scale) && b->weights->shared_gate_up.weight && (!GlmLinearScaledC(c) || b->weights->shared_gate_up.scale) && b->weights->shared_down.weight && (!GlmLinearScaledC(c) || b->weights->shared_down.scale) &&
		(c->expert_codec == SPARK_WEIGHT_CODEC_BF16 ? LmIsAligned32(b->expert_w1_weight) : LmIsAligned16(b->expert_w1_weight)) && LmIsAligned16(b->expert_w2_weight) && (c->linear_codec == SPARK_WEIGHT_CODEC_BF16 ? (LmIsAligned32(b->weights->shared_gate_up.weight) && LmIsAligned32(b->normed_bf16)) : (LmIsAligned16(b->weights->shared_gate_up.weight) && LmIsAligned16(b->normed_bf16))) && LmIsAligned16(b->weights->shared_down.weight) && LmIsAligned16(b->intermediate_bf16) && LmIsAligned16(b->gate_up_bf16)) ? 1u : 0u;
}

static inline int32_t GlmMoeRouteC(const GlmBuffers *b, uint32_t rows, uint32_t packed, uint32_t sms, SparkGpuStream stream, uint32_t skip_build)
{
	const GlmConfig *c = b->cfg;
	int32_t st;
	if ( GlmPostNormGate(b, rows, stream) != LM_LAUNCH_OK ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( (st = GlmLinearBf16Into(b->normed_bf16, b->weights->router, 0, b->router_logits, rows, c->hidden, c->experts, c->experts, 0u, sms, b->row_exact, stream, b->single_sequence_rows)) != LM_LAUNCH_OK ) return st;
	if ( GlmLaunched() != LM_LAUNCH_OK ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	if ( !b->route_fault ) SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	if ( c->expert_groups > 1u )
	{
		if ( c->experts <= LM_TOPK_SMALL_LIMIT && c->top_k <= LM_TOPK_SELECT_ROUNDS && rows <= 4u && packed <= LM_ROUTE_SMALL_MAX )
			return Glm52Skl2_glm52_grouped_topk_route_small_256(1u, 1u, 1u, 0u, 1u, stream, b->router_logits, b->weights->router_bias, c->routed_scale, b->route_fault, rows, c->experts, c->expert_groups, c->top_groups, b->route_expert, b->route_weight, b->group_row_offset, b->route_packed_row, b->route_source_token, LmLaunchGroupedTileM(rows, c->top_k, c->experts), (b->expert_w1_rows + GLM_TILE_N - 1u) / GLM_TILE_N, b->group_tile_prefix_w1, (c->hidden + GLM_TILE_N - 1u) / GLM_TILE_N, b->group_tile_prefix_w2) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		if ( LmTopkSmallLaunchC(rows, b->router_logits, c->experts, c->top_k, 1u, c->expert_groups, c->top_groups, LM_TOPK_SCORE_SIGMOID, b->route_expert, b->route_weight, b->weights->router_bias, 0, c->routed_scale, b->route_fault, stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		st = LmRouteBuildC(c->experts, b->route_expert, rows, packed, c->top_k, b->group_row_offset, b->route_packed_row, b->route_source_token, b->expert_w1_rows, c->hidden, GLM_TILE_N, GLM_TILE_N, b->group_tile_prefix_w1, b->group_tile_prefix_w2, stream);
	}
	else if ( skip_build ) st = LmTopkRouteLaunchC(rows, c->top_k, 1u, LM_TOPK_SCORE_SIGMOID, b->router_logits, c->experts, b->route_expert, b->route_weight, b->weights->router_bias, 0, c->routed_scale, b->route_fault, stream) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	else st = LmTopkRouteBuildC(c->experts, c->top_k, 1u, LM_TOPK_SCORE_SIGMOID, b->router_logits, b->weights->router_bias, 0, c->routed_scale, b->route_fault, rows, packed, b->route_expert, b->route_weight, b->group_row_offset, b->route_packed_row, b->route_source_token, b->expert_w1_rows, c->hidden, GLM_TILE_N, b->group_tile_prefix_w1, b->group_tile_prefix_w2, stream);
	return st != LM_LAUNCH_OK ? st : GlmLaunched();
}

static inline int32_t GlmExpertsProjectC(const GlmBuffers *b, const void *w, const void *scd, const uint16_t *in, uint16_t *out, uint32_t rows, uint32_t packed, uint32_t mode, uint32_t k, uint32_t n, uint32_t sms, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	const LmWeightFormat fmt = LmWeightCodecFormatC(c->expert_codec);
	const LmScaleTensor sc = LmWeightCodecScaleTensorC(c->expert_codec, scd, c->experts, n, k);
	if ( b->row_exact ) return LmSkinnyGroupedExpertsC(fmt, w, sc, in, out, b->group_row_offset, b->route_source_token, c->experts, packed, mode, k, n, stream, 1u);
	if ( b->single_sequence_rows || rows >= (mode ? GLM_STREAM_EXPERT_W2_ROWS : GlmStreamExpertW1RowsC(c)) )
	{
		const int32_t st = LmStreamGemmGroupedC(fmt, w, sc, in, out, b->group_row_offset, mode == 0u ? b->route_source_token : 0, c->experts, packed, k, n, sms, stream);
		return st != LM_LAUNCH_OK ? st : GlmLaunched();
	}
	const int32_t st = rows == 1u ? LmSkinnyExpertsC(fmt, w, sc, in, out, b->route_expert, b->route_packed_row, packed, c->top_k, mode, k, n, stream)
		: LmSkinnyGroupedExpertsC(fmt, w, sc, in, out, b->group_row_offset, b->route_source_token, c->experts, packed, mode, k, n, stream, 0u);
	if ( st == LM_LAUNCH_ERR_SHAPE ) LM_LAUNCH_REFUSE("%s experts: skinny kernel refused %s for %u rows\n", c->tag, mode == 0u ? "w1" : "w2", rows);
	return st != LM_LAUNCH_OK ? st : GlmLaunched();
}

static inline int32_t GlmMoeSharedProjectC(const GlmBuffers *b, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	const bool bf16 = c->linear_codec == SPARK_WEIGHT_CODEC_BF16;
	if ( (c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 || bf16) && c->hidden % 128u == 0u && c->hidden / 16u >= LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES && !b->single_sequence_rows && (rows <= 16u || b->row_exact) && b->shared_intermediate == 128u && b->weights->shared_gate_up.weight && (!GlmLinearScaledC(c) || b->weights->shared_gate_up.scale) && (bf16 ? (LmIsAligned32(b->weights->shared_gate_up.weight) && LmIsAligned32(b->normed_bf16)) : (LmIsAligned16(b->weights->shared_gate_up.weight) && LmIsAligned16(b->normed_bf16))) && LmIsAligned16(b->intermediate_bf16) )
	{
		LmWeightPrefetchNote(stream, b->weights->shared_gate_up.weight, (uint64_t)b->shared_gate_up_rows * c->hidden * (bf16 ? 2u : 1u));
		if ( (!bf16 ? Glm52Skl2_glm52_shared_w1_act_tile_fp8_r4(b->shared_intermediate / 2u, (rows + 3u) / 4u, 1u, 0u, 1u, stream, b->weights->shared_gate_up.weight, b->weights->shared_gate_up.scale, b->normed_bf16, b->intermediate_bf16, rows, c->hidden) : (rows <= 4u ? Glm52Skl2_glm52_shared_w1_act_tile_bf16_r4(b->shared_intermediate / 2u, 1u, 1u, 0u, 1u, stream, b->weights->shared_gate_up.weight, b->normed_bf16, b->intermediate_bf16, rows, c->hidden) : Glm52Skl2_glm52_shared_w1_act_tile_bf16_r8(b->shared_intermediate / 2u, (rows + 7u) / 8u, 1u, 0u, 1u, stream, b->weights->shared_gate_up.weight, b->normed_bf16, b->intermediate_bf16, rows, c->hidden))) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return GlmLinearC(c, b->intermediate_bf16, b->weights->shared_down, b->shared_out_bf16, rows, b->shared_intermediate, c->hidden, c->hidden, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
	}
	if ( bf16 && c->hidden % 128u == 0u && (b->single_sequence_rows || (!b->row_exact && rows >= 32u)) && b->shared_intermediate == 128u && b->weights->shared_gate_up.weight && LmIsAligned16(b->weights->shared_gate_up.weight) && LmIsAligned16(b->normed_bf16) && LmIsAligned16(b->intermediate_bf16) )
	{ const uint32_t tm = rows >= 512u ? 32u : 16u, sh = 3u * (tm * 128u + 16384u); if ( (tm == 32u ? Glm52Skl2_glm52_shared_mma_w1_act_m32(2u, (rows + tm - 1u) / tm, 1u, sh, 1u, stream, b->weights->shared_gate_up.weight, b->normed_bf16, b->intermediate_bf16, rows, c->hidden) : Glm52Skl2_glm52_shared_mma_w1_act_m16(2u, (rows + tm - 1u) / tm, 1u, sh, 1u, stream, b->weights->shared_gate_up.weight, b->normed_bf16, b->intermediate_bf16, rows, c->hidden)) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH); return GlmLinearC(c, b->intermediate_bf16, b->weights->shared_down, b->shared_out_bf16, rows, b->shared_intermediate, c->hidden, c->hidden, 0u, sms, b->row_exact, stream, b->single_sequence_rows); }
	const int32_t st = GlmLinearC(c, b->normed_bf16, b->weights->shared_gate_up, b->gate_up_bf16, rows, c->hidden, b->shared_gate_up_rows, b->shared_gate_up_rows, 0u, sms, b->row_exact, stream, b->single_sequence_rows || (c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 && !b->row_exact && rows >= 16u) ? 1u : 0u);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( b->shared_intermediate == 128u && LmIsAligned16(b->gate_up_bf16) && LmIsAligned16(b->intermediate_bf16) )
	{ if ( Glm52Skl2_glm52_silu_mul_packed128_256((rows + 15u) / 16u, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, rows) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH); }
	else if ( NormSkl2_lm_silu_mul_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, b->shared_intermediate, 0u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
	return GlmLinearC(c, b->intermediate_bf16, b->weights->shared_down, b->shared_out_bf16, rows, b->shared_intermediate, c->hidden, c->hidden, 0u, sms, b->row_exact, stream, b->single_sequence_rows);
}

static inline int32_t GlmMoeExpertsC(const GlmBuffers *b, uint32_t rows, uint32_t packed, uint32_t sms, SparkGpuStream stream)
{
	const GlmConfig *c = b->cfg;
	const uint32_t fin_gx = (c->hidden / LM_MOE_FINALIZE_ADD_ELEMENTS + 127u) / 128u;
	if ( GlmMoeFusedReady(b, rows) )
	{
		const bool fp8 = c->expert_codec == SPARK_WEIGHT_CODEC_FP8_E4M3, nv4 = c->expert_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1;
		const uint32_t lb = c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 2u;
		LmWeightPrefetchNote(stream, b->weights->shared_gate_up.weight, (uint64_t)b->shared_gate_up_rows * c->hidden * lb); LmWeightPrefetchNote(stream, b->weights->shared_down.weight, (uint64_t)c->hidden * b->shared_intermediate * lb);
		if ( rows == 1u )
		{
			const uint32_t w1b = c->top_k * (b->expert_intermediate / LM_SKINNY_SPLIT_WARPS) + b->shared_intermediate / 2u;
			const SparkGpuError e1 = fp8 ? Glm52Skl2_glm52_moe_b1_w1_act_fp8(w1b, 1u, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->weights->shared_gate_up.weight, b->weights->shared_gate_up.scale, b->normed_bf16, b->route_expert, b->intermediate_bf16, b->gate_up_bf16, b->expert_intermediate, c->hidden)
				: (nv4 ? Glm52Skl2_glm52_moe_b1_w1_act_nvfp4(w1b, 1u, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->weights->shared_gate_up.weight, b->normed_bf16, b->route_expert, b->intermediate_bf16, b->gate_up_bf16, b->expert_intermediate, c->hidden, c->experts)
				: Glm52Skl2_glm52_moe_b1_w1_act_bf16(w1b, 1u, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->weights->shared_gate_up.weight, b->normed_bf16, b->route_expert, b->intermediate_bf16, b->gate_up_bf16, b->expert_intermediate, c->hidden));
			const SparkGpuError e2 = fp8 ? Glm52Skl2_glm52_moe_b1_w2_finalize_fp8(c->hidden / 32u, 1u, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->weights->shared_down.weight, b->weights->shared_down.scale, b->intermediate_bf16, b->gate_up_bf16, b->route_expert, b->route_weight, b->hidden_bf16, c->hidden)
				: (nv4 ? Glm52Skl2_glm52_moe_b1_w2_finalize_nvfp4(c->hidden / 64u, 1u, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->weights->shared_down.weight, b->intermediate_bf16, b->gate_up_bf16, b->route_expert, b->route_weight, b->hidden_bf16, c->hidden, c->experts)
				: Glm52Skl2_glm52_moe_b1_w2_finalize_bf16(c->hidden / 16u, 1u, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->weights->shared_down.weight, b->intermediate_bf16, b->gate_up_bf16, b->route_expert, b->route_weight, b->hidden_bf16, c->hidden));
			if ( e1 != SPARK_GPU_SUCCESS || e2 != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			return LM_LAUNCH_OK;
		}
		const SparkGpuError e1 = fp8 ? Glm52Skl2_glm52_moe_exact_w1_act_fp8(b->expert_intermediate / 4u, c->experts, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->route_source_token, b->intermediate_bf16, c->hidden)
			: (nv4 ? Glm52Skl2_glm52_moe_exact_w1_act_nvfp4(b->expert_intermediate / 4u, c->experts, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->route_source_token, b->intermediate_bf16, c->hidden, c->experts)
			: Glm52Skl2_glm52_moe_exact_w1_act_bf16(b->expert_intermediate / 4u, c->experts, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->route_source_token, b->intermediate_bf16, c->hidden));
		const SparkGpuError e2 = fp8 ? Glm52Skl2_glm52_shared_w1_act_tile_fp8_r4(b->shared_intermediate / 2u, (rows + 3u) / 4u, 1u, 0u, 1u, stream, b->weights->shared_gate_up.weight, b->weights->shared_gate_up.scale, b->normed_bf16, b->gate_up_bf16, rows, c->hidden)
			: Glm52Skl2_glm52_shared_w1_act_tile_bf16_r4(b->shared_intermediate / 2u, (rows + 3u) / 4u, 1u, 0u, 1u, stream, b->weights->shared_gate_up.weight, b->normed_bf16, b->gate_up_bf16, rows, c->hidden);
		const SparkGpuError e3 = fp8 ? Glm52Skl2_glm52_moe_small_w2_finalize_fp8(c->hidden / 32u, rows, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->weights->shared_down.weight, b->weights->shared_down.scale, b->intermediate_bf16, b->gate_up_bf16, b->route_expert, b->route_packed_row, b->route_weight, b->hidden_bf16, c->hidden)
			: (nv4 ? Glm52Skl2_glm52_moe_small_w2_finalize_nvfp4(c->hidden / 64u, rows, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->weights->shared_down.weight, b->intermediate_bf16, b->gate_up_bf16, b->route_expert, b->route_packed_row, b->route_weight, b->hidden_bf16, c->hidden, c->experts)
			: Glm52Skl2_glm52_moe_small_w2_finalize_bf16(c->hidden / 16u, rows, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->weights->shared_down.weight, b->intermediate_bf16, b->gate_up_bf16, b->route_expert, b->route_packed_row, b->route_weight, b->hidden_bf16, c->hidden));
		if ( e1 != SPARK_GPU_SUCCESS || e2 != SPARK_GPU_SUCCESS || e3 != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		return LM_LAUNCH_OK;
	}
	int32_t st = LM_LAUNCH_OK;
	if ( (c->expert_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 || c->expert_codec == SPARK_WEIGHT_CODEC_BF16 || c->expert_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1) && c->hidden % 128u == 0u && (rows > 1u || b->single_sequence_rows || c->expert_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1) && b->expert_intermediate == 128u &&
		b->expert_w1_weight && (!GlmExpertScaledC(c) || b->expert_w1_scale) && b->expert_w2_weight && (!GlmExpertScaledC(c) || b->expert_w2_scale) && (c->expert_codec == SPARK_WEIGHT_CODEC_BF16 ? (LmIsAligned32(b->expert_w1_weight) && LmIsAligned32(b->normed_bf16)) : (LmIsAligned16(b->expert_w1_weight) && LmIsAligned16(b->normed_bf16))) && LmIsAligned16(b->expert_w2_weight) && LmIsAligned16(b->intermediate_bf16) && LmIsAligned16(b->expert_out_bf16) )
	{
		const uint32_t fp8 = c->expert_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u, nv4 = c->expert_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 ? 1u : 0u;
		const uint32_t w2m = !b->row_exact && (b->single_sequence_rows || rows >= GLM_STREAM_EXPERT_W2_ROWS) ? 1u : 0u;
		const uint32_t w2s = w2m && (uint64_t)packed * c->hidden * 2u > 16u * 1024u * 1024u ? 1u : 0u;
		if ( w2s && (st = GlmMoeSharedProjectC(b, rows, sms, stream)) != LM_LAUNCH_OK ) return st;
		if ( !b->row_exact && (b->single_sequence_rows || rows >= GlmStreamExpertW1RowsC(c)) )
		{
			if ( (st = GlmMoeMmaW1ActLaunchC(b, packed, sms, stream)) == LM_LAUNCH_ERR_SHAPE )
			{
				st = GlmExpertsProjectC(b, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->gate_up_bf16, rows, packed, 0u, c->hidden, b->expert_w1_rows, sms, stream);
				if ( st == LM_LAUNCH_OK && Glm52Skl2_glm52_silu_mul_packed128_256((packed + 15u) / 16u, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, packed) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			}
		}
		else st = (fp8 ? Glm52Skl2_glm52_moe_exact_w1_act_fp8(b->expert_intermediate / 4u, c->experts, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->route_source_token, b->intermediate_bf16, c->hidden)
			: (nv4 ? Glm52Skl2_glm52_moe_exact_w1_act_nvfp4(b->expert_intermediate / 4u, c->experts, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->route_source_token, b->intermediate_bf16, c->hidden, c->experts)
			: Glm52Skl2_glm52_moe_exact_w1_act_bf16(b->expert_intermediate / 4u, c->experts, 1u, 0u, 1u, stream, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->group_row_offset, b->route_source_token, b->intermediate_bf16, c->hidden))) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		if ( st != LM_LAUNCH_OK ) return st;
		if ( w2s )
		{
			const uint32_t tnt = c->hidden / 128u, mean = (packed + c->experts - 1u) / c->experts, tm = mean >= 22u ? 64u : (mean >= 10u ? 32u : 16u);
			uint32_t snt = (uint32_t)((12u * 1024u * 1024u) / ((uint64_t)packed * 256u)), prev = 0u;
			if ( snt < 1u ) snt = 1u;
			if ( snt > tnt ) snt = tnt;
			for ( uint32_t ct = 0u; ct < tnt; ct += snt )
			{
				const uint32_t cur = tnt - ct < snt ? tnt - ct : snt;
				if ( cur != prev ) { if ( Glm52Skl2_glm52_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream, b->group_row_offset, b->group_tile_prefix_w2, CudaStageTileShift(tm), cur, c->experts) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH); prev = cur; }
				if ( (st = GlmMoeMmaW2LaunchSliceC(b, sms, tm, ct, cur, 0u, stream)) != LM_LAUNCH_OK ) return st;
				if ( Glm52Skl2_glm52_moe_finalize_add_slice_128((rows + 3u) / 4u, 1u, 1u, 0u, 1u, stream, b->expert_out_bf16, b->route_packed_row, b->route_weight, b->shared_out_bf16, b->hidden_bf16, rows, ct * 128u, cur * 128u, c->hidden) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			}
			return LM_LAUNCH_OK;
		}
		if ( w2m )
		{
			const uint32_t tnt = c->hidden / 128u, mean = (packed + c->experts - 1u) / c->experts, tm = mean >= 22u ? 64u : (mean >= 10u ? 32u : 16u);
			if ( Glm52Skl2_glm52_build_tile_prefix_32(1u, 1u, 1u, 0u, 1u, stream, b->group_row_offset, b->group_tile_prefix_w2, CudaStageTileShift(tm), tnt, c->experts) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
			st = GlmMoeMmaW2LaunchSliceC(b, sms, tm, 0u, tnt, 1u, stream);
		}
		else st = (fp8 ? Glm52Skl2_glm52_moe_exact_w2_fp8(c->hidden / 64u, c->experts, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->expert_out_bf16, c->hidden)
			: (nv4 ? Glm52Skl2_glm52_moe_exact_w2_nvfp4(c->hidden / 128u, c->experts, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->expert_out_bf16, c->hidden, c->experts)
			: Glm52Skl2_glm52_moe_exact_w2_bf16(c->hidden / 32u, c->experts, 1u, 0u, 1u, stream, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->group_row_offset, b->expert_out_bf16, c->hidden))) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		if ( st == LM_LAUNCH_OK && (c->linear_codec == SPARK_WEIGHT_CODEC_BF16 || c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3) && c->hidden % 128u == 0u && c->hidden / 16u >= LM_SKINNY_SPLIT_WARPS * LM_WARP_LANES && c->top_k == 8u && b->shared_intermediate == 128u && b->weights->shared_gate_up.weight && b->weights->shared_down.weight && (!GlmLinearScaledC(c) || (b->weights->shared_gate_up.scale && b->weights->shared_down.scale)) && (c->linear_codec == SPARK_WEIGHT_CODEC_BF16 ? (LmIsAligned32(b->weights->shared_gate_up.weight) && LmIsAligned32(b->normed_bf16)) : (LmIsAligned16(b->weights->shared_gate_up.weight) && LmIsAligned16(b->normed_bf16))) && LmIsAligned16(b->weights->shared_down.weight) && (!b->single_sequence_rows && (rows <= (c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 64u : 16u) || b->row_exact) ? 1u : (c->linear_codec == SPARK_WEIGHT_CODEC_BF16 && (b->single_sequence_rows || (!b->row_exact && rows > 16u)) ? 1u : 0u)) )
		{
			LmWeightPrefetchNote(stream, b->weights->shared_gate_up.weight, (uint64_t)b->shared_gate_up_rows * c->hidden * (c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 2u)); LmWeightPrefetchNote(stream, b->weights->shared_down.weight, (uint64_t)c->hidden * b->shared_intermediate * (c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 2u));
			if ( !b->single_sequence_rows && (rows <= (c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 64u : 16u) || b->row_exact) ) { if ( (c->linear_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ? (Glm52Skl2_glm52_shared_w1_act_tile_fp8_r4(b->shared_intermediate / 2u, (rows + 3u) / 4u, 1u, 0u, 1u, stream, b->weights->shared_gate_up.weight, b->weights->shared_gate_up.scale, b->normed_bf16, b->intermediate_bf16, rows, c->hidden) != SPARK_GPU_SUCCESS || Glm52Skl2_glm52_shared_down_finalize_fp8_r8(c->hidden / 32u, (rows + 7u) / 8u, 1u, 0u, 1u, stream, b->weights->shared_down.weight, b->weights->shared_down.scale, b->intermediate_bf16, b->expert_out_bf16, b->route_packed_row, b->route_weight, b->hidden_bf16, rows, c->hidden) != SPARK_GPU_SUCCESS) : (Glm52Skl2_glm52_shared_w1_act_tile_bf16_r8(b->shared_intermediate / 2u, (rows + 7u) / 8u, 1u, 0u, 1u, stream, b->weights->shared_gate_up.weight, b->normed_bf16, b->intermediate_bf16, rows, c->hidden) != SPARK_GPU_SUCCESS || Glm52Skl2_glm52_shared_down_finalize_exact_r8(c->hidden / 16u, (rows + 7u) / 8u, 1u, 0u, 1u, stream, b->weights->shared_down.weight, b->intermediate_bf16, b->expert_out_bf16, b->route_packed_row, b->route_weight, b->hidden_bf16, rows, c->hidden) != SPARK_GPU_SUCCESS)) ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH); return LM_LAUNCH_OK; }
			const uint32_t tm = rows >= 512u ? 32u : 16u, sh = 3u * (tm * 128u + 16384u); if ( (tm == 32u ? Glm52Skl2_glm52_shared_mma_w1_act_m32(2u, (rows + tm - 1u) / tm, 1u, sh, 1u, stream, b->weights->shared_gate_up.weight, b->normed_bf16, b->intermediate_bf16, rows, c->hidden) : Glm52Skl2_glm52_shared_mma_w1_act_m16(2u, (rows + tm - 1u) / tm, 1u, sh, 1u, stream, b->weights->shared_gate_up.weight, b->normed_bf16, b->intermediate_bf16, rows, c->hidden)) != SPARK_GPU_SUCCESS || (rows <= 32u ? Glm52Skl2_g5n_shared_down_finalize_add_mma_m32(c->hidden / 128u, (rows + 31u) / 32u, 1u, 2u * (32u * 128u + 16384u), 1u, stream, b->weights->shared_down.weight, b->intermediate_bf16, b->expert_out_bf16, b->route_packed_row, b->route_weight, b->hidden_bf16, rows, 0u, c->hidden) : Glm52Skl2_g5n_shared_down_finalize_add_mma_m64(c->hidden / 128u, (rows + 63u) / 64u, 1u, 2u * (64u * 128u + 16384u), 1u, stream, b->weights->shared_down.weight, b->intermediate_bf16, b->expert_out_bf16, b->route_packed_row, b->route_weight, b->hidden_bf16, rows, 0u, c->hidden)) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH); return LM_LAUNCH_OK;
		}
		if ( st == LM_LAUNCH_OK ) st = GlmMoeSharedProjectC(b, rows, sms, stream);
	}
	else
	{
		st = GlmMoeSharedProjectC(b, rows, sms, stream);
		if ( st == LM_LAUNCH_OK ) st = GlmExpertsProjectC(b, b->expert_w1_weight, b->expert_w1_scale, b->normed_bf16, b->gate_up_bf16, rows, packed, 0u, c->hidden, b->expert_w1_rows, sms, stream);
		if ( st != LM_LAUNCH_OK ) return st;
		if ( b->expert_intermediate == 128u && LmIsAligned16(b->gate_up_bf16) && LmIsAligned16(b->intermediate_bf16) )
		{ if ( Glm52Skl2_glm52_silu_mul_packed128_256((packed + 15u) / 16u, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, packed) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH); }
		else if ( NormSkl2_lm_silu_mul_pdl_bf16x8(packed, 1u, 1u, 0u, 1u, stream, b->gate_up_bf16, b->intermediate_bf16, b->expert_intermediate, 0u) != SPARK_GPU_SUCCESS ) SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		st = GlmExpertsProjectC(b, b->expert_w2_weight, b->expert_w2_scale, b->intermediate_bf16, b->expert_out_bf16, rows, packed, 1u, b->expert_intermediate, c->hidden, sms, stream);
	}
	if ( st != LM_LAUNCH_OK ) return st;
	return Glm52Skl2_glm52_moe_finalize_add_128(fin_gx, rows, 1u, 0u, 1u, stream, b->expert_out_bf16, b->route_packed_row, b->route_weight, b->shared_out_bf16, b->hidden_bf16, rows, c->hidden) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline void GlmScatterSizes(const GlmState *s, uint32_t rows, uint32_t *qu, uint32_t *iu, uint32_t *pu, uint64_t *co)
{
	const GlmConfig *c = s->cfg;
	const uint64_t q = (uint64_t)rows * s->heads * GlmSlot(c) * 2u;
	*co = q; *qu = GlmUnitsC(c, q); *iu = GlmUnitsC(c, q + (uint64_t)rows * c->selected * GLM_CANDIDATE_BYTES); *pu = GlmUnitsC(c, (uint64_t)rows * s->heads * (c->latent + 2u) * 4u);
}

static inline SparkKvShardSectionLayout GlmGatherLayout(const GlmState *s, uint32_t ob)
{
	const GlmConfig *c = s->cfg;
	const uint32_t al = GlmSlotAlign(c);
	return SparkKvShardSectionLayoutBuild(SparkKvShardGatherKeys(s->shard, ob), GlmSlotBytes(c), GlmUnitBytes(c), al, s->base.max_rows / al * al);
}

static inline uint32_t GlmSelectionRegime(void *ctx, uint32_t row) { const GlmRegime *r = (const GlmRegime *)ctx; return r->positions[row] + 1u > r->selected ? 1u : 0u; }

static inline uint32_t GlmOldBound(const uint32_t *pos, uint32_t rows)
{ uint32_t first = pos[0], end = pos[0] + 1u, contig = 1u; for ( uint32_t r = 1u; r < rows; ++r ) { if ( pos[r] < pos[r - 1u] ) return UINT32_MAX; contig &= pos[r] - pos[r - 1u] <= 1u; end = pos[r] + 1u; } return contig ? first : end; }

static inline uint64_t GlmPlan(void *model, uint8_t *base, uint32_t lane)
{
	GlmState *s = (GlmState *)model;
	const GlmConfig *c = s->cfg;
	const uint64_t rows = s->base.max_rows, packed = rows * c->top_k, deg = s->base.tp_degree, share = (rows + deg - 1u) / deg, hidden = share * deg * c->hidden * 2u;
	const uint64_t width = GlmProjectionSliceWidthC(c, s->base.tp_degree), heads = s->heads, eo_b = packed * c->hidden * 2u;
	const uint64_t coop_min = (uint64_t)((c->heads + LM_LATENT_SHARD_QUERIES - 1u) / LM_LATENT_SHARD_QUERIES) * LM_LATENT_SHARD_COOP_MAX_SPLITS * LM_LATENT_SHARD_QUERIES * LM_LATENT_SHARD_RECORD_FLOATS(c->latent) * 4u;
	(void)lane;
	const CudaStageSlice plan[] = {
		{ (void **)&s->hidden, hidden }, { (void **)&s->residual, hidden }, { (void **)&s->normed, hidden },
		{ (void **)&s->row_share, share * c->hidden * 2u }, { (void **)&s->row_normed, share * c->hidden * 2u },
		{ (void **)&s->q_compressed, rows * c->query_a * 2u }, { (void **)&s->q_input, c->query_concat ? rows * GlmQueryInput(c) * 2u : 0u },
		{ (void **)&s->q, rows * heads * GlmQueryHead(c) * 2u }, { (void **)&s->query_latent, rows * heads * c->latent * 2u }, { (void **)&s->query_rope, rows * heads * c->rope * 2u },
		{ (void **)&s->index_query, rows * GlmIndexQuery(c) * 2u }, { (void **)&s->index_key, rows * c->index_dim * 2u },
		{ (void **)&s->index_head, rows * c->index_heads * 4u }, { (void **)&s->kv_slot, rows * GlmSlot(c) * 2u },
		{ (void **)&s->attention_latent, rows * heads * c->latent * 2u }, { (void **)&s->attention_value, rows * heads * c->value * 2u },
		{ (void **)&s->attention_out, hidden }, { (void **)&s->projection_local, rows * width * 2u }, { (void **)&s->projection_gather, deg * rows * width * 2u },
		{ (void **)&s->gate_up, rows * (2u * GlmMlpScratchInter(c) / deg) * 2u }, { (void **)&s->intermediate, rows * (GlmMlpScratchInter(c) / deg) * 2u },
		{ (void **)&s->expert_out, eo_b > coop_min ? eo_b : coop_min }, { (void **)&s->shared_out, hidden },
		{ (void **)&s->router_logits, rows * c->experts * 4u }, { (void **)&s->selection_scores, (uint64_t)s->selection_rows * s->max_positions * 4u },
		{ (void **)&s->gate_bottleneck, rows * c->norm_gate_rank * 4u }, { (void **)&s->selected, rows * c->selected * 4u },
		{ (void **)&s->topk_values, s->topk_entries * 4u }, { (void **)&s->topk_positions, s->topk_entries * 4u },
		{ (void **)&s->route_expert, packed * 4u }, { (void **)&s->route_weight, packed * 4u }, { (void **)&s->route_source, packed * 4u }, { (void **)&s->route_packed, packed * 4u },
		{ (void **)&s->group_offset, (c->experts + 1u) * 4u }, { (void **)&s->tile_prefix_w1, (c->experts + 1u) * 4u }, { (void **)&s->tile_prefix_w2, (c->experts + 1u) * 4u },
		{ (void **)&s->positions, rows * 4u }, { (void **)&s->wave_slots, rows * 4u }, { (void **)&s->order, rows * 4u },
		{ (void **)&s->padded_positions, (uint64_t)s->select_rows_max * 4u }, { (void **)&s->padded_slots, (uint64_t)s->select_rows_max * 4u },
		{ (void **)&s->context_lengths, (uint64_t)s->base.slots * 4u }, { (void **)&s->block_table, (uint64_t)GLM_PREFILL_TABLE_BLOCKS(s->base.max_rows) * 4u },
		{ (void **)&s->union_positions, s->union_entries * 4u }, { (void **)&s->union_masks, s->union_entries },
		{ (void **)&s->union_counts, s->union_entries ? (uint64_t)GLM_PREFILL_TABLE_BLOCKS(s->base.max_rows) * 4u : 0u },
		{ (void **)&s->shard_send, (uint64_t)s->indexing_units_max * GlmUnitBytes(c) }, { (void **)&s->shard_received, deg * s->indexing_units_max * GlmUnitBytes(c) },
		{ (void **)&s->shard_partials, deg * s->partial_units_max * GlmUnitBytes(c) }, { (void **)&s->shard_partials_received, deg * s->partial_units_max * GlmUnitBytes(c) },
		{ (void **)&s->shard_split_done, (uint64_t)s->scatter_rows * ((c->heads + LM_LATENT_SHARD_QUERIES - 1u) / LM_LATENT_SHARD_QUERIES) * 4u },
		{ (void **)&s->index_bitmaps, (uint64_t)s->scatter_rows * 2u * LmIndexSelectBitmapWords(s->max_positions) * 4u },
		{ (void **)&s->latent_pack, s->latent_bytes }, { (void **)&s->latent_pool, deg * s->latent_bytes + rows * GlmSlotBytes(c) },
		{ (void **)&s->latent_remap, (uint64_t)s->max_positions * 4u }, { (void **)&s->select_local, (uint64_t)s->select_rows_max * c->selected * 4u },
		{ (void **)&s->select_candidates, (uint64_t)s->select_rows_max * c->selected * 8u }, { (void **)&s->select_received, (uint64_t)s->select_rows_max * c->selected * 8u },
		{ (void **)&s->select_merged, (uint64_t)s->select_rows_max / deg * c->selected * 4u }, { (void **)&s->rows_zero, rows * 4u },
		{ (void **)&s->plan, ((uint64_t)GLM_PLAN_ARRAYS * s->base.slots + GLM_PLAN_WORDS) * 4u }, { (void **)&s->digest, GLM_DIGEST_WORDS * sizeof(unsigned long long) },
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
	if ( !s->latent_max.chunks ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->latent_bytes = (uint64_t)s->latent_max.chunks * s->latent_max.chunk_bytes;
	s->tail_slot = s->base.tp_degree * s->latent_bytes / s->latent_max.slot_bytes;
	s->select_rows_max = (s->base.max_rows + s->base.tp_degree - 1u) / s->base.tp_degree * s->base.tp_degree;
	const uint64_t min_coop = (uint64_t)((c->heads + LM_LATENT_SHARD_QUERIES - 1u) / LM_LATENT_SHARD_QUERIES) * LM_LATENT_SHARD_COOP_MAX_SPLITS * LM_LATENT_SHARD_QUERIES * LM_LATENT_SHARD_RECORD_FLOATS(c->latent) * 4u;
	const uint64_t eo_b = (uint64_t)s->base.max_rows * c->top_k * c->hidden * 2u;
	s->shard_coop_floats = (eo_b > min_coop ? eo_b : min_coop) / 4u;
	s->shard_split_done_count = s->scatter_rows * ((c->heads + LM_LATENT_SHARD_QUERIES - 1u) / LM_LATENT_SHARD_QUERIES);
	s->base.arena_bytes = GlmPlan(s, 0, 0u);
	return SPARK_STATUS_OK;
}

static inline uint32_t GlmContractBytes(const char *t, uint8_t d[SPARK_GLM52_STAGEPACK_SHA256_BYTES])
{
	if ( strlen(t) != 2u * SPARK_GLM52_STAGEPACK_SHA256_BYTES ) return 0u;
	for ( uint32_t i = 0u; i < SPARK_GLM52_STAGEPACK_SHA256_BYTES; ++i )
	{
		uint32_t v = 0u;
		for ( uint32_t n = 0u; n < 2u; ++n )
		{
			const char ch = t[2u * i + n];
			const uint32_t x = ch >= '0' && ch <= '9' ? (uint32_t)(ch - '0') : (ch >= 'a' && ch <= 'f' ? (uint32_t)(ch - 'a' + 10) : 16u);
			if ( x > 15u ) return 0u;
			v = v * 16u + x;
		}
		d[i] = (uint8_t)v;
	}
	return 1u;
}

static inline uint32_t GlmBytesZero(const uint8_t *b, uint32_t n) { for ( uint32_t i = 0u; i < n; ++i ) if ( b[i] ) return 0u; return 1u; }
static inline uint32_t GlmRangesOverlap(uint64_t a, uint64_t ab, uint64_t b, uint64_t bb) { return ab && bb && a < b + bb && b < a + ab ? 1u : 0u; }
static inline SparkStatus GlmPackFail(const char *tag, const char *path, const char *reason) { fprintf(stderr, "%s: pack %s refused: %s\n", tag, path, reason); SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR); }

static inline SparkStatus GlmPackRead(GlmState *s, const char *path)
{
	const GlmConfig *c = s->cfg;
	SparkGlm52StagePackHeader *h = &s->header;
	uint8_t contract[SPARK_GLM52_STAGEPACK_SHA256_BYTES];
	uint64_t layer_seen[GLM_MAX_LAYERS], global_seen = 0u;
	FILE *file = fopen(path, "rb");
	long end;
	if ( !file ) return GlmPackFail(c->tag, path, "cannot open");
	memset(layer_seen, 0, sizeof(layer_seen));
	if ( fread(h, 1u, sizeof(*h), file) != sizeof(*h) || fseek(file, 0, SEEK_END) != 0 || (end = ftell(file)) <= 0 ) { fclose(file); return GlmPackFail(c->tag, path, "header unreadable"); }
	s->file_bytes = (uint64_t)end;
	if ( h->magic != SPARK_GLM52_STAGEPACK_MAGIC || h->format_version != SPARK_GLM52_STAGEPACK_FORMAT_VERSION || h->header_bytes != SPARK_GLM52_STAGEPACK_HEADER_BYTES || h->directory_entry_bytes != SPARK_GLM52_STAGEPACK_ENTRY_BYTES || h->codec_abi_version != SPARK_WEIGHT_CODEC_ABI_VERSION )
	{ fclose(file); return GlmPackFail(c->tag, path, "not version 3 glm52 stage pack"); }
	if ( (h->flags & ~SPARK_GLM52_STAGEPACK_KNOWN_FLAGS) != 0u || (h->flags & SPARK_GLM52_STAGEPACK_FLAG_MTP) != 0u ) { fclose(file); return GlmPackFail(c->tag, path, "MTP or unknown flags"); }
	if ( SparkGlm52StagePackHeaderTpDegree(h) != s->base.tp_degree || SparkGlm52StagePackHeaderTpRank(h) != s->base.tp_rank || !h->tensor_count || h->tensor_count > GLM_MAX_TENSORS || h->stage_count != 1u || h->stage_index || h->first_layer_index || h->layer_count != c->layers || h->total_layer_count != c->layers || h->hidden_dimension != c->hidden || h->vocab_count != c->vocab || h->routed_expert_count != c->experts )
	{ fclose(file); SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH); }
	if ( h->linear_weight_codec != c->linear_codec || h->expert_weight_codec != c->expert_codec || h->kv_cache_codec != SPARK_WEIGHT_CODEC_BF16 ) { fclose(file); return GlmPackFail(c->tag, path, "codec mismatch"); }
	if ( !GlmContractBytes(c->contract, contract) || memcmp(h->contract_sha256, contract, sizeof(contract)) != 0 || h->model_revision[SPARK_GLM52_STAGEPACK_MODEL_REVISION_BYTES - 1u] != '\0' || strcmp(h->model_revision, c->revision) != 0 || GlmBytesZero(h->source_config_sha256, sizeof(h->source_config_sha256)) || GlmBytesZero(h->pack_recipe_sha256, sizeof(h->pack_recipe_sha256)) )
	{ fclose(file); return GlmPackFail(c->tag, path, "contract or revision mismatch"); }
	const uint64_t dir_end = h->directory_offset + (uint64_t)h->tensor_count * h->directory_entry_bytes;
	if ( h->file_bytes != s->file_bytes || h->directory_offset < h->header_bytes || h->directory_offset % SPARK_GLM52_STAGEPACK_ALIGNMENT_BYTES != 0u || dir_end > s->file_bytes || fseek(file, (long)h->directory_offset, SEEK_SET) != 0 || fread(s->entries, h->directory_entry_bytes, h->tensor_count, file) != h->tensor_count )
	{ fclose(file); return GlmPackFail(c->tag, path, "directory out of bounds"); }
	fclose(file);
	s->entry_count = h->tensor_count;
	const SparkGlm52StagePackGeometry *pg = c->pack_geometry();
	for ( uint32_t i = 0u; i < s->entry_count; ++i )
	{
		const SparkGlm52StagePackEntry *e = &s->entries[i];
		SparkGlm52StagePackTensorShape sh;
		if ( SparkGlm52StagePackExpectedShapeFor(pg, e->tensor_kind, e->layer_index, c->linear_codec, c->expert_codec, s->base.tp_degree, &sh) < 0 || e->payload_type != sh.payload_type || e->weight_codec != sh.weight_codec || e->scale_encoding != sh.scale_encoding || e->group_count != sh.group_count || e->rows != sh.rows || e->columns != sh.columns )
			return GlmPackFail(c->tag, path, "unexpected tensor shape");
		const uint64_t pay = SparkGlm52StagePackExpectedPayloadBytes(&sh), sc = SparkGlm52StagePackExpectedScaleBytes(&sh);
		if ( !pay || e->payload_bytes != pay || e->scale_bytes != sc || e->payload_offset % SPARK_GLM52_STAGEPACK_ALIGNMENT_BYTES != 0u || e->payload_offset < dir_end || e->payload_offset > s->file_bytes || e->payload_bytes > s->file_bytes - e->payload_offset || (!sc && e->scale_offset) || (sc && (e->scale_offset % SPARK_GLM52_STAGEPACK_ALIGNMENT_BYTES != 0u || e->scale_offset < dir_end || e->scale_offset > s->file_bytes || e->scale_bytes > s->file_bytes - e->scale_offset)) )
			return GlmPackFail(c->tag, path, "bad tensor offsets");
		const uint64_t bit = UINT64_C(1) << e->tensor_kind;
		uint64_t *seen = e->layer_index == SPARK_GLM52_STAGEPACK_GLOBAL_LAYER ? &global_seen : &layer_seen[e->layer_index];
		if ( *seen & bit ) return GlmPackFail(c->tag, path, e->layer_index == SPARK_GLM52_STAGEPACK_GLOBAL_LAYER ? "duplicate global" : "duplicate layer tensor");
		*seen |= bit;
		for ( uint32_t j = 0u; j < i; ++j )
		{
			const SparkGlm52StagePackEntry *r = &s->entries[j];
			if ( GlmRangesOverlap(e->payload_offset, e->payload_bytes, r->payload_offset, r->payload_bytes) || GlmRangesOverlap(e->payload_offset, e->payload_bytes, r->scale_offset, r->scale_bytes) || GlmRangesOverlap(e->scale_offset, e->scale_bytes, r->payload_offset, r->payload_bytes) || GlmRangesOverlap(e->scale_offset, e->scale_bytes, r->scale_offset, r->scale_bytes) )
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
	for ( uint32_t i = 0u; i < s->entry_count; ++i ) if ( s->entries[i].tensor_kind == kind && s->entries[i].layer_index == layer ) return &s->entries[i];
	return 0;
}

static inline void GlmRelease(void *m)
{
	GlmState *s = (GlmState *)m;
	if ( s->rope_table ) (void)SparkGpuFree(s->rope_table);
	if ( s->host_staging ) (void)SparkGpuFreeHost(s->host_staging);
}

static inline SparkStatus GlmArrange(void *m)
{
	GlmState *s = (GlmState *)m;
	const GlmConfig *c = s->cfg;
	uint32_t ord = 0u;
	for ( uint32_t l = 0u; l < c->layers; ++l ) s->layers[l].index_ordinal = c->full_indexer(l) ? ord++ : UINT32_MAX;
	if ( ord != c->index_layers || !s->final_norm ) { fprintf(stderr, "%s: %u indexer layers bound, need %u\n", c->tag, ord, c->index_layers); SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH); }
	return SPARK_STATUS_OK;
}

static inline SparkStatus GlmUpload(void *m)
{
	GlmState *s = (GlmState *)m;
	const GlmConfig *c = s->cfg;
	if ( SparkGpuHostAlloc((void **)&s->host_staging, 3u * (uint64_t)s->base.max_rows * sizeof(uint32_t) + 64u, SPARK_GPU_HOST_ALLOC_PORTABLE) != SPARK_GPU_SUCCESS ) { s->host_staging = 0; SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	s->host_order = s->host_staging; s->host_positions = s->host_staging + s->base.max_rows; s->host_slots = s->host_positions + s->base.max_rows;
	if ( GlmRopeTable(c) )
	{
		float freqs[128];
		const size_t bytes = (size_t)(c->rope / 2u) * sizeof(float);
		SparkRopeYarnRampTable(freqs, c->rope, c->rope_theta, c->rope_factor, c->rope_beta_fast, c->rope_beta_slow, c->rope_original_positions);
		if ( SparkGpuMalloc((void **)&s->rope_table, bytes) != SPARK_GPU_SUCCESS || SparkGpuMemcpy(s->rope_table, freqs, bytes, SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ( s->shard_split_done && s->shard_split_done_count && SparkGpuMemset(s->shard_split_done, 0, (size_t)s->shard_split_done_count * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	fprintf(stderr, "%s rank=%u arena_bytes=%llu rows=%u slots=%u positions=%u scatter_units=%u/%u/%u gather_latent=%u x %u units select_rows=%u\n",
		c->tag, s->base.tp_rank, (unsigned long long)s->base.arena_bytes, s->base.max_rows, s->base.slots, s->max_positions, s->query_units_max, s->indexing_units_max, s->partial_units_max, s->latent_max.chunks, s->latent_max.chunk_units, s->select_rows_max);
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

static inline SparkStatus GlmOpenWith(const GlmConfig *c, const SparkStageRunnerModelOpen *req, void **model_out, SparkStageRunnerModelGeometry *g)
{
	const SparkStageRunnerConfiguration *cf = req ? req->configuration : 0;
	if ( !cf || !req->services || !model_out || !g || cf->stage_count != 1u || cf->tp_degree != c->tp_degree || !cf->max_input_row_count || cf->max_input_row_count % c->tp_degree != 0u || !cf->state_budget_bytes || !cf->kv_pages_per_sequence )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	GlmState *s = (GlmState *)calloc(1u, sizeof(*s));
	if ( !s ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	GlmInitSpec(s, c);
	s->base.services = req->services; s->base.tp_degree = cf->tp_degree; s->base.tp_rank = cf->tp_rank; s->base.max_rows = cf->max_input_row_count;
	s->base.slots = cf->resident_sequence_capacity > cf->max_active_sequence_count ? cf->resident_sequence_capacity : cf->max_active_sequence_count;
	for ( uint32_t l = 0u; l < c->layers; ++l ) s->tap_output[l] = -1;
	s->heads = c->heads / s->base.tp_degree; s->scatter_rows = s->base.max_rows < GLM_SCATTER_ROWS ? s->base.max_rows : GLM_SCATTER_ROWS;
	s->max_positions = cf->kv_pages_per_sequence * GLM_PAGE_SLOTS;
	s->shard.degree = s->base.tp_degree; s->shard.rank = s->base.tp_rank; s->shard.grain = 1u;
	const uint32_t w1s = GlmStreamExpertW1RowsC(c), below = s->base.max_rows < w1s ? s->base.max_rows : w1s - 1u;
	if ( (uint64_t)cf->kv_pages_per_sequence * GLM_PAGE_SLOTS > c->max_positions || s->heads != GLM_PREFILL_HEADS || !SparkKvShardValid(s->shard, GLM_PAGE_SLOTS) || (uint64_t)below * c->top_k > (uint64_t)LM_SKINNY_GROUPED_MAX_MEAN_ROWS * c->experts )
	{ free(s); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	SparkStatus st = GlmPackRead(s, cf->rank_pack_path);
	if ( st == SPARK_STATUS_OK ) st = GlmSize(s);
	if ( st == SPARK_STATUS_OK && s->base.arena_bytes > cf->state_budget_bytes ) st = SPARK_STATUS_CAPACITY_EXCEEDED;
	if ( st != SPARK_STATUS_OK ) { free(s); return st; }
	memset(g, 0, sizeof(*g));
	const SparkGlm52StagePackEntry *em = GlmFindEntry(s, SPARK_GLM52_STAGEPACK_TENSOR_EMBEDDING, SPARK_GLM52_STAGEPACK_GLOBAL_LAYER);
	const SparkGlm52StagePackEntry *nm = GlmFindEntry(s, SPARK_GLM52_STAGEPACK_TENSOR_FINAL_NORM, SPARK_GLM52_STAGEPACK_GLOBAL_LAYER);
	const SparkGlm52StagePackEntry *hd = GlmFindEntry(s, SPARK_GLM52_STAGEPACK_TENSOR_LM_HEAD, SPARK_GLM52_STAGEPACK_GLOBAL_LAYER);
	g->hidden = c->hidden; g->vocab = c->vocab; g->total_layers = c->layers; g->layer_count = c->layers; g->rms_epsilon = c->rms_epsilon; g->pack_bytes = s->file_bytes;
	g->embed_offset = em->payload_offset; g->embed_bytes = em->payload_bytes; g->embed_rows = em->rows;
	g->head_norm_offset = nm->payload_offset; g->head_norm_bytes = nm->payload_bytes;
	g->head_offset = hd->payload_offset; g->head_bytes = hd->payload_bytes; g->head_rows = hd->rows; g->head_prenormed = 1u;
	g->kv_layer_count = c->layers; g->kv_layer_page_bytes = (uint64_t)GLM_PAGE_SLOTS * GlmSlotBytes(c);
	g->kv_second_layer_count = c->index_layers; g->kv_second_layer_page_bytes = GlmIndexKvPageBytes(c);
	g->kv_shard = s->shard; g->tree_verify = 1u; g->tree_slot_grain = s->shard.degree * s->shard.grain; g->experts = c->experts; g->top_k = c->top_k; g->sparse_context_threshold = c->index_layers ? c->selected : 0u;
	for ( uint32_t l = c->first_routed; l < c->layers; ++l )
	{ s->w1_offset[l] = GlmFindEntry(s, SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_UP_GATE, l)->payload_offset; s->w2_offset[l] = GlmFindEntry(s, SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_DOWN, l)->payload_offset; }
	g->expert_w1_offset = s->w1_offset; g->expert_w2_offset = s->w2_offset;
	*model_out = s;
	return SPARK_STATUS_OK;
}

static inline SparkStatus GlmManifestCheck(void *m, const struct SparkWeightdManifest *mf)
{
	const GlmState *s = (const GlmState *)m;
	uint64_t cov = 0u;
	for ( uint32_t i = 0u; i < s->entry_count; ++i )
	{
		const SparkGlm52StagePackEntry *e = &s->entries[i];
		if ( e->tensor_kind != SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_UP_GATE && e->tensor_kind != SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_DOWN ) continue;
		const SparkStatus st = SparkExpertPlanesCovered(mf, e->tensor_kind, e->layer_index, e->weight_codec, e->scale_encoding, e->group_count, e->payload_offset, e->payload_bytes, e->scale_offset, e->scale_bytes, &cov);
		if ( st != SPARK_STATUS_OK ) return st;
	}
	if ( cov != mf->range_count ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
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

static inline SparkStatus GlmBind(void *m, SparkWeightdLazyPack *lp, SparkStageRunnerModelGeometry *g)
{
	GlmState *s = (GlmState *)m;
	const GlmConfig *c = s->cfg;
	const uint32_t scaled = GlmLinearScaledC(c);
	(void)g;
	for ( uint32_t i = 0u; i < s->entry_count; ++i )
	{
		const SparkGlm52StagePackEntry *e = &s->entries[i];
		GlmLayer *l = e->layer_index != SPARK_GLM52_STAGEPACK_GLOBAL_LAYER ? &s->layers[e->layer_index] : 0;
		const void *p = 0, *sc = 0;
		if ( e->tensor_kind == SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_UP_GATE ) { l->up_gate_payload = e->payload_offset; l->up_gate_scale = e->scale_offset; continue; }
		if ( e->tensor_kind == SPARK_GLM52_STAGEPACK_TENSOR_EXPERT_DOWN ) { l->down_payload = e->payload_offset; l->down_scale = e->scale_offset; continue; }
		if ( e->tensor_kind == SPARK_GLM52_STAGEPACK_TENSOR_EMBEDDING || e->tensor_kind == SPARK_GLM52_STAGEPACK_TENSOR_LM_HEAD ) continue;
		if ( SparkGlm52StagePackKindIsLinear(e->tensor_kind) )
		{
			GlmLinearWeight *f = GlmLinearField(l, e->tensor_kind);
			if ( !f || e->weight_codec != c->linear_codec || (e->scale_bytes ? 1u : 0u) != scaled || SparkWeightdLazyPackSlice(lp, e->payload_offset, e->payload_bytes, &p) != SPARK_STATUS_OK || !p || (scaled && (SparkWeightdLazyPackSlice(lp, e->scale_offset, e->scale_bytes, &sc) != SPARK_STATUS_OK || !sc)) )
				SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
			f->weight = (const uint8_t *)p; f->scale = (const float *)sc; continue;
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

static inline SparkStatus GlmAttachKv(void *m, const SparkStageRunnerKv *kv)
{
	GlmState *s = (GlmState *)m;
	const GlmConfig *c = s->cfg;
	if ( !kv || !kv->pool || !kv->page_table || !kv->pool_page_count || !kv->sequence_count || kv->page_table_stride < s->max_positions / GLM_PAGE_SLOTS || !s->shard.degree ||
		kv->second_layer_stride_bytes < (uint64_t)kv->pool_page_count * (GlmIndexKvPageBytes(c) / s->shard.degree) || kv->layer_count != c->layers || kv->layer_page_bytes != (uint64_t)GLM_PAGE_SLOTS * GlmSlotBytes(c) ||
		kv->layer_stride_bytes != (uint64_t)GLM_PAGE_SLOTS * GlmSlotBytes(c) / s->base.tp_degree || !kv->second_pool || kv->second_layer_count != c->index_layers || kv->second_layer_page_bytes != GlmIndexKvPageBytes(c) ||
		kv->sequence_count > s->base.slots || kv->context_shard.degree != s->shard.degree || kv->context_shard.rank != s->shard.rank || kv->context_shard.grain != s->shard.grain )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	s->kv_pool = kv->pool; s->kv_layer_stride = kv->layer_stride_bytes; s->index_pool = kv->second_pool; s->index_layer_stride = kv->second_layer_stride_bytes;
	s->page_table = kv->page_table; s->page_table_stride = kv->page_table_stride; s->pool_page_count = kv->pool_page_count; s->sequence_count = kv->sequence_count; s->base.kv_attached = 1u;
	return SPARK_STATUS_OK;
}

static inline void GlmView(const GlmState *s, LmKvView *v, uint8_t *pool)
{
	v->pool = pool; v->page_table = s->page_table; v->page_table_stride = s->page_table_stride; v->sequence_count = s->sequence_count; v->pool_page_count = s->pool_page_count; v->access_error = s->base.kv_error;
}

static inline void GlmBindLayer(const GlmState *s, const GlmWave *w, uint32_t layer, uint16_t *hidden, const uint32_t *pos, const uint32_t *slots, GlmBuffers *b)
{
	const GlmConfig *c = s->cfg;
	const GlmLayer *lw = &s->layers[layer];
	memset(b, 0, sizeof(*b));
	b->cfg = c; b->tp_degree = s->base.tp_degree; b->tp_rank = s->base.tp_rank; b->row_exact = w->exact; b->attn_heads = s->heads;
	b->q_b_rows = s->heads * GlmQueryHead(c); b->attn_output_columns = s->heads * c->value;
	b->dense_gate_up_rows = 2u * c->dense_inter / s->base.tp_degree; b->dense_intermediate = c->dense_inter / s->base.tp_degree;
	b->expert_w1_rows = 2u * c->expert_inter / s->base.tp_degree; b->expert_intermediate = c->expert_inter / s->base.tp_degree;
	b->shared_gate_up_rows = 2u * c->expert_inter / s->base.tp_degree; b->shared_intermediate = c->expert_inter / s->base.tp_degree;
	b->weights = lw; b->hidden_bf16 = hidden; b->residual_bf16 = s->residual; b->normed_bf16 = s->normed; b->q_compressed_bf16 = s->q_compressed; b->q_input_bf16 = s->q_input; b->rope_table = s->rope_table;
	b->q_bf16 = s->q; b->query_latent_bf16 = s->query_latent; b->query_rope_bf16 = s->query_rope; b->index_query_bf16 = s->index_query; b->index_key_bf16 = s->index_key; b->index_head_weight = s->index_head;
	b->kv_slot_bf16 = s->kv_slot; b->attention_latent_bf16 = s->attention_latent; b->attention_value_bf16 = s->attention_value; b->attention_out_bf16 = s->attention_out;
	b->gate_up_bf16 = s->gate_up; b->intermediate_bf16 = s->intermediate; b->expert_out_bf16 = s->expert_out; b->shared_out_bf16 = s->shared_out;
	b->router_logits = s->router_logits; b->selection_scores = s->selection_scores; b->gate_bottleneck = s->gate_bottleneck;
	b->route_expert = s->route_expert; b->route_fault = s->route_fault; b->route_weight = s->route_weight; b->route_source_token = s->route_source; b->route_packed_row = s->route_packed;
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
	if ( w->gather )
	{
		b->kv_gather_latent_pack = s->latent_pack; b->kv_gather_latent_tail = s->latent_pool + s->tail_slot * GlmSlotBytes(c);
		b->kv_select_local = s->select_local; b->kv_select_candidates = s->select_candidates; b->kv_select_keep = w->select_keep; b->kv_select_rows = w->select_rows;
		b->kv_gather_sequences = s->plan; b->kv_gather_offset = s->plan + s->base.slots; b->kv_gather_old_bound = s->plan + 2u * s->base.slots;
		b->kv_gather_rows_zero = s->rows_zero; b->kv_gather_context_word = s->plan + 3u * s->base.slots + 1u; b->kv_gather_digest = s->digest; b->kv_gather_old_keys = (uint32_t)w->latent.keys;
		b->cache_gathered.pool = s->latent_pool; b->cache_gathered.page_table = s->latent_remap; b->cache_gathered.page_table_stride = s->max_positions;
		b->cache_gathered.sequence_count = 1u; b->cache_gathered.pool_page_count = (uint32_t)(s->tail_slot + s->base.max_rows); b->cache_gathered.access_error = s->base.kv_error;
		return;
	}
	b->shard_send_bf16 = s->shard_send; b->shard_candidate_offset = w->candidate_offset; b->shard_received_bf16 = s->shard_received;
	b->shard_rank_stride_bytes = (uint64_t)(GlmShardIndexingC(c, layer, w->context) ? w->indexing_units : w->query_units) * GlmUnitBytes(c);
	b->shard_partials = s->shard_partials; b->shard_partials_received = s->shard_partials_received; b->shard_partial_stride = (uint64_t)w->partial_units * (GlmUnitBytes(c) / 4u);
	b->shard_split_done = s->shard_split_done; b->shard_split_done_count = s->shard_split_done_count; b->shard_coop_floats = s->shard_coop_floats;
	b->index_bitmaps = s->index_bitmaps; b->index_bitmap_words = LmIndexSelectBitmapWords(s->max_positions); b->index_bitmap_rows = s->scatter_rows; b->index_error = s->base.kv_error;
}

static inline uint32_t GlmRowSharded(const GlmWave *w) { return w->ordered && w->rows >= GLM_ROW_SHARD_ROWS ? 1u : 0u; }

static inline SparkStatus GlmRowShard(GlmState *s, const GlmWave *w, uint32_t layer, const uint16_t *partial, const uint16_t *weight, uint32_t keep, const uint16_t *gd, const uint16_t *gu, SparkGpuStream stream)
{
	const GlmConfig *c = s->cfg;
	const GlmRowShare row = GlmRowShareOf(w->rows, s->base.tp_degree, s->base.tp_rank);
	SparkStatus st = CudaStageRoundNoWire(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16, row.share * s->base.tp_degree, 0u, partial, s->row_share);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( GlmRowShareNormC(c->norm_round_first, &row, s->row_share, s->residual, weight, keep, s->row_normed, c->hidden, c->rms_epsilon, stream) != SPARK_GPU_SUCCESS ||
		GlmLaunched() != LM_LAUNCH_OK || GlmNormGateC(c, s->row_normed, gd, gu, s->gate_bottleneck, row.count, stream) != LM_LAUNCH_OK )
		return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "row shard norm", layer, 0u);
	return CudaStageRoundNoWire(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, row.share, 0u, s->row_normed, s->normed);
}

static inline uint32_t GlmFrameShape(const SparkStageRunnerStep *step)
{
	const uint32_t lim = step->commit == 0u ? SPARK_STAGE_RUNNER_GRAPH_ROWS : LM_SKINNY_ROWS;
	return !step->last_rows_only && step->sequences == 1u && step->rows > 1u && step->rows <= lim && (!step->tree || !step->commit) ? 1u : 0u;
}

static inline uint32_t GlmGraphKey(void *m, const SparkStageRunnerStep *step)
{
	(void)m;
	if ( step->last_rows_only ) return 0u;
	if ( step->rows == step->sequences && !step->tree ) return 1u;
	if ( GlmFrameShape(step) ) return 2u;
	return !step->commit && step->rows > step->sequences && !step->tree ? 1u : 0u;
}

static inline SparkStatus GlmStepBegin(void *m, const SparkStageRunnerStep *step, void *fv, void *sv)
{
	GlmState *s = (GlmState *)m;
	GlmFrame *f = (GlmFrame *)fv;
	SparkGpuStream stream = (SparkGpuStream)sv;
	const uint32_t rows = step->rows, exact = step->commit == 0u ? 1u : 0u;
	const uint32_t ordered = !exact && (step->last_rows_only || (rows != step->sequences && (!GlmFrameShape(step) || step->graph_key != 2u))) ? 1u : 0u;
	s->route_fault = step->route_fault;
	memset(f, 0, sizeof(*f));
	f->step = step; f->stream = stream; f->ordered = ordered; f->exact = exact;
	if ( !rows || rows > s->base.max_rows || step->sequences > s->base.slots || !s->base.kv_attached || !step->positions || !step->sequence_of_row || (ordered && (!step->host_positions || !step->host_sequence_of_row)) ||
		(step->tree && (step->commit || step->sequences != 1u || !step->slots || !step->fork_positions || !step->slot_offsets)) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( ordered )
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

static inline SparkStatus GlmStepWave(void *m, void *fv, void *sv, uint32_t *more)
{
	GlmState *s = (GlmState *)m;
	GlmFrame *f = (GlmFrame *)fv;
	const GlmConfig *c = s->cfg;
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream stream = (SparkGpuStream)sv;
	GlmWave *w = &f->wave;
	f->first += w->rows;
	*more = f->first < step->rows ? 1u : 0u;
	if ( !*more ) return SPARK_STATUS_OK;
	memset(w, 0, sizeof(*w));
	w->first = f->first; w->ordered = f->ordered; w->exact = f->exact;
	w->rows = f->ordered ? SparkRowLayoutPackedSpanWaveRowCount(f->first, step->rows, s->host_slots, GlmSelectionRegime, &f->regime, s->base.max_rows, 1u)
		: (step->rows - f->first < s->scatter_rows ? step->rows - f->first : s->scatter_rows);
	if ( !w->rows ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( !w->ordered ) { w->context = step->context && step->context < s->max_positions ? step->context : s->max_positions; GlmScatterSizes(s, w->rows, &w->query_units, &w->indexing_units, &w->partial_units, &w->candidate_offset); }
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
	uint16_t *hidden = w->ordered ? s->hidden : step->hidden_bf16 + (uint64_t)w->first * c->hidden;
	const uint32_t *pos = w->ordered ? s->positions + w->first : step->positions + w->first;
	const uint32_t *slots = w->ordered ? s->wave_slots + w->first : step->sequence_of_row + w->first;
	if ( w->ordered && NormSkl2_lm_gather_rows_pdl_bf16x8(1u, rows, 1u, 0u, 1u, stream, step->hidden_bf16, s->order + w->first, hidden, rows, c->hidden) != SPARK_GPU_SUCCESS ) return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "gather rows", 0u, 0u);
	if ( SparkGpuMemsetAsync(s->residual, 0, (size_t)rows * c->hidden * sizeof(uint16_t), stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( Glm52Skl2_glm52_wave_context_32(1u, 1u, 1u, 0u, 1u, stream, slots, pos, s->context_lengths, rows) != SPARK_GPU_SUCCESS ) return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "wave metadata", 0u, 0u);
	if ( w->gather && (Glm52Skl2_glm52_gather_plan_32(1u, 1u, 1u, 0u, 1u, stream, slots, pos, rows, s->base.slots, s->plan, s->base.kv_error) != SPARK_GPU_SUCCESS ||
		SparkGpuMemsetAsync(s->digest, 0, GLM_DIGESTS * sizeof(unsigned long long), stream) != SPARK_GPU_SUCCESS ||
		LmKvShardRemapLaunchC(s->shard, w->latent, s->plan + 3u * s->base.slots, s->max_positions, s->latent_remap, stream) != SPARK_GPU_SUCCESS ||
		LmKvRowsRemapLaunchC(pos, rows, (uint32_t)s->tail_slot, s->max_positions, s->latent_remap, s->base.kv_error, stream) != SPARK_GPU_SUCCESS) )
		return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "gather plan", 0u, 0u);
	if ( w->ordered )
	{
		LmKvView cache; GlmView(s, &cache, s->kv_pool);
		if ( LmPrefillBlockTableLaunchC(GLM_PREFILL_HEADS, GLM_PREFILL_QUERIES, cache, slots, rows, s->block_table, GLM_PREFILL_TABLE_BLOCKS(rows), 0, GLM_PREFILL_SPANS, stream) != SPARK_GPU_SUCCESS )
			return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "prefill block table", 0u, 0u);
	}
	if ( w->gather && w->select_rows > rows )
	{
		if ( Glm52Skl2_glm52_pad_rows_256(1u, 1u, 1u, 0u, 1u, stream, pos, slots, s->padded_positions, s->padded_slots, rows, w->select_rows) != SPARK_GPU_SUCCESS )
			return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "wave metadata", 0u, 0u);
		pos = s->padded_positions; slots = s->padded_slots;
	}
	if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "wave metadata", 0u, 0u);
	f->hidden = hidden; f->positions = pos; f->slots = slots;
	return SPARK_STATUS_OK;
}

static inline SparkStatus GlmStepLayer(void *m, void *fv, uint32_t layer, void *queue)
{
	GlmState *s = (GlmState *)m;
	GlmFrame *f = (GlmFrame *)fv;
	const GlmConfig *c = s->cfg;
	const GlmWave *w = &f->wave;
	const uint32_t rows = w->rows, sharded = GlmRowSharded(w), sms = f->step->multiprocessors;
	SparkGpuStream stream = f->stream;
	GlmBuffers *b = &f->b;
	uint32_t ik_done = 0u;
	SparkStatus st;
	int32_t code;
	(void)queue;
	GlmBindLayer(s, w, layer, f->hidden, f->positions, f->slots, b);
	if ( f->step->tree ) { b->slots = f->step->slots + w->first; b->fork_positions = f->step->fork_positions + w->first; b->slot_offsets = f->step->slot_offsets + w->first; }
	b->prenormed = sharded && layer ? 1u : 0u;
	const uint32_t fi = c->full_indexer(layer), ov = fi && !w->gather && s->base.tp_degree > 1u ? 1u : 0u, pw = GlmProjectionSliceWidthC(c, s->base.tp_degree);
	if ( (st = CudaStageCheckLaunch(c->tag, GlmAttentionProjectC(b, rows, sms, stream, &ik_done, ov ? 0u : fi), "attention projection", layer, 0u)) != SPARK_STATUS_OK ) return st;
	if ( ov )
	{
		CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		if ( (st = s->base.services->round(s->base.services->context, (void *)stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, SPARK_STAGE_RUNNER_ROUND_BEGIN | SPARK_STAGE_RUNNER_ROUND_NO_WIRE, rows, pw, s->projection_local, s->projection_gather)) != SPARK_STATUS_OK ) { return st; }
		code = GlmIndexerKeysC(b, rows, sms, stream, 0u);
		if ( code == LM_LAUNCH_OK ) { ik_done = 2u; }
		const SparkStatus fin = s->base.services->round(s->base.services->context, (void *)stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, SPARK_STAGE_RUNNER_ROUND_FINISH | SPARK_STAGE_RUNNER_ROUND_NO_WIRE, rows, pw, s->projection_local, s->projection_gather);
		if ( (st = CudaStageCheckLaunch(c->tag, code, "indexer keys", layer, 0u)) != SPARK_STATUS_OK ) return st;
		if ( fin != SPARK_STATUS_OK ) return fin;
	}
	else if ( (st = CudaStageRoundNoWire(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, pw, s->projection_local, s->projection_gather)) != SPARK_STATUS_OK ) return st;
	if ( w->gather )
	{
		CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		code = GlmShardGatherPreC(b, rows, w->context, layer, sms, stream, ik_done);
		CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( (st = CudaStageCheckLaunch(c->tag, code, "gather pre", layer, 0u)) != SPARK_STATUS_OK ) return st;
		if ( GlmShardIndexingC(c, layer, w->context) )
		{
			const uint64_t rc = (uint64_t)w->select_slice * w->select_keep;
			if ( w->context > s->max_positions ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
			const uint32_t cr = GlmIndexerChunkRows(b->selection_floats, w->select_slice, w->context);
			if ( (st = CudaStageRoundNoWire(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, 2u * w->select_slice, 2u * w->select_keep, s->select_candidates, s->select_received)) != SPARK_STATUS_OK ) return st;
			for ( uint32_t first = 0u; first < w->select_slice; first += cr )
			{
				const uint32_t cnt = w->select_slice - first < cr ? w->select_slice - first : cr;
				if ( LmIndexShardCandidateScatterLaunchC(s->select_received + (uint64_t)first * w->select_keep, rc, s->base.tp_degree, w->select_keep, cnt, w->context, s->selection_scores, stream) != SPARK_GPU_SUCCESS ||
					LmTopkExactLaunchC(s->selection_scores, cnt, w->context, c->selected, LM_TOPK_EXACT_CHUNK, LM_TOPK_EXACT_CHUNKED_ROWS, s->topk_values, s->topk_positions, s->topk_entries, s->select_merged + (uint64_t)first * c->selected, stream, 0, 0, 0, 0u, 1u) != SPARK_GPU_SUCCESS )
					return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "kv select merge", layer, 0u);
			}
			if ( (st = CudaStageRoundNoWire(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, w->select_slice, 2u * c->selected, s->select_merged, s->selected)) != SPARK_STATUS_OK ) return st;
		}
		for ( uint32_t ch = 0u; st == SPARK_STATUS_OK && ch < w->latent.chunks; ++ch )
			st = CudaStageRoundNoWire(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, w->latent.chunk_units, 0u, s->latent_pack + (uint64_t)ch * w->latent.chunk_bytes, s->latent_pool + (uint64_t)ch * s->base.tp_degree * w->latent.chunk_bytes);
		if ( st != SPARK_STATUS_OK ) return st;
		if ( (st = CudaStageCheckLaunch(c->tag, GlmShardGatherPostC(b, rows, w->context, sms, stream), "gather post", layer, 0u)) != SPARK_STATUS_OK ) return st;
	}
	else
	{
		if ( !ov ) CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_READ);
		if ( (st = CudaStageCheckLaunch(c->tag, GlmShardScatterPreC(b, rows, w->context, layer, sms, stream, ik_done), "scatter pre", layer, 0u)) != SPARK_STATUS_OK ) return st;
		if ( (st = CudaStageRoundNoWire(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, GlmShardIndexingC(c, layer, w->context) ? w->indexing_units : w->query_units, 0u, s->shard_send, s->shard_received)) != SPARK_STATUS_OK ) return st;
		code = GlmShardScatterMidC(b, rows, w->context, layer, stream);
		CudaStageRowState(&s->base, layer, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
		if ( (st = CudaStageCheckLaunch(c->tag, code, "scatter mid", layer, 0u)) != SPARK_STATUS_OK ) return st;
		if ( (st = CudaStageRoundNoWire(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, w->partial_units, 0u, s->shard_partials, s->shard_partials_received)) != SPARK_STATUS_OK ) return st;
		code = LmLatentShardMergeLaunchC(c->latent, b->shard_partials_received, b->shard_partial_stride, b->kv_shard.degree, b->attn_heads, b->attention_latent_bf16, rows, stream, 0) == SPARK_GPU_SUCCESS ? GlmAttentionOutputC(b, rows, sms, stream) : LM_LAUNCH_ERR_LAUNCH;
		if ( (st = CudaStageCheckLaunch(c->tag, code, "scatter post", layer, 0u)) != SPARK_STATUS_OK ) return st;
	}
	st = sharded ? GlmRowShard(s, w, layer, s->attention_out, s->layers[layer].post_norm, 1u, s->layers[layer].post_gate_down, s->layers[layer].post_gate_up, stream)
		: CudaStageRoundNoWire(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, rows, 0u, s->attention_out, s->attention_out);
	if ( st != SPARK_STATUS_OK ) return st;
	b->prenormed = sharded;
	if ( layer >= c->first_routed )
	{
		const uint32_t packed = rows * c->top_k;
		const void *w1 = 0, *w2 = 0;
		const uint32_t ahead = rows == 1u && c->expert_groups <= 1u && s->base.services->expert_weights_ahead && s->base.services->expert_weights_ahead(s->base.services->context, layer, packed, &w1, &w2) == SPARK_STATUS_OK && w1 && w2 ? 1u : 0u;
		if ( ahead ) { b->expert_w1_weight = w1; b->expert_w1_scale = GlmExpertScaledC(c) ? (const uint8_t *)w1 - s->w1_offset[layer] + s->layers[layer].up_gate_scale : 0; b->expert_w2_weight = w2; b->expert_w2_scale = GlmExpertScaledC(c) ? (const uint8_t *)w2 - s->w2_offset[layer] + s->layers[layer].down_scale : 0; }
		if ( (st = CudaStageCheckLaunch(c->tag, GlmMoeRouteC(b, rows, packed, sms, stream, ahead && GlmMoeFusedReady(b, rows) ? 1u : 0u), "moe route", layer, 0u)) != SPARK_STATUS_OK ) return st;
		if ( !ahead && ((st = s->base.services->expert_weights(s->base.services->context, layer, s->group_offset, packed, &w1, &w2)) != SPARK_STATUS_OK || !w1 || !w2) ) return st != SPARK_STATUS_OK ? st : SPARK_STATUS_INTERNAL_ERROR;
		if ( !ahead ) { b->expert_w1_weight = w1; b->expert_w1_scale = GlmExpertScaledC(c) ? (const uint8_t *)w1 - s->w1_offset[layer] + s->layers[layer].up_gate_scale : 0; b->expert_w2_weight = w2; b->expert_w2_scale = GlmExpertScaledC(c) ? (const uint8_t *)w2 - s->w2_offset[layer] + s->layers[layer].down_scale : 0; }
		code = GlmMoeExpertsC(b, rows, packed, sms, stream);
	}
	else code = GlmDenseMlpC(b, rows, sms, stream);
	if ( (st = CudaStageCheckLaunch(c->tag, code, "mlp", layer, 0u)) != SPARK_STATUS_OK ) return st;
	const uint32_t last = layer + 1u == c->layers ? 1u : 0u, keep = !last || (s->taps && s->tap_output[layer] >= 0) ? 1u : 0u;
	st = sharded ? GlmRowShard(s, w, layer, f->hidden, last ? s->final_norm : s->layers[layer + 1u].attn_norm, keep, last ? 0 : s->layers[layer + 1u].attn_gate_down, last ? 0 : s->layers[layer + 1u].attn_gate_up, stream)
		: CudaStageRoundNoWire(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, rows, 0u, f->hidden, f->hidden);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( s->taps && s->tap_output[layer] >= 0 )
	{
		const uint64_t eo = (uint64_t)s->tap_output[layer] * c->hidden;
		const uint32_t gx = (c->hidden + GLM_THREADS - 1u) / GLM_THREADS;
		if ( sharded )
		{
			const GlmRowShare row = GlmRowShareOf(rows, s->base.tp_degree, s->base.tp_rank);
			st = CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, row.share, 0u, s->residual + (uint64_t)s->base.tp_rank * row.share * c->hidden, s->hidden);
			if ( st == SPARK_STATUS_OK && s->tap_slab )
				st = Glm52Skl2_glm52_tap_scatter_256(gx, rows, 1u, 0u, 1u, stream, s->hidden, 0, s->order + w->first, s->tap_slab + (uint64_t)f->step->dispatch_row_offset * s->tap_stride + eo, rows, c->hidden, s->tap_stride) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
		}
		else if ( s->tap_slab )
			st = (w->ordered
				? Glm52Skl2_glm52_tap_scatter_add_256(gx, rows, 1u, 0u, 1u, stream, s->residual, f->hidden, s->order + w->first, s->tap_slab + (uint64_t)f->step->dispatch_row_offset * s->tap_stride + eo, rows, c->hidden, s->tap_stride)
				: NormSkl2_lm_add_rows_strided_pdl_bf16x8(gx, rows, 1u, 0u, 1u, stream, s->residual, f->hidden, s->tap_slab + (uint64_t)(f->step->dispatch_row_offset + w->first) * s->tap_stride + eo, rows, c->hidden, s->tap_stride)) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
	}
	if ( st == SPARK_STATUS_OK ) CudaStageLayerDone(&s->base, layer);
	return st;
}

static inline SparkStatus GlmStepWaveEnd(void *m, void *fv, void *sv)
{
	GlmState *s = (GlmState *)m;
	GlmFrame *f = (GlmFrame *)fv;
	const GlmConfig *c = s->cfg;
	const GlmWave *w = &f->wave;
	SparkGpuStream stream = (SparkGpuStream)sv;
	SparkStatus st;
	if ( w->gather )
	{
		if ( Glm52Skl2_glm52_row_digest_finish_32(1u, 1u, 1u, 0u, 1u, stream, s->digest, GLM_DIGESTS, s->digest + GLM_DIGESTS) != SPARK_GPU_SUCCESS ) return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "kv digest", c->layers, 0u);
		if ( (st = CudaStageRound(&s->base, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_MAX_U64, 2u * GLM_DIGESTS, 0u, s->digest + GLM_DIGESTS, s->digest + GLM_DIGESTS)) != SPARK_STATUS_OK ) return st;
		if ( Glm52Skl2_glm52_row_digest_check_32(1u, 1u, 1u, 0u, 1u, stream, s->digest + GLM_DIGESTS, GLM_DIGESTS, s->base.kv_error) != SPARK_GPU_SUCCESS ) return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "kv digest check", c->layers, 0u);
	}
	if ( !GlmRowSharded(w) && GlmFusedResidualNorm(c, w->rows, stream, f->hidden, s->residual, s->final_norm, 0, w->ordered ? s->normed : f->hidden) != SPARK_GPU_SUCCESS ) return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "final norm", c->layers, 0u);
	if ( w->ordered && NormSkl2_lm_scatter_rows_pdl_bf16x8(1u, w->rows, 1u, 0u, 1u, stream, s->normed, s->order + w->first, f->step->hidden_bf16, w->rows, c->hidden) != SPARK_GPU_SUCCESS ) return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "scatter rows", c->layers, 0u);
	if ( SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ) return CudaStageCheckLaunch(c->tag, LM_LAUNCH_ERR_LAUNCH, "final norm", c->layers, 0u);
	s->waves++; s->gather_waves += w->gather;
	return SPARK_STATUS_OK;
}

static inline SparkStatus GlmStepEnd(void *m, void *fv, SparkStatus st, void *sv)
{
	GlmState *s = (GlmState *)m;
	GlmFrame *f = (GlmFrame *)fv;
	(void)sv;
	if ( st != SPARK_STATUS_OK ) return st;
	s->steps++;
	if ( f->ordered && SparkGpuStreamSynchronize(f->stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GlmStep(void *m, const SparkStageRunnerStep *step, SparkDeviceQueue *sv)
{
	GlmState *s = (GlmState *)m;
	GlmFrame frame;
	uint32_t more = 0u;
	SparkStatus st = GlmStepBegin(m, step, &frame, sv);
	if ( st != SPARK_STATUS_OK ) return st;
	for ( st = GlmStepWave(m, &frame, sv, &more); st == SPARK_STATUS_OK && more; st = GlmStepWave(m, &frame, sv, &more) )
	{
		for ( uint32_t l = 0u; l < s->cfg->layers && st == SPARK_STATUS_OK; ++l ) st = GlmStepLayer(m, &frame, l, sv);
		if ( st == SPARK_STATUS_OK ) st = GlmStepWaveEnd(m, &frame, sv);
	}
	return GlmStepEnd(m, &frame, st, sv);
}

static inline SparkStatus GlmKeepRows(void *m, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *sv)
{
	GlmState *s = (GlmState *)m;
	const GlmConfig *c = s->cfg;
	SparkGpuStream stream = (SparkGpuStream)sv;
	const SparkStatus st = CudaStageKeepRowsCheck(&s->base, step, kept);
	if ( st != SPARK_STATUS_OK || !step->tree ) return st;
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

static inline SparkStatus GlmTapPlan(void *m, const SparkStageRunnerTapPlan *p)
{
	GlmState *s = (GlmState *)m;
	if ( !s ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return CudaStageTapPlanApplyC(s->cfg->tag, "a layer output is its residual after the feed-forward add", p, s->tap_output, s->cfg->layers, &s->tap_slab, &s->tap_stride, &s->taps);
}

static inline void GlmReport(void *m, uint32_t rank)
{
	const GlmState *s = (const GlmState *)m;
	const CudaStageReportField f[4] = { { "steps", s->steps }, { "waves", s->waves }, { "gather_waves", s->gather_waves }, { "arena_bytes", s->base.arena_bytes } };
	CudaStageReport(s->cfg->report_tag, rank, f, 4u);
}

static inline void GlmFillInterface(SparkStageRunnerModelInterface *iface, const GlmConfig *c,
	SparkStatus (*open_fn)(const SparkStageRunnerModelOpen *, void **, SparkStageRunnerModelGeometry *))
{
	*iface = (SparkStageRunnerModelInterface)SPARK_GPU_STAGE_INTERFACE_BASE(c->tag, c->weightd_model, c->revision, open_fn,
		GlmManifestCheck, GlmBind, GlmStep, GlmAttachKv, GlmReport, SparkGpuStageCheckErrors, GlmStepBegin, GlmStepLayer, GlmStepEnd,
		GlmFrame, .graph_key = GlmGraphKey, .keep_rows = GlmKeepRows, .tap_plan = GlmTapPlan, .wave = GlmStepWave, .wave_end = GlmStepWaveEnd);
}
