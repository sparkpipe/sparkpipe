#pragma once

#include "inference/kernels/attn_shard.h"
#include "inference/kernels/attn_shard_prefill.h"
#include "inference/kernels/gqa_shard.h"
#include "inference/kernels/index_score.h"
#include "inference/kernels/index_select.h"
#include "inference/kernels/index_shard.h"
#include "inference/kernels/kv.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/moe_experts.h"
#include "inference/kernels/moe_local.h"
#include "inference/kernels/norm.h"
#include "inference/kernels/project_chain.h"
#include "inference/kernels/route.h"
#include "inference/kernels/scale.h"
#include "inference/kernels/weight_codec.h"
#include "inference/runner/stage_model_gpu.h"
#include "runtime/gemm.h"
#include "runtime/launch.h"

#define CUDA_STAGE_FP8_BLOCK 128u
#define CUDA_STAGE_SELECT_CHUNK 256u
#define CUDA_STAGE_PREFILL_SEQS 64u
#define CUDA_STAGE_THREADS 256u

#define CUDA_MOE_ROUTER_BF16 1u
#define CUDA_MOE_ROUTER_2X 2u
#define CUDA_MOE_ROUTE_GLOBAL 4u
#define CUDA_MOE_PACKED 8u
#define CUDA_MOE_GATE_UP 16u
#define CUDA_MOE_SHARED 32u
#define CUDA_MOE_DENSE_1X 64u
#define CUDA_MOE_SHARED_1X 128u

#define CUDA_MLA_QLORA 1u
#define CUDA_MLA_OGATE 2u
#define CUDA_MLA_IDX 4u
#define CUDA_MLA_IDX_QIN 8u
#define CUDA_MLA_FI_SCORES 16u
#define CUDA_MLA_IDX_POS 32u
#define CUDA_MLA_MERGED_SEL 64u

#define CUDA_STEP_RECURRENT 1u
#define CUDA_STEP_ALLOW_ZERO_SEQ 2u

#define CUDA_STAGE_SLICE(p, n) { (void **)&(p), (n) }
#define CUDA_STAGE_COPY_TAP(to, from) \
	do { \
		(to)->tap_slab = (from)->tap_slab; \
		(to)->tap_stride = (from)->tap_stride; \
		memcpy((to)->tap_output, (from)->tap_output, sizeof((to)->tap_output)); \
		(to)->pack.base.kv_error = (from)->pack.base.kv_error; \
	} while ( 0 )

typedef struct CudaStageWeight
{
	const void *weight, *scale;
} CudaStageWeight;

typedef struct CudaStageFrame
{
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
} CudaStageFrame;

typedef struct CudaStageMoeBuf
{
	uint16_t *gate_up, *inter, *router_bf16, *expert_gate, *expert_up, *expert_act, *expert_out;
	uint16_t *shared_gu, *shared_act, *shared_out;
	float *router_f32, *route_weight, *packed_weight;
	uint32_t *route_expert, *route_global, *packed_expert, *group_row_offset;
	uint32_t *route_packed_row, *route_source_token, *tile_prefix_up, *tile_prefix_down;
} CudaStageMoeBuf;

typedef struct CudaStageMoeSpec
{
	uint64_t rows;
	uint32_t hidden, dense_rows, shared_rows, experts, local_experts, top_k, moe_inter, out_dim, flags;
} CudaStageMoeSpec;

typedef struct CudaStageMlaBuf
{
	uint16_t *normed, *partial, *q_a, *q_c, *q, *query, *kv, *gathered, *latent, *value, *o_gate;
	uint16_t *idx_q_in, *idx_q, *idx_k;
	float *send, *received, *idx_weights, *fi_scores, *idx_scores;
	uint32_t *idx_positions, *idx_bitmaps, *selected, *merged_sel, *split_positions, *split_offsets;
	uint32_t *gather_seq, *gather_offset, *gather_context;
} CudaStageMlaBuf;

typedef struct CudaStageMlaSpec
{
	uint64_t rows, q_bytes, gathered_bytes, comm_bytes;
	uint32_t slots, degree, hidden, q_lora, q_dim, kv_slot, latent_dim, val_dim, local_heads;
	uint32_t idx_width, idx_dim, idx_heads, local_cap, bitmap_words, sel_elems, split_elems, flags;
} CudaStageMlaSpec;

typedef struct CudaStageLinCall
{
	const void *weight, *scale;
	const uint16_t *src;
	uint16_t *dst;
	float *dst_f32;
	uint32_t rows, in_dim, out_dim, mode;
} CudaStageLinCall;

typedef struct CudaStageExpCall
{
	const CudaStageWeight *w;
	const uint16_t *src;
	uint16_t *dst;
	uint32_t codec, total_experts, in_dim, out_dim, is_down, exact;
	bool force_stream;
} CudaStageExpCall;

typedef struct CudaStageExpPairSpec
{
	const CudaStageWeight *w1, *w3, *w2;
	const uint16_t *src;
	uint32_t codec, total_experts, hidden, moe_inter, exact;
	bool force_stream;
} CudaStageExpPairSpec;

typedef struct CudaStageMxfp4Grid
{
	uint32_t sms, stages, max_m, local_exp, routes, out_dim, tile_n;
} CudaStageMxfp4Grid;

typedef struct CudaStagePrefillSeqPlan
{
	uint32_t count, total_prior, total_peer;
	uint32_t seq_id[CUDA_STAGE_PREFILL_SEQS], row_begin[CUDA_STAGE_PREFILL_SEQS];
	uint32_t row_len[CUDA_STAGE_PREFILL_SEQS], old_ctx[CUDA_STAGE_PREFILL_SEQS];
	uint32_t win_begin[CUDA_STAGE_PREFILL_SEQS], b0[CUDA_STAGE_PREFILL_SEQS];
	uint32_t prior_off[CUDA_STAGE_PREFILL_SEQS], prior_keys[CUDA_STAGE_PREFILL_SEQS];
	uint32_t peer_off[CUDA_STAGE_PREFILL_SEQS], peer_keys[CUDA_STAGE_PREFILL_SEQS];
} CudaStagePrefillSeqPlan;

_Static_assert(sizeof(CudaStagePrefillSeqPlan) == 2572u, "CudaStagePrefillSeqPlan matches skl2 blob[2572, 4]");

typedef struct CudaStagePrefillScan
{
	CudaStagePrefillSeqPlan *plan;
	const LmKvShardView *view;
	uint32_t window, align, grain, degree, max_rows, max_prior, max_peer;
} CudaStagePrefillScan;

typedef SparkGpuError (*CudaStageLaunchArgsFn)(
	uint32_t kid, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty,
	size_t shmem, SparkGpuStream stream, const SparkGpuArg *args, uint32_t count);

typedef struct CudaStagePrefillGate
{
	uint32_t hidden, heads, kv_heads, local_heads, head_dim, window;
	uint64_t record_stride;
	uint32_t *a2a_out;
} CudaStagePrefillGate;

typedef struct CudaStagePrefillModel
{
	CudaStageLaunchArgsFn launch;
	const uint32_t *kids;
	uint32_t hidden, heads, kv_heads, head_dim;
	float scale;
} CudaStagePrefillModel;

typedef struct CudaStageLocalPrefillSpec
{
	const CudaStagePrefillModel *model;
	uint32_t local_heads, a2a_units;
	uint64_t record_stride;
	const uint16_t *query, *kv_cur;
	uint16_t *merged;
	float *send, *received;
} CudaStageLocalPrefillSpec;

typedef struct CudaStageGqaSpec
{
	uint32_t page_slots, page_bytes, slot_bytes, kv_heads, head_dim, val_dim, heads, window, units;
	float scale;
	uint64_t stride;
	const uint16_t *query;
	float *send, *received;
} CudaStageGqaSpec;

typedef struct CudaStageIdxMerge
{
	SparkKvShard shard;
	const void *cands;
	const uint32_t *pos;
	uint64_t rank_stride;
	uint32_t keep, topk, row_off, row_cnt, bitmap_words;
	uint32_t *bitmaps, *dst_sel;
	LmKvAccessError *kv_err;
} CudaStageIdxMerge;

typedef struct CudaStageLatentSpec
{
	uint32_t page_slots, page_bytes, slot_bytes, latent_dim, rope_dim, q_slot, local_heads, total_heads, topk;
	float scale;
	uint64_t q_stride, partial_stride, record_unit, kv_rank_stride;
	const uint16_t *query_src;
	const uint32_t *sel, *split_pos, *split_off;
	const float *sinks;
	float *send, *received;
	uint16_t *latent_out;
	const uint32_t *gather_off, *gather_ctx;
	const void *gathered_kv;
} CudaStageLatentSpec;

static inline uint32_t CudaStageExact(const SparkStageRunnerStep *step) { return step->commit == 0u ? 1u : 0u; }
static inline uint32_t CudaStageMinU32(uint32_t a, uint32_t b) { return a < b ? a : b; }
static inline uint64_t CudaStageMaxU64(uint64_t a, uint64_t b) { return a > b ? a : b; }

static inline uint64_t CudaStageAdvance(
	uint64_t off, const CudaStageSlice *slices, size_t count, uint8_t *base)
{
	const uint64_t mask = (uint64_t)CUDA_STAGE_SLICE_ALIGNMENT - 1u;
	const uint64_t aligned = (off + mask) & ~mask;
	return aligned + CudaStagePlaceN(slices, count, base != 0 ? base + aligned : 0);
}

static inline uint64_t CudaStagePlaceMoeRoute(
	uint64_t off, CudaStageMoeBuf *m, const CudaStageMoeSpec *sp, uint8_t *base)
{
	const uint64_t r = sp->rows;
	const uint64_t rt = r * sp->top_k;
	const uint64_t grp = (uint64_t)sp->local_experts + 2u;
	const uint32_t f = sp->flags;
	const uint64_t rb = (f & CUDA_MOE_ROUTER_BF16) != 0u ? 1u : 0u;
	const uint64_t rm = (f & CUDA_MOE_ROUTER_2X) != 0u ? 2u : 1u;
	const uint64_t dm = (f & CUDA_MOE_DENSE_1X) != 0u ? 0u : 2u;
	const uint64_t gl = (f & CUDA_MOE_ROUTE_GLOBAL) != 0u ? 1u : 0u;
	const uint64_t pk = (f & CUDA_MOE_PACKED) != 0u ? 1u : 0u;
	const CudaStageSlice s[] = {
		CUDA_STAGE_SLICE(m->gate_up, r * dm * sp->dense_rows * 2u),
		CUDA_STAGE_SLICE(m->inter, r * sp->dense_rows * 2u),
		CUDA_STAGE_SLICE(m->router_bf16, rb * r * sp->experts * 2u),
		CUDA_STAGE_SLICE(m->router_f32, (1u - rb) * r * rm * sp->experts * 4u),
		CUDA_STAGE_SLICE(m->route_expert, rt * 4u),
		CUDA_STAGE_SLICE(m->route_global, gl * rt * 4u),
		CUDA_STAGE_SLICE(m->packed_expert, pk * rt * 4u),
		CUDA_STAGE_SLICE(m->route_weight, rt * 4u),
		CUDA_STAGE_SLICE(m->packed_weight, pk * rt * 4u),
		CUDA_STAGE_SLICE(m->group_row_offset, grp * 4u),
		CUDA_STAGE_SLICE(m->route_packed_row, rt * 4u),
		CUDA_STAGE_SLICE(m->route_source_token, rt * 4u),
		CUDA_STAGE_SLICE(m->tile_prefix_up, grp * 4u),
		CUDA_STAGE_SLICE(m->tile_prefix_down, grp * 4u),
	};
	return CudaStageAdvance(off, s, CUDA_STAGE_ARRAY_LEN(s), base);
}

static inline uint64_t CudaStagePlaceMoeProj(
	uint64_t off, CudaStageMoeBuf *m, const CudaStageMoeSpec *sp, uint8_t *base)
{
	const uint64_t r = sp->rows;
	const uint64_t rt = r * sp->top_k;
	const uint32_t f = sp->flags;
	const uint32_t od = sp->out_dim != 0u ? sp->out_dim : sp->hidden;
	const uint64_t gu = (f & CUDA_MOE_GATE_UP) != 0u ? 1u : 0u;
	const uint64_t sh = (f & CUDA_MOE_SHARED) != 0u ? 1u : 0u;
	const uint64_t sf = (sh != 0u && (f & CUDA_MOE_SHARED_1X) == 0u) ? 1u : 0u;
	const CudaStageSlice s[] = {
		CUDA_STAGE_SLICE(m->expert_gate, gu * rt * sp->moe_inter * 2u),
		CUDA_STAGE_SLICE(m->expert_up, gu * rt * sp->moe_inter * 2u),
		CUDA_STAGE_SLICE(m->expert_act, rt * sp->moe_inter * 2u),
		CUDA_STAGE_SLICE(m->expert_out, rt * od * 2u),
		CUDA_STAGE_SLICE(m->shared_gu, sf * r * 2u * sp->shared_rows * 2u),
		CUDA_STAGE_SLICE(m->shared_act, sh * r * sp->shared_rows * 2u),
		CUDA_STAGE_SLICE(m->shared_out, sf * r * sp->hidden * 2u),
	};
	return CudaStageAdvance(off, s, CUDA_STAGE_ARRAY_LEN(s), base);
}

static inline uint64_t CudaStagePlaceMoe(
	uint64_t off, CudaStageMoeBuf *m, const CudaStageMoeSpec *sp, uint8_t *base)
{
	return CudaStagePlaceMoeProj(CudaStagePlaceMoeRoute(off, m, sp, base), m, sp, base);
}

static inline uint64_t CudaStagePlaceMlaCore(
	uint64_t off, CudaStageMlaBuf *b, const CudaStageMlaSpec *sp, uint8_t *base)
{
	const uint64_t r = sp->rows;
	const uint64_t w = r * sp->hidden * 2u;
	const uint64_t ql = (sp->flags & CUDA_MLA_QLORA) != 0u ? 1u : 0u;
	const uint64_t qc = sp->q_lora != 0u ? 1u : 0u;
	const uint64_t og = (sp->flags & CUDA_MLA_OGATE) != 0u ? 1u : 0u;
	const CudaStageSlice s[] = {
		CUDA_STAGE_SLICE(b->normed, w),
		CUDA_STAGE_SLICE(b->partial, w),
		CUDA_STAGE_SLICE(b->q_a, ql * r * sp->q_lora * 2u),
		CUDA_STAGE_SLICE(b->q_c, qc * r * sp->q_lora * 2u),
		CUDA_STAGE_SLICE(b->q, r * sp->local_heads * sp->q_dim * 2u),
		CUDA_STAGE_SLICE(b->query, sp->q_bytes),
		CUDA_STAGE_SLICE(b->kv, r * sp->kv_slot * 2u),
		CUDA_STAGE_SLICE(b->gathered, sp->gathered_bytes),
		CUDA_STAGE_SLICE(b->latent, r * sp->local_heads * sp->latent_dim * 2u),
		CUDA_STAGE_SLICE(b->value, r * sp->local_heads * sp->val_dim * 2u),
		CUDA_STAGE_SLICE(b->o_gate, og * r * sp->local_heads * sp->val_dim * 2u),
	};
	return CudaStageAdvance(off, s, CUDA_STAGE_ARRAY_LEN(s), base);
}

static inline uint64_t CudaStagePlaceMlaIdx(
	uint64_t off, CudaStageMlaBuf *b, const CudaStageMlaSpec *sp, uint8_t *base)
{
	const uint64_t r = sp->rows;
	const uint32_t f = sp->flags;
	const uint64_t ix = (f & CUDA_MLA_IDX) != 0u ? 1u : 0u;
	const uint64_t qi = (f & CUDA_MLA_IDX_QIN) != 0u ? 1u : 0u;
	const uint64_t fi = (f & CUDA_MLA_FI_SCORES) != 0u ? 1u : 0u;
	const uint64_t ip = (f & CUDA_MLA_IDX_POS) != 0u ? 1u : 0u;
	const uint64_t ms = (f & CUDA_MLA_MERGED_SEL) != 0u ? 1u : 0u;
	const CudaStageSlice s[] = {
		CUDA_STAGE_SLICE(b->idx_q_in, qi * r * sp->hidden * 2u),
		CUDA_STAGE_SLICE(b->idx_q, ix * r * sp->idx_width * 2u),
		CUDA_STAGE_SLICE(b->idx_k, ix * r * sp->idx_dim * 2u),
		CUDA_STAGE_SLICE(b->idx_weights, ix * r * sp->idx_heads * 4u),
		CUDA_STAGE_SLICE(b->fi_scores, fi * r * sp->idx_heads * 4u),
		CUDA_STAGE_SLICE(b->idx_scores, ix * r * sp->local_cap * 4u),
		CUDA_STAGE_SLICE(b->idx_positions, ip * r * 4u),
		CUDA_STAGE_SLICE(b->idx_bitmaps, ix * CUDA_STAGE_SELECT_CHUNK * sp->bitmap_words * 4u),
		CUDA_STAGE_SLICE(b->selected, ix * sp->sel_elems * 4u),
		CUDA_STAGE_SLICE(b->merged_sel, ms * sp->split_elems * 4u),
		CUDA_STAGE_SLICE(b->split_positions, ix * sp->split_elems * 4u),
		CUDA_STAGE_SLICE(b->split_offsets, ix * r * ((uint64_t)sp->degree + 1u) * 4u),
		CUDA_STAGE_SLICE(b->gather_seq, 4u),
		CUDA_STAGE_SLICE(b->gather_offset, (uint64_t)sp->slots * 4u),
		CUDA_STAGE_SLICE(b->gather_context, (uint64_t)sp->slots * 4u),
		CUDA_STAGE_SLICE(b->send, sp->comm_bytes),
		CUDA_STAGE_SLICE(b->received, sp->comm_bytes),
	};
	return CudaStageAdvance(off, s, CUDA_STAGE_ARRAY_LEN(s), base);
}

static inline uint64_t CudaStagePlaceMla(
	uint64_t off, CudaStageMlaBuf *b, const CudaStageMlaSpec *sp, uint8_t *base)
{
	return CudaStagePlaceMlaIdx(CudaStagePlaceMlaCore(off, b, sp, base), b, sp, base);
}

static inline LmLocalExpertRoutes CudaStageMoeRoutes(
	const CudaStageMoeBuf *m, uint32_t rows, uint32_t top_k, uint32_t local_exp, uint32_t sms)
{
	return (LmLocalExpertRoutes){
		m->group_row_offset, m->route_source_token, m->tile_prefix_up, m->tile_prefix_down,
		rows, rows * top_k, top_k, local_exp, sms != 0u ? sms : 48u
	};
}

static inline uint32_t CudaStageMxfp4Blocks(const CudaStageMxfp4Grid *g, uint32_t *shared_out)
{
	const uint32_t tm = g->max_m * 16u;
	const uint32_t sh = g->stages * tm * 256u + g->stages * 8192u + (g->local_exp + 1u) * 4u;
	uint32_t blks = CudaStagePersistentBlocks(g->sms != 0u ? g->sms : 48u, sh);
	const uint64_t bnd = ((uint64_t)g->routes / tm + g->local_exp) * ((g->out_dim + g->tile_n - 1u) / g->tile_n);
	if ( bnd < blks )
		blks = (uint32_t)bnd;
	*shared_out = sh;
	return blks;
}

static inline int32_t CudaStageLinearRun(const CudaStageFrame *f, const CudaStageLinCall *c)
{
	const SparkStageRunnerStep *step = f->step;
	const uint32_t exact = CudaStageExact(step);
	const bool fp8 = c->mode != 2u && c->scale != 0;
	bool wide = c->rows > 16u;
	if ( c->mode == 1u )
		wide = c->rows > 8u;
	else if ( c->mode == 2u )
		wide = wide || (c->dst_f32 == 0 && c->rows > 8u && c->out_dim >= 4096u);
	else
		wide = wide || (c->rows > 8u && c->out_dim >= 2048u);
	const LmScaleTensor sc = fp8
		? LmScaleTensorBuild(c->scale, LM_SCALE_ENCODING_F32, 1u, c->out_dim, c->in_dim, 1u, CUDA_STAGE_FP8_BLOCK)
		: LmScaleTensorNone();
	return LmLinearDispatchC(
		fp8 ? LM_FMT_FP8 : LM_FMT_BF16, c->weight, sc, c->src, c->dst, c->dst_f32, c->rows, c->in_dim, c->out_dim,
		CudaStagePrefillUnified(step) || (exact == 0u && wide), exact, step->multiprocessors, f->stream);
}

#define CUDA_STAGE_LIN(f, w, s, d, r, in_d, out_d) \
	CudaStageLinearRun((f), &(const CudaStageLinCall){ (w)->weight, (w)->scale, (s), (d), 0, (r), (in_d), (out_d), 0u })
#define CUDA_STAGE_FP8_R8(f, w, s, d, r, in_d, out_d) \
	CudaStageLinearRun((f), &(const CudaStageLinCall){ (w)->weight, (w)->scale, (s), (d), 0, (r), (in_d), (out_d), 1u })
#define CUDA_STAGE_BF16(f, w, s, d, df, r, in_d, out_d) \
	CudaStageLinearRun((f), &(const CudaStageLinCall){ (w), 0, (s), (d), (df), (r), (in_d), (out_d), 2u })

static inline int32_t CudaStageExpertRun(
	const LmLocalExpertRoutes *routes, const CudaStageExpCall *c, SparkGpuStream stream)
{
	uint32_t codec = c->codec;
	if ( codec == 0u )
		codec = c->w->scale != 0 ? SPARK_WEIGHT_CODEC_FP8_E4M3 : SPARK_WEIGHT_CODEC_BF16;
	const LmWeightFormat fmt = LmWeightCodecFormatC(codec);
	const LmScaleTensor sc = codec == SPARK_WEIGHT_CODEC_FP8_E4M3
		? LmScaleTensorBuild(
			c->w->scale, LM_SCALE_ENCODING_F32, routes->local_experts, c->out_dim, c->in_dim, 1u, CUDA_STAGE_FP8_BLOCK)
		: LmWeightCodecScaleTensorC(codec, c->w->scale, routes->local_experts, c->out_dim, c->in_dim);
	const bool can_s = c->total_experts != 0u && c->exact == 0u && LmFormatInfo(fmt).stream_supported != 0u;
	if ( can_s && (c->force_stream || routes->rows >= 32u) )
	{
		const uint64_t num = (uint64_t)routes->routes * routes->local_experts + c->total_experts - 1u;
		const uint32_t el = (uint32_t)(num / c->total_experts);
		const int32_t st = LmStreamGemmGroupedC(
			fmt, c->w->weight, sc, c->src, c->dst, routes->group_row_offset,
			c->is_down != 0u ? 0 : routes->route_source_token, routes->local_experts,
			el > 0u ? el : 1u, c->in_dim, c->out_dim, routes->multiprocessors, stream);
		if ( st != LM_LAUNCH_ERR_SHAPE )
			return st;
	}
	return c->is_down != 0u
		? LmLocalExpertsDownC(fmt, routes, c->w->weight, sc, c->src, c->dst, c->in_dim, c->out_dim, stream, c->exact)
		: LmLocalExpertsUpC(fmt, routes, c->w->weight, sc, c->src, c->dst, c->in_dim, c->out_dim, stream, c->exact);
}

static inline bool CudaStageMoeUpPair(
	const LmLocalExpertRoutes *routes, const CudaStageMoeBuf *m, const CudaStageExpPairSpec *sp, SparkGpuStream stream)
{
	const CudaStageExpCall e1 = {
		sp->w1, sp->src, m->expert_gate, sp->codec, sp->total_experts, sp->hidden, sp->moe_inter,
		0u, sp->exact, sp->force_stream
	};
	const CudaStageExpCall e3 = {
		sp->w3, sp->src, m->expert_up, sp->codec, sp->total_experts, sp->hidden, sp->moe_inter,
		0u, sp->exact, sp->force_stream
	};
	return CudaStageExpertRun(routes, &e1, stream) == LM_LAUNCH_OK &&
		CudaStageExpertRun(routes, &e3, stream) == LM_LAUNCH_OK;
}

static inline bool CudaStageMoeDown(
	const LmLocalExpertRoutes *routes, const CudaStageMoeBuf *m, const CudaStageExpPairSpec *sp, SparkGpuStream stream)
{
	const CudaStageExpCall e2 = {
		sp->w2, m->expert_act, m->expert_out, sp->codec, sp->total_experts, sp->moe_inter, sp->hidden,
		1u, sp->exact, sp->force_stream
	};
	return CudaStageExpertRun(routes, &e2, stream) == LM_LAUNCH_OK;
}

static inline void CudaStageRecordSeqRun(
	CudaStagePrefillScan *x, uint32_t idx, uint32_t seq_id, const uint32_t span[3])
{
	CudaStagePrefillSeqPlan *p = x->plan;
	const uint32_t len = span[1];
	const uint32_t oc = span[2];
	const uint32_t wb = ((x->window != 0u && oc + 1u > x->window) ? (oc + 1u - x->window) : 0u) & ~63u;
	const uint32_t pk = oc > wb ? oc - wb : 0u;
	const uint32_t b0 = wb / x->grain;
	const uint32_t b1 = (oc + x->grain - 1u) / x->grain;
	const uint32_t peerk = pk != 0u ? (((b1 - b0 + x->degree - 1u) / x->degree) * x->grain) : 0u;
	p->seq_id[idx] = seq_id;
	p->row_begin[idx] = span[0];
	p->row_len[idx] = len;
	p->old_ctx[idx] = oc;
	p->win_begin[idx] = wb;
	p->b0[idx] = b0;
	p->prior_off[idx] = p->total_prior;
	p->prior_keys[idx] = pk;
	p->peer_off[idx] = p->total_peer;
	p->peer_keys[idx] = peerk;
	p->total_prior += pk;
	p->total_peer += peerk;
	if ( len > x->max_rows )
		x->max_rows = len;
	if ( pk > x->max_prior )
		x->max_prior = pk;
	if ( peerk > x->max_peer )
		x->max_peer = peerk;
}

static inline bool CudaStageBuildPrefillPlan(
	const SparkStageRunnerStep *step, uint32_t window, SparkKvShard shard, CudaStagePrefillScan *out)
{
	const uint32_t rows = step->rows;
	if ( !CudaStagePrefillWave(step) || step->sequences == 0u || step->sequences > CUDA_STAGE_PREFILL_SEQS )
		return false;
	out->window = window;
	out->grain = shard.grain;
	out->degree = shard.degree;
	if ( step->sequences == 1u && (step->host_positions == 0 || step->host_sequence_of_row == 0) )
	{
		if ( step->gather_context < rows )
			return false;
		CudaStageRecordSeqRun(out, 0u, 0u, (const uint32_t[3]){ 0u, rows, step->gather_context - rows });
		out->plan->count = 1u;
		return true;
	}
	if ( step->host_positions == 0 || step->host_sequence_of_row == 0 )
		return false;
	uint32_t r = 0u;
	uint32_t s = 0u;
	while ( r < rows && s < step->sequences )
	{
		const uint32_t sid = step->host_sequence_of_row[r];
		const uint32_t oc = step->host_positions[r];
		const uint32_t r0 = r++;
		while ( r < rows && step->host_sequence_of_row[r] == sid && step->host_positions[r] == oc + (r - r0) )
			++r;
		CudaStageRecordSeqRun(out, s++, sid, (const uint32_t[3]){ r0, r - r0, oc });
	}
	out->plan->count = s;
	return r == rows && s == step->sequences;
}

static inline bool CudaStagePlanLocalPrefill(
	const CudaStageState *base, const SparkStageRunnerStep *step, SparkKvShard shard,
	const CudaStagePrefillGate *g, CudaStagePrefillScan *sc)
{
	const uint32_t deg = base->tp_degree;
	const uint32_t group = g->heads / g->kv_heads;
	const uint32_t q_first = base->tp_rank * g->local_heads;
	const uint32_t local_kvh = (q_first + g->local_heads - 1u) / group - (q_first / group) + 1u;
	memset(sc->plan, 0, sizeof(*sc->plan));
	if ( local_kvh != 1u || !CudaStageBuildPrefillPlan(step, g->window, shard, sc) )
		return false;
	const uint64_t unit_b = (uint64_t)g->hidden * sizeof(uint16_t);
	const uint64_t buf_cap = (uint64_t)deg * g->record_stride * sizeof(float);
	const uint64_t kv_b = (uint64_t)(2u * g->head_dim) * sizeof(uint16_t);
	const uint32_t a2a = (deg > 1u && sc->plan->total_prior != 0u)
		? (uint32_t)((sc->plan->total_peer * kv_b + unit_b - 1u) / unit_b) : 0u;
	*g->a2a_out = a2a;
	return (uint64_t)deg * a2a * unit_b <= buf_cap && sc->plan->total_prior * kv_b <= buf_cap;
}

static inline SparkStatus CudaStageSyncPriorKv(
	const CudaStageState *base, const CudaStageFrame *f, const LmKvShardView *view,
	const CudaStagePrefillScan *sc, const CudaStageLocalPrefillSpec *sp)
{
	const CudaStagePrefillModel *pm = sp->model;
	const uint32_t deg = base->tp_degree;
	const uint32_t gx = (sc->max_peer + 7u) / 8u;
	const uint64_t stride = (uint64_t)sp->a2a_units * pm->hidden * sizeof(uint16_t);
	const SparkGpuArg pk[10] = {
		SparkGpuArgBuf(view, 56u, 8u), SparkGpuArgP(f->step->sequence_of_row), SparkGpuArgBuf(sc->plan, 2572u, 4u),
		SparkGpuArgU32(sp->local_heads), SparkGpuArgU32(pm->heads / pm->kv_heads), SparkGpuArgU32(1u),
		SparkGpuArgU32(pm->kv_heads), SparkGpuArgU32(pm->head_dim >> 3u), SparkGpuArgU64(stride), SparkGpuArgP(sp->send)
	};
	if ( pm->launch(pm->kids[1], gx, deg, sc->plan->count, 256u, 1u, 0u, f->stream, pk, 10u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkStatus st = CudaStageRound(
		base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, sp->a2a_units, 0u, sp->send, sp->received);
	if ( st != SPARK_STATUS_OK )
		return st;
	const SparkGpuArg up[8] = {
		SparkGpuArgU32(view->shard.degree), SparkGpuArgU32(view->shard.grain), SparkGpuArgP(sp->received),
		SparkGpuArgU64(stride), SparkGpuArgBuf(sc->plan, 2572u, 4u), SparkGpuArgU32(1u),
		SparkGpuArgU32(pm->head_dim >> 3u), SparkGpuArgP(sp->send)
	};
	if ( pm->launch(pm->kids[2], gx, deg, sc->plan->count, 256u, 1u, 0u, f->stream, up, 8u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus CudaStageLoadPriorKv(
	const CudaStageState *base, const CudaStageFrame *f, const LmKvShardView *view,
	const CudaStagePrefillScan *sc, const CudaStageLocalPrefillSpec *sp)
{
	const CudaStagePrefillModel *pm = sp->model;
	if ( sc->plan->total_prior == 0u )
		return SPARK_STATUS_OK;
	if ( base->tp_degree > 1u )
		return CudaStageSyncPriorKv(base, f, view, sc, sp);
	const uint32_t group = pm->heads / pm->kv_heads;
	const uint32_t kv_first = (base->tp_rank * sp->local_heads) / group;
	const SparkGpuArg dr[8] = {
		SparkGpuArgBuf(view, 56u, 8u), SparkGpuArgP(f->step->sequence_of_row), SparkGpuArgBuf(sc->plan, 2572u, 4u),
		SparkGpuArgU32(kv_first), SparkGpuArgU32(1u), SparkGpuArgU32(pm->kv_heads),
		SparkGpuArgU32(pm->head_dim >> 3u), SparkGpuArgP(sp->send)
	};
	if ( pm->launch(pm->kids[0], (sc->max_prior + 7u) / 8u, 1u, sc->plan->count, 256u, 1u, 0u,
			f->stream, dr, 8u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus CudaStageLocalPrefillMerge(
	const CudaStageFrame *f, const CudaStagePrefillScan *sc, const CudaStageLocalPrefillSpec *sp, uint32_t mc)
{
	const CudaStagePrefillModel *pm = sp->model;
	const SparkGpuArg m[13] = {
		SparkGpuArgP(sp->received), SparkGpuArgP(f->step->positions), SparkGpuArgBuf(sc->plan, 2572u, 4u),
		SparkGpuArgP(0), SparkGpuArgU32(f->step->rows), SparkGpuArgU32(sp->local_heads), SparkGpuArgU32(sc->window),
		SparkGpuArgU32(512u), SparkGpuArgU32(mc), SparkGpuArgF32(pm->scale),
		SparkGpuArgU32(0u), SparkGpuArgU32(0u), SparkGpuArgP(sp->merged)
	};
	if ( pm->launch(pm->kids[7], sp->local_heads, sc->max_rows, sc->plan->count, pm->head_dim / 2u, 1u, 0u,
			f->stream, m, 13u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline uint32_t CudaStagePrefillChunks(const CudaStagePrefillSeqPlan *plan)
{
	uint32_t mc = 1u;
	for ( uint32_t i = 0u; i < plan->count; ++i )
	{
		const uint32_t c0 = plan->win_begin[i] / 512u;
		const uint32_t c1 = (plan->old_ctx[i] + plan->row_len[i] - 1u) / 512u + 1u;
		if ( c1 > c0 && c1 - c0 > mc )
			mc = c1 - c0;
	}
	return mc;
}

static inline SparkStatus CudaStageRunLocalPrefill(
	const CudaStageState *base, const CudaStageFrame *f,
	const CudaStagePrefillScan *sc, const CudaStageLocalPrefillSpec *sp)
{
	const CudaStagePrefillModel *pm = sp->model;
	const SparkStatus pst = CudaStageLoadPriorKv(base, f, sc->view, sc, sp);
	if ( pst != SPARK_STATUS_OK )
		return pst;
	const uint32_t group = pm->heads / pm->kv_heads;
	const uint32_t q_first = base->tp_rank * sp->local_heads;
	const uint64_t buf_cap = (uint64_t)base->tp_degree * sp->record_stride * sizeof(float);
	const uint32_t mc = CudaStagePrefillChunks(sc->plan);
	const uint64_t sk_b = (uint64_t)mc * base->max_rows * sp->local_heads * (pm->head_dim + 2u) * sizeof(float);
	const bool sk = mc > 1u && sk_b <= buf_cap;
	const uint32_t zm = sc->plan->count * (sk ? mc : 1u);
	const uint32_t qw = (sp->local_heads * ((sc->max_rows + 63u) / 64u) * zm < f->step->multiprocessors) ? 2u : 4u;
	const uint32_t kid = pm->kids[(qw == 2u ? 3u : 5u) + (sk ? 1u : 0u)];
	const SparkGpuArg a[19] = {
		SparkGpuArgP(sp->query), SparkGpuArgP(sp->send), SparkGpuArgP(sp->kv_cur), SparkGpuArgP(f->step->positions),
		SparkGpuArgBuf(sc->plan, 2572u, 4u), SparkGpuArgU32(f->step->rows), SparkGpuArgU32(sp->local_heads),
		SparkGpuArgU32(q_first), SparkGpuArgU32(group), SparkGpuArgU32(q_first / group), SparkGpuArgU32(sc->window),
		SparkGpuArgF32(pm->scale), SparkGpuArgP(0), SparkGpuArgU32(0u), SparkGpuArgU32(0u),
		SparkGpuArgP(sk ? 0 : sp->merged), SparkGpuArgU32(sk ? 8u : 0u), SparkGpuArgU32(sk ? mc : 1u),
		SparkGpuArgP(sk ? sp->received : 0)
	};
	if ( pm->launch(kid, sp->local_heads, (sc->max_rows + qw * 16u - 1u) / (qw * 16u),
			zm, qw * 32u, 1u, 256u * pm->head_dim, f->stream, a, 19u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return sk ? CudaStageLocalPrefillMerge(f, sc, sp, mc) : SPARK_STATUS_OK;
}

static inline SparkStatus CudaStageGqaShardAttend(
	const CudaStageState *base, const CudaStageFrame *f, const LmKvShardView *view, const CudaStageGqaSpec *sp)
{
	const SparkStageRunnerStep *step = f->step;
	if ( LmGqaShardPartialLaunchC(
			sp->page_slots, sp->page_bytes, sp->slot_bytes, sp->kv_heads, sp->head_dim, sp->val_dim,
			LmKvShardToAnyView(*view), sp->query, sp->heads, step->sequence_of_row, step->context_length,
			step->positions, sp->scale, sp->send, sp->stride, step->rows, f->stream, 0, 0u, 1u, sp->window,
			step->tree != 0u ? step->fork_positions : 0, step->tree != 0u ? step->slot_offsets : 0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageRound(
		base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, sp->units, 0u, sp->send, sp->received);
}

static inline SparkStatus CudaStageMergeChunked(
	const SparkStageRunnerStep *step, const CudaStageIdxMerge *m, SparkGpuStream stream)
{
	const uint32_t *pos = m->pos != 0 ? m->pos : step->positions;
	for ( uint32_t first = 0u; first < m->row_cnt; first += CUDA_STAGE_SELECT_CHUNK )
	{
		const uint32_t cnt = CudaStageMinU32(m->row_cnt - first, CUDA_STAGE_SELECT_CHUNK);
		const uint8_t *src = (const uint8_t *)m->cands + (uint64_t)first * m->keep * LM_INDEX_SHARD_CANDIDATE_BYTES;
		if ( LmIndexSelectMergeLaunchC(
				src, m->rank_stride, m->shard, m->keep, step->sequence_of_row + m->row_off + first,
				step->context_length, pos + m->row_off + first, m->topk, m->topk, cnt,
				m->bitmap_words, m->bitmaps, m->dst_sel + (uint64_t)first * m->topk, m->kv_err, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline void CudaStageIdxCap(
	uint32_t *ctx_cap, uint32_t *loc_cap, uint32_t *bwords, uint32_t tp_deg, uint32_t topk)
{
	uint32_t loc = ((*ctx_cap + tp_deg - 1u) / tp_deg + 63u) / 64u * 64u;
	uint32_t ctx = (*ctx_cap + 63u) / 64u * 64u;
	*loc_cap = loc < topk ? topk : loc;
	*ctx_cap = ctx < topk ? topk : ctx;
	*bwords = LmIndexSelectBitmapWords(*ctx_cap);
}

static inline uint64_t CudaStageIdxCommBytes(
	uint64_t rows, uint64_t deg, uint64_t partial_stride, uint32_t topk)
{
	const uint64_t cand = ((rows + deg - 1u) / deg) * deg * topk * LM_INDEX_SHARD_CANDIDATE_BYTES;
	return CudaStageMaxU64(deg * partial_stride * 4u, cand);
}

static inline uint32_t CudaStageIdxUnits(
	uint32_t max_rows, uint32_t hidden, uint32_t q_elems, uint32_t topk)
{
	const uint64_t unit_b = (uint64_t)hidden * sizeof(uint16_t);
	const uint64_t qb = (uint64_t)max_rows *
		((uint64_t)q_elems * sizeof(uint16_t) + (uint64_t)topk * LM_INDEX_SHARD_CANDIDATE_BYTES);
	return (uint32_t)((qb + unit_b - 1u) / unit_b);
}

static inline uint64_t CudaStageLatentStride(
	uint32_t max_rows, uint32_t local_heads, uint32_t latent_dim, uint32_t hidden)
{
	return CudaStageRecordStride(
		max_rows, (uint64_t)local_heads * LM_LATENT_SHARD_RECORD_FLOATS(latent_dim), hidden);
}

static inline SparkStatus CudaStageLatentGatherAttend(
	const CudaStageFrame *f, const LmKvShardView *kv_view, const CudaStageLatentSpec *sp)
{
	const SparkStageRunnerStep *step = f->step;
	LmKvShardGatherAllView av;
	memset(&av, 0, sizeof(av));
	if ( LmKvShardGatherAllViewInitC(
			&av, sp->page_slots, 1u, kv_view->pages, kv_view->shard,
			(const uint8_t *)sp->gathered_kv, sp->kv_rank_stride, sp->gather_off, sp->gather_ctx) != 0 ||
			LmLatentShardAttendHeadsLaunchC(
				sp->page_slots, sp->page_bytes, sp->slot_bytes, sp->latent_dim, sp->rope_dim,
				LmKvShardGatherAllToAnyView(av), sp->query_src, sp->q_stride, sp->local_heads, sp->local_heads,
				step->sequence_of_row, step->context_length, step->positions, sp->sel, sp->topk, sp->topk,
				sp->scale, sp->send, sp->partial_stride, sp->local_heads, 1u, step->rows, f->stream,
				sp->split_pos, sp->split_off, 4u, 0, 0) != SPARK_GPU_SUCCESS ||
			LmLatentShardMergeLaunchC(
				sp->latent_dim, sp->send, sp->partial_stride, 1u, sp->local_heads, sp->latent_out,
				step->rows, f->stream, 0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus CudaStageLatentShardAttend(
	const CudaStageState *base, const CudaStageFrame *f, const LmKvShardView *kv_view, const CudaStageLatentSpec *sp)
{
	const SparkStageRunnerStep *step = f->step;
	if ( LmLatentShardAttendHeadsLaunchC(
			sp->page_slots, sp->page_bytes, sp->slot_bytes, sp->latent_dim, sp->rope_dim,
			LmKvShardToAnyView(*kv_view), sp->query_src, sp->q_stride, sp->local_heads, sp->total_heads,
			step->sequence_of_row, step->context_length, step->positions, sp->sel, sp->topk, sp->topk,
			sp->scale, sp->send, sp->partial_stride, sp->local_heads, 1u, step->rows, f->stream,
			sp->split_pos, sp->split_off, 4u,
			step->tree != 0u ? step->fork_positions : 0, step->tree != 0u ? step->slot_offsets : 0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkStatus st = CudaStageRound(
		base, f->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
		(uint32_t)(sp->partial_stride / sp->record_unit), 0u, sp->send, sp->received);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( LmLatentShardMergeLaunchC(
			sp->latent_dim, sp->received, sp->partial_stride, base->tp_degree, sp->local_heads,
			sp->latent_out, step->rows, f->stream, sp->sinks) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline void CudaStageAddLin(
	CudaStageTensors *t, const char *name, CudaStageWeight *w, const uint32_t dims[4])
{
	if ( dims[2] != 0u )
		CudaStageTensorsAddFp8Block(t, name, dims[0], dims[1], CUDA_STAGE_FP8_BLOCK, &w->weight, &w->scale, dims[3]);
	else
	{
		w->scale = 0;
		CudaStageTensorsAdd(t, name, "bf16", (uint64_t)dims[0] * dims[1] * 2u, &w->weight, dims[3]);
	}
}

static inline void CudaStageAddExp(
	CudaStageTensors *t, const char *name, CudaStageWeight *w, const uint32_t d[5])
{
	if ( d[0] == SPARK_WEIGHT_CODEC_NVFP4_E2M1 )
	{
		const uint64_t pb = SparkWeightCodecPayloadBytes(d[0], (uint64_t)d[1] * d[2], d[3]);
		CudaStageTensorsAdd(t, name, "nvfp4_e2m1", pb, &w->weight, d[4]);
		const uint64_t sb = SparkWeightCodecScaleBytes(d[0], d[1], d[2], d[3]);
		CudaStageTensorsAddScaled(t, name, ".scale", "ue4m3_f32_global", sb, &w->scale, 0u);
	}
	else if ( d[0] == SPARK_WEIGHT_CODEC_MXFP4_E2M1 )
	{
		const uint64_t pb = SparkWeightCodecPayloadBytes(d[0], (uint64_t)d[1] * d[2], d[3]);
		CudaStageTensorsAdd(t, name, "mxfp4_e2m1", pb, &w->weight, d[4]);
		const uint64_t sb = SparkWeightCodecScaleBytes(d[0], d[1], d[2], d[3]);
		CudaStageTensorsAddScaled(t, name, ".scale", "e8m0", sb, &w->scale, d[4]);
	}
	else if ( d[0] == SPARK_WEIGHT_CODEC_FP8_E4M3 && d[4] != 0u )
	{
		CudaStageTensorsAdd(t, name, "fp8_e4m3", (uint64_t)d[1] * d[2] * d[3], &w->weight, d[4]);
		const uint64_t sb = (uint64_t)d[1] * (d[2] / 128u) * (d[3] / 128u) * 4u;
		CudaStageTensorsAddScaled(t, name, ".scale", "f32", sb, &w->scale, d[4]);
	}
	else
	{
		const uint32_t fp = d[0] == SPARK_WEIGHT_CODEC_FP8_E4M3 ? 1u : 0u;
		CudaStageAddLin(t, name, w, (const uint32_t[4]){ d[1] * d[2], d[3], fp, 0u });
	}
}

static inline void CudaStageAddMoeTriplet(
	CudaStageTensors *t, CudaStageWeight *w1, CudaStageWeight *w3, CudaStageWeight *w2, const uint32_t d[5])
{
	CudaStageAddExp(t, "moe_w1", w1, d);
	CudaStageAddExp(t, "moe_w3", w3, d);
	CudaStageAddExp(t, "moe_w2", w2, (const uint32_t[5]){ d[0], d[1], d[3], d[2], d[4] });
}

static inline SparkStatus CudaStageBindRefusal(SparkStatus status)
{
	SPARK_FAIL(status == SPARK_STATUS_TARGET_MISMATCH ? status : SPARK_STATUS_PARSE_ERROR);
}

static inline void CudaStageResetTaps(int16_t *taps, uint32_t count)
{
	for ( uint32_t i = 0u; i < count; ++i )
		taps[i] = -1;
}

static inline void CudaStageBuildRopeTurns(float *host, uint32_t head_dim, float theta)
{
	const uint32_t half = head_dim / 2u;
	for ( uint32_t p = 0u; p < half; ++p )
	{
		const float inv_f = 1.0f / powf(theta, (float)(2u * p) / (float)head_dim);
		const double turns = (double)inv_f / 6.283185307179586476925286766559;
		host[p] = (float)turns;
		host[half + p] = (float)(turns - (double)host[p]);
	}
}

static inline SparkStatus CudaStageEnsureRope(
	float *dev_turns, const float *host_turns, uint32_t bytes, uint32_t *uploaded, SparkGpuStream stream)
{
	if ( *uploaded != 0u )
		return SPARK_STATUS_OK;
	if ( SparkGpuMemcpyAsync(dev_turns, host_turns, bytes, SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	*uploaded = 1u;
	return SPARK_STATUS_OK;
}

static inline uint32_t CudaStageReportExtra(
	const CudaStageState *st, CudaStageReportField *out, const CudaStageReportField *extra, uint32_t extra_n)
{
	CudaStageReportField report[CUDA_STAGE_MAX_REPORT] = {
		{ "arena_bytes", st->arena_bytes }, { "slots", st->slots }, { "rows", st->max_rows }
	};
	for ( uint32_t i = 0u; i < extra_n && 3u + i < CUDA_STAGE_MAX_REPORT; ++i )
		report[3u + i] = extra[i];
	return CudaStageReportOutN(out, report, 3u + extra_n);
}

static inline SparkStatus CudaStageStepInit(
	const CudaStageState *base, const SparkStageRunnerStep *step, CudaStageFrame *f, void *queue, uint32_t flags)
{
	const SparkStatus st = CudaStageCheckTreeBeginC(step, (flags & CUDA_STEP_RECURRENT) != 0u, 0);
	if ( st != SPARK_STATUS_OK )
		return st;
	const bool bad_r = step->rows == 0u || step->rows > base->max_rows;
	const bool zseq = (flags & CUDA_STEP_ALLOW_ZERO_SEQ) == 0u && step->sequences == 0u;
	const bool bad_s = zseq || step->sequences > base->slots;
	if ( bad_r || bad_s )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	f->step = step;
	f->stream = (SparkGpuStream)queue;
	return SPARK_STATUS_OK;
}

typedef struct CudaStagePlainTensor
{
	const char *suffix;
	uint64_t bytes;
	const void **dst;
} CudaStagePlainTensor;

static inline void CudaStageAddPlain3(
	CudaStageTensors *t, const char *pfx, const char *dtype, const CudaStagePlainTensor items[3])
{
	for ( uint32_t i = 0u; i < 3u; ++i )
		CudaStageTensorsAddScaled(t, pfx, items[i].suffix, dtype, items[i].bytes, items[i].dst, 0u);
}

typedef struct CudaStageMoePackSpec
{
	const char *tag;
	uint32_t tp_degree, tp_rank, hidden, layers, dense_layers, vocab, dense_inter;
	uint32_t heads, experts, top_k, moe_inter, is_fp8;
	uint32_t *local_heads, *local_experts, *expert_first, *dense_rows;
} CudaStageMoePackSpec;

static inline SparkStatus CudaStageExpectMoePack(
	const SparkNamedPack *pack, const CudaStageMoePackSpec *m,
	const CudaStagePackCheck *extra, uint32_t extra_n)
{
	const uint32_t tp = m->tp_degree;
	const bool bad_a = tp == 0u || (m->heads % tp) != 0u || (m->experts % tp) != 0u;
	const bool bad_b = tp == 0u || (m->dense_inter % tp) != 0u || (m->vocab % tp) != 0u;
	if ( bad_a || bad_b || extra_n > 4u )
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	const uint32_t le = m->experts / tp;
	const uint32_t ef = m->tp_rank * le;
	const uint32_t dr = m->dense_inter / tp;
	CudaStagePackCheck checks[17] = {
		{ "tp_degree", tp }, { "tp_rank", m->tp_rank }, { "hidden", m->hidden }, { "layers", m->layers },
		{ "dense_layers", m->dense_layers }, { "vocab_rows", m->vocab / tp }, { "dense_rows", dr },
		{ "experts", m->experts }, { "local_experts", le }, { "expert_first", ef }, { "top_k", m->top_k },
		{ "moe_intermediate", m->moe_inter }, { "is_fp8", m->is_fp8 }
	};
	for ( uint32_t i = 0u; i < extra_n; ++i )
		checks[13u + i] = extra[i];
	const SparkStatus st = CudaStagePackExpectN(m->tag, pack, checks, 13u + extra_n);
	if ( st != SPARK_STATUS_OK )
		return st;
	*m->local_heads = m->heads / tp;
	*m->local_experts = le;
	*m->expert_first = ef;
	*m->dense_rows = dr;
	return SPARK_STATUS_OK;
}

typedef SparkGpuError (*CudaStageRmsPdlFn)(
	uint32_t, uint32_t, uint32_t, size_t, uint32_t, SparkGpuStream,
	const void *, const void *, const void *, uint32_t, uint32_t, float);

typedef struct CudaStageStepNorm
{
	CudaStageRmsPdlFn fn;
	const void *weight;
	void *out;
	uint32_t hidden;
	float eps;
	uint32_t check_launch;
} CudaStageStepNorm;

static inline SparkStatus CudaStageStepBeginNorm(
	const CudaStageState *base, const SparkStageRunnerStep *step, CudaStageFrame *f, void *queue,
	const CudaStageStepNorm *n)
{
	const SparkStatus st = CudaStageStepInit(base, step, f, queue, 0u);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( n->fn(step->rows, 1u, 1u, 0u, 1u, f->stream, step->hidden_bf16, n->weight, n->out,
			n->hidden, n->hidden, n->eps) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return n->check_launch != 0u ? CudaStageLaunched() : SPARK_STATUS_OK;
}
