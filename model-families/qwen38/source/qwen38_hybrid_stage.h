#pragma once

#include "sparkpipe/spark_stage_family_dry.h"
#include "inference/kernels/linear_attn.h"
#include "sparkpipe/spark_qwen38_family.h"
#include "skl2_qwen38_embedded.h"
#include "qwen38_hybrid_perf_helpers.h"

#define QH_THREADS 256u
#define QH_SCALE_K 128u
#define QH_PREFILL_MAX_SEQS 64u
#define QH_GQA_MAX_SPLITS 12u
#define QH_VERIFY_INVARIANT_SEQS 8u
#define QH_MOE_LANE_ROWS 1024u
#define QH_MAX_LAYERS 128u
#define QH_MAX_ATTN_LAYERS 32u
#define QH_PLE_HISTORY 4u

typedef struct QwenHybridConfig
{
	uint32_t tp_degree, hidden, layers, vocab, period, phase,
		gdn_key_heads, gdn_value_heads, heads, kv_heads, head_dim, rope_dim,
		page_slots, verify_rows, experts, local_experts, top_k, moe_inter, shared_rows,
		streams, hc_low_rank, ple_layer, ple_orders, ple_heads_per_order, ple_head_dim, ple_conv, ple_dilation, ple_eos,
		index_heads, index_dim, index_budget, index_ratio, expert_codec, ple_table_codec,
		rank_heads, moe, gdn_sigmoid_gate, rope_rounded_terms, tied_head;
	float rope_theta;
	const char *tag, *name, *dump_env, *report_tag;
} QwenHybridConfig;

#define QwenIsAttn(c, i) StageIsPeriod(c, i)
#define QwenAttnLayers(c) ((c)->layers / (c)->period)
static inline uint32_t QwenGdnLayers(const QwenHybridConfig *c)
{
	return StageNonPeriod(c, QwenAttnLayers(c));
}
static inline uint32_t QwenQWidth(const QwenHybridConfig *c)
{
	return ((c)->heads * (c)->head_dim);
}
static inline uint32_t QwenKvWidth(const QwenHybridConfig *c)
{
	return ((c)->kv_heads * (c)->head_dim);
}
#define QwenQkvWidth(c) (2u * QwenQWidth(c) + 2u * QwenKvWidth(c))
#define QwenIsHyper(c) ((c)->streams > 1u)
static inline uint32_t QwenResidual(const QwenHybridConfig *c)
{
	return ((c)->streams * (c)->hidden);
}
#define QwenIsPle(c) ((c)->ple_layer < (c)->layers)
static inline uint32_t QwenPleColumns(const QwenHybridConfig *c)
{
	return ((c)->ple_orders * (c)->ple_heads_per_order);
}
#define QwenPleSpan(c) (((c)->ple_conv - 1u) * (c)->ple_dilation + 1u)
#define QwenIsIndexer(c) ((c)->index_heads > 0u)
#define QwenIndexWidth(c) (((c)->index_heads + 1u) * (c)->index_dim)
static inline uint32_t QwenIndexBlocks(const QwenHybridConfig *c)
{
	return ((c)->index_budget / (c)->index_ratio);
}
#define QwenIndexTail(c) ((c)->index_ratio - 1u)
#define QwenTreeVerify(c) (!QwenIsPle(c) && !QwenIsIndexer(c) && (c)->verify_rows != 0u)
#define QwenKvSlotBytes(c) (4u * QwenKvWidth(c))
#define QwenIndexPageSlots(c) ((c)->index_ratio ? (c)->page_slots / (c)->index_ratio : 0u)
static inline uint32_t QwenLaneBucket(uint32_t x)
{
	if ( x >= 32u ) return 2u;
	return x >= 16u ? 1u : 0u;
}
static inline uint32_t QwenHiddenBucket(uint32_t h)
{
	if ( h <= 2048u ) return 0u;
	return h <= 4096u ? 1u : 2u;
}
#define QwenExact(step) ((!(step)->commit && (step)->sequences < QH_VERIFY_INVARIANT_SEQS) ? 1u : 0u)
static inline uint32_t QwRowBucket(uint32_t rows)
{
	if ( rows <= 4u ) return 0u;
	if ( rows <= 8u ) return 1u;
	return rows <= 16u ? 2u : 3u;
}

typedef struct QwenHybridLayer
{
	const uint8_t *mix_weight, *out_weight, *ffn_gate_up, *ffn_down;
	const uint8_t *moe_w1, *moe_w1_scale, *moe_w3, *moe_w3_scale, *moe_w2, *moe_w2_scale;
	const void *mix_scale, *out_scale, *ffn_gate_up_scale, *ffn_down_scale;
	float *gdn_a_log, *gdn_dt_bias, *q_norm, *k_norm, *input_norm, *post_norm;
	float *hc_norm[2], *index_q_norm, *index_k_norm;
	const uint16_t *gdn_ba, *gdn_conv, *gdn_norm, *moe_router, *moe_shared_gate_up, *moe_shared_down, *moe_shared_gate;
	const uint16_t *hc_down[2], *hc_up[2], *hc_inject[2], *index_qk;
	uint32_t recurrent_index, kv_index;
} QwenHybridLayer;

typedef struct QwenHybridState
{
	CudaStagePackStateC pack;
	const char *linear_kind;
	uint32_t linear_codec, linear_bytes, ffn_rows, expert_first, gdn_heads,
		gdn_qk, gdn_v, gdn_channels, attn_rows, attn_width;
	uint64_t gdn_state_bytes, gdn_window_bytes, record_stride, tap_stride, ple_window_bytes, split_gqa_floats;
	QwenHybridLayer layers[QH_MAX_LAYERS];
	FILE *dump;
	int16_t tap_output[QH_MAX_LAYERS];
	uint16_t *dump_rows, *tap_slab;
	uint32_t *dump_positions;
	uint16_t *normed, *partial, *residual;
	float *hc_inject;
	uint32_t *row_lane, *row_ordinal;
	uint8_t *gdn_state;
	uint16_t *gdn_window;
	float *gdn_snapshots;
	uint16_t *replay_qkv, *replay_ba, *replay_ple, *replay_index, *ple_window;
	int32_t *ple_history;
	uint16_t *index_tail;
	uint16_t *router_logits;
	float *router_probs;
	uint32_t *route_expert, *route_global;
	float *route_weight;
	uint32_t *group_row_offset, *route_packed_row, *route_source_token, *packed_expert,
		*tile_prefix_up, *tile_prefix_down;
	float *packed_weight;
	uint16_t *expert_gate, *expert_up, *expert_act, *expert_out;
	uint16_t *shared_gate_up, *shared_act, *shared_out, *shared_logit;
	uint16_t *gate_up, *intermediate;
	uint16_t *qkv, *z, *gdn_qkvz;
	uint16_t *ba, *value, *query_heads, *key_heads;
	float *retention, *write_gate;
	uint16_t *mixed;
	uint16_t *attn_local, *attn_gathered, *attn_query;
	float *send, *received;
	uint16_t *merged, *merged_gate, *index_qk, *index_query, *index_key;
	float *index_scores;
	uint32_t *index_local_selected;
	uint64_t *index_candidates, *index_gathered;
	uint32_t *index_mask;
	uint16_t *hc_normed, *hc_low, *hc_up;
	int64_t *ple_ids;
	uint16_t *ple_embed, *ple_key, *ple_query, *ple_value, *ple_gated, *ple_conv_in, *ple_conv_out;
	float *final_hc_norm, *ple_norm_key, *ple_norm_query, *ple_norm_conv, *ple_table_scale;
	const uint16_t *final_hc_down, *final_hc_up, *ple_key_weight, *ple_value_weight, *ple_conv_weight;
	const uint8_t *ple_table;
	const int64_t *ple_multipliers, *ple_vocab_sizes, *ple_offsets;
	uint32_t ple_table_first, ple_table_rows, max_positions, index_local_stride,
		index_global_stride, index_mask_words, hc_pending_inject;
	LmKvShardView index_views[QH_MAX_ATTN_LAYERS], kv_views[QH_MAX_ATTN_LAYERS];
} QwenHybridState;

static_assert(offsetof(QwenHybridState, index_tail) - offsetof(QwenHybridState, normed) == 15u * sizeof(void *),
	"pers span");
static_assert(offsetof(QwenHybridState, shared_logit) - offsetof(QwenHybridState, router_logits)
	== 19u * sizeof(void *), "fm span");
static_assert(offsetof(QwenHybridState, intermediate) - offsetof(QwenHybridState, gate_up) == 1u * sizeof(void *),
	"fd span");
static_assert(offsetof(QwenHybridState, z) - offsetof(QwenHybridState, qkv) == 1u * sizeof(void *), "gq span");
static_assert(offsetof(QwenHybridState, mixed) - offsetof(QwenHybridState, ba) == 6u * sizeof(void *), "gr span");
static_assert(offsetof(QwenHybridState, index_mask) - offsetof(QwenHybridState, attn_local) == 14u * sizeof(void *),
	"ag span");
static_assert(offsetof(QwenHybridState, ple_conv_out) - offsetof(QwenHybridState, hc_normed) == 10u * sizeof(void *),
	"hp span");

typedef struct QwenPrefillSeqPlan
{
	uint32_t count, total_prior, total_peer;
	uint32_t seq_id[QH_PREFILL_MAX_SEQS], row_begin[QH_PREFILL_MAX_SEQS], row_len[QH_PREFILL_MAX_SEQS],
		old_ctx[QH_PREFILL_MAX_SEQS];
	uint32_t prior_off[QH_PREFILL_MAX_SEQS], peer_off[QH_PREFILL_MAX_SEQS], peer_keys[QH_PREFILL_MAX_SEQS];
} QwenPrefillSeqPlan;

typedef struct QwenBf16Part
{
	const uint16_t *weight;
	uint16_t *output;
	uint32_t out_dim, first_block;
} QwenBf16Part;

typedef struct QwenBf16MultiArgs
{
	QwenBf16Part part[3];
	uint32_t count, total_blocks;
	const uint16_t *activation;
	uint32_t rows, input_dim;
} QwenBf16MultiArgs;

static_assert(sizeof(QwenPrefillSeqPlan) == 1804u, "QwenPrefillSeqPlan matches skl2 blob[1804, 4]");
static_assert(sizeof(QwenBf16MultiArgs) == 96u, "QwenBf16MultiArgs matches skl2 blob[96, 8]");

typedef StageStepFrame QwenHybridFrame;

#define QwenBase(s) (&(s)->pack.base)
#define QwenBaseC(s) StageBaseC(s)
#define QwenCfg(s) StageCfg(QwenHybridConfig, s)

static inline int32_t QwExactMulti(QwenBf16MultiArgs args, SparkGpuStream st)
{
	uint32_t rows = args.rows, tn = rows <= 8u ? 16u : (rows <= 16u ? 8u : 4u), blk = 0u;
	for ( uint32_t i = 0u; i < args.count; ++i )
	{
		LmWeightPrefetchNote(st, args.part[i].weight, (uint64_t)args.part[i].out_dim * args.input_dim * 2u);
		args.part[i].first_block = blk;
		blk += (args.part[i].out_dim + tn - 1u) / tn;
	}
	args.total_blocks = blk;
	static const uint32_t kIds[4] = {
		QWENSKL2_qwen_exact_bf16_multi_w1x4_r4_n4, QWENSKL2_qwen_exact_bf16_multi_w2x4_r4_n4,
		QWENSKL2_qwen_exact_bf16_multi_w4x2_r4_n4, QWENSKL2_qwen_exact_bf16_multi_w4x2_r8_n2
	};
	const SparkGpuArg a[1] = { SGB(&args, 96u, 8u) };
	uint32_t gy = rows <= 16u ? 1u : (rows + 31u) / 32u;
	return QwenSkl2LaunchArgs(kIds[QwRowBucket(rows)], SLA2(blk, gy, rows <= 4u ? 128u : 256u, st, a, 1u))
		== SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t QwMultiOrSkinny(
	const QwenBf16Part *parts, uint32_t cnt, const uint16_t *act, const uint32_t rke[3], SparkGpuStream st)
{
	if ( rke[0] >= 2u && rke[0] <= 32u && rke[1] >= 256u && (rke[1] & 7u) == 0u )
	{
		QwenBf16MultiArgs args;
		memset(&args, 0, sizeof(args));
		for ( uint32_t i = 0u; i < cnt; ++i ) args.part[i] = parts[i];
		args.count = cnt;
		args.activation = act;
		args.rows = rke[0];
		args.input_dim = rke[1];
		return QwExactMulti(args, st);
	}
	LmSkinnyDenseTarget t[4];
	for ( uint32_t i = 0u; i < cnt; ++i )
		t[i] = StageBf16TgtStride(parts[i].weight, parts[i].output, parts[i].out_dim);
	return LmSkinnyDenseMultiC(
		LM_FMT_BF16, t, cnt, act, rke[0], rke[1], st, rke[2], 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u);
}

typedef struct QwProjReq
{
	LmWeightFormat fmt;
	const void *w;
	const float *sc_rows;
	const uint16_t *src;
	uint16_t *dst;
	uint32_t rows, K, N, exact, sms;
	SparkGpuStream st;
	bool force_s;
} QwProjReq;

static inline int32_t QwRunProj(const QwProjReq *p)
{
	if ( p->fmt == LM_FMT_BF16 )
	{
		bool use_mma = p->force_s || (!p->exact && p->rows >= LM_SKINNY_ROWS_WIDE);
		if ( use_mma && (p->K % 64u) == 0u && (p->N & 1u) == 0u )
		{
			const QwenMmaDesc md = { (const uint16_t *)p->w, p->src, p->dst, p->rows, p->K, p->N, p->sms, p->st };
			int32_t st = QwenBf16MmaRun(&md);
			if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
		}
		bool ex_r = !use_mma && p->rows >= 2u && p->rows <= 32u;
		if ( ex_r && p->K >= 256u && (p->K & 7u) == 0u && p->N > 384u )
		{
			QwenBf16MultiArgs args;
			memset(&args, 0, sizeof(args));
			args.part[0] = (QwenBf16Part){ (const uint16_t *)p->w, p->dst, p->N, 0u };
			args.count = 1u;
			args.activation = p->src;
			args.rows = p->rows;
			args.input_dim = p->K;
			return QwExactMulti(args, p->st);
		}
	}
	const LmScaleTensor sc = p->sc_rows
		? LmScaleTensorBuild(p->sc_rows, LM_SCALE_ENCODING_F32, 1u, p->N, p->K, 1u, QH_SCALE_K)
		: LmScaleTensorNone();
	return LmLinearDispatchC(
		p->fmt, p->w, sc, p->src, p->dst, 0, p->rows, p->K, p->N, p->force_s, p->exact, p->sms, p->st);
}

#define QwenProject(fmt, w, scr, src, dst, rows, K, N, exact, sms, st, fs) \
	QwRunProj(&(QwProjReq){ (fmt), (w), (scr), (src), (dst), (rows), (K), (N), (exact), (sms), (st), (fs) })

typedef struct QwLinReq
{
	const QwenHybridState *s;
	const uint8_t *w;
	const void *sc;
	const uint16_t *src;
	uint16_t *dst;
	uint32_t rows, K, N, exact, sms;
	SparkGpuStream st;
	bool force_s;
} QwLinReq;

static inline int32_t QwRunLinear(const QwLinReq *p)
{
	if ( p->s->linear_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 )
	{
		return LmLinearDispatchC(
			LM_FMT_NVFP4, p->w, LmWeightCodecScaleTensorC(p->s->linear_codec, p->sc, 1u, p->N, p->K),
			p->src, p->dst, 0, p->rows, p->K, p->N, p->force_s, p->exact, p->sms, p->st);
	}
	bool fp8 = p->s->linear_bytes == 1u;
	return QwenProject(
		fp8 ? LM_FMT_FP8 : LM_FMT_BF16, p->w, fp8 ? (const float *)p->sc : 0,
		p->src, p->dst, p->rows, p->K, p->N, p->exact, p->sms, p->st, p->force_s);
}

#define QwenLinear(s, w, sc, src, dst, rows, K, N, exact, sms, st, fs) \
	QwRunLinear(&(QwLinReq){ (s), (w), (sc), (src), (dst), (rows), (K), (N), (exact), (sms), (st), (fs) })

#include "qwen38_hybrid_gdn.h"
#include "qwen38_hybrid_attn_helpers.h"
#include "qwen38_hybrid_moe_helpers.h"
#include "qwen38_hybrid_ple.h"

static inline SparkStatus QwenDumpLayer(
	QwenHybridState *s, uint32_t layer, const QwenHybridFrame *f,
	const uint16_t *hidden, const uint16_t *partial)
{
	const QwenHybridConfig *c = QwenCfg(s);
	const SparkStageRunnerStep *step = f->step;
	bool hyper = QwenIsHyper(c);
	uint32_t width = (hyper && layer != 0xffffffffu) ? QwenResidual(c) : c->hidden;
	uint32_t header[4] = { hyper ? 0x484c5751u : 0x444c5751u, layer, step->rows, width };
	uint64_t vals = (uint64_t)step->rows * width,
		parts = (uint64_t)step->rows * c->hidden;
	STG_REQ(SparkGpuStreamSynchronize(f->stream) == SPARK_GPU_SUCCESS, SPARK_STATUS_IO_ERROR);
	STG_REQ(SparkGpuMemcpy(
		s->dump_positions, step->positions, (size_t)step->rows * sizeof(uint32_t),
		SPARK_GPU_COPY_DEVICE_TO_HOST) == SPARK_GPU_SUCCESS, SPARK_STATUS_IO_ERROR);
	STG_REQ(SparkGpuMemcpy(
		s->dump_rows, hidden, (size_t)vals * sizeof(uint16_t),
		SPARK_GPU_COPY_DEVICE_TO_HOST) == SPARK_GPU_SUCCESS, SPARK_STATUS_IO_ERROR);
	if ( partial )
	{
		STG_REQ(SparkGpuMemcpy(
			s->dump_rows + vals, partial, (size_t)parts * sizeof(uint16_t),
			SPARK_GPU_COPY_DEVICE_TO_HOST) == SPARK_GPU_SUCCESS, SPARK_STATUS_IO_ERROR);
	}
	else memset(s->dump_rows + vals, 0, (size_t)parts * sizeof(uint16_t));
	fwrite(header, sizeof(uint32_t), hyper ? 4u : 3u, s->dump);
	fwrite(s->dump_positions, sizeof(uint32_t), step->rows, s->dump);
	if ( hyper && layer == 0xffffffffu )
	{
		STG_REQ(step->token_ids && SparkGpuMemcpy(
			s->dump_positions, step->token_ids, (size_t)step->rows * sizeof(uint32_t),
			SPARK_GPU_COPY_DEVICE_TO_HOST) == SPARK_GPU_SUCCESS, SPARK_STATUS_IO_ERROR);
		fwrite(s->dump_positions, sizeof(uint32_t), step->rows, s->dump);
	}
	fwrite(s->dump_rows, sizeof(uint16_t), (size_t)(vals + parts), s->dump);
	fflush(s->dump);
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwCheckStepBegin(const QwenHybridState *s, const SparkStageRunnerStep *step)
{
	const CudaStageState *base = QwenBaseC(s);
	const QwenHybridConfig *c = QwenCfg(s);
	STG_REQ(step->rows && step->rows <= base->max_rows && step->sequences <= base->slots,
		SPARK_STATUS_CAPACITY_EXCEEDED);
	STG_REQ(step->commit || step->rows <= c->verify_rows, SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( !step->commit )
	{
		STG_REQ(!QwenGdnLayers(c) || (s->replay_qkv && s->replay_ba), SPARK_STATUS_UNSUPPORTED);
		STG_REQ((!QwenIsPle(c) || s->replay_ple) && (!QwenIsIndexer(c) || s->replay_index),
			SPARK_STATUS_UNSUPPORTED);
	}
	if ( step->tree )
	{
		STG_REQ(QwenTreeVerify(c) && !step->commit && step->sequences == 1u, SPARK_STATUS_UNSUPPORTED);
		STG_REQ(s->gdn_snapshots && step->slots && step->fork_positions, SPARK_STATUS_UNSUPPORTED);
		STG_REQ(step->slot_offsets && step->parent_rows, SPARK_STATUS_UNSUPPORTED);
		STG_REQ(step->state_loads && step->state_saves, SPARK_STATUS_UNSUPPORTED);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenStepBegin(
	void *model, const SparkStageRunnerStep *step, void *frame_void, void *queue)
{
	QwenHybridState *s = (QwenHybridState *)model;
	QwenHybridFrame *f = (QwenHybridFrame *)frame_void;
	const QwenHybridConfig *c = QwenCfg(s);
	SparkGpuStream st = (SparkGpuStream)queue;
	STG_OK(QwCheckStepBegin(s, step));
	s->hc_pending_inject = 0u;
	f->step = step;
	f->stream = st;
	if ( s->dump )
	{
		SparkGpuCaptureStatus cap = SPARK_GPU_CAPTURE_STATUS_NONE;
		STG_REQ(SparkGpuStreamIsCapturing(st, &cap) == SPARK_GPU_SUCCESS && cap == SPARK_GPU_CAPTURE_STATUS_NONE,
			SPARK_STATUS_UNSUPPORTED);
		STG_OK(QwenDumpLayer(s, 0xffffffffu, f, step->hidden_bf16, 0));
	}
	if ( !QwenIsHyper(c) ) return SPARK_STATUS_OK;
	STG_GPU(QwenSkl2_hc_expand_streams_256(S2D(LmVecBlocksC(c->hidden, QH_THREADS), step->rows, st), step->hidden_bf16,
		s->residual, c->streams, c->hidden, step->rows));
	if ( QwenIsPle(c) || QwenIsIndexer(c) )
	{
		STG_GPU(QwenSkl2_ngram_row_lanes_256(S1D(step->sequences, st), step->sequence_row_begin, step->sequence_row_indices,
			s->row_lane, s->row_ordinal));
	}
	return CudaStageLaunched();
}

static inline SparkStatus QwTapLayer(QwenHybridState *s, const QwenHybridFrame *f, uint32_t index)
{
	if ( !s->tap_slab || s->tap_output[index] < 0 ) return SPARK_STATUS_OK;
	const QwenHybridConfig *c = QwenCfg(s);
	uint32_t rows = f->step->rows;
	uint16_t *dst = s->tap_slab + (uint64_t)f->step->dispatch_row_offset * s->tap_stride +
		(uint64_t)s->tap_output[index] * c->hidden;
	uint32_t gx = LmGridBlocksC(c->hidden, QH_THREADS);
	if ( QwenIsHyper(c) )
	{
		if ( s->hc_pending_inject )
		{
			s->hc_pending_inject = 0u;
			STG_OK(QwenHcInject(s, rows, f->stream));
		}
		STG_GPU(NormSkl2_lm_stream_mean_rows_pdl(S2D(gx, rows, f->stream), s->residual, dst, rows, c->streams, c->hidden,
			s->tap_stride));
		return SPARK_STATUS_OK;
	}
	STG_GPU(NormSkl2_lm_add_rows_strided_pdl_bf16x8(S2D(gx, rows, f->stream), f->step->hidden_bf16, s->partial, dst, rows,
		c->hidden, s->tap_stride));
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwRunSublayer(
	QwenHybridState *s, const QwenHybridFrame *f, const QwenHybridLayer *l, uint32_t index, uint32_t part)
{
	const QwenHybridConfig *c = QwenCfg(s);
	if ( QwenIsHyper(c) )
	{
		const QwHcReq hr = { l->hc_norm[part], l->hc_down[part], l->hc_up[part], l->hc_inject[part], s->normed };
		STG_OK(QwHcPre(s, f, &hr));
	}
	else STG_OK(QwenRmsNorm(s, f, part == 0u ? l->input_norm : l->post_norm, part || index));
	if ( part == 1u ) STG_OK(QwenFfn(s, f, l));
	else STG_OK(QwenIsAttn(c, index) ? QwenAttention(s, f, l) : QwenGdn(s, f, l));
	if ( c->tp_degree > 1u ) STG_OK(CudaStageAllReduceSum(QwenBaseC(s), f->stream, s->partial, f->step->rows));
	if ( QwenIsHyper(c) )
	{
		if ( !s->dump ) s->hc_pending_inject = 1u;
		else STG_OK(QwenHcInject(s, f->step->rows, f->stream));
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenStepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	QwenHybridState *s = (QwenHybridState *)model;
	const QwenHybridFrame *f = (const QwenHybridFrame *)frame_void;
	const QwenHybridConfig *c = QwenCfg(s);
	const QwenHybridLayer *l = &s->layers[index];
	(void)queue;
	if ( QwenIsHyper(c) && QwenIsPle(c) && index == c->ple_layer ) STG_OK(QwenPle(s, f));
	STG_OK(QwRunSublayer(s, f, l, index, 0u));
	STG_OK(QwRunSublayer(s, f, l, index, 1u));
	if ( s->dump )
		STG_OK(QwenDumpLayer(s, index, f, QwenIsHyper(c) ? s->residual : f->step->hidden_bf16, s->partial));
	STG_OK(QwTapLayer(s, f, index));
	CudaStageLayerDone(QwenBaseC(s), index);
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenStepEnd(void *model, void *frame_void, SparkStatus status, void *queue)
{
	QwenHybridState *s = (QwenHybridState *)model;
	const QwenHybridFrame *f = (const QwenHybridFrame *)frame_void;
	const QwenHybridConfig *c = QwenCfg(s);
	(void)queue;
	STG_OK(status);
	if ( QwenIsHyper(c) )
	{
		const QwHcReq hr = { s->final_hc_norm, s->final_hc_down, s->final_hc_up, 0, f->step->hidden_bf16 };
		return QwHcPre(s, f, &hr);
	}
	uint64_t width = (uint64_t)f->step->rows * c->hidden;
	STG_GPU(NormSkl2_add_elements_pdl_exact_bf16x8(S1D(LmVecBlocksC(width, QH_THREADS), f->stream), f->step->hidden_bf16,
		s->partial, width));
	return CudaStageLaunched();
}

CUDA_STAGE_DEFINE_STEP(
	QwenStep, QwenStepBegin, QwenStepLayer, QwenStepEnd, QwenHybridFrame,
	QwenCfg((const QwenHybridState *)model)->layers)

static inline uint64_t QwPlanPersistent(QwenHybridState *s, uint8_t *base_ptr, uint32_t lane)
{
	const CudaStageState *base = QwenBaseC(s);
	const QwenHybridConfig *c = QwenCfg(s);
	uint64_t rows = base->max_rows, slots = !lane ? base->slots : 0u, rep = !lane ? c->verify_rows : 0u,
		width = rows * c->hidden * 2u;
	uint64_t rw = QwenResidual(c), gl = QwenGdnLayers(c), al = QwenAttnLayers(c);
	bool hyper = QwenIsHyper(c), ple = QwenIsPle(c), row_meta = ple || QwenIsIndexer(c);
	uint64_t snap = (rep && QwenTreeVerify(c))
		? LmDeltaRuleSnapshotBytes(s->gdn_heads, QH_KEY_DIM, QH_VALUE_DIM) : 0u;
	uint64_t pers[16] = {
		width, width, hyper ? rows * rw * 2u : 0u, hyper ? rows * c->streams * 4u : 0u,
		row_meta ? rows * 4u : 0u, row_meta ? rows * 4u : 0u,
		gl * slots * s->gdn_state_bytes, gl * slots * s->gdn_window_bytes, snap,
		gl * rep * s->gdn_channels * 2u, gl * rep * 2u * s->gdn_heads * 2u,
		ple ? rep * rw * 2u : 0u, al * rep * c->index_dim * 2u,
		slots * s->ple_window_bytes, ple ? slots * QH_PLE_HISTORY * 4u : 0u,
		al * slots * QwenIndexTail(c) * c->index_dim * 2u
	};
	return StageAlignCursor(StagePlaceSpan(s, offsetof(QwenHybridState, normed), pers, 16u, base_ptr));
}

static inline uint64_t QwPlanFfnGdn(QwenHybridState *s, uint8_t *sb)
{
	const QwenHybridConfig *c = QwenCfg(s);
	uint64_t rows = QwenBaseC(s)->max_rows,
		width = rows * c->hidden * 2u;
	uint64_t scr = 0u;
	if ( c->moe )
	{
		uint64_t routes = rows * c->top_k,
			grps = (c->local_experts + 2u) * 4u;
		bool nv4_a = (c->hidden % 128u) == 0u && (c->moe_inter % 128u) == 0u,
			fnv = c->expert_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 && nv4_a;
		bool wt = c->experts <= LM_TOPK_WARP_PER_LANE * LM_WARP_LANES;
		uint64_t gu_el = fnv ? 0u : routes * c->moe_inter * 2u;
		uint64_t fm[20] = {
			rows * c->experts * 2u, rows * (wt ? 0u : c->experts) * 4u,
			routes * 4u, routes * 4u, routes * 4u, grps, routes * 4u, routes * 4u,
			routes * 4u, grps, grps, routes * 4u, gu_el, gu_el,
			routes * c->moe_inter * 2u, routes * c->hidden * 2u,
			rows * 2u * c->shared_rows * 2u, rows * c->shared_rows * 2u, width, rows * 2u
		};
		scr = StagePlaceSpan(s, offsetof(QwenHybridState, router_logits), fm, 20u, sb);
	}
	else
	{
		uint64_t fd[2] = { rows * 2u * s->ffn_rows * 2u, rows * s->ffn_rows * 2u };
		scr = StagePlaceSpan(s, offsetof(QwenHybridState, gate_up), fd, 2u, sb);
	}
	return scr;
}

static inline uint64_t QwPlanGdn(QwenHybridState *s, uint8_t *sb)
{
	uint64_t rows = QwenBaseC(s)->max_rows, hk = rows * s->gdn_heads * QH_KEY_DIM;
	uint64_t gq[2] = { rows * s->gdn_channels * 2u, rows * s->gdn_v * 2u };
	uint64_t gqz[1] = { rows * (s->gdn_channels + s->gdn_v) * 2u };
	uint64_t ga = StagePlaceSpan(s, offsetof(QwenHybridState, qkv), gq, 2u, sb), gq_al = StageAlignCursor(ga);
	bool sep = s->linear_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1;
	uint64_t gb = StagePlaceSpan(s, offsetof(QwenHybridState, gdn_qkvz), gqz, 1u, (sep && sb) ? sb + gq_al : sb),
		gh = StageAlignCursor(sep ? gq_al + gb : (ga > gb ? ga : gb));
	uint64_t gr[7] = {
		rows * 2u * s->gdn_heads * 2u, rows * s->gdn_v * 2u, hk * 2u, hk * 2u,
		hk * 4u, rows * s->gdn_heads * 4u, rows * s->gdn_v * 2u
	};
	return gh + StagePlaceSpan(s, offsetof(QwenHybridState, ba), gr, 7u, sb ? sb + gh : 0);
}

static inline uint64_t QwPlanAttn(QwenHybridState *s, uint8_t *sb)
{
	const CudaStageState *base = QwenBaseC(s);
	const QwenHybridConfig *c = QwenCfg(s);
	uint64_t rows = base->max_rows, ib = QwenIndexBlocks(c), deg_rec = (uint64_t)base->tp_degree * s->record_stride,
		sf = deg_rec > s->split_gqa_floats ? deg_rec : s->split_gqa_floats, m = c->tp_degree > 1u ? 1u : 0u;
	uint64_t ag[15] = {
		rows * s->attn_rows * 2u, m * rows * QwenQkvWidth(c) * 2u,
		rows * QwenQWidth(c) * 2u, sf * 4u, m * deg_rec * 4u,
		rows * s->attn_width * 2u, m * rows * s->attn_width * 2u
	};
	if ( QwenIsIndexer(c) )
	{
		ag[7] = rows * QwenIndexWidth(c) * 2u;
		ag[8] = rows * c->index_heads * c->index_dim * 2u;
		ag[9] = rows * c->index_dim * 2u;
		ag[10] = rows * s->index_local_stride * 4u;
		ag[11] = rows * ib * 4u;
		ag[12] = rows * ib * 8u;
		ag[13] = (uint64_t)base->tp_degree * rows * ib * 8u;
		ag[14] = rows * s->index_mask_words * 4u;
	}
	return StagePlaceSpan(s, offsetof(QwenHybridState, attn_local), ag, 15u, sb);
}

static inline uint64_t QwPlanHcPle(QwenHybridState *s, uint8_t *sb)
{
	const QwenHybridConfig *c = QwenCfg(s);
	uint64_t rows = QwenBaseC(s)->max_rows, width = rows * c->hidden * 2u, rw = QwenResidual(c);
	uint64_t hp[11] = { 0 };
	if ( QwenIsHyper(c) )
	{
		hp[0] = rows * rw * 2u;
		hp[1] = rows * c->hc_low_rank * 2u;
		hp[2] = rows * rw * 2u;
	}
	if ( QwenIsPle(c) )
	{
		bool fple = (c->hidden & 7u) == 0u && c->hidden <= QH_THREADS * LM_RMS_NORM_STAGED;
		uint64_t prw = rows * rw * 2u;
		hp[3] = rows * QwenPleColumns(c) * 8u;
		hp[4] = width;
		hp[5] = prw;
		hp[6] = fple ? 0u : prw;
		hp[7] = width;
		hp[8] = prw;
		hp[9] = prw;
		hp[10] = prw;
	}
	return StagePlaceSpan(s, offsetof(QwenHybridState, hc_normed), hp, 11u, sb);
}

static inline uint64_t QwenPlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	QwenHybridState *s = (QwenHybridState *)model;
	uint64_t fixed = QwPlanPersistent(s, base_ptr, lane);
	uint8_t *sb = base_ptr ? base_ptr + fixed : 0;
	uint64_t scr = CudaStageMaxU64(
		CudaStageMaxU64(QwPlanFfnGdn(s, sb), QwPlanGdn(s, sb)),
		CudaStageMaxU64(QwPlanAttn(s, sb), QwPlanHcPle(s, sb)));
	if ( base_ptr && QwenCfg(s)->tp_degree <= 1u )
	{
		s->attn_gathered = s->attn_local;
		s->received = s->send;
		s->merged_gate = 0;
	}
	return fixed + scr;
}

static inline void qwen_release_dump(void *m)
{
	QwenHybridState *s = (QwenHybridState *)m;
	if ( s->dump ) fclose(s->dump);
	free(s->dump_rows);
	free(s->dump_positions);
}

static inline SparkStatus QwenConfigFn(void *model, const SparkStageRunnerConfiguration *cf)
{
	STG_REQ(model != 0, SPARK_STATUS_INVALID_ARGUMENT);
	QwenHybridState *s = (QwenHybridState *)model;
	const QwenHybridConfig *c = QwenCfg(s);
	uint32_t bdims[3] = { c->hidden, c->layers, c->vocab };
	STG_OK(StageCheckBasePack(c->tag, &s->pack.pack, cf, bdims));
	if ( c->moe )
	{
		uint32_t mdims[3] = { c->experts, c->local_experts, c->top_k };
		STG_OK(StageCheckMoePack(c->tag, &s->pack.pack, cf->tp_rank, mdims, &s->expert_first));
	}
	else
	{
		SparkStatus ps = SparkNamedPackConfigU32(&s->pack.pack, "ffn_rows", &s->ffn_rows);
		STG_REQ(ps == SPARK_STATUS_OK && s->ffn_rows && (s->ffn_rows % QH_SCALE_K) == 0u, SPARK_STATUS_PARSE_ERROR);
	}
	if ( QwenIsHyper(c) )
	{
		const CudaStagePackCheck hc[3] = {
			{ "hc_streams", c->streams }, { "hc_lowrank", c->hc_low_rank }, { "shared_rows", c->shared_rows }
		};
		STG_OK(CUDA_STAGE_PACK_EXPECT(c->tag, &s->pack.pack, hc));
	}
	if ( QwenIsPle(c) )
	{
		const CudaStagePackCheck ple[2] = { { "ple_layer", c->ple_layer }, { "ple_eos", c->ple_eos } };
		const CudaStagePackValue tbl[2] = {
			{ "ple_table_first", &s->ple_table_first }, { "ple_table_rows", &s->ple_table_rows }
		};
		STG_OK(CUDA_STAGE_PACK_EXPECT(c->tag, &s->pack.pack, ple));
		STG_REQ(CUDA_STAGE_PACK_VALUES(&s->pack.pack, tbl) == SPARK_STATUS_OK && s->ple_table_rows,
			SPARK_STATUS_TARGET_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenShapeFn(void *model)
{
	QwenHybridState *s = (QwenHybridState *)model;
	const CudaStageState *b = QwenBaseC(s);
	const QwenHybridConfig *c = QwenCfg(s);
	s->gdn_heads = c->gdn_value_heads / b->tp_degree;
	s->gdn_qk = c->gdn_key_heads / b->tp_degree * QH_KEY_DIM;
	s->gdn_v = s->gdn_heads * QH_VALUE_DIM;
	s->gdn_channels = 2u * s->gdn_qk + s->gdn_v;
	s->attn_rows = QwenQkvWidth(c) / b->tp_degree;
	s->attn_width = QwenQWidth(c) / b->tp_degree;
	s->gdn_state_bytes = (uint64_t)s->gdn_heads * QH_KEY_DIM * QH_VALUE_DIM * 4u;
	s->gdn_window_bytes = (uint64_t)s->gdn_channels * QH_CONV * 2u;
	s->ple_window_bytes = QwenIsPle(c) ? (uint64_t)QwenResidual(c) * QwenPleSpan(c) * 2u : 0u;
	if ( QwenIsIndexer(c) )
	{
		SparkKvShard sh = { b->tp_degree, b->tp_rank, 1u };
		uint32_t blks = s->max_positions / c->index_ratio, ib = QwenIndexBlocks(c),
			loc = ((SparkKvShardGatherKeys(sh, blks) + 63u) / 64u) * 64u;
		uint32_t glob = ((blks + 63u) / 64u) * 64u;
		s->index_local_stride = loc > ib ? loc : ib;
		s->index_global_stride = glob > ib ? glob : ib;
		s->index_mask_words = s->index_global_stride / 32u;
	}
	s->record_stride = CudaStageRecordStride(b->max_rows, LmGqaShardRecordFloats(c->heads, c->head_dim, b->tp_degree),
		c->hidden);
	bool split_ok = c->tp_degree == 1u && !QwenIsIndexer(c) && c->head_dim == 256u;
	uint64_t cap_r = b->max_rows < 64u ? b->max_rows : 64u;
	s->split_gqa_floats = (split_ok && (c->heads % c->kv_heads) == 0u)
		? cap_r * QH_GQA_MAX_SPLITS * c->heads * (c->head_dim + 4u) : 0u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus qwen_open_dump(QwenHybridState *s)
{
#ifdef DEBUG
	const QwenHybridConfig *c = QwenCfg(s);
	const char *dp = c->dump_env ? getenv(c->dump_env) : 0;
	if ( !dp ) return SPARK_STATUS_OK;
	uint64_t mr = QwenBaseC(s)->max_rows, row_el = (uint64_t)QwenResidual(c) + c->hidden;
	STG_REQ(mr <= SIZE_MAX / sizeof(uint32_t), SPARK_STATUS_CAPACITY_EXCEEDED);
	STG_REQ(row_el <= (SIZE_MAX / sizeof(uint16_t)) / (mr ? mr : 1u), SPARK_STATUS_CAPACITY_EXCEEDED);
	s->dump = fopen(dp, "wb");
	s->dump_rows = (uint16_t *)malloc((size_t)(mr * row_el) * sizeof(uint16_t));
	s->dump_positions = (uint32_t *)malloc((size_t)mr * sizeof(uint32_t));
	if ( !s->dump || !s->dump_rows || !s->dump_positions )
	{
		qwen_release_dump(s);
		s->dump = 0;
		s->dump_rows = 0;
		s->dump_positions = 0;
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	fprintf(stderr, "%s: this rank dumps every layer's residual and sublayer output to %s (debug; graphs off)\n", c->tag,
		dp);
#else
	(void)s;
#endif
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenPrepareFn(void *model, const SparkStageRunnerConfiguration *cf)
{
	QwenHybridState *s = (QwenHybridState *)model;
	const QwenHybridConfig *c = QwenCfg(s);
	CudaStageResetTaps(s->tap_output, c->layers);
	STG_OK(qwen_open_dump(s));
	uint32_t cd = cf->linear_weight_codec;
	s->linear_codec = cd;
	if ( cd == SPARK_WEIGHT_CODEC_FP8_E4M3 && !c->moe )
	{
		s->linear_bytes = 1u;
		s->linear_kind = "fp8_e4m3";
	}
	else if ( cd == SPARK_WEIGHT_CODEC_NVFP4_E2M1 && !c->moe )
	{
		s->linear_bytes = 0u;
		s->linear_kind = "nvfp4_e2m1";
	}
	else if ( cd == SPARK_WEIGHT_CODEC_BF16 )
	{
		s->linear_bytes = 2u;
		s->linear_kind = "bf16";
	}
	else
	{
		fprintf(stderr, "%s: linear weight codec %u is not supported by this model\n", c->tag, cd);
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	s->max_positions = cf->kv_pages_per_sequence * c->page_slots;
	return SPARK_STATUS_OK;
}

static inline SparkStatus QwenHeadFn(void *m, SparkStageRunnerModelGeometry *g)
{
	QwenHybridState *s = (QwenHybridState *)m;
	const QwenHybridConfig *c = QwenCfg(s);
	g->tree_verify = QwenTreeVerify(c) ? 1u : 0u;
	g->graph_ignores_gather = 0u;
	g->head_prenormed = QwenIsHyper(c) ? 1u : 0u;
	g->sparse_context_threshold = QwenIsIndexer(c) ? c->index_budget : 0u;
	return CudaStageHeadRangesC(c->tag, &s->pack.pack, g, c->tied_head != 0u, QwenIsHyper(c));
}

STAGE_DEFINE_HYBRID_ARRANGE(QwenArrangeFn, QwenHybridState, QwenHybridConfig, QwenCfg, QwenIsAttn)

static inline uint32_t QwenLaneReadyFn(const void *m)
{
	const QwenHybridState *s = (const QwenHybridState *)m;
	return (QwenBaseC(s)->lane_arena != 0 && !s->dump) ? 1u : 0u;
}

static inline uint32_t QwenRecurrentPartsFn(const void *m, CudaStageRecurrent *p)
{
	const QwenHybridState *s = (const QwenHybridState *)m;
	const QwenHybridConfig *c = QwenCfg(s);
	uint32_t n = 0u;
	p[n++] = (CudaStageRecurrent){ s->gdn_state, s->gdn_state_bytes, QwenGdnLayers(c) };
	p[n++] = (CudaStageRecurrent){ (uint8_t *)s->gdn_window, s->gdn_window_bytes, QwenGdnLayers(c) };
	if ( QwenIsPle(c) )
	{
		p[n++] = (CudaStageRecurrent){ (uint8_t *)s->ple_window, s->ple_window_bytes, 1u };
		p[n++] = (CudaStageRecurrent){ (uint8_t *)s->ple_history, QH_PLE_HISTORY * 4u, 1u };
	}
	if ( QwenIsIndexer(c) )
		p[n++] = (CudaStageRecurrent){ (uint8_t *)s->index_tail, (uint64_t)QwenIndexTail(c) * c->index_dim * 2u,
			QwenAttnLayers(c) };
	return n;
}

static inline uint32_t QwenReportFieldsFn(const void *m, CudaStageReportField *f)
{
	const QwenHybridState *s = (const QwenHybridState *)m;
	return CudaStageStandardReport(QwenBaseC(s), f, s->ffn_rows, s->expert_first);
}

static inline void QwenLaneSharedCopy(void *to, const void *from)
{
	QwenHybridState *d = (QwenHybridState *)to;
	const QwenHybridState *s = (const QwenHybridState *)from;
	d->gdn_state = s->gdn_state;
	d->gdn_window = s->gdn_window;
	d->ple_window = s->ple_window;
	d->ple_history = s->ple_history;
	d->index_tail = s->index_tail;
	d->pack.base.kv_error = s->pack.base.kv_error;
}

static inline void QwenInitSpec(CudaStageKvViewDesc kv[2], SparkGpuStageSpec *spec, const QwenHybridConfig *c)
{
	uint32_t attn = QwenAttnLayers(c), sb = QwenKvSlotBytes(c), isb = QwenIsIndexer(c) ? c->index_dim * 2u : 16u,
		ips = QwenIndexPageSlots(c);
	kv[0] = (CudaStageKvViewDesc){ 0u, attn, 0u, c->page_slots, c->page_slots * sb, sb, 0u, offsetof(QwenHybridState,
		kv_views), 0 };
	kv[1] = (CudaStageKvViewDesc){ 1u, attn, 0u, ips, ips * isb, isb, 0u, offsetof(QwenHybridState, index_views), 0 };
	*spec = (SparkGpuStageSpec){
		c->tag, c->report_tag, c, c->tp_degree, c->hidden, c->vocab, c->layers, QH_EPSILON,
		QH_PACK_ALIGNMENT, c->tp_degree > 1u, 1u, (uint32_t)sizeof(QwenHybridState),
		SPARK_STATUS_OK, kv, QwenIsIndexer(c) ? 2u : 1u, 0, QwenPrepareFn, QwenConfigFn, QwenShapeFn,
		QwenPlan, QwenHeadFn, QwenGlobalTensorsFn, QwenLayerTensorsFn, 0, 0, QwenArrangeFn, 0, qwen_release_dump,
		QwenRecurrentPartsFn, QwenReportFieldsFn, QwenLaneReadyFn, 0, QwenLaneSharedCopy, 0, 0
	};
}

#define QWEN_DEFINE_STAGE(PREFIX, CFG, TAG_STR, NAME_STR, INTERFACE_FN, CHUNK_ROWS_VAL, HAS_LANES_VAL, HAS_KEEP_VAL) \
	CUDA_STAGE_DEFINE_OPEN(PREFIX, PREFIX##Open, 2u, QwenInitSpec, CFG) \
	SPARK_GPU_STAGE_DEFINE_INTERFACE( \
		INTERFACE_FN, TAG_STR, NAME_STR, "official", PREFIX##Open, QwenStep, \
		QwenStepBegin, QwenStepLayer, QwenStepEnd, QwenHybridFrame, \
		.graph_key = QwenGraphKey, .lane = (HAS_LANES_VAL) ? SparkGpuStageLane : 0, \
		.keep_rows = (HAS_KEEP_VAL) ? QwenKeepRows : 0, \
		.tap_plan = QwenTapPlan, .chunk_rows = (CHUNK_ROWS_VAL))
