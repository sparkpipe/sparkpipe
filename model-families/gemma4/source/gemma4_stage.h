#pragma once

#include "sparkpipe/spark_stage_family_dry.h"
#include "sparkpipe/spark_rope_plan.h"
#include "sparkpipe/spark_gemma4_family.h"
#include "skl2_gemma4_embedded.h"
#include "gemma4_pref_helpers.h"

#define GM_THREADS 256u
#define GM_PREFILL_MAX_SEQS 64u
#define GM_MAX_LAYERS 96u

typedef uint32_t (*GemmaLayerWindowFn)(uint32_t index);
typedef float (*GemmaLayerLimitFn)(uint32_t index);

typedef struct GemmaConfig
{
	uint32_t tp_degree, hidden, layers, vocab, period, phase, sliding_heads, full_heads, sliding_kv_heads, sliding_dim,
		full_kv_heads, full_dim, window, full_rope_pairs, page_slots,
		experts, local_experts, top_k, moe_inter, full_rope_dim, first_moe_layer,
		embed_alias_first, embed_alias_count, embed_alias_row, key_is_value, embed_norm, output_gate, untied_head, moe,
		head_gate, norm_round_first, qk_norm_weighted, value_norm;
	uint32_t full_rope, gelu_mlp, layer_scalar, pre_norm, sigmoid_router,
		router_float, layer_table, skip_qk_norm;
	float sliding_theta, full_theta, embed_scale, logit_softcap, logit_scale,
		norm_epsilon, post_epsilon, query_multiply, attention_scale,
		routed_scale, full_rope_scale, yarn_factor, yarn_original, yarn_beta_fast, yarn_beta_slow;
	GemmaLayerWindowFn layer_window;
	GemmaLayerLimitFn layer_swiglu_limit;
	const char *tag, *name, *report_tag;
} GemmaConfig;

static inline bool GemmaIsFull(const GemmaConfig *c, uint32_t i)
{
	return c->layer_table != 0u ? (c->layer_window(i) == 0u) : ((i % c->period) == c->phase);
}

static inline uint32_t GemmaCountFull(const GemmaConfig *c)
{
	uint32_t n = 0u;
	for ( uint32_t i = 0u; i < c->layers; ++i ) n += GemmaIsFull(c, i) ? 1u : 0u;
	return n;
}

static inline uint32_t GemmaSlidingQ(const GemmaConfig *c)
{
	return ((c)->sliding_heads * (c)->sliding_dim);
}
static inline uint32_t GemmaSlidingKv(const GemmaConfig *c)
{
	return ((c)->sliding_kv_heads * (c)->sliding_dim);
}
#define GemmaSlidingFused(c) (GemmaSlidingQ((c)) + 2u * GemmaSlidingKv((c)))
static inline uint32_t GemmaFullQ(const GemmaConfig *c)
{
	return ((c)->full_heads * (c)->full_dim);
}
static inline uint32_t GemmaFullKv(const GemmaConfig *c)
{
	return ((c)->full_kv_heads * (c)->full_dim);
}
#define GemmaFullFused(c) (GemmaFullQ(c) + ((c)->key_is_value ? 1u : 2u) * GemmaFullKv(c))
#define GemmaMax(a, b) ((a) > (b) ? (a) : (b))
static inline uint32_t GemmaFullRopeWidth(const GemmaConfig *c)
{
	return ((c)->full_rope_dim ? (c)->full_rope_dim : (c)->full_dim);
}
static inline uint32_t GemmaGateRows(const GemmaConfig *c, bool full)
{
	return ((full ? c->full_heads : c->sliding_heads) / c->tp_degree + 1u) & ~1u;
}

static inline uint32_t GemmaHdIdx(uint32_t hd)
{
	if ( hd == 128u ) return 0u;
	return hd == 256u ? 1u : 2u;
}

static inline uint32_t GemmaGqaDecodeId(uint32_t hd, uint32_t grp)
{
	if ( hd == 128u && grp == 6u ) return GEMMA4SKL2_g4_gqa_decode_128_g6;
	if ( hd == 128u && grp == 8u ) return GEMMA4SKL2_g4_gqa_decode_128_g8;
	if ( hd == 256u && grp == 2u ) return GEMMA4SKL2_g4_gqa_decode_256_g2;
	if ( hd == 512u && grp == 4u ) return GEMMA4SKL2_g4_gqa_decode_512_g4;
	if ( hd == 512u && grp == 8u ) return GEMMA4SKL2_g4_gqa_decode_512_g8;
	return GEMMA4SKL2_COUNT;
}

static inline bool GemmaCodecOk(uint32_t c)
{
	return c == SPARK_WEIGHT_CODEC_BF16 || c == SPARK_WEIGHT_CODEC_FP8_E4M3 || c == SPARK_WEIGHT_CODEC_NVFP4_E2M1;
}

static inline const char *GemmaCodecKind(uint32_t c)
{
	if ( c == SPARK_WEIGHT_CODEC_FP8_E4M3 ) return "fp8_e4m3";
	return c == SPARK_WEIGHT_CODEC_NVFP4_E2M1 ? "nvfp4_e2m1" : "bf16";
}

typedef struct GemmaLayer
{
	const void *qkv, *out, *gate_up, *down, *gate, *moe_w1, *moe_w3, *moe_w2;
	const void *qkv_s, *out_s, *gu_s, *dn_s, *gate_s, *w1_s, *w3_s, *w2_s;
	const uint16_t *router_proj;
	float *input_norm, *post_attn_norm, *pre_ff_norm, *post_ff_norm, *layer_scalar, *q_norm, *k_norm,
		*router_scale, *expert_scale, *post_ff_norm_1, *pre_ff_norm_2, *post_ff_norm_2, *expert_bias;
	uint32_t kv_index, ffn_rows, gate_up_rows, window;
	float swiglu_limit;
} GemmaLayer;

static_assert(
	offsetof(GemmaLayer, qkv_s) - offsetof(GemmaLayer, qkv) == 8u * sizeof(void *),
	"GemmaLayer weight-scale stride");

typedef struct GemmaState
{
	CudaStagePackStateC pack;
	uint32_t ffn_rows, expert_first, router_fused_done, linear_codec, expert_codec;
	uint64_t record_stride, tap_stride;
	GemmaLayer layers[GM_MAX_LAYERS];
	uint16_t *tap_slab;
	uint16_t *normed, *partial, *attn_local, *attn_gathered, *attn_full, *query, *key, *value, *slot;
	float *send, *received;
	uint16_t *merged, *gate_logits, *gate_up, *intermediate;
	float *full_inv_freq;
	uint16_t *moe_normed, *router_logits;
	float *router_probs;
	uint32_t *route_expert, *route_global;
	float *route_weight;
	uint32_t *group_row_offset, *route_packed_row, *route_source_token, *tile_prefix_up, *tile_prefix_down;
	float *packed_weight;
	uint16_t *expert_gate, *expert_up, *expert_act, *expert_out;
	LmKvShardView sliding_views[GM_MAX_LAYERS], full_views[GM_MAX_LAYERS];
	int16_t tap_output[GM_MAX_LAYERS];
} GemmaState;

static_assert(
	offsetof(GemmaState, expert_out) - offsetof(GemmaState, normed) == 31u * sizeof(void *),
	"GemmaState scratch span");

typedef CudaStagePrefillSeqPlan GemmaPrefillSeqPlan;

typedef StageStepFrame GemmaFrame;

#define GemmaBase(s) (&(s)->pack.base)
#define GemmaBaseC(s) StageBaseC(s)
#define GemmaCfg(s) StageCfg(GemmaConfig, s)
static inline uint16_t *GemmaBranchRows(GemmaState *s, const SparkStageRunnerStep *st, GemmaBranch b)
{
	return s->partial + (uint64_t)b * st->rows * GemmaCfg(s)->hidden;
}

typedef struct GmMmaReq
{
	uint32_t tm, tn, threads, id, rows, K, n0, n1;
	const uint16_t *w0, *w1, *src;
	uint16_t *o0, *o1;
	SparkGpuStream stream;
} GmMmaReq;

static inline int32_t GemmaLaunchMma(const GmMmaReq *r)
{
	uint32_t nt = (r->n0 + r->tn - 1u) / r->tn + (r->n1 ? (r->n1 + r->tn - 1u) / r->tn : 0u);
	LmWeightPrefetchNote(r->stream, r->w0, (uint64_t)r->n0 * r->K * sizeof(uint16_t));
	if ( r->w1 && r->n1 )
		LmWeightPrefetchNote(r->stream, r->w1, (uint64_t)r->n1 * r->K * sizeof(uint16_t));
	const SparkGpuArg a[9] = {
		SGP(r->w0), SGP(r->w1), SGP(r->src), SGP(r->o0), SGP(r->o1),
		SGU(r->rows), SGU(r->K), SGU(r->n0), SGU(r->n1)
	};
	uint32_t gx = ((r->rows + r->tm - 1u) / r->tm) * nt,
		smem = r->tn == 128u ? 98304u : 0u;
	return Gemma4Skl2LaunchArgs(r->id, gx, 1u, 1u, r->threads, 1u, smem, r->stream, a, 9u)
		== SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline void GmPickSmallTile(GmMmaReq *r, bool sn, bool allow_64)
{
	if ( r->rows <= 16u )
	{
		bool w64 = allow_64 && r->n0 >= 4096u && (r->n0 & 63u) == 0u;
		r->tm = 16u;
		r->tn = sn ? 16u : (w64 ? 64u : 32u);
		r->threads = r->tn * 2u;
		uint32_t wide_id = w64
			? GEMMA4SKL2_g4_dense_mma_16x64 : GEMMA4SKL2_g4_dense_mma_16x32;
		r->id = sn ? GEMMA4SKL2_g4_dense_mma_16x16 : wide_id;
		return;
	}
	r->tm = 32u;
	r->tn = sn ? 16u : 32u;
	r->threads = sn ? 64u : 128u;
	r->id = sn ? GEMMA4SKL2_g4_dense_mma_32x16 : GEMMA4SKL2_g4_dense_mma_32x32;
}

static inline int32_t GemmaDenseMma(
	const uint16_t *w, const uint16_t *src, uint16_t *dst, const uint32_t dims[4], SparkGpuStream s)
{
	GmMmaReq r = {
		64u, 64u, 256u, GEMMA4SKL2_g4_dense_mma_64x64,
		dims[0], dims[1], dims[2], 0u, w, 0, src, dst, 0, s
	};
	uint32_t eff_sms = dims[3] != 0u ? dims[3] : 48u;
	uint32_t big_blk = ((r.rows + 127u) / 128u) * ((r.n0 + 127u) / 128u) * 2u;
	if ( r.rows > 96u && r.n0 >= 512u && big_blk >= eff_sms )
	{
		r.tm = 128u;
		r.tn = 128u;
		r.id = GEMMA4SKL2_g4_dense_mma_128x128;
		return GemmaLaunchMma(&r);
	}
	if ( r.rows > 128u && r.n0 >= 512u )
	{
		r.tm = 128u;
		r.id = GEMMA4SKL2_g4_dense_mma_128x64;
		return GemmaLaunchMma(&r);
	}
	if ( r.rows <= 32u )
	{
		GmPickSmallTile(&r, r.n0 <= 1024u, true);
		return GemmaLaunchMma(&r);
	}
	bool narrow_mid = r.rows <= 128u && (r.n0 < 2048u || (r.n0 & 63u) != 0u);
	if ( r.rows <= 64u || r.n0 <= 256u || narrow_mid )
	{
		bool use16 = r.rows <= 64u && r.n0 <= 1024u;
		r.tn = use16 ? 16u : 32u;
		r.threads = 128u;
		r.id = use16 ? GEMMA4SKL2_g4_dense_mma_64x16 : GEMMA4SKL2_g4_dense_mma_64x32;
	}
	return GemmaLaunchMma(&r);
}

static inline int32_t GmDualMma(GmMmaReq *r)
{
	bool sn = (r->n0 + r->n1) <= 1024u;
	if ( r->rows <= 32u )
	{
		GmPickSmallTile(r, sn, false);
		return GemmaLaunchMma(r);
	}
	uint32_t t128 = (r->n0 + 127u) / 128u + (r->n1 ? (r->n1 + 127u) / 128u : 0u);
	if ( r->rows <= 64u && sn )
	{
		r->tn = 16u;
		r->threads = 128u;
		r->id = GEMMA4SKL2_g4_dense_mma_64x16;
	}
	else if ( r->rows > 96u && ((r->rows + 127u) / 128u) * t128 >= 24u )
	{
		r->tm = 128u;
		r->tn = 128u;
		r->id = GEMMA4SKL2_g4_dense_mma_128x128;
	}
	else if ( r->rows <= 128u )
	{
		r->tn = 32u;
		r->threads = 128u;
		r->id = GEMMA4SKL2_g4_dense_mma_64x32;
	}
	else if ( r->rows > 1024u )
	{
		r->tm = 128u;
		r->id = GEMMA4SKL2_g4_dense_mma_128x64;
	}
	return GemmaLaunchMma(r);
}

#define GemmaDualDenseMma(w0, w1, src, o0, o1, rows, K, n0, n1, s) \
	GmDualMma(&(GmMmaReq){ 64u, 64u, 256u, GEMMA4SKL2_g4_dense_mma_64x64, \
		(rows), (K), (n0), (n1), (w0), (w1), (src), (o0), (o1), (s) })

typedef struct GmProjReq
{
	const void *w, *ws;
	const uint16_t *src;
	uint16_t *dst;
	float *dst_f32;
	uint32_t codec, rows, K, N;
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
} GmProjReq;

static inline int32_t GmExactWideK(const GmProjReq *p)
{
	const uint16_t *w = (const uint16_t *)p->w;
	SparkGpuError e;
	if ( p->rows <= 4u )
	{
		e = Gemma4Skl2_g4_exact_dense_w1x4_r4_n4(S1D((p->N + 15u) / 16u, p->stream), w, p->src, p->dst, p->dst_f32, p->rows,
			p->K, p->N);
	}
	else if ( p->rows <= 8u )
	{
		e = Gemma4Skl2_g4_exact_dense_w1x4_r8_n2(S1D((p->N + 7u) / 8u, p->stream), w, p->src, p->dst, p->dst_f32, p->rows,
			p->K, p->N);
	}
	else if ( p->rows <= 16u )
	{
		e = Gemma4Skl2_g4_exact_dense_w1x4_r16_n2(S1D((p->N + 7u) / 8u, p->stream), w, p->src, p->dst, p->dst_f32, p->rows,
			p->K, p->N);
	}
	else
	{
		e = Gemma4Skl2_g4_exact_dense_w2x4_r16_n2_sw(S2D((p->N + 7u) / 8u, (p->rows + 31u) / 32u, p->stream), w, p->src,
			p->dst, p->dst_f32, p->rows, p->K, p->N);
	}
	return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t GemmaExactDenseLaunch(const GmProjReq *p)
{
	const uint16_t *w = (const uint16_t *)p->w;
	LmWeightPrefetchNote(p->stream, w, (uint64_t)p->N * p->K * sizeof(uint16_t));
	if ( p->N <= LM_SKINNY_SPLIT_MAX_OUTPUTS && p->K >= 2048u )
	{
		SparkGpuError e = p->rows <= 8u
			? Gemma4Skl2_g4_exact_split_dense_r8_b4(S1D((p->N + 3u) / 4u, p->stream), w, 0, p->src, p->dst, p->dst_f32, 0, 0,
				p->rows, p->K, p->N, 0u)
			: Gemma4Skl2_g4_exact_split_dense_r16_b2(S2D((p->N + 1u) / 2u, (p->rows + 15u) / 16u, p->stream), w, 0, p->src,
				p->dst, p->dst_f32, 0, 0, p->rows, p->K, p->N, 0u);
		return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	if ( p->K >= 256u ) return GmExactWideK(p);
	if ( p->K != 128u && p->K != 64u ) return LM_LAUNCH_ERR_SHAPE;
	static const uint32_t kSm[2][3] = {
		{ GEMMA4SKL2_g4_exact_smallk_l8_r4, GEMMA4SKL2_g4_exact_smallk_l8_r8, GEMMA4SKL2_g4_exact_smallk_l8_r16 },
		{ GEMMA4SKL2_g4_exact_smallk_l16_r4, GEMMA4SKL2_g4_exact_smallk_l16_r8, GEMMA4SKL2_g4_exact_smallk_l16_r16 }
	};
	uint32_t bi = p->rows <= 4u ? 0u : (p->rows <= 8u ? 1u : 2u), rm = 4u << bi, ct = p->K == 128u ? 16u : 32u;
	const SparkGpuArg a[6] = { SGP(w), SGP(p->src), SGP(p->dst), SGP(p->dst_f32), SGU(p->rows), SGU(p->N) };
	return Gemma4Skl2LaunchArgs(kSm[p->K == 128u ? 1u : 0u][bi], SLA2((p->N + ct - 1u) / ct, (p->rows + rm - 1u) / rm,
		128u, p->stream, a, 6u)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t GmRunProj(const GmProjReq *p)
{
	uint32_t exact = !p->step->commit;
	bool pw = CudaStagePrefillWave(p->step);
	if ( p->codec == SPARK_WEIGHT_CODEC_BF16 )
	{
		bool mma_n = (p->N & 31u) == 0u || (p->N <= 1024u && (p->N & 15u) == 0u),
			wide = pw || (!exact && p->rows > 8u);
		if ( wide && !p->dst_f32 && (p->K & 63u) == 0u && mma_n )
		{
			uint32_t dims[4] = { p->rows, p->K, p->N, p->step->multiprocessors };
			return GemmaDenseMma((const uint16_t *)p->w, p->src, p->dst, dims, p->stream);
		}
		if ( !pw && p->rows >= 2u && (p->K & 7u) == 0u )
		{
			int32_t fast = GemmaExactDenseLaunch(p);
			if ( fast != LM_LAUNCH_ERR_SHAPE ) return fast;
		}
	}
	return LmLinearDispatchC(
		LmWeightCodecFormatC(p->codec), p->w, LmWeightCodecScaleTensorC(p->codec, p->ws, 1u, p->N, p->K),
		p->src, p->dst, p->dst_f32, p->rows, p->K, p->N, pw, exact, p->step->multiprocessors, p->stream);
}

#define GemmaProject(codec, w, ws, src, dst, df32, rows, K, N, step, stream) \
	GmRunProj(&(GmProjReq){ (w), (ws), (src), (dst), (df32), (codec), (rows), (K), (N), (step), (stream) })

typedef struct GmExpProjReq
{
	uint32_t codec, down, K, N;
	const LmLocalExpertRoutes *r;
	const void *w, *ws;
	const uint16_t *act;
	uint16_t *out;
	const SparkStageRunnerStep *step;
	SparkGpuStream s;
} GmExpProjReq;

static inline int32_t GmRunExpProj(const GmExpProjReq *p)
{
	uint32_t exact = !p->step->commit;
	bool pw = CudaStagePrefillWave(p->step);
	const LmWeightFormat fmt = LmWeightCodecFormatC(p->codec);
	const LmScaleTensor sc = LmWeightCodecScaleTensorC(p->codec, p->ws, p->r->local_experts, p->N, p->K);
	bool batch_ok = p->down ? p->r->routes >= 8u : (p->r->rows >= 16u || p->r->routes >= 128u),
		try_s = pw || (p->r->rows > 1u && batch_ok);
	if ( !exact && LmFormatInfo(fmt).stream_supported != 0u && try_s )
	{
		int32_t st = LmStreamGemmGroupedC(
			fmt, p->w, sc, p->act, p->out, p->r->group_row_offset,
			p->down ? 0 : p->r->route_source_token, p->r->local_experts,
			p->r->routes, p->K, p->N, p->r->multiprocessors, p->s);
		if ( st != LM_LAUNCH_ERR_SHAPE ) return st;
	}
	return p->down != 0u
		? LmLocalExpertsDownC(fmt, p->r, p->w, sc, p->act, p->out, p->K, p->N, p->s, exact)
		: LmLocalExpertsUpC(fmt, p->r, p->w, sc, p->act, p->out, p->K, p->N, p->s, exact);
}

#define GemmaExpertProjection(codec, r, w, ws, act, out, down, K, N, step, s) \
	GmRunExpProj(&(GmExpProjReq){ (codec), (down), (K), (N), (r), (w), (ws), (act), (out), (step), (s) })

#include "gemma4_fast_helpers.h"
#include "gemma4_stage_attn_helpers.h"
#include "gemma4_stage_mlp_helpers.h"

static inline SparkStatus GemmaStepLayer(void *model, void *frame_void, uint32_t index, void *queue)
{
	GemmaState *s = (GemmaState *)model;
	const GemmaFrame *f = (const GemmaFrame *)frame_void;
	const GemmaConfig *c = GemmaCfg(s);
	const GemmaLayer *l = &s->layers[index];
	const float *next_norm = index + 1u < c->layers ? s->layers[index + 1u].input_norm : 0;
	(void)queue;
	STG_OK(GemmaAttention(s, f->step, f->stream, l, GemmaIsFull(c, index)));
	STG_OK(GemmaAllReduce(s, f->step, f->stream, GEMMA_ATTENTION_BRANCH, 1u));
	STG_OK(c->pre_norm ? GmPreNormFfn(s, f, l, index, next_norm) : GmPostNormFfn(s, f, l, next_norm));
	STG_OK(CudaStageLaunched());
	if ( s->tap_slab && s->tap_output[index] >= 0 )
	{
		uint16_t *dst = s->tap_slab + (uint64_t)f->step->dispatch_row_offset * s->tap_stride +
			(uint64_t)s->tap_output[index] * c->hidden;
		STG_GPU(NormSkl2_lm_copy_rows_strided_pdl_bf16x8(S2D(LmGridBlocksC(c->hidden, GM_THREADS), f->step->rows, f->stream),
			f->step->hidden_bf16, dst, f->step->rows, c->hidden, s->tap_stride));
	}
	CudaStageLayerDone(GemmaBaseC(s), index);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaStepEnd(void *m, void *f, SparkStatus st, void *q)
{
	(void)m;
	(void)f;
	(void)q;
	return st;
}

CUDA_STAGE_DEFINE_STEP(
	GemmaStep, GemmaStepBegin, GemmaStepLayer, GemmaStepEnd,
	GemmaFrame, GemmaCfg((const GemmaState *)model)->layers)

static inline SparkStatus GemmaKeepRows(
	void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_void)
{
	GemmaState *s = (GemmaState *)model;
	const GemmaConfig *c = GemmaCfg(s);
	uint32_t fl = GemmaCountFull(c),
		se = 2u * GemmaSlidingKv(c);
	uint32_t fe = 2u * GemmaFullKv(c);
	return CudaStageKeepMoveTwoViewsC(
		c->page_slots, se * 2u, s->sliding_views, c->layers - fl, se,
		fe * 2u, s->full_views, fl, fe, GemmaBaseC(s), step, kept, stream_void, false);
}

static inline uint64_t GemmaPlan(void *model, uint8_t *base_ptr, uint32_t lane)
{
	GemmaState *s = (GemmaState *)model;
	const CudaStageState *base = GemmaBaseC(s);
	const GemmaConfig *c = GemmaCfg(s);
	uint64_t rows = base->max_rows,
		width = rows * c->hidden * 2u;
	uint64_t routes = rows * c->top_k,
		groups = c->moe ? c->local_experts + 2u : 0u;
	uint32_t mf = GemmaMax(GemmaSlidingFused(c), GemmaFullFused(c)), mq = GemmaMax(GemmaSlidingQ(c), GemmaFullQ(c)),
		mkv = GemmaMax(GemmaSlidingKv(c), GemmaFullKv(c)), mg = GemmaMax(GemmaGateRows(c, false), GemmaGateRows(c, true));
	uint64_t g_rows = c->output_gate ? (mq / base->tp_degree) : (c->head_gate ? mg : 0u),
		rec_b = (uint64_t)base->tp_degree * s->record_stride * 4u;
	uint64_t sz[32] = {
		width, c->moe ? 2u * width : width,
		rows * (mf / base->tp_degree) * 2u, rows * mf * 2u, rows * mf * 2u,
		rows * mq * 2u, rows * mkv * 2u, rows * mkv * 2u, rows * 4u * mkv,
		rec_b, rec_b, rows * (mq / base->tp_degree) * 2u, rows * g_rows * 2u,
		rows * 4u * s->ffn_rows, rows * 2u * s->ffn_rows,
		lane == 0u ? (c->full_dim / 2u + c->sliding_dim / 2u) * 4u : 0u,
		c->moe ? width : 0u, rows * c->experts * 2u, rows * c->experts * 4u,
		routes * 4u, routes * 4u, routes * 4u, groups * 4u, routes * 4u,
		routes * 4u, groups * 4u, groups * 4u, routes * 4u,
		routes * c->moe_inter * 2u, routes * c->moe_inter * 2u,
		routes * c->moe_inter * 2u, routes * c->hidden * 2u
	};
	return StagePlaceSpan(s, offsetof(GemmaState, normed), sz, 32u, base_ptr);
}

static inline SparkStatus GemmaPrepare(void *m, const SparkStageRunnerConfiguration *cf)
{
	GemmaState *s = (GemmaState *)m;
	s->linear_codec = cf->linear_weight_codec;
	s->expert_codec = cf->expert_weight_codec ? cf->expert_weight_codec : cf->linear_weight_codec;
	CudaStageResetTaps(s->tap_output, GemmaCfg(s)->layers);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaShapeFn(void *m)
{
	GemmaState *s = (GemmaState *)m;
	const CudaStageState *b = GemmaBaseC(s);
	const GemmaConfig *c = GemmaCfg(s);
	uint64_t f = LmGqaShardRecordFloats(c->full_heads, c->full_dim, b->tp_degree),
		sl = LmGqaShardRecordFloats(c->sliding_heads, c->sliding_dim, b->tp_degree);
	s->record_stride = CudaStageRecordStride(b->max_rows, f > sl ? f : sl, c->hidden);
	return SPARK_STATUS_OK;
}

static inline uint32_t GemmaAccepts(const SparkStageRunnerConfiguration *cf)
{
	bool exp_ok = !cf->expert_weight_codec || GemmaCodecOk(cf->expert_weight_codec);
	return (GemmaCodecOk(cf->linear_weight_codec) && exp_ok) ? 1u : 0u;
}

static inline SparkStatus GemmaConfigFn(void *model, const SparkStageRunnerConfiguration *cf)
{
	GemmaState *s = (GemmaState *)model;
	STG_REQ(s && cf, SPARK_STATUS_INVALID_ARGUMENT);
	const GemmaConfig *c = GemmaCfg(s);
	uint32_t dims[3] = { c->hidden, c->layers, c->vocab };
	STG_OK(StageCheckBasePack(c->tag, &s->pack.pack, cf, dims));
	const CudaStagePackCheck sw[1] = { { "sliding_window", c->window } };
	STG_OK(CUDA_STAGE_PACK_EXPECT(c->tag, &s->pack.pack, sw));
	STG_REQ(SparkNamedPackConfigU32(&s->pack.pack, "ffn_rows", &s->ffn_rows) == SPARK_STATUS_OK, SPARK_STATUS_PARSE_ERROR);
	STG_REQ(s->ffn_rows && (s->ffn_rows % 64u) == 0u, SPARK_STATUS_TARGET_MISMATCH);
	if ( c->moe )
	{
		uint32_t md[3] = { c->experts, c->local_experts, c->top_k };
		STG_OK(StageCheckMoePack(c->tag, &s->pack.pack, cf->tp_rank, md, &s->expert_first));
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaHeadFn(void *model, SparkStageRunnerModelGeometry *g)
{
	GemmaState *s = (GemmaState *)model;
	const GemmaConfig *c = GemmaCfg(s);
	g->tree_verify = 1u;
	g->head_norm_round_first = c->norm_round_first ? 1u : 0u;
	g->logit_softcap = c->logit_softcap;
	g->logit_scale = c->logit_scale;
	if ( c->embed_alias_count )
	{
		g->embed_alias_first = c->embed_alias_first;
		g->embed_alias_count = c->embed_alias_count;
		g->embed_alias_row = c->embed_alias_row;
	}
	return CudaStageHeadCheckC(
		c->tag, &s->pack.pack, GemmaBaseC(s)->tp_degree, c->vocab, c->hidden, g, c->untied_head == 0u, false, false);
}

static inline uint64_t GmShape3(uint32_t g, uint32_t r, uint32_t col)
{
	return ((uint64_t)g << 44u) | ((uint64_t)r << 22u) | (uint64_t)col;
}

static inline void GmAddLinSlot(
	CudaStageTensors *t, uint32_t lc, const char *nm, uint64_t shape, const void **w_slot)
{
	uint64_t g = shape >> 44u, r = (shape >> 22u) & 0x3fffffu, col = shape & 0x3fffffu;
	const char *sk = lc == SPARK_WEIGHT_CODEC_FP8_E4M3 ? "f32"
		: (lc == SPARK_WEIGHT_CODEC_NVFP4_E2M1 ? "ue4m3_f32_global" : 0);
	CudaStageTensorsAdd(t, nm, GemmaCodecKind(lc), SparkWeightCodecPayloadBytes(lc, g * r, col), w_slot, 0u);
	w_slot[8] = 0;
	if ( sk )
		CudaStageTensorsAddScaled(t, nm, ".scale", sk, SparkWeightCodecScaleBytes(lc, g, r, col), w_slot + 8, 0u);
}

static inline void GmAddMoeTensors(const GemmaState *s, GemmaLayer *l, CudaStageTensors *t)
{
	const GemmaConfig *c = GemmaCfg(s);
	uint64_t h = c->hidden;
	StageAddBf16(t, "router_proj", (uint64_t)c->experts * h, &l->router_proj);
	if ( c->sigmoid_router )
	{
		StageAddF32(t, "expert_bias", c->experts, &l->expert_bias);
	}
	else
	{
		const StageNamedSpan items[5] = {
			{ "router_scale", h, &l->router_scale }, { "expert_scale", c->experts, &l->expert_scale },
			{ "post_ff_norm_1", h, &l->post_ff_norm_1 }, { "pre_ff_norm_2", h, &l->pre_ff_norm_2 },
			{ "post_ff_norm_2", h, &l->post_ff_norm_2 }
		};
		StageAddF32Table(t, items, 5u);
	}
	uint64_t up_s = GmShape3(c->local_experts, c->moe_inter, c->hidden);
	GmAddLinSlot(t, s->expert_codec, "moe_w1", up_s, &l->moe_w1);
	GmAddLinSlot(t, s->expert_codec, "moe_w3", up_s, &l->moe_w3);
	GmAddLinSlot(t, s->expert_codec, "moe_w2", GmShape3(c->local_experts, c->hidden, c->moe_inter), &l->moe_w2);
}

static inline SparkStatus GmBindHeadGate(
	const GemmaState *s, uint32_t index, bool full, GemmaLayer *l, CudaStageTensors *t)
{
	const GemmaConfig *c = GemmaCfg(s);
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	uint64_t off = 0u, bytes = 0u;
	uint32_t gate_rows = 0u;
	snprintf(key, sizeof(key), "layers.%u.attn_gate", index);
	STG_REQ(
		SparkNamedPackTensorRange(&s->pack.pack, c->tag, key, "bf16", &off, &bytes, &gate_rows) == SPARK_STATUS_OK,
		SPARK_STATUS_PARSE_ERROR);
	if ( gate_rows != GemmaGateRows(c, full) )
	{
		fprintf(stderr, "%s: layer %u attn_gate has %u rows, expected %u\n",
			c->tag, index, gate_rows, GemmaGateRows(c, full));
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	l->gate_s = 0;
	StageAddBf16(t, "attn_gate", (uint64_t)gate_rows * c->hidden, &l->gate);
	return SPARK_STATUS_OK;
}

static inline void GmAddLayerNorms(const GemmaConfig *c, bool full, GemmaLayer *l, CudaStageTensors *t)
{
	StageAddF32(t, "input_norm", c->hidden, &l->input_norm);
	if ( !c->pre_norm ) StageAddF32(t, "post_attn_norm", c->hidden, &l->post_attn_norm);
	StageAddF32(t, "pre_ff_norm", c->hidden, &l->pre_ff_norm);
	if ( !c->pre_norm ) StageAddF32(t, "post_ff_norm", c->hidden, &l->post_ff_norm);
	if ( c->layer_scalar ) StageAddF32(t, "layer_scalar", 1u, &l->layer_scalar);
	if ( c->qk_norm_weighted )
	{
		uint64_t hd = full ? c->full_dim : c->sliding_dim;
		StageAddF32(t, "attn_q_norm", hd, &l->q_norm);
		StageAddF32(t, "attn_k_norm", hd, &l->k_norm);
	}
}

static inline SparkStatus GemmaLayerTensorsFn(void *model, uint32_t index, CudaStageTensors *t)
{
	GemmaState *s = (GemmaState *)model;
	const CudaStageState *b = GemmaBaseC(s);
	const GemmaConfig *c = GemmaCfg(s);
	GemmaLayer *l = &s->layers[index];
	bool full = GemmaIsFull(c, index);
	uint32_t lc = s->linear_codec;
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	uint64_t off = 0u, bytes = 0u;
	snprintf(key, sizeof(key), "layers.%u.ffn_gate_up", index);
	l->gate_up_rows = 0u;
	STG_REQ(
		SparkNamedPackTensorRange(&s->pack.pack, c->tag, key, GemmaCodecKind(lc), &off, &bytes, &l->gate_up_rows)
			== SPARK_STATUS_OK,
		SPARK_STATUS_PARSE_ERROR);
	uint32_t q_loc = (full ? GemmaFullQ(c) : GemmaSlidingQ(c)) / b->tp_degree,
		qkv_loc = (full ? GemmaFullFused(c) : GemmaSlidingFused(c)) / b->tp_degree;
	GmAddLinSlot(t, lc, "attn_qkv", GmShape3(1u, qkv_loc, c->hidden), &l->qkv);
	GmAddLinSlot(t, lc, "attn_out", GmShape3(1u, c->hidden, q_loc), &l->out);
	GmAddLinSlot(t, lc, "ffn_gate_up", GmShape3(1u, l->gate_up_rows, c->hidden), &l->gate_up);
	GmAddLinSlot(t, lc, "ffn_down", GmShape3(1u, c->hidden, l->gate_up_rows / 2u), &l->down);
	GmAddLayerNorms(c, full, l, t);
	if ( c->output_gate ) GmAddLinSlot(t, lc, "attn_gate", GmShape3(1u, q_loc, c->hidden), &l->gate);
	if ( c->head_gate ) STG_OK(GmBindHeadGate(s, index, full, l, t));
	if ( (c->sigmoid_router && index >= c->first_moe_layer) || (c->moe && !c->sigmoid_router) )
		GmAddMoeTensors(s, l, t);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaLayerBoundFn(void *model, uint32_t index)
{
	GemmaState *s = (GemmaState *)model;
	GemmaLayer *l = &s->layers[index];
	l->ffn_rows = l->gate_up_rows / 2u;
	if ( (l->gate_up_rows % 128u) != 0u || !l->ffn_rows || l->ffn_rows > s->ffn_rows )
	{
		fprintf(stderr,
			"%s: layer %u ffn_gate_up has %u rows; a rank holds gate|up in 64-row blocks of at most %u rows each\n",
			GemmaCfg(s)->tag, index, l->gate_up_rows, s->ffn_rows);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaArrangeFn(void *model)
{
	GemmaState *s = (GemmaState *)model;
	const GemmaConfig *c = GemmaCfg(s);
	uint32_t sliding = 0u, full = 0u;
	for ( uint32_t i = 0u; i < c->layers; ++i )
	{
		s->layers[i].kv_index = GemmaIsFull(c, i) ? full++ : sliding++;
		s->layers[i].window = c->layer_table ? c->layer_window(i) : (GemmaIsFull(c, i) ? 0u : c->window);
		s->layers[i].swiglu_limit = c->layer_table ? c->layer_swiglu_limit(i) : (float)INFINITY;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaUploadFn(void *model)
{
	GemmaState *s = (GemmaState *)model;
	const GemmaConfig *c = GemmaCfg(s);
	float inv_freq[512u];
	uint32_t pairs = c->full_dim / 2u;
	STG_REQ(pairs <= 512u, SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t p = 0u; p < pairs; ++p )
	{
		bool active = c->full_rope_pairs && p < c->full_rope_pairs;
		inv_freq[p] = active ? (float)(1.0 / pow((double)c->full_theta, 2.0 * p / (double)c->full_dim)) : 0.0f;
	}
	if ( c->yarn_factor > 1.0f )
	{
		const SparkRopePlanDomain yarn = {
			c->full_theta, c->yarn_factor, c->yarn_original,
			c->yarn_beta_fast, c->yarn_beta_slow, c->full_rope_scale, GemmaFullRopeWidth(c)
		};
		memset(inv_freq, 0, pairs * sizeof(float));
		SparkRopePlanBuildYarnInvFrequency(&yarn, inv_freq);
		if ( SparkRopePlanYarnTableIsValid(&yarn, inv_freq) == 0u )
		{
			fprintf(stderr, "%s: the YaRN inverse-frequency table is invalid\n", c->tag);
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
	}
	STG_GPU(Gemma4Skl2_g4_init_sliding_inv_freq_256(S1D(1u, (SparkGpuStream)0), s->full_inv_freq + pairs,
		c->sliding_dim / 2u, c->sliding_dim, log2f(c->sliding_theta)));
	uint64_t copy_b = (uint64_t)pairs * sizeof(float);
	STG_REQ(SparkGpuMemcpy(s->full_inv_freq, inv_freq, copy_b, SPARK_GPU_COPY_HOST_TO_DEVICE) == SPARK_GPU_SUCCESS,
		SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaTapPlan(void *m, const SparkStageRunnerTapPlan *p)
{
	GemmaState *s = (GemmaState *)m;
	STG_REQ(s != 0, SPARK_STATUS_INVALID_ARGUMENT);
	return CudaStageTapPlanApplyC(
		GemmaCfg(s)->tag, "a layer output is its residual after the feed-forward add",
		p, s->tap_output, GemmaCfg(s)->layers, &s->tap_slab, &s->tap_stride, 0);
}

static inline uint32_t GemmaReportFieldsFn(const void *m, CudaStageReportField *f)
{
	const GemmaState *s = (const GemmaState *)m;
	return CudaStageStandardReport(GemmaBaseC(s), f, s->ffn_rows, s->expert_first);
}

static inline void GemmaLaneSharedCopy(void *to, const void *from)
{
	((GemmaState *)to)->full_inv_freq = ((const GemmaState *)from)->full_inv_freq;
	((GemmaState *)to)->pack.base.kv_error = ((const GemmaState *)from)->pack.base.kv_error;
}

static inline void GemmaInitSpec(CudaStageKvViewDesc kv[2], SparkGpuStageSpec *spec, const GemmaConfig *c)
{
	uint32_t fl = GemmaCountFull(c), sl = c->layers - fl, ps = c->page_slots,
		sb = 4u * GemmaSlidingKv(c), fb = 4u * GemmaFullKv(c);
	kv[0] = (CudaStageKvViewDesc){ 0u, sl ? sl : fl, 0u, ps, ps * (sl ? sb : fb), sl ? sb : fb, 0u,
		sl ? offsetof(GemmaState, sliding_views) : offsetof(GemmaState, full_views), 0 };
	kv[1] = (CudaStageKvViewDesc){ 1u, fl, 0u, ps, ps * fb, fb, 0u, offsetof(GemmaState, full_views), 0 };
	*spec = (SparkGpuStageSpec){
		c->tag, c->report_tag, c, c->tp_degree, c->hidden, c->vocab, c->layers, c->norm_epsilon,
		GEMMA_PACK_ALIGNMENT, 1u, 1u, (uint32_t)sizeof(GemmaState), SPARK_STATUS_OK, kv, sl ? 2u : 1u,
		GemmaAccepts, GemmaPrepare, GemmaConfigFn, GemmaShapeFn, GemmaPlan, GemmaHeadFn, 0, GemmaLayerTensorsFn,
		GemmaLayerBoundFn, 0, GemmaArrangeFn, GemmaUploadFn, 0, 0, GemmaReportFieldsFn, 0, 0, GemmaLaneSharedCopy, 0, 0
	};
}

#define GEMMA_DEFINE_STAGE(PREFIX, CFG, TAG_STR, NAME_STR, INTERFACE_FN) \
	CUDA_STAGE_DEFINE_OPEN(PREFIX, PREFIX##Open, 2u, GemmaInitSpec, CFG) \
	SPARK_GPU_STAGE_DEFINE_INTERFACE( \
		INTERFACE_FN, TAG_STR, NAME_STR, "official", PREFIX##Open, GemmaStep, \
		GemmaStepBegin, GemmaStepLayer, GemmaStepEnd, GemmaFrame, \
		.lane = SparkGpuStageLane, .keep_rows = GemmaKeepRows, .tap_plan = GemmaTapPlan)
