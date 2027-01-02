#include <math.h>
#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_device_stage_ext.h"
#include "sparkpipe/spark_river1_device_stage.h"

#define R1_ALIGN 128u
#define R1_LAYERS SPARK_RIVER1_LAYERS
#define R1_HIDDEN SPARK_RIVER1_HIDDEN
#define R1_VOCAB SPARK_RIVER1_VOCAB
#define R1_HEADS SPARK_RIVER1_HEADS
#define R1_HEAD_DIM SPARK_RIVER1_HEAD_DIM
#define R1_ROPE_DIM 64u
#define R1_WINDOW SPARK_RIVER1_WINDOW
#define R1_MLA_LATENT SPARK_RIVER1_MLA_LATENT
#define R1_STREAMS SPARK_RIVER1_STREAMS
#define R1_RESIDUAL (R1_STREAMS * R1_HIDDEN)
#define R1_MOE_LATENT SPARK_RIVER1_MOE_LATENT
#define R1_EXPERTS SPARK_RIVER1_EXPERTS
#define R1_TOP_K SPARK_RIVER1_TOP_K
#define R1_CONV_TAPS 4u
#define R1_KV_HEADS 8u
#define R1_MOE_INTER 1024u
#define R1_SHARED_INTER 2048u
#define R1_ENGRAM_DIM 3840u
#define R1_EPSILON 1.0e-6f
#define R1_COMPACT_2TB_BYTES (2199023255552ull)
#define R1_FULL_5TB_BYTES (5453574152192ull)
#define R1_N(a) (sizeof(a) / sizeof((a)[0]))
#define R1_LIN(st, q, x, xs, w, y, ys, r, in, out) \
	SparkDeviceLinearWeight((st), (q), (x), (xs), (w), (y), (ys), (r), (in), (out))

typedef struct R1Layer
{
	SparkDeviceHyper hyper[2];
	SparkTensor norm[2], latent_norm, router_w, router_b;
	SparkTensor k_conv, attn_conv, mlp_conv;
	SparkTensor engram_q, engram_k;
	SparkDeviceWeight q_proj, k_proj, v_proj, g_proj, o_proj;
	SparkDeviceWeight latent_down, latent_up, engram_kv;
	SparkDeviceWeight sh_gate, sh_up, sh_down;
	SparkDeviceLatentAttentionWeights mla;
	SparkDeviceExpertMatrix w1, w3, w2;
	uint32_t is_global;
	uint32_t is_engram;
} R1Layer;

typedef struct R1State
{
	SparkDeviceStageBase base;
	uint32_t tp_degree, local_heads, local_kv, local_experts, pack_variant;
	SparkDeviceAttentionShape local_attn;
	SparkDeviceAttentionRope local_rope;
	SparkDeviceLatentAttentionShape mla_shape;
	SparkDeviceLatentAttentionRope mla_rope;
	SparkDeviceHyper hc_head;
	SparkTensor final_norm;
	SparkTensor streams, post, comb, mixed, normed, partial;
	SparkTensor q_buf, k_buf, v_buf, g_buf, attn_out, records;
	SparkTensor latent_x, shared_gate, shared_act, shared_out;
	SparkTensor router_logits, engram_kv;
	SparkDeviceLatentAttentionScratch mla_scratch;
	SparkDeviceExpertsScratch experts;
	R1Layer layers[R1_LAYERS];
} R1State;

static uint32_t R1TpValid(uint32_t tp)
{
	if ( tp == 0u || (R1_HEADS % tp) != 0u )
		return 0u;
	if ( (R1_EXPERTS % tp) != 0u )
		return 0u;
	if ( tp <= R1_KV_HEADS )
		return (R1_KV_HEADS % tp) == 0u ? 1u : 0u;
	return (tp % R1_KV_HEADS) == 0u ? 1u : 0u;
}

static uint32_t R1IsGlobal(uint32_t layer)
{
	return ((layer % 4u) == 3u || layer == (R1_LAYERS - 1u)) ? 1u : 0u;
}

static uint32_t R1IsEngram(uint32_t layer)
{
	return (layer == SPARK_RIVER1_ENGRAM_L0 || layer == SPARK_RIVER1_ENGRAM_L1) ? 1u : 0u;
}

SDS_PRE_INIT_U32(R1PreInit, R1State, tp_degree)

static void R1Shapes(void *raw)
{
	R1State *s = (R1State *)raw;
	const uint32_t tp = s->tp_degree;
	s->pack_variant = SPARK_RIVER1_PACK_COMPACT_2TB;
	s->local_heads = R1_HEADS / tp;
	s->local_kv = tp >= R1_KV_HEADS ? 1u : (R1_KV_HEADS / tp);
	s->local_experts = R1_EXPERTS / tp;
	s->base.shape = (SparkDeviceStageShape){
		.tag = "sparkpipe_river1_base_device",
		.hidden = R1_HIDDEN, .vocab = R1_VOCAB, .layers = R1_LAYERS,
		.kv_layers = R1_LAYERS, .kv_heads = s->local_kv,
		.kv_head_dimension = R1_MLA_LATENT, .pack_alignment = R1_ALIGN,
		.epsilon = R1_EPSILON, .projection = SPARK_PROJECTION_GEMV
	};
	s->local_attn = (SparkDeviceAttentionShape){
		.heads = s->local_heads, .kv_heads = s->local_kv,
		.head_dimension = R1_HEAD_DIM, .rope_dimension = R1_ROPE_DIM,
		.rope_theta = 1000000.0, .epsilon = R1_EPSILON,
		.scale = 1.0f / sqrtf((float)R1_HEAD_DIM),
		.qk_plain = 1u, .window = R1_WINDOW
	};
	s->mla_shape = (SparkDeviceLatentAttentionShape){
		.heads = s->local_heads, .nope = R1_HEAD_DIM, .rope = 0u,
		.latent = R1_MLA_LATENT, .value_dimension = R1_HEAD_DIM,
		.rope_theta = 1.0, .epsilon = R1_EPSILON,
		.scale = 1.0f / sqrtf((float)R1_HEAD_DIM),
		.head_gate = SPARK_LATENT_GATE_ELEMENT, .query_lora = 1536u
	};
}

static SparkStatus R1Configure(void *raw, const SparkStageRunnerModelOpen *req)
{
	R1State *s = (R1State *)raw;
	SparkDeviceStage *st = &s->base.stage;
	(void)req;
	if ( R1TpValid(s->tp_degree) == 0u )
		return SparkDeviceStageRefuse(st, SPARK_STATUS_INVALID_ARGUMENT, "river1: invalid tp_degree");
	const SparkDeviceStageConfigValue cfg[] = {
		{ "hidden", R1_HIDDEN }, { "layers", R1_LAYERS }, { "vocab", R1_VOCAB },
		{ "heads", R1_HEADS }, { "kv_heads", R1_KV_HEADS }, { "head_dim", R1_HEAD_DIM },
		{ "mla_latent", R1_MLA_LATENT }, { "moe_latent", R1_MOE_LATENT },
		{ "moe_intermediate", R1_MOE_INTER }, { "shared_intermediate", R1_SHARED_INTER },
		{ "engram_dim", R1_ENGRAM_DIM }, { "experts", R1_EXPERTS }, { "top_k", R1_TOP_K },
		{ "streams", R1_STREAMS }, { "bos_token_id", SPARK_RIVER1_BOS_TOKEN_ID },
		{ "no_distill_centaur", SPARK_RIVER1_NO_DISTILL_CENTAUR }
	};
	SparkStatus status = SparkDeviceStageExpectConfig(st, cfg, R1_N(cfg));
	if ( status != SPARK_STATUS_OK )
		return status;
	uint32_t variant = SPARK_RIVER1_PACK_COMPACT_2TB;
	if ( SparkNamedPackConfigU32(&st->pack, "pack_variant", &variant) == SPARK_STATUS_OK )
	{
		if ( variant > SPARK_RIVER1_PACK_FULL_5TB )
			return SparkDeviceStageRefuse(st, SPARK_STATUS_INVALID_ARGUMENT, "river1: invalid pack_variant");
		s->pack_variant = variant;
	}
	return SPARK_STATUS_OK;
}

static uint32_t R1Pools(const void *raw, SparkDeviceStageRecurrentPlan *pools)
{
	const R1State *s = (const R1State *)raw;
	const uint64_t k_w = (uint64_t)s->local_kv * R1_HEAD_DIM;
	pools[0] = (SparkDeviceStageRecurrentPlan){ R1_LAYERS, k_w * R1_CONV_TAPS * 2u };
	pools[1] = (SparkDeviceStageRecurrentPlan){ R1_LAYERS, (uint64_t)R1_HIDDEN * R1_CONV_TAPS * 2u };
	pools[2] = (SparkDeviceStageRecurrentPlan){ R1_LAYERS, (uint64_t)R1_HIDDEN * R1_CONV_TAPS * 2u };
	return 3u;
}

static uint32_t R1Scratch(void *raw, SparkDeviceStageSlice *slices)
{
	R1State *s = (R1State *)raw;
	const SparkDeviceStage *st = &s->base.stage;
	const uint64_t rows = st->max_rows;
	const uint64_t qw = (uint64_t)s->local_heads * R1_HEAD_DIM;
	const uint64_t kvw = (uint64_t)s->local_kv * R1_HEAD_DIM;
	const uint64_t rec = SparkOpsAttentionScratchBytes(st->max_rows, s->local_heads, R1_HEAD_DIM, st->max_positions);
	const SparkDeviceStageSlice base_sl[] = {
		{ rows * R1_RESIDUAL * 4u, &s->streams },
		{ rows * R1_STREAMS * 4u, &s->post },
		{ rows * SPARK_HC_COMB_MIXES * 4u, &s->comb },
		{ rows * R1_HIDDEN * 2u, &s->mixed },
		{ rows * R1_HIDDEN * 2u, &s->normed },
		{ rows * R1_HIDDEN * 2u, &s->partial },
		{ rows * qw * 2u, &s->q_buf },
		{ rows * kvw * 2u, &s->k_buf },
		{ rows * kvw * 2u, &s->v_buf },
		{ rows * qw * 2u, &s->g_buf },
		{ rows * qw * 2u, &s->attn_out },
		{ rec, &s->records },
		{ rows * R1_MOE_LATENT * 2u, &s->latent_x },
		{ rows * (uint64_t)R1_SHARED_INTER * 4u, &s->shared_gate },
		{ rows * (uint64_t)R1_SHARED_INTER * 2u, &s->shared_act },
		{ rows * R1_MOE_LATENT * 2u, &s->shared_out },
		{ rows * R1_EXPERTS * 4u, &s->router_logits },
		{ rows * (R1_STREAMS + 1u) * R1_HIDDEN * 2u, &s->engram_kv }
	};
	const SdsLatentScratchReq lr = {
		st, s->local_heads, s->mla_shape.query_lora, R1_HEAD_DIM,
		R1_MLA_LATENT, R1_HEAD_DIM, R1_MLA_LATENT, 1u, rec, &s->mla_scratch
	};
	uint32_t n = SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, base_sl);
	n = SdsAppendLatentScratch(&lr, slices, n);
	return SparkDeviceStageAppendRoutedScratch(
		&s->experts, (uint64_t)st->max_rows * R1_TOP_K, R1_MOE_INTER, R1_MOE_LATENT, slices, n);
}

static SparkStatus R1AfterReserve(void *raw, const SparkStageRunnerModelOpen *req)
{
	R1State *s = (R1State *)raw;
	(void)req;
	SparkDeviceAttentionRopePrepare(&s->local_attn, &s->local_rope);
	SparkDeviceLatentAttentionRopePrepare(&s->mla_shape, s->local_heads, &s->mla_rope);
	return SPARK_STATUS_OK;
}

typedef struct R1ExpBindReq
{
	uint32_t layer, fmt, out_r, in_r;
	const char *name;
	SparkDeviceExpertMatrix *dst;
} R1ExpBindReq;

static SparkStatus R1BindOneExpert(
	R1State *s, const SparkStageRunnerDeviceWeights *w, const R1ExpBindReq *q)
{
	const SdsTripletReq req = {
		&s->base.stage, w, q->layer, s->local_experts, R1_TOP_K, R1_MOE_LATENT, R1_MOE_INTER,
		SPARK_MXFP8_GROUP, q->fmt, q->name, q->name, q->name, 0, 0, 0, q->dst, q->dst, q->dst
	};
	const SdsOneExp exp = { q->name, 0, q->out_r, q->in_r, q->dst };
	SparkStatus st = SdsBindOneExpert(&req, &exp);
	if ( st == SPARK_STATUS_OK && q->dst->values.bytes == 0u )
		return SparkDeviceStageRefuse(&s->base.stage, SPARK_STATUS_INVALID_ARGUMENT, "river1: empty expert");
	return st;
}

static SparkStatus R1BindExperts(R1State *s, const SparkStageRunnerDeviceWeights *w, uint32_t i)
{
	R1Layer *l = &s->layers[i];
	const uint32_t is_5tb = s->pack_variant == SPARK_RIVER1_PACK_FULL_5TB ? 1u : 0u;
	const uint32_t fmt_gu = is_5tb != 0u
		? SDS_EXP_BF16
		: (i <= SPARK_RIVER1_NVFP4_END_LAYER ? SDS_EXP_NVFP4_DOT : SDS_EXP_MXFP8_UNDER_FP8);
	const uint32_t fmt_dn = is_5tb != 0u ? SDS_EXP_BF16 : SDS_EXP_MXFP8_UNDER_FP8;
	const R1ExpBindReq r1 = { i, fmt_gu, R1_MOE_INTER, R1_MOE_LATENT, "w_gate", &l->w1 };
	const R1ExpBindReq r3 = { i, fmt_gu, R1_MOE_INTER, R1_MOE_LATENT, "w_up", &l->w3 };
	const R1ExpBindReq r2 = { i, fmt_dn, R1_MOE_LATENT, R1_MOE_INTER, "w_down", &l->w2 };
	SparkStatus st = R1BindOneExpert(s, w, &r1);
	SPARK_TRY(st, R1BindOneExpert(s, w, &r3));
	SPARK_TRY(st, R1BindOneExpert(s, w, &r2));
	return st;
}

static SparkStatus R1BindAttnEngram(R1State *s, const SparkStageRunnerDeviceWeights *w, uint32_t i)
{
	SparkDeviceStage *st = &s->base.stage;
	R1Layer *l = &s->layers[i];
	const uint32_t qw = s->local_heads * R1_HEAD_DIM;
	const uint32_t kvw = s->local_kv * R1_HEAD_DIM;
	SparkStatus status = SPARK_STATUS_OK;
	if ( l->is_global != 0u )
	{
		status = SparkDeviceLatentAttentionBind(st, w, i, &s->mla_shape, &l->mla);
	}
	else
	{
		const SdsWeightSpec lws[] = {
			{ "q_proj", qw, R1_HIDDEN, &l->q_proj },
			{ "k_proj", kvw, R1_HIDDEN, &l->k_proj },
			{ "v_proj", kvw, R1_HIDDEN, &l->v_proj },
			{ "g_proj", qw, R1_HIDDEN, &l->g_proj },
			{ "o_proj", R1_HIDDEN, qw, &l->o_proj }
		};
		status = SdsBindLayerWeights(st, w, i, lws, R1_N(lws));
		SPARK_TRY(status, SparkDeviceStageLayerTensor(
			st, w, i, "k_conv", "bf16", (uint64_t)kvw * R1_CONV_TAPS * 2u, &l->k_conv));
	}
	if ( l->is_engram != 0u )
	{
		SPARK_TRY(status, SparkDeviceStageLayerWeight(
			st, w, i, "engram_kv", (R1_STREAMS + 1u) * R1_HIDDEN, R1_HIDDEN, &l->engram_kv));
		SPARK_TRY(status, SparkDeviceStageLayerTensor(
			st, w, i, "engram_q", "bf16", (uint64_t)R1_STREAMS * R1_HIDDEN * 2u, &l->engram_q));
		SPARK_TRY(status, SparkDeviceStageLayerTensor(
			st, w, i, "engram_k", "bf16", (uint64_t)R1_HIDDEN * 2u, &l->engram_k));
	}
	return status;
}

static SparkStatus R1BindLayer(void *raw, const SparkStageRunnerDeviceWeights *w, uint32_t i, SdsLayerSlots *slots)
{
	R1State *s = (R1State *)raw;
	SparkDeviceStage *st = &s->base.stage;
	R1Layer *l = &s->layers[i];
	(void)slots;
	l->is_global = R1IsGlobal(i);
	l->is_engram = R1IsEngram(i);
	const SdsTensorSpec ts[] = {
		SdsBf16Spec("attn_norm", R1_HIDDEN, &l->norm[0]),
		SdsBf16Spec("mlp_norm", R1_HIDDEN, &l->norm[1]),
		SdsBf16Spec("latent_norm", R1_MOE_LATENT, &l->latent_norm),
		SdsBf16Spec("router", R1_EXPERTS * R1_MOE_LATENT, &l->router_w),
		{ "router_bias", "f32", (uint64_t)R1_EXPERTS * 4u, &l->router_b },
		SdsBf16Spec("attn_conv", R1_HIDDEN * R1_CONV_TAPS, &l->attn_conv),
		SdsBf16Spec("mlp_conv", R1_HIDDEN * R1_CONV_TAPS, &l->mlp_conv)
	};
	const SdsWeightSpec ws[] = {
		{ "latent_down", R1_MOE_LATENT, R1_HIDDEN, &l->latent_down },
		{ "latent_up", R1_HIDDEN, R1_MOE_LATENT, &l->latent_up },
		{ "sh_gate", R1_SHARED_INTER, R1_MOE_LATENT, &l->sh_gate },
		{ "sh_up", R1_SHARED_INTER, R1_MOE_LATENT, &l->sh_up },
		{ "sh_down", R1_MOE_LATENT, R1_SHARED_INTER, &l->sh_down }
	};
	SparkStatus status = SparkDeviceStageBindLayerHyper(
		st, w, i, "attn_hc", "_", SPARK_HC_COMB_MIXES, R1_RESIDUAL, 3u, &l->hyper[0]);
	SPARK_TRY(status, SparkDeviceStageBindLayerHyper(
		st, w, i, "ffn_hc", "_", SPARK_HC_COMB_MIXES, R1_RESIDUAL, 3u, &l->hyper[1]));
	SPARK_TRY(status, SdsBindLayerTensors(st, w, i, ts, R1_N(ts)));
	SPARK_TRY(status, SdsBindLayerWeights(st, w, i, ws, R1_N(ws)));
	SPARK_TRY(status, R1BindAttnEngram(s, w, i));
	SPARK_TRY(status, R1BindExperts(s, w, i));
	return status;
}

static SparkStatus R1BindWeights(void *raw, const SparkStageRunnerDeviceWeights *w)
{
	R1State *s = (R1State *)raw;
	SparkDeviceStage *st = &s->base.stage;
	SparkStatus status = SparkDeviceStageBindHyper(
		st, w, "hc_head", "_", R1_STREAMS, R1_RESIDUAL, 1u, &s->hc_head);
	SPARK_TRY(status, SdsBindBaseLayers(
		&s->base, w, SdsBf16Spec("final_norm", R1_HIDDEN, &s->final_norm), R1_LAYERS, R1BindLayer));
	return status;
}

static SparkHcParams R1HcParams(const SparkDeviceFrame *f, uint32_t mixes)
{
	return (SparkHcParams){
		.rows = f->t.rows, .streams = R1_STREAMS, .width = R1_HIDDEN, .mixes = mixes,
		.norm_epsilon = R1_EPSILON, .hc_epsilon = R1_EPSILON, .post_magnitude = 2.0f,
		.iterations = 20u, .sum_floor = 1.0e-6f
	};
}

typedef struct R1ConvReq
{
	uint32_t pool, layer, width;
	SparkTensor buf, weight;
} R1ConvReq;

static SparkStatus R1ShortConv(SparkDeviceStage *st, const SparkDeviceFrame *f, const R1ConvReq *r)
{
	const SparkConvParams cp = {
		.channels = r->width, .row_stride = r->width, .sequences = f->t.sequences.sequences,
		.kernel_taps = R1_CONV_TAPS, .commit = f->t.sequences.commit, .dilation = 1u
	};
	return SparkOpsCausalConv(
		st->ops, f->queue, SparkDeviceStageRecurrent(st, r->pool, r->layer),
		&f->t.sequences, r->buf, r->weight, r->buf, &cp);
}

static SparkStatus R1LocalAttn(R1State *s, const SparkDeviceFrame *f, const R1Layer *l, uint32_t i)
{
	SparkDeviceStage *st = &s->base.stage;
	const uint32_t rows = f->t.rows;
	const uint32_t qw = s->local_heads * R1_HEAD_DIM;
	const uint32_t kvw = s->local_kv * R1_HEAD_DIM;
	const SdsPagedGqaReq gqa = {
		st, f, i, s->local_heads, s->local_kv, R1_HEAD_DIM, kvw, R1_WINDOW,
		s->local_attn.scale, s->q_buf, s->k_buf, s->v_buf, &s->g_buf, s->records, s->attn_out
	};
	const R1ConvReq kc = { 0u, i, kvw, s->k_buf, l->k_conv };
	const R1ConvReq ac = { 1u, i, R1_HIDDEN, s->partial, l->attn_conv };
	SparkStatus status = R1_LIN(st, f->queue, s->normed, R1_HIDDEN, &l->q_proj, s->q_buf, qw, rows, R1_HIDDEN, qw);
	SPARK_TRY(status, R1_LIN(st, f->queue, s->normed, R1_HIDDEN, &l->k_proj, s->k_buf, kvw, rows, R1_HIDDEN, kvw));
	SPARK_TRY(status, R1_LIN(st, f->queue, s->normed, R1_HIDDEN, &l->v_proj, s->v_buf, kvw, rows, R1_HIDDEN, kvw));
	SPARK_TRY(status, R1_LIN(st, f->queue, s->normed, R1_HIDDEN, &l->g_proj, s->g_buf, qw, rows, R1_HIDDEN, qw));
	SPARK_TRY(status, R1ShortConv(st, f, &kc));
	SPARK_TRY(status, SparkOpsHeadRmsNormRope(
		st->ops, f->queue, s->q_buf, s->q_buf, f->t.positions, s->q_buf, &s->local_rope.query));
	SPARK_TRY(status, SparkOpsHeadRmsNormRope(
		st->ops, f->queue, s->k_buf, s->k_buf, f->t.positions, s->k_buf, &s->local_rope.key));
	SPARK_TRY(status, SdsPagedGqaAttend(&gqa));
	SPARK_TRY(status, R1_LIN(st, f->queue, s->attn_out, qw, &l->o_proj, s->partial, R1_HIDDEN, rows, qw, R1_HIDDEN));
	SPARK_TRY(status, R1ShortConv(st, f, &ac));
	return status;
}

static SparkStatus R1GlobalAttn(R1State *s, const SparkDeviceFrame *f, const R1Layer *l, uint32_t i)
{
	SparkDeviceStage *st = &s->base.stage;
	const R1ConvReq ac = { 1u, i, R1_HIDDEN, s->partial, l->attn_conv };
	SparkStatus status = SparkDeviceLatentAttention(
		st, f->queue, &s->mla_shape, &s->mla_rope, &f->t, &l->mla, i, &s->mla_scratch, s->normed, s->partial);
	SPARK_TRY(status, R1ShortConv(st, f, &ac));
	return status;
}

static SparkStatus R1LatentMoe(R1State *s, const SparkDeviceFrame *f, const R1Layer *l, uint32_t i)
{
	SparkDeviceStage *st = &s->base.stage;
	const uint32_t rows = f->t.rows;
	const SparkNormParams np = { .rows = rows, .dimension = R1_MOE_LATENT, .epsilon = R1_EPSILON };
	const SdsSigmoidMoeReq moe = {
		st, f->queue, s->latent_x, l->router_w, l->router_b, s->router_logits,
		&s->experts, &l->w1, &l->w3, &l->w2, rows, R1_MOE_LATENT,
		R1_EXPERTS, s->local_experts, R1_TOP_K, R1_MOE_INTER, s->tp_degree, 0u
	};
	const SdsSplitMlpPlan sh = {
		st, f, s->latent_x, s->shared_gate, s->shared_act, s->shared_out,
		R1_MOE_LATENT, R1_SHARED_INTER, SPARK_GATED_SILU, 0.0f
	};
	SparkRouteParams route;
	SparkStatus status = SparkDeviceLinearWeight(
		st, f->queue, s->normed, R1_HIDDEN, &l->latent_down,
		s->latent_x, R1_MOE_LATENT, rows, R1_HIDDEN, R1_MOE_LATENT);
	SPARK_TRY(status, SparkOpsRmsNormBf16(st->ops, f->queue, s->latent_x, l->latent_norm, s->latent_x, &np));
	SPARK_TRY(status, SdsSigmoidMoeRoute(&moe, &route));
	SPARK_TRY(status, SdsSplitMlpWeight(&sh, &l->sh_gate, &l->sh_up, &l->sh_down));
	SPARK_TRY(status, SparkOpsRouteCombineWeightedShared(
		st->ops, f->queue, s->experts.out, s->experts.weights, s->shared_out, s->latent_x, &route));
	const R1ConvReq mc = { 2u, i, R1_HIDDEN, s->partial, l->mlp_conv };
	SPARK_TRY(status, SparkDeviceLinearWeight(
		st, f->queue, s->latent_x, R1_MOE_LATENT, &l->latent_up,
		s->partial, R1_HIDDEN, rows, R1_MOE_LATENT, R1_HIDDEN));
	SPARK_TRY(status, R1ShortConv(st, f, &mc));
	return status;
}

static SparkStatus R1HcEnter(
	R1State *s, const SparkDeviceFrame *f, const SparkHcParams *hcp, const SparkDeviceHyper *h, SparkTensor norm_w)
{
	SparkDeviceStage *st = &s->base.stage;
	const SparkNormParams np = { .rows = f->t.rows, .dimension = R1_HIDDEN, .epsilon = R1_EPSILON };
	SparkStatus status = SparkOpsHcSite(
		st->ops, f->queue, s->streams, h->fn, h->base, h->scale, s->post, s->comb, s->mixed, hcp);
	SPARK_TRY(status, SparkOpsRmsNormBf16(st->ops, f->queue, s->mixed, norm_w, s->normed, &np));
	return status;
}

static SparkStatus R1HcExit(R1State *s, const SparkDeviceFrame *f, const SparkHcParams *hcp, SparkStatus status)
{
	if ( status != SPARK_STATUS_OK )
		return status;
	SparkDeviceStage *st = &s->base.stage;
	status = SparkDeviceStageAllReduce(st, f->queue, s->partial, f->t.rows);
	SPARK_TRY(status, SparkOpsHcPostCombF32(st->ops, f->queue, s->streams, s->post, s->comb, s->partial, hcp));
	return status;
}

static SparkStatus R1LayerStep(R1State *s, const SparkDeviceFrame *f, const SparkHcParams *hcp, uint32_t i)
{
	SparkDeviceStage *st = &s->base.stage;
	const R1Layer *l = &s->layers[i];
	SparkStatus status = SPARK_STATUS_OK;
	if ( l->is_engram != 0u )
	{
		const uint32_t ew = (R1_STREAMS + 1u) * R1_HIDDEN;
		const SparkGateParams gp = {
			.rows = f->t.rows, .streams = R1_STREAMS, .width = R1_HIDDEN,
			.epsilon = R1_EPSILON, .floor = 1.0e-6f
		};
		status = R1_LIN(st, f->queue, f->t.hidden, R1_HIDDEN, &l->engram_kv, s->engram_kv, ew, f->t.rows, R1_HIDDEN, ew);
		SPARK_TRY(status, SparkOpsStreamKeyGate(st->ops, f->queue, s->streams, s->engram_kv, l->engram_q, l->engram_k, &gp));
	}
	SPARK_TRY(status, R1HcEnter(s, f, hcp, &l->hyper[0], l->norm[0]));
	SPARK_TRY(status, l->is_global != 0u ? R1GlobalAttn(s, f, l, i) : R1LocalAttn(s, f, l, i));
	status = R1HcExit(s, f, hcp, status);
	SPARK_TRY(status, R1HcEnter(s, f, hcp, &l->hyper[1], l->norm[1]));
	SPARK_TRY(status, R1LatentMoe(s, f, l, i));
	status = R1HcExit(s, f, hcp, status);
	if ( status == SPARK_STATUS_OK )
		SparkDeviceStageLayerDone(st, i);
	return status;
}

static SparkStatus R1Step(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	R1State *s = (R1State *)model;
	SparkDeviceStage *st = &s->base.stage;
	SparkDeviceFrame f;
	SparkStatus status = SparkDeviceStageBeginFrame(st, step, queue, &f);
	if ( status != SPARK_STATUS_OK )
		return status;
	const SparkHcParams hcp = R1HcParams(&f, SPARK_HC_COMB_MIXES);
	const SparkHcParams hch = R1HcParams(&f, R1_STREAMS);
	const SparkNormParams np = { .rows = f.t.rows, .dimension = R1_HIDDEN, .epsilon = R1_EPSILON };
	status = SparkDeviceStageHyperExpand(st, f.queue, f.t.hidden, s->streams, f.t.rows, R1_STREAMS, R1_HIDDEN);
	if ( status != SPARK_STATUS_OK )
		return status;
	for ( uint32_t i = 0u; i < R1_LAYERS && status == SPARK_STATUS_OK; i++ )
		status = R1LayerStep(s, &f, &hcp, i);
	SPARK_TRY(status, SparkOpsHcMix(
		st->ops, f.queue, s->streams, s->hc_head.fn, s->hc_head.base,
		s->hc_head.scale, s->post, s->mixed, &hch));
	SPARK_TRY(status, SparkOpsRmsNormBf16(st->ops, f.queue, s->mixed, s->final_norm, f.t.hidden, &np));
	return status;
}

static SparkStatus R1Keep(void *m, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *q)
{
	R1State *s = (R1State *)m;
	return SparkDeviceStageKeepRelocateOnly(&s->base.stage, step, kept, q);
}

SDS_SPEC_AND_BIND(r1_device_spec, R1BindDevice, R1State, 1u, R1PreInit, R1Shapes, R1Configure,
	R1Pools, R1Scratch, R1AfterReserve, R1BindWeights)

static const uint32_t r1_tp_degrees[6] = { 1u, 2u, 4u, 8u, 16u, 32u };

#define R1_TP(n, idx) SPARK_DEVICE_STAGE_DEFINE_VARIANT_TP( \
	R1, river1_base, n, "sparkpipe_river1_base_device", "river-1-base", \
	&r1_device_spec, &r1_tp_degrees[idx], SparkDeviceStageClose, R1Step, R1Keep, R1BindDevice)

R1_TP(1, 0)
R1_TP(2, 1)
R1_TP(4, 2)
R1_TP(8, 3)
R1_TP(16, 4)
R1_TP(32, 5)

#define R1_AT6(fn, pfx, id) \
const SparkStageRunnerModelInterface *fn(uint32_t tp) \
{ \
	switch ( tp ) \
	{ \
	case 1u: return pfx##_##id##_tp1_Interface(); \
	case 2u: return pfx##_##id##_tp2_Interface(); \
	case 4u: return pfx##_##id##_tp4_Interface(); \
	case 8u: return pfx##_##id##_tp8_Interface(); \
	case 16u: return pfx##_##id##_tp16_Interface(); \
	case 32u: return pfx##_##id##_tp32_Interface(); \
	default: return 0; \
	} \
}

R1_AT6(SparkRiverDeviceStageModelAt, R1, river1_base)

SDS_DEFINE_TP1_ALIAS(SparkRiverDeviceStageModel, SparkRiverDeviceStageModelAt)

uint32_t SparkRiverPackPlan(
	uint32_t variant, uint32_t tp, uint32_t no_distill, SparkRiver1PackPlan *out)
{
	if ( !out || no_distill != SPARK_RIVER1_NO_DISTILL_CENTAUR || variant > 1u )
		return 0u;
	if ( !R1TpValid(tp) || !SparkRiverDeviceStageModelAt(tp) )
		return 0u;
	const uint64_t total = variant ? R1_FULL_5TB_BYTES : R1_COMPACT_2TB_BYTES;
	*out = (SparkRiver1PackPlan){
		variant, tp, R1_EXPERTS / tp, 1u, variant ? 0u : SPARK_RIVER1_NVFP4_END_LAYER,
		SPARK_RIVER1_ENGRAM_L0, SPARK_RIVER1_ENGRAM_L1,
		(total + tp - 1u) / tp, total, (64ull << 20)
	};
	return 1u;
}
