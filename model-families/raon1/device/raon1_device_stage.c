#include <math.h>
#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_raon1_device_stage.h"

#define R1_ALIGN 128u
#define R1_MAX_LAYERS 32u
#define R1_VOCAB 259840u
#define R1_KV_LORA 512u
#define R1_QK_NOPE 128u
#define R1_QK_ROPE 64u
#define R1_QK_DIM 192u
#define R1_V_DIM 128u
#define R1_SLOT 576u

typedef struct Raon1Variant
{
	const char *tag;
	uint32_t tp_degree, hidden, layers, rda_heads, mla_heads, q_lora, dense_inter, moe_inter, shared_inter;
	uint32_t experts, top_k, first_moe, tied_head, ple_dim;
} Raon1Variant;

typedef struct Raon1Layer
{
	SparkTensor in_norm, post_norm, attn_phi, attn_param, mlp_phi, mlp_param;
	SparkTensor dense_gate, dense_up, dense_down, sh_gate, sh_up, sh_down, router, router_bias;
	SparkDeviceLatentAttentionWeights mla;
	SparkDeviceChannelDeltaWeights rda;
	SparkDeviceExpertMatrix w1, w3, w2;
	uint32_t is_rda, rda_slot, mla_slot;
} Raon1Layer;

typedef struct Raon1State
{
	SparkDeviceStageBase base;
	const Raon1Variant *v;
	uint32_t rda_mask, rda_layers, mla_layers, local_rda_heads, local_mla_heads, dense_rows, shared_rows, local_experts;
	SparkDeviceLatentAttentionShape mla_shape;
	SparkDeviceLatentAttentionRope mla_rope;
	SparkDeviceChannelDeltaShape rda_shape;
	SparkTensor head_norm, normed, partial, shared_out, gate_buf, act_buf, router_logits;
	Raon1Layer layers[R1_MAX_LAYERS];
	SparkDeviceLatentAttentionScratch mla_scratch;
	SparkDeviceChannelDeltaScratch rda_scratch;
	SparkDeviceExpertsScratch experts;
} Raon1State;

static void Raon1PreInit(void *raw, const void *variant) { ((Raon1State *)raw)->v = (const Raon1Variant *)variant; }

static void Raon1Shapes(void *raw)
{
	Raon1State *s = (Raon1State *)raw;
	const Raon1Variant *v = s->v;
	const uint32_t tp = v->tp_degree;
	s->local_rda_heads = v->rda_heads / tp;
	s->local_mla_heads = v->mla_heads / tp;
	s->dense_rows = v->dense_inter / tp;
	s->shared_rows = v->shared_inter / tp;
	s->local_experts = v->experts / tp;
	s->mla_layers = v->layers == 25u ? 7u : 6u;
	s->rda_layers = v->layers - s->mla_layers;
	s->base.shape = (SparkDeviceStageShape){ .tag = v->tag, .hidden = v->hidden, .vocab = R1_VOCAB, .layers = v->layers,
		.kv_layers = v->layers, .kv_heads = 1u, .kv_head_dimension = R1_SLOT, .pack_alignment = R1_ALIGN, .epsilon = v->layers == 24u ? 1.0e-6f : 1.0e-5f,
		.tied_head = v->tied_head, .projection = SPARK_PROJECTION_GEMV, .prenormed_head = 1u };
	s->mla_shape = (SparkDeviceLatentAttentionShape){ .heads = v->mla_heads, .nope = R1_QK_NOPE, .rope = R1_QK_ROPE, .latent = R1_KV_LORA,
		.value_dimension = R1_V_DIM, .rope_theta = 10000.0, .epsilon = 1.0e-6f, .scale = 1.0f / sqrtf((float)R1_QK_DIM),
		.head_gate = SPARK_LATENT_GATE_ELEMENT, .query_lora = v->q_lora, .norm_bf16 = 1u, .tensor_prefix = "mla." };
	s->rda_shape = (SparkDeviceChannelDeltaShape){ .heads = s->local_rda_heads, .dimension = 128u, .conv_taps = 4u, .low_rank = 128u,
		.epsilon = 1.0e-5f, .l2_epsilon = 1.0e-6f, .minimum_log_decay = -16.0f, .gate_full_rank = 1u };
}

static uint32_t Raon1RecurrentPools(const void *raw, SparkDeviceStageRecurrentPlan *pools)
{
	const Raon1State *s = (const Raon1State *)raw;
	if ( s->rda_layers == 0u ) return 0u;
	pools[0] = (SparkDeviceStageRecurrentPlan){ s->rda_layers, SparkDeviceChannelDeltaStateBytes(&s->rda_shape) };
	pools[1] = (SparkDeviceStageRecurrentPlan){ s->rda_layers, SparkDeviceChannelDeltaWindowBytes(&s->rda_shape) };
	return 2u;
}

static SparkStatus Raon1Configure(void *raw, const SparkStageRunnerModelOpen *request)
{
	Raon1State *state = (Raon1State *)raw;
	const Raon1Variant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	(void)request;
	const SparkDeviceStageConfigValue cfg[] = { { "hidden", v->hidden }, { "layers", v->layers }, { "vocab", R1_VOCAB } };
	SparkStatus st = SparkDeviceStageExpectConfig(s, cfg, 3u);
	if ( st == SPARK_STATUS_OK && SparkNamedPackConfigU32(&s->pack, "rda_mask", &state->rda_mask) == SPARK_STATUS_OK )
	{
		uint32_t rc = 0u;
		for ( uint32_t i = 0u; i < v->layers; i++ ) if ( ((state->rda_mask >> i) & 1u) != 0u ) rc++;
		state->rda_layers = rc;
		state->mla_layers = v->layers - rc;
	}
	return st;
}

static uint32_t Raon1ScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	Raon1State *state = (Raon1State *)raw;
	const Raon1Variant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	const uint64_t rows = s->max_rows, hidden = v->hidden, heads = state->local_mla_heads;
	const uint64_t ffn = SparkDeviceStageMax(state->dense_rows, state->shared_rows);
	const SparkDeviceStageSlice plan[] = {
		{ rows * hidden * 2u, &state->normed }, { rows * hidden * 2u, &state->partial }, { rows * hidden * 2u, &state->shared_out },
		{ rows * 2u * ffn * 2u, &state->gate_buf }, { rows * ffn * 2u, &state->act_buf },
		{ v->experts > 0u ? rows * v->experts * sizeof(float) : 0u, &state->router_logits },
		{ rows * v->q_lora * 2u, &state->mla_scratch.query_lora }, { rows * heads * R1_QK_DIM * 2u, &state->mla_scratch.query },
		{ rows * R1_SLOT * 2u, &state->mla_scratch.kv }, { rows * heads * R1_V_DIM * 2u, &state->mla_scratch.gate },
		{ rows * heads * R1_SLOT * 2u, &state->mla_scratch.packed },
		{ SparkOpsAttentionScratchBytes(s->max_rows, state->local_mla_heads, R1_KV_LORA, s->max_positions), &state->mla_scratch.records },
		{ rows * heads * R1_KV_LORA * 2u, &state->mla_scratch.latent }, { rows * heads * R1_V_DIM * 2u, &state->mla_scratch.value }
	};
	uint32_t count = SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan);
	if ( state->rda_layers > 0u )
		count = SparkDeviceStageAppendChannelDeltaScratch(s, &state->rda_shape, state->rda_layers, 128u, &state->rda_scratch, slices, count);
	if ( v->experts > 0u )
		count = SparkDeviceStageAppendRoutedScratch(&state->experts, rows * v->top_k, v->moe_inter, hidden, slices, count);
	return count;
}

static SparkStatus Raon1AfterReserve(void *raw, const SparkStageRunnerModelOpen *request)
{
	Raon1State *s = (Raon1State *)raw;
	(void)request;
	SparkDeviceLatentAttentionRopePrepare(&s->mla_shape, s->local_mla_heads, &s->mla_rope);
	return SPARK_STATUS_OK;
}

static SparkStatus Raon1BindMxfp8(Raon1State *state, const SparkStageRunnerDeviceWeights *w, uint32_t i,
	const char *wn, const char *sn, uint64_t rows, uint64_t cols, SparkDeviceExpertMatrix *m)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t le = state->local_experts, top_k = state->v->top_k;
	SparkStatus st = SparkDeviceStageLayerTensor(s, w, i, wn, "fp8_e4m3", (uint64_t)le * rows * cols, &m->values);
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, sn, "u8", (uint64_t)le * rows * (cols / SPARK_MXFP8_GROUP), &m->scale));
	m->codec = SPARK_WEIGHT_CODEC_FP8_E4M3;
	m->scale_group = SPARK_MXFP8_GROUP;
	if ( st == SPARK_STATUS_OK ) SparkDeviceStageNoteRouted(s, m->values.bytes + m->scale.bytes, le, top_k);
	return st;
}

static SparkStatus Raon1BindLayer(Raon1State *state, const SparkStageRunnerDeviceWeights *w, uint32_t i, uint32_t *rda_s, uint32_t *mla_s)
{
	SparkDeviceStage *s = &state->base.stage;
	const Raon1Variant *v = state->v;
	Raon1Layer *l = &state->layers[i];
	const uint32_t H = v->hidden, lh = state->local_mla_heads, rh = state->local_rda_heads, rw = rh * 128u;
	l->is_rda = ((state->rda_mask >> i) & 1u);
	l->rda_slot = l->is_rda != 0u ? (*rda_s)++ : 0u;
	l->mla_slot = l->is_rda == 0u ? (*mla_s)++ : 0u;
	SparkStatus st = SparkDeviceStageLayerTensor(s, w, i, "in_norm", "bf16", (uint64_t)H * 2u, &l->in_norm);
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "post_norm", "bf16", (uint64_t)H * 2u, &l->post_norm));
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "attn_mhc.phi", "bf16", (uint64_t)18u * 4u * H * 2u, &l->attn_phi));
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "attn_mhc.param", "f32", 21u * sizeof(float), &l->attn_param));
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "mlp_mhc.phi", "bf16", (uint64_t)18u * 4u * H * 2u, &l->mlp_phi));
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "mlp_mhc.param", "f32", 21u * sizeof(float), &l->mlp_param));
	if ( l->is_rda != 0u )
	{
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "rda.qkv", 3u * rw, H, &l->rda.qkv));
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "rda.conv", "bf16", (uint64_t)3u * rw * 4u * 2u, &l->rda.conv));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "rda.fa", 128u, H, &l->rda.decay_down));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "rda.fb", rw, 128u, &l->rda.decay));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "rda.bw", 2u * rh, H, &l->rda.beta));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "rda.g", rw, H, &l->rda.gate));
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "rda.alog", "f32", (uint64_t)rh * sizeof(float), &l->rda.log_scale));
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "rda.dt", "f32", (uint64_t)rw * sizeof(float), &l->rda.bias));
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "rda.onorm", "bf16", 128u * 2u, &l->rda.norm));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "rda.o", H, rw, &l->rda.out));
	}
	else
	{
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "mla.qa", v->q_lora, H, &l->mla.query_down));
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "mla.qn", "bf16", (uint64_t)v->q_lora * 2u, &l->mla.query_norm));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "mla.qb", (uint64_t)lh * R1_QK_DIM, v->q_lora, &l->mla.query));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "mla.kva", R1_SLOT, H, &l->mla.kv));
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "mla.kvn", "bf16", R1_KV_LORA * 2u, &l->mla.kv_norm));
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "mla.kvb_kt", "bf16", (uint64_t)lh * R1_KV_LORA * R1_QK_NOPE * 2u, &l->mla.key_up));
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "mla.kvb_v", "bf16", (uint64_t)lh * R1_V_DIM * R1_KV_LORA * 2u, &l->mla.value_up));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "mla.g", (uint64_t)lh * R1_V_DIM, H, &l->mla.gate));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "mla.o", H, (uint64_t)lh * R1_V_DIM, &l->mla.out));
	}
	if ( v->experts == 0u || i < v->first_moe )
	{
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "mlp.gate", "bf16", (uint64_t)state->dense_rows * H * 2u, &l->dense_gate));
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "mlp.up", "bf16", (uint64_t)state->dense_rows * H * 2u, &l->dense_up));
		SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "mlp.down", "bf16", (uint64_t)H * state->dense_rows * 2u, &l->dense_down));
		return st;
	}
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "moe.router", "f32", (uint64_t)v->experts * H * sizeof(float), &l->router));
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "moe.bias", "f32", (uint64_t)v->experts * sizeof(float), &l->router_bias));
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "moe.sh_gate", "bf16", (uint64_t)state->shared_rows * H * 2u, &l->sh_gate));
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "moe.sh_up", "bf16", (uint64_t)state->shared_rows * H * 2u, &l->sh_up));
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "moe.sh_down", "bf16", (uint64_t)H * state->shared_rows * 2u, &l->sh_down));
	SPARK_TRY(st, Raon1BindMxfp8(state, w, i, "moe.w1", "moe.s1", v->moe_inter, H, &l->w1));
	SPARK_TRY(st, Raon1BindMxfp8(state, w, i, "moe.w3", "moe.s3", v->moe_inter, H, &l->w3));
	SPARK_TRY(st, Raon1BindMxfp8(state, w, i, "moe.w2", "moe.s2", H, v->moe_inter, &l->w2));
	return st;
}

static SparkStatus Raon1BindWeights(void *raw, const SparkStageRunnerDeviceWeights *w)
{
	Raon1State *state = (Raon1State *)raw;
	SparkDeviceStage *s = &state->base.stage;
	uint32_t rda_s = 0u, mla_s = 0u;
	SparkStatus st = SparkDeviceStageTensor(s, w, "head_norm", "bf16", (uint64_t)state->v->hidden * 2u, &state->head_norm);
	for ( uint32_t i = 0u; i < state->v->layers && st == SPARK_STATUS_OK; i++ )
		st = Raon1BindLayer(state, w, i, &rda_s, &mla_s);
	return st;
}

static SparkStatus Raon1SplitMlp(Raon1State *state, const SparkDeviceFrame *frame, SparkTensor g, SparkTensor u, SparkTensor d,
	uint32_t inter, SparkTensor out)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t rows = frame->t.rows, H = state->v->hidden;
	const SparkSiluMulParams sp = { .rows = rows, .dimension = inter, .input_stride = 2u * inter, .output_stride = inter };
	SparkStatus st = SparkDeviceLinear(s, frame->queue, state->normed, H, g, state->gate_buf, 2u * inter, rows, H, inter);
	SPARK_TRY(st, SparkDeviceLinear(s, frame->queue, state->normed, H, u,
		SparkTensorSlice(state->gate_buf, (uint64_t)inter * 2u, state->gate_buf.bytes - (uint64_t)inter * 2u), 2u * inter, rows, H, inter));
	SPARK_TRY(st, SparkOpsGatedMul(s->ops, frame->queue, state->gate_buf, state->act_buf, &sp, SPARK_GATED_SILU));
	SPARK_TRY(st, SparkDeviceLinear(s, frame->queue, state->act_buf, inter, d, out, H, rows, inter, H));
	return st;
}

static SparkStatus Raon1Moe(Raon1State *state, const SparkDeviceFrame *frame, const Raon1Layer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const Raon1Variant *v = state->v;
	const uint32_t rows = frame->t.rows;
	const SparkDeviceRoutedFfnShape ffn = { state->local_experts, v->top_k, v->moe_inter, SPARK_GATED_SILU, 1u, 0.0f, 0.0f, 0u };
	SparkRouteParams route;
	SparkStatus st = SparkDeviceStageRouteSigmoid(s, frame->queue, state->normed, l->router, l->router_bias, state->router_logits,
		&state->experts, rows, v->hidden, v->experts, state->local_experts, v->top_k, v->tp_degree, 1.0f, 1u, 0u, 0u, 0u, v->hidden, &route);
	SPARK_TRY(st, SparkDeviceRoutedFfn(s, frame->queue, &ffn, rows, &l->w1, &l->w3, &l->w2, &state->experts, state->normed));
	SPARK_TRY(st, Raon1SplitMlp(state, frame, l->sh_gate, l->sh_up, l->sh_down, state->shared_rows, state->shared_out));
	SPARK_TRY(st, SparkOpsRouteCombineShared(s->ops, frame->queue, state->experts.out, state->shared_out, state->partial, &route));
	return st;
}

static SparkStatus Raon1Step(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	Raon1State *state = (Raon1State *)model;
	const Raon1Variant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceFrame frame;
	SparkStatus st = SparkDeviceStageBeginFrame(s, step, queue, &frame);
	const SparkNormParams norm = SparkDeviceStageNormParams(frame.t.rows, v->hidden, 1.0e-5f);
	for ( uint32_t i = 0u; i < v->layers && st == SPARK_STATUS_OK; i++ )
	{
		const Raon1Layer *l = &state->layers[i];
		st = SparkOpsRmsNormBf16(s->ops, frame.queue, frame.t.hidden, l->in_norm, state->normed, &norm);
		SPARK_TRY(st, l->is_rda != 0u
			? SparkDeviceChannelDelta(s, frame.queue, &state->rda_shape, &frame.t, &l->rda, l->rda_slot, &state->rda_scratch, state->normed, state->partial)
			: SparkDeviceLatentAttention(s, frame.queue, &state->mla_shape, &state->mla_rope, &frame.t, &l->mla, i, &state->mla_scratch, state->normed, state->partial));
		SPARK_TRY(st, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(st, SparkDeviceStageAddRows(s, &frame, state->partial));
		SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame.queue, frame.t.hidden, l->post_norm, state->normed, &norm));
		SPARK_TRY(st, (v->experts == 0u || i < v->first_moe)
			? Raon1SplitMlp(state, &frame, l->dense_gate, l->dense_up, l->dense_down, state->dense_rows, state->partial)
			: Raon1Moe(state, &frame, l));
		SPARK_TRY(st, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(st, SparkDeviceStageAddRows(s, &frame, state->partial));
		SPARK_TRY(st, SparkDeviceStageLayerDoneDump(s, &frame, i));
	}
	SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame.queue, frame.t.hidden, state->head_norm, frame.t.hidden, &norm));
	return st;
}

static SparkStatus Raon1KeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *queue)
{
	Raon1State *state = (Raon1State *)model;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceKeepTensors keep;
	SparkStatus st = SparkDeviceStageKeepTables(s, step, kept, &keep);
	if ( st == SPARK_STATUS_OK && step->tree != 0u ) st = SparkDeviceStageKeepRelocate(s, queue, step, &keep);
	for ( uint32_t i = 0u; i < state->v->layers && st == SPARK_STATUS_OK; i++ )
		if ( state->layers[i].is_rda != 0u )
			st = SparkDeviceChannelDeltaKeep(s, queue, &state->rda_shape, &keep, &state->layers[i].rda, state->layers[i].rda_slot, &state->rda_scratch);
	return st;
}

static const SparkDeviceStageSpec raon1_device_spec = { sizeof(Raon1State), 0u, Raon1PreInit, Raon1Shapes, Raon1Configure,
	Raon1RecurrentPools, Raon1ScratchSlices, Raon1AfterReserve, Raon1BindWeights, 0, 0 };
static SparkStatus Raon1BindDevice(void *m, const SparkStageRunnerDeviceWeights *w, SparkStageRunnerModelGeometry *g)
{ return SparkDeviceStageModelBindDevice(&raon1_device_spec, m, w, g); }

#define RAON1_MINI_V(tp) { "sparkpipe_raon1_mini_device", (tp), 2560u, 25u, 40u, 40u, 576u, 12032u, 1088u, 1088u, 128u, 6u, 1u, 0u, 0u }
#define RAON1_NANO_V(tp) { "sparkpipe_raon1_nano_device", (tp), 1536u, 24u, 16u, 32u, 512u, 6144u, 0u, 0u, 0u, 0u, 24u, 1u, 256u }

static const Raon1Variant raon1_mini_variants[4] = { RAON1_MINI_V(1u), RAON1_MINI_V(2u), RAON1_MINI_V(4u), RAON1_MINI_V(8u) };
static const Raon1Variant raon1_nano_variants[4] = { RAON1_NANO_V(1u), RAON1_NANO_V(2u), RAON1_NANO_V(4u), RAON1_NANO_V(8u) };

SPARK_DEVICE_STAGE_DEFINE_TP4(SparkRaon1MiniDeviceStageModelAt, Raon1, raon1_mini, "sparkpipe_raon1_mini_device", "raon-1-mini",
	&raon1_device_spec, raon1_mini_variants, SparkDeviceStageClose, Raon1Step, Raon1KeepRows, Raon1BindDevice)
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkRaon1NanoDeviceStageModelAt, Raon1, raon1_nano, "sparkpipe_raon1_nano_device", "raon-1-nano",
	&raon1_device_spec, raon1_nano_variants, SparkDeviceStageClose, Raon1Step, Raon1KeepRows, Raon1BindDevice)
