#include <math.h>
#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_device_stage_ext.h"
#include "sparkpipe/spark_nemotron_h_device_stage.h"

#define NH_ALIGN 128u
#define NH_MAX_LAYERS 96u
#define NH_VOCAB 131072u

typedef struct NemHVariant
{
	const char *tag;
	uint32_t tp_degree, hidden, layers, mamba_heads, mamba_dim, ssm_state, n_groups, conv_taps;
	uint32_t attn_heads, kv_heads, head_dim, dense_inter, moe_latent, moe_inter, share_inter, experts, top_k;
	uint32_t mamba_layers, attn_layers;
} NemHVariant;

typedef struct NemHLayer
{
	SparkTensor norm, conv_w, conv_b, a_log, d_vec, dt_bias, m_norm, router_bias;
	SparkDeviceWeight m_in, m_out, q_proj, k_proj, v_proj, o_proj, mlp_up, mlp_down, moe_gate, fc1_lat, fc2_lat;
	SparkDeviceExpertMatrix sh_up, sh_down, moe_up, moe_down;
	uint32_t block_type, mamba_slot, attn_slot;
} NemHLayer;

typedef struct NemHState
{
	SparkDeviceStageBase base;
	const NemHVariant *v;
	uint32_t local_mamba_heads, local_groups, local_attn_heads, local_kv_heads, dense_rows, share_rows, local_experts;
	uint32_t mamba_layers, attn_layers, use_rope, rotary_dim;
	float eps, rope_theta, routed_scale, dt_min, dt_max;
	uint8_t block_types[NH_MAX_LAYERS];
	SparkDeviceAttentionShape attn_shape;
	SparkDeviceAttentionRope rope;
	SparkTensor head_norm, normed, partial, shared_out, m_proj, m_conv, m_y, m_snap, m_out, q_buf, k_buf, v_buf,
		attn_out, records;
	SparkTensor dense_act, moe_lat, router_logits, zero_route, m_keep;
	NemHLayer layers[NH_MAX_LAYERS];
	SparkDeviceExpertsScratch experts;
} NemHState;

SDS_PRE_INIT_PTR(NemHPreInit, NemHState, NemHVariant, v)

static void NemHShapes(void *raw) {
	NemHState *s = (NemHState *)raw;
	const NemHVariant *v = s->v;
	const uint32_t tp = v->tp_degree;
	s->local_mamba_heads = v->mamba_heads / tp;
	s->local_groups = tp <= v->n_groups ? (v->n_groups / tp) : 1u;
	s->local_attn_heads = v->attn_heads / tp;
	s->local_kv_heads = tp <= v->kv_heads ? (v->kv_heads / tp) : 1u;
	s->dense_rows = v->dense_inter / tp;
	s->share_rows = v->share_inter / tp;
	s->local_experts = v->experts / tp;
	s->mamba_layers = v->mamba_layers;
	s->attn_layers = v->attn_layers;
	s->eps = 1.0e-5f;
	s->rope_theta = 500000.0f;
	s->routed_scale = 1.0f;
	s->dt_min = 0.0f;
	s->dt_max = 1.0e30f;
	s->base.shape = (SparkDeviceStageShape){ .tag = v->tag, .hidden = v->hidden, .vocab = NH_VOCAB,
		.layers = v->layers,
		.kv_layers = v->attn_layers, .kv_heads = s->local_kv_heads, .kv_head_dimension = v->head_dim,
			.pack_alignment = NH_ALIGN,
		.epsilon = s->eps, .projection = SPARK_PROJECTION_GEMV, .prenormed_head = 1u };
	s->attn_shape = (SparkDeviceAttentionShape){ .heads = s->local_attn_heads, .kv_heads = s->local_kv_heads,
		.head_dimension = v->head_dim,
		.rope_dimension = 0u, .rope_theta = s->rope_theta, .epsilon = s->eps,
			.scale = 1.0f / sqrtf((float)v->head_dim),
			.qk_plain = 1u };
}

static uint32_t NemHRecurrentPools(const void *raw, SparkDeviceStageRecurrentPlan *pools) {
	const NemHState *s = (const NemHState *)raw;
	const uint64_t ssm_b = (uint64_t)s->local_mamba_heads * s->v->mamba_dim * s->v->ssm_state * sizeof(float);
	const uint64_t conv_c = (uint64_t)s->local_mamba_heads * s->v->mamba_dim + 2u * (uint64_t)s->local_groups *
		s->v->ssm_state;
	pools[0] = (SparkDeviceStageRecurrentPlan){ s->mamba_layers, ssm_b };
	pools[1] = (SparkDeviceStageRecurrentPlan){ s->mamba_layers, conv_c * s->v->conv_taps * sizeof(uint16_t) };
	return 2u;
}

static void NemHReadF32(const SparkNamedPack *pack, const char *key, float *out)
{
	uint32_t bits = 0u;
	if ( SparkNamedPackConfigU32(pack, key, &bits) == SPARK_STATUS_OK ) memcpy(out, &bits, sizeof(*out));
}
static SparkStatus NemHConfigure(void *raw, const SparkStageRunnerModelOpen *request)
{
	NemHState *state = (NemHState *)raw;
	const NemHVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	(void)request;
	const SparkDeviceStageConfigValue cfg[] = { { "hidden", v->hidden }, { "layers", v->layers }, { "vocab",
		NH_VOCAB } };
	SparkStatus st = SparkDeviceStageExpectConfig(s, cfg, 3u);
	if ( st != SPARK_STATUS_OK ) return st;
	uint32_t m_cnt = 0u, a_cnt = 0u, words = (v->layers + 15u) / 16u;
	for ( uint32_t w = 0u; w < words; w++ )
	{
		char key[32];
		uint32_t bits = 0u;
		snprintf(key, sizeof(key), "layer_types_%u", w);
		if ( SparkNamedPackConfigU32(&s->pack, key, &bits) == SPARK_STATUS_OK )
			for ( uint32_t b = 0u; b < 16u && w * 16u + b < v->layers; b++ )
				state->block_types[w * 16u + b] = (uint8_t)((bits >> (2u * b)) & 3u);
	}
	for ( uint32_t i = 0u; i < v->layers; i++ )
	{
		if ( state->block_types[i] == 0u ) m_cnt++;
		else if ( state->block_types[i] == 1u ) a_cnt++;
	}
	if ( m_cnt != 0u ) state->mamba_layers = m_cnt;
	if ( a_cnt != 0u ) { state->attn_layers = a_cnt;
		state->base.shape.kv_layers = a_cnt;
	}
	NemHReadF32(&s->pack, "routed_scaling_bits", &state->routed_scale);
	NemHReadF32(&s->pack, "dt_min_bits", &state->dt_min);
	NemHReadF32(&s->pack, "dt_max_bits", &state->dt_max);
	return SPARK_STATUS_OK;
}

static uint64_t NemHRecBytes(const NemHState *st)
{
	const SparkDeviceStage *s = &st->base.stage;
	return SparkOpsAttentionScratchBytes(s->max_rows, st->local_attn_heads, st->v->head_dim, s->max_positions);
}

static uint32_t NemHScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	NemHState *state = (NemHState *)raw;
	const NemHVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	const uint64_t rows = s->max_rows, d_in = (uint64_t)state->local_mamba_heads * v->mamba_dim,
		db = rows * d_in * 2u;
	const uint64_t m_rows = 2u * d_in + 2u * (uint64_t)state->local_groups * v->ssm_state + state->local_mamba_heads;
	const uint64_t qw = (uint64_t)state->local_attn_heads * v->head_dim,
		kvw = (uint64_t)state->local_kv_heads * v->head_dim;
	const uint64_t ffn = SparkDeviceStageMax(state->dense_rows, state->share_rows),
		edim = v->moe_latent != 0u ? v->moe_latent : v->hidden;
	const uint64_t hb = rows * v->hidden * 2u, mb = rows * m_rows * 2u, qb = rows * qw * 2u, kb = rows * kvw * 2u;
	const SparkDeviceStageSlice plan[] = {
		{ hb, &state->normed }, { hb, &state->partial }, { hb, &state->shared_out },
		{ mb, &state->m_proj }, { mb, &state->m_conv }, { 2u * db, &state->m_y },
		{ SPARK_DELTA_SNAPSHOT_MAX * d_in * v->ssm_state * 4u, &state->m_snap }, { db, &state->m_out },
		{ qb, &state->q_buf }, { kb, &state->k_buf }, { kb, &state->v_buf },
		{ qb, &state->attn_out }, { NemHRecBytes(state), &state->records },
		{ rows * SparkDeviceStageMax(ffn, 1u) * 2u, &state->dense_act }, { rows * edim * 2u, &state->moe_lat },
		{ rows * v->experts * sizeof(float), &state->router_logits }, { rows * sizeof(uint32_t), &state->zero_route },
		{ state->mamba_layers * m_rows * s->verify_rows * 2u, &state->m_keep }, { m_rows * v->hidden * 2u,
			&s->dequant } };
	return SparkDeviceStageAppendRoutedScratch(&state->experts, rows * v->top_k, v->moe_inter, edim, slices,
		SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan));
}

SDS_AFTER_RESERVE_ATTN1(NemHAfterReserve, NemHState, attn_shape, rope)
static SparkTensor NemHKeepSlab(const NemHState *s, uint32_t slot, uint32_t loc_r)
{ const uint64_t b = (uint64_t)s->base.stage.verify_rows * loc_r * 2u;
	return SparkTensorSlice(s->m_keep, (uint64_t)slot * b, b);
}

static SparkStatus NemHBindExpert(
	NemHState *state, const SparkStageRunnerDeviceWeights *w, uint32_t i, const SdsOneExp *e, uint32_t shared)
{
	SparkDeviceStage *s = &state->base.stage;
	const uint32_t le = shared != 0u ? 1u : state->local_experts, tk = shared != 0u ? 1u : state->v->top_k;
	const SdsExpertReq br = { s, w, i, e->name, e->rows, e->cols, le, tk, 128u, 0u };
	if ( SdsBindRoutedExpert(&br, e->mat) == SPARK_STATUS_OK )
		return SPARK_STATUS_OK;
	const SdsNvfp4Req nr = { s, w, i, e->name, "nvfp4", "u8", e->rows, e->cols, le, tk };
	if ( SdsBindNvfp4Expert(&nr, e->mat) == SPARK_STATUS_OK )
		return SPARK_STATUS_OK;
	return SparkDeviceStageBindExpertMatrix(s, w, i, e->name, "fp8_e4m3", ".", "f32",
		SPARK_WEIGHT_CODEC_FP8_E4M3, 0u, le, tk, (uint64_t)le * e->rows * e->cols,
			(uint64_t)le * sizeof(float), e->mat);
}
static SparkStatus NemHBindMamba(
	NemHState *state,
	const SparkStageRunnerDeviceWeights *w,
	uint32_t i,
	SparkStatus st)
{
	SparkDeviceStage *s = &state->base.stage;
	const NemHVariant *v = state->v;
	NemHLayer *l = &state->layers[i];
	const uint32_t d_in = state->local_mamba_heads * v->mamba_dim;
	const uint32_t loc_c = d_in + 2u * state->local_groups * v->ssm_state;
	const uint32_t loc_r = 2u * d_in + 2u * state->local_groups * v->ssm_state + state->local_mamba_heads;
	const uint64_t h_f32 = (uint64_t)state->local_mamba_heads * sizeof(float);
	SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "mamba.in_proj", loc_r, v->hidden, &l->m_in));
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "mamba.conv_w", "bf16", (uint64_t)loc_c * v->conv_taps * 2u,
		&l->conv_w));
	(void)SparkDeviceStageLayerTensor(s, w, i, "mamba.conv_b", "bf16", (uint64_t)loc_c * 2u, &l->conv_b);
	const SdsTensorSpec ts[4] = {
		{ "mamba.a_log", "f32", h_f32, &l->a_log }, { "mamba.d", "f32", h_f32, &l->d_vec },
		{ "mamba.dt_bias", "f32", h_f32, &l->dt_bias }, { "mamba.norm", "bf16", (uint64_t)d_in * 2u, &l->m_norm }
	};
	SPARK_TRY(st, SdsBindLayerTensors(s, w, i, ts, 4u));
	SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "mamba.out_proj", v->hidden, d_in, &l->m_out));
	return st;
}

static SparkStatus NemHBindMoe(
	NemHState *state, const SparkStageRunnerDeviceWeights *w, uint32_t i, SparkStatus st)
{
	SparkDeviceStage *s = &state->base.stage;
	const NemHVariant *v = state->v;
	NemHLayer *l = &state->layers[i];
	const uint32_t H = v->hidden;
	const uint32_t edim = v->moe_latent != 0u ? v->moe_latent : H;
	SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "moe.gate", v->experts, H, &l->moe_gate));
	(void)SparkDeviceStageLayerTensor(s, w, i, "moe.router_bias", "f32", (uint64_t)v->experts * sizeof(float),
		&l->router_bias);
	if ( v->moe_latent != 0u )
	{
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "moe.fc1_latent", v->moe_latent, H, &l->fc1_lat));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "moe.fc2_latent", H, v->moe_latent, &l->fc2_lat));
	}
	if ( state->share_rows != 0u ) {
		const SdsOneExp su = { "share.up_proj", 0, state->share_rows, H, &l->sh_up };
		const SdsOneExp sd = { "share.down_proj", 0, H, state->share_rows, &l->sh_down };
		SPARK_TRY(st, NemHBindExpert(state, w, i, &su, 1u));
		SPARK_TRY(st, NemHBindExpert(state, w, i, &sd, 1u));
	}
	const SdsOneExp mu = { "moe.up", 0, v->moe_inter, edim, &l->moe_up };
	const SdsOneExp md = { "moe.down", 0, edim, v->moe_inter, &l->moe_down };
	SPARK_TRY(st, NemHBindExpert(state, w, i, &mu, 0u));
	SPARK_TRY(st, NemHBindExpert(state, w, i, &md, 0u));
	return st;
}


static SparkStatus NemHBindLayer(void *raw, const SparkStageRunnerDeviceWeights *w, uint32_t i,
	SdsLayerSlots *slots)
{
	NemHState *state = (NemHState *)raw;
	uint32_t *m_cur = &slots->first;
	uint32_t *a_cur = &slots->second;
	SparkDeviceStage *s = &state->base.stage;
	const NemHVariant *v = state->v;
	NemHLayer *l = &state->layers[i];
	const uint32_t H = v->hidden, bt = state->block_types[i];
	l->block_type = bt;
	l->mamba_slot = bt == 0u ? (*m_cur)++ : 0u;
	l->attn_slot = bt == 1u ? (*a_cur)++ : 0u;
	SparkStatus st = SparkDeviceStageLayerTensor(s, w, i, "norm", "bf16", (uint64_t)H * 2u, &l->norm);
	if ( bt == 0u )
	{
		return NemHBindMamba(state, w, i, st);
	}
	if ( bt == 1u )
	{
		const uint32_t qw = state->local_attn_heads * v->head_dim, kvw = state->local_kv_heads * v->head_dim;
		const SdsWeightSpec ws[4] = {
			{ "attn.q_proj", qw, H, &l->q_proj }, { "attn.k_proj", kvw, H, &l->k_proj },
			{ "attn.v_proj", kvw, H, &l->v_proj }, { "attn.o_proj", H, qw, &l->o_proj }
		};
		SPARK_TRY(st, SdsBindLayerWeights(s, w, i, ws, 4u));
		return st;
	}
	if ( bt == 2u )
	{
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "mlp.up_proj", state->dense_rows, H, &l->mlp_up));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "mlp.down_proj", H, state->dense_rows, &l->mlp_down));
		return st;
	}
	return NemHBindMoe(state, w, i, st);
}
_Static_assert(offsetof(NemHState, base) == 0u, "base at 0");
static SparkStatus NemHBindWeights(void *raw, const SparkStageRunnerDeviceWeights *w)
{
	NemHState *state = (NemHState *)raw;
	return SdsBindBaseLayers(&state->base, w,
		SdsBf16Spec("head_norm", state->v->hidden, &state->head_norm), state->v->layers, NemHBindLayer);
},
		state->v->layers, NemHBindLayer);
}

static SparkSsmParams NemHSsmParams(const NemHState *state, uint32_t rows, const SparkOpsSequences *seq)
{
	const NemHVariant *v = state->v;
	const uint32_t d_in = state->local_mamba_heads * v->mamba_dim,
		loc_c = d_in + 2u * state->local_groups * v->ssm_state;
	const uint32_t loc_r = 2u * d_in + 2u * state->local_groups * v->ssm_state + state->local_mamba_heads;
	return (SparkSsmParams){ .rows = rows, .sequences = seq->sequences, .heads = state->local_mamba_heads,
		.head_dimension = v->mamba_dim, .state_dimension = v->ssm_state, .groups = state->local_groups,
		.conv_stride = loc_r, .proj_stride = loc_r, .dt_offset = d_in + loc_c, .commit = seq->commit,
		.tree = seq->tree, .dt_min = state->dt_min, .dt_max = state->dt_max, .epsilon = state->eps };
}
static SparkStatus NemHConvScan(
	NemHState *st, SparkDeviceQueue *q, const NemHLayer *l, const SparkOpsSequences *seq, uint32_t rows)
{
	SparkDeviceStage *s = &st->base.stage;
	const NemHVariant *v = st->v;
	const uint32_t d_in = st->local_mamba_heads * v->mamba_dim, loc_c = d_in + 2u * st->local_groups * v->ssm_state;
	const uint32_t loc_r = d_in + loc_c + st->local_mamba_heads, sl = l->mamba_slot;
	const uint64_t db = (uint64_t)d_in * 2u;
	const SparkConvParams cp = {
		.channels = loc_c, .row_stride = loc_r, .sequences = seq->sequences,
		.kernel_taps = v->conv_taps, .commit = seq->commit, .tree = seq->tree, .swish_once = 1u
	};
	const SparkSsmParams sp = NemHSsmParams(st, rows, seq);
	SparkStatus status = SparkOpsCausalConvBiased(s->ops, q, SparkDeviceStageRecurrent(s, 1u, sl), seq,
		SparkTensorSlice(st->m_proj, db, st->m_proj.bytes - db),
		l->conv_w, l->conv_b.bytes != 0u ? &l->conv_b : 0, st->m_conv, &cp);
	SPARK_TRY(status, SparkOpsSsmScan(s->ops, q, SparkDeviceStageRecurrent(s, 0u, sl), seq,
		st->m_conv, st->m_proj, l->a_log, l->d_vec, l->dt_bias, st->m_y, &sp));
	return status;
}

static SparkStatus NemHMambaStep(NemHState *state, const SparkDeviceFrame *frame, const NemHLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceQueue *q = frame->queue;
	const NemHVariant *v = state->v;
	const uint32_t rows = frame->t.rows, H = v->hidden, d_in = state->local_mamba_heads * v->mamba_dim;
	const uint32_t loc_r = 2u * d_in + 2u * state->local_groups * v->ssm_state + state->local_mamba_heads;
	SparkOpsSequences seq = frame->t.sequences;
	if ( seq.tree != 0u ) seq.snapshots = state->m_snap;
	const SparkSsmParams sp = NemHSsmParams(state, rows, &seq);
	SparkStatus st = SparkDeviceLinearWeight(s, q, state->normed, H, &l->m_in, state->m_proj, loc_r, rows, H, loc_r);
	if ( st == SPARK_STATUS_OK && seq.commit == 0u )
		st = SparkDeviceCopy(q, NemHKeepSlab(state, l->mamba_slot, loc_r).range,
			state->m_proj.range, (uint64_t)rows * loc_r * sizeof(uint16_t));
	SPARK_TRY(st, NemHConvScan(state, q, l, &seq, rows));
	SPARK_TRY(st, SparkOpsSsmNormGate(s->ops, q, state->m_y, state->m_proj, l->m_norm, state->m_out, &sp));
	SPARK_TRY(st, SparkDeviceLinearWeight(s, q, state->m_out, d_in, &l->m_out, state->partial, H, rows, d_in, H));
	return st;
}
static SparkStatus NemHAttnStep(NemHState *state, const SparkDeviceFrame *frame, const NemHLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const NemHVariant *v = state->v;
	const uint32_t rows = frame->t.rows, H = v->hidden;
	const uint32_t qw = state->local_attn_heads * v->head_dim, kvw = state->local_kv_heads * v->head_dim;
	const SdsPagedGqaReq req = {
		s, frame, l->attn_slot, state->local_attn_heads, state->local_kv_heads, v->head_dim, 0u, 0u,
		1.0f / sqrtf((float)v->head_dim), state->q_buf, state->k_buf, state->v_buf, 0, state->records, state->attn_out
	};
	SparkStatus st = SparkDeviceLinearWeight(s, frame->queue, state->normed, H, &l->q_proj,
		state->q_buf, qw, rows, H, qw);
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->normed, H, &l->k_proj, state->k_buf,
		kvw, rows, H, kvw));
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->normed, H, &l->v_proj, state->v_buf,
		kvw, rows, H, kvw));
	SPARK_TRY(st, SdsPagedGqaAttend(&req));
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->attn_out, qw, &l->o_proj, state->partial, H,
		rows, qw, H));
	return st;
}

static SparkStatus NemHShareLin(
	NemHState *st, SparkDeviceQueue *q, const SparkDeviceExpertMatrix *m, const SparkTensor io[2],
		const uint32_t rkn[3])
{
	if ( m->codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 ) {
		const SparkGemvParams gp = {
			.rows = rkn[0], .input_dimension = rkn[1], .input_stride = rkn[1], .output_dimension = rkn[2],
			.output_stride = rkn[2], .projection = SPARK_PROJECTION_GEMV, .route_divisor = 1u,
			.row_exact = st->base.stage.step_exact
		};
		return SparkOpsLinearRoutedNvfp4(
			st->base.stage.ops, q, io[0], m->values, m->scale, m->global, io[1], st->zero_route, 1u, &gp);
	}
	const SparkDeviceWeight w = { .values = m->values, .scale = m->scale, .scale_group = m->scale_group };
	return SparkDeviceLinearWeight(&st->base.stage, q, io[0], rkn[1], &w, io[1], rkn[2], rkn[0], rkn[1], rkn[2]);
}

static SparkStatus NemHRoutedPair(
	NemHState *st, SparkDeviceQueue *q, const NemHLayer *l, SparkTensor moe_in, const uint32_t rde[3])
{
	SparkDeviceStage *s = &st->base.stage;
	const NemHVariant *v = st->v;
	const SparkGemvParams up_p = {
		.rows = rde[0], .input_dimension = rde[1], .input_stride = rde[1], .output_dimension = rde[2],
		.output_stride = rde[2], .projection = SPARK_PROJECTION_GEMV, .route_divisor = v->top_k,
			.row_exact = s->step_exact
	};
	const SparkGemvParams dn_p = {
		.rows = rde[0], .input_dimension = rde[2], .input_stride = rde[2], .output_dimension = rde[1],
		.output_stride = rde[1], .projection = SPARK_PROJECTION_GEMV, .route_divisor = 1u, .row_exact = s->step_exact
	};
	if ( l->moe_up.codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 ) {
		SparkStatus stt = SparkOpsLinearRoutedNvfp4(s->ops, q, moe_in, l->moe_up.values, l->moe_up.scale,
			l->moe_up.global, st->experts.act, st->experts.experts, st->local_experts, &up_p);
		SPARK_TRY(stt, SparkStageRelu2(s, q, st->experts.act, rde[0], rde[2]));
		SPARK_TRY(stt, SparkOpsLinearRoutedNvfp4(s->ops, q, st->experts.act, l->moe_down.values, l->moe_down.scale,
			l->moe_down.global, st->experts.out, st->experts.experts, st->local_experts, &dn_p));
		return stt;
	}
	SparkStatus stt = SparkOpsLinearRouted(s->ops, q, moe_in, l->moe_up.values, st->experts.act,
		st->experts.experts, st->local_experts, &up_p);
	SPARK_TRY(stt, SparkStageRelu2(s, q, st->experts.act, rde[0], rde[2]));
	SPARK_TRY(stt, SparkOpsLinearRouted(s->ops, q, st->experts.act, l->moe_down.values, st->experts.out,
		st->experts.experts, st->local_experts, &dn_p));
	return stt;
}

static SparkStatus NemHShareMlp(NemHState *st, const SparkDeviceFrame *f, const NemHLayer *l)
{
	SparkDeviceStage *s = &st->base.stage;
	const uint32_t rows = f->t.rows, H = st->v->hidden, sh = st->share_rows;
	const SparkTensor uio[2] = { st->normed, st->dense_act }, dio[2] = { st->dense_act, st->shared_out };
	const uint32_t ur[3] = { rows, H, sh }, dr[3] = { rows, sh, H };
	SparkStatus stt = NemHShareLin(st, f->queue, &l->sh_up, uio, ur);
	SPARK_TRY(stt, SparkStageRelu2(s, f->queue, st->dense_act, rows, sh));
	SPARK_TRY(stt, NemHShareLin(st, f->queue, &l->sh_down, dio, dr));
	if ( st->v->moe_latent != 0u && st->v->tp_degree > 1u )
		SPARK_TRY(stt, SparkDeviceStageAllReduce(s, f->queue, st->shared_out, rows));
	SPARK_TRY(stt, SparkOpsAddRows(s->ops, f->queue, st->partial, st->shared_out, rows, H, H, H));
	return stt;
}

static SparkStatus NemHMoeStep(NemHState *state, const SparkDeviceFrame *frame, const NemHLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const NemHVariant *v = state->v;
	const uint32_t rows = frame->t.rows, H = v->hidden, edim = v->moe_latent != 0u ? v->moe_latent : H;
	const uint32_t rde[3] = { rows * v->top_k, edim, v->moe_inter };
	SparkRouteParams route;
	SparkTensor moe_in = state->normed;
	SparkStatus st = SparkDeviceStageRouteSigmoid(s, frame->queue, state->normed, l->moe_gate.values, l->router_bias,
		state->router_logits, &state->experts, rows, H, v->experts, state->local_experts, v->top_k, v->tp_degree,
		state->routed_scale, 1u, 0u, 0u, 0u, edim, &route);
	if ( st == SPARK_STATUS_OK && v->moe_latent != 0u ) {
		st = SparkDeviceLinearWeight(s, frame->queue, state->normed, H, &l->fc1_lat, state->moe_lat, edim,
			rows, H, edim);
		moe_in = state->moe_lat;
	}
	SPARK_TRY(st, NemHRoutedPair(state, frame->queue, l, moe_in, rde));
	SPARK_TRY(st, SparkOpsRouteCombineWeighted(s->ops, frame->queue, state->experts.out, state->experts.weights,
		v->moe_latent != 0u ? state->moe_lat : state->partial, &route));
	if ( st == SPARK_STATUS_OK && v->moe_latent != 0u ) {
		st = SparkDeviceStageAllReduceWidth(s, frame->queue, state->moe_lat, rows, edim);
		SPARK_TRY(st, SparkDeviceLinearWeight(
			s, frame->queue, state->moe_lat, edim, &l->fc2_lat, state->partial, H, rows, edim, H));
	}
	if ( st == SPARK_STATUS_OK && state->share_rows != 0u )
		st = NemHShareMlp(state, frame, l);
	return st;
}
static SparkStatus NemHDenseStep(NemHState *st, SparkDeviceQueue *q, const NemHLayer *l, uint32_t r)
{
	SparkDeviceStage *s = &st->base.stage;
	const uint32_t H = st->v->hidden, dr = st->dense_rows;
	SparkStatus stt = SparkDeviceLinearWeight(s, q, st->normed, H, &l->mlp_up, st->dense_act, dr, r, H, dr);
	SPARK_TRY(stt, SparkStageRelu2(s, q, st->dense_act, r, dr));
	SPARK_TRY(stt, SparkDeviceLinearWeight(s, q, st->dense_act, dr, &l->mlp_down, st->partial, H, r, dr, H));
	return stt;
}

static SparkStatus NemHStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	NemHState *st = (NemHState *)model;
	const NemHVariant *v = st->v;
	SparkDeviceStage *s = &st->base.stage;
	SparkDeviceFrame f;
	SparkStatus status = SparkDeviceStageBeginFrame(s, step, queue, &f);
	SparkDeviceQueue *q = f.queue;
	SparkTensor hid = f.t.hidden;
	const uint32_t r = f.t.rows, H = v->hidden;
	const SparkNormParams norm = SparkDeviceStageNormParams(r, H, st->eps);
	if ( status == SPARK_STATUS_OK && st->share_rows != 0u )
		status = SparkDeviceFill(q, st->zero_route.range, 0u, (uint64_t)r * sizeof(uint32_t));
	for ( uint32_t i = 0u; i < v->layers && status == SPARK_STATUS_OK; i++ ) {
		const NemHLayer *l = &st->layers[i];
		status = SparkOpsRmsNormBf16(s->ops, q, hid, l->norm, st->normed, &norm);
		if ( status == SPARK_STATUS_OK ) {
			if ( l->block_type == 0u ) status = NemHMambaStep(st, &f, l);
			else if ( l->block_type == 1u ) status = NemHAttnStep(st, &f, l);
			else if ( l->block_type == 2u ) status = NemHDenseStep(st, q, l, r);
			else status = NemHMoeStep(st, &f, l);
		}
		if ( !(l->block_type == 3u && v->moe_latent != 0u) )
			SPARK_TRY(status, SparkDeviceStageAllReduce(s, q, st->partial, r));
		SPARK_TRY(status, SparkDeviceStageAddRows(s, &f, st->partial));
		SPARK_TRY(status, SparkDeviceStageLayerDoneDump(s, &f, i));
	}
	SPARK_TRY(status, SparkOpsRmsNormBf16(s->ops, q, hid, st->head_norm, hid, &norm));
	return status;
}
static SparkStatus NemHKeepRows(
	void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *queue)
{
	NemHState *st = (NemHState *)model;
	SparkDeviceStage *s = &st->base.stage;
	const NemHVariant *v = st->v;
	const uint32_t d_in = st->local_mamba_heads * v->mamba_dim;
	const uint32_t loc_r = 2u * d_in + 2u * st->local_groups * v->ssm_state + st->local_mamba_heads;
	SparkDeviceKeepTensors keep;
	SparkStatus status = SparkDeviceStageKeepRelocateOnly(model, step, kept, queue);
	SPARK_TRY(status, SparkDeviceStageKeepTables(s, step, kept, &keep));
	for ( uint32_t i = 0u; i < v->layers && status == SPARK_STATUS_OK && keep.rows != 0u; i++ )
		if ( st->layers[i].block_type == 0u ) {
			const NemHLayer *l = &st->layers[i];
			status = SparkOpsGather(s->ops, queue, NemHKeepSlab(st, l->mamba_slot, loc_r),
				keep.kept_rows, st->m_proj, keep.rows, loc_r, keep.frame_rows);
			SPARK_TRY(status, NemHConvScan(st, queue, l, &keep.sequences, keep.rows));
		}
	return status;
}
SDS_SPEC_AND_BIND(nemh_device_spec, NemHBindDevice, NemHState, 0u, NemHPreInit,
	NemHShapes, NemHConfigure, NemHRecurrentPools, NemHScratchSlices, NemHAfterReserve, NemHBindWeights)
#define NEMH_SUPER_V(tp) { "sparkpipe_nemotron35_super_device", (tp), 4096u, 88u, 128u, 64u, 128u, 8u, 4u, 32u, \
	2u, 128u, 21504u, 1024u, 2688u, 5376u, 512u, 22u, 40u, 8u }
#define NEMH_NANO_V(tp) { "sparkpipe_nemotron3_nano_device", (tp), 2688u, 52u, 64u, 64u, 128u, 8u, 4u, 32u, 2u, \
	128u, 1856u, 0u, 1856u, 3712u, 128u, 6u, 23u, 6u }

SDS_DEFINE_TP4_VAR(SparkNemotron35SuperVlDeviceStageModelAt, NemH, nemotron35_super,
	"sparkpipe_nemotron35_super_device", "nemotron-3.5-super-vl", nemh_device_spec, NemHVariant, NEMH_SUPER_V,
	NemHStep, NemHKeepRows, NemHBindDevice)
SDS_DEFINE_TP4_VAR(SparkNemotron3NanoOmniDeviceStageModelAt, NemH, nemotron3_nano,
	"sparkpipe_nemotron3_nano_device", "nemotron-3-nano-omni", nemh_device_spec, NemHVariant, NEMH_NANO_V,
	NemHStep, NemHKeepRows, NemHBindDevice)
