#include <math.h>
#include "inference/runner/device_stage_c.h"
#include "sparkpipe/spark_device_stage_common.h"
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

static void NemHPreInit(void *raw, const void *variant) { ((NemHState *)raw)->v = (const NemHVariant *)variant; }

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
		.rope_dimension = 0u, .rope_theta = s->rope_theta, .epsilon = s->eps, .scale = 1.0f / sqrtf((float)v->head_dim),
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

static uint32_t NemHScratchSlices(void *raw, SparkDeviceStageSlice *slices)
{
	NemHState *state = (NemHState *)raw;
	const NemHVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	const uint64_t rows = s->max_rows, d_in = (uint64_t)state->local_mamba_heads * v->mamba_dim;
	const uint64_t m_rows = 2u * d_in + 2u * (uint64_t)state->local_groups * v->ssm_state + state->local_mamba_heads;
	const uint64_t qw = (uint64_t)state->local_attn_heads * v->head_dim,
		kvw = (uint64_t)state->local_kv_heads * v->head_dim;
	const uint64_t ffn = SparkDeviceStageMax(state->dense_rows, state->share_rows),
		edim = v->moe_latent != 0u ? v->moe_latent : v->hidden;
	const SparkDeviceStageSlice plan[] = {
		{ rows * v->hidden * 2u, &state->normed }, { rows * v->hidden * 2u, &state->partial }, { rows * v->hidden * 2u,
			&state->shared_out },
		{ rows * m_rows * 2u, &state->m_proj }, { rows * m_rows * 2u, &state->m_conv }, { rows * d_in * 4u,
			&state->m_y },
		{ (uint64_t)SPARK_DELTA_SNAPSHOT_MAX * d_in * v->ssm_state * 4u, &state->m_snap }, { rows * d_in * 2u,
			&state->m_out },
		{ rows * qw * 2u, &state->q_buf }, { rows * kvw * 2u, &state->k_buf }, { rows * kvw * 2u, &state->v_buf },
		{ rows * qw * 2u, &state->attn_out }, { SparkOpsAttentionScratchBytes(s->max_rows, state->local_attn_heads,
			v->head_dim, s->max_positions), &state->records },
		{ rows * SparkDeviceStageMax(ffn, (uint64_t)1u) * 2u, &state->dense_act }, { rows * edim * 2u, &state->moe_lat },
		{ rows * v->experts * sizeof(float), &state->router_logits }, { rows * sizeof(uint32_t), &state->zero_route },
		{ (uint64_t)state->mamba_layers * s->verify_rows * m_rows * 2u, &state->m_keep }, { m_rows * v->hidden * 2u,
			&s->dequant } };
	return SparkDeviceStageAppendRoutedScratch(&state->experts, rows * v->top_k, v->moe_inter, edim, slices,
		SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan));
}

static SparkStatus NemHAfterReserve(void *raw, const SparkStageRunnerModelOpen *request)
{ NemHState *s = (NemHState *)raw;
	(void)request;
	SparkDeviceAttentionRopePrepare(&s->attn_shape, &s->rope);
	return SPARK_STATUS_OK;
}
static SparkTensor NemHKeepSlab(const NemHState *s, uint32_t slot, uint32_t loc_r)
{ const uint64_t b = (uint64_t)s->base.stage.verify_rows * loc_r * 2u;
	return SparkTensorSlice(s->m_keep, (uint64_t)slot * b, b);
}

static SparkStatus NemHBindExpert(NemHState *state, const SparkStageRunnerDeviceWeights *w, uint32_t i,
	const char *name, uint32_t le, uint32_t top_k, uint64_t rows, uint64_t cols, SparkDeviceExpertMatrix *m) {
	SparkDeviceStage *s = &state->base.stage;
	char sc_name[64];
	snprintf(sc_name, sizeof(sc_name), "%s.scale", name);
	if ( SparkDeviceStageLayerTensor(s, w, i, name, "bf16", (uint64_t)le * rows * cols * 2u,
		&m->values) == SPARK_STATUS_OK ) {
		m->codec = SPARK_WEIGHT_CODEC_BF16;
		m->scale = (SparkTensor){ 0 };
		m->scale_group = 0u;
		SparkDeviceStageNoteRouted(s, m->values.bytes, le, top_k);
		return SPARK_STATUS_OK;
	}
	if ( SparkDeviceStageLayerTensor(s, w, i, name, "nvfp4", (uint64_t)le * rows * (cols / 2u),
		&m->values) == SPARK_STATUS_OK ) {
		SparkStatus st = SparkDeviceStageLayerTensor(s, w, i, sc_name, "u8",
			(uint64_t)le * (sizeof(float) + rows * (cols / 16u)), &m->scale);
		if ( st == SPARK_STATUS_OK ) {
			m->codec = SPARK_WEIGHT_CODEC_NVFP4_E2M1;
			m->scale_group = 16u;
			m->global = SparkTensorSlice(m->scale, 0u, (uint64_t)le * sizeof(float));
			m->scale = SparkTensorSlice(m->scale, (uint64_t)le * sizeof(float), (uint64_t)le * rows * (cols / 16u));
			SparkDeviceStageNoteRouted(s, m->values.bytes + m->scale.bytes + m->global.bytes, le, top_k);
		}
		return st;
	}
	return SparkDeviceStageBindExpertMatrix(s, w, i, name, "fp8_e4m3", ".", "f32", SPARK_WEIGHT_CODEC_FP8_E4M3, 0u,
		le, top_k, (uint64_t)le * rows * cols, (uint64_t)le * sizeof(float), m);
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
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "mamba.a_log", "f32", h_f32, &l->a_log));
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "mamba.d", "f32", h_f32, &l->d_vec));
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "mamba.dt_bias", "f32", h_f32, &l->dt_bias));
	SPARK_TRY(st, SparkDeviceStageLayerTensor(s, w, i, "mamba.norm", "bf16", (uint64_t)d_in * 2u, &l->m_norm));
	SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "mamba.out_proj", v->hidden, d_in, &l->m_out));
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
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "attn.q_proj", qw, H, &l->q_proj));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "attn.k_proj", kvw, H, &l->k_proj));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "attn.v_proj", kvw, H, &l->v_proj));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "attn.o_proj", H, qw, &l->o_proj));
		return st;
	}
	if ( bt == 2u )
	{
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "mlp.up_proj", state->dense_rows, H, &l->mlp_up));
		SPARK_TRY(st, SparkDeviceStageLayerWeight(s, w, i, "mlp.down_proj", H, state->dense_rows, &l->mlp_down));
		return st;
	}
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
		SPARK_TRY(st, NemHBindExpert(state, w, i, "share.up_proj", 1u, 1u, state->share_rows, H, &l->sh_up));
		SPARK_TRY(st, NemHBindExpert(state, w, i, "share.down_proj", 1u, 1u, H, state->share_rows, &l->sh_down));
	}
	SPARK_TRY(st, NemHBindExpert(state, w, i, "moe.up", state->local_experts, v->top_k, v->moe_inter, edim,
		&l->moe_up));
	SPARK_TRY(st, NemHBindExpert(state, w, i, "moe.down", state->local_experts, v->top_k, edim, v->moe_inter,
		&l->moe_down));
	return st;
}

static SparkStatus NemHBindWeights(void *raw, const SparkStageRunnerDeviceWeights *w)
{
	NemHState *state = (NemHState *)raw;
	const SdsBindPlan plan = {
		&state->base.stage, w, "head_norm", "bf16",
		(uint64_t)state->v->hidden * 2u, &state->head_norm,
		state->v->layers, state, NemHBindLayer
	};
	return SdsBindModelLayers(&plan);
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
static SparkStatus NemHMambaStep(NemHState *state, const SparkDeviceFrame *frame, const NemHLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const NemHVariant *v = state->v;
	const uint32_t rows = frame->t.rows, d_in = state->local_mamba_heads * v->mamba_dim;
	const uint32_t loc_c = d_in + 2u * state->local_groups * v->ssm_state;
	const uint32_t loc_r = 2u * d_in + 2u * state->local_groups * v->ssm_state + state->local_mamba_heads;
	SparkOpsSequences seq = frame->t.sequences;
	if ( seq.tree != 0u ) seq.snapshots = state->m_snap;
	const SparkConvParams cp = { .channels = loc_c, .row_stride = loc_r, .sequences = seq.sequences,
		.kernel_taps = v->conv_taps, .commit = seq.commit, .tree = seq.tree, .swish_once = 1u };
	const SparkSsmParams sp = NemHSsmParams(state, rows, &seq);
	SparkStatus st = SparkDeviceLinearWeight(s, frame->queue, state->normed, v->hidden, &l->m_in, state->m_proj, loc_r,
		rows, v->hidden, loc_r);
	if ( st == SPARK_STATUS_OK && seq.commit == 0u )
		st = SparkDeviceCopy(frame->queue, NemHKeepSlab(state, l->mamba_slot, loc_r).range,
			state->m_proj.range, (uint64_t)rows * loc_r * sizeof(uint16_t));
	SPARK_TRY(st, SparkOpsCausalConvBiased(s->ops, frame->queue, SparkDeviceStageRecurrent(s, 1u, l->mamba_slot),
		&seq,
		SparkTensorSlice(state->m_proj, (uint64_t)d_in * 2u, state->m_proj.bytes - (uint64_t)d_in * 2u),
		l->conv_w, l->conv_b.bytes != 0u ? &l->conv_b : 0, state->m_conv, &cp));
	SPARK_TRY(st, SparkOpsSsmScan(s->ops, frame->queue, SparkDeviceStageRecurrent(s, 0u, l->mamba_slot), &seq,
		state->m_conv, state->m_proj, l->a_log, l->d_vec, l->dt_bias, state->m_y, &sp));
	SPARK_TRY(st, SparkOpsSsmNormGate(s->ops, frame->queue, state->m_y, state->m_proj, l->m_norm, state->m_out, &sp));
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->m_out, d_in, &l->m_out, state->partial, v->hidden,
		rows, d_in, v->hidden));
	return st;
}

static SparkStatus NemHAttnStep(NemHState *state, const SparkDeviceFrame *frame, const NemHLayer *l)
{
	SparkDeviceStage *s = &state->base.stage;
	const NemHVariant *v = state->v;
	const uint32_t rows = frame->t.rows, qw = state->local_attn_heads * v->head_dim,
		kvw = state->local_kv_heads * v->head_dim;
	SparkOpsPaged paged = SparkDeviceStagePaged(s, &frame->t, l->attn_slot);
	const SparkKvParams kvp = { .rows = rows, .kv_heads = state->local_kv_heads, .head_dimension = v->head_dim,
		.page_slots = paged.page_slots,
		.pages_per_sequence = paged.pages_per_sequence, .key_stride = kvw, .value_stride = kvw,
			.pool_pages = paged.pool_pages };
	const SparkAttentionParams ap = { .rows = rows, .heads = state->local_attn_heads,
		.kv_heads = state->local_kv_heads,
		.head_dimension = v->head_dim, .page_slots = paged.page_slots, .pages_per_sequence = paged.pages_per_sequence,
			.pool_pages = paged.pool_pages,
		.query_stride = qw, .output_stride = qw, .scale = 1.0f / sqrtf((float)v->head_dim), .row_exact = s->step_exact };
	SparkStatus st = SparkDeviceLinearWeight(s, frame->queue, state->normed, v->hidden, &l->q_proj, state->q_buf, qw,
		rows, v->hidden, qw);
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->normed, v->hidden, &l->k_proj, state->k_buf, kvw,
		rows, v->hidden, kvw));
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->normed, v->hidden, &l->v_proj, state->v_buf, kvw,
		rows, v->hidden, kvw));
	paged.kv_heads = state->local_kv_heads;
	SPARK_TRY(st, SparkOpsKvStore(s->ops, frame->queue, &paged, state->k_buf, state->v_buf, &kvp));
	SPARK_TRY(st, SparkOpsAttention(s->ops, frame->queue, &paged, state->q_buf, state->q_buf, 0, state->records,
		state->attn_out,
		&ap, frame->t.host_positions, frame->t.host_sequence_of_row));
	SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->attn_out, qw, &l->o_proj, state->partial, v->hidden,
		rows, qw, v->hidden));
	return st;
}

static SparkStatus NemHShareLinear(NemHState *state, SparkDeviceQueue *q, SparkTensor x,
	const SparkDeviceExpertMatrix *m,
	SparkTensor y, uint32_t rows, uint32_t K, uint32_t N) {
	if ( m->codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 ) {
		const SparkGemvParams p = { .rows = rows, .input_dimension = K, .input_stride = K, .output_dimension = N,
			.output_stride = N,
			.projection = SPARK_PROJECTION_GEMV, .route_divisor = 1u, .row_exact = state->base.stage.step_exact };
		return SparkOpsLinearRoutedNvfp4(state->base.stage.ops, q, x, m->values, m->scale, m->global, y,
			state->zero_route, 1u, &p);
	}
	const SparkDeviceWeight w = { .values = m->values, .scale = m->scale, .scale_group = m->scale_group };
	return SparkDeviceLinearWeight(&state->base.stage, q, x, K, &w, y, N, rows, K, N);
}
static SparkStatus NemHMoeStep(NemHState *state, const SparkDeviceFrame *frame, const NemHLayer *l) {
	SparkDeviceStage *s = &state->base.stage;
	const NemHVariant *v = state->v;
	const uint32_t rows = frame->t.rows, routes = rows * v->top_k,
		edim = v->moe_latent != 0u ? v->moe_latent : v->hidden;
	SparkRouteParams route;
	SparkTensor moe_in = state->normed;
	SparkGemvParams up_p = { .rows = routes, .input_dimension = edim, .input_stride = edim,
		.output_dimension = v->moe_inter,
		.output_stride = v->moe_inter, .projection = SPARK_PROJECTION_GEMV, .route_divisor = v->top_k,
			.row_exact = s->step_exact };
	SparkGemvParams dn_p = { .rows = routes, .input_dimension = v->moe_inter, .input_stride = v->moe_inter,
		.output_dimension = edim,
		.output_stride = edim, .projection = SPARK_PROJECTION_GEMV, .route_divisor = 1u, .row_exact = s->step_exact };
	SparkStatus st = SparkDeviceStageRouteSigmoid(s, frame->queue, state->normed, l->moe_gate.values, l->router_bias,
		state->router_logits,
		&state->experts, rows, v->hidden, v->experts, state->local_experts, v->top_k, v->tp_degree, state->routed_scale,
			1u, 0u, 0u, 0u, edim, &route);
	if ( st == SPARK_STATUS_OK && v->moe_latent != 0u ) {
		st = SparkDeviceLinearWeight(s, frame->queue, state->normed, v->hidden, &l->fc1_lat, state->moe_lat, edim, rows,
			v->hidden, edim);
		moe_in = state->moe_lat;
	}
	if ( st == SPARK_STATUS_OK ) {
		if ( l->moe_up.codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 ) {
			st = SparkOpsLinearRoutedNvfp4(s->ops, frame->queue, moe_in, l->moe_up.values, l->moe_up.scale,
				l->moe_up.global,
				state->experts.act, state->experts.experts, state->local_experts, &up_p);
			SPARK_TRY(st, SparkStageRelu2(s, frame->queue, state->experts.act, routes, v->moe_inter));
			SPARK_TRY(st, SparkOpsLinearRoutedNvfp4(s->ops, frame->queue, state->experts.act, l->moe_down.values,
				l->moe_down.scale, l->moe_down.global,
				state->experts.out, state->experts.experts, state->local_experts, &dn_p));
		} else {
			st = SparkOpsLinearRouted(s->ops, frame->queue, moe_in, l->moe_up.values, state->experts.act,
				state->experts.experts, state->local_experts, &up_p);
			SPARK_TRY(st, SparkStageRelu2(s, frame->queue, state->experts.act, routes, v->moe_inter));
			SPARK_TRY(st, SparkOpsLinearRouted(s->ops, frame->queue, state->experts.act, l->moe_down.values,
				state->experts.out, state->experts.experts, state->local_experts, &dn_p));
		}
	}
	SPARK_TRY(st, SparkOpsRouteCombineWeighted(s->ops, frame->queue, state->experts.out, state->experts.weights,
		v->moe_latent != 0u ? state->moe_lat : state->partial, &route));
	if ( st == SPARK_STATUS_OK && v->moe_latent != 0u ) {
		st = SparkDeviceStageAllReduceWidth(s, frame->queue, state->moe_lat, rows, edim);
		SPARK_TRY(st, SparkDeviceLinearWeight(s, frame->queue, state->moe_lat, edim, &l->fc2_lat, state->partial,
			v->hidden, rows, edim, v->hidden));
	}
	if ( st == SPARK_STATUS_OK && state->share_rows != 0u ) {
		st = NemHShareLinear(state, frame->queue, state->normed, &l->sh_up, state->dense_act, rows, v->hidden,
			state->share_rows);
		SPARK_TRY(st, SparkStageRelu2(s, frame->queue, state->dense_act, rows, state->share_rows));
		SPARK_TRY(st, NemHShareLinear(state, frame->queue, state->dense_act, &l->sh_down, state->shared_out, rows,
			state->share_rows, v->hidden));
		if ( v->moe_latent != 0u && v->tp_degree > 1u ) SPARK_TRY(st, SparkDeviceStageAllReduce(s, frame->queue,
			state->shared_out, rows));
		SPARK_TRY(st, SparkOpsAddRows(s->ops, frame->queue, state->partial, state->shared_out, rows, v->hidden, v->hidden,
			v->hidden));
	}
	return st;
}

static SparkStatus NemHStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	NemHState *state = (NemHState *)model;
	const NemHVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	SparkDeviceFrame frame;
	SparkStatus st = SparkDeviceStageBeginFrame(s, step, queue, &frame);
	const SparkNormParams norm = SparkDeviceStageNormParams(frame.t.rows, v->hidden, state->eps);
	if ( st == SPARK_STATUS_OK && state->share_rows != 0u )
		st = SparkDeviceFill(frame.queue, state->zero_route.range, 0u, (uint64_t)frame.t.rows * sizeof(uint32_t));
	for ( uint32_t i = 0u; i < v->layers && st == SPARK_STATUS_OK; i++ )
	{
		const NemHLayer *l = &state->layers[i];
		st = SparkOpsRmsNormBf16(s->ops, frame.queue, frame.t.hidden, l->norm, state->normed, &norm);
		if ( st == SPARK_STATUS_OK )
		{
			if ( l->block_type == 0u ) st = NemHMambaStep(state, &frame, l);
			else if ( l->block_type == 1u ) st = NemHAttnStep(state, &frame, l);
			else if ( l->block_type == 2u )
			{
				st = SparkDeviceLinearWeight(s, frame.queue, state->normed, v->hidden, &l->mlp_up, state->dense_act,
					state->dense_rows, frame.t.rows, v->hidden, state->dense_rows);
				SPARK_TRY(st, SparkStageRelu2(s, frame.queue, state->dense_act, frame.t.rows, state->dense_rows));
				SPARK_TRY(st, SparkDeviceLinearWeight(s, frame.queue, state->dense_act, state->dense_rows, &l->mlp_down,
					state->partial, v->hidden, frame.t.rows, state->dense_rows, v->hidden));
			}
			else st = NemHMoeStep(state, &frame, l);
		}
		if ( !(l->block_type == 3u && v->moe_latent != 0u) )
			SPARK_TRY(st, SparkDeviceStageAllReduce(s, frame.queue, state->partial, frame.t.rows));
		SPARK_TRY(st, SparkDeviceStageAddRows(s, &frame, state->partial));
		SPARK_TRY(st, SparkDeviceStageLayerDoneDump(s, &frame, i));
	}
	SPARK_TRY(st, SparkOpsRmsNormBf16(s->ops, frame.queue, frame.t.hidden, state->head_norm, frame.t.hidden, &norm));
	return st;
}

static SparkStatus NemHKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept,
	SparkDeviceQueue *queue) {
	NemHState *state = (NemHState *)model;
	SparkDeviceStage *s = &state->base.stage;
	const NemHVariant *v = state->v;
	const uint32_t d_in = state->local_mamba_heads * v->mamba_dim,
		loc_c = d_in + 2u * state->local_groups * v->ssm_state;
	const uint32_t loc_r = 2u * d_in + 2u * state->local_groups * v->ssm_state + state->local_mamba_heads;
	SparkDeviceKeepTensors keep;
	SparkStatus st = SparkDeviceStageKeepRelocateOnly(model, step, kept, queue);
	SPARK_TRY(st, SparkDeviceStageKeepTables(s, step, kept, &keep));
	const SparkConvParams cp = { .channels = loc_c, .row_stride = loc_r, .sequences = keep.sequences.sequences,
		.kernel_taps = v->conv_taps, .commit = keep.sequences.commit, .tree = keep.sequences.tree, .swish_once = 1u };
	const SparkSsmParams sp = NemHSsmParams(state, keep.rows, &keep.sequences);
	for ( uint32_t i = 0u; i < v->layers && st == SPARK_STATUS_OK && keep.rows != 0u; i++ )
		if ( state->layers[i].block_type == 0u ) {
			const NemHLayer *l = &state->layers[i];
			st = SparkOpsGather(s->ops, queue, NemHKeepSlab(state, l->mamba_slot, loc_r), keep.kept_rows, state->m_proj,
				keep.rows, loc_r, keep.frame_rows);
			SPARK_TRY(st, SparkOpsCausalConvBiased(s->ops, queue, SparkDeviceStageRecurrent(s, 1u, l->mamba_slot),
				&keep.sequences,
				SparkTensorSlice(state->m_proj, (uint64_t)d_in * 2u, state->m_proj.bytes - (uint64_t)d_in * 2u),
				l->conv_w, l->conv_b.bytes != 0u ? &l->conv_b : 0, state->m_conv, &cp));
			SPARK_TRY(st, SparkOpsSsmScan(s->ops, queue, SparkDeviceStageRecurrent(s, 0u, l->mamba_slot), &keep.sequences,
				state->m_conv, state->m_proj, l->a_log, l->d_vec, l->dt_bias, state->m_y, &sp));
		}
	return st;
}
static const SparkDeviceStageSpec nemh_device_spec = { sizeof(NemHState), 0u, NemHPreInit, NemHShapes,
	NemHConfigure,
	NemHRecurrentPools, NemHScratchSlices, NemHAfterReserve, NemHBindWeights, 0, 0 };
static SparkStatus NemHBindDevice(void *m, const SparkStageRunnerDeviceWeights *w,
	SparkStageRunnerModelGeometry *g)
{ return SparkDeviceStageModelBindDevice(&nemh_device_spec, m, w, g); }

#define NEMH_SUPER_V(tp) { "sparkpipe_nemotron35_super_device", (tp), 4096u, 88u, 128u, 64u, 128u, 8u, 4u, 32u, \
	2u, 128u, 21504u, 1024u, 2688u, 5376u, 512u, 22u, 40u, 8u }
#define NEMH_NANO_V(tp) { "sparkpipe_nemotron3_nano_device", (tp), 2688u, 52u, 64u, 64u, 128u, 8u, 4u, 32u, 2u, \
	128u, 1856u, 0u, 1856u, 3712u, 128u, 6u, 23u, 6u }

static const NemHVariant nemh_super_variants[4] = { NEMH_SUPER_V(1u), NEMH_SUPER_V(2u), NEMH_SUPER_V(4u),
	NEMH_SUPER_V(8u) };
static const NemHVariant nemh_nano_variants[4] = { NEMH_NANO_V(1u), NEMH_NANO_V(2u), NEMH_NANO_V(4u),
	NEMH_NANO_V(8u) };

SPARK_DEVICE_STAGE_DEFINE_TP4(SparkNemotron35SuperVlDeviceStageModelAt, NemH, nemotron35_super,
	"sparkpipe_nemotron35_super_device",
	"nemotron-3.5-super-vl", &nemh_device_spec, nemh_super_variants, SparkDeviceStageClose, NemHStep, NemHKeepRows,
		NemHBindDevice)
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkNemotron3NanoOmniDeviceStageModelAt, NemH, nemotron3_nano,
	"sparkpipe_nemotron3_nano_device",
	"nemotron-3-nano-omni", &nemh_device_spec, nemh_nano_variants, SparkDeviceStageClose, NemHStep, NemHKeepRows,
		NemHBindDevice)
