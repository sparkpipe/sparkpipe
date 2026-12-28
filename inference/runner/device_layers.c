#include <math.h>
#include <stdio.h>
#include <string.h>

#include "inference/runner/device_layers.h"
#include "inference/runner/device_indexer.h"
#include "sparkpipe/spark_rope_plan.h"
#include "inference/runner/device_stage_runner.h"

#define LAY_OK(call) do { \
	if (status == SPARK_STATUS_OK) status = (call); \
} while (0)
#define LBW(nm, r, col, dst) LAY_OK(SparkDeviceStageLayerWeight(st, c->pack, c->u[0], nm, r, col, dst))
#define LBT(nm, kd, nb, dst) LAY_OK(SparkDeviceStageLayerTensor(st, c->pack, c->u[0], nm, kd, nb, dst))
#define LPROJ(st, q, x, y, w, r, id, od) \
	LayerProj(st, q, w, (const SparkTensor[]){x, y}, (const uint32_t[]){r, id, od})
#define LOUT(st, q, x, y, w, r, id, od, f32) \
	LayerOut(st, q, w, (const SparkTensor[]){x, y}, (const uint32_t[]){r, id, od, f32})

static SparkStatus LayerLinear(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const uint32_t *u = c->u;
	const SparkGemvParams p = {.rows = u[2], .input_dimension = u[3], .output_dimension = u[4],
		.input_stride = u[0], .output_stride = u[1], .projection = st->shape->projection, .row_exact = st->step_exact};
	return SparkOpsLinear(st->ops, q, c->t[0], c->t[1], c->t[2], &p);
}

static SparkStatus LayerLinearWeight(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const SparkDeviceWeight *w = c->weights;
	const uint32_t *u = c->u;
	if (!w->scale.bytes)
		return SparkDeviceLinear(st, q, c->t[0], u[0], w->values, c->t[1], u[1], u[2], u[3], u[4]);
	const uint32_t ss = w->scale_group ? u[3] / w->scale_group : (u[3] + SPARK_FP8_SCALE_K - 1u) / SPARK_FP8_SCALE_K;
	const SparkGemvParams p = {.rows = u[2], .input_dimension = u[3], .output_dimension = u[4],
		.input_stride = u[0], .output_stride = u[1], .projection = st->shape->projection,
		.row_exact = st->step_exact, .scale_group = w->scale_group, .scale_stride = ss};
	return SparkOpsLinearFp8(st->ops, q, c->t[0], w->values, w->scale, st->dequant, c->t[1], &p);
}

static SparkStatus LayerProj(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkDeviceWeight *w,
	const SparkTensor *xy, const uint32_t *rio)
{
	return SparkDeviceLinearWeight(st, q, xy[0], rio[1], w, xy[1], rio[2], rio[0], rio[1], rio[2]);
}

static SparkStatus LayerOut(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkDeviceWeight *w,
	const SparkTensor *xy, const uint32_t *p)
{
	if (!p[3])
		return SparkDeviceLinearWeight(st, q, xy[0], p[1], w, xy[1], p[2], p[0], p[1], p[2]);
	if (w->scale.bytes)
		return SparkDeviceStageRefuse(st, SPARK_STATUS_UNSUPPORTED, "FP32 partial requires BF16 projection");
	const SparkGemvParams gp = {.rows = p[0], .input_dimension = p[1], .output_dimension = p[2],
		.input_stride = p[1], .output_stride = p[2], .projection = st->shape->projection,
		.row_exact = st->step_exact, .output_f32 = 1u};
	return SparkOpsLinear(st->ops, q, xy[0], w->values, xy[1], &gp);
}

static SparkStatus LayerBranchNorm(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const uint32_t hid = st->shape->hidden;
	const SparkBranchNormParams p = {.rows = c->step->rows, .dimension = hid, .branch_stride = hid,
		.hidden_stride = hid, .branches = c->opt[0] ? 2u : 1u, .has_scalar = !!c->opt[3],
		.epsilon = st->shape->post_epsilon != 0.0f ? st->shape->post_epsilon : st->shape->epsilon};
	return SparkOpsRmsNormBranches(st->ops, q, c->step->hidden, c->t[0], c->opt[0],
		c->opt[1], c->opt[2], c->t[1], c->opt[3], &p);
}

static SparkStatus LayerResNorm(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const uint32_t hid = st->shape->hidden, ha = !!c->opt[0];
	const SparkNormParams p = {.rows = c->step->rows, .dimension = hid, .input_stride = hid, .output_stride = hid,
		.has_addend = ha, .write_sum = ha, .epsilon = st->shape->epsilon, .round_first = st->shape->norm_round_first};
	return SparkOpsRmsNormResidual(st->ops, q, c->step->hidden, c->opt[0], c->t[0], c->t[1], &p);
}

static SparkTensor GatedKeepSlab(const SparkDeviceStage *st, const SparkDeviceGatedDeltaShape *s,
	SparkTensor keep, uint32_t rl, uint32_t gates)
{
	const uint64_t mb = 2ULL * st->verify_rows * SparkDeviceGatedDeltaMix(s);
	const uint64_t gb = 2ULL * st->verify_rows * SparkDeviceGatedDeltaGates(s);
	return SparkTensorSlice(keep, rl * (mb + gb) + (gates ? mb : 0u), gates ? gb : mb);
}

static void GatedBuildParams(const SparkDeviceGatedDeltaShape *s, uint32_t rows, const SparkOpsSequences *sq,
	SparkConvParams *cv, SparkDeltaParams *dl)
{
	const uint32_t qk = SparkDeviceGatedDeltaQk(s), ch = SparkDeviceGatedDeltaChannels(s);
	const uint32_t val = SparkDeviceGatedDeltaValues(s), mx = ch + val;
	*cv = (SparkConvParams){.channels = ch, .row_stride = mx, .sequences = sq->sequences,
		.kernel_taps = s->conv_taps, .commit = sq->commit, .tree = sq->tree};
	*dl = (SparkDeltaParams){.rows = rows, .sequences = sq->sequences, .key_heads = s->key_heads,
		.value_heads = s->value_heads, .key_dimension = s->key_dimension, .value_dimension = s->value_dimension,
		.mix_stride = mx, .key_offset = qk, .value_offset = 2u * qk, .gate_stride = 2u * s->value_heads,
		.decay_offset = s->value_heads, .output_stride = val, .commit = sq->commit,
		.epsilon = s->epsilon, .tree = sq->tree};
}

static SparkStatus LayerGatedBind(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	(void)q;
	const SparkDeviceGatedDeltaShape *s = c->shape;
	SparkDeviceGatedDeltaWeights *b = c->out;
	const uint64_t hid = st->shape->hidden, vh4 = 4ULL * s->value_heads;
	SparkStatus status = SPARK_STATUS_OK;
	LBW("gdn_qkvz", SparkDeviceGatedDeltaMix(s), hid, &b->mix);
	LBW("gdn_out", hid, SparkDeviceGatedDeltaValues(s), &b->out);
	LBW("gdn_ba", SparkDeviceGatedDeltaGates(s), hid, &b->gates);
	LBT("gdn_conv", "bf16", SparkDeviceGatedDeltaWindowBytes(s), &b->conv);
	LBT("gdn_a_log", "f32", vh4, &b->log_scale);
	LBT("gdn_dt_bias", "f32", vh4, &b->bias);
	LBT("gdn_norm", "bf16", 2ULL * s->value_dimension, &b->norm);
	return status;
}

static SparkStatus GatedRunRecurrent(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkOpsSequences *sq,
	const SparkLayerCall *c, uint32_t rows)
{
	const SparkDeviceGatedDeltaShape *s = c->shape;
	const SparkDeviceGatedDeltaWeights *w = c->weights;
	const SparkDeviceGatedDeltaScratch *sc = c->scratch;
	const uint32_t rl = c->u[0];
	SparkConvParams cv;
	SparkDeltaParams dl;
	GatedBuildParams(s, rows, sq, &cv, &dl);
	SparkStatus status = SparkOpsCausalConv(st->ops, q,
		SparkDeviceStageRecurrent(st, SPARK_DEVICE_GATED_DELTA_WINDOW_POOL, rl), sq,
		sq->tree ? GatedKeepSlab(st, s, sc->keep, rl, 0u) : sc->mix, w->conv, sc->mix, &cv);
	LAY_OK(SparkOpsGatedDelta(st->ops, q, SparkDeviceStageRecurrent(st, SPARK_DEVICE_GATED_DELTA_STATE_POOL, rl),
		sq, sc->mix, sc->gates, w->log_scale, w->bias, sc->delta, sc->core, &dl));
	return status;
}

static SparkStatus LayerGatedDelta(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const SparkDeviceGatedDeltaShape *s = c->shape;
	const SparkDeviceGatedDeltaWeights *w = c->weights;
	const SparkDeviceGatedDeltaScratch *sc = c->scratch;
	const uint32_t hid = st->shape->hidden, rows = c->step->rows, rl = c->u[0];
	const uint32_t mix = SparkDeviceGatedDeltaMix(s), gt = SparkDeviceGatedDeltaGates(s);
	const uint32_t val = SparkDeviceGatedDeltaValues(s);
	SparkOpsSequences sq = c->step->sequences;
	if (sq.tree)
		sq.snapshots = sc->snapshots;
	SparkStatus status = LPROJ(st, q, c->t[0], sc->mix, &w->mix, rows, hid, mix);
	LAY_OK(LPROJ(st, q, c->t[0], sc->gates, &w->gates, rows, hid, gt));
	if (!sq.commit)
	{
		LAY_OK(SparkOpsGather(st->ops, q, sc->mix, c->step->row_identity,
			GatedKeepSlab(st, s, sc->keep, rl, 0u), rows, mix, rows));
		LAY_OK(SparkOpsGather(st->ops, q, sc->gates, c->step->row_identity,
			GatedKeepSlab(st, s, sc->keep, rl, 1u), rows, gt, rows));
	}
	LAY_OK(GatedRunRecurrent(st, q, &sq, c, rows));
	const SparkGatedNormParams gn = {.rows = rows, .heads = s->value_heads, .head_dimension = s->value_dimension,
		.input_stride = val, .gate_stride = mix, .gate_offset = SparkDeviceGatedDeltaChannels(s),
		.output_stride = val, .epsilon = s->epsilon, .sigmoid_gate = s->sigmoid_gate};
	LAY_OK(SparkOpsRmsNormGate(st->ops, q, sc->core, sc->mix, w->norm, sc->gated, &gn));
	LAY_OK(LPROJ(st, q, sc->gated, c->t[1], &w->out, rows, val, hid));
	return status;
}

static SparkStatus LayerGatedKeep(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const SparkDeviceGatedDeltaShape *s = c->shape;
	const SparkDeviceGatedDeltaScratch *sc = c->scratch;
	const SparkDeviceKeepTensors *kp = c->keep;
	const uint32_t rl = c->u[0];
	if (!kp->rows)
		return SPARK_STATUS_OK;
	SparkStatus status = SparkOpsGather(st->ops, q, GatedKeepSlab(st, s, sc->keep, rl, 0u),
		kp->kept_rows, sc->mix, kp->rows, SparkDeviceGatedDeltaMix(s), kp->frame_rows);
	LAY_OK(SparkOpsGather(st->ops, q, GatedKeepSlab(st, s, sc->keep, rl, 1u),
		kp->kept_rows, sc->gates, kp->rows, SparkDeviceGatedDeltaGates(s), kp->frame_rows));
	LAY_OK(GatedRunRecurrent(st, q, &kp->sequences, c, kp->rows));
	return status;
}

static SparkTensor ChanKeepSlab(const SparkDeviceStage *st, const SparkDeviceChannelDeltaShape *s,
	SparkTensor keep, uint32_t rl, uint32_t part)
{
	const uint64_t w = SparkDeviceChannelDeltaWidth(s), vr = 2ULL * st->verify_rows;
	const uint64_t sz[3] = {vr * 3u * w, vr * w, vr * s->heads};
	const uint64_t off[3] = {0u, sz[0], sz[0] + sz[1]};
	return SparkTensorSlice(keep, rl * (sz[0] + sz[1] + sz[2]) + off[part], sz[part]);
}

static SparkStatus ChanRunRecurrent(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkOpsSequences *sq,
	const SparkLayerCall *c, uint32_t rows)
{
	const SparkDeviceChannelDeltaShape *s = c->shape;
	const SparkDeviceChannelDeltaWeights *w = c->weights;
	const SparkDeviceChannelDeltaScratch *sc = c->scratch;
	const uint32_t wd = SparkDeviceChannelDeltaWidth(s), ch = 3u * wd, rl = c->u[0];
	const SparkConvParams cv = {.channels = ch, .row_stride = ch, .sequences = sq->sequences,
		.kernel_taps = s->conv_taps, .commit = sq->commit, .weight_f32 = s->conv_f32, .swish_once = s->conv_swish_once};
	const SparkDeltaParams dl = {.rows = rows, .sequences = sq->sequences, .key_heads = s->heads,
		.value_heads = s->heads, .key_dimension = s->dimension, .value_dimension = s->dimension,
		.mix_stride = ch, .key_offset = wd, .value_offset = 2u * wd, .gate_stride = wd, .beta_stride = s->heads,
		.output_stride = wd, .commit = sq->commit, .epsilon = s->l2_epsilon != 0.0f ? s->l2_epsilon : s->epsilon,
		.minimum_log_decay = s->minimum_log_decay, .beta_mode = s->beta_mode, .prenorm_epsilon = s->prenorm_epsilon};
	SparkStatus status = SparkOpsCausalConv(st->ops, q,
		SparkDeviceStageRecurrent(st, SPARK_DEVICE_GATED_DELTA_WINDOW_POOL, rl), sq, sc->qkv, w->conv, sc->qkv, &cv);
	LAY_OK(SparkOpsChannelDelta(st->ops, q, SparkDeviceStageRecurrent(st, SPARK_DEVICE_GATED_DELTA_STATE_POOL, rl),
		sq, sc->qkv, sc->decay, sc->beta, w->log_scale, w->bias, sc->delta, sc->core, &dl));
	return status;
}

static SparkStatus LayerChanBind(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	(void)q;
	const SparkDeviceChannelDeltaShape *s = c->shape;
	SparkDeviceChannelDeltaWeights *b = c->out;
	const uint64_t hid = st->shape->hidden, wd = SparkDeviceChannelDeltaWidth(s), lr = s->low_rank;
	const uint64_t src = lr ? lr : hid;
	SparkStatus status = SPARK_STATUS_OK;
	LBW("kda_qkv", 3u * wd, hid, &b->qkv);
	LBW("kda_beta", s->heads, hid, &b->beta);
	if (lr)
		LBW("kda_f_a", lr, hid, &b->decay_down);
	LBW("kda_f", wd, src, &b->decay);
	if (lr && !s->gate_full_rank)
		LBW("kda_g_a", lr, hid, &b->gate_down);
	LBW("kda_g", wd, s->gate_full_rank ? hid : src, &b->gate);
	LBT("kda_conv", s->conv_f32 ? "f32" : "bf16", 3ULL * wd * s->conv_taps * (s->conv_f32 ? 4u : 2u), &b->conv);
	LBT("kda_a_log", "f32", 4ULL * s->heads, &b->log_scale);
	LBT("kda_dt_bias", "f32", 4ULL * wd, &b->bias);
	LBT("kda_norm", s->norm_f32 ? "f32" : "bf16", 1ULL * s->dimension * (s->norm_f32 ? 4u : 2u), &b->norm);
	LBW("kda_out", hid, wd, &b->out);
	return status;
}

static SparkStatus ChanDeltaProj(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c, uint32_t wd)
{
	const SparkDeviceChannelDeltaShape *s = c->shape;
	const SparkDeviceChannelDeltaWeights *w = c->weights;
	const SparkDeviceChannelDeltaScratch *sc = c->scratch;
	const uint32_t hid = st->shape->hidden, rows = c->step->rows, lr = s->low_rank;
	SparkStatus status = LPROJ(st, q, c->t[0], sc->qkv, &w->qkv, rows, hid, 3u * wd);
	LAY_OK(LPROJ(st, q, c->t[0], sc->beta, &w->beta, rows, hid, s->heads));
	if (lr)
	{
		LAY_OK(LPROJ(st, q, c->t[0], sc->low, &w->decay_down, rows, hid, lr));
		LAY_OK(LPROJ(st, q, sc->low, sc->decay, &w->decay, rows, lr, wd));
		if (!s->gate_full_rank)
			LAY_OK(LPROJ(st, q, c->t[0], sc->low, &w->gate_down, rows, hid, lr));
		LAY_OK(LPROJ(st, q, s->gate_full_rank ? c->t[0] : sc->low, sc->gate, &w->gate,
			rows, s->gate_full_rank ? hid : lr, wd));
		return status;
	}
	LAY_OK(LPROJ(st, q, c->t[0], sc->decay, &w->decay, rows, hid, wd));
	LAY_OK(LPROJ(st, q, c->t[0], sc->gate, &w->gate, rows, hid, wd));
	return status;
}

static SparkStatus LayerChanDelta(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const SparkDeviceChannelDeltaShape *s = c->shape;
	const SparkDeviceChannelDeltaWeights *w = c->weights;
	const SparkDeviceChannelDeltaScratch *sc = c->scratch;
	const uint32_t hid = st->shape->hidden, rows = c->step->rows, wd = SparkDeviceChannelDeltaWidth(s), rl = c->u[0];
	SparkStatus status = ChanDeltaProj(st, q, c, wd);
	if (!c->step->sequences.commit && sc->keep.bytes)
	{
		const SparkTensor src[3] = {sc->qkv, sc->decay, sc->beta};
		const uint32_t wds[3] = {3u * wd, wd, s->heads};
		for (uint32_t i = 0u; i < 3u; i++)
			LAY_OK(SparkOpsGather(st->ops, q, src[i], c->step->row_identity,
				ChanKeepSlab(st, s, sc->keep, rl, i), rows, wds[i], rows));
	}
	LAY_OK(ChanRunRecurrent(st, q, &c->step->sequences, c, rows));
	const SparkGatedNormParams gn = {.rows = rows, .heads = s->heads, .head_dimension = s->dimension,
		.input_stride = wd, .gate_stride = wd, .output_stride = wd, .epsilon = s->epsilon, .sigmoid_gate = 1u,
		.weight_f32 = s->norm_f32, .round_norm = s->norm_round, .round_once = s->norm_round_once};
	LAY_OK(SparkOpsRmsNormGate(st->ops, q, sc->core, sc->gate, w->norm, sc->gated, &gn));
	LAY_OK(LOUT(st, q, sc->gated, c->t[1], &w->out, rows, wd, hid, s->output_f32));
	return status;
}

static SparkStatus LayerChanKeep(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const SparkDeviceChannelDeltaShape *s = c->shape;
	const SparkDeviceChannelDeltaScratch *sc = c->scratch;
	const SparkDeviceKeepTensors *kp = c->keep;
	const uint32_t wd = SparkDeviceChannelDeltaWidth(s), rl = c->u[0];
	if (!kp->rows)
		return SPARK_STATUS_OK;
	const SparkTensor dst[3] = {sc->qkv, sc->decay, sc->beta};
	const uint32_t wds[3] = {3u * wd, wd, s->heads};
	SparkStatus status = SPARK_STATUS_OK;
	for (uint32_t i = 0u; i < 3u; i++)
		LAY_OK(SparkOpsGather(st->ops, q, ChanKeepSlab(st, s, sc->keep, rl, i),
			kp->kept_rows, dst[i], kp->rows, wds[i], kp->frame_rows));
	LAY_OK(ChanRunRecurrent(st, q, &kp->sequences, c, kp->rows));
	return status;
}

#include "inference/runner/device_layers_attn.h"
#include "inference/runner/device_layers_moe.h"

typedef SparkStatus (*LayerHandler)(SparkDeviceStage *, SparkDeviceQueue *, const SparkLayerCall *);

SparkStatus SparkDeviceLayerDispatch(uint32_t id, SparkDeviceStage *st, const SparkLayerCall *c)
{
	static const LayerHandler table[29] = {
		LayerGatedDelta, LayerGatedKeep, LayerChanDelta, LayerChanKeep, LayerLatentProj,
		LayerLatentAttend, LayerLatentAttendSel, LayerLatentOut, LayerLatentRun, LayerAttnRun,
		LayerAttnSel, LayerFfnBindNamed, LayerGatedFfn, LayerExperts, LayerRoutedFfn,
		LayerRoutedPoly, LayerSigExperts, LayerBranchNorm, LayerResNorm, LayerLinear,
		LayerLowRankBind, LayerLowRankRun, LayerLinearWeight, LayerGatedBind, LayerChanBind,
		LayerLatentBind, LayerAttnBind, LayerExpertsBind, LayerSigExpertsBind
	};
	return id < 29u ? table[id](st, c->queue, c) : SPARK_STATUS_INVALID_ARGUMENT;
}
