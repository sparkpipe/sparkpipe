#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <dlfcn.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "inference/runner/device_ops.h"
#include "sparkpipe/spark_sampling.h"

_Static_assert(SPARK_SAMPLE_MAX_LOGPROBS == SPARK_SAMPLING_MAX_LOGPROBS
	&& SPARK_SAMPLE_NO_TOKEN == SPARK_SAMPLING_NO_TOKEN
	&& sizeof(SparkSampleLogprob) == sizeof(SparkSamplingLogprob),
	"the Metal sampler writes the sampling ABI's logprob rows");

#include "inference/runner/device_ops_core.h"
#include "inference/runner/device_ops_attn.h"
#include "inference/runner/device_ops_route.h"
#include "inference/runner/device_ops_seq.h"

static uint32_t OpsConvTreeOk(const SparkConvParams *p, const SparkOpsSequences *sq, SparkTensor in, SparkTensor out)
{
	if (p->tree != sq->tree)
		return 0u;
	if (!p->tree)
		return 1u;
	if (p->commit || !sq->parent_rows.range.buffer)
		return 0u;
	return in.range.buffer != out.range.buffer || in.range.offset != out.range.offset;
}

static SparkStatus OpsConv(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkConvParams *p = c->p;
	const SparkOpsSequences *sq = c->seq;
	const SparkTensor *bias = c->opt[0];
	if (!p->channels || !p->sequences || !p->kernel_taps || p->kernel_taps > 8u)
		return OpsRefuse("causal_conv", "invalid conv channels or taps");
	if (SPARK_CONV_SPAN(p->kernel_taps, p->dilation) > SPARK_CONV_SPAN_MAX
			|| p->sequences != sq->sequences || p->commit != sq->commit)
		return OpsRefuse("causal_conv", "invalid conv span or sequence tables");
	SparkConvParams lp = *p;
	lp.has_bias = !!bias;
	const OpsSlot slots[8] = {
		{c->t[0], 2ULL * p->channels * SPARK_CONV_SPAN(p->kernel_taps, p->dilation), OPS_RW},
		{sq->state_index, 4ULL * p->sequences, OPS_R}, {sq->row_begin, 4ULL * (p->sequences + 1u), OPS_R},
		OPS_BND(c->t[1], OPS_R), {c->t[2], 1ULL * p->channels * p->kernel_taps * (p->weight_f32 ? 4u : 2u), OPS_R},
		OPS_BND(c->t[3], OPS_W), OPS_BND(p->tree ? sq->parent_rows : sq->row_begin, OPS_R),
		OPS_OPT(bias, c->t[2], 2ULL * p->channels, OPS_R)
	};
	const SparkStatus st = OpsCheckSlots("causal_conv", slots, 8u);
	if (st != SPARK_STATUS_OK)
		return st;
	if (!OpsConvTreeOk(p, sq, c->t[1], c->t[3]))
		return OpsRefuse("causal_conv", "invalid causal_conv tree step");
	const OpsGrid g = {SPARK_OPS_CAUSAL_CONV, (p->channels + 63u) / 64u, p->sequences, 1u, 64u, sizeof(lp), &lp};
	return OpsExec(o, q, &g, slots, 8u);
}

static SparkStatus OpsSsmScan(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkOpsSequences *sq = c->seq;
	const SparkSsmParams *p = c->p;
	const uint64_t d_in = 1ULL * p->heads * p->head_dimension, h4 = 4ULL * p->heads;
	const uint32_t bad_dim = !p->rows || !p->sequences || !d_in || !p->state_dimension || p->state_dimension > 128u;
	const uint32_t bad_seq = p->sequences != sq->sequences || p->commit != sq->commit || p->tree != sq->tree;
	if (bad_dim || !p->groups || p->heads % p->groups != 0u || bad_seq)
		return OpsRefuse("ssm_scan", "invalid ssm_scan geometry or sequence tables");
	const OpsGrid g = {SPARK_OPS_SSM_SCAN, p->heads, p->sequences, 1u, 128u, sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], 4ULL * d_in * p->state_dimension, OPS_RW},
		OPS_BND(sq->state_index, OPS_R), OPS_BND(sq->row_begin, OPS_R), OPS_BND(c->t[1], OPS_R), OPS_BND(c->t[2], OPS_R),
		{c->t[3], h4, OPS_R}, {c->t[4], h4, OPS_R}, {c->t[5], h4, OPS_R}, {c->t[6], 4ULL * p->rows * d_in, OPS_W},
		OPS_BND(p->tree ? sq->state_loads : sq->row_begin, OPS_R),
		OPS_BND(p->tree ? sq->state_saves : sq->row_begin, OPS_R),
		OPS_BND(p->tree ? sq->snapshots : c->t[0], OPS_RW));
}

static SparkStatus OpsSsmGate(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkSsmParams *p = c->p;
	const uint64_t d_in = 1ULL * p->heads * p->head_dimension;
	if (!p->rows || !d_in || !p->groups || d_in % p->groups != 0u)
		return OpsRefuse("ssm_norm_gate", "invalid ssm_norm_gate dimensions");
	const OpsGrid g = {SPARK_OPS_SSM_NORM_GATE, p->rows, p->groups, 1u, 256u, sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], 4ULL * p->rows * d_in, OPS_R}, OPS_BND(c->t[1], OPS_R),
		{c->t[2], 2ULL * d_in, OPS_R}, {c->t[3], 2ULL * p->rows * d_in, OPS_W});
}

static uint32_t OpsDeltaBaseOk(const SparkOpsSequences *sq, const SparkDeltaParams *p)
{
	if (!p->rows || !p->key_heads || p->key_dimension != SPARK_OPS_DELTA_KEY_DIM)
		return 0u;
	if (!p->value_dimension || (p->value_dimension & 3u))
		return 0u;
	return p->sequences == sq->sequences && p->commit == sq->commit;
}

static SparkStatus OpsDeltaRule(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsSequences *sq,
	const SparkDeltaParams *p, const SparkTensor *io)
{
	const SparkDeviceBinding b[12] = {
		OpsBind(io[0], OPS_RW), OpsBind(sq->state_index, OPS_R), OpsBind(sq->row_begin, OPS_R),
		OpsBind(io[3], OPS_R), OpsBind(io[4], OPS_R), OpsBind(io[5], OPS_R), OpsBind(io[6], OPS_R),
		OpsBind(io[1], OPS_R), OpsBind(io[2], OPS_W),
		OpsBind(p->tree ? sq->state_loads : sq->row_begin, OPS_R),
		OpsBind(p->tree ? sq->state_saves : sq->row_begin, OPS_R),
		OpsBind(p->tree ? sq->snapshots : io[0], OPS_RW)
	};
	const OpsGrid rg = {SPARK_OPS_DELTA_RULE, (p->value_dimension + 15u) / 16u, p->value_heads,
		p->sequences, 128u, sizeof(*p), p};
	return OpsLaunchGrid(o, q, &rg, b, p->channel_decay ? 9u : 12u);
}

static uint32_t OpsGatedDeltaOk(const SparkOpsSequences *sq, const SparkDeltaParams *p)
{
	if (!OpsDeltaBaseOk(sq, p) || p->value_heads % p->key_heads != 0u || p->value_heads / p->key_heads > 128u)
		return 0u;
	if (p->tree != sq->tree || (p->tree && p->commit))
		return 0u;
	return !p->tree || (sq->state_loads.range.buffer && sq->state_saves.range.buffer && sq->snapshots.range.buffer);
}

static SparkStatus OpsGatedDelta(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkOpsSequences *sq = c->seq;
	const SparkDeltaParams *p = c->p;
	const SparkTensor *t = c->t;
	if (!OpsGatedDeltaOk(sq, p))
		return OpsRefuse("gated_delta", "invalid gated_delta dimensions or tree buffers");
	const uint64_t vc = 4ULL * p->rows * p->key_heads * p->key_dimension, vh4 = 4ULL * p->value_heads;
	const uint64_t sc = p->rows * vh4, stb = vh4 * p->key_dimension * p->value_dimension, r4 = 4ULL * p->rows;
	const SparkTensor io[7] = {t[0], t[1], t[6], SparkTensorSlice(t[5], 0u, vc),
		SparkTensorSlice(t[5], vc, vc), SparkTensorSlice(t[5], 2u * vc, sc), SparkTensorSlice(t[5], 2u * vc + sc, sc)};
	const OpsGrid pg = {SPARK_OPS_DELTA_PREPARE, p->key_heads, p->rows, 1u, p->key_dimension, sizeof(*p), p};
	const SparkStatus st = OPS_RUN(o, q, pg, {t[5], 2u * (vc + sc), 0u}, {t[0], stb, 0u},
		OPS_BND(t[1], OPS_R), OPS_BND(t[2], OPS_R), {t[3], vh4, OPS_R}, {t[4], vh4, OPS_R},
		{t[6], OpsRowsBytes(p->rows, p->output_stride, p->value_heads * p->value_dimension, 2u), 0u},
		OPS_CHK_IF(p->tree, sq->state_loads, r4), OPS_CHK_IF(p->tree, sq->state_saves, r4),
		OPS_CHK_IF(p->tree, sq->snapshots, SPARK_DELTA_SNAPSHOT_MAX * stb),
		OPS_BND(io[3], OPS_W), OPS_BND(io[4], OPS_W), OPS_BND(io[5], OPS_W), OPS_BND(io[6], OPS_W));
	return st != SPARK_STATUS_OK ? st : OpsDeltaRule(o, q, sq, p, io);
}

static SparkStatus OpsChanDelta(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkOpsSequences *sq = c->seq;
	const SparkDeltaParams *p = c->p;
	const SparkTensor *t = c->t;
	const uint32_t kh = p->key_heads, kd = kh * p->key_dimension;
	if (!OpsDeltaBaseOk(sq, p) || p->value_heads != kh || p->gate_stride < kd || p->beta_stride < kh)
		return OpsRefuse("channel_delta", "invalid channel_delta geometry");
	SparkDeltaParams lp = *p;
	lp.channel_decay = 1u;
	const uint64_t vc = 4ULL * p->rows * kd, sc = 4ULL * p->rows * kh;
	const SparkTensor io[7] = {t[0], t[1], t[7], SparkTensorSlice(t[6], 0u, vc),
		SparkTensorSlice(t[6], vc, vc), SparkTensorSlice(t[6], 2u * vc, vc), SparkTensorSlice(t[6], 3u * vc, sc)};
	const OpsGrid pg = {SPARK_OPS_CHANNEL_DELTA_PREPARE, kh, p->rows, 1u, p->key_dimension, sizeof(lp), &lp};
	const SparkStatus st = OPS_RUN(o, q, pg, {t[6], 3u * vc + sc, 0u}, {t[0], 4ULL * kd * p->value_dimension, 0u},
		OPS_BND(t[1], OPS_R), {t[2], OpsRowsBytes(p->rows, p->gate_stride, kd, 2u), OPS_R},
		{t[3], OpsRowsBytes(p->rows, p->beta_stride, kh, 2u), OPS_R}, {t[4], 4ULL * kh, OPS_R},
		{t[5], 4ULL * kd, OPS_R}, {t[7], OpsRowsBytes(p->rows, p->output_stride, kh * p->value_dimension, 2u), 0u},
		OPS_BND(io[3], OPS_W), OPS_BND(io[4], OPS_W), OPS_BND(io[5], OPS_W), OPS_BND(io[6], OPS_W));
	return st != SPARK_STATUS_OK ? st : OpsDeltaRule(o, q, sq, &lp, io);
}

typedef SparkStatus (*OpsHandler)(SparkDeviceOps *, SparkDeviceQueue *, const SparkOpsCall *);

SparkStatus SparkOpsDispatch(SparkDeviceOps *o, SparkDeviceQueue *q, uint32_t id, const SparkOpsCall *c)
{
	static const OpsHandler table[57] = {
		OpsLaunchRaw, OpsGather, OpsHeadGate, OpsRankCombine, OpsRankRows, OpsRmsResidual, OpsRmsGate,
		OpsHeadRope, OpsLinear, OpsLinearScale, OpsConv, OpsSsmScan, OpsSsmGate, OpsGatedDelta,
		OpsChanDelta, OpsKv, OpsAttn, OpsAttnExtra, OpsAttnGather, OpsIdxStore, OpsIdxScore,
		OpsIdxPooled, OpsIdxRow, OpsIdxPoolKeys, OpsAddRows, OpsGated, OpsRmsBranches, OpsRmsScaled,
		OpsScale, OpsRouteTopk, OpsCombine, OpsRouteScore, OpsRmsBf16, OpsAttnRes, OpsHyper, OpsHcMix,
		OpsHcPost, OpsHcSite, OpsHcComb, OpsHcReduce, OpsKeyGate, OpsKvSave, OpsKvComp, OpsCompPos,
		OpsRouted, OpsNgramHash, OpsNgramGather, OpsNgramHist, OpsLogprob, OpsSample, OpsPolyNorm,
		OpsDiffGate, OpsRouteLocal, OpsIdxTopk, OpsSigmoidRows, OpsBlockQdq, OpsStreamRead
	};
	return id < 57u ? table[id](o, q, c) : SPARK_STATUS_INVALID_ARGUMENT;
}
