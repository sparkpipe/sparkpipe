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
	const uint32_t bad_c = !sq || !p->channels || p->row_stride < p->channels;
	if (bad_c || !p->sequences || !p->kernel_taps || p->kernel_taps > 8u)
		return OpsRefuse("causal_conv", "invalid conv channels or taps");
	const uint64_t wb = 2ULL * p->channels * SPARK_CONV_SPAN(p->kernel_taps, p->dilation), cb = 2ULL * p->channels;
	if (SPARK_CONV_SPAN(p->kernel_taps, p->dilation) > SPARK_CONV_SPAN_MAX
			|| p->sequences != sq->sequences || p->commit != sq->commit)
		return OpsRefuse("causal_conv", "invalid conv span or sequence tables");
	SparkConvParams lp = *p;
	lp.has_bias = !!bias;
	lp.state_slots = OpsCapSlots(c->t[0], wb);
	const OpsSlot slots[8] = {
		{c->t[0], OPS_SEQ_SLOTS(p->sequences, p->tree) * wb, OPS_RW},
		{sq->state_index, 4ULL * p->sequences, OPS_R}, {sq->row_begin, 4ULL * (p->sequences + 1u), OPS_R},
		{c->t[1], cb, OPS_R}, {c->t[2], 1ULL * p->channels * p->kernel_taps * (p->weight_f32 ? 4u : 2u), OPS_R},
		{c->t[3], cb, OPS_W}, {p->tree ? sq->parent_rows : sq->row_begin, 4ULL, OPS_R | (p->tree ? 0u : OPS_SKIP)},
		OPS_OPT(bias, c->t[2], cb, OPS_R)
	};
	const SparkStatus st = OpsCheckSlots("causal_conv", slots, 8u);
	if (st != SPARK_STATUS_OK)
		return st;
	if (!OpsConvTreeOk(p, sq, c->t[1], c->t[3]))
		return OpsRefuse("causal_conv", "invalid causal_conv tree step");
	const OpsGrid g = {SPARK_OPS_CAUSAL_CONV, (p->channels + 63u) / 64u, p->sequences, 1u, 64u, sizeof(lp), &lp};
	return OpsExec(o, q, &g, slots, 8u);
}

static uint32_t OpsSsmScanOk(const SparkOpsSequences *sq, const SparkSsmParams *p, uint64_t d_in, uint64_t xw)
{
	if (!sq || !p->rows || !p->sequences || !d_in)
		return 0u;
	if (!p->state_dimension || p->state_dimension > 128u || !p->groups || p->heads % p->groups != 0u)
		return 0u;
	if (p->conv_stride < xw || p->proj_stride < 1ULL * p->dt_offset + p->heads || (p->tree && p->commit))
		return 0u;
	if (p->sequences != sq->sequences || p->commit != sq->commit || p->tree != sq->tree)
		return 0u;
	return !p->tree || (sq->state_loads.range.buffer && sq->state_saves.range.buffer && sq->snapshots.range.buffer);
}

static SparkStatus OpsSsmScan(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkOpsSequences *sq = c->seq;
	const SparkSsmParams *p = c->p;
	const uint64_t d_in = 1ULL * p->heads * p->head_dimension, h4 = 4ULL * p->heads;
	const uint64_t xw = d_in + 2ULL * p->groups * p->state_dimension, stb = 4ULL * d_in * p->state_dimension;
	if (!OpsSsmScanOk(sq, p, d_in, xw))
		return OpsRefuse("ssm_scan", "invalid ssm_scan geometry or sequence tables");
	SparkSsmParams lp = *p;
	lp.state_slots = OpsCapSlots(c->t[0], stb);
	const uint32_t tsk = p->tree ? 0u : OPS_SKIP;
	const OpsGrid g = {SPARK_OPS_SSM_SCAN, p->heads, p->sequences, 1u, 128u, sizeof(lp), &lp};
	return OPS_RUN(o, q, g, {c->t[0], OPS_SEQ_SLOTS(p->sequences, p->tree) * stb, OPS_RW},
		{sq->state_index, 4ULL * p->sequences, OPS_R}, {sq->row_begin, 4ULL * (p->sequences + 1u), OPS_R},
		{c->t[1], OpsRowsBytes(p->rows, p->conv_stride, (uint32_t)xw, 2u), OPS_R},
		{c->t[2], OpsRowsBytes(p->rows, p->proj_stride, p->dt_offset + p->heads, 2u), OPS_R},
		{c->t[3], h4, OPS_R}, {c->t[4], h4, OPS_R}, {c->t[5], h4, OPS_R}, {c->t[6], 4ULL * p->rows * d_in, OPS_W},
		{p->tree ? sq->state_loads : sq->row_begin, 4ULL * p->rows, OPS_R | tsk},
		{p->tree ? sq->state_saves : sq->row_begin, 4ULL * p->rows, OPS_R | tsk},
		{p->tree ? sq->snapshots : c->t[0], SPARK_DELTA_SNAPSHOT_MAX * stb, OPS_RW | tsk});
}

static SparkStatus OpsSsmGate(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkSsmParams *p = c->p;
	const uint64_t d_in = 1ULL * p->heads * p->head_dimension;
	const uint32_t bad_g = !p->rows || !d_in || !p->groups;
	if (bad_g || d_in % p->groups != 0u || p->proj_stride < d_in)
		return OpsRefuse("ssm_norm_gate", "invalid ssm_norm_gate dimensions");
	const OpsGrid g = {SPARK_OPS_SSM_NORM_GATE, p->rows, p->groups, 1u, 256u, sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], 4ULL * p->rows * d_in, OPS_R},
		{c->t[1], OpsRowsBytes(p->rows, p->proj_stride, (uint32_t)d_in, 2u), OPS_R},
		{c->t[2], 2ULL * d_in, OPS_R}, {c->t[3], 2ULL * p->rows * d_in, OPS_W});
}

static uint32_t OpsDeltaMixWidth(const SparkDeltaParams *p)
{
	const uint32_t qk = p->key_heads * p->key_dimension, vw = p->value_heads * p->value_dimension;
	const uint32_t m0 = (p->query_offset > p->key_offset ? p->query_offset : p->key_offset) + qk;
	return p->value_offset + vw > m0 ? p->value_offset + vw : m0;
}

static uint32_t OpsDeltaBaseOk(const SparkOpsSequences *sq, const SparkDeltaParams *p)
{
	if (!sq || !p->rows || !p->sequences || !p->key_heads)
		return 0u;
	if (p->key_dimension != SPARK_OPS_DELTA_KEY_DIM || !p->value_dimension || (p->value_dimension & 3u))
		return 0u;
	if (p->mix_stride < OpsDeltaMixWidth(p))
		return 0u;
	return p->sequences == sq->sequences && p->commit == sq->commit;
}

static SparkStatus OpsDeltaSeqCheck(const char *op, const SparkOpsSequences *sq, const SparkDeltaParams *p,
	SparkTensor st_t, uint64_t stb)
{
	const uint64_t r4 = 4ULL * p->rows;
	const OpsSlot s[6] = {
		{st_t, OPS_SEQ_SLOTS(p->sequences, p->tree) * stb, 0u},
		{sq->state_index, 4ULL * p->sequences, 0u}, {sq->row_begin, 4ULL * (p->sequences + 1u), 0u},
		OPS_CHK_IF(p->tree, sq->state_loads, r4), OPS_CHK_IF(p->tree, sq->state_saves, r4),
		OPS_CHK_IF(p->tree, sq->snapshots, SPARK_DELTA_SNAPSHOT_MAX * stb)
	};
	return OpsCheckSlots(op, s, 6u);
}

static void OpsDeltaSlices(const SparkTensor *t, uint32_t ch, uint64_t vc, uint64_t sc, SparkTensor io[7])
{
	const SparkTensor scr = t[5u + ch];
	const uint64_t c2 = ch ? vc : sc;
	io[0] = t[0];
	io[1] = t[1];
	io[2] = t[6u + ch];
	io[3] = SparkTensorSlice(scr, 0u, vc);
	io[4] = SparkTensorSlice(scr, vc, vc);
	io[5] = SparkTensorSlice(scr, 2u * vc, c2);
	io[6] = SparkTensorSlice(scr, 2u * vc + c2, sc);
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
	const uint32_t gw = (p->decay_offset > p->beta_offset ? p->decay_offset : p->beta_offset) + p->value_heads;
	if (!OpsGatedDeltaOk(sq, p) || p->gate_stride < gw)
		return OpsRefuse("gated_delta", "invalid gated_delta dimensions or tree buffers");
	const uint64_t vc = 4ULL * p->rows * p->key_heads * p->key_dimension, vh4 = 4ULL * p->value_heads;
	const uint64_t sc = p->rows * vh4, stb = vh4 * p->key_dimension * p->value_dimension;
	if (OpsDeltaSeqCheck("spark_gated_delta_prepare", sq, p, t[0], stb) != SPARK_STATUS_OK)
		return SPARK_STATUS_INVALID_ARGUMENT;
	SparkDeltaParams lp = *p;
	lp.state_slots = OpsCapSlots(t[0], stb);
	SparkTensor io[7];
	OpsDeltaSlices(t, 0u, vc, sc, io);
	const OpsGrid pg = {SPARK_OPS_DELTA_PREPARE, p->key_heads, p->rows, 1u, p->key_dimension, sizeof(lp), &lp};
	const uint64_t ob = OpsRowsBytes(p->rows, p->output_stride, p->value_heads * p->value_dimension, 2u);
	const SparkStatus st = OPS_RUN(o, q, pg, {t[5], 2u * (vc + sc), 0u},
		{t[1], OpsRowsBytes(p->rows, p->mix_stride, OpsDeltaMixWidth(p), 2u), OPS_R},
		{t[2], OpsRowsBytes(p->rows, p->gate_stride, gw, 2u), OPS_R}, {t[3], vh4, OPS_R},
		{t[4], vh4, OPS_R}, {t[6], ob, 0u},
		OPS_BND(io[3], OPS_W), OPS_BND(io[4], OPS_W), OPS_BND(io[5], OPS_W), OPS_BND(io[6], OPS_W));
	return st != SPARK_STATUS_OK ? st : OpsDeltaRule(o, q, sq, &lp, io);
}

static SparkStatus OpsChanDelta(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkOpsSequences *sq = c->seq;
	const SparkDeltaParams *p = c->p;
	const SparkTensor *t = c->t;
	const uint32_t kh = p->key_heads, kd = kh * p->key_dimension;
	const uint32_t bad = p->tree || sq->tree || p->value_heads != kh;
	if (!OpsDeltaBaseOk(sq, p) || bad || p->gate_stride < kd || p->beta_stride < kh)
		return OpsRefuse("channel_delta", "invalid channel_delta geometry");
	const uint64_t vc = 4ULL * p->rows * kd, sc = 4ULL * p->rows * kh, stb = 4ULL * kd * p->value_dimension;
	if (OpsDeltaSeqCheck("spark_channel_delta_prepare", sq, p, t[0], stb) != SPARK_STATUS_OK)
		return SPARK_STATUS_INVALID_ARGUMENT;
	SparkDeltaParams lp = *p;
	lp.channel_decay = 1u;
	lp.state_slots = OpsCapSlots(t[0], stb);
	SparkTensor io[7];
	OpsDeltaSlices(t, 1u, vc, sc, io);
	const OpsGrid pg = {SPARK_OPS_CHANNEL_DELTA_PREPARE, kh, p->rows, 1u, p->key_dimension, sizeof(lp), &lp};
	const uint64_t ob = OpsRowsBytes(p->rows, p->output_stride, kh * p->value_dimension, 2u);
	const SparkStatus st = OPS_RUN(o, q, pg, {t[6], 3u * vc + sc, 0u},
		{t[1], OpsRowsBytes(p->rows, p->mix_stride, OpsDeltaMixWidth(p), 2u), OPS_R},
		{t[2], OpsRowsBytes(p->rows, p->gate_stride, kd, 2u), OPS_R},
		{t[3], OpsRowsBytes(p->rows, p->beta_stride, kh, 2u), OPS_R}, {t[4], 4ULL * kh, OPS_R},
		{t[5], 4ULL * kd, OPS_R}, {t[7], ob, 0u},
		OPS_BND(io[3], OPS_W), OPS_BND(io[4], OPS_W), OPS_BND(io[5], OPS_W), OPS_BND(io[6], OPS_W));
	return st != SPARK_STATUS_OK ? st : OpsDeltaRule(o, q, sq, &lp, io);
}

static uint64_t OpsStripedBytes(const SparkF8c12StripedParams *p)
{
	const uint64_t elems = (uint64_t)p->row_count * (uint64_t)p->row_elements;
	const uint64_t descs = (uint64_t)p->row_count * 16ULL;
	const uint64_t nibs = (uint64_t)p->row_count * (uint64_t)p->row_nibble_bytes;
	return 32ULL + descs + elems + nibs + (uint64_t)p->total_escapes * 6ULL;
}

static uint32_t OpsStripedOk(const SparkF8c12StripedParams *p, uint32_t need_out)
{
	if (!p || !p->row_count || !p->row_elements)
		return 0u;
	if (need_out && !p->out_rows)
		return 0u;
	const uint64_t elems = (uint64_t)p->row_count * (uint64_t)p->row_elements;
	if ((uint64_t)p->total_escapes > elems)
		return 0u;
	return p->row_nibble_bytes == (uint32_t)(((uint64_t)p->row_elements + 1ULL) / 2ULL);
}

static SparkStatus OpsDecodeCodec(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkF8c12Params *p = c->p;
	if (!p || p->high_base > 120u || p->escape_count > p->element_count)
		return OpsRefuse("decode_f8c12", "invalid f8c12 parameters");
	const uint64_t cnt = p->element_count, esc = p->escape_count;
	const uint64_t enc_b = 32ULL + cnt + ((cnt + 1ULL) / 2ULL) + esc * 6ULL;
	if (!cnt) {
		const OpsSlot s[1] = {{c->t[0], enc_b, 0u}};
		return OpsCheckSlots("decode_f8c12", s, 1u);
	}
	const OpsSlot s[2] = {{c->t[0], enc_b, OPS_R}, {c->t[1], cnt * 2ULL, OPS_W}};
	const OpsGrid dg = {SPARK_OPS_DECODE_F8C12_DENSE, (uint32_t)((cnt + 255ULL) / 256ULL), 1u, 1u, 256u, sizeof(*p), p};
	const SparkStatus st = OpsExec(o, q, &dg, s, 2u);
	if (st != SPARK_STATUS_OK || !esc)
		return st;
	const OpsGrid eg = {SPARK_OPS_DECODE_F8C12_ESCAPES, (uint32_t)((esc + 255ULL) / 256ULL), 1u, 1u, 256u, sizeof(*p), p};
	return OpsExec(o, q, &eg, s, 2u);
}

static SparkStatus OpsLinearCodec(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkF8c12Params *fp = c->p;
	const SparkGemvParams *gp = (const SparkGemvParams *)c->opt[0];
	if (!fp || !gp)
		return OpsRefuse("linear_f8c12", "missing f8c12 or gemv parameters");
	if ((uint64_t)fp->element_count != (uint64_t)gp->output_dimension * (uint64_t)gp->input_dimension)
		return OpsRefuse("linear_f8c12", "f8c12 element_count mismatch");
	const SparkStatus st = SparkOpsDecodeF8c12(o, q, c->t[1], c->t[2], fp);
	return st != SPARK_STATUS_OK ? st : SparkOpsLinear(o, q, c->t[0], c->t[2], c->t[3], gp);
}

static SparkStatus OpsGatherCodec(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkF8c12StripedParams *p = c->p;
	if (!OpsStripedOk(p, 1u))
		return OpsRefuse("gather_f8c12_rows", "invalid f8c12 striped parameters");
	const OpsSlot s[3] = {{c->t[0], OpsStripedBytes(p), OPS_R},
		{c->t[1], (uint64_t)p->out_rows * 4ULL, OPS_R},
		{c->t[2], (uint64_t)p->out_rows * (uint64_t)p->row_elements * 2ULL, OPS_W}};
	const OpsGrid g = {SPARK_OPS_GATHER_F8C12_ROWS, p->out_rows, 1u, 1u, 256u, sizeof(*p), p};
	return OpsExec(o, q, &g, s, 3u);
}

static SparkStatus OpsGemvCodec(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkF8c12StripedParams *p = c->p;
	if (!OpsStripedOk(p, 0u))
		return OpsRefuse("gemv_f8c12", "invalid f8c12 striped parameters");
	const OpsSlot s[3] = {{c->t[0], OpsStripedBytes(p), OPS_R},
		{c->t[1], (uint64_t)p->row_elements * 2ULL, OPS_R},
		{c->t[2], (uint64_t)p->row_count * 2ULL, OPS_W}};
	const OpsGrid g = {SPARK_OPS_GEMV_F8C12_R1,
		(p->row_count + SPARK_GEMV_OUTPUTS - 1u) / SPARK_GEMV_OUTPUTS, 1u, 1u, 128u, sizeof(*p), p};
	return OpsExec(o, q, &g, s, 3u);
}

typedef SparkStatus (*OpsHandler)(SparkDeviceOps *, SparkDeviceQueue *, const SparkOpsCall *);

SparkStatus SparkOpsDispatch(SparkDeviceOps *o, SparkDeviceQueue *q, uint32_t id, const SparkOpsCall *c)
{
	static const OpsHandler table[61] = {
		OpsLaunchRaw, OpsGather, OpsHeadGate, OpsRankCombine, OpsRankRows, OpsRmsResidual, OpsRmsGate,
		OpsHeadRope, OpsLinear, OpsLinearScale, OpsConv, OpsSsmScan, OpsSsmGate, OpsGatedDelta,
		OpsChanDelta, OpsKv, OpsAttn, OpsAttnExtra, OpsAttnGather, OpsIdxStore, OpsIdxScore,
		OpsIdxPooled, OpsIdxRow, OpsIdxPoolKeys, OpsAddRows, OpsGated, OpsRmsBranches, OpsRmsScaled,
		OpsScale, OpsRouteTopk, OpsCombine, OpsRouteScore, OpsRmsBf16, OpsAttnRes, OpsHyper, OpsHcMix,
		OpsHcPost, OpsHcSite, OpsHcComb, OpsHcReduce, OpsKeyGate, OpsKvSave, OpsKvComp, OpsCompPos,
		OpsRouted, OpsNgramHash, OpsNgramGather, OpsNgramHist, OpsLogprob, OpsSample, OpsPolyNorm,
		OpsDiffGate, OpsRouteLocal, OpsIdxTopk, OpsSigmoidRows, OpsBlockQdq, OpsStreamRead,
		OpsDecodeCodec, OpsLinearCodec, OpsGatherCodec, OpsGemvCodec
	};
	return id < 61u ? table[id](o, q, c) : SPARK_STATUS_INVALID_ARGUMENT;
}
