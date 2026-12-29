#ifndef SPARKPIPE_INFERENCE_RUNNER_DEVICE_OPS_SEQ_H
#define SPARKPIPE_INFERENCE_RUNNER_DEVICE_OPS_SEQ_H

static uint32_t OpsHyperGridX(const SparkHyperParams *p, uint32_t m)
{
	if (m == 1u || m == 6u)
		return p->streams;
	return m == 4u ? p->rows : OpsVecGrid((m == 2u || m == 3u) ? p->width : 1ULL * p->streams * p->width, 8u);
}

static SparkStatus OpsHyper(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	static const uint8_t ks[8] = {
		SPARK_OPS_HYPER_EXPAND, SPARK_OPS_GROUP_RMSNORM, SPARK_OPS_HYPER_GATE, SPARK_OPS_HYPER_MIX,
		SPARK_OPS_HYPER_INJECT_WEIGHTS, SPARK_OPS_HYPER_INJECT, SPARK_OPS_HYPER_KEY_GATE, SPARK_OPS_HYPER_ADD};
	static const uint8_t sp[8][4] = {{0x11, 0x22, 0, 0}, {0x21, 0x31, 0x22, 0}, {0x13, 0, 0, 0}, {0x21, 0x21, 0x12, 0},
		{0x21, 0x41, 0x52, 0}, {0x23, 0x11, 0x51, 0}, {0x21, 0x21, 0x11, 0x22}, {0x23, 0x21, 0x21, 0}};
	const SparkHyperParams *p = c->p;
	const uint32_t m = c->u[0], s = p->streams, w = p->width;
	if (!p->rows || !s || s > SPARK_HYPER_MAX_STREAMS || !w)
		return OpsRefuse("hyper", "invalid hyper geometry");
	if (m == 2u && p->divisor == 0.0f)
		return OpsRefuse("hyper", "zero hyper gate divisor");
	const uint64_t b1 = 2ULL * p->rows * w, sw = 1ULL * s * w;
	const uint64_t sz[6] = {0u, b1, b1 * s, 4ULL * sw, 2ULL * sw * s, 4ULL * p->rows * s};
	OpsSlot slots[4];
	uint32_t n = 0u;
	for (; n < 4u && sp[m][n]; n++)
		slots[n] = (OpsSlot){c->t[n], sz[sp[m][n] >> 4], sp[m][n] & 7u};
	const OpsGrid g = {(SparkOpsKernel)ks[m], OpsHyperGridX(p, m), m == 4u ? 1u : p->rows, 1u,
		(m == 1u || m == 6u) ? OpsThreads(w, 1024u) : 256u, sizeof(*p), p};
	return OpsExec(o, q, &g, slots, n);
}

static uint32_t OpsHcOk(const SparkHcParams *p, uint32_t exact4)
{
	if (!p->rows || !p->width || !p->streams || p->streams > SPARK_HC_MAX_STREAMS)
		return 0u;
	return !exact4 || p->streams == SPARK_HC_MAX_STREAMS;
}

static SparkStatus OpsHcMix(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkHcParams *p = c->p;
	if (!OpsHcOk(p, 0u) || (p->mixes != 2u * p->streams && p->mixes != p->streams))
		return OpsRefuse("hc_mix", "invalid hc_mix streams or mixes");
	if (p->mixes != 8u && p->mixes != 4u)
		return OpsRefuse("hc_mix", "hc_mix requires 4 or 8 mixes");
	const uint64_t flat = 1ULL * p->streams * p->width;
	const uint32_t hp = p->mixes > p->streams;
	const OpsGrid g = {p->mixes == 8u ? SPARK_OPS_HC_MIX8 : SPARK_OPS_HC_MIX4, p->rows, 1u, 1u, 256u, sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], 2ULL * p->rows * flat, OPS_R},
		{c->t[1], 4ULL * p->mixes * flat, OPS_R}, {c->t[2], 4ULL * p->mixes, OPS_R}, {c->t[3], 4ULL * (hp + 1u), OPS_R},
		{hp ? c->t[4] : c->t[2], 4ULL * p->rows * p->streams, hp ? OPS_W : (OPS_R | OPS_SKIP)},
		{c->t[5], 2ULL * p->rows * p->width, OPS_W});
}

static SparkStatus OpsHcPost(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkHcParams *p = c->p;
	if (!OpsHcOk(p, 0u))
		return OpsRefuse("hc_post", "rows, width and 1..4 streams required");
	const uint64_t flat = 1ULL * p->streams * p->width;
	const OpsGrid g = {SPARK_OPS_HC_POST, OpsVecGrid(flat, 8u), p->rows, 1u, 256u, sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], 2ULL * p->rows * flat, OPS_RW},
		{c->t[1], 4ULL * p->rows * p->streams, OPS_R}, {c->t[2], 2ULL * p->rows * p->width, OPS_R});
}

static SparkStatus OpsHcSite(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	static const SparkOpsKernel ks[3] = {SPARK_OPS_HC_SITE, SPARK_OPS_HC_SITE_LAGGED, SPARK_OPS_HC_SITE_CLAMPED};
	const SparkHcParams *p = c->p;
	const uint32_t mode = c->u[0];
	if (mode == 2u && (!p->iterations || !(p->gate_clamp > 0.0f)))
		return OpsRefuse("hc_site_clamped", "invalid iterations or gate_clamp");
	if (mode == 2u && (!(p->residual_clamp > 0.0f) || !(p->sum_floor > 0.0f)))
		return OpsRefuse("hc_site_clamped", "invalid residual_clamp or sum_floor");
	if (!OpsHcOk(p, 1u) || p->mixes != SPARK_HC_COMB_MIXES)
		return OpsRefuse("hc_site", "rows, width, 4 streams and 24 mixes required");
	const uint64_t flat = 1ULL * SPARK_HC_MAX_STREAMS * p->width, r4 = 4ULL * p->rows * SPARK_HC_MAX_STREAMS;
	const OpsGrid g = {ks[mode], p->rows, 1u, 1u, 256u, sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], 2ULL * p->rows * flat, OPS_R},
		{c->t[1], 4ULL * SPARK_HC_COMB_MIXES * flat, OPS_R}, {c->t[2], 4ULL * SPARK_HC_COMB_MIXES, OPS_R},
		{c->t[3], 12u, OPS_R}, {c->t[4], r4, OPS_W}, {c->t[5], r4 * SPARK_HC_MAX_STREAMS, OPS_W},
		{c->t[6], 2ULL * p->rows * p->width, OPS_W},
		{mode == 1u ? c->t[7] : c->t[4], r4, mode == 1u ? OPS_RW : OPS_SKIP});
}

static SparkStatus OpsHcComb(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkHcParams *p = c->p;
	if (!OpsHcOk(p, 1u))
		return OpsRefuse("hc_post_comb", "rows, width and 4 streams required");
	const uint64_t r4 = 4ULL * p->rows * SPARK_HC_MAX_STREAMS;
	const OpsGrid g = {c->u[0] ? SPARK_OPS_HC_POST_COMB_F32 : SPARK_OPS_HC_POST_COMB,
		OpsVecGrid(p->width, 8u), p->rows, 1u, 256u, sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], 2ULL * p->rows * SPARK_HC_MAX_STREAMS * p->width, OPS_RW},
		{c->t[1], r4, OPS_R}, {c->t[2], r4 * SPARK_HC_MAX_STREAMS, OPS_R}, {c->t[3], 2ULL * p->rows * p->width, OPS_R});
}

static SparkStatus OpsHcReduce(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkHcParams *p = c->p;
	const uint32_t hp = c->u[0];
	if (!OpsHcOk(p, 0u))
		return OpsRefuse("hc_reduce", "rows, width and 1..4 streams required");
	const OpsGrid g = {hp ? SPARK_OPS_HC_COLLAPSE : SPARK_OPS_STREAM_MEAN,
		OpsVecGrid(p->width, 8u), p->rows, 1u, 256u, sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], 2ULL * p->rows * p->streams * p->width, OPS_R},
		{hp ? c->t[2] : c->t[0], 4ULL * p->rows * p->streams, hp ? OPS_R : OPS_SKIP},
		{c->t[1], 2ULL * p->rows * p->width, OPS_W});
}

static SparkStatus OpsKeyGate(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkGateParams *p = c->p;
	if (!p->rows || !p->width || !p->streams || p->streams > SPARK_HYPER_MAX_STREAMS)
		return OpsRefuse("stream_key_gate", "rows, width and 1..8 streams required");
	const uint64_t sw2 = 2ULL * p->streams * p->width;
	const OpsGrid g = {SPARK_OPS_STREAM_KEY_GATE, p->streams, p->rows, 1u, OpsThreads(p->width, 1024u), sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], p->rows * sw2, OPS_RW},
		{c->t[1], 2ULL * p->rows * (p->streams + 1u) * p->width, OPS_R}, {c->t[2], sw2, OPS_R}, {c->t[3], sw2, OPS_R});
}

static SparkStatus OpsBlockQdq(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkQdqParams *p = c->p;
	const uint32_t blk = SPARK_QDQ_BLOCK(p->format);
	if (!p->rows || !p->width || p->width % blk != 0u || p->format > SPARK_QDQ_FP4_POW2)
		return OpsRefuse("block_qdq", "invalid block_qdq format or width");
	if (p->input_stride < p->width || p->output_stride < p->width)
		return OpsRefuse("block_qdq", "block_qdq stride < width");
	const OpsGrid g = {SPARK_OPS_BLOCK_QDQ, (p->width / blk + 63u) / 64u, p->rows, 1u, 64u, sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], OpsRowsBytes(p->rows, p->input_stride, p->width, 2u), OPS_R},
		{c->t[1], OpsRowsBytes(p->rows, p->output_stride, p->width, 2u), OPS_W});
}

static uint32_t OpsKvCompOk(const SparkCompressParams *p, const SparkOpsSequences *sq, uint32_t exact2)
{
	if (!p->rows || !p->width || !p->sequences || p->sequences != sq->sequences)
		return 0u;
	if (exact2)
		return p->ratio == 2u && p->state_stride >= 2u * p->width;
	return (p->ratio == 1u || p->ratio == 2u) && (p->ratio == 1u || p->state_stride >= 2u * p->width);
}

static SparkStatus OpsKvSave(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkCompressParams *p = c->p;
	const SparkOpsSequences *sq = c->seq;
	const SparkTensor *rm = c->opt[0];
	if (!OpsKvCompOk(p, sq, 1u))
		return OpsRefuse("kv_compress_save", "invalid kv_compress_save geometry");
	SparkCompressParams lp = *p;
	lp.mapped = !!rm;
	lp.state_slots = OpsCapSlots(c->t[2], 4ULL * p->state_stride);
	const uint64_t rw4 = 4ULL * p->rows * p->width, r4 = 4ULL * p->rows;
	const uint32_t sk = rm ? OPS_SKIP : 0u;
	const OpsGrid g = {SPARK_OPS_KV_COMPRESS_SAVE, OpsVecGrid(p->width, 4u), p->sequences, 1u, 256u, sizeof(lp), &lp};
	return OPS_RUN(o, q, g, {c->t[0], rw4, OPS_R | sk}, {c->t[1], rw4, OPS_R | sk},
		{c->t[2], 4ULL * p->sequences * p->state_stride, OPS_RW}, {c->t[3], r4, OPS_R | sk},
		{sq->row_begin, 4ULL * (p->sequences + 1u), OPS_R}, {sq->state_index, 4ULL * p->sequences, OPS_R},
		OPS_OPT(rm, c->t[3], r4, OPS_R));
}

static SparkStatus OpsKvComp(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkCompressParams *p = c->p;
	const SparkOpsSequences *sq = c->seq;
	if (!OpsKvCompOk(p, sq, 0u))
		return OpsRefuse("kv_compress", "invalid kv_compress geometry");
	const uint64_t rw4 = 4ULL * p->rows * p->width;
	const uint32_t r2 = p->ratio == 2u, sk = r2 ? 0u : OPS_SKIP;
	SparkCompressParams lp = *p;
	lp.state_slots = r2 ? OpsCapSlots(c->t[2], 4ULL * p->state_stride) : 0u;
	const OpsGrid g = {SPARK_OPS_KV_COMPRESS, OpsVecGrid(p->width, 4u), p->rows, 1u, 256u, sizeof(lp), &lp};
	const SparkStatus st = OPS_RUN(o, q, g, {c->t[0], rw4, OPS_R}, {r2 ? c->t[1] : c->t[0], rw4, OPS_R | sk},
		{r2 ? c->t[2] : c->t[0], 4ULL * p->sequences * p->state_stride, OPS_R | sk}, {c->t[3], 4ULL * p->rows, OPS_R},
		{sq->row_begin, 4ULL * (p->sequences + 1u), OPS_R}, {sq->state_index, 4ULL * p->sequences, OPS_R},
		{c->t[4], 2ULL * p->rows * p->width, OPS_W});
	if (st != SPARK_STATUS_OK || !r2 || !p->commit)
		return st;
	SparkOpsCall sc = *c;
	sc.opt[0] = 0;
	return OpsKvSave(o, q, &sc);
}

static SparkStatus OpsCompPos(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkCompressParams *p = c->p;
	if (!p->rows || !p->ratio)
		return OpsRefuse("compressed_positions", "rows and ratio required");
	const uint64_t b = 4ULL * p->rows;
	const OpsGrid g = {SPARK_OPS_COMPRESSED_POSITIONS, (p->rows + 63u) / 64u, 1u, 1u, 64u, sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], b, OPS_R}, {c->t[1], b, OPS_W}, {c->t[2], b, OPS_W}, {c->t[3], b, OPS_W});
}

static SparkStatus OpsNgramOk(const char *op, const SparkNgramParams *p, const SparkOpsSequences *sq)
{
	if (!p->sequences || !p->orders || p->orders > SPARK_NGRAM_MAX_ORDERS)
		return OpsRefuse(op, "invalid ngram sequences or orders");
	if (!p->heads || p->history_stride < p->orders || !p->rows)
		return OpsRefuse(op, "invalid ngram heads, stride or rows");
	if (sq && (p->sequences != sq->sequences || p->commit != sq->commit))
		return OpsRefuse(op, "ngram sequence table mismatch");
	return SPARK_STATUS_OK;
}

static SparkStatus OpsNgramHash(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkNgramParams *p = c->p;
	const SparkStatus st = OpsNgramOk("ngram_hash", p, c->seq);
	if (st != SPARK_STATUS_OK)
		return st;
	const uint64_t cols = 1ULL * p->orders * p->heads, r4 = 4ULL * p->rows, hb = 4ULL * p->history_stride;
	SparkNgramParams lp = *p;
	lp.state_slots = OpsCapSlots(c->t[2], hb);
	const uint32_t mp = c->u[0];
	const OpsGrid g = {mp ? SPARK_OPS_NGRAM_HASH_MAPPED : SPARK_OPS_NGRAM_HASH,
		(p->rows + 63u) / 64u, 1u, 1u, 64u, sizeof(lp), &lp};
	return OPS_RUN(o, q, g, {c->t[0], r4, OPS_R}, {c->t[1], r4, OPS_R},
		{c->seq->row_begin, 4ULL * (p->sequences + 1u), OPS_R}, {c->seq->state_index, 4ULL * p->sequences, OPS_R},
		{c->t[2], p->sequences * hb, OPS_R}, {c->t[3], 8ULL * (p->orders + 1u), OPS_R}, {c->t[4], 8ULL * cols, OPS_R},
		{c->t[5], 8ULL * cols, OPS_R}, {c->t[6], 8ULL * p->rows * cols, OPS_W},
		{mp ? c->t[7] : c->t[0], 0u, (mp ? OPS_R : 0u) | OPS_SKIP});
}

static SparkStatus OpsNgramGather(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkNgramParams *p = c->p;
	const uint32_t block = c->u[0];
	const SparkStatus st = OpsNgramOk("ngram_gather_fp8", p, 0);
	if (st != SPARK_STATUS_OK)
		return st;
	if (!p->head_dimension || !p->table_rows || (block && p->head_dimension % SPARK_MXFP8_GROUP != 0u))
		return OpsRefuse("ngram_gather_fp8", "invalid head_dimension or table_rows");
	const uint64_t cols = 1ULL * p->orders * p->heads;
	const OpsGrid g = {block ? SPARK_OPS_NGRAM_GATHER_E8M0 : SPARK_OPS_NGRAM_GATHER_FP8,
		p->rows, (uint32_t)cols, 1u, OpsThreads(p->head_dimension, 256u), sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], 8ULL * p->rows * cols, OPS_R},
		{c->t[1], p->table_rows * p->head_dimension, OPS_R},
		{c->t[2], block ? p->table_rows * (p->head_dimension / SPARK_MXFP8_GROUP) : 4u, OPS_R},
		{c->t[3], 2ULL * p->rows * cols * p->head_dimension, OPS_W});
}

static SparkStatus OpsNgramHist(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkNgramParams *p = c->p;
	const SparkStatus st = OpsNgramOk("ngram_history", p, c->seq);
	if (st != SPARK_STATUS_OK)
		return st;
	const uint64_t r4 = 4ULL * p->rows, hb = 4ULL * p->history_stride;
	SparkNgramParams lp = *p;
	lp.mapped = !!c->opt[0];
	lp.state_slots = OpsCapSlots(c->t[1], hb);
	const uint32_t tm = c->u[0];
	const OpsGrid g = {tm ? SPARK_OPS_NGRAM_HISTORY_MAPPED : SPARK_OPS_NGRAM_HISTORY,
		(p->sequences + 63u) / 64u, 1u, 1u, 64u, sizeof(lp), &lp};
	return OPS_RUN(o, q, g, {c->t[0], r4, OPS_R | (c->opt[0] ? OPS_SKIP : 0u)},
		{c->seq->row_begin, 4ULL * (p->sequences + 1u), OPS_R}, {c->seq->state_index, 4ULL * p->sequences, OPS_R},
		{c->t[1], p->sequences * hb, OPS_RW}, OPS_OPT(c->opt[0], c->t[0], r4, OPS_R),
		{tm ? c->t[2] : c->t[0], 0u, (tm ? OPS_R : 0u) | OPS_SKIP});
}

static SparkStatus OpsLogprob(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkLogprobParams *p = c->p;
	if (!p->rows || !p->vocabulary || p->logit_stride < p->vocabulary)
		return OpsRefuse("logprob", "rows and vocabulary-covering logit_stride required");
	const OpsGrid g = {SPARK_OPS_LOGPROB, p->rows, 1u, 1u, 1024u, sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], OpsRowsBytes(p->rows, p->logit_stride, p->vocabulary, 4u), OPS_R},
		{c->t[1], 4ULL * p->rows, OPS_R}, {c->t[2], 16ULL * p->rows, OPS_W}, {c->t[3], 4ULL * p->rows, OPS_W});
}

static SparkStatus OpsSample(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkSampleParams *p = c->p;
	if (!p->rows || !p->vocabulary || !p->logit_rows || p->logit_stride < p->vocabulary)
		return OpsRefuse("sample", "rows, logit_rows and logit_stride required");
	const OpsGrid g = {SPARK_OPS_SAMPLE_ROWS, p->rows, 1u, 1u, SPARK_SAMPLE_THREADS, sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], OpsRowsBytes(p->logit_rows, p->logit_stride, p->vocabulary, 4u), OPS_R},
		{c->t[1], 1ULL * p->rows * sizeof(SparkSampleRow), OPS_R}, {c->t[2], 4ULL * p->rows, OPS_W},
		{c->t[3], 4ULL * p->rows, OPS_W},
		{c->t[4], 1ULL * p->rows * SPARK_SAMPLE_MAX_LOGPROBS * sizeof(SparkSampleLogprob), OPS_W});
}

static SparkStatus OpsStreamRead(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const uint32_t groups = c->u[0];
	if (!groups || c->t[0].bytes < 16u)
		return OpsRefuse("stream_read", "groups and >=16-byte words required");
	const SparkStreamParams p = {.words = c->t[0].bytes / 16u, groups};
	const OpsGrid g = {SPARK_OPS_STREAM_READ, groups, 1u, 1u, 1024u, sizeof(p), &p};
	return OPS_RUN(o, q, g, OPS_BND(c->t[0], OPS_R), {c->t[1], 4ULL * groups, OPS_W});
}

static SparkStatus OpsPolyNorm(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkPolyNormParams *p = c->p;
	const SparkTensor *ri = c->opt[0];
	if (!p->rows || !p->width || p->input_stride < 2u * p->width || p->output_stride < p->width)
		return OpsRefuse("poly_norm_mul", "invalid poly_norm_mul dimensions");
	if (!p->param_count || (!!p->indexed != !!ri) || !(p->clamp > 0.0f))
		return OpsRefuse("poly_norm_mul", "invalid poly_norm_mul count, index or clamp");
	if (!(p->epsilon > 0.0f) || (p->routed && !(p->bias_clamp > 0.0f)))
		return OpsRefuse("poly_norm_mul", "invalid poly_norm_mul epsilon or bias_clamp");
	const OpsGrid g = {SPARK_OPS_POLY_NORM_MUL, p->rows, 1u, 1u, 256u, sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], OpsRowsBytes(p->rows, p->input_stride, 2u * p->width, 2u), OPS_R},
		{c->t[1], 16ULL * p->param_count, OPS_R}, OPS_OPT(ri, c->t[1], 4ULL * p->rows, OPS_R),
		{c->t[2], OpsRowsBytes(p->rows, p->output_stride, p->width, 2u), OPS_W});
}

static SparkStatus OpsDiffGate(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkDifferentialGateParams *p = c->p;
	const uint32_t sigs = p->groups * p->signal, w = sigs * p->dimension;
	const uint32_t hw = p->groups * (p->signal + 1u) * p->dimension;
	if (!p->rows || !w)
		return OpsRefuse("differential_gate", "rows, groups, signal and dimension required");
	if (p->heads_stride < hw || p->lambda_stride < p->lambda_offset + sigs || p->gate_stride < w || p->output_stride < w)
		return OpsRefuse("differential_gate", "invalid differential_gate strides");
	const OpsGrid g = {SPARK_OPS_DIFFERENTIAL_GATE, OpsVecGrid(w, 8u), p->rows, 1u, 256u, sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], OpsRowsBytes(p->rows, p->heads_stride, hw, 2u), OPS_R},
		{c->t[1], OpsRowsBytes(p->rows, p->lambda_stride, p->lambda_offset + sigs, 2u), OPS_R},
		{c->t[2], OpsRowsBytes(p->rows, p->gate_stride, w, 2u), OPS_R},
		{c->t[3], OpsRowsBytes(p->rows, p->output_stride, w, 2u), OPS_W});
}

#endif
