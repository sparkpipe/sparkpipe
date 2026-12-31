#pragma once

static inline SparkStatus CudaStageUploadRope(
	float *dev_turns, const float *host_turns, uint32_t bytes, uint32_t *uploaded)
{
	if ( SparkGpuMemcpy(dev_turns, host_turns, bytes, SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	*uploaded = 1u;
	return SPARK_STATUS_OK;
}

static inline uint32_t CudaStageReportExtra(
	const CudaStageState *st, CudaStageReportField *out, const CudaStageReportField *extra, uint32_t extra_n)
{
	CudaStageReportField report[CUDA_STAGE_MAX_REPORT] = {
		{ "arena_bytes", st->arena_bytes }, { "slots", st->slots }, { "rows", st->max_rows }
	};
	for ( uint32_t i = 0u; i < extra_n && 3u + i < CUDA_STAGE_MAX_REPORT; ++i )
		report[3u + i] = extra[i];
	return CudaStageReportOutN(out, report, 3u + extra_n);
}

static inline uint32_t CudaStageReportPair(
	const CudaStageState *st, CudaStageReportField *out, CudaStageReportField f0, CudaStageReportField f1)
{
	const CudaStageReportField extra[2] = { f0, f1 };
	return CudaStageReportExtra(st, out, extra, 2u);
}

static inline uint32_t CudaStageReportTriple(
	const CudaStageState *st, CudaStageReportField *out,
	CudaStageReportField f0, CudaStageReportField f1, CudaStageReportField f2)
{
	const CudaStageReportField extra[3] = { f0, f1, f2 };
	return CudaStageReportExtra(st, out, extra, 3u);
}

static inline SparkStatus CudaStageTreeHead(
	const char *tag, const SparkNamedPack *pack, uint32_t tp_degree,
	uint64_t vocab_hidden, SparkStageRunnerModelGeometry *g)
{
	g->tree_verify = 1u;
	g->head_prenormed = 1u;
	g->logit_softcap = 0.0f;
	g->logit_scale = 1.0f;
	return CudaStageHeadCheckC(
		tag, pack, tp_degree, (uint32_t)(vocab_hidden >> 32u), (uint32_t)vocab_hidden, g, false, true, true);
}

static inline SparkStatus CudaStageStepInit(
	const CudaStageState *base, const SparkStageRunnerStep *step, CudaStageFrame *f, void *queue, uint32_t flags)
{
	const SparkStatus st = CudaStageCheckTreeBeginC(step, (flags & CUDA_STEP_RECURRENT) != 0u, 0);
	if ( st != SPARK_STATUS_OK )
		return st;
	const bool bad_r = step->rows == 0u || step->rows > base->max_rows;
	const bool zseq = (flags & CUDA_STEP_ALLOW_ZERO_SEQ) == 0u && step->sequences == 0u;
	const bool bad_s = zseq || step->sequences > base->slots;
	if ( bad_r || bad_s )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	f->step = step;
	f->stream = (SparkGpuStream)queue;
	return SPARK_STATUS_OK;
}

typedef struct CudaStagePlainTensor
{
	const char *suffix;
	uint64_t bytes;
	const void **dst;
} CudaStagePlainTensor;

static inline void CudaStageAddPlain3(
	CudaStageTensors *t, const char *pfx, const char *dtype, const CudaStagePlainTensor items[3])
{
	for ( uint32_t i = 0u; i < 3u; ++i )
		CudaStageTensorsAddScaled(t, pfx, items[i].suffix, dtype, items[i].bytes, items[i].dst, 0u);
}

typedef struct CudaStageMoePackSpec
{
	const char *tag;
	uint32_t tp_degree, tp_rank, hidden, layers, dense_layers, vocab, dense_inter;
	uint32_t heads, experts, top_k, moe_inter, is_fp8;
	uint32_t *local_heads, *local_experts, *expert_first, *dense_rows;
} CudaStageMoePackSpec;

static inline SparkStatus CudaStageExpectMoePack(
	const SparkNamedPack *pack, const CudaStageMoePackSpec *m,
	const CudaStagePackCheck *extra, uint32_t extra_n)
{
	const uint32_t tp = m->tp_degree;
	const bool bad_a = tp == 0u || (m->heads % tp) != 0u || (m->experts % tp) != 0u;
	const bool bad_b = tp == 0u || (m->dense_inter % tp) != 0u || (m->vocab % tp) != 0u;
	if ( bad_a || bad_b || extra_n > 4u )
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	const uint32_t le = m->experts / tp;
	const uint32_t ef = m->tp_rank * le;
	const uint32_t dr = m->dense_inter / tp;
	CudaStagePackCheck checks[17] = {
		{ "tp_degree", tp }, { "tp_rank", m->tp_rank }, { "hidden", m->hidden }, { "layers", m->layers },
		{ "dense_layers", m->dense_layers }, { "vocab_rows", m->vocab / tp }, { "dense_rows", dr },
		{ "experts", m->experts }, { "local_experts", le }, { "expert_first", ef }, { "top_k", m->top_k },
		{ "moe_intermediate", m->moe_inter }, { "is_fp8", m->is_fp8 }
	};
	for ( uint32_t i = 0u; i < extra_n; ++i )
		checks[13u + i] = extra[i];
	const SparkStatus st = CudaStagePackExpectN(m->tag, pack, checks, 13u + extra_n);
	if ( st != SPARK_STATUS_OK )
		return st;
	*m->local_heads = m->heads / tp;
	*m->local_experts = le;
	*m->expert_first = ef;
	*m->dense_rows = dr;
	return SPARK_STATUS_OK;
}

typedef SparkGpuError (*CudaStageRmsPdlFn)(
	uint32_t, uint32_t, uint32_t, size_t, uint32_t, SparkGpuStream,
	const void *, const void *, const void *, uint32_t, uint32_t, float);

typedef struct CudaStageStepNorm
{
	CudaStageRmsPdlFn fn;
	const void *weight;
	void *out;
	uint32_t hidden;
	float eps;
	uint32_t check_launch;
} CudaStageStepNorm;

static inline SparkStatus CudaStageStepBeginNorm(
	const CudaStageState *base, const SparkStageRunnerStep *step, void *frame_void, void *queue,
	const CudaStageStepNorm *n)
{
	CudaStageFrame *f = (CudaStageFrame *)frame_void;
	const SparkStatus st = CudaStageStepInit(base, step, f, queue, 0u);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( n->fn(step->rows, 1u, 1u, 0u, 1u, f->stream, step->hidden_bf16, n->weight, n->out,
			n->hidden, n->hidden, n->eps) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return n->check_launch != 0u ? CudaStageLaunched() : SPARK_STATUS_OK;
}
