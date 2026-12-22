#ifndef QWEN38_HYBRID_PERF_HELPERS_H
#define QWEN38_HYBRID_PERF_HELPERS_H

typedef struct QwenMmaDesc {
	const uint16_t *w;
	const uint16_t *src;
	uint16_t *dst;
	uint32_t rows;
	uint32_t k;
	uint32_t n;
	uint32_t sms;
	SparkGpuStream s;
} QwenMmaDesc;

static inline uint32_t QwenBf16MmaIdx(uint32_t rows, uint32_t nt, uint32_t sms)
{
	uint32_t idx = rows <= 16u ? 0u : (rows <= 32u ? 1u : (rows <= 96u ? 2u : 3u));
	while ( idx > 1u ) {
		const uint32_t tm = 16u << idx;
		if ( (uint64_t)((rows + tm - 1u) / tm) * nt >= (uint64_t)sms ) {
			break;
		}
		idx--;
	}
	return idx;
}

static inline int32_t QwenBf16SmallN(const QwenMmaDesc *d, const SparkGpuArg *a)
{
	const bool wide = d->rows > 16u && (d->n >= 16u || d->rows >= 1024u);
	const uint32_t tm = wide ? 32u : 16u;
	const uint32_t kid = wide ? (uint32_t)QWENSKL2_qwen_bf16_smalln_mma_wide_32
		: (uint32_t)QWENSKL2_qwen_bf16_smalln_mma_16;
	const uint32_t gx = ((d->rows + tm - 1u) / tm) * ((d->n + 15u) / 16u);
	return QwenSkl2LaunchArgs(kid, gx, 1u, 1u, 128u, 1u, wide ? 49152u : 0u, d->s, a, 6u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t QwenBf16MmaRun(const QwenMmaDesc *d)
{
	const SparkGpuArg a[6] = {
		SparkGpuArgP(d->w), SparkGpuArgP(d->src), SparkGpuArgP(d->dst),
		SparkGpuArgU32(d->rows), SparkGpuArgU32(d->k), SparkGpuArgU32(d->n)
	};
	LmWeightPrefetchNote(d->s, d->w, (uint64_t)d->n * d->k * sizeof(uint16_t));
	if ( (d->n < 512u || (d->rows <= 32u && d->n < 1280u)) && (d->k % 256u) == 0u ) {
		return QwenBf16SmallN(d, a);
	}
	if ( d->n < 512u ) {
		return LM_LAUNCH_ERR_SHAPE;
	}
	const uint64_t t128 = ((uint64_t)(d->rows + 127u) / 128u) * ((d->n + 127u) / 128u);
	if ( d->rows > 96u && t128 >= 24u && t128 * 2u >= (uint64_t)d->sms ) {
		return LinearSkl2LaunchArgs(LINEARSKL2_std_gemm_bf16_128x128, (uint32_t)t128,
			1u, 1u, 256u, 1u, 98304u, d->s, a, 6u) == SPARK_GPU_SUCCESS
			? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	static const uint32_t kIds[4] = {
		QWENSKL2_qwen_bf16_dense_mma_16x64, QWENSKL2_qwen_bf16_dense_mma_32x64,
		QWENSKL2_qwen_bf16_dense_mma_64x64, QWENSKL2_qwen_bf16_dense_mma_128x64
	};
	const uint32_t nt = (d->n + 63u) / 64u;
	const uint32_t idx = QwenBf16MmaIdx(d->rows, nt, d->sms);
	const uint32_t tm = 16u << idx;
	const uint32_t bx = idx == 0u ? 128u : 256u;
	return QwenSkl2LaunchArgs(kIds[idx], ((d->rows + tm - 1u) / tm) * nt, 1u, 1u,
		bx, 1u, 0u, d->s, a, 6u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline uint32_t QwenGdnChunkTier(uint32_t seqs, uint32_t heads, uint32_t mps)
{
	const uint32_t sms = mps != 0u ? mps : 48u;
	const uint64_t base_ctas = (uint64_t)seqs * heads;
	if ( heads <= 8u || base_ctas * 4u <= (uint64_t)sms ) {
		return 0u;
	}
	if ( heads <= 12u || base_ctas * 2u <= (uint64_t)sms ) {
		return 1u;
	}
	if ( heads <= 24u || base_ctas < (uint64_t)sms ) {
		return 2u;
	}
	return 3u;
}

typedef struct QwenRmsDesc {
	uint16_t *h;
	const uint16_t *p;
	const float *w;
	uint16_t *out;
	uint32_t rows;
	float eps;
	bool add;
	SparkGpuStream s;
} QwenRmsDesc;

static inline SparkGpuError QwenRms2560Call(const QwenRmsDesc *d)
{
	if ( d->add ) {
		return QwenSkl2_fused_rmsnorm_2560_exact(
			d->rows, 1u, 1u, 0u, 1u, d->s, d->h, d->p, d->w, d->out, d->eps);
	}
	return QwenSkl2_rmsnorm_2560_exact(
		d->rows, 1u, 1u, 0u, 1u, d->s, d->h, 0, d->w, d->out, d->eps);
}

#endif
