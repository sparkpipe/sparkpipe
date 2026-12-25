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
	const uint32_t t16 = ((d->rows + 15u) / 16u) * ((d->n + 15u) / 16u);
	const bool wide = d->rows > 16u && t16 > d->sms && (d->n >= 16u || d->rows >= 1024u);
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
	if ( heads <= 8u || base_ctas * 8u <= (uint64_t)sms ) {
		return 0u;
	}
	if ( heads <= 12u || base_ctas * 4u <= (uint64_t)sms ||
		(base_ctas * 2u < (uint64_t)sms && base_ctas * 4u <= (uint64_t)sms * 2u) ) {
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
		return QwenSkl2_qwen_res_rms_fast(
			d->rows, 1u, 1u, 0u, 1u, d->s, d->h, d->p, d->w, d->out, d->eps);
	}
	return QwenSkl2_qwen_rms_fast(
		d->rows, 1u, 1u, 0u, 1u, d->s, d->h, 0, d->w, d->out, d->eps);
}

static inline uint32_t QwenGdnSpanFlags(uint32_t pos0, uint32_t cnt)
{
	const uint32_t rem = pos0 & 31u;
	const uint32_t gap = 32u - rem;
	const uint32_t lead = rem == 0u ? 0u : (gap < cnt ? gap : cnt);
	const uint32_t mid = (cnt - lead) & ~31u;
	uint32_t f = lead != 0u ? 1u : 0u;
	if ( cnt - lead - mid != 0u ) f |= 2u;
	if ( mid != 0u ) f |= 4u;
	return f;
}

static inline uint32_t QwenGdnEdgeFlags(const SparkStageRunnerStep *step)
{
	if ( step->positions == 0 ) return 4u;
	if ( !step->host_positions || !step->host_sequence_of_row || !step->rows ) return 7u;
	uint32_t flags = 0u;
	uint32_t r = 0u;
	while ( r < step->rows ) {
		uint32_t e = r + 1u;
		while ( e < step->rows && step->host_sequence_of_row[e] == step->host_sequence_of_row[r] ) {
			e++;
		}
		flags |= QwenGdnSpanFlags(step->host_positions[r], e - r);
		r = e;
	}
	return flags;
}

typedef struct QwenConv128Desc {
	uint16_t *win;
	const uint32_t *state_index;
	const uint32_t *seq_row_begin;
	const uint32_t *seq_row_count;
	const uint16_t *input_bf16;
	const uint16_t *weight;
	uint16_t *query_qk;
	uint16_t *key_qk;
	uint16_t *value;
	const uint32_t *seq_row_indices;
	uint32_t gdn_qk;
	uint32_t gdn_v;
	uint32_t input_stride;
	uint32_t sequences;
	uint32_t commit_inline;
	uint32_t pad;
} QwenConv128Desc;

static inline SparkGpuError QwenConv128Run(
	const QwenConv128Desc *d, uint32_t ct, SparkGpuStream stream)
{
	const SparkGpuArg ga[1] = { SparkGpuArgBuf(d, 104u, 8u) };
	return QwenSkl2LaunchArgs(QWENSKL2_qwen_gdn_conv_128,
		d->sequences, ct, 1u, 256u, 1u, 0u, stream, ga, 1u);
}

typedef struct QwenEdgeDesc {
	uint8_t *state_pool;
	const uint32_t *state_index;
	const uint32_t *seq_row_begin;
	const uint32_t *seq_row_count;
	const uint32_t *positions;
	const uint16_t *query_qk;
	const uint16_t *key_qk;
	const uint16_t *value_bf16;
	const uint16_t *ba_bf16;
	const float *a_log;
	const float *dt_bias;
	uint16_t *output_bf16;
	const uint32_t *seq_row_indices;
	uint32_t slot_bytes;
	uint32_t qk_heads;
	uint32_t heads;
	uint32_t sequences;
	uint32_t commit;
	uint32_t pre_edge;
} QwenEdgeDesc;

static inline SparkGpuError QwenGdnChunkRun(
	const QwenEdgeDesc *d, uint32_t tier, SparkGpuStream stream)
{
	static const uint32_t kIds[4] = {
		QWENSKL2_qwen_gdn_scalar_chunk_128_128_16_pdl,
		QWENSKL2_qwen_gdn_scalar_chunk_128_128_32_pdl,
		QWENSKL2_qwen_gdn_scalar_chunk_128_128_64_pdl,
		QWENSKL2_qwen_gdn_scalar_chunk_128_128_128_pdl
	};
	static const uint32_t kGz[4] = { 8u, 4u, 2u, 1u };
	static const uint32_t kSm[4] = { 48128u, 48128u, 70656u, 62464u };
	const SparkGpuArg ga[18] = {
		SparkGpuArgP(d->state_pool), SparkGpuArgU32(d->slot_bytes),
		SparkGpuArgP(d->state_index), SparkGpuArgP(d->seq_row_begin),
		SparkGpuArgP(d->seq_row_count), SparkGpuArgP(d->positions),
		SparkGpuArgP(d->query_qk), SparkGpuArgP(d->key_qk),
		SparkGpuArgP(d->value_bf16), SparkGpuArgP(d->ba_bf16),
		SparkGpuArgP(d->a_log), SparkGpuArgP(d->dt_bias),
		SparkGpuArgP(d->output_bf16), SparkGpuArgU32(d->qk_heads),
		SparkGpuArgU32(d->heads), SparkGpuArgU32(d->sequences),
		SparkGpuArgU32(d->commit), SparkGpuArgP(d->seq_row_indices)
	};
	const uint32_t t = tier < 4u ? tier : 3u;
	return QwenSkl2LaunchArgs(kIds[t], d->sequences, d->heads, kGz[t], 256u, 1u, kSm[t], stream, ga, 18u);
}

static inline SparkGpuError QwenEdgeRun(
	const QwenEdgeDesc *d, uint32_t pre_edge, SparkGpuStream stream)
{
	QwenEdgeDesc ed = *d;
	ed.pre_edge = pre_edge;
	const SparkGpuArg ga[1] = { SparkGpuArgBuf(&ed, 128u, 8u) };
	return QwenSkl2LaunchArgs(QWENSKL2_qwen_edge_fast,
		ed.sequences, ed.heads, 8u, 128u, 1u, 0u, stream, ga, 1u);
}

typedef struct QwenHeadNormDesc {
	const uint16_t *in;
	const uint16_t *gate;
	const uint16_t *w;
	uint16_t *out;
	uint32_t rows;
	uint32_t heads;
	uint32_t g_stride;
	uint32_t g_off;
} QwenHeadNormDesc;

static inline SparkGpuError QwenHeadNormRun(
	const QwenHeadNormDesc *d, bool sig, SparkGpuStream stream)
{
	if ( !sig ) {
		const SparkGpuArg ga[1] = { SparkGpuArgBuf(d, 48u, 8u) };
		const bool w1 = d->rows <= 4u;
		const uint32_t kid = w1 ? (uint32_t)QWENSKL2_qwen_head_norm_w1
			: (uint32_t)QWENSKL2_qwen_head_norm_w8;
		const uint32_t gx = w1 ? d->heads : ((d->heads + 7u) >> 3u);
		const uint32_t bx = w1 ? 32u : 256u;
		return QwenSkl2LaunchArgs(kid, gx, d->rows, 1u, bx, 1u, 0u, stream, ga, 1u);
	}
	const SparkGpuArg ga[8] = {
		SparkGpuArgP(d->in), SparkGpuArgP(d->gate), SparkGpuArgP(d->w),
		SparkGpuArgP(d->out), SparkGpuArgU32(d->rows), SparkGpuArgU32(d->heads),
		SparkGpuArgU32(d->g_stride), SparkGpuArgU32(d->g_off)
	};
	return QwenSkl2LaunchArgs(QWENSKL2_head_rmsnorm_sigmoid_gate_pdl_exact_128_bf16,
		(d->heads + 7u) >> 3u, d->rows, 1u, 256u, 1u, 0u, stream, ga, 8u);
}

static inline SparkGpuError QwenSwigluRun(
	const uint16_t *gate_up, uint16_t *dst, uint32_t rows, uint32_t dim, SparkGpuStream stream)
{
	if ( rows <= 4u && (dim & 7u) == 0u ) {
		const uint32_t vecs = dim >> 3u;
		return QwenSkl2_qwen_swiglu_fast((vecs + 63u) >> 6u, rows, 1u, 0u, 1u, stream, gate_up, dst, rows, dim);
	}
	return QwenSkl2_swiglu_pdl_exact_bf16x8(rows, 1u, 1u, 0u, 1u, stream, gate_up, dst, dim);
}

typedef struct QwenFp8SwigluDesc {
	const uint8_t *weight;
	const void *scale;
	const uint16_t *act;
	uint16_t *out_inter;
	uint32_t rows;
	uint32_t k_dim;
	uint32_t ffn_rows;
	uint32_t pad[3];
} QwenFp8SwigluDesc;

static inline bool QwenFp8SwigluRun(const QwenFp8SwigluDesc *d, SparkGpuStream stream)
{
	if ( d->rows <= 4u || (d->k_dim & 127u) != 0u || (d->ffn_rows & 1u) != 0u )
		return false;
	if ( d->scale == 0 || (((uintptr_t)d->weight | (uintptr_t)d->act) & 15u) != 0u )
		return false;
	if ( ((uintptr_t)d->scale & 3u) != 0u )
		return false;
	LmWeightPrefetchNote(stream, d->weight, (uint64_t)2u * d->ffn_rows * d->k_dim);
	const SparkGpuArg ga[1] = { SparkGpuArgBuf(d, 56u, 8u) };
	return QwenSkl2LaunchArgs(QWENSKL2_qwen_fp8_gu_mma,
		(d->rows + 31u) >> 5u, (d->ffn_rows + 63u) >> 6u, 1u, 256u, 1u, 49152u, stream, ga, 1u) == SPARK_GPU_SUCCESS;
}

static inline bool QwenNvfpGuRun(const QwenFp8SwigluDesc *in, SparkGpuStream stream)
{
	if ( in->rows < 16u || (in->k_dim & 63u) != 0u || (in->ffn_rows & 1u) != 0u )
		return false;
	if ( in->scale == 0 || (((uintptr_t)in->weight | (uintptr_t)in->act) & 15u) != 0u )
		return false;
	if ( (((uintptr_t)in->scale | (uintptr_t)in->out_inter) & 3u) != 0u )
		return false;
	const uint64_t w_off = (uint64_t)in->ffn_rows * (in->k_dim >> 1u);
	const uint8_t *sc = (const uint8_t *)in->scale + sizeof(float);
	const uint64_t s_off = (uint64_t)in->ffn_rows * (in->k_dim >> 4u);
	LmWeightPrefetchNote(stream, in->weight, w_off * 2u);
	struct {
		const void *w1;
		const void *w3;
		const void *sc1;
		const void *sc3;
		const void *gs1;
		const void *gs3;
		const void *act;
		const void *wt;
		const void *gro;
		const void *rsrc;
		void *out;
		uint32_t rows;
		uint32_t k_dim;
		uint32_t n_dim;
		uint32_t slots;
		uint32_t mode;
		float limit;
	} d = {
		in->weight, in->weight + w_off, sc, sc + s_off, in->scale, in->scale,
		in->act, 0, 0, 0, in->out_inter, in->rows, in->k_dim, in->ffn_rows,
		1u, 3u, 0.0f
	};
	const SparkGpuArg ga[1] = { SparkGpuArgBuf(&d, 112u, 8u) };
	return QwenSkl2LaunchArgs(QWENSKL2_dense_gu_nvfp,
		(in->ffn_rows + 63u) >> 6u, (in->rows + 63u) >> 6u, 1u, 256u, 1u, 0u, stream, ga, 1u)
		== SPARK_GPU_SUCCESS;
}

static inline bool QwenQuantGuRun(
	const QwenFp8SwigluDesc *d, bool is_nvfp, bool is_fp8, SparkGpuStream stream)
{
	if ( is_nvfp )
		return QwenNvfpGuRun(d, stream);
	if ( is_fp8 )
		return QwenFp8SwigluRun(d, stream);
	return false;
}

typedef struct QwenQuantSwigluDesc {
	const uint8_t *weight;
	const void *scale_data;
	const float *scale_global;
	const uint16_t *act;
	uint16_t *out;
	uint32_t k_dim;
	uint32_t ffn_rows;
} QwenQuantSwigluDesc;

static inline bool QwenQuantSwigluRun(
	const QwenQuantSwigluDesc *in, bool fp8, SparkGpuStream stream)
{
	const uint32_t align = fp8 ? 127u : 31u;
	if ( in->weight == 0 || in->scale_data == 0 || in->act == 0 )
		return false;
	if ( in->out == 0 || (in->k_dim & align) != 0u || in->ffn_rows == 0u )
		return false;
	if ( (((uintptr_t)in->weight | (uintptr_t)in->act) & 15u) != 0u )
		return false;
	if ( ((uintptr_t)in->scale_data & 3u) != 0u )
		return false;
	LmWeightPrefetchNote(stream, in->weight, (uint64_t)in->ffn_rows * in->k_dim * (fp8 ? 2u : 1u));
	const QwenQuantSwigluDesc d = {
		in->weight, fp8 ? in->scale_data : (const uint8_t *)in->scale_data + sizeof(float),
		fp8 ? 0 : (const float *)in->scale_data, in->act, in->out, in->k_dim, in->ffn_rows
	};
	const SparkGpuArg ga[1] = { SparkGpuArgBuf(&d, 48u, 8u) };
	const uint32_t kid = fp8 ? (uint32_t)LINEARSKL2_std_linear_swiglu_fp8
		: (uint32_t)LINEARSKL2_std_linear_swiglu_nvfp;
	return LinearSkl2LaunchArgs(kid, (in->ffn_rows + 7u) >> 3u, 1u, 1u, 256u, 1u, 0u, stream, ga, 1u) == SPARK_GPU_SUCCESS;
}

typedef struct QwenPrepW1Desc {
	const uint16_t *gathered;
	const float *q_norm;
	const float *k_norm;
	const uint32_t *positions;
	const uint32_t *store_pos;
	const uint32_t *seq_of_row;
	uint16_t *attn_query;
	uint32_t rows;
	uint32_t attn_rows;
	uint32_t heads;
	uint32_t kvh;
	uint32_t flags;
	uint32_t pad;
} QwenPrepW1Desc;

static inline SparkGpuError QwenPrepW1Run(
	const void *kv_view, const QwenPrepW1Desc *d, SparkGpuStream stream)
{
	const SparkGpuArg ga[2] = { SparkGpuArgBuf(kv_view, 56u, 8u), SparkGpuArgBuf(d, 80u, 8u) };
	return QwenSkl2LaunchArgs(QWENSKL2_qwen_prep_w1,
		d->heads + 2u * d->kvh, d->rows, 1u, 32u, 1u, 0u, stream, ga, 2u);
}

typedef struct QwenRedW1Desc {
	const float *partials;
	const uint16_t *attn_local;
	const uint32_t *seq_of_row;
	const uint32_t *ctx_len;
	const uint32_t *row_pos;
	uint16_t *merged_out;
	uint32_t rows;
	uint32_t heads;
	uint32_t qkv_v;
	uint32_t splits;
} QwenRedW1Desc;

static inline SparkGpuError QwenRedW1Run(const QwenRedW1Desc *d, SparkGpuStream stream)
{
	const SparkGpuArg ga[1] = { SparkGpuArgBuf(d, 64u, 8u) };
	return QwenSkl2LaunchArgs(QWENSKL2_qwen_red_w1,
		d->heads, d->rows, 1u, 32u, 1u, 0u, stream, ga, 1u);
}

typedef struct QwenKvSkDesc {
	const uint16_t *query_bf16;
	const uint16_t *attn_local;
	const uint32_t *seq_of_row;
	const uint32_t *ctx_len;
	const uint32_t *row_pos;
	float *partials;
	uint16_t *merged_out;
	float qk_scale;
	uint32_t heads;
	uint32_t kvh;
	uint32_t qkv_v;
	uint32_t splits;
	uint32_t pad;
} QwenKvSkDesc;

static inline SparkGpuError QwenKvSkRun(
	const void *kv_view, const QwenKvSkDesc *d, uint32_t gi, SparkGpuStream stream)
{
	const uint32_t kid = gi == 0u
		? (uint32_t)QWENSKL2_qwen_kv_sk_quad : (uint32_t)QWENSKL2_qwen_kv_sk_hex;
	const uint32_t blk = gi == 0u ? 128u : 192u;
	const SparkGpuArg ga[2] = { SparkGpuArgBuf(kv_view, 56u, 8u), SparkGpuArgBuf(d, 80u, 8u) };
	return QwenSkl2LaunchArgs(kid, d->kvh, d->splits, 1u, blk, 1u, 0u, stream, ga, 2u);
}

#endif
