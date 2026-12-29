#pragma once

typedef struct QwenMmaDesc
{
	const uint16_t *w, *src;
	uint16_t *dst;
	uint32_t rows, k, n, sms;
	SparkGpuStream s;
} QwenMmaDesc;

static inline int32_t QwenBf16SmallN(const QwenMmaDesc *d, const SparkGpuArg *a)
{
	uint32_t t16 = ((d->rows + 15u) / 16u) * ((d->n + 15u) / 16u);
	bool wide = d->rows > 16u && t16 > d->sms && (d->n >= 16u || d->rows >= 1024u);
	uint32_t tm = wide ? 32u : 16u, gx = ((d->rows + tm - 1u) / tm) * ((d->n + 15u) / 16u),
		kid = wide ? QWENSKL2_qwen_bf16_smalln_mma_wide_32 : QWENSKL2_qwen_bf16_smalln_mma_16;
	return QwenSkl2LaunchArgs(kid, gx, 1u, 1u, 128u, 1u, wide ? 49152u : 0u, d->s, a, 6u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t QwenBf16MmaRun(const QwenMmaDesc *d)
{
	SparkGpuArg a[6] = { SGP(d->w), SGP(d->src), SGP(d->dst), SGU(d->rows), SGU(d->k), SGU(d->n) };
	LmWeightPrefetchNote(d->s, d->w, (uint64_t)d->n * d->k * 2u);
	if ( (d->n < 512u || (d->rows <= 32u && d->n < 1280u)) && (d->k % 256u) == 0u ) return QwenBf16SmallN(d, a);
	if ( d->n < 512u ) return LM_LAUNCH_ERR_SHAPE;
	uint64_t t128 = ((uint64_t)(d->rows + 127u) / 128u) * ((d->n + 127u) / 128u);
	if ( d->rows > 96u && t128 >= 24u && t128 * 2u >= (uint64_t)d->sms )
	{
		return LinearSkl2LaunchArgs(LINEARSKL2_std_gemm_bf16_128x128, (uint32_t)t128, 1u, 1u, 256u, 1u, 98304u, d->s, a, 6u)
			== SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
	static const uint32_t kIds[4] = {
		QWENSKL2_qwen_bf16_dense_mma_16x64, QWENSKL2_qwen_bf16_dense_mma_32x64,
		QWENSKL2_qwen_bf16_dense_mma_64x64, QWENSKL2_qwen_bf16_dense_mma_128x64
	};
	uint32_t nt = (d->n + 63u) / 64u, idx = d->rows <= 16u ? 0u : (d->rows <= 32u ? 1u : (d->rows <= 96u ? 2u : 3u));
	while ( idx > 1u && (uint64_t)((d->rows + (16u << idx) - 1u) / (16u << idx)) * nt < (uint64_t)d->sms ) --idx;
	uint32_t tm = 16u << idx;
	return QwenSkl2LaunchArgs(kIds[idx], SLA1(((d->rows + tm - 1u) / tm) * nt, idx == 0u ? 128u : 256u, d->s, a, 6u))
		== SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline uint32_t QwenGdnEdgeFlags(const SparkStageRunnerStep *step)
{
	if ( !step->positions ) return 4u;
	if ( !step->host_positions || !step->host_sequence_of_row || !step->rows ) return 7u;
	uint32_t flags = 0u, r = 0u;
	while ( r < step->rows )
	{
		uint32_t e = r + 1u;
		while ( e < step->rows && step->host_sequence_of_row[e] == step->host_sequence_of_row[r] ) ++e;
		uint32_t rem = step->host_positions[r] & 31u, cnt = e - r, gap = 32u - rem;
		uint32_t lead = gap < cnt ? gap : cnt;
		if ( !rem ) lead = 0u;
		uint32_t mid = (cnt - lead) & ~31u;
		flags |= (uint32_t)(lead != 0u) | ((uint32_t)(cnt - lead - mid != 0u) << 1u) | ((uint32_t)(mid != 0u) << 2u);
		r = e;
	}
	return flags;
}

typedef struct QwenConv128Desc
{
	uint16_t *win;
	const uint32_t *state_index, *seq_row_begin, *seq_row_count;
	const uint16_t *input_bf16, *weight;
	uint16_t *query_qk, *key_qk, *value;
	const uint32_t *seq_row_indices;
	uint32_t gdn_qk, gdn_v, input_stride, sequences, commit_inline, pad;
} QwenConv128Desc;

static inline SparkGpuError QwenConv128Run(
	const QwenConv128Desc *d, uint32_t rows, uint32_t ch, SparkGpuStream st)
{
	uint32_t ct = (ch + LM_CAUSAL_CONV_TILE_CHANNELS - 1u) / LM_CAUSAL_CONV_TILE_CHANNELS;
	if ( rows <= 128u )
	{
		SparkGpuArg ga[1] = { SGB(d, 104u, 8u) };
		return QwenSkl2LaunchArgs(QWENSKL2_qwen_gdn_conv_128, SLA2(d->sequences, ct, 256u, st, ga, 1u));
	}
	uint32_t rt = (rows + LM_CAUSAL_CONV_TILE_ROWS - 1u) / LM_CAUSAL_CONV_TILE_ROWS;
	SparkGpuError e = QwenSkl2_qwen_gdn_conv_prefill_2d_4_128_pdl(d->sequences, ct, rt, 0u, 1u, st, d->win,
		d->state_index, d->seq_row_begin, d->seq_row_count, d->input_bf16, d->weight, d->query_qk, d->key_qk,
		d->value, d->gdn_qk, d->gdn_v, d->input_stride, d->sequences, 0u, d->seq_row_indices);
	if ( e != SPARK_GPU_SUCCESS ) return e;
	return QwenSkl2_qwen_gdn_conv_window_commit_4_pdl(S2D(d->sequences, (ch + 255u) / 256u, st), d->win,
		d->state_index, d->seq_row_begin, d->seq_row_count, d->input_bf16, ch, d->input_stride,
		d->sequences, d->seq_row_indices);
}

typedef struct QwenEdgeDesc
{
	uint8_t *state_pool;
	const uint32_t *state_index, *seq_row_begin, *seq_row_count, *positions;
	const uint16_t *query_qk, *key_qk, *value_bf16, *ba_bf16;
	const float *a_log, *dt_bias;
	uint16_t *output_bf16;
	const uint32_t *seq_row_indices;
	uint32_t slot_bytes, qk_heads, heads, sequences, commit, pre_edge;
} QwenEdgeDesc;

static inline SparkGpuError QwenGdnChunkRun(const QwenEdgeDesc *d, uint32_t tier, SparkGpuStream st)
{
	static const uint32_t kIds[4] = {
		QWENSKL2_qwen_gdn_scalar_chunk_128_128_16_pdl, QWENSKL2_qwen_gdn_scalar_chunk_128_128_32_pdl,
		QWENSKL2_qwen_gdn_scalar_chunk_128_128_64_pdl, QWENSKL2_qwen_gdn_scalar_chunk_128_128_128_pdl
	};
	static const uint32_t kSm[4] = { 48128u, 48128u, 70656u, 62464u };
	SparkGpuArg ga[18] = {
		SGP(d->state_pool), SGU(d->slot_bytes), SGP(d->state_index), SGP(d->seq_row_begin),
		SGP(d->seq_row_count), SGP(d->positions), SGP(d->query_qk), SGP(d->key_qk),
		SGP(d->value_bf16), SGP(d->ba_bf16), SGP(d->a_log), SGP(d->dt_bias),
		SGP(d->output_bf16), SGU(d->qk_heads), SGU(d->heads), SGU(d->sequences),
		SGU(d->commit), SGP(d->seq_row_indices)
	};
	uint32_t t = tier < 4u ? tier : 3u;
	return QwenSkl2LaunchArgs(kIds[t], d->sequences, d->heads, 8u >> t, 256u, 1u, kSm[t], st, ga, 18u);
}

static inline SparkGpuError QwenEdgeRun(const QwenEdgeDesc *d, uint32_t pre_edge, SparkGpuStream st)
{
	QwenEdgeDesc ed = *d;
	ed.pre_edge = pre_edge;
	SparkGpuArg ga[1] = { SGB(&ed, 128u, 8u) };
	return QwenSkl2LaunchArgs(QWENSKL2_qwen_edge_fast, ed.sequences, ed.heads, 8u, 128u, 1u, 0u, st, ga, 1u);
}

typedef struct QwenHeadNormDesc
{
	const uint16_t *in, *gate, *w;
	uint16_t *out;
	uint32_t rows, heads, g_stride, g_off;
} QwenHeadNormDesc;

static inline SparkGpuError QwenHeadNormRun(const QwenHeadNormDesc *d, bool sig, SparkGpuStream st)
{
	if ( !sig )
	{
		SparkGpuArg ga[1] = { SGB(d, 48u, 8u) };
		bool w1 = d->rows <= 4u;
		uint32_t kid = w1 ? QWENSKL2_qwen_head_norm_w1 : QWENSKL2_qwen_head_norm_w8;
		return QwenSkl2LaunchArgs(kid, SLA2(w1 ? d->heads : ((d->heads + 7u) >> 3u), d->rows, w1 ? 32u : 256u, st, ga, 1u));
	}
	SparkGpuArg ga[8] = {
		SGP(d->in), SGP(d->gate), SGP(d->w), SGP(d->out), SGU(d->rows), SGU(d->heads), SGU(d->g_stride), SGU(d->g_off)
	};
	return QwenSkl2LaunchArgs(QWENSKL2_head_rmsnorm_sigmoid_gate_pdl_exact_128_bf16, SLA2((d->heads + 7u) >> 3u, d->rows,
		256u, st, ga, 8u));
}

static inline bool QwenFp8SwigluRun(const StageFp8GuMmaBlob *d, SparkGpuStream st)
{
	if ( d->rows <= 4u || (d->k_dim & 127u) != 0u || (d->ffn_rows & 1u) != 0u || !d->scale ) return false;
	if ( (((uintptr_t)d->weight | (uintptr_t)d->act) & 15u) != 0u || ((uintptr_t)d->scale & 3u) != 0u ) return false;
	LmWeightPrefetchNote(st, d->weight, (uint64_t)2u * d->ffn_rows * d->k_dim);
	SparkGpuArg ga[1] = { SGB(d, 56u, 8u) };
	return QwenSkl2LaunchArgs(QWENSKL2_qwen_fp8_gu_mma, (d->rows + 31u) >> 5u, (d->ffn_rows + 63u) >> 6u, 1u, 256u, 1u,
		49152u, st, ga, 1u)
		== SPARK_GPU_SUCCESS;
}

static inline bool QwenNvfpGuRun(const StageFp8GuMmaBlob *in, SparkGpuStream st)
{
	if ( in->rows < 16u || (in->k_dim & 63u) != 0u || (in->ffn_rows & 1u) != 0u || !in->scale ) return false;
	if ( (((uintptr_t)in->weight | (uintptr_t)in->act) & 15u) != 0u ) return false;
	if ( (((uintptr_t)in->scale | (uintptr_t)in->out_inter) & 3u) != 0u ) return false;
	uint64_t w_off = (uint64_t)in->ffn_rows * (in->k_dim >> 1u), s_off = (uint64_t)in->ffn_rows * (in->k_dim >> 4u);
	const uint8_t *sc = (const uint8_t *)in->scale + 4u;
	LmWeightPrefetchNote(st, in->weight, w_off * 2u);
	StageDenseGuNvfpBlob d = {
		(const uint8_t *)in->weight, (const uint8_t *)in->weight + w_off, sc, sc + s_off, in->scale, in->scale,
		in->act, 0, 0, 0, in->out_inter, in->rows, in->k_dim, in->ffn_rows, 1u, 3u, 0.0f
	};
	SparkGpuArg ga[1] = { SGB(&d, 112u, 8u) };
	return QwenSkl2LaunchArgs(QWENSKL2_dense_gu_nvfp, SLA2((in->ffn_rows + 63u) >> 6u, (in->rows + 63u) >> 6u, 256u, st,
		ga, 1u))
		== SPARK_GPU_SUCCESS;
}

typedef struct QwenQuantSwigluDesc
{
	const uint8_t *weight;
	const void *scale_data;
	const float *scale_global;
	const uint16_t *act;
	uint16_t *out;
	uint32_t k_dim, ffn_rows;
} QwenQuantSwigluDesc;

static inline bool QwenQuantSwigluRun(const QwenQuantSwigluDesc *in, bool fp8, SparkGpuStream st)
{
	uint32_t align = fp8 ? 127u : 31u;
	if ( !in->weight || !in->scale_data || !in->act || !in->out ) return false;
	if ( (in->k_dim & align) != 0u || !in->ffn_rows ) return false;
	if ( (((uintptr_t)in->weight | (uintptr_t)in->act) & 15u) != 0u || ((uintptr_t)in->scale_data & 3u) != 0u )
		return false;
	LmWeightPrefetchNote(st, in->weight, (uint64_t)in->ffn_rows * in->k_dim * (fp8 ? 2u : 1u));
	QwenQuantSwigluDesc d = {
		in->weight, fp8 ? in->scale_data : (const uint8_t *)in->scale_data + 4u,
		fp8 ? 0 : (const float *)in->scale_data, in->act, in->out, in->k_dim, in->ffn_rows
	};
	SparkGpuArg ga[1] = { SGB(&d, 48u, 8u) };
	uint32_t kid = fp8 ? LINEARSKL2_std_linear_swiglu_fp8 : LINEARSKL2_std_linear_swiglu_nvfp;
	return LinearSkl2LaunchArgs(kid, SLA1((in->ffn_rows + 7u) >> 3u, 256u, st, ga, 1u)) == SPARK_GPU_SUCCESS;
}

typedef struct QwenRedW1Desc
{
	const float *partials;
	const uint16_t *attn_local;
	const uint32_t *seq_of_row, *ctx_len, *row_pos;
	uint16_t *merged_out;
	uint32_t rows, heads, qkv_v, splits;
} QwenRedW1Desc;

static inline SparkGpuError QwenRedW1Run(const QwenRedW1Desc *d, SparkGpuStream st)
{
	SparkGpuArg ga[1] = { SGB(d, 64u, 8u) };
	return QwenSkl2LaunchArgs(QWENSKL2_qwen_red_w1, SLA2(d->heads, d->rows, 32u, st, ga, 1u));
}


#define QwenSwigluRun(gu, dst, r, d, st) (((r) <= 4u && !((d) & 7u)) \
	? QwenSkl2_qwen_swiglu_fast(S2D((((d) >> 3u) + 63u) >> 6u, (r), (st)), (gu), (dst), (r), (d)) \
	: QwenSkl2_swiglu_pdl_exact_bf16x8(S1D((r), (st)), (gu), (dst), (d)))
