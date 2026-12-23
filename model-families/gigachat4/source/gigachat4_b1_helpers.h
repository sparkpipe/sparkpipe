#ifndef GIGACHAT4_B1_HELPERS_H
#define GIGACHAT4_B1_HELPERS_H

static inline SparkStatus Gc4NormNext(
	const Gc4State *s, const Gc4Frame *f, const Gc4Norm *post_n,
	const Gc4Norm *next_n, uint16_t *next_dst)
{
	const Gc4Variant *v = Gc4Var(s);
	struct {
		const void *src;
		void *res;
		const void *pw;
		const void *pgu;
		const void *pgd;
		const void *nw;
		const void *ngu;
		const void *ngd;
		void *ndst;
		uint32_t rows;
		uint32_t dim;
		float eps;
		float psc;
		float nsc;
		uint32_t pad;
	} d = {
		s->partial, f->step->hidden_bf16, post_n->w, post_n->gu, post_n->gd,
		next_n->w, next_n->gu, next_n->gd, next_dst,
		f->step->rows, v->hidden, GC4_EPS, GC4_NORM_GATE, GC4_NORM_GATE, 0u
	};
	if ( GigaChat4Skl2_gc4_norm_next(f->step->rows, 1u, 1u, 0u, 1u, f->stream, &d) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkGpuError Gc4GdnChunk(
	Gc4State *s, const Gc4Layer *L, const SparkStageRunnerStep *step,
	uint8_t *pool, SparkGpuStream stream)
{
	const uint32_t seqs = step->sequences, heads = s->gdn_heads;
	if ( heads == 32u )
		return GigaChat4Skl2_qwen_gdn_scalar_chunk_128_128_32_pdl(
			seqs, heads, 4u, 48128u, 1u, stream, pool, (uint32_t)s->gdn_state_bytes,
			step->recurrent_index, step->sequence_row_begin, 0, step->positions,
			s->gdn_qh, s->gdn_kh, s->gdn_val, s->gdn_ba, L->gdn_a_log, L->gdn_dt_bias,
			s->gdn_mixed, s->gdn_qk / GC4_GDN_K_DIM, heads, seqs, 1u,
			step->sequence_row_indices);
	return GigaChat4Skl2_qwen_gdn_scalar_chunk_128_128_16_pdl(
		seqs, heads, 8u, 48128u, 1u, stream, pool, (uint32_t)s->gdn_state_bytes,
		step->recurrent_index, step->sequence_row_begin, 0, step->positions,
		s->gdn_qh, s->gdn_kh, s->gdn_val, s->gdn_ba, L->gdn_a_log, L->gdn_dt_bias,
		s->gdn_mixed, s->gdn_qk / GC4_GDN_K_DIM, heads, seqs, 1u,
		step->sequence_row_indices);
}

static inline SparkStatus Gc4PostPair(
	const Gc4State *s, const Gc4Frame *f, const Gc4Norm *post_n,
	const Gc4Norm *next_n, uint16_t *next_dst)
{
	const Gc4Variant *v = Gc4Var(s);
	if ( v->hidden <= 2560u )
		return Gc4NormNext(s, f, post_n, next_n, next_dst);
	const SparkStatus st = Gc4RunGatedNormResAdd(
		post_n, s->partial, f->step->hidden_bf16, f->step->rows, v->hidden, f->stream);
	if ( st != SPARK_STATUS_OK || next_dst == 0 ) return st;
	return Gc4RunGatedNorm(
		next_n, f->step->hidden_bf16, next_dst, f->step->rows, v->hidden, GC4_NORM_GATE, f->stream);
}

#endif
