#ifndef DSV41_FLASH_STAGE_LINEAR_H
#define DSV41_FLASH_STAGE_LINEAR_H

static inline uint64_t DfPio(uint32_t f32, uint32_t r, uint32_t in_d, uint32_t out_d)
{
	return ((uint64_t)f32 << 63) | ((uint64_t)r << 32) | ((uint64_t)in_d << 16) | out_d;
}

static inline int32_t DfProjCore(D41ModelState *s, const uint16_t *w, const uint16_t *src,
	void *dst, uint64_t rows_io)
{
	uint32_t f32 = (uint32_t)(rows_io >> 63), rows = (uint32_t)((rows_io >> 32) & 0x7fffffffu);
	uint32_t in_d = (uint32_t)((rows_io >> 16) & 0xffffu), out_d = (uint32_t)(rows_io & 0xffffu);
	uint16_t *dbf = f32 ? 0 : (uint16_t *)dst;
	float *df = f32 ? (float *)dst : 0;
	if (rows <= LM_SKINNY_ROWS_WIDE || s->row_invariant || (out_d <= 32u && rows <= 64u)) {
		LmSkinnyArguments a = {
			.weight = (const uint8_t *)w, .activation = src, .output_bf16 = dbf, .output_f32 = df,
			.scale = LmScaleTensorNone(), .rows = rows, .input_dimension = in_d, .output_dimension = out_d,
			.skip_sequence_of_row = s->sk_max ? s->cur_step->sequence_of_row : 0,
			.skip_context_length = s->sk_len, .skip_row_position = s->sk_bnd, .skip_max_context = s->sk_max
		};
		uint32_t wide = s->row_invariant || rows > LM_SKINNY_ROWS_WIDE;
		int32_t st = LmSkinnyLaunchC(LM_FMT_BF16, &a, s->cur_stream, wide, 1u);
		if (st != LM_LAUNCH_ERR_SHAPE)
			return st;
		LM_LAUNCH_REFUSE("dsv41 linear: skinny refused %u rows of %u x %u\n", rows, out_d, in_d);
	}
	int32_t st = LmStreamGemmDenseC(LM_FMT_BF16, w, LmScaleTensorNone(), src, dbf, df,
		rows, in_d, out_d, 0u, 0u, s->cur_step->multiprocessors, s->cur_stream);
	if (st != LM_LAUNCH_ERR_SHAPE)
		return st;
	LM_LAUNCH_REFUSE("dsv41 linear: stream GEMM refused %u rows of %u x %u\n", rows, out_d, in_d);
}

static inline int32_t DfProjBf16(D41ModelState *s, const uint16_t *w, const uint16_t *src,
	uint16_t *dst, uint64_t rio)
{
	return DfProjCore(s, w, src, dst, rio);
}

static inline int32_t DfProjF32(D41ModelState *s, const uint16_t *w, const uint16_t *src,
	float *dst, uint64_t rio)
{
	return DfProjCore(s, w, src, dst, rio | (1ull << 63));
}

static inline uint32_t DfMxSmallOk(const D41Mx *mx, const D41Fp8Linear *lin, const void *dst, uint32_t rows)
{
	if (!rows || rows > 256u || lin->in_d % D41_MX_TILE_K != 0u)
		return 0u;
	if (!lin->out_d || (lin->out_d & 1u) != 0u)
		return 0u;
	uintptr_t p16 = (uintptr_t)mx->codes | (uintptr_t)lin->weight;
	uintptr_t p4 = (uintptr_t)mx->scales | (uintptr_t)lin->scale | (uintptr_t)dst;
	return ((p16 & 15u) | (p4 & 3u)) == 0u;
}

static inline void DfMxSet(D41MxBatchDesc *d, uint32_t i, const D41Mx *mx,
	const D41Fp8Linear *lin, uint16_t *out)
{
	d->act[i] = mx->codes;
	d->act_scale[i] = mx->scales;
	d->w[i] = lin->weight;
	d->ws[i] = lin->scale;
	d->out[i] = out;
	d->in_dim[i] = lin->in_d;
	d->out_dim[i] = lin->out_d;
	d->out_stride[i] = lin->out_d;
	d->out_col[i] = 0u;
}

static inline uint32_t DfMxTiles(D41MxBatchDesc *d, uint32_t count, uint32_t tn)
{
	uint32_t acc = 0u;
	for (uint32_t i = 0u; i < 4u; ++i) {
		if (i < count)
			acc += (d->out_dim[i] + tn - 1u) / tn;
		d->tile_end[i] = acc;
	}
	return acc;
}

static inline int32_t D41LaunchMxBatch(D41MxBatchDesc desc, uint32_t count, uint32_t rows, SparkGpuStream st)
{
	uint32_t my = (rows + 15u) / 16u, tn = 16u, acc = DfMxTiles(&desc, count, 16u);
	if (acc * my < 48u) {
		tn = 8u;
		acc = DfMxTiles(&desc, count, 8u);
	}
	return D41MxGemmBatch16LaunchC(tn, DfGridXY(acc, my), st, &desc, rows) == SPARK_GPU_SUCCESS ?
		LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t DfMxSmall1(D41ModelState *s, const D41Mx *mx, const D41Fp8Linear *lin,
	void *dst, uint64_t flags_rows_col)
{
	uint32_t flags = DfHi(flags_rows_col), rows = DfLo(flags_rows_col) & 0xffffu;
	uint32_t col = DfLo(flags_rows_col) >> 16, wide = flags & 1u, out_f32 = (flags >> 1) & 1u;
	uint32_t stride = (flags >> 2) ? D41_WO_A_ROWS : 0u;
	uint32_t tm = 16u, tn = wide ? 64u : 32u, gx = (lin->out_d + tn - 1u) / tn;
	if (wide)
		tm = 32u;
	SparkGpuError e = D41MxGemmSmallLaunchC(tm, out_f32, DfGridXY(gx, (rows + tm - 1u) / tm),
		s->cur_stream, mx->codes, mx->scales, lin->weight, lin->scale, dst, lin->out_d,
		0, 0, 0, 0u, rows, lin->in_d, stride, col,
		s->sk_max ? s->cur_step->sequence_of_row : 0, s->sk_len, s->sk_bnd, s->sk_max);
	return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t DfLinMxSmall(D41ModelState *s, const D41Fp8Linear *lin, const D41Mx *mx,
	uint16_t *dst, uint64_t oa_rows)
{
	uint32_t oa = DfHi(oa_rows), rows = DfLo(oa_rows) & 0xffffu, ri = DfLo(oa_rows) >> 16;
	uint32_t stride = 0u, col = oa ? (oa - 1u) * D41_GROUP_ROWS : 0u;
	if (oa)
		stride = D41_WO_A_ROWS;
	uint32_t sms = s->cur_step->multiprocessors, mr = (rows + 31u) / 32u;
	if (rows <= 16u || ri) {
		D41MxBatchDesc d = {
			.skip_seq = s->sk_max ? s->cur_step->sequence_of_row : 0,
			.skip_len = s->sk_len, .skip_bound = s->sk_bnd, .skip_max = s->sk_max
		};
		DfMxSet(&d, 0u, mx, lin, dst);
		if (stride)
			d.out_stride[0] = stride;
		d.out_col[0] = col;
		return D41LaunchMxBatch(d, 1u, rows, s->cur_stream);
	}
	if (mr * ((lin->out_d + 127u) / 128u) >= sms)
		return LM_LAUNCH_ERR_SHAPE;
	uint32_t wide = (rows > 16u && mr * ((lin->out_d + 63u) / 64u) >= sms) | (oa ? 4u : 0u);
	return DfMxSmall1(s, mx, lin, dst, DfDim(wide, rows | (col << 16)));
}

static inline int32_t DfLinMxCore(D41ModelState *s, const D41Fp8Linear *lin, const D41Mx *mx,
	uint16_t *dst, uint64_t oa_rows)
{
	uint32_t oa = DfHi(oa_rows), rows = DfLo(oa_rows) & 0xffffu;
	uint32_t stride = 0u, col = oa ? (oa - 1u) * D41_GROUP_ROWS : 0u;
	if (oa)
		stride = D41_WO_A_ROWS;
	uint32_t sms = s->cur_step->multiprocessors;
	LmWeightPrefetchNote(s->cur_stream, lin->weight, (uint64_t)lin->out_d * lin->in_d);
	if (DfMxSmallOk(mx, lin, dst, rows) && ((stride | col) & 1u) == 0u) {
		int32_t sm = DfLinMxSmall(s, lin, mx, dst, oa_rows);
		if (sm != LM_LAUNCH_ERR_SHAPE)
			return sm;
	}
	uint32_t grid = mx->grid ? mx->grid : sms;
	return D41MxGemmDenseGrid(mx->codes, mx->scales, lin->weight, lin->scale, dst,
		rows, lin->in_d, lin->out_d, stride, col, sms, grid, s->cur_stream);
}

static inline int32_t DfLinMx(D41ModelState *s, const D41Fp8Linear *lin, const D41Mx *mx,
	uint16_t *dst, uint32_t rows)
{
	return DfLinMxCore(s, lin, mx, dst, rows | (s->row_invariant << 16));
}

static inline int32_t DfLinMxPlain(D41ModelState *s, const D41Fp8Linear *lin, const D41Mx *mx,
	uint16_t *dst, uint32_t rows)
{
	return DfLinMxCore(s, lin, mx, dst, rows);
}

static inline int32_t DfLinMxOa(D41ModelState *s, const D41Fp8Linear *lin, const D41Mx *mx,
	uint32_t rows, uint32_t g)
{
	return DfLinMxCore(s, lin, mx, s->wo_a_out, DfDim(g + 1u, rows));
}

static inline int32_t DfLinMxF32(D41ModelState *s, const D41Fp8Linear *lin, float *dst, uint32_t rows)
{
	LmWeightPrefetchNote(s->cur_stream, lin->weight, (uint64_t)lin->out_d * lin->in_d);
	if (!DfMxSmallOk(&s->mx, lin, dst, rows))
		return LM_LAUNCH_ERR_SHAPE;
	uint32_t flags = 2u | (rows > 16u && !s->row_invariant ? 1u : 0u);
	return DfMxSmall1(s, &s->mx, lin, dst, DfDim(flags, rows));
}

static inline int32_t DfSkinnyCore(D41ModelState *s, const D41Fp8Linear *lin, const uint16_t *src,
	void *dst, uint64_t oa_rows)
{
	uint32_t oa = DfHi(oa_rows), f32 = oa >> 16, grp = oa & 0xffffu, rows = DfLo(oa_rows);
	LmSkinnyArguments a = {
		.weight = lin->weight, .activation = src,
		.output_bf16 = f32 ? 0 : (uint16_t *)dst, .output_f32 = f32 ? (float *)dst : 0,
		.scale = LmScaleTensorBlockUe8m0(lin->scale, 1u, lin->out_d, lin->in_d, 1u, LM_MXFP8_GROUP),
		.rows = rows, .input_dimension = lin->in_d, .output_dimension = lin->out_d,
		.output_row_stride = grp ? D41_WO_A_ROWS : 0u,
		.output_column_offset = grp ? (grp - 1u) * D41_GROUP_ROWS : 0u
	};
	return LmSkinnyLaunchC(LM_FMT_MXFP8, &a, s->cur_stream, s->row_invariant, 1u);
}

static inline int32_t DfSkinnyOa(D41ModelState *s, const D41Fp8Linear *lin, const uint16_t *src,
	uint16_t *dst, uint64_t grp_rows)
{
	return DfSkinnyCore(s, lin, src, dst, DfDim(DfHi(grp_rows) + 1u, DfLo(grp_rows)));
}

static inline int32_t DfLinF32(D41ModelState *s, const D41Fp8Linear *lin, const uint16_t *src,
	float *dst, uint32_t rows)
{
	return DfSkinnyCore(s, lin, src, dst, DfDim(1u << 16, rows));
}

static inline int32_t DfLinEx(D41ModelState *s, const D41Fp8Linear *lin, const uint16_t *src,
	uint16_t *dst, uint64_t mx_rows)
{
	uint32_t allow_mx = DfHi(mx_rows), rows = DfLo(mx_rows);
	uint32_t ri = allow_mx ? s->row_invariant : 0u;
	if (allow_mx && DfMxOk(s, rows, lin->in_d)) {
		int32_t st = D41MxQuantize(src, s->mx.codes, s->mx.scales, (uint64_t)rows * lin->in_d, s->cur_stream);
		return st != LM_LAUNCH_OK ? st : DfLinMx(s, lin, &s->mx, dst, rows);
	}
	if (rows <= LM_SKINNY_ROWS_WIDE || ri) {
		uint32_t save_ri = s->row_invariant;
		s->row_invariant = ri;
		int32_t st = DfSkinnyCore(s, lin, src, dst, rows);
		s->row_invariant = save_ri;
		if (st != LM_LAUNCH_ERR_SHAPE)
			return st;
		LM_LAUNCH_REFUSE("dsv41 fp8 linear: skinny refused %u rows of %u x %u\n", rows, lin->out_d, lin->in_d);
	}
	if (!lin->wide)
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmStreamGemmDenseC(LM_FMT_BF16_B32, lin->wide, LmScaleTensorNone(), src, dst, 0,
		rows, lin->in_d, lin->out_d, 0u, 0u, s->cur_step->multiprocessors, s->cur_stream);
}

static inline int32_t DfLin(D41ModelState *s, const D41Fp8Linear *lin, const uint16_t *src,
	uint16_t *dst, uint32_t rows)
{
	return DfLinEx(s, lin, src, dst, DfDim(1u, rows));
}

static inline int32_t DfLinNoMx(D41ModelState *s, const D41Fp8Linear *lin, const uint16_t *src,
	uint16_t *dst, uint32_t rows)
{
	return DfLinEx(s, lin, src, dst, DfDim(0u, rows));
}

static inline int32_t DfQdq(D41ModelState *s, const D41Fp8Linear *lin, uint16_t *src,
	uint16_t *dst, uint32_t rows)
{
	if (!DfMxOk(s, rows, lin->in_d))
		DfQuantByte(s->cur_stream, src, (uint64_t)rows * lin->in_d);
	return DfLin(s, lin, src, dst, rows);
}

static inline int32_t DfQdqSide(D41ModelState *s, const D41Fp8Linear *lin, uint16_t *src,
	uint16_t *dst, uint32_t rows)
{
	D41Mx side = s->mx;
	side.grid = UINT32_MAX;
	if (!D41MxReady(&side, rows, lin->in_d, s->row_invariant))
		DfQuantByte(s->cur_stream, src, (uint64_t)rows * lin->in_d);
	if (D41MxReady(&side, rows, lin->in_d, s->row_invariant)) {
		int32_t st = D41MxQuantize(src, side.codes, side.scales, (uint64_t)rows * lin->in_d, s->cur_stream);
		return st != LM_LAUNCH_OK ? st : DfLinMx(s, lin, &side, dst, rows);
	}
	return DfLin(s, lin, src, dst, rows);
}

static inline LmSkinnyDenseTarget DfTarget(const D41Fp8Linear *lin, uint16_t *dst)
{
	return (LmSkinnyDenseTarget){
		.weight = lin->weight, .output_bf16 = dst, .output_dimension = lin->out_d,
		.scale = LmScaleTensorBlockUe8m0(lin->scale, 1u, lin->out_d, lin->in_d, 1u, LM_MXFP8_GROUP)
	};
}

static inline int32_t DfPairMxSmall(D41ModelState *s, const D41Fp8Linear * const ab[2],
	const D41Mx *mx, uint16_t * const dst[2], uint64_t ri_rows)
{
	uint32_t ri = DfHi(ri_rows), rows = DfLo(ri_rows), sms = s->cur_step->multiprocessors;
	const D41Fp8Linear *a = ab[0], *b = ab[1];
	if (rows <= 16u || ri) {
		D41MxBatchDesc d = {
			.skip_seq = s->sk_max ? s->cur_step->sequence_of_row : 0,
			.skip_len = s->sk_len, .skip_bound = s->sk_bnd, .skip_max = s->sk_max, .skip_grp = 1u
		};
		DfMxSet(&d, 0u, mx, a, dst[0]);
		DfMxSet(&d, 1u, mx, b, dst[1]);
		return D41LaunchMxBatch(d, 2u, rows, s->cur_stream);
	}
	uint32_t mr = (rows + 31u) / 32u, t128 = (a->out_d + 127u) / 128u + (b->out_d + 127u) / 128u;
	if (mr * t128 >= sms)
		return LM_LAUNCH_ERR_SHAPE;
	uint32_t t64 = (a->out_d + 63u) / 64u + (b->out_d + 63u) / 64u;
	uint32_t wide = rows > 16u && mr * t64 >= sms;
	uint32_t tm = 16u, tn = wide ? 64u : 32u;
	if (wide)
		tm = 32u;
	uint32_t gx = (a->out_d + tn - 1u) / tn + (b->out_d + tn - 1u) / tn;
	SparkGpuError e = D41MxGemmSmallLaunchC(tm, 0u, DfGridXY(gx, (rows + tm - 1u) / tm),
		s->cur_stream, mx->codes, mx->scales, a->weight, a->scale, dst[0], a->out_d,
		b->weight, b->scale, dst[1], b->out_d, rows, a->in_d, 0u, 0u,
		s->sk_max ? s->cur_step->sequence_of_row : 0, s->sk_len, s->sk_bnd, s->sk_max);
	return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t DfPairMxCore(D41ModelState *s, const D41Fp8Linear * const ab[2],
	const D41Mx *mx, uint16_t * const dst[2], uint64_t ri_rows)
{
	uint32_t rows = DfLo(ri_rows);
	LmWeightPrefetchNote(s->cur_stream, ab[0]->weight, (uint64_t)ab[0]->out_d * ab[0]->in_d);
	LmWeightPrefetchNote(s->cur_stream, ab[1]->weight, (uint64_t)ab[1]->out_d * ab[1]->in_d);
	if (DfMxSmallOk(mx, ab[0], dst[0], rows) && DfMxSmallOk(mx, ab[1], dst[1], rows)) {
		int32_t sm = DfPairMxSmall(s, ab, mx, dst, ri_rows);
		if (sm != LM_LAUNCH_ERR_SHAPE)
			return sm;
	}
	uint32_t sv = s->sk_max;
	s->sk_max = 0u;
	int32_t st = DfLinMxPlain(s, ab[0], mx, dst[0], rows);
	s->sk_max = sv;
	return st != LM_LAUNCH_OK ? st : DfLinMxPlain(s, ab[1], mx, dst[1], rows);
}

static inline int32_t DfPairMx(D41ModelState *s, const D41Fp8Linear * const ab[2],
	const D41Mx *mx, uint16_t * const dst[2], uint32_t rows)
{
	return DfPairMxCore(s, ab, mx, dst, DfDim(s->row_invariant, rows));
}

static inline int32_t DfPairMxPlain(D41ModelState *s, const D41Fp8Linear * const ab[2],
	const D41Mx *mx, uint16_t * const dst[2], uint32_t rows)
{
	return DfPairMxCore(s, ab, mx, dst, rows);
}

static inline int32_t DfPairEx(D41ModelState *s, const D41Fp8Linear * const ab[2],
	const uint16_t *src, uint16_t * const dst[2], uint64_t mx_rows)
{
	uint32_t mode = DfHi(mx_rows), rows = DfLo(mx_rows), in_d = ab[0]->in_d;
	D41Mx mx = s->mx;
	if (mode == 2u)
		mx.grid = UINT32_MAX;
	if (mode && D41MxReady(&mx, rows, in_d, s->row_invariant)) {
		int32_t st = D41MxQuantize(src, mx.codes, mx.scales, (uint64_t)rows * in_d, s->cur_stream);
		return st != LM_LAUNCH_OK ? st : DfPairMx(s, ab, &mx, dst, rows);
	}
	if (rows <= LM_SKINNY_ROWS_WIDE || s->row_invariant) {
		LmSkinnyDenseTarget t[2] = {DfTarget(ab[0], dst[0]), DfTarget(ab[1], dst[1])};
		uint32_t sg = s->sk_max ? 1u : LM_SKINNY_MULTI_MAX;
		int32_t st = LmSkinnyDenseMultiC(LM_FMT_MXFP8, t, 2u, src, rows, in_d, s->cur_stream,
			s->row_invariant, 0u, sg, s->sk_max ? s->cur_step->sequence_of_row : 0,
			s->sk_len, s->sk_bnd, s->sk_max);
		if (st != LM_LAUNCH_ERR_SHAPE)
			return st;
		LM_LAUNCH_REFUSE("dsv41 fp8 pair: fused refused %u rows of %u + %u x %u\n",
			rows, ab[0]->out_d, ab[1]->out_d, in_d);
	}
	int32_t st = DfLinNoMx(s, ab[0], src, dst[0], rows);
	return st != LM_LAUNCH_OK ? st : DfLinNoMx(s, ab[1], src, dst[1], rows);
}

static inline int32_t DfPair(D41ModelState *s, const D41Fp8Linear * const ab[2],
	const uint16_t *src, uint16_t * const dst[2], uint32_t rows)
{
	return DfPairEx(s, ab, src, dst, DfDim(1u, rows));
}

static inline SparkGpuError DfRmsNorm(D41ModelState *s, const uint16_t *in,
	const uint16_t *w, uint16_t *out, uint32_t rows)
{
	return NormSkl2_fused_residual_rmsnorm_bf16_pdl_bf16x8(rows, 1u, 1u, 0u, 1u, s->cur_stream,
		in, 0, w, 0, out, D41_HIDDEN, D41_HIDDEN, D41_EPS);
}

static inline uint32_t DfNormParts(uint32_t rows, uint32_t width)
{
	return rows <= D41_NORM_SPLIT_ROWS ? width / D41_THREADS : 1u;
}

static inline void DfQkvNorm(D41ModelState *s, const D41Layer *l, uint16_t * const q_kv_out[2],
	uint8_t * const mx_cs[2], uint64_t first_rows_ratio)
{
	uint32_t first = DfHi(first_rows_ratio), rows = DfLo(first_rows_ratio) & 0x7fffffffu;
	uint32_t use_comp = DfLo(first_rows_ratio) >> 31, qp = DfNormParts(rows, D41_QLORA);
	const float *freq = use_comp ? s->compress_frequency : s->full_frequency;
	const D41Float2 *rsc = (use_comp ? s->rope_sc_compress : s->rope_sc_full) + (uint64_t)first * D41K_ROPE_PAIRS;
	D41QKvNormRopeQdqLaunchC(DfGridXY(rows, qp + 1u), (D41_QLORA + 8u) * 4u, s->cur_stream,
		s->q_latent, l->q_norm, q_kv_out[0], mx_cs[0], mx_cs[1], D41_QLORA, qp,
		s->kv, l->kv_norm, s->cur_step->positions + first, freq, q_kv_out[1],
		D41_HEAD_DIM, D41_HEAD_DIM - D41_ROPE, D41_EPS, rsc);
}

static inline uint32_t DfRp(uint32_t idx, uint32_t inv, uint32_t comp, uint32_t first)
{
	return idx | (inv << 1) | (comp << 2) | (first << 3);
}

static inline void DfRope(D41ModelState *s, uint16_t *data, uint64_t rows_heads, uint32_t flags)
{
	uint32_t rows = DfHi(rows_heads), heads = DfLo(rows_heads);
	uint32_t idx_dim = flags & 1u, inv = (flags >> 1) & 1u, comp = (flags >> 2) & 1u, first = flags >> 3;
	uint32_t stride = idx_dim ? D41_INDEX_DIM : D41_HEAD_DIM;
	const float *freq = comp ? s->compress_frequency : s->full_frequency;
	const D41Float2 *sc = (comp ? s->rope_sc_compress : s->rope_sc_full) + (uint64_t)first * D41K_ROPE_PAIRS;
	D41RopeRowsLaunchC(DfGridXY(rows, heads), s->cur_stream, data, heads, stride,
		stride - D41_ROPE, s->cur_step->positions + first, 0, freq, inv, 0, sc);
}

static inline int32_t DfQaKva(D41ModelState *s, const D41Layer *l, const uint16_t *src,
	uint32_t rows, uint32_t in_mx)
{
	const D41Fp8Linear *ab[2] = {&l->q_a, &l->kv_a};
	uint16_t *dst[2] = {s->q_latent, s->kv};
	return in_mx ? DfPairMx(s, ab, &s->mx, dst, rows) : DfPair(s, ab, src, dst, rows);
}

static inline int32_t DfQbIdx(D41ModelState *s, const D41Fp8Linear *qb, const D41Fp8Linear *iqb,
	uint64_t rows_flags, const uint32_t * const len_bnd[2])
{
	uint32_t rows = DfHi(rows_flags), fl = DfLo(rows_flags);
	uint32_t indexed = fl & 1u, q_mx = (fl >> 1) & 1u, smax = fl >> 2;
	const D41Fp8Linear *ab[2] = {qb, iqb};
	uint16_t *dst[2] = {s->q_local, s->idx_pack_local};
	if (!indexed)
		return q_mx ? DfLinMx(s, qb, &s->mx, s->q_local, rows) : DfLin(s, qb, s->qrq, s->q_local, rows);
	s->sk_len = smax ? len_bnd[0] : 0;
	s->sk_bnd = smax ? len_bnd[1] : 0;
	s->sk_max = smax;
	int32_t st = q_mx ? DfPairMx(s, ab, &s->mx, dst, rows) : DfPair(s, ab, s->qrq, dst, rows);
	s->sk_max = 0u;
	s->sk_len = 0;
	s->sk_bnd = 0;
	return st;
}

static inline void DfRingStore(const D41ModelState *s, const uint16_t *src, uint16_t *ring,
	uint32_t flags, const uint32_t * const kept_path[2])
{
	const SparkStageRunnerStep *step = s->cur_step;
	uint32_t kv_tp = flags & 0xffu, kv_rank = (flags >> 8) & 0xffu, commit = flags >> 16;
	const uint32_t *kept = 0, *path = kept_path ? kept_path[1] : 0;
	if (kept_path)
		kept = kept_path[0];
	D41WindowRingStoreLaunchC(DfGridX(step->rows), s->cur_stream, src, ring, step->positions,
		s->row_lane, s->row_ordinal, step->sequence_row_begin, step->recurrent_index,
		s->recurrent_bytes / 2u, D41_RING_ROWS, D41_WINDOW, kv_tp, kv_rank,
		step->rows, commit, kept, path);
}

#endif
