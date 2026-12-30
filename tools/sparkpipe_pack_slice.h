#pragma once

#include "sparkpipe_pack_writer.h"

static float SpMaxAbsSpan(const float *vals, size_t n)
{
	float amax = 0.0f;
	for (size_t i = 0u; i < n; ++i) {
		const float a = fabsf(vals[i]);
		if (a > amax)
			amax = a;
	}
	return amax;
}

static void SpPackFp8Group(const float *row, uint8_t *qrow, uint32_t c0, uint32_t c1, float inv)
{
	for (uint32_t c = c0; c < c1; ++c)
		qrow[c] = SpToQuarter(row[c] * inv);
}

static void SpPackFp4Group(const float *row, uint8_t *qrow, uint32_t c0, uint32_t c1, float inv)
{
	for (uint32_t c = c0; c < c1; ++c) {
		const uint8_t nib = SpToNib(row[c] * inv);
		qrow[c / 2u] |= (c & 1u) ? (uint8_t)(nib << 4u) : nib;
	}
}

typedef struct SpSliceSpec {
	SpRankWriter *w;
	const char *name;
	const float *vals;
	uint32_t rows;
	uint32_t cols;
	bool is_2d;
	SpCodec codec;
} SpSliceSpec;

static bool SpSliceEmitBf16(const SpSliceSpec *s)
{
	const size_t cnt = (size_t)s->rows * s->cols;
	const uint32_t sh[2] = { s->is_2d ? s->rows : s->cols, s->cols };
	uint16_t *out = (uint16_t *)sp_pack_arena_take(&g_sp_core_ar, cnt * sizeof(*out), false);
	if (out == 0)
		return false;
	for (size_t i = 0u; i < cnt; ++i)
		out[i] = SpToBf(s->vals[i]);
	const bool ok = SpWriterAppendEntry(
		s->w, s->name, "bf16", sh, s->is_2d ? 2u : 1u, out, cnt * sizeof(*out), false, 0.0f);
	sp_pack_arena_put(&g_sp_core_ar, out);
	return ok;
}

static bool SpSliceEmitFp8(const SpSliceSpec *s, const char *sn)
{
	const uint32_t grps = (s->cols + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
	const size_t cnt = (size_t)s->rows * s->cols, scnt = (size_t)s->rows * grps;
	uint8_t *q = (uint8_t *)sp_pack_arena_take(&g_sp_core_ar, cnt, false);
	float *sc = (float *)sp_pack_arena_take(&g_sp_core_ar, scnt * sizeof(*sc), false);
	bool ok = q != 0 && sc != 0;
	for (uint32_t r = 0u; ok && r < s->rows; ++r) {
		const float *vr = s->vals + (size_t)r * s->cols;
		for (uint32_t g = 0u; g < grps; ++g) {
			const uint32_t c0 = g * SP_FP8_E4M3_GROUP;
			const uint32_t c1 = c0 + SP_FP8_E4M3_GROUP > s->cols ? s->cols : c0 + SP_FP8_E4M3_GROUP;
			const float amax = SpMaxAbsSpan(vr + c0, c1 - c0);
			const float sv = amax > 0.0f ? (amax / SP_FP8_E4M3_MAX) : 1.0f;
			sc[(size_t)r * grps + g] = sv;
			SpPackFp8Group(vr, q + (size_t)r * s->cols, c0, c1, 1.0f / sv);
		}
	}
	const uint32_t sh[2] = { s->rows, s->cols }, ssh[2] = { s->rows, grps };
	ok = ok && SpWriterAppendEntry(s->w, s->name, "fp8_e4m3", sh, 2u, q, cnt, false, 0.0f) &&
		SpWriterAppendEntry(s->w, sn, "f32", ssh, 2u, sc, scnt * sizeof(*sc), false, 0.0f);
	sp_pack_arena_put(&g_sp_core_ar, sc);
	sp_pack_arena_put(&g_sp_core_ar, q);
	return ok;
}

static bool SpSliceEmitMx(const SpSliceSpec *s, const char *sn, bool is4)
{
	const uint32_t pc = is4 ? ((s->cols + 1u) / 2u) : s->cols;
	const uint32_t grps = (s->cols + SP_MX_GROUP - 1u) / SP_MX_GROUP;
	const size_t qsz = (size_t)s->rows * pc, ssz = (size_t)s->rows * grps;
	uint8_t *q = (uint8_t *)sp_pack_arena_take(&g_sp_core_ar, qsz, is4);
	uint8_t *sc = (uint8_t *)sp_pack_arena_take(&g_sp_core_ar, ssz, false);
	bool ok = q != 0 && sc != 0;
	const float qmax = is4 ? SP_FP4_E2M1_MAX : SP_FP8_E4M3_MAX;
	void (*const fn)(const float *, uint8_t *, uint32_t, uint32_t, float) = is4 ? SpPackFp4Group : SpPackFp8Group;
	for (uint32_t r = 0u; ok && r < s->rows; ++r) {
		const float *vr = s->vals + (size_t)r * s->cols;
		for (uint32_t g = 0u; g < grps; ++g) {
			const uint32_t c0 = g * SP_MX_GROUP;
			const uint32_t c1 = c0 + SP_MX_GROUP > s->cols ? s->cols : c0 + SP_MX_GROUP;
			const float amax = SpMaxAbsSpan(vr + c0, c1 - c0);
			const uint8_t ue = amax > 0.0f ? SpToExp(amax / qmax) : 0x7fu;
			sc[(size_t)r * grps + g] = ue;
			fn(vr, q + (size_t)r * pc, c0, c1, 1.0f / SpExpFloat(ue));
		}
	}
	const uint32_t ps[2] = { s->rows, pc }, ss[2] = { s->rows, grps };
	ok = ok && SpWriterAppendEntry(s->w, s->name, is4 ? "mxfp4" : "mxfp8", ps, 2u, q, qsz, false, 0.0f) &&
		SpWriterAppendEntry(s->w, sn, "ue8m0", ss, 2u, sc, ssz, false, 0.0f);
	sp_pack_arena_put(&g_sp_core_ar, sc);
	sp_pack_arena_put(&g_sp_core_ar, q);
	return ok;
}

static void SpQuantNvfpRow(const float *vr, uint8_t *qr, uint8_t *sr,
	uint32_t cols, float gs)
{
	const uint32_t grps = (cols + SP_NVFP4_GROUP - 1u) / SP_NVFP4_GROUP;
	for (uint32_t g = 0u; g < grps; ++g) {
		const uint32_t c0 = g * SP_NVFP4_GROUP;
		const uint32_t c1 = c0 + SP_NVFP4_GROUP > cols ? cols : c0 + SP_NVFP4_GROUP;
		const float amax = SpMaxAbsSpan(vr + c0, c1 - c0);
		const uint8_t f8 = SpToQuarter(amax > 0.0f ? (amax / (SP_FP4_E2M1_MAX * gs)) : 0.0f);
		const float eff = SpFpQuarter(f8) * gs;
		sr[g] = f8;
		SpPackFp4Group(vr, qr, c0, c1, eff > 0.0f ? (1.0f / eff) : 0.0f);
	}
}

static bool SpSliceEmitNvfp4(const SpSliceSpec *s, const char *sn)
{
	const uint32_t pc = (s->cols + 1u) / 2u, grps = (s->cols + SP_NVFP4_GROUP - 1u) / SP_NVFP4_GROUP;
	const size_t qsz = (size_t)s->rows * pc, ssz = (size_t)s->rows * grps;
	uint8_t *q = (uint8_t *)sp_pack_arena_take(&g_sp_core_ar, qsz, true);
	uint8_t *sc = (uint8_t *)sp_pack_arena_take(&g_sp_core_ar, ssz, false);
	bool ok = q != 0 && sc != 0;
	const float gamax = ok ? SpMaxAbsSpan(s->vals, (size_t)s->rows * s->cols) : 0.0f;
	const float gs = gamax > 0.0f ? (gamax / (SP_FP4_E2M1_MAX * SP_FP8_E4M3_MAX)) : 1.0f;
	for (uint32_t r = 0u; ok && r < s->rows; ++r)
		SpQuantNvfpRow(s->vals + (size_t)r * s->cols, q + (size_t)r * pc,
			sc + (size_t)r * grps, s->cols, gs);
	const uint32_t ps[2] = { s->rows, pc }, ss[2] = { s->rows, grps };
	ok = ok && SpWriterAppendEntry(s->w, s->name, "nvfp4", ps, 2u, q, qsz, true, gs) &&
		SpWriterAppendEntry(s->w, sn, "fp8_e4m3", ss, 2u, sc, ssz, false, 0.0f);
	sp_pack_arena_put(&g_sp_core_ar, sc);
	sp_pack_arena_put(&g_sp_core_ar, q);
	return ok;
}

static bool SpSlicePack(const SpSliceSpec *s)
{
	char sn[SP_NAME_CAP + 16];
	if (!s->is_2d || s->codec == SP_CODEC_BF16)
		return SpSliceEmitBf16(s);
	snprintf(sn, sizeof(sn), "%s.scale", s->name);
	if (s->codec == SP_CODEC_FP8_E4M3)
		return SpSliceEmitFp8(s, sn);
	if (s->codec == SP_CODEC_MXFP8 || s->codec == SP_CODEC_MXFP4)
		return SpSliceEmitMx(s, sn, s->codec == SP_CODEC_MXFP4);
	return SpSliceEmitNvfp4(s, sn);
}

#define SpPackTensorSlice(w, nm, v, r, c, d2, cd) \
	SpSlicePack(&(SpSliceSpec){ (w), (nm), (v), (r), (c), (d2), (cd) })

static bool SpParseDtypeFlag(const char *s, uint32_t *out, bool allow_auto)
{
	if (allow_auto && strcmp(s, "auto") == 0) {
		*out = SPARK_WEIGHT_CODEC_NONE;
		return true;
	}
	if (strcmp(s, "bf16") == 0) {
		*out = SPARK_WEIGHT_CODEC_BF16;
		return true;
	}
	if (strcmp(s, "fp8") == 0 || strcmp(s, "fp8_e4m3") == 0) {
		*out = SPARK_WEIGHT_CODEC_FP8_E4M3;
		return true;
	}
	if (strcmp(s, "nvfp4") == 0 || strcmp(s, "nvfp4_e2m1") == 0) {
		*out = SPARK_WEIGHT_CODEC_NVFP4_E2M1;
		return true;
	}
	return false;
}

typedef struct SpQuantSpec {
	SpRankWriter *w;
	const char *dst;
	const float *vals;
	uint32_t groups;
	uint32_t rows;
	uint32_t cols;
	uint32_t codec;
	bool nem_fmt;
} SpQuantSpec;

static void SpQuantFp8Row(const float *vr, uint8_t *qr, float *sr, uint32_t cols, uint32_t grp_sz)
{
	const uint32_t nb = (cols + grp_sz - 1u) / grp_sz;
	for (uint32_t b = 0u; b < nb; ++b) {
		const uint32_t c0 = b * grp_sz;
		const uint32_t c1 = c0 + grp_sz > cols ? cols : c0 + grp_sz;
		const float amax = SpMaxAbsSpan(vr + c0, c1 - c0);
		const float sv = amax > 0.0f ? (amax / SP_FP8_E4M3_MAX) : 1.0f;
		sr[b] = sv;
		SpPackFp8Group(vr, qr, c0, c1, 1.0f / sv);
	}
}

static bool SpQuantFp8(const SpQuantSpec *s)
{
	const size_t gr_el = (size_t)s->rows * s->cols, tot = (size_t)s->groups * gr_el;
	const uint32_t sc_c = (s->cols + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
	const size_t sc_cnt = s->nem_fmt ? (size_t)s->groups : (size_t)s->groups * s->rows * sc_c;
	uint8_t *q = (uint8_t *)sp_pack_arena_take(&g_sp_core_ar, tot, false);
	float *sc = (float *)sp_pack_arena_take(&g_sp_core_ar, sc_cnt * sizeof(float), false);
	bool ok = q != 0 && sc != 0;
	const size_t r_cnt = s->nem_fmt ? (size_t)s->groups : (size_t)s->groups * s->rows;
	const uint32_t r_w = s->nem_fmt ? (uint32_t)gr_el : s->cols;
	const uint32_t g_w = s->nem_fmt ? r_w : SP_FP8_E4M3_GROUP, s_w = s->nem_fmt ? 1u : sc_c;
	for (size_t r = 0u; ok && r < r_cnt; ++r)
		SpQuantFp8Row(s->vals + r * r_w, q + r * r_w, sc + r * s_w, r_w, g_w);
	char sn[SP_NAME_CAP + 16];
	snprintf(sn, sizeof(sn), "%s.scale", s->dst);
	const uint32_t m3 = s->groups > 1u, wnd = 2u + m3;
	uint32_t wsh[3] = { s->rows, s->cols, s->cols }, ssh[3] = { s->rows, sc_c, sc_c };
	if (m3) {
		wsh[0] = s->groups;
		wsh[1] = s->rows;
		ssh[0] = s->groups;
		ssh[1] = s->rows;
	}
	if (s->nem_fmt)
		ssh[0] = s->groups;
	ok = ok && SpWriterAppendEntry(s->w, s->dst, "fp8_e4m3", wsh, wnd, q, tot, false, 0.0f) &&
		SpWriterAppendEntry(s->w, sn, "f32", ssh, s->nem_fmt ? 1u : wnd, sc, sc_cnt * sizeof(float), false, 0.0f);
	sp_pack_arena_put(&g_sp_core_ar, sc);
	sp_pack_arena_put(&g_sp_core_ar, q);
	return ok;
}

#define SpEmitQuantFp8(w, d, v, g, r, c, nf) \
	SpQuantFp8(&(SpQuantSpec){ (w), (d), (v), (g), (r), (c), SPARK_WEIGHT_CODEC_FP8_E4M3, (nf) })

static bool SpAppendNvfp4(const SpQuantSpec *s, const uint8_t *q, size_t w_sz,
	const uint8_t *sb, size_t s_sz)
{
	char sn[SP_NAME_CAP + 16];
	const uint32_t pc = s->cols / 2u, gc = s->cols / SP_NVFP4_GROUP;
	snprintf(sn, sizeof(sn), "%s.scale", s->dst);
	if (s->nem_fmt) {
		const uint32_t wsh[3] = { s->groups > 1u ? s->groups : s->rows,
			s->groups > 1u ? s->rows : pc, pc }, ssh[1] = { (uint32_t)s_sz };
		return SpWriterAppendEntry(s->w, s->dst, "nvfp4", wsh, s->groups > 1u ? 3u : 2u, q, w_sz, false, 0.0f) &&
			SpWriterAppendEntry(s->w, sn, "u8", ssh, 1u, sb, s_sz, false, 0.0f);
	}
	const uint32_t wsh[2] = { s->groups * s->rows, s->cols }, ssh[3] = { s->groups, s->rows, gc };
	return SpWriterAppendEntry(s->w, s->dst, "nvfp4_e2m1", wsh, 2u, q, w_sz, false, 0.0f) &&
		SpWriterAppendEntry(s->w, sn, "ue4m3_f32_global", ssh, 3u, sb, s_sz, false, 0.0f);
}

static bool SpQuantNvfp4(const SpQuantSpec *s)
{
	if ((s->cols % SP_NVFP4_GROUP) != 0u)
		return false;
	const uint32_t pc = s->cols / 2u, gc = s->cols / SP_NVFP4_GROUP;
	const size_t w_sz = (size_t)s->groups * s->rows * pc;
	const size_t s_sz = (size_t)s->groups * sizeof(float) + (size_t)s->groups * s->rows * gc;
	uint8_t *q = (uint8_t *)sp_pack_arena_take(&g_sp_core_ar, w_sz, true);
	uint8_t *sb = (uint8_t *)sp_pack_arena_take(&g_sp_core_ar, s_sz, false);
	bool ok = q != 0 && sb != 0;
	for (uint32_t e = 0u; ok && e < s->groups; ++e) {
		const float *ve = s->vals + (size_t)e * s->rows * s->cols;
		const float gamax = SpMaxAbsSpan(ve, (size_t)s->rows * s->cols);
		const float gs = gamax > 0.0f ? (gamax / (SP_FP4_E2M1_MAX * SP_FP8_E4M3_MAX)) : 1.0f;
		memcpy(sb + (size_t)e * sizeof(float), &gs, sizeof(gs));
		for (uint32_t r = 0u; r < s->rows; ++r)
			SpQuantNvfpRow(ve + (size_t)r * s->cols, q + ((size_t)e * s->rows + r) * pc,
				sb + (size_t)s->groups * sizeof(float) + ((size_t)e * s->rows + r) * gc, s->cols, gs);
	}
	ok = ok && SpAppendNvfp4(s, q, w_sz, sb, s_sz);
	sp_pack_arena_put(&g_sp_core_ar, sb);
	sp_pack_arena_put(&g_sp_core_ar, q);
	return ok;
}

#define SpEmitQuantNvfp4(w, d, v, g, r, c, nf) \
	SpQuantNvfp4(&(SpQuantSpec){ (w), (d), (v), (g), (r), (c), SPARK_WEIGHT_CODEC_NVFP4_E2M1, (nf) })

static bool SpQuantF32(const SpQuantSpec *s)
{
	if (s->codec == SPARK_WEIGHT_CODEC_FP8_E4M3)
		return SpQuantFp8(s);
	if (s->codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1)
		return SpQuantNvfp4(s);
	const size_t tot = (size_t)s->groups * s->rows * s->cols;
	uint16_t *bf = (uint16_t *)sp_pack_arena_take(&g_sp_core_ar, tot * sizeof(uint16_t), false);
	if (bf == 0)
		return false;
	for (size_t k = 0u; k < tot; ++k)
		bf[k] = SpToBf(s->vals[k]);
	const uint32_t sh[3] = { s->groups > 1u ? s->groups : s->rows,
		s->groups > 1u ? s->rows : s->cols, s->cols };
	const bool ok = SpWriterAppendEntry(
		s->w, s->dst, "bf16", sh, s->groups > 1u ? 3u : 2u, bf, tot * sizeof(uint16_t), false, 0.0f);
	sp_pack_arena_put(&g_sp_core_ar, bf);
	return ok;
}

#define SpEmitQuantF32(w, d, v, g, r, c, cd, nf) \
	SpQuantF32(&(SpQuantSpec){ (w), (d), (v), (g), (r), (c), (cd), (nf) })

static bool SpQuantBf16(const SpQuantSpec *s, const uint16_t *bf)
{
	const size_t tot = (size_t)s->groups * s->rows * s->cols;
	if (s->codec == SPARK_WEIGHT_CODEC_BF16) {
		const uint32_t sh[3] = { s->groups > 1u ? s->groups : s->rows,
			s->groups > 1u ? s->rows : s->cols, s->cols };
		return SpWriterAppendEntry(
			s->w, s->dst, "bf16", sh, s->groups > 1u ? 3u : 2u, bf, tot * sizeof(uint16_t), false, 0.0f);
	}
	float *fv = (float *)sp_pack_arena_take(&g_sp_core_ar, tot * sizeof(float), false);
	if (fv == 0)
		return false;
	for (size_t k = 0u; k < tot; ++k)
		fv[k] = SpBfFloat(bf[k]);
	SpQuantSpec fs = *s;
	fs.vals = fv;
	const bool ok = SpQuantF32(&fs);
	sp_pack_arena_put(&g_sp_core_ar, fv);
	return ok;
}

#define SpEmitQuantBf16(w, d, bf, g, r, c, cd, nf) \
	SpQuantBf16(&(SpQuantSpec){ (w), (d), 0, (g), (r), (c), (cd), (nf) }, (bf))

static int32_t SpCmpTensorKey(const void *key, const void *elem)
{
	return strcmp((const char *)key, ((const SpTensorMeta *)elem)->name);
}

static const SpTensorMeta *SpFindTensor(const SpCheckpoint *ckpt, const char *name)
{
	return (const SpTensorMeta *)bsearch(
		name, ckpt->tensors, ckpt->tensor_count, sizeof(*ckpt->tensors), SpCmpTensorKey);
}

static const SpTensorMeta *SpNeedTensor(const SpCheckpoint *ckpt, const char *name)
{
	const SpTensorMeta *tm = SpFindTensor(ckpt, name);
	if (tm == 0)
		fprintf(stderr, "sparkpipe_pack: missing tensor %s\n", name);
	return tm;
}
#define SpR1Need SpNeedTensor

static bool SpIsFloatDtype(SpSrcDtype d)
{
	return d == SP_DTYPE_F32 || d == SP_DTYPE_BF16 || d == SP_DTYPE_F16;
}

static bool SpIsByteScaleTensor(const SpTensorMeta *t)
{
	return t != 0 && (t->dtype == SP_DTYPE_U8 || t->dtype == SP_DTYPE_F8_E4M3);
}

static uint64_t SpR1Elems(const SpTensorMeta *tm)
{
	uint64_t n = 1u;
	if (tm == 0)
		return 0u;
	for (uint32_t d = 0u; d < tm->ndim; ++d) {
		if (tm->shape[d] != 0u && n > UINT64_MAX / tm->shape[d])
			return UINT64_MAX;
		n *= tm->shape[d];
	}
	return n;
}

static bool SpTensorShapeSpan(const SpTensorMeta *tm,
	uint32_t out_shape[SPARK_NAMED_PACK_MAX_SHAPE], uint64_t *out_elems)
{
	const size_t w = tm != 0 ? SpSrcDtypeWidth(tm->dtype) : 0u;
	uint64_t elems = 1u;
	if (tm == 0 || w == 0u || tm->ndim > SPARK_NAMED_PACK_MAX_SHAPE)
		return false;
	for (uint32_t d = 0u; d < tm->ndim; ++d) {
		if (tm->shape[d] > UINT32_MAX || (tm->shape[d] != 0u && elems > UINT64_MAX / tm->shape[d]))
			return false;
		if (out_shape != 0)
			out_shape[d] = (uint32_t)tm->shape[d];
		elems *= tm->shape[d];
	}
	if (elems > UINT64_MAX / w || (tm->data_end - tm->data_begin) != elems * w)
		return false;
	if (out_elems != 0)
		*out_elems = elems;
	return true;
}

static bool SpTensorInShardBounds(const SpCheckpoint *ckpt, const SpTensorMeta *tm, uint64_t expected_bytes)
{
	if (ckpt == 0 || tm == 0 || tm->shard_index >= ckpt->shard_count)
		return false;
	const SpMappedFile *sh = &ckpt->shards[tm->shard_index];
	if (sh->base == 0 || tm->data_begin > tm->data_end || tm->data_end > sh->file_size)
		return false;
	return (tm->data_end - tm->data_begin) == expected_bytes;
}

static const uint8_t *SpRawBytes(const SpCheckpoint *ckpt, const SpTensorMeta *tm, uint64_t expected_bytes)
{
	if (!SpTensorInShardBounds(ckpt, tm, expected_bytes)) {
		if (tm != 0)
			fprintf(stderr, "sparkpipe_pack: tensor %s out of shard bounds or size mismatch (expected=%"
				PRIu64 ")\n", tm->name, expected_bytes);
		return 0;
	}
	return ckpt->shards[tm->shard_index].base + tm->data_begin;
}

static const uint8_t *SpTensorTypedRaw(const SpCheckpoint *ckpt, const SpTensorMeta *tm,
	uint64_t elems, bool allow_fp8)
{
	const size_t w = tm != 0 ? SpSrcDtypeWidth(tm->dtype) : 0u;
	const bool dt_ok = tm != 0 && (SpIsFloatDtype(tm->dtype) || (allow_fp8 && tm->dtype == SP_DTYPE_F8_E4M3));
	const bool sz_ok = w != 0u && elems <= UINT64_MAX / w && SpR1Elems(tm) == elems;
	if (!dt_ok || !sz_ok || !SpTensorInShardBounds(ckpt, tm, elems * w)) {
		if (tm != 0)
			fprintf(stderr, "sparkpipe_pack: bad tensor dtype, shape, or shard bounds for %s\n", tm->name);
		return 0;
	}
	return ckpt->shards[tm->shard_index].base + tm->data_begin;
}

static const uint8_t *SpNeedFloatRaw(const SpCheckpoint *ckpt, const char *name,
	uint64_t elems, const SpTensorMeta **out_tm)
{
	const SpTensorMeta *tm = SpNeedTensor(ckpt, name);
	const uint8_t *raw = SpTensorTypedRaw(ckpt, tm, elems, false);
	if (raw != 0 && out_tm != 0)
		*out_tm = tm;
	return raw;
}
#define SpR1Raw SpNeedFloatRaw

static bool SpLoadScalarF32(const SpCheckpoint *ckpt, const SpTensorMeta *tm, float *out)
{
	const uint8_t *raw = SpTensorTypedRaw(ckpt, tm, 1u, false);
	if (raw == 0)
		return false;
	const float v = SpLoadElementF32(raw, tm->dtype, 0u);
	if (!isfinite(v))
		return false;
	*out = v;
	return true;
}

static bool SpValidateJsonObject(const char *raw, size_t len)
{
	SparkJsonDocument doc;
	SparkJsonDocumentReset(&doc);
	if (raw == 0 || len == 0u || SparkJsonParseText(raw, len, &doc) != SPARK_STATUS_OK)
		return false;
	const int32_t root = SparkJsonGetRootToken(&doc);
	const bool ok = root >= 0 && SparkJsonTokenIsType(&doc, root, SPARK_JSON_TOKEN_OBJECT);
	SparkJsonDocumentDestroy(&doc);
	return ok;
}

typedef struct SpRaonSliceReq {
	SpRankWriter *w;
	const SpCheckpoint *ckpt;
	const char *src;
	const char *dst;
	uint32_t d0;
	uint32_t d1;
	uint32_t off;
	uint32_t len;
	bool flag;
} SpRaonSliceReq;

static bool SpCopyRows(const SpRaonSliceReq *q, uint16_t *dst)
{
	const SpTensorMeta *tm = 0;
	const uint8_t *raw = SpNeedFloatRaw(q->ckpt, q->src, (uint64_t)q->d0 * q->d1, &tm);
	if (raw == 0)
		return false;
	memset(dst, 0, (size_t)q->len * q->d1 * sizeof(uint16_t));
	if (q->off >= q->d0)
		return true;
	const uint32_t avail = (q->d0 - q->off > q->len) ? q->len : (q->d0 - q->off);
	if (tm->dtype == SP_DTYPE_BF16) {
		memcpy(dst, raw + (size_t)q->off * q->d1 * sizeof(uint16_t),
			(size_t)avail * q->d1 * sizeof(uint16_t));
		return true;
	}
	for (uint32_t r = 0u; r < avail; ++r)
		for (uint32_t c = 0u; c < q->d1; ++c)
			dst[(size_t)r * q->d1 + c] = SpToBf(
				SpLoadElementF32(raw, tm->dtype, (size_t)(q->off + r) * q->d1 + c));
	return true;
}

#define SpRaonCopy(ck, s, sr, c, r0, nr, dst) \
	SpCopyRows(&(SpRaonSliceReq){ 0, (ck), (s), 0, (sr), (c), (r0), (nr), false }, (dst))

static bool SpEmitRows(const SpRaonSliceReq *q)
{
	const size_t bytes = (size_t)q->len * q->d1 * sizeof(uint16_t);
	uint16_t *buf = (uint16_t *)sp_pack_arena_take(&g_sp_core_ar, bytes, false);
	const uint32_t sh[2] = { q->len, q->d1 };
	const bool ok = buf != 0 && SpCopyRows(q, buf) &&
		SpWriterAppendEntry(q->w, q->dst, "bf16", sh, q->flag ? 1u : 2u, buf, bytes, false, 0.0f);
	sp_pack_arena_put(&g_sp_core_ar, buf);
	return ok;
}

#define SpRaonRows(w, ck, s, d, sr, c, r0, nr, f1) \
	SpEmitRows(&(SpRaonSliceReq){ (w), (ck), (s), (d), (sr), (c), (r0), (nr), (f1) })

static bool SpSliceRows(const SpRaonSliceReq *q)
{
	const SpTensorMeta *tm = 0;
	if (q->off > q->d0 || q->len > q->d0 - q->off)
		return false;
	const uint8_t *raw = SpNeedFloatRaw(q->ckpt, q->src, (uint64_t)q->d0 * q->d1, &tm);
	if (raw == 0)
		return false;
	if (tm->dtype == SP_DTYPE_BF16) {
		const uint32_t sh[2] = { q->len, q->d1 };
		return SpWriterAppendEntry(q->w, q->dst, "bf16", sh, 2u,
			raw + (size_t)q->off * q->d1 * sizeof(uint16_t),
			(size_t)q->len * q->d1 * sizeof(uint16_t), false, 0.0f);
	}
	return SpEmitRows(q);
}

#define SpInkSlice(w, ck, s, d, tr, c, r0, nr) \
	SpSliceRows(&(SpRaonSliceReq){ (w), (ck), (s), (d), (tr), (c), (r0), (nr), false })

static bool SpEmitCols(const SpRaonSliceReq *q)
{
	const SpTensorMeta *tm = 0;
	const uint8_t *raw = SpNeedFloatRaw(q->ckpt, q->src, (uint64_t)q->d0 * q->d1, &tm);
	const size_t bytes = (size_t)q->d0 * q->len * sizeof(uint16_t);
	uint16_t *buf = raw != 0 ? (uint16_t *)sp_pack_arena_take(&g_sp_core_ar, bytes, true) : 0;
	if (buf == 0)
		return false;
	uint32_t avail = q->off < q->d1 ? (q->d1 - q->off) : 0u;
	if (avail > q->len)
		avail = q->len;
	for (uint32_t r = 0u; r < q->d0 && avail > 0u; ++r) {
		if (tm->dtype == SP_DTYPE_BF16)
			memcpy(buf + (size_t)r * q->len,
				raw + ((size_t)r * q->d1 + q->off) * sizeof(uint16_t),
				(size_t)avail * sizeof(uint16_t));
		else
			for (uint32_t c = 0u; c < avail; ++c)
				buf[(size_t)r * q->len + c] = SpToBf(
					SpLoadElementF32(raw, tm->dtype, (size_t)r * q->d1 + q->off + c));
	}
	const uint32_t sh[2] = { q->d0, q->len };
	const bool ok = SpWriterAppendEntry(q->w, q->dst, "bf16", sh, 2u, buf, bytes, false, 0.0f);
	sp_pack_arena_put(&g_sp_core_ar, buf);
	return ok;
}

#define SpRaonCols(w, ck, s, d, r, sc, c0, nc) \
	SpEmitCols(&(SpRaonSliceReq){ (w), (ck), (s), (d), (r), (sc), (c0), (nc), false })

static bool SpRaonOut(const SpRaonSliceReq *q)
{
	const SpTensorMeta *tm = 0;
	const uint8_t *raw = SpNeedFloatRaw(q->ckpt, q->src, (uint64_t)q->len, &tm);
	const uint64_t cnt64 = (uint64_t)q->d0 * (q->d1 != 0u ? q->d1 : 1u);
	const uint32_t cnt = (uint32_t)cnt64;
	float *buf = (raw != 0 && cnt64 <= UINT32_MAX)
		? (float *)sp_pack_arena_take(&g_sp_core_ar, (size_t)cnt * sizeof(float), true) : 0;
	if (buf == 0)
		return false;
	uint32_t avail = q->off < q->len ? (q->len - q->off) : 0u;
	if (avail > cnt)
		avail = cnt;
	for (uint32_t i = 0u; i < avail; ++i)
		buf[i] = SpLoadElementF32(raw, tm->dtype, (size_t)(q->off + i));
	const uint32_t sh[2] = { q->d0, q->d1 };
	const bool ok = SpWriterAppendEntry(
		q->w, q->dst, "f32", sh, q->d1 != 0u ? 2u : 1u, buf, (size_t)cnt * sizeof(float), false, 0.0f);
	sp_pack_arena_put(&g_sp_core_ar, buf);
	return ok;
}

#define SpRaonOutFlt(w, ck, s, d, se, off, d0, d1) \
	SpRaonOut(&(SpRaonSliceReq){ (w), (ck), (s), (d), (d0), (d1), (off), (se), false })

static bool SpTranspose(const SpRaonSliceReq *q)
{
	const SpTensorMeta *tm = 0;
	const uint8_t *raw = SpNeedFloatRaw(q->ckpt, q->src, (uint64_t)q->d0 * q->d1, &tm);
	const size_t eb = q->flag ? sizeof(uint16_t) : sizeof(float), tot = (size_t)q->d0 * q->d1;
	uint8_t *buf = raw != 0 ? (uint8_t *)sp_pack_arena_take(&g_sp_core_ar, tot * eb, false) : 0;
	if (buf == 0)
		return false;
	for (uint32_t r = 0u; r < q->d0; ++r)
		for (uint32_t c = 0u; c < q->d1; ++c) {
			const float v = SpLoadElementF32(raw, tm->dtype, (size_t)r * q->d1 + c);
			const size_t idx = (size_t)c * q->d0 + r;
			if (q->flag) {
				const uint16_t b = SpToBf(v);
				memcpy(buf + idx * sizeof(uint16_t), &b, sizeof(b));
			} else {
				memcpy(buf + idx * sizeof(float), &v, sizeof(v));
			}
		}
	const uint32_t sh[2] = { q->d1, q->d0 };
	const bool ok = SpWriterAppendEntry(q->w, q->dst, q->flag ? "bf16" : "f32", sh, 2u, buf, tot * eb, false, 0.0f);
	sp_pack_arena_put(&g_sp_core_ar, buf);
	return ok;
}

#define SpEmitTranspose(w, ck, s, d, sr, sc, bf) \
	SpTranspose(&(SpRaonSliceReq){ (w), (ck), (s), (d), (sr), (sc), 0u, 0u, (bf) })

typedef struct SpYarnReq {
	uint32_t rope_dim;
	double base;
	double orig;
	double fac;
	double bfast;
	double bslow;
	bool gate_gt1;
} SpYarnReq;

static double SpClampRange(double v, double lo, double hi)
{
	if (v < lo)
		return lo;
	return v > hi ? hi : v;
}

static bool SpYarnParamsOk(const SpYarnReq *y)
{
	if (y->rope_dim < 2u || (y->rope_dim % 2u) != 0u || y->rope_dim / 2u > 64u)
		return false;
	const bool p1 = isfinite(y->base) && y->base > 1.0 && isfinite(y->orig) && y->orig > 0.0;
	const bool p2 = isfinite(y->fac) && y->fac > 0.0 && isfinite(y->bfast) && y->bfast > 0.0;
	const bool p3 = isfinite(y->bslow) && y->bslow > 0.0 && y->bfast >= y->bslow;
	return p1 && p2 && p3;
}

static bool SpYarnFreq(const SpYarnReq *y, float out[64])
{
	if (!SpYarnParamsOk(y))
		return false;
	const uint32_t half = y->rope_dim / 2u;
	const double d = (double)y->rope_dim, pi2 = 6.28318530717958647692;
	const double lo = SpClampRange(floor(d * log(y->orig / (y->bfast * pi2)) / (2.0 * log(y->base))), 0.0, d - 1.0);
	double hi = SpClampRange(ceil(d * log(y->orig / (y->bslow * pi2)) / (2.0 * log(y->base))), 0.0, d - 1.0);
	if (hi <= lo)
		hi = lo + 0.001;
	for (uint32_t p = 0u; p < half; ++p) {
		const double inv = 1.0 / pow(y->base, (2.0 * (double)p) / d);
		const double ramp = SpClampRange(((double)p - lo) / (hi - lo), 0.0, 1.0);
		out[p] = (float)((!y->gate_gt1 || y->fac > 1.0) ? ((inv / y->fac) * ramp + inv * (1.0 - ramp)) : inv);
		if (!isfinite(out[p]))
			return false;
	}
	return true;
}

#define SpComputeYarnInvFreq(rd, b, o, f, bf, bs, g, out) \
	SpYarnFreq(&(SpYarnReq){ (rd), (b), (o), (f), (bf), (bs), (g) }, (out))

typedef struct SpMlaKvReq {
	SpRankWriter *w;
	const SpCheckpoint *ckpt;
	const char *w_name;
	const char *s_name;
	const char *dst_uk;
	const char *dst_uv;
	uint32_t heads;
	uint32_t h0;
	uint32_t lh;
	uint32_t qk_nope;
	uint32_t v_dim;
	uint32_t latent;
} SpMlaKvReq;

static void SpMlaFillHead(const SpMlaKvReq *q, const SpTensorMeta * const tms[2],
	const uint8_t * const raws[2], uint32_t h, uint16_t * const out[2])
{
	const uint32_t blk = SP_FP8_E4M3_GROUP, sc_c = (q->latent + blk - 1u) / blk;
	const uint32_t rb = (q->h0 + h) * (q->qk_nope + q->v_dim);
	for (uint32_t i = 0u; i < q->qk_nope; ++i)
		for (uint32_t j = 0u; j < q->latent; ++j) {
			float v = SpLoadElementF32(raws[0], tms[0]->dtype, (size_t)(rb + i) * q->latent + j);
			if (raws[1] != 0)
				v *= SpLoadElementF32(raws[1], tms[1]->dtype, (size_t)((rb + i) / blk) * sc_c + (j / blk));
			out[0][((size_t)h * q->latent + j) * q->qk_nope + i] = SpToBf(v);
		}
	for (uint32_t i = 0u; i < q->v_dim; ++i)
		for (uint32_t j = 0u; j < q->latent; ++j) {
			const uint32_t row = rb + q->qk_nope + i;
			float v = SpLoadElementF32(raws[0], tms[0]->dtype, (size_t)row * q->latent + j);
			if (raws[1] != 0)
				v *= SpLoadElementF32(raws[1], tms[1]->dtype, (size_t)(row / blk) * sc_c + (j / blk));
			out[1][((size_t)h * q->v_dim + i) * q->latent + j] = SpToBf(v);
		}
}

static bool SpMlaKv(const SpMlaKvReq *q)
{
	const SpTensorMeta *tw = SpNeedTensor(q->ckpt, q->w_name);
	const SpTensorMeta *ts = q->s_name != 0 ? SpFindTensor(q->ckpt, q->s_name) : 0;
	const uint32_t tot_r = q->heads * (q->qk_nope + q->v_dim);
	if (tw == 0 || q->h0 > q->heads || q->lh > q->heads - q->h0)
		return false;
	const uint8_t *wr = SpTensorTypedRaw(q->ckpt, tw, (uint64_t)tot_r * q->latent, q->s_name != 0);
	const uint8_t *sr = 0;
	if (wr == 0)
		return false;
	if (tw->dtype == SP_DTYPE_F8_E4M3) {
		const uint64_t sn = (uint64_t)((tot_r + 127u) / 128u) * ((q->latent + 127u) / 128u);
		sr = SpTensorTypedRaw(q->ckpt, ts, sn, false);
		if (sr == 0)
			return false;
	}
	const size_t un = (size_t)q->lh * q->latent * q->qk_nope, vn = (size_t)q->lh * q->v_dim * q->latent;
	uint16_t *uk = (uint16_t *)sp_pack_arena_take(&g_sp_core_ar, (un + vn) * 2u, false);
	if (uk == 0)
		return false;
	for (uint32_t h = 0u; h < q->lh; ++h)
		SpMlaFillHead(q, (const SpTensorMeta *[2]){ tw, ts },
			(const uint8_t *[2]){ wr, sr }, h, (uint16_t *[2]){ uk, uk + un });
	const uint32_t suk[3] = { q->lh, q->latent, q->qk_nope }, suv[3] = { q->lh, q->v_dim, q->latent };
	const bool ok = SpWriterAppendEntry(q->w, q->dst_uk, "bf16", suk, 3u, uk, un * 2u, false, 0.0f) &&
		SpWriterAppendEntry(q->w, q->dst_uv, "bf16", suv, 3u, uk + un, vn * 2u, false, 0.0f);
	sp_pack_arena_put(&g_sp_core_ar, uk);
	return ok;
}

#define SpEmitMlaKvB(w, ck, wn, sn, uk, uv, hd, h0, lh, qn, vd, lt) \
	SpMlaKv(&(SpMlaKvReq){ (w), (ck), (wn), (sn), (uk), (uv), (hd), (h0), (lh), (qn), (vd), (lt) })

static bool SpErnieMla(const SpMlaKvReq *q, const char *pfx)
{
	char wn[SP_NAME_CAP + 24], sn[SP_NAME_CAP + 24];
	snprintf(wn, sizeof(wn), "%s.weight", pfx);
	snprintf(sn, sizeof(sn), "%s.weight_scale_inv", pfx);
	if (SpFindTensor(q->ckpt, sn) == 0)
		snprintf(sn, sizeof(sn), "%s.weight_scale", pfx);
	SpMlaKvReq mq = *q;
	mq.w_name = wn;
	mq.s_name = sn;
	return SpMlaKv(&mq);
}

#define SpErnieKv(w, ck, pfx, uk, uv, hd, h0, lh, qn, vd, lt) \
	SpErnieMla(&(SpMlaKvReq){ (w), (ck), 0, 0, (uk), (uv), (hd), (h0), (lh), (qn), (vd), (lt) }, (pfx))
