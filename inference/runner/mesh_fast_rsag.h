#pragma once

static inline uint64_t TpFastWireBytes(uint32_t blk, uint32_t sb, uint64_t e)
{
	return (e + (e / blk) * (uint64_t)sb + 7u) & ~UINT64_C(7);
}

static inline uint64_t TpFastWireHalf(uint32_t blk, uint32_t sb)
{
	return (SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES / (256u + (256u / blk) * (uint64_t)sb)) * 256u;
}

static inline uint32_t TpFastMxId(uint32_t blk, uint32_t sb, uint32_t op)
{
	static const uint32_t kIds[3][5] = {
		{ ALLREDUCESKL2_mesh_mxfp8_stage_b32_s1, ALLREDUCESKL2_mesh_mxfp8_rsag_combine_b32_s1_q0,
		  ALLREDUCESKL2_mesh_mxfp8_rsag_combine_b32_s1_q1, ALLREDUCESKL2_mesh_mxfp8_gather_expand_b32_s1,
		  ALLREDUCESKL2_mesh_mxfp8_reduce_out_b32_s1 },
		{ ALLREDUCESKL2_mesh_mxfp8_stage_b32_s2, ALLREDUCESKL2_mesh_mxfp8_rsag_combine_b32_s2_q0,
		  ALLREDUCESKL2_mesh_mxfp8_rsag_combine_b32_s2_q1, ALLREDUCESKL2_mesh_mxfp8_gather_expand_b32_s2,
		  ALLREDUCESKL2_mesh_mxfp8_reduce_out_b32_s2 },
		{ ALLREDUCESKL2_mesh_mxfp8_stage_b16_s2, ALLREDUCESKL2_mesh_mxfp8_rsag_combine_b16_s2_q0,
		  ALLREDUCESKL2_mesh_mxfp8_rsag_combine_b16_s2_q1, ALLREDUCESKL2_mesh_mxfp8_gather_expand_b16_s2,
		  ALLREDUCESKL2_mesh_mxfp8_reduce_out_b16_s2 }
	};
	uint32_t k = 2u;
	if (blk == 32u)
		k = sb == 1u ? 0u : 1u;
	return kIds[k][op];
}

static inline void TpFastCodecBlk(uint32_t k, uint32_t *b, uint32_t *s)
{
	*b = k <= SPARK_TP_MESH_WIRE_CODEC_FP8_B32 ? 32u : 16u;
	*s = k == SPARK_TP_MESH_WIRE_CODEC_MXFP8_B32 ? 1u : 2u;
}

#define TPF_MXS(c, id, gx, gy, stg, sb, loc, t0, s0, t1, s1, wb, rw, m0, m1) \
	TPF_LD(id, gx, gy, c, TPF_EC(c), TP_P(stg), TP_8(sb), TP_P(loc), TP_4((c)->hw.rank), \
		TP_8(t0), TP_8(s0), TP_8(t1), TP_8(s1), TP_8(wb), TP_8(rw), TP_4(m0), TP_4(m1))
#define TPF_MXE(c, id, sl, pf, res, out, beg, tot, f0, last) \
	TPF_LD(id, TpFastStripes(sl, (c)->hw.degree), (c)->hw.degree, c, TPF_B(c), TP_P((c)->hw.ctrl), \
		TP_4((c)->hw.rank), TP_4((c)->hw.degree), TP_8((c)->hw.timeout_ns), TP_P(pf), TP_4(res), \
		TP_P((uint16_t *)(out)), TP_8(beg), TP_8(tot), TP_8(sl), TP_4(f0), TP_4(f0), TP_4(last))
#define TPF_MXR(c, id, gx, gy, out, el, cb, cc, lag, cm, last) \
	TPF_LD(id, gx, gy, c, TPF_B(c), TP_P((c)->hw.ctrl), TP_4((c)->hw.degree), \
		TP_P((uint16_t *)(out)), TP_8(el), TP_8(cb), TP_8(cc), TP_4(lag), TP_4(cm), TP_4(last))

static inline SparkGpuError TpFastMxPipePub(const SparkTpFastCtx *c, const uint8_t *loc,
	const uint64_t g[3], const uint32_t p[5], uint64_t out_lr[2])
{
	uint64_t elems = g[0], beg = g[1], cnt = g[2], wb = TpFastWireBytes(p[0], p[1], cnt);
	uint32_t pub = p[2], scat = pub == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER ? 1u : 0u;
	uint64_t rw = TpFastRoute(SparkTpPeerMask(c->hw.degree, c->hw.rank),
		scat ? SPARK_WEIGHTD_MESH_ROUTE_PEER : 0u, scat ? wb : 0u);
	out_lr[0] = wb;
	out_lr[1] = rw;
	uint32_t fl = SPARK_TP_MESH_SHIP_GUARD | (p[3] ? SPARK_TP_MESH_PUBLISH_SHIP_PRIOR : 0u);
	SparkGpuError st = SparkTpMeshLaunchPublishGate(c->hw.stream, c->hw.req, c->hw.ctrl, fl, c->hw.timeout_ns);
	if (st != SPARK_GPU_SUCCESS)
		return st;
	uint32_t gth = pub == SPARK_TP_MESH_PIECE_PUBLISH_GATHER ? 1u : 0u;
	uint32_t gx = gth ? SparkTpMeshDirectBlocks(cnt, 1u) : SparkTpMeshPieceBlocks(cnt, c->hw.degree);
	return TPF_MXS(c, TpFastMxId(p[0], p[1], 0u), gx, gth ? 1u : c->hw.degree, (void *)c->hw.staging,
		(uint64_t)SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES, (const uint16_t *)loc + beg,
		elems, cnt, elems, cnt, wb, rw, gth ? 3u : 4u, p[4] ? 0u : 1u);
}

static inline SparkGpuError TpFastMxPipeComb(const SparkTpFastCtx *c, void *out,
	const uint64_t g[5], const uint32_t p[4], const uint64_t lr[2])
{
	uint64_t elems = g[0], chunks = g[1], launch = g[2], taken = g[3], w = g[4];
	uint32_t hp = p[3];
	uint32_t alag = (uint32_t)((hp ? launch : chunks) - 1u - taken);
	uint32_t clag = (uint32_t)((hp ? launch : chunks - 1u) - taken);
	uint64_t cb = taken * w, cc = SparkTpMin64(elems - cb, w);
	SparkGpuError st = SparkTpHwPieceArrive(&c->hw, alag, hp, lr[0], lr[1]);
	if (st != SPARK_GPU_SUCCESS)
		return st;
	uint32_t cg = p[2] == SPARK_TP_MESH_PIECE_COMBINE_GATHER ? 1u : 0u;
	uint32_t gx = cg ? SparkTpMeshPieceBlocks(cc, c->hw.degree) : SparkTpMeshDirectBlocks(cc, 1u);
	return TPF_MXR(c, TpFastMxId(p[0], p[1], 4u), gx, cg ? c->hw.degree : 1u, out,
		elems, cb, cc, clag, cg ? 2u : 1u, taken + 1u == chunks ? 1u : 0u);
}

static inline SparkGpuError TpFastMxPipeStep(const SparkTpFastCtx *c, const uint8_t *loc,
	void *out, uint64_t lr[5], const uint32_t p[4])
{
	uint64_t ln = lr[2], el = lr[3], ch = lr[4], w = TpFastWireHalf(p[0], p[1]);
	uint64_t tk = SparkTpMeshPipelineTaken(ln, SPARK_WEIGHTD_MESH_PIPELINE_DEPTH);
	uint32_t hp = ln < ch ? 1u : 0u, hc = tk != SPARK_TP_MESH_PIPELINE_NONE ? 1u : 0u;
	SparkGpuError st = hp ? TpFastMxPipePub(c, loc, (const uint64_t[3]){ el, ln * w, SparkTpMin64(el - ln * w, w) },
		(const uint32_t[5]){ p[0], p[1], p[2], (uint32_t)(ln != 0u), hc }, lr) : SPARK_GPU_SUCCESS;
	return (st == SPARK_GPU_SUCCESS && hc) ? TpFastMxPipeComb(c, out,
		(const uint64_t[5]){ el, ch, ln, tk, w }, (const uint32_t[4]){ p[0], p[1], p[3], hp }, lr) : st;
}

static inline SparkGpuError TpFastMxPipe(const SparkTpFastCtx *c, const uint8_t *loc,
	void *out, uint64_t elems, const uint32_t p[4])
{
	uint64_t w = TpFastWireHalf(p[0], p[1]), chunks = (elems + w - 1u) / w, lr[5] = { 0u, 0u, 0u, elems, chunks };
	if (c->hw.slot_bytes != SPARK_WEIGHTD_MESH_SLOT_BYTES)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if (c->hw.slots_per_rank != SPARK_WEIGHTD_MESH_SLOTS_PER_RANK || chunks < 3u)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	if (p[2] == SPARK_TP_MESH_PIECE_PUBLISH_SCATTER && !c->hw.staging)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	for (uint64_t ln = 0u; ln < chunks + SPARK_WEIGHTD_MESH_PIPELINE_DEPTH; ++ln) {
		SparkGpuError st = (lr[2] = ln, TpFastMxPipeStep(c, loc, out, lr, p));
		if (st != SPARK_GPU_SUCCESS)
			return st;
	}
	uint32_t pm = SparkTpPeerMask(c->hw.degree, c->hw.rank);
	uint64_t rw = TpFastRoute(pm, SPARK_WEIGHTD_MESH_ROUTE_FULL, 0u);
	SparkGpuError st = SparkTpHwPublishSingle(&c->hw, loc, SPARK_TP_MESH_PIPELINE_MARKER_BYTES, 0u,
		SPARK_TP_MESH_PIPELINE_MARKER_BYTES, rw, 1u, 1u, c->hw.req,
		SPARK_TP_MESH_SHIP_GUARD | SPARK_TP_MESH_PUBLISH_HALF, pm, c->hw.timeout_ns);
	return st != SPARK_GPU_SUCCESS ? st : SparkTpHwArrivalView(&c->hw, SPARK_TP_MESH_VIEW_HALF);
}

static inline SparkGpuError TpFastMxRsagFin(const SparkTpFastCtx *c, void *out,
	const uint64_t g[5], const uint32_t p[3])
{
	uint64_t first = SparkTpMin64((uint64_t)c->hw.rank * g[3], g[2]), db = g[4] ? TpFastWireBytes(p[0], p[1], g[4]) : 8u;
	uint64_t fr = TpFastRoute(SparkTpPeerMask(c->hw.degree, c->hw.rank), SPARK_WEIGHTD_MESH_ROUTE_FULL, 0u);
	SparkGpuError st = TPF_LD(TpFastMxId(p[0], p[1], p[2] ? 2u : 1u),
		SparkTpMeshDirectBlocks(g[4] ? g[4] : 1u, 1u), 1u, c,
		TPF_ERCD(c), TP_P((uint16_t *)out), TP_8(g[1] + first), TP_8(g[3]), TP_8(g[4]), TP_8(db), TP_8(fr));
	if (st != SPARK_GPU_SUCCESS)
		return st;
	uint32_t res = 0u;
	LmWeightPrefetchGroup *pf = LmWeightPrefetchSlot(c->hw.stream, &res);
	return TPF_MXE(c, TpFastMxId(p[0], p[1], 3u), g[3], pf, res, out, g[1], g[2], 1u, g[1] + g[2] == g[0] ? 1u : 0u);
}

static inline SparkGpuError TpFastMxRsagOne(const SparkTpFastCtx *c, const uint8_t *loc,
	void *out, const uint64_t g[3], const uint32_t p[3])
{
	uint64_t elems = g[0], beg = g[1], cnt = g[2];
	uint32_t blk = p[0], sb = p[1], p1q = p[2], pm = SparkTpPeerMask(c->hw.degree, c->hw.rank);
	uint64_t sl = ((cnt + c->hw.degree - 1u) / c->hw.degree + 31u) & ~UINT64_C(31);
	uint64_t span = SparkTpMin64(cnt - SparkTpMin64((uint64_t)c->hw.rank * sl, cnt), sl);
	uint64_t p1b = p1q ? TpFastWireBytes(blk, sb, sl) : (sl * 2u);
	if (!c->hw.staging || p1b > SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES ||
			p1b > c->hw.slot_bytes - SPARK_WEIGHTD_MESH_SLOT_TRAILER_BYTES)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	uint64_t pr = TpFastRoute(pm, SPARK_WEIGHTD_MESH_ROUTE_PEER, p1b);
	SparkGpuError st = SparkTpMeshLaunchPublishGate(c->hw.stream, c->hw.req, c->hw.ctrl,
		SPARK_TP_MESH_SHIP_GUARD, c->hw.timeout_ns);
	if (st != SPARK_GPU_SUCCESS)
		return st;
	if (p1q) {
		st = TPF_MXS(c, TpFastMxId(blk, sb, 0u), SparkTpMeshPieceBlocks(sl, c->hw.degree), c->hw.degree,
			(void *)c->hw.staging, (uint64_t)SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES,
			(const uint16_t *)loc + beg, cnt, sl, 0ull, sl, p1b, pr, 0u, 0u);
	} else {
		SparkTpGrid cg = SparkTpGrid3(SparkTpMeshCopyBlocks(sl, c->hw.degree), c->hw.degree, 1u);
		st = SparkTpHwRsagStage(&c->hw, cg, SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / 2u,
			(const uint16_t *)loc + beg, cnt, sl, p1b, pr);
	}
	if (st == SPARK_GPU_SUCCESS)
		st = SparkTpHwArrival(&c->hw);
	if (st != SPARK_GPU_SUCCESS)
		return st;
	return TpFastMxRsagFin(c, out, (const uint64_t[5]){ elems, beg, cnt, sl, span }, p);
}

static inline SparkGpuError TpFastMxRsag(const SparkTpFastCtx *c, uint32_t codec,
	const uint8_t *loc, void *out, uint64_t elems)
{
	uint32_t p1q = codec <= SPARK_TP_MESH_WIRE_CODEC_FP8_B16 ? 1u : 0u, blk = 16u, sb = 2u;
	TpFastCodecBlk(p1q ? codec : (codec - 3u), &blk, &sb);
	uint64_t cap = SparkTpMeshDirectPeerCapacity(c->hw.degree, SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES);
	for (uint64_t beg = 0u, cnt = 0u; beg < elems; beg += cnt) {
		cnt = SparkTpMin64(elems - beg, cap);
		SparkGpuError st = TpFastMxRsagOne(c, loc, out,
			(const uint64_t[3]){ elems, beg, cnt }, (const uint32_t[3]){ blk, sb, p1q });
		if (st != SPARK_GPU_SUCCESS)
			return st;
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError TpFastMxGatScat(const SparkTpFastCtx *c, const uint8_t *loc,
	void *out, uint64_t elems, const uint32_t cs[2])
{
	uint32_t kd = cs[0], scat = cs[1], blk = 16u, sb = 2u;
	if (!scat && kd > SPARK_TP_MESH_WIRE_CODEC_FP8_B16)
		kd -= 3u;
	TpFastCodecBlk(kd, &blk, &sb);
	uint64_t seg = elems / c->hw.degree;
	if (seg > 2u * TpFastWireHalf(blk, sb))
		return TpFastMxPipe(c, loc, out, seg, (const uint32_t[4]){ blk, sb,
			scat ? SPARK_TP_MESH_PIECE_PUBLISH_SCATTER : SPARK_TP_MESH_PIECE_PUBLISH_GATHER,
			scat ? SPARK_TP_MESH_PIECE_COMBINE_SUM : SPARK_TP_MESH_PIECE_COMBINE_GATHER });
	uint64_t wb = TpFastWireBytes(blk, sb, seg);
	uint64_t rw = TpFastRoute(SparkTpPeerMask(c->hw.degree, c->hw.rank),
		scat ? SPARK_WEIGHTD_MESH_ROUTE_PEER : 0u, scat ? wb : 0u);
	SparkGpuError st = SparkTpMeshLaunchPublishGate(c->hw.stream, c->hw.req, c->hw.ctrl,
		SPARK_TP_MESH_SHIP_GUARD, c->hw.timeout_ns);
	if (st != SPARK_GPU_SUCCESS)
		return st;
	if (!scat) {
		st = TPF_MXS(c, TpFastMxId(blk, sb, 0u), SparkTpMeshDirectBlocks(seg, 1u), 1u,
			0, 0ull, (const uint16_t *)loc, seg, seg, 0ull, seg, wb, rw, 2u, 0u);
		if (st != SPARK_GPU_SUCCESS)
			return st;
		uint32_t res = 0u;
		LmWeightPrefetchGroup *pf = LmWeightPrefetchSlot(c->hw.stream, &res);
		return TPF_MXE(c, TpFastMxId(blk, sb, 3u), seg, pf, res, out, 0ull, elems, 0u, 1u);
	}
	st = TPF_MXS(c, TpFastMxId(blk, sb, 0u), SparkTpMeshPieceBlocks(seg, c->hw.degree), c->hw.degree,
		(void *)c->hw.staging, (uint64_t)SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES,
		(const uint16_t *)loc, elems, seg, seg, seg, wb, rw, 1u, 0u);
	if (st == SPARK_GPU_SUCCESS)
		st = SparkTpHwArrival(&c->hw);
	return st != SPARK_GPU_SUCCESS ? st : TPF_MXR(c, TpFastMxId(blk, sb, 4u),
		SparkTpMeshDirectBlocks(seg, 1u), 1u, out, 0ull, 0ull, seg, 0u, 0u, 1u);
}

#undef TPF_MXS
#undef TPF_MXE
#undef TPF_MXR

#define TPF_2DRP(c, h, se, rb, src, out, ph, off, sp, sub, b0, b1, rw) \
	TPF_LT(ALLREDUCESKL2_mesh_fast_2d_reduce_publish, rb, 1u, c, TPF_ERC(c), \
		TP_P((uint16_t *)(c)->hw.staging), TP_8(se), TP_P(src), TP_P((uint16_t *)(out)), \
		TP_P((void *)(c)->mbox), TP_4((c)->hw.rank), TP_4(ph), TP_8(off), TP_8(sp), \
		TP_8(sub), TP_8(b0), TP_8(b1), TP_8(rw), TP_8((c)->hw.timeout_ns), TPF_H(h))
#define TPF_2DG(c, h, out, ph, beg, cnt, off, sp, db, rw, pf, res, last) \
	TPF_LT(ALLREDUCESKL2_mesh_fast_2d_gather, TpFastStripes(sp, 4u), 4u, c, TPF_ERC(c), \
		TP_P((uint16_t *)(out)), TP_P((void *)(c)->mbox), TP_4((c)->hw.rank), TP_4(ph), \
		TP_8(beg), TP_8(cnt), TP_8(off), TP_8(sp), TP_8(db), TP_8(rw), \
		TP_8((c)->hw.timeout_ns), TP_P(pf), TP_4(res), TP_4(last), TPF_H(h))

static inline SparkGpuError TpFast2dGather(const SparkTpFastCtx *c, void *out,
	const uint64_t g[5], uint64_t cdb, uint32_t rm)
{
	SparkTpFastHyb h = TpFastHybGet(&c->hw);
	SparkGpuError st = TPF_2DG(c, h, out, 0u, g[1], g[2], g[3], g[4], cdb,
		TpFastRoute(rm, SPARK_WEIGHTD_MESH_ROUTE_FULL, 0u), 0, 0u, 0u);
	if (st != SPARK_GPU_SUCCESS)
		return st;
	uint32_t res = 0u;
	LmWeightPrefetchGroup *pf = LmWeightPrefetchSlot(c->hw.stream, &res);
	return TPF_2DG(c, h, out, 1u, g[1], g[2], 0ull, 4u * g[4], 0ull, 0ull, pf, res, g[1] + g[2] == g[0] ? 1u : 0u);
}

static inline SparkGpuError TpFast2dStage(const SparkTpFastCtx *c, const uint16_t *src,
	const uint64_t g[3], uint32_t rm)
{
	SparkTpFastHyb h = TpFastHybGet(&c->hw);
	uint32_t sm = SparkTpMeshMultiprocessors(), mst = sm / 3u ? sm / 3u : 1u;
	uint64_t cb = g[1] * 2u, rw = TpFastRoute(rm, SPARK_WEIGHTD_MESH_ROUTE_PEER, cb);
	return TPF_LT(ALLREDUCESKL2_mesh_fast_2d_stage, TpFastClampBlk(cb, 32768u, mst), 3u, c,
		TPF_ERC(c), TP_P((uint16_t *)c->hw.staging), TP_8(g[2]), TP_P(src), TP_P((void *)c->mbox),
		TP_4(c->hw.rank), TP_8(g[0]), TP_8(g[1]), TP_8(cb), TP_8(rw), TP_8(c->hw.timeout_ns), TPF_H(h));
}

static inline SparkGpuError TpFast2dChunk(const SparkTpFastCtx *c, const uint8_t *loc,
	void *out, const uint64_t s[3])
{
	uint64_t tot = s[0], beg = s[1], cnt = s[2];
	uint64_t sub = ((cnt + 15u) / 16u + 7u) & ~UINT64_C(7), cs = 4u * sub;
	uint64_t se = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / 2u, cb = cs * 2u, sb = sub * 2u;
	if (!c->hw.staging || cs > se || cb > c->hw.slot_bytes - SPARK_WEIGHTD_MESH_SLOT_TRAILER_BYTES)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	SparkTpFastHyb h = TpFastHybGet(&c->hw);
	uint32_t row = c->hw.rank >> 2u, col = c->hw.rank & 3u, bit = 1u << c->hw.rank;
	uint32_t rm = (0xfu << (row << 2u)) & ~bit, cm = (0x1111u << col) & ~bit;
	uint64_t cf = SparkTpMin64((uint64_t)col * cs, cnt), csp = SparkTpMin64(cnt - cf, cs);
	uint64_t sf = SparkTpMin64(cf + (uint64_t)row * sub, cnt), ssp = SparkTpMin64(cnt - sf, sub);
	uint32_t sm = SparkTpMeshMultiprocessors(), rcap = sm < 8u ? sm : 8u;
	SparkGpuError st = TpFast2dStage(c, (const uint16_t *)loc + beg, (const uint64_t[3]){ cnt, cs, se }, rm);
	if (st == SPARK_GPU_SUCCESS)
		st = TPF_2DRP(c, h, se, TpFastClampBlk(csp / 16u, SPARK_TP_MESH_THREADS, rcap),
			(const uint16_t *)loc + beg + cf, out, 0u, beg + cf, csp, sub, cb, sb,
			TpFastRoute(cm, SPARK_WEIGHTD_MESH_ROUTE_PEER, sb));
	if (st == SPARK_GPU_SUCCESS)
		st = TPF_2DRP(c, h, se, TpFastClampBlk(ssp / 16u, SPARK_TP_MESH_THREADS, rcap),
			(const uint16_t *)out + beg + sf, out, 1u, beg + sf, ssp, sub, sb, TpFastDb8(ssp),
			TpFastRoute(cm, SPARK_WEIGHTD_MESH_ROUTE_FULL, 0u));
	return st != SPARK_GPU_SUCCESS ? st : TpFast2dGather(c, out,
		(const uint64_t[5]){ tot, beg, cnt, cf, sub }, TpFastDb8(csp), rm);
}

static inline SparkGpuError TpFastRsagFused(const SparkTpFastCtx *c, const uint8_t *loc,
	void *out, const uint64_t s[5], LmWeightPrefetchGroup *pf)
{
	uint64_t loc_e = s[0], beg = s[1], cnt = s[2], sl = s[3], res = s[4];
	uint64_t se = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / 2u, in_b = sl * 2u;
	uint64_t first = SparkTpMin64((uint64_t)c->hw.rank * sl, cnt), span = SparkTpMin64(cnt - first, sl);
	uint32_t pm = SparkTpPeerMask(c->hw.degree, c->hw.rank), last = beg + cnt == loc_e ? 1u : 0u;
	SparkTpFastHyb h = TpFastHybGet(&c->hw);
	SparkTpMeshArEpilogue ep = (!beg && cnt == loc_e) ?
		SparkTpMeshArEpilogueTake(c->hw.stream, cnt, sl, 0u) : TpFastEpZero();
	uint32_t fl = (c->hw.degree & 0xffu) | ((c->hw.rank & 0xffu) << 8u) | ((h.band & 0xffu) << 16u) |
		(((uint32_t)res & 1u) << 24u) | (last << 25u) | ((ep.kind & 3u) << 26u);
	return TPF_L(ALLREDUCESKL2_mesh_fast_rsag_fused, 1u, 1u, SPARK_TP_MESH_FAST_FUSED_THREADS, c->hw.stream,
		TPF_ERC(c), TP_P((uint16_t *)c->hw.staging), TP_8(se), TP_P((const uint16_t *)loc),
		TP_P((uint16_t *)out), TP_4(fl), TP_8(beg), TP_8(cnt), TP_8(sl), TP_8(first), TP_8(span),
		TP_8(in_b), TP_8(TpFastRoute(pm, SPARK_WEIGHTD_MESH_ROUTE_PEER, in_b)), TP_8(TpFastDb8(span)),
		TP_8(TpFastRoute(pm, SPARK_WEIGHTD_MESH_ROUTE_FULL, 0u)), TP_8(c->hw.timeout_ns),
		TP_P(pf), TPF_HEP(h, ep));
}

static inline SparkGpuError TpFastPeerRsagFin(const SparkTpFastCtx *c, const void *chk_l,
	void *out, const uint64_t g[5], uint32_t srok)
{
	uint64_t loc_e = g[0], beg = g[1], cnt = g[2], sl = g[3], span = g[4], db = TpFastDb8(span);
	uint64_t first = SparkTpMin64((uint64_t)c->hw.rank * sl, cnt);
	uint64_t fr = TpFastRoute(SparkTpPeerMask(c->hw.degree, c->hw.rank), SPARK_WEIGHTD_MESH_ROUTE_FULL, 0u);
	SparkGpuError st;
	if (srok) {
		st = TpFastStreamCore(c, chk_l, (uint16_t *)out,
			(const uint64_t[5]){ span, beg + first, sl * 2u, db, fr }, 1u);
	} else {
		SparkTpFastHyb h = TpFastHybGet(&c->hw);
		st = SparkTpHwArrival(&c->hw);
		if (st == SPARK_GPU_SUCCESS)
			st = TPF_LD(ALLREDUCESKL2_mesh_fast_rsag_wide_reduce_publish,
				SparkTpMeshDirectBlocks(span ? span : 1u, 1u), 1u, c,
				TPF_ERCD(c), TP_P((uint16_t *)out), TP_8(beg), TP_8(first),
				TP_8(span), TP_8(db), TP_8(fr), TPF_H(h));
	}
	return st != SPARK_GPU_SUCCESS ? st : TpFastWideGather(c, 0, (uint16_t *)out,
		(const uint64_t[3]){ beg, cnt, sl }, (const uint32_t[3]){ 1u, 1u, beg + cnt == loc_e ? 1u : 0u });
}

static inline SparkGpuError TpFastPeerRsag(const SparkTpFastCtx *c, const uint8_t *loc,
	void *out, const uint64_t s[3], uint32_t stage)
{
	uint64_t loc_e = s[0], beg = s[1], cnt = s[2], sl = SparkTpMeshRsagSlice(cnt, c->hw.degree);
	uint64_t se = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / 2u, in_b = sl * 2u;
	if (!c->hw.staging || sl > se)
		return SPARK_GPU_ERROR_INVALID_VALUE;
	uint64_t first = SparkTpMin64((uint64_t)c->hw.rank * sl, cnt), span = SparkTpMin64(cnt - first, sl);
	const uint16_t *ol = (const uint16_t *)loc + beg + first, *os = (const uint16_t *)out + beg + first;
	const void *chk_l = stage == SPARK_TP_MESH_STAGE_ALL ? ol : 0;
	uint32_t res = 0u, pm = SparkTpPeerMask(c->hw.degree, c->hw.rank);
	LmWeightPrefetchGroup *pf = LmWeightPrefetchSlot(c->hw.stream, &res);
	bool f_ok = stage == SPARK_TP_MESH_STAGE_ALL && cnt <= SPARK_TP_MESH_FAST_RSAG_FUSED_MAX_ELEMENTS;
	if (f_ok && in_b + 8u <= SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES && in_b <= c->hw.slot_bytes - 16u &&
			TpFastAlign16(&c->hw, span, os, ol))
		return TpFastRsagFused(c, loc, out, (const uint64_t[5]){ loc_e, beg, cnt, sl, res }, pf);
	uint32_t pfb = (uint32_t)(stage != SPARK_TP_MESH_STAGE_ALL || pf != 0);
	uint32_t srok = (uint32_t)(span <= SPARK_TP_MESH_FAST_RSAG_STREAM_SPAN_MAX &&
		TpFastAlign16(&c->hw, span, os, chk_l) &&
		TpFastCanStream(span, TpFastWide256(&c->hw, span, os, chk_l), pfb));
	SparkGpuError st = SPARK_GPU_SUCCESS;
	if (stage != SPARK_TP_MESH_STAGE_COMPLETE) {
		uint32_t cs = !(stage == SPARK_TP_MESH_STAGE_ALL && srok);
		uint64_t pr = TpFastRoute(pm, SPARK_WEIGHTD_MESH_ROUTE_PEER, in_b);
		st = TpFastPeerStage(c, (const uint16_t *)loc + beg,
			(const uint64_t[6]){ se, cnt, 0u, sl, in_b, pr }, (const uint32_t[3]){ 1u, cs, srok });
		if (st != SPARK_GPU_SUCCESS || stage == SPARK_TP_MESH_STAGE_PUBLISH)
			return st;
	}
	return TpFastPeerRsagFin(c, chk_l, out, (const uint64_t[5]){ loc_e, beg, cnt, sl, span }, srok);
}

#undef TPF_2DRP
#undef TPF_2DG
