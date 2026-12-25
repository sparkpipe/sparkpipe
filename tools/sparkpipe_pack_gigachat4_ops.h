#pragma once

typedef struct Gc4QkvzGeom
{
	uint32_t h;
	uint32_t rep;
	uint32_t ng_loc;
	uint32_t g0;
	uint32_t kd;
	uint32_t vd;
	uint32_t grp_r;
	uint32_t tot_r;
	uint32_t out_qk;
	uint32_t out_v;
	uint32_t out_r;
	uint32_t sc_c;
} Gc4QkvzGeom;

static void g_qkvz_geom(const Gc4Ctx *ctx, Gc4QkvzGeom *g)
{
	const SpGc4Cfg *c = ctx->cfg;
	g->h = c->hidden;
	g->rep = c->gdn_v_heads / c->gdn_k_heads;
	g->ng_loc = c->gdn_k_heads / ctx->tp;
	g->g0 = ctx->rank * g->ng_loc;
	g->kd = c->gdn_k_dim;
	g->vd = c->gdn_v_dim;
	g->grp_r = 2u * g->kd + 2u * g->rep * g->vd;
	g->tot_r = c->gdn_k_heads * g->grp_r;
	g->out_qk = g->ng_loc * g->kd;
	g->out_v = (c->gdn_v_heads / ctx->tp) * g->vd;
	g->out_r = 2u * g->out_qk + 2u * g->out_v;
	g->sc_c = (g->h + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
}

static bool g_qkvz_copy(const Gc4Ctx *ctx, const Gc4QkvzGeom *m,
	uint32_t l, uint8_t *wb, float *sb)
{
	char wn[SP_NAME_CAP];
	char sn[SP_NAME_CAP];
	snprintf(wn, sizeof(wn), "model.layers.%u.self_attn.in_proj_qkvz.weight", l);
	snprintf(sn, sizeof(sn),
		"model.layers.%u.self_attn.in_proj_qkvz.weight_scale_inv", l);
	bool ok = true;
	for (uint32_t g = 0u; ok && g < m->ng_loc; ++g) {
		const uint32_t sg = (m->g0 + g) * m->grp_r;
		const uint32_t oq = g * m->kd;
		const uint32_t ok_ = m->out_qk + g * m->kd;
		const uint32_t ov = 2u * m->out_qk + g * m->rep * m->vd;
		const uint32_t oz = 2u * m->out_qk + m->out_v + g * m->rep * m->vd;
		const uint32_t rv = m->rep * m->vd;
		ok = SpE55CopyFp8Slice(ctx->ckpt, wn, sn, m->tot_r, m->h,
			sg, m->kd, 0u, m->h, wb + (size_t)oq * m->h,
			sb + (size_t)oq * m->sc_c);
		ok = ok && SpE55CopyFp8Slice(ctx->ckpt, wn, sn, m->tot_r, m->h,
			sg + m->kd, m->kd, 0u, m->h, wb + (size_t)ok_ * m->h,
			sb + (size_t)ok_ * m->sc_c);
		ok = ok && SpE55CopyFp8Slice(ctx->ckpt, wn, sn, m->tot_r, m->h,
			sg + 2u * m->kd, rv, 0u, m->h, wb + (size_t)ov * m->h,
			sb + (size_t)ov * m->sc_c);
		ok = ok && SpE55CopyFp8Slice(ctx->ckpt, wn, sn, m->tot_r, m->h,
			sg + 2u * m->kd + rv, rv, 0u, m->h, wb + (size_t)oz * m->h,
			sb + (size_t)oz * m->sc_c);
	}
	return ok;
}

static bool g_qkvz_fp8(const Gc4Ctx *ctx, const Gc4QkvzGeom *m,
	uint32_t l)
{
	char dst[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	char dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(dst, sizeof(dst), "layers.%u.gdn_qkvz", l);
	snprintf(dsc, sizeof(dsc), "layers.%u.gdn_qkvz.scale", l);
	uint8_t *wb = (uint8_t *)gc4_alloc((size_t)m->out_r * m->h);
	float *sb = (float *)gc4_alloc((size_t)m->out_r * m->sc_c * sizeof(float));
	bool ok = wb != 0 && sb != 0 && g_qkvz_copy(ctx, m, l, wb, sb);
	uint32_t sh_w[2] = { m->out_r, m->h };
	uint32_t sh_s[2] = { m->out_r, m->sc_c };
	ok = ok && SpWriterAppendEntry(ctx->w, dst, "fp8_e4m3", sh_w, 2u, wb,
		(size_t)m->out_r * m->h, false, 0.0f);
	ok = ok && SpWriterAppendEntry(ctx->w, dsc, "f32", sh_s, 2u, sb,
		(size_t)m->out_r * m->sc_c * sizeof(float), false, 0.0f);
	gc4_free(wb);
	gc4_free(sb);
	return ok;
}

static bool g_qkvz_bf16(const Gc4Ctx *ctx, const Gc4QkvzGeom *m,
	uint32_t l)
{
	char wn[SP_NAME_CAP];
	char dst[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(wn, sizeof(wn), "model.layers.%u.self_attn.in_proj_qkvz.weight", l);
	snprintf(dst, sizeof(dst), "layers.%u.gdn_qkvz", l);
	uint16_t *bb = (uint16_t *)gc4_alloc(
		(size_t)m->out_r * m->h * sizeof(uint16_t));
	bool ok = bb != 0;
	for (uint32_t g = 0u; ok && g < m->ng_loc; ++g) {
		const uint32_t sg = (m->g0 + g) * m->grp_r;
		const uint32_t oq = g * m->kd;
		const uint32_t ok_ = m->out_qk + g * m->kd;
		const uint32_t ov = 2u * m->out_qk + g * m->rep * m->vd;
		const uint32_t oz = 2u * m->out_qk + m->out_v + g * m->rep * m->vd;
		const uint32_t rv = m->rep * m->vd;
		ok = SpR1CopyBf16Rows(ctx->ckpt, wn, m->tot_r, m->h, sg, m->kd,
			bb + (size_t)oq * m->h) &&
			SpR1CopyBf16Rows(ctx->ckpt, wn, m->tot_r, m->h, sg + m->kd, m->kd,
				bb + (size_t)ok_ * m->h) &&
			SpR1CopyBf16Rows(ctx->ckpt, wn, m->tot_r, m->h, sg + 2u * m->kd,
				rv, bb + (size_t)ov * m->h) &&
			SpR1CopyBf16Rows(ctx->ckpt, wn, m->tot_r, m->h,
				sg + 2u * m->kd + rv, rv, bb + (size_t)oz * m->h);
	}
	uint32_t sh_w[2] = { m->out_r, m->h };
	ok = ok && SpWriterAppendEntry(ctx->w, dst, "bf16", sh_w, 2u, bb,
		(size_t)m->out_r * m->h * sizeof(uint16_t), false, 0.0f);
	gc4_free(bb);
	return ok;
}

static bool g_emit_qkvz(const Gc4Ctx *ctx, uint32_t l)
{
	Gc4QkvzGeom m;
	g_qkvz_geom(ctx, &m);
	if (ctx->is_fp8) {
		return g_qkvz_fp8(ctx, &m, l);
	}
	return g_qkvz_bf16(ctx, &m, l);
}

static bool g_emit_gnorm(const Gc4Ctx *ctx, uint32_t l)
{
	const SpGc4Cfg *c = ctx->cfg;
	const uint32_t vd = c->gdn_v_dim;
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.norm.weight", l);
	const SpTensorMeta *tm = 0;
	const uint8_t *raw = SpNeedFloatRaw(ctx->ckpt, s, vd, &tm);
	if (raw == 0) {
		return false;
	}
	uint16_t *nw = (uint16_t *)gc4_alloc((size_t)vd * sizeof(uint16_t));
	if (nw == 0) {
		return false;
	}
	for (uint32_t i = 0u; i < vd; ++i) {
		nw[i] = SpF32ToBf16(
			SpLoadElementF32(raw, tm->dtype, i) * c->gdn_gate_scale);
	}
	uint32_t sh[1] = { vd };
	snprintf(d, sizeof(d), "layers.%u.gdn_norm", l);
	const bool ok = SpWriterAppendEntry(ctx->w, d, "bf16", sh, 1u, nw,
		(size_t)vd * sizeof(uint16_t), false, 0.0f);
	gc4_free(nw);
	return ok;
}

static bool g_emit_ba(const Gc4Ctx *ctx, uint32_t l)
{
	const SpGc4Cfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	const uint32_t ng = c->gdn_k_heads;
	const uint32_t nv = c->gdn_v_heads;
	const uint32_t rep = nv / ng;
	const uint32_t ng_loc = ng / ctx->tp;
	const uint32_t nv_loc = nv / ctx->tp;
	const uint32_t g0 = ctx->rank * ng_loc;
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	uint16_t *ba = (uint16_t *)gc4_alloc((size_t)2u * nv_loc * h * sizeof(uint16_t));
	bool ok = ba != 0;
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.in_proj_ba.weight", l);
	for (uint32_t g = 0u; ok && g < ng_loc; ++g) {
		const uint32_t sg = (g0 + g) * (2u * rep);
		ok = SpR1CopyBf16Rows(ctx->ckpt, s, 2u * nv, h, sg, rep,
			ba + (size_t)(g * rep) * h) &&
			SpR1CopyBf16Rows(ctx->ckpt, s, 2u * nv, h, sg + rep, rep,
				ba + (size_t)(nv_loc + g * rep) * h);
	}
	uint32_t sh_ba[2] = { 2u * nv_loc, h };
	snprintf(d, sizeof(d), "layers.%u.gdn_ba", l);
	ok = ok && SpWriterAppendEntry(ctx->w, d, "bf16", sh_ba, 2u, ba,
		(size_t)2u * nv_loc * h * sizeof(uint16_t), false, 0.0f);
	gc4_free(ba);
	return ok;
}

static bool g_emit_conv(const Gc4Ctx *ctx, uint32_t l)
{
	const SpGc4Cfg *c = ctx->cfg;
	const uint32_t ng = c->gdn_k_heads;
	const uint32_t nv = c->gdn_v_heads;
	const uint32_t ng_loc = ng / ctx->tp;
	const uint32_t nv_loc = nv / ctx->tp;
	const uint32_t g0 = ctx->rank * ng_loc;
	const uint32_t v0 = ctx->rank * nv_loc;
	const uint32_t kd = c->gdn_k_dim;
	const uint32_t vd = c->gdn_v_dim;
	const uint32_t tot_ch = 2u * ng * kd + nv * vd;
	const uint32_t loc_ch = 2u * ng_loc * kd + nv_loc * vd;
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	uint16_t *cv = (uint16_t *)gc4_alloc((size_t)loc_ch * c->gdn_conv * sizeof(uint16_t));
	bool ok = cv != 0;
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.conv1d.weight", l);
	ok = ok && SpR1CopyBf16Rows(ctx->ckpt, s, tot_ch, c->gdn_conv,
		g0 * kd, ng_loc * kd, cv) &&
		SpR1CopyBf16Rows(ctx->ckpt, s, tot_ch, c->gdn_conv,
			ng * kd + g0 * kd, ng_loc * kd,
			cv + (size_t)(ng_loc * kd) * c->gdn_conv) &&
		SpR1CopyBf16Rows(ctx->ckpt, s, tot_ch, c->gdn_conv,
			2u * ng * kd + v0 * vd, nv_loc * vd,
			cv + (size_t)(2u * ng_loc * kd) * c->gdn_conv);
	uint32_t sh_cv[2] = { loc_ch, c->gdn_conv };
	snprintf(d, sizeof(d), "layers.%u.gdn_conv", l);
	ok = ok && SpWriterAppendEntry(ctx->w, d, "bf16", sh_cv, 2u, cv,
		(size_t)loc_ch * c->gdn_conv * sizeof(uint16_t), false, 0.0f);
	gc4_free(cv);
	return ok;
}

static bool g_emit_misc(const Gc4Ctx *ctx, uint32_t l)
{
	const SpGc4Cfg *c = ctx->cfg;
	const uint32_t nv = c->gdn_v_heads;
	const uint32_t nv_loc = nv / ctx->tp;
	const uint32_t v0 = ctx->rank * nv_loc;
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	bool ok = g_emit_ba(ctx, l) && g_emit_conv(ctx, l);
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.A_log", l);
	snprintf(d, sizeof(d), "layers.%u.gdn_a_log", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s, d, nv, v0, nv_loc, 0u);
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.dt_bias", l);
	snprintf(d, sizeof(d), "layers.%u.gdn_dt_bias", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s, d, nv, v0, nv_loc, 0u);
	return ok && g_emit_gnorm(ctx, l);
}

static bool g_load_fp8(const Gc4Ctx *ctx, const Gc4ExpSpec *sp, float *fv)
{
	const uint32_t sc_c = (sp->in_d + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
	uint8_t *wb = (uint8_t *)gc4_alloc((size_t)sp->out_d * sp->in_d);
	float *sb = (float *)gc4_alloc((size_t)sp->out_d * sc_c * sizeof(float));
	bool ok = wb != 0 && sb != 0;
	char wn[SP_NAME_CAP];
	char sn[SP_NAME_CAP];
	for (uint32_t e = 0u; ok && e < sp->local_e; ++e) {
		snprintf(wn, sizeof(wn), "model.layers.%u.mlp.experts.%u.%s.weight",
			sp->layer, sp->exp0 + e, sp->part);
		snprintf(sn, sizeof(sn),
			"model.layers.%u.mlp.experts.%u.%s.weight_scale_inv",
			sp->layer, sp->exp0 + e, sp->part);
		ok = SpE55CopyFp8Slice(ctx->ckpt, wn, sn, sp->out_d, sp->in_d,
			0u, sp->out_d, 0u, sp->in_d, wb, sb);
		if (!ok) {
			break;
		}
		float *dst_e = fv + (size_t)e * sp->out_d * sp->in_d;
		for (uint32_t r = 0u; r < sp->out_d; ++r) {
			for (uint32_t col = 0u; col < sp->in_d; ++col) {
				const float wv = SpFp8E4M3ToF32(wb[(size_t)r * sp->in_d + col]);
				const float sv = sb[(size_t)r * sc_c + (col / SP_FP8_E4M3_GROUP)];
				dst_e[(size_t)r * sp->in_d + col] = wv * sv;
			}
		}
	}
	gc4_free(wb);
	gc4_free(sb);
	return ok;
}

static bool g_load_bf16(const Gc4Ctx *ctx, const Gc4ExpSpec *sp,
	float *fv)
{
	const size_t n_elem = (size_t)sp->out_d * sp->in_d;
	uint16_t *bb = (uint16_t *)gc4_alloc(n_elem * sizeof(uint16_t));
	bool ok = bb != 0;
	char wn[SP_NAME_CAP];
	for (uint32_t e = 0u; ok && e < sp->local_e; ++e) {
		snprintf(wn, sizeof(wn), "model.layers.%u.mlp.experts.%u.%s.weight",
			sp->layer, sp->exp0 + e, sp->part);
		ok = SpR1CopyBf16Rows(ctx->ckpt, wn, sp->out_d, sp->in_d,
			0u, sp->out_d, bb);
		for (size_t k = 0u; ok && k < n_elem; ++k) {
			fv[(size_t)e * n_elem + k] = SpBf16ToF32(bb[k]);
		}
	}
	gc4_free(bb);
	return ok;
}

static bool g_exp_nvfp4(const Gc4Ctx *ctx, const Gc4ExpSpec *sp)
{
	const size_t n_tot = (size_t)sp->local_e * sp->out_d * sp->in_d;
	float *fv = (float *)gc4_alloc(n_tot * sizeof(float));
	if (fv == 0) {
		return false;
	}
	bool ok = ctx->is_fp8
		? g_load_fp8(ctx, sp, fv)
		: g_load_bf16(ctx, sp, fv);
	ok = ok && SpEmitQuantF32(ctx->w, sp->dst, fv, sp->local_e, sp->out_d,
		sp->in_d, SPARK_WEIGHT_CODEC_NVFP4_E2M1, false);
	gc4_free(fv);
	return ok;
}

static bool g_exp_fp8(const Gc4Ctx *ctx, const Gc4ExpSpec *sp)
{
	const uint32_t sc_c = (sp->in_d + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
	const size_t w_tot = (size_t)sp->local_e * sp->out_d * sp->in_d;
	const size_t s_tot = (size_t)sp->local_e * sp->out_d * sc_c;
	uint8_t *wb = (uint8_t *)gc4_alloc(w_tot);
	float *sb = (float *)gc4_alloc(s_tot * sizeof(float));
	bool ok = wb != 0 && sb != 0;
	char wn[SP_NAME_CAP];
	char sn[SP_NAME_CAP];
	char dsc[SP_NAME_CAP];
	snprintf(dsc, sizeof(dsc), "%s.scale", sp->dst);
	for (uint32_t e = 0u; ok && e < sp->local_e; ++e) {
		snprintf(wn, sizeof(wn), "model.layers.%u.mlp.experts.%u.%s.weight",
			sp->layer, sp->exp0 + e, sp->part);
		snprintf(sn, sizeof(sn),
			"model.layers.%u.mlp.experts.%u.%s.weight_scale_inv",
			sp->layer, sp->exp0 + e, sp->part);
		ok = SpE55CopyFp8Slice(ctx->ckpt, wn, sn, sp->out_d, sp->in_d,
			0u, sp->out_d, 0u, sp->in_d,
			wb + (size_t)e * sp->out_d * sp->in_d,
			sb + (size_t)e * sp->out_d * sc_c);
	}
	uint32_t sh_w[3] = { sp->local_e, sp->out_d, sp->in_d };
	uint32_t sh_s[3] = { sp->local_e, sp->out_d, sc_c };
	ok = ok && SpWriterAppendEntry(ctx->w, sp->dst, "fp8_e4m3", sh_w, 3u,
		wb, w_tot, false, 0.0f);
	ok = ok && SpWriterAppendEntry(ctx->w, dsc, "f32", sh_s, 3u,
		sb, s_tot * sizeof(float), false, 0.0f);
	gc4_free(wb);
	gc4_free(sb);
	return ok;
}

static bool g_exp_bf16(const Gc4Ctx *ctx, const Gc4ExpSpec *sp)
{
	const size_t n_tot = (size_t)sp->local_e * sp->out_d * sp->in_d;
	uint16_t *bb = (uint16_t *)gc4_alloc(n_tot * sizeof(uint16_t));
	bool ok = bb != 0;
	char wn[SP_NAME_CAP];
	for (uint32_t e = 0u; ok && e < sp->local_e; ++e) {
		snprintf(wn, sizeof(wn), "model.layers.%u.mlp.experts.%u.%s.weight",
			sp->layer, sp->exp0 + e, sp->part);
		ok = SpR1CopyBf16Rows(ctx->ckpt, wn, sp->out_d, sp->in_d,
			0u, sp->out_d, bb + (size_t)e * sp->out_d * sp->in_d);
	}
	uint32_t sh_w[3] = { sp->local_e, sp->out_d, sp->in_d };
	ok = ok && SpWriterAppendEntry(ctx->w, sp->dst, "bf16", sh_w, 3u,
		bb, n_tot * sizeof(uint16_t), false, 0.0f);
	gc4_free(bb);
	return ok;
}

static bool g_emit_exp(const Gc4Ctx *ctx, const Gc4ExpSpec *sp)
{
	if (ctx->exp_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1) {
		return g_exp_nvfp4(ctx, sp);
	}
	if (ctx->is_fp8) {
		return g_exp_fp8(ctx, sp);
	}
	return g_exp_bf16(ctx, sp);
}

static bool g_exp_ext(SpRankWriter *w, const SpCheckpoint *ckpt,
	bool is_fp8, const Gc4ExpSpec *sp)
{
	const uint32_t codec = is_fp8
		? SPARK_WEIGHT_CODEC_FP8_E4M3 : SPARK_WEIGHT_CODEC_BF16;
	const Gc4Ctx ctx = { w, ckpt, 0, 0u, 1u, is_fp8, codec };
	return g_emit_exp(&ctx, sp);
}

#define SpGc4EmitExperts(w_, ckpt_, l_, part_, dst_, e0_, le_, od_, id_, fp8_) \
	g_exp_ext((w_), (ckpt_), (fp8_), \
		&(const Gc4ExpSpec){ (l_), (part_), (dst_), (e0_), (le_), (od_), (id_) })
