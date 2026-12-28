#pragma once

typedef struct Gc4QkvzGeom
{
	size_t w_bytes, sc_bytes;
	uint32_t h, rep, ng_loc, nv_loc, g0, kd, vd, grp_r, tot_r, sc_c;
} Gc4QkvzGeom;

static bool g_qkvz_geom(const Gc4Ctx *ctx, Gc4QkvzGeom *g)
{
	const SpGc4Cfg *c = ctx ? ctx->cfg : 0;
	if (!c || !c->gdn_k_heads || !ctx->tp)
		return false;
	g->h = c->hidden;
	g->rep = c->gdn_v_heads / c->gdn_k_heads;
	g->ng_loc = c->gdn_k_heads / ctx->tp;
	g->nv_loc = c->gdn_v_heads / ctx->tp;
	g->g0 = ctx->rank * g->ng_loc;
	g->kd = c->gdn_k_dim;
	g->vd = c->gdn_v_dim;
	g->grp_r = 2u * (g->kd + g->rep * g->vd);
	g->tot_r = c->gdn_k_heads * g->grp_r;
	g->sc_c = (g->h + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
	uint32_t out_r = 2u * (g->ng_loc * g->kd + g->nv_loc * g->vd);
	g->w_bytes = (size_t)out_r * g->h;
	g->sc_bytes = (size_t)out_r * g->sc_c * sizeof(float);
	return true;
}

static bool g_qkvz_copy(const Gc4Ctx *ctx, const Gc4QkvzGeom *m,
	uint32_t l, uint8_t *wb, float *sb)
{
	char wn[SP_NAME_CAP], sn[SP_NAME_CAP];
	snprintf(wn, sizeof(wn), "model.layers.%u.self_attn.in_proj_qkvz.weight", l);
	snprintf(sn, sizeof(sn), "model.layers.%u.self_attn.in_proj_qkvz.weight_scale_inv", l);
	uint32_t out_qk = m->ng_loc * m->kd, out_v = m->nv_loc * m->vd, rv = m->rep * m->vd;
	bool ok = true;
	for (uint32_t g = 0u; ok && g < m->ng_loc; ++g) {
		uint32_t sg = (m->g0 + g) * m->grp_r, oq = g * m->kd;
		uint32_t ok_ = out_qk + oq, ov = 2u * out_qk + g * rv, oz = ov + out_v;
		ok = SpE55CopyFp8Slice(ctx->ckpt, wn, sn, m->tot_r, m->h,
			sg, m->kd, 0u, m->h, wb + (size_t)oq * m->h, sb + (size_t)oq * m->sc_c) &&
			SpE55CopyFp8Slice(ctx->ckpt, wn, sn, m->tot_r, m->h,
				sg + m->kd, m->kd, 0u, m->h, wb + (size_t)ok_ * m->h, sb + (size_t)ok_ * m->sc_c) &&
			SpE55CopyFp8Slice(ctx->ckpt, wn, sn, m->tot_r, m->h,
				sg + 2u * m->kd, rv, 0u, m->h, wb + (size_t)ov * m->h, sb + (size_t)ov * m->sc_c) &&
			SpE55CopyFp8Slice(ctx->ckpt, wn, sn, m->tot_r, m->h,
				sg + 2u * m->kd + rv, rv, 0u, m->h, wb + (size_t)oz * m->h, sb + (size_t)oz * m->sc_c);
	}
	return ok;
}

static bool g_qkvz_fp8(const Gc4Ctx *ctx, const Gc4QkvzGeom *m, uint32_t l)
{
	char dst[SPARK_NAMED_PACK_MAX_NAME_BYTES], dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(dst, sizeof(dst), "layers.%u.gdn_qkvz", l);
	snprintf(dsc, sizeof(dsc), "layers.%u.gdn_qkvz.scale", l);
	size_t w_al = (m->w_bytes + 15u) & ~(size_t)15u;
	uint8_t *wb = (uint8_t *)gc4_ws_pool(ctx->ws, w_al + m->sc_bytes);
	float *sb = wb ? (float *)(wb + w_al) : 0;
	uint32_t out_r = 2u * (m->ng_loc * m->kd + m->nv_loc * m->vd);
	uint32_t sh_w[2] = { out_r, m->h }, sh_s[2] = { out_r, m->sc_c };
	return wb && g_qkvz_copy(ctx, m, l, wb, sb) &&
		SpWriterAppendEntry(ctx->w, dst, "fp8_e4m3", sh_w, 2u, wb, m->w_bytes, false, 0.0f) &&
		SpWriterAppendEntry(ctx->w, dsc, "f32", sh_s, 2u, sb, m->sc_bytes, false, 0.0f);
}

static bool g_qkvz_bf16(const Gc4Ctx *ctx, const Gc4QkvzGeom *m, uint32_t l)
{
	char wn[SP_NAME_CAP], dst[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(wn, sizeof(wn), "model.layers.%u.self_attn.in_proj_qkvz.weight", l);
	snprintf(dst, sizeof(dst), "layers.%u.gdn_qkvz", l);
	uint16_t *bb = (uint16_t *)gc4_ws_pool(ctx->ws, m->w_bytes * sizeof(uint16_t));
	uint32_t out_qk = m->ng_loc * m->kd, out_v = m->nv_loc * m->vd, rv = m->rep * m->vd;
	bool ok = bb != 0;
	for (uint32_t g = 0u; ok && g < m->ng_loc; ++g) {
		uint32_t sg = (m->g0 + g) * m->grp_r, oq = g * m->kd;
		uint32_t ok_ = out_qk + oq, ov = 2u * out_qk + g * rv, oz = ov + out_v;
		ok = SpR1CopyBf16Rows(ctx->ckpt, wn, m->tot_r, m->h, sg, m->kd, bb + (size_t)oq * m->h) &&
			SpR1CopyBf16Rows(ctx->ckpt, wn, m->tot_r, m->h, sg + m->kd, m->kd, bb + (size_t)ok_ * m->h) &&
			SpR1CopyBf16Rows(ctx->ckpt, wn, m->tot_r, m->h, sg + 2u * m->kd, rv, bb + (size_t)ov * m->h) &&
			SpR1CopyBf16Rows(ctx->ckpt, wn, m->tot_r, m->h, sg + 2u * m->kd + rv, rv, bb + (size_t)oz * m->h);
	}
	uint32_t sh_w[2] = { 2u * (out_qk + out_v), m->h };
	return ok && SpWriterAppendEntry(ctx->w, dst, "bf16", sh_w, 2u, bb,
		m->w_bytes * sizeof(uint16_t), false, 0.0f);
}

static bool g_emit_qkvz(const Gc4Ctx *ctx, uint32_t l)
{
	Gc4QkvzGeom m;
	if (!g_qkvz_geom(ctx, &m))
		return false;
	return ctx->is_fp8 ? g_qkvz_fp8(ctx, &m, l) : g_qkvz_bf16(ctx, &m, l);
}

static bool g_emit_gnorm(const Gc4Ctx *ctx, uint32_t l)
{
	const SpGc4Cfg *c = ctx->cfg;
	uint32_t vd = c->gdn_v_dim;
	char s[SP_NAME_CAP], d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.norm.weight", l);
	const SpTensorMeta *tm = 0;
	const uint8_t *raw = SpNeedFloatRaw(ctx->ckpt, s, vd, &tm);
	uint16_t *nw = raw ? (uint16_t *)gc4_ws_pool(ctx->ws, (size_t)vd * sizeof(uint16_t)) : 0;
	if (!nw)
		return false;
	for (uint32_t i = 0u; i < vd; ++i)
		nw[i] = SpF32ToBf16(SpLoadElementF32(raw, tm->dtype, i) * c->gdn_gate_scale);
	uint32_t sh[1] = { vd };
	snprintf(d, sizeof(d), "layers.%u.gdn_norm", l);
	return SpWriterAppendEntry(ctx->w, d, "bf16", sh, 1u, nw,
		(size_t)vd * sizeof(uint16_t), false, 0.0f);
}

static bool g_emit_ba(const Gc4Ctx *ctx, uint32_t l)
{
	const SpGc4Cfg *c = ctx->cfg;
	if (!c || !c->gdn_k_heads || !ctx->tp)
		return false;
	uint32_t h = c->hidden, ng = c->gdn_k_heads, nv = c->gdn_v_heads;
	uint32_t rep = nv / ng, ng_loc = ng / ctx->tp, nv_loc = nv / ctx->tp, g0 = ctx->rank * ng_loc;
	char s[SP_NAME_CAP], d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	size_t bytes = (size_t)2u * nv_loc * h * sizeof(uint16_t);
	uint16_t *ba = (uint16_t *)gc4_ws_pool(ctx->ws, bytes);
	bool ok = ba != 0;
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.in_proj_ba.weight", l);
	for (uint32_t g = 0u; ok && g < ng_loc; ++g) {
		uint32_t sg = (g0 + g) * (2u * rep);
		ok = SpR1CopyBf16Rows(ctx->ckpt, s, 2u * nv, h, sg, rep, ba + (size_t)(g * rep) * h) &&
			SpR1CopyBf16Rows(ctx->ckpt, s, 2u * nv, h, sg + rep, rep, ba + (size_t)(nv_loc + g * rep) * h);
	}
	uint32_t sh_ba[2] = { 2u * nv_loc, h };
	snprintf(d, sizeof(d), "layers.%u.gdn_ba", l);
	return ok && SpWriterAppendEntry(ctx->w, d, "bf16", sh_ba, 2u, ba, bytes, false, 0.0f);
}

static bool g_emit_conv(const Gc4Ctx *ctx, uint32_t l)
{
	const SpGc4Cfg *c = ctx->cfg;
	if (!c || !ctx->tp)
		return false;
	uint32_t ng = c->gdn_k_heads, nv = c->gdn_v_heads, ng_loc = ng / ctx->tp, nv_loc = nv / ctx->tp;
	uint32_t g0 = ctx->rank * ng_loc, v0 = ctx->rank * nv_loc, kd = c->gdn_k_dim, vd = c->gdn_v_dim;
	uint32_t tot_ch = 2u * ng * kd + nv * vd, loc_ch = 2u * ng_loc * kd + nv_loc * vd;
	char s[SP_NAME_CAP], d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	size_t bytes = (size_t)loc_ch * c->gdn_conv * sizeof(uint16_t);
	uint16_t *cv = (uint16_t *)gc4_ws_pool(ctx->ws, bytes);
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.conv1d.weight", l);
	uint32_t sh_cv[2] = { loc_ch, c->gdn_conv };
	snprintf(d, sizeof(d), "layers.%u.gdn_conv", l);
	return cv &&
		SpR1CopyBf16Rows(ctx->ckpt, s, tot_ch, c->gdn_conv, g0 * kd, ng_loc * kd, cv) &&
		SpR1CopyBf16Rows(ctx->ckpt, s, tot_ch, c->gdn_conv, ng * kd + g0 * kd, ng_loc * kd,
			cv + (size_t)(ng_loc * kd) * c->gdn_conv) &&
		SpR1CopyBf16Rows(ctx->ckpt, s, tot_ch, c->gdn_conv, 2u * ng * kd + v0 * vd, nv_loc * vd,
			cv + (size_t)(2u * ng_loc * kd) * c->gdn_conv) &&
		SpWriterAppendEntry(ctx->w, d, "bf16", sh_cv, 2u, cv, bytes, false, 0.0f);
}

static bool g_emit_misc(const Gc4Ctx *ctx, uint32_t l)
{
	const SpGc4Cfg *c = ctx->cfg;
	if (!c || !ctx->tp)
		return false;
	uint32_t nv = c->gdn_v_heads, nv_loc = nv / ctx->tp, v0 = ctx->rank * nv_loc;
	char s[SP_NAME_CAP], d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	bool ok = g_emit_ba(ctx, l) && g_emit_conv(ctx, l);
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.A_log", l);
	snprintf(d, sizeof(d), "layers.%u.gdn_a_log", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s, d, nv, v0, nv_loc, 0u);
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.dt_bias", l);
	snprintf(d, sizeof(d), "layers.%u.gdn_dt_bias", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s, d, nv, v0, nv_loc, 0u);
	return ok && g_emit_gnorm(ctx, l);
}

static bool g_load_fp8(const Gc4Ctx *ctx, const Gc4ExpSpec *sp, float *fv, uint8_t *scratch)
{
	uint32_t sc_c = (sp->in_d + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
	size_t w_al = (((size_t)sp->out_d * sp->in_d) + 15u) & ~(size_t)15u;
	uint8_t *wb = scratch;
	float *sb = (float *)(scratch + w_al);
	char wn[SP_NAME_CAP], sn[SP_NAME_CAP];
	for (uint32_t e = 0u; e < sp->local_e; ++e) {
		snprintf(wn, sizeof(wn), "model.layers.%u.mlp.experts.%u.%s.weight",
			sp->layer, sp->exp0 + e, sp->part);
		snprintf(sn, sizeof(sn), "model.layers.%u.mlp.experts.%u.%s.weight_scale_inv",
			sp->layer, sp->exp0 + e, sp->part);
		if (!SpE55CopyFp8Slice(ctx->ckpt, wn, sn, sp->out_d, sp->in_d,
			0u, sp->out_d, 0u, sp->in_d, wb, sb))
			return false;
		float *dst_e = fv + (size_t)e * sp->out_d * sp->in_d;
		for (uint32_t r = 0u; r < sp->out_d; ++r)
			for (uint32_t col = 0u; col < sp->in_d; ++col)
				dst_e[(size_t)r * sp->in_d + col] = SpFp8E4M3ToF32(wb[(size_t)r * sp->in_d + col]) *
					sb[(size_t)r * sc_c + (col / SP_FP8_E4M3_GROUP)];
	}
	return true;
}

static bool g_load_bf16(const Gc4Ctx *ctx, const Gc4ExpSpec *sp, float *fv, uint16_t *bb)
{
	size_t n_elem = (size_t)sp->out_d * sp->in_d;
	char wn[SP_NAME_CAP];
	for (uint32_t e = 0u; e < sp->local_e; ++e) {
		snprintf(wn, sizeof(wn), "model.layers.%u.mlp.experts.%u.%s.weight",
			sp->layer, sp->exp0 + e, sp->part);
		if (!SpR1CopyBf16Rows(ctx->ckpt, wn, sp->out_d, sp->in_d, 0u, sp->out_d, bb))
			return false;
		for (size_t k = 0u; k < n_elem; ++k)
			fv[(size_t)e * n_elem + k] = SpBf16ToF32(bb[k]);
	}
	return true;
}

static bool g_exp_nvfp4(const Gc4Ctx *ctx, const Gc4ExpSpec *sp)
{
	size_t n_one = (size_t)sp->out_d * sp->in_d, n_tot = (size_t)sp->local_e * n_one;
	uint32_t sc_c = (sp->in_d + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
	size_t fv_al = ((n_tot * sizeof(float)) + 15u) & ~(size_t)15u;
	size_t sc_need = ctx->is_fp8
		? ((n_one + 15u) & ~(size_t)15u) + (size_t)sp->out_d * sc_c * sizeof(float)
		: n_one * sizeof(uint16_t);
	uint8_t *raw = (uint8_t *)gc4_ws_pool(ctx->ws, fv_al + sc_need);
	if (!raw)
		return false;
	float *fv = (float *)raw;
	bool ok = ctx->is_fp8
		? g_load_fp8(ctx, sp, fv, raw + fv_al)
		: g_load_bf16(ctx, sp, fv, (uint16_t *)(raw + fv_al));
	return ok && SpEmitQuantF32(ctx->w, sp->dst, fv, sp->local_e, sp->out_d,
		sp->in_d, SPARK_WEIGHT_CODEC_NVFP4_E2M1, false);
}

static bool g_exp_fp8(const Gc4Ctx *ctx, const Gc4ExpSpec *sp)
{
	uint32_t sc_c = (sp->in_d + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
	size_t w_tot = (size_t)sp->local_e * sp->out_d * sp->in_d;
	size_t w_al = (w_tot + 15u) & ~(size_t)15u;
	size_t s_bytes = (size_t)sp->local_e * sp->out_d * sc_c * sizeof(float);
	uint8_t *wb = (uint8_t *)gc4_ws_pool(ctx->ws, w_al + s_bytes);
	float *sb = wb ? (float *)(wb + w_al) : 0;
	bool ok = wb != 0;
	char wn[SP_NAME_CAP], sn[SP_NAME_CAP], dsc[SP_NAME_CAP];
	snprintf(dsc, sizeof(dsc), "%s.scale", sp->dst);
	for (uint32_t e = 0u; ok && e < sp->local_e; ++e) {
		snprintf(wn, sizeof(wn), "model.layers.%u.mlp.experts.%u.%s.weight",
			sp->layer, sp->exp0 + e, sp->part);
		snprintf(sn, sizeof(sn), "model.layers.%u.mlp.experts.%u.%s.weight_scale_inv",
			sp->layer, sp->exp0 + e, sp->part);
		ok = SpE55CopyFp8Slice(ctx->ckpt, wn, sn, sp->out_d, sp->in_d,
			0u, sp->out_d, 0u, sp->in_d,
			wb + (size_t)e * sp->out_d * sp->in_d, sb + (size_t)e * sp->out_d * sc_c);
	}
	uint32_t sh_w[3] = { sp->local_e, sp->out_d, sp->in_d };
	uint32_t sh_s[3] = { sp->local_e, sp->out_d, sc_c };
	return ok && SpWriterAppendEntry(ctx->w, sp->dst, "fp8_e4m3", sh_w, 3u, wb, w_tot, false, 0.0f) &&
		SpWriterAppendEntry(ctx->w, dsc, "f32", sh_s, 3u, sb, s_bytes, false, 0.0f);
}

static bool g_exp_bf16(const Gc4Ctx *ctx, const Gc4ExpSpec *sp)
{
	size_t bytes = (size_t)sp->local_e * sp->out_d * sp->in_d * sizeof(uint16_t);
	uint16_t *bb = (uint16_t *)gc4_ws_pool(ctx->ws, bytes);
	bool ok = bb != 0;
	char wn[SP_NAME_CAP];
	for (uint32_t e = 0u; ok && e < sp->local_e; ++e) {
		snprintf(wn, sizeof(wn), "model.layers.%u.mlp.experts.%u.%s.weight",
			sp->layer, sp->exp0 + e, sp->part);
		ok = SpR1CopyBf16Rows(ctx->ckpt, wn, sp->out_d, sp->in_d,
			0u, sp->out_d, bb + (size_t)e * sp->out_d * sp->in_d);
	}
	uint32_t sh_w[3] = { sp->local_e, sp->out_d, sp->in_d };
	return ok && SpWriterAppendEntry(ctx->w, sp->dst, "bf16", sh_w, 3u, bb, bytes, false, 0.0f);
}

static bool g_emit_exp(const Gc4Ctx *ctx, const Gc4ExpSpec *sp)
{
	if (ctx->exp_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1)
		return g_exp_nvfp4(ctx, sp);
	return ctx->is_fp8 ? g_exp_fp8(ctx, sp) : g_exp_bf16(ctx, sp);
}

static bool g_exp_ext(SpRankWriter *w, const SpCheckpoint *ckpt,
	bool is_fp8, const Gc4ExpSpec *sp)
{
	static Gc4Workspace ext_exp_ws;
	uint32_t codec = is_fp8 ? SPARK_WEIGHT_CODEC_FP8_E4M3 : SPARK_WEIGHT_CODEC_BF16;
	Gc4Ctx ctx = { w, ckpt, 0, &ext_exp_ws, 0u, 1u, codec, is_fp8 };
	return g_emit_exp(&ctx, sp);
}

#define SpGc4EmitExperts(w_, ckpt_, l_, part_, dst_, e0_, le_, od_, id_, fp8_) \
	g_exp_ext((w_), (ckpt_), (fp8_), \
		&(const Gc4ExpSpec){ (l_), (part_), (dst_), (e0_), (le_), (od_), (id_) })
