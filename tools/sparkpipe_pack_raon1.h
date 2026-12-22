#pragma once

typedef struct SpR1Cfg {
	uint32_t hidden;
	uint32_t layers;
	uint32_t vocab;
	uint32_t rda_heads;
	uint32_t mla_heads;
	uint32_t q_lora;
	uint32_t kv_lora;
	uint32_t dense_inter;
	uint32_t src_moe_inter;
	uint32_t moe_inter;
	uint32_t src_shared_inter;
	uint32_t shared_inter;
	uint32_t experts;
	uint32_t top_k;
	uint32_t ple_dim;
	uint32_t first_moe_layer;
	uint32_t is_tied;
	uint32_t use_situ;
	uint32_t tap_streams;
	uint32_t rda_mask;
	uint32_t steer_mask;
	float rms_eps;
	float mla_eps;
	float mhc_eps;
	float route_scale;
	float effort_alpha;
	char default_name[64];
} SpR1Cfg;

typedef struct R1Ctx {
	SpRankWriter *w;
	const SpCheckpoint *ckpt;
	const SpR1Cfg *cfg;
	uint32_t rank;
	uint32_t tp;
} R1Ctx;

typedef struct R1CatSpec {
	const char *const *srcs;
	uint32_t count;
	const char *dst_name;
	uint32_t src_rows;
	uint32_t cols;
	uint32_t row0;
	uint32_t rows;
} R1CatSpec;

typedef struct R1ExpertSpec {
	const char *proj_name;
	const char *dst_w;
	const char *dst_s;
	bool is_down;
} R1ExpertSpec;

typedef struct R1ExpBuf {
	uint8_t *wb;
	uint8_t *sb;
	uint32_t out_r;
	uint32_t in_c;
	uint32_t src_r;
	uint32_t src_c;
	uint32_t sc_p;
	uint32_t src_sp;
} R1ExpBuf;

typedef struct R1PackArgs {
	const char *source_dir;
	const char *out_dir;
	const char *pack_name;
	uint32_t tp;
	int32_t only_rank;
} R1PackArgs;

static void *r1_alloc(size_t bytes)
{
	return malloc(bytes);
}

static void *r1_alloc_zero(size_t count, size_t size)
{
	return calloc(count, size);
}

static void r1_free(void *ptr)
{
	free(ptr);
}

static uint32_t r1_f32_bits(float v)
{
	uint32_t b = 0u;
	memcpy(&b, &v, sizeof(b));
	return b;
}

static uint32_t r1_pad_128(uint32_t v)
{
	if (v == 0u || v > UINT32_MAX - 127u) {
		return 0u;
	}
	return ((v + 127u) / 128u) * 128u;
}

static bool r1_parse_moe_cfg(const SparkJsonDocument *doc, int32_t root,
	SpR1Cfg *c)
{
	c->first_moe_layer = c->layers;
	if (!SpR1JsonU32(doc, root, "num_experts", &c->experts)) {
		return false;
	}
	if (c->experts == 0u) {
		return true;
	}
	uint32_t nsh = 1u;
	bool ok = SpR1JsonU32(doc, root, "num_experts_per_token", &c->top_k);
	ok = SpR1JsonU32(doc, root, "moe_intermediate_size", &c->src_moe_inter) && ok;
	ok = SpR1JsonU32(doc, root, "num_shared_experts", &nsh) && ok;
	ok = SpR1JsonU32(doc, root, "first_k_dense_replace", &c->first_moe_layer) && ok;
	ok = SpR1JsonF32(doc, root, "routed_scaling_factor", &c->route_scale) && ok;
	if (c->top_k == 0u || c->top_k > c->experts || nsh == 0u) {
		return false;
	}
	if (c->src_moe_inter == 0u || c->src_moe_inter > (UINT32_MAX - 127u) / nsh) {
		return false;
	}
	c->src_shared_inter = c->src_moe_inter * nsh;
	c->moe_inter = r1_pad_128(c->src_moe_inter);
	c->shared_inter = r1_pad_128(c->src_shared_inter);
	return ok;
}

static uint32_t r1_parse_bitmask(const SparkJsonDocument *doc, int32_t obj,
	const char *key, uint32_t offset)
{
	uint32_t mask = 0u;
	const int32_t arr = SparkJsonFindObjectMember(doc, obj, key);
	if (arr < 0) {
		return 0u;
	}
	const uint32_t n = SparkJsonGetArrayElementCount(doc, arr);
	for (uint32_t i = 0u; i < n; ++i) {
		uint64_t u = 0u;
		const int32_t elem = SparkJsonGetArrayElement(doc, arr, i);
		if (SparkJsonGetUInt64(doc, elem, &u) == SPARK_STATUS_OK &&
			u >= offset && (u - offset) < 32u) {
			mask |= (1u << (uint32_t)(u - offset));
		}
	}
	return mask;
}

static bool r1_parse_masks(const SparkJsonDocument *doc, int32_t root,
	SpR1Cfg *c)
{
	bool ok = true;
	const int32_t rda = SparkJsonFindObjectMember(doc, root, "rda_config");
	if (rda >= 0) {
		ok = SpR1JsonU32(doc, rda, "num_heads", &c->rda_heads) && ok;
		c->rda_mask = r1_parse_bitmask(doc, rda, "rda_layers", 1u);
	}
	const int32_t steer = SparkJsonFindObjectMember(doc, root,
		"reasoning_effort_steering");
	if (steer < 0) {
		return ok;
	}
	c->steer_mask = r1_parse_bitmask(doc, steer, "layers", 0u);
	const int32_t tok = SparkJsonFindObjectMember(doc, steer, "default");
	const int32_t al = SparkJsonFindObjectMember(doc, steer, "alpha");
	char *def_eff = 0;
	if (tok >= 0 && al >= 0 &&
		SparkJsonCopyString(doc, tok, &def_eff) == SPARK_STATUS_OK) {
		ok = SpR1JsonF32(doc, al, def_eff, &c->effort_alpha) && ok;
	}
	r1_free(def_eff);
	return ok;
}

static bool r1_cfg_valid(const SpR1Cfg *c)
{
	if (c->hidden == 0u || (c->hidden % 32u) != 0u || c->hidden > UINT32_MAX / 4u) {
		return false;
	}
	if (c->layers == 0u || c->layers > 32u || c->vocab == 0u) {
		return false;
	}
	if (c->q_lora == 0u || c->kv_lora == 0u || c->dense_inter == 0u) {
		return false;
	}
	if (c->rms_eps <= 0.0f || c->mla_eps <= 0.0f || c->mhc_eps <= 0.0f) {
		return false;
	}
	if (c->rda_heads == 0u || c->rda_heads > UINT32_MAX / 384u) {
		return false;
	}
	if (c->mla_heads == 0u || c->mla_heads > UINT32_MAX / 256u) {
		return false;
	}
	if (c->ple_dim == 0u) {
		return true;
	}
	return c->ple_dim <= UINT32_MAX / c->layers &&
		((c->layers * c->ple_dim) % c->hidden) == 0u;
}

static bool r1_parse_config(const char *source_dir, SpR1Cfg *c)
{
	char path[SP_PATH_CAP];
	SparkJsonDocument doc;
	char *mtype = 0;
	char *act = 0;
	memset(c, 0, sizeof(*c));
	c->rms_eps = 1.0e-5f;
	c->mla_eps = 1.0e-6f;
	c->mhc_eps = 1.0e-5f;
	c->route_scale = 1.0f;
	c->effort_alpha = 0.0f;
	c->tap_streams = 4u;
	snprintf(path, sizeof(path), "%s/config.json", source_dir);
	SparkJsonDocumentReset(&doc);
	if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) {
		return false;
	}
	const int32_t root = SparkJsonGetRootToken(&doc);
	int32_t tok = SparkJsonFindObjectMember(&doc, root, "model_type");
	if (tok < 0 || SparkJsonCopyString(&doc, tok, &mtype) != SPARK_STATUS_OK ||
		(strcmp(mtype, "raon1_mini") != 0 && strcmp(mtype, "raon1_nano") != 0)) {
		fprintf(stderr, "sparkpipe_pack pack-raon1: unsupported model_type in %s\n",
			path);
		r1_free(mtype);
		SparkJsonDocumentDestroy(&doc);
		return false;
	}
	snprintf(c->default_name, sizeof(c->default_name), "%s", mtype);
	r1_free(mtype);
	const SpJsonU32Field uf[] = {
		{ "hidden_size", &c->hidden },
		{ "num_hidden_layers", &c->layers },
		{ "vocab_size", &c->vocab },
		{ "num_attention_heads", &c->mla_heads },
		{ "q_lora_rank", &c->q_lora },
		{ "kv_lora_rank", &c->kv_lora },
		{ "intermediate_size", &c->dense_inter },
		{ "per_layer_embedding_dim", &c->ple_dim }
	};
	bool ok = SpJsonU32Fields(&doc, root, uf, sizeof(uf) / sizeof(uf[0]));
	bool bv = false;
	tok = SparkJsonFindObjectMember(&doc, root, "tie_word_embeddings");
	if (tok >= 0 && SparkJsonGetBoolean(&doc, tok, &bv) == SPARK_STATUS_OK) {
		c->is_tied = bv ? 1u : 0u;
	}
	ok = SpR1JsonF32(&doc, root, "rms_norm_eps", &c->rms_eps) && ok;
	ok = SpR1JsonF32(&doc, root, "mla_latent_norm_eps", &c->mla_eps) && ok;
	tok = SparkJsonFindObjectMember(&doc, root, "hidden_act");
	if (tok >= 0 && SparkJsonCopyString(&doc, tok, &act) == SPARK_STATUS_OK &&
		strcmp(act, "situ") == 0) {
		c->use_situ = 1u;
	}
	r1_free(act);
	ok = r1_parse_moe_cfg(&doc, root, c) && ok;
	ok = r1_parse_masks(&doc, root, c) && ok;
	SparkJsonDocumentDestroy(&doc);
	return ok && r1_cfg_valid(c);
}

static bool r1_load_vec(const SpCheckpoint *ckpt, const char *name,
	uint32_t n, float *dst)
{
	const SpTensorMeta *tm = 0;
	const uint8_t *raw = SpNeedFloatRaw(ckpt, name, (uint64_t)n, &tm);
	if (raw == 0) {
		return false;
	}
	for (uint32_t i = 0u; i < n; ++i) {
		dst[i] = SpLoadElementF32(raw, tm->dtype, i);
		if (!isfinite(dst[i])) {
			return false;
		}
	}
	return true;
}

static bool r1_emit_mhc(const R1Ctx *ctx, uint32_t l, const char *src_site,
	const char *dst_site)
{
	char sn[SP_NAME_CAP];
	char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	const uint32_t cols = 4u * ctx->cfg->hidden;
	uint16_t *phi = (uint16_t *)r1_alloc_zero((size_t)18u * cols, sizeof(uint16_t));
	if (phi == 0) {
		return false;
	}
	uint32_t sh_phi[2] = { 18u, cols };
	bool ok = true;
	snprintf(sn, sizeof(sn), "model.layers.%u.%s.phi_pre", l, src_site);
	ok = ok && SpR1CopyBf16Rows(ctx->ckpt, sn, 4u, cols, 0u, 4u, phi);
	snprintf(sn, sizeof(sn), "model.layers.%u.%s.phi_post", l, src_site);
	ok = ok && SpR1CopyBf16Rows(ctx->ckpt, sn, 4u, cols, 0u, 4u,
		phi + (size_t)4u * cols);
	snprintf(sn, sizeof(sn), "model.layers.%u.%s.res.phi_z", l, src_site);
	ok = ok && SpR1CopyBf16Rows(ctx->ckpt, sn, 9u, cols, 0u, 9u,
		phi + (size_t)8u * cols);
	snprintf(dn, sizeof(dn), "layers.%u.%s.phi", l, dst_site);
	ok = ok && SpWriterAppendEntry(ctx->w, dn, "bf16", sh_phi, 2u, phi,
		(size_t)18u * cols * sizeof(uint16_t), false, 0.0f);
	r1_free(phi);
	float param[21];
	uint32_t sh_p[1] = { 21u };
	snprintf(sn, sizeof(sn), "model.layers.%u.%s.alpha_pre", l, src_site);
	ok = ok && SpLoadScalarF32(ctx->ckpt, SpR1Need(ctx->ckpt, sn), &param[0]);
	snprintf(sn, sizeof(sn), "model.layers.%u.%s.alpha_post", l, src_site);
	ok = ok && SpLoadScalarF32(ctx->ckpt, SpR1Need(ctx->ckpt, sn), &param[1]);
	snprintf(sn, sizeof(sn), "model.layers.%u.%s.res.alpha_z", l, src_site);
	ok = ok && SpLoadScalarF32(ctx->ckpt, SpR1Need(ctx->ckpt, sn), &param[2]);
	snprintf(sn, sizeof(sn), "model.layers.%u.%s.res.eta", l, src_site);
	ok = ok && SpLoadScalarF32(ctx->ckpt, SpR1Need(ctx->ckpt, sn), &param[3]);
	snprintf(sn, sizeof(sn), "model.layers.%u.%s.b_pre", l, src_site);
	ok = ok && r1_load_vec(ctx->ckpt, sn, 4u, &param[4]);
	snprintf(sn, sizeof(sn), "model.layers.%u.%s.b_post", l, src_site);
	ok = ok && r1_load_vec(ctx->ckpt, sn, 4u, &param[8]);
	snprintf(sn, sizeof(sn), "model.layers.%u.%s.res.b_z", l, src_site);
	ok = ok && r1_load_vec(ctx->ckpt, sn, 9u, &param[12]);
	snprintf(dn, sizeof(dn), "layers.%u.%s.param", l, dst_site);
	return ok && SpWriterAppendEntry(ctx->w, dn, "f32", sh_p, 1u, param,
		sizeof(param), false, 0.0f);
}

static bool r1_emit_cat_rows(const R1Ctx *ctx, const R1CatSpec *sp)
{
	uint16_t *buf = (uint16_t *)r1_alloc(
		(size_t)sp->count * sp->rows * sp->cols * sizeof(uint16_t));
	if (buf == 0) {
		return false;
	}
	uint32_t sh[2] = { sp->count * sp->rows, sp->cols };
	bool ok = true;
	for (uint32_t i = 0u; ok && i < sp->count; ++i) {
		ok = SpR1CopyBf16Rows(ctx->ckpt, sp->srcs[i], sp->src_rows, sp->cols,
			sp->row0, sp->rows, buf + (size_t)i * sp->rows * sp->cols);
	}
	ok = ok && SpWriterAppendEntry(ctx->w, sp->dst_name, "bf16", sh, 2u, buf,
		(size_t)sp->count * sp->rows * sp->cols * sizeof(uint16_t), false, 0.0f);
	r1_free(buf);
	return ok;
}

static bool r1_emit_rda_qkv(const R1Ctx *ctx, uint32_t l)
{
	const SpR1Cfg *c = ctx->cfg;
	const uint32_t lh = (c->rda_heads + ctx->tp - 1u) / ctx->tp;
	const uint32_t h0 = ctx->rank * lh;
	const uint32_t proj = c->rda_heads * 128u;
	const uint32_t lp = lh * 128u;
	const uint32_t h = c->hidden;
	char s0[SP_NAME_CAP];
	char s1[SP_NAME_CAP];
	char s2[SP_NAME_CAP];
	char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	const char *qkv_s[3] = { s0, s1, s2 };
	snprintf(s0, sizeof(s0), "model.layers.%u.self_attn.q_proj.weight", l);
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.k_proj.weight", l);
	snprintf(s2, sizeof(s2), "model.layers.%u.self_attn.v_proj.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.rda.qkv", l);
	const R1CatSpec qkv = { qkv_s, 3u, dn, proj, h, h0 * 128u, lp };
	bool ok = r1_emit_cat_rows(ctx, &qkv);
	snprintf(s0, sizeof(s0), "model.layers.%u.self_attn.q_conv1d.weight", l);
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.k_conv1d.weight", l);
	snprintf(s2, sizeof(s2), "model.layers.%u.self_attn.v_conv1d.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.rda.conv", l);
	const R1CatSpec cnv = { qkv_s, 3u, dn, proj, 4u, h0 * 128u, lp };
	ok = ok && r1_emit_cat_rows(ctx, &cnv);
	snprintf(s0, sizeof(s0), "model.layers.%u.self_attn.f_a_proj.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.rda.fa", l);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s0, dn, 128u, h, 0u, 128u, false);
	snprintf(s0, sizeof(s0), "model.layers.%u.self_attn.f_b_proj.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.rda.fb", l);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s0, dn, proj, 128u,
		h0 * 128u, lp, false);
	snprintf(s0, sizeof(s0), "model.layers.%u.self_attn.b_proj.weight", l);
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.rda_w_proj.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.rda.bw", l);
	const R1CatSpec bw = { qkv_s, 2u, dn, c->rda_heads, h, h0, lh };
	return ok && r1_emit_cat_rows(ctx, &bw);
}

static bool r1_emit_rda(const R1Ctx *ctx, uint32_t l)
{
	const SpR1Cfg *c = ctx->cfg;
	const uint32_t lh = (c->rda_heads + ctx->tp - 1u) / ctx->tp;
	const uint32_t h0 = ctx->rank * lh;
	const uint32_t proj = c->rda_heads * 128u;
	const uint32_t lp = lh * 128u;
	const uint32_t h = c->hidden;
	char s0[SP_NAME_CAP];
	char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	bool ok = r1_emit_rda_qkv(ctx, l);
	snprintf(s0, sizeof(s0), "model.layers.%u.self_attn.g_proj.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.rda.g", l);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s0, dn, proj, h,
		h0 * 128u, lp, false);
	snprintf(s0, sizeof(s0), "model.layers.%u.self_attn.A_log", l);
	snprintf(dn, sizeof(dn), "layers.%u.rda.alog", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s0, dn, c->rda_heads, h0, lh, 0u);
	snprintf(s0, sizeof(s0), "model.layers.%u.self_attn.dt_bias", l);
	snprintf(dn, sizeof(dn), "layers.%u.rda.dt", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s0, dn, proj, h0 * 128u, lp, 0u);
	snprintf(s0, sizeof(s0), "model.layers.%u.self_attn.o_norm.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.rda.onorm", l);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s0, dn, 128u, 1u, 0u, 128u, true);
	snprintf(s0, sizeof(s0), "model.layers.%u.self_attn.o_proj.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.rda.o", l);
	return ok && SpR1EmitBf16Cols(ctx->w, ctx->ckpt, s0, dn, h, proj, h0 * 128u, lp);
}

static bool r1_emit_mla_kvb(const R1Ctx *ctx, uint32_t l, uint32_t h0,
	uint32_t lh)
{
	char sn[SP_NAME_CAP];
	char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(sn, sizeof(sn), "model.layers.%u.self_attn.kv_b_proj.weight", l);
	uint16_t *kvb = (uint16_t *)r1_alloc((size_t)lh * 256u * 512u * sizeof(uint16_t));
	uint16_t *kt = (uint16_t *)r1_alloc_zero((size_t)lh * 512u * 128u, sizeof(uint16_t));
	uint16_t *vv = (uint16_t *)r1_alloc_zero((size_t)lh * 128u * 512u, sizeof(uint16_t));
	bool ok = kvb != 0 && kt != 0 && vv != 0;
	ok = ok && SpR1CopyBf16Rows(ctx->ckpt, sn, ctx->cfg->mla_heads * 256u, 512u,
		h0 * 256u, lh * 256u, kvb);
	for (uint32_t hi = 0u; ok && hi < lh; ++hi) {
		const uint16_t *uk = kvb + (size_t)hi * 256u * 512u;
		const uint16_t *uv = uk + (size_t)128u * 512u;
		uint16_t *dkt = kt + (size_t)hi * 512u * 128u;
		for (uint32_t d = 0u; d < 128u; ++d) {
			for (uint32_t j = 0u; j < 512u; ++j) {
				dkt[(size_t)j * 128u + d] = uk[(size_t)d * 512u + j];
			}
		}
		memcpy(vv + (size_t)hi * 128u * 512u, uv,
			(size_t)128u * 512u * sizeof(uint16_t));
	}
	uint32_t sh_kt[2] = { lh * 512u, 128u };
	uint32_t sh_v[2] = { lh * 128u, 512u };
	snprintf(dn, sizeof(dn), "layers.%u.mla.kvb_kt", l);
	ok = ok && SpWriterAppendEntry(ctx->w, dn, "bf16", sh_kt, 2u, kt,
		(size_t)lh * 512u * 128u * sizeof(uint16_t), false, 0.0f);
	snprintf(dn, sizeof(dn), "layers.%u.mla.kvb_v", l);
	ok = ok && SpWriterAppendEntry(ctx->w, dn, "bf16", sh_v, 2u, vv,
		(size_t)lh * 128u * 512u * sizeof(uint16_t), false, 0.0f);
	r1_free(kvb);
	r1_free(kt);
	r1_free(vv);
	return ok;
}

static bool r1_emit_mla(const R1Ctx *ctx, uint32_t l)
{
	const SpR1Cfg *c = ctx->cfg;
	const uint32_t lh = (c->mla_heads + ctx->tp - 1u) / ctx->tp;
	const uint32_t h0 = ctx->rank * lh;
	const uint32_t h = c->hidden;
	char sn[SP_NAME_CAP];
	char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(sn, sizeof(sn), "model.layers.%u.self_attn.q_a_proj.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.mla.qa", l);
	bool ok = SpR1EmitBf16Rows(ctx->w, ctx->ckpt, sn, dn, c->q_lora, h,
		0u, c->q_lora, false);
	snprintf(sn, sizeof(sn), "model.layers.%u.self_attn.q_a_layernorm.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.mla.qn", l);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, sn, dn, c->q_lora, 1u,
		0u, c->q_lora, true);
	snprintf(sn, sizeof(sn), "model.layers.%u.self_attn.q_b_proj.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.mla.qb", l);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, sn, dn, c->mla_heads * 192u,
		c->q_lora, h0 * 192u, lh * 192u, false);
	snprintf(sn, sizeof(sn),
		"model.layers.%u.self_attn.kv_a_proj_with_mqa.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.mla.kva", l);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, sn, dn, 576u, h, 0u, 576u, false);
	snprintf(sn, sizeof(sn), "model.layers.%u.self_attn.kv_a_layernorm.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.mla.kvn", l);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, sn, dn, 512u, 1u, 0u, 512u, true);
	ok = ok && r1_emit_mla_kvb(ctx, l, h0, lh);
	snprintf(sn, sizeof(sn), "model.layers.%u.self_attn.g_proj.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.mla.g", l);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, sn, dn, c->mla_heads * 128u, h,
		h0 * 128u, lh * 128u, false);
	snprintf(sn, sizeof(sn), "model.layers.%u.self_attn.o_proj.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.mla.o", l);
	return ok && SpR1EmitBf16Cols(ctx->w, ctx->ckpt, sn, dn, h,
		c->mla_heads * 128u, h0 * 128u, lh * 128u);
}

static bool r1_fp_meta_ok(const SpTensorMeta *tw, const SpTensorMeta *ts,
	uint64_t w_bytes, uint64_t s_bytes)
{
	if (tw == 0 || ts == 0 || tw->dtype != SP_DTYPE_F8_E4M3 ||
		ts->dtype != SP_DTYPE_U8) {
		return false;
	}
	return (tw->data_end - tw->data_begin) == w_bytes &&
		(ts->data_end - ts->data_begin) == s_bytes;
}

static bool r1_copy_expert(const R1Ctx *ctx, uint32_t l, const R1ExpertSpec *sp,
	const R1ExpBuf *eb, uint32_t ei)
{
	const uint32_t e0 = ctx->rank * (ctx->cfg->experts / ctx->tp);
	char sw[SP_NAME_CAP];
	char ss[SP_NAME_CAP];
	snprintf(sw, sizeof(sw), "model.layers.%u.moe.experts.%u.%s.weight",
		l, e0 + ei, sp->proj_name);
	snprintf(ss, sizeof(ss),
		"model.layers.%u.moe.experts.%u.%s.weight_scale_inv",
		l, e0 + ei, sp->proj_name);
	const SpTensorMeta *tw = SpR1Need(ctx->ckpt, sw);
	const SpTensorMeta *ts = SpR1Need(ctx->ckpt, ss);
	if (!r1_fp_meta_ok(tw, ts, (uint64_t)eb->src_r * eb->src_c,
		(uint64_t)eb->src_r * eb->src_sp)) {
		fprintf(stderr, "sparkpipe_pack pack-raon1: bad MXFP8 expert %s\n", sw);
		return false;
	}
	const uint8_t *rw = ctx->ckpt->shards[tw->shard_index].base + tw->data_begin;
	const uint8_t *rs = ctx->ckpt->shards[ts->shard_index].base + ts->data_begin;
	for (uint32_t r = 0u; r < eb->src_r; ++r) {
		memcpy(eb->wb + ((size_t)ei * eb->out_r + r) * eb->in_c,
			rw + (size_t)r * eb->src_c, eb->src_c);
		memcpy(eb->sb + ((size_t)ei * eb->out_r + r) * eb->sc_p,
			rs + (size_t)r * eb->src_sp, eb->src_sp);
	}
	return true;
}

static bool r1_emit_experts(const R1Ctx *ctx, uint32_t l,
	const R1ExpertSpec *sp)
{
	const SpR1Cfg *c = ctx->cfg;
	const uint32_t le = c->experts / ctx->tp;
	R1ExpBuf eb;
	eb.out_r = sp->is_down ? c->hidden : c->moe_inter;
	eb.in_c = sp->is_down ? c->moe_inter : c->hidden;
	eb.src_r = sp->is_down ? c->hidden : c->src_moe_inter;
	eb.src_c = sp->is_down ? c->src_moe_inter : c->hidden;
	eb.sc_p = eb.in_c / 32u;
	eb.src_sp = eb.src_c / 32u;
	const size_t w_tot = (size_t)le * eb.out_r * eb.in_c;
	const size_t s_tot = (size_t)le * eb.out_r * eb.sc_p;
	eb.wb = (uint8_t *)r1_alloc_zero(w_tot, 1u);
	eb.sb = (uint8_t *)r1_alloc(s_tot);
	if (eb.wb == 0 || eb.sb == 0) {
		r1_free(eb.wb);
		r1_free(eb.sb);
		return false;
	}
	memset(eb.sb, 0x7Fu, s_tot);
	bool ok = true;
	for (uint32_t ei = 0u; ok && ei < le; ++ei) {
		ok = r1_copy_expert(ctx, l, sp, &eb, ei);
	}
	uint32_t sh_w[3] = { le, eb.out_r, eb.in_c };
	uint32_t sh_s[3] = { le, eb.out_r, eb.sc_p };
	char dnw[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	char dns[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(dnw, sizeof(dnw), "layers.%u.moe.%s", l, sp->dst_w);
	snprintf(dns, sizeof(dns), "layers.%u.moe.%s", l, sp->dst_s);
	ok = ok && SpWriterAppendEntry(ctx->w, dnw, "fp8_e4m3", sh_w, 3u, eb.wb,
		w_tot, false, 0.0f);
	ok = ok && SpWriterAppendEntry(ctx->w, dns, "u8", sh_s, 3u, eb.sb,
		s_tot, false, 0.0f);
	r1_free(eb.wb);
	r1_free(eb.sb);
	return ok;
}

static bool r1_emit_moe_ffn(const R1Ctx *ctx, uint32_t l)
{
	const SpR1Cfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	const uint32_t lsi = c->shared_inter / ctx->tp;
	char sn[SP_NAME_CAP];
	char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(sn, sizeof(sn), "model.layers.%u.moe.gate.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.moe.router", l);
	bool ok = SpR1EmitF32(ctx->w, ctx->ckpt, sn, dn, c->experts * h, 0u,
		c->experts, h);
	snprintf(sn, sizeof(sn), "model.layers.%u.moe.gate.e_score_correction_bias", l);
	snprintf(dn, sizeof(dn), "layers.%u.moe.bias", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, sn, dn, c->experts, 0u,
		c->experts, 0u);
	snprintf(sn, sizeof(sn),
		"model.layers.%u.moe.shared_experts.gate_proj.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.moe.sh_gate", l);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, sn, dn, c->src_shared_inter,
		h, ctx->rank * lsi, lsi, false);
	snprintf(sn, sizeof(sn),
		"model.layers.%u.moe.shared_experts.up_proj.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.moe.sh_up", l);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, sn, dn, c->src_shared_inter,
		h, ctx->rank * lsi, lsi, false);
	snprintf(sn, sizeof(sn),
		"model.layers.%u.moe.shared_experts.down_proj.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.moe.sh_down", l);
	ok = ok && SpR1EmitBf16Cols(ctx->w, ctx->ckpt, sn, dn, h,
		c->src_shared_inter, ctx->rank * lsi, lsi);
	const R1ExpertSpec e1 = { "gate_proj", "w1", "s1", false };
	const R1ExpertSpec e3 = { "up_proj", "w3", "s3", false };
	const R1ExpertSpec e2 = { "down_proj", "w2", "s2", true };
	ok = ok && r1_emit_experts(ctx, l, &e1);
	ok = ok && r1_emit_experts(ctx, l, &e3);
	ok = ok && r1_emit_experts(ctx, l, &e2);
	if (ok && ((c->steer_mask >> l) & 1u) != 0u) {
		snprintf(sn, sizeof(sn),
			"model.layers.%u.moe.reasoning_effort_steering", l);
		snprintf(dn, sizeof(dn), "layers.%u.moe.steer", l);
		ok = SpR1EmitF32(ctx->w, ctx->ckpt, sn, dn, h, 0u, h, 0u);
	}
	return ok;
}

static bool r1_emit_ffn(const R1Ctx *ctx, uint32_t l)
{
	const SpR1Cfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	char sn[SP_NAME_CAP];
	char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	if (c->experts > 0u && l >= c->first_moe_layer) {
		return r1_emit_moe_ffn(ctx, l);
	}
	const uint32_t ldi = c->dense_inter / ctx->tp;
	snprintf(sn, sizeof(sn), "model.layers.%u.mlp.gate_proj.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.mlp.gate", l);
	bool ok = SpR1EmitBf16Rows(ctx->w, ctx->ckpt, sn, dn, c->dense_inter, h,
		ctx->rank * ldi, ldi, false);
	snprintf(sn, sizeof(sn), "model.layers.%u.mlp.up_proj.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.mlp.up", l);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, sn, dn, c->dense_inter, h,
		ctx->rank * ldi, ldi, false);
	snprintf(sn, sizeof(sn), "model.layers.%u.mlp.down_proj.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.mlp.down", l);
	return ok && SpR1EmitBf16Cols(ctx->w, ctx->ckpt, sn, dn, h,
		c->dense_inter, ctx->rank * ldi, ldi);
}

static bool r1_emit_layer(const R1Ctx *ctx, uint32_t l)
{
	const SpR1Cfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	char sn[SP_NAME_CAP];
	char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(sn, sizeof(sn), "model.layers.%u.input_layernorm.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.in_norm", l);
	bool ok = SpR1EmitBf16Rows(ctx->w, ctx->ckpt, sn, dn, h, 1u, 0u, h, true);
	snprintf(sn, sizeof(sn), "model.layers.%u.post_attention_layernorm.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.post_norm", l);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, sn, dn, h, 1u, 0u, h, true);
	ok = ok && r1_emit_mhc(ctx, l, "self_attn_raon_mhc", "attn_mhc");
	ok = ok && r1_emit_mhc(ctx, l, "mlp_raon_mhc", "mlp_mhc");
	ok = ok && (((c->rda_mask >> l) & 1u) != 0u
		? r1_emit_rda(ctx, l) : r1_emit_mla(ctx, l));
	ok = ok && r1_emit_ffn(ctx, l);
	if (ok && c->ple_dim > 0u) {
		snprintf(sn, sizeof(sn), "model.layers.%u.per_layer_input_gate.gate", l);
		snprintf(dn, sizeof(dn), "layers.%u.ple.gate", l);
		ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, sn, dn, c->ple_dim, h,
			0u, c->ple_dim, false);
		snprintf(sn, sizeof(sn),
			"model.layers.%u.per_layer_input_gate.projection", l);
		snprintf(dn, sizeof(dn), "layers.%u.ple.proj", l);
		ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, sn, dn, h, c->ple_dim,
			0u, h, false);
		snprintf(sn, sizeof(sn),
			"model.layers.%u.per_layer_input_gate.output_norm.weight", l);
		snprintf(dn, sizeof(dn), "layers.%u.ple.norm", l);
		ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, sn, dn, h, 1u, 0u, h, true);
	}
	return ok;
}

static bool r1_emit_rank_head(const R1Ctx *ctx)
{
	const SpR1Cfg *c = ctx->cfg;
	const uint32_t lv = c->vocab / ctx->tp;
	const uint32_t h = c->hidden;
	bool ok = SpR1EmitBf16Rows(ctx->w, ctx->ckpt, "model.embed_tokens.weight",
		"embed", c->vocab, h, ctx->rank * lv, lv, false);
	if (ok && c->is_tied == 0u) {
		ok = SpR1EmitBf16Rows(ctx->w, ctx->ckpt, "lm_head.weight", "head",
			c->vocab, h, ctx->rank * lv, lv, false);
	}
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, "model.norm.weight",
		"head_norm", h, 1u, 0u, h, true);
	if (ok && c->ple_dim > 0u) {
		const uint32_t pw = c->layers * c->ple_dim;
		ok = SpR1EmitBf16Rows(ctx->w, ctx->ckpt, "model.per_layer_inputs.table",
			"ple.table", c->vocab, pw, ctx->rank * lv, lv, false);
		ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt,
			"model.per_layer_inputs.embedding_projection",
			"ple.emb_proj", pw, h, 0u, pw, false);
		ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt,
			"model.per_layer_inputs.projection_norm.weight",
			"ple.proj_norm", c->ple_dim, 1u, 0u, c->ple_dim, true);
	}
	return ok;
}

static bool r1_finish_rank(SpRankWriter *w, const SpR1Cfg *c, uint32_t tp,
	uint32_t rank, bool ok)
{
	char cfg_json[1024];
	const uint32_t lrda = (c->rda_heads + tp - 1u) / tp;
	const uint32_t lmla = (c->mla_heads + tp - 1u) / tp;
	snprintf(cfg_json, sizeof(cfg_json),
		"\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"vocab\":%u,"
		"\"rda_heads\":%u,\"mla_heads\":%u,\"local_rda_heads\":%u,"
		"\"local_mla_heads\":%u,\"q_lora\":%u,\"kv_lora\":%u,\"dense_inter\":%u,"
		"\"moe_inter\":%u,\"shared_inter\":%u,\"experts\":%u,\"top_k\":%u,"
		"\"ple_dim\":%u,\"first_moe_layer\":%u,\"is_tied\":%u,\"use_situ\":%u,"
		"\"tap_streams\":%u,\"rda_mask\":%u,\"steer_mask\":%u,"
		"\"rms_eps_bits\":%u,\"mla_eps_bits\":%u,\"mhc_eps_bits\":%u,"
		"\"route_scale_bits\":%u,\"effort_alpha_bits\":%u",
		tp, rank, c->hidden, c->layers, c->vocab,
		c->rda_heads, c->mla_heads, lrda, lmla,
		c->q_lora, c->kv_lora, c->dense_inter, c->moe_inter, c->shared_inter,
		c->experts, c->top_k, c->ple_dim, c->first_moe_layer, c->is_tied,
		c->use_situ, c->tap_streams, c->rda_mask, c->steer_mask,
		r1_f32_bits(c->rms_eps), r1_f32_bits(c->mla_eps), r1_f32_bits(c->mhc_eps),
		r1_f32_bits(c->route_scale), r1_f32_bits(c->effort_alpha));
	if (ok) {
		ok = SpWriterFinalizeJson(w, cfg_json,
			c->experts > 0u ? "bf16_mxfp8" : "bf16");
		if (ok) {
			printf("WROTE %s tensors=%zu\n", w->final_path, w->entry_count);
		}
	}
	if (!ok) {
		SpWriterCleanupPayload(w);
	}
	r1_free(w->entries);
	return ok;
}

static bool r1_pack_rank(const SpCheckpoint *ckpt, const SpR1Cfg *c,
	const R1PackArgs *args, uint32_t rank)
{
	SpRankWriter w;
	const uint32_t tp = args->tp;
	memset(&w, 0, sizeof(w));
	w.rank = rank;
	snprintf(w.final_path, sizeof(w.final_path), "%s/%s.tp%u.rank%02u.pack",
		args->out_dir, args->pack_name, tp, rank);
	snprintf(w.payload_path, sizeof(w.payload_path),
		"%s/%s.tp%u.rank%02u.pack.payload",
		args->out_dir, args->pack_name, tp, rank);
	w.payload_fp = fopen(w.payload_path, "wb");
	const R1Ctx ctx = { &w, ckpt, c, rank, tp };
	bool ok = w.payload_fp != 0 && r1_emit_rank_head(&ctx);
	for (uint32_t l = 0u; ok && l < c->layers; ++l) {
		ok = r1_emit_layer(&ctx, l);
	}
	return r1_finish_rank(&w, c, tp, rank, ok);
}

static bool r1_apply_cli_flag(const char *flag, const char *val, R1PackArgs *a)
{
	if (strcmp(flag, "--source") == 0) {
		a->source_dir = val;
		return true;
	}
	if (strcmp(flag, "--out") == 0) {
		a->out_dir = val;
		return true;
	}
	if (strcmp(flag, "--name") == 0) {
		a->pack_name = val;
		return true;
	}
	if (strcmp(flag, "--tp") == 0) {
		return SpParseArgU32(val, &a->tp);
	}
	if (strcmp(flag, "--rank") == 0) {
		return SpParseRankArg(val, &a->only_rank);
	}
	fprintf(stderr, "sparkpipe_pack pack-raon1: unexpected argument %s\n", flag);
	return false;
}

static bool r1_parse_cli(int32_t argc, char **argv, R1PackArgs *a)
{
	a->source_dir = 0;
	a->out_dir = 0;
	a->pack_name = 0;
	a->tp = 16u;
	a->only_rank = -1;
	for (int32_t i = 0; i < argc; i += 2) {
		if (i + 1 >= argc) {
			fprintf(stderr, "sparkpipe_pack pack-raon1: unexpected argument %s\n",
				argv[i]);
			return false;
		}
		if (!r1_apply_cli_flag(argv[i], argv[i + 1], a)) {
			return false;
		}
	}
	const bool tp_ok = a->tp >= 1u && a->tp <= 16u &&
		(a->tp & (a->tp - 1u)) == 0u;
	if (a->source_dir == 0 || a->out_dir == 0 || !tp_ok ||
		a->only_rank >= (int32_t)a->tp) {
		fprintf(stderr, "usage: sparkpipe_pack pack-raon1 --source <dir> "
			"--out <dir> [--tp 1|2|4|8|16] [--rank R] [--name <prefix>]\n");
		return false;
	}
	return true;
}

static bool r1_dims_divisible(const SpR1Cfg *cfg, uint32_t tp)
{
	if ((cfg->vocab % tp) != 0u || (cfg->dense_inter % tp) != 0u) {
		return false;
	}
	if (cfg->experts == 0u) {
		return true;
	}
	return (cfg->experts % tp) == 0u && (cfg->shared_inter % tp) == 0u;
}

static int32_t SpCmdPackRaon1(int32_t argc, char **argv)
{
	R1PackArgs a;
	if (!r1_parse_cli(argc, argv, &a)) {
		return 2;
	}
	SpR1Cfg cfg;
	if (!r1_parse_config(a.source_dir, &cfg)) {
		return 1;
	}
	if (a.pack_name == 0) {
		a.pack_name = cfg.default_name;
	}
	if (!SpIsSafeName(a.pack_name) || !r1_dims_divisible(&cfg, a.tp)) {
		fprintf(stderr, "sparkpipe_pack pack-raon1: invalid tp=%u or name=%s "
			"for checkpoint geometry\n", a.tp, a.pack_name);
		return 1;
	}
	SpCheckpoint ckpt;
	if (!SpCheckpointLoad(a.source_dir, &ckpt) || !SpMakeDirs(a.out_dir)) {
		SpCheckpointDestroy(&ckpt);
		return 1;
	}
	const uint32_t r_beg = a.only_rank >= 0 ? (uint32_t)a.only_rank : 0u;
	const uint32_t r_end = a.only_rank >= 0 ? (uint32_t)a.only_rank + 1u : a.tp;
	bool ok = true;
	for (uint32_t r = r_beg; ok && r < r_end; ++r) {
		ok = r1_pack_rank(&ckpt, &cfg, &a, r);
	}
	SpCheckpointDestroy(&ckpt);
	return ok ? 0 : 1;
}
