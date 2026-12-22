#pragma once

#include <inttypes.h>

typedef struct SpInk2Cfg
{
	uint32_t hidden;
	uint32_t layers;
	uint32_t vocab;
	uint32_t unpadded_vocab;
	uint32_t heads;
	uint32_t kv_heads;
	uint32_t head_dim;
	uint32_t d_rel;
	uint32_t rel_extent;
	uint32_t sliding_window;
	uint32_t sconv_kernel;
	uint32_t attn_res_block;
	uint32_t experts;
	uint32_t top_k;
	uint32_t inter;
	uint32_t loop_start;
	uint32_t loop_end;
	uint32_t loop_passes;
	uint32_t gate_rank;
	uint32_t default_tp;
	uint64_t local_mask;
	char default_name[32];
} SpInk2Cfg;

typedef struct InkCtx
{
	SpRankWriter *w;
	const SpCheckpoint *ckpt;
	const SpInk2Cfg *cfg;
	uint32_t rank;
	uint32_t tp;
	uint64_t *mxfp8_mask;
} InkCtx;

typedef struct InkDeintSpec
{
	const uint8_t *src_base;
	const char *dst1;
	const char *dst3;
	uint32_t local_e;
	uint32_t inter;
	uint64_t row_bytes;
	const float *gs;
} InkDeintSpec;

typedef struct InkColSpec
{
	const char *src;
	const char *dst;
	uint32_t rows;
	uint32_t total_cols;
	uint32_t c0;
	uint32_t ncols;
} InkColSpec;

typedef struct InkCliArgs
{
	const char *source_dir;
	const char *out_dir;
	const char *pack_name;
	uint32_t tp;
	int32_t only_rank;
	bool has_tp;
} InkCliArgs;

static void *ink_alloc(size_t bytes)
{
	return malloc(bytes);
}

static void ink_free(void *ptr)
{
	free(ptr);
}

static void ink_cfg_defaults(SpInk2Cfg *c)
{
	memset(c, 0, sizeof(*c));
	c->head_dim = 128u;
	c->d_rel = 16u;
	c->rel_extent = 1024u;
	c->sliding_window = 1024u;
	c->sconv_kernel = 4u;
	c->attn_res_block = 6u;
	c->loop_passes = 1u;
}

static void ink_parse_local_mask(const SparkJsonDocument *doc, int32_t tc,
	SpInk2Cfg *c)
{
	const int32_t arr = SparkJsonFindObjectMember(doc, tc, "local_layer_ids");
	if (arr >= 0) {
		const uint32_t n = SparkJsonGetArrayElementCount(doc, arr);
		for (uint32_t i = 0u; i < n; ++i) {
			uint64_t u = 0u;
			const int32_t tok = SparkJsonGetArrayElement(doc, arr, i);
			if (SparkJsonGetUInt64(doc, tok, &u) == SPARK_STATUS_OK && u < 64u) {
				c->local_mask |= (1ull << (uint32_t)u);
			}
		}
		return;
	}
	if (c->attn_res_block == 0u) {
		return;
	}
	for (uint32_t i = 0u; i < c->layers && i < 64u; ++i) {
		if ((i % c->attn_res_block) != c->attn_res_block - 1u) {
			c->local_mask |= (1ull << i);
		}
	}
}

static bool ink_parse_loop(const SparkJsonDocument *doc, int32_t tc,
	SpInk2Cfg *c)
{
	const int32_t lp = SparkJsonFindObjectMember(doc, tc, "loop_config");
	if (lp < 0) {
		snprintf(c->default_name, sizeof(c->default_name), "inkling2_small");
		c->default_tp = 16u;
		return true;
	}
	bool ok = SpR1JsonU32(doc, lp, "core_start", &c->loop_start);
	ok = SpR1JsonU32(doc, lp, "core_end", &c->loop_end) && ok;
	ok = SpR1JsonU32(doc, lp, "num_passes", &c->loop_passes) && ok;
	ok = SpR1JsonU32(doc, lp, "gate_rank", &c->gate_rank) && ok;
	snprintf(c->default_name, sizeof(c->default_name), "inkling2_mini");
	c->default_tp = 1u;
	return ok;
}

static bool ink_cfg_valid(const SpInk2Cfg *c)
{
	if (c->hidden < 32u || (c->hidden % 32u) != 0u) {
		return false;
	}
	if (c->layers == 0u || c->layers > 64u || c->vocab == 0u) {
		return false;
	}
	if (c->heads == 0u || c->kv_heads == 0u || c->head_dim == 0u) {
		return false;
	}
	if (c->d_rel == 0u || c->rel_extent == 0u || c->sconv_kernel == 0u) {
		return false;
	}
	if (c->experts == 0u || c->top_k == 0u || c->top_k > c->experts) {
		return false;
	}
	if (c->inter < 32u || (c->inter % 32u) != 0u || c->loop_passes < 1u) {
		return false;
	}
	if (c->loop_passes == 1u) {
		return true;
	}
	return c->loop_start < c->loop_end && c->loop_end <= c->layers &&
		c->gate_rank > 0u;
}

static bool ink_parse_cfg(const char *source_dir, SpInk2Cfg *c)
{
	char path[SP_PATH_CAP];
	SparkJsonDocument doc;
	ink_cfg_defaults(c);
	snprintf(path, sizeof(path), "%s/config.json", source_dir);
	SparkJsonDocumentReset(&doc);
	if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) {
		return false;
	}
	const int32_t root = SparkJsonGetRootToken(&doc);
	int32_t tc = SparkJsonFindObjectMember(&doc, root, "text_config");
	if (tc < 0) {
		tc = root;
	}
	const SpJsonU32Field uf[] = {
		{ "hidden_size", &c->hidden },
		{ "num_hidden_layers", &c->layers },
		{ "vocab_size", &c->vocab },
		{ "unpadded_vocab_size", &c->unpadded_vocab },
		{ "num_attention_heads", &c->heads },
		{ "num_key_value_heads", &c->kv_heads },
		{ "head_dim", &c->head_dim },
		{ "d_rel", &c->d_rel },
		{ "rel_extent", &c->rel_extent },
		{ "sliding_window_size", &c->sliding_window },
		{ "sconv_kernel_size", &c->sconv_kernel },
		{ "n_layers_per_attn_res_block", &c->attn_res_block },
		{ "n_routed_experts", &c->experts },
		{ "num_experts_per_tok", &c->top_k },
		{ "intermediate_size", &c->inter }
	};
	bool ok = SpJsonU32Fields(&doc, tc, uf, sizeof(uf) / sizeof(uf[0]));
	ink_parse_local_mask(&doc, tc, c);
	ok = ink_parse_loop(&doc, tc, c) && ok;
	if (c->unpadded_vocab == 0u) {
		c->unpadded_vocab = c->vocab;
	}
	SparkJsonDocumentDestroy(&doc);
	return ok && ink_cfg_valid(c);
}

static bool ink_emit_f32_cols(const InkCtx *ctx, const InkColSpec *sp)
{
	if (sp->c0 > sp->total_cols || sp->ncols > sp->total_cols - sp->c0) {
		return false;
	}
	const SpTensorMeta *tm = 0;
	const uint8_t *raw = SpNeedFloatRaw(ctx->ckpt, sp->src,
		(uint64_t)sp->rows * sp->total_cols, &tm);
	if (raw == 0) {
		return false;
	}
	const size_t bytes = (size_t)sp->rows * sp->ncols * sizeof(float);
	float *buf = (float *)ink_alloc(bytes);
	if (buf == 0) {
		return false;
	}
	for (uint32_t r = 0u; r < sp->rows; ++r) {
		for (uint32_t col = 0u; col < sp->ncols; ++col) {
			const size_t idx = (size_t)r * sp->total_cols + sp->c0 + col;
			buf[(size_t)r * sp->ncols + col] =
				SpLoadElementF32(raw, tm->dtype, idx);
		}
	}
	uint32_t sh[2] = { sp->rows, sp->ncols };
	const bool ok = SpWriterAppendEntry(ctx->w, sp->dst, "f32", sh, 2u,
		buf, bytes, false, 0.0f);
	ink_free(buf);
	return ok;
}

static bool ink_deinterleave(SpRankWriter *w, const InkDeintSpec *sp)
{
	const uint64_t gs_b = sp->gs != 0
		? (uint64_t)sp->local_e * sizeof(float) : 0u;
	const uint64_t body_b = (uint64_t)sp->local_e * sp->inter * sp->row_bytes;
	const uint64_t tot_b = gs_b + body_b;
	const uint64_t src_eb = (uint64_t)(2u * sp->inter) * sp->row_bytes;
	uint8_t *b1 = (uint8_t *)ink_alloc((size_t)tot_b);
	uint8_t *b3 = (uint8_t *)ink_alloc((size_t)tot_b);
	if (b1 == 0 || b3 == 0) {
		ink_free(b1);
		ink_free(b3);
		return false;
	}
	if (sp->gs != 0) {
		memcpy(b1, sp->gs, (size_t)gs_b);
		memcpy(b3, sp->gs, (size_t)gs_b);
	}
	for (uint32_t e = 0u; e < sp->local_e; ++e) {
		const uint8_t *se = sp->src_base + (uint64_t)e * src_eb;
		uint8_t *d1 = b1 + gs_b + (uint64_t)e * sp->inter * sp->row_bytes;
		uint8_t *d3 = b3 + gs_b + (uint64_t)e * sp->inter * sp->row_bytes;
		for (uint32_t i = 0u; i < sp->inter; ++i) {
			memcpy(d1 + (uint64_t)i * sp->row_bytes,
				se + (uint64_t)(2u * i) * sp->row_bytes, (size_t)sp->row_bytes);
			memcpy(d3 + (uint64_t)i * sp->row_bytes,
				se + (uint64_t)(2u * i + 1u) * sp->row_bytes,
				(size_t)sp->row_bytes);
		}
	}
	uint32_t sh3[3] = { sp->local_e, sp->inter, (uint32_t)sp->row_bytes };
	uint32_t sh1[1] = { (uint32_t)tot_b };
	const uint32_t *sh = sp->gs != 0 ? sh1 : sh3;
	const uint32_t ndim = sp->gs != 0 ? 1u : 3u;
	const bool ok = SpWriterAppendEntry(w, sp->dst1, "u8", sh, ndim,
		b1, (size_t)tot_b, false, 0.0f) &&
		SpWriterAppendEntry(w, sp->dst3, "u8", sh, ndim,
			b3, (size_t)tot_b, false, 0.0f);
	ink_free(b1);
	ink_free(b3);
	return ok;
}

static bool ink_emit_nvfp4_sc(SpRankWriter *w, const uint8_t *sc_base,
	const float *gs, const char *dst, uint64_t one_sc_b, uint32_t local_e)
{
	const uint64_t gs_b = (uint64_t)local_e * sizeof(float);
	const uint64_t tot_b = gs_b + (uint64_t)local_e * one_sc_b;
	uint8_t *buf = (uint8_t *)ink_alloc((size_t)tot_b);
	if (buf == 0) {
		return false;
	}
	memcpy(buf, gs, (size_t)gs_b);
	memcpy(buf + gs_b, sc_base, (size_t)((uint64_t)local_e * one_sc_b));
	uint32_t sh1[1] = { (uint32_t)tot_b };
	const bool ok = SpWriterAppendEntry(w, dst, "u8", sh1, 1u,
		buf, (size_t)tot_b, false, 0.0f);
	ink_free(buf);
	return ok;
}

static bool ink_load_gscales(const InkCtx *ctx, const char *amax_name,
	const char *den_name, float *gs_out)
{
	const uint32_t experts = ctx->cfg->experts;
	const uint32_t local_e = experts / ctx->tp;
	const uint32_t exp0 = ctx->rank * local_e;
	const SpTensorMeta *ta = 0;
	const uint8_t *ra = SpNeedFloatRaw(ctx->ckpt, amax_name, experts, &ta);
	float den = 0.0f;
	if (ra == 0 || exp0 > experts || local_e > experts - exp0) {
		return false;
	}
	if (!SpLoadScalarF32(ctx->ckpt, SpNeedTensor(ctx->ckpt, den_name), &den) ||
		!(den > 0.0f)) {
		return false;
	}
	for (uint32_t i = 0u; i < local_e; ++i) {
		gs_out[i] = SpLoadElementF32(ra, ta->dtype, (size_t)(exp0 + i)) / den;
		if (!isfinite(gs_out[i])) {
			return false;
		}
	}
	return true;
}

static bool ink_emit_exp_fp8(const InkCtx *ctx, uint32_t l,
	const SpTensorMeta *tw13)
{
	const SpInk2Cfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	const uint32_t inter = c->inter;
	const uint32_t e_tot = c->experts;
	const uint32_t le = e_tot / ctx->tp;
	const uint32_t e0 = ctx->rank * le;
	const uint64_t w13_eb = (uint64_t)(2u * inter) * h;
	const uint64_t s13_eb = (uint64_t)(2u * inter) * (h / 32u);
	const uint64_t w2_eb = (uint64_t)h * inter;
	const uint64_t s2_eb = (uint64_t)h * (inter / 32u);
	char sn[SP_NAME_CAP];
	char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	char d3[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	*ctx->mxfp8_mask |= (1ull << l);
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.experts.w13_weight_scale", l);
	const SpTensorMeta *ts13 = SpNeedTensor(ctx->ckpt, sn);
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.experts.w2_weight", l);
	const SpTensorMeta *tw2 = SpNeedTensor(ctx->ckpt, sn);
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.experts.w2_weight_scale", l);
	const SpTensorMeta *ts2 = SpNeedTensor(ctx->ckpt, sn);
	const uint8_t *rw13 = SpRawBytes(ctx->ckpt, tw13, (uint64_t)e_tot * w13_eb);
	const uint8_t *rs13 = (ts13 && ts13->dtype == SP_DTYPE_U8)
		? SpRawBytes(ctx->ckpt, ts13, (uint64_t)e_tot * s13_eb) : 0;
	const uint8_t *rw2 = (tw2 && tw2->dtype == SP_DTYPE_F8_E4M3)
		? SpRawBytes(ctx->ckpt, tw2, (uint64_t)e_tot * w2_eb) : 0;
	const uint8_t *rs2 = (ts2 && ts2->dtype == SP_DTYPE_U8)
		? SpRawBytes(ctx->ckpt, ts2, (uint64_t)e_tot * s2_eb) : 0;
	if (!rw13 || !rs13 || !rw2 || !rs2) {
		return false;
	}
	snprintf(d1, sizeof(d1), "layers.%u.mlp.w1", l);
	snprintf(d3, sizeof(d3), "layers.%u.mlp.w3", l);
	const InkDeintSpec sw = {
		rw13 + (uint64_t)e0 * w13_eb, d1, d3, le, inter, h, 0
	};
	if (!ink_deinterleave(ctx->w, &sw)) {
		return false;
	}
	snprintf(d1, sizeof(d1), "layers.%u.mlp.w1_scale", l);
	snprintf(d3, sizeof(d3), "layers.%u.mlp.w3_scale", l);
	const InkDeintSpec ss = {
		rs13 + (uint64_t)e0 * s13_eb, d1, d3, le, inter, h / 32u, 0
	};
	if (!ink_deinterleave(ctx->w, &ss)) {
		return false;
	}
	uint32_t sh_w2[3] = { le, h, inter };
	uint32_t sh_s2[3] = { le, h, inter / 32u };
	snprintf(d1, sizeof(d1), "layers.%u.mlp.w2", l);
	snprintf(d3, sizeof(d3), "layers.%u.mlp.w2_scale", l);
	return SpWriterAppendEntry(ctx->w, d1, "u8", sh_w2, 3u,
		rw2 + (uint64_t)e0 * w2_eb, (size_t)((uint64_t)le * w2_eb),
		false, 0.0f) &&
		SpWriterAppendEntry(ctx->w, d3, "u8", sh_s2, 3u,
			rs2 + (uint64_t)e0 * s2_eb, (size_t)((uint64_t)le * s2_eb),
			false, 0.0f);
}

static bool ink_nvfp4_sc_dtype(const SpTensorMeta *t)
{
	return t != 0 && (t->dtype == SP_DTYPE_U8 || t->dtype == SP_DTYPE_F8_E4M3);
}

static bool ink_emit_exp_nvfp4(const InkCtx *ctx, uint32_t l,
	const SpTensorMeta *tw13)
{
	const SpInk2Cfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	const uint32_t inter = c->inter;
	const uint32_t e_tot = c->experts;
	const uint32_t le = e_tot / ctx->tp;
	const uint32_t e0 = ctx->rank * le;
	const uint64_t w13_eb = (uint64_t)(2u * inter) * (h / 2u);
	const uint64_t s13_eb = (uint64_t)(2u * inter) * (h / 16u);
	const uint64_t w2_eb = (uint64_t)h * (inter / 2u);
	const uint64_t s2_eb = (uint64_t)h * (inter / 16u);
	char sn[SP_NAME_CAP];
	char s2[SP_NAME_CAP];
	char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	char d3[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.experts.w13_weight_scale", l);
	const SpTensorMeta *ts13 = SpNeedTensor(ctx->ckpt, sn);
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.experts.w2_weight", l);
	const SpTensorMeta *tw2 = SpNeedTensor(ctx->ckpt, sn);
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.experts.w2_weight_scale", l);
	const SpTensorMeta *ts2 = SpNeedTensor(ctx->ckpt, sn);
	const uint8_t *rw13 = SpRawBytes(ctx->ckpt, tw13, (uint64_t)e_tot * w13_eb);
	const uint8_t *rs13 = ink_nvfp4_sc_dtype(ts13)
		? SpRawBytes(ctx->ckpt, ts13, (uint64_t)e_tot * s13_eb) : 0;
	const uint8_t *rw2 = (tw2 && tw2->dtype == SP_DTYPE_U8)
		? SpRawBytes(ctx->ckpt, tw2, (uint64_t)e_tot * w2_eb) : 0;
	const uint8_t *rs2 = ink_nvfp4_sc_dtype(ts2)
		? SpRawBytes(ctx->ckpt, ts2, (uint64_t)e_tot * s2_eb) : 0;
	float *gs13 = (float *)ink_alloc((size_t)le * sizeof(float));
	float *gs2 = (float *)ink_alloc((size_t)le * sizeof(float));
	bool ok = gs13 != 0 && gs2 != 0 && rw13 != 0 && rs13 != 0 &&
		rw2 != 0 && rs2 != 0;
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.experts.w13_weight_amax", l);
	snprintf(s2, sizeof(s2),
		"model.llm.layers.%u.mlp.experts.w13_weight_outer_scale_denominator", l);
	ok = ok && ink_load_gscales(ctx, sn, s2, gs13);
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.experts.w2_weight_amax", l);
	snprintf(s2, sizeof(s2),
		"model.llm.layers.%u.mlp.experts.w2_weight_outer_scale_denominator", l);
	ok = ok && ink_load_gscales(ctx, sn, s2, gs2);
	snprintf(d1, sizeof(d1), "layers.%u.mlp.w1", l);
	snprintf(d3, sizeof(d3), "layers.%u.mlp.w3", l);
	const InkDeintSpec sw = {
		rw13 + (uint64_t)e0 * w13_eb, d1, d3, le, inter, h / 2u, 0
	};
	ok = ok && ink_deinterleave(ctx->w, &sw);
	snprintf(d1, sizeof(d1), "layers.%u.mlp.w1_scale", l);
	snprintf(d3, sizeof(d3), "layers.%u.mlp.w3_scale", l);
	const InkDeintSpec ss = {
		rs13 + (uint64_t)e0 * s13_eb, d1, d3, le, inter, h / 16u, gs13
	};
	ok = ok && ink_deinterleave(ctx->w, &ss);
	uint32_t sh_w2[3] = { le, h, inter / 2u };
	snprintf(d1, sizeof(d1), "layers.%u.mlp.w2", l);
	snprintf(d3, sizeof(d3), "layers.%u.mlp.w2_scale", l);
	ok = ok && SpWriterAppendEntry(ctx->w, d1, "u8", sh_w2, 3u,
		rw2 + (uint64_t)e0 * w2_eb, (size_t)((uint64_t)le * w2_eb),
		false, 0.0f);
	ok = ok && ink_emit_nvfp4_sc(ctx->w, rs2 + (uint64_t)e0 * s2_eb,
		gs2, d3, s2_eb, le);
	ink_free(gs13);
	ink_free(gs2);
	return ok;
}

static bool ink_emit_experts(const InkCtx *ctx, uint32_t l)
{
	char sn[SP_NAME_CAP];
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.experts.w13_weight", l);
	const SpTensorMeta *tw13 = SpNeedTensor(ctx->ckpt, sn);
	if (tw13 == 0) {
		return false;
	}
	if (tw13->dtype == SP_DTYPE_F8_E4M3) {
		return ink_emit_exp_fp8(ctx, l, tw13);
	}
	if (tw13->dtype == SP_DTYPE_U8) {
		return ink_emit_exp_nvfp4(ctx, l, tw13);
	}
	fprintf(stderr, "sparkpipe_pack pack-inkling2: unsupported expert "
		"dtype %s on layer %u\n", SpSrcDtypeName(tw13->dtype), l);
	return false;
}

static bool ink_emit_loop_msgs(SpRankWriter *w, const SpCheckpoint *ckpt,
	const SpInk2Cfg *c)
{
	const uint32_t nl = c->loop_end - c->loop_start;
	const uint32_t h = c->hidden;
	const uint32_t qcnt = 4u;
	const SpTensorMeta *tqm = 0;
	const SpTensorMeta *tkv = 0;
	const uint8_t *rqm = SpNeedFloatRaw(ckpt,
		"model.llm.middle_cycle_cross_pass_queries", (uint64_t)2u * nl * h, &tqm);
	const uint8_t *rkv = SpNeedFloatRaw(ckpt,
		"model.llm.middle_cycle_cross_pass_kv_queries",
		(uint64_t)2u * nl * h, &tkv);
	if (rqm == 0 || rkv == 0) {
		return false;
	}
	const size_t bytes = (size_t)nl * qcnt * h * sizeof(float);
	float *buf = (float *)ink_alloc(bytes);
	if (buf == 0) {
		return false;
	}
	for (uint32_t i = 0u; i < nl; ++i) {
		float *dst = buf + (size_t)i * qcnt * h;
		for (uint32_t j = 0u; j < h; ++j) {
			dst[j] = SpLoadElementF32(rqm, tqm->dtype, (size_t)(2u * i) * h + j);
			dst[h + j] = SpLoadElementF32(rkv, tkv->dtype, (size_t)(2u * i) * h + j);
			dst[2u * h + j] = SpLoadElementF32(
				rkv, tkv->dtype, (size_t)(2u * i + 1u) * h + j);
			dst[3u * h + j] = SpLoadElementF32(
				rqm, tqm->dtype, (size_t)(2u * i + 1u) * h + j);
		}
	}
	uint32_t sh[3] = { nl, qcnt, h };
	const bool ok = SpWriterAppendEntry(w, "loop.message_queries", "f32",
		sh, 3u, buf, bytes, false, 0.0f);
	ink_free(buf);
	return ok;
}

static bool ink_emit_norms(const InkCtx *ctx, uint32_t l, bool is_full)
{
	const uint32_t h = ctx->cfg->hidden;
	char sn[SP_NAME_CAP];
	char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	bool ok = true;
	if (l > 0u) {
		snprintf(sn, sizeof(sn), "model.llm.attn_res.attn_queries.%u", l - 1u);
		snprintf(dn, sizeof(dn), "layers.%u.attn_res.attn_query", l);
		ok = SpR1EmitF32(ctx->w, ctx->ckpt, sn, dn,
			(is_full ? 3u : 1u) * h, 0u, is_full ? 3u : h, is_full ? h : 0u);
	}
	snprintf(sn, sizeof(sn), "model.llm.attn_res.mlp_queries.%u", l);
	snprintf(dn, sizeof(dn), "layers.%u.attn_res.mlp_query", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, sn, dn, h, 0u, h, 0u);
	if (is_full) {
		static const char *const k_norms[3] = {
			"q_input_norm", "k_input_norm", "v_input_norm"
		};
		for (uint32_t ni = 0u; ok && ni < 3u; ++ni) {
			snprintf(sn, sizeof(sn), "model.llm.layers.%u.%s.weight",
				l, k_norms[ni]);
			snprintf(dn, sizeof(dn), "layers.%u.%s", l, k_norms[ni]);
			ok = SpR1EmitF32(ctx->w, ctx->ckpt, sn, dn, h, 0u, h, 0u);
		}
	} else {
		snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn_norm.weight", l);
		snprintf(dn, sizeof(dn), "layers.%u.attn_norm", l);
		ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, sn, dn, h, 0u, h, 0u);
	}
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp_norm.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.mlp_norm", l);
	return ok && SpR1EmitF32(ctx->w, ctx->ckpt, sn, dn, h, 0u, h, 0u);
}

static bool ink_emit_attn_proj(const InkCtx *ctx, uint32_t l)
{
	const SpInk2Cfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	const uint32_t hd = c->head_dim;
	const uint32_t dr = c->d_rel;
	const uint32_t lh = c->heads / ctx->tp;
	const uint32_t qh0 = ctx->rank * lh;
	const uint32_t lkvh = ctx->tp >= c->kv_heads ? 1u : (c->kv_heads / ctx->tp);
	const uint32_t kvh0 = ctx->tp >= c->kv_heads
		? (ctx->rank / (ctx->tp / c->kv_heads)) : (ctx->rank * lkvh);
	const uint32_t qw = c->heads * hd;
	const uint32_t kvw = c->kv_heads * hd;
	const uint32_t rw = c->heads * dr;
	char sn[SP_NAME_CAP];
	char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.wq_du.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.attn.q_proj", l);
	bool ok = SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, sn, dn, qw, h,
		qh0 * hd, lh * hd);
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.wk_dv.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.attn.k_proj", l);
	ok = ok && SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, sn, dn, kvw, h,
		kvh0 * hd, lkvh * hd);
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.wv_dv.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.attn.v_proj", l);
	ok = ok && SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, sn, dn, kvw, h,
		kvh0 * hd, lkvh * hd);
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.wr_du.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.attn.r_proj", l);
	ok = ok && SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, sn, dn, rw, h,
		qh0 * dr, lh * dr);
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.gate_attn.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.attn.gate_attn", l);
	ok = ok && SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, sn, dn, qw, h,
		qh0 * hd, lh * hd);
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.attn_sink_proj.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.attn.sink_proj", l);
	ok = ok && SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, sn, dn, c->heads, h,
		qh0, lh);
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.wo_ud.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.attn.o_proj", l);
	ok = ok && SpR1EmitBf16Cols(ctx->w, ctx->ckpt, sn, dn, h, qw,
		qh0 * hd, lh * hd);
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.q_l2_clip.scale", l);
	snprintf(dn, sizeof(dn), "layers.%u.attn.q_clip_scale", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, sn, dn, qw, qh0 * hd, lh, hd);
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.rel_l2_clip.scale", l);
	snprintf(dn, sizeof(dn), "layers.%u.attn.rel_clip_scale", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, sn, dn, rw, qh0 * dr, lh, dr);
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.rel_logits_proj.proj", l);
	snprintf(dn, sizeof(dn), "layers.%u.attn.rel_proj_t", l);
	return ok && SpEmitTranspose(ctx->w, ctx->ckpt, sn, dn, dr,
		c->rel_extent, false);
}

static bool ink_emit_sconv(const InkCtx *ctx, uint32_t l, bool is_full)
{
	const SpInk2Cfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	const uint32_t hd = c->head_dim;
	const uint32_t kc = c->sconv_kernel;
	const uint32_t lkvh = ctx->tp >= c->kv_heads ? 1u : (c->kv_heads / ctx->tp);
	const uint32_t kvh0 = ctx->tp >= c->kv_heads
		? (ctx->rank / (ctx->tp / c->kv_heads)) : (ctx->rank * lkvh);
	const uint32_t kvw = c->kv_heads * hd;
	const uint32_t lkvw = lkvh * hd;
	char sn[SP_NAME_CAP];
	char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	bool ok = true;
	if (is_full) {
		snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.k_sconv.static_w", l);
		snprintf(dn, sizeof(dn), "layers.%u.attn.k_sconv_static", l);
		const InkColSpec ks = { sn, dn, kc, kvw, kvh0 * hd, lkvw };
		ok = ink_emit_f32_cols(ctx, &ks);
		snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.k_sconv.weight_proj", l);
		snprintf(dn, sizeof(dn), "layers.%u.attn.k_sconv_proj", l);
		ok = ok && SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, sn, dn,
			c->kv_heads * kc, h, kvh0 * kc, lkvh * kc);
		snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.v_sconv.static_w", l);
		snprintf(dn, sizeof(dn), "layers.%u.attn.v_sconv_static", l);
		const InkColSpec vs = { sn, dn, kc, kvw, kvh0 * hd, lkvw };
		ok = ok && ink_emit_f32_cols(ctx, &vs);
		snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.v_sconv.weight_proj", l);
		snprintf(dn, sizeof(dn), "layers.%u.attn.v_sconv_proj", l);
		ok = ok && SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, sn, dn,
			c->kv_heads * kc, h, kvh0 * kc, lkvh * kc);
	} else {
		snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.k_sconv.weight", l);
		snprintf(dn, sizeof(dn), "layers.%u.attn.k_sconv", l);
		ok = SpR1EmitF32(ctx->w, ctx->ckpt, sn, dn, kvw * kc,
			kvh0 * hd * kc, lkvw, kc);
		snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn.v_sconv.weight", l);
		snprintf(dn, sizeof(dn), "layers.%u.attn.v_sconv", l);
		ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, sn, dn, kvw * kc,
			kvh0 * hd * kc, lkvw, kc);
	}
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.attn_sconv.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.attn_sconv", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, sn, dn, h * kc, 0u, h, kc);
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp_sconv.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.mlp_sconv", l);
	return ok && SpR1EmitF32(ctx->w, ctx->ckpt, sn, dn, h * kc, 0u, h, kc);
}

static bool ink_emit_ctrl(const InkCtx *ctx, uint32_t l)
{
	static const char *const k_src[4] = { "attn", "k", "v", "mlp" };
	static const char *const k_dst[4] = { "q", "k", "v", "mlp" };
	const SpInk2Cfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	char sn[SP_NAME_CAP];
	char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	bool ok = true;
	for (uint32_t ci = 0u; ok && ci < 4u; ++ci) {
		snprintf(sn, sizeof(sn),
			"model.llm.layers.%u.controllers.%s.down_weight", l, k_src[ci]);
		snprintf(dn, sizeof(dn), "layers.%u.ctrl.%s.down", l, k_dst[ci]);
		ok = SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, sn, dn,
			c->gate_rank, 2u * h, 0u, c->gate_rank);
		snprintf(sn, sizeof(sn),
			"model.llm.layers.%u.controllers.%s.forget_weight", l, k_src[ci]);
		snprintf(dn, sizeof(dn), "layers.%u.ctrl.%s.forget", l, k_dst[ci]);
		ok = ok && SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, sn, dn,
			h, c->gate_rank, 0u, h);
		snprintf(sn, sizeof(sn),
			"model.llm.layers.%u.controllers.%s.gain_weight", l, k_src[ci]);
		snprintf(dn, sizeof(dn), "layers.%u.ctrl.%s.gain", l, k_dst[ci]);
		ok = ok && SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, sn, dn,
			h, c->gate_rank, 0u, h);
	}
	return ok;
}

static bool ink_emit_layer(const InkCtx *ctx, uint32_t l)
{
	const SpInk2Cfg *c = ctx->cfg;
	const bool is_full = ((c->local_mask >> l) & 1ull) == 0ull;
	const bool is_loop = c->loop_passes > 1u &&
		l >= c->loop_start && l < c->loop_end;
	char sn[SP_NAME_CAP];
	char dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	bool ok = ink_emit_norms(ctx, l, is_full) &&
		ink_emit_attn_proj(ctx, l) &&
		ink_emit_sconv(ctx, l, is_full);
	if (ok && is_loop) {
		ok = ink_emit_ctrl(ctx, l);
	}
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.gate.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.mlp.gate.weight", l);
	ok = ok && SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, sn, dn,
		c->experts, c->hidden, 0u, c->experts);
	snprintf(sn, sizeof(sn), "model.llm.layers.%u.mlp.gate.bias", l);
	snprintf(dn, sizeof(dn), "layers.%u.mlp.gate.bias", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, sn, dn,
		c->experts, 0u, c->experts, 0u);
	return ok && ink_emit_experts(ctx, l);
}

static const char *ink_codec_name(uint64_t mxfp8_mask, uint64_t all_mask)
{
	if (mxfp8_mask == all_mask) {
		return "mxfp8";
	}
	return mxfp8_mask == 0ull ? "nvfp4" : "nvfp4_mxfp8";
}

static bool ink_pack_rank(const SpCheckpoint *ckpt, const SpInk2Cfg *c,
	const InkCliArgs *a, uint32_t rank)
{
	SpRankWriter w;
	char cfg[1024];
	const uint32_t tp = a->tp;
	const uint32_t lv = c->vocab / tp;
	const uint32_t h = c->hidden;
	const uint32_t lkvh = tp >= c->kv_heads ? 1u : (c->kv_heads / tp);
	const uint32_t le = c->experts / tp;
	uint64_t mxfp8_mask = 0ull;
	const uint64_t all_mask = c->layers == 64u
		? ~0ull : ((1ull << c->layers) - 1ull);
	memset(&w, 0, sizeof(w));
	w.rank = rank;
	snprintf(w.final_path, sizeof(w.final_path), "%s/%s.tp%u.rank%02u.pack",
		a->out_dir, a->pack_name, tp, rank);
	snprintf(w.payload_path, sizeof(w.payload_path),
		"%s/%s.tp%u.rank%02u.pack.payload",
		a->out_dir, a->pack_name, tp, rank);
	w.payload_fp = fopen(w.payload_path, "wb");
	bool ok = w.payload_fp != 0;
	ok = ok && SpInk2EmitBf16RowSlice(&w, ckpt, "model.llm.embed.weight",
		"embed", c->vocab, h, rank * lv, lv);
	ok = ok && SpInk2EmitBf16RowSlice(&w, ckpt, "model.llm.unembed.weight",
		"head", c->vocab, h, rank * lv, lv);
	ok = ok && SpR1EmitF32(&w, ckpt, "model.llm.embed_norm.weight",
		"embed_norm", h, 0u, h, 0u);
	ok = ok && SpR1EmitF32(&w, ckpt, "model.llm.norm.weight",
		"head_norm", h, 0u, h, 0u);
	ok = ok && SpR1EmitF32(&w, ckpt, "model.llm.attn_res.output_query",
		"attn_res.output_query", h, 0u, h, 0u);
	if (ok && c->loop_passes > 1u) {
		ok = ink_emit_loop_msgs(&w, ckpt, c);
	}
	const InkCtx ctx = { &w, ckpt, c, rank, tp, &mxfp8_mask };
	for (uint32_t l = 0u; ok && l < c->layers; ++l) {
		ok = ink_emit_layer(&ctx, l);
	}
	snprintf(cfg, sizeof(cfg),
		"\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,"
		"\"vocab\":%u,\"unpadded_vocab\":%u,\"heads\":%u,\"kv_heads\":%u,"
		"\"local_heads\":%u,\"local_kv_heads\":%u,\"head_dim\":%u,\"d_rel\":%u,"
		"\"rel_extent\":%u,\"sliding_window\":%u,\"sconv_kernel\":%u,"
		"\"attn_res_block\":%u,\"experts\":%u,\"local_experts\":%u,"
		"\"expert_first\":%u,\"top_k\":%u,\"intermediate\":%u,\"loop_start\":%u,"
		"\"loop_end\":%u,\"loop_passes\":%u,\"gate_rank\":%u,"
		"\"mxfp8_layer_mask\":%u,\"mxfp8_layer_mask_hi\":%u",
		tp, rank, h, c->layers, c->vocab, c->unpadded_vocab,
		c->heads, c->kv_heads, c->heads / tp, lkvh, c->head_dim,
		c->d_rel, c->rel_extent, c->sliding_window, c->sconv_kernel,
		c->attn_res_block, c->experts, le, rank * le, c->top_k, c->inter,
		c->loop_start, c->loop_end, c->loop_passes, c->gate_rank,
		(uint32_t)(mxfp8_mask & 0xffffffffull), (uint32_t)(mxfp8_mask >> 32u));
	if (ok) {
		const char *codec = ink_codec_name(mxfp8_mask, all_mask);
		ok = SpWriterFinalizeJson(&w, cfg, codec);
		if (ok) {
			printf("WROTE %s tensors=%zu codec=%s mxfp8_lo=0x%08x "
				"mxfp8_hi=0x%08x\n", w.final_path, w.entry_count, codec,
				(uint32_t)(mxfp8_mask & 0xffffffffull),
				(uint32_t)(mxfp8_mask >> 32u));
		}
	}
	if (!ok) {
		SpWriterCleanupPayload(&w);
	}
	ink_free(w.entries);
	return ok;
}

static bool ink_tp_ok(uint32_t tp)
{
	return tp == 1u || tp == 2u || tp == 4u || tp == 8u || tp == 16u;
}

static bool ink_parse_cli(int32_t argc, char **argv, InkCliArgs *a)
{
	memset(a, 0, sizeof(*a));
	a->only_rank = -1;
	bool aok = true;
	for (int32_t i = 0; i < argc; ++i) {
		if (i + 1 >= argc) {
			fprintf(stderr, "sparkpipe_pack pack-inkling2: unexpected "
				"argument %s\n", argv[i]);
			return false;
		}
		if (strcmp(argv[i], "--source") == 0) {
			a->source_dir = argv[++i];
		} else if (strcmp(argv[i], "--out") == 0) {
			a->out_dir = argv[++i];
		} else if (strcmp(argv[i], "--name") == 0) {
			a->pack_name = argv[++i];
		} else if (strcmp(argv[i], "--tp") == 0) {
			aok = aok && SpParseArgU32(argv[++i], &a->tp);
			a->has_tp = true;
		} else if (strcmp(argv[i], "--rank") == 0) {
			aok = aok && SpParseRankArg(argv[++i], &a->only_rank);
		} else {
			fprintf(stderr, "sparkpipe_pack pack-inkling2: unexpected "
				"argument %s\n", argv[i]);
			return false;
		}
	}
	if (!aok || a->source_dir == 0 || a->out_dir == 0 ||
		(a->pack_name != 0 && !SpIsSafeName(a->pack_name)) ||
		(a->has_tp && (!ink_tp_ok(a->tp) || a->only_rank >= (int32_t)a->tp))) {
		fprintf(stderr, "usage: sparkpipe_pack pack-inkling2 --source <dir> "
			"--out <dir> [--tp 1|2|4|8|16] [--rank R] [--name <prefix>]\n");
		return false;
	}
	return true;
}

static bool ink_geom_ok(const SpInk2Cfg *cfg, const InkCliArgs *a)
{
	if (!ink_tp_ok(a->tp) || a->only_rank >= (int32_t)a->tp ||
		!SpIsSafeName(a->pack_name)) {
		return false;
	}
	if ((cfg->vocab % a->tp) != 0u || (cfg->experts % a->tp) != 0u ||
		(cfg->heads % a->tp) != 0u) {
		return false;
	}
	return (cfg->kv_heads % a->tp) == 0u || (a->tp % cfg->kv_heads) == 0u;
}

static int32_t SpCmdPackInkling2(int32_t argc, char **argv)
{
	InkCliArgs a;
	if (!ink_parse_cli(argc, argv, &a)) {
		return 2;
	}
	SpInk2Cfg cfg;
	if (!ink_parse_cfg(a.source_dir, &cfg)) {
		return 1;
	}
	if (!a.has_tp) {
		a.tp = cfg.default_tp;
	}
	if (a.pack_name == 0) {
		a.pack_name = cfg.default_name;
	}
	if (!ink_geom_ok(&cfg, &a)) {
		fprintf(stderr, "sparkpipe_pack pack-inkling2: invalid tp=%u "
			"rank=%" PRId32 " or name=%s for geometry\n",
			a.tp, a.only_rank, a.pack_name);
		return 1;
	}
	SpCheckpoint ckpt;
	if (!SpCheckpointLoad(a.source_dir, &ckpt)) {
		return 1;
	}
	if (!SpMakeDirs(a.out_dir)) {
		SpCheckpointDestroy(&ckpt);
		return 1;
	}
	const uint32_t r_beg = a.only_rank >= 0 ? (uint32_t)a.only_rank : 0u;
	const uint32_t r_end = a.only_rank >= 0 ? (uint32_t)a.only_rank + 1u : a.tp;
	bool ok = true;
	for (uint32_t r = r_beg; ok && r < r_end; ++r) {
		ok = ink_pack_rank(&ckpt, &cfg, &a, r);
	}
	SpCheckpointDestroy(&ckpt);
	return ok ? 0 : 1;
}
