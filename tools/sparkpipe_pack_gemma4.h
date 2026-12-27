#pragma once

typedef struct SpGemma4Cfg {
	const char *pfx;
	uint32_t hidden;
	uint32_t layers;
	uint32_t vocab;
	uint32_t inter;
	uint32_t heads;
	uint32_t s_kvh;
	uint32_t s_dim;
	uint32_t f_kvh;
	uint32_t f_dim;
	uint32_t window;
	uint32_t experts;
	uint32_t top_k;
	uint32_t moe_inter;
	uint32_t lin_codec;
	uint32_t exp_codec;
	uint8_t is_full[96];
	bool k_eq_v;
	bool pre_norm;
	bool has_qk_norm;
	bool has_scalar;
	bool has_head;
	bool has_moe;
	bool has_attn_gate;
	bool fused_mlp;
	bool centered_norms;
} SpGemma4Cfg;

typedef struct GemmaCliArgs {
	const char *source_dir;
	const char *out_dir;
	const char *pack_name;
	uint32_t tp;
	int32_t only_rank;
	uint32_t lin_c;
	uint32_t exp_c;
} GemmaCliArgs;

typedef struct GemmaPackCtx {
	SpCheckpoint ckpt;
	SpGemma4Cfg cfg;
	GemmaCliArgs args;
	uint16_t *scratch;
	size_t scratch_cap;
} GemmaPackCtx;

typedef struct GemmaRankCtx {
	SpRankWriter *w;
	const SpCheckpoint *ckpt;
	const SpGemma4Cfg *c;
	uint16_t *scratch;
	size_t scratch_cap;
	uint32_t tp;
	uint32_t rank;
} GemmaRankCtx;

typedef struct GemmaColSlice {
	uint32_t rows;
	uint32_t tot_c;
	uint32_t c0;
	uint32_t real_c;
	uint32_t pad_c;
} GemmaColSlice;

static bool GemmaParseReqJson(const SparkJsonDocument *doc, int32_t tc, SpGemma4Cfg *c)
{
	if (!SpQ4JsonU32(doc, tc, "hidden_size", &c->hidden, 0u, true) ||
			!SpQ4JsonU32(doc, tc, "num_hidden_layers", &c->layers, 0u, true))
		return false;
	if (!SpQ4JsonU32(doc, tc, "vocab_size", &c->vocab, 0u, true) ||
			!SpQ4JsonU32(doc, tc, "intermediate_size", &c->inter, 0u, true))
		return false;
	if (!SpQ4JsonU32(doc, tc, "num_attention_heads", &c->heads, 0u, true))
		return false;
	if (!c->layers || c->layers > 96u || !c->heads)
		return false;
	return c->hidden && c->vocab && c->inter;
}

static void GemmaParseJsonFlags(const SparkJsonDocument *doc, int32_t tc, SpGemma4Cfg *c)
{
	int32_t tok = SparkJsonFindObjectMember(doc, tc, "sliding_window");
	uint64_t val = 0u;
	if (tok >= 0 && SparkJsonGetUInt64(doc, tok, &val) == SPARK_STATUS_OK && val <= UINT32_MAX)
		c->window = (uint32_t)val;
	tok = SparkJsonFindObjectMember(doc, tc, "attention_k_eq_v");
	bool bv = false;
	if (tok >= 0 && SparkJsonGetBoolean(doc, tok, &bv) == SPARK_STATUS_OK)
		c->k_eq_v = bv;
	tok = SparkJsonFindObjectMember(doc, tc, "model_type");
	c->centered_norms = tok >= 0 && SparkJsonStringEquals(doc, tok, "muse_glimmer_text");
	tok = SparkJsonFindObjectMember(doc, tc, "layer_types");
	bool has_arr = tok >= 0 && SparkJsonTokenIsType(doc, tok, SPARK_JSON_TOKEN_ARRAY) &&
		SparkJsonGetArrayElementCount(doc, tok) == c->layers;
	for (uint32_t l = 0u; l < c->layers; ++l) {
		int32_t el = has_arr ? SparkJsonGetArrayElement(doc, tok, l) : -1;
		c->is_full[l] = (!has_arr || SparkJsonStringEquals(doc, el, "full_attention")) ? 1u : 0u;
	}
}

static bool GemmaParseOptJson(const SparkJsonDocument *doc, int32_t tc, SpGemma4Cfg *c)
{
	if (!SpQ4JsonU32(doc, tc, "num_key_value_heads", &c->s_kvh, c->heads, false) ||
			!SpQ4JsonU32(doc, tc, "head_dim", &c->s_dim, c->hidden / c->heads, false))
		return false;
	if (!SpQ4JsonU32(doc, tc, "num_global_key_value_heads", &c->f_kvh, c->s_kvh, false) ||
			!SpQ4JsonU32(doc, tc, "global_head_dim", &c->f_dim, c->s_dim, false))
		return false;
	if (!SpQ4JsonU32(doc, tc, "num_experts", &c->experts, 0u, false) ||
			!SpQ4JsonU32(doc, tc, "top_k_experts", &c->top_k, 0u, false) ||
			!SpQ4JsonU32(doc, tc, "moe_intermediate_size", &c->moe_inter, 0u, false))
		return false;
	GemmaParseJsonFlags(doc, tc, c);
	return true;
}

static bool GemmaHasSuffix(const SpCheckpoint *ckpt, const char *pfx, const char *suffix)
{
	char probe[SP_NAME_CAP];
	snprintf(probe, sizeof(probe), "%s%s", pfx, suffix);
	return SpFindTensor(ckpt, probe) != 0;
}

static bool GemmaLoadCfg(const char *source_dir, const SpCheckpoint *ckpt, SpGemma4Cfg *c)
{
	SparkJsonDocument doc;
	int32_t root = 0;
	int32_t tc = 0;
	memset(c, 0, sizeof(*c));
	c->lin_codec = SPARK_WEIGHT_CODEC_BF16;
	c->exp_codec = SPARK_WEIGHT_CODEC_BF16;
	if (!sp_pack_load_cfg_json(source_dir, &doc, &root, &tc))
		return false;
	bool ok = GemmaParseReqJson(&doc, tc, c) && GemmaParseOptJson(&doc, tc, c);
	SparkJsonDocumentDestroy(&doc);
	if (!ok || !c->s_kvh || !c->s_dim)
		return false;
	if (!c->f_kvh || !c->f_dim)
		return false;
	c->pfx = SpFindTensor(ckpt, "model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
	c->has_head = SpFindTensor(ckpt, "lm_head.weight") != 0;
	c->pre_norm = !GemmaHasSuffix(ckpt, c->pfx, "layers.0.pre_feedforward_layernorm.weight");
	c->has_qk_norm = GemmaHasSuffix(ckpt, c->pfx, "layers.0.self_attn.q_norm.weight");
	c->has_scalar = GemmaHasSuffix(ckpt, c->pfx, "layers.0.layer_scalar");
	c->has_attn_gate = GemmaHasSuffix(ckpt, c->pfx, "layers.0.self_attn.gate_proj.weight");
	c->fused_mlp = GemmaHasSuffix(ckpt, c->pfx, "layers.0.mlp.gate_up_proj.weight");
	c->has_moe = c->experts > 0u && GemmaHasSuffix(ckpt, c->pfx, "layers.0.experts.gate_up_proj");
	return !c->has_moe || (c->top_k > 0u && c->moe_inter > 0u);
}

static bool GemmaEmitCols(
	const GemmaRankCtx *ctx, const char *src, const char *dst, const GemmaColSlice *sl)
{
	size_t need_el = (size_t)sl->rows * sl->pad_c;
	const uint8_t *sp = SpQ4TypedRaw(ctx->ckpt, src, SP_DTYPE_BF16, (uint64_t)sl->rows * sl->tot_c * 2u);
	if (!sp || need_el > ctx->scratch_cap)
		return false;
	if (sl->c0 > sl->tot_c || sl->real_c > sl->tot_c - sl->c0 || sl->real_c > sl->pad_c)
		return false;
	memset(ctx->scratch, 0, need_el * sizeof(uint16_t));
	for (uint32_t r = 0u; r < sl->rows; ++r) {
		memcpy(ctx->scratch + (size_t)r * sl->pad_c,
			sp + ((size_t)r * sl->tot_c + sl->c0) * sizeof(uint16_t), (size_t)sl->real_c * sizeof(uint16_t));
	}
	return SpEmitQuantBf16(ctx->w, dst, ctx->scratch, 1u, sl->rows, sl->pad_c, ctx->c->lin_codec, false);
}

static uint32_t GemmaQkvSegment(uint32_t row, uint32_t qw, uint32_t kvw, uint32_t seg[3])
{
	if (row < qw) {
		seg[0] = qw;
		seg[1] = row;
		seg[2] = qw - row;
		return 0u;
	}
	uint32_t base = row < qw + kvw ? qw : qw + kvw;
	seg[0] = kvw;
	seg[1] = row - base;
	seg[2] = base + kvw - row;
	return row < qw + kvw ? 1u : 2u;
}

static bool GemmaEmitQkv(const GemmaRankCtx *ctx, uint32_t l)
{
	static const char *const qkv_s[3] = { "q_proj", "k_proj", "v_proj" };
	const SpGemma4Cfg *c = ctx->c;
	bool full = c->is_full[l] != 0u;
	uint32_t hd = full ? c->f_dim : c->s_dim;
	uint32_t qw = c->heads * hd;
	uint32_t kvw = (full ? c->f_kvh : c->s_kvh) * hd;
	uint32_t fused = qw + ((full && c->k_eq_v) ? kvw : 2u * kvw);
	uint32_t nr = fused / ctx->tp;
	if ((fused % ctx->tp) != 0u || (size_t)nr * c->hidden > ctx->scratch_cap)
		return false;
	char s[SP_NAME_CAP];
	char dst[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	uint32_t r0 = ctx->rank * nr;
	for (uint32_t done = 0u; done < nr;) {
		uint32_t seg[3];
		uint32_t which = GemmaQkvSegment(r0 + done, qw, kvw, seg);
		uint32_t take = seg[2] > (nr - done) ? (nr - done) : seg[2];
		snprintf(s, sizeof(s), "%slayers.%u.self_attn.%s.weight", c->pfx, l, qkv_s[which]);
		if (!SpR1CopyBf16Rows(ctx->ckpt, s, seg[0], c->hidden, seg[1], take, ctx->scratch + (size_t)done * c->hidden))
			return false;
		done += take;
	}
	snprintf(dst, sizeof(dst), "layers.%u.attn_qkv", l);
	return SpEmitQuantBf16(ctx->w, dst, ctx->scratch, 1u, nr, c->hidden, c->lin_codec, false);
}

static bool GemmaEmitMoeMeta(const GemmaRankCtx *ctx, uint32_t l)
{
	static const char *const pairs[5][2] = {
		{ "router.scale", "router_scale" }, { "router.per_expert_scale", "expert_scale" },
		{ "post_feedforward_layernorm_1.weight", "post_ff_norm_1" },
		{ "pre_feedforward_layernorm_2.weight", "pre_ff_norm_2" },
		{ "post_feedforward_layernorm_2.weight", "post_ff_norm_2" }
	};
	const SpGemma4Cfg *c = ctx->c;
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(s, sizeof(s), "%slayers.%u.router.proj.weight", c->pfx, l);
	snprintf(d, sizeof(d), "layers.%u.router_proj", l);
	if (!SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s, d, c->experts, c->hidden, 0u, c->experts, false))
		return false;
	for (uint32_t i = 0u; i < 5u; ++i) {
		uint32_t len = (i == 1u) ? c->experts : c->hidden;
		snprintf(s, sizeof(s), "%slayers.%u.%s", c->pfx, l, pairs[i][0]);
		snprintf(d, sizeof(d), "layers.%u.%s", l, pairs[i][1]);
		if (!SpR1EmitF32(ctx->w, ctx->ckpt, s, d, len, 0u, len, 0u))
			return false;
	}
	return true;
}

static bool GemmaEmitMoeHalf(
	const GemmaRankCtx *ctx, const uint16_t *rgu, uint32_t l, size_t half_off, const char *tag)
{
	const SpGemma4Cfg *c = ctx->c;
	uint32_t le = c->experts / ctx->tp;
	uint32_t e0 = ctx->rank * le;
	size_t elems = (size_t)c->moe_inter * c->hidden;
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	size_t stride = elems + elems;
	for (uint32_t i = 0u; i < le; ++i)
		memcpy(ctx->scratch + (size_t)i * elems, rgu + (size_t)(e0 + i) * stride + half_off, elems * sizeof(uint16_t));
	snprintf(d, sizeof(d), "layers.%u.%s", l, tag);
	return SpEmitQuantBf16(ctx->w, d, ctx->scratch, le, c->moe_inter, c->hidden, c->exp_codec, false);
}

static bool GemmaEmitMoe(const GemmaRankCtx *ctx, uint32_t l)
{
	const SpGemma4Cfg *c = ctx->c;
	uint32_t le = c->experts / ctx->tp;
	size_t elems = (size_t)c->moe_inter * c->hidden;
	if ((c->experts % ctx->tp) != 0u || (size_t)le * elems > ctx->scratch_cap || !GemmaEmitMoeMeta(ctx, l))
		return false;
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(s, sizeof(s), "%slayers.%u.experts.gate_up_proj", c->pfx, l);
	const uint8_t *rgu = SpQ4TypedRaw(ctx->ckpt, s, SP_DTYPE_BF16, (uint64_t)c->experts * 4u * elems);
	snprintf(s, sizeof(s), "%slayers.%u.experts.down_proj", c->pfx, l);
	const uint8_t *rdn = SpQ4TypedRaw(ctx->ckpt, s, SP_DTYPE_BF16, (uint64_t)c->experts * 2u * elems);
	if (!rgu || !rdn)
		return false;
	const uint16_t *gu16 = (const uint16_t *)(const void *)rgu;
	if (!GemmaEmitMoeHalf(ctx, gu16, l, 0u, "moe_w1") || !GemmaEmitMoeHalf(ctx, gu16, l, elems, "moe_w3"))
		return false;
	snprintf(d, sizeof(d), "layers.%u.moe_w2", l);
	const uint16_t *dn_ptr = (const uint16_t *)(const void *)(rdn + (size_t)(ctx->rank * le) * elems * 2u);
	return SpEmitQuantBf16(ctx->w, d, dn_ptr, le, c->hidden, c->moe_inter, c->exp_codec, false);
}

static bool GemmaEmitOneNorm(
	const GemmaRankCtx *ctx, uint32_t l, const char *src_leaf, const char *dst_leaf, float nadd)
{
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(s, sizeof(s), "%slayers.%u.%s", ctx->c->pfx, l, src_leaf);
	snprintf(d, sizeof(d), "layers.%u.%s", l, dst_leaf);
	return SpQ4EmitF32(ctx->w, ctx->ckpt, s, d, 0u, ctx->c->hidden, nadd);
}

static bool GemmaEmitLayerNorms(const GemmaRankCtx *ctx, uint32_t l)
{
	const SpGemma4Cfg *c = ctx->c;
	float nadd = c->centered_norms ? 1.0f : 0.0f;
	if (!GemmaEmitOneNorm(ctx, l, "input_layernorm.weight", "input_norm", nadd))
		return false;
	if (c->pre_norm) {
		if (!GemmaEmitOneNorm(ctx, l, "post_attention_layernorm.weight", "pre_ff_norm", nadd))
			return false;
	} else if (!GemmaEmitOneNorm(ctx, l, "post_attention_layernorm.weight", "post_attn_norm", nadd) ||
			!GemmaEmitOneNorm(ctx, l, "pre_feedforward_layernorm.weight", "pre_ff_norm", nadd) ||
			!GemmaEmitOneNorm(ctx, l, "post_feedforward_layernorm.weight", "post_ff_norm", nadd)) {
		return false;
	}
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	if (c->has_scalar) {
		snprintf(s, sizeof(s), "%slayers.%u.layer_scalar", c->pfx, l);
		snprintf(d, sizeof(d), "layers.%u.layer_scalar", l);
		if (!SpR1EmitF32(ctx->w, ctx->ckpt, s, d, 1u, 0u, 1u, 0u))
			return false;
	}
	if (!c->has_qk_norm)
		return true;
	uint32_t hd = c->is_full[l] != 0u ? c->f_dim : c->s_dim;
	snprintf(s, sizeof(s), "%slayers.%u.self_attn.q_norm.weight", c->pfx, l);
	snprintf(d, sizeof(d), "layers.%u.attn_q_norm", l);
	if (!SpR1EmitF32(ctx->w, ctx->ckpt, s, d, hd, 0u, hd, 0u))
		return false;
	snprintf(s, sizeof(s), "%slayers.%u.self_attn.k_norm.weight", c->pfx, l);
	snprintf(d, sizeof(d), "layers.%u.attn_k_norm", l);
	return SpR1EmitF32(ctx->w, ctx->ckpt, s, d, hd, 0u, hd, 0u);
}

static bool GemmaEmitLayerFfn(const GemmaRankCtx *ctx, uint32_t l)
{
	const SpGemma4Cfg *c = ctx->c;
	uint32_t ffn_real = c->inter / ctx->tp;
	uint32_t ffn_pad = ((ffn_real + 63u) / 64u) * 64u;
	size_t gu_elems = (size_t)2u * ffn_pad * c->hidden;
	if (gu_elems > ctx->scratch_cap)
		return false;
	uint16_t *bgu = ctx->scratch;
	memset(bgu, 0, gu_elems * sizeof(uint16_t));
	char s[SP_NAME_CAP];
	char s2[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	uint32_t r0 = ctx->rank * ffn_real;
	uint16_t *up_dst = bgu + (size_t)ffn_pad * c->hidden;
	bool ok;
	if (c->fused_mlp) {
		snprintf(s, sizeof(s), "%slayers.%u.mlp.gate_up_proj.weight", c->pfx, l);
		ok = SpR1CopyBf16Rows(ctx->ckpt, s, 2u * c->inter, c->hidden, r0, ffn_real, bgu) &&
			SpR1CopyBf16Rows(ctx->ckpt, s, 2u * c->inter, c->hidden, c->inter + r0, ffn_real, up_dst);
	} else {
		snprintf(s, sizeof(s), "%slayers.%u.mlp.gate_proj.weight", c->pfx, l);
		snprintf(s2, sizeof(s2), "%slayers.%u.mlp.up_proj.weight", c->pfx, l);
		ok = SpR1CopyBf16Rows(ctx->ckpt, s, c->inter, c->hidden, r0, ffn_real, bgu) &&
			SpR1CopyBf16Rows(ctx->ckpt, s2, c->inter, c->hidden, r0, ffn_real, up_dst);
	}
	snprintf(d, sizeof(d), "layers.%u.ffn_gate_up", l);
	if (!ok || !SpEmitQuantBf16(ctx->w, d, bgu, 1u, 2u * ffn_pad, c->hidden, c->lin_codec, false))
		return false;
	GemmaColSlice dn_slice = { c->hidden, c->inter, r0, ffn_real, ffn_pad };
	snprintf(s, sizeof(s), "%slayers.%u.mlp.down_proj.weight", c->pfx, l);
	snprintf(d, sizeof(d), "layers.%u.ffn_down", l);
	return GemmaEmitCols(ctx, s, d, &dn_slice);
}

static bool GemmaEmitLayer(const GemmaRankCtx *ctx, uint32_t l)
{
	const SpGemma4Cfg *c = ctx->c;
	uint32_t qw = c->heads * (c->is_full[l] != 0u ? c->f_dim : c->s_dim);
	uint32_t ql = qw / ctx->tp;
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	if (!GemmaEmitLayerNorms(ctx, l) || !GemmaEmitQkv(ctx, l))
		return false;
	if (c->has_attn_gate) {
		if ((size_t)ql * c->hidden > ctx->scratch_cap)
			return false;
		snprintf(s, sizeof(s), "%slayers.%u.self_attn.gate_proj.weight", c->pfx, l);
		snprintf(d, sizeof(d), "layers.%u.attn_gate", l);
		if (!SpR1CopyBf16Rows(ctx->ckpt, s, qw, c->hidden, ctx->rank * ql, ql, ctx->scratch) ||
				!SpEmitQuantBf16(ctx->w, d, ctx->scratch, 1u, ql, c->hidden, c->lin_codec, false))
			return false;
	}
	GemmaColSlice o_slice = { c->hidden, qw, ctx->rank * ql, ql, ql };
	snprintf(s, sizeof(s), "%slayers.%u.self_attn.o_proj.weight", c->pfx, l);
	snprintf(d, sizeof(d), "layers.%u.attn_out", l);
	if (!GemmaEmitCols(ctx, s, d, &o_slice) || !GemmaEmitLayerFfn(ctx, l))
		return false;
	return !c->has_moe || GemmaEmitMoe(ctx, l);
}

static const char *GemmaCodecName(const SpGemma4Cfg *c)
{
	if (c->lin_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1)
		return "nvfp4_e2m1";
	if (c->lin_codec == SPARK_WEIGHT_CODEC_FP8_E4M3)
		return "fp8_e4m3";
	return (c->has_moe && c->exp_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1) ? "bf16_nvfp4" : "bf16";
}

static void GemmaFormatCfgJson(const GemmaRankCtx *ctx, char *cfg, size_t cap)
{
	const SpGemma4Cfg *c = ctx->c;
	uint32_t vr = c->vocab / ctx->tp;
	uint32_t ffn_pad = (((c->inter / ctx->tp) + 63u) / 64u) * 64u;
	int32_t n = snprintf(cfg, cap,
		"\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"vocab\":%u,"
		"\"vocab_first\":%u,\"vocab_rows\":%u,\"sliding_window\":%u,\"ffn_rows\":%u",
		ctx->tp, ctx->rank, c->hidden, c->layers, c->vocab, ctx->rank * vr, vr, c->window, ffn_pad);
	if (c->has_moe && n > 0 && (size_t)n < cap) {
		uint32_t le = c->experts / ctx->tp;
		snprintf(cfg + (size_t)n, cap - (size_t)n,
			",\"experts\":%u,\"local_experts\":%u,\"expert_first\":%u,\"top_k\":%u",
			c->experts, le, ctx->rank * le, c->top_k);
	}
}

static bool GemmaPackRank(GemmaPackCtx *pctx, uint32_t rank)
{
	const SpGemma4Cfg *c = &pctx->cfg;
	const GemmaCliArgs *args = &pctx->args;
	uint32_t vr = c->vocab / args->tp;
	SpRankWriter w = {0};
	char s[SP_NAME_CAP];
	char cfg[768];
	w.rank = rank;
	snprintf(w.final_path, sizeof(w.final_path), "%s/%s.tp%u.rank%02u.pack",
		args->out_dir, args->pack_name, args->tp, rank);
	snprintf(w.payload_path, sizeof(w.payload_path), "%s.payload", w.final_path);
	w.payload_fp = fopen(w.payload_path, "wb");
	if (!w.payload_fp)
		return false;
	GemmaRankCtx ctx = { &w, &pctx->ckpt, c, pctx->scratch, pctx->scratch_cap, args->tp, rank };
	snprintf(s, sizeof(s), "%sembed_tokens.weight", c->pfx);
	bool ok = SpInk2EmitBf16RowSlice(&w, &pctx->ckpt, s, "embed", c->vocab, c->hidden, rank * vr, vr);
	if (ok && c->has_head)
		ok = SpInk2EmitBf16RowSlice(&w, &pctx->ckpt, "lm_head.weight", "head", c->vocab, c->hidden, rank * vr, vr);
	snprintf(s, sizeof(s), "%snorm.weight", c->pfx);
	ok = ok && SpR1EmitF32(&w, &pctx->ckpt, s, "head_norm", c->hidden, 0u, c->hidden, 0u);
	for (uint32_t l = 0u; ok && l < c->layers; ++l)
		ok = GemmaEmitLayer(&ctx, l);
	GemmaFormatCfgJson(&ctx, cfg, sizeof(cfg));
	const char *cn = GemmaCodecName(c);
	if (ok)
		ok = SpWriterFinalizeJson(&w, cfg, cn);
	if (ok)
		printf("WROTE %s tensors=%zu codec=%s\n", w.final_path, w.entry_count, cn);
	else
		SpWriterCleanupPayload(&w);
	sp_writer_destroy(&w);
	return ok;
}

static bool GemmaApplyArg(const char *flag, const char *val, GemmaCliArgs *args, bool *known)
{
	*known = true;
	if (!strcmp(flag, "--source")) {
		args->source_dir = val;
		return true;
	}
	if (!strcmp(flag, "--out")) {
		args->out_dir = val;
		return true;
	}
	if (!strcmp(flag, "--name")) {
		args->pack_name = val;
		return true;
	}
	if (!strcmp(flag, "--tp"))
		return SpParseArgU32(val, &args->tp);
	if (!strcmp(flag, "--rank"))
		return SpParseRankArg(val, &args->only_rank);
	if (!strcmp(flag, "--dtype"))
		return SpParseDtypeFlag(val, &args->lin_c, false);
	if (!strcmp(flag, "--expert-dtype"))
		return SpParseDtypeFlag(val, &args->exp_c, false);
	*known = false;
	return false;
}

static int32_t GemmaParseCli(int32_t argc, char **argv, GemmaCliArgs *args)
{
	bool aok = true;
	*args = (GemmaCliArgs){ 0, 0, "gemma4", 1u, -1, SPARK_WEIGHT_CODEC_BF16, 0u };
	for (int32_t i = 0; i < argc; i += 2) {
		bool known = false;
		bool step = (i + 1 < argc) && GemmaApplyArg(argv[i], argv[i + 1], args, &known);
		if (i + 1 >= argc || !known) {
			fprintf(stderr, "sparkpipe_pack pack-gemma4: unexpected argument %s\n", argv[i]);
			return 2;
		}
		aok = step && aok;
	}
	bool req_ok = aok && args->source_dir && args->out_dir && SpIsSafeName(args->pack_name);
	if (!req_ok || !sp_pack_tp_ok(args->tp) || args->only_rank >= (int32_t)args->tp) {
		fprintf(stderr,
			"usage: sparkpipe_pack pack-gemma4 --source <dir> --out <dir>"
			" [--tp 1|2|4|8|16] [--rank R] [--name gemma4]"
			" [--dtype bf16|fp8|nvfp4] [--expert-dtype bf16|fp8|nvfp4]\n");
		return 2;
	}
	return 0;
}

static size_t GemmaMaxScratchElems(const SpGemma4Cfg *c, uint32_t tp)
{
	uint32_t max_hd = c->f_dim > c->s_dim ? c->f_dim : c->s_dim;
	uint32_t max_kvh = c->f_kvh > c->s_kvh ? c->f_kvh : c->s_kvh;
	uint32_t ffn_pad = (((c->inter / tp) + 63u) / 64u) * 64u;
	size_t cap = (size_t)2u * ffn_pad * c->hidden;
	size_t qkv_el = (size_t)(((c->heads + 2u * max_kvh) * max_hd) / tp) * c->hidden;
	if (qkv_el > cap)
		cap = qkv_el;
	if (c->has_moe) {
		size_t moe_el = (size_t)(c->experts / tp) * c->moe_inter * c->hidden;
		if (moe_el > cap)
			cap = moe_el;
	}
	return cap > 0u ? cap : 1u;
}

static void gemma_ctx_destroy(GemmaPackCtx *pctx)
{
	free(pctx->scratch);
	pctx->scratch = 0;
	pctx->scratch_cap = 0u;
	SpCheckpointDestroy(&pctx->ckpt);
}

static bool gemma_ctx_init(GemmaPackCtx *pctx)
{
	const GemmaCliArgs *args = &pctx->args;
	SpGemma4Cfg *c = &pctx->cfg;
	if (!SpCheckpointLoad(args->source_dir, &pctx->ckpt))
		return false;
	bool ok = GemmaLoadCfg(args->source_dir, &pctx->ckpt, c) &&
		(c->vocab % args->tp) == 0u && (c->heads % args->tp) == 0u;
	ok = ok && (c->inter % args->tp) == 0u && (!c->has_moe || (c->experts % args->tp) == 0u);
	if (!ok || !SpMakeDirs(args->out_dir)) {
		fprintf(stderr, "sparkpipe_pack pack-gemma4: invalid config or tp=%u in %s\n",
			args->tp, args->source_dir);
		gemma_ctx_destroy(pctx);
		return false;
	}
	c->lin_codec = args->lin_c;
	c->exp_codec = args->exp_c != 0u ? args->exp_c : args->lin_c;
	pctx->scratch_cap = GemmaMaxScratchElems(c, args->tp);
	pctx->scratch = (uint16_t *)malloc(pctx->scratch_cap * sizeof(uint16_t));
	if (!pctx->scratch) {
		gemma_ctx_destroy(pctx);
		return false;
	}
	return true;
}

static int32_t SpCmdPackGemma4(int32_t argc, char **argv)
{
	GemmaPackCtx pctx = {0};
	int32_t parse_rc = GemmaParseCli(argc, argv, &pctx.args);
	if (parse_rc != 0)
		return parse_rc;
	if (!gemma_ctx_init(&pctx))
		return 1;
	uint32_t r_beg = pctx.args.only_rank >= 0 ? (uint32_t)pctx.args.only_rank : 0u;
	uint32_t r_end = pctx.args.only_rank >= 0 ? (uint32_t)pctx.args.only_rank + 1u : pctx.args.tp;
	bool ok = true;
	for (uint32_t r = r_beg; ok && r < r_end; ++r)
		ok = GemmaPackRank(&pctx, r);
	gemma_ctx_destroy(&pctx);
	return ok ? 0 : 1;
}
