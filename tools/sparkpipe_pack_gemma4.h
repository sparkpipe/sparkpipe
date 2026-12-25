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

typedef struct SpG4EmitCtx {
	SpRankWriter *w;
	const SpCheckpoint *ckpt;
	const SpGemma4Cfg *c;
	uint32_t tp;
	uint32_t rank;
} SpG4EmitCtx;

typedef struct SpG4ColSlice {
	uint32_t rows;
	uint32_t tot_c;
	uint32_t c0;
	uint32_t real_c;
	uint32_t pad_c;
} SpG4ColSlice;

typedef struct SpG4CliArgs {
	const char *source_dir;
	const char *out_dir;
	const char *pack_name;
	uint32_t tp;
	int32_t only_rank;
	uint32_t lin_c;
	uint32_t exp_c;
} SpG4CliArgs;

static bool G4ParseRequiredJson(const SparkJsonDocument *doc, int32_t tc, SpGemma4Cfg *c)
{
	if (!SpQ4JsonU32(doc, tc, "hidden_size", &c->hidden, 0u, true) ||
		!SpQ4JsonU32(doc, tc, "num_hidden_layers", &c->layers, 0u, true) ||
		!SpQ4JsonU32(doc, tc, "vocab_size", &c->vocab, 0u, true)) {
		return false;
	}
	if (!SpQ4JsonU32(doc, tc, "intermediate_size", &c->inter, 0u, true) ||
		!SpQ4JsonU32(doc, tc, "num_attention_heads", &c->heads, 0u, true)) {
		return false;
	}
	if (c->layers == 0u || c->layers > 96u || c->heads == 0u) {
		return false;
	}
	return c->hidden != 0u && c->vocab != 0u && c->inter != 0u;
}

static bool G4ParseOptionalJson(const SparkJsonDocument *doc, int32_t tc, SpGemma4Cfg *c)
{
	int32_t tok;
	uint32_t l;
	if (!SpQ4JsonU32(doc, tc, "num_key_value_heads", &c->s_kvh, c->heads, false) ||
		!SpQ4JsonU32(doc, tc, "head_dim", &c->s_dim, c->hidden / c->heads, false)) {
		return false;
	}
	if (!SpQ4JsonU32(doc, tc, "num_global_key_value_heads", &c->f_kvh, c->s_kvh, false) ||
		!SpQ4JsonU32(doc, tc, "global_head_dim", &c->f_dim, c->s_dim, false)) {
		return false;
	}
	if (!SpQ4JsonU32(doc, tc, "num_experts", &c->experts, 0u, false) ||
		!SpQ4JsonU32(doc, tc, "top_k_experts", &c->top_k, 0u, false) ||
		!SpQ4JsonU32(doc, tc, "moe_intermediate_size", &c->moe_inter, 0u, false)) {
		return false;
	}
	tok = SparkJsonFindObjectMember(doc, tc, "sliding_window");
	if (tok >= 0) {
		uint64_t val = 0u;
		if (SparkJsonGetUInt64(doc, tok, &val) == SPARK_STATUS_OK && val <= UINT32_MAX) {
			c->window = (uint32_t)val;
		}
	}
	tok = SparkJsonFindObjectMember(doc, tc, "attention_k_eq_v");
	if (tok >= 0) {
		bool bv = false;
		if (SparkJsonGetBoolean(doc, tok, &bv) == SPARK_STATUS_OK) {
			c->k_eq_v = bv;
		}
	}
	tok = SparkJsonFindObjectMember(doc, tc, "model_type");
	if (tok >= 0 && SparkJsonStringEquals(doc, tok, "muse_glimmer_text")) {
		c->centered_norms = true;
	}
	tok = SparkJsonFindObjectMember(doc, tc, "layer_types");
	if (tok >= 0 &&
		SparkJsonTokenIsType(doc, tok, SPARK_JSON_TOKEN_ARRAY) &&
		SparkJsonGetArrayElementCount(doc, tok) == c->layers) {
		for (l = 0u; l < c->layers; ++l) {
			int32_t elem = SparkJsonGetArrayElement(doc, tok, l);
			c->is_full[l] = SparkJsonStringEquals(doc, elem, "full_attention") ? 1u : 0u;
		}
	} else {
		for (l = 0u; l < c->layers; ++l) {
			c->is_full[l] = 1u;
		}
	}
	return true;
}

static void G4ProbeCheckpoint(const SpCheckpoint *ckpt, SpGemma4Cfg *c)
{
	char probe[SP_NAME_CAP];
	c->pfx = SpFindTensor(ckpt, "model.language_model.embed_tokens.weight") != 0
		? "model.language_model."
		: "model.";
	c->has_head = SpFindTensor(ckpt, "lm_head.weight") != 0;
	snprintf(probe, sizeof(probe), "%slayers.0.pre_feedforward_layernorm.weight", c->pfx);
	c->pre_norm = SpFindTensor(ckpt, probe) == 0;
	snprintf(probe, sizeof(probe), "%slayers.0.self_attn.q_norm.weight", c->pfx);
	c->has_qk_norm = SpFindTensor(ckpt, probe) != 0;
	snprintf(probe, sizeof(probe), "%slayers.0.layer_scalar", c->pfx);
	c->has_scalar = SpFindTensor(ckpt, probe) != 0;
	snprintf(probe, sizeof(probe), "%slayers.0.self_attn.gate_proj.weight", c->pfx);
	c->has_attn_gate = SpFindTensor(ckpt, probe) != 0;
	snprintf(probe, sizeof(probe), "%slayers.0.mlp.gate_up_proj.weight", c->pfx);
	c->fused_mlp = SpFindTensor(ckpt, probe) != 0;
	snprintf(probe, sizeof(probe), "%slayers.0.experts.gate_up_proj", c->pfx);
	c->has_moe = c->experts > 0u && SpFindTensor(ckpt, probe) != 0;
}

static bool SpG4LoadCfg(const char *source_dir, const SpCheckpoint *ckpt, SpGemma4Cfg *c)
{
	SparkJsonDocument doc;
	char path[SP_PATH_CAP];
	int32_t root;
	int32_t tc;
	bool ok;
	memset(c, 0, sizeof(*c));
	c->lin_codec = SPARK_WEIGHT_CODEC_BF16;
	c->exp_codec = SPARK_WEIGHT_CODEC_BF16;
	SparkJsonDocumentReset(&doc);
	snprintf(path, sizeof(path), "%s/config.json", source_dir);
	if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) {
		return false;
	}
	root = SparkJsonGetRootToken(&doc);
	tc = SparkJsonFindObjectMember(&doc, root, "text_config");
	if (tc < 0) {
		tc = root;
	}
	ok = G4ParseRequiredJson(&doc, tc, c) && G4ParseOptionalJson(&doc, tc, c);
	SparkJsonDocumentDestroy(&doc);
	if (!ok) {
		return false;
	}
	G4ProbeCheckpoint(ckpt, c);
	if (c->s_kvh == 0u || c->s_dim == 0u || c->f_kvh == 0u || c->f_dim == 0u) {
		return false;
	}
	return !c->has_moe || (c->top_k > 0u && c->moe_inter > 0u);
}

static bool G4EmitColsQ(
	const SpG4EmitCtx *ctx,
	const char *src,
	const char *dst,
	const SpG4ColSlice *sl)
{
	uint64_t need = (uint64_t)sl->rows * sl->tot_c * sizeof(uint16_t);
	const uint8_t *sp = SpQ4TypedRaw(ctx->ckpt, src, SP_DTYPE_BF16, need);
	uint16_t *dp = sp != 0 ? (uint16_t *)calloc((size_t)sl->rows * sl->pad_c, sizeof(uint16_t)) : 0;
	bool ok = dp != 0 && sl->c0 <= sl->tot_c && sl->real_c <= sl->tot_c - sl->c0;
	uint32_t r;
	ok = ok && sl->real_c <= sl->pad_c;
	for (r = 0u; ok && r < sl->rows; ++r) {
		memcpy(
			dp + (size_t)r * sl->pad_c,
			sp + ((size_t)r * sl->tot_c + sl->c0) * sizeof(uint16_t),
			(size_t)sl->real_c * sizeof(uint16_t));
	}
	ok = ok && SpEmitQuantBf16(ctx->w, dst, dp, 1u, sl->rows, sl->pad_c, ctx->c->lin_codec, false);
	free(dp);
	return ok;
}

static uint32_t G4QkvTakeSegment(
	uint32_t global_row,
	uint32_t qw,
	uint32_t kvw,
	uint32_t seg_out[3])
{
	if (global_row < qw) {
		seg_out[0] = qw;
		seg_out[1] = global_row;
		seg_out[2] = qw - global_row;
		return 0u;
	}
	if (global_row < qw + kvw) {
		seg_out[0] = kvw;
		seg_out[1] = global_row - qw;
		seg_out[2] = qw + kvw - global_row;
		return 1u;
	}
	seg_out[0] = kvw;
	seg_out[1] = global_row - qw - kvw;
	seg_out[2] = qw + 2u * kvw - global_row;
	return 2u;
}

static bool G4EmitQkv(const SpG4EmitCtx *ctx, uint32_t l)
{
	const SpGemma4Cfg *c = ctx->c;
	bool full = c->is_full[l] != 0u;
	bool keqv = full && c->k_eq_v;
	uint32_t hd = full ? c->f_dim : c->s_dim;
	uint32_t kvh = full ? c->f_kvh : c->s_kvh;
	uint32_t qw = c->heads * hd;
	uint32_t kvw = kvh * hd;
	uint32_t fused = qw + (keqv ? kvw : 2u * kvw);
	uint32_t nr = fused / ctx->tp;
	uint32_t r0 = ctx->rank * nr;
	char names[3][SP_NAME_CAP];
	char dst[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	uint16_t *buf = (uint16_t *)malloc((size_t)nr * c->hidden * sizeof(uint16_t));
	uint32_t done = 0u;
	bool ok = buf != 0 && (fused % ctx->tp) == 0u;
	snprintf(names[0], sizeof(names[0]), "%slayers.%u.self_attn.q_proj.weight", c->pfx, l);
	snprintf(names[1], sizeof(names[1]), "%slayers.%u.self_attn.k_proj.weight", c->pfx, l);
	snprintf(names[2], sizeof(names[2]), "%slayers.%u.self_attn.v_proj.weight", c->pfx, l);
	snprintf(dst, sizeof(dst), "layers.%u.attn_qkv", l);
	while (ok && done < nr) {
		uint32_t seg[3];
		uint32_t which = G4QkvTakeSegment(r0 + done, qw, kvw, seg);
		uint32_t take = seg[2] > (nr - done) ? (nr - done) : seg[2];
		ok = SpR1CopyBf16Rows(
			ctx->ckpt, names[which], seg[0], c->hidden, seg[1], take, buf + (size_t)done * c->hidden);
		done += take;
	}
	ok = ok && SpEmitQuantBf16(ctx->w, dst, buf, 1u, nr, c->hidden, c->lin_codec, false);
	free(buf);
	return ok;
}

static bool G4EmitMoeMeta(const SpG4EmitCtx *ctx, uint32_t l)
{
	const SpGemma4Cfg *c = ctx->c;
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	const char *f32_pairs[5][2] = {
		{ "router.scale", "router_scale" },
		{ "router.per_expert_scale", "expert_scale" },
		{ "post_feedforward_layernorm_1.weight", "post_ff_norm_1" },
		{ "pre_feedforward_layernorm_2.weight", "pre_ff_norm_2" },
		{ "post_feedforward_layernorm_2.weight", "post_ff_norm_2" }
	};
	uint32_t i;
	snprintf(s, sizeof(s), "%slayers.%u.router.proj.weight", c->pfx, l);
	snprintf(d, sizeof(d), "layers.%u.router_proj", l);
	if (!SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s, d, c->experts, c->hidden, 0u, c->experts, false)) {
		return false;
	}
	for (i = 0u; i < 5u; ++i) {
		uint32_t len = (i == 1u) ? c->experts : c->hidden;
		snprintf(s, sizeof(s), "%slayers.%u.%s", c->pfx, l, f32_pairs[i][0]);
		snprintf(d, sizeof(d), "layers.%u.%s", l, f32_pairs[i][1]);
		if (!SpR1EmitF32(ctx->w, ctx->ckpt, s, d, len, 0u, len, 0u)) {
			return false;
		}
	}
	return true;
}

static bool G4EmitMoe(const SpG4EmitCtx *ctx, uint32_t l)
{
	const SpGemma4Cfg *c = ctx->c;
	uint32_t le = c->experts / ctx->tp;
	uint32_t e0 = ctx->rank * le;
	size_t elems = (size_t)c->moe_inter * c->hidden;
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	const uint8_t *rgu;
	const uint8_t *rdn;
	uint16_t *b1;
	uint16_t *b3;
	bool ok;
	if ((c->experts % ctx->tp) != 0u || !G4EmitMoeMeta(ctx, l)) {
		return false;
	}
	b1 = (uint16_t *)malloc((size_t)le * elems * sizeof(uint16_t));
	b3 = (uint16_t *)malloc((size_t)le * elems * sizeof(uint16_t));
	snprintf(s, sizeof(s), "%slayers.%u.experts.gate_up_proj", c->pfx, l);
	rgu = SpQ4TypedRaw(ctx->ckpt, s, SP_DTYPE_BF16, (uint64_t)c->experts * 2u * elems * sizeof(uint16_t));
	snprintf(s, sizeof(s), "%slayers.%u.experts.down_proj", c->pfx, l);
	rdn = SpQ4TypedRaw(ctx->ckpt, s, SP_DTYPE_BF16, (uint64_t)c->experts * elems * sizeof(uint16_t));
	ok = b1 != 0 && b3 != 0 && rgu != 0 && rdn != 0;
	for (uint32_t i = 0u; ok && i < le; ++i) {
		const uint16_t *ep = (const uint16_t *)rgu + (size_t)(e0 + i) * 2u * elems;
		memcpy(b1 + (size_t)i * elems, ep, elems * sizeof(uint16_t));
		memcpy(b3 + (size_t)i * elems, ep + elems, elems * sizeof(uint16_t));
	}
	snprintf(d, sizeof(d), "layers.%u.moe_w1", l);
	ok = ok && SpEmitQuantBf16(ctx->w, d, b1, le, c->moe_inter, c->hidden, c->exp_codec, false);
	snprintf(d, sizeof(d), "layers.%u.moe_w3", l);
	ok = ok && SpEmitQuantBf16(ctx->w, d, b3, le, c->moe_inter, c->hidden, c->exp_codec, false);
	snprintf(d, sizeof(d), "layers.%u.moe_w2", l);
	if (ok) {
		const uint16_t *dn_ptr = (const uint16_t *)(rdn + (size_t)e0 * elems * sizeof(uint16_t));
		ok = SpEmitQuantBf16(ctx->w, d, dn_ptr, le, c->hidden, c->moe_inter, c->exp_codec, false);
	}
	free(b1);
	free(b3);
	return ok;
}

static bool G4EmitLayerNorms(const SpG4EmitCtx *ctx, uint32_t l)
{
	const SpGemma4Cfg *c = ctx->c;
	uint32_t hd = c->is_full[l] != 0u ? c->f_dim : c->s_dim;
	float nadd = c->centered_norms ? 1.0f : 0.0f;
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(s, sizeof(s), "%slayers.%u.input_layernorm.weight", c->pfx, l);
	snprintf(d, sizeof(d), "layers.%u.input_norm", l);
	if (!SpQ4EmitF32(ctx->w, ctx->ckpt, s, d, 0u, c->hidden, nadd)) {
		return false;
	}
	if (c->pre_norm) {
		snprintf(s, sizeof(s), "%slayers.%u.post_attention_layernorm.weight", c->pfx, l);
		snprintf(d, sizeof(d), "layers.%u.pre_ff_norm", l);
		if (!SpQ4EmitF32(ctx->w, ctx->ckpt, s, d, 0u, c->hidden, nadd)) {
			return false;
		}
	} else {
		snprintf(s, sizeof(s), "%slayers.%u.post_attention_layernorm.weight", c->pfx, l);
		snprintf(d, sizeof(d), "layers.%u.post_attn_norm", l);
		if (!SpQ4EmitF32(ctx->w, ctx->ckpt, s, d, 0u, c->hidden, nadd)) {
			return false;
		}
		snprintf(s, sizeof(s), "%slayers.%u.pre_feedforward_layernorm.weight", c->pfx, l);
		snprintf(d, sizeof(d), "layers.%u.pre_ff_norm", l);
		if (!SpQ4EmitF32(ctx->w, ctx->ckpt, s, d, 0u, c->hidden, nadd)) {
			return false;
		}
		snprintf(s, sizeof(s), "%slayers.%u.post_feedforward_layernorm.weight", c->pfx, l);
		snprintf(d, sizeof(d), "layers.%u.post_ff_norm", l);
		if (!SpQ4EmitF32(ctx->w, ctx->ckpt, s, d, 0u, c->hidden, nadd)) {
			return false;
		}
	}
	if (c->has_scalar) {
		snprintf(s, sizeof(s), "%slayers.%u.layer_scalar", c->pfx, l);
		snprintf(d, sizeof(d), "layers.%u.layer_scalar", l);
		if (!SpR1EmitF32(ctx->w, ctx->ckpt, s, d, 1u, 0u, 1u, 0u)) {
			return false;
		}
	}
	if (!c->has_qk_norm) {
		return true;
	}
	snprintf(s, sizeof(s), "%slayers.%u.self_attn.q_norm.weight", c->pfx, l);
	snprintf(d, sizeof(d), "layers.%u.attn_q_norm", l);
	if (!SpR1EmitF32(ctx->w, ctx->ckpt, s, d, hd, 0u, hd, 0u)) {
		return false;
	}
	snprintf(s, sizeof(s), "%slayers.%u.self_attn.k_norm.weight", c->pfx, l);
	snprintf(d, sizeof(d), "layers.%u.attn_k_norm", l);
	return SpR1EmitF32(ctx->w, ctx->ckpt, s, d, hd, 0u, hd, 0u);
}

static bool G4EmitLayerFfn(const SpG4EmitCtx *ctx, uint32_t l)
{
	const SpGemma4Cfg *c = ctx->c;
	uint32_t ffn_real = c->inter / ctx->tp;
	uint32_t ffn_pad = ((ffn_real + 63u) / 64u) * 64u;
	uint16_t *bgu = (uint16_t *)calloc((size_t)2u * ffn_pad * c->hidden, sizeof(uint16_t));
	char s[SP_NAME_CAP];
	char s2[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	SpG4ColSlice dn_slice = { c->hidden, c->inter, ctx->rank * ffn_real, ffn_real, ffn_pad };
	bool ok = bgu != 0;
	if (ok && c->fused_mlp) {
		snprintf(s, sizeof(s), "%slayers.%u.mlp.gate_up_proj.weight", c->pfx, l);
		ok = SpR1CopyBf16Rows(
				ctx->ckpt, s, 2u * c->inter, c->hidden, ctx->rank * ffn_real, ffn_real, bgu) &&
			SpR1CopyBf16Rows(
				ctx->ckpt,
				s,
				2u * c->inter,
				c->hidden,
				c->inter + ctx->rank * ffn_real,
				ffn_real,
				bgu + (size_t)ffn_pad * c->hidden);
	} else if (ok) {
		snprintf(s, sizeof(s), "%slayers.%u.mlp.gate_proj.weight", c->pfx, l);
		snprintf(s2, sizeof(s2), "%slayers.%u.mlp.up_proj.weight", c->pfx, l);
		ok = SpR1CopyBf16Rows(
				ctx->ckpt, s, c->inter, c->hidden, ctx->rank * ffn_real, ffn_real, bgu) &&
			SpR1CopyBf16Rows(
				ctx->ckpt,
				s2,
				c->inter,
				c->hidden,
				ctx->rank * ffn_real,
				ffn_real,
				bgu + (size_t)ffn_pad * c->hidden);
	}
	snprintf(d, sizeof(d), "layers.%u.ffn_gate_up", l);
	ok = ok && SpEmitQuantBf16(ctx->w, d, bgu, 1u, 2u * ffn_pad, c->hidden, c->lin_codec, false);
	free(bgu);
	if (!ok) {
		return false;
	}
	snprintf(s, sizeof(s), "%slayers.%u.mlp.down_proj.weight", c->pfx, l);
	snprintf(d, sizeof(d), "layers.%u.ffn_down", l);
	return G4EmitColsQ(ctx, s, d, &dn_slice);
}

static bool G4EmitLayer(const SpG4EmitCtx *ctx, uint32_t l)
{
	const SpGemma4Cfg *c = ctx->c;
	uint32_t hd = c->is_full[l] != 0u ? c->f_dim : c->s_dim;
	uint32_t qw = c->heads * hd;
	uint32_t ql = qw / ctx->tp;
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	SpG4ColSlice o_slice = { c->hidden, qw, ctx->rank * ql, ql, ql };
	if (!G4EmitLayerNorms(ctx, l) || !G4EmitQkv(ctx, l)) {
		return false;
	}
	if (c->has_attn_gate) {
		uint16_t *bg = (uint16_t *)malloc((size_t)ql * c->hidden * sizeof(uint16_t));
		bool ok;
		snprintf(s, sizeof(s), "%slayers.%u.self_attn.gate_proj.weight", c->pfx, l);
		snprintf(d, sizeof(d), "layers.%u.attn_gate", l);
		ok = bg != 0 &&
			SpR1CopyBf16Rows(ctx->ckpt, s, qw, c->hidden, ctx->rank * ql, ql, bg) &&
			SpEmitQuantBf16(ctx->w, d, bg, 1u, ql, c->hidden, c->lin_codec, false);
		free(bg);
		if (!ok) {
			return false;
		}
	}
	snprintf(s, sizeof(s), "%slayers.%u.self_attn.o_proj.weight", c->pfx, l);
	snprintf(d, sizeof(d), "layers.%u.attn_out", l);
	if (!G4EmitColsQ(ctx, s, d, &o_slice) || !G4EmitLayerFfn(ctx, l)) {
		return false;
	}
	return !c->has_moe || G4EmitMoe(ctx, l);
}

static const char *G4CodecName(const SpGemma4Cfg *c)
{
	if (c->lin_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1) {
		return "nvfp4_e2m1";
	}
	if (c->lin_codec == SPARK_WEIGHT_CODEC_FP8_E4M3) {
		return "fp8_e4m3";
	}
	if (c->has_moe && c->exp_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1) {
		return "bf16_nvfp4";
	}
	return "bf16";
}

static void G4FormatCfgJson(const SpG4EmitCtx *ctx, char *cfg, size_t cap)
{
	const SpGemma4Cfg *c = ctx->c;
	uint32_t vr = c->vocab / ctx->tp;
	uint32_t ffn_real = c->inter / ctx->tp;
	uint32_t ffn_pad = ((ffn_real + 63u) / 64u) * 64u;
	if (c->has_moe) {
		uint32_t le = c->experts / ctx->tp;
		snprintf(
			cfg,
			cap,
			"\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"vocab\":%u,"
			"\"vocab_first\":%u,\"vocab_rows\":%u,\"sliding_window\":%u,\"ffn_rows\":%u,"
			"\"experts\":%u,\"local_experts\":%u,\"expert_first\":%u,\"top_k\":%u",
			ctx->tp,
			ctx->rank,
			c->hidden,
			c->layers,
			c->vocab,
			ctx->rank * vr,
			vr,
			c->window,
			ffn_pad,
			c->experts,
			le,
			ctx->rank * le,
			c->top_k);
	} else {
		snprintf(
			cfg,
			cap,
			"\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"vocab\":%u,"
			"\"vocab_first\":%u,\"vocab_rows\":%u,\"sliding_window\":%u,\"ffn_rows\":%u",
			ctx->tp,
			ctx->rank,
			c->hidden,
			c->layers,
			c->vocab,
			ctx->rank * vr,
			vr,
			c->window,
			ffn_pad);
	}
}

static bool SpG4PackRank(
	const SpCheckpoint *ckpt,
	const SpGemma4Cfg *c,
	const SpG4CliArgs *args,
	uint32_t rank)
{
	uint32_t vr = c->vocab / args->tp;
	SpRankWriter w;
	SpG4EmitCtx ctx;
	char s[SP_NAME_CAP];
	char cfg[768];
	const char *cn = G4CodecName(c);
	uint32_t l;
	bool ok;
	memset(&w, 0, sizeof(w));
	w.rank = rank;
	snprintf(
		w.final_path,
		sizeof(w.final_path),
		"%s/%s.tp%u.rank%02u.pack",
		args->out_dir,
		args->pack_name,
		args->tp,
		rank);
	snprintf(
		w.payload_path,
		sizeof(w.payload_path),
		"%s/%s.tp%u.rank%02u.pack.payload",
		args->out_dir,
		args->pack_name,
		args->tp,
		rank);
	w.payload_fp = fopen(w.payload_path, "wb");
	if (w.payload_fp == 0) {
		return false;
	}
	ctx = (SpG4EmitCtx){ &w, ckpt, c, args->tp, rank };
	snprintf(s, sizeof(s), "%sembed_tokens.weight", c->pfx);
	ok = SpInk2EmitBf16RowSlice(&w, ckpt, s, "embed", c->vocab, c->hidden, rank * vr, vr);
	if (ok && c->has_head) {
		ok = SpInk2EmitBf16RowSlice(
			&w, ckpt, "lm_head.weight", "head", c->vocab, c->hidden, rank * vr, vr);
	}
	snprintf(s, sizeof(s), "%snorm.weight", c->pfx);
	ok = ok && SpR1EmitF32(&w, ckpt, s, "head_norm", c->hidden, 0u, c->hidden, 0u);
	for (l = 0u; ok && l < c->layers; ++l) {
		ok = G4EmitLayer(&ctx, l);
	}
	G4FormatCfgJson(&ctx, cfg, sizeof(cfg));
	if (ok) {
		ok = SpWriterFinalizeJson(&w, cfg, cn);
	}
	if (ok) {
		printf("WROTE %s tensors=%zu codec=%s\n", w.final_path, w.entry_count, cn);
	} else {
		SpWriterCleanupPayload(&w);
	}
	free(w.entries);
	return ok;
}

static int32_t G4ParseCli(int32_t argc, char **argv, SpG4CliArgs *args)
{
	int32_t i;
	bool aok = true;
	memset(args, 0, sizeof(*args));
	args->pack_name = "gemma4";
	args->tp = 1u;
	args->only_rank = -1;
	args->lin_c = SPARK_WEIGHT_CODEC_BF16;
	for (i = 0; i < argc; ++i) {
		if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) {
			args->source_dir = argv[++i];
		} else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
			args->out_dir = argv[++i];
		} else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) {
			args->pack_name = argv[++i];
		} else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc) {
			aok = aok && SpParseArgU32(argv[++i], &args->tp);
		} else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) {
			aok = aok && SpParseRankArg(argv[++i], &args->only_rank);
		} else if (strcmp(argv[i], "--dtype") == 0 && i + 1 < argc) {
			aok = aok && SpParseDtypeFlag(argv[++i], &args->lin_c, false);
		} else if (strcmp(argv[i], "--expert-dtype") == 0 && i + 1 < argc) {
			aok = aok && SpParseDtypeFlag(argv[++i], &args->exp_c, false);
		} else {
			fprintf(stderr, "sparkpipe_pack pack-gemma4: unexpected argument %s\n", argv[i]);
			return 2;
		}
	}
	if (!aok || args->source_dir == 0 || args->out_dir == 0 || !SpIsSafeName(args->pack_name)) {
		fprintf(
			stderr,
			"usage: sparkpipe_pack pack-gemma4 --source <dir> --out <dir>"
			" [--tp 1|2|4|8|16] [--rank R] [--name gemma4]"
			" [--dtype bf16|fp8|nvfp4] [--expert-dtype bf16|fp8|nvfp4]\n");
		return 2;
	}
	if ((args->tp != 1u && args->tp != 2u && args->tp != 4u && args->tp != 8u && args->tp != 16u) ||
		args->only_rank >= (int32_t)args->tp) {
		fprintf(
			stderr,
			"usage: sparkpipe_pack pack-gemma4 --source <dir> --out <dir>"
			" [--tp 1|2|4|8|16] [--rank R] [--name gemma4]"
			" [--dtype bf16|fp8|nvfp4] [--expert-dtype bf16|fp8|nvfp4]\n");
		return 2;
	}
	return 0;
}

static int32_t SpCmdPackGemma4(int32_t argc, char **argv)
{
	SpG4CliArgs args;
	SpGemma4Cfg c;
	SpCheckpoint ckpt;
	uint32_t r_beg;
	uint32_t r_end;
	uint32_t r;
	bool ok = true;
	int32_t parse_rc = G4ParseCli(argc, argv, &args);
	if (parse_rc != 0) {
		return parse_rc;
	}
	memset(&ckpt, 0, sizeof(ckpt));
	if (!SpCheckpointLoad(args.source_dir, &ckpt)) {
		return 1;
	}
	if (!SpG4LoadCfg(args.source_dir, &ckpt, &c) ||
		(c.vocab % args.tp) != 0u ||
		(c.heads % args.tp) != 0u ||
		(c.inter % args.tp) != 0u ||
		(c.has_moe && (c.experts % args.tp) != 0u) ||
		!SpMakeDirs(args.out_dir)) {
		fprintf(
			stderr,
			"sparkpipe_pack pack-gemma4: invalid config or tp=%u in %s\n",
			args.tp,
			args.source_dir);
		SpCheckpointDestroy(&ckpt);
		return 1;
	}
	c.lin_codec = args.lin_c;
	c.exp_codec = args.exp_c != 0u ? args.exp_c : args.lin_c;
	r_beg = args.only_rank >= 0 ? (uint32_t)args.only_rank : 0u;
	r_end = args.only_rank >= 0 ? (uint32_t)args.only_rank + 1u : args.tp;
	for (r = r_beg; ok && r < r_end; ++r) {
		ok = SpG4PackRank(&ckpt, &c, &args, r);
	}
	SpCheckpointDestroy(&ckpt);
	return ok ? 0 : 1;
}
