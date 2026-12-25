#pragma once

#include "sparkpipe/spark_keye_vl_model.h"

typedef struct SpKeyeCfg {
	uint32_t hidden;
	uint32_t layers;
	uint32_t dense_layers;
	uint32_t vocab;
	uint32_t heads;
	uint32_t q_lora;
	uint32_t kv_lora;
	uint32_t qk_nope;
	uint32_t qk_rope;
	uint32_t v_dim;
	uint32_t dense_inter;
	uint32_t moe_inter;
	uint32_t experts;
	uint32_t top_k;
	uint32_t n_group;
	uint32_t topk_group;
	uint32_t yarn_orig;
	float rope_theta;
	float yarn_factor;
	float yarn_beta_fast;
	float yarn_beta_slow;
} SpKeyeCfg;

typedef struct SpKeyeEmitCtx {
	SpRankWriter *w;
	const SpCheckpoint *ckpt;
	const SpKeyeCfg *c;
	uint32_t tp;
	uint32_t rank;
	bool is_fp8;
} SpKeyeEmitCtx;

typedef struct SpKeyeCliArgs {
	const char *source_dir;
	const char *out_dir;
	const char *pack_name;
	uint32_t tp;
	int32_t only_rank;
} SpKeyeCliArgs;

static void KeyeInitDefaults(SpKeyeCfg *c)
{
	memset(c, 0, sizeof(*c));
	c->hidden = SPARK_KEYE_VL_MODEL_HIDDEN;
	c->layers = SPARK_KEYE_VL_MODEL_LAYERS;
	c->dense_layers = SPARK_KEYE_VL_MODEL_DENSE_LAYERS;
	c->vocab = SPARK_KEYE_VL_MODEL_VOCAB;
	c->heads = SPARK_KEYE_VL_MODEL_HEADS;
	c->q_lora = SPARK_KEYE_VL_MODEL_Q_LORA;
	c->kv_lora = SPARK_KEYE_VL_MODEL_KV_LORA;
	c->qk_nope = SPARK_KEYE_VL_MODEL_QK_NOPE;
	c->qk_rope = SPARK_KEYE_VL_MODEL_QK_ROPE;
	c->v_dim = SPARK_KEYE_VL_MODEL_V_DIM;
	c->dense_inter = SPARK_KEYE_VL_MODEL_DENSE_INTER;
	c->moe_inter = SPARK_KEYE_VL_MODEL_MOE_INTER;
	c->experts = SPARK_KEYE_VL_MODEL_EXPERTS;
	c->top_k = SPARK_KEYE_VL_MODEL_TOP_K;
	c->n_group = SPARK_KEYE_VL_MODEL_N_GROUP;
	c->topk_group = SPARK_KEYE_VL_MODEL_TOPK_GROUP;
	c->rope_theta = (float)SPARK_KEYE_VL_MODEL_ROPE_THETA;
	c->yarn_orig = (uint32_t)SPARK_KEYE_VL_MODEL_YARN_ORIG;
	c->yarn_factor = (float)SPARK_KEYE_VL_MODEL_YARN_FACTOR;
	c->yarn_beta_fast = (float)SPARK_KEYE_VL_MODEL_YARN_BETA_FAST;
	c->yarn_beta_slow = (float)SPARK_KEYE_VL_MODEL_YARN_BETA_SLOW;
}

static bool KeyeDimsValid(const SpKeyeCfg *c)
{
	if (c->hidden == 0u || c->layers == 0u || c->dense_layers > c->layers) {
		return false;
	}
	if (c->vocab == 0u || c->heads == 0u || c->q_lora == 0u || c->kv_lora == 0u) {
		return false;
	}
	if (c->qk_nope == 0u || c->v_dim == 0u || c->dense_inter == 0u || c->yarn_orig == 0u) {
		return false;
	}
	if (c->qk_rope < 2u || (c->qk_rope % 2u) != 0u || c->qk_rope > 128u) {
		return false;
	}
	if (c->dense_layers < c->layers) {
		if (c->moe_inter == 0u || c->experts == 0u || c->top_k == 0u || c->top_k > c->experts) {
			return false;
		}
		if (c->n_group == 0u || c->topk_group == 0u || c->topk_group > c->n_group) {
			return false;
		}
		if ((c->experts % c->n_group) != 0u) {
			return false;
		}
	}
	return true;
}

static bool KeyeYarnValid(const SpKeyeCfg *c)
{
	if (!isfinite(c->rope_theta) || c->rope_theta <= 1.0f) {
		return false;
	}
	if (!isfinite(c->yarn_factor) || c->yarn_factor <= 0.0f) {
		return false;
	}
	if (!isfinite(c->yarn_beta_fast) || c->yarn_beta_fast <= 0.0f) {
		return false;
	}
	if (!isfinite(c->yarn_beta_slow) || c->yarn_beta_slow <= 0.0f) {
		return false;
	}
	return c->yarn_beta_fast >= c->yarn_beta_slow;
}

static bool KeyeReadJsonFields(const SparkJsonDocument *doc, int32_t root, SpKeyeCfg *c)
{
	const SpJsonU32Field uf[] = {
		{"hidden_size", &c->hidden},
		{"num_hidden_layers", &c->layers},
		{"first_k_dense_replace", &c->dense_layers},
		{"vocab_size", &c->vocab},
		{"num_attention_heads", &c->heads},
		{"q_lora_rank", &c->q_lora},
		{"kv_lora_rank", &c->kv_lora},
		{"qk_nope_head_dim", &c->qk_nope},
		{"qk_rope_head_dim", &c->qk_rope},
		{"v_head_dim", &c->v_dim},
		{"intermediate_size", &c->dense_inter},
		{"moe_intermediate_size", &c->moe_inter},
		{"n_routed_experts", &c->experts},
		{"num_experts_per_tok", &c->top_k},
		{"n_group", &c->n_group},
		{"topk_group", &c->topk_group}
	};
	int32_t rs;
	if (!SpJsonU32Fields(doc, root, uf, sizeof(uf) / sizeof(uf[0])) ||
		!SpR1JsonF32(doc, root, "rope_theta", &c->rope_theta)) {
		return false;
	}
	rs = SparkJsonFindObjectMember(doc, root, "rope_scaling");
	if (rs < 0) {
		return true;
	}
	if (!SpR1JsonF32(doc, rs, "factor", &c->yarn_factor) ||
		!SpR1JsonU32(doc, rs, "original_max_position_embeddings", &c->yarn_orig)) {
		return false;
	}
	return SpR1JsonF32(doc, rs, "beta_fast", &c->yarn_beta_fast) &&
		SpR1JsonF32(doc, rs, "beta_slow", &c->yarn_beta_slow);
}

static bool SpKeyeParseConfig(const char *source_dir, SpKeyeCfg *c)
{
	char path[SP_PATH_CAP];
	SparkJsonDocument doc;
	int32_t root;
	int32_t tok;
	char *mtype = 0;
	bool ok;
	KeyeInitDefaults(c);
	snprintf(path, sizeof(path), "%s/config.json", source_dir);
	SparkJsonDocumentReset(&doc);
	if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) {
		return false;
	}
	root = SparkJsonGetRootToken(&doc);
	tok = SparkJsonFindObjectMember(&doc, root, "model_type");
	if (tok < 0 || SparkJsonCopyString(&doc, tok, &mtype) != SPARK_STATUS_OK) {
		SparkJsonDocumentDestroy(&doc);
		return false;
	}
	ok = strcmp(mtype, "KeyeVL") == 0 || strcmp(mtype, "deepseek_v3") == 0;
	free(mtype);
	if (ok) {
		ok = KeyeReadJsonFields(&doc, root, c) && KeyeDimsValid(c) && KeyeYarnValid(c);
	}
	SparkJsonDocumentDestroy(&doc);
	return ok;
}

static bool SpKeyeEmitYarnInvFreq(SpRankWriter *w, const SpKeyeCfg *c)
{
	uint32_t half = c->qk_rope / 2u;
	float inv_buf[64];
	uint32_t sh[1] = { half };
	if (!SpComputeYarnInvFreq(
			c->qk_rope,
			(double)c->rope_theta,
			(double)c->yarn_orig,
			(double)c->yarn_factor,
			(double)c->yarn_beta_fast,
			(double)c->yarn_beta_slow,
			true,
			inv_buf)) {
		return false;
	}
	return SpWriterAppendEntry(
		w, "yarn_inv_freq", "f32", sh, 1u, inv_buf, (size_t)half * sizeof(float), false, 0.0f);
}

typedef struct SpKeyeGateUpArgs {
	SpRankWriter *w;
	const SpCheckpoint *ckpt;
	const char *g_pfx;
	const char *u_pfx;
	const char *dst;
	uint32_t tot_r;
	uint32_t cols;
	uint32_t r0;
	uint32_t nr;
	bool is_fp8;
} SpKeyeGateUpArgs;

static bool KeyeEmitGateUp(const SpKeyeGateUpArgs *g)
{
	char gs[SP_NAME_CAP + 16];
	char us[SP_NAME_CAP + 16];
	if (g->is_fp8) {
		return SpE55EmitFp8GateUp(
			g->w, g->ckpt, g->g_pfx, g->u_pfx, g->dst, g->tot_r, g->cols, g->r0, g->nr);
	}
	snprintf(gs, sizeof(gs), "%s.weight", g->g_pfx);
	snprintf(us, sizeof(us), "%s.weight", g->u_pfx);
	return SpGc4EmitBf16GateUp(g->w, g->ckpt, gs, us, g->dst, g->tot_r, g->cols, g->r0, g->nr);
}

#define SpKeyeEmitGateUp(w, ck, gp, up, dst, tr, cols, r0, nr, fp8) \
	KeyeEmitGateUp(&(SpKeyeGateUpArgs){ (w), (ck), (gp), (up), (dst), (tr), (cols), (r0), (nr), (fp8) })

static bool KeyeEmitFfnPair(
	const SpKeyeEmitCtx *ctx,
	const char *mlp_prefix,
	const char *dst_prefix,
	uint32_t total_rows)
{
	uint32_t hidden = ctx->c->hidden;
	uint32_t shard_rows = total_rows / ctx->tp;
	uint32_t r0 = ctx->rank * shard_rows;
	char g_pfx[SP_NAME_CAP];
	char u_pfx[SP_NAME_CAP];
	char d_pfx[SP_NAME_CAP];
	char dst_gu[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	char dst_dn[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	SpKeyeGateUpArgs gu;
	snprintf(g_pfx, sizeof(g_pfx), "%s.gate_proj", mlp_prefix);
	snprintf(u_pfx, sizeof(u_pfx), "%s.up_proj", mlp_prefix);
	snprintf(d_pfx, sizeof(d_pfx), "%s.down_proj", mlp_prefix);
	snprintf(dst_gu, sizeof(dst_gu), "%s_gate_up", dst_prefix);
	snprintf(dst_dn, sizeof(dst_dn), "%s_down", dst_prefix);
	gu = (SpKeyeGateUpArgs){
		ctx->w, ctx->ckpt, g_pfx, u_pfx, dst_gu, total_rows, hidden, r0, shard_rows, ctx->is_fp8
	};
	if (!KeyeEmitGateUp(&gu)) {
		return false;
	}
	return SpGc4EmitLinear(
		ctx->w, ctx->ckpt, d_pfx, dst_dn, hidden, total_rows, 0u, hidden, r0, shard_rows, ctx->is_fp8);
}

static bool KeyeEmitAttnQ(const SpKeyeEmitCtx *ctx, uint32_t l)
{
	const SpKeyeCfg *c = ctx->c;
	uint32_t lh = c->heads / ctx->tp;
	uint32_t h0 = ctx->rank * lh;
	uint32_t qk = c->qk_nope + c->qk_rope;
	char s1[SP_NAME_CAP];
	char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(s1, sizeof(s1), "model.layers.%u.input_layernorm.weight", l);
	snprintf(d1, sizeof(d1), "layers.%u.input_norm", l);
	if (!SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, d1, c->hidden, 1u, 0u, c->hidden, true)) {
		return false;
	}
	snprintf(s1, sizeof(s1), "model.layers.%u.post_attention_layernorm.weight", l);
	snprintf(d1, sizeof(d1), "layers.%u.post_norm", l);
	if (!SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, d1, c->hidden, 1u, 0u, c->hidden, true)) {
		return false;
	}
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.q_a_proj", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_q_a", l);
	if (!SpGc4EmitLinear(
			ctx->w, ctx->ckpt, s1, d1, c->q_lora, c->hidden, 0u, c->q_lora, 0u, c->hidden, ctx->is_fp8)) {
		return false;
	}
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.q_a_layernorm.weight", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_q_a_norm", l);
	if (!SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, d1, c->q_lora, 1u, 0u, c->q_lora, true)) {
		return false;
	}
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.q_b_proj", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_q_b", l);
	return SpGc4EmitLinear(
		ctx->w, ctx->ckpt, s1, d1, c->heads * qk, c->q_lora, h0 * qk, lh * qk, 0u, c->q_lora, ctx->is_fp8);
}

static bool KeyeEmitAttn(const SpKeyeEmitCtx *ctx, uint32_t l)
{
	const SpKeyeCfg *c = ctx->c;
	uint32_t lh = c->heads / ctx->tp;
	uint32_t h0 = ctx->rank * lh;
	uint32_t slot = c->kv_lora + c->qk_rope;
	char s1[SP_NAME_CAP];
	char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	char d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	if (!KeyeEmitAttnQ(ctx, l)) {
		return false;
	}
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.kv_a_proj_with_mqa", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_kv_a", l);
	if (!SpGc4EmitLinear(
			ctx->w, ctx->ckpt, s1, d1, slot, c->hidden, 0u, slot, 0u, c->hidden, ctx->is_fp8)) {
		return false;
	}
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.kv_a_layernorm.weight", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_kv_a_norm", l);
	if (!SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, d1, c->kv_lora, 1u, 0u, c->kv_lora, true)) {
		return false;
	}
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.kv_b_proj", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_uk", l);
	snprintf(d2, sizeof(d2), "layers.%u.attn_uv", l);
	if (!SpE55EmitDsaKvB(ctx->w, ctx->ckpt, s1, d1, d2, c->heads, h0, lh, c->qk_nope, c->v_dim, c->kv_lora)) {
		return false;
	}
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.o_proj", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_out", l);
	return SpGc4EmitLinear(
		ctx->w,
		ctx->ckpt,
		s1,
		d1,
		c->hidden,
		c->heads * c->v_dim,
		0u,
		c->hidden,
		h0 * c->v_dim,
		lh * c->v_dim,
		ctx->is_fp8);
}

static bool KeyeEmitMoe(const SpKeyeEmitCtx *ctx, uint32_t l)
{
	const SpKeyeCfg *c = ctx->c;
	uint32_t le = c->experts / ctx->tp;
	uint32_t exp0 = ctx->rank * le;
	char s1[SP_NAME_CAP];
	char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate.weight", l);
	snprintf(d1, sizeof(d1), "layers.%u.router", l);
	if (!SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, d1, c->experts, c->hidden, 0u, c->experts, false)) {
		return false;
	}
	snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate.e_score_correction_bias", l);
	snprintf(d1, sizeof(d1), "layers.%u.router_bias", l);
	if (!SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, c->experts, 0u, c->experts, 0u)) {
		return false;
	}
	snprintf(s1, sizeof(s1), "model.layers.%u.mlp.shared_experts", l);
	snprintf(d1, sizeof(d1), "layers.%u.shared", l);
	if (!KeyeEmitFfnPair(ctx, s1, d1, c->moe_inter)) {
		return false;
	}
	snprintf(d1, sizeof(d1), "layers.%u.moe_w1", l);
	if (!SpGc4EmitExperts(ctx->w, ctx->ckpt, l, "gate_proj", d1, exp0, le, c->moe_inter, c->hidden, ctx->is_fp8)) {
		return false;
	}
	snprintf(d1, sizeof(d1), "layers.%u.moe_w3", l);
	if (!SpGc4EmitExperts(ctx->w, ctx->ckpt, l, "up_proj", d1, exp0, le, c->moe_inter, c->hidden, ctx->is_fp8)) {
		return false;
	}
	snprintf(d1, sizeof(d1), "layers.%u.moe_w2", l);
	return SpGc4EmitExperts(
		ctx->w, ctx->ckpt, l, "down_proj", d1, exp0, le, c->hidden, c->moe_inter, ctx->is_fp8);
}

static bool SpKeyeEmitLayer(const SpKeyeEmitCtx *ctx, uint32_t l)
{
	if (!KeyeEmitAttn(ctx, l)) {
		return false;
	}
	if (l < ctx->c->dense_layers) {
		char s1[SP_NAME_CAP];
		char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
		snprintf(s1, sizeof(s1), "model.layers.%u.mlp", l);
		snprintf(d1, sizeof(d1), "layers.%u.ffn", l);
		return KeyeEmitFfnPair(ctx, s1, d1, ctx->c->dense_inter);
	}
	return KeyeEmitMoe(ctx, l);
}

static void KeyeFormatCfgJson(
	const SpKeyeCfg *c,
	uint32_t tp,
	uint32_t rank,
	bool is_fp8,
	char cfg[1024])
{
	uint32_t vr = c->vocab / tp;
	uint32_t le = c->experts / tp;
	snprintf(
		cfg,
		1024u,
		"{\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"dense_layers\":%u,\"heads\":%u,"
		"\"vocab_rows\":%u,\"dense_rows\":%u,\"shared_rows\":%u,\"experts\":%u,\"local_experts\":%u,"
		"\"expert_first\":%u,\"top_k\":%u,\"moe_intermediate\":%u,\"is_fp8\":%u}",
		tp,
		rank,
		c->hidden,
		c->layers,
		c->dense_layers,
		c->heads,
		vr,
		c->dense_inter / tp,
		c->moe_inter / tp,
		c->experts,
		le,
		rank * le,
		c->top_k,
		c->moe_inter,
		is_fp8 ? 1u : 0u);
}

static bool SpKeyePackRank(
	const SpCheckpoint *ckpt,
	const SpKeyeCfg *c,
	const SpKeyeCliArgs *args,
	uint32_t rank,
	bool is_fp8)
{
	uint32_t vr = c->vocab / args->tp;
	SpRankWriter w;
	SpKeyeEmitCtx ctx;
	char cfg[1024];
	uint32_t l;
	bool ok;
	memset(&w, 0, sizeof(w));
	snprintf(w.final_path, sizeof(w.final_path), "%s/%s.%s.tp%u.rank%u.sp",
		args->out_dir, args->pack_name, is_fp8 ? "fp8" : "bf16", args->tp, rank);
	snprintf(w.payload_path, sizeof(w.payload_path), "%s.payload", w.final_path);
	w.payload_fp = fopen(w.payload_path, "wb");
	if (w.payload_fp == 0) {
		return false;
	}
	ctx = (SpKeyeEmitCtx){ &w, ckpt, c, args->tp, rank, is_fp8 };
	ok = SpKeyeEmitYarnInvFreq(&w, c) &&
		SpR1EmitBf16Rows(&w, ckpt, "model.embed_tokens.weight", "embed",
			c->vocab, c->hidden, rank * vr, vr, false) &&
		SpR1EmitBf16Rows(&w, ckpt, "lm_head.weight", "head",
			c->vocab, c->hidden, rank * vr, vr, false) &&
		SpR1EmitBf16Rows(&w, ckpt, "model.norm.weight", "final_norm",
			c->hidden, 1u, 0u, c->hidden, true);
	for (l = 0u; ok && l < c->layers; ++l) {
		ok = SpKeyeEmitLayer(&ctx, l);
	}
	KeyeFormatCfgJson(c, args->tp, rank, is_fp8, cfg);
	if (ok) {
		ok = SpWriterFinalizeWithConfig(&w, cfg, is_fp8 ? SP_CODEC_FP8_E4M3 : SP_CODEC_BF16);
	}
	if (!ok) {
		SpWriterCleanupPayload(&w);
	} else {
		printf("WROTE %s tensors=%zu codec=%s\n", w.final_path, w.entry_count, is_fp8 ? "fp8" : "bf16");
	}
	free(w.entries);
	return ok;
}

static bool KeyeValidTp(uint32_t tp)
{
	return tp == 1u || tp == 2u || tp == 4u || tp == 8u || tp == 16u;
}

static int32_t KeyeParseCli(int32_t argc, char **argv, SpKeyeCliArgs *args)
{
	int32_t i;
	bool aok = true;
	memset(args, 0, sizeof(*args));
	args->pack_name = "keye_vl";
	args->tp = 16u;
	args->only_rank = -1;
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
		} else {
			fprintf(stderr, "sparkpipe_pack pack-keye-vl: unexpected argument %s\n", argv[i]);
			return 2;
		}
	}
	if (!aok || args->source_dir == 0 || args->out_dir == 0 || !SpIsSafeName(args->pack_name)) {
		fprintf(
			stderr,
			"usage: sparkpipe_pack pack-keye-vl --source <dir> --out <dir>"
			" [--tp 16] [--rank R] [--name keye_vl]\n");
		return 2;
	}
	if (!KeyeValidTp(args->tp) || args->only_rank >= (int32_t)args->tp) {
		fprintf(
			stderr,
			"usage: sparkpipe_pack pack-keye-vl --source <dir> --out <dir>"
			" [--tp 16] [--rank R] [--name keye_vl]\n");
		return 2;
	}
	return 0;
}

static bool KeyeTpDivides(const SpKeyeCfg *c, uint32_t tp)
{
	if ((c->vocab % tp) != 0u || (c->heads % tp) != 0u || (c->dense_inter % tp) != 0u) {
		return false;
	}
	if (c->dense_layers < c->layers) {
		return (c->experts % tp) == 0u && (c->moe_inter % tp) == 0u;
	}
	return true;
}

static int32_t SpCmdPackKeyeVl(int32_t argc, char **argv)
{
	SpKeyeCliArgs args;
	SpKeyeCfg c;
	SpCheckpoint ckpt;
	const SpTensorMeta *probe;
	bool is_fp8;
	uint32_t r_beg;
	uint32_t r_end;
	uint32_t r;
	bool ok = true;
	int32_t parse_rc = KeyeParseCli(argc, argv, &args);
	if (parse_rc != 0) {
		return parse_rc;
	}
	if (!SpKeyeParseConfig(args.source_dir, &c)) {
		return 1;
	}
	if (!KeyeTpDivides(&c, args.tp)) {
		fprintf(
			stderr,
			"sparkpipe_pack pack-keye-vl: invalid tp=%u rank=%d for Keye-VL geometry\n",
			args.tp,
			args.only_rank);
		return 1;
	}
	memset(&ckpt, 0, sizeof(ckpt));
	if (!SpCheckpointLoad(args.source_dir, &ckpt)) {
		return 1;
	}
	if (!SpMakeDirs(args.out_dir)) {
		SpCheckpointDestroy(&ckpt);
		return 1;
	}
	probe = SpFindTensor(&ckpt, "model.layers.0.self_attn.q_a_proj.weight");
	is_fp8 = probe != 0 && probe->dtype == SP_DTYPE_F8_E4M3;
	r_beg = args.only_rank >= 0 ? (uint32_t)args.only_rank : 0u;
	r_end = args.only_rank >= 0 ? (uint32_t)args.only_rank + 1u : args.tp;
	for (r = r_beg; ok && r < r_end; ++r) {
		ok = SpKeyePackRank(&ckpt, &c, &args, r, is_fp8);
	}
	SpCheckpointDestroy(&ckpt);
	return ok ? 0 : 1;
}
