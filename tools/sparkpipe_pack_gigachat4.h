#pragma once

#include <inttypes.h>
#include "sparkpipe/spark_gigachat4_model.h"

typedef struct SpGc4Cfg
{
	uint32_t hidden;
	uint32_t layers;
	uint32_t vocab;
	uint32_t heads;
	uint32_t dense_layers;
	uint32_t dense_inter;
	uint32_t moe_inter;
	uint32_t experts;
	uint32_t top_k;
	uint32_t q_lora;
	uint32_t kv_lora;
	uint32_t qk_nope;
	uint32_t qk_rope;
	uint32_t v_dim;
	uint32_t idx_heads;
	uint32_t idx_dim;
	uint32_t idx_topk;
	uint32_t gdn_k_heads;
	uint32_t gdn_v_heads;
	uint32_t gdn_k_dim;
	uint32_t gdn_v_dim;
	uint32_t gdn_conv;
	uint32_t mtp_layers;
	float rms_eps;
	float softcap;
	float rope_theta;
	float gdn_gate_scale;
} SpGc4Cfg;

typedef struct Gc4Ctx
{
	SpRankWriter *w;
	const SpCheckpoint *ckpt;
	const SpGc4Cfg *cfg;
	uint32_t rank;
	uint32_t tp;
	bool is_fp8;
	uint32_t exp_codec;
} Gc4Ctx;

typedef struct Gc4LinSpec
{
	const char *pfx;
	const char *dst;
	uint32_t tot_r;
	uint32_t tot_c;
	uint32_t r0;
	uint32_t nr;
	uint32_t c0;
	uint32_t nc;
} Gc4LinSpec;

typedef struct Gc4GateSpec
{
	const char *g_src;
	const char *u_src;
	const char *dst;
	uint32_t tot_r;
	uint32_t cols;
	uint32_t r0;
	uint32_t nr;
} Gc4GateSpec;

typedef struct Gc4ExpSpec
{
	uint32_t layer;
	const char *part;
	const char *dst;
	uint32_t exp0;
	uint32_t local_e;
	uint32_t out_d;
	uint32_t in_d;
} Gc4ExpSpec;

typedef struct Gc4PackArgs
{
	const char *source_dir;
	const char *out_dir;
	const char *pack_name;
	uint32_t tp;
	uint32_t exp_codec;
	int32_t only_rank;
	bool is_fp8;
} Gc4PackArgs;

typedef struct Gc4MtpArgs
{
	const char *source_dir;
	const char *out_arg;
	const char *pack_name;
} Gc4MtpArgs;

static void *gc4_alloc(size_t bytes)
{
	return malloc(bytes);
}

static void gc4_free(void *ptr)
{
	free(ptr);
}

static void gc4_cfg_defaults(SpGc4Cfg *c)
{
	*c = (SpGc4Cfg){
		.vocab = SPARK_GIGACHAT4_MODEL_VOCAB,
		.top_k = SPARK_GIGACHAT4_MODEL_TOP_K,
		.q_lora = SPARK_GIGACHAT4_MODEL_Q_LORA,
		.kv_lora = SPARK_GIGACHAT4_MODEL_KV_LORA,
		.qk_nope = SPARK_GIGACHAT4_MODEL_QK_NOPE,
		.qk_rope = SPARK_GIGACHAT4_MODEL_QK_ROPE,
		.v_dim = SPARK_GIGACHAT4_MODEL_V_DIM,
		.idx_heads = SPARK_GIGACHAT4_MODEL_INDEX_HEADS,
		.idx_dim = SPARK_GIGACHAT4_MODEL_INDEX_DIM,
		.idx_topk = SPARK_GIGACHAT4_MODEL_INDEX_TOPK,
		.gdn_k_dim = SPARK_GIGACHAT4_MODEL_GDN_KEY_DIM,
		.gdn_v_dim = SPARK_GIGACHAT4_MODEL_GDN_VAL_DIM,
		.gdn_conv = SPARK_GIGACHAT4_MODEL_GDN_CONV,
		.mtp_layers = 1u,
		.rms_eps = SPARK_GIGACHAT4_MODEL_RMS_EPS,
		.softcap = SPARK_GIGACHAT4_MODEL_LOGIT_SOFTCAP,
		.rope_theta = (float)SPARK_GIGACHAT4_MODEL_ROPE_THETA,
		.gdn_gate_scale = SPARK_GIGACHAT4_MODEL_GDN_GATE_SCALE
	};
}

static bool gc4_cfg_attn_ok(const SpGc4Cfg *c)
{
	if (!c->q_lora || !c->kv_lora || !c->qk_nope)
		return false;
	if (c->qk_rope < 2u || (c->qk_rope % 2u) != 0 || c->qk_rope > 128u)
		return false;
	if (!c->v_dim || !c->idx_heads || !c->idx_dim)
		return false;
	return c->idx_topk != 0;
}

static bool gc4_cfg_core_ok(const SpGc4Cfg *c)
{
	if (!c->hidden || !c->layers || c->dense_layers > c->layers)
		return false;
	if (!c->vocab || !c->heads || !c->dense_inter)
		return false;
	if (!c->gdn_k_heads || c->gdn_v_heads < c->gdn_k_heads ||
		(c->gdn_v_heads % c->gdn_k_heads) != 0)
		return false;
	if (!c->gdn_k_dim || !c->gdn_v_dim || !c->gdn_conv)
		return false;
	return gc4_cfg_attn_ok(c);
}

static bool gc4_cfg_scalars_ok(const SpGc4Cfg *c)
{
	if (c->dense_layers < c->layers) {
		if (!c->moe_inter || !c->experts)
			return false;
		if (!c->top_k || c->top_k > c->experts)
			return false;
	}
	if (!isfinite(c->rms_eps) || c->rms_eps <= 0.0f)
		return false;
	if (!isfinite(c->softcap) || c->softcap < 0.0f)
		return false;
	if (!isfinite(c->rope_theta) || c->rope_theta <= 1.0f)
		return false;
	return isfinite(c->gdn_gate_scale);
}

static bool gc_cfg_moe_bounds_ok(const SpGc4Cfg *c)
{
	if (c->dense_layers >= c->layers)
		return true;
	if (2ull * c->moe_inter > UINT32_MAX ||
		c->moe_inter > UINT32_MAX - SP_FP8_E4M3_GROUP)
		return false;
	return (uint64_t)c->experts <=
		SIZE_MAX / sizeof(float) / c->moe_inter / c->hidden;
}

static bool gc4_cfg_bounds_ok(const SpGc4Cfg *c)
{
	const uint64_t qk = (uint64_t)c->qk_nope + c->qk_rope;
	const uint64_t slot = (uint64_t)c->kv_lora + c->qk_rope;
	const uint64_t rep = c->gdn_v_heads / c->gdn_k_heads;
	const uint64_t grp_r = 2ull * c->gdn_k_dim + 2ull * rep * c->gdn_v_dim;
	const uint64_t tot_r = grp_r <= UINT32_MAX
		? (uint64_t)c->gdn_k_heads * grp_r : (uint64_t)UINT32_MAX + 1u;
	if (2ull * c->hidden > UINT32_MAX ||
		c->hidden > UINT32_MAX - SP_FP8_E4M3_GROUP ||
		2ull * c->dense_inter > UINT32_MAX)
		return false;
	if (!gc_cfg_moe_bounds_ok(c) || qk > UINT32_MAX || slot > UINT32_MAX)
		return false;
	if ((uint64_t)c->heads * qk > UINT32_MAX ||
		(uint64_t)c->heads * c->v_dim > UINT32_MAX)
		return false;
	if ((uint64_t)c->idx_heads * c->idx_dim > UINT32_MAX ||
		(uint64_t)c->gdn_v_heads * c->gdn_v_dim > UINT32_MAX ||
		tot_r > UINT32_MAX)
		return false;
	if (2ull * c->dense_inter > SIZE_MAX / sizeof(uint16_t) / c->hidden ||
		tot_r > SIZE_MAX / sizeof(float) / c->hidden)
		return false;
	return tot_r <= SIZE_MAX / sizeof(uint16_t) / c->gdn_conv;
}

static bool gc4_cfg_u32(const SparkJsonDocument *doc, int32_t root, SpGc4Cfg *c)
{
	const SpJsonU32Field uf[] = {
		{ "hidden_size", &c->hidden },
		{ "num_hidden_layers", &c->layers },
		{ "vocab_size", &c->vocab },
		{ "num_attention_heads", &c->heads },
		{ "first_k_dense_replace", &c->dense_layers },
		{ "intermediate_size", &c->dense_inter },
		{ "moe_intermediate_size", &c->moe_inter },
		{ "n_routed_experts", &c->experts },
		{ "num_experts_per_tok", &c->top_k },
		{ "q_lora_rank", &c->q_lora },
		{ "kv_lora_rank", &c->kv_lora },
		{ "qk_nope_head_dim", &c->qk_nope },
		{ "qk_rope_head_dim", &c->qk_rope },
		{ "v_head_dim", &c->v_dim },
		{ "index_n_heads", &c->idx_heads },
		{ "index_head_dim", &c->idx_dim },
		{ "index_topk", &c->idx_topk },
		{ "linear_num_key_heads", &c->gdn_k_heads },
		{ "linear_num_value_heads", &c->gdn_v_heads },
		{ "linear_key_head_dim", &c->gdn_k_dim },
		{ "linear_value_head_dim", &c->gdn_v_dim },
		{ "linear_conv_kernel_dim", &c->gdn_conv },
		{ "num_nextn_predict_layers", &c->mtp_layers }
	};
	return SpJsonU32Fields(doc, root, uf, sizeof(uf) / sizeof(uf[0]));
}

static bool gc4_parse_cfg(const char *source_dir, SpGc4Cfg *c)
{
	char path[SP_PATH_CAP];
	SparkJsonDocument doc;
	gc4_cfg_defaults(c);
	snprintf(path, sizeof(path), "%s/config.json", source_dir);
	SparkJsonDocumentReset(&doc);
	if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK)
		return false;
	const int32_t root = SparkJsonGetRootToken(&doc);
	bool ok = gc4_cfg_u32(&doc, root, c);
	ok = ok && SpR1JsonF32(&doc, root, "rms_norm_eps", &c->rms_eps);
	ok = ok && SpR1JsonF32(&doc, root, "final_logit_softcapping", &c->softcap);
	ok = ok && SpR1JsonF32(&doc, root, "rope_theta", &c->rope_theta);
	ok = ok && SpR1JsonF32(&doc, root, "linear_sigmoid_gate_scale",
		&c->gdn_gate_scale);
	SparkJsonDocumentDestroy(&doc);
	if (!ok || !gc4_cfg_core_ok(c))
		return false;
	return gc4_cfg_scalars_ok(c) && gc4_cfg_bounds_ok(c);
}

static bool gc4_emit_yarn(SpRankWriter *w, const SpGc4Cfg *c)
{
	const uint32_t half = c->qk_rope / 2u;
	float inv_buf[64];
	uint32_t sh[1] = { half };
	const bool ok = SpComputeYarnInvFreq(c->qk_rope, (double)c->rope_theta,
		SPARK_GIGACHAT4_MODEL_YARN_ORIG, SPARK_GIGACHAT4_MODEL_YARN_FACTOR,
		SPARK_GIGACHAT4_MODEL_YARN_BETA_FAST,
		SPARK_GIGACHAT4_MODEL_YARN_BETA_SLOW, false, inv_buf);
	return ok && SpWriterAppendEntry(w, "yarn_inv_freq", "f32", sh, 1u,
		inv_buf, (size_t)half * sizeof(float), false, 0.0f);
}

static bool gc4_emit_norm(const Gc4Ctx *ctx, const char *src_pfx,
	const char *dst_pfx, uint32_t dim)
{
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(s, sizeof(s), "%s.weight", src_pfx);
	snprintf(d, sizeof(d), "%s.weight", dst_pfx);
	if (!SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s, d, dim, 1u, 0, dim, true)) {
		return false;
	}
	snprintf(s, sizeof(s), "%s.gate_up_projection.weight", src_pfx);
	snprintf(d, sizeof(d), "%s.gate_up", dst_pfx);
	if (!SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s, d,
		SPARK_GIGACHAT4_MODEL_NORM_RANK, dim, 0u,
		SPARK_GIGACHAT4_MODEL_NORM_RANK, false)) {
		return false;
	}
	snprintf(s, sizeof(s), "%s.gate_down_projection.weight", src_pfx);
	snprintf(d, sizeof(d), "%s.gate_down", dst_pfx);
	return SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s, d, dim,
		SPARK_GIGACHAT4_MODEL_NORM_RANK, 0, dim, false);
}

static bool gc4_emit_lin(const Gc4Ctx *ctx, const Gc4LinSpec *sp)
{
	char wn[SP_NAME_CAP];
	if (ctx->is_fp8) {
		return SpE55EmitFp8(ctx->w, ctx->ckpt, sp->pfx, sp->dst,
			sp->tot_r, sp->tot_c, sp->r0, sp->nr, sp->c0, sp->nc);
	}
	snprintf(wn, sizeof(wn), "%s.weight", sp->pfx);
	if (sp->r0 == 0 && sp->nr == sp->tot_r &&
		(sp->c0 != 0u || sp->nc != sp->tot_c)) {
		return SpR1EmitBf16Cols(ctx->w, ctx->ckpt, wn, sp->dst,
			sp->tot_r, sp->tot_c, sp->c0, sp->nc);
	}
	if (sp->c0 == 0 && sp->nc == sp->tot_c) {
		return SpR1EmitBf16Rows(ctx->w, ctx->ckpt, wn, sp->dst,
			sp->tot_r, sp->tot_c, sp->r0, sp->nr, false);
	}
	return false;
}

static bool gc4_emit_gate_up(const Gc4Ctx *ctx, const Gc4GateSpec *sp)
{
	if ((uint64_t)sp->nr > UINT32_MAX / 2u) {
		return false;
	}
	if (sp->cols != 0u &&
		2ull * sp->nr > SIZE_MAX / sizeof(uint16_t) / sp->cols) {
		return false;
	}
	const size_t bytes = (size_t)2u * sp->nr * sp->cols * sizeof(uint16_t);
	uint16_t *buf = (uint16_t *)gc4_alloc(bytes);
	uint32_t sh[2] = { 2u * sp->nr, sp->cols };
	bool ok = buf != 0;
	ok = ok && SpR1CopyBf16Rows(ctx->ckpt, sp->g_src, sp->tot_r, sp->cols,
		sp->r0, sp->nr, buf);
	ok = ok && SpR1CopyBf16Rows(ctx->ckpt, sp->u_src, sp->tot_r, sp->cols,
		sp->r0, sp->nr, buf + (size_t)sp->nr * sp->cols);
	ok = ok && SpWriterAppendEntry(ctx->w, sp->dst, "bf16", sh, 2u, buf,
		bytes, false, 0.0f);
	gc4_free(buf);
	return ok;
}

static bool gc4_emit_lin_ext(SpRankWriter *w, const SpCheckpoint *ckpt,
	bool is_fp8, const Gc4LinSpec *sp)
{
	const Gc4Ctx ctx = { w, ckpt, 0, 0, 1u, is_fp8, 0u };
	return gc4_emit_lin(&ctx, sp);
}

static bool gc4_emit_gate_ext(SpRankWriter *w, const SpCheckpoint *ckpt,
	const Gc4GateSpec *sp)
{
	const Gc4Ctx ctx = { w, ckpt, 0, 0, 1u, false, 0u };
	return gc4_emit_gate_up(&ctx, sp);
}

#define SpGc4EmitLinear(w_, ckpt_, pfx_, dst_, tr_, tc_, r0_, nr_, c0_, nc_, fp8_) \
	gc4_emit_lin_ext((w_), (ckpt_), (fp8_), \
		&(const Gc4LinSpec){ (pfx_), (dst_), (tr_), (tc_), (r0_), (nr_), (c0_), (nc_) })

#define SpGc4EmitBf16GateUp(w_, ckpt_, gs_, us_, dst_, tr_, cols_, r0_, nr_) \
	gc4_emit_gate_ext((w_), (ckpt_), \
		&(const Gc4GateSpec){ (gs_), (us_), (dst_), (tr_), (cols_), (r0_), (nr_) })

#include "sparkpipe_pack_gigachat4_ops.h"

static bool gc4_l_norm(const Gc4Ctx *ctx, uint32_t l, const char *sp,
	const char *dp, uint32_t dim)
{
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(s, sizeof(s), "model.layers.%u.%s", l, sp);
	snprintf(d, sizeof(d), "layers.%u.%s", l, dp);
	return gc4_emit_norm(ctx, s, d, dim);
}

static bool gc4_l_hrows(const Gc4Ctx *ctx, uint32_t l, const char *sp,
	const char *dp, uint32_t r)
{
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(s, sizeof(s), "model.layers.%u.%s", l, sp);
	snprintf(d, sizeof(d), "layers.%u.%s", l, dp);
	return SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s, d, r, ctx->cfg->hidden, 0, r, false);
}

static bool gc4_l_full_lin(const Gc4Ctx *ctx, uint32_t l, const char *sp,
	const char *dp, uint32_t r)
{
	const uint32_t col = dp[0] == 'i' ? ctx->cfg->q_lora : ctx->cfg->hidden;
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(s, sizeof(s), "model.layers.%u.%s", l, sp);
	snprintf(d, sizeof(d), "layers.%u.%s", l, dp);
	const Gc4LinSpec spec = { s, d, r, col, 0, r, 0, col };
	return gc4_emit_lin(ctx, &spec);
}

static bool gc4_emit_indexer(const Gc4Ctx *ctx, uint32_t l)
{
	const SpGc4Cfg *c = ctx->cfg;
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	bool ok = gc4_l_full_lin(ctx, l, "self_attn.indexer.wq_b", "index_q",
		c->idx_heads * c->idx_dim);
	ok = ok && gc4_l_hrows(ctx, l, "self_attn.indexer.wk.weight", "index_k", c->idx_dim);
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.indexer.k_norm.weight", l);
	snprintf(d, sizeof(d), "layers.%u.index_k_norm", l);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s, d, c->idx_dim, 1u, 0, c->idx_dim, true);
	return ok && gc4_l_hrows(ctx, l, "self_attn.indexer.weights_proj.weight",
		"index_weights", c->idx_heads);
}

static bool gc4_emit_attn_qkv(const Gc4Ctx *ctx, uint32_t l)
{
	const SpGc4Cfg *c = ctx->cfg;
	const uint32_t lh = c->heads / ctx->tp;
	const uint32_t h0 = ctx->rank * lh;
	const uint32_t qk = c->qk_nope + c->qk_rope;
	const uint32_t slot = c->kv_lora + c->qk_rope;
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	bool ok = gc4_l_full_lin(ctx, l, "self_attn.q_a_proj", "attn_q_a", c->q_lora);
	ok = ok && gc4_l_norm(ctx, l, "self_attn.q_a_layernorm", "attn_q_a_norm", c->q_lora);
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.q_b_proj", l);
	snprintf(d, sizeof(d), "layers.%u.attn_q_b", l);
	const Gc4LinSpec qb = { s, d, c->heads * qk, c->q_lora, h0 * qk, lh * qk, 0, c->q_lora };
	ok = ok && gc4_emit_lin(ctx, &qb);
	ok = ok && gc4_l_full_lin(ctx, l, "self_attn.kv_a_proj_with_mqa", "attn_kv_a", slot);
	return ok && gc4_l_norm(ctx, l, "self_attn.kv_a_layernorm", "attn_kv_a_norm", c->kv_lora);
}

static bool gc4_emit_full_attn(const Gc4Ctx *ctx, uint32_t l)
{
	const SpGc4Cfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	const uint32_t lh = c->heads / ctx->tp;
	const uint32_t h0 = ctx->rank * lh;
	char s[SP_NAME_CAP];
	char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	char d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	bool ok = gc4_emit_attn_qkv(ctx, l);
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.kv_b_proj", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_uk", l);
	snprintf(d2, sizeof(d2), "layers.%u.attn_uv", l);
	ok = ok && SpE55EmitDsaKvB(ctx->w, ctx->ckpt, s, d1, d2, c->heads,
		h0, lh, c->qk_nope, c->v_dim, c->kv_lora);
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.gate_proj.weight", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_gate", l);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s, d1,
		c->heads * c->v_dim, h, h0 * c->v_dim, lh * c->v_dim, false);
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.o_proj", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_out", l);
	const Gc4LinSpec ao = { s, d1, h, c->heads * c->v_dim, 0, h, h0 * c->v_dim, lh * c->v_dim };
	return ok && gc4_emit_lin(ctx, &ao) && gc4_emit_indexer(ctx, l);
}

static bool gc4_emit_gdn_attn(const Gc4Ctx *ctx, uint32_t l)
{
	const SpGc4Cfg *c = ctx->cfg;
	const uint32_t nv_loc = c->gdn_v_heads / ctx->tp;
	const uint32_t v0 = ctx->rank * nv_loc;
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	bool ok = g_emit_qkvz(ctx, l) && g_emit_misc(ctx, l);
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.out_proj", l);
	snprintf(d, sizeof(d), "layers.%u.gdn_out", l);
	const Gc4LinSpec go = {
		s, d, c->hidden, c->gdn_v_heads * c->gdn_v_dim,
		0, c->hidden, v0 * c->gdn_v_dim, nv_loc * c->gdn_v_dim
	};
	return ok && gc4_emit_lin(ctx, &go);
}

static bool gc4_emit_dense_ffn(const Gc4Ctx *ctx, uint32_t l)
{
	const SpGc4Cfg *c = ctx->cfg;
	const uint32_t dr = c->dense_inter / ctx->tp;
	char s1[SP_NAME_CAP];
	char s2[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate_proj.weight", l);
	snprintf(s2, sizeof(s2), "model.layers.%u.mlp.up_proj.weight", l);
	snprintf(d, sizeof(d), "layers.%u.ffn_gate_up", l);
	const Gc4GateSpec gu = { s1, s2, d, c->dense_inter, c->hidden, ctx->rank * dr, dr };
	bool ok = gc4_emit_gate_up(ctx, &gu);
	snprintf(s1, sizeof(s1), "model.layers.%u.mlp.down_proj.weight", l);
	snprintf(d, sizeof(d), "layers.%u.ffn_down", l);
	return ok && SpR1EmitBf16Cols(ctx->w, ctx->ckpt, s1, d, c->hidden,
		c->dense_inter, ctx->rank * dr, dr);
}

static bool gc4_emit_moe_shared(const Gc4Ctx *ctx, uint32_t l)
{
	const SpGc4Cfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	const uint32_t sr = c->moe_inter / ctx->tp;
	char s1[SP_NAME_CAP];
	char s2[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	bool ok = gc4_l_hrows(ctx, l, "mlp.gate.weight", "router", c->experts);
	snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate.e_score_correction_bias", l);
	snprintf(d, sizeof(d), "layers.%u.router_bias", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d, c->experts, 0, c->experts, 0u);
	snprintf(s1, sizeof(s1), "model.layers.%u.mlp.shared_experts.gate_proj.weight", l);
	snprintf(s2, sizeof(s2), "model.layers.%u.mlp.shared_experts.up_proj.weight", l);
	snprintf(d, sizeof(d), "layers.%u.shared_gate_up", l);
	const Gc4GateSpec gu = { s1, s2, d, c->moe_inter, h, ctx->rank * sr, sr };
	ok = ok && gc4_emit_gate_up(ctx, &gu);
	snprintf(s1, sizeof(s1), "model.layers.%u.mlp.shared_experts.down_proj.weight", l);
	snprintf(d, sizeof(d), "layers.%u.shared_down", l);
	return ok && SpR1EmitBf16Cols(ctx->w, ctx->ckpt, s1, d, h, c->moe_inter,
		ctx->rank * sr, sr);
}

static bool gc4_emit_moe_ffn(const Gc4Ctx *ctx, uint32_t l)
{
	const SpGc4Cfg *c = ctx->cfg;
	const uint32_t le = c->experts / ctx->tp;
	const uint32_t e0 = ctx->rank * le;
	const struct {
		const char *p;
		const char *n;
		bool rev;
	} ex[3] = {
		{ "gate_proj", "moe_w1", false },
		{ "up_proj", "moe_w3", false },
		{ "down_proj", "moe_w2", true }
	};
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	bool ok = gc4_emit_moe_shared(ctx, l);
	for (uint32_t i = 0; ok && i < 3u; ++i) {
		snprintf(d, sizeof(d), "layers.%u.%s", l, ex[i].n);
		const Gc4ExpSpec sp = {
			l, ex[i].p, d, e0, le,
			ex[i].rev ? c->hidden : c->moe_inter,
			ex[i].rev ? c->moe_inter : c->hidden
		};
		ok = g_emit_exp(ctx, &sp);
	}
	return ok;
}

static bool gc4_emit_layer(const Gc4Ctx *ctx, uint32_t l)
{
	const uint32_t h = ctx->cfg->hidden;
	bool ok = gc4_l_norm(ctx, l, "input_layernorm", "input_norm", h) &&
		gc4_l_norm(ctx, l, "post_self_attn_layernorm", "post_attn_norm", h);
	ok = ok && gc4_l_norm(ctx, l, "post_attention_layernorm", "pre_mlp_norm", h) &&
		gc4_l_norm(ctx, l, "post_feedforward_layernorm", "post_mlp_norm", h);
	ok = ok && (SparkGigaChat4IsFullAttn(l)
		? gc4_emit_full_attn(ctx, l) : gc4_emit_gdn_attn(ctx, l));
	return ok && (l < ctx->cfg->dense_layers
		? gc4_emit_dense_ffn(ctx, l) : gc4_emit_moe_ffn(ctx, l));
}

static const char *gc4_codec_tag(bool is_fp8, uint32_t exp_codec)
{
	if (exp_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1)
		return is_fp8 ? "fp8_nvfp4" : "bf16_nvfp4";
	return is_fp8 ? "fp8" : "bf16";
}

static bool gc4_finalize_rank(SpRankWriter *w, const SpGc4Cfg *c,
	const Gc4PackArgs *a, uint32_t rank)
{
	const uint32_t tp = a->tp;
	const uint32_t vr = c->vocab / tp;
	const uint32_t le = c->experts / tp;
	const uint32_t full_l = c->layers / SPARK_GIGACHAT4_MODEL_FULL_PERIOD;
	const uint32_t gdn_l = c->layers - full_l;
	char cfg[1024];
	snprintf(cfg, sizeof(cfg),
		"{\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"full_layers\":%u,\"gdn_layers\":%u,"
		"\"dense_layers\":%u,\"vocab_rows\":%u,\"dense_rows\":%u,\"shared_rows\":%u,\"experts\":%u,"
		"\"local_experts\":%u,\"expert_first\":%u,\"top_k\":%u,\"moe_intermediate\":%u,\"is_fp8\":%u}",
		tp, rank, c->hidden, c->layers, full_l, gdn_l, c->dense_layers, vr,
		c->dense_inter / tp, c->moe_inter / tp, c->experts, le, rank * le,
		c->top_k, c->moe_inter, a->is_fp8 ? 1u : 0u);
	if (!SpWriterFinalizeWithConfig(w, cfg,
		a->is_fp8 ? SP_CODEC_FP8_E4M3 : SP_CODEC_BF16))
		return false;
	printf("WROTE %s tensors=%zu codec=%s\n", w->final_path,
		w->entry_count, gc4_codec_tag(a->is_fp8, a->exp_codec));
	return true;
}

static bool gc4_pack_rank(const SpCheckpoint *ckpt, const SpGc4Cfg *c,
	const Gc4PackArgs *a, uint32_t rank)
{
	const uint32_t tp = a->tp;
	const uint32_t vr = c->vocab / tp;
	const char *tag = gc4_codec_tag(a->is_fp8, a->exp_codec);
	SpRankWriter w = {0};
	snprintf(w.final_path, sizeof(w.final_path), "%s/%s.%s.tp%u.rank%u.sp",
		a->out_dir, a->pack_name, tag, tp, rank);
	snprintf(w.payload_path, sizeof(w.payload_path), "%s.payload", w.final_path);
	w.payload_fp = fopen(w.payload_path, "wb");
	if (!w.payload_fp)
		return false;
	const Gc4Ctx ctx = { &w, ckpt, c, rank, tp, a->is_fp8, a->exp_codec };
	bool ok = gc4_emit_yarn(&w, c) &&
		SpR1EmitBf16Rows(&w, ckpt, "model.embed_tokens.weight", "embed",
			c->vocab, c->hidden, rank * vr, vr, false);
	ok = ok && SpR1EmitBf16Rows(&w, ckpt, "lm_head.weight", "head",
		c->vocab, c->hidden, rank * vr, vr, false) &&
		gc4_emit_norm(&ctx, "model.norm", "final_norm", c->hidden);
	for (uint32_t l = 0u; ok && l < c->layers; ++l)
		ok = gc4_emit_layer(&ctx, l);
	if (ok)
		ok = gc4_finalize_rank(&w, c, a, rank);
	if (!ok)
		SpWriterCleanupPayload(&w);
	gc4_free(w.entries);
	return ok;
}

static bool gc4_cli_step(int32_t argc, char **argv, int32_t *idx, Gc4PackArgs *a)
{
	int32_t i = *idx;
	if (i + 1 >= argc)
		return false;
	const char *k = argv[i];
	const char *v = argv[++i];
	*idx = i;
	if (strcmp(k, "--source") == 0) {
		a->source_dir = v;
		return true;
	}
	if (strcmp(k, "--out") == 0) {
		a->out_dir = v;
		return true;
	}
	if (strcmp(k, "--name") == 0) {
		a->pack_name = v;
		return true;
	}
	if (strcmp(k, "--tp") == 0)
		return SpParseArgU32(v, &a->tp);
	if (strcmp(k, "--rank") == 0)
		return SpParseRankArg(v, &a->only_rank);
	if (strcmp(k, "--expert-dtype") == 0)
		return SpParseDtypeFlag(v, &a->exp_codec, true);
	return false;
}

static bool gc4_parse_cli(int32_t argc, char **argv, Gc4PackArgs *a)
{
	memset(a, 0, sizeof(*a));
	a->pack_name = "gigachat4";
	a->tp = 16u;
	a->only_rank = -1;
	for (int32_t i = 0; i < argc; ++i) {
		const char *bad = argv[i];
		if (!gc4_cli_step(argc, argv, &i, a)) {
			fprintf(stderr, "sparkpipe_pack pack-gigachat4: unexpected argument %s\n",
				bad);
			return false;
		}
	}
	const bool tp_ok = a->tp >= 1u && a->tp <= 16u && (a->tp & (a->tp - 1u)) == 0;
	const bool req_ok = a->source_dir && a->out_dir && SpIsSafeName(a->pack_name);
	if (!req_ok || !tp_ok || a->only_rank >= (int32_t)a->tp) {
		fprintf(stderr, "usage: sparkpipe_pack pack-gigachat4 --source <dir> "
			"--out <dir> [--tp 1|2|4|8|16] [--rank R] [--name gigachat4] "
			"[--expert-dtype auto|bf16|fp8|nvfp4]\n");
		return false;
	}
	return true;
}

static bool gc4_dims_ok(const SpGc4Cfg *c, uint32_t tp)
{
	if ((c->vocab % tp) != 0u || (c->heads % tp) != 0u ||
		(c->dense_inter % tp) != 0u)
		return false;
	if ((c->gdn_k_heads % tp) != 0u || (c->gdn_v_heads % tp) != 0u)
		return false;
	if (c->dense_layers < c->layers)
		return (c->experts % tp) == 0 && (c->moe_inter % tp) == 0;
	return true;
}

static int32_t gc4_cmd_pack(int32_t argc, char **argv)
{
	Gc4PackArgs a;
	if (!gc4_parse_cli(argc, argv, &a))
		return 2;
	SpGc4Cfg c;
	if (!gc4_parse_cfg(a.source_dir, &c))
		return 1;
	if (!gc4_dims_ok(&c, a.tp)) {
		fprintf(stderr, "sparkpipe_pack pack-gigachat4: invalid tp=%u "
			"rank=%" PRId32 " for GigaChat4 geometry\n", a.tp, a.only_rank);
		return 1;
	}
	SpCheckpoint ckpt = {0};
	if (!SpCheckpointLoad(a.source_dir, &ckpt))
		return 1;
	const SpTensorMeta *probe = SpFindTensor(&ckpt,
		"model.layers.0.self_attn.in_proj_qkvz.weight");
	if (probe && probe->dtype == SP_DTYPE_F8_E4M3)
		a.is_fp8 = true;
	if (!a.exp_codec)
		a.exp_codec = a.is_fp8 ? SPARK_WEIGHT_CODEC_FP8_E4M3 : SPARK_WEIGHT_CODEC_BF16;
	if (!SpMakeDirs(a.out_dir)) {
		SpCheckpointDestroy(&ckpt);
		return 1;
	}
	const uint32_t r_beg = a.only_rank >= 0 ? (uint32_t)a.only_rank : 0u;
	const uint32_t r_end = a.only_rank >= 0 ? (uint32_t)a.only_rank + 1u : a.tp;
	bool ok = true;
	for (uint32_t r = r_beg; ok && r < r_end; ++r)
		ok = gc4_pack_rank(&ckpt, &c, &a, r);
	SpCheckpointDestroy(&ckpt);
	return ok ? 0 : 1;
}

static bool gc4_parse_mtp_cli(int32_t argc, char **argv, Gc4MtpArgs *a)
{
	a->source_dir = 0;
	a->out_arg = 0;
	a->pack_name = "gigachat4_mtp";
	for (int32_t i = 0; i < argc; ++i) {
		if (i + 1 >= argc) {
			fprintf(stderr, "sparkpipe_pack pack-gigachat4-mtp: unexpected argument %s\n", argv[i]);
			return false;
		}
		if (strcmp(argv[i], "--source") == 0)
			a->source_dir = argv[++i];
		else if (strcmp(argv[i], "--out") == 0)
			a->out_arg = argv[++i];
		else if (strcmp(argv[i], "--name") == 0)
			a->pack_name = argv[++i];
		else {
			fprintf(stderr, "sparkpipe_pack pack-gigachat4-mtp: unexpected argument %s\n", argv[i]);
			return false;
		}
	}
	if (!a->source_dir || !a->out_arg || !SpIsSafeName(a->pack_name)) {
		fprintf(stderr, "usage: sparkpipe_pack pack-gigachat4-mtp "
			"--source <dir> --out <dir_or_file> [--name gigachat4_mtp]\n");
		return false;
	}
	return true;
}

static bool gc4_emit_mtp_norms(const Gc4Ctx *ctx, uint32_t ml)
{
	const SpGc4Cfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	const struct {
		const char *src;
		const char *dst;
		uint32_t dim;
	} specs[] = {
		{ "enorm", "mtp.enorm", h },
		{ "hnorm", "mtp.hnorm", h },
		{ "input_layernorm", "mtp.input_norm", h },
		{ "post_self_attn_layernorm", "mtp.post_attn_norm", h },
		{ "post_attention_layernorm", "mtp.pre_mlp_norm", h },
		{ "post_feedforward_layernorm", "mtp.post_mlp_norm", h },
		{ "self_attn.q_a_layernorm", "mtp.attn_q_a_norm", c->q_lora },
		{ "self_attn.kv_a_layernorm", "mtp.attn_kv_a_norm", c->kv_lora },
		{ "shared_head.norm", "mtp.head_norm", h }
	};
	char s[SP_NAME_CAP];
	bool ok = true;
	for (size_t i = 0u; ok && i < sizeof(specs) / sizeof(specs[0]); ++i) {
		snprintf(s, sizeof(s), "model.layers.%u.%s", ml, specs[i].src);
		ok = gc4_emit_norm(ctx, s, specs[i].dst, specs[i].dim);
	}
	return ok;
}

static bool gc4_mtp_lin(const Gc4Ctx *ctx, uint32_t ml, const char *sp,
	const char *dp, uint32_t r)
{
	const SpGc4Cfg *c = ctx->cfg;
	const uint32_t col = dp[9] == 'q' && dp[11] == 'b' ? c->q_lora : (dp[9] == 'o' ? c->heads * c->v_dim : c->hidden);
	char s[SP_NAME_CAP];
	snprintf(s, sizeof(s), "model.layers.%u.%s", ml, sp);
	const Gc4LinSpec spec = { s, dp, r, col, 0, r, 0, col };
	return gc4_emit_lin(ctx, &spec);
}

static bool gc4_emit_mtp_layers(const Gc4Ctx *ctx, uint32_t ml)
{
	const SpGc4Cfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	const uint32_t qk = c->qk_nope + c->qk_rope;
	const uint32_t vd = c->heads * c->v_dim;
	char s1[SP_NAME_CAP];
	char s2[SP_NAME_CAP];
	bool ok = gc4_mtp_lin(ctx, ml, "self_attn.q_a_proj", "mtp.attn_q_a", c->q_lora) &&
		gc4_mtp_lin(ctx, ml, "self_attn.q_b_proj", "mtp.attn_q_b", c->heads * qk);
	ok = ok && gc4_mtp_lin(ctx, ml, "self_attn.kv_a_proj_with_mqa", "mtp.attn_kv_a", c->kv_lora + c->qk_rope);
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.kv_b_proj", ml);
	ok = ok && SpE55EmitDsaKvB(ctx->w, ctx->ckpt, s1, "mtp.attn_uk",
		"mtp.attn_uv", c->heads, 0, c->heads, c->qk_nope, c->v_dim, c->kv_lora);
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.gate_proj.weight", ml);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, "mtp.attn_gate", vd, h, 0, vd, false) &&
		gc4_mtp_lin(ctx, ml, "self_attn.o_proj", "mtp.attn_out", h);
	snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate_proj.weight", ml);
	snprintf(s2, sizeof(s2), "model.layers.%u.mlp.up_proj.weight", ml);
	const Gc4GateSpec gu = { s1, s2, "mtp.ffn_gate_up", c->dense_inter, h, 0, c->dense_inter };
	ok = ok && gc4_emit_gate_up(ctx, &gu);
	snprintf(s1, sizeof(s1), "model.layers.%u.mlp.down_proj.weight", ml);
	return ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, "mtp.ffn_down", h, c->dense_inter, 0, h, false);
}

static bool gc4_emit_mtp_body(const Gc4Ctx *ctx, uint32_t ml)
{
	const SpGc4Cfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	char s1[SP_NAME_CAP];
	bool ok = gc4_emit_yarn(ctx->w, c);
	snprintf(s1, sizeof(s1), "model.layers.%u.embed_tokens.weight", ml);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt,
		SpFindTensor(ctx->ckpt, s1) ? s1 : "model.embed_tokens.weight",
		"mtp.embed", c->vocab, h, 0, c->vocab, false);
	snprintf(s1, sizeof(s1), "model.layers.%u.shared_head.head.weight", ml);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt,
		SpFindTensor(ctx->ckpt, s1) ? s1 : "lm_head.weight",
		"mtp.head", c->vocab, h, 0, c->vocab, false);
	snprintf(s1, sizeof(s1), "model.layers.%u.eh_proj.weight", ml);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, "mtp.eh_proj",
		h, 2u * h, 0, h, false);
	return ok && gc4_emit_mtp_norms(ctx, ml) && gc4_emit_mtp_layers(ctx, ml);
}

static bool gc4_mtp_out_path(const Gc4MtpArgs *a, bool is_fp8, SpRankWriter *w)
{
	const size_t olen = strlen(a->out_arg);
	if (olen >= 3u && strcmp(a->out_arg + olen - 3u, ".sp") == 0) {
		snprintf(w->final_path, sizeof(w->final_path), "%s", a->out_arg);
		return true;
	}
	if (!SpMakeDirs(a->out_arg))
		return false;
	snprintf(w->final_path, sizeof(w->final_path), "%s/%s.%s.tp1.rank0.sp",
		a->out_arg, a->pack_name, is_fp8 ? "fp8" : "bf16");
	return true;
}

static bool gc4_mtp_finalize(SpRankWriter *w, const SpGc4Cfg *c, bool is_fp8)
{
	char cfg[1024];
	snprintf(cfg, sizeof(cfg),
		"{\"checkpoint_config\":{\"vocab_size\":%u,\"hidden_size\":%u,\"num_attention_heads\":%u,"
		"\"q_lora_rank\":%u,\"kv_lora_rank\":%u,\"qk_nope_head_dim\":%u,\"qk_rope_head_dim\":%u,"
		"\"v_head_dim\":%u,\"intermediate_size\":%u,\"is_fp8\":%u,\"rms_norm_eps\":%.8g,\"final_logit_softcapping\":%.8g}}",
		c->vocab, c->hidden, c->heads, c->q_lora, c->kv_lora, c->qk_nope,
		c->qk_rope, c->v_dim, c->dense_inter, is_fp8 ? 1u : 0u,
		(double)c->rms_eps, (double)c->softcap);
	if (!SpWriterFinalizeWithConfig(w, cfg, is_fp8 ? SP_CODEC_FP8_E4M3 : SP_CODEC_BF16))
		return false;
	printf("WROTE %s tensors=%zu codec=%s\n", w->final_path, w->entry_count,
		is_fp8 ? "fp8" : "bf16");
	return true;
}

static int32_t gc4_cmd_mtp(int32_t argc, char **argv)
{
	Gc4MtpArgs a;
	if (!gc4_parse_mtp_cli(argc, argv, &a))
		return 2;
	SpGc4Cfg c;
	SpCheckpoint ckpt = {0};
	SpRankWriter w = {0};
	char probe_name[SP_NAME_CAP];
	if (!gc4_parse_cfg(a.source_dir, &c) || !SpCheckpointLoad(a.source_dir, &ckpt)) {
		SpCheckpointDestroy(&ckpt);
		return 1;
	}
	snprintf(probe_name, sizeof(probe_name),
		"model.layers.%u.self_attn.q_a_proj.weight", c.layers);
	const SpTensorMeta *probe = SpFindTensor(&ckpt, probe_name);
	const bool is_fp8 = probe && probe->dtype == SP_DTYPE_F8_E4M3;
	if (!gc4_mtp_out_path(&a, is_fp8, &w)) {
		SpCheckpointDestroy(&ckpt);
		return 1;
	}
	snprintf(w.payload_path, sizeof(w.payload_path), "%s.payload", w.final_path);
	w.payload_fp = fopen(w.payload_path, "wb");
	const Gc4Ctx ctx = { &w, &ckpt, &c, 0, 1u, is_fp8, 0u };
	bool ok = w.payload_fp && gc4_emit_mtp_body(&ctx, c.layers) &&
		gc4_mtp_finalize(&w, &c, is_fp8);
	if (!ok)
		SpWriterCleanupPayload(&w);
	gc4_free(w.entries);
	SpCheckpointDestroy(&ckpt);
	return ok ? 0 : 1;
}

#define SpCmdPackGigaChat4 gc4_cmd_pack
#define SpCmdPackGigaChat4Mtp gc4_cmd_mtp
