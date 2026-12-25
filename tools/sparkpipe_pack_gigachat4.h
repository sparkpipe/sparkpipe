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
	memset(c, 0, sizeof(*c));
	c->vocab = SPARK_GIGACHAT4_MODEL_VOCAB;
	c->q_lora = SPARK_GIGACHAT4_MODEL_Q_LORA;
	c->kv_lora = SPARK_GIGACHAT4_MODEL_KV_LORA;
	c->qk_nope = SPARK_GIGACHAT4_MODEL_QK_NOPE;
	c->qk_rope = SPARK_GIGACHAT4_MODEL_QK_ROPE;
	c->v_dim = SPARK_GIGACHAT4_MODEL_V_DIM;
	c->idx_heads = SPARK_GIGACHAT4_MODEL_INDEX_HEADS;
	c->idx_dim = SPARK_GIGACHAT4_MODEL_INDEX_DIM;
	c->idx_topk = SPARK_GIGACHAT4_MODEL_INDEX_TOPK;
	c->gdn_k_dim = SPARK_GIGACHAT4_MODEL_GDN_KEY_DIM;
	c->gdn_v_dim = SPARK_GIGACHAT4_MODEL_GDN_VAL_DIM;
	c->gdn_conv = SPARK_GIGACHAT4_MODEL_GDN_CONV;
	c->top_k = SPARK_GIGACHAT4_MODEL_TOP_K;
	c->rms_eps = SPARK_GIGACHAT4_MODEL_RMS_EPS;
	c->softcap = SPARK_GIGACHAT4_MODEL_LOGIT_SOFTCAP;
	c->rope_theta = (float)SPARK_GIGACHAT4_MODEL_ROPE_THETA;
	c->gdn_gate_scale = SPARK_GIGACHAT4_MODEL_GDN_GATE_SCALE;
	c->mtp_layers = 1u;
}

static bool gc4_cfg_core_ok(const SpGc4Cfg *c)
{
	if (c->hidden == 0u || c->layers == 0u || c->dense_layers > c->layers) {
		return false;
	}
	if (c->vocab == 0u || c->heads == 0u || c->dense_inter == 0u) {
		return false;
	}
	if (c->gdn_k_heads == 0u || c->gdn_v_heads < c->gdn_k_heads ||
		(c->gdn_v_heads % c->gdn_k_heads) != 0u) {
		return false;
	}
	if (c->gdn_k_dim == 0u || c->gdn_v_dim == 0u || c->gdn_conv == 0u) {
		return false;
	}
	if (c->q_lora == 0u || c->kv_lora == 0u || c->qk_nope == 0u) {
		return false;
	}
	if (c->qk_rope < 2u || (c->qk_rope % 2u) != 0u || c->qk_rope > 128u) {
		return false;
	}
	if (c->v_dim == 0u || c->idx_heads == 0u || c->idx_dim == 0u) {
		return false;
	}
	return c->idx_topk != 0u;
}

static bool gc4_cfg_scalars_ok(const SpGc4Cfg *c)
{
	if (c->dense_layers < c->layers) {
		if (c->moe_inter == 0u || c->experts == 0u ||
			c->top_k == 0u || c->top_k > c->experts) {
			return false;
		}
	}
	if (!isfinite(c->rms_eps) || c->rms_eps <= 0.0f) {
		return false;
	}
	if (!isfinite(c->softcap) || c->softcap < 0.0f) {
		return false;
	}
	if (!isfinite(c->rope_theta) || c->rope_theta <= 1.0f) {
		return false;
	}
	return isfinite(c->gdn_gate_scale);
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
		2ull * c->dense_inter > UINT32_MAX) {
		return false;
	}
	if (c->dense_layers < c->layers) {
		if (2ull * c->moe_inter > UINT32_MAX ||
			c->moe_inter > UINT32_MAX - SP_FP8_E4M3_GROUP) {
			return false;
		}
		if ((uint64_t)c->experts >
			SIZE_MAX / sizeof(float) / c->moe_inter / c->hidden) {
			return false;
		}
	}
	if (qk > UINT32_MAX || slot > UINT32_MAX ||
		(uint64_t)c->heads * qk > UINT32_MAX ||
		(uint64_t)c->heads * c->v_dim > UINT32_MAX) {
		return false;
	}
	if ((uint64_t)c->idx_heads * c->idx_dim > UINT32_MAX ||
		(uint64_t)c->gdn_v_heads * c->gdn_v_dim > UINT32_MAX ||
		tot_r > UINT32_MAX) {
		return false;
	}
	if (2ull * c->dense_inter > SIZE_MAX / sizeof(uint16_t) / c->hidden ||
		tot_r > SIZE_MAX / sizeof(float) / c->hidden) {
		return false;
	}
	return tot_r <= SIZE_MAX / sizeof(uint16_t) / c->gdn_conv;
}

static bool gc4_parse_cfg(const char *source_dir, SpGc4Cfg *c)
{
	char path[SP_PATH_CAP];
	SparkJsonDocument doc;
	gc4_cfg_defaults(c);
	snprintf(path, sizeof(path), "%s/config.json", source_dir);
	SparkJsonDocumentReset(&doc);
	if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) {
		return false;
	}
	const int32_t root = SparkJsonGetRootToken(&doc);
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
	bool ok = SpJsonU32Fields(&doc, root, uf, sizeof(uf) / sizeof(uf[0]));
	ok = ok && SpR1JsonF32(&doc, root, "rms_norm_eps", &c->rms_eps);
	ok = ok && SpR1JsonF32(&doc, root, "final_logit_softcapping", &c->softcap);
	ok = ok && SpR1JsonF32(&doc, root, "rope_theta", &c->rope_theta);
	ok = ok && SpR1JsonF32(&doc, root, "linear_sigmoid_gate_scale",
		&c->gdn_gate_scale);
	SparkJsonDocumentDestroy(&doc);
	return ok && gc4_cfg_core_ok(c) && gc4_cfg_scalars_ok(c) &&
		gc4_cfg_bounds_ok(c);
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
	if (!SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s, d, dim, 1u, 0u, dim, true)) {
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
		SPARK_GIGACHAT4_MODEL_NORM_RANK, 0u, dim, false);
}

static bool gc4_emit_lin(const Gc4Ctx *ctx, const Gc4LinSpec *sp)
{
	char wn[SP_NAME_CAP];
	if (ctx->is_fp8) {
		return SpE55EmitFp8(ctx->w, ctx->ckpt, sp->pfx, sp->dst,
			sp->tot_r, sp->tot_c, sp->r0, sp->nr, sp->c0, sp->nc);
	}
	snprintf(wn, sizeof(wn), "%s.weight", sp->pfx);
	if (sp->r0 == 0u && sp->nr == sp->tot_r &&
		(sp->c0 != 0u || sp->nc != sp->tot_c)) {
		return SpR1EmitBf16Cols(ctx->w, ctx->ckpt, wn, sp->dst,
			sp->tot_r, sp->tot_c, sp->c0, sp->nc);
	}
	if (sp->c0 == 0u && sp->nc == sp->tot_c) {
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
	const Gc4Ctx ctx = { w, ckpt, 0, 0u, 1u, is_fp8, 0u };
	return gc4_emit_lin(&ctx, sp);
}

static bool gc4_emit_gate_ext(SpRankWriter *w, const SpCheckpoint *ckpt,
	const Gc4GateSpec *sp)
{
	const Gc4Ctx ctx = { w, ckpt, 0, 0u, 1u, false, 0u };
	return gc4_emit_gate_up(&ctx, sp);
}

#define SpGc4EmitLinear(w_, ckpt_, pfx_, dst_, tr_, tc_, r0_, nr_, c0_, nc_, fp8_) \
	gc4_emit_lin_ext((w_), (ckpt_), (fp8_), \
		&(const Gc4LinSpec){ (pfx_), (dst_), (tr_), (tc_), (r0_), (nr_), (c0_), (nc_) })

#define SpGc4EmitBf16GateUp(w_, ckpt_, gs_, us_, dst_, tr_, cols_, r0_, nr_) \
	gc4_emit_gate_ext((w_), (ckpt_), \
		&(const Gc4GateSpec){ (gs_), (us_), (dst_), (tr_), (cols_), (r0_), (nr_) })

#include "sparkpipe_pack_gigachat4_ops.h"

static bool gc4_emit_full_attn(const Gc4Ctx *ctx, uint32_t l)
{
	const SpGc4Cfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	const uint32_t lh = c->heads / ctx->tp;
	const uint32_t h0 = ctx->rank * lh;
	const uint32_t qk = c->qk_nope + c->qk_rope;
	const uint32_t slot = c->kv_lora + c->qk_rope;
	char s[SP_NAME_CAP];
	char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	char d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.q_a_proj", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_q_a", l);
	const Gc4LinSpec qa = { s, d1, c->q_lora, h, 0u, c->q_lora, 0u, h };
	bool ok = gc4_emit_lin(ctx, &qa);
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.q_a_layernorm", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_q_a_norm", l);
	ok = ok && gc4_emit_norm(ctx, s, d1, c->q_lora);
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.q_b_proj", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_q_b", l);
	const Gc4LinSpec qb = {
		s, d1, c->heads * qk, c->q_lora, h0 * qk, lh * qk, 0u, c->q_lora
	};
	ok = ok && gc4_emit_lin(ctx, &qb);
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.kv_a_proj_with_mqa", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_kv_a", l);
	const Gc4LinSpec kva = { s, d1, slot, h, 0u, slot, 0u, h };
	ok = ok && gc4_emit_lin(ctx, &kva);
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.kv_a_layernorm", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_kv_a_norm", l);
	ok = ok && gc4_emit_norm(ctx, s, d1, c->kv_lora);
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
	const Gc4LinSpec ao = {
		s, d1, h, c->heads * c->v_dim, 0u, h, h0 * c->v_dim, lh * c->v_dim
	};
	ok = ok && gc4_emit_lin(ctx, &ao);
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.indexer.wq_b", l);
	snprintf(d1, sizeof(d1), "layers.%u.index_q", l);
	const Gc4LinSpec iq = {
		s, d1, c->idx_heads * c->idx_dim, c->q_lora,
		0u, c->idx_heads * c->idx_dim, 0u, c->q_lora
	};
	ok = ok && gc4_emit_lin(ctx, &iq);
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.indexer.wk.weight", l);
	snprintf(d1, sizeof(d1), "layers.%u.index_k", l);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s, d1, c->idx_dim, h,
		0u, c->idx_dim, false);
	snprintf(s, sizeof(s), "model.layers.%u.self_attn.indexer.k_norm.weight", l);
	snprintf(d1, sizeof(d1), "layers.%u.index_k_norm", l);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s, d1, c->idx_dim, 1u,
		0u, c->idx_dim, true);
	snprintf(s, sizeof(s),
		"model.layers.%u.self_attn.indexer.weights_proj.weight", l);
	snprintf(d1, sizeof(d1), "layers.%u.index_weights", l);
	return ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s, d1, c->idx_heads, h,
		0u, c->idx_heads, false);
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
		0u, c->hidden, v0 * c->gdn_v_dim, nv_loc * c->gdn_v_dim
	};
	return ok && gc4_emit_lin(ctx, &go);
}

static bool gc4_emit_dense_ffn(const Gc4Ctx *ctx, uint32_t l)
{
	const SpGc4Cfg *c = ctx->cfg;
	const uint32_t d_rows = c->dense_inter / ctx->tp;
	char s1[SP_NAME_CAP];
	char s2[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate_proj.weight", l);
	snprintf(s2, sizeof(s2), "model.layers.%u.mlp.up_proj.weight", l);
	snprintf(d, sizeof(d), "layers.%u.ffn_gate_up", l);
	const Gc4GateSpec gu = {
		s1, s2, d, c->dense_inter, c->hidden, ctx->rank * d_rows, d_rows
	};
	bool ok = gc4_emit_gate_up(ctx, &gu);
	snprintf(s1, sizeof(s1), "model.layers.%u.mlp.down_proj.weight", l);
	snprintf(d, sizeof(d), "layers.%u.ffn_down", l);
	return ok && SpR1EmitBf16Cols(ctx->w, ctx->ckpt, s1, d, c->hidden,
		c->dense_inter, ctx->rank * d_rows, d_rows);
}

static bool gc4_emit_moe_ffn(const Gc4Ctx *ctx, uint32_t l)
{
	const SpGc4Cfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	const uint32_t le = c->experts / ctx->tp;
	const uint32_t exp0 = ctx->rank * le;
	const uint32_t sh_rows = c->moe_inter / ctx->tp;
	char s1[SP_NAME_CAP];
	char s2[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate.weight", l);
	snprintf(d, sizeof(d), "layers.%u.router", l);
	bool ok = SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, d, c->experts, h,
		0u, c->experts, false);
	snprintf(s1, sizeof(s1),
		"model.layers.%u.mlp.gate.e_score_correction_bias", l);
	snprintf(d, sizeof(d), "layers.%u.router_bias", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d, c->experts, 0u,
		c->experts, 0u);
	snprintf(s1, sizeof(s1),
		"model.layers.%u.mlp.shared_experts.gate_proj.weight", l);
	snprintf(s2, sizeof(s2),
		"model.layers.%u.mlp.shared_experts.up_proj.weight", l);
	snprintf(d, sizeof(d), "layers.%u.shared_gate_up", l);
	const Gc4GateSpec gu = {
		s1, s2, d, c->moe_inter, h, ctx->rank * sh_rows, sh_rows
	};
	ok = ok && gc4_emit_gate_up(ctx, &gu);
	snprintf(s1, sizeof(s1),
		"model.layers.%u.mlp.shared_experts.down_proj.weight", l);
	snprintf(d, sizeof(d), "layers.%u.shared_down", l);
	ok = ok && SpR1EmitBf16Cols(ctx->w, ctx->ckpt, s1, d, h, c->moe_inter,
		ctx->rank * sh_rows, sh_rows);
	snprintf(d, sizeof(d), "layers.%u.moe_w1", l);
	const Gc4ExpSpec e1 = { l, "gate_proj", d, exp0, le, c->moe_inter, h };
	ok = ok && g_emit_exp(ctx, &e1);
	snprintf(d, sizeof(d), "layers.%u.moe_w3", l);
	const Gc4ExpSpec e3 = { l, "up_proj", d, exp0, le, c->moe_inter, h };
	ok = ok && g_emit_exp(ctx, &e3);
	snprintf(d, sizeof(d), "layers.%u.moe_w2", l);
	const Gc4ExpSpec e2 = { l, "down_proj", d, exp0, le, h, c->moe_inter };
	return ok && g_emit_exp(ctx, &e2);
}

static bool gc4_emit_layer(const Gc4Ctx *ctx, uint32_t l)
{
	const uint32_t h = ctx->cfg->hidden;
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(s, sizeof(s), "model.layers.%u.input_layernorm", l);
	snprintf(d, sizeof(d), "layers.%u.input_norm", l);
	bool ok = gc4_emit_norm(ctx, s, d, h);
	snprintf(s, sizeof(s), "model.layers.%u.post_self_attn_layernorm", l);
	snprintf(d, sizeof(d), "layers.%u.post_attn_norm", l);
	ok = ok && gc4_emit_norm(ctx, s, d, h);
	snprintf(s, sizeof(s), "model.layers.%u.post_attention_layernorm", l);
	snprintf(d, sizeof(d), "layers.%u.pre_mlp_norm", l);
	ok = ok && gc4_emit_norm(ctx, s, d, h);
	snprintf(s, sizeof(s), "model.layers.%u.post_feedforward_layernorm", l);
	snprintf(d, sizeof(d), "layers.%u.post_mlp_norm", l);
	ok = ok && gc4_emit_norm(ctx, s, d, h);
	ok = ok && (SparkGigaChat4IsFullAttn(l) != 0u
		? gc4_emit_full_attn(ctx, l)
		: gc4_emit_gdn_attn(ctx, l));
	return ok && (l < ctx->cfg->dense_layers
		? gc4_emit_dense_ffn(ctx, l)
		: gc4_emit_moe_ffn(ctx, l));
}

static const char *gc4_codec_tag(bool is_fp8, uint32_t exp_codec)
{
	if (exp_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1) {
		return is_fp8 ? "fp8_nvfp4" : "bf16_nvfp4";
	}
	return is_fp8 ? "fp8" : "bf16";
}

static bool gc4_pack_rank(const SpCheckpoint *ckpt, const SpGc4Cfg *c,
	const Gc4PackArgs *a, uint32_t rank)
{
	const uint32_t tp = a->tp;
	const uint32_t vr = c->vocab / tp;
	const uint32_t le = c->experts / tp;
	const uint32_t full_l = c->layers / SPARK_GIGACHAT4_MODEL_FULL_PERIOD;
	const uint32_t gdn_l = c->layers - full_l;
	const char *tag = gc4_codec_tag(a->is_fp8, a->exp_codec);
	SpRankWriter w;
	char cfg[1024];
	memset(&w, 0, sizeof(w));
	snprintf(w.final_path, sizeof(w.final_path), "%s/%s.%s.tp%u.rank%u.sp",
		a->out_dir, a->pack_name, tag, tp, rank);
	snprintf(w.payload_path, sizeof(w.payload_path), "%s.payload", w.final_path);
	w.payload_fp = fopen(w.payload_path, "wb");
	if (w.payload_fp == 0) {
		return false;
	}
	const Gc4Ctx ctx = { &w, ckpt, c, rank, tp, a->is_fp8, a->exp_codec };
	bool ok = gc4_emit_yarn(&w, c) &&
		SpR1EmitBf16Rows(&w, ckpt, "model.embed_tokens.weight", "embed",
			c->vocab, c->hidden, rank * vr, vr, false) &&
		SpR1EmitBf16Rows(&w, ckpt, "lm_head.weight", "head",
			c->vocab, c->hidden, rank * vr, vr, false) &&
		gc4_emit_norm(&ctx, "model.norm", "final_norm", c->hidden);
	for (uint32_t l = 0u; ok && l < c->layers; ++l) {
		ok = gc4_emit_layer(&ctx, l);
	}
	snprintf(cfg, sizeof(cfg),
		"{\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,"
		"\"full_layers\":%u,\"gdn_layers\":%u,\"dense_layers\":%u,"
		"\"vocab_rows\":%u,\"dense_rows\":%u,\"shared_rows\":%u,\"experts\":%u,"
		"\"local_experts\":%u,\"expert_first\":%u,\"top_k\":%u,"
		"\"moe_intermediate\":%u,\"is_fp8\":%u}",
		tp, rank, c->hidden, c->layers, full_l, gdn_l, c->dense_layers, vr,
		c->dense_inter / tp, c->moe_inter / tp, c->experts, le, rank * le,
		c->top_k, c->moe_inter, a->is_fp8 ? 1u : 0u);
	if (ok) {
		ok = SpWriterFinalizeWithConfig(&w, cfg,
			a->is_fp8 ? SP_CODEC_FP8_E4M3 : SP_CODEC_BF16);
	}
	if (!ok) {
		SpWriterCleanupPayload(&w);
	} else {
		printf("WROTE %s tensors=%zu codec=%s\n", w.final_path,
			w.entry_count, tag);
	}
	gc4_free(w.entries);
	return ok;
}

static bool gc4_parse_cli(int32_t argc, char **argv, Gc4PackArgs *a)
{
	memset(a, 0, sizeof(*a));
	a->pack_name = "gigachat4";
	a->tp = 16u;
	a->only_rank = -1;
	bool aok = true;
	for (int32_t i = 0; i < argc; ++i) {
		if (i + 1 >= argc) {
			fprintf(stderr, "sparkpipe_pack pack-gigachat4: unexpected argument %s\n",
				argv[i]);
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
		} else if (strcmp(argv[i], "--rank") == 0) {
			aok = aok && SpParseRankArg(argv[++i], &a->only_rank);
		} else if (strcmp(argv[i], "--expert-dtype") == 0) {
			aok = aok && SpParseDtypeFlag(argv[++i], &a->exp_codec, true);
		} else {
			fprintf(stderr, "sparkpipe_pack pack-gigachat4: unexpected argument %s\n",
				argv[i]);
			return false;
		}
	}
	const bool tp_ok = a->tp == 1u || a->tp == 2u || a->tp == 4u ||
		a->tp == 8u || a->tp == 16u;
	if (!aok || a->source_dir == 0 || a->out_dir == 0 ||
		!SpIsSafeName(a->pack_name) || !tp_ok ||
		a->only_rank >= (int32_t)a->tp) {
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
		(c->dense_inter % tp) != 0u) {
		return false;
	}
	if ((c->gdn_k_heads % tp) != 0u || (c->gdn_v_heads % tp) != 0u) {
		return false;
	}
	if (c->dense_layers < c->layers) {
		return (c->experts % tp) == 0u && (c->moe_inter % tp) == 0u;
	}
	return true;
}

static int32_t SpCmdPackGigaChat4(int32_t argc, char **argv)
{
	Gc4PackArgs a;
	if (!gc4_parse_cli(argc, argv, &a)) {
		return 2;
	}
	SpGc4Cfg c;
	if (!gc4_parse_cfg(a.source_dir, &c)) {
		return 1;
	}
	if (!gc4_dims_ok(&c, a.tp)) {
		fprintf(stderr, "sparkpipe_pack pack-gigachat4: invalid tp=%u "
			"rank=%" PRId32 " for GigaChat4 geometry\n", a.tp, a.only_rank);
		return 1;
	}
	SpCheckpoint ckpt;
	memset(&ckpt, 0, sizeof(ckpt));
	if (!SpCheckpointLoad(a.source_dir, &ckpt)) {
		return 1;
	}
	const SpTensorMeta *probe = SpFindTensor(&ckpt,
		"model.layers.0.self_attn.in_proj_qkvz.weight");
	if (probe != 0 && probe->dtype == SP_DTYPE_F8_E4M3) {
		a.is_fp8 = true;
	}
	if (a.exp_codec == 0u) {
		a.exp_codec = a.is_fp8
			? SPARK_WEIGHT_CODEC_FP8_E4M3
			: SPARK_WEIGHT_CODEC_BF16;
	}
	if (!SpMakeDirs(a.out_dir)) {
		SpCheckpointDestroy(&ckpt);
		return 1;
	}
	const uint32_t r_beg = a.only_rank >= 0 ? (uint32_t)a.only_rank : 0u;
	const uint32_t r_end = a.only_rank >= 0 ? (uint32_t)a.only_rank + 1u : a.tp;
	bool ok = true;
	for (uint32_t r = r_beg; ok && r < r_end; ++r) {
		ok = gc4_pack_rank(&ckpt, &c, &a, r);
	}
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
			fprintf(stderr, "sparkpipe_pack pack-gigachat4-mtp: unexpected "
				"argument %s\n", argv[i]);
			return false;
		}
		if (strcmp(argv[i], "--source") == 0) {
			a->source_dir = argv[++i];
		} else if (strcmp(argv[i], "--out") == 0) {
			a->out_arg = argv[++i];
		} else if (strcmp(argv[i], "--name") == 0) {
			a->pack_name = argv[++i];
		} else {
			fprintf(stderr, "sparkpipe_pack pack-gigachat4-mtp: unexpected "
				"argument %s\n", argv[i]);
			return false;
		}
	}
	if (a->source_dir == 0 || a->out_arg == 0 || !SpIsSafeName(a->pack_name)) {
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

static bool gc4_emit_mtp_body(const Gc4Ctx *ctx, uint32_t ml)
{
	const SpGc4Cfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	const uint32_t qk = c->qk_nope + c->qk_rope;
	const uint32_t slot = c->kv_lora + c->qk_rope;
	char s1[SP_NAME_CAP];
	char s2[SP_NAME_CAP];
	bool ok = gc4_emit_yarn(ctx->w, c);
	snprintf(s1, sizeof(s1), "model.layers.%u.embed_tokens.weight", ml);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt,
		SpFindTensor(ctx->ckpt, s1) != 0 ? s1 : "model.embed_tokens.weight",
		"mtp.embed", c->vocab, h, 0u, c->vocab, false);
	snprintf(s1, sizeof(s1), "model.layers.%u.shared_head.head.weight", ml);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt,
		SpFindTensor(ctx->ckpt, s1) != 0 ? s1 : "lm_head.weight",
		"mtp.head", c->vocab, h, 0u, c->vocab, false);
	snprintf(s1, sizeof(s1), "model.layers.%u.eh_proj.weight", ml);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, "mtp.eh_proj",
		h, 2u * h, 0u, h, false);
	ok = ok && gc4_emit_mtp_norms(ctx, ml);
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.q_a_proj", ml);
	const Gc4LinSpec qa = { s1, "mtp.attn_q_a", c->q_lora, h, 0u, c->q_lora, 0u, h };
	ok = ok && gc4_emit_lin(ctx, &qa);
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.q_b_proj", ml);
	const Gc4LinSpec qb = {
		s1, "mtp.attn_q_b", c->heads * qk, c->q_lora,
		0u, c->heads * qk, 0u, c->q_lora
	};
	ok = ok && gc4_emit_lin(ctx, &qb);
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.kv_a_proj_with_mqa", ml);
	const Gc4LinSpec kva = { s1, "mtp.attn_kv_a", slot, h, 0u, slot, 0u, h };
	ok = ok && gc4_emit_lin(ctx, &kva);
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.kv_b_proj", ml);
	ok = ok && SpE55EmitDsaKvB(ctx->w, ctx->ckpt, s1, "mtp.attn_uk",
		"mtp.attn_uv", c->heads, 0u, c->heads, c->qk_nope, c->v_dim, c->kv_lora);
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.gate_proj.weight", ml);
	ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, "mtp.attn_gate",
		c->heads * c->v_dim, h, 0u, c->heads * c->v_dim, false);
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.o_proj", ml);
	const Gc4LinSpec ao = {
		s1, "mtp.attn_out", h, c->heads * c->v_dim,
		0u, h, 0u, c->heads * c->v_dim
	};
	ok = ok && gc4_emit_lin(ctx, &ao);
	snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate_proj.weight", ml);
	snprintf(s2, sizeof(s2), "model.layers.%u.mlp.up_proj.weight", ml);
	const Gc4GateSpec gu = {
		s1, s2, "mtp.ffn_gate_up", c->dense_inter, h, 0u, c->dense_inter
	};
	ok = ok && gc4_emit_gate_up(ctx, &gu);
	snprintf(s1, sizeof(s1), "model.layers.%u.mlp.down_proj.weight", ml);
	return ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, "mtp.ffn_down",
		h, c->dense_inter, 0u, h, false);
}

static int32_t SpCmdPackGigaChat4Mtp(int32_t argc, char **argv)
{
	Gc4MtpArgs a;
	if (!gc4_parse_mtp_cli(argc, argv, &a)) {
		return 2;
	}
	SpGc4Cfg c;
	SpCheckpoint ckpt;
	SpRankWriter w;
	memset(&ckpt, 0, sizeof(ckpt));
	memset(&w, 0, sizeof(w));
	if (!gc4_parse_cfg(a.source_dir, &c) || !SpCheckpointLoad(a.source_dir, &ckpt)) {
		SpCheckpointDestroy(&ckpt);
		return 1;
	}
	char probe_name[SP_NAME_CAP];
	snprintf(probe_name, sizeof(probe_name),
		"model.layers.%u.self_attn.q_a_proj.weight", c.layers);
	const SpTensorMeta *probe = SpFindTensor(&ckpt, probe_name);
	const bool is_fp8 = probe != 0 && probe->dtype == SP_DTYPE_F8_E4M3;
	const size_t olen = strlen(a.out_arg);
	if (olen >= 3u && strcmp(a.out_arg + olen - 3u, ".sp") == 0) {
		snprintf(w.final_path, sizeof(w.final_path), "%s", a.out_arg);
	} else {
		if (!SpMakeDirs(a.out_arg)) {
			SpCheckpointDestroy(&ckpt);
			return 1;
		}
		snprintf(w.final_path, sizeof(w.final_path), "%s/%s.%s.tp1.rank0.sp",
			a.out_arg, a.pack_name, is_fp8 ? "fp8" : "bf16");
	}
	snprintf(w.payload_path, sizeof(w.payload_path), "%s.payload", w.final_path);
	w.payload_fp = fopen(w.payload_path, "wb");
	const Gc4Ctx ctx = { &w, &ckpt, &c, 0u, 1u, is_fp8, 0u };
	bool ok = w.payload_fp != 0 && gc4_emit_mtp_body(&ctx, c.layers);
	char cfg[1024];
	snprintf(cfg, sizeof(cfg),
		"{\"checkpoint_config\":{\"vocab_size\":%u,\"hidden_size\":%u,"
		"\"num_attention_heads\":%u,\"q_lora_rank\":%u,\"kv_lora_rank\":%u,"
		"\"qk_nope_head_dim\":%u,\"qk_rope_head_dim\":%u,\"v_head_dim\":%u,"
		"\"intermediate_size\":%u,\"is_fp8\":%u,\"rms_norm_eps\":%.8g,"
		"\"final_logit_softcapping\":%.8g}}",
		c.vocab, c.hidden, c.heads, c.q_lora, c.kv_lora, c.qk_nope, c.qk_rope,
		c.v_dim, c.dense_inter, is_fp8 ? 1u : 0u, (double)c.rms_eps,
		(double)c.softcap);
	if (ok) {
		ok = SpWriterFinalizeWithConfig(&w, cfg,
			is_fp8 ? SP_CODEC_FP8_E4M3 : SP_CODEC_BF16);
	}
	if (!ok) {
		SpWriterCleanupPayload(&w);
	} else {
		printf("WROTE %s tensors=%zu codec=%s\n", w.final_path, w.entry_count,
			is_fp8 ? "fp8" : "bf16");
	}
	gc4_free(w.entries);
	SpCheckpointDestroy(&ckpt);
	return ok ? 0 : 1;
}
