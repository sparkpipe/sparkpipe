#pragma once

#include "sparkpipe/spark_beam_model.h"

typedef struct SpBeamCfg {
	uint32_t hidden;
	uint32_t layers;
	uint32_t full_layers;
	uint32_t dense_layers;
	uint32_t vocab;
	uint32_t heads;
	uint32_t kv_heads;
	uint32_t head_dim;
	uint32_t window;
	uint32_t dense_inter;
	uint32_t moe_inter;
	uint32_t experts;
	uint32_t top_k;
	uint32_t n_group;
	uint32_t topk_group;
} SpBeamCfg;

typedef struct BeamEmitCtx {
	SpRankWriter *w;
	const SpCheckpoint *ckpt;
	const SpBeamCfg *cfg;
	uint32_t tp;
	uint32_t rank;
	bool is_fp8;
} BeamEmitCtx;

typedef struct BeamSlice {
	uint32_t total;
	uint32_t offset;
	uint32_t count;
	uint32_t other;
} BeamSlice;

typedef struct BeamPackArgs {
	const char *source_dir;
	const char *out_dir;
	const char *pack_name;
	const char *dtype;
	uint32_t tp;
	int32_t single_rank;
	bool is_fp8;
} BeamPackArgs;

static void *beam_alloc(size_t bytes)
{
	return malloc(bytes);
}

static void beam_free(void *ptr)
{
	free(ptr);
}

static void beam_cfg_defaults(SpBeamCfg *c)
{
	memset(c, 0, sizeof(*c));
	c->hidden = SPARK_BEAM_MODEL_HIDDEN;
	c->layers = SPARK_BEAM_MODEL_LAYERS;
	c->full_layers = SPARK_BEAM_MODEL_FULL_LAYERS;
	c->dense_layers = SPARK_BEAM_MODEL_DENSE_LAYERS;
	c->vocab = SPARK_BEAM_MODEL_VOCAB;
	c->heads = SPARK_BEAM_MODEL_HEADS;
	c->kv_heads = SPARK_BEAM_MODEL_KV_HEADS;
	c->head_dim = SPARK_BEAM_MODEL_HEAD_DIM;
	c->window = SPARK_BEAM_MODEL_WINDOW;
	c->dense_inter = SPARK_BEAM_MODEL_DENSE_INTER;
	c->moe_inter = SPARK_BEAM_MODEL_MOE_INTER;
	c->experts = SPARK_BEAM_MODEL_EXPERTS;
	c->top_k = SPARK_BEAM_MODEL_TOP_K;
	c->n_group = SPARK_BEAM_MODEL_N_GROUP;
	c->topk_group = SPARK_BEAM_MODEL_TOPK_GROUP;
}

static bool beam_parse_layer_types(const SparkJsonDocument *doc, int32_t root,
	SpBeamCfg *c)
{
	const int32_t arr = SparkJsonFindObjectMember(doc, root, "layer_types");
	if (arr < 0) {
		return true;
	}
	const size_t n = SparkJsonGetArrayElementCount(doc, arr);
	if (!SparkJsonTokenIsType(doc, arr, SPARK_JSON_TOKEN_ARRAY) || n != c->layers) {
		return false;
	}
	uint32_t fc = 0u;
	for (size_t i = 0u; i < n; ++i) {
		const int32_t et = SparkJsonGetArrayElement(doc, arr, i);
		const bool is_f = SparkJsonStringEquals(doc, et, "full_attention");
		const bool is_s = SparkJsonStringEquals(doc, et, "sliding_attention");
		const bool exp_f = ((i + 1u) % 6u) == 0u || (i + 1u) == c->layers;
		if ((!is_f && !is_s) || is_f != exp_f) {
			return false;
		}
		if (is_f) {
			fc++;
		}
	}
	c->full_layers = fc;
	return true;
}

static bool beam_parse_mlp_types(const SparkJsonDocument *doc, int32_t root,
	SpBeamCfg *c)
{
	const int32_t arr = SparkJsonFindObjectMember(doc, root, "mlp_layer_types");
	if (arr < 0) {
		return true;
	}
	const size_t n = SparkJsonGetArrayElementCount(doc, arr);
	if (!SparkJsonTokenIsType(doc, arr, SPARK_JSON_TOKEN_ARRAY) || n != c->layers) {
		return false;
	}
	uint32_t dc = 0u;
	bool seen_moe = false;
	for (size_t i = 0u; i < n; ++i) {
		const int32_t et = SparkJsonGetArrayElement(doc, arr, i);
		const bool is_d = SparkJsonStringEquals(doc, et, "dense");
		const bool is_m = SparkJsonStringEquals(doc, et, "sparse") ||
			SparkJsonStringEquals(doc, et, "moe");
		if ((!is_d && !is_m) || (is_d && seen_moe)) {
			return false;
		}
		if (is_d) {
			dc++;
		} else {
			seen_moe = true;
		}
	}
	c->dense_layers = dc;
	return true;
}

static bool beam_cfg_valid(const SpBeamCfg *c)
{
	if (c->hidden == 0u || c->layers == 0u || c->vocab == 0u) {
		return false;
	}
	if (c->dense_layers > c->layers || c->full_layers > c->layers) {
		return false;
	}
	if (c->heads == 0u || c->kv_heads == 0u || (c->heads % c->kv_heads) != 0u) {
		return false;
	}
	if (c->head_dim == 0u || (c->head_dim % 2u) != 0u ||
		c->window == 0u || c->dense_inter == 0u) {
		return false;
	}
	if (c->dense_layers == c->layers) {
		return true;
	}
	if (c->moe_inter == 0u || c->experts == 0u ||
		c->top_k == 0u || c->top_k > c->experts) {
		return false;
	}
	return c->n_group > 0u && c->topk_group > 0u &&
		c->topk_group <= c->n_group && (c->experts % c->n_group) == 0u;
}

static bool beam_parse_config(const char *source_dir, SpBeamCfg *c)
{
	char path[SP_PATH_CAP];
	SparkJsonDocument doc;
	char *mtype = 0;
	beam_cfg_defaults(c);
	snprintf(path, sizeof(path), "%s/config.json", source_dir);
	SparkJsonDocumentReset(&doc);
	if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) {
		return false;
	}
	const int32_t root = SparkJsonGetRootToken(&doc);
	const int32_t tok = SparkJsonFindObjectMember(&doc, root, "model_type");
	if (tok < 0 || SparkJsonCopyString(&doc, tok, &mtype) != SPARK_STATUS_OK ||
		strcmp(mtype, "beam") != 0) {
		beam_free(mtype);
		SparkJsonDocumentDestroy(&doc);
		return false;
	}
	beam_free(mtype);
	const SpJsonU32Field uf[] = {
		{ "hidden_size", &c->hidden },
		{ "num_hidden_layers", &c->layers },
		{ "vocab_size", &c->vocab },
		{ "num_attention_heads", &c->heads },
		{ "num_key_value_heads", &c->kv_heads },
		{ "head_dim", &c->head_dim },
		{ "sliding_window", &c->window },
		{ "intermediate_size", &c->dense_inter },
		{ "moe_intermediate_size", &c->moe_inter },
		{ "num_experts", &c->experts },
		{ "num_experts_per_tok", &c->top_k },
		{ "n_group", &c->n_group },
		{ "topk_group", &c->topk_group }
	};
	bool ok = SpJsonU32Fields(&doc, root, uf, sizeof(uf) / sizeof(uf[0]));
	ok = ok && beam_parse_layer_types(&doc, root, c);
	ok = ok && beam_parse_mlp_types(&doc, root, c);
	SparkJsonDocumentDestroy(&doc);
	return ok && beam_cfg_valid(c);
}

static void beam_quant_group(const uint16_t *src, uint32_t len, uint8_t *dst,
	float *scale_out)
{
	float amax = 0.0f;
	for (uint32_t c = 0u; c < len; ++c) {
		const float a = fabsf(SpBf16ToF32(src[c]));
		if (a > amax) {
			amax = a;
		}
	}
	const float scale = amax > 0.0f ? (amax / SP_FP8_E4M3_MAX) : 1.0f;
	const float inv = 1.0f / scale;
	*scale_out = scale;
	for (uint32_t c = 0u; c < len; ++c) {
		dst[c] = SpF32ToFp8E4M3(SpBf16ToF32(src[c]) * inv);
	}
}

static void beam_quant_rows(const uint16_t *bf16, uint32_t rows, uint32_t cols,
	uint8_t *q, float *sc)
{
	const uint32_t groups = (cols + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
	for (uint32_t r = 0u; r < rows; ++r) {
		const uint16_t *src = bf16 + (size_t)r * cols;
		uint8_t *dst = q + (size_t)r * cols;
		float *srow = sc + (size_t)r * groups;
		for (uint32_t g = 0u; g < groups; ++g) {
			const uint32_t c0 = g * SP_FP8_E4M3_GROUP;
			const uint32_t rem = cols - c0;
			const uint32_t len = rem < SP_FP8_E4M3_GROUP ? rem : SP_FP8_E4M3_GROUP;
			beam_quant_group(src + c0, len, dst + c0, &srow[g]);
		}
	}
}

static bool beam_emit_buf(const BeamEmitCtx *ctx, const char *dst,
	const uint16_t *bf16, const uint32_t *shape, uint32_t ndim)
{
	if (ndim < 2u || ndim > 4u) {
		return false;
	}
	uint32_t rows = 1u;
	for (uint32_t d = 0u; d + 1u < ndim; ++d) {
		rows *= shape[d];
	}
	const uint32_t cols = shape[ndim - 1u];
	if (!ctx->is_fp8) {
		return SpWriterAppendEntry(ctx->w, dst, "bf16", shape, ndim, bf16,
			(size_t)rows * cols * sizeof(uint16_t), false, 0.0f);
	}
	const uint32_t groups = (cols + SP_FP8_E4M3_GROUP - 1u) / SP_FP8_E4M3_GROUP;
	uint8_t *q = (uint8_t *)beam_alloc((size_t)rows * cols * sizeof(uint8_t));
	float *sc = (float *)beam_alloc((size_t)rows * groups * sizeof(float));
	char sname[SPARK_NAMED_PACK_MAX_NAME_BYTES + 8u];
	uint32_t sshape[4] = { 0u, 0u, 0u, 0u };
	bool ok = q != 0 && sc != 0;
	if (ok) {
		for (uint32_t d = 0u; d < ndim; ++d) {
			sshape[d] = shape[d];
		}
		sshape[ndim - 1u] = groups;
		beam_quant_rows(bf16, rows, cols, q, sc);
		snprintf(sname, sizeof(sname), "%s.scale", dst);
		ok = SpWriterAppendEntry(ctx->w, dst, "fp8_e4m3", shape, ndim, q,
			(size_t)rows * cols * sizeof(uint8_t), false, 0.0f) &&
			SpWriterAppendEntry(ctx->w, sname, "f32", sshape, ndim, sc,
				(size_t)rows * groups * sizeof(float), false, 0.0f);
	}
	beam_free(q);
	beam_free(sc);
	return ok;
}

static bool beam_copy_cols(const SpCheckpoint *ckpt, const char *src_name,
	const BeamSlice *sl, uint16_t *dst)
{
	const SpTensorMeta *tm = 0;
	const uint32_t rows = sl->other;
	const uint8_t *raw = SpR1Raw(ckpt, src_name, (uint64_t)rows * sl->total, &tm);
	if (raw == 0 || sl->offset + sl->count > sl->total) {
		return false;
	}
	for (uint32_t r = 0u; r < rows; ++r) {
		const size_t base = (size_t)r * sl->total + sl->offset;
		if (tm->dtype == SP_DTYPE_BF16) {
			memcpy(dst + (size_t)r * sl->count, raw + base * sizeof(uint16_t),
				(size_t)sl->count * sizeof(uint16_t));
		} else {
			for (uint32_t c = 0u; c < sl->count; ++c) {
				dst[(size_t)r * sl->count + c] =
					SpF32ToBf16(SpLoadElementF32(raw, tm->dtype, base + c));
			}
		}
	}
	return true;
}

static bool beam_emit_row_linear(const BeamEmitCtx *ctx, const char *src,
	const char *dst, const BeamSlice *sl)
{
	uint16_t *buf = (uint16_t *)beam_alloc(
		(size_t)sl->count * sl->other * sizeof(uint16_t));
	uint32_t sh[2] = { sl->count, sl->other };
	const bool ok = buf != 0 &&
		SpR1CopyBf16Rows(ctx->ckpt, src, sl->total, sl->other, sl->offset,
			sl->count, buf) &&
		beam_emit_buf(ctx, dst, buf, sh, 2u);
	beam_free(buf);
	return ok;
}

static bool beam_emit_col_linear(const BeamEmitCtx *ctx, const char *src,
	const char *dst, const BeamSlice *sl)
{
	uint16_t *buf = (uint16_t *)beam_alloc(
		(size_t)sl->other * sl->count * sizeof(uint16_t));
	uint32_t sh[2] = { sl->other, sl->count };
	const bool ok = buf != 0 &&
		beam_copy_cols(ctx->ckpt, src, sl, buf) &&
		beam_emit_buf(ctx, dst, buf, sh, 2u);
	beam_free(buf);
	return ok;
}

static bool beam_emit_qkv(const BeamEmitCtx *ctx, uint32_t l, uint32_t r0,
	uint32_t nr)
{
	const SpBeamCfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	const uint32_t qw = c->heads * c->head_dim;
	const uint32_t kvw = c->kv_heads * c->head_dim;
	char sq[SP_NAME_CAP];
	char sk[SP_NAME_CAP];
	char sv[SP_NAME_CAP];
	char dst[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	uint16_t *buf = (uint16_t *)beam_alloc((size_t)nr * h * sizeof(uint16_t));
	uint32_t sh[2] = { nr, h };
	uint32_t done = 0u;
	bool ok = buf != 0;
	snprintf(sq, sizeof(sq), "model.layers.%u.self_attn.q_proj.weight", l);
	snprintf(sk, sizeof(sk), "model.layers.%u.self_attn.k_proj.weight", l);
	snprintf(sv, sizeof(sv), "model.layers.%u.self_attn.v_proj.weight", l);
	snprintf(dst, sizeof(dst), "layers.%u.attn_qkv", l);
	while (ok && done < nr) {
		const uint32_t g = r0 + done;
		const char *sname = sv;
		uint32_t tot_r = kvw;
		uint32_t loc_r0 = g - qw - kvw;
		uint32_t take = qw + 2u * kvw - g;
		if (g < qw) {
			sname = sq;
			tot_r = qw;
			loc_r0 = g;
			take = qw - g;
		} else if (g < qw + kvw) {
			sname = sk;
			tot_r = kvw;
			loc_r0 = g - qw;
			take = qw + kvw - g;
		}
		if (take > nr - done) {
			take = nr - done;
		}
		ok = SpR1CopyBf16Rows(ctx->ckpt, sname, tot_r, h, loc_r0, take,
			buf + (size_t)done * h);
		done += take;
	}
	ok = ok && beam_emit_buf(ctx, dst, buf, sh, 2u);
	beam_free(buf);
	return ok;
}

static bool beam_emit_gate_up(const BeamEmitCtx *ctx, uint32_t l,
	const BeamSlice *sl)
{
	char sg[SP_NAME_CAP];
	char su[SP_NAME_CAP];
	char dst[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	uint16_t *buf = (uint16_t *)beam_alloc(
		(size_t)2u * sl->count * sl->other * sizeof(uint16_t));
	uint32_t sh[2] = { 2u * sl->count, sl->other };
	bool ok = buf != 0;
	snprintf(sg, sizeof(sg), "model.layers.%u.mlp.gate_proj.weight", l);
	snprintf(su, sizeof(su), "model.layers.%u.mlp.up_proj.weight", l);
	snprintf(dst, sizeof(dst), "layers.%u.ffn_gate_up", l);
	ok = ok && SpR1CopyBf16Rows(ctx->ckpt, sg, sl->total, sl->other,
		sl->offset, sl->count, buf);
	ok = ok && SpR1CopyBf16Rows(ctx->ckpt, su, sl->total, sl->other,
		sl->offset, sl->count, buf + (size_t)sl->count * sl->other);
	ok = ok && beam_emit_buf(ctx, dst, buf, sh, 2u);
	beam_free(buf);
	return ok;
}

static bool beam_emit_experts(const BeamEmitCtx *ctx, uint32_t l,
	const char *proj, const char *dst, const BeamSlice *sl)
{
	char src[SP_NAME_CAP];
	const uint32_t loc_e = ctx->cfg->experts / ctx->tp;
	const uint32_t exp0 = ctx->rank * loc_e;
	const uint32_t rows = sl->count;
	const uint32_t cols = sl->other;
	uint32_t sh[3] = { loc_e, rows, cols };
	uint16_t *buf = (uint16_t *)beam_alloc(
		(size_t)loc_e * rows * cols * sizeof(uint16_t));
	bool ok = buf != 0;
	for (uint32_t e = 0u; ok && e < loc_e; ++e) {
		snprintf(src, sizeof(src), "model.layers.%u.mlp.experts.%u.%s.weight",
			l, exp0 + e, proj);
		ok = SpR1CopyBf16Rows(ctx->ckpt, src, rows, cols, 0u, rows,
			buf + (size_t)e * rows * cols);
	}
	ok = ok && beam_emit_buf(ctx, dst, buf, sh, 3u);
	beam_free(buf);
	return ok;
}

static bool beam_emit_layer_norms(const BeamEmitCtx *ctx, uint32_t l)
{
	const SpBeamCfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	const uint32_t lh = c->heads / ctx->tp;
	char s1[SP_NAME_CAP];
	char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	bool ok = true;
	snprintf(s1, sizeof(s1), "model.layers.%u.input_layernorm.weight", l);
	snprintf(d1, sizeof(d1), "layers.%u.input_norm", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, h, 0u, h, 0u);
	snprintf(s1, sizeof(s1), "model.layers.%u.post_attention_layernorm.weight", l);
	snprintf(d1, sizeof(d1), "layers.%u.post_attn_norm", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, h, 0u, h, 0u);
	snprintf(s1, sizeof(s1), "model.layers.%u.pre_feedforward_layernorm.weight", l);
	snprintf(d1, sizeof(d1), "layers.%u.pre_ffn_norm", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, h, 0u, h, 0u);
	snprintf(s1, sizeof(s1), "model.layers.%u.post_feedforward_layernorm.weight", l);
	snprintf(d1, sizeof(d1), "layers.%u.post_ffn_norm", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, h, 0u, h, 0u);
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.q_norm.weight", l);
	snprintf(d1, sizeof(d1), "layers.%u.q_norm", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, c->head_dim, 0u, c->head_dim, 0u);
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.k_norm.weight", l);
	snprintf(d1, sizeof(d1), "layers.%u.k_norm", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, c->head_dim, 0u, c->head_dim, 0u);
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.gate_bias", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_gate_bias", l);
	return ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, c->heads,
		ctx->rank * lh, lh, 0u);
}

static bool beam_emit_layer_mlp(const BeamEmitCtx *ctx, uint32_t l)
{
	const SpBeamCfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	const uint32_t dr = c->dense_inter / ctx->tp;
	char s1[SP_NAME_CAP];
	char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	if (l < c->dense_layers) {
		const BeamSlice ds = { c->dense_inter, ctx->rank * dr, dr, h };
		snprintf(s1, sizeof(s1), "model.layers.%u.mlp.down_proj.weight", l);
		snprintf(d1, sizeof(d1), "layers.%u.ffn_down", l);
		return beam_emit_gate_up(ctx, l, &ds) &&
			beam_emit_col_linear(ctx, s1, d1, &ds);
	}
	bool ok = true;
	snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate.weight", l);
	snprintf(d1, sizeof(d1), "layers.%u.router", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, c->experts * h, 0u,
		c->experts, h);
	snprintf(s1, sizeof(s1), "model.layers.%u.mlp.gate.e_score_correction_bias", l);
	snprintf(d1, sizeof(d1), "layers.%u.router_bias", l);
	ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, c->experts, 0u,
		c->experts, 0u);
	const BeamSlice w13 = { 0u, 0u, c->moe_inter, h };
	const BeamSlice w2 = { 0u, 0u, h, c->moe_inter };
	snprintf(d1, sizeof(d1), "layers.%u.moe_w1", l);
	ok = ok && beam_emit_experts(ctx, l, "gate_proj", d1, &w13);
	snprintf(d1, sizeof(d1), "layers.%u.moe_w3", l);
	ok = ok && beam_emit_experts(ctx, l, "up_proj", d1, &w13);
	snprintf(d1, sizeof(d1), "layers.%u.moe_w2", l);
	return ok && beam_emit_experts(ctx, l, "down_proj", d1, &w2);
}

static bool beam_emit_layer(const BeamEmitCtx *ctx, uint32_t l)
{
	const SpBeamCfg *c = ctx->cfg;
	const uint32_t h = c->hidden;
	const uint32_t rw = (c->heads / ctx->tp) * c->head_dim;
	const uint32_t qkv_r = ((c->heads + 2u * c->kv_heads) * c->head_dim) / ctx->tp;
	const BeamSlice attn_sl = { c->heads * c->head_dim, ctx->rank * rw, rw, h };
	char s1[SP_NAME_CAP];
	char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	bool ok = beam_emit_layer_norms(ctx, l);
	ok = ok && beam_emit_qkv(ctx, l, ctx->rank * qkv_r, qkv_r);
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.gate_proj.weight", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_gate", l);
	ok = ok && beam_emit_row_linear(ctx, s1, d1, &attn_sl);
	snprintf(s1, sizeof(s1), "model.layers.%u.self_attn.o_proj.weight", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_out", l);
	ok = ok && beam_emit_col_linear(ctx, s1, d1, &attn_sl);
	return ok && beam_emit_layer_mlp(ctx, l);
}

static bool beam_pack_rank(const SpCheckpoint *ckpt, const SpBeamCfg *c,
	const BeamPackArgs *args, uint32_t rank)
{
	const uint32_t h = c->hidden;
	const uint32_t vr = c->vocab / args->tp;
	const uint32_t dr = c->dense_inter / args->tp;
	const uint32_t loc_e = c->experts / args->tp;
	SpRankWriter w;
	char cfg_json[512];
	memset(&w, 0, sizeof(w));
	snprintf(w.final_path, sizeof(w.final_path), "%s/%s.%s.tp%u.rank%u.sp",
		args->out_dir, args->pack_name,
		args->is_fp8 ? "fp8_e4m3" : "bf16", args->tp, rank);
	snprintf(w.payload_path, sizeof(w.payload_path), "%s.payload", w.final_path);
	w.payload_fp = fopen(w.payload_path, "wb");
	bool ok = w.payload_fp != 0;
	ok = ok && SpR1EmitBf16Rows(&w, ckpt, "model.embed_tokens.weight", "embed",
		c->vocab, h, rank * vr, vr, false);
	ok = ok && SpR1EmitBf16Rows(&w, ckpt, "lm_head.weight", "head",
		c->vocab, h, rank * vr, vr, false);
	ok = ok && SpR1EmitF32(&w, ckpt, "model.norm.weight", "head_norm",
		h, 0u, h, 0u);
	const BeamEmitCtx ctx = { &w, ckpt, c, args->tp, rank, args->is_fp8 };
	for (uint32_t l = 0u; ok && l < c->layers; ++l) {
		ok = beam_emit_layer(&ctx, l);
	}
	snprintf(cfg_json, sizeof(cfg_json),
		"{\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,"
		"\"full_layers\":%u,\"dense_layers\":%u,\"vocab_rows\":%u,"
		"\"dense_rows\":%u,\"sliding_window\":%u,\"experts\":%u,"
		"\"local_experts\":%u,\"expert_first\":%u,\"top_k\":%u,"
		"\"moe_intermediate\":%u,\"is_fp8\":%u}",
		args->tp, rank, h, c->layers, c->full_layers, c->dense_layers, vr, dr,
		c->window, c->experts, loc_e, rank * loc_e, c->top_k, c->moe_inter,
		args->is_fp8 ? 1u : 0u);
	if (ok) {
		ok = SpWriterFinalizeWithConfig(&w, cfg_json,
			args->is_fp8 ? SP_CODEC_FP8_E4M3 : SP_CODEC_BF16);
	}
	if (!ok) {
		SpWriterCleanupPayload(&w);
	} else {
		printf("WROTE %s tensors=%zu codec=%s\n", w.final_path, w.entry_count,
			args->is_fp8 ? "fp8_e4m3" : "bf16");
	}
	beam_free(w.entries);
	return ok;
}

static bool beam_parse_cli(int32_t argc, char **argv, BeamPackArgs *a)
{
	a->source_dir = 0;
	a->out_dir = 0;
	a->pack_name = "beam";
	a->dtype = "bf16";
	a->tp = 16u;
	a->single_rank = -1;
	a->is_fp8 = false;
	bool aok = true;
	for (int32_t i = 0; i < argc; ++i) {
		if (i + 1 >= argc) {
			fprintf(stderr, "sparkpipe_pack pack-beam: unexpected argument %s\n",
				argv[i]);
			return false;
		}
		if (strcmp(argv[i], "--source") == 0) {
			a->source_dir = argv[++i];
		} else if (strcmp(argv[i], "--out") == 0) {
			a->out_dir = argv[++i];
		} else if (strcmp(argv[i], "--name") == 0) {
			a->pack_name = argv[++i];
		} else if (strcmp(argv[i], "--dtype") == 0) {
			a->dtype = argv[++i];
		} else if (strcmp(argv[i], "--tp") == 0) {
			aok = aok && SpParseArgU32(argv[++i], &a->tp);
		} else if (strcmp(argv[i], "--rank") == 0) {
			aok = aok && SpParseRankArg(argv[++i], &a->single_rank);
		} else {
			fprintf(stderr, "sparkpipe_pack pack-beam: unexpected argument %s\n",
				argv[i]);
			return false;
		}
	}
	if (strcmp(a->dtype, "fp8") == 0 || strcmp(a->dtype, "fp8_e4m3") == 0) {
		a->is_fp8 = true;
	} else if (strcmp(a->dtype, "bf16") != 0) {
		fprintf(stderr, "sparkpipe_pack pack-beam: unsupported --dtype '%s' "
			"(expected bf16 or fp8)\n", a->dtype);
		return false;
	}
	const bool tp_ok = a->tp == 1u || a->tp == 2u || a->tp == 4u ||
		a->tp == 8u || a->tp == 16u;
	if (!aok || !a->source_dir || !a->out_dir || !tp_ok ||
		!SpIsSafeName(a->pack_name) || a->single_rank >= (int32_t)a->tp) {
		fprintf(stderr, "usage: sparkpipe_pack pack-beam --source <dir> "
			"--out <dir> [--tp 1|2|4|8|16] [--rank R] [--dtype bf16|fp8] "
			"[--name <prefix>]\n");
		return false;
	}
	return true;
}

static bool beam_dims_divisible(const SpBeamCfg *cfg, uint32_t tp)
{
	if ((cfg->vocab % tp) != 0u || (cfg->heads % tp) != 0u) {
		return false;
	}
	const uint32_t qkv_dim = (cfg->heads + 2u * cfg->kv_heads) * cfg->head_dim;
	return (qkv_dim % tp) == 0u && (cfg->dense_inter % tp) == 0u &&
		(cfg->experts % tp) == 0u;
}

static int32_t SpCmdPackBeam(int32_t argc, char **argv)
{
	BeamPackArgs a;
	if (!beam_parse_cli(argc, argv, &a)) {
		return 2;
	}
	SpBeamCfg cfg;
	if (!beam_parse_config(a.source_dir, &cfg)) {
		fprintf(stderr, "sparkpipe_pack pack-beam: could not parse Beam config "
			"in %s/config.json\n", a.source_dir);
		return 1;
	}
	if (!beam_dims_divisible(&cfg, a.tp)) {
		fprintf(stderr, "sparkpipe_pack pack-beam: config dimensions do not "
			"divide evenly by tp=%u\n", a.tp);
		return 1;
	}
	SpCheckpoint ckpt;
	memset(&ckpt, 0, sizeof(ckpt));
	if (!SpCheckpointLoad(a.source_dir, &ckpt) || !SpMakeDirs(a.out_dir)) {
		SpCheckpointDestroy(&ckpt);
		return 1;
	}
	bool ok = true;
	if (a.single_rank >= 0) {
		ok = beam_pack_rank(&ckpt, &cfg, &a, (uint32_t)a.single_rank);
	} else {
		for (uint32_t r = 0u; ok && r < a.tp; ++r) {
			ok = beam_pack_rank(&ckpt, &cfg, &a, r);
		}
	}
	SpCheckpointDestroy(&ckpt);
	return ok ? 0 : 1;
}
