#pragma once

#include "sparkpipe/spark_mistral4_model.h"

typedef struct MistralCfg {
	uint32_t hidden;
	uint32_t layers;
	uint32_t vocab;
	uint32_t heads;
	uint32_t head_dim;
	uint32_t dense_inter;
	uint32_t kv_lora;
	uint32_t qk_nope;
	uint32_t qk_rope;
	uint32_t v_dim;
	uint32_t experts;
	uint32_t top_k;
	uint32_t moe_inter;
	uint32_t shared_inter;
	uint32_t idx_heads;
	uint32_t idx_dim;
	uint32_t idx_topk;
	uint32_t mtp_layers;
	uint32_t mtp_depth;
	uint32_t mtp_window;
	uint32_t mtp_markov;
	uint32_t mtp_taps;
	float norm_eps;
	float softcap;
	float rope_theta;
} MistralCfg;

typedef struct MistralPackCtx {
	SpCheckpoint ckpt;
	MistralCfg cfg;
	SpPackCliCommon cli;
	uint8_t *w_buf;
	uint8_t *s_buf;
	size_t w_cap;
	size_t s_cap;
	bool is_nvfp4;
} MistralPackCtx;

typedef struct MistralRankCtx {
	SpRankWriter *w;
	const SpCheckpoint *ckpt;
	const MistralCfg *c;
	uint8_t *w_buf;
	uint8_t *s_buf;
	size_t w_cap;
	size_t s_cap;
	uint32_t tp;
	uint32_t rank;
	bool is_nvfp4;
} MistralRankCtx;

typedef struct MistralBlockBox {
	uint32_t tot_r;
	uint32_t tot_c;
	uint32_t r0;
	uint32_t nr;
	uint32_t c0;
	uint32_t nc;
} MistralBlockBox;

typedef struct MistralExpertSpec {
	uint32_t layer;
	const char *part;
	const char *dst;
	uint32_t out_dim;
	uint32_t in_dim;
} MistralExpertSpec;

typedef struct MistralRowEntry {
	const char *src;
	const char *dst;
	uint32_t rows;
	uint32_t cols;
	uint32_t off;
	uint32_t kind;
} MistralRowEntry;

static void MistralInitDefaults(MistralCfg *c)
{
	*c = (MistralCfg){
		SPARK_MISTRAL4_MODEL_HIDDEN, SPARK_MISTRAL4_MODEL_LAYERS, SPARK_MISTRAL4_MODEL_VOCAB,
		SPARK_MISTRAL4_MODEL_HEADS, SPARK_MISTRAL4_MODEL_HEAD_DIM, SPARK_MISTRAL4_MODEL_DENSE_INTER,
		SPARK_MISTRAL4_MODEL_LATENT, SPARK_MISTRAL4_MODEL_QK_NOPE_ROPE, SPARK_MISTRAL4_MODEL_QK_ROPE,
		SPARK_MISTRAL4_MODEL_V_HEAD_DIM, SPARK_MISTRAL4_MODEL_EXPERTS, SPARK_MISTRAL4_MODEL_TOP_K,
		SPARK_MISTRAL4_MODEL_MOE_INTER, SPARK_MISTRAL4_MODEL_SHARED_INTER,
		SPARK_MISTRAL4_MODEL_INDEX_HEADS, SPARK_MISTRAL4_MODEL_INDEX_DIM, SPARK_MISTRAL4_MODEL_INDEX_TOPK,
		SPARK_MISTRAL4_MODEL_MTP_LAYERS, SPARK_MISTRAL4_MODEL_MTP_DEPTH, SPARK_MISTRAL4_MODEL_MTP_WINDOW,
		SPARK_MISTRAL4_MODEL_MTP_MARKOV_RANK, SPARK_MISTRAL4_MODEL_MTP_TAPS,
		SPARK_MISTRAL4_MODEL_RMS_EPS, SPARK_MISTRAL4_MODEL_LOGIT_SOFTCAP,
		(float)SPARK_MISTRAL4_MODEL_ROPE_THETA
	};
}

static bool MistralParseSubJson(const SparkJsonDocument *doc, int32_t root, MistralCfg *c)
{
	bool ok = true;
	int32_t dsa = SparkJsonFindObjectMember(doc, root, "dsa");
	if (dsa >= 0) {
		const SpJsonU32Field df[] = {
			{ "n_heads", &c->idx_heads }, { "head_dim", &c->idx_dim }, { "topk", &c->idx_topk }
		};
		ok = SpJsonU32Fields(doc, dsa, df, 3u) && ok;
	}
	int32_t moe = SparkJsonFindObjectMember(doc, root, "moe");
	if (moe >= 0) {
		uint32_t nsh = 1u;
		const SpJsonU32Field mf[] = {
			{ "num_experts", &c->experts }, { "num_experts_per_tok", &c->top_k },
			{ "expert_hidden_dim", &c->moe_inter }, { "num_shared_experts", &nsh }
		};
		ok = SpJsonU32Fields(doc, moe, mf, 4u) && ok;
		if (!nsh || !c->moe_inter || c->moe_inter > UINT32_MAX / nsh)
			return false;
		c->shared_inter = c->moe_inter * nsh;
	}
	int32_t mtp = SparkJsonFindObjectMember(doc, root, "mtp");
	if (mtp >= 0) {
		ok = SpR1JsonU32(doc, mtp, "n_layers", &c->mtp_layers) && ok;
		ok = SpR1JsonU32(doc, mtp, "depth", &c->mtp_depth) && ok;
		int32_t ds = SparkJsonFindObjectMember(doc, mtp, "dspark");
		if (ds >= 0)
			ok = SpR1JsonU32(doc, ds, "markov_rank", &c->mtp_markov) && ok;
	}
	return ok;
}

static bool MistralAlignedFp8(uint32_t v)
{
	return v >= SP_FP8_E4M3_GROUP && (v % SP_FP8_E4M3_GROUP) == 0u;
}

static bool MistralValidAttnCfg(const MistralCfg *c)
{
	if (!c->layers || !c->vocab || !c->heads || !c->head_dim)
		return false;
	if (!c->kv_lora || !c->qk_nope || !c->v_dim)
		return false;
	if (c->qk_rope < 2u || (c->qk_rope % 2u) != 0u || c->qk_rope > 128u)
		return false;
	return c->idx_heads > 0u && c->idx_dim > 0u &&
		((c->idx_heads * c->idx_dim) % SP_FP8_E4M3_GROUP) == 0u;
}

static bool MistralValidCfg(const MistralCfg *c)
{
	if (!MistralValidAttnCfg(c) || !MistralAlignedFp8(c->hidden))
		return false;
	if (!MistralAlignedFp8(c->dense_inter) || !MistralAlignedFp8(c->shared_inter))
		return false;
	if (!c->experts || !c->top_k || c->top_k > c->experts)
		return false;
	if (c->moe_inter < SP_MX_GROUP || (c->moe_inter % SP_MX_GROUP) != 0u)
		return false;
	return c->mtp_depth >= 1u && c->mtp_markov > 0u && c->norm_eps > 0.0f && c->rope_theta > 1.0f;
}

static bool MistralParseParams(const char *source_dir, MistralCfg *c)
{
	char path[SP_PATH_CAP];
	SparkJsonDocument doc;
	MistralInitDefaults(c);
	snprintf(path, sizeof(path), "%s/params.json", source_dir);
	SparkJsonDocumentReset(&doc);
	if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) {
		snprintf(path, sizeof(path), "%s/config.json", source_dir);
		SparkJsonDocumentReset(&doc);
		if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK)
			return false;
	}
	int32_t root = SparkJsonGetRootToken(&doc);
	const SpJsonU32Field rf[] = {
		{ "dim", &c->hidden }, { "n_layers", &c->layers }, { "vocab_size", &c->vocab },
		{ "n_heads", &c->heads }, { "head_dim", &c->head_dim }, { "hidden_dim", &c->dense_inter },
		{ "kv_lora_rank", &c->kv_lora }, { "qk_nope_head_dim", &c->qk_nope },
		{ "qk_rope_head_dim", &c->qk_rope }, { "v_head_dim", &c->v_dim }
	};
	bool ok = SpJsonU32Fields(&doc, root, rf, sizeof(rf) / sizeof(rf[0]));
	ok = SpR1JsonF32(&doc, root, "norm_eps", &c->norm_eps) && ok;
	ok = SpR1JsonF32(&doc, root, "softmax_tanh_gating", &c->softcap) && ok;
	ok = SpR1JsonF32(&doc, root, "rope_theta", &c->rope_theta) && ok;
	ok = MistralParseSubJson(&doc, root, c) && ok;
	SparkJsonDocumentDestroy(&doc);
	return ok && MistralValidCfg(c);
}

static bool MistralEmitInvFreq(SpRankWriter *w, const SpCheckpoint *ckpt, const MistralCfg *c)
{
	uint32_t half = c->qk_rope / 2u;
	const SpTensorMeta *tm = 0;
	float inv_buf[64];
	uint32_t sh[1] = { half };
	if (!SpComputeYarnInvFreq(c->qk_rope, (double)c->rope_theta, SPARK_MISTRAL4_MODEL_YARN_ORIG,
			SPARK_MISTRAL4_MODEL_YARN_FACTOR, SPARK_MISTRAL4_MODEL_YARN_BETA,
			SPARK_MISTRAL4_MODEL_YARN_ALPHA, false, inv_buf))
		return false;
	const uint8_t *raw = SpNeedFloatRaw(ckpt, "lerope.alpha", (uint64_t)half, &tm);
	if (!raw)
		return false;
	for (uint32_t p = 0u; p < half; ++p) {
		inv_buf[p] = (float)((double)inv_buf[p] * exp((double)SpLoadElementF32(raw, tm->dtype, p)));
		if (!isfinite(inv_buf[p]))
			return false;
	}
	return SpWriterAppendEntry(
		w, "lerope_inv_freq", "f32", sh, 1u, inv_buf, (size_t)half * sizeof(float), false, 0.0f);
}

static bool MistralCopyBlock(
	const SpCheckpoint *ckpt, const char *src_pfx, const MistralBlockBox *b, uint8_t *w_dst, float *s_dst)
{
	uint32_t blk = SP_FP8_E4M3_GROUP;
	bool aligned = (b->tot_r % blk) == 0u && (b->tot_c % blk) == 0u && (b->c0 % blk) == 0u && (b->nc % blk) == 0u;
	if (!aligned || b->r0 > b->tot_r || b->nr > b->tot_r - b->r0)
		return false;
	if (b->c0 > b->tot_c || b->nc > b->tot_c - b->c0)
		return false;
	char wn[SP_NAME_CAP];
	char sn[SP_NAME_CAP];
	snprintf(wn, sizeof(wn), "%s.weight", src_pfx);
	snprintf(sn, sizeof(sn), "%s.weight_scale", src_pfx);
	const SpTensorMeta *tw = SpNeedTensor(ckpt, wn);
	const SpTensorMeta *ts = SpNeedTensor(ckpt, sn);
	uint32_t sc_tot_c = b->tot_c / blk;
	uint32_t sc_nc = b->nc / blk;
	uint32_t sc_c0 = b->c0 / blk;
	const uint8_t *wr = (tw && tw->dtype == SP_DTYPE_F8_E4M3) ? SpRawBytes(ckpt, tw, (uint64_t)b->tot_r * b->tot_c) : 0;
	const uint8_t *sr = SpTensorTypedRaw(ckpt, ts, (uint64_t)(b->tot_r / blk) * sc_tot_c, false);
	if (!wr || !sr)
		return false;
	for (uint32_t r = 0u; r < b->nr; ++r) {
		uint32_t gr = b->r0 + r;
		memcpy(w_dst + (size_t)r * b->nc, wr + (size_t)gr * b->tot_c + b->c0, (size_t)b->nc);
		for (uint32_t cb = 0u; cb < sc_nc; ++cb)
			s_dst[(size_t)r * sc_nc + cb] = SpLoadElementF32(sr, ts->dtype, (size_t)(gr / blk) * sc_tot_c + sc_c0 + cb);
	}
	return true;
}

static bool MistralEmitFp8Out(
	const MistralRankCtx *ctx, const char *dst, uint32_t rows, uint32_t cols)
{
	uint32_t sc_c = cols / SP_FP8_E4M3_GROUP;
	char dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES + 8u];
	uint32_t sh_w[2] = { rows, cols };
	uint32_t sh_s[2] = { rows, sc_c };
	snprintf(dsc, sizeof(dsc), "%s.scale", dst);
	return SpWriterAppendEntry(ctx->w, dst, "fp8_e4m3", sh_w, 2u, ctx->w_buf, (size_t)rows * cols, false, 0.0f) &&
		SpWriterAppendEntry(ctx->w, dsc, "f32", sh_s, 2u, ctx->s_buf, (size_t)rows * sc_c * sizeof(float), false, 0.0f);
}

static bool MistralEmitBlockSlice(
	const MistralRankCtx *ctx, const char *src_pfx, const char *dst, const MistralBlockBox *b)
{
	uint32_t sc_nc = b->nc / SP_FP8_E4M3_GROUP;
	if ((size_t)b->nr * b->nc > ctx->w_cap || (size_t)b->nr * sc_nc * sizeof(float) > ctx->s_cap)
		return false;
	if (!MistralCopyBlock(ctx->ckpt, src_pfx, b, ctx->w_buf, (float *)(void *)ctx->s_buf))
		return false;
	return MistralEmitFp8Out(ctx, dst, b->nr, b->nc);
}

static bool MistralEmitGateUp(
	const MistralRankCtx *ctx, uint32_t l, const char *grp, const char *dst, uint32_t tot_r)
{
	uint32_t nr = tot_r / ctx->tp;
	uint32_t cols = ctx->c->hidden;
	uint32_t sc_c = cols / SP_FP8_E4M3_GROUP;
	if ((size_t)2u * nr * cols > ctx->w_cap || (size_t)2u * nr * sc_c * sizeof(float) > ctx->s_cap)
		return false;
	char w1[SP_NAME_CAP];
	char w3[SP_NAME_CAP];
	snprintf(w1, sizeof(w1), "layers.%u.%s.w1", l, grp);
	snprintf(w3, sizeof(w3), "layers.%u.%s.w3", l, grp);
	MistralBlockBox b = { tot_r, cols, ctx->rank * nr, nr, 0u, cols };
	float *sb = (float *)(void *)ctx->s_buf;
	if (!MistralCopyBlock(ctx->ckpt, w1, &b, ctx->w_buf, sb) ||
			!MistralCopyBlock(ctx->ckpt, w3, &b, ctx->w_buf + (size_t)nr * cols, sb + (size_t)nr * sc_c))
		return false;
	return MistralEmitFp8Out(ctx, dst, 2u * nr, cols);
}

static bool MistralCopyOneExpert(
	const MistralRankCtx *ctx, const MistralExpertSpec *sp, uint32_t ge, uint32_t slot, uint64_t one_wb)
{
	uint32_t sc_grp = ctx->is_nvfp4 ? SP_NVFP4_GROUP : SP_MX_GROUP;
	uint64_t one_sb = (uint64_t)sp->out_dim * (sp->in_dim / sc_grp);
	uint64_t gs_b = ctx->is_nvfp4 ? (uint64_t)(ctx->c->experts / ctx->tp) * sizeof(float) : 0u;
	char sn[SP_NAME_CAP];
	snprintf(sn, sizeof(sn), "layers.%u.experts.%u.%s.weight", sp->layer, ge, sp->part);
	const SpTensorMeta *tw = SpNeedTensor(ctx->ckpt, sn);
	snprintf(sn, sizeof(sn), "layers.%u.experts.%u.%s.weight_scale", sp->layer, ge, sp->part);
	const SpTensorMeta *ts = SpNeedTensor(ctx->ckpt, sn);
	const uint8_t *rw = (tw && tw->dtype == SP_DTYPE_U8) ? SpRawBytes(ctx->ckpt, tw, one_wb) : 0;
	bool s_ok = ctx->is_nvfp4 ? SpIsByteScaleTensor(ts) : (ts && ts->dtype == SP_DTYPE_U8);
	const uint8_t *rs = s_ok ? SpRawBytes(ctx->ckpt, ts, one_sb) : 0;
	if (!rw || !rs)
		return false;
	memcpy(ctx->w_buf + (uint64_t)slot * one_wb, rw, (size_t)one_wb);
	memcpy(ctx->s_buf + gs_b + (uint64_t)slot * one_sb, rs, (size_t)one_sb);
	if (!ctx->is_nvfp4)
		return true;
	float gv = 0.0f;
	snprintf(sn, sizeof(sn), "layers.%u.experts.%u.%s.weight_scale_2", sp->layer, ge, sp->part);
	if (!SpLoadScalarF32(ctx->ckpt, SpNeedTensor(ctx->ckpt, sn), &gv))
		return false;
	memcpy(ctx->s_buf + (uint64_t)slot * sizeof(float), &gv, sizeof(float));
	return true;
}

static bool MistralEmitExpertsOne(const MistralRankCtx *ctx, const MistralExpertSpec *sp)
{
	uint32_t local_e = ctx->c->experts / ctx->tp;
	uint32_t exp0 = ctx->rank * local_e;
	uint32_t sc_grp = ctx->is_nvfp4 ? SP_NVFP4_GROUP : SP_MX_GROUP;
	if ((sp->in_dim % sc_grp) != 0u)
		return false;
	uint64_t one_wb = (uint64_t)sp->out_dim * (sp->in_dim / 2u);
	uint64_t one_sb = (uint64_t)sp->out_dim * (sp->in_dim / sc_grp);
	uint64_t tot_wb = (uint64_t)local_e * one_wb;
	uint64_t tot_sb = (ctx->is_nvfp4 ? (uint64_t)local_e * sizeof(float) : 0u) + (uint64_t)local_e * one_sb;
	if (tot_wb > ctx->w_cap || tot_sb > ctx->s_cap)
		return false;
	for (uint32_t e = 0u; e < local_e; ++e) {
		if (!MistralCopyOneExpert(ctx, sp, exp0 + e, e, one_wb))
			return false;
	}
	char dsc[SPARK_NAMED_PACK_MAX_NAME_BYTES + 8u];
	uint32_t sh_w[3] = { local_e, sp->out_dim, sp->in_dim / 2u };
	uint32_t sh_smx[3] = { local_e, sp->out_dim, sp->in_dim / sc_grp };
	uint32_t sh_snv[1] = { (uint32_t)tot_sb };
	snprintf(dsc, sizeof(dsc), "%s.scale", sp->dst);
	return SpWriterAppendEntry(ctx->w, sp->dst, ctx->is_nvfp4 ? "nvfp4_e2m1" : "mxfp4_e2m1",
			sh_w, 3u, ctx->w_buf, (size_t)tot_wb, false, 0.0f) &&
		SpWriterAppendEntry(ctx->w, dsc, ctx->is_nvfp4 ? "ue4m3_f32_global" : "e8m0",
			ctx->is_nvfp4 ? sh_snv : sh_smx, ctx->is_nvfp4 ? 1u : 3u, ctx->s_buf, (size_t)tot_sb, false, 0.0f);
}

static bool MistralEmitRowBatch(
	SpRankWriter *w, const SpCheckpoint *ckpt, const char *src_pfx,
	const MistralRowEntry *items, size_t count)
{
	char s[SP_NAME_CAP];
	char d[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	for (size_t i = 0u; i < count; ++i) {
		const MistralRowEntry *it = &items[i];
		const char *sp = src_pfx ? src_pfx : "";
		snprintf(s, sizeof(s), "%s%s", sp, it->src);
		const char *dp = (src_pfx && strncmp(src_pfx, "mtp_dspark.backbone.", sizeof("mtp_dspark.backbone.") - 1u) == 0)
			? src_pfx + (sizeof("mtp_dspark.backbone.") - 1u) : (src_pfx ? src_pfx : "");
		snprintf(d, sizeof(d), "%s%s", dp, it->dst);
		bool ok = false;
		if (it->kind == 0u)
			ok = SpR1EmitBf16Rows(w, ckpt, s, d, it->rows, 1u, 0u, it->rows, true);
		else if (it->kind == 1u)
			ok = SpInk2EmitBf16RowSlice(w, ckpt, s, d, it->rows, it->cols, 0u, it->rows);
		else
			ok = SpR1EmitF32(w, ckpt, s, d, it->rows, it->off, it->cols, 0u);
		if (!ok)
			return false;
	}
	return true;
}

static bool MistralEmitIndexer(const MistralRankCtx *ctx, uint32_t l)
{
	const MistralCfg *c = ctx->c;
	uint32_t h = c->hidden;
	uint32_t iq = c->idx_heads * c->idx_dim;
	char pfx[64];
	char s1[SP_NAME_CAP];
	char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(pfx, sizeof(pfx), "layers.%u.", l);
	const MistralRowEntry pre[2] = {
		{ "attention.indexer.q_input_norm.weight", "index_q_in_norm", h, 1u, 0u, 0u },
		{ "attention.indexer.q_input_norm.bias", "index_q_in_bias", h, 1u, 0u, 0u }
	};
	const MistralRowEntry post[6] = {
		{ "attention.indexer.wk.weight", "index_k", c->idx_dim, h, 0u, 1u },
		{ "attention.indexer.k_norm.weight", "index_k_norm", c->idx_dim, c->idx_dim, 0u, 2u },
		{ "attention.indexer.k_norm.bias", "index_k_bias", c->idx_dim, c->idx_dim, 0u, 2u },
		{ "attention.indexer.weights_proj.weight", "index_weights", c->idx_heads, h, 0u, 1u },
		{ "attention.indexer.ssmax_scaling.s", "index_ssmax_s", c->idx_heads, c->idx_heads, 0u, 2u },
		{ "attention.indexer.ssmax_scaling.b", "index_ssmax_b", c->idx_heads, c->idx_heads, 0u, 2u }
	};
	MistralBlockBox bq = { iq, h, 0u, iq, 0u, h };
	snprintf(s1, sizeof(s1), "layers.%u.attention.indexer.wq_b", l);
	snprintf(d1, sizeof(d1), "layers.%u.index_q", l);
	return MistralEmitRowBatch(ctx->w, ctx->ckpt, pfx, pre, 2u) &&
		MistralEmitBlockSlice(ctx, s1, d1, &bq) &&
		MistralEmitRowBatch(ctx->w, ctx->ckpt, pfx, post, 6u);
}

static bool MistralEmitAttnTail(const MistralRankCtx *ctx, uint32_t l, uint32_t qk_nope)
{
	const MistralCfg *c = ctx->c;
	uint32_t lh = c->heads / ctx->tp;
	uint32_t h0 = ctx->rank * lh;
	char s1[SP_NAME_CAP];
	char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	char d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(s1, sizeof(s1), "layers.%u.attention.wkv_b.weight", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_uk", l);
	snprintf(d2, sizeof(d2), "layers.%u.attn_uv", l);
	if (!SpEmitMlaKvB(ctx->w, ctx->ckpt, s1, 0, d1, d2, c->heads, h0, lh, qk_nope, c->v_dim, c->kv_lora))
		return false;
	MistralBlockBox bo = { c->hidden, c->heads * c->v_dim, 0u, c->hidden, h0 * c->v_dim, lh * c->v_dim };
	snprintf(s1, sizeof(s1), "layers.%u.attention.wo", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_out", l);
	return MistralEmitBlockSlice(ctx, s1, d1, &bo);
}

static bool MistralEmitLayerAttn(const MistralRankCtx *ctx, uint32_t l)
{
	const MistralCfg *c = ctx->c;
	uint32_t h = c->hidden;
	uint32_t lh = c->heads / ctx->tp;
	uint32_t h0 = ctx->rank * lh;
	uint32_t q_loc = lh * c->head_dim;
	uint32_t is_nope = SparkMistral4IsNope(l);
	uint32_t qk_nope = is_nope ? (c->qk_nope + c->qk_rope) : c->qk_nope;
	uint32_t kv_in = is_nope ? c->kv_lora : (c->kv_lora + c->qk_rope);
	char pfx[64];
	char s1[SP_NAME_CAP];
	char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(pfx, sizeof(pfx), "layers.%u.", l);
	const MistralRowEntry norms[2] = {
		{ "attention_norm.weight", "input_norm", h, 1u, 0u, 0u },
		{ "ffn_norm.weight", "post_norm", h, 1u, 0u, 0u }
	};
	const MistralRowEntry ssmax[2] = {
		{ "attention.ssmax_scaling.s", "attn_ssmax_s", c->heads, lh, h0, 2u },
		{ "attention.ssmax_scaling.b", "attn_ssmax_b", c->heads, lh, h0, 2u }
	};
	const MistralRowEntry kva[2] = {
		{ "attention.wkv_a_with_mqa.weight", "attn_kv_a", kv_in, h, 0u, 1u },
		{ "attention.kv_a_norm.weight", "attn_kv_norm", c->kv_lora, 1u, 0u, 0u }
	};
	MistralBlockBox bq = { c->heads * c->head_dim, h, ctx->rank * q_loc, q_loc, 0u, h };
	snprintf(s1, sizeof(s1), "layers.%u.attention.wq", l);
	snprintf(d1, sizeof(d1), "layers.%u.attn_q", l);
	if (!MistralEmitRowBatch(ctx->w, ctx->ckpt, pfx, norms, 2u) ||
			!MistralEmitBlockSlice(ctx, s1, d1, &bq) ||
			!MistralEmitRowBatch(ctx->w, ctx->ckpt, pfx, ssmax, 2u))
		return false;
	if (!SparkMistral4IsKvShared(l) && !MistralEmitRowBatch(ctx->w, ctx->ckpt, pfx, kva, 2u))
		return false;
	return MistralEmitAttnTail(ctx, l, qk_nope);
}

static bool MistralEmitLayerFfn(const MistralRankCtx *ctx, uint32_t l)
{
	const MistralCfg *c = ctx->c;
	uint32_t h = c->hidden;
	char s1[SP_NAME_CAP];
	char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	if (l == 0u) {
		uint32_t dr = c->dense_inter / ctx->tp;
		snprintf(d1, sizeof(d1), "layers.%u.ffn_gate_up", l);
		MistralBlockBox bd = { h, c->dense_inter, 0u, h, ctx->rank * dr, dr };
		snprintf(s1, sizeof(s1), "layers.%u.feed_forward.w2", l);
		char d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
		snprintf(d2, sizeof(d2), "layers.%u.ffn_down", l);
		return MistralEmitGateUp(ctx, l, "feed_forward", d1, c->dense_inter) &&
			MistralEmitBlockSlice(ctx, s1, d2, &bd);
	}
	uint32_t sr = c->shared_inter / ctx->tp;
	snprintf(s1, sizeof(s1), "layers.%u.gate.weight", l);
	snprintf(d1, sizeof(d1), "layers.%u.router", l);
	if (!SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, s1, d1, c->experts, h, 0u, c->experts))
		return false;
	snprintf(d1, sizeof(d1), "layers.%u.shared_gate_up", l);
	if (!MistralEmitGateUp(ctx, l, "shared_experts", d1, c->shared_inter))
		return false;
	MistralBlockBox bs = { h, c->shared_inter, 0u, h, ctx->rank * sr, sr };
	snprintf(s1, sizeof(s1), "layers.%u.shared_experts.w2", l);
	snprintf(d1, sizeof(d1), "layers.%u.shared_down", l);
	if (!MistralEmitBlockSlice(ctx, s1, d1, &bs))
		return false;
	static const char *const parts[3] = { "w1", "w3", "w2" };
	for (uint32_t i = 0u; i < 3u; ++i) {
		snprintf(d1, sizeof(d1), "layers.%u.moe_%s", l, parts[i]);
		MistralExpertSpec sp = {
			l, parts[i], d1, i < 2u ? c->moe_inter : h, i < 2u ? h : c->moe_inter
		};
		if (!MistralEmitExpertsOne(ctx, &sp))
			return false;
	}
	return true;
}

static bool MistralEmitLayer(const MistralRankCtx *ctx, uint32_t l)
{
	if (!MistralEmitLayerAttn(ctx, l))
		return false;
	if (SparkMistral4HasFullIndexer(l) && !MistralEmitIndexer(ctx, l))
		return false;
	return MistralEmitLayerFfn(ctx, l);
}

static void MistralFormatRankJson(const MistralRankCtx *ctx, char *cfg, size_t cap)
{
	const MistralCfg *c = ctx->c;
	uint32_t uniq_kv = 0u;
	uint32_t idx_l = 0u;
	for (uint32_t l = 0u; l < c->layers; ++l) {
		uniq_kv += SparkMistral4IsKvShared(l) == 0u ? 1u : 0u;
		idx_l += SparkMistral4HasFullIndexer(l) != 0u ? 1u : 0u;
	}
	uint32_t lv = c->vocab / ctx->tp;
	uint32_t le = c->experts / ctx->tp;
	snprintf(cfg, cap,
		"\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"unique_kv_layers\":%u,\"index_layers\":%u,"
		"\"vocab_rows\":%u,\"dense_rows\":%u,\"shared_rows\":%u,\"experts\":%u,\"local_experts\":%u,"
		"\"expert_first\":%u,\"top_k\":%u,\"moe_intermediate\":%u,\"expert_codec\":\"%s\"",
		ctx->tp, ctx->rank, c->hidden, c->layers, uniq_kv, idx_l, lv,
		c->dense_inter / ctx->tp, c->shared_inter / ctx->tp,
		c->experts, le, ctx->rank * le, c->top_k, c->moe_inter, ctx->is_nvfp4 ? "nvfp4" : "mxfp4");
}

static bool MistralPackRank(MistralPackCtx *pctx, uint32_t rank)
{
	const MistralCfg *c = &pctx->cfg;
	const char *ctag = pctx->is_nvfp4 ? "nvfp4" : "mxfp4";
	SpRankWriter w = {0};
	char cfg[1024];
	uint32_t lv = c->vocab / pctx->cli.tp;
	w.rank = rank;
	snprintf(w.final_path, sizeof(w.final_path), "%s/%s.%s.tp%u.rank%02u.pack",
		pctx->cli.out_dir, pctx->cli.pack_name, ctag, pctx->cli.tp, rank);
	snprintf(w.payload_path, sizeof(w.payload_path), "%s.payload", w.final_path);
	w.payload_fp = fopen(w.payload_path, "wb");
	if (!w.payload_fp)
		return false;
	MistralRankCtx ctx = {
		&w, &pctx->ckpt, c, pctx->w_buf, pctx->s_buf, pctx->w_cap, pctx->s_cap,
		pctx->cli.tp, rank, pctx->is_nvfp4
	};
	bool ok = SpInk2EmitBf16RowSlice(&w, &pctx->ckpt, "tok_embeddings.weight", "embed",
		c->vocab, c->hidden, rank * lv, lv);
	ok = ok && SpInk2EmitBf16RowSlice(&w, &pctx->ckpt, "output.weight", "head",
		c->vocab, c->hidden, rank * lv, lv);
	ok = ok && SpR1EmitF32(&w, &pctx->ckpt, "norm.weight", "head_norm", c->hidden, 0u, c->hidden, 0u);
	ok = ok && MistralEmitInvFreq(&w, &pctx->ckpt, c);
	for (uint32_t l = 0u; ok && l < c->layers; ++l)
		ok = MistralEmitLayer(&ctx, l);
	MistralFormatRankJson(&ctx, cfg, sizeof(cfg));
	if (ok)
		ok = SpWriterFinalizeJson(&w, cfg, ctag);
	if (ok)
		printf("WROTE %s tensors=%zu codec=%s\n", w.final_path, w.entry_count, ctag);
	else
		SpWriterCleanupPayload(&w);
	sp_writer_destroy(&w);
	return ok;
}

static bool MistralValidTpGeom(const MistralCfg *c, uint32_t tp)
{
	if ((c->vocab % tp) != 0u || (c->experts % tp) != 0u || (c->heads % tp) != 0u)
		return false;
	if ((c->dense_inter % tp) != 0u || (c->shared_inter % tp) != 0u)
		return false;
	if ((((c->heads * c->head_dim) / tp) % SP_FP8_E4M3_GROUP) != 0u ||
			(((c->heads * c->v_dim) / tp) % SP_FP8_E4M3_GROUP) != 0u)
		return false;
	return ((c->dense_inter / tp) % SP_FP8_E4M3_GROUP) == 0u &&
		((c->shared_inter / tp) % SP_FP8_E4M3_GROUP) == 0u;
}

static void MistralCalcScratch(const MistralCfg *c, uint32_t tp, bool is_nvfp4, size_t *w_cap, size_t *s_cap)
{
	size_t h = c->hidden;
	size_t fp8_max = (size_t)((c->heads * c->head_dim) / tp) * h;
	size_t cand[4] = {
		h * ((c->heads * c->v_dim) / tp), (size_t)(c->idx_heads * c->idx_dim) * h,
		2u * (size_t)(c->dense_inter / tp) * h, 2u * (size_t)(c->shared_inter / tp) * h
	};
	for (uint32_t i = 0u; i < 4u; ++i) {
		if (cand[i] > fp8_max)
			fp8_max = cand[i];
	}
	size_t fp8_sc = (fp8_max / SP_FP8_E4M3_GROUP) * sizeof(float);
	size_t le = c->experts / tp;
	size_t exp_w = le * ((size_t)c->moe_inter * h / 2u);
	size_t sc_grp = is_nvfp4 ? SP_NVFP4_GROUP : SP_MX_GROUP;
	size_t exp_s = (is_nvfp4 ? le * sizeof(float) : 0u) + le * ((size_t)c->moe_inter * h / sc_grp);
	*w_cap = ((exp_w > fp8_max ? exp_w : fp8_max) + 63u) & ~(size_t)63u;
	*s_cap = ((exp_s > fp8_sc ? exp_s : fp8_sc) + 63u) & ~(size_t)63u;
}

static void mistral_ctx_destroy(MistralPackCtx *pctx)
{
	free(pctx->w_buf);
	pctx->w_buf = 0;
	pctx->s_buf = 0;
	pctx->w_cap = 0u;
	pctx->s_cap = 0u;
	SpCheckpointDestroy(&pctx->ckpt);
}

static bool mistral_ctx_init(MistralPackCtx *pctx)
{
	if (!MistralParseParams(pctx->cli.source_dir, &pctx->cfg))
		return false;
	if (!MistralValidTpGeom(&pctx->cfg, pctx->cli.tp)) {
		fprintf(stderr, "sparkpipe_pack pack-mistral4: invalid tp=%u rank=%d for geometry\n",
			pctx->cli.tp, pctx->cli.rank);
		return false;
	}
	if (!SpCheckpointLoad(pctx->cli.source_dir, &pctx->ckpt))
		return false;
	if (pctx->cfg.layers > 1u)
		pctx->is_nvfp4 = SpFindTensor(&pctx->ckpt, "layers.1.experts.0.w1.weight_scale_2") != 0;
	if ((pctx->is_nvfp4 && (pctx->cfg.moe_inter % SP_NVFP4_GROUP) != 0u) || !SpMakeDirs(pctx->cli.out_dir)) {
		mistral_ctx_destroy(pctx);
		return false;
	}
	MistralCalcScratch(&pctx->cfg, pctx->cli.tp, pctx->is_nvfp4, &pctx->w_cap, &pctx->s_cap);
	uint8_t *slab = (uint8_t *)malloc(pctx->w_cap + pctx->s_cap);
	if (!slab) {
		mistral_ctx_destroy(pctx);
		return false;
	}
	pctx->w_buf = slab;
	pctx->s_buf = slab + pctx->w_cap;
	return true;
}

static int32_t SpCmdPackMistral4(int32_t argc, char **argv)
{
	MistralPackCtx pctx = {0};
	if (!sp_pack_parse_cli(argc, argv, "pack-mistral4", "mistral4_1t", &pctx.cli) || !pctx.cli.pack_name)
		return 2;
	if (!mistral_ctx_init(&pctx))
		return 1;
	uint32_t r_beg = pctx.cli.rank >= 0 ? (uint32_t)pctx.cli.rank : 0u;
	uint32_t r_end = pctx.cli.rank >= 0 ? (uint32_t)pctx.cli.rank + 1u : pctx.cli.tp;
	bool ok = true;
	for (uint32_t r = r_beg; ok && r < r_end; ++r)
		ok = MistralPackRank(&pctx, r);
	mistral_ctx_destroy(&pctx);
	return ok ? 0 : 1;
}

static bool MistralEmitDsparkHead(SpRankWriter *w, const SpCheckpoint *ckpt, const MistralCfg *c)
{
	uint32_t h = c->hidden;
	uint32_t m = c->mtp_markov;
	const MistralRowEntry pre[4] = {
		{ "tok_embeddings.weight", "target.embed", c->vocab, h, 0u, 1u },
		{ "output.weight", "target.head", c->vocab, h, 0u, 1u },
		{ "mtp_dspark.backbone.target_projection.weight", "backbone.target_projection.weight",
			h, c->mtp_taps * h, 0u, 1u },
		{ "mtp_dspark.backbone.target_norm.weight", "backbone.target_norm.weight", h, 1u, 0u, 0u }
	};
	const MistralRowEntry post[5] = {
		{ "mtp_dspark.backbone.final_norm.weight", "backbone.final_norm.weight", h, 1u, 0u, 0u },
		{ "mtp_dspark.autoregressive_head.embedding.weight", "head.embedding.weight", c->vocab, m, 0u, 1u },
		{ "mtp_dspark.autoregressive_head.joint_proj.weight", "head.joint_proj.weight",
			3u * m, 2u * m + h, 0u, 1u },
		{ "mtp_dspark.autoregressive_head.joint_proj.bias", "head.joint_proj.bias", 3u * m, 1u, 0u, 0u },
		{ "mtp_dspark.autoregressive_head.output.weight", "head.output.weight", c->vocab, m, 0u, 1u }
	};
	if (!MistralEmitInvFreq(w, ckpt, c) || !MistralEmitRowBatch(w, ckpt, 0, pre, 4u))
		return false;
	if (c->mtp_depth > 1u && !SpInk2EmitBf16RowSlice(w, ckpt, "mtp_dspark.backbone.mask_embedding",
			"backbone.mask_embedding", c->mtp_depth - 1u, h, 0u, c->mtp_depth - 1u))
		return false;
	return MistralEmitRowBatch(w, ckpt, 0, post, 5u);
}

static bool MistralEmitDsparkLayer(SpRankWriter *w, const SpCheckpoint *ckpt, const MistralCfg *c, uint32_t l)
{
	uint32_t h = c->hidden;
	uint32_t qw = c->heads * c->head_dim;
	char pfx[96];
	char sn[SP_NAME_CAP];
	char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	char d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(pfx, sizeof(pfx), "mtp_dspark.backbone.layers.%u.", l);
	const MistralRowEntry pre[5] = {
		{ "attention_norm.weight", "attention_norm.weight", h, 1u, 0u, 0u },
		{ "ffn_norm.weight", "ffn_norm.weight", h, 1u, 0u, 0u },
		{ "attention.wq.weight", "attention.wq.weight", qw, h, 0u, 1u },
		{ "attention.wkv_a_with_mqa.weight", "attention.wkv_a.weight", c->kv_lora + c->qk_rope, h, 0u, 1u },
		{ "attention.kv_a_norm.weight", "attention.kv_a_norm.weight", c->kv_lora, 1u, 0u, 0u }
	};
	const MistralRowEntry post[4] = {
		{ "attention.wo.weight", "attention.wo.weight", h, qw, 0u, 1u },
		{ "feed_forward.w1.weight", "feed_forward.w1.weight", c->dense_inter, h, 0u, 1u },
		{ "feed_forward.w2.weight", "feed_forward.w2.weight", h, c->dense_inter, 0u, 1u },
		{ "feed_forward.w3.weight", "feed_forward.w3.weight", c->dense_inter, h, 0u, 1u }
	};
	snprintf(sn, sizeof(sn), "%sattention.wkv_b.weight", pfx);
	snprintf(d1, sizeof(d1), "layers.%u.attention.uk.weight", l);
	snprintf(d2, sizeof(d2), "layers.%u.attention.uv.weight", l);
	return MistralEmitRowBatch(w, ckpt, pfx, pre, 5u) &&
		SpEmitMlaKvB(w, ckpt, sn, 0, d1, d2, c->heads, 0u, c->heads, c->qk_nope, c->v_dim, c->kv_lora) &&
		MistralEmitRowBatch(w, ckpt, pfx, post, 4u);
}

static bool MistralOpenDsparkOut(SpRankWriter *w, const char *out_arg)
{
	struct stat st;
	int32_t nf = (stat(out_arg, &st) == 0 && S_ISDIR(st.st_mode))
		? (int32_t)snprintf(w->final_path, sizeof(w->final_path), "%s/mistral4_dspark.bf16.tp1.rank0.sp", out_arg)
		: (int32_t)snprintf(w->final_path, sizeof(w->final_path), "%s", out_arg);
	int32_t np = (int32_t)snprintf(w->payload_path, sizeof(w->payload_path), "%s.payload", w->final_path);
	if (nf <= 0 || (size_t)nf >= sizeof(w->final_path) || np <= 0 || (size_t)np >= sizeof(w->payload_path))
		return false;
	w->payload_fp = fopen(w->payload_path, "wb");
	return w->payload_fp != 0;
}

static int32_t SpPackMistralDspark(int32_t argc, char **argv)
{
	const char *source_dir = 0;
	const char *out_arg = 0;
	for (int32_t i = 0; i < argc; i += 2) {
		if (i + 1 < argc && !strcmp(argv[i], "--source"))
			source_dir = argv[i + 1];
		else if (i + 1 < argc && !strcmp(argv[i], "--out"))
			out_arg = argv[i + 1];
		else {
			fprintf(stderr, "sparkpipe_pack pack-mistral4-dspark: unexpected argument %s\n", argv[i]);
			return 2;
		}
	}
	if (!source_dir || !out_arg) {
		fprintf(stderr, "usage: sparkpipe_pack pack-mistral4-dspark --source <dir> --out <pack_path>\n");
		return 2;
	}
	MistralCfg c;
	SpCheckpoint ckpt = {0};
	SpRankWriter w = {0};
	if (!MistralParseParams(source_dir, &c) || !SpCheckpointLoad(source_dir, &ckpt) ||
			!MistralOpenDsparkOut(&w, out_arg)) {
		SpCheckpointDestroy(&ckpt);
		return 1;
	}
	bool ok = MistralEmitDsparkHead(&w, &ckpt, &c);
	for (uint32_t l = 0u; ok && l < c.mtp_layers; ++l)
		ok = MistralEmitDsparkLayer(&w, &ckpt, &c, l);
	char cfg[1024];
	snprintf(cfg, sizeof(cfg),
		"{\"checkpoint_config\":{\"dim\":%u,\"vocab_size\":%u,\"n_heads\":%u,\"head_dim\":%u,\"kv_lora_rank\":%u,"
		"\"qk_nope_head_dim\":%u,\"qk_rope_head_dim\":%u,\"v_head_dim\":%u,\"hidden_dim\":%u,\"n_layers\":%u,"
		"\"depth\":%u,\"window\":%u,\"markov_rank\":%u,\"taps\":%u,\"norm_eps\":%.8g,\"softcap\":%.6g}}",
		c.hidden, c.vocab, c.heads, c.head_dim, c.kv_lora, c.qk_nope, c.qk_rope, c.v_dim, c.dense_inter,
		c.mtp_layers, c.mtp_depth, c.mtp_window, c.mtp_markov, c.mtp_taps, (double)c.norm_eps, (double)c.softcap);
	bool done = sp_writer_close_sp(&w, ok, cfg, SP_CODEC_BF16, 0);
	if (done)
		printf("WROTE %s tensors=%zu\n", w.final_path, w.entry_count);
	SpCheckpointDestroy(&ckpt);
	return done ? 0 : 1;
}

#define SpCmdPackMistral4Dspark SpPackMistralDspark
