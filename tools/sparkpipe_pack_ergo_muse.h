#pragma once

#include "sparkpipe_pack_slice.h"

typedef struct SpErgoShardReq {
	SpRankWriter *writers;
	uint32_t tp;
	const char *out_name;
	const uint8_t *raw;
	uint32_t rows;
	uint32_t cols;
	SpShardMode mode;
	bool transpose;
} SpErgoShardReq;

static bool SpErgoRowShard(const SpErgoShardReq *q)
{
	if (q->raw == 0 || q->rows == 0u || q->cols == 0u || (q->rows % q->tp) != 0u)
		return false;
	const uint32_t sr = q->rows / q->tp, sh[2] = { sr, q->cols };
	const size_t el = (size_t)sr * q->cols;
	uint16_t *buf = (uint16_t *)sp_pack_arena_take(&g_sp_core_ar, el * 2u, false);
	bool ok = buf != 0;
	for (uint32_t r = 0u; ok && r < q->tp; ++r) {
		if (q->writers[r].skip)
			continue;
		for (size_t k = 0u; k < el; ++k)
			buf[k] = SpToBf(SpLoadElementF32(q->raw, SP_DTYPE_F32, (size_t)r * el + k));
		ok = SpWriterAppendEntry(&q->writers[r], q->out_name, "bf16", sh, 2u, buf, el * 2u, false, 0.0f);
	}
	sp_pack_arena_put(&g_sp_core_ar, buf);
	return ok;
}

static void SpErgoFillTile(const uint8_t *raw, uint32_t cols,
	const uint32_t box[4], bool tr, uint16_t *dst)
{
	const uint32_t r0 = box[0], nr = box[1], c0 = box[2], nc = box[3];
	for (uint32_t i = 0u; i < nr; ++i)
		for (uint32_t j = 0u; j < nc; ++j) {
			const size_t si = tr ? ((size_t)(c0 + j) * cols + r0 + i) : ((size_t)(r0 + i) * cols + c0 + j);
			memcpy(&dst[(size_t)i * nc + j], raw + si * sizeof(uint16_t), sizeof(uint16_t));
		}
}

static bool SpErgoShard(const SpErgoShardReq *q)
{
	if (q->raw == 0 || q->rows == 0u || q->cols == 0u)
		return false;
	const uint32_t out_r = q->transpose ? q->cols : q->rows, out_c = q->transpose ? q->rows : q->cols;
	if ((q->mode == SP_SHARD_ROW && (out_r % q->tp) != 0u) ||
		(q->mode == SP_SHARD_COL && (out_c % q->tp) != 0u))
		return false;
	const uint32_t nr = q->mode == SP_SHARD_ROW ? out_r / q->tp : out_r;
	const uint32_t nc = q->mode == SP_SHARD_COL ? out_c / q->tp : out_c;
	const uint32_t sh[2] = { nr, nc };
	const size_t el = (size_t)nr * nc;
	uint16_t *buf = (uint16_t *)sp_pack_arena_take(&g_sp_core_ar, el * 2u, false);
	bool ok = buf != 0;
	for (uint32_t r = 0u; ok && r < q->tp; ++r) {
		const uint32_t box[4] = { r * (nr & (0u - (uint32_t)(q->mode == SP_SHARD_ROW))), nr,
			r * (nc & (0u - (uint32_t)(q->mode == SP_SHARD_COL))), nc };
		if (!q->writers[r].skip)
			SpErgoFillTile(q->raw, q->cols, box, q->transpose, buf);
		ok = SpWriterAppendEntry(&q->writers[r], q->out_name, "bf16", sh, 2u, buf, el * 2u, false, 0.0f);
	}
	sp_pack_arena_put(&g_sp_core_ar, buf);
	return ok;
}

typedef struct SpErgoAxisReq {
	SpRankWriter *writers;
	uint32_t tp;
	const char *out_name;
	const char *kind;
	const uint8_t *raw;
	uint32_t sh[3];
	uint32_t ndim;
	size_t elem_bytes;
} SpErgoAxisReq;

static bool SpErgoAxisRaw(const SpErgoAxisReq *q)
{
	const bool ok_d = q->raw != 0 && q->sh[0] != 0u && q->sh[1] != 0u;
	if (!ok_d || (q->ndim == 3u && q->sh[2] == 0u) || (q->sh[0] % q->tp) != 0u)
		return false;
	const uint32_t s0 = q->sh[0] / q->tp, shape[3] = { s0, q->sh[1], q->sh[2] };
	const size_t sb = (size_t)s0 * q->sh[1] * (q->ndim == 3u ? (size_t)q->sh[2] : 1u) * q->elem_bytes;
	for (uint32_t r = 0u; r < q->tp; ++r)
		if (!SpWriterAppendEntry(&q->writers[r], q->out_name, q->kind,
			shape, q->ndim, q->raw + (size_t)r * sb, sb, false, 0.0f))
			return false;
	return true;
}

static bool SpErgoRepFlt(SpRankWriter *writers, uint32_t tp, const char *name,
	const SpTensorMeta *tm, const uint8_t *raw)
{
	uint32_t sh[SPARK_NAMED_PACK_MAX_SHAPE] = { 0u };
	if (tm->dtype != SP_DTYPE_F32 || tm->ndim != 1u || !SpTensorShapeSpan(tm, sh, 0) || sh[0] == 0u)
		return false;
	for (uint32_t r = 0u; r < tp; ++r)
		if (!SpWriterAppendEntry(&writers[r], name, "f32", sh, 1u,
			raw, (size_t)sh[0] * sizeof(float), false, 0.0f))
			return false;
	return true;
}

static const struct {
	const char *s;
	const char *d;
} kRep[] = {
	{ "attention_norm.weight", "input_norm" }, { "post_attention_norm.weight", "post_attn_norm" },
	{ "post_attention_residual.scale", "post_attn_res_scale" }, { "ffn_norm.weight", "ffn_norm" },
	{ "post_ffn_norm.weight", "post_ffn_norm" }, { "post_ffn_residual.scale", "post_ffn_res_scale" },
	{ "attention.q_norm.weight", "q_norm" }, { "attention.k_norm.weight", "k_norm" },
	{ "feed_forward.router_bias", "router_bias" },
	{ "feed_forward.shared_expert_output_norm.scale", "shared_output_norm" }
};
static const struct {
	const char *s;
	const char *d;
	SpShardMode m;
	bool tr;
} kProj[] = {
	{ "attention.wqkv.weight", "attn_qkv", SP_SHARD_ROW, false },
	{ "attention.wo.weight", "attn_out", SP_SHARD_COL, false },
	{ "feed_forward.up.weight", "ffn_up", SP_SHARD_ROW, false },
	{ "feed_forward.down.weight", "ffn_down", SP_SHARD_COL, false },
	{ "feed_forward.gate_kernel", "router", SP_SHARD_REPLICATED, true },
	{ "feed_forward.shared_up_proj", "shared_up", SP_SHARD_ROW, true },
	{ "feed_forward.shared_down_proj", "shared_down", SP_SHARD_COL, true }
};
static const struct {
	const char *s;
	const char *d;
	const char *k;
	SpSrcDtype dt;
	uint32_t nd;
	size_t eb;
} kMoe[] = {
	{ "feed_forward.up_proj", "moe_up", "mxfp4_e2m1", SP_DTYPE_U8, 3u, 1u },
	{ "feed_forward.up_proj_scale", "moe_up.scale", "e8m0", SP_DTYPE_U8, 3u, 1u },
	{ "feed_forward.down_proj", "moe_down", "mxfp4_e2m1", SP_DTYPE_U8, 3u, 1u },
	{ "feed_forward.down_proj_scale", "moe_down.scale", "e8m0", SP_DTYPE_U8, 3u, 1u },
	{ "feed_forward.expert_output_norm.scale", "expert_output_norm", "f32", SP_DTYPE_F32, 2u, sizeof(float) }
};

static bool SpErgoPackMoe(const SpErgoShardReq *ctx, uint32_t layer,
	const char *rest, const SpTensorMeta *tm)
{
	const uint8_t *raw = ctx->raw;
	SpRankWriter *writers = ctx->writers;
	const uint32_t tp = ctx->tp;
	char out_name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	uint32_t sh[SPARK_NAMED_PACK_MAX_SHAPE] = { 0u };
	for (size_t k = 0u; k < sizeof(kMoe) / sizeof(kMoe[0]); ++k)
		if (strcmp(rest, kMoe[k].s) == 0) {
			snprintf(out_name, sizeof(out_name), "layers.%u.%s", layer, kMoe[k].d);
			if (tm->dtype != kMoe[k].dt || tm->ndim != kMoe[k].nd || !SpTensorShapeSpan(tm, sh, 0))
				return false;
			const SpErgoAxisReq aq = { writers, tp, out_name, kMoe[k].k, raw,
				{ sh[0], sh[1], kMoe[k].nd == 3u ? sh[2] : 1u }, kMoe[k].nd, kMoe[k].eb };
			return SpErgoAxisRaw(&aq);
		}
	return true;
}

static bool SpErgoPackLayer(const SpErgoShardReq *ctx, uint32_t layer,
	const char *rest, const SpTensorMeta *tm)
{
	char out_name[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	uint32_t sh[SPARK_NAMED_PACK_MAX_SHAPE] = { 0u };
	const uint8_t *raw = ctx->raw;
	SpRankWriter *writers = ctx->writers;
	const uint32_t tp = ctx->tp;
	for (size_t k = 0u; k < sizeof(kRep) / sizeof(kRep[0]); ++k)
		if (strcmp(rest, kRep[k].s) == 0) {
			snprintf(out_name, sizeof(out_name), "layers.%u.%s", layer, kRep[k].d);
			return SpErgoRepFlt(writers, tp, out_name, tm, raw);
		}
	for (size_t k = 0u; k < sizeof(kProj) / sizeof(kProj[0]); ++k)
		if (strcmp(rest, kProj[k].s) == 0) {
			snprintf(out_name, sizeof(out_name), "layers.%u.%s", layer, kProj[k].d);
			const SpErgoShardReq q = { writers, tp, out_name, raw, 0u, 0u, kProj[k].m, kProj[k].tr };
			if (tm->dtype != SP_DTYPE_BF16 || tm->ndim != 2u || !SpTensorShapeSpan(tm, sh, 0))
				return false;
			SpErgoShardReq q2 = q;
			q2.rows = sh[0];
			q2.cols = sh[1];
			return SpErgoShard(&q2);
		}
	return SpErgoPackMoe(ctx, layer, rest, tm);
}

static bool SpErgoPackTensor(SpRankWriter *writers, uint32_t tp,
	const SpCheckpoint *ckpt, const SpTensorMeta *tm)
{
	const uint8_t *raw = ckpt->shards[tm->shard_index].base + tm->data_begin;
	uint32_t sh[SPARK_NAMED_PACK_MAX_SHAPE] = { 0u };
	if (strcmp(tm->name, "tok_embeddings.weight") == 0) {
		if (tm->dtype != SP_DTYPE_F32 || tm->ndim != 2u || !SpTensorShapeSpan(tm, sh, 0))
			return false;
		const SpErgoShardReq q = { writers, tp, "embed", raw, sh[0], sh[1], SP_SHARD_ROW, false };
		return SpErgoRowShard(&q);
	}
	if (strcmp(tm->name, "output.weight") == 0) {
		if (tm->dtype != SP_DTYPE_BF16 || tm->ndim != 2u || !SpTensorShapeSpan(tm, sh, 0))
			return false;
		const SpErgoShardReq q = { writers, tp, "head", raw, sh[0], sh[1], SP_SHARD_ROW, false };
		return SpErgoShard(&q);
	}
	if (strcmp(tm->name, "norm.weight") == 0)
		return SpErgoRepFlt(writers, tp, "head_norm", tm, raw);
	if (strncmp(tm->name, "layers.", sizeof("layers.") - 1u) != 0)
		return true;
	if (tm->name[7] < '0' || tm->name[7] > '9')
		return false;
	char *rest = 0;
	errno = 0;
	const uint64_t ul = strtoull(tm->name + 7, &rest, 10);
	if (errno != 0 || rest == 0 || rest[0] != '.' || ul > UINT32_MAX)
		return false;
	const SpErgoShardReq ctx = { writers, tp, 0, raw, 0u, 0u, SP_SHARD_REPLICATED, false };
	return SpErgoPackLayer(&ctx, (uint32_t)ul, rest + 1, tm);
}

static bool SpErgoCloseRank(SpRankWriter *w, uint32_t tp, uint32_t r, bool ok)
{
	if (w->payload_fp == 0 && !ok)
		return false;
	char cfg[512];
	snprintf(cfg, sizeof(cfg),
		"{\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":8192,\"layers\":64,\"full_layers\":16,"
		"\"vocab_rows\":%u,\"dense_rows\":%u,\"shared_rows\":%u,\"sliding_window\":512,"
		"\"experts\":256,\"local_experts\":%u,\"expert_first\":%u,\"top_k\":8,\"moe_intermediate\":4096}",
		tp, r, 262144u / tp, 32768u / tp, 8192u / tp, 256u / tp, r * (256u / tp));
	ok = sp_writer_close_sp(w, ok, cfg, SP_CODEC_MXFP4, 0);
	if (ok)
		printf("WROTE %s tensors=%zu\n", w->final_path, w->entry_count);
	return ok;
}

static int32_t SpCmdPackErgo(int32_t argc, char **argv)
{
	SpPackCliCommon cli = { 0 };
	if (!sp_pack_parse_cli(argc, argv, "pack-ergo", "ergo", &cli) || (256u % cli.tp) != 0u)
		return 2;
	SpCheckpoint ckpt;
	if (!SpCheckpointLoad(cli.source_dir, &ckpt) || !SpMakeDirs(cli.out_dir)) {
		sp_checkpoint_destroy(&ckpt);
		return 1;
	}
	SpRankWriter *writers = (SpRankWriter *)sp_pack_arena_take(
		&g_sp_core_ar, cli.tp * sizeof(*writers), true);
	bool ok = writers != 0;
	char stem[SP_NAME_CAP + 16];
	snprintf(stem, sizeof(stem), "%s.mxfp4", cli.pack_name);
	for (uint32_t r = 0u; ok && r < cli.tp; ++r) {
		if (cli.rank >= 0 && r != (uint32_t)cli.rank)
			writers[r].skip = true;
		else
			ok = sp_writer_open_sp(&writers[r], cli.out_dir, stem, cli.tp, r);
	}
	for (size_t ti = 0u; ok && ti < ckpt.tensor_count; ++ti)
		ok = SpErgoPackTensor(writers, cli.tp, &ckpt, &ckpt.tensors[ti]);
	for (uint32_t r = 0u; writers != 0 && r < cli.tp; ++r)
		if (!writers[r].skip)
			ok = SpErgoCloseRank(&writers[r], cli.tp, r, ok);
	sp_pack_arena_put(&g_sp_core_ar, writers);
	sp_checkpoint_destroy(&ckpt);
	return ok ? 0 : 1;
}

typedef struct SpDrafterJob {
	const char *source_dir;
	const char *target_dir;
	const char *out_dir;
	const char *pack_name;
	char *cfg_raw;
	SpCheckpoint draft_ckpt;
	SpCheckpoint target_ckpt;
	SpRankWriter w;
} SpDrafterJob;

static int32_t SpParseDrafterCli(int32_t argc, char **argv, const char *cmd,
	const char *tgt_flag, SpDrafterJob *j)
{
	for (int32_t i = 0; i < argc; i += 2) {
		if (i + 1 >= argc)
			return 2;
		if (strcmp(argv[i], "--source") == 0)
			j->source_dir = argv[i + 1];
		else if (strcmp(argv[i], tgt_flag) == 0)
			j->target_dir = argv[i + 1];
		else if (strcmp(argv[i], "--out") == 0)
			j->out_dir = argv[i + 1];
		else if (strcmp(argv[i], "--name") == 0)
			j->pack_name = argv[i + 1];
		else {
			fprintf(stderr, "sparkpipe_pack %s: unexpected argument %s\n", cmd, argv[i]);
			return 2;
		}
	}
	return (j->source_dir && j->target_dir && j->out_dir && SpIsSafeName(j->pack_name)) ? 0 : 2;
}

static bool SpOpenDrafterJob(SpDrafterJob *j)
{
	char cfg_path[SP_PATH_CAP], stem[SP_NAME_CAP + 16];
	size_t cfg_len = 0u;
	const int32_t nc = snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", j->source_dir);
	snprintf(stem, sizeof(stem), "%s.bf16", j->pack_name);
	if (nc <= 0 || (size_t)nc >= sizeof(cfg_path) ||
		SparkReadEntireFile(cfg_path, &j->cfg_raw, &cfg_len) != SPARK_STATUS_OK ||
		!SpValidateJsonObject(j->cfg_raw, cfg_len))
		return false;
	return SpCheckpointLoad(j->source_dir, &j->draft_ckpt) &&
		SpCheckpointLoad(j->target_dir, &j->target_ckpt) &&
		SpMakeDirs(j->out_dir) && sp_writer_open_sp(&j->w, j->out_dir, stem, 1u, 0u);
}

static int32_t SpCloseDrafterJob(SpDrafterJob *j, bool ok)
{
	char *wrap = 0;
	size_t wlen = 0u, wcap = 0u;
	ok = ok && SpAppendStr(&wrap, &wlen, &wcap, "{\"checkpoint_config\":") &&
		SpAppendStr(&wrap, &wlen, &wcap, j->cfg_raw) && SpAppendStr(&wrap, &wlen, &wcap, "}");
	if (j->w.payload_fp != 0 || ok) {
		ok = sp_writer_close_sp(&j->w, ok, wrap, SP_CODEC_BF16, 0);
		if (ok)
			printf("WROTE %s tensors=%zu\n", j->w.final_path, j->w.entry_count);
	}
	sp_heap_str_destroy(wrap);
	sp_heap_str_destroy(j->cfg_raw);
	sp_checkpoint_destroy(&j->draft_ckpt);
	sp_checkpoint_destroy(&j->target_ckpt);
	return ok ? 0 : 1;
}

static int32_t SpCmdErgoDspark(int32_t argc, char **argv)
{
	SpDrafterJob j;
	memset(&j, 0, sizeof(j));
	j.pack_name = "ergodspark";
	if (SpParseDrafterCli(argc, argv, "pack-ergo-dspark", "--target", &j) != 0) {
		fprintf(stderr,
			"usage: sparkpipe_pack pack-ergo-dspark --source <drafter_dir> "
			"--target <ergo_dir> --out <dir> [--name ergodspark]\n");
		return 2;
	}
	bool ok = SpOpenDrafterJob(&j);
	if (ok) {
		const SpTensorMeta *emb = SpFindTensor(&j.target_ckpt, "tok_embeddings.weight");
		const SpTensorMeta *hd = SpFindTensor(&j.target_ckpt, "output.weight");
		const bool sh_ok = emb != 0 && hd != 0 && emb->ndim == 2u && hd->ndim == 2u;
		ok = sh_ok && Dflash2EmitBf16(&j.w, &j.target_ckpt, emb, "target.embed") &&
			Dflash2EmitBf16(&j.w, &j.target_ckpt, hd, "target.head");
	}
	for (size_t ti = 0u; ok && ti < j.draft_ckpt.tensor_count; ++ti) {
		const SpTensorMeta *tm = &j.draft_ckpt.tensors[ti];
		const char *kind = Dflash2Kind(tm->dtype);
		uint32_t sh[SPARK_NAMED_PACK_MAX_SHAPE];
		uint64_t elems = 0u;
		const bool t_ok = kind != 0 && tm->ndim > 0u && SpTensorShapeSpan(tm, sh, &elems);
		ok = t_ok && elems > 0u && SpWriterAppendEntry(&j.w, tm->name, kind, sh, tm->ndim,
				j.draft_ckpt.shards[tm->shard_index].base + tm->data_begin,
				(size_t)(tm->data_end - tm->data_begin), false, 0.0f);
	}
	return SpCloseDrafterJob(&j, ok);
}

static bool SpMuseNorm(const SpRaonSliceReq *q, float scale)
{
	const SpTensorMeta *tm = 0;
	const uint8_t *raw = SpNeedFloatRaw(q->ckpt, q->src, (uint64_t)q->d0, &tm);
	float *buf = raw != 0 ? (float *)sp_pack_arena_take(&g_sp_core_ar, (size_t)q->d0 * sizeof(float), false) : 0;
	if (buf == 0)
		return false;
	for (uint32_t i = 0u; i < q->d0; ++i)
		buf[i] = SpLoadElementF32(raw, tm->dtype, i) * scale;
	const uint32_t sh[1] = { q->d0 };
	const bool ok = SpWriterAppendEntry(
		q->w, q->dst, "f32", sh, 1u, buf, (size_t)q->d0 * sizeof(float), false, 0.0f);
	sp_pack_arena_put(&g_sp_core_ar, buf);
	return ok;
}

#define SpMuseEmitNorm(w, ck, s, d, dim, sc) \
	SpMuseNorm(&(SpRaonSliceReq){ (w), (ck), (s), (d), (dim), 0u, 0u, 0u, false }, (sc))

static bool SpMsEmitResAb(SpRankWriter *w, const SpCheckpoint *ckpt,
	const char *src_name, const char *dst_name, uint32_t dim)
{
	const SpTensorMeta *tm = 0;
	const uint8_t *raw = SpNeedFloatRaw(ckpt, src_name, (uint64_t)dim, &tm);
	float *ab = raw != 0 ? (float *)sp_pack_arena_take(&g_sp_core_ar, 2u * (size_t)dim * sizeof(float), false) : 0;
	if (ab == 0)
		return false;
	for (uint32_t i = 0u; i < dim; ++i) {
		const double gv = (double)SpLoadElementF32(raw, tm->dtype, i) / 0.3;
		const double beta = 1.0 / (1.0 + exp(-gv));
		const double sq = (1.0 / (1.0 + exp(gv))) * (1.0 + beta);
		ab[i] = (float)sqrt(sq > 1.0e-3 ? sq : 1.0e-3);
		ab[dim + i] = (float)beta;
	}
	const uint32_t sh[2] = { 2u, dim };
	const bool ok = SpWriterAppendEntry(w, dst_name, "f32", sh, 2u, ab, 2u * (size_t)dim * sizeof(float), false, 0.0f);
	sp_pack_arena_put(&g_sp_core_ar, ab);
	return ok;
}

static bool SpMsEmitQkvGate(SpRankWriter *w, const SpCheckpoint *ckpt,
	uint32_t layer, uint32_t rank, uint32_t tp)
{
	static const char *const kSfx[4] = { "q_proj", "k_proj", "v_proj", "gate_proj" };
	const uint32_t H = 8192u, q_r = 8192u / tp, kv_r = 1024u / tp, tot_r = 2u * q_r + 2u * kv_r;
	const uint32_t full_r[4] = { 8192u, 1024u, 1024u, 8192u }, loc_r[4] = { q_r, kv_r, kv_r, q_r };
	uint16_t *buf = (uint16_t *)sp_pack_arena_take(&g_sp_core_ar, (size_t)tot_r * H * 2u, false);
	if (buf == 0)
		return false;
	char sn[SP_NAME_CAP], dn[SP_NAME_CAP];
	uint16_t *cur = buf;
	bool ok = true;
	for (uint32_t i = 0u; ok && i < 4u; ++i) {
		snprintf(sn, sizeof(sn), "model.language_model.layers.%u.self_attn.%s.weight", layer, kSfx[i]);
		ok = SpRaonCopy(ckpt, sn, full_r[i], H, rank * loc_r[i], loc_r[i], cur);
		cur += (size_t)loc_r[i] * H;
	}
	snprintf(dn, sizeof(dn), "layers.%u.self_attn.qkv_gate_proj", layer);
	const uint32_t sh[2] = { tot_r, H };
	ok = ok && SpWriterAppendEntry(w, dn, "bf16", sh, 2u, buf, (size_t)tot_r * H * 2u, false, 0.0f);
	sp_pack_arena_put(&g_sp_core_ar, buf);
	return ok;
}

static bool SpMsBfExp(SpRankWriter *w, const SpCheckpoint *ckpt, uint32_t layer,
	const uint32_t rk_loc[2], const SpTensorMeta * const tms[2])
{
	const uint32_t e0 = rk_loc[0], loc = rk_loc[1];
	const size_t hb = 4096ull * 4096u * 2u, eb = 2u * hb;
	const uint8_t *gu = tms[0]->dtype == SP_DTYPE_BF16 ? SpRawBytes(ckpt, tms[0], 256ull * eb) : 0;
	const uint8_t *dn = tms[1]->dtype == SP_DTYPE_BF16 ? SpRawBytes(ckpt, tms[1], 256ull * hb) : 0;
	uint8_t *w1 = (gu && dn) ? (uint8_t *)sp_pack_arena_take(&g_sp_core_ar, 2u * (size_t)loc * hb, false) : 0;
	if (w1 == 0)
		return false;
	uint8_t *w3 = w1 + (size_t)loc * hb;
	for (uint32_t e = 0u; e < loc; ++e) {
		memcpy(w1 + (size_t)e * hb, gu + (size_t)(e0 + e) * eb, hb);
		memcpy(w3 + (size_t)e * hb, gu + (size_t)(e0 + e) * eb + hb, hb);
	}
	char n1[64], n3[64], n2[64];
	snprintf(n1, sizeof(n1), "layers.%u.mlp.w1", layer);
	snprintf(n3, sizeof(n3), "layers.%u.mlp.w3", layer);
	snprintf(n2, sizeof(n2), "layers.%u.mlp.w2", layer);
	const uint32_t sh[3] = { loc, 4096u, 4096u };
	const bool ok = SpWriterAppendEntry(w, n1, "bf16", sh, 3u, w1, (size_t)loc * hb, false, 0.0f) &&
		SpWriterAppendEntry(w, n3, "bf16", sh, 3u, w3, (size_t)loc * hb, false, 0.0f) &&
		SpWriterAppendEntry(w, n2, "bf16", sh, 3u, dn + (size_t)e0 * hb, (size_t)loc * hb, false, 0.0f);
	sp_pack_arena_put(&g_sp_core_ar, w1);
	return ok;
}

typedef struct SpMsNvfpSrc {
	const uint8_t *gu, *dn, *gus, *dns, *g2, *d2;
	SpSrcDtype g2_dt, d2_dt;
	uint32_t e0, loc, layer;
} SpMsNvfpSrc;

static bool SpMsAppendNvfp(SpRankWriter *w, const SpMsNvfpSrc *src, const uint8_t *slab)
{
	const size_t hb = 4096ull * 2048u, loc = src->loc, sbb = loc * (4u + 4096ull * 256u);
	const uint8_t *w1 = slab, *w3 = w1 + loc * hb, *s1 = w3 + loc * hb, *s3 = s1 + sbb, *s2 = s3 + sbb;
	const uint32_t sw[3] = { src->loc, 4096u, 2048u }, ss[1] = { (uint32_t)sbb };
	const char *const ks[6] = { "w1", "w1_scale", "w3", "w3_scale", "w2", "w2_scale" };
	const uint8_t *const ps[6] = { w1, s1, w3, s3, src->dn + src->e0 * hb, s2 };
	char nm[64];
	for (uint32_t i = 0u; i < 6u; ++i) {
		snprintf(nm, sizeof(nm), "layers.%u.mlp.%s", src->layer, ks[i]);
		const bool sc = (i & 1u) != 0u;
		if (!SpWriterAppendEntry(w, nm, "u8", sc ? ss : sw, sc ? 1u : 3u, ps[i], sc ? sbb : loc * hb, false, 0.0f))
			return false;
	}
	return true;
}

static bool SpMsWriteNvfp(SpRankWriter *w, const SpMsNvfpSrc *src, uint8_t *slab)
{
	const size_t hb = 4096ull * 2048u, shb = 4096ull * 256u;
	const size_t loc = src->loc, sbb = loc * 4u + loc * shb;
	uint8_t *w1 = slab, *w3 = w1 + loc * hb, *s1 = w3 + loc * hb, *s3 = s1 + sbb, *s2 = s3 + sbb;
	for (size_t e = 0u; e < loc; ++e) {
		const size_t ge = src->e0 + e;
		const float fs[3] = {
			SpLoadElementF32(src->g2, src->g2_dt, 2u * ge),
			SpLoadElementF32(src->g2, src->g2_dt, 2u * ge + 1u),
			SpLoadElementF32(src->d2, src->d2_dt, ge),
		};
		const size_t gu_eb = hb + hb, sc_eb = shb + shb;
		memcpy(w1 + e * hb, src->gu + ge * gu_eb, hb);
		memcpy(w3 + e * hb, src->gu + ge * gu_eb + hb, hb);
		uint8_t *const sp[3] = { s1, s3, s2 };
		const uint8_t *const ss_p[3] = { src->gus + ge * sc_eb, src->gus + ge * sc_eb + shb, src->dns + ge * shb };
		for (uint32_t j = 0u; j < 3u; ++j) {
			memcpy(sp[j] + e * sizeof(float), &fs[j], sizeof(float));
			memcpy(sp[j] + loc * sizeof(float) + e * shb, ss_p[j], shb);
		}
	}
	return SpMsAppendNvfp(w, src, slab);
}

static const uint8_t *SpMsRaw(const SpCheckpoint *ckpt, const char *base,
	const char *sfx, uint64_t bytes, SpSrcDtype *out_dt)
{
	char nm[SP_NAME_CAP];
	snprintf(nm, sizeof(nm), "%s%s", base, sfx);
	const SpTensorMeta *tm = SpNeedTensor(ckpt, nm);
	if (!tm)
		return 0;
	if (out_dt != 0) {
		*out_dt = tm->dtype;
		return SpTensorTypedRaw(ckpt, tm, bytes, false);
	}
	const bool ok = sfx[0] != '\0' ? SpIsByteScaleTensor(tm) : (tm->dtype == SP_DTYPE_U8);
	return ok ? SpRawBytes(ckpt, tm, bytes) : 0;
}

static bool SpMsEmitExperts(SpRankWriter *w, const SpCheckpoint *ckpt,
	uint32_t layer, uint32_t rank, uint32_t tp)
{
	char ngu[SP_NAME_CAP], ndn[SP_NAME_CAP];
	const uint32_t loc = 256u / tp, e0 = rank * loc;
	snprintf(ngu, sizeof(ngu), "model.language_model.layers.%u.mlp.experts.gate_up_proj", layer);
	snprintf(ndn, sizeof(ndn), "model.language_model.layers.%u.mlp.experts.down_proj", layer);
	if (layer == 0u || layer == 61u) {
		const SpTensorMeta *tgu = SpNeedTensor(ckpt, ngu), *tdn = SpNeedTensor(ckpt, ndn);
		return tgu && tdn && SpMsBfExp(w, ckpt, layer,
			(const uint32_t[2]){ e0, loc }, (const SpTensorMeta *[2]){ tgu, tdn });
	}
	const size_t hb = 4096ull * 2048u, shb = 4096ull * 256u, sbb = (size_t)loc * (4u + shb);
	SpSrcDtype g2_dt = SP_DTYPE_UNKNOWN, d2_dt = SP_DTYPE_UNKNOWN;
	const uint8_t *gu = SpMsRaw(ckpt, ngu, "", 512ull * hb, 0);
	const uint8_t *dn = SpMsRaw(ckpt, ndn, "", 256ull * hb, 0);
	const uint8_t *gus = SpMsRaw(ckpt, ngu, "_weight_scale", 512ull * shb, 0);
	const uint8_t *dns = SpMsRaw(ckpt, ndn, "_weight_scale", 256ull * shb, 0);
	const uint8_t *g2 = SpMsRaw(ckpt, ngu, "_weight_scale_2", 512u, &g2_dt);
	const uint8_t *d2 = SpMsRaw(ckpt, ndn, "_weight_scale_2", 256u, &d2_dt);
	uint8_t *slab = ((gu && dn && gus) && (dns && g2 && d2))
		? (uint8_t *)sp_pack_arena_take(&g_sp_core_ar, 2u * loc * hb + 3u * sbb, false) : 0;
	if (!slab)
		return false;
	const SpMsNvfpSrc src = { gu, dn, gus, dns, g2, d2, g2_dt, d2_dt, e0, loc, layer };
	const bool ok = SpMsWriteNvfp(w, &src, slab);
	sp_pack_arena_put(&g_sp_core_ar, slab);
	return ok;
}

static const struct {
		const char *s;
		const char *d;
		uint32_t n;
		float sc;
	} kSpMsNorms[7] = {
		{ "input_layernorm.weight", "input_layernorm", 8192u, 1.0f },
		{ "pre_feedforward_layernorm.weight", "pre_ffn_norm", 8192u, 1.0f },
		{ "mlp.pre_expert_norm.weight", "pre_expert_norm", 4096u, 1.0f },
		{ "mlp.experts.post_expert_norm.weight", "post_expert_norm", 4096u, 1.0f },
		{ "post_feedforward_layernorm.weight", "post_ffn_norm", 8192u, 1.0f },
		{ "mlp.gate.weight", "mlp.router_w", 256u * 8192u, 0.17677669529663687f },
		{ "mlp.gate.e_score_correction_bias", "mlp.router_bias", 256u, 1.0f },
	};

static bool SpMsPackLayer(SpRankWriter *w, const SpCheckpoint *ckpt,
	uint32_t l, uint32_t rank, uint32_t tp)
{
	char sn[SP_NAME_CAP], dn[SP_NAME_CAP];
	bool ok = true;
	for (uint32_t i = 0u; ok && i < 7u; ++i) {
		snprintf(sn, sizeof(sn), "model.language_model.layers.%u.%s", l, kSpMsNorms[i].s);
		snprintf(dn, sizeof(dn), "layers.%u.%s", l, kSpMsNorms[i].d);
		ok = SpMuseEmitNorm(w, ckpt, sn, dn, kSpMsNorms[i].n, kSpMsNorms[i].sc);
	}
	const char *const gs[2] = { "post_attention_residual_gate.gate", "post_feedforward_residual_gate.gate" };
	const char *const gd[2] = { "attn_res_ab", "ffn_res_ab" };
	for (uint32_t i = 0u; ok && i < 2u; ++i) {
		snprintf(sn, sizeof(sn), "model.language_model.layers.%u.%s", l, gs[i]);
		snprintf(dn, sizeof(dn), "layers.%u.%s", l, gd[i]);
		ok = SpMsEmitResAb(w, ckpt, sn, dn, 8192u);
	}
	ok = ok && SpMsEmitQkvGate(w, ckpt, l, rank, tp);
	snprintf(sn, sizeof(sn), "model.language_model.layers.%u.self_attn.o_proj.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.self_attn.o_proj", l);
	ok = ok && SpRaonCols(w, ckpt, sn, dn, 8192u, 8192u, rank * (8192u / tp), 8192u / tp);
	snprintf(sn, sizeof(sn), "model.language_model.layers.%u.mlp.pre_expert_proj.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.mlp.pre_expert_proj", l);
	ok = ok && SpInkSlice(w, ckpt, sn, dn, 4096u, 8192u, rank * (4096u / tp), 4096u / tp);
	snprintf(sn, sizeof(sn), "model.language_model.layers.%u.mlp.post_expert_proj.weight", l);
	snprintf(dn, sizeof(dn), "layers.%u.mlp.post_expert_proj", l);
	return ok && SpInkSlice(w, ckpt, sn, dn, 8192u, 4096u, rank * (8192u / tp), 8192u / tp) &&
		SpMsEmitExperts(w, ckpt, l, rank, tp);
}

static bool SpMsPackRank(const SpCheckpoint *ckpt, const char *out_dir,
	const char *pack_name, uint32_t tp, uint32_t rank)
{
	SpRankWriter w;
	char cfg[512], stem[SP_NAME_CAP + 16];
	snprintf(stem, sizeof(stem), "%s.nvfp4", pack_name);
	if (!sp_writer_open_sp(&w, out_dir, stem, tp, rank | 0x10000u))
		return false;
	const uint32_t vr = 202048u / tp;
	bool ok = SpInkSlice(&w, ckpt, "model.language_model.embed_tokens.weight", "embed", 202048u, 8192u, rank * vr, vr) &&
		SpMuseEmitNorm(&w, ckpt, "model.language_model.norm.weight", "head_norm", 8192u, 1.0f) &&
		SpInkSlice(&w, ckpt, "lm_head.weight", "head", 202048u, 8192u, rank * vr, vr);
	for (uint32_t l = 0u; ok && l < 62u; ++l)
		ok = SpMsPackLayer(&w, ckpt, l, rank, tp);
	snprintf(cfg, sizeof(cfg),
		"{\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":8192,\"layers\":62,\"vocab\":202048,"
		"\"heads\":128,\"kv_heads\":16,\"head_dim\":64,\"sliding_window\":2048,"
		"\"moe_hidden\":4096,\"moe_inter\":4096,\"experts\":256,\"top_k\":8}", tp, rank);
	ok = sp_writer_close_sp(&w, ok, cfg, SP_CODEC_NVFP4, 0);
	if (ok)
		printf("WROTE %s tensors=%zu\n", w.final_path, w.entry_count);
	return ok;
}

static int32_t SpCmdPackMuseSpark(int32_t argc, char **argv)
{
	SpPackCliCommon cli = { 0 };
	if (!sp_pack_parse_cli(argc, argv, "pack-muse-spark", "musespark", &cli) || cli.tp > 16u)
		return 2;
	SpCheckpoint ckpt;
	if (!SpCheckpointLoad(cli.source_dir, &ckpt))
		return 1;
	bool ok = SpMakeDirs(cli.out_dir);
	if (ok && cli.rank >= 0)
		ok = SpMsPackRank(&ckpt, cli.out_dir, cli.pack_name, cli.tp, (uint32_t)cli.rank);
	else
		for (uint32_t r = 0u; ok && r < cli.tp; ++r)
			ok = SpMsPackRank(&ckpt, cli.out_dir, cli.pack_name, cli.tp, r);
	sp_checkpoint_destroy(&ckpt);
	return ok ? 0 : 1;
}

static int32_t SpCmdMuseDrafter(int32_t argc, char **argv)
{
	SpDrafterJob j;
	memset(&j, 0, sizeof(j));
	j.pack_name = "musesparkdraft";
	if (SpParseDrafterCli(argc, argv, "pack-muse-spark-drafter", "--target-source", &j) != 0) {
		fprintf(stderr,
			"usage: sparkpipe_pack pack-muse-spark-drafter --source <dir> "
			"--target-source <dir> --out <dir> [--name <prefix>]\n");
		return 2;
	}
	bool ok = SpOpenDrafterJob(&j), has_head = false;
	for (size_t ti = 0u; ok && ti < j.draft_ckpt.tensor_count; ++ti) {
		const SpTensorMeta *tm = &j.draft_ckpt.tensors[ti];
		const uint8_t *raw = j.draft_ckpt.shards[tm->shard_index].base + tm->data_begin;
		uint32_t sh[SPARK_NAMED_PACK_MAX_SHAPE];
		const char *kind = tm->dtype == SP_DTYPE_I64 ? "i64" : 0;
		if (tm->dtype == SP_DTYPE_F32)
			kind = "f32";
		if (tm->dtype == SP_DTYPE_BF16)
			kind = "bf16";
		if (strcmp(tm->name, "lm_head.weight") == 0)
			has_head = true;
		ok = kind != 0 && SpTensorShapeSpan(tm, sh, 0) &&
			SpWriterAppendEntry(&j.w, tm->name, kind, sh, tm->ndim,
				raw, (size_t)(tm->data_end - tm->data_begin), false, 0.0f);
	}
	ok = ok && SpInkSlice(&j.w, &j.target_ckpt, "model.language_model.embed_tokens.weight",
		"target.embed", 202048u, 8192u, 0u, 202048u);
	if (ok && !has_head)
		ok = SpInkSlice(&j.w, &j.target_ckpt, "lm_head.weight", "target.head", 202048u, 8192u, 0u, 202048u);
	return SpCloseDrafterJob(&j, ok);
}
