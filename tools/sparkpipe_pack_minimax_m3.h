#pragma once

typedef struct SpMm3Ctx {
	SpRankWriter *writers;
	uint32_t tp;
	const SpCheckpoint *ckpt;
} SpMm3Ctx;

typedef struct SpMm3TensorSpec {
	const char *src;
	const char *dst;
	const char *kind;
	uint32_t d0;
	uint32_t d1;
	uint32_t elem_bytes;
} SpMm3TensorSpec;

typedef struct SpMm3Nvfp4Key {
	uint32_t layer;
	uint32_t expert;
	const char *wtag;
	uint32_t out_dim;
	uint32_t in_dim;
} SpMm3Nvfp4Key;

typedef struct SpMm3Nvfp4Slice {
	const uint8_t *w_ptr;
	const uint8_t *s_ptr;
	float inv_g;
} SpMm3Nvfp4Slice;

typedef struct SpMm3CliArgs {
	const char *source_dir;
	const char *out_dir;
	const char *pack_name;
	uint32_t tp;
} SpMm3CliArgs;

static SpRankWriter *minimax_writers_init(uint32_t tp)
{
	return (SpRankWriter *)calloc(tp, sizeof(SpRankWriter));
}

static void minimax_writers_free(SpRankWriter *writers, uint32_t tp)
{
	if (writers == 0) {
		return;
	}
	for (uint32_t r = 0u; r < tp; ++r) {
		free(writers[r].entries);
	}
	free(writers);
}

static bool Mm3DtypeMatches(const SpTensorMeta *tm, const char *kind)
{
	if (strcmp(kind, "bf16") == 0) {
		return tm->dtype == SP_DTYPE_BF16;
	}
	if (strcmp(kind, "f32") == 0) {
		return tm->dtype == SP_DTYPE_F32;
	}
	if (strcmp(kind, "fp8_e4m3") == 0) {
		return tm->dtype == SP_DTYPE_F8_E4M3;
	}
	if (strcmp(kind, "u8") == 0) {
		return tm->dtype == SP_DTYPE_U8 || tm->dtype == SP_DTYPE_F8_E4M3;
	}
	return false;
}

static const uint8_t *Mm3TypedRaw(
	const SpCheckpoint *ckpt, const SpMm3TensorSpec *spec, uint64_t bytes)
{
	const SpTensorMeta *tm = SpNeedTensor(ckpt, spec->src);
	bool ok_sh;
	if (tm == 0 || !Mm3DtypeMatches(tm, spec->kind)) {
		return 0;
	}
	if (spec->d1 == 0u) {
		ok_sh = tm->ndim == 1u && tm->shape[0] == spec->d0;
	} else {
		ok_sh = tm->ndim == 2u && tm->shape[0] == spec->d0 && tm->shape[1] == spec->d1;
	}
	return ok_sh ? SpRawBytes(ckpt, tm, bytes) : 0;
}

static bool Mm3EmitRep(const SpMm3Ctx *ctx, const SpMm3TensorSpec *spec)
{
	uint64_t cols = spec->d1 != 0u ? (uint64_t)spec->d1 : 1u;
	uint64_t total = (uint64_t)spec->d0 * cols * (uint64_t)spec->elem_bytes;
	const uint8_t *raw = Mm3TypedRaw(ctx->ckpt, spec, total);
	uint32_t shape[2] = { spec->d0, spec->d1 };
	uint32_t ndim = spec->d1 != 0u ? 2u : 1u;
	if (raw == 0) {
		return false;
	}
	for (uint32_t r = 0u; r < ctx->tp; ++r) {
		if (!SpWriterAppendEntry(
				&ctx->writers[r], spec->dst, spec->kind, shape, ndim, raw, (size_t)total, false, 0.0f)) {
			return false;
		}
	}
	return true;
}

static bool Mm3EmitRow(const SpMm3Ctx *ctx, const SpMm3TensorSpec *spec)
{
	uint64_t row_bytes = (uint64_t)spec->d1 * (uint64_t)spec->elem_bytes;
	uint32_t shard_rows = spec->d0 / ctx->tp;
	uint32_t shape[2] = { shard_rows, spec->d1 };
	if ((spec->d0 % ctx->tp) != 0u) {
		return false;
	}
	const uint8_t *raw = Mm3TypedRaw(ctx->ckpt, spec, (uint64_t)spec->d0 * row_bytes);
	if (raw == 0) {
		return false;
	}
	for (uint32_t r = 0u; r < ctx->tp; ++r) {
		const uint8_t *slice = raw + (uint64_t)r * (uint64_t)shard_rows * row_bytes;
		size_t slice_bytes = (size_t)((uint64_t)shard_rows * row_bytes);
		if (!SpWriterAppendEntry(
				&ctx->writers[r], spec->dst, spec->kind, shape, 2u, slice, slice_bytes, false, 0.0f)) {
			return false;
		}
	}
	return true;
}

static bool Mm3EmitKv(
	const SpMm3Ctx *ctx, const SpMm3TensorSpec *spec, const uint32_t kv_geom[2])
{
	uint32_t kv_heads = kv_geom[0];
	uint32_t head_dim = kv_geom[1];
	uint64_t head_bytes = (uint64_t)head_dim * (uint64_t)spec->d1 * (uint64_t)spec->elem_bytes;
	uint32_t local_kv = ctx->tp >= kv_heads ? 1u : (kv_heads / ctx->tp);
	uint32_t rep_group = ctx->tp >= kv_heads ? (ctx->tp / kv_heads) : 1u;
	SpMm3TensorSpec kv_spec = *spec;
	uint32_t shape[2] = { local_kv * head_dim, spec->d1 };
	kv_spec.d0 = kv_heads * head_dim;
	const uint8_t *raw = Mm3TypedRaw(ctx->ckpt, &kv_spec, (uint64_t)kv_heads * head_bytes);
	if (raw == 0) {
		return false;
	}
	for (uint32_t r = 0u; r < ctx->tp; ++r) {
		uint32_t h0 = ctx->tp >= kv_heads ? (r / rep_group) : (r * local_kv);
		const uint8_t *slice = raw + (uint64_t)h0 * head_bytes;
		size_t slice_bytes = (size_t)((uint64_t)local_kv * head_bytes);
		if (!SpWriterAppendEntry(
				&ctx->writers[r], spec->dst, spec->kind, shape, 2u, slice, slice_bytes, false, 0.0f)) {
			return false;
		}
	}
	return true;
}

static bool Mm3EmitCol(const SpMm3Ctx *ctx, const SpMm3TensorSpec *spec)
{
	enum { MM3_MAX_COL_ROWS = 16384u };
	uint32_t shard_cols = spec->d1 / ctx->tp;
	uint64_t src_stride = (uint64_t)spec->d1 * (uint64_t)spec->elem_bytes;
	uint64_t dst_stride = (uint64_t)shard_cols * (uint64_t)spec->elem_bytes;
	uint32_t shape[2] = { spec->d0, shard_cols };
	const void *chunks[MM3_MAX_COL_ROWS];
	size_t sizes[MM3_MAX_COL_ROWS];
	if ((spec->d1 % ctx->tp) != 0u || spec->d0 > MM3_MAX_COL_ROWS) {
		return false;
	}
	const uint8_t *raw = Mm3TypedRaw(ctx->ckpt, spec, (uint64_t)spec->d0 * src_stride);
	if (raw == 0) {
		return false;
	}
	for (uint32_t row = 0u; row < spec->d0; ++row) {
		sizes[row] = (size_t)dst_stride;
	}
	for (uint32_t r = 0u; r < ctx->tp; ++r) {
		for (uint32_t row = 0u; row < spec->d0; ++row) {
			chunks[row] = raw + (uint64_t)row * src_stride + (uint64_t)r * dst_stride;
		}
		if (!SpWriterAppendChunks(
				&ctx->writers[r], spec->dst, spec->kind, shape, 2u, chunks, sizes, spec->d0)) {
			return false;
		}
	}
	return true;
}

#define SpMm3Find SpNeedTensor
#define SpMm3Raw SpRawBytes
#define SpMm3EmitRep(w, tp, ck, s, d, k, d0, d1, eb) \
	Mm3EmitRep(&(SpMm3Ctx){ (w), (tp), (ck) }, &(SpMm3TensorSpec){ (s), (d), (k), (d0), (d1), (eb) })
#define SpMm3EmitRow(w, tp, ck, s, d, k, r, c, eb) \
	Mm3EmitRow(&(SpMm3Ctx){ (w), (tp), (ck) }, &(SpMm3TensorSpec){ (s), (d), (k), (r), (c), (eb) })
#define SpMm3EmitCol(w, tp, ck, s, d, k, r, c, eb) \
	Mm3EmitCol(&(SpMm3Ctx){ (w), (tp), (ck) }, &(SpMm3TensorSpec){ (s), (d), (k), (r), (c), (eb) })
#define SpMm3EmitKv(w, tp, ck, s, d, k, kvh, hd, cols, eb) \
	Mm3EmitKv( \
		&(SpMm3Ctx){ (w), (tp), (ck) }, \
		&(SpMm3TensorSpec){ (s), (d), (k), (kvh) * (hd), (cols), (eb) }, \
		(const uint32_t[2]){ (kvh), (hd) })

static bool MinimaxEmitMxfp(
	const SpMm3Ctx *ctx, const char *src_base, const char *dst_base, const uint32_t geom[3])
{
	const uint32_t kv_geom[2] = { 4u, 128u };
	uint32_t mode = geom[0];
	uint32_t rows = geom[1];
	uint32_t cols = geom[2];
	char sw[SP_NAME_CAP];
	char ss[SP_NAME_CAP];
	char ds[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(sw, sizeof(sw), "%s.weight", src_base);
	snprintf(ss, sizeof(ss), "%s.weight_scale_inv", src_base);
	snprintf(ds, sizeof(ds), "%s.scale", dst_base);
	SpMm3TensorSpec w_spec = { sw, dst_base, "fp8_e4m3", rows, cols, 1u };
	SpMm3TensorSpec s_spec = { ss, ds, "u8", rows, cols / 32u, 1u };
	if (mode == 0u) {
		return Mm3EmitRep(ctx, &w_spec) && Mm3EmitRep(ctx, &s_spec);
	}
	if (mode == 1u) {
		return Mm3EmitRow(ctx, &w_spec) && Mm3EmitRow(ctx, &s_spec);
	}
	if (mode == 2u) {
		return Mm3EmitCol(ctx, &w_spec) && Mm3EmitCol(ctx, &s_spec);
	}
	return Mm3EmitKv(ctx, &w_spec, kv_geom) && Mm3EmitKv(ctx, &s_spec, kv_geom);
}

static bool MinimaxLoadExpert(
	const SpCheckpoint *ckpt, const SpMm3Nvfp4Key *key, SpMm3Nvfp4Slice *out)
{
	uint64_t one_w = (uint64_t)key->out_dim * (key->in_dim / 2u);
	uint64_t one_s = (uint64_t)key->out_dim * (key->in_dim / 16u);
	char n_wp[SP_NAME_CAP];
	char n_ws[SP_NAME_CAP];
	char n_gs[SP_NAME_CAP];
	float gval = 1.0f;
	snprintf(n_wp, sizeof(n_wp),
		"language_model.model.layers.%u.block_sparse_moe.experts.%u.%s.weight_packed",
		key->layer, key->expert, key->wtag);
	snprintf(n_ws, sizeof(n_ws),
		"language_model.model.layers.%u.block_sparse_moe.experts.%u.%s.weight_scale",
		key->layer, key->expert, key->wtag);
	snprintf(n_gs, sizeof(n_gs),
		"language_model.model.layers.%u.block_sparse_moe.experts.%u.%s.weight_global_scale",
		key->layer, key->expert, key->wtag);
	SpMm3TensorSpec wp_spec = { n_wp, "", "u8", key->out_dim, key->in_dim / 2u, 1u };
	SpMm3TensorSpec ws_spec = { n_ws, "", "u8", key->out_dim, key->in_dim / 16u, 1u };
	out->w_ptr = Mm3TypedRaw(ckpt, &wp_spec, one_w);
	out->s_ptr = Mm3TypedRaw(ckpt, &ws_spec, one_s);
	if (out->w_ptr == 0 || out->s_ptr == 0 || !SpLoadScalarF32(ckpt, SpNeedTensor(ckpt, n_gs), &gval)) {
		return false;
	}
	out->inv_g = gval != 0.0f ? (1.0f / gval) : 1.0f;
	return isfinite(out->inv_g);
}

static bool MinimaxEmitExperts(
	const SpMm3Ctx *ctx, uint32_t layer, const char *wtag, uint32_t out_dim, uint32_t in_dim)
{
	uint32_t local_e = 128u / ctx->tp;
	uint64_t one_w = (uint64_t)out_dim * (in_dim / 2u);
	uint64_t one_s = (uint64_t)out_dim * (in_dim / 16u);
	uint64_t tot_s = (uint64_t)local_e * (4u + one_s);
	char d_w[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	char d_s[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	uint32_t wshape[3] = { local_e, out_dim, in_dim / 2u };
	uint32_t sshape[1] = { (uint32_t)tot_s };
	const void *w_chunks[128];
	size_t w_sizes[128];
	const void *s_chunks[129];
	size_t s_sizes[129];
	float inv_gs[128];
	snprintf(d_w, sizeof(d_w), "layers.%u.%s", layer, wtag);
	snprintf(d_s, sizeof(d_s), "layers.%u.%s.scale", layer, wtag);
	s_chunks[0] = inv_gs;
	s_sizes[0] = (size_t)local_e * sizeof(float);
	for (uint32_t r = 0u; r < ctx->tp; ++r) {
		for (uint32_t le = 0u; le < local_e; ++le) {
			SpMm3Nvfp4Key key = { layer, r * local_e + le, wtag, out_dim, in_dim };
			SpMm3Nvfp4Slice sl;
			if (!MinimaxLoadExpert(ctx->ckpt, &key, &sl)) {
				return false;
			}
			inv_gs[le] = sl.inv_g;
			w_chunks[le] = sl.w_ptr;
			w_sizes[le] = (size_t)one_w;
			s_chunks[le + 1u] = sl.s_ptr;
			s_sizes[le + 1u] = (size_t)one_s;
		}
		if (!SpWriterAppendChunks(&ctx->writers[r], d_w, "nvfp4", wshape, 3u, w_chunks, w_sizes, local_e) ||
				!SpWriterAppendChunks(&ctx->writers[r], d_s, "u8", sshape, 1u, s_chunks, s_sizes, local_e + 1u)) {
			return false;
		}
	}
	return true;
}

static void Mm3IndexerPrefix(
	char *out, size_t cap, const SpCheckpoint *ckpt, uint32_t l, const char *leaf)
{
	char check[SP_NAME_CAP];
	const char *probe = strstr(leaf, ".weight") != 0 ? "" : ".weight";
	snprintf(check, sizeof(check), "language_model.model.layers.%u.self_attn.%s%s", l, leaf, probe);
	snprintf(out, cap, "language_model.model.layers.%u.self_attn.%s%s",
		l, SpFindTensor(ckpt, check) != 0 ? "" : "indexer.", leaf);
}

static bool MinimaxEmitNorms(const SpMm3Ctx *ctx, uint32_t l)
{
	char sb[SP_NAME_CAP];
	char db[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	const char *norms[6][2] = {
		{ "input_layernorm.weight", "input_norm" },
		{ "post_attention_layernorm.weight", "post_norm" },
		{ "self_attn.q_norm.weight", "q_norm" },
		{ "self_attn.k_norm.weight", "k_norm" },
		{ "index_q_norm.weight", "index_q_norm" },
		{ "index_k_norm.weight", "index_k_norm" }
	};
	for (uint32_t i = 0u; i < 6u; ++i) {
		if (i >= 4u) {
			Mm3IndexerPrefix(sb, sizeof(sb), ctx->ckpt, l, norms[i][0]);
		} else {
			snprintf(sb, sizeof(sb), "language_model.model.layers.%u.%s", l, norms[i][0]);
		}
		snprintf(db, sizeof(db), "layers.%u.%s", l, norms[i][1]);
		SpMm3TensorSpec spec = { sb, db, "bf16", i < 2u ? 6144u : 128u, 0u, 2u };
		if (!Mm3EmitRep(ctx, &spec)) {
			return false;
		}
	}
	return true;
}

static bool Mm3EmitLayerAttn(const SpMm3Ctx *ctx, uint32_t l)
{
	char sb[SP_NAME_CAP];
	char db[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	const uint32_t g_q[3] = { 1u, 8192u, 6144u };
	const uint32_t g_kv[3] = { 3u, 512u, 6144u };
	const uint32_t g_o[3] = { 2u, 6144u, 8192u };
	const uint32_t g_ik[3] = { 0u, 128u, 6144u };
	if (!MinimaxEmitNorms(ctx, l)) {
		return false;
	}
	typedef struct Mm3ProjSpec {
		const char *src;
		const char *dst;
		const uint32_t *geom;
		bool indexer;
	} Mm3ProjSpec;
	const Mm3ProjSpec projs[6] = {
		{ "self_attn.q_proj", "q", g_q, false },
		{ "self_attn.k_proj", "k", g_kv, false },
		{ "self_attn.v_proj", "v", g_kv, false },
		{ "self_attn.o_proj", "o", g_o, false },
		{ "index_q_proj", "index_q", g_kv, true },
		{ "index_k_proj", "index_k", g_ik, true },
	};
	for (uint32_t i = 0u; i < 6u; ++i) {
		if (projs[i].indexer) {
			Mm3IndexerPrefix(sb, sizeof(sb), ctx->ckpt, l, projs[i].src);
		} else {
			snprintf(sb, sizeof(sb), "language_model.model.layers.%u.%s", l, projs[i].src);
		}
		snprintf(db, sizeof(db), "layers.%u.%s", l, projs[i].dst);
		if (!MinimaxEmitMxfp(ctx, sb, db, projs[i].geom)) {
			return false;
		}
	}
	return true;
}

static bool MinimaxEmitDense(const SpMm3Ctx *ctx, uint32_t l)
{
	char sb[SP_NAME_CAP];
	char db[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	const uint32_t g_dgu[3] = { 1u, 12288u, 6144u };
	const uint32_t g_ddn[3] = { 2u, 6144u, 12288u };
	snprintf(sb, sizeof(sb), "language_model.model.layers.%u.mlp.gate_proj", l);
	snprintf(db, sizeof(db), "layers.%u.dense_gate", l);
	if (!MinimaxEmitMxfp(ctx, sb, db, g_dgu)) {
		return false;
	}
	snprintf(sb, sizeof(sb), "language_model.model.layers.%u.mlp.up_proj", l);
	snprintf(db, sizeof(db), "layers.%u.dense_up", l);
	if (!MinimaxEmitMxfp(ctx, sb, db, g_dgu)) {
		return false;
	}
	snprintf(sb, sizeof(sb), "language_model.model.layers.%u.mlp.down_proj", l);
	snprintf(db, sizeof(db), "layers.%u.dense_down", l);
	return MinimaxEmitMxfp(ctx, sb, db, g_ddn);
}

static bool Mm3EmitLayer(const SpMm3Ctx *ctx, uint32_t l)
{
	char sb[SP_NAME_CAP];
	char db[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	const uint32_t g_sgu[3] = { 1u, 3072u, 6144u };
	const uint32_t g_sdn[3] = { 2u, 6144u, 3072u };
	if (!Mm3EmitLayerAttn(ctx, l)) {
		return false;
	}
	if (l < 3u) {
		return MinimaxEmitDense(ctx, l);
	}
	snprintf(sb, sizeof(sb), "language_model.model.layers.%u.block_sparse_moe.gate.weight", l);
	snprintf(db, sizeof(db), "layers.%u.router", l);
	SpMm3TensorSpec router_spec = { sb, db, "f32", 128u, 6144u, 4u };
	snprintf(sb, sizeof(sb), "language_model.model.layers.%u.block_sparse_moe.e_score_correction_bias", l);
	char db_bias[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(db_bias, sizeof(db_bias), "layers.%u.router_bias", l);
	char sb_router[SP_NAME_CAP];
	snprintf(sb_router, sizeof(sb_router), "language_model.model.layers.%u.block_sparse_moe.gate.weight", l);
	router_spec.src = sb_router;
	SpMm3TensorSpec bias_spec = { sb, db_bias, "f32", 128u, 0u, 4u };
	if (!Mm3EmitRep(ctx, &router_spec) || !Mm3EmitRep(ctx, &bias_spec)) {
		return false;
	}
	const char *sh_src[3] = { "gate_proj", "up_proj", "down_proj" };
	const char *sh_dst[3] = { "shared_gate", "shared_up", "shared_down" };
	for (uint32_t i = 0u; i < 3u; ++i) {
		snprintf(sb, sizeof(sb),
			"language_model.model.layers.%u.block_sparse_moe.shared_experts.%s", l, sh_src[i]);
		snprintf(db, sizeof(db), "layers.%u.%s", l, sh_dst[i]);
		if (!MinimaxEmitMxfp(ctx, sb, db, i < 2u ? g_sgu : g_sdn)) {
			return false;
		}
	}
	return MinimaxEmitExperts(ctx, l, "w1", 3072u, 6144u) &&
		MinimaxEmitExperts(ctx, l, "w3", 3072u, 6144u) &&
		MinimaxEmitExperts(ctx, l, "w2", 6144u, 3072u);
}

static int32_t Mm3ParseCli(int32_t argc, char **argv, SpMm3CliArgs *args)
{
	bool aok = true;
	memset(args, 0, sizeof(*args));
	args->pack_name = "minimax_m31_flash";
	args->tp = 4u;
	for (int32_t i = 0; i < argc; ++i) {
		if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) {
			args->source_dir = argv[++i];
		} else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
			args->out_dir = argv[++i];
		} else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) {
			args->pack_name = argv[++i];
		} else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc) {
			aok = aok && SpParseArgU32(argv[++i], &args->tp);
		} else {
			fprintf(stderr, "sparkpipe_pack pack-minimax-m3: unexpected argument %s\n", argv[i]);
			return 2;
		}
	}
	const bool tp_ok = args->tp >= 1u && args->tp <= 16u && (args->tp & (args->tp - 1u)) == 0u;
	const bool paths_ok = args->source_dir != 0 && args->out_dir != 0 && SpIsSafeName(args->pack_name);
	if (!aok || !tp_ok || !paths_ok) {
		fprintf(stderr,
			"usage: sparkpipe_pack pack-minimax-m3 --source <dir> --out <dir>"
			" --tp <1|2|4|8|16> [--name <prefix>]\n");
		return 2;
	}
	return 0;
}

static bool Mm3EmitAllTensors(const SpMm3Ctx *ctx)
{
	SpMm3TensorSpec embed = {
		"language_model.model.embed_tokens.weight", "embed", "bf16", 200064u, 6144u, 2u
	};
	SpMm3TensorSpec head = {
		"language_model.lm_head.weight", "head", "bf16", 200064u, 6144u, 2u
	};
	SpMm3TensorSpec norm = {
		"language_model.model.norm.weight", "head_norm", "bf16", 6144u, 0u, 2u
	};
	if (!Mm3EmitRow(ctx, &embed) || !Mm3EmitRow(ctx, &head) || !Mm3EmitRep(ctx, &norm)) {
		return false;
	}
	for (uint32_t l = 0u; l < 60u; ++l) {
		if (!Mm3EmitLayer(ctx, l)) {
			return false;
		}
	}
	return true;
}

static bool Mm3FinalizeWriters(SpRankWriter *writers, uint32_t tp, bool ok)
{
	for (uint32_t r = 0u; r < tp; ++r) {
		if (ok) {
			char cfg[256];
			snprintf(cfg, sizeof(cfg),
				"\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":6144,\"layers\":60,"
				"\"vocab\":200064,\"experts\":128,\"top_k\":4,\"intermediate\":3072",
				tp, r);
			ok = SpWriterFinalizeJson(&writers[r], cfg, "mxfp8_nvfp4");
			if (ok) {
				printf("WROTE %s tensors=%zu\n", writers[r].final_path, writers[r].entry_count);
			} else {
				SpWriterCleanupPayload(&writers[r]);
			}
		} else {
			SpWriterCleanupPayload(&writers[r]);
		}
	}
	return ok;
}

static int32_t PackMinimaxMain(int32_t argc, char **argv)
{
	SpMm3CliArgs args;
	SpCheckpoint ckpt;
	bool ok = true;
	int32_t parse_rc = Mm3ParseCli(argc, argv, &args);
	if (parse_rc != 0) {
		return parse_rc;
	}
	if (!SpCheckpointLoad(args.source_dir, &ckpt)) {
		return 1;
	}
	SpRankWriter *writers = SpMakeDirs(args.out_dir) ? minimax_writers_init(args.tp) : 0;
	if (writers == 0) {
		SpCheckpointDestroy(&ckpt);
		return 1;
	}
	for (uint32_t r = 0u; r < args.tp; ++r) {
		writers[r].rank = r;
		snprintf(writers[r].final_path, sizeof(writers[r].final_path),
			"%s/%s.tp%u.rank%02u.pack", args.out_dir, args.pack_name, args.tp, r);
		snprintf(writers[r].payload_path, sizeof(writers[r].payload_path),
			"%s/%s.tp%u.rank%02u.pack.payload", args.out_dir, args.pack_name, args.tp, r);
		writers[r].payload_fp = fopen(writers[r].payload_path, "wb");
		if (writers[r].payload_fp == 0) {
			ok = false;
			break;
		}
	}
	SpMm3Ctx ctx = { writers, args.tp, &ckpt };
	if (ok) {
		ok = Mm3EmitAllTensors(&ctx);
	}
	ok = Mm3FinalizeWriters(writers, args.tp, ok);
	minimax_writers_free(writers, args.tp);
	SpCheckpointDestroy(&ckpt);
	return ok ? 0 : 1;
}

static int32_t PackMinimaxDraft(int32_t argc, char **argv)
{
	return SpCmdPackDflash2(argc, argv);
}

#define SpCmdPackMinimaxM3 PackMinimaxMain
#define SpCmdPackMinimaxM3Dflash2 PackMinimaxDraft
