#pragma once

typedef struct NsigPackCtx {
    SpCheckpoint ckpt;
    SpRankWriter w;
    float *embed_buf;
    char *wrap_cfg;
} NsigPackCtx;

static bool NsigHasArch(const SparkJsonDocument *doc, int32_t root)
{
    int32_t arch = SparkJsonFindObjectMember(doc, root, "architectures");
    if (arch < 0)
        return false;
    uint32_t n = SparkJsonGetArrayElementCount(doc, arch);
    for (uint32_t i = 0u; i < n; ++i) {
        int32_t el = SparkJsonGetArrayElement(doc, arch, (int32_t)i);
        if (el >= 0 && SparkJsonStringEquals(doc, el, "NemotronLabsSigmaModel"))
            return true;
    }
    return false;
}

static bool NsigDocMatches(const SparkJsonDocument *doc)
{
    int32_t root = SparkJsonGetRootToken(doc);
    int32_t tok = SparkJsonFindObjectMember(doc, root, "model_type");
    return (tok >= 0 && SparkJsonStringEquals(doc, tok, "nemotron_labs_sigma")) || NsigHasArch(doc, root);
}

static bool SpNsigIsConfig(const char *cfg_raw, size_t cfg_len)
{
    SparkJsonDocument doc = {0};
    if (!cfg_raw || !cfg_len || SparkJsonParseText(cfg_raw, cfg_len, &doc) != SPARK_STATUS_OK)
        return false;
    bool ok = NsigDocMatches(&doc);
    SparkJsonDocumentDestroy(&doc);
    return ok;
}

static bool SpNsigIsSourceDir(const char *source_dir)
{
    char cfg_path[SP_PATH_CAP];
    SparkJsonDocument doc = {0};
    if (!source_dir)
        return false;
    int32_t n = (int32_t)snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", source_dir);
    if (n <= 0 || (size_t)n >= sizeof(cfg_path) || SparkJsonLoadFile(cfg_path, &doc) != SPARK_STATUS_OK)
        return false;
    bool ok = NsigDocMatches(&doc);
    SparkJsonDocumentDestroy(&doc);
    return ok;
}

static bool NsigNormalizeRow(const uint8_t *raw, SpSrcDtype dtype, float *row, uint32_t cols, size_t base)
{
    double sq = 0.0;
    for (uint32_t c = 0u; c < cols; ++c) {
        float v = SpLoadElementF32(raw, dtype, base + c);
        if (!isfinite(v))
            return false;
        row[c] = v;
        sq += (double)v * (double)v;
    }
    double inv = 1.0 / (sqrt(sq) + 1.0e-8);
    for (uint32_t c = 0u; c < cols; ++c)
        row[c] = (float)((double)row[c] * inv);
    return true;
}

static bool NsigBuildOutPaths(SpRankWriter *w, const char *out_arg, const char *pack_name)
{
    size_t n = strlen(out_arg);
    bool is_file = (n >= 3u && !strcmp(out_arg + n - 3u, ".sp")) || (n >= 5u && !strcmp(out_arg + n - 5u, ".pack"));
    int32_t nf, np;
    if (is_file) {
        nf = (int32_t)snprintf(w->final_path, sizeof(w->final_path), "%s", out_arg);
        np = (int32_t)snprintf(w->payload_path, sizeof(w->payload_path), "%s.payload", out_arg);
    } else {
        if (!SpMakeDirs(out_arg))
            return false;
        nf = (int32_t)snprintf(w->final_path, sizeof(w->final_path), "%s/%s.bf16.tp1.rank0.sp", out_arg, pack_name);
        np = (int32_t)snprintf(w->payload_path, sizeof(w->payload_path),
            "%s/%s.bf16.tp1.rank0.sp.payload", out_arg, pack_name);
    }
    return nf > 0 && (size_t)nf < sizeof(w->final_path) && np > 0 && (size_t)np < sizeof(w->payload_path);
}

static void nsig_ctx_destroy(NsigPackCtx *ctx)
{
    if (!ctx)
        return;
    if (ctx->w.payload_fp)
        SpWriterCleanupPayload(&ctx->w);
    free(ctx->embed_buf);
    free(ctx->w.entries);
    SpCheckpointDestroy(&ctx->ckpt);
    *ctx = (NsigPackCtx){0};
}

static bool nsig_alloc_slab(NsigPackCtx *ctx, const char *cfg_raw, size_t cfg_len)
{
    static const char pfx[] = "{\"checkpoint_config\":";
    const SpTensorMeta *tm = SpFindTensor(&ctx->ckpt, "replaid_embedding_matrix.matrix");
    uint32_t shape[SPARK_NAMED_PACK_MAX_SHAPE];
    uint64_t elems64 = 0u;
    if (!tm) {
        fprintf(stderr, "sparkpipe_pack nemotron_sigma: missing replaid_embedding_matrix.matrix\n");
        return false;
    }
    if (!SpTensorShapeSpan(tm, shape, &elems64) || tm->ndim != 2u || !shape[0] || !shape[1])
        return false;
    if (elems64 > (uint64_t)((SIZE_MAX - cfg_len - 64u) / sizeof(float)))
        return false;
    size_t ebytes = (size_t)elems64 * sizeof(float);
    size_t plen = sizeof(pfx) - 1u;
    uint8_t *slab = (uint8_t *)malloc(ebytes + plen + cfg_len + 2u);
    if (!slab)
        return false;
    char *wrap = (char *)(slab + ebytes);
    memcpy(wrap, pfx, plen);
    memcpy(wrap + plen, cfg_raw, cfg_len);
    wrap[plen + cfg_len] = '}';
    wrap[plen + cfg_len + 1u] = '\0';
    ctx->embed_buf = (float *)(void *)slab;
    ctx->wrap_cfg = wrap;
    return true;
}

static bool nsig_ctx_init(NsigPackCtx *ctx, const char *source_dir, const char *out_arg, const char *pack_name)
{
    char cfg_path[SP_PATH_CAP], *cfg_raw = 0;
    size_t cfg_len = 0u;
    *ctx = (NsigPackCtx){0};
    int32_t nc = (int32_t)snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", source_dir);
    if (nc <= 0 || (size_t)nc >= sizeof(cfg_path) ||
        SparkReadEntireFile(cfg_path, &cfg_raw, &cfg_len) != SPARK_STATUS_OK || !SpNsigIsConfig(cfg_raw, cfg_len)) {
        fprintf(stderr, "sparkpipe_pack nemotron_sigma: %s is not a nemotron_labs_sigma config\n", cfg_path);
        free(cfg_raw);
        return false;
    }
    bool ok = SpCheckpointLoad(source_dir, &ctx->ckpt) &&
        nsig_alloc_slab(ctx, cfg_raw, cfg_len) &&
        NsigBuildOutPaths(&ctx->w, out_arg, pack_name);
    free(cfg_raw);
    if (ok) {
        ctx->w.payload_fp = fopen(ctx->w.payload_path, "wb");
        ok = ctx->w.payload_fp != 0;
    }
    if (!ok)
        nsig_ctx_destroy(ctx);
    return ok;
}

static bool SpNsigEmitUnitEmbed(SpRankWriter *w, const SpCheckpoint *ckpt, const SpTensorMeta *tm, float *buf)
{
    uint32_t shape[SPARK_NAMED_PACK_MAX_SHAPE];
    uint64_t elems64 = 0u;
    if (!buf || !SpTensorShapeSpan(tm, shape, &elems64) || tm->ndim != 2u)
        return false;
    const uint8_t *raw = SpTensorTypedRaw(ckpt, tm, elems64, false);
    if (!raw)
        return false;
    for (uint32_t r = 0u; r < shape[0]; ++r) {
        size_t off = (size_t)r * shape[1];
        if (!NsigNormalizeRow(raw, tm->dtype, buf + off, shape[1], off))
            return false;
    }
    return SpWriterAppendEntry(
        w, "replaid_embedding_matrix.matrix", "f32", shape, 2u, buf, (size_t)elems64 * sizeof(float), false, 0.0f);
}

static bool SpNsigEmitGammaBounds(SpRankWriter *w, const SpCheckpoint *ckpt)
{
    const SpTensorMeta *ep = SpFindTensor(ckpt, "gamma_bounds.endpoint_values");
    float vals[2] = { -3.0f, 6.0f };
    uint32_t shape[1] = { 2u };
    if (ep) {
        const uint8_t *raw = SpTensorTypedRaw(ckpt, ep, 2u, false);
        if (!raw)
            return false;
        vals[0] = SpLoadElementF32(raw, ep->dtype, 0u);
        vals[1] = SpLoadElementF32(raw, ep->dtype, 1u);
        if (!isfinite(vals[0]) || !isfinite(vals[1]))
            return false;
    } else if (!SpLoadScalarF32(ckpt, SpFindTensor(ckpt, "gamma_bounds.gamma_0"), &vals[0]) ||
               !SpLoadScalarF32(ckpt, SpFindTensor(ckpt, "gamma_bounds.gamma_1"), &vals[1])) {
        fprintf(stderr, "sparkpipe_pack nemotron_sigma: missing or invalid gamma_bounds\n");
        return false;
    }
    return SpWriterAppendEntry(w, "gamma_bounds.endpoint_values", "f32", shape, 1u, vals, sizeof(vals), false, 0.0f);
}

static bool SpNsigEmitTensor(SpRankWriter *w, const SpCheckpoint *ckpt, const SpTensorMeta *tm, float *embed_buf)
{
    uint32_t shape[SPARK_NAMED_PACK_MAX_SHAPE];
    if (!strcmp(tm->name, "replaid_embedding_matrix.matrix"))
        return SpNsigEmitUnitEmbed(w, ckpt, tm, embed_buf);
    if (!strcmp(tm->name, "gamma_bounds.endpoint_values") ||
        !strcmp(tm->name, "gamma_bounds.gamma_0") || !strcmp(tm->name, "gamma_bounds.gamma_1"))
        return true;
    const char *kind = tm->dtype == SP_DTYPE_BF16 ? "bf16" : (tm->dtype == SP_DTYPE_F32 ? "f32" :
        (tm->dtype == SP_DTYPE_I64 ? "i64" : 0));
    if (!kind || !SpTensorShapeSpan(tm, shape, 0))
        return false;
    return SpWriterAppendEntry(w, tm->name, kind, shape, tm->ndim,
        ckpt->shards[tm->shard_index].base + tm->data_begin, (size_t)(tm->data_end - tm->data_begin), false, 0.0f);
}

static bool NsigWriteAllTensors(SpRankWriter *w, const SpCheckpoint *ckpt, float *embed_buf)
{
    for (size_t ti = 0u; ti < ckpt->tensor_count; ++ti) {
        if (!SpNsigEmitTensor(w, ckpt, &ckpt->tensors[ti], embed_buf))
            return false;
    }
    return SpNsigEmitGammaBounds(w, ckpt);
}

static int32_t SpPackNemotronSigma(const char *source_dir, const char *out_arg, const char *pack_name)
{
    NsigPackCtx ctx;
    if (!nsig_ctx_init(&ctx, source_dir, out_arg, pack_name))
        return 1;
    bool ok = NsigWriteAllTensors(&ctx.w, &ctx.ckpt, ctx.embed_buf) &&
        SpWriterFinalizeWithConfig(&ctx.w, ctx.wrap_cfg, SP_CODEC_BF16);
    if (!ok)
        SpWriterCleanupPayload(&ctx.w);
    else
        printf("WROTE %s tensors=%zu\n", ctx.w.final_path, ctx.w.entry_count);
    nsig_ctx_destroy(&ctx);
    return ok ? 0 : 1;
}

static int32_t SpCmdPackNemotronSigma(int32_t argc, char **argv)
{
    const char *source_dir = 0, *out_arg = 0, *pack_name = "nemotron_sigma";
    for (int32_t i = 0; i < argc; ++i) {
        if (!strcmp(argv[i], "--source") && i + 1 < argc)
            source_dir = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc)
            out_arg = argv[++i];
        else if (!strcmp(argv[i], "--name") && i + 1 < argc)
            pack_name = argv[++i];
        else {
            fprintf(stderr, "sparkpipe_pack pack-nemotron-sigma: unexpected argument %s\n", argv[i]);
            return 2;
        }
    }
    if (!source_dir || !out_arg || !SpIsSafeName(pack_name)) {
        fprintf(stderr,
            "usage: sparkpipe_pack pack-nemotron-sigma --source <dir> --out <dir|pack> [--name <prefix>]\n");
        return 2;
    }
    return SpPackNemotronSigma(source_dir, out_arg, pack_name);
}
