#pragma once

static bool NsigHasArch(const SparkJsonDocument *doc, int32_t root)
{
    int32_t arch = SparkJsonFindObjectMember(doc, root, "architectures");
    if (arch < 0) {
        return false;
    }
    uint32_t n = SparkJsonGetArrayElementCount(doc, arch);
    for (uint32_t i = 0u; i < n; ++i) {
        int32_t el = SparkJsonGetArrayElement(doc, arch, (int32_t)i);
        if (el >= 0 && SparkJsonStringEquals(doc, el, "NemotronLabsSigmaModel")) {
            return true;
        }
    }
    return false;
}

static bool SpNsigIsConfig(const char *cfg_raw, size_t cfg_len)
{
    SparkJsonDocument doc;
    memset(&doc, 0, sizeof(doc));
    if (cfg_raw == 0 || cfg_len == 0u) {
        return false;
    }
    if (SparkJsonParseText(cfg_raw, cfg_len, &doc) != SPARK_STATUS_OK) {
        return false;
    }
    int32_t root = SparkJsonGetRootToken(&doc);
    int32_t tok = SparkJsonFindObjectMember(&doc, root, "model_type");
    bool matched = (tok >= 0 && SparkJsonStringEquals(&doc, tok, "nemotron_labs_sigma")) ||
        NsigHasArch(&doc, root);
    SparkJsonDocumentDestroy(&doc);
    return matched;
}

static bool SpNsigIsSourceDir(const char *source_dir)
{
    char cfg_path[SP_PATH_CAP];
    char *cfg_raw = 0;
    size_t cfg_len = 0u;
    bool matched = false;
    if (source_dir == 0) {
        return false;
    }
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", source_dir);
    if (SparkReadEntireFile(cfg_path, &cfg_raw, &cfg_len) == SPARK_STATUS_OK) {
        matched = SpNsigIsConfig(cfg_raw, cfg_len);
    }
    free(cfg_raw);
    return matched;
}

static bool NsigNormalizeRow(const uint8_t *raw, SpSrcDtype dtype, float *row, uint32_t cols,
    size_t row_base)
{
    double sq = 0.0;
    for (uint32_t c = 0u; c < cols; ++c) {
        float v = SpLoadElementF32(raw, dtype, row_base + c);
        if (!isfinite(v)) {
            return false;
        }
        row[c] = v;
        sq += (double)v * (double)v;
    }
    double inv = 1.0 / (sqrt(sq) + 1.0e-8);
    for (uint32_t c = 0u; c < cols; ++c) {
        row[c] = (float)((double)row[c] * inv);
    }
    return true;
}

static bool SpNsigEmitUnitEmbed(SpRankWriter *w, const SpCheckpoint *ckpt, const SpTensorMeta *tm)
{
    uint32_t shape[SPARK_NAMED_PACK_MAX_SHAPE];
    uint64_t elems64 = 0u;
    if (!SpTensorShapeSpan(tm, shape, &elems64) || tm->ndim != 2u) {
        return false;
    }
    if (tm->shape[0] == 0u || tm->shape[1] == 0u ||
        elems64 > (uint64_t)(SIZE_MAX / sizeof(float))) {
        return false;
    }
    const uint8_t *raw = SpTensorTypedRaw(ckpt, tm, elems64, false);
    if (raw == 0) {
        return false;
    }
    uint32_t rows = shape[0];
    uint32_t cols = shape[1];
    size_t elems = (size_t)elems64;
    float *buf = (float *)malloc(elems * sizeof(float));
    if (buf == 0) {
        return false;
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        if (!NsigNormalizeRow(raw, tm->dtype, buf + (size_t)r * cols, cols, (size_t)r * cols)) {
            free(buf);
            return false;
        }
    }
    bool ok = SpWriterAppendEntry(w, "replaid_embedding_matrix.matrix", "f32",
        shape, 2u, buf, elems * sizeof(float), false, 0.0f);
    free(buf);
    return ok;
}

static bool SpNsigEmitGammaBounds(SpRankWriter *w, const SpCheckpoint *ckpt)
{
    const SpTensorMeta *ep = SpFindTensor(ckpt, "gamma_bounds.endpoint_values");
    float vals[2] = { -3.0f, 6.0f };
    uint32_t shape[1] = { 2u };
    if (ep != 0) {
        const uint8_t *raw = SpTensorTypedRaw(ckpt, ep, 2u, false);
        if (raw == 0) {
            return false;
        }
        vals[0] = SpLoadElementF32(raw, ep->dtype, 0u);
        vals[1] = SpLoadElementF32(raw, ep->dtype, 1u);
        if (!isfinite(vals[0]) || !isfinite(vals[1])) {
            return false;
        }
    } else {
        const SpTensorMeta *g0 = SpFindTensor(ckpt, "gamma_bounds.gamma_0");
        const SpTensorMeta *g1 = SpFindTensor(ckpt, "gamma_bounds.gamma_1");
        if (!SpLoadScalarF32(ckpt, g0, &vals[0]) || !SpLoadScalarF32(ckpt, g1, &vals[1])) {
            fprintf(stderr, "sparkpipe_pack nemotron_sigma: missing or invalid gamma_bounds\n");
            return false;
        }
    }
    return SpWriterAppendEntry(w, "gamma_bounds.endpoint_values", "f32",
        shape, 1u, vals, sizeof(vals), false, 0.0f);
}

static const char *NsigDtypeKind(SpSrcDtype dtype)
{
    if (dtype == SP_DTYPE_BF16) {
        return "bf16";
    }
    if (dtype == SP_DTYPE_F32) {
        return "f32";
    }
    return dtype == SP_DTYPE_I64 ? "i64" : 0;
}

static bool SpNsigEmitTensor(SpRankWriter *w, const SpCheckpoint *ckpt, const SpTensorMeta *tm)
{
    const uint8_t *raw = ckpt->shards[tm->shard_index].base + tm->data_begin;
    uint32_t shape[SPARK_NAMED_PACK_MAX_SHAPE];
    if (strcmp(tm->name, "replaid_embedding_matrix.matrix") == 0) {
        return SpNsigEmitUnitEmbed(w, ckpt, tm);
    }
    if (strcmp(tm->name, "gamma_bounds.endpoint_values") == 0 ||
        strcmp(tm->name, "gamma_bounds.gamma_0") == 0 ||
        strcmp(tm->name, "gamma_bounds.gamma_1") == 0) {
        return true;
    }
    const char *kind = NsigDtypeKind(tm->dtype);
    if (kind == 0 || !SpTensorShapeSpan(tm, shape, 0)) {
        return false;
    }
    size_t bytes = (size_t)(tm->data_end - tm->data_begin);
    return SpWriterAppendEntry(w, tm->name, kind, shape, tm->ndim, raw, bytes, false, 0.0f);
}

static bool NsigHasPackExt(const char *path)
{
    size_t n = strlen(path);
    if (n >= sizeof(".sp") - 1u && strcmp(path + n - (sizeof(".sp") - 1u), ".sp") == 0) {
        return true;
    }
    if (n >= sizeof(".pack") - 1u && strcmp(path + n - (sizeof(".pack") - 1u), ".pack") == 0) {
        return true;
    }
    return false;
}

static bool NsigBuildOutPaths(SpRankWriter *w, const char *out_arg, const char *pack_name)
{
    int32_t nf;
    int32_t np;
    if (NsigHasPackExt(out_arg)) {
        nf = (int32_t)snprintf(w->final_path, sizeof(w->final_path), "%s", out_arg);
        np = (int32_t)snprintf(w->payload_path, sizeof(w->payload_path), "%s.payload", out_arg);
    } else {
        if (!SpMakeDirs(out_arg)) {
            return false;
        }
        nf = (int32_t)snprintf(w->final_path, sizeof(w->final_path),
            "%s/%s.bf16.tp1.rank0.sp", out_arg, pack_name);
        np = (int32_t)snprintf(w->payload_path, sizeof(w->payload_path),
            "%s/%s.bf16.tp1.rank0.sp.payload", out_arg, pack_name);
    }
    return nf > 0 && (size_t)nf < sizeof(w->final_path) &&
        np > 0 && (size_t)np < sizeof(w->payload_path);
}

static bool NsigWriteAllTensors(SpRankWriter *w, const SpCheckpoint *ckpt)
{
    bool has_unit_emb = false;
    for (size_t ti = 0u; ti < ckpt->tensor_count; ++ti) {
        if (strcmp(ckpt->tensors[ti].name, "replaid_embedding_matrix.matrix") == 0) {
            has_unit_emb = true;
        }
        if (!SpNsigEmitTensor(w, ckpt, &ckpt->tensors[ti])) {
            return false;
        }
    }
    if (!has_unit_emb) {
        fprintf(stderr, "sparkpipe_pack nemotron_sigma: missing replaid_embedding_matrix.matrix\n");
        return false;
    }
    return SpNsigEmitGammaBounds(w, ckpt);
}

static bool NsigFinalizePack(SpRankWriter *w, const char *cfg_raw)
{
    char *cfg_wrap = 0;
    size_t wlen = 0u;
    size_t wcap = 0u;
    bool ok = SpAppendStr(&cfg_wrap, &wlen, &wcap, "{\"checkpoint_config\":") &&
        SpAppendStr(&cfg_wrap, &wlen, &wcap, cfg_raw) &&
        SpAppendStr(&cfg_wrap, &wlen, &wcap, "}") &&
        SpWriterFinalizeWithConfig(w, cfg_wrap, SP_CODEC_BF16);
    free(cfg_wrap);
    return ok;
}

static int32_t SpPackNemotronSigma(const char *source_dir, const char *out_arg,
    const char *pack_name)
{
    char cfg_path[SP_PATH_CAP];
    char *cfg_raw = 0;
    size_t cfg_len = 0u;
    SpCheckpoint ckpt;
    SpRankWriter w;
    memset(&ckpt, 0, sizeof(ckpt));
    memset(&w, 0, sizeof(w));
    int32_t nc = (int32_t)snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", source_dir);
    if (nc <= 0 || (size_t)nc >= sizeof(cfg_path) ||
        SparkReadEntireFile(cfg_path, &cfg_raw, &cfg_len) != SPARK_STATUS_OK ||
        !SpNsigIsConfig(cfg_raw, cfg_len)) {
        fprintf(stderr, "sparkpipe_pack nemotron_sigma: %s is not a nemotron_labs_sigma config\n",
            cfg_path);
        free(cfg_raw);
        return 1;
    }
    if (!SpCheckpointLoad(source_dir, &ckpt) || !NsigBuildOutPaths(&w, out_arg, pack_name)) {
        free(cfg_raw);
        SpCheckpointDestroy(&ckpt);
        return 1;
    }
    w.payload_fp = fopen(w.payload_path, "wb");
    bool ok = (w.payload_fp != 0) &&
        NsigWriteAllTensors(&w, &ckpt) &&
        NsigFinalizePack(&w, cfg_raw);
    if (!ok) {
        SpWriterCleanupPayload(&w);
    } else {
        printf("WROTE %s tensors=%zu\n", w.final_path, w.entry_count);
    }
    free(cfg_raw);
    free(w.entries);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}

static int32_t SpCmdPackNemotronSigma(int32_t argc, char **argv)
{
    const char *source_dir = 0;
    const char *out_arg = 0;
    const char *pack_name = "nemotron_sigma";
    for (int32_t i = 0; i < argc; ++i) {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) {
            ++i;
            source_dir = argv[i];
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            ++i;
            out_arg = argv[i];
        } else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) {
            ++i;
            pack_name = argv[i];
        } else {
            fprintf(stderr, "sparkpipe_pack pack-nemotron-sigma: unexpected argument %s\n", argv[i]);
            return 2;
        }
    }
    if (source_dir == 0 || out_arg == 0 || !SpIsSafeName(pack_name)) {
        fprintf(stderr,
            "usage: sparkpipe_pack pack-nemotron-sigma --source <dir> --out <dir|pack> [--name <prefix>]\n");
        return 2;
    }
    return SpPackNemotronSigma(source_dir, out_arg, pack_name);
}
