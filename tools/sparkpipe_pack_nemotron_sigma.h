#pragma once

static bool SpNsigIsConfig(const char *cfg_raw, size_t cfg_len)
{
    SparkJsonDocument doc;
    int32_t root, tok;
    bool matched = false;
    memset(&doc, 0, sizeof(doc));
    if (cfg_raw == 0 || cfg_len == 0u || SparkJsonParseText(cfg_raw, cfg_len, &doc) != SPARK_STATUS_OK) return false;
    root = SparkJsonGetRootToken(&doc);
    tok = SparkJsonFindObjectMember(&doc, root, "model_type");
    if (tok >= 0 && SparkJsonStringEquals(&doc, tok, "nemotron_labs_sigma")) matched = true;
    if (!matched)
    {
        int32_t arch = SparkJsonFindObjectMember(&doc, root, "architectures");
        if (arch >= 0)
        {
            uint32_t n = SparkJsonGetArrayElementCount(&doc, arch), i;
            for (i = 0u; i < n; ++i)
            {
                int32_t el = SparkJsonGetArrayElement(&doc, arch, (int32_t)i);
                if (el >= 0 && SparkJsonStringEquals(&doc, el, "NemotronLabsSigmaModel")) { matched = true; break; }
            }
        }
    }
    SparkJsonDocumentDestroy(&doc);
    return matched;
}

static bool SpNsigIsSourceDir(const char *source_dir)
{
    char cfg_path[SP_PATH_CAP];
    char *cfg_raw = 0;
    size_t cfg_len = 0u;
    bool matched = false;
    if (source_dir == 0) return false;
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", source_dir);
    if (SparkReadEntireFile(cfg_path, &cfg_raw, &cfg_len) == SPARK_STATUS_OK)
    {
        matched = SpNsigIsConfig(cfg_raw, cfg_len);
    }
    free(cfg_raw);
    return matched;
}

static const SpTensorMeta *SpNsigFind(const SpCheckpoint *ckpt, const char *name)
{
    size_t i;
    for (i = 0u; i < ckpt->tensor_count; ++i)
    {
        if (strcmp(ckpt->tensors[i].name, name) == 0) return &ckpt->tensors[i];
    }
    return 0;
}

static bool SpNsigEmitUnitEmbed(SpRankWriter *w, const SpCheckpoint *ckpt, const SpTensorMeta *tm)
{
    const uint8_t *raw;
    uint32_t rows, cols, r, c;
    uint32_t shape[2];
    size_t elems;
    float *buf;
    bool ok;
    if (tm == 0 || tm->ndim != 2u || tm->shape[0] == 0u || tm->shape[1] == 0u) return false;
    rows = (uint32_t)tm->shape[0];
    cols = (uint32_t)tm->shape[1];
    elems = (size_t)rows * (size_t)cols;
    buf = (float *)malloc(elems * sizeof(float));
    if (buf == 0) return false;
    raw = ckpt->shards[tm->shard_index].base + tm->data_begin;
    for (r = 0u; r < rows; ++r)
    {
        double sq = 0.0;
        double inv;
        for (c = 0u; c < cols; ++c)
        {
            float v = SpLoadElementF32(raw, tm->dtype, (size_t)r * (size_t)cols + (size_t)c);
            buf[(size_t)r * (size_t)cols + (size_t)c] = v;
            sq += (double)v * (double)v;
        }
        inv = 1.0 / (sqrt(sq) + 1.0e-8);
        for (c = 0u; c < cols; ++c)
        {
            buf[(size_t)r * (size_t)cols + (size_t)c] = (float)((double)buf[(size_t)r * (size_t)cols + (size_t)c] * inv);
        }
    }
    shape[0] = rows;
    shape[1] = cols;
    ok = SpWriterAppendEntry(w, "replaid_embedding_matrix.matrix", "f32", shape, 2u, buf, elems * sizeof(float), false, 0.0f);
    free(buf);
    return ok;
}

static bool SpNsigEmitGammaBounds(SpRankWriter *w, const SpCheckpoint *ckpt)
{
    const SpTensorMeta *ep = SpNsigFind(ckpt, "gamma_bounds.endpoint_values");
    float vals[2] = { -3.0f, 6.0f };
    uint32_t shape[1] = { 2u };
    if (ep != 0)
    {
        const uint8_t *raw = ckpt->shards[ep->shard_index].base + ep->data_begin;
        if ((ep->data_end - ep->data_begin) < sizeof(vals) && ep->dtype == SP_DTYPE_F32) return false;
        vals[0] = SpLoadElementF32(raw, ep->dtype, 0u);
        vals[1] = SpLoadElementF32(raw, ep->dtype, 1u);
    }
    else
    {
        const SpTensorMeta *g0 = SpNsigFind(ckpt, "gamma_bounds.gamma_0");
        const SpTensorMeta *g1 = SpNsigFind(ckpt, "gamma_bounds.gamma_1");
        if (g0 == 0 || g1 == 0)
        {
            fprintf(stderr, "sparkpipe_pack nemotron_sigma: missing gamma_bounds\n");
            return false;
        }
        vals[0] = SpLoadElementF32(ckpt->shards[g0->shard_index].base + g0->data_begin, g0->dtype, 0u);
        vals[1] = SpLoadElementF32(ckpt->shards[g1->shard_index].base + g1->data_begin, g1->dtype, 0u);
    }
    return SpWriterAppendEntry(w, "gamma_bounds.endpoint_values", "f32", shape, 1u, vals, sizeof(vals), false, 0.0f);
}

static bool SpNsigEmitTensor(SpRankWriter *w, const SpCheckpoint *ckpt, const SpTensorMeta *tm)
{
    const uint8_t *raw = ckpt->shards[tm->shard_index].base + tm->data_begin;
    uint32_t shape[SPARK_NAMED_PACK_MAX_SHAPE], d;
    const char *kind;
    if (strcmp(tm->name, "replaid_embedding_matrix.matrix") == 0) return SpNsigEmitUnitEmbed(w, ckpt, tm);
    if (strcmp(tm->name, "gamma_bounds.endpoint_values") == 0 ||
        strcmp(tm->name, "gamma_bounds.gamma_0") == 0 ||
        strcmp(tm->name, "gamma_bounds.gamma_1") == 0) return true;
    if (tm->ndim > SPARK_NAMED_PACK_MAX_SHAPE) return false;
    for (d = 0u; d < tm->ndim; ++d) shape[d] = (uint32_t)tm->shape[d];
    if (tm->dtype == SP_DTYPE_BF16) kind = "bf16";
    else if (tm->dtype == SP_DTYPE_F32) kind = "f32";
    else if (tm->dtype == SP_DTYPE_I64) kind = "i64";
    else return false;
    return SpWriterAppendEntry(w, tm->name, kind, shape, tm->ndim, raw, (size_t)(tm->data_end - tm->data_begin), false, 0.0f);
}

static bool SpNsigPathHasPackExt(const char *path)
{
    size_t n = strlen(path);
    if (n >= sizeof(".sp") - 1u && strcmp(path + n - (sizeof(".sp") - 1u), ".sp") == 0) return true;
    if (n >= sizeof(".pack") - 1u && strcmp(path + n - (sizeof(".pack") - 1u), ".pack") == 0) return true;
    return false;
}

static bool SpNsigWriteDenseExperts(const char *pack_path)
{
    char exp_path[SP_PATH_CAP + 16u];
    uint8_t hdr[16];
    SpWriteU32Le(hdr, 0x58504557u);
    SpWriteU32Le(hdr + sizeof(uint32_t), 2u);
    SpWriteU32Le(hdr + sizeof(uint32_t) * 2u, 0u);
    SpWriteU32Le(hdr + sizeof(uint32_t) * 3u, 0u);
    snprintf(exp_path, sizeof(exp_path), "%s.experts", pack_path);
    return SparkWriteEntireFile(exp_path, hdr, sizeof(hdr)) == SPARK_STATUS_OK;
}

static int SpPackNemotronSigma(const char *source_dir, const char *out_arg, const char *pack_name)
{
    char cfg_path[SP_PATH_CAP], *cfg_raw = 0, *cfg_wrap = 0;
    size_t cfg_len = 0u, wlen = 0u, wcap = 0u, ti;
    SpCheckpoint ckpt;
    SpRankWriter w;
    bool has_unit_emb = false, ok = true;
    memset(&ckpt, 0, sizeof(ckpt));
    memset(&w, 0, sizeof(w));
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", source_dir);
    if (SparkReadEntireFile(cfg_path, &cfg_raw, &cfg_len) != SPARK_STATUS_OK || !SpNsigIsConfig(cfg_raw, cfg_len))
    {
        fprintf(stderr, "sparkpipe_pack nemotron_sigma: %s is not a nemotron_labs_sigma config\n", cfg_path);
        free(cfg_raw);
        return 1;
    }
    if (!SpCheckpointLoad(source_dir, &ckpt)) { free(cfg_raw); return 1; }
    if (SpNsigPathHasPackExt(out_arg))
    {
        snprintf(w.final_path, sizeof(w.final_path), "%s", out_arg);
        snprintf(w.payload_path, sizeof(w.payload_path), "%s.payload", out_arg);
    }
    else
    {
        if (!SpMakeDirs(out_arg)) { free(cfg_raw); SpCheckpointDestroy(&ckpt); return 1; }
        snprintf(w.final_path, sizeof(w.final_path), "%s/%s.bf16.tp1.rank0.sp", out_arg, pack_name);
        snprintf(w.payload_path, sizeof(w.payload_path), "%s/%s.bf16.tp1.rank0.sp.payload", out_arg, pack_name);
    }
    w.payload_fp = fopen(w.payload_path, "wb");
    ok = (w.payload_fp != 0);
    for (ti = 0u; ok && ti < ckpt.tensor_count; ++ti)
    {
        if (strcmp(ckpt.tensors[ti].name, "replaid_embedding_matrix.matrix") == 0) has_unit_emb = true;
        ok = SpNsigEmitTensor(&w, &ckpt, &ckpt.tensors[ti]);
    }
    if (ok && !has_unit_emb)
    {
        fprintf(stderr, "sparkpipe_pack nemotron_sigma: missing replaid_embedding_matrix.matrix\n");
        ok = false;
    }
    if (ok) ok = SpNsigEmitGammaBounds(&w, &ckpt);
    if (ok)
    {
        ok = SpAppendStr(&cfg_wrap, &wlen, &wcap, "{\"checkpoint_config\":") &&
             SpAppendStr(&cfg_wrap, &wlen, &wcap, cfg_raw) &&
             SpAppendStr(&cfg_wrap, &wlen, &wcap, "}");
    }
    if (ok) ok = SpWriterFinalizeWithConfig(&w, cfg_wrap, SP_CODEC_BF16) && SpNsigWriteDenseExperts(w.final_path);
    else SpWriterCleanupPayload(&w);
    if (ok) printf("WROTE %s tensors=%zu\n", w.final_path, w.entry_count);
    free(cfg_wrap);
    free(cfg_raw);
    free(w.entries);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}

static int SpCmdPackNemotronSigma(int argc, char **argv)
{
    const char *source_dir = 0, *out_arg = 0, *pack_name = "nemotron_sigma";
    int i;
    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_arg = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) pack_name = argv[++i];
        else { fprintf(stderr, "sparkpipe_pack pack-nemotron-sigma: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (source_dir == 0 || out_arg == 0 || !SpIsSafeName(pack_name))
    {
        fprintf(stderr, "usage: sparkpipe_pack pack-nemotron-sigma --source <dir> --out <dir|pack> [--name <prefix>]\n");
        return 2;
    }
    return SpPackNemotronSigma(source_dir, out_arg, pack_name);
}
