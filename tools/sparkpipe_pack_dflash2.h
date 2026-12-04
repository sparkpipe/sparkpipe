#pragma once

static const char *SpDflash2SrcKind(SpSrcDtype dtype)
{
    switch (dtype)
    {
        case SP_DTYPE_BF16: return "bf16";
        case SP_DTYPE_F32: return "f32";
        case SP_DTYPE_I64: return "i64";
        case SP_DTYPE_I32: return "i32";
        case SP_DTYPE_U8: return "u8";
        case SP_DTYPE_F8_E4M3: return "fp8_e4m3";
        default: return 0;
    }
}

static const SpTensorMeta *SpDflash2FindFirst(const SpCheckpoint *ckpt, const char *override_name, const char *const *candidates, size_t count, bool required)
{
    size_t i;
    if (override_name != 0)
    {
        const SpTensorMeta *tm = SpFindTensor(ckpt, override_name);
        if (tm == 0) fprintf(stderr, "sparkpipe_pack pack-dflash2: missing tensor %s\n", override_name);
        return tm;
    }
    for (i = 0u; i < count; ++i)
    {
        const SpTensorMeta *tm = SpFindTensor(ckpt, candidates[i]);
        if (tm != 0) return tm;
    }
    if (required) fprintf(stderr, "sparkpipe_pack pack-dflash2: could not auto-detect target tensor (tried %s, ...)\n", candidates[0]);
    return 0;
}

static bool SpDflash2EmitTargetBf16(SpRankWriter *w, const SpCheckpoint *ckpt, const SpTensorMeta *tm, const char *dst_name)
{
    const uint8_t *raw;
    uint32_t shape[SPARK_NAMED_PACK_MAX_SHAPE];
    uint64_t elems = 0u;
    if (tm == 0 || tm->ndim == 0u || !SpTensorShapeSpan(tm, shape, &elems) || elems > (uint64_t)(SIZE_MAX / sizeof(uint16_t)))
        return false;
    raw = ckpt->shards[tm->shard_index].base + tm->data_begin;
    if (tm->dtype == SP_DTYPE_BF16)
        return SpWriterAppendEntry(w, dst_name, "bf16", shape, tm->ndim, raw, (size_t)(tm->data_end - tm->data_begin), false, 0.0f);
    if (tm->dtype == SP_DTYPE_F32 || tm->dtype == SP_DTYPE_F16)
    {
        uint16_t *buf = (uint16_t *)malloc((size_t)elems * sizeof(uint16_t));
        uint64_t i;
        bool ok;
        if (buf == 0) return false;
        for (i = 0u; i < elems; ++i) buf[i] = SpF32ToBf16(SpLoadElementF32(raw, tm->dtype, (size_t)i));
        ok = SpWriterAppendEntry(w, dst_name, "bf16", shape, tm->ndim, buf, (size_t)elems * sizeof(uint16_t), false, 0.0f);
        free(buf);
        return ok;
    }
    fprintf(stderr, "sparkpipe_pack pack-dflash2: unsupported target dtype %s for %s\n", SpSrcDtypeName(tm->dtype), tm->name);
    return false;
}

static bool SpDflash2MakeParentDir(const char *path)
{
    const char *slash = strrchr(path, '/');
    char dir[SP_PATH_CAP];
    size_t len;
    if (slash == 0 || slash == path) return true;
    len = (size_t)(slash - path);
    if (len >= sizeof(dir)) return false;
    memcpy(dir, path, len);
    dir[len] = '\0';
    return SpMakeDirs(dir);
}

static int SpCmdPackDflash2(int argc, char **argv)
{
    static const char *const kEmbedNames[] = {
        "model.language_model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "model.llm.embed.weight",
        "model.embed_tokens.weight",
        "embed_tokens.weight",
        "tok_embeddings.weight"
    };
    static const char *const kHeadNames[] = {
        "lm_head.weight",
        "language_model.lm_head.weight",
        "model.llm.unembed.weight",
        "output.weight"
    };
    const char *draft_dir = 0, *target_dir = 0, *out_path = 0, *embed_name = 0, *head_name = 0;
    char cfg_path[SP_PATH_CAP];
    char *cfg_raw = 0, *cfg_json = 0;
    size_t cfg_len = 0u, jlen = 0u, jcap = 0u, ti;
    SpCheckpoint draft_ckpt, target_ckpt;
    SpRankWriter w;
    bool ok = true;
    int i, nc, nf, np;
    memset(&draft_ckpt, 0, sizeof(draft_ckpt));
    memset(&target_ckpt, 0, sizeof(target_ckpt));
    memset(&w, 0, sizeof(w));
    for (i = 0; i < argc; ++i)
    {
        if ((strcmp(argv[i], "--draft-source") == 0 || strcmp(argv[i], "--source") == 0) && i + 1 < argc) draft_dir = argv[++i];
        else if ((strcmp(argv[i], "--target-source") == 0 || strcmp(argv[i], "--target") == 0) && i + 1 < argc) target_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--embed-name") == 0 && i + 1 < argc) embed_name = argv[++i];
        else if (strcmp(argv[i], "--head-name") == 0 && i + 1 < argc) head_name = argv[++i];
        else { fprintf(stderr, "sparkpipe_pack pack-dflash2: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (draft_dir == 0 || target_dir == 0 || out_path == 0)
    {
        fprintf(stderr, "usage: sparkpipe_pack pack-dflash2 --draft-source <dir> --target-source <dir> --out <pack_path> [--embed-name <t>] [--head-name <t>]\n");
        return 2;
    }
    nc = snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", draft_dir);
    nf = snprintf(w.final_path, sizeof(w.final_path), "%s", out_path);
    np = snprintf(w.payload_path, sizeof(w.payload_path), "%s.payload", out_path);
    if (nc <= 0 || (size_t)nc >= sizeof(cfg_path) ||
        nf <= 0 || (size_t)nf >= sizeof(w.final_path) ||
        np <= 0 || (size_t)np >= sizeof(w.payload_path) ||
        SparkReadEntireFile(cfg_path, &cfg_raw, &cfg_len) != SPARK_STATUS_OK ||
        !SpValidateJsonObject(cfg_raw, cfg_len) ||
        !SpDflash2MakeParentDir(out_path) ||
        !SpCheckpointLoad(draft_dir, &draft_ckpt) ||
        !SpCheckpointLoad(target_dir, &target_ckpt))
    {
        free(cfg_raw); SpCheckpointDestroy(&draft_ckpt); SpCheckpointDestroy(&target_ckpt);
        return 1;
    }
    w.payload_fp = fopen(w.payload_path, "wb");
    ok = (w.payload_fp != 0);
    for (ti = 0u; ok && ti < draft_ckpt.tensor_count; ++ti)
    {
        const SpTensorMeta *tm = &draft_ckpt.tensors[ti];
        const uint8_t *raw = draft_ckpt.shards[tm->shard_index].base + tm->data_begin;
        const char *kind = SpDflash2SrcKind(tm->dtype);
        uint32_t shape[SPARK_NAMED_PACK_MAX_SHAPE];
        if (kind == 0 || !SpTensorShapeSpan(tm, shape, 0))
        {
            fprintf(stderr, "sparkpipe_pack pack-dflash2: unsupported draft tensor %s dtype=%s ndim=%u\n",
                tm->name, SpSrcDtypeName(tm->dtype), tm->ndim);
            ok = false; break;
        }
        ok = SpWriterAppendEntry(&w, tm->name, kind, shape, tm->ndim, raw, (size_t)(tm->data_end - tm->data_begin), false, 0.0f);
    }
    if (ok)
    {
        const SpTensorMeta *emb = SpDflash2FindFirst(&target_ckpt, embed_name, kEmbedNames, sizeof(kEmbedNames) / sizeof(kEmbedNames[0]), true);
        const SpTensorMeta *head = SpDflash2FindFirst(&target_ckpt, head_name, kHeadNames, sizeof(kHeadNames) / sizeof(kHeadNames[0]), head_name != 0);
        if (head == 0 && head_name == 0) head = emb;
        ok = (emb != 0 && head != 0) &&
             SpDflash2EmitTargetBf16(&w, &target_ckpt, emb, "target.embed") &&
             SpDflash2EmitTargetBf16(&w, &target_ckpt, head, "target.head");
    }
    if (ok)
    {
        ok = SpAppendStr(&cfg_json, &jlen, &jcap, "\"checkpoint_config\":") &&
             SpAppendStr(&cfg_json, &jlen, &jcap, cfg_raw) &&
             SpWriterFinalizeJson(&w, cfg_json, "bf16");
        if (ok) printf("WROTE %s tensors=%zu\n", w.final_path, w.entry_count);
    }
    if (!ok) SpWriterCleanupPayload(&w);
    free(cfg_json); free(cfg_raw); free(w.entries);
    SpCheckpointDestroy(&target_ckpt); SpCheckpointDestroy(&draft_ckpt);
    return ok ? 0 : 1;
}
