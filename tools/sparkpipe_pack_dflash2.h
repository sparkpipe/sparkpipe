#pragma once

#include "sparkpipe_pack_arena.h"

static SpPackArena g_dflash2_ar;

typedef struct Dflash2Args
{
    const char *draft_dir;
    const char *target_dir;
    const char *out_path;
    const char *embed_name;
    const char *head_name;
} Dflash2Args;

static const char *Dflash2Kind(SpSrcDtype dtype)
{
    switch (dtype) {
    case SP_DTYPE_BF16:
        return "bf16";
    case SP_DTYPE_F32:
        return "f32";
    case SP_DTYPE_I64:
        return "i64";
    case SP_DTYPE_I32:
        return "i32";
    case SP_DTYPE_U8:
        return "u8";
    case SP_DTYPE_F8_E4M3:
        return "fp8_e4m3";
    default:
        return 0;
    }
}

#define SpDflash2SrcKind Dflash2Kind
#define SpDflash2EmitTargetBf16 Dflash2EmitBf16

static const SpTensorMeta *Dflash2FindFirst(const SpCheckpoint *ckpt, const char *override_name,
    const char *const *candidates, size_t count, bool required)
{
    if (override_name != 0) {
        const SpTensorMeta *tm = SpFindTensor(ckpt, override_name);
        if (tm == 0) {
            fprintf(stderr, "sparkpipe_pack pack-dflash2: missing tensor %s\n", override_name);
        }
        return tm;
    }
    for (size_t i = 0u; i < count; ++i) {
        const SpTensorMeta *tm = SpFindTensor(ckpt, candidates[i]);
        if (tm != 0) {
            return tm;
        }
    }
    if (required) {
        fprintf(stderr,
            "sparkpipe_pack pack-dflash2: could not auto-detect target tensor (tried %s, ...)\n",
            candidates[0]);
    }
    return 0;
}

static bool Dflash2EmitBf16(SpRankWriter *w, const SpCheckpoint *ckpt, const SpTensorMeta *tm,
    const char *dst_name)
{
    uint32_t shape[SPARK_NAMED_PACK_MAX_SHAPE];
    uint64_t elems = 0u;
    if (tm == 0 || tm->ndim == 0u || !SpTensorShapeSpan(tm, shape, &elems)) {
        return false;
    }
    if (elems > (uint64_t)(SIZE_MAX / sizeof(uint16_t))) {
        return false;
    }
    const uint8_t *raw = ckpt->shards[tm->shard_index].base + tm->data_begin;
    if (tm->dtype == SP_DTYPE_BF16) {
        size_t bytes = (size_t)(tm->data_end - tm->data_begin);
        return SpWriterAppendEntry(w, dst_name, "bf16", shape, tm->ndim, raw, bytes, false, 0.0f);
    }
    if (tm->dtype == SP_DTYPE_F32 || tm->dtype == SP_DTYPE_F16) {
        const bool temp_ar = (g_dflash2_ar.base == 0);
        const size_t bytes = (size_t)elems * sizeof(uint16_t);
        if (temp_ar && !sp_pack_arena_init(&g_dflash2_ar, bytes + 128u)) {
            return false;
        }
        uint16_t *buf = (uint16_t *)sp_pack_arena_take(&g_dflash2_ar, bytes, false);
        bool ok = (buf != 0);
        for (uint64_t i = 0u; ok && i < elems; ++i) {
            buf[i] = SpF32ToBf16(SpLoadElementF32(raw, tm->dtype, (size_t)i));
        }
        ok = ok && SpWriterAppendEntry(w, dst_name, "bf16", shape, tm->ndim, buf, bytes, false, 0.0f);
        sp_pack_arena_put(&g_dflash2_ar, buf);
        if (temp_ar) {
            sp_pack_arena_destroy(&g_dflash2_ar);
        }
        return ok;
    }
    fprintf(stderr, "sparkpipe_pack pack-dflash2: unsupported target dtype %s for %s\n",
        SpSrcDtypeName(tm->dtype), tm->name);
    return false;
}

static bool Dflash2MakeDir(const char *path)
{
    const char *slash = strrchr(path, '/');
    char dir[SP_PATH_CAP];
    if (slash == 0 || slash == path) {
        return true;
    }
    size_t len = (size_t)(slash - path);
    if (len >= sizeof(dir)) {
        return false;
    }
    memcpy(dir, path, len);
    dir[len] = '\0';
    return SpMakeDirs(dir);
}

static bool Dflash2MatchFlag(Dflash2Args *args, const char *flag, const char *val)
{
    if (strcmp(flag, "--draft-source") == 0 || strcmp(flag, "--source") == 0) {
        args->draft_dir = val;
        return true;
    }
    if (strcmp(flag, "--target-source") == 0 || strcmp(flag, "--target") == 0) {
        args->target_dir = val;
        return true;
    }
    if (strcmp(flag, "--out") == 0) {
        args->out_path = val;
        return true;
    }
    if (strcmp(flag, "--embed-name") == 0) {
        args->embed_name = val;
        return true;
    }
    if (strcmp(flag, "--head-name") == 0) {
        args->head_name = val;
        return true;
    }
    return false;
}

static int32_t Dflash2ParseArgs(int32_t argc, char **argv, Dflash2Args *args)
{
    memset(args, 0, sizeof(*args));
    for (int32_t i = 0; i < argc; ++i) {
        if (i + 1 < argc && Dflash2MatchFlag(args, argv[i], argv[i + 1])) {
            ++i;
            continue;
        }
        fprintf(stderr, "sparkpipe_pack pack-dflash2: unexpected argument %s\n", argv[i]);
        return 2;
    }
    if (args->draft_dir == 0 || args->target_dir == 0 || args->out_path == 0) {
        fprintf(stderr, "usage: sparkpipe_pack pack-dflash2 --draft-source <dir> "
            "--target-source <dir> --out <pack_path> [--embed-name <t>] [--head-name <t>]\n");
        return 2;
    }
    return 0;
}

static bool Dflash2PrepPaths(const Dflash2Args *args, SpRankWriter *w,
    char **cfg_raw, size_t *cfg_len)
{
    char cfg_path[SP_PATH_CAP];
    int32_t nc = (int32_t)snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", args->draft_dir);
    int32_t nf = (int32_t)snprintf(w->final_path, sizeof(w->final_path), "%s", args->out_path);
    int32_t np = (int32_t)snprintf(w->payload_path, sizeof(w->payload_path), "%s.payload", args->out_path);
    if (nc <= 0 || (size_t)nc >= sizeof(cfg_path)) {
        return false;
    }
    if (nf <= 0 || (size_t)nf >= sizeof(w->final_path) ||
        np <= 0 || (size_t)np >= sizeof(w->payload_path)) {
        return false;
    }
    if (SparkReadEntireFile(cfg_path, cfg_raw, cfg_len) != SPARK_STATUS_OK) {
        return false;
    }
    return SpValidateJsonObject(*cfg_raw, *cfg_len) && Dflash2MakeDir(args->out_path);
}

static bool Dflash2EmitDraft(SpRankWriter *w, const SpCheckpoint *draft_ckpt)
{
    for (size_t ti = 0u; ti < draft_ckpt->tensor_count; ++ti) {
        const SpTensorMeta *tm = &draft_ckpt->tensors[ti];
        const uint8_t *raw = draft_ckpt->shards[tm->shard_index].base + tm->data_begin;
        const char *kind = Dflash2Kind(tm->dtype);
        uint32_t shape[SPARK_NAMED_PACK_MAX_SHAPE];
        if (kind == 0 || !SpTensorShapeSpan(tm, shape, 0)) {
            fprintf(stderr,
                "sparkpipe_pack pack-dflash2: unsupported draft tensor %s dtype=%s ndim=%u\n",
                tm->name, SpSrcDtypeName(tm->dtype), tm->ndim);
            return false;
        }
        size_t bytes = (size_t)(tm->data_end - tm->data_begin);
        if (!SpWriterAppendEntry(w, tm->name, kind, shape, tm->ndim, raw, bytes, false, 0.0f)) {
            return false;
        }
    }
    return true;
}

static bool Dflash2EmitTargets(SpRankWriter *w, const SpCheckpoint *target_ckpt,
    const Dflash2Args *args)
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
    const SpTensorMeta *emb = Dflash2FindFirst(target_ckpt, args->embed_name,
        kEmbedNames, sizeof(kEmbedNames) / sizeof(kEmbedNames[0]), true);
    const SpTensorMeta *head = Dflash2FindFirst(target_ckpt, args->head_name,
        kHeadNames, sizeof(kHeadNames) / sizeof(kHeadNames[0]), args->head_name != 0);
    if (head == 0 && args->head_name == 0) {
        head = emb;
    }
    if (emb == 0 || head == 0) {
        return false;
    }
    return Dflash2EmitBf16(w, target_ckpt, emb, "target.embed") &&
        Dflash2EmitBf16(w, target_ckpt, head, "target.head");
}

static bool Dflash2Finalize(SpRankWriter *w, const char *cfg_raw)
{
    char *cfg_json = 0;
    size_t jlen = 0u;
    size_t jcap = 0u;
    bool ok = SpAppendStr(&cfg_json, &jlen, &jcap, "\"checkpoint_config\":") &&
        SpAppendStr(&cfg_json, &jlen, &jcap, cfg_raw) &&
        SpWriterFinalizeJson(w, cfg_json, "bf16");
    if (ok) {
        printf("WROTE %s tensors=%zu\n", w->final_path, w->entry_count);
    }
    sp_heap_str_destroy(cfg_json);
    return ok;
}

static int32_t SpCmdPackDflash2(int32_t argc, char **argv)
{
    Dflash2Args args;
    char *cfg_raw = 0;
    size_t cfg_len = 0u;
    SpCheckpoint draft_ckpt;
    SpCheckpoint target_ckpt;
    SpRankWriter w;
    int32_t parse_rc = Dflash2ParseArgs(argc, argv, &args);
    if (parse_rc != 0) {
        return parse_rc;
    }
    memset(&draft_ckpt, 0, sizeof(draft_ckpt));
    memset(&target_ckpt, 0, sizeof(target_ckpt));
    memset(&w, 0, sizeof(w));
    if (!sp_pack_arena_init(&g_dflash2_ar, 0u) ||
        !Dflash2PrepPaths(&args, &w, &cfg_raw, &cfg_len) ||
        !SpCheckpointLoad(args.draft_dir, &draft_ckpt) ||
        !SpCheckpointLoad(args.target_dir, &target_ckpt)) {
        sp_heap_str_destroy(cfg_raw);
        sp_pack_arena_destroy(&g_dflash2_ar);
        SpCheckpointDestroy(&draft_ckpt);
        SpCheckpointDestroy(&target_ckpt);
        return 1;
    }
    w.payload_fp = fopen(w.payload_path, "wb");
    bool ok = (w.payload_fp != 0) &&
        Dflash2EmitDraft(&w, &draft_ckpt) &&
        Dflash2EmitTargets(&w, &target_ckpt, &args) &&
        Dflash2Finalize(&w, cfg_raw);
    if (!ok) {
        SpWriterCleanupPayload(&w);
    }
    sp_heap_str_destroy(cfg_raw);
    sp_writer_destroy(&w);
    sp_pack_arena_destroy(&g_dflash2_ar);
    SpCheckpointDestroy(&target_ckpt);
    SpCheckpointDestroy(&draft_ckpt);
    return ok ? 0 : 1;
}
