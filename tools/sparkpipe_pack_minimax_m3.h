#pragma once

static int SpMm3CmpKey(const void *key, const void *elem)
{
    return strcmp((const char *)key, ((const SpTensorMeta *)elem)->name);
}

static const SpTensorMeta *SpMm3Find(const SpCheckpoint *ckpt, const char *name)
{
    const SpTensorMeta *tm = (const SpTensorMeta *)bsearch(
        name, ckpt->tensors, ckpt->tensor_count, sizeof(*ckpt->tensors), SpMm3CmpKey);
    if (tm == 0)
    {
        fprintf(stderr, "sparkpipe_pack minimax_m3: missing tensor %s\n", name);
    }
    return tm;
}

static const uint8_t *SpMm3Raw(const SpCheckpoint *ckpt, const SpTensorMeta *tm, uint64_t expected_bytes)
{
    const uint64_t got = tm->data_end - tm->data_begin;
    if (got != expected_bytes)
    {
        fprintf(stderr, "sparkpipe_pack minimax_m3: tensor %s bytes=%llu expected=%llu\n",
            tm->name, (unsigned long long)got, (unsigned long long)expected_bytes);
        return 0;
    }
    return ckpt->shards[tm->shard_index].base + tm->data_begin;
}

static bool SpMm3EmitRep(SpRankWriter *writers, uint32_t tp, const SpCheckpoint *ckpt,
    const char *src_name, const char *dst_name, const char *kind, uint32_t d0, uint32_t d1, uint32_t elem_bytes)
{
    const SpTensorMeta *tm = SpMm3Find(ckpt, src_name);
    const uint64_t total = (uint64_t)d0 * (uint64_t)(d1 != 0u ? d1 : 1u) * (uint64_t)elem_bytes;
    const uint8_t *raw;
    uint32_t shape[2] = { d0, d1 };
    uint32_t ndim = d1 != 0u ? 2u : 1u;
    uint32_t r;
    if (tm == 0 || (raw = SpMm3Raw(ckpt, tm, total)) == 0) return false;
    for (r = 0u; r < tp; ++r)
    {
        if (!SpWriterAppendEntry(&writers[r], dst_name, kind, shape, ndim, raw, (size_t)total, false, 0.0f)) return false;
    }
    return true;
}

static bool SpMm3EmitRow(SpRankWriter *writers, uint32_t tp, const SpCheckpoint *ckpt,
    const char *src_name, const char *dst_name, const char *kind, uint32_t rows, uint32_t cols, uint32_t elem_bytes)
{
    const SpTensorMeta *tm = SpMm3Find(ckpt, src_name);
    const uint64_t row_bytes = (uint64_t)cols * (uint64_t)elem_bytes;
    const uint32_t shard_rows = rows / tp;
    const uint8_t *raw;
    uint32_t shape[2] = { shard_rows, cols };
    uint32_t r;
    if ((rows % tp) != 0u || tm == 0 || (raw = SpMm3Raw(ckpt, tm, (uint64_t)rows * row_bytes)) == 0) return false;
    for (r = 0u; r < tp; ++r)
    {
        const uint8_t *slice = raw + (uint64_t)r * (uint64_t)shard_rows * row_bytes;
        if (!SpWriterAppendEntry(&writers[r], dst_name, kind, shape, 2u, slice, (size_t)((uint64_t)shard_rows * row_bytes), false, 0.0f)) return false;
    }
    return true;
}

static bool SpMm3EmitKv(SpRankWriter *writers, uint32_t tp, const SpCheckpoint *ckpt,
    const char *src_name, const char *dst_name, const char *kind, uint32_t kv_heads, uint32_t head_dim, uint32_t cols, uint32_t elem_bytes)
{
    const SpTensorMeta *tm = SpMm3Find(ckpt, src_name);
    const uint64_t head_bytes = (uint64_t)head_dim * (uint64_t)cols * (uint64_t)elem_bytes;
    const uint32_t local_kv = tp >= kv_heads ? 1u : (kv_heads / tp);
    const uint32_t rep_group = tp >= kv_heads ? (tp / kv_heads) : 1u;
    const uint8_t *raw;
    uint32_t shape[2] = { local_kv * head_dim, cols };
    uint32_t r;
    if (tm == 0 || (raw = SpMm3Raw(ckpt, tm, (uint64_t)kv_heads * head_bytes)) == 0) return false;
    for (r = 0u; r < tp; ++r)
    {
        const uint32_t h0 = tp >= kv_heads ? (r / rep_group) : (r * local_kv);
        const uint8_t *slice = raw + (uint64_t)h0 * head_bytes;
        if (!SpWriterAppendEntry(&writers[r], dst_name, kind, shape, 2u, slice, (size_t)((uint64_t)local_kv * head_bytes), false, 0.0f)) return false;
    }
    return true;
}

static bool SpMm3EmitCol(SpRankWriter *writers, uint32_t tp, const SpCheckpoint *ckpt,
    const char *src_name, const char *dst_name, const char *kind, uint32_t rows, uint32_t cols, uint32_t elem_bytes)
{
    const SpTensorMeta *tm = SpMm3Find(ckpt, src_name);
    const uint32_t shard_cols = cols / tp;
    const uint64_t src_stride = (uint64_t)cols * (uint64_t)elem_bytes;
    const uint64_t dst_stride = (uint64_t)shard_cols * (uint64_t)elem_bytes;
    const uint8_t *raw;
    uint8_t *buf;
    uint32_t shape[2] = { rows, shard_cols };
    uint32_t r, row;
    bool ok = true;
    if ((cols % tp) != 0u || tm == 0 || (raw = SpMm3Raw(ckpt, tm, (uint64_t)rows * src_stride)) == 0) return false;
    buf = (uint8_t *)malloc((size_t)((uint64_t)rows * dst_stride));
    if (buf == 0) return false;
    for (r = 0u; ok && r < tp; ++r)
    {
        for (row = 0u; row < rows; ++row)
        {
            memcpy(buf + (uint64_t)row * dst_stride, raw + (uint64_t)row * src_stride + (uint64_t)r * dst_stride, (size_t)dst_stride);
        }
        ok = SpWriterAppendEntry(&writers[r], dst_name, kind, shape, 2u, buf, (size_t)((uint64_t)rows * dst_stride), false, 0.0f);
    }
    free(buf);
    return ok;
}

static bool SpMm3EmitMxfp8(SpRankWriter *writers, uint32_t tp, const SpCheckpoint *ckpt,
    const char *src_base, const char *dst_base, uint32_t mode, uint32_t rows, uint32_t cols)
{
    char sw[SP_NAME_CAP], ss[SP_NAME_CAP], ds[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(sw, sizeof(sw), "%s.weight", src_base);
    snprintf(ss, sizeof(ss), "%s.weight_scale_inv", src_base);
    snprintf(ds, sizeof(ds), "%s.scale", dst_base);
    if (mode == 0u)
    {
        return SpMm3EmitRep(writers, tp, ckpt, sw, dst_base, "fp8_e4m3", rows, cols, 1u) &&
               SpMm3EmitRep(writers, tp, ckpt, ss, ds, "u8", rows, cols / 32u, 1u);
    }
    if (mode == 1u)
    {
        return SpMm3EmitRow(writers, tp, ckpt, sw, dst_base, "fp8_e4m3", rows, cols, 1u) &&
               SpMm3EmitRow(writers, tp, ckpt, ss, ds, "u8", rows, cols / 32u, 1u);
    }
    if (mode == 2u)
    {
        return SpMm3EmitCol(writers, tp, ckpt, sw, dst_base, "fp8_e4m3", rows, cols, 1u) &&
               SpMm3EmitCol(writers, tp, ckpt, ss, ds, "u8", rows, cols / 32u, 1u);
    }
    return SpMm3EmitKv(writers, tp, ckpt, sw, dst_base, "fp8_e4m3", 4u, 128u, cols, 1u) &&
           SpMm3EmitKv(writers, tp, ckpt, ss, ds, "u8", 4u, 128u, cols / 32u, 1u);
}

static bool SpMm3EmitNvfp4(SpRankWriter *writers, uint32_t tp, const SpCheckpoint *ckpt,
    uint32_t layer, const char *wtag, uint32_t out_dim, uint32_t in_dim)
{
    const uint32_t experts = 128u, local_e = experts / tp;
    const uint64_t one_w = (uint64_t)out_dim * (in_dim / 2u), one_s = (uint64_t)out_dim * (in_dim / 16u);
    const uint64_t tot_w = (uint64_t)local_e * one_w, tot_s = (uint64_t)local_e * (4u + one_s);
    uint8_t *wbuf = (uint8_t *)malloc((size_t)tot_w);
    uint8_t *sbuf = (uint8_t *)malloc((size_t)tot_s);
    char n_wp[SP_NAME_CAP], n_ws[SP_NAME_CAP], n_gs[SP_NAME_CAP];
    char d_w[SPARK_NAMED_PACK_MAX_NAME_BYTES], d_s[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    uint32_t wshape[3] = { local_e, out_dim, in_dim / 2u };
    uint32_t sshape[1] = { (uint32_t)tot_s };
    uint32_t r, le;
    bool ok = (wbuf != 0 && sbuf != 0);
    snprintf(d_w, sizeof(d_w), "layers.%u.%s", layer, wtag);
    snprintf(d_s, sizeof(d_s), "layers.%u.%s.scale", layer, wtag);
    for (r = 0u; ok && r < tp; ++r)
    {
        for (le = 0u; ok && le < local_e; ++le)
        {
            const uint32_t e = r * local_e + le;
            const SpTensorMeta *tw, *ts, *tg;
            const uint8_t *rw, *rs, *rg;
            float gval = 1.0f, inv_g = 1.0f;
            snprintf(n_wp, sizeof(n_wp), "language_model.model.layers.%u.block_sparse_moe.experts.%u.%s.weight_packed", layer, e, wtag);
            snprintf(n_ws, sizeof(n_ws), "language_model.model.layers.%u.block_sparse_moe.experts.%u.%s.weight_scale", layer, e, wtag);
            snprintf(n_gs, sizeof(n_gs), "language_model.model.layers.%u.block_sparse_moe.experts.%u.%s.weight_global_scale", layer, e, wtag);
            tw = SpMm3Find(ckpt, n_wp); ts = SpMm3Find(ckpt, n_ws); tg = SpMm3Find(ckpt, n_gs);
            if (tw == 0 || ts == 0 || tg == 0 ||
                (rw = SpMm3Raw(ckpt, tw, one_w)) == 0 || (rs = SpMm3Raw(ckpt, ts, one_s)) == 0 || (rg = SpMm3Raw(ckpt, tg, 4u)) == 0)
            {
                ok = false; break;
            }
            memcpy(&gval, rg, sizeof(gval));
            inv_g = gval != 0.0f ? (1.0f / gval) : 1.0f;
            memcpy(wbuf + (uint64_t)le * one_w, rw, (size_t)one_w);
            memcpy(sbuf + (uint64_t)le * sizeof(float), &inv_g, sizeof(inv_g));
            memcpy(sbuf + (uint64_t)local_e * sizeof(float) + (uint64_t)le * one_s, rs, (size_t)one_s);
        }
        if (ok)
        {
            ok = SpWriterAppendEntry(&writers[r], d_w, "nvfp4", wshape, 3u, wbuf, (size_t)tot_w, false, 0.0f) &&
                 SpWriterAppendEntry(&writers[r], d_s, "u8", sshape, 1u, sbuf, (size_t)tot_s, false, 0.0f);
        }
    }
    free(wbuf); free(sbuf);
    return ok;
}

static void SpMm3IndexerPrefix(char *out, size_t cap, const SpCheckpoint *ckpt, uint32_t l, const char *leaf, const char *probe)
{
    char check[SP_NAME_CAP];
    snprintf(check, sizeof(check), "language_model.model.layers.%u.self_attn.%s%s", l, leaf, probe);
    snprintf(out, cap, "language_model.model.layers.%u.self_attn.%s%s", l,
        bsearch(check, ckpt->tensors, ckpt->tensor_count, sizeof(*ckpt->tensors), SpMm3CmpKey) != 0 ? "" : "indexer.", leaf);
}

static bool SpMm3EmitLayer(SpRankWriter *writers, uint32_t tp, const SpCheckpoint *ckpt, uint32_t l)
{
    char sb[SP_NAME_CAP], db[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const char *norms[6][2] = {
        { "input_layernorm.weight", "input_norm" }, { "post_attention_layernorm.weight", "post_norm" },
        { "self_attn.q_norm.weight", "q_norm" }, { "self_attn.k_norm.weight", "k_norm" },
        { "index_q_norm.weight", "index_q_norm" }, { "index_k_norm.weight", "index_k_norm" }
    };
    uint32_t i;
    for (i = 0u; i < 6u; ++i)
    {
        if (i >= 4u) SpMm3IndexerPrefix(sb, sizeof(sb), ckpt, l, norms[i][0], "");
        else snprintf(sb, sizeof(sb), "language_model.model.layers.%u.%s", l, norms[i][0]);
        snprintf(db, sizeof(db), "layers.%u.%s", l, norms[i][1]);
        if (!SpMm3EmitRep(writers, tp, ckpt, sb, db, "bf16", i < 2u ? 6144u : 128u, 0u, 2u)) return false;
    }
    snprintf(sb, sizeof(sb), "language_model.model.layers.%u.self_attn.q_proj", l); snprintf(db, sizeof(db), "layers.%u.q", l);
    if (!SpMm3EmitMxfp8(writers, tp, ckpt, sb, db, 1u, 8192u, 6144u)) return false;
    snprintf(sb, sizeof(sb), "language_model.model.layers.%u.self_attn.k_proj", l); snprintf(db, sizeof(db), "layers.%u.k", l);
    if (!SpMm3EmitMxfp8(writers, tp, ckpt, sb, db, 3u, 512u, 6144u)) return false;
    snprintf(sb, sizeof(sb), "language_model.model.layers.%u.self_attn.v_proj", l); snprintf(db, sizeof(db), "layers.%u.v", l);
    if (!SpMm3EmitMxfp8(writers, tp, ckpt, sb, db, 3u, 512u, 6144u)) return false;
    snprintf(sb, sizeof(sb), "language_model.model.layers.%u.self_attn.o_proj", l); snprintf(db, sizeof(db), "layers.%u.o", l);
    if (!SpMm3EmitMxfp8(writers, tp, ckpt, sb, db, 2u, 6144u, 8192u)) return false;
    SpMm3IndexerPrefix(sb, sizeof(sb), ckpt, l, "index_q_proj", ".weight"); snprintf(db, sizeof(db), "layers.%u.index_q", l);
    if (!SpMm3EmitMxfp8(writers, tp, ckpt, sb, db, 3u, 512u, 6144u)) return false;
    SpMm3IndexerPrefix(sb, sizeof(sb), ckpt, l, "index_k_proj", ".weight"); snprintf(db, sizeof(db), "layers.%u.index_k", l);
    if (!SpMm3EmitMxfp8(writers, tp, ckpt, sb, db, 0u, 128u, 6144u)) return false;
    if (l < 3u)
    {
        snprintf(sb, sizeof(sb), "language_model.model.layers.%u.mlp.gate_proj", l); snprintf(db, sizeof(db), "layers.%u.dense_gate", l);
        if (!SpMm3EmitMxfp8(writers, tp, ckpt, sb, db, 1u, 12288u, 6144u)) return false;
        snprintf(sb, sizeof(sb), "language_model.model.layers.%u.mlp.up_proj", l); snprintf(db, sizeof(db), "layers.%u.dense_up", l);
        if (!SpMm3EmitMxfp8(writers, tp, ckpt, sb, db, 1u, 12288u, 6144u)) return false;
        snprintf(sb, sizeof(sb), "language_model.model.layers.%u.mlp.down_proj", l); snprintf(db, sizeof(db), "layers.%u.dense_down", l);
        return SpMm3EmitMxfp8(writers, tp, ckpt, sb, db, 2u, 6144u, 12288u);
    }
    snprintf(sb, sizeof(sb), "language_model.model.layers.%u.block_sparse_moe.gate.weight", l); snprintf(db, sizeof(db), "layers.%u.router", l);
    if (!SpMm3EmitRep(writers, tp, ckpt, sb, db, "f32", 128u, 6144u, 4u)) return false;
    snprintf(sb, sizeof(sb), "language_model.model.layers.%u.block_sparse_moe.e_score_correction_bias", l); snprintf(db, sizeof(db), "layers.%u.router_bias", l);
    if (!SpMm3EmitRep(writers, tp, ckpt, sb, db, "f32", 128u, 0u, 4u)) return false;
    snprintf(sb, sizeof(sb), "language_model.model.layers.%u.block_sparse_moe.shared_experts.gate_proj", l); snprintf(db, sizeof(db), "layers.%u.shared_gate", l);
    if (!SpMm3EmitMxfp8(writers, tp, ckpt, sb, db, 1u, 3072u, 6144u)) return false;
    snprintf(sb, sizeof(sb), "language_model.model.layers.%u.block_sparse_moe.shared_experts.up_proj", l); snprintf(db, sizeof(db), "layers.%u.shared_up", l);
    if (!SpMm3EmitMxfp8(writers, tp, ckpt, sb, db, 1u, 3072u, 6144u)) return false;
    snprintf(sb, sizeof(sb), "language_model.model.layers.%u.block_sparse_moe.shared_experts.down_proj", l); snprintf(db, sizeof(db), "layers.%u.shared_down", l);
    if (!SpMm3EmitMxfp8(writers, tp, ckpt, sb, db, 2u, 6144u, 3072u)) return false;
    return SpMm3EmitNvfp4(writers, tp, ckpt, l, "w1", 3072u, 6144u) &&
           SpMm3EmitNvfp4(writers, tp, ckpt, l, "w3", 3072u, 6144u) &&
           SpMm3EmitNvfp4(writers, tp, ckpt, l, "w2", 6144u, 3072u);
}

static int SpCmdPackMinimaxM3(int argc, char **argv)
{
    const char *source_dir = 0, *out_dir = 0, *pack_name = "minimax_m31_flash";
    uint32_t tp = 4u, r, l;
    int i;
    SpCheckpoint ckpt;
    SpRankWriter *writers = 0;
    bool ok = true;
    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) source_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) pack_name = argv[++i];
        else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc) tp = (uint32_t)strtoul(argv[++i], 0, 10);
        else { fprintf(stderr, "sparkpipe_pack pack-minimax-m3: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (source_dir == 0 || out_dir == 0 || !SpIsSafeName(pack_name) || (tp != 1u && tp != 2u && tp != 4u && tp != 8u && tp != 16u))
    {
        fprintf(stderr, "usage: sparkpipe_pack pack-minimax-m3 --source <dir> --out <dir> --tp <1|2|4|8|16> [--name <prefix>]\n");
        return 2;
    }
    if (!SpCheckpointLoad(source_dir, &ckpt)) return 1;
    if (!SpMakeDirs(out_dir)) { SpCheckpointDestroy(&ckpt); return 1; }
    writers = (SpRankWriter *)calloc(tp, sizeof(*writers));
    if (writers == 0) { SpCheckpointDestroy(&ckpt); return 1; }
    for (r = 0u; r < tp; ++r)
    {
        writers[r].rank = r;
        snprintf(writers[r].final_path, sizeof(writers[r].final_path), "%s/%s.tp%u.rank%02u.pack", out_dir, pack_name, tp, r);
        snprintf(writers[r].payload_path, sizeof(writers[r].payload_path), "%s/%s.tp%u.rank%02u.pack.payload", out_dir, pack_name, tp, r);
        if ((writers[r].payload_fp = fopen(writers[r].payload_path, "wb")) == 0) { ok = false; break; }
    }
    if (ok) ok = SpMm3EmitRow(writers, tp, &ckpt, "language_model.model.embed_tokens.weight", "embed", "bf16", 200064u, 6144u, 2u);
    if (ok) ok = SpMm3EmitRow(writers, tp, &ckpt, "language_model.lm_head.weight", "head", "bf16", 200064u, 6144u, 2u);
    if (ok) ok = SpMm3EmitRep(writers, tp, &ckpt, "language_model.model.norm.weight", "head_norm", "bf16", 6144u, 0u, 2u);
    for (l = 0u; ok && l < 60u; ++l) ok = SpMm3EmitLayer(writers, tp, &ckpt, l);
    for (r = 0u; r < tp; ++r)
    {
        if (ok)
        {
            char cfg[256];
            snprintf(cfg, sizeof(cfg),
                "\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":6144,\"layers\":60,\"vocab\":200064,\"experts\":128,\"top_k\":4,\"intermediate\":3072",
                tp, r);
            ok = SpWriterFinalizeJson(&writers[r], cfg, "mxfp8_nvfp4");
            if (ok) printf("WROTE %s tensors=%zu\n", writers[r].final_path, writers[r].entry_count);
        }
        else SpWriterCleanupPayload(&writers[r]);
        free(writers[r].entries);
    }
    free(writers); SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}

static int SpCmdPackMinimaxM3Dflash2(int argc, char **argv)
{
    const char *draft_dir = 0, *target_dir = 0, *out_path = 0;
    char cfg_path[SP_PATH_CAP];
    char *cfg_raw = 0, *cfg_json = 0;
    size_t cfg_len = 0u, ti;
    SpCheckpoint draft_ckpt, target_ckpt;
    SpRankWriter w;
    bool ok = true;
    int i;
    for (i = 0; i < argc; ++i)
    {
        if (strcmp(argv[i], "--draft-source") == 0 && i + 1 < argc) draft_dir = argv[++i];
        else if (strcmp(argv[i], "--target-source") == 0 && i + 1 < argc) target_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else { fprintf(stderr, "sparkpipe_pack pack-minimax-m3-dflash2: unexpected argument %s\n", argv[i]); return 2; }
    }
    if (draft_dir == 0 || target_dir == 0 || out_path == 0)
    {
        fprintf(stderr, "usage: sparkpipe_pack pack-minimax-m3-dflash2 --draft-source <dir> --target-source <dir> --out <pack_path>\n");
        return 2;
    }
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", draft_dir);
    if (SparkReadEntireFile(cfg_path, &cfg_raw, &cfg_len) != SPARK_STATUS_OK) return 1;
    if (!SpCheckpointLoad(draft_dir, &draft_ckpt)) { free(cfg_raw); return 1; }
    if (!SpCheckpointLoad(target_dir, &target_ckpt)) { SpCheckpointDestroy(&draft_ckpt); free(cfg_raw); return 1; }
    memset(&w, 0, sizeof(w));
    snprintf(w.final_path, sizeof(w.final_path), "%s", out_path);
    snprintf(w.payload_path, sizeof(w.payload_path), "%s.payload", out_path);
    w.payload_fp = fopen(w.payload_path, "wb");
    ok = (w.payload_fp != 0);
    for (ti = 0u; ok && ti < draft_ckpt.tensor_count; ++ti)
    {
        const SpTensorMeta *tm = &draft_ckpt.tensors[ti];
        const uint8_t *raw = draft_ckpt.shards[tm->shard_index].base + tm->data_begin;
        uint32_t shape[SPARK_NAMED_PACK_MAX_SHAPE], d;
        if (tm->dtype != SP_DTYPE_BF16 || tm->ndim > SPARK_NAMED_PACK_MAX_SHAPE) { ok = false; break; }
        for (d = 0u; d < tm->ndim; ++d) shape[d] = (uint32_t)tm->shape[d];
        ok = SpWriterAppendEntry(&w, tm->name, "bf16", shape, tm->ndim, raw, (size_t)(tm->data_end - tm->data_begin), false, 0.0f);
    }
    if (ok) ok = SpMm3EmitRep(&w, 1u, &target_ckpt, "language_model.model.embed_tokens.weight", "target.embed", "bf16", 200064u, 6144u, 2u);
    if (ok) ok = SpMm3EmitRep(&w, 1u, &target_ckpt, "language_model.lm_head.weight", "target.head", "bf16", 200064u, 6144u, 2u);
    if (ok)
    {
        cfg_json = (char *)malloc(cfg_len + 64u);
        if (cfg_json == 0) ok = false;
        else
        {
            snprintf(cfg_json, cfg_len + 64u, "\"checkpoint_config\":%.*s", (int)cfg_len, cfg_raw);
            ok = SpWriterFinalizeJson(&w, cfg_json, "bf16");
            if (ok) printf("WROTE %s tensors=%zu\n", w.final_path, w.entry_count);
        }
    }
    else SpWriterCleanupPayload(&w);
    free(cfg_json); free(cfg_raw); free(w.entries);
    SpCheckpointDestroy(&target_ckpt); SpCheckpointDestroy(&draft_ckpt);
    return ok ? 0 : 1;
}
