#ifndef SPARKPIPE_AUDIT_DUP_HELPERS_H
#define SPARKPIPE_AUDIT_DUP_HELPERS_H

typedef struct {
    SaFunc *funcs;
    size_t fn_count;
    size_t fn_cap;
    size_t files;
    size_t fails;
    SaWinBucket *wtab;
    size_t wcap;
    SaPairBucket *ptab;
    size_t pcap;
    SaDupHit *hits;
    size_t hit_count;
    size_t hit_cap;
} SaDupCtx;

typedef struct {
    uint32_t fn_left;
    uint32_t fn_right;
    uint32_t run_left;
    uint32_t run_right;
    uint32_t prev_left;
    uint32_t prev_right;
    uint32_t matched;
    bool in_run;
} SaDupRun;

static void sa_dup_win_fn(SaDupCtx *ctx, uint32_t fn_idx)
{
    const SaFunc *fn = &ctx->funcs[fn_idx];
    uint32_t off;

    if (fn->line_count < SA_DUP_WINDOW) {
        return;
    }
    for (off = 0u; off + SA_DUP_WINDOW <= fn->line_count; ++off) {
        uint64_t wh[SA_DUP_WINDOW];
        uint32_t k;
        uint32_t info = 0u;
        for (k = 0u; k < SA_DUP_WINDOW; ++k) {
            wh[k] = fn->lines[off + k].hash;
            if (fn->lines[off + k].informative) {
                info += 1u;
            }
        }
        if (info >= 3u) {
            SaWinTableInsert(ctx->wtab, ctx->wcap, SaFnv1a(wh, sizeof(wh)), fn_idx, off);
        }
    }
}

static void sa_dup_pair_entry(SaDupCtx *ctx, SaWinOcc a, SaWinOcc b)
{
    uint32_t fa = a.fn_idx;
    uint32_t fb = b.fn_idx;
    uint32_t oa = a.offset;
    uint32_t ob = b.offset;
    uint64_t key;

    if (fa == fb) {
        return;
    }
    if (fa > fb) {
        fa = b.fn_idx;
        fb = a.fn_idx;
        oa = b.offset;
        ob = a.offset;
    }
    key = (((uint64_t)(fa + 1u)) << 32u) | (uint64_t)(fb + 1u);
    SaPairTableInsert(ctx->ptab, ctx->pcap, key, oa, ob);
}

static void sa_dup_pair_bucket(SaDupCtx *ctx, const SaWinBucket *wb)
{
    uint32_t idx_a;
    uint32_t idx_b;

    if (wb->hash == 0u || wb->count < 2u || wb->count > SA_DUP_MAX_OCC) {
        return;
    }
    for (idx_a = 0u; idx_a < wb->count; ++idx_a) {
        for (idx_b = idx_a + 1u; idx_b < wb->count; ++idx_b) {
            sa_dup_pair_entry(ctx, wb->occ[idx_a], wb->occ[idx_b]);
        }
    }
}

static void sa_dup_record_hit(SaDupCtx *ctx, const SaDupRun *run)
{
    const SaFunc *fa = &ctx->funcs[run->fn_left];
    const SaFunc *fb = &ctx->funcs[run->fn_right];
    SaDupHit *hit;

    if (ctx->hit_count >= ctx->hit_cap) {
        return;
    }
    hit = &ctx->hits[ctx->hit_count++];
    hit->fn_a = run->fn_left;
    hit->fn_b = run->fn_right;
    hit->a_start = fa->start_line + run->run_left + 1u;
    hit->a_end = fa->start_line + run->prev_left + SA_DUP_WINDOW + 1u;
    if (hit->a_end > fa->end_line + 1u) {
        hit->a_end = fa->end_line + 1u;
    }
    hit->b_start = fb->start_line + run->run_right + 1u;
    hit->b_end = fb->start_line + run->prev_right + SA_DUP_WINDOW + 1u;
    if (hit->b_end > fb->end_line + 1u) {
        hit->b_end = fb->end_line + 1u;
    }
    hit->matched = run->matched;
}

static uint32_t sa_dup_seed_step(const SaFunc *fa, const SaFunc *fb, uint32_t oa, uint32_t ob)
{
    uint32_t k;
    uint32_t step = 0u;

    for (k = 0u; k < SA_DUP_WINDOW; ++k) {
        if (fa->lines[oa + k].informative && fa->lines[oa + k].hash == fb->lines[ob + k].hash) {
            step += 1u;
        }
    }
    return step;
}

static bool sa_dup_extends_run(const SaDupRun *run, uint32_t oa, uint32_t ob)
{
    if (oa <= run->prev_left || ob <= run->prev_right) {
        return false;
    }
    if (oa - run->prev_left != ob - run->prev_right) {
        return false;
    }
    return (oa - run->prev_left) <= SA_DUP_MAX_GAP;
}

static void sa_dup_step_run(SaDupCtx *ctx, SaDupRun *run, const SaSeed *seed, uint32_t min_lines)
{
    uint32_t oa = seed->a_off;
    uint32_t ob = seed->b_off;
    uint32_t step = sa_dup_seed_step(&ctx->funcs[run->fn_left], &ctx->funcs[run->fn_right], oa, ob);

    if (run->in_run && sa_dup_extends_run(run, oa, ob)) {
        uint32_t delta = oa - run->prev_left;
        uint32_t overlap = delta < SA_DUP_WINDOW ? (SA_DUP_WINDOW - delta) : 0u;
        if (step > overlap) {
            run->matched += step - overlap;
        }
        run->prev_left = oa;
        run->prev_right = ob;
        return;
    }
    if (run->in_run && run->matched >= min_lines) {
        sa_dup_record_hit(ctx, run);
    }
    run->in_run = true;
    run->run_left = oa;
    run->prev_left = oa;
    run->run_right = ob;
    run->prev_right = ob;
    run->matched = step;
}

static bool sa_seed_less(const SaSeed *sa, const SaSeed *sb)
{
    int64_t da = (int64_t)sa->a_off - (int64_t)sa->b_off;
    int64_t db = (int64_t)sb->a_off - (int64_t)sb->b_off;

    if (da != db) {
        return da < db;
    }
    if (sa->a_off != sb->a_off) {
        return sa->a_off < sb->a_off;
    }
    return sa->b_off < sb->b_off;
}

static void sa_sort_seeds(SaSeed *seeds, uint32_t count)
{
    uint32_t gap = count / 2u;

    while (gap > 0u) {
        uint32_t i;
        for (i = gap; i < count; ++i) {
            SaSeed tmp = seeds[i];
            uint32_t j = i;
            while (j >= gap && sa_seed_less(&tmp, &seeds[j - gap])) {
                seeds[j] = seeds[j - gap];
                j -= gap;
            }
            seeds[j] = tmp;
        }
        gap /= 2u;
    }
}

static bool sa_hit_before(const SaDupHit *ha, const SaDupHit *hb)
{
    if (ha->matched != hb->matched) {
        return ha->matched > hb->matched;
    }
    return ha->fn_a < hb->fn_a;
}

static void sa_sort_hits(SaDupHit *hits, size_t count)
{
    size_t gap = count / 2u;

    while (gap > 0u) {
        size_t i;
        for (i = gap; i < count; ++i) {
            SaDupHit tmp = hits[i];
            size_t j = i;
            while (j >= gap && sa_hit_before(&tmp, &hits[j - gap])) {
                hits[j] = hits[j - gap];
                j -= gap;
            }
            hits[j] = tmp;
        }
        gap /= 2u;
    }
}

static void sa_dup_scan_seeds(SaDupCtx *ctx, const SaPairBucket *pb, uint32_t min_lines)
{
    uint32_t idx;
    SaDupRun run;

    if (pb->key == 0u || (uint64_t)pb->count * SA_DUP_WINDOW < min_lines) {
        return;
    }
    sa_sort_seeds(pb->seeds, pb->count);
    run.fn_left = (uint32_t)(pb->key >> 32u) - 1u;
    run.fn_right = (uint32_t)(pb->key & 0xffffffffu) - 1u;
    run.in_run = false;
    run.matched = 0u;
    for (idx = 0u; idx < pb->count; ++idx) {
        sa_dup_step_run(ctx, &run, &pb->seeds[idx], min_lines);
    }
    if (run.in_run && run.matched >= min_lines) {
        sa_dup_record_hit(ctx, &run);
    }
}

static void sa_dup_print_json(const SaDupCtx *ctx, uint32_t min_lines)
{
    size_t idx;

    printf("{\"files\":%zu,\"functions\":%zu,\"min_lines\":%" PRIu32 ",\"hits\":[",
        ctx->files, ctx->fn_count, min_lines);
    for (idx = 0u; idx < ctx->hit_count; ++idx) {
        const SaDupHit *h = &ctx->hits[idx];
        const char *sep = idx == 0u ? "" : ",";
        printf("%s{\"matched_lines\":%" PRIu32 ",\"a\":{\"file\":", sep, h->matched);
        SaPrintJsonString(ctx->funcs[h->fn_a].file);
        printf(",\"function\":");
        SaPrintJsonString(ctx->funcs[h->fn_a].name);
        printf(",\"lines\":[%" PRIu32 ",%" PRIu32 "]},\"b\":{\"file\":", h->a_start, h->a_end);
        SaPrintJsonString(ctx->funcs[h->fn_b].file);
        printf(",\"function\":");
        SaPrintJsonString(ctx->funcs[h->fn_b].name);
        printf(",\"lines\":[%" PRIu32 ",%" PRIu32 "]}}", h->b_start, h->b_end);
    }
    printf("]}\n");
}

static void sa_dup_print_md(const SaDupCtx *ctx, uint32_t min_lines)
{
    size_t idx;

    printf("# Duplicate-code scan (sparkpipe_audit dup)\n\n");
    printf("- files scanned: %zu, functions parsed: %zu, threshold >= %" PRIu32 " matched lines, hits: %zu\n\n",
        ctx->files, ctx->fn_count, min_lines, ctx->hit_count);
    printf("| # | matched | A | B |\n|---|---------|---|---|\n");
    for (idx = 0u; idx < ctx->hit_count; ++idx) {
        const SaDupHit *h = &ctx->hits[idx];
        printf("| %zu | %" PRIu32 " | `%s:%s:%" PRIu32 "-%" PRIu32 "` | `%s:%s:%" PRIu32 "-%" PRIu32 "` |\n",
            idx + 1u, h->matched,
            ctx->funcs[h->fn_a].file, ctx->funcs[h->fn_a].name, h->a_start, h->a_end,
            ctx->funcs[h->fn_b].file, ctx->funcs[h->fn_b].name, h->b_start, h->b_end);
    }
}

#endif
