typedef struct {
    SaFunc *funcs;
    size_t fn_count;
    size_t fn_cap;
    size_t files;
    size_t fails;
    SaWinBucket *wtab;
    size_t wcap;
    size_t wused;
    SaPairBucket *ptab;
    size_t pcap;
    size_t pused;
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

static void sa_dup_win_fn(SaDupCtx *ctx, uint32_t fn_idx) {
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
            uint64_t h = SaFnv1a(wh, sizeof(wh));
            SaWinTableInsert(&ctx->wtab, &ctx->wcap, &ctx->wused, h, ((uint64_t)fn_idx << 32u) | off);
        }
    }
}

static void sa_dup_pair_bucket(SaDupCtx *ctx, const SaWinBucket *wb) {
    uint32_t idx_a;
    uint32_t idx_b;

    if (wb->hash == 0u || wb->count < 2u || wb->count > SA_DUP_MAX_OCC) {
        return;
    }
    for (idx_a = 0u; idx_a < wb->count; ++idx_a) {
        for (idx_b = idx_a + 1u; idx_b < wb->count; ++idx_b) {
            uint32_t fa = wb->occ[idx_a].fn_idx;
            uint32_t fb = wb->occ[idx_b].fn_idx;
            uint32_t oa = wb->occ[idx_a].offset;
            uint32_t ob = wb->occ[idx_b].offset;
            uint64_t key;
            if (fa == fb) {
                continue;
            }
            if (fa > fb) {
                uint32_t tmp = fa;
                fa = fb;
                fb = tmp;
                tmp = oa;
                oa = ob;
                ob = tmp;
            }
            key = (((uint64_t)(fa + 1u)) << 32u) | (uint64_t)(fb + 1u);
            SaPairTableInsert(&ctx->ptab, &ctx->pcap, &ctx->pused, key, ((uint64_t)oa << 32u) | ob);
        }
    }
}

static void sa_dup_free_wins(SaDupCtx *ctx) {
    size_t idx;

    for (idx = 0u; idx < ctx->wcap; ++idx) {
        free(ctx->wtab[idx].occ);
    }
    free(ctx->wtab);
    ctx->wtab = 0;
    ctx->wcap = 0u;
    ctx->wused = 0u;
}

static void sa_dup_alloc_hit(SaDupCtx *ctx, const SaDupRun *run) {
    const SaFunc *fa = &ctx->funcs[run->fn_left];
    const SaFunc *fb = &ctx->funcs[run->fn_right];
    SaDupHit *hit;

    if (ctx->hit_count == ctx->hit_cap) {
        size_t next_cap = ctx->hit_cap == 0u ? 64u : ctx->hit_cap * 2u;
        SaDupHit *grown = (SaDupHit *)realloc(ctx->hits, next_cap * sizeof(*grown));
        if (grown != 0) {
            ctx->hits = grown;
            ctx->hit_cap = next_cap;
        }
    }
    if (ctx->hit_count >= ctx->hit_cap) {
        return;
    }
    hit = &ctx->hits[ctx->hit_count];
    ctx->hit_count += 1u;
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

static uint32_t sa_dup_seed_step(
    const SaFunc *fa, const SaFunc *fb, uint32_t oa, uint32_t ob) {
    uint32_t k;
    uint32_t step = 0u;

    for (k = 0u; k < SA_DUP_WINDOW; ++k) {
        if (fa->lines[oa + k].informative &&
            fa->lines[oa + k].hash == fb->lines[ob + k].hash) {
            step += 1u;
        }
    }
    return step;
}

static bool sa_dup_extends_run(const SaDupRun *run, uint32_t oa, uint32_t ob) {
    if (oa <= run->prev_left || ob <= run->prev_right) {
        return false;
    }
    if (oa - run->prev_left != ob - run->prev_right) {
        return false;
    }
    return (oa - run->prev_left) <= SA_DUP_MAX_GAP;
}

static void sa_dup_step_run(
    SaDupCtx *ctx, SaDupRun *run, const SaSeed *seed, uint32_t min_lines) {
    uint32_t oa = seed->a_off;
    uint32_t ob = seed->b_off;
    uint32_t step = sa_dup_seed_step(
        &ctx->funcs[run->fn_left], &ctx->funcs[run->fn_right], oa, ob);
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
        sa_dup_alloc_hit(ctx, run);
    }
    run->in_run = true;
    run->run_left = oa;
    run->prev_left = oa;
    run->run_right = ob;
    run->prev_right = ob;
    run->matched = step;
}

static void sa_dup_scan_seeds(SaDupCtx *ctx, const SaPairBucket *pb, uint32_t min_lines) {
    uint32_t idx;
    SaDupRun run;

    if (pb->key == 0u || (uint64_t)pb->count * SA_DUP_WINDOW < min_lines) {
        return;
    }
    qsort(pb->seeds, pb->count, sizeof(*pb->seeds), SaCmpSeed);
    run.fn_left = (uint32_t)(pb->key >> 32u) - 1u;
    run.fn_right = (uint32_t)(pb->key & 0xffffffffu) - 1u;
    run.in_run = false;
    run.matched = 0u;
    for (idx = 0u; idx < pb->count; ++idx) {
        sa_dup_step_run(ctx, &run, &pb->seeds[idx], min_lines);
    }
    if (run.in_run && run.matched >= min_lines) {
        sa_dup_alloc_hit(ctx, &run);
    }
}

static void sa_dup_free_pairs(SaDupCtx *ctx) {
    size_t idx;

    for (idx = 0u; idx < ctx->pcap; ++idx) {
        free(ctx->ptab[idx].seeds);
    }
    free(ctx->ptab);
    ctx->ptab = 0;
    ctx->pcap = 0u;
    ctx->pused = 0u;
}

static void sa_dup_print_json(const SaDupCtx *ctx, uint32_t min_lines) {
    size_t idx;

    printf("{\"files\":%zu,\"functions\":%zu,\"min_lines\":%u,\"hits\":[",
        ctx->files, ctx->fn_count, min_lines);
    for (idx = 0u; idx < ctx->hit_count; ++idx) {
        const SaDupHit *h = &ctx->hits[idx];
        const char *sep = idx == 0u ? "" : ",";
        printf("%s{\"matched_lines\":%u,\"a\":{\"file\":", sep, h->matched);
        SaPrintJsonString(ctx->funcs[h->fn_a].file);
        printf(",\"function\":");
        SaPrintJsonString(ctx->funcs[h->fn_a].name);
        printf(",\"lines\":[%u,%u]},\"b\":{\"file\":", h->a_start, h->a_end);
        SaPrintJsonString(ctx->funcs[h->fn_b].file);
        printf(",\"function\":");
        SaPrintJsonString(ctx->funcs[h->fn_b].name);
        printf(",\"lines\":[%u,%u]}}", h->b_start, h->b_end);
    }
    printf("]}\n");
}

static void sa_dup_print_md(const SaDupCtx *ctx, uint32_t min_lines) {
    size_t idx;

    printf("# Duplicate-code scan (sparkpipe_audit dup)\n\n");
    printf("- files scanned: %zu, functions parsed: %zu, threshold >= %u matched lines, hits: %zu\n\n",
        ctx->files, ctx->fn_count, min_lines, ctx->hit_count);
    printf("| # | matched | A | B |\n|---|---------|---|---|\n");
    for (idx = 0u; idx < ctx->hit_count; ++idx) {
        const SaDupHit *h = &ctx->hits[idx];
        printf("| %zu | %u | `%s:%s:%u-%u` | `%s:%s:%u-%u` |\n",
            idx + 1u, h->matched,
            ctx->funcs[h->fn_a].file, ctx->funcs[h->fn_a].name, h->a_start, h->a_end,
            ctx->funcs[h->fn_b].file, ctx->funcs[h->fn_b].name, h->b_start, h->b_end);
    }
}

static void sa_dup_free_all(SaDupCtx *ctx) {
    size_t idx;

    free(ctx->hits);
    for (idx = 0u; idx < ctx->fn_count; ++idx) {
        free(ctx->funcs[idx].file);
        free(ctx->funcs[idx].name);
        free(ctx->funcs[idx].lines);
    }
    free(ctx->funcs);
    ctx->hits = 0;
    ctx->funcs = 0;
}
