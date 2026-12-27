#pragma once

static FILE *OpenOut(const RunOptions *o, const char *name, const char *sfx, const char *mode) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s%s", o->out, name, sfx);
    FILE *f = fopen(o->tp_rank ? "/dev/null" : path, mode);
    if (!f)
        fprintf(stderr, "cannot write %s: %s\n", path, strerror(errno));
    return f;
}

static int32_t LoadPinnedRoutes(Session *s, const RunOptions *o, const SparkTokenPrompt *p) {
    s->pinned = 0;
    if (!o->pin_routes)
        return 0;
    char path[4096];
    struct stat st;
    snprintf(path, sizeof(path), "%s/%s.ref_a.routes", o->pin_routes, p->name);
    if (stat(path, &st) || st.st_size <= 0) {
        fprintf(stderr, "cannot read routes %s\n", path);
        return 1;
    }
    uint64_t b = (uint64_t)st.st_size, pw = (uint64_t)s->layers * p->count * sizeof(uint16_t);
    s->pinned_width = pw ? (uint32_t)(b / pw) : 0u;
    s->pinned_positions = p->count;
    s->pinned = msr_take((size_t)b, 1u);
    FILE *f = fopen(path, "rb");
    bool ok = pw && !(b % pw) && s->pinned_width && s->pinned_width <= SPARK_ROUTE_MAX_TOP_K && f && s->pinned;
    if (ok && fread(s->pinned, 1u, (size_t)b, f) != (size_t)b)
        ok = false;
    if (f)
        fclose(f);
    uint64_t rb = (uint64_t)s->layers * s->capacity * SPARK_ROUTE_MAX_TOP_K * sizeof(uint32_t);
    if (!ok || (!s->routes.host &&
                SparkDeviceAllocate(&s->routes, SPARK_DEVICE_SPACE_SHARED_COHERENT, rb, "pinned routes") !=
                    SPARK_STATUS_OK)) {
        s->pinned = 0;
        return 1;
    }
    printf("teacher %s: experts pinned from %s (top %u)\n", p->name, path, s->pinned_width);
    return 0;
}

static SparkStatus FlushTeacherChunk(const SparkDeviceStageRunnerResult *res, uint32_t rows, uint32_t vocab,
                                     FILE *logits, float *lp) {
    for (uint32_t r = 0; r < rows; ++r) {
        lp[r] = res->logprob[r * 4u + 2u];
        if (fwrite(res->logits + (size_t)r * res->logit_stride, sizeof(float), vocab, logits) != vocab)
            return SPARK_STATUS_IO_ERROR;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus RunTeacherLoop(Session *s, const RunOptions *o, const SparkTokenPrompt *p, uint32_t vocab,
                                  FILE *logits) {
    uint32_t npos = p->count - 1u,
        pf = (o->decode_positions && o->decode_positions < npos) ? npos - o->decode_positions : (npos + 1u) / 2u;
    float *lp = msr_take(npos, sizeof(float));
    uint32_t *am = msr_take(npos, sizeof(uint32_t));
    FILE *json = OpenOut(o, p->name, ".metal.json", "w");
    SparkStatus st = (json && lp && am) ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
    for (uint32_t f = 0; st == SPARK_STATUS_OK && f < npos;) {
        uint32_t rows = f >= pf ? 1u : (pf - f < s->capacity ? pf - f : s->capacity);
        SparkDeviceStageRunnerResult res;
        MsrStepReq q = { p->tokens + f, p->tokens + f + 1u, 0u, f, rows, 1u };
        st = SessionStepReq(s, &q, &res);
        if (st == SPARK_STATUS_OK) {
            memcpy(am + f, res.argmax, rows * sizeof(uint32_t));
            st = FlushTeacherChunk(&res, rows, vocab, logits, lp + f);
        }
        f += rows;
    }
    if (st == SPARK_STATUS_OK) {
        fprintf(json, "{\"name\":\"%s\",\"positions\":%u,\"prefill_positions\":%u,\"vocab\":%u,\"target_logprob\":[",
                p->name, npos, pf, vocab);
        DumpF32Json(json, lp, npos);
        fprintf(json, "],\"argmax\":[");
        DumpU32Json(json, am, npos);
        fprintf(json, "]}\n");
        printf("teacher %s: %u positions (%u by prefill, %u by decode)\n", p->name, npos, pf, npos - pf);
    }
    if (json)
        fclose(json);
    return st;
}

static int32_t RunTeacher(Session *s, const RunOptions *o, const SparkTokenPrompt *p, uint32_t vocab) {
    size_t mark = g_msr_used;
    s->capacity = o->prefill_rows;
    FILE *logits = OpenOut(o, p->name, ".metal.logits", "wb");
    SparkStatus st = (logits && !LoadPinnedRoutes(s, o, p)) ? SparkDeviceStageRunnerResetSequence(s->runner, 0u)
                                                            : SPARK_STATUS_IO_ERROR;
    if (st == SPARK_STATUS_OK)
        st = RunTeacherLoop(s, o, p, vocab, logits);
    if (logits)
        fclose(logits);
    g_msr_used = mark;
    return st == SPARK_STATUS_OK ? 0 : 1;
}

static int32_t RunGreedy(Session *s, const RunOptions *o, const SparkTokenPrompt *p, FILE *json, uint32_t first_p) {
    size_t mark = g_msr_used;
    SparkDeviceStageRunnerResult res;
    uint32_t n = o->new_tokens;
    uint32_t *gen = msr_take(n, sizeof(uint32_t));
    float *sc = msr_take(n, sizeof(float));
    uint32_t tok = 0u;
    SparkStatus st = (gen && sc) ? SparkDeviceStageRunnerResetSequence(s->runner, 0u) : SPARK_STATUS_CAPACITY_EXCEEDED;
    if (st == SPARK_STATUS_OK)
        st = SessionPrefillSeq(s, 0u, p->tokens, p->count, &tok);
    for (uint32_t i = 0; st == SPARK_STATUS_OK && i < n; ++i) {
        gen[i] = tok;
        st = SessionStepOne(s, &gen[i], p->count + i, &res);
        if (st == SPARK_STATUS_OK) {
            sc[i] = res.logprob[0];
            tok = res.argmax[0];
        }
    }
    if (st == SPARK_STATUS_OK) {
        fprintf(json, "%s{\"name\":\"%s\",\"prompt_tokens\":%u,\"generated\":[", first_p ? "" : ",\n", p->name,
                p->count);
        DumpU32Json(json, gen, n);
        fprintf(json, "],\"top1_logprob_after\":[");
        DumpF32Json(json, sc, n);
        fprintf(json, "]}");
        printf("greedy %s: %u tokens after a %u-token prompt\n", p->name, n, p->count);
    }
    g_msr_used = mark;
    return st == SPARK_STATUS_OK ? 0 : 1;
}

static SparkStatus StepPairDecode(Session *s, const SparkTokenPrompt *const pair[2], uint32_t n,
                                  uint32_t *const gen[2], uint64_t *tot_ns) {
    uint32_t tok[2] = { gen[0][0], gen[1][0] };
    SparkStatus st = SPARK_STATUS_OK;
    for (uint32_t i = 0; st == SPARK_STATUS_OK && i < n; ++i) {
        SparkDeviceStageRunnerBatch b;
        SparkDeviceStageRunnerResult res;
        uint64_t t0 = NowNs();
        for (uint32_t l = 0; l < 2u; ++l) {
            gen[l][i] = tok[l];
            s->positions[l] = pair[l]->count + i;
            s->sequence[l] = l;
            s->rows[l] = l;
        }
        memset(&b, 0, sizeof(b));
        b.rows = 2u;
        b.token_ids = tok;
        b.positions = s->positions;
        b.sequence_of_row = s->sequence;
        b.head_rows = 2u;
        b.head_row_index = s->rows;
        st = SparkDeviceStageRunnerStep(s->runner, &b, &res);
        *tot_ns += NowNs() - t0;
        if (st == SPARK_STATUS_OK) {
            tok[0] = res.argmax[0];
            tok[1] = res.argmax[1];
        }
    }
    return st;
}

static int32_t RunPair(Session *s, const RunOptions *o, const SparkTokenPrompt *const pair[2], FILE *json,
                       uint32_t first_pair) {
    size_t mark = g_msr_used;
    uint32_t n = o->new_tokens;
    uint32_t *buf = msr_take(2u * (n + 1u), sizeof(uint32_t));
    uint32_t *gen[2] = { buf, buf ? buf + n + 1u : 0 };
    uint64_t tot = 0u;
    SparkStatus st = buf ? SPARK_STATUS_OK : SPARK_STATUS_CAPACITY_EXCEEDED;
    for (uint32_t l = 0; st == SPARK_STATUS_OK && l < 2u; ++l) {
        st = SparkDeviceStageRunnerResetSequence(s->runner, l);
        if (st == SPARK_STATUS_OK)
            st = SessionPrefillSeq(s, l, pair[l]->tokens, pair[l]->count, &gen[l][0]);
    }
    if (st == SPARK_STATUS_OK)
        st = StepPairDecode(s, pair, n, gen, &tot);
    if (st == SPARK_STATUS_OK) {
        double secs = tot / 1e9, rps = 2.0 * n / secs;
        for (uint32_t l = 0; l < 2u; ++l) {
            fprintf(json, "%s{\"name\":\"%s\",\"batched_with\":\"%s\",\"generated\":[",
                    (first_pair && !l) ? "" : ",\n", pair[l]->name, pair[1u - l]->name);
            DumpU32Json(json, gen[l], n);
            fprintf(json, "],\"decode_steps\":%u,\"decode_seconds\":%.6f,\"rows_per_second\":%.4f}", n, secs, rps);
        }
        printf("pair %s + %s: %u two-row decode steps, %.3f rows/s\n", pair[0]->name, pair[1]->name, n, rps);
    }
    g_msr_used = mark;
    return st == SPARK_STATUS_OK ? 0 : 1;
}

static SparkStatus RunOneDecodePass(Session *s, const uint32_t *toks, uint32_t ptok, uint32_t steps, uint64_t *sns) {
    SparkDeviceStageRunnerResult res;
    uint32_t tok = 0u;
    SparkStatus st = SparkDeviceStageRunnerResetSequence(s->runner, 0u);
    if (st == SPARK_STATUS_OK)
        st = SessionPrefillSeq(s, 0u, toks, ptok, &tok);
    for (uint32_t i = 0; st == SPARK_STATUS_OK && i < steps; ++i) {
        uint64_t t0 = NowNs();
        st = SessionStepOne(s, &tok, ptok + i, &res);
        sns[i] = NowNs() - t0;
        if (st == SPARK_STATUS_OK)
            tok = res.argmax[0];
    }
    return st;
}

static uint64_t ReportDecodeRun(FILE *json, uint32_t rep, uint32_t steps, uint64_t *sns) {
    uint64_t sum = 0u;
    for (uint32_t i = 0; i < steps; ++i)
        sum += sns[i];
    SortU64(sns, steps);
    double tps = steps / (sum / 1e9), med = sns[steps / 2u] / 1e6;
    fprintf(json,
            "%s{\"warmup\":%s,\"seconds\":%.6f,\"tokens_per_second\":%.4f,"
            "\"step_ms_median\":%.4f,\"step_ms_p90\":%.4f}",
            rep ? "," : "", rep ? "false" : "true", sum / 1e9, tps, med, sns[(steps * 9u) / 10u] / 1e6);
    printf("decode run %u%s: %.3f tok/s (median step %.3f ms)\n", rep, rep ? "" : " (warm-up)", tps, med);
    return sum;
}

static int32_t BenchDecode(Session *s, const RunOptions *o, const uint32_t *toks, uint32_t ptok, FILE *json) {
    size_t mark = g_msr_used;
    uint32_t steps = o->new_tokens;
    uint64_t *tot = msr_take(o->repeats + 1u + steps, sizeof(uint64_t));
    uint64_t *sns = tot ? tot + o->repeats + 1u : 0;
    SparkStatus st = tot ? SPARK_STATUS_OK : SPARK_STATUS_CAPACITY_EXCEEDED;
    fprintf(json, "\"decode\":{\"prompt_tokens\":%u,\"output_tokens\":%u,\"runs\":[", ptok, steps);
    for (uint32_t r = 0; st == SPARK_STATUS_OK && r <= o->repeats; ++r) {
        st = RunOneDecodePass(s, toks, ptok, steps, sns);
        if (st == SPARK_STATUS_OK)
            tot[r] = ReportDecodeRun(json, r, steps, sns);
    }
    if (st == SPARK_STATUS_OK) {
        double b = 0.0;
        SortU64(tot + 1, o->repeats);
        double tps = steps / (tot[1u + o->repeats / 2u] / 1e9);
        for (uint32_t i = 0; i < steps; ++i)
            b += SparkDeviceStageRunnerDecodeBytes(s->runner, ptok + i + 1u) / steps;
        fprintf(json, "],\"median_tokens_per_second\":%.4f,\"bytes_per_token_mean\":%.0f}", tps, b);
        printf("decode median of %u: %.3f tok/s\n", o->repeats, tps);
    }
    g_msr_used = mark;
    return st == SPARK_STATUS_OK ? 0 : 1;
}

static int32_t BenchPrefill(Session *s, const RunOptions *o, const uint32_t *toks, uint32_t cnt, FILE *json) {
    size_t mark = g_msr_used;
    uint64_t *ns = msr_take(o->repeats + 1u, sizeof(uint64_t));
    SparkStatus st = ns ? SPARK_STATUS_OK : SPARK_STATUS_CAPACITY_EXCEEDED;
    fprintf(json, ",\"prefill_%u\":{\"chunk_rows\":%u,\"runs_seconds\":[", cnt, o->prefill_rows);
    for (uint32_t r = 0; st == SPARK_STATUS_OK && r <= o->repeats; ++r) {
        st = SparkDeviceStageRunnerResetSequence(s->runner, 0u);
        uint64_t t0 = NowNs();
        if (st == SPARK_STATUS_OK)
            st = SessionPrefillSeq(s, 0u, toks, cnt, 0);
        ns[r] = NowNs() - t0;
        if (st == SPARK_STATUS_OK) {
            fprintf(json, "%s%.6f", r ? "," : "", ns[r] / 1e9);
            printf("prefill %u run %u%s: %.2f tok/s\n", cnt, r, r ? "" : " (warm-up)", cnt / (ns[r] / 1e9));
        }
    }
    if (st == SPARK_STATUS_OK) {
        SortU64(ns + 1, o->repeats);
        fprintf(json, "],\"warmup_discarded\":true,\"median_tokens_per_second\":%.4f}",
                cnt / (ns[1u + o->repeats / 2u] / 1e9));
    }
    g_msr_used = mark;
    return st == SPARK_STATUS_OK ? 0 : 1;
}

static uint32_t *SynthesizeAt(const SparkTokenPrompts *ps, uint32_t cnt, uint64_t off) {
    uint64_t tot = 0u;
    uint32_t fill = 0u;
    uint32_t *toks = msr_take(cnt, sizeof(uint32_t));
    for (uint32_t i = 0; i < ps->count; ++i)
        tot += ps->prompts[i].count;
    if (!toks || !tot)
        return toks;
    off %= tot;
    for (uint32_t i = 0; fill < cnt; i = (i + 1u) % ps->count) {
        const SparkTokenPrompt *p = &ps->prompts[i];
        if (off >= p->count) {
            off -= p->count;
            continue;
        }
        uint32_t sk = (uint32_t)off;
        off = 0u;
        uint32_t tk = p->count - sk < cnt - fill ? p->count - sk : cnt - fill;
        memcpy(toks + fill, p->tokens + sk, tk * sizeof(uint32_t));
        fill += tk;
    }
    return toks;
}

static int32_t RunBench(Session *s, const RunOptions *o, const SparkTokenPrompts *ps,
                        const SparkDeviceStageRunnerInfo *info) {
    size_t mark = g_msr_used;
    FILE *json = OpenOut(o, "bench", ".metal.json", "w");
    uint32_t *dp = SynthesizeAt(ps, 1024u, 0u);
    uint32_t *sp = SynthesizeAt(ps, 1024u, 0u);
    uint32_t *lp = SynthesizeAt(ps, o->bench_long_tokens, 0u);
    int32_t fail = (!json || !dp || !sp || !lp) ? 1 : 0;
    if (!fail) {
        fprintf(json,
                "{\"device\":\"%s\",\"target\":\"%s\",\"pack_bytes\":%" PRIu64 ",\"streamed_bytes_per_token\":%" PRIu64
                ",\"streamed_bytes_per_chunk\":%" PRIu64 ",",
                info->device, info->target, info->pack_bytes, info->streamed_bytes_per_token,
                info->streamed_bytes_per_chunk);
        fail = BenchDecode(s, o, dp, 1024u, json);
    }
    if (!fail)
        fail = BenchPrefill(s, o, sp, 1024u, json);
    if (!fail)
        fail = BenchPrefill(s, o, lp, o->bench_long_tokens, json);
    if (json) {
        fprintf(json, "}\n");
        fclose(json);
    }
    g_msr_used = mark;
    return fail;
}

typedef struct LadderTrace {
    uint32_t *tok;
    uint32_t *sec;
    float *gap;
    size_t stride;
} LadderTrace;

typedef struct MsrLadderCtx {
    Session *s;
    const RunOptions *o;
    uint32_t **prompt;
    uint32_t *tok;
    uint32_t *first;
    uint64_t *ns;
    LadderTrace solo;
    LadderTrace run;
    uint32_t vocab;
} MsrLadderCtx;

static void FindTop2(const float *lg, uint32_t vocab, uint32_t *f, uint32_t *sec, float *gap) {
    uint32_t a = lg[1] > lg[0] ? 1u : 0u, b = 1u - a;
    for (uint32_t i = 2u; i < vocab; ++i) {
        if (lg[i] > lg[a]) {
            b = a;
            a = i;
        } else if (lg[i] > lg[b]) {
            b = i;
        }
    }
    *f = a;
    *sec = b;
    *gap = lg[a] - lg[b];
}

static void RecordLadderLane(const MsrLadderCtx *c, const SparkDeviceStageRunnerResult *res, uint32_t l, uint32_t idx,
                             LadderTrace *tr) {
    c->s->kept[l] = 1u;
    c->tok[l] = res->argmax[l];
    if (!tr)
        return;
    uint32_t t1 = 0u;
    size_t at = (size_t)l * tr->stride + idx;
    FindTop2(res->logits + (size_t)l * res->logit_stride, c->vocab, &t1, &tr->sec[at], &tr->gap[at]);
    tr->tok[at] = c->tok[l];
    if (t1 != c->tok[l])
        tr->gap[at] = 0.0f;
}

static SparkStatus LadderDecode(MsrLadderCtx *c, uint32_t batch, LadderTrace *tr, uint64_t *out_ns) {
    uint32_t steps = c->o->new_tokens, ptok = c->o->prompt_tokens;
    SparkStatus st = SPARK_STATUS_OK;
    uint64_t t0 = NowNs();
    for (uint32_t i = 0; st == SPARK_STATUS_OK && i < steps; ++i) {
        SparkDeviceStageRunnerBatch b;
        SparkDeviceStageRunnerResult res;
        for (uint32_t l = 0; l < batch; ++l) {
            c->s->positions[l] = ptok + i;
            c->s->sequence[l] = l;
            c->s->rows[l] = l;
        }
        memset(&b, 0, sizeof(b));
        b.rows = batch;
        b.token_ids = c->tok;
        b.positions = c->s->positions;
        b.sequence_of_row = c->s->sequence;
        b.head_rows = batch;
        b.head_row_index = c->s->rows;
        b.verify = c->o->exact_rows;
        st = SparkDeviceStageRunnerStep(c->s->runner, &b, &res);
        for (uint32_t l = 0; st == SPARK_STATUS_OK && l < batch; ++l)
            RecordLadderLane(c, &res, l, i, tr);
        if (st == SPARK_STATUS_OK && c->o->exact_rows)
            st = SparkDeviceStageRunnerKeepRows(c->s->runner, c->s->kept, batch);
    }
    *out_ns = NowNs() - t0;
    return st;
}

static SparkStatus LadderPrefill(MsrLadderCtx *c, uint32_t batch) {
    SparkStatus st = SPARK_STATUS_OK;
    for (uint32_t l = 0; st == SPARK_STATUS_OK && l < batch; ++l) {
        st = SparkDeviceStageRunnerResetSequence(c->s->runner, l);
        if (st == SPARK_STATUS_OK)
            st = SessionPrefillSeq(c->s, l, c->prompt[l], c->o->prompt_tokens, &c->tok[l]);
    }
    return st;
}

static SparkStatus RunSoloRefs(MsrLadderCtx *c) {
    uint32_t most = c->o->max_batch, steps = c->o->new_tokens;
    uint64_t tot = 0u;
    SparkStatus st = SPARK_STATUS_OK;
    for (uint32_t l = 0; st == SPARK_STATUS_OK && l < most; ++l) {
        size_t base = (size_t)l * steps;
        LadderTrace vw = { c->solo.tok + base, c->solo.sec + base, c->solo.gap + base, steps };
        uint64_t el = 0u;
        st = SparkDeviceStageRunnerResetSequence(c->s->runner, 0u);
        if (st == SPARK_STATUS_OK)
            st = SessionPrefillSeq(c->s, 0u, c->prompt[l], c->o->prompt_tokens, &c->tok[0]);
        c->first[l] = c->tok[0];
        if (st == SPARK_STATUS_OK)
            st = LadderDecode(c, 1u, &vw, &el);
        tot += el;
    }
    if (st == SPARK_STATUS_OK)
        printf("solo references: %u sequences x %u steps in %.2f s\n", most, steps, tot / 1e9);
    return st;
}

static uint32_t EmitLadderDivergences(FILE *json, const MsrLadderCtx *c, uint32_t batch) {
    uint32_t steps = c->o->new_tokens, id = 0u;
    uint32_t dv = 0u;
    for (uint32_t l = 0; l < batch; ++l) {
        size_t base = (size_t)l * steps;
        uint32_t i = 0u;
        for (; i < steps && c->run.tok[base + i] == c->solo.tok[base + i]; ++i) {
        }
        if (i == steps) {
            ++id;
            continue;
        }
        size_t at = base + i;
        const LadderTrace *so = &c->solo, *rn = &c->run;
        fprintf(json,
                "%s{\"sequence\":%u,\"step\":%u,\"solo_token\":%u,\"solo_second\":%u,\"solo_gap\":%.6g,"
                "\"batch_token\":%u,\"batch_second\":%u,\"batch_gap\":%.6g}",
                dv ? "," : "", l, i, so->tok[at], so->sec[at], so->gap[at], rn->tok[at], rn->sec[at], rn->gap[at]);
        ++dv;
    }
    return id;
}

static SparkStatus RunLadderOneRep(MsrLadderCtx *c, uint32_t batch, uint32_t rep, uint32_t *nd) {
    uint32_t steps = c->o->new_tokens;
    SparkStatus st = LadderPrefill(c, batch);
    if (st != SPARK_STATUS_OK)
        return st;
    for (uint32_t l = 0; l < batch; ++l)
        *nd += c->tok[l] != c->first[l] ? 1u : 0u;
    st = LadderDecode(c, batch, rep ? 0 : &c->run, &c->ns[rep]);
    if (st != SPARK_STATUS_OK || !rep)
        return st;
    for (uint32_t l = 0; l < batch; ++l)
        *nd += c->tok[l] != c->run.tok[(size_t)l * steps + steps - 1u] ? 1u : 0u;
    return SPARK_STATUS_OK;
}

static SparkStatus RunLadderBatch(MsrLadderCtx *c, uint32_t entry, FILE *json) {
    uint32_t b = c->o->batches[entry], steps = c->o->new_tokens;
    uint32_t nd = 0u;
    for (uint32_t r = 0; r <= c->o->repeats; ++r) {
        SparkStatus st = RunLadderOneRep(c, b, r, &nd);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    SortU64(c->ns + 1, c->o->repeats);
    double med = c->ns[1u + c->o->repeats / 2u], ps_tps = steps / (med / 1e9);
    fprintf(json,
            "%s\n{\"batch\":%u,\"step_ms\":%.4f,\"per_sequence_tokens_per_second\":%.4f,"
            "\"aggregate_tokens_per_second\":%.4f,\"runs_seconds\":[",
            entry ? "," : "", b, med / 1e6 / steps, ps_tps, b * ps_tps);
    for (uint32_t r = 0; r <= c->o->repeats; ++r)
        fprintf(json, "%s%.6f", r ? "," : "", c->ns[r] / 1e9);
    fprintf(json, "],\"warmup_discarded\":true,\"divergences\":[");
    uint32_t id = EmitLadderDivergences(json, c, b);
    fprintf(json, "],\"sequences_identical_to_solo\":%u,\"nondeterministic\":%u}", id, nd);
    printf("B%u: step %.3f ms, %.3f tok/s per sequence, %.2f tok/s aggregate, %u/%u sequences identical to solo%s\n",
           b, med / 1e6 / steps, ps_tps, b * ps_tps, id, b, nd ? ", NONDETERMINISTIC" : "");
    fflush(stdout);
    return SPARK_STATUS_OK;
}

static bool InitLadderBuffers(MsrLadderCtx *c, const SparkTokenPrompts *ps) {
    uint32_t m = c->o->max_batch, steps = c->o->new_tokens;
    size_t cells = (size_t)m * steps;
    uint32_t *ub = msr_take(2u * m + 4u * cells, sizeof(uint32_t));
    float *fb = msr_take(2u * cells, sizeof(float));
    c->prompt = msr_take(m, sizeof(uint32_t *));
    c->ns = msr_take(c->o->repeats + 1u, sizeof(uint64_t));
    if (!ub || !fb || !c->prompt || !c->ns)
        return false;
    c->tok = ub;
    c->first = ub + m;
    c->solo = (LadderTrace){ ub + 2u * m, ub + 2u * m + cells, fb, steps };
    c->run = (LadderTrace){ ub + 2u * m + 2u * cells, ub + 2u * m + 3u * cells, fb + cells, steps };
    for (uint32_t l = 0; l < m; ++l) {
        c->prompt[l] = SynthesizeAt(ps, c->o->prompt_tokens, (uint64_t)l * RUN_PROMPT_STRIDE);
        if (!c->prompt[l])
            return false;
    }
    return true;
}

static int32_t RunLadder(Session *s, const RunOptions *o, const SparkTokenPrompts *ps,
                         const SparkDeviceStageRunnerInfo *info) {
    size_t mark = g_msr_used;
    FILE *json = OpenOut(o, "ladder", ".metal.json", "w");
    MsrLadderCtx c;
    memset(&c, 0, sizeof(c));
    c.s = s;
    c.o = o;
    c.vocab = info->vocab;
    SparkStatus st = (json && InitLadderBuffers(&c, ps)) ? SPARK_STATUS_OK : SPARK_STATUS_CAPACITY_EXCEEDED;
    if (st == SPARK_STATUS_OK) {
        fprintf(json,
                "{\"device\":\"%s\",\"streamed_bytes_per_token\":%" PRIu64
                ",\"prompt_tokens\":%u,\"decode_steps\":%u,\"repeats\":%u,\"exact_rows\":%s,\"batches\":[",
                info->device, info->streamed_bytes_per_token, o->prompt_tokens, o->new_tokens, o->repeats,
                o->exact_rows ? "true" : "false");
        st = RunSoloRefs(&c);
    }
    for (uint32_t e = 0; st == SPARK_STATUS_OK && e < o->batch_count; ++e)
        st = RunLadderBatch(&c, e, json);
    if (json) {
        fprintf(json, "\n]}\n");
        fclose(json);
    }
    g_msr_used = mark;
    return st == SPARK_STATUS_OK ? 0 : 1;
}
