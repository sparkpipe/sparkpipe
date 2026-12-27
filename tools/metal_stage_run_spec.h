#pragma once

typedef struct SpecRun {
    SparkSpeculationFrameModel *model;
    uint32_t *tokens;
    uint32_t count;
    uint32_t frames;
    uint32_t drafted;
    uint32_t accepted;
    uint32_t tree_frames;
    uint32_t branches;
    uint32_t off_trunk;
    uint64_t ns;
} SpecRun;

static SparkStatus SpecFrame(Session *s, const uint32_t *rows, uint32_t cnt, uint32_t first,
                             SparkDeviceStageRunnerResult *res) {
    SparkDeviceStageRunnerBatch b;
    const uint32_t *par = s->parents[0] == SPARK_SPECULATION_TREE_FRAME_NO_ROW ? s->parents : 0;
    for (uint32_t r = 0; r < cnt; ++r) {
        s->positions[r] = (par && r) ? s->positions[par[r]] + 1u : first + r;
        s->sequence[r] = 0u;
        s->rows[r] = r;
    }
    memset(&b, 0, sizeof(b));
    b.rows = cnt;
    b.token_ids = rows;
    b.positions = s->positions;
    b.sequence_of_row = s->sequence;
    b.head_rows = cnt;
    b.head_row_index = s->rows;
    b.verify = 1u;
    b.parent_rows = par;
    return SparkDeviceStageRunnerStep(s->runner, &b, res);
}

typedef struct MsrTreeBuild {
    const uint32_t *hist;
    const SparkSpeculationLookupMatch *m;
    uint32_t *frame;
    uint32_t *par;
    uint32_t len;
    uint32_t nm;
    uint32_t max_br;
} MsrTreeBuild;

static uint32_t TryAppendTreeBranch(MsrTreeBuild *tb, uint32_t mi, uint32_t trunk, uint32_t rows) {
    const uint32_t *alt = tb->hist + tb->m[mi].source_end + 1u;
    uint32_t avail = tb->len - 1u - tb->m[mi].source_end, fk = 1u;
    while (fk < trunk && fk <= avail && alt[fk - 1u] == tb->frame[fk])
        ++fk;
    if (fk >= trunk || fk > avail)
        return 0u;
    for (uint32_t sb = 1u; sb < rows; ++sb)
        if (tb->par[sb] == fk - 1u && tb->frame[sb] == alt[fk - 1u])
            return 0u;
    uint32_t cnt = avail - (fk - 1u);
    if (cnt > trunk - fk)
        cnt = trunk - fk;
    if (cnt > SPARK_DEVICE_STAGE_VERIFY_ROWS - rows)
        cnt = SPARK_DEVICE_STAGE_VERIFY_ROWS - rows;
    for (uint32_t s = 0; s < cnt; ++s) {
        tb->frame[rows + s] = alt[fk - 1u + s];
        tb->par[rows + s] = s ? rows + s - 1u : fk - 1u;
    }
    return cnt;
}

static uint32_t SpecTreeBranches(const Session *s, MsrTreeBuild *tb, uint32_t rows) {
    uint32_t trunk = rows, br = 0u;
    if (!s->tree_verify || !tb->max_br || trunk < 2u)
        return rows;
    for (uint32_t i = 1u; i < tb->nm && br < tb->max_br; ++i) {
        uint32_t add = TryAppendTreeBranch(tb, i, trunk, rows);
        if (add) {
            rows += add;
            ++br;
        }
    }
    return rows;
}

typedef struct MsrSpecState {
    Session *s;
    const RunOptions *o;
    SpecRun *run;
    SparkSpeculationHazard haz[SPARK_SPECULATION_FRAME_CLASSES];
    SparkSpeculationLookupIndex idx;
    uint32_t *hist;
    uint32_t len;
    uint32_t next;
    uint32_t proven;
    uint32_t spec;
} MsrSpecState;

static uint32_t SpecChoose(MsrSpecState *st, uint32_t mlen, uint32_t feas, uint32_t *fcls) {
    SparkSpeculationFrameRequest q;
    SparkSpeculationFrameChoice ch;
    memset(&q, 0, sizeof(q));
    *fcls = SparkSpeculationFrameClass(mlen, 0u);
    q.feasible = feas;
    q.context = st->len;
    q.match_length = mlen;
    q.lanes = 1u;
    q.proven_drafts = st->proven;
    SparkSpeculationFrameChoose(st->run->model, &st->haz[*fcls], &q, &ch);
    return ch.drafts < feas ? ch.drafts : feas;
}

typedef struct MsrVerifyOut {
    uint32_t frame[SPARK_DEVICE_STAGE_VERIFY_ROWS];
    uint32_t path[SPARK_DEVICE_STAGE_VERIFY_ROWS];
    uint32_t drafts;
    uint32_t rows;
    uint32_t fcls;
    uint32_t acc;
    uint32_t t_acc;
    uint32_t brow;
} MsrVerifyOut;

static void PrepareVerifyFrame(MsrSpecState *st, MsrVerifyOut *v) {
    SparkSpeculationLookupMatch m[RUN_TREE_MATCHES];
    uint32_t nm = 0u;
    uint32_t *par = st->s->parents;
    memset(m, 0, sizeof(m));
    memset(v, 0, sizeof(*v));
    if (st->spec &&
        SparkSpeculationLookupIndexFindRanked(&st->idx, st->hist, RUN_LOOKUP_MAX_MATCH, RUN_LOOKUP_CANDIDATES, m,
                                              RUN_TREE_MATCHES, &nm) == SPARK_STATUS_OK &&
        nm) {
        uint32_t av = st->len - 1u - m[0].source_end;
        v->drafts = SpecChoose(st, m[0].match_length, av < st->o->draft_max ? av : st->o->draft_max, &v->fcls);
    }
    v->frame[0] = st->next;
    if (v->drafts)
        memcpy(v->frame + 1, st->hist + m[0].source_end + 1u, v->drafts * sizeof(uint32_t));
    par[0] = SPARK_SPECULATION_TREE_FRAME_NO_ROW;
    for (uint32_t r = 1u; r <= v->drafts; ++r)
        par[r] = r - 1u;
    MsrTreeBuild tb = { st->hist, m, v->frame, par, st->len, nm, st->o->tree_branches };
    v->rows = SpecTreeBranches(st->s, &tb, v->drafts + 1u);
    if (v->rows <= v->drafts + 1u)
        par[0] = 0u;
}

static SparkStatus ResolveVerifiedPath(MsrSpecState *st, MsrVerifyOut *v, const SparkDeviceStageRunnerResult *res) {
    uint32_t *par = st->s->parents;
    SpecRun *run = st->run;
    if (v->rows > v->drafts + 1u) {
        uint32_t pb[2] = { 0u, SparkSpeculationTreeResolvePath(par, v->frame, res->argmax, v->rows, v->path) };
        v->acc = pb[1] - 1u;
        while (v->t_acc < v->acc && v->path[v->t_acc + 1u] == v->t_acc + 1u)
            ++v->t_acc;
        v->brow = v->path[v->acc];
        ++run->tree_frames;
        run->off_trunk += v->acc - v->t_acc;
        for (uint32_t k = v->drafts + 1u; k < v->rows; ++k)
            run->branches += par[k] != k - 1u ? 1u : 0u;
        return SparkDeviceStageRunnerKeepPath(st->s->runner, v->path, pb, 1u);
    }
    while (v->acc < v->drafts && res->argmax[v->acc] == v->frame[v->acc + 1u])
        ++v->acc;
    v->t_acc = v->acc;
    v->brow = v->acc;
    for (uint32_t k = 0; k <= v->acc; ++k)
        v->path[k] = k;
    if (!v->drafts)
        return SPARK_STATUS_OK;
    uint32_t kept = v->acc + 1u;
    return SparkDeviceStageRunnerKeepRows(st->s->runner, &kept, 1u);
}

static void ObserveDraftFrame(MsrSpecState *st, const MsrVerifyOut *v, uint64_t el) {
    SpecRun *run = st->run;
    uint64_t obs = st->o->tp_degree > 1u ? 10000000ull + (uint64_t)(v->rows - 1u) * 1500000ull : el;
    SparkSpeculationFrameObserveFrame(run->model, v->rows, st->len, obs);
    SparkSpeculationHazardObserve(&run->model->classes[v->fcls], v->drafts, v->t_acc,
                                  SPARK_SPECULATION_FRAME_ENGINE_DECAY);
    SparkSpeculationHazardObserve(&st->haz[v->fcls], v->drafts, v->t_acc, SPARK_SPECULATION_FRAME_REQUEST_DECAY);
    if (v->t_acc > st->proven)
        st->proven = v->t_acc;
    ++run->frames;
    run->drafted += v->rows - 1u;
    run->accepted += v->acc;
}

static SparkStatus StepSpecIteration(MsrSpecState *st, bool *early) {
    SparkDeviceStageRunnerResult res;
    MsrVerifyOut v;
    uint32_t pos = st->len;
    st->hist[st->len++] = st->next;
    st->run->tokens[st->run->count++] = st->next;
    SparkStatus rc = SparkSpeculationLookupIndexAppend(&st->idx, st->hist, st->len);
    if (rc != SPARK_STATUS_OK)
        return rc;
    PrepareVerifyFrame(st, &v);
    uint64_t t0 = NowNs();
    if (!v.drafts) {
        rc = SessionStepOne(st->s, &st->next, pos, &res);
        if (rc == SPARK_STATUS_OK)
            SparkSpeculationFrameObserveChain(st->run->model, 1u, st->len,
                                              st->o->tp_degree > 1u ? 10000000ull : NowNs() - t0);
    } else {
        rc = SpecFrame(st->s, v.frame, v.rows, pos, &res);
    }
    if (rc != SPARK_STATUS_OK)
        return rc;
    rc = ResolveVerifiedPath(st, &v, &res);
    if (v.drafts)
        ObserveDraftFrame(st, &v, NowNs() - t0);
    uint32_t k = 0u;
    for (; k < v.acc && st->run->count < st->o->new_tokens; ++k) {
        uint32_t tok = v.frame[v.path[k + 1u]];
        st->hist[st->len++] = tok;
        st->run->tokens[st->run->count++] = tok;
    }
    *early = k < v.acc;
    st->next = res.argmax[v.brow];
    return rc;
}

static SparkStatus SpecGreedy(Session *s, const RunOptions *o, const SparkTokenPrompt *p, uint32_t spec, SpecRun *run) {
    size_t mark = g_msr_used;
    uint32_t cap = p->count + o->new_tokens + o->draft_max + 2u;
    MsrSpecState st;
    memset(&st, 0, sizeof(st));
    st.s = s;
    st.o = o;
    st.run = run;
    st.spec = spec;
    st.len = p->count;
    uint32_t *buf = msr_take(2u * cap + RUN_LOOKUP_BUCKETS, sizeof(uint32_t));
    st.hist = buf;
    SparkStatus rc = (buf && run->tokens)
                         ? SparkSpeculationLookupIndexBind(&st.idx, buf + 2u * cap, RUN_LOOKUP_BUCKETS, buf + cap, cap,
                                                           RUN_LOOKUP_GRAM)
                         : SPARK_STATUS_CAPACITY_EXCEEDED;
    if (rc == SPARK_STATUS_OK)
        rc = SparkDeviceStageRunnerResetSequence(s->runner, 0u);
    if (rc == SPARK_STATUS_OK)
        rc = SessionPrefillSeq(s, 0u, p->tokens, p->count, &st.next);
    if (buf)
        memcpy(st.hist, p->tokens, p->count * sizeof(uint32_t));
    run->count = run->frames = run->drafted = run->accepted = 0u;
    run->tree_frames = run->branches = run->off_trunk = 0u;
    memset(run->model->classes, 0, sizeof(run->model->classes));
    uint64_t t0 = NowNs();
    bool early = false;
    while (rc == SPARK_STATUS_OK && !early && run->count < o->new_tokens)
        rc = StepSpecIteration(&st, &early);
    run->ns = NowNs() - t0;
    g_msr_used = mark;
    return rc;
}

static SparkStatus TimeVerifyFrameSize(Session *s, const RunOptions *o, const SparkTokenPrompt *p, uint32_t frows,
                                       double *med) {
    size_t mark = g_msr_used;
    uint32_t reps = o->repeats;
    double *vf = msr_take(2u * (reps + 1u), sizeof(double));
    double *kp = vf ? vf + reps + 1u : 0;
    SparkStatus rc = vf ? SPARK_STATUS_OK : SPARK_STATUS_CAPACITY_EXCEEDED;
    SparkDeviceStageRunnerResult res;
    uint32_t next = 0u;
    s->parents[0] = 0u;
    for (uint32_t r = 0; rc == SPARK_STATUS_OK && r <= reps; ++r) {
        rc = SparkDeviceStageRunnerResetSequence(s->runner, 0u);
        if (rc == SPARK_STATUS_OK)
            rc = SessionPrefillSeq(s, 0u, p->tokens, p->count, &next);
        uint64_t t0 = NowNs();
        if (rc == SPARK_STATUS_OK)
            rc = SpecFrame(s, p->tokens, frows, p->count, &res);
        vf[r] = (NowNs() - t0) / 1e6;
        t0 = NowNs();
        if (rc == SPARK_STATUS_OK)
            rc = SparkDeviceStageRunnerKeepRows(s->runner, &frows, 1u);
        kp[r] = (NowNs() - t0) / 1e6;
    }
    if (rc == SPARK_STATUS_OK) {
        SortF64(vf + 1, reps);
        SortF64(kp + 1, reps);
        med[0] = vf[1u + reps / 2u];
        med[1] = kp[1u + reps / 2u];
    }
    g_msr_used = mark;
    return rc;
}

static SparkStatus SpecCostCurve(Session *s, const RunOptions *o, const SparkTokenPrompt *p,
                                 SparkSpeculationFrameModel *m, FILE *json) {
    SparkStatus rc = SPARK_STATUS_OK;
    fprintf(json, "\"verify_frames\":[");
    for (uint32_t i = 0; rc == SPARK_STATUS_OK && i < RUN_FRAME_SIZES; ++i) {
        uint32_t fr = run_frame_sizes[i];
        double med[2] = { 0.0, 0.0 };
        rc = TimeVerifyFrameSize(s, o, p, fr, med);
        if (rc != SPARK_STATUS_OK)
            break;
        uint64_t ns = o->tp_degree > 1u ? 10000000ull + (uint64_t)(fr - 1u) * 1500000ull
                                        : (uint64_t)((med[0] + (fr > 1u ? med[1] : 0.0)) * 1e6);
        for (uint32_t r = 0; r < o->repeats; ++r)
            if (fr == 1u)
                SparkSpeculationFrameObserveChain(m, 1u, p->count, ns);
            else
                SparkSpeculationFrameObserveFrame(m, fr, p->count, ns);
        fprintf(json, "%s{\"rows\":%u,\"verify_ms\":%.4f,\"keep_all_ms\":%.4f}", i ? "," : "", fr, med[0], med[1]);
        printf("verify frame %2u rows: %.3f ms, keeping all rows %.3f ms\n", fr, med[0], med[1]);
    }
    fprintf(json, "]");
    return rc;
}

typedef struct MsrSpecBench {
    Session *s;
    const RunOptions *o;
    SpecRun plain;
    SpecRun spec;
    double *pr;
    double *sr;
    FILE *json;
    uint32_t id;
} MsrSpecBench;

static void LogSpecPrompt(const MsrSpecBench *sb, const SparkTokenPrompt *p, uint32_t idx, uint32_t same) {
    uint32_t r = sb->o->repeats;
    const SpecRun *sr = &sb->spec;
    double pm = sb->pr[1u + r / 2u], sm = sb->sr[1u + r / 2u];
    fprintf(sb->json,
            "%s{\"name\":\"%s\",\"prompt_tokens\":%u,\"tokens_identical\":%u,\"plain_tokens_per_second\":%.4f,"
            "\"spec_tokens_per_second\":%.4f,\"plain_runs_tokens_per_second\":[%.4f,%.4f],"
            "\"spec_runs_tokens_per_second\":[%.4f,%.4f],\"frames\":%u,\"drafted\":%u,\"accepted\":%u,"
            "\"tree_frames\":%u,\"branches\":%u,\"accepted_off_trunk\":%u,\"spec_tokens\":[",
            idx ? "," : "", p->name, p->count, same, pm, sm, sb->pr[1], sb->pr[r], sb->sr[1], sb->sr[r], sr->frames,
            sr->drafted, sr->accepted, sr->tree_frames, sr->branches, sr->off_trunk);
    DumpU32Json(sb->json, sr->tokens, sr->count);
    fprintf(sb->json, "]}");
    printf("%s: %u of %u tokens identical in every run; %.2f tok/s plain (%.2f-%.2f), %.2f tok/s with lookup "
           "speculation (%.2f-%.2f); %u frames, %u of %u drafts accepted, %u tree frames with %u branches, %u "
           "accepted off the trunk\n",
           p->name, same, sb->o->new_tokens, pm, sb->pr[1], sb->pr[r], sm, sb->sr[1], sb->sr[r], sr->frames,
           sr->accepted, sr->drafted, sr->tree_frames, sr->branches, sr->off_trunk);
    fflush(stdout);
}

static SparkStatus RunSpecOnePrompt(MsrSpecBench *sb, const SparkTokenPrompt *p, uint32_t idx) {
    uint32_t reps = sb->o->repeats, same = sb->o->new_tokens;
    SparkStatus rc = SPARK_STATUS_OK;
    for (uint32_t r = 0; rc == SPARK_STATUS_OK && r <= reps; ++r) {
        rc = SpecGreedy(sb->s, sb->o, p, 0u, &sb->plain);
        if (rc == SPARK_STATUS_OK)
            rc = SpecGreedy(sb->s, sb->o, p, 1u, &sb->spec);
        sb->pr[r] = sb->plain.count / (sb->plain.ns / 1e9);
        sb->sr[r] = sb->spec.count / (sb->spec.ns / 1e9);
        for (uint32_t t = 0; rc == SPARK_STATUS_OK && t < same; ++t)
            if (t >= sb->plain.count || t >= sb->spec.count || sb->plain.tokens[t] != sb->spec.tokens[t])
                same = t;
    }
    if (rc == SPARK_STATUS_OK) {
        sb->id += same == sb->o->new_tokens ? 1u : 0u;
        SortF64(sb->pr + 1, reps);
        SortF64(sb->sr + 1, reps);
        LogSpecPrompt(sb, p, idx, same);
    }
    return rc;
}

static int32_t RunSpec(Session *s, const RunOptions *o, const SparkTokenPrompts *gate, const SparkTokenPrompts *extra) {
    size_t mark = g_msr_used;
    MsrSpecBench sb;
    memset(&sb, 0, sizeof(sb));
    sb.s = s;
    sb.o = o;
    sb.json = OpenOut(o, "spec", ".metal.json", "w");
    SparkSpeculationFrameModel *m = msr_take(1u, sizeof(*m));
    double *rates = msr_take(2u * (o->repeats + 1u), sizeof(double));
    uint32_t *toks = msr_take(2u * o->new_tokens, sizeof(uint32_t));
    sb.pr = rates;
    sb.sr = rates ? rates + o->repeats + 1u : 0;
    sb.plain.model = m;
    sb.spec.model = m;
    sb.plain.tokens = toks;
    sb.spec.tokens = toks ? toks + o->new_tokens : 0;
    SparkStatus rc = (sb.json && m && rates && toks) ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
    if (rc == SPARK_STATUS_OK) {
        fprintf(sb.json,
                "{\"new_tokens\":%u,\"draft_max\":%u,\"repeats\":%u,"
                "\"lookup\":{\"gram\":%u,\"max_match\":%u,\"candidates\":%u},",
                o->new_tokens, o->draft_max, o->repeats, RUN_LOOKUP_GRAM, RUN_LOOKUP_MAX_MATCH, RUN_LOOKUP_CANDIDATES);
        rc = SpecCostCurve(s, o, &extra->prompts[0], m, sb.json);
        fprintf(sb.json, ",\"prompts\":[");
    }
    uint32_t tot = gate->count + extra->count;
    for (uint32_t i = 0; rc == SPARK_STATUS_OK && i < tot; ++i)
        rc = RunSpecOnePrompt(&sb, i < gate->count ? &gate->prompts[i] : &extra->prompts[i - gate->count], i);
    if (sb.json) {
        fprintf(sb.json, "],\"prompts_identical\":%u,\"prompt_count\":%u}\n", sb.id, tot);
        fclose(sb.json);
    }
    g_msr_used = mark;
    return (rc == SPARK_STATUS_OK && sb.id == tot) ? 0 : 1;
}
