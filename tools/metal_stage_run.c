#include "tools/metal_stage_run_common.h"

typedef struct RunOptions {
    const char *pack;
    const char *prompts;
    const char *mode;
    const char *out;
    const char *bench_prompt;
    uint32_t prefill_rows;
    uint32_t new_tokens;
    uint32_t repeats;
    uint32_t verify;
    uint32_t prompt_tokens;
    uint32_t batches[RUN_LADDER_MAX];
    uint32_t batch_count;
    uint32_t max_batch;
    const char *spec_prompts;
    const char *model;
    uint32_t draft_max;
    uint32_t tree_branches;
    const char *pin_routes;
    uint32_t exact_rows;
    uint32_t tp_degree;
    uint32_t tp_rank;
    uint32_t tp_process;
    const char *tp_hosts;
    uint32_t tp_port;
    uint32_t stream_weights;
    uint32_t bench_long_tokens;
    uint32_t decode_positions;
} RunOptions;

static uint64_t NowNs(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (uint64_t)now.tv_sec * 1000000000ull + (uint64_t)now.tv_nsec;
}

static int32_t Usage(const char *prog) {
    fprintf(stderr,
            "usage: %s --pack PACK --prompts PROMPTS.json --mode teacher|greedy|pairs|bench|ladder|spec --out DIR\n",
            prog);
    return 2;
}

static int32_t ParseU32Flag(const char *text, uint32_t *out) {
    char *end = 0;
    if (!text || text[0] < '0' || text[0] > '9')
        return -1;
    errno = 0;
    uint64_t v = strtoull(text, &end, 10);
    if (errno || end == text || *end || v > UINT32_MAX)
        return -1;
    *out = (uint32_t)v;
    return 0;
}

static const char *StepBatchToken(const char *cur, uint32_t *out) {
    if (*cur < '0' || *cur > '9')
        return 0;
    char *end = 0;
    errno = 0;
    uint64_t v = strtoull(cur, &end, 10);
    if (errno || end == cur || !v || v > UINT32_MAX)
        return 0;
    if (*end && (*end != ',' || !end[1]))
        return 0;
    *out = (uint32_t)v;
    return *end == ',' ? end + 1 : end;
}

static int32_t ParseBatchesFlag(const char *val, RunOptions *o) {
    if (!val || !*val)
        return -1;
    const char *cur = val;
    while (*cur && o->batch_count < RUN_LADDER_MAX) {
        uint32_t bv = 0u;
        cur = StepBatchToken(cur, &bv);
        if (!cur)
            return -1;
        o->batches[o->batch_count++] = bv;
        if (bv > o->max_batch)
            o->max_batch = bv;
    }
    return (cur && !*cur) ? 0 : -1;
}

static int32_t ParseStrFlag(const char *f, const char *v, RunOptions *o) {
    struct {
        const char *k;
        const char **p;
    } t[] = { { "--pack", &o->pack }, { "--prompts", &o->prompts }, { "--mode", &o->mode }, { "--out", &o->out },
              { "--bench-prompt", &o->bench_prompt }, { "--model", &o->model }, { "--spec-prompts", &o->spec_prompts },
              { "--pin-routes", &o->pin_routes }, { "--tp-hosts", &o->tp_hosts } };
    for (size_t i = 0; i < 9u; ++i)
        if (!strcmp(f, t[i].k)) {
            *t[i].p = v;
            return 1;
        }
    return 0;
}

static int32_t ParseU32Option(const char *f, const char *v, RunOptions *o) {
    struct {
        const char *k;
        uint32_t *p;
    } t[] = { { "--prefill-rows", &o->prefill_rows }, { "--new-tokens", &o->new_tokens }, { "--repeats", &o->repeats },
              { "--draft-max", &o->draft_max }, { "--tree-branches", &o->tree_branches }, { "--tp", &o->tp_degree },
              { "--bench-long-tokens", &o->bench_long_tokens }, { "--decode-positions", &o->decode_positions },
              { "--prompt-tokens", &o->prompt_tokens } };
    for (size_t i = 0; i < 9u; ++i)
        if (!strcmp(f, t[i].k))
            return !ParseU32Flag(v, t[i].p) ? 1 : -1;
    if (!strcmp(f, "--rank")) {
        o->tp_process = 1u;
        return !ParseU32Flag(v, &o->tp_rank) ? 1 : -1;
    }
    if (!strcmp(f, "--tp-port"))
        return (!ParseU32Flag(v, &o->tp_port) && o->tp_port <= 65535u) ? 1 : -1;
    return !strcmp(f, "--batches") && !ParseBatchesFlag(v, o) ? 1 : -1;
}

static int32_t ValidateRunOptions(RunOptions *o) {
    if (!o->pack || !o->prompts || !o->mode || !o->out)
        return -1;
    if (!o->prefill_rows || o->prefill_rows > 2048u || !o->repeats || !o->prompt_tokens)
        return -1;
    if (!o->bench_long_tokens || o->bench_long_tokens >= RUN_MAX_CONTEXT)
        return -1;
    if (!o->batch_count) {
        o->batches[0] = o->max_batch = 1u;
        o->batch_count = 1u;
    }
    if (o->max_batch > o->prefill_rows || !o->draft_max || o->draft_max >= SPARK_DEVICE_STAGE_VERIFY_ROWS)
        return -1;
    if (!strcmp(o->mode, "spec") && o->prefill_rows < 64u) {
        fprintf(stderr, "metal_stage_run: spec mode needs --prefill-rows at least 64 (it is %u)\n", o->prefill_rows);
        return -1;
    }
    return 0;
}

static int32_t ParseOptions(int32_t argc, char **argv, RunOptions *o) {
    memset(o, 0, sizeof(*o));
    o->prefill_rows = o->prompt_tokens = 1024u;
    o->bench_long_tokens = 8192u;
    o->new_tokens = 128u;
    o->repeats = 3u;
    o->draft_max = 15u;
    o->tree_branches = 2u;
    for (int32_t i = 1; i < argc; ++i) {
        const char *f = argv[i];
        if (!strcmp(f, "--verify-pack")) {
            o->verify = 1u;
            continue;
        }
        if (!strcmp(f, "--exact-rows")) {
            o->exact_rows = 1u;
            continue;
        }
        if (!strcmp(f, "--stream-weights")) {
            o->stream_weights = 1u;
            continue;
        }
        if (i + 1 >= argc)
            return -1;
        const char *v = argv[++i];
        if (!ParseStrFlag(f, v, o) && ParseU32Option(f, v, o) != 1)
            return -1;
    }
    return ValidateRunOptions(o);
}

#include "tools/metal_stage_run_bench.h"
#include "tools/metal_stage_run_spec.h"

static int32_t RunRankProcess(const RunOptions *o, SparkDeviceStageRunnerConfig *cfg, SparkDeviceCollective *col,
                              char *pack, size_t pbytes) {
    char htxt[4096];
    const char *hosts[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
    if (o->tp_degree < 2u || o->tp_rank >= o->tp_degree || o->tp_degree > SPARK_DEVICE_COLLECTIVE_MAX_RANKS ||
        strlen(o->pack) + 2u >= pbytes) {
        fprintf(stderr, "metal_stage_run: --rank needs --tp N with the rank below N\n");
        return 1;
    }
    snprintf(htxt, sizeof(htxt), "%s", o->tp_hosts ? o->tp_hosts : "");
    char *cur = htxt;
    for (uint32_t i = 0; i < o->tp_degree; ++i) {
        char *c = cur ? strchr(cur, ',') : 0;
        hosts[i] = (cur && *cur) ? cur : "127.0.0.1";
        if (c)
            *c = 0;
        cur = c ? c + 1 : 0;
    }
    (void)SparkDeviceRankPath(o->pack, o->tp_rank, pack, pbytes);
    uint16_t port = (uint16_t)(o->tp_port ? o->tp_port : 47100u);
    if (SparkDeviceCollectiveTb5Create(col, o->tp_degree, o->tp_rank, hosts, port) != SPARK_STATUS_OK)
        return 1;
    cfg->pack_path = pack;
    cfg->tp_rank = o->tp_rank;
    cfg->collective = col;
    return 0;
}

static void BuildRunnerConfig(const RunOptions *o, SparkDeviceStageRunnerConfig *cfg) {
    bool pairs = !strcmp(o->mode, "pairs");
    cfg->pack_path = o->pack;
    cfg->max_rows = o->prefill_rows;
    cfg->sequences = pairs ? 2u : 1u;
    cfg->max_context = RUN_MAX_CONTEXT;
    cfg->head_rows = !strcmp(o->mode, "teacher") ? o->prefill_rows : (pairs ? 2u : 1u);
    cfg->state_budget_bytes = RUN_STATE_BUDGET;
    if (!strcmp(o->mode, "spec")) {
        cfg->head_rows = SPARK_DEVICE_STAGE_VERIFY_ROWS;
    } else if (!strcmp(o->mode, "ladder")) {
        cfg->sequences = cfg->head_rows = o->max_batch;
        cfg->max_context = o->prompt_tokens + o->new_tokens + 1u;
        cfg->state_budget_bytes = RUN_LADDER_STATE_BUDGET;
    }
    cfg->linear_weight_codec = SPARK_WEIGHT_CODEC_BF16;
    cfg->verify_pack = o->verify;
    cfg->tp_degree = o->tp_degree;
    cfg->weight_segment_bytes = o->stream_weights ? RUN_WEIGHT_SEGMENT_BYTES : 0u;
}

static bool msr_init_session(Session *s, const SparkDeviceStageRunnerConfig *cfg, const RunOptions *o,
                             SparkDeviceStageRunnerInfo *info) {
    memset(s, 0, sizeof(*s));
    uint32_t cap = o->prefill_rows;
    uint32_t *buf = msr_take(6u * cap, sizeof(uint32_t));
    if (!buf || SparkDeviceStageRunnerOpen(&s->runner, cfg) != SPARK_STATUS_OK)
        return false;
    s->capacity = cap;
    s->rows = buf;
    s->positions = buf + cap;
    s->sequence = buf + 2u * cap;
    s->targets = buf + 3u * cap;
    s->kept = buf + 4u * cap;
    s->parents = buf + 5u * cap;
    SparkDeviceStageRunnerInfoGet(s->runner, info);
    s->layers = info->layers;
    s->tree_verify = info->tree_verify;
    return true;
}

static int32_t RunJsonListMode(Session *s, const RunOptions *o, const SparkTokenPrompts *ps, bool pairs) {
    FILE *json = OpenOut(o, pairs ? "pairs" : "greedy", ".metal.json", "w");
    if (!json)
        return 1;
    fprintf(json, "{\"new_tokens\":%u,\"prompts\":[\n", o->new_tokens);
    int32_t fail = 0;
    uint32_t step = pairs ? 2u : 1u;
    for (uint32_t i = 0; !fail && i + step - 1u < ps->count; i += step) {
        const SparkTokenPrompt *pr[2] = { &ps->prompts[i], &ps->prompts[i + (pairs ? 1u : 0u)] };
        fail = pairs ? RunPair(s, o, pr, json, !i) : RunGreedy(s, o, pr[0], json, !i);
    }
    fprintf(json, "\n]}\n");
    fclose(json);
    return fail;
}

static int32_t DispatchMode(Session *s, const RunOptions *o, const SparkTokenPrompts *ps,
                            const SparkTokenPrompts *extra, const SparkDeviceStageRunnerInfo *info) {
    if (!strcmp(o->mode, "teacher")) {
        int32_t fail = 0;
        for (uint32_t i = 0; !fail && i < ps->count; ++i)
            fail = RunTeacher(s, o, &ps->prompts[i], info->vocab);
        return fail;
    }
    bool pairs = !strcmp(o->mode, "pairs");
    if (pairs || !strcmp(o->mode, "greedy"))
        return RunJsonListMode(s, o, ps, pairs);
    if (!strcmp(o->mode, "bench"))
        return RunBench(s, o, ps, info);
    if (!strcmp(o->mode, "ladder"))
        return RunLadder(s, o, ps, info);
    return !strcmp(o->mode, "spec") ? RunSpec(s, o, ps, extra) : Usage("metal_stage_run");
}

static int32_t LoadSpecPromptsIfNeeded(const RunOptions *o, SparkTokenPrompts *extra) {
    memset(extra, 0, sizeof(*extra));
    if (strcmp(o->mode, "spec"))
        return 0;
    if (!o->spec_prompts || SparkTokenPromptsLoad(o->spec_prompts, extra) != SPARK_STATUS_OK) {
        fprintf(stderr, "metal_stage_run: spec mode needs --spec-prompts\n");
        return 1;
    }
    if (extra->prompts[0].count < 64u) {
        fprintf(stderr, "metal_stage_run: %s has %u tokens; it needs at least 64\n", extra->prompts[0].name,
                extra->prompts[0].count);
        SparkTokenPromptsFree(extra);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    RunOptions o;
    SparkTokenPrompts ps, extra;
    SparkDeviceStageRunnerConfig cfg;
    SparkDeviceStageRunnerInfo info;
    Session s;
    SparkDeviceCollective col;
    char rpack[4096];
    setvbuf(stdout, 0, _IOLBF, 0);
    memset(&col, 0, sizeof(col));
    memset(&cfg, 0, sizeof(cfg));
    if (ParseOptions((int32_t)argc, argv, &o))
        return Usage(argv[0]);
    cfg.model = RunModel(o.model, o.tp_degree);
    cfg.output_vocabulary = cfg.model ? RunModelOutputVocabulary(cfg.model) : 0u;
    if (!cfg.model || !cfg.output_vocabulary)
        return Usage(argv[0]);
    if (SparkTokenPromptsLoad(o.prompts, &ps) != SPARK_STATUS_OK)
        return 1;
    if (LoadSpecPromptsIfNeeded(&o, &extra)) {
        SparkTokenPromptsFree(&ps);
        return 1;
    }
    mkdir(o.out, 0755);
    BuildRunnerConfig(&o, &cfg);
    int32_t fail = o.tp_process ? RunRankProcess(&o, &cfg, &col, rpack, sizeof(rpack)) : 0;
    if (!fail && !msr_init_session(&s, &cfg, &o, &info)) {
        fail = 1;
    } else if (!fail) {
        fail = DispatchMode(&s, &o, &ps, &extra, &info);
        SparkDeviceStageRunnerClose(s.runner);
        if (s.routes.host)
            SparkDeviceFree(&s.routes);
    }
    if (col.context)
        SparkDeviceCollectiveTb5Destroy(&col);
    if (!strcmp(o.mode, "spec"))
        SparkTokenPromptsFree(&extra);
    SparkTokenPromptsFree(&ps);
    msr_destroy_arena();
    return fail ? 1 : 0;
}
