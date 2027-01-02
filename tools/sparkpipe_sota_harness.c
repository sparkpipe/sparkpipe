#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "sparkpipe_sota_harness.h"
#include "sparkpipe_cli_http.h"

typedef struct SparkSotaCliOpts {
    const char *mode;
    const char *backend;
    const char *host;
    uint32_t port;
    const char *models[16];
    uint32_t model_count;
    bool models_flag_seen;
    bool all_frontier;
    bool verify_sha256;
    bool require_packs;
    uint32_t max_tokens;
    const char *out_json;
    const char *contracts_path;
} SparkSotaCliOpts;

typedef struct SparkSotaProbeRes {
    double b1_tok_s;
    bool invariant;
} SparkSotaProbeRes;

static int32_t probe_one_request(const sp_url_t *url, const char *api_key,
    const char *payload, char *dst, double *rate_out)
{
    struct timespec t0;
    struct timespec t1;
    sp_http_req_t req = { "POST", url, api_key, payload, 120 };
    sp_http_resp_t resp;
    uint32_t toks = 0u;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (http_request(&req, &resp) != 0) {
        return -1;
    }
    if (resp.status_code < 200 || resp.status_code >= 300) {
        return -1;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (spark_sota_parse_completion_json(resp.body, resp.body_len, &toks, dst, 4096u) != 0) {
        return -1;
    }
    double dt = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    *rate_out = (double)toks / (dt < 1e-6 ? 1e-6 : dt);
    return 0;
}

static int32_t probe_live_b1(const SparkSotaCliOpts *o, const char *model_id,
    const char *api_key, SparkSotaProbeRes *out)
{
    char ep[256];
    char payload[512];
    char warmup[4096];
    char out1[4096];
    char out2[4096];
    sp_url_t url;
    if (spark_sota_build_endpoint(o->host, o->port, "/v1/chat/completions", ep, sizeof(ep)) != 0 ||
        parse_http_url(ep, "/v1/chat/completions", &url) != 0) {
        return -1;
    }
    snprintf(payload, sizeof(payload),
        "{\"model\":\"%s\",\"messages\":[{\"role\":\"user\","
        "\"content\":\"Derive sparse MoE TP4 decode roofline bounds in 8 steps.\"}],"
        "\"max_tokens\":%u,\"temperature\":0.0,\"seed\":42}", model_id, o->max_tokens);
    double best = 0.0;
    for (uint32_t i = 0u; i < 3u; ++i) {
        double rate = 0.0;
        char *dst = (i == 0u) ? warmup : ((i == 1u) ? out1 : out2);
        if (probe_one_request(&url, api_key, payload, dst, &rate) != 0) {
            return -1;
        }
        if (i > 0u && rate > best) {
            best = rate;
        }
    }
    out->b1_tok_s = best;
    out->invariant = (strcmp(out1, out2) == 0);
    return 0;
}

static int32_t parse_u32_arg(const char *s, uint32_t *out)
{
    char *end = NULL;
    uint64_t v = (uint64_t)strtoull(s, &end, 10);
    if (s[0] == '\0' || end == NULL || *end != '\0') {
        return -1;
    }
    if (v == 0u || v > 65535u) {
        return -1;
    }
    *out = (uint32_t)v;
    return 0;
}

static int32_t parse_models_list(int32_t argc, char **argv, int32_t *idx, SparkSotaCliOpts *opts)
{
    opts->models_flag_seen = true;
    opts->model_count = 0u;
    while (*idx + 1 < argc && strncmp(argv[*idx + 1], "--", 2u) != 0) {
        if (opts->model_count >= 16u) {
            return -1;
        }
        opts->models[opts->model_count++] = argv[++(*idx)];
    }
    return opts->model_count > 0u ? 0 : -1;
}

static int32_t parse_kv_flag(const char *a, const char *v, SparkSotaCliOpts *o)
{
    if (strcmp(a, "--mode") == 0) {
        o->mode = v;
        return (strcmp(v, "preflight") == 0 || strcmp(v, "live") == 0) ? 0 : -1;
    }
    if (strcmp(a, "--backend") == 0) {
        o->backend = v;
        return (strcmp(v, "cuda") == 0 || strcmp(v, "metal") == 0) ? 0 : -1;
    }
    if (strcmp(a, "--host") == 0) {
        o->host = v;
        return 0;
    }
    if (strcmp(a, "--port") == 0) {
        return parse_u32_arg(v, &o->port);
    }
    if (strcmp(a, "--max-tokens") == 0) {
        return parse_u32_arg(v, &o->max_tokens);
    }
    if (strcmp(a, "--out-json") == 0) {
        o->out_json = v;
        return 0;
    }
    if (strcmp(a, "--contracts") == 0) {
        o->contracts_path = v;
        return 0;
    }
    return -1;
}

static int32_t parse_cli_flag(int32_t argc, char **argv, int32_t *i, SparkSotaCliOpts *o)
{
    const char *a = argv[*i];
    if (strcmp(a, "--all-frontier") == 0) {
        o->all_frontier = true;
        return 0;
    }
    if (strcmp(a, "--verify-sha256") == 0) {
        o->verify_sha256 = true;
        return 0;
    }
    if (strcmp(a, "--require-packs") == 0) {
        o->require_packs = true;
        return 0;
    }
    if (strcmp(a, "--models") == 0) {
        return parse_models_list(argc, argv, i, o);
    }
    if (*i + 1 >= argc) {
        return -1;
    }
    return parse_kv_flag(a, argv[++(*i)], o);
}

static uint32_t collect_object_keys(const SparkJsonDocument *doc, int32_t obj, char names[16][64])
{
    uint32_t n = 0u;
    int32_t cur = SparkJsonGetArrayFirst(doc, obj);
    while (cur >= 0 && n < 16u) {
        uint32_t len = 0u;
        if (SparkJsonDecodeToBuffer(doc, cur, names[n], 64u, &len) == SPARK_STATUS_OK) {
            n++;
        }
        int32_t val = SparkJsonGetArrayNext(doc, obj, cur);
        cur = val >= 0 ? SparkJsonGetArrayNext(doc, obj, val) : -1;
    }
    return n;
}

static uint32_t collect_array_strings(const SparkJsonDocument *doc, int32_t arr, char names[16][64])
{
    uint32_t n = 0u;
    uint32_t dc = SparkJsonGetArrayCount(doc, arr);
    for (uint32_t i = 0u; i < dc && n < 16u; ++i) {
        uint32_t len = 0u;
        int32_t el = SparkJsonGetArrayElement(doc, arr, i);
        if (SparkJsonDecodeToBuffer(doc, el, names[n], 64u, &len) == SPARK_STATUS_OK) {
            n++;
        }
    }
    return n;
}

static int32_t collect_target_models(const SparkJsonDocument *doc,
    const SparkSotaCliOpts *o, char names[16][64], uint32_t *count_out)
{
    int32_t root = SparkJsonGetRootToken(doc);
    uint32_t n = 0u;
    if (o->all_frontier) {
        n = collect_object_keys(doc, SparkJsonFindObjectMember(doc, root, "models"), names);
    } else if (o->models_flag_seen) {
        for (uint32_t i = 0u; i < o->model_count; ++i) {
            snprintf(names[n++], 64u, "%s", o->models[i]);
        }
    } else {
        n = collect_array_strings(doc, SparkJsonFindObjectMember(doc, root, "phase2_default_models"), names);
    }
    *count_out = n;
    return n > 0u ? 0 : -1;
}

static bool run_live_check(FILE *fp, const SparkJsonDocument *doc,
    const SparkSotaCliOpts *o, const char *model, const char *quant)
{
    char mid[96];
    char ep[256];
    SparkSotaProbeRes pr;
    SparkSotaReceipt rc;
    const char *key = getenv("SPARKPIPE_API_KEY");
    if (spark_sota_resolve_live_id(doc, model, quant, mid, sizeof(mid)) != 0 ||
        spark_sota_build_endpoint(o->host, o->port, "/v1", ep, sizeof(ep)) != 0) {
        return false;
    }
    if (probe_live_b1(o, mid, key != NULL ? key : "", &pr) != 0) {
        return false;
    }
    SparkSotaGateInput gin = { model, quant, o->backend, ep, pr.b1_tok_s, pr.invariant };
    if (spark_sota_evaluate_gate(doc, &gin, &rc) != 0) {
        return false;
    }
    fprintf(fp, ",\"live_receipt\":{\"b1_tok_s\":%.3f,\"delta_pct\":%.2f,"
        "\"passes_plus10_gate\":%s,\"bit_invariant\":%s}",
        rc.b1_tok_s, rc.delta_pct, rc.passes_plus10_gate ? "true" : "false",
        rc.bit_invariant ? "true" : "false");
    return rc.passes_plus10_gate;
}

static bool eval_tier_row(FILE *fp, const SparkJsonDocument *doc,
    const SparkSotaCliOpts *o, const char *model, const char *quant)
{
    int32_t root = SparkJsonGetRootToken(doc);
    int32_t models = SparkJsonFindObjectMember(doc, root, "models");
    int32_t entry = SparkJsonFindObjectMember(doc, models, model);
    int32_t proots = SparkJsonFindObjectMember(doc, entry, "pack_roots");
    int32_t rtok = SparkJsonFindObjectMember(doc, proots, quant);
    char pdir[512] = "";
    uint32_t plen = 0u;
    double base = 0.0;
    if (spark_sota_lookup_b1(doc, model, quant, o->backend, &base) != 0) {
        return false;
    }
    if (rtok >= 0) {
        (void)SparkJsonDecodeToBuffer(doc, rtok, pdir, sizeof(pdir), &plen);
    }
    SparkSotaPackAudit pa = spark_sota_verify_pack_dir(model, quant, pdir, o->verify_sha256);
    bool enforce_pack = o->require_packs || (strcmp(o->mode, "live") == 0);
    bool ok = !enforce_pack || pa.ready;
    double tgt = spark_sota_round_dp(base * 1.10, 1000.0);
    fprintf(fp, "    {\"model\":\"%s\",\"backend\":\"%s\",\"quant\":\"%s\","
        "\"sota_plus10_b1_target\":%.3f,\"pack_audit\":{\"shards_found\":%u,"
        "\"total_bytes\":%" PRIu64 ",\"sha256_sidecars\":%u,\"sha256_verified\":%u,\"ready\":%s}",
        model, o->backend, quant, tgt, pa.shards_found,
        pa.total_bytes, pa.sha256_sidecars, pa.sha256_verified,
        pa.ready ? "true" : "false");
    if (strcmp(o->mode, "live") == 0) {
        ok = run_live_check(fp, doc, o, model, quant) && ok;
    }
    fprintf(fp, "}");
    return ok;
}

static int32_t validate_matrix_targets(const SparkJsonDocument *doc, const char *backend,
    char names[16][64], uint32_t nmodels)
{
    static const char *const k_tiers[4] = { "NVFP4", "FP8", "L12p1", "BF16" };
    for (uint32_t i = 0u; i < nmodels; ++i) {
        for (uint32_t t = 0u; t < 4u; ++t) {
            double b1_chk = 0.0;
            if (spark_sota_lookup_b1(doc, names[i], k_tiers[t], backend, &b1_chk) != 0) {
                return 2;
            }
        }
    }
    return 0;
}

static int32_t run_matrix(const SparkJsonDocument *doc, const SparkSotaCliOpts *o,
    char names[16][64], uint32_t nmodels)
{
    static const char *const k_tiers[4] = { "NVFP4", "FP8", "L12p1", "BF16" };
    if (validate_matrix_targets(doc, o->backend, names, nmodels) != 0) {
        return 2;
    }
    FILE *out = (o->out_json != NULL && o->out_json[0] != '\0') ? fopen(o->out_json, "wb") : stdout;
    if (out == NULL) {
        return 1;
    }
    bool first = true;
    bool all_ok = true;
    fprintf(out, "{\"mode\":\"%s\",\"backend\":\"%s\",\"matrix\":[\n", o->mode, o->backend);
    for (uint32_t i = 0u; i < nmodels; ++i) {
        for (uint32_t t = 0u; t < 4u; ++t) {
            if (!first) {
                fprintf(out, ",\n");
            }
            first = false;
            all_ok = eval_tier_row(out, doc, o, names[i], k_tiers[t]) && all_ok;
        }
    }
    bool write_ok = fprintf(out, "\n]}\n") >= 0 && fflush(out) == 0 && ferror(out) == 0;
    if (out != stdout && fclose(out) != 0) {
        write_ok = false;
    }
    return (all_ok && write_ok) ? 0 : 1;
}

int main(int argc, char **argv)
{
    SparkSotaCliOpts opts;
    (void)read_token_file;
    (void)json_escape;
    (void)parse_json_str;
    memset(&opts, 0, sizeof(opts));
    opts.mode = "preflight";
    opts.backend = "cuda";
    opts.host = "127.0.0.1";
    opts.port = 8933u;
    opts.max_tokens = 128u;
    opts.contracts_path = "model_contracts/frontier_sota_baselines.json";
    for (int32_t i = 1; i < (int32_t)argc; ++i) {
        if (parse_cli_flag((int32_t)argc, argv, &i, &opts) != 0) {
            return 2;
        }
    }
    SparkJsonDocument doc;
    SparkJsonDocumentReset(&doc);
    if (SparkJsonLoadFile(opts.contracts_path, &doc) != SPARK_STATUS_OK) {
        return 2;
    }
    char names[16][64];
    uint32_t nmodels = 0u;
    if (collect_target_models(&doc, &opts, names, &nmodels) != 0) {
        SparkJsonDocumentDestroy(&doc);
        return 2;
    }
    int32_t rc = run_matrix(&doc, &opts, names, nmodels);
    SparkJsonDocumentDestroy(&doc);
    return rc;
}
