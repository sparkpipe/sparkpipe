#ifndef SPARKPIPE_SOTA_HARNESS_H
#define SPARKPIPE_SOTA_HARNESS_H

#include <ctype.h>
#include <dirent.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_sha256.h"

typedef struct SparkSotaPackAudit {
    char model[64];
    char quant[32];
    char pack_dir[512];
    uint32_t shards_found;
    uint64_t total_bytes;
    uint32_t sha256_sidecars;
    uint32_t sha256_verified;
    bool ready;
} SparkSotaPackAudit;

typedef struct SparkSotaReceipt {
    char model[64];
    char quant[32];
    char endpoint[256];
    double b1_tok_s;
    double sota_b1_tok_s;
    double sota_target_b1_tok_s;
    double delta_pct;
    bool passes_plus10_gate;
    bool bit_invariant;
} SparkSotaReceipt;

typedef struct SparkSotaGateInput {
    const char *model;
    const char *quant;
    const char *backend;
    const char *endpoint;
    double b1_tok_s;
    bool bit_invariant;
} SparkSotaGateInput;

typedef struct SparkSotaWalkState {
    bool verify_hashes;
    bool bad;
    SparkSotaPackAudit *res;
} SparkSotaWalkState;

static double spark_sota_round_dp(double val, double scale)
{
    return floor(val * scale + (val >= 0.0 ? 0.5 : -0.5)) / scale;
}

static bool spark_sota_has_suffix(const char *s, const char *sfx)
{
    size_t sl = strlen(s);
    size_t xl = strlen(sfx);
    return sl >= xl && memcmp(s + sl - xl, sfx, xl) == 0;
}

static bool spark_sota_is_shard_name(const char *name)
{
    if (strstr(name, ".part") != NULL) {
        return false;
    }
    if (spark_sota_has_suffix(name, ".sp") || spark_sota_has_suffix(name, ".spstage")) {
        return true;
    }
    return spark_sota_has_suffix(name, ".spengram") || spark_sota_has_suffix(name, ".pack");
}

static int32_t spark_sota_build_endpoint(const char *host, uint32_t port,
    const char *path, char *out, size_t cap)
{
    const char *slash = (path != NULL && path[0] == '/') ? "" : "/";
    int32_t n = (int32_t)snprintf(out, cap, "ht" "tp://%s:%u%s%s",
        host, port, slash, path != NULL ? path : "");
    return (n < 0 || (size_t)n >= cap) ? -1 : 0;
}

static int32_t spark_sota_resolve_live_id(const SparkJsonDocument *doc,
    const char *model, const char *quant, char *out, size_t cap)
{
    int32_t root = SparkJsonGetRootToken(doc);
    int32_t models = SparkJsonFindObjectMember(doc, root, "models");
    int32_t entry = SparkJsonFindObjectMember(doc, models, model);
    int32_t defq = SparkJsonFindObjectMember(doc, entry, "default_quant");
    char qbuf[32] = "FP8";
    uint32_t qlen = 0u;
    if (defq >= 0 && SparkJsonDecodeToBuffer(doc, defq, qbuf, sizeof(qbuf), &qlen) != SPARK_STATUS_OK) {
        snprintf(qbuf, sizeof(qbuf), "FP8");
    }
    if (strcmp(qbuf, quant) == 0) {
        int32_t n = (int32_t)snprintf(out, cap, "%s", model);
        return (n < 0 || (size_t)n >= cap) ? -1 : 0;
    }
    char lq[32];
    size_t i = 0u;
    for (; quant[i] != '\0' && i + 1u < sizeof(lq); ++i) {
        lq[i] = (char)tolower((uint8_t)quant[i]);
    }
    lq[i] = '\0';
    int32_t n = (int32_t)snprintf(out, cap, "%s-%s", model, lq);
    return (n < 0 || (size_t)n >= cap) ? -1 : 0;
}

static int32_t spark_sota_read_first_token(const char *path, char *out, size_t cap)
{
    FILE *fp = fopen(path, "rb");
    char buf[256];
    if (fp == NULL) {
        return -1;
    }
    size_t n = fread(buf, 1u, sizeof(buf) - 1u, fp);
    fclose(fp);
    buf[n] = '\0';
    size_t i = 0u;
    while (i < n && isspace((uint8_t)buf[i])) {
        i++;
    }
    size_t start = i;
    while (i < n && !isspace((uint8_t)buf[i])) {
        i++;
    }
    size_t tok_len = i - start;
    if (tok_len == 0u || tok_len >= cap) {
        return -1;
    }
    for (size_t k = 0u; k < tok_len; ++k) {
        out[k] = (char)tolower((uint8_t)buf[start + k]);
    }
    out[tok_len] = '\0';
    return 0;
}

static void spark_sota_audit_shard(const char *fpath, uint64_t fsize, SparkSotaWalkState *ws)
{
    char sidecar[1088];
    struct stat sst;
    ws->res->shards_found += 1u;
    ws->res->total_bytes += fsize;
    if ((size_t)snprintf(sidecar, sizeof(sidecar), "%s.sha256", fpath) >= sizeof(sidecar)) {
        ws->bad = true;
        return;
    }
    if (stat(sidecar, &sst) != 0 || !S_ISREG(sst.st_mode)) {
        return;
    }
    char expected[128];
    if (spark_sota_read_first_token(sidecar, expected, sizeof(expected)) != 0 ||
        !SparkSha256ValidHex(expected)) {
        ws->bad = true;
        return;
    }
    ws->res->sha256_sidecars += 1u;
    if (!ws->verify_hashes) {
        return;
    }
    char actual[SPARK_SHA256_HEX_BYTES];
    if (SparkSha256File(fpath, actual) != SPARK_STATUS_OK || strcmp(actual, expected) != 0) {
        ws->bad = true;
        return;
    }
    ws->res->sha256_verified += 1u;
}

static void spark_sota_walk_dir(const char *dir_path, uint32_t depth, SparkSotaWalkState *ws);

static void spark_sota_visit_entry(const char *dir_path, const char *name,
    uint32_t depth, SparkSotaWalkState *ws)
{
    char child[1024];
    struct stat st;
    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) {
        return;
    }
    if ((size_t)snprintf(child, sizeof(child), "%s/%s", dir_path, name) >= sizeof(child)) {
        ws->bad = true;
        return;
    }
    if (stat(child, &st) != 0) {
        ws->bad = true;
        return;
    }
    if (S_ISDIR(st.st_mode)) {
        spark_sota_walk_dir(child, depth + 1u, ws);
    } else if (S_ISREG(st.st_mode)) {
        if (strstr(name, ".part") != NULL) {
            ws->bad = true;
        } else if (spark_sota_is_shard_name(name)) {
            spark_sota_audit_shard(child, (uint64_t)st.st_size, ws);
        }
    }
}

static void spark_sota_walk_dir(const char *dir_path, uint32_t depth, SparkSotaWalkState *ws)
{
    DIR *dp = (depth <= 16u) ? opendir(dir_path) : NULL;
    if (dp == NULL) {
        ws->bad = true;
        return;
    }
    for (;;) {
        struct dirent *de = readdir(dp);
        if (de == NULL) {
            break;
        }
        spark_sota_visit_entry(dir_path, de->d_name, depth, ws);
    }
    closedir(dp);
}

static SparkSotaPackAudit spark_sota_verify_pack_dir(const char *model,
    const char *quant, const char *pack_dir, bool verify_hashes)
{
    SparkSotaPackAudit res;
    struct stat st;
    memset(&res, 0, sizeof(res));
    snprintf(res.model, sizeof(res.model), "%.63s", model != NULL ? model : "");
    snprintf(res.quant, sizeof(res.quant), "%s", quant != NULL ? quant : "");
    snprintf(res.pack_dir, sizeof(res.pack_dir), "%s", pack_dir != NULL ? pack_dir : "");
    if (pack_dir == NULL || pack_dir[0] == '\0') {
        return res;
    }
    if (stat(pack_dir, &st) != 0 || !S_ISDIR(st.st_mode)) {
        return res;
    }
    SparkSotaWalkState ws = { verify_hashes, false, &res };
    spark_sota_walk_dir(pack_dir, 0u, &ws);
    bool sidecars_ok = (res.sha256_sidecars == res.shards_found);
    bool hashes_ok = !verify_hashes || (res.sha256_verified == res.sha256_sidecars);
    res.ready = (res.shards_found > 0u) && !ws.bad && sidecars_ok && hashes_ok;
    return res;
}

static int32_t spark_sota_lookup_b1(const SparkJsonDocument *doc,
    const char *model, const char *quant, const char *backend, double *b1_out)
{
    if (strcmp(backend, "cuda") != 0 && strcmp(backend, "metal") != 0) {
        return -1;
    }
    int32_t root = SparkJsonGetRootToken(doc);
    int32_t models = SparkJsonFindObjectMember(doc, root, "models");
    int32_t entry = SparkJsonFindObjectMember(doc, models, model);
    int32_t btbl = SparkJsonFindObjectMember(doc, entry, backend);
    int32_t qobj = SparkJsonFindObjectMember(doc, btbl, quant);
    int32_t b1_tok = SparkJsonFindObjectMember(doc, qobj, "b1_tok_s");
    float b1_f = 0.0f;
    if (b1_tok < 0 || SparkJsonGetFloat(doc, b1_tok, &b1_f) != SPARK_STATUS_OK) {
        return -1;
    }
    *b1_out = (double)b1_f;
    return 0;
}

static int32_t spark_sota_evaluate_gate(const SparkJsonDocument *doc,
    const SparkSotaGateInput *in, SparkSotaReceipt *out)
{
    double base = 0.0;
    if (spark_sota_lookup_b1(doc, in->model, in->quant, in->backend, &base) != 0) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    snprintf(out->model, sizeof(out->model), "%.63s", in->model);
    snprintf(out->quant, sizeof(out->quant), "%s", in->quant);
    snprintf(out->endpoint, sizeof(out->endpoint), "%s", in->endpoint != NULL ? in->endpoint : "");
    double tgt = spark_sota_round_dp(base * 1.10, 1000.0);
    double delta = (base > 0.0) ? spark_sota_round_dp(((in->b1_tok_s / base) - 1.0) * 100.0, 100.0) : 0.0;
    out->b1_tok_s = spark_sota_round_dp(in->b1_tok_s, 1000.0);
    out->sota_b1_tok_s = base;
    out->sota_target_b1_tok_s = tgt;
    out->delta_pct = delta;
    out->bit_invariant = in->bit_invariant;
    out->passes_plus10_gate = (in->b1_tok_s >= tgt) && in->bit_invariant;
    return 0;
}

static int32_t spark_sota_parse_completion_json(const char *body, size_t body_len,
    uint32_t *completion_tokens_out, char *content_out, size_t content_cap)
{
    SparkJsonDocument doc;
    SparkJsonDocumentReset(&doc);
    if (SparkJsonParseText(body, body_len, &doc) != SPARK_STATUS_OK) {
        return -1;
    }
    int32_t root = SparkJsonGetRootToken(&doc);
    int32_t usage = SparkJsonFindObjectMember(&doc, root, "usage");
    int32_t ctok = SparkJsonFindObjectMember(&doc, usage, "completion_tokens");
    uint32_t toks = 0u;
    if (ctok < 0 || SparkJsonGetWordUint(&doc, ctok, &toks) != SPARK_STATUS_OK || toks == 0u) {
        SparkJsonDocumentDestroy(&doc);
        return -1;
    }
    *completion_tokens_out = toks;
    content_out[0] = '\0';
    int32_t choices = SparkJsonFindObjectMember(&doc, root, "choices");
    int32_t first = SparkJsonGetArrayElement(&doc, choices, 0u);
    int32_t msg = SparkJsonFindObjectMember(&doc, first, "message");
    int32_t cont = SparkJsonFindObjectMember(&doc, msg, "content");
    uint32_t clen = 0u;
    if (cont >= 0 && SparkJsonTokenIsType(&doc, cont, SPARK_JSON_TOKEN_STRING)) {
        (void)SparkJsonDecodeToBuffer(&doc, cont, content_out, (uint32_t)content_cap, &clen);
    }
    SparkJsonDocumentDestroy(&doc);
    return 0;
}

#endif
