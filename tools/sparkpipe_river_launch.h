#ifndef SPARKPIPE_RIVER_LAUNCH_H
#define SPARKPIPE_RIVER_LAUNCH_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_json.h"

typedef struct SparkRiverLaunchProfile {
    char profile_id[64];
    char model_id[64];
    char architecture[64];
    char quant[16];
    uint32_t tp;
    char target_fleet[32];
    char stage_dir[256];
    uint32_t layers;
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t output_vocab_size;
    double sota_b1_tok_s;
    double target_b1_tok_s;
    bool has_mandatory_prefix_bos;
    uint32_t mandatory_prefix_bos;
    uint32_t engram_layers[8];
    uint32_t engram_count;
    double memory_pool_tib;
    char driver_ref[64];
} SparkRiverLaunchProfile;

static int32_t spark_rl_str(const SparkJsonDocument *doc, int32_t obj,
    const char *key, char *out, uint32_t cap)
{
    int32_t tok = SparkJsonFindObjectMember(doc, obj, key);
    uint32_t len = 0u;
    if (tok < 0 || SparkJsonDecodeToBuffer(doc, tok, out, cap, &len) != SPARK_STATUS_OK) {
        return -1;
    }
    return 0;
}

static int32_t spark_rl_u32(const SparkJsonDocument *doc, int32_t obj,
    const char *key, uint32_t *out)
{
    int32_t tok = SparkJsonFindObjectMember(doc, obj, key);
    if (tok < 0 || SparkJsonGetWordUint(doc, tok, out) != SPARK_STATUS_OK) {
        return -1;
    }
    return 0;
}

static int32_t spark_rl_f64(const SparkJsonDocument *doc, int32_t obj,
    const char *key, double *out)
{
    int32_t tok = SparkJsonFindObjectMember(doc, obj, key);
    if (tok < 0 || !SparkJsonTokenIsType(doc, tok, SPARK_JSON_TOKEN_PRIMITIVE)) {
        return -1;
    }
    int32_t start = doc->tokens[tok].start;
    int32_t end = doc->tokens[tok].end;
    size_t len = (end > start) ? (size_t)(end - start) : 0u;
    char buf[64];
    if (len == 0u || len >= sizeof(buf)) {
        return -1;
    }
    memcpy(buf, doc->text + start, len);
    buf[len] = '\0';
    char *ep = NULL;
    double val = strtod(buf, &ep);
    if (ep != buf + len || !isfinite(val)) {
        return -1;
    }
    *out = val;
    return 0;
}

static int32_t spark_rl_parse_engram(const SparkJsonDocument *doc, int32_t obj,
    SparkRiverLaunchProfile *p)
{
    int32_t bos = SparkJsonFindObjectMember(doc, obj, "mandatory_prefix_bos");
    if (bos >= 0 && doc->text[doc->tokens[bos].start] != 'n' &&
        SparkJsonGetWordUint(doc, bos, &p->mandatory_prefix_bos) == SPARK_STATUS_OK) {
        p->has_mandatory_prefix_bos = true;
    }
    int32_t arr = SparkJsonFindObjectMember(doc, obj, "engram_layers");
    if (arr < 0 || !SparkJsonTokenIsType(doc, arr, SPARK_JSON_TOKEN_ARRAY)) {
        return -1;
    }
    uint32_t cnt = SparkJsonGetArrayCount(doc, arr);
    if (cnt > 8u) {
        return -1;
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        int32_t el = SparkJsonGetArrayElement(doc, arr, i);
        if (SparkJsonGetWordUint(doc, el, &p->engram_layers[i]) != SPARK_STATUS_OK) {
            return -1;
        }
    }
    p->engram_count = cnt;
    return 0;
}

static int32_t spark_rl_parse_strings(const SparkJsonDocument *doc, int32_t obj,
    SparkRiverLaunchProfile *p)
{
    if (spark_rl_str(doc, obj, "profile_id", p->profile_id, sizeof(p->profile_id)) != 0 ||
        spark_rl_str(doc, obj, "model_id", p->model_id, sizeof(p->model_id)) != 0 ||
        spark_rl_str(doc, obj, "architecture", p->architecture, sizeof(p->architecture)) != 0) {
        return -1;
    }
    if (spark_rl_str(doc, obj, "quant", p->quant, sizeof(p->quant)) != 0 ||
        spark_rl_str(doc, obj, "target_fleet", p->target_fleet, sizeof(p->target_fleet)) != 0 ||
        spark_rl_str(doc, obj, "stage_dir", p->stage_dir, sizeof(p->stage_dir)) != 0) {
        return -1;
    }
    return spark_rl_str(doc, obj, "driver_ref", p->driver_ref, sizeof(p->driver_ref));
}

static int32_t spark_rl_parse_profile(const SparkJsonDocument *doc, int32_t obj,
    SparkRiverLaunchProfile *p)
{
    memset(p, 0, sizeof(*p));
    if (spark_rl_parse_strings(doc, obj, p) != 0) {
        return -1;
    }
    if (spark_rl_u32(doc, obj, "tp", &p->tp) != 0 ||
        spark_rl_u32(doc, obj, "layers", &p->layers) != 0 ||
        spark_rl_u32(doc, obj, "hidden_size", &p->hidden_size) != 0) {
        return -1;
    }
    if (spark_rl_u32(doc, obj, "vocab_size", &p->vocab_size) != 0 ||
        spark_rl_u32(doc, obj, "output_vocab_size", &p->output_vocab_size) != 0 ||
        spark_rl_f64(doc, obj, "sota_b1_tok_s", &p->sota_b1_tok_s) != 0) {
        return -1;
    }
    if (spark_rl_f64(doc, obj, "target_b1_tok_s", &p->target_b1_tok_s) != 0 ||
        spark_rl_f64(doc, obj, "memory_pool_tib", &p->memory_pool_tib) != 0) {
        return -1;
    }
    return spark_rl_parse_engram(doc, obj, p);
}

static int32_t spark_rl_load_all(const char *path, SparkRiverLaunchProfile *out,
    uint32_t cap, uint32_t *count_out)
{
    SparkJsonDocument doc;
    SparkJsonDocumentReset(&doc);
    if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) {
        SparkJsonDocumentDestroy(&doc);
        return -1;
    }
    int32_t root = SparkJsonGetRootToken(&doc);
    int32_t arr = SparkJsonFindObjectMember(&doc, root, "profiles");
    if (arr < 0 || !SparkJsonTokenIsType(&doc, arr, SPARK_JSON_TOKEN_ARRAY)) {
        SparkJsonDocumentDestroy(&doc);
        return -1;
    }
    uint32_t cnt = SparkJsonGetArrayCount(&doc, arr);
    if (cnt == 0u || cnt > cap) {
        SparkJsonDocumentDestroy(&doc);
        return -1;
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        int32_t el = SparkJsonGetArrayElement(&doc, arr, i);
        if (spark_rl_parse_profile(&doc, el, &out[i]) != 0) {
            SparkJsonDocumentDestroy(&doc);
            return -1;
        }
    }
    *count_out = cnt;
    SparkJsonDocumentDestroy(&doc);
    return 0;
}

static const SparkRiverLaunchProfile *spark_rl_find(const SparkRiverLaunchProfile *list,
    uint32_t count, const char *profile_id)
{
    for (uint32_t i = 0u; i < count; ++i) {
        if (strcmp(list[i].profile_id, profile_id) == 0) {
            return &list[i];
        }
    }
    return NULL;
}

static int32_t spark_rl_append_engram(const SparkRiverLaunchProfile *p, char *buf,
    size_t cap, size_t *pos)
{
    int32_t m = (int32_t)snprintf(buf + *pos, cap - *pos, "SPARKPIPE_ENGRAM_LAYERS=");
    if (m < 0 || *pos + (size_t)m >= cap) {
        return -1;
    }
    *pos += (size_t)m;
    for (uint32_t i = 0u; i < p->engram_count; ++i) {
        int32_t k = (int32_t)snprintf(buf + *pos, cap - *pos, "%s%u",
            i > 0u ? "," : "", p->engram_layers[i]);
        if (k < 0 || *pos + (size_t)k >= cap) {
            return -1;
        }
        *pos += (size_t)k;
    }
    if (*pos + 2u > cap) {
        return -1;
    }
    buf[(*pos)++] = '\n';
    buf[*pos] = '\0';
    return 0;
}

static int32_t spark_rl_render_env(const SparkRiverLaunchProfile *p, char *buf, size_t cap)
{
    int32_t n = (int32_t)snprintf(buf, cap,
        "SPARKPIPE_MODEL_ID=%s\nSPARKPIPE_ARCH=%s\nSPARKPIPE_QUANT=%s\n"
        "SPARKPIPE_TP=%u\nSPARKPIPE_STAGE_DIR=%s\nSPARKPIPE_OUTPUT_VOCAB=%u\n"
        "SPARKPIPE_NO_DIRECT_DOWNLOAD=1\n",
        p->model_id, p->architecture, p->quant, p->tp, p->stage_dir, p->output_vocab_size);
    if (n < 0 || (size_t)n >= cap) {
        return -1;
    }
    size_t pos = (size_t)n;
    if (p->has_mandatory_prefix_bos) {
        int32_t m = (int32_t)snprintf(buf + pos, cap - pos,
            "SPARKPIPE_MANDATORY_PREFIX_BOS=%u\n", p->mandatory_prefix_bos);
        if (m < 0 || pos + (size_t)m >= cap) {
            return -1;
        }
        pos += (size_t)m;
    }
    if (p->engram_count > 0u && spark_rl_append_engram(p, buf, cap, &pos) != 0) {
        return -1;
    }
    return 0;
}

#endif
