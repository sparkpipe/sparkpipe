#ifndef SPARKPIPE_NODE_FLEET_ROUTER_CONFIG_H
#define SPARKPIPE_NODE_FLEET_ROUTER_CONFIG_H

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "node/fleet_router_policy.h"
#include "runtime/net.h"

static inline int32_t fr_read_file_buf(const char *path, char *buf, size_t cap, size_t *out_len)
{
    int32_t fd;
    size_t total = 0u;
    if (!path || !buf || cap < 2u || !out_len)
        return 0;
    fd = open(path, O_RDONLY);
    if (fd < 0)
        return 0;
    while (total + 1u < cap) {
        ssize_t n = read(fd, buf + total, cap - 1u - total);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0) {
            close(fd);
            buf[total] = '\0';
            *out_len = total;
            return n == 0 ? 1 : 0;
        }
        total += (size_t)n;
    }
    close(fd);
    return 0;
}

static inline int32_t fr_json_str(
    const SparkJsonDocument *doc, int32_t obj, const char *key, char *out, uint32_t cap)
{
    int32_t tok = SparkJsonFindObjectMember(doc, obj, key);
    uint32_t len = 0u;
    if (tok < 0 || !SparkJsonTokenIsType(doc, tok, SPARK_JSON_TOKEN_STRING))
        return 0;
    if (SparkJsonDecodeToBuffer(doc, tok, out, cap, &len) != SPARK_STATUS_OK)
        return 0;
    return 1;
}

static inline uint32_t fr_json_u32(
    const SparkJsonDocument *doc, int32_t obj, const char *key, uint32_t def_val)
{
    int32_t tok = SparkJsonFindObjectMember(doc, obj, key);
    uint32_t v = def_val;
    if (tok >= 0 && SparkJsonGetWordUint(doc, tok, &v) == SPARK_STATUS_OK)
        return v;
    return def_val;
}

static inline int32_t fr_parse_endpoint(const char *ep, char *host_out, size_t hcap, uint32_t *port_out)
{
    const char *p = ep;
    const char *colon;
    const char *slash;
    char pbuf[16];
    size_t hlen, plen;
    if (!ep || !host_out || !port_out)
        return 0;
    if (strncmp(p, "http://", 7u) == 0)
        p += 7u;
    colon = strchr(p, ':');
    if (!colon)
        return 0;
    hlen = (size_t)(colon - p);
    if (hlen == 0u || hlen >= hcap)
        return 0;
    memcpy(host_out, p, hlen);
    host_out[hlen] = '\0';
    slash = strchr(colon + 1, '/');
    plen = slash ? (size_t)(slash - (colon + 1)) : strlen(colon + 1);
    if (plen == 0u || plen >= sizeof(pbuf))
        return 0;
    memcpy(pbuf, colon + 1, plen);
    pbuf[plen] = '\0';
    return (SparkNetParseU32(pbuf, port_out) == 0 && *port_out >= 1u && *port_out <= 65535u) ? 1 : 0;
}

static inline int32_t fr_ensure_pool(SparkFleetRouter *rt, const char *pool_id)
{
    int32_t idx = SparkFleetFindPool(rt, pool_id);
    SparkFleetPool *p;
    if (idx >= 0)
        return idx;
    if (rt->pool_count >= SPARK_FR_MAX_POOLS)
        return -1;
    p = &rt->pools[rt->pool_count];
    memset(p, 0, sizeof(*p));
    fr_copy_str(p->id, sizeof(p->id), pool_id);
    p->sparks = 16u;
    if (fr_has_ci_sub(pool_id, "omen"))
        p->excluded = 1u;
    if (fr_has_ci_sub(pool_id, "lenovo9"))
        p->exclude_heavy_prefill = 1u;
    rt->pool_count += 1u;
    return (int32_t)(rt->pool_count - 1u);
}

static inline void fr_load_excluded_list(
    SparkFleetRouter *rt, const SparkJsonDocument *doc, int32_t arr_tok)
{
    int32_t el;
    if (arr_tok < 0 || !SparkJsonTokenIsType(doc, arr_tok, SPARK_JSON_TOKEN_ARRAY))
        return;
    el = SparkJsonGetArrayFirst(doc, arr_tok);
    while (el >= 0) {
        char pid[32];
        uint32_t len = 0u;
        if (SparkJsonDecodeToBuffer(doc, el, pid, sizeof(pid), &len) == SPARK_STATUS_OK) {
            int32_t idx = fr_ensure_pool(rt, pid);
            if (idx >= 0)
                rt->pools[idx].excluded = 1u;
        }
        el = SparkJsonGetArrayNext(doc, arr_tok, el);
    }
}

static inline void fr_add_static_slice(
    SparkFleetRouter *rt, const SparkFleetModel *m, const char *ep, uint32_t ord)
{
    SparkFleetSlice *sl;
    char host[64];
    char mid[64];
    uint32_t port = 0u;
    uint32_t tp = m->tp;
    if (rt->slice_count >= SPARK_FR_MAX_SLICES)
        return;
    if (!fr_parse_endpoint(ep, host, sizeof(host), &port))
        return;
    fr_copy_str(mid, sizeof(mid), m->id);
    sl = &rt->slices[rt->slice_count];
    memset(sl, 0, sizeof(*sl));
    snprintf(sl->slice_id, sizeof(sl->slice_id), "static:%.40s:%u", mid, ord);
    fr_copy_str(sl->pool_id, sizeof(sl->pool_id), "fleet1");
    fr_copy_str(sl->model_id, sizeof(sl->model_id), mid);
    fr_copy_str(sl->upstream_host, sizeof(sl->upstream_host), host);
    sl->upstream_port = port;
    sl->tp = tp;
    sl->rank_end = tp > 0u ? tp - 1u : 0u;
    sl->static_pinned = 1u;
    sl->active = 1u;
    sl->healthy = 1u;
    sl->gt48k_native_ready = 1u;
    sl->max_inflight = tp >= 16u ? rt->tp16_max_inflight : 0u;
    rt->slice_count += 1u;
}

static inline void fr_parse_aliases(
    SparkFleetModel *m, const SparkJsonDocument *doc, int32_t entry)
{
    int32_t atok = SparkJsonFindObjectMember(doc, entry, "aliases");
    int32_t el;
    if (atok < 0 || !SparkJsonTokenIsType(doc, atok, SPARK_JSON_TOKEN_ARRAY))
        return;
    el = SparkJsonGetArrayFirst(doc, atok);
    while (el >= 0 && m->alias_count < SPARK_FR_MAX_ALIASES) {
        uint32_t len = 0u;
        if (SparkJsonDecodeToBuffer(doc, el, m->aliases[m->alias_count], 64u, &len) == SPARK_STATUS_OK &&
            len > 0u)
            m->alias_count += 1u;
        el = SparkJsonGetArrayNext(doc, atok, el);
    }
}

static inline void fr_parse_nvme_pools(
    SparkFleetRouter *rt, SparkFleetModel *m, const SparkJsonDocument *doc, int32_t entry)
{
    int32_t ntok = SparkJsonFindObjectMember(doc, entry, "nvme_pools");
    int32_t el;
    if (ntok < 0 || !SparkJsonTokenIsType(doc, ntok, SPARK_JSON_TOKEN_ARRAY))
        return;
    el = SparkJsonGetArrayFirst(doc, ntok);
    while (el >= 0) {
        char pid[32];
        uint32_t len = 0u;
        if (SparkJsonDecodeToBuffer(doc, el, pid, sizeof(pid), &len) == SPARK_STATUS_OK) {
            int32_t idx = fr_ensure_pool(rt, pid);
            if (idx >= 0 && idx < 32)
                m->nvme_pool_mask |= (1u << (uint32_t)idx);
        }
        el = SparkJsonGetArrayNext(doc, ntok, el);
    }
}

static inline void fr_parse_upstreams(
    SparkFleetRouter *rt, const SparkFleetModel *m, const SparkJsonDocument *doc, int32_t entry)
{
    int32_t utok = SparkJsonFindObjectMember(doc, entry, "upstreams");
    int32_t el;
    uint32_t ord = 0u;
    if (utok < 0 || !SparkJsonTokenIsType(doc, utok, SPARK_JSON_TOKEN_ARRAY))
        return;
    el = SparkJsonGetArrayFirst(doc, utok);
    while (el >= 0) {
        char ep[128];
        uint32_t len = 0u;
        if (SparkJsonDecodeToBuffer(doc, el, ep, sizeof(ep), &len) == SPARK_STATUS_OK)
            fr_add_static_slice(rt, m, ep, ord++);
        el = SparkJsonGetArrayNext(doc, utok, el);
    }
}

static inline void fr_parse_model_entry(
    SparkFleetRouter *rt, const SparkJsonDocument *doc, int32_t entry)
{
    SparkFleetModel *m;
    char pol_str[40];
    int32_t gtok, explicit_g = -1;
    bool gval = false;
    if (rt->model_count >= SPARK_FR_MAX_MODELS)
        return;
    m = &rt->models[rt->model_count];
    memset(m, 0, sizeof(*m));
    pol_str[0] = '\0';
    if (!fr_json_str(doc, entry, "id", m->id, sizeof(m->id)))
        return;
    if (!fr_json_str(doc, entry, "upstream_model", m->upstream_model, sizeof(m->upstream_model)))
        fr_copy_str(m->upstream_model, sizeof(m->upstream_model), m->id);
    m->tp = fr_json_u32(doc, entry, "tp", 16u);
    m->context_window = fr_json_u32(doc, entry, "context_window", 131072u);
    m->max_output_tokens = fr_json_u32(doc, entry, "max_output_tokens", 32768u);
    m->kv_bytes_per_token = fr_json_u32(doc, entry, "kv_bytes_per_token", 0u);
    m->max_replicas = fr_json_u32(doc, entry, "max_replicas", 1u);
    (void)fr_json_str(doc, entry, "kv_policy", pol_str, sizeof(pol_str));
    gtok = SparkJsonFindObjectMember(doc, entry, "global_kv_enabled");
    if (gtok >= 0 && SparkJsonGetBoolean(doc, gtok, &gval) == SPARK_STATUS_OK)
        explicit_g = gval ? 1 : 0;
    if (pol_str[0] != '\0' || explicit_g >= 0)
        m->policy_explicit = 1u;
    m->kv_policy = SparkFleetClassifyKvPolicy(m->kv_bytes_per_token, m->tp, explicit_g, pol_str);
    m->global_kv_enabled = m->kv_policy == SPARK_FLEET_KV_GLOBAL_COMPACT ? 1u : 0u;
    fr_parse_aliases(m, doc, entry);
    fr_parse_nvme_pools(rt, m, doc, entry);
    rt->model_count += 1u;
    fr_parse_upstreams(rt, m, doc, entry);
}

static inline void fr_parse_pools_array(
    SparkFleetRouter *rt, const SparkJsonDocument *doc, int32_t ptok)
{
    int32_t el;
    if (ptok < 0 || !SparkJsonTokenIsType(doc, ptok, SPARK_JSON_TOKEN_ARRAY))
        return;
    el = SparkJsonGetArrayFirst(doc, ptok);
    while (el >= 0) {
        char pid[32];
        if (fr_json_str(doc, el, "id", pid, sizeof(pid))) {
            int32_t idx = fr_ensure_pool(rt, pid);
            if (idx >= 0)
                rt->pools[idx].sparks = fr_json_u32(doc, el, "sparks", 16u);
        }
        el = SparkJsonGetArrayNext(doc, ptok, el);
    }
}

static inline void fr_parse_sched_obj(
    SparkFleetRouter *rt, const SparkJsonDocument *doc, int32_t sched)
{
    int32_t btok;
    float bkw = 120.0f;
    if (sched < 0 || !SparkJsonTokenIsType(doc, sched, SPARK_JSON_TOKEN_OBJECT))
        return;
    rt->tp16_max_inflight = fr_json_u32(doc, sched, "max_inflight_per_tp16_slice", 7u);
    fr_load_excluded_list(rt, doc, SparkJsonFindObjectMember(doc, sched, "static_excluded_pools"));
    btok = SparkJsonFindObjectMember(doc, sched, "breaker_ceiling_kw");
    if (btok >= 0 && SparkJsonGetFloat(doc, btok, &bkw) == SPARK_STATUS_OK && bkw > 1.0f)
        rt->breaker_limit_watts = (uint32_t)(bkw * 1000.0f);
}

static inline SparkStatus SparkFleetLoadConfigText(
    SparkFleetRouter *rt, const char *json_text, size_t json_len)
{
    SparkJsonDocument doc;
    int32_t root, ctok, el;
    if (!rt || !json_text || !rt->json_tokens)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (SparkJsonParseInArena(json_text, json_len, rt->json_tokens,
            SPARK_FR_JSON_MAX_TOKENS, &doc) != SPARK_STATUS_OK)
        return SPARK_STATUS_SCHEMA_ERROR;
    root = SparkJsonGetRootToken(&doc);
    if (root < 0 || !SparkJsonTokenIsType(&doc, root, SPARK_JSON_TOKEN_OBJECT))
        return SPARK_STATUS_SCHEMA_ERROR;
    (void)fr_json_str(&doc, root, "fleet", rt->fleet_name, sizeof(rt->fleet_name));
    (void)fr_json_str(&doc, root, "default_model", rt->default_model, sizeof(rt->default_model));
    fr_load_excluded_list(rt, &doc, SparkJsonFindObjectMember(&doc, root, "static_excluded_pools"));
    fr_parse_sched_obj(rt, &doc, SparkJsonFindObjectMember(&doc, root, "scheduler"));
    fr_parse_pools_array(rt, &doc, SparkJsonFindObjectMember(&doc, root, "pools"));
    ctok = SparkJsonFindObjectMember(&doc, root, "catalog");
    if (ctok >= 0 && SparkJsonTokenIsType(&doc, ctok, SPARK_JSON_TOKEN_ARRAY)) {
        el = SparkJsonGetArrayFirst(&doc, ctok);
        while (el >= 0) {
            fr_parse_model_entry(rt, &doc, el);
            el = SparkJsonGetArrayNext(&doc, ctok, el);
        }
    }
    if (rt->default_model[0] == '\0' && rt->model_count > 0u)
        fr_copy_str(rt->default_model, sizeof(rt->default_model), rt->models[0].id);
    return SPARK_STATUS_OK;
}

static inline SparkStatus SparkFleetLoadConfigFile(SparkFleetRouter *rt, const char *path)
{
    size_t len = 0u;
    if (!rt || !rt->config_buf || !fr_read_file_buf(path, rt->config_buf, SPARK_FR_CONFIG_MAX_BYTES, &len))
        return SPARK_STATUS_IO_ERROR;
    return SparkFleetLoadConfigText(rt, rt->config_buf, len);
}

static inline SparkStatus SparkFleetLoadLeasesFile(SparkFleetRouter *rt, const char *path)
{
    SparkJsonDocument doc;
    size_t len = 0u;
    int32_t root, el;
    if (!rt || !rt->config_buf || !path || path[0] == '\0')
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (!fr_read_file_buf(path, rt->config_buf, SPARK_FR_CONFIG_MAX_BYTES, &len))
        return SPARK_STATUS_IO_ERROR;
    if (SparkJsonParseInArena(rt->config_buf, len, rt->json_tokens,
            SPARK_FR_JSON_MAX_TOKENS, &doc) != SPARK_STATUS_OK)
        return SPARK_STATUS_SCHEMA_ERROR;
    root = SparkJsonGetRootToken(&doc);
    if (root < 0 || !SparkJsonTokenIsType(&doc, root, SPARK_JSON_TOKEN_ARRAY))
        return SPARK_STATUS_SCHEMA_ERROR;
    el = SparkJsonGetArrayFirst(&doc, root);
    while (el >= 0) {
        char lid[48], pid[32], own[32];
        if (fr_json_str(&doc, el, "lease_id", lid, sizeof(lid)) &&
            fr_json_str(&doc, el, "pool_id", pid, sizeof(pid))) {
            if (!fr_json_str(&doc, el, "owner", own, sizeof(own)))
                fr_copy_str(own, sizeof(own), "lease_client");
            (void)fr_ensure_pool(rt, pid);
            (void)SparkFleetGrantLease(rt, lid, pid, own);
        }
        el = SparkJsonGetArrayNext(&doc, root, el);
    }
    return SPARK_STATUS_OK;
}

static inline uint32_t fr_rais_kv_bpt(const SparkJsonDocument *doc, int32_t rtok)
{
    int32_t stok = SparkJsonFindObjectMember(doc, rtok, "state_shape");
    uint32_t kv_bpt = fr_json_u32(doc, rtok, "kv_bytes_per_token", 0u);
    uint32_t kv_layers = fr_json_u32(doc, rtok, "kv_layers", 0u);
    uint32_t kv_row = fr_json_u32(doc, rtok, "kv_row_bytes", 0u);
    uint32_t idx_bpt = fr_json_u32(doc, rtok, "index_bytes_per_token", 0u);
    if (stok >= 0 && SparkJsonGetArrayCount(doc, stok) > 0u)
        return SPARK_FR_COMPACT_KV_MAX_BPT + 1u;
    if (kv_bpt == 0u && kv_layers > 0u && kv_row > 0u)
        kv_bpt = kv_layers * kv_row;
    return kv_bpt + idx_bpt;
}

static inline void fr_apply_catalog_item(
    SparkFleetRouter *rt, const SparkJsonDocument *doc, int32_t item)
{
    char mid[64];
    int32_t rtok, midx;
    uint32_t kv_bpt;
    SparkFleetModel *m;
    if (!fr_json_str(doc, item, "id", mid, sizeof(mid)))
        return;
    rtok = SparkJsonFindObjectMember(doc, item, "rais");
    if (rtok < 0 || !SparkJsonTokenIsType(doc, rtok, SPARK_JSON_TOKEN_OBJECT))
        return;
    midx = SparkFleetResolveModel(rt, mid);
    if (midx < 0)
        return;
    m = &rt->models[midx];
    kv_bpt = fr_rais_kv_bpt(doc, rtok);
    if (m->kv_bytes_per_token == 0u && kv_bpt > 0u)
        m->kv_bytes_per_token = kv_bpt;
    if (!m->policy_explicit && m->kv_bytes_per_token > 0u) {
        m->kv_policy = SparkFleetClassifyKvPolicy(m->kv_bytes_per_token, m->tp, -1, 0);
        m->global_kv_enabled = m->kv_policy == SPARK_FLEET_KV_GLOBAL_COMPACT ? 1u : 0u;
    }
    fr_parse_aliases(m, doc, rtok);
}

static inline SparkStatus SparkFleetLoadCatalogText(
    SparkFleetRouter *rt, const char *json_text, size_t json_len)
{
    static const char *const kGroups[3] = {"fleet_models", "staging_models", "variants"};
    SparkJsonDocument doc;
    int32_t root;
    if (!rt || !json_text || !rt->json_tokens)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (SparkJsonParseInArena(json_text, json_len, rt->json_tokens,
            SPARK_FR_JSON_MAX_TOKENS, &doc) != SPARK_STATUS_OK)
        return SPARK_STATUS_SCHEMA_ERROR;
    root = SparkJsonGetRootToken(&doc);
    if (root < 0 || !SparkJsonTokenIsType(&doc, root, SPARK_JSON_TOKEN_OBJECT))
        return SPARK_STATUS_SCHEMA_ERROR;
    for (uint32_t g = 0u; g < 3u; ++g) {
        int32_t atok = SparkJsonFindObjectMember(&doc, root, kGroups[g]);
        int32_t el = atok >= 0 ? SparkJsonGetArrayFirst(&doc, atok) : -1;
        while (el >= 0) {
            fr_apply_catalog_item(rt, &doc, el);
            el = SparkJsonGetArrayNext(&doc, atok, el);
        }
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus SparkFleetLoadCatalogFile(SparkFleetRouter *rt, const char *path)
{
    size_t len = 0u;
    if (!rt || !rt->config_buf || !path || path[0] == '\0')
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (!fr_read_file_buf(path, rt->config_buf, SPARK_FR_CONFIG_MAX_BYTES, &len))
        return SPARK_STATUS_IO_ERROR;
    return SparkFleetLoadCatalogText(rt, rt->config_buf, len);
}

#endif
