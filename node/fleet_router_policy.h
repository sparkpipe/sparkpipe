#ifndef SPARKPIPE_NODE_FLEET_ROUTER_POLICY_H
#define SPARKPIPE_NODE_FLEET_ROUTER_POLICY_H

#include <ctype.h>
#include <stdio.h>
#include <string.h>

#include "sparkpipe/spark_fleet_router.h"

static inline void fr_copy_str(char *dst, size_t cap, const char *src)
{
    size_t n;
    if (!dst || cap == 0u)
        return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    n = strlen(src);
    if (n >= cap)
        n = cap - 1u;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static inline int32_t fr_strieq(const char *lhs, const char *rhs)
{
    size_t i = 0u;
    if (!lhs || !rhs)
        return 0;
    while (lhs[i] != '\0' && rhs[i] != '\0') {
        uint8_t a = (uint8_t)tolower((uint8_t)lhs[i]);
        uint8_t b = (uint8_t)tolower((uint8_t)rhs[i]);
        if (a != b)
            return 0;
        ++i;
    }
    return lhs[i] == '\0' && rhs[i] == '\0' ? 1 : 0;
}

static inline int32_t fr_has_ci_sub(const char *hay, const char *needle)
{
    size_t hlen, nlen;
    if (!hay || !needle)
        return 0;
    hlen = strlen(hay);
    nlen = strlen(needle);
    if (nlen == 0u || nlen > hlen)
        return 0;
    for (size_t i = 0u; i + nlen <= hlen; ++i) {
        size_t j = 0u;
        while (j < nlen && tolower((uint8_t)hay[i + j]) == tolower((uint8_t)needle[j]))
            ++j;
        if (j == nlen)
            return 1;
    }
    return 0;
}

static inline SparkFleetKvPolicy SparkFleetClassifyKvPolicy(
    uint32_t kv_bpt, uint32_t tp_degree, int32_t explicit_global, const char *policy_name)
{
    if (policy_name && strcmp(policy_name, "global_compact_mla") == 0)
        return SPARK_FLEET_KV_GLOBAL_COMPACT;
    if (policy_name && strcmp(policy_name, "local_soft_fleet_affinity") == 0)
        return SPARK_FLEET_KV_LOCAL_SOFT_AFFINITY;
    if (explicit_global == 0)
        return SPARK_FLEET_KV_LOCAL_SOFT_AFFINITY;
    if (explicit_global > 0)
        return SPARK_FLEET_KV_GLOBAL_COMPACT;
    if (kv_bpt > 0u) {
        return kv_bpt <= SPARK_FR_COMPACT_KV_MAX_BPT ?
            SPARK_FLEET_KV_GLOBAL_COMPACT : SPARK_FLEET_KV_LOCAL_SOFT_AFFINITY;
    }
    if (tp_degree > 0u && tp_degree <= 4u)
        return SPARK_FLEET_KV_GLOBAL_COMPACT;
    return SPARK_FLEET_KV_LOCAL_SOFT_AFFINITY;
}

static inline const char *SparkFleetKvPolicyName(SparkFleetKvPolicy pol)
{
    return pol == SPARK_FLEET_KV_GLOBAL_COMPACT ?
        "global_compact_mla" : "local_soft_fleet_affinity";
}

static inline uint64_t SparkFleetPrefixHash(const uint8_t *data, uint32_t len)
{
    uint64_t h = UINT64_C(14695981039346656037);
    uint32_t cap = len > 512u ? 512u : len;
    if (!data)
        return h;
    for (uint32_t i = 0u; i < cap; ++i) {
        h ^= (uint64_t)data[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static inline int32_t SparkFleetFindPool(const SparkFleetRouter *rt, const char *pool_id)
{
    if (!rt || !pool_id || pool_id[0] == '\0')
        return -1;
    for (uint32_t i = 0u; i < rt->pool_count; ++i) {
        if (strcmp(rt->pools[i].id, pool_id) == 0)
            return (int32_t)i;
    }
    return -1;
}

static inline int32_t fr_model_matches(const SparkFleetModel *m, const char *name)
{
    if (fr_strieq(m->id, name) || fr_strieq(m->upstream_model, name))
        return 1;
    for (uint32_t a = 0u; a < m->alias_count; ++a) {
        if (fr_strieq(m->aliases[a], name))
            return 1;
    }
    return 0;
}

static inline int32_t SparkFleetResolveModel(const SparkFleetRouter *rt, const char *name)
{
    const char *target;
    if (!rt)
        return -1;
    target = (name && name[0] != '\0') ? name : rt->default_model;
    if (target[0] == '\0')
        return -1;
    for (uint32_t i = 0u; i < rt->model_count; ++i) {
        if (fr_model_matches(&rt->models[i], target))
            return (int32_t)i;
    }
    return -1;
}

static inline int32_t fr_pool_blocked(const SparkFleetRouter *rt, const char *pool_id, uint32_t heavy_pf)
{
    int32_t pidx = SparkFleetFindPool(rt, pool_id);
    if (pidx < 0)
        return 0;
    if (rt->pools[pidx].excluded || rt->pools[pidx].leased)
        return 1;
    if (heavy_pf && rt->pools[pidx].exclude_heavy_prefill)
        return 1;
    return 0;
}

static inline int32_t fr_slice_open(
    SparkFleetRouter *rt, const SparkFleetSlice *sl, const char *mid, uint32_t prompt_toks)
{
    uint32_t heavy_pf = prompt_toks > SPARK_FR_HEAVY_PREFILL_TOKENS ? 1u : 0u;
    if (!sl->active || !sl->healthy || strcmp(sl->model_id, mid) != 0)
        return 0;
    if (sl->max_inflight > 0u && sl->inflight >= sl->max_inflight)
        return 0;
    if (heavy_pf && sl->exclude_heavy_prefill) {
        rt->heavy_prefill_bypasses += 1u;
        return 0;
    }
    if (fr_pool_blocked(rt, sl->pool_id, heavy_pf))
        return 0;
    if (prompt_toks > SPARK_FR_GT48K_TOKENS && !sl->gt48k_native_ready)
        return 0;
    return 1;
}

static inline uint32_t fr_kv_permille(const SparkFleetSlice *sl)
{
    if (sl->kv_cap_tokens == 0u)
        return 0u;
    return (uint32_t)(((uint64_t)sl->kv_used_tokens * 1000ull) / sl->kv_cap_tokens);
}

static inline int32_t fr_pick_least_slice(
    SparkFleetRouter *rt, const int32_t *cands, uint32_t count)
{
    int32_t best = cands[0];
    uint32_t start = (uint32_t)(rt->rr_cursor++ % count);
    for (uint32_t k = 0u; k < count; ++k) {
        int32_t idx = cands[(start + k) % count];
        const SparkFleetSlice *cur = &rt->slices[idx];
        const SparkFleetSlice *top = &rt->slices[best];
        if (cur->inflight < top->inflight)
            best = idx;
        else if (cur->inflight == top->inflight && fr_kv_permille(cur) < fr_kv_permille(top))
            best = idx;
    }
    return best;
}

static inline int32_t fr_pool_reload_ok(const SparkFleetPool *p, uint32_t heavy_pf)
{
    if (p->id[0] == '\0' || p->excluded || p->leased)
        return 0;
    if (heavy_pf && p->exclude_heavy_prefill)
        return 0;
    return 1;
}

static inline int32_t SparkFleetSelectReloadPool(
    SparkFleetRouter *rt, const SparkFleetModel *m, uint32_t prompt_toks, SparkFleetRejectCode *rej)
{
    uint32_t heavy_pf = prompt_toks > SPARK_FR_HEAVY_PREFILL_TOKENS ? 1u : 0u;
    int32_t best = -1;
    if (rt->breaker_watts_est + SPARK_FR_POOL_ACTIVATE_WATTS > rt->breaker_limit_watts) {
        *rej = SPARK_FR_REJECT_BREAKER_LIMIT;
        return -1;
    }
    if (!m->global_kv_enabled && m->last_resident_pool[0] != '\0') {
        int32_t pref = SparkFleetFindPool(rt, m->last_resident_pool);
        if (pref >= 0 && fr_pool_reload_ok(&rt->pools[pref], heavy_pf)) {
            rt->soft_affinity_reloads += 1u;
            return pref;
        }
    }
    for (uint32_t i = 0u; i < rt->pool_count; ++i) {
        if (!fr_pool_reload_ok(&rt->pools[i], heavy_pf))
            continue;
        if (best < 0 || rt->pools[i].active_load < rt->pools[best].active_load)
            best = (int32_t)i;
    }
    return best;
}

static inline int32_t fr_collect_cands(
    SparkFleetRouter *rt, const char *mid, uint32_t prompt_toks, uint64_t skip_mask, int32_t *out)
{
    int32_t n = 0;
    for (uint32_t i = 0u; i < rt->slice_count; ++i) {
        if (i < 64u && ((skip_mask >> i) & 1ULL) != 0ULL)
            continue;
        if (fr_slice_open(rt, &rt->slices[i], mid, prompt_toks))
            out[n++] = (int32_t)i;
    }
    return n;
}

static inline int32_t fr_choose_cand(
    SparkFleetRouter *rt, const SparkFleetModel *m, const int32_t *cands, uint32_t cnt, uint64_t phash)
{
    uint32_t min_load = rt->slices[cands[0]].inflight;
    int32_t pref;
    for (uint32_t i = 1u; i < cnt; ++i) {
        if (rt->slices[cands[i]].inflight < min_load)
            min_load = rt->slices[cands[i]].inflight;
    }
    pref = cands[(uint32_t)(phash % cnt)];
    if (rt->slices[pref].inflight <= min_load + 1u && fr_kv_permille(&rt->slices[pref]) < 900u) {
        if (m->global_kv_enabled)
            rt->compact_global_kv_hits += 1u;
        return pref;
    }
    return fr_pick_least_slice(rt, cands, cnt);
}

static inline SparkStatus SparkFleetSelectSliceEx(
    SparkFleetRouter *rt, const SparkFleetRouteReq *req, uint64_t skip_mask, SparkFleetRouteOut *out)
{
    int32_t cands[SPARK_FR_MAX_SLICES];
    int32_t midx, cnt;
    const SparkFleetModel *m;
    if (!rt || !req || !out)
        return SPARK_STATUS_INVALID_ARGUMENT;
    memset(out, 0, sizeof(*out));
    out->model_index = -1;
    out->slice_index = -1;
    out->reload_pool_index = -1;
    out->is_gt48k = req->prompt_tokens > SPARK_FR_GT48K_TOKENS ? 1u : 0u;
    midx = SparkFleetResolveModel(rt, req->model_name);
    if (midx < 0) {
        out->reject_code = SPARK_FR_REJECT_UNKNOWN_MODEL;
        return SPARK_STATUS_NOT_FOUND;
    }
    out->model_index = midx;
    m = &rt->models[midx];
    if (m->context_window > 0u && req->prompt_tokens > m->context_window) {
        out->reject_code = SPARK_FR_REJECT_CONTEXT_EXCEEDED;
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    cnt = fr_collect_cands(rt, m->id, req->prompt_tokens, skip_mask, cands);
    if (cnt > 0) {
        out->slice_index = fr_choose_cand(rt, m, cands, (uint32_t)cnt, req->prefix_hash);
        return SPARK_STATUS_OK;
    }
    if (out->is_gt48k && fr_collect_cands(rt, m->id, 1024u, skip_mask, cands) > 0) {
        out->reject_code = SPARK_FR_REJECT_GT48K_UNQUALIFIED;
        return SPARK_STATUS_UNSUPPORTED;
    }
    out->reject_code = SPARK_FR_REJECT_NO_ACTIVE_SLICE;
    out->reload_pool_index = SparkFleetSelectReloadPool(rt, m, req->prompt_tokens, &out->reject_code);
    if (out->reload_pool_index >= 0 && (uint32_t)out->reload_pool_index < rt->pool_count) {
        rt->breaker_watts_est += SPARK_FR_POOL_ACTIVATE_WATTS;
        rt->pools[out->reload_pool_index].active_load += 1u;
    }
    return SPARK_STATUS_BUSY;
}

static inline SparkStatus SparkFleetSelectSlice(
    SparkFleetRouter *rt, const SparkFleetRouteReq *req, SparkFleetRouteOut *out)
{
    return SparkFleetSelectSliceEx(rt, req, 0u, out);
}

static inline void SparkFleetReserveSlice(SparkFleetRouter *rt, int32_t slice_idx, uint32_t is_gt48k)
{
    int32_t pidx;
    if (!rt || slice_idx < 0 || (uint32_t)slice_idx >= rt->slice_count)
        return;
    rt->slices[slice_idx].inflight += 1u;
    rt->total_requests += 1u;
    if (is_gt48k)
        rt->gt48k_requests_routed += 1u;
    pidx = SparkFleetFindPool(rt, rt->slices[slice_idx].pool_id);
    if (pidx >= 0)
        rt->pools[pidx].active_load += 1u;
}

static inline void SparkFleetReleaseSlice(SparkFleetRouter *rt, int32_t slice_idx)
{
    int32_t pidx;
    if (!rt || slice_idx < 0 || (uint32_t)slice_idx >= rt->slice_count)
        return;
    if (rt->slices[slice_idx].inflight > 0u)
        rt->slices[slice_idx].inflight -= 1u;
    pidx = SparkFleetFindPool(rt, rt->slices[slice_idx].pool_id);
    if (pidx >= 0 && rt->pools[pidx].active_load > 0u)
        rt->pools[pidx].active_load -= 1u;
}

static inline void SparkFleetActivateSlice(SparkFleetRouter *rt, int32_t slice_idx, const char *model_id)
{
    int32_t midx;
    if (!rt || slice_idx < 0 || (uint32_t)slice_idx >= rt->slice_count || !model_id)
        return;
    fr_copy_str(rt->slices[slice_idx].model_id, sizeof(rt->slices[slice_idx].model_id), model_id);
    rt->slices[slice_idx].active = 1u;
    rt->slices[slice_idx].healthy = 1u;
    midx = SparkFleetResolveModel(rt, model_id);
    if (midx >= 0 && rt->slices[slice_idx].pool_id[0] != '\0')
        fr_copy_str(rt->models[midx].last_resident_pool, 32u, rt->slices[slice_idx].pool_id);
}

static inline int32_t SparkFleetVerifyBearer(const char *expected, const char *auth_hdr)
{
    static const char kPfx[] = "Bearer ";
    size_t elen, hlen;
    uint8_t diff = 0u;
    if (!expected || expected[0] == '\0' || !auth_hdr)
        return 0;
    if (strncmp(auth_hdr, kPfx, 7u) != 0)
        return 0;
    elen = strlen(expected);
    hlen = strlen(auth_hdr + 7u);
    if (elen != hlen)
        return 0;
    for (size_t i = 0u; i < elen; ++i)
        diff |= (uint8_t)(expected[i] ^ auth_hdr[7u + i]);
    return diff == 0u ? 1 : 0;
}

static inline int32_t SparkFleetGrantLease(
    SparkFleetRouter *rt, const char *lease_id, const char *pool_id, const char *owner)
{
    int32_t pidx = SparkFleetFindPool(rt, pool_id);
    if (pidx < 0 || !lease_id || lease_id[0] == '\0')
        return 0;
    if (rt->pools[pidx].leased && strcmp(rt->pools[pidx].lease_id, lease_id) != 0)
        return 0;
    rt->pools[pidx].leased = 1u;
    fr_copy_str(rt->pools[pidx].lease_id, sizeof(rt->pools[pidx].lease_id), lease_id);
    fr_copy_str(rt->pools[pidx].lease_owner, sizeof(rt->pools[pidx].lease_owner),
        owner ? owner : "lease_client");
    return 1;
}

static inline int32_t SparkFleetReleaseLease(SparkFleetRouter *rt, const char *lease_id)
{
    if (!rt || !lease_id || lease_id[0] == '\0')
        return 0;
    for (uint32_t i = 0u; i < rt->pool_count; ++i) {
        if (rt->pools[i].leased && strcmp(rt->pools[i].lease_id, lease_id) == 0) {
            rt->pools[i].leased = 0u;
            rt->pools[i].lease_id[0] = '\0';
            rt->pools[i].lease_owner[0] = '\0';
            return 1;
        }
    }
    return 0;
}

#endif
