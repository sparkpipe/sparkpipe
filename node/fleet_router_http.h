#ifndef SPARKPIPE_NODE_FLEET_ROUTER_HTTP_H
#define SPARKPIPE_NODE_FLEET_ROUTER_HTTP_H

#include <errno.h>
#include <inttypes.h>
#include <poll.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "node/fleet_router_config.h"

static inline void fr_conn_reset(SparkFleetRouter *rt, SparkFleetConn *c)
{
    if (c->client_fd >= 0)
        close(c->client_fd);
    if (c->upstream_fd >= 0)
        close(c->upstream_fd);
    if (c->slice_index >= 0)
        SparkFleetReleaseSlice(rt, c->slice_index);
    if (c->slab.pointer)
        (void)SparkArenaRelease(&rt->arena, &c->slab);
    memset(c, 0, sizeof(*c));
    c->client_fd = -1;
    c->upstream_fd = -1;
    c->model_index = -1;
    c->slice_index = -1;
}

static inline int32_t fr_format_json_resp(
    char *dst, size_t cap, uint32_t code, const char *status_txt, const char *body)
{
    size_t blen = strlen(body);
    int32_t n = snprintf(dst, cap,
        "HTTP/1.1 %u %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n%s",
        code, status_txt, blen, body);
    if (n < 0 || (size_t)n >= cap)
        return 0;
    return n;
}

static inline void fr_queue_local_json(
    SparkFleetConn *c, uint32_t code, const char *status_txt, const char *body)
{
    char *buf = (char *)c->slab.pointer;
    int32_t n = fr_format_json_resp(buf, c->slab.usable_bytes, code, status_txt, body);
    c->resp_len = n > 0 ? (size_t)n : 0u;
    c->resp_sent = 0u;
    c->phase = SPARK_FR_CONN_SEND_LOCAL;
}

static inline uint32_t fr_count_healthy_slices(const SparkFleetRouter *rt, const char *mid)
{
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < rt->slice_count; ++i) {
        if (rt->slices[i].active && rt->slices[i].healthy && strcmp(rt->slices[i].model_id, mid) == 0)
            cnt += 1u;
    }
    return cnt;
}

static inline void fr_build_health_json(const SparkFleetRouter *rt, SparkFleetConn *c)
{
    char body[2048];
    uint32_t active_slices = 0u;
    for (uint32_t i = 0u; i < rt->slice_count; ++i) {
        if (rt->slices[i].active && rt->slices[i].healthy)
            active_slices += 1u;
    }
    snprintf(body, sizeof(body),
        "{\"ok\":%s,\"status\":\"%s\",\"engine\":\"sparkpipe_fleet_router_c11\","
        "\"fleet\":\"%s\",\"routing_mode\":\"fleet_agnostic_dynamic_pools\","
        "\"active_slices\":%u,\"models\":%u,\"pools\":%u,"
        "\"gt48k_requests_routed\":%" PRIu64 ",\"gt48k_slow_fallbacks\":%" PRIu64 ","
        "\"breaker_watts_est\":%u,\"breaker_limit_watts\":%u}",
        active_slices > 0u ? "true" : "false",
        active_slices > 0u ? "ok" : "degraded",
        rt->fleet_name, active_slices, rt->model_count, rt->pool_count,
        rt->gt48k_requests_routed, rt->gt48k_slow_fallbacks,
        rt->breaker_watts_est, rt->breaker_limit_watts);
    fr_queue_local_json(c, active_slices > 0u ? 200u : 503u,
        active_slices > 0u ? "OK" : "Service Unavailable", body);
}

static inline void fr_append_model_item(
    const SparkFleetRouter *rt, const SparkFleetModel *m, char *buf, size_t cap, size_t *off)
{
    uint32_t reps = fr_count_healthy_slices(rt, m->id);
    const char *pref = (!m->global_kv_enabled && m->last_resident_pool[0] != '\0') ?
        m->last_resident_pool : "";
    int32_t w;
    if (pref[0] != '\0') {
        w = snprintf(buf + *off, cap - *off,
            "{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"sparkpipe\","
            "\"context_window\":%u,\"max_output_tokens\":%u,\"resident\":%s,\"replicas\":%u,"
            "\"pinned\":false,\"routing_mode\":\"fleet_agnostic_dynamic_pools\","
            "\"global_kv_enabled\":%s,\"kv_policy\":\"%s\",\"preferred_reload_pool\":\"%s\"}",
            m->id, m->context_window, m->max_output_tokens, reps > 0u ? "true" : "false",
            reps, m->global_kv_enabled ? "true" : "false", SparkFleetKvPolicyName(m->kv_policy), pref);
    } else {
        w = snprintf(buf + *off, cap - *off,
            "{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"sparkpipe\","
            "\"context_window\":%u,\"max_output_tokens\":%u,\"resident\":%s,\"replicas\":%u,"
            "\"pinned\":false,\"routing_mode\":\"fleet_agnostic_dynamic_pools\","
            "\"global_kv_enabled\":%s,\"kv_policy\":\"%s\",\"preferred_reload_pool\":null}",
            m->id, m->context_window, m->max_output_tokens, reps > 0u ? "true" : "false",
            reps, m->global_kv_enabled ? "true" : "false", SparkFleetKvPolicyName(m->kv_policy));
    }
    if (w > 0 && *off + (size_t)w < cap)
        *off += (size_t)w;
}

static inline void fr_build_models_json(const SparkFleetRouter *rt, SparkFleetConn *c)
{
    char body[16384];
    size_t off = 0u;
    int32_t w = snprintf(body, sizeof(body), "{\"object\":\"list\",\"fleet\":\"%s\",\"data\":[", rt->fleet_name);
    if (w < 0 || (size_t)w >= sizeof(body)) {
        fr_queue_local_json(c, 500u, "Internal Server Error", "{\"error\":{\"code\":\"models_overflow\"}}");
        return;
    }
    off = (size_t)w;
    for (uint32_t i = 0u; i < rt->model_count && off + 512u < sizeof(body); ++i) {
        if (i > 0u)
            body[off++] = ',';
        fr_append_model_item(rt, &rt->models[i], body, sizeof(body), &off);
    }
    if (off + 4u < sizeof(body)) {
        body[off++] = ']';
        body[off++] = '}';
        body[off] = '\0';
    }
    fr_queue_local_json(c, 200u, "OK", body);
}

static inline void fr_build_sched_status(const SparkFleetRouter *rt, SparkFleetConn *c)
{
    char body[8192];
    uint32_t leased_cnt = 0u, excl_cnt = 0u;
    for (uint32_t i = 0u; i < rt->pool_count; ++i) {
        if (rt->pools[i].leased)
            leased_cnt += 1u;
        if (rt->pools[i].excluded)
            excl_cnt += 1u;
    }
    snprintf(body, sizeof(body),
        "{\"ok\":true,\"engine\":\"sparkpipe_fleet_router_c11\",\"fleet\":\"%s\","
        "\"pools_total\":%u,\"pools_leased\":%u,\"pools_excluded\":%u,\"slices_total\":%u,"
        "\"total_requests\":%" PRIu64 ",\"gt48k_requests_routed\":%" PRIu64 ","
        "\"gt48k_slow_fallbacks\":%" PRIu64 ",\"compact_global_kv_hits\":%" PRIu64 ","
        "\"soft_affinity_reloads\":%" PRIu64 ",\"heavy_prefill_bypasses\":%" PRIu64 ","
        "\"breaker_watts_est\":%u,\"breaker_limit_watts\":%u}",
        rt->fleet_name, rt->pool_count, leased_cnt, excl_cnt, rt->slice_count,
        rt->total_requests, rt->gt48k_requests_routed, rt->gt48k_slow_fallbacks,
        rt->compact_global_kv_hits, rt->soft_affinity_reloads, rt->heavy_prefill_bypasses,
        rt->breaker_watts_est, rt->breaker_limit_watts);
    fr_queue_local_json(c, 200u, "OK", body);
}

static inline int32_t fr_is_hdr_line_end(char ch)
{
    return (ch == '\r' || ch == '\n' || ch == '\0') ? 1 : 0;
}

static inline int32_t fr_hdr_key_match(const char *p, const char *key, size_t klen)
{
    size_t j = 0u;
    while (j < klen && tolower((uint8_t)p[j]) == tolower((uint8_t)key[j]))
        ++j;
    return j == klen;
}

static inline int32_t fr_extract_hdr_val(
    const char *buf, const char *hend, const char *key, char *out, size_t cap)
{
    size_t klen = strlen(key);
    const char *p = buf;
    size_t i = 0u;
    while (p + klen < hend) {
        if ((p == buf || p[-1] == '\n') && fr_hdr_key_match(p, key, klen))
            break;
        ++p;
    }
    if (p + klen >= hend)
        return 0;
    p += klen;
    while (p < hend && *p == ' ')
        ++p;
    while (p + i < hend && i + 1u < cap && !fr_is_hdr_line_end(p[i])) {
        out[i] = p[i];
        ++i;
    }
    out[i] = '\0';
    return 1;
}

static inline int32_t fr_parse_http_head(SparkFleetConn *c)
{
    char *buf = (char *)c->slab.pointer;
    char *hend;
    char cl_str[32];
    char te_str[32];
    int32_t has_cl;
    buf[c->req_len] = '\0';
    hend = strstr(buf, "\r\n\r\n");
    if (!hend)
        return 0;
    c->req_header_end = (size_t)(hend - buf) + 4u;
    if (!strstr(buf, "\r\n") || sscanf(buf, "%7s %127s", c->method, c->path) != 2)
        return -1;
    if (fr_extract_hdr_val(buf, hend, "Transfer-Encoding:", te_str, sizeof(te_str)))
        return -2;
    has_cl = fr_extract_hdr_val(buf, hend, "Content-Length:", cl_str, sizeof(cl_str));
    if (has_cl) {
        uint32_t cl = 0u;
        if (SparkNetParseU32(cl_str, &cl) != 0)
            return -1;
        c->content_length = (size_t)cl;
    } else if (strcmp(c->method, "POST") == 0) {
        return -3;
    }
    (void)fr_extract_hdr_val(buf, hend, "Authorization:", c->auth_header, sizeof(c->auth_header));
    return 1;
}

static inline int32_t fr_connect_upstream_slice(SparkFleetRouter *rt, SparkFleetConn *c, int32_t sidx)
{
    struct sockaddr_in addr;
    const SparkFleetSlice *sl = &rt->slices[sidx];
    int32_t fd;
    int32_t rc;
    if (sl->upstream_port == 0u || sl->upstream_port > 65535u)
        return 0;
    fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0)
        return 0;
    if (SparkNetSetNonblocking(fd) != 0) {
        close(fd);
        return 0;
    }
    (void)SparkNetSetLowLatency(fd);
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)sl->upstream_port);
    if (inet_pton(AF_INET, sl->upstream_host, &addr.sin_addr) != 1) {
        close(fd);
        return 0;
    }
    rc = connect(fd, (struct sockaddr *)&addr, sizeof(addr));
    if (rc < 0 && errno != EINPROGRESS) {
        close(fd);
        rt->slices[sidx].healthy = 0u;
        return 0;
    }
    c->upstream_fd = fd;
    c->slice_index = sidx;
    if (sidx < 32)
        if (sidx >= 0 && sidx < 64) c->tried_mask |= (1ULL << (uint32_t)sidx);
    SparkFleetReserveSlice(rt, sidx, c->counted_req ? 0u : c->is_gt48k);
    if (c->counted_req && rt->total_requests > 0u)
        rt->total_requests -= 1u;
    c->counted_req = 1u;
    c->up_sent = 0u;
    c->phase = rc == 0 ? SPARK_FR_CONN_SEND_UP : SPARK_FR_CONN_CONNECT_UP;
    return 1;
}

static inline int32_t fr_try_route_upstream(SparkFleetRouter *rt, SparkFleetConn *c, const char *mname)
{
    SparkFleetRouteReq rreq;
    SparkFleetRouteOut rout;
    memset(&rreq, 0, sizeof(rreq));
    memset(&rout, 0, sizeof(rout));
    fr_copy_str(rreq.model_name, sizeof(rreq.model_name), mname);
    rreq.prefix_hash = c->prefix_hash;
    rreq.prompt_tokens = c->prompt_tokens;
    while (SparkFleetSelectSliceEx(rt, &rreq, c->tried_mask, &rout) == SPARK_STATUS_OK) {
        c->model_index = rout.model_index;
        c->is_gt48k = rout.is_gt48k;
        if (fr_connect_upstream_slice(rt, c, rout.slice_index))
            return 1;
    }
    if (rout.reject_code == SPARK_FR_REJECT_UNKNOWN_MODEL)
        fr_queue_local_json(c, 404u, "Not Found", "{\"error\":{\"code\":\"model_not_found\"}}");
    else if (rout.reject_code == SPARK_FR_REJECT_CONTEXT_EXCEEDED)
        fr_queue_local_json(c, 400u, "Bad Request", "{\"error\":{\"code\":\"context_length_exceeded\"}}");
    else if (rout.reject_code == SPARK_FR_REJECT_GT48K_UNQUALIFIED)
        fr_queue_local_json(c, 503u, "Service Unavailable", "{\"error\":{\"code\":\"gt48k_native_required\"}}");
    else
        fr_queue_local_json(c, 503u, "Service Unavailable", "{\"error\":{\"code\":\"model_not_loaded\"}}");
    return 0;
}

static inline void fr_handle_lease_post(
    SparkFleetRouter *rt, SparkFleetConn *c, const SparkJsonDocument *doc, int32_t root)
{
    char lid[48], pid[32], own[32];
    if (!SparkFleetVerifyBearer(rt->admin_token, c->auth_header)) {
        fr_queue_local_json(c, 401u, "Unauthorized", "{\"error\":{\"code\":\"unauthorized\"}}");
        return;
    }
    if (!fr_json_str(doc, root, "lease_id", lid, sizeof(lid)) ||
        !fr_json_str(doc, root, "pool_id", pid, sizeof(pid))) {
        fr_queue_local_json(c, 400u, "Bad Request", "{\"error\":{\"code\":\"bad_request\"}}");
        return;
    }
    if (!fr_json_str(doc, root, "owner", own, sizeof(own)))
        fr_copy_str(own, sizeof(own), "lease_client");
    if (SparkFleetGrantLease(rt, lid, pid, own))
        fr_queue_local_json(c, 200u, "OK", "{\"ok\":true}");
    else
        fr_queue_local_json(c, 409u, "Conflict", "{\"ok\":false}");
}

static inline int32_t fr_is_proxy_post_path(const char *path)
{
    if (strcmp(path, "/v1/chat/completions") == 0)
        return 1;
    if (strcmp(path, "/v1/tokenize") == 0 || strcmp(path, "/v1/detokenize") == 0)
        return 1;
    return 0;
}

static inline void fr_dispatch_post(SparkFleetRouter *rt, SparkFleetConn *c)
{
    SparkJsonDocument doc;
    const char *body = (const char *)c->slab.pointer + c->req_header_end;
    size_t blen = c->content_length;
    char mname[64];
    int32_t is_lease = strcmp(c->path, "/scheduler/lease") == 0 ? 1 : 0;
    c->up_sent = 0u;
    mname[0] = '\0';
    c->prefix_hash = SparkFleetPrefixHash((const uint8_t *)body, (uint32_t)blen);
    c->prompt_tokens = (uint32_t)(blen / 4u);
    if (SparkJsonParseInArena(body, blen, rt->json_tokens, SPARK_FR_JSON_MAX_TOKENS, &doc) == SPARK_STATUS_OK) {
        int32_t root = SparkJsonGetRootToken(&doc);
        if (root >= 0 && SparkJsonTokenIsType(&doc, root, SPARK_JSON_TOKEN_OBJECT)) {
            if (is_lease) {
                fr_handle_lease_post(rt, c, &doc, root);
                return;
            }
            (void)fr_json_str(&doc, root, "model", mname, sizeof(mname));
            {
                uint32_t jtoks = fr_json_u32(&doc, root, "prompt_tokens", c->prompt_tokens);
                if (jtoks > c->prompt_tokens)
                    c->prompt_tokens = jtoks;
            }
        }
    } else if (is_lease) {
        fr_queue_local_json(c, 400u, "Bad Request", "{\"error\":{\"code\":\"invalid_json\"}}");
        return;
    }
    if (!fr_is_proxy_post_path(c->path)) {
        fr_queue_local_json(c, 404u, "Not Found", "{\"error\":{\"code\":\"not_supported\"}}");
        return;
    }
    (void)fr_try_route_upstream(rt, c, mname);
}

static inline void fr_dispatch_get(SparkFleetRouter *rt, SparkFleetConn *c)
{
    if (strcmp(c->path, "/health") == 0)
        fr_build_health_json(rt, c);
    else if (strcmp(c->path, "/api/hello") == 0)
        fr_queue_local_json(c, 200u, "OK", "{\"ok\":true}");
    else if (strcmp(c->path, "/v1/models") == 0 || strcmp(c->path, "/v1/codex/models") == 0)
        fr_build_models_json(rt, c);
    else if (strcmp(c->path, "/scheduler/status") == 0)
        fr_build_sched_status(rt, c);
    else
        fr_queue_local_json(c, 404u, "Not Found", "{\"error\":{\"code\":\"not_found\"}}");
}

static inline void fr_dispatch_request(SparkFleetRouter *rt, SparkFleetConn *c)
{
    if (strcmp(c->method, "GET") == 0) {
        fr_dispatch_get(rt, c);
        return;
    }
    if (strcmp(c->method, "DELETE") == 0 && strncmp(c->path, "/scheduler/lease/", 17u) == 0) {
        if (!SparkFleetVerifyBearer(rt->admin_token, c->auth_header))
            fr_queue_local_json(c, 401u, "Unauthorized", "{\"error\":{\"code\":\"unauthorized\"}}");
        else if (SparkFleetReleaseLease(rt, c->path + 17u))
            fr_queue_local_json(c, 200u, "OK", "{\"ok\":true}");
        else
            fr_queue_local_json(c, 404u, "Not Found", "{\"ok\":false}");
        return;
    }
    if (strcmp(c->method, "POST") == 0) {
        fr_dispatch_post(rt, c);
        return;
    }
    fr_queue_local_json(c, 405u, "Method Not Allowed", "{\"error\":{\"code\":\"method_not_allowed\"}}");
}

static inline int32_t fr_promote_jumbo_slab(SparkFleetRouter *rt, SparkFleetConn *c, size_t needed)
{
    SparkArenaAllocation big;
    if (needed <= c->slab.usable_bytes)
        return 1;
    if (needed >= SPARK_FR_JUMBO_SLAB_BYTES)
        return 0;
    if (SparkArenaAcquire(&rt->arena, SPARK_FR_JUMBO_SLAB_BYTES, &big) != 0)
        return 0;
    memcpy(big.pointer, c->slab.pointer, c->req_len);
    ((char *)big.pointer)[c->req_len] = '\0';
    (void)SparkArenaRelease(&rt->arena, &c->slab);
    c->slab = big;
    return 1;
}

static inline int32_t fr_errno_transient(void)
{
    return (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) ? 1 : 0;
}

static inline void fr_reject_head_error(SparkFleetConn *c, int32_t hr)
{
    if (hr == -2)
        fr_queue_local_json(c, 501u, "Not Implemented", "{\"error\":{\"code\":\"transfer_encoding_unsupported\"}}");
    else if (hr == -3)
        fr_queue_local_json(c, 411u, "Length Required", "{\"error\":{\"code\":\"content_length_required\"}}");
    else
        fr_queue_local_json(c, 400u, "Bad Request", "{\"error\":{\"code\":\"bad_headers\"}}");
}

static inline void fr_step_read_req(SparkFleetRouter *rt, SparkFleetConn *c)
{
    char *buf = (char *)c->slab.pointer;
    ssize_t n;
    if (c->req_len + 1u >= c->slab.usable_bytes) {
        fr_queue_local_json(c, 413u, "Payload Too Large", "{\"error\":{\"code\":\"payload_too_large\"}}");
        return;
    }
    n = recv(c->client_fd, buf + c->req_len, c->slab.usable_bytes - 1u - c->req_len, 0);
    if (n < 0 && fr_errno_transient())
        return;
    if (n <= 0) {
        fr_conn_reset(rt, c);
        return;
    }
    c->req_len += (size_t)n;
    buf[c->req_len] = '\0';
    if (c->req_header_end == 0u) {
        int32_t hr = fr_parse_http_head(c);
        if (hr < 0) {
            fr_reject_head_error(c, hr);
            return;
        }
        if (hr == 0)
            return;
        if (c->content_length >= SPARK_FR_JUMBO_SLAB_BYTES ||
            !fr_promote_jumbo_slab(rt, c, c->req_header_end + c->content_length + 1u)) {
            fr_queue_local_json(c, 413u, "Payload Too Large", "{\"error\":{\"code\":\"payload_too_large\"}}");
            return;
        }
        buf = (char *)c->slab.pointer;
        buf[c->req_len] = '\0';
    }
    if (c->req_len >= c->req_header_end + c->content_length)
        fr_dispatch_request(rt, c);
}

static inline void fr_failover_or_502(SparkFleetRouter *rt, SparkFleetConn *c)
{
    char mname[64];
    int32_t midx = c->model_index;
    if (c->upstream_fd >= 0) {
        close(c->upstream_fd);
        c->upstream_fd = -1;
    }
    if (c->slice_index >= 0) {
        rt->slices[c->slice_index].healthy = 0u;
        SparkFleetReleaseSlice(rt, c->slice_index);
        c->slice_index = -1;
    }
    mname[0] = '\0';
    if (midx >= 0 && (uint32_t)midx < rt->model_count)
        fr_copy_str(mname, sizeof(mname), rt->models[midx].id);
    if (!fr_try_route_upstream(rt, c, mname))
        fr_queue_local_json(c, 502u, "Bad Gateway", "{\"error\":{\"code\":\"upstream_unreachable\"}}");
}

static inline void fr_step_connect_up(SparkFleetRouter *rt, SparkFleetConn *c)
{
    int32_t err = 0;
    socklen_t elen = (socklen_t)sizeof(err);
    if (getsockopt(c->upstream_fd, SOL_SOCKET, SO_ERROR, &err, &elen) < 0 || err != 0) {
        fr_failover_or_502(rt, c);
        return;
    }
    c->phase = SPARK_FR_CONN_SEND_UP;
}

static inline void fr_step_send_up(SparkFleetRouter *rt, SparkFleetConn *c)
{
    const char *buf = (const char *)c->slab.pointer;
    size_t total = c->req_header_end + c->content_length;
    ssize_t n = send(c->upstream_fd, buf + c->up_sent, total - c->up_sent, MSG_NOSIGNAL);
    if (n < 0 && fr_errno_transient())
        return;
    if (n <= 0) {
        if (c->up_sent == 0u)
            fr_failover_or_502(rt, c);
        else
            fr_conn_reset(rt, c);
        return;
    }
    c->up_sent += (size_t)n;
    if (c->up_sent >= total) {
        c->resp_base = (total + 1u + 1024u <= c->slab.usable_bytes) ? (total + 1u) : 0u;
        c->resp_len = 0u;
        c->resp_sent = 0u;
        c->phase = SPARK_FR_CONN_RELAY_RESP;
    }
}

static inline void fr_relay_flush_client(SparkFleetRouter *rt, SparkFleetConn *c)
{
    const char *buf = (const char *)c->slab.pointer + c->resp_base;
    ssize_t s = send(c->client_fd, buf + c->resp_sent, c->resp_len - c->resp_sent, MSG_NOSIGNAL);
    if (s > 0) {
        c->resp_sent += (size_t)s;
        c->headers_forwarded = 1u;
        if (c->resp_sent == c->resp_len) {
            c->resp_len = 0u;
            c->resp_sent = 0u;
        }
        return;
    }
    if (s < 0 && !fr_errno_transient())
        fr_conn_reset(rt, c);
}

static inline void fr_relay_read_up(SparkFleetRouter *rt, SparkFleetConn *c)
{
    char *buf = (char *)c->slab.pointer + c->resp_base;
    size_t avail = c->slab.usable_bytes - c->resp_base;
    ssize_t r = recv(c->upstream_fd, buf, avail, 0);
    if (r > 0) {
        c->resp_len = (size_t)r;
        c->resp_sent = 0u;
        return;
    }
    if (r == 0) {
        if (!c->headers_forwarded)
            fr_queue_local_json(c, 502u, "Bad Gateway", "{\"error\":{\"code\":\"upstream_closed\"}}");
        else
            fr_conn_reset(rt, c);
        return;
    }
    if (!fr_errno_transient())
        fr_conn_reset(rt, c);
}

static inline void fr_step_relay_resp(SparkFleetRouter *rt, SparkFleetConn *c, int16_t up_rev, int16_t cl_rev)
{
    if ((cl_rev & (POLLHUP | POLLERR)) != 0) {
        fr_conn_reset(rt, c);
        return;
    }
    if (c->resp_sent < c->resp_len && (cl_rev & POLLOUT) != 0)
        fr_relay_flush_client(rt, c);
    if (c->phase != SPARK_FR_CONN_RELAY_RESP)
        return;
    if (c->resp_len == 0u && c->upstream_fd >= 0 && (up_rev & (POLLIN | POLLHUP | POLLERR)) != 0)
        fr_relay_read_up(rt, c);
}

static inline void fr_step_send_local(SparkFleetRouter *rt, SparkFleetConn *c)
{
    const char *buf = (const char *)c->slab.pointer;
    ssize_t n;
    if (c->resp_sent >= c->resp_len) {
        fr_conn_reset(rt, c);
        return;
    }
    n = send(c->client_fd, buf + c->resp_sent, c->resp_len - c->resp_sent, MSG_NOSIGNAL);
    if (n < 0 && fr_errno_transient())
        return;
    if (n <= 0) {
        fr_conn_reset(rt, c);
        return;
    }
    c->resp_sent += (size_t)n;
    if (c->resp_sent >= c->resp_len)
        fr_conn_reset(rt, c);
}

static inline SparkFleetConn *fr_find_free_conn(SparkFleetRouter *rt)
{
    for (uint32_t i = 0u; i < SPARK_FR_MAX_CONNS; ++i) {
        if (rt->conns[i].phase == SPARK_FR_CONN_FREE)
            return &rt->conns[i];
    }
    return 0;
}

static inline void fr_accept_clients(SparkFleetRouter *rt)
{
    while (rt->listen_fd >= 0) {
        struct sockaddr_in peer;
        socklen_t plen = (socklen_t)sizeof(peer);
        int32_t cfd = accept(rt->listen_fd, (struct sockaddr *)&peer, &plen);
        SparkFleetConn *slot;
        if (cfd < 0)
            return;
        slot = fr_find_free_conn(rt);
        if (!slot || SparkNetSetNonblocking(cfd) != 0 ||
            SparkArenaAcquire(&rt->arena, SPARK_FR_SMALL_SLAB_BYTES, &slot->slab) != 0) {
            close(cfd);
            continue;
        }
        (void)SparkNetSetLowLatency(cfd);
        slot->client_fd = cfd;
        slot->phase = SPARK_FR_CONN_READ_REQ;
    }
}

static inline int16_t fr_client_poll_events(const SparkFleetConn *c)
{
    if (c->phase == SPARK_FR_CONN_READ_REQ)
        return POLLIN;
    if (c->phase == SPARK_FR_CONN_SEND_LOCAL)
        return POLLOUT;
    if (c->phase == SPARK_FR_CONN_RELAY_RESP && c->resp_sent < c->resp_len)
        return POLLOUT;
    return 0;
}

static inline uint32_t fr_build_pollfds(
    const SparkFleetRouter *rt, struct pollfd *pfds, int32_t *cl_idx, int32_t *up_idx)
{
    uint32_t nfds = 0u;
    if (rt->listen_fd >= 0) {
        pfds[nfds].fd = rt->listen_fd;
        pfds[nfds].events = POLLIN;
        pfds[nfds].revents = 0;
        nfds += 1u;
    }
    for (uint32_t i = 0u; i < SPARK_FR_MAX_CONNS; ++i) {
        const SparkFleetConn *c = &rt->conns[i];
        cl_idx[i] = -1;
        up_idx[i] = -1;
        if (c->phase == SPARK_FR_CONN_FREE)
            continue;
        if (c->client_fd >= 0) {
            cl_idx[i] = (int32_t)nfds;
            pfds[nfds].fd = c->client_fd;
            pfds[nfds].events = fr_client_poll_events(c);
            pfds[nfds].revents = 0;
            nfds += 1u;
        }
        if (c->upstream_fd >= 0) {
            up_idx[i] = (int32_t)nfds;
            pfds[nfds].fd = c->upstream_fd;
            pfds[nfds].events = (c->phase == SPARK_FR_CONN_RELAY_RESP) ? POLLIN : POLLOUT;
            pfds[nfds].revents = 0;
            nfds += 1u;
        }
    }
    return nfds;
}

static inline void fr_step_conn(SparkFleetRouter *rt, SparkFleetConn *c, int16_t crev, int16_t urev)
{
    if (c->phase == SPARK_FR_CONN_READ_REQ && (crev & (POLLIN | POLLHUP | POLLERR)) != 0)
        fr_step_read_req(rt, c);
    else if (c->phase == SPARK_FR_CONN_CONNECT_UP && (urev & (POLLOUT | POLLHUP | POLLERR)) != 0)
        fr_step_connect_up(rt, c);
    else if (c->phase == SPARK_FR_CONN_SEND_UP && (urev & (POLLOUT | POLLHUP | POLLERR)) != 0)
        fr_step_send_up(rt, c);
    else if (c->phase == SPARK_FR_CONN_RELAY_RESP)
        fr_step_relay_resp(rt, c, urev, crev);
    else if (c->phase == SPARK_FR_CONN_SEND_LOCAL && (crev & (POLLOUT | POLLHUP | POLLERR)) != 0)
        fr_step_send_local(rt, c);
}

static inline SparkStatus SparkFleetRouterStep(SparkFleetRouter *rt, int32_t timeout_ms)
{
    struct pollfd pfds[1u + 2u * SPARK_FR_MAX_CONNS];
    int32_t cl_idx[SPARK_FR_MAX_CONNS];
    int32_t up_idx[SPARK_FR_MAX_CONNS];
    uint32_t nfds;
    if (!rt)
        return SPARK_STATUS_INVALID_ARGUMENT;
    nfds = fr_build_pollfds(rt, pfds, cl_idx, up_idx);
    if (poll(pfds, (nfds_t)nfds, timeout_ms) < 0)
        return errno == EINTR ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
    if (rt->listen_fd >= 0 && (pfds[0].revents & POLLIN) != 0)
        fr_accept_clients(rt);
    for (uint32_t i = 0u; i < SPARK_FR_MAX_CONNS; ++i) {
        int16_t crev = cl_idx[i] >= 0 ? pfds[cl_idx[i]].revents : 0;
        int16_t urev = up_idx[i] >= 0 ? pfds[up_idx[i]].revents : 0;
        fr_step_conn(rt, &rt->conns[i], crev, urev);
    }
    return SPARK_STATUS_OK;
}

#endif
