#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#define SPARKPIPE_FLEET_ROUTER_LIBRARY_ONLY 1
#include "node/fleet_router.c"

typedef struct MockUpstream {
    int32_t listen_fd;
    uint32_t port;
    uint32_t requests_handled;
    size_t last_req_bytes;
} MockUpstream;

static void mock_upstream_start(MockUpstream *u)
{
    struct sockaddr_in addr;
    socklen_t alen = (socklen_t)sizeof(addr);
    memset(u, 0, sizeof(*u));
    u->listen_fd = SparkNetCreateListenSocket("127.0.0.1", 0u);
    assert(u->listen_fd >= 0);
    assert(getsockname(u->listen_fd, (struct sockaddr *)&addr, &alen) == 0);
    u->port = (uint32_t)ntohs(addr.sin_port);
}

static void *mock_upstream_thread(void *arg)
{
    MockUpstream *u = (MockUpstream *)arg;
    struct sockaddr_in peer;
    socklen_t plen = (socklen_t)sizeof(peer);
    int32_t cfd = accept(u->listen_fd, (struct sockaddr *)&peer, &plen);
    if (cfd >= 0) {
        char buf[65536];
        size_t total = 0u, need = 0u, hend_off = 0u;
        for (;;) {
            size_t off = total < 32768u ? total : 32768u;
            size_t avail = sizeof(buf) - 1u - off;
            ssize_t r = recv(cfd, buf + off, avail > 16384u ? 16384u : avail, 0);
            if (r <= 0)
                break;
            total += (size_t)r;
            if (hend_off == 0u && total < 32768u) {
                char *hend;
                buf[total] = '\0';
                hend = strstr(buf, "\r\n\r\n");
                if (hend) {
                    const char *cl = strstr(buf, "Content-Length:");
                    hend_off = (size_t)(hend - buf) + 4u;
                    if (cl)
                        need = (size_t)strtoull(cl + 15, 0, 10);
                }
            }
            if (hend_off > 0u && total >= hend_off + need)
                break;
        }
        u->last_req_bytes = total;
        u->requests_handled += 1u;
        {
            static const char kResp[] =
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                "Content-Length: 42\r\nConnection: close\r\n\r\n"
                "{\"id\":\"cmpl-1\",\"choices\":[{\"index\":0}]}   ";
            (void)send(cfd, kResp, strlen(kResp), 0);
        }
        close(cfd);
    }
    return 0;
}

static void test_kv_classification_and_soft_affinity(void)
{
    SparkFleetRouter rt;
    static const char kCfg[] =
        "{"
        "\"fleet\":\"all\","
        "\"default_model\":\"deepseek-v4.1-flash\","
        "\"static_excluded_pools\":[\"pod_excl_a\",\"pod_excl_b\",\"omen5090\"],"
        "\"scheduler\":{\"max_inflight_per_tp16_slice\":7,\"breaker_ceiling_kw\":120.0},"
        "\"pools\":["
        "{\"id\":\"fleet0\",\"sparks\":16},"
        "{\"id\":\"fleet1\",\"sparks\":16},"
        "{\"id\":\"fleet2\",\"sparks\":16},"
        "{\"id\":\"pod_excl_a\",\"sparks\":16},"
        "{\"id\":\"lenovo9\",\"sparks\":1}"
        "],"
        "\"catalog\":["
        "{\"id\":\"deepseek-v4.1-flash\",\"aliases\":[\"deepseek-v4.1-flash-1214\"],"
        "\"tp\":4,\"context_window\":262144,\"kv_bytes_per_token\":3200,"
        "\"nvme_pools\":[\"fleet0\",\"fleet1\",\"fleet2\"]},"
        "{\"id\":\"glm-5.4\",\"aliases\":[\"zai-org/GLM-5.4\"],"
        "\"tp\":16,\"context_window\":1048576,\"kv_bytes_per_token\":130560,"
        "\"nvme_pools\":[\"fleet1\",\"fleet2\"]},"
        "{\"id\":\"ling-3.3-flash\",\"tp\":16,\"context_window\":262144}"
        "]"
        "}";
    SparkFleetRouteReq req;
    SparkFleetRouteOut out;

    assert(SparkFleetRouterInit(&rt) == SPARK_STATUS_OK);
    assert(SparkFleetLoadConfigText(&rt, kCfg, strlen(kCfg)) == SPARK_STATUS_OK);
    (void)SparkFleetLoadCatalogFile(&rt, "site/models-catalog.json");

    assert(rt.model_count == 3u);
    assert(rt.models[0].global_kv_enabled == 1u);
    assert(rt.models[0].kv_policy == SPARK_FLEET_KV_GLOBAL_COMPACT);
    assert(rt.models[1].global_kv_enabled == 0u);
    assert(rt.models[1].kv_policy == SPARK_FLEET_KV_LOCAL_SOFT_AFFINITY);
    assert(rt.models[2].global_kv_enabled == 0u);

    fr_copy_str(rt.models[1].last_resident_pool, 32u, "fleet2");
    memset(&req, 0, sizeof(req));
    fr_copy_str(req.model_name, sizeof(req.model_name), "zai-org/GLM-5.4");
    req.prompt_tokens = 2048u;
    assert(SparkFleetSelectSlice(&rt, &req, &out) == SPARK_STATUS_BUSY);
    assert(out.reload_pool_index == SparkFleetFindPool(&rt, "fleet2"));
    assert(rt.soft_affinity_reloads == 1u);

    assert(SparkFleetGrantLease(&rt, "lease-f2", "fleet2", "kllm") == 1);
    assert(SparkFleetSelectSlice(&rt, &req, &out) == SPARK_STATUS_BUSY);
    assert(out.reload_pool_index == SparkFleetFindPool(&rt, "fleet0") ||
           out.reload_pool_index == SparkFleetFindPool(&rt, "fleet1"));
    assert(out.reload_pool_index != SparkFleetFindPool(&rt, "pod_excl_a"));

    rt.breaker_watts_est = 118500u;
    assert(SparkFleetSelectSlice(&rt, &req, &out) == SPARK_STATUS_BUSY);
    assert(out.reject_code == SPARK_FR_REJECT_BREAKER_LIMIT);
    assert(out.reload_pool_index == -1);
    rt.breaker_watts_est = SPARK_FR_DEFAULT_BASE_WATTS;

    fr_copy_str(rt.slices[0].slice_id, 64u, "lenovo9:r0");
    fr_copy_str(rt.slices[0].pool_id, 32u, "lenovo9");
    fr_copy_str(rt.slices[0].model_id, 64u, "deepseek-v4.1-flash");
    rt.slices[0].active = 1u;
    rt.slices[0].healthy = 1u;
    rt.slices[0].exclude_heavy_prefill = 1u;
    rt.slices[0].gt48k_native_ready = 0u;

    fr_copy_str(rt.slices[1].slice_id, 64u, "fleet1:tp4:0");
    fr_copy_str(rt.slices[1].pool_id, 32u, "fleet1");
    fr_copy_str(rt.slices[1].model_id, 64u, "deepseek-v4.1-flash");
    rt.slices[1].active = 1u;
    rt.slices[1].healthy = 1u;
    rt.slices[1].gt48k_native_ready = 1u;
    rt.slice_count = 2u;

    fr_copy_str(req.model_name, sizeof(req.model_name), "deepseek-v4.1-flash-1214");
    req.prompt_tokens = 130212u;
    req.prefix_hash = 0u;
    assert(SparkFleetSelectSlice(&rt, &req, &out) == SPARK_STATUS_OK);
    assert(out.is_gt48k == 1u);
    assert(out.slice_index == 1);
    assert(rt.gt48k_slow_fallbacks == 0u);

    rt.slices[1].gt48k_native_ready = 0u;
    assert(SparkFleetSelectSlice(&rt, &req, &out) == SPARK_STATUS_UNSUPPORTED);
    assert(out.reject_code == SPARK_FR_REJECT_GT48K_UNQUALIFIED);
    assert(rt.gt48k_slow_fallbacks == 0u);

    SparkFleetRouterDestroy(&rt);
}

static void test_http_proxy_failover_and_gt48k_stream(void)
{
    SparkFleetRouter rt;
    MockUpstream up;
    MockUpstream closed_up;
    struct sockaddr_in raddr;
    socklen_t rlen = (socklen_t)sizeof(raddr);
    uint32_t rport;
    pthread_t th;
    int32_t cfd;
    char *big_req;
    size_t body_len, total_req, sent = 0u, got = 0u;
    char rbuf[4096];

    mock_upstream_start(&up);
    mock_upstream_start(&closed_up);
    close(closed_up.listen_fd);
    assert(SparkFleetRouterInit(&rt) == SPARK_STATUS_OK);
    rt.listen_fd = SparkNetCreateListenSocket("127.0.0.1", 0u);
    assert(rt.listen_fd >= 0);
    assert(SparkNetSetNonblocking(rt.listen_fd) == 0);
    assert(getsockname(rt.listen_fd, (struct sockaddr *)&raddr, &rlen) == 0);
    rport = (uint32_t)ntohs(raddr.sin_port);
    fr_copy_str(rt.admin_token, sizeof(rt.admin_token), "secret-admin-token-1234");

    fr_copy_str(rt.pools[0].id, 32u, "fleet1");
    rt.pool_count = 1u;
    fr_copy_str(rt.models[0].id, 64u, "deepseek-v4.1-flash");
    fr_copy_str(rt.models[0].upstream_model, 64u, "deepseek-v4.1-flash");
    rt.models[0].context_window = 262144u;
    rt.models[0].global_kv_enabled = 1u;
    rt.models[0].kv_policy = SPARK_FLEET_KV_GLOBAL_COMPACT;
    rt.model_count = 1u;

    fr_copy_str(rt.slices[0].slice_id, 64u, "dead-slice");
    fr_copy_str(rt.slices[0].pool_id, 32u, "fleet1");
    fr_copy_str(rt.slices[0].model_id, 64u, "deepseek-v4.1-flash");
    fr_copy_str(rt.slices[0].upstream_host, 64u, "127.0.0.1");
    rt.slices[0].upstream_port = closed_up.port;
    rt.slices[0].active = 1u;
    rt.slices[0].healthy = 1u;
    rt.slices[0].gt48k_native_ready = 1u;

    fr_copy_str(rt.slices[1].slice_id, 64u, "live-slice");
    fr_copy_str(rt.slices[1].pool_id, 32u, "fleet1");
    fr_copy_str(rt.slices[1].model_id, 64u, "deepseek-v4.1-flash");
    fr_copy_str(rt.slices[1].upstream_host, 64u, "127.0.0.1");
    rt.slices[1].upstream_port = up.port;
    rt.slices[1].active = 1u;
    rt.slices[1].healthy = 1u;
    rt.slices[1].inflight = 2u;
    rt.slices[1].gt48k_native_ready = 1u;
    rt.slice_count = 2u;

    assert(pthread_create(&th, 0, mock_upstream_thread, &up) == 0);

    cfd = socket(AF_INET, SOCK_STREAM, 0);
    assert(cfd >= 0);
    assert(SparkNetSetNonblocking(cfd) == 0);
    raddr.sin_port = htons((uint16_t)rport);
    (void)connect(cfd, (struct sockaddr *)&raddr, sizeof(raddr));

    big_req = calloc(300000u, 1u);
    assert(big_req != 0);
    {
        char *body = big_req + 512u;
        int32_t pfx = snprintf(body, 256u,
            "{\"model\":\"deepseek-v4.1-flash\",\"prompt_tokens\":65536,\"prompt\":\"");
        memset(body + pfx, 'A', 220000u);
        memcpy(body + pfx + 220000u, "\"}", 3u);
        body_len = (size_t)pfx + 220002u;
        int32_t hlen = snprintf(big_req, 512u,
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: %zu\r\n\r\n", body_len);
        memmove(big_req + hlen, body, body_len);
        total_req = (size_t)hlen + body_len;
    }

    for (uint32_t tick = 0u; tick < 5000u; ++tick) {
        if (sent < total_req) {
            ssize_t w = send(cfd, big_req + sent, total_req - sent, MSG_NOSIGNAL);
            if (w > 0)
                sent += (size_t)w;
        }
        (void)SparkFleetRouterStep(&rt, 2);
        {
            ssize_t r = recv(cfd, rbuf + got, sizeof(rbuf) - 1u - got, 0);
            if (r > 0)
                got += (size_t)r;
            else if (r == 0 && got > 0u)
                break;
            else if (sent < total_req) {
                struct pollfd wfd = {cfd, POLLOUT, 0};
                (void)poll(&wfd, 1, 1);
            }
        }
    }
    rbuf[got] = '\0';
    assert(strstr(rbuf, "200 OK") != 0);
    assert(strstr(rbuf, "\"cmpl-1\"") != 0);
    assert(rt.gt48k_requests_routed == 1u);
    assert(rt.gt48k_slow_fallbacks == 0u);
    assert(rt.slices[0].healthy == 0u);

    pthread_join(th, 0);
    assert(up.requests_handled == 1u);
    assert(up.last_req_bytes == total_req);

    free(big_req);
    close(cfd);
    close(up.listen_fd);
    SparkFleetRouterDestroy(&rt);
}

int main(void)
{
    test_kv_classification_and_soft_affinity();
    test_http_proxy_failover_and_gt48k_stream();
    printf("test_fleet_router: ALL PASS\n");
    return 0;
}
