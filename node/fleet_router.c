#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "node/fleet_router_http.h"

SparkStatus SparkFleetRouterInit(SparkFleetRouter *rt)
{
    static const SparkArenaClassDescriptor kClasses[2] = {
        {SPARK_FR_SMALL_SLAB_BYTES, SPARK_FR_MAX_CONNS},
        {SPARK_FR_JUMBO_SLAB_BYTES, 8u}
    };
    if (!rt)
        return SPARK_STATUS_INVALID_ARGUMENT;
    memset(rt, 0, sizeof(*rt));
    fr_copy_str(rt->fleet_name, sizeof(rt->fleet_name), "all");
    rt->listen_fd = -1;
    rt->bind_port = SPARK_FR_DEFAULT_PORT;
    rt->tp16_max_inflight = 7u;
    rt->breaker_limit_watts = SPARK_FR_DEFAULT_BREAKER_WATTS;
    rt->breaker_watts_est = SPARK_FR_DEFAULT_BASE_WATTS;
    for (uint32_t i = 0u; i < SPARK_FR_MAX_CONNS; ++i) {
        rt->conns[i].client_fd = -1;
        rt->conns[i].upstream_fd = -1;
        rt->conns[i].model_index = -1;
        rt->conns[i].slice_index = -1;
    }
    if (SparkArenaInitialize(&rt->arena, kClasses, 2u) != 0)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    rt->config_buf = calloc(SPARK_FR_CONFIG_MAX_BYTES, 1u);
    rt->json_tokens = calloc(SPARK_FR_JSON_MAX_TOKENS, sizeof(SparkJsonToken));
    if (!rt->config_buf || !rt->json_tokens) {
        SparkFleetRouterDestroy(rt);
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    return SPARK_STATUS_OK;
}

void SparkFleetRouterDestroy(SparkFleetRouter *rt)
{
    if (!rt)
        return;
    for (uint32_t i = 0u; i < SPARK_FR_MAX_CONNS; ++i)
        fr_conn_reset(rt, &rt->conns[i]);
    if (rt->listen_fd >= 0)
        close(rt->listen_fd);
    SparkArenaDestroy(&rt->arena);
    free(rt->config_buf);
    free(rt->json_tokens);
    memset(rt, 0, sizeof(*rt));
    rt->listen_fd = -1;
}

#ifndef SPARKPIPE_FLEET_ROUTER_LIBRARY_ONLY
static volatile sig_atomic_t g_fr_stop = 0;

static void fr_on_signal(int32_t sig)
{
    (void)sig;
    g_fr_stop = 1;
}

typedef struct FrCliArgs {
    const char *config_path;
    const char *catalog_path;
    const char *lease_path;
    const char *token_path;
    const char *host;
    uint32_t port;
    uint32_t check_only;
} FrCliArgs;

static int32_t fr_parse_pair_opt(const char *flag, const char *val, FrCliArgs *out)
{
    if (strcmp(flag, "--config") == 0) {
        out->config_path = val;
        return 1;
    }
    if (strcmp(flag, "--models-catalog") == 0) {
        out->catalog_path = val;
        return 1;
    }
    if (strcmp(flag, "--lease-state-file") == 0) {
        out->lease_path = val;
        return 1;
    }
    if (strcmp(flag, "--admin-token-file") == 0) {
        out->token_path = val;
        return 1;
    }
    if (strcmp(flag, "--host") == 0) {
        out->host = val;
        return 1;
    }
    if (strcmp(flag, "--port") == 0)
        return SparkNetParseU32(val, &out->port) == 0 ? 1 : 0;
    return 0;
}

static int32_t fr_parse_cli(int32_t argc, char **argv, FrCliArgs *out)
{
    memset(out, 0, sizeof(*out));
    out->host = "127.0.0.1";
    out->port = SPARK_FR_DEFAULT_PORT;
    for (int32_t i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--check-config") == 0) {
            out->check_only = 1u;
            continue;
        }
        if (i + 1 >= argc || !fr_parse_pair_opt(argv[i], argv[i + 1], out))
            return 0;
        ++i;
    }
    return out->config_path != 0 ? 1 : 0;
}

static void fr_load_token_file(SparkFleetRouter *rt, const char *path)
{
    size_t len = 0u;
    if (!path || !fr_read_file_buf(path, rt->admin_token, sizeof(rt->admin_token), &len))
        return;
    while (len > 0u && (rt->admin_token[len - 1u] == '\n' || rt->admin_token[len - 1u] == '\r')) {
        rt->admin_token[len - 1u] = '\0';
        len -= 1u;
    }
}

int main(int argc, char **argv)
{
    FrCliArgs args;
    SparkFleetRouter rt;
    int32_t lfd;
    if (!fr_parse_cli((int32_t)argc, argv, &args)) {
        fprintf(stderr, "usage: sparkpipe_fleet_router --config <json> [--host <ip>] [--port <u32>]\n");
        return 2;
    }
    if (SparkFleetRouterInit(&rt) != SPARK_STATUS_OK)
        return 1;
    if (SparkFleetLoadConfigFile(&rt, args.config_path) != SPARK_STATUS_OK) {
        SparkFleetRouterDestroy(&rt);
        return 1;
    }
    if (args.catalog_path && SparkFleetLoadCatalogFile(&rt, args.catalog_path) != SPARK_STATUS_OK) {
        SparkFleetRouterDestroy(&rt);
        return 1;
    }
    if (args.lease_path && SparkFleetLoadLeasesFile(&rt, args.lease_path) != SPARK_STATUS_OK) {
        SparkFleetRouterDestroy(&rt);
        return 1;
    }
    fr_load_token_file(&rt, args.token_path);
    if (args.check_only) {
        printf("{\"ok\":true,\"models\":%u,\"pools\":%u,\"slices\":%u}\n",
            rt.model_count, rt.pool_count, rt.slice_count);
        SparkFleetRouterDestroy(&rt);
        return 0;
    }
    lfd = SparkNetCreateListenSocket(args.host, args.port);
    if (lfd < 0 || SparkNetSetNonblocking(lfd) != 0) {
        if (lfd >= 0)
            close(lfd);
        SparkFleetRouterDestroy(&rt);
        return 1;
    }
    rt.listen_fd = lfd;
    rt.bind_port = args.port;
    signal(SIGINT, fr_on_signal);
    signal(SIGTERM, fr_on_signal);
    while (!g_fr_stop)
        (void)SparkFleetRouterStep(&rt, 250);
    SparkFleetRouterDestroy(&rt);
    return 0;
}
#endif
