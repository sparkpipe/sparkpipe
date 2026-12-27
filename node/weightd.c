#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_kv_snapshot.h"
#include "sparkpipe/spark_status.h"
#include "sparkpipe/spark_weightd.h"

#define SPARK_WEIGHTD_LATCH_PORT_DEFAULT 61900u

SparkStatus SparkWeightdMeshInit(
    uint32_t rank,
    const char *interface_name,
    uint32_t sgid_index,
    const char *mesh_dir,
    uint32_t rank_mask,
    const char *pair_interface_name,
    uint32_t pair_sgid_index,
    uint32_t traffic_class);
uint32_t SparkWeightdMeshReady(void);
void SparkWeightdMeshDoorbellLoop(int32_t doorbell_cpu);
void SparkWeightdMeshUseSecondRail(void);

typedef struct WdMeshLaunch {
    uint32_t rank;
    uint32_t rank_mask;
    const char *interface_name;
    uint32_t sgid_index;
    const char *mesh_dir;
    const char *pair_interface_name;
    uint32_t pair_sgid_index;
    uint32_t pair_fields;
    uint32_t second_rail;
    uint32_t traffic_class;
    uint32_t traffic_class_set;
    int32_t doorbell_cpu;
} WdMeshLaunch;

typedef struct WdCliOpts {
    const char *socket_path;
    uint64_t device_bytes_max;
    uint64_t kv_reserve_bytes;
    uint64_t load_pace_bps;
    uint64_t kv_shared_bytes;
    uint32_t mesh_fields;
    int32_t ceiling_set;
    int32_t socket_set;
    const char *latch_flag;
    const char *doorbell_cpu_flag;
} WdCliOpts;

static WdMeshLaunch wd_mesh;
static volatile sig_atomic_t wd_stop;
static char wd_kv_root[SPARK_KV_SNAPSHOT_PATH_BYTES];
static SparkKvLedger wd_kv_ledger;
static pthread_t wd_mesh_thread;
static uint32_t wd_mesh_started;
static int32_t wd_latch_fd = -1;

static void *wd_mesh_thread_fn(void *arg)
{
    (void)arg;
    SparkWeightdMeshDoorbellLoop(wd_mesh.doorbell_cpu);
    return 0;
}

static void wd_signal(int32_t sig)
{
    (void)sig;
    wd_stop = 1;
}

static void wd_kv_purge_once(void)
{
    SparkKvSnapshotPurgeResult res;
    SparkKvLedgerUsage usage;
    SparkStatus status = SparkKvSnapshotPurgeTree(&wd_kv_ledger, wd_kv_root, &res);
    memset(&usage, 0, sizeof(usage));
    (void)SparkKvLedgerSample(&wd_kv_ledger, &usage);
    if (status == SPARK_STATUS_OK && res.deleted_files == 0u &&
        res.failed_unlinks == 0u && res.uncounted_stores == 0u) {
        return;
    }
    fprintf(stderr,
        "weightd kv purge root=%s status=%s stores=%" PRIu32 " busy=%" PRIu32 " uncounted=%" PRIu32 " "
        "deleted_temporaries=%" PRIu64 " deleted_bytes=%" PRIu64 " failed_unlinks=%" PRIu32 " "
        "node_used=%" PRIu64 " of %" PRIu64 "\n",
        wd_kv_root, SparkStatusToString(status), res.stores, res.busy_stores,
        res.uncounted_stores, (uint64_t)res.deleted_files,
        (uint64_t)res.deleted_bytes, res.failed_unlinks,
        (uint64_t)usage.used_bytes, (uint64_t)usage.quota_bytes);
}

static void *wd_kv_purge_thread(void *arg)
{
    uint32_t waited = SPARK_KV_PURGE_SECONDS;
    (void)arg;
    while (__atomic_load_n(&wd_stop, __ATOMIC_SEQ_CST) == 0) {
        if (waited >= SPARK_KV_PURGE_SECONDS) {
            wd_kv_purge_once();
            waited = 0u;
        }
        sleep(1);
        waited++;
    }
    return 0;
}

static SparkStatus wd_kv_purge_start(void)
{
    static pthread_t purge_thread;
    char ledger_path[SPARK_KV_LEDGER_DIRECTORY_BYTES];
    SparkStatus status = SparkKvNodeRoot(wd_kv_root, sizeof(wd_kv_root));
    if (status != SPARK_STATUS_OK) {
        fprintf(stderr,
            "weightd kv purge: no node KV root (status=%s): %s must be an existing "
            "folder, and without it uid %" PRIu32 " needs a home directory; startup failed\n",
            SparkStatusToString(status), SPARK_KV_NODE_ROOT_VARIABLE,
            (uint32_t)geteuid());
        SPARK_RETURN(status);
    }
    status = SparkKvLedgerDefaultPath(ledger_path, sizeof(ledger_path));
    if (status == SPARK_STATUS_OK) {
        status = SparkKvLedgerOpen(&wd_kv_ledger, ledger_path, SPARK_KV_NODE_QUOTA_BYTES);
    }
    if (status != SPARK_STATUS_OK) {
        fprintf(stderr,
            "weightd kv purge: the node KV ledger does not open (status=%s); "
            "startup failed\n", SparkStatusToString(status));
        SPARK_RETURN(status);
    }
    fprintf(stderr,
        "weightd kv ledger %s: node quota %" PRIu64 " bytes for the node's own KV on disk, "
        "shared by every lane\n", ledger_path, (uint64_t)SPARK_KV_NODE_QUOTA_BYTES);
    if (pthread_create(&purge_thread, 0, wd_kv_purge_thread, 0) != 0) {
        fprintf(stderr, "weightd kv purge: thread create failed; startup failed\n");
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    fprintf(stderr,
        "weightd kv purge: every %" PRIu32 " s under %s, leftover temporaries are deleted "
        "and closed stores are counted; no cache file is deleted for its age\n",
        (uint32_t)SPARK_KV_PURGE_SECONDS, wd_kv_root);
    return SPARK_STATUS_OK;
}

static void wd_stop_mesh(void)
{
    SparkWeightdMeshStop();
    if (wd_mesh_started != 0u) {
        (void)pthread_join(wd_mesh_thread, 0);
        wd_mesh_started = 0u;
    }
}

static SparkStatus wd_start_threads(int32_t mesh_enabled)
{
    if (mesh_enabled != 0) {
        pthread_t empty;
        memset(&empty, 0, sizeof(empty));
        memset(&wd_mesh_thread, 0, sizeof(wd_mesh_thread));
        if (pthread_create(&wd_mesh_thread, 0, wd_mesh_thread_fn, 0) != 0) {
            fprintf(stderr, "weightd-mesh: thread create failed; startup failed\n");
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
        if (memcmp(&wd_mesh_thread, &empty, sizeof(empty)) != 0) {
            wd_mesh_started = 1u;
        }
    }
    return wd_kv_purge_start();
}

static void wd_usage(const char *prog)
{
    fprintf(stderr,
        "usage: %s --socket <path> [--device-bytes-max <bytes>]\n"
        "  --socket <path>           unix listen path (SPARK_WEIGHTD_SOCKET)\n"
        "  --device-bytes-max <n>    arena ceiling bytes (default %" PRIu64 ")\n"
        "  --mesh-rank <n>           mesh rank 0..%" PRIu32 "\n"
        "  --mesh-rank-mask <mask>   participant rank mask\n"
        "  --mesh-interface <name>   verbs device name\n"
        "  --mesh-sgid-index <n>     source GID index 0..255\n"
        "  --mesh-pair-interface <n> --mesh-pair-sgid-index <n>\n"
        "  --mesh-second-rail        use pair port as second switched rail\n"
        "  --mesh-traffic-class <n>  RoCE traffic class 0..255\n"
        "  --mesh-dir <path>         record exchange dir (SPARK_WEIGHTD_MESH_DIR)\n"
        "  --load-pace-bytes-per-second <n>\n"
        "  --kv-shared-window-bytes <n>\n"
        "  --kv-reserve-bytes <n>\n"
        "  --latch-port <n>          loopback port (default 61900)\n"
        "  --mesh-doorbell-cpu <n>   doorbell thread CPU\n",
        prog, (uint64_t)SPARK_WEIGHTD_DEVICE_BYTES_MAX_DEFAULT,
        (uint32_t)SPARK_WEIGHTD_MESH_RANKS - 1u);
}

static int32_t wd_latch_bind(uint16_t port)
{
    struct sockaddr_in addr;
    int32_t fd = (int32_t)socket(AF_INET, SOCK_STREAM, 0);
    int32_t on = 1;
    if (fd < 0) {
        return -1;
    }
    (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);
    if (bind(fd, (const struct sockaddr *)&addr, sizeof(addr)) != 0 ||
        listen(fd,64) != 0) {
        (void)close(fd);
        return -1;
    }
    return fd;
}

static int32_t wd_parse_u64(const char *text, uint64_t *out)
{
    char *end = 0;
    uint64_t parsed;
    if (text == 0 || text[0] < '0' || text[0] > '9') {
        return 0;
    }
    errno = 0;
    parsed = strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0') {
        return 0;
    }
    *out = parsed;
    return 1;
}

static int32_t wd_latch_acquire(uint16_t port)
{
    if (port == 0u) {
        fprintf(stderr, "weightd latch: port must be nonzero\n");
        return -1;
    }
    wd_latch_fd = wd_latch_bind(port);
    if (wd_latch_fd < 0) {
        fprintf(stderr, "weightd latch: cannot own port %" PRIu32 ": %s; existing owner untouched\n",
            (uint32_t)port, strerror(errno));
        return -1;
    }
    fprintf(stderr, "weightd latch: acquired port %" PRIu32 "\n", (uint32_t)port);
    return 1;
}

static SparkStatus wd_latch(const char *flag_value)
{
    uint16_t port = SPARK_WEIGHTD_LATCH_PORT_DEFAULT;
    const char *text = flag_value != 0 ? flag_value : getenv("SPARK_WEIGHTD_LATCH_PORT");
    if (text != 0) {
        uint64_t val = 0ull;
        if (wd_parse_u64(text, &val) == 0 || val == 0ull || val > UINT16_MAX) {
            fprintf(stderr, "weightd: invalid latch port '%s'\n", text);
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
        port = (uint16_t)val;
    }
    if (wd_latch_acquire(port) < 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    return SPARK_STATUS_OK;
}

static int32_t wd_parse_byte(
    const char *prog,
    const char *flag,
    const char *text,
    uint32_t *out)
{
    uint64_t parsed = 0ull;
    if (wd_parse_u64(text, &parsed) == 0 || parsed > 255ull) {
        fprintf(stderr, "weightd: bad %s '%s' (need 0..255)\n", flag, text);
        wd_usage(prog);
        return 0;
    }
    *out = (uint32_t)parsed;
    return 1;
}

static int32_t wd_kv_count(const char *text, const char *name, uint64_t *out)
{
    if (text == 0 || text[0] == '\0') {
        return 0;
    }
    if (wd_parse_u64(text, out) == 0) {
        fprintf(stderr, "weightd: bad %s '%s'\n", name, text);
        return 2;
    }
    return 0;
}

static int32_t wd_kv_settings(int32_t argc, char **argv, WdCliOpts *opts)
{
    int32_t i;
    if (wd_kv_count(getenv("SPARK_WEIGHTD_KV_RESERVE_BYTES"),
            "SPARK_WEIGHTD_KV_RESERVE_BYTES", &opts->kv_reserve_bytes) != 0 ||
        wd_kv_count(getenv("SPARK_WEIGHTD_LOAD_PACE_BYTES_PER_SECOND"),
            "SPARK_WEIGHTD_LOAD_PACE_BYTES_PER_SECOND", &opts->load_pace_bps) != 0 ||
        wd_kv_count(getenv("SPARK_WEIGHTD_KV_SHARED_WINDOW_BYTES"),
            "SPARK_WEIGHTD_KV_SHARED_WINDOW_BYTES", &opts->kv_shared_bytes) != 0) {
        return 2;
    }
    for (i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--load-pace-bytes-per-second") == 0 &&
            wd_kv_count(argv[i + 1], argv[i], &opts->load_pace_bps) != 0) {
            return 2;
        }
        if (strcmp(argv[i], "--kv-reserve-bytes") == 0 &&
            wd_kv_count(argv[i + 1], argv[i], &opts->kv_reserve_bytes) != 0) {
            return 2;
        }
        if (strcmp(argv[i], "--kv-shared-window-bytes") == 0 &&
            wd_kv_count(argv[i + 1], argv[i], &opts->kv_shared_bytes) != 0) {
            return 2;
        }
    }
    return 0;
}

static int32_t wd_doorbell_cpu(const char *flag_value)
{
    const char *text = flag_value != 0 ? flag_value : getenv("SPARK_WEIGHTD_MESH_DOORBELL_CPU");
    int64_t cpus;
    uint64_t parsed = 0ull;
    wd_mesh.doorbell_cpu = -1;
    if (text == 0) {
        return 0;
    }
    cpus = (int64_t)sysconf(_SC_NPROCESSORS_CONF);
    if (wd_parse_u64(text, &parsed) == 0 || cpus <= 0 || parsed >= (uint64_t)cpus) {
        fprintf(stderr, "weightd: bad mesh doorbell cpu '%s' (SPARK_WEIGHTD_MESH_DOORBELL_CPU, 0..%" PRId64 ")\n",
            text, cpus - 1);
        return 2;
    }
    wd_mesh.doorbell_cpu = (int32_t)parsed;
    return 0;
}

static int32_t wd_fallbacks(WdCliOpts *opts)
{
    const char *env_sock = getenv("SPARK_WEIGHTD_SOCKET");
    const char *env_ceil = getenv("SPARK_WEIGHTD_DEVICE_BYTES_MAX");
    const char *env_mdir = getenv("SPARK_WEIGHTD_MESH_DIR");
    if (wd_doorbell_cpu(opts->doorbell_cpu_flag) != 0) {
        return 2;
    }
    if (wd_mesh.mesh_dir == 0 && env_mdir != 0 && env_mdir[0] != '\0') {
        wd_mesh.mesh_dir = env_mdir;
    }
    if (opts->socket_set == 0 && env_sock != 0 && env_sock[0] != '\0') {
        opts->socket_path = env_sock;
    }
    if (env_ceil != 0 && env_ceil[0] != '\0') {
        uint64_t parsed = 0ull;
        if (wd_parse_u64(env_ceil, &parsed) == 0 || parsed == 0ull) {
            fprintf(stderr, "weightd: bad SPARK_WEIGHTD_DEVICE_BYTES_MAX '%s'\n", env_ceil);
            return 2;
        }
        if (opts->ceiling_set == 0) {
            opts->device_bytes_max = parsed;
        }
    }
    return 0;
}

static int32_t wd_parse_rank_mask(const char *val, uint32_t *mesh_fields)
{
    char *end = 0;
    uint64_t v;
    errno = 0;
    v = strtoull(val, &end, 0);
    if (errno != 0 || end == val || *end != '\0') {
        fprintf(stderr, "weightd: bad --mesh-rank-mask '%s'\n", val);
        return 2;
    }
    if (v >= (1ull << SPARK_WEIGHTD_MESH_RANKS) || __builtin_popcount((uint32_t)v) < 2) {
        fprintf(stderr, "weightd: bad --mesh-rank-mask '%s'\n", val);
        return 2;
    }
    wd_mesh.rank_mask = (uint32_t)v;
    *mesh_fields |= 8u;
    return 0;
}

static int32_t wd_parse_mesh_arg(
    const char *prog,
    const char *flag,
    const char *val,
    uint32_t *mesh_fields)
{
    if (strcmp(flag, "--mesh-rank") == 0) {
        uint64_t v = 0ull;
        if (wd_parse_u64(val, &v) == 0 || v >= SPARK_WEIGHTD_MESH_RANKS) {
            fprintf(stderr, "weightd: bad --mesh-rank '%s'\n", val);
            wd_usage(prog);
            return 2;
        }
        wd_mesh.rank = (uint32_t)v;
        *mesh_fields |= 1u;
        return 0;
    }
    if (strcmp(flag, "--mesh-rank-mask") == 0) {
        return wd_parse_rank_mask(val, mesh_fields);
    }
    if (strcmp(flag, "--mesh-interface") == 0) {
        if (val[0] == '\0') {
            fprintf(stderr, "weightd: bad --mesh-interface ''\n");
            wd_usage(prog);
            return 2;
        }
        wd_mesh.interface_name = val;
        *mesh_fields |= 2u;
        return 0;
    }
    if (strcmp(flag, "--mesh-sgid-index") == 0) {
        if (wd_parse_byte(prog, flag, val, &wd_mesh.sgid_index) == 0) {
            return 2;
        }
        *mesh_fields |= 4u;
        return 0;
    }
    return -1;
}

static int32_t wd_parse_extra_mesh(
    const char *prog,
    const char *flag,
    const char *val)
{
    if (strcmp(flag, "--mesh-pair-interface") == 0 && val[0] != '\0') {
        wd_mesh.pair_interface_name = val;
        wd_mesh.pair_fields |= 1u;
        return 0;
    }
    if (strcmp(flag, "--mesh-pair-sgid-index") == 0) {
        if (wd_parse_byte(prog, flag, val, &wd_mesh.pair_sgid_index) == 0) {
            return 2;
        }
        wd_mesh.pair_fields |= 2u;
        return 0;
    }
    if (strcmp(flag, "--mesh-traffic-class") == 0) {
        if (wd_parse_byte(prog, flag, val, &wd_mesh.traffic_class) == 0) {
            return 2;
        }
        wd_mesh.traffic_class_set = 1u;
        return 0;
    }
    if (strcmp(flag, "--mesh-dir") == 0) {
        if (val[0] == '\0') {
            fprintf(stderr, "weightd: bad --mesh-dir ''\n");
            wd_usage(prog);
            return 2;
        }
        wd_mesh.mesh_dir = val;
        return 0;
    }
    return -1;
}

static int32_t wd_parse_pair_arg(
    const char *prog,
    const char *flag,
    const char *val,
    WdCliOpts *opts)
{
    int32_t rc;
    if (strcmp(flag, "--socket") == 0) {
        opts->socket_path = val;
        opts->socket_set = 1;
        return 0;
    }
    if (strcmp(flag, "--device-bytes-max") == 0) {
        if (wd_parse_u64(val, &opts->device_bytes_max) == 0 || opts->device_bytes_max == 0ull) {
            fprintf(stderr, "weightd: bad --device-bytes-max '%s'\n", val);
            wd_usage(prog);
            return 2;
        }
        opts->ceiling_set = 1;
        return 0;
    }
    if (strcmp(flag, "--kv-reserve-bytes") == 0 ||
        strcmp(flag, "--load-pace-bytes-per-second") == 0 ||
        strcmp(flag, "--kv-shared-window-bytes") == 0) {
        return 0;
    }
    if (strcmp(flag, "--latch-port") == 0) {
        opts->latch_flag = val;
        return 0;
    }
    if (strcmp(flag, "--mesh-doorbell-cpu") == 0) {
        opts->doorbell_cpu_flag = val;
        return 0;
    }
    rc = wd_parse_mesh_arg(prog, flag, val, &opts->mesh_fields);
    if (rc >= 0) {
        return rc;
    }
    return wd_parse_extra_mesh(prog, flag, val);
}

static int32_t wd_parse_cli(int32_t argc, char **argv, WdCliOpts *opts)
{
    int32_t i;
    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0) {
            wd_usage(argv[0]);
            return -1;
        }
        if (strcmp(argv[i], "--mesh-second-rail") == 0) {
            wd_mesh.second_rail = 1u;
            continue;
        }
        if (i + 1 < argc) {
            int32_t rc = wd_parse_pair_arg(argv[0], argv[i], argv[i + 1], opts);
            if (rc == 0) {
                i++;
                continue;
            }
            if (rc > 0) {
                return rc;
            }
        }
        fprintf(stderr, "weightd: unknown argument '%s'\n", argv[i]);
        wd_usage(argv[0]);
        return 2;
    }
    return 0;
}

static int32_t wd_validate_mesh_flags(const char *prog, const WdCliOpts *opts)
{
    const char *problem = 0;
    if (wd_mesh.pair_fields != 0u &&
        (wd_mesh.pair_fields != 3u || opts->mesh_fields != 15u)) {
        problem = "--mesh-pair-* flags go together and need the mesh flags";
    } else if (wd_mesh.second_rail != 0u && wd_mesh.pair_fields != 3u) {
        problem = "--mesh-second-rail needs --mesh-pair-interface and --mesh-pair-sgid-index";
    } else if (wd_mesh.traffic_class_set != 0u && opts->mesh_fields != 15u) {
        problem = "--mesh-traffic-class needs the mesh flags";
    }
    if (problem != 0) {
        fprintf(stderr, "weightd: %s\n", problem);
        wd_usage(prog);
        return 2;
    }
    if (wd_mesh.second_rail != 0u) {
        SparkWeightdMeshUseSecondRail();
    }
    return 0;
}

static int32_t wd_validate_opts(const char *prog, int32_t argc, char **argv, WdCliOpts *opts)
{
    if (opts->mesh_fields != 0u && (opts->mesh_fields != 15u ||
        (wd_mesh.rank_mask & (1u << wd_mesh.rank)) == 0u)) {
        fprintf(stderr, "weightd: mesh identity incomplete or rank outside group\n");
        return 2;
    }
    if (wd_fallbacks(opts) != 0 || wd_kv_settings(argc, argv, opts) != 0) {
        return 2;
    }
    if (opts->kv_shared_bytes > opts->kv_reserve_bytes) {
        fprintf(stderr, "weightd: kv shared window exceeds kv reserve\n");
        return 2;
    }
    if (opts->kv_reserve_bytes >= opts->device_bytes_max) {
        fprintf(stderr, "weightd: kv reserve leaves no arena room\n");
        return 2;
    }
    return wd_validate_mesh_flags(prog, opts);
}

static int32_t wd_run_server(const WdCliOpts *opts)
{
    SparkWeightdServerConfig cfg;
    SparkWeightdServer *server = 0;
    SparkStatus status;
    uint32_t arena_count;
    uint64_t resident_bytes;
    memset(&cfg, 0, sizeof(cfg));
    cfg.socket_path = opts->socket_path;
    cfg.device_bytes_max = opts->device_bytes_max;
    cfg.kv_reserve_bytes = opts->kv_reserve_bytes;
    cfg.load_pace_bytes_per_second = opts->load_pace_bps;
    cfg.kv_shared_window_bytes = opts->kv_shared_bytes;
    status = SparkWeightdServerCreateUnbound(&cfg, &server);
    if (status != SPARK_STATUS_OK) {
        fprintf(stderr, "weightd create=%s socket=%s\n",
            SparkStatusToString(status), opts->socket_path);
        return 1;
    }
    if (opts->mesh_fields == 15u) {
        status = SparkWeightdMeshInit(wd_mesh.rank, wd_mesh.interface_name,
            wd_mesh.sgid_index, wd_mesh.mesh_dir, wd_mesh.rank_mask,
            wd_mesh.pair_interface_name, wd_mesh.pair_sgid_index, wd_mesh.traffic_class);
        if (status != SPARK_STATUS_BUSY && status != SPARK_STATUS_OK) {
            fprintf(stderr, "weightd-mesh init=%s; startup failed\n",
                SparkStatusToString(status));
            SparkWeightdServerDestroy(server);
            return 1;
        }
    } else {
        fprintf(stderr, "weightd-mesh: identity not stated; mesh disabled\n");
    }
    status = SparkWeightdServerListen(server);
    if (status != SPARK_STATUS_OK || wd_start_threads(opts->mesh_fields == 15u) != SPARK_STATUS_OK) {
        fprintf(stderr, "weightd startup failed status=%s socket=%s\n",
            SparkStatusToString(status), opts->socket_path);
        wd_stop_mesh();
        SparkWeightdServerDestroy(server);
        return 1;
    }
    printf("spark_weightd ready unix=%s ceiling=%" PRIu64 " kv_reserve=%" PRIu64 " "
        "arena_ceiling=%" PRIu64 " load_pace_per_second=%" PRIu64 " kv_shared_window=%" PRIu64 "\n",
        opts->socket_path, opts->device_bytes_max, opts->kv_reserve_bytes,
        opts->device_bytes_max - opts->kv_reserve_bytes,
        opts->load_pace_bps, opts->kv_shared_bytes);
    fflush(stdout);
    status = SparkWeightdServerRun(server, &wd_stop);
    wd_stop_mesh();
    arena_count = SparkWeightdServerArenaCount(server);
    resident_bytes = SparkWeightdServerResidentBytes(server);
    SparkWeightdServerDestroy(server);
    if (status != SPARK_STATUS_OK) {
        fprintf(stderr, "weightd run=%s\n", SparkStatusToString(status));
        return 1;
    }
    fprintf(stderr, "spark_weightd stopped arenas=%" PRIu32 " bytes=%" PRIu64 "\n",
        arena_count, resident_bytes);
    return 0;
}

int main(int argument_count, char **arguments)
{
    WdCliOpts opts;
    SparkStatus status;
    int32_t rc;
    memset(&opts, 0, sizeof(opts));
    opts.socket_path = "/tmp/spark_weightd.sock";
    opts.device_bytes_max = SPARK_WEIGHTD_DEVICE_BYTES_MAX_DEFAULT;
    rc = wd_parse_cli((int32_t)argument_count, arguments, &opts);
    if (rc != 0) {
        return rc < 0 ? 0 : rc;
    }
    rc = wd_validate_opts(arguments[0], (int32_t)argument_count, arguments, &opts);
    if (rc != 0) {
        return rc;
    }
    signal(SIGINT, wd_signal);
    signal(SIGTERM, wd_signal);
    status = wd_latch(opts.latch_flag);
    if (status != SPARK_STATUS_OK) {
        return status == SPARK_STATUS_INVALID_ARGUMENT ? 2 : 1;
    }
    return wd_run_server(&opts);
}

#define spark_weightd_latch_fd wd_latch_fd
#define SparkWeightdLatchBind wd_latch_bind
#define SparkWeightdLatchAcquire wd_latch_acquire
