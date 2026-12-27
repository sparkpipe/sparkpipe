#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_weightd_manifest.h"
#include "sparkpipe/spark_weightd_receipt.h"

#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#define WARM_WSET_PAIRS_MAX 1048576ULL

typedef struct WsetEntry {
    SparkWeightdExpertKey key;
    uint32_t index;
} WsetEntry;

typedef struct WarmWsetArena {
    uint8_t *slab;
    SparkWeightdExpertKey *keys;
    WsetEntry *entries;
    uint8_t *drop;
    uint32_t capacity;
} WarmWsetArena;

typedef struct {
    char *filtered[24];
    int32_t filtered_count;
    const char *wset_path;
    const char *family;
    const char *model_tag;
    int32_t identity_print, shared, wait_shared;
    uint64_t layers, experts, seconds, topology, cap;
} WarmCliOpts;

static int32_t parse_positive(const char *text, uint64_t maximum, uint64_t *value)
{
    char *end;
    if (text == 0 || text[0] < '0' || text[0] > '9') return 0;
    errno = 0;
    *value = strtoull(text, &end, 10);
    if (errno != 0 || *end != '\0') return 0;
    return (*value != 0u && *value <= maximum) ? 1 : 0;
}

static int32_t compare_entries(const void *left, const void *right)
{
    const WsetEntry *a = left;
    const WsetEntry *b = right;
    if (a->key.layer != b->key.layer) return a->key.layer < b->key.layer ? -1 : 1;
    if (a->key.expert != b->key.expert) return a->key.expert < b->key.expert ? -1 : 1;
    return a->index < b->index ? -1 : (a->index > b->index ? 1 : 0);
}

static uint32_t unique_in_order(WarmWsetArena *arena, uint32_t pairs)
{
    uint32_t idx, count = 0u;

    memset(arena->drop, 0, pairs);
    for (idx = 0u; idx < pairs; idx++) {
        arena->entries[idx].key = arena->keys[idx];
        arena->entries[idx].index = idx;
    }
    qsort(arena->entries, pairs, sizeof(*arena->entries), compare_entries);
    for (idx = 1u; idx < pairs; idx++) {
        if (arena->entries[idx].key.layer == arena->entries[idx - 1u].key.layer &&
            arena->entries[idx].key.expert == arena->entries[idx - 1u].key.expert) {
            arena->drop[arena->entries[idx].index] = 1u;
        }
    }
    for (idx = 0u; idx < pairs; idx++)
        if (arena->drop[idx] == 0u) arena->keys[count++] = arena->keys[idx];
    return count;
}

static int32_t valid_wset_stat(const struct stat *info, uint32_t *pairs_out)
{
    uint64_t pair_bytes = sizeof(uint32_t) * 2u;
    uint64_t size_u64;
    if (!S_ISREG(info->st_mode) || info->st_size <= 0) return 0;
    size_u64 = (uint64_t)info->st_size;
    if (size_u64 % pair_bytes != 0u || size_u64 > WARM_WSET_PAIRS_MAX * pair_bytes) return 0;
    *pairs_out = (uint32_t)(size_u64 / pair_bytes);
    return *pairs_out > 0u ? 1 : 0;
}

static int32_t warm_wset_arena_init(WarmWsetArena *arena, const char *path)
{
    struct stat info;
    uint32_t pairs = 0u;
    size_t keys_bytes, entries_bytes, total;
    uint8_t *slab;

    memset(arena, 0, sizeof(*arena));
    if (path == 0) return 0;
    if (stat(path, &info) != 0 || !valid_wset_stat(&info, &pairs)) return -1;
    keys_bytes = ((size_t)pairs * sizeof(SparkWeightdExpertKey) + 63u) & ~(size_t)63u;
    entries_bytes = ((size_t)pairs * sizeof(WsetEntry) + 63u) & ~(size_t)63u;
    total = keys_bytes + entries_bytes + (size_t)pairs;
    slab = calloc(1u, total);
    if (slab == 0) return -1;
    arena->slab = slab;
    arena->keys = (SparkWeightdExpertKey *)slab;
    arena->entries = (WsetEntry *)(slab + keys_bytes);
    arena->drop = slab + keys_bytes + entries_bytes;
    arena->capacity = pairs;
    return 0;
}

static void warm_wset_arena_destroy(WarmWsetArena *arena)
{
    free(arena->slab);
    memset(arena, 0, sizeof(*arena));
}

static int32_t load_wset_pairs(
    FILE *file,
    const SparkWeightdManifest *manifest,
    WarmWsetArena *arena,
    uint32_t pairs)
{
    uint32_t pair[2], idx;
    for (idx = 0u; idx < pairs; idx++) {
        if (fread(pair, 1u, sizeof(pair), file) != sizeof(pair) ||
            SparkWeightdManifestFind(manifest, pair[0], pair[1]) == 0) {
            return 0;
        }
        arena->keys[idx].layer = pair[0];
        arena->keys[idx].expert = pair[1];
    }
    return 1;
}

static SparkWeightdExpertKey *read_wset(
    const char *path,
    const SparkWeightdManifest *manifest,
    WarmWsetArena *arena,
    uint32_t *count)
{
    struct stat info;
    FILE *file;
    uint32_t pairs = 0u;

    *count = 0u;
    if (arena == 0 || arena->keys == 0) return 0;
    file = fopen(path, "rb");
    if (file == 0) return 0;
    if (fstat(fileno(file), &info) != 0 || !valid_wset_stat(&info, &pairs) ||
        pairs > arena->capacity) {
        fclose(file);
        return 0;
    }
    if (!load_wset_pairs(file, manifest, arena, pairs)) {
        fclose(file);
        return 0;
    }
    *count = unique_in_order(arena, pairs);
    if (fgetc(file) != EOF || ferror(file) != 0 || *count == 0u) {
        *count = 0u;
        fclose(file);
        return 0;
    }
    fclose(file);
    return arena->keys;
}

static SparkStatus attach_arena(
    SparkWeightdClient *client,
    const SparkWeightdLazyAttachRequest *request,
    SparkWeightdLazyAttachResult *attached,
    const WarmCliOpts *opts)
{
    uint64_t timeout_ns = opts->seconds * 1000000000ULL;
    struct timespec began;
    struct timespec now;
    struct timespec pause = {0, 250000000};
    uint64_t wait_limit = opts->seconds < 120u ? opts->seconds : 120u;

    if (opts->shared == 0) return SparkWeightdClientAttachLazy(client, request, attached, timeout_ns);
    if (opts->wait_shared == 0)
        return SparkWeightdClientAttachLazyShared(client, request, attached, timeout_ns);
    (void)clock_gettime(CLOCK_MONOTONIC, &began);
    for (;;) {
        SparkStatus st;
        memset(attached, 0, sizeof(*attached));
        st = SparkWeightdClientAttachLazyShared(client, request, attached, timeout_ns);
        if (st != SPARK_STATUS_NOT_FOUND &&
            !(st == SPARK_STATUS_OK && attached->status == SPARK_STATUS_NOT_FOUND)) {
            return st;
        }
        (void)clock_gettime(CLOCK_MONOTONIC, &now);
        if ((uint64_t)(now.tv_sec - began.tv_sec) >= wait_limit) return st;
        (void)nanosleep(&pause, 0);
    }
}

static int32_t warm_keys(
    SparkWeightdClient *client,
    uint64_t generation,
    const SparkWeightdExpertKey *keys,
    uint32_t count,
    uint64_t timeout)
{
    SparkWeightdWorkingSetResult result = {0};
    SparkStatus status =
        SparkWeightdClientAcquire(client, generation, keys, count, &result, timeout);
    if (status == SPARK_STATUS_OK && result.status == SPARK_STATUS_OK) {
        status = SparkWeightdClientRelease(
            client, generation, result.lease_identifier, &result, timeout);
    }
    if (status == SPARK_STATUS_OK && result.status == SPARK_STATUS_OK) return 1;
    fprintf(stderr, "weightd_warm: FAILED layer=%u keys=%u status=%d daemon=%u\n",
        keys[0].layer, count, status, result.status);
    return 0;
}

static int32_t reclaim_pack_digest(
    const char *spec,
    char hex[SPARK_WEIGHTD_SHA256_HEX_BYTES])
{
    size_t idx;
    SparkStatus status;
    if (strlen(spec) == 64u && strspn(spec, "0123456789abcdefABCDEF") == 64u) {
        for (idx = 0u; idx < 64u; idx++) {
            char c = spec[idx];
            hex[idx] = (c >= 'A' && c <= 'F') ? (char)(c - 'A' + 'a') : c;
        }
        hex[64] = '\0';
        return 1;
    }
    status = SparkWeightdPackDigestRead(spec, hex);
    if (status != SPARK_STATUS_OK) {
        fprintf(stderr,
            "weightd_warm: RECLAIM-PACK %s is neither a 64-hex pack SHA-256 nor "
            "a pack with a readable %s.sha256 sidecar (status=%d); "
            "nothing reclaimed for it\n",
            spec, spec, status);
        return 0;
    }
    return 1;
}

static int32_t drop_kv_pools(const char *socket_path, char **labels, int32_t label_count)
{
    SparkWeightdKvPoolDropResult drop;
    SparkWeightdClient *client = 0;
    SparkStatus status;
    int32_t idx, busy = 0;

    status = SparkWeightdClientConnect(socket_path, &client, 0);
    if (status != SPARK_STATUS_OK) {
        fprintf(stderr, "weightd_warm: DROP-KV connect %s failed status=%d\n",
            socket_path, status);
        return 1;
    }
    for (idx = 0; idx < label_count; idx++) {
        memset(&drop, 0, sizeof(drop));
        status = SparkWeightdClientKvPoolDrop(
            client, labels[idx], &drop, 30u * 1000000000ULL);
        if (status != SPARK_STATUS_OK) {
            const char *hint = status == SPARK_STATUS_IO_ERROR
                ? " (the daemon closed the connection: a weightd without KV_POOL_DROP support)"
                : "";
            fprintf(stderr, "weightd_warm: DROP-KV label=%s failed status=%d%s\n",
                labels[idx], status, hint);
            SparkWeightdClientClose(client);
            return 1;
        }
        fprintf(stderr,
            "weightd_warm: DROP-KV label=%s released=%u bytes=%" PRIu64 " busy=%u\n",
            labels[idx], drop.released_count, drop.released_bytes, drop.busy_count);
        if (drop.busy_count != 0u) busy = 1;
    }
    SparkWeightdClientClose(client);
    return busy ? 3 : 0;
}

static void log_reclaim_pack_result(
    const char *digest,
    const char *spec,
    const SparkWeightdReclaimResult *reclaim,
    int32_t *busy)
{
    fprintf(stderr,
        "weightd_warm: RECLAIM-PACK sha=%s spec=%s freed=%" PRIu64 " arenas=%u "
        "busy=%u resident=%" PRIu64 " remaining_arenas=%u\n",
        digest, spec, reclaim->reclaimed_bytes,
        reclaim->reclaimed_arena_count, reclaim->busy_arena_count,
        reclaim->resident_bytes, reclaim->arena_count);
    if (reclaim->busy_arena_count != 0u) {
        fprintf(stderr,
            "weightd_warm: RECLAIM-PACK sha=%s has %u arena(s) still attached "
            "or leased; they were not freed\n",
            digest, reclaim->busy_arena_count);
        *busy = 1;
    }
}

static int32_t reclaim_packs(const char *socket_path, char **specs, int32_t spec_count)
{
    char digests[23][SPARK_WEIGHTD_SHA256_HEX_BYTES];
    SparkWeightdReclaimResult reclaim;
    SparkWeightdClient *client = 0;
    SparkStatus status;
    int32_t idx, busy = 0;

    if (spec_count <= 0 || spec_count > (int32_t)(sizeof(digests) / sizeof(digests[0]))) return 2;
    for (idx = 0; idx < spec_count; idx++)
        if (!reclaim_pack_digest(specs[idx], digests[idx])) return 2;
    status = SparkWeightdClientConnect(socket_path, &client, 0);
    if (status != SPARK_STATUS_OK) {
        fprintf(stderr, "weightd_warm: RECLAIM-PACK connect %s failed status=%d\n",
            socket_path, status);
        return 1;
    }
    for (idx = 0; idx < spec_count; idx++) {
        memset(&reclaim, 0, sizeof(reclaim));
        status = SparkWeightdClientReclaimPack(
            client, digests[idx], &reclaim, 30u * 1000000000ULL);
        if (status != SPARK_STATUS_OK || reclaim.status != SPARK_STATUS_OK) {
            const char *hint = status == SPARK_STATUS_IO_ERROR
                ? " (the daemon closed the connection: a weightd without RECLAIM_PACK support;"
                  " use a weightd built with it, never fall back to the node-global --reclaim)"
                : "";
            fprintf(stderr,
                "weightd_warm: RECLAIM-PACK sha=%s failed status=%d daemon=%u%s\n",
                digests[idx], status, reclaim.status, hint);
            SparkWeightdClientClose(client);
            return 1;
        }
        log_reclaim_pack_result(digests[idx], specs[idx], &reclaim, &busy);
    }
    SparkWeightdClientClose(client);
    return busy ? 3 : 0;
}

static int32_t print_usage(void)
{
    fprintf(stderr,
        "usage: weightd_warm SOCKET PACK SHA256 REVISION TOPOLOGY "
        "[LAYERS=45 [EXPERTS=288 [TIMEOUT_S=1800]]]\n"
        "       weightd_warm SOCKET PACK SHA256 REVISION TOPOLOGY --wset FILE [TIMEOUT_S=300]\n"
        "       weightd_warm SOCKET --reclaim   (node-global: every cold arena of every lane)\n"
        "       weightd_warm SOCKET --drop-kv LABEL [...]   "
        "(release detached KV pools of these labels; exit 3 if one is attached)\n"
        "       weightd_warm SOCKET --reclaim-pack PACK|SHA256 [...]   "
        "(only cold arenas of these packs;\n"
        "              PACK reads PACK.sha256; exit 3 if a matching arena is still attached)\n"
        "       options (any position): --family dsv41_flash "
        "(pin the module tag; REVISION/TOPOLOGY stay authoritative)\n"
        "                           --family ling "
        "(pin the module tag; REVISION/TOPOLOGY stay authoritative)\n"
        "                           --family glm52 "
        "(pin the module tag; REVISION/TOPOLOGY stay authoritative)\n"
        "                           --model TAG "
        "(pin this module tag, the stage's weightd model name; excludes --family)\n"
        "                           --family k3 (pin the k3 runner identity: kimi-k3/mxfp4,\n"
        "                              topology = TOPOLOGY, the runner tp_degree: 4 or 16;\n"
        "                              arena bytes stay the pack size per the daemon's\n"
        "                              size-mismatch contract)\n"
        "                           --shared (warm only an arena a lane already attached "
        "with this identity;\n"
        "                              the daemon refuses instead of loading another copy)\n"
        "                           --wait-shared (implies --shared; wait while the lane "
        "attaches its arena)\n"
        "                           --identity-print (print the derived identity and exit)\n"
        "                           --expert-pool-cap BYTES (explicit expert pool cap)\n");
    return 2;
}

static int32_t parse_option_token(
    WarmCliOpts *opts,
    int32_t argc,
    char **argv,
    int32_t *index)
{
    const char *arg = argv[*index];
    if (strcmp(arg, "--family") == 0 && *index + 1 < argc) {
        *index += 1;
        opts->family = argv[*index];
        return 1;
    }
    if (strcmp(arg, "--model") == 0 && *index + 1 < argc) {
        *index += 1;
        opts->model_tag = argv[*index];
        return 1;
    }
    if (strcmp(arg, "--identity-print") == 0) {
        opts->identity_print = 1;
        return 1;
    }
    if (strcmp(arg, "--shared") == 0) {
        opts->shared = 1;
        return 1;
    }
    if (strcmp(arg, "--wait-shared") == 0) {
        opts->shared = 1;
        opts->wait_shared = 1;
        return 1;
    }
    if (strcmp(arg, "--expert-pool-cap") == 0 && *index + 1 < argc) {
        *index += 1;
        if (!parse_positive(argv[*index], SPARK_WEIGHTD_DEVICE_BYTES_MAX_DEFAULT, &opts->cap)) return -1;
        return 1;
    }
    return 0;
}

static int32_t parse_cli_options(WarmCliOpts *opts, int32_t argc, char **argv)
{
    int32_t idx, capacity = (int32_t)(sizeof(opts->filtered) / sizeof(opts->filtered[0]));
    opts->layers = 45u;
    opts->experts = 288u;
    opts->seconds = 1800u;
    for (idx = 0; idx < argc; idx++) {
        int32_t handled = parse_option_token(opts, argc, argv, &idx);
        if (handled < 0) return print_usage();
        if (handled > 0) continue;
        if (opts->filtered_count == capacity) return print_usage();
        opts->filtered[opts->filtered_count++] = argv[idx];
    }
    return 0;
}

static int32_t is_known_family(const char *family)
{
    if (strcmp(family, "dsv41_flash") == 0 || strcmp(family, "k3") == 0) return 1;
    if (strcmp(family, "ling") == 0 || strcmp(family, "glm52") == 0) return 1;
    return 0;
}

static int32_t validate_cli_family(const WarmCliOpts *opts, uint64_t model_cap)
{
    if (opts->family != 0 && !is_known_family(opts->family)) {
        fprintf(stderr,
            "weightd_warm: unknown family %s (dsv41_flash, glm52, k3, ling)\n",
            opts->family);
        return print_usage();
    }
    if (opts->model_tag == 0) return 0;
    if (opts->family != 0 || opts->model_tag[0] == '\0' ||
        strlen(opts->model_tag) >= model_cap) {
        fprintf(stderr,
            "weightd_warm: --model takes one module tag shorter than %zu bytes "
            "and excludes --family\n",
            (size_t)model_cap);
        return print_usage();
    }
    return 0;
}

static int32_t run_reclaim(const char *socket_path)
{
    SparkWeightdReclaimResult reclaim = {0};
    SparkWeightdClient *reclaim_client = 0;
    SparkStatus status = SparkWeightdClientConnect(socket_path, &reclaim_client, 0);
    if (status == SPARK_STATUS_OK) {
        status = SparkWeightdClientReclaim(
            reclaim_client, &reclaim, 30u * 1000000000ULL);
    }
    if (status != SPARK_STATUS_OK || reclaim.status != SPARK_STATUS_OK) {
        fprintf(stderr, "weightd_warm: reclaim failed status=%d daemon=%u\n",
            status, reclaim.status);
        SparkWeightdClientClose(reclaim_client);
        return 1;
    }
    fprintf(stderr,
        "weightd_warm: RECLAIM freed=%" PRIu64 " arenas=%u resident=%" PRIu64 " busy=%u\n",
        reclaim.reclaimed_bytes,
        reclaim.reclaimed_arena_count,
        reclaim.resident_bytes,
        reclaim.busy_arena_count);
    SparkWeightdClientClose(reclaim_client);
    return 0;
}

static int32_t handle_admin_mode(WarmCliOpts *opts)
{
    const char *cmd;
    int32_t n = opts->filtered_count;
    if (n < 3)
        return -1;
    cmd = opts->filtered[2];
    if (strcmp(cmd, "--reclaim-pack") == 0)
        return n >= 4 ? reclaim_packs(opts->filtered[1], &opts->filtered[3], n - 3) : print_usage();
    if (strcmp(cmd, "--drop-kv") == 0)
        return n >= 4 ? drop_kv_pools(opts->filtered[1], &opts->filtered[3], n - 3) : print_usage();
    if (n == 3 && strcmp(cmd, "--reclaim") == 0)
        return run_reclaim(opts->filtered[1]);
    return -1;
}

static int32_t parse_positional_args(WarmCliOpts *opts)
{
    int32_t count = opts->filtered_count;
    if (count > 6 && strcmp(opts->filtered[6], "--wset") == 0) {
        if (count < 8) return print_usage();
        opts->wset_path = opts->filtered[7];
        opts->seconds = 300u;
    }
    if (count < 6 || count > 9) return print_usage();
    if (!parse_positive(opts->filtered[5], UINT32_MAX, &opts->topology)) return print_usage();
    if (opts->wset_path == 0 && count > 6 &&
        !parse_positive(opts->filtered[6], UINT32_MAX, &opts->layers)) {
        return print_usage();
    }
    if (opts->wset_path == 0 && count > 7 &&
        !parse_positive(opts->filtered[7], SPARK_WEIGHTD_EXPERT_COUNT_MAX, &opts->experts)) {
        return print_usage();
    }
    if (count > 8 &&
        !parse_positive(opts->filtered[8], UINT64_MAX / 1000000000ULL, &opts->seconds)) {
        return print_usage();
    }
    return 0;
}

static int32_t validate_pack_identity(
    const WarmCliOpts *opts,
    const SparkWeightdLazyAttachRequest *request,
    uint64_t *pack_size)
{
    struct stat pack;
    const char *pack_path = opts->filtered[2];
    const char *sha = opts->filtered[3];
    const char *rev = opts->filtered[4];
    if (strlen(pack_path) >= sizeof(request->pack_path) ||
        strlen(sha) != 64u ||
        strspn(sha, "0123456789abcdefABCDEF") != 64u) {
        fprintf(stderr, "weightd_warm: invalid pack or identity\n");
        return 2;
    }
    if (strlen(rev) >= sizeof(request->identity.revision) ||
        stat(pack_path, &pack) != 0) {
        fprintf(stderr, "weightd_warm: invalid pack or identity\n");
        return 2;
    }
    if (!S_ISREG(pack.st_mode) || pack.st_size <= 0) {
        fprintf(stderr, "weightd_warm: invalid pack or identity\n");
        return 2;
    }
    *pack_size = (uint64_t)pack.st_size;
    return 0;
}

static int32_t apply_k3_identity(
    const WarmCliOpts *opts,
    SparkWeightdLazyAttachRequest *request)
{
    if (opts->topology != 4u && opts->topology != 16u) {
        fprintf(stderr,
            "weightd_warm: --family k3 TOPOLOGY is the runner tp_degree: "
            "4 (TP4xPP4) or 16 (TP16), not %" PRIu64 "\n",
            opts->topology);
        return 2;
    }
    strcpy(request->identity.model, "kimi-k3");
    strcpy(request->identity.revision, "mxfp4");
    request->identity.topology = (uint32_t)opts->topology;
    request->identity.geometry_fingerprint = 0u;
    return 0;
}

static int32_t apply_identity(
    const WarmCliOpts *opts,
    SparkWeightdLazyAttachRequest *req,
    uint64_t pack_size)
{
    memcpy(req->identity.pack_sha256, opts->filtered[3], sizeof(req->identity.pack_sha256));
    strcpy(req->identity.model, "glm5_next_stage");
    strcpy(req->identity.revision, opts->filtered[4]);
    req->identity.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    req->identity.arena_bytes = pack_size;
    req->identity.topology = (uint32_t)opts->topology;
    if (opts->family != 0) {
        if (strcmp(opts->family, "k3") == 0)
            return apply_k3_identity(opts, req);
        snprintf(req->identity.model, sizeof(req->identity.model), "%s_stage", opts->family);
    } else if (opts->model_tag != 0) {
        snprintf(req->identity.model, sizeof(req->identity.model), "%s", opts->model_tag);
    }
    return 0;
}

static void print_identity(const SparkWeightdLazyAttachRequest *request)
{
    printf("identity model=%s revision=%s topology=%u geometry=%" PRIu64 " "
           "arena_bytes=%" PRIu64 " pack_sha256=%.64s\n",
        request->identity.model, request->identity.revision,
        request->identity.topology,
        request->identity.geometry_fingerprint,
        request->identity.arena_bytes,
        request->identity.pack_sha256);
}

static int32_t check_manifest_geometry(
    const WarmCliOpts *opts,
    const SparkWeightdManifest *manifest)
{
    uint32_t idx;
    if (opts->wset_path != 0) return 0;
    for (idx = 0u; idx < manifest->group_count; idx++) {
        if (manifest->groups[idx].layer >= opts->layers ||
            manifest->groups[idx].expert >= opts->experts) {
            fprintf(stderr,
                "weightd_warm: declared geometry excludes manifest expert %u/%u\n",
                manifest->groups[idx].layer, manifest->groups[idx].expert);
            return 1;
        }
    }
    return 0;
}

static int32_t warm_wset_keys(
    SparkWeightdClient *client,
    uint64_t generation,
    const SparkWeightdExpertKey *keys,
    uint32_t count,
    const WarmCliOpts *opts)
{
    struct timespec began;
    struct timespec ended;
    uint64_t elapsed;
    uint32_t first, warmed = 0u;

    (void)clock_gettime(CLOCK_MONOTONIC, &began);
    fprintf(stderr, "weightd_warm: WSET-ONE-SHOT file=%s keys=%u\n", opts->wset_path, count);
    for (first = 0u; first < count; first += SPARK_WEIGHTD_LEASE_GROUPS_MAX) {
        uint32_t chunk = count - first;
        if (chunk > SPARK_WEIGHTD_LEASE_GROUPS_MAX) chunk = SPARK_WEIGHTD_LEASE_GROUPS_MAX;
        if (!warm_keys(client, generation, &keys[first], chunk,
                opts->seconds * 1000000000ULL)) {
            return 1;
        }
        warmed += chunk;
        fprintf(stderr, "weightd_warm: WSET-CHUNK warmed=%u/%u\n", warmed, count);
    }
    (void)clock_gettime(CLOCK_MONOTONIC, &ended);
    elapsed = (uint64_t)(ended.tv_sec - began.tv_sec) * 1000000000ULL +
        (uint64_t)ended.tv_nsec - (uint64_t)began.tv_nsec;
    fprintf(stderr, "weightd_warm: WSET-WARM keys=%u elapsed_ms=%" PRIu64 "\n",
        count, elapsed / 1000000u);
    return 0;
}

static uint32_t collect_layer_batch(
    const SparkWeightdManifest *manifest,
    uint32_t first,
    SparkWeightdExpertKey *keys,
    uint32_t *next_index)
{
    uint32_t idx = first, count = 0u, layer = manifest->groups[first].layer;
    while (idx < manifest->group_count &&
           count < SPARK_WEIGHTD_LEASE_GROUPS_MAX &&
           manifest->groups[idx].layer == layer) {
        keys[count].layer = manifest->groups[idx].layer;
        keys[count].expert = manifest->groups[idx].expert;
        count++;
        idx++;
    }
    *next_index = idx;
    return count;
}

static int32_t warm_manifest_layers(
    SparkWeightdClient *client,
    const SparkWeightdManifest *manifest,
    uint64_t generation,
    SparkWeightdExpertKey *keys,
    uint64_t seconds)
{
    uint32_t first = 0u, next_idx = 0u;
    while (first < manifest->group_count) {
        uint32_t count = collect_layer_batch(manifest, first, keys, &next_idx);
        if (!warm_keys(client, generation, keys, count,
                seconds * 1000000000ULL)) {
            return 1;
        }
        fprintf(stderr, "weightd_warm: layer %u WARM experts=%u\n", keys[0].layer, count);
        first = next_idx;
    }
    return 0;
}

static int32_t attach_and_warm(
    const WarmCliOpts *opts,
    const SparkWeightdLazyAttachRequest *request,
    const SparkWeightdManifest *manifest,
    SparkWeightdExpertKey *keys,
    uint32_t count)
{
    SparkWeightdLazyAttachResult attached = {0};
    SparkWeightdClient *client = 0;
    SparkStatus status = SparkWeightdClientConnect(opts->filtered[1], &client, 0);
    int32_t exit_status;

    if (status == SPARK_STATUS_OK) status = attach_arena(client, request, &attached, opts);
    if (status != SPARK_STATUS_OK || attached.status != SPARK_STATUS_OK) {
        fprintf(stderr, "weightd_warm: attach failed status=%d daemon=%u\n",
            status, attached.status);
        SparkWeightdClientClose(client);
        return 1;
    }
    if (opts->wset_path != 0) {
        exit_status = warm_wset_keys(client, attached.arena_generation, keys, count, opts);
    } else {
        exit_status = warm_manifest_layers(
            client, manifest, attached.arena_generation, keys, opts->seconds);
    }
    SparkWeightdClientClose(client);
    return exit_status;
}

static int32_t execute_warm(
    const WarmCliOpts *opts,
    SparkWeightdLazyAttachRequest *request,
    uint64_t pack_size,
    WarmWsetArena *arena)
{
    SparkWeightdManifest manifest = {0};
    SparkWeightdPoolPlan pool;
    SparkWeightdExpertKey layer_keys[SPARK_WEIGHTD_LEASE_GROUPS_MAX];
    SparkWeightdExpertKey *active_keys = layer_keys;
    char manifest_path[SPARK_WEIGHTD_PATH_BYTES + 16u];
    uint32_t count = 0u;
    SparkStatus status;
    int32_t exit_status = 1;

    strcpy(request->pack_path, opts->filtered[2]);
    snprintf(manifest_path, sizeof(manifest_path), "%s.experts", opts->filtered[2]);
    status = SparkWeightdManifestLoad(manifest_path, pack_size, &manifest);
    if (status != SPARK_STATUS_OK || manifest.group_count == 0u) {
        fprintf(stderr, "weightd_warm: expert manifest failed status=%d\n",
            status);
        SparkWeightdManifestDestroy(&manifest);
        return 1;
    }
    if (SparkWeightdManifestPoolPlan(
            &manifest, request->identity.arena_bytes, opts->cap, &pool) != SPARK_STATUS_OK) {
        SparkWeightdManifestDestroy(&manifest);
        return 1;
    }
    request->expert_pool_bytes = pool.request_bytes;
    memset(layer_keys, 0, sizeof(layer_keys));
    if (check_manifest_geometry(opts, &manifest) == 0) {
        if (opts->wset_path != 0) {
            active_keys = read_wset(opts->wset_path, &manifest, arena, &count);
            if (active_keys == 0) {
                fprintf(stderr,
                    "weightd_warm: invalid wset %s; require complete manifest key pairs\n",
                    opts->wset_path);
                SparkWeightdManifestDestroy(&manifest);
                return 1;
            }
        }
        exit_status = attach_and_warm(opts, request, &manifest, active_keys, count);
    }
    SparkWeightdManifestDestroy(&manifest);
    return exit_status;
}

int main(int argument_count, char **arguments)
{
    WarmCliOpts opts = {0};
    SparkWeightdLazyAttachRequest request = {0};
    WarmWsetArena arena = {0};
    uint64_t pack_size = 0u;
    int32_t rc;

    rc = parse_cli_options(&opts, (int32_t)argument_count, arguments);
    if (rc != 0) return rc;
    rc = validate_cli_family(&opts, (uint64_t)sizeof(request.identity.model));
    if (rc != 0) return rc;
    rc = handle_admin_mode(&opts);
    if (rc >= 0) return rc;
    rc = parse_positional_args(&opts);
    if (rc != 0) return rc;
    rc = validate_pack_identity(&opts, &request, &pack_size);
    if (rc != 0) return rc;
    rc = apply_identity(&opts, &request, pack_size);
    if (rc != 0) return rc;
    if (opts.identity_print != 0) {
        print_identity(&request);
        return 0;
    }
    if (opts.wset_path != 0 && warm_wset_arena_init(&arena, opts.wset_path) != 0) {
        fprintf(stderr,
            "weightd_warm: invalid wset %s; require complete manifest key pairs\n",
            opts.wset_path);
        return 1;
    }
    rc = execute_warm(&opts, &request, pack_size, &arena);
    warm_wset_arena_destroy(&arena);
    return rc;
}
