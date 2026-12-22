#include "sparkpipe/spark_weightd_attach.h"
#include "sparkpipe/spark_sha256.h"
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static uint64_t file_bytes(const char *path)
{
    FILE *f = fopen(path, "rb");
    struct stat st;
    if (f == 0) {
        return 0u;
    }
    if (fstat(fileno(f), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        fclose(f);
        return 0u;
    }
    fclose(f);
    return (uint64_t)st.st_size;
}

static int32_t run_reclaim(void)
{
    SparkWeightdClient *client = 0;
    SparkWeightdHelloResult hello;
    SparkWeightdReclaimResult reclaim;
    const char *sock = getenv(SPARK_WEIGHTD_ATTACH_ENV_SOCKET);
    if (sock == 0) {
        fprintf(stderr, "weightdctl: %s unset\n", SPARK_WEIGHTD_ATTACH_ENV_SOCKET);
        return 2;
    }
    if (SparkWeightdClientConnect(sock, &client, &hello) != SPARK_STATUS_OK) {
        fprintf(stderr, "weightdctl: no daemon\n");
        return 1;
    }
    if (SparkWeightdClientReclaim(client, &reclaim, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS) !=
        SPARK_STATUS_OK) {
        SparkWeightdClientClose(client);
        return 1;
    }
    printf("RECLAIM status=%" PRIu32 " reclaimed_bytes=%" PRIu64 " arenas=%" PRIu32 " resident=%" PRIu64 "\n",
        reclaim.status, reclaim.reclaimed_bytes, reclaim.arena_count, reclaim.resident_bytes);
    SparkWeightdClientClose(client);
    return 0;
}

static uint64_t resolve_timeout_ns(void)
{
    const char *timeout_env = getenv("SPARK_WEIGHTDCTL_TIMEOUT_NS");
    uint64_t timeout_ns = UINT64_C(300000000000);
    if (timeout_env != 0 && timeout_env[0] != '\0') {
        timeout_ns = (uint64_t)strtoull(timeout_env, 0, 10);
    }
    return timeout_ns != 0u ? timeout_ns : UINT64_C(300000000000);
}

static int32_t run_attach(const char *mode, const char *pack, const char *model, const char *rev)
{
    uint64_t bytes = file_bytes(pack);
    char digest[SPARK_SHA256_HEX_BYTES];
    SparkWeightdPackSlice slice;
    SparkWeightdAttachOutcome outcome;
    char reason[SPARK_WEIGHTD_ATTACH_REASON_BYTES];
    SparkStatus status;
    if (bytes == 0u) {
        fprintf(stderr, "weightdctl: cannot size %s\n", pack);
        return 2;
    }
    if (getenv(SPARK_WEIGHTD_ATTACH_ENV_SHA256) == 0) {
        if (SparkSha256File(pack, digest) != SPARK_STATUS_OK) {
            fprintf(stderr, "weightdctl: sha256 failed on %s\n", pack);
            return 2;
        }
        setenv(SPARK_WEIGHTD_ATTACH_ENV_SHA256, digest, 1);
    }
    memset(&slice, 0, sizeof(slice));
    slice.model = model;
    slice.revision = rev;
    slice.pack_bytes = bytes;
    memset(&outcome, 0, sizeof(outcome));
    status = SparkWeightdAttachPack(&slice, pack, resolve_timeout_ns(), &outcome, reason);
    if (status != SPARK_STATUS_OK) {
        fprintf(stderr, "weightdctl: attach fault %" PRId32 "\n", (int32_t)status);
        return 1;
    }
    if (outcome.client == 0) {
        fprintf(stderr, "weightdctl: attach returned no client: %s\n", reason);
        return 3;
    }
    printf("ATTACHED %s arena_bytes=%" PRIu64 " generation=%" PRIu64 " cold=%" PRIu32 " refcount=%" PRIu32 "\n",
        mode, outcome.arena_bytes, outcome.arena_generation, outcome.loaded_from_pack, outcome.refcount);
    SparkWeightdAttachRelease(&outcome);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc >= 2 && strcmp(argv[1], "status") == 0) {
        const char *sock = getenv(SPARK_WEIGHTD_ATTACH_ENV_SOCKET);
        printf("socket=%s\n", sock != 0 ? sock : "(unset)");
        return 0;
    }
    if (argc >= 2 && strcmp(argv[1], "reclaim") == 0) {
        return (int)run_reclaim();
    }
    if (argc != 5 || (strcmp(argv[1], "load") != 0 && strcmp(argv[1], "unload") != 0)) {
        fprintf(stderr,
            "usage: %s load|unload <pack-path> <model> <revision>\n"
            "       %s status\n", argv[0], argv[0]);
        return 2;
    }
    return (int)run_attach(argv[1], argv[2], argv[3], argv[4]);
}
