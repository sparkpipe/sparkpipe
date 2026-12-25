#ifndef SPARKPIPE_RELEASE_MANAGER_CLI_HELPERS_H
#define SPARKPIPE_RELEASE_MANAGER_CLI_HELPERS_H

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct CliOpt {
    const char *flag;
    const char **str_out;
    char *buf_out;
    size_t buf_cap;
    uint32_t *u32_out;
    uint32_t *set_out;
} CliOpt;

static int32_t CliUsage(void) {
    SparkReleaseManagerPrintUsage();
    return 2;
}

static const char *CliSingleFlag(int32_t argc, char **argv, const char *flag) {
    if (argc == 4 && strcmp(argv[2], flag) == 0) {
        return argv[3];
    }
    return 0;
}

static int32_t CliApplyOpt(const CliOpt *opt, const char *value) {
    if (opt->str_out != 0) {
        *opt->str_out = value;
        return 0;
    }
    if (opt->buf_out != 0) {
        SparkCopyString(opt->buf_out, opt->buf_cap, value);
        return 0;
    }
    if (SparkNetParseU32(value, opt->u32_out) != 0) {
        return 2;
    }
    if (opt->set_out != 0) {
        *opt->set_out = 1u;
    }
    return 0;
}

static int32_t CliStepOpt(const CliOpt *opts, size_t count, const char *flag, const char *value) {
    size_t slot;
    for (slot = 0; slot < count; ++slot) {
        if (strcmp(flag, opts[slot].flag) == 0) {
            return CliApplyOpt(&opts[slot], value);
        }
    }
    return -1;
}

static int32_t CliParseOpts(int32_t argc, char **argv, const CliOpt *opts, size_t count) {
    int32_t index;
    int32_t rc;
    for (index = 2; index < argc; index += 2) {
        if (index + 1 >= argc) {
            return CliUsage();
        }
        rc = CliStepOpt(opts, count, argv[index], argv[index + 1]);
        if (rc != 0) {
            return rc < 0 ? CliUsage() : rc;
        }
    }
    return 0;
}

static int32_t CliFail(const char *action, SparkStatus status) {
    fprintf(stderr, "%s failed status=%d\n", action, (int32_t)status);
    return 1;
}

static int32_t CliRunExample(int32_t argc, char **argv) {
    const char *path = CliSingleFlag(argc, argv, "--output");
    if (path == 0) {
        return CliUsage();
    }
    return SparkReleaseWriteExampleManifest(path) == SPARK_STATUS_OK ? 0 : 1;
}

static int32_t CliRunValidate(int32_t argc, char **argv) {
    SparkReleaseManifest manifest;
    const char *path = CliSingleFlag(argc, argv, "--manifest");
    SparkStatus status;
    if (path == 0) {
        return CliUsage();
    }
    status = SparkReleaseManifestLoadFile(path, &manifest);
    if (status != SPARK_STATUS_OK) {
        return CliFail("validate", status);
    }
    printf("valid release_id=%s generation=%" PRIu64 " files=%u roles=%u\n",
        manifest.release_id, (uint64_t)manifest.generation, manifest.file_count, manifest.role_count);
    return 0;
}

static SparkStatus CliResolvePlan(
    SparkReleaseManifest *manifest,
    SparkReleaseNodeIdentity *id,
    const char *role_name,
    const SparkReleaseRole **role,
    SparkReleaseResolvedRole *out) {
    SparkStatus status;
    id->rank_count = manifest->rank_count;
    status = SparkReleaseManifestFindRoleForNode(manifest, id, role_name, role);
    if (status == SPARK_STATUS_OK) {
        status = SparkReleaseResolveRole(manifest, id, *role, out);
    }
    return status;
}

static int32_t CliRunPlan(int32_t argc, char **argv) {
    SparkReleaseManifest manifest;
    SparkReleaseNodeIdentity id;
    SparkReleaseResolvedRole resolved;
    const SparkReleaseRole *role;
    const char *mpath = 0;
    const char *role_name = 0;
    uint32_t rank_set = 0u;
    char cmd[SPARK_RELEASE_MANAGER_COMMAND_LINE_BYTES];
    SparkStatus status;
    CliOpt opts[4] = {
        {"--manifest", &mpath, 0, 0, 0, 0},
        {"--host", 0, id.host, sizeof(id.host), 0, 0},
        {"--rank", 0, 0, 0, &id.rank, &rank_set},
        {"--role", &role_name, 0, 0, 0, 0}
    };
    SparkReleaseNodeIdentityInitialize(&id);
    if (CliParseOpts(argc, argv, opts, 4u) != 0) {
        return 2;
    }
    if (rank_set != 0u) {
        id.rank_is_set = 1u;
    }
    if (mpath == 0 || id.host[0] == '\0') {
        return CliUsage();
    }
    status = SparkReleaseManifestLoadFile(mpath, &manifest);
    if (status == SPARK_STATUS_OK) {
        status = CliResolvePlan(&manifest, &id, role_name, &role, &resolved);
    }
    if (status == SPARK_STATUS_OK) {
        status = SparkReleaseFormatResolvedCommandLine(&resolved, cmd, sizeof(cmd));
    }
    if (status != SPARK_STATUS_OK) {
        return CliFail("plan", status);
    }
    printf("role=%s\ncommand=%s\npid_file=%s\n", role->name, cmd, resolved.pid_file);
    return 0;
}

static int32_t CliRunSync(int32_t argc, char **argv) {
    SparkReleaseManifest manifest;
    SparkReleaseSyncResult res;
    const char *mpath = 0;
    const char *rel_dir = 0;
    const char *inst_dir = 0;
    SparkStatus status;
    CliOpt opts[3] = {
        {"--manifest", &mpath, 0, 0, 0, 0},
        {"--release-dir", &rel_dir, 0, 0, 0, 0},
        {"--install-dir", &inst_dir, 0, 0, 0, 0}
    };
    if (CliParseOpts(argc, argv, opts, 3u) != 0) {
        return 2;
    }
    if (mpath == 0 || rel_dir == 0) {
        return CliUsage();
    }
    status = SparkReleaseManifestLoadFile(mpath, &manifest);
    if (status == SPARK_STATUS_OK) {
        status = SparkReleaseSyncFilesFromDirectory(&manifest, rel_dir, inst_dir, &res);
    }
    if (status != SPARK_STATUS_OK) {
        return CliFail("sync", status);
    }
    printf("synced verified=%u changed=%u copied=%u executable=%u cuda_packs=%u flags=0x%08x\n",
        res.verified_file_count, res.changed_file_count, res.copied_file_count,
        res.executable_file_count, res.cuda_pack_file_count, res.action_flags);
    return 0;
}

static int32_t CliRunServe(int32_t argc, char **argv) {
    const char *rel_dir = 0;
    const char *bind_addr = "0.0.0.0";
    uint32_t port = SPARK_RELEASE_MANAGER_DEFAULT_PORT;
    CliOpt opts[3] = {
        {"--release-dir", &rel_dir, 0, 0, 0, 0},
        {"--bind", &bind_addr, 0, 0, 0, 0},
        {"--port", 0, 0, 0, &port, 0}
    };
    if (CliParseOpts(argc, argv, opts, 3u) != 0) {
        return 2;
    }
    if (rel_dir == 0) {
        return CliUsage();
    }
    return SparkReleaseManagerServe(rel_dir, bind_addr, port);
}

#endif
