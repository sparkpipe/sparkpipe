#ifndef SPARKPIPE_DRIVER_COMPILER_MANIFEST_H
#define SPARKPIPE_DRIVER_COMPILER_MANIFEST_H

#include "driver_compiler_codegen.h"

static void SparkPutJsonText(FILE *file, const char *text)
{
    const char *src = text != 0 ? text : "";
    for (size_t i = 0u; src[i] != '\0'; ++i) {
        uint8_t ch = (uint8_t)src[i];
        const char *esc = SparkEscapeCChar(ch);
        if (esc != 0) {
            fputs(esc, file);
        } else if (ch < 0x20u) {
            fprintf(file, "\\u%04x", (uint32_t)ch);
        } else {
            fputc((int32_t)ch, file);
        }
    }
}

static SparkStatus SparkStreamFileToManifest(const char *path, FILE *destination)
{
    FILE *src = fopen(path, "rb");
    if (src == 0) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    char chunk[4096];
    SparkStatus status = SPARK_STATUS_OK;
    for (;;) {
        size_t got = fread(chunk, 1u, sizeof(chunk), src);
        if (got > 0u && fwrite(chunk, 1u, got, destination) != got) {
            status = SPARK_STATUS_IO_ERROR;
            break;
        }
        if (got < sizeof(chunk)) {
            if (ferror(src) != 0) {
                status = SPARK_STATUS_IO_ERROR;
            }
            break;
        }
    }
    fclose(src);
    return status;
}

static const char *SparkLinkUnitExt(SparkModuleLinkUnitKind kind)
{
    if (kind == SPARK_MODULE_LINK_UNIT_RELOCATABLE_OBJECT) {
        return "o";
    }
    if (kind == SPARK_MODULE_LINK_UNIT_STATIC_ARCHIVE) {
        return "a";
    }
    return 0;
}

static bool SparkIsHexLower(char ch)
{
    return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f');
}

static bool SparkIsLinkUnitFile(const char *filename)
{
    size_t hex_len = SPARK_SHA256_HEX_BYTES - 1u;
    if (filename == 0 || strlen(filename) != hex_len + 2u) {
        return false;
    }
    for (size_t i = 0u; i < hex_len; ++i) {
        if (!SparkIsHexLower(filename[i])) {
            return false;
        }
    }
    char ext = filename[SPARK_SHA256_HEX_BYTES];
    return filename[hex_len] == '.' && (ext == 'o' || ext == 'a');
}

static SparkStatus SparkUnlinkLinkEntry(const char *dir_path, const char *name, SparkErrBuf err)
{
    if (!SparkIsLinkUnitFile(name)) {
        SparkSetError(err.buf, err.cap, "driver link unit directory '%s' contains unexpected entry '%s'",
            dir_path, name);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    char entry_path[SPARK_DRIVER_COMPILER_PATH_BYTES];
    SparkStatus st = SparkJoinPath(dir_path, name, entry_path, sizeof(entry_path));
    if (st != SPARK_STATUS_OK) {
        SparkSetError(err.buf, err.cap, "driver link unit path exceeds capacity");
        return st;
    }
    if (unlink(entry_path) != 0) {
        SparkSetError(err.buf, err.cap, "cannot remove stale driver link unit '%s'", entry_path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus SparkClearLinkUnitDir(const char *dir_path, SparkErrBuf err)
{
    DIR *dir = opendir(dir_path);
    if (dir == 0) {
        SparkSetError(err.buf, err.cap, "cannot open driver link unit directory '%s'", dir_path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    SparkStatus st = SPARK_STATUS_OK;
    for (;;) {
        errno = 0;
        struct dirent *ent = readdir(dir);
        if (ent == 0) {
            if (errno != 0) {
                SparkSetError(err.buf, err.cap, "cannot enumerate driver link unit directory '%s'", dir_path);
                st = SPARK_STATUS_IO_ERROR;
            }
            break;
        }
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
            continue;
        }
        st = SparkUnlinkLinkEntry(dir_path, ent->d_name, err);
        if (st != SPARK_STATUS_OK) {
            break;
        }
    }
    if (closedir(dir) != 0 && st == SPARK_STATUS_OK) {
        SparkSetError(err.buf, err.cap, "cannot close driver link unit directory '%s'", dir_path);
        st = SPARK_STATUS_IO_ERROR;
    }
    return st;
}

static SparkStatus SparkStageOneLinkUnit(const char *dir_path, SparkDriverLinkUnit *unit, SparkErrBuf err)
{
    char name[SPARK_SHA256_HEX_BYTES + 3u];
    char copied_hash[SPARK_SHA256_HEX_BYTES];
    const char *ext = SparkLinkUnitExt(unit->kind);
    int32_t nw = ext != 0 ? (int32_t)snprintf(name, sizeof(name), "%s.%s", unit->sha256, ext) : -1;
    if (nw < 0 || (size_t)nw >= sizeof(name)) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    SparkStatus st = SparkJoinPath(dir_path, name, unit->staged_path, sizeof(unit->staged_path));
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    st = SparkCopyFile(unit->source_path, unit->staged_path);
    if (st != SPARK_STATUS_OK) {
        SparkSetError(err.buf, err.cap, "cannot collect validated link unit '%s'", unit->source_path);
        return st;
    }
    st = SparkSha256File(unit->staged_path, copied_hash);
    if (st != SPARK_STATUS_OK || strcmp(copied_hash, unit->sha256) != 0) {
        SparkSetError(err.buf, err.cap, "collected link unit '%s' failed its content-address check", unit->staged_path);
        SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
    }
    if (chmod(unit->staged_path, S_IRUSR | S_IRGRP | S_IROTH) != 0) {
        SparkSetError(err.buf, err.cap, "cannot make collected link unit '%s' read-only", unit->staged_path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus SparkCollectLinkUnits(SparkDriverBuildImage *image, const char *output_dir, SparkErrBuf err)
{
    char link_dir[SPARK_DRIVER_COMPILER_PATH_BYTES];
    if (SparkJoinPath(output_dir, SPARK_DRIVER_LINK_UNIT_DIRECTORY_NAME,
            link_dir, sizeof(link_dir)) != SPARK_STATUS_OK) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    SparkStatus st = SparkCreateDirectories(link_dir);
    if (st != SPARK_STATUS_OK) {
        SparkSetError(err.buf, err.cap, "cannot create driver link unit directory '%s'", link_dir);
        return st;
    }
    st = SparkClearLinkUnitDir(link_dir, err);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    for (uint32_t i = 0u; i < image->unique_link_unit_count; ++i) {
        st = SparkStageOneLinkUnit(link_dir, &image->link_units[i], err);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus SparkLinkGeneratedDriver(const SparkDriverCompileRequest *request,
    SparkDriverBuildImage *image, const SparkDriverCompileReport *report, SparkErrBuf err)
{
    char inc_arg[SPARK_DRIVER_COMPILER_PATH_BYTES + 3u];
    int32_t nw = (int32_t)snprintf(inc_arg, sizeof(inc_arg), "-I%s", request->sparkpipe_include_directory);
    if (nw < 0 || (size_t)nw >= sizeof(inc_arg)) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    char **argv = image->compiler_argv;
    uint32_t n = 0u;
    argv[n++] = (char *)request->compiler_path;
    argv[n++] = "-std=c11";
    argv[n++] = "-O3";
    argv[n++] = "-fPIC";
    argv[n++] = "-fvisibility=hidden";
    argv[n++] = "-fno-semantic-interposition";
#if defined(__APPLE__)
    argv[n++] = "-dynamiclib";
    argv[n++] = "-Wl,-undefined,error";
    argv[n++] = "-Wl,-exported_symbol,_SparkModelDriverGetInterface";
#else
    argv[n++] = "-shared";
    argv[n++] = "-Wl,-z,defs";
    argv[n++] = "-Wl,-O1";
    argv[n++] = "-Wl,--exclude-libs,ALL";
    argv[n++] = "-Wl,-rpath,$ORIGIN/runtime_libs";
#endif
    argv[n++] = inc_arg;
    argv[n++] = (char *)report->generated_source_path;
    for (uint32_t i = 0u; i < image->unique_link_unit_count; ++i) {
        argv[n++] = image->link_units[i].staged_path;
    }
    for (uint32_t i = 0u; i < request->extra_compiler_argument_count; ++i) {
        argv[n++] = (char *)request->extra_compiler_arguments[i];
    }
    argv[n++] = "-o";
    argv[n++] = (char *)report->driver_path;
    argv[n] = 0;
    int32_t exit_code = 0;
    SparkStatus st = SparkRunProcess(request->compiler_path, argv, &exit_code);
    if (st != SPARK_STATUS_OK) {
        SparkSetError(err.buf, err.cap, "cannot execute compiler '%s'", request->compiler_path);
        return st;
    }
    if (exit_code != 0) {
        SparkSetError(err.buf, err.cap, "driver compiler failed with exit code %d", exit_code);
        SPARK_FAIL(SPARK_STATUS_COMPILER_ERROR);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus SparkWriteModuleEntry(FILE *file, const SparkDriverBuildImage *image, uint32_t idx)
{
    const SparkDriverBuildOperation *op = &image->operations[idx];
    const SparkModelProgramDescription *prog = op->program;
    const char *ext = SparkLinkUnitExt(op->artifact.link_unit_kind);
    if (ext == 0) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    fprintf(file, "    { \"operation_index\": %u, \"program\": \"", idx);
    SparkPutJsonText(file, prog->name);
    fprintf(file, "\", \"program_id\": %u, \"program_max_inflight\": %u, \"program_completion\": \"%s\", "
        "\"program_flags\": %u, \"max_active_slots\": %u, \"max_new_tokens\": %u, "
        "\"target_latency_ns\": %" PRIu64 ", \"host_staging_bytes_per_submit_ceiling\": %" PRIu64 ", "
        "\"device_memcpy_bytes_per_submit_ceiling\": %" PRIu64 ", \"operation\": \"",
        prog->program_id, prog->max_inflight, SparkModelProgramCompletionModeToString(prog->completion_mode),
        prog->scheduling.flags, prog->scheduling.max_active_slots, prog->scheduling.max_new_tokens,
        prog->scheduling.target_latency_ns, prog->scheduling.host_staging_bytes_per_submit_ceiling,
        prog->scheduling.device_memcpy_bytes_per_submit_ceiling);
    SparkPutJsonText(file, op->operation->name);
    fputs("\", \"module_id\": \"", file);
    SparkPutJsonText(file, op->operation->module_id);
    fputs("\", \"configuration\": ", file);
    size_t cfg_len = op->operation->configuration_json_bytes;
    if (fwrite(op->operation->configuration_json, 1u, cfg_len, file) != cfg_len) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    fputs(", \"target\": \"", file);
    SparkPutJsonText(file, image->stage->target);
    fprintf(file, "\", \"module_abi_version\": %u, \"validation_recipe\": \"", op->artifact.module_abi_version);
    SparkPutJsonText(file, op->artifact.validation_recipe);
    fprintf(file, "\", \"artifact_sha256\": \"%s\", \"link_unit_kind\": \"%s\", "
        "\"initialize_symbol\": \"%s\", \"execute_symbol\": \"%s\", \"admit_symbol\": \"%s\", "
        "\"snapshot_symbol\": \"%s\", \"destroy_symbol\": \"%s\", \"link_unit\": \"link_units/%s.%s\" }%s\n",
        op->artifact.artifact_sha256, SparkModuleLinkUnitKindToString(op->artifact.link_unit_kind),
        op->artifact.initialize_symbol, op->artifact.execute_symbol, op->artifact.admit_symbol,
        op->artifact.snapshot_symbol, op->artifact.destroy_symbol, op->artifact.artifact_sha256, ext,
        (idx + 1u == image->operation_count) ? "" : ",");
    return ferror(file) != 0 ? SPARK_STATUS_IO_ERROR : SPARK_STATUS_OK;
}

static SparkStatus SparkWriteModuleEntries(FILE *file, const SparkDriverBuildImage *image)
{
    fputs("[\n", file);
    for (uint32_t i = 0u; i < image->operation_count; ++i) {
        SparkStatus st = SparkWriteModuleEntry(file, image, i);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    fputs("  ]", file);
    return ferror(file) != 0 ? SPARK_STATUS_IO_ERROR : SPARK_STATUS_OK;
}

static SparkStatus SparkFlushAndClose(FILE *file, SparkStatus current)
{
    int32_t flush_rc = (int32_t)fflush(file);
    int32_t close_rc = (int32_t)fclose(file);
    if (current == SPARK_STATUS_OK && (flush_rc != 0 || close_rc != 0)) {
        return SPARK_STATUS_IO_ERROR;
    }
    return current;
}

static SparkStatus SparkWriteCompiledManifest(const SparkDriverCompileReport *report,
    const SparkModelDescription *desc, const SparkDriverBuildImage *image, SparkErrBuf err)
{
    FILE *file = fopen(report->manifest_path, "wb");
    if (file == 0) {
        SparkSetError(err.buf, err.cap, "cannot create compiled manifest '%s'", report->manifest_path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    const char *slash = strrchr(report->driver_path, '/');
    const char *driver_base = slash != 0 ? slash + 1 : report->driver_path;
    fprintf(file, "{\n  \"schema_version\": 3,\n  \"driver_abi_version\": %u,\n  \"model_id\": \"",
        SPARK_MODEL_DRIVER_ABI_VERSION);
    SparkPutJsonText(file, desc->model_id);
    fputs("\",\n  \"model_revision\": \"", file);
    SparkPutJsonText(file, desc->model_revision);
    fputs("\",\n  \"stage\": \"", file);
    SparkPutJsonText(file, image->stage->name);
    fputs("\",\n  \"target\": \"", file);
    SparkPutJsonText(file, image->stage->target);
    fprintf(file, "\",\n  \"model_description_sha256\": \"%s\",\n  \"compiled_program_sha256\": \"%s\",\n"
        "  \"driver_sha256\": \"%s\",\n  \"driver\": \"%s\",\n  \"modules\": ",
        desc->source_sha256, image->compiled_program_sha256, report->driver_sha256, driver_base);
    SparkStatus st = SparkWriteModuleEntries(file, image);
    if (st == SPARK_STATUS_OK) {
        fputs("\n}\n", file);
    }
    st = SparkFlushAndClose(file, st);
    if (st != SPARK_STATUS_OK) {
        unlink(report->manifest_path);
        SparkSetError(err.buf, err.cap, "cannot finalize compiled manifest '%s'", report->manifest_path);
    }
    return st;
}

typedef struct SparkPackageWorkspace {
    void *slab;
    SparkDriverBuildImage *stage_images;
    SparkDriverCompileReport *stage_reports;
    uint32_t stage_count;
} SparkPackageWorkspace;

static SparkStatus spark_pkg_workspace_create(uint32_t stage_count, SparkPackageWorkspace *ws)
{
    memset(ws, 0, sizeof(*ws));
    ws->stage_count = stage_count;
    size_t img_bytes = (size_t)stage_count * sizeof(SparkDriverBuildImage);
    size_t rep_bytes = (size_t)stage_count * sizeof(SparkDriverCompileReport);
    ws->slab = calloc(1u, img_bytes + rep_bytes);
    if (ws->slab == 0) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    uint8_t *base = (uint8_t *)ws->slab;
    ws->stage_images = (SparkDriverBuildImage *)(void *)base;
    ws->stage_reports = (SparkDriverCompileReport *)(void *)(base + img_bytes);
    return SPARK_STATUS_OK;
}

static void spark_pkg_workspace_destroy(SparkPackageWorkspace *ws)
{
    if (ws == 0 || ws->slab == 0) {
        return;
    }
    for (uint32_t i = 0u; i < ws->stage_count; ++i) {
        spark_build_image_destroy(&ws->stage_images[i]);
    }
    free(ws->slab);
    memset(ws, 0, sizeof(*ws));
}

static SparkStatus SparkWritePkgStageEntry(FILE *file, const SparkModelDescription *desc,
    const SparkPackageWorkspace *ws, uint32_t idx)
{
    const SparkModelStageDescription *stage = &desc->stages[idx];
    const SparkDriverCompileReport *rep = &ws->stage_reports[idx];
    fprintf(file, "    { \"stage_index\": %u, \"stage_name\": \"", idx);
    SparkPutJsonText(file, stage->name);
    fputs("\", \"target\": \"", file);
    SparkPutJsonText(file, stage->target);
    fprintf(file, "\", \"directory\": \"stages/stage_%03u\", \"driver\": \"stages/stage_%03u/%s\", "
        "\"link_units\": \"stages/stage_%03u/link_units\", \"program_count\": %u, \"operation_count\": %u, "
        "\"collected_link_unit_count\": %u, \"compiled_program_sha256\": \"%s\", \"driver_sha256\": \"%s\", "
        "\"modules\": ",
        idx, idx, SPARK_DRIVER_SHARED_OBJECT_NAME, idx, rep->program_count, rep->operation_count,
        rep->unique_link_unit_count, rep->compiled_program_sha256, rep->driver_sha256);
    SparkStatus st = SparkWriteModuleEntries(file, &ws->stage_images[idx]);
    if (st == SPARK_STATUS_OK) {
        fprintf(file, " }%s\n", (idx + 1u == desc->stage_count) ? "" : ",");
    }
    return st;
}

static SparkStatus SparkWritePackageBody(FILE *file, const char *desc_path, const SparkModelDescription *desc,
    const SparkPackageWorkspace *ws, const SparkModelPackageCompileReport *pkg_rep)
{
    fprintf(file, "{\n  \"schema_version\": %u,\n  \"model_id\": \"", SPARK_MODEL_PACKAGE_SCHEMA_VERSION);
    SparkPutJsonText(file, desc->model_id);
    fputs("\",\n  \"model_revision\": \"", file);
    SparkPutJsonText(file, desc->model_revision);
    fprintf(file, "\",\n  \"model_description_sha256\": \"%s\",\n  \"stage_count\": %u,\n"
        "  \"total_program_count\": %u,\n  \"total_operation_count\": %u,\n"
        "  \"total_collected_link_unit_count\": %u,\n  \"model_description\": ",
        desc->source_sha256, pkg_rep->stage_count, pkg_rep->total_program_count,
        pkg_rep->total_operation_count, pkg_rep->total_collected_link_unit_count);
    SparkStatus st = SparkStreamFileToManifest(desc_path, file);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    fputs(",\n  \"stages\": [\n", file);
    for (uint32_t i = 0u; i < desc->stage_count; ++i) {
        st = SparkWritePkgStageEntry(file, desc, ws, i);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    fputs("  ]\n}\n", file);
    return ferror(file) != 0 ? SPARK_STATUS_IO_ERROR : SPARK_STATUS_OK;
}

static SparkStatus SparkWritePackageManifest(const char *desc_path, const SparkModelDescription *desc,
    const SparkPackageWorkspace *ws, const SparkModelPackageCompileReport *pkg_rep, SparkErrBuf err)
{
    FILE *probe = fopen(desc_path, "rb");
    if (probe == 0) {
        SparkSetError(err.buf, err.cap, "cannot read model description '%s' for package manifest", desc_path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    fclose(probe);
    char tmp_path[SPARK_DRIVER_COMPILER_PATH_BYTES];
    int32_t nw = (int32_t)snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%" PRId64,
        pkg_rep->package_manifest_path, (int64_t)getpid());
    if (nw < 0 || (size_t)nw >= sizeof(tmp_path)) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    FILE *file = fopen(tmp_path, "wb");
    if (file == 0) {
        SparkSetError(err.buf, err.cap, "cannot create model package manifest '%s'", pkg_rep->package_manifest_path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    SparkStatus st = SparkWritePackageBody(file, desc_path, desc, ws, pkg_rep);
    st = SparkFlushAndClose(file, st);
    if (st != SPARK_STATUS_OK) {
        unlink(tmp_path);
        SparkSetError(err.buf, err.cap, "cannot finalize model package manifest '%s'", pkg_rep->package_manifest_path);
        return st;
    }
    if (rename(tmp_path, pkg_rep->package_manifest_path) != 0) {
        unlink(tmp_path);
        SparkSetError(err.buf, err.cap, "cannot activate model package manifest '%s'", pkg_rep->package_manifest_path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    return SPARK_STATUS_OK;
}

#endif
