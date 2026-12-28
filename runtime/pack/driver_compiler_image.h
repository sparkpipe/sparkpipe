#ifndef SPARKPIPE_DRIVER_COMPILER_IMAGE_H
#define SPARKPIPE_DRIVER_COMPILER_IMAGE_H

#include "sparkpipe/spark_driver_compiler.h"
#include "sparkpipe/spark_error_site.h"

#include <dirent.h>
#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "spark_filesystem.h"
#include "sparkpipe/spark_model_description.h"
#include "sparkpipe/spark_model_driver.h"
#include "sparkpipe/spark_module_abi.h"
#include "sparkpipe/spark_module_library.h"

#define SPARK_DRIVER_GENERATED_SOURCE_NAME "spark_model_driver_generated.c"
#define SPARK_DRIVER_SHARED_OBJECT_NAME "model_driver.so"
#define SPARK_DRIVER_MANIFEST_NAME "compiled_manifest.json"
#define SPARK_DRIVER_LINK_UNIT_DIRECTORY_NAME "link_units"
#define SPARK_MODEL_PACKAGE_MANIFEST_NAME "model_package.json"
#define SPARK_MODEL_PACKAGE_STAGE_DIRECTORY_NAME "stages"
#define SPARK_MODEL_PACKAGE_SCHEMA_VERSION 3u
#define SPARK_DRIVER_GENERATOR_ID "sparkpipe.driver.generator.v4"
#define SPARK_DRIVER_LINK_BASE "-std=c11;-O3;-fPIC;-fvisibility=hidden;-fno-semantic-interposition;"
#if defined(__APPLE__)
#define SPARK_DRIVER_FIXED_LINK_CONTRACT \
    SPARK_DRIVER_LINK_BASE "-dynamiclib;-Wl,-undefined,error;-Wl,-exported_symbol,_SparkModelDriverGetInterface"
#else
#define SPARK_DRIVER_FIXED_LINK_CONTRACT \
    SPARK_DRIVER_LINK_BASE "-shared;-Wl,-z,defs;-Wl,-O1;-Wl,--exclude-libs,ALL;-Wl,-rpath,$ORIGIN/runtime_libs"
#endif

typedef struct SparkErrBuf {
    char *buf;
    uint32_t cap;
} SparkErrBuf;

typedef struct SparkDriverBuildOperation {
    const SparkModelProgramDescription *program;
    const SparkModelOperationDescription *operation;
    SparkModuleArtifact artifact;
    uint32_t operation_index;
} SparkDriverBuildOperation;

typedef struct SparkDriverLinkUnit {
    const char *source_path, *sha256;
    SparkModuleLinkUnitKind kind;
    char staged_path[SPARK_DRIVER_COMPILER_PATH_BYTES];
} SparkDriverLinkUnit;

typedef struct SparkDriverBuildImage {
    const SparkModelStageDescription *stage;
    void *slab;
    SparkDriverBuildOperation *operations;
    SparkDriverLinkUnit *link_units;
    char **compiler_argv;
    uint32_t operation_count, unique_link_unit_count, argv_capacity;
    char compiled_program_sha256[SPARK_SHA256_HEX_BYTES];
} SparkDriverBuildImage;

static void SparkDriverImageReset(SparkDriverBuildImage *image)
{
    if (image == 0) {
        return;
    }
    memset(image, 0, sizeof(*image));
}

static void spark_build_image_destroy(SparkDriverBuildImage *image)
{
    if (image == 0) {
        return;
    }
    free(image->slab);
    SparkDriverImageReset(image);
}

static uint32_t SparkCountStageOps(const SparkModelStageDescription *stage)
{
    uint32_t total = 0u;
    for (uint32_t i = 0u; i < stage->program_count; ++i) {
        uint32_t count = stage->programs[i].operation_count;
        if (UINT32_MAX - total < count) {
            return UINT32_MAX;
        }
        total += count;
    }
    return total;
}

static SparkStatus spark_build_image_create(const SparkModelStageDescription *stage,
    uint32_t extra_arg_count, SparkDriverBuildImage *image, SparkErrBuf err)
{
    SparkDriverImageReset(image);
    image->stage = stage;
    image->operation_count = SparkCountStageOps(stage);
    if (image->operation_count == 0u || image->operation_count == UINT32_MAX) {
        SparkSetError(err.buf, err.cap, "stage '%s' has an invalid operation count", stage->name);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    if (UINT32_MAX - 18u < extra_arg_count || UINT32_MAX - (18u + extra_arg_count) < image->operation_count) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    image->argv_capacity = 18u + extra_arg_count + image->operation_count;
    size_t ops_bytes = (size_t)image->operation_count * sizeof(SparkDriverBuildOperation);
    size_t units_bytes = (size_t)image->operation_count * sizeof(SparkDriverLinkUnit);
    size_t argv_bytes = (size_t)image->argv_capacity * sizeof(char *);
    size_t align = sizeof(void *);
    ops_bytes = (ops_bytes + (align - 1u)) & ~(align - 1u);
    units_bytes = (units_bytes + (align - 1u)) & ~(align - 1u);
    image->slab = calloc(1u, ops_bytes + units_bytes + argv_bytes);
    if (image->slab == 0) {
        SparkDriverImageReset(image);
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    uint8_t *base = (uint8_t *)image->slab;
    image->operations = (SparkDriverBuildOperation *)(void *)base;
    image->link_units = (SparkDriverLinkUnit *)(void *)(base + ops_bytes);
    image->compiler_argv = (char **)(void *)(base + ops_bytes + units_bytes);
    return SPARK_STATUS_OK;
}

static SparkStatus SparkAddUniqueLinkUnit(SparkDriverBuildImage *image, const SparkModuleArtifact *artifact)
{
    for (uint32_t i = 0u; i < image->unique_link_unit_count; ++i) {
        const SparkDriverLinkUnit *unit = &image->link_units[i];
        if (strcmp(unit->sha256, artifact->artifact_sha256) == 0) {
            if (strcmp(unit->source_path, artifact->link_unit_path) != 0 || unit->kind != artifact->link_unit_kind) {
                SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
            }
            return SPARK_STATUS_OK;
        }
    }
    SparkDriverLinkUnit *dst = &image->link_units[image->unique_link_unit_count];
    dst->source_path = artifact->link_unit_path;
    dst->sha256 = artifact->artifact_sha256;
    dst->kind = artifact->link_unit_kind;
    image->unique_link_unit_count += 1u;
    return SPARK_STATUS_OK;
}

static void SparkHashTextField(SparkSha256Context *ctx, const char *text)
{
    static const uint8_t kTerminator = 0u;
    const char *val = text != 0 ? text : "";
    SparkSha256Update(ctx, val, strlen(val));
    SparkSha256Update(ctx, &kTerminator, sizeof(kTerminator));
}

static void SparkHashU32Field(SparkSha256Context *ctx, uint32_t value)
{
    uint8_t raw[sizeof(uint32_t)];
    raw[0] = (uint8_t)(value >> 24u);
    raw[1] = (uint8_t)(value >> 16u);
    raw[2] = (uint8_t)(value >> 8u);
    raw[3] = (uint8_t)value;
    SparkSha256Update(ctx, raw, sizeof(raw));
}

static void SparkHashU64Field(SparkSha256Context *ctx, uint64_t value)
{
    uint8_t raw[sizeof(uint64_t)];
    for (uint32_t i = 0u; i < (uint32_t)sizeof(raw); ++i) {
        uint32_t shift = (((uint32_t)sizeof(raw) - 1u) - i) * 8u;
        raw[i] = (uint8_t)(value >> shift);
    }
    SparkSha256Update(ctx, raw, sizeof(raw));
}

static void SparkHashBuildOp(SparkSha256Context *ctx, const SparkDriverBuildOperation *op)
{
    const SparkModelProgramDescription *prog = op->program;
    const SparkModelProgramSchedulingDescription *sched = &prog->scheduling;
    SparkHashTextField(ctx, prog->name);
    SparkHashU32Field(ctx, prog->program_id);
    SparkHashU32Field(ctx, prog->max_inflight);
    SparkHashU32Field(ctx, (uint32_t)prog->completion_mode);
    SparkHashU32Field(ctx, sched->flags);
    SparkHashU32Field(ctx, sched->max_active_slots);
    SparkHashU32Field(ctx, sched->max_new_tokens);
    SparkHashU32Field(ctx, sched->max_resident_sequences);
    SparkHashU64Field(ctx, sched->max_sequence_tokens);
    SparkHashU64Field(ctx, sched->target_latency_ns);
    SparkHashU64Field(ctx, sched->validated_latency_ns);
    SparkHashU64Field(ctx, sched->resident_weight_bytes);
    SparkHashU64Field(ctx, sched->resident_kv_bytes);
    SparkHashU64Field(ctx, sched->static_workspace_bytes);
    SparkHashU64Field(ctx, sched->device_memcpy_bytes_per_submit_ceiling);
    SparkHashU64Field(ctx, sched->host_staging_bytes_per_submit_ceiling);
    SparkHashU32Field(ctx, sched->private_queue_count);
    SparkHashTextField(ctx, op->operation->name);
    SparkHashTextField(ctx, op->operation->module_id);
    SparkHashTextField(ctx, op->artifact.target);
    SparkHashTextField(ctx, op->artifact.artifact_sha256);
    SparkHashU32Field(ctx, (uint32_t)op->artifact.link_unit_kind);
    SparkHashU32Field(ctx, op->artifact.module_abi_version);
    SparkHashTextField(ctx, op->artifact.validation_recipe);
    SparkHashTextField(ctx, op->artifact.initialize_symbol);
    SparkHashTextField(ctx, op->artifact.execute_symbol);
    SparkHashTextField(ctx, op->artifact.admit_symbol);
    SparkHashTextField(ctx, op->artifact.snapshot_symbol);
    SparkHashTextField(ctx, op->artifact.destroy_symbol);
    SparkHashU32Field(ctx, op->operation->configuration_json_bytes);
    SparkSha256Update(ctx, op->operation->configuration_json, op->operation->configuration_json_bytes);
}

static SparkStatus SparkComputeProgramHash(const SparkDriverCompileRequest *request,
    const SparkModelDescription *description, SparkDriverBuildImage *image)
{
    SparkSha256Context ctx;
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
    SparkSha256Initialize(&ctx);
    SparkHashTextField(&ctx, SPARK_DRIVER_GENERATOR_ID);
    SparkHashTextField(&ctx, SPARK_DRIVER_FIXED_LINK_CONTRACT);
    SparkHashU32Field(&ctx, SPARK_MODEL_DRIVER_ABI_VERSION);
    SparkHashU32Field(&ctx, SPARK_FIRMWARE_MODULE_ABI_VERSION);
    SparkHashTextField(&ctx, request->compiler_path);
    SparkHashTextField(&ctx, request->sparkpipe_include_directory);
    SparkHashU32Field(&ctx, request->extra_compiler_argument_count);
    for (uint32_t i = 0u; i < request->extra_compiler_argument_count; ++i) {
        SparkHashTextField(&ctx, request->extra_compiler_arguments[i]);
    }
    SparkHashTextField(&ctx, description->source_sha256);
    SparkHashTextField(&ctx, description->model_id);
    SparkHashTextField(&ctx, description->model_revision);
    SparkHashTextField(&ctx, image->stage->name);
    SparkHashTextField(&ctx, image->stage->target);
    for (uint32_t i = 0u; i < image->operation_count; ++i) {
        SparkHashBuildOp(&ctx, &image->operations[i]);
    }
    SparkSha256Finalize(&ctx, digest);
    SparkSha256DigestToHex(digest, image->compiled_program_sha256);
    return SPARK_STATUS_OK;
}

static const SparkModuleArtifact *SparkFindResolvedModule(const SparkDriverBuildImage *image,
    uint32_t resolved_count, const char *module_id)
{
    for (uint32_t i = 0u; i < resolved_count; ++i) {
        if (strcmp(image->operations[i].operation->module_id, module_id) == 0) {
            return &image->operations[i].artifact;
        }
    }
    return 0;
}

static SparkStatus SparkResolveSingleOp(SparkDriverBuildImage *image, const char *library_root,
    uint32_t flat_idx, SparkErrBuf err)
{
    SparkDriverBuildOperation *op = &image->operations[flat_idx];
    const SparkModuleArtifact *cached = SparkFindResolvedModule(image, flat_idx, op->operation->module_id);
    if (cached != 0) {
        op->artifact = *cached;
    } else {
        SparkStatus st = SparkResolveValidatedModule(
            library_root, op->operation->module_id, image->stage->target, &op->artifact, err.buf, err.cap);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    if (op->artifact.module_abi_version != SPARK_FIRMWARE_MODULE_ABI_VERSION) {
        SparkSetError(err.buf, err.cap, "module '%s' ABI %u does not match firmware module ABI %u",
            op->operation->module_id, op->artifact.module_abi_version, SPARK_FIRMWARE_MODULE_ABI_VERSION);
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    }
    SparkStatus st = SparkAddUniqueLinkUnit(image, &op->artifact);
    if (st != SPARK_STATUS_OK) {
        SparkSetError(err.buf, err.cap, "cannot collect module link unit '%s'", op->operation->module_id);
    }
    return st;
}

static SparkStatus SparkResolveProgramOps(SparkDriverBuildImage *image,
    const SparkModelProgramDescription *program, const char *library_root, uint32_t *flat_idx, SparkErrBuf err)
{
    if (program->completion_mode == SPARK_MODEL_PROGRAM_COMPLETION_EXTERNAL && program->operation_count != 1u) {
        SparkSetError(err.buf, err.cap,
            "program '%s' uses external completion with %u operations; "
            "external completion requires exactly one owner operation",
            program->name, program->operation_count);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    for (uint32_t i = 0u; i < program->operation_count; ++i) {
        SparkDriverBuildOperation *op = &image->operations[*flat_idx];
        op->program = program;
        op->operation = &program->operations[i];
        op->operation_index = *flat_idx;
        SparkStatus st = SparkResolveSingleOp(image, library_root, *flat_idx, err);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
        *flat_idx += 1u;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus SparkResolveBuildImage(const SparkModelStageDescription *stage,
    const SparkDriverCompileRequest *request, SparkDriverBuildImage *image, SparkErrBuf err)
{
    SparkStatus st = spark_build_image_create(stage, request->extra_compiler_argument_count, image, err);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    uint32_t flat_idx = 0u;
    for (uint32_t p = 0u; p < stage->program_count; ++p) {
        st = SparkResolveProgramOps(image, &stage->programs[p], request->module_library_root, &flat_idx, err);
        if (st != SPARK_STATUS_OK) {
            spark_build_image_destroy(image);
            return st;
        }
    }
    return SPARK_STATUS_OK;
}

#endif
