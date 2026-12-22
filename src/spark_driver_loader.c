#include "sparkpipe/spark_driver_loader.h"
#include "sparkpipe/spark_error_site.h"

#include <dlfcn.h>
#include <inttypes.h>
#include <stdbool.h>
#include <string.h>

#include "spark_filesystem.h"
#include "sparkpipe/spark_sha256.h"

#define SPARK_MODEL_DRIVER_KNOWN_PROGRAM_FLAGS \
    (SPARK_MODEL_DRIVER_PROGRAM_FLAG_EXTERNAL_COMPLETION | \
     SPARK_MODEL_DRIVER_PROGRAM_FLAG_STREAM_ORDERED | \
     SPARK_MODEL_DRIVER_PROGRAM_FLAG_DRIVER_OWNS_RESIDENT_STATE | \
     SPARK_MODEL_DRIVER_PROGRAM_FLAG_DRIVER_OWNS_KV_CACHE | \
     SPARK_MODEL_DRIVER_PROGRAM_FLAG_JIT_KV_CACHE | \
     SPARK_MODEL_DRIVER_PROGRAM_FLAG_ZERO_COPY_NODE_CONTEXT | \
     SPARK_MODEL_DRIVER_PROGRAM_FLAG_PRIVATE_QUEUE_PRESSURE | \
     SPARK_MODEL_DRIVER_PROGRAM_FLAG_NO_HOST_STAGING | \
     SPARK_MODEL_DRIVER_PROGRAM_FLAG_FIXED_FIRMWARE | \
     SPARK_MODEL_DRIVER_PROGRAM_FLAG_VALIDATED_LATENCY | \
     SPARK_MODEL_DRIVER_PROGRAM_FLAG_CAPTURED_CUDA_GRAPH | \
     SPARK_MODEL_DRIVER_PROGRAM_FLAG_NO_DEVICE_MEMCPY | \
     SPARK_MODEL_DRIVER_PROGRAM_FLAG_DRIVER_PRIVATE_EXPERT_QUEUES | \
     SPARK_MODEL_DRIVER_PROGRAM_FLAG_STREAM_EVENT_DEPENDENCIES | \
     SPARK_MODEL_DRIVER_PROGRAM_FLAG_RESIDENCY_AFFINITY_REQUIRED | \
     SPARK_MODEL_DRIVER_PROGRAM_FLAG_BATCH_SHAPE_FIXED | \
     SPARK_MODEL_DRIVER_PROGRAM_FLAG_REQUIRES_HIDDEN_TRANSPORT | \
     SPARK_MODEL_DRIVER_PROGRAM_FLAG_NO_FILE_TRANSPORT | \
     SPARK_MODEL_DRIVER_PROGRAM_FLAG_NO_SHELL_TRANSPORT | \
     SPARK_MODEL_DRIVER_PROGRAM_FLAG_BULK_PREFILL)

typedef struct {
    char *buf;
    uint32_t cap;
} DlErr;

void SparkLoadedModelDriverReset(SparkLoadedModelDriver *driver)
{
    if (driver == 0) {
        return;
    }
    driver->dynamic_library = 0;
    driver->interface = 0;
}

static bool dl_text_valid(const char *text)
{
    return text != 0 && text[0] != '\0';
}

static bool dl_prog_header_ok(const SparkModelDriverProgramDescriptor *p)
{
    if (p->program_id == 0u || !dl_text_valid(p->name) || p->submit == 0) {
        return false;
    }
    if (p->max_inflight == 0u || p->reserved != 0u || p->profile == 0) {
        return false;
    }
    return (p->flags & ~SPARK_MODEL_DRIVER_KNOWN_PROGRAM_FLAGS) == 0u;
}

static bool dl_prog_profile_ok(const SparkModelDriverProgramDescriptor *p)
{
    const SparkModelDriverProgramProfile *prof = p->profile;
    uint32_t expected_flags =
        p->flags & ~SPARK_MODEL_DRIVER_PROGRAM_FLAG_EXTERNAL_COMPLETION;

    if (prof->descriptor_bytes < sizeof(*prof) || prof->reserved != 0u) {
        return false;
    }
    if (prof->max_inflight != p->max_inflight || prof->profile_flags != expected_flags) {
        return false;
    }
    return (prof->profile_flags & ~SPARK_MODEL_DRIVER_KNOWN_PROGRAM_FLAGS) == 0u;
}

static SparkStatus dl_validate_prog(const SparkModelDriverProgramDescriptor *program,
    uint32_t index, const DlErr *err)
{
    const SparkModelDriverProgramProfile *profile;

    if (!dl_prog_header_ok(program)) {
        SparkSetError(err->buf, err->cap, "driver program descriptor %" PRIu32 " is invalid", index);
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    }
    if (!dl_prog_profile_ok(program)) {
        SparkSetError(err->buf, err->cap,
            "driver program profile %" PRIu32 " is inconsistent with its descriptor", index);
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    }
    profile = program->profile;
    if ((program->flags & SPARK_MODEL_DRIVER_PROGRAM_FLAG_NO_HOST_STAGING) != 0u &&
        profile->host_staging_bytes_per_submit_ceiling != 0u) {
        SparkSetError(err->buf, err->cap,
            "driver program '%s' claims no host staging but reports a nonzero staging ceiling",
            program->name);
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    }
    if ((program->flags & SPARK_MODEL_DRIVER_PROGRAM_FLAG_NO_DEVICE_MEMCPY) != 0u &&
        profile->device_memcpy_bytes_per_submit_ceiling != 0u) {
        SparkSetError(err->buf, err->cap,
            "driver program '%s' claims no device memcpy but reports a nonzero memcpy ceiling",
            program->name);
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    }
    if ((program->flags & SPARK_MODEL_DRIVER_PROGRAM_FLAG_VALIDATED_LATENCY) != 0u &&
        profile->validated_latency_ns == 0u) {
        SparkSetError(err->buf, err->cap,
            "driver program '%s' claims validated latency without a validated latency value",
            program->name);
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    }
    if ((program->flags & SPARK_MODEL_DRIVER_PROGRAM_FLAG_PRIVATE_QUEUE_PRESSURE) != 0u &&
        profile->private_queue_count == 0u) {
        SparkSetError(err->buf, err->cap,
            "driver program '%s' claims private queue pressure without private queues",
            program->name);
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    }
    return SPARK_STATUS_OK;
}

static bool dl_iface_ok(const SparkModelDriverInterface *iface)
{
    if (iface == 0 || iface->abi_version != SPARK_MODEL_DRIVER_ABI_VERSION) {
        return false;
    }
    if (iface->interface_bytes < sizeof(*iface) || iface->descriptor == 0) {
        return false;
    }
    if (iface->create == 0 || iface->destroy == 0) {
        return false;
    }
    return iface->admit != 0 && iface->snapshot != 0;
}

static bool dl_desc_ok(const SparkModelDriverDescriptor *desc)
{
    if (desc->abi_version != SPARK_MODEL_DRIVER_ABI_VERSION ||
        desc->descriptor_bytes < sizeof(*desc)) {
        return false;
    }
    if (!dl_text_valid(desc->model_id) || !dl_text_valid(desc->model_revision) ||
        !dl_text_valid(desc->stage_name) || !dl_text_valid(desc->target)) {
        return false;
    }
    if (!SparkSha256HexIsValid(desc->model_description_sha256) ||
        !SparkSha256HexIsValid(desc->compiled_program_sha256)) {
        return false;
    }
    return desc->program_count != 0u && desc->module_instance_count != 0u && desc->programs != 0;
}

static bool dl_has_dup_prog(const SparkModelDriverDescriptor *desc, uint32_t idx)
{
    const SparkModelDriverProgramDescriptor *cur = &desc->programs[idx];
    uint32_t prev;

    for (prev = 0u; prev < idx; ++prev) {
        const SparkModelDriverProgramDescriptor *other = &desc->programs[prev];
        if (other->program_id == cur->program_id || strcmp(other->name, cur->name) == 0) {
            return true;
        }
    }
    return false;
}

static SparkStatus dl_validate_iface(const SparkModelDriverInterface *iface,
    const char *expected_target, const DlErr *err)
{
    const SparkModelDriverDescriptor *desc;
    uint32_t i;

    if (!dl_iface_ok(iface)) {
        SparkSetError(err->buf, err->cap, "model driver interface ABI is invalid");
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    }
    desc = iface->descriptor;
    if (!dl_desc_ok(desc)) {
        SparkSetError(err->buf, err->cap, "model driver descriptor ABI is invalid");
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    }
    if (expected_target != 0 && expected_target[0] != '\0' &&
        strcmp(desc->target, expected_target) != 0) {
        SparkSetError(err->buf, err->cap, "driver target '%s' does not match node target '%s'",
            desc->target, expected_target);
        SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
    }
    for (i = 0u; i < desc->program_count; ++i) {
        SparkStatus status = dl_validate_prog(&desc->programs[i], i, err);
        if (status != SPARK_STATUS_OK) {
            return status;
        }
        if (dl_has_dup_prog(desc, i)) {
            SparkSetError(err->buf, err->cap, "driver contains duplicate program descriptors");
            SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
        }
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkLoadModelDriver(const char *driver_path, const char *expected_target,
    SparkLoadedModelDriver *driver, char *error_buffer, uint32_t error_buffer_bytes)
{
    void *dynamic_library;
    SparkModelDriverGetInterfaceFunction get_interface;
    const SparkModelDriverInterface *interface;
    const char *dynamic_error;
    DlErr err = {error_buffer, error_buffer_bytes};
    SparkStatus status;

    if (driver_path == 0 || driver_path[0] == '\0' || driver == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (error_buffer != 0 && error_buffer_bytes != 0u) {
        error_buffer[0] = '\0';
    }
    if (driver->dynamic_library != 0 || driver->interface != 0) {
        SparkSetError(err.buf, err.cap, "model driver destination must be reset before loading");
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }

    dlerror();
    dynamic_library = dlopen(driver_path, RTLD_NOW | RTLD_LOCAL);
    if (dynamic_library == 0) {
        dynamic_error = dlerror();
        SparkSetError(err.buf, err.cap, "cannot load model driver '%s': %s", driver_path,
            dynamic_error != 0 ? dynamic_error : "unknown loader error");
        SPARK_FAIL(SPARK_STATUS_DRIVER_LOAD_ERROR);
    }

    dlerror();
    *(void **)(&get_interface) = dlsym(dynamic_library, SPARK_MODEL_DRIVER_INTERFACE_SYMBOL);
    dynamic_error = dlerror();
    if (dynamic_error != 0 || get_interface == 0) {
        SparkSetError(err.buf, err.cap, "driver '%s' does not export %s", driver_path,
            SPARK_MODEL_DRIVER_INTERFACE_SYMBOL);
        dlclose(dynamic_library);
        SPARK_FAIL(SPARK_STATUS_DRIVER_LOAD_ERROR);
    }

    interface = get_interface();
    status = dl_validate_iface(interface, expected_target, &err);
    if (status != SPARK_STATUS_OK) {
        dlclose(dynamic_library);
        return status;
    }

    driver->dynamic_library = dynamic_library;
    driver->interface = interface;
    return SPARK_STATUS_OK;
}

void SparkUnloadModelDriver(SparkLoadedModelDriver *driver)
{
    if (driver == 0) {
        return;
    }
    if (driver->dynamic_library != 0) {
        dlclose(driver->dynamic_library);
    }
    SparkLoadedModelDriverReset(driver);
}

const SparkModelDriverProgramDescriptor *SparkFindLoadedModelDriverProgram(
    const SparkLoadedModelDriver *driver, const char *program_name)
{
    uint32_t i;

    if (driver == 0 || driver->interface == 0 || driver->interface->descriptor == 0 ||
        program_name == 0) {
        return 0;
    }
    for (i = 0u; i < driver->interface->descriptor->program_count; ++i) {
        const SparkModelDriverProgramDescriptor *program = &driver->interface->descriptor->programs[i];
        if (strcmp(program->name, program_name) == 0) {
            return program;
        }
    }
    return 0;
}
