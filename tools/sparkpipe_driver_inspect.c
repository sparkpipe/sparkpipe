#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "sparkpipe/spark_driver_loader.h"

static void SparkPrintUsage(const char *program_name)
{
    fprintf(stderr, "usage: %s DRIVER_SO [EXPECTED_TARGET]\n", program_name);
}

static void spark_print_program(const SparkModelDriverProgramDescriptor *program)
{
    const SparkModelDriverProgramProfile *p = program->profile;
    const char *comp = (program->flags & SPARK_MODEL_DRIVER_PROGRAM_FLAG_EXTERNAL_COMPLETION) != 0u
        ? "external" : "submit_return";
    uint32_t slots = p != 0 ? p->max_active_slots : 0u;
    uint32_t new_tok = p != 0 ? p->max_new_tokens : 0u;
    uint32_t res_seq = p != 0 ? p->max_resident_sequences : 0u;
    uint64_t max_seq = p != 0 ? p->max_sequence_tokens : 0u;
    uint64_t tgt_ns = p != 0 ? p->target_latency_ns : 0u;
    uint64_t val_ns = p != 0 ? p->validated_latency_ns : 0u;
    uint64_t dev_ceil = p != 0 ? p->device_memcpy_bytes_per_submit_ceiling : 0u;
    uint64_t host_ceil = p != 0 ? p->host_staging_bytes_per_submit_ceiling : 0u;
    uint32_t queues = p != 0 ? p->private_queue_count : 0u;

    printf(
        "program id=%" PRIu32 " name=%s max_inflight=%" PRIu32 " completion=%s flags=0x%08" PRIx32
        " max_active_slots=%" PRIu32 " max_new_tokens=%" PRIu32 " resident_sequences=%" PRIu32
        " max_sequence_tokens=%" PRIu64 " target_latency_ns=%" PRIu64 " validated_latency_ns=%" PRIu64
        " device_memcpy_ceiling=%" PRIu64 " host_staging_ceiling=%" PRIu64 " private_queues=%" PRIu32 "\n",
        program->program_id, program->name, program->max_inflight, comp, program->flags,
        slots, new_tok, res_seq, max_seq, tgt_ns, val_ns, dev_ceil, host_ceil, queues);
}

int main(int argument_count, char **arguments)
{
    SparkLoadedModelDriver driver;
    const SparkModelDriverDescriptor *descriptor;
    const char *expected_target;
    char error_buffer[1024];
    uint32_t program_index;
    SparkStatus status;

    if (argument_count < 2 || argument_count > 3) {
        SparkPrintUsage(arguments[0]);
        return 2;
    }
    expected_target = argument_count == 3 ? arguments[2] : 0;
    SparkLoadedModelDriverReset(&driver);
    status = SparkLoadModelDriver(arguments[1], expected_target, &driver, error_buffer, sizeof(error_buffer));
    if (status != SPARK_STATUS_OK) {
        fprintf(stderr, "driver load failed: %s: %s\n", SparkStatusToString(status), error_buffer);
        return 1;
    }
    descriptor = driver.interface->descriptor;
    printf(
        "model=%s revision=%s stage=%s target=%s programs=%" PRIu32 " modules=%" PRIu32
        " model_sha256=%s compiled_program_sha256=%s\n",
        descriptor->model_id, descriptor->model_revision, descriptor->stage_name, descriptor->target,
        descriptor->program_count, descriptor->module_instance_count,
        descriptor->model_description_sha256, descriptor->compiled_program_sha256);
    for (program_index = 0u; program_index < descriptor->program_count; ++program_index) {
        spark_print_program(&descriptor->programs[program_index]);
    }
    SparkUnloadModelDriver(&driver);
    return 0;
}
