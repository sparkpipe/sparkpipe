#ifndef SPARKPIPE_DRIVER_COMPILER_CODEGEN_H
#define SPARKPIPE_DRIVER_COMPILER_CODEGEN_H

#include "driver_compiler_image.h"

static const char *SparkEscapeCChar(uint8_t ch)
{
    if (ch == (uint8_t)'"') {
        return "\\\"";
    }
    if (ch == (uint8_t)'\\') {
        return "\\\\";
    }
    if (ch == (uint8_t)'\n') {
        return "\\n";
    }
    if (ch == (uint8_t)'\r') {
        return "\\r";
    }
    if (ch == (uint8_t)'\t') {
        return "\\t";
    }
    if (ch == (uint8_t)'\b') {
        return "\\b";
    }
    if (ch == (uint8_t)'\f') {
        return "\\f";
    }
    return 0;
}

static void SparkWriteCLiteral(FILE *file, const char *text, size_t text_bytes)
{
    fputc('"', file);
    for (size_t i = 0u; i < text_bytes; ++i) {
        uint8_t ch = (uint8_t)text[i];
        const char *esc = SparkEscapeCChar(ch);
        if (esc != 0) {
            fputs(esc, file);
        } else if (ch >= 0x20u && ch <= 0x7eu) {
            fputc((int32_t)ch, file);
        } else {
            fprintf(file, "\\%03o", (uint32_t)ch);
        }
    }
    fputc('"', file);
}

static void SparkWriteExterns(FILE *file, const SparkDriverBuildImage *image)
{
    fputs("#if defined(_WIN32)\n#define SPARK_GENERATED_MODULE_HIDDEN\n#else\n"
          "#define SPARK_GENERATED_MODULE_HIDDEN __attribute__((visibility(\"hidden\")))\n#endif\n\n", file);
    for (uint32_t i = 0u; i < image->operation_count; ++i) {
        const SparkModuleArtifact *art = &image->operations[i].artifact;
        if (art->initialize_symbol[0] != '\0') {
            fprintf(file, "extern SPARK_GENERATED_MODULE_HIDDEN SparkStatus %s("
                "const SparkFirmwareModuleConfiguration *, const SparkFirmwareModuleHostServices *, void **);\n",
                art->initialize_symbol);
        }
        fprintf(file, "extern SPARK_GENERATED_MODULE_HIDDEN SparkStatus %s(void *, SparkModelDriverFrame *);\n",
            art->execute_symbol);
        if (art->admit_symbol[0] != '\0') {
            fprintf(file, "extern SPARK_GENERATED_MODULE_HIDDEN SparkStatus %s("
                "void *, const SparkModelDriverAdmissionRequest *, SparkModelDriverAdmissionDecision *);\n",
                art->admit_symbol);
        }
        if (art->snapshot_symbol[0] != '\0') {
            fprintf(file, "extern SPARK_GENERATED_MODULE_HIDDEN SparkStatus %s("
                "void *, uint32_t, SparkModelDriverRuntimeSnapshot *);\n", art->snapshot_symbol);
        }
        if (art->destroy_symbol[0] != '\0') {
            fprintf(file, "extern SPARK_GENERATED_MODULE_HIDDEN void %s(void *);\n", art->destroy_symbol);
        }
    }
    fputs("\n#undef SPARK_GENERATED_MODULE_HIDDEN\n\n", file);
}

static void SparkWriteConfigurations(FILE *file, const SparkModelDescription *desc, const SparkDriverBuildImage *image)
{
    for (uint32_t i = 0u; i < image->operation_count; ++i) {
        const SparkDriverBuildOperation *op = &image->operations[i];
        fprintf(file, "static const char SparkGeneratedConfigurationJson_%u[] = ", i);
        SparkWriteCLiteral(file, op->operation->configuration_json, op->operation->configuration_json_bytes);
        fprintf(file, ";\nstatic const SparkFirmwareModuleConfiguration SparkGeneratedConfiguration_%u =\n{\n"
            "    .abi_version = SPARK_FIRMWARE_MODULE_ABI_VERSION,\n"
            "    .descriptor_bytes = sizeof(SparkFirmwareModuleConfiguration),\n"
            "    .operation_index = %uu,\n    .reserved0 = 0u,\n    .model_id = ", i, i);
        SparkWriteCLiteral(file, desc->model_id, strlen(desc->model_id));
        fputs(",\n    .model_revision = ", file);
        SparkWriteCLiteral(file, desc->model_revision, strlen(desc->model_revision));
        fputs(",\n    .stage_name = ", file);
        SparkWriteCLiteral(file, image->stage->name, strlen(image->stage->name));
        fputs(",\n    .program_name = ", file);
        SparkWriteCLiteral(file, op->program->name, strlen(op->program->name));
        fputs(",\n    .operation_name = ", file);
        SparkWriteCLiteral(file, op->operation->name, strlen(op->operation->name));
        fprintf(file, ",\n    .configuration_json = SparkGeneratedConfigurationJson_%u,\n"
            "    .configuration_json_bytes = %uu,\n    .reserved1 = 0u,\n"
            "    .validated_artifact_sha256 = \"%s\"\n};\n\n",
            i, op->operation->configuration_json_bytes, op->artifact.artifact_sha256);
    }
}

static void SparkWriteInstanceAndDestroy(FILE *file, const SparkDriverBuildImage *image)
{
    fputs("typedef struct SparkGeneratedDriverInstance\n{\n"
          "    SparkModelDriverCompletionFunction completion_function;\n"
          "    void *completion_context;\n"
          "    SparkFirmwareModuleHostServices host_services;\n", file);
    for (uint32_t i = 0u; i < image->operation_count; ++i) {
        fprintf(file, "    void *operation_%u_state;\n", i);
    }
    fputs("} SparkGeneratedDriverInstance;\n\n"
          "static void SparkGeneratedDriverDestroy(void *driver_instance);\n\n", file);
}

static void SparkWriteDestroyFn(FILE *file, const SparkDriverBuildImage *image)
{
    fputs("static void SparkGeneratedDriverDestroy(void *driver_instance)\n{\n"
          "    SparkGeneratedDriverInstance *instance;\n\n"
          "    instance = (SparkGeneratedDriverInstance *)driver_instance;\n"
          "    if (instance == 0)\n    {\n        return;\n    }\n", file);
    uint32_t rev = image->operation_count;
    while (rev != 0u) {
        uint32_t idx = rev - 1u;
        const SparkModuleArtifact *art = &image->operations[idx].artifact;
        if (art->destroy_symbol[0] != '\0') {
            fprintf(file, "    if (instance->operation_%u_state != 0)\n    {\n"
                "        %s(instance->operation_%u_state);\n    }\n", idx, art->destroy_symbol, idx);
        }
        rev -= 1u;
    }
    fputs("    free(instance);\n}\n\n", file);
}

static bool SparkStageNeedsExtCompletion(const SparkModelStageDescription *stage)
{
    for (uint32_t i = 0u; i < stage->program_count; ++i) {
        if (stage->programs[i].completion_mode == SPARK_MODEL_PROGRAM_COMPLETION_EXTERNAL) {
            return true;
        }
    }
    return false;
}

static void SparkWriteCreateFn(FILE *file, const SparkDriverBuildImage *image)
{
    fputs("static SparkStatus SparkGeneratedDriverCreate("
          "const SparkModelDriverCreateRequest *request, void **driver_instance)\n{\n"
          "    SparkGeneratedDriverInstance *instance;\n    SparkStatus status;\n\n"
          "    if (driver_instance == 0 || SparkModelDriverCreateRequestIsValid(request) == 0u)\n"
          "    {\n        return SPARK_STATUS_INVALID_ARGUMENT;\n    }\n", file);
    if (SparkStageNeedsExtCompletion(image->stage)) {
        fputs("    if (request->completion_function == 0)\n"
              "    {\n        return SPARK_STATUS_INVALID_ARGUMENT;\n    }\n", file);
    }
    fputs("    *driver_instance = 0;\n"
          "    instance = (SparkGeneratedDriverInstance *)calloc(1u, sizeof(*instance));\n"
          "    if (instance == 0)\n    {\n        return SPARK_STATUS_INTERNAL_ERROR;\n    }\n"
          "    instance->completion_function = request->completion_function;\n"
          "    instance->completion_context = request->completion_context;\n"
          "    instance->host_services.abi_version = SPARK_FIRMWARE_MODULE_HOST_SERVICES_ABI_VERSION;\n"
          "    instance->host_services.descriptor_bytes = sizeof(instance->host_services);\n"
          "    instance->host_services.completion_function = request->completion_function;\n"
          "    instance->host_services.completion_context = request->completion_context;\n"
          "    instance->host_services.wake_function = request->wake_function;\n"
          "    instance->host_services.wake_context = request->wake_context;\n"
          "    instance->host_services.node_id = request->node_id;\n"
          "    instance->host_services.node_target = request->node_target;\n"
          "    instance->host_services.node_context = request->node_context;\n"
          "    instance->host_services.kv_logical_page_capacity = request->kv_logical_page_capacity;\n"
          "    instance->host_services.kv_physical_page_capacity = request->kv_physical_page_capacity;\n"
          "    instance->host_services.kv_backing_directory = request->kv_backing_directory;\n"
          "    instance->host_services.kv_backing_maximum_bytes = request->kv_backing_maximum_bytes;\n"
          "    instance->host_services.kv_snapshot_directory = request->kv_snapshot_directory;\n"
          "    instance->host_services.kv_snapshot_maximum_bytes = request->kv_snapshot_maximum_bytes;\n"
          "    instance->host_services.execution_stream = request->execution_stream;\n"
          "    status = SPARK_STATUS_OK;\n", file);
    for (uint32_t i = 0u; i < image->operation_count; ++i) {
        const SparkModuleArtifact *art = &image->operations[i].artifact;
        if (art->initialize_symbol[0] != '\0') {
            fprintf(file, "    status = %s(&SparkGeneratedConfiguration_%u, "
                "&instance->host_services, &instance->operation_%u_state);\n"
                "    if (status != SPARK_STATUS_OK)\n    {\n"
                "        SparkGeneratedDriverDestroy(instance);\n        return status;\n    }\n",
                art->initialize_symbol, i, i);
        }
    }
    fputs("    *driver_instance = instance;\n    return SPARK_STATUS_OK;\n}\n\n", file);
}

static uint32_t SparkFindProgramStart(const SparkDriverBuildImage *image, const SparkModelProgramDescription *prog)
{
    for (uint32_t i = 0u; i < image->operation_count; ++i) {
        if (image->operations[i].program == prog) {
            return i;
        }
    }
    return image->operation_count;
}

static void SparkWriteProgramFn(FILE *file, const SparkDriverBuildImage *image, uint32_t prog_idx)
{
    const SparkModelProgramDescription *prog = &image->stage->programs[prog_idx];
    uint32_t start = SparkFindProgramStart(image, prog);
    fprintf(file, "static SparkStatus SparkGeneratedSubmitProgram_%u("
        "void *driver_instance, SparkModelDriverFrame *frame)\n{\n"
        "    SparkGeneratedDriverInstance *instance;\n    SparkStatus execution_status;\n\n"
        "    if (driver_instance == 0 || frame == 0)\n    {\n        return SPARK_STATUS_INVALID_ARGUMENT;\n    }\n"
        "    instance = (SparkGeneratedDriverInstance *)driver_instance;\n"
        "    frame->program_id = %uu;\n"
        "    if (frame->completion_function == 0)\n    {\n"
        "        frame->completion_function = instance->completion_function;\n"
        "        frame->completion_context = instance->completion_context;\n    }\n"
        "    execution_status = SPARK_STATUS_OK;\n", prog_idx, prog->program_id);
    for (uint32_t i = 0u; i < prog->operation_count; ++i) {
        uint32_t op_idx = start + i;
        fprintf(file, "    execution_status = %s(instance->operation_%u_state, frame);\n"
            "    if (execution_status != SPARK_STATUS_OK)\n    {\n        goto complete;\n    }\n",
            image->operations[op_idx].artifact.execute_symbol, op_idx);
    }
    fputs("\ncomplete:\n", file);
    if (prog->completion_mode == SPARK_MODEL_PROGRAM_COMPLETION_SUBMIT_RETURN) {
        fprintf(file, "    if (frame->completion_function != 0)\n    {\n"
            "        SparkModelDriverCompletion completion;\n\n"
            "        memset(&completion, 0, sizeof(completion));\n"
            "        completion.request_id = frame->request_id;\n"
            "        completion.sequence_id = frame->sequence_id;\n"
            "        completion.sequence_position = frame->sequence_position;\n"
            "        completion.driver_dispatch_slot = frame->driver_dispatch_slot;\n"
            "        completion.accepted_token_count = frame->new_token_count;\n"
            "        completion.tokens_per_sequence = frame->tokens_per_sequence;\n"
            "        completion.residency = frame->residency;\n"
            "        completion.program_id = %uu;\n"
            "        completion.status = execution_status;\n"
            "        frame->completion_function(frame->completion_context, &completion);\n"
            "        return SPARK_STATUS_OK;\n    }\n", prog->program_id);
    }
    fputs("    return execution_status;\n}\n\n", file);
}

static void SparkWriteAdmitDecisionHelpers(FILE *file)
{
    fputs("static uint64_t SparkGeneratedSaturatingAddU64(uint64_t left, uint64_t right)\n{\n"
          "    if (UINT64_MAX - left < right)\n    {\n        return UINT64_MAX;\n    }\n"
          "    return left + right;\n}\n\n"
          "static void SparkGeneratedInitializeAdmissionDecision(SparkModelDriverAdmissionDecision *decision)\n{\n"
          "    memset(decision, 0, sizeof(*decision));\n"
          "    decision->descriptor_bytes = sizeof(*decision);\n"
          "    decision->accepted = 1u;\n"
          "    decision->rejection_reason = SPARK_MODEL_DRIVER_ADMISSION_ACCEPTED;\n"
          "    decision->driver_dispatch_slot = SPARK_MODEL_DRIVER_INVALID_DISPATCH_SLOT;\n"
          "    decision->residency_match_score = UINT64_MAX;\n"
          "    decision->available_dispatch_slot_count = UINT32_MAX;\n}\n\n"
          "static void SparkGeneratedFinalizeAdmissionDecision(SparkModelDriverAdmissionDecision *decision)\n{\n"
          "    if (decision->residency_match_score == UINT64_MAX)\n    {\n"
          "        decision->residency_match_score = 0u;\n    }\n"
          "    if (decision->available_dispatch_slot_count == UINT32_MAX)\n    {\n"
          "        decision->available_dispatch_slot_count = 0u;\n    }\n}\n\n"
          "static SparkStatus SparkGeneratedRejectAdmission("
          "SparkModelDriverAdmissionDecision *decision, uint32_t reason)\n{\n"
          "    SparkGeneratedInitializeAdmissionDecision(decision);\n"
          "    decision->accepted = 0u;\n    decision->rejection_reason = reason;\n"
          "    SparkGeneratedFinalizeAdmissionDecision(decision);\n    return SPARK_STATUS_OK;\n}\n\n", file);
    fputs("static SparkStatus SparkGeneratedMergeAdmissionDecision("
          "SparkModelDriverAdmissionDecision *destination, const SparkModelDriverAdmissionDecision *source)\n{\n"
          "    if (SparkModelDriverAdmissionDecisionIsValid(source) == 0u || source->accepted == 0u)\n"
          "    {\n        return SPARK_STATUS_ABI_MISMATCH;\n    }\n"
          "    if (source->driver_dispatch_slot != SPARK_MODEL_DRIVER_INVALID_DISPATCH_SLOT)\n    {\n"
          "        if (destination->driver_dispatch_slot == SPARK_MODEL_DRIVER_INVALID_DISPATCH_SLOT)\n        {\n"
          "            destination->driver_dispatch_slot = source->driver_dispatch_slot;\n"
          "            destination->driver_dispatch_generation = source->driver_dispatch_generation;\n"
          "            destination->driver_dispatch_cookie0 = source->driver_dispatch_cookie0;\n"
          "            destination->driver_dispatch_cookie1 = source->driver_dispatch_cookie1;\n        }\n"
          "        else if (destination->driver_dispatch_slot != source->driver_dispatch_slot ||\n"
          "                 destination->driver_dispatch_generation != source->driver_dispatch_generation ||\n"
          "                 destination->driver_dispatch_cookie0 != source->driver_dispatch_cookie0 ||\n"
          "                 destination->driver_dispatch_cookie1 != source->driver_dispatch_cookie1)\n        {\n"
          "            return SPARK_STATUS_ABI_MISMATCH;\n        }\n    }\n"
          "    if (source->estimated_queue_delay_ns > destination->estimated_queue_delay_ns)\n    {\n"
          "        destination->estimated_queue_delay_ns = source->estimated_queue_delay_ns;\n    }\n"
          "    destination->estimated_service_time_ns = SparkGeneratedSaturatingAddU64("
          "destination->estimated_service_time_ns, source->estimated_service_time_ns);\n"
          "    destination->endpoint_cost = SparkGeneratedSaturatingAddU64("
          "destination->endpoint_cost, source->endpoint_cost);\n"
          "    if (source->residency_match_score < destination->residency_match_score)\n    {\n"
          "        destination->residency_match_score = source->residency_match_score;\n    }\n"
          "    destination->device_memcpy_bytes = SparkGeneratedSaturatingAddU64("
          "destination->device_memcpy_bytes, source->device_memcpy_bytes);\n"
          "    destination->host_staging_bytes = SparkGeneratedSaturatingAddU64("
          "destination->host_staging_bytes, source->host_staging_bytes);\n"
          "    if (source->private_queue_pressure > destination->private_queue_pressure)\n    {\n"
          "        destination->private_queue_pressure = source->private_queue_pressure;\n    }\n"
          "    if (source->available_dispatch_slot_count < destination->available_dispatch_slot_count)\n    {\n"
          "        destination->available_dispatch_slot_count = source->available_dispatch_slot_count;\n    }\n"
          "    return SPARK_STATUS_OK;\n}\n\n", file);
}

#define SPARK_GEN_ADD_U64(f) \
    "    destination->" #f " = SparkGeneratedSaturatingAddU64(destination->" #f ", source->" #f ");\n"
#define SPARK_GEN_MIN_NZ(f) \
    "    if (source->" #f " != 0u && source->" #f " < destination->" #f ")\n    {\n" \
    "        destination->" #f " = source->" #f ";\n    }\n"

static void SparkWriteKvMergeFn(FILE *file)
{
    fputs("static void SparkGeneratedMergeKvStoreCounters("
          "SparkModelDriverKvStoreCounters *destination, const SparkModelDriverKvStoreCounters *source)\n{\n"
          "    destination->attached |= source->attached;\n"
          "    if (destination->store_failed_status == 0u)\n    {\n"
          "        destination->store_failed_status = source->store_failed_status;\n    }\n"
          SPARK_GEN_ADD_U64(save_count)
          SPARK_GEN_ADD_U64(save_page_count)
          SPARK_GEN_ADD_U64(save_ns)
          SPARK_GEN_ADD_U64(save_failure_count)
          SPARK_GEN_ADD_U64(save_deferred_count)
          SPARK_GEN_ADD_U64(restore_count)
          SPARK_GEN_ADD_U64(restore_page_count)
          SPARK_GEN_ADD_U64(restore_ns)
          SPARK_GEN_ADD_U64(restore_miss_count)
          SPARK_GEN_ADD_U64(restore_corrupt_count)
          SPARK_GEN_ADD_U64(restore_read_error_count)
          SPARK_GEN_ADD_U64(restore_failure_count)
          SPARK_GEN_ADD_U64(store_used_bytes)
          SPARK_GEN_ADD_U64(store_maximum_bytes)
          SPARK_GEN_ADD_U64(store_file_count)
          SPARK_GEN_ADD_U64(store_foreign_layout_file_count)
          SPARK_GEN_ADD_U64(store_checksum_failure_count)
          SPARK_GEN_ADD_U64(store_removed_temporary_count)
          SPARK_GEN_ADD_U64(store_eviction_count)
          SPARK_GEN_ADD_U64(store_write_failure_count)
          SPARK_GEN_ADD_U64(store_queue_full_count)
          SPARK_GEN_ADD_U64(store_queued_count)
          "}\n\n", file);
}

static void SparkWriteSnapshotMergeFn(FILE *file)
{
    fputs("static void SparkGeneratedMergeRuntimeSnapshot("
          "SparkModelDriverRuntimeSnapshot *destination, const SparkModelDriverRuntimeSnapshot *source)\n{\n"
          "    if (source->active_submission_count > destination->active_submission_count)\n    {\n"
          "        destination->active_submission_count = source->active_submission_count;\n    }\n"
          "    if (source->available_dispatch_slot_count < destination->available_dispatch_slot_count)\n    {\n"
          "        destination->available_dispatch_slot_count = source->available_dispatch_slot_count;\n    }\n"
          "    if (source->submitted_count > destination->submitted_count)\n    {\n"
          "        destination->submitted_count = source->submitted_count;\n    }\n"
          "    if (source->completed_count > destination->completed_count)\n    {\n"
          "        destination->completed_count = source->completed_count;\n    }\n"
          "    if (source->rejected_count > destination->rejected_count)\n    {\n"
          "        destination->rejected_count = source->rejected_count;\n    }\n"
          SPARK_GEN_MIN_NZ(resident_sequence_count)
          SPARK_GEN_MIN_NZ(resident_token_count)
          SPARK_GEN_MIN_NZ(kv_token_capacity)
          SPARK_GEN_ADD_U64(device_memcpy_bytes_per_submit)
          SPARK_GEN_ADD_U64(host_staging_bytes_per_submit)
          SPARK_GEN_ADD_U64(cuda_graph_capture_count)
          SPARK_GEN_ADD_U64(cuda_graph_replay_count)
          "    if (source->host_callback_completion_count > destination->host_callback_completion_count)\n    {\n"
          "        destination->host_callback_completion_count = source->host_callback_completion_count;\n    }\n"
          "    if (source->stale_admission_count > destination->stale_admission_count)\n    {\n"
          "        destination->stale_admission_count = source->stale_admission_count;\n    }\n"
          "    if (source->private_queue_pressure > destination->private_queue_pressure)\n    {\n"
          "        destination->private_queue_pressure = source->private_queue_pressure;\n    }\n"
          "    destination->degraded_flags |= source->degraded_flags;\n"
          "    SparkGeneratedMergeKvStoreCounters(&destination->kv_store, &source->kv_store);\n}\n\n", file);
}

#undef SPARK_GEN_MIN_NZ
#undef SPARK_GEN_ADD_U64

static void SparkWriteSnapshotHelpers(FILE *file)
{
    fputs("static void SparkGeneratedInitializeRuntimeSnapshot("
          "SparkModelDriverRuntimeSnapshot *snapshot, uint32_t program_id)\n{\n"
          "    memset(snapshot, 0, sizeof(*snapshot));\n"
          "    snapshot->descriptor_bytes = sizeof(*snapshot);\n"
          "    snapshot->program_id = program_id;\n"
          "    snapshot->available_dispatch_slot_count = UINT32_MAX;\n"
          "    snapshot->resident_sequence_count = UINT64_MAX;\n"
          "    snapshot->resident_token_count = UINT64_MAX;\n"
          "    snapshot->kv_token_capacity = UINT64_MAX;\n}\n\n"
          "static void SparkGeneratedFinalizeRuntimeSnapshot(SparkModelDriverRuntimeSnapshot *snapshot)\n{\n"
          "    if (snapshot->available_dispatch_slot_count == UINT32_MAX)\n    {\n"
          "        snapshot->available_dispatch_slot_count = 0u;\n    }\n"
          "    if (snapshot->resident_sequence_count == UINT64_MAX)\n    {\n"
          "        snapshot->resident_sequence_count = 0u;\n    }\n"
          "    if (snapshot->resident_token_count == UINT64_MAX)\n    {\n"
          "        snapshot->resident_token_count = 0u;\n    }\n"
          "    if (snapshot->kv_token_capacity == UINT64_MAX)\n    {\n"
          "        snapshot->kv_token_capacity = 0u;\n    }\n}\n\n"
          "static int SparkGeneratedRuntimeSnapshotIsValid("
          "const SparkModelDriverRuntimeSnapshot *snapshot, uint32_t program_id)\n{\n"
          "    return snapshot->descriptor_bytes >= sizeof(*snapshot) && snapshot->program_id == program_id && "
          "(snapshot->degraded_flags & ~(SPARK_MODEL_DRIVER_DEGRADED_EAGER_PATH | "
          "SPARK_MODEL_DRIVER_DEGRADED_LANE_FATAL)) == 0u;\n}\n\n", file);
    SparkWriteKvMergeFn(file);
    SparkWriteSnapshotMergeFn(file);
}

static bool SparkProgramHasAdmit(const SparkDriverBuildImage *image, uint32_t start, uint32_t count)
{
    for (uint32_t i = 0u; i < count; ++i) {
        if (image->operations[start + i].artifact.admit_symbol[0] != '\0') {
            return true;
        }
    }
    return false;
}

#define SPARK_GEN_REJECT_SHAPE \
    "                return SparkGeneratedRejectAdmission(decision, " \
    "SPARK_MODEL_DRIVER_ADMISSION_REJECTED_UNSUPPORTED_SHAPE);\n            }\n"

static void SparkWriteAdmitOps(FILE *file, const SparkDriverBuildImage *image,
    uint32_t start, uint32_t count)
{
    for (uint32_t i = 0u; i < count; ++i) {
        uint32_t idx = start + i;
        const char *sym = image->operations[idx].artifact.admit_symbol;
        if (sym[0] != '\0') {
            fprintf(file, "            {\n                SparkModelDriverAdmissionDecision module_decision;\n"
                "                memset(&module_decision, 0, sizeof(module_decision));\n"
                "                module_decision.driver_dispatch_slot = SPARK_MODEL_DRIVER_INVALID_DISPATCH_SLOT;\n"
                "                status = %s(instance->operation_%u_state, request, &module_decision);\n"
                "                if (status != SPARK_STATUS_OK)\n                {\n"
                "                    return status;\n                }\n"
                "                if (SparkModelDriverAdmissionDecisionIsValid(&module_decision) == 0u)\n"
                "                {\n                    return SPARK_STATUS_ABI_MISMATCH;\n                }\n"
                "                if (module_decision.accepted == 0u)\n                {\n"
                "                    *decision = module_decision;\n"
                "                    return SPARK_STATUS_OK;\n                }\n"
                "                status = SparkGeneratedMergeAdmissionDecision(decision, &module_decision);\n"
                "                if (status != SPARK_STATUS_OK)\n                {\n"
                "                    return status;\n                }\n            }\n",
                sym, idx);
        }
    }
}

static void SparkWriteProgramAdmitCase(FILE *file, const SparkDriverBuildImage *image,
    const SparkModelProgramDescription *prog)
{
    uint32_t start = SparkFindProgramStart(image, prog);
    bool has_admit = SparkProgramHasAdmit(image, start, prog->operation_count);
    fprintf(file, "        case %uu:\n        {\n            SparkStatus status;\n"
        "            decision->available_dispatch_slot_count = %uu;\n", prog->program_id, prog->max_inflight);
    if (prog->scheduling.max_active_slots != 0u) {
        fprintf(file, "            if (request->active_slot_count == 0u && "
            "request->admission_flags != SPARK_MODEL_DRIVER_ADMISSION_FLAG_RESET)\n            {\n"
            SPARK_GEN_REJECT_SHAPE
            "            if (request->active_slot_count > %uu)\n            {\n"
            SPARK_GEN_REJECT_SHAPE,
            prog->scheduling.max_active_slots);
    }
    if (prog->scheduling.max_new_tokens != 0u) {
        fprintf(file, "            if ((request->frame_flags & SPARK_MODEL_DRIVER_FRAME_FLAG_PREFILL) == 0u && "
            "request->new_token_count > %uu)\n            {\n"
            SPARK_GEN_REJECT_SHAPE,
            prog->scheduling.max_new_tokens);
    }
    if (!has_admit) {
        fprintf(file, "            if (request->admission_flags == SPARK_MODEL_DRIVER_ADMISSION_FLAG_RESET)\n"
            "            {\n                return SPARK_STATUS_UNSUPPORTED;\n            }\n"
            "            decision->estimated_service_time_ns = %" PRIu64 "ull;\n"
            "            decision->device_memcpy_bytes = %" PRIu64 "ull;\n"
            "            decision->host_staging_bytes = %" PRIu64 "ull;\n",
            prog->scheduling.target_latency_ns, prog->scheduling.device_memcpy_bytes_per_submit_ceiling,
            prog->scheduling.host_staging_bytes_per_submit_ceiling);
    }
    SparkWriteAdmitOps(file, image, start, prog->operation_count);
    fputs("            SparkGeneratedFinalizeAdmissionDecision(decision);\n"
          "            if (decision->available_dispatch_slot_count == 0u && request->admission_flags == 0u && "
          "(request->frame_flags & SPARK_MODEL_DRIVER_FRAME_FLAG_CACHE_RELEASE) == 0u)\n            {\n"
          "                return SparkGeneratedRejectAdmission(decision, "
          "SPARK_MODEL_DRIVER_ADMISSION_REJECTED_BUSY);\n            }\n"
          "            return SPARK_STATUS_OK;\n        }\n", file);
}

#undef SPARK_GEN_REJECT_SHAPE

typedef void (*SparkProgramCaseFn)(
    FILE *, const SparkDriverBuildImage *, const SparkModelProgramDescription *);

static void SparkWriteProgramSwitch(
    FILE *file, const SparkDriverBuildImage *image, const char *header, SparkProgramCaseFn write_case)
{
    fputs(header, file);
    for (uint32_t p = 0u; p < image->stage->program_count; ++p) {
        write_case(file, image, &image->stage->programs[p]);
    }
    fputs("        default:\n        {\n            return SPARK_STATUS_INVALID_ARGUMENT;\n"
          "        }\n    }\n}\n\n", file);
}

static void SparkWriteAdmitFn(FILE *file, const SparkDriverBuildImage *image)
{
    SparkWriteAdmitDecisionHelpers(file);
    SparkWriteSnapshotHelpers(file);
    SparkWriteProgramSwitch(file, image,
        "static SparkStatus SparkGeneratedDriverAdmit(void *driver_instance, "
        "const SparkModelDriverAdmissionRequest *request, SparkModelDriverAdmissionDecision *decision)\n{\n"
        "    SparkGeneratedDriverInstance *instance;\n\n"
        "    if (driver_instance == 0 || decision == 0 || SparkModelDriverAdmissionRequestIsValid(request) == 0u)\n"
        "    {\n        return SPARK_STATUS_INVALID_ARGUMENT;\n    }\n"
        "    instance = (SparkGeneratedDriverInstance *)driver_instance;\n"
        "    SparkGeneratedInitializeAdmissionDecision(decision);\n"
        "    switch (request->program_id)\n    {\n",
        SparkWriteProgramAdmitCase);
}

static void SparkWriteProgramSnapshotCase(FILE *file, const SparkDriverBuildImage *image,
    const SparkModelProgramDescription *prog)
{
    uint32_t start = SparkFindProgramStart(image, prog);
    fprintf(file, "        case %uu:\n        {\n            SparkStatus status;\n", prog->program_id);
    for (uint32_t i = 0u; i < prog->operation_count; ++i) {
        uint32_t idx = start + i;
        const char *sym = image->operations[idx].artifact.snapshot_symbol;
        if (sym[0] != '\0') {
            fprintf(file, "            {\n                SparkModelDriverRuntimeSnapshot module_snapshot;\n"
                "                memset(&module_snapshot, 0, sizeof(module_snapshot));\n"
                "                status = %s(instance->operation_%u_state, program_id, &module_snapshot);\n"
                "                if (status != SPARK_STATUS_OK)\n                {\n"
                "                    return status;\n                }\n"
                "                if (!SparkGeneratedRuntimeSnapshotIsValid(&module_snapshot, program_id))\n"
                "                {\n                    return SPARK_STATUS_ABI_MISMATCH;\n                }\n"
                "                SparkGeneratedMergeRuntimeSnapshot(snapshot, &module_snapshot);\n            }\n",
                sym, idx);
        }
    }
    fputs("            SparkGeneratedFinalizeRuntimeSnapshot(snapshot);\n"
          "            return SPARK_STATUS_OK;\n        }\n", file);
}

static void SparkWriteSnapshotFn(FILE *file, const SparkDriverBuildImage *image)
{
    SparkWriteProgramSwitch(file, image,
        "static SparkStatus SparkGeneratedDriverSnapshot("
        "void *driver_instance, uint32_t program_id, SparkModelDriverRuntimeSnapshot *snapshot)\n{\n"
        "    SparkGeneratedDriverInstance *instance;\n\n"
        "    if (driver_instance == 0 || snapshot == 0)\n    {\n"
        "        return SPARK_STATUS_INVALID_ARGUMENT;\n    }\n"
        "    instance = (SparkGeneratedDriverInstance *)driver_instance;\n"
        "    SparkGeneratedInitializeRuntimeSnapshot(snapshot, program_id);\n"
        "    switch (program_id)\n    {\n",
        SparkWriteProgramSnapshotCase);
}

static void SparkWriteProgramProfiles(FILE *file, const SparkDriverBuildImage *image)
{
    fputs("static const SparkModelDriverProgramProfile SparkGeneratedProgramProfiles[] =\n{\n", file);
    for (uint32_t p = 0u; p < image->stage->program_count; ++p) {
        const SparkModelProgramDescription *prog = &image->stage->programs[p];
        const SparkModelProgramSchedulingDescription *sc = &prog->scheduling;
        const char *sep = (p + 1u == image->stage->program_count) ? "" : ",";
        fprintf(file, "    { sizeof(SparkModelDriverProgramProfile), %uu, %uu, %uu, %uu, %uu, "
            "%" PRIu64 "ull, %" PRIu64 "ull, %" PRIu64 "ull, %" PRIu64 "ull, %" PRIu64 "ull, "
            "%" PRIu64 "ull, %" PRIu64 "ull, %" PRIu64 "ull, %uu, 0u }%s\n",
            sc->flags, prog->max_inflight, sc->max_active_slots, sc->max_new_tokens, sc->max_resident_sequences,
            sc->max_sequence_tokens, sc->target_latency_ns, sc->validated_latency_ns, sc->resident_weight_bytes,
            sc->resident_kv_bytes, sc->static_workspace_bytes, sc->device_memcpy_bytes_per_submit_ceiling,
            sc->host_staging_bytes_per_submit_ceiling, sc->private_queue_count, sep);
    }
}

static void SparkWriteDescriptors(FILE *file, const SparkModelDescription *desc, const SparkDriverBuildImage *image)
{
    SparkWriteProgramProfiles(file, image);
    fputs("};\n\nstatic const SparkModelDriverProgramDescriptor SparkGeneratedPrograms[] =\n{\n", file);
    for (uint32_t p = 0u; p < image->stage->program_count; ++p) {
        const SparkModelProgramDescription *prog = &image->stage->programs[p];
        uint32_t flags = prog->scheduling.flags;
        if (prog->completion_mode == SPARK_MODEL_PROGRAM_COMPLETION_EXTERNAL) {
            flags |= SPARK_MODEL_DRIVER_PROGRAM_FLAG_EXTERNAL_COMPLETION;
        }
        fprintf(file, "    { %uu, %uu, %uu, 0u, ", prog->program_id, flags, prog->max_inflight);
        SparkWriteCLiteral(file, prog->name, strlen(prog->name));
        fprintf(file, ", &SparkGeneratedProgramProfiles[%u], SparkGeneratedSubmitProgram_%u }%s\n",
            p, p, (p + 1u == image->stage->program_count) ? "" : ",");
    }
    fputs("};\n\nstatic const SparkModelDriverDescriptor SparkGeneratedDescriptor =\n{\n"
          "    SPARK_MODEL_DRIVER_ABI_VERSION,\n    sizeof(SparkModelDriverDescriptor),\n    ", file);
    SparkWriteCLiteral(file, desc->model_id, strlen(desc->model_id));
    fputs(",\n    ", file);
    SparkWriteCLiteral(file, desc->model_revision, strlen(desc->model_revision));
    fputs(",\n    ", file);
    SparkWriteCLiteral(file, image->stage->name, strlen(image->stage->name));
    fputs(",\n    ", file);
    SparkWriteCLiteral(file, image->stage->target, strlen(image->stage->target));
    fputs(",\n    ", file);
    SparkWriteCLiteral(file, desc->source_sha256, strlen(desc->source_sha256));
    fputs(",\n    ", file);
    SparkWriteCLiteral(file, image->compiled_program_sha256, strlen(image->compiled_program_sha256));
    fprintf(file, ",\n    %uu,\n    %uu,\n    SparkGeneratedPrograms\n};\n\n"
        "static const SparkModelDriverInterface SparkGeneratedInterface =\n{\n"
        "    SPARK_MODEL_DRIVER_ABI_VERSION,\n    sizeof(SparkModelDriverInterface),\n"
        "    &SparkGeneratedDescriptor,\n    SparkGeneratedDriverCreate,\n"
        "    SparkGeneratedDriverDestroy,\n    SparkGeneratedDriverAdmit,\n"
        "    SparkGeneratedDriverSnapshot\n};\n\n"
        "SPARK_MODEL_DRIVER_EXPORT const SparkModelDriverInterface *SparkModelDriverGetInterface(void)\n{\n"
        "    return &SparkGeneratedInterface;\n}\n",
        image->stage->program_count, image->operation_count);
}

static SparkStatus SparkGenerateDriverSource(const char *source_path, const SparkModelDescription *desc,
    const SparkDriverBuildImage *image, SparkErrBuf err)
{
    FILE *file = fopen(source_path, "wb");
    if (file == 0) {
        SparkSetError(err.buf, err.cap, "cannot create generated driver source '%s'", source_path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    fputs("#include <stdint.h>\n#include <stdlib.h>\n#include <string.h>\n\n"
          "#include \"sparkpipe/spark_model_driver.h\"\n"
          "#include \"sparkpipe/spark_model_driver_support.h\"\n"
          "#include \"sparkpipe/spark_module_abi.h\"\n\n", file);
    SparkWriteExterns(file, image);
    SparkWriteConfigurations(file, desc, image);
    SparkWriteInstanceAndDestroy(file, image);
    SparkWriteCreateFn(file, image);
    SparkWriteDestroyFn(file, image);
    for (uint32_t p = 0u; p < image->stage->program_count; ++p) {
        SparkWriteProgramFn(file, image, p);
    }
    SparkWriteAdmitFn(file, image);
    SparkWriteSnapshotFn(file, image);
    SparkWriteDescriptors(file, desc, image);
    int32_t flush_rc = (int32_t)fflush(file);
    int32_t close_rc = (int32_t)fclose(file);
    if (flush_rc != 0 || close_rc != 0) {
        SparkSetError(err.buf, err.cap, "cannot finalize generated driver source '%s'", source_path);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    return SPARK_STATUS_OK;
}

#endif
