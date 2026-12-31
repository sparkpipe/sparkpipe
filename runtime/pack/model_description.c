#include "sparkpipe/spark_model_description.h"
#include "sparkpipe/spark_error_site.h"

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "spark_filesystem.h"
#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_model_driver.h"

typedef struct MdCtx {
    const SparkJsonDocument *doc;
    char *err;
    size_t err_cap;
} MdCtx;

typedef struct MdFlagEntry {
    const char *name;
    uint32_t flag;
} MdFlagEntry;

typedef struct MdU32Field {
    const char *key;
    uint32_t *dst;
} MdU32Field;

typedef struct MdU64Field {
    const char *key;
    uint64_t *dst;
} MdU64Field;

static const char g_md_empty_cfg[] = "{}";

static void *md_alloc(size_t bytes)
{
    return malloc(bytes);
}

static void *md_alloc_zero(size_t count, size_t size)
{
    return calloc(count, size);
}

static void md_free(void *ptr)
{
    free(ptr);
}

static SparkStatus md_copy_req_str(const MdCtx *ctx, int32_t obj_tok,
    const char *member, char **dst)
{
    int32_t tok = SparkJsonFindObjectMember(ctx->doc, obj_tok, member);
    SparkStatus status;
    if (tok < 0 || !SparkJsonTokenIsType(ctx->doc, tok, SPARK_JSON_TOKEN_STRING)) {
        SparkSetError(ctx->err, ctx->err_cap, "required string '%s' is missing", member);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    status = SparkJsonCopyString(ctx->doc, tok, dst);
    if (status != SPARK_STATUS_OK) {
        SparkSetError(ctx->err, ctx->err_cap, "cannot decode string '%s'", member);
        return status;
    }
    if ((*dst)[0] == '\0') {
        SparkSetError(ctx->err, ctx->err_cap, "required string '%s' is empty", member);
        md_free(*dst);
        *dst = 0;
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus md_get_req_typed(const MdCtx *ctx, int32_t obj_tok,
    const char *member, SparkJsonTokenType expected, int32_t *out_tok)
{
    const char *kind = expected == SPARK_JSON_TOKEN_OBJECT ? "object" : "array";
    *out_tok = SparkJsonFindObjectMember(ctx->doc, obj_tok, member);
    if (*out_tok < 0 || !SparkJsonTokenIsType(ctx->doc, *out_tok, expected)) {
        SparkSetError(ctx->err, ctx->err_cap, "required %s '%s' is missing", kind, member);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus md_get_req_obj(const MdCtx *ctx, int32_t obj_tok,
    const char *member, int32_t *out_tok)
{
    return md_get_req_typed(ctx, obj_tok, member, SPARK_JSON_TOKEN_OBJECT, out_tok);
}

static SparkStatus md_get_req_arr(const MdCtx *ctx, int32_t obj_tok,
    const char *member, int32_t *out_tok)
{
    return md_get_req_typed(ctx, obj_tok, member, SPARK_JSON_TOKEN_ARRAY, out_tok);
}

static SparkStatus md_read_opt_uint(const MdCtx *ctx, int32_t obj_tok,
    const char *member, void *dst, bool is_u32)
{
    int32_t tok = SparkJsonFindObjectMember(ctx->doc, obj_tok, member);
    SparkStatus status;
    if (tok < 0) {
        return SPARK_STATUS_OK;
    }
    status = is_u32 ? SparkJsonGetUInt32(ctx->doc, tok, (uint32_t *)dst)
                    : SparkJsonGetUInt64(ctx->doc, tok, (uint64_t *)dst);
    if (status != SPARK_STATUS_OK) {
        SparkSetError(ctx->err, ctx->err_cap, "optional integer '%s' is invalid", member);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus md_parse_sched_flag(const char *flag_name, uint32_t *flag)
{
    static const MdFlagEntry k_flags[] = {
        { "stream_ordered", SPARK_MODEL_DRIVER_PROGRAM_FLAG_STREAM_ORDERED },
        { "driver_owns_resident_state", SPARK_MODEL_DRIVER_PROGRAM_FLAG_DRIVER_OWNS_RESIDENT_STATE },
        { "driver_owns_kv_cache", SPARK_MODEL_DRIVER_PROGRAM_FLAG_DRIVER_OWNS_KV_CACHE },
        { "jit_kv_cache", SPARK_MODEL_DRIVER_PROGRAM_FLAG_JIT_KV_CACHE },
        { "zero_copy_node_context", SPARK_MODEL_DRIVER_PROGRAM_FLAG_ZERO_COPY_NODE_CONTEXT },
        { "private_queue_pressure", SPARK_MODEL_DRIVER_PROGRAM_FLAG_PRIVATE_QUEUE_PRESSURE },
        { "no_host_staging", SPARK_MODEL_DRIVER_PROGRAM_FLAG_NO_HOST_STAGING },
        { "fixed_firmware", SPARK_MODEL_DRIVER_PROGRAM_FLAG_FIXED_FIRMWARE },
        { "validated_latency", SPARK_MODEL_DRIVER_PROGRAM_FLAG_VALIDATED_LATENCY },
        { "captured_cuda_graph", SPARK_MODEL_DRIVER_PROGRAM_FLAG_CAPTURED_CUDA_GRAPH },
        { "no_device_memcpy", SPARK_MODEL_DRIVER_PROGRAM_FLAG_NO_DEVICE_MEMCPY },
        { "driver_private_expert_queues", SPARK_MODEL_DRIVER_PROGRAM_FLAG_DRIVER_PRIVATE_EXPERT_QUEUES },
        { "stream_event_dependencies", SPARK_MODEL_DRIVER_PROGRAM_FLAG_STREAM_EVENT_DEPENDENCIES },
        { "residency_affinity_required", SPARK_MODEL_DRIVER_PROGRAM_FLAG_RESIDENCY_AFFINITY_REQUIRED },
        { "batch_shape_fixed", SPARK_MODEL_DRIVER_PROGRAM_FLAG_BATCH_SHAPE_FIXED },
        { "requires_hidden_transport", SPARK_MODEL_DRIVER_PROGRAM_FLAG_REQUIRES_HIDDEN_TRANSPORT },
        { "no_file_transport", SPARK_MODEL_DRIVER_PROGRAM_FLAG_NO_FILE_TRANSPORT },
        { "no_shell_transport", SPARK_MODEL_DRIVER_PROGRAM_FLAG_NO_SHELL_TRANSPORT },
        { "bulk_prefill", SPARK_MODEL_DRIVER_PROGRAM_FLAG_BULK_PREFILL }
    };
    size_t i;
    if (flag_name == 0 || flag == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    for (i = 0u; i < sizeof(k_flags) / sizeof(k_flags[0]); ++i) {
        if (strcmp(flag_name, k_flags[i].name) == 0) {
            *flag = k_flags[i].flag;
            return SPARK_STATUS_OK;
        }
    }
    SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static SparkStatus md_parse_sched_flags(const MdCtx *ctx, int32_t sched_tok,
    SparkModelProgramDescription *program)
{
    int32_t flags_tok = SparkJsonFindObjectMember(ctx->doc, sched_tok, "flags");
    uint32_t count;
    uint32_t i;
    if (flags_tok < 0) {
        return SPARK_STATUS_OK;
    }
    if (!SparkJsonTokenIsType(ctx->doc, flags_tok, SPARK_JSON_TOKEN_ARRAY)) {
        SparkSetError(ctx->err, ctx->err_cap, "program '%s' scheduling flags must be an array",
            program->name);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    count = SparkJsonGetArrayElementCount(ctx->doc, flags_tok);
    for (i = 0u; i < count; ++i) {
        int32_t tok = SparkJsonGetArrayElement(ctx->doc, flags_tok, i);
        char *name = 0;
        uint32_t parsed = 0u;
        SparkStatus status;
        if (!SparkJsonTokenIsType(ctx->doc, tok, SPARK_JSON_TOKEN_STRING)) {
            SparkSetError(ctx->err, ctx->err_cap, "program '%s' scheduling flag must be a string",
                program->name);
            SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
        }
        status = SparkJsonCopyString(ctx->doc, tok, &name);
        if (status != SPARK_STATUS_OK) {
            return status;
        }
        status = md_parse_sched_flag(name, &parsed);
        if (status != SPARK_STATUS_OK) {
            SparkSetError(ctx->err, ctx->err_cap, "program '%s' has unknown scheduling flag '%s'",
                program->name, name);
            md_free(name);
            SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
        }
        md_free(name);
        program->scheduling.flags |= parsed;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus md_parse_sched(const MdCtx *ctx, int32_t prog_tok,
    SparkModelProgramDescription *program)
{
    int32_t sched_tok = SparkJsonFindObjectMember(ctx->doc, prog_tok, "scheduling");
    SparkStatus status;
    size_t i;
    if (sched_tok < 0) {
        return SPARK_STATUS_OK;
    }
    if (!SparkJsonTokenIsType(ctx->doc, sched_tok, SPARK_JSON_TOKEN_OBJECT)) {
        SparkSetError(ctx->err, ctx->err_cap, "program '%s' scheduling must be an object",
            program->name);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    status = md_parse_sched_flags(ctx, sched_tok, program);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    const MdU32Field u32_fields[] = {
        { "max_active_slots", &program->scheduling.max_active_slots },
        { "max_new_tokens", &program->scheduling.max_new_tokens },
        { "max_resident_sequences", &program->scheduling.max_resident_sequences },
        { "private_queue_count", &program->scheduling.private_queue_count }
    };
    const MdU64Field u64_fields[] = {
        { "max_sequence_tokens", &program->scheduling.max_sequence_tokens },
        { "target_latency_ns", &program->scheduling.target_latency_ns },
        { "validated_latency_ns", &program->scheduling.validated_latency_ns },
        { "resident_weight_bytes", &program->scheduling.resident_weight_bytes },
        { "resident_kv_bytes", &program->scheduling.resident_kv_bytes },
        { "static_workspace_bytes", &program->scheduling.static_workspace_bytes },
        { "device_memcpy_bytes_per_submit_ceiling", &program->scheduling.device_memcpy_bytes_per_submit_ceiling },
        { "host_staging_bytes_per_submit_ceiling", &program->scheduling.host_staging_bytes_per_submit_ceiling }
    };
    for (i = 0u; i < sizeof(u32_fields) / sizeof(u32_fields[0]); ++i) {
        status = md_read_opt_uint(ctx, sched_tok, u32_fields[i].key, u32_fields[i].dst, true);
        if (status != SPARK_STATUS_OK) {
            return status;
        }
    }
    for (i = 0u; i < sizeof(u64_fields) / sizeof(u64_fields[0]); ++i) {
        status = md_read_opt_uint(ctx, sched_tok, u64_fields[i].key, u64_fields[i].dst, false);
        if (status != SPARK_STATUS_OK) {
            return status;
        }
    }
    return SPARK_STATUS_OK;
}

static void md_destroy_op(SparkModelOperationDescription *operation)
{
    if (operation == 0) {
        return;
    }
    md_free(operation->name);
    md_free(operation->module_id);
    md_free(operation->configuration_json);
    memset(operation, 0, sizeof(*operation));
}

static void md_destroy_op_item(void *item)
{
    md_destroy_op((SparkModelOperationDescription *)item);
}

static void md_destroy_children(void *items, uint32_t count, size_t stride,
    void (*dtor)(void *))
{
    uint8_t *base = (uint8_t *)items;
    uint32_t i;
    for (i = 0u; i < count; ++i) {
        dtor(base + (size_t)i * stride);
    }
    md_free(items);
}

static void md_reset_named(void *node, size_t bytes, char *a, char *b)
{
    md_free(a);
    md_free(b);
    memset(node, 0, bytes);
}

static void md_destroy_prog(SparkModelProgramDescription *program)
{
    if (program != 0) {
        md_destroy_children(program->operations, program->operation_count,
            sizeof(*program->operations), md_destroy_op_item);
        md_reset_named(program, sizeof(*program), program->name, 0);
    }
}

static void md_destroy_prog_item(void *item)
{
    md_destroy_prog((SparkModelProgramDescription *)item);
}

static void md_destroy_stage(SparkModelStageDescription *stage)
{
    if (stage != 0) {
        md_destroy_children(stage->programs, stage->program_count,
            sizeof(*stage->programs), md_destroy_prog_item);
        md_reset_named(stage, sizeof(*stage), stage->name, stage->target);
    }
}

void SparkModelDescriptionReset(SparkModelDescription *description)
{
    if (description == 0) {
        return;
    }
    memset(description, 0, sizeof(*description));
}

void SparkModelDescriptionDestroy(SparkModelDescription *description)
{
    uint32_t i;
    if (description == 0) {
        return;
    }
    for (i = 0u; i < description->stage_count; ++i) {
        md_destroy_stage(&description->stages[i]);
    }
    md_free(description->stages);
    md_free(description->model_id);
    md_free(description->model_revision);
    md_free(description->tokenizer_asset_path);
    md_free(description->metadata_json);
    SparkModelDescriptionReset(description);
}

const char *SparkProgramModeToString(SparkModelProgramCompletionMode completion_mode)
{
    switch (completion_mode) {
        case SPARK_MODEL_PROGRAM_COMPLETION_SUBMIT_RETURN:
            return "submit_return";
        case SPARK_MODEL_PROGRAM_COMPLETION_EXTERNAL:
            return "external";
        default:
            return "unknown";
    }
}

static SparkStatus md_parse_comp_mode(const MdCtx *ctx, int32_t prog_tok,
    SparkModelProgramCompletionMode *mode)
{
    int32_t tok = SparkJsonFindObjectMember(ctx->doc, prog_tok, "completion");
    char *text = 0;
    SparkStatus status;
    if (tok < 0) {
        *mode = SPARK_MODEL_PROGRAM_COMPLETION_SUBMIT_RETURN;
        return SPARK_STATUS_OK;
    }
    if (!SparkJsonTokenIsType(ctx->doc, tok, SPARK_JSON_TOKEN_STRING)) {
        SparkSetError(ctx->err, ctx->err_cap, "program completion must be a string");
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    status = SparkJsonCopyString(ctx->doc, tok, &text);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    if (strcmp(text, "submit_return") == 0) {
        *mode = SPARK_MODEL_PROGRAM_COMPLETION_SUBMIT_RETURN;
    } else if (strcmp(text, "external") == 0) {
        *mode = SPARK_MODEL_PROGRAM_COMPLETION_EXTERNAL;
    } else {
        SparkSetError(ctx->err, ctx->err_cap, "unknown program completion mode '%s'", text);
        md_free(text);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    md_free(text);
    return SPARK_STATUS_OK;
}

static SparkStatus md_parse_op(const MdCtx *ctx, int32_t op_tok,
    SparkModelOperationDescription *op)
{
    int32_t cfg_tok;
    SparkStatus status;
    if (!SparkJsonTokenIsType(ctx->doc, op_tok, SPARK_JSON_TOKEN_OBJECT)) {
        SparkSetError(ctx->err, ctx->err_cap, "operation entry must be an object");
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    status = md_copy_req_str(ctx, op_tok, "name", &op->name);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    status = md_copy_req_str(ctx, op_tok, "module", &op->module_id);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    cfg_tok = SparkJsonFindObjectMember(ctx->doc, op_tok, "configuration");
    if (cfg_tok < 0) {
        op->configuration_json = (char *)md_alloc(sizeof(g_md_empty_cfg));
        if (op->configuration_json == 0) {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
        memcpy(op->configuration_json, g_md_empty_cfg, sizeof(g_md_empty_cfg));
        op->configuration_json_bytes = sizeof(g_md_empty_cfg) - 1u;
        return SPARK_STATUS_OK;
    }
    if (!SparkJsonTokenIsType(ctx->doc, cfg_tok, SPARK_JSON_TOKEN_OBJECT)) {
        SparkSetError(ctx->err, ctx->err_cap, "operation '%s' configuration must be an object",
            op->name);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    status = SparkJsonCopyRawValue(ctx->doc, cfg_tok, &op->configuration_json,
        &op->configuration_json_bytes);
    if (status != SPARK_STATUS_OK) {
        SparkSetError(ctx->err, ctx->err_cap, "cannot copy configuration for operation '%s'",
            op->name);
    }
    return status;
}

typedef struct MdNameList {
    const void *items;
    uint32_t count;
    size_t stride, name_offset;
    const char *program_name;
} MdNameList;

static const char *md_name_at(const MdNameList *list, uint32_t idx)
{
    const uint8_t *ptr = (const uint8_t *)list->items + (size_t)idx * list->stride + list->name_offset;
    const char *name;
    memcpy(&name, ptr, sizeof(name));
    return name;
}

static SparkStatus md_check_unique_names(const MdCtx *ctx, const MdNameList *list)
{
    uint32_t left, right;
    for (left = 0u; left < list->count; ++left) {
        const char *lhs = md_name_at(list, left);
        for (right = left + 1u; right < list->count; ++right) {
            if (strcmp(lhs, md_name_at(list, right)) != 0) {
                continue;
            }
            if (list->program_name != 0) {
                SparkSetError(ctx->err, ctx->err_cap,
                    "program '%s' contains duplicate operation '%s'", list->program_name, lhs);
            } else {
                SparkSetError(ctx->err, ctx->err_cap, "duplicate stage '%s'", lhs);
            }
            SPARK_FAIL(SPARK_STATUS_DUPLICATE);
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus md_parse_prog_meta(const MdCtx *ctx, int32_t prog_tok,
    SparkModelProgramDescription *program)
{
    int32_t tok;
    SparkStatus status;
    if (!SparkJsonTokenIsType(ctx->doc, prog_tok, SPARK_JSON_TOKEN_OBJECT)) {
        SparkSetError(ctx->err, ctx->err_cap, "program entry must be an object");
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    status = md_copy_req_str(ctx, prog_tok, "name", &program->name);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    tok = SparkJsonFindObjectMember(ctx->doc, prog_tok, "id");
    if (tok < 0 || SparkJsonGetUInt32(ctx->doc, tok, &program->program_id) != SPARK_STATUS_OK ||
        program->program_id == 0u) {
        SparkSetError(ctx->err, ctx->err_cap, "program '%s' requires a nonzero integer id",
            program->name);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    tok = SparkJsonFindObjectMember(ctx->doc, prog_tok, "max_inflight");
    if (tok < 0) {
        program->max_inflight = 1u;
    } else if (SparkJsonGetUInt32(ctx->doc, tok, &program->max_inflight) != SPARK_STATUS_OK ||
        program->max_inflight == 0u) {
        SparkSetError(ctx->err, ctx->err_cap, "program '%s' max_inflight must be nonzero",
            program->name);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    status = md_parse_comp_mode(ctx, prog_tok, &program->completion_mode);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    return md_parse_sched(ctx, prog_tok, program);
}

static SparkStatus md_parse_prog(const MdCtx *ctx, int32_t prog_tok,
    SparkModelProgramDescription *program)
{
    int32_t ops_tok = -1;
    uint32_t i;
    SparkStatus status = md_parse_prog_meta(ctx, prog_tok, program);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    status = md_get_req_arr(ctx, prog_tok, "operations", &ops_tok);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    program->operation_count = SparkJsonGetArrayElementCount(ctx->doc, ops_tok);
    if (program->operation_count == 0u ||
        program->operation_count > SPARK_MODEL_DESCRIPTION_MAX_OPERATIONS_PER_PROGRAM) {
        SparkSetError(ctx->err, ctx->err_cap, "program '%s' operation count is outside the supported range",
            program->name);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    program->operations = (SparkModelOperationDescription *)md_alloc_zero(
        program->operation_count, sizeof(*program->operations));
    if (program->operations == 0) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    for (i = 0u; i < program->operation_count; ++i) {
        int32_t op_tok = SparkJsonGetArrayElement(ctx->doc, ops_tok, i);
        status = md_parse_op(ctx, op_tok, &program->operations[i]);
        if (status != SPARK_STATUS_OK) {
            return status;
        }
    }
    return md_check_unique_names(ctx, &(const MdNameList){
        program->operations, program->operation_count, sizeof(*program->operations),
        offsetof(SparkModelOperationDescription, name), program->name });
}

static SparkStatus md_check_unique_progs(const MdCtx *ctx,
    const SparkModelStageDescription *stage)
{
    uint32_t left;
    uint32_t right;
    for (left = 0u; left < stage->program_count; ++left) {
        for (right = left + 1u; right < stage->program_count; ++right) {
            if (strcmp(stage->programs[left].name, stage->programs[right].name) == 0 ||
                stage->programs[left].program_id == stage->programs[right].program_id) {
                SparkSetError(ctx->err, ctx->err_cap, "stage '%s' contains duplicate program name or id",
                    stage->name);
                SPARK_FAIL(SPARK_STATUS_DUPLICATE);
            }
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus md_parse_stage(const MdCtx *ctx, int32_t stage_tok,
    SparkModelStageDescription *stage)
{
    int32_t progs_tok = -1;
    uint32_t i;
    SparkStatus status;
    if (!SparkJsonTokenIsType(ctx->doc, stage_tok, SPARK_JSON_TOKEN_OBJECT)) {
        SparkSetError(ctx->err, ctx->err_cap, "stage entry must be an object");
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    status = md_copy_req_str(ctx, stage_tok, "name", &stage->name);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    status = md_copy_req_str(ctx, stage_tok, "target", &stage->target);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    status = md_get_req_arr(ctx, stage_tok, "programs", &progs_tok);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    stage->program_count = SparkJsonGetArrayElementCount(ctx->doc, progs_tok);
    if (stage->program_count == 0u ||
        stage->program_count > SPARK_MODEL_DESCRIPTION_MAX_PROGRAMS_PER_STAGE) {
        SparkSetError(ctx->err, ctx->err_cap, "stage '%s' program count is outside the supported range",
            stage->name);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    stage->programs = (SparkModelProgramDescription *)md_alloc_zero(
        stage->program_count, sizeof(*stage->programs));
    if (stage->programs == 0) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    for (i = 0u; i < stage->program_count; ++i) {
        int32_t prog_tok = SparkJsonGetArrayElement(ctx->doc, progs_tok, i);
        status = md_parse_prog(ctx, prog_tok, &stage->programs[i]);
        if (status != SPARK_STATUS_OK) {
            return status;
        }
    }
    return md_check_unique_progs(ctx, stage);
}

static SparkStatus md_parse_root_meta(const MdCtx *ctx, int32_t root_tok,
    SparkModelDescription *desc)
{
    int32_t schema_tok = SparkJsonFindObjectMember(ctx->doc, root_tok, "schema_version");
    int32_t model_tok = -1;
    SparkStatus status;
    if (schema_tok < 0 ||
        SparkJsonGetUInt32(ctx->doc, schema_tok, &desc->schema_version) != SPARK_STATUS_OK ||
        desc->schema_version != SPARK_MODEL_DESCRIPTION_SCHEMA_VERSION) {
        SparkSetError(ctx->err, ctx->err_cap, "unsupported model description schema_version");
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    status = md_get_req_obj(ctx, root_tok, "model", &model_tok);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    status = md_copy_req_str(ctx, model_tok, "id", &desc->model_id);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    return md_copy_req_str(ctx, model_tok, "revision", &desc->model_revision);
}

static SparkStatus md_parse_opt_sections(const MdCtx *ctx, int32_t root_tok,
    SparkModelDescription *desc)
{
    int32_t tok = SparkJsonFindObjectMember(ctx->doc, root_tok, "tokenizer");
    int32_t meta_tok;
    if (tok >= 0) {
        int32_t path_tok;
        if (!SparkJsonTokenIsType(ctx->doc, tok, SPARK_JSON_TOKEN_OBJECT)) {
            SparkSetError(ctx->err, ctx->err_cap, "tokenizer must be an object");
            SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
        }
        path_tok = SparkJsonFindObjectMember(ctx->doc, tok, "path");
        if (path_tok >= 0) {
            SparkStatus status;
            if (!SparkJsonTokenIsType(ctx->doc, path_tok, SPARK_JSON_TOKEN_STRING)) {
                SparkSetError(ctx->err, ctx->err_cap, "tokenizer path must be a string");
                SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
            }
            status = SparkJsonCopyString(ctx->doc, path_tok, &desc->tokenizer_asset_path);
            if (status != SPARK_STATUS_OK) {
                SparkSetError(ctx->err, ctx->err_cap, "cannot decode tokenizer path");
                return status;
            }
        }
    }
    meta_tok = SparkJsonFindObjectMember(ctx->doc, root_tok, "metadata");
    if (meta_tok >= 0) {
        if (!SparkJsonTokenIsType(ctx->doc, meta_tok, SPARK_JSON_TOKEN_OBJECT)) {
            SparkSetError(ctx->err, ctx->err_cap, "metadata must be an object");
            SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
        }
        return SparkJsonCopyRawValue(ctx->doc, meta_tok, &desc->metadata_json,
            &desc->metadata_json_bytes);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus md_parse_stages(const MdCtx *ctx, int32_t root_tok,
    SparkModelDescription *desc)
{
    int32_t stages_tok = -1;
    uint32_t i;
    SparkStatus status = md_get_req_arr(ctx, root_tok, "stages", &stages_tok);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    desc->stage_count = SparkJsonGetArrayElementCount(ctx->doc, stages_tok);
    if (desc->stage_count == 0u || desc->stage_count > SPARK_MODEL_DESCRIPTION_MAX_STAGES) {
        SparkSetError(ctx->err, ctx->err_cap, "stage count is outside the supported range");
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    desc->stages = (SparkModelStageDescription *)md_alloc_zero(
        desc->stage_count, sizeof(*desc->stages));
    if (desc->stages == 0) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    for (i = 0u; i < desc->stage_count; ++i) {
        int32_t stage_tok = SparkJsonGetArrayElement(ctx->doc, stages_tok, i);
        status = md_parse_stage(ctx, stage_tok, &desc->stages[i]);
        if (status != SPARK_STATUS_OK) {
            return status;
        }
    }
    return md_check_unique_names(ctx, &(const MdNameList){
        desc->stages, desc->stage_count, sizeof(*desc->stages),
        offsetof(SparkModelStageDescription, name), 0 });
}

static SparkStatus md_load_doc(const MdCtx *ctx, const char *path,
    SparkModelDescription *desc)
{
    int32_t root_tok = SparkJsonGetRootToken(ctx->doc);
    SparkStatus status;
    if (!SparkJsonTokenIsType(ctx->doc, root_tok, SPARK_JSON_TOKEN_OBJECT)) {
        SparkSetError(ctx->err, ctx->err_cap, "model description root must be an object");
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    status = md_parse_root_meta(ctx, root_tok, desc);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    status = md_parse_opt_sections(ctx, root_tok, desc);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    status = md_parse_stages(ctx, root_tok, desc);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    status = SparkSha256File(path, desc->source_sha256);
    if (status != SPARK_STATUS_OK) {
        SparkSetError(ctx->err, ctx->err_cap, "cannot hash model description '%s'", path);
        return status;
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkLoadModelDescription(const char *path, SparkModelDescription *description,
    char *error_buffer, uint32_t error_buffer_bytes)
{
    SparkJsonDocument document;
    MdCtx ctx;
    SparkStatus status;
    if (path == 0 || description == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (error_buffer != 0 && error_buffer_bytes != 0u) {
        error_buffer[0] = '\0';
    }
    SparkModelDescriptionDestroy(description);
    SparkJsonDocumentReset(&document);
    status = SparkJsonLoadFile(path, &document);
    if (status != SPARK_STATUS_OK) {
        SparkSetError(error_buffer, error_buffer_bytes, "cannot parse model description '%s'", path);
        return status;
    }
    ctx.doc = &document;
    ctx.err = error_buffer;
    ctx.err_cap = error_buffer_bytes;
    status = md_load_doc(&ctx, path, description);
    SparkJsonDocumentDestroy(&document);
    if (status != SPARK_STATUS_OK) {
        SparkModelDescriptionDestroy(description);
    }
    return status;
}

static const void *md_find_named(const void *items, uint32_t count,
    size_t stride, size_t name_off, const char *target)
{
    const uint8_t *base = (const uint8_t *)items;
    uint32_t i;
    if (base == 0 || target == 0) {
        return 0;
    }
    for (i = 0u; i < count; ++i) {
        const uint8_t *elem = base + (size_t)i * stride;
        const char *name = 0;
        memcpy(&name, elem + name_off, sizeof(name));
        if (name != 0 && strcmp(name, target) == 0) {
            return elem;
        }
    }
    return 0;
}

const SparkModelStageDescription *SparkFindModelStage(const SparkModelDescription *description,
    const char *stage_name)
{
    return description == 0 ? 0 : (const SparkModelStageDescription *)md_find_named(
        description->stages, description->stage_count, sizeof(*description->stages),
        offsetof(SparkModelStageDescription, name), stage_name);
}

const SparkModelProgramDescription *SparkFindModelProgram(const SparkModelStageDescription *stage,
    const char *program_name)
{
    return stage == 0 ? 0 : (const SparkModelProgramDescription *)md_find_named(
        stage->programs, stage->program_count, sizeof(*stage->programs),
        offsetof(SparkModelProgramDescription, name), program_name);
}
