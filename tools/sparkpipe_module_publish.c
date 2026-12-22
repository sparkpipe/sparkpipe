#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_module_abi.h"
#include "sparkpipe/spark_module_library.h"

#define SPARK_MODULE_PUBLISH_MAX_VALIDATOR_ARGUMENTS 64u

static void spark_print_usage(const char *program_name)
{
    fprintf(
        stderr,
        "usage: %s --library DIR --module ID --target TARGET --link-unit FILE --recipe ID "
        "--execute SYMBOL [--initialize SYMBOL] [--admit SYMBOL] [--snapshot SYMBOL] [--destroy SYMBOL] "
        "[--validator PROGRAM] [--validator-arg ARG ...]\n",
        program_name);
}

static int32_t spark_parse_option(
    const char *argument,
    const char *value,
    SparkModulePublishRequest *request)
{
    struct {
        const char *flag;
        const char **dest;
    } opts[] = {
        {"--library", &request->library_root},
        {"--module", &request->module_id},
        {"--target", &request->target},
        {"--link-unit", &request->link_unit_path},
        {"--recipe", &request->validation_recipe},
        {"--initialize", &request->initialize_symbol},
        {"--execute", &request->execute_symbol},
        {"--admit", &request->admit_symbol},
        {"--snapshot", &request->snapshot_symbol},
        {"--destroy", &request->destroy_symbol},
        {"--validator", &request->validator_path}
    };
    uint32_t count = (uint32_t)(sizeof(opts) / sizeof(opts[0]));
    for (uint32_t i = 0u; i < count; ++i) {
        if (strcmp(argument, opts[i].flag) == 0) {
            *opts[i].dest = value;
            return 1;
        }
    }
    return 0;
}

static int32_t spark_parse_args(
    int32_t argc,
    char **argv,
    SparkModulePublishRequest *request,
    const char **validator_args)
{
    int32_t idx;
    uint32_t val_count = 0u;
    for (idx = 1; idx < argc; ++idx) {
        if (idx + 1 >= argc) {
            spark_print_usage(argv[0]);
            return 2;
        }
        if (spark_parse_option(argv[idx], argv[idx + 1], request) != 0) {
            ++idx;
            continue;
        }
        if (strcmp(argv[idx], "--validator-arg") == 0) {
            if (val_count >= SPARK_MODULE_PUBLISH_MAX_VALIDATOR_ARGUMENTS) {
                fprintf(stderr, "too many validator arguments\n");
                return 2;
            }
            validator_args[val_count++] = argv[++idx];
            continue;
        }
        spark_print_usage(argv[0]);
        return 2;
    }
    request->validator_arguments = validator_args;
    request->validator_argument_count = val_count;
    return 0;
}

int main(int argument_count, char **arguments)
{
    SparkModulePublishRequest request;
    SparkModulePublishReport report;
    const char *validator_arguments[SPARK_MODULE_PUBLISH_MAX_VALIDATOR_ARGUMENTS];
    char error_buffer[1024];
    SparkStatus status;
    int32_t parse_rc;

    memset(&request, 0, sizeof(request));
    memset(&report, 0, sizeof(report));
    request.module_abi_version = SPARK_FIRMWARE_MODULE_ABI_VERSION;
    request.initialize_symbol = "";
    request.admit_symbol = "";
    request.snapshot_symbol = "";
    request.destroy_symbol = "";

    parse_rc = spark_parse_args((int32_t)argument_count, arguments, &request, validator_arguments);
    if (parse_rc != 0) {
        return (int)parse_rc;
    }
    status = SparkPublishValidatedModule(&request, &report, error_buffer, sizeof(error_buffer));
    if (status != SPARK_STATUS_OK) {
        fprintf(stderr, "module publish failed: %s: %s\n", SparkStatusToString(status), error_buffer);
        return 1;
    }
    printf(
        "module=%s target=%s artifact=%s validator=%s kind=%s validation=%s link_unit=%s record=%s\n",
        request.module_id, request.target, report.artifact_sha256, report.validator_sha256,
        SparkModuleLinkUnitKindToString(report.link_unit_kind),
        report.validation_reused ? "reused" : "executed",
        report.stored_link_unit_path, report.active_record_path);
    return 0;
}
