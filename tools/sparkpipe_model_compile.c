#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "sparkpipe/spark_driver_compiler.h"

#define SPARK_MODEL_COMPILE_MAX_EXTRA_ARGUMENTS 64u

typedef struct ModelCompileCli {
    const char *model_path;
    const char *stage_name;
    const char *library_root;
    const char *output_dir;
    const char *compiler_path;
    const char *include_dir;
    const char *extra_args[SPARK_MODEL_COMPILE_MAX_EXTRA_ARGUMENTS];
    uint32_t extra_count;
} ModelCompileCli;

static void spark_print_usage(const char *program_name)
{
    fprintf(
        stderr,
        "usage: %s --model FILE --library DIR --output DIR "
        "[--stage NAME] [--cc PROGRAM] [--include DIR] [--cc-arg ARG ...]\n"
        "       omit --stage to compile every stage into one model package\n",
        program_name);
}

static int32_t parse_compile_flag(const char *flag, const char *val, ModelCompileCli *cli)
{
    struct {
        const char *name;
        const char **slot;
    } table[] = {
        {"--model", &cli->model_path},
        {"--stage", &cli->stage_name},
        {"--library", &cli->library_root},
        {"--output", &cli->output_dir},
        {"--cc", &cli->compiler_path},
        {"--include", &cli->include_dir}
    };
    for (uint32_t i = 0u; i < 6u; ++i) {
        if (strcmp(flag, table[i].name) == 0) {
            *table[i].slot = val;
            return 1;
        }
    }
    return 0;
}

static int32_t parse_compile_cli(int32_t argc, char **argv, ModelCompileCli *cli)
{
    int32_t idx;
    memset(cli, 0, sizeof(*cli));
    cli->compiler_path = "cc";
    cli->include_dir = "include";
    for (idx = 1; idx < argc; ++idx) {
        if (idx + 1 >= argc) {
            spark_print_usage(argv[0]);
            return 2;
        }
        if (parse_compile_flag(argv[idx], argv[idx + 1], cli) != 0) {
            ++idx;
            continue;
        }
        if (strcmp(argv[idx], "--cc-arg") == 0) {
            if (cli->extra_count >= SPARK_MODEL_COMPILE_MAX_EXTRA_ARGUMENTS) {
                fprintf(stderr, "too many compiler arguments\n");
                return 2;
            }
            cli->extra_args[cli->extra_count++] = argv[++idx];
            continue;
        }
        spark_print_usage(argv[0]);
        return 2;
    }
    return 0;
}

static int32_t run_compile_stage(const ModelCompileCli *cli)
{
    SparkDriverCompileRequest req;
    SparkDriverCompileReport rep;
    char error_buffer[1024];
    SparkStatus status;
    memset(&req, 0, sizeof(req));
    memset(&rep, 0, sizeof(rep));
    req.model_description_path = cli->model_path;
    req.stage_name = cli->stage_name;
    req.module_library_root = cli->library_root;
    req.output_directory = cli->output_dir;
    req.compiler_path = cli->compiler_path;
    req.sparkpipe_include_directory = cli->include_dir;
    req.extra_compiler_arguments = cli->extra_args;
    req.extra_compiler_argument_count = cli->extra_count;
    status = SparkCompileModelDriver(&req, &rep, error_buffer, sizeof(error_buffer));
    if (status != SPARK_STATUS_OK) {
        fprintf(stderr, "model driver compile failed: %s: %s\n",
            SparkStatusToString(status), error_buffer);
        return 1;
    }
    printf(
        "driver=%s manifest=%s programs=%" PRIu32 " operations=%" PRIu32
        " unique_link_units=%" PRIu32 " model_sha256=%s compiled_program_sha256=%s driver_sha256=%s\n",
        rep.driver_path, rep.manifest_path, rep.program_count, rep.operation_count,
        rep.unique_link_unit_count, rep.model_description_sha256,
        rep.compiled_program_sha256, rep.driver_sha256);
    return 0;
}

static int32_t run_compile_package(const ModelCompileCli *cli)
{
    SparkModelPackageCompileRequest req;
    SparkModelPackageCompileReport rep;
    char error_buffer[1024];
    SparkStatus status;
    memset(&req, 0, sizeof(req));
    memset(&rep, 0, sizeof(rep));
    req.model_description_path = cli->model_path;
    req.module_library_root = cli->library_root;
    req.output_directory = cli->output_dir;
    req.compiler_path = cli->compiler_path;
    req.sparkpipe_include_directory = cli->include_dir;
    req.extra_compiler_arguments = cli->extra_args;
    req.extra_compiler_argument_count = cli->extra_count;
    status = SparkCompileModelPackage(&req, &rep, error_buffer, sizeof(error_buffer));
    if (status != SPARK_STATUS_OK) {
        fprintf(stderr, "model package compile failed: %s: %s\n",
            SparkStatusToString(status), error_buffer);
        return 1;
    }
    printf(
        "package_manifest=%s stages=%" PRIu32 " programs=%" PRIu32 " operations=%" PRIu32
        " collected_link_units=%" PRIu32 " model_sha256=%s package_manifest_sha256=%s\n",
        rep.package_manifest_path, rep.stage_count, rep.total_program_count,
        rep.total_operation_count, rep.total_collected_link_unit_count,
        rep.model_description_sha256, rep.package_manifest_sha256);
    return 0;
}

int main(int argument_count, char **arguments)
{
    ModelCompileCli cli;
    int32_t parse_rc = parse_compile_cli((int32_t)argument_count, arguments, &cli);
    if (parse_rc != 0) {
        return (int)parse_rc;
    }
    return cli.stage_name != 0
        ? (int)run_compile_stage(&cli)
        : (int)run_compile_package(&cli);
}
