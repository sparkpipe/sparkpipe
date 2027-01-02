#include "tools/sparkpipe_zero_cuda_audit.h"

static void spark_zca_check_binary_arg(const char *path, SparkZcaList *issues)
{
    SparkZcaList hits;
    memset(&hits, 0, sizeof(hits));
    spark_zca_inspect_binary(path, &hits);
    if (hits.count > 0u) {
        char msg[220];
        snprintf(msg, sizeof(msg), "forbidden CUDA DT_NEEDED/ldd %.160s", hits.items[0]);
        spark_zca_add_fmt(issues, path, msg);
    }
}

int main(int argc, char **argv)
{
    SparkZcaList issues;
    int32_t i = 1;
    memset(&issues, 0, sizeof(issues));
    while (i < argc) {
        if (strcmp(argv[i], "--deployment") == 0 && i + 1 < argc) {
            spark_zca_audit_file(argv[++i], false, &issues);
        } else if (strcmp(argv[i], "--receipt") == 0 && i + 1 < argc) {
            spark_zca_audit_file(argv[++i], true, &issues);
        } else if (strcmp(argv[i], "--binary") == 0 && i + 1 < argc) {
            spark_zca_check_binary_arg(argv[++i], &issues);
        } else {
            fprintf(stderr, "FAIL unknown or incomplete argument: %s\n", argv[i]);
            return 1;
        }
        i++;
    }
    if (issues.count > 0u) {
        for (uint32_t k = 0u; k < issues.count; k++) {
            fprintf(stderr, "FAIL %s\n", issues.items[k]);
        }
        return 1;
    }
    printf("PASS zero-cuda & anti-crippled-deployment audit\n");
    return 0;
}
