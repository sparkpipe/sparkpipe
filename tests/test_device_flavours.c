#define _POSIX_C_SOURCE 200809L

#include "guard_test_util.h"

static int32_t check_bad_flavour(const char *flavour) {
    char arg[64];
    snprintf(arg, sizeof(arg), "SPARKPIPE_DEVICE=%s", flavour);
    char *argv[] = {"make", "-n", arg, "nvrm-device", NULL};
    GuardBuf out = {0};
    int32_t code = 0;
    int32_t rc = guard_run_argv(argv, &out, &code);
    int32_t failed = 0;
    if (rc != 0 || code == 0) {
        fprintf(stderr, "FAIL flavour '%s' did not fail\n", flavour);
        failed = 1;
    } else if (strstr(out.data, "is not a device flavour; the flavours are nvrm") == NULL) {
        fprintf(stderr, "FAIL flavour '%s' wrong diagnostic\n", flavour);
        failed = 1;
    }
    guard_buf_free(&out);
    return failed;
}

static int32_t check_nvrm_plan(void) {
    char *argv[] = {"make", "-n", "-B", "SPARKPIPE_DEVICE=nvrm", "nvrm-device", NULL};
    GuardBuf out = {0};
    int32_t code = 0;
    int32_t failed = 0;
    if (guard_run_argv(argv, &out, &code) != 0 || code != 0) {
        fprintf(stderr, "FAIL nvrm-device dry run failed\n");
        failed = 1;
    } else if (strstr(out.data, "libsparkpipe_device_nvrm.so") == NULL) {
        fprintf(stderr, "FAIL nvrm-device plan missing .so target\n");
        failed = 1;
    } else if (guard_has_vendor_token(out.data)) {
        fprintf(stderr, "FAIL nvrm-device plan contains vendor CUDA token\n");
        failed = 1;
    }
    guard_buf_free(&out);
    return failed;
}

static int32_t check_default_matches_nvrm(void) {
    char *argv_def[] = {"make", "-n", "-B", "all", NULL};
    char *argv_nvrm[] = {"make", "-n", "-B", "SPARKPIPE_DEVICE=nvrm", "all", NULL};
    GuardBuf out_def = {0};
    GuardBuf out_nvrm = {0};
    int32_t code_def = 0;
    int32_t code_nvrm = 0;
    int32_t failed = 0;
    if (guard_run_argv(argv_def, &out_def, &code_def) != 0 || code_def != 0 ||
        guard_run_argv(argv_nvrm, &out_nvrm, &code_nvrm) != 0 || code_nvrm != 0) {
        fprintf(stderr, "FAIL make -n -B all failed\n");
        failed = 1;
    } else if (strcmp(out_def.data, out_nvrm.data) != 0) {
        fprintf(stderr, "FAIL default make all differs from SPARKPIPE_DEVICE=nvrm\n");
        failed = 1;
    } else if (strstr(out_def.data, "libsparkpipe_device_nvrm.so") == NULL) {
        fprintf(stderr, "FAIL default make all missing nvrm device library\n");
        failed = 1;
    }
    guard_buf_free(&out_def);
    guard_buf_free(&out_nvrm);
    return failed;
}

static int32_t check_nvrm_elf_needed(void) {
    char *argv_mk[] = {"make", "-s", "nvrm-device", NULL};
    GuardBuf out_mk = {0};
    int32_t code_mk = 0;
    if (guard_run_argv(argv_mk, &out_mk, &code_mk) != 0 || code_mk != 0) {
        fprintf(stderr, "FAIL make -s nvrm-device failed\n");
        guard_buf_free(&out_mk);
        return 1;
    }
    guard_buf_free(&out_mk);

    char *argv_elf[] = {"readelf", "-d", "build/runtime_libs/libsparkpipe_device_nvrm.so", NULL};
    GuardBuf out_elf = {0};
    int32_t code_elf = 0;
    int32_t failed = 0;
    if (guard_run_argv(argv_elf, &out_elf, &code_elf) != 0 || code_elf != 0) {
        fprintf(stderr, "FAIL readelf -d failed\n");
        failed = 1;
    } else {
        char *cursor = out_elf.data;
        while (*cursor != '\0') {
            char *nl = strchr(cursor, '\n');
            if (nl != NULL) {
                *nl = '\0';
            }
            if (strstr(cursor, "(NEEDED)") != NULL && guard_has_vendor_token(cursor)) {
                fprintf(stderr, "FAIL NEEDED vendor lib: %s\n", cursor);
                failed = 1;
            }
            if (nl == NULL) {
                break;
            }
            cursor = nl + 1;
        }
    }
    guard_buf_free(&out_elf);
    return failed;
}

int main(void) {
    static const char *const bad[] = {"cuda", "rocm", "cuda nvrm", ""};
    int32_t failures = 0;
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); ++i) {
        failures += check_bad_flavour(bad[i]);
    }
    failures += check_nvrm_plan();
    failures += check_default_matches_nvrm();
    failures += check_nvrm_elf_needed();
    if (failures != 0) {
        printf("FAIL (%d)\n", failures);
        return 1;
    }
    printf("PASS device flavours\n");
    return 0;
}
