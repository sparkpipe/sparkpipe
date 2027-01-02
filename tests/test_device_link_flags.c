#define _POSIX_C_SOURCE 200809L

#include "guard_test_util.h"

static int32_t write_text_file(const char *path, const char *text) {
    FILE *fp = fopen(path, "wb");
    if (fp == NULL) {
        return -1;
    }
    size_t n = strlen(text);
    int32_t failed = 0;
    if (n > 0 && fwrite(text, 1, n, fp) != n) {
        failed = -1;
    }
    if (fclose(fp) != 0) {
        failed = -1;
    }
    return failed;
}

static int32_t check_flag_line(const char *line) {
    if (guard_starts_with(line, "SPARKPIPE_CUDA_DRIVER_LINK=") &&
        strcmp(line, "SPARKPIPE_CUDA_DRIVER_LINK=") != 0) {
        fprintf(stderr, "FAIL non-empty %s\n", line);
        return 1;
    }
    if (guard_starts_with(line, "SPARKPIPE_CUDA_RUNTIME_LINK=") &&
        strcmp(line, "SPARKPIPE_CUDA_RUNTIME_LINK=") != 0) {
        fprintf(stderr, "FAIL non-empty %s\n", line);
        return 1;
    }
    if (guard_has_vendor_token(line)) {
        fprintf(stderr, "FAIL vendor token in %s\n", line);
        return 1;
    }
    return 0;
}

static int32_t inspect_make_flags(const char *mk_path, const char *cuda_arg) {
    char *argv[] = {
        "make", "--no-print-directory", "-n", "-f", "Makefile", "-f",
        (char *)mk_path, (char *)cuda_arg, "SPARKPIPE_DEVICE=nvrm", "print-link-flags", NULL
    };
    GuardBuf out = {0};
    int32_t code = 0;
    int32_t failures = 0;
    if (guard_run_argv(argv, &out, &code) != 0 || code != 0) {
        fprintf(stderr, "FAIL make print-link-flags exited %d\n", code);
        guard_buf_free(&out);
        return 1;
    }
    char *cursor = out.data;
    while (*cursor != '\0') {
        char *nl = strchr(cursor, '\n');
        if (nl != NULL) {
            *nl = '\0';
        }
        failures += check_flag_line(cursor);
        if (nl == NULL) {
            break;
        }
        cursor = nl + 1;
    }
    guard_buf_free(&out);
    return failures;
}

int main(void) {
    char tmp_dir[] = "/tmp/sparkpipe_link_flags_XXXXXX";
    if (mkdtemp(tmp_dir) == NULL) {
        fprintf(stderr, "FAIL mkdtemp\n");
        return 1;
    }
    char cuda_dir[128];
    char lib64_dir[128];
    char fake_so[128];
    char mk_path[128];
    char cuda_arg[128];
    snprintf(cuda_dir, sizeof(cuda_dir), "%s/cuda", tmp_dir);
    snprintf(lib64_dir, sizeof(lib64_dir), "%s/cuda/lib64", tmp_dir);
    snprintf(fake_so, sizeof(fake_so), "%s/cuda/lib64/libcudart.so", tmp_dir);
    snprintf(mk_path, sizeof(mk_path), "%s/print.mk", tmp_dir);
    snprintf(cuda_arg, sizeof(cuda_arg), "CUDA_HOME=%s/cuda", tmp_dir);

    int32_t failures = 0;
    if (mkdir(cuda_dir, 0700) != 0 || mkdir(lib64_dir, 0700) != 0 ||
        write_text_file(fake_so, "") != 0 ||
        write_text_file(
            mk_path,
            "print-link-flags:\n"
            "\t@echo LDFLAGS=$(LDFLAGS)\n"
            "\t@echo LDLIBS=$(LDLIBS)\n"
            "\t@echo SPARKPIPE_CUDA_DRIVER_LINK=$(SPARKPIPE_CUDA_DRIVER_LINK)\n"
            "\t@echo SPARKPIPE_CUDA_RUNTIME_LINK=$(SPARKPIPE_CUDA_RUNTIME_LINK)\n") != 0) {
        fprintf(stderr, "FAIL temp fixture setup\n");
        failures = 1;
    } else {
        failures = inspect_make_flags(mk_path, cuda_arg);
    }

    unlink(fake_so);
    unlink(mk_path);
    rmdir(lib64_dir);
    rmdir(cuda_dir);
    rmdir(tmp_dir);

    if (failures != 0) {
        printf("FAIL (%d)\n", failures);
        return 1;
    }
    printf("PASS device link flags\n");
    return 0;
}
