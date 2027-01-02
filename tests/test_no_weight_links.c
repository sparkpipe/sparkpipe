#define _POSIX_C_SOURCE 200809L

#include "guard_test_util.h"

static bool weight_exempt_path(const char *rel) {
    static const char *const prefixes[] = {
        "tests/", "qualification/", "docs/", "references/", "experiments/"
    };
    for (size_t i = 0; i < sizeof(prefixes) / sizeof(prefixes[0]); ++i) {
        if (guard_starts_with(rel, prefixes[i])) {
            return true;
        }
    }
    return guard_ends_with(rel, ".md");
}

static int32_t scan_weight_file(const char *rel) {
    struct stat st;
    if (lstat(rel, &st) != 0 || !S_ISREG(st.st_mode)) {
        return 0;
    }
    GuardBuf text = {0};
    if (guard_read_file(rel, &text) != 0) {
        guard_buf_free(&text);
        return 0;
    }
    int32_t hits = 0;
    bool is_tool = guard_starts_with(rel, "tools/");
    char *cursor = text.data;
    size_t line_no = 1;
    while (*cursor != '\0') {
        char *nl = strchr(cursor, '\n');
        if (nl != NULL) {
            *nl = '\0';
        }
        if (guard_has_link_call(cursor) && strstr(cursor, "is_symlink") == NULL) {
            fprintf(stderr, "FAIL %s:%zu creates symlink\n", rel, line_no);
            ++hits;
        }
        if (is_tool && strstr(cursor, "\"config/stage.json\"") != NULL) {
            fprintf(stderr, "FAIL %s:%zu references config/stage.json\n", rel, line_no);
            ++hits;
        }
        if (nl == NULL) {
            break;
        }
        cursor = nl + 1;
        ++line_no;
    }
    guard_buf_free(&text);
    return hits;
}

int main(void) {
    char *argv[] = {"git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", NULL};
    GuardBuf out = {0};
    int32_t code = 0;
    if (guard_run_argv(argv, &out, &code) != 0 || code != 0) {
        fprintf(stderr, "FAIL git ls-files exited %d\n", code);
        guard_buf_free(&out);
        return 1;
    }
    int32_t failures = 0;
    size_t checked = 0;
    size_t pos = 0;
    while (pos < out.len) {
        const char *rel = out.data + pos;
        size_t slen = strlen(rel);
        pos += slen + 1;
        if (slen == 0 || weight_exempt_path(rel)) {
            continue;
        }
        ++checked;
        failures += scan_weight_file(rel);
    }
    guard_buf_free(&out);
    printf("files checked %zu\n", checked);
    if (failures != 0) {
        printf("FAIL (%d)\n", failures);
        return 1;
    }
    printf("PASS no weight links\n");
    return 0;
}
