#define _POSIX_C_SOURCE 200809L

#include "guard_test_util.h"

static int32_t verify_pattern_selftest(void) {
    static const char *const planted[] = {
        "os.symlink(source, target)",
        "path.symlink_to(source)",
        "if ( symlink(a,b) != 0 )",
        "symlinkat(a, fd, b);",
        "ln -s a b",
        "cd x && ln -sfn $pack $root/packs/",
        "\"ln -sf stage.json config/stage.json\""
    };
    static const char *const clean[] = {
        "path.is_symlink()",
        "os.readlink(path)",
        "S_ISLNK(st.st_mode)",
        "unlink(path)",
        "os.link(temporary, path)",
        "kiln -s",
        "--ln-s",
        "ln a b",
        "lnk -s a b"
    };
    int32_t failures = 0;
    for (size_t i = 0; i < sizeof(planted) / sizeof(planted[0]); ++i) {
        if (!guard_has_link_call(planted[i])) {
            fprintf(stderr, "FAIL pattern missed planted: %s\n", planted[i]);
            ++failures;
        }
    }
    for (size_t i = 0; i < sizeof(clean) / sizeof(clean[0]); ++i) {
        if (guard_has_link_call(clean[i])) {
            fprintf(stderr, "FAIL pattern false hit on clean: %s\n", clean[i]);
            ++failures;
        }
    }
    return failures;
}

static int32_t scan_symlink_file(const char *rel) {
    GuardBuf text = {0};
    if (guard_read_file(rel, &text) != 0) {
        guard_buf_free(&text);
        return 0;
    }
    int32_t hits = 0;
    char *cursor = text.data;
    size_t line_no = 1;
    while (*cursor != '\0') {
        char *nl = strchr(cursor, '\n');
        if (nl != NULL) {
            *nl = '\0';
        }
        if (guard_has_link_call(cursor)) {
            fprintf(stderr, "FAIL %s:%zu creates a link\n", rel, line_no);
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
    int32_t failures = verify_pattern_selftest();
    char *argv[] = {"git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", NULL};
    GuardBuf out = {0};
    int32_t code = 0;
    if (guard_run_argv(argv, &out, &code) != 0 || code != 0) {
        fprintf(stderr, "FAIL git ls-files exited %d\n", code);
        guard_buf_free(&out);
        return 1;
    }
    size_t checked = 0;
    size_t pos = 0;
    while (pos < out.len) {
        const char *rel = out.data + pos;
        size_t slen = strlen(rel);
        pos += slen + 1;
        if (slen == 0) {
            continue;
        }
        struct stat st;
        if (lstat(rel, &st) != 0) {
            continue;
        }
        if (S_ISLNK(st.st_mode)) {
            fprintf(stderr, "FAIL %s: repository holds a symbolic link\n", rel);
            ++failures;
            continue;
        }
        if (!S_ISREG(st.st_mode) || guard_starts_with(rel, "tests/") ||
            guard_ends_with(rel, ".md")) {
            continue;
        }
        ++checked;
        failures += scan_symlink_file(rel);
    }
    guard_buf_free(&out);
    printf("files checked %zu, link creators pending conversion 0, allowed 0\n", checked);
    if (failures != 0) {
        printf("FAIL (%d)\n", failures);
        return 1;
    }
    printf("PASS no symbolic links to data\n");
    return 0;
}
