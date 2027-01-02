#define _POSIX_C_SOURCE 200809L

#include <dirent.h>
#include "guard_test_util.h"

static bool file_exists_regular(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

static size_t count_substr(const char *text, const char *needle) {
    size_t count = 0;
    size_t nlen = strlen(needle);
    const char *p = text;
    for (;;) {
        const char *hit = strstr(p, needle);
        if (hit == NULL) {
            break;
        }
        ++count;
        p = hit + nlen;
    }
    return count;
}

static bool line_defines_global(const char *line) {
    const char *p = line;
    while (*p == ' ' || *p == '\t') {
        ++p;
    }
    if (strncmp(p, "static", 6) == 0 && (p[6] == ' ' || p[6] == '\t')) {
        p += 6;
        while (*p == ' ' || *p == '\t') {
            ++p;
        }
    }
    return strncmp(p, "__global__", 10) == 0;
}

static size_t count_launch_bindings(const char *text) {
    static const char *const keys[] = {"LmGemmLaunch", "LmGemmWeightOnlyLaunch"};
    size_t total = 0;
    for (size_t k = 0; k < 2; ++k) {
        const char *p = text;
        size_t klen = strlen(keys[k]);
        for (;;) {
            const char *hit = strstr(p, keys[k]);
            if (hit == NULL) {
                break;
            }
            bool prev_ok = hit == text || !guard_is_word_char(hit[-1]);
            const char *q = hit + klen;
            while (guard_is_word_char(*q)) {
                ++q;
            }
            while (*q == ' ' || *q == '\t') {
                ++q;
            }
            if (prev_ok && (*q == '<' || *q == '(')) {
                ++total;
            }
            p = hit + klen;
        }
    }
    return total;
}

static size_t count_entry_points(const char *text) {
    size_t total = 0;
    const char *p = text;
    for (;;) {
        const char *hit = strstr(p, "int32_t");
        if (hit == NULL) {
            break;
        }
        bool prev_ok = hit == text || !guard_is_word_char(hit[-1]);
        const char *q = hit + 7;
        if (prev_ok && (*q == ' ' || *q == '\t')) {
            while (*q == ' ' || *q == '\t') {
                ++q;
            }
            if (isalpha((uint8_t)*q) != 0 || *q == '_') {
                while (guard_is_word_char(*q)) {
                    ++q;
                }
                while (*q == ' ' || *q == '\t') {
                    ++q;
                }
                if (*q == '(') {
                    ++total;
                }
            }
        }
        p = hit + 7;
    }
    return total;
}

static size_t count_global_defs(const char *text) {
    size_t defs = 0;
    const char *p = text;
    while (*p != '\0') {
        if (line_defines_global(p)) {
            ++defs;
        }
        const char *nl = strchr(p, '\n');
        if (nl == NULL) {
            break;
        }
        p = nl + 1;
    }
    return defs;
}

static int32_t check_family_dir(const char *name) {
    char cfg_path[512];
    char c_path[512];
    char cu_path[512];
    snprintf(cfg_path, sizeof(cfg_path), "model-families/%s/source/config.h", name);
    snprintf(c_path, sizeof(c_path), "model-families/%s/source/unity.c", name);
    snprintf(cu_path, sizeof(cu_path), "model-families/%s/source/unity.cu", name);

    bool has_cfg = file_exists_regular(cfg_path);
    bool has_c = file_exists_regular(c_path);
    bool has_cu = file_exists_regular(cu_path);
    if (!has_cfg && !has_c && !has_cu) {
        return 0;
    }
    if (!has_cfg || (!has_c && !has_cu)) {
        fprintf(stderr, "FAIL %s: needs config.h and unity.c\n", name);
        return 1;
    }
    const char *unity_path = has_c ? c_path : cu_path;
    GuardBuf cfg = {0};
    GuardBuf unity = {0};
    int32_t failed = 0;
    if (guard_read_file(cfg_path, &cfg) != 0 || guard_read_file(unity_path, &unity) != 0) {
        fprintf(stderr, "FAIL %s: unreadable config or unity file\n", name);
        failed = 1;
    } else {
        if (strstr(cfg.data, "__global__") != NULL || strstr(cfg.data, "__device__") != NULL) {
            fprintf(stderr, "FAIL %s: config.h contains device code\n", name);
            failed = 1;
        }
        size_t defs = count_global_defs(unity.data);
        size_t insts = count_substr(unity.data, "template __global__");
        size_t launches = count_launch_bindings(unity.data);
        size_t entries = count_entry_points(unity.data);
        if (defs != 0) {
            fprintf(stderr, "FAIL %s: unity defines %zu kernels\n", name, defs);
            failed = 1;
        }
        if (insts + launches == 0 && entries == 0) {
            fprintf(stderr, "FAIL %s: unity binds no kernel or entry point\n", name);
            failed = 1;
        }
        printf("  ok   %s: %zu inst, %zu launch, %zu entry, %zu defs\n",
            name, insts, launches, entries, defs);
    }
    guard_buf_free(&cfg);
    guard_buf_free(&unity);
    return failed;
}

int main(void) {
    DIR *dir = opendir("model-families");
    if (dir == NULL) {
        fprintf(stderr, "FAIL cannot open model-families\n");
        return 1;
    }
    int32_t failures = 0;
    size_t checked = 0;
    for (;;) {
        struct dirent *ent = readdir(dir);
        if (ent == NULL) {
            break;
        }
        if (ent->d_name[0] == '.') {
            continue;
        }
        char cfg_path[512];
        char c_path[512];
        char cu_path[512];
        snprintf(cfg_path, sizeof(cfg_path), "model-families/%s/source/config.h", ent->d_name);
        snprintf(c_path, sizeof(c_path), "model-families/%s/source/unity.c", ent->d_name);
        snprintf(cu_path, sizeof(cu_path), "model-families/%s/source/unity.cu", ent->d_name);
        if (file_exists_regular(cfg_path) || file_exists_regular(c_path) || file_exists_regular(cu_path)) {
            ++checked;
            failures += check_family_dir(ent->d_name);
        }
    }
    closedir(dir);
    if (checked == 0) {
        fprintf(stderr, "FAIL no model family source found\n");
        return 1;
    }
    if (failures != 0) {
        printf("FAIL (%d failing)\n", failures);
        return 1;
    }
    printf("PASS (%zu families, 0 failing)\n", checked);
    return 0;
}
