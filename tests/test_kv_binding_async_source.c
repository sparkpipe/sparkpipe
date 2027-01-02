#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <ctype.h>
#include <dirent.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int g_failures = 0;

static void fail_msg(const char *fmt, const char *a, const char *b)
{
    fprintf(stderr, "FAIL ");
    if (b != NULL) {
        fprintf(stderr, fmt, a, b);
    } else if (a != NULL) {
        fprintf(stderr, fmt, a);
    } else {
        fprintf(stderr, "%s", fmt);
    }
    fprintf(stderr, "\n");
    g_failures++;
}

static char *read_entire_file(const char *path, size_t *out_len)
{
    FILE *fp = fopen(path, "rb");
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long sz = ftell(fp);
    if (sz < 0) {
        fclose(fp);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    size_t n = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    buf[n] = '\0';
    if (out_len != NULL) {
        *out_len = n;
    }
    return buf;
}

static bool has_suffix(const char *name, const char *const *suffixes, size_t count)
{
    size_t nlen = strlen(name);
    for (size_t i = 0u; i < count; i++) {
        size_t slen = strlen(suffixes[i]);
        if (nlen >= slen && strcmp(name + nlen - slen, suffixes[i]) == 0) {
            return true;
        }
    }
    return false;
}

static bool is_ident_char(unsigned char c)
{
    return isalnum(c) != 0 || c == '_';
}

static bool contains_call_word(const char *text, const char *word)
{
    size_t wlen = strlen(word);
    const char *p = text;
    while ((p = strstr(p, word)) != NULL) {
        bool left_ok = (p == text) || !is_ident_char((unsigned char)p[-1]);
        const char *q = p + wlen;
        while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') {
            q++;
        }
        if (left_ok && *q == '(') {
            return true;
        }
        p += wlen;
    }
    return false;
}

static void check_removed_in_file(const char *path)
{
    static const char *const k_plain[5] = {
        "SparkKvPageStoreCopyResidentPage",
        "SparkKvPageCacheSaveSequence",
        "SparkKvPageCacheSaveChain",
        "SparkKvPageCacheSaveEntry",
        "write_back_degraded_block_count"
    };
    char *text = read_entire_file(path, NULL);
    if (text == NULL) {
        return;
    }
    for (size_t i = 0u; i < 5u; i++) {
        if (strstr(text, k_plain[i]) != NULL) {
            fail_msg("%s still present in %s", k_plain[i], path);
        }
    }
    if (contains_call_word(text, "SparkStageKvBindingFinish")) {
        fail_msg("%s still present in %s", "SparkStageKvBindingFinish(", path);
    }
    free(text);
}

static void walk_removed(const char *dir)
{
    static const char *const k_exts[5] = { ".c", ".h", ".cu", ".cuh", ".inc" };
    DIR *dp = opendir(dir);
    if (dp == NULL) {
        return;
    }
    struct dirent *ent;
    while ((ent = readdir(dp)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
            continue;
        }
        char sub[1024];
        int n = snprintf(sub, sizeof(sub), "%s/%s", dir, ent->d_name);
        if (n <= 0 || (size_t)n >= sizeof(sub)) {
            continue;
        }
        struct stat st;
        if (stat(sub, &st) != 0) {
            continue;
        }
        if (S_ISDIR(st.st_mode)) {
            walk_removed(sub);
        } else if (S_ISREG(st.st_mode) && has_suffix(ent->d_name, k_exts, 5u)) {
            check_removed_in_file(sub);
        }
    }
    closedir(dp);
}

static void check_runtime_file(const char *path)
{
    static const char *const k_ban_calls[4] = { "getenv", "usleep", "nanosleep", "sleep" };
    char *text = read_entire_file(path, NULL);
    if (text == NULL) {
        return;
    }
    if (contains_call_word(text, "cudaMemcpy") || contains_call_word(text, "SparkGpuMemcpy")) {
        fail_msg("synchronous device copy in %s", path, NULL);
    }
    for (size_t i = 0u; i < 4u; i++) {
        if (contains_call_word(text, k_ban_calls[i])) {
            fail_msg("%s() in %s", k_ban_calls[i], path);
        }
    }
    free(text);
}

static void check_finish_body(void)
{
    char *binding = read_entire_file("runtime/stage_kv_binding.c", NULL);
    if (binding == NULL) {
        fail_msg("runtime/stage_kv_binding.c unreadable", NULL, NULL);
        return;
    }
    const char *fn_name = strstr(binding, "KvBindFinishAsync") != NULL
        ? "KvBindFinishAsync" : "SparkStageKvBindingFinishAsync";
    size_t fn_len = strlen(fn_name);
    const char *p = binding;
    const char *open_brace = NULL;
    while ((p = strstr(p, fn_name)) != NULL) {
        bool left_ok = (p == binding) || !is_ident_char((unsigned char)p[-1]);
        const char *q = p + fn_len;
        while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') {
            q++;
        }
        if (left_ok && *q == '(') {
            int pdepth = 1;
            q++;
            while (*q != '\0' && pdepth > 0) {
                if (*q == '(') {
                    pdepth++;
                } else if (*q == ')') {
                    pdepth--;
                }
                q++;
            }
            while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') {
                q++;
            }
            if (*q == '{') {
                open_brace = q + 1;
                break;
            }
        }
        p += fn_len;
    }
    if (open_brace == NULL) {
        fail_msg("%s definition not found", fn_name, NULL);
        free(binding);
        return;
    }
    size_t start = (size_t)(open_brace - binding);
    size_t idx = start;
    int depth = 1;
    while (binding[idx] != '\0' && depth > 0) {
        if (binding[idx] == '{') {
            depth++;
        } else if (binding[idx] == '}') {
            depth--;
        }
        idx++;
    }
    size_t blen = (idx > start) ? (idx - start - 1u) : 0u;
    char *body = (char *)malloc(blen + 1u);
    if (body != NULL) {
        memcpy(body, binding + start, blen);
        body[blen] = '\0';
        static const char *const k_forbid[4] = {
            "binding->mutex", "SparkStageKvBindingLock", "KvBindLock", "cuda"
        };
        for (size_t i = 0u; i < 4u; i++) {
            if (strstr(body, k_forbid[i]) != NULL) {
                fail_msg("%s touches %s", fn_name, k_forbid[i]);
            }
        }
        free(body);
    }
    free(binding);
}

int main(void)
{
    check_runtime_file("runtime/stage_kv_binding.c");
    check_runtime_file("runtime/kv_device_copy.c");

    DIR *dp = opendir("runtime");
    if (dp != NULL) {
        struct dirent *ent;
        while ((ent = readdir(dp)) != NULL) {
            if (strncmp(ent->d_name, "stage_kv_", 9u) == 0) {
                size_t len = strlen(ent->d_name);
                if (len > 2u && strcmp(ent->d_name + len - 2u, ".h") == 0) {
                    char path[512];
                    snprintf(path, sizeof(path), "runtime/%s", ent->d_name);
                    check_runtime_file(path);
                }
            }
        }
        closedir(dp);
    }

    dp = opendir("cache");
    if (dp != NULL) {
        struct dirent *ent;
        while ((ent = readdir(dp)) != NULL) {
            size_t len = strlen(ent->d_name);
            if (len > 2u && strcmp(ent->d_name + len - 2u, ".c") == 0) {
                char path[512];
                snprintf(path, sizeof(path), "cache/%s", ent->d_name);
                char *text = read_entire_file(path, NULL);
                if (text != NULL) {
                    if (contains_call_word(text, "cudaMemcpy") || contains_call_word(text, "SparkGpuMemcpy")) {
                        fail_msg("synchronous device copy in %s", path, NULL);
                    }
                    free(text);
                }
            }
        }
        closedir(dp);
    }

    static const char *const k_dirs[6] = {
        "cache", "runtime", "include", "modules", "model-families", "common"
    };
    for (size_t i = 0u; i < 6u; i++) {
        walk_removed(k_dirs[i]);
    }

    dp = opendir("tests");
    if (dp != NULL) {
        static const char *const k_test_exts[2] = { ".c", ".py" };
        struct dirent *ent;
        while ((ent = readdir(dp)) != NULL) {
            if (strcmp(ent->d_name, "test_kv_binding_async_source.c") == 0 ||
                strcmp(ent->d_name, "test_kv_binding_async_source.py") == 0) {
                continue;
            }
            if (has_suffix(ent->d_name, k_test_exts, 2u)) {
                char path[512];
                snprintf(path, sizeof(path), "tests/%s", ent->d_name);
                check_removed_in_file(path);
            }
        }
        closedir(dp);
    }

    check_finish_body();

    if (g_failures > 0) {
        return 1;
    }
    printf("PASS kv binding async source contracts: no synchronous copies, removed entry points gone, completion entry lock-free, no sleeps or env switches\n");
    return 0;
}
