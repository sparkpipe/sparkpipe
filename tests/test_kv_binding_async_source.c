#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <ctype.h>
#include <dirent.h>
#include <regex.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int g_failures = 0;

static char *read_file_all(const char *path)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    rewind(fp);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    size_t n = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    buf[n] = '\0';
    return buf;
}

static bool has_suffix(const char *path, const char *suf)
{
    size_t lp = strlen(path);
    size_t ls = strlen(suf);
    return lp >= ls && strcmp(path + lp - ls, suf) == 0;
}

static bool has_prefix(const char *s, const char *pre)
{
    return strncmp(s, pre, strlen(pre)) == 0;
}

static bool is_scan_ext(const char *path)
{
    return has_suffix(path, ".c") || has_suffix(path, ".h") ||
           has_suffix(path, ".cu") || has_suffix(path, ".cuh") ||
           has_suffix(path, ".inc");
}

typedef struct {
    regex_t rx_sync_copy;
    regex_t rx_finish_old;
    regex_t rx_sleep_env;
} AsyncCtx;

static void check_removed_in_file(const char *path, const char *text, const AsyncCtx *ctx)
{
    if (has_suffix(path, "tests/test_kv_binding_async_source.c")) return;
    static const char *const literals[] = {
        "SparkKvPageStoreCopyResidentPage",
        "SparkKvPageCacheSaveSequence",
        "SparkKvPageCacheSaveChain",
        "SparkKvPageCacheSaveEntry",
        "write_back_degraded_block_count"
    };
    for (size_t i = 0; i < sizeof(literals) / sizeof(literals[0]); i++) {
        if (strstr(text, literals[i]) != NULL) {
            fprintf(stderr, "FAIL %s still present in %s\n", literals[i], path);
            g_failures++;
        }
    }
    if (regexec(&ctx->rx_finish_old, text, 0, NULL, 0) == 0) {
        fprintf(stderr, "FAIL SparkStageKvBindingFinish( still present in %s\n", path);
        g_failures++;
    }
}

static void walk_removed(const char *dir, const AsyncCtx *ctx)
{
    DIR *dp = opendir(dir);
    if (!dp) return;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        if (strcmp(de->d_name, "build") == 0) continue;
        char child[4096];
        int n = snprintf(child, sizeof(child), "%s/%s", dir, de->d_name);
        if (n <= 0 || (size_t)n >= sizeof(child)) continue;
        struct stat st;
        if (stat(child, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            walk_removed(child, ctx);
        } else if (S_ISREG(st.st_mode) && is_scan_ext(child)) {
            char *text = read_file_all(child);
            if (text) {
                check_removed_in_file(child, text, ctx);
                free(text);
            }
        }
    }
    closedir(dp);
}

static void check_runtime_or_cache_file(const char *path, const AsyncCtx *ctx, bool is_runtime)
{
    char *text = read_file_all(path);
    if (!text) return;
    if (regexec(&ctx->rx_sync_copy, text, 0, NULL, 0) == 0) {
        fprintf(stderr, "FAIL synchronous device copy in %s\n", path);
        g_failures++;
    }
    if (is_runtime && regexec(&ctx->rx_sleep_env, text, 0, NULL, 0) == 0) {
        fprintf(stderr, "FAIL sleep/getenv call in %s\n", path);
        g_failures++;
    }
    free(text);
}

static char *extract_fn_body(const char *text, const char *name)
{
    size_t nlen = strlen(name);
    const char *p = text;
    while ((p = strstr(p, name)) != NULL) {
        bool left_ok = (p == text) || (!isalnum((unsigned char)p[-1]) && p[-1] != '_');
        const char *after = p + nlen;
        while (*after == ' ' || *after == '\t') after++;
        if (left_ok && *after == '(') {
            const char *ls = p;
            while (ls > text && ls[-1] != '\n') ls--;
            if (isalpha((unsigned char)*ls) || *ls == '_') {
                const char *scan = after + 1;
                while (*scan != '\0' && *scan != ';' && *scan != '{') scan++;
                if (*scan == '{') {
                    size_t start = (size_t)(scan + 1 - text);
                    size_t idx = start;
                    int depth = 1;
                    while (text[idx] != '\0' && depth > 0) {
                        if (text[idx] == '{') depth++;
                        else if (text[idx] == '}') depth--;
                        idx++;
                    }
                    if (depth != 0 || idx <= start) return NULL;
                    size_t len = (idx - 1u) - start;
                    char *out = (char *)malloc(len + 1u);
                    if (!out) return NULL;
                    memcpy(out, text + start, len);
                    out[len] = '\0';
                    return out;
                }
            }
        }
        p += nlen;
    }
    return NULL;
}

int main(void)
{
    AsyncCtx ctx;
    if (regcomp(&ctx.rx_sync_copy, "(^|[^A-Za-z0-9_])(cuda|SparkGpu)Memcpy[ \t]*\\(", REG_EXTENDED | REG_NOSUB) != 0 ||
        regcomp(&ctx.rx_finish_old, "(^|[^A-Za-z0-9_])SparkStageKvBindingFinish[ \t]*\\(", REG_EXTENDED | REG_NOSUB) != 0 ||
        regcomp(&ctx.rx_sleep_env, "(^|[^A-Za-z0-9_])(getenv|usleep|nanosleep|sleep)[ \t]*\\(", REG_EXTENDED | REG_NOSUB) != 0) {
        fprintf(stderr, "FAIL regex compile\n");
        return 1;
    }

    check_runtime_or_cache_file("runtime/stage_kv_binding.c", &ctx, true);
    check_runtime_or_cache_file("runtime/kv_device_copy.c", &ctx, true);
    DIR *dp = opendir("runtime");
    if (dp) {
        struct dirent *de;
        while ((de = readdir(dp)) != NULL) {
            if (has_prefix(de->d_name, "stage_kv_") && has_suffix(de->d_name, ".h")) {
                char p[512];
                snprintf(p, sizeof(p), "runtime/%s", de->d_name);
                check_runtime_or_cache_file(p, &ctx, true);
            }
        }
        closedir(dp);
    }
    dp = opendir("cache");
    if (dp) {
        struct dirent *de;
        while ((de = readdir(dp)) != NULL) {
            if (has_suffix(de->d_name, ".c")) {
                char p[512];
                snprintf(p, sizeof(p), "cache/%s", de->d_name);
                check_runtime_or_cache_file(p, &ctx, false);
            }
        }
        closedir(dp);
    }

    static const char *const scan_dirs[] = {
        "cache", "runtime", "include", "modules", "model-families", "common"
    };
    for (size_t i = 0; i < sizeof(scan_dirs) / sizeof(scan_dirs[0]); i++) {
        walk_removed(scan_dirs[i], &ctx);
    }
    dp = opendir("tests");
    if (dp) {
        struct dirent *de;
        while ((de = readdir(dp)) != NULL) {
            if (has_suffix(de->d_name, ".c") || has_suffix(de->d_name, ".py")) {
                char p[512];
                snprintf(p, sizeof(p), "tests/%s", de->d_name);
                char *text = read_file_all(p);
                if (text) {
                    check_removed_in_file(p, text, &ctx);
                    free(text);
                }
            }
        }
        closedir(dp);
    }

    char *binding = read_file_all("runtime/stage_kv_binding.c");
    if (!binding) {
        fprintf(stderr, "FAIL runtime/stage_kv_binding.c missing\n");
        g_failures++;
    } else {
        const char *fn_name = strstr(binding, "KvBindFinishAsync") ? "KvBindFinishAsync" : "SparkStageKvBindingFinishAsync";
        char *body = extract_fn_body(binding, fn_name);
        if (!body) {
            fprintf(stderr, "FAIL %s definition not found\n", fn_name);
            g_failures++;
        } else {
            static const char *const forb[] = {
                "binding->mutex", "SparkStageKvBindingLock", "KvBindLock", "cuda"
            };
            for (size_t i = 0; i < 4u; i++) {
                if (strstr(body, forb[i]) != NULL) {
                    fprintf(stderr, "FAIL %s touches %s\n", fn_name, forb[i]);
                    g_failures++;
                }
            }
            free(body);
        }
        free(binding);
    }

    regfree(&ctx.rx_sync_copy);
    regfree(&ctx.rx_finish_old);
    regfree(&ctx.rx_sleep_env);

    if (g_failures > 0) return 1;
    puts("PASS kv binding async source contracts: no synchronous copies, removed entry points gone, completion entry lock-free, no sleeps or env switches");
    return 0;
}
