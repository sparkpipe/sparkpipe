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

static bool is_source_file(const char *path)
{
    return has_suffix(path, ".c") || has_suffix(path, ".h") ||
           has_suffix(path, ".cu") || has_suffix(path, ".cuh") ||
           has_suffix(path, ".py");
}

static bool is_word_char(unsigned char c)
{
    return isalnum(c) || c == '_';
}

static bool contains_word(const char *text, const char *word)
{
    size_t wlen = strlen(word);
    const char *p = text;
    while ((p = strstr(p, word)) != NULL) {
        bool left_ok = (p == text) || !is_word_char((unsigned char)p[-1]);
        bool right_ok = !is_word_char((unsigned char)p[wlen]);
        if (left_ok && right_ok) return true;
        p += 1;
    }
    return false;
}

typedef void (*visit_fn)(const char *path, const char *text, void *ctx);

static void walk_dir(const char *dir, visit_fn fn, void *ctx)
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
            walk_dir(child, fn, ctx);
        } else if (S_ISREG(st.st_mode) && is_source_file(child)) {
            char *text = read_file_all(child);
            if (text) {
                fn(child, text, ctx);
                free(text);
            }
        }
    }
    closedir(dp);
}

static void check_module_file(const char *path, const char *text, void *ctx)
{
    (void)ctx;
    static const char *const banned[] = {
        "SparkKvSnapshotStoreOpen(",
        "SparkKvSnapshotPrune(",
        "SparkKvPageCacheAttachSnapshot(",
        "SparkKvSnapshotBinaryDigest("
    };
    for (size_t i = 0; i < sizeof(banned) / sizeof(banned[0]); i++) {
        if (strstr(text, banned[i]) != NULL) {
            fprintf(stderr, "FAIL %s calls %s; the common binding owns the snapshot store\n", path, banned[i]);
            g_failures++;
        }
    }
    if (strstr(text, "SparkStageKvBindingInitialize(") != NULL &&
        strstr(text, "SparkStageKvBindingKvStoreCounters(") == NULL) {
        fprintf(stderr, "FAIL %s initializes the KV binding but never exports its store counters\n", path);
        g_failures++;
    }
}

static void check_runtime_file(const char *path, const char *text, void *ctx)
{
    (void)ctx;
    if (strstr(text, "SparkKvSnapshotPrune(") != NULL) {
        fprintf(stderr, "FAIL %s prunes the snapshot store\n", path);
        g_failures++;
    }
}

typedef struct {
    regex_t rx_table_field;
} GlobalCtx;

static void check_global_file(const char *path, const char *text, void *ctx)
{
    GlobalCtx *g = (GlobalCtx *)ctx;
    if (has_suffix(path, "tests/test_kv_snapshot_law.c")) return;
    if (contains_word(text, "layout_fingerprint") || contains_word(text, "kv_layout_fingerprint")) {
        fprintf(stderr, "FAIL %s still names a KV layout fingerprint string\n", path);
        g_failures++;
    }
    if (strstr(text, "SparkKvModelTable") != NULL &&
        regexec(&g->rx_table_field, text, 0, NULL, 0) == 0) {
        fprintf(stderr, "FAIL %s sets a deleted SparkKvModelTable string\n", path);
        g_failures++;
    }
    if (strstr(text, "driver_snapshot.submitted_count") != NULL &&
        strstr(text, "driver_snapshot.kv_store") == NULL) {
        fprintf(stderr, "FAIL %s builds an adapter snapshot without forwarding kv_store\n", path);
        g_failures++;
    }
    if (contains_word(text, "save_drain")) {
        fprintf(stderr, "FAIL %s names save_drain\n", path);
        g_failures++;
    }
}

int main(void)
{
    walk_dir("modules", check_module_file, NULL);
    walk_dir("runtime", check_runtime_file, NULL);

    char *table = read_file_all("include/sparkpipe/spark_kv_model_table.h");
    if (!table) {
        fprintf(stderr, "FAIL include/sparkpipe/spark_kv_model_table.h missing\n");
        g_failures++;
    } else {
        const char *start = strstr(table, "typedef struct SparkKvModelTable");
        const char *brace = start ? strchr(start, '{') : NULL;
        const char *end = brace ? strstr(brace, "} SparkKvModelTable;") : NULL;
        if (!brace || !end) {
            fprintf(stderr, "FAIL SparkKvModelTable definition not found\n");
            g_failures++;
        } else {
            size_t len = (size_t)(end - brace);
            char *body = (char *)malloc(len + 1u);
            if (body) {
                memcpy(body, brace, len);
                body[len] = '\0';
                static const char *const dead_fields[] = {
                    "model_id", "model_revision", "cache_layout_fingerprint"
                };
                for (size_t i = 0; i < 3u; i++) {
                    if (contains_word(body, dead_fields[i])) {
                        fprintf(stderr, "FAIL SparkKvModelTable still declares %s\n", dead_fields[i]);
                        g_failures++;
                    }
                }
                free(body);
            }
        }
        free(table);
    }

    GlobalCtx gctx;
    if (regcomp(&gctx.rx_table_field,
                "(^|[^A-Za-z0-9_])table[ \t]*(->|\\.)[ \t]*(model_id|model_revision|cache_layout_fingerprint)([^A-Za-z0-9_]|$)",
                REG_EXTENDED | REG_NOSUB) != 0) {
        fprintf(stderr, "FAIL regex compile\n");
        return 1;
    }

    static const char *const dirs[] = {
        "cache", "runtime", "include", "modules", "model-families",
        "common", "src", "node", "tests", "tools"
    };
    for (size_t i = 0; i < sizeof(dirs) / sizeof(dirs[0]); i++) {
        walk_dir(dirs[i], check_global_file, &gctx);
    }
    regfree(&gctx.rx_table_field);

    if (g_failures > 0) return 1;
    puts("PASS kv snapshot law: only the binding opens and attaches the store, binding users export its counters, layout strings gone, adapter snapshots forward kv_store");
    return 0;
}
