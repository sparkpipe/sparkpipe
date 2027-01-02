#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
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

static char *read_entire_file(const char *path)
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
    return buf;
}

static bool has_source_suffix(const char *name)
{
    static const char *const k_exts[5] = { ".c", ".h", ".cu", ".cuh", ".py" };
    size_t nlen = strlen(name);
    for (size_t i = 0u; i < 5u; i++) {
        size_t slen = strlen(k_exts[i]);
        if (nlen >= slen && strcmp(name + nlen - slen, k_exts[i]) == 0) {
            return true;
        }
    }
    return false;
}

static bool is_ident_char(unsigned char c)
{
    return isalnum(c) != 0 || c == '_';
}

static bool contains_whole_word(const char *text, const char *word)
{
    size_t wlen = strlen(word);
    const char *p = text;
    while ((p = strstr(p, word)) != NULL) {
        bool left_ok = (p == text) || !is_ident_char((unsigned char)p[-1]);
        bool right_ok = !is_ident_char((unsigned char)p[wlen]);
        if (left_ok && right_ok) {
            return true;
        }
        p += wlen;
    }
    return false;
}

static void check_modules_file(const char *path)
{
    static const char *const k_forbid[4] = {
        "SparkKvSnapshotStoreOpen(",
        "SparkKvSnapshotPrune(",
        "SparkKvPageCacheAttachSnapshot(",
        "SparkKvSnapshotBinaryDigest("
    };
    char *text = read_entire_file(path);
    if (text == NULL) {
        return;
    }
    for (size_t i = 0u; i < 4u; i++) {
        if (strstr(text, k_forbid[i]) != NULL) {
            fail_msg("%s calls %s; the common binding owns the snapshot store", path, k_forbid[i]);
        }
    }
    if (strstr(text, "SparkStageKvBindingInitialize(") != NULL &&
        strstr(text, "SparkStageKvBindingKvStoreCounters(") == NULL) {
        fail_msg("%s initializes the KV binding but never exports its store counters", path, NULL);
    }
    free(text);
}

static void check_runtime_file(const char *path)
{
    char *text = read_entire_file(path);
    if (text == NULL) {
        return;
    }
    if (strstr(text, "SparkKvSnapshotPrune(") != NULL) {
        fail_msg("%s prunes the snapshot store", path, NULL);
    }
    free(text);
}

static regex_t g_re_table_field;

static void check_global_file(const char *path)
{
    if (strcmp(path, "tests/test_kv_snapshot_law.c") == 0 ||
        strcmp(path, "tests/test_kv_snapshot_law.py") == 0) {
        return;
    }
    char *text = read_entire_file(path);
    if (text == NULL) {
        return;
    }
    if (contains_whole_word(text, "layout_fingerprint") ||
        contains_whole_word(text, "kv_layout_fingerprint")) {
        fail_msg("%s still names a KV layout fingerprint string", path, NULL);
    }
    if (strstr(text, "SparkKvModelTable") != NULL &&
        regexec(&g_re_table_field, text, 0u, NULL, 0) == 0) {
        fail_msg("%s sets a deleted SparkKvModelTable string", path, NULL);
    }
    if (strstr(text, "driver_snapshot.submitted_count") != NULL &&
        strstr(text, "driver_snapshot.kv_store") == NULL) {
        fail_msg("%s builds an adapter snapshot without forwarding kv_store", path, NULL);
    }
    if (contains_whole_word(text, "save_drain")) {
        fail_msg("%s names save_drain", path, NULL);
    }
    free(text);
}

static void walk_dir(const char *dir, void (*fn)(const char *))
{
    DIR *dp = opendir(dir);
    if (dp == NULL) {
        return;
    }
    struct dirent *ent;
    while ((ent = readdir(dp)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 ||
            strcmp(ent->d_name, "..") == 0 ||
            strcmp(ent->d_name, "build") == 0) {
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
            walk_dir(sub, fn);
        } else if (S_ISREG(st.st_mode) && has_source_suffix(ent->d_name)) {
            fn(sub);
        }
    }
    closedir(dp);
}

static void check_model_table_header(void)
{
    char *table = read_entire_file("include/sparkpipe/spark_kv_model_table.h");
    if (table == NULL) {
        fail_msg("include/sparkpipe/spark_kv_model_table.h unreadable", NULL, NULL);
        return;
    }
    const char *start = strstr(table, "typedef struct SparkKvModelTable");
    const char *brace = (start != NULL) ? strchr(start, '{') : NULL;
    const char *end = (brace != NULL) ? strstr(brace, "} SparkKvModelTable;") : NULL;
    if (brace == NULL || end == NULL) {
        fail_msg("SparkKvModelTable definition not found", NULL, NULL);
        free(table);
        return;
    }
    size_t blen = (size_t)(end - brace);
    char *body = (char *)malloc(blen + 1u);
    if (body != NULL) {
        memcpy(body, brace, blen);
        body[blen] = '\0';
        static const char *const k_fields[3] = {
            "model_id", "model_revision", "cache_layout_fingerprint"
        };
        for (size_t i = 0u; i < 3u; i++) {
            if (contains_whole_word(body, k_fields[i])) {
                fail_msg("SparkKvModelTable still declares %s", k_fields[i], NULL);
            }
        }
        free(body);
    }
    free(table);
}

int main(void)
{
    if (regcomp(&g_re_table_field,
            "(^|[^A-Za-z0-9_])table[[:space:]]*(->|\\.)[[:space:]]*(model_id|model_revision|cache_layout_fingerprint)([^A-Za-z0-9_]|$)",
            REG_EXTENDED) != 0) {
        fail_msg("regex compile failed", NULL, NULL);
        return 1;
    }

    walk_dir("modules", check_modules_file);
    walk_dir("runtime", check_runtime_file);
    check_model_table_header();

    static const char *const k_dirs[10] = {
        "cache", "runtime", "include", "modules", "model-families",
        "common", "src", "node", "tests", "tools"
    };
    for (size_t i = 0u; i < 10u; i++) {
        walk_dir(k_dirs[i], check_global_file);
    }

    regfree(&g_re_table_field);

    if (g_failures > 0) {
        return 1;
    }
    printf("PASS kv snapshot law: only the binding opens and attaches the store, binding users export its counters, layout strings gone, adapter snapshots forward kv_store\n");
    return 0;
}
