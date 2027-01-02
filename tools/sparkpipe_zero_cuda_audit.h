#ifndef SPARKPIPE_ZERO_CUDA_AUDIT_H
#define SPARKPIPE_ZERO_CUDA_AUDIT_H

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "sparkpipe/spark_json.h"

#define SPARK_ZCA_MAX_ITEMS 64u
#define SPARK_ZCA_ITEM_CAP 256u
#define SPARK_ZCA_LEGACY_RAIS_CUDA_CEILING 12u

typedef struct SparkZcaList {
    char items[SPARK_ZCA_MAX_ITEMS][SPARK_ZCA_ITEM_CAP];
    uint32_t count;
    bool overflow;
} SparkZcaList;

typedef struct SparkZcaSpan {
    const uint8_t *data;
    size_t size;
} SparkZcaSpan;

static inline bool spark_zca_is_word(uint8_t ch)
{
    return isalnum(ch) != 0 || ch == (uint8_t)'_';
}

static inline bool spark_zca_soname_ch(uint8_t ch)
{
    return isalnum(ch) != 0 || ch == '.' || ch == '_' || ch == '+' || ch == '-';
}

static bool spark_zca_ci_prefix(const char *s, size_t n, const char *p)
{
    size_t plen = strlen(p);
    size_t i = 0u;
    if (n < plen) {
        return false;
    }
    for (i = 0u; i < plen; i++) {
        if (tolower((uint8_t)s[i]) != tolower((uint8_t)p[i])) {
            return false;
        }
    }
    return true;
}

static bool spark_zca_ci_contains(const char *hay, size_t hlen, const char *needle)
{
    size_t nlen = strlen(needle);
    size_t i = 0u;
    if (nlen == 0u || hlen < nlen) {
        return false;
    }
    for (i = 0u; i + nlen <= hlen; i++) {
        if (spark_zca_ci_prefix(hay + i, hlen - i, needle)) {
            return true;
        }
    }
    return false;
}

static void spark_zca_list_add(SparkZcaList *list, const char *text, bool dedup)
{
    uint32_t i = 0u;
    if (!list || !text || text[0] == '\0') {
        return;
    }
    if (dedup) {
        for (i = 0u; i < list->count; i++) {
            if (strcmp(list->items[i], text) == 0) {
                return;
            }
        }
    }
    if (list->count >= SPARK_ZCA_MAX_ITEMS) {
        list->overflow = true;
        return;
    }
    snprintf(list->items[list->count], SPARK_ZCA_ITEM_CAP, "%s", text);
    list->count++;
}

static void spark_zca_add_fmt(SparkZcaList *list, const char *label, const char *msg)
{
    char buf[SPARK_ZCA_ITEM_CAP];
    snprintf(buf, sizeof(buf), "%s: %s", label ? label : "audit", msg);
    spark_zca_list_add(list, buf, false);
}

static inline bool spark_zca_protected_target(const char *raw_target)
{
    char tok[64];
    size_t i = 0u;
    size_t n = 0u;
    if (!raw_target) {
        return false;
    }
    while (raw_target[i] != '\0' && isspace((uint8_t)raw_target[i])) {
        i++;
    }
    while (raw_target[i] != '\0' && n + 1u < sizeof(tok)) {
        tok[n++] = (char)tolower((uint8_t)raw_target[i++]);
    }
    while (n > 0u && isspace((uint8_t)tok[n - 1u])) {
        n--;
    }
    tok[n] = '\0';
    if (strcmp(tok, "m5u0") == 0 || strcmp(tok, "m5u1") == 0) {
        return true;
    }
    return strcmp(tok, "fleet5") == 0 || strncmp(tok, "fleet5-", 7u) == 0;
}

static bool spark_zca_match_ext(const char *s, size_t n, size_t pos, size_t *end_out)
{
    static const char *const kExts[] = {".so", ".dylib", ".a"};
    size_t i = 0u;
    for (i = 0u; i < 3u; i++) {
        size_t elen = strlen(kExts[i]);
        size_t p = pos + elen;
        if (!spark_zca_ci_prefix(s + pos, n - pos, kExts[i])) {
            continue;
        }
        while (p + 1u < n && s[p] == '.' && isdigit((uint8_t)s[p + 1u])) {
            p++;
            while (p < n && isdigit((uint8_t)s[p])) {
                p++;
            }
        }
        if (p == n || !spark_zca_is_word((uint8_t)s[p])) {
            *end_out = p;
            return true;
        }
    }
    return false;
}

static bool spark_zca_soname_tail(const char *s, size_t n, size_t p, size_t *end_out)
{
    if (spark_zca_match_ext(s, n, p, end_out)) {
        return true;
    }
    if (p >= n || (s[p] != '-' && s[p] != '.' && s[p] != '_')) {
        return false;
    }
    for (size_t q = p + 1u; q < n && spark_zca_soname_ch((uint8_t)s[q]); q++) {
        if (s[q] == '.' && spark_zca_match_ext(s, n, q, end_out)) {
            return true;
        }
    }
    return false;
}

static bool spark_zca_soname_at(const char *s, size_t n, size_t pos, size_t *end_out)
{
    static const char *const kLibs[] = {
        "libcublaslt", "libcudart", "libcublas", "libcusparse", "libcusolver",
        "libcurand", "libcufft", "libnccl", "libcuda"
    };
    if (pos > 0u && spark_zca_is_word((uint8_t)s[pos - 1u])) {
        return false;
    }
    for (size_t i = 0u; i < 9u; i++) {
        if (spark_zca_ci_prefix(s + pos, n - pos, kLibs[i]) &&
            spark_zca_soname_tail(s, n, pos + strlen(kLibs[i]), end_out)) {
            return true;
        }
    }
    return false;
}

static void spark_zca_find_libs(const char *text, size_t len, SparkZcaList *out)
{
    size_t i = 0u;
    if (!text || !out) {
        return;
    }
    for (i = 0u; i < len; i++) {
        size_t end = 0u;
        if (!spark_zca_soname_at(text, len, i, &end)) {
            continue;
        }
        char hit[SPARK_ZCA_ITEM_CAP];
        size_t mlen = end - i < sizeof(hit) - 1u ? end - i : sizeof(hit) - 1u;
        memcpy(hit, text + i, mlen);
        hit[mlen] = '\0';
        spark_zca_list_add(out, hit, true);
        i = end > i ? end - 1u : i;
    }
}

static bool spark_zca_cuda_ver(const char *s, size_t n, size_t pos, size_t *end_out)
{
    size_t p = pos + 4u;
    if (!spark_zca_ci_prefix(s + pos, n - pos, "cuda") || p >= n || !isspace((uint8_t)s[p])) {
        return false;
    }
    while (p < n && isspace((uint8_t)s[p])) {
        p++;
    }
    if (p >= n || !isdigit((uint8_t)s[p])) {
        return false;
    }
    while (p < n && isdigit((uint8_t)s[p])) {
        p++;
    }
    while (p + 1u < n && s[p] == '.' && isdigit((uint8_t)s[p + 1u])) {
        p++;
        while (p < n && isdigit((uint8_t)s[p])) {
            p++;
        }
    }
    if (p == n || !spark_zca_is_word((uint8_t)s[p])) {
        *end_out = p;
        return true;
    }
    return false;
}

static bool spark_zca_rt_tok(const char *s, size_t n, size_t i, size_t *end_out)
{
    static const char *const kToks[] = {"libcudart", "libcuda", "cublaslt", "cublas", "nccl"};
    size_t k = 0u;
    if (spark_zca_cuda_ver(s, n, i, end_out)) {
        return true;
    }
    for (k = 0u; k < 5u; k++) {
        size_t klen = strlen(kToks[k]);
        if (spark_zca_ci_prefix(s + i, n - i, kToks[k]) &&
            (i + klen == n || !spark_zca_is_word((uint8_t)s[i + klen]))) {
            *end_out = i + klen;
            return true;
        }
    }
    return false;
}

static bool spark_zca_find_runtime(const char *s, size_t n, char *out, size_t cap)
{
    size_t i = 0u;
    for (i = 0u; i < n; i++) {
        size_t end = 0u;
        if (i > 0u && spark_zca_is_word((uint8_t)s[i - 1u])) {
            continue;
        }
        if (spark_zca_rt_tok(s, n, i, &end)) {
            size_t mlen = end - i < cap - 1u ? end - i : cap - 1u;
            memcpy(out, s + i, mlen);
            out[mlen] = '\0';
            return true;
        }
    }
    return false;
}

static uint16_t spark_zca_u16le(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8u));
}

static uint32_t spark_zca_u32le(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8u) |
        ((uint32_t)p[2] << 16u) | ((uint32_t)p[3] << 24u);
}

static uint64_t spark_zca_u64le(const uint8_t *p)
{
    return (uint64_t)spark_zca_u32le(p) | ((uint64_t)spark_zca_u32le(p + 4u) << 32u);
}

static void spark_zca_parse_dyn(SparkZcaSpan dyn, SparkZcaSpan str, uint64_t ent, SparkZcaList *out)
{
    size_t step = ent >= 16u ? (size_t)ent : 16u;
    size_t pos = 0u;
    for (pos = 0u; pos + 16u <= dyn.size; pos += step) {
        int64_t tag = (int64_t)spark_zca_u64le(dyn.data + pos);
        uint64_t val = spark_zca_u64le(dyn.data + pos + 8u);
        if (tag == 0) {
            break;
        }
        if (tag == 1 && val < str.size) {
            const char *name = (const char *)(str.data + val);
            spark_zca_find_libs(name, strnlen(name, str.size - (size_t)val), out);
        }
    }
}

static bool spark_zca_pread_at(FILE *fp, uint64_t off, uint8_t *dst, size_t n)
{
    if (fseeko(fp, (off_t)off, SEEK_SET) != 0) {
        return false;
    }
    return fread(dst, 1u, n, fp) == n;
}

static void spark_zca_dyn_sec(FILE *fp, uint64_t fsz, const uint8_t *sh,
    const uint8_t *str_sh, SparkZcaList *out)
{
    uint8_t dyn_buf[16384];
    uint8_t str_buf[32768];
    uint64_t d_off = spark_zca_u64le(sh + 24u);
    uint64_t d_sz = spark_zca_u64le(sh + 32u);
    uint64_t s_off = spark_zca_u64le(str_sh + 24u);
    uint64_t s_sz = spark_zca_u64le(str_sh + 32u);
    if (d_off > fsz || d_sz > fsz - d_off || d_sz > sizeof(dyn_buf)) {
        return;
    }
    if (s_off > fsz || s_sz > fsz - s_off || s_sz > sizeof(str_buf)) {
        return;
    }
    if (!spark_zca_pread_at(fp, d_off, dyn_buf, (size_t)d_sz) ||
        !spark_zca_pread_at(fp, s_off, str_buf, (size_t)s_sz)) {
        return;
    }
    SparkZcaSpan dspan = {dyn_buf, (size_t)d_sz};
    SparkZcaSpan sspan = {str_buf, (size_t)s_sz};
    spark_zca_parse_dyn(dspan, sspan, spark_zca_u64le(sh + 56u), out);
}

static void spark_zca_elf64_fp(FILE *fp, uint64_t sz, const uint8_t *ehdr, SparkZcaList *out)
{
    uint64_t sh_off = 0u;
    uint16_t ent_sz = 0u;
    uint16_t count = 0u;
    if (sz < 64u || memcmp(ehdr, "\x7f""ELF\x02\x01", 6u) != 0) {
        return;
    }
    sh_off = spark_zca_u64le(ehdr + 40u);
    ent_sz = spark_zca_u16le(ehdr + 58u);
    count = spark_zca_u16le(ehdr + 60u);
    if (sh_off == 0u || ent_sz < 64u || sh_off > sz) {
        return;
    }
    if ((uint64_t)count > (sz - sh_off) / (uint64_t)ent_sz) {
        return;
    }
    for (uint16_t idx = 0u; idx < count; idx++) {
        uint8_t sh[64];
        uint8_t str_sh[64];
        if (!spark_zca_pread_at(fp, sh_off + (uint64_t)idx * ent_sz, sh, 64u)) {
            break;
        }
        uint32_t link = spark_zca_u32le(sh + 40u);
        if (spark_zca_u32le(sh + 4u) != 6u || link >= count) {
            continue;
        }
        if (spark_zca_pread_at(fp, sh_off + (uint64_t)link * ent_sz, str_sh, 64u)) {
            spark_zca_dyn_sec(fp, sz, sh, str_sh, out);
        }
    }
}

static size_t spark_zca_read_fd(int32_t fd, char *buf, size_t cap)
{
    size_t total = 0u;
    while (total + 1u < cap) {
        ssize_t r = read(fd, buf + total, cap - 1u - total);
        if (r < 0 && errno == EINTR) {
            continue;
        }
        if (r <= 0) {
            break;
        }
        total += (size_t)r;
    }
    buf[total] = '\0';
    return total;
}

static void spark_zca_probe_tool(char *const argv[], SparkZcaList *out)
{
    int32_t fds[2];
    pid_t pid = -1;
    int32_t status = 0;
    char buf[16384];
    if (pipe(fds) != 0) {
        return;
    }
    pid = fork();
    if (pid < 0) {
        close(fds[0]);
        close(fds[1]);
        return;
    }
    if (pid == 0) {
        close(fds[0]);
        int32_t devnull = open("/dev/null", O_WRONLY);
        dup2(fds[1], STDOUT_FILENO);
        if (devnull >= 0) {
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        close(fds[1]);
        execvp(argv[0], argv);
        _exit(127);
    }
    close(fds[1]);
    size_t total = spark_zca_read_fd(fds[0], buf, sizeof(buf));
    close(fds[0]);
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0 && total > 0u) {
        spark_zca_find_libs(buf, total, out);
    }
}

static bool spark_zca_is_native_hdr(const uint8_t *b, size_t n)
{
    if (n < 4u) {
        return false;
    }
    return memcmp(b, "\x7f""ELF", 4u) == 0 ||
        memcmp(b, "\xcf\xfa\xed\xfe", 4u) == 0 ||
        memcmp(b, "\xfe\xed\xfa\xcf", 4u) == 0;
}

static void spark_zca_probe_tools(const char *path, SparkZcaList *out)
{
    char *av1[] = {"readelf", "-d", (char *)path, NULL};
    char *av2[] = {"ldd", (char *)path, NULL};
    spark_zca_probe_tool(av1, out);
    spark_zca_probe_tool(av2, out);
}

static void spark_zca_inspect_binary(const char *path, SparkZcaList *out)
{
    struct stat st;
    uint8_t hdr[64];
    if (!path || !out || stat(path, &st) != 0) {
        return;
    }
    if (!S_ISREG(st.st_mode) || st.st_size < 4) {
        return;
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        return;
    }
    size_t n = fread(hdr, 1u, sizeof(hdr), fp);
    if (spark_zca_is_native_hdr(hdr, n)) {
        if (n == 64u) {
            spark_zca_elf64_fp(fp, (uint64_t)st.st_size, hdr, out);
        }
        fclose(fp);
        spark_zca_probe_tools(path, out);
        return;
    }
    fclose(fp);
}

static uint32_t spark_zca_push_seg(const char *seg, size_t slen, const char **segs,
    size_t *slens, uint32_t scnt)
{
    if (slen == 1u && seg[0] == '.') {
        return scnt;
    }
    if (slen == 2u && seg[0] == '.' && seg[1] == '.') {
        return scnt > 0u ? scnt - 1u : 0u;
    }
    if (scnt < 64u) {
        segs[scnt] = seg;
        slens[scnt] = slen;
        scnt++;
    }
    return scnt;
}

static uint32_t spark_zca_split_segs(const char *raw, size_t i, const char **segs, size_t *slens)
{
    uint32_t scnt = 0u;
    while (raw[i] != '\0') {
        while (raw[i] == '/') {
            i++;
        }
        if (raw[i] == '\0') {
            break;
        }
        const char *seg = raw + i;
        size_t slen = 0u;
        while (raw[i] != '\0' && raw[i] != '/') {
            slen++;
            i++;
        }
        scnt = spark_zca_push_seg(seg, slen, segs, slens, scnt);
    }
    return scnt;
}

static bool spark_zca_normpath(const char *raw, char *out, size_t cap)
{
    const char *segs[64];
    size_t slens[64];
    size_t i = 0u;
    size_t len = 0u;
    if (!raw || !out || cap < 2u) {
        return false;
    }
    while (raw[i] != '\0' && isspace((uint8_t)raw[i])) {
        i++;
    }
    if (raw[i] == '\0') {
        return false;
    }
    if (raw[i] == '/') {
        out[len++] = '/';
    }
    uint32_t scnt = spark_zca_split_segs(raw, i, segs, slens);
    for (uint32_t k = 0u; k < scnt; k++) {
        if (k > 0u && len + 1u < cap) {
            out[len++] = '/';
        }
        size_t cp = slens[k] < cap - 1u - len ? slens[k] : cap - 1u - len;
        memcpy(out + len, segs[k], cp);
        len += cp;
    }
    out[len] = '\0';
    return len > 0u;
}

static bool spark_zca_forbidden_raid(const char *raw_path)
{
    static const char *const kRaid[] = {
        "/mnt/cold-raid5", "/mnt/cold-raid6", "/mnt/dcraid5", "/mnt/dc-raid5",
        "/mnt/sneakerraid", "/mnt/flychess", "/mnt/model-warm"
    };
    char norm[512];
    size_t i = 0u;
    if (!spark_zca_normpath(raw_path, norm, sizeof(norm))) {
        return false;
    }
    for (i = 0u; i < 7u; i++) {
        size_t plen = strlen(kRaid[i]);
        if (strncmp(norm, kRaid[i], plen) == 0 && (norm[plen] == '\0' || norm[plen] == '/')) {
            return true;
        }
    }
    return false;
}

static void spark_zca_check_symlink(const char *dir, const char *path, SparkZcaList *out)
{
    char target[512];
    char joined[1024];
    ssize_t r = readlink(path, target, sizeof(target) - 1u);
    if (r <= 0) {
        return;
    }
    target[r] = '\0';
    const char *resolved = target;
    if (target[0] != '/') {
        snprintf(joined, sizeof(joined), "%.480s/%.480s", dir, target);
        resolved = joined;
    }
    if (spark_zca_forbidden_raid(target) ||
        spark_zca_forbidden_raid(resolved)) {
        char hit[SPARK_ZCA_ITEM_CAP];
        snprintf(hit, sizeof(hit), "%.120s -> %.120s", path, target);
        spark_zca_list_add(out, hit, true);
    }
}

static void spark_zca_walk_symlinks(const char *dir, uint32_t depth, uint32_t max_depth,
    SparkZcaList *out)
{
    DIR *dp = opendir(dir);
    if (!dp) {
        return;
    }
    for (;;) {
        struct dirent *ent = readdir(dp);
        char path[PATH_MAX];
        struct stat st;
        if (!ent) {
            break;
        }
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
            continue;
        }
        int32_t n = snprintf(path, sizeof(path), "%s/%s", dir, ent->d_name);
        if (n < 0 || (size_t)n >= sizeof(path) || lstat(path, &st) != 0) {
            continue;
        }
        if (S_ISLNK(st.st_mode)) {
            spark_zca_check_symlink(dir, path, out);
        } else if (S_ISDIR(st.st_mode) && depth < max_depth) {
            spark_zca_walk_symlinks(path, depth + 1u, max_depth, out);
        }
    }
    closedir(dp);
}

static inline void spark_zca_audit_symlinks(const char *root, uint32_t max_depth, SparkZcaList *out)
{
    struct stat st;
    if (!root || !out || stat(root, &st) != 0 || !S_ISDIR(st.st_mode)) {
        return;
    }
    spark_zca_walk_symlinks(root, 0u, max_depth, out);
}

static bool spark_zca_tok_str(const SparkJsonDocument *doc, int32_t tok, char *buf, size_t cap)
{
    uint32_t out_len = 0u;
    if (tok < 0 || !SparkJsonTokenIsType(doc, tok, SPARK_JSON_TOKEN_STRING)) {
        return false;
    }
    return SparkJsonDecodeToBuffer(doc, tok, buf, (uint32_t)cap, &out_len) == SPARK_STATUS_OK;
}

static bool spark_zca_parse_i64(const char *s, int64_t *val)
{
    bool neg = false;
    uint64_t acc = 0u;
    size_t i = 0u;
    if (strcmp(s, "null") == 0) {
        *val = 0;
        return true;
    }
    if (s[i] == '-') {
        neg = true;
        i++;
    }
    if (!isdigit((uint8_t)s[i])) {
        return false;
    }
    while (isdigit((uint8_t)s[i])) {
        uint64_t d = (uint64_t)(s[i] - '0');
        if (acc > (UINT64_MAX - d) / 10u) {
            return false;
        }
        acc = acc * 10u + d;
        i++;
    }
    if (s[i] != '\0') {
        return false;
    }
    *val = neg ? -(int64_t)acc : (int64_t)acc;
    return true;
}

static bool spark_zca_tok_i64(const SparkJsonDocument *doc, int32_t tok, int64_t *val)
{
    char buf[64];
    if (tok < 0 || !SparkJsonTokenIsType(doc, tok, SPARK_JSON_TOKEN_PRIMITIVE)) {
        return false;
    }
    int32_t s0 = doc->tokens[tok].start;
    int32_t s1 = doc->tokens[tok].end;
    if (s0 < 0 || s1 <= s0 || (size_t)(s1 - s0) >= sizeof(buf)) {
        return false;
    }
    memcpy(buf, doc->text + s0, (size_t)(s1 - s0));
    buf[s1 - s0] = '\0';
    return spark_zca_parse_i64(buf, val);
}

static void spark_zca_check_raid_omen(const SparkJsonDocument *doc, int32_t root,
    const char *label, SparkZcaList *issues)
{
    static const char *const kRaid[] = {
        "/mnt/cold-raid5", "/mnt/cold-raid6", "/mnt/dcraid5", "/mnt/dc-raid5",
        "/mnt/sneakerraid", "/mnt/flychess", "/mnt/model-warm"
    };
    static const char *const kTap[] = {
        "draft_server", "drafter_endpoint", "drafter_url", "tap_host", "draft_tap"
    };
    size_t i = 0u;
    for (i = 0u; i < 7u; i++) {
        if (spark_zca_ci_contains(doc->text, doc->text_bytes, kRaid[i])) {
            char msg[160];
            snprintf(msg, sizeof(msg), "forbidden RAID path reference %s", kRaid[i]);
            spark_zca_add_fmt(issues, label, msg);
        }
    }
    for (i = 0u; i < 5u; i++) {
        char val[256];
        int32_t tok = SparkJsonFindObjectMember(doc, root, kTap[i]);
        if (spark_zca_tok_str(doc, tok, val, sizeof(val)) &&
            spark_zca_ci_contains(val, strlen(val), "omen5090")) {
            char msg[200];
            snprintf(msg, sizeof(msg), "forbidden non-100G omen5090 drafter tap in %s", kTap[i]);
            spark_zca_add_fmt(issues, label, msg);
        }
    }
    int32_t spec = SparkJsonFindObjectMember(doc, root, "speculation");
    if (spec >= 0 && SparkJsonTokenIsType(doc, spec, SPARK_JSON_TOKEN_OBJECT)) {
        int32_t s0 = doc->tokens[spec].start;
        int32_t s1 = doc->tokens[spec].end;
        if (s0 >= 0 && s1 > s0 && spark_zca_ci_contains(doc->text + s0, (size_t)(s1 - s0), "omen5090")) {
            spark_zca_add_fmt(issues, label, "forbidden non-100G omen5090 drafter tap in speculation block");
        }
    }
}

static bool spark_zca_has_str(const SparkJsonDocument *doc, int32_t obj, const char *key)
{
    char buf[256];
    int32_t tok = SparkJsonFindObjectMember(doc, obj, key);
    return spark_zca_tok_str(doc, tok, buf, sizeof(buf)) && buf[0] != '\0';
}

static bool spark_zca_has_drafter(const SparkJsonDocument *doc, int32_t root)
{
    if (spark_zca_has_str(doc, root, "draft_server") ||
        spark_zca_has_str(doc, root, "drafter_endpoint")) {
        return true;
    }
    int32_t spec = SparkJsonFindObjectMember(doc, root, "speculation");
    if (spec >= 0 && SparkJsonTokenIsType(doc, spec, SPARK_JSON_TOKEN_OBJECT)) {
        return spark_zca_has_str(doc, spec, "draft_server") ||
            spark_zca_has_str(doc, spec, "drafter");
    }
    return false;
}

static void spark_zca_check_spec(const SparkJsonDocument *doc, int32_t root,
    const char *label, SparkZcaList *issues)
{
    bool flag = true;
    int64_t mask = 0;
    int32_t t = SparkJsonFindObjectMember(doc, root, "spec");
    if (t >= 0 && SparkJsonGetBoolean(doc, t, &flag) == SPARK_STATUS_OK && !flag) {
        spark_zca_add_fmt(issues, label, "crippled deployment running spec=False");
    }
    t = SparkJsonFindObjectMember(doc, root, "speculation_enabled");
    if (t >= 0 && SparkJsonGetBoolean(doc, t, &flag) == SPARK_STATUS_OK && !flag) {
        spark_zca_add_fmt(issues, label, "crippled deployment running spec=False");
    }
    t = SparkJsonFindObjectMember(doc, root, "speculator_mask");
    if (t >= 0 && spark_zca_tok_i64(doc, t, &mask) && mask == 0) {
        spark_zca_add_fmt(issues, label, "crippled deployment with speculator_mask=0");
    }
    int32_t spec = SparkJsonFindObjectMember(doc, root, "speculation");
    if (spec >= 0 && SparkJsonTokenIsType(doc, spec, SPARK_JSON_TOKEN_OBJECT)) {
        int32_t en = SparkJsonFindObjectMember(doc, spec, "enabled");
        if (en >= 0 && SparkJsonGetBoolean(doc, en, &flag) == SPARK_STATUS_OK && !flag) {
            spark_zca_add_fmt(issues, label, "crippled deployment with speculation.enabled=False");
        }
    }
    bool req_draft = true;
    t = SparkJsonFindObjectMember(doc, root, "require_draft_server");
    if (t >= 0) {
        SparkJsonGetBoolean(doc, t, &req_draft);
    }
    if (req_draft && !spark_zca_has_drafter(doc, root)) {
        spark_zca_add_fmt(issues, label, "crippled deployment missing draft_server");
    }
}

static void spark_zca_row_scope(const SparkJsonDocument *doc, int32_t scope,
    const char *label, SparkZcaList *issues)
{
    static const char *const kRowKeys[] = {
        "max_input_row_count", "max_input_rows", "max_shared_input_row_count", "max_prefill_rows"
    };
    size_t i = 0u;
    if (scope < 0 || !SparkJsonTokenIsType(doc, scope, SPARK_JSON_TOKEN_OBJECT)) {
        return;
    }
    for (i = 0u; i < 4u; i++) {
        int32_t t = SparkJsonFindObjectMember(doc, scope, kRowKeys[i]);
        int64_t v = 0;
        if (t >= 0 && spark_zca_tok_i64(doc, t, &v) && v <= 1) {
            char msg[160];
            snprintf(msg, sizeof(msg), "crippled 1-row bring-up adapter (%s=%" PRId64 ")",
                kRowKeys[i], v);
            spark_zca_add_fmt(issues, label, msg);
        }
    }
}

static void spark_zca_rows_adapter(const SparkJsonDocument *doc, int32_t root,
    const char *label, SparkZcaList *issues)
{
    char adapter[128];
    spark_zca_row_scope(doc, root, label, issues);
    spark_zca_row_scope(doc, SparkJsonFindObjectMember(doc, root, "runtime_limits"), label, issues);
    spark_zca_row_scope(doc, SparkJsonFindObjectMember(doc, root, "adapter"), label, issues);
    adapter[0] = '\0';
    if (!spark_zca_tok_str(doc, SparkJsonFindObjectMember(doc, root, "adapter"), adapter, sizeof(adapter))) {
        spark_zca_tok_str(doc, SparkJsonFindObjectMember(doc, root, "adapter_mode"), adapter, sizeof(adapter));
    }
    size_t alen = strlen(adapter);
    if (spark_zca_ci_contains(adapter, alen, "1-row") ||
        spark_zca_ci_contains(adapter, alen, "bringup") ||
        spark_zca_ci_contains(adapter, alen, "bring_up")) {
        char msg[200];
        snprintf(msg, sizeof(msg), "crippled bring-up adapter (%s)", adapter);
        spark_zca_add_fmt(issues, label, msg);
    }
}

static void spark_zca_audit_deploy(const char *json, size_t len,
    const char *label, SparkZcaList *issues)
{
    static const char *const kRtKeys[] = {
        "runtime", "backend", "engine", "gpu_runtime", "execution_provider"
    };
    SparkJsonDocument doc;
    SparkZcaList libs;
    size_t i = 0u;
    memset(&doc, 0, sizeof(doc));
    memset(&libs, 0, sizeof(libs));
    if (SparkJsonParseText(json, len, &doc) != SPARK_STATUS_OK) {
        spark_zca_add_fmt(issues, label, "invalid deployment JSON");
        SparkJsonDocumentDestroy(&doc);
        return;
    }
    int32_t root = SparkJsonGetRootToken(&doc);
    if (root < 0 || !SparkJsonTokenIsType(&doc, root, SPARK_JSON_TOKEN_OBJECT)) {
        spark_zca_add_fmt(issues, label, "deployment root must be JSON object");
        SparkJsonDocumentDestroy(&doc);
        return;
    }
    spark_zca_find_libs(doc.text, doc.text_bytes, &libs);
    if (libs.count > 0u) {
        char msg[220];
        snprintf(msg, sizeof(msg), "forbidden CUDA library reference %.160s", libs.items[0]);
        spark_zca_add_fmt(issues, label, msg);
    }
    for (i = 0u; i < 5u; i++) {
        char val[160];
        char m[64];
        int32_t t = SparkJsonFindObjectMember(&doc, root, kRtKeys[i]);
        if (spark_zca_tok_str(&doc, t, val, sizeof(val)) &&
            spark_zca_find_runtime(val, strlen(val), m, sizeof(m))) {
            char msg[220];
            snprintf(msg, sizeof(msg), "forbidden CUDA runtime in %s=%s", kRtKeys[i], val);
            spark_zca_add_fmt(issues, label, msg);
        }
    }
    spark_zca_check_raid_omen(&doc, root, label, issues);
    spark_zca_check_spec(&doc, root, label, issues);
    spark_zca_rows_adapter(&doc, root, label, issues);
    SparkJsonDocumentDestroy(&doc);
}

static void spark_zca_rais_row(const SparkJsonDocument *doc, int32_t row,
    uint32_t idx, const char *label, SparkZcaList *issues)
{
    char m[64];
    SparkZcaList libs;
    if (row < 0 || !SparkJsonTokenIsType(doc, row, SPARK_JSON_TOKEN_OBJECT)) {
        return;
    }
    int32_t s0 = doc->tokens[row].start;
    int32_t s1 = doc->tokens[row].end;
    if (s0 < 0 || s1 <= s0) {
        return;
    }
    memset(&libs, 0, sizeof(libs));
    bool hit = spark_zca_find_runtime(doc->text + s0, (size_t)(s1 - s0), m, sizeof(m));
    if (!hit) {
        spark_zca_find_libs(doc->text + s0, (size_t)(s1 - s0), &libs);
        if (libs.count > 0u) {
            snprintf(m, sizeof(m), "%.60s", libs.items[0]);
            hit = true;
        }
    }
    if (!hit) {
        return;
    }
    char id[96];
    char msg[220];
    if (!spark_zca_tok_str(doc, SparkJsonFindObjectMember(doc, row, "id"), id, sizeof(id)) &&
        !spark_zca_tok_str(doc, SparkJsonFindObjectMember(doc, row, "model"), id, sizeof(id)) &&
        !spark_zca_tok_str(doc, SparkJsonFindObjectMember(doc, row, "name"), id, sizeof(id))) {
        snprintf(id, sizeof(id), "row_%u", idx);
    }
    snprintf(msg, sizeof(msg), "model %s cites forbidden CUDA runtime (%s)", id, m);
    spark_zca_add_fmt(issues, label, msg);
}

static void spark_zca_rais_arr(const SparkJsonDocument *doc, int32_t arr,
    const char *label, SparkZcaList *out, uint32_t *idx)
{
    uint32_t cnt = SparkJsonGetArrayCount(doc, arr);
    for (uint32_t i = 0u; i < cnt; i++) {
        spark_zca_rais_row(doc, SparkJsonGetArrayElement(doc, arr, i), (*idx)++, label, out);
    }
}

static void spark_zca_rais_rows(const SparkJsonDocument *doc, int32_t root,
    const char *label, SparkZcaList *out)
{
    uint32_t idx = 0u;
    int32_t models = SparkJsonFindObjectMember(doc, root, "models");
    if (models >= 0 && SparkJsonTokenIsType(doc, models, SPARK_JSON_TOKEN_ARRAY)) {
        spark_zca_rais_arr(doc, models, label, out, &idx);
        return;
    }
    if (models >= 0 && SparkJsonTokenIsType(doc, models, SPARK_JSON_TOKEN_OBJECT)) {
        for (uint32_t t = (uint32_t)models + 1u; t + 1u < doc->token_count; t++) {
            if (doc->tokens[t].parent == models && doc->tokens[t + 1u].parent == (int32_t)t) {
                spark_zca_rais_row(doc, (int32_t)(t + 1u), idx++, label, out);
            }
        }
        return;
    }
    for (uint32_t t = (uint32_t)root + 1u; t + 1u < doc->token_count; t++) {
        if (doc->tokens[t].parent == root && doc->tokens[t + 1u].type == SPARK_JSON_TOKEN_ARRAY) {
            spark_zca_rais_arr(doc, (int32_t)(t + 1u), label, out, &idx);
        }
    }
}

static bool spark_zca_dep_fields(const SparkJsonDocument *doc, int32_t root)
{
    static const char *const kKeys[] = {
        "spec", "draft_server", "runtime_limits", "max_input_row_count", "adapter"
    };
    for (size_t i = 0u; i < 5u; i++) {
        if (SparkJsonFindObjectMember(doc, root, kKeys[i]) >= 0) {
            return true;
        }
    }
    return false;
}

static void spark_zca_audit_receipt(const char *json, size_t len,
    const char *label, SparkZcaList *issues)
{
    SparkJsonDocument doc;
    SparkZcaList libs;
    char m[64];
    uint32_t before = issues->count;
    memset(&doc, 0, sizeof(doc));
    memset(&libs, 0, sizeof(libs));
    if (SparkJsonParseText(json, len, &doc) != SPARK_STATUS_OK) {
        spark_zca_add_fmt(issues, label, "invalid receipt JSON");
        SparkJsonDocumentDestroy(&doc);
        return;
    }
    int32_t root = SparkJsonGetRootToken(&doc);
    if (root < 0 || !SparkJsonTokenIsType(&doc, root, SPARK_JSON_TOKEN_OBJECT)) {
        spark_zca_add_fmt(issues, label, "receipt root must be JSON object");
        SparkJsonDocumentDestroy(&doc);
        return;
    }
    spark_zca_rais_rows(&doc, root, label, issues);
    if (issues->count == before &&
        spark_zca_find_runtime(doc.text, doc.text_bytes, m, sizeof(m))) {
        char msg[160];
        snprintf(msg, sizeof(msg), "cites forbidden CUDA runtime (%s)", m);
        spark_zca_add_fmt(issues, label, msg);
    }
    spark_zca_find_libs(doc.text, doc.text_bytes, &libs);
    if (libs.count > 0u) {
        char msg[220];
        snprintf(msg, sizeof(msg), "links forbidden CUDA libraries %.160s", libs.items[0]);
        spark_zca_add_fmt(issues, label, msg);
    }
    spark_zca_check_raid_omen(&doc, root, label, issues);
    if (spark_zca_dep_fields(&doc, root)) {
        spark_zca_check_spec(&doc, root, label, issues);
        spark_zca_rows_adapter(&doc, root, label, issues);
    }
    SparkJsonDocumentDestroy(&doc);
}

static inline void spark_zca_audit_file(const char *path, bool is_receipt, SparkZcaList *issues)
{
    SparkJsonDocument doc;
    memset(&doc, 0, sizeof(doc));
    if (SparkJsonLoadFile(path, &doc) != SPARK_STATUS_OK) {
        spark_zca_add_fmt(issues, path, "unreadable or invalid JSON file");
        SparkJsonDocumentDestroy(&doc);
        return;
    }
    if (is_receipt) {
        spark_zca_audit_receipt(doc.text, doc.text_bytes, path, issues);
    } else {
        spark_zca_audit_deploy(doc.text, doc.text_bytes, path, issues);
    }
    SparkJsonDocumentDestroy(&doc);
}

#endif
