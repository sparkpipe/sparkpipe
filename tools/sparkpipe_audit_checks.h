#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define SA_PATH_CAP 4096u
#define SA_IDENT_CAP 128u
#define SA_DUP_WINDOW 8u
#define SA_DUP_MAX_GAP 6u
#define SA_DUP_MAX_OCC 40u
#define SA_DUP_DEFAULT_MIN 30u

static const char *const SA_SOURCE_SUFFIXES[] = {
    ".metal", ".skl2", ".cpp", ".cuh", ".cxx", ".hpp", ".inc", ".inl",
    ".cc", ".cu", ".hh", ".mm", ".c", ".h", ".m"
};
static const char *const SA_DEFAULT_SUFFIXES[] = {
    ".hpp", ".cpp", ".cuh", ".cu", ".h", ".c"
};
static const char *const SA_SIZE_SUFFIXES[] = {
    ".skl2", ".cuh", ".cu", ".py", ".mk", ".sh", ".c", ".h"
};
static const char *const SA_SIZE_EXCLUDED[] = {
    "tests", ".git", ".claude", "docs", "build", "qualification", "__pycache__",
    ".agents", "devcycle", ".lane_cache", "experiments", "references"
};
static const char *const SA_PLATFORM_SHIMS[] = {
    "_POSIX_C_SOURCE", "_GNU_SOURCE", "MSG_NOSIGNAL", "POLLRDHUP",
    "F_GETPATH", "HWCAP_SHA2", "O_DIRECT", "MFD_CLOEXEC"
};
static const char *const SA_DUP_ROOTS[] = {
    "model-families", "inference", "modules", "runtime",
    "node", "cache", "ring", "skl2", "tools"
};
static const char *const SA_DUP_SUFFIXES[] = {
    ".skl2", ".cuh", ".cu", ".c", ".h"
};
static const char *const SA_C_KEYWORDS[] = {
    "if", "else", "for", "while", "do", "switch", "case", "default",
    "return", "break", "continue", "goto", "typedef", "struct", "enum",
    "union", "static", "const", "extern", "inline", "sizeof", "volatile",
    "register", "auto", "signed", "unsigned", "void", "char", "short",
    "int", "long", "float", "double", "bool", "_Bool", "size_t", "ssize_t",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t",
    "int32_t", "int64_t", "uintptr_t", "ptrdiff_t"
};
static const char *const SA_NON_FUNC_NAMES[] = {
    "if", "for", "while", "switch", "return", "sizeof", "typedef",
    "struct", "enum", "union", "using", "namespace", "operator", "defined"
};
static const char *const SA_PURITY_FORBIDDEN_SUFFIXES[] = {
    ".cu", ".cuh", ".cpp", ".cc", ".cxx", ".hpp", ".hh"
};
static const char *const SA_PURITY_SKIP_DIRS[] = {
    ".git", ".claude", ".agents", ".lane_cache", "build", "__pycache__", "qualification"
};
static const char *const SA_PURITY_HEADER_ROOTS[] = {
    "include", "inference", "runtime", "model-families", "modules",
    "cache", "node", "ring", "text", "src"
};

typedef struct SaBuf {
    char *data;
    size_t len;
} SaBuf;

typedef struct SaSizeCounts {
    uint64_t inference;
    uint64_t vendor;
    uint64_t skl2;
    uint64_t tools;
} SaSizeCounts;

typedef struct SaNormLine {
    uint64_t hash;
    bool informative;
} SaNormLine;

typedef struct SaFunc {
    char *file;
    char *name;
    uint32_t start_line;
    uint32_t end_line;
    SaNormLine *lines;
    uint32_t line_count;
} SaFunc;

typedef struct SaWinOcc {
    uint32_t fn_idx;
    uint32_t offset;
} SaWinOcc;

typedef struct SaWinBucket {
    uint64_t hash;
    uint32_t count;
    uint32_t cap;
    SaWinOcc *occ;
} SaWinBucket;

typedef struct SaSeed {
    uint32_t a_off;
    uint32_t b_off;
} SaSeed;

typedef struct SaPairBucket {
    uint64_t key;
    uint32_t count;
    uint32_t cap;
    SaSeed *seeds;
} SaPairBucket;

typedef struct SaDupHit {
    uint32_t fn_a;
    uint32_t fn_b;
    uint32_t a_start;
    uint32_t a_end;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t matched;
} SaDupHit;

static bool SaEndsWith(const char *str, const char *suffix) {
    size_t sl = strlen(str);
    size_t fl = strlen(suffix);
    return sl >= fl && strcmp(str + sl - fl, suffix) == 0;
}

static bool SaPrefixAt(const char *s, size_t avail, const char *lit) {
    size_t n = strlen(lit);
    return avail >= n && memcmp(s, lit, n) == 0;
}

static bool SaInList(const char *s, const char *const *list, size_t count) {
    size_t i;
    for (i = 0u; i < count; ++i) {
        if (strcmp(s, list[i]) == 0) return true;
    }
    return false;
}

static bool SaHasAnySuffix(const char *s, const char *const *suffixes, size_t count) {
    size_t i;
    for (i = 0u; i < count; ++i) {
        if (SaEndsWith(s, suffixes[i])) return true;
    }
    return false;
}

static bool SaIsIdentChar(uint8_t c) {
    return isalnum(c) != 0 || c == '_';
}

static bool SaIsRawPrefix(const char *buf, size_t quote_pos) {
    size_t start = quote_pos;
    size_t len;
    while (start > 0u && SaIsIdentChar((uint8_t)buf[start - 1u])) start -= 1u;
    len = quote_pos - start;
    if (len == 1u && buf[start] == 'R') return true;
    if (len == 2u) {
        if (memcmp(buf + start, "LR", len) == 0 || memcmp(buf + start, "uR", len) == 0) return true;
        if (memcmp(buf + start, "UR", len) == 0) return true;
    }
    return len == 3u && memcmp(buf + start, "u8R", len) == 0;
}

static bool SaIsDigitSep(const char *buf, size_t tick_pos) {
    size_t start = tick_pos;
    while (start > 0u) {
        uint8_t c = (uint8_t)buf[start - 1u];
        if (!SaIsIdentChar(c) && c != '.' && c != '\'') break;
        start -= 1u;
    }
    return start < tick_pos && isdigit((uint8_t)buf[start]) != 0;
}

static bool sa_term_boundary(const char *s, size_t rem, size_t off) {
    return off == rem || (!SaIsIdentChar((uint8_t)s[off]) && s[off] != '.');
}

static bool sa_is_int_suffix(char c) {
    return c == 'u' || c == 'U' || c == 'l' || c == 'L';
}

static bool sa_is_forbidden_if_expr(const char *s, size_t rem) {
    size_t r = 0u;
    if (rem == 0u) return false;
    if (s[0] == '0') {
        while (r < rem && s[r] == '0') r += 1u;
        while (r < rem && sa_is_int_suffix(s[r])) r += 1u;
        return sa_term_boundary(s, rem, r);
    }
    if (SaPrefixAt(s, rem, "false")) return sa_term_boundary(s, rem, strlen("false"));
    if (SaPrefixAt(s, rem, "!1")) return sa_term_boundary(s, rem, strlen("!1"));
    return false;
}

static bool sa_kw_at(const char *s, size_t rem, const char *kw) {
    size_t klen = strlen(kw);
    return SaPrefixAt(s, rem, kw) && (klen == rem || !SaIsIdentChar((uint8_t)s[klen]));
}

static bool sa_is_hws(char c) {
    return c == ' ' || c == '\t';
}

static size_t sa_skip_hws(const char *s, size_t len, size_t pos) {
    while (pos < len && sa_is_hws(s[pos])) pos += 1u;
    return pos;
}

static size_t sa_check_include_target(const char *s, size_t rem, const char *rel, size_t line_no) {
    size_t q = sa_skip_hws(s, rem, 0u);
    size_t end;
    char target[SA_PATH_CAP];
    size_t tlen;
    if (q >= rem || s[q] != '"') return 0u;
    end = q + 1u;
    while (end < rem && s[end] != '"') end += 1u;
    tlen = end - (q + 1u);
    if (end >= rem || tlen >= sizeof(target)) return 0u;
    memcpy(target, s + q + 1u, tlen);
    target[tlen] = '\0';
    if (!SaHasAnySuffix(target, SA_SOURCE_SUFFIXES,
            sizeof(SA_SOURCE_SUFFIXES) / sizeof(SA_SOURCE_SUFFIXES[0]))) {
        printf("FAIL %s:%zu: include of non-source file %s\n", rel, line_no, target);
        return 1u;
    }
    return 0u;
}

static bool sa_is_if_or_elif(const char *s, size_t rem, size_t *kw_len) {
    if (SaPrefixAt(s, rem, "if") && (rem == 2u || sa_is_hws(s[2]) || s[2] == '(')) {
        *kw_len = 2u;
        return true;
    }
    if (SaPrefixAt(s, rem, "elif") && (rem == 4u || sa_is_hws(s[4]) || s[4] == '(')) {
        *kw_len = 4u;
        return true;
    }
    return false;
}

static size_t sa_check_pragma_directive(const char *s, size_t rem, const char *rel, size_t line_no) {
    size_t q = sa_skip_hws(s, rem, 6u);
    if (sa_kw_at(s + q, rem - q, "message") || sa_kw_at(s + q, rem - q, "comment")) {
        printf("FAIL %s:%zu: forbidden directive #pragma\n", rel, line_no);
        return 1u;
    }
    return 0u;
}

static size_t sa_check_if_directive(const char *s, size_t rem, size_t kw_len, const char *rel, size_t line_no) {
    size_t q = kw_len;
    while (q < rem && (sa_is_hws(s[q]) || s[q] == '(')) q += 1u;
    if (q < rem && sa_is_forbidden_if_expr(s + q, rem - q)) {
        printf("FAIL %s:%zu: forbidden directive\n", rel, line_no);
        return 1u;
    }
    return 0u;
}

static size_t SaCheckDirectiveLine(
    const char *line, size_t len, const char *rel, size_t line_no, bool check_includes) {
    size_t p = sa_skip_hws(line, len, 0u);
    size_t kw_len = 0u;
    const char *s;
    size_t rem;
    if (p >= len || line[p] != '#') return 0u;
    p = sa_skip_hws(line, len, p + 1u);
    if (p >= len) return 0u;
    s = line + p;
    rem = len - p;
    if (sa_is_if_or_elif(s, rem, &kw_len)) return sa_check_if_directive(s, rem, kw_len, rel, line_no);
    if (sa_kw_at(s, rem, "warning") || sa_kw_at(s, rem, "ident") || sa_kw_at(s, rem, "sccs")) {
        printf("FAIL %s:%zu: forbidden directive #%.7s\n", rel, line_no, s);
        return 1u;
    }
    if (SaPrefixAt(s, rem, "pragma") && rem > 6u && sa_is_hws(s[6]))
        return sa_check_pragma_directive(s, rem, rel, line_no);
    if (check_includes && SaPrefixAt(s, rem, "include") && rem > 7u && sa_is_hws(s[7]))
        return sa_check_include_target(s + 7u, rem - 7u, rel, line_no);
    return 0u;
}

#include "sparkpipe_audit_scan_helpers.h"

static size_t SaScanSourceBuffer(
    const char *rel, const char *raw, size_t raw_len, size_t line_base, bool full_checks) {
    SaScanCtx ctx = { rel, 0, 0u, 0, 0, 0u, 0u, 0u };
    if (!sa_scan_alloc_bufs(&ctx, raw_len, full_checks)) return 1u;
    sa_scan_splice(raw, raw_len, line_base, &ctx, (char *)ctx.src);
    while (ctx.pos < ctx.slen) {
        if (!sa_scan_step(&ctx)) break;
    }
    if (full_checks && ctx.blk != 0) sa_scan_directives(&ctx, line_base);
    sa_scan_free_bufs(&ctx);
    return ctx.fails;
}

static size_t SaScanMakefile(const char *rel, const char *raw, size_t raw_len) {
    size_t i = 0u;
    size_t line_no = 1u;
    size_t fails = 0u;
    while (i < raw_len) {
        size_t start = i;
        size_t p;
        while (i < raw_len && raw[i] != '\n') i += 1u;
        p = sa_skip_hws(raw, i, start);
        if (p < i && raw[p] == '#') {
            printf("FAIL %s:%zu: comment\n", rel, line_no);
            fails += 1u;
        }
        if (i < raw_len && raw[i] == '\n') i += 1u;
        line_no += 1u;
    }
    return fails;
}

static size_t sa_match_shell_name(const char *s, size_t rem) {
    if (SaPrefixAt(s, rem, "bash")) return 4u;
    if (SaPrefixAt(s, rem, "dash")) return 4u;
    if (SaPrefixAt(s, rem, "zsh")) return 3u;
    if (SaPrefixAt(s, rem, "sh")) return 2u;
    return 0u;
}

static bool SaIsShellShebang(const char *raw, size_t raw_len) {
    size_t end = 0u;
    size_t p;
    if (raw_len < 4u || raw[0] != '#' || raw[1] != '!') return false;
    while (end < raw_len && raw[end] != '\n') end += 1u;
    for (p = 2u; p + 2u <= end; ++p) {
        size_t sh_len;
        if (raw[p - 1u] != '/' && raw[p - 1u] != ' ') continue;
        sh_len = sa_match_shell_name(raw + p, end - p);
        if (sh_len == 0u) continue;
        if (p + sh_len == end || sa_is_hws(raw[p + sh_len]) || raw[p + sh_len] == '\r')
            return true;
    }
    return false;
}

static bool sa_is_redir_delim(char c) {
    return c == ' ' || c == '\t' || c == '"' || c == '<' || c == '>' || c == '|' || c == ';' || c == '&';
}

static bool sa_heredoc_targets_source(const char *line, size_t len) {
    const char *gt = strchr(line, '>');
    char target[SA_PATH_CAP];
    size_t pos;
    size_t gt_len = 0u;
    if (gt == 0 || (size_t)(gt - line) >= len) return false;
    pos = (size_t)(gt - line) + 1u;
    while (pos < len && (sa_is_hws(line[pos]) || line[pos] == '"')) pos += 1u;
    while (pos < len && !sa_is_redir_delim(line[pos])) {
        if (gt_len + 1u < sizeof(target)) target[gt_len++] = line[pos];
        pos += 1u;
    }
    target[gt_len] = '\0';
    return SaHasAnySuffix(target, SA_SOURCE_SUFFIXES,
        sizeof(SA_SOURCE_SUFFIXES) / sizeof(SA_SOURCE_SUFFIXES[0]));
}

static bool SaExtractHeredocTag(
    const char *line, size_t len, bool *strip_tabs, char *tag, size_t tag_cap) {
    const char *redir = strstr(line, "<<");
    size_t pos;
    size_t tlen = 0u;
    char quote = '\0';
    *strip_tabs = false;
    if (redir == 0 || (size_t)(redir - line) >= len) return false;
    if (!sa_heredoc_targets_source(line, len)) return false;
    pos = (size_t)(redir - line) + 2u;
    if (pos < len && line[pos] == '-') {
        *strip_tabs = true;
        pos += 1u;
    }
    pos = sa_skip_hws(line, len, pos);
    if (pos < len && (line[pos] == '\'' || line[pos] == '"')) quote = line[pos++];
    while (pos < len && SaIsIdentChar((uint8_t)line[pos])) {
        if (tlen + 1u < tag_cap) tag[tlen++] = line[pos];
        pos += 1u;
    }
    tag[tlen] = '\0';
    if (tlen == 0u) return false;
    return quote == '\0' || (pos < len && line[pos] == quote);
}

static size_t sa_next_line(const char *raw, size_t raw_len, size_t i, size_t *le_out) {
    while (i < raw_len && raw[i] != '\n') i += 1u;
    *le_out = i;
    return i < raw_len ? i + 1u : i;
}

static bool sa_line_matches_tag(const char *s, size_t len, const char *tag, bool strip_tabs) {
    size_t p = 0u;
    size_t tag_len = strlen(tag);
    if (strip_tabs) {
        while (p < len && s[p] == '\t') p += 1u;
    }
    if (len > p && s[len - 1u] == '\r') len -= 1u;
    return len - p == tag_len && memcmp(s + p, tag, tag_len) == 0;
}

static bool sa_find_heredoc_end(
    const char *raw, size_t raw_len, const char *tag, bool strip_tabs, size_t *pos_io) {
    size_t i = *pos_io;
    while (i < raw_len) {
        size_t ls = i;
        size_t le = 0u;
        i = sa_next_line(raw, raw_len, i, &le);
        if (sa_line_matches_tag(raw + ls, le - ls, tag, strip_tabs)) {
            *pos_io = ls;
            return true;
        }
    }
    *pos_io = i;
    return false;
}

static size_t sa_count_newlines(const char *s, size_t len) {
    size_t i;
    size_t n = 0u;
    for (i = 0u; i < len; ++i) {
        if (s[i] == '\n') n += 1u;
    }
    return n;
}

static size_t SaScanShell(const char *rel, const char *raw, size_t raw_len) {
    size_t i = 0u;
    size_t line_no = 1u;
    size_t fails = 0u;
    while (i < raw_len) {
        size_t lstart = i;
        size_t lend = 0u;
        size_t clen;
        char line_copy[SA_PATH_CAP];
        char tag[SA_IDENT_CAP];
        bool strip_tabs = false;
        i = sa_next_line(raw, raw_len, i, &lend);
        clen = lend - lstart;
        if (clen >= sizeof(line_copy)) clen = sizeof(line_copy) - 1u;
        memcpy(line_copy, raw + lstart, clen);
        line_copy[clen] = '\0';
        if (SaExtractHeredocTag(line_copy, clen, &strip_tabs, tag, sizeof(tag))) {
            size_t body_start = i;
            size_t body_end = i;
            if (!sa_find_heredoc_end(raw, raw_len, tag, strip_tabs, &body_end)) {
                printf("FAIL %s:%zu: unterminated heredoc %s\n", rel, line_no, tag);
                return fails + 1u;
            }
            fails += SaScanSourceBuffer(rel, raw + body_start, body_end - body_start, line_no + 1u, false);
            line_no += 2u + sa_count_newlines(raw + body_start, body_end - body_start);
            i = sa_next_line(raw, raw_len, body_end, &lend);
            continue;
        }
        line_no += 1u;
    }
    return fails;
}

static bool SaJoinPath(char *dst, size_t cap, const char *a, const char *b, size_t *fails) {
    int32_t n;
    if (a[0] == '\0') n = snprintf(dst, cap, "%s", b);
    else if (b[0] == '\0') n = snprintf(dst, cap, "%s", a);
    else n = snprintf(dst, cap, "%s/%s", a, b);
    if (n >= 0 && (size_t)n < cap) return true;
    printf("FAIL path overflow: %.64s/%.64s\n", a, b);
    if (fails != 0) *fails += 1u;
    return false;
}

static uint64_t SaCountFileLines(const char *path, size_t *fails) {
    int32_t fd = open(path, O_RDONLY);
    uint8_t chunk[32768];
    uint64_t lines = 0u;
    bool non_empty = false;
    uint8_t last = '\n';
    if (fd < 0) {
        if (fails != 0) *fails += 1u;
        return 0u;
    }
    for (;;) {
        ssize_t n = read(fd, chunk, sizeof(chunk));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            if (n < 0 && fails != 0) *fails += 1u;
            break;
        }
        non_empty = true;
        lines += (uint64_t)sa_count_newlines((const char *)chunk, (size_t)n);
        last = chunk[n - 1];
    }
    (void)close(fd);
    if (non_empty && last != '\n') lines += 1u;
    return lines;
}

static void sa_add_size_entry(const char *child_rel, const char *child_full, SaSizeCounts *counts, size_t *fails) {
    uint64_t n = SaCountFileLines(child_full, fails);
    if (strncmp(child_rel, "skl2/", strlen("skl2/")) == 0) counts->skl2 += n;
    else if (strncmp(child_rel, "tools/", strlen("tools/")) == 0) counts->tools += n;
    else if (strncmp(child_rel, "runtime/device/nvrm/vendor/", strlen("runtime/device/nvrm/vendor/")) == 0)
        counts->vendor += n;
    else counts->inference += n;
}

static bool sa_is_size_file(const char *name) {
    return strcmp(name, "Makefile") == 0 ||
        SaHasAnySuffix(name, SA_SIZE_SUFFIXES, sizeof(SA_SIZE_SUFFIXES) / sizeof(SA_SIZE_SUFFIXES[0]));
}

static void SaWalkSize(const char *root, const char *rel_dir, SaSizeCounts *counts, size_t *fails);

static void sa_walk_size_entry(
    const char *root, const char *rel_dir, const char *name, SaSizeCounts *counts, size_t *fails) {
    char child_rel[SA_PATH_CAP];
    char child_full[SA_PATH_CAP * 2u];
    struct stat st;
    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) return;
    if (SaInList(name, SA_SIZE_EXCLUDED, sizeof(SA_SIZE_EXCLUDED) / sizeof(SA_SIZE_EXCLUDED[0]))) return;
    if (!SaJoinPath(child_rel, sizeof(child_rel), rel_dir, name, fails)) return;
    if (!SaJoinPath(child_full, sizeof(child_full), root, child_rel, fails)) return;
    if (lstat(child_full, &st) != 0) return;
    if (S_ISDIR(st.st_mode)) SaWalkSize(root, child_rel, counts, fails);
    else if (S_ISREG(st.st_mode) && sa_is_size_file(name))
        sa_add_size_entry(child_rel, child_full, counts, fails);
}

static void SaWalkSize(const char *root, const char *rel_dir, SaSizeCounts *counts, size_t *fails) {
    char full_dir[SA_PATH_CAP];
    DIR *dir;
    if (!SaJoinPath(full_dir, sizeof(full_dir), root, rel_dir, fails)) return;
    dir = opendir(full_dir);
    if (dir == 0) return;
    for (;;) {
        struct dirent *ent = readdir(dir);
        if (ent == 0) break;
        sa_walk_size_entry(root, rel_dir, ent->d_name, counts, fails);
    }
    (void)closedir(dir);
}

static int32_t SaCmdSize(const char *root) {
    SaSizeCounts c;
    size_t fails = 0u;
    uint64_t total;
    memset(&c, 0, sizeof(c));
    SaWalkSize(root, "", &c, &fails);
    total = c.inference + c.skl2 + c.tools;
    printf("inference lines: %" PRIu64 "\n", c.inference);
    printf("vendor lines:    %" PRIu64 "\n", c.vendor);
    printf("skl2 lines:      %" PRIu64 "\n", c.skl2);
    printf("tools lines:     %" PRIu64 "\n", c.tools);
    printf("total non-test authored lines: %" PRIu64 "\n", total);
    return fails > 0u ? 1 : 0;
}

static uint64_t SaFnv1a(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ull;
    size_t i;
    for (i = 0u; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h == 0u ? 1u : h;
}

static bool SaExtractSigName(const char *line, size_t len, char *out, size_t cap) {
    const char *lp = (const char *)memchr(line, '(', len);
    size_t i = lp != 0 ? (size_t)(lp - line) : len;
    size_t wend;
    size_t wlen;
    while (i > 0u && !SaIsIdentChar((uint8_t)line[i - 1u])) i -= 1u;
    wend = i;
    while (i > 0u && SaIsIdentChar((uint8_t)line[i - 1u])) i -= 1u;
    wlen = wend - i;
    if (wlen == 0u || wlen >= cap || isdigit((uint8_t)line[i])) return false;
    memcpy(out, line + i, wlen);
    out[wlen] = '\0';
    return !SaInList(out, SA_NON_FUNC_NAMES, sizeof(SA_NON_FUNC_NAMES) / sizeof(SA_NON_FUNC_NAMES[0]));
}

static size_t sa_skip_str_literal(const char *s, size_t len, size_t i) {
    char q = s[i++];
    while (i < len && s[i] != q) i += (s[i] == '\\' && i + 1u < len) ? 2u : 1u;
    return i;
}

static int32_t SaCountCharDiff(const char *s, size_t len, char open_ch, char close_ch) {
    int32_t net = 0;
    size_t i;
    for (i = 0u; i < len; ++i) {
        if (s[i] == '"' || s[i] == '\'') {
            i = sa_skip_str_literal(s, len, i);
            continue;
        }
        if (s[i] == open_ch) net += 1;
        else if (s[i] == close_ch) net -= 1;
    }
    return net;
}

static int32_t SaCmpSeed(const void *a, const void *b) {
    const SaSeed *sa = (const SaSeed *)a;
    const SaSeed *sb = (const SaSeed *)b;
    int64_t da = (int64_t)sa->a_off - (int64_t)sa->b_off;
    int64_t db = (int64_t)sb->a_off - (int64_t)sb->b_off;
    if (da != db) return da < db ? -1 : 1;
    if (sa->a_off != sb->a_off) return sa->a_off < sb->a_off ? -1 : 1;
    if (sa->b_off != sb->b_off) return sa->b_off < sb->b_off ? -1 : 1;
    return 0;
}

static int32_t SaCmpHit(const void *a, const void *b) {
    const SaDupHit *ha = (const SaDupHit *)a;
    const SaDupHit *hb = (const SaDupHit *)b;
    if (ha->matched != hb->matched) return ha->matched > hb->matched ? -1 : 1;
    if (ha->fn_a != hb->fn_a) return ha->fn_a < hb->fn_a ? -1 : 1;
    return 0;
}

static void SaPrintJsonString(const char *s) {
    const uint8_t *p = (const uint8_t *)(s != 0 ? s : "");
    putchar('"');
    for (; *p != '\0'; ++p) {
        if (*p == '"' || *p == '\\') {
            putchar('\\');
            putchar((int32_t)*p);
        } else if (*p < 0x20u) {
            printf("\\u%04x", (uint32_t)*p);
        } else {
            putchar((int32_t)*p);
        }
    }
    putchar('"');
}

static bool SaTrimLine(const char *s, size_t len, const char **out_ptr, size_t *out_len) {
    size_t a = 0u;
    size_t b = len;
    while (a < b && (sa_is_hws(s[a]) || s[a] == '\r')) a += 1u;
    while (b > a && (sa_is_hws(s[b - 1u]) || s[b - 1u] == '\r')) b -= 1u;
    *out_ptr = s + a;
    *out_len = b - a;
    return b > a;
}

static bool SaMemContains(const char *hay, size_t hay_len, const char *needle) {
    size_t nlen = strlen(needle);
    size_t i;
    if (nlen == 0u || hay_len < nlen) return false;
    for (i = 0u; i + nlen <= hay_len; ++i) {
        if (memcmp(hay + i, needle, nlen) == 0) return true;
    }
    return false;
}

static bool SaLineIsCppIf(const char *t, size_t len) {
    size_t p;
    if (len == 0u || t[0] != '#') return false;
    p = sa_skip_hws(t, len, 1u);
    if (SaPrefixAt(t + p, len - p, "ifdef") && p + 5u < len && sa_is_hws(t[p + 5u])) {
        p = sa_skip_hws(t, len, p + 5u);
        return sa_kw_at(t + p, len - p, "__cplusplus");
    }
    if (SaPrefixAt(t + p, len - p, "if") && p + 2u < len && (sa_is_hws(t[p + 2u]) || t[p + 2u] == '('))
        return SaMemContains(t + p, len - p, "__cplusplus");
    return false;
}

static bool SaLineStartsDirective(const char *t, size_t len, const char *kw) {
    size_t p;
    if (len == 0u || t[0] != '#') return false;
    p = sa_skip_hws(t, len, 1u);
    return sa_kw_at(t + p, len - p, kw);
}

static bool SaLineHasWord(const char *line, size_t len, const char *word) {
    size_t wlen = strlen(word);
    size_t pos = 0u;
    if (wlen == 0u || len < wlen) return false;
    while (pos + wlen <= len) {
        if (memcmp(line + pos, word, wlen) == 0) {
            bool left_ok = (pos == 0u) || !SaIsIdentChar((uint8_t)line[pos - 1u]);
            bool right_ok = (pos + wlen == len) ||
                (!SaIsIdentChar((uint8_t)line[pos + wlen]) && line[pos + wlen] != '+');
            if (left_ok && right_ok) return true;
        }
        pos += 1u;
    }
    return false;
}
