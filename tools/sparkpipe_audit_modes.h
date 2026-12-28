#ifndef SPARKPIPE_AUDIT_MODES_H
#define SPARKPIPE_AUDIT_MODES_H

#include "sparkpipe_audit_base.h"

static void sa_skip_ws(const char *line, size_t len, size_t *p)
{
    while (*p < len && isspace((uint8_t)line[*p])) {
        *p += 1u;
    }
}

static size_t sa_scan_ident(const char *line, size_t len, size_t *p, char *out, size_t cap)
{
    size_t mlen = 0u;

    while (*p < len && SaIsIdentChar((uint8_t)line[*p])) {
        if (mlen + 1u < cap) {
            out[mlen++] = line[*p];
        }
        *p += 1u;
    }
    out[mlen] = '\0';
    return mlen;
}

static bool sa_match_if_not_def(const char *line, size_t len, size_t p, char *macro_out, size_t cap)
{
    size_t mlen;

    sa_skip_ws(line, len, &p);
    if (p >= len || line[p] != '!') {
        return false;
    }
    p += 1u;
    sa_skip_ws(line, len, &p);
    if (!SaPrefixAt(line + p, len - p, "defined")) {
        return false;
    }
    p += strlen("defined");
    sa_skip_ws(line, len, &p);
    if (p >= len || line[p] != '(') {
        return false;
    }
    p += 1u;
    sa_skip_ws(line, len, &p);
    mlen = sa_scan_ident(line, len, &p, macro_out, cap);
    sa_skip_ws(line, len, &p);
    if (p >= len || line[p] != ')') {
        return false;
    }
    p += 1u;
    sa_skip_ws(line, len, &p);
    return mlen > 0u && p == len;
}

static bool SaMatchGuardLine(const char *line, size_t len, char *macro_out, size_t cap)
{
    size_t p = 0u;
    size_t mlen;

    sa_skip_ws(line, len, &p);
    if (p >= len || line[p] != '#') {
        return false;
    }
    p += 1u;
    sa_skip_ws(line, len, &p);
    if (SaPrefixAt(line + p, len - p, "ifndef") && p + 6u < len && isspace((uint8_t)line[p + 6u])) {
        p += 6u;
        sa_skip_ws(line, len, &p);
        mlen = sa_scan_ident(line, len, &p, macro_out, cap);
        sa_skip_ws(line, len, &p);
        return mlen > 0u && p == len;
    }
    if (SaPrefixAt(line + p, len - p, "if") && p + 2u < len && isspace((uint8_t)line[p + 2u])) {
        return sa_match_if_not_def(line, len, p + 2u, macro_out, cap);
    }
    return false;
}

static bool SaMatchDefineLine(const char *line, size_t len, char *macro_out, size_t cap)
{
    size_t p = 0u;
    size_t mlen;

    sa_skip_ws(line, len, &p);
    if (p >= len || line[p] != '#') {
        return false;
    }
    p += 1u;
    sa_skip_ws(line, len, &p);
    if (!SaPrefixAt(line + p, len - p, "define") || p + 6u >= len) {
        return false;
    }
    if (!isspace((uint8_t)line[p + 6u])) {
        return false;
    }
    p += 6u;
    sa_skip_ws(line, len, &p);
    mlen = sa_scan_ident(line, len, &p, macro_out, cap);
    if (mlen == 0u || p >= len || !isspace((uint8_t)line[p])) {
        return false;
    }
    sa_skip_ws(line, len, &p);
    return p < len;
}

static bool sa_skip_defaults_entry(const char *rel_dir, const char *name)
{
    static const char *const ROOT_SKIP[] = {"build", ".git", ".claude", "tests"};

    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) {
        return true;
    }
    return rel_dir[0] == '\0' && SaInList(name, ROOT_SKIP, 4u);
}

static size_t sa_check_default_pair(const char *s, size_t len, const char *prev_guard, const char *rel, size_t line_no)
{
    char macro[SA_IDENT_CAP];
    size_t n_shims = sizeof(SA_PLATFORM_SHIMS) / sizeof(SA_PLATFORM_SHIMS[0]);

    if (!SaMatchDefineLine(s, len, macro, sizeof(macro))) {
        return 0u;
    }
    if (strcmp(macro, prev_guard) != 0 || SaInList(macro, SA_PLATFORM_SHIMS, n_shims)) {
        return 0u;
    }
    printf("FAIL %s:%zu: build default macro %s\n", rel, line_no, macro);
    return 1u;
}

static void sa_scan_defaults_file(const char *rel, const char *full, size_t *checked, size_t *fails)
{
    SaBuf buf;
    size_t i = 0u;
    char prev_guard[SA_IDENT_CAP];
    bool has_prev = false;
    size_t line_no = 1u;

    if (!SaReadFile(full, &buf)) {
        return;
    }
    *checked += 1u;
    prev_guard[0] = '\0';
    while (i < buf.len) {
        size_t ls = i;
        size_t le;
        while (i < buf.len && buf.data[i] != '\n') {
            i += 1u;
        }
        le = (i > ls && buf.data[i - 1u] == '\r') ? (i - 1u) : i;
        if (has_prev) {
            *fails += sa_check_default_pair(buf.data + ls, le - ls, prev_guard, rel, line_no);
        }
        has_prev = SaMatchGuardLine(buf.data + ls, le - ls, prev_guard, sizeof(prev_guard));
        if (i < buf.len && buf.data[i] == '\n') {
            i += 1u;
        }
        line_no += 1u;
    }
}

typedef struct SaDefaultsWalk {
    const char *root;
    size_t checked;
    size_t fails;
} SaDefaultsWalk;

static void SaWalkDefaults(SaDefaultsWalk *wk, const char *rel_dir);

static void sa_visit_defaults_ent(SaDefaultsWalk *wk, const char *rel_dir, const char *name)
{
    char child_rel[SA_PATH_CAP];
    char child_full[SA_PATH_CAP * 2u];
    struct stat st;
    size_t n_sfx = sizeof(SA_DEFAULT_SUFFIXES) / sizeof(SA_DEFAULT_SUFFIXES[0]);

    if (sa_skip_defaults_entry(rel_dir, name)) {
        return;
    }
    if (!SaJoinPath(child_rel, sizeof(child_rel), rel_dir, name, &wk->fails) ||
        !SaJoinPath(child_full, sizeof(child_full), wk->root, child_rel, &wk->fails)) {
        return;
    }
    if (lstat(child_full, &st) != 0) {
        return;
    }
    if (S_ISDIR(st.st_mode)) {
        SaWalkDefaults(wk, child_rel);
    } else if (S_ISREG(st.st_mode) && SaHasAnySuffix(name, SA_DEFAULT_SUFFIXES, n_sfx)) {
        sa_scan_defaults_file(child_rel, child_full, &wk->checked, &wk->fails);
    }
}

static void SaWalkDefaults(SaDefaultsWalk *wk, const char *rel_dir)
{
    char full_dir[SA_PATH_CAP];
    DIR *dir;

    if (!SaJoinPath(full_dir, sizeof(full_dir), wk->root, rel_dir, &wk->fails)) {
        return;
    }
    dir = opendir(full_dir);
    if (dir == 0) {
        return;
    }
    for (;;) {
        struct dirent *ent = readdir(dir);
        if (ent == 0) {
            break;
        }
        sa_visit_defaults_ent(wk, rel_dir, ent->d_name);
    }
    (void)closedir(dir);
}

static int32_t SaCmdDefaults(const char *root)
{
    SaDefaultsWalk wk = {root, 0u, 0u};

    SaWalkDefaults(&wk, "");
    if (wk.fails > 0u) {
        printf("FAIL defaults: %zu violations across %zu files\n", wk.fails, wk.checked);
        return 1;
    }
    printf("PASS no build defaults (%zu files checked)\n", wk.checked);
    return 0;
}

typedef struct SaSizeCounts {
    uint64_t inference;
    uint64_t vendor;
    uint64_t skl2;
    uint64_t tools;
} SaSizeCounts;

static uint64_t sa_count_newlines(const uint8_t *chunk, size_t n)
{
    uint64_t lines = 0u;
    size_t i;

    for (i = 0u; i < n; ++i) {
        if (chunk[i] == '\n') {
            lines += 1u;
        }
    }
    return lines;
}

static ssize_t sa_read_chunk_eintr(int32_t fd, uint8_t *chunk, size_t cap)
{
    for (;;) {
        ssize_t n = read(fd, chunk, cap);
        if (n >= 0 || errno != EINTR) {
            return n;
        }
    }
}

static uint64_t SaCountFileLines(const char *path, size_t *fails)
{
    int32_t fd = open(path, O_RDONLY);
    uint8_t chunk[32768];
    uint64_t lines = 0u;
    bool non_empty = false;
    uint8_t last = '\n';

    if (fd < 0) {
        if (fails != 0) {
            *fails += 1u;
        }
        return 0u;
    }
    for (;;) {
        ssize_t n = sa_read_chunk_eintr(fd, chunk, sizeof(chunk));
        if (n < 0) {
            if (fails != 0) {
                *fails += 1u;
            }
            break;
        }
        if (n == 0) {
            break;
        }
        non_empty = true;
        lines += sa_count_newlines(chunk, (size_t)n);
        last = chunk[n - 1];
    }
    (void)close(fd);
    return (non_empty && last != '\n') ? (lines + 1u) : lines;
}

static void sa_accum_size_file(
    const char *name, const char *child_rel, const char *child_full, SaSizeCounts *counts, size_t *fails)
{
    size_t n_sfx = sizeof(SA_SIZE_SUFFIXES) / sizeof(SA_SIZE_SUFFIXES[0]);
    uint64_t n;

    if (strcmp(name, "Makefile") != 0 && !SaHasAnySuffix(name, SA_SIZE_SUFFIXES, n_sfx)) {
        return;
    }
    n = SaCountFileLines(child_full, fails);
    if (strncmp(child_rel, "skl2/", strlen("skl2/")) == 0) {
        counts->skl2 += n;
    } else if (strncmp(child_rel, "tools/", strlen("tools/")) == 0) {
        counts->tools += n;
    } else if (strncmp(child_rel, "runtime/device/nvrm/vendor/", strlen("runtime/device/nvrm/vendor/")) == 0) {
        counts->vendor += n;
    } else {
        counts->inference += n;
    }
}

typedef struct SaSizeWalk {
    const char *root;
    SaSizeCounts counts;
    size_t fails;
} SaSizeWalk;

static void SaWalkSize(SaSizeWalk *wk, const char *rel_dir);

static void sa_visit_size_ent(SaSizeWalk *wk, const char *rel_dir, const char *name)
{
    char child_rel[SA_PATH_CAP];
    char child_full[SA_PATH_CAP * 2u];
    struct stat st;
    size_t n_excl = sizeof(SA_SIZE_EXCLUDED) / sizeof(SA_SIZE_EXCLUDED[0]);

    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0 || SaInList(name, SA_SIZE_EXCLUDED, n_excl)) {
        return;
    }
    if (!SaJoinPath(child_rel, sizeof(child_rel), rel_dir, name, &wk->fails) ||
        !SaJoinPath(child_full, sizeof(child_full), wk->root, child_rel, &wk->fails)) {
        return;
    }
    if (lstat(child_full, &st) != 0) {
        return;
    }
    if (S_ISDIR(st.st_mode)) {
        SaWalkSize(wk, child_rel);
    } else if (S_ISREG(st.st_mode)) {
        sa_accum_size_file(name, child_rel, child_full, &wk->counts, &wk->fails);
    }
}

static void SaWalkSize(SaSizeWalk *wk, const char *rel_dir)
{
    char full_dir[SA_PATH_CAP];
    DIR *dir;

    if (!SaJoinPath(full_dir, sizeof(full_dir), wk->root, rel_dir, &wk->fails)) {
        return;
    }
    dir = opendir(full_dir);
    if (dir == 0) {
        return;
    }
    for (;;) {
        struct dirent *ent = readdir(dir);
        if (ent == 0) {
            break;
        }
        sa_visit_size_ent(wk, rel_dir, ent->d_name);
    }
    (void)closedir(dir);
}

static int32_t SaCmdSize(const char *root)
{
    SaSizeWalk wk = {root, {0u, 0u, 0u, 0u}, 0u};
    uint64_t total;

    SaWalkSize(&wk, "");
    total = wk.counts.inference + wk.counts.skl2 + wk.counts.tools;
    printf("inference lines: %" PRIu64 "\n", wk.counts.inference);
    printf("vendor lines:    %" PRIu64 "\n", wk.counts.vendor);
    printf("skl2 lines:      %" PRIu64 "\n", wk.counts.skl2);
    printf("tools lines:     %" PRIu64 "\n", wk.counts.tools);
    printf("total non-test authored lines: %" PRIu64 "\n", total);
    return wk.fails > 0u ? 1 : 0;
}

static bool sa_skip_purity_dir(const char *rel_dir, const char *name)
{
    size_t n_skip = sizeof(SA_PURITY_SKIP_DIRS) / sizeof(SA_PURITY_SKIP_DIRS[0]);

    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) {
        return true;
    }
    if (strcmp(name, ".git") == 0 || strcmp(name, "__pycache__") == 0) {
        return true;
    }
    return rel_dir[0] == '\0' && SaInList(name, SA_PURITY_SKIP_DIRS, n_skip);
}

static void SaWalkPurityFiles(const char *root, const char *rel_dir, size_t *fails);

static void sa_visit_purity_file_ent(const char *root, const char *rel_dir, const char *name, size_t *fails)
{
    char child_rel[SA_PATH_CAP];
    char child_full[SA_PATH_CAP * 2u];
    struct stat st;
    size_t n_forbid = sizeof(SA_PURITY_FORBIDDEN_SUFFIXES) / sizeof(SA_PURITY_FORBIDDEN_SUFFIXES[0]);

    if (sa_skip_purity_dir(rel_dir, name)) {
        return;
    }
    if (!SaJoinPath(child_rel, sizeof(child_rel), rel_dir, name, fails) ||
        !SaJoinPath(child_full, sizeof(child_full), root, child_rel, fails)) {
        return;
    }
    if (lstat(child_full, &st) != 0) {
        return;
    }
    if (S_ISDIR(st.st_mode)) {
        SaWalkPurityFiles(root, child_rel, fails);
    } else if (S_ISREG(st.st_mode) && SaHasAnySuffix(name, SA_PURITY_FORBIDDEN_SUFFIXES, n_forbid)) {
        printf("FAIL purity: forbidden C++/CUDA file %s\n", child_rel);
        *fails += 1u;
    }
}

static void SaWalkPurityFiles(const char *root, const char *rel_dir, size_t *fails)
{
    char full_dir[SA_PATH_CAP];
    DIR *dir;

    if (!SaJoinPath(full_dir, sizeof(full_dir), root, rel_dir, fails)) {
        return;
    }
    dir = opendir(full_dir);
    if (dir == 0) {
        return;
    }
    for (;;) {
        struct dirent *ent = readdir(dir);
        if (ent == 0) {
            break;
        }
        sa_visit_purity_file_ent(root, rel_dir, ent->d_name, fails);
    }
    (void)closedir(dir);
}

static bool SaTrimLine(const char *s, size_t len, const char **out_ptr, size_t *out_len)
{
    size_t a = 0u;
    size_t b = len;

    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r')) {
        a += 1u;
    }
    while (b > a && (s[b - 1u] == ' ' || s[b - 1u] == '\t' || s[b - 1u] == '\r')) {
        b -= 1u;
    }
    *out_ptr = s + a;
    *out_len = b - a;
    return b > a;
}

static bool SaMemContains(const char *hay, size_t hay_len, const char *needle)
{
    size_t nlen = strlen(needle);
    size_t i;

    if (nlen == 0u || hay_len < nlen) {
        return false;
    }
    for (i = 0u; i + nlen <= hay_len; ++i) {
        if (memcmp(hay + i, needle, nlen) == 0) {
            return true;
        }
    }
    return false;
}

static bool sa_match_ifdef_cpp(const char *t, size_t len, size_t p)
{
    while (p < len && (t[p] == ' ' || t[p] == '\t')) {
        p += 1u;
    }
    if (!SaPrefixAt(t + p, len - p, "__cplusplus")) {
        return false;
    }
    return p + 11u == len || !SaIsIdentChar((uint8_t)t[p + 11u]);
}

static bool SaLineIsCppIf(const char *t, size_t len)
{
    size_t p = 1u;

    if (len == 0u || t[0] != '#') {
        return false;
    }
    while (p < len && (t[p] == ' ' || t[p] == '\t')) {
        p += 1u;
    }
    if (SaPrefixAt(t + p, len - p, "ifdef") && p + 5u < len && (t[p + 5u] == ' ' || t[p + 5u] == '\t')) {
        return sa_match_ifdef_cpp(t, len, p + 5u);
    }
    if (SaPrefixAt(t + p, len - p, "if") && p + 2u < len) {
        if (t[p + 2u] == ' ' || t[p + 2u] == '\t' || t[p + 2u] == '(') {
            return SaMemContains(t + p, len - p, "__cplusplus");
        }
    }
    return false;
}

static bool SaLineStartsDirective(const char *t, size_t len, const char *kw)
{
    size_t p = 1u;
    size_t klen = strlen(kw);

    if (len == 0u || t[0] != '#') {
        return false;
    }
    while (p < len && (t[p] == ' ' || t[p] == '\t')) {
        p += 1u;
    }
    return SaPrefixAt(t + p, len - p, kw) && (p + klen == len || !SaIsIdentChar((uint8_t)t[p + klen]));
}

typedef struct SaCppBlockState {
    const char *rel;
    size_t *fails;
    bool in_cpp;
    size_t cpp_start;
    size_t cpp_depth;
    size_t body_lines;
    bool valid_extern;
} SaCppBlockState;

static bool sa_is_extern_c_body(const char *t, size_t tl)
{
    if (tl == strlen("extern \"C\" {") && memcmp(t, "extern \"C\" {", tl) == 0) {
        return true;
    }
    return tl == 1u && t[0] == '}';
}

static bool sa_is_any_if_dir(const char *t, size_t tl)
{
    if (SaLineStartsDirective(t, tl, "if") || SaLineStartsDirective(t, tl, "ifdef")) {
        return true;
    }
    return SaLineStartsDirective(t, tl, "ifndef");
}

static void sa_step_cpp_block(SaCppBlockState *st, size_t line_no, const char *t, size_t tl)
{
    if (!st->in_cpp) {
        if (SaLineIsCppIf(t, tl)) {
            st->in_cpp = true;
            st->cpp_start = line_no;
            st->cpp_depth = 1u;
            st->body_lines = 0u;
            st->valid_extern = false;
        }
        return;
    }
    if (sa_is_any_if_dir(t, tl)) {
        st->cpp_depth += 1u;
        st->valid_extern = false;
        st->body_lines += 1u;
        return;
    }
    if (SaLineStartsDirective(t, tl, "endif")) {
        st->cpp_depth -= 1u;
        if (st->cpp_depth == 0u) {
            if (!st->valid_extern || st->body_lines != 1u) {
                printf("FAIL purity: %s:%zu: non-extern-\"C\" __cplusplus block\n", st->rel, st->cpp_start);
                *st->fails += 1u;
            }
            st->in_cpp = false;
        }
        return;
    }
    st->body_lines += 1u;
    st->valid_extern = st->cpp_depth == 1u && st->body_lines == 1u && sa_is_extern_c_body(t, tl);
}

static void SaCheckPurityHeader(const char *full_path, const char *rel, size_t *headers_checked, size_t *fails)
{
    SaBuf buf;
    size_t i = 0u;
    size_t line_no = 1u;
    SaCppBlockState st = {rel, fails, false, 0u, 0u, 0u, false};

    if (!SaReadFile(full_path, &buf)) {
        return;
    }
    *headers_checked += 1u;
    while (i < buf.len) {
        size_t ls = i;
        size_t le;
        const char *t;
        size_t tl;
        while (i < buf.len && buf.data[i] != '\n') {
            i += 1u;
        }
        le = i;
        if (SaTrimLine(buf.data + ls, le - ls, &t, &tl)) {
            sa_step_cpp_block(&st, line_no, t, tl);
        }
        if (i < buf.len && buf.data[i] == '\n') {
            i += 1u;
        }
        line_no += 1u;
    }
    if (st.in_cpp) {
        printf("FAIL purity: %s:%zu: unterminated __cplusplus block\n", rel, st.cpp_start);
        *fails += 1u;
    }
}

typedef struct SaPurityHdrWalk {
    const char *root;
    size_t checked;
    size_t fails;
} SaPurityHdrWalk;

static void SaWalkPurityHeaders(SaPurityHdrWalk *wk, const char *rel_dir);

static void sa_visit_purity_hdr_ent(SaPurityHdrWalk *wk, const char *rel_dir, const char *name)
{
    char child_rel[SA_PATH_CAP];
    char child_full[SA_PATH_CAP * 2u];
    struct stat st;

    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) {
        return;
    }
    if (!SaJoinPath(child_rel, sizeof(child_rel), rel_dir, name, &wk->fails) ||
        strcmp(child_rel, "runtime/device/nvrm/vendor") == 0 ||
        !SaJoinPath(child_full, sizeof(child_full), wk->root, child_rel, &wk->fails)) {
        return;
    }
    if (lstat(child_full, &st) != 0) {
        return;
    }
    if (S_ISDIR(st.st_mode)) {
        SaWalkPurityHeaders(wk, child_rel);
    } else if (S_ISREG(st.st_mode) && SaEndsWith(name, ".h")) {
        SaCheckPurityHeader(child_full, child_rel, &wk->checked, &wk->fails);
    }
}

static void SaWalkPurityHeaders(SaPurityHdrWalk *wk, const char *rel_dir)
{
    char full_dir[SA_PATH_CAP];
    DIR *dir;

    if (strcmp(rel_dir, "runtime/device/nvrm/vendor") == 0) {
        return;
    }
    if (!SaJoinPath(full_dir, sizeof(full_dir), wk->root, rel_dir, &wk->fails)) {
        return;
    }
    dir = opendir(full_dir);
    if (dir == 0) {
        return;
    }
    for (;;) {
        struct dirent *ent = readdir(dir);
        if (ent == 0) {
            break;
        }
        sa_visit_purity_hdr_ent(wk, rel_dir, ent->d_name);
    }
    (void)closedir(dir);
}

static bool SaLineHasWord(const char *line, size_t len, const char *word)
{
    size_t wlen = strlen(word);
    size_t pos = 0u;

    if (wlen == 0u || len < wlen) {
        return false;
    }
    while (pos + wlen <= len) {
        if (memcmp(line + pos, word, wlen) == 0) {
            bool left_ok = pos == 0u || !SaIsIdentChar((uint8_t)line[pos - 1u]);
            bool right_ok = pos + wlen == len ||
                            (!SaIsIdentChar((uint8_t)line[pos + wlen]) && line[pos + wlen] != '+');
            if (left_ok && right_ok) {
                return true;
            }
        }
        pos += 1u;
    }
    return false;
}

static void sa_check_mk_line(const char *line, size_t clen, size_t line_no, size_t *fails)
{
    static const char *const FORBIDDEN_SUBSTR[] = {"nvcc_module", "NVRM_TWIN", "-lcudart", "-lstdc++"};
    static const char *const FORBIDDEN_WORDS[] = {
        "NVCC", "CXX", "CXXFLAGS", "HOST_CUDA_CXX", "nvcc", "g++", "c++"
    };
    size_t k;

    for (k = 0u; k < 4u; ++k) {
        if (strstr(line, FORBIDDEN_SUBSTR[k]) != 0) {
            printf("FAIL purity: Makefile:%zu: forbidden %s reference\n", line_no, FORBIDDEN_SUBSTR[k]);
            *fails += 1u;
        }
    }
    for (k = 0u; k < 7u; ++k) {
        if (SaLineHasWord(line, clen, FORBIDDEN_WORDS[k])) {
            printf("FAIL purity: Makefile:%zu: forbidden %s reference\n", line_no, FORBIDDEN_WORDS[k]);
            *fails += 1u;
        }
    }
}

static void SaCheckPurityMakefile(const char *root, size_t *fails)
{
    char path[SA_PATH_CAP];
    SaBuf buf;
    size_t i = 0u;
    size_t line_no = 1u;

    snprintf(path, sizeof(path), "%s/Makefile", root);
    if (!SaReadFile(path, &buf)) {
        return;
    }
    while (i < buf.len) {
        size_t ls = i;
        size_t le;
        char line[SA_PATH_CAP];
        size_t clen;
        while (i < buf.len && buf.data[i] != '\n') {
            i += 1u;
        }
        le = (i > ls && buf.data[i - 1u] == '\r') ? (i - 1u) : i;
        clen = le - ls;
        if (clen >= sizeof(line)) {
            clen = sizeof(line) - 1u;
        }
        memcpy(line, buf.data + ls, clen);
        line[clen] = '\0';
        sa_check_mk_line(line, clen, line_no, fails);
        if (i < buf.len && buf.data[i] == '\n') {
            i += 1u;
        }
        line_no += 1u;
    }
}

static int32_t SaCmdPurity(const char *root)
{
    SaPurityHdrWalk wk = {root, 0u, 0u};
    size_t r;
    char cuda_dir[SA_PATH_CAP];
    struct stat st;
    size_t n_roots = sizeof(SA_PURITY_HEADER_ROOTS) / sizeof(SA_PURITY_HEADER_ROOTS[0]);

    SaWalkPurityFiles(root, "", &wk.fails);
    if (SaJoinPath(cuda_dir, sizeof(cuda_dir), root, "runtime/device/cuda", &wk.fails) && lstat(cuda_dir, &st) == 0) {
        printf("FAIL purity: forbidden directory runtime/device/cuda exists\n");
        wk.fails += 1u;
    }
    for (r = 0u; r < n_roots; ++r) {
        SaWalkPurityHeaders(&wk, SA_PURITY_HEADER_ROOTS[r]);
    }
    SaCheckPurityMakefile(root, &wk.fails);
    if (wk.fails > 0u) {
        printf("FAIL purity: %zu violations (%zu headers checked)\n", wk.fails, wk.checked);
        return 1;
    }
    printf("PASS purity: 0 C++/CUDA files, 0 non-extern-C __cplusplus blocks, "
           "no runtime/device/cuda, clean Makefile (%zu headers checked)\n",
           wk.checked);
    return 0;
}

#endif
