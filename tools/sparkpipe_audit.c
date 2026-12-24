#include "sparkpipe_audit_checks.h"

static bool SaReadFile(const char *path, SaBuf *out) {
    int32_t fd = open(path, O_RDONLY);
    struct stat st;
    char *buf;
    size_t got = 0u;
    size_t size;
    out->data = 0;
    out->len = 0u;
    if (fd < 0) return false;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        (void)close(fd);
        return false;
    }
    size = (size_t)st.st_size;
    buf = (char *)malloc(size + 1u);
    if (buf == 0) {
        (void)close(fd);
        return false;
    }
    while (got < size) {
        ssize_t n = read(fd, buf + got, size - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            free(buf);
            (void)close(fd);
            return false;
        }
        if (n == 0) break;
        got += (size_t)n;
    }
    (void)close(fd);
    buf[got] = '\0';
    out->data = buf;
    out->len = got;
    return true;
}

static bool sa_skip_comment_dir(const char *rel_dir, const char *name) {
    static const char *const SKIP_ANY[] = { ".", "..", ".git", ".claude", "__pycache__", ".agents", ".lane_cache" };
    if (SaInList(name, SKIP_ANY, sizeof(SKIP_ANY) / sizeof(SKIP_ANY[0]))) return true;
    return rel_dir[0] == '\0' && (strcmp(name, "tests") == 0 || strcmp(name, "build") == 0);
}

typedef struct SaCommentCounts {
    size_t source;
    size_t shell;
    size_t make;
    size_t fails;
} SaCommentCounts;

static void sa_check_comment_file(const char *rel, const char *full, const char *base, SaCommentCounts *cnt) {
    bool is_make = (strcmp(base, "Makefile") == 0 || strcmp(base, "GNUmakefile") == 0 || SaEndsWith(rel, ".mk"));
    bool is_src = SaHasAnySuffix(rel, SA_SOURCE_SUFFIXES,
        sizeof(SA_SOURCE_SUFFIXES) / sizeof(SA_SOURCE_SUFFIXES[0]));
    bool is_sh_ext = SaEndsWith(rel, ".sh") || SaEndsWith(rel, ".bash");
    bool has_dot = strchr(base, '.') != 0;
    SaBuf buf;
    if (!is_make && !is_src && !is_sh_ext && has_dot) return;
    if (!SaReadFile(full, &buf)) return;
    if (is_make) {
        cnt->make += 1u;
        cnt->fails += SaScanMakefile(rel, buf.data, buf.len);
    } else if (is_src) {
        cnt->source += 1u;
        cnt->fails += SaScanSourceBuffer(rel, buf.data, buf.len, 1u, true);
    } else if (is_sh_ext || (!has_dot && SaIsShellShebang(buf.data, buf.len))) {
        cnt->shell += 1u;
        cnt->fails += SaScanShell(rel, buf.data, buf.len);
    }
    free(buf.data);
}

static void SaWalkComments(const char *root, const char *rel_dir, SaCommentCounts *cnt) {
    char full_dir[SA_PATH_CAP];
    DIR *dir;
    if (!SaJoinPath(full_dir, sizeof(full_dir), root, rel_dir, &cnt->fails)) return;
    dir = opendir(full_dir);
    if (dir == 0) return;
    for (;;) {
        struct dirent *ent = readdir(dir);
        char rel[SA_PATH_CAP];
        char full[SA_PATH_CAP * 2u];
        struct stat st;
        if (ent == 0) break;
        if (sa_skip_comment_dir(rel_dir, ent->d_name)) continue;
        if (!SaJoinPath(rel, sizeof(rel), rel_dir, ent->d_name, &cnt->fails)) continue;
        if (!SaJoinPath(full, sizeof(full), root, rel, &cnt->fails)) continue;
        if (lstat(full, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) SaWalkComments(root, rel, cnt);
        else if (S_ISREG(st.st_mode)) sa_check_comment_file(rel, full, ent->d_name, cnt);
    }
    (void)closedir(dir);
}

static int32_t SaCmdComments(const char *root) {
    SaCommentCounts cnt = { 0u, 0u, 0u, 0u };
    SaWalkComments(root, "", &cnt);
    printf("source files checked %zu, shell files checked %zu, makefiles checked %zu\n",
        cnt.source, cnt.shell, cnt.make);
    if (cnt.fails > 0u) {
        printf("FAIL (%zu)\n", cnt.fails);
        return 1;
    }
    printf("PASS no comments in C, C++, CUDA, shell or make sources outside tests\n");
    return 0;
}

static size_t sa_skip_ws(const char *s, size_t len, size_t p) {
    while (p < len && isspace((uint8_t)s[p])) p += 1u;
    return p;
}

static size_t sa_read_ident(const char *s, size_t len, size_t p, char *out, size_t cap) {
    size_t mlen = 0u;
    while (p < len && SaIsIdentChar((uint8_t)s[p])) {
        if (mlen + 1u < cap) out[mlen++] = s[p];
        p += 1u;
    }
    out[mlen] = '\0';
    return p;
}

static bool sa_match_if_defined_guard(const char *line, size_t len, size_t p, char *macro_out, size_t cap) {
    size_t start;
    p = sa_skip_ws(line, len, p);
    if (p >= len || line[p] != '!') return false;
    p = sa_skip_ws(line, len, p + 1u);
    if (!SaPrefixAt(line + p, len - p, "defined")) return false;
    p = sa_skip_ws(line, len, p + 7u);
    if (p >= len || line[p] != '(') return false;
    start = sa_skip_ws(line, len, p + 1u);
    p = sa_read_ident(line, len, start, macro_out, cap);
    if (p == start) return false;
    p = sa_skip_ws(line, len, p);
    if (p >= len || line[p] != ')') return false;
    return sa_skip_ws(line, len, p + 1u) == len;
}

static bool SaMatchGuardLine(const char *line, size_t len, char *macro_out, size_t cap) {
    size_t p = sa_skip_ws(line, len, 0u);
    if (p >= len || line[p] != '#') return false;
    p = sa_skip_ws(line, len, p + 1u);
    if (SaPrefixAt(line + p, len - p, "ifndef") && p + 6u < len && isspace((uint8_t)line[p + 6u])) {
        size_t start = sa_skip_ws(line, len, p + 6u);
        p = sa_read_ident(line, len, start, macro_out, cap);
        return p > start && sa_skip_ws(line, len, p) == len;
    }
    if (SaPrefixAt(line + p, len - p, "if") && p + 2u < len && isspace((uint8_t)line[p + 2u]))
        return sa_match_if_defined_guard(line, len, p + 2u, macro_out, cap);
    return false;
}

static bool SaMatchDefineLine(const char *line, size_t len, char *macro_out, size_t cap) {
    size_t p = sa_skip_ws(line, len, 0u);
    size_t start;
    if (p >= len || line[p] != '#') return false;
    p = sa_skip_ws(line, len, p + 1u);
    if (!SaPrefixAt(line + p, len - p, "define") || p + 6u >= len || !isspace((uint8_t)line[p + 6u]))
        return false;
    start = sa_skip_ws(line, len, p + 6u);
    p = sa_read_ident(line, len, start, macro_out, cap);
    if (p == start || p >= len || !isspace((uint8_t)line[p])) return false;
    return sa_skip_ws(line, len, p) < len;
}

static void sa_check_defaults_file(const char *child_rel, const char *child_full, size_t *checked, size_t *fails) {
    SaBuf buf;
    size_t i = 0u;
    size_t line_no = 1u;
    char prev_guard[SA_IDENT_CAP];
    bool has_prev = false;
    if (!SaReadFile(child_full, &buf)) return;
    *checked += 1u;
    prev_guard[0] = '\0';
    while (i < buf.len) {
        size_t ls = i;
        size_t le;
        char macro[SA_IDENT_CAP];
        while (i < buf.len && buf.data[i] != '\n') i += 1u;
        le = i;
        if (le > ls && buf.data[le - 1u] == '\r') le -= 1u;
        if (has_prev && SaMatchDefineLine(buf.data + ls, le - ls, macro, sizeof(macro)) &&
            strcmp(macro, prev_guard) == 0 &&
            !SaInList(macro, SA_PLATFORM_SHIMS, sizeof(SA_PLATFORM_SHIMS) / sizeof(SA_PLATFORM_SHIMS[0]))) {
            printf("FAIL %s:%zu: build default macro %s\n", child_rel, line_no, macro);
            *fails += 1u;
        }
        has_prev = SaMatchGuardLine(buf.data + ls, le - ls, prev_guard, sizeof(prev_guard));
        if (i < buf.len && buf.data[i] == '\n') i += 1u;
        line_no += 1u;
    }
    free(buf.data);
}

static void SaWalkDefaults(const char *root, const char *rel_dir, size_t *files_checked, size_t *fails) {
    static const char *const SKIP_ROOT[] = { "build", ".git", ".claude", "tests" };
    char full_dir[SA_PATH_CAP];
    DIR *dir;
    if (!SaJoinPath(full_dir, sizeof(full_dir), root, rel_dir, fails)) return;
    dir = opendir(full_dir);
    if (dir == 0) return;
    for (;;) {
        struct dirent *ent = readdir(dir);
        char child_rel[SA_PATH_CAP];
        char child_full[SA_PATH_CAP * 2u];
        struct stat st;
        if (ent == 0) break;
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        if (rel_dir[0] == '\0' && SaInList(ent->d_name, SKIP_ROOT, sizeof(SKIP_ROOT) / sizeof(SKIP_ROOT[0]))) continue;
        if (!SaJoinPath(child_rel, sizeof(child_rel), rel_dir, ent->d_name, fails)) continue;
        if (!SaJoinPath(child_full, sizeof(child_full), root, child_rel, fails)) continue;
        if (lstat(child_full, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) SaWalkDefaults(root, child_rel, files_checked, fails);
        else if (S_ISREG(st.st_mode) && SaHasAnySuffix(ent->d_name, SA_DEFAULT_SUFFIXES,
                sizeof(SA_DEFAULT_SUFFIXES) / sizeof(SA_DEFAULT_SUFFIXES[0])))
            sa_check_defaults_file(child_rel, child_full, files_checked, fails);
    }
    (void)closedir(dir);
}

static int32_t SaCmdDefaults(const char *root) {
    size_t checked = 0u;
    size_t fails = 0u;
    SaWalkDefaults(root, "", &checked, &fails);
    if (fails > 0u) {
        printf("FAIL defaults: %zu violations across %zu files\n", fails, checked);
        return 1;
    }
    printf("PASS no build defaults (%zu files checked)\n", checked);
    return 0;
}

static char *SaDupStr(const char *s, size_t n) {
    char *out = (char *)malloc(n + 1u);
    if (out != 0) {
        memcpy(out, s, n);
        out[n] = '\0';
    }
    return out;
}

static size_t sa_norm_ident(const char *s, size_t len, size_t i, char *norm, size_t *nlen) {
    size_t start = i;
    char word[SA_IDENT_CAP];
    size_t wlen;
    while (i < len && SaIsIdentChar((uint8_t)s[i])) i += 1u;
    wlen = i - start;
    if (wlen < sizeof(word)) {
        memcpy(word, s + start, wlen);
        word[wlen] = '\0';
        if (SaInList(word, SA_C_KEYWORDS, sizeof(SA_C_KEYWORDS) / sizeof(SA_C_KEYWORDS[0]))) {
            if (*nlen + wlen < 2048u) {
                memcpy(norm + *nlen, word, wlen);
                *nlen += wlen;
            }
            return i;
        }
    }
    if (*nlen + 1u < 2048u) norm[(*nlen)++] = 'I';
    return i;
}

static SaNormLine SaNormalizeCodeLine(const char *s, size_t len) {
    static const char *const TRIVIAL[] = { "{", "}", "} ;", "else", "break ;", "return ;" };
    char norm[2048];
    size_t nlen = 0u;
    size_t i = 0u;
    SaNormLine res;
    while (i < len) {
        uint8_t c = (uint8_t)s[i];
        if (isspace(c)) {
            i += 1u;
            continue;
        }
        if (nlen > 0u && nlen + 2u < sizeof(norm)) norm[nlen++] = ' ';
        if (isalpha(c) || c == '_') {
            i = sa_norm_ident(s, len, i, norm, &nlen);
        } else if (isdigit(c)) {
            while (i < len && (isalnum((uint8_t)s[i]) || s[i] == '.')) i += 1u;
            if (nlen + 1u < sizeof(norm)) norm[nlen++] = 'N';
        } else if (c == '"' || c == '\'') {
            char q = (char)c;
            i += 1u;
            while (i < len && s[i] != q) i += (s[i] == '\\' && i + 1u < len) ? 2u : 1u;
            if (i < len) i += 1u;
            if (nlen + 1u < sizeof(norm)) norm[nlen++] = 'S';
        } else {
            if (nlen + 1u < sizeof(norm)) norm[nlen++] = (char)c;
            i += 1u;
        }
    }
    norm[nlen] = '\0';
    res.hash = SaFnv1a(norm, nlen);
    res.informative = nlen > 2u && !SaInList(norm, TRIVIAL, sizeof(TRIVIAL) / sizeof(TRIVIAL[0]));
    return res;
}

#include "sparkpipe_audit_func_helpers.h"

static void SaExtractFuncsFromFile(
    const char *rel, const char *full, SaFunc **funcs, size_t *fn_count, size_t *fn_cap) {
    SaBuf buf;
    SaExtractState st;
    char *stripped;
    size_t pos = 0u;
    if (!SaReadFile(full, &buf)) return;
    stripped = sa_alloc_strip_buf(&buf, &pos);
    sa_free_buf(buf.data);
    if (stripped == 0) return;
    memset(&st, 0, sizeof(st));
    st.rel = rel;
    st.funcs = funcs;
    st.fn_count = fn_count;
    st.fn_cap = fn_cap;
    st.stripped = stripped;
    st.pos = pos;
    sa_scan_lines(&st);
    sa_free_buf(st.body);
    sa_free_buf(stripped);
}

static void SaWalkDup(const char *root, const char *rel_dir, SaFunc **funcs, size_t *fn_count, size_t *fn_cap,
    size_t *files_scanned, size_t *fails) {
    char full_dir[SA_PATH_CAP];
    DIR *dir;
    if (!SaJoinPath(full_dir, sizeof(full_dir), root, rel_dir, fails)) return;
    dir = opendir(full_dir);
    if (dir == 0) return;
    for (;;) {
        struct dirent *ent = readdir(dir);
        char child_rel[SA_PATH_CAP];
        char child_full[SA_PATH_CAP * 2u];
        struct stat st;
        if (ent == 0) break;
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        if (strcmp(ent->d_name, "vendor") == 0 || strcmp(ent->d_name, "tests") == 0 ||
            strcmp(ent->d_name, "build") == 0) continue;
        if (!SaJoinPath(child_rel, sizeof(child_rel), rel_dir, ent->d_name, fails)) continue;
        if (!SaJoinPath(child_full, sizeof(child_full), root, child_rel, fails)) continue;
        if (lstat(child_full, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) SaWalkDup(root, child_rel, funcs, fn_count, fn_cap, files_scanned, fails);
        else if (S_ISREG(st.st_mode) && SaHasAnySuffix(ent->d_name, SA_DUP_SUFFIXES,
                sizeof(SA_DUP_SUFFIXES) / sizeof(SA_DUP_SUFFIXES[0]))) {
            *files_scanned += 1u;
            SaExtractFuncsFromFile(child_rel, child_full, funcs, fn_count, fn_cap);
        }
    }
    (void)closedir(dir);
}

static bool sa_win_table_grow(SaWinBucket **table, size_t *cap) {
    size_t new_cap = (*cap == 0u) ? 16384u : (*cap * 2u);
    SaWinBucket *nt = (SaWinBucket *)calloc(new_cap, sizeof(*nt));
    size_t i;
    if (nt == 0) return false;
    for (i = 0u; i < *cap; ++i) {
        if ((*table)[i].hash != 0u) {
            size_t j = (size_t)((*table)[i].hash & (uint64_t)(new_cap - 1u));
            while (nt[j].hash != 0u) j = (j + 1u) & (new_cap - 1u);
            nt[j] = (*table)[i];
        }
    }
    free(*table);
    *table = nt;
    *cap = new_cap;
    return true;
}

static void SaWinTableInsert(
    SaWinBucket **table, size_t *cap, size_t *used, uint64_t h, uint32_t fn_idx, uint32_t off) {
    size_t mask;
    size_t idx;
    SaWinBucket *b;
    if ((*used + 1u) * 10u >= (*cap) * 7u && !sa_win_table_grow(table, cap)) return;
    mask = *cap - 1u;
    idx = (size_t)(h & (uint64_t)mask);
    while ((*table)[idx].hash != 0u && (*table)[idx].hash != h) idx = (idx + 1u) & mask;
    b = &(*table)[idx];
    if (b->hash == 0u) {
        b->hash = h;
        *used += 1u;
    }
    if (b->count > SA_DUP_MAX_OCC) return;
    if (b->count == b->cap) {
        uint32_t nc = b->cap == 0u ? 4u : b->cap * 2u;
        SaWinOcc *grown = (SaWinOcc *)realloc(b->occ, (size_t)nc * sizeof(*grown));
        if (grown == 0) return;
        b->occ = grown;
        b->cap = nc;
    }
    b->occ[b->count].fn_idx = fn_idx;
    b->occ[b->count].offset = off;
    b->count += 1u;
}

static bool sa_pair_table_grow(SaPairBucket **table, size_t *cap) {
    size_t new_cap = (*cap == 0u) ? 4096u : (*cap * 2u);
    SaPairBucket *nt = (SaPairBucket *)calloc(new_cap, sizeof(*nt));
    size_t i;
    if (nt == 0) return false;
    for (i = 0u; i < *cap; ++i) {
        if ((*table)[i].key != 0u) {
            size_t j = (size_t)(SaFnv1a(&(*table)[i].key, sizeof(uint64_t)) & (uint64_t)(new_cap - 1u));
            while (nt[j].key != 0u) j = (j + 1u) & (new_cap - 1u);
            nt[j] = (*table)[i];
        }
    }
    free(*table);
    *table = nt;
    *cap = new_cap;
    return true;
}

static void SaPairTableInsert(
    SaPairBucket **table, size_t *cap, size_t *used, uint64_t key, uint32_t a_off, uint32_t b_off) {
    size_t mask;
    size_t idx;
    SaPairBucket *b;
    if ((*used + 1u) * 10u >= (*cap) * 7u && !sa_pair_table_grow(table, cap)) return;
    mask = *cap - 1u;
    idx = (size_t)(SaFnv1a(&key, sizeof(uint64_t)) & (uint64_t)mask);
    while ((*table)[idx].key != 0u && (*table)[idx].key != key) idx = (idx + 1u) & mask;
    b = &(*table)[idx];
    if (b->key == 0u) {
        b->key = key;
        *used += 1u;
    }
    if (b->count == b->cap) {
        uint32_t nc = b->cap == 0u ? 8u : b->cap * 2u;
        SaSeed *grown = (SaSeed *)realloc(b->seeds, (size_t)nc * sizeof(*grown));
        if (grown == 0) return;
        b->seeds = grown;
        b->cap = nc;
    }
    b->seeds[b->count].a_off = a_off;
    b->seeds[b->count].b_off = b_off;
    b->count += 1u;
}

#include "sparkpipe_audit_dup_helpers.h"

static int32_t SaCmdDup(const char *root, uint32_t min_lines, bool json_mode) {
    SaDupCtx ctx;
    size_t root_count = sizeof(SA_DUP_ROOTS) / sizeof(SA_DUP_ROOTS[0]);
    size_t idx;
    memset(&ctx, 0, sizeof(ctx));
    for (idx = 0u; idx < root_count; ++idx) {
        SaWalkDup(root, SA_DUP_ROOTS[idx],
            &ctx.funcs, &ctx.fn_count, &ctx.fn_cap, &ctx.files, &ctx.fails);
    }
    for (idx = 0u; idx < ctx.fn_count; ++idx) sa_dup_win_fn(&ctx, (uint32_t)idx);
    for (idx = 0u; idx < ctx.wcap; ++idx) sa_dup_pair_bucket(&ctx, &ctx.wtab[idx]);
    sa_dup_free_wins(&ctx);
    for (idx = 0u; idx < ctx.pcap; ++idx) sa_dup_scan_seeds(&ctx, &ctx.ptab[idx], min_lines);
    sa_dup_free_pairs(&ctx);
    if (ctx.hit_count > 1u) qsort(ctx.hits, ctx.hit_count, sizeof(*ctx.hits), SaCmpHit);
    if (json_mode) sa_dup_print_json(&ctx, min_lines);
    else sa_dup_print_md(&ctx, min_lines);
    sa_dup_free_all(&ctx);
    return ctx.fails > 0u ? 1 : 0;
}

static void SaWalkPurityFiles(const char *root, const char *rel_dir, size_t *fails) {
    char full_dir[SA_PATH_CAP];
    DIR *dir;
    if (!SaJoinPath(full_dir, sizeof(full_dir), root, rel_dir, fails)) return;
    dir = opendir(full_dir);
    if (dir == 0) return;
    for (;;) {
        struct dirent *ent = readdir(dir);
        char child_rel[SA_PATH_CAP];
        char child_full[SA_PATH_CAP * 2u];
        struct stat st;
        if (ent == 0) break;
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        if (rel_dir[0] == '\0' && SaInList(ent->d_name, SA_PURITY_SKIP_DIRS,
                sizeof(SA_PURITY_SKIP_DIRS) / sizeof(SA_PURITY_SKIP_DIRS[0]))) continue;
        if (strcmp(ent->d_name, ".git") == 0 || strcmp(ent->d_name, "__pycache__") == 0) continue;
        if (!SaJoinPath(child_rel, sizeof(child_rel), rel_dir, ent->d_name, fails)) continue;
        if (!SaJoinPath(child_full, sizeof(child_full), root, child_rel, fails)) continue;
        if (lstat(child_full, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) SaWalkPurityFiles(root, child_rel, fails);
        else if (S_ISREG(st.st_mode) && SaHasAnySuffix(ent->d_name, SA_PURITY_FORBIDDEN_SUFFIXES,
                sizeof(SA_PURITY_FORBIDDEN_SUFFIXES) / sizeof(SA_PURITY_FORBIDDEN_SUFFIXES[0]))) {
            printf("FAIL purity: forbidden C++/CUDA file %s\n", child_rel);
            *fails += 1u;
        }
    }
    (void)closedir(dir);
}

typedef struct SaCppBlockState {
    bool in_cpp;
    bool valid_extern;
    size_t cpp_start;
    size_t cpp_depth;
    size_t body_lines;
} SaCppBlockState;

static void sa_purity_header_line(
    const char *t, size_t tl, const char *rel, size_t line_no, SaCppBlockState *st, size_t *fails) {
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
    if (SaLineStartsDirective(t, tl, "if") || SaLineStartsDirective(t, tl, "ifdef") ||
        SaLineStartsDirective(t, tl, "ifndef")) {
        st->cpp_depth += 1u;
        st->valid_extern = false;
        st->body_lines += 1u;
        return;
    }
    if (SaLineStartsDirective(t, tl, "endif")) {
        st->cpp_depth -= 1u;
        if (st->cpp_depth == 0u) {
            if (!st->valid_extern || st->body_lines != 1u) {
                printf("FAIL purity: %s:%zu: non-extern-\"C\" __cplusplus block\n", rel, st->cpp_start);
                *fails += 1u;
            }
            st->in_cpp = false;
        }
        return;
    }
    st->body_lines += 1u;
    if (st->cpp_depth == 1u && st->body_lines == 1u &&
        ((tl == strlen("extern \"C\" {") && memcmp(t, "extern \"C\" {", tl) == 0) || (tl == 1u && t[0] == '}')))
        st->valid_extern = true;
    else st->valid_extern = false;
}

static void SaCheckPurityHeader(const char *full_path, const char *rel, size_t *headers_checked, size_t *fails) {
    SaBuf buf;
    SaCppBlockState st = { false, false, 0u, 0u, 0u };
    size_t i = 0u;
    size_t line_no = 1u;
    if (!SaReadFile(full_path, &buf)) return;
    *headers_checked += 1u;
    while (i < buf.len) {
        size_t ls = i;
        const char *t;
        size_t tl;
        while (i < buf.len && buf.data[i] != '\n') i += 1u;
        if (SaTrimLine(buf.data + ls, i - ls, &t, &tl))
            sa_purity_header_line(t, tl, rel, line_no, &st, fails);
        if (i < buf.len && buf.data[i] == '\n') i += 1u;
        line_no += 1u;
    }
    if (st.in_cpp) {
        printf("FAIL purity: %s:%zu: unterminated __cplusplus block\n", rel, st.cpp_start);
        *fails += 1u;
    }
    free(buf.data);
}

static void SaWalkPurityHeaders(const char *root, const char *rel_dir, size_t *headers_checked, size_t *fails) {
    char full_dir[SA_PATH_CAP];
    DIR *dir;
    if (strcmp(rel_dir, "runtime/device/nvrm/vendor") == 0) return;
    if (!SaJoinPath(full_dir, sizeof(full_dir), root, rel_dir, fails)) return;
    dir = opendir(full_dir);
    if (dir == 0) return;
    for (;;) {
        struct dirent *ent = readdir(dir);
        char child_rel[SA_PATH_CAP];
        char child_full[SA_PATH_CAP * 2u];
        struct stat st;
        if (ent == 0) break;
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        if (!SaJoinPath(child_rel, sizeof(child_rel), rel_dir, ent->d_name, fails)) continue;
        if (strcmp(child_rel, "runtime/device/nvrm/vendor") == 0) continue;
        if (!SaJoinPath(child_full, sizeof(child_full), root, child_rel, fails)) continue;
        if (lstat(child_full, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) SaWalkPurityHeaders(root, child_rel, headers_checked, fails);
        else if (S_ISREG(st.st_mode) && SaEndsWith(ent->d_name, ".h"))
            SaCheckPurityHeader(child_full, child_rel, headers_checked, fails);
    }
    (void)closedir(dir);
}

static void sa_purity_makefile_line(const char *line, size_t clen, size_t line_no, size_t *fails) {
    static const char *const FORBIDDEN_SUBS[] = { "nvcc_module", "NVRM_TWIN", "-lcudart", "-lstdc++" };
    static const char *const FORBIDDEN_WORDS[] = { "NVCC", "CXX", "CXXFLAGS", "HOST_CUDA_CXX", "nvcc", "g++", "c++" };
    size_t k;
    for (k = 0u; k < sizeof(FORBIDDEN_SUBS) / sizeof(FORBIDDEN_SUBS[0]); ++k) {
        if (strstr(line, FORBIDDEN_SUBS[k]) != 0) {
            printf("FAIL purity: Makefile:%zu: forbidden %s reference\n", line_no, FORBIDDEN_SUBS[k]);
            *fails += 1u;
        }
    }
    for (k = 0u; k < sizeof(FORBIDDEN_WORDS) / sizeof(FORBIDDEN_WORDS[0]); ++k) {
        if (SaLineHasWord(line, clen, FORBIDDEN_WORDS[k])) {
            printf("FAIL purity: Makefile:%zu: forbidden %s reference\n", line_no, FORBIDDEN_WORDS[k]);
            *fails += 1u;
        }
    }
}

static void SaCheckPurityMakefile(const char *root, size_t *fails) {
    char path[SA_PATH_CAP];
    SaBuf buf;
    size_t i = 0u;
    size_t line_no = 1u;
    snprintf(path, sizeof(path), "%s/Makefile", root);
    if (!SaReadFile(path, &buf)) return;
    while (i < buf.len) {
        size_t ls = i;
        size_t le;
        char line[SA_PATH_CAP];
        size_t clen;
        while (i < buf.len && buf.data[i] != '\n') i += 1u;
        le = i;
        if (le > ls && buf.data[le - 1u] == '\r') le -= 1u;
        clen = le - ls;
        if (clen >= sizeof(line)) clen = sizeof(line) - 1u;
        memcpy(line, buf.data + ls, clen);
        line[clen] = '\0';
        sa_purity_makefile_line(line, clen, line_no, fails);
        if (i < buf.len && buf.data[i] == '\n') i += 1u;
        line_no += 1u;
    }
    free(buf.data);
}

static int32_t SaCmdPurity(const char *root) {
    size_t fails = 0u;
    size_t headers_checked = 0u;
    size_t r;
    char cuda_dir[SA_PATH_CAP];
    struct stat st;
    SaWalkPurityFiles(root, "", &fails);
    if (SaJoinPath(cuda_dir, sizeof(cuda_dir), root, "runtime/device/cuda", &fails) && lstat(cuda_dir, &st) == 0) {
        printf("FAIL purity: forbidden directory runtime/device/cuda exists\n");
        fails += 1u;
    }
    for (r = 0u; r < sizeof(SA_PURITY_HEADER_ROOTS) / sizeof(SA_PURITY_HEADER_ROOTS[0]); ++r)
        SaWalkPurityHeaders(root, SA_PURITY_HEADER_ROOTS[r], &headers_checked, &fails);
    SaCheckPurityMakefile(root, &fails);
    if (fails > 0u) {
        printf("FAIL purity: %zu violations (%zu headers checked)\n", fails, headers_checked);
        return 1;
    }
    printf("PASS purity: 0 C++/CUDA files, 0 non-extern-C __cplusplus blocks, no runtime/device/cuda, clean Makefile ("
        "%zu headers checked)\n", headers_checked);
    return 0;
}

int main(int argc, char **argv) {
    const char *root = ".";
    uint32_t min_lines = SA_DUP_DEFAULT_MIN;
    bool json_mode = false;
    int32_t i;
    if (argc < 2) {
        fprintf(stderr,
            "usage: sparkpipe_audit <comments|defaults|size|dup|purity|all> [root] [--min-lines N] [--json]\n");
        return 2;
    }
    for (i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--json") == 0) {
            json_mode = true;
        } else if (strcmp(argv[i], "--min-lines") == 0 && i + 1 < argc) {
            char *end = 0;
            uint64_t v = (errno = 0, (uint64_t)strtoull(argv[++i], &end, 10));
            if (end != argv[i] && *end == '\0' && errno == 0 && v >= 8u)
                min_lines = v > (uint64_t)UINT32_MAX ? UINT32_MAX : (uint32_t)v;
        } else {
            root = argv[i];
        }
    }
    if (strcmp(argv[1], "comments") == 0) return SaCmdComments(root);
    if (strcmp(argv[1], "defaults") == 0) return SaCmdDefaults(root);
    if (strcmp(argv[1], "size") == 0) return SaCmdSize(root);
    if (strcmp(argv[1], "dup") == 0) return SaCmdDup(root, min_lines, json_mode);
    if (strcmp(argv[1], "purity") == 0) return SaCmdPurity(root);
    if (strcmp(argv[1], "all") == 0) {
        int32_t rc = 0;
        rc |= SaCmdComments(root);
        rc |= SaCmdDefaults(root);
        rc |= SaCmdPurity(root);
        rc |= SaCmdSize(root);
        return rc != 0 ? 1 : 0;
    }
    fprintf(stderr, "sparkpipe_audit: unknown subcommand '%s'\n", argv[1]);
    return 2;
}
