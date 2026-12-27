#ifndef SPARKPIPE_AUDIT_COMMENTS_H
#define SPARKPIPE_AUDIT_COMMENTS_H

#include "sparkpipe_audit_base.h"

static bool sa_term_boundary(const char *s, size_t rem, size_t off)
{
    return off == rem || (!SaIsIdentChar((uint8_t)s[off]) && s[off] != '.');
}

static bool sa_is_zero_suffix(char ch)
{
    return ch == 'u' || ch == 'U' || ch == 'l' || ch == 'L';
}

static bool sa_is_forbidden_if_expr(const char *s, size_t rem)
{
    size_t r = 0u;

    if (rem == 0u) {
        return false;
    }
    if (s[0] == '0') {
        while (r < rem && s[r] == '0') {
            r += 1u;
        }
        while (r < rem && sa_is_zero_suffix(s[r])) {
            r += 1u;
        }
        return sa_term_boundary(s, rem, r);
    }
    if (SaPrefixAt(s, rem, "false")) {
        return sa_term_boundary(s, rem, strlen("false"));
    }
    if (SaPrefixAt(s, rem, "!1")) {
        return sa_term_boundary(s, rem, strlen("!1"));
    }
    return false;
}

static bool sa_kw_at(const char *s, size_t rem, const char *kw)
{
    size_t klen = strlen(kw);
    return SaPrefixAt(s, rem, kw) && (klen == rem || !SaIsIdentChar((uint8_t)s[klen]));
}

static size_t sa_check_include_target(const char *s, size_t rem, const char *rel, size_t line_no)
{
    size_t q = 0u;
    size_t end;
    char target[SA_PATH_CAP];
    size_t tlen;
    size_t n_sfx = sizeof(SA_SOURCE_SUFFIXES) / sizeof(SA_SOURCE_SUFFIXES[0]);

    while (q < rem && (s[q] == ' ' || s[q] == '\t')) {
        q += 1u;
    }
    if (q >= rem || s[q] != '"') {
        return 0u;
    }
    end = q + 1u;
    while (end < rem && s[end] != '"') {
        end += 1u;
    }
    tlen = end - (q + 1u);
    if (end >= rem || tlen >= sizeof(target)) {
        return 0u;
    }
    memcpy(target, s + q + 1u, tlen);
    target[tlen] = '\0';
    if (!SaHasAnySuffix(target, SA_SOURCE_SUFFIXES, n_sfx)) {
        printf("FAIL %s:%zu: include of non-source file %s\n", rel, line_no, target);
        return 1u;
    }
    return 0u;
}

static bool sa_is_if_delim(char ch)
{
    return ch == ' ' || ch == '\t' || ch == '(';
}

static bool sa_is_if_or_elif(const char *s, size_t rem, size_t *kw_len)
{
    if (SaPrefixAt(s, rem, "if") && (rem == 2u || sa_is_if_delim(s[2]))) {
        *kw_len = 2u;
        return true;
    }
    if (SaPrefixAt(s, rem, "elif") && (rem == 4u || sa_is_if_delim(s[4]))) {
        *kw_len = 4u;
        return true;
    }
    return false;
}

static size_t sa_check_pragma_dir(const char *s, size_t rem, const char *rel, size_t line_no)
{
    size_t q = 6u;

    while (q < rem && (s[q] == ' ' || s[q] == '\t')) {
        q += 1u;
    }
    if (sa_kw_at(s + q, rem - q, "message") || sa_kw_at(s + q, rem - q, "comment")) {
        printf("FAIL %s:%zu: forbidden directive #pragma\n", rel, line_no);
        return 1u;
    }
    return 0u;
}

static size_t sa_check_if_clause(
    const char *s, size_t rem, size_t kw_len, const char *rel, size_t line_no)
{
    while (kw_len < rem && sa_is_if_delim(s[kw_len])) {
        kw_len += 1u;
    }
    if (kw_len < rem && sa_is_forbidden_if_expr(s + kw_len, rem - kw_len)) {
        printf("FAIL %s:%zu: forbidden directive\n", rel, line_no);
        return 1u;
    }
    return 0u;
}

static bool sa_is_banned_kw_dir(const char *s, size_t rem)
{
    if (sa_kw_at(s, rem, "warning") || sa_kw_at(s, rem, "ident")) {
        return true;
    }
    return sa_kw_at(s, rem, "sccs");
}

static size_t sa_eval_directive_body(
    const char *s, size_t rem, const char *rel, size_t line_no, bool check_includes)
{
    size_t kw_len = 0u;

    if (sa_is_if_or_elif(s, rem, &kw_len)) {
        return sa_check_if_clause(s, rem, kw_len, rel, line_no);
    }
    if (sa_is_banned_kw_dir(s, rem)) {
        printf("FAIL %s:%zu: forbidden directive #%.7s\n", rel, line_no, s);
        return 1u;
    }
    if (SaPrefixAt(s, rem, "pragma") && rem > 6u && (s[6] == ' ' || s[6] == '\t')) {
        return sa_check_pragma_dir(s, rem, rel, line_no);
    }
    if (check_includes && SaPrefixAt(s, rem, "include") && rem > 7u) {
        if (s[7] == ' ' || s[7] == '\t') {
            return sa_check_include_target(s + 7u, rem - 7u, rel, line_no);
        }
    }
    return 0u;
}

static size_t SaCheckDirectiveLine(
    const char *line, size_t len, const char *rel, size_t line_no, bool check_includes)
{
    size_t p = 0u;

    while (p < len && (line[p] == ' ' || line[p] == '\t')) {
        p += 1u;
    }
    if (p >= len || line[p] != '#') {
        return 0u;
    }
    p += 1u;
    while (p < len && (line[p] == ' ' || line[p] == '\t')) {
        p += 1u;
    }
    if (p >= len) {
        return 0u;
    }
    return sa_eval_directive_body(line + p, len - p, rel, line_no, check_includes);
}

#include "sparkpipe_audit_scan_helpers.h"

static size_t SaScanSourceBuffer(
    const char *rel, const char *raw, size_t raw_len, size_t line_base, bool full_checks)
{
    SaScanCtx ctx = {rel, 0, 0u, 0, 0, 0u, 0u, 0u};

    if (!sa_scan_bind_bufs(&ctx, raw_len, full_checks)) {
        return 1u;
    }
    sa_scan_splice(raw, raw_len, line_base, &ctx, (char *)ctx.src);
    while (ctx.pos < ctx.slen) {
        if (!sa_scan_step(&ctx)) {
            break;
        }
    }
    if (full_checks && ctx.blk != 0) {
        sa_scan_directives(&ctx, line_base);
    }
    sa_scan_clear_bufs(&ctx);
    return ctx.fails;
}

static size_t SaScanMakefile(const char *rel, const char *raw, size_t raw_len)
{
    size_t i = 0u;
    size_t line_no = 1u;
    size_t fails = 0u;

    while (i < raw_len) {
        size_t p = i;
        while (i < raw_len && raw[i] != '\n') {
            i += 1u;
        }
        while (p < i && (raw[p] == ' ' || raw[p] == '\t')) {
            p += 1u;
        }
        if (p < i && raw[p] == '#') {
            printf("FAIL %s:%zu: comment\n", rel, line_no);
            fails += 1u;
        }
        if (i < raw_len && raw[i] == '\n') {
            i += 1u;
        }
        line_no += 1u;
    }
    return fails;
}

static size_t sa_shell_name_len(const char *s, size_t rem)
{
    if (SaPrefixAt(s, rem, "bash") || SaPrefixAt(s, rem, "dash")) {
        return 4u;
    }
    if (SaPrefixAt(s, rem, "zsh")) {
        return 3u;
    }
    if (SaPrefixAt(s, rem, "sh")) {
        return 2u;
    }
    return 0u;
}

static bool sa_is_shell_end(char ch)
{
    return ch == ' ' || ch == '\t' || ch == '\r';
}

static bool SaIsShellShebang(const char *raw, size_t raw_len)
{
    size_t end = 0u;
    size_t p;

    if (raw_len < 4u || raw[0] != '#' || raw[1] != '!') {
        return false;
    }
    while (end < raw_len && raw[end] != '\n') {
        end += 1u;
    }
    for (p = 2u; p + 2u <= end; ++p) {
        size_t sh_len;
        if (raw[p - 1u] != '/' && raw[p - 1u] != ' ') {
            continue;
        }
        sh_len = sa_shell_name_len(raw + p, end - p);
        if (sh_len > 0u && (p + sh_len == end || sa_is_shell_end(raw[p + sh_len]))) {
            return true;
        }
    }
    return false;
}

typedef struct SaHeredocTag {
    bool strip_tabs;
    bool is_source;
    char tag[SA_IDENT_CAP];
} SaHeredocTag;

typedef struct SaHeredocCursor {
    size_t pos;
    size_t line;
    size_t body_end;
} SaHeredocCursor;

static bool sa_is_shell_delim(char ch)
{
    if (ch == ' ' || ch == '\t' || ch == '"') {
        return true;
    }
    if (ch == '<' || ch == '>' || ch == '|') {
        return true;
    }
    return ch == ';' || ch == '&';
}

static bool sa_heredoc_has_src_target(const char *line, size_t len)
{
    const char *gt = strchr(line, '>');
    size_t pos;
    char target[SA_PATH_CAP];
    size_t gt_len = 0u;
    size_t n_sfx = sizeof(SA_SOURCE_SUFFIXES) / sizeof(SA_SOURCE_SUFFIXES[0]);

    if (gt == 0 || (size_t)(gt - line) >= len) {
        return false;
    }
    pos = (size_t)(gt - line) + 1u;
    while (pos < len && (line[pos] == ' ' || line[pos] == '\t' || line[pos] == '"')) {
        pos += 1u;
    }
    while (pos < len && !sa_is_shell_delim(line[pos])) {
        if (gt_len + 1u < sizeof(target)) {
            target[gt_len++] = line[pos];
        }
        pos += 1u;
    }
    target[gt_len] = '\0';
    return SaHasAnySuffix(target, SA_SOURCE_SUFFIXES, n_sfx);
}

static size_t sa_copy_tag_ident(const char *line, size_t len, size_t *pos, char *dst, size_t cap)
{
    size_t tlen = 0u;

    while (*pos < len && SaIsIdentChar((uint8_t)line[*pos])) {
        if (tlen + 1u < cap) {
            dst[tlen++] = line[*pos];
        }
        *pos += 1u;
    }
    dst[tlen] = '\0';
    return tlen;
}

static bool SaExtractHeredocTag(const char *line, size_t len, SaHeredocTag *out)
{
    const char *redir = strstr(line, "<<");
    size_t pos;
    size_t tlen;
    char quote = '\0';

    out->strip_tabs = false;
    out->is_source = false;
    out->tag[0] = '\0';
    if (redir == 0 || (size_t)(redir - line) >= len || !sa_heredoc_has_src_target(line, len)) {
        return false;
    }
    pos = (size_t)(redir - line) + 2u;
    if (pos < len && line[pos] == '-') {
        out->strip_tabs = true;
        pos += 1u;
    }
    while (pos < len && (line[pos] == ' ' || line[pos] == '\t')) {
        pos += 1u;
    }
    if (pos < len && (line[pos] == '\'' || line[pos] == '"')) {
        quote = line[pos++];
    }
    tlen = sa_copy_tag_ident(line, len, &pos, out->tag, sizeof(out->tag));
    if (tlen == 0u || (quote != '\0' && (pos >= len || line[pos] != quote))) {
        return false;
    }
    out->is_source = true;
    return true;
}

static bool sa_match_heredoc_end_line(
    const char *raw, size_t ls, size_t le, const SaHeredocTag *hd, size_t tag_len)
{
    size_t p = ls;

    while (hd->strip_tabs && p < le && raw[p] == '\t') {
        p += 1u;
    }
    if (le > p && raw[le - 1u] == '\r') {
        le -= 1u;
    }
    return le - p == tag_len && memcmp(raw + p, hd->tag, tag_len) == 0;
}

static bool sa_find_heredoc_end(
    const char *raw, size_t raw_len, const SaHeredocTag *hd, SaHeredocCursor *cur)
{
    size_t tag_len = strlen(hd->tag);
    size_t i = cur->pos;
    size_t cur_l = cur->line;

    while (i < raw_len) {
        size_t ls = i;
        size_t le;
        while (i < raw_len && raw[i] != '\n') {
            i += 1u;
        }
        le = i;
        if (i < raw_len && raw[i] == '\n') {
            i += 1u;
        }
        if (sa_match_heredoc_end_line(raw, ls, le, hd, tag_len)) {
            cur->body_end = ls;
            cur->pos = i;
            cur->line = cur_l + 1u;
            return true;
        }
        cur_l += 1u;
    }
    cur->pos = i;
    return false;
}

static size_t SaScanShell(const char *rel, const char *raw, size_t raw_len)
{
    size_t i = 0u;
    size_t line_no = 1u;
    size_t fails = 0u;

    while (i < raw_len) {
        size_t lstart = i;
        size_t lend;
        char line_copy[SA_PATH_CAP];
        size_t clen;
        SaHeredocTag hd;

        while (i < raw_len && raw[i] != '\n') {
            i += 1u;
        }
        lend = i;
        if (i < raw_len && raw[i] == '\n') {
            i += 1u;
        }
        clen = lend - lstart;
        if (clen >= sizeof(line_copy)) {
            clen = sizeof(line_copy) - 1u;
        }
        memcpy(line_copy, raw + lstart, clen);
        line_copy[clen] = '\0';
        if (SaExtractHeredocTag(line_copy, clen, &hd) && hd.is_source) {
            size_t body_start = i;
            size_t body_line = line_no + 1u;
            SaHeredocCursor cur = {i, body_line, i};
            if (!sa_find_heredoc_end(raw, raw_len, &hd, &cur)) {
                printf("FAIL %s:%zu: unterminated heredoc %s\n", rel, line_no, hd.tag);
                return fails + 1u;
            }
            i = cur.pos;
            line_no = cur.line;
            fails += SaScanSourceBuffer(rel, raw + body_start, cur.body_end - body_start, body_line, false);
            continue;
        }
        line_no += 1u;
    }
    return fails;
}

typedef struct SaCommentsStats {
    size_t source_count;
    size_t shell_count;
    size_t make_count;
    size_t total_fails;
} SaCommentsStats;

static bool sa_skip_comments_entry(const char *rel_dir, const char *name)
{
    static const char *const SKIP_ANY[] = {
        ".", "..", ".git", ".claude", "__pycache__", ".agents", ".lane_cache"
    };
    if (SaInList(name, SKIP_ANY, sizeof(SKIP_ANY) / sizeof(SKIP_ANY[0]))) {
        return true;
    }
    if (rel_dir[0] == '\0') {
        return strcmp(name, "tests") == 0 || strcmp(name, "build") == 0;
    }
    return false;
}

static void sa_scan_comments_file(
    const char *base, const char *rel, const char *full, SaCommentsStats *st)
{
    size_t n_sfx = sizeof(SA_SOURCE_SUFFIXES) / sizeof(SA_SOURCE_SUFFIXES[0]);
    bool is_make = strcmp(base, "Makefile") == 0 || strcmp(base, "GNUmakefile") == 0 || SaEndsWith(rel, ".mk");
    bool is_src = SaHasAnySuffix(rel, SA_SOURCE_SUFFIXES, n_sfx);
    bool is_sh_ext = SaEndsWith(rel, ".sh") || SaEndsWith(rel, ".bash");
    bool has_dot = strchr(base, '.') != 0;
    SaBuf buf;

    if (!is_make && !is_src && !is_sh_ext && has_dot) {
        return;
    }
    if (!SaReadFile(full, &buf)) {
        return;
    }
    if (is_make) {
        st->make_count += 1u;
        st->total_fails += SaScanMakefile(rel, buf.data, buf.len);
    } else if (is_src) {
        st->source_count += 1u;
        st->total_fails += SaScanSourceBuffer(rel, buf.data, buf.len, 1u, true);
    } else if (is_sh_ext || (!has_dot && SaIsShellShebang(buf.data, buf.len))) {
        st->shell_count += 1u;
        st->total_fails += SaScanShell(rel, buf.data, buf.len);
    }
}

static void SaWalkComments(const char *root, const char *rel_dir, SaCommentsStats *stats)
{
    char full_dir[SA_PATH_CAP];
    DIR *dir;

    if (!SaJoinPath(full_dir, sizeof(full_dir), root, rel_dir, &stats->total_fails)) {
        return;
    }
    dir = opendir(full_dir);
    if (dir == 0) {
        return;
    }
    for (;;) {
        struct dirent *ent = readdir(dir);
        char rel[SA_PATH_CAP];
        char full[SA_PATH_CAP * 2u];
        struct stat st;
        if (ent == 0) {
            break;
        }
        if (sa_skip_comments_entry(rel_dir, ent->d_name)) {
            continue;
        }
        if (!SaJoinPath(rel, sizeof(rel), rel_dir, ent->d_name, &stats->total_fails) ||
            !SaJoinPath(full, sizeof(full), root, rel, &stats->total_fails)) {
            continue;
        }
        if (lstat(full, &st) != 0) {
            continue;
        }
        if (S_ISDIR(st.st_mode)) {
            SaWalkComments(root, rel, stats);
        } else if (S_ISREG(st.st_mode)) {
            sa_scan_comments_file(ent->d_name, rel, full, stats);
        }
    }
    (void)closedir(dir);
}

static int32_t SaCmdComments(const char *root)
{
    SaCommentsStats stats = {0u, 0u, 0u, 0u};

    SaWalkComments(root, "", &stats);
    printf("source files checked %zu, shell files checked %zu, makefiles checked %zu\n",
        stats.source_count, stats.shell_count, stats.make_count);
    if (stats.total_fails > 0u) {
        printf("FAIL (%zu)\n", stats.total_fails);
        return 1;
    }
    printf("PASS no comments in C, C++, CUDA, shell or make sources outside tests\n");
    return 0;
}

#endif
