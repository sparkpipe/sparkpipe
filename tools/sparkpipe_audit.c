#define _POSIX_C_SOURCE 200809L

#include "sparkpipe_audit_base.h"
#include "sparkpipe_audit_comments.h"
#include "sparkpipe_audit_modes.h"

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

static SaNormLine g_sa_body_tmp[SA_MAX_BODY_LINES];
static SaFunc g_sa_funcs[SA_MAX_FUNCS];
static SaWinBucket g_sa_wtab[SA_WTAB_CAP];
static SaPairBucket g_sa_ptab[SA_PTAB_CAP];
static SaDupHit g_sa_hits[SA_MAX_HITS];

typedef struct SaNormBuf {
    const char *src;
    size_t len;
    size_t pos;
    char norm[2048];
    size_t nlen;
} SaNormBuf;

static void sa_norm_push_char(SaNormBuf *nb, char ch)
{
    if (nb->nlen + 1u < sizeof(nb->norm)) {
        nb->norm[nb->nlen++] = ch;
    }
}

static void sa_norm_ident(SaNormBuf *nb)
{
    size_t start = nb->pos;
    char word[SA_IDENT_CAP];
    size_t wlen;
    size_t n_kw = sizeof(SA_C_KEYWORDS) / sizeof(SA_C_KEYWORDS[0]);

    while (nb->pos < nb->len && SaIsIdentChar((uint8_t)nb->src[nb->pos])) {
        nb->pos += 1u;
    }
    wlen = nb->pos - start;
    if (wlen < sizeof(word)) {
        memcpy(word, nb->src + start, wlen);
        word[wlen] = '\0';
        if (SaInList(word, SA_C_KEYWORDS, n_kw)) {
            if (nb->nlen + wlen < sizeof(nb->norm)) {
                memcpy(nb->norm + nb->nlen, word, wlen);
                nb->nlen += wlen;
            }
            return;
        }
    }
    sa_norm_push_char(nb, 'I');
}

static void sa_norm_quoted(SaNormBuf *nb)
{
    char q = nb->src[nb->pos++];

    while (nb->pos < nb->len && nb->src[nb->pos] != q) {
        nb->pos += (nb->src[nb->pos] == '\\' && nb->pos + 1u < nb->len) ? 2u : 1u;
    }
    if (nb->pos < nb->len) {
        nb->pos += 1u;
    }
    sa_norm_push_char(nb, 'S');
}

static void sa_norm_number(SaNormBuf *nb)
{
    while (nb->pos < nb->len && (isalnum((uint8_t)nb->src[nb->pos]) || nb->src[nb->pos] == '.')) {
        nb->pos += 1u;
    }
    sa_norm_push_char(nb, 'N');
}

static void sa_norm_token_step(SaNormBuf *nb)
{
    uint8_t c = (uint8_t)nb->src[nb->pos];

    if (nb->nlen > 0u && nb->nlen + 2u < sizeof(nb->norm)) {
        nb->norm[nb->nlen++] = ' ';
    }
    if (isalpha(c) || c == '_') {
        sa_norm_ident(nb);
    } else if (isdigit(c)) {
        sa_norm_number(nb);
    } else if (c == '"' || c == '\'') {
        sa_norm_quoted(nb);
    } else {
        sa_norm_push_char(nb, (char)c);
        nb->pos += 1u;
    }
}

static bool sa_is_informative_norm(const char *norm, size_t nlen)
{
    static const char *const TRIVIAL[] = {"{", "}", "} ;", "else", "break ;", "return ;"};

    if (nlen <= 2u) {
        return false;
    }
    return !SaInList(norm, TRIVIAL, 6u);
}

static SaNormLine SaNormalizeCodeLine(const char *s, size_t len)
{
    SaNormBuf nb;
    SaNormLine res;

    nb.src = s;
    nb.len = len;
    nb.pos = 0u;
    nb.nlen = 0u;
    while (nb.pos < nb.len) {
        if (isspace((uint8_t)nb.src[nb.pos])) {
            nb.pos += 1u;
        } else {
            sa_norm_token_step(&nb);
        }
    }
    nb.norm[nb.nlen] = '\0';
    res.hash = SaFnv1a(nb.norm, nb.nlen);
    res.informative = sa_is_informative_norm(nb.norm, nb.nlen);
    return res;
}

static bool SaExtractSigName(const char *line, size_t len, char *out, size_t cap)
{
    const char *lp = (const char *)memchr(line, '(', len);
    size_t i = lp != 0 ? (size_t)(lp - line) : len;
    size_t wend;
    size_t wlen;
    size_t n_non = sizeof(SA_NON_FUNC_NAMES) / sizeof(SA_NON_FUNC_NAMES[0]);

    while (i > 0u && !SaIsIdentChar((uint8_t)line[i - 1u])) {
        i -= 1u;
    }
    wend = i;
    while (i > 0u && SaIsIdentChar((uint8_t)line[i - 1u])) {
        i -= 1u;
    }
    wlen = wend - i;
    if (wlen == 0u || wlen >= cap || isdigit((uint8_t)line[i])) {
        return false;
    }
    memcpy(out, line + i, wlen);
    out[wlen] = '\0';
    return !SaInList(out, SA_NON_FUNC_NAMES, n_non);
}

static int32_t SaCountCharDiff(const char *s, size_t len, char open_ch, char close_ch)
{
    int32_t net = 0;
    size_t i;
    bool in_str = false;
    char q = '\0';

    for (i = 0u; i < len; ++i) {
        if (in_str) {
            if (s[i] == '\\' && i + 1u < len) {
                i += 1u;
            } else if (s[i] == q) {
                in_str = false;
            }
            continue;
        }
        if (s[i] == '"' || s[i] == '\'') {
            in_str = true;
            q = s[i];
        } else if (s[i] == open_ch) {
            net += 1;
        } else if (s[i] == close_ch) {
            net -= 1;
        }
    }
    return net;
}

#include "sparkpipe_audit_func_helpers.h"

static size_t sa_find_u64_bucket(const void *base, size_t stride, size_t cap,
    uint64_t probe_h, uint64_t key)
{
    const uint8_t *bytes = (const uint8_t *)base;
    size_t mask = cap - 1u;
    size_t idx = (size_t)(probe_h & (uint64_t)mask);
    size_t probes = 0u;

    for (;;) {
        uint64_t cur;
        memcpy(&cur, bytes + idx * stride, sizeof(cur));
        if (cur == 0u || cur == key) {
            return idx;
        }
        idx = (idx + 1u) & mask;
        if (++probes >= cap) {
            return cap;
        }
    }
}

static void *sa_grow_u32_pairs(const void *cur, uint32_t count, uint32_t *cap_io,
    uint32_t init_cap, size_t elem_sz)
{
    uint32_t nc = *cap_io == 0u ? init_cap : (*cap_io * 2u);
    void *grown = sa_bump((size_t)nc * elem_sz, sizeof(uint32_t));
    if (grown == 0) {
        return 0;
    }
    if (count > 0u) {
        memcpy(grown, cur, (size_t)count * elem_sz);
    }
    *cap_io = nc;
    return grown;
}

static void SaWinTableInsert(SaWinBucket *table, size_t cap, uint64_t h, uint32_t fn_idx, uint32_t off)
{
    size_t slot = sa_find_u64_bucket(table, sizeof(*table), cap, h, h);
    SaWinBucket *b;
    if (slot >= cap) {
        return;
    }
    b = &table[slot];
    b->hash = h;
    if (b->count > SA_DUP_MAX_OCC) {
        return;
    }
    if (b->count == b->cap) {
        SaWinOcc *grown = (SaWinOcc *)sa_grow_u32_pairs(b->occ, b->count, &b->cap, 4u, sizeof(*grown));
        if (grown == 0) {
            return;
        }
        b->occ = grown;
    }
    b->occ[b->count++] = (SaWinOcc){fn_idx, off};
}

static void SaPairTableInsert(SaPairBucket *table, size_t cap, uint64_t key, uint32_t a_off, uint32_t b_off)
{
    uint64_t probe_h = SaFnv1a(&key, sizeof(uint64_t));
    size_t slot = sa_find_u64_bucket(table, sizeof(*table), cap, probe_h, key);
    SaPairBucket *b;
    if (slot >= cap) {
        return;
    }
    b = &table[slot];
    b->key = key;
    if (b->count == b->cap) {
        SaSeed *grown = (SaSeed *)sa_grow_u32_pairs(b->seeds, b->count, &b->cap, 8u, sizeof(*grown));
        if (grown == 0) {
            return;
        }
        b->seeds = grown;
    }
    b->seeds[b->count++] = (SaSeed){a_off, b_off};
}

#include "sparkpipe_audit_dup_helpers.h"

static void SaExtractFuncsFromFile(const char *rel, const char *full, SaDupCtx *ctx)
{
    SaBuf buf;
    SaExtractState st;
    char *stripped;
    size_t pos = 0u;

    if (!SaReadFile(full, &buf)) {
        return;
    }
    stripped = sa_bind_strip_buf(&buf, &pos);
    if (stripped == 0) {
        return;
    }
    memset(&st, 0, sizeof(st));
    st.rel = rel;
    st.funcs = ctx->funcs;
    st.fn_count = &ctx->fn_count;
    st.fn_cap = ctx->fn_cap;
    st.stripped = stripped;
    st.pos = pos;
    st.body = g_sa_body_tmp;
    st.body_cap = SA_MAX_BODY_LINES;
    sa_scan_lines(&st);
}

static bool sa_skip_dup_entry(const char *name)
{
    static const char *const SKIP[] = {".", "..", "vendor", "tests", "build"};
    return SaInList(name, SKIP, 5u);
}

static void SaWalkDup(const char *root, const char *rel_dir, SaDupCtx *ctx);

static void sa_visit_dup_ent(const char *root, const char *rel_dir, const char *name, SaDupCtx *ctx)
{
    char child_rel[SA_PATH_CAP];
    char child_full[SA_PATH_CAP * 2u];
    struct stat st;
    size_t n_sfx = sizeof(SA_DUP_SUFFIXES) / sizeof(SA_DUP_SUFFIXES[0]);

    if (sa_skip_dup_entry(name)) {
        return;
    }
    if (!SaJoinPath(child_rel, sizeof(child_rel), rel_dir, name, &ctx->fails) ||
        !SaJoinPath(child_full, sizeof(child_full), root, child_rel, &ctx->fails)) {
        return;
    }
    if (lstat(child_full, &st) != 0) {
        return;
    }
    if (S_ISDIR(st.st_mode)) {
        SaWalkDup(root, child_rel, ctx);
    } else if (S_ISREG(st.st_mode) && SaHasAnySuffix(name, SA_DUP_SUFFIXES, n_sfx)) {
        ctx->files += 1u;
        SaExtractFuncsFromFile(child_rel, child_full, ctx);
    }
}

static void SaWalkDup(const char *root, const char *rel_dir, SaDupCtx *ctx)
{
    char full_dir[SA_PATH_CAP];
    DIR *dir;

    if (!SaJoinPath(full_dir, sizeof(full_dir), root, rel_dir, &ctx->fails)) {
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
        sa_visit_dup_ent(root, rel_dir, ent->d_name, ctx);
    }
    (void)closedir(dir);
}

static int32_t SaCmdDup(const char *root, uint32_t min_lines, bool json_mode)
{
    SaDupCtx ctx;
    size_t root_count = sizeof(SA_DUP_ROOTS) / sizeof(SA_DUP_ROOTS[0]);
    size_t idx;

    g_sa_arena_pos = 0u;
    memset(g_sa_wtab, 0, sizeof(g_sa_wtab));
    memset(g_sa_ptab, 0, sizeof(g_sa_ptab));
    memset(&ctx, 0, sizeof(ctx));
    ctx.funcs = g_sa_funcs;
    ctx.fn_cap = SA_MAX_FUNCS;
    ctx.wtab = g_sa_wtab;
    ctx.wcap = SA_WTAB_CAP;
    ctx.ptab = g_sa_ptab;
    ctx.pcap = SA_PTAB_CAP;
    ctx.hits = g_sa_hits;
    ctx.hit_cap = SA_MAX_HITS;
    for (idx = 0u; idx < root_count; ++idx) {
        SaWalkDup(root, SA_DUP_ROOTS[idx], &ctx);
    }
    for (idx = 0u; idx < ctx.fn_count; ++idx) {
        sa_dup_win_fn(&ctx, (uint32_t)idx);
    }
    for (idx = 0u; idx < ctx.wcap; ++idx) {
        sa_dup_pair_bucket(&ctx, &ctx.wtab[idx]);
    }
    for (idx = 0u; idx < ctx.pcap; ++idx) {
        sa_dup_scan_seeds(&ctx, &ctx.ptab[idx], min_lines);
    }
    if (ctx.hit_count > 1u) {
        sa_sort_hits(ctx.hits, ctx.hit_count);
    }
    if (json_mode) {
        sa_dup_print_json(&ctx, min_lines);
    } else {
        sa_dup_print_md(&ctx, min_lines);
    }
    return ctx.fails > 0u ? 1 : 0;
}

static uint32_t sa_parse_min_lines(const char *arg, uint32_t fallback)
{
    char *end = 0;
    uint64_t v;

    errno = 0;
    v = (uint64_t)strtoull(arg, &end, 10);
    if (end == arg || *end != '\0' || errno != 0 || v < 8u) {
        return fallback;
    }
    return v > (uint64_t)UINT32_MAX ? UINT32_MAX : (uint32_t)v;
}

static int32_t sa_dispatch_cmd(const char *cmd, const char *root, uint32_t min_lines, bool json_mode)
{
    if (strcmp(cmd, "comments") == 0) {
        return SaCmdComments(root);
    }
    if (strcmp(cmd, "defaults") == 0) {
        return SaCmdDefaults(root);
    }
    if (strcmp(cmd, "size") == 0) {
        return SaCmdSize(root);
    }
    if (strcmp(cmd, "dup") == 0) {
        return SaCmdDup(root, min_lines, json_mode);
    }
    if (strcmp(cmd, "purity") == 0) {
        return SaCmdPurity(root);
    }
    if (strcmp(cmd, "all") == 0) {
        int32_t rc = SaCmdComments(root) | SaCmdDefaults(root) | SaCmdPurity(root) | SaCmdSize(root);
        return rc != 0 ? 1 : 0;
    }
    fprintf(stderr, "sparkpipe_audit: unknown subcommand '%s'\n", cmd);
    return 2;
}

int main(int argc, char **argv)
{
    const char *root = ".";
    uint32_t min_lines = SA_DUP_DEFAULT_MIN;
    bool json_mode = false;
    int32_t i;

    if (argc < 2) {
        fprintf(stderr,
            "usage: sparkpipe_audit <comments|defaults|size|dup|purity|all> [root] [--min-lines N] [--json]\n");
        return 2;
    }
    for (i = 2; i < (int32_t)argc; ++i) {
        if (strcmp(argv[i], "--json") == 0) {
            json_mode = true;
        } else if (strcmp(argv[i], "--min-lines") == 0 && i + 1 < (int32_t)argc) {
            i += 1;
            min_lines = sa_parse_min_lines(argv[i], min_lines);
        } else {
            root = argv[i];
        }
    }
    return sa_dispatch_cmd(argv[1], root, min_lines, json_mode);
}
