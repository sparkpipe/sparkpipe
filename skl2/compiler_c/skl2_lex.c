#include "skl2_common.h"
enum { SKL2_INIT_BUF_CAP = 256u, SKL2_INIT_VEC_CAP = 16u, SKL2_INIT_MAP_CAP = 32u, SKL2_SNIPPET_LEN = 24u };
#define SKL2_PTR_TOMB ((void *)(uintptr_t)1u)
static _Thread_local Skl2Arena *g_skl2_arena = NULL;
static void *xcheck(void *p) { if (p == NULL) { fprintf(stderr, "skl2c: out of memory\n"); exit(1); } return p; }
static size_t ptr_hash(const void *p) { uint64_t x = ((uint64_t)(uintptr_t)p ^ ((uint64_t)(uintptr_t)p >> 30u)) * 0xbf58476d1ce4e5b9ull; return (size_t)((x ^ (x >> 27u)) * 0x94d049bb133111ebull); }
static void arena_reg_ptr(Skl2Arena *a, void *p) {
    if (a == NULL || p == NULL) return;
    if (a->pcap == 0u || (a->pfill + 1u) * 10u >= a->pcap * 6u) {
        size_t ncap = a->pcap == 0u ? 64u : ((a->plen + 1u) * 10u >= a->pcap * 5u ? a->pcap + a->pcap : a->pcap);
        void **np = (void **)xcheck(calloc(ncap, sizeof(void *))); size_t mask = ncap - 1u;
        for (size_t i = 0u; i < a->pcap; ++i) if (a->ptrs[i] != NULL && a->ptrs[i] != SKL2_PTR_TOMB) {
            size_t idx = ptr_hash(a->ptrs[i]) & mask; while (np[idx] != NULL) idx = (idx + 1u) & mask;
            np[idx] = a->ptrs[i]; }
        free(a->ptrs); a->ptrs = np; a->pcap = ncap; a->pfill = a->plen; }
    size_t mask = a->pcap - 1u, idx = ptr_hash(p) & mask, tomb = a->pcap;
    while (a->ptrs[idx] != NULL) {
        if (a->ptrs[idx] == p) return;
        if (a->ptrs[idx] == SKL2_PTR_TOMB && tomb == a->pcap) tomb = idx;
        idx = (idx + 1u) & mask; }
    size_t slot = tomb < a->pcap ? tomb : idx;
    if (a->ptrs[slot] == NULL) a->pfill++;
    a->ptrs[slot] = p; a->plen++; }
static void arena_unreg_ptr(Skl2Arena *a, void *p) {
    for (Skl2Arena *cur = a; cur != NULL && p != NULL; cur = cur->prev) {
        if (cur->pcap == 0u) continue;
        size_t mask = cur->pcap - 1u, idx = ptr_hash(p) & mask;
        while (cur->ptrs[idx] != NULL) {
            if (cur->ptrs[idx] == p) { cur->ptrs[idx] = SKL2_PTR_TOMB; cur->plen--; return; }
            idx = (idx + 1u) & mask; } } }
void *skl2_xmalloc(size_t sz) { void *q = xcheck(malloc(sz > 0u ? sz : 1u)); arena_reg_ptr(g_skl2_arena, q); return q; }
void *skl2_xcalloc(size_t cnt, size_t sz) { void *q = xcheck(calloc(cnt > 0u ? cnt : 1u, sz > 0u ? sz : 1u)); arena_reg_ptr(g_skl2_arena, q); return q; }
void *skl2_xrealloc(void *p, size_t sz) { if (p != NULL) arena_unreg_ptr(g_skl2_arena, p); void *q = xcheck(realloc(p, sz > 0u ? sz : 1u)); arena_reg_ptr(g_skl2_arena, q); return q; }
void skl2_xfree(void *p) { if (p != NULL) { arena_unreg_ptr(g_skl2_arena, p); free(p); } }
char *skl2_read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb"); if (f == NULL) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f); if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    size_t n = (size_t)sz; char *buf = (char *)skl2_xmalloc(n + 1u);
    if (n > 0u && fread(buf, 1u, n, f) != n) { skl2_xfree(buf); fclose(f); return NULL; }
    buf[n] = '\0'; fclose(f); if (out_len != NULL) *out_len = n; return buf; }
void skl2_stmt_list_push(Skl2StmtList *list, Skl2Stmt *st) {
    if (list->len >= list->cap) { size_t ncap = list->cap > 0u ? list->cap + list->cap : 8u; list->items = (Skl2Stmt **)skl2_xrealloc(list->items, ncap * sizeof(Skl2Stmt *)); list->cap = ncap; }
    list->items[list->len++] = st; }
int skl2_str_in_list(const char *s, const char *const *list, size_t n) { for (size_t i = 0u; i < n; ++i) if (strcmp(s, list[i]) == 0) return 1; return 0; }
int skl2_str_cmp_ptr(const void *a, const void *b) { return strcmp(*(const char *const *)a, *(const char *const *)b); }
int skl2_is_c_ident(const char *s) {
    if (s == NULL || s[0] == '\0' || (!isalpha((unsigned char)s[0]) && s[0] != '_')) return 0;
    for (size_t i = 1u; s[i] != '\0'; ++i) if (!isalnum((unsigned char)s[i]) && s[i] != '_') return 0;
    return 1; }
void skl2_split_ver_spec(Skl2Arena *a, const char *spec, const char **out_name, const char **out_ver) {
    const char *at = strchr(spec, '@'); *out_name = at != NULL ? skl2_arena_strndup(a, spec, (size_t)(at - spec)) : spec; *out_ver = at != NULL ? at + 1 : "latest"; }
void skl2_walk_expr(const Skl2Expr *e, void (*fn)(const Skl2Expr *, void *), void *ctx) {
    if (e == NULL) return;
    fn(e, ctx);
    switch (e->kind) {
    case EXPR_CALL: for (size_t i = 0u; i < e->arg_count; ++i) skl2_walk_expr(e->args[i], fn, ctx); break;
    case EXPR_TERNARY: skl2_walk_expr(e->a, fn, ctx); skl2_walk_expr(e->b, fn, ctx); skl2_walk_expr(e->c, fn, ctx); break;
    case EXPR_BIN: case EXPR_INDEX: skl2_walk_expr(e->a, fn, ctx); skl2_walk_expr(e->b, fn, ctx); break;
    case EXPR_UN: case EXPR_FIELD: skl2_walk_expr(e->a, fn, ctx); break;
    default: break; } }
void skl2_walk_stmt_exprs(const Skl2Stmt *st, int skip_plain_lhs, void (*fn)(const Skl2Expr *, void *), void *ctx) {
    if (st->kind == STMT_ASSIGN) {
        if (!skip_plain_lhs || strcmp(st->op, "=") != 0 || st->e1->kind != EXPR_IDENT) skl2_walk_expr(st->e1, fn, ctx);
        skl2_walk_expr(st->e2, fn, ctx); return; }
    if (st->e1) skl2_walk_expr(st->e1, fn, ctx);
    if (st->e2) skl2_walk_expr(st->e2, fn, ctx);
    if (st->e3) skl2_walk_expr(st->e3, fn, ctx);
    if (st->step) skl2_walk_stmt_exprs(st->step, skip_plain_lhs, fn, ctx); }
int skl2_walk_stmts(const Skl2StmtList *stmts, int (*fn)(const Skl2Stmt *, void *), void *ctx) {
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i]; if (fn(st, ctx)) return 1;
        if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) { if (skl2_walk_stmts(&st->body, fn, ctx) || skl2_walk_stmts(&st->else_body, fn, ctx)) return 1; }
        else if (skl2_stmt_has_body(st->kind) && skl2_walk_stmts(&st->body, fn, ctx)) return 1; }
    return 0; }
void skl2_arena_init(Skl2Arena *a) { memset(a, 0, sizeof(*a)); a->prev = g_skl2_arena; g_skl2_arena = a; }
void skl2_arena_free(Skl2Arena *a) {
    for (Skl2ArenaChunk *c = a->head, *nxt; c != NULL; c = nxt) { nxt = c->next; free(c); }
    for (size_t i = 0u; i < a->pcap; ++i) if (a->ptrs[i] != NULL && a->ptrs[i] != SKL2_PTR_TOMB) free(a->ptrs[i]);
    free(a->ptrs); if (g_skl2_arena == a) g_skl2_arena = a->prev; memset(a, 0, sizeof(*a)); }
void *skl2_arena_alloc(Skl2Arena *a, size_t sz) {
    size_t align = sizeof(void *), aligned = (sz + align - 1u) & ~(align - 1u); if (aligned == 0u) aligned = align;
    if (a->head == NULL || a->head->cap - a->head->used < aligned) {
        size_t cap = aligned > SKL2_ARENA_BLOCK_CAP ? aligned : SKL2_ARENA_BLOCK_CAP;
        Skl2ArenaChunk *c = (Skl2ArenaChunk *)xcheck(malloc(sizeof(Skl2ArenaChunk) + cap));
        c->next = a->head; c->used = 0u; c->cap = cap; a->head = c; }
    void *ptr = a->head->data + a->head->used; a->head->used += aligned; memset(ptr, 0, aligned); return ptr; }
char *skl2_arena_strndup(Skl2Arena *a, const char *s, size_t n) { char *dst = (char *)skl2_arena_alloc(a, n + 1u); if (n > 0u) memcpy(dst, s, n); dst[n] = '\0'; return dst; }
char *skl2_arena_strdup(Skl2Arena *a, const char *s) { return s != NULL ? skl2_arena_strndup(a, s, strlen(s)) : NULL; }
char *skl2_arena_sprintf(Skl2Arena *a, const char *fmt, ...) {
    if (fmt == NULL) { return ""; }
    va_list ap, ap2; va_start(ap, fmt); va_copy(ap2, ap); int n = vsnprintf(NULL, 0u, fmt, ap); va_end(ap);
    if (n < 0) { va_end(ap2); return skl2_arena_strdup(a, ""); }
    char *out = (char *)skl2_arena_alloc(a, (size_t)n + 1u); vsnprintf(out, (size_t)n + 1u, fmt, ap2); va_end(ap2); return out; }
void skl2_buf_init(Skl2Buf *b) { memset(b, 0, sizeof(*b)); }
void skl2_buf_free(Skl2Buf *b) { skl2_xfree(b->data); memset(b, 0, sizeof(*b)); }
void skl2_buf_reserve(Skl2Buf *b, size_t extra) {
    size_t need = b->len + extra + 1u; if (need <= b->cap) return;
    size_t ncap = b->cap > 0u ? b->cap : SKL2_INIT_BUF_CAP; while (ncap < need) ncap += ncap;
    b->data = (uint8_t *)skl2_xrealloc(b->data, ncap); b->cap = ncap; }
void skl2_buf_push(Skl2Buf *b, const void *data, size_t n) { if (n == 0u) return; skl2_buf_reserve(b, n); memcpy(b->data + b->len, data, n); b->len += n; b->data[b->len] = '\0'; }
void skl2_buf_push_u8(Skl2Buf *b, uint8_t v) { skl2_buf_reserve(b, 1u); b->data[b->len++] = v; b->data[b->len] = '\0'; }
static void buf_push_le(Skl2Buf *b, uint64_t v, size_t n) { uint8_t tmp[8]; for (size_t i = 0u; i < n; ++i) tmp[i] = (uint8_t)((v >> (i * 8u)) & 0xffu); skl2_buf_push(b, tmp, n); }
void skl2_buf_push_u16(Skl2Buf *b, uint16_t v) { buf_push_le(b, v, 2u); }
void skl2_buf_push_u32(Skl2Buf *b, uint32_t v) { buf_push_le(b, v, 4u); }
void skl2_buf_push_u64(Skl2Buf *b, uint64_t v) { buf_push_le(b, v, 8u); }
void skl2_buf_push_zeros(Skl2Buf *b, size_t n) { if (n == 0u) return; skl2_buf_reserve(b, n); memset(b->data + b->len, 0, n); b->len += n; b->data[b->len] = '\0'; }
void skl2_buf_puts(Skl2Buf *b, const char *s) { if (s != NULL) skl2_buf_push(b, s, strlen(s)); }
void skl2_buf_printf(Skl2Buf *b, const char *fmt, ...) {
    va_list ap, ap2; va_start(ap, fmt); va_copy(ap2, ap); int n = vsnprintf(NULL, 0u, fmt, ap); va_end(ap);
    if (n <= 0) { va_end(ap2); return; }
    skl2_buf_reserve(b, (size_t)n); vsnprintf((char *)(b->data + b->len), (size_t)n + 1u, fmt, ap2); va_end(ap2); b->len += (size_t)n; }
void skl2_vec_init(Skl2Vec *v) { memset(v, 0, sizeof(*v)); }
void skl2_vec_free(Skl2Vec *v) { skl2_xfree(v->items); memset(v, 0, sizeof(*v)); }
void skl2_vec_push(Skl2Vec *v, void *item) {
    if (v->len >= v->cap) { size_t ncap = v->cap > 0u ? v->cap + v->cap : SKL2_INIT_VEC_CAP; v->items = (void **)skl2_xrealloc(v->items, ncap * sizeof(void *)); v->cap = ncap; }
    v->items[v->len++] = item; }
static uint64_t fnv1a_str(const char *s) { uint64_t h = 14695981039346656037ull; while (*s != '\0') { h ^= (uint64_t)(unsigned char)(*s++); h *= 1099511628211ull; } return h == 0u ? 1u : h; }
void skl2_map_init(Skl2Map *m) { memset(m, 0, sizeof(*m)); }
void skl2_map_free(Skl2Map *m) { skl2_xfree(m->entries); skl2_xfree(m->order); memset(m, 0, sizeof(*m)); }
static void map_rehash(Skl2Map *m, size_t ncap) {
    Skl2MapEntry *ne = (Skl2MapEntry *)skl2_xcalloc(ncap, sizeof(Skl2MapEntry)); size_t mask = ncap - 1u;
    for (size_t i = 0u; i < m->cap; ++i) if (m->entries[i].used == 1) {
        size_t idx = (size_t)(m->entries[i].hash & mask); while (ne[idx].used != 0) idx = (idx + 1u) & mask;
        ne[idx] = m->entries[i]; }
    skl2_xfree(m->entries); m->entries = ne; m->cap = ncap; m->filled = m->len; }
static Skl2MapEntry *map_find(const Skl2Map *m, const char *key) {
    if (m->cap == 0u || key == NULL) return NULL;
    uint64_t h = fnv1a_str(key); size_t mask = m->cap - 1u, idx = (size_t)(h & mask);
    while (m->entries[idx].used != 0) {
        if (m->entries[idx].used == 1 && m->entries[idx].hash == h && strcmp(m->entries[idx].key, key) == 0) return &m->entries[idx];
        idx = (idx + 1u) & mask; }
    return NULL; }
void *skl2_map_get(const Skl2Map *m, const char *key) { Skl2MapEntry *e = map_find(m, key); return e != NULL ? e->val : NULL; }
int skl2_map_has(const Skl2Map *m, const char *key) { return map_find(m, key) != NULL; }
void skl2_map_set(Skl2Map *m, const char *key, void *val) {
    if (m->cap == 0u) map_rehash(m, SKL2_INIT_MAP_CAP);
    else if ((m->filled + 1u) * 10u >= m->cap * 6u) map_rehash(m, (m->len + 1u) * 10u >= m->cap * 5u ? (m->cap + m->cap) : m->cap);
    uint64_t h = fnv1a_str(key);
    size_t mask = m->cap - 1u, idx = (size_t)(h & mask), first_tomb = m->cap;
    while (m->entries[idx].used != 0) {
        if (m->entries[idx].used == 1 && m->entries[idx].hash == h && strcmp(m->entries[idx].key, key) == 0) { m->entries[idx].val = val; return; }
        if (m->entries[idx].used == 2 && first_tomb == m->cap) first_tomb = idx;
        idx = (idx + 1u) & mask;
    }
    size_t slot = first_tomb < m->cap ? first_tomb : idx;
    if (m->entries[slot].used == 0) m->filled++;
    m->entries[slot] = (Skl2MapEntry){ key, h, val, 1 };
    if (m->len >= m->order_cap) {
        size_t noc = m->order_cap > 0u ? m->order_cap + m->order_cap : SKL2_INIT_VEC_CAP;
        m->order = (const char **)skl2_xrealloc(m->order, noc * sizeof(const char *)); m->order_cap = noc;
    }
    m->order[m->len++] = key;
}
void skl2_map_del(Skl2Map *m, const char *key) {
    Skl2MapEntry *e = map_find(m, key);
    if (e == NULL) return;
    e->used = 2; e->val = NULL;
    for (size_t i = 0u; i < m->len; ++i)
        if (strcmp(m->order[i], key) == 0) {
            if (i + 1u < m->len) memmove(&m->order[i], &m->order[i + 1u], (m->len - i - 1u) * sizeof(const char *));
            m->len--; return;
        }
}
void skl2_fail(Skl2Err *err, const char *code, const char *file, int line, const char *fmt, ...) {
    va_list ap;
    snprintf(err->code, sizeof(err->code), "%s", code != NULL ? code : "E_INTERNAL");
    snprintf(err->file, sizeof(err->file), "%s", file != NULL ? file : "<input>");
    err->line = line > 0 ? line : 1;
    va_start(ap, fmt); vsnprintf(err->msg, sizeof(err->msg), fmt, ap); va_end(ap);
    if (err->has_jmp) longjmp(err->jmp, 1);
    fprintf(stderr, "%s:%d: error[%s]: %s\n", err->file, err->line, err->code, err->msg);
    exit(1);
}
static int match_one_pat(const char *pat, char ch, const char **next_pat) {
    if (*pat == '?') { *next_pat = pat + 1; return 1; }
    if (*pat == '[') {
        const char *p = pat + 1; int neg = (*p == '!' || *p == '^'), matched = 0;
        if (neg) p++;
        const char *first = p;
        while (*p != '\0' && (p == first || *p != ']')) {
            if (p[1] == '-' && p[2] != '\0' && p[2] != ']') {
                if ((unsigned char)ch >= (unsigned char)p[0] && (unsigned char)ch <= (unsigned char)p[2]) matched = 1;
                p += 3;
            } else { if (ch == *p) matched = 1; p++; }
        }
        if (*p == ']') { *next_pat = p + 1; return neg ? !matched : matched; }
    }
    if (*pat != ch) return 0;
    *next_pat = pat + 1; return 1;
}
int skl2_fnmatch(const char *pat, const char *str) {
    const char *star_p = NULL, *star_s = NULL, *np = NULL;
    while (*str != '\0') {
        if (*pat == '*') { while (*pat == '*') pat++; star_p = pat; star_s = str; continue; }
        if (*pat != '\0' && match_one_pat(pat, *str, &np)) { pat = np; str++; continue; }
        if (star_p != NULL) { pat = star_p; str = ++star_s; continue; }
        return 0;
    }
    while (*pat == '*') pat++;
    return *pat == '\0';
}
void skl2_cid(const char *s, char *out, size_t cap) {
    size_t i = 0u;
    if (cap == 0u) return;
    while (s != NULL && s[i] != '\0' && i + 1u < cap) { unsigned char c = (unsigned char)s[i]; out[i++] = (isalnum(c) || c == '_') ? (char)c : '_'; }
    out[i] = '\0';
}
void skl2_cid_upper(const char *s, char *out, size_t cap) {
    skl2_cid(s, out, cap);
    for (size_t i = 0u; out[i] != '\0'; ++i) out[i] = (char)toupper((unsigned char)out[i]);
}
typedef struct {
    Skl2Arena *a;
    Skl2Err *err;
    const char *src;
    const char *file;
    size_t len;
    size_t pos;
    int32_t line;
    Skl2Tok *toks;
    size_t cap;
    size_t count;
} Skl2TokCtx;

static void tok_ctx_init(Skl2TokCtx *ctx, Skl2Arena *a, Skl2Err *err, const char *src, const char *file) {
    ctx->a = a;
    ctx->err = err;
    ctx->src = src;
    ctx->file = file;
    ctx->len = strlen(src);
    ctx->pos = 0u;
    ctx->line = 1;
    ctx->cap = SKL2_INIT_BUF_CAP;
    ctx->count = 0u;
    ctx->toks = (Skl2Tok *)skl2_xmalloc(ctx->cap * sizeof(Skl2Tok));
}

static void tok_ctx_fail(Skl2TokCtx *ctx, const char *code, int line, const char *msg) {
    skl2_xfree(ctx->toks);
    skl2_fail(ctx->err, code, ctx->file, line, "%s", msg);
}

static void tok_ensure_cap(Skl2TokCtx *ctx) {
    if (ctx->count + 2u >= ctx->cap) {
        ctx->cap += ctx->cap;
        ctx->toks = (Skl2Tok *)skl2_xrealloc(ctx->toks, ctx->cap * sizeof(Skl2Tok));
    }
}

static void tok_push(Skl2TokCtx *ctx, Skl2TokKind kind, const char *text, int line) {
    tok_ensure_cap(ctx);
    ctx->toks[ctx->count++] = (Skl2Tok){ kind, text, line };
}

static int32_t tok_skip_ws(Skl2TokCtx *ctx) {
    while (ctx->pos < ctx->len) {
        char c = ctx->src[ctx->pos];
        if (c == ' ' || c == '\t' || c == '\r') { ctx->pos++; continue; }
        if (c == '\n') { ctx->line++; ctx->pos++; continue; }
        return 0;
    }
    return 1;
}

static int32_t tok_skip_line_comment(Skl2TokCtx *ctx) {
    ctx->pos += 2u;
    while (ctx->pos < ctx->len && ctx->src[ctx->pos] != '\n') ctx->pos++;
    return 0;
}

static int32_t tok_skip_block_comment(Skl2TokCtx *ctx) {
    int32_t start_line = ctx->line;
    int32_t closed = 0;
    ctx->pos += 2u;
    while (ctx->pos + 1u < ctx->len) {
        if (ctx->src[ctx->pos] == '\n') ctx->line++;
        if (ctx->src[ctx->pos] == '*' && ctx->src[ctx->pos + 1u] == '/') {
            ctx->pos += 2u;
            closed = 1;
            break;
        }
        ctx->pos++;
    }
    if (!closed) {
        tok_ctx_fail(ctx, "E_SYNTAX", start_line, "unterminated block comment");
        return 1;
    }
    return 0;
}

static int32_t tok_read_string(Skl2TokCtx *ctx) {
    int32_t tok_line = ctx->line;
    size_t start = ctx->pos++;
    int32_t closed = 0;
    while (ctx->pos < ctx->len) {
        if (ctx->src[ctx->pos] == '\\' && ctx->pos + 1u < ctx->len) {
            if (ctx->src[ctx->pos + 1u] == '\n') ctx->line++;
            ctx->pos += 2u;
            continue;
        }
        if (ctx->src[ctx->pos] == '"') { ctx->pos++; closed = 1; break; }
        if (ctx->src[ctx->pos] == '\n') ctx->line++;
        ctx->pos++;
    }
    if (!closed) {
        tok_ctx_fail(ctx, "E_SYNTAX", tok_line, "unterminated string literal");
        return 1;
    }
    char *text = skl2_arena_strndup(ctx->a, ctx->src + start, ctx->pos - start);
    tok_push(ctx, TOK_STRING, text, tok_line);
    return 0;
}

static int32_t tok_read_hex(Skl2TokCtx *ctx) {
    int32_t tok_line = ctx->line;
    size_t start = ctx->pos;
    if (ctx->pos + 2u >= ctx->len || !isxdigit((unsigned char)ctx->src[ctx->pos + 2u])) {
        tok_ctx_fail(ctx, "E_SYNTAX", tok_line, "malformed hex literal");
        return 1;
    }
    ctx->pos += 2u;
    while (ctx->pos < ctx->len && isxdigit((unsigned char)ctx->src[ctx->pos])) ctx->pos++;
    if (ctx->pos < ctx->len && (ctx->src[ctx->pos] == 'u' || ctx->src[ctx->pos] == 'U')) ctx->pos++;
    if (ctx->pos < ctx->len && (isalnum((unsigned char)ctx->src[ctx->pos]) || ctx->src[ctx->pos] == '_' || ctx->src[ctx->pos] == '.')) {
        tok_ctx_fail(ctx, "E_SYNTAX", tok_line, "invalid suffix on hex literal");
        return 1;
    }
    char *text = skl2_arena_strndup(ctx->a, ctx->src + start, ctx->pos - start);
    tok_push(ctx, TOK_HEX, text, tok_line);
    return 0;
}

static int32_t tok_read_numeric(Skl2TokCtx *ctx) {
    int32_t tok_line = ctx->line;
    size_t start = ctx->pos;
    char c = ctx->src[ctx->pos];
    if (c == '0' && ctx->pos + 1u < ctx->len && (ctx->src[ctx->pos + 1u] == 'x' || ctx->src[ctx->pos + 1u] == 'X')) {
        return tok_read_hex(ctx);
    }
    while (ctx->pos < ctx->len && isdigit((unsigned char)ctx->src[ctx->pos])) ctx->pos++;
    int32_t is_float = 0;
    if (ctx->pos + 1u < ctx->len && ctx->src[ctx->pos] == '.' && isdigit((unsigned char)ctx->src[ctx->pos + 1u])) {
        is_float = 1;
        ctx->pos++;
        while (ctx->pos < ctx->len && isdigit((unsigned char)ctx->src[ctx->pos])) ctx->pos++;
    }
    if (ctx->pos < ctx->len && (ctx->src[ctx->pos] == 'e' || ctx->src[ctx->pos] == 'E')) {
        ctx->pos++;
        if (ctx->pos < ctx->len && (ctx->src[ctx->pos] == '+' || ctx->src[ctx->pos] == '-')) ctx->pos++;
        if (ctx->pos >= ctx->len || !isdigit((unsigned char)ctx->src[ctx->pos])) {
            tok_ctx_fail(ctx, "E_SYNTAX", tok_line, "malformed float exponent");
            return 1;
        }
        is_float = 1;
        while (ctx->pos < ctx->len && isdigit((unsigned char)ctx->src[ctx->pos])) ctx->pos++;
    }
    if (is_float) {
        if (ctx->pos < ctx->len && (ctx->src[ctx->pos] == 'f' || ctx->src[ctx->pos] == 'F')) ctx->pos++;
    } else {
        if (ctx->pos < ctx->len && (ctx->src[ctx->pos] == 'u' || ctx->src[ctx->pos] == 'U')) ctx->pos++;
    }
    if (ctx->pos < ctx->len && (isalnum((unsigned char)ctx->src[ctx->pos]) || ctx->src[ctx->pos] == '_' || (ctx->src[ctx->pos] == '.' && (ctx->pos + 1u >= ctx->len || ctx->src[ctx->pos + 1u] != '.')))) {
        tok_ctx_fail(ctx, "E_SYNTAX", tok_line, "invalid suffix on numeric literal");
        return 1;
    }
    char *text = skl2_arena_strndup(ctx->a, ctx->src + start, ctx->pos - start);
    tok_push(ctx, is_float ? TOK_FLOAT : TOK_INT, text, tok_line);
    return 0;
}

static int32_t tok_read_ident(Skl2TokCtx *ctx) {
    int32_t tok_line = ctx->line;
    size_t start = ctx->pos++;
    while (ctx->pos < ctx->len && (isalnum((unsigned char)ctx->src[ctx->pos]) || ctx->src[ctx->pos] == '_')) ctx->pos++;
    char *word = skl2_arena_strndup(ctx->a, ctx->src + start, ctx->pos - start);
    static const char *const kKw[] = {
        "import", "use", "const", "codec", "epilogue", "concept", "primitive", "variant", "policy", "when", "default",
        "macro", "template", "instantiate", "as", "model", "extends", "override", "fuse", "kernel", "private", "global",
        "shared", "ureg", "reg", "if", "else", "constexpr", "for", "while", "break", "pipeline", "unroll", "return", "true", "false"
    };
    static const char *const kTypes[] = { "u8", "u16", "u32", "i32", "u64", "f32", "f32x2", "f32x4", "u32x2", "u32x4", "u32x8" };
    Skl2TokKind kind;
    if (skl2_str_in_list(word, kKw, sizeof(kKw) / sizeof(kKw[0]))) {
        kind = TOK_KW;
    } else if (skl2_str_in_list(word, kTypes, sizeof(kTypes) / sizeof(kTypes[0]))) {
        kind = TOK_TYPE;
    } else {
        kind = TOK_IDENT;
    }
    tok_push(ctx, kind, word, tok_line);
    return 0;
}

static int32_t tok_try_two_char(Skl2TokCtx *ctx) {
    static const struct { const char *s; Skl2TokKind k; } kTwo[] = {
        {"..", TOK_DOTDOT}, {"=>", TOK_FATARROW}, {"->", TOK_ARROW}, {"::", TOK_COLON2}, {"<<", TOK_OP2}, {"<=", TOK_OP2},
        {">>", TOK_OP2}, {">=", TOK_OP2}, {"==", TOK_OP2}, {"!=", TOK_OP2}, {"&&", TOK_OP2}, {"&=", TOK_OP2},
        {"||", TOK_OP2}, {"|=", TOK_OP2}, {"+=", TOK_OP2}, {"-=", TOK_OP2}, {"*=", TOK_OP2}
    };
    char c = ctx->src[ctx->pos];
    for (size_t i = 0u; i < sizeof(kTwo) / sizeof(kTwo[0]); ++i) {
        if (c == kTwo[i].s[0] && ctx->src[ctx->pos + 1u] == kTwo[i].s[1]) {
            tok_push(ctx, kTwo[i].k, kTwo[i].s, ctx->line);
            ctx->pos += 2u;
            return 1;
        }
    }
    return 0;
}

static int32_t tok_try_one_char(Skl2TokCtx *ctx) {
    static const char kOp1[] = "+-*/%&|^~!<>?:=.,;()[]{}@";
    char c = ctx->src[ctx->pos];
    if (c != '\0' && strchr(kOp1, c) != NULL) {
        char *text = skl2_arena_strndup(ctx->a, ctx->src + ctx->pos, 1u);
        tok_push(ctx, TOK_OP1, text, ctx->line);
        ctx->pos++;
        return 1;
    }
    return 0;
}

static int32_t tok_unexpected(Skl2TokCtx *ctx) {
    char snip[SKL2_SNIPPET_LEN + 1u];
    size_t slen = ctx->len - ctx->pos < SKL2_SNIPPET_LEN ? ctx->len - ctx->pos : SKL2_SNIPPET_LEN;
    memcpy(snip, ctx->src + ctx->pos, slen);
    snip[slen] = '\0';
    skl2_xfree(ctx->toks);
    skl2_fail(ctx->err, "E_SYNTAX", ctx->file, ctx->line, "unexpected token: '%s'", snip);
    return 1;
}

static int32_t tok_next(Skl2TokCtx *ctx) {
    if (tok_skip_ws(ctx)) return 0;
    char c = ctx->src[ctx->pos];
    if (c == '/' && ctx->pos + 1u < ctx->len && ctx->src[ctx->pos + 1u] == '/') {
        return tok_skip_line_comment(ctx);
    }
    if (c == '/' && ctx->pos + 1u < ctx->len && ctx->src[ctx->pos + 1u] == '*') {
        return tok_skip_block_comment(ctx);
    }
    if (c == '"') return tok_read_string(ctx);
    if (isdigit((unsigned char)c)) return tok_read_numeric(ctx);
    if (isalpha((unsigned char)c) || c == '_') return tok_read_ident(ctx);
    if (ctx->pos + 1u < ctx->len && tok_try_two_char(ctx)) return 0;
    if (tok_try_one_char(ctx)) return 0;
    return tok_unexpected(ctx);
}

Skl2Tok *skl2_tokenize(Skl2Arena *a, Skl2Err *err, const char *src, const char *file, size_t *out_count) {
    Skl2TokCtx ctx;
    tok_ctx_init(&ctx, a, err, src, file);
    while (ctx.pos < ctx.len) {
        if (tok_next(&ctx)) return NULL;
    }
    tok_push(&ctx, TOK_EOF, "", ctx.line);
    Skl2Tok *out = (Skl2Tok *)skl2_arena_alloc(a, ctx.count * sizeof(Skl2Tok));
    memcpy(out, ctx.toks, ctx.count * sizeof(Skl2Tok));
    skl2_xfree(ctx.toks);
    *out_count = ctx.count;
    return out;
}
