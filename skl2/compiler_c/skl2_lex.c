#include "skl2_common.h"

enum {
    SKL2_INIT_BUF_CAP = 256u,
    SKL2_INIT_VEC_CAP = 16u,
    SKL2_INIT_MAP_CAP = 32u,
    SKL2_SNIPPET_LEN = 24u
};

static void *xcheck(void *p) {
    if (p == NULL) { fprintf(stderr, "skl2c: out of memory\n"); exit(1); }
    return p;
}

void *skl2_xmalloc(size_t sz) { return xcheck(malloc(sz > 0u ? sz : 1u)); }
void *skl2_xcalloc(size_t cnt, size_t sz) { return xcheck(calloc(cnt > 0u ? cnt : 1u, sz > 0u ? sz : 1u)); }
void *skl2_xrealloc(void *p, size_t sz) { return xcheck(realloc(p, sz > 0u ? sz : 1u)); }

char *skl2_read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    size_t n = (size_t)sz;
    char *buf = (char *)malloc(n + 1u);
    if (buf == NULL) { fclose(f); return NULL; }
    if (n > 0u && fread(buf, 1u, n, f) != n) { free(buf); fclose(f); return NULL; }
    buf[n] = '\0';
    fclose(f);
    if (out_len != NULL) *out_len = n;
    return buf;
}

void skl2_stmt_list_push(Skl2StmtList *list, Skl2Stmt *st) {
    if (list->len >= list->cap) {
        size_t ncap = list->cap > 0u ? list->cap + list->cap : 8u;
        list->items = (Skl2Stmt **)skl2_xrealloc(list->items, ncap * sizeof(Skl2Stmt *));
        list->cap = ncap;
    }
    list->items[list->len++] = st;
}

int skl2_str_in_list(const char *s, const char *const *list, size_t n) {
    for (size_t i = 0u; i < n; ++i) if (strcmp(s, list[i]) == 0) return 1;
    return 0;
}

int skl2_str_cmp_ptr(const void *a, const void *b) { return strcmp(*(const char *const *)a, *(const char *const *)b); }

int skl2_is_c_ident(const char *s) {
    if (s == NULL || s[0] == '\0' || (!isalpha((unsigned char)s[0]) && s[0] != '_')) return 0;
    for (size_t i = 1u; s[i] != '\0'; ++i) if (!isalnum((unsigned char)s[i]) && s[i] != '_') return 0;
    return 1;
}

void skl2_split_ver_spec(Skl2Arena *a, const char *spec, const char **out_name, const char **out_ver) {
    const char *at = strchr(spec, '@');
    *out_name = at != NULL ? skl2_arena_strndup(a, spec, (size_t)(at - spec)) : spec;
    *out_ver = at != NULL ? at + 1 : "latest";
}

void skl2_walk_expr(const Skl2Expr *e, void (*fn)(const Skl2Expr *, void *), void *ctx) {
    if (e == NULL) return;
    fn(e, ctx);
    switch (e->kind) {
    case EXPR_CALL: for (size_t i = 0u; i < e->arg_count; ++i) skl2_walk_expr(e->args[i], fn, ctx); break;
    case EXPR_TERNARY: skl2_walk_expr(e->a, fn, ctx); skl2_walk_expr(e->b, fn, ctx); skl2_walk_expr(e->c, fn, ctx); break;
    case EXPR_BIN: case EXPR_INDEX: skl2_walk_expr(e->a, fn, ctx); skl2_walk_expr(e->b, fn, ctx); break;
    case EXPR_UN: case EXPR_FIELD: skl2_walk_expr(e->a, fn, ctx); break;
    default: break;
    }
}

void skl2_walk_stmt_exprs(const Skl2Stmt *st, int skip_plain_lhs, void (*fn)(const Skl2Expr *, void *), void *ctx) {
    if (st->kind == STMT_ASSIGN) {
        if (!skip_plain_lhs || strcmp(st->op, "=") != 0 || st->e1->kind != EXPR_IDENT) skl2_walk_expr(st->e1, fn, ctx);
        skl2_walk_expr(st->e2, fn, ctx);
        return;
    }
    if (st->e1) skl2_walk_expr(st->e1, fn, ctx);
    if (st->e2) skl2_walk_expr(st->e2, fn, ctx);
    if (st->e3) skl2_walk_expr(st->e3, fn, ctx);
    if (st->step) skl2_walk_stmt_exprs(st->step, skip_plain_lhs, fn, ctx);
}

int skl2_walk_stmts(const Skl2StmtList *stmts, int (*fn)(const Skl2Stmt *, void *), void *ctx) {
    for (size_t i = 0u; i < stmts->len; ++i) {
        const Skl2Stmt *st = stmts->items[i];
        if (fn(st, ctx)) return 1;
        if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) {
            if (skl2_walk_stmts(&st->body, fn, ctx) || skl2_walk_stmts(&st->else_body, fn, ctx)) return 1;
        } else if (skl2_stmt_has_body(st->kind) && skl2_walk_stmts(&st->body, fn, ctx)) return 1;
    }
    return 0;
}

void skl2_arena_init(Skl2Arena *a) { a->head = NULL; }

void skl2_arena_free(Skl2Arena *a) {
    for (Skl2ArenaChunk *c = a->head, *nxt; c != NULL; c = nxt) { nxt = c->next; free(c); }
    a->head = NULL;
}

void *skl2_arena_alloc(Skl2Arena *a, size_t sz) {
    size_t align = sizeof(void *), aligned = (sz + align - 1u) & ~(align - 1u);
    if (aligned == 0u) aligned = align;
    if (a->head == NULL || a->head->cap - a->head->used < aligned) {
        size_t cap = aligned > SKL2_ARENA_BLOCK_CAP ? aligned : SKL2_ARENA_BLOCK_CAP;
        Skl2ArenaChunk *c = (Skl2ArenaChunk *)xcheck(malloc(sizeof(Skl2ArenaChunk) + cap));
        c->next = a->head; c->used = 0u; c->cap = cap;
        a->head = c;
    }
    void *ptr = a->head->data + a->head->used;
    a->head->used += aligned;
    memset(ptr, 0, aligned);
    return ptr;
}

char *skl2_arena_strndup(Skl2Arena *a, const char *s, size_t n) {
    char *dst = (char *)skl2_arena_alloc(a, n + 1u);
    if (n > 0u) memcpy(dst, s, n);
    dst[n] = '\0';
    return dst;
}

char *skl2_arena_strdup(Skl2Arena *a, const char *s) {
    return s != NULL ? skl2_arena_strndup(a, s, strlen(s)) : NULL;
}

char *skl2_arena_sprintf(Skl2Arena *a, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt); va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0u, fmt, ap);
    va_end(ap);
    if (n < 0) { va_end(ap2); return skl2_arena_strdup(a, ""); }
    char *out = (char *)skl2_arena_alloc(a, (size_t)n + 1u);
    vsnprintf(out, (size_t)n + 1u, fmt, ap2);
    va_end(ap2);
    return out;
}

void skl2_buf_init(Skl2Buf *b) { memset(b, 0, sizeof(*b)); }
void skl2_buf_free(Skl2Buf *b) { free(b->data); memset(b, 0, sizeof(*b)); }

void skl2_buf_reserve(Skl2Buf *b, size_t extra) {
    size_t need = b->len + extra + 1u;
    if (need <= b->cap) return;
    size_t ncap = b->cap > 0u ? b->cap : SKL2_INIT_BUF_CAP;
    while (ncap < need) ncap += ncap;
    b->data = (uint8_t *)xcheck(realloc(b->data, ncap));
    b->cap = ncap;
}

void skl2_buf_push(Skl2Buf *b, const void *data, size_t n) {
    if (n == 0u) return;
    skl2_buf_reserve(b, n);
    memcpy(b->data + b->len, data, n);
    b->len += n;
    b->data[b->len] = '\0';
}

void skl2_buf_push_u8(Skl2Buf *b, uint8_t v) {
    skl2_buf_reserve(b, 1u);
    b->data[b->len++] = v;
    b->data[b->len] = '\0';
}

static void buf_push_le(Skl2Buf *b, uint64_t v, size_t n) {
    uint8_t tmp[8];
    for (size_t i = 0u; i < n; ++i) tmp[i] = (uint8_t)((v >> (i * 8u)) & 0xffu);
    skl2_buf_push(b, tmp, n);
}

void skl2_buf_push_u16(Skl2Buf *b, uint16_t v) { buf_push_le(b, v, 2u); }
void skl2_buf_push_u32(Skl2Buf *b, uint32_t v) { buf_push_le(b, v, 4u); }
void skl2_buf_push_u64(Skl2Buf *b, uint64_t v) { buf_push_le(b, v, 8u); }

void skl2_buf_push_zeros(Skl2Buf *b, size_t n) {
    if (n == 0u) return;
    skl2_buf_reserve(b, n);
    memset(b->data + b->len, 0, n);
    b->len += n;
    b->data[b->len] = '\0';
}

void skl2_buf_puts(Skl2Buf *b, const char *s) { if (s != NULL) skl2_buf_push(b, s, strlen(s)); }

void skl2_buf_printf(Skl2Buf *b, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt); va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0u, fmt, ap);
    va_end(ap);
    if (n <= 0) { va_end(ap2); return; }
    skl2_buf_reserve(b, (size_t)n);
    vsnprintf((char *)(b->data + b->len), (size_t)n + 1u, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)n;
}

void skl2_vec_init(Skl2Vec *v) { memset(v, 0, sizeof(*v)); }
void skl2_vec_free(Skl2Vec *v) { free(v->items); memset(v, 0, sizeof(*v)); }

void skl2_vec_push(Skl2Vec *v, void *item) {
    if (v->len >= v->cap) {
        size_t ncap = v->cap > 0u ? v->cap + v->cap : SKL2_INIT_VEC_CAP;
        v->items = (void **)xcheck(realloc(v->items, ncap * sizeof(void *)));
        v->cap = ncap;
    }
    v->items[v->len++] = item;
}

static uint64_t fnv1a_str(const char *s) {
    uint64_t h = 14695981039346656037ull;
    while (*s != '\0') { h ^= (uint64_t)(unsigned char)(*s++); h *= 1099511628211ull; }
    return h == 0u ? 1u : h;
}

void skl2_map_init(Skl2Map *m) { memset(m, 0, sizeof(*m)); }
void skl2_map_free(Skl2Map *m) { free(m->entries); free(m->order); memset(m, 0, sizeof(*m)); }

static void map_rehash(Skl2Map *m, size_t ncap) {
    Skl2MapEntry *ne = (Skl2MapEntry *)xcheck(calloc(ncap, sizeof(Skl2MapEntry)));
    size_t mask = ncap - 1u;
    for (size_t i = 0u; i < m->cap; ++i) {
        if (m->entries[i].used == 1) {
            size_t idx = (size_t)(m->entries[i].hash & mask);
            while (ne[idx].used != 0) idx = (idx + 1u) & mask;
            ne[idx] = m->entries[i];
        }
    }
    free(m->entries);
    m->entries = ne; m->cap = ncap; m->filled = m->len;
}

static Skl2MapEntry *map_find(const Skl2Map *m, const char *key) {
    if (m->cap == 0u || key == NULL) return NULL;
    uint64_t h = fnv1a_str(key);
    size_t mask = m->cap - 1u, idx = (size_t)(h & mask);
    while (m->entries[idx].used != 0) {
        if (m->entries[idx].used == 1 && m->entries[idx].hash == h && strcmp(m->entries[idx].key, key) == 0)
            return &m->entries[idx];
        idx = (idx + 1u) & mask;
    }
    return NULL;
}

void *skl2_map_get(const Skl2Map *m, const char *key) {
    Skl2MapEntry *e = map_find(m, key);
    return e != NULL ? e->val : NULL;
}

int skl2_map_has(const Skl2Map *m, const char *key) { return map_find(m, key) != NULL; }

void skl2_map_set(Skl2Map *m, const char *key, void *val) {
    if (m->cap == 0u) map_rehash(m, SKL2_INIT_MAP_CAP);
    else if ((m->filled + 1u) * 10u >= m->cap * 6u)
        map_rehash(m, (m->len + 1u) * 10u >= m->cap * 5u ? (m->cap + m->cap) : m->cap);
    uint64_t h = fnv1a_str(key);
    size_t mask = m->cap - 1u, idx = (size_t)(h & mask), first_tomb = m->cap;
    while (m->entries[idx].used != 0) {
        if (m->entries[idx].used == 1 && m->entries[idx].hash == h && strcmp(m->entries[idx].key, key) == 0) {
            m->entries[idx].val = val;
            return;
        }
        if (m->entries[idx].used == 2 && first_tomb == m->cap) first_tomb = idx;
        idx = (idx + 1u) & mask;
    }
    size_t slot = first_tomb < m->cap ? first_tomb : idx;
    if (m->entries[slot].used == 0) m->filled++;
    m->entries[slot] = (Skl2MapEntry){ key, h, val, 1 };
    if (m->len >= m->order_cap) {
        size_t noc = m->order_cap > 0u ? m->order_cap + m->order_cap : SKL2_INIT_VEC_CAP;
        m->order = (const char **)xcheck(realloc(m->order, noc * sizeof(const char *)));
        m->order_cap = noc;
    }
    m->order[m->len++] = key;
}

void skl2_map_del(Skl2Map *m, const char *key) {
    Skl2MapEntry *e = map_find(m, key);
    if (e == NULL) return;
    e->used = 2; e->val = NULL;
    for (size_t i = 0u; i < m->len; ++i) {
        if (strcmp(m->order[i], key) == 0) {
            if (i + 1u < m->len) memmove(&m->order[i], &m->order[i + 1u], (m->len - i - 1u) * sizeof(const char *));
            m->len--;
            return;
        }
    }
}

void skl2_fail(Skl2Err *err, const char *code, const char *file, int line, const char *fmt, ...) {
    va_list ap;
    snprintf(err->code, sizeof(err->code), "%s", code != NULL ? code : "E_INTERNAL");
    snprintf(err->file, sizeof(err->file), "%s", file != NULL ? file : "<input>");
    err->line = line > 0 ? line : 1;
    va_start(ap, fmt);
    vsnprintf(err->msg, sizeof(err->msg), fmt, ap);
    va_end(ap);
    if (err->has_jmp) longjmp(err->jmp, 1);
    fprintf(stderr, "%s:%d: error[%s]: %s\n", err->file, err->line, err->code, err->msg);
    exit(1);
}

int skl2_fnmatch(const char *pat, const char *str) {
    while (*pat != '\0') {
        if (*pat == '*') {
            while (*pat == '*') pat++;
            if (*pat == '\0') return 1;
            for (; *str != '\0'; ++str) if (skl2_fnmatch(pat, str)) return 1;
            return 0;
        }
        if (*str == '\0') return 0;
        if (*pat == '?') { pat++; str++; continue; }
        if (*pat == '[') {
            const char *p = pat + 1;
            int neg = (*p == '!' || *p == '^'), matched = 0;
            if (neg) p++;
            while (*p != '\0' && *p != ']') {
                if (p[1] == '-' && p[2] != '\0' && p[2] != ']') {
                    if ((unsigned char)*str >= (unsigned char)p[0] && (unsigned char)*str <= (unsigned char)p[2]) matched = 1;
                    p += 3;
                } else {
                    if (*str == *p) matched = 1;
                    p++;
                }
            }
            if (*p == ']') {
                if (neg) matched = !matched;
                if (!matched) return 0;
                pat = p + 1; str++;
                continue;
            }
        }
        if (*pat != *str) return 0;
        pat++; str++;
    }
    return *str == '\0';
}

void skl2_cid(const char *s, char *out, size_t cap) {
    size_t i = 0u;
    if (cap == 0u) return;
    while (s != NULL && s[i] != '\0' && i + 1u < cap) {
        unsigned char c = (unsigned char)s[i];
        out[i++] = (isalnum(c) || c == '_') ? (char)c : '_';
    }
    out[i] = '\0';
}

void skl2_cid_upper(const char *s, char *out, size_t cap) {
    skl2_cid(s, out, cap);
    for (size_t i = 0u; out[i] != '\0'; ++i) out[i] = (char)toupper((unsigned char)out[i]);
}

Skl2Tok *skl2_tokenize(Skl2Arena *a, Skl2Err *err, const char *src, const char *file, size_t *out_count) {
    static const char *const kKw[] = {
        "import", "use", "const", "codec", "epilogue", "concept", "primitive",
        "variant", "policy", "when", "default", "macro", "template",
        "instantiate", "as", "model", "extends", "override", "fuse", "kernel",
        "private", "global", "shared", "ureg", "reg", "if", "else", "constexpr",
        "for", "while", "break", "pipeline", "unroll", "return", "true", "false"
    };
    static const char *const kTypes[] = {
        "u8", "u16", "u32", "i32", "u64", "f32", "f32x2", "f32x4", "u32x2", "u32x4", "u32x8"
    };
    static const struct { const char *s; Skl2TokKind k; } kTwo[] = {
        {"..", TOK_DOTDOT}, {"=>", TOK_FATARROW}, {"->", TOK_ARROW}, {"::", TOK_COLON2},
        {"<<", TOK_OP2}, {"<=", TOK_OP2}, {">>", TOK_OP2}, {">=", TOK_OP2},
        {"==", TOK_OP2}, {"!=", TOK_OP2}, {"&&", TOK_OP2}, {"&=", TOK_OP2},
        {"||", TOK_OP2}, {"|=", TOK_OP2}, {"+=", TOK_OP2}, {"-=", TOK_OP2}, {"*=", TOK_OP2}
    };
    static const char kOp1[] = "+-*/%&|^~!<>?:=.,;()[]{}@";

    size_t cap = SKL2_INIT_BUF_CAP, count = 0u, pos = 0u, len = strlen(src);
    Skl2Tok *toks = (Skl2Tok *)xcheck(malloc(cap * sizeof(Skl2Tok)));
    int line = 1;
    while (pos < len) {
        char c = src[pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') { if (c == '\n') line++; pos++; continue; }
        if (c == '/' && pos + 1u < len && src[pos + 1u] == '/') {
            pos += 2u;
            while (pos < len && src[pos] != '\n') pos++;
            continue;
        }
        if (c == '/' && pos + 1u < len && src[pos + 1u] == '*') {
            int start_line = line, closed = 0;
            pos += 2u;
            while (pos + 1u < len) {
                if (src[pos] == '\n') line++;
                if (src[pos] == '*' && src[pos + 1u] == '/') { pos += 2u; closed = 1; break; }
                pos++;
            }
            if (!closed) { free(toks); skl2_fail(err, "E_SYNTAX", file, start_line, "unterminated block comment"); }
            continue;
        }
        if (count + 2u >= cap) {
            cap += cap;
            Skl2Tok *nt = (Skl2Tok *)realloc(toks, cap * sizeof(Skl2Tok));
            if (nt == NULL) { free(toks); fprintf(stderr, "skl2c: out of memory\n"); exit(1); }
            toks = nt;
        }
        int tok_line = line;
        if (c == '"') {
            size_t start = pos++;
            int closed = 0;
            while (pos < len) {
                if (src[pos] == '\\' && pos + 1u < len) { if (src[pos + 1u] == '\n') line++; pos += 2u; continue; }
                if (src[pos] == '"') { pos++; closed = 1; break; }
                if (src[pos] == '\n') line++;
                pos++;
            }
            if (!closed) { free(toks); skl2_fail(err, "E_SYNTAX", file, tok_line, "unterminated string literal"); }
            toks[count++] = (Skl2Tok){ TOK_STRING, skl2_arena_strndup(a, src + start, pos - start), tok_line };
            continue;
        }
        if (isdigit((unsigned char)c)) {
            size_t start = pos;
            if (c == '0' && pos + 1u < len && (src[pos + 1u] == 'x' || src[pos + 1u] == 'X')) {
                if (pos + 2u >= len || !isxdigit((unsigned char)src[pos + 2u])) {
                    free(toks); skl2_fail(err, "E_SYNTAX", file, tok_line, "malformed hex literal");
                }
                pos += 2u;
                while (pos < len && isxdigit((unsigned char)src[pos])) pos++;
                if (pos < len && (src[pos] == 'u' || src[pos] == 'U')) pos++;
                if (pos < len && (isalnum((unsigned char)src[pos]) || src[pos] == '_' || src[pos] == '.')) {
                    free(toks); skl2_fail(err, "E_SYNTAX", file, tok_line, "invalid suffix on hex literal");
                }
                toks[count++] = (Skl2Tok){ TOK_HEX, skl2_arena_strndup(a, src + start, pos - start), tok_line };
                continue;
            }
            while (pos < len && isdigit((unsigned char)src[pos])) pos++;
            int is_float = 0;
            if (pos + 1u < len && src[pos] == '.' && isdigit((unsigned char)src[pos + 1u])) {
                is_float = 1; pos++;
                while (pos < len && isdigit((unsigned char)src[pos])) pos++;
            }
            if (pos < len && (src[pos] == 'e' || src[pos] == 'E')) {
                pos++;
                if (pos < len && (src[pos] == '+' || src[pos] == '-')) pos++;
                if (pos >= len || !isdigit((unsigned char)src[pos])) {
                    free(toks); skl2_fail(err, "E_SYNTAX", file, tok_line, "malformed float exponent");
                }
                is_float = 1;
                while (pos < len && isdigit((unsigned char)src[pos])) pos++;
            }
            if (is_float) { if (pos < len && (src[pos] == 'f' || src[pos] == 'F')) pos++; }
            else if (pos < len && (src[pos] == 'u' || src[pos] == 'U')) pos++;
            if (pos < len && (isalnum((unsigned char)src[pos]) || src[pos] == '_' || (src[pos] == '.' && (pos + 1u >= len || src[pos + 1u] != '.')))) {
                free(toks); skl2_fail(err, "E_SYNTAX", file, tok_line, "invalid suffix on numeric literal");
            }
            toks[count++] = (Skl2Tok){ is_float ? TOK_FLOAT : TOK_INT, skl2_arena_strndup(a, src + start, pos - start), tok_line };
            continue;
        }
        if (isalpha((unsigned char)c) || c == '_') {
            size_t start = pos++;
            while (pos < len && (isalnum((unsigned char)src[pos]) || src[pos] == '_')) pos++;
            char *word = skl2_arena_strndup(a, src + start, pos - start);
            Skl2TokKind k = skl2_str_in_list(word, kKw, sizeof(kKw) / sizeof(kKw[0])) ? TOK_KW
                          : (skl2_str_in_list(word, kTypes, sizeof(kTypes) / sizeof(kTypes[0])) ? TOK_TYPE : TOK_IDENT);
            toks[count++] = (Skl2Tok){ k, word, tok_line };
            continue;
        }
        if (pos + 1u < len) {
            int matched = 0;
            for (size_t i = 0u; i < sizeof(kTwo) / sizeof(kTwo[0]); ++i) {
                if (c == kTwo[i].s[0] && src[pos + 1u] == kTwo[i].s[1]) {
                    toks[count++] = (Skl2Tok){ kTwo[i].k, kTwo[i].s, tok_line };
                    pos += 2u; matched = 1; break;
                }
            }
            if (matched) continue;
        }
        if (c != '\0' && strchr(kOp1, c) != NULL) {
            toks[count++] = (Skl2Tok){ TOK_OP1, skl2_arena_strndup(a, src + pos, 1u), tok_line };
            pos++;
            continue;
        }
        char snip[SKL2_SNIPPET_LEN + 1u];
        size_t slen = len - pos < SKL2_SNIPPET_LEN ? len - pos : SKL2_SNIPPET_LEN;
        memcpy(snip, src + pos, slen); snip[slen] = '\0';
        free(toks);
        skl2_fail(err, "E_SYNTAX", file, tok_line, "unexpected token: '%s'", snip);
    }
    toks[count++] = (Skl2Tok){ TOK_EOF, "", line };
    Skl2Tok *out = (Skl2Tok *)skl2_arena_alloc(a, count * sizeof(Skl2Tok));
    memcpy(out, toks, count * sizeof(Skl2Tok));
    free(toks);
    *out_count = count;
    return out;
}
