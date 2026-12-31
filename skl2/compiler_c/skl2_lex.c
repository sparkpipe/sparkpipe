#include "skl2_common.h"

enum {
    SKL2_INIT_BUF_CAP = 256u,
    SKL2_SNIPPET_LEN = 24u
};

#define SKL2_PTR_TOMB ((sk_vp )(uintptr_t)1u)
static _Thread_local sk_arp g_skl2_arena = NULL;

static sk_vp xcheck(sk_vp p) {
    if (!p) {
        fprintf(stderr, "skl2c: out of memory\n");
        exit(1);
    }
    return p;
}

static size_t ptr_hash(sk_cvp p) {
    uint64_t v = (uint64_t)(uintptr_t)p, x = (v ^ (v >> 30u)) * 0xbf58476d1ce4e5b9ull;
    return (size_t)((x ^ (x >> 27u)) * 0x94d049bb133111ebull);
}

static void arena_rehash_ptrs(sk_arp a, size_t ncap) {
    sk_vpp np = (sk_vpp)xcheck(calloc(ncap, sizeof(sk_vp)));
    size_t mask = ncap - 1u;
    for (size_t i = 0u; i < a->pcap; ++i) {
        sk_vp cur = a->ptrs[i];
        if (!cur || cur == SKL2_PTR_TOMB)
            continue;
        size_t idx = ptr_hash(cur) & mask;
        while (np[idx] != NULL)
            idx = (idx + 1u) & mask;
        np[idx] = cur;
    }
    free(a->ptrs);
    a->ptrs = np;
    a->pcap = ncap;
    a->pfill = a->plen;
}

static size_t arena_probe_slot(sk_carp a, sk_cvp p) {
    size_t pcap_ = a->pcap, mask = pcap_ - 1u, idx = ptr_hash(p) & mask, tomb = pcap_;
    while (a->ptrs[idx] != NULL) {
        if (a->ptrs[idx] == p)
            return pcap_;
        if (a->ptrs[idx] == SKL2_PTR_TOMB && tomb == pcap_)
            tomb = idx;
        idx = (idx + 1u) & mask;
    }
    return tomb < pcap_ ? tomb : idx;
}

static void arena_reg_ptr(sk_arp a, sk_vp p) {
    if (!a || !p)
        return;
    if (!a->pcap || (a->pfill + 1u) * 10u >= a->pcap * 6u)
        arena_rehash_ptrs(a, !a->pcap ? 64u : ((a->plen + 1u) * 10u >= a->pcap * 5u ? (a->pcap + a->pcap) : a->pcap));
    size_t slot = arena_probe_slot(a, p);
    if (slot == a->pcap)
        return;
    if (a->ptrs[slot] == NULL)
        a->pfill++;
    a->ptrs[slot] = p;
    a->plen++;
}

static int32_t arena_drop_one(sk_arp cur, sk_vp p) {
    if (!cur->pcap)
        return 0;
    size_t mask = cur->pcap - 1u, idx = ptr_hash(p) & mask;
    while (cur->ptrs[idx] != NULL) {
        if (cur->ptrs[idx] == p) {
            cur->ptrs[idx] = SKL2_PTR_TOMB;
            cur->plen--;
            return 1;
        }
        idx = (idx + 1u) & mask;
    }
    return 0;
}

static sk_arp arena_unreg_ptr(sk_arp a, sk_vp p) {
    if (!p)
        return NULL;
    for (sk_arp cur = a; cur; cur = cur->prev) {
        if (arena_drop_one(cur, p))
            return cur;
    }
    return NULL;
}

static sk_vp arena_heap_alloc(size_t sz) {
    sk_vp q = xcheck(malloc(sz > 0u ? sz : 1u));
    arena_reg_ptr(g_skl2_arena, q);
    return q;
}

static sk_vp arena_zero_alloc(size_t cnt, size_t sz) {
    sk_vp q = xcheck(calloc(cnt > 0u ? cnt : 1u, sz > 0u ? sz : 1u));
    arena_reg_ptr(g_skl2_arena, q);
    return q;
}

static sk_vp arena_grow_alloc(sk_vp p, size_t sz) {
    sk_arp own = p ? arena_unreg_ptr(g_skl2_arena, p) : g_skl2_arena;
    sk_vp q = xcheck(realloc(p, sz > 0u ? sz : 1u));
    arena_reg_ptr(own, q);
    return q;
}

static void arena_ptr_free(sk_vp p) {
    if (p) {
        arena_unreg_ptr(g_skl2_arena, p);
        free(p);
    }
}

sk_vp skl2_xmalloc(size_t sz) {
    return arena_heap_alloc(sz);
}

sk_vp skl2_xcalloc(size_t cnt, size_t sz) {
    return arena_zero_alloc(cnt, sz);
}

sk_vp skl2_xrealloc(sk_vp p, size_t sz) {
    return arena_grow_alloc(p, sz);
}

void skl2_xfree(sk_vp p) {
    arena_ptr_free(p);
}

sk_str skl2_read_file(sk_cstr path, sk_szp out_len) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    int64_t sz = ftell(f);
    if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    size_t n = (size_t)sz;
    sk_str buf = skl2_xmalloc(n + 1u);
    if (n > 0u && fread(buf, 1u, n, f) != n) {
        skl2_xfree(buf);
        fclose(f);
        return NULL;
    }
    buf[n] = '\0';
    fclose(f);
    if (out_len)
        *out_len = n;
    return buf;
}

static size_t grow_cap_checked(size_t cur, size_t init, size_t elem_sz) {
    size_t max_n = SIZE_MAX / elem_sz;
    if (cur >= max_n)
        xcheck(NULL);
    if (!cur)
        return init <= max_n ? init : max_n;
    return cur > max_n / 2u ? max_n : (cur + cur);
}

void skl2_stmt_list_push(Skl2StmtList *  list, sk_stp st) {
    if (list->len >= list->cap) {
        size_t ncap = grow_cap_checked(list->cap, 8u, sizeof(sk_stp));
        list->items = skl2_xrealloc(list->items, ncap * sizeof(sk_stp));
        list->cap = ncap;
    }
    list->items[list->len++] = st;
}

int32_t skl2_str_in_list(sk_cstr s, sk_ch *const *list, size_t n) {
    for (size_t i = 0u; i < n; ++i) {
        if (skl2_streq(s, list[i]))
            return 1;
    }
    return 0;
}

int32_t skl2_str_cmp_ptr(sk_cvp a, sk_cvp b) {
    return strcmp(*(sk_ch *const *)a, *(sk_ch *const *)b);
}

int32_t skl2_is_c_ident(sk_cstr s) {
    if (!s || s[0] == '\0' || (!isalpha((uint8_t)s[0]) && s[0] != '_'))
        return 0;
    for (size_t i = 1u; s[i] != '\0'; ++i) {
        if (!isalnum((uint8_t)s[i]) && s[i] != '_')
            return 0;
    }
    return 1;
}

void skl2_split_ver_spec(sk_arp a, sk_cstr spec, sk_cstrp out_name, sk_cstrp out_ver) {
    sk_cstr at = strchr(spec, '@');
    *out_name = at ? skl2_arena_strndup(a, spec, (size_t)(at - spec)) : spec;
    *out_ver = at ? at + 1 : "latest";
}

static void walk_expr_d(sk_cexp e, void (*fn)(sk_cexp , sk_vp), sk_vp ctx, uint32_t d) {
    if (!e || d > SKL2_MAX_WALK_DEPTH)
        return;
    fn(e, ctx);
    uint32_t nd = d + 1u;
    switch (e->kind) {
    case EXPR_CALL:
        for (size_t i = 0u; i < e->arg_count; ++i)
            walk_expr_d(e->args[i], fn, ctx, nd);
        break;
    case EXPR_TERNARY:
        walk_expr_d(e->a, fn, ctx, nd);
        walk_expr_d(e->b, fn, ctx, nd);
        walk_expr_d(e->c, fn, ctx, nd);
        break;
    case EXPR_BIN:
    case EXPR_INDEX:
        walk_expr_d(e->a, fn, ctx, nd);
        walk_expr_d(e->b, fn, ctx, nd);
        break;
    case EXPR_UN:
    case EXPR_FIELD:
        walk_expr_d(e->a, fn, ctx, nd);
        break;
    default:
        break;
    }
}

void skl2_walk_expr(sk_cexp e, void (*fn)(sk_cexp , sk_vp), sk_vp ctx) {
    walk_expr_d(e, fn, ctx, 0u);
}

void skl2_walk_stmt_exprs(sk_cstp st, int32_t skip_plain_lhs,
    void (*fn)(sk_cexp , sk_vp), sk_vp ctx) {
    if (st->kind == STMT_ASSIGN) {
        if (!skip_plain_lhs || !E_OPEQ(st, "=") || st->e1->kind != EXPR_IDENT)
            skl2_walk_expr(st->e1, fn, ctx);
        skl2_walk_expr(st->e2, fn, ctx);
        return;
    }
    if (st->e1)
        skl2_walk_expr(st->e1, fn, ctx);
    if (st->e2)
        skl2_walk_expr(st->e2, fn, ctx);
    if (st->e3)
        skl2_walk_expr(st->e3, fn, ctx);
    if (st->step)
        skl2_walk_stmt_exprs(st->step, skip_plain_lhs, fn, ctx);
}

static int32_t walk_stmts_d(sk_cslp stmts, int32_t (*fn)(sk_cstp , sk_vp),
    sk_vp ctx, uint32_t d) {
    if (d > SKL2_MAX_WALK_DEPTH)
        return 0;
    uint32_t nd = d + 1u;
    for (size_t i = 0u; i < stmts->len; ++i) {
        sk_cstp st = stmts->items[i];
        if (fn(st, ctx))
            return 1;
        if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) {
            if (walk_stmts_d(&st->body, fn, ctx, nd) || walk_stmts_d(&st->else_body, fn, ctx, nd))
                return 1;
        } else if (skl2_stmt_has_body(st->kind) && walk_stmts_d(&st->body, fn, ctx, nd)) {
            return 1;
        }
    }
    return 0;
}

int32_t skl2_walk_stmts(sk_cslp stmts, int32_t (*fn)(sk_cstp , sk_vp), sk_vp ctx) {
    return walk_stmts_d(stmts, fn, ctx, 0u);
}

void skl2_arena_init(sk_arp a) {
    memset(a, 0, sizeof *a);
    a->prev = g_skl2_arena;
    g_skl2_arena = a;
}

void skl2_arena_free(sk_arp a) {
    for (Skl2ArenaChunk *c = a->head, *nxt = NULL; c; c = nxt) {
        nxt = c->next;
        free(c);
    }
    for (size_t i = 0u; i < a->pcap; ++i) {
        if (a->ptrs[i] != NULL && a->ptrs[i] != SKL2_PTR_TOMB)
            free(a->ptrs[i]);
    }
    free(a->ptrs);
    if (g_skl2_arena == a)
        g_skl2_arena = a->prev;
    memset(a, 0, sizeof *a);
}

sk_vp skl2_arena_alloc(sk_arp a, size_t sz) {
    size_t align = sizeof(sk_vp), aligned = (sz + align - 1u) & ~(align - 1u);
    if (!aligned)
        aligned = align;
    if (!a->head || a->head->cap - a->head->used < aligned) {
        size_t cap = aligned > SKL2_ARENA_BLOCK_CAP ? aligned : SKL2_ARENA_BLOCK_CAP;
        Skl2ArenaChunk *c = (Skl2ArenaChunk *)xcheck(malloc(sizeof(Skl2ArenaChunk) + cap));
        c->next = a->head;
        c->used = 0u;
        c->cap = cap;
        a->head = c;
    }
    sk_vp ptr = a->head->data + a->head->used;
    a->head->used += aligned;
    memset(ptr, 0, aligned);
    return ptr;
}

sk_str skl2_arena_strndup(sk_arp a, sk_cstr s, size_t n) {
    sk_str dst = skl2_arena_alloc(a, n + 1u);
    if (n > 0u)
        memcpy(dst, s, n);
    dst[n] = '\0';
    return dst;
}

sk_str skl2_arena_strdup(sk_arp a, sk_cstr s) {
    return s ? skl2_arena_strndup(a, s, strlen(s)) : NULL;
}

sk_str skl2_arena_sprintf(sk_arp a, sk_cstr fmt, ...) {
    if (!fmt)
        return "";
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int32_t n = vsnprintf(NULL, 0u, fmt, ap);
    va_end(ap);
    if (n < 0) {
        va_end(ap2);
        return skl2_arena_strdup(a, "");
    }
    sk_str out = skl2_arena_alloc(a, (size_t)n + 1u);
    vsnprintf(out, (size_t)n + 1u, fmt, ap2);
    va_end(ap2);
    return out;
}

void skl2_buf_init(sk_bfp b) {
    memset(b, 0, sizeof *b);
}

void skl2_buf_free(sk_bfp b) {
    skl2_xfree(b->data);
    memset(b, 0, sizeof *b);
}

void skl2_buf_reserve(sk_bfp b, size_t extra) {
    if (extra > SIZE_MAX - b->len - 1u)
        xcheck(NULL);
    size_t need = b->len + extra + 1u;
    if (need <= b->cap)
        return;
    size_t ncap = b->cap > 0u ? b->cap : SKL2_INIT_BUF_CAP;
    while (ncap < need)
        ncap = ncap > SIZE_MAX / 2u ? need : (ncap + ncap);
    b->data = skl2_xrealloc(b->data, ncap);
    b->cap = ncap;
}

void skl2_buf_push(sk_bfp b, sk_cvp data, size_t n) {
    if (!n)
        return;
    skl2_buf_reserve(b, n);
    memcpy(b->data + b->len, data, n);
    b->len += n;
    b->data[b->len] = '\0';
}

void skl2_buf_put_le(sk_bfp b, uint64_t v, size_t n) {
    uint8_t tmp[8];
    for (size_t i = 0u; i < n; ++i)
        tmp[i] = (uint8_t)((v >> (i * 8u)) & 0xffu);
    skl2_buf_push(b, tmp, n);
}

void skl2_buf_push_zeros(sk_bfp b, size_t n) {
    if (!n)
        return;
    skl2_buf_reserve(b, n);
    memset(b->data + b->len, 0, n);
    b->len += n;
    b->data[b->len] = '\0';
}

void skl2_buf_puts(sk_bfp b, sk_cstr s) {
    if (s)
        skl2_buf_push(b, s, strlen(s));
}

void skl2_buf_printf(sk_bfp b, sk_cstr fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int32_t n = vsnprintf(NULL, 0u, fmt, ap);
    va_end(ap);
    if (n <= 0) {
        va_end(ap2);
        return;
    }
    skl2_buf_reserve(b, (size_t)n);
    vsnprintf((sk_str)(b->data + b->len), (size_t)n + 1u, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)n;
}

void skl2_vec_init(sk_vcp v) {
    memset(v, 0, sizeof *v);
}

void skl2_vec_free(sk_vcp v) {
    skl2_xfree(v->items);
    memset(v, 0, sizeof *v);
}

void skl2_vec_push(sk_vcp v, sk_vp item) {
    if (v->len >= v->cap) {
        size_t ncap = grow_cap_checked(v->cap, 16u, sizeof(sk_vp));
        v->items = skl2_xrealloc(v->items, ncap * sizeof(sk_vp));
        v->cap = ncap;
    }
    v->items[v->len++] = item;
}

static uint64_t fnv1a_str(sk_cstr s) {
    uint64_t h = 14695981039346656037ull;
    while (*s != '\0') {
        h ^= (uint64_t)(uint8_t)(*s++);
        h *= 1099511628211ull;
    }
    return !h ? 1u : h;
}

void skl2_map_init(sk_mpp m) {
    memset(m, 0, sizeof *m);
}

void skl2_map_free(sk_mpp m) {
    skl2_xfree(m->entries);
    skl2_xfree(m->order);
    memset(m, 0, sizeof *m);
}

static void map_rehash(sk_mpp m, size_t ncap) {
    Skl2MapEntry *ne = skl2_xcalloc(ncap, sizeof(Skl2MapEntry));
    size_t mask = ncap - 1u;
    for (size_t i = 0u; i < m->cap; ++i) {
        if (m->entries[i].used != 1)
            continue;
        size_t idx = (size_t)(m->entries[i].hash & mask);
        while (ne[idx].used != 0)
            idx = (idx + 1u) & mask;
        ne[idx] = m->entries[i];
    }
    skl2_xfree(m->entries);
    m->entries = ne;
    m->cap = ncap;
    m->filled = m->len;
}

static Skl2MapEntry *map_find(sk_cmpp m, sk_cstr key) {
    if (!m->cap || !key)
        return NULL;
    uint64_t h = fnv1a_str(key);
    size_t mask = m->cap - 1u, idx = (size_t)(h & mask);
    while (m->entries[idx].used != 0) {
        Skl2MapEntry *e = &m->entries[idx];
        if (e->used == 1 && e->hash == h && skl2_streq(e->key, key))
            return e;
        idx = (idx + 1u) & mask;
    }
    return NULL;
}

sk_vp skl2_map_get(sk_cmpp m, sk_cstr key) {
    Skl2MapEntry *e = map_find(m, key);
    return e ? e->val : NULL;
}

int32_t skl2_map_has(sk_cmpp m, sk_cstr key) {
    return map_find(m, key) != NULL;
}


void skl2_map_set(sk_mpp m, sk_cstr key, sk_vp val) {
    if (!m->cap)
        map_rehash(m, 32u); else if ((m->filled + 1u) * 10u >= m->cap * 6u) {
        map_rehash(m, ((m->len + 1u) * 10u >= m->cap * 5u ? (m->cap + m->cap) : m->cap));
    }
    uint64_t h = fnv1a_str(key);
    size_t mask = m->cap - 1u, idx = (size_t)(h & mask), first_tomb = m->cap;
    while (m->entries[idx].used != 0) {
        Skl2MapEntry *e = &m->entries[idx];
        if (e->used == 1 && e->hash == h && skl2_streq(e->key, key)) {
            e->val = val;
            return;
        }
        if (e->used == 2 && first_tomb == m->cap)
            first_tomb = idx;
        idx = (idx + 1u) & mask;
    }
    size_t slot = first_tomb < m->cap ? first_tomb : idx;
    if (m->entries[slot].used == 0)
        m->filled++;
    m->entries[slot] = (Skl2MapEntry){ key, h, val, 1 };
    if (m->len >= m->order_cap) {
        size_t noc = grow_cap_checked(m->order_cap, 16u, sizeof(sk_cstr));
        m->order = skl2_xrealloc(m->order, noc * sizeof(sk_cstr));
        m->order_cap = noc;
    }
    m->order[m->len++] = key;
}

void skl2_map_del(sk_mpp m, sk_cstr key) {
    Skl2MapEntry *e = map_find(m, key);
    if (!e)
        return;
    e->used = 2;
    e->val = NULL;
    for (size_t i = 0u; i < m->len; ++i) {
        if (skl2_streq(m->order[i], key)) {
            if (i + 1u < m->len)
                memmove(&m->order[i], &m->order[i + 1u], (m->len - i - 1u) * sizeof(sk_cstr));
            m->len--;
            return;
        }
    }
}

void skl2_fail_loc(sk_erp err, Skl2FailLoc loc, sk_cstr fmt, ...) {
    va_list ap;
    snprintf(err->code, sizeof err->code, "%s", loc.code ? loc.code : "E_INTERNAL");
    snprintf(err->file, sizeof err->file, "%s", loc.file ? loc.file : "<input>");
    err->line = loc.line > 0 ? loc.line : 1;
    va_start(ap, fmt);
    vsnprintf(err->msg, sizeof err->msg, fmt, ap);
    va_end(ap);
    if (err->has_jmp)
        longjmp(err->jmp, 1);
    fprintf(stderr, "%s:%d: error[%s]: %s\n", err->file, err->line, err->code, err->msg);
    exit(1);
}

#include "skl2_lex_tok.h"
