#include "skl2_common.h"

enum
{
    SKL2_SHA_BLOCK = 64u,
    SKL2_SHA_ROUNDS = 64u,
    SKL2_SHA_INIT_PAD = 56u,
    SKL2_SHA_STATE_WORDS = 8u,
    SKL2_INIT_BUF_CAP = 256u,
    SKL2_INIT_VEC_CAP = 16u,
    SKL2_INIT_MAP_CAP = 32u,
    SKL2_SNIPPET_LEN = 24u
};

static const uint32_t kSha256K[SKL2_SHA_ROUNDS] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static uint32_t sha_rotr(uint32_t v, uint32_t b)
{
    return (v >> b) | (v << (32u - b));
}

static void sha_transform(uint32_t st[SKL2_SHA_STATE_WORDS], const uint8_t blk[SKL2_SHA_BLOCK])
{
    uint32_t w[SKL2_SHA_ROUNDS];
    uint32_t a, b, c, d, e, f, g, h;
    for (uint32_t i = 0u; i < 16u; ++i)
    {
        size_t o = (size_t)i * sizeof(uint32_t);
        w[i] = ((uint32_t)blk[o] << 24u) | ((uint32_t)blk[o + 1u] << 16u) | ((uint32_t)blk[o + 2u] << 8u) | (uint32_t)blk[o + 3u];
    }
    for (uint32_t i = 16u; i < SKL2_SHA_ROUNDS; ++i)
    {
        uint32_t s0 = sha_rotr(w[i - 15u], 7u) ^ sha_rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        uint32_t s1 = sha_rotr(w[i - 2u], 17u) ^ sha_rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    a = st[0]; b = st[1]; c = st[2]; d = st[3];
    e = st[4]; f = st[5]; g = st[6]; h = st[7];
    for (uint32_t i = 0u; i < SKL2_SHA_ROUNDS; ++i)
    {
        uint32_t S1 = sha_rotr(e, 6u) ^ sha_rotr(e, 11u) ^ sha_rotr(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
        uint32_t S0 = sha_rotr(a, 2u) ^ sha_rotr(a, 13u) ^ sha_rotr(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

void skl2_sha256_init(Skl2Sha256 *ctx)
{
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->total = 0u;
    ctx->blen = 0u;
}

void skl2_sha256_update(Skl2Sha256 *ctx, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    ctx->total += (uint64_t)len;
    if (ctx->blen > 0u)
    {
        size_t need = (size_t)SKL2_SHA_BLOCK - (size_t)ctx->blen;
        size_t take = len < need ? len : need;
        memcpy(ctx->block + ctx->blen, p, take);
        ctx->blen += (uint32_t)take;
        p += take;
        len -= take;
        if (ctx->blen == SKL2_SHA_BLOCK)
        {
            sha_transform(ctx->state, ctx->block);
            ctx->blen = 0u;
        }
    }
    while (len >= SKL2_SHA_BLOCK)
    {
        sha_transform(ctx->state, p);
        p += SKL2_SHA_BLOCK;
        len -= SKL2_SHA_BLOCK;
    }
    if (len > 0u)
    {
        memcpy(ctx->block, p, len);
        ctx->blen = (uint32_t)len;
    }
}

void skl2_sha256_final(Skl2Sha256 *ctx, uint8_t out[SKL2_SHA256_BYTES])
{
    uint64_t bits = ctx->total * 8u;
    ctx->block[ctx->blen++] = 0x80u;
    if (ctx->blen > SKL2_SHA_INIT_PAD)
    {
        size_t rem = (size_t)SKL2_SHA_BLOCK - (size_t)ctx->blen;
        if (rem > 0u) memset(ctx->block + ctx->blen, 0, rem);
        sha_transform(ctx->state, ctx->block);
        ctx->blen = 0u;
    }
    if (ctx->blen < SKL2_SHA_INIT_PAD)
    {
        size_t pad = (size_t)SKL2_SHA_INIT_PAD - (size_t)ctx->blen;
        memset(ctx->block + ctx->blen, 0, pad);
    }
    for (uint32_t i = 0u; i < 8u; ++i)
    {
        ctx->block[SKL2_SHA_BLOCK - 1u - i] = (uint8_t)(bits & 0xffu);
        bits >>= 8u;
    }
    sha_transform(ctx->state, ctx->block);
    for (uint32_t i = 0u; i < SKL2_SHA_STATE_WORDS; ++i)
    {
        size_t o = (size_t)i * sizeof(uint32_t);
        out[o] = (uint8_t)(ctx->state[i] >> 24u);
        out[o + 1u] = (uint8_t)(ctx->state[i] >> 16u);
        out[o + 2u] = (uint8_t)(ctx->state[i] >> 8u);
        out[o + 3u] = (uint8_t)(ctx->state[i]);
    }
}

void skl2_sha256_hex(const void *data, size_t len, char out[SKL2_SHA256_HEX_LEN])
{
    static const char kHex[] = "0123456789abcdef";
    Skl2Sha256 ctx;
    uint8_t digest[SKL2_SHA256_BYTES];
    skl2_sha256_init(&ctx);
    skl2_sha256_update(&ctx, data, len);
    skl2_sha256_final(&ctx, digest);
    for (size_t i = 0u; i < SKL2_SHA256_BYTES; ++i)
    {
        out[i + i] = kHex[digest[i] >> 4u];
        out[i + i + 1u] = kHex[digest[i] & 0x0fu];
    }
    out[SKL2_SHA256_HEX_LEN - 1u] = '\0';
}

void skl2_arena_init(Skl2Arena *a)
{
    a->head = NULL;
}

void skl2_arena_free(Skl2Arena *a)
{
    Skl2ArenaChunk *c = a->head;
    while (c != NULL)
    {
        Skl2ArenaChunk *nxt = c->next;
        free(c);
        c = nxt;
    }
    a->head = NULL;
}

void *skl2_arena_alloc(Skl2Arena *a, size_t sz)
{
    size_t align = sizeof(void *);
    size_t aligned = (sz + align - 1u) & ~(align - 1u);
    if (aligned == 0u) aligned = align;
    if (a->head == NULL || a->head->cap - a->head->used < aligned)
    {
        size_t cap = aligned > SKL2_ARENA_BLOCK_CAP ? aligned : SKL2_ARENA_BLOCK_CAP;
        size_t total = sizeof(Skl2ArenaChunk) + cap;
        Skl2ArenaChunk *c = (Skl2ArenaChunk *)malloc(total);
        if (c == NULL)
        {
            fprintf(stderr, "skl2c: out of memory\n");
            exit(1);
        }
        c->next = a->head;
        c->used = 0u;
        c->cap = cap;
        a->head = c;
    }
    void *ptr = a->head->data + a->head->used;
    a->head->used += aligned;
    memset(ptr, 0, aligned);
    return ptr;
}

char *skl2_arena_strndup(Skl2Arena *a, const char *s, size_t n)
{
    char *dst = (char *)skl2_arena_alloc(a, n + 1u);
    if (n > 0u) memcpy(dst, s, n);
    dst[n] = '\0';
    return dst;
}

char *skl2_arena_strdup(Skl2Arena *a, const char *s)
{
    if (s == NULL) return NULL;
    return skl2_arena_strndup(a, s, strlen(s));
}

char *skl2_arena_sprintf(Skl2Arena *a, const char *fmt, ...)
{
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0u, fmt, ap);
    va_end(ap);
    if (n < 0)
    {
        va_end(ap2);
        return skl2_arena_strdup(a, "");
    }
    char *out = (char *)skl2_arena_alloc(a, (size_t)n + 1u);
    vsnprintf(out, (size_t)n + 1u, fmt, ap2);
    va_end(ap2);
    return out;
}

void skl2_buf_init(Skl2Buf *b)
{
    b->data = NULL;
    b->len = 0u;
    b->cap = 0u;
}

void skl2_buf_free(Skl2Buf *b)
{
    free(b->data);
    b->data = NULL;
    b->len = 0u;
    b->cap = 0u;
}

void skl2_buf_reserve(Skl2Buf *b, size_t extra)
{
    size_t need = b->len + extra + 1u;
    if (need <= b->cap) return;
    size_t ncap = b->cap > 0u ? b->cap : SKL2_INIT_BUF_CAP;
    while (ncap < need) ncap += ncap;
    uint8_t *nd = (uint8_t *)realloc(b->data, ncap);
    if (nd == NULL)
    {
        fprintf(stderr, "skl2c: out of memory\n");
        exit(1);
    }
    b->data = nd;
    b->cap = ncap;
}

void skl2_buf_push(Skl2Buf *b, const void *data, size_t n)
{
    if (n == 0u) return;
    skl2_buf_reserve(b, n);
    memcpy(b->data + b->len, data, n);
    b->len += n;
    b->data[b->len] = '\0';
}

void skl2_buf_push_u8(Skl2Buf *b, uint8_t v)
{
    skl2_buf_reserve(b, sizeof(v));
    b->data[b->len++] = v;
    b->data[b->len] = '\0';
}

void skl2_buf_push_u16(Skl2Buf *b, uint16_t v)
{
    uint8_t tmp[sizeof(uint16_t)];
    tmp[0] = (uint8_t)(v & 0xffu);
    tmp[1] = (uint8_t)((v >> 8u) & 0xffu);
    skl2_buf_push(b, tmp, sizeof(tmp));
}

void skl2_buf_push_u32(Skl2Buf *b, uint32_t v)
{
    uint8_t tmp[sizeof(uint32_t)];
    tmp[0] = (uint8_t)(v & 0xffu);
    tmp[1] = (uint8_t)((v >> 8u) & 0xffu);
    tmp[2] = (uint8_t)((v >> 16u) & 0xffu);
    tmp[3] = (uint8_t)((v >> 24u) & 0xffu);
    skl2_buf_push(b, tmp, sizeof(tmp));
}

void skl2_buf_push_u64(Skl2Buf *b, uint64_t v)
{
    uint8_t tmp[sizeof(uint64_t)];
    for (size_t i = 0u; i < sizeof(tmp); ++i)
    {
        tmp[i] = (uint8_t)((v >> (i * 8u)) & 0xffu);
    }
    skl2_buf_push(b, tmp, sizeof(tmp));
}

void skl2_buf_push_zeros(Skl2Buf *b, size_t n)
{
    if (n == 0u) return;
    skl2_buf_reserve(b, n);
    memset(b->data + b->len, 0, n);
    b->len += n;
    b->data[b->len] = '\0';
}

void skl2_buf_puts(Skl2Buf *b, const char *s)
{
    if (s == NULL) return;
    skl2_buf_push(b, s, strlen(s));
}

void skl2_buf_printf(Skl2Buf *b, const char *fmt, ...)
{
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0u, fmt, ap);
    va_end(ap);
    if (n <= 0)
    {
        va_end(ap2);
        return;
    }
    skl2_buf_reserve(b, (size_t)n);
    vsnprintf((char *)(b->data + b->len), (size_t)n + 1u, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)n;
}

void skl2_vec_init(Skl2Vec *v)
{
    v->items = NULL;
    v->len = 0u;
    v->cap = 0u;
}

void skl2_vec_free(Skl2Vec *v)
{
    free(v->items);
    v->items = NULL;
    v->len = 0u;
    v->cap = 0u;
}

void skl2_vec_push(Skl2Vec *v, void *item)
{
    if (v->len >= v->cap)
    {
        size_t ncap = v->cap > 0u ? v->cap + v->cap : SKL2_INIT_VEC_CAP;
        void **ni = (void **)realloc(v->items, ncap * sizeof(void *));
        if (ni == NULL)
        {
            fprintf(stderr, "skl2c: out of memory\n");
            exit(1);
        }
        v->items = ni;
        v->cap = ncap;
    }
    v->items[v->len++] = item;
}

static uint64_t fnv1a_str(const char *s)
{
    uint64_t h = 14695981039346656037ull;
    while (*s != '\0')
    {
        h ^= (uint64_t)(unsigned char)(*s++);
        h *= 1099511628211ull;
    }
    return h == 0u ? 1u : h;
}

void skl2_map_init(Skl2Map *m)
{
    m->entries = NULL;
    m->cap = 0u;
    m->len = 0u;
    m->filled = 0u;
    m->order = NULL;
    m->order_cap = 0u;
}

void skl2_map_free(Skl2Map *m)
{
    free(m->entries);
    free(m->order);
    m->entries = NULL;
    m->order = NULL;
    m->cap = 0u;
    m->len = 0u;
    m->filled = 0u;
    m->order_cap = 0u;
}

static void map_rehash(Skl2Map *m, size_t ncap)
{
    Skl2MapEntry *ne = (Skl2MapEntry *)calloc(ncap, sizeof(Skl2MapEntry));
    if (ne == NULL)
    {
        fprintf(stderr, "skl2c: out of memory\n");
        exit(1);
    }
    size_t mask = ncap - 1u;
    for (size_t i = 0u; i < m->cap; ++i)
    {
        if (m->entries[i].used == 1)
        {
            size_t idx = (size_t)(m->entries[i].hash & mask);
            while (ne[idx].used != 0) idx = (idx + 1u) & mask;
            ne[idx] = m->entries[i];
        }
    }
    free(m->entries);
    m->entries = ne;
    m->cap = ncap;
    m->filled = m->len;
}

void *skl2_map_get(const Skl2Map *m, const char *key)
{
    if (m->cap == 0u || key == NULL) return NULL;
    uint64_t h = fnv1a_str(key);
    size_t mask = m->cap - 1u;
    size_t idx = (size_t)(h & mask);
    while (m->entries[idx].used != 0)
    {
        if (m->entries[idx].used == 1 && m->entries[idx].hash == h && strcmp(m->entries[idx].key, key) == 0)
            return m->entries[idx].val;
        idx = (idx + 1u) & mask;
    }
    return NULL;
}

int skl2_map_has(const Skl2Map *m, const char *key)
{
    if (m->cap == 0u || key == NULL) return 0;
    uint64_t h = fnv1a_str(key);
    size_t mask = m->cap - 1u;
    size_t idx = (size_t)(h & mask);
    while (m->entries[idx].used != 0)
    {
        if (m->entries[idx].used == 1 && m->entries[idx].hash == h && strcmp(m->entries[idx].key, key) == 0)
            return 1;
        idx = (idx + 1u) & mask;
    }
    return 0;
}

void skl2_map_set(Skl2Map *m, const char *key, void *val)
{
    if (m->cap == 0u) map_rehash(m, SKL2_INIT_MAP_CAP);
    else if ((m->filled + 1u) * 10u >= m->cap * 6u)
    {
        size_t ncap = (m->len + 1u) * 10u >= m->cap * 5u ? (m->cap + m->cap) : m->cap;
        map_rehash(m, ncap);
    }
    uint64_t h = fnv1a_str(key);
    size_t mask = m->cap - 1u;
    size_t idx = (size_t)(h & mask);
    size_t first_tomb = m->cap;
    while (m->entries[idx].used != 0)
    {
        if (m->entries[idx].used == 1 && m->entries[idx].hash == h && strcmp(m->entries[idx].key, key) == 0)
        {
            m->entries[idx].val = val;
            return;
        }
        if (m->entries[idx].used == 2 && first_tomb == m->cap) first_tomb = idx;
        idx = (idx + 1u) & mask;
    }
    size_t slot = first_tomb < m->cap ? first_tomb : idx;
    if (m->entries[slot].used == 0) m->filled++;
    m->entries[slot].key = key;
    m->entries[slot].hash = h;
    m->entries[slot].val = val;
    m->entries[slot].used = 1;
    if (m->len >= m->order_cap)
    {
        size_t noc = m->order_cap > 0u ? m->order_cap + m->order_cap : SKL2_INIT_VEC_CAP;
        const char **no = (const char **)realloc(m->order, noc * sizeof(const char *));
        if (no == NULL)
        {
            fprintf(stderr, "skl2c: out of memory\n");
            exit(1);
        }
        m->order = no;
        m->order_cap = noc;
    }
    m->order[m->len++] = key;
}

void skl2_map_del(Skl2Map *m, const char *key)
{
    if (m->cap == 0u || key == NULL) return;
    uint64_t h = fnv1a_str(key);
    size_t mask = m->cap - 1u;
    size_t idx = (size_t)(h & mask);
    while (m->entries[idx].used != 0)
    {
        if (m->entries[idx].used == 1 && m->entries[idx].hash == h && strcmp(m->entries[idx].key, key) == 0)
        {
            m->entries[idx].used = 2;
            m->entries[idx].val = NULL;
            for (size_t i = 0u; i < m->len; ++i)
            {
                if (strcmp(m->order[i], key) == 0)
                {
                    if (i + 1u < m->len)
                    {
                        memmove(&m->order[i], &m->order[i + 1u], (m->len - i - 1u) * sizeof(const char *));
                    }
                    m->len--;
                    break;
                }
            }
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

void skl2_fail(Skl2Err *err, const char *code, const char *file, int line, const char *fmt, ...)
{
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

int skl2_fnmatch(const char *pat, const char *str)
{
    while (*pat != '\0')
    {
        if (*pat == '*')
        {
            while (*pat == '*') pat++;
            if (*pat == '\0') return 1;
            while (*str != '\0')
            {
                if (skl2_fnmatch(pat, str)) return 1;
                str++;
            }
            return 0;
        }
        if (*str == '\0') return 0;
        if (*pat == '?')
        {
            pat++;
            str++;
            continue;
        }
        if (*pat == '[')
        {
            const char *p = pat + 1;
            int neg = 0;
            if (*p == '!' || *p == '^')
            {
                neg = 1;
                p++;
            }
            int matched = 0;
            while (*p != '\0' && *p != ']')
            {
                if (p[1] == '-' && p[2] != '\0' && p[2] != ']')
                {
                    if ((unsigned char)*str >= (unsigned char)p[0] && (unsigned char)*str <= (unsigned char)p[2])
                        matched = 1;
                    p += 3;
                }
                else
                {
                    if (*str == *p) matched = 1;
                    p++;
                }
            }
            if (*p == ']')
            {
                if (neg) matched = !matched;
                if (!matched) return 0;
                pat = p + 1;
                str++;
                continue;
            }
        }
        if (*pat != *str) return 0;
        pat++;
        str++;
    }
    return *str == '\0';
}

void skl2_cid(const char *s, char *out, size_t cap)
{
    size_t i = 0u;
    if (cap == 0u) return;
    while (s != NULL && s[i] != '\0' && i + 1u < cap)
    {
        unsigned char c = (unsigned char)s[i];
        out[i] = (isalnum(c) || c == '_') ? (char)c : '_';
        i++;
    }
    out[i] = '\0';
}

void skl2_cid_upper(const char *s, char *out, size_t cap)
{
    skl2_cid(s, out, cap);
    for (size_t i = 0u; out[i] != '\0'; ++i)
    {
        out[i] = (char)toupper((unsigned char)out[i]);
    }
}

static int is_keyword(const char *s)
{
    static const char *const kKw[] = {
        "import", "use", "const", "codec", "epilogue", "concept", "primitive",
        "variant", "policy", "when", "default", "macro", "template",
        "instantiate", "as", "model", "extends", "override", "fuse", "kernel",
        "private", "global", "shared", "ureg", "reg", "if", "else", "constexpr",
        "for", "while", "break", "pipeline", "unroll", "return", "true", "false"
    };
    for (size_t i = 0u; i < sizeof(kKw) / sizeof(kKw[0]); ++i)
    {
        if (strcmp(s, kKw[i]) == 0) return 1;
    }
    return 0;
}

static int is_type_name(const char *s)
{
    static const char *const kTypes[] = {
        "u8", "u16", "u32", "i32", "u64", "f32",
        "f32x2", "f32x4", "u32x2", "u32x4", "u32x8"
    };
    for (size_t i = 0u; i < sizeof(kTypes) / sizeof(kTypes[0]); ++i)
    {
        if (strcmp(s, kTypes[i]) == 0) return 1;
    }
    return 0;
}

static int is_op1_char(char c)
{
    static const char kOp1[] = "+-*/%&|^~!<>?:=.,;()[]{}@";
    return c != '\0' && strchr(kOp1, c) != NULL;
}

static int is_op2_pair(char a, char b)
{
    if (a == '<' && (b == '<' || b == '=')) return 1;
    if (a == '>' && (b == '>' || b == '=')) return 1;
    if (a == '=' && b == '=') return 1;
    if (a == '!' && b == '=') return 1;
    if (a == '&' && (b == '&' || b == '=')) return 1;
    if (a == '|' && (b == '|' || b == '=')) return 1;
    if ((a == '+' || a == '-' || a == '*') && b == '=') return 1;
    return 0;
}

Skl2Tok *skl2_tokenize(Skl2Arena *a, Skl2Err *err, const char *src, const char *file, size_t *out_count)
{
    size_t cap = SKL2_INIT_BUF_CAP;
    size_t count = 0u;
    Skl2Tok *toks = (Skl2Tok *)malloc(cap * sizeof(Skl2Tok));
    if (toks == NULL)
    {
        fprintf(stderr, "skl2c: out of memory\n");
        exit(1);
    }
    size_t pos = 0u;
    size_t len = strlen(src);
    int line = 1;
    while (pos < len)
    {
        char c = src[pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
        {
            if (c == '\n') line++;
            pos++;
            continue;
        }
        if (c == '/' && pos + 1u < len && src[pos + 1u] == '/')
        {
            pos += 2u;
            while (pos < len && src[pos] != '\n') pos++;
            continue;
        }
        if (c == '/' && pos + 1u < len && src[pos + 1u] == '*')
        {
            int start_line = line;
            pos += 2u;
            int closed = 0;
            while (pos + 1u < len)
            {
                if (src[pos] == '\n') line++;
                if (src[pos] == '*' && src[pos + 1u] == '/')
                {
                    pos += 2u;
                    closed = 1;
                    break;
                }
                pos++;
            }
            if (!closed)
            {
                free(toks);
                skl2_fail(err, "E_SYNTAX", file, start_line, "unterminated block comment");
            }
            continue;
        }
        if (count + 2u >= cap)
        {
            size_t ncap = cap + cap;
            Skl2Tok *nt = (Skl2Tok *)realloc(toks, ncap * sizeof(Skl2Tok));
            if (nt == NULL)
            {
                free(toks);
                fprintf(stderr, "skl2c: out of memory\n");
                exit(1);
            }
            toks = nt;
            cap = ncap;
        }
        int tok_line = line;
        if (c == '"')
        {
            size_t start = pos;
            pos++;
            int closed = 0;
            while (pos < len)
            {
                if (src[pos] == '\\' && pos + 1u < len)
                {
                    if (src[pos + 1u] == '\n') line++;
                    pos += 2u;
                    continue;
                }
                if (src[pos] == '"')
                {
                    pos++;
                    closed = 1;
                    break;
                }
                if (src[pos] == '\n') line++;
                pos++;
            }
            if (!closed)
            {
                free(toks);
                skl2_fail(err, "E_SYNTAX", file, tok_line, "unterminated string literal");
            }
            toks[count].kind = TOK_STRING;
            toks[count].val = skl2_arena_strndup(a, src + start, pos - start);
            toks[count].line = tok_line;
            count++;
            continue;
        }
        if (isdigit((unsigned char)c))
        {
            size_t start = pos;
            if (c == '0' && pos + 1u < len && (src[pos + 1u] == 'x' || src[pos + 1u] == 'X') &&
                pos + 2u < len && isxdigit((unsigned char)src[pos + 2u]))
            {
                pos += 2u;
                while (pos < len && isxdigit((unsigned char)src[pos])) pos++;
                if (pos < len && src[pos] == 'u') pos++;
                toks[count].kind = TOK_HEX;
                toks[count].val = skl2_arena_strndup(a, src + start, pos - start);
                toks[count].line = tok_line;
                count++;
                continue;
            }
            while (pos < len && isdigit((unsigned char)src[pos])) pos++;
            int is_float = 0;
            if (pos + 1u < len && src[pos] == '.' && isdigit((unsigned char)src[pos + 1u]))
            {
                is_float = 1;
                pos++;
                while (pos < len && isdigit((unsigned char)src[pos])) pos++;
            }
            if (pos < len && (src[pos] == 'e' || src[pos] == 'E'))
            {
                size_t save = pos;
                pos++;
                if (pos < len && (src[pos] == '+' || src[pos] == '-')) pos++;
                if (pos < len && isdigit((unsigned char)src[pos]))
                {
                    is_float = 1;
                    while (pos < len && isdigit((unsigned char)src[pos])) pos++;
                }
                else
                {
                    pos = save;
                }
            }
            if (is_float)
            {
                if (pos < len && src[pos] == 'f') pos++;
                toks[count].kind = TOK_FLOAT;
            }
            else
            {
                if (pos < len && src[pos] == 'u') pos++;
                toks[count].kind = TOK_INT;
            }
            toks[count].val = skl2_arena_strndup(a, src + start, pos - start);
            toks[count].line = tok_line;
            count++;
            continue;
        }
        if (isalpha((unsigned char)c) || c == '_')
        {
            size_t start = pos;
            pos++;
            while (pos < len && (isalnum((unsigned char)src[pos]) || src[pos] == '_')) pos++;
            char *word = skl2_arena_strndup(a, src + start, pos - start);
            toks[count].kind = is_keyword(word) ? TOK_KW : (is_type_name(word) ? TOK_TYPE : TOK_IDENT);
            toks[count].val = word;
            toks[count].line = tok_line;
            count++;
            continue;
        }
        if (pos + 1u < len)
        {
            char c2 = src[pos + 1u];
            if (c == '.' && c2 == '.')
            {
                toks[count].kind = TOK_DOTDOT;
                toks[count].val = "..";
                toks[count].line = tok_line;
                count++;
                pos += 2u;
                continue;
            }
            if (c == '=' && c2 == '>')
            {
                toks[count].kind = TOK_FATARROW;
                toks[count].val = "=>";
                toks[count].line = tok_line;
                count++;
                pos += 2u;
                continue;
            }
            if (c == '-' && c2 == '>')
            {
                toks[count].kind = TOK_ARROW;
                toks[count].val = "->";
                toks[count].line = tok_line;
                count++;
                pos += 2u;
                continue;
            }
            if (c == ':' && c2 == ':')
            {
                toks[count].kind = TOK_COLON2;
                toks[count].val = "::";
                toks[count].line = tok_line;
                count++;
                pos += 2u;
                continue;
            }
            if (is_op2_pair(c, c2))
            {
                toks[count].kind = TOK_OP2;
                toks[count].val = skl2_arena_strndup(a, src + pos, 2u);
                toks[count].line = tok_line;
                count++;
                pos += 2u;
                continue;
            }
        }
        if (is_op1_char(c))
        {
            toks[count].kind = TOK_OP1;
            toks[count].val = skl2_arena_strndup(a, src + pos, 1u);
            toks[count].line = tok_line;
            count++;
            pos++;
            continue;
        }
        char snip[SKL2_SNIPPET_LEN + 1u];
        size_t slen = len - pos < SKL2_SNIPPET_LEN ? len - pos : SKL2_SNIPPET_LEN;
        memcpy(snip, src + pos, slen);
        snip[slen] = '\0';
        free(toks);
        skl2_fail(err, "E_SYNTAX", file, tok_line, "unexpected token: '%s'", snip);
    }
    toks[count].kind = TOK_EOF;
    toks[count].val = "";
    toks[count].line = line;
    count++;
    Skl2Tok *out = (Skl2Tok *)skl2_arena_alloc(a, count * sizeof(Skl2Tok));
    memcpy(out, toks, count * sizeof(Skl2Tok));
    free(toks);
    *out_count = count;
    return out;
}
