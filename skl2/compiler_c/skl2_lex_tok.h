static int32_t match_bracket_step(const char **pp, char ch) {
    const char *p = *pp;
    if (p[1] == '-' && p[2] != '\0' && p[2] != ']') {
        int32_t hit = (uint8_t)ch >= (uint8_t)p[0] && (uint8_t)ch <= (uint8_t)p[2];
        *pp = p + 3;
        return hit;
    }
    *pp = p + 1;
    return ch == *p;
}

static int32_t match_char_class(const char *pat, char ch, const char **next_pat) {
    const char *p = pat + 1;
    int32_t neg = (*p == '!' || *p == '^');
    int32_t matched = 0;
    if (neg) {
        p++;
    }
    const char *first = p;
    while (*p != '\0' && (p == first || *p != ']')) {
        if (match_bracket_step(&p, ch)) {
            matched = 1;
        }
    }
    if (*p != ']') {
        return -1;
    }
    *next_pat = p + 1;
    return neg ? !matched : matched;
}

static int32_t match_one_pat(const char *pat, char ch, const char **next_pat) {
    if (*pat == '?') {
        *next_pat = pat + 1;
        return 1;
    }
    if (*pat == '[') {
        int32_t rc = match_char_class(pat, ch, next_pat);
        if (rc >= 0) {
            return rc;
        }
    }
    if (*pat != ch) {
        return 0;
    }
    *next_pat = pat + 1;
    return 1;
}

int32_t skl2_fnmatch(const char *pat, const char *str) {
    const char *star_p = NULL;
    const char *star_s = NULL;
    const char *np = NULL;
    while (*str != '\0') {
        if (*pat == '*') {
            while (*pat == '*') {
                pat++;
            }
            star_p = pat;
            star_s = str;
            continue;
        }
        if (*pat != '\0' && match_one_pat(pat, *str, &np)) {
            pat = np;
            str++;
            continue;
        }
        if (star_p != NULL) {
            pat = star_p;
            str = ++star_s;
            continue;
        }
        return 0;
    }
    while (*pat == '*') {
        pat++;
    }
    return *pat == '\0';
}

void skl2_cid(const char *s, char *out, size_t cap) {
    size_t i = 0u;
    if (cap == 0u) {
        return;
    }
    while (s != NULL && s[i] != '\0' && i + 1u < cap) {
        uint8_t c = (uint8_t)s[i];
        out[i++] = (isalnum(c) || c == '_') ? (char)c : '_';
    }
    out[i] = '\0';
}

void skl2_cid_upper(const char *s, char *out, size_t cap) {
    skl2_cid(s, out, cap);
    for (size_t i = 0u; out[i] != '\0'; ++i) {
        out[i] = (char)toupper((uint8_t)out[i]);
    }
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

static void tok_check_no_nul(Skl2Err *err, Skl2SrcSlice src, const char *file) {
    const char *nul = src.len > 0u ? (const char *)memchr(src.data, '\0', src.len) : NULL;
    if (nul == NULL) {
        return;
    }
    int32_t ln = 1;
    for (const char *p = src.data; p < nul; ++p) {
        if (*p == '\n') {
            ln++;
        }
    }
    skl2_fail(err, "E_LEX", file, ln, "embedded NUL byte in source");
}

static void tok_ctx_init(Skl2TokCtx *ctx, Skl2Arena *a, Skl2Err *err, Skl2SrcSlice src, const char *file) {
    tok_check_no_nul(err, src, file);
    ctx->a = a;
    ctx->err = err;
    ctx->src = src.data;
    ctx->file = file;
    ctx->len = src.len;
    ctx->pos = 0u;
    ctx->line = 1;
    ctx->cap = SKL2_INIT_BUF_CAP;
    ctx->count = 0u;
    ctx->toks = (Skl2Tok *)skl2_xmalloc(ctx->cap * sizeof(Skl2Tok));
}

static void tok_ctx_fail(Skl2TokCtx *ctx, const char *code, int32_t line, const char *msg) {
    skl2_xfree(ctx->toks);
    skl2_fail(ctx->err, code, ctx->file, line, "%s", msg);
}

static void tok_ensure_cap(Skl2TokCtx *ctx) {
    if (ctx->count >= ctx->cap - 2u) {
        ctx->cap = grow_cap_checked(ctx->cap, SKL2_INIT_BUF_CAP, sizeof(Skl2Tok));
        ctx->toks = (Skl2Tok *)skl2_xrealloc(ctx->toks, ctx->cap * sizeof(Skl2Tok));
    }
}

static void tok_push(Skl2TokCtx *ctx, Skl2TokKind kind, const char *text, int32_t line) {
    tok_ensure_cap(ctx);
    ctx->toks[ctx->count++] = (Skl2Tok){ kind, text, line };
}

static int32_t tok_skip_ws(Skl2TokCtx *ctx) {
    while (ctx->pos < ctx->len) {
        char c = ctx->src[ctx->pos];
        if (c == ' ' || c == '\t' || c == '\r') {
            ctx->pos++;
            continue;
        }
        if (c == '\n') {
            ctx->line++;
            ctx->pos++;
            continue;
        }
        return 0;
    }
    return 1;
}

static int32_t tok_skip_line_rem(Skl2TokCtx *ctx) {
    ctx->pos += 2u;
    while (ctx->pos < ctx->len && ctx->src[ctx->pos] != '\n') {
        ctx->pos++;
    }
    return 0;
}

static int32_t tok_skip_blk_rem(Skl2TokCtx *ctx) {
    int32_t start_line = ctx->line;
    int32_t closed = 0;
    ctx->pos += 2u;
    while (ctx->pos + 1u < ctx->len) {
        if (ctx->src[ctx->pos] == '\n') {
            ctx->line++;
        }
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
            if (ctx->src[ctx->pos + 1u] == '\n') {
                ctx->line++;
            }
            ctx->pos += 2u;
            continue;
        }
        if (ctx->src[ctx->pos] == '"') {
            ctx->pos++;
            closed = 1;
            break;
        }
        if (ctx->src[ctx->pos] == '\n') {
            ctx->line++;
        }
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

static void tok_eat_digits(Skl2TokCtx *ctx) {
    while (ctx->pos < ctx->len && isdigit((uint8_t)ctx->src[ctx->pos])) {
        ctx->pos++;
    }
}

static int32_t tok_read_hex(Skl2TokCtx *ctx) {
    int32_t tok_line = ctx->line;
    size_t start = ctx->pos;
    if (ctx->pos + 2u >= ctx->len || !isxdigit((uint8_t)ctx->src[ctx->pos + 2u])) {
        tok_ctx_fail(ctx, "E_SYNTAX", tok_line, "malformed hex literal");
        return 1;
    }
    ctx->pos += 2u;
    while (ctx->pos < ctx->len && isxdigit((uint8_t)ctx->src[ctx->pos])) {
        ctx->pos++;
    }
    if (ctx->pos < ctx->len && (ctx->src[ctx->pos] == 'u' || ctx->src[ctx->pos] == 'U')) {
        ctx->pos++;
    }
    if (ctx->pos < ctx->len) {
        char ch = ctx->src[ctx->pos];
        if (isalnum((uint8_t)ch) || ch == '_' || ch == '.') {
            tok_ctx_fail(ctx, "E_SYNTAX", tok_line, "invalid suffix on hex literal");
            return 1;
        }
    }
    char *text = skl2_arena_strndup(ctx->a, ctx->src + start, ctx->pos - start);
    tok_push(ctx, TOK_HEX, text, tok_line);
    return 0;
}

static int32_t tok_read_exp_part(Skl2TokCtx *ctx, int32_t tok_line, int32_t *is_float) {
    if (ctx->pos >= ctx->len || (ctx->src[ctx->pos] != 'e' && ctx->src[ctx->pos] != 'E')) {
        return 0;
    }
    ctx->pos++;
    if (ctx->pos < ctx->len && (ctx->src[ctx->pos] == '+' || ctx->src[ctx->pos] == '-')) {
        ctx->pos++;
    }
    if (ctx->pos >= ctx->len || !isdigit((uint8_t)ctx->src[ctx->pos])) {
        tok_ctx_fail(ctx, "E_SYNTAX", tok_line, "malformed float exponent");
        return 1;
    }
    *is_float = 1;
    tok_eat_digits(ctx);
    return 0;
}

static int32_t tok_bad_num_tail(const Skl2TokCtx *ctx) {
    if (ctx->pos >= ctx->len) {
        return 0;
    }
    char c = ctx->src[ctx->pos];
    if (isalnum((uint8_t)c) || c == '_') {
        return 1;
    }
    return c == '.' && (ctx->pos + 1u >= ctx->len || ctx->src[ctx->pos + 1u] != '.');
}

static int32_t tok_read_numeric(Skl2TokCtx *ctx) {
    int32_t tok_line = ctx->line;
    size_t start = ctx->pos;
    if (ctx->src[ctx->pos] == '0' && ctx->pos + 1u < ctx->len) {
        char nx = ctx->src[ctx->pos + 1u];
        if (nx == 'x' || nx == 'X') {
            return tok_read_hex(ctx);
        }
    }
    tok_eat_digits(ctx);
    int32_t is_float = 0;
    if (ctx->pos + 1u < ctx->len && ctx->src[ctx->pos] == '.' && isdigit((uint8_t)ctx->src[ctx->pos + 1u])) {
        is_float = 1;
        ctx->pos++;
        tok_eat_digits(ctx);
    }
    if (tok_read_exp_part(ctx, tok_line, &is_float)) {
        return 1;
    }
    char sfx_lo = is_float ? 'f' : 'u';
    char sfx_hi = is_float ? 'F' : 'U';
    if (ctx->pos < ctx->len && (ctx->src[ctx->pos] == sfx_lo || ctx->src[ctx->pos] == sfx_hi)) {
        ctx->pos++;
    }
    if (tok_bad_num_tail(ctx)) {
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
    while (ctx->pos < ctx->len && (isalnum((uint8_t)ctx->src[ctx->pos]) || ctx->src[ctx->pos] == '_')) {
        ctx->pos++;
    }
    char *word = skl2_arena_strndup(ctx->a, ctx->src + start, ctx->pos - start);
    static const char *const kKw[] = {
        "import", "use", "const", "codec", "epilogue", "concept", "primitive", "variant", "policy",
        "when", "default", "macro", "template", "instantiate", "as", "model", "extends", "override",
        "fuse", "kernel", "private", "global", "shared", "ureg", "reg", "if", "else", "constexpr",
        "for", "while", "break", "pipeline", "unroll", "return", "true", "false"
    };
    static const char *const kTypes[] = {
        "u8", "u16", "u32", "i32", "u64", "f32", "f32x2", "f32x4", "u32x2", "u32x4", "u32x8"
    };
    Skl2TokKind kind = TOK_IDENT;
    if (skl2_str_in_list(word, kKw, sizeof(kKw) / sizeof(kKw[0]))) {
        kind = TOK_KW;
    } else if (skl2_str_in_list(word, kTypes, sizeof(kTypes) / sizeof(kTypes[0]))) {
        kind = TOK_TYPE;
    }
    tok_push(ctx, kind, word, tok_line);
    return 0;
}

static int32_t tok_try_pair_op(Skl2TokCtx *ctx) {
    static const struct {
        const char *s;
        Skl2TokKind k;
    } kTwo[] = {
        {"..", TOK_DOTDOT}, {"=>", TOK_FATARROW}, {"->", TOK_ARROW}, {"::", TOK_COLON2},
        {"<<", TOK_OP2}, {"<=", TOK_OP2}, {">>", TOK_OP2}, {">=", TOK_OP2},
        {"==", TOK_OP2}, {"!=", TOK_OP2}, {"&&", TOK_OP2}, {"&=", TOK_OP2},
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

static int32_t tok_try_char_op(Skl2TokCtx *ctx) {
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
    if (tok_skip_ws(ctx)) {
        return 0;
    }
    char c = ctx->src[ctx->pos];
    if (c == '/' && ctx->pos + 1u < ctx->len) {
        if (ctx->src[ctx->pos + 1u] == '/') {
            return tok_skip_line_rem(ctx);
        }
        if (ctx->src[ctx->pos + 1u] == '*') {
            return tok_skip_blk_rem(ctx);
        }
    }
    if (c == '"') {
        return tok_read_string(ctx);
    }
    if (isdigit((uint8_t)c)) {
        return tok_read_numeric(ctx);
    }
    if (isalpha((uint8_t)c) || c == '_') {
        return tok_read_ident(ctx);
    }
    if (ctx->pos + 1u < ctx->len && tok_try_pair_op(ctx)) {
        return 0;
    }
    if (tok_try_char_op(ctx)) {
        return 0;
    }
    return tok_unexpected(ctx);
}

Skl2Tok *skl2_tokenize_slice(Skl2Arena *a, Skl2Err *err, Skl2SrcSlice src, const char *file, size_t *out_count) {
    const char *nul = (src.data != NULL && src.len > 0u) ? (const char *)memchr(src.data, '\0', src.len) : NULL;
    if (nul != NULL) {
        skl2_fail(err, "E_LEX", file, 1, "interior NUL byte at offset %zu", (size_t)(nul - src.data));
    }
    Skl2TokCtx ctx;
    tok_ctx_init(&ctx, a, err, src, file);
    while (ctx.pos < ctx.len) {
        if (tok_next(&ctx)) {
            return NULL;
        }
    }
    tok_push(&ctx, TOK_EOF, "", ctx.line);
    Skl2Tok *out = (Skl2Tok *)skl2_arena_alloc(a, ctx.count * sizeof(Skl2Tok));
    memcpy(out, ctx.toks, ctx.count * sizeof(Skl2Tok));
    skl2_xfree(ctx.toks);
    *out_count = ctx.count;
    return out;
}

Skl2Tok *skl2_tokenize(Skl2Arena *a, Skl2Err *err, const char *src, const char *file, size_t *out_count) {
    return skl2_tokenize_slice(a, err, (Skl2SrcSlice){ src, strlen(src) }, file, out_count);
}
