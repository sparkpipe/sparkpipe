static int32_t match_bracket_step(sk_cstrp pp, char ch) {
    sk_cstr p = *pp;
    if (p[1] == '-' && p[2] != '\0' && p[2] != ']') {
        int32_t hit = (uint8_t)ch >= (uint8_t)p[0] && (uint8_t)ch <= (uint8_t)p[2];
        *pp = p + 3;
        return hit;
    }
    *pp = p + 1;
    return ch == *p;
}

static int32_t match_char_class(sk_cstr pat, char ch, sk_cstrp next_pat) {
    sk_cstr p = pat + 1;
    int32_t neg = *p == '!' || *p == '^', matched = 0;
    if (neg)
        p++;
    sk_cstr first = p;
    while (*p != '\0' && (p == first || *p != ']')) {
        if (match_bracket_step(&p, ch))
            matched = 1;
    }
    if (*p != ']')
        return -1;
    *next_pat = p + 1;
    return neg ? !matched : matched;
}

static int32_t match_one_pat(sk_cstr pat, char ch, sk_cstrp next_pat) {
    if (*pat == '?') {
        *next_pat = pat + 1;
        return 1;
    }
    if (*pat == '[') {
        int32_t rc = match_char_class(pat, ch, next_pat);
        if (rc >= 0)
            return rc;
    }
    if (*pat != ch)
        return 0;
    *next_pat = pat + 1;
    return 1;
}

int32_t skl2_fnmatch(sk_cstr pat, sk_cstr str) {
    sk_ch *star_p = NULL, *star_s = NULL, *np = NULL;
    while (*str != '\0') {
        if (*pat == '*') {
            while (*pat == '*')
                pat++;
            star_p = pat;
            star_s = str;
            continue;
        }
        if (*pat != '\0' && match_one_pat(pat, *str, &np)) {
            pat = np;
            str++;
            continue;
        }
        if (star_p) {
            pat = star_p;
            str = ++star_s;
            continue;
        }
        return 0;
    }
    while (*pat == '*')
        pat++;
    return *pat == '\0';
}

void skl2_cid(sk_cstr s, sk_str out, size_t cap) {
    size_t i = 0u;
    if (!cap)
        return;
    while (s && s[i] != '\0' && i + 1u < cap) {
        uint8_t c = (uint8_t)s[i];
        out[i++] = (isalnum(c) || c == '_') ? (char)c : '_';
    }
    out[i] = '\0';
}

void skl2_cid_upper(sk_cstr s, sk_str out, size_t cap) {
    skl2_cid(s, out, cap);
    for (size_t i = 0u; out[i] != '\0'; ++i)
        out[i] = (char)toupper((uint8_t)out[i]);
}

typedef struct {
    Skl2Arena *a;
    Skl2Err *err;
    sk_ch *src, *file;
    size_t len, pos;
    int32_t line;
    Skl2Tok *toks;
    size_t cap, count;
} Skl2TokCtx;
typedef Skl2TokCtx *sk_skl2tokctx_p;



static void tok_ctx_fail(sk_skl2tokctx_p ctx, sk_cstr code, int32_t line, sk_cstr msg) {
    skl2_xfree(ctx->toks);
    skl2_fail(ctx->err, code, ctx->file, line, "%s", msg);
}



static void tok_push(sk_skl2tokctx_p ctx, Skl2TokKind kind, sk_cstr text, int32_t line) {
    if (ctx->count >= ctx->cap - 2u) {
        ctx->cap = grow_cap_checked(ctx->cap, SKL2_INIT_BUF_CAP, sizeof(Skl2Tok));
        ctx->toks = skl2_xrealloc(ctx->toks, ctx->cap * sizeof(Skl2Tok));
    }
    ctx->toks[ctx->count++] = (Skl2Tok){ kind, text, line };
}

static int32_t tok_skip_ws(sk_skl2tokctx_p ctx) {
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

static int32_t tok_skip_line_rem(sk_skl2tokctx_p ctx) {
    ctx->pos += 2u;
    while (ctx->pos < ctx->len && ctx->src[ctx->pos] != '\n')
        ctx->pos++;
    return 0;
}

static int32_t tok_skip_blk_rem(sk_skl2tokctx_p ctx) {
    int32_t start_line = ctx->line, closed = 0;
    ctx->pos += 2u;
    while (ctx->pos + 1u < ctx->len) {
        if (ctx->src[ctx->pos] == '\n')
            ctx->line++;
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

static int32_t tok_read_string(sk_skl2tokctx_p ctx) {
    sk_cstr src_ = ctx->src;
    int32_t tok_line = ctx->line, closed = 0;
    size_t start = ctx->pos++;
    while (ctx->pos < ctx->len) {
        if (src_[ctx->pos] == '\\' && ctx->pos + 1u < ctx->len) {
            if (src_[ctx->pos + 1u] == '\n')
                ctx->line++;
            ctx->pos += 2u;
            continue;
        }
        if (src_[ctx->pos] == '"') {
            ctx->pos++;
            closed = 1;
            break;
        }
        if (src_[ctx->pos] == '\n')
            ctx->line++;
        ctx->pos++;
    }
    if (!closed) {
        tok_ctx_fail(ctx, "E_SYNTAX", tok_line, "unterminated string literal");
        return 1;
    }
    sk_str text = skl2_arena_strndup(ctx->a, src_ + start, ctx->pos - start);
    tok_push(ctx, TOK_STRING, text, tok_line);
    return 0;
}

static void tok_eat_digits(sk_skl2tokctx_p ctx) {
    while (ctx->pos < ctx->len && isdigit((uint8_t)ctx->src[ctx->pos]))
        ctx->pos++;
}

static int32_t tok_read_hex(sk_skl2tokctx_p ctx) {
    sk_cstr src_ = ctx->src;
    int32_t tok_line = ctx->line;
    size_t start = ctx->pos;
    if (ctx->pos + 2u >= ctx->len || !isxdigit((uint8_t)src_[ctx->pos + 2u])) {
        tok_ctx_fail(ctx, "E_SYNTAX", tok_line, "malformed hex literal");
        return 1;
    }
    ctx->pos += 2u;
    while (ctx->pos < ctx->len && isxdigit((uint8_t)src_[ctx->pos]))
        ctx->pos++;
    if (ctx->pos < ctx->len && (src_[ctx->pos] == 'u' || src_[ctx->pos] == 'U'))
        ctx->pos++;
    if (ctx->pos < ctx->len) {
        char ch = src_[ctx->pos];
        if (isalnum((uint8_t)ch) || ch == '_' || ch == '.') {
            tok_ctx_fail(ctx, "E_SYNTAX", tok_line, "invalid suffix on hex literal");
            return 1;
        }
    }
    tok_push(ctx, TOK_HEX, skl2_arena_strndup(ctx->a, src_ + start, ctx->pos - start), tok_line);
    return 0;
}

static int32_t tok_read_exp_part(sk_skl2tokctx_p ctx, int32_t tok_line, sk_i32p is_float) {
    if (ctx->pos >= ctx->len || (ctx->src[ctx->pos] != 'e' && ctx->src[ctx->pos] != 'E'))
        return 0;
    ctx->pos++;
    if (ctx->pos < ctx->len && (ctx->src[ctx->pos] == '+' || ctx->src[ctx->pos] == '-'))
        ctx->pos++;
    if (ctx->pos >= ctx->len || !isdigit((uint8_t)ctx->src[ctx->pos])) {
        tok_ctx_fail(ctx, "E_SYNTAX", tok_line, "malformed float exponent");
        return 1;
    }
    *is_float = 1;
    tok_eat_digits(ctx);
    return 0;
}

static int32_t tok_bad_num_tail(const Skl2TokCtx *ctx) {
    size_t pos_ = ctx->pos;
    if (pos_ >= ctx->len)
        return 0;
    char c = ctx->src[pos_];
    if (isalnum((uint8_t)c) || c == '_')
        return 1;
    return c == '.' && (pos_ + 1u >= ctx->len || ctx->src[pos_ + 1u] != '.');
}

static int32_t tok_read_numeric(sk_skl2tokctx_p ctx) {
    int32_t tok_line = ctx->line, is_float = 0;
    size_t start = ctx->pos;
    if (ctx->src[ctx->pos] == '0' && ctx->pos + 1u < ctx->len) {
        char nx = ctx->src[ctx->pos + 1u];
        if (nx == 'x' || nx == 'X')
            return tok_read_hex(ctx);
    }
    tok_eat_digits(ctx);
    if (ctx->pos + 1u < ctx->len && ctx->src[ctx->pos] == '.' && isdigit((uint8_t)ctx->src[ctx->pos + 1u])) {
        is_float = 1;
        ctx->pos++;
        tok_eat_digits(ctx);
    }
    if (tok_read_exp_part(ctx, tok_line, &is_float))
        return 1;
    char sfx_lo = is_float ? 'f' : 'u', sfx_hi = is_float ? 'F' : 'U';
    if (ctx->pos < ctx->len && (ctx->src[ctx->pos] == sfx_lo || ctx->src[ctx->pos] == sfx_hi))
        ctx->pos++;
    if (tok_bad_num_tail(ctx)) {
        tok_ctx_fail(ctx, "E_SYNTAX", tok_line, "invalid suffix on numeric literal");
        return 1;
    }
    sk_str text = skl2_arena_strndup(ctx->a, ctx->src + start, ctx->pos - start);
    tok_push(ctx, is_float ? TOK_FLOAT : TOK_INT, text, tok_line);
    return 0;
}

static int32_t tok_read_ident(sk_skl2tokctx_p ctx) {
    int32_t tok_line = ctx->line;
    size_t start = ctx->pos++;
    while (ctx->pos < ctx->len && (isalnum((uint8_t)ctx->src[ctx->pos]) || ctx->src[ctx->pos] == '_'))
        ctx->pos++;
    sk_str word = skl2_arena_strndup(ctx->a, ctx->src + start, ctx->pos - start);
    static sk_ch kKw[] =
        "|import|use|const|codec|epilogue|concept|primitive|variant|policy|when|default|macro|template|in"
        "stantiate|as|model|extends|override|fuse|kernel|private|global|shared|ureg|reg|if|else|constexpr"
        "|for|while|break|pipeline|unroll|return|true|false|";
    static sk_ch kTypes[] = "|u8|u16|u32|i32|u64|f32|f32x2|f32x4|u32x2|u32x4|u32x8|";
    tok_push(ctx, skl2_pipe_has(kKw, word) ? TOK_KW : (skl2_pipe_has(kTypes, word) ? TOK_TYPE : TOK_IDENT), word,
        tok_line);
    return 0;
}

static int32_t tok_try_pair_op(sk_skl2tokctx_p ctx) {
    static const struct {
        sk_ch *s;
        Skl2TokKind k;
    } kTwo[] = {
        {"..", TOK_DOTDOT}, {"=>", TOK_FATARROW}, {"->", TOK_ARROW}, {"::", TOK_COLON2},
        {"<<", TOK_OP2}, {"<=", TOK_OP2}, {">>", TOK_OP2}, {">=", TOK_OP2},
        {"==", TOK_OP2}, {"!=", TOK_OP2}, {"&&", TOK_OP2}, {"&=", TOK_OP2},
        {"||", TOK_OP2}, {"|=", TOK_OP2}, {"+=", TOK_OP2}, {"-=", TOK_OP2}, {"*=", TOK_OP2}
    };
    char c = ctx->src[ctx->pos];
    for (size_t i = 0u; i < ARRAY_LEN(kTwo); ++i) {
        if (c == kTwo[i].s[0] && ctx->src[ctx->pos + 1u] == kTwo[i].s[1]) {
            tok_push(ctx, kTwo[i].k, kTwo[i].s, ctx->line);
            ctx->pos += 2u;
            return 1;
        }
    }
    return 0;
}


static int32_t tok_unexpected(sk_skl2tokctx_p ctx) {
    char snip[SKL2_SNIPPET_LEN + 1u];
    size_t slen = ctx->len - ctx->pos < SKL2_SNIPPET_LEN ? ctx->len - ctx->pos : SKL2_SNIPPET_LEN;
    memcpy(snip, ctx->src + ctx->pos, slen);
    snip[slen] = '\0';
    skl2_xfree(ctx->toks);
    SKL2_CFAIL(ctx, "E_SYNTAX", ctx->line, "unexpected token: '%s'", snip);
    return 1;
}

static int32_t tok_next(sk_skl2tokctx_p ctx) {
    if (tok_skip_ws(ctx))
        return 0;
    char c = ctx->src[ctx->pos];
    if (c == '/' && ctx->pos + 1u < ctx->len) {
        if (ctx->src[ctx->pos + 1u] == '/')
            return tok_skip_line_rem(ctx);
        if (ctx->src[ctx->pos + 1u] == '*')
            return tok_skip_blk_rem(ctx);
    }
    if (c == '"')
        return tok_read_string(ctx);
    if (isdigit((uint8_t)c))
        return tok_read_numeric(ctx);
    if (isalpha((uint8_t)c) || c == '_')
        return tok_read_ident(ctx);
    if (ctx->pos + 1u < ctx->len && tok_try_pair_op(ctx))
        return 0;
    static sk_ch kOp1[] = "+-*/%&|^~!<>?:=.,;()[]{}@";
    char c_ = ctx->src[ctx->pos];
    if (c_ != '\0' && strchr(kOp1, c_) != NULL) {
        tok_push(ctx, TOK_OP1, skl2_arena_strndup(ctx->a, ctx->src + ctx->pos, 1u), ctx->line);
        ctx->pos++;
        return 0;
    }
    return tok_unexpected(ctx);
}

sk_tkp skl2_tokenize_slice(sk_arp a, sk_erp err, Skl2SrcSlice src, sk_cstr file, sk_szp out_count) {
    sk_cstr nul = (src.data && src.len > 0u) ? (sk_cstr)memchr(src.data, '\0', src.len) : NULL;
    if (nul)
        skl2_fail(err, "E_LEX", file, 1, "interior NUL byte at offset %zu", SK_SZ(nul - src.data));
    Skl2TokCtx ctx;
    sk_arp a_ = a;
    sk_erp err_ = err;
    Skl2SrcSlice src_ = src;
    sk_cstr file_ = file, nul_ = src_.len > 0u ? (sk_cstr)memchr(src_.data, '\0', src_.len) : NULL;
    if (!(!nul_)) {
        int32_t ln = 1;
        for (sk_cstr p_ = src_.data; p_ < nul_; ++p_) {
            if (*p_ == '\n')
                ln++;
        }
        skl2_fail(err_, "E_LEX", file_, ln, "embedded NUL byte in source");
    }
    ctx.a = a_;
    ctx.err = err_;
    ctx.src = src_.data;
    ctx.file = file_;
    ctx.len = src_.len;
    ctx.pos = 0u;
    ctx.line = 1;
    ctx.cap = SKL2_INIT_BUF_CAP;
    ctx.count = 0u;
    ctx.toks = skl2_xmalloc(ctx.cap * sizeof(Skl2Tok));
    while (ctx.pos < ctx.len) {
        if (tok_next(&ctx))
            return NULL;
    }
    tok_push(&ctx, TOK_EOF, "", ctx.line);
    sk_tkp out = skl2_arena_alloc(a, ctx.count * sizeof(Skl2Tok));
    memcpy(out, ctx.toks, ctx.count * sizeof(Skl2Tok));
    skl2_xfree(ctx.toks);
    *out_count = ctx.count;
    return out;
}

sk_tkp skl2_tokenize(sk_arp a, sk_erp err, sk_cstr src, sk_cstr file, sk_szp out_count) {
    return skl2_tokenize_slice(a, err, (Skl2SrcSlice){ src, strlen(src) }, file, out_count);
}
