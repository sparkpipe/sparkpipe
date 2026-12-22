typedef struct {
    const char *rel;
    const char *src;
    size_t slen;
    size_t *lmap;
    char *blk;
    size_t pos;
    size_t blen;
    size_t fails;
} SaScanCtx;

static bool sa_scan_alloc_bufs(SaScanCtx *ctx, size_t raw_len, bool full_checks) {
    char *spliced = (char *)malloc(raw_len + 1u);
    size_t *lmap = (size_t *)malloc((raw_len + 1u) * sizeof(*lmap));
    char *blk = full_checks ? (char *)malloc(raw_len + 1u) : 0;

    if (spliced == 0 || lmap == 0 || (full_checks && blk == 0)) {
        free(spliced);
        free(lmap);
        free(blk);
        return false;
    }
    ctx->src = spliced;
    ctx->lmap = lmap;
    ctx->blk = blk;
    return true;
}

static void sa_scan_free_bufs(SaScanCtx *ctx) {
    free((char *)ctx->src);
    free(ctx->lmap);
    free(ctx->blk);
    ctx->src = 0;
    ctx->lmap = 0;
    ctx->blk = 0;
}

static void sa_scan_splice(
    const char *raw, size_t raw_len, size_t line_base, SaScanCtx *ctx, char *dst) {
    size_t slen = 0u;
    size_t idx = 0u;
    size_t cur_line = line_base;

    while (idx < raw_len) {
        if (raw[idx] == '\r' && idx + 1u < raw_len && raw[idx + 1u] == '\n') {
            idx += 1u;
            continue;
        }
        if (raw[idx] == '\\' && idx + 1u < raw_len && raw[idx + 1u] == '\n') {
            cur_line += 1u;
            idx += 2u;
            continue;
        }
        dst[slen] = raw[idx];
        ctx->lmap[slen] = cur_line;
        if (raw[idx] == '\n') {
            cur_line += 1u;
        }
        slen += 1u;
        idx += 1u;
    }
    dst[slen] = '\0';
    ctx->lmap[slen] = cur_line;
    ctx->slen = slen;
}

static void sa_scan_emit_ch(SaScanCtx *ctx, char ch) {
    if (ctx->blk != 0) {
        ctx->blk[ctx->blen] = ch;
        ctx->blen += 1u;
    }
}

static void sa_scan_line_cmt(SaScanCtx *ctx) {
    printf("FAIL %s:%zu: comment\n", ctx->rel, ctx->lmap[ctx->pos]);
    ctx->fails += 1u;
    sa_scan_emit_ch(ctx, ' ');
    ctx->pos += 2u;
    while (ctx->pos < ctx->slen && ctx->src[ctx->pos] != '\n') {
        ctx->pos += 1u;
    }
}

static bool sa_scan_block_cmt(SaScanCtx *ctx) {
    size_t start_line = ctx->lmap[ctx->pos];
    bool closed = false;

    ctx->pos += 2u;
    sa_scan_emit_ch(ctx, ' ');
    while (ctx->pos + 1u < ctx->slen) {
        if (ctx->src[ctx->pos] == '\n') {
            sa_scan_emit_ch(ctx, '\n');
        }
        if (ctx->src[ctx->pos] == '*' && ctx->src[ctx->pos + 1u] == '/') {
            ctx->pos += 2u;
            closed = true;
            break;
        }
        ctx->pos += 1u;
    }
    if (!closed) {
        printf("FAIL %s:%zu: unterminated block comment\n", ctx->rel, start_line);
        ctx->fails += 1u;
        return false;
    }
    printf("FAIL %s:%zu: comment\n", ctx->rel, start_line);
    ctx->fails += 1u;
    return true;
}

static bool sa_scan_raw_end(SaScanCtx *ctx, const char *delim, size_t dlen) {
    size_t k;

    while (ctx->pos + dlen + 1u < ctx->slen) {
        if (memcmp(ctx->src + ctx->pos, delim, dlen + 2u) == 0) {
            for (k = 0u; k < dlen + 2u; ++k) {
                sa_scan_emit_ch(ctx, ctx->src[ctx->pos]);
                ctx->pos += 1u;
            }
            return true;
        }
        sa_scan_emit_ch(ctx, ctx->src[ctx->pos]);
        ctx->pos += 1u;
    }
    return false;
}

static bool sa_scan_raw_delim(SaScanCtx *ctx, size_t *dend_out) {
    size_t dend = ctx->pos + 1u;

    while (dend < ctx->slen && ctx->src[dend] != '(' && ctx->src[dend] != ')') {
        if (ctx->src[dend] == '\\' || ctx->src[dend] == '"') {
            break;
        }
        if (isspace((uint8_t)ctx->src[dend])) {
            break;
        }
        dend += 1u;
    }
    *dend_out = dend;
    if (dend >= ctx->slen || ctx->src[dend] != '(' || dend - (ctx->pos + 1u) > 16u) {
        return false;
    }
    return true;
}

static bool sa_scan_raw_str(SaScanCtx *ctx) {
    size_t dstart = ctx->pos + 1u;
    size_t dend = dstart;
    size_t dlen;
    char delim[24];

    if (!sa_scan_raw_delim(ctx, &dend)) {
        printf("FAIL %s:%zu: invalid raw string literal\n", ctx->rel, ctx->lmap[ctx->pos]);
        ctx->fails += 1u;
        return false;
    }
    dlen = dend - dstart;
    delim[0] = ')';
    if (dlen > 0u) {
        memcpy(delim + 1u, ctx->src + dstart, dlen);
    }
    delim[1u + dlen] = '"';
    delim[2u + dlen] = '\0';
    while (ctx->pos <= dend) {
        sa_scan_emit_ch(ctx, ctx->src[ctx->pos]);
        ctx->pos += 1u;
    }
    if (!sa_scan_raw_end(ctx, delim, dlen)) {
        printf("FAIL %s:%zu: unterminated raw string literal\n", ctx->rel, ctx->lmap[dstart - 1u]);
        ctx->fails += 1u;
        return false;
    }
    return true;
}

static bool sa_scan_quoted(SaScanCtx *ctx, char quote, const char *kind) {
    sa_scan_emit_ch(ctx, ctx->src[ctx->pos]);
    ctx->pos += 1u;
    while (ctx->pos < ctx->slen && ctx->src[ctx->pos] != quote && ctx->src[ctx->pos] != '\n') {
        if (ctx->src[ctx->pos] == '\\' && ctx->pos + 1u < ctx->slen && ctx->src[ctx->pos + 1u] != '\n') {
            sa_scan_emit_ch(ctx, ctx->src[ctx->pos]);
            sa_scan_emit_ch(ctx, ctx->src[ctx->pos + 1u]);
            ctx->pos += 2u;
            continue;
        }
        sa_scan_emit_ch(ctx, ctx->src[ctx->pos]);
        ctx->pos += 1u;
    }
    if (ctx->pos >= ctx->slen || ctx->src[ctx->pos] != quote) {
        size_t err_pos = ctx->pos > 0u ? ctx->pos - 1u : 0u;
        printf("FAIL %s:%zu: unterminated %s literal\n", ctx->rel, ctx->lmap[err_pos], kind);
        ctx->fails += 1u;
        return false;
    }
    sa_scan_emit_ch(ctx, ctx->src[ctx->pos]);
    ctx->pos += 1u;
    return true;
}

static bool sa_scan_step(SaScanCtx *ctx) {
    char ch = ctx->src[ctx->pos];
    bool has_next = ctx->pos + 1u < ctx->slen;

    if (ch == '/' && has_next && ctx->src[ctx->pos + 1u] == '/') {
        sa_scan_line_cmt(ctx);
        return true;
    }
    if (ch == '/' && has_next && ctx->src[ctx->pos + 1u] == '*') {
        return sa_scan_block_cmt(ctx);
    }
    if (ch == '"') {
        if (SaIsRawPrefix(ctx->src, ctx->pos)) {
            return sa_scan_raw_str(ctx);
        }
        return sa_scan_quoted(ctx, '"', "string");
    }
    if (ch == '\'') {
        if (SaIsDigitSep(ctx->src, ctx->pos)) {
            sa_scan_emit_ch(ctx, ch);
            ctx->pos += 1u;
            return true;
        }
        return sa_scan_quoted(ctx, '\'', "character");
    }
    sa_scan_emit_ch(ctx, ch);
    ctx->pos += 1u;
    return true;
}

static void sa_scan_directives(SaScanCtx *ctx, size_t line_base) {
    size_t lstart = 0u;
    size_t lno = line_base;
    size_t idx;

    ctx->blk[ctx->blen] = '\0';
    for (idx = 0u; idx <= ctx->blen; ++idx) {
        if (idx == ctx->blen || ctx->blk[idx] == '\n') {
            ctx->fails += SaCheckDirectiveLine(ctx->blk + lstart, idx - lstart, ctx->rel, lno, true);
            lstart = idx + 1u;
            lno += 1u;
        }
    }
}
