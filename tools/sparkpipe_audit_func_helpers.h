#ifndef SPARKPIPE_AUDIT_FUNC_HELPERS_H
#define SPARKPIPE_AUDIT_FUNC_HELPERS_H

typedef struct SaExtractState {
    const char *rel;
    SaFunc **funcs;
    size_t *fn_count;
    size_t *fn_cap;
    const char *stripped;
    size_t pos;
    int32_t depth;
    int32_t paren;
    bool in_sig;
    uint32_t start_line;
    uint32_t line_idx;
    char sig_name[SA_IDENT_CAP];
    SaNormLine *body;
    uint32_t body_len;
    uint32_t body_cap;
} SaExtractState;

static void sa_free_buf(void *ptr)
{
    free(ptr);
}

static bool sa_is_pair(const SaBuf *buf, size_t i, char first, char second)
{
    if (i + 1u >= buf->len)
    {
        return false;
    }
    return buf->data[i] == first && buf->data[i + 1u] == second;
}

static bool sa_skip_block(const SaBuf *buf, char *out, size_t *idx, size_t *pos)
{
    if (buf->data[*idx] == '\n')
    {
        out[(*pos)++] = '\n';
    }
    if (sa_is_pair(buf, *idx, '*', '/'))
    {
        *idx += 2u;
        return false;
    }
    *idx += 1u;
    return true;
}

static void sa_strip_comments(const SaBuf *buf, char *out, size_t *out_pos)
{
    size_t i = 0u;
    size_t pos = 0u;
    bool in_blk = false;
    while (i < buf->len)
    {
        if (in_blk)
        {
            in_blk = sa_skip_block(buf, out, &i, &pos);
            continue;
        }
        if (sa_is_pair(buf, i, '/', '*'))
        {
            in_blk = true;
            i += 2u;
            continue;
        }
        if (sa_is_pair(buf, i, '/', '/'))
        {
            while (i < buf->len && buf->data[i] != '\n')
            {
                i += 1u;
            }
            continue;
        }
        out[pos++] = buf->data[i++];
    }
    out[pos] = '\0';
    *out_pos = pos;
}

static char *sa_alloc_strip_buf(const SaBuf *buf, size_t *out_pos)
{
    char *stripped = (char *)malloc(buf->len + 1u);
    if (stripped == 0)
    {
        return 0;
    }
    sa_strip_comments(buf, stripped, out_pos);
    return stripped;
}

static void sa_alloc_body_line(SaExtractState *st, const char *line, size_t len)
{
    if (st->body_len == st->body_cap)
    {
        uint32_t nc = st->body_cap == 0u ? 64u : st->body_cap * 2u;
        SaNormLine *grown = (SaNormLine *)realloc(st->body, (size_t)nc * sizeof(*grown));
        if (grown != 0)
        {
            st->body = grown;
            st->body_cap = nc;
        }
    }
    if (st->body_len < st->body_cap)
    {
        st->body[st->body_len++] = SaNormalizeCodeLine(line, len);
    }
}

static void sa_alloc_record_func(SaExtractState *st)
{
    SaFunc *f;
    size_t bytes;
    if (*st->fn_count == *st->fn_cap)
    {
        size_t nc = *st->fn_cap == 0u ? 256u : *st->fn_cap * 2u;
        SaFunc *grown = (SaFunc *)realloc(*st->funcs, nc * sizeof(*grown));
        if (grown != 0)
        {
            *st->funcs = grown;
            *st->fn_cap = nc;
        }
    }
    if (*st->fn_count >= *st->fn_cap)
    {
        return;
    }
    f = &(*st->funcs)[(*st->fn_count)++];
    f->file = SaDupStr(st->rel, strlen(st->rel));
    f->name = SaDupStr(st->sig_name, strlen(st->sig_name));
    f->start_line = st->start_line;
    f->end_line = st->line_idx;
    bytes = (size_t)st->body_len * sizeof(*f->lines);
    f->lines = (SaNormLine *)malloc(bytes);
    if (f->lines != 0)
    {
        memcpy(f->lines, st->body, bytes);
    }
    f->line_count = f->lines != 0 ? st->body_len : 0u;
}

static bool sa_sig_start_ok(const char *s, size_t len)
{
    if (len == 0u || s[0] == '#' || s[0] == '}')
    {
        return false;
    }
    if (s[0] == '{' || s[0] == ')')
    {
        return false;
    }
    return memchr(s, '(', len) != 0;
}

static void sa_check_sig_open(SaExtractState *st, const char *s, size_t len, bool allow_close)
{
    if (memchr(s, '{', len) != 0)
    {
        st->start_line = st->line_idx;
        st->depth = (int32_t)SaCountCharDiff(s, len, '{', '}');
        if (st->depth <= 0)
        {
            st->in_sig = false;
            st->depth = 0;
        }
        return;
    }
    if (memchr(s, ';', len) != 0)
    {
        st->in_sig = false;
        return;
    }
    if (allow_close && memchr(s, '}', len) != 0)
    {
        st->in_sig = false;
    }
}

static void sa_handle_idle_line(SaExtractState *st, const char *s, size_t len)
{
    if (!sa_sig_start_ok(s, len))
    {
        return;
    }
    if (!SaExtractSigName(s, len, st->sig_name, sizeof(st->sig_name)))
    {
        return;
    }
    st->in_sig = true;
    st->body_len = 0u;
    st->paren = (int32_t)SaCountCharDiff(s, len, '(', ')');
    if (st->paren <= 0)
    {
        sa_check_sig_open(st, s, len, false);
    }
}

static void sa_handle_sig_line(SaExtractState *st, const char *s, size_t len)
{
    st->paren += (int32_t)SaCountCharDiff(s, len, '(', ')');
    if (st->paren <= 0)
    {
        sa_check_sig_open(st, s, len, true);
    }
}

static void sa_handle_body_line(SaExtractState *st, const char *ls, size_t len)
{
    sa_alloc_body_line(st, ls, len);
    st->depth += (int32_t)SaCountCharDiff(ls, len, '{', '}');
    if (st->depth > 0)
    {
        return;
    }
    if (st->body_len >= SA_DUP_WINDOW)
    {
        sa_alloc_record_func(st);
    }
    st->body_len = 0u;
    st->in_sig = false;
    st->depth = 0;
}

static void sa_scan_lines(SaExtractState *st)
{
    size_t i = 0u;
    st->sig_name[0] = '\0';
    while (i < st->pos)
    {
        size_t ls = i;
        size_t le;
        size_t t;
        while (i < st->pos && st->stripped[i] != '\n')
        {
            i += 1u;
        }
        le = i;
        if (i < st->pos && st->stripped[i] == '\n')
        {
            i += 1u;
        }
        t = ls;
        while (t < le && isspace((uint8_t)st->stripped[t]))
        {
            t += 1u;
        }
        if (st->depth == 0 && !st->in_sig)
        {
            sa_handle_idle_line(st, st->stripped + t, le - t);
        }
        else if (st->depth > 0)
        {
            sa_handle_body_line(st, st->stripped + ls, le - ls);
        }
        else
        {
            sa_handle_sig_line(st, st->stripped + t, le - t);
        }
        st->line_idx += 1u;
    }
}

#endif
