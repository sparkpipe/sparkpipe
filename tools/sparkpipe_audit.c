#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define SA_PATH_CAP 4096u
#define SA_IDENT_CAP 128u
#define SA_DUP_WINDOW 8u
#define SA_DUP_MAX_GAP 6u
#define SA_DUP_MAX_OCC 40u
#define SA_DUP_DEFAULT_MIN 30u

static const char *const SA_SOURCE_SUFFIXES[] = {
    ".metal", ".skl2", ".cpp", ".cuh", ".cxx", ".hpp", ".inc", ".inl",
    ".cc", ".cu", ".hh", ".mm", ".c", ".h", ".m"
};

static const char *const SA_DEFAULT_SUFFIXES[] = {
    ".hpp", ".cpp", ".cuh", ".cu", ".h", ".c"
};

static const char *const SA_SIZE_SUFFIXES[] = {
    ".skl2", ".cuh", ".cu", ".py", ".mk", ".sh", ".c", ".h"
};

static const char *const SA_SIZE_EXCLUDED[] = {
    "tests", ".git", ".claude", "docs", "build", "qualification", "__pycache__",
    ".agents", "devcycle", ".lane_cache", "experiments", "references"
};

static const char *const SA_PLATFORM_SHIMS[] = {
    "_POSIX_C_SOURCE", "_GNU_SOURCE", "MSG_NOSIGNAL", "POLLRDHUP",
    "F_GETPATH", "HWCAP_SHA2", "O_DIRECT", "MFD_CLOEXEC"
};

static const char *const SA_DUP_ROOTS[] = {
    "model-families", "inference", "modules", "runtime",
    "node", "cache", "ring", "skl2", "tools"
};

static const char *const SA_DUP_SUFFIXES[] = {
    ".skl2", ".cuh", ".cu", ".c", ".h"
};

static const char *const SA_C_KEYWORDS[] = {
    "if", "else", "for", "while", "do", "switch", "case", "default",
    "return", "break", "continue", "goto", "typedef", "struct", "enum",
    "union", "static", "const", "extern", "inline", "sizeof", "volatile",
    "register", "auto", "signed", "unsigned", "void", "char", "short",
    "int", "long", "float", "double", "bool", "_Bool", "size_t", "ssize_t",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t",
    "int32_t", "int64_t", "uintptr_t", "ptrdiff_t"
};

static const char *const SA_NON_FUNC_NAMES[] = {
    "if", "for", "while", "switch", "return", "sizeof", "typedef",
    "struct", "enum", "union", "using", "namespace", "operator", "defined"
};

static const char *const SA_PURITY_FORBIDDEN_SUFFIXES[] = {
    ".cu", ".cuh", ".cpp", ".cc", ".cxx", ".hpp", ".hh"
};

static const char *const SA_PURITY_SKIP_DIRS[] = {
    ".git", ".claude", ".agents", ".lane_cache", "build", "__pycache__", "qualification"
};

static const char *const SA_PURITY_HEADER_ROOTS[] = {
    "include", "inference", "runtime", "model-families", "modules",
    "cache", "node", "ring", "text", "src"
};

typedef struct SaBuf
{
    char *data;
    size_t len;
} SaBuf;

static bool SaEndsWith(const char *str, const char *suffix)
{
    size_t sl = strlen(str);
    size_t fl = strlen(suffix);
    return sl >= fl && strcmp(str + sl - fl, suffix) == 0;
}

static bool SaPrefixAt(const char *s, size_t avail, const char *lit)
{
    size_t n = strlen(lit);
    return avail >= n && memcmp(s, lit, n) == 0;
}

static bool SaInList(const char *s, const char *const *list, size_t count)
{
    size_t i;
    for (i = 0u; i < count; ++i)
    {
        if (strcmp(s, list[i]) == 0)
        {
            return true;
        }
    }
    return false;
}

static bool SaHasAnySuffix(const char *s, const char *const *suffixes, size_t count)
{
    size_t i;
    for (i = 0u; i < count; ++i)
    {
        if (SaEndsWith(s, suffixes[i]))
        {
            return true;
        }
    }
    return false;
}

static bool SaReadFile(const char *path, SaBuf *out)
{
    int fd = open(path, O_RDONLY);
    struct stat st;
    char *buf;
    size_t got = 0u;
    size_t size;

    out->data = 0;
    out->len = 0u;
    if (fd < 0)
    {
        return false;
    }
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode))
    {
        (void)close(fd);
        return false;
    }
    size = (size_t)st.st_size;
    buf = (char *)malloc(size + 1u);
    if (buf == 0)
    {
        (void)close(fd);
        return false;
    }
    while (got < size)
    {
        ssize_t n = read(fd, buf + got, size - got);
        if (n < 0)
        {
            if (errno == EINTR) continue;
            free(buf);
            (void)close(fd);
            return false;
        }
        if (n == 0) break;
        got += (size_t)n;
    }
    (void)close(fd);
    buf[got] = '\0';
    out->data = buf;
    out->len = got;
    return true;
}

static bool SaIsIdentChar(unsigned char c)
{
    return isalnum(c) != 0 || c == '_';
}

static bool SaIsRawPrefix(const char *buf, size_t quote_pos)
{
    size_t start = quote_pos;
    size_t len;
    while (start > 0u && SaIsIdentChar((unsigned char)buf[start - 1u]))
    {
        start -= 1u;
    }
    len = quote_pos - start;
    if (len == 1u && buf[start] == 'R') return true;
    if (len == 2u && (memcmp(buf + start, "LR", len) == 0 ||
                      memcmp(buf + start, "uR", len) == 0 ||
                      memcmp(buf + start, "UR", len) == 0)) return true;
    if (len == 3u && memcmp(buf + start, "u8R", len) == 0) return true;
    return false;
}

static bool SaIsDigitSep(const char *buf, size_t tick_pos)
{
    size_t start = tick_pos;
    while (start > 0u)
    {
        unsigned char c = (unsigned char)buf[start - 1u];
        if (SaIsIdentChar(c) || c == '.' || c == '\'')
        {
            start -= 1u;
        }
        else
        {
            break;
        }
    }
    return start < tick_pos && isdigit((unsigned char)buf[start]) != 0;
}

static size_t SaCheckDirectiveLine(const char *line, size_t len, const char *rel, size_t line_no, bool check_includes)
{
    size_t p = 0u;
    size_t fails = 0u;
    while (p < len && (line[p] == ' ' || line[p] == '\t')) p += 1u;
    if (p >= len || line[p] != '#')
    {
        return 0u;
    }
    p += 1u;
    while (p < len && (line[p] == ' ' || line[p] == '\t')) p += 1u;
    if (p >= len)
    {
        return 0u;
    }
    if ((SaPrefixAt(line + p, len - p, "if") && (p + strlen("if") == len || line[p + strlen("if")] == ' ' || line[p + strlen("if")] == '\t' || line[p + strlen("if")] == '(')) ||
        (SaPrefixAt(line + p, len - p, "elif") && (p + strlen("elif") == len || line[p + strlen("elif")] == ' ' || line[p + strlen("elif")] == '\t' || line[p + strlen("elif")] == '(')))
    {
        size_t q = p + (line[p] == 'i' ? strlen("if") : strlen("elif"));
        while (q < len && (line[q] == ' ' || line[q] == '\t' || line[q] == '(')) q += 1u;
        if (q < len)
        {
            size_t r = q;
            bool forbidden = false;
            if (line[r] == '0')
            {
                while (r < len && line[r] == '0') r += 1u;
                while (r < len && (line[r] == 'u' || line[r] == 'U' || line[r] == 'l' || line[r] == 'L')) r += 1u;
                if (r == len || (!SaIsIdentChar((unsigned char)line[r]) && line[r] != '.'))
                {
                    forbidden = true;
                }
            }
            else if (SaPrefixAt(line + r, len - r, "false"))
            {
                r += strlen("false");
                if (r == len || (!SaIsIdentChar((unsigned char)line[r]) && line[r] != '.'))
                {
                    forbidden = true;
                }
            }
            else if (SaPrefixAt(line + r, len - r, "!1"))
            {
                r += strlen("!1");
                if (r == len || (!SaIsIdentChar((unsigned char)line[r]) && line[r] != '.'))
                {
                    forbidden = true;
                }
            }
            if (forbidden)
            {
                printf("FAIL %s:%zu: forbidden directive\n", rel, line_no);
                fails += 1u;
            }
        }
    }
    else if (SaPrefixAt(line + p, len - p, "warning") && (p + strlen("warning") == len || !SaIsIdentChar((unsigned char)line[p + strlen("warning")])))
    {
        printf("FAIL %s:%zu: forbidden directive #warning\n", rel, line_no);
        fails += 1u;
    }
    else if (SaPrefixAt(line + p, len - p, "ident") && (p + strlen("ident") == len || !SaIsIdentChar((unsigned char)line[p + strlen("ident")])))
    {
        printf("FAIL %s:%zu: forbidden directive #ident\n", rel, line_no);
        fails += 1u;
    }
    else if (SaPrefixAt(line + p, len - p, "sccs") && (p + strlen("sccs") == len || !SaIsIdentChar((unsigned char)line[p + strlen("sccs")])))
    {
        printf("FAIL %s:%zu: forbidden directive #sccs\n", rel, line_no);
        fails += 1u;
    }
    else if (SaPrefixAt(line + p, len - p, "pragma") && (p + strlen("pragma") < len && (line[p + strlen("pragma")] == ' ' || line[p + strlen("pragma")] == '\t')))
    {
        size_t q = p + strlen("pragma");
        while (q < len && (line[q] == ' ' || line[q] == '\t')) q += 1u;
        if ((SaPrefixAt(line + q, len - q, "message") && (q + strlen("message") == len || !SaIsIdentChar((unsigned char)line[q + strlen("message")]))) ||
            (SaPrefixAt(line + q, len - q, "comment") && (q + strlen("comment") == len || !SaIsIdentChar((unsigned char)line[q + strlen("comment")]))))
        {
            printf("FAIL %s:%zu: forbidden directive #pragma\n", rel, line_no);
            fails += 1u;
        }
    }
    else if (check_includes && SaPrefixAt(line + p, len - p, "include") && (p + strlen("include") < len && (line[p + strlen("include")] == ' ' || line[p + strlen("include")] == '\t')))
    {
        size_t q = p + strlen("include");
        while (q < len && (line[q] == ' ' || line[q] == '\t')) q += 1u;
        if (q < len && line[q] == '"')
        {
            size_t end = q + 1u;
            while (end < len && line[end] != '"') end += 1u;
            if (end < len)
            {
                char target[SA_PATH_CAP];
                size_t tlen = end - (q + 1u);
                if (tlen < sizeof(target))
                {
                    memcpy(target, line + q + 1u, tlen);
                    target[tlen] = '\0';
                    if (!SaHasAnySuffix(target, SA_SOURCE_SUFFIXES, sizeof(SA_SOURCE_SUFFIXES) / sizeof(SA_SOURCE_SUFFIXES[0])))
                    {
                        printf("FAIL %s:%zu: include of non-source file %s\n", rel, line_no, target);
                        fails += 1u;
                    }
                }
            }
        }
    }
    return fails;
}

static size_t SaScanSourceBuffer(const char *rel, const char *raw, size_t raw_len, size_t line_base, bool full_checks)
{
    char *spliced = (char *)malloc(raw_len + 1u);
    size_t *line_map = (size_t *)malloc((raw_len + 1u) * sizeof(*line_map));
    char *blanked = full_checks ? (char *)malloc(raw_len + 1u) : 0;
    size_t slen = 0u;
    size_t i = 0u;
    size_t cur_line = line_base;
    size_t fails = 0u;
    size_t pos = 0u;
    size_t blen = 0u;

    if (spliced == 0 || line_map == 0 || (full_checks && blanked == 0))
    {
        free(spliced);
        free(line_map);
        free(blanked);
        return 1u;
    }

    while (i < raw_len)
    {
        if (raw[i] == '\r' && i + 1u < raw_len && raw[i + 1u] == '\n')
        {
            i += 1u;
            continue;
        }
        if (raw[i] == '\\' && i + 1u < raw_len && raw[i + 1u] == '\n')
        {
            cur_line += 1u;
            i += 2u;
            continue;
        }
        spliced[slen] = raw[i];
        line_map[slen] = cur_line;
        if (raw[i] == '\n')
        {
            cur_line += 1u;
        }
        slen += 1u;
        i += 1u;
    }
    spliced[slen] = '\0';
    line_map[slen] = cur_line;

    while (pos < slen)
    {
        char ch = spliced[pos];
        if (ch == '/' && pos + 1u < slen && spliced[pos + 1u] == '/')
        {
            printf("FAIL %s:%zu: comment\n", rel, line_map[pos]);
            fails += 1u;
            if (blanked != 0) blanked[blen++] = ' ';
            pos += 2u;
            while (pos < slen && spliced[pos] != '\n') pos += 1u;
            continue;
        }
        if (ch == '/' && pos + 1u < slen && spliced[pos + 1u] == '*')
        {
            size_t start_line = line_map[pos];
            bool closed = false;
            pos += 2u;
            if (blanked != 0) blanked[blen++] = ' ';
            while (pos + 1u < slen)
            {
                if (spliced[pos] == '\n' && blanked != 0) blanked[blen++] = '\n';
                if (spliced[pos] == '*' && spliced[pos + 1u] == '/')
                {
                    pos += 2u;
                    closed = true;
                    break;
                }
                pos += 1u;
            }
            if (!closed)
            {
                printf("FAIL %s:%zu: unterminated block comment\n", rel, start_line);
                fails += 1u;
                break;
            }
            printf("FAIL %s:%zu: comment\n", rel, start_line);
            fails += 1u;
            continue;
        }
        if (ch == '"')
        {
            if (SaIsRawPrefix(spliced, pos))
            {
                size_t dstart = pos + 1u;
                size_t dend = dstart;
                char delim[24];
                size_t dlen;
                bool found_end = false;
                while (dend < slen && spliced[dend] != '(' && spliced[dend] != ')' &&
                       spliced[dend] != '\\' && spliced[dend] != '"' && !isspace((unsigned char)spliced[dend]))
                {
                    dend += 1u;
                }
                dlen = dend - dstart;
                if (dend >= slen || spliced[dend] != '(' || dlen > 16u)
                {
                    printf("FAIL %s:%zu: invalid raw string literal\n", rel, line_map[pos]);
                    fails += 1u;
                    break;
                }
                delim[0] = ')';
                if (dlen > 0u) memcpy(delim + 1u, spliced + dstart, dlen);
                delim[1u + dlen] = '"';
                delim[2u + dlen] = '\0';
                if (blanked != 0)
                {
                    while (pos <= dend) blanked[blen++] = spliced[pos++];
                }
                else
                {
                    pos = dend + 1u;
                }
                while (pos + dlen + 1u < slen)
                {
                    if (memcmp(spliced + pos, delim, dlen + 2u) == 0)
                    {
                        size_t k;
                        for (k = 0u; k < dlen + 2u; ++k)
                        {
                            if (blanked != 0) blanked[blen++] = spliced[pos];
                            pos += 1u;
                        }
                        found_end = true;
                        break;
                    }
                    if (blanked != 0) blanked[blen++] = spliced[pos];
                    pos += 1u;
                }
                if (!found_end)
                {
                    printf("FAIL %s:%zu: unterminated raw string literal\n", rel, line_map[dstart - 1u]);
                    fails += 1u;
                    break;
                }
                continue;
            }
            if (blanked != 0) blanked[blen++] = spliced[pos];
            pos += 1u;
            while (pos < slen && spliced[pos] != '"' && spliced[pos] != '\n')
            {
                if (spliced[pos] == '\\' && pos + 1u < slen && spliced[pos + 1u] != '\n')
                {
                    if (blanked != 0)
                    {
                        blanked[blen++] = spliced[pos];
                        blanked[blen++] = spliced[pos + 1u];
                    }
                    pos += 2u;
                    continue;
                }
                if (blanked != 0) blanked[blen++] = spliced[pos];
                pos += 1u;
            }
            if (pos >= slen || spliced[pos] != '"')
            {
                printf("FAIL %s:%zu: unterminated string literal\n", rel, line_map[pos > 0u ? pos - 1u : 0u]);
                fails += 1u;
                break;
            }
            if (blanked != 0) blanked[blen++] = spliced[pos];
            pos += 1u;
            continue;
        }
        if (ch == '\'')
        {
            if (SaIsDigitSep(spliced, pos))
            {
                if (blanked != 0) blanked[blen++] = spliced[pos];
                pos += 1u;
                continue;
            }
            if (blanked != 0) blanked[blen++] = spliced[pos];
            pos += 1u;
            while (pos < slen && spliced[pos] != '\'' && spliced[pos] != '\n')
            {
                if (spliced[pos] == '\\' && pos + 1u < slen && spliced[pos + 1u] != '\n')
                {
                    if (blanked != 0)
                    {
                        blanked[blen++] = spliced[pos];
                        blanked[blen++] = spliced[pos + 1u];
                    }
                    pos += 2u;
                    continue;
                }
                if (blanked != 0) blanked[blen++] = spliced[pos];
                pos += 1u;
            }
            if (pos >= slen || spliced[pos] != '\'')
            {
                printf("FAIL %s:%zu: unterminated character literal\n", rel, line_map[pos > 0u ? pos - 1u : 0u]);
                fails += 1u;
                break;
            }
            if (blanked != 0) blanked[blen++] = spliced[pos];
            pos += 1u;
            continue;
        }
        if (blanked != 0) blanked[blen++] = ch;
        pos += 1u;
    }

    if (full_checks && blanked != 0)
    {
        size_t lstart = 0u;
        size_t lno = line_base;
        size_t j;
        blanked[blen] = '\0';
        for (j = 0u; j <= blen; ++j)
        {
            if (j == blen || blanked[j] == '\n')
            {
                fails += SaCheckDirectiveLine(blanked + lstart, j - lstart, rel, lno, true);
                lstart = j + 1u;
                lno += 1u;
            }
        }
    }

    free(spliced);
    free(line_map);
    free(blanked);
    return fails;
}

static size_t SaScanMakefile(const char *rel, const char *raw, size_t raw_len)
{
    size_t i = 0u;
    size_t line_no = 1u;
    size_t fails = 0u;
    while (i < raw_len)
    {
        size_t start = i;
        size_t p;
        while (i < raw_len && raw[i] != '\n') i += 1u;
        p = start;
        while (p < i && (raw[p] == ' ' || raw[p] == '\t')) p += 1u;
        if (p < i && raw[p] == '#')
        {
            printf("FAIL %s:%zu: comment\n", rel, line_no);
            fails += 1u;
        }
        if (i < raw_len && raw[i] == '\n') i += 1u;
        line_no += 1u;
    }
    return fails;
}

static bool SaIsShellShebang(const char *raw, size_t raw_len)
{
    size_t end = 0u;
    size_t p;
    if (raw_len < 4u || raw[0] != '#' || raw[1] != '!')
    {
        return false;
    }
    while (end < raw_len && raw[end] != '\n') end += 1u;
    for (p = 2u; p + 2u <= end; ++p)
    {
        if (raw[p - 1u] == '/' || raw[p - 1u] == ' ')
        {
            size_t rem = end - p;
            size_t sh_len = 0u;
            if (SaPrefixAt(raw + p, rem, "bash")) sh_len = strlen("bash");
            else if (SaPrefixAt(raw + p, rem, "dash")) sh_len = strlen("dash");
            else if (SaPrefixAt(raw + p, rem, "zsh")) sh_len = strlen("zsh");
            else if (SaPrefixAt(raw + p, rem, "sh")) sh_len = strlen("sh");
            if (sh_len > 0u && (p + sh_len == end || raw[p + sh_len] == ' ' || raw[p + sh_len] == '\t' || raw[p + sh_len] == '\r'))
            {
                return true;
            }
        }
    }
    return false;
}

static bool SaExtractHeredocTag(const char *line, size_t len, bool *strip_tabs, char *tag, size_t tag_cap, bool *is_source_target)
{
    const char *redir = strstr(line, "<<");
    const char *gt;
    size_t pos;
    size_t tlen = 0u;
    char quote = '\0';
    char target[SA_PATH_CAP];
    size_t gt_len = 0u;

    *strip_tabs = false;
    *is_source_target = false;
    if (redir == 0 || (size_t)(redir - line) >= len)
    {
        return false;
    }
    gt = strchr(line, '>');
    if (gt == 0 || (size_t)(gt - line) >= len)
    {
        return false;
    }
    pos = (size_t)(gt - line) + 1u;
    while (pos < len && (line[pos] == ' ' || line[pos] == '\t' || line[pos] == '"')) pos += 1u;
    while (pos < len && line[pos] != ' ' && line[pos] != '\t' && line[pos] != '"' &&
           line[pos] != '<' && line[pos] != '>' && line[pos] != '|' && line[pos] != ';' && line[pos] != '&')
    {
        if (gt_len + 1u < sizeof(target)) target[gt_len++] = line[pos];
        pos += 1u;
    }
    target[gt_len] = '\0';
    if (!SaHasAnySuffix(target, SA_SOURCE_SUFFIXES, sizeof(SA_SOURCE_SUFFIXES) / sizeof(SA_SOURCE_SUFFIXES[0])))
    {
        return false;
    }
    pos = (size_t)(redir - line) + 2u;
    if (pos < len && line[pos] == '-')
    {
        *strip_tabs = true;
        pos += 1u;
    }
    while (pos < len && (line[pos] == ' ' || line[pos] == '\t')) pos += 1u;
    if (pos < len && (line[pos] == '\'' || line[pos] == '"'))
    {
        quote = line[pos++];
    }
    while (pos < len && SaIsIdentChar((unsigned char)line[pos]))
    {
        if (tlen + 1u < tag_cap) tag[tlen++] = line[pos];
        pos += 1u;
    }
    tag[tlen] = '\0';
    if (tlen == 0u || (quote != '\0' && (pos >= len || line[pos] != quote)))
    {
        return false;
    }
    *is_source_target = true;
    return true;
}

static size_t SaScanShell(const char *rel, const char *raw, size_t raw_len)
{
    size_t i = 0u;
    size_t line_no = 1u;
    size_t fails = 0u;
    while (i < raw_len)
    {
        size_t lstart = i;
        size_t lend;
        char line_copy[SA_PATH_CAP];
        size_t clen;
        bool strip_tabs = false;
        bool is_src = false;
        char tag[SA_IDENT_CAP];

        while (i < raw_len && raw[i] != '\n') i += 1u;
        lend = i;
        if (i < raw_len && raw[i] == '\n') i += 1u;
        clen = lend - lstart;
        if (clen >= sizeof(line_copy)) clen = sizeof(line_copy) - 1u;
        memcpy(line_copy, raw + lstart, clen);
        line_copy[clen] = '\0';
        if (SaExtractHeredocTag(line_copy, clen, &strip_tabs, tag, sizeof(tag), &is_src) && is_src)
        {
            size_t body_start = i;
            size_t body_line = line_no + 1u;
            size_t body_end = i;
            bool closed = false;
            size_t cur_l = body_line;
            while (i < raw_len)
            {
                size_t ls = i;
                size_t le;
                size_t p;
                while (i < raw_len && raw[i] != '\n') i += 1u;
                le = i;
                if (i < raw_len && raw[i] == '\n') i += 1u;
                p = ls;
                if (strip_tabs)
                {
                    while (p < le && raw[p] == '\t') p += 1u;
                }
                if (le > p && raw[le - 1u] == '\r') le -= 1u;
                if (le - p == strlen(tag) && memcmp(raw + p, tag, le - p) == 0)
                {
                    body_end = ls;
                    closed = true;
                    line_no = cur_l + 1u;
                    break;
                }
                cur_l += 1u;
            }
            if (!closed)
            {
                printf("FAIL %s:%zu: unterminated heredoc %s\n", rel, line_no, tag);
                fails += 1u;
                break;
            }
            fails += SaScanSourceBuffer(rel, raw + body_start, body_end - body_start, body_line, false);
            continue;
        }
        line_no += 1u;
    }
    return fails;
}

static bool SaJoinPath(char *dst, size_t cap, const char *a, const char *b, size_t *fails)
{
    int n = (a[0] == '\0') ? snprintf(dst, cap, "%s", b) : (b[0] == '\0' ? snprintf(dst, cap, "%s", a) : snprintf(dst, cap, "%s/%s", a, b));
    if (n >= 0 && (size_t)n < cap) return true;
    printf("FAIL path overflow: %.64s/%.64s\n", a, b);
    if (fails != 0) *fails += 1u;
    return false;
}

static void SaWalkComments(const char *root, const char *rel_dir, size_t *source_count, size_t *shell_count, size_t *make_count, size_t *total_fails)
{
    char full_dir[SA_PATH_CAP];
    DIR *dir;
    struct dirent *ent;

    if (!SaJoinPath(full_dir, sizeof(full_dir), root, rel_dir, total_fails)) return;
    dir = opendir(full_dir);
    if (dir == 0) return;
    while ((ent = readdir(dir)) != 0)
    {
        char rel[SA_PATH_CAP];
        char full[SA_PATH_CAP * 2u];
        struct stat st;
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        if (strcmp(ent->d_name, ".git") == 0 || strcmp(ent->d_name, ".claude") == 0 ||
            strcmp(ent->d_name, "__pycache__") == 0 ||
            strcmp(ent->d_name, ".agents") == 0 || strcmp(ent->d_name, ".lane_cache") == 0) continue;
        if (rel_dir[0] == '\0' && (strcmp(ent->d_name, "tests") == 0 || strcmp(ent->d_name, "build") == 0)) continue;
        if (!SaJoinPath(rel, sizeof(rel), rel_dir, ent->d_name, total_fails) ||
            !SaJoinPath(full, sizeof(full), root, rel, total_fails)) continue;
        if (lstat(full, &st) != 0) continue;
        if (S_ISDIR(st.st_mode))
        {
            SaWalkComments(root, rel, source_count, shell_count, make_count, total_fails);
        }
        else if (S_ISREG(st.st_mode))
        {
            const char *base = ent->d_name;
            bool is_make = (strcmp(base, "Makefile") == 0 || strcmp(base, "GNUmakefile") == 0 || SaEndsWith(rel, ".mk"));
            bool is_src = SaHasAnySuffix(rel, SA_SOURCE_SUFFIXES, sizeof(SA_SOURCE_SUFFIXES) / sizeof(SA_SOURCE_SUFFIXES[0]));
            bool is_sh_ext = SaEndsWith(rel, ".sh") || SaEndsWith(rel, ".bash");
            bool has_dot = strchr(base, '.') != 0;
            SaBuf buf;

            if (!is_make && !is_src && !is_sh_ext && has_dot) continue;
            if (!SaReadFile(full, &buf)) continue;
            if (is_make)
            {
                *make_count += 1u;
                *total_fails += SaScanMakefile(rel, buf.data, buf.len);
            }
            else if (is_src)
            {
                *source_count += 1u;
                *total_fails += SaScanSourceBuffer(rel, buf.data, buf.len, 1u, true);
            }
            else if (is_sh_ext || (!has_dot && SaIsShellShebang(buf.data, buf.len)))
            {
                *shell_count += 1u;
                *total_fails += SaScanShell(rel, buf.data, buf.len);
            }
            free(buf.data);
        }
    }
    (void)closedir(dir);
}

static int SaCmdComments(const char *root)
{
    size_t source_count = 0u;
    size_t shell_count = 0u;
    size_t make_count = 0u;
    size_t total_fails = 0u;

    SaWalkComments(root, "", &source_count, &shell_count, &make_count, &total_fails);
    printf("source files checked %zu, shell files checked %zu, makefiles checked %zu\n",
        source_count, shell_count, make_count);
    if (total_fails > 0u)
    {
        printf("FAIL (%zu)\n", total_fails);
        return 1;
    }
    printf("PASS no comments in C, C++, CUDA, shell or make sources outside tests\n");
    return 0;
}

static bool SaMatchGuardLine(const char *line, size_t len, char *macro_out, size_t cap)
{
    size_t p = 0u;
    size_t mlen = 0u;
    while (p < len && isspace((unsigned char)line[p])) p += 1u;
    if (p >= len || line[p] != '#') return false;
    p += 1u;
    while (p < len && isspace((unsigned char)line[p])) p += 1u;
    if (SaPrefixAt(line + p, len - p, "ifndef") && p + strlen("ifndef") < len && isspace((unsigned char)line[p + strlen("ifndef")]))
    {
        p += strlen("ifndef");
        while (p < len && isspace((unsigned char)line[p])) p += 1u;
        while (p < len && SaIsIdentChar((unsigned char)line[p]))
        {
            if (mlen + 1u < cap) macro_out[mlen++] = line[p];
            p += 1u;
        }
        while (p < len && isspace((unsigned char)line[p])) p += 1u;
        macro_out[mlen] = '\0';
        return mlen > 0u && p == len;
    }
    if (SaPrefixAt(line + p, len - p, "if") && p + strlen("if") < len && isspace((unsigned char)line[p + strlen("if")]))
    {
        p += strlen("if");
        while (p < len && isspace((unsigned char)line[p])) p += 1u;
        if (p >= len || line[p] != '!') return false;
        p += 1u;
        while (p < len && isspace((unsigned char)line[p])) p += 1u;
        if (!SaPrefixAt(line + p, len - p, "defined")) return false;
        p += strlen("defined");
        while (p < len && isspace((unsigned char)line[p])) p += 1u;
        if (p >= len || line[p] != '(') return false;
        p += 1u;
        while (p < len && isspace((unsigned char)line[p])) p += 1u;
        while (p < len && SaIsIdentChar((unsigned char)line[p]))
        {
            if (mlen + 1u < cap) macro_out[mlen++] = line[p];
            p += 1u;
        }
        while (p < len && isspace((unsigned char)line[p])) p += 1u;
        if (p >= len || line[p] != ')') return false;
        p += 1u;
        while (p < len && isspace((unsigned char)line[p])) p += 1u;
        macro_out[mlen] = '\0';
        return mlen > 0u && p == len;
    }
    return false;
}

static bool SaMatchDefineLine(const char *line, size_t len, char *macro_out, size_t cap)
{
    size_t p = 0u;
    size_t mlen = 0u;
    while (p < len && isspace((unsigned char)line[p])) p += 1u;
    if (p >= len || line[p] != '#') return false;
    p += 1u;
    while (p < len && isspace((unsigned char)line[p])) p += 1u;
    if (!SaPrefixAt(line + p, len - p, "define") || p + strlen("define") >= len || !isspace((unsigned char)line[p + strlen("define")])) return false;
    p += strlen("define");
    while (p < len && isspace((unsigned char)line[p])) p += 1u;
    while (p < len && SaIsIdentChar((unsigned char)line[p]))
    {
        if (mlen + 1u < cap) macro_out[mlen++] = line[p];
        p += 1u;
    }
    if (mlen == 0u || p >= len || !isspace((unsigned char)line[p])) return false;
    while (p < len && isspace((unsigned char)line[p])) p += 1u;
    macro_out[mlen] = '\0';
    return p < len;
}

static void SaWalkDefaults(const char *root, const char *rel_dir, size_t *files_checked, size_t *fails)
{
    char full_dir[SA_PATH_CAP];
    DIR *dir;
    struct dirent *ent;

    if (!SaJoinPath(full_dir, sizeof(full_dir), root, rel_dir, fails)) return;
    dir = opendir(full_dir);
    if (dir == 0) return;
    while ((ent = readdir(dir)) != 0)
    {
        char child_rel[SA_PATH_CAP];
        char child_full[SA_PATH_CAP * 2u];
        struct stat st;
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        if (rel_dir[0] == '\0' &&
            (strcmp(ent->d_name, "build") == 0 || strcmp(ent->d_name, ".git") == 0 ||
             strcmp(ent->d_name, ".claude") == 0 || strcmp(ent->d_name, "tests") == 0)) continue;
        if (!SaJoinPath(child_rel, sizeof(child_rel), rel_dir, ent->d_name, fails) ||
            !SaJoinPath(child_full, sizeof(child_full), root, child_rel, fails)) continue;
        if (lstat(child_full, &st) != 0) continue;
        if (S_ISDIR(st.st_mode))
        {
            SaWalkDefaults(root, child_rel, files_checked, fails);
        }
        else if (S_ISREG(st.st_mode) &&
                 SaHasAnySuffix(ent->d_name, SA_DEFAULT_SUFFIXES, sizeof(SA_DEFAULT_SUFFIXES) / sizeof(SA_DEFAULT_SUFFIXES[0])))
        {
            SaBuf buf;
            if (SaReadFile(child_full, &buf))
            {
                size_t i = 0u;
                char prev_guard[SA_IDENT_CAP];
                bool has_prev = false;
                size_t line_no = 1u;
                *files_checked += 1u;
                prev_guard[0] = '\0';
                while (i < buf.len)
                {
                    size_t ls = i;
                    size_t le;
                    char macro[SA_IDENT_CAP];
                    while (i < buf.len && buf.data[i] != '\n') i += 1u;
                    le = i;
                    if (le > ls && buf.data[le - 1u] == '\r') le -= 1u;
                    if (has_prev && SaMatchDefineLine(buf.data + ls, le - ls, macro, sizeof(macro)) &&
                        strcmp(macro, prev_guard) == 0 &&
                        !SaInList(macro, SA_PLATFORM_SHIMS, sizeof(SA_PLATFORM_SHIMS) / sizeof(SA_PLATFORM_SHIMS[0])))
                    {
                        printf("FAIL %s:%zu: build default macro %s\n", child_rel, line_no, macro);
                        *fails += 1u;
                    }
                    has_prev = SaMatchGuardLine(buf.data + ls, le - ls, prev_guard, sizeof(prev_guard));
                    if (i < buf.len && buf.data[i] == '\n') i += 1u;
                    line_no += 1u;
                }
                free(buf.data);
            }
        }
    }
    (void)closedir(dir);
}

static int SaCmdDefaults(const char *root)
{
    size_t checked = 0u;
    size_t fails = 0u;
    SaWalkDefaults(root, "", &checked, &fails);
    if (fails > 0u)
    {
        printf("FAIL defaults: %zu violations across %zu files\n", fails, checked);
        return 1;
    }
    printf("PASS no build defaults (%zu files checked)\n", checked);
    return 0;
}

typedef struct SaSizeCounts
{
    uint64_t inference;
    uint64_t vendor;
    uint64_t skl2;
    uint64_t tools;
} SaSizeCounts;

static uint64_t SaCountFileLines(const char *path, size_t *fails)
{
    int fd = open(path, O_RDONLY);
    uint8_t chunk[32768];
    uint64_t lines = 0u;
    bool non_empty = false;
    uint8_t last = '\n';
    if (fd < 0) { if (fails != 0) *fails += 1u; return 0u; }
    for (;;)
    {
        ssize_t n = read(fd, chunk, sizeof(chunk));
        ssize_t i;
        if (n < 0)
        {
            if (errno == EINTR) continue;
            if (fails != 0) *fails += 1u;
            break;
        }
        if (n == 0) break;
        non_empty = true;
        for (i = 0; i < n; ++i)
        {
            if (chunk[i] == '\n') lines += 1u;
        }
        last = chunk[n - 1];
    }
    (void)close(fd);
    if (non_empty && last != '\n') lines += 1u;
    return lines;
}

static void SaWalkSize(const char *root, const char *rel_dir, SaSizeCounts *counts, size_t *fails)
{
    char full_dir[SA_PATH_CAP];
    DIR *dir;
    struct dirent *ent;

    if (!SaJoinPath(full_dir, sizeof(full_dir), root, rel_dir, fails)) return;
    dir = opendir(full_dir);
    if (dir == 0) return;
    while ((ent = readdir(dir)) != 0)
    {
        char child_rel[SA_PATH_CAP];
        char child_full[SA_PATH_CAP * 2u];
        struct stat st;
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        if (SaInList(ent->d_name, SA_SIZE_EXCLUDED, sizeof(SA_SIZE_EXCLUDED) / sizeof(SA_SIZE_EXCLUDED[0]))) continue;
        if (!SaJoinPath(child_rel, sizeof(child_rel), rel_dir, ent->d_name, fails) ||
            !SaJoinPath(child_full, sizeof(child_full), root, child_rel, fails)) continue;
        if (lstat(child_full, &st) != 0) continue;
        if (S_ISDIR(st.st_mode))
        {
            SaWalkSize(root, child_rel, counts, fails);
        }
        else if (S_ISREG(st.st_mode) &&
                 (strcmp(ent->d_name, "Makefile") == 0 ||
                  SaHasAnySuffix(ent->d_name, SA_SIZE_SUFFIXES, sizeof(SA_SIZE_SUFFIXES) / sizeof(SA_SIZE_SUFFIXES[0]))))
        {
            uint64_t n = SaCountFileLines(child_full, fails);
            if (strncmp(child_rel, "skl2/", strlen("skl2/")) == 0) counts->skl2 += n;
            else if (strncmp(child_rel, "tools/", strlen("tools/")) == 0) counts->tools += n;
            else if (strncmp(child_rel, "runtime/device/nvrm/vendor/", strlen("runtime/device/nvrm/vendor/")) == 0) counts->vendor += n;
            else counts->inference += n;
        }
    }
    (void)closedir(dir);
}

static int SaCmdSize(const char *root)
{
    SaSizeCounts c;
    size_t fails = 0u;
    uint64_t total;
    memset(&c, 0, sizeof(c));
    SaWalkSize(root, "", &c, &fails);
    total = c.inference + c.skl2 + c.tools;
    printf("inference lines: %llu\n", (unsigned long long)c.inference);
    printf("vendor lines:    %llu\n", (unsigned long long)c.vendor);
    printf("skl2 lines:      %llu\n", (unsigned long long)c.skl2);
    printf("tools lines:     %llu\n", (unsigned long long)c.tools);
    printf("total non-test authored lines: %llu\n", (unsigned long long)total);
    return fails > 0u ? 1 : 0;
}

typedef struct SaNormLine
{
    uint64_t hash;
    bool informative;
} SaNormLine;

typedef struct SaFunc
{
    char *file;
    char *name;
    uint32_t start_line;
    uint32_t end_line;
    SaNormLine *lines;
    uint32_t line_count;
} SaFunc;

typedef struct SaWinOcc
{
    uint32_t fn_idx;
    uint32_t offset;
} SaWinOcc;

typedef struct SaWinBucket
{
    uint64_t hash;
    uint32_t count;
    uint32_t cap;
    SaWinOcc *occ;
} SaWinBucket;

typedef struct SaSeed
{
    uint32_t a_off;
    uint32_t b_off;
} SaSeed;

typedef struct SaPairBucket
{
    uint64_t key;
    uint32_t count;
    uint32_t cap;
    SaSeed *seeds;
} SaPairBucket;

typedef struct SaDupHit
{
    uint32_t fn_a;
    uint32_t fn_b;
    uint32_t a_start;
    uint32_t a_end;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t matched;
} SaDupHit;

static uint64_t SaFnv1a(const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ull;
    size_t i;
    for (i = 0u; i < len; ++i)
    {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h == 0u ? 1u : h;
}

static char *SaDupStr(const char *s, size_t n)
{
    char *out = (char *)malloc(n + 1u);
    if (out != 0)
    {
        memcpy(out, s, n);
        out[n] = '\0';
    }
    return out;
}

static SaNormLine SaNormalizeCodeLine(const char *s, size_t len)
{
    char norm[2048];
    size_t nlen = 0u;
    size_t i = 0u;
    SaNormLine res;

    while (i < len)
    {
        unsigned char c = (unsigned char)s[i];
        if (isspace(c))
        {
            i += 1u;
            continue;
        }
        if (nlen > 0u && nlen + 2u < sizeof(norm)) norm[nlen++] = ' ';
        if (isalpha(c) || c == '_')
        {
            size_t start = i;
            char word[SA_IDENT_CAP];
            size_t wlen;
            while (i < len && SaIsIdentChar((unsigned char)s[i])) i += 1u;
            wlen = i - start;
            if (wlen < sizeof(word))
            {
                memcpy(word, s + start, wlen);
                word[wlen] = '\0';
                if (SaInList(word, SA_C_KEYWORDS, sizeof(SA_C_KEYWORDS) / sizeof(SA_C_KEYWORDS[0])))
                {
                    if (nlen + wlen < sizeof(norm))
                    {
                        memcpy(norm + nlen, word, wlen);
                        nlen += wlen;
                    }
                    continue;
                }
            }
            if (nlen + 1u < sizeof(norm)) norm[nlen++] = 'I';
        }
        else if (isdigit(c))
        {
            while (i < len && (isalnum((unsigned char)s[i]) || s[i] == '.')) i += 1u;
            if (nlen + 1u < sizeof(norm)) norm[nlen++] = 'N';
        }
        else if (c == '"' || c == '\'')
        {
            char q = (char)c;
            i += 1u;
            while (i < len && s[i] != q)
            {
                if (s[i] == '\\' && i + 1u < len) i += 2u;
                else i += 1u;
            }
            if (i < len) i += 1u;
            if (nlen + 1u < sizeof(norm)) norm[nlen++] = 'S';
        }
        else
        {
            if (nlen + 1u < sizeof(norm)) norm[nlen++] = (char)c;
            i += 1u;
        }
    }
    norm[nlen] = '\0';
    res.hash = SaFnv1a(norm, nlen);
    res.informative = (nlen > 2u &&
        strcmp(norm, "{") != 0 && strcmp(norm, "}") != 0 &&
        strcmp(norm, "} ;") != 0 && strcmp(norm, "else") != 0 &&
        strcmp(norm, "break ;") != 0 && strcmp(norm, "return ;") != 0);
    return res;
}

static bool SaExtractSigName(const char *line, size_t len, char *out, size_t cap)
{
    const char *lp = (const char *)memchr(line, '(', len);
    size_t limit = lp != 0 ? (size_t)(lp - line) : len;
    size_t i = limit;
    size_t wend;
    size_t wstart;
    size_t wlen;

    while (i > 0u && !SaIsIdentChar((unsigned char)line[i - 1u])) i -= 1u;
    wend = i;
    while (i > 0u && SaIsIdentChar((unsigned char)line[i - 1u])) i -= 1u;
    wstart = i;
    wlen = wend - wstart;
    if (wlen == 0u || wlen >= cap || isdigit((unsigned char)line[wstart])) return false;
    memcpy(out, line + wstart, wlen);
    out[wlen] = '\0';
    return !SaInList(out, SA_NON_FUNC_NAMES, sizeof(SA_NON_FUNC_NAMES) / sizeof(SA_NON_FUNC_NAMES[0]));
}

static int SaCountCharDiff(const char *s, size_t len, char open_ch, char close_ch)
{
    int net = 0;
    size_t i;
    bool in_str = false;
    char q = '\0';
    for (i = 0u; i < len; ++i)
    {
        if (in_str)
        {
            if (s[i] == '\\' && i + 1u < len) { i += 1u; continue; }
            if (s[i] == q) in_str = false;
            continue;
        }
        if (s[i] == '"' || s[i] == '\'') { in_str = true; q = s[i]; continue; }
        if (s[i] == open_ch) net += 1;
        else if (s[i] == close_ch) net -= 1;
    }
    return net;
}

static void SaExtractFuncsFromFile(const char *rel, const char *full, SaFunc **funcs, size_t *fn_count, size_t *fn_cap)
{
    SaBuf buf;
    char *stripped;
    size_t i = 0u;
    bool in_block = false;
    size_t pos = 0u;
    int depth = 0;
    int paren = 0;
    bool in_sig = false;
    uint32_t start_line = 0u;
    char sig_name[SA_IDENT_CAP];
    SaNormLine *body = 0;
    uint32_t body_len = 0u;
    uint32_t body_cap = 0u;
    uint32_t line_idx = 0u;

    if (!SaReadFile(full, &buf)) return;
    stripped = (char *)malloc(buf.len + 1u);
    if (stripped == 0) { free(buf.data); return; }

    while (i < buf.len)
    {
        if (in_block)
        {
            if (buf.data[i] == '\n') stripped[pos++] = '\n';
            if (i + 1u < buf.len && buf.data[i] == '*' && buf.data[i + 1u] == '/')
            {
                in_block = false;
                i += 2u;
            }
            else i += 1u;
            continue;
        }
        if (i + 1u < buf.len && buf.data[i] == '/' && buf.data[i + 1u] == '*')
        {
            in_block = true;
            i += 2u;
            continue;
        }
        if (i + 1u < buf.len && buf.data[i] == '/' && buf.data[i + 1u] == '/')
        {
            while (i < buf.len && buf.data[i] != '\n') i += 1u;
            continue;
        }
        stripped[pos++] = buf.data[i++];
    }
    stripped[pos] = '\0';
    free(buf.data);

    i = 0u;
    sig_name[0] = '\0';
    while (i < pos)
    {
        size_t ls = i;
        size_t le;
        size_t t;
        while (i < pos && stripped[i] != '\n') i += 1u;
        le = i;
        if (i < pos && stripped[i] == '\n') i += 1u;
        t = ls;
        while (t < le && isspace((unsigned char)stripped[t])) t += 1u;

        if (depth == 0 && !in_sig)
        {
            if (t < le && stripped[t] != '#' && stripped[t] != '}' && stripped[t] != '{' && stripped[t] != ')' &&
                memchr(stripped + t, '(', le - t) != 0 &&
                SaExtractSigName(stripped + t, le - t, sig_name, sizeof(sig_name)))
            {
                in_sig = true;
                body_len = 0u;
                paren = SaCountCharDiff(stripped + t, le - t, '(', ')');
                if (paren <= 0)
                {
                    if (memchr(stripped + t, '{', le - t) != 0)
                    {
                        start_line = line_idx;
                        depth = SaCountCharDiff(stripped + t, le - t, '{', '}');
                        if (depth <= 0)
                        {
                            in_sig = false;
                            depth = 0;
                        }
                    }
                    else if (memchr(stripped + t, ';', le - t) != 0)
                    {
                        in_sig = false;
                    }
                }
            }
        }
        else if (depth > 0)
        {
            if (body_len == body_cap)
            {
                uint32_t nc = body_cap == 0u ? 64u : body_cap * 2u;
                SaNormLine *grown = (SaNormLine *)realloc(body, (size_t)nc * sizeof(*grown));
                if (grown != 0) { body = grown; body_cap = nc; }
            }
            if (body_len < body_cap)
            {
                body[body_len++] = SaNormalizeCodeLine(stripped + ls, le - ls);
            }
            depth += SaCountCharDiff(stripped + ls, le - ls, '{', '}');
            if (depth <= 0)
            {
                if (body_len >= SA_DUP_WINDOW)
                {
                    if (*fn_count == *fn_cap)
                    {
                        size_t nc = *fn_cap == 0u ? 256u : *fn_cap * 2u;
                        SaFunc *grown = (SaFunc *)realloc(*funcs, nc * sizeof(*grown));
                        if (grown != 0) { *funcs = grown; *fn_cap = nc; }
                    }
                    if (*fn_count < *fn_cap)
                    {
                        SaFunc *f = &(*funcs)[(*fn_count)++];
                        f->file = SaDupStr(rel, strlen(rel));
                        f->name = SaDupStr(sig_name, strlen(sig_name));
                        f->start_line = start_line;
                        f->end_line = line_idx;
                        f->lines = (SaNormLine *)malloc((size_t)body_len * sizeof(*f->lines));
                        if (f->lines != 0) memcpy(f->lines, body, (size_t)body_len * sizeof(*f->lines));
                        f->line_count = f->lines != 0 ? body_len : 0u;
                    }
                }
                body_len = 0u;
                in_sig = false;
                depth = 0;
            }
        }
        else
        {
            paren += SaCountCharDiff(stripped + t, le - t, '(', ')');
            if (paren <= 0)
            {
                if (memchr(stripped + t, '{', le - t) != 0)
                {
                    start_line = line_idx;
                    depth = SaCountCharDiff(stripped + t, le - t, '{', '}');
                    if (depth <= 0) { in_sig = false; depth = 0; }
                }
                else if (memchr(stripped + t, ';', le - t) != 0 || memchr(stripped + t, '}', le - t) != 0)
                {
                    in_sig = false;
                }
            }
        }
        line_idx += 1u;
    }
    free(body);
    free(stripped);
}

static void SaWalkDup(const char *root, const char *rel_dir, SaFunc **funcs, size_t *fn_count, size_t *fn_cap, size_t *files_scanned, size_t *fails)
{
    char full_dir[SA_PATH_CAP];
    DIR *dir;
    struct dirent *ent;

    if (!SaJoinPath(full_dir, sizeof(full_dir), root, rel_dir, fails)) return;
    dir = opendir(full_dir);
    if (dir == 0) return;
    while ((ent = readdir(dir)) != 0)
    {
        char child_rel[SA_PATH_CAP];
        char child_full[SA_PATH_CAP * 2u];
        struct stat st;
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        if (strcmp(ent->d_name, "vendor") == 0 || strcmp(ent->d_name, "tests") == 0 || strcmp(ent->d_name, "build") == 0) continue;
        if (!SaJoinPath(child_rel, sizeof(child_rel), rel_dir, ent->d_name, fails) ||
            !SaJoinPath(child_full, sizeof(child_full), root, child_rel, fails)) continue;
        if (lstat(child_full, &st) != 0) continue;
        if (S_ISDIR(st.st_mode))
        {
            SaWalkDup(root, child_rel, funcs, fn_count, fn_cap, files_scanned, fails);
        }
        else if (S_ISREG(st.st_mode) &&
                 SaHasAnySuffix(ent->d_name, SA_DUP_SUFFIXES, sizeof(SA_DUP_SUFFIXES) / sizeof(SA_DUP_SUFFIXES[0])))
        {
            *files_scanned += 1u;
            SaExtractFuncsFromFile(child_rel, child_full, funcs, fn_count, fn_cap);
        }
    }
    (void)closedir(dir);
}

static int SaCmpSeed(const void *a, const void *b)
{
    const SaSeed *sa = (const SaSeed *)a;
    const SaSeed *sb = (const SaSeed *)b;
    int64_t da = (int64_t)sa->a_off - (int64_t)sa->b_off;
    int64_t db = (int64_t)sb->a_off - (int64_t)sb->b_off;
    if (da != db) return da < db ? -1 : 1;
    if (sa->a_off != sb->a_off) return sa->a_off < sb->a_off ? -1 : 1;
    if (sa->b_off != sb->b_off) return sa->b_off < sb->b_off ? -1 : 1;
    return 0;
}

static int SaCmpHit(const void *a, const void *b)
{
    const SaDupHit *ha = (const SaDupHit *)a;
    const SaDupHit *hb = (const SaDupHit *)b;
    if (ha->matched != hb->matched) return ha->matched > hb->matched ? -1 : 1;
    return ha->fn_a < hb->fn_a ? -1 : (ha->fn_a > hb->fn_a ? 1 : 0);
}

static void SaWinTableInsert(SaWinBucket **table, size_t *cap, size_t *used, uint64_t h, uint32_t fn_idx, uint32_t off)
{
    size_t mask;
    size_t idx;
    if ((*used + 1u) * 10u >= (*cap) * 7u)
    {
        size_t new_cap = (*cap == 0u) ? 16384u : (*cap * 2u);
        SaWinBucket *nt = (SaWinBucket *)calloc(new_cap, sizeof(*nt));
        size_t i;
        if (nt == 0) return;
        for (i = 0u; i < *cap; ++i)
        {
            if ((*table)[i].hash != 0u)
            {
                size_t j = (size_t)((*table)[i].hash & (uint64_t)(new_cap - 1u));
                while (nt[j].hash != 0u) j = (j + 1u) & (new_cap - 1u);
                nt[j] = (*table)[i];
            }
        }
        free(*table);
        *table = nt;
        *cap = new_cap;
    }
    mask = *cap - 1u;
    idx = (size_t)(h & (uint64_t)mask);
    while ((*table)[idx].hash != 0u && (*table)[idx].hash != h)
    {
        idx = (idx + 1u) & mask;
    }
    if ((*table)[idx].hash == 0u)
    {
        (*table)[idx].hash = h;
        *used += 1u;
    }
    if ((*table)[idx].count > SA_DUP_MAX_OCC)
    {
        return;
    }
    if ((*table)[idx].count == (*table)[idx].cap)
    {
        uint32_t nc = (*table)[idx].cap == 0u ? 4u : (*table)[idx].cap * 2u;
        SaWinOcc *grown = (SaWinOcc *)realloc((*table)[idx].occ, (size_t)nc * sizeof(*grown));
        if (grown == 0) return;
        (*table)[idx].occ = grown;
        (*table)[idx].cap = nc;
    }
    (*table)[idx].occ[(*table)[idx].count].fn_idx = fn_idx;
    (*table)[idx].occ[(*table)[idx].count].offset = off;
    (*table)[idx].count += 1u;
}

static void SaPairTableInsert(SaPairBucket **table, size_t *cap, size_t *used, uint64_t key, uint32_t a_off, uint32_t b_off)
{
    size_t mask;
    size_t idx;
    if ((*used + 1u) * 10u >= (*cap) * 7u)
    {
        size_t new_cap = (*cap == 0u) ? 4096u : (*cap * 2u);
        SaPairBucket *nt = (SaPairBucket *)calloc(new_cap, sizeof(*nt));
        size_t i;
        if (nt == 0) return;
        for (i = 0u; i < *cap; ++i)
        {
            if ((*table)[i].key != 0u)
            {
                size_t j = (size_t)(SaFnv1a(&(*table)[i].key, sizeof(uint64_t)) & (uint64_t)(new_cap - 1u));
                while (nt[j].key != 0u) j = (j + 1u) & (new_cap - 1u);
                nt[j] = (*table)[i];
            }
        }
        free(*table);
        *table = nt;
        *cap = new_cap;
    }
    mask = *cap - 1u;
    idx = (size_t)(SaFnv1a(&key, sizeof(uint64_t)) & (uint64_t)mask);
    while ((*table)[idx].key != 0u && (*table)[idx].key != key)
    {
        idx = (idx + 1u) & mask;
    }
    if ((*table)[idx].key == 0u)
    {
        (*table)[idx].key = key;
        *used += 1u;
    }
    if ((*table)[idx].count == (*table)[idx].cap)
    {
        uint32_t nc = (*table)[idx].cap == 0u ? 8u : (*table)[idx].cap * 2u;
        SaSeed *grown = (SaSeed *)realloc((*table)[idx].seeds, (size_t)nc * sizeof(*grown));
        if (grown == 0) return;
        (*table)[idx].seeds = grown;
        (*table)[idx].cap = nc;
    }
    (*table)[idx].seeds[(*table)[idx].count].a_off = a_off;
    (*table)[idx].seeds[(*table)[idx].count].b_off = b_off;
    (*table)[idx].count += 1u;
}

static void SaPrintJsonString(const char *s)
{
    const unsigned char *p = (const unsigned char *)(s != 0 ? s : "");
    putchar('"');
    for (; *p != '\0'; ++p)
    {
        if (*p == '"' || *p == '\\')
        {
            putchar('\\');
            putchar((int)*p);
        }
        else if (*p < 0x20u)
        {
            printf("\\u%04x", (unsigned)*p);
        }
        else
        {
            putchar((int)*p);
        }
    }
    putchar('"');
}

static int SaCmdDup(const char *root, uint32_t min_lines, bool json_mode)
{
    SaFunc *funcs = 0;
    size_t fn_count = 0u;
    size_t fn_cap = 0u;
    size_t files_scanned = 0u;
    size_t r;
    SaWinBucket *wtab = 0;
    size_t wcap = 0u;
    size_t wused = 0u;
    SaPairBucket *ptab = 0;
    size_t pcap = 0u;
    size_t pused = 0u;
    SaDupHit *hits = 0;
    size_t hit_count = 0u;
    size_t hit_cap = 0u;
    size_t fails = 0u;
    size_t i;

    for (r = 0u; r < sizeof(SA_DUP_ROOTS) / sizeof(SA_DUP_ROOTS[0]); ++r)
    {
        SaWalkDup(root, SA_DUP_ROOTS[r], &funcs, &fn_count, &fn_cap, &files_scanned, &fails);
    }

    for (i = 0u; i < fn_count; ++i)
    {
        uint32_t off;
        if (funcs[i].line_count < SA_DUP_WINDOW) continue;
        for (off = 0u; off + SA_DUP_WINDOW <= funcs[i].line_count; ++off)
        {
            uint64_t wh[SA_DUP_WINDOW];
            uint32_t k;
            uint32_t info = 0u;
            for (k = 0u; k < SA_DUP_WINDOW; ++k)
            {
                wh[k] = funcs[i].lines[off + k].hash;
                if (funcs[i].lines[off + k].informative) info += 1u;
            }
            if (info >= 3u)
            {
                uint64_t h = SaFnv1a(wh, sizeof(wh));
                SaWinTableInsert(&wtab, &wcap, &wused, h, (uint32_t)i, off);
            }
        }
    }

    for (i = 0u; i < wcap; ++i)
    {
        uint32_t a;
        uint32_t b;
        if (wtab[i].hash == 0u || wtab[i].count < 2u || wtab[i].count > SA_DUP_MAX_OCC) continue;
        for (a = 0u; a < wtab[i].count; ++a)
        {
            for (b = a + 1u; b < wtab[i].count; ++b)
            {
                uint32_t fa = wtab[i].occ[a].fn_idx;
                uint32_t fb = wtab[i].occ[b].fn_idx;
                uint32_t oa = wtab[i].occ[a].offset;
                uint32_t ob = wtab[i].occ[b].offset;
                uint64_t key;
                if (fa == fb) continue;
                if (fa > fb)
                {
                    uint32_t t = fa; fa = fb; fb = t;
                    t = oa; oa = ob; ob = t;
                }
                key = (((uint64_t)(fa + 1u)) << 32u) | (uint64_t)(fb + 1u);
                SaPairTableInsert(&ptab, &pcap, &pused, key, oa, ob);
            }
        }
    }

    for (i = 0u; i < wcap; ++i) free(wtab[i].occ);
    free(wtab);

    for (i = 0u; i < pcap; ++i)
    {
        uint32_t fa;
        uint32_t fb;
        uint32_t s;
        uint32_t run_a0 = 0u;
        uint32_t run_b0 = 0u;
        uint32_t prev_a = 0u;
        uint32_t prev_b = 0u;
        uint32_t matched = 0u;
        bool in_run = false;

        if (ptab[i].key == 0u || (uint64_t)ptab[i].count * SA_DUP_WINDOW < min_lines) continue;
        fa = (uint32_t)(ptab[i].key >> 32u) - 1u;
        fb = (uint32_t)(ptab[i].key & 0xffffffffu) - 1u;
        qsort(ptab[i].seeds, ptab[i].count, sizeof(*ptab[i].seeds), SaCmpSeed);

        for (s = 0u; s < ptab[i].count; ++s)
        {
            uint32_t oa = ptab[i].seeds[s].a_off;
            uint32_t ob = ptab[i].seeds[s].b_off;
            uint32_t k;
            uint32_t step = 0u;
            for (k = 0u; k < SA_DUP_WINDOW; ++k)
            {
                if (funcs[fa].lines[oa + k].informative &&
                    funcs[fa].lines[oa + k].hash == funcs[fb].lines[ob + k].hash)
                {
                    step += 1u;
                }
            }
            if (!in_run)
            {
                in_run = true;
                run_a0 = prev_a = oa;
                run_b0 = prev_b = ob;
                matched = step;
                continue;
            }
            if (oa > prev_a && ob > prev_b && (oa - prev_a) == (ob - prev_b) && (oa - prev_a) <= SA_DUP_MAX_GAP)
            {
                uint32_t delta = oa - prev_a;
                uint32_t overlap = delta < SA_DUP_WINDOW ? (SA_DUP_WINDOW - delta) : 0u;
                if (step > overlap) matched += (step - overlap);
                prev_a = oa;
                prev_b = ob;
                continue;
            }
            if (matched >= min_lines)
            {
                if (hit_count == hit_cap)
                {
                    size_t nc = hit_cap == 0u ? 64u : hit_cap * 2u;
                    SaDupHit *grown = (SaDupHit *)realloc(hits, nc * sizeof(*grown));
                    if (grown != 0) { hits = grown; hit_cap = nc; }
                }
                if (hit_count < hit_cap)
                {
                    SaDupHit *h = &hits[hit_count++];
                    h->fn_a = fa;
                    h->fn_b = fb;
                    h->a_start = funcs[fa].start_line + run_a0 + 1u;
                    h->a_end = funcs[fa].start_line + prev_a + SA_DUP_WINDOW + 1u;
                    if (h->a_end > funcs[fa].end_line + 1u) h->a_end = funcs[fa].end_line + 1u;
                    h->b_start = funcs[fb].start_line + run_b0 + 1u;
                    h->b_end = funcs[fb].start_line + prev_b + SA_DUP_WINDOW + 1u;
                    if (h->b_end > funcs[fb].end_line + 1u) h->b_end = funcs[fb].end_line + 1u;
                    h->matched = matched;
                }
            }
            run_a0 = prev_a = oa;
            run_b0 = prev_b = ob;
            matched = step;
        }
        if (in_run && matched >= min_lines)
        {
            if (hit_count == hit_cap)
            {
                size_t nc = hit_cap == 0u ? 64u : hit_cap * 2u;
                SaDupHit *grown = (SaDupHit *)realloc(hits, nc * sizeof(*grown));
                if (grown != 0) { hits = grown; hit_cap = nc; }
            }
            if (hit_count < hit_cap)
            {
                SaDupHit *h = &hits[hit_count++];
                h->fn_a = fa;
                h->fn_b = fb;
                h->a_start = funcs[fa].start_line + run_a0 + 1u;
                h->a_end = funcs[fa].start_line + prev_a + SA_DUP_WINDOW + 1u;
                if (h->a_end > funcs[fa].end_line + 1u) h->a_end = funcs[fa].end_line + 1u;
                h->b_start = funcs[fb].start_line + run_b0 + 1u;
                h->b_end = funcs[fb].start_line + prev_b + SA_DUP_WINDOW + 1u;
                if (h->b_end > funcs[fb].end_line + 1u) h->b_end = funcs[fb].end_line + 1u;
                h->matched = matched;
            }
        }
    }

    for (i = 0u; i < pcap; ++i) free(ptab[i].seeds);
    free(ptab);

    if (hit_count > 1u)
    {
        qsort(hits, hit_count, sizeof(*hits), SaCmpHit);
    }

    if (json_mode)
    {
        printf("{\"files\":%zu,\"functions\":%zu,\"min_lines\":%u,\"hits\":[", files_scanned, fn_count, min_lines);
        for (i = 0u; i < hit_count; ++i)
        {
            const SaDupHit *h = &hits[i];
            printf("%s{\"matched_lines\":%u,\"a\":{\"file\":", i == 0u ? "" : ",", h->matched);
            SaPrintJsonString(funcs[h->fn_a].file);
            printf(",\"function\":");
            SaPrintJsonString(funcs[h->fn_a].name);
            printf(",\"lines\":[%u,%u]},\"b\":{\"file\":", h->a_start, h->a_end);
            SaPrintJsonString(funcs[h->fn_b].file);
            printf(",\"function\":");
            SaPrintJsonString(funcs[h->fn_b].name);
            printf(",\"lines\":[%u,%u]}}", h->b_start, h->b_end);
        }
        printf("]}\n");
    }
    else
    {
        printf("# Duplicate-code scan (sparkpipe_audit dup)\n\n");
        printf("- files scanned: %zu, functions parsed: %zu, threshold >= %u matched lines, hits: %zu\n\n",
            files_scanned, fn_count, min_lines, hit_count);
        printf("| # | matched | A | B |\n|---|---------|---|---|\n");
        for (i = 0u; i < hit_count; ++i)
        {
            const SaDupHit *h = &hits[i];
            printf("| %zu | %u | `%s:%s:%u-%u` | `%s:%s:%u-%u` |\n",
                i + 1u, h->matched,
                funcs[h->fn_a].file, funcs[h->fn_a].name, h->a_start, h->a_end,
                funcs[h->fn_b].file, funcs[h->fn_b].name, h->b_start, h->b_end);
        }
    }

    free(hits);
    for (i = 0u; i < fn_count; ++i)
    {
        free(funcs[i].file);
        free(funcs[i].name);
        free(funcs[i].lines);
    }
    free(funcs);
    return fails > 0u ? 1 : 0;
}

static void SaWalkPurityFiles(const char *root, const char *rel_dir, size_t *fails)
{
    char full_dir[SA_PATH_CAP];
    DIR *dir;
    struct dirent *ent;

    if (!SaJoinPath(full_dir, sizeof(full_dir), root, rel_dir, fails)) return;
    dir = opendir(full_dir);
    if (dir == 0) return;
    while ((ent = readdir(dir)) != 0)
    {
        char child_rel[SA_PATH_CAP];
        char child_full[SA_PATH_CAP * 2u];
        struct stat st;
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        if (rel_dir[0] == '\0' &&
            SaInList(ent->d_name, SA_PURITY_SKIP_DIRS, sizeof(SA_PURITY_SKIP_DIRS) / sizeof(SA_PURITY_SKIP_DIRS[0]))) continue;
        if (strcmp(ent->d_name, ".git") == 0 || strcmp(ent->d_name, "__pycache__") == 0) continue;
        if (!SaJoinPath(child_rel, sizeof(child_rel), rel_dir, ent->d_name, fails) ||
            !SaJoinPath(child_full, sizeof(child_full), root, child_rel, fails)) continue;
        if (lstat(child_full, &st) != 0) continue;
        if (S_ISDIR(st.st_mode))
        {
            SaWalkPurityFiles(root, child_rel, fails);
        }
        else if (S_ISREG(st.st_mode) &&
                 SaHasAnySuffix(ent->d_name, SA_PURITY_FORBIDDEN_SUFFIXES,
                                sizeof(SA_PURITY_FORBIDDEN_SUFFIXES) / sizeof(SA_PURITY_FORBIDDEN_SUFFIXES[0])))
        {
            printf("FAIL purity: forbidden C++/CUDA file %s\n", child_rel);
            *fails += 1u;
        }
    }
    (void)closedir(dir);
}

static bool SaTrimLine(const char *s, size_t len, const char **out_ptr, size_t *out_len)
{
    size_t a = 0u;
    size_t b = len;
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r')) a += 1u;
    while (b > a && (s[b - 1u] == ' ' || s[b - 1u] == '\t' || s[b - 1u] == '\r')) b -= 1u;
    *out_ptr = s + a;
    *out_len = b - a;
    return b > a;
}

static bool SaMemContains(const char *hay, size_t hay_len, const char *needle)
{
    size_t nlen = strlen(needle);
    size_t i;
    if (nlen == 0u || hay_len < nlen) return false;
    for (i = 0u; i + nlen <= hay_len; ++i)
    {
        if (memcmp(hay + i, needle, nlen) == 0) return true;
    }
    return false;
}

static bool SaLineIsCppIf(const char *t, size_t len)
{
    size_t p = 0u;
    if (len == 0u || t[0] != '#') return false;
    p = 1u;
    while (p < len && (t[p] == ' ' || t[p] == '\t')) p += 1u;
    if (SaPrefixAt(t + p, len - p, "ifdef") && p + strlen("ifdef") < len &&
        (t[p + strlen("ifdef")] == ' ' || t[p + strlen("ifdef")] == '\t'))
    {
        p += strlen("ifdef");
        while (p < len && (t[p] == ' ' || t[p] == '\t')) p += 1u;
        return SaPrefixAt(t + p, len - p, "__cplusplus") &&
               (p + strlen("__cplusplus") == len || !SaIsIdentChar((unsigned char)t[p + strlen("__cplusplus")]));
    }
    if (SaPrefixAt(t + p, len - p, "if") && p + strlen("if") < len &&
        (t[p + strlen("if")] == ' ' || t[p + strlen("if")] == '\t' || t[p + strlen("if")] == '('))
    {
        return SaMemContains(t + p, len - p, "__cplusplus");
    }
    return false;
}

static bool SaLineStartsDirective(const char *t, size_t len, const char *kw)
{
    size_t p = 0u;
    size_t klen = strlen(kw);
    if (len == 0u || t[0] != '#') return false;
    p = 1u;
    while (p < len && (t[p] == ' ' || t[p] == '\t')) p += 1u;
    return SaPrefixAt(t + p, len - p, kw) &&
           (p + klen == len || !SaIsIdentChar((unsigned char)t[p + klen]));
}

static void SaCheckPurityHeader(const char *full_path, const char *rel, size_t *headers_checked, size_t *fails)
{
    SaBuf buf;
    size_t i = 0u;
    size_t line_no = 1u;
    bool in_cpp = false;
    size_t cpp_start = 0u;
    size_t cpp_depth = 0u;
    size_t body_lines = 0u;
    bool valid_extern = false;

    if (!SaReadFile(full_path, &buf)) return;
    *headers_checked += 1u;
    while (i < buf.len)
    {
        size_t ls = i;
        size_t le;
        const char *t;
        size_t tl;
        while (i < buf.len && buf.data[i] != '\n') i += 1u;
        le = i;
        if (SaTrimLine(buf.data + ls, le - ls, &t, &tl))
        {
            if (!in_cpp)
            {
                if (SaLineIsCppIf(t, tl))
                {
                    in_cpp = true;
                    cpp_start = line_no;
                    cpp_depth = 1u;
                    body_lines = 0u;
                    valid_extern = false;
                }
            }
            else if (SaLineStartsDirective(t, tl, "if") ||
                     SaLineStartsDirective(t, tl, "ifdef") ||
                     SaLineStartsDirective(t, tl, "ifndef"))
            {
                cpp_depth += 1u;
                valid_extern = false;
                body_lines += 1u;
            }
            else if (SaLineStartsDirective(t, tl, "endif"))
            {
                cpp_depth -= 1u;
                if (cpp_depth == 0u)
                {
                    if (!valid_extern || body_lines != 1u)
                    {
                        printf("FAIL purity: %s:%zu: non-extern-\"C\" __cplusplus block\n", rel, cpp_start);
                        *fails += 1u;
                    }
                    in_cpp = false;
                }
            }
            else
            {
                body_lines += 1u;
                if (cpp_depth == 1u && body_lines == 1u &&
                    ((tl == strlen("extern \"C\" {") && memcmp(t, "extern \"C\" {", tl) == 0) ||
                     (tl == strlen("}") && t[0] == '}')))
                {
                    valid_extern = true;
                }
                else
                {
                    valid_extern = false;
                }
            }
        }
        if (i < buf.len && buf.data[i] == '\n') i += 1u;
        line_no += 1u;
    }
    if (in_cpp)
    {
        printf("FAIL purity: %s:%zu: unterminated __cplusplus block\n", rel, cpp_start);
        *fails += 1u;
    }
    free(buf.data);
}

static void SaWalkPurityHeaders(const char *root, const char *rel_dir, size_t *headers_checked, size_t *fails)
{
    char full_dir[SA_PATH_CAP];
    DIR *dir;
    struct dirent *ent;

    if (strcmp(rel_dir, "runtime/device/nvrm/vendor") == 0 || !SaJoinPath(full_dir, sizeof(full_dir), root, rel_dir, fails)) return;
    dir = opendir(full_dir);
    if (dir == 0) return;
    while ((ent = readdir(dir)) != 0)
    {
        char child_rel[SA_PATH_CAP];
        char child_full[SA_PATH_CAP * 2u];
        struct stat st;
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        if (!SaJoinPath(child_rel, sizeof(child_rel), rel_dir, ent->d_name, fails)) continue;
        if (strcmp(child_rel, "runtime/device/nvrm/vendor") == 0) continue;
        if (!SaJoinPath(child_full, sizeof(child_full), root, child_rel, fails)) continue;
        if (lstat(child_full, &st) != 0) continue;
        if (S_ISDIR(st.st_mode))
        {
            SaWalkPurityHeaders(root, child_rel, headers_checked, fails);
        }
        else if (S_ISREG(st.st_mode) && SaEndsWith(ent->d_name, ".h"))
        {
            SaCheckPurityHeader(child_full, child_rel, headers_checked, fails);
        }
    }
    (void)closedir(dir);
}

static bool SaLineHasWord(const char *line, size_t len, const char *word)
{
    size_t wlen = strlen(word);
    size_t pos = 0u;
    if (wlen == 0u || len < wlen) return false;
    while (pos + wlen <= len)
    {
        if (memcmp(line + pos, word, wlen) == 0)
        {
            bool left_ok = (pos == 0u) || !SaIsIdentChar((unsigned char)line[pos - 1u]);
            bool right_ok = (pos + wlen == len) ||
                            (!SaIsIdentChar((unsigned char)line[pos + wlen]) && line[pos + wlen] != '+');
            if (left_ok && right_ok) return true;
        }
        pos += 1u;
    }
    return false;
}

static void SaCheckPurityMakefile(const char *root, size_t *fails)
{
    static const char *const FORBIDDEN_WORDS[] = {
        "NVCC", "CXX", "CXXFLAGS", "HOST_CUDA_CXX", "nvcc", "g++", "c++"
    };
    char path[SA_PATH_CAP];
    SaBuf buf;
    size_t i = 0u;
    size_t line_no = 1u;

    snprintf(path, sizeof(path), "%s/Makefile", root);
    if (!SaReadFile(path, &buf)) return;
    while (i < buf.len)
    {
        size_t ls = i;
        size_t le;
        char line[SA_PATH_CAP];
        size_t clen;
        size_t k;
        while (i < buf.len && buf.data[i] != '\n') i += 1u;
        le = i;
        if (le > ls && buf.data[le - 1u] == '\r') le -= 1u;
        clen = le - ls;
        if (clen >= sizeof(line)) clen = sizeof(line) - 1u;
        memcpy(line, buf.data + ls, clen);
        line[clen] = '\0';

        if (strstr(line, "nvcc_module") != 0)
        {
            printf("FAIL purity: Makefile:%zu: forbidden nvcc_module reference\n", line_no);
            *fails += 1u;
        }
        if (strstr(line, "NVRM_TWIN") != 0)
        {
            printf("FAIL purity: Makefile:%zu: forbidden NVRM_TWIN reference\n", line_no);
            *fails += 1u;
        }
        if (strstr(line, "-lcudart") != 0)
        {
            printf("FAIL purity: Makefile:%zu: forbidden -lcudart reference\n", line_no);
            *fails += 1u;
        }
        if (strstr(line, "-lstdc++") != 0)
        {
            printf("FAIL purity: Makefile:%zu: forbidden -lstdc++ reference\n", line_no);
            *fails += 1u;
        }
        for (k = 0u; k < sizeof(FORBIDDEN_WORDS) / sizeof(FORBIDDEN_WORDS[0]); ++k)
        {
            if (SaLineHasWord(line, clen, FORBIDDEN_WORDS[k]))
            {
                printf("FAIL purity: Makefile:%zu: forbidden %s reference\n", line_no, FORBIDDEN_WORDS[k]);
                *fails += 1u;
            }
        }
        if (i < buf.len && buf.data[i] == '\n') i += 1u;
        line_no += 1u;
    }
    free(buf.data);
}

static int SaCmdPurity(const char *root)
{
    size_t fails = 0u;
    size_t headers_checked = 0u;
    size_t r;
    char cuda_dir[SA_PATH_CAP];
    struct stat st;

    SaWalkPurityFiles(root, "", &fails);
    if (SaJoinPath(cuda_dir, sizeof(cuda_dir), root, "runtime/device/cuda", &fails) && lstat(cuda_dir, &st) == 0)
    {
        printf("FAIL purity: forbidden directory runtime/device/cuda exists\n");
        fails += 1u;
    }
    for (r = 0u; r < sizeof(SA_PURITY_HEADER_ROOTS) / sizeof(SA_PURITY_HEADER_ROOTS[0]); ++r)
    {
        SaWalkPurityHeaders(root, SA_PURITY_HEADER_ROOTS[r], &headers_checked, &fails);
    }
    SaCheckPurityMakefile(root, &fails);
    if (fails > 0u)
    {
        printf("FAIL purity: %zu violations (%zu headers checked)\n", fails, headers_checked);
        return 1;
    }
    printf("PASS purity: 0 C++/CUDA files, 0 non-extern-C __cplusplus blocks, no runtime/device/cuda, clean Makefile (%zu headers checked)\n",
           headers_checked);
    return 0;
}

int main(int argc, char **argv)
{
    const char *root = ".";
    uint32_t min_lines = SA_DUP_DEFAULT_MIN;
    bool json_mode = false;
    int i;

    if (argc < 2)
    {
        fprintf(stderr, "usage: sparkpipe_audit <comments|defaults|size|dup|purity|all> [root] [--min-lines N] [--json]\n");
        return 2;
    }
    for (i = 2; i < argc; ++i)
    {
        if (strcmp(argv[i], "--json") == 0)
        {
            json_mode = true;
        }
        else if (strcmp(argv[i], "--min-lines") == 0 && i + 1 < argc)
        {
            char *end = 0;
            unsigned long v = (errno = 0, strtoul(argv[++i], &end, 10));
            if (end != argv[i] && *end == '\0' && errno == 0 && v >= 8ul)
                min_lines = v > (unsigned long)UINT32_MAX ? UINT32_MAX : (uint32_t)v;
        }
        else
        {
            root = argv[i];
        }
    }
    if (strcmp(argv[1], "comments") == 0) return SaCmdComments(root);
    if (strcmp(argv[1], "defaults") == 0) return SaCmdDefaults(root);
    if (strcmp(argv[1], "size") == 0) return SaCmdSize(root);
    if (strcmp(argv[1], "dup") == 0) return SaCmdDup(root, min_lines, json_mode);
    if (strcmp(argv[1], "purity") == 0) return SaCmdPurity(root);
    if (strcmp(argv[1], "all") == 0)
    {
        int rc = 0;
        rc |= SaCmdComments(root);
        rc |= SaCmdDefaults(root);
        rc |= SaCmdPurity(root);
        rc |= SaCmdSize(root);
        return rc != 0 ? 1 : 0;
    }
    fprintf(stderr, "sparkpipe_audit: unknown subcommand '%s'\n", argv[1]);
    return 2;
}
