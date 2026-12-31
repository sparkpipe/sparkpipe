#ifndef SPARKPIPE_AUDIT_BASE_H
#define SPARKPIPE_AUDIT_BASE_H

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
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
#define SA_FILE_BUF_CAP (16u * 1024u * 1024u)
#define SA_LMAP_CAP (8u * 1024u * 1024u)
#define SA_ARENA_CAP (128u * 1024u * 1024u)
#define SA_WTAB_CAP (1u << 19)
#define SA_PTAB_CAP (1u << 18)
#define SA_MAX_FUNCS 65536u
#define SA_MAX_HITS 65536u
#define SA_MAX_BODY_LINES 65536u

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
    "F_GETPATH", "HWCAP_SHA2", "O_DIRECT", "MFD_CLOEXEC", "O_NOFOLLOW", "AT_SYMLINK_NOFOLLOW"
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

typedef struct SaBuf {
    char *data;
    size_t len;
} SaBuf;

static char g_sa_read_buf[SA_FILE_BUF_CAP];
static char g_sa_scan_src[SA_FILE_BUF_CAP];
static size_t g_sa_scan_lmap[SA_LMAP_CAP];
static char g_sa_scan_blk[SA_FILE_BUF_CAP];
static uint8_t g_sa_arena[SA_ARENA_CAP];
static size_t g_sa_arena_pos;

static void *sa_bump(size_t bytes, size_t align)
{
    size_t mask = align - 1u;
    size_t aligned = (g_sa_arena_pos + mask) & ~mask;
    void *ptr;

    if (bytes > SA_ARENA_CAP || aligned > SA_ARENA_CAP - bytes) {
        return 0;
    }
    ptr = g_sa_arena + aligned;
    g_sa_arena_pos = aligned + bytes;
    return ptr;
}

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

    for (i = 0u; i < count; ++i) {
        if (strcmp(s, list[i]) == 0) {
            return true;
        }
    }
    return false;
}

static bool SaHasAnySuffix(const char *s, const char *const *suffixes, size_t count)
{
    size_t i;

    for (i = 0u; i < count; ++i) {
        if (SaEndsWith(s, suffixes[i])) {
            return true;
        }
    }
    return false;
}

static bool sa_read_fd_full(int32_t fd, char *buf, size_t size, size_t *got_out)
{
    size_t got = 0u;

    while (got < size) {
        ssize_t n = read(fd, buf + got, size - got);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            break;
        }
        got += (size_t)n;
    }
    *got_out = got;
    return true;
}

static bool SaReadFile(const char *path, SaBuf *out)
{
    int32_t fd = open(path, O_RDONLY);
    struct stat st;
    size_t got = 0u;
    size_t size;

    out->data = 0;
    out->len = 0u;
    if (fd < 0) {
        return false;
    }
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        (void)close(fd);
        return false;
    }
    size = (size_t)st.st_size;
    if (size + 1u > sizeof(g_sa_read_buf) || !sa_read_fd_full(fd, g_sa_read_buf, size, &got)) {
        (void)close(fd);
        return false;
    }
    (void)close(fd);
    g_sa_read_buf[got] = '\0';
    out->data = g_sa_read_buf;
    out->len = got;
    return true;
}

static bool SaIsIdentChar(uint8_t c)
{
    return isalnum(c) != 0 || c == '_';
}

static size_t SaScanIdentAt(const char *line, size_t len, size_t *pos, char *out, size_t cap)
{
    size_t mlen = 0u;

    while (*pos < len && SaIsIdentChar((uint8_t)line[*pos])) {
        if (mlen + 1u < cap) {
            out[mlen++] = line[*pos];
        }
        *pos += 1u;
    }
    out[mlen] = '\0';
    return mlen;
}

static bool SaIsRawPrefix(const char *buf, size_t quote_pos)
{
    size_t start = quote_pos;
    size_t len;

    while (start > 0u && SaIsIdentChar((uint8_t)buf[start - 1u])) {
        start -= 1u;
    }
    len = quote_pos - start;
    if (len == 1u && buf[start] == 'R') {
        return true;
    }
    if (len == 2u) {
        if (memcmp(buf + start, "LR", strlen("LR")) == 0 || memcmp(buf + start, "uR", strlen("uR")) == 0) {
            return true;
        }
        return memcmp(buf + start, "UR", strlen("UR")) == 0;
    }
    return len == 3u && memcmp(buf + start, "u8R", strlen("u8R")) == 0;
}

static bool SaIsDigitSep(const char *buf, size_t tick_pos)
{
    size_t start = tick_pos;

    while (start > 0u) {
        uint8_t c = (uint8_t)buf[start - 1u];
        if (!SaIsIdentChar(c) && c != '.' && c != '\'') {
            break;
        }
        start -= 1u;
    }
    return start < tick_pos && isdigit((uint8_t)buf[start]) != 0;
}

static bool SaJoinPath(char *dst, size_t cap, const char *a, const char *b, size_t *fails)
{
    int32_t n;

    if (a[0] == '\0') {
        n = snprintf(dst, cap, "%s", b);
    } else if (b[0] == '\0') {
        n = snprintf(dst, cap, "%s", a);
    } else {
        n = snprintf(dst, cap, "%s/%s", a, b);
    }
    if (n >= 0 && (size_t)n < cap) {
        return true;
    }
    printf("FAIL path overflow: %.64s/%.64s\n", a, b);
    if (fails != 0) {
        *fails += 1u;
    }
    return false;
}

static uint64_t SaFnv1a(const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ull;
    size_t i;

    for (i = 0u; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h == 0u ? 1u : h;
}

static char *SaDupStr(const char *s, size_t n)
{
    char *out = (char *)sa_bump(n + 1u, 1u);

    if (out != 0) {
        memcpy(out, s, n);
        out[n] = '\0';
    }
    return out;
}

static void SaPrintJsonString(const char *s)
{
    const uint8_t *p = (const uint8_t *)(s != 0 ? s : "");

    putchar('"');
    for (; *p != '\0'; ++p) {
        if (*p == '"' || *p == '\\') {
            putchar('\\');
            putchar((int32_t)*p);
        } else if (*p < 0x20u) {
            printf("\\u%04" PRIx32, (uint32_t)*p);
        } else {
            putchar((int32_t)*p);
        }
    }
    putchar('"');
}

#endif
