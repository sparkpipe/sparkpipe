#ifndef SPARKPIPE_TESTS_GUARD_TEST_UTIL_H
#define SPARKPIPE_TESTS_GUARD_TEST_UTIL_H

#include <ctype.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} GuardBuf;

static inline void guard_buf_free(GuardBuf *buf) {
    free(buf->data);
    buf->data = NULL;
    buf->len = 0;
    buf->cap = 0;
}

static inline int32_t guard_buf_reserve(GuardBuf *buf, size_t extra) {
    if (buf->len + extra + 1 <= buf->cap) {
        return 0;
    }
    size_t next_cap = buf->cap == 0 ? 4096 : buf->cap * 2;
    while (next_cap < buf->len + extra + 1) {
        next_cap *= 2;
    }
    char *grown = (char *)realloc(buf->data, next_cap);
    if (grown == NULL) {
        return -1;
    }
    buf->data = grown;
    buf->cap = next_cap;
    return 0;
}

static inline int32_t guard_buf_append(GuardBuf *buf, const char *src, size_t n) {
    if (guard_buf_reserve(buf, n) != 0) {
        return -1;
    }
    if (n > 0) {
        memcpy(buf->data + buf->len, src, n);
        buf->len += n;
    }
    buf->data[buf->len] = '\0';
    return 0;
}

static inline int32_t guard_run_argv(char *const argv[], GuardBuf *out, int32_t *exit_code) {
    int32_t fds[2];
    if (pipe(fds) != 0) {
        return -1;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(fds[0]);
        close(fds[1]);
        return -1;
    }
    if (pid == 0) {
        close(fds[0]);
        dup2(fds[1], STDOUT_FILENO);
        dup2(fds[1], STDERR_FILENO);
        close(fds[1]);
        execvp(argv[0], argv);
        _exit(127);
    }
    close(fds[1]);
    char chunk[4096];
    for (;;) {
        ssize_t got = read(fds[0], chunk, sizeof(chunk));
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            close(fds[0]);
            return -1;
        }
        if (got == 0) {
            break;
        }
        if (guard_buf_append(out, chunk, (size_t)got) != 0) {
            close(fds[0]);
            return -1;
        }
    }
    close(fds[0]);
    if (out->data == NULL && guard_buf_append(out, "", 0) != 0) {
        return -1;
    }
    int32_t wstatus = 0;
    if (waitpid(pid, &wstatus, 0) < 0) {
        return -1;
    }
    *exit_code = WIFEXITED(wstatus) ? (int32_t)WEXITSTATUS(wstatus) : -1;
    return 0;
}

static inline int32_t guard_read_file(const char *path, GuardBuf *out) {
    FILE *fp = fopen(path, "rb");
    if (fp == NULL) {
        return -1;
    }
    char chunk[4096];
    for (;;) {
        size_t got = fread(chunk, 1, sizeof(chunk), fp);
        if (got > 0 && guard_buf_append(out, chunk, got) != 0) {
            fclose(fp);
            return -1;
        }
        if (got < sizeof(chunk)) {
            break;
        }
    }
    int32_t had_err = ferror(fp) ? -1 : 0;
    if (fclose(fp) != 0) {
        had_err = -1;
    }
    if (had_err == 0 && out->data == NULL) {
        return guard_buf_append(out, "", 0);
    }
    return had_err;
}

static inline bool guard_has_vendor_token(const char *text) {
    static const char *const tokens[] = {
        "nvcc", "libcudart", "libcublas", "libcurand", "libcusolver",
        "libcusparse", "libnccl", "libcuda", "-lcudart", "-lcublas",
        "-lcuda", "-lnvrtc", "-lnccl", "/usr/local/cuda", "cuda_runtime",
        "cuda.h"
    };
    size_t count = sizeof(tokens) / sizeof(tokens[0]);
    for (size_t i = 0; i < count; ++i) {
        if (strstr(text, tokens[i]) != NULL) {
            return true;
        }
    }
    return false;
}

static inline bool guard_is_word_char(char ch) {
    uint8_t uc = (uint8_t)ch;
    return isalnum(uc) != 0 || ch == '_';
}

static inline bool guard_match_spaced_paren(const char *p) {
    while (*p == ' ' || *p == '\t') {
        ++p;
    }
    return *p == '(';
}

static inline bool guard_match_ln_flag(const char *p) {
    if (p[0] != 'l' || p[1] != 'n') {
        return false;
    }
    if (p[2] != ' ' && p[2] != '\t') {
        return false;
    }
    const char *q = p + 2;
    while (*q == ' ' || *q == '\t') {
        ++q;
    }
    if (*q != '-') {
        return false;
    }
    ++q;
    bool has_s = false;
    while (isalpha((uint8_t)*q) != 0) {
        if (*q == 's') {
            has_s = true;
        }
        ++q;
    }
    if (!has_s) {
        return false;
    }
    return !guard_is_word_char(*q) && *q != '-';
}

static inline bool guard_check_symlink_at(const char *line, size_t idx) {
    const char *p = line + idx;
    if (strncmp(p, "os.symlink", 10) == 0 && guard_match_spaced_paren(p + 10)) {
        return true;
    }
    if (strncmp(p, ".symlink_to", 11) == 0 && guard_match_spaced_paren(p + 11)) {
        return true;
    }
    bool prev_sym_ok = idx == 0 || (!guard_is_word_char(line[idx - 1]) && line[idx - 1] != '.');
    if (prev_sym_ok && strncmp(p, "symlinkat", 9) == 0 && guard_match_spaced_paren(p + 9)) {
        return true;
    }
    if (prev_sym_ok && strncmp(p, "symlink", 7) == 0 && guard_match_spaced_paren(p + 7)) {
        return true;
    }
    bool prev_ln_ok = idx == 0 || (!guard_is_word_char(line[idx - 1]) &&
        line[idx - 1] != '.' && line[idx - 1] != '/' && line[idx - 1] != '-');
    return prev_ln_ok && guard_match_ln_flag(p);
}

static inline bool guard_has_link_call(const char *line) {
    for (size_t i = 0; line[i] != '\0'; ++i) {
        if (guard_check_symlink_at(line, i)) {
            return true;
        }
    }
    return false;
}

static inline bool guard_starts_with(const char *s, const char *prefix) {
    return strncmp(s, prefix, strlen(prefix)) == 0;
}

static inline bool guard_ends_with(const char *s, const char *suffix) {
    size_t slen = strlen(s);
    size_t suflen = strlen(suffix);
    if (slen < suflen) {
        return false;
    }
    return strcmp(s + slen - suflen, suffix) == 0;
}

#endif
