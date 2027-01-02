#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static double monotonic_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int run_build_child_guard(void)
{
    pid_t pid = fork();
    if (pid < 0) {
        return -1;
    }
    if (pid == 0) {
        char *const argv[4] = { "make", "-s", "build/test_child_guard", NULL };
        execvp("make", argv);
        _exit(127);
    }
    int st = 0;
    if (waitpid(pid, &st, 0) < 0) {
        return -1;
    }
    return (WIFEXITED(st) && WEXITSTATUS(st) == 0) ? 0 : -1;
}

int main(void)
{
    const char *binary = "build/test_child_guard";
    struct stat st_bin;
    if (stat(binary, &st_bin) != 0 || !S_ISREG(st_bin.st_mode)) {
        if (run_build_child_guard() != 0 || stat(binary, &st_bin) != 0) {
            fprintf(stderr, "FAIL build/test_child_guard did not build\n");
            return 1;
        }
    }

    char tmpl[] = "/tmp/sparkpipe-child-guard-sig-XXXXXX";
    int log_fd = mkstemp(tmpl);
    if (log_fd < 0) {
        fprintf(stderr, "FAIL mkstemp failed: %s\n", strerror(errno));
        return 1;
    }
    unlink(tmpl);

    pid_t pid = fork();
    if (pid < 0) {
        close(log_fd);
        fprintf(stderr, "FAIL fork failed: %s\n", strerror(errno));
        return 1;
    }
    if (pid == 0) {
        setsid();
        signal(SIGINT, SIG_IGN);
        signal(SIGQUIT, SIG_IGN);
        signal(SIGHUP, SIG_IGN);
        dup2(log_fd, STDOUT_FILENO);
        dup2(log_fd, STDERR_FILENO);
        close(log_fd);
        char *const argv[2] = { "build/test_child_guard", NULL };
        execv(binary, argv);
        _exit(127);
    }

    double deadline = monotonic_seconds() + 120.0;
    int status = 0;
    bool finished = false;
    while (monotonic_seconds() < deadline) {
        pid_t r = waitpid(pid, &status, WNOHANG);
        if (r == pid) {
            finished = true;
            break;
        }
        if (r < 0 && errno != EINTR) {
            break;
        }
        struct timespec nap = { 0, 20000000L };
        nanosleep(&nap, NULL);
    }

    if (!finished) {
        kill(-pid, SIGKILL);
        waitpid(pid, &status, 0);
    }

    lseek(log_fd, 0, SEEK_SET);
    char buf[65536];
    ssize_t n = read(log_fd, buf, sizeof(buf) - 1u);
    close(log_fd);
    if (n < 0) {
        n = 0;
    }
    buf[n] = '\0';
    if (n > 0) {
        fwrite(buf, 1u, (size_t)n, stdout);
    }

    if (!finished) {
        fprintf(stderr, "FAIL test_child_guard did not finish in 120 s with SIGINT, SIGQUIT and SIGHUP ignored\n");
        return 1;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || strstr(buf, "PASS test_child_guard") == NULL) {
        fprintf(stderr, "FAIL test_child_guard exited %d with SIGINT, SIGQUIT and SIGHUP ignored\n",
            WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        return 1;
    }
    printf("PASS test_child_guard holds when its launcher ignores SIGINT, SIGQUIT and SIGHUP\n");
    return 0;
}
