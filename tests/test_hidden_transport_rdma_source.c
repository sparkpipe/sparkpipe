#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void)
{
    char *const argv[] = {
        "cc", "-x", "c", "-fsyntax-only", "-std=c11", "-D_GNU_SOURCE",
        "-Wall", "-Wextra", "-Werror",
        "-Itests/rdma_syntax_stub", "-Iinclude", "-Isrc",
        "ring/transport/rdma.c", NULL
    };
    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        return 1;
    }
    if (pid == 0) {
        execvp("cc", argv);
        perror("execvp");
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) {
        perror("waitpid");
        return 1;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "FAIL rdma.c host syntax (status=%d)\n", status);
        return 1;
    }
    puts("PASS rdma.c host syntax");
    return 0;
}
