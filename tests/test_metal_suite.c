#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

typedef struct GuardSpec {
	const char *path;
	const char *token;
	int min_count;
} GuardSpec;

static int count_occurrences(const char *path, const char *token)
{
	FILE *f = fopen(path, "rb");
	if (!f)
		return -1;
	if (fseek(f, 0, SEEK_END) != 0) {
		fclose(f);
		return -1;
	}
	long sz = ftell(f);
	if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) {
		fclose(f);
		return -1;
	}
	char *buf = (char *)malloc((size_t)sz + 1u);
	if (!buf) {
		fclose(f);
		return -1;
	}
	size_t n = fread(buf, 1u, (size_t)sz, f);
	fclose(f);
	buf[n] = '\0';
	int hits = 0;
	size_t tlen = strlen(token);
	const char *p = buf;
	while (tlen > 0u && (p = strstr(p, token)) != NULL) {
		hits++;
		p += tlen;
	}
	free(buf);
	return hits;
}

static int check_it03_guards(void)
{
	static const GuardSpec specs[6] = {
		{"inference/kernels/metal/recurrent.metal", "state_slot >= p.state_slots", 3},
		{"inference/kernels/metal/indexer.metal", "sequence < p.table_sequences", 1},
		{"inference/kernels/metal/indexer.metal", "state_slot >= p.state_slots", 1},
		{"inference/kernels/metal/attention.metal", "sequence < table_sequences", 1},
		{"inference/kernels/metal/ngram.metal", "state_slot >= p.state_slots", 2},
		{"inference/kernels/metal/elementwise.metal", "state_slot >= p.state_slots", 3},
	};
	for (int i = 0; i < 6; i++) {
		int c = count_occurrences(specs[i].path, specs[i].token);
		if (c < specs[i].min_count) {
			fprintf(stderr, "FAIL IT-03 guard missing in %s: %s (%d < %d)\n",
				specs[i].path, specs[i].token, c, specs[i].min_count);
			return 1;
		}
	}
	return 0;
}

static double mono_now(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int drain_pipe_timed(int fd, pid_t pid, int timeout_sec, char **out_p, size_t *len_p)
{
	size_t cap = 65536u, len = 0u;
	char *buf = (char *)malloc(cap);
	if (!buf)
		return -1;
	double deadline = mono_now() + (double)timeout_sec;
	int timed_out = 0;
	for (;;) {
		double rem = deadline - mono_now();
		if (rem <= 0.0) {
			kill(pid, SIGKILL);
			timed_out = 1;
			break;
		}
		int ms = rem > 1.0 ? 1000 : (int)(rem * 1000.0);
		struct pollfd pfd = { .fd = fd, .events = POLLIN };
		int pr = poll(&pfd, 1u, ms > 0 ? ms : 1);
		if (pr < 0 && errno == EINTR)
			continue;
		if (pr <= 0)
			continue;
		if (len + 4096u >= cap) {
			cap *= 2u;
			char *grown = (char *)realloc(buf, cap);
			if (!grown) {
				free(buf);
				return -1;
			}
			buf = grown;
		}
		ssize_t got = read(fd, buf + len, 4096u);
		if (got <= 0)
			break;
		len += (size_t)got;
	}
	buf[len] = '\0';
	*out_p = buf;
	*len_p = len;
	return timed_out ? 1 : 0;
}

static int run_cmd_expect(const char *bin, int timeout_sec, const char *expect_a, const char *expect_b)
{
	int pfd[2] = { -1, -1 };
	if (pipe(pfd) != 0)
		return 1;
	pid_t pid = fork();
	if (pid < 0) {
		close(pfd[0]);
		close(pfd[1]);
		return 1;
	}
	if (pid == 0) {
		close(pfd[0]);
		dup2(pfd[1], STDOUT_FILENO);
		dup2(pfd[1], STDERR_FILENO);
		close(pfd[1]);
		execl(bin, bin, (char *)NULL);
		_exit(127);
	}
	close(pfd[1]);
	char *out = NULL;
	size_t len = 0u;
	int tr = drain_pipe_timed(pfd[0], pid, timeout_sec, &out, &len);
	close(pfd[0]);
	int st = 0;
	waitpid(pid, &st, 0);
	int rc = (tr == 0 && WIFEXITED(st)) ? WEXITSTATUS(st) : 124;
	int ok = (tr == 0 && rc == 0)
		&& (!expect_a || (out && strstr(out, expect_a) != NULL))
		&& (!expect_b || (out && strstr(out, expect_b) != NULL));
	if (!ok) {
		if (out && len > 0u)
			fwrite(out, 1u, len, stderr);
		fprintf(stderr, "FAIL cmd (%d%s): %s\n", rc, tr == 1 ? " TIMEOUT" : "", bin);
	}
	free(out);
	return ok ? 0 : 1;
}

#ifdef __APPLE__
static int file_exists(const char *path)
{
	struct stat st;
	return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

static int metal_toolchain_available(void)
{
	pid_t pid = fork();
	if (pid < 0)
		return 0;
	if (pid == 0) {
		freopen("/dev/null", "w", stdout);
		freopen("/dev/null", "w", stderr);
		execlp("xcrun", "xcrun", "--find", "metal", (char *)NULL);
		_exit(127);
	}
	int st = 0;
	return waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 0;
}
#endif

int main(void)
{
	if (check_it03_guards() != 0)
		return 1;
	if (run_cmd_expect("build/test_device_ops_it03", 600, "PASS test_device_ops_it03", NULL) != 0)
		return 1;
#ifndef __APPLE__
	printf("PASS test_metal_suite (IT-03 host+shader bounds PASS; Metal GPU checks skipped on non-Darwin)\n");
	return 0;
#else
	if (!metal_toolchain_available()) {
		printf("SKIP test_metal_suite (Metal toolchain not installed)\n");
		return 0;
	}
	if (!file_exists("build/test_metal_bf16_convert") || !file_exists("build/test_device_contract_metal")
		|| !file_exists("build/test_metal_kernels")) {
		fprintf(stderr, "FAIL test_metal_suite: Metal toolchain present but required test binaries missing\n");
		return 1;
	}
	if (run_cmd_expect("build/test_metal_bf16_convert", 600,
			"PASS the shared bf16 conversion", "PASS the shared FP8 and FP4 decoders") != 0)
		return 1;
	if (run_cmd_expect("build/test_device_contract_metal", 600,
			"PASS device contract (metal backend)", NULL) != 0)
		return 1;
	if (run_cmd_expect("build/test_metal_kernels", 3600, "PASS metal kernels", NULL) != 0)
		return 1;
	printf("PASS test_metal_suite (IT-03 + bf16_convert + device_contract_metal + metal_kernels)\n");
	return 0;
#endif
}
