#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>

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

static int run_cmd_expect(const char *cmd, const char *expect_a, const char *expect_b)
{
	FILE *p = popen(cmd, "r");
	if (!p) {
		fprintf(stderr, "FAIL popen: %s\n", cmd);
		return 1;
	}
	size_t cap = 65536u, len = 0u;
	char *out = (char *)malloc(cap);
	if (!out) {
		pclose(p);
		return 1;
	}
	for (;;) {
		if (len + 4096u >= cap) {
			cap *= 2u;
			char *grown = (char *)realloc(out, cap);
			if (!grown) {
				free(out);
				pclose(p);
				return 1;
			}
			out = grown;
		}
		size_t got = fread(out + len, 1u, 4096u, p);
		len += got;
		if (got == 0u)
			break;
	}
	out[len] = '\0';
	int st = pclose(p);
	int rc = (WIFEXITED(st)) ? WEXITSTATUS(st) : 1;
	int ok = (rc == 0)
		&& (!expect_a || strstr(out, expect_a) != NULL)
		&& (!expect_b || strstr(out, expect_b) != NULL);
	if (!ok) {
		fwrite(out, 1u, len, stderr);
		fprintf(stderr, "FAIL cmd (%d): %s\n", rc, cmd);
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
#endif

int main(void)
{
	if (check_it03_guards() != 0)
		return 1;
	if (run_cmd_expect("build/test_device_ops_it03 2>&1", "PASS test_device_ops_it03", NULL) != 0)
		return 1;
#ifndef __APPLE__
	printf("PASS test_metal_suite (IT-03 host+shader bounds PASS; Metal GPU checks skipped on non-Darwin)\n");
	return 0;
#else
	if (!file_exists("build/test_metal_bf16_convert") || !file_exists("build/test_device_contract_metal")
		|| !file_exists("build/test_metal_kernels")) {
		fprintf(stderr, "FAIL test_metal_suite: required Metal 4.0 test binaries missing\n");
		return 1;
	}
	if (run_cmd_expect("build/test_metal_bf16_convert 2>&1",
			"PASS the shared bf16 conversion", "PASS the shared FP8 and FP4 decoders") != 0)
		return 1;
	if (run_cmd_expect("build/test_device_contract_metal 2>&1",
			"PASS device contract (metal backend)", NULL) != 0)
		return 1;
	if (run_cmd_expect("build/test_metal_kernels 2>&1", "PASS metal kernels", NULL) != 0)
		return 1;
	printf("PASS test_metal_suite (IT-03 + bf16_convert + device_contract_metal + metal_kernels)\n");
	return 0;
#endif
}
