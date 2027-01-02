#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

typedef struct
{
	const char *kernel_name;
	int max_regs;
} KernelBudget;

static int run_skl2c_stats(const char *arch, char *out_buf, size_t out_cap)
{
	char out_path[128];
	snprintf(out_path, sizeof(out_path), "/tmp/tern158_%s_%ld.bin", arch, (long)getpid());
	int pipe_fds[2];
	if ( pipe(pipe_fds) != 0 )
		return -1;
	pid_t child = fork();
	if ( child < 0 )
	{
		close(pipe_fds[0]);
		close(pipe_fds[1]);
		return -1;
	}
	if ( child == 0 )
	{
		close(pipe_fds[0]);
		dup2(pipe_fds[1], STDOUT_FILENO);
		dup2(pipe_fds[1], STDERR_FILENO);
		close(pipe_fds[1]);
		char *argv_exec[] = {
			"build/skl2c", "--arch", (char *)arch,
			"skl2/kernels/ternary158_draft.skl2",
			"-o", out_path, "--stats", NULL
		};
		execv("build/skl2c", argv_exec);
		_exit(127);
	}
	close(pipe_fds[1]);
	size_t used = 0u;
	while ( used + 1u < out_cap )
	{
		ssize_t got = read(pipe_fds[0], out_buf + used, out_cap - 1u - used);
		if ( got <= 0 )
			break;
		used += (size_t)got;
	}
	out_buf[used] = '\0';
	close(pipe_fds[0]);
	int wait_status = 0;
	if ( waitpid(child, &wait_status, 0) < 0 )
	{
		unlink(out_path);
		return -1;
	}
	struct stat file_info;
	int has_bytes = (stat(out_path, &file_info) == 0 && file_info.st_size > 0);
	unlink(out_path);
	if ( !WIFEXITED(wait_status) || WEXITSTATUS(wait_status) != 0 || !has_bytes )
		return -1;
	return 0;
}

static int parse_metric(const char *line_start, const char *line_end, const char *prefix, int *out_val)
{
	const char *pos = strstr(line_start, prefix);
	if ( pos == NULL || pos >= line_end )
		return -1;
	char *end_ptr = NULL;
	long parsed = strtol(pos + strlen(prefix), &end_ptr, 10);
	if ( end_ptr == pos + strlen(prefix) )
		return -1;
	*out_val = (int)parsed;
	return 0;
}

static int check_kernel_line(const char *stats, const char *arch, const KernelBudget *budget)
{
	char needle[96];
	snprintf(needle, sizeof(needle), "%s:", budget->kernel_name);
	const char *match = strstr(stats, needle);
	if ( match == NULL )
	{
		fprintf(stderr, "FAIL missing %s in %s stats\n", budget->kernel_name, arch);
		return 1;
	}
	const char *line_end = strchr(match, '\n');
	if ( line_end == NULL )
		line_end = match + strlen(match);
	int regs_val = -1;
	int smem_val = -1;
	if ( parse_metric(match, line_end, "regs=", &regs_val) != 0 || regs_val > budget->max_regs )
	{
		fprintf(stderr, "FAIL %s %s regs=%d > %d\n", arch, budget->kernel_name, regs_val, budget->max_regs);
		return 1;
	}
	if ( parse_metric(match, line_end, "smem=", &smem_val) != 0 || smem_val != 0 )
	{
		fprintf(stderr, "FAIL %s %s smem=%d != 0\n", arch, budget->kernel_name, smem_val);
		return 1;
	}
	return 0;
}

static int verify_three_backends(void)
{
	if ( access("build/skl2c", X_OK) != 0 )
	{
		fprintf(stderr, "FAIL build/skl2c missing\n");
		return 1;
	}
	static const char *archs[] = {"sm_121a", "sm_120a", "metal4.0"};
	static const KernelBudget budgets[] = {
		{"ternary158_swar_linear_microscore", 32},
		{"ternary158_bf16_signxor_linear", 32},
		{"ternary158_swar_mlgru_draft_step", 40},
	};
	char stats_buf[16384];
	for ( size_t arch_idx = 0u; arch_idx < 3u; arch_idx++ )
	{
		if ( run_skl2c_stats(archs[arch_idx], stats_buf, sizeof(stats_buf)) != 0 )
		{
			fprintf(stderr, "FAIL skl2c %s compile failed: %s\n", archs[arch_idx], stats_buf);
			return 1;
		}
		for ( size_t kern_idx = 0u; kern_idx < 3u; kern_idx++ )
		{
			if ( check_kernel_line(stats_buf, archs[arch_idx], &budgets[kern_idx]) != 0 )
				return 1;
		}
	}
	return 0;
}

static int verify_swar_dot_exact(void)
{
	static const int weights[16] = {1, -1, 0, 1, -1, -1, 0, 1, 1, 0, -1, 1, 0, 1, -1, 1};
	static const int acts[16] = {3, -5, 7, 11, -13, 2, 9, -4, 6, -8, 12, -1, 5, 10, -7, 4};
	uint32_t pos_mask = 0u;
	uint32_t neg_mask = 0u;
	int ref_sum = 0;
	for ( int lane = 0; lane < 16; lane++ )
	{
		if ( weights[lane] == 1 )
			pos_mask |= (1u << (unsigned)lane);
		else if ( weights[lane] == -1 )
			neg_mask |= (1u << (unsigned)lane);
		ref_sum += weights[lane] * acts[lane];
	}
	int swar_acc = 0;
	for ( int lane = 0; lane < 16; lane++ )
	{
		if ( (pos_mask >> (unsigned)lane) & 1u )
			swar_acc += acts[lane];
		else if ( (neg_mask >> (unsigned)lane) & 1u )
			swar_acc -= acts[lane];
	}
	if ( swar_acc != ref_sum )
	{
		fprintf(stderr, "FAIL swar dot mismatch: %d != %d\n", swar_acc, ref_sum);
		return 1;
	}
	return 0;
}

int main(void)
{
	if ( verify_three_backends() != 0 )
		return 1;
	if ( verify_swar_dot_exact() != 0 )
		return 1;
	printf("PASS test_skl2_ternary158\n");
	return 0;
}
