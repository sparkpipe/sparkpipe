#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum {
	SP_TEL_NODE_CAP = 128,
	SP_TEL_PATH_CAP = 1024,
	SP_TEL_LINE_CAP = 512
};

typedef struct {
	uint64_t total;
	uint64_t idle;
	bool valid;
} SpCpuSample;

typedef struct {
	double total_mib;
	double avail_mib;
	double used_mib;
	double used_pct;
	double swap_total_mib;
	double swap_used_mib;
} SpMemSample;

typedef struct {
	double max_c;
	double avg_c;
	int32_t count;
} SpThermalSample;

typedef struct {
	char node[SP_TEL_NODE_CAP];
	char out_dir[SP_TEL_PATH_CAP];
	double interval_sec;
	double duration_sec;
	bool once;
} SpTelConfig;

static volatile sig_atomic_t g_stop = 0;

static void HandleSignal(int32_t signo)
{
	(void)signo;
	g_stop = 1;
}

static SpCpuSample ReadCpuSample(void)
{
	SpCpuSample out;
	FILE *fp = fopen("/proc/stat", "r");
	char line[SP_TEL_LINE_CAP];
	uint64_t vals[10];
	int32_t count;
	int32_t idx;
	memset(&out, 0, sizeof(out));
	memset(vals, 0, sizeof(vals));
	if (fp == NULL) {
		return out;
	}
	if (fgets(line, (int32_t)sizeof(line), fp) != NULL &&
		strncmp(line, "cpu ", sizeof("cpu ") - 1u) == 0) {
		count = sscanf(
			line + sizeof("cpu ") - 1u,
			"%" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64
			" %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64,
			&vals[0], &vals[1], &vals[2], &vals[3], &vals[4],
			&vals[5], &vals[6], &vals[7], &vals[8], &vals[9]);
		if (count >= 4) {
			for (idx = 0; idx < count; idx++) {
				out.total += vals[idx];
			}
			out.idle = vals[3] + (count > 4 ? vals[4] : 0u);
			out.valid = true;
		}
	}
	fclose(fp);
	return out;
}

static double ComputeCpuPct(const SpCpuSample *prev, const SpCpuSample *cur)
{
	uint64_t delta_total;
	uint64_t delta_idle;
	if (!prev->valid || !cur->valid || cur->total <= prev->total) {
		return 0.0;
	}
	delta_total = cur->total - prev->total;
	delta_idle = cur->idle >= prev->idle ? (cur->idle - prev->idle) : 0u;
	if (delta_idle > delta_total) {
		return 0.0;
	}
	return 100.0 * (double)(delta_total - delta_idle) / (double)delta_total;
}

static void ReadLoadAvg(double loads[3])
{
	FILE *fp = fopen("/proc/loadavg", "r");
	loads[0] = 0.0;
	loads[1] = 0.0;
	loads[2] = 0.0;
	if (fp == NULL) {
		return;
	}
	if (fscanf(fp, "%lf %lf %lf", &loads[0], &loads[1], &loads[2]) != 3) {
		loads[0] = 0.0;
		loads[1] = 0.0;
		loads[2] = 0.0;
	}
	fclose(fp);
}

static void ApplyMemField(SpMemSample *mem, double *swap_free, const char *key, double mib)
{
	if (strcmp(key, "MemTotal") == 0) {
		mem->total_mib = mib;
	} else if (strcmp(key, "MemAvailable") == 0) {
		mem->avail_mib = mib;
	} else if (strcmp(key, "SwapTotal") == 0) {
		mem->swap_total_mib = mib;
	} else if (strcmp(key, "SwapFree") == 0) {
		*swap_free = mib;
	}
}

static SpMemSample ReadMemInfo(void)
{
	SpMemSample mem;
	FILE *fp = fopen("/proc/meminfo", "r");
	char line[SP_TEL_LINE_CAP];
	double swap_free = 0.0;
	memset(&mem, 0, sizeof(mem));
	if (fp == NULL) {
		return mem;
	}
	while (fgets(line, (int32_t)sizeof(line), fp) != NULL) {
		char key[64];
		double kib = 0.0;
		if (sscanf(line, "%63[^:]: %lf", key, &kib) == 2) {
			ApplyMemField(&mem, &swap_free, key, kib / 1024.0);
		}
	}
	fclose(fp);
	mem.used_mib = mem.total_mib > mem.avail_mib ? (mem.total_mib - mem.avail_mib) : 0.0;
	mem.used_pct = mem.total_mib > 0.0 ? (100.0 * mem.used_mib / mem.total_mib) : 0.0;
	mem.swap_used_mib =
		mem.swap_total_mib > swap_free ? (mem.swap_total_mib - swap_free) : 0.0;
	return mem;
}

static void SampleThermalZone(const char *name, SpThermalSample *therm, double *sum)
{
	char path[SP_TEL_PATH_CAP];
	FILE *fp;
	double raw = 0.0;
	int32_t written;
	if (strncmp(name, "thermal_zone", sizeof("thermal_zone") - 1u) != 0) {
		return;
	}
	written = snprintf(path, sizeof(path), "/sys/class/thermal/%s/temp", name);
	if (written < 0 || (size_t)written >= sizeof(path)) {
		return;
	}
	fp = fopen(path, "r");
	if (fp == NULL) {
		return;
	}
	if (fscanf(fp, "%lf", &raw) == 1) {
		if (raw > 1000.0) {
			raw /= 1000.0;
		}
		if (therm->count == 0 || raw > therm->max_c) {
			therm->max_c = raw;
		}
		*sum += raw;
		therm->count++;
	}
	fclose(fp);
}

static SpThermalSample ReadThermal(void)
{
	SpThermalSample therm;
	DIR *dir = opendir("/sys/class/thermal");
	double sum = 0.0;
	memset(&therm, 0, sizeof(therm));
	if (dir == NULL) {
		return therm;
	}
	for (;;) {
		struct dirent *ent = readdir(dir);
		if (ent == NULL) {
			break;
		}
		SampleThermalZone(ent->d_name, &therm, &sum);
	}
	closedir(dir);
	if (therm.count > 0) {
		therm.avg_c = sum / (double)therm.count;
	}
	return therm;
}

static void FormatUtcNow(char *buf, size_t cap)
{
	time_t now = time(NULL);
	struct tm utc_tm;
	memset(&utc_tm, 0, sizeof(utc_tm));
	(void)gmtime_r(&now, &utc_tm);
	(void)strftime(buf, cap, "%Y-%m-%dT%H:%M:%SZ", &utc_tm);
}

static int32_t EnsureDir(const char *dir)
{
	struct stat st;
	if (stat(dir, &st) == 0 && S_ISDIR(st.st_mode)) {
		return 0;
	}
	if (mkdir(dir, 0755) == 0 || errno == EEXIST) {
		return 0;
	}
	return -1;
}

static bool IsValidNodeName(const char *name)
{
	const uint8_t *cursor;
	if (name == NULL || name[0] == '\0') {
		return false;
	}
	if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0 || strstr(name, "..") != NULL) {
		return false;
	}
	for (cursor = (const uint8_t *)name; *cursor != 0u; ++cursor) {
		uint8_t ch = *cursor;
		if (!isalnum(ch) && ch != '.' && ch != '_' && ch != '-') {
			return false;
		}
	}
	return true;
}

static void JsonEscapeNode(const char *src, char *dst, size_t cap)
{
	size_t w = 0u;
	size_t i;
	for (i = 0u; src[i] != '\0'; ++i) {
		uint8_t ch = (uint8_t)src[i];
		if (ch == '"' || ch == '\\') {
			if (w + 2u >= cap) {
				break;
			}
			dst[w++] = '\\';
			dst[w++] = (char)ch;
		} else if (ch < 0x20u) {
			if (w + 6u >= cap) {
				break;
			}
			w += (size_t)snprintf(dst + w, cap - w, "\\u%04x", (uint32_t)ch);
		} else {
			if (w + 1u >= cap) {
				break;
			}
			dst[w++] = (char)ch;
		}
	}
	dst[w] = '\0';
}

static void PrintUsage(FILE *fp)
{
	fprintf(
		fp,
		"usage: sparkpipe_telemetryd [--node <name>] [--interval <sec>]"
		" [--duration <sec>] [--out-dir <dir|->] [--once]\n");
}

static bool ParseSecArg(const char *str, bool allow_zero, double max_val, double *out)
{
	char *end = NULL;
	double val;
	if (str == NULL || str[0] == '\0') {
		return false;
	}
	val = strtod(str, &end);
	if (end == str || *end != '\0' || !isfinite(val) || signbit(val)) {
		return false;
	}
	if ((allow_zero ? (val < 0.0) : (val <= 0.0)) || val > max_val) {
		return false;
	}
	*out = val;
	return true;
}

static int32_t ParseCliOption(int32_t argc, char **argv, int32_t *idx, SpTelConfig *cfg)
{
	const char *arg = argv[*idx];
	if (strcmp(arg, "--node") == 0 && *idx + 1 < argc) {
		snprintf(cfg->node, sizeof(cfg->node), "%s", argv[++(*idx)]);
		return 1;
	}
	if (strcmp(arg, "--out-dir") == 0 && *idx + 1 < argc) {
		snprintf(cfg->out_dir, sizeof(cfg->out_dir), "%s", argv[++(*idx)]);
		return 1;
	}
	if (strcmp(arg, "--once") == 0) {
		cfg->once = true;
		return 1;
	}
	if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
		PrintUsage(stdout);
		return 0;
	}
	return -1;
}

static int32_t ParseTimingOption(int32_t argc, char **argv, int32_t *idx, SpTelConfig *cfg)
{
	const char *flag = argv[*idx];
	if (strcmp(flag, "--interval") == 0 && *idx + 1 < argc) {
		if (!ParseSecArg(argv[++(*idx)], false, 86400.0, &cfg->interval_sec)) {
			fprintf(stderr, "sparkpipe_telemetryd: invalid --interval '%s'\n", argv[*idx]);
			PrintUsage(stderr);
			return 2;
		}
		return 1;
	}
	if (strcmp(flag, "--duration") == 0 && *idx + 1 < argc) {
		if (!ParseSecArg(argv[++(*idx)], true, 315360000.0, &cfg->duration_sec)) {
			fprintf(stderr, "sparkpipe_telemetryd: invalid --duration '%s'\n", argv[*idx]);
			PrintUsage(stderr);
			return 2;
		}
		return 1;
	}
	fprintf(stderr, "sparkpipe_telemetryd: unknown option %s\n", flag);
	PrintUsage(stderr);
	return 2;
}

static int32_t ParseCliArgs(int32_t argc, char **argv, SpTelConfig *cfg)
{
	int32_t idx;
	memset(cfg, 0, sizeof(*cfg));
	cfg->interval_sec = 5.0;
	if (gethostname(cfg->node, sizeof(cfg->node) - 1u) != 0) {
		snprintf(cfg->node, sizeof(cfg->node), "unknown");
	}
	cfg->node[sizeof(cfg->node) - 1u] = '\0';
	snprintf(cfg->out_dir, sizeof(cfg->out_dir), "-");
	for (idx = 1; idx < argc; idx++) {
		int32_t rc = ParseCliOption(argc, argv, &idx, cfg);
		if (rc < 0) {
			rc = ParseTimingOption(argc, argv, &idx, cfg);
		}
		if (rc != 1) {
			return rc;
		}
	}
	if (!IsValidNodeName(cfg->node)) {
		fprintf(stderr, "sparkpipe_telemetryd: invalid --node name '%s'\n", cfg->node);
		return 2;
	}
	return -1;
}

static FILE *OpenOutputFile(const SpTelConfig *cfg)
{
	char out_path[SP_TEL_PATH_CAP + SP_TEL_NODE_CAP + 16];
	int32_t written;
	FILE *fp;
	if (strcmp(cfg->out_dir, "-") == 0) {
		return stdout;
	}
	if (EnsureDir(cfg->out_dir) != 0) {
		fprintf(stderr, "sparkpipe_telemetryd: cannot create %s: %s\n",
			cfg->out_dir, strerror(errno));
		return NULL;
	}
	written = snprintf(out_path, sizeof(out_path), "%s/%s.jsonl", cfg->out_dir, cfg->node);
	if (written < 0 || (size_t)written >= sizeof(out_path)) {
		fprintf(stderr, "sparkpipe_telemetryd: output path too long\n");
		return NULL;
	}
	fp = fopen(out_path, "a");
	if (fp == NULL) {
		fprintf(stderr, "sparkpipe_telemetryd: cannot open %s: %s\n",
			out_path, strerror(errno));
	}
	return fp;
}

static bool WriteSampleLine(FILE *out_fp, const char *node_json, SpCpuSample *prev_cpu)
{
	char ts[32];
	SpCpuSample cur_cpu = ReadCpuSample();
	double cpu_pct = ComputeCpuPct(prev_cpu, &cur_cpu);
	double loads[3];
	SpMemSample mem = ReadMemInfo();
	SpThermalSample therm = ReadThermal();
	int32_t rc;
	*prev_cpu = cur_cpu;
	ReadLoadAvg(loads);
	FormatUtcNow(ts, sizeof(ts));
	rc = fprintf(
		out_fp,
		"{\"ts\":\"%s\",\"node\":\"%s\",\"cpu_pct\":%.2f,\"load1\":%.2f,\"load5\":%.2f,"
		"\"load15\":%.2f,\"mem_total_mib\":%.2f,\"mem_available_mib\":%.2f,"
		"\"mem_used_mib\":%.2f,\"mem_used_pct\":%.2f,\"swap_total_mib\":%.2f,"
		"\"swap_used_mib\":%.2f,\"temp_max_c\":%.2f,\"temp_avg_c\":%.2f,\"temp_count\":%" PRId32 "}\n",
		ts, node_json, cpu_pct, loads[0], loads[1], loads[2],
		mem.total_mib, mem.avail_mib, mem.used_mib, mem.used_pct,
		mem.swap_total_mib, mem.swap_used_mib, therm.max_c, therm.avg_c, therm.count);
	return rc >= 0 && fflush(out_fp) == 0;
}

static void SleepInterval(double interval_sec)
{
	struct timespec req;
	int64_t nsec;
	req.tv_sec = (time_t)interval_sec;
	nsec = (int64_t)((interval_sec - (double)req.tv_sec) * 1e9);
	if (nsec < 0) {
		nsec = 0;
	} else if (nsec >= 1000000000) {
		req.tv_sec += (time_t)(nsec / 1000000000);
		nsec %= 1000000000;
	}
	req.tv_nsec = nsec;
	(void)nanosleep(&req, NULL);
}

static int32_t RunTelemetryLoop(const SpTelConfig *cfg, FILE *out_fp)
{
	char node_json[SP_TEL_NODE_CAP * 2];
	SpCpuSample prev_cpu = ReadCpuSample();
	time_t start_time = time(NULL);
	int32_t failed = 0;
	JsonEscapeNode(cfg->node, node_json, sizeof(node_json));
	while (!g_stop) {
		if (!WriteSampleLine(out_fp, node_json, &prev_cpu)) {
			fprintf(stderr, "sparkpipe_telemetryd: write failed: %s\n", strerror(errno));
			failed = 1;
			break;
		}
		if (cfg->once) {
			break;
		}
		if (cfg->duration_sec > 0.0 && difftime(time(NULL), start_time) >= cfg->duration_sec) {
			break;
		}
		SleepInterval(cfg->interval_sec);
	}
	if (out_fp != stdout && fclose(out_fp) != 0) {
		failed = 1;
	}
	return failed;
}

int main(int argc, char **argv)
{
	SpTelConfig cfg;
	struct sigaction sa;
	FILE *out_fp;
	int32_t cli_rc = ParseCliArgs((int32_t)argc, argv, &cfg);
	if (cli_rc >= 0) {
		return cli_rc;
	}
	out_fp = OpenOutputFile(&cfg);
	if (out_fp == NULL) {
		return 1;
	}
	memset(&sa, 0, sizeof(sa));
	sa.sa_handler = HandleSignal;
	sigemptyset(&sa.sa_mask);
	(void)sigaction(SIGINT, &sa, NULL);
	(void)sigaction(SIGTERM, &sa, NULL);
	return RunTelemetryLoop(&cfg, out_fp);
}
