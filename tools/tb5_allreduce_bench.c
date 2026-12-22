#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "inference/runner/device_collective.h"
#include "sparkpipe/spark_device.h"

typedef struct BenchConfig
{
	uint32_t tp;
	uint32_t rank;
	uint32_t have_rank;
	uint16_t port;
	int32_t iters;
	int32_t warmup;
	const char *hosts_arg;
	const char *hosts[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	char host_buf[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][128];
} BenchConfig;

typedef struct BenchMetrics
{
	double med_us[4];
	double p90_us[4];
	double alg_gbs[4];
	double bus_gbs[4];
	double bus_gbps[4];
} BenchMetrics;

static uint64_t BenchNowNs(void)
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

static void SortSamples(uint64_t *samples, int32_t count)
{
	for (int32_t i = 1; i < count; i++) {
		uint64_t key = samples[i];
		int32_t j = i - 1;
		while (j >= 0 && samples[j] > key) {
			samples[j + 1] = samples[j];
			j--;
		}
		samples[j + 1] = key;
	}
}

static float Bf16Decode(uint16_t v)
{
	const uint32_t bits = (uint32_t)v << 16u;
	float f = 0.0f;
	memcpy(&f, &bits, sizeof(f));
	return f;
}

static uint16_t Bf16Encode(float f)
{
	uint32_t bits = 0u;
	memcpy(&bits, &f, sizeof(bits));
	return (uint16_t)((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

static void BenchReduce(uint16_t *dst, const uint16_t *lanes, uint32_t tp, size_t elems)
{
	for (size_t i = 0u; i < elems; i++) {
		float sum = 0.0f;
		for (uint32_t r = 0u; r < tp; r++) {
			sum += Bf16Decode(lanes[(size_t)r * elems + i]);
		}
		dst[i] = Bf16Encode(sum);
	}
}

static int32_t ParseOneOpt(BenchConfig *cfg, int32_t argc, char **argv, int32_t *idx)
{
	int32_t i = *idx;
	if (i + 1 >= argc) {
		return 0;
	}
	const char *k = argv[i];
	const char *v = argv[i + 1];
	*idx = i + 1;
	if (strcmp(k, "--tp") == 0) {
		cfg->tp = (uint32_t)strtoul(v, 0, 10);
		return 1;
	}
	if (strcmp(k, "--rank") == 0) {
		cfg->rank = (uint32_t)strtoul(v, 0, 10);
		cfg->have_rank = 1u;
		return 1;
	}
	if (strcmp(k, "--hosts") == 0) {
		cfg->hosts_arg = v;
		return 1;
	}
	if (strcmp(k, "--port") == 0) {
		cfg->port = (uint16_t)strtoul(v, 0, 10);
		return 1;
	}
	if (strcmp(k, "--iters") == 0) {
		cfg->iters = (int32_t)strtol(v, 0, 10);
		return 1;
	}
	if (strcmp(k, "--warmup") == 0) {
		cfg->warmup = (int32_t)strtol(v, 0, 10);
		return 1;
	}
	return 0;
}

static int32_t ValidateConfig(const BenchConfig *cfg)
{
	if (cfg->tp < 2u || cfg->tp > SPARK_DEVICE_COLLECTIVE_MAX_RANKS) {
		return 0;
	}
	if (cfg->have_rank == 0u || cfg->rank >= cfg->tp || cfg->hosts_arg == 0) {
		return 0;
	}
	return cfg->iters > 0 && cfg->warmup >= 0 ? 1 : 0;
}

static uint32_t SplitHosts(BenchConfig *cfg)
{
	uint32_t count = 0u;
	const char *p = cfg->hosts_arg;
	while (*p != '\0' && count < cfg->tp) {
		size_t len = 0u;
		while (*p != '\0' && *p != ',' && len + 1u < sizeof(cfg->host_buf[0])) {
			cfg->host_buf[count][len++] = *p++;
		}
		cfg->host_buf[count][len] = '\0';
		cfg->hosts[count] = cfg->host_buf[count];
		count++;
		if (*p == ',') {
			p++;
		}
	}
	return count;
}

static int32_t ParseBenchConfig(BenchConfig *cfg, int32_t argc, char **argv)
{
	memset(cfg, 0, sizeof(*cfg));
	cfg->port = 48100u;
	cfg->iters = 20;
	cfg->warmup = 5;
	for (int32_t i = 1; i < argc; i++) {
		if (!ParseOneOpt(cfg, argc, argv, &i)) {
			return 2;
		}
	}
	if (!ValidateConfig(cfg)) {
		return 2;
	}
	return SplitHosts(cfg) == cfg->tp ? 0 : 1;
}

typedef struct BenchRunCtx
{
	const BenchConfig *cfg;
	SparkDeviceCollective *coll;
	SparkDeviceQueue *queue;
	uint64_t *samples;
	BenchMetrics *metrics;
} BenchRunCtx;

static int32_t RunStep(const BenchRunCtx *ctx, SparkDeviceBuffer *loc, SparkDeviceBuffer *lanes,
	SparkDeviceBuffer *out, uint64_t sz)
{
	SparkDeviceRange src = { loc, 0u };
	SparkDeviceRange dst = { lanes, 0u };
	if (ctx->coll->exchange(ctx->coll->context, ctx->cfg->rank, ctx->queue, src, 0u, sz, dst) !=
		SPARK_STATUS_OK) {
		return 0;
	}
	BenchReduce((uint16_t *)out->host, (const uint16_t *)lanes->host, ctx->cfg->tp,
		(size_t)(sz / sizeof(uint16_t)));
	return 1;
}

static void RecordSizeMetrics(const BenchRunCtx *ctx, uint32_t s, uint64_t sz)
{
	SortSamples(ctx->samples, ctx->cfg->iters);
	const uint64_t med = ctx->samples[ctx->cfg->iters / 2];
	const uint64_t p90 = ctx->samples[(ctx->cfg->iters * 9) / 10];
	BenchMetrics *m = ctx->metrics;
	m->med_us[s] = (double)med / 1e3;
	m->p90_us[s] = (double)p90 / 1e3;
	m->alg_gbs[s] = med != 0u ? (double)sz / (double)med : 0.0;
	m->bus_gbs[s] = m->alg_gbs[s] * 2.0 * (double)(ctx->cfg->tp - 1u) / (double)ctx->cfg->tp;
	m->bus_gbps[s] = m->bus_gbs[s] * 8.0;
	if (ctx->cfg->rank == 0u) {
		printf("%-10" PRIu64 " %-10.3f %-10.3f %-9.4f %-9.4f %-9.4f\n",
			sz, m->med_us[s], m->p90_us[s], m->alg_gbs[s], m->bus_gbs[s], m->bus_gbps[s]);
		fflush(stdout);
	}
}

static int32_t RunOneSize(const BenchRunCtx *ctx, uint32_t s, uint64_t sz)
{
	const size_t elems = (size_t)(sz / sizeof(uint16_t));
	SparkDeviceBuffer loc = { 0 };
	SparkDeviceBuffer lanes = { 0 };
	SparkDeviceBuffer out = { 0 };
	if (SparkDeviceAllocate(&loc, SPARK_DEVICE_SPACE_SHARED_COHERENT, sz, "bench loc") != SPARK_STATUS_OK ||
		SparkDeviceAllocate(&lanes, SPARK_DEVICE_SPACE_SHARED_COHERENT, sz * ctx->cfg->tp, "bench lanes") !=
			SPARK_STATUS_OK ||
		SparkDeviceAllocate(&out, SPARK_DEVICE_SPACE_SHARED_COHERENT, sz, "bench out") != SPARK_STATUS_OK) {
		return 1;
	}
	uint16_t *lp = (uint16_t *)loc.host;
	for (size_t k = 0u; k < elems; k++) {
		lp[k] = Bf16Encode((float)(ctx->cfg->rank + 1u) * 0.25f);
	}
	for (int32_t w = 0; w < ctx->cfg->warmup; w++) {
		if (!RunStep(ctx, &loc, &lanes, &out, sz)) {
			return 1;
		}
	}
	for (int32_t k = 0; k < ctx->cfg->iters; k++) {
		const uint64_t t0 = BenchNowNs();
		if (!RunStep(ctx, &loc, &lanes, &out, sz)) {
			return 1;
		}
		ctx->samples[k] = BenchNowNs() - t0;
	}
	RecordSizeMetrics(ctx, s, sz);
	(void)SparkDeviceFree(&loc);
	(void)SparkDeviceFree(&lanes);
	(void)SparkDeviceFree(&out);
	return 0;
}

static void PrintJsonSummary(uint32_t tp, const uint64_t *sizes, const BenchMetrics *m)
{
	printf("{\"tp\":%" PRIu32 ",\"results\":[", tp);
	for (uint32_t s = 0u; s < 4u; s++) {
		printf("%s{\"size_bytes\":%" PRIu64 ",\"median_us\":%.3f,\"p90_us\":%.3f,"
			"\"alg_gbs\":%.4f,\"bus_gbs\":%.4f,\"bus_gbps\":%.4f}",
			s != 0u ? "," : "", sizes[s], m->med_us[s], m->p90_us[s],
			m->alg_gbs[s], m->bus_gbs[s], m->bus_gbps[s]);
	}
	printf("]}\n");
}

int main(int argc, char **argv)
{
	static const uint64_t sizes[4] = { 4096ull, 65536ull, 1048576ull, 67108864ull };
	BenchConfig cfg;
	BenchMetrics metrics;
	SparkDeviceCollective coll = { 0 };
	SparkDeviceQueue *queue = 0;
	(void)alarm(90u);
	int32_t parse_rc = ParseBenchConfig(&cfg, (int32_t)argc, argv);
	if (parse_rc != 0) {
		return parse_rc;
	}
	if (SparkDeviceInitialize(0) != SPARK_STATUS_OK) {
		return 1;
	}
	if (SparkDeviceQueueCreate(&queue, "tb5 bench") != SPARK_STATUS_OK ||
		SparkDeviceCollectiveTb5Create(&coll, cfg.tp, cfg.rank, cfg.hosts, cfg.port) != SPARK_STATUS_OK) {
		if (queue != 0) {
			(void)SparkDeviceQueueDestroy(queue);
		}
		(void)SparkDeviceShutdown();
		return 1;
	}
	uint64_t *samples = (uint64_t *)calloc((size_t)cfg.iters, sizeof(uint64_t));
	if (samples == 0) {
		SparkDeviceCollectiveTb5Destroy(&coll);
		(void)SparkDeviceQueueDestroy(queue);
		(void)SparkDeviceShutdown();
		return 1;
	}
	if (cfg.rank == 0u) {
		printf("size_bytes median_us  p90_us     alg_gbs   bus_gbs   bus_gbps\n");
	}
	memset(&metrics, 0, sizeof(metrics));
	BenchRunCtx ctx = { &cfg, &coll, queue, samples, &metrics };
	for (uint32_t s = 0u; s < 4u; s++) {
		if (RunOneSize(&ctx, s, sizes[s]) != 0) {
			free(samples);
			return 1;
		}
	}
	if (cfg.rank == 0u) {
		PrintJsonSummary(cfg.tp, sizes, &metrics);
	}
	free(samples);
	SparkDeviceCollectiveTb5Destroy(&coll);
	(void)SparkDeviceQueueDestroy(queue);
	(void)SparkDeviceShutdown();
	return 0;
}
