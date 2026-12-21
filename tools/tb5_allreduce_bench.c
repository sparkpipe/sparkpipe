#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "inference/runner/device_collective.h"
#include "sparkpipe/spark_device.h"

static uint64_t BenchNowNs(void)
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return((uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec);
}

static int BenchCmpU64(const void *a, const void *b)
{
	const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
	return((x > y) - (x < y));
}

static float BenchBf16ToF32(uint16_t v)
{
	const uint32_t bits = (uint32_t)v << 16u;
	float f = 0.0f;
	memcpy(&f, &bits, sizeof(f));
	return(f);
}

static uint16_t BenchF32ToBf16(float f)
{
	uint32_t bits = 0u;
	memcpy(&bits, &f, sizeof(bits));
	return((uint16_t)((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u));
}

static void BenchReduceBf16(uint16_t *dst, const uint16_t *lanes, uint32_t tp, size_t elems)
{
	for ( size_t i = 0u; i < elems; i++ )
	{
		float sum = 0.0f;
		for ( uint32_t r = 0u; r < tp; r++ ) sum += BenchBf16ToF32(lanes[(size_t)r * elems + i]);
		dst[i] = BenchF32ToBf16(sum);
	}
}

int main(int argc, char **argv)
{
	static const uint64_t sizes[4] = { 4096ull, 65536ull, 1048576ull, 67108864ull };
	uint32_t tp = 0u, rank = 0u, host_count = 0u, have_rank = 0u;
	uint16_t port = 48100u;
	int iters = 20, warmup = 5; (void)alarm(90u);
	const char *hosts_arg = 0, *hosts[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	char host_buf[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][128];
	SparkDeviceCollective coll = { 0 };
	SparkDeviceQueue *queue = 0;
	double med_us[4], p90_us[4], alg_gbs[4], bus_gbs[4], bus_gbps[4];
	for ( int i = 1; i < argc; i++ )
	{
		if ( strcmp(argv[i], "--tp") == 0 && i + 1 < argc ) tp = (uint32_t)strtoul(argv[++i], 0, 10);
		else if ( strcmp(argv[i], "--rank") == 0 && i + 1 < argc ) { rank = (uint32_t)strtoul(argv[++i], 0, 10); have_rank = 1u; }
		else if ( strcmp(argv[i], "--hosts") == 0 && i + 1 < argc ) hosts_arg = argv[++i];
		else if ( strcmp(argv[i], "--port") == 0 && i + 1 < argc ) port = (uint16_t)strtoul(argv[++i], 0, 10);
		else if ( strcmp(argv[i], "--iters") == 0 && i + 1 < argc ) iters = (int)strtol(argv[++i], 0, 10);
		else if ( strcmp(argv[i], "--warmup") == 0 && i + 1 < argc ) warmup = (int)strtol(argv[++i], 0, 10);
		else return(2);
	}
	if ( tp < 2u || tp > SPARK_DEVICE_COLLECTIVE_MAX_RANKS || have_rank == 0u || rank >= tp || hosts_arg == 0 || iters <= 0 || warmup < 0 )
		return(2);
	for ( const char *p = hosts_arg; *p != '\0' && host_count < tp; )
	{
		size_t len = 0u;
		while ( *p != '\0' && *p != ',' && len + 1u < sizeof(host_buf[0]) ) host_buf[host_count][len++] = *p++;
		host_buf[host_count][len] = '\0';
		hosts[host_count] = host_buf[host_count];
		host_count++;
		if ( *p == ',' ) p++;
	}
	if ( host_count != tp || SparkDeviceInitialize(0) != SPARK_STATUS_OK ) return(1);
	if ( SparkDeviceQueueCreate(&queue, "tb5 bench") != SPARK_STATUS_OK ||
		SparkDeviceCollectiveTb5Create(&coll, tp, rank, hosts, port) != SPARK_STATUS_OK )
	{
		if ( queue != 0 ) (void)SparkDeviceQueueDestroy(queue);
		(void)SparkDeviceShutdown();
		return(1);
	}
	uint64_t *samples = (uint64_t *)calloc((size_t)iters, sizeof(uint64_t));
	if ( samples == 0 ) { SparkDeviceCollectiveTb5Destroy(&coll); (void)SparkDeviceQueueDestroy(queue); (void)SparkDeviceShutdown(); return(1); }
	if ( rank == 0u ) printf("size_bytes median_us  p90_us     alg_gbs   bus_gbs   bus_gbps\n");
	for ( uint32_t s = 0u; s < 4u; s++ )
	{
		const uint64_t sz = sizes[s];
		const size_t elems = (size_t)(sz / sizeof(uint16_t));
		SparkDeviceBuffer loc = { 0 }, lanes = { 0 }, out = { 0 };
		if ( SparkDeviceAllocate(&loc, SPARK_DEVICE_SPACE_SHARED_COHERENT, sz, "bench loc") != SPARK_STATUS_OK ||
			SparkDeviceAllocate(&lanes, SPARK_DEVICE_SPACE_SHARED_COHERENT, sz * tp, "bench lanes") != SPARK_STATUS_OK ||
			SparkDeviceAllocate(&out, SPARK_DEVICE_SPACE_SHARED_COHERENT, sz, "bench out") != SPARK_STATUS_OK )
			return(1);
		uint16_t *lp = (uint16_t *)loc.host;
		for ( size_t k = 0u; k < elems; k++ ) lp[k] = BenchF32ToBf16((float)(rank + 1u) * 0.25f);
		for ( int w = 0; w < warmup; w++ )
		{
			if ( coll.exchange(coll.context, rank, queue, (SparkDeviceRange){ &loc, 0u }, 0u, sz, (SparkDeviceRange){ &lanes, 0u }) != SPARK_STATUS_OK )
				return(1);
			BenchReduceBf16((uint16_t *)out.host, (const uint16_t *)lanes.host, tp, elems);
		}
		for ( int k = 0; k < iters; k++ )
		{
			const uint64_t t0 = BenchNowNs();
			if ( coll.exchange(coll.context, rank, queue, (SparkDeviceRange){ &loc, 0u }, 0u, sz, (SparkDeviceRange){ &lanes, 0u }) != SPARK_STATUS_OK )
				return(1);
			BenchReduceBf16((uint16_t *)out.host, (const uint16_t *)lanes.host, tp, elems);
			samples[k] = BenchNowNs() - t0;
		}
		qsort(samples, (size_t)iters, sizeof(uint64_t), BenchCmpU64);
		const uint64_t med = samples[iters / 2], p90 = samples[(iters * 9) / 10];
		med_us[s] = (double)med / 1e3;
		p90_us[s] = (double)p90 / 1e3;
		alg_gbs[s] = med != 0u ? (double)sz / (double)med : 0.0;
		bus_gbs[s] = alg_gbs[s] * 2.0 * (double)(tp - 1u) / (double)tp;
		bus_gbps[s] = bus_gbs[s] * 8.0;
		if ( rank == 0u ) { printf("%-10llu %-10.3f %-10.3f %-9.4f %-9.4f %-9.4f\n", (unsigned long long)sz, med_us[s], p90_us[s], alg_gbs[s], bus_gbs[s], bus_gbps[s]); fflush(stdout); }
		(void)SparkDeviceFree(&loc);
		(void)SparkDeviceFree(&lanes);
		(void)SparkDeviceFree(&out);
	}
	if ( rank == 0u )
	{
		printf("{\"tp\":%u,\"results\":[", tp);
		for ( uint32_t s = 0u; s < 4u; s++ )
			printf("%s{\"size_bytes\":%llu,\"median_us\":%.3f,\"p90_us\":%.3f,\"alg_gbs\":%.4f,\"bus_gbs\":%.4f,\"bus_gbps\":%.4f}",
				s != 0u ? "," : "", (unsigned long long)sizes[s], med_us[s], p90_us[s], alg_gbs[s], bus_gbs[s], bus_gbps[s]);
		printf("]}\n");
	}
	free(samples);
	SparkDeviceCollectiveTb5Destroy(&coll);
	(void)SparkDeviceQueueDestroy(queue);
	(void)SparkDeviceShutdown();
	return(0);
}
