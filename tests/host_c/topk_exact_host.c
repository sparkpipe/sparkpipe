#include "tests/host_c/h2_emu.h"
#include "inference/kernels/topk_exact.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HOST_MAX_ROWS 3u
#define HOST_MAX_N 8192u
#define HOST_MAX_K 600u
#define HOST_REPEATS 4u

static uint32_t host_state = 13579u;

static float HostUniform(void)
{
	host_state = host_state * 1664525u + 1013904223u;
	return (float)(host_state >> 8u) / 16777216.0f;
}

static uint32_t HostKey(float value)
{
	uint32_t bits;
	memcpy(&bits, &value, sizeof(bits));
	return bits ^ ((bits >> 31u) != 0u ? 0xffffffffu : 0x80000000u);
}

static void HostReference(const float *scores, uint32_t n, uint32_t k, uint32_t *out)
{
	static uint8_t taken[HOST_MAX_N];
	uint32_t pick, index, best, emitted;
	memset(taken, 0, sizeof(taken));
	for ( pick = 0u; pick < k && pick < n; ++pick )
	{
		best = UINT32_MAX;
		for ( index = 0u; index < n; ++index )
			if ( taken[index] == 0u && (best == UINT32_MAX || HostKey(scores[index]) > HostKey(scores[best])) )
				best = index;
		if ( best >= HOST_MAX_N )
			break;
		taken[best] = 1u;
	}
	for ( emitted = 0u, index = 0u; index < n; ++index )
		if ( taken[index] != 0u )
			out[emitted++] = index;
	for ( ; emitted < k; ++emitted )
		out[emitted] = 0xffffffffu;
}

static void HostCheck(const char *name, const float *scores, uint32_t rows, uint32_t n, uint32_t k)
{
	static uint32_t got[HOST_MAX_ROWS * HOST_MAX_K], first[HOST_MAX_ROWS * HOST_MAX_K], want[HOST_MAX_K];
	static float scratch_values[HOST_MAX_ROWS * (HOST_MAX_N + HOST_MAX_K) * 2u];
	static uint32_t scratch_positions[HOST_MAX_ROWS * (HOST_MAX_N + HOST_MAX_K) * 2u];
	uint32_t repeat, row, index;
	const uint32_t chunk = 2u * k + 8u;
	for ( repeat = 0u; repeat < HOST_REPEATS; ++repeat )
	{
		memset(got, 0xab, sizeof(got));
		if ( LmTopkExactRowsLaunchC(scores, rows, n, k, got, 0, 0, 0, 0, 0u, 1u) != SPARK_GPU_SUCCESS )
		{
			fprintf(stderr, "FAIL %s: single-CTA launch failed\n", name);
			exit(1);
		}
		if ( repeat == 0u )
			memcpy(first, got, sizeof(got));
		else if ( memcmp(first, got, (size_t)rows * k * sizeof(uint32_t)) != 0 )
		{
			fprintf(stderr, "FAIL %s: repeat %u selected a different set or order\n", name, repeat);
			exit(1);
		}
	}
	for ( row = 0u; row < rows; ++row )
	{
		HostReference(scores + (uint64_t)row * n, n, k, want);
		for ( index = 0u; index < k; ++index )
			if ( first[row * k + index] != want[index] )
			{
				fprintf(stderr, "FAIL %s: row %u slot %u holds %u, exact top-%u in index order holds %u\n",
					name, row, index, first[row * k + index], k, want[index]);
				exit(1);
			}
	}
	memset(got, 0xab, sizeof(got));
	if ( LmTopkExactLaunchC(scores, rows, n, k, chunk, HOST_MAX_ROWS, scratch_values, scratch_positions,
		(uint64_t)HOST_MAX_ROWS * (HOST_MAX_N + HOST_MAX_K) * 2u, got, 0, 0, 0, 0, 0u, 1u) != SPARK_GPU_SUCCESS ||
		memcmp(first, got, (size_t)rows * k * sizeof(uint32_t)) != 0 )
	{
		fprintf(stderr, "FAIL %s: the chunked selection (chunk %u, %llu candidates per row) differs from the one-CTA selection\n",
			name, chunk, (unsigned long long)LmTopkExactCandidateEntries(n, k, chunk));
		exit(1);
	}
	printf("PASS %s rows=%u n=%u k=%u (chunked levels equal)\n", name, rows, n, k);
}

static void HostHighBucketLast(void)
{
	static float scores[8];
	uint32_t index;
	for ( index = 0u; index < 7u; ++index )
		scores[index] = 1.0f + 0.01f * (float)index;
	scores[7] = 5.0f;
	HostCheck("higher bucket after a full threshold bucket", scores, 1u, 8u, 2u);
}

static void HostQuantizedTies(void)
{
	static float scores[HOST_MAX_ROWS * 1000u];
	uint32_t index;
	for ( index = 0u; index < HOST_MAX_ROWS * 1000u; ++index )
		scores[index] = floorf(HostUniform() * 20.0f) / 20.0f - 0.5f;
	HostCheck("ties at the threshold keep the lowest indices", scores, HOST_MAX_ROWS, 1000u, 100u);
}

static void HostPoolsBeyondContext(void)
{
	static float scores[600];
	uint32_t index;
	for ( index = 0u; index < 600u; ++index )
		scores[index] = index < 550u ? HostUniform() * 4.0f - 2.0f : -INFINITY;
	HostCheck("pools past the context never displace valid pools", scores, 1u, 600u, 512u);
}

static void HostShortRow(void)
{
	static float scores[5] = { 0.5f, -1.0f, 2.0f, 0.0f, 1.0f };
	HostCheck("fewer candidates than k", scores, 1u, 5u, 8u);
}

static void HostLongContext(void)
{
	static float scores[HOST_MAX_N];
	uint32_t index;
	for ( index = 0u; index < HOST_MAX_N; ++index )
		scores[index] = HostUniform() * 8.0f - 4.0f;
	HostCheck("32K-token context of 4-token pools", scores, 1u, HOST_MAX_N, 512u);
}

static void HostChunkedContextTail(void)
{
	static float scores[HOST_MAX_ROWS * 4000u];
	uint32_t row, index;
	for ( row = 0u; row < HOST_MAX_ROWS; ++row )
		for ( index = 0u; index < 4000u; ++index )
			scores[row * 4000u + index] = index < 150u + 40u * row ? floorf(HostUniform() * 8.0f) : -INFINITY;
	HostCheck("rows shorter than k inside a long wave keep their lowest padding positions across chunks", scores, HOST_MAX_ROWS, 4000u, 200u);
}

int main(void)
{
	H2EmuInstall();
	HostHighBucketLast();
	HostQuantizedTies();
	HostPoolsBeyondContext();
	HostShortRow();
	HostLongContext();
	HostChunkedContextTail();
	return 0;
}
