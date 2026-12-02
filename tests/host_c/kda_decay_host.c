#include "tests/host_c/h1_emu.h"
#include "build/skl2_k3_embedded.h"

#include <stdio.h>
#include <stdlib.h>

#define MAXIMUM_CASES 64u
#define HEAD_DIM 128u

static int32_t ParseFloat(const char *text, float *value)
{
	char *end;
	*value = strtof(text, &end);
	return(end != text && *end == '\0' ? 0 : -1);
}

int main(int argc, char **argv)
{
	static uint16_t dummy_q[MAXIMUM_CASES * HEAD_DIM];
	static uint16_t dummy_k[MAXIMUM_CASES * HEAD_DIM];
	static uint16_t logit[MAXIMUM_CASES * HEAD_DIM];
	static uint16_t dummy_beta[MAXIMUM_CASES];
	static float bias[MAXIMUM_CASES * HEAD_DIM];
	static float scale[MAXIMUM_CASES];
	static float retention[MAXIMUM_CASES * HEAD_DIM];
	static float dummy_wg[MAXIMUM_CASES];
	float minimum, value;
	uint32_t count, index;
	H1EmuInit();
	if ( argc < 5 || argc % 3 != 2 || (uint32_t)(argc - 2) / 3u > MAXIMUM_CASES || ParseFloat(argv[1], &minimum) != 0 )
	{
		fprintf(stderr, "usage: %s MINIMUM_LOG_DECAY (LOGIT HEAD_LOG_SCALE CHANNEL_BIAS)...\n", argv[0]);
		return(2);
	}
	count = (uint32_t)(argc - 2) / 3u;
	memset(dummy_q, 0, sizeof(dummy_q));
	memset(dummy_k, 0, sizeof(dummy_k));
	memset(logit, 0, sizeof(logit));
	memset(bias, 0, sizeof(bias));
	memset(dummy_beta, 0, sizeof(dummy_beta));
	for ( index = 0u; index < count; ++index )
	{
		if ( ParseFloat(argv[2u + 3u * index], &value) != 0 ||
			ParseFloat(argv[3u + 3u * index], &scale[index]) != 0 ||
			ParseFloat(argv[4u + 3u * index], &bias[index * HEAD_DIM]) != 0 )
		{
			fprintf(stderr, "case %u is not three numbers\n", index);
			return(2);
		}
		logit[index * HEAD_DIM] = LmFloatToBf16(value);
		retention[index * HEAD_DIM] = -1.0f;
	}
	if ( K3Skl2_k3_kda_prep_finish_128((count + 3u) / 4u, 1u, 1u, 0u, 1u, 0,
			dummy_q, dummy_k, logit, bias, scale, dummy_beta, retention, dummy_wg,
			count, minimum, 1e-6f, 1u) != SPARK_GPU_SUCCESS )
		return(3);
	for ( index = 0u; index < count; ++index )
		printf("%.9g %.9g\n", (double)LmBf16ToFloat(logit[index * HEAD_DIM]), (double)retention[index * HEAD_DIM]);
	return(0);
}
