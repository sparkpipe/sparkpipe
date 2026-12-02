#include "tests/host_c/h2_emu.h"
#include "inference/kernels/topk.h"

#include <stdio.h>

#define EXPERTS 32u
#define TOP_K 6u
#define ROWS 8u

static float NextRandom(uint32_t *state)
{
	*state = (*state * 1664525u) + 1013904223u;
	return (float)((*state >> 8u) & 0xffffu) / 32768.0f - 1.0f;
}

int main(void)
{
	static uint16_t logits[ROWS * EXPERTS];
	static float bias[EXPERTS];
	static uint32_t chosen[ROWS * TOP_K];
	static uint32_t fault;
	static float weights[ROWS * TOP_K];
	uint32_t seed = 987654321u, row, expert;

	H2EmuInstall();
	for ( expert = 0u; expert < EXPERTS; ++expert )
		bias[expert] = NextRandom(&seed) * 0.4f;
	for ( row = 0u; row < ROWS; ++row )
		for ( expert = 0u; expert < EXPERTS; ++expert )
			logits[(row * EXPERTS) + expert] = LmFloatToBf16(NextRandom(&seed) * 3.0f);

	printf("EXPERTS %u TOP_K %u ROWS %u\n", EXPERTS, TOP_K, ROWS);
	for ( expert = 0u; expert < EXPERTS; ++expert )
		printf("bias %.9g\n", (double)bias[expert]);
	for ( row = 0u; row < ROWS; ++row )
		for ( expert = 0u; expert < EXPERTS; ++expert )
			printf("logit %.9g\n", (double)LmBf16ToFloat(logits[(row * EXPERTS) + expert]));

	if ( LmTopkSmallLaunchC(ROWS, 0, EXPERTS, TOP_K, 1u, 1u, 1u, LM_TOPK_SCORE_SIGMOID,
		chosen, weights, bias, logits, 1.0f, &fault, 0) != SPARK_GPU_SUCCESS )
		return 1;

	for ( row = 0u; row < ROWS; ++row )
		for ( expert = 0u; expert < TOP_K; ++expert )
			printf("pick %u\nweight %.9g\n",
				chosen[(row * TOP_K) + expert],
				(double)weights[(row * TOP_K) + expert]);
	return 0;
}
