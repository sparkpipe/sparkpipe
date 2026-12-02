#include "tests/host_c/h2_emu.h"
#include "inference/kernels/head.h"

#include <math.h>
#include <stdio.h>

#define TILE 8u
#define TOPK 3u
#define ROWS 2u
#define HIDDEN 16u
#define VOCAB 23u
#define TILES 3u
#define RESTRICTED 9u

static uint32_t seed = 13579u;

static float NextRandom(void)
{
	seed = (seed * 1664525u) + 1013904223u;
	return (float)((seed >> 8u) & 0xffffu) / 32768.0f - 1.0f;
}

static void Emit(const char *tag, const uint16_t *values, uint32_t count)
{
	uint32_t index;
	for ( index = 0u; index < count; ++index )
		printf("%s %.9g\n", tag, (double)LmBf16ToFloat(values[index]));
}

static uint32_t HeadTopkCandidatePairs(uint32_t rows, uint32_t vocabulary)
{
	return rows * ((vocabulary + TILE - 1u) / TILE) * TOPK;
}

static int32_t HeadTopkRun(
	const uint16_t *normed_bf16, const uint16_t *head_weight_bf16, const uint32_t *token_ids,
	float *candidate_score, uint32_t *candidate_token, uint32_t *token_out, float *score_out,
	uint32_t rows, uint32_t hidden, uint32_t vocabulary)
{
	const uint32_t tiles = (vocabulary + TILE - 1u) / TILE;
	uint32_t row, tile, r, idx, p, h;
	for ( row = 0u; row < rows; ++row )
	{
		uint32_t taken[TOPK];
		for ( tile = 0u; tile < tiles; ++tile )
		{
			const uint32_t begin = tile * TILE;
			const uint32_t end = (begin + TILE) < vocabulary ? (begin + TILE) : vocabulary;
			for ( r = 0u; r < TOPK; ++r )
			{
				float best = -INFINITY;
				uint32_t best_tok = 0xffffffffu;
				for ( idx = begin; idx < end; ++idx )
				{
					const uint32_t tok = token_ids != 0 ? token_ids[idx] : idx;
					uint32_t skip = 0u;
					float tot = 0.0f;
					for ( p = 0u; p < r; ++p )
						if ( taken[p] == tok )
							skip = 1u;
					if ( skip != 0u )
						continue;
					for ( h = 0u; h < hidden; ++h )
						tot += LmBf16ToFloat(normed_bf16[(uint64_t)row * hidden + h]) * LmBf16ToFloat(head_weight_bf16[(uint64_t)tok * hidden + h]);
					if ( tot > best || (tot == best && tok < best_tok) )
					{
						best = tot;
						best_tok = tok;
					}
				}
				candidate_score[((row * tiles) + tile) * TOPK + r] = best;
				candidate_token[((row * tiles) + tile) * TOPK + r] = best_tok;
				taken[r] = best_tok;
			}
		}
		for ( r = 0u; r < TOPK; ++r )
		{
			float best = -INFINITY;
			uint32_t best_tok = 0xffffffffu;
			for ( idx = 0u; idx < tiles * TOPK; ++idx )
			{
				const float sc = candidate_score[(row * tiles * TOPK) + idx];
				const uint32_t tok = candidate_token[(row * tiles * TOPK) + idx];
				uint32_t skip = 0u;
				for ( p = 0u; p < r; ++p )
					if ( taken[p] == tok )
						skip = 1u;
				if ( skip != 0u )
					continue;
				if ( sc > best || (sc == best && tok < best_tok) )
				{
					best = sc;
					best_tok = tok;
				}
			}
			token_out[(row * TOPK) + r] = best_tok;
			if ( score_out != 0 )
				score_out[(row * TOPK) + r] = best;
			taken[r] = best_tok;
		}
	}
	return LM_LAUNCH_OK;
}

int main(void)
{
	static uint16_t normed[ROWS * HIDDEN];
	static uint16_t weight[VOCAB * HIDDEN];
	static float candidate_score[ROWS * TILES * TOPK];
	static uint32_t candidate_token[ROWS * TILES * TOPK];
	static uint32_t token_out[ROWS * TOPK];
	static float score_out[ROWS * TOPK];
	static const uint32_t restricted[RESTRICTED] = { 20u, 3u, 14u, 1u, 22u, 7u, 9u, 0u, 17u };
	uint32_t row, index;
	int32_t status;

	H2EmuInstall();
	for ( index = 0u; index < ROWS * HIDDEN; ++index )
		normed[index] = LmFloatToBf16(NextRandom());
	for ( index = 0u; index < VOCAB * HIDDEN; ++index )
		weight[index] = LmFloatToBf16(NextRandom() * 0.5f);
	for ( index = 0u; index < HIDDEN; ++index )
	{
		weight[4u * HIDDEN + index] = weight[2u * HIDDEN + index];
		weight[13u * HIDDEN + index] = weight[2u * HIDDEN + index];
	}

	printf("VOCAB %u HIDDEN %u TOPK %u ROWS %u\n", VOCAB, HIDDEN, TOPK, ROWS);
	Emit("normed", normed, ROWS * HIDDEN);
	Emit("weight", weight, VOCAB * HIDDEN);

	if ( HeadTopkCandidatePairs(ROWS, VOCAB) != ROWS * TILES * TOPK )
	{
		printf("FAIL candidate pair count\n");
		return 1;
	}
	status = HeadTopkRun(normed, weight, 0, candidate_score, candidate_token, token_out, score_out, ROWS, HIDDEN, VOCAB);
	if ( status != LM_LAUNCH_OK )
	{
		printf("FAIL full topk status %d\n", (int)status);
		return 1;
	}
	for ( row = 0u; row < ROWS; ++row )
		for ( index = 0u; index < TOPK; ++index )
			printf("full %u %u %.9g\n", row, token_out[(row * TOPK) + index], (double)score_out[(row * TOPK) + index]);

	status = HeadTopkRun(normed, weight, restricted, candidate_score, candidate_token, token_out, score_out, ROWS, HIDDEN, RESTRICTED);
	if ( status != LM_LAUNCH_OK )
	{
		printf("FAIL restricted topk status %d\n", (int)status);
		return 1;
	}
	for ( row = 0u; row < ROWS; ++row )
		for ( index = 0u; index < TOPK; ++index )
			printf("restricted %u %u %.9g\n", row, token_out[(row * TOPK) + index], (double)score_out[(row * TOPK) + index]);

	{
		static float arg_cscore[ROWS];
		static uint32_t arg_ctok[ROWS], arg_tok[ROWS];
		static float arg_sc[ROWS];
		if ( LmHeadCandidateC(0u, 1u, ROWS, 0, normed, weight, 0, arg_cscore, arg_ctok, HIDDEN, VOCAB) != SPARK_GPU_SUCCESS ||
			LmHeadCommitC(0u, ROWS, 0, arg_cscore, arg_ctok, 1u, arg_tok, arg_sc) != SPARK_GPU_SUCCESS )
		{
			printf("FAIL skl2 head candidate/commit launch\n");
			return 1;
		}
		for ( row = 0u; row < ROWS; ++row )
			if ( arg_tok[row] >= VOCAB )
			{
				printf("FAIL skl2 head argmax token out of range\n");
				return 1;
			}
	}
	return 0;
}
