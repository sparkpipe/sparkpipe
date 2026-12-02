#include "tests/host_c/h1_emu.h"
#include "model-families/k3/source/config.h"
#include "inference/kernels/stage_head.h"

#include <stdio.h>

#define ROWS 3u
#define SLICE 16u

static uint16_t hidden[ROWS * K3_HIDDEN], normed[ROWS * K3_HIDDEN];
static uint16_t norm_weight[K3_HIDDEN], head_weight[SLICE * K3_HIDDEN];
static float candidate_score[ROWS], output_score[ROWS];
static uint32_t candidate_token[ROWS], output_token[ROWS];

int main(void)
{
	LmStageHeadRows head;
	static const uint32_t winner[ROWS] = { 3u, 11u, 0u };
	static const uint32_t offsets[] = { 0u, 10240u, 15u * 10240u };
	uint32_t row, index, failures = 0u;
	H1EmuInit();
	memset(&head, 0, sizeof(head));
	for ( index = 0u; index < K3_HIDDEN; ++index )
		norm_weight[index] = LmFloatToBf16(1.0f);
	for ( row = 0u; row < ROWS; ++row )
		hidden[row * K3_HIDDEN + row] = LmFloatToBf16(1.0f);
	for ( index = 0u; index < SLICE; ++index )
		for ( row = 0u; row < ROWS; ++row )
			head_weight[index * K3_HIDDEN + row] =
				LmFloatToBf16(index == winner[row] ? 2.0f : 0.5f);
	head.hidden_bf16 = hidden; head.normed_bf16 = normed; head.norm_weight = norm_weight; head.head_weight = head_weight;
	head.hidden = K3_HIDDEN; head.epsilon = K3_RMS_EPSILON; head.vocab_slice_rows = SLICE;
	head.candidate_score = candidate_score; head.candidate_token = candidate_token;
	head.output_token = output_token; head.output_score = output_score;
	for ( index = 0u; index < sizeof(offsets) / sizeof(offsets[0]); ++index )
	{
		int32_t status;
		head.rank_offset = offsets[index];
		status = LmStageHeadSlicePtr(&head, ROWS, 0);
		if ( status != LM_LAUNCH_OK )
		{
			printf("FAIL rank offset %u: launch %d\n", offsets[index], status);
			failures++;
			continue;
		}
		for ( row = 0u; row < ROWS; ++row )
		{
			printf("rank offset %u row %u token %u\n", offsets[index], row, output_token[row]);
			if ( output_token[row] != offsets[index] + winner[row] )
			{
				printf("FAIL rank offset %u row %u: token %u, want %u\n", offsets[index], row,
					output_token[row], offsets[index] + winner[row]);
				failures++;
			}
		}
	}
	if ( failures != 0u )
		return 1;
	printf("every row of a vocabulary-sliced head returns the global token id\n");
	return 0;
}
