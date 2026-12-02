#include "tests/host_c/h1_emu.h"
#include "inference/kernels/kv.h"
#include "inference/kernels/attn.h"

#include <stdio.h>

#define LATENT 512u
#define ROPE 64u
#define PAGE_SLOTS 2u
#define HEADS 2u
#define SEQUENCES 2u
#define CONTEXT 4u
#define PAGES_PER_SEQUENCE 2u
#define TOTAL_PAGES (SEQUENCES * PAGES_PER_SEQUENCE)
#define SLOT_BYTES ((LATENT + ROPE) * 2u)
#define PAGE_BYTES (PAGE_SLOTS * SLOT_BYTES)

static uint32_t seed = 13579u;
static float NextRandom(void)
{
	seed = (seed * 1664525u) + 1013904223u;
	return (float)((seed >> 8) & 0xffffu) / 32768.0f - 1.0f;
}

int main(void)
{
	static uint8_t pool[TOTAL_PAGES * PAGE_BYTES];
	static uint32_t page_table[SEQUENCES * PAGES_PER_SEQUENCE];
	static uint16_t slot_rows[SEQUENCES * CONTEXT * (LATENT + ROPE)];
	static uint32_t sequence_of_row[SEQUENCES * CONTEXT];
	static uint32_t position_of_row[SEQUENCES * CONTEXT];
	static uint16_t query[SEQUENCES * HEADS * (LATENT + ROPE)];
	static uint16_t output[SEQUENCES * HEADS * LATENT];
	static uint32_t context_length[SEQUENCES];
	static uint32_t query_sequence[SEQUENCES];
	static LmKvAccessError access_error;
	LmKvView view;
	uint32_t index, sequence, position;

	H1EmuInit();
	page_table[0] = 0u; page_table[1] = 2u;
	page_table[2] = 1u; page_table[3] = 3u;

	printf("LATENT %u ROPE %u HEADS %u SEQUENCES %u CONTEXT %u SLOT %u\n",
		LATENT, ROPE, HEADS, SEQUENCES, CONTEXT, SLOT_BYTES);

	for ( sequence = 0u; sequence < SEQUENCES; ++sequence )
	{
		context_length[sequence] = CONTEXT;
		query_sequence[sequence] = sequence;
		for ( position = 0u; position < CONTEXT; ++position )
		{
			uint32_t row = (sequence * CONTEXT) + position;
			sequence_of_row[row] = sequence;
			position_of_row[row] = position;
			for ( index = 0u; index < LATENT + ROPE; ++index )
				slot_rows[(row * (LATENT + ROPE)) + index] = LmFloatToBf16(NextRandom());
		}
	}
	for ( index = 0u; index < SEQUENCES * HEADS * (LATENT + ROPE); ++index )
		query[index] = LmFloatToBf16(NextRandom());

	for ( index = 0u; index < SEQUENCES * CONTEXT * (LATENT + ROPE); ++index )
		printf("slot %.9g\n", (double)LmBf16ToFloat(slot_rows[index]));
	for ( index = 0u; index < SEQUENCES * HEADS * (LATENT + ROPE); ++index )
		printf("query %.9g\n", (double)LmBf16ToFloat(query[index]));

	LmKvAccessErrorReset(&access_error);
	view.pool = pool;
	view.page_table = page_table;
	view.page_table_stride = PAGES_PER_SEQUENCE;
	view.sequence_count = SEQUENCES;
	view.pool_page_count = TOTAL_PAGES;
	view.access_error = &access_error;

	if ( LmKvStoreLaunchC(view, slot_rows, sequence_of_row, position_of_row,
			SEQUENCES * CONTEXT, LATENT + ROPE, PAGE_SLOTS, PAGE_BYTES, SLOT_BYTES, 0) != SPARK_GPU_SUCCESS )
		return 1;

	if ( LmAttentionDecodeLaunchC(PAGE_SLOTS, PAGE_BYTES, SLOT_BYTES,
			query, view, query_sequence, context_length, 0, 0u, HEADS, 0.25f,
			output, SEQUENCES, 0, 0, 0, 0) != SPARK_GPU_SUCCESS )
		return 2;

	for ( index = 0u; index < SEQUENCES * HEADS * LATENT; ++index )
		printf("out %.9g\n", (double)LmBf16ToFloat(output[index]));
	return 0;
}
