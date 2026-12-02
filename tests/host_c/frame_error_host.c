#include "tests/host_c/h2_emu.h"
#include "inference/kernels/frame_error.h"
#include "inference/kernels/kv.h"
#include "inference/kernels/attn.h"

#include <stdio.h>
#include <string.h>

#define KV_HEADS 2u
#define HEAD_DIM 4u
#define VALUE_DIM 4u
#define PAGE_SLOTS 2u
#define SLOT_BYTES ((uint32_t)(KV_HEADS * (HEAD_DIM + VALUE_DIM) * sizeof(uint16_t)))
#define PAGE_BYTES (SLOT_BYTES * PAGE_SLOTS)

static int32_t failures;

static void Expect(int32_t condition, const char *label)
{
	if ( condition != 0 )
	{
		printf("ok %s\n", label);
	}
	else
	{
		printf("FAIL %s\n", label);
		++failures;
	}
}

int main(void)
{
	static LmFrameError frame_error;
	static uint8_t pool[PAGE_BYTES];
	static uint32_t page_table[1] = { 0u };
	static uint16_t latent_query[16u];
	static uint16_t latent_output[12u];
	static uint32_t sequence[1] = { 0u };
	static uint32_t context_length[1] = { 1u };
	static uint32_t selected_positions[2] = { 0u, PAGE_SLOTS * 64u };
	static uint32_t good_positions[1] = { 0u };
	static uint16_t attended[12u];
	LmKvAccessError access_error;
	LmKvView view;
	uint32_t index;

	H2EmuInstall();
	LmFrameErrorReset(&frame_error);
	Expect(frame_error.error_code == LM_FRAME_ERROR_NONE,
		"a reset record reads no error");
	H2FrameErrorReport(&frame_error,
		(uint32_t)LM_FRAME_ERROR_ROUTE_MAP_OUT_OF_RANGE,
		0u, 3u, 9u, 0u, 2u);
	H2FrameErrorReport(&frame_error,
		(uint32_t)LM_FRAME_ERROR_PAYLOAD_WINDOW_OUT_OF_RANGE,
		0u, 4u, 5u, 6u, 7u);
	Expect(
		frame_error.error_code == LM_FRAME_ERROR_ROUTE_MAP_OUT_OF_RANGE &&
			frame_error.row == 3u && frame_error.sequence == 9u &&
			frame_error.page == 2u,
		"first reporter wins the frame error record");
	H2FrameErrorReport((LmFrameError *)0, 1u, 0u, 0u, 0u, 0u, 0u);
	Expect(frame_error.error_code == LM_FRAME_ERROR_ROUTE_MAP_OUT_OF_RANGE,
		"reporting into an unwired slot is a no-op, not a fault");

	memset(&view, 0, sizeof(view));
	Expect(
		LmKvViewInitialize(&view, pool, page_table, 1u, 1u, 1u, &access_error) == 0,
		"KV view with its frame error slot constructs");
	for ( index = 0u; index < 16u; ++index )
		latent_query[index] = LmFloatToBf16(0.25f);
	for ( index = 0u; index < PAGE_BYTES / sizeof(uint16_t); ++index )
		((uint16_t *)pool)[index] = LmFloatToBf16(0.25f);
	memset(latent_output, 0, sizeof(latent_output));
	LmKvAccessErrorReset(&access_error);
	(void)LmAttentionDecodeLaunchC(
		PAGE_SLOTS, PAGE_BYTES, SLOT_BYTES,
		latent_query, view, sequence, context_length,
		selected_positions, 2u, 1u, 1.0f, latent_output, 1u, 0, 0, 0, 0);
	Expect(
		access_error.error_code == LM_KV_ACCESS_ERROR_PAGE_TABLE_OUT_OF_RANGE,
		"a wild sparse position records a KV access failure instead of forming a wild KV address");
	Expect(
		latent_output[0] == 0u,
		"the frame's output stays dead rather than plausible over a failed access");
	Expect(access_error.row == 0u && access_error.page == 64u,
		"the record carries the row and the violating page for diagnosis");

	LmKvAccessErrorReset(&access_error);
	(void)LmAttentionDecodeLaunchC(
		PAGE_SLOTS, PAGE_BYTES, SLOT_BYTES,
		latent_query, view, sequence, context_length,
		good_positions, 1u, 1u, 1.0f, attended, 1u, 0, 0, 0, 0);
	Expect(
		access_error.error_code == LM_KV_ACCESS_ERROR_NONE &&
			LmBf16ToFloat(attended[0]) > 0.24f &&
			LmBf16ToFloat(attended[0]) < 0.26f,
		"an in-bounds selection still attends normally");

	printf("%s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
	return failures == 0 ? 0 : 1;
}
