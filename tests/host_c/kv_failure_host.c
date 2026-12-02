#include "tests/host_c/h2_emu.h"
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
	static uint8_t pool[PAGE_BYTES];
	static uint32_t page_table[1];
	static uint16_t row_data[KV_HEADS * (HEAD_DIM + VALUE_DIM)];
	static uint16_t latent_query[16u];
	static uint16_t latent_output[12u];
	static uint32_t sequence[1] = { 0u };
	static uint32_t position[1] = { 0u };
	static uint32_t context_length[1] = { 1u };
	LmKvAccessError error;
	LmKvView view;

	H2EmuInstall();
	memset(&view, 0, sizeof(view));
	Expect(
		LmKvViewInitialize(&view, pool, page_table, 1u, 1u, 1u, &error) == 0,
		"canonical KV view construction validates all ownership fields");

	error.error_code = LM_KV_ACCESS_ERROR_PAGE_UNMAPPED;
	Expect(
		LmKvViewInitialize(&view, pool, page_table, 1u, 1u, 1u, &error) == 0 &&
			error.error_code == LM_KV_ACCESS_ERROR_PAGE_UNMAPPED,
		"constructing a view preserves the first frame failure");
	Expect(
		LmKvViewInitialize(&view, pool, page_table, 1u, 1u, 1u,
			(LmKvAccessError *)(uintptr_t)1u) == 0,
		"constructing a host view never dereferences a device error pointer");
	view.access_error = &error;

	page_table[0] = LM_KV_PAGE_UNMAPPED;
	LmKvAccessErrorReset(&error);
	(void)LmKvStoreLaunchC(view, row_data, sequence, position, 1u,
		KV_HEADS * (HEAD_DIM + VALUE_DIM), PAGE_SLOTS, PAGE_BYTES, SLOT_BYTES, 0);
	Expect(
		error.error_code == LM_KV_ACCESS_ERROR_PAGE_UNMAPPED &&
			error.access_kind == LM_KV_ACCESS_WRITE &&
			error.row == 0u && error.sequence == 0u && error.position == 0u,
		"unmapped store records a terminal write failure");

	page_table[0] = 1u;
	LmKvAccessErrorReset(&error);
	(void)LmKvStoreLaunchC(view, row_data, sequence, position, 1u,
		KV_HEADS * (HEAD_DIM + VALUE_DIM), PAGE_SLOTS, PAGE_BYTES, SLOT_BYTES, 0);
	Expect(
		error.error_code == LM_KV_ACCESS_ERROR_POOL_PAGE_OUT_OF_RANGE &&
			error.page == 1u,
		"physical pages outside the pool fail closed");

	page_table[0] = 0u;
	position[0] = PAGE_SLOTS;
	LmKvAccessErrorReset(&error);
	(void)LmKvStoreLaunchC(view, row_data, sequence, position, 1u,
		KV_HEADS * (HEAD_DIM + VALUE_DIM), PAGE_SLOTS, PAGE_BYTES, SLOT_BYTES, 0);
	Expect(
		error.error_code == LM_KV_ACCESS_ERROR_PAGE_TABLE_OUT_OF_RANGE &&
			error.page == 1u,
		"logical pages outside the sequence table fail closed");

	page_table[0] = LM_KV_PAGE_UNMAPPED;
	position[0] = 0u;
	memset(latent_output, 0x7f, sizeof(latent_output));
	LmKvAccessErrorReset(&error);
	(void)LmAttentionDecodeLaunchC(
		PAGE_SLOTS, PAGE_BYTES, SLOT_BYTES,
		latent_query, view, sequence, context_length,
		0, 0u, 1u, 1.0f, latent_output, 1u, 0, 0, 0, 0);
	Expect(
		error.error_code == LM_KV_ACCESS_ERROR_PAGE_UNMAPPED &&
			error.access_kind == LM_KV_ACCESS_READ,
		"latent attention cannot skip a required missing page");

	printf("%s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
	return failures == 0 ? 0 : 1;
}
