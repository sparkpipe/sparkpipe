#pragma once
#include <stdint.h>
typedef struct K3StageArgs {
	const void *weights, *state;
	void *buf_a, *buf_b;
	const uint32_t *row_begin, *row_indices, *accepted;
	uint32_t first, count, rows_a, rows_b, seqs, commit, packed, ctx, sms;
	void *stream;
} K3StageArgs;
int32_t K3StageSlice(const K3StageArgs *a);
int32_t K3StageSlicePair(const K3StageArgs *a);
int32_t K3StageSliceHalf(const K3StageArgs *a);
int32_t K3StageFold(const K3StageArgs *a);
