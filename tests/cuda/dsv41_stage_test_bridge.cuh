#pragma once

#include "model-families/dsv41_flash/source/dsv41_flash_stage.h"
#include "tests/cuda/dsv41_test_bridge.cuh"
#include "tests/cuda/legacy_cpp_shims.cuh"

using D41Ratio2Kv = LmKvGeometry<D41_SLOT_BYTES, D41_RATIO2_PAGE_SLOTS, true>;
using D41Ratio1Kv = LmKvGeometry<D41_SLOT_BYTES, D41_RATIO1_PAGE_SLOTS, true>;

static inline void D41QKvNormRopeQdq(const uint16_t *q_in, const uint16_t *q_w, uint16_t *q_qdq, uint8_t *mx_codes, uint8_t *mx_scales,
	const uint16_t *kv_in, const uint16_t *kv_w, const uint32_t *positions, const float *freq, uint16_t *kv_out, uint32_t rows, SparkGpuStream stream)
{ D41QKvNormRopeQdq(q_in, q_w, q_qdq, mx_codes, mx_scales, kv_in, kv_w, positions, freq, kv_out, rows, stream, (const D41Float2 *)0); }

static inline void D41CollapseNormQdq(const uint16_t *streams, const float *pre, const uint16_t *weight, uint16_t *output, uint16_t *quantized,
	uint32_t rows, SparkGpuStream stream)
{ D41CollapseNormQdq(streams, pre, weight, output, quantized, rows, stream, (uint8_t *)0, (uint8_t *)0); }

static inline void D41Rope(uint16_t *data, uint32_t rows, uint32_t heads, uint32_t head_stride, uint32_t rope_offset,
	const uint32_t *positions, int32_t shift, const float *frequency, uint32_t inverse, const uint32_t *row_valid, SparkGpuStream stream)
{ D41Rope(data, rows, heads, head_stride, rope_offset, positions, shift, frequency, inverse, row_valid, stream, (const D41Float2 *)0); }

struct D41Cuda
{
	using State = D41ModelState;
	using Frame = D41Frame;

	static uint64_t Plan(D41ModelState *state, uint8_t *base, uint32_t lane) { return D41StagePlan(state, base, lane); }
	static SparkStatus Begin(D41ModelState *state, const SparkStageRunnerStep *step, void *stream, Frame *frame) { return D41StageBegin(state, step, stream, frame); }
	static SparkStatus Wave(D41ModelState *state, Frame &frame, uint32_t *more) { return D41StageWave(state, &frame, more); }
	static SparkStatus WaveEnd(D41ModelState *state, Frame &frame) { return D41StageWaveEnd(state, &frame); }
	static SparkStatus LayerRows(D41ModelState *state, Frame &frame, uint32_t index) { return D41StageLayerRows(state, &frame, index); }
	static bool HasRows(const Frame &frame) { return D41StageHasRows(&frame) != 0u; }
	static SparkStatus Engram(D41ModelState *state, Frame &frame, uint32_t which) { return D41StageEngram(state, &frame, which); }
	static SparkStatus HyperMix(D41ModelState *state, Frame &frame, uint32_t index, D41Part part) { return D41StageHyperMix(state, &frame, index, part); }
	static SparkStatus CollapseNorm(D41ModelState *state, Frame &frame, uint32_t index, D41Part part) { return D41StageCollapseNorm(state, &frame, index, part); }
	static SparkStatus Attention(D41ModelState *state, Frame &frame, uint32_t index) { return D41StageAttention(state, &frame, index); }
	static SparkStatus AttentionReduce(D41ModelState *state, Frame &frame, uint32_t index) { return D41StageAttentionReduce(state, &frame, index); }
	static SparkStatus HyperPost(D41ModelState *state, Frame &frame, D41Part part) { return D41StageHyperPost(state, &frame, part); }
	static SparkStatus Moe(D41ModelState *state, Frame &frame, uint32_t index) { return D41StageMoe(state, &frame, index); }
	static SparkStatus Tap(D41ModelState *state, Frame &frame, uint32_t index) { return D41StageTap(state, &frame, index); }
	static SparkStatus Finish(D41ModelState *state, Frame &frame, uint32_t index) { return D41StageFinish(state, &frame, index); }
	static void LayerEnd(D41ModelState *state, Frame &frame, uint32_t index, SparkStatus status) { D41StageLayerEnd(state, &frame, index, status); }
	static SparkStatus End(D41ModelState *state, Frame &frame, SparkStatus status) { return D41StageEnd(state, &frame, status); }
	static SparkStatus KeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, void *stream) { return D41StageKeepRows(model, step, kept, stream); }
	static SparkStatus TapPlan(void *model, const SparkStageRunnerTapPlan *plan) { return D41StageTapPlan(model, plan); }
	static SparkStatus Upload(D41ModelState *state) { return D41StageUpload(state); }
	static uint64_t GraphKey(void *model, const SparkStageRunnerStep *step) { return D41StageGraphKey(model, step); }
};
