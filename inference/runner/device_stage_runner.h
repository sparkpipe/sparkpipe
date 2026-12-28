#ifndef SPARKPIPE_INFERENCE_RUNNER_DEVICE_STAGE_RUNNER_H
#define SPARKPIPE_INFERENCE_RUNNER_DEVICE_STAGE_RUNNER_H

#include <stdint.h>
#include <string.h>

#include "inference/kernels/metal/kernel_params.h"
#include "inference/runner/device_collective.h"
#include "sparkpipe/spark_device.h"
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_stage_runner_model.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_DEVICE_RUNNER_PAGE_SLOTS 64u
#define SPARK_DEVICE_RUNNER_TREE_SLOT_GRAIN 1u

typedef struct SparkDeviceStageRunner SparkDeviceStageRunner;

typedef struct SparkDeviceStageRunnerConfig
{
	const char *pack_path;
	const SparkStageRunnerModelInterface *model;
	uint32_t max_rows;
	uint32_t sequences;
	uint32_t max_context;
	uint32_t head_rows;
	uint64_t state_budget_bytes;
	uint32_t linear_weight_codec;
	uint32_t verify_pack;
	uint32_t output_vocabulary;
	uint32_t tp_degree;
	uint32_t tp_rank;
	const SparkDeviceCollective *collective;
	uint64_t weight_segment_bytes;
	uint32_t external_kv;
} SparkDeviceStageRunnerConfig;

typedef struct SparkDeviceStageRunnerBatch
{
	uint32_t rows;
	const uint32_t *token_ids;
	const uint32_t *positions;
	const uint32_t *sequence_of_row;
	uint32_t head_rows;
	const uint32_t *head_row_index;
	const uint32_t *targets;
	uint32_t verify;
	const uint32_t *route_override;
	uint32_t route_override_width;
	const uint32_t *parent_rows;
} SparkDeviceStageRunnerBatch;

typedef struct SparkDeviceStageRunnerResult
{
	const uint32_t *argmax;
	const float *logprob;
	const float *logits;
	uint64_t logit_stride;
	uint64_t step_ns;
} SparkDeviceStageRunnerResult;

typedef struct SparkDeviceStageRunnerSamples
{
	const uint32_t *tokens;
	const float *logits;
	const SparkSampleLogprob *logprobs;
} SparkDeviceStageRunnerSamples;

typedef struct SparkDeviceStageRunnerInfo
{
	uint32_t hidden;
	uint32_t vocab;
	uint32_t layers;
	uint64_t pack_bytes;
	uint64_t streamed_bytes_per_token;
	uint64_t streamed_bytes_per_chunk;
	uint64_t device_state_bytes;
	char pack_sha256[SPARK_SHA256_HEX_BYTES];
	char device[64];
	char target[64];
	uint32_t tp_degree;
	uint32_t tree_verify;
} SparkDeviceStageRunnerInfo;

SparkStatus SparkDeviceStageRunnerOpen(SparkDeviceStageRunner **runner,
	const SparkDeviceStageRunnerConfig *config);
uint64_t SparkDeviceRunnerDecodeBytes(const SparkDeviceStageRunner *runner, uint32_t context);
SparkStatus SparkDeviceStageRunnerStep(SparkDeviceStageRunner *runner,
	const SparkDeviceStageRunnerBatch *batch, SparkDeviceStageRunnerResult *result);
SparkStatus SparkDeviceRunnerKeepRows(SparkDeviceStageRunner *runner, const uint32_t *kept,
	uint32_t sequences);
SparkStatus SparkDeviceRunnerKeepPath(SparkDeviceStageRunner *runner, const uint32_t *path_rows,
	const uint32_t *path_begin, uint32_t sequences);
SparkStatus SparkDeviceRunnerResetSeq(SparkDeviceStageRunner *runner, uint32_t sequence);
SparkStatus SparkDeviceStageRunnerSample(SparkDeviceStageRunner *runner, uint32_t rows,
	const SparkSampleRow *rules, SparkDeviceStageRunnerSamples *samples);
SparkStatus SparkDeviceRunnerAttachKv(SparkDeviceStageRunner *runner, const SparkStageRunnerKv *kv);
SparkStatus SparkDeviceRunnerStateCopy(SparkDeviceStageRunner *runner, uint32_t to_buffer,
	uint32_t sequence, SparkDeviceAddress buffer, uint64_t bytes);
SparkDeviceQueue *SparkDeviceStageRunnerQueue(const SparkDeviceStageRunner *runner);
const SparkStageRunnerModelGeometry *SparkDeviceStageRunnerGeometry(
	const SparkDeviceStageRunner *runner);
SparkStatus SparkDeviceRunnerInfoGet(const SparkDeviceStageRunner *runner,
	SparkDeviceStageRunnerInfo *info);
void *SparkDeviceStageRunnerModel(const SparkDeviceStageRunner *runner);
void SparkDeviceStageRunnerClose(SparkDeviceStageRunner *runner);

#define SparkDeviceStageRunnerDecodeBytes SparkDeviceRunnerDecodeBytes
#define SparkDeviceStageRunnerKeepRows SparkDeviceRunnerKeepRows
#define SparkDeviceStageRunnerKeepPath SparkDeviceRunnerKeepPath
#define SparkDeviceStageRunnerResetSequence SparkDeviceRunnerResetSeq
#define SparkDeviceStageRunnerAttachKv SparkDeviceRunnerAttachKv
#define SparkDeviceStageRunnerRecurrentCopy SparkDeviceRunnerStateCopy
#define SparkDeviceStageRunnerInfoGet SparkDeviceRunnerInfoGet

static inline uint32_t SparkDeviceRankPath(const char *src, uint32_t rank, char *dst, size_t cap)
{
	const char *m2 = strstr(src, "rank00");
	const char *m1 = m2 == 0 ? strstr(src, "rank0") : 0;
	const size_t len = strlen(src);
	if (len + 2u >= cap)
		return 0u;
	if (m2 != 0) {
		memcpy(dst, src, len + 1u);
		dst[m2 - src + 4] = (char)('0' + rank / 10u);
		dst[m2 - src + 5] = (char)('0' + rank % 10u);
		return 1u;
	}
	if (m1 != 0) {
		const size_t pre = (size_t)(m1 - src) + 4u;
		const size_t wide = rank >= 10u ? 1u : 0u;
		memcpy(dst, src, pre);
		if (wide != 0u)
			dst[pre] = (char)('0' + rank / 10u);
		dst[pre + wide] = (char)('0' + rank % 10u);
		memcpy(dst + pre + wide + 1u, m1 + 5, len - (pre + 1u) + 1u);
		return 1u;
	}
	memcpy(dst, src, len + 1u);
	return 0u;
}

#ifdef __cplusplus
}
#endif

#endif
