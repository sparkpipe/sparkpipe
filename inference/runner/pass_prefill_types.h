#ifndef SPARKPIPE_INFERENCE_RUNNER_PASS_PREFILL_TYPES_H
#define SPARKPIPE_INFERENCE_RUNNER_PASS_PREFILL_TYPES_H
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdalign.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "runtime/launch.h"
#include "inference/runner/allreduce_skl2.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_huge_pages.h"
#include "sparkpipe/spark_pack_window.h"
#include "sparkpipe/spark_pass_plan.h"
#include "sparkpipe/spark_stage_runner.h"
#include "sparkpipe/spark_stage_runner_model.h"
#include "sparkpipe/spark_tp_device_collective.h"
#include "sparkpipe/spark_weight_stream.h"
#include "sparkpipe/spark_weightd_attach.h"
#include "sparkpipe/spark_weightd_lazy_pack.h"
#include "sparkpipe/spark_weightd_map.h"

#define LM_PASS_RANKS SPARK_PASS_PLAN_MAX_RANKS
#define LM_PASS_MAX_LAYERS 128u
#define LM_PASS_MAX_DENSE_TENSORS 1024u
#define LM_PASS_RANGE_GAP 4096u
#define LM_PASS_HELP_MIN_SHARE 0.005
#define LM_PASS_HELP_LAYERS 6u
#define LM_PASS_STREAM_CHUNK (4u << 20)
#define LM_PASS_STREAM_DEPTH 32u
#define LM_PASS_MAX_ALLOCATIONS 160u
#define LM_PASS_GATHER_BYTES 4096u
#define LM_PASS_ROUND_BLOCK_BYTES (2u << 20)
#define LM_PASS_ROUND_RING 4u
#define LM_PASS_DIRECT_ALIGN 4096u
#define LM_PASS_DIRECT_CHUNK (64ull << 20)
#define LM_PASS_SPENT 7u
#define LM_PASS_THREADS 256u
#define LM_PASS_ASSERT static_assert

LM_PASS_ASSERT(
	LM_PASS_RANKS == 16u &&
	LM_PASS_RANKS <= SPARK_WEIGHT_STREAM_MAX_RANKS &&
	LM_PASS_RANKS <= SPARK_TP_DEVICE_COLLECTIVE_MAX_DEGREE,
	"every pass rank is a stream and collective rank");

typedef struct LmPassVocabSlices
{
	const uint16_t *slice[LM_PASS_RANKS];
} LmPassVocabSlices;

LM_PASS_ASSERT(
	sizeof(LmPassVocabSlices) == 128u && alignof(LmPassVocabSlices) == 8u,
	"vocab slices blob ABI");

typedef struct LmPassVocab
{
	const uint16_t *slice[LM_PASS_RANKS];
	uint32_t slice_rows;
	uint32_t slices;
	uint32_t width;
} LmPassVocab;

static inline int32_t LmPassVocabValid(const LmPassVocab *v)
{
	if ( v == 0 || v->slice_rows == 0u || v->slices == 0u )
		return(0);
	if ( v->slices > LM_PASS_RANKS || v->width == 0u )
		return(0);
	return(((v->width * sizeof(uint16_t)) % 16u) == 0u ? 1 : 0);
}

static inline int32_t LmPassEmbed(
	const LmPassVocab *v, const uint32_t *tok, uint16_t *hid,
	uint32_t rows, SparkGpuStream sm)
{
	LmPassVocabSlices sl;
	SparkGpuError err;
	if ( LmPassVocabValid(v) == 0 || tok == 0 || hid == 0 || rows == 0u )
		return(LM_LAUNCH_ERR_SHAPE);
	memcpy(sl.slice, v->slice, sizeof(sl.slice));
	err = AllReduceSkl2_runner_pass_embed_bf16(
		rows, 1u, 1u, 0u, 1u, sm, &sl, v->slice_rows,
		v->slices, v->width, tok, hid, rows);
	return(err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

typedef struct LmPassRoundContext
{
	const SparkStageRunnerServices *services;
	const char *tag;
	SparkStatus status;
	uint8_t *send_stage[LM_PASS_ROUND_RING];
	uint8_t *receive_stage[LM_PASS_ROUND_RING];
	uint32_t next_stage;
	uint32_t rank;
	uint32_t row_elements;
	uint32_t max_rows;
	uint64_t *sums;
	uint64_t *sums_host;
	uint64_t mismatches;
	uint64_t late;
} LmPassRoundContext;

typedef struct LmPassTensor
{
	uint64_t start;
	uint64_t bytes;
	uint32_t expert;
	uint32_t reserved0;
} LmPassTensor;

typedef struct LmPassStep
{
	uint32_t pass;
	uint32_t passes;
	uint64_t base;
	uint64_t pass_tokens;
	uint32_t rows;
	uint32_t pass_rows;
	uint64_t node_first;
	uint64_t node_tokens;
	uint32_t sequence_slot;
	uint32_t reserved0;
} LmPassStep;

typedef struct LmPass
{
	SparkStageRunnerStreamedPrefillConfig config;
	const char *tag;
	SparkWeightdLazyPack *lazy_pack;
	int32_t device;
	int32_t partner_fd;
	int32_t own_fd;
	int32_t partner_direct_fd;
	int32_t own_direct_fd;
	uint32_t rank;
	uint32_t layers;
	uint32_t node_rows;
	uint32_t row_align;
	uint32_t hidden;
	uint32_t opened;
	uint32_t tag_counter;
	uint32_t rows_tag;
	uint32_t streams_experts;
	uint32_t vocab_rows;
	uint32_t synchronization;
	uint32_t stream_passes;
	uint32_t allocation_count;
	uint64_t pack_file_bytes;
	uint64_t pass_rows_max;
	uint64_t region_bytes;
	uint64_t engine_bytes;
	uint64_t rows_region_bytes;
	uint64_t rows_block_bytes;
	uint64_t pass_helped;
	uint64_t dense_published;
	uint64_t dense_released;
	uint64_t expert_published;
	uint64_t expert_released;
	uint64_t stage_ready;
	uint64_t stage_consumed;
	uint64_t step_end_ns;
	uint8_t *bounce;
	uint8_t *stage_bounce;
	uint8_t *region;
	uint8_t *rows_region;
	uint8_t *gather_device;
	uint8_t *dense_base[SPARK_PACK_WINDOW_MAX_DENSE_BUFFERS][LM_PASS_RANKS];
	const uint8_t *pool;
	const uint8_t *slot_block[SPARK_PACK_WINDOW_MAX_EXPERT_SLOTS];
	SparkWeightStream *stream;
	SparkWeightStream *rows_stream;
	SparkPackWindow window;
	SparkPackWindowLayer ranges[LM_PASS_MAX_LAYERS];
	SparkPackWindowLayer vocab;
	uint32_t experts_per_layer[LM_PASS_MAX_LAYERS];
	uint32_t balances[LM_PASS_MAX_LAYERS];
	uint32_t tensor_first[LM_PASS_MAX_LAYERS + 1u];
	uint32_t slot_source[SPARK_PACK_WINDOW_MAX_EXPERT_SLOTS];
	LmPassTensor *tensors;
	uint32_t *tokens;
	uint32_t *positions;
	uint32_t *pass_positions;
	uint32_t *host_staging;
	uint32_t *health;
	SparkGpuStream gather_stream;
	SparkGpuStream copy_stream;
	SparkGpuEvent dense_done[SPARK_PACK_WINDOW_MAX_DENSE_BUFFERS];
	SparkGpuEvent slot_done[SPARK_PACK_WINDOW_MAX_EXPERT_SLOTS];
	SparkGpuEvent marks[LM_PASS_MAX_LAYERS][3];
	SparkGpuEvent own_marks[LM_PASS_MAX_LAYERS][2];
	float *balance_device;
	SparkPassBalance balance;
	double pass_attention[LM_PASS_RANKS];
	pthread_mutex_t lock;
	pthread_cond_t changed;
	SparkStatus stream_status;
	LmPassRoundContext round;
	uint64_t spent[LM_PASS_SPENT];
	uint64_t stage_held[SPARK_PACK_WINDOW_STAGES][2];
	uint64_t step_ns[LM_PASS_RANKS][4];
	uint64_t step_count[LM_PASS_RANKS];
	void *allocations[LM_PASS_MAX_ALLOCATIONS];
} LmPass;

typedef struct LmPassModelLayout
{
	const char *tag;
	SparkWeightdLazyPack *lazy_pack;
	const char *own_pack_path;
	uint64_t pack_file_bytes;
	int32_t device;
	uint32_t rank;
	uint32_t layers;
	uint32_t row_align;
	uint32_t hidden;
	uint32_t row_elements;
	uint32_t round_rows;
	const LmPassTensor *tensors;
	const uint32_t *tensor_first;
	const uint32_t *experts_per_layer;
	const uint32_t *balances;
	uint64_t vocab_offset;
	uint64_t vocab_bytes;
	uint32_t vocab_rows;
	uint64_t rows_block_bytes;
} LmPassModelLayout;

typedef struct LmPassLayerArgs
{
	void *model;
	LmPass *pass;
	uint64_t dense_item;
	uint64_t *expert_item;
	uint32_t layer;
	uint32_t rows;
	uint32_t mps;
	SparkGpuStream stream;
} LmPassLayerArgs;

typedef struct LmPassModelOps
{
	SparkStatus (*begin)(
		void *model, LmPass *p, const SparkStageRunnerStreamedPrefill *request,
		uint64_t padded_keys, SparkGpuStream stream);
	SparkStatus (*pass_begin)(void *model, LmPass *p, const LmPassStep *step, SparkGpuStream stream);
	uint64_t (*help_capacity)(const void *model);
	void (*help_changed)(void *model, LmPass *p);
	uint16_t *(*hidden)(const void *model);
	SparkStatus (*layer)(const struct LmPassLayerArgs *args);
	void (*pass_report)(void *model, LmPass *p, uint32_t pass);
	SparkStatus (*end)(
		void *model, LmPass *p, const SparkStageRunnerStreamedPrefill *request,
		SparkGpuStream stream);
} LmPassModelOps;

static inline void *LmPassAllocBytes(LmPass *p, uint64_t count, size_t elem_size)
{
	void *ptr = 0;
	uint64_t bytes;
	if ( p->allocation_count >= LM_PASS_MAX_ALLOCATIONS )
		return(0);
	if ( elem_size != 0u && count > (UINT64_MAX - 256u) / elem_size )
		return(0);
	if ( elem_size != 0u && count * elem_size + 256u > SIZE_MAX )
		return(0);
	bytes = count * elem_size + 256u;
	if ( SparkGpuMalloc(&ptr, bytes) != SPARK_GPU_SUCCESS )
		return(0);
	if ( SparkGpuMemset(ptr, 0, bytes) != SPARK_GPU_SUCCESS )
	{
		SparkGpuFree(ptr);
		return(0);
	}
	p->allocations[p->allocation_count++] = ptr;
	p->engine_bytes += bytes;
	return(ptr);
}

#define LM_PASS_ALLOC(p, T, count) ((T *)LmPassAllocBytes((p), (count), sizeof(T)))

static inline uint64_t LmPassNowNs(void)
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return((uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec);
}

#endif
