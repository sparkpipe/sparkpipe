#ifndef SPARKPIPE_INFERENCE_RUNNER_DEVICE_STAGE_RUNNER_GROUP_H
#define SPARKPIPE_INFERENCE_RUNNER_DEVICE_STAGE_RUNNER_GROUP_H

#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "inference/runner/device_ops.h"
#include "inference/runner/device_stage_model.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_sampling.h"
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_speculation_tree_frame.h"
#include "sparkpipe/spark_tp_device_collective.h"

#define RUNNER_TABLE_ARRAYS 19u
#define RUNNER_TABLE_SLOTS 11u
#define RUNNER_TABLE_PATH_ROWS 17u
#define RUNNER_TABLE_PATH_BEGIN 18u
#define RUNNER_GROUP_STEP 1u
#define RUNNER_GROUP_KEEP 2u
#define RUNNER_GROUP_RESET 3u
#define RUNNER_GROUP_QUIT 4u
#define RUNNER_GROUP_KEEP_PATH 5u

#define RUNNER_ROUND_PARAMS \
	void *context, SparkDeviceQueue *queue, uint32_t operation, uint32_t stage, \
	uint32_t rows, uint32_t row_elements, const void *local, void *full

#define RUNNER_EXPERT_PARAMS \
	void *context, uint32_t layer, const uint32_t *group_row_offset_device, \
	uint32_t routed_rows, const void **w1, const void **w2

typedef struct RunnerGroup RunnerGroup;

typedef struct RunnerTables
{
	uint32_t *token_ids, *positions, *sequence_of_row, *row_indices, *row_begin;
	uint32_t *recurrent_index, *context_length, *head_rows, *targets, *kept;
	uint32_t *embed_rows, *slots, *fork_positions, *slot_offsets, *parent_rows;
	uint32_t *state_loads, *state_saves, *path_rows, *path_begin;
	uint64_t offsets[RUNNER_TABLE_ARRAYS];
} RunnerTables;

struct SparkDeviceStageRunner
{
	SparkDeviceStageRunnerConfig config;
	SparkDeviceQueue *queue;
	SparkDeviceOps *ops;
	int32_t pack_fd;
	SparkDeviceBuffer weights;
	void *model;
	SparkStageRunnerModelGeometry geometry;
	SparkStageRunnerServices services;
	SparkStageRunnerConfiguration configuration;
	SparkStageRunnerDeviceWeights device_weights;
	SparkDeviceBuffer tables, hidden, head_hidden, head_normed, logits, logprob, argmax;
	SparkDeviceBuffer kv_pool, second_pool, page_table, sample_rows, sample_tokens;
	SparkDeviceBuffer sample_logits, sample_logprobs, lanes, logits_local, logits_gathered;
	RunnerTables table;
	uint32_t head_rows_written, pages_per_sequence, verify_pending, device_open;
	uint32_t tp_degree, tp_rank, vocab_slice;
	uint32_t *next_position;
	uint8_t *seen;
	SparkStageRunnerStep verify_step;
	SparkSpeculationTreeLayout tree_layout;
	SparkDeviceStageRunnerInfo info;
	RunnerGroup *group;
};

struct RunnerGroup
{
	SparkDeviceCollective collective;
	SparkDeviceStageRunner *ranks[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	pthread_t threads[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	uint32_t degree, threads_started, command, pending, sequences, sequence;
	pthread_mutex_t mutex;
	pthread_cond_t posted, finished;
	uint64_t serial;
	SparkStatus status;
	const SparkDeviceStageRunnerBatch *batch;
	const uint32_t *kept, *path_rows, *path_begin;
	SparkDeviceStageRunnerResult results[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	char paths[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][4096];
};

typedef struct RunnerWorker
{
	RunnerGroup *group;
	uint32_t rank;
} RunnerWorker;

typedef struct RunnerBufferSpec
{
	SparkDeviceBuffer *buf;
	SparkDeviceSpace space;
	uint64_t bytes;
	const char *name;
	uint32_t need;
} RunnerBufferSpec;

static RunnerWorker runner_workers[SPARK_DEVICE_COLLECTIVE_MAX_RANKS * 4u];
static pthread_mutex_t runner_workers_mutex = PTHREAD_MUTEX_INITIALIZER;

static void *runner_alloc_zero(size_t count, size_t elem_bytes)
{
	return calloc(count, elem_bytes);
}

static void runner_close_free(void *ptr)
{
	free(ptr);
}

static SparkStatus RunnerFail(SparkStatus status, const char *what)
{
	fprintf(stderr, "device_stage_runner: %s (status %d; device: %s %s)\n",
		what, (int32_t)status, SparkDeviceLastError()->operation, SparkDeviceLastError()->text);
	return status;
}

static SparkStatus RunnerLanes(SparkDeviceStageRunner *runner, uint64_t bytes)
{
	SparkStatus status;
	if (runner->lanes.handle != 0u && runner->lanes.bytes >= bytes)
		return SPARK_STATUS_OK;
	status = SparkDeviceQueueWait(runner->queue, SPARK_DEVICE_WAIT_FOREVER);
	if (status == SPARK_STATUS_OK && runner->lanes.handle != 0u)
		status = SparkDeviceFree(&runner->lanes);
	if (status == SPARK_STATUS_OK) {
		uint64_t aligned = (bytes + 0xfffffu) & ~(uint64_t)0xfffffu;
		status = SparkDeviceAllocate(&runner->lanes, SPARK_DEVICE_SPACE_DEVICE_PRIVATE,
			aligned, "runner collective lanes");
	}
	return status;
}

static uint64_t RunnerLaneBytes(uint32_t op, uint32_t rows, uint64_t elements, uint32_t degree)
{
	if (op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_MAX_U64)
		return (uint64_t)rows * sizeof(uint64_t);
	if (op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16)
		return (elements / degree) * sizeof(uint16_t);
	if (op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_F32)
		return elements * sizeof(float);
	return elements * sizeof(uint16_t);
}

static uint32_t RunnerRoundValid(const SparkDeviceStageRunner *runner, SparkDeviceQueue *queue,
	uint32_t op, uint32_t stage, uint64_t elements)
{
	const uint32_t wide = op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_F32 ? 1u : 0u;
	if (runner->tp_degree < 2u || runner->config.collective == 0 || queue != runner->queue)
		return 0u;
	if (stage != SPARK_STAGE_RUNNER_ROUND_ALL || elements == 0u)
		return 0u;
	if (op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16 &&
		elements % runner->tp_degree != 0u) {
		return 0u;
	}
	if (op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_GATHER)
		return 0u;
	if (op > SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_GATHER && wide == 0u)
		return 0u;
	return 1u;
}

typedef struct RunnerRoundPlan
{
	uint32_t op, rows, wide, scatter, a2a, gather;
	uint64_t elements, lane_bytes, local_bytes, full_bytes;
	SparkDeviceRange source, destination;
} RunnerRoundPlan;

static void RunnerPlanRound(const SparkDeviceStageRunner *runner, uint32_t op, uint32_t rows,
	uint32_t row_elements, RunnerRoundPlan *p)
{
	const uint32_t deg = runner->tp_degree != 0u ? runner->tp_degree : 1u;
	const uint64_t width = row_elements != 0u ? row_elements : runner->geometry.hidden;
	p->op = op;
	p->rows = rows;
	p->wide = op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_F32 ? 1u : 0u;
	p->scatter = op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16 ? 1u : 0u;
	p->a2a = op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL ? 1u : 0u;
	p->gather = op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER ? 1u : 0u;
	p->elements = (uint64_t)rows * width;
	p->lane_bytes = RunnerLaneBytes(op, rows, p->elements, deg);
	p->local_bytes = (p->a2a != 0u || p->scatter != 0u) ? (uint64_t)deg * p->lane_bytes : p->lane_bytes;
	if (p->gather != 0u || p->a2a != 0u)
		p->full_bytes = (uint64_t)deg * p->lane_bytes;
	else
		p->full_bytes = p->wide != 0u ? p->elements * sizeof(uint16_t) : p->lane_bytes;
}

static SparkStatus RunnerRoundReduce(SparkDeviceStageRunner *runner, SparkDeviceQueue *queue,
	const RunnerRoundPlan *p)
{
	const uint32_t degree = runner->tp_degree;
	const uint64_t total_lane_bytes = (uint64_t)degree * p->lane_bytes;
	SparkStatus status = RunnerLanes(runner, total_lane_bytes);
	if (status == SPARK_STATUS_OK) {
		SparkDeviceRange lane_dst = SparkTensorAt(&runner->lanes, 0u, 0u).range;
		uint64_t stride = p->scatter != 0u ? p->lane_bytes : 0u;
		status = runner->config.collective->exchange(runner->config.collective->context,
			runner->tp_rank, queue, p->source, stride, p->lane_bytes, lane_dst);
	}
	if (status != SPARK_STATUS_OK)
		return status;
	{
		const SparkTensor lanes = SparkTensorAt(&runner->lanes, 0u, total_lane_bytes);
		const SparkTensor out = { .range = p->destination, .bytes = p->full_bytes };
		if (p->op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_MAX_U64)
			return SparkOpsRankMaxU64(runner->ops, queue, lanes, out, degree, p->rows);
		if (p->wide != 0u)
			return SparkOpsRankSumF32(runner->ops, queue, lanes, out, degree, p->elements);
		return SparkOpsRankSumBf16(runner->ops, queue, lanes, out, degree,
			p->lane_bytes / sizeof(uint16_t));
	}
}

static SparkStatus RunnerRound(RUNNER_ROUND_PARAMS)
{
	SparkDeviceStageRunner *runner = (SparkDeviceStageRunner *)context;
	RunnerRoundPlan p;
	SparkStatus status;
	RunnerPlanRound(runner, operation, rows, row_elements, &p);
	stage &= ~SPARK_STAGE_RUNNER_ROUND_NO_WIRE;
	if (rows == 0u || RunnerRoundValid(runner, queue, operation, stage, p.elements) == 0u) {
		fprintf(stderr,
			"device_stage_runner: rank %u cannot run collective %u (degree %u, stage %u, %u rows)\n",
			runner->tp_rank, operation, runner->tp_degree, stage, rows);
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	status = SparkDeviceResolve((SparkDeviceAddress)(uintptr_t)local, p.local_bytes, &p.source);
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceResolve((SparkDeviceAddress)(uintptr_t)full, p.full_bytes, &p.destination);
	if (status != SPARK_STATUS_OK)
		return RunnerFail(status, "a collective names memory outside the device");
	if (p.gather != 0u || p.a2a != 0u) {
		uint64_t stride = p.a2a != 0u ? p.lane_bytes : 0u;
		return runner->config.collective->exchange(runner->config.collective->context,
			runner->tp_rank, queue, p.source, stride, p.lane_bytes, p.destination);
	}
	return RunnerRoundReduce(runner, queue, &p);
}

static uint32_t RunnerPublished(void *context)
{
	(void)context;
	return 0u;
}

static void RunnerFailService(void *context, SparkStatus status)
{
	(void)context;
	fprintf(stderr, "device_stage_runner: the model reported failure %d\n", (int32_t)status);
}

static SparkStatus RunnerExpertWeights(RUNNER_EXPERT_PARAMS)
{
	(void)context;
	(void)layer;
	(void)group_row_offset_device;
	(void)routed_rows;
	(void)w1;
	(void)w2;
	fprintf(stderr, "device_stage_runner: routed expert leases need weightd\n");
	SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
}

static SparkStatus RunnerExpertAhead(void *context, uint32_t layer, uint32_t routed_rows,
	const void **w1, const void **w2)
{
	(void)context;
	(void)layer;
	(void)routed_rows;
	(void)w1;
	(void)w2;
	fprintf(stderr, "device_stage_runner: expert leases need weightd\n");
	SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
}

static SparkStatus RunnerPackRecord(SparkDeviceStageRunner *runner)
{
	char expected[128], hex[SPARK_SHA256_HEX_BYTES], path[4096];
	FILE *file;
	snprintf(path, sizeof(path), "%s.sha256", runner->config.pack_path);
	file = fopen(path, "r");
	if (file == 0 || fscanf(file, "%64s", expected) != 1 ||
		strlen(expected) != SPARK_SHA256_HEX_BYTES - 1u) {
		if (file != 0)
			fclose(file);
		return RunnerFail(SPARK_STATUS_NOT_FOUND, "the pack has no readable .sha256 record");
	}
	fclose(file);
	if (runner->config.verify_pack != 0u) {
		const SparkStatus status = SparkSha256File(runner->config.pack_path, hex);
		if (status != SPARK_STATUS_OK)
			return RunnerFail(status, "cannot hash the pack");
		if (strcmp(hex, expected) != 0)
			return RunnerFail(SPARK_STATUS_HASH_MISMATCH, "pack bytes mismatch .sha256 record");
	}
	memcpy(runner->info.pack_sha256, expected, sizeof(runner->info.pack_sha256));
	return SparkSha256HexToDigest(expected, runner->device_weights.pack_sha256);
}

static SparkStatus RunnerMapPack(SparkDeviceStageRunner *runner)
{
	struct stat stat_buffer;
	SparkStatus status;
	runner->pack_fd = open(runner->config.pack_path, O_RDONLY);
	if (runner->pack_fd < 0 || fstat(runner->pack_fd, &stat_buffer) != 0 || stat_buffer.st_size <= 0)
		return RunnerFail(SPARK_STATUS_IO_ERROR, "cannot open the rank pack");
	if (runner->config.verify_pack != 0u || runner->config.external_kv != 0u) {
		status = RunnerPackRecord(runner);
		if (status != SPARK_STATUS_OK)
			return status;
	}
	status = SparkDeviceMapFileSegments(&runner->weights, runner->pack_fd, 0u,
		(uint64_t)stat_buffer.st_size, runner->config.weight_segment_bytes, "rank pack");
	if (status != SPARK_STATUS_OK)
		return RunnerFail(status, "cannot map the rank pack into device memory");
	runner->device_weights.pack_address = runner->weights.device;
	runner->device_weights.pack_bytes = runner->weights.bytes;
	return SPARK_STATUS_OK;
}

static SparkStatus RunnerAllocBuf(SparkDeviceBuffer *buf, SparkDeviceSpace space, uint64_t bytes,
	const char *owner, uint64_t *total)
{
	const SparkStatus status = SparkDeviceAllocate(buf, space, bytes, owner);
	if (status != SPARK_STATUS_OK)
		return RunnerFail(status, owner);
	*total += bytes;
	return SPARK_STATUS_OK;
}

static SparkStatus RunnerTablesCreate(SparkDeviceStageRunner *runner, uint64_t *total)
{
	const uint64_t mr = runner->config.max_rows;
	const uint64_t sq = runner->config.sequences;
	const uint64_t hr = runner->config.head_rows;
	const uint64_t counts[RUNNER_TABLE_ARRAYS] = {
		mr, mr, mr, mr, sq + 1u, sq, sq, hr, hr, sq,
		mr, mr, mr, mr, mr, mr, mr, mr, sq + 1u
	};
	uint32_t **arrays[RUNNER_TABLE_ARRAYS] = {
		&runner->table.token_ids, &runner->table.positions, &runner->table.sequence_of_row,
		&runner->table.row_indices, &runner->table.row_begin, &runner->table.recurrent_index,
		&runner->table.context_length, &runner->table.head_rows, &runner->table.targets,
		&runner->table.kept, &runner->table.embed_rows, &runner->table.slots,
		&runner->table.fork_positions, &runner->table.slot_offsets, &runner->table.parent_rows,
		&runner->table.state_loads, &runner->table.state_saves, &runner->table.path_rows,
		&runner->table.path_begin
	};
	uint64_t cursor = 0u;
	SparkStatus status;
	for (uint32_t i = 0u; i < RUNNER_TABLE_ARRAYS; ++i) {
		runner->table.offsets[i] = cursor;
		cursor += ((counts[i] * sizeof(uint32_t) + 255u) / 256u) * 256u;
	}
	status = RunnerAllocBuf(&runner->tables, SPARK_DEVICE_SPACE_SHARED_COHERENT,
		cursor, "runner row tables", total);
	if (status != SPARK_STATUS_OK)
		return status;
	for (uint32_t i = 0u; i < RUNNER_TABLE_ARRAYS; ++i)
		*arrays[i] = (uint32_t *)((uint8_t *)runner->tables.host + runner->table.offsets[i]);
	return SPARK_STATUS_OK;
}

static SparkStatus RunnerKvCreate(SparkDeviceStageRunner *runner, uint64_t *total)
{
	const SparkStageRunnerModelGeometry *g = &runner->geometry;
	const uint32_t pool_pages = runner->pages_per_sequence * runner->config.sequences;
	uint32_t *table;
	SparkStatus status;
	if (g->kv_layer_count == 0u || g->kv_layer_page_bytes == 0u ||
		(g->kv_second_layer_count != 0u) != (g->kv_second_layer_page_bytes != 0u)) {
		return RunnerFail(SPARK_STATUS_UNSUPPORTED,
			"the device runner's KV pools need layers of nonzero pages");
	}
	status = RunnerAllocBuf(&runner->kv_pool, SPARK_DEVICE_SPACE_DEVICE_PRIVATE,
		(uint64_t)g->kv_layer_count * pool_pages * g->kv_layer_page_bytes, "runner KV pool", total);
	if (status == SPARK_STATUS_OK && g->kv_second_layer_count != 0u) {
		uint64_t sec_bytes = (uint64_t)g->kv_second_layer_count * pool_pages * g->kv_second_layer_page_bytes;
		status = RunnerAllocBuf(&runner->second_pool, SPARK_DEVICE_SPACE_DEVICE_PRIVATE,
			sec_bytes, "runner second KV pool", total);
	}
	if (status == SPARK_STATUS_OK) {
		status = RunnerAllocBuf(&runner->page_table, SPARK_DEVICE_SPACE_SHARED_COHERENT,
			(uint64_t)pool_pages * sizeof(uint32_t), "runner page table", total);
	}
	if (status != SPARK_STATUS_OK)
		return status;
	table = (uint32_t *)runner->page_table.host;
	for (uint32_t i = 0u; i < pool_pages; ++i)
		table[i] = i;
	{
		const SparkStageRunnerKv kv = {
			.pool = (uint8_t *)(uintptr_t)runner->kv_pool.device,
			.layer_stride_bytes = (uint64_t)pool_pages * g->kv_layer_page_bytes,
			.layer_page_bytes = g->kv_layer_page_bytes, .layer_count = g->kv_layer_count,
			.second_pool = g->kv_second_layer_count != 0u ? (uint8_t *)(uintptr_t)runner->second_pool.device : 0,
			.second_layer_stride_bytes = (uint64_t)pool_pages * g->kv_second_layer_page_bytes,
			.second_layer_page_bytes = g->kv_second_layer_page_bytes,
			.second_layer_count = g->kv_second_layer_count,
			.page_table = (const uint32_t *)(uintptr_t)runner->page_table.device,
			.page_table_stride = runner->pages_per_sequence, .pool_page_count = pool_pages,
			.sequence_count = runner->config.sequences, .context_shard = { 1u, 0u, 1u }
		};
		status = runner->config.model->attach_kv(runner->model, &kv);
	}
	return status == SPARK_STATUS_OK ? SPARK_STATUS_OK : RunnerFail(status, "the model refused the KV pool");
}

static SparkStatus RunnerBuffers(SparkDeviceStageRunner *runner, uint64_t *total)
{
	const uint64_t hidden = runner->geometry.hidden;
	const uint64_t vocab = (uint64_t)runner->tp_degree * runner->vocab_slice;
	const uint64_t head = runner->config.head_rows;
	const uint32_t tp = runner->tp_degree > 1u ? 1u : 0u;
	const RunnerBufferSpec plan[] = {
		{ &runner->hidden, SPARK_DEVICE_SPACE_SHARED_COHERENT,
			(uint64_t)runner->config.max_rows * hidden * sizeof(uint16_t), "runner hidden rows", 1u },
		{ &runner->head_hidden, SPARK_DEVICE_SPACE_DEVICE_PRIVATE,
			head * hidden * sizeof(uint16_t), "runner head rows", 1u },
		{ &runner->head_normed, SPARK_DEVICE_SPACE_DEVICE_PRIVATE,
			head * hidden * sizeof(uint16_t), "runner head normed rows", 1u },
		{ &runner->logits, SPARK_DEVICE_SPACE_SHARED_COHERENT,
			head * vocab * sizeof(float), "runner logits", 1u },
		{ &runner->logits_local, SPARK_DEVICE_SPACE_DEVICE_PRIVATE,
			head * runner->vocab_slice * sizeof(float), "runner logit slice", tp },
		{ &runner->logits_gathered, SPARK_DEVICE_SPACE_DEVICE_PRIVATE,
			head * vocab * sizeof(float), "runner gathered logits", tp },
		{ &runner->logprob, SPARK_DEVICE_SPACE_SHARED_COHERENT,
			head * 4u * sizeof(float), "runner log-probabilities", 1u },
		{ &runner->argmax, SPARK_DEVICE_SPACE_SHARED_COHERENT,
			head * sizeof(uint32_t), "runner argmax", 1u },
		{ &runner->sample_rows, SPARK_DEVICE_SPACE_SHARED_COHERENT,
			head * sizeof(SparkSampleRow), "runner sampled rows", 1u },
		{ &runner->sample_tokens, SPARK_DEVICE_SPACE_SHARED_COHERENT,
			head * sizeof(uint32_t), "runner sampled tokens", 1u },
		{ &runner->sample_logits, SPARK_DEVICE_SPACE_SHARED_COHERENT,
			head * sizeof(float), "runner sampled logits", 1u },
		{ &runner->sample_logprobs, SPARK_DEVICE_SPACE_SHARED_COHERENT,
			head * SPARK_SAMPLE_MAX_LOGPROBS * sizeof(SparkSampleLogprob), "runner sampled logprobs", 1u }
	};
	SparkStatus status = RunnerTablesCreate(runner, total);
	for (uint32_t i = 0u; status == SPARK_STATUS_OK && i < sizeof(plan) / sizeof(plan[0]); ++i) {
		if (plan[i].need != 0u)
			status = RunnerAllocBuf(plan[i].buf, plan[i].space, plan[i].bytes, plan[i].name, total);
	}
	if (status == SPARK_STATUS_OK && runner->config.external_kv == 0u)
		status = RunnerKvCreate(runner, total);
	return status;
}

static SparkStatus RunnerOpenModel(SparkDeviceStageRunner *runner)
{
	const SparkStageRunnerModelInterface *model = runner->config.model;
	SparkStatus status;
	runner->configuration = (SparkStageRunnerConfiguration){
		.abi_version = SPARK_STAGE_RUNNER_ABI_VERSION,
		.descriptor_bytes = SPARK_STAGE_RUNNER_CONFIGURATION_BYTES,
		.stage_count = 1u, .tp_degree = runner->tp_degree, .tp_rank = runner->tp_rank,
		.max_active_sequence_count = runner->config.sequences,
		.resident_sequence_capacity = runner->config.sequences,
		.max_input_row_count = runner->config.max_rows,
		.kv_pages_per_sequence = runner->pages_per_sequence,
		.state_budget_bytes = runner->config.state_budget_bytes,
		.rank_pack_path = runner->config.pack_path, .execution_stream = runner->queue,
		.linear_weight_codec = runner->config.linear_weight_codec,
		.head_row_capacity = runner->config.head_rows
	};
	runner->services = (SparkStageRunnerServices){
		.context = runner, .round = RunnerRound, .published = RunnerPublished,
		.fail = RunnerFailService, .expert_weights = RunnerExpertWeights,
		.expert_weights_ahead = RunnerExpertAhead
	};
	{
		const SparkStageRunnerModelOpen req = {
			.configuration = &runner->configuration,
			.services = &runner->services, .stream = runner->queue
		};
		status = model->open(&req, &runner->model, &runner->geometry);
	}
	if (status != SPARK_STATUS_OK)
		return RunnerFail(status, "the model refused to open");
	status = model->bind_device(runner->model, &runner->device_weights, &runner->geometry);
	return status == SPARK_STATUS_OK ? SPARK_STATUS_OK : RunnerFail(status, "the model could not bind tensors");
}

static void RunnerFillInfo(SparkDeviceStageRunner *runner, uint64_t total)
{
	const SparkDeviceStage *stage = (const SparkDeviceStage *)runner->model;
	const uint64_t tied_head =
		runner->geometry.head_offset == runner->geometry.embed_offset ? runner->geometry.head_bytes : 0u;
	runner->info.hidden = runner->geometry.hidden;
	runner->info.vocab = runner->geometry.vocab;
	runner->info.layers = runner->geometry.total_layers;
	runner->info.pack_bytes = runner->weights.bytes;
	runner->info.tp_degree = runner->tp_degree;
	runner->info.streamed_bytes_per_chunk =
		runner->weights.bytes - runner->geometry.embed_bytes + tied_head;
	runner->info.streamed_bytes_per_token =
		runner->info.streamed_bytes_per_chunk - stage->routed_bytes + stage->routed_bytes_per_token;
	runner->info.device_state_bytes = total;
	runner->info.tree_verify =
		(runner->geometry.tree_verify != 0u && runner->config.model->keep_rows != 0) ? 1u : 0u;
	snprintf(runner->info.device, sizeof(runner->info.device), "%s", SparkDeviceGetProperties()->name);
	snprintf(runner->info.target, sizeof(runner->info.target), "%s", SparkDeviceGetProperties()->target);
}

static SparkStatus RunnerInitDevice(SparkDeviceStageRunner *runner, uint32_t own_device)
{
	SparkStatus status = SPARK_STATUS_OK;
	if (own_device != 0u) {
		status = SparkDeviceInitialize(0);
		runner->device_open = status == SPARK_STATUS_OK ? 1u : 0u;
		if (status == SPARK_STATUS_DUPLICATE && runner->config.external_kv != 0u)
			status = SPARK_STATUS_OK;
	}
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceQueueCreate(&runner->queue, "device stage runner");
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceOpsAcquireLane(&runner->ops, runner->tp_rank);
	if (status == SPARK_STATUS_OK)
		status = RunnerMapPack(runner);
	if (status == SPARK_STATUS_OK)
		status = RunnerOpenModel(runner);
	return status;
}

static SparkStatus RunnerOpenRank(SparkDeviceStageRunner **out,
	const SparkDeviceStageRunnerConfig *config, uint32_t own_device)
{
	SparkDeviceStageRunner *runner;
	uint64_t total = 0u;
	SparkStatus status;
	*out = 0;
	runner = (SparkDeviceStageRunner *)runner_alloc_zero(1u, sizeof(*runner));
	if (runner == 0)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	runner->config = *config;
	runner->tp_degree = config->tp_degree > 1u ? config->tp_degree : 1u;
	runner->tp_rank = runner->tp_degree > 1u ? config->tp_rank : 0u;
	runner->pack_fd = -1;
	runner->pages_per_sequence =
		(config->max_context + SPARK_DEVICE_RUNNER_PAGE_SLOTS - 1u) / SPARK_DEVICE_RUNNER_PAGE_SLOTS;
	runner->next_position = (uint32_t *)runner_alloc_zero(config->sequences, sizeof(uint32_t));
	runner->seen = (uint8_t *)runner_alloc_zero(config->sequences, sizeof(uint8_t));
	status = (runner->next_position != 0 && runner->seen != 0)
		? RunnerInitDevice(runner, own_device)
		: SPARK_STATUS_CAPACITY_EXCEEDED;
	runner->vocab_slice = SparkCeilDivU32(runner->geometry.vocab, runner->tp_degree);
	if (status == SPARK_STATUS_OK &&
		(runner->vocab_slice == 0u || runner->geometry.embed_rows != runner->vocab_slice)) {
		status = RunnerFail(SPARK_STATUS_SCHEMA_ERROR, "each rank holds an equal slice of the vocabulary");
	}
	if (status == SPARK_STATUS_OK && config->output_vocabulary > runner->geometry.vocab) {
		fprintf(stderr, "device stage runner: output vocabulary %u exceeds model vocabulary %u\n",
			config->output_vocabulary, runner->geometry.vocab);
		status = SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (status == SPARK_STATUS_OK)
		status = RunnerBuffers(runner, &total);
	if (status != SPARK_STATUS_OK) {
		SparkDeviceStageRunnerClose(runner);
		return status;
	}
	RunnerFillInfo(runner, total);
	*out = runner;
	return SPARK_STATUS_OK;
}

static SparkStatus RunnerGroupRun(RunnerGroup *group, uint32_t rank, uint32_t command)
{
	if (command == RUNNER_GROUP_STEP)
		return SparkDeviceStageRunnerStep(group->ranks[rank], group->batch, &group->results[rank]);
	if (command == RUNNER_GROUP_KEEP)
		return SparkDeviceRunnerKeepRows(group->ranks[rank], group->kept, group->sequences);
	if (command == RUNNER_GROUP_KEEP_PATH) {
		return SparkDeviceRunnerKeepPath(group->ranks[rank], group->path_rows,
			group->path_begin, group->sequences);
	}
	if (command == RUNNER_GROUP_RESET)
		return SparkDeviceRunnerResetSeq(group->ranks[rank], group->sequence);
	return SPARK_STATUS_OK;
}

static void *RunnerGroupWorker(void *argument)
{
	RunnerGroup *group = ((RunnerWorker *)argument)->group;
	const uint32_t rank = ((RunnerWorker *)argument)->rank;
	uint64_t seen = 0u;
	for (;;) {
		uint32_t command;
		SparkStatus status;
		pthread_mutex_lock(&group->mutex);
		while (group->serial == seen)
			pthread_cond_wait(&group->posted, &group->mutex);
		seen = group->serial;
		command = group->command;
		pthread_mutex_unlock(&group->mutex);
		if (command == RUNNER_GROUP_QUIT)
			return 0;
		status = RunnerGroupRun(group, rank, command);
		pthread_mutex_lock(&group->mutex);
		if (status != SPARK_STATUS_OK && group->status == SPARK_STATUS_OK) {
			group->status = status;
			group->collective.abort(group->collective.context);
		}
		if (--group->pending == 0u)
			pthread_cond_signal(&group->finished);
		pthread_mutex_unlock(&group->mutex);
	}
}

static SparkStatus RunnerGroupDispatch(RunnerGroup *group, uint32_t command)
{
	SparkStatus status, leader;
	pthread_mutex_lock(&group->mutex);
	group->command = command;
	group->pending = group->threads_started;
	group->status = SPARK_STATUS_OK;
	group->serial++;
	pthread_cond_broadcast(&group->posted);
	pthread_mutex_unlock(&group->mutex);
	if (command == RUNNER_GROUP_QUIT)
		return SPARK_STATUS_OK;
	leader = RunnerGroupRun(group, 0u, command);
	if (leader != SPARK_STATUS_OK)
		group->collective.abort(group->collective.context);
	pthread_mutex_lock(&group->mutex);
	while (group->pending != 0u)
		pthread_cond_wait(&group->finished, &group->mutex);
	status = group->status;
	pthread_mutex_unlock(&group->mutex);
	return leader != SPARK_STATUS_OK ? leader : status;
}

static SparkStatus RunnerGroupSpawn(RunnerGroup *group)
{
	SparkStatus status = SPARK_STATUS_OK;
	const uint32_t cap = (uint32_t)(sizeof(runner_workers) / sizeof(runner_workers[0]));
	pthread_mutex_lock(&runner_workers_mutex);
	for (uint32_t rank = 1u; status == SPARK_STATUS_OK && rank < group->degree; ++rank) {
		RunnerWorker *worker = 0;
		for (uint32_t idx = 0u; worker == 0 && idx < cap; ++idx) {
			if (runner_workers[idx].group == 0)
				worker = &runner_workers[idx];
		}
		if (worker == 0) {
			status = SPARK_STATUS_CAPACITY_EXCEEDED;
		} else {
			worker->group = group;
			worker->rank = rank;
			if (pthread_create(&group->threads[rank], 0, RunnerGroupWorker, worker) != 0) {
				worker->group = 0;
				status = SPARK_STATUS_CAPACITY_EXCEEDED;
			} else {
				group->threads_started++;
			}
		}
	}
	pthread_mutex_unlock(&runner_workers_mutex);
	return status;
}

static SparkStatus RunnerGroupOpenRanks(RunnerGroup *group,
	const SparkDeviceStageRunnerConfig *config)
{
	SparkStatus status = SparkDeviceCollectiveLocalCreate(&group->collective, group->degree);
	for (uint32_t rank = 0u; status == SPARK_STATUS_OK && rank < group->degree; ++rank) {
		SparkDeviceStageRunnerConfig member = *config;
		char *path = group->paths[rank];
		(void)SparkDeviceRankPath(config->pack_path, rank, path, sizeof(group->paths[rank]));
		member.pack_path = path;
		member.tp_rank = rank;
		member.collective = &group->collective;
		status = RunnerOpenRank(&group->ranks[rank], &member, 0u);
		if (status != SPARK_STATUS_OK) {
			fprintf(stderr, "device_stage_runner: rank %u of TP%u group failed (%s)\n",
				rank, group->degree, group->paths[rank]);
		}
	}
	return status;
}

static SparkStatus RunnerGroupOpen(SparkDeviceStageRunner **out,
	const SparkDeviceStageRunnerConfig *config)
{
	char probe[sizeof(((RunnerGroup *)0)->paths[0])];
	SparkDeviceStageRunner *leader;
	RunnerGroup *group;
	SparkStatus status;
	*out = 0;
	if (SparkDeviceRankPath(config->pack_path, 0u, probe, sizeof(probe)) == 0u) {
		fprintf(stderr, "device_stage_runner: TP%u group path needs rank00 or rank0\n",
			config->tp_degree);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	leader = (SparkDeviceStageRunner *)runner_alloc_zero(1u, sizeof(*leader));
	group = (RunnerGroup *)runner_alloc_zero(1u, sizeof(*group));
	if (leader == 0 || group == 0) {
		runner_close_free(leader);
		runner_close_free(group);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	leader->config = *config;
	leader->pack_fd = -1;
	leader->tp_degree = config->tp_degree;
	leader->group = group;
	group->degree = config->tp_degree;
	pthread_mutex_init(&group->mutex, 0);
	pthread_cond_init(&group->posted, 0);
	pthread_cond_init(&group->finished, 0);
	status = SparkDeviceInitialize(0);
	leader->device_open = status == SPARK_STATUS_OK ? 1u : 0u;
	if (status == SPARK_STATUS_OK)
		status = RunnerGroupOpenRanks(group, config);
	if (status == SPARK_STATUS_OK)
		status = RunnerGroupSpawn(group);
	if (status != SPARK_STATUS_OK) {
		SparkDeviceStageRunnerClose(leader);
		return status;
	}
	leader->info = group->ranks[0]->info;
	leader->geometry = group->ranks[0]->geometry;
	leader->model = group->ranks[0]->model;
	for (uint32_t rank = 1u; rank < group->degree; ++rank) {
		leader->info.pack_bytes += group->ranks[rank]->info.pack_bytes;
		leader->info.streamed_bytes_per_token += group->ranks[rank]->info.streamed_bytes_per_token;
		leader->info.streamed_bytes_per_chunk += group->ranks[rank]->info.streamed_bytes_per_chunk;
		leader->info.device_state_bytes += group->ranks[rank]->info.device_state_bytes;
	}
	*out = leader;
	return SPARK_STATUS_OK;
}

static void RunnerGroupClose(SparkDeviceStageRunner *runner)
{
	RunnerGroup *group = runner->group;
	const uint32_t cap = (uint32_t)(sizeof(runner_workers) / sizeof(runner_workers[0]));
	(void)RunnerGroupDispatch(group, RUNNER_GROUP_QUIT);
	for (uint32_t i = 1u; i <= group->threads_started; ++i)
		pthread_join(group->threads[i], 0);
	pthread_mutex_lock(&runner_workers_mutex);
	for (uint32_t i = 0u; i < cap; ++i) {
		if (runner_workers[i].group == group)
			runner_workers[i].group = 0;
	}
	pthread_mutex_unlock(&runner_workers_mutex);
	for (uint32_t i = 0u; i < group->degree; ++i)
		SparkDeviceStageRunnerClose(group->ranks[i]);
	if (group->collective.context != 0)
		SparkDeviceCollectiveLocalDestroy(&group->collective);
	pthread_cond_destroy(&group->finished);
	pthread_cond_destroy(&group->posted);
	pthread_mutex_destroy(&group->mutex);
	runner_close_free(group);
	if (runner->device_open != 0u)
		(void)SparkDeviceShutdown();
	runner_close_free(runner);
}

#endif
