#pragma once

#include <stdint.h>
#include <string.h>

#include "sparkpipe/spark_device.h"
#include "sparkpipe/spark_status.h"
#include "sparkpipe/spark_tp_device_collective.h"

#define SPARK_TP_CHAIN_MODE_EAGER 0u
#define SPARK_TP_CHAIN_MODE_LINEAR 1u
#define SPARK_TP_CHAIN_MODE_GRAPH 2u
#define SPARK_TP_CHAIN_MODE_COUNT 3u
#define SPARK_TP_CHAIN_MAX_COLLECTIVES 2u
#define SPARK_TP_CHAIN_GRAPH_MAX_REGIMES 72u
#define SPARK_TP_CHAIN_GRAPH_MAX_ROWS 1024u
#define SPARK_TP_CHAIN_GRAPH_POW2_ROWS 256u
#define SPARK_TP_CHAIN_GRAPH_POW2_BUCKETS 9u
#define SPARK_TP_CHAIN_GRAPH_WIDE_STEP 64u
#define SPARK_TP_CHAIN_GRAPH_BUCKETS \
	(SPARK_TP_CHAIN_GRAPH_POW2_BUCKETS + \
	 (SPARK_TP_CHAIN_GRAPH_MAX_ROWS - SPARK_TP_CHAIN_GRAPH_POW2_ROWS) / SPARK_TP_CHAIN_GRAPH_WIDE_STEP)

typedef uint32_t (*SparkTpChainWalkFunction)(void *context);

typedef struct SparkTpChainCollectives {
	SparkTpDeviceCollective *items[SPARK_TP_CHAIN_MAX_COLLECTIVES];
	uint32_t count;
} SparkTpChainCollectives;

typedef struct SparkTpChainGraphTable {
	SparkDeviceProgram *program[SPARK_TP_CHAIN_GRAPH_MAX_REGIMES][SPARK_TP_CHAIN_GRAPH_BUCKETS];
	uint32_t captures;
	uint32_t failed;
} SparkTpChainGraphTable;

typedef struct SparkTpGraphRecordReq {
	const SparkTpChainCollectives *collectives;
	SparkDeviceQueue *queue;
	SparkTpChainWalkFunction walk;
	void *context;
	SparkDeviceProgram **program_out;
	uint32_t *site_out;
} SparkTpGraphRecordReq;

static inline SparkStatus SparkTpChainModeParse(const char *text, uint32_t *mode)
{
	if (mode == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (text == 0 || strcmp(text, "eager") == 0) {
		*mode = SPARK_TP_CHAIN_MODE_EAGER;
	} else if (strcmp(text, "linear") == 0) {
		*mode = SPARK_TP_CHAIN_MODE_LINEAR;
	} else if (strcmp(text, "graph") == 0) {
		*mode = SPARK_TP_CHAIN_MODE_GRAPH;
	} else {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	return SPARK_STATUS_OK;
}

static inline const char *SparkTpChainModeName(uint32_t mode)
{
	if (mode == SPARK_TP_CHAIN_MODE_LINEAR) {
		return "linear";
	}
	return mode == SPARK_TP_CHAIN_MODE_GRAPH ? "graph" : "eager";
}

static inline uint32_t SparkTpChainStreamOrdered(const SparkTpChainCollectives *collectives)
{
	uint32_t index;
	if (collectives == 0) {
		return 0u;
	}
	for (index = 0u; index < collectives->count; index++) {
		if (SparkTpDeviceCollectiveStreamOrdered(collectives->items[index]) == 0u) {
			return 0u;
		}
	}
	return 1u;
}

static inline void SparkTpChainDisarm(const SparkTpChainCollectives *collectives)
{
	uint32_t index;
	for (index = 0u; collectives != 0 && index < collectives->count; index++) {
		(void)SparkTpDeviceCollectiveDisarmCapture(collectives->items[index]);
	}
}

static inline SparkStatus SparkTpChainArm(const SparkTpChainCollectives *collectives)
{
	uint32_t index;
	if (collectives == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	for (index = 0u; index < collectives->count; index++) {
		SparkStatus status = SparkTpDeviceCollectiveArmCapture(collectives->items[index]);
		if (status != SPARK_STATUS_OK) {
			SparkTpChainDisarm(collectives);
			return status;
		}
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus SparkTpGraphPreLaunch(
	const SparkTpChainCollectives *collectives,
	SparkDeviceQueue *stream)
{
	uint32_t index;
	if (collectives == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	for (index = 0u; index < collectives->count; index++) {
		SparkStatus status = SparkTpDeviceCollectiveGraphPreLaunch(collectives->items[index], stream);
		if (status == SPARK_STATUS_OK) {
			status = SparkTpDeviceCollectiveGraphCancelSeed(collectives->items[index], stream);
		}
		if (status != SPARK_STATUS_OK) {
			return status;
		}
	}
	return SPARK_STATUS_OK;
}
#define SparkTpChainGraphPreLaunch SparkTpGraphPreLaunch

static inline void SparkTpChainCancel(const SparkTpChainCollectives *collectives)
{
	uint32_t index;
	for (index = 0u; collectives != 0 && index < collectives->count; index++) {
		SparkTpDeviceCollectiveBroadcastCancel(collectives->items[index]);
	}
}

static inline SparkStatus SparkTpChainSettle(
	const SparkTpChainCollectives *collectives,
	SparkDeviceQueue *stream,
	uint32_t graph)
{
	uint32_t index;
	SparkStatus status = SPARK_STATUS_OK;
	if (collectives == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	for (index = 0u; status == SPARK_STATUS_OK && index < collectives->count; index++) {
		if (graph != 0u) {
			status = SparkTpDeviceCollectiveGraphError(collectives->items[index]) == 0ull
				? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
		} else {
			status = SparkTpDeviceCollectiveVerifyDeferred(collectives->items[index], stream);
		}
	}
	if (graph != 0u) {
		SparkTpChainDisarm(collectives);
	}
	if (status != SPARK_STATUS_OK) {
		SparkTpChainCancel(collectives);
	}
	return status;
}

static inline uint32_t SparkTpGraphBucketIdx(uint32_t rows)
{
	uint32_t index = 0u;
	if (rows > SPARK_TP_CHAIN_GRAPH_POW2_ROWS) {
		return SPARK_TP_CHAIN_GRAPH_POW2_BUCKETS - 1u +
			(rows - SPARK_TP_CHAIN_GRAPH_POW2_ROWS + SPARK_TP_CHAIN_GRAPH_WIDE_STEP - 1u) /
			SPARK_TP_CHAIN_GRAPH_WIDE_STEP;
	}
	while ((1u << index) < rows) {
		index++;
	}
	return index;
}
#define SparkTpChainGraphBucketIndex SparkTpGraphBucketIdx

static inline uint32_t SparkTpGraphBucketRows(uint32_t rows)
{
	uint32_t index;
	if (rows == 0u || rows > SPARK_TP_CHAIN_GRAPH_MAX_ROWS) {
		return 0u;
	}
	index = SparkTpGraphBucketIdx(rows);
	return index < SPARK_TP_CHAIN_GRAPH_POW2_BUCKETS
		? (1u << index)
		: SPARK_TP_CHAIN_GRAPH_POW2_ROWS +
			(index + 1u - SPARK_TP_CHAIN_GRAPH_POW2_BUCKETS) * SPARK_TP_CHAIN_GRAPH_WIDE_STEP;
}
#define SparkTpChainGraphBucketRows SparkTpGraphBucketRows

static inline SparkDeviceProgram **SparkTpChainGraphEntry(
	SparkTpChainGraphTable *table,
	uint32_t regime,
	uint32_t rows)
{
	if (table == 0 || regime >= SPARK_TP_CHAIN_GRAPH_MAX_REGIMES) {
		return 0;
	}
	if (rows == 0u || rows > SPARK_TP_CHAIN_GRAPH_MAX_ROWS) {
		return 0;
	}
	return &table->program[regime][SparkTpGraphBucketIdx(rows)];
}

static inline SparkStatus spark_tp_destroy_slot(
	SparkDeviceProgram **slot,
	SparkDeviceQueue *queue,
	uint32_t *waited,
	SparkStatus *first_err)
{
	SparkStatus destroyed;
	if (*slot == 0) {
		return SPARK_STATUS_OK;
	}
	if (*waited == 0u && queue != 0) {
		SparkStatus wait_status = SparkDeviceQueueWait(queue, SPARK_DEVICE_WAIT_FOREVER);
		*waited = 1u;
		if (wait_status != SPARK_STATUS_OK) {
			return wait_status;
		}
	}
	destroyed = SparkDeviceProgramDestroy(*slot);
	if (destroyed != SPARK_STATUS_OK) {
		if (*first_err == SPARK_STATUS_OK) {
			*first_err = destroyed;
		}
		return SPARK_STATUS_OK;
	}
	*slot = 0;
	return SPARK_STATUS_OK;
}

static inline SparkStatus SparkTpGraphDestroy(
	SparkTpChainGraphTable *table,
	SparkDeviceQueue *queue)
{
	uint32_t regime;
	uint32_t bucket;
	uint32_t waited = 0u;
	SparkStatus first_err = SPARK_STATUS_OK;
	if (table == 0) {
		return SPARK_STATUS_OK;
	}
	for (regime = 0u; regime < SPARK_TP_CHAIN_GRAPH_MAX_REGIMES; regime++) {
		for (bucket = 0u; bucket < SPARK_TP_CHAIN_GRAPH_BUCKETS; bucket++) {
			SparkStatus w = spark_tp_destroy_slot(
				&table->program[regime][bucket], queue, &waited, &first_err);
			if (w != SPARK_STATUS_OK) {
				return w;
			}
		}
	}
	return first_err;
}
#define SparkTpChainGraphTableDestroy SparkTpGraphDestroy

static inline SparkStatus SparkTpGraphRecord(const SparkTpGraphRecordReq *req)
{
	SparkDeviceProgram *program = 0;
	SparkStatus status;
	SparkStatus finished;
	uint32_t site;
	if (req == 0 || req->collectives == 0 || req->queue == 0 || req->walk == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (req->program_out == 0 || req->site_out == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	*req->program_out = 0;
	*req->site_out = 0u;
	status = SparkTpChainArm(req->collectives);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	status = SparkDeviceProgramRecord(req->queue, "tp chain");
	if (status != SPARK_STATUS_OK) {
		SparkTpChainDisarm(req->collectives);
		return status;
	}
	site = req->walk(req->context);
	finished = SparkDeviceProgramFinish(req->queue, &program);
	*req->site_out = site;
	if (site != 0u || finished != SPARK_STATUS_OK || program == 0) {
		if (program != 0) {
			(void)SparkDeviceProgramDestroy(program);
		}
		SparkTpChainDisarm(req->collectives);
		if (site != 0u) {
			return SPARK_STATUS_INTERNAL_ERROR;
		}
		return finished != SPARK_STATUS_OK ? finished : SPARK_STATUS_IO_ERROR;
	}
	SparkTpChainDisarm(req->collectives);
	*req->program_out = program;
	return SPARK_STATUS_OK;
}
#define SparkTpChainGraphRecord(collectives, queue, walk, context, program_out, site_out) \
	SparkTpGraphRecord(&(const SparkTpGraphRecordReq){ \
		(collectives), (queue), (walk), (context), (program_out), (site_out)})
