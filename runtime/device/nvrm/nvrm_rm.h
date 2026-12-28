#pragma once

#include <stdint.h>

#include "sparkpipe/spark_status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_NVRM_LOW(range) (0 ? range)
#define SPARK_NVRM_HIGH(range) (1 ? range)
#define SPARK_NVRM_MASK(range) \
	((((1ull << (SPARK_NVRM_HIGH(range) - SPARK_NVRM_LOW(range))) - 1ull) << 1) | 1ull)
#define SPARK_NVRM_VALUE(range, value) \
	((((uint64_t)(value)) & SPARK_NVRM_MASK(range)) << SPARK_NVRM_LOW(range))
#define SPARK_NVRM_FIELD(word, range) \
	((((uint64_t)(word)) >> SPARK_NVRM_LOW(range)) & SPARK_NVRM_MASK(range))

typedef struct SparkNvrmRm {
	int32_t control;
	int32_t uvm;
	uint32_t client;
	uint64_t objects;
	char loaded_version[64];
} SparkNvrmRm;

typedef struct SparkNvrmRmIoctlOp {
	int32_t fd;
	uint32_t number;
	void *parameters;
	uint32_t bytes;
} SparkNvrmRmIoctlOp;

typedef struct SparkNvrmRmAllocOp {
	uint32_t parent;
	uint32_t class_number;
	void *parameters;
	uint32_t bytes;
	uint32_t *handle;
} SparkNvrmRmAllocOp;

typedef struct SparkNvrmRmCtrlOp {
	uint32_t object;
	uint32_t command;
	void *parameters;
	uint32_t bytes;
} SparkNvrmRmCtrlOp;

typedef struct SparkNvrmRmUvmOp {
	int32_t fd;
	uint32_t command;
	void *parameters;
	uint32_t bytes;
	uint32_t *rm_status;
} SparkNvrmRmUvmOp;

SparkStatus SparkNvrmRmOpen(SparkNvrmRm *rm, const char *owner);
void SparkNvrmRmClose(SparkNvrmRm *rm);
SparkStatus SparkNvrmRmIoctlCall(const SparkNvrmRmIoctlOp *op,
	const char *operation, const char *owner);
#define SparkNvrmRmIoctl(fd, num, p, b, op_name, own) \
	SparkNvrmRmIoctlCall(&(const SparkNvrmRmIoctlOp){(fd), (num), (p), (b)}, (op_name), (own))
SparkStatus SparkNvrmRmAllocObj(SparkNvrmRm *rm,
	const SparkNvrmRmAllocOp *op, const char *owner);
#define SparkNvrmRmAlloc(rm, par, cls, p, b, h, own) \
	SparkNvrmRmAllocObj((rm), &(const SparkNvrmRmAllocOp){(par), (cls), (p), (b), (h)}, (own))
SparkStatus SparkNvrmRmFree(SparkNvrmRm *rm, uint32_t parent, uint32_t handle, const char *owner);
SparkStatus SparkNvrmRmCtrlCall(SparkNvrmRm *rm,
	const SparkNvrmRmCtrlOp *op, const char *owner);
#define SparkNvrmRmControl(rm, obj, cmd, p, b, own) \
	SparkNvrmRmCtrlCall((rm), &(const SparkNvrmRmCtrlOp){(obj), (cmd), (p), (b)}, (own))
SparkStatus SparkNvrmRmUvmCall(SparkNvrmRm *rm, const SparkNvrmRmUvmOp *op,
	const char *operation, const char *owner);
#define SparkNvrmRmUvm(rm, fd, cmd, p, b, st, op_name, own) \
	SparkNvrmRmUvmCall((rm), &(const SparkNvrmRmUvmOp){(fd), (cmd), (p), (b), (st)}, (op_name), (own))
SparkStatus SparkNvrmRmStatus(uint32_t rm_status, const char *operation, const char *owner);
const char *SparkNvrmRmStatusText(uint32_t rm_status);
SparkStatus SparkNvrmRmOpenDevice(SparkNvrmRm *rm, uint32_t minor, int32_t *fd, const char *owner);

#ifdef __cplusplus
}
#endif
