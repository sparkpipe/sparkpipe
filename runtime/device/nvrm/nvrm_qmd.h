#pragma once

#include <stdint.h>

#include "sparkpipe/spark_status.h"
#include "runtime/device/nvrm/nvrm_cubin.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_NVRM_QMD_WORDS 96u
#define SPARK_NVRM_QMD_ALIGN 256u
#define SPARK_NVRM_BANK0_DRIVER_BYTES 0x380u
#define SPARK_NVRM_BANK_ALIGN 256u
#define SPARK_NVRM_SHARED_CONFIG_KIB_MAX 100u
#define SPARK_NVRM_BANK0_WORD_BLOCK_X 216u
#define SPARK_NVRM_BANK0_WORD_BLOCK_Y 217u
#define SPARK_NVRM_BANK0_WORD_BLOCK_Z 218u
#define SPARK_NVRM_BANK0_WORD_GRID_X 220u
#define SPARK_NVRM_BANK0_WORD_GRID_Y 221u
#define SPARK_NVRM_BANK0_WORD_GRID_Z 222u
#define SPARK_NVRM_BANK0_WORD_PARAMETERS 210u
#define SPARK_NVRM_BANK0_WORD_CLUSTER_DIM 168u
#define SPARK_NVRM_BANK0_WORD_CLUSTER_RECIPROCAL 172u
#define SPARK_NVRM_BANK0_WORD_CLUSTER_COUNT 176u
#define SPARK_NVRM_BANK0_WORD_CLUSTER_RANKS 179u

typedef struct SparkNvrmQmd {
	uint32_t word[SPARK_NVRM_QMD_WORDS];
} SparkNvrmQmd;

typedef struct SparkNvrmLaunchShape {
	uint64_t program_address;
	uint64_t program_bytes;
	uint32_t grid[3];
	uint32_t block[3];
	uint32_t registers;
	uint32_t barriers;
	uint32_t shared_bytes;
	uint32_t resident_shared_bytes;
	uint32_t local_bytes;
	uint32_t sass_version;
	uint64_t bank_address[SPARK_NVRM_CUBIN_BANKS];
	uint32_t bank_bytes[SPARK_NVRM_CUBIN_BANKS];
	uint32_t bank_mask;
	uint64_t release_address;
	uint64_t release_payload;
	uint32_t release_timestamp;
	uint32_t cluster[3];
	uint32_t latch_arrive;
	uint32_t latch_wait;
	uint64_t next_qmd_address;
} SparkNvrmLaunchShape;

typedef struct SparkNvrmBank0Req {
	uint64_t shared_window, local_window, bank_address;
	const uint32_t *grid, *block, *cluster;
	const void *arguments;
	uint32_t argument_bytes, bank_bytes;
} SparkNvrmBank0Req;

SparkStatus SparkNvrmQmdWrite(SparkNvrmQmd *qmd, uint32_t high, uint32_t low, uint64_t value,
	const char *owner);
uint64_t SparkNvrmQmdRead(const SparkNvrmQmd *qmd, uint32_t high, uint32_t low);
SparkStatus SparkNvrmQmdBuild(const SparkNvrmLaunchShape *shape, SparkNvrmQmd *qmd, const char *owner);
SparkStatus SparkNvrmQmdStamp(const SparkNvrmQmd *template_qmd, const SparkNvrmLaunchShape *shape,
	SparkNvrmQmd *qmd, const char *owner);
SparkStatus SparkNvrmBank0Pack(const SparkNvrmCubinKernel *kernel, const SparkNvrmBank0Req *req,
	uint8_t *bank, const char *owner);
int32_t SparkNvrmBank0Claimed(uint32_t word);

#define SparkNvrmBank0WordClaimed SparkNvrmBank0Claimed
#define SparkNvrmBank0Build(k, sw, lw, gr, bl, cl, args, ab, bnk, addr, bb, own) \
	SparkNvrmBank0Pack((k), &(const SparkNvrmBank0Req){ \
		(sw), (lw), (addr), (gr), (bl), (cl), (args), (ab), (bb) }, (bnk), (own))

#ifdef __cplusplus
}
#endif
