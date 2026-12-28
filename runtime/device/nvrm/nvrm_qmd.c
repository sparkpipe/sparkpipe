#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "sparkpipe/spark_error_site.h"
#include "runtime/device/device_backend.h"
#include "runtime/device/nvrm/nvrm_qmd.h"

#define MW(range) range
#include "classes/compute/clcec0qmd.h"

#define QMD_HIGH(field) ((uint32_t)(1 ? field))
#define QMD_LOW(field) ((uint32_t)(0 ? field))
#define QMD_PUT(builder, field, value) \
	QmdPut((builder), QMD_HIGH(field), QMD_LOW(field), (uint64_t)(value), #field)
#define QMD_BITS 3072u
#define QMD_PREFETCH_SIZE_MAX 0x1ffu
#define QMD_GROUP_ALL 0x3fu
#define QMD_GRID_WIDTH_MAX 0x7fffffffu
#define QMD_GRID_EXTENT_MAX 0xffffu
#define QMD_BLOCK_THREADS_MAX 1024u
#define QMD_BLOCK_DEPTH_MAX 64u
#define QMD_SHARED_CONFIG_MAX 0x1au
#define BANK0_WINDOW_WORD_SHARED 188u
#define BANK0_WINDOW_WORD_LOCAL 190u
#define BANK0_WORD_LAST 223u
#define BANK0_LAST_VALUE 0xfffdc0u

typedef struct QmdBuilder {
	SparkNvrmQmd *qmd;
	const char *refused;
} QmdBuilder;

static inline uint64_t QmdMask(uint32_t width)
{
	return width >= 64u ? UINT64_MAX : ((uint64_t)1 << width) - 1u;
}

static inline void QmdStore(SparkNvrmQmd *qmd, uint32_t high, uint32_t low, uint64_t value)
{
	const uint32_t first = low >> 5u;
	const uint32_t last = high >> 5u;
	const uint32_t shift = low & 31u;
	const uint32_t width = high - low + 1u;
	if (first == last) {
		const uint32_t mask = (width == 32u ? UINT32_MAX : ((1u << width) - 1u)) << shift;
		qmd->word[first] = (qmd->word[first] & ~mask) | (((uint32_t)value << shift) & mask);
		return;
	}
	{
		const uint32_t low_bits = 32u - shift;
		const uint32_t low_mask = UINT32_MAX << shift;
		uint32_t remaining = width - low_bits;
		uint64_t rest = value >> low_bits;
		uint32_t word = first + 1u;
		qmd->word[first] = (qmd->word[first] & ~low_mask) | ((uint32_t)value << shift);
		while (remaining >= 32u) {
			qmd->word[word++] = (uint32_t)rest;
			rest >>= 32u;
			remaining -= 32u;
		}
		if (remaining != 0u) {
			const uint32_t high_mask = (1u << remaining) - 1u;
			qmd->word[word] = (qmd->word[word] & ~high_mask) | ((uint32_t)rest & high_mask);
		}
	}
}

static inline void QmdPut(
	QmdBuilder *builder,
	uint32_t high,
	uint32_t low,
	uint64_t value,
	const char *field)
{
	if (builder->refused != 0) {
		return;
	}
	if (high < low || high >= QMD_BITS || high - low >= 64u ||
		(value & ~QmdMask(high - low + 1u)) != 0u) {
		builder->refused = field;
		return;
	}
	QmdStore(builder->qmd, high, low, value);
}

static SparkStatus QmdFailRefused(const QmdBuilder *builder, const char *owner)
{
	char text[128];
	const char *name = builder->refused + strlen("NVCEC0_QMDV05_00_");
	snprintf(text, sizeof(text), "the launch value for %s does not fit its field", name);
	return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "kernel_launch", owner, 0, text);
}

SparkStatus SparkNvrmQmdWrite(
	SparkNvrmQmd *qmd,
	uint32_t high,
	uint32_t low,
	uint64_t value,
	const char *owner)
{
	QmdBuilder builder = {qmd, 0};
	if (qmd == 0) {
		const SparkStatus status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "kernel_launch", owner, 0,
			"needs a launch descriptor");
		SPARK_FAIL(status);
	}
	QmdPut(&builder, high, low, value, "field");
	if (builder.refused != 0) {
		char text[96];
		snprintf(text, sizeof(text),
			"0x%" PRIx64 " does not fit launch descriptor bits %u:%u", value, high, low);
		const SparkStatus status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "kernel_launch", owner, 0, text);
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}

uint64_t SparkNvrmQmdRead(const SparkNvrmQmd *qmd, uint32_t high, uint32_t low)
{
	uint32_t first;
	uint32_t last;
	uint32_t shift;
	uint32_t width;
	uint64_t value;
	if (qmd == 0 || high < low || high >= QMD_BITS || high - low >= 64u) {
		return 0u;
	}
	first = low >> 5u;
	last = high >> 5u;
	shift = low & 31u;
	width = high - low + 1u;
	if (first == last) {
		const uint32_t mask = width == 32u ? UINT32_MAX : ((1u << width) - 1u);
		return (qmd->word[first] >> shift) & mask;
	}
	value = qmd->word[first] >> shift;
	{
		uint32_t taken = 32u - shift;
		uint32_t word = first + 1u;
		uint32_t rem;
		uint32_t mask;
		while (word < last) {
			value |= (uint64_t)qmd->word[word++] << taken;
			taken += 32u;
		}
		rem = width - taken;
		mask = rem == 32u ? UINT32_MAX : ((1u << rem) - 1u);
		value |= (uint64_t)(qmd->word[last] & mask) << taken;
	}
	return value;
}

static uint32_t QmdSharedConfig(uint32_t shared_bytes)
{
	static const uint32_t choices[] = {32u, 64u, SPARK_NVRM_SHARED_CONFIG_KIB_MAX};
	uint32_t index;
	for (index = 0u; index < sizeof(choices) / sizeof(choices[0]); index++) {
		if (choices[index] * 1024u >= shared_bytes) {
			return choices[index] * 1024u / 4096u + 1u;
		}
	}
	return 0u;
}

static uint32_t QmdTripletHasZero(const uint32_t dims[3])
{
	return (dims[0] == 0u || dims[1] == 0u || dims[2] == 0u) ? 1u : 0u;
}

static uint32_t QmdClusterDividesGrid(const uint32_t grid[3], const uint32_t cluster[3])
{
	if (QmdTripletHasZero(cluster) != 0u) {
		return 0u;
	}
	if (grid[0] % cluster[0] != 0u || grid[1] % cluster[1] != 0u || grid[2] % cluster[2] != 0u) {
		return 0u;
	}
	return 1u;
}

static const char *QmdCommonProblem(const SparkNvrmLaunchShape *shape)
{
	if (QmdTripletHasZero(shape->grid) != 0u) {
		return "a launch needs at least one group of one thread";
	}
	if (shape->grid[0] > QMD_GRID_WIDTH_MAX || shape->grid[1] > QMD_GRID_EXTENT_MAX ||
		shape->grid[2] > QMD_GRID_EXTENT_MAX) {
		return "the grid is larger than a launch allows";
	}
	if (shape->release_address != 0u) {
		const uint64_t align_mask = shape->release_timestamp != 0u ? 0xfu : 0x7u;
		if ((shape->release_address & align_mask) != 0u) {
			return "the release semaphore is not aligned to its structure";
		}
	}
	if (shape->cluster[0] != 0u && QmdClusterDividesGrid(shape->grid, shape->cluster) == 0u) {
		return "a cluster launch's grid is a whole number of clusters on every axis";
	}
	if (shape->next_qmd_address != 0u) {
		const uint64_t align_mask = SPARK_NVRM_QMD_ALIGN - 1u;
		if ((shape->next_qmd_address & align_mask) != 0u || (shape->next_qmd_address >> 40) != 0u) {
			return "a dependent launch descriptor address is 256-byte aligned and below 2^40";
		}
	}
	return 0;
}

static const char *QmdBanksProblem(const SparkNvrmLaunchShape *shape)
{
	uint32_t index;
	if ((shape->bank_mask & 1u) == 0u || shape->bank_mask >> SPARK_NVRM_CUBIN_BANKS != 0u) {
		return "a launch needs constant bank 0 and at most 8 banks";
	}
	for (index = 0u; index < SPARK_NVRM_CUBIN_BANKS; index++) {
		if ((shape->bank_mask >> index & 1u) == 0u) {
			continue;
		}
		if ((shape->bank_address[index] & 0x3fu) != 0u || shape->bank_address[index] == 0u) {
			return "a constant bank address is not 64-byte aligned";
		}
	}
	return 0;
}

static const char *QmdShapeProblem(const SparkNvrmLaunchShape *shape)
{
	const char *problem = QmdCommonProblem(shape);
	uint64_t threads;
	if (problem != 0) {
		return problem;
	}
	if (QmdTripletHasZero(shape->block) != 0u) {
		return "a launch needs at least one group of one thread";
	}
	threads = (uint64_t)shape->block[0] * shape->block[1] * shape->block[2];
	if (shape->block[2] > QMD_BLOCK_DEPTH_MAX || threads > QMD_BLOCK_THREADS_MAX) {
		return "the group has more threads than a launch allows";
	}
	if ((shape->program_address & 0xfu) != 0u || shape->program_address == 0u) {
		return "the program address is not 16-byte aligned";
	}
	if (QmdSharedConfig(shape->shared_bytes) == 0u) {
		return "the group needs more shared memory than an SM configuration offers";
	}
	if ((shape->local_bytes & 0xfu) != 0u) {
		return "the per-thread local memory size is not a multiple of 16 bytes";
	}
	return QmdBanksProblem(shape);
}

static void QmdBanks(QmdBuilder *builder, const SparkNvrmLaunchShape *shape)
{
	uint32_t index;
	QMD_PUT(builder, NVCEC0_QMDV05_00_CONSTANT_BUFFER_INVALIDATE(0),
		NVCEC0_QMDV05_00_CONSTANT_BUFFER_INVALIDATE_TRUE);
	for (index = 0u; index < SPARK_NVRM_CUBIN_BANKS; index++) {
		const uint64_t shifted = shape->bank_address[index] >> 6;
		const uint64_t size = ((uint64_t)shape->bank_bytes[index] + 15u) >> 4;
		if ((shape->bank_mask >> index & 1u) == 0u) {
			continue;
		}
		QMD_PUT(builder, NVCEC0_QMDV05_00_CONSTANT_BUFFER_ADDR_LOWER_SHIFTED6(index),
			shifted & 0xffffffffu);
		QMD_PUT(builder, NVCEC0_QMDV05_00_CONSTANT_BUFFER_ADDR_UPPER_SHIFTED6(index),
			shifted >> 32);
		QMD_PUT(builder, NVCEC0_QMDV05_00_CONSTANT_BUFFER_SIZE_SHIFTED4(index), size);
		QMD_PUT(builder, NVCEC0_QMDV05_00_CONSTANT_BUFFER_VALID(index),
			NVCEC0_QMDV05_00_CONSTANT_BUFFER_VALID_TRUE);
	}
}

static void QmdProgram(QmdBuilder *builder, const SparkNvrmLaunchShape *shape)
{
	const uint64_t program = shape->program_address >> 4;
	const uint64_t prefetch = shape->program_address >> 8;
	const uint64_t raw_prefetch = shape->program_bytes >> 8;
	const uint64_t prefetch_size = raw_prefetch < QMD_PREFETCH_SIZE_MAX ? raw_prefetch : QMD_PREFETCH_SIZE_MAX;
	QMD_PUT(builder, NVCEC0_QMDV05_00_PROGRAM_ADDRESS_LOWER_SHIFTED4, program & 0xffffffffu);
	QMD_PUT(builder, NVCEC0_QMDV05_00_PROGRAM_ADDRESS_UPPER_SHIFTED4, program >> 32);
	QMD_PUT(builder, NVCEC0_QMDV05_00_PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED, prefetch & 0xffffffffu);
	QMD_PUT(builder, NVCEC0_QMDV05_00_PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED, prefetch >> 32);
	QMD_PUT(builder, NVCEC0_QMDV05_00_PROGRAM_PREFETCH_SIZE, prefetch_size);
	QMD_PUT(builder, NVCEC0_QMDV05_00_SASS_VERSION, shape->sass_version);
	QMD_PUT(builder, NVCEC0_QMDV05_00_REGISTER_COUNT, shape->registers);
	QMD_PUT(builder, NVCEC0_QMDV05_00_BARRIER_COUNT, shape->barriers);
	QMD_PUT(builder, NVCEC0_QMDV05_00_SHADER_LOCAL_MEMORY_HIGH_SIZE_SHIFTED4, shape->local_bytes >> 4);
}

static void QmdShape(QmdBuilder *builder, const SparkNvrmLaunchShape *shape)
{
	const uint32_t config = QmdSharedConfig(shape->shared_bytes);
	const uint32_t res_cfg = QmdSharedConfig(shape->resident_shared_bytes);
	const uint32_t max_cfg = QmdSharedConfig(SPARK_NVRM_SHARED_CONFIG_KIB_MAX * 1024u);
	const uint32_t target = (shape->resident_shared_bytes > shape->shared_bytes && res_cfg != 0u)
		? res_cfg : max_cfg;
	const uint32_t wanted = shape->resident_shared_bytes > shape->shared_bytes ? target : config;
	const uint32_t clustered = shape->cluster[0] != 0u ? 1u : 0u;
	QMD_PUT(builder, NVCEC0_QMDV05_00_GRID_WIDTH,
		clustered != 0u ? shape->grid[0] / shape->cluster[0] : shape->grid[0]);
	QMD_PUT(builder, NVCEC0_QMDV05_00_GRID_HEIGHT,
		clustered != 0u ? shape->grid[1] / shape->cluster[1] : shape->grid[1]);
	QMD_PUT(builder, NVCEC0_QMDV05_00_GRID_DEPTH,
		clustered != 0u ? shape->grid[2] / shape->cluster[2] : shape->grid[2]);
	QMD_PUT(builder, NVCEC0_QMDV05_00_CTA_THREAD_DIMENSION0, shape->block[0]);
	QMD_PUT(builder, NVCEC0_QMDV05_00_CTA_THREAD_DIMENSION1, shape->block[1]);
	QMD_PUT(builder, NVCEC0_QMDV05_00_CTA_THREAD_DIMENSION2, shape->block[2]);
	QMD_PUT(builder, NVCEC0_QMDV05_00_SHARED_MEMORY_SIZE_SHIFTED7, ((uint64_t)shape->shared_bytes + 127u) >> 7);
	QMD_PUT(builder, NVCEC0_QMDV05_00_MIN_SM_CONFIG_SHARED_MEM_SIZE, config);
	QMD_PUT(builder, NVCEC0_QMDV05_00_TARGET_SM_CONFIG_SHARED_MEM_SIZE, wanted);
	QMD_PUT(builder, NVCEC0_QMDV05_00_MAX_SM_CONFIG_SHARED_MEM_SIZE, QMD_SHARED_CONFIG_MAX);
}

static void QmdRelease(QmdBuilder *builder, const SparkNvrmLaunchShape *shape)
{
	uint32_t struct_size;
	if (shape->release_address == 0u) {
		return;
	}
	struct_size = shape->release_timestamp != 0u
		? NVCEC0_QMDV05_00_RELEASE_STRUCTURE_SIZE_SEMAPHORE_FOUR_WORDS
		: NVCEC0_QMDV05_00_RELEASE_STRUCTURE_SIZE_SEMAPHORE_TWO_WORDS;
	QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_SEMAPHORE0_ADDR_LOWER, shape->release_address & 0xffffffffu);
	QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_SEMAPHORE0_ADDR_UPPER, shape->release_address >> 32);
	QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_SEMAPHORE0_PAYLOAD_LOWER, shape->release_payload & 0xffffffffu);
	QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_SEMAPHORE0_PAYLOAD_UPPER, shape->release_payload >> 32);
	QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_ENABLE(0), NVCEC0_QMDV05_00_RELEASE_ENABLE_TRUE);
	QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_MEMBAR_TYPE(0), NVCEC0_QMDV05_00_RELEASE_MEMBAR_TYPE_FE_SYSMEMBAR);
	QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_PAYLOAD64B(0), NVCEC0_QMDV05_00_RELEASE_PAYLOAD64B_TRUE);
	QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_STRUCTURE_SIZE(0), struct_size);
	if (shape->release_timestamp == 0u && (shape->latch_arrive != 0u || shape->latch_wait != 0u)) {
		QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_REDUCTION_ENABLE(0),
			NVCEC0_QMDV05_00_RELEASE_REDUCTION_ENABLE_TRUE);
		QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_REDUCTION_OP(0),
			NVCEC0_QMDV05_00_RELEASE_REDUCTION_OP_RED_MAX);
		QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_REDUCTION_FORMAT(0),
			NVCEC0_QMDV05_00_RELEASE_REDUCTION_FORMAT_UNSIGNED);
	} else {
		QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_REDUCTION_ENABLE(0),
			NVCEC0_QMDV05_00_RELEASE_REDUCTION_ENABLE_FALSE);
		QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_REDUCTION_OP(0), 0u);
		QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_REDUCTION_FORMAT(0), 0u);
	}
}

static void QmdClearRelease(QmdBuilder *builder)
{
	QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_SEMAPHORE0_ADDR_LOWER, 0u);
	QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_SEMAPHORE0_ADDR_UPPER, 0u);
	QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_SEMAPHORE0_PAYLOAD_LOWER, 0u);
	QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_SEMAPHORE0_PAYLOAD_UPPER, 0u);
	QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_ENABLE(0), 0u);
	QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_MEMBAR_TYPE(0), 0u);
	QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_PAYLOAD64B(0), 0u);
	QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_STRUCTURE_SIZE(0), 0u);
	QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_REDUCTION_ENABLE(0), 0u);
	QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_REDUCTION_OP(0), 0u);
	QMD_PUT(builder, NVCEC0_QMDV05_00_RELEASE_REDUCTION_FORMAT(0), 0u);
}

static void QmdCluster(QmdBuilder *builder, const SparkNvrmLaunchShape *shape)
{
	if (shape->cluster[0] == 0u) {
		return;
	}
	QMD_PUT(builder, NVCEC0_QMDV05_00_QMD_TYPE, NVCEC0_QMDV05_00_QMD_TYPE_GRID_GPC_CGA);
	QMD_PUT(builder, NVCEC0_QMDV05_00_GPC_CGA_WIDTH, shape->cluster[0]);
	QMD_PUT(builder, NVCEC0_QMDV05_00_GPC_CGA_HEIGHT, shape->cluster[1]);
	QMD_PUT(builder, NVCEC0_QMDV05_00_GPC_CGA_DEPTH, shape->cluster[2]);
}

static void QmdLatch(QmdBuilder *builder, const SparkNvrmLaunchShape *shape)
{
	if (shape->latch_arrive != 0u) {
		QMD_PUT(builder, NVCEC0_QMDV05_00_ARRIVE_AT_LATCH_VALID,
			NVCEC0_QMDV05_00_ARRIVE_AT_LATCH_VALID_TRUE);
		QMD_PUT(builder, NVCEC0_QMDV05_00_ARRIVE_AT_LATCH_ID, shape->latch_arrive);
		QMD_PUT(builder, NVCEC0_QMDV05_00_ENABLE_PROGRAM_PRE_EXIT,
			NVCEC0_QMDV05_00_ENABLE_PROGRAM_PRE_EXIT_TRUE);
	}
	if (shape->next_qmd_address != 0u) {
		QMD_PUT(builder, NVCEC0_QMDV05_00_DEPENDENT_QMD0_ENABLE,
			NVCEC0_QMDV05_00_DEPENDENT_QMD0_ENABLE_TRUE);
		QMD_PUT(builder, NVCEC0_QMDV05_00_DEPENDENT_QMD0_ACTION,
			NVCEC0_QMDV05_00_DEPENDENT_QMD0_ACTION_QMD_SCHEDULE);
		QMD_PUT(builder, NVCEC0_QMDV05_00_DEPENDENT_QMD0_PREFETCH,
			NVCEC0_QMDV05_00_DEPENDENT_QMD0_PREFETCH_TRUE);
		QMD_PUT(builder, NVCEC0_QMDV05_00_DEPENDENT_QMD0_POINTER, shape->next_qmd_address >> 8);
	}
	if (shape->latch_wait == 0u) {
		return;
	}
	QMD_PUT(builder, NVCEC0_QMDV05_00_WAIT_ON_LATCH_VALID, NVCEC0_QMDV05_00_WAIT_ON_LATCH_VALID_TRUE);
	QMD_PUT(builder, NVCEC0_QMDV05_00_WAIT_ON_LATCH_ID, shape->latch_wait);
	QMD_PUT(builder, NVCEC0_QMDV05_00_HOLD_MEMBAR_UNTIL_LATCH_ACQUIRE,
		NVCEC0_QMDV05_00_HOLD_MEMBAR_UNTIL_LATCH_ACQUIRE_TRUE);
	QMD_PUT(builder, NVCEC0_QMDV05_00_LATCH_ACQUIRE_INVALIDATE_SHADER_DATA_CACHE, 1u);
	QMD_PUT(builder, NVCEC0_QMDV05_00_LATCH_ACQUIRE_INVALIDATE_TEXTURE_DATA_CACHE, 1u);
}

static void QmdClearUnusedLatch(QmdBuilder *builder, const SparkNvrmLaunchShape *shape)
{
	if (shape->latch_arrive == 0u) {
		QMD_PUT(builder, NVCEC0_QMDV05_00_ARRIVE_AT_LATCH_VALID, 0u);
		QMD_PUT(builder, NVCEC0_QMDV05_00_ARRIVE_AT_LATCH_ID, 0u);
		QMD_PUT(builder, NVCEC0_QMDV05_00_ENABLE_PROGRAM_PRE_EXIT, 0u);
	}
	if (shape->next_qmd_address == 0u) {
		QMD_PUT(builder, NVCEC0_QMDV05_00_DEPENDENT_QMD0_ENABLE, 0u);
		QMD_PUT(builder, NVCEC0_QMDV05_00_DEPENDENT_QMD0_ACTION, 0u);
		QMD_PUT(builder, NVCEC0_QMDV05_00_DEPENDENT_QMD0_PREFETCH, 0u);
		QMD_PUT(builder, NVCEC0_QMDV05_00_DEPENDENT_QMD0_POINTER, 0u);
	}
	if (shape->latch_wait == 0u) {
		QMD_PUT(builder, NVCEC0_QMDV05_00_WAIT_ON_LATCH_VALID, 0u);
		QMD_PUT(builder, NVCEC0_QMDV05_00_WAIT_ON_LATCH_ID, 0u);
		QMD_PUT(builder, NVCEC0_QMDV05_00_HOLD_MEMBAR_UNTIL_LATCH_ACQUIRE, 0u);
		QMD_PUT(builder, NVCEC0_QMDV05_00_LATCH_ACQUIRE_INVALIDATE_SHADER_DATA_CACHE, 0u);
		QMD_PUT(builder, NVCEC0_QMDV05_00_LATCH_ACQUIRE_INVALIDATE_TEXTURE_DATA_CACHE, 0u);
	}
}

static void QmdHeaderFields(QmdBuilder *builder)
{
	QMD_PUT(builder, NVCEC0_QMDV05_00_QMD_MAJOR_VERSION, 5u);
	QMD_PUT(builder, NVCEC0_QMDV05_00_QMD_MINOR_VERSION, 0u);
	QMD_PUT(builder, NVCEC0_QMDV05_00_QMD_TYPE, NVCEC0_QMDV05_00_QMD_TYPE_GRID_CTA);
	QMD_PUT(builder, NVCEC0_QMDV05_00_QMD_GROUP_ID, QMD_GROUP_ALL);
	QMD_PUT(builder, NVCEC0_QMDV05_00_INVALIDATE_TEXTURE_HEADER_CACHE, 1u);
	QMD_PUT(builder, NVCEC0_QMDV05_00_INVALIDATE_TEXTURE_SAMPLER_CACHE, 1u);
	QMD_PUT(builder, NVCEC0_QMDV05_00_INVALIDATE_TEXTURE_DATA_CACHE, 1u);
	QMD_PUT(builder, NVCEC0_QMDV05_00_INVALIDATE_SHADER_DATA_CACHE, 1u);
	QMD_PUT(builder, NVCEC0_QMDV05_00_API_VISIBLE_CALL_LIMIT, 1u);
	QMD_PUT(builder, NVCEC0_QMDV05_00_SAMPLER_INDEX, 1u);
	QMD_PUT(builder, NVCEC0_QMDV05_00_CWD_MEMBAR_TYPE, NVCEC0_QMDV05_00_CWD_MEMBAR_TYPE_L1_MEMBAR);
	QMD_PUT(builder, NVCEC0_QMDV05_00_CWD_MEMBAR_TASK_CHASING_ENABLE,
		NVCEC0_QMDV05_00_CWD_MEMBAR_TASK_CHASING_ENABLE_TRUE);
}

SparkStatus SparkNvrmQmdBuild(const SparkNvrmLaunchShape *shape, SparkNvrmQmd *qmd, const char *owner)
{
	QmdBuilder builder = {qmd, 0};
	const char *problem;
	if (shape == 0 || qmd == 0) {
		const SparkStatus status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "kernel_launch", owner, 0,
			"needs a launch shape and a descriptor");
		SPARK_FAIL(status);
	}
	problem = QmdShapeProblem(shape);
	if (problem != 0) {
		const SparkStatus status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "kernel_launch", owner, 0, problem);
		SPARK_FAIL(status);
	}
	memset(qmd, 0, sizeof(*qmd));
	QmdHeaderFields(&builder);
	QmdProgram(&builder, shape);
	QmdShape(&builder, shape);
	QmdBanks(&builder, shape);
	QmdRelease(&builder, shape);
	QmdCluster(&builder, shape);
	QmdLatch(&builder, shape);
	if (builder.refused != 0) {
		const SparkStatus status = QmdFailRefused(&builder, owner);
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}

static const char *QmdStampProblem(const SparkNvrmLaunchShape *shape)
{
	const char *problem = QmdCommonProblem(shape);
	if (problem != 0) {
		return problem;
	}
	if ((shape->bank_mask & 1u) == 0u || (shape->bank_address[0] & 0x3fu) != 0u ||
		shape->bank_address[0] == 0u) {
		return "a constant bank address is not 64-byte aligned";
	}
	return 0;
}

SparkStatus SparkNvrmQmdStamp(
	const SparkNvrmQmd *template_qmd,
	const SparkNvrmLaunchShape *shape,
	SparkNvrmQmd *qmd,
	const char *owner)
{
	QmdBuilder builder = {qmd, 0};
	const char *problem;
	uint64_t shifted;
	uint32_t clustered;
	if (template_qmd == 0 || shape == 0 || qmd == 0) {
		const SparkStatus status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "kernel_launch", owner, 0,
			"needs a launch shape and a descriptor");
		SPARK_FAIL(status);
	}
	problem = QmdStampProblem(shape);
	if (problem != 0) {
		const SparkStatus status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "kernel_launch", owner, 0, problem);
		SPARK_FAIL(status);
	}
	memcpy(qmd->word, template_qmd->word, sizeof(qmd->word));
	clustered = shape->cluster[0] != 0u ? 1u : 0u;
	QMD_PUT(&builder, NVCEC0_QMDV05_00_GRID_WIDTH,
		clustered != 0u ? shape->grid[0] / shape->cluster[0] : shape->grid[0]);
	QMD_PUT(&builder, NVCEC0_QMDV05_00_GRID_HEIGHT,
		clustered != 0u ? shape->grid[1] / shape->cluster[1] : shape->grid[1]);
	QMD_PUT(&builder, NVCEC0_QMDV05_00_GRID_DEPTH,
		clustered != 0u ? shape->grid[2] / shape->cluster[2] : shape->grid[2]);
	shifted = shape->bank_address[0] >> 6;
	QMD_PUT(&builder, NVCEC0_QMDV05_00_CONSTANT_BUFFER_ADDR_LOWER_SHIFTED6(0), shifted & 0xffffffffu);
	QMD_PUT(&builder, NVCEC0_QMDV05_00_CONSTANT_BUFFER_ADDR_UPPER_SHIFTED6(0), shifted >> 32);
	if (shape->release_address == 0u) {
		QmdClearRelease(&builder);
	} else {
		QmdRelease(&builder, shape);
	}
	QmdClearUnusedLatch(&builder, shape);
	QmdLatch(&builder, shape);
	if (builder.refused != 0) {
		const SparkStatus status = QmdFailRefused(&builder, owner);
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}

static uint32_t Bank0Reciprocal(uint32_t size)
{
	const float reciprocal = 1.0f / (float)size;
	uint32_t bits;
	memcpy(&bits, &reciprocal, sizeof(bits));
	return bits;
}

static void Bank0Word(uint8_t *bank, uint32_t word, uint32_t value)
{
	memcpy(bank + (size_t)word * sizeof(value), &value, sizeof(value));
}

_Static_assert(
	SPARK_NVRM_BANK0_WORD_BLOCK_X > BANK0_WINDOW_WORD_LOCAL + 1u &&
	SPARK_NVRM_BANK0_WORD_GRID_Z < BANK0_WORD_LAST,
	"the launch-shape words lie in the driver area, clear of the window and last words");
_Static_assert(
	SPARK_NVRM_BANK0_WORD_PARAMETERS > BANK0_WINDOW_WORD_LOCAL + 1u &&
	SPARK_NVRM_BANK0_WORD_PARAMETERS + 1u < SPARK_NVRM_BANK0_WORD_BLOCK_X,
	"the parameters' address lies in the driver area, clear of the window and launch-shape words");
_Static_assert(
	SPARK_NVRM_BANK0_WORD_CLUSTER_DIM + 2u < SPARK_NVRM_BANK0_WORD_CLUSTER_RECIPROCAL &&
	SPARK_NVRM_BANK0_WORD_CLUSTER_RECIPROCAL + 2u < SPARK_NVRM_BANK0_WORD_CLUSTER_COUNT &&
	SPARK_NVRM_BANK0_WORD_CLUSTER_COUNT + 2u < SPARK_NVRM_BANK0_WORD_CLUSTER_RANKS &&
	SPARK_NVRM_BANK0_WORD_CLUSTER_RANKS < BANK0_WINDOW_WORD_SHARED,
	"the cluster words lie in the driver area below the window words");

static uint32_t Bank0InRange(uint32_t word, uint32_t start, uint32_t count)
{
	return (word >= start && word < start + count) ? 1u : 0u;
}

static uint32_t Bank0ClusterWord(uint32_t word)
{
	if (Bank0InRange(word, SPARK_NVRM_BANK0_WORD_CLUSTER_DIM, 3u) != 0u) {
		return 1u;
	}
	if (Bank0InRange(word, SPARK_NVRM_BANK0_WORD_CLUSTER_RECIPROCAL, 3u) != 0u) {
		return 1u;
	}
	if (Bank0InRange(word, SPARK_NVRM_BANK0_WORD_CLUSTER_COUNT, 3u) != 0u) {
		return 1u;
	}
	return word == SPARK_NVRM_BANK0_WORD_CLUSTER_RANKS ? 1u : 0u;
}

static const uint32_t bank0_dimension_words[6] = {
	SPARK_NVRM_BANK0_WORD_BLOCK_X, SPARK_NVRM_BANK0_WORD_BLOCK_Y, SPARK_NVRM_BANK0_WORD_BLOCK_Z,
	SPARK_NVRM_BANK0_WORD_GRID_X, SPARK_NVRM_BANK0_WORD_GRID_Y, SPARK_NVRM_BANK0_WORD_GRID_Z
};

int32_t SparkNvrmBank0Claimed(uint32_t word)
{
	uint32_t index;
	if (Bank0InRange(word, BANK0_WINDOW_WORD_SHARED, 2u) != 0u ||
		Bank0InRange(word, BANK0_WINDOW_WORD_LOCAL, 2u) != 0u ||
		Bank0InRange(word, SPARK_NVRM_BANK0_WORD_PARAMETERS, 2u) != 0u) {
		return 1;
	}
	if (word == BANK0_WORD_LAST || Bank0ClusterWord(word) != 0u) {
		return 1;
	}
	for (index = 0u; index < sizeof(bank0_dimension_words) / sizeof(bank0_dimension_words[0]); index++) {
		if (bank0_dimension_words[index] == word) {
			return 1;
		}
	}
	return 0;
}

static void Bank0WriteShapeWords(
	uint8_t *bank,
	const uint32_t grid[3],
	const uint32_t block[3],
	const uint32_t *shape,
	uint32_t is_single)
{
	uint32_t index;
	for (index = 0u; index < 3u; index++) {
		const uint32_t dim = is_single != 0u ? 1u : shape[index];
		const uint32_t rcp = is_single != 0u ? 0x3f800000u : Bank0Reciprocal(shape[index]);
		const uint32_t cnt = is_single != 0u ? grid[index] : (grid[index] / shape[index]);
		Bank0Word(bank, bank0_dimension_words[index], block[index]);
		Bank0Word(bank, bank0_dimension_words[3u + index], grid[index]);
		Bank0Word(bank, SPARK_NVRM_BANK0_WORD_CLUSTER_DIM + index, dim);
		Bank0Word(bank, SPARK_NVRM_BANK0_WORD_CLUSTER_RECIPROCAL + index, rcp);
		Bank0Word(bank, SPARK_NVRM_BANK0_WORD_CLUSTER_COUNT + index, cnt);
	}
	Bank0Word(bank, SPARK_NVRM_BANK0_WORD_CLUSTER_RANKS,
		is_single != 0u ? 1u : (shape[0] * shape[1] * shape[2]));
}

static const char *Bank0Validate(
	const SparkNvrmCubinKernel *kernel,
	const uint32_t grid[3],
	const uint32_t *shape,
	uint64_t bank_address,
	uint32_t bank_bytes)
{
	if (bank_address == 0u || (bank_address & 0x3fu) != 0u) {
		return "needs the GPU address of constant bank 0, aligned to 64 bytes";
	}
	if (QmdClusterDividesGrid(grid, shape) == 0u) {
		return "a cluster has three nonzero sizes that divide the grid";
	}
	if (kernel->parameter_offset < SPARK_NVRM_BANK0_DRIVER_BYTES) {
		return "the kernel's parameters overlap the driver words of constant bank 0";
	}
	if ((uint64_t)kernel->parameter_offset + kernel->parameter_bytes > bank_bytes) {
		return "the constant bank is smaller than the kernel's parameters";
	}
	return 0;
}

static uint32_t Bank0InputsMissing(
	const SparkNvrmCubinKernel *kernel,
	const SparkNvrmBank0Req *req,
	const uint8_t *bank)
{
	if (kernel == 0 || req == 0 || bank == 0) {
		return 1u;
	}
	if (req->grid == 0 || req->block == 0) {
		return 1u;
	}
	return (req->arguments == 0 && req->argument_bytes != 0u) ? 1u : 0u;
}

SparkStatus SparkNvrmBank0Pack(
	const SparkNvrmCubinKernel *kernel,
	const SparkNvrmBank0Req *req,
	uint8_t *bank,
	const char *owner)
{
	const uint32_t single[3] = {1u, 1u, 1u};
	const uint32_t *shape;
	const char *problem = 0;
	uint64_t parameters;
	if (Bank0InputsMissing(kernel, req, bank) != 0u) {
		problem = "needs a kernel, its launch shape, its arguments and a constant bank";
	} else if (req->argument_bytes != kernel->parameter_bytes) {
		problem = "the argument block is not the size of the kernel's parameters";
	} else {
		shape = (req->cluster != 0 && req->cluster[0] != 0u) ? req->cluster : single;
		problem = Bank0Validate(kernel, req->grid, shape, req->bank_address, req->bank_bytes);
	}
	if (problem != 0) {
		const SparkStatus status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "kernel_launch", owner, 0, problem);
		SPARK_FAIL(status);
	}
	shape = (req->cluster != 0 && req->cluster[0] != 0u) ? req->cluster : single;
	memset(bank, 0, kernel->parameter_offset);
	Bank0Word(bank, BANK0_WINDOW_WORD_SHARED, (uint32_t)req->shared_window);
	Bank0Word(bank, BANK0_WINDOW_WORD_SHARED + 1u, (uint32_t)(req->shared_window >> 32));
	Bank0Word(bank, BANK0_WINDOW_WORD_LOCAL, (uint32_t)req->local_window);
	Bank0Word(bank, BANK0_WINDOW_WORD_LOCAL + 1u, (uint32_t)(req->local_window >> 32));
	Bank0Word(bank, BANK0_WORD_LAST, BANK0_LAST_VALUE);
	parameters = req->bank_address + kernel->parameter_offset;
	Bank0Word(bank, SPARK_NVRM_BANK0_WORD_PARAMETERS, (uint32_t)parameters);
	Bank0Word(bank, SPARK_NVRM_BANK0_WORD_PARAMETERS + 1u, (uint32_t)(parameters >> 32));
	Bank0WriteShapeWords(bank, req->grid, req->block, shape, shape == single ? 1u : 0u);
	if (req->argument_bytes != 0u) {
		memcpy(bank + kernel->parameter_offset, req->arguments, req->argument_bytes);
	}
	if (kernel->parameter_offset + req->argument_bytes < req->bank_bytes) {
		const uint32_t tail_off = kernel->parameter_offset + req->argument_bytes;
		memset(bank + tail_off, 0, req->bank_bytes - tail_off);
	}
	return SPARK_STATUS_OK;
}
