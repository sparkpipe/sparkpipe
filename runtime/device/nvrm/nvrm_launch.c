#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_error_site.h"
#include "runtime/device/device_backend.h"
#include "runtime/device/nvrm/nvrm_launch.h"
#include "runtime/device/nvrm/nvrm_occupancy.h"
#include "classes/compute/clcec0.h"

#define LAUNCH_COMPUTE_SUBCHANNEL 1u
#define LAUNCH_BARRIERS 1u
#define LAUNCH_PATH_BYTES 4096u
#define LAUNCH_CUBIN_SUFFIX ".cubin"
#define LAUNCH_MANIFEST_SUFFIX ".manifest"

#define LAUNCH_TRY(call) \
	do { \
		const SparkStatus launch_status = (call); \
		if (launch_status != SPARK_STATUS_OK) { \
			SPARK_FAIL(launch_status); \
		} \
	} while (0)

static void *launch_alloc_bytes(size_t size)
{
	return malloc(size);
}

static void *launch_alloc_grow(void *ptr, size_t size)
{
	return realloc(ptr, size);
}

static void launch_free_ptr(void *ptr)
{
	free(ptr);
}

static SparkStatus LaunchManifest(SparkNvrmProgram *program, const SparkNvrmProgramImage *spec, const char *owner)
{
	uint32_t index;
	LAUNCH_TRY(SparkNvrmManifestParse(spec->manifest, spec->manifest_bytes, owner, &program->manifest));
	LAUNCH_TRY(SparkNvrmManifestCheck(&program->manifest, spec->blob, spec->bytes, &program->cubin, owner));
	for (index = 0u; index < program->cubin.kernel_count; index++) {
		SparkNvrmCubinKernel *k = &program->cubin.kernels[index];
		const SparkNvrmManifestKernel *reported = SparkNvrmManifestKernelNamed(&program->manifest, k->name);
		k->barriers = reported->barriers;
		k->frame_bytes = reported->stack_bytes;
		k->clustered = reported->clustered;
		memcpy(k->cluster, reported->cluster, sizeof(reported->cluster));
		k->cluster_limit = reported->cluster_limit;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus LaunchRelocateProgram(SparkNvrmGpu *gpu, SparkNvrmProgram *program, const char *owner)
{
	uint32_t index;
	uint32_t stack = 0u;
	SparkStatus status;
	memcpy(program->code.cpu, program->cubin.image, (size_t)program->cubin.image_bytes);
	status = SparkNvrmCubinRelocate(&program->cubin, program->code.address, program->code.cpu, owner);
	for (index = 0u; index < program->cubin.kernel_count; index++) {
		uint32_t kstack = program->cubin.kernels[index].stack_bytes;
		stack = kstack > stack ? kstack : stack;
	}
	if (status == SPARK_STATUS_OK && stack > UINT32_MAX - SPARK_NVRM_LOCAL_EXTRA_BYTES) {
		status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT,
			"library_load",
			owner,
			0,
			"the kernel stack bytes overflow local memory");
	}
	if (status == SPARK_STATUS_OK) {
		status = SparkNvrmEnsureLocalMemory(gpu, stack + SPARK_NVRM_LOCAL_EXTRA_BYTES, owner);
	}
	return status;
}

SparkStatus SparkNvrmProgramLoadImage(
	SparkNvrmGpu *gpu,
	const SparkNvrmProgramImage *image,
	SparkNvrmProgram *program,
	const char *owner)
{
	SparkStatus status;
	memset(program, 0, sizeof(*program));
	program->code.map_fd = -1;
	LAUNCH_TRY(SparkNvrmCubinParse(image->blob, image->bytes, owner, &program->cubin));
	status = LaunchManifest(program, image, owner);
	if (status == SPARK_STATUS_OK) {
		status = SparkNvrmMemoryAllocate(
			gpu, program->cubin.image_bytes + SPARK_NVRM_PROGRAM_PAD, SPARK_NVRM_MEMORY_HOST, &program->code, owner);
	}
	if (status == SPARK_STATUS_OK) {
		status = LaunchRelocateProgram(gpu, program, owner);
	}
	if (status != SPARK_STATUS_OK) {
		SparkNvrmProgramRelease(gpu, program);
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}

uint8_t *SparkNvrmReadFile(const char *path, uint64_t *bytes)
{
	FILE *file = fopen(path, "rb");
	uint8_t *data = 0;
	int64_t length = -1;
	if (file == 0) {
		return 0;
	}
	if (fseek(file, 0, SEEK_END) == 0) {
		length = (int64_t)ftell(file);
	}
	if (length >= 0 && fseek(file, 0, SEEK_SET) == 0) {
		data = (uint8_t *)launch_alloc_bytes((size_t)length + 1u);
	}
	if (data != 0 && fread(data, 1u, (size_t)length, file) != (size_t)length) {
		launch_free_ptr(data);
		data = 0;
	}
	fclose(file);
	if (data != 0) {
		data[length] = 0u;
		*bytes = (uint64_t)length;
	}
	return data;
}

static SparkStatus LaunchMissing(const char *path, const char *what, const char *owner)
{
	char text[128];
	SparkStatus status;
	snprintf(text, sizeof(text), "cannot read %s %.80s", what, path);
	status = SparkDeviceRecordError(SPARK_STATUS_NOT_FOUND, "library_load", owner, 0, text);
	SPARK_FAIL(status);
}

SparkStatus SparkNvrmProgramLoadFile(
	SparkNvrmGpu *gpu,
	const char *path,
	SparkNvrmProgram *program,
	const char *owner)
{
	char manifest_path[LAUNCH_PATH_BYTES];
	const size_t length = strlen(path);
	const size_t suffix = sizeof(LAUNCH_CUBIN_SUFFIX) - 1u;
	uint64_t bytes = 0u;
	uint64_t manifest_bytes = 0u;
	uint8_t *blob;
	uint8_t *manifest;
	SparkStatus status;
	if (length <= suffix || strcmp(path + length - suffix, LAUNCH_CUBIN_SUFFIX) != 0 ||
		length - suffix + sizeof(LAUNCH_MANIFEST_SUFFIX) > sizeof(manifest_path)) {
		status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT,
			"library_load",
			owner,
			0,
			"a kernel image is a .cubin file with its .manifest beside it");
		SPARK_FAIL(status);
	}
	snprintf(manifest_path, sizeof(manifest_path), "%.*s%s", (int32_t)(length - suffix), path, LAUNCH_MANIFEST_SUFFIX);
	blob = SparkNvrmReadFile(path, &bytes);
	if (blob == 0) {
		return LaunchMissing(path, "the kernel image", owner);
	}
	manifest = SparkNvrmReadFile(manifest_path, &manifest_bytes);
	if (manifest == 0) {
		launch_free_ptr(blob);
		return LaunchMissing(manifest_path, "the kernel image's manifest", owner);
	}
	status = SparkNvrmProgramLoad(gpu, blob, bytes, (const char *)manifest, manifest_bytes, program, owner);
	launch_free_ptr(manifest);
	launch_free_ptr(blob);
	if (status != SPARK_STATUS_OK) {
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}

void SparkNvrmProgramRelease(SparkNvrmGpu *gpu, SparkNvrmProgram *program)
{
	if (program->code.bytes != 0u) {
		SparkNvrmMemoryRelease(gpu, &program->code);
	}
	SparkNvrmManifestRelease(&program->manifest);
	SparkNvrmCubinRelease(&program->cubin);
	memset(program, 0, sizeof(*program));
	program->code.map_fd = -1;
}

SparkStatus SparkNvrmKernelRunnable(const SparkNvrmCubinKernel *kernel, const char *owner)
{
	char text[160];
	SparkStatus status;
	if (kernel->stack_bytes <= kernel->frame_bytes) {
		return SPARK_STATUS_OK;
	}
	snprintf(
		text,
		sizeof(text),
		"%.40s: %" PRIu32 " of its %" PRIu32 " stack bytes are frames of functions it calls, "
		"which the backend cannot run yet",
		kernel->name,
		kernel->stack_bytes - kernel->frame_bytes,
		kernel->stack_bytes);
	status = SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED, "kernel_launch", owner, 0, text);
	SPARK_FAIL(status);
}

uint32_t SparkNvrmLaunchSlotBytes(const SparkNvrmCubinKernel *kernel)
{
	uint64_t aligned = 0u;
	if (kernel == 0 || kernel->bank[0].bytes > SPARK_NVRM_CUBIN_BANK_MAX_BYTES) {
		return SPARK_NVRM_SLOT_RING_BYTES + SPARK_NVRM_QMD_ALIGN;
	}
	aligned = (kernel->bank[0].bytes + SPARK_NVRM_BANK_ALIGN - 1u) /
		SPARK_NVRM_BANK_ALIGN * SPARK_NVRM_BANK_ALIGN;
	return SPARK_NVRM_LAUNCH_QMD_BYTES + (uint32_t)aligned;
}

static uint32_t LaunchResidentShared(
	const SparkNvrmGpu *gpu,
	const SparkNvrmCubinKernel *kernel,
	const SparkNvrmLaunchRequest *request,
	uint32_t shared)
{
	SparkNvrmOccupancyLimits limits;
	const uint64_t threads = (uint64_t)request->block[0] * request->block[1] * request->block[2];
	uint64_t unit = SPARK_NVRM_OCCUPANCY_SHARED_UNIT;
	uint64_t rounded;
	uint64_t resident;
	if (shared == 0u || threads == 0u || threads > UINT32_MAX) {
		return shared;
	}
	limits.warps_per_sm = gpu->warps_per_sm;
	limits.registers_per_sm = SPARK_NVRM_OCCUPANCY_REGISTERS_PER_SM;
	limits.blocks_per_sm = SPARK_NVRM_OCCUPANCY_BLOCKS_PER_SM;
	limits.shared_per_sm = SPARK_NVRM_OCCUPANCY_SHARED_PER_SM;
	limits.register_unit = SPARK_NVRM_OCCUPANCY_REGISTER_UNIT;
	limits.shared_unit = SPARK_NVRM_OCCUPANCY_SHARED_UNIT;
	rounded = (shared + unit - 1u) / unit * unit;
	resident = (uint64_t)SparkNvrmOccupancy(&limits, (uint32_t)threads, kernel->registers, 0u) * rounded;
	return resident < SPARK_NVRM_OCCUPANCY_SHARED_PER_SM
		? (uint32_t)resident
		: SPARK_NVRM_OCCUPANCY_SHARED_PER_SM;
}

static void LaunchShape(
	const SparkNvrmGpu *gpu,
	const SparkNvrmProgram *program,
	const SparkNvrmLaunchRequest *request,
	SparkNvrmLaunchShape *shape)
{
	const SparkNvrmCubinKernel *kernel = request->kernel;
	uint32_t index;
	memset(shape, 0, sizeof(*shape));
	shape->program_address = program->code.address + kernel->code_offset;
	shape->program_bytes = kernel->code_bytes;
	memcpy(shape->grid, request->grid, sizeof(shape->grid));
	memcpy(shape->block, request->block, sizeof(shape->block));
	shape->registers = kernel->registers;
	shape->barriers = kernel->barriers > LAUNCH_BARRIERS ? kernel->barriers : LAUNCH_BARRIERS;
	shape->shared_bytes = kernel->shared_bytes + request->dynamic_shared_bytes;
	shape->resident_shared_bytes = LaunchResidentShared(gpu, kernel, request, shape->shared_bytes);
	shape->local_bytes = gpu->local_bytes_per_thread;
	shape->sass_version = gpu->sass_version;
	shape->bank_address[0] = request->slot_address + SPARK_NVRM_LAUNCH_QMD_BYTES;
	shape->bank_bytes[0] = request->slot_bytes - SPARK_NVRM_LAUNCH_QMD_BYTES;
	shape->bank_mask = 1u;
	for (index = 1u; index < SPARK_NVRM_CUBIN_BANKS; index++) {
		if (kernel->bank[index].present != 0u) {
			shape->bank_address[index] = program->code.address + kernel->bank[index].image_offset;
			shape->bank_bytes[index] = (uint32_t)kernel->bank[index].bytes;
			shape->bank_mask |= 1u << index;
		}
	}
	shape->release_address = request->release_address;
	shape->release_payload = request->release_payload;
	shape->latch_arrive = request->latch_arrive;
	shape->latch_wait = request->latch_wait;
	shape->next_qmd_address = request->next_qmd_address;
}

static SparkStatus LaunchRefuse(const char *owner, const char *text)
{
	const SparkStatus status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "kernel_launch", owner, 0, text);
	SPARK_FAIL(status);
}

static SparkStatus LaunchClusterResolve(
	const SparkNvrmLaunchRequest *request,
	uint32_t asked,
	uint32_t cluster[3],
	const char *owner)
{
	const SparkNvrmCubinKernel *kernel = request->kernel;
	char text[192];
	if (asked != 0u) {
		if (request->cluster[0] == 0u || request->cluster[1] == 0u || request->cluster[2] == 0u) {
			return LaunchRefuse(owner, "a cluster shape has three nonzero sizes");
		}
		if (kernel->cluster[0] != 0u && memcmp(request->cluster, kernel->cluster, sizeof(kernel->cluster)) != 0) {
			snprintf(
				text,
				sizeof(text),
				"%.40s was compiled for clusters of %" PRIu32 "x%" PRIu32 "x%" PRIu32
				" blocks, not %" PRIu32 "x%" PRIu32 "x%" PRIu32,
				kernel->name,
				kernel->cluster[0],
				kernel->cluster[1],
				kernel->cluster[2],
				request->cluster[0],
				request->cluster[1],
				request->cluster[2]);
			return LaunchRefuse(owner, text);
		}
		memcpy(cluster, request->cluster, 3u * sizeof(uint32_t));
		return SPARK_STATUS_OK;
	}
	if (kernel->cluster[0] != 0u) {
		memcpy(cluster, kernel->cluster, 3u * sizeof(uint32_t));
		return SPARK_STATUS_OK;
	}
	if (kernel->clustered != 0u) {
		snprintf(text, sizeof(text), "%.40s runs in clusters; launch it with a cluster shape", kernel->name);
		return LaunchRefuse(owner, text);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmLaunchClusterShape(const SparkNvrmLaunchRequest *request, uint32_t cluster[3], const char *owner)
{
	const SparkNvrmCubinKernel *kernel = request->kernel;
	const uint32_t asked = (request->cluster[0] | request->cluster[1] | request->cluster[2]) != 0u ? 1u : 0u;
	const uint32_t limit = kernel->cluster_limit != 0u && kernel->cluster_limit < SPARK_NVRM_CLUSTER_GROUPS_MAX
		? kernel->cluster_limit
		: SPARK_NVRM_CLUSTER_GROUPS_MAX;
	char text[192];
	uint64_t groups;
	uint32_t axis;
	memset(cluster, 0, 3u * sizeof(uint32_t));
	LAUNCH_TRY(LaunchClusterResolve(request, asked, cluster, owner));
	if (cluster[0] == 0u) {
		return SPARK_STATUS_OK;
	}
	for (axis = 0u; axis < 3u; axis++) {
		if (request->grid[axis] % cluster[axis] != 0u) {
			return LaunchRefuse(owner, "a cluster launch's grid is a whole number of clusters on every axis");
		}
	}
	groups = (uint64_t)cluster[0] * cluster[1] * cluster[2];
	if (groups > limit) {
		snprintf(
			text,
			sizeof(text),
			"a cluster of %" PRIu64 " blocks is over the limit of %" PRIu32 " for %.40s",
			groups,
			limit,
			kernel->name);
		return LaunchRefuse(owner, text);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus LaunchCheck(
	const SparkNvrmGpu *gpu,
	const SparkNvrmLaunchRequest *request,
	uint32_t cluster[3],
	const char *owner)
{
	if (request == 0 || request->kernel == 0 || request->slot == 0) {
		return LaunchRefuse(
			owner, "a launch needs a kernel and a 256-byte aligned slot for its descriptor and constant bank 0");
	}
	if ((request->slot_address & (SPARK_NVRM_QMD_ALIGN - 1u)) != 0u ||
		request->slot_bytes > SPARK_NVRM_SLOT_RING_BYTES ||
		request->slot_bytes < SparkNvrmLaunchSlotBytes(request->kernel)) {
		return LaunchRefuse(
			owner, "a launch needs a kernel and a 256-byte aligned slot for its descriptor and constant bank 0");
	}
	LAUNCH_TRY(SparkNvrmKernelRunnable(request->kernel, owner));
	LAUNCH_TRY(SparkNvrmLaunchClusterShape(request, cluster, owner));
	if (request->dynamic_shared_bytes > UINT32_MAX - request->kernel->shared_bytes) {
		return LaunchRefuse(owner, "dynamic shared memory overflows 32-bit shared_bytes");
	}
	if ((uint64_t)gpu->local_bytes_per_thread < (uint64_t)request->kernel->stack_bytes + SPARK_NVRM_LOCAL_EXTRA_BYTES) {
		return LaunchRefuse(owner, "the kernel needs more local memory than its program provisioned");
	}
	return SPARK_STATUS_OK;
}

static uint32_t LaunchCacheMatches(
	const SparkNvrmQmdCache *cache,
	const SparkNvrmGpu *gpu,
	const SparkNvrmLaunchRequest *request,
	const uint32_t cluster[3])
{
	if (cache->dynamic_shared_bytes != request->dynamic_shared_bytes ||
		cache->local_bytes != gpu->local_bytes_per_thread ||
		cache->slot_bytes != request->slot_bytes) {
		return 0u;
	}
	if (memcmp(cache->block, request->block, sizeof(cache->block)) != 0 ||
		memcmp(cache->cluster, cluster, sizeof(cache->cluster)) != 0) {
		return 0u;
	}
	return 1u;
}

static SparkStatus LaunchStampCached(
	const SparkNvrmQmdCache *cache,
	const SparkNvrmLaunchRequest *request,
	const uint32_t cluster[3],
	const char *owner)
{
	SparkNvrmLaunchShape shape;
	SparkNvrmQmd qmd;
	shape.grid[0] = request->grid[0];
	shape.grid[1] = request->grid[1];
	shape.grid[2] = request->grid[2];
	shape.cluster[0] = cluster[0];
	shape.cluster[1] = cluster[1];
	shape.cluster[2] = cluster[2];
	shape.bank_address[0] = request->slot_address + SPARK_NVRM_LAUNCH_QMD_BYTES;
	shape.bank_mask = 1u;
	shape.release_address = request->release_address;
	shape.release_payload = request->release_payload;
	shape.release_timestamp = 0u;
	shape.latch_arrive = request->latch_arrive;
	shape.latch_wait = request->latch_wait;
	shape.next_qmd_address = request->next_qmd_address;
	LAUNCH_TRY(SparkNvrmQmdStamp(&cache->template_qmd, &shape, &qmd, owner));
	memcpy(request->slot, qmd.word, sizeof(qmd.word));
	return SPARK_STATUS_OK;
}

static int32_t LaunchTryPopulateCache(
	const SparkNvrmGpu *gpu,
	const SparkNvrmProgram *program,
	const SparkNvrmLaunchRequest *request,
	const uint32_t cluster[3],
	const char *owner)
{
	SparkNvrmQmdCache *cache = request->qmd_cache;
	SparkNvrmLaunchShape base;
	LaunchShape(gpu, program, request, &base);
	memcpy(base.cluster, cluster, sizeof(base.cluster));
	base.grid[0] = cluster[0] != 0u ? cluster[0] : 1u;
	base.grid[1] = cluster[1] != 0u ? cluster[1] : 1u;
	base.grid[2] = cluster[2] != 0u ? cluster[2] : 1u;
	base.bank_address[0] = 64u;
	base.release_address = 0u;
	base.release_payload = 0u;
	base.latch_arrive = 0u;
	base.latch_wait = 0u;
	base.next_qmd_address = 0u;
	if (SparkNvrmQmdBuild(&base, &cache->template_qmd, owner) == SPARK_STATUS_OK) {
		memcpy(cache->block, request->block, sizeof(cache->block));
		memcpy(cache->cluster, cluster, sizeof(cache->cluster));
		cache->dynamic_shared_bytes = request->dynamic_shared_bytes;
		cache->local_bytes = gpu->local_bytes_per_thread;
		cache->slot_bytes = request->slot_bytes;
		__atomic_store_n(&cache->state, 2u, __ATOMIC_RELEASE);
		return 1;
	}
	__atomic_store_n(&cache->state, 0u, __ATOMIC_RELEASE);
	return 0;
}

static SparkStatus LaunchBuild(
	const SparkNvrmGpu *gpu,
	const SparkNvrmProgram *program,
	const SparkNvrmLaunchRequest *request,
	const uint32_t cluster[3],
	const char *owner)
{
	SparkNvrmQmdCache *cache = request->qmd_cache;
	SparkNvrmLaunchShape shape;
	SparkNvrmQmd qmd;
	LAUNCH_TRY(SparkNvrmBank0Build(
		request->kernel,
		gpu->shared_window,
		gpu->local_window,
		request->grid,
		request->block,
		cluster,
		request->arguments,
		request->argument_bytes,
		request->slot + SPARK_NVRM_LAUNCH_QMD_BYTES,
		request->slot_address + SPARK_NVRM_LAUNCH_QMD_BYTES,
		request->slot_bytes - SPARK_NVRM_LAUNCH_QMD_BYTES,
		owner));
	if (cache != 0) {
		uint32_t state = __atomic_load_n(&cache->state, __ATOMIC_ACQUIRE);
		if (state == 2u && LaunchCacheMatches(cache, gpu, request, cluster) != 0u) {
			return LaunchStampCached(cache, request, cluster, owner);
		}
		if (state == 0u &&
			__atomic_compare_exchange_n(&cache->state, &state, 1u, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED) &&
			LaunchTryPopulateCache(gpu, program, request, cluster, owner) != 0) {
			return LaunchStampCached(cache, request, cluster, owner);
		}
	}
	LaunchShape(gpu, program, request, &shape);
	memcpy(shape.cluster, cluster, sizeof(shape.cluster));
	LAUNCH_TRY(SparkNvrmQmdBuild(&shape, &qmd, owner));
	memcpy(request->slot, qmd.word, sizeof(qmd.word));
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmLaunchDescribe(
	const SparkNvrmGpu *gpu,
	const SparkNvrmProgram *program,
	const SparkNvrmLaunchRequest *request,
	const char *owner)
{
	uint32_t cluster[3];
	LAUNCH_TRY(LaunchCheck(gpu, request, cluster, owner));
	return LaunchBuild(gpu, program, request, cluster, owner);
}

void SparkNvrmLaunchWords(uint32_t *words, uint64_t slot_address)
{
	words[0] = SparkNvrmMethodHeader(LAUNCH_COMPUTE_SUBCHANNEL, NVCEC0_SEND_PCAS_A, 1u);
	words[1] = (uint32_t)(slot_address >> 8);
	words[2] = SparkNvrmMethodHeader(LAUNCH_COMPUTE_SUBCHANNEL, NVCEC0_SEND_SIGNALING_PCAS2_B, 1u);
	words[3] = NVCEC0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_PREFETCH_SCHEDULE;
}

SparkStatus SparkNvrmLaunchQueue(
	SparkNvrmGpu *gpu,
	SparkNvrmChannel *channel,
	const SparkNvrmProgram *program,
	const SparkNvrmLaunchRequest *request,
	const char *owner)
{
	uint32_t words[SPARK_NVRM_LAUNCH_WORDS];
	uint32_t cluster[3];
	LAUNCH_TRY(LaunchCheck(gpu, request, cluster, owner));
	LAUNCH_TRY(SparkNvrmBindLocalMemory(gpu, channel, owner));
	LAUNCH_TRY(LaunchBuild(gpu, program, request, cluster, owner));
	SparkNvrmLaunchWords(words, request->slot_address);
	return SparkNvrmPushWords(channel, words, SPARK_NVRM_LAUNCH_WORDS, owner);
}

static uint32_t launch_latch;
static uint32_t launch_latch_segment = SPARK_NVRM_LATCH_SEGMENT;

uint32_t SparkNvrmLatchSegment(void)
{
	return __atomic_load_n(&launch_latch_segment, __ATOMIC_RELAXED);
}

void SparkNvrmLatchSegmentSet(uint32_t launches)
{
	__atomic_store_n(&launch_latch_segment, launches != 0u ? launches : SPARK_NVRM_LATCH_SEGMENT, __ATOMIC_RELAXED);
}

static uint32_t LaunchLatch(void)
{
	uint32_t latch;
	do {
		latch = __atomic_add_fetch(&launch_latch, 1u, __ATOMIC_RELAXED) & (SPARK_NVRM_PROGRAM_LATCH_FIRST - 1u);
	} while (latch == 0u);
	return latch;
}

typedef struct LatchRange {
	uint32_t base;
	uint32_t count;
} LatchRange;

static pthread_mutex_t latch_ranges_lock = PTHREAD_MUTEX_INITIALIZER;
static LatchRange *latch_ranges;
static uint32_t latch_range_count;
static uint32_t latch_range_capacity;

SparkStatus SparkNvrmLatchRangeTake(uint32_t count, uint32_t *base, const char *owner)
{
	uint64_t start = SPARK_NVRM_PROGRAM_LATCH_FIRST;
	uint32_t index;
	SparkStatus status = SPARK_STATUS_OK;
	*base = 0u;
	if (count == 0u) {
		return SPARK_STATUS_OK;
	}
	pthread_mutex_lock(&latch_ranges_lock);
	for (index = 0u; index < latch_range_count && start + count > latch_ranges[index].base; index++) {
		start = (uint64_t)latch_ranges[index].base + latch_ranges[index].count;
	}
	if (start + count > UINT64_C(1) << 32) {
		status = SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED,
			"program_finish",
			owner,
			0,
			"no range of latch ids is free for the program's launches");
	} else if (latch_range_count == latch_range_capacity) {
		const uint32_t capacity = latch_range_capacity != 0u ? 2u * latch_range_capacity : 64u;
		LatchRange *grown = (LatchRange *)launch_alloc_grow(latch_ranges, (size_t)capacity * sizeof(*grown));
		if (grown == 0) {
			status = SparkDeviceRecordError(
				SPARK_STATUS_CAPACITY_EXCEEDED, "program_finish", owner, 0, "out of host memory for the latch ranges");
		} else {
			latch_ranges = grown;
			latch_range_capacity = capacity;
		}
	}
	if (status == SPARK_STATUS_OK) {
		memmove(
			latch_ranges + index + 1u,
			latch_ranges + index,
			(size_t)(latch_range_count - index) * sizeof(*latch_ranges));
		latch_ranges[index].base = (uint32_t)start;
		latch_ranges[index].count = count;
		latch_range_count++;
		*base = (uint32_t)start;
	}
	pthread_mutex_unlock(&latch_ranges_lock);
	if (status != SPARK_STATUS_OK) {
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}

void SparkNvrmLatchRangeGive(uint32_t base, uint32_t count)
{
	uint32_t index;
	if (count == 0u) {
		return;
	}
	pthread_mutex_lock(&latch_ranges_lock);
	for (index = 0u; index < latch_range_count; index++) {
		if (latch_ranges[index].base == base && latch_ranges[index].count == count) {
			memmove(
				latch_ranges + index,
				latch_ranges + index + 1u,
				(size_t)(latch_range_count - index - 1u) * sizeof(*latch_ranges));
			latch_range_count--;
			break;
		}
	}
	pthread_mutex_unlock(&latch_ranges_lock);
}

static uint32_t LaunchComputeReady(const SparkNvrmGpu *gpu, const SparkNvrmChannel *channel)
{
	if (channel->last_engine != SPARK_NVRM_ENGINE_COMPUTE || channel->after_value != 0u) {
		return 0u;
	}
	return channel->local_address == gpu->local_memory.address ? 1u : 0u;
}

SparkStatus SparkNvrmLaunchRun(
	const SparkNvrmLaunchTarget *target,
	const SparkNvrmLaunchRequest *request,
	uint64_t *value,
	const char *owner)
{
	SparkNvrmGpu *gpu = target->gpu;
	SparkNvrmChannel *channel = target->channel;
	const SparkNvrmProgram *program = target->program;
	SparkNvrmLaunchRequest ordered = *request;
	const uint64_t bound = channel->local_address;
	const uint32_t ready = LaunchComputeReady(gpu, channel);
	const uint32_t latched = ready != 0u && request->dependent != 0u && channel->latch != 0u &&
		channel->latch_run + 1u < SparkNvrmLatchSegment() ? 1u : 0u;
	const uint32_t combined_wait = ready != 0u && latched == 0u &&
		channel->push_used == channel->push_submitted ? 1u : 0u;
	SparkStatus status;
	ordered.release_address = channel->fence.address;
	ordered.release_payload = channel->fence_value + 1u;
	ordered.latch_arrive = LaunchLatch();
	ordered.latch_wait = latched != 0u ? channel->latch : 0u;
	if (combined_wait != 0u) {
		uint32_t cluster[3];
		uint32_t words[SPARK_NVRM_WAIT_IDLE_WORDS + SPARK_NVRM_LAUNCH_WORDS];
		LAUNCH_TRY(LaunchCheck(gpu, &ordered, cluster, owner));
		LAUNCH_TRY(LaunchBuild(gpu, program, &ordered, cluster, owner));
		SparkNvrmWaitIdleWords(words);
		SparkNvrmLaunchWords(words + SPARK_NVRM_WAIT_IDLE_WORDS, ordered.slot_address);
		status = SparkNvrmPushWords(channel, words, SPARK_NVRM_WAIT_IDLE_WORDS + SPARK_NVRM_LAUNCH_WORDS, owner);
	} else {
		LAUNCH_TRY(
			latched != 0u
				? SparkNvrmOpBeginLatched(channel, owner)
				: SparkNvrmOpBegin(channel, SPARK_NVRM_ENGINE_COMPUTE, owner));
		status = SparkNvrmLaunchQueue(gpu, channel, program, &ordered, owner);
	}
	if (status == SPARK_STATUS_OK) {
		status = SparkNvrmOpEnd(gpu, channel, SPARK_NVRM_ENGINE_COMPUTE, value, owner);
	}
	if (status != SPARK_STATUS_OK) {
		SparkNvrmOpAbandon(channel);
		channel->local_address = bound;
		SPARK_FAIL(status);
	}
	channel->latch = ordered.latch_arrive;
	channel->latch_run = latched != 0u ? channel->latch_run + 1u : 0u;
	return SPARK_STATUS_OK;
}
