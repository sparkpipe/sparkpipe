#ifndef SPARKPIPE_DEVICE_TMAP_H
#define SPARKPIPE_DEVICE_TMAP_H

#include <dlfcn.h>
#include "runtime/device/device_kernel.h"

#define DEVICE_TENSOR_MAP_IMAGE "sparkpipe_device_kernels/tensor_map_build.cubin"
#define DEVICE_PROGRAM_OPS_IMAGE "sparkpipe_device_kernels/program_ops.cubin"
#define DEVICE_PROGRAM_COPY_KERNEL "SparkDeviceProgramCopy"
#define DEVICE_PROGRAM_FILL_KERNEL "SparkDeviceProgramFill"
#define DEVICE_TENSOR_MAP_KERNEL "SparkDeviceTensorMapBuild"
#define DEVICE_TENSOR_MAP_THREADS 64u
#define DEVICE_TENSOR_MAP_PARAMETERS 3u
#define DEVICE_TENSOR_MAP_TIMEOUT_NS 10000000000ull
#define DEVICE_TENSOR_MAP_DIMENSION_MAX 0xffffffffull
#define DEVICE_TENSOR_MAP_STRIDE_LIMIT (1ull << 40)
#define DEVICE_TENSOR_MAP_ELEMENT_STRIDE_MAX 8u
#define DEVICE_TENSOR_MAP_ALIGN 16u

static SparkDeviceLibrary *device_program_ops;
static SparkDeviceKernel *device_program_op_kernels[2];
static uint32_t device_program_ops_tried;
static char device_program_ops_failure[SPARK_DEVICE_ERROR_TEXT_BYTES];

static void DeviceProgramOpsReset(void)
{
	device_program_ops = 0;
	device_program_op_kernels[0] = 0;
	device_program_op_kernels[1] = 0;
	__atomic_store_n(&device_program_ops_tried, 0u, __ATOMIC_RELEASE);
	device_program_ops_failure[0] = '\0';
}

static inline SparkStatus DeviceTensorMapRefuse(const char *owner, uint32_t index, const char *what)
{
	char text[128];
	snprintf(text, sizeof(text), "tensor map %u: %s", index, what);
	return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "tensor_map", owner, 0, text);
}

static inline SparkStatus DeviceTensorMapAxisCheck(
	const SparkDeviceTensorMapRequest *req, uint32_t index, const char *owner)
{
	for (uint32_t axis = 0u; axis < req->rank; axis++) {
		if (req->dimension[axis] == 0u || req->dimension[axis] > DEVICE_TENSOR_MAP_DIMENSION_MAX)
			return DeviceTensorMapRefuse(owner, index, "every dimension must be 1 to 2^32 - 1 elements");
		if (req->box[axis] == 0u || req->box[axis] > SPARK_DEVICE_TENSOR_MAP_BOX_MAX)
			return DeviceTensorMapRefuse(owner, index, "every box edge must be 1 to 256 elements");
		if (req->element_stride[axis] == 0u || req->element_stride[axis] > DEVICE_TENSOR_MAP_ELEMENT_STRIDE_MAX)
			return DeviceTensorMapRefuse(owner, index, "every element stride must be 1 to 8");
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DeviceTensorMapStrideCheck(
	const SparkDeviceTensorMapRequest *req, uint32_t index, const char *owner)
{
	for (uint32_t axis = 0u; axis + 1u < req->rank; axis++) {
		uint64_t below = req->dimension[0];
		if (axis != 0u && __builtin_mul_overflow(req->stride_bytes[axis - 1u], req->dimension[axis], &below))
			return DeviceTensorMapRefuse(owner, index, "a stride must cover the dimensions below it");
		if ((req->stride_bytes[axis] % DEVICE_TENSOR_MAP_ALIGN) != 0u ||
			req->stride_bytes[axis] >= DEVICE_TENSOR_MAP_STRIDE_LIMIT)
			return DeviceTensorMapRefuse(owner, index, "every stride must be a multiple of 16 bytes below 2^40");
		if (req->stride_bytes[axis] < below)
			return DeviceTensorMapRefuse(owner, index, "a stride must cover the dimensions below it");
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus DeviceTensorMapSpan(
	const SparkDeviceTensorMapRequest *req, uint32_t index, const char *owner, uint64_t *span_out)
{
	uint64_t span = req->dimension[0];
	uint64_t end = 0u;
	for (uint32_t axis = 1u; axis < req->rank; axis++) {
		uint64_t step = 0u;
		if (__builtin_mul_overflow(req->dimension[axis] - 1u, req->stride_bytes[axis - 1u], &step) ||
			__builtin_add_overflow(span, step, &span))
			return DeviceTensorMapRefuse(owner, index, "the tensor byte span overflows 64 bits");
	}
	if (__builtin_add_overflow(req->address, span, &end))
		return DeviceTensorMapRefuse(owner, index, "the tensor byte span overflows 64 bits");
	*span_out = span;
	return SPARK_STATUS_OK;
}

static inline SparkStatus DeviceTensorMapCheck(
	const SparkDeviceTensorMapRequest *req, uint32_t index, const char *owner, uint64_t *span_out)
{
	if (req->address == 0u || (req->address % DEVICE_TENSOR_MAP_ALIGN) != 0u)
		return DeviceTensorMapRefuse(owner, index, "the address must be nonzero and 16-byte aligned");
	if (req->rank < 2u || req->rank > SPARK_DEVICE_TENSOR_MAP_RANK_MAX)
		return DeviceTensorMapRefuse(owner, index, "the rank must be 2 or 3");
	const uint32_t swz = req->swizzle_bytes;
	if (swz != 0u && swz != 32u && swz != 64u && swz != 128u)
		return DeviceTensorMapRefuse(owner, index, "the swizzle must be 0, 32, 64 or 128 bytes");
	SparkStatus status = DeviceTensorMapAxisCheck(req, index, owner);
	if (status != SPARK_STATUS_OK)
		return status;
	if ((req->box[0] % DEVICE_TENSOR_MAP_ALIGN) != 0u)
		return DeviceTensorMapRefuse(owner, index, "the box's inner edge must be a multiple of 16 bytes");
	if (swz != 0u && req->box[0] > swz)
		return DeviceTensorMapRefuse(owner, index, "the box's inner edge must fit in the swizzle span");
	status = DeviceTensorMapStrideCheck(req, index, owner);
	if (status != SPARK_STATUS_OK)
		return status;
	return DeviceTensorMapSpan(req, index, owner, span_out);
}

static inline SparkStatus DeviceKernelImage(
	const char *image, const char *operation, char *path, size_t capacity, const char *owner)
{
	Dl_info info;
	memset(&info, 0, sizeof(info));
	if (dladdr((void *)(uintptr_t)&SparkDeviceTensorMapEncode, &info) == 0 || info.dli_fname == 0)
		return SparkDeviceRecordError(
			SPARK_STATUS_NOT_FOUND, operation, owner, 0, "cannot find the device library's directory");
	const char *slash = strrchr(info.dli_fname, '/');
	if (slash == 0)
		return SparkDeviceRecordError(
			SPARK_STATUS_NOT_FOUND, operation, owner, 0, "cannot find the device library's directory");
	const size_t dir_len = (size_t)(slash - info.dli_fname);
	const size_t img_len = strlen(image);
	if (dir_len + 1u + img_len >= capacity)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, operation, owner, 0, "a device kernel image's path is too long");
	memcpy(path, info.dli_fname, dir_len);
	path[dir_len] = '/';
	memcpy(path + dir_len + 1u, image, img_len + 1u);
	return SPARK_STATUS_OK;
}

static inline SparkStatus DeviceProgramOpsOpen(
	SparkDeviceLibrary **lib, SparkDeviceKernel *kernels[2], char failure[SPARK_DEVICE_ERROR_TEXT_BYTES])
{
	static const char *const names[2] = { DEVICE_PROGRAM_COPY_KERNEL, DEVICE_PROGRAM_FILL_KERNEL };
	char path[4096];
	failure[0] = '\0';
	SparkStatus status = DeviceKernelImage(
		DEVICE_PROGRAM_OPS_IMAGE, "program_finish", path, sizeof(path), "program copies");
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceLibraryLoad(lib, path, "program copies");
	for (uint32_t op = 0u; status == SPARK_STATUS_OK && op < 2u; op++)
		status = SparkDeviceKernelCreate(&kernels[op], *lib, names[op]);
	if (status != SPARK_STATUS_OK) {
		snprintf(failure, SPARK_DEVICE_ERROR_TEXT_BYTES, "%s", SparkDeviceLastError()->text);
		for (uint32_t op = 0u; op < 2u; op++) {
			if (kernels[op] != 0)
				(void)SparkDeviceKernelDestroy(kernels[op]);
			kernels[op] = 0;
		}
		if (*lib != 0)
			(void)SparkDeviceLibraryUnload(*lib);
		*lib = 0;
	}
	return status;
}

static void DeviceProgramOpsLoad(void)
{
	char failure[SPARK_DEVICE_ERROR_TEXT_BYTES];
	SparkDeviceLibrary *lib = 0;
	SparkDeviceKernel *kernels[2] = { 0, 0 };
	DeviceOpsLock();
	DeviceReadLock();
	const uint32_t tried = __atomic_load_n(&device_program_ops_tried, __ATOMIC_ACQUIRE);
	DeviceReadUnlock();
	if (tried == 0u) {
		(void)DeviceProgramOpsOpen(&lib, kernels, failure);
		DeviceLock();
		device_program_ops = lib;
		device_program_op_kernels[0] = kernels[0];
		device_program_op_kernels[1] = kernels[1];
		snprintf(device_program_ops_failure, sizeof(device_program_ops_failure), "%s", failure);
		__atomic_store_n(&device_program_ops_tried, 1u, __ATOMIC_RELEASE);
		DeviceUnlock();
	}
	DeviceOpsUnlock();
}

static void DeviceProgramOpsEnsure(void)
{
	if (__atomic_load_n(&device_initialized, __ATOMIC_ACQUIRE) == 0u)
		return;
	if (SparkDeviceBackendProgramLowersCopies() == 0u)
		return;
	if (__atomic_load_n(&device_program_ops_tried, __ATOMIC_ACQUIRE) == 0u)
		DeviceProgramOpsLoad();
}

static SparkStatus DeviceProgramOpSlot(uint32_t op, uint64_t queue_id, const char *operation, int32_t *slot)
{
	SparkDeviceKernel *k = op < 2u ? device_program_op_kernels[op] : 0;
	*slot = k != 0 ? DeviceStampsSlot(k->stamps, queue_id) : -1;
	if (k != 0 && *slot < 0)
		return SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, operation, k->name, 0, "a binding is in flight on too many queues");
	return SPARK_STATUS_OK;
}

static void DeviceProgramOpStamp(uint32_t op, int32_t slot, SparkDeviceQueue *queue)
{
	if (slot >= 0 && op < 2u && device_program_op_kernels[op] != 0)
		DeviceStampAt(device_program_op_kernels[op]->stamps, slot, queue->id, queue->submitted);
}

static inline uint32_t DeviceProgramOpsBusyCount(void)
{
	uint32_t live = 0u;
	for (uint32_t op = 0u; op < 2u; op++) {
		const SparkDeviceKernel *k = device_program_op_kernels[op];
		if (k != 0 && (k->programs != 0u || DeviceStampsBusy(k->stamps) != 0u))
			live++;
	}
	return live;
}

static void DeviceProgramOpsUnload(void)
{
	SparkDeviceLibrary *lib = 0;
	SparkDeviceKernel *kernels[2] = { 0, 0 };
	DeviceOpsLock();
	DeviceLock();
	uint32_t live = DeviceProgramOpsBusyCount();
	if (live == 0u) {
		kernels[0] = device_program_op_kernels[0];
		kernels[1] = device_program_op_kernels[1];
		lib = device_program_ops;
		device_program_op_kernels[0] = 0;
		device_program_op_kernels[1] = 0;
		device_program_ops = 0;
		__atomic_store_n(&device_program_ops_tried, 0u, __ATOMIC_RELEASE);
	}
	DeviceUnlock();
	for (uint32_t op = 0u; op < 2u; op++) {
		if (kernels[op] != 0 && SparkDeviceKernelDestroy(kernels[op]) != SPARK_STATUS_OK)
			live++;
		else
			kernels[op] = 0;
	}
	if (live == 0u && lib != 0 && SparkDeviceLibraryUnload(lib) == SPARK_STATUS_OK)
		lib = 0;
	if (lib != 0 || kernels[0] != 0 || kernels[1] != 0) {
		DeviceLock();
		if (kernels[0] != 0)
			device_program_op_kernels[0] = kernels[0];
		if (kernels[1] != 0)
			device_program_op_kernels[1] = kernels[1];
		if (lib != 0)
			device_program_ops = lib;
		__atomic_store_n(&device_program_ops_tried, 1u, __ATOMIC_RELEASE);
		DeviceUnlock();
	}
	DeviceOpsUnlock();
}

SparkDeviceKernel *SparkDeviceProgramOpHold(uint32_t op, const char **failure)
{
	SparkDeviceKernel *kernel = op < 2u ? device_program_op_kernels[op] : 0;
	if (kernel != 0)
		kernel->programs++;
	else if (failure != 0)
		*failure = device_program_ops_failure[0] != '\0'
			? device_program_ops_failure
			: "the program copy kernels are not loaded";
	return kernel;
}

void SparkDeviceProgramOpRelease(SparkDeviceKernel *kernel)
{
	if (kernel != 0 && kernel->programs != 0u)
		kernel->programs--;
}

typedef struct DeviceTensorMapJob {
	SparkDeviceQueue *queue;
	const SparkDeviceKernel *kernel;
	const SparkDeviceBuffer *buffer;
	uint64_t map_offset;
	uint32_t count;
} DeviceTensorMapJob;

static inline SparkStatus DeviceTensorMapLaunch(const DeviceTensorMapJob *job, const char *owner)
{
	const uint64_t values[DEVICE_TENSOR_MAP_PARAMETERS] = {
		job->buffer->device, job->buffer->device + job->map_offset, job->count
	};
	uint8_t block[64];
	SparkDeviceKernelInfo info;
	memset(&info, 0, sizeof(info));
	SparkStatus status = SparkDeviceKernelGetInfo(job->kernel, &info);
	if (status != SPARK_STATUS_OK)
		return status;
	if (info.parameters == 0 || info.parameter_count != DEVICE_TENSOR_MAP_PARAMETERS ||
		info.parameter_bytes > sizeof(block))
		return SparkDeviceRecordError(
			SPARK_STATUS_TARGET_MISMATCH, "tensor_map", owner, 0, "the tensor map image's kernel takes other parameters");
	memset(block, 0, sizeof(block));
	for (uint32_t i = 0u; i < DEVICE_TENSOR_MAP_PARAMETERS; i++) {
		const SparkDeviceParameter *p = &info.parameters[i];
		if (p->bytes > sizeof(values[i]) || p->offset + p->bytes > info.parameter_bytes)
			return SparkDeviceRecordError(
				SPARK_STATUS_TARGET_MISMATCH,
				"tensor_map",
				owner,
				0,
				"the tensor map image's kernel takes other parameters");
		memcpy(block + p->offset, &values[i], p->bytes);
	}
	SparkDeviceLaunch launch;
	memset(&launch, 0, sizeof(launch));
	launch.groups.x = (job->count + DEVICE_TENSOR_MAP_THREADS - 1u) / DEVICE_TENSOR_MAP_THREADS;
	launch.groups.y = 1u;
	launch.groups.z = 1u;
	launch.threads.x = DEVICE_TENSOR_MAP_THREADS;
	launch.threads.y = 1u;
	launch.threads.z = 1u;
	launch.constants = block;
	launch.constant_bytes = info.parameter_bytes;
	status = SparkDeviceKernelLaunch(job->queue, job->kernel, &launch);
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceQueueWait(job->queue, DEVICE_TENSOR_MAP_TIMEOUT_NS);
	if (status == SPARK_STATUS_PENDING)
		status = SparkDeviceRecordError(
			SPARK_STATUS_IO_ERROR, "tensor_map", owner, 0, "the tensor map build did not finish within 10 s");
	return status;
}

static inline SparkStatus DeviceTensorMapBuild(
	const SparkDeviceTensorMapRequest *requests, uint32_t count, SparkDeviceTensorMap *maps, const char *owner)
{
	const uint64_t req_bytes = (uint64_t)count * sizeof(*requests);
	const uint64_t map_off =
		(req_bytes + SPARK_DEVICE_TENSOR_MAP_BYTES - 1u) / SPARK_DEVICE_TENSOR_MAP_BYTES * SPARK_DEVICE_TENSOR_MAP_BYTES;
	char path[4096];
	SparkDeviceLibrary *lib = 0;
	SparkDeviceKernel *kernel = 0;
	SparkDeviceQueue *queue = 0;
	SparkDeviceBuffer buf;
	memset(&buf, 0, sizeof(buf));
	SparkStatus status = DeviceKernelImage(DEVICE_TENSOR_MAP_IMAGE, "tensor_map", path, sizeof(path), owner);
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceLibraryLoad(&lib, path, owner);
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceKernelCreate(&kernel, lib, DEVICE_TENSOR_MAP_KERNEL);
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceAllocate(
			&buf,
			SPARK_DEVICE_SPACE_SHARED_COHERENT,
			map_off + (uint64_t)count * SPARK_DEVICE_TENSOR_MAP_BYTES,
			owner);
	if (status == SPARK_STATUS_OK && buf.host == 0)
		status = SparkDeviceRecordError(
			SPARK_STATUS_UNSUPPORTED, "tensor_map", owner, 0, "shared memory has no host view on this device");
	if (status == SPARK_STATUS_OK) {
		memcpy(buf.host, requests, (size_t)req_bytes);
		status = SparkDeviceQueueCreate(&queue, owner);
	}
	if (status == SPARK_STATUS_OK) {
		const DeviceTensorMapJob job = { queue, kernel, &buf, map_off, count };
		status = DeviceTensorMapLaunch(&job, owner);
	}
	if (status == SPARK_STATUS_OK)
		memcpy(maps, (const uint8_t *)buf.host + map_off, (size_t)count * SPARK_DEVICE_TENSOR_MAP_BYTES);
	if (queue != 0)
		(void)SparkDeviceQueueDestroy(queue);
	if (buf.bytes != 0u)
		(void)SparkDeviceFree(&buf);
	if (kernel != 0)
		(void)SparkDeviceKernelDestroy(kernel);
	if (lib != 0)
		(void)SparkDeviceLibraryUnload(lib);
	return status;
}

static inline SparkStatus DeviceTensorMapVerifyAllocations(
	const SparkDeviceTensorMapRequest *requests, uint32_t count, const char *owner)
{
	for (uint32_t i = 0u; i < count; i++) {
		uint64_t span = 0u;
		uint64_t offset = 0u;
		const SparkStatus chk = DeviceTensorMapSpan(&requests[i], i, owner, &span);
		if (chk != SPARK_STATUS_OK)
			return chk;
		const SparkDeviceAllocation *a = DeviceBufferHolding(requests[i].address, span, &offset);
		if (a == 0 || (a->access & SPARK_DEVICE_ACCESS_DEVICE_READ) == 0u)
			return DeviceTensorMapRefuse(owner, i, "the tensor span lies outside any live device buffer");
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceTensorMapEncode(
	const SparkDeviceTensorMapRequest *requests, uint32_t count, SparkDeviceTensorMap *maps, const char *owner)
{
	uint32_t on_device = 0u;
	if (requests == 0 || maps == 0 || count == 0u || count > SPARK_DEVICE_TENSOR_MAP_BATCH_MAX)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "tensor_map", owner, 0, "needs 1 to 4096 requests and room for their maps");
	if (((uintptr_t)maps % 64u) != 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "tensor_map", owner, 0, "the maps must be 64-byte aligned");
	for (uint32_t i = 0u; i < count; i++) {
		uint64_t span = 0u;
		const SparkStatus chk = DeviceTensorMapCheck(&requests[i], i, owner, &span);
		if (chk != SPARK_STATUS_OK)
			return chk;
	}
	DeviceLock();
	SparkStatus status = DeviceReady("tensor_map", owner);
	if (status == SPARK_STATUS_OK)
		status = DeviceTensorMapVerifyAllocations(requests, count, owner);
	if (status == SPARK_STATUS_OK && (device_properties.properties & SPARK_DEVICE_PROPERTY_TENSOR_MAPS) == 0u)
		status = SparkDeviceRecordError(
			SPARK_STATUS_UNSUPPORTED, "tensor_map", owner, 0, "this device has no tensor maps");
	if (status == SPARK_STATUS_OK) {
		on_device = SparkDeviceBackendTensorMapOnDevice();
		if (on_device == 0u)
			status = SparkDeviceBackendTensorMapEncode(requests, count, maps, owner);
	}
	DeviceUnlock();
	if (status == SPARK_STATUS_OK && on_device != 0u)
		status = DeviceTensorMapBuild(requests, count, maps, owner);
	return status;
}

#endif
