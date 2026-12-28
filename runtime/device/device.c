#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "runtime/device/device_tmap.h"

#define DEVICE_PROPERTIES(APPLY) APPLY(UNIFIED_MEMORY) APPLY(SHARED_ADDRESS) APPLY(KERNEL_LIBRARIES) \
	APPLY(PARAMETER_BLOCKS) APPLY(PROGRAMS) APPLY(CLUSTERS) APPLY(TENSOR_MAPS) APPLY(HOST_MEMORY_SHARE) \
	APPLY(NO_PAGE_FALLBACK)
#define DEVICE_PROPERTY_ONE_BIT(name) && SPARK_DEVICE_PROPERTY_##name != 0u && \
	(SPARK_DEVICE_PROPERTY_##name & (SPARK_DEVICE_PROPERTY_##name - 1u)) == 0u
#define DEVICE_PROPERTY_OR(name) | SPARK_DEVICE_PROPERTY_##name
#define DEVICE_PROPERTY_SUM(name) + SPARK_DEVICE_PROPERTY_##name

_Static_assert(1 DEVICE_PROPERTIES(DEVICE_PROPERTY_ONE_BIT), "every device property is a single bit");
_Static_assert(
	(0u DEVICE_PROPERTIES(DEVICE_PROPERTY_OR)) == (0u DEVICE_PROPERTIES(DEVICE_PROPERTY_SUM)),
	"no two device properties share a bit");

SparkStatus SparkDeviceRecordError(
	SparkStatus status, const char *operation, const char *owner, int32_t backend_code, const char *text)
{
	if (status == SPARK_STATUS_OK)
		return status;
	device_error.status = status;
	device_error.backend_code = backend_code;
	DeviceCopyText(device_error.operation, sizeof(device_error.operation), operation);
	DeviceCopyText(device_error.owner, sizeof(device_error.owner), owner);
	DeviceCopyText(device_error.text, sizeof(device_error.text), text);
	if (status == SPARK_STATUS_IO_ERROR)
		__atomic_store_n(&device_faulted, 1u, __ATOMIC_SEQ_CST);
	return status;
}

const SparkDeviceError *SparkDeviceLastError(void)
{
	return &device_error;
}

uint32_t SparkDeviceFaulted(void)
{
	return __atomic_load_n(&device_faulted, __ATOMIC_SEQ_CST);
}

SparkStatus SparkDeviceInitialize(const SparkDeviceConfiguration *configuration)
{
	SparkDeviceConfiguration defaults;
	memset(&defaults, 0, sizeof(defaults));
	DeviceLock();
	if (__atomic_load_n(&device_initialized, __ATOMIC_ACQUIRE) != 0u) {
		DeviceUnlock();
		return SparkDeviceRecordError(SPARK_STATUS_DUPLICATE, "initialize", "", 0, "one device per process");
	}
	memset(&device_properties, 0, sizeof(device_properties));
	const SparkStatus status = SparkDeviceBackendInitialize(
		configuration != 0 ? configuration : &defaults, &device_properties);
	if (status == SPARK_STATUS_OK) {
		__atomic_store_n(&device_initialized, 1u, __ATOMIC_RELEASE);
		__atomic_store_n(&device_faulted, 0u, __ATOMIC_SEQ_CST);
	}
	DeviceUnlock();
	return status;
}

static inline uint32_t DeviceHasLiveObjects(void)
{
	if (device_live_allocations != 0u || device_live_events != 0u)
		return 1u;
	if (device_libraries != 0 || device_programs != 0)
		return 1u;
	if (device_queues != 0 && (device_queues != device_sync_queue || device_queues->next != 0))
		return 1u;
	return 0u;
}

SparkStatus SparkDeviceShutdown(void)
{
	if (__atomic_load_n(&device_initialized, __ATOMIC_ACQUIRE) != 0u)
		DeviceProgramOpsUnload();
	DeviceLock();
	if (__atomic_load_n(&device_initialized, __ATOMIC_ACQUIRE) == 0u) {
		DeviceUnlock();
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "shutdown", "", 0, "device is not initialized");
	}
	if (DeviceHasLiveObjects() != 0u) {
		DeviceUnlock();
		return SparkDeviceRecordError(
			SPARK_STATUS_BUSY, "shutdown", "", 0, "buffers, queues, events or kernel libraries are still live");
	}
	if (device_sync_queue != 0) {
		DeviceDestroyQueueLocked(device_sync_queue);
		device_sync_queue = 0;
	}
	const SparkStatus status = SparkDeviceBackendShutdown();
	DevicePoolsReset();
	__atomic_store_n(&device_initialized, 0u, __ATOMIC_RELEASE);
	DeviceUnlock();
	return status;
}

const SparkDeviceProperties *SparkDeviceGetProperties(void)
{
	return __atomic_load_n(&device_initialized, __ATOMIC_ACQUIRE) != 0u ? &device_properties : 0;
}
