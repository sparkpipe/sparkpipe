#ifndef SPARKPIPE_DEVICE_ALLOC_H
#define SPARKPIPE_DEVICE_ALLOC_H

#include <stdio.h>
#include "runtime/device/device_state.h"

static inline uint32_t DeviceSpaceAccess(SparkDeviceSpace space)
{
	if (space == SPARK_DEVICE_SPACE_DEVICE_PRIVATE)
		return SPARK_DEVICE_ACCESS_DEVICE_READ | SPARK_DEVICE_ACCESS_DEVICE_WRITE;
	if (space == SPARK_DEVICE_SPACE_HOST_PAGEABLE)
		return SPARK_DEVICE_ACCESS_HOST_READ | SPARK_DEVICE_ACCESS_HOST_WRITE;
	if (space == SPARK_DEVICE_SPACE_FILE_BACKED)
		return SPARK_DEVICE_ACCESS_HOST_READ | SPARK_DEVICE_ACCESS_DEVICE_READ;
	return SPARK_DEVICE_ACCESS_HOST_READ | SPARK_DEVICE_ACCESS_HOST_WRITE |
		SPARK_DEVICE_ACCESS_DEVICE_READ | SPARK_DEVICE_ACCESS_DEVICE_WRITE;
}

static inline SparkStatus DeviceAdmit(
	SparkDeviceBuffer *buffer, SparkDeviceAllocation *allocation, const char *operation)
{
	uint32_t slot = 0u;
	SparkStatus status = DeviceInsert(allocation, &slot);
	if (status != SPARK_STATUS_OK) {
		status = SparkDeviceRecordError(status, operation, allocation->owner, 0, "allocation table is full");
		SparkDeviceBackendRelease(allocation);
		DevicePoolPutAlloc(allocation);
		return status;
	}
	allocation->view.host = allocation->host;
	allocation->view.device = allocation->device;
	allocation->view.bytes = allocation->bytes;
	allocation->view.space = allocation->space;
	allocation->view.access = allocation->access;
	allocation->view.handle = DeviceHandle(slot);
	*buffer = allocation->view;
	return SPARK_STATUS_OK;
}

static inline SparkDeviceAllocation *DeviceInitAllocation(
	SparkDeviceSpace space, uint64_t bytes, uint32_t access, const char *owner)
{
	SparkDeviceAllocation *a = DevicePoolTakeAlloc();
	if (a == 0)
		return 0;
	a->space = space;
	a->bytes = bytes;
	a->access = access;
	DeviceCopyText(a->owner, sizeof(a->owner), owner);
	return a;
}

SparkStatus SparkDeviceAllocate(
	SparkDeviceBuffer *buffer, SparkDeviceSpace space, uint64_t bytes, const char *owner)
{
	if (buffer == 0 || bytes == 0u ||
		space < SPARK_DEVICE_SPACE_DEVICE_PRIVATE || space > SPARK_DEVICE_SPACE_HOST_PAGEABLE)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT,
			"allocate",
			owner,
			0,
			"needs a buffer, a size and a space other than file-backed");
	memset(buffer, 0, sizeof(*buffer));
	DeviceLock();
	SparkStatus status = DeviceReady("allocate", owner);
	if (status == SPARK_STATUS_OK && bytes > device_properties.max_buffer_bytes)
		status = SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "allocate", owner, 0, "larger than the device's largest buffer");
	if (status == SPARK_STATUS_OK) {
		SparkDeviceAllocation *a = DeviceInitAllocation(space, bytes, DeviceSpaceAccess(space), owner);
		if (a == 0)
			status = SparkDeviceRecordError(
				SPARK_STATUS_CAPACITY_EXCEEDED, "allocate", owner, 0, "out of host memory for the allocation record");
		else {
			status = SparkDeviceBackendAllocate(a);
			if (status != SPARK_STATUS_OK)
				DevicePoolPutAlloc(a);
			else
				status = DeviceAdmit(buffer, a, "allocate");
		}
	}
	DeviceUnlock();
	return status;
}

static inline uint32_t DeviceOverlaps(SparkDeviceAddress device, uint64_t bytes)
{
	uint64_t end = 0u;
	if (__builtin_add_overflow(device, bytes, &end))
		return 1u;
	const uint32_t pos = DeviceIndexFind(device);
	if (pos != 0u) {
		const SparkDeviceAllocation *before = device_slots[device_index[pos - 1u]].allocation;
		uint64_t before_end = 0u;
		if (before != 0 &&
			(__builtin_add_overflow(before->device, before->bytes, &before_end) || before_end > device))
			return 1u;
	}
	if (pos < device_index_count) {
		const SparkDeviceAllocation *after = device_slots[device_index[pos]].allocation;
		if (after != 0 && after->device < end)
			return 1u;
	}
	return 0u;
}

SparkStatus SparkDeviceRegister(
	SparkDeviceBuffer *buffer, void *host, uint64_t bytes, uint32_t access, const char *owner)
{
	const uint32_t dev_mask = SPARK_DEVICE_ACCESS_DEVICE_READ | SPARK_DEVICE_ACCESS_DEVICE_WRITE;
	uintptr_t host_end = 0u;
	if (buffer == 0 || host == 0 || bytes == 0u || (access & dev_mask) == 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "register", owner, 0, "needs host memory, a size and device access");
	if (__builtin_add_overflow((uintptr_t)host, (uintptr_t)bytes, &host_end))
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "register", owner, 0, "host range wraps the address space");
	memset(buffer, 0, sizeof(*buffer));
	DeviceLock();
	SparkStatus status = DeviceReady("register", owner);
	if (status == SPARK_STATUS_OK) {
		const uint32_t full = access | SPARK_DEVICE_ACCESS_HOST_READ | SPARK_DEVICE_ACCESS_HOST_WRITE;
		SparkDeviceAllocation *a = DeviceInitAllocation(SPARK_DEVICE_SPACE_HOST_PINNED, bytes, full, owner);
		if (a == 0)
			status = SparkDeviceRecordError(
				SPARK_STATUS_CAPACITY_EXCEEDED, "register", owner, 0, "out of host memory for the allocation record");
		else {
			a->registered = 1u;
			status = SparkDeviceBackendRegister(a, host);
			if (status != SPARK_STATUS_OK)
				DevicePoolPutAlloc(a);
			else
				status = DeviceAdmit(buffer, a, "register");
		}
	}
	DeviceUnlock();
	return status;
}

static inline uint32_t DeviceAdoptSpecValid(const SparkDeviceAdoptSpec *spec, uint32_t access)
{
	uint64_t dev_end = 0u;
	uintptr_t host_end = 0u;
	if (spec->bytes == 0u)
		return 0u;
	if (spec->space < SPARK_DEVICE_SPACE_DEVICE_PRIVATE || spec->space > SPARK_DEVICE_SPACE_HOST_PINNED)
		return 0u;
	if ((access & SPARK_DEVICE_ACCESS_DEVICE_READ) != 0u && spec->device == 0u)
		return 0u;
	if ((access & SPARK_DEVICE_ACCESS_HOST_READ) != 0u && spec->host == 0)
		return 0u;
	if (spec->device != 0u && __builtin_add_overflow(spec->device, spec->bytes, &dev_end))
		return 0u;
	if (spec->host != 0 && __builtin_add_overflow((uintptr_t)spec->host, (uintptr_t)spec->bytes, &host_end))
		return 0u;
	return 1u;
}

SparkStatus SparkDeviceAdoptRange(SparkDeviceBuffer *buffer, SparkDeviceAdoptSpec spec)
{
	const uint32_t access = DeviceSpaceAccess(spec.space);
	if (buffer == 0 || DeviceAdoptSpecValid(&spec, access) == 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT,
			"adopt",
			spec.owner,
			0,
			"needs a size, a device, coherent or pinned space, and the addresses that space reaches");
	memset(buffer, 0, sizeof(*buffer));
	DeviceLock();
	SparkStatus status = DeviceReady("adopt", spec.owner);
	if (status == SPARK_STATUS_OK && spec.device != 0u && DeviceOverlaps(spec.device, spec.bytes) != 0u)
		status = SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "adopt", spec.owner, 0, "the range overlaps a buffer the device already holds");
	if (status == SPARK_STATUS_OK) {
		SparkDeviceAllocation *a = DeviceInitAllocation(spec.space, spec.bytes, access, spec.owner);
		if (a == 0)
			status = SparkDeviceRecordError(
				SPARK_STATUS_CAPACITY_EXCEEDED, "adopt", spec.owner, 0, "out of host memory for the allocation record");
		else {
			a->device = spec.device;
			a->host = spec.host;
			a->registered = 2u;
			status = SparkDeviceBackendAdopt(a);
			if (status != SPARK_STATUS_OK)
				DevicePoolPutAlloc(a);
			else
				status = DeviceAdmit(buffer, a, "adopt");
		}
	}
	DeviceUnlock();
	return status;
}

SparkStatus SparkDeviceMapRange(SparkDeviceBuffer *buffer, SparkDeviceFileMapSpec spec)
{
	uint64_t end = 0u;
	if (buffer == 0 || spec.fd < 0 || spec.bytes == 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "map_file", spec.owner, 0, "needs an open file and a size");
	if (spec.offset > (uint64_t)INT64_MAX || __builtin_add_overflow(spec.offset, spec.bytes, &end))
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "map_file", spec.owner, 0, "needs an open file and a size");
	memset(buffer, 0, sizeof(*buffer));
	DeviceLock();
	SparkStatus status = DeviceReady("map_file", spec.owner);
	if (status == SPARK_STATUS_OK) {
		const uint32_t access = DeviceSpaceAccess(SPARK_DEVICE_SPACE_FILE_BACKED);
		SparkDeviceAllocation *a = DeviceInitAllocation(SPARK_DEVICE_SPACE_FILE_BACKED, spec.bytes, access, spec.owner);
		if (a == 0)
			status = SparkDeviceRecordError(
				SPARK_STATUS_CAPACITY_EXCEEDED, "map_file", spec.owner, 0, "out of host memory for the allocation record");
		else {
			a->segment_stride = spec.segment_stride;
			status = SparkDeviceBackendMapFile(a, spec.fd, spec.offset);
			if (status != SPARK_STATUS_OK)
				DevicePoolPutAlloc(a);
			else
				status = DeviceAdmit(buffer, a, "map_file");
		}
	}
	DeviceUnlock();
	return status;
}

SparkStatus SparkDeviceMapFile(
	SparkDeviceBuffer *buffer, int32_t fd, uint64_t offset, uint64_t bytes, const char *owner)
{
	return SparkDeviceMapRange(buffer, SparkDeviceMakeFileMapSpec(fd, offset, bytes, 0u, owner));
}

SparkStatus SparkDeviceFree(SparkDeviceBuffer *buffer)
{
	DeviceLock();
	SparkStatus status = DeviceReady("free", 0);
	SparkDeviceAllocation *a = status == SPARK_STATUS_OK ? DeviceAllocationOf(buffer) : 0;
	if (status == SPARK_STATUS_OK && a == 0)
		status = SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "free", 0, 0, "not a live buffer");
	if (status == SPARK_STATUS_OK && DeviceAllocationBusy(a) != 0u)
		status = SparkDeviceRecordError(
			SPARK_STATUS_BUSY, "free", a->owner, 0, "a queued operation still uses the buffer");
	if (status == SPARK_STATUS_OK && a->programs != 0u)
		status = SparkDeviceRecordError(
			SPARK_STATUS_BUSY, "free", a->owner, 0, "a program uses the buffer; destroy the program first");
	if (status == SPARK_STATUS_OK) {
		const uint32_t slot = (uint32_t)((buffer->handle & 0xffffffffu) - 1u);
		DeviceRemove(a, slot);
		SparkDeviceBackendRelease(a);
		DevicePoolPutAlloc(a);
		memset(buffer, 0, sizeof(*buffer));
	}
	DeviceUnlock();
	return status;
}

static inline SparkStatus DeviceRange(
	const char *operation, SparkDeviceRange range, uint64_t bytes, SparkDeviceAllocation **out)
{
	SparkDeviceAllocation *a = DeviceAllocationOf(range.buffer);
	if (a == 0)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, operation, 0, 0, "range does not name a live buffer");
	if (bytes == 0u || range.offset > a->bytes || bytes > a->bytes - range.offset)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, operation, a->owner, 0, "range runs past the end of its buffer");
	*out = a;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceResolve(SparkDeviceAddress address, uint64_t bytes, SparkDeviceRange *range)
{
	uint64_t end = 0u;
	if (range == 0 || address == 0u || bytes == 0u || __builtin_add_overflow(address, bytes, &end))
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "resolve", 0, 0, "needs an address, a size and a range");
	DeviceReadLock();
	const uint32_t live = __atomic_load_n(&device_initialized, __ATOMIC_ACQUIRE);
	const uint32_t pos = live != 0u ? DeviceIndexFind(address) : 0u;
	SparkStatus status = SPARK_STATUS_OK;
	if (pos == 0u)
		status = SparkDeviceRecordError(SPARK_STATUS_NOT_FOUND, "resolve", 0, 0, "no buffer holds the address");
	else {
		SparkDeviceAllocation *a = device_slots[device_index[pos - 1u]].allocation;
		if (address - a->device >= a->bytes)
			status = SparkDeviceRecordError(SPARK_STATUS_NOT_FOUND, "resolve", 0, 0, "no buffer holds the address");
		else if (bytes > a->bytes - (address - a->device))
			status = SparkDeviceRecordError(
				SPARK_STATUS_INVALID_ARGUMENT, "resolve", a->owner, 0, "range runs past the end of its buffer");
		else {
			range->buffer = &a->view;
			range->offset = address - a->device;
		}
	}
	DeviceReadUnlock();
	return status;
}

SparkStatus SparkDeviceAddressOf(SparkDeviceRange range, uint64_t bytes, SparkDeviceAddress *address)
{
	SparkDeviceAllocation *a = 0;
	if (address == 0)
		return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "address_of", 0, 0, "needs an output");
	DeviceReadLock();
	SparkStatus status = DeviceRange("address_of", range, bytes, &a);
	if (status == SPARK_STATUS_OK && a->device == 0u)
		status = SparkDeviceRecordError(
			SPARK_STATUS_UNSUPPORTED, "address_of", a->owner, 0, "buffer is not device visible");
	if (status == SPARK_STATUS_OK)
		*address = a->device + range.offset;
	DeviceReadUnlock();
	return status;
}

SparkStatus SparkDeviceHostOf(SparkDeviceRange range, uint64_t bytes, void **host)
{
	SparkDeviceAllocation *a = 0;
	if (host == 0)
		return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "host_of", 0, 0, "needs an output");
	DeviceReadLock();
	SparkStatus status = DeviceRange("host_of", range, bytes, &a);
	if (status == SPARK_STATUS_OK && a->host == 0)
		status = SparkDeviceRecordError(
			SPARK_STATUS_UNSUPPORTED, "host_of", a->owner, 0, "buffer is not host visible");
	if (status == SPARK_STATUS_OK)
		*host = (uint8_t *)a->host + range.offset;
	DeviceReadUnlock();
	return status;
}

uint32_t SparkDeviceSegmented(SparkDeviceRange range)
{
	DeviceReadLock();
	const SparkDeviceAllocation *a = DeviceAllocationOf(range.buffer);
	const uint32_t seg = a != 0 && a->segment_stride != 0u ? 1u : 0u;
	DeviceReadUnlock();
	return seg;
}

SparkStatus SparkDeviceThreadInstance(SparkDeviceInstance *instance)
{
	if (instance == 0)
		return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "thread_instance", "", 0, "needs an output");
	*instance = 0u;
	const SparkStatus status = DeviceSharedReady("thread_instance", "");
	return status != SPARK_STATUS_OK ? status : SparkDeviceBackendThreadInstance(instance);
}

SparkStatus SparkDeviceThreadBind(SparkDeviceInstance instance)
{
	if (instance == 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT,
			"thread_bind",
			"",
			0,
			"needs an instance that SparkDeviceThreadInstance returned");
	const SparkStatus status = DeviceSharedReady("thread_bind", "");
	return status != SPARK_STATUS_OK ? status : SparkDeviceBackendThreadBind(instance);
}

SparkStatus SparkDeviceMemoryGranularity(uint32_t granularity, uint64_t *bytes)
{
	if (bytes != 0)
		*bytes = 0u;
	const uint32_t ok_gran =
		granularity == SPARK_DEVICE_GRANULARITY_MINIMUM || granularity == SPARK_DEVICE_GRANULARITY_RECOMMENDED;
	if (bytes == 0 || ok_gran == 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT,
			"memory_granularity",
			"",
			0,
			"needs an output and the minimum or recommended granularity");
	SparkStatus status = DeviceSharedReady("memory_granularity", "");
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceBackendMemoryGranularity(granularity, bytes);
	if (status == SPARK_STATUS_OK && (*bytes == 0u || (*bytes & (*bytes - 1u)) != 0u))
		status = SparkDeviceRecordError(
			SPARK_STATUS_IO_ERROR,
			"memory_granularity",
			"",
			0,
			"the backend reported a granularity that is not a power of two");
	return status;
}

static inline SparkStatus DeviceHostShareRefused(const char *operation, const char *owner)
{
	char text[SPARK_DEVICE_ERROR_TEXT_BYTES];
	snprintf(text, sizeof(text), "the %s backend has no exportable host memory", device_properties.backend);
	return SparkDeviceRecordError(SPARK_STATUS_UNSUPPORTED, operation, owner, 0, text);
}

SparkStatus SparkDeviceMemoryCreateHost(SparkDeviceMemoryHandle *memory, uint64_t bytes, const char *owner)
{
	if (memory != 0)
		*memory = 0u;
	if (memory == 0 || bytes == 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "memory_create_host", owner, 0, "needs an output and a size");
	SparkStatus status = DeviceSharedReady("memory_create_host", owner);
	if (status == SPARK_STATUS_OK && (device_properties.properties & SPARK_DEVICE_PROPERTY_HOST_MEMORY_SHARE) == 0u)
		status = DeviceHostShareRefused("memory_create_host", owner);
	return status != SPARK_STATUS_OK ? status : SparkDeviceBackendMemoryCreateHost(memory, bytes, owner);
}

static inline SparkStatus DeviceCheckSizedOut(
	uint64_t *out, uint64_t bytes, const char *operation, const char *owner)
{
	if (out != 0)
		*out = 0u;
	if (out == 0 || bytes == 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, operation, owner, 0, "needs an output and a size");
	return DeviceSharedReady(operation, owner);
}

static inline SparkStatus DeviceCheckAddrRange(
	SparkDeviceAddress address, uint64_t bytes, const char *operation, const char *reason)
{
	if (address == 0u || bytes == 0u)
		return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, operation, "", 0, reason);
	return DeviceSharedReady(operation, "");
}

SparkStatus SparkDeviceMemoryCreate(SparkDeviceMemoryHandle *memory, uint64_t bytes, const char *owner)
{
	const SparkStatus status = DeviceCheckSizedOut(memory, bytes, "memory_create", owner);
	return status != SPARK_STATUS_OK ? status : SparkDeviceBackendMemoryCreate(memory, bytes, owner);
}

SparkStatus SparkDeviceMemoryRelease(SparkDeviceMemoryHandle memory)
{
	if (memory == 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "memory_release", "", 0, "needs a memory handle");
	const SparkStatus status = DeviceSharedReady("memory_release", "");
	return status != SPARK_STATUS_OK ? status : SparkDeviceBackendMemoryRelease(memory);
}

SparkStatus SparkDeviceMemoryExport(SparkDeviceMemoryHandle memory, int32_t *fd)
{
	if (fd != 0)
		*fd = -1;
	if (memory == 0u || fd == 0)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "memory_export", "", 0, "needs a memory handle and an output");
	const SparkStatus status = DeviceSharedReady("memory_export", "");
	return status != SPARK_STATUS_OK ? status : SparkDeviceBackendMemoryExport(memory, fd);
}

SparkStatus SparkDeviceMemoryImport(SparkDeviceMemoryHandle *memory, int32_t fd, const char *owner)
{
	if (memory != 0)
		*memory = 0u;
	if (memory == 0 || fd < 0)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "memory_import", owner, 0, "needs an output and an exported file descriptor");
	const SparkStatus status = DeviceSharedReady("memory_import", owner);
	return status != SPARK_STATUS_OK ? status : SparkDeviceBackendMemoryImport(memory, fd, owner);
}

SparkStatus SparkDeviceAddressReserve(SparkDeviceAddress *address, uint64_t bytes, const char *owner)
{
	const SparkStatus status = DeviceCheckSizedOut(address, bytes, "address_reserve", owner);
	return status != SPARK_STATUS_OK ? status : SparkDeviceBackendAddressReserve(address, bytes, owner);
}

SparkStatus SparkDeviceAddressRelease(SparkDeviceAddress address, uint64_t bytes)
{
	const SparkStatus status = DeviceCheckAddrRange(address, bytes, "address_release", "needs a reserved range");
	return status != SPARK_STATUS_OK ? status : SparkDeviceBackendAddressRelease(address, bytes);
}

static inline uint32_t DeviceMapAccessValid(uint32_t access)
{
	const uint32_t dev_acc = SPARK_DEVICE_ACCESS_DEVICE_READ | SPARK_DEVICE_ACCESS_DEVICE_WRITE;
	const uint32_t host_acc = SPARK_DEVICE_ACCESS_HOST_READ | SPARK_DEVICE_ACCESS_HOST_WRITE;
	if ((access & ~(dev_acc | host_acc)) != 0u)
		return 0u;
	if ((access & (SPARK_DEVICE_ACCESS_DEVICE_READ | SPARK_DEVICE_ACCESS_HOST_READ)) == 0u)
		return 0u;
	if ((access & SPARK_DEVICE_ACCESS_DEVICE_WRITE) != 0u && (access & SPARK_DEVICE_ACCESS_DEVICE_READ) == 0u)
		return 0u;
	return 1u;
}

SparkStatus SparkDeviceMemoryMap(
	SparkDeviceAddress address, uint64_t bytes, SparkDeviceMemoryHandle memory, uint64_t offset, uint32_t access)
{
	const uint32_t host_acc = SPARK_DEVICE_ACCESS_HOST_READ | SPARK_DEVICE_ACCESS_HOST_WRITE;
	uint64_t end = 0u;
	uint64_t off_end = 0u;
	if ((access & SPARK_DEVICE_ACCESS_HOST_WRITE) != 0u && (access & SPARK_DEVICE_ACCESS_HOST_READ) == 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "memory_map", "", 0, "host write access needs host read access");
	if (address == 0u || bytes == 0u || memory == 0u || DeviceMapAccessValid(access) == 0u)
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT,
			"memory_map",
			"",
			0,
			"needs a reserved range, a memory handle and device read or read-write access");
	if (__builtin_add_overflow(address, bytes, &end) || __builtin_add_overflow(offset, bytes, &off_end))
		return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "memory_map", "", 0, "mapped range wraps 64 bits");
	SparkStatus status = DeviceSharedReady("memory_map", "");
	if (status == SPARK_STATUS_OK && (access & host_acc) != 0u) {
		if ((device_properties.properties & SPARK_DEVICE_PROPERTY_HOST_MEMORY_SHARE) == 0u)
			status = SparkDeviceRecordError(
				SPARK_STATUS_INVALID_ARGUMENT, "memory_map", "", 0, "host access maps only host memory");
	}
	return status != SPARK_STATUS_OK ? status : SparkDeviceBackendMemoryMap(address, bytes, memory, offset, access);
}

SparkStatus SparkDeviceMemoryUnmap(SparkDeviceAddress address, uint64_t bytes)
{
	const SparkStatus status = DeviceCheckAddrRange(address, bytes, "memory_unmap", "needs a mapped range");
	return status != SPARK_STATUS_OK ? status : SparkDeviceBackendMemoryUnmap(address, bytes);
}

#endif
