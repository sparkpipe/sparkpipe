#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

#include "sparkpipe/spark_error_site.h"
#include "runtime/device/device_backend.h"
#include "runtime/device/nvrm/nvrm_gpu.h"

#define ADDRESS_RANGES 64u
#define ADDRESS_RESERVE_FLAGS (MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE)
#if defined(__linux__)
#define ADDRESS_FIRST_FLAGS (ADDRESS_RESERVE_FLAGS | MAP_FIXED_NOREPLACE)
#else
#define ADDRESS_FIRST_FLAGS ADDRESS_RESERVE_FLAGS
#endif

#define ADDRESS_REFUSE(code, owner, text) \
	do { \
		SparkStatus address_status = SparkDeviceRecordError((code), "allocate", (owner), 0, (text)); \
		SPARK_FAIL(address_status); \
	} while (0)

#define ADDRESS_SERVER_BASE 0x100000000ull
#define ADDRESS_SERVER_BYTES 0x20000000ull
#define ADDRESS_WINDOW_BYTES 0x100000000ull
#define ADDRESS_GPU_LIMIT 0x1fffffb001000ull

static pthread_mutex_t address_lock = PTHREAD_MUTEX_INITIALIZER;
static _Thread_local uint64_t address_quarantine_tls;

static SparkNvrmRange *AddressGrowMap(SparkNvrmRange *old_ptr, uint32_t old_cap, uint32_t new_cap)
{
	void *m = mmap(0, new_cap * sizeof(*old_ptr), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (m == MAP_FAILED)
		return 0;
	if (old_ptr && old_cap) {
		memcpy(m, old_ptr, old_cap * sizeof(*old_ptr));
		munmap(old_ptr, old_cap * sizeof(*old_ptr));
	}
	return (SparkNvrmRange *)m;
}

static void AddressKeepOut(SparkNvrmGpu *gpu, uint32_t index, uint64_t base, uint64_t bytes, const char *name)
{
	SparkNvrmKeepOut *keep = &gpu->keep_outs[index];
	if (!base || !bytes)
		return;
	void *target = (void *)(uintptr_t)base;
	void *reserved = mmap(target, bytes, PROT_NONE, ADDRESS_FIRST_FLAGS, -1, 0);
	keep->base = base;
	keep->bytes = bytes;
	keep->name = name;
	keep->reserved = reserved == target;
	if (reserved != MAP_FAILED && reserved != target)
		munmap(reserved, bytes);
	if (!keep->reserved) {
		fprintf(stderr,
			"nvrm: %s [0x%" PRIx64 ", 0x%" PRIx64
			") is already mapped in this process; registrations that overlap it are refused\n",
			name, base, base + bytes);
	}
}

static SparkStatus AddressOverlapRefusal(
	const SparkNvrmRange *claim,
	const SparkNvrmRange *other,
	const char *other_name,
	const char *advice,
	const char *owner)
{
	char text[SPARK_DEVICE_ERROR_TEXT_BYTES];
	snprintf(text, sizeof(text),
		"the host range [0x%" PRIx64 ", 0x%" PRIx64 ") overlaps %s [0x%" PRIx64 ", 0x%" PRIx64 "); %s",
		claim->base, claim->base + claim->bytes, other_name,
		other->base, other->base + other->bytes, advice);
	return SparkDeviceRecordError(SPARK_STATUS_INVALID_ARGUMENT, "register", owner, 0, text);
}

static uint32_t AddressOverlaps(const SparkNvrmRange *a, const SparkNvrmRange *b)
{
	return b->bytes && a->base < b->base + b->bytes && b->base < a->base + a->bytes;
}

static SparkStatus AddressCheckClaim(const SparkNvrmGpu *gpu, const SparkNvrmRange *claim, const char *owner)
{
	SparkNvrmRange dev = {gpu->reserved_base, gpu->reserved_bytes};
	if (!claim->bytes || claim->base < 0x1000u || claim->bytes > ADDRESS_GPU_LIMIT - claim->base) {
		return SparkDeviceRecordError(
			SPARK_STATUS_INVALID_ARGUMENT, "register", owner, 0,
			"a registered range is mapped at its own address, so it must lie inside the GPU address space");
	}
	if (AddressOverlaps(claim, &dev)) {
		return AddressOverlapRefusal(
			claim, &dev, "the backend's device range",
			"host memory there is not the device's to map", owner);
	}
	for (uint32_t i = 0u; i < SPARK_NVRM_KEEP_OUTS; i++) {
		SparkNvrmRange ko = {gpu->keep_outs[i].base, gpu->keep_outs[i].bytes};
		if (AddressOverlaps(claim, &ko)) {
			return AddressOverlapRefusal(
				claim, &ko, gpu->keep_outs[i].name,
				"a registered range is mapped at its own address and cannot share GPU addresses with it",
				owner);
		}
	}
	for (uint32_t i = 0u; i < gpu->identity_count; i++) {
		if (AddressOverlaps(claim, &gpu->identity_ranges[i])) {
			return AddressOverlapRefusal(
				claim, &gpu->identity_ranges[i], "the registered range",
				"unregister it before registering memory there again", owner);
		}
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkNvrmIdentityTake(SparkNvrmGpu *gpu, uint64_t base, uint64_t bytes, const char *owner)
{
	SparkNvrmRange claim = {base, bytes};
	pthread_mutex_lock(&address_lock);
	SparkStatus status = AddressCheckClaim(gpu, &claim, owner);
	if (status == SPARK_STATUS_OK && gpu->identity_count == gpu->identity_capacity) {
		uint32_t cap = gpu->identity_capacity ? 2u * gpu->identity_capacity : ADDRESS_RANGES;
		SparkNvrmRange *grown = AddressGrowMap(gpu->identity_ranges, gpu->identity_capacity, cap);
		if (!grown) {
			status = SparkDeviceRecordError(
				SPARK_STATUS_CAPACITY_EXCEEDED, "register", owner, 0,
				"out of host memory for the registered ranges");
		} else {
			gpu->identity_ranges = grown;
			gpu->identity_capacity = cap;
		}
	}
	if (status == SPARK_STATUS_OK)
		gpu->identity_ranges[gpu->identity_count++] = claim;
	pthread_mutex_unlock(&address_lock);
	return status;
}

void SparkNvrmIdentityGive(SparkNvrmGpu *gpu, uint64_t base, uint64_t bytes)
{
	pthread_mutex_lock(&address_lock);
	for (uint32_t i = 0u; i < gpu->identity_count; i++) {
		if (gpu->identity_ranges[i].base == base && gpu->identity_ranges[i].bytes == bytes) {
			gpu->identity_ranges[i] = gpu->identity_ranges[--gpu->identity_count];
			break;
		}
	}
	pthread_mutex_unlock(&address_lock);
}

static SparkStatus AddressRoom(SparkNvrmGpu *gpu, uint32_t needed, const char *owner)
{
	if (needed <= gpu->free_capacity)
		return SPARK_STATUS_OK;
	uint32_t cap = gpu->free_capacity ? gpu->free_capacity : ADDRESS_RANGES;
	while (cap < needed)
		cap *= 2u;
	SparkNvrmRange *grown = AddressGrowMap(gpu->free_ranges, gpu->free_capacity, cap);
	if (!grown)
		ADDRESS_REFUSE(SPARK_STATUS_CAPACITY_EXCEEDED, owner, "out of host memory for the device address map");
	gpu->free_ranges = grown;
	gpu->free_capacity = cap;
	return SPARK_STATUS_OK;
}

static void AddressCloseLocked(SparkNvrmGpu *gpu)
{
	if (gpu->reserved_bytes)
		munmap((void *)(uintptr_t)gpu->reserved_base, gpu->reserved_bytes);
	for (uint32_t i = 0u; i < SPARK_NVRM_KEEP_OUTS; i++) {
		if (gpu->keep_outs[i].reserved)
			munmap((void *)(uintptr_t)gpu->keep_outs[i].base, gpu->keep_outs[i].bytes);
	}
	memset(gpu->keep_outs, 0, sizeof(gpu->keep_outs));
	if (gpu->identity_capacity)
		munmap(gpu->identity_ranges, gpu->identity_capacity * sizeof(*gpu->identity_ranges));
	if (gpu->free_capacity)
		munmap(gpu->free_ranges, gpu->free_capacity * sizeof(*gpu->free_ranges));
	gpu->identity_ranges = 0;
	gpu->free_ranges = 0;
	gpu->identity_count = gpu->identity_capacity = 0u;
	gpu->free_count = gpu->free_capacity = 0u;
	gpu->virtual_live = 0u;
	gpu->reserved_base = gpu->reserved_bytes = 0u;
}

SparkStatus SparkNvrmAddressOpen(SparkNvrmGpu *gpu, uint64_t base, uint64_t bytes, const char *owner)
{
	void *target = (void *)(uintptr_t)base;
	void *reserved = mmap(target, bytes, PROT_NONE, ADDRESS_FIRST_FLAGS, -1, 0);
	if (reserved != MAP_FAILED && reserved != target)
		munmap(reserved, bytes);
	if (reserved != target) {
		SparkStatus status = SparkDeviceRecordError(
			SPARK_STATUS_CAPACITY_EXCEEDED, "initialize", owner, errno,
			"cannot reserve the device address range in the process: another mapping holds part of it");
		SPARK_FAIL(status);
	}
	pthread_mutex_lock(&address_lock);
	gpu->reserved_base = base;
	gpu->reserved_bytes = bytes;
	SparkStatus status = AddressRoom(gpu, ADDRESS_RANGES, owner);
	if (status != SPARK_STATUS_OK) {
		AddressCloseLocked(gpu);
		pthread_mutex_unlock(&address_lock);
		SPARK_FAIL(status);
	}
	gpu->free_ranges[0] = (SparkNvrmRange){base, bytes};
	gpu->free_count = 1u;
	gpu->virtual_live = 0u;
	AddressKeepOut(gpu, 0u, ADDRESS_SERVER_BASE, ADDRESS_SERVER_BYTES, "GSP's split address range");
	AddressKeepOut(gpu, 1u, gpu->local_window, ADDRESS_WINDOW_BYTES, "the shader local-memory window");
	AddressKeepOut(gpu, 2u, gpu->shared_window, ADDRESS_WINDOW_BYTES, "the shader shared-memory window");
	pthread_mutex_unlock(&address_lock);
	return SPARK_STATUS_OK;
}

void SparkNvrmAddressClose(SparkNvrmGpu *gpu)
{
	pthread_mutex_lock(&address_lock);
	AddressCloseLocked(gpu);
	pthread_mutex_unlock(&address_lock);
}

static void AddressInsert(SparkNvrmGpu *gpu, uint32_t index, uint64_t base, uint64_t bytes)
{
	memmove(gpu->free_ranges + index + 1u, gpu->free_ranges + index,
		(gpu->free_count - index) * sizeof(*gpu->free_ranges));
	gpu->free_ranges[index] = (SparkNvrmRange){base, bytes};
	gpu->free_count++;
}

static void AddressRemove(SparkNvrmGpu *gpu, uint32_t index)
{
	memmove(gpu->free_ranges + index, gpu->free_ranges + index + 1u,
		(gpu->free_count - index - 1u) * sizeof(*gpu->free_ranges));
	gpu->free_count--;
}

static void AddressCarve(SparkNvrmGpu *gpu, uint32_t index, uint64_t start, uint64_t bytes)
{
	SparkNvrmRange *r = &gpu->free_ranges[index];
	uint64_t head = start - r->base;
	uint64_t tail = r->base + r->bytes - start - bytes;
	if (head && tail) {
		r->bytes = head;
		AddressInsert(gpu, index + 1u, start + bytes, tail);
	} else if (head) {
		r->bytes = head;
	} else if (tail) {
		*r = (SparkNvrmRange){start + bytes, tail};
	} else {
		AddressRemove(gpu, index);
	}
}

static SparkStatus AddressVirtual(
	SparkNvrmGpu *gpu, uint64_t bytes, uint64_t align, uint64_t *address, const char *owner)
{
	if (!bytes || !align || (align & (align - 1u))) {
		ADDRESS_REFUSE(SPARK_STATUS_INVALID_ARGUMENT, owner,
			"a device address range needs a size and a power-of-two alignment");
	}
	SparkStatus room = AddressRoom(gpu, gpu->free_count + gpu->virtual_live + 2u, owner);
	if (room != SPARK_STATUS_OK)
		SPARK_FAIL(room);
	for (uint32_t i = 0u; i < gpu->free_count; i++) {
		const SparkNvrmRange *r = &gpu->free_ranges[i];
		uint64_t start = (r->base + align - 1u) & ~(align - 1u);
		if (start < r->base || start - r->base > r->bytes || r->bytes - (start - r->base) < bytes)
			continue;
		AddressCarve(gpu, i, start, bytes);
		gpu->virtual_live++;
		*address = start;
		return SPARK_STATUS_OK;
	}
	ADDRESS_REFUSE(SPARK_STATUS_CAPACITY_EXCEEDED, owner, "the device address range has no free span of that size");
}

SparkStatus SparkNvrmVirtual(
	SparkNvrmGpu *gpu, uint64_t bytes, uint64_t align, uint64_t *address, const char *owner)
{
	pthread_mutex_lock(&address_lock);
	SparkStatus status = AddressVirtual(gpu, bytes, align, address, owner);
	pthread_mutex_unlock(&address_lock);
	return status;
}

static void AddressApplyRelease(SparkNvrmGpu *gpu, uint32_t index, uint64_t address, uint64_t bytes)
{
	SparkNvrmRange *b = index ? &gpu->free_ranges[index - 1u] : 0;
	SparkNvrmRange *a = index < gpu->free_count ? &gpu->free_ranges[index] : 0;
	int32_t mb = b && b->base + b->bytes == address;
	int32_t ma = a && address + bytes == a->base;
	if (!mb && !ma && AddressRoom(gpu, gpu->free_count + 1u, "free") != SPARK_STATUS_OK)
		return;
	if (gpu->virtual_live)
		gpu->virtual_live--;
	if (mb && ma) {
		b->bytes += bytes + a->bytes;
		AddressRemove(gpu, index);
	} else if (mb) {
		b->bytes += bytes;
	} else if (ma) {
		a->base = address;
		a->bytes += bytes;
	} else {
		AddressInsert(gpu, index, address, bytes);
	}
}

static void AddressRelease(SparkNvrmGpu *gpu, uint64_t address, uint64_t bytes)
{
	if (!bytes || address < gpu->reserved_base || bytes > gpu->reserved_bytes)
		return;
	if (address - gpu->reserved_base > gpu->reserved_bytes - bytes)
		return;
	if (address_quarantine_tls == address) {
		address_quarantine_tls = 0u;
		if (gpu->virtual_live)
			gpu->virtual_live--;
		return;
	}
	uint32_t i = 0u;
	while (i < gpu->free_count && gpu->free_ranges[i].base < address)
		i++;
	if ((i && gpu->free_ranges[i - 1u].base + gpu->free_ranges[i - 1u].bytes > address)
		|| (i < gpu->free_count && address + bytes > gpu->free_ranges[i].base))
		return;
	AddressApplyRelease(gpu, i, address, bytes);
}

void SparkNvrmVirtualRelease(SparkNvrmGpu *gpu, uint64_t address, uint64_t bytes)
{
	pthread_mutex_lock(&address_lock);
	AddressRelease(gpu, address, bytes);
	pthread_mutex_unlock(&address_lock);
}

SparkStatus SparkNvrmReserveCpu(SparkNvrmGpu *gpu, uint64_t address, uint64_t bytes)
{
	(void)gpu;
	if (!bytes)
		return SPARK_STATUS_OK;
	if (mmap((void *)(uintptr_t)address, bytes, PROT_NONE, ADDRESS_RESERVE_FLAGS | MAP_FIXED, -1, 0) == MAP_FAILED) {
		address_quarantine_tls = address;
		fprintf(stderr, "nvrm: failed to re-reserve cpu range [0x%" PRIx64 ", 0x%" PRIx64 "): %s\n",
			address, address + bytes, strerror(errno));
		return SPARK_STATUS_IO_ERROR;
	}
	return SPARK_STATUS_OK;
}
