#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "sparkpipe/spark_weightd_lazy_pack.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_weightd_device.h"
#include "sparkpipe/spark_weightd_spine.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif
#include <sys/stat.h>
#include <unistd.h>

#define LAZY_SPINE_VMM_CHUNK_BYTES (UINT64_C(256) << 20)
#define LAZY_HELD_PIECE_BYTES (UINT64_C(1) << 30)

typedef struct LazyPackInitCtx {
	int32_t fd;
	const char *socket;
	const SparkWeightdLazyAttachRequest *request;
	const SparkWeightdLazyPackOptions *options;
} LazyPackInitCtx;

SparkStatus SparkWeightdLazyPackUnmap(SparkWeightdLazyPack *pack)
{
	if (pack == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	pack->ready = 0u;
	if (pack->worker != 0) {
		SparkStatus st = SparkWeightdWorkerDestroy(pack->worker);
		if (st != SPARK_STATUS_OK)
			SPARK_RETURN(st);
		pack->worker = 0;
	}
	if (pack->map != 0) {
		SparkStatus st = SparkWeightdMapDestroy(pack->map);
		if (st != SPARK_STATUS_OK)
			SPARK_RETURN(st);
		pack->map = 0;
		if (pack->spine_allocation == 0)
			pack->spine = 0;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdLazyPackDetach(SparkWeightdLazyPack *pack, uint64_t timeout_nanoseconds)
{
	if (pack == 0 || pack->client == 0 || pack->attached.arena_generation == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus status = SparkWeightdLazyPackUnmap(pack);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	SparkWeightdDetachResult result;
	memset(&result, 0, sizeof(result));
	status = SparkWeightdClientDetach(pack->client, pack->attached.arena_generation,
		&result, timeout_nanoseconds);
	if (status == SPARK_STATUS_OK && result.status != SPARK_STATUS_OK)
		status = result.status;
	if (status != SPARK_STATUS_OK)
		SPARK_FAIL(status);
	pack->attached.arena_generation = 0u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdLazyMeshTake(SparkWeightdLazyPack *pack, void **mapping,
	uint64_t *bytes)
{
	if (pack == 0 || mapping == 0 || bytes == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*mapping = pack->attached.mesh_mapping;
	*bytes = pack->attached.mesh_mapping != 0 ? pack->attached.mesh_send_buffer_bytes : 0u;
	pack->attached.mesh_mapping = 0;
	return SPARK_STATUS_OK;
}

static void vmm_unmap_chunk(SparkWeightdLazyPack *pack, SparkDeviceAddress base,
	uint32_t index, SparkStatus *status)
{
	if (pack->spine_chunks[index] == 0u)
		return;
	SparkDeviceAddress at = base + (SparkDeviceAddress)index * pack->spine_chunk_bytes;
	if (SparkDeviceMemoryUnmap(at, pack->spine_chunk_bytes) != SPARK_STATUS_OK &&
		*status == SPARK_STATUS_OK) {
		*status = SPARK_STATUS_IO_ERROR;
	}
	if (SparkDeviceMemoryRelease(pack->spine_chunks[index]) != SPARK_STATUS_OK &&
		*status == SPARK_STATUS_OK) {
		*status = SPARK_STATUS_IO_ERROR;
	}
	pack->spine_chunks[index] = 0u;
}

static SparkStatus lazy_vmm_release(SparkWeightdLazyPack *pack)
{
	SparkStatus status = SPARK_STATUS_OK;
	const SparkDeviceAddress base = (SparkDeviceAddress)(uintptr_t)pack->spine_allocation;
	if (pack->spine_chunks != 0) {
		for (uint32_t idx = 0u; idx < pack->spine_chunk_count; idx++) {
			vmm_unmap_chunk(pack, base, idx, &status);
		}
		pack->spine_chunks = 0;
	}
	if (pack->spine_reserved_bytes != 0u && base != 0u) {
		if (SparkDeviceAddressRelease(base, pack->spine_reserved_bytes) != SPARK_STATUS_OK &&
			status == SPARK_STATUS_OK) {
			status = SPARK_STATUS_IO_ERROR;
		}
	}
	pack->spine_allocation = 0;
	pack->spine = 0;
	pack->spine_allocation_bytes = 0u;
	pack->spine_chunk_bytes = 0u;
	pack->spine_reserved_bytes = 0u;
	pack->spine_chunk_count = 0u;
	SPARK_RETURN(status);
}

static SparkStatus lazy_vmm_ensure(void *context, uint64_t offset, uint64_t bytes)
{
	SparkWeightdLazyPack *pack = (SparkWeightdLazyPack *)context;
	const SparkDeviceAddress base = (SparkDeviceAddress)(uintptr_t)pack->spine_allocation;
	if (bytes == 0u)
		return SPARK_STATUS_OK;
	uint32_t first = (uint32_t)(offset / pack->spine_chunk_bytes);
	uint32_t last = (uint32_t)((offset + bytes - 1u) / pack->spine_chunk_bytes);
	uint32_t access = SPARK_DEVICE_ACCESS_DEVICE_READ | SPARK_DEVICE_ACCESS_DEVICE_WRITE;
	for (uint32_t idx = first; idx <= last && idx < pack->spine_chunk_count; idx++) {
		if (pack->spine_chunks[idx] != 0u)
			continue;
		SparkDeviceMemoryHandle handle = 0u;
		SparkStatus st = SparkDeviceMemoryCreate(&handle, pack->spine_chunk_bytes,
			"private weight spine");
		if (st != SPARK_STATUS_OK)
			SPARK_FAIL(st);
		SparkDeviceAddress at = base + (SparkDeviceAddress)idx * pack->spine_chunk_bytes;
		st = SparkDeviceMemoryMap(at, pack->spine_chunk_bytes, handle, 0u, access);
		if (st != SPARK_STATUS_OK) {
			(void)SparkDeviceMemoryRelease(handle);
			SPARK_FAIL(st);
		}
		pack->spine_chunks[idx] = handle;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus lazy_vmm_reserve(SparkWeightdLazyPack *pack, uint64_t bytes)
{
	uint64_t granularity = 0u;
	SparkDeviceAddress base = 0u;
	if (bytes < LAZY_SPINE_VMM_CHUNK_BYTES)
		return SPARK_STATUS_UNSUPPORTED;
	SparkStatus status = SparkDeviceMemoryGranularity(
		SPARK_DEVICE_GRANULARITY_MINIMUM, &granularity);
	if (status != SPARK_STATUS_OK)
		return status;
	if (granularity == 0u || granularity > LAZY_SPINE_VMM_CHUNK_BYTES)
		return SPARK_STATUS_UNSUPPORTED;
	uint64_t chunk = ((LAZY_SPINE_VMM_CHUNK_BYTES + granularity - 1u) / granularity) * granularity;
	uint64_t count = (bytes + chunk - 1u) / chunk;
	if (count == 0u || count > pack->spine_chunk_cap || count > UINT64_MAX / chunk)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	uint64_t reserved = count * chunk;
	status = SparkDeviceAddressReserve(&base, reserved, "private weight spine");
	if (status != SPARK_STATUS_OK)
		return status;
	memset(pack->spine_chunk_pool, 0, (size_t)count * sizeof(*pack->spine_chunk_pool));
	pack->spine_chunks = pack->spine_chunk_pool;
	pack->spine_allocation = (void *)(uintptr_t)base;
	pack->spine = pack->spine_allocation;
	pack->spine_allocation_bytes = reserved;
	pack->spine_reserved_bytes = reserved;
	pack->spine_chunk_bytes = chunk;
	pack->spine_chunk_count = (uint32_t)count;
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdLazyPackDestroy(SparkWeightdLazyPack *pack)
{
	if (pack == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus status = SparkWeightdLazyPackUnmap(pack);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	if (pack->spine_chunks != 0) {
		status = lazy_vmm_release(pack);
		if (status != SPARK_STATUS_OK)
			SPARK_RETURN(status);
	} else if (pack->spine_allocation != 0) {
		if (SparkGpuFree(pack->spine_allocation) != SPARK_GPU_SUCCESS)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		pack->spine_allocation = 0;
		pack->spine = 0;
	}
	if (pack->attached.pool_fd >= 0) {
		(void)close(pack->attached.pool_fd);
		pack->attached.pool_fd = -1;
	}
	if (pack->attached.mesh_mapping != 0) {
		(void)munmap(pack->attached.mesh_mapping, pack->attached.mesh_send_buffer_bytes);
		pack->attached.mesh_mapping = 0;
	}
	if (pack->client != 0)
		SparkWeightdClientClose(pack->client);
	SparkWeightdManifestDestroy(&pack->manifest);
	size_t slab_bytes = pack->slab_bytes;
	if (slab_bytes != 0u)
		(void)munmap(pack, slab_bytes);
	return SPARK_STATUS_OK;
}

static SparkStatus load_private_vmm(SparkWeightdLazyPack *pack, int32_t fd,
	const SparkWeightdLazyAttachRequest *req, uint64_t bytes)
{
	fprintf(stderr, "WD-SPINE-PRIVATE spans=%" PRIu32 " bytes=%" PRIu64
		" vmm_chunks=%" PRIu32 " chunk_bytes=%" PRIu64 "\n",
		pack->manifest.spine_count, pack->spine_allocation_bytes,
		pack->spine_chunk_count, pack->spine_chunk_bytes);
	SparkStatus st = SparkWeightdSpineLoadEnsured(req->pack_path, fd, &pack->manifest,
		req->identity.arena_bytes, req->identity.pack_sha256,
		pack->spine, bytes, lazy_vmm_ensure, pack);
	if (st == SPARK_STATUS_OK)
		st = lazy_vmm_ensure(pack, 0u, bytes);
	return st;
}

static SparkStatus lazy_spine_load(SparkWeightdLazyPack *pack, int32_t fd,
	const SparkWeightdLazyAttachRequest *request)
{
	uint64_t bytes = pack->manifest.spine_allocation_bytes;
	const void *pool = 0;
	int32_t lock_fd = -1;
	if (bytes == 0u)
		return SPARK_STATUS_OK;
	if (bytes > (SIZE_MAX - 255u))
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	SparkStatus status = SparkWeightdMapPool(pack->map, &pool);
	if (status == SPARK_STATUS_OK) {
		pack->spine = (void *)(uintptr_t)pool;
		fprintf(stderr, "WD-SPINE-SHARED spans=%" PRIu32 " bytes=%" PRIu64 " private=0\n",
			pack->manifest.spine_count, pack->manifest.spine_bytes);
		return SPARK_STATUS_OK;
	}
	if (status != SPARK_STATUS_UNSUPPORTED)
		SPARK_RETURN(status);
	status = SparkWeightdNodeMemoryLock(SPARK_WEIGHTD_NODE_MEMORY_LOCK_PATH, &lock_fd);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	status = SparkWeightdNodeMemoryAdmit(SPARK_WEIGHTD_MEMINFO_PATH, bytes + 255u,
		"private weight spine", request->identity.model);
	if (status == SPARK_STATUS_OK) {
		SparkStatus vmm = lazy_vmm_reserve(pack, bytes);
		if (vmm == SPARK_STATUS_OK) {
			status = load_private_vmm(pack, fd, request, bytes);
			SparkWeightdNodeMemoryUnlock(lock_fd);
			SPARK_RETURN(status);
		}
		if (vmm != SPARK_STATUS_UNSUPPORTED)
			status = vmm;
	}
	if (status == SPARK_STATUS_OK &&
		SparkGpuMalloc(&pack->spine_allocation, (size_t)(bytes + 255u)) != SPARK_GPU_SUCCESS) {
		pack->spine_allocation = 0;
		status = SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	SparkWeightdNodeMemoryUnlock(lock_fd);
	if (status != SPARK_STATUS_OK)
		SPARK_FAIL(status);
	pack->spine_allocation_bytes = bytes + 255u;
	pack->spine = (void *)(((uintptr_t)pack->spine_allocation + 255u) & ~(uintptr_t)255u);
	fprintf(stderr, "WD-SPINE-PRIVATE spans=%" PRIu32 " bytes=%" PRIu64 "\n",
		pack->manifest.spine_count, pack->spine_allocation_bytes);
	return SparkWeightdSpineLoad(request->pack_path, fd, &pack->manifest,
		request->identity.arena_bytes, request->identity.pack_sha256, pack->spine, bytes);
}

static SparkStatus reload_checked(SparkWeightdLazyPack *pack, const char *path,
	uint64_t arena_bytes, SparkWeightdManifestCheck check, void *context)
{
	if (check == 0)
		return SPARK_STATUS_OK;
	SparkStatus st = check(&pack->manifest, context);
	if (st != SPARK_STATUS_OK)
		return st;
	SparkWeightdManifestDestroy(&pack->manifest);
	memset(&pack->manifest, 0, sizeof(pack->manifest));
	return SparkWeightdManifestLoad(path, arena_bytes, &pack->manifest);
}

static SparkStatus verify_pack_manifest(const SparkWeightdLazyPack *pack)
{
	if (pack->attached.loaded_from_pack == 0u)
		return SPARK_STATUS_OK;
	uint8_t digest[32];
	SparkStatus st = SparkWeightdManifestIdentity(&pack->manifest, digest);
	if (st != SPARK_STATUS_OK ||
		memcmp(digest, pack->attached.manifest_sha256, sizeof(digest)) == 0) {
		return st;
	}
	fprintf(stderr, "LAZY-MANIFEST-MISMATCH local=");
	for (uint32_t i = 0u; i < 32u; i++) {
		fprintf(stderr, "%02x", digest[i]);
	}
	fprintf(stderr, " weightd=");
	for (uint32_t i = 0u; i < 32u; i++) {
		fprintf(stderr, "%02x", pack->attached.manifest_sha256[i]);
	}
	fprintf(stderr, "\n");
	return SPARK_STATUS_HASH_MISMATCH;
}

static SparkStatus lazy_pack_init(SparkWeightdLazyPack *pack, const LazyPackInitCtx *ctx)
{
	char path[SPARK_WEIGHTD_PATH_BYTES + 8u];
	const SparkWeightdLazyAttachRequest *req = ctx->request;
	const SparkWeightdLazyPackOptions *opt = ctx->options;
	SparkStatus status = SparkWeightdClientConnect(ctx->socket, &pack->client, 0);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	(void)snprintf(path, sizeof(path), "%s.experts", req->pack_path);
	status = SparkWeightdManifestLoad(path, req->identity.arena_bytes, &pack->manifest);
	if (status == SPARK_STATUS_OK) {
		status = SparkWeightdManifestPoolPlan(&pack->manifest, req->identity.arena_bytes,
			opt->expert_pool_cap_bytes, &pack->pool);
	}
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	SparkWeightdLazyAttachRequest sized = *req;
	sized.expert_pool_bytes = pack->pool.request_bytes;
	status = pack->read_only != 0u
		? SparkWeightdClientAttachLazyShared(pack->client, &sized,
			&pack->attached, opt->timeout_nanoseconds)
		: SparkWeightdClientAttachLazy(pack->client, &sized,
			&pack->attached, opt->timeout_nanoseconds);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	if (pack->attached.chunk_bytes != SPARK_WEIGHTD_EXPERT_CHUNK_BYTES) {
		fprintf(stderr, "weightd pool refused: weightd uses %" PRIu64
			"-byte chunks, the pool was sized in %" PRIu64 "-byte chunks\n",
			pack->attached.chunk_bytes, (uint64_t)SPARK_WEIGHTD_EXPERT_CHUNK_BYTES);
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	}
	status = reload_checked(pack, path, req->identity.arena_bytes,
		opt->manifest_check, opt->manifest_check_context);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	int32_t epoch_fd = -1;
	int32_t pool_fd = pack->attached.pool_fd;
	pack->attached.pool_fd = -1;
	(void)SparkWeightdClientEpochExport(pack->client,
		pack->attached.arena_generation, &epoch_fd, opt->timeout_nanoseconds);
	status = SparkWeightdMapCreateAccess(pack->client, &pack->attached,
		epoch_fd, pool_fd, pack->read_only, &pack->map);
	if (status == SPARK_STATUS_OK)
		status = lazy_spine_load(pack, ctx->fd, req);
	if (status == SPARK_STATUS_OK)
		status = verify_pack_manifest(pack);
	if (status == SPARK_STATUS_OK)
		status = SparkWeightdWorkerCreate(&pack->worker);
	SPARK_RETURN(status);
}

static SparkStatus lazy_pack_unified(uint32_t *unified)
{
	const SparkStatus status = SparkWeightdDeviceOpen();
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	const SparkDeviceProperties *props = SparkDeviceGetProperties();
	if (props == 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	*unified = (props->properties & SPARK_DEVICE_PROPERTY_UNIFIED_MEMORY) != 0u ? 1u : 0u;
	return SPARK_STATUS_OK;
}

static SparkStatus lazy_held_copy(SparkWeightdLazyPack *pack, SparkDeviceAddress held)
{
	for (uint32_t index = 0u; index < pack->manifest.spine_count; index++) {
		const SparkWeightdSpan *span = &pack->manifest.spine[index];
		uint64_t piece = 0u;
		for (uint64_t done = 0u; done < span->bytes; done += piece) {
			uint64_t rem = span->bytes - done;
			piece = rem < LAZY_HELD_PIECE_BYTES ? rem : LAZY_HELD_PIECE_BYTES;
			const void *src = (const void *)(uintptr_t)(held + span->offset + done);
			if (SparkGpuMemcpy((uint8_t *)pack->spine + span->compact_offset + done,
					src, (size_t)piece,
					SPARK_GPU_COPY_DEVICE_TO_DEVICE) != SPARK_GPU_SUCCESS) {
				SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			}
		}
	}
	return SPARK_STATUS_OK;
}

static void held_cleanup(SparkDeviceMemoryHandle memory, SparkDeviceAddress address,
	uint64_t alloc_bytes, uint32_t mapped, SparkStatus *status)
{
	if (mapped != 0u &&
		SparkDeviceMemoryUnmap(address, alloc_bytes) != SPARK_STATUS_OK &&
		*status == SPARK_STATUS_OK) {
		*status = SPARK_STATUS_IO_ERROR;
	}
	if (address != 0u &&
		SparkDeviceAddressRelease(address, alloc_bytes) != SPARK_STATUS_OK &&
		*status == SPARK_STATUS_OK) {
		*status = SPARK_STATUS_IO_ERROR;
	}
	if (memory != 0u &&
		SparkDeviceMemoryRelease(memory) != SPARK_STATUS_OK &&
		*status == SPARK_STATUS_OK) {
		*status = SPARK_STATUS_IO_ERROR;
	}
}

static SparkStatus lazy_held_bind(SparkWeightdLazyPack *pack,
	const SparkWeightdHoldResult *held, uint64_t *copy_ns)
{
	SparkDeviceMemoryHandle memory = 0u;
	SparkDeviceAddress address = 0u;
	uint32_t mapped = 0u;
	SparkStatus status = SparkDeviceMemoryImport(&memory, held->fd, "weightd held pack");
	if (status == SPARK_STATUS_OK) {
		status = SparkDeviceAddressReserve(&address, held->allocation_bytes,
			"weightd held pack");
	}
	if (status == SPARK_STATUS_OK) {
		status = SparkDeviceMemoryMap(address, held->allocation_bytes, memory, 0u,
			SPARK_DEVICE_ACCESS_DEVICE_READ);
		mapped = status == SPARK_STATUS_OK ? 1u : 0u;
	}
	uint64_t spine_bytes = pack->manifest.spine_allocation_bytes + 255u;
	if (status == SPARK_STATUS_OK &&
		SparkGpuMalloc(&pack->spine_allocation, (size_t)spine_bytes) != SPARK_GPU_SUCCESS) {
		pack->spine_allocation = 0;
		fprintf(stderr, "weightd held pack refused: no %" PRIu64
			" bytes of device memory for the spine\n", spine_bytes);
		status = SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	if (status == SPARK_STATUS_OK) {
		pack->spine_allocation_bytes = spine_bytes;
		pack->spine = (void *)(((uintptr_t)pack->spine_allocation + 255u) & ~(uintptr_t)255u);
		*copy_ns = SparkMonotonicNs();
		status = lazy_held_copy(pack, address);
		*copy_ns = SparkMonotonicNs() - *copy_ns;
	}
	held_cleanup(memory, address, held->allocation_bytes, mapped, &status);
	SPARK_RETURN(status);
}

static SparkStatus lazy_pack_held_load(SparkWeightdLazyPack *pack, const LazyPackInitCtx *ctx)
{
	char path[SPARK_WEIGHTD_PATH_BYTES + 8u];
	const SparkWeightdLazyAttachRequest *req = ctx->request;
	const SparkWeightdLazyPackOptions *opt = ctx->options;
	if (pack->read_only != 0u) {
		fprintf(stderr, "weightd held pack refused: a read-only lazy pack shares "
			"weightd's resident arena, which a device without unified memory does not have\n");
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	SparkStatus status = SparkWeightdClientConnect(ctx->socket, &pack->client, 0);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	(void)snprintf(path, sizeof(path), "%s.experts", req->pack_path);
	status = SparkWeightdManifestLoad(path, req->identity.arena_bytes, &pack->manifest);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	if (pack->manifest.range_count != 0u) {
		fprintf(stderr, "weightd held pack refused: %s names %" PRIu32
			" expert ranges; on a device without unified memory a pack binds whole, as its spine\n",
			path, pack->manifest.range_count);
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	return reload_checked(pack, path, req->identity.arena_bytes,
		opt->manifest_check, opt->manifest_check_context);
}

static SparkStatus lazy_pack_held(SparkWeightdLazyPack *pack, const LazyPackInitCtx *ctx)
{
	SparkWeightdHoldResult held;
	const SparkWeightdLazyAttachRequest *req = ctx->request;
	const uint64_t bytes = req->identity.arena_bytes;
	uint64_t copy_ns = 0u;
	SparkStatus status = lazy_pack_held_load(pack, ctx);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	uint64_t started_ns = SparkMonotonicNs();
	status = SparkWeightdClientHold(pack->client, &req->identity, req->pack_path,
		&held, ctx->options->timeout_nanoseconds);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	uint64_t hold_ns = SparkMonotonicNs() - started_ns;
	if (held.held_bytes != bytes || held.allocation_bytes < bytes)
		status = SPARK_STATUS_SCHEMA_ERROR;
	if (status == SPARK_STATUS_OK)
		status = lazy_held_bind(pack, &held, &copy_ns);
	(void)close(held.fd);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	pack->attached.status = SPARK_STATUS_OK;
	pack->attached.arena_generation = held.generation;
	pack->attached.arena_bytes = bytes;
	pack->attached.loaded_from_pack = held.first_hold;
	pack->attached.pool_fd = -1;
	fprintf(stderr, "WD-SPINE-HELD spans=%" PRIu32 " bytes=%" PRIu64
		" first_hold=%" PRIu32 " held=%" PRIu32 " hold_s=%.3f copy_s=%.3f\n",
		pack->manifest.spine_count, pack->manifest.spine_bytes,
		held.first_hold, held.held_count, (double)hold_ns / 1e9, (double)copy_ns / 1e9);
	SPARK_RETURN(SparkWeightdWorkerCreate(&pack->worker));
}

static int32_t create_args_ok(const char *socket,
	const SparkWeightdLazyAttachRequest *request,
	const SparkWeightdLazyPackOptions *options)
{
	if (socket == 0 || socket[0] == '\0' || request == 0 || options == 0)
		return 0;
	if (options->read_only > 1u || request->pack_path[0] == 0)
		return 0;
	return memchr(request->pack_path, 0, sizeof(request->pack_path)) != 0 ? 1 : 0;
}

static SparkStatus resolve_pack_req(const SparkWeightdLazyAttachRequest *request,
	SparkWeightdLazyAttachRequest *resolved,
	const SparkWeightdLazyAttachRequest **active)
{
	*active = request;
	if (request->pack_path[0] == '/')
		return SPARK_STATUS_OK;
	char absolute[4096];
	if (realpath(request->pack_path, absolute) == 0)
		return errno == ENOENT ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_IO_ERROR;
	size_t len = strlen(absolute);
	if (len >= sizeof(resolved->pack_path))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*resolved = *request;
	memcpy(resolved->pack_path, absolute, len + 1u);
	*active = resolved;
	return SPARK_STATUS_OK;
}

static SparkStatus open_pack_checked(const char *path, uint64_t arena_bytes, int32_t *fd_out)
{
	int32_t fd = (int32_t)open(path, O_RDONLY | O_NONBLOCK);
	if (fd < 0)
		return errno == ENOENT ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_IO_ERROR;
	struct stat info;
	if (fstat(fd, &info) != 0 || S_ISREG(info.st_mode) == 0) {
		(void)close(fd);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if (info.st_size <= 0 || (uint64_t)info.st_size != arena_bytes) {
		(void)close(fd);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	*fd_out = fd;
	return SPARK_STATUS_OK;
}

static SparkWeightdLazyPack *lazy_alloc_slab(uint64_t arena_bytes)
{
	uint64_t est = (arena_bytes / LAZY_SPINE_VMM_CHUNK_BYTES) + 16u;
	uint32_t cap = est < 64u ? 64u : (est > 65536u ? 65536u : (uint32_t)est);
	size_t off = (sizeof(SparkWeightdLazyPack) + 63u) & ~(size_t)63u;
	size_t total = (off + (size_t)cap * sizeof(SparkDeviceMemoryHandle) + 4095u) & ~(size_t)4095u;
	uint8_t *raw = mmap(0, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (raw == MAP_FAILED)
		return 0;
	SparkWeightdLazyPack *pack = (SparkWeightdLazyPack *)raw;
	pack->slab_bytes = total;
	pack->spine_chunk_pool = (SparkDeviceMemoryHandle *)(raw + off);
	pack->spine_chunk_cap = cap;
	return pack;
}

SparkStatus SparkWeightdLazyPackCreate(const char *socket,
	const SparkWeightdLazyAttachRequest *request,
	const SparkWeightdLazyPackOptions *options, SparkWeightdLazyPack **out)
{
	if (out == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*out = 0;
	if (!create_args_ok(socket, request, options))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (request->expert_pool_bytes != 0u) {
		fprintf(stderr, "weightd lazy pack refused: the request names "
			"expert_pool_bytes %" PRIu64 "; the pack sizes its pool from its "
			"expert manifest and takes only an explicit cap\n",
			request->expert_pool_bytes);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	SparkWeightdLazyAttachRequest resolved;
	const SparkWeightdLazyAttachRequest *active = 0;
	SparkStatus status = resolve_pack_req(request, &resolved, &active);
	if (status != SPARK_STATUS_OK)
		return status;
	SparkWeightdIdentity identity = active->identity;
	uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
	if (SparkWeightdIdentityPrepare(&identity) != SPARK_STATUS_OK ||
		SparkSha256HexToDigest(identity.pack_sha256, digest) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	int32_t fd = -1;
	status = open_pack_checked(active->pack_path, identity.arena_bytes, &fd);
	if (status != SPARK_STATUS_OK)
		return status;
	SparkWeightdLazyPack *pack = lazy_alloc_slab(identity.arena_bytes);
	if (pack == 0) {
		(void)close(fd);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	pack->attached.pool_fd = -1;
	pack->read_only = options->read_only;
	memcpy(pack->pack_sha256, digest, sizeof(pack->pack_sha256));
	uint32_t unified = 1u;
	status = lazy_pack_unified(&unified);
	if (status == SPARK_STATUS_OK) {
		LazyPackInitCtx ctx = { fd, socket, active, options };
		status = unified != 0u ? lazy_pack_init(pack, &ctx) : lazy_pack_held(pack, &ctx);
	}
	if (close(fd) != 0 && status == SPARK_STATUS_OK)
		status = SPARK_STATUS_IO_ERROR;
	if (status != SPARK_STATUS_OK) {
		(void)SparkWeightdLazyPackDestroy(pack);
		*out = 0;
		SPARK_RETURN(status);
	}
	pack->ready = 1u;
	*out = pack;
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdLazyPackSlice(const SparkWeightdLazyPack *pack,
	uint64_t offset, uint64_t bytes, const void **pointer)
{
	if (pointer == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*pointer = 0;
	if (pack == 0 || pack->ready == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	uint64_t compact = 0u;
	SparkStatus status = SparkWeightdManifestSpineSlice(&pack->manifest,
		offset, bytes, &compact);
	if (status == SPARK_STATUS_OK) {
		*pointer = (uint8_t *)pack->spine +
			(pack->spine_allocation != 0 ? compact : offset);
	}
	SPARK_RETURN(status);
}

SparkStatus SparkWeightdLazyMutSlice(SparkWeightdLazyPack *pack,
	uint64_t offset, uint64_t bytes, void **pointer)
{
	if (pointer == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*pointer = 0;
	if (pack == 0 || pack->ready == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (pack->spine_allocation == 0)
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	const void *slice = 0;
	SparkStatus status = SparkWeightdLazyPackSlice(pack, offset, bytes, &slice);
	if (status == SPARK_STATUS_OK)
		*pointer = (void *)slice;
	SPARK_RETURN(status);
}
