#include <fcntl.h>
#include <stdatomic.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "sparkpipe/spark_device.h"

static _Atomic int failures;

#define CHECK(condition, what) do { if ( !(condition) ) { const SparkDeviceError *error = SparkDeviceLastError(); \
	printf("FAIL %s:%d %s (last error %s: %s)\n", __FILE__, __LINE__, what, error->operation, error->text); failures++; } } while ( 0 )

typedef struct Shared
{
	SparkDeviceAddress address;
	uint64_t bytes;
	SparkDeviceBuffer buffer;
	uint32_t mapped;
	uint32_t adopted;
} Shared;

static uint8_t Pattern(uint64_t seed, uint64_t index)
{
	return((uint8_t)((index * 131u + seed * 7919u) ^ (index >> 11)));
}

static int Reserve(Shared *shared, uint64_t bytes, const char *owner)
{
	memset(shared,0,sizeof(*shared));
	shared->bytes = bytes;
	return(SparkDeviceAddressReserve(&shared->address,bytes,owner) == SPARK_STATUS_OK && shared->address != 0u);
}

static int Adopt(Shared *shared, const char *owner)
{
	shared->adopted = SparkDeviceAdopt(&shared->buffer,shared->address,0,shared->bytes,SPARK_DEVICE_SPACE_DEVICE_PRIVATE,owner) == SPARK_STATUS_OK;
	return((int)shared->adopted);
}

static int Map(Shared *shared, SparkDeviceMemoryHandle memory, uint64_t bytes, uint32_t access, const char *owner)
{
	if ( Reserve(shared,bytes,owner) == 0 )
		return(0);
	shared->mapped = SparkDeviceMemoryMap(shared->address,bytes,memory,0u,access) == SPARK_STATUS_OK;
	return(shared->mapped != 0u && Adopt(shared,owner));
}

static int Unmap(Shared *shared)
{
	int done = 1;
	if ( shared->adopted != 0u )
		done = SparkDeviceFree(&shared->buffer) == SPARK_STATUS_OK && done;
	if ( shared->mapped != 0u )
		done = SparkDeviceMemoryUnmap(shared->address,shared->bytes) == SPARK_STATUS_OK && done;
	if ( shared->address != 0u )
		done = SparkDeviceAddressRelease(shared->address,shared->bytes) == SPARK_STATUS_OK && done;
	memset(shared,0,sizeof(*shared));
	return(done);
}

static int Fill(const Shared *shared, uint64_t seed)
{
	SparkDeviceBuffer host;
	SparkDeviceRange to, from;
	uint64_t index;
	int done;
	if ( SparkDeviceAllocate(&host,SPARK_DEVICE_SPACE_HOST_PAGEABLE,shared->bytes,"shared fill") != SPARK_STATUS_OK )
		return(0);
	for (index=0u; index<shared->bytes; index++)
		((uint8_t *)host.host)[index] = Pattern(seed,index);
	to.buffer = &shared->buffer;
	to.offset = 0u;
	from.buffer = &host;
	from.offset = 0u;
	done = SparkDeviceCopySync(to,from,shared->bytes) == SPARK_STATUS_OK;
	return(SparkDeviceFree(&host) == SPARK_STATUS_OK && done);
}

static int Matches(const Shared *shared, uint64_t seed)
{
	SparkDeviceBuffer host;
	SparkDeviceRange to, from;
	uint64_t index;
	int same;
	if ( SparkDeviceAllocate(&host,SPARK_DEVICE_SPACE_HOST_PAGEABLE,shared->bytes,"shared read") != SPARK_STATUS_OK )
		return(0);
	to.buffer = &host;
	to.offset = 0u;
	from.buffer = &shared->buffer;
	from.offset = 0u;
	same = SparkDeviceCopySync(to,from,shared->bytes) == SPARK_STATUS_OK;
	for (index=0u; same != 0 && index<shared->bytes; index++)
		same = ((const uint8_t *)host.host)[index] == Pattern(seed,index);
	return(SparkDeviceFree(&host) == SPARK_STATUS_OK && same);
}

static int Child(int fd, uint64_t bytes)
{
	SparkDeviceMemoryHandle memory = 0u;
	Shared shared;
	CHECK(SparkDeviceInitialize(0) == SPARK_STATUS_OK,"the importing process initializes its device");
	CHECK(SparkDeviceMemoryImport(&memory,fd,"importer") == SPARK_STATUS_OK && memory != 0u,"the importing process imports the exported memory");
	CHECK(close(fd) == 0,"the importer closes the descriptor once it holds the memory");
	CHECK(Map(&shared,memory,bytes,SPARK_DEVICE_ACCESS_DEVICE_READ,"importer read") && Matches(&shared,1u),
		"a read-only mapping in another process sees every byte the exporter copied in");
	CHECK(Unmap(&shared),"the importer unmaps the read-only mapping");
	CHECK(Map(&shared,memory,bytes,SPARK_DEVICE_ACCESS_DEVICE_READ | SPARK_DEVICE_ACCESS_DEVICE_WRITE,"importer write") && Fill(&shared,2u),
		"a read-write mapping in another process takes a copy-engine fill");
	CHECK(Unmap(&shared) && SparkDeviceMemoryRelease(memory) == SPARK_STATUS_OK,"the importer unmaps and releases its handle");
	CHECK(SparkDeviceShutdown() == SPARK_STATUS_OK,"the importer shuts its device down");
	return(failures == 0 ? 0 : 1);
}

static int RunChild(const char *self, int fd, uint64_t bytes)
{
	char descriptor[16], size[24];
	int status = 0;
	pid_t child;
	snprintf(descriptor,sizeof(descriptor),"%d",fd);
	snprintf(size,sizeof(size),"%llu",(unsigned long long)bytes);
	child = fork();
	if ( child == 0 )
	{
		execl(self,self,"--import",descriptor,size,(char *)0);
		_exit(127);
	}
	return(child > 0 && waitpid(child,&status,0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void TestRefusalsBeforeInitialize(void)
{
	SparkDeviceMemoryHandle memory = 7u;
	CHECK(SparkDeviceMemoryCreate(&memory,4096u,"early") == SPARK_STATUS_INVALID_ARGUMENT && memory == 0u,
		"shared memory needs an initialized device, and a refusal clears the output");
}

static void TestArgumentRefusals(uint64_t granularity)
{
	SparkDeviceMemoryHandle memory = 0u;
	SparkDeviceAddress address = 0u;
	uint64_t bytes = 0u;
	int fd = 3;
	CHECK(SparkDeviceMemoryGranularity(2u,&bytes) == SPARK_STATUS_INVALID_ARGUMENT,"only the minimum and recommended granularities exist");
	CHECK(SparkDeviceMemoryCreate(&memory,0u,"zero") == SPARK_STATUS_INVALID_ARGUMENT,"memory needs a size");
	CHECK(SparkDeviceMemoryRelease(0u) == SPARK_STATUS_INVALID_ARGUMENT,"release needs a handle");
	CHECK(SparkDeviceMemoryExport(0u,&fd) == SPARK_STATUS_INVALID_ARGUMENT && fd == -1,"export needs a handle and clears the output");
	CHECK(SparkDeviceMemoryImport(&memory,-1,"no fd") == SPARK_STATUS_INVALID_ARGUMENT,"import needs a descriptor");
	CHECK(SparkDeviceAddressReserve(&address,0u,"zero") == SPARK_STATUS_INVALID_ARGUMENT,"a reservation needs a size");
	CHECK(SparkDeviceMemoryMap(4096u,granularity,9u,0u,0u) == SPARK_STATUS_INVALID_ARGUMENT,"a mapping needs device read access");
	CHECK(SparkDeviceMemoryMap(4096u,granularity,9u,0u,SPARK_DEVICE_ACCESS_DEVICE_READ | SPARK_DEVICE_ACCESS_HOST_READ) == SPARK_STATUS_INVALID_ARGUMENT,
		"a mapping takes device access only; shared memory has no host view");
	CHECK(SparkDeviceMemoryUnmap(0u,granularity) == SPARK_STATUS_INVALID_ARGUMENT,"unmap needs a range");
	CHECK(SparkDeviceAddressRelease(0u,granularity) == SPARK_STATUS_INVALID_ARGUMENT,"release of a range needs the range");
}

static void TestHandleIntegrity(uint64_t granularity)
{
	SparkDeviceMemoryHandle first = 0u, second = 0u, forged_raw = 0u, forged_gen = 0u, forged_oob = 0u;
	SparkDeviceAddress reserved = 0u;
	char tmp_path[] = "/tmp/spk_rt07_XXXXXX";
	int witness_fd = mkstemp(tmp_path), exported = -1, pfd[2] = {-1, -1}, dir_fd = -1;
	uint8_t byte = 0x5au;
	CHECK(witness_fd >= 0 && unlink(tmp_path) == 0 && ftruncate(witness_fd, (off_t)granularity) == 0 &&
		write(witness_fd, &byte, 1u) == 1, "prepare an open regular-file witness descriptor");
	forged_raw = (SparkDeviceMemoryHandle)witness_fd + 1u;
	forged_gen = ((uint64_t)0xdeadbeefu << 32u) | 1u;
	forged_oob = ((uint64_t)1u << 32u) | 65535u;
	CHECK(SparkDeviceAddressReserve(&reserved, granularity, "rt07") == SPARK_STATUS_OK, "reserve one granule");
	CHECK(SparkDeviceMemoryExport(forged_raw, &exported) == SPARK_STATUS_INVALID_ARGUMENT && exported == -1 &&
		SparkDeviceMemoryExport(forged_gen, &exported) == SPARK_STATUS_INVALID_ARGUMENT &&
		SparkDeviceMemoryExport(forged_oob, &exported) == SPARK_STATUS_INVALID_ARGUMENT,
		"export refuses raw-fd, forged-gen, and out-of-range handles");
	CHECK(SparkDeviceMemoryMap(reserved, granularity, forged_raw, 0u, SPARK_DEVICE_ACCESS_DEVICE_READ) == SPARK_STATUS_INVALID_ARGUMENT &&
		SparkDeviceMemoryMap(reserved, granularity, forged_gen, 0u, SPARK_DEVICE_ACCESS_DEVICE_READ) == SPARK_STATUS_INVALID_ARGUMENT,
		"map refuses forged handles");
	CHECK(SparkDeviceMemoryRelease(forged_raw) == SPARK_STATUS_INVALID_ARGUMENT &&
		SparkDeviceMemoryRelease(forged_gen) == SPARK_STATUS_INVALID_ARGUMENT &&
		SparkDeviceMemoryRelease(forged_oob) == SPARK_STATUS_INVALID_ARGUMENT,
		"release refuses forged handles without closing witness fd");
	CHECK(pread(witness_fd, &byte, 1u, 0) == 1 && byte == 0x5au, "witness descriptor remains open and intact");
	if (pipe(pfd) == 0) {
		CHECK(SparkDeviceMemoryImport(&first, pfd[0], "pipe") == SPARK_STATUS_INVALID_ARGUMENT, "import refuses pipe fd");
		(void)close(pfd[0]);
		(void)close(pfd[1]);
	}
	dir_fd = open("/tmp", O_RDONLY);
	if (dir_fd >= 0) {
		CHECK(SparkDeviceMemoryImport(&first, dir_fd, "dir") == SPARK_STATUS_INVALID_ARGUMENT, "import refuses dir fd");
		(void)close(dir_fd);
	}
	CHECK(SparkDeviceMemoryCreate(&first, granularity, "rt07 first") == SPARK_STATUS_OK && first != 0u,
		"create first generation-tagged handle");
	CHECK(SparkDeviceMemoryExport(first, &exported) == SPARK_STATUS_OK && exported >= 0 &&
		(fcntl(exported, F_GETFD) & FD_CLOEXEC) != 0, "exported fd carries FD_CLOEXEC");
	if (exported >= 0)
		(void)close(exported);
	CHECK(SparkDeviceMemoryRelease(first) == SPARK_STATUS_OK, "first release succeeds");
	CHECK(SparkDeviceMemoryRelease(first) == SPARK_STATUS_INVALID_ARGUMENT, "double release fails closed");
	CHECK(SparkDeviceMemoryCreate(&second, granularity, "rt07 second") == SPARK_STATUS_OK && second != 0u && second != first,
		"reallocated handle carries a distinct generation tag");
	CHECK(SparkDeviceMemoryExport(first, &exported) == SPARK_STATUS_INVALID_ARGUMENT &&
		SparkDeviceMemoryMap(reserved, granularity, first, 0u, SPARK_DEVICE_ACCESS_DEVICE_READ) == SPARK_STATUS_INVALID_ARGUMENT &&
		SparkDeviceMemoryRelease(first) == SPARK_STATUS_INVALID_ARGUMENT,
		"stale generation handle cannot export, map, or release the new allocation");
	CHECK(SparkDeviceMemoryRelease(second) == SPARK_STATUS_OK &&
		SparkDeviceAddressRelease(reserved, granularity) == SPARK_STATUS_OK, "clean up rt07 resources");
	if (witness_fd >= 0)
		(void)close(witness_fd);
}

static void TestExportImport(const char *self, uint64_t bytes)
{
	SparkDeviceMemoryHandle memory = 0u;
	Shared shared;
	void *host = (void *)1;
	int fd = -1, inheritable;
	CHECK(SparkDeviceMemoryCreate(&memory,bytes,"exporter") == SPARK_STATUS_OK && memory != 0u,"create exportable device memory");
	CHECK(Map(&shared,memory,bytes,SPARK_DEVICE_ACCESS_DEVICE_READ | SPARK_DEVICE_ACCESS_DEVICE_WRITE,"exporter") && Fill(&shared,1u) &&
		Matches(&shared,1u),"map it read-write, fill it by a copy and read the same bytes back");
	CHECK(SparkDeviceHostOf((SparkDeviceRange){&shared.buffer,0u},bytes,&host) == SPARK_STATUS_UNSUPPORTED,
		"an adopted range of shared memory has no host view");
	CHECK(SparkDeviceMemoryExport(memory,&fd) == SPARK_STATUS_OK && fd >= 0,"export the memory as a file descriptor");
	CHECK(SparkDeviceMemoryRelease(memory) == SPARK_STATUS_OK && Matches(&shared,1u),
		"releasing the handle while it is mapped keeps the memory and its bytes");
	inheritable = fd >= 0 ? dup(fd) : -1;
	CHECK(inheritable >= 0 && RunChild(self,inheritable,bytes),"another process imports, reads, writes and releases the memory");
	if ( inheritable >= 0 )
		(void)close(inheritable);
	CHECK(Matches(&shared,2u),"the exporter's mapping sees every byte the other process copied in");
	CHECK(Unmap(&shared),"unmap and release the exporter's range");
	if ( fd >= 0 )
		(void)close(fd);
}

static void TestChunkedMapping(uint64_t granularity)
{
	const uint32_t access = SPARK_DEVICE_ACCESS_DEVICE_READ | SPARK_DEVICE_ACCESS_DEVICE_WRITE;
	SparkDeviceMemoryHandle first = 0u, second = 0u;
	Shared shared;
	int mapped;
	CHECK(SparkDeviceMemoryCreate(&first,granularity,"chunk one") == SPARK_STATUS_OK &&
		SparkDeviceMemoryCreate(&second,granularity,"chunk two") == SPARK_STATUS_OK && Reserve(&shared,2u * granularity,"chunks"),
		"create two one-chunk allocations and one reservation for both");
	mapped = SparkDeviceMemoryMap(shared.address,granularity,second,0u,access) == SPARK_STATUS_OK &&
		SparkDeviceMemoryMap(shared.address + granularity,granularity,first,0u,access) == SPARK_STATUS_OK;
	CHECK(mapped,"map the second allocation first in the range and the first one after it");
	if ( mapped != 0 )
	{
		shared.mapped = 1u;
		CHECK(Adopt(&shared,"chunks") && Fill(&shared,3u) && Matches(&shared,3u),"one adopted range spans both mappings for copies");
		CHECK(SparkDeviceMemoryUnmap(shared.address,granularity / 2u) != SPARK_STATUS_OK,"part of a mapping cannot be unmapped");
	}
	CHECK(SparkDeviceMemoryRelease(first) == SPARK_STATUS_OK && SparkDeviceMemoryRelease(second) == SPARK_STATUS_OK && Unmap(&shared),
		"release both handles, then one unmap covers both whole mappings");
}

static void TestPartlyMappedReservation(uint64_t granularity)
{
	const uint32_t access = SPARK_DEVICE_ACCESS_DEVICE_READ | SPARK_DEVICE_ACCESS_DEVICE_WRITE;
	SparkDeviceMemoryHandle memory = 0u;
	SparkDeviceBuffer outside;
	Shared shared,front;
	int mapped;
	CHECK(SparkDeviceMemoryCreate(&memory,granularity,"growing pool") == SPARK_STATUS_OK && Reserve(&shared,4u * granularity,"growing pool"),
		"create one chunk and a reservation four chunks long");
	mapped = SparkDeviceMemoryMap(shared.address,granularity,memory,0u,access) == SPARK_STATUS_OK;
	CHECK(mapped,"map the chunk at the front of the reservation");
	if ( strcmp(SparkDeviceGetProperties()->backend,"cuda") != 0 )
		CHECK(SparkDeviceAdopt(&outside,shared.address,0,5u * granularity,SPARK_DEVICE_SPACE_DEVICE_PRIVATE,"growing pool") == SPARK_STATUS_UNSUPPORTED,
			"a backend that tracks its reservations refuses a range that runs past one; CUDA's adopt takes any device range");
	CHECK(Adopt(&shared,"growing pool"),"a range inside one reservation is adopted whole while only its front is mapped, as a pool that maps chunks as it grows");
	if ( mapped != 0 && shared.adopted != 0u )
	{
		front = shared;
		front.bytes = granularity;
		CHECK(Fill(&front,5u) && Matches(&front,5u),"copies through the adopted range reach its mapped front");
	}
	CHECK(SparkDeviceFree(&shared.buffer) == SPARK_STATUS_OK && (mapped == 0 || SparkDeviceMemoryUnmap(shared.address,granularity) == SPARK_STATUS_OK) &&
		SparkDeviceAddressRelease(shared.address,shared.bytes) == SPARK_STATUS_OK && SparkDeviceMemoryRelease(memory) == SPARK_STATUS_OK,
		"release the view, the mapping, the reservation and the memory");
}

static void *ThreadBind(void *argument)
{
	const SparkDeviceInstance instance = *(const SparkDeviceInstance *)argument;
	SparkDeviceInstance seen = 0u;
	CHECK(SparkDeviceThreadBind(instance + 1u) == SPARK_STATUS_INVALID_ARGUMENT,"a value the device layer did not return does not bind");
	CHECK(SparkDeviceThreadBind(instance) == SPARK_STATUS_OK && SparkDeviceThreadInstance(&seen) == SPARK_STATUS_OK && seen == instance,
		"a new thread binds to the creating thread's instance");
	return(0);
}

static void TestThreadBinding(void)
{
	SparkDeviceInstance instance = 0u;
	pthread_t thread;
	CHECK(SparkDeviceThreadInstance(&instance) == SPARK_STATUS_OK && instance != 0u,"the initializing thread is bound to the device instance");
	CHECK(pthread_create(&thread,0,ThreadBind,&instance) == 0 && pthread_join(thread,0) == 0,"bind a second thread");
}

static int DevicePattern(SparkDeviceBuffer *buffer, uint64_t bytes, uint64_t seed, SparkDeviceAddress *address, const char *owner)
{
	SparkDeviceBuffer host;
	SparkDeviceRange to, from;
	uint64_t index;
	int done;
	if ( SparkDeviceAllocate(buffer,SPARK_DEVICE_SPACE_DEVICE_PRIVATE,bytes,owner) != SPARK_STATUS_OK )
		return(0);
	if ( SparkDeviceAllocate(&host,SPARK_DEVICE_SPACE_HOST_PAGEABLE,bytes,owner) != SPARK_STATUS_OK )
		return(0);
	for (index=0u; index<bytes; index++)
		((uint8_t *)host.host)[index] = Pattern(seed,index);
	to.buffer = buffer;
	to.offset = 0u;
	from.buffer = &host;
	from.offset = 0u;
	done = SparkDeviceCopySync(to,from,bytes) == SPARK_STATUS_OK && SparkDeviceAddressOf(to,bytes,address) == SPARK_STATUS_OK;
	return(SparkDeviceFree(&host) == SPARK_STATUS_OK && done);
}

static int DeviceHolds(SparkDeviceBuffer *buffer, uint64_t bytes, uint64_t seed)
{
	SparkDeviceBuffer host;
	SparkDeviceRange to, from;
	uint64_t index;
	int same;
	if ( SparkDeviceAllocate(&host,SPARK_DEVICE_SPACE_HOST_PAGEABLE,bytes,"mapped read") != SPARK_STATUS_OK )
		return(0);
	to.buffer = &host;
	to.offset = 0u;
	from.buffer = buffer;
	from.offset = 0u;
	same = SparkDeviceCopySync(to,from,bytes) == SPARK_STATUS_OK;
	for (index=0u; same != 0 && index<bytes; index++)
		same = ((const uint8_t *)host.host)[index] == Pattern(seed,index);
	return(SparkDeviceFree(&host) == SPARK_STATUS_OK && same);
}

static void TestCopyAddresses(uint64_t granularity)
{
	const uint64_t bytes = 2u * granularity;
	SparkDeviceMemoryHandle memory = 0u;
	SparkDeviceAddress reserved = 0u, read_only = 0u, source = 0u, target = 0u;
	SparkDeviceBuffer from, to;
	SparkDeviceQueue *queue = 0;
	uint8_t on_host[64];
	CHECK(SparkDeviceMemoryCreate(&memory,bytes,"copy addresses") == SPARK_STATUS_OK && SparkDeviceQueueCreate(&queue,"copy addresses") == SPARK_STATUS_OK &&
		SparkDeviceAddressReserve(&reserved,bytes + granularity,"copy addresses") == SPARK_STATUS_OK &&
		SparkDeviceAddressReserve(&read_only,bytes,"copy addresses read only") == SPARK_STATUS_OK,
		"create shared memory, a queue, a reservation one granule longer than the memory and a second reservation");
	CHECK(SparkDeviceMemoryMap(reserved,bytes,memory,0u,SPARK_DEVICE_ACCESS_DEVICE_READ | SPARK_DEVICE_ACCESS_DEVICE_WRITE) == SPARK_STATUS_OK &&
		SparkDeviceMemoryMap(read_only,bytes,memory,0u,SPARK_DEVICE_ACCESS_DEVICE_READ) == SPARK_STATUS_OK,
		"map the memory read-write without adopting it, and again read-only");
	CHECK(DevicePattern(&from,bytes,5u,&source,"copy addresses source") && DevicePattern(&to,bytes,6u,&target,"copy addresses target"),
		"two device buffers hold known bytes");
	CHECK(SparkDeviceAddressLookup(reserved,bytes) == SPARK_DEVICE_ADDRESS_MAPPED && SparkDeviceAddressLookup(source,bytes) == SPARK_DEVICE_ADDRESS_BUFFER &&
		SparkDeviceAddressLookup(reserved + bytes,granularity) == SPARK_DEVICE_ADDRESS_UNKNOWN &&
		SparkDeviceAddressLookup(reserved,bytes + granularity) == SPARK_DEVICE_ADDRESS_UNKNOWN &&
		SparkDeviceAddressLookup((SparkDeviceAddress)(uintptr_t)on_host,sizeof(on_host)) == SPARK_DEVICE_ADDRESS_OUTSIDE,
		"a lookup names a mapping, a buffer, a reserved range with nothing mapped, a range running past a mapping, and host memory");
	CHECK(SparkDeviceCopyAddresses(queue,reserved,source,bytes) == SPARK_STATUS_OK && SparkDeviceCopyAddresses(queue,target,read_only,bytes) == SPARK_STATUS_OK &&
		SparkDeviceQueueWait(queue,SPARK_DEVICE_WAIT_FOREVER) == SPARK_STATUS_OK && DeviceHolds(&to,bytes,5u),
		"a buffer copied into a mapping by address reads back through another mapping of the same memory");
	CHECK(SparkDeviceCopyAddresses(queue,reserved + bytes,source,granularity) == SPARK_STATUS_INVALID_ARGUMENT,
		"a copy into a reserved range with nothing mapped is refused");
	CHECK(SparkDeviceCopyAddresses(queue,read_only,source,granularity) == SPARK_STATUS_INVALID_ARGUMENT,
		"a copy into a read-only mapping is refused");
	CHECK(SparkDeviceCopyAddresses(queue,target,source,granularity) == SPARK_STATUS_INVALID_ARGUMENT,
		"a copy between two buffers by address is refused; buffers copy as ranges");
	CHECK(SparkDeviceCopyAddresses(queue,reserved,reserved + 64u,granularity) == SPARK_STATUS_INVALID_ARGUMENT,
		"overlapping source and destination are refused");
	CHECK(SparkDeviceFree(&from) == SPARK_STATUS_OK && SparkDeviceFree(&to) == SPARK_STATUS_OK && SparkDeviceQueueDestroy(queue) == SPARK_STATUS_OK &&
		SparkDeviceMemoryUnmap(reserved,bytes) == SPARK_STATUS_OK && SparkDeviceMemoryUnmap(read_only,bytes) == SPARK_STATUS_OK &&
		SparkDeviceAddressLookup(reserved,bytes) == SPARK_DEVICE_ADDRESS_UNKNOWN,
		"free the buffers and the queue and unmap both mappings; the unmapped range looks up as reserved with nothing there");
	CHECK(SparkDeviceAddressRelease(reserved,bytes + granularity) == SPARK_STATUS_OK && SparkDeviceAddressRelease(read_only,bytes) == SPARK_STATUS_OK &&
		SparkDeviceMemoryRelease(memory) == SPARK_STATUS_OK && SparkDeviceAddressLookup(reserved,bytes) != SPARK_DEVICE_ADDRESS_MAPPED &&
		SparkDeviceAddressLookup(reserved,bytes) != SPARK_DEVICE_ADDRESS_BUFFER,
		"release both reservations and the memory; nothing holds the range any more");
}

typedef struct RaceCtx {
	SparkDeviceInstance instance;
	uint64_t gran;
} RaceCtx;

static void *RaceWorker(void *arg)
{
	const RaceCtx *ctx = (const RaceCtx *)arg;
	CHECK(SparkDeviceThreadBind(ctx->instance) == SPARK_STATUS_OK, "bind race worker");
	for (uint32_t r = 0u; r < 12u; r++) {
		SparkDeviceMemoryHandle h1 = 0u, h2 = 0u;
		SparkDeviceAddress addr = 0u;
		SparkDeviceQueue *q = 0;
		SparkDeviceEvent *ev0 = 0, *ev1 = 0;
		uint64_t ns = 0u;
		int fd = -1;
		CHECK(SparkDeviceMemoryCreate(&h1, ctx->gran, "race") == SPARK_STATUS_OK && h1 != 0u, "race create");
		CHECK(SparkDeviceMemoryExport(h1, &fd) == SPARK_STATUS_OK && fd >= 0, "race export");
		CHECK(SparkDeviceMemoryImport(&h2, fd, "race imp") == SPARK_STATUS_OK && h2 != 0u && h2 != h1, "race import");
		(void)close(fd);
		CHECK(SparkDeviceAddressReserve(&addr, ctx->gran, "race va") == SPARK_STATUS_OK, "race reserve");
		CHECK(SparkDeviceMemoryMap(addr, ctx->gran, h2, 0u,
			SPARK_DEVICE_ACCESS_DEVICE_READ | SPARK_DEVICE_ACCESS_DEVICE_WRITE) == SPARK_STATUS_OK, "race map");
		CHECK(SparkDeviceQueueCreate(&q, "race q") == SPARK_STATUS_OK &&
			SparkDeviceEventCreate(&ev0) == SPARK_STATUS_OK &&
			SparkDeviceEventCreate(&ev1) == SPARK_STATUS_OK, "race queue+events");
		CHECK(SparkDeviceEventRecord(ev0, q) == SPARK_STATUS_OK &&
			SparkDeviceEventRecord(ev1, q) == SPARK_STATUS_OK &&
			SparkDeviceQueueWait(q, 5000000000ull) == SPARK_STATUS_OK &&
			SparkDeviceEventWait(ev0, 0u) == SPARK_STATUS_OK &&
			SparkDeviceEventWait(ev1, 0u) == SPARK_STATUS_OK &&
			SparkDeviceEventElapsed(ev0, ev1, &ns) == SPARK_STATUS_OK, "race monotonic event+queue wait");
		CHECK(SparkDeviceEventDestroy(ev1) == SPARK_STATUS_OK &&
			SparkDeviceEventDestroy(ev0) == SPARK_STATUS_OK &&
			SparkDeviceQueueDestroy(q) == SPARK_STATUS_OK, "race destroy q+ev");
		CHECK(SparkDeviceMemoryUnmap(addr, ctx->gran) == SPARK_STATUS_OK &&
			SparkDeviceAddressRelease(addr, ctx->gran) == SPARK_STATUS_OK &&
			SparkDeviceMemoryRelease(h1) == SPARK_STATUS_OK &&
			SparkDeviceMemoryRelease(h2) == SPARK_STATUS_OK &&
			SparkDeviceMemoryRelease(h1) == SPARK_STATUS_INVALID_ARGUMENT, "race cleanup & double-release refusal");
	}
	return 0;
}

static void HoldCb(void *arg)
{
	_Atomic uint32_t *gate = (_Atomic uint32_t *)arg;
	while (atomic_load_explicit(gate, memory_order_acquire) == 0u)
		usleep(500);
}

static void TestConcurrentHandlesAndQueues(uint64_t gran)
{
	RaceCtx ctx = {0u, gran};
	pthread_t th[4];
	SparkDeviceQueue *q = 0;
	SparkDeviceEvent *ev = 0;
	_Atomic uint32_t gate = 0u;
	CHECK(SparkDeviceThreadInstance(&ctx.instance) == SPARK_STATUS_OK, "race instance");
	for (uint32_t i = 0u; i < 4u; i++)
		CHECK(pthread_create(&th[i], 0, RaceWorker, &ctx) == 0, "spawn race worker");
	for (uint32_t i = 0u; i < 4u; i++)
		CHECK(pthread_join(th[i], 0) == 0, "join race worker");
	CHECK(SparkDeviceQueueCreate(&q, "timeout q") == SPARK_STATUS_OK &&
		SparkDeviceEventCreate(&ev) == SPARK_STATUS_OK, "timeout q+ev");
	CHECK(SparkDeviceQueueHostCallback(q, HoldCb, &gate) == SPARK_STATUS_OK &&
		SparkDeviceEventRecord(ev, q) == SPARK_STATUS_OK, "enqueue hold+record");
	CHECK(SparkDeviceEventWait(ev, 1000000ull) == SPARK_STATUS_PENDING &&
		SparkDeviceQueueWait(q, 1000000ull) == SPARK_STATUS_PENDING, "monotonic timed waits return PENDING");
	atomic_store_explicit(&gate, 1u, memory_order_release);
	CHECK(SparkDeviceEventWait(ev, 5000000000ull) == SPARK_STATUS_OK &&
		SparkDeviceQueueWait(q, 5000000000ull) == SPARK_STATUS_OK &&
		SparkDeviceEventDestroy(ev) == SPARK_STATUS_OK, "monotonic waits complete after gate release");
	for (uint32_t i = 0u; i < 64u; i++) {
		SparkDeviceEvent *e0 = 0, *e1 = 0;
		uint64_t ns = 0u;
		CHECK(SparkDeviceEventCreate(&e0) == SPARK_STATUS_OK &&
			SparkDeviceEventCreate(&e1) == SPARK_STATUS_OK &&
			SparkDeviceEventRecord(e0, q) == SPARK_STATUS_OK &&
			SparkDeviceEventRecord(e1, q) == SPARK_STATUS_OK &&
			SparkDeviceQueueWait(q, 5000000000ull) == SPARK_STATUS_OK &&
			SparkDeviceEventWait(e0, 0u) == SPARK_STATUS_OK &&
			SparkDeviceEventWait(e1, 0u) == SPARK_STATUS_OK &&
			SparkDeviceEventElapsed(e0, e1, &ns) == SPARK_STATUS_OK &&
			SparkDeviceEventDestroy(e0) == SPARK_STATUS_OK &&
			SparkDeviceEventDestroy(e1) == SPARK_STATUS_OK, "QueueWait orders EventWait(0)+Elapsed+Destroy");
	}
	CHECK(SparkDeviceQueueDestroy(q) == SPARK_STATUS_OK, "destroy timeout q");
}

int main(int argc, char **argv)
{
	uint64_t minimum = 0u, recommended = 0u;
	char backend[16] = "none";
	if ( argc == 4 && strcmp(argv[1],"--import") == 0 )
		return(Child(atoi(argv[2]),strtoull(argv[3],0,10)));
	TestRefusalsBeforeInitialize();
	CHECK(SparkDeviceInitialize(0) == SPARK_STATUS_OK,"initialize the device");
	CHECK(SparkDeviceMemoryGranularity(SPARK_DEVICE_GRANULARITY_MINIMUM,&minimum) == SPARK_STATUS_OK &&
		SparkDeviceMemoryGranularity(SPARK_DEVICE_GRANULARITY_RECOMMENDED,&recommended) == SPARK_STATUS_OK && minimum != 0u && recommended >= minimum,
		"the minimum and recommended granularities are powers of two, the recommended one no smaller");
	if ( minimum != 0u && recommended >= minimum )
	{
		TestArgumentRefusals(minimum);
		TestHandleIntegrity(minimum);
		TestConcurrentHandlesAndQueues(minimum);
		TestExportImport(argv[0],4u * recommended);
		TestChunkedMapping(recommended);
		TestPartlyMappedReservation(recommended);
		TestCopyAddresses(recommended);
	}
	TestThreadBinding();
	if ( SparkDeviceGetProperties() != 0 )
		snprintf(backend,sizeof(backend),"%s",SparkDeviceGetProperties()->backend);
	CHECK(SparkDeviceShutdown() == SPARK_STATUS_OK,"shut the device down");
	if ( failures == 0 )
		printf("PASS device shared memory (%s backend)\n",backend);
	return(failures == 0 ? 0 : 1);
}
