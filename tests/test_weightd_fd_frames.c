#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <pthread.h>
#include <unistd.h>
#include <time.h>

#include <sys/mman.h>
#include <sys/socket.h>
#include <stdint.h>
#include <stdlib.h>
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_weightd_device.h"
#include "sparkpipe/spark_weightd_receipt.h"
#include "sparkpipe/spark_sha256.h"
#include "tests/test_stderr_capture.h"

static uint32_t mesh_map_forced,mesh_map_offset,mesh_map_failure,mesh_map_calls;
static uint8_t *mesh_map_raw;
static void *test_mmap(void *address,size_t bytes,int protection,int flags,int fd,off_t offset)
{
    if (mesh_map_forced == 0u) return mmap(address,bytes,protection,flags,fd,offset);
    mesh_map_calls++;
    if (mesh_map_calls == mesh_map_failure) { errno = ENOMEM;return MAP_FAILED; }
    if (mesh_map_calls == 1u)
    {
        size_t alignment = SPARK_WEIGHTD_MESH_HOST_PAGE_BYTES;
        uint8_t *reservation = mmap(0,bytes + 2u * alignment,PROT_NONE,MAP_PRIVATE | MAP_ANONYMOUS,-1,0);
        assert(reservation != MAP_FAILED);
        mesh_map_raw = (uint8_t *)(((uintptr_t)reservation + alignment - 1u) & ~(uintptr_t)(alignment - 1u)) + mesh_map_offset;
        size_t prefix = (size_t)(mesh_map_raw - reservation);
        size_t suffix = bytes + 2u * alignment - prefix - bytes;
        if (prefix != 0u) assert(munmap(reservation,prefix) == 0);
        if (suffix != 0u) assert(munmap(mesh_map_raw + bytes,suffix) == 0);
        return mmap(mesh_map_raw,bytes,protection,flags | MAP_FIXED,fd,offset);
    }
    return mmap(address,bytes,protection,flags,fd,offset);
}

static pthread_mutex_t read_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t read_changed = PTHREAD_COND_INITIALIZER;
static unsigned read_blocked,read_entered;
static size_t read_limit;
static unsigned fail_record_rename;

static ssize_t test_pread(int fd,void *buffer,size_t bytes,off_t offset)
{
	pthread_mutex_lock(&read_mutex);
	if (read_blocked != 0u)
	{
		read_entered = 1u;
		pthread_cond_broadcast(&read_changed);
		while (read_blocked != 0u)
			pthread_cond_wait(&read_changed,&read_mutex);
	}
	pthread_mutex_unlock(&read_mutex);
	if (read_limit != 0u && bytes > read_limit)
		bytes = read_limit;
	return pread(fd,buffer,bytes,offset);
}

static int test_rename(const char *source,const char *destination)
{
	if (__atomic_load_n(&fail_record_rename,__ATOMIC_SEQ_CST) != 0u)
	{
		errno = EIO;
		return -1;
	}
	return rename(source,destination);
}

#define mmap test_mmap
#define rename test_rename
#define pread test_pread
#include "../runtime/spark_weightd_direct.c"
#include "../runtime/spark_weightd.c"
#undef pread
#undef rename
#undef mmap

void spark_stub_cuda_fail_alloc_after(uint32_t calls);

static uint32_t fd_count(void)
{
	uint32_t i,count = 0u;
	for (i=0u; i<1024u; i++)
		count += fcntl((int32_t)i,F_GETFD) >= 0;
	return(count);
}

static void check_mesh_mapping(uint32_t raw_offset,uint32_t failure,uint64_t advertised,uint64_t file_bytes)
{
    SparkWeightdClient client = {0};
    SparkWeightdLazyAttachRequest request = {0};
    SparkWeightdLazyAttachResult result;
    SparkWeightdIpcAttachLazyResult wire = {0};
    union { struct cmsghdr align; unsigned char bytes[CMSG_SPACE(2u * sizeof(int))]; } control = {0};
    struct msghdr message = {0};
    struct iovec vector = {&wire,sizeof(wire)};
    struct cmsghdr *header;
    char path[] = "/tmp/spark-mesh-mapping-XXXXXX";
    int sockets[2],source = mkstemp(path),pool = open("/dev/null",O_RDONLY),fds[2];
    uint32_t before;
    unsigned char first = 0x31u,last = 0xe7u,observed;
    assert(source >= 0 && pool >= 0 && unlink(path) == 0);
    assert(ftruncate(source,(off_t)file_bytes) == 0);
    assert(pwrite(source,&first,1u,0) == 1 && pwrite(source,&last,1u,(off_t)file_bytes - 1) == 1);
    assert(socketpair(AF_UNIX,SOCK_STREAM,0,sockets) == 0);
    client.fd = sockets[0];
    request.identity.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    request.identity.arena_bytes = 4096u;
    memcpy(request.identity.model,"mesh-map",9u);
    memset(request.identity.pack_sha256,'a',64u);
    memcpy(request.pack_path,"/unused",8u);
    request.expert_pool_bytes = 4096u;
    SparkWeightdBuildHeader((uint8_t *)&wire,SPARK_WEIGHTD_IPC_KIND_ATTACH_LAZY_RESULT,1u);
    wire.mesh_ready = 1u;
    wire.pool_fd_staged = 1u;
    wire.mesh_send_buffer_bytes = advertised;
    message.msg_iov = &vector;
    message.msg_iovlen = 1u;
    message.msg_control = control.bytes;
    message.msg_controllen = sizeof(control.bytes);
    header = CMSG_FIRSTHDR(&message);
    header->cmsg_level = SOL_SOCKET;
    header->cmsg_type = SCM_RIGHTS;
    header->cmsg_len = CMSG_LEN(sizeof(fds));
    fds[0] = source;fds[1] = pool;
    memcpy(CMSG_DATA(header),fds,sizeof(fds));
    before = fd_count();
    assert(sendmsg(sockets[1],&message,0) == (ssize_t)sizeof(wire));
    mesh_map_offset = raw_offset;
    mesh_map_failure = failure;
    mesh_map_calls = 0u;
    mesh_map_raw = 0;
    mesh_map_forced = 1u;
    SparkStatus status = SparkWeightdClientAttachLazy(&client,&request,&result,UINT64_C(1000000000));
    mesh_map_forced = 0u;
    SparkStatus expected = advertised != SPARK_WEIGHTD_MESH_REGION_BYTES || file_bytes < advertised ?
        SPARK_STATUS_SCHEMA_ERROR : failure != 0u ? SPARK_STATUS_IO_ERROR : SPARK_STATUS_OK;
    assert(status == expected);
    if (status == SPARK_STATUS_OK)
    {
        unsigned char *mapped = result.mesh_mapping;
        assert(mapped != 0 && (uintptr_t)mapped % SPARK_WEIGHTD_MESH_HOST_PAGE_BYTES == 0u);
        assert(mapped[0] == first && mapped[SPARK_WEIGHTD_MESH_REGION_BYTES - 1u] == last);
        mapped[0] = 0x79u;
        assert(pread(source,&observed,1u,0) == 1 && observed == 0x79u);
        assert(result.mesh_send_buffer_addr == (uint64_t)(uintptr_t)mapped);
        if (mesh_map_raw != mapped)
        { errno = 0;assert(msync(mesh_map_raw,(size_t)sysconf(_SC_PAGESIZE),MS_SYNC) == -1 && errno == ENOMEM); }
        errno = 0;
        assert(msync(mapped + SPARK_WEIGHTD_MESH_REGION_BYTES,(size_t)sysconf(_SC_PAGESIZE),MS_SYNC) == -1 && errno == ENOMEM);
        assert(munmap(mapped,SPARK_WEIGHTD_MESH_REGION_BYTES) == 0 && close(result.pool_fd) == 0);
        errno = 0;
        assert(msync(mapped,(size_t)sysconf(_SC_PAGESIZE),MS_SYNC) == -1 && errno == ENOMEM);
    }
    else
    {
        assert(result.mesh_mapping == 0);
        if (mesh_map_raw != 0)
        { errno = 0;assert(msync(mesh_map_raw,(size_t)sysconf(_SC_PAGESIZE),MS_SYNC) == -1 && errno == ENOMEM); }
    }
    assert(fd_count() == before);
    assert(close(source) == 0 && close(pool) == 0 && close(sockets[0]) == 0 && close(sockets[1]) == 0);
}

static void check_mesh_range_needs_one_lane(void)
{
    SparkWeightdConnection connection = {0};
    const uint64_t band_bytes = (uint64_t)SPARK_WEIGHTD_MESH_SLOT_BYTES * SPARK_WEIGHTD_MESH_SLOTS_PER_BAND;
    assert(SparkWeightdMeshRangeAllowed(&connection,"test",0u,64u) == SPARK_STATUS_INVALID_ARGUMENT);
    connection.lane_mask = 3u;
    assert(SparkWeightdMeshRangeAllowed(&connection,"test",0u,64u) == SPARK_STATUS_INVALID_ARGUMENT);
    connection.lane_mask = 0u;
    connection.mesh_active = 1u;
    connection.mesh_lane = 0u;
    assert(SparkWeightdMeshRangeAllowed(&connection,"test",0u,64u) == SPARK_STATUS_OK);
    assert(SparkWeightdMeshRangeAllowed(&connection,"test",band_bytes,64u) == SPARK_STATUS_OK);
    assert(SparkWeightdMeshRangeAllowed(&connection,"test",2u * band_bytes,64u) == SPARK_STATUS_INVALID_ARGUMENT);
    connection.mesh_active = 0u;
    connection.lane_mask = 1u << 3u;
    assert(SparkWeightdMeshRangeAllowed(&connection,"test",6u * band_bytes,64u) == SPARK_STATUS_OK);
    assert(SparkWeightdMeshRangeAllowed(&connection,"test",0u,64u) == SPARK_STATUS_INVALID_ARGUMENT);
}

static void check_lane_close_waits_for_dispatch(void)
{
    SparkWeightdServer *server = calloc(1u,sizeof(*server));
    SparkWeightdConnection *closing;
    assert(server != 0);
    closing = &server->connections[5];
    closing->state = SPARK_WEIGHTD_CONNECTION_CLOSED;
    closing->fd = 7;
    closing->mesh_active = 1u;
    closing->mesh_lane = 3u;
    atomic_store_explicit(&server->dispatch_state,1u,memory_order_release);
    server->dispatch_connection = 2u;
    assert(SparkWeightdServerClosable(server,5u) == 0u);
    closing->mesh_active = 0u;
    assert(SparkWeightdServerClosable(server,5u) == 1u);
    closing->mesh_active = 1u;
    closing->lane_mask = 0u;
    atomic_store_explicit(&server->dispatch_state,0u,memory_order_release);
    assert(SparkWeightdServerClosable(server,5u) == 1u);
    atomic_store_explicit(&server->dispatch_state,1u,memory_order_release);
    closing->mesh_active = 0u;
    closing->lane_mask = 1u;
    assert(SparkWeightdServerClosable(server,5u) == 0u);
    closing->lane_mask = 0u;
    server->dispatch_connection = 5u;
    assert(SparkWeightdServerClosable(server,5u) == 0u);
    closing->fd = -1;
    atomic_store_explicit(&server->dispatch_state,0u,memory_order_release);
    assert(SparkWeightdServerClosable(server,5u) == 0u);
    free(server);
}

static void check_mesh_only_dispatch(void)
{
    SparkWeightdServer *server = calloc(1u,sizeof(*server));
    SparkWeightdConnection connection = {0};
    SparkWeightdIpcHeader request;
    SparkWeightdIpcMeshMapResult response;
    SparkWeightdIpcHelloAck hello;
    assert(server != 0);
    SparkWeightdBuildHeader((uint8_t *)&request,SPARK_WEIGHTD_IPC_KIND_HELLO,1u);
    assert(SparkWeightdServerDispatch(server,&connection,(uint8_t *)&request,(uint8_t *)&hello) == sizeof(hello));
    assert(hello.status == SPARK_STATUS_OK);
    SparkWeightdBuildHeader((uint8_t *)&request,SPARK_WEIGHTD_IPC_KIND_MESH_MAP,2u);
    assert(SparkWeightdServerDispatch(server,&connection,(uint8_t *)&request,(uint8_t *)&response) == sizeof(response));
    assert(response.status == SPARK_STATUS_INVALID_ARGUMENT && connection.response_fd_count == 0u);
    connection.lane_mask = 1u;
    assert(SparkWeightdServerDispatch(server,&connection,(uint8_t *)&request,(uint8_t *)&response) == sizeof(response));
    assert(response.status == SPARK_STATUS_BUSY && connection.response_fd_count == 0u && server->arena_count == 0u);
    free(server);
}

static void check_mesh_only_map(uint32_t descriptors,uint32_t wire_status,uint32_t corrupt)
{
    SparkWeightdClient client = {0};
    SparkWeightdIpcMeshMapResult response = {0};
    union { struct cmsghdr align; unsigned char bytes[CMSG_SPACE(2u * sizeof(int))]; } control = {0};
    struct msghdr message = {0};
    struct iovec vector = {&response,sizeof(response)};
    char path[] = "/tmp/spark-mesh-only-XXXXXX";
    int sockets[2],source = mkstemp(path),fds[2];
    uint32_t before;
    void *mapping = 0;
    unsigned char value = 91u,observed = 0u;
    SparkStatus status,expected;
    assert(source >= 0 && unlink(path) == 0);
    assert(ftruncate(source,SPARK_WEIGHTD_MESH_REGION_BYTES) == 0);
    assert(pwrite(source,&value,1u,SPARK_WEIGHTD_MESH_REGION_BYTES - 1u) == 1);
    assert(socketpair(AF_UNIX,SOCK_STREAM,0,sockets) == 0);
    client.fd = sockets[0];
    SparkWeightdBuildHeader((uint8_t *)&response,SPARK_WEIGHTD_IPC_KIND_MESH_MAP_RESULT,corrupt == 1u ? 2u : 1u);
    response.status = wire_status;
    response.bytes = corrupt == 2u ? 4096u : SPARK_WEIGHTD_MESH_REGION_BYTES;
    response.reserved = corrupt == 3u ? 1u : 0u;
    message.msg_iov = &vector; message.msg_iovlen = 1u;
    if (descriptors != 0u)
    {
        struct cmsghdr *header;
        message.msg_control = control.bytes;
        message.msg_controllen = CMSG_SPACE(descriptors * sizeof(int));
        header = CMSG_FIRSTHDR(&message);
        header->cmsg_level = SOL_SOCKET; header->cmsg_type = SCM_RIGHTS;
        header->cmsg_len = CMSG_LEN(descriptors * sizeof(int));
        fds[0] = source; fds[1] = source;
        memcpy(CMSG_DATA(header),fds,descriptors * sizeof(int));
    }
    before = fd_count();
    assert(sendmsg(sockets[1],&message,0) == (ssize_t)sizeof(response));
    status = SparkWeightdClientMeshMap(&client,&mapping,UINT64_C(1000000000));
    expected = descriptors != (wire_status == SPARK_STATUS_OK ? 1u : 0u) || corrupt != 0u ?
        SPARK_STATUS_SCHEMA_ERROR : (SparkStatus)wire_status;
    assert(status == expected);
    if (status == SPARK_STATUS_OK)
    {
        assert((uintptr_t)mapping % SPARK_WEIGHTD_MESH_HOST_PAGE_BYTES == 0u);
        assert(((unsigned char *)mapping)[SPARK_WEIGHTD_MESH_REGION_BYTES - 1u] == value);
        ((unsigned char *)mapping)[0] = value;
        assert(pread(source,&observed,1u,0) == 1 && observed == value);
        assert(munmap(mapping,SPARK_WEIGHTD_MESH_REGION_BYTES) == 0);
    }
    else assert(mapping == 0);
    assert(fd_count() == before);
    assert(close(source) == 0 && close(sockets[0]) == 0 && close(sockets[1]) == 0);
}

static void check_mesh_mapping_offsets(void)
{
    uint32_t page = (uint32_t)sysconf(_SC_PAGESIZE),cases = 0u;
    assert(page > 0u && page <= SPARK_WEIGHTD_MESH_HOST_PAGE_BYTES && SPARK_WEIGHTD_MESH_HOST_PAGE_BYTES % page == 0u);
    for (uint32_t offset=page; offset<SPARK_WEIGHTD_MESH_HOST_PAGE_BYTES; offset+=page)
    { check_mesh_mapping(offset,0u,SPARK_WEIGHTD_MESH_REGION_BYTES,SPARK_WEIGHTD_MESH_REGION_BYTES); cases++; }
    check_mesh_mapping(0u,0u,SPARK_WEIGHTD_MESH_REGION_BYTES,SPARK_WEIGHTD_MESH_REGION_BYTES); cases++;
    for (uint32_t failure=1u; failure<=2u; failure++)
    { check_mesh_mapping(page,failure,SPARK_WEIGHTD_MESH_REGION_BYTES,SPARK_WEIGHTD_MESH_REGION_BYTES); cases++; }
    check_mesh_mapping(page,0u,SPARK_WEIGHTD_MESH_REGION_BYTES - 1u,SPARK_WEIGHTD_MESH_REGION_BYTES);
    check_mesh_mapping(page,0u,UINT64_MAX,SPARK_WEIGHTD_MESH_REGION_BYTES);
    check_mesh_mapping(page,0u,SPARK_WEIGHTD_MESH_REGION_BYTES,SPARK_WEIGHTD_MESH_REGION_BYTES - 1u);
    printf("PASS mesh mapping: %u actual mmap offsets/faults/schema cases; offset zero, final byte, shared writes, trimmed reservation, FD conservation\n",cases + 3u);
}

static void send_fds(int32_t socket_fd,int32_t source,uint32_t count)
{
	union { struct cmsghdr align; uint8_t bytes[CMSG_SPACE(65u * sizeof(int))]; } control;
	struct msghdr message = {0};
	struct iovec vector;
	struct cmsghdr *header;
	uint8_t byte = 1u;
	uint32_t i;
	vector.iov_base = &byte;
	vector.iov_len = 1u;
	message.msg_iov = &vector;
	message.msg_iovlen = 1u;
	message.msg_control = control.bytes;
	message.msg_controllen = CMSG_SPACE(count * sizeof(int));
	memset(&control,0,sizeof(control));
	header = CMSG_FIRSTHDR(&message);
	header->cmsg_level = SOL_SOCKET;
	header->cmsg_type = SCM_RIGHTS;
	header->cmsg_len = CMSG_LEN(count * sizeof(int));
	for (i=0u; i<count; i++)
		memcpy((uint8_t *)CMSG_DATA(header) + (i * sizeof(int)),&source,sizeof(source));
	assert(sendmsg(socket_fd,&message,0) == 1);
}

static void check_frame(uint32_t sent,uint32_t capacity,SparkStatus expected)
{
	int32_t sockets[2],source,fds[64];
	SparkWeightdClient client = {0};
	uint32_t before,received = 0u,i;
	uint8_t byte;
	assert(socketpair(AF_UNIX,SOCK_STREAM,0,sockets) == 0);
	source = open("/dev/null",O_RDONLY);
	assert(source >= 0);
	client.fd = sockets[0];
	before = fd_count();
	send_fds(sockets[1],source,sent);
	assert(SparkWeightdClientReadFrameWithFds(&client,&byte,1u,SparkMonotonicNs() + UINT64_C(1000000000),fds,capacity,&received) == expected);
	assert(received == (expected == SPARK_STATUS_OK ? sent : 0u));
	for (i=0u; i<received; i++)
	{
		assert((fcntl(fds[i],F_GETFD) & FD_CLOEXEC) != 0);
		assert(close(fds[i]) == 0);
	}
	if ( fd_count() != before )
		fprintf(stderr,"FD leak: sent=%u capacity=%u received=%u before=%u after=%u\n",sent,capacity,received,before,fd_count());
	assert(fd_count() == before);
	assert(close(source) == 0 && close(sockets[0]) == 0 && close(sockets[1]) == 0);
}

static void check_reported_truncation(void)
{
	union { struct cmsghdr align; uint8_t bytes[CMSG_SPACE(sizeof(int))]; } control;
	struct msghdr message = {0};
	struct cmsghdr *header;
	int32_t fd = dup(STDERR_FILENO),fds[1];
	uint32_t count = 0u;
	assert(fd >= 0);
	message.msg_control = control.bytes;
	message.msg_controllen = sizeof(control);
	message.msg_flags = MSG_CTRUNC;
	header = CMSG_FIRSTHDR(&message);
	header->cmsg_level = SOL_SOCKET;
	header->cmsg_type = SCM_RIGHTS;
	header->cmsg_len = CMSG_LEN(sizeof(int));
	memcpy(CMSG_DATA(header),&fd,sizeof(fd));
	assert(SparkWeightdReceiveFds(&message,fds,1u,&count) == SPARK_STATUS_IO_ERROR);
	assert(count == 1u && fds[0] == fd);
	assert(close(fds[0]) == 0);
}

static void check_lease_frame_shape(void)
{
	SparkWeightdIpcExportLease request = {0};
	SparkWeightdIpcExportLeaseResult response = {0},bad;
	SparkWeightdBuildHeader((uint8_t *)&request,SPARK_WEIGHTD_IPC_KIND_EXPORT_LEASE,1u);
	SparkWeightdBuildHeader((uint8_t *)&response,SPARK_WEIGHTD_IPC_KIND_EXPORT_LEASE_RESULT,1u);
	request.arena_generation = response.base.arena_generation = 2u;
	request.lease_identifier = response.lease_identifier = 3u;
	response.base.chunk_bytes = 2097152u;
	response.base.chunk_count = 3u;
	response.base.batch_count = response.lease_chunk_count = 2u;
	response.chunk_indices[1] = 2u;
	assert(SparkWeightdValidateLeaseExport(&request,&response,2u) == SPARK_STATUS_OK);
	bad = response;
	bad.chunk_indices[1] = 0u;
	assert(SparkWeightdValidateLeaseExport(&request,&bad,2u) == SPARK_STATUS_SCHEMA_ERROR);
	bad = response;
	bad.lease_identifier++;
	assert(SparkWeightdValidateLeaseExport(&request,&bad,2u) == SPARK_STATUS_SCHEMA_ERROR);
	bad = response;
	bad.base.arena_generation++;
	assert(SparkWeightdValidateLeaseExport(&request,&bad,2u) == SPARK_STATUS_SCHEMA_ERROR);
	assert(SparkWeightdValidateLeaseExport(&request,&response,1u) == SPARK_STATUS_SCHEMA_ERROR);
	bad = response;
	bad.base.batch_offset = 2u;
	assert(SparkWeightdValidateLeaseExport(&request,&bad,2u) == SPARK_STATUS_SCHEMA_ERROR);
}

static void check_short_range_reads(void)
{
	char path[] = "/tmp/weightd-short-read-XXXXXX";
	uint8_t source[512],destination[512];
	SparkWeightdArena arena = {0};
	SparkWeightdRange ranges[2] = {0};
	int fd = mkstemp(path);
	assert(fd >= 0);
	for (uint32_t i=0u; i<sizeof(source); i++)
		source[i] = (uint8_t)(i * 17u + 3u);
	assert(write(fd,source,sizeof(source)) == sizeof(source));
	for (uint32_t i=0u; i<2u; i++)
	{
		SparkCk128Context digest;
		ranges[i].offset = i * 256u;
		ranges[i].bytes = 256u;
		SparkCk128Initialize(&digest);
		SparkCk128Update(&digest,source + ranges[i].offset,256u);
		SparkCk128Finalize(&digest,ranges[i].digest);
	}
	assert(SparkWeightdDeviceOpen() == SPARK_STATUS_OK);
	arena.staging = malloc(SPARK_WEIGHTD_ARENA_STAGING_BYTES);
	arena.device_base = destination;
	assert(arena.staging != 0);
	memset(destination,0,sizeof(destination));
	read_limit = 19u;
	{
		const SparkWeightdRange *order[2] = {&ranges[1],&ranges[0]};
		SparkWeightdServer *idle = calloc(1u,sizeof(*idle));
		assert(idle != 0 && SparkWeightdPacerInitialize(&idle->pacer,0u,SparkWeightdPacerNow,SparkWeightdPacerSleepNs,0) == SPARK_STATUS_OK);
		assert(SparkWeightdLoadRanges(idle,&arena,fd,0u,order,2u) == SPARK_STATUS_OK);
		assert(memcmp(source,destination,sizeof(source)) == 0);
		ranges[1].digest[0] ^= 1u;
		order[0] = &ranges[1];
		order[1] = &ranges[0];
		assert(SparkWeightdLoadRanges(idle,&arena,fd,0u,order,2u) == SPARK_STATUS_HASH_MISMATCH);
		free(idle);
	}
	read_limit = 0u;
	SparkWeightdDirectDestroy(arena.direct[0]);
	free(arena.staging);
	assert(close(fd) == 0 && unlink(path) == 0);
}

static void check_pacer_counts_other_processes(void)
{
	int sockets[2];
	SparkWeightdServer *server = calloc(1u,sizeof(*server));
	assert(server != 0 && SparkWeightdPacerInitialize(&server->pacer,0u,SparkWeightdPacerNow,SparkWeightdPacerSleepNs,0) == SPARK_STATUS_OK);
	assert(socketpair(AF_UNIX,SOCK_STREAM,0,sockets) == 0);
	assert(SparkWeightdConnectionPeerPid(sockets[0]) == (uint64_t)getpid());
	assert(close(sockets[0]) == 0 && close(sockets[1]) == 0);
	server->dispatch_connection = 0u;
	server->connections[0].peer_pid = 100u;
	server->connections[1].peer_pid = 100u;
	atomic_store(&server->connections[1].serving_until_ns,UINT64_MAX);
	assert(SparkWeightdServerServingOther(server) == 0u);
	assert(SparkWeightdServerPace(server,UINT64_C(4194304)) == SPARK_STATUS_OK && server->pacer.refused_count == 0u);
	server->connections[2].peer_pid = 200u;
	atomic_store(&server->connections[2].serving_until_ns,UINT64_MAX);
	assert(SparkWeightdServerServingOther(server) == 1u);
	assert(SparkWeightdServerPace(server,UINT64_C(4194304)) == SPARK_STATUS_CAPACITY_EXCEEDED && server->pacer.refused_count == 1u);
	atomic_store(&server->connections[2].serving_until_ns,0u);
	server->connections[0].peer_pid = 0u;
	assert(SparkWeightdServerServingOther(server) == 1u);
	free(server);
}

static void check_exchange_timeout_poison(void)
{
	int sockets[2];
	SparkWeightdClient client = {0};
	SparkWeightdIpcHello request = {0};
	SparkWeightdIpcHelloAck response;
	assert(socketpair(AF_UNIX,SOCK_STREAM,0,sockets) == 0);
	client.fd = sockets[0];
	SparkWeightdBuildHeader((uint8_t *)&request,SPARK_WEIGHTD_IPC_KIND_HELLO,1u);
	assert(SparkWeightdClientExchange(&client,&request,sizeof(request),&response,
		sizeof(response),UINT64_C(1000000)) == SPARK_STATUS_BUSY);
	assert(client.fd == -1 && SparkWeightdClientAlive(&client) == 0u);
	assert(close(sockets[1]) == 0);
}

typedef struct ProgressServer
{
	SparkWeightdServer *server;
	volatile sig_atomic_t stop;
} ProgressServer;

typedef struct ProgressAcquire
{
	SparkWeightdClient *client;
	uint64_t generation,timeout;
	SparkStatus status;
	SparkWeightdWorkingSetResult result;
	SparkWeightdExpertKey key;
} ProgressAcquire;

static void *progress_server(void *context)
{
	ProgressServer *state = context;
	assert(SparkWeightdServerRun(state->server,&state->stop) == SPARK_STATUS_OK);
	return 0;
}

static void *progress_acquire(void *context)
{
	ProgressAcquire *state = context;
	state->status = SparkWeightdClientAcquire(state->client,state->generation,
		&state->key,1u,&state->result,state->timeout);
	return 0;
}

static void block_reads(void)
{
	pthread_mutex_lock(&read_mutex);
	read_blocked = 1u;
	read_entered = 0u;
	pthread_mutex_unlock(&read_mutex);
}

static void wait_for_read(void)
{
	struct timespec deadline;
	assert(clock_gettime(CLOCK_REALTIME,&deadline) == 0);
	deadline.tv_sec += 5;
	pthread_mutex_lock(&read_mutex);
	while (read_entered == 0u)
		assert(pthread_cond_timedwait(&read_changed,&read_mutex,&deadline) == 0);
	pthread_mutex_unlock(&read_mutex);
}

static void unblock_reads(void)
{
	pthread_mutex_lock(&read_mutex);
	read_blocked = 0u;
	pthread_cond_broadcast(&read_changed);
	pthread_mutex_unlock(&read_mutex);
}

static void check_cold_control_progress(void)
{
	char root[] = "/tmp/weightd-progress-XXXXXX",path[256],manifest_path[272],socket_path[256],wset_path[272];
	SparkWeightdServerConfig config = {0};
	SparkWeightdLazyAttachRequest request = {0};
	SparkWeightdLazyAttachResult attached;
	SparkWeightdHelloResult first_hello,next_hello;
	SparkWeightdClient *client,*probe;
	ProgressServer server = {0};
	ProgressAcquire acquire = {0};
	pthread_t server_thread,acquire_thread;
	uint8_t source[768];
	uint32_t header[4] = {SPARK_WEIGHTD_EXPERT_MANIFEST_MAGIC,2u,3u,0u};
	FILE *pack,*manifest,*recording;
	uint32_t recorded[4] = {0u,1u,0u,0u};
	assert(mkdtemp(root) != 0);
	snprintf(path,sizeof(path),"%s/pack",root);
	snprintf(manifest_path,sizeof(manifest_path),"%s.experts",path);
	snprintf(socket_path,sizeof(socket_path),"%s/socket",root);
	snprintf(wset_path,sizeof(wset_path),"%s.wset",path);
	recording = fopen(wset_path,"wb");
	assert(recording != 0 && fwrite(recorded,sizeof(uint32_t),2u,recording) == 2u);
	assert(fclose(recording) == 0);
	pack = fopen(path,"wb");
	manifest = fopen(manifest_path,"wb");
	assert(pack != 0 && manifest != 0);
	memset(source,0x5a,sizeof(source));
	assert(fwrite(source,1u,sizeof(source),pack) == sizeof(source));
	assert(fwrite(header,1u,sizeof(header),manifest) == sizeof(header));
	for (uint32_t i=0u; i<3u; i++)
	{
		uint8_t record[48] = {0},digest[16];
		uint64_t offset = i * 256u,bytes = 256u;
		SparkCk128Context ck;
		SparkCk128Initialize(&ck);
		SparkCk128Update(&ck,source + offset,(size_t)bytes);
		SparkCk128Finalize(&ck,digest);
		memcpy(record + 4u,&i,sizeof(i));
		memcpy(record + 16u,&offset,sizeof(offset));
		memcpy(record + 24u,&bytes,sizeof(bytes));
		memcpy(record + 32u,digest,sizeof(digest));
		assert(fwrite(record,1u,sizeof(record),manifest) == sizeof(record));
	}
	assert(fclose(pack) == 0 && fclose(manifest) == 0);
	config.socket_path = socket_path;
	if (access(SPARK_WEIGHTD_MEMINFO_PATH,R_OK) != 0)
	{
		static char meminfo_path[96];
		FILE *mf;
		snprintf(meminfo_path,sizeof(meminfo_path),"/tmp/spark_fd_frames_meminfo_%ld",(long)getpid());
		mf = fopen(meminfo_path,"w");
		assert(mf != 0 && fprintf(mf,"MemTotal: 134217728 kB\nMemAvailable: 134217728 kB\n") > 0 && fclose(mf) == 0);
		config.meminfo_path = meminfo_path;
	}
	config.device_bytes_max = UINT64_C(8388608);
	assert(SparkWeightdServerCreate(&config,&server.server) == SPARK_STATUS_OK);
	assert(pthread_create(&server_thread,0,progress_server,&server) == 0);
	assert(SparkWeightdClientConnect(socket_path,&client,&first_hello) == SPARK_STATUS_OK);
	request.identity.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
	request.identity.arena_bytes = sizeof(source);
	memcpy(request.identity.model,"control-progress",17u);
	assert(SparkSha256File(path,request.identity.pack_sha256) == SPARK_STATUS_OK);
	snprintf(request.pack_path,sizeof(request.pack_path),"%s",path);
	request.expert_pool_bytes = UINT64_C(2097152);
	for (uint32_t bytes=0u; bytes<=8u; bytes+=4u)
	{
		uint32_t invalid[2] = {0u,99u};
		recording = fopen(wset_path,"wb");
		assert(recording != 0 && fwrite(invalid,1u,bytes,recording) == bytes);
		assert(fclose(recording) == 0);
		assert(SparkWeightdClientAttachLazy(client,&request,&attached,UINT64_C(1000000000)) == SPARK_STATUS_SCHEMA_ERROR);
		assert(attached.arena_count == 0u && attached.resident_bytes == 0u);
	}
	recording = fopen(wset_path,"wb");
	assert(recording != 0 && fwrite(recorded,sizeof(uint32_t),2u,recording) == 2u);
	assert(fclose(recording) == 0);
	spark_stub_cuda_fail_alloc_after(3u);
	assert(SparkWeightdClientAttachLazy(client,&request,&attached,UINT64_C(1000000000)) == SPARK_STATUS_CAPACITY_EXCEEDED);
	assert(attached.arena_count == 0u && attached.resident_bytes == 0u);
	assert(SparkWeightdClientAttachLazy(client,&request,&attached,UINT64_C(1000000000)) == SPARK_STATUS_OK);
	assert(attached.pool_fd >= 0 && close(attached.pool_fd) == 0);
	assert(server.server->arenas[0].recorded_count == 1u);
	assert(server.server->arenas[0].recorded_keys[0] == UINT64_C(1));
	acquire.client = client;
	acquire.generation = attached.arena_generation;
	acquire.timeout = UINT64_C(5000000000);
	block_reads();
	assert(pthread_create(&acquire_thread,0,progress_acquire,&acquire) == 0);
	wait_for_read();
	assert(SparkWeightdClientConnect(socket_path,&probe,&next_hello) == SPARK_STATUS_OK);
	assert(next_hello.daemon_generation == first_hello.daemon_generation);
	assert(SparkWeightdClientMeshWrite(probe,0u,0u,0u,8u,UINT64_C(100000000)) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkWeightdClientMeshBroadcast(probe,1u,0u,0u,8u,1u,0u,UINT64_C(100000000)) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkWeightdClientAlive(probe) != 0u);
	assert(read_blocked != 0u);
	SparkWeightdClientClose(probe);
	for (uint32_t i=0u; i<SPARK_WEIGHTD_CONNECTION_COUNT_MAX + 16u; i++)
	{
		assert(SparkWeightdClientConnect(socket_path,&probe,0) == SPARK_STATUS_OK);
		SparkWeightdClientClose(probe);
	}
	assert(read_blocked != 0u);
	unblock_reads();
	assert(pthread_join(acquire_thread,0) == 0 && acquire.status == SPARK_STATUS_OK);
	assert(memcmp((void *)(uintptr_t)attached.device_handle,source,256u) == 0);
	assert(SparkWeightdClientRelease(client,attached.arena_generation,
		acquire.result.lease_identifier,&acquire.result,UINT64_C(1000000000)) == SPARK_STATUS_OK);
	recording = fopen(wset_path,"rb");
	assert(recording != 0 && fread(recorded,sizeof(uint32_t),4u,recording) == 4u);
	assert(fgetc(recording) == EOF && !ferror(recording) && fclose(recording) == 0);
	assert(recorded[0] == 0u && recorded[1] == 1u && recorded[2] == 0u && recorded[3] == 0u);
	acquire.key.expert = 1u;
	acquire.timeout = UINT64_C(50000000);
	block_reads();
	assert(pthread_create(&acquire_thread,0,progress_acquire,&acquire) == 0);
	wait_for_read();
	assert(pthread_join(acquire_thread,0) == 0 && acquire.status == SPARK_STATUS_BUSY);
	assert(SparkWeightdClientAlive(client) == 0u);
	unblock_reads();
	SparkWeightdClientClose(client);
	assert(SparkWeightdClientConnect(socket_path,&probe,0) == SPARK_STATUS_OK);
	assert(SparkWeightdClientAttachLazy(probe,&request,&attached,UINT64_C(1000000000)) == SPARK_STATUS_OK);
	assert(attached.pool_fd >= 0 && close(attached.pool_fd) == 0);
	assert(SparkWeightdClientAcquire(probe,attached.arena_generation,&acquire.key,1u,
		&acquire.result,UINT64_C(1000000000)) == SPARK_STATUS_OK);
	assert(SparkWeightdClientRelease(probe,attached.arena_generation,
		acquire.result.lease_identifier,&acquire.result,UINT64_C(1000000000)) == SPARK_STATUS_OK);
	acquire.key.expert = 2u;
	__atomic_store_n(&fail_record_rename,1u,__ATOMIC_SEQ_CST);
	assert(SparkWeightdClientAcquire(probe,attached.arena_generation,&acquire.key,1u,
		&acquire.result,UINT64_C(1000000000)) == SPARK_STATUS_IO_ERROR);
	assert(acquire.result.status == SPARK_STATUS_IO_ERROR && acquire.result.lease_identifier == 0u);
	assert(server.server->arenas[0].recorded_count == 2u);
	for (uint32_t i=0u; i<SPARK_WEIGHTD_LEASE_COUNT_MAX; i++)
		assert(server.server->arenas[0].leases->leases[i].count == 0u);
	for (uint32_t i=0u; i<server.server->arenas[0].manifest.group_count; i++)
		assert(server.server->arenas[0].leases->pins[i] == 0u);
	recording = fopen(wset_path,"rb");
	assert(recording != 0 && fread(recorded,sizeof(uint32_t),4u,recording) == 4u);
	assert(fgetc(recording) == EOF && !ferror(recording) && fclose(recording) == 0);
	assert(recorded[0] == 0u && recorded[1] == 1u && recorded[2] == 0u && recorded[3] == 0u);
	__atomic_store_n(&fail_record_rename,0u,__ATOMIC_SEQ_CST);
	assert(SparkWeightdClientAcquire(probe,attached.arena_generation,&acquire.key,1u,
		&acquire.result,UINT64_C(1000000000)) == SPARK_STATUS_OK);
	assert(server.server->arenas[0].recorded_count == 3u);
	assert(SparkWeightdClientRelease(probe,attached.arena_generation,
		acquire.result.lease_identifier,&acquire.result,UINT64_C(1000000000)) == SPARK_STATUS_OK);
	SparkWeightdClientClose(probe);
	__atomic_store_n(&server.stop,1,__ATOMIC_SEQ_CST);
	assert(pthread_join(server_thread,0) == 0);
	SparkWeightdServerDestroy(server.server);
	{
		char verified[sizeof(path) + sizeof(SPARK_WEIGHTD_RECEIPT_SUFFIX)];
		assert(snprintf(verified,sizeof(verified),"%s%s",path,SPARK_WEIGHTD_RECEIPT_SUFFIX) > 0);
		(void)unlink(verified);
	}
	if (config.meminfo_path != 0)
		(void)unlink(config.meminfo_path);
	assert(unlink(path) == 0 && unlink(manifest_path) == 0 && unlink(wset_path) == 0 && rmdir(root) == 0);
}

static void check_pipelined_request_closes(uint32_t requests)
{
    SparkWeightdServer *server = calloc(1u,sizeof(*server));
    SparkWeightdConnection *connection;
    uint8_t frames[2u * SPARK_WEIGHTD_IPC_HEADER_BYTES];
    int32_t pair[2];
    assert(server != 0);
    assert(socketpair(AF_UNIX,SOCK_STREAM,0,pair) == 0);
    assert(fcntl(pair[0],F_SETFL,fcntl(pair[0],F_GETFL) | O_NONBLOCK) == 0);
    connection = &server->connections[0];
    connection->fd = pair[0];
    connection->state = SPARK_WEIGHTD_CONNECTION_OPEN;
    SparkWeightdBuildHeader(frames,SPARK_WEIGHTD_IPC_KIND_HELLO,1u);
    SparkWeightdBuildHeader(frames + SPARK_WEIGHTD_IPC_HEADER_BYTES,SPARK_WEIGHTD_IPC_KIND_HELLO,2u);
    assert(write(pair[1],frames,(size_t)requests * SPARK_WEIGHTD_IPC_HEADER_BYTES) == (ssize_t)(requests * SPARK_WEIGHTD_IPC_HEADER_BYTES));
    SparkWeightdServerHandleReadable(server,connection);
    if ( requests == 1u )
        assert(connection->state == SPARK_WEIGHTD_CONNECTION_OPEN && connection->response_bytes != 0u);
    else
        assert(connection->state == SPARK_WEIGHTD_CONNECTION_CLOSED && connection->response_bytes == 0u);
    (void)close(pair[0]);
    (void)close(pair[1]);
    free(server);
}

static void check_acquire_budget_no_victim(void)
{
    SparkWeightdServer *server = calloc(1u,sizeof(*server));
    SparkWeightdArena *holder,*target;
    SparkWeightdRangeGroup group = {0u,0u,0u,1u};
    SparkWeightdRange range = {.offset = UINT64_C(2097152), .bytes = UINT64_C(524288)};
    SparkWeightdExpertEntry expert = {0};
    SparkWeightdLeaseTable leases = {0};
    uint32_t pins[1] = {1u};
    void *handles[3] = {(void *)(uintptr_t)1u,0,0};
    uint8_t needed[3] = {0};
    TestStderrCapture capture;
    SparkStatus status;
    char *text;
    assert(server != 0);
    server->config.device_bytes_max = UINT64_C(6291456);
    server->arena_count = 2u;
    server->resident_bytes = UINT64_C(6291456);
    holder = &server->arenas[0];
    snprintf(holder->identity.model,sizeof(holder->identity.model),"holder-arena");
    holder->identity.arena_bytes = UINT64_C(4194304);
    holder->generation = 1u;
    holder->refcount = 1u;
    target = &server->arenas[1];
    snprintf(target->identity.model,sizeof(target->identity.model),"target-arena");
    target->identity.arena_bytes = UINT64_C(6291456);
    target->generation = 2u;
    target->refcount = 1u;
    target->lazy = 1u;
    target->chunk_bytes = UINT64_C(2097152);
    target->chunk_count = 3u;
    target->chunk_handles = handles;
    target->needed_chunks = needed;
    target->expert_pool_bytes = UINT64_C(4194304);
    target->preload_chunk_bytes = UINT64_C(2097152);
    target->pool_committed_bytes = UINT64_C(2097152);
    target->manifest.groups = &group;
    target->manifest.group_count = 1u;
    target->manifest.ranges = &range;
    target->manifest.range_count = 1u;
    target->experts = &expert;
    leases.pins = pins;
    target->leases = &leases;
    TestStderrCaptureBegin(&capture);
    status = SparkWeightdAcquireBudget(server,target);
    text = TestStderrCaptureEnd(&capture);
    assert(status == SPARK_STATUS_CAPACITY_EXCEEDED);
    assert(strstr(text,"weightd acquire refused (no_victim)") != 0);
    assert(strstr(text,"[holder-arena gen=1 ref=1 bytes=4194304]") != 0);
    assert(strstr(text,"[target-arena gen=2 ref=1 bytes=2097152]") != 0);
    free(text);
    free(server);
}

static void check_spine_spans_and_kv_pool_minimum_chunks(void)
{
    SparkWeightdManifest manifest = {0};
    SparkWeightdSpan zero_span = {.offset = 0u, .bytes = 0u}, wrap_span = {.offset = UINT64_MAX - 15u, .bytes = 16u};
    SparkWeightdSpan overlap_spans[2] = {{.offset = 64u, .bytes = 64u}, {.offset = 96u, .bytes = 32u}};
    SparkWeightdSpan valid_spans[2] = {{.offset = 0u, .bytes = 64u}, {.offset = 128u, .bytes = 64u}};
    SparkWeightdServer *server = calloc(1u, sizeof(*server));
    SparkWeightdVerifySink sink = {0};
    SparkWeightdArena arena = {0};
    SparkWeightdIpcKvPoolAttach kv_req = {0};
    uint8_t dummy_dev[256] = {0}, dummy_src[16] = {0};
    uint32_t slot = 99u, fds_before;
    assert(server != 0 && SparkWeightdPacerInitialize(&server->pacer, 0u, SparkWeightdPacerNow, SparkWeightdPacerSleepNs, 0) == SPARK_STATUS_OK);
    server->config.device_bytes_max = UINT64_C(33554432);
    server->config.kv_reserve_bytes = UINT64_C(16777216);

    manifest.spine = &zero_span; manifest.spine_count = 1u;
    assert(SparkWeightdSpineSpansValid(&manifest, 256u) == 0);
    manifest.spine = &wrap_span;
    assert(SparkWeightdSpineSpansValid(&manifest, 0u) == 0);
    manifest.spine = overlap_spans; manifest.spine_count = 2u;
    assert(SparkWeightdSpineSpansValid(&manifest, 256u) == 0);
    manifest.spine = valid_spans;
    assert(SparkWeightdSpineSpansValid(&manifest, 160u) == 0);
    assert(SparkWeightdSpineSpansValid(&manifest, 256u) == 1);

    sink.server = server; sink.device = dummy_dev;
    assert(SparkWeightdVerifySinkWrite(&sink, dummy_src, UINT64_MAX - 7u, 8u) == SPARK_STATUS_INVALID_ARGUMENT);
    manifest.spine = &wrap_span; manifest.spine_count = 1u; sink.spine_manifest = &manifest;
    assert(SparkWeightdVerifySinkWrite(&sink, dummy_src, 0u, 8u) == SPARK_STATUS_PARSE_ERROR);

    arena.manifest.spine = valid_spans; arena.manifest.spine_count = 2u;
    arena.chunk_bytes = 0u; arena.chunk_count = 1u;
    assert(SparkWeightdPreloadSpine(server, &arena, -1) == SPARK_STATUS_PARSE_ERROR);
    arena.chunk_bytes = 128u; arena.chunk_count = 1u;
    assert(SparkWeightdPreloadSpine(server, &arena, -1) == SPARK_STATUS_PARSE_ERROR);

    memset(kv_req.key, 0x5Au, sizeof(kv_req.key));
    snprintf(kv_req.label, sizeof(kv_req.label), "wave7-kv-short");
    kv_req.chunk_bytes = UINT64_C(2097152);
    kv_req.minimum_bytes = UINT64_C(4194304);
    kv_req.device_bytes = UINT64_C(6291456);
    kv_req.metadata_bytes = 4096u;
    fds_before = fd_count();
    assert(SparkWeightdKvPoolCreate(server, &kv_req, &slot) == SPARK_STATUS_CAPACITY_EXCEEDED);
    assert(server->kv_pool_count == 0u && server->kv_pools[0].generation == 0u && fd_count() == fds_before);
    snprintf(server->meminfo_path, sizeof(server->meminfo_path), "/tmp/spark_w7_meminfo_%ld", (long)getpid());
    {
        FILE *mf = fopen(server->meminfo_path, "w");
        assert(mf != 0 && fprintf(mf, "MemTotal: 134217728 kB\nMemAvailable: 134217728 kB\n") > 0 && fclose(mf) == 0);
    }
    server->config.meminfo_path = server->meminfo_path;
    server->kv_margin_bytes = SparkWeightdKvMemoryMargin(UINT64_C(134217728) * 1024u);
    spark_stub_cuda_fail_alloc_after(2u);
    assert(SparkWeightdKvPoolCreate(server, &kv_req, &slot) == SPARK_STATUS_CAPACITY_EXCEEDED);
    assert(server->kv_pool_count == 0u && server->kv_pools[0].generation == 0u && fd_count() == fds_before);
    spark_stub_cuda_fail_alloc_after(0u);
    assert(SparkWeightdKvPoolCreate(server, &kv_req, &slot) == SPARK_STATUS_OK && slot == 0u);
    assert(server->kv_pools[0].chunk_capacity == 3u && server->kv_pools[0].chunk_count == 2u && server->kv_pools[0].wanted_chunks == 0u);
    SparkWeightdKvPoolRelease(server, 0u, "test_done");
    (void)unlink(server->meminfo_path);
    assert(fd_count() == fds_before);
    free(server);
}

static void check_rw05_spine_direct_chunks_and_rw09_staged_fds(void)
{
    SparkWeightdServer *server = calloc(1u, sizeof(*server));
    SparkWeightdSpan spine_span = {.offset = 0u, .bytes = UINT64_C(2097152)};
    SparkWeightdArena *arena;
    SparkWeightdConnection *conn;
    int pair[2], staged;
    uint32_t before;
    assert(server != 0 && SparkWeightdPacerInitialize(&server->pacer, 0u, SparkWeightdPacerNow, SparkWeightdPacerSleepNs, 0) == SPARK_STATUS_OK);
    server->config.device_bytes_max = UINT64_C(33554432);
    snprintf(server->meminfo_path, sizeof(server->meminfo_path), "/tmp/spark_rw05_meminfo_%ld", (long)getpid());
    {
        FILE *mf = fopen(server->meminfo_path, "w");
        assert(mf != 0 && fprintf(mf, "MemTotal: 134217728 kB\nMemAvailable: 134217728 kB\n") > 0 && fclose(mf) == 0);
    }
    server->config.meminfo_path = server->meminfo_path;
    arena = &server->arenas[0];
    server->arena_count = 1u;
    snprintf(arena->identity.model, sizeof(arena->identity.model), "rw05-moe");
    arena->identity.arena_bytes = UINT64_C(6291456);
    arena->lazy = 1u;
    arena->refcount = 1u;
    arena->generation = 1u;
    arena->expert_pool_bytes = UINT64_C(4194304);
    assert(wd_vmm_reserve_alloc(arena->identity.arena_bytes, arena, 1u) == SPARK_STATUS_OK);
    arena->created_chunks = calloc(arena->chunk_count, 1u);
    assert(arena->created_chunks != 0);
    assert(wd_slots_create(server, arena) == SPARK_STATUS_OK);
    assert(arena->slot_count == 2u && arena->free_slot_count == 2u && server->resident_bytes == UINT64_C(4194304));
    arena->manifest.spine = &spine_span;
    arena->manifest.spine_count = 1u;
    assert(wd_ensure_spine_chunks(server, arena) == SPARK_STATUS_OK);
    assert(arena->free_slot_count == 2u && arena->chunk_handles[0] != 0 && arena->chunk_slots[0] == SPARK_WEIGHTD_SLOT_NONE);
    arena->preload_chunk_bytes = arena->pool_committed_bytes -
        (arena->slot_handles ? (uint64_t)(arena->live_slot_count - arena->free_slot_count) * arena->chunk_bytes : 0u);
    assert(arena->preload_chunk_bytes == UINT64_C(2097152));
    assert(wd_arena_full_bytes(arena) == UINT64_C(6291456));
    assert(wd_arena_resident_bytes(arena) == UINT64_C(6291456) && server->resident_bytes == UINT64_C(6291456));
    assert(wd_free_chunk(server, arena, 0u) == SPARK_STATUS_OK && arena->chunk_handles[0] != 0 && arena->failure_status == SPARK_STATUS_OK);
    arena->manifest.spine = 0;
    arena->manifest.spine_count = 0u;
    wd_free_arena_slot(server, 0u);
    assert(server->arena_count == 0u && server->resident_bytes == 0u);

    before = fd_count();
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    assert(close(pair[1]) == 0);
    conn = &server->connections[0];
    conn->fd = pair[0];
    conn->state = SPARK_WEIGHTD_CONNECTION_OPEN;
    conn->response_bytes = 16u;
    staged = open("/dev/null", O_RDONLY);
    assert(staged >= 0);
    conn->response_fds[0] = staged;
    conn->response_fd_count = 1u;
    atomic_store_explicit(&server->dispatch_state, 1u, memory_order_release);
    server->dispatch_connection = 1u;
    conn->lane_mask = 1u;
    assert(wd_srv_flush_resp(conn) == SPARK_STATUS_IO_ERROR);
    assert(conn->response_fd_count == 0u);
    staged = open("/dev/null", O_RDONLY);
    assert(staged >= 0);
    conn->response_fds[0] = staged;
    conn->response_fd_count = 1u;
    wd_mark_conn_closed(conn);
    assert(conn->state == SPARK_WEIGHTD_CONNECTION_CLOSED && conn->response_fd_count == 0u);
    assert(SparkWeightdServerClosable(server, 0u) == 0u);
    assert(close(pair[0]) == 0);
    assert(fd_count() == before);
    (void)remove(server->meminfo_path);
    free(server);
}

static void check_rw05_ceiling_and_shared_spine_chunk(void)
{
    SparkWeightdServer *srv = calloc(1u, sizeof(*srv));
    assert(srv != 0);
    srv->config.device_bytes_max = 1024u;
    srv->config.kv_reserve_bytes = 4096u;
    assert(wd_arena_ceiling(srv) == 0u);
    srv->arenas[0].lazy = 1u;
    srv->arenas[0].refcount = 1u;
    srv->arenas[0].preload_chunk_bytes = UINT64_MAX - 8u;
    srv->arenas[0].expert_pool_bytes = 64u;
    srv->arena_count = 1u;
    uint64_t budget = 0u;
    assert(wd_attached_arena_budget(srv, &budget) == 1u && budget == UINT64_MAX);
    uint32_t next_c = 0u;
    void *handles[2] = {0, 0};
    srv->arenas[0].chunk_bytes = 4096u;
    srv->arenas[0].chunk_count = 2u;
    srv->arenas[0].chunk_handles = handles;
    SparkWeightdSpan s0 = {.offset = 0u, .bytes = 1024u}, s1 = {.offset = 2048u, .bytes = 1024u};
    assert(wd_count_spine_missing(&srv->arenas[0], &s0, &next_c) == 4096u);
    assert(wd_count_spine_missing(&srv->arenas[0], &s1, &next_c) == 0u);
    assert(wd_arena_chunk_ensure(srv, &srv->arenas[0], 2u, 2u) == SPARK_STATUS_INVALID_ARGUMENT);
    srv->arenas[0].chunk_handles = 0;
    srv->resident_bytes = 16u;
    srv->arenas[0].preload_chunk_bytes = 0u;
    srv->arenas[0].expert_pool_bytes = 0u;
    srv->arenas[0].pool_committed_bytes = 64u;
    wd_free_arena_slot(srv, 0u);
    assert(srv->resident_bytes == 0u);
    free(srv);
}

int main(void)
{
    check_rw05_ceiling_and_shared_spine_chunk();
    check_rw05_spine_direct_chunks_and_rw09_staged_fds();
    check_spine_spans_and_kv_pool_minimum_chunks();
    check_acquire_budget_no_victim();
    check_lane_close_waits_for_dispatch();
    check_pipelined_request_closes(1u);
    check_pipelined_request_closes(2u);
    check_mesh_range_needs_one_lane();
    check_mesh_only_dispatch();
    check_mesh_only_map(1u,SPARK_STATUS_OK,0u);
    check_mesh_only_map(0u,SPARK_STATUS_BUSY,0u);
    check_mesh_only_map(0u,SPARK_STATUS_OK,0u);
    check_mesh_only_map(2u,SPARK_STATUS_OK,0u);
    check_mesh_only_map(1u,SPARK_STATUS_BUSY,0u);
    for (uint32_t corrupt=1u; corrupt<=3u; corrupt++) check_mesh_only_map(1u,SPARK_STATUS_OK,corrupt);
	check_mesh_mapping_offsets();
	check_frame(2u,2u,SPARK_STATUS_OK);
	check_frame(64u,64u,SPARK_STATUS_OK);
	check_frame(2u,1u,SPARK_STATUS_IO_ERROR);
	check_frame(65u,64u,SPARK_STATUS_IO_ERROR);
	check_reported_truncation();
	check_lease_frame_shape();
	check_short_range_reads();
	check_pacer_counts_other_processes();
	check_exchange_timeout_poison();
	check_cold_control_progress();
	puts("PASS FD frames and cold progress: a connection with an active mesh lane is closed only while no dispatch runs, short reads, failed exchange isolation, concurrent HELLO, orphan cleanup, and loads paced only beside another process");
	return(0);
}
