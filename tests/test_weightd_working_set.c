#include <assert.h>
#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "cuda.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_ck128.h"
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_weightd_map.h"
#include "sparkpipe/spark_weightd_spine.h"
#include "sparkpipe/spark_weightd_device.h"
#include "sparkpipe/spark_weightd_receipt.h"
#include "sparkpipe/spark_weightd_lazy_pack.h"
#include "sparkpipe/spark_sha256.h"
#include "tests/test_stderr_capture.h"

#define CHUNK (2u * 1024u * 1024u)
#define TIMEOUT UINT64_C(10000000000)

void spark_stub_cuda_event_pending(uint32_t pending);
void spark_stub_cuda_event_record_failure(uint32_t failure);
void spark_stub_cuda_fail_import_after(uint32_t calls);
void spark_stub_cuda_fail_next_unmap(void);
void spark_stub_cuda_fail_event_destroy_after(uint32_t calls);
void spark_stub_cuda_set_import_delay(uint32_t delay);
void spark_stub_cuda_set_map_delay(uint32_t delay);
void spark_stub_cuda_fail_next_alloc(void);
void spark_stub_cuda_fail_alloc_after(uint32_t calls);
void spark_stub_cuda_fail_export_after(uint32_t calls);
uint32_t spark_stub_cuda_outstanding_allocs(void);
uint32_t spark_stub_cuda_map_calls(void);
uint32_t spark_stub_cuda_unmap_calls(void);

typedef struct TestServer
{
	SparkWeightdServer *server;
	volatile sig_atomic_t stop;
} TestServer;

static void *run_server(void *data)
{
	TestServer *state = data;
	assert(SparkWeightdServerRun(state->server,&state->stop) == SPARK_STATUS_OK);
	return(0);
}

#define PACK_BYTES ((3u * CHUNK) + 512u)

static uint64_t range_offset(uint32_t expert,uint32_t kind)
{
	if ( expert < 2u )
		return(((kind / 2u) * CHUNK) + (expert * 256u) + ((kind % 2u) * 64u));
	return((3u * CHUNK) + ((expert - 2u) * 256u) + (kind * 64u));
}

static void write_range(FILE *pack,FILE *manifest,uint32_t expert,uint32_t kind,uint64_t offset)
{
	uint8_t record[48] = {0},data[64],digest[16];
	uint64_t bytes = sizeof(data);
	SparkCk128Context ck;
	memset(data,(int32_t)(1u + (expert * 4u) + kind),sizeof(data));
	assert(fseek(pack,(long)offset,SEEK_SET) == 0);
	assert(fwrite(data,1u,sizeof(data),pack) == sizeof(data));
	SparkCk128Initialize(&ck);
	SparkCk128Update(&ck,data,sizeof(data));
	SparkCk128Finalize(&ck,digest);
	if ( expert == 3u && kind == 3u )
		digest[0] ^= 1u;
	memcpy(record + 4u,&expert,4u);
	memcpy(record + 8u,&kind,4u);
	memcpy(record + 16u,&offset,8u);
	memcpy(record + 24u,&bytes,8u);
	memcpy(record + 32u,digest,16u);
	assert(fwrite(record,1u,sizeof(record),manifest) == sizeof(record));
}

static void write_fixture(const char *path,const char *manifest_path)
{
	FILE *pack = fopen(path,"wb"),*manifest = fopen(manifest_path,"wb");
	uint32_t header[4] = {SPARK_WEIGHTD_EXPERT_MANIFEST_MAGIC,2u,16u,0u};
	uint32_t expert,kind;
	assert(pack != 0 && manifest != 0);
	assert(ftruncate(fileno(pack),PACK_BYTES) == 0);
	assert(fwrite(header,1u,sizeof(header),manifest) == sizeof(header));
	for (expert=0u; expert<4u; expert++)
		for (kind=0u; kind<4u; kind++)
			write_range(pack,manifest,expert,kind,range_offset(expert,kind));
	assert(fclose(pack) == 0);
	assert(fclose(manifest) == 0);
}

static SparkStatus count_paced(void *context,uint64_t bytes)
{
	uint64_t *paced = context;
	*paced += bytes;
	return(SPARK_STATUS_OK);
}

static SparkStatus refuse_paced(void *context,uint64_t bytes)
{
	(void)context;
	(void)bytes;
	return(SPARK_STATUS_CAPACITY_EXCEEDED);
}

static void check_spine_preload(const char *path,const char *manifest_path)
{
	SparkWeightdManifest manifest;
	uint8_t *device;
	uint64_t i,j,cursor = 0u,paced = 0u;
	uint8_t value = 77u;
	int32_t fd = open(path,O_RDWR);
	assert(fd >= 0);
	assert(pwrite(fd,&value,1u,700) == 1);
	assert(SparkWeightdManifestLoad(manifest_path,PACK_BYTES,&manifest) == SPARK_STATUS_OK);
	assert(manifest.spine_bytes != 0u);
	for (i=0u; i<manifest.spine_count; i++)
		manifest.spine[i].compact_offset = 0u;
	device = malloc((size_t)PACK_BYTES);
	assert(device != 0);
	memset(device,0xa5,(size_t)PACK_BYTES);
	assert(SparkWeightdSpinePreload(fd,&manifest,device,refuse_paced,0) == SPARK_STATUS_CAPACITY_EXCEEDED);
	assert(device[manifest.spine[0].offset] == 0xa5);
	assert(SparkWeightdSpinePreload(-1,&manifest,device,count_paced,&paced) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkWeightdSpinePreload(fd,&manifest,device,0,0) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(lseek(fd,456,SEEK_SET) == 456);
	assert(SparkWeightdSpinePreload(fd,&manifest,device,count_paced,&paced) == SPARK_STATUS_OK);
	assert(lseek(fd,0,SEEK_CUR) == 456);
	assert(paced >= manifest.spine_bytes);
	for (i=0u; i<manifest.spine_count; i++)
	{
		for (j=cursor; j<manifest.spine[i].offset; j++)
			assert(device[j] == 0xa5);
		cursor = (manifest.spine[i].offset + manifest.spine[i].bytes);
		for (j=manifest.spine[i].offset; j<cursor; j++)
			assert(device[j] == (j == 700u ? 77u : 0u));
	}
	for (j=cursor; j<PACK_BYTES; j++)
		assert(device[j] == 0xa5);
	value = 0u;
	assert(pwrite(fd,&value,1u,700) == 1);
	free(device);
	SparkWeightdManifestDestroy(&manifest);
	assert(close(fd) == 0);
}

static void check_spine_load(const char *path,const char *manifest_path)
{
	SparkWeightdManifest manifest;
	char digest[SPARK_SHA256_HEX_BYTES];
	uint8_t *destination,value = 255u;
	uint64_t i,j,cursor = 0u;
	int32_t fd = open(path,O_RDWR);
	assert(fd >= 0);
	assert(pwrite(fd,&value,1u,512) == 1);
	assert(SparkWeightdManifestLoad(manifest_path,PACK_BYTES,&manifest) == SPARK_STATUS_OK);
	assert(SparkSha256File(path,digest) == SPARK_STATUS_OK);
	assert(posix_memalign((void **)&destination,256u,(size_t)manifest.spine_allocation_bytes) == 0);
	memset(destination,0xa5,(size_t)manifest.spine_allocation_bytes);
	assert(SparkWeightdSpineLoad(path,fd,&manifest,PACK_BYTES,digest,destination,manifest.spine_allocation_bytes - 1u) == SPARK_STATUS_CAPACITY_EXCEEDED);
	assert(destination[0] == 0xa5);
	assert(lseek(fd,123,SEEK_SET) == 123);
	assert(SparkWeightdSpineLoad(path,fd,&manifest,PACK_BYTES,digest,destination,manifest.spine_allocation_bytes) == SPARK_STATUS_OK);
	assert(lseek(fd,0,SEEK_CUR) == 123);
	for (i=0u; i<manifest.spine_count; i++)
	{
		for (j=cursor; j<manifest.spine[i].compact_offset; j++)
			assert(destination[j] == 0xa5);
		cursor = (manifest.spine[i].compact_offset + manifest.spine[i].bytes);
		for (j=manifest.spine[i].compact_offset; j<cursor; j++)
			assert(destination[j] == ((manifest.spine[i].offset + j - manifest.spine[i].compact_offset) == 512u ? 255u : 0u));
	}
	{
		char receipt_path[512];
		SparkWeightdReceipt first,second;
		assert(snprintf(receipt_path,sizeof(receipt_path),"%s.verified",path) > 0);
		assert(SparkWeightdReceiptLoad(receipt_path,&first) == SPARK_STATUS_NOT_FOUND);
		usleep(1100000);
		assert(SparkWeightdSpineLoad(path,fd,&manifest,PACK_BYTES,digest,destination,manifest.spine_allocation_bytes) == SPARK_STATUS_OK);
		assert(SparkWeightdReceiptLoad(receipt_path,&first) == SPARK_STATUS_OK);
		assert(strcmp(first.sha256,digest) == 0 && first.ck128[0] != 0 && strncmp(first.verifier,"client ",7u) == 0);
		memset(destination,0xa5,(size_t)manifest.spine_allocation_bytes);
		assert(SparkWeightdSpineLoad(path,fd,&manifest,PACK_BYTES,digest,destination,manifest.spine_allocation_bytes) == SPARK_STATUS_OK);
		assert(SparkWeightdReceiptLoad(receipt_path,&second) == SPARK_STATUS_OK);
		assert(second.verified_unix_ns == first.verified_unix_ns);
		cursor = 0u;
		for (i=0u; i<manifest.spine_count; i++)
		{
			for (j=cursor; j<manifest.spine[i].compact_offset; j++)
				assert(destination[j] == 0xa5);
			cursor = (manifest.spine[i].compact_offset + manifest.spine[i].bytes);
			for (j=manifest.spine[i].compact_offset; j<cursor; j++)
				assert(destination[j] == ((manifest.spine[i].offset + j - manifest.spine[i].compact_offset) == 512u ? 255u : 0u));
		}
		{
			FILE *file = fopen(receipt_path,"r+b");
			assert(file != 0);
			assert(fseek(file,40L,SEEK_SET) == 0);
			assert(fputc('9',file) != EOF);
			assert(fclose(file) == 0);
		}
		assert(SparkWeightdReceiptLoad(receipt_path,&second) == SPARK_STATUS_PARSE_ERROR);
		assert(SparkWeightdSpineLoad(path,fd,&manifest,PACK_BYTES,digest,destination,manifest.spine_allocation_bytes) == SPARK_STATUS_OK);
		assert(SparkWeightdReceiptLoad(receipt_path,&second) == SPARK_STATUS_OK);
		assert(second.verified_unix_ns > first.verified_unix_ns);
		assert(SparkWeightdSpineLoad(path,fd,&manifest,PACK_BYTES,"0000000000000000000000000000000000000000000000000000000000000000",destination,manifest.spine_allocation_bytes) == SPARK_STATUS_HASH_MISMATCH);
	}
	// Changing an expert byte must invalidate the whole-pack identity too.
	assert(pwrite(fd,&value,1u,0) == 1);
	assert(SparkWeightdSpineLoad(path,fd,&manifest,PACK_BYTES,digest,destination,manifest.spine_allocation_bytes) == SPARK_STATUS_HASH_MISMATCH);
	value = 1u;
	assert(pwrite(fd,&value,1u,0) == 1);
	free(destination);
	SparkWeightdManifestDestroy(&manifest);
	assert(close(fd) == 0);
}

static uint64_t attach_config(SparkWeightdClient *client,const char *path,uint64_t arena_bytes,uint32_t pool,uint32_t experts,uint64_t *base)
{
	SparkWeightdLazyAttachRequest request = {0};
	SparkWeightdLazyAttachResult result;
	request.identity.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
	request.identity.arena_bytes = arena_bytes;
	memcpy(request.identity.model,"working-set-test",17u);
	assert(SparkSha256File(path,request.identity.pack_sha256) == SPARK_STATUS_OK);
	assert(SparkWeightdIdentityPrepare(&request.identity) == SPARK_STATUS_OK);
	snprintf(request.pack_path,sizeof(request.pack_path),"%s",path);
	request.expert_pool_bytes = (pool * CHUNK);
	assert(SparkWeightdClientAttachLazy(client,&request,&result,TIMEOUT) == SPARK_STATUS_OK);
	assert(result.expert_count == experts);
	*base = result.device_handle;
	return(result.arena_generation);
}

static uint64_t attach(SparkWeightdClient *client,const char *path,uint64_t *base)
{
	return(attach_config(client,path,PACK_BYTES,2u,4u,base));
}

static void write_many(const char *path,const char *manifest_path)
{
	FILE *pack = fopen(path,"wb"),*manifest = fopen(manifest_path,"wb");
	uint32_t header[4] = {SPARK_WEIGHTD_EXPERT_MANIFEST_MAGIC,2u,65u,0u},i;
	assert(pack != 0 && manifest != 0);
	assert(ftruncate(fileno(pack),(65u * CHUNK)) == 0);
	assert(fwrite(header,1u,sizeof(header),manifest) == sizeof(header));
	for (i=0u; i<65u; i++)
		write_range(pack,manifest,i,0u,((uint64_t)i * CHUNK));
	assert(fclose(pack) == 0 && fclose(manifest) == 0);
}

static SparkWeightdWorkingSetResult acquire(SparkWeightdClient *client,uint64_t generation,uint32_t expert,SparkStatus expected)
{
	SparkWeightdExpertKey key = {0u,expert};
	SparkWeightdWorkingSetResult result;
	assert(SparkWeightdClientAcquire(client,generation,&key,1u,&result,TIMEOUT) == expected);
	assert(result.status == expected);
	assert((result.lease_identifier != 0u) == (expected == SPARK_STATUS_OK));
	return(result);
}

static void release(SparkWeightdClient *client,uint64_t generation,uint64_t lease)
{
	SparkWeightdWorkingSetResult result;
	assert(SparkWeightdClientRelease(client,generation,lease,&result,TIMEOUT) == SPARK_STATUS_OK);
}

static void check_ranges(uint64_t base,uint32_t expert)
{
	const uint8_t *data;
	uint32_t kind,i;
	for (kind=0u; kind<4u; kind++)
	{
		data = (const uint8_t *)(uintptr_t)(base + range_offset(expert,kind));
		for (i=0u; i<64u; i++)
			assert(data[i] == (1u + (expert * 4u) + kind));
	}
}

static uint32_t count_fds(void)
{
	uint32_t count = 0u,i;
	for (i=0u; i<1024u; i++)
		count += fcntl((int32_t)i,F_GETFD) >= 0;
	return(count);
}

static void check_export(SparkWeightdClient *client,uint64_t generation,uint64_t lease,uint64_t daemon_base)
{
	SparkWeightdExportBatch batch;
	CUmemGenericAllocationHandle handles[2];
	CUdeviceptr base;
	CUmemAccessDesc access = {0};
	uint32_t i,descriptors = count_fds();
	spark_stub_cuda_fail_export_after(2u);
	assert(SparkWeightdClientExportLeaseBatch(client,generation,lease,0u,&batch,TIMEOUT) == SPARK_STATUS_OK);
	assert(batch.status == SPARK_STATUS_IO_ERROR && batch.batch_count == 0u);
	assert(count_fds() == descriptors);
	assert(SparkWeightdClientExportLeaseBatch(client,generation,lease,0u,&batch,TIMEOUT) == SPARK_STATUS_OK);
	assert(batch.status == SPARK_STATUS_OK && batch.batch_count == 2u && batch.lease_chunk_count == 2u && batch.chunk_count == 4u);
	assert(batch.chunk_bytes == CHUNK && batch.chunk_indices[0] == 0u && batch.chunk_indices[1] == 1u);
	assert(cuMemAddressReserve(&base,(3u * CHUNK),0u,0u,0u) == CUDA_SUCCESS);
	assert(base != daemon_base);
	access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
	access.location.id = 0;
	access.flags = CU_MEM_ACCESS_FLAGS_PROT_READ;
	for (i=0u; i<2u; i++)
	{
		assert((fcntl(batch.fds[i],F_GETFD) & FD_CLOEXEC) != 0);
		assert(cuMemImportFromShareableHandle(&handles[i],(void *)(intptr_t)batch.fds[i],CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) == CUDA_SUCCESS);
		assert(close(batch.fds[i]) == 0);
		assert(cuMemMap(base + (batch.chunk_indices[i] * CHUNK),CHUNK,0u,handles[i],0u) == CUDA_SUCCESS);
		assert(cuMemSetAccess(base + (batch.chunk_indices[i] * CHUNK),CHUNK,&access,1u) == CUDA_SUCCESS);
	}
	check_ranges(base,0u);
	for (i=0u; i<2u; i++)
	{
		assert(cuMemUnmap(base + (batch.chunk_indices[i] * CHUNK),CHUNK) == CUDA_SUCCESS);
		assert(cuMemRelease(handles[i]) == CUDA_SUCCESS);
	}
	assert(cuMemAddressFree(base,(3u * CHUNK)) == CUDA_SUCCESS);
	assert(count_fds() == descriptors);
}

static void check_export_refused(SparkWeightdClient *client,uint64_t generation,uint64_t lease)
{
	SparkWeightdExportBatch batch;
	assert(SparkWeightdClientExportLeaseBatch(client,generation,lease,0u,&batch,TIMEOUT) == SPARK_STATUS_OK);
	assert(batch.status == SPARK_STATUS_NOT_FOUND && batch.batch_count == 0u);
}

static void check_sparse_export(SparkWeightdClient *client,uint64_t generation,uint64_t lease)
{
	SparkWeightdExportBatch batch;
	assert(SparkWeightdClientExportLeaseBatch(client,generation,lease,0u,&batch,TIMEOUT) == SPARK_STATUS_OK);
	assert(batch.status == SPARK_STATUS_OK && batch.batch_count == 1u && batch.chunk_indices[0] == 3u);
	assert(close(batch.fds[0]) == 0);
	assert(SparkWeightdClientExportLeaseBatch(client,generation,lease,1u,&batch,TIMEOUT) == SPARK_STATUS_OK);
	assert(batch.status == SPARK_STATUS_INVALID_ARGUMENT && batch.batch_count == 0u);
}

static void check_two_clients(SparkWeightdClient *a,SparkWeightdClient *b,uint64_t generation,uint64_t base)
{
	SparkWeightdWorkingSetResult first,second,result;
	SparkWeightdDetachResult detached;
	uint32_t allocations = spark_stub_cuda_outstanding_allocs();
	result = acquire(a,generation,2u,SPARK_STATUS_OK);
	assert(result.resident_bytes == (2u * CHUNK));
	assert(spark_stub_cuda_outstanding_allocs() == allocations);
	release(a,generation,result.lease_identifier);
	first = acquire(a,generation,0u,SPARK_STATUS_OK);
	assert(SparkWeightdClientDetach(a,generation,&detached,TIMEOUT) == SPARK_STATUS_OK);
	assert(detached.status == SPARK_STATUS_BUSY);
	assert(first.resident_bytes == (2u * CHUNK));
	check_ranges(base,0u);
	check_export(a,generation,first.lease_identifier,base);
	check_export_refused(b,generation,first.lease_identifier);
	second = acquire(b,generation,1u,SPARK_STATUS_OK);
	assert(second.resident_bytes == first.resident_bytes);
	check_ranges(base,1u);
	assert(SparkWeightdClientRelease(b,generation,first.lease_identifier,&result,TIMEOUT) == SPARK_STATUS_NOT_FOUND);
	(void)acquire(b,generation,2u,SPARK_STATUS_CAPACITY_EXCEEDED);
	check_ranges(base,0u);
	check_ranges(base,1u);
	release(a,generation,first.lease_identifier);
	check_export_refused(a,generation,first.lease_identifier);
	(void)acquire(a,generation,2u,SPARK_STATUS_CAPACITY_EXCEEDED);
	release(b,generation,second.lease_identifier);
	result = acquire(a,generation,2u,SPARK_STATUS_OK);
	check_sparse_export(a,generation,result.lease_identifier);
	check_ranges(base,2u);
	release(a,generation,result.lease_identifier);
}

static void check_transaction(SparkWeightdClient *client,uint64_t generation,uint64_t base)
{
	SparkWeightdExpertKey keys[3] = {{0u,0u},{0u,1u},{0u,0u}};
	SparkWeightdWorkingSetResult result;
	SparkWeightdResidency residency;
	assert(SparkWeightdClientAcquire(client,generation,keys,3u,&result,TIMEOUT) == SPARK_STATUS_OK);
	assert(result.resident_bytes == (2u * CHUNK));
	check_ranges(base,0u);
	check_ranges(base,1u);
	release(client,generation,result.lease_identifier);
	assert(SparkWeightdClientResidency(client,generation,&residency,TIMEOUT) == SPARK_STATUS_OK);
	assert(residency.fixed_pool == 0u && residency.group_count == 4u && residency.present_count == 2u);
	assert(SparkWeightdClientAcquire(client,generation,keys,2u,&result,TIMEOUT) == SPARK_STATUS_OK);
	assert(result.resident_bytes == (2u * CHUNK));
	check_ranges(base,0u);
	check_ranges(base,1u);
	release(client,generation,result.lease_identifier);
	(void)acquire(client,generation,3u,SPARK_STATUS_HASH_MISMATCH);
	result = acquire(client,generation,2u,SPARK_STATUS_OK);
	assert(result.resident_bytes == (2u * CHUNK));
	check_ranges(base,2u);
	release(client,generation,result.lease_identifier);
}

static uint64_t working_set_seed = 7u;
static uint32_t working_set_rounds = 300u;

static void check_seeded_leases(SparkWeightdClient *a,SparkWeightdClient *b,uint64_t generation,uint64_t base)
{
    struct { uint64_t id; uint32_t owner,expert; } leases[16] = {{0}};
    SparkWeightdClient *clients[2] = {a,b};
    SparkWeightdWorkingSetResult result;
    SparkWeightdExpertKey keys[3];
    uint64_t random = working_set_seed,stale = UINT64_MAX;
    uint32_t step,slot,i,owner,expert,mask,operation,coverage[7] = {0};
    SparkStatus expected,actual;
    for (step=0u; step<working_set_rounds + 7u; step++)
    {
        random = random * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
        slot = (uint32_t)((random >> 17u) % 16u);
        owner = (uint32_t)((random >> 27u) & 1u);
        expert = (uint32_t)((random >> 32u) % 3u);
        operation = step < 7u ? step : (uint32_t)((random >> 39u) % 7u);
        if ( step < 3u )
        {
            slot = step == 1u ? 1u : 0u;
            owner = 0u;
            expert = step == 1u ? 1u : 0u;
        }
        if ( operation == 2u && leases[slot].id == 0u ) operation = 6u;
        coverage[operation]++;
        mask = 0u;
        for (i=0u; i<16u; i++)
            if ( leases[i].id != 0u ) mask |= leases[i].expert < 2u ? 3u : 4u;
        if ( operation == 0u || operation == 1u )
        {
            if ( leases[slot].id != 0u )
            {
                release(clients[leases[slot].owner],generation,leases[slot].id);
                stale = leases[slot].id;
                leases[slot].id = 0u;
                mask = 0u;
                for (i=0u; i<16u; i++)
                    if ( leases[i].id != 0u ) mask |= leases[i].expert < 2u ? 3u : 4u;
            }
            keys[0] = (SparkWeightdExpertKey){0u,expert};
            keys[1] = keys[0];
            keys[2] = keys[0];
            expected = (mask | (expert < 2u ? 3u : 4u)) == 7u ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_OK;
            actual = SparkWeightdClientAcquire(clients[owner],generation,keys,operation == 0u ? 1u : 3u,&result,TIMEOUT);
            if ( actual != expected )
                fprintf(stderr,"working-set seed=%llu step=%u op=%u pinned=%u expert=%u expected=%u actual=%u\n",(unsigned long long)working_set_seed,step,operation,mask,expert,(unsigned)expected,(unsigned)actual);
            assert(actual == expected && result.status == expected);
            assert((result.lease_identifier != 0u) == (expected == SPARK_STATUS_OK));
            if ( actual == SPARK_STATUS_OK )
            {
                leases[slot].id = result.lease_identifier;
                leases[slot].owner = owner;
                leases[slot].expert = expert;
            }
        }
        else if ( operation == 2u && leases[slot].id != 0u )
        {
            assert(SparkWeightdClientRelease(clients[leases[slot].owner ^ 1u],generation,leases[slot].id,&result,TIMEOUT) == SPARK_STATUS_NOT_FOUND);
            check_export_refused(clients[leases[slot].owner ^ 1u],generation,leases[slot].id);
        }
        else if ( operation == 3u )
        {
            keys[0] = (SparkWeightdExpertKey){0u,expert};
            assert(SparkWeightdClientAcquire(clients[owner],generation + 1u,keys,1u,&result,TIMEOUT) == SPARK_STATUS_NOT_FOUND);
            assert(result.lease_identifier == 0u);
        }
        else if ( operation == 4u )
        {
            keys[0] = (SparkWeightdExpertKey){0u,0u};
            keys[1] = (SparkWeightdExpertKey){0u,2u};
            assert(SparkWeightdClientAcquire(clients[owner],generation,keys,2u,&result,TIMEOUT) == SPARK_STATUS_CAPACITY_EXCEEDED);
            assert(result.lease_identifier == 0u);
        }
        else if ( operation == 5u )
        {
            keys[0] = (SparkWeightdExpertKey){0u,3u};
            expected = (mask & 3u) != 0u ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_HASH_MISMATCH;
            assert(SparkWeightdClientAcquire(clients[owner],generation,keys,1u,&result,TIMEOUT) == expected);
            assert(result.lease_identifier == 0u);
        }
        else
        {
            assert(SparkWeightdClientRelease(clients[owner],generation,stale,&result,TIMEOUT) == SPARK_STATUS_NOT_FOUND);
            check_export_refused(clients[owner],generation,stale);
        }
        for (i=0u; i<16u; i++)
            if ( leases[i].id != 0u ) check_ranges(base,leases[i].expert);
        assert(result.resident_bytes <= 4u * CHUNK);
    }
    for (i=0u; i<16u; i++)
        if ( leases[i].id != 0u ) release(clients[leases[i].owner],generation,leases[i].id);
    for (i=0u; i<7u; i++) assert(coverage[i] != 0u);
    (void)acquire(a,generation,3u,SPARK_STATUS_HASH_MISMATCH);
    result = acquire(a,generation,2u,SPARK_STATUS_OK);
    check_ranges(base,2u);
    release(a,generation,result.lease_identifier);
    result = acquire(b,generation,0u,SPARK_STATUS_OK);
    check_ranges(base,0u);
    release(b,generation,result.lease_identifier);
    printf("PASS working-set lifecycle seed=%llu rounds=%u cases=7\n",(unsigned long long)working_set_seed,working_set_rounds);
}

static void check_map_lifetime(SparkWeightdClient *client,uint64_t generation,uint64_t daemon_base)
{
	SparkWeightdLazyAttachResult attached = {0};
	SparkWeightdMap *map;
	SparkWeightdExpertKey key = {0u,0u};
	uint64_t first,second;
	uint32_t allocations;
	void *address,*other;
	attached.status = SPARK_STATUS_OK;
	attached.arena_generation = generation;
	attached.arena_bytes = PACK_BYTES;
	attached.chunk_bytes = CHUNK;
	attached.chunk_count = 4u;
	assert(SparkWeightdMapCreate(client,&attached,-1,-1,&map) == SPARK_STATUS_OK);
	assert(SparkWeightdMapAcquire(map,&key,1u,&first,TIMEOUT) == SPARK_STATUS_OK);
	key.expert = 1u;
	assert(SparkWeightdMapAcquire(map,&key,1u,&second,TIMEOUT) == SPARK_STATUS_OK);
	assert(SparkWeightdMapDestroy(map) == SPARK_STATUS_BUSY);
	assert(SparkWeightdMapBeginUse(map,first,&address) == SPARK_STATUS_OK);
	assert((uint64_t)(uintptr_t)address != daemon_base);
	check_ranges((uint64_t)(uintptr_t)address,0u);
	assert(SparkWeightdMapRelease(map,first,TIMEOUT) == SPARK_STATUS_BUSY);
	spark_stub_cuda_event_record_failure(1u);
	assert(SparkWeightdMapRecordCompletion(map,first,0) == SPARK_STATUS_IO_ERROR);
	assert(SparkWeightdMapRelease(map,first,TIMEOUT) == SPARK_STATUS_BUSY);
	spark_stub_cuda_event_record_failure(0u);
	assert(SparkWeightdMapRecordCompletion(map,first,0) == SPARK_STATUS_OK);
	spark_stub_cuda_event_pending(1u);
	assert(SparkWeightdMapRelease(map,first,TIMEOUT) == SPARK_STATUS_BUSY);
	spark_stub_cuda_event_pending(0u);
	assert(SparkWeightdMapRelease(map,first,TIMEOUT) == SPARK_STATUS_OK);
	assert(SparkWeightdMapRelease(map,first,TIMEOUT) == SPARK_STATUS_NOT_FOUND);
	assert(SparkWeightdMapBeginUse(map,second,&other) == SPARK_STATUS_OK);
	assert(other == address);
	check_ranges((uint64_t)(uintptr_t)other,1u);
	assert(SparkWeightdMapRecordCompletion(map,second,0) == SPARK_STATUS_OK);
	assert(SparkWeightdMapRelease(map,second,TIMEOUT) == SPARK_STATUS_OK);
	assert(SparkWeightdMapAcquire(map,&key,1u,&first,TIMEOUT) == SPARK_STATUS_OK);
	assert(SparkWeightdMapRelease(map,first,TIMEOUT) == SPARK_STATUS_OK);
	assert(SparkWeightdMapDestroy(map) == SPARK_STATUS_OK);
	allocations = spark_stub_cuda_outstanding_allocs();
	spark_stub_cuda_fail_export_after(2u);
	assert(SparkWeightdMapCreate(client,&attached,-1,-1,&map) == SPARK_STATUS_IO_ERROR && map == 0);
	spark_stub_cuda_fail_import_after(2u);
	assert(SparkWeightdMapCreate(client,&attached,-1,-1,&map) == SPARK_STATUS_IO_ERROR && map == 0);
	assert(spark_stub_cuda_outstanding_allocs() == allocations);
	assert(SparkWeightdMapCreate(client,&attached,-1,-1,&map) == SPARK_STATUS_OK);
	spark_stub_cuda_set_map_delay(200000u);
	assert(SparkWeightdMapAcquire(map,&key,1u,&first,UINT64_C(100000000)) == SPARK_STATUS_BUSY);
	spark_stub_cuda_set_map_delay(0u);
	assert(first != 0u);
	assert(SparkWeightdMapDestroy(map) == SPARK_STATUS_BUSY);
	assert(SparkWeightdMapRelease(map,first,TIMEOUT) == SPARK_STATUS_OK);
	spark_stub_cuda_fail_event_destroy_after(2u);
	assert(SparkWeightdMapDestroy(map) == SPARK_STATUS_IO_ERROR);
	assert(SparkWeightdMapAcquire(map,&key,1u,&first,TIMEOUT) == SPARK_STATUS_IO_ERROR);
	assert(first == 0u);
	assert(SparkWeightdMapDestroy(map) == SPARK_STATUS_OK);
}

static void write_full_chunk_fixture(const char *path,const char *manifest_path)
{
    FILE *pack = fopen(path,"wb"),*manifest = fopen(manifest_path,"wb");
    uint32_t header[4] = {SPARK_WEIGHTD_EXPERT_MANIFEST_MAGIC,2u,3u,0u},i;
    uint8_t *data = malloc(CHUNK);
    assert(pack != 0 && manifest != 0 && data != 0);
    assert(fwrite(header,1u,sizeof(header),manifest) == sizeof(header));
    for (i=0u; i<3u; i++)
    {
        uint8_t record[48] = {0},digest[16];
        uint64_t offset = (uint64_t)i * CHUNK,bytes = CHUNK;
        SparkCk128Context ck;
        memset(data,(int)i + 1,CHUNK);
        SparkCk128Initialize(&ck);
        SparkCk128Update(&ck,data,CHUNK);
        SparkCk128Finalize(&ck,digest);
        memcpy(record + 4u,&i,4u);
        memcpy(record + 16u,&offset,8u);
        memcpy(record + 24u,&bytes,8u);
        memcpy(record + 32u,digest,16u);
        assert(fwrite(record,1u,sizeof(record),manifest) == sizeof(record));
        assert(fwrite(data,1u,CHUNK,pack) == CHUNK);
    }
    free(data);
    assert(fclose(pack) == 0 && fclose(manifest) == 0);
}

static void check_full_chunk(const void *address,uint32_t expert)
{
    const uint8_t *data = (const uint8_t *)address + (uint64_t)expert * CHUNK;
    uint32_t i;
    for (i=0u; i<CHUNK; i++)
        assert(data[i] == (uint8_t)(expert + 1u));
}

static void check_map_eviction(void)
{
    char root[] = "/tmp/weightd-evict-XXXXXX",path[256],manifest[272],socket_path[256],wset[272];
    TestServer state = {0};
    SparkWeightdServerConfig config = {0};
    SparkWeightdLazyAttachResult attached = {0};
    SparkWeightdWorkingSetResult result;
    SparkWeightdClient *a,*b;
    SparkWeightdMap *map;
    SparkWeightdExpertKey key = {0u,0u},pair[2] = {{0u,1u},{0u,2u}};
    pthread_t thread;
    uint64_t generation,base,other,first,second,leases[64],epoch;
    uint32_t i,allocations,unmaps,maps;
    int epoch_fd = -1;
    void *address,*second_address;
    assert(mkdtemp(root) != 0);
    snprintf(path,sizeof(path),"%s/pack",root);
    snprintf(manifest,sizeof(manifest),"%s.experts",path);
    snprintf(wset,sizeof(wset),"%s.wset",path);
    snprintf(socket_path,sizeof(socket_path),"%s/socket",root);
    write_full_chunk_fixture(path,manifest);
    config.socket_path = socket_path;
    config.device_bytes_max = 3u * CHUNK;
    assert(SparkWeightdServerCreate(&config,&state.server) == SPARK_STATUS_OK);
    assert(pthread_create(&thread,0,run_server,&state) == 0);
    assert(SparkWeightdClientConnect(socket_path,&a,0) == SPARK_STATUS_OK);
    assert(SparkWeightdClientConnect(socket_path,&b,0) == SPARK_STATUS_OK);
    generation = attach_config(a,path,3u * CHUNK,2u,3u,&base);
    assert(attach_config(b,path,3u * CHUNK,2u,3u,&other) == generation);
    for (i=0u; i<3u; i++)
    {
        result = acquire(b,generation,i,SPARK_STATUS_OK);
        release(b,generation,result.lease_identifier);
    }
    assert(SparkWeightdClientEpochExport(a,generation,&epoch_fd,TIMEOUT) == SPARK_STATUS_OK);
    attached.status = SPARK_STATUS_OK;
    attached.arena_generation = generation;
    attached.arena_bytes = 3u * CHUNK;
    attached.chunk_bytes = CHUNK;
    attached.chunk_count = 3u;
    assert(SparkWeightdMapCreate(a,&attached,epoch_fd,-1,&map) == SPARK_STATUS_OK);
    assert(SparkGpuMemcpy(&epoch,SparkWeightdMapEpochDevice(map),sizeof(epoch),SPARK_GPU_COPY_DEVICE_TO_HOST) == SPARK_GPU_SUCCESS && epoch > 0u);
    assert(SparkWeightdMapAcquire(map,&key,1u,&first,TIMEOUT) == SPARK_STATUS_OK);
    assert(SparkWeightdMapBeginUse(map,first,&address) == SPARK_STATUS_OK);
    check_full_chunk(address,0u);
    assert(SparkWeightdMapAcquire(map,&key,1u,&second,TIMEOUT) == SPARK_STATUS_OK);
    for (i=1u; i<3u; i++)
    {
        result = acquire(b,generation,i,SPARK_STATUS_OK);
        release(b,generation,result.lease_identifier);
    }
    assert(SparkWeightdMapBeginUse(map,second,&second_address) == SPARK_STATUS_OK && second_address == address);
    assert(SparkWeightdMapRecordCompletion(map,first,0) == SPARK_STATUS_OK);
    allocations = spark_stub_cuda_outstanding_allocs();
    assert(SparkWeightdMapRelease(map,first,TIMEOUT) == SPARK_STATUS_OK);
    assert(spark_stub_cuda_outstanding_allocs() == allocations);
    check_full_chunk(second_address,0u);
    assert(SparkWeightdMapRecordCompletion(map,second,0) == SPARK_STATUS_OK);
    assert(SparkWeightdClientAcquire(b,generation,pair,2u,&result,TIMEOUT) == SPARK_STATUS_CAPACITY_EXCEEDED);
    allocations = spark_stub_cuda_outstanding_allocs();
    unmaps = spark_stub_cuda_unmap_calls();
    assert(SparkWeightdMapRelease(map,second,TIMEOUT) == SPARK_STATUS_OK);
    assert(spark_stub_cuda_outstanding_allocs() == allocations && spark_stub_cuda_unmap_calls() == unmaps);
    assert(SparkWeightdClientAcquire(b,generation,pair,2u,&result,TIMEOUT) == SPARK_STATUS_OK);
    release(b,generation,result.lease_identifier);
    allocations = spark_stub_cuda_outstanding_allocs();
    for (i=0u; i<24u; i++)
    {
        key.expert = i % 3u;
        assert(SparkWeightdMapAcquire(map,&key,1u,&first,TIMEOUT) == SPARK_STATUS_OK);
        assert(SparkWeightdMapBeginUse(map,first,&address) == SPARK_STATUS_OK);
        check_full_chunk(address,key.expert);
        assert(SparkWeightdMapRecordCompletion(map,first,0) == SPARK_STATUS_OK);
        assert(SparkWeightdMapRelease(map,first,TIMEOUT) == SPARK_STATUS_OK);
        assert(spark_stub_cuda_outstanding_allocs() == allocations);
    }
    key.expert = 0u;
    assert(SparkWeightdMapAcquire(map,&key,1u,&first,TIMEOUT) == SPARK_STATUS_OK);
    assert(SparkWeightdMapRelease(map,first,TIMEOUT) == SPARK_STATUS_OK);
    maps = spark_stub_cuda_map_calls();
    unmaps = spark_stub_cuda_unmap_calls();
    for (i=0u; i<8u; i++)
    {
        assert(SparkWeightdMapAcquire(map,&key,1u,&first,TIMEOUT) == SPARK_STATUS_OK);
        assert(SparkWeightdMapBeginUse(map,first,&address) == SPARK_STATUS_OK);
        check_full_chunk(address,0u);
        assert(SparkWeightdMapRecordCompletion(map,first,0) == SPARK_STATUS_OK);
        assert(SparkWeightdMapRelease(map,first,TIMEOUT) == SPARK_STATUS_OK);
    }
    assert(spark_stub_cuda_map_calls() == maps && spark_stub_cuda_unmap_calls() == unmaps);
    for (i=0u; i<64u; i++)
        assert(SparkWeightdMapAcquire(map,&key,1u,&leases[i],TIMEOUT) == SPARK_STATUS_OK);
    assert(SparkWeightdMapAcquire(map,&key,1u,&first,TIMEOUT) == SPARK_STATUS_BUSY && first == 0u);
    assert(SparkWeightdMapBeginUse(map,leases[63],&address) == SPARK_STATUS_OK);
    allocations = spark_stub_cuda_outstanding_allocs();
    for (i=0u; i<63u; i++)
        assert(SparkWeightdMapRelease(map,leases[i],TIMEOUT) == SPARK_STATUS_OK);
    assert(spark_stub_cuda_outstanding_allocs() == allocations);
    check_full_chunk(address,0u);
    assert(SparkWeightdMapRecordCompletion(map,leases[63],0) == SPARK_STATUS_OK);
    assert(SparkWeightdMapRelease(map,leases[63],TIMEOUT) == SPARK_STATUS_OK);
    assert(SparkWeightdMapDestroy(map) == SPARK_STATUS_OK);
    SparkWeightdClientClose(a);
    SparkWeightdClientClose(b);
    __atomic_store_n(&state.stop,1,__ATOMIC_SEQ_CST);
    assert(pthread_join(thread,0) == 0);
    SparkWeightdServerDestroy(state.server);
    assert(spark_stub_cuda_outstanding_allocs() == 0u);
    {
    	char verified[1024];
    	assert(snprintf(verified,sizeof(verified),"%s.verified",path) > 0);
    	(void)unlink(verified);
    }
    assert(unlink(manifest) == 0 && unlink(path) == 0 && unlink(wset) == 0 && rmdir(root) == 0);
    puts("PASS slot map: actual eviction epoch, overlapping leases, a held lease pins its slot, release unmaps nothing, 24 reloads through reassigned slots, a bound chunk re-leases without a map call, 64-owner limit");
}

static void write_salted_chunk_fixture(const char *path,const char *manifest_path,uint8_t salt)
{
    FILE *pack = fopen(path,"wb"),*manifest = fopen(manifest_path,"wb");
    uint32_t header[4] = {SPARK_WEIGHTD_EXPERT_MANIFEST_MAGIC,2u,3u,0u},i;
    uint8_t *data = malloc(CHUNK);
    assert(pack != 0 && manifest != 0 && data != 0);
    assert(fwrite(header,1u,sizeof(header),manifest) == sizeof(header));
    for (i=0u; i<3u; i++)
    {
        uint8_t record[48] = {0},digest[16];
        uint64_t offset = (uint64_t)i * CHUNK,bytes = CHUNK;
        SparkCk128Context ck;
        memset(data,(int)(salt + i + 1u),CHUNK);
        SparkCk128Initialize(&ck);
        SparkCk128Update(&ck,data,CHUNK);
        SparkCk128Finalize(&ck,digest);
        memcpy(record + 4u,&i,4u);
        memcpy(record + 16u,&offset,8u);
        memcpy(record + 24u,&bytes,8u);
        memcpy(record + 32u,digest,16u);
        assert(fwrite(record,1u,sizeof(record),manifest) == sizeof(record));
        assert(fwrite(data,1u,CHUNK,pack) == CHUNK);
    }
    free(data);
    assert(fclose(pack) == 0 && fclose(manifest) == 0);
}

static void use_expert(SparkWeightdClient *client,uint64_t generation,uint32_t expert)
{
    SparkWeightdWorkingSetResult result = acquire(client,generation,expert,SPARK_STATUS_OK);
    release(client,generation,result.lease_identifier);
}

static void detach(SparkWeightdClient *client,uint64_t generation)
{
    SparkWeightdDetachResult result;
    assert(SparkWeightdClientDetach(client,generation,&result,TIMEOUT) == SPARK_STATUS_OK);
}

static uint32_t loads_expert(SparkWeightdClient *client,uint64_t generation,uint32_t expert)
{
    uint32_t before = spark_stub_cuda_map_calls(),loaded;
    SparkWeightdWorkingSetResult result = acquire(client,generation,expert,SPARK_STATUS_OK);
    loaded = spark_stub_cuda_map_calls() > before ? 1u : 0u;
    release(client,generation,result.lease_identifier);
    return(loaded);
}

static void check_cold_reclaim_order(void)
{
    char root[] = "/tmp/weightd-cold-XXXXXX",paths[3][256],manifests[3][272],socket_path[256],extra[1024];
    TestServer state = {0};
    SparkWeightdServerConfig config = {0};
    SparkWeightdClient *client;
    pthread_t thread;
    uint64_t base,first,second,third,again;
    uint32_t pack;
    assert(mkdtemp(root) != 0);
    for (pack=0u; pack<3u; pack++)
    {
        snprintf(paths[pack],sizeof(paths[pack]),"%s/pack%u",root,pack);
        snprintf(manifests[pack],sizeof(manifests[pack]),"%s.experts",paths[pack]);
        write_salted_chunk_fixture(paths[pack],manifests[pack],(uint8_t)(pack * 16u));
    }
    snprintf(socket_path,sizeof(socket_path),"%s/socket",root);
    config.socket_path = socket_path;
    config.device_bytes_max = 4u * CHUNK;
    assert(SparkWeightdServerCreate(&config,&state.server) == SPARK_STATUS_OK);
    assert(pthread_create(&thread,0,run_server,&state) == 0);
    assert(SparkWeightdClientConnect(socket_path,&client,0) == SPARK_STATUS_OK);
    first = attach_config(client,paths[0],3u * CHUNK,2u,3u,&base);
    use_expert(client,first,0u);
    detach(client,first);
    second = attach_config(client,paths[1],3u * CHUNK,2u,3u,&base);
    use_expert(client,second,0u);
    use_expert(client,second,1u);
    detach(client,second);
    again = attach_config(client,paths[0],3u * CHUNK,2u,3u,&base);
    assert(again == first);
    use_expert(client,first,0u);
    detach(client,first);
    third = attach_config(client,paths[2],3u * CHUNK,2u,3u,&base);
    assert(third != first && third != second);
    detach(client,third);
    again = attach_config(client,paths[0],3u * CHUNK,2u,3u,&base);
    assert(again == first && loads_expert(client,first,0u) == 0u);
    detach(client,first);
    again = attach_config(client,paths[1],3u * CHUNK,2u,3u,&base);
    assert(again == second);
    assert(loads_expert(client,second,1u) == 0u);
    assert(loads_expert(client,second,0u) == 1u);
    detach(client,second);
    SparkWeightdClientClose(client);
    __atomic_store_n(&state.stop,1,__ATOMIC_SEQ_CST);
    assert(pthread_join(thread,0) == 0);
    SparkWeightdServerDestroy(state.server);
    assert(spark_stub_cuda_outstanding_allocs() == 0u);
    for (pack=0u; pack<3u; pack++)
    {
        snprintf(extra,sizeof(extra),"%s.verified",paths[pack]);
        (void)unlink(extra);
        snprintf(extra,sizeof(extra),"%s.wset",paths[pack]);
        (void)unlink(extra);
        assert(unlink(manifests[pack]) == 0 && unlink(paths[pack]) == 0);
    }
    assert(rmdir(root) == 0);
    puts("PASS cold reclaim: free pool slots go first, then the least recently used cold arena gives up its least recently used chunk and stays registered, and a reattach restores the full pool");
}

static void check_orphan(SparkWeightdClient *a,uint64_t generation,uint64_t base,const char *socket_path,const char *path)
{
	SparkWeightdWorkingSetResult pinned,result;
	SparkWeightdClient *replacement;
	uint64_t other_base;
	pinned = acquire(a,generation,0u,SPARK_STATUS_OK);
	SparkWeightdClientClose(a);
	assert(SparkWeightdClientConnect(socket_path,&replacement,0) == SPARK_STATUS_OK);
	assert(attach(replacement,path,&other_base) == generation);
	assert(SparkWeightdClientRelease(replacement,generation,pinned.lease_identifier,&result,TIMEOUT) == SPARK_STATUS_NOT_FOUND);
	result = acquire(replacement,generation,2u,SPARK_STATUS_OK);
	check_ranges(base,2u);
	release(replacement,generation,result.lease_identifier);
	SparkWeightdClientClose(replacement);
}

static void check_many_exports(void)
{
	char root[] = "/tmp/weightd-many-XXXXXX",path[256],manifest[272],socket_path[256],wset[272];
	TestServer state = {0};
	SparkWeightdServerConfig config = {0};
	SparkWeightdClient *client;
	SparkWeightdExpertKey keys[65];
	SparkWeightdWorkingSetResult result;
	SparkWeightdExportBatch batch;
	pthread_t thread;
	uint64_t generation,base;
	uint32_t i,offset = 0u;
	assert(mkdtemp(root) != 0);
	snprintf(path,sizeof(path),"%s/pack",root);
	snprintf(manifest,sizeof(manifest),"%s.experts",path);
	snprintf(wset,sizeof(wset),"%s.wset",path);
	snprintf(socket_path,sizeof(socket_path),"%s/socket",root);
	write_many(path,manifest);
	config.socket_path = socket_path;
	config.device_bytes_max = (66u * CHUNK);
	assert(SparkWeightdServerCreate(&config,&state.server) == SPARK_STATUS_OK);
	assert(pthread_create(&thread,0,run_server,&state) == 0);
	assert(SparkWeightdClientConnect(socket_path,&client,0) == SPARK_STATUS_OK);
	generation = attach_config(client,path,(65u * CHUNK),65u,65u,&base);
	for (i=0u; i<65u; i++)
		keys[i] = (SparkWeightdExpertKey){0u,i};
	assert(SparkWeightdClientAcquire(client,generation,keys,65u,&result,TIMEOUT) == SPARK_STATUS_OK);
	while ( offset < 65u )
	{
		assert(SparkWeightdClientExportLeaseBatch(client,generation,result.lease_identifier,offset,&batch,TIMEOUT) == SPARK_STATUS_OK);
		assert(batch.status == SPARK_STATUS_OK && batch.lease_chunk_count == 65u && batch.chunk_count == 65u);
		assert(batch.batch_count == (offset == 0u ? 64u : 1u));
		for (i=0u; i<batch.batch_count; i++)
		{
			assert(batch.chunk_indices[i] == (offset + i));
			assert(close(batch.fds[i]) == 0);
		}
		offset += batch.batch_count;
	}
	release(client,generation,result.lease_identifier);
	SparkWeightdClientClose(client);
	__atomic_store_n(&state.stop,1,__ATOMIC_SEQ_CST);
	assert(pthread_join(thread,0) == 0);
	SparkWeightdServerDestroy(state.server);
	assert(spark_stub_cuda_outstanding_allocs() == 0u);
	{
		char verified[1024];
		assert(snprintf(verified,sizeof(verified),"%s.verified",path) > 0);
		(void)unlink(verified);
	}
	assert(unlink(manifest) == 0 && unlink(path) == 0 && unlink(wset) == 0 && rmdir(root) == 0);
}

static void check_pooled_attach(void)
{
	char root[] = "/tmp/weightd-pool-XXXXXX",path[256],manifest[272],socket_path[256],wset[272];
	SparkWeightdServerConfig config = {0};
	SparkWeightdLazyAttachRequest request = {0};
	SparkWeightdLazyAttachResult result;
	SparkWeightdExpertKey keys[65];
	SparkWeightdWorkingSetResult working;
	SparkWeightdExportBatch batch;
	SparkWeightdResidency residency;
	TestServer state = {0};
	pthread_t thread;
	SparkWeightdClient *a,*b;
	uint64_t generation;
	uint32_t i;
	assert(mkdtemp(root) != 0);
	snprintf(path,sizeof(path),"%s/pack",root);
	snprintf(manifest,sizeof(manifest),"%s.experts",path);
	snprintf(wset,sizeof(wset),"%s.wset",path);
	snprintf(socket_path,sizeof(socket_path),"%s/socket",root);
	write_many(path,manifest);
	config.socket_path = socket_path;
	config.device_bytes_max = (66u * CHUNK);
	assert(SparkWeightdServerCreate(&config,&state.server) == SPARK_STATUS_OK);
	assert(pthread_create(&thread,0,run_server,&state) == 0);
	assert(SparkWeightdClientConnect(socket_path,&a,0) == SPARK_STATUS_OK);
	request.identity.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
	request.identity.arena_bytes = (65u * CHUNK);
	memcpy(request.identity.model,"pooled-attach-test",19u);
	assert(SparkSha256File(path,request.identity.pack_sha256) == SPARK_STATUS_OK);
	assert(SparkWeightdIdentityPrepare(&request.identity) == SPARK_STATUS_OK);
	snprintf(request.pack_path,sizeof(request.pack_path),"%s",path);
	request.expert_pool_bytes = (66u * CHUNK);
	assert(SparkWeightdClientAttachLazy(a,&request,&result,TIMEOUT) == SPARK_STATUS_OK);
	assert(result.status == SPARK_STATUS_OK && result.expert_count == 65u);
	assert(result.pool_fd >= 0);
	assert(close(result.pool_fd) == 0);
	generation = result.arena_generation;
	assert(SparkWeightdClientResidency(a,generation,&residency,TIMEOUT) == SPARK_STATUS_OK);
	assert(residency.fixed_pool == 1u && residency.group_count == 65u && residency.present_count == 0u);
	assert(SparkWeightdClientResidency(a,generation + 1u,&residency,TIMEOUT) == SPARK_STATUS_NOT_FOUND);
	for (i=0u; i<65u; i++)
		keys[i] = (SparkWeightdExpertKey){0u,i};
	assert(SparkWeightdClientAcquire(a,generation,keys,64u,&working,TIMEOUT) == SPARK_STATUS_OK);
	assert(SparkWeightdClientRelease(a,generation,working.lease_identifier,&working,TIMEOUT) == SPARK_STATUS_OK);
	assert(SparkWeightdClientResidency(a,generation,&residency,TIMEOUT) == SPARK_STATUS_OK);
	assert(residency.fixed_pool == 1u && residency.present_count == 64u);
	assert(SparkWeightdClientAcquire(a,generation,keys,65u,&working,TIMEOUT) == SPARK_STATUS_OK);
	assert(SparkWeightdClientExportLeaseBatch(a,generation,working.lease_identifier,0u,&batch,TIMEOUT) == SPARK_STATUS_OK);
	assert(batch.status == SPARK_STATUS_OK && batch.lease_chunk_count == 0u && batch.batch_count == 0u);
	assert(SparkWeightdClientRelease(a,generation,working.lease_identifier,&working,TIMEOUT) == SPARK_STATUS_OK);
	assert(SparkWeightdClientResidency(a,generation,&residency,TIMEOUT) == SPARK_STATUS_OK);
	assert(residency.fixed_pool == 1u && residency.present_count == 65u && residency.present_bytes == (65u * 64u));
	assert(SparkWeightdClientAcquire(a,generation,keys + 7u,3u,&working,TIMEOUT) == SPARK_STATUS_OK);
	assert(SparkWeightdClientRelease(a,generation,working.lease_identifier,&working,TIMEOUT) == SPARK_STATUS_OK);
	assert(SparkWeightdClientConnect(socket_path,&b,0) == SPARK_STATUS_OK);
	memset(&result,0,sizeof(result));
	assert(SparkWeightdClientAttachLazy(b,&request,&result,TIMEOUT) == SPARK_STATUS_OK);
	assert(result.status == SPARK_STATUS_OK && result.arena_generation == generation);
	assert(result.pool_fd >= 0);
	assert(close(result.pool_fd) == 0);
	assert(SparkWeightdClientResidency(b,generation,&residency,TIMEOUT) == SPARK_STATUS_OK);
	assert(residency.fixed_pool == 1u && residency.group_count == 65u && residency.present_count == 65u);
	SparkWeightdClientClose(b);
	SparkWeightdClientClose(a);
	__atomic_store_n(&state.stop,1,__ATOMIC_SEQ_CST);
	assert(pthread_join(thread,0) == 0);
	SparkWeightdServerDestroy(state.server);
	assert(spark_stub_cuda_outstanding_allocs() == 0u);
	{
		char verified[1024];
		assert(snprintf(verified,sizeof(verified),"%s.verified",path) > 0);
		(void)unlink(verified);
	}
	assert(unlink(manifest) == 0 && unlink(path) == 0 && unlink(wset) == 0 && rmdir(root) == 0);
}

#define LARGE_RANGE_BYTES ((4u * CHUNK) + 4096u + 123u)
#define LARGE_RANGE_STRIDE (5u * CHUNK)
#define LARGE_RANGE_EXPERTS 3u
#define LARGE_RANGE_FLIP (LARGE_RANGE_BYTES - 17u)

static uint8_t large_range_byte(uint32_t expert,uint64_t index)
{
	return((uint8_t)((expert * 131u) + (index * 7u) + (index >> 20)));
}

static void write_large_range_fixture(const char *path,const char *manifest_path)
{
	FILE *pack = fopen(path,"wb"),*manifest = fopen(manifest_path,"wb");
	uint32_t header[4] = {SPARK_WEIGHTD_EXPERT_MANIFEST_MAGIC,2u,LARGE_RANGE_EXPERTS,0u},expert;
	uint8_t *data = malloc(LARGE_RANGE_BYTES);
	uint64_t index;
	assert(pack != 0 && manifest != 0 && data != 0);
	assert(ftruncate(fileno(pack),(off_t)((uint64_t)LARGE_RANGE_EXPERTS * LARGE_RANGE_STRIDE)) == 0);
	assert(fwrite(header,1u,sizeof(header),manifest) == sizeof(header));
	for (expert=0u; expert<LARGE_RANGE_EXPERTS; expert++)
	{
		uint8_t record[48] = {0},digest[16];
		uint64_t offset = (uint64_t)expert * LARGE_RANGE_STRIDE,bytes = LARGE_RANGE_BYTES;
		SparkCk128Context ck;
		for (index=0u; index<LARGE_RANGE_BYTES; index++)
			data[index] = large_range_byte(expert,index);
		SparkCk128Initialize(&ck);
		SparkCk128Update(&ck,data,LARGE_RANGE_BYTES);
		SparkCk128Finalize(&ck,digest);
		if ( expert == 1u )
			data[LARGE_RANGE_FLIP] ^= 0x40u;
		memcpy(record + 4u,&expert,4u);
		memcpy(record + 16u,&offset,8u);
		memcpy(record + 24u,&bytes,8u);
		memcpy(record + 32u,digest,16u);
		assert(fwrite(record,1u,sizeof(record),manifest) == sizeof(record));
		assert(fseek(pack,(long)offset,SEEK_SET) == 0);
		assert(fwrite(data,1u,LARGE_RANGE_BYTES,pack) == LARGE_RANGE_BYTES);
	}
	free(data);
	assert(fclose(pack) == 0 && fclose(manifest) == 0);
}

static void check_large_range_expert(uint64_t base,uint32_t expert)
{
	const uint8_t *data = (const uint8_t *)(uintptr_t)(base + (uint64_t)expert * LARGE_RANGE_STRIDE);
	uint64_t index;
	for (index=0u; index<LARGE_RANGE_BYTES; index++)
		assert(data[index] == large_range_byte(expert,index));
}

static void check_large_range_verification(void)
{
	char root[] = "/tmp/weightd-large-XXXXXX",path[256],manifest[272],socket_path[256],wset[272],verified[300];
	TestServer state = {0};
	SparkWeightdServerConfig config = {0};
	SparkWeightdClient *client;
	SparkWeightdWorkingSetResult result;
	SparkWeightdExpertKey both[2] = {{0u,0u},{0u,2u}};
	pthread_t thread;
	uint64_t generation,base;
	assert(mkdtemp(root) != 0);
	snprintf(path,sizeof(path),"%s/pack",root);
	snprintf(manifest,sizeof(manifest),"%s.experts",path);
	snprintf(wset,sizeof(wset),"%s.wset",path);
	snprintf(verified,sizeof(verified),"%s.verified",path);
	snprintf(socket_path,sizeof(socket_path),"%s/socket",root);
	write_large_range_fixture(path,manifest);
	config.socket_path = socket_path;
	config.device_bytes_max = (uint64_t)(LARGE_RANGE_EXPERTS * 5u + 1u) * CHUNK;
	assert(SparkWeightdServerCreate(&config,&state.server) == SPARK_STATUS_OK);
	assert(pthread_create(&thread,0,run_server,&state) == 0);
	assert(SparkWeightdClientConnect(socket_path,&client,0) == SPARK_STATUS_OK);
	generation = attach_config(client,path,(uint64_t)LARGE_RANGE_EXPERTS * LARGE_RANGE_STRIDE,LARGE_RANGE_EXPERTS * 5u,LARGE_RANGE_EXPERTS,&base);
	(void)acquire(client,generation,1u,SPARK_STATUS_HASH_MISMATCH);
	assert(SparkWeightdClientAcquire(client,generation,both,2u,&result,TIMEOUT) == SPARK_STATUS_OK);
	assert(result.status == SPARK_STATUS_OK && result.lease_identifier != 0u);
	check_large_range_expert(base,0u);
	check_large_range_expert(base,2u);
	release(client,generation,result.lease_identifier);
	SparkWeightdClientClose(client);
	__atomic_store_n(&state.stop,1,__ATOMIC_SEQ_CST);
	assert(pthread_join(thread,0) == 0);
	SparkWeightdServerDestroy(state.server);
	assert(spark_stub_cuda_outstanding_allocs() == 0u);
	(void)unlink(verified);
	(void)unlink(wset);
	assert(unlink(manifest) == 0 && unlink(path) == 0 && rmdir(root) == 0);
	puts("PASS large range: a range wider than one read block streams across blocks, two in one lease load byte-exact, and a flipped byte in its last block fails the lease");
}

static void check_shared_attach(void)
{
	char root[] = "/tmp/weightd-share-XXXXXX",path[256],manifest[272],socket_path[256],wset[272],receipt[280];
	SparkWeightdServerConfig config = {0};
	SparkWeightdLazyAttachRequest request = {0};
	SparkWeightdLazyAttachResult owner_result,shared_result;
	SparkWeightdReclaimResult reclaim;
	SparkWeightdLazyPack *pack = 0;
	SparkWeightdMap *owner_map = 0,*shared_map = 0;
	TestServer state = {0};
	pthread_t thread;
	SparkWeightdClient *owner,*sharer;
	void *owner_base,*shared_base;
	uint8_t scribble[64];
	assert(mkdtemp(root) != 0);
	snprintf(path,sizeof(path),"%s/pack",root);
	snprintf(manifest,sizeof(manifest),"%s.experts",path);
	snprintf(wset,sizeof(wset),"%s.wset",path);
	snprintf(socket_path,sizeof(socket_path),"%s/socket",root);
	write_many(path,manifest);
	memset(scribble,0x5a,sizeof(scribble));
	config.socket_path = socket_path;
	config.device_bytes_max = (66u * CHUNK);
	assert(SparkWeightdServerCreate(&config,&state.server) == SPARK_STATUS_OK);
	assert(pthread_create(&thread,0,run_server,&state) == 0);
	request.identity.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
	request.identity.arena_bytes = (65u * CHUNK);
	memcpy(request.identity.model,"shared-attach-test",19u);
	assert(SparkSha256File(path,request.identity.pack_sha256) == SPARK_STATUS_OK);
	assert(SparkWeightdIdentityPrepare(&request.identity) == SPARK_STATUS_OK);
	snprintf(request.pack_path,sizeof(request.pack_path),"%s",path);
	request.expert_pool_bytes = (66u * CHUNK);

	assert(SparkWeightdClientConnect(socket_path,&sharer,0) == SPARK_STATUS_OK);
	memset(&shared_result,0,sizeof(shared_result));
	assert(SparkWeightdClientAttachLazyShared(sharer,&request,&shared_result,TIMEOUT) == SPARK_STATUS_NOT_FOUND);
	assert(shared_result.status == SPARK_STATUS_NOT_FOUND && shared_result.arena_count == 0u && shared_result.resident_bytes == 0u);

	assert(SparkWeightdClientConnect(socket_path,&owner,0) == SPARK_STATUS_OK);
	memset(&owner_result,0,sizeof(owner_result));
	assert(SparkWeightdClientAttachLazy(owner,&request,&owner_result,TIMEOUT) == SPARK_STATUS_OK);
	assert(owner_result.loaded_from_pack == 1u && owner_result.pool_fd >= 0);

	request.expert_pool_bytes = (65u * CHUNK);
	assert(SparkWeightdClientAttachLazyShared(sharer,&request,&shared_result,TIMEOUT) == SPARK_STATUS_INVALID_ARGUMENT);
	request.expert_pool_bytes = (66u * CHUNK);
	memset(&shared_result,0,sizeof(shared_result));
	assert(SparkWeightdClientAttachLazyShared(sharer,&request,&shared_result,TIMEOUT) == SPARK_STATUS_OK);
	assert(shared_result.arena_generation == owner_result.arena_generation);
	assert(shared_result.loaded_from_pack == 0u && shared_result.refcount == 2u && shared_result.arena_count == 1u);
	assert(shared_result.resident_bytes == owner_result.resident_bytes);
	assert(shared_result.pool_fd >= 0);

	assert(SparkWeightdMapCreate(owner,&owner_result,-1,owner_result.pool_fd,&owner_map) == SPARK_STATUS_OK);
	assert(SparkWeightdMapCreateAccess(sharer,&shared_result,-1,shared_result.pool_fd,1u,&shared_map) == SPARK_STATUS_OK);
	assert(SparkWeightdMapReadOnly(owner_map) == 0u && SparkWeightdMapReadOnly(shared_map) == 1u);
	assert(SparkWeightdMapBase(owner_map,&owner_base) == SPARK_STATUS_OK);
	assert(SparkWeightdMapBase(shared_map,&shared_base) == SPARK_STATUS_OK);
	assert(cuda_stub_vmm_probe_write((CUdeviceptr)(uintptr_t)shared_base,scribble,sizeof(scribble)) == CUDA_ERROR_INVALID_VALUE);
	assert(cuda_stub_vmm_probe_write((CUdeviceptr)(uintptr_t)owner_base,scribble,sizeof(scribble)) == CUDA_SUCCESS);
	assert(SparkWeightdMapDestroy(shared_map) == SPARK_STATUS_OK);
	assert(SparkWeightdMapDestroy(owner_map) == SPARK_STATUS_OK);

	request.expert_pool_bytes = 0u;
	assert(SparkWeightdLazyPackCreate(socket_path,&request,&(SparkWeightdLazyPackOptions){ .timeout_nanoseconds = TIMEOUT, .read_only = 2u },&pack) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(pack == 0);
	assert(SparkWeightdLazyPackCreate(socket_path,&request,&(SparkWeightdLazyPackOptions){ .timeout_nanoseconds = TIMEOUT, .read_only = 1u },&pack) == SPARK_STATUS_OK);
	assert(pack != 0 && pack->read_only == 1u && SparkWeightdMapReadOnly(pack->map) == 1u);
	assert(pack->pool.request_bytes == owner_result.expert_pool_bytes && pack->attached.expert_pool_bytes == 66u * CHUNK);
	assert(pack->attached.arena_generation == owner_result.arena_generation && pack->attached.loaded_from_pack == 0u);
	assert(SparkWeightdMapBase(pack->map,&shared_base) == SPARK_STATUS_OK);
	assert(cuda_stub_vmm_probe_write((CUdeviceptr)(uintptr_t)shared_base,scribble,sizeof(scribble)) == CUDA_ERROR_INVALID_VALUE);
	assert(SparkWeightdLazyPackDestroy(pack) == SPARK_STATUS_OK);

	SparkWeightdClientClose(owner);
	SparkWeightdClientClose(sharer);
	assert(SparkWeightdClientConnect(socket_path,&sharer,0) == SPARK_STATUS_OK);
	assert(SparkWeightdClientReclaimPack(sharer,request.identity.pack_sha256,&reclaim,TIMEOUT) == SPARK_STATUS_OK);
	assert(reclaim.status == SPARK_STATUS_OK && reclaim.arena_count == 0u);
	assert(SparkWeightdLazyPackCreate(socket_path,&request,&(SparkWeightdLazyPackOptions){ .timeout_nanoseconds = TIMEOUT, .read_only = 1u },&pack) == SPARK_STATUS_NOT_FOUND);
	assert(pack == 0);
	SparkWeightdClientClose(sharer);
	__atomic_store_n(&state.stop,1,__ATOMIC_SEQ_CST);
	assert(pthread_join(thread,0) == 0);
	SparkWeightdServerDestroy(state.server);
	assert(spark_stub_cuda_outstanding_allocs() == 0u);
	(void)unlink(wset);
	assert(snprintf(receipt,sizeof(receipt),"%s.verified",path) > 0);
	(void)unlink(receipt);
	assert(unlink(manifest) == 0 && unlink(path) == 0 && rmdir(root) == 0);
}

static SparkStatus reject_manifest(const SparkWeightdManifest *manifest,void *context)
{
	uint32_t *calls = (uint32_t *)context;
	assert(manifest->range_count != 0u);
	*calls += 1u;
	return(SPARK_STATUS_SCHEMA_ERROR);
}

static SparkStatus change_manifest_after_parse(const SparkWeightdManifest *manifest,void *context)
{
	FILE *file;
	uint8_t byte;
	(void)manifest;
	file = fopen((const char *)context,"r+b");
	assert(file != 0);
	assert(fseek(file,48,SEEK_SET) == 0 && fread(&byte,1u,1u,file) == 1u);
	byte ^= 1u;
	assert(fseek(file,48,SEEK_SET) == 0 && fwrite(&byte,1u,1u,file) == 1u);
	assert(fclose(file) == 0);
	return(SPARK_STATUS_OK);
}

static void check_lazy_pack(const char *socket_path,const char *path,const char *manifest_path)
{
	SparkWeightdLazyAttachRequest request = {0};
	SparkWeightdLazyPack *pack;
	SparkWeightdExpertKey key = {0u,0u};
	uint64_t lease;
	uint32_t checks = 0u;
	const void *pointer;
	char saved[300];
	request.identity.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
	request.identity.arena_bytes = PACK_BYTES;
	memcpy(request.identity.model,"lazy-pack-test",15u);
	assert(SparkSha256File(path,request.identity.pack_sha256) == SPARK_STATUS_OK);
	assert(SparkWeightdIdentityPrepare(&request.identity) == SPARK_STATUS_OK);
	snprintf(request.pack_path,sizeof(request.pack_path),"%s",path);
	assert(SparkWeightdLazyPackCreate(socket_path,&request,&(SparkWeightdLazyPackOptions){ .expert_pool_cap_bytes = 2u * CHUNK, .timeout_nanoseconds = TIMEOUT },&pack) == SPARK_STATUS_OK);
	assert(pack != 0 && pack->spine_allocation_bytes == pack->manifest.spine_allocation_bytes + 255u);
	assert(SparkWeightdLazyPackDestroy(pack) == SPARK_STATUS_OK);
	pack = 0;
	snprintf(saved,sizeof(saved),"%s.saved",manifest_path);
	assert(rename(manifest_path,saved) == 0);
	assert(SparkWeightdLazyPackCreate(socket_path,&request,&(SparkWeightdLazyPackOptions){ .expert_pool_cap_bytes = 2u * CHUNK, .timeout_nanoseconds = TIMEOUT },&pack) == SPARK_STATUS_NOT_FOUND);
	assert(pack == 0);
	assert(rename(saved,manifest_path) == 0);
	spark_stub_cuda_fail_next_alloc();
	assert(SparkWeightdLazyPackCreate(socket_path,&request,&(SparkWeightdLazyPackOptions){ .expert_pool_cap_bytes = 2u * CHUNK, .timeout_nanoseconds = TIMEOUT, .manifest_check = reject_manifest, .manifest_check_context = &checks },&pack) == SPARK_STATUS_SCHEMA_ERROR);
	assert(pack == 0 && checks == 1u);
	assert(SparkWeightdLazyPackCreate(socket_path,&request,&(SparkWeightdLazyPackOptions){ .expert_pool_cap_bytes = 2u * CHUNK, .timeout_nanoseconds = TIMEOUT },&pack) == SPARK_STATUS_CAPACITY_EXCEEDED);
	assert(pack == 0);
	memset(request.identity.pack_sha256,'b',64u);
	assert(SparkWeightdLazyPackCreate(socket_path,&request,&(SparkWeightdLazyPackOptions){ .expert_pool_cap_bytes = 2u * CHUNK, .timeout_nanoseconds = TIMEOUT },&pack) == SPARK_STATUS_HASH_MISMATCH);
	assert(pack == 0);
	assert(SparkSha256File(path,request.identity.pack_sha256) == SPARK_STATUS_OK);
	snprintf(request.identity.model,sizeof(request.identity.model),"manifest-race-test");
	assert(SparkWeightdLazyPackCreate(socket_path,&request,&(SparkWeightdLazyPackOptions){ .expert_pool_cap_bytes = 2u * CHUNK, .timeout_nanoseconds = TIMEOUT, .manifest_check = change_manifest_after_parse, .manifest_check_context = (void *)manifest_path },&pack) == SPARK_STATUS_HASH_MISMATCH);
	assert(pack == 0);
	assert(change_manifest_after_parse(0,(void *)manifest_path) == SPARK_STATUS_OK);
	snprintf(request.identity.model,sizeof(request.identity.model),"lazy-pack-test");
	assert(SparkWeightdLazyPackCreate(socket_path,&request,&(SparkWeightdLazyPackOptions){ .expert_pool_cap_bytes = 2u * CHUNK, .timeout_nanoseconds = TIMEOUT },&pack) == SPARK_STATUS_OK);
	assert(pack != 0 && pack->attached.resident_bytes == (4u * CHUNK));
	assert(SparkWeightdLazyPackSlice(pack,512u,1u,&pointer) == SPARK_STATUS_OK);
	assert(*(const uint8_t *)pointer == 255u);
	assert(SparkWeightdLazyPackSlice(pack,0u,64u,&pointer) == SPARK_STATUS_NOT_FOUND && pointer == 0);
	{
		const void *pool = 0;
		SparkStatus mapped = SparkWeightdMapPool(pack->map,&pool);
		assert(SparkWeightdLazyPackSlice(pack,512u,1u,&pointer) == SPARK_STATUS_OK);
		void *writable = 0;
		if ( mapped == SPARK_STATUS_OK )
		{
			assert(pack->spine_allocation == 0 && pack->spine_allocation_bytes == 0u && pointer == (const uint8_t *)pool + 512u);
			assert(SparkWeightdLazyPackPrivateSlice(pack,512u,1u,&writable) == SPARK_STATUS_UNSUPPORTED && writable == 0);
		}
		else
		{
			assert(mapped == SPARK_STATUS_UNSUPPORTED && pool == 0 && pack->spine_allocation != 0);
			assert(SparkWeightdLazyPackPrivateSlice(pack,512u,1u,&writable) == SPARK_STATUS_OK && writable == pointer);
		}
	}
	assert(SparkWeightdMapAcquire(pack->map,&key,1u,&lease,TIMEOUT) == SPARK_STATUS_OK);
	assert(SparkWeightdLazyPackDestroy(pack) == SPARK_STATUS_BUSY);
	assert(SparkWeightdLazyPackSlice(pack,512u,1u,&pointer) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkWeightdMapRelease(pack->map,lease,TIMEOUT) == SPARK_STATUS_OK);
	assert(SparkWeightdLazyPackDestroy(pack) == SPARK_STATUS_OK);
}

static void check_budget_contract(SparkWeightdClient *client,const char *path)
{
	SparkWeightdLazyAttachRequest request = {0};
	SparkWeightdLazyAttachResult result;
	SparkWeightdDetachResult detached;
	request.identity.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
	request.identity.arena_bytes = PACK_BYTES;
	memcpy(request.identity.model,"working-set-test",17u);
	assert(SparkSha256File(path,request.identity.pack_sha256) == SPARK_STATUS_OK);
	snprintf(request.pack_path,sizeof(request.pack_path),"%s",path);
	request.expert_pool_bytes = UINT64_MAX;
	assert(SparkWeightdClientAttachLazy(client,&request,&result,TIMEOUT) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(result.arena_count == 0u);
	request.expert_pool_bytes = 5u * CHUNK;
	assert(SparkWeightdClientAttachLazy(client,&request,&result,TIMEOUT) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(result.arena_count == 0u);
	request.expert_pool_bytes = 2u * CHUNK;
	assert(SparkWeightdClientAttachLazy(client,&request,&result,TIMEOUT) == SPARK_STATUS_OK);
	{
		uint64_t live_generation = result.arena_generation;
		SparkWeightdLazyAttachResult mismatch;
		request.expert_pool_bytes = 3u * CHUNK;
		assert(SparkWeightdClientAttachLazy(client,&request,&mismatch,TIMEOUT) == SPARK_STATUS_INVALID_ARGUMENT);
		request.expert_pool_bytes = CHUNK;
		assert(SparkWeightdClientAttachLazy(client,&request,&mismatch,TIMEOUT) == SPARK_STATUS_INVALID_ARGUMENT);
		assert(SparkWeightdClientDetach(client,live_generation,&detached,TIMEOUT) == SPARK_STATUS_OK);
		assert(detached.status == SPARK_STATUS_OK);
		request.expert_pool_bytes = 3u * CHUNK;
		assert(SparkWeightdClientAttachLazy(client,&request,&result,TIMEOUT) == SPARK_STATUS_OK);
		assert(result.loaded_from_pack == 1u && result.arena_generation != live_generation && result.expert_pool_bytes == 3u * CHUNK && result.arena_count == 1u);
		assert(SparkWeightdClientDetach(client,result.arena_generation,&detached,TIMEOUT) == SPARK_STATUS_OK && detached.status == SPARK_STATUS_OK);
		request.expert_pool_bytes = CHUNK;
		assert(SparkWeightdClientAttachLazy(client,&request,&result,TIMEOUT) == SPARK_STATUS_OK);
		assert(result.loaded_from_pack == 1u && result.expert_pool_bytes == CHUNK && result.arena_count == 1u);
		assert(SparkWeightdClientDetach(client,result.arena_generation,&detached,TIMEOUT) == SPARK_STATUS_OK && detached.status == SPARK_STATUS_OK);
	}
	request.expert_pool_bytes = 2u * CHUNK;
	assert(SparkWeightdClientAttachLazy(client,&request,&result,TIMEOUT) == SPARK_STATUS_OK);
	assert(SparkWeightdClientDetach(client,result.arena_generation,&detached,TIMEOUT) == SPARK_STATUS_OK);
	assert(detached.status == SPARK_STATUS_OK);
	assert(result.expert_pool_bytes == 2u * CHUNK);
}


#define POOL_PACK_BYTES ((6u * CHUNK) + 1024u)

static void write_pool_fixture(const char *path,const char *manifest_path,uint32_t ranges)
{
	FILE *pack = fopen(path,"wb"),*manifest = fopen(manifest_path,"wb");
	uint32_t header[4] = {SPARK_WEIGHTD_EXPERT_MANIFEST_MAGIC,2u,ranges,0u};
	assert(pack != 0 && manifest != 0);
	assert(ftruncate(fileno(pack),POOL_PACK_BYTES) == 0);
	assert(fwrite(header,1u,sizeof(header),manifest) == sizeof(header));
	if ( ranges != 0u )
	{
		write_range(pack,manifest,0u,0u,CHUNK - 32u);
		write_range(pack,manifest,1u,0u,4u * CHUNK);
		write_range(pack,manifest,2u,0u,(4u * CHUNK) + 64u);
	}
	assert(fclose(pack) == 0 && fclose(manifest) == 0);
}

static SparkStatus create_sized(const char *socket_path,SparkWeightdLazyAttachRequest *request,const char *model,uint64_t cap,
    SparkWeightdLazyPack **pack,const char *expected_log)
{
	TestStderrCapture capture;
	SparkStatus status;
	char *text;
	snprintf(request->identity.model,sizeof(request->identity.model),"%s",model);
	assert(SparkWeightdIdentityPrepare(&request->identity) == SPARK_STATUS_OK);
	TestStderrCaptureBegin(&capture);
	status = SparkWeightdLazyPackCreate(socket_path,request,&(SparkWeightdLazyPackOptions){ .expert_pool_cap_bytes = cap, .timeout_nanoseconds = TIMEOUT },pack);
	text = TestStderrCaptureEnd(&capture);
	if ( strstr(text,expected_log) == 0 )
	{
		fprintf(stderr,"FAIL pool sizing for %s: stderr lacks \"%s\"\n",model,expected_log);
		abort();
	}
	free(text);
	return(status);
}

static void check_pool_sizing(void)
{
	char root[] = "/tmp/weightd-pool-size-XXXXXX",path[256],manifest[272],spine_path[256],spine_manifest[272],socket_path[256],receipt[280];
	SparkWeightdServerConfig config = {0};
	SparkWeightdLazyAttachRequest request = {0};
	SparkWeightdLazyAttachResult probe;
	SparkWeightdLazyPack *first = 0,*second = 0,*capped = 0;
	SparkWeightdClient *client;
	TestServer state = {0};
	pthread_t thread;
	const uint64_t exact = 3u * CHUNK,whole = POOL_PACK_BYTES + CHUNK,used = 7u * CHUNK;
	assert(mkdtemp(root) != 0);
	snprintf(path,sizeof(path),"%s/pack",root);
	snprintf(manifest,sizeof(manifest),"%s.experts",path);
	snprintf(spine_path,sizeof(spine_path),"%s/spine",root);
	snprintf(spine_manifest,sizeof(spine_manifest),"%s.experts",spine_path);
	snprintf(socket_path,sizeof(socket_path),"%s/socket",root);
	write_pool_fixture(path,manifest,3u);
	write_pool_fixture(spine_path,spine_manifest,0u);
	config.socket_path = socket_path;
	config.device_bytes_max = (16u * CHUNK);
	assert(SparkWeightdServerCreate(&config,&state.server) == SPARK_STATUS_OK);
	assert(pthread_create(&thread,0,run_server,&state) == 0);
	request.identity.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
	request.identity.arena_bytes = POOL_PACK_BYTES;
	assert(SparkSha256File(path,request.identity.pack_sha256) == SPARK_STATUS_OK);
	snprintf(request.pack_path,sizeof(request.pack_path),"%s",path);

	assert(create_sized(socket_path,&request,"pool-exact",0u,&first,"weightd pool exact=6291456 cap=none used=14680064 mode=whole-arena\n") == SPARK_STATUS_OK);
	assert(first->pool.exact_bytes == exact && first->pool.cap_bytes == 0u && first->pool.whole_arena == 1u);
	assert(first->pool.request_bytes == whole && first->pool.used_bytes == used);
	assert(first->attached.expert_pool_bytes == whole && first->attached.loaded_from_pack == 1u);
	assert(create_sized(socket_path,&request,"pool-exact",0u,&second,"weightd pool exact=6291456 cap=none used=14680064 mode=whole-arena\n") == SPARK_STATUS_OK);
	assert(second->attached.arena_generation == first->attached.arena_generation && second->attached.refcount == 2u);
	assert(SparkWeightdLazyPackDestroy(second) == SPARK_STATUS_OK);
	assert(SparkWeightdLazyPackDestroy(first) == SPARK_STATUS_OK);

	assert(create_sized(socket_path,&request,"pool-capped",2u * CHUNK,&capped,"weightd pool exact=6291456 cap=4194304 used=4194304 mode=slots\n") == SPARK_STATUS_OK);
	assert(capped->pool.request_bytes == 2u * CHUNK && capped->pool.whole_arena == 0u);
	assert(capped->attached.expert_pool_bytes == 2u * CHUNK && capped->attached.resident_bytes >= 2u * CHUNK);
	assert(SparkWeightdLazyPackDestroy(capped) == SPARK_STATUS_OK);
	capped = 0;

	assert(create_sized(socket_path,&request,"pool-refused",4u * CHUNK,&capped,
	    "weightd pool refused: cap=8388608 is larger than exact=6291456, the 2097152-byte chunks the pack's expert ranges touch; a larger cap only wastes memory\n") == SPARK_STATUS_INVALID_ARGUMENT);
	assert(capped == 0);
	assert(SparkWeightdClientConnect(socket_path,&client,0) == SPARK_STATUS_OK);
	memset(&probe,0,sizeof(probe));
	request.expert_pool_bytes = 4u * CHUNK;
	assert(SparkWeightdClientAttachLazyShared(client,&request,&probe,TIMEOUT) == SPARK_STATUS_NOT_FOUND);
	request.expert_pool_bytes = 0u;
	SparkWeightdClientClose(client);
	assert(create_sized(socket_path,&request,"pool-ragged",CHUNK + 4096u,&capped,
	    "weightd pool refused: cap=2101248 is not a whole number of 2097152-byte chunks (exact=6291456)\n") == SPARK_STATUS_INVALID_ARGUMENT);
	assert(capped == 0);

	assert(SparkSha256File(spine_path,request.identity.pack_sha256) == SPARK_STATUS_OK);
	snprintf(request.pack_path,sizeof(request.pack_path),"%s",spine_path);
	assert(create_sized(socket_path,&request,"pool-spine-only",0u,&first,"weightd pool exact=2097152 cap=none used=2097152 mode=slots\n") == SPARK_STATUS_OK);
	assert(first->pool.exact_bytes == CHUNK && first->pool.request_bytes == CHUNK && first->attached.expert_pool_bytes == CHUNK);
	assert(SparkWeightdLazyPackDestroy(first) == SPARK_STATUS_OK);
	assert(create_sized(socket_path,&request,"pool-spine-capped",2u * CHUNK,&first,
	    "weightd pool refused: cap=4194304 is larger than exact=2097152") == SPARK_STATUS_INVALID_ARGUMENT);
	assert(first == 0);

	__atomic_store_n(&state.stop,1,__ATOMIC_SEQ_CST);
	assert(pthread_join(thread,0) == 0);
	SparkWeightdServerDestroy(state.server);
	assert(spark_stub_cuda_outstanding_allocs() == 0u);
	for (uint32_t i=0u; i<2u; i++)
	{
		const char *name = i == 0u ? path : spine_path;
		char wset[272];
		snprintf(wset,sizeof(wset),"%s.wset",name);
		(void)unlink(wset);
		assert(snprintf(receipt,sizeof(receipt),"%s.verified",name) > 0);
		(void)unlink(receipt);
	}
	assert(unlink(manifest) == 0 && unlink(path) == 0 && unlink(spine_manifest) == 0 && unlink(spine_path) == 0 && rmdir(root) == 0);
}


static void check_spine_residency_modes(const char *path,const char *manifest_path,const char *socket_path)
{
	uint32_t full;
	for (full=0u; full<2u; full++)
	{
		TestServer state = {0};
		SparkWeightdServerConfig config = {0};
		SparkWeightdLazyAttachRequest request = {0};
		SparkWeightdLazyPack *pack = 0;
		SparkWeightdManifest manifest;
		SparkWeightdExpertKey key = {0u,0u};
		const void *pointer;
		pthread_t thread;
		uint64_t lease;
		config.socket_path = socket_path;
		config.device_bytes_max = (full ? 5u : 2u) * CHUNK;
		request.identity.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
		request.identity.arena_bytes = PACK_BYTES;
		snprintf(request.identity.model,sizeof(request.identity.model),"spine-mode-%u",full);
		assert(SparkSha256File(path,request.identity.pack_sha256) == SPARK_STATUS_OK);
		assert(SparkWeightdIdentityPrepare(&request.identity) == SPARK_STATUS_OK);
		snprintf(request.pack_path,sizeof(request.pack_path),"%s",path);
		assert(SparkWeightdServerCreate(&config,&state.server) == SPARK_STATUS_OK);
		assert(pthread_create(&thread,0,run_server,&state) == 0);
		assert(SparkWeightdLazyPackCreate(socket_path,&request,&(SparkWeightdLazyPackOptions){ .expert_pool_cap_bytes = full ? 0u : 2u * CHUNK, .timeout_nanoseconds = TIMEOUT },&pack) == SPARK_STATUS_OK);
		assert(pack->attached.expert_pool_bytes == (full ? PACK_BYTES + CHUNK : 2u * CHUNK));
		assert(pack->attached.resident_bytes == (full ? 4u * CHUNK : 2u * CHUNK));
		assert(SparkWeightdManifestLoad(manifest_path,PACK_BYTES,&manifest) == SPARK_STATUS_OK);
		for (uint32_t i=0u; i<manifest.spine_count; i++)
		{
			const SparkWeightdSpan *span = &manifest.spine[i];
			uint8_t *expected = malloc((size_t)span->bytes);
			int fd = open(path,O_RDONLY);
			assert(expected != 0 && fd >= 0);
			assert(pread(fd,expected,(size_t)span->bytes,(off_t)span->offset) == (ssize_t)span->bytes);
			assert(SparkWeightdLazyPackSlice(pack,span->offset,span->bytes,&pointer) == SPARK_STATUS_OK);
			assert(memcmp(pointer,expected,(size_t)span->bytes) == 0);
			free(expected);
			assert(close(fd) == 0);
		}
		SparkWeightdManifestDestroy(&manifest);
		assert(SparkWeightdMapAcquire(pack->map,&key,1u,&lease,TIMEOUT) == SPARK_STATUS_OK);
		assert(SparkWeightdMapRelease(pack->map,lease,TIMEOUT) == SPARK_STATUS_OK);
		assert(SparkWeightdLazyPackDestroy(pack) == SPARK_STATUS_OK);
		__atomic_store_n(&state.stop,1,__ATOMIC_SEQ_CST);
		assert(pthread_join(thread,0) == 0);
		SparkWeightdServerDestroy(state.server);
		assert(spark_stub_cuda_outstanding_allocs() == 0u);
	}
}

int main(int argc,char **argv)
{
	char root[] = "/tmp/weightd-set-XXXXXX",path[256],manifest[272],socket_path[256],wset[272],receipt[280];
	TestServer state = {0};
	SparkWeightdServerConfig config = {0};
	SparkWeightdClient *a,*b;
	pthread_t thread;
	uint64_t generation,base,other_base;
	if ( argc > 1 ) working_set_seed = strtoull(argv[1],0,0);
	if ( argc > 2 ) working_set_rounds = (uint32_t)strtoul(argv[2],0,0);
	assert(mkdtemp(root) != 0);
	snprintf(path,sizeof(path),"%s/pack",root);
	snprintf(manifest,sizeof(manifest),"%s.experts",path);
	snprintf(wset,sizeof(wset),"%s.wset",path);
	snprintf(socket_path,sizeof(socket_path),"%s/socket",root);
	write_fixture(path,manifest);
	assert(SparkWeightdDeviceOpen() == SPARK_STATUS_OK);
	check_spine_preload(path,manifest);
	check_spine_load(path,manifest);
	check_spine_residency_modes(path,manifest,socket_path);
	config.socket_path = socket_path;
	config.device_bytes_max = (4u * CHUNK);
	assert(SparkWeightdServerCreate(&config,&state.server) == SPARK_STATUS_OK);
	assert(pthread_create(&thread,0,run_server,&state) == 0);
	assert(SparkWeightdClientConnect(socket_path,&a,0) == SPARK_STATUS_OK);
	assert(SparkWeightdClientConnect(socket_path,&b,0) == SPARK_STATUS_OK);
	check_budget_contract(a,path);
	generation = attach(a,path,&base);
	assert(attach(b,path,&other_base) == generation && other_base == base);
	check_two_clients(a,b,generation,base);
	check_transaction(a,generation,base);
	check_seeded_leases(a,b,generation,base);
	check_map_lifetime(a,generation,base);
	check_orphan(a,generation,base,socket_path,path);
	SparkWeightdClientClose(b);
	__atomic_store_n(&state.stop,1,__ATOMIC_SEQ_CST);
	assert(pthread_join(thread,0) == 0);
	SparkWeightdServerDestroy(state.server);
	assert(spark_stub_cuda_outstanding_allocs() == 0u);
	state.stop = 0;
	assert(SparkWeightdServerCreate(&config,&state.server) == SPARK_STATUS_OK);
	assert(pthread_create(&thread,0,run_server,&state) == 0);
	check_lazy_pack(socket_path,path,manifest);
	__atomic_store_n(&state.stop,1,__ATOMIC_SEQ_CST);
	assert(pthread_join(thread,0) == 0);
	SparkWeightdServerDestroy(state.server);
	assert(spark_stub_cuda_outstanding_allocs() == 0u);
	assert(snprintf(receipt,sizeof(receipt),"%s.verified",path) > 0);
	(void)unlink(receipt);
	assert(unlink(manifest) == 0 && unlink(path) == 0 && unlink(wset) == 0 && rmdir(root) == 0);
	check_map_eviction();
	check_cold_reclaim_order();
	check_many_exports();
	check_pooled_attach();
	check_shared_attach();
	check_large_range_verification();
	check_pool_sizing();
	puts("PASS working-set IPC: all ranges, leases, rollback, scoped imports, 65-chunk exports, pooled single-alloc attach and read-only shared attach");
	return(0);
}
