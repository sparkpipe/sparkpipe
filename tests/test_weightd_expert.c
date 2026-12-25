
#include <assert.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "cuda_runtime.h"
#include "sparkpipe/spark_ck128.h"
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_weightd.h"
#include "tests/test_stderr_capture.h"

#define SPARK_TEST_EXPERT_BYTES (512ull * 1024ull)
#define SPARK_TEST_EXPERTS_PER_MODEL 8u
#define SPARK_TEST_ARENA_BYTES \
    (SPARK_TEST_EXPERT_BYTES * SPARK_TEST_EXPERTS_PER_MODEL)
#define SPARK_TEST_CEILING_BYTES (8ull * 1024ull * 1024ull)
#define SPARK_TEST_POOL_BYTES (5ull * 512ull * 1024ull)
#define SPARK_TEST_CHUNK_BYTES (2ull * 1024ull * 1024ull)
#define SPARK_TEST_TIMEOUT_NS 10000000000ull

void spark_stub_cuda_reset_faults(void);
uint32_t spark_stub_cuda_outstanding_allocs(void);

typedef struct SparkTestServerThread
{
    SparkWeightdServer *server;
    volatile sig_atomic_t stop;
    SparkStatus run_status;
} SparkTestServerThread;

static void *SparkTestServerThreadMain(void *raw_context)
{
    SparkTestServerThread *context = (SparkTestServerThread *)raw_context;
    context->run_status = SparkWeightdServerRun(context->server, &context->stop);
    return 0;
}

static const char *SparkTestMeminfoPath(void)
{
    static char path[96];
    FILE *file;
    if (access(SPARK_WEIGHTD_MEMINFO_PATH, R_OK) == 0)
        return SPARK_WEIGHTD_MEMINFO_PATH;
    if (path[0] == '\0')
    {
        snprintf(path, sizeof(path), "/tmp/spark_weightd_expert_meminfo_%ld", (long)getpid());
        file = fopen(path, "w");
        assert(file != 0 && fprintf(file, "MemTotal: 134217728 kB\nMemAvailable: 134217728 kB\n") > 0 && fclose(file) == 0);
    }
    return path;
}

static void SparkTestStartServer(SparkTestServerThread *thread_context,
    pthread_t *thread_handle,
    const char *socket_path,
    uint64_t ceiling_bytes,
    uint64_t kv_reserve_bytes)
{
    SparkWeightdServerConfig config;
    memset(&config, 0, sizeof(config));
    config.socket_path = socket_path;
    config.meminfo_path = SparkTestMeminfoPath();
    config.device_bytes_max = ceiling_bytes;
    config.kv_reserve_bytes = kv_reserve_bytes;
    assert(SparkWeightdServerCreate(&config, &thread_context->server) ==
        SPARK_STATUS_OK);
    thread_context->stop = 0;
    thread_context->run_status = SPARK_STATUS_OK;
    assert(pthread_create(thread_handle, 0, SparkTestServerThreadMain,
        thread_context) == 0);
}

static void SparkTestStopServer(SparkTestServerThread *thread_context,
    pthread_t thread_handle)
{
    __atomic_store_n(&thread_context->stop, 1, __ATOMIC_SEQ_CST);
    assert(pthread_join(thread_handle, 0) == 0);
    assert(thread_context->run_status == SPARK_STATUS_OK);
    SparkWeightdServerDestroy(thread_context->server);
    thread_context->server = 0;
    assert(spark_stub_cuda_outstanding_allocs() == 0u);
}

static uint8_t SparkTestExpertByte(uint32_t model_seed,
    uint32_t layer,
    uint32_t expert,
    uint64_t index)
{
    uint64_t mixed = model_seed * 2654435761ull + layer * 40503ull +
        expert * 2246822519ull + index * 3266489917ull;
    return (uint8_t)((mixed >> 24) ^ (mixed >> 7));
}

static void SparkTestFillExpert(uint32_t model_seed,
    uint32_t layer,
    uint32_t expert,
    uint8_t *buffer)
{
    uint64_t index;
    for (index = 0; index < SPARK_TEST_EXPERT_BYTES; index++)
    {
        buffer[index] = SparkTestExpertByte(model_seed, layer, expert, index);
    }
}

static void SparkTestWritePack(const char *path,
    uint32_t model_seed,
    uint32_t layer,
    uint32_t stale_digest_expert,
    char sha_hex[SPARK_SHA256_HEX_BYTES])
{
    static uint8_t staging[SPARK_TEST_EXPERT_BYTES];
    uint8_t header[16];
    uint8_t record[48];
    uint8_t digest[16];
    SparkCk128Context context;
    FILE *file;
    FILE *manifest;
    char manifest_path[1024];
    uint32_t expert;
    uint32_t digest_seed;

    file = fopen(path, "wb");
    assert(file != 0);
    for (expert = 0u; expert < SPARK_TEST_EXPERTS_PER_MODEL; expert++)
    {
        SparkTestFillExpert(model_seed, layer, expert, staging);
        assert(fwrite(staging, 1u, (size_t)SPARK_TEST_EXPERT_BYTES, file) ==
            (size_t)SPARK_TEST_EXPERT_BYTES);
    }
    assert(fclose(file) == 0);
    assert(SparkSha256File(path, sha_hex) == SPARK_STATUS_OK);

    assert(snprintf(manifest_path, sizeof(manifest_path), "%s.experts",
        path) > 0);
    manifest = fopen(manifest_path, "wb");
    assert(manifest != 0);
    memset(header, 0, sizeof(header));
    memcpy(header + 0u, &(uint32_t){SPARK_WEIGHTD_EXPERT_MANIFEST_MAGIC}, 4u);
    memcpy(header + 4u, &(uint32_t){SPARK_WEIGHTD_RANGE_MANIFEST_VERSION}, 4u);
    memcpy(header + 8u, &(uint32_t){SPARK_TEST_EXPERTS_PER_MODEL}, 4u);
    assert(fwrite(header, 1u, sizeof(header), manifest) == sizeof(header));
    for (expert = 0u; expert < SPARK_TEST_EXPERTS_PER_MODEL; expert++)
    {
        uint64_t offset = (uint64_t)expert * SPARK_TEST_EXPERT_BYTES;
        uint64_t expert_bytes = SPARK_TEST_EXPERT_BYTES;
        digest_seed = expert == stale_digest_expert ? model_seed + 1u
            : model_seed;
        SparkTestFillExpert(digest_seed, layer, expert, staging);
        SparkCk128Initialize(&context);
        SparkCk128Update(&context, staging, (size_t)SPARK_TEST_EXPERT_BYTES);
        SparkCk128Finalize(&context, digest);
        memset(record, 0, sizeof(record));
        memcpy(record + 0u, &layer, 4u);
        memcpy(record + 4u, &expert, 4u);
        memcpy(record + 16u, &offset, 8u);
        memcpy(record + 24u, &expert_bytes, 8u);
        memcpy(record + 32u, digest, 16u);
        assert(fwrite(record, 1u, sizeof(record), manifest) == sizeof(record));
    }
    assert(fclose(manifest) == 0);
}

static void SparkTestRewritePackGrown(const char *path,
    uint32_t model_seed,
    uint32_t layer)
{
    static uint8_t staging[SPARK_TEST_EXPERT_BYTES];
    FILE *file;
    uint32_t expert;
    uint8_t extra = 0x5Au;

    file = fopen(path, "wb");
    assert(file != 0);
    for (expert = 0u; expert < SPARK_TEST_EXPERTS_PER_MODEL; expert++)
    {
        SparkTestFillExpert(model_seed, layer, expert, staging);
        assert(fwrite(staging, 1u, (size_t)SPARK_TEST_EXPERT_BYTES, file) ==
            (size_t)SPARK_TEST_EXPERT_BYTES);
    }
    assert(fwrite(&extra, 1u, 1u, file) == 1u);
    assert(fclose(file) == 0);
}

static void SparkTestMakeIdentity(SparkWeightdIdentity *identity,
    const char *model,
    const char *pack_sha256,
    uint64_t arena_bytes)
{
    memset(identity, 0, sizeof(*identity));
    snprintf(identity->model, SPARK_WEIGHTD_ID_BYTES, "%s", model);
    snprintf(identity->revision, SPARK_WEIGHTD_REVISION_BYTES, "r1");
    identity->topology = 16u;
    identity->abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
    identity->geometry_fingerprint = 0x504F4355ull;
    memcpy(identity->pack_sha256, pack_sha256,
        strlen(pack_sha256) + 1u);
    identity->arena_bytes = arena_bytes;
    assert(SparkWeightdIdentityPrepare(identity) == SPARK_STATUS_OK);
}

static void SparkTestLazyAttach(SparkWeightdClient *client,
    const SparkWeightdIdentity *identity,
    const char *pack_path,
    uint64_t pool_bytes,
    SparkWeightdLazyAttachResult *result)
{
    SparkWeightdLazyAttachRequest request;
    memset(&request, 0, sizeof(request));
    request.identity = *identity;
    snprintf(request.pack_path, SPARK_WEIGHTD_PATH_BYTES, "%s", pack_path);
    request.expert_pool_bytes = pool_bytes;
    memset(result, 0, sizeof(*result));
    assert(SparkWeightdClientAttachLazy(client, &request, result,
        SPARK_TEST_TIMEOUT_NS) == result->status);
}

static void SparkTestAcquireReadRelease(SparkWeightdClient *client,const SparkWeightdLazyAttachResult *attached,uint32_t layer,uint32_t expert,uint32_t seed,SparkStatus expected_status)
{
	SparkWeightdExpertKey key = {layer,expert};
	SparkWeightdWorkingSetResult result,released;
	static uint8_t expected[SPARK_TEST_EXPERT_BYTES],observed[SPARK_TEST_EXPERT_BYTES];
	assert(SparkWeightdClientAcquire(client,attached->arena_generation,&key,1u,&result,SPARK_TEST_TIMEOUT_NS) == expected_status);
	assert(result.status == expected_status);
	if ( expected_status != SPARK_STATUS_OK )
	{
		assert(result.lease_identifier == 0u);
		return;
	}
	assert(result.lease_identifier != 0u && result.resident_bytes <= SPARK_TEST_CEILING_BYTES);
	// Same-process CUDA-stub oracle; real consumer imports are tested separately.
	assert(cudaMemcpy(observed,(const void *)(uintptr_t)(attached->device_handle + (expert * SPARK_TEST_EXPERT_BYTES)),sizeof(observed),cudaMemcpyDeviceToHost) == cudaSuccess);
	SparkTestFillExpert(seed,layer,expert,expected);
	assert(memcmp(observed,expected,sizeof(observed)) == 0);
	assert(SparkWeightdClientRelease(client,attached->arena_generation,result.lease_identifier,&released,SPARK_TEST_TIMEOUT_NS) == SPARK_STATUS_OK);
}

static SparkStatus SparkTestKvAttach(SparkWeightdClient *client,uint64_t bytes,SparkWeightdKvPoolGrant *grant)
{
    SparkWeightdKvPoolRequest request;
    memset(&request,0,sizeof(request));
    memset(request.key,0x5A,sizeof(request.key));
    request.device_bytes = bytes;
    request.minimum_bytes = bytes;
    request.chunk_bytes = SPARK_TEST_CHUNK_BYTES;
    request.label = "kv-lend-lazy";
    return(SparkWeightdClientKvPoolAttach(client,&request,grant,SPARK_TEST_TIMEOUT_NS));
}

static void SparkTestLazyKvLending(const SparkWeightdIdentity *first,const char *first_path,const SparkWeightdIdentity *second,const char *second_path)
{
    static const char *const socket_path = "/tmp/spark_weightd_expert_kv_lend.sock";
    SparkTestServerThread server;
    pthread_t server_thread;
    SparkWeightdHelloResult hello;
    SparkWeightdLazyAttachResult attach;
    SparkWeightdKvPoolGrant grant;
    SparkWeightdClient *weights,*kv;
    uint32_t index;

    (void)unlink(socket_path);
    SparkTestStartServer(&server,&server_thread,socket_path,8u * SPARK_TEST_CHUNK_BYTES,SPARK_TEST_CHUNK_BYTES);
    assert(SparkWeightdClientConnect(socket_path,&weights,&hello) == SPARK_STATUS_OK && hello.status == SPARK_STATUS_OK);
    assert(SparkWeightdClientConnect(socket_path,&kv,&hello) == SPARK_STATUS_OK && hello.status == SPARK_STATUS_OK);
    SparkTestLazyAttach(weights,first,first_path,3u * SPARK_TEST_CHUNK_BYTES,&attach);
    assert(attach.status == SPARK_STATUS_OK && attach.resident_bytes == SPARK_TEST_ARENA_BYTES);
    assert(SparkTestKvAttach(kv,5u * SPARK_TEST_CHUNK_BYTES,&grant) == SPARK_STATUS_OK && grant.chunk_count == 5u);
    assert(SparkWeightdServerKvCommittedBytes(server.server) == 5u * SPARK_TEST_CHUNK_BYTES);
    if (grant.metadata_fd >= 0)
        (void)close(grant.metadata_fd);
    SparkWeightdClientClose(kv);
    for (index = 0u; index < 500u; index++)
    {
        SparkTestLazyAttach(weights,second,second_path,5u * SPARK_TEST_CHUNK_BYTES,&attach);
        if (attach.status == SPARK_STATUS_OK)
            break;
        assert(attach.status == SPARK_STATUS_CAPACITY_EXCEEDED);
        usleep(2000u);
    }
    assert(attach.status == SPARK_STATUS_OK && attach.arena_count == 2u && attach.resident_bytes == 2u * SPARK_TEST_ARENA_BYTES);
    assert(SparkWeightdServerKvCommittedBytes(server.server) == 0u && SparkWeightdServerKvPoolCount(server.server) == 0u);
    SparkWeightdClientClose(weights);
    SparkTestStopServer(&server,server_thread);
    (void)unlink(socket_path);
    printf("weightd kv lending beside a premapped expert pool: the KV limit counts the arena's one allocation, and a lazy attach whose pool fits the ceiling less the reserve but not beside a lent KV pool waits while the pool is owned and releases it once detached\n");
}

static void SparkTestPoolSwitch(const SparkWeightdIdentity *identity,const char *path,const char *hex)
{
    static const char *const socket_path = "/tmp/spark_weightd_expert_switch.sock";
    const uint64_t whole = SPARK_TEST_ARENA_BYTES + SPARK_TEST_CHUNK_BYTES;
    SparkTestServerThread server;
    pthread_t server_thread;
    SparkWeightdHelloResult hello;
    SparkWeightdLazyAttachResult slot,refused,arena,back;
    SparkWeightdDetachResult detached;
    SparkWeightdReclaimResult reclaimed;
    SparkWeightdResidency residency;
    SparkWeightdWorkingSetResult leased,released;
    SparkWeightdExpertKey keys[SPARK_TEST_EXPERTS_PER_MODEL];
    SparkWeightdClient *lane,*other;
    uint32_t expert;

    (void)unlink(socket_path);
    SparkTestStartServer(&server,&server_thread,socket_path,SPARK_TEST_CEILING_BYTES,0ull);
    assert(SparkWeightdClientConnect(socket_path,&lane,&hello) == SPARK_STATUS_OK && hello.status == SPARK_STATUS_OK);
    assert(SparkWeightdClientConnect(socket_path,&other,&hello) == SPARK_STATUS_OK && hello.status == SPARK_STATUS_OK);
    SparkTestLazyAttach(lane,identity,path,SPARK_TEST_POOL_BYTES,&slot);
    assert(slot.status == SPARK_STATUS_OK && slot.refcount == 1u);
    SparkTestLazyAttach(other,identity,path,whole,&refused);
    assert(refused.status == SPARK_STATUS_INVALID_ARGUMENT);
    assert(SparkWeightdClientReclaimPack(other,hex,&reclaimed,SPARK_TEST_TIMEOUT_NS) == SPARK_STATUS_OK);
    assert(reclaimed.status == SPARK_STATUS_OK && reclaimed.reclaimed_arena_count == 0u && reclaimed.busy_arena_count == 1u);
    keys[0].layer = 3u;
    keys[0].expert = 1u;
    assert(SparkWeightdClientAcquire(lane,slot.arena_generation,keys,1u,&leased,SPARK_TEST_TIMEOUT_NS) == SPARK_STATUS_OK && leased.status == SPARK_STATUS_OK);
    assert(SparkWeightdClientDetach(lane,slot.arena_generation,&detached,SPARK_TEST_TIMEOUT_NS) == SPARK_STATUS_OK && detached.status == SPARK_STATUS_BUSY);
    assert(SparkWeightdClientRelease(lane,slot.arena_generation,leased.lease_identifier,&released,SPARK_TEST_TIMEOUT_NS) == SPARK_STATUS_OK);
    assert(SparkWeightdClientDetach(lane,slot.arena_generation,&detached,SPARK_TEST_TIMEOUT_NS) == SPARK_STATUS_OK);
    assert(detached.status == SPARK_STATUS_OK && detached.refcount == 0u);
    assert(SparkWeightdClientReclaimPack(other,hex,&reclaimed,SPARK_TEST_TIMEOUT_NS) == SPARK_STATUS_OK);
    assert(reclaimed.status == SPARK_STATUS_OK && reclaimed.reclaimed_arena_count == 1u && reclaimed.busy_arena_count == 0u && reclaimed.arena_count == 0u);
    SparkTestLazyAttach(lane,identity,path,whole,&arena);
    assert(arena.status == SPARK_STATUS_OK && arena.arena_generation != slot.arena_generation && arena.refcount == 1u);
    assert(SparkWeightdClientResidency(lane,arena.arena_generation,&residency,SPARK_TEST_TIMEOUT_NS) == SPARK_STATUS_OK);
    assert(residency.fixed_pool != 0u && residency.group_count == SPARK_TEST_EXPERTS_PER_MODEL && residency.present_count < residency.group_count);
    for (expert = 0u; expert < SPARK_TEST_EXPERTS_PER_MODEL; expert++)
    {
        keys[expert].layer = 3u;
        keys[expert].expert = expert;
    }
    assert(SparkWeightdClientAcquire(other,arena.arena_generation,keys,SPARK_TEST_EXPERTS_PER_MODEL,&leased,SPARK_TEST_TIMEOUT_NS) == SPARK_STATUS_NOT_FOUND ||
        leased.status != SPARK_STATUS_OK);
    SparkTestLazyAttach(other,identity,path,whole,&refused);
    assert(refused.status == SPARK_STATUS_OK && refused.arena_generation == arena.arena_generation && refused.refcount == 2u);
    assert(SparkWeightdClientAcquire(other,arena.arena_generation,keys,SPARK_TEST_EXPERTS_PER_MODEL,&leased,SPARK_TEST_TIMEOUT_NS) == SPARK_STATUS_OK && leased.status == SPARK_STATUS_OK);
    assert(SparkWeightdClientRelease(other,arena.arena_generation,leased.lease_identifier,&released,SPARK_TEST_TIMEOUT_NS) == SPARK_STATUS_OK);
    assert(SparkWeightdClientDetach(other,arena.arena_generation,&detached,SPARK_TEST_TIMEOUT_NS) == SPARK_STATUS_OK && detached.refcount == 1u);
    assert(SparkWeightdClientResidency(lane,arena.arena_generation,&residency,SPARK_TEST_TIMEOUT_NS) == SPARK_STATUS_OK);
    assert(residency.fixed_pool != 0u && residency.present_count == residency.group_count);
    assert(SparkWeightdClientDetach(lane,arena.arena_generation,&detached,SPARK_TEST_TIMEOUT_NS) == SPARK_STATUS_OK && detached.refcount == 0u);
    SparkTestLazyAttach(lane,identity,path,SPARK_TEST_POOL_BYTES,&back);
    assert(back.status == SPARK_STATUS_OK && back.loaded_from_pack == 1u && back.arena_generation != arena.arena_generation && back.arena_count == 1u && back.expert_pool_bytes == SPARK_TEST_POOL_BYTES);
    SparkWeightdClientClose(other);
    SparkWeightdClientClose(lane);
    SparkTestStopServer(&server,server_thread);
    (void)unlink(socket_path);
    printf("weightd pool switch: a live arena keeps its pool and its reclaim reports it busy; a lease makes detach busy; after detach either pack reclaim or direct different-pool re-attach replaces the unreferenced arena cleanly\n");
}

static void SparkTestAcquireFailureDiagnostics(void)
{
    static const char *const socket_path = "/tmp/spark_weightd_expert_diag.sock";
    static const char *const big_path = "/tmp/spark_weightd_expert_big.bin";
    static const char *const holder_path = "/tmp/spark_weightd_expert_holder.bin";
    static uint8_t chunk_buf[SPARK_TEST_EXPERT_BYTES];
    static char big_hex[SPARK_SHA256_HEX_BYTES];
    static char holder_hex[SPARK_SHA256_HEX_BYTES];
    const uint32_t big_experts = 12u;
    const uint64_t big_arena_bytes = (uint64_t)big_experts * SPARK_TEST_EXPERT_BYTES;
    SparkWeightdIdentity big_id, holder_id;
    SparkTestServerThread server;
    pthread_t server_thread;
    SparkWeightdHelloResult hello;
    SparkWeightdLazyAttachResult holder_attach, big_attach;
    SparkWeightdWorkingSetResult acq;
    SparkWeightdExpertKey keys[2] = {{4u, 0u}, {4u, 4u}};
    SparkWeightdClient *client;
    TestStderrCapture capture;
    char *stderr_text;
    FILE *file, *manifest;
    char manifest_path[1024];
    uint8_t header[16], record[48], digest[16];
    SparkCk128Context ctx;
    uint32_t expert, layer = 4u;

    file = fopen(big_path, "wb");
    assert(file != 0);
    for (expert = 0u; expert < big_experts; expert++)
    {
        SparkTestFillExpert(73u, layer, expert, chunk_buf);
        assert(fwrite(chunk_buf, 1u, (size_t)SPARK_TEST_EXPERT_BYTES, file) == (size_t)SPARK_TEST_EXPERT_BYTES);
    }
    assert(fclose(file) == 0);
    assert(SparkSha256File(big_path, big_hex) == SPARK_STATUS_OK);
    assert(snprintf(manifest_path, sizeof(manifest_path), "%s.experts", big_path) > 0);
    manifest = fopen(manifest_path, "wb");
    assert(manifest != 0);
    memset(header, 0, sizeof(header));
    memcpy(header + 0u, &(uint32_t){SPARK_WEIGHTD_EXPERT_MANIFEST_MAGIC}, 4u);
    memcpy(header + 4u, &(uint32_t){SPARK_WEIGHTD_RANGE_MANIFEST_VERSION}, 4u);
    memcpy(header + 8u, &big_experts, 4u);
    assert(fwrite(header, 1u, sizeof(header), manifest) == sizeof(header));
    for (expert = 0u; expert < big_experts; expert++)
    {
        uint64_t offset = (uint64_t)expert * SPARK_TEST_EXPERT_BYTES;
        uint64_t expert_bytes = SPARK_TEST_EXPERT_BYTES;
        SparkTestFillExpert(73u, layer, expert, chunk_buf);
        SparkCk128Initialize(&ctx);
        SparkCk128Update(&ctx, chunk_buf, (size_t)SPARK_TEST_EXPERT_BYTES);
        SparkCk128Finalize(&ctx, digest);
        memset(record, 0, sizeof(record));
        memcpy(record + 0u, &layer, 4u);
        memcpy(record + 4u, &expert, 4u);
        memcpy(record + 16u, &offset, 8u);
        memcpy(record + 24u, &expert_bytes, 8u);
        memcpy(record + 32u, digest, 16u);
        assert(fwrite(record, 1u, sizeof(record), manifest) == sizeof(record));
    }
    assert(fclose(manifest) == 0);
    SparkTestWritePack(holder_path, 79u, 9u, SPARK_TEST_EXPERTS_PER_MODEL, holder_hex);
    SparkTestMakeIdentity(&big_id, "poc-model-target", big_hex, big_arena_bytes);
    SparkTestMakeIdentity(&holder_id, "poc-model-holder", holder_hex, SPARK_TEST_ARENA_BYTES);

    (void)unlink(socket_path);
    SparkTestStartServer(&server, &server_thread, socket_path, 3u * SPARK_TEST_CHUNK_BYTES, 0ull);
    assert(SparkWeightdClientConnect(socket_path, &client, &hello) == SPARK_STATUS_OK && hello.status == SPARK_STATUS_OK);
    SparkTestLazyAttach(client, &holder_id, holder_path, 2u * SPARK_TEST_CHUNK_BYTES, &holder_attach);
    assert(holder_attach.status == SPARK_STATUS_OK);
    SparkTestLazyAttach(client, &big_id, big_path, SPARK_TEST_CHUNK_BYTES, &big_attach);
    assert(big_attach.status == SPARK_STATUS_OK && big_attach.chunk_count == 3u);

    TestStderrCaptureBegin(&capture);
    assert(SparkWeightdClientAcquire(client, big_attach.arena_generation, keys, 2u, &acq, SPARK_TEST_TIMEOUT_NS) == SPARK_STATUS_CAPACITY_EXCEEDED);
    assert(acq.status == SPARK_STATUS_CAPACITY_EXCEEDED && acq.lease_identifier == 0u);
    stderr_text = TestStderrCaptureEnd(&capture);
    assert(strstr(stderr_text, "ACQUIRE-FAIL") != 0);
    assert(strstr(stderr_text, "retained=4194304 arena=6291456") != 0);
    assert(strstr(stderr_text, "weightd acquire refused") != 0);
    assert(strstr(stderr_text, "[poc-model-holder ") != 0);
    assert(strstr(stderr_text, "[poc-model-target ") != 0);
    free(stderr_text);

    SparkWeightdClientClose(client);
    SparkTestStopServer(&server, server_thread);
    (void)unlink(socket_path);
    (void)unlink(big_path);
    (void)unlink(manifest_path);
    (void)unlink(holder_path);
    assert(snprintf(manifest_path, sizeof(manifest_path), "%s.experts", holder_path) > 0);
    (void)unlink(manifest_path);
    printf("weightd acquire failure diagnostics: ACQUIRE-FAIL prints true retained chunk bytes distinct from whole arena, and capacity failure names holding arenas\n");
}

int main(void)
{
    static const char *const socket_path = "/tmp/spark_weightd_expert_test.sock";
    static char hex_a[SPARK_SHA256_HEX_BYTES];
    static char hex_b[SPARK_SHA256_HEX_BYTES];
    static char hex_c[SPARK_SHA256_HEX_BYTES];
    SparkTestServerThread server;
    pthread_t server_thread;
    SparkWeightdHelloResult hello;
    SparkWeightdLazyAttachResult attach_a;
    SparkWeightdLazyAttachResult attach_b;
    SparkWeightdLazyAttachResult attach_c;
    SparkWeightdEnsureResult ensure;
    SparkWeightdIdentity identity_a;
    SparkWeightdIdentity identity_b;
    SparkWeightdIdentity identity_c;
    SparkWeightdClient *client;

    (void)unlink(socket_path);
    spark_stub_cuda_reset_faults();

    SparkTestWritePack("/tmp/spark_weightd_expert_a.bin", 11u, 2u,
        SPARK_TEST_EXPERTS_PER_MODEL, hex_a);
    SparkTestWritePack("/tmp/spark_weightd_expert_b.bin", 29u, 7u,
        SPARK_TEST_EXPERTS_PER_MODEL, hex_b);
    SparkTestWritePack("/tmp/spark_weightd_expert_c.bin", 47u, 5u, 5u, hex_c);
    SparkTestMakeIdentity(&identity_a, "poc-model-a", hex_a,
        SPARK_TEST_ARENA_BYTES);
    SparkTestMakeIdentity(&identity_b, "poc-model-b", hex_b,
        SPARK_TEST_ARENA_BYTES);
    SparkTestMakeIdentity(&identity_c, "poc-model-c", hex_c,
        SPARK_TEST_ARENA_BYTES);

    SparkTestStartServer(&server, &server_thread, socket_path, SPARK_TEST_CEILING_BYTES, 0ull);
    memset(&hello, 0, sizeof(hello));
    assert(SparkWeightdClientConnect(socket_path, &client, &hello) ==
        SPARK_STATUS_OK);
    assert(hello.status == SPARK_STATUS_OK);

    assert(rename("/tmp/spark_weightd_expert_a.bin.experts",
        "/tmp/spark_weightd_expert_a.bin.experts.saved") == 0);
    SparkTestLazyAttach(client, &identity_a, "/tmp/spark_weightd_expert_a.bin",
        SPARK_TEST_POOL_BYTES, &attach_a);
    assert(attach_a.status == SPARK_STATUS_NOT_FOUND);
    assert(attach_a.resident_bytes == 0ull && attach_a.arena_count == 0u);
    {
        FILE *invalid = fopen("/tmp/spark_weightd_expert_a.bin.experts","wb");
        assert(invalid != 0);
        assert(fwrite("bad",1u,3u,invalid) == 3u);
        assert(fclose(invalid) == 0);
    }
    SparkTestLazyAttach(client, &identity_a, "/tmp/spark_weightd_expert_a.bin",
        SPARK_TEST_POOL_BYTES, &attach_a);
    assert(attach_a.status == SPARK_STATUS_PARSE_ERROR);
    assert(attach_a.resident_bytes == 0ull && attach_a.arena_count == 0u);
    assert(rename("/tmp/spark_weightd_expert_a.bin.experts.saved",
        "/tmp/spark_weightd_expert_a.bin.experts") == 0);
    printf("missing and corrupt expert manifests fail before residency green\n");

    SparkTestLazyAttach(client, &identity_a, "/tmp/spark_weightd_expert_a.bin",
        SPARK_TEST_POOL_BYTES, &attach_a);
    assert(attach_a.status == SPARK_STATUS_OK);
    assert(attach_a.expert_count == SPARK_TEST_EXPERTS_PER_MODEL);
    {
        SparkWeightdLazyAttachResult refused;
        assert(rename("/tmp/spark_weightd_expert_a.bin.experts",
            "/tmp/spark_weightd_expert_a.bin.experts.saved") == 0);
        SparkTestLazyAttach(client, &identity_a, "/tmp/spark_weightd_expert_a.bin",
            SPARK_TEST_POOL_BYTES, &refused);
        assert(refused.status == SPARK_STATUS_NOT_FOUND);
        assert(rename("/tmp/spark_weightd_expert_a.bin.experts.saved",
            "/tmp/spark_weightd_expert_a.bin.experts") == 0);
        SparkTestLazyAttach(client, &identity_a, "/tmp/spark_weightd_expert_a.bin",
            SPARK_TEST_POOL_BYTES + 1u, &refused);
        assert(refused.status == SPARK_STATUS_INVALID_ARGUMENT);
    }
    assert(attach_a.resident_bytes == SPARK_TEST_CHUNK_BYTES);
    SparkTestLazyAttach(client, &identity_b, "/tmp/spark_weightd_expert_b.bin",
        SPARK_TEST_POOL_BYTES, &attach_b);
    assert(attach_b.status == SPARK_STATUS_OK);
    assert(attach_b.arena_count == 2u);
    assert(attach_b.resident_bytes == 2ull * SPARK_TEST_CHUNK_BYTES);
    printf("lazy attach reserves each model's whole-chunk slot pool green\n");

    assert(SparkWeightdClientEnsure(client,attach_a.arena_generation,2u,0u,&ensure,SPARK_TEST_TIMEOUT_NS) == SPARK_STATUS_UNSUPPORTED);
    SparkTestAcquireReadRelease(client,&attach_a,2u,0u,11u,SPARK_STATUS_OK);
    SparkTestAcquireReadRelease(client,&attach_a,2u,0u,11u,SPARK_STATUS_OK);
    SparkTestAcquireReadRelease(client,&attach_a,2u,1u,11u,SPARK_STATUS_OK);
    SparkTestAcquireReadRelease(client,&attach_b,7u,0u,29u,SPARK_STATUS_OK);
    SparkTestAcquireReadRelease(client,&attach_a,2u,2u,11u,SPARK_STATUS_OK);
    SparkTestAcquireReadRelease(client,&attach_a,2u,3u,11u,SPARK_STATUS_OK);
    SparkTestAcquireReadRelease(client,&attach_a,2u,4u,11u,SPARK_STATUS_OK);
    SparkTestAcquireReadRelease(client,&attach_a,2u,0u,11u,SPARK_STATUS_OK);
    printf("leased byte-exact reads across models and pool eviction pass\n");
    SparkTestLazyAttach(client,&identity_c,"/tmp/spark_weightd_expert_c.bin",SPARK_TEST_POOL_BYTES,&attach_c);
    assert(attach_c.status == SPARK_STATUS_OK);
    SparkTestAcquireReadRelease(client,&attach_c,5u,5u,47u,SPARK_STATUS_HASH_MISMATCH);
    SparkTestAcquireReadRelease(client,&attach_c,5u,6u,47u,SPARK_STATUS_OK);
    SparkTestRewritePackGrown("/tmp/spark_weightd_expert_a.bin",11u,2u);
    SparkTestAcquireReadRelease(client,&attach_a,2u,1u,11u,SPARK_STATUS_HASH_MISMATCH);
    SparkTestAcquireReadRelease(client,&attach_a,99u,0u,11u,SPARK_STATUS_NOT_FOUND);
    attach_a.arena_generation = 0xDEADBEEFull;
    SparkTestAcquireReadRelease(client,&attach_a,2u,0u,11u,SPARK_STATUS_NOT_FOUND);
    printf("stale checksum, pack drift, unknown expert and generation rejected\n");

    SparkWeightdClientClose(client);
    SparkTestStopServer(&server, server_thread);
    SparkTestLazyKvLending(&identity_b,"/tmp/spark_weightd_expert_b.bin",&identity_c,"/tmp/spark_weightd_expert_c.bin");
    {
        static char hex_d[SPARK_SHA256_HEX_BYTES];
        SparkWeightdIdentity identity_d;
        SparkTestWritePack("/tmp/spark_weightd_expert_d.bin", 61u, 3u, SPARK_TEST_EXPERTS_PER_MODEL, hex_d);
        SparkTestMakeIdentity(&identity_d, "poc-model-d", hex_d, SPARK_TEST_ARENA_BYTES);
        SparkTestPoolSwitch(&identity_d, "/tmp/spark_weightd_expert_d.bin", hex_d);
    }
    SparkTestAcquireFailureDiagnostics();
    if (access(SPARK_WEIGHTD_MEMINFO_PATH, R_OK) != 0)
        (void)unlink(SparkTestMeminfoPath());

    printf("weightd v2 lazy-expert lease regression PASS\n");
    return 0;
}
