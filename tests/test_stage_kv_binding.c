#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE

#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <ftw.h>
#include <unistd.h>

#include "cuda_runtime_api.h"
#include "runtime/device/device_backend.h"
#include "sparkpipe/spark_kv_snapshot.h"
#include "sparkpipe/spark_model_driver_support.h"
#include "sparkpipe/spark_stage_kv_binding.h"
#include "sparkpipe/spark_stage_module_claims.h"
#include "sparkpipe/spark_weight_codec.h"
#include "tests/test_stderr_capture.h"
#include "tests/test_weightd_kv_server.h"

#define TEST_BLOCK 4u
#define TEST_POSITIONS 8u
#define TEST_LANES 2u
#define TEST_SLOTS 2u
#define TEST_PHYSICAL 4u
#define TEST_LOGICAL 8u
#define TEST_REGION0_LAYER 64u
#define TEST_REGION1_LAYER 32u
#define TEST_LAYERS 2u
#define TEST_PAGE_BYTES (TEST_LAYERS * TEST_REGION0_LAYER + TEST_LAYERS * TEST_REGION1_LAYER)

typedef struct TestStep
{
	SparkModelDriverCacheLane lane;
	SparkModelDriverAdmissionRequest request;
	SparkModelDriverAdmissionDecision decision;
	SparkModelDriverFrame frame;
	uint32_t slot;
	uint64_t sequence;
	uint64_t position;
	uint64_t next;
	uint8_t bound;
} TestStep;

typedef struct TestFinished
{
	atomic_uint count;
	SparkStatus status;
	uint32_t order;
} TestFinished;

typedef struct TestHook
{
	pthread_mutex_t mutex;
	pthread_cond_t condition;
	uint32_t block_kind_mask;
	uint32_t block_sync;
	uint32_t active;
	uint32_t release;
	uint64_t sleep_ns;
	uint32_t sleep_kind_mask;
	uint32_t device_copies;
	uint32_t foreign_stream_copies;
	uint32_t save_thread_copies;
	uint32_t other_thread_copies;
	pthread_t save_thread;
	uint32_t track_threads;
	uint32_t sleep_second_save;
} TestHook;

static SparkStageKvBinding BINDING;
static char DIRECTORY[64];
static char SNAPSHOT_DIRECTORY[64];
static char LEDGER_PATH[96];
static SparkStageKvConfiguration CONFIGURATION;
static uint32_t POOL_SOURCE = SPARK_STAGE_KV_POOL_SOURCE_WEIGHTD;
static uint64_t NEXT_ID = 1u;
static TestHook HOOK = { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
static atomic_uint ORDER;

static cudaStream_t NativeStream(const SparkDeviceQueue *queue)
{
	return(queue != 0 ? *(const cudaStream_t *)queue->backend : 0);
}

static uint32_t KindBit(cudaMemcpyKind kind)
{
	return(1u << (uint32_t)kind);
}

static void TestHookCopy(void *context,uint32_t asynchronous,cudaMemcpyKind kind,cudaStream_t stream)
{
	TestHook *hook = context;
	struct timespec delay;
	assert(pthread_mutex_lock(&hook->mutex) == 0);
	if ( kind == cudaMemcpyDeviceToDevice )
		hook->device_copies++;
	if ( asynchronous != 0u && stream != NativeStream(BINDING.copy_queue) )
		hook->foreign_stream_copies++;
	if ( hook->track_threads != 0u )
	{
		if ( pthread_equal(pthread_self(),hook->save_thread) != 0 )
			hook->save_thread_copies++;
		else
			hook->other_thread_copies++;
	}
	if ( (hook->block_kind_mask & KindBit(kind)) != 0u && hook->active == 0u )
	{
		hook->active = 1u;
		assert(pthread_cond_broadcast(&hook->condition) == 0);
		while ( hook->release == 0u )
			assert(pthread_cond_wait(&hook->condition,&hook->mutex) == 0);
	}
	if ( hook->sleep_second_save != 0u && hook->save_thread_copies == 2u + TEST_LAYERS )
	{
		delay.tv_sec = 0;
		delay.tv_nsec = 300000000L;
		hook->sleep_second_save = 0u;
		assert(pthread_mutex_unlock(&hook->mutex) == 0);
		(void)nanosleep(&delay,0);
		return;
	}
	if ( (hook->sleep_kind_mask & KindBit(kind)) != 0u && hook->sleep_ns != 0u )
	{
		delay.tv_sec = (time_t)(hook->sleep_ns / 1000000000ull);
		delay.tv_nsec = (long)(hook->sleep_ns % 1000000000ull);
		hook->sleep_ns = 0u;
		(void)nanosleep(&delay,0);
	}
	assert(pthread_mutex_unlock(&hook->mutex) == 0);
}

static void TestHookSync(void *context,cudaStream_t stream)
{
	TestHook *hook = context;
	assert(pthread_mutex_lock(&hook->mutex) == 0);
	if ( hook->block_sync != 0u && hook->active == 0u && stream == NativeStream(BINDING.copy_queue) )
	{
		hook->active = 1u;
		assert(pthread_cond_broadcast(&hook->condition) == 0);
		while ( hook->release == 0u )
			assert(pthread_cond_wait(&hook->condition,&hook->mutex) == 0);
	}
	assert(pthread_mutex_unlock(&hook->mutex) == 0);
}

static void HookReset(void)
{
	assert(pthread_mutex_lock(&HOOK.mutex) == 0);
	HOOK.block_kind_mask = 0u;
	HOOK.block_sync = 0u;
	HOOK.active = 0u;
	HOOK.release = 0u;
	HOOK.sleep_ns = 0u;
	HOOK.sleep_kind_mask = 0u;
	HOOK.device_copies = 0u;
	HOOK.foreign_stream_copies = 0u;
	HOOK.save_thread_copies = 0u;
	HOOK.other_thread_copies = 0u;
	HOOK.track_threads = 0u;
	HOOK.sleep_second_save = 0u;
	assert(pthread_mutex_unlock(&HOOK.mutex) == 0);
	spark_stub_cuda_reset_copy_calls();
}

static void HookWaitActive(void)
{
	assert(pthread_mutex_lock(&HOOK.mutex) == 0);
	while ( HOOK.active == 0u )
		assert(pthread_cond_wait(&HOOK.condition,&HOOK.mutex) == 0);
	assert(pthread_mutex_unlock(&HOOK.mutex) == 0);
}

static void HookRelease(void)
{
	assert(pthread_mutex_lock(&HOOK.mutex) == 0);
	HOOK.release = 1u;
	assert(pthread_cond_broadcast(&HOOK.condition) == 0);
	assert(pthread_mutex_unlock(&HOOK.mutex) == 0);
}

static uint64_t NowNs(void)
{
	struct timespec now;
	assert(clock_gettime(CLOCK_MONOTONIC,&now) == 0);
	return((uint64_t)now.tv_sec * 1000000000ull + (uint64_t)now.tv_nsec);
}

static void SleepMs(uint32_t milliseconds)
{
	struct timespec delay = { (time_t)(milliseconds / 1000u), (long)(milliseconds % 1000u) * 1000000L };
	(void)nanosleep(&delay,0);
}

static void Configure(SparkStageKvConfiguration *configuration)
{
	memset(configuration,0,sizeof(*configuration));
	configuration->module_tag = "kvtest";
	configuration->block_token_count = TEST_BLOCK;
	configuration->region_count = 2u;
	configuration->regions[0].layout = SPARK_STAGE_KV_REGION_PAGE_MAJOR;
	configuration->regions[0].layer_count = TEST_LAYERS;
	configuration->regions[0].layer_page_bytes = TEST_REGION0_LAYER;
	configuration->regions[1].layout = SPARK_STAGE_KV_REGION_LAYER_MAJOR;
	configuration->regions[1].layer_count = TEST_LAYERS;
	configuration->regions[1].layer_page_bytes = TEST_REGION1_LAYER;
	configuration->arena_kv_head_count = 1u;
	configuration->arena_head_dim = TEST_REGION0_LAYER / TEST_BLOCK;
	configuration->arena_bytes_per_scalar = 1u;
	configuration->capacity_request.abi_version = SPARK_KV_CACHE_ABI_VERSION;
	configuration->capacity_request.descriptor_bytes = SPARK_KV_CACHE_CAPACITY_REQUEST_DESCRIPTOR_BYTES;
	configuration->model_id = "kvtest";
	configuration->model_revision = "fixture";
	configuration->resident_sequence_capacity = TEST_LANES;
	configuration->max_sequence_positions = TEST_POSITIONS;
	configuration->max_input_row_count = TEST_POSITIONS;
	configuration->logical_page_count = TEST_LOGICAL;
	configuration->physical_page_count = TEST_PHYSICAL;
	configuration->pipeline_slot_count = TEST_SLOTS;
	configuration->pool_source = POOL_SOURCE;
	configuration->weightd_socket_path = POOL_SOURCE == SPARK_STAGE_KV_POOL_SOURCE_WEIGHTD ? TestKvServerSocket : 0;
	configuration->backing_directory = DIRECTORY;
	configuration->backing_maximum_bytes = (uint64_t)(TEST_LOGICAL - TEST_POSITIONS / TEST_BLOCK + 2u) * TEST_PAGE_BYTES;
	configuration->snapshot_directory = SNAPSHOT_DIRECTORY;
	configuration->ledger_path = LEDGER_PATH;
	memset(configuration->pack_sha256,0x11,sizeof(configuration->pack_sha256));
	memset(configuration->contract_sha256,0x22,sizeof(configuration->contract_sha256));
	configuration->expert_codec = SPARK_WEIGHT_CODEC_FP8_E4M3;
	configuration->kv_codec = SPARK_WEIGHT_CODEC_BF16;
	configuration->driver_symbol = (const void *)&Configure;
}

static SparkStatus OpenWith(const SparkStageKvConfiguration *configuration)
{
	SparkStatus status;
	HookReset();
	spark_stub_cuda_event_pending(0u);
	spark_stub_cuda_event_record_failure(0u);
	spark_stub_cuda_set_copy_hook(TestHookCopy,&HOOK);
	spark_stub_cuda_set_sync_hook(TestHookSync,&HOOK);
	status = SparkStageKvBindingInitialize(&BINDING,configuration);
	if ( status == SPARK_STATUS_OK )
		assert(BINDING.page_bytes == TEST_PAGE_BYTES && BINDING.pages_per_sequence == 2u && BINDING.copier_initialized != 0u && BINDING.page_cache.snapshot != 0);
	return(status);
}

static void MakeDirectories(void)
{
	strcpy(DIRECTORY,"/tmp/sparkpipe-kv-binding-XXXXXX");
	assert(mkdtemp(DIRECTORY) != 0);
	strcpy(SNAPSHOT_DIRECTORY,"/tmp/sparkpipe-kv-snapshot-XXXXXX");
	assert(mkdtemp(SNAPSHOT_DIRECTORY) != 0);
}

static int RemoveEntry(const char *path,const struct stat *info,int flag,struct FTW *walk)
{
	(void)info;
	(void)flag;
	(void)walk;
	return(remove(path));
}

static void RemoveDirectories(void)
{
	assert(rmdir(DIRECTORY) == 0);
	assert(nftw(SNAPSHOT_DIRECTORY,RemoveEntry,16,FTW_DEPTH | FTW_PHYS) == 0);
}

static void Open(void)
{
	MakeDirectories();
	Configure(&CONFIGURATION);
	assert(OpenWith(&CONFIGURATION) == SPARK_STATUS_OK);
}

static void Unload(void)
{
	SparkStageKvBindingDestroy(&BINDING);
	spark_stub_cuda_set_copy_hook(0,0);
	spark_stub_cuda_set_sync_hook(0,0);
}

static void Close(void)
{
	Unload();
	RemoveDirectories();
}

static void Identity(SparkModelDriverCacheIdentity *identity,uint8_t seed)
{
	uint32_t index;
	for (index=0u; index<sizeof(identity->sha256); index++)
		identity->sha256[index] = (uint8_t)(seed + index);
}

static void StepInit(TestStep *step,uint64_t sequence,uint32_t slot,uint32_t position,uint32_t context)
{
	uint64_t id = NEXT_ID++;
	memset(step,0,sizeof(*step));
	step->lane.sequence_id = sequence;
	step->lane.request_generation = 1u;
	step->lane.step_generation = position + 1u;
	step->lane.resident_sequence_slot = slot;
	step->lane.sequence_position = position;
	step->lane.context_token_count = context;
	step->slot = slot;
	step->sequence = sequence;
	step->position = position;
	step->next = context;
	step->bound = 1u;
	step->request.descriptor_bytes = sizeof(step->request);
	step->request.program_id = 1u;
	step->request.request_id = step->request.submission_id = step->request.transaction_id = id;
	step->request.control_generation = step->request.request_generation = step->request.step_generation = 1u;
	step->request.active_slot_count = 1u;
	step->request.new_token_count = 1u;
	step->request.cache_lane_count = 1u;
	step->request.cache_lanes = &step->lane;
}

static void StepPublish(TestStep *step,uint32_t tokens,uint8_t seed)
{
	step->lane.flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH;
	step->lane.publish_token_count = tokens;
	Identity(&step->lane.publish_identity,seed);
}

static void StepPrefix(TestStep *step,uint32_t tokens,uint8_t seed)
{
	step->lane.flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX;
	step->lane.prefix_token_count = tokens;
	Identity(&step->lane.prefix_identity,seed);
}

static void StepRelease(TestStep *step,uint64_t sequence,uint32_t slot)
{
	StepInit(step,sequence,slot,0u,0u);
	step->lane.flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_RELEASE;
	step->request.frame_flags = SPARK_MODEL_DRIVER_FRAME_FLAG_CACHE_RELEASE;
	step->request.new_token_count = 0u;
}

static SparkStatus StepAdmit(TestStep *step,uint32_t flags)
{
	step->request.admission_flags = flags;
	return(SparkStageKvBindingAdmit(&BINDING,&step->request,&step->decision));
}

static SparkStatus StepClaim(TestStep *step)
{
	memset(&step->frame,0,sizeof(step->frame));
	step->frame.program_id = step->request.program_id;
	step->frame.request_id = step->request.request_id;
	step->frame.active_slot_count = step->request.active_slot_count;
	step->frame.new_token_count = step->request.new_token_count;
	step->frame.cache_lane_count = step->request.cache_lane_count;
	step->frame.cache_lanes = step->request.cache_lanes;
	step->frame.driver_dispatch_slot = step->decision.driver_dispatch_slot;
	step->frame.driver_dispatch_generation = step->request.control_generation;
	step->frame.driver_dispatch_cookie0 = step->request.transaction_id;
	step->frame.driver_dispatch_cookie1 = step->request.submission_id;
	step->frame.flags = SPARK_MODEL_DRIVER_FRAME_FLAG_DRIVER_DISPATCH_SLOT_VALID | step->request.frame_flags;
	return(SparkStageKvBindingClaim(&BINDING,&step->frame,1u,&step->slot,&step->sequence,&step->position,&step->next));
}

static void StepStart(TestStep *step)
{
	assert(StepAdmit(step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK);
	assert(StepAdmit(step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT) == SPARK_STATUS_OK);
	assert(StepClaim(step) == SPARK_STATUS_OK);
}

static void Finished(void *context,SparkStatus status)
{
	TestFinished *finished = context;
	finished->status = status;
	finished->order = atomic_fetch_add(&ORDER,1u);
	atomic_fetch_add(&finished->count,1u);
}

static SparkStatus StepFinish(TestStep *step,SparkStatus status,TestFinished *finished)
{
	SparkStageKvBindingCompletion completion;
	memset(&completion,0,sizeof(completion));
	completion.lane_count = 1u;
	completion.status = status;
	completion.resident_slots = &step->slot;
	completion.bound = &step->bound;
	completion.sequence_ids = &step->sequence;
	completion.next_positions = &step->next;
	completion.finished_function = Finished;
	completion.finished_context = finished;
	return(SparkStageKvBindingFinishAsync(&BINDING,step->decision.driver_dispatch_slot,&completion));
}

static uint32_t LanePage(uint32_t slot,uint32_t index)
{
	return(BINDING.logical_pages[(uint64_t)slot * BINDING.pages_per_sequence + index]);
}

static uint8_t *Region0(uint32_t page)
{
	assert((BINDING.blocks[page].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u);
	return(BINDING.region_base[0] + (uint64_t)BINDING.blocks[page].resident_slot_index * BINDING.region_packed_page_bytes[0]);
}

static uint8_t *Region1(uint32_t page,uint32_t layer)
{
	assert((BINDING.blocks[page].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u);
	return(BINDING.region_base[1] + (uint64_t)layer * BINDING.region_layer_stride_bytes[1] + (uint64_t)BINDING.blocks[page].resident_slot_index * TEST_REGION1_LAYER);
}

static void FillPage(uint32_t page,uint8_t seed)
{
	uint32_t index,layer;
	for (index=0u; index<TEST_LAYERS * TEST_REGION0_LAYER; index++)
		Region0(page)[index] = (uint8_t)(seed + index);
	for (layer=0u; layer<TEST_LAYERS; layer++)
		for (index=0u; index<TEST_REGION1_LAYER; index++)
			Region1(page,layer)[index] = (uint8_t)(seed * 3u + layer * 41u + index);
}

static void PageBytes(uint32_t page,uint8_t *bytes)
{
	uint32_t layer;
	memcpy(bytes,Region0(page),TEST_LAYERS * TEST_REGION0_LAYER);
	for (layer=0u; layer<TEST_LAYERS; layer++)
		memcpy(bytes + TEST_LAYERS * TEST_REGION0_LAYER + layer * TEST_REGION1_LAYER,Region1(page,layer),TEST_REGION1_LAYER);
}

static uint32_t PublishPrefix(uint64_t sequence,uint32_t slot,uint32_t tokens,uint8_t identity,uint8_t seed)
{
	TestStep step,release;
	TestFinished finished = {0};
	uint32_t page;
	StepInit(&step,sequence,slot,0u,tokens);
	StepPublish(&step,tokens,identity);
	StepStart(&step);
	page = LanePage(slot,0u);
	FillPage(page,seed);
	assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	assert(atomic_load(&finished.count) == 1u && finished.status == SPARK_STATUS_OK);
	StepRelease(&release,sequence,slot);
	assert(StepAdmit(&release,0u) == SPARK_STATUS_OK);
	return(page);
}

typedef struct TestAdmitThread
{
	TestStep *step;
	SparkStatus status;
	uint64_t returned_ns;
} TestAdmitThread;

static void *AdmitMain(void *context)
{
	TestAdmitThread *thread = context;
	thread->status = StepAdmit(thread->step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE);
	thread->returned_ns = NowNs();
	return(0);
}

static void TestCompletionEntryNeverWaits(void)
{
	TestStep x,y;
	TestFinished finished = {0};
	TestAdmitThread thread;
	pthread_t admit;
	uint64_t start,elapsed;
	Open();
	(void)PublishPrefix(3u,1u,2u,0x40u,0x11u);
	StepInit(&x,1u,0u,0u,4u);
	StepStart(&x);
	StepInit(&y,2u,1u,2u,3u);
	StepPrefix(&y,2u,0x40u);
	HookReset();
	assert(pthread_mutex_lock(&HOOK.mutex) == 0);
	HOOK.block_kind_mask = KindBit(cudaMemcpyDeviceToDevice);
	assert(pthread_mutex_unlock(&HOOK.mutex) == 0);
	thread.step = &y;
	thread.status = SPARK_STATUS_INTERNAL_ERROR;
	assert(pthread_create(&admit,0,AdmitMain,&thread) == 0);
	HookWaitActive();
	start = NowNs();
	assert(StepFinish(&x,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	elapsed = NowNs() - start;
	assert(elapsed < 50000000ull);
	SleepMs(20u);
	assert(atomic_load(&finished.count) == 0u);
	HookRelease();
	assert(pthread_join(admit,0) == 0);
	assert(thread.status == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	assert(atomic_load(&finished.count) == 1u && finished.status == SPARK_STATUS_OK);
	assert(atomic_load(&BINDING.lane_next_positions[0]) == 4u && atomic_load(&BINDING.lane_bound[0]) == 1u);
	assert(StepAdmit(&y,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) == SPARK_STATUS_OK);
	Close();
	printf("T1 completion entry never waits: ok (entry %llu ns)\n",(unsigned long long)elapsed);
}

static void TestCopyOnWriteIsOneDeviceCopyPerRegionLayer(void)
{
	TestStep y;
	uint8_t source_bytes[TEST_PAGE_BYTES],destination_bytes[TEST_PAGE_BYTES];
	uint32_t source,destination;
	cudaStream_t stream;
	SparkDeviceQueue *queue;
	Open();
	source = PublishPrefix(3u,1u,2u,0x40u,0x22u);
	StepInit(&y,2u,1u,2u,3u);
	StepPrefix(&y,2u,0x40u);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	HookReset();
	spark_stub_cuda_event_pending(1u);
	assert(StepAdmit(&y,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK);
	destination = LanePage(1u,0u);
	assert(destination != source);
	assert(spark_stub_cuda_sync_copy_calls() == 0u);
	assert(HOOK.device_copies == 1u + TEST_LAYERS && spark_stub_cuda_async_copy_calls() >= HOOK.device_copies && HOOK.foreign_stream_copies == 0u);
	PageBytes(source,source_bytes);
	PageBytes(destination,destination_bytes);
	assert(memcmp(source_bytes,destination_bytes,sizeof(source_bytes)) == 0);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	assert(BINDING.blocks[source].residency_reference_count == 1u && BINDING.blocks[destination].residency_reference_count == 2u);
	assert(StepAdmit(&y,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	assert(BINDING.blocks[source].residency_reference_count == 1u && BINDING.blocks[destination].residency_reference_count == 2u);
	spark_stub_cuda_event_pending(0u);
	assert(StepAdmit(&y,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) == SPARK_STATUS_OK);
	assert(BINDING.blocks[source].residency_reference_count == 0u);
	assert((BINDING.blocks[destination].flags & SPARK_KV_CACHE_BLOCK_FLAG_ALLOCATED) == 0u);
	assert(cudaStreamCreate(&stream) == cudaSuccess && SparkDeviceQueueAdopt(&queue,stream,"kvtest execution") == SPARK_STATUS_OK);
	assert(SparkStageKvBindingFenceExecution(&BINDING,queue) == SPARK_STATUS_OK);
	assert(spark_stub_cuda_last_wait_stream() == stream && spark_stub_cuda_last_wait_event() == (cudaEvent_t)BINDING.copier.fence_event->backend);
	assert(SparkDeviceQueueDestroy(queue) == SPARK_STATUS_OK && cudaStreamDestroy(stream) == cudaSuccess);
	Close();
	printf("T2 copy-on-write is one device copy per page-major region and per layer of a layer-major region: ok\n");
}

static void TestCopyOnWriteDuringAPark(void)
{
	TestStep x,w,y,r;
	TestFinished finished = {0};
	SparkStatus status;
	uint32_t source,resident;
	Open();
	StepInit(&x,1u,0u,0u,8u);
	StepStart(&x);
	FillPage(LanePage(0u,0u),0x31u);
	FillPage(LanePage(0u,1u),0x32u);
	assert(StepFinish(&x,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
	source = PublishPrefix(3u,1u,2u,0x40u,0x33u);
	StepInit(&r,5u,1u,2u,3u);
	StepPrefix(&r,2u,0x40u);
	assert(StepAdmit(&r,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK);
	assert(StepAdmit(&r,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) == SPARK_STATUS_OK);
	resident = BINDING.arena.resident_block_count;
	assert(resident == TEST_PHYSICAL - 1u);
	HookReset();
	assert(pthread_mutex_lock(&HOOK.mutex) == 0);
	HOOK.block_sync = 1u;
	assert(pthread_mutex_unlock(&HOOK.mutex) == 0);
	StepInit(&w,4u,1u,0u,8u);
	status = StepAdmit(&w,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE);
	assert(status == SPARK_STATUS_BUSY);
	HookWaitActive();
	assert(BINDING.arena.resident_block_count == resident);
	StepInit(&y,2u,1u,2u,3u);
	StepPrefix(&y,2u,0x40u);
	assert(StepAdmit(&y,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK);
	assert(LanePage(1u,0u) != source && HOOK.device_copies == 1u + TEST_LAYERS);
	assert(StepAdmit(&y,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) == SPARK_STATUS_OK);
	HookRelease();
	assert(SparkKvPageStoreWaitForTransfers(&BINDING.page_store) == SPARK_STATUS_OK);
	Close();
	printf("T3 copy-on-write during a park: ok\n");
}

static void TestFinishAndReleaseOnlyMark(void)
{
	SparkKvPageCacheSnapshot *snapshot;
	SparkKvSnapshotKey key;
	TestStep x,release,reader;
	TestFinished finished = {0};
	uint8_t expected[TEST_PAGE_BYTES],saved[TEST_PAGE_BYTES];
	uint32_t logical;
	uint64_t bytes;
	Open();
	snapshot = BINDING.page_cache.snapshot;
	StepInit(&x,1u,0u,0u,3u);
	StepPublish(&x,3u,0x60u);
	StepStart(&x);
	logical = LanePage(0u,0u);
	FillPage(logical,0x44u);
	PageBytes(logical,expected);
	assert(StepFinish(&x,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	while ( atomic_load(&finished.count) == 0u )
		SleepMs(1u);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	assert(snapshot->save_count == 0u && snapshot->save_mark_count == 0u && SparkKvPageCacheSavePending(&BINDING.page_cache) == 0u);
	assert(SparkStageKvBindingHoldSaves(&BINDING,1u) == SPARK_STATUS_OK);
	StepInit(&reader,2u,1u,3u,4u);
	StepPrefix(&reader,3u,0x60u);
	assert(StepAdmit(&reader,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK);
	assert(StepAdmit(&reader,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) == SPARK_STATUS_OK);
	HookReset();
	assert(pthread_mutex_lock(&HOOK.mutex) == 0);
	HOOK.save_thread = BINDING.save_thread;
	HOOK.track_threads = 1u;
	HOOK.block_kind_mask = KindBit(cudaMemcpyDeviceToHost);
	assert(pthread_mutex_unlock(&HOOK.mutex) == 0);
	StepRelease(&release,1u,0u);
	assert(StepAdmit(&release,0u) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingHoldSaves(&BINDING,0u) == SPARK_STATUS_OK);
	HookWaitActive();
	assert(pthread_mutex_lock(&HOOK.mutex) == 0);
	assert(HOOK.other_thread_copies == 0u && HOOK.save_thread_copies == 1u);
	assert(pthread_mutex_unlock(&HOOK.mutex) == 0);
	assert(snapshot->in_flight == 1u && snapshot->save_count == 0u);
	HookRelease();
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	assert(SparkKvSnapshotFlush(&BINDING.snapshot_store) == SPARK_STATUS_OK);
	assert(pthread_mutex_lock(&HOOK.mutex) == 0);
	assert(snapshot->save_count == 1u && snapshot->save_page_count == 1u && HOOK.other_thread_copies == 0u);
	assert(pthread_mutex_unlock(&HOOK.mutex) == 0);
	memset(&key,0,sizeof(key));
	memcpy(key.layout_sha256,BINDING.layout_sha256,sizeof(key.layout_sha256));
	Identity((SparkModelDriverCacheIdentity *)key.identity_sha256,0x60u);
	key.token_count = 3u;
	assert(SparkKvSnapshotReadSegment(&BINDING.snapshot_store,&key,0u,SPARK_KV_PAGE_CACHE_SNAPSHOT_KIND_PAGES,saved,sizeof(saved),&bytes) == SPARK_STATUS_OK);
	assert(bytes == TEST_PAGE_BYTES && memcmp(saved,expected,sizeof(saved)) == 0);
	Close();
	printf("T4 finish and release only mark: ok\n");
}

static void StepRun(TestStep *step)
{
	TestFinished finished = {0};
	StepStart(step);
	assert(StepFinish(step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	assert(atomic_load(&finished.count) == 1u && finished.status == SPARK_STATUS_OK);
}

static void TestVerifyCommitsKept(void)
{
	TestFinished finished = {0};
	SparkStageKvBindingCompletion completion;
	TestStep step;
	uint64_t kept;
	Open();
	StepInit(&step,7u,0u,0u,1u);
	StepRun(&step);
	assert(atomic_load(&BINDING.lane_next_positions[0]) == 1u);
	StepInit(&step,7u,0u,1u,3u);
	step.lane.flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_VERIFY;
	step.request.new_token_count = 2u;
	step.request.frame_flags = SPARK_MODEL_DRIVER_FRAME_FLAG_PREFILL;
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_INVALID_ARGUMENT);
	step.request.frame_flags = SPARK_MODEL_DRIVER_FRAME_FLAG_PREFILL | SPARK_MODEL_DRIVER_FRAME_FLAG_VERIFY;
	StepStart(&step);
	kept = 2u;
	memset(&completion,0,sizeof(completion));
	completion.lane_count = 1u;
	completion.status = SPARK_STATUS_OK;
	completion.verify = 1u;
	completion.resident_slots = &step.slot;
	completion.bound = &step.bound;
	completion.sequence_ids = &step.sequence;
	completion.next_positions = &kept;
	completion.finished_function = Finished;
	completion.finished_context = &finished;
	assert(SparkStageKvBindingFinishAsync(&BINDING,step.decision.driver_dispatch_slot,&completion) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	assert(atomic_load(&finished.count) == 1u && finished.status == SPARK_STATUS_OK);
	assert(atomic_load(&BINDING.lane_next_positions[0]) == 2u);
	StepInit(&step,7u,0u,3u,4u);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_INVALID_ARGUMENT);
	StepInit(&step,7u,0u,1u,2u);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_INVALID_ARGUMENT);
	StepInit(&step,7u,0u,2u,3u);
	StepRun(&step);
	assert(atomic_load(&BINDING.lane_next_positions[0]) == 3u);
	Close();
	printf("verify commits kept: a verified lane resumes exactly at its kept length, nowhere else: ok\n");
}

static SparkStatus TreeContinuity(atomic_uint *lane_states,const uint64_t *positions,uint64_t context,uint8_t *bound,uint64_t *sequence,uint64_t *next)
{
	const uint32_t row_slots[3] = { 0u, 0u, 0u };
	const uint64_t row_sequences[3] = { 9u, 9u, 9u };
	return(SparkStageKvBindingContinuity(&BINDING,lane_states,3u,1u,row_slots,row_sequences,positions,&context,bound,sequence,next));
}

static void TestTreeContinuity(void)
{
	const uint32_t slot = 0u;
	atomic_uint lane_states[TEST_LANES];
	uint64_t positions[3] = { 2u, 3u, 5u }, sequence = 0u, next = 0u;
	uint8_t bound = 0u;
	TestStep step;
	Open();
	StepInit(&step,9u,slot,0u,2u);
	StepRun(&step);
	assert(atomic_load(&BINDING.lane_next_positions[slot]) == 2u);
	SparkStageModuleAtomicStateArrayInitialize(lane_states,TEST_LANES);
	assert(SparkStageModuleIndexSetClaim(lane_states,TEST_LANES,&slot,1u) == SPARK_STATUS_OK);
	assert(TreeContinuity(lane_states,positions,6u,&bound,&sequence,&next) == SPARK_STATUS_OK);
	assert(bound == 1u && sequence == 9u && next == 6u);
	positions[0] = 3u;
	assert(TreeContinuity(lane_states,positions,6u,&bound,&sequence,&next) == SPARK_STATUS_SCHEMA_ERROR);
	positions[0] = 2u;
	positions[2] = 2u;
	assert(TreeContinuity(lane_states,positions,6u,&bound,&sequence,&next) == SPARK_STATUS_SCHEMA_ERROR);
	positions[2] = 5u;
	assert(TreeContinuity(lane_states,positions,5u,&bound,&sequence,&next) == SPARK_STATUS_SCHEMA_ERROR);
	assert(TreeContinuity(lane_states,positions,TEST_POSITIONS,&bound,&sequence,&next) == SPARK_STATUS_SCHEMA_ERROR);
	assert(TreeContinuity(lane_states,positions,6u,&bound,&sequence,&next) == SPARK_STATUS_OK && next == 6u);
	SparkStageModuleIndexSetRelease(lane_states,TEST_LANES,&slot,1u);
	Close();
	printf("tree continuity: a tree frame's anchor continues the lane, its other rows lie between the anchor and the frame's context, and the frame ends at that context: ok\n");
}

static void TestParkCopiesAreAsync(void)
{
	uint32_t blocks[TEST_PHYSICAL + 1u],index,parked;
	SparkStatus status;
	uint8_t expected[TEST_PHYSICAL][TEST_PAGE_BYTES],restored[TEST_PAGE_BYTES];
	Open();
	assert(spark_stub_cuda_stream_flags(NativeStream(BINDING.copy_queue)) == cudaStreamNonBlocking);
	assert(pthread_mutex_lock(&BINDING.mutex) == 0);
	for (index=0u; index<TEST_PHYSICAL; index++)
	{
		assert(SparkKvCacheArenaAcquireBlock(&BINDING.arena,&blocks[index]) == SPARK_STATUS_OK);
		assert(SparkKvCacheArenaMarkBlockResident(&BINDING.arena,blocks[index]) == SPARK_STATUS_OK);
		FillPage(blocks[index],(uint8_t)(0x70u + index));
		PageBytes(blocks[index],expected[index]);
		assert(SparkKvCacheArenaMarkBlockDirty(&BINDING.arena,blocks[index]) == SPARK_STATUS_OK);
	}
	HookReset();
	assert(SparkKvCacheArenaAcquireBlock(&BINDING.arena,&blocks[TEST_PHYSICAL]) == SPARK_STATUS_OK);
	status = SPARK_STATUS_BUSY;
	while ( status == SPARK_STATUS_BUSY )
	{
		status = SparkKvCacheArenaMarkBlockResident(&BINDING.arena,blocks[TEST_PHYSICAL]);
		if ( status == SPARK_STATUS_BUSY )
			(void)SparkKvPageStoreWaitForTransfers(&BINDING.page_store);
	}
	assert(status == SPARK_STATUS_OK);
	for (parked=0u; parked<TEST_PHYSICAL && (BINDING.blocks[blocks[parked]].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u; parked++)
		;
	assert(parked < TEST_PHYSICAL && (BINDING.blocks[blocks[parked]].flags & SPARK_KV_CACHE_BLOCK_FLAG_BACKING_VALID) != 0u);
	assert(SparkKvCacheArenaFreeBlock(&BINDING.arena,blocks[TEST_PHYSICAL]) == SPARK_STATUS_OK);
	while ( (BINDING.blocks[blocks[parked]].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u )
	{
		status = SparkKvPageStorePrefetch(&BINDING.page_store,&BINDING.arena,blocks[parked]);
		assert(status == SPARK_STATUS_OK || status == SPARK_STATUS_BUSY);
		(void)SparkKvPageStoreWaitForTransfers(&BINDING.page_store);
		(void)SparkKvPageStoreProgress(&BINDING.page_store,&BINDING.arena,1u);
	}
	PageBytes(blocks[parked],restored);
	assert(memcmp(expected[parked],restored,sizeof(restored)) == 0);
	assert(spark_stub_cuda_sync_copy_calls() == 0u && spark_stub_cuda_async_copy_calls() >= 4u && HOOK.foreign_stream_copies == 0u);
	for (index=0u; index<TEST_PHYSICAL; index++)
		assert(SparkKvCacheArenaFreeBlock(&BINDING.arena,blocks[index]) == SPARK_STATUS_OK);
	assert(pthread_mutex_unlock(&BINDING.mutex) == 0);
	Close();
	printf("T5 park copies are async: ok\n");
}

static void NoCompletion(void *context,const SparkModelDriverCompletion *completion)
{
	(void)context;
	assert(completion->status == SPARK_STATUS_OK);
}

static void TestLockSitesMeasured(void)
{
	TestStep x,y,publish;
	TestFinished finished = {0};
	SparkStageKvBindingCounters counters;
	atomic_uint lane_states[TEST_LANES];
	uint32_t attempt;
	Open();
	(void)PublishPrefix(3u,1u,2u,0x40u,0x55u);
	StepInit(&x,1u,0u,0u,4u);
	StepStart(&x);
	assert(StepFinish(&x,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	StepInit(&publish,1u,0u,4u,4u);
	StepPublish(&publish,4u,0x61u);
	publish.request.frame_flags = SPARK_MODEL_DRIVER_FRAME_FLAG_CACHE_PUBLISH;
	publish.request.new_token_count = 0u;
	publish.request.sequence_position = 4u;
	assert(StepAdmit(&publish,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK);
	assert(StepAdmit(&publish,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT) == SPARK_STATUS_OK);
	memset(&publish.frame,0,sizeof(publish.frame));
	publish.frame.program_id = publish.request.program_id;
	publish.frame.request_id = publish.request.request_id;
	publish.frame.sequence_position = publish.request.sequence_position;
	publish.frame.active_slot_count = 1u;
	publish.frame.cache_lane_count = 1u;
	publish.frame.cache_lanes = &publish.lane;
	publish.frame.driver_dispatch_slot = publish.decision.driver_dispatch_slot;
	publish.frame.driver_dispatch_generation = publish.request.control_generation;
	publish.frame.driver_dispatch_cookie0 = publish.request.transaction_id;
	publish.frame.driver_dispatch_cookie1 = publish.request.submission_id;
	publish.frame.flags = SPARK_MODEL_DRIVER_FRAME_FLAG_CACHE_PUBLISH | SPARK_MODEL_DRIVER_FRAME_FLAG_DRIVER_DISPATCH_SLOT_VALID;
	publish.frame.completion_function = NoCompletion;
	SparkStageModuleAtomicStateArrayInitialize(lane_states,TEST_LANES);
	assert(SparkStageKvBindingPublishFrame(&BINDING,&publish.frame,lane_states) == SPARK_STATUS_OK);
	StepInit(&y,2u,1u,2u,3u);
	StepPrefix(&y,2u,0x40u);
	HookReset();
	assert(pthread_mutex_lock(&HOOK.mutex) == 0);
	HOOK.sleep_kind_mask = KindBit(cudaMemcpyDeviceToDevice);
	HOOK.sleep_ns = 20000000ull;
	assert(pthread_mutex_unlock(&HOOK.mutex) == 0);
	assert(StepAdmit(&y,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK);
	assert(StepAdmit(&y,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingSampleCounters(&BINDING,&counters) == SPARK_STATUS_OK);
	for (attempt=0u; counters.lock_sites[SPARK_STAGE_KV_LOCK_SITE_SAVE].count == 0u && attempt<500u; attempt++)
	{
		SleepMs(2u);
		assert(SparkStageKvBindingSampleCounters(&BINDING,&counters) == SPARK_STATUS_OK);
	}
	assert(counters.lock_sites[SPARK_STAGE_KV_LOCK_SITE_ADMIT].count > 0u);
	assert(counters.lock_sites[SPARK_STAGE_KV_LOCK_SITE_CLAIM].count > 0u);
	assert(counters.lock_sites[SPARK_STAGE_KV_LOCK_SITE_FINISH].count > 0u);
	assert(counters.lock_sites[SPARK_STAGE_KV_LOCK_SITE_PUBLISH].count > 0u);
	assert(counters.lock_sites[SPARK_STAGE_KV_LOCK_SITE_SAVE].count > 0u);
	assert(counters.lock_sites[SPARK_STAGE_KV_LOCK_SITE_ADMIT].max_ns >= 20000000ull);
	assert(counters.entry_count > 0u && counters.completion_count > 0u && counters.copy_on_write_count > 0u);
	Close();
	printf("T6 lock sites measured: ok (admit max %llu ns)\n",(unsigned long long)counters.lock_sites[SPARK_STAGE_KV_LOCK_SITE_ADMIT].max_ns);
}

static void TestQuiesceOrderStop(void)
{
	TestStep x,w;
	TestFinished first = {0},second = {0};
	Open();
	StepInit(&x,1u,0u,0u,1u);
	StepStart(&x);
	StepInit(&w,2u,1u,0u,1u);
	StepStart(&w);
	assert(w.decision.driver_dispatch_slot != x.decision.driver_dispatch_slot);
	atomic_store(&ORDER,0u);
	assert(pthread_mutex_lock(&BINDING.mutex) == 0);
	assert(StepFinish(&x,SPARK_STATUS_OK,&first) == SPARK_STATUS_OK);
	assert(StepFinish(&w,SPARK_STATUS_OK,&second) == SPARK_STATUS_OK);
	SleepMs(10u);
	assert(atomic_load(&first.count) == 0u && atomic_load(&second.count) == 0u);
	assert(pthread_mutex_unlock(&BINDING.mutex) == 0);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	assert(atomic_load(&first.count) == 1u && atomic_load(&second.count) == 1u);
	assert(first.order == 0u && second.order == 1u);
	assert(first.status == SPARK_STATUS_OK && second.status == SPARK_STATUS_OK);
	SparkStageKvBindingStop(&BINDING);
	assert(StepFinish(&x,SPARK_STATUS_OK,&first) == SPARK_STATUS_INVALID_ARGUMENT);
	Close();
	printf("T7 quiesce order stop: ok\n");
}

static void TestCopierContract(void)
{
	SparkKvCacheArena arena;
	SparkKvCacheBlock blocks[4];
	SparkKvCacheConfiguration configuration;
	SparkKvDeviceCopyConfiguration copy;
	SparkKvDeviceCopier copier;
	SparkModelDriverAdmissionRequest request;
	SparkModelDriverAdmissionDecision decision;
	atomic_uint slot_states[TEST_SLOTS],lane_states[TEST_LANES];
	uint32_t residents[4],pages[3],index,syncs,queries;
	SparkDeviceBuffer device;
	SparkDeviceQueue *queue;
	cudaStream_t stream;
	memset(&configuration,0,sizeof(configuration));
	assert(SparkDeviceAllocate(&device,SPARK_DEVICE_SPACE_DEVICE_PRIVATE,4u * 64u,"kvtest pages") == SPARK_STATUS_OK);
	configuration.abi_version = SPARK_KV_CACHE_ABI_VERSION;
	configuration.descriptor_bytes = SPARK_KV_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
	configuration.logical_block_count = 4u;
	configuration.block_token_count = TEST_BLOCK;
	configuration.resident_block_capacity = 4u;
	configuration.layer_count = configuration.kv_head_count = configuration.bytes_per_scalar = 1u;
	configuration.head_dim = 16u;
	configuration.key_block_stride_bytes = 64u;
	configuration.key_device_base = (uint8_t *)(uintptr_t)device.device;
	configuration.blocks = blocks;
	configuration.resident_slot_logical_block_indices = residents;
	assert(SparkKvCacheArenaInitialize(&arena,&configuration) == SPARK_STATUS_OK);
	for (index=0u; index<3u; index++)
	{
		assert(SparkKvCacheArenaAcquireBlock(&arena,&pages[index]) == SPARK_STATUS_OK);
		assert(SparkKvCacheArenaMarkBlockResident(&arena,pages[index]) == SPARK_STATUS_OK);
		assert(SparkKvCacheArenaPinResidentBlock(&arena,pages[index]) == SPARK_STATUS_OK);
	}
	assert(SparkKvCacheArenaPinResidentBlock(&arena,pages[0]) == SPARK_STATUS_OK);
	assert(SparkDeviceQueueCreate(&queue,"kvtest copier") == SPARK_STATUS_OK);
	memset(&copy,0,sizeof(copy));
	copy.module_tag = "kvtest";
	copy.queue = queue;
	copy.arena = &arena;
	copy.physical_page_count = 4u;
	copy.region_count = 1u;
	copy.regions[0].layout = SPARK_KV_DEVICE_COPY_PAGE_MAJOR;
	copy.regions[0].layer_count = 1u;
	copy.regions[0].base.buffer = &device;
	copy.regions[0].layer_page_bytes = 64u;
	copy.pending_capacity = 1u;
	assert(SparkKvDeviceCopierInitialize(&copier,&copy) == SPARK_STATUS_OK);
	spark_stub_cuda_event_pending(1u);
	assert(SparkKvDeviceCopierCopyPage(&copier,pages[0],pages[1]) == SPARK_STATUS_OK);
	assert(SparkKvDeviceCopierCopyPage(&copier,pages[0],pages[2]) == SPARK_STATUS_BUSY && copier.full_logged == 1u && copier.busy_count == 1u);
	assert(SparkKvDeviceCopierCopyPage(&copier,pages[0],pages[2]) == SPARK_STATUS_BUSY && copier.busy_count == 2u);
	assert(SparkKvDeviceCopierRetire(&copier,0u) == SPARK_STATUS_OK && copier.pending_count == 1u);
	assert(blocks[pages[0]].residency_reference_count == 2u && blocks[pages[1]].residency_reference_count == 1u);
	spark_stub_cuda_event_pending(0u);
	assert(SparkKvDeviceCopierRetire(&copier,0u) == SPARK_STATUS_OK && copier.pending_count == 0u);
	assert(blocks[pages[0]].residency_reference_count == 1u && blocks[pages[1]].residency_reference_count == 0u);
	syncs = cuda_stub_stream_sync_calls;
	spark_stub_cuda_event_record_failure(1u);
	assert(SparkKvDeviceCopierCopyPage(&copier,pages[0],pages[2]) == SPARK_STATUS_IO_ERROR);
	spark_stub_cuda_event_record_failure(0u);
	assert(cuda_stub_stream_sync_calls == syncs + 1u && copier.pending_count == 0u);
	assert(blocks[pages[0]].residency_reference_count == 1u && blocks[pages[2]].residency_reference_count == 1u);
	assert(SparkKvDeviceCopierDrain(&copier) == SPARK_STATUS_OK);
	SparkKvDeviceCopierDestroy(&copier);
	assert(SparkDeviceQueueDestroy(queue) == SPARK_STATUS_OK && SparkDeviceFree(&device) == SPARK_STATUS_OK);
	Open();
	SparkStageModuleAtomicStateArrayInitialize(slot_states,TEST_SLOTS);
	SparkStageModuleAtomicStateArrayInitialize(lane_states,TEST_LANES);
	memset(&request,0,sizeof(request));
	request.descriptor_bytes = sizeof(request);
	request.program_id = 7u;
	request.control_generation = 3u;
	request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_RESET;
	assert(cudaStreamCreate(&stream) == cudaSuccess && SparkDeviceQueueAdopt(&queue,stream,"kvtest execution") == SPARK_STATUS_OK);
	{
		const SparkDeviceRange table = { &BINDING.pool, 0u };
		assert(SparkDeviceFill(BINDING.copy_queue,table,0xffu,sizeof(uint32_t)) == SPARK_STATUS_OK);
	}
	syncs = cuda_stub_stream_sync_calls;
	queries = cuda_stub_stream_query_calls;
	assert(SparkStageKvBindingAdmitReset(&BINDING,&request,&decision,slot_states,lane_states,queue) == SPARK_STATUS_OK);
	assert(decision.accepted == 1u && cuda_stub_stream_sync_calls == syncs + 1u && cuda_stub_stream_query_calls == queries + 1u);
	assert(SparkDeviceQueueDestroy(queue) == SPARK_STATUS_OK && cudaStreamDestroy(stream) == cudaSuccess);
	Close();
	printf("T20 copier contract: ok\n");
}

static void ExpectRefused(const SparkStageKvConfiguration *configuration,SparkStatus expected)
{
	assert(OpenWith(configuration) == expected);
	Unload();
}

static void TestSnapshotRefusals(void)
{
	SparkStageKvConfiguration configuration;
	SparkStageKvBinding other;
	int on_stack = 0;
	MakeDirectories();
	Configure(&configuration);
	memset(configuration.pack_sha256,0,sizeof(configuration.pack_sha256));
	ExpectRefused(&configuration,SPARK_STATUS_INVALID_ARGUMENT);
	Configure(&configuration);
	memset(configuration.contract_sha256,0,sizeof(configuration.contract_sha256));
	ExpectRefused(&configuration,SPARK_STATUS_INVALID_ARGUMENT);
	Configure(&configuration);
	configuration.model_id = "";
	ExpectRefused(&configuration,SPARK_STATUS_INVALID_ARGUMENT);
	Configure(&configuration);
	configuration.expert_codec = 0u;
	ExpectRefused(&configuration,SPARK_STATUS_INVALID_ARGUMENT);
	Configure(&configuration);
	configuration.driver_symbol = 0;
	ExpectRefused(&configuration,SPARK_STATUS_INVALID_ARGUMENT);
	Configure(&configuration);
	configuration.snapshot_directory = 0;
	ExpectRefused(&configuration,SPARK_STATUS_INVALID_ARGUMENT);
	Configure(&configuration);
	configuration.ledger_path = 0;
	ExpectRefused(&configuration,SPARK_STATUS_INVALID_ARGUMENT);
	Configure(&configuration);
	configuration.ledger_path = "relative-ledger";
	ExpectRefused(&configuration,SPARK_STATUS_INVALID_ARGUMENT);
	{
		char small[128],other[160];
		SparkKvLedger ledger;
		uint32_t slot = SPARK_KV_LEDGER_NO_SLOT;
		const uint64_t quota = UINT64_C(1) << 30,backing = (uint64_t)(TEST_LOGICAL - TEST_POSITIONS / TEST_BLOCK + 2u) * TEST_PAGE_BYTES;
		(void)snprintf(small,sizeof(small),"%s-small",LEDGER_PATH);
		(void)snprintf(other,sizeof(other),"%s-other-lane",LEDGER_PATH);
		(void)unlink(small);
		assert(SparkKvLedgerOpen(&ledger,small,4096u) == SPARK_STATUS_OK);
		Configure(&configuration);
		configuration.ledger_path = small;
		ExpectRefused(&configuration,SPARK_STATUS_CAPACITY_EXCEEDED);
		ledger.file->quota_bytes = quota;
		assert(SparkKvLedgerJoin(&ledger,SPARK_KV_LEDGER_KIND_BACKING,other,&slot) == SPARK_STATUS_OK);
		assert(SparkKvLedgerReserve(&ledger,slot,0u,quota - backing + 1u,SPARK_KV_LEDGER_NO_OLDEST,&(SparkKvLedgerVictim){0}) == SPARK_STATUS_OK);
		ExpectRefused(&configuration,SPARK_STATUS_CAPACITY_EXCEEDED);
		SparkKvLedgerLeave(&ledger,slot);
		assert(OpenWith(&configuration) == SPARK_STATUS_OK);
		Unload();
		SparkKvLedgerClose(&ledger);
		(void)unlink(small);
	}
	Configure(&configuration);
	configuration.expert_codec = 999u;
	ExpectRefused(&configuration,SPARK_STATUS_INVALID_ARGUMENT);
	Configure(&configuration);
	configuration.driver_symbol = &on_stack;
	ExpectRefused(&configuration,SPARK_STATUS_NOT_FOUND);
	Configure(&CONFIGURATION);
	assert(OpenWith(&CONFIGURATION) == SPARK_STATUS_OK);
	{
		SparkKvLedgerUsage usage;
		assert(SparkKvLedgerSample(&BINDING.ledger,&usage) == SPARK_STATUS_OK && usage.quota_bytes == SPARK_KV_NODE_QUOTA_BYTES);
		assert(usage.backing_slots == 1u && usage.backing_bytes == CONFIGURATION.backing_maximum_bytes && usage.snapshot_slots >= 1u);
	}
	configuration = CONFIGURATION;
	memset(&other,0,sizeof(other));
	assert(SparkStageKvBindingInitialize(&other,&configuration) == SPARK_STATUS_BUSY);
	SparkStageKvBindingDestroy(&other);
	Close();
	{
		SparkKvLedgerUsage usage;
		SparkKvLedger ledger;
		assert(SparkKvLedgerOpen(&ledger,LEDGER_PATH,0u) == SPARK_STATUS_OK && SparkKvLedgerSample(&ledger,&usage) == SPARK_STATUS_OK);
		assert(usage.backing_slots == 0u && usage.backing_bytes == 0u);
		SparkKvLedgerClose(&ledger);
	}
	printf("A10 snapshot refusals: no ledger path, a relative one, a node quota short of one page file and a node quota another lane's backing holds refuse, and the same quota admits the lane once that backing leaves; an open binding charges its backing to the node ledger and gives it back at destroy: ok\n");
}

static void PublishStep(uint64_t sequence,uint32_t slot,uint32_t position,uint32_t context,uint8_t identity,uint8_t seed,uint8_t *bytes)
{
	TestStep step;
	TestFinished finished = {0};
	uint32_t page;
	StepInit(&step,sequence,slot,position,context);
	StepPublish(&step,context,identity);
	StepStart(&step);
	page = LanePage(slot,position / TEST_BLOCK);
	FillPage(page,seed);
	PageBytes(page,bytes);
	assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	assert(atomic_load(&finished.count) == 1u && finished.status == SPARK_STATUS_OK);
}

static void ReleaseSequence(uint64_t sequence,uint32_t slot)
{
	TestStep release;
	StepRelease(&release,sequence,slot);
	assert(StepAdmit(&release,0u) == SPARK_STATUS_OK);
}

static void TestReleaseAfterFailedRun(void)
{
	TestStep step,release;
	TestFinished finished = {0};
	Open();
	StepInit(&step,41u,0u,0u,4u);
	StepStart(&step);
	assert(StepFinish(&step,SPARK_STATUS_IO_ERROR,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_IO_ERROR);
	StepRelease(&release,41u,0u);
	assert(StepAdmit(&release,0u) == SPARK_STATUS_OK);
	StepInit(&step,42u,0u,0u,4u);
	StepRun(&step);
	StepRelease(&release,43u,0u);
	assert(StepAdmit(&release,0u) == SPARK_STATUS_NOT_FOUND);
	ReleaseSequence(42u,0u);
	Close();
	printf("release after a failed run: the failed run already freed the slot, so its release succeeds and the slot takes a new sequence; releasing another sequence's slot is refused: ok\n");
}

static SparkStatus RestorePrefix(uint64_t sequence,uint32_t slot,uint32_t tokens,uint8_t identity,uint8_t pages[][TEST_PAGE_BYTES],uint32_t page_count)
{
	TestStep step;
	uint8_t bytes[TEST_PAGE_BYTES];
	uint32_t index;
	SparkStatus status;
	uint32_t attempt;
	StepInit(&step,sequence,slot,tokens,tokens);
	StepPrefix(&step,tokens,identity);
	status = StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE);
	for (attempt=0u; status == SPARK_STATUS_PENDING && attempt<500u; attempt++)
	{
		SleepMs(2u);
		status = StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE);
	}
	if ( status != SPARK_STATUS_OK )
		return(status);
	for (index=0u; index<page_count; index++)
	{
		PageBytes(LanePage(slot,index),bytes);
		assert(memcmp(bytes,pages[index],TEST_PAGE_BYTES) == 0);
	}
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) == SPARK_STATUS_OK);
	return(SPARK_STATUS_OK);
}

static void PublishTwoPageChain(uint8_t pages[2][TEST_PAGE_BYTES])
{
	PublishStep(1u,0u,0u,4u,0x70u,0x31u,pages[0]);
	PublishStep(1u,0u,4u,8u,0x71u,0x32u,pages[1]);
	ReleaseSequence(1u,0u);
}

static void SetRestoreSlot(uint32_t index,const SparkModelDriverCacheLane *lane,uint32_t state)
{
	assert(pthread_mutex_lock(&BINDING.mutex) == 0);
	memset(&BINDING.restores[index],0,sizeof(BINDING.restores[index]));
	BINDING.restores[index].identity = lane->prefix_identity;
	BINDING.restores[index].token_count = lane->prefix_token_count;
	BINDING.restores[index].state = state;
	BINDING.restores[index].status = SPARK_STATUS_NOT_FOUND;
	BINDING.restores[index].done_ns = 1u;
	assert(pthread_mutex_unlock(&BINDING.mutex) == 0);
}

static void TestRestoreGateWaitsForEveryLane(void)
{
	TestStep wave,second;
	SparkModelDriverCacheLane lanes[2];
	uint64_t jobs;
	SparkStatus status;
	Open();
	StepInit(&wave,61u,0u,8u,8u);
	StepPrefix(&wave,8u,0x93u);
	StepInit(&second,62u,1u,8u,8u);
	StepPrefix(&second,8u,0x94u);
	lanes[0] = wave.lane;
	lanes[1] = second.lane;
	wave.request.cache_lanes = lanes;
	wave.request.cache_lane_count = wave.request.active_slot_count = wave.request.new_token_count = 2u;
	SetRestoreSlot(0u,&lanes[0],SPARK_STAGE_KV_RESTORE_DONE);
	SetRestoreSlot(1u,&lanes[1],SPARK_STAGE_KV_RESTORE_RUNNING);
	jobs = BINDING.restore_jobs;
	assert(StepAdmit(&wave,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_PENDING);
	assert(BINDING.restores[0].state == SPARK_STAGE_KV_RESTORE_DONE && BINDING.restores[1].state == SPARK_STAGE_KV_RESTORE_RUNNING && BINDING.restore_jobs == jobs);
	assert(StepAdmit(&wave,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_PENDING);
	assert(BINDING.restores[0].state == SPARK_STAGE_KV_RESTORE_DONE && BINDING.restore_jobs == jobs);
	SetRestoreSlot(1u,&lanes[1],SPARK_STAGE_KV_RESTORE_DONE);
	status = StepAdmit(&wave,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE);
	assert(status != SPARK_STATUS_PENDING && BINDING.restore_jobs == jobs);
	assert(BINDING.restores[0].state == SPARK_STAGE_KV_RESTORE_FREE && BINDING.restores[1].state == SPARK_STAGE_KV_RESTORE_FREE);
	if ( status == SPARK_STATUS_OK )
		assert(StepAdmit(&wave,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) == SPARK_STATUS_OK);
	Close();
	printf("restore gate: a wave answered PENDING keeps the finished restores of its other lanes, queues no new job for them, and frees them only when every lane is ready: ok\n");
}

static void TestSnapshotRestartRestore(void)
{
	SparkModelDriverKvStoreCounters counters;
	uint8_t pages[2][TEST_PAGE_BYTES];
	TestStderrCapture capture;
	char *output;
	Open();
	PublishTwoPageChain(pages);
	Unload();
	TestKvServerFinish();
	TestKvServerStart(64ull << 20);
	assert(OpenWith(&CONFIGURATION) == SPARK_STATUS_OK);
	assert(BINDING.kv_pool.reattached == 0u && BINDING.kv_pool_adopted_pages == 0u);
	TestStderrCaptureBegin(&capture);
	assert(RestorePrefix(2u,1u,8u,0x71u,pages,2u) == SPARK_STATUS_OK);
	output = TestStderrCaptureEnd(&capture);
	assert(BINDING.restore_jobs == 1u && BINDING.restore_pending_answers >= 1u && __atomic_load_n(&BINDING.restore_imported_pages, __ATOMIC_ACQUIRE) == 2u && BINDING.transactions.restore_async == 1u);
	assert(strstr(output,"ERRSITE runtime/stage_kv_binding.c") == 0);
	free(output);
	SparkStageKvBindingKvStoreCounters(&BINDING,&counters);
	assert(counters.attached == 1u && counters.restore_count == 1u && counters.restore_page_count == 2u && counters.restore_failure_count == 0u);
	assert(counters.store_file_count == 2u && counters.store_foreign_layout_file_count == 0u && counters.store_used_bytes != 0u);
	assert(counters.pool_physical_pages == TEST_PHYSICAL && counters.pool_logical_pages == TEST_LOGICAL && counters.pool_resident_pages <= TEST_PHYSICAL);
	assert(counters.spill_digest_mismatches == 0u && counters.spill_read_errors == 0u);
	Close();
	printf("A10 restart restore: ok\n");
}

static int RemoveSnapshotEntry(const char *path,const struct stat *info,int flag,struct FTW *walk)
{
	(void)info;
	(void)flag;
	return(walk->level == 0 ? 0 : remove(path));
}

static uint32_t ValidPageEntries(uint64_t *oldest)
{
	uint32_t index,count = 0u;
	*oldest = UINT64_MAX;
	for (index=0u; index<BINDING.page_cache.entry_capacity; index++)
		if ( (BINDING.page_cache.entries[index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) != 0u )
		{
			count++;
			if ( BINDING.page_cache.entries[index].used_seconds < *oldest )
				*oldest = BINDING.page_cache.entries[index].used_seconds;
		}
	return(count);
}

static void AgePageEntries(uint64_t used_seconds)
{
	uint32_t index;
	for (index=0u; index<BINDING.page_cache.entry_capacity; index++)
		if ( (BINDING.page_cache.entries[index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) != 0u )
			BINDING.page_cache.entries[index].used_seconds = used_seconds;
}

static void TestAdoptedPagesKeepTheirAge(void)
{
	uint8_t pages[2][TEST_PAGE_BYTES];
	struct timespec now;
	uint64_t aged_since,oldest;
	uint32_t held;
	Open();
	PublishTwoPageChain(pages);
	assert(clock_gettime(CLOCK_REALTIME,&now) == 0);
	aged_since = (uint64_t)now.tv_sec - UINT64_C(400) * UINT64_C(86400);
	assert(ValidPageEntries(&oldest) == 2u && oldest + 60u >= (uint64_t)now.tv_sec);
	AgePageEntries(aged_since);
	Unload();
	assert(nftw(SNAPSHOT_DIRECTORY,RemoveSnapshotEntry,16,FTW_DEPTH | FTW_PHYS) == 0);
	assert(OpenWith(&CONFIGURATION) == SPARK_STATUS_OK);
	pthread_mutex_lock(&BINDING.mutex);
	held = ValidPageEntries(&oldest);
	pthread_mutex_unlock(&BINDING.mutex);
	assert(BINDING.kv_pool_adopted_pages == 2u && held == 2u && oldest == aged_since);
	Close();
	printf("adopted pages keep their age: pages last used 400 days ago are sealed into the weightd pool and come back with their age; none is dropped for being old\n");
}

static void WaitSavesIdle(void);

static void TestRestartAdoptsDevicePages(void)
{
	SparkModelDriverKvStoreCounters counters;
	uint8_t pages[2][TEST_PAGE_BYTES];
	uint64_t generation;
	Open();
	PublishTwoPageChain(pages);
	generation = BINDING.kv_pool.pool_generation;
	Unload();
	assert(nftw(SNAPSHOT_DIRECTORY,RemoveSnapshotEntry,16,FTW_DEPTH | FTW_PHYS) == 0);
	assert(OpenWith(&CONFIGURATION) == SPARK_STATUS_OK);
	assert(BINDING.kv_pool.reattached == 1u && BINDING.kv_pool.pool_generation == generation && BINDING.kv_pool_adopted_pages == 2u);
	SparkStageKvBindingKvStoreCounters(&BINDING,&counters);
	assert(counters.store_file_count == 0u);
	assert(RestorePrefix(2u,1u,8u,0x71u,pages,2u) == SPARK_STATUS_OK);
	WaitSavesIdle();
	assert(SparkKvSnapshotFlush(&BINDING.snapshot_store) == SPARK_STATUS_OK);
	SparkStageKvBindingKvStoreCounters(&BINDING,&counters);
	assert(counters.restore_page_count == 0u && counters.store_file_count == 2u);
	assert(counters.pool_reattached == 1u && counters.pool_adopted_pages == 2u && counters.pool_generation == generation && counters.pool_device_bytes == (uint64_t)BINDING.kv_pool.mapped_count * BINDING.kv_pool.chunk_bytes);
	Unload();
	assert(OpenWith(&CONFIGURATION) == SPARK_STATUS_OK);
	assert(BINDING.kv_pool_adopted_pages == 2u);
	BINDING.kv_pool_seal_cleared = 0u;
	Unload();
	assert(OpenWith(&CONFIGURATION) == SPARK_STATUS_OK);
	assert(BINDING.kv_pool.reattached == 1u && BINDING.kv_pool_adopted_pages == 0u);
	assert(RestorePrefix(2u,1u,8u,0x71u,pages,2u) == SPARK_STATUS_OK);
	SparkStageKvBindingKvStoreCounters(&BINDING,&counters);
	assert(counters.restore_page_count == 2u);
	Close();
	printf("restart adopts device pages: a clean shutdown seals the resident prefix pages in the weightd pool, the restart serves them with no snapshot reads, an unsealed pool adopts nothing and the prefix comes back from the snapshot store, whose files the adopted pages were re-saved to\n");
}

static void WaitSavesIdle(void)
{
	uint32_t attempt;
	for (attempt=0u; attempt<500u; attempt++)
	{
		uint32_t pending;
		assert(pthread_mutex_lock(&BINDING.mutex) == 0);
		pending = SparkKvPageCacheSavePending(&BINDING.page_cache);
		assert(pthread_mutex_unlock(&BINDING.mutex) == 0);
		if ( pending == 0u )
			return;
		SleepMs(2u);
	}
	assert(0);
}

static void PublishStepRetry(uint64_t sequence,uint8_t identity,uint8_t seed,uint8_t *bytes,uint32_t read);

static void TestWriteMeterCountsAndAlerts(void)
{
	SparkModelDriverKvStoreCounters counters;
	SparkKvWriteMeter meter;
	uint8_t page[TEST_PAGE_BYTES];
	const uint64_t now = UINT64_C(5000000000);
	uint32_t chain;
	Open();
	assert(BINDING.page_store.write_meter == &BINDING.write_meter && BINDING.page_cache.write_meter == &BINDING.write_meter);
	for (chain=0u; chain<TEST_PHYSICAL + 2u; chain++)
	{
		PublishStepRetry(30u + chain,(uint8_t)(0x90u + chain),(uint8_t)(0x20u + chain),page,1u);
		WaitSavesIdle();
	}
	SparkStageKvBindingKvStoreCounters(&BINDING,&counters);
	assert(counters.save_page_count >= TEST_PHYSICAL + 2u && counters.save_failure_count == 0u);
	assert(counters.write_bytes >= counters.save_page_count * TEST_PAGE_BYTES + counters.spill_write_bytes && counters.write_bytes == counters.write_bytes_this_hour);
	assert(counters.write_bytes_previous_hour == 0u && counters.write_alerts == 0u && counters.write_alerting == 0u);
	Close();
	SparkKvWriteMeterInitialize(&meter,"test",now);
	SparkKvWriteMeterRecord(&meter,SPARK_KV_WRITE_ALERT_BYTES_PER_WINDOW,now + 1u);
	assert(meter.alert_count == 0u && SparkKvWriteMeterAlerting(&meter,now + 2u) == 0u);
	SparkKvWriteMeterRecord(&meter,1u,now + 3u);
	assert(meter.alert_count == 1u && SparkKvWriteMeterAlerting(&meter,now + 4u) == 1u);
	SparkKvWriteMeterRecord(&meter,UINT64_C(1) << 30,now + 5u);
	assert(meter.alert_count == 1u);
	SparkKvWriteMeterRecord(&meter,SPARK_KV_WRITE_ALERT_BYTES_PER_WINDOW + 1u,now + SPARK_KV_WRITE_METER_WINDOW_NS + 6u);
	assert(meter.alert_count == 2u && meter.previous_window_bytes == SPARK_KV_WRITE_ALERT_BYTES_PER_WINDOW + 1u + (UINT64_C(1) << 30));
	assert(meter.write_count == 4u && meter.written_bytes == 2u * SPARK_KV_WRITE_ALERT_BYTES_PER_WINDOW + 2u + (UINT64_C(1) << 30));
	assert(SparkKvWriteMeterAlerting(&meter,now + 2u * SPARK_KV_WRITE_METER_WINDOW_NS + 7u) == 0u && meter.window_bytes == 0u);
	printf("write meter: every snapshot save and spill goes through and is counted; above the hourly threshold one KV-WRITE-ALERT per hour is raised and nothing is refused\n");
}

static void ReadPrefixRetry(uint64_t sequence,uint32_t slot,uint32_t tokens,uint8_t identity)
{
	TestStep reader;
	SparkStatus status = SPARK_STATUS_BUSY;
	uint32_t attempt;
	StepInit(&reader,sequence,slot,tokens,tokens + 1u);
	StepPrefix(&reader,tokens,identity);
	for (attempt=0u; (status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING) && attempt<2000u; attempt++)
	{
		status = StepAdmit(&reader,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE);
		if ( status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING )
			SleepMs(1u);
	}
	assert(status == SPARK_STATUS_OK);
	assert(StepAdmit(&reader,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) == SPARK_STATUS_OK);
}

static void PublishStepRetry(uint64_t sequence,uint8_t identity,uint8_t seed,uint8_t *bytes,uint32_t read)
{
	TestStep step;
	TestFinished finished = {0};
	SparkStatus status = SPARK_STATUS_BUSY;
	uint32_t attempt,page;
	StepInit(&step,sequence,0u,0u,4u);
	StepPublish(&step,4u,identity);
	for (attempt=0u; (status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING) && attempt<2000u; attempt++)
	{
		status = StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE);
		if ( status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING )
			SleepMs(1u);
	}
	assert(status == SPARK_STATUS_OK);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT) == SPARK_STATUS_OK);
	assert(StepClaim(&step) == SPARK_STATUS_OK);
	page = LanePage(0u,0u);
	FillPage(page,seed);
	PageBytes(page,bytes);
	assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	assert(atomic_load(&finished.count) == 1u && finished.status == SPARK_STATUS_OK);
	if ( read != 0u )
		ReadPrefixRetry(sequence + 1000u,1u,4u,identity);
	ReleaseSequence(sequence,0u);
}

static uint32_t EntryFlags(uint8_t identity)
{
	SparkModelDriverCacheIdentity wanted;
	uint32_t index,flags = 0u;
	Identity(&wanted,identity);
	assert(pthread_mutex_lock(&BINDING.mutex) == 0);
	for (index=0u; index<BINDING.logical_page_count; index++)
		if ( (BINDING.entries[index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) != 0u && BINDING.entries[index].token_count == 4u &&
			memcmp(&BINDING.entries[index].identity,&wanted,sizeof(wanted)) == 0 )
			flags = BINDING.entries[index].flags | ((BINDING.blocks[BINDING.entries[index].logical_page_index].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) != 0u ? 0x80000000u : 0u);
	assert(pthread_mutex_unlock(&BINDING.mutex) == 0);
	return(flags);
}

static void TestParkedPrefixSaves(void)
{
	SparkModelDriverKvStoreCounters counters;
	uint8_t page[TEST_PAGE_BYTES],first[1][TEST_PAGE_BYTES];
	uint64_t maximum;
	uint32_t chain,flags,attempt;
	Open();
	assert(pthread_mutex_lock(&BINDING.mutex) == 0);
	maximum = BINDING.ledger.file->quota_bytes;
	BINDING.ledger.file->quota_bytes = 1u;
	assert(pthread_mutex_unlock(&BINDING.mutex) == 0);
	PublishStepRetry(60u,0xa0u,0x31u,first[0],1u);
	WaitSavesIdle();
	flags = EntryFlags(0xa0u);
	assert((flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) != 0u && (flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED) == 0u && (flags & 0x80000000u) != 0u);
	assert(pthread_mutex_lock(&BINDING.mutex) == 0);
	BINDING.ledger.file->quota_bytes = maximum;
	assert(pthread_mutex_unlock(&BINDING.mutex) == 0);
	for (chain=0u; chain<TEST_PHYSICAL + 1u && (EntryFlags(0xa0u) & 0x80000000u) != 0u; chain++)
	{
		PublishStepRetry(61u + chain,(uint8_t)(0xb0u + chain),(uint8_t)(0x40u + chain),page,1u);
		WaitSavesIdle();
	}
	for (attempt=0u; attempt<500u && (EntryFlags(0xa0u) & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED) == 0u; attempt++)
	{
		WaitSavesIdle();
		SleepMs(2u);
	}
	flags = EntryFlags(0xa0u);
	assert((flags & 0x80000000u) == 0u && (flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_SAVED) != 0u && BINDING.snapshot.park_save_queued_count >= 1u);
	SparkStageKvBindingKvStoreCounters(&BINDING,&counters);
	assert(counters.save_page_count >= 2u && counters.save_failure_count >= 1u);
	Unload();
	TestKvServerFinish();
	TestKvServerStart(64ull << 20);
	assert(OpenWith(&CONFIGURATION) == SPARK_STATUS_OK);
	assert(BINDING.kv_pool.reattached == 0u);
	assert(RestorePrefix(70u,1u,4u,0xa0u,first,1u) == SPARK_STATUS_OK);
	Close();
	printf("parked prefix saves: a prefix page whose save failed is saved when the arena parks it, from the spill copy, so it restores after a restart with a fresh pool\n");
}

static SparkModelDriverCacheProbe ProbePrefix(uint32_t token_count,uint8_t identity)
{
	SparkModelDriverCacheProbe probe;
	SparkModelDriverCacheLane lane;
	TestStep step;
	memset(&step,0,sizeof(step));
	memset(&lane,0,sizeof(lane));
	lane.flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX;
	lane.prefix_token_count = token_count;
	Identity(&lane.prefix_identity,identity);
	step.request.descriptor_bytes = (uint32_t)sizeof(step.request);
	step.request.program_id = 1u;
	step.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PROBE;
	step.request.cache_lanes = &lane;
	step.request.cache_lane_count = 1u;
	assert(SparkModelDriverAdmissionRequestIsValid(&step.request) == 1u);
	assert(SparkStageKvBindingAdmit(&BINDING,&step.request,&step.decision) == SPARK_STATUS_OK && step.decision.accepted == 1u &&
		SparkModelDriverAdmissionDecisionStatus(&step.decision) == SPARK_STATUS_OK);
	SparkModelDriverLoadCacheProbe(&step.decision,&probe);
	return(probe);
}

static void RemoveSavedPages(uint32_t token_count,uint8_t seed)
{
	SparkModelDriverCacheIdentity identity;
	SparkKvSnapshotKey key;
	memset(&key,0,sizeof(key));
	Identity(&identity,seed);
	memcpy(key.layout_sha256,BINDING.page_cache.snapshot->layout_sha256,sizeof(key.layout_sha256));
	memcpy(key.identity_sha256,identity.sha256,sizeof(key.identity_sha256));
	key.token_count = token_count;
	key.file_kind = SPARK_KV_SNAPSHOT_FILE_PAGES;
	assert(SparkKvSnapshotRemove(BINDING.page_cache.snapshot->store,&key) == SPARK_STATUS_OK);
}

static void TestProbeNeverOverstates(void)
{
	SparkModelDriverCacheProbe probe;
	uint8_t pages[2][TEST_PAGE_BYTES];
	Open();
	PublishTwoPageChain(pages);
	Unload();
	TestKvServerFinish();
	TestKvServerStart(64ull << 20);
	assert(OpenWith(&CONFIGURATION) == SPARK_STATUS_OK);
	probe = ProbePrefix(8u,0x71u);
	assert(probe.held_token_count == 0u && probe.saved_token_count == 8u && probe.state_token_count == 8u);
	probe = ProbePrefix(4u,0x70u);
	assert(probe.held_token_count == 0u && probe.saved_token_count == 4u);
	RemoveSavedPages(4u,0x70u);
	probe = ProbePrefix(8u,0x71u);
	assert(probe.held_token_count == 0u && probe.resident_token_count == 0u && probe.saved_token_count == 0u && probe.state_token_count == 0u);
	probe = ProbePrefix(4u,0x70u);
	assert(probe.saved_token_count == 0u && probe.state_token_count == 0u);
	assert(BINDING.restore_jobs == 0u);
	Close();
	printf("cache probe: a saved leaf whose root page the store no longer has reads as not saved and without a resume point\n");
}

static void TestRestoreHintStartsEarly(void)
{
	SparkModelDriverCacheProbe probe;
	TestStep hint;
	SparkModelDriverCacheLane lane;
	uint8_t pages[2][TEST_PAGE_BYTES];
	uint32_t attempt;
	Open();
	PublishTwoPageChain(pages);
	Unload();
	TestKvServerFinish();
	TestKvServerStart(64ull << 20);
	assert(OpenWith(&CONFIGURATION) == SPARK_STATUS_OK);
	memset(&hint,0,sizeof(hint));
	memset(&lane,0,sizeof(lane));
	lane.flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX;
	lane.prefix_token_count = 8u;
	Identity(&lane.prefix_identity,0x71u);
	hint.request.descriptor_bytes = (uint32_t)sizeof(hint.request);
	hint.request.program_id = 1u;
	hint.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_HINT;
	hint.request.cache_lanes = &lane;
	hint.request.cache_lane_count = 1u;
	probe = ProbePrefix(8u,0x71u);
	assert(probe.held_token_count == 0u && probe.resident_token_count == 0u && probe.saved_token_count == 8u && probe.state_token_count == 8u &&
		probe.read_token_count == 0u);
	probe = ProbePrefix(8u,0x55u);
	assert(probe.held_token_count == 0u && probe.resident_token_count == 0u && probe.saved_token_count == 0u && probe.state_token_count == 0u);
	assert(BINDING.restore_hints == 0u && BINDING.restore_jobs == 0u);
	assert(SparkStageKvBindingAdmit(&BINDING,&hint.request,&hint.decision) == SPARK_STATUS_OK && hint.decision.accepted == 1u &&
		SparkModelDriverAdmissionDecisionStatus(&hint.decision) == SPARK_STATUS_OK);
	assert(BINDING.restore_hints == 1u && BINDING.restore_hinted_jobs == 1u);
	for (attempt=0u; __atomic_load_n(&BINDING.restore_imported_pages, __ATOMIC_ACQUIRE) < 2u && attempt<500u; attempt++)
		SleepMs(2u);
	assert(__atomic_load_n(&BINDING.restore_imported_pages, __ATOMIC_ACQUIRE) == 2u);
	assert(RestorePrefix(2u,1u,8u,0x71u,pages,2u) == SPARK_STATUS_OK && BINDING.restore_pending_answers == 0u && BINDING.restore_jobs == 1u);
	assert(SparkStageKvBindingAdmit(&BINDING,&hint.request,&hint.decision) == SPARK_STATUS_OK && BINDING.restore_hinted_jobs == 1u);
	probe = ProbePrefix(8u,0x71u);
	assert(probe.held_token_count == 8u && probe.resident_token_count == 8u && probe.saved_token_count == 8u && probe.state_token_count == 8u &&
		probe.read_token_count == 8u);
	RemoveSavedPages(4u,0x70u);
	probe = ProbePrefix(8u,0x71u);
	assert(probe.held_token_count == 8u && probe.resident_token_count == 8u && probe.saved_token_count == 0u && probe.state_token_count == 8u);
	Close();
	printf("restore hint: a hinted prefix restores before its prepare, which is admitted without waiting; a resident prefix queues nothing\n");
	printf("cache probe: a prefix saved on disk and not yet restored reads as saved and not held, an unknown one as nothing, a restored one as held, resident and saved until the store loses a page of it, and a probe starts no restore\n");
}

static void ExpectForeignLayout(const SparkStageKvConfiguration *configuration,uint8_t pages[2][TEST_PAGE_BYTES])
{
	SparkModelDriverKvStoreCounters counters;
	assert(OpenWith(configuration) == SPARK_STATUS_OK);
	assert(RestorePrefix(2u,1u,8u,0x71u,pages,2u) == SPARK_STATUS_NOT_FOUND);
	SparkStageKvBindingKvStoreCounters(&BINDING,&counters);
	assert(counters.restore_miss_count == 1u && counters.store_foreign_layout_file_count == 2u && counters.store_file_count == 2u);
	Unload();
}

static void TestSnapshotLayoutSeparation(void)
{
	SparkStageKvConfiguration configuration;
	uint8_t pages[2][TEST_PAGE_BYTES];
	Open();
	PublishTwoPageChain(pages);
	Unload();
	configuration = CONFIGURATION;
	configuration.expert_codec = SPARK_WEIGHT_CODEC_BF16;
	ExpectForeignLayout(&configuration,pages);
	configuration = CONFIGURATION;
	configuration.pack_sha256[7] ^= 1u;
	ExpectForeignLayout(&configuration,pages);
	configuration = CONFIGURATION;
	configuration.contract_sha256[3] ^= 1u;
	ExpectForeignLayout(&configuration,pages);
	configuration = CONFIGURATION;
	configuration.model_revision = "fixture-2";
	ExpectForeignLayout(&configuration,pages);
	assert(OpenWith(&CONFIGURATION) == SPARK_STATUS_OK);
	assert(RestorePrefix(2u,1u,8u,0x71u,pages,2u) == SPARK_STATUS_OK);
	Close();
	printf("A10 layout separation: ok\n");
}

static void TestSnapshotDestroySavesAll(void)
{
	uint8_t pages[3][1][TEST_PAGE_BYTES];
	uint32_t chain;
	Open();
	for (chain=0u; chain<3u; chain++)
	{
		PublishStep(10u + chain,0u,0u,4u,(uint8_t)(0x80u + chain),(uint8_t)(0x40u + chain),pages[chain][0]);
		ReleaseSequence(10u + chain,0u);
	}
	Unload();
	TestKvServerFinish();
	TestKvServerStart(64ull << 20);
	assert(OpenWith(&CONFIGURATION) == SPARK_STATUS_OK);
	for (chain=0u; chain<3u; chain++)
		assert(RestorePrefix(20u + chain,1u,4u,(uint8_t)(0x80u + chain),pages[chain],1u) == SPARK_STATUS_OK);
	assert(BINDING.page_cache.snapshot->restore_count == 3u);
	Close();
	printf("A10 destroy saves every published chain: ok\n");
}

#define TEST_RECURRENT_BYTES 48u

typedef struct TestRecurrent
{
	uint8_t lanes[TEST_LANES][TEST_RECURRENT_BYTES];
	uint32_t to_buffer;
	uint32_t from_buffer;
	SparkDeviceQueue *last_queue;
	SparkStatus fail;
} TestRecurrent;

static TestRecurrent RECURRENT;

static SparkStatus TestRecurrentCopy(void *context,uint32_t direction,uint32_t slot,void *buffer,uint64_t bytes,SparkDeviceQueue *queue)
{
	TestRecurrent *recurrent = context;
	assert(recurrent == &RECURRENT && slot < TEST_LANES && bytes == TEST_RECURRENT_BYTES && buffer != 0);
	if ( recurrent->fail != SPARK_STATUS_OK )
		return(recurrent->fail);
	recurrent->last_queue = queue;
	if ( direction == SPARK_STAGE_KV_RECURRENT_TO_BUFFER )
	{
		recurrent->to_buffer++;
		memcpy(buffer,recurrent->lanes[slot],TEST_RECURRENT_BYTES);
	}
	else
	{
		assert(direction == SPARK_STAGE_KV_RECURRENT_FROM_BUFFER);
		recurrent->from_buffer++;
		memcpy(recurrent->lanes[slot],buffer,TEST_RECURRENT_BYTES);
	}
	return(SPARK_STATUS_OK);
}

static void ConfigureRecurrent(SparkStageKvConfiguration *configuration)
{
	Configure(configuration);
	configuration->recurrent.lane_bytes = TEST_RECURRENT_BYTES;
	configuration->recurrent.checkpoint_token_count = 4u * TEST_BLOCK;
	configuration->recurrent.copy = TestRecurrentCopy;
	configuration->recurrent.context = &RECURRENT;
	configuration->recurrent.memory_bytes = (uint64_t)TEST_LOGICAL * TEST_RECURRENT_BYTES;
	memset(&RECURRENT,0,sizeof(RECURRENT));
}

static void TestRecurrentRoundTrip(void)
{
	TestStep step,other;
	TestFinished finished = {0},other_finished = {0};
	SparkStageKvRecurrentCounters counters;
	SparkDeviceQueue *queue = (SparkDeviceQueue *)(uintptr_t)0x51u;
	uint64_t published;
	uint32_t index;
	MakeDirectories();
	ConfigureRecurrent(&CONFIGURATION);
	assert(OpenWith(&CONFIGURATION) == SPARK_STATUS_OK && BINDING.state_slot_count == TEST_LOGICAL);
	StepInit(&step,1u,0u,0u,4u);
	StepPublish(&step,4u,0x90u);
	StepStart(&step);
	StepInit(&other,5u,1u,0u,3u);
	StepStart(&other);
	for (index=0u; index<TEST_RECURRENT_BYTES; index++)
		RECURRENT.lanes[0][index] = (uint8_t)(0xc0u + index);
	assert(SparkStageKvBindingRecurrentCapture(&BINDING,&other.slot,1u,queue) == SPARK_STATUS_OK && RECURRENT.to_buffer == 0u);
	assert(SparkStageKvBindingRecurrentCapture(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK);
	assert(RECURRENT.to_buffer == 1u && RECURRENT.last_queue == queue && (BINDING.lane_state_flags[0] & SPARK_STAGE_KV_LANE_STATE_CAPTURED) != 0u);
	assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(StepFinish(&other,SPARK_STATUS_OK,&other_finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	assert(finished.status == SPARK_STATUS_OK && other_finished.status == SPARK_STATUS_OK && BINDING.lane_state_flags[0] == 0u);
	SparkStageKvBindingTakeRecurrentCounters(&BINDING,&counters);
	assert(counters.captures == 1u && counters.capture_bytes == TEST_RECURRENT_BYTES && counters.restores == 0u);
	ReleaseSequence(1u,0u);
	ReleaseSequence(5u,1u);
	StepInit(&step,2u,1u,4u,5u);
	StepPrefix(&step,4u,0x90u);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK);
	assert((BINDING.lane_state_flags[1] & SPARK_STAGE_KV_LANE_STATE_RESTORE_READY) != 0u);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT) == SPARK_STATUS_OK);
	assert(StepClaim(&step) == SPARK_STATUS_OK);
	memset(RECURRENT.lanes[1],0,TEST_RECURRENT_BYTES);
	assert(SparkStageKvBindingRecurrentRestore(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK);
	assert(RECURRENT.from_buffer == 1u && RECURRENT.last_queue == queue && memcmp(RECURRENT.lanes[1],RECURRENT.lanes[0],TEST_RECURRENT_BYTES) == 0);
	SparkStageKvBindingTakeRecurrentCounters(&BINDING,&counters);
	assert(counters.restores == 1u && counters.restore_bytes == TEST_RECURRENT_BYTES);
	assert(StepFinish(&step,SPARK_STATUS_IO_ERROR,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_IO_ERROR);
	assert(BINDING.lanes[1].phase == SPARK_KV_LANE_TRANSACTION_EMPTY && BINDING.lane_state_flags[1] == 0u);
	StepInit(&step,3u,0u,4u,5u);
	StepPrefix(&step,4u,0x90u);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK && BINDING.lane_state_flags[0] != 0u);
	{
		SparkStatus reset;
		uint32_t attempt = 0u;
		while ( (reset = SparkStageKvBindingReset(&BINDING,2u)) == SPARK_STATUS_BUSY && attempt++ < 1000u )
			SleepMs(1u);
		assert(reset == SPARK_STATUS_OK);
	}
	for (index=0u; index<TEST_LANES; index++)
		assert(BINDING.lane_state_flags[index] == 0u && BINDING.lanes[index].phase == SPARK_KV_LANE_TRANSACTION_EMPTY);
	SparkStageKvBindingTakeRecurrentCounters(&BINDING,&counters);
	assert(counters.restores == 1u && counters.captures == 0u);
	published = BINDING.page_cache.published_page_count;
	StepInit(&step,4u,0u,0u,4u);
	StepPublish(&step,4u,0x91u);
	StepStart(&step);
	RECURRENT.fail = SPARK_STATUS_IO_ERROR;
	assert(SparkStageKvBindingRecurrentCapture(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_IO_ERROR);
	RECURRENT.fail = SPARK_STATUS_OK;
	assert(StepFinish(&step,SPARK_STATUS_IO_ERROR,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_IO_ERROR);
	assert(BINDING.page_cache.published_page_count == published && BINDING.lane_state_flags[0] == 0u);
	SparkStageKvBindingTakeRecurrentCounters(&BINDING,&counters);
	assert(counters.captures == 0u && counters.restores == 0u);
	Close();
	printf("A11 recurrent state: captured only for publishing lanes, recorded at finish, restored on a prefix hit at claim, cleared by reset and by a failed finish: ok\n");
}

static void TestRecurrentResumeOnTheSameLane(void)
{
	TestStep step;
	TestFinished finished = {0};
	SparkStageKvRecurrentCounters counters;
	SparkDeviceQueue *queue = (SparkDeviceQueue *)(uintptr_t)0x51u;
	uint8_t first[TEST_RECURRENT_BYTES],second[TEST_RECURRENT_BYTES],stored[SPARK_KV_PAGE_STORE_DIGEST_BYTES];
	uint32_t index,page;
	MakeDirectories();
	ConfigureRecurrent(&CONFIGURATION);
	assert(OpenWith(&CONFIGURATION) == SPARK_STATUS_OK);
	for (index=0u; index<TEST_RECURRENT_BYTES; index++)
	{
		first[index] = (uint8_t)(0xc0u + index);
		second[index] = (uint8_t)(0x10u + 3u * index);
	}
	StepInit(&step,1u,0u,0u,4u);
	StepPublish(&step,4u,0x90u);
	StepStart(&step);
	memcpy(RECURRENT.lanes[0],first,sizeof(first));
	assert(SparkStageKvBindingRecurrentCapture(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK);
	assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK && SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
	page = BINDING.lane_held_pages[0];
	assert(page < TEST_LOGICAL && SparkKvPageStoreRecordDigest(&BINDING.state_store,page,BINDING.lane_held_generations[0],stored) == SPARK_STATUS_OK &&
		memcmp(stored,BINDING.lane_held_digests,sizeof(stored)) == 0);
	for (index=16u; index<SPARK_KV_PAGE_STORE_DIGEST_BYTES; index++)
		assert(stored[index] == 0u);
	SparkStageKvBindingTakeRecurrentCounters(&BINDING,&counters);
	assert(counters.captures == 1u && counters.restores == 0u && counters.restore_skips == 0u);
	ReleaseSequence(1u,0u);
	StepInit(&step,2u,0u,4u,5u);
	StepPrefix(&step,4u,0x90u);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK && (BINDING.lane_state_flags[0] & SPARK_STAGE_KV_LANE_STATE_RESTORE_READY) != 0u);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT) == SPARK_STATUS_OK && StepClaim(&step) == SPARK_STATUS_OK);
	memset(RECURRENT.lanes[0],0,TEST_RECURRENT_BYTES);
	assert(SparkStageKvBindingRecurrentRestore(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK && memcmp(RECURRENT.lanes[0],first,sizeof(first)) == 0);
	SparkStageKvBindingTakeRecurrentCounters(&BINDING,&counters);
	assert(counters.restores == 1u && counters.restore_skips == 1u);
	assert(StepFinish(&step,SPARK_STATUS_IO_ERROR,&finished) == SPARK_STATUS_OK && SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	StepInit(&step,3u,1u,4u,5u);
	StepPrefix(&step,4u,0x90u);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK && StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT) == SPARK_STATUS_OK &&
		StepClaim(&step) == SPARK_STATUS_OK);
	memset(RECURRENT.lanes[1],0,TEST_RECURRENT_BYTES);
	assert(SparkStageKvBindingRecurrentRestore(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK && memcmp(RECURRENT.lanes[1],first,sizeof(first)) == 0);
	SparkStageKvBindingTakeRecurrentCounters(&BINDING,&counters);
	assert(counters.restores == 1u && counters.restore_skips == 1u);
	assert(StepFinish(&step,SPARK_STATUS_IO_ERROR,&finished) == SPARK_STATUS_OK && SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	StepInit(&step,4u,0u,0u,4u);
	StepPublish(&step,4u,0x91u);
	StepStart(&step);
	memcpy(RECURRENT.lanes[0],second,sizeof(second));
	assert(SparkStageKvBindingRecurrentCapture(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK);
	assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK && SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
	assert(BINDING.lane_held_pages[0] != page);
	ReleaseSequence(4u,0u);
	StepInit(&step,41u,1u,0u,4u);
	StepPublish(&step,4u,0x92u);
	StepStart(&step);
	memcpy(RECURRENT.lanes[1],second,sizeof(second));
	assert(SparkStageKvBindingRecurrentCapture(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK);
	assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK && SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
	assert(BINDING.lane_held_pages[1] != page);
	ReleaseSequence(41u,1u);
	StepInit(&step,5u,0u,4u,5u);
	StepPrefix(&step,4u,0x90u);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK && StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT) == SPARK_STATUS_OK &&
		StepClaim(&step) == SPARK_STATUS_OK);
	memset(RECURRENT.lanes[0],0,TEST_RECURRENT_BYTES);
	assert(SparkStageKvBindingRecurrentRestore(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK && memcmp(RECURRENT.lanes[0],first,sizeof(first)) == 0);
	SparkStageKvBindingTakeRecurrentCounters(&BINDING,&counters);
	assert(counters.restores == 1u && counters.restore_skips == 0u && BINDING.lane_held_pages[0] == page);
	assert(StepFinish(&step,SPARK_STATUS_IO_ERROR,&finished) == SPARK_STATUS_OK && SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	Close();
	printf("A11b recurrent state on the same lane: a lane that still holds a record's bytes resumes without reading the state store, an idle donor lane hands off its held buffer across slots without reading the store, once all lanes hold other states a resume reads the store again, every restore gives the captured bytes, and a memory store's record digest is the fast checksum: ok\n");
}

static void TestRecurrentStateSurvivesRestart(void)
{
	TestStep step;
	TestFinished finished = {0};
	SparkModelDriverKvStoreCounters counters;
	SparkKvSnapshotKey state_key;
	SparkDeviceQueue *queue = (SparkDeviceQueue *)(uintptr_t)0x52u;
	SparkStatus status;
	uint32_t index,attempt;
	MakeDirectories();
	ConfigureRecurrent(&CONFIGURATION);
	assert(OpenWith(&CONFIGURATION) == SPARK_STATUS_OK);
	StepInit(&step,1u,0u,0u,4u);
	StepPublish(&step,4u,0x92u);
	StepStart(&step);
	for (index=0u; index<TEST_RECURRENT_BYTES; index++)
		RECURRENT.lanes[0][index] = (uint8_t)(0x30u + index);
	assert(SparkStageKvBindingRecurrentCapture(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK);
	assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
	ReleaseSequence(1u,0u);
	memset(&state_key,0,sizeof(state_key));
	memcpy(state_key.layout_sha256,BINDING.layout_sha256,sizeof(state_key.layout_sha256));
	Identity((SparkModelDriverCacheIdentity *)state_key.identity_sha256,0x92u);
	state_key.token_count = 4u;
	state_key.file_kind = SPARK_KV_SNAPSHOT_FILE_STATE;
	WaitSavesIdle();
	assert(SparkKvSnapshotFlush(&BINDING.snapshot_store) == SPARK_STATUS_OK && SparkKvSnapshotContains(&BINDING.snapshot_store,&state_key) == 0u);
	Unload();
	TestKvServerFinish();
	TestKvServerStart(64ull << 20);
	ConfigureRecurrent(&CONFIGURATION);
	assert(OpenWith(&CONFIGURATION) == SPARK_STATUS_OK);
	StepInit(&step,2u,1u,4u,5u);
	StepPrefix(&step,4u,0x92u);
	status = StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE);
	for (attempt=0u; status == SPARK_STATUS_PENDING && attempt<500u; attempt++)
	{
		SleepMs(2u);
		status = StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE);
	}
	SparkStageKvBindingKvStoreCounters(&BINDING,&counters);
	printf("recurrent restart: prepare status %u, restores %llu pages %llu misses %llu store files %llu\n",(unsigned)status,(unsigned long long)counters.restore_count,
		(unsigned long long)counters.restore_page_count,(unsigned long long)counters.restore_miss_count,(unsigned long long)counters.store_file_count);
	assert(status == SPARK_STATUS_OK && (BINDING.lane_state_flags[1] & SPARK_STAGE_KV_LANE_STATE_RESTORE_READY) != 0u);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT) == SPARK_STATUS_OK && StepClaim(&step) == SPARK_STATUS_OK);
	memset(RECURRENT.lanes[1],0,TEST_RECURRENT_BYTES);
	assert(SparkStageKvBindingRecurrentRestore(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK);
	for (index=0u; index<TEST_RECURRENT_BYTES; index++)
		assert(RECURRENT.lanes[1][index] == (uint8_t)(0x30u + index));
	assert(StepFinish(&step,SPARK_STATUS_IO_ERROR,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	Close();
	printf("A11 recurrent restart: the newest state of a released sequence between checkpoints stays out of the snapshot store while no request has read it, the engine's close saves it, and it restores into a new engine: ok\n");
}

static void TestPromptCheckpointPersists(void)
{
	TestStep step,stateless,reader;
	TestFinished finished = {0};
	SparkKvSnapshotKey state_key;
	SparkDeviceQueue *queue = (SparkDeviceQueue *)(uintptr_t)0x53u;
	uint32_t attempt;
	MakeDirectories();
	ConfigureRecurrent(&CONFIGURATION);
	assert(OpenWith(&CONFIGURATION) == SPARK_STATUS_OK);
	StepInit(&step,1u,0u,0u,4u);
	StepPublish(&step,4u,0x93u);
	StepStart(&step);
	assert(SparkStageKvBindingRecurrentCapture(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK);
	assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
	memset(&state_key,0,sizeof(state_key));
	memcpy(state_key.layout_sha256,BINDING.layout_sha256,sizeof(state_key.layout_sha256));
	Identity((SparkModelDriverCacheIdentity *)state_key.identity_sha256,0x93u);
	state_key.token_count = 4u;
	state_key.file_kind = SPARK_KV_SNAPSHOT_FILE_STATE;
	WaitSavesIdle();
	assert(SparkKvSnapshotFlush(&BINDING.snapshot_store) == SPARK_STATUS_OK && SparkKvSnapshotContains(&BINDING.snapshot_store,&state_key) == 0u);
	assert(BINDING.page_cache.checkpoint_persist_count == 0u && BINDING.page_cache.sequences[0].sequence_id == 1u);
	StepInit(&reader,3u,1u,4u,5u);
	StepPrefix(&reader,4u,0x93u);
	StepPublish(&reader,5u,0x95u);
	reader.lane.flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS;
	StepStart(&reader);
	assert(SparkStageKvBindingRecurrentRestore(&BINDING,&reader.slot,1u,queue) == SPARK_STATUS_OK);
	assert(StepFinish(&reader,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
	for (attempt=0u; SparkKvSnapshotContains(&BINDING.snapshot_store,&state_key) == 0u && attempt<1000u; attempt++)
		SleepMs(2u);
	assert(SparkKvSnapshotFlush(&BINDING.snapshot_store) == SPARK_STATUS_OK && SparkKvSnapshotContains(&BINDING.snapshot_store,&state_key) != 0u);
	assert(BINDING.page_cache.sequences[0].sequence_id == 1u);
	ReleaseSequence(3u,1u);
	StepInit(&stateless,2u,1u,0u,4u);
	StepPublish(&stateless,4u,0x94u);
	stateless.lane.flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS;
	StepStart(&stateless);
	assert(SparkStageKvBindingRecurrentCapture(&BINDING,&stateless.slot,1u,queue) == SPARK_STATUS_OK);
	assert(StepFinish(&stateless,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
	assert(BINDING.page_cache.checkpoint_persist_count == 0u);
	ReleaseSequence(1u,0u);
	ReleaseSequence(2u,1u);
	Close();
	printf("A11 prompt checkpoint: a state captured off the checkpoint stride stays in memory until another request reads it, then reaches the snapshot store while its own sequence is still live, and a stateless publish is not persisted: ok\n");
}

static void TestRecurrentRefusals(void)
{
	SparkStageKvConfiguration configuration;
	MakeDirectories();
	ConfigureRecurrent(&configuration);
	configuration.recurrent.copy = 0;
	ExpectRefused(&configuration,SPARK_STATUS_INVALID_ARGUMENT);
	ConfigureRecurrent(&configuration);
	configuration.recurrent.lane_bytes = 0u;
	ExpectRefused(&configuration,SPARK_STATUS_INVALID_ARGUMENT);
	ConfigureRecurrent(&configuration);
	configuration.recurrent.memory_bytes = 0u;
	ExpectRefused(&configuration,SPARK_STATUS_CAPACITY_EXCEEDED);
	ConfigureRecurrent(&configuration);
	configuration.recurrent.memory_bytes = (2u * TEST_LANES + 1u) * TEST_RECURRENT_BYTES;
	ExpectRefused(&configuration,SPARK_STATUS_CAPACITY_EXCEEDED);
	ConfigureRecurrent(&configuration);
	configuration.backing_maximum_bytes = (uint64_t)(TEST_LOGICAL - TEST_POSITIONS / TEST_BLOCK + 1u) * TEST_PAGE_BYTES;
	ExpectRefused(&configuration,SPARK_STATUS_CAPACITY_EXCEEDED);
	RemoveDirectories();
	printf("A11 recurrent refusals: a lane size without a copy hook, a hook without a lane size, no state memory, state memory short of two checkpoints per resident lane plus two, and backing short of the page spill refuse: ok\n");
}

static void PublishCheckpoint(uint64_t sequence,uint8_t seed,uint32_t stateless)
{
	TestStep step;
	TestFinished finished = {0};
	uint32_t captured = RECURRENT.to_buffer,attempt;
	SparkStatus status = SPARK_STATUS_BUSY;
	StepInit(&step,sequence,0u,0u,4u);
	StepPublish(&step,4u,seed);
	if ( stateless != 0u )
		step.lane.flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS;
	for (attempt=0u; (status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING) && attempt<2000u; attempt++)
	{
		status = StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE);
		if ( status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING )
			SleepMs(1u);
	}
	assert(status == SPARK_STATUS_OK);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT) == SPARK_STATUS_OK);
	assert(StepClaim(&step) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingRecurrentCapture(&BINDING,&step.slot,1u,(SparkDeviceQueue *)(uintptr_t)0x51u) == SPARK_STATUS_OK);
	assert(RECURRENT.to_buffer == captured + (stateless != 0u ? 0u : 1u));
	assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
	ReleaseSequence(sequence,0u);
}

static SparkStatus ResumeCheckpoint(uint64_t sequence,uint8_t seed)
{
	TestStep step;
	SparkStatus status;
	uint32_t attempt;
	StepInit(&step,sequence,1u,4u,5u);
	StepPrefix(&step,4u,seed);
	status = StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE);
	for (attempt=0u; (status == SPARK_STATUS_PENDING || status == SPARK_STATUS_BUSY) && attempt<1000u; attempt++)
	{
		SleepMs(2u);
		status = StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE);
	}
	if ( status == SPARK_STATUS_OK )
		assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) == SPARK_STATUS_OK);
	return(status);
}

static void TestRecurrentCheckpoints(void)
{
	SparkStageKvConfiguration configuration;
	const uint32_t slots = 2u * TEST_LANES + 2u;
	uint32_t index,saved,unsaved,ineligible;
	uint64_t restores;
	TestStderrCapture capture;
	char *output;
	MakeDirectories();
	ConfigureRecurrent(&configuration);
	configuration.recurrent.memory_bytes = (uint64_t)slots * TEST_RECURRENT_BYTES;
	assert(OpenWith(&configuration) == SPARK_STATUS_OK && BINDING.state_slot_count == slots);
	PublishCheckpoint(1u,0x30u,1u);
	assert(BINDING.page_cache.published_page_count == 1u);
	assert(ResumeCheckpoint(2u,0x30u) != SPARK_STATUS_OK);
	for (index=0u; index<slots; index++)
	{
		PublishCheckpoint(10u + index,(uint8_t)(0x40u + index),0u);
		assert(ResumeCheckpoint(30u + index,(uint8_t)(0x40u + index)) == SPARK_STATUS_OK);
	}
	assert(SparkStageKvBindingSaveAll(&BINDING,NowNs() + 5000000000ull,&saved,&unsaved,&ineligible) == SPARK_STATUS_OK && unsaved == 0u);
	TestStderrCaptureBegin(&capture);
	PublishCheckpoint(10u + slots,(uint8_t)(0x40u + slots),0u);
	output = TestStderrCaptureEnd(&capture);
	assert(output != 0 && strstr(output,"status=2 ") == 0);
	free(output);
	assert(BINDING.page_cache.state_demoted_count == 1u && BINDING.page_cache.state_pressure_demoted_count == 1u && BINDING.state_store.backing_page_count == slots);
	assert(ResumeCheckpoint(4u,(uint8_t)(0x40u + slots)) == SPARK_STATUS_OK);
	restores = BINDING.snapshot.restore_count;
	assert(ResumeCheckpoint(3u,0x40u) == SPARK_STATUS_OK && BINDING.snapshot.restore_count == restores + 1u);
	assert(BINDING.page_cache.state_pressure_demoted_count == 2u && BINDING.state_store.backing_page_count == slots);
	assert(ResumeCheckpoint(5u,0x42u) == SPARK_STATUS_OK && BINDING.snapshot.restore_count == restores + 1u);
	Close();
	printf("A11 recurrent checkpoints: a stateless publish captures nothing and is never a resume point, a full state store demotes the oldest checkpoint without recording an error and keeps the newer ones resumable, and a demoted checkpoint saved with its state restores from the snapshot tier by demoting the next oldest: ok\n");
}

static void PublishRecurrentStep(uint64_t sequence,uint32_t position,uint32_t context,uint8_t identity,uint8_t seed,uint32_t stateless,uint8_t *bytes)
{
	TestStep step;
	TestFinished finished = {0};
	uint32_t page;
	StepInit(&step,sequence,0u,position,context);
	StepPublish(&step,context,identity);
	if ( stateless != 0u )
		step.lane.flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS;
	StepStart(&step);
	page = LanePage(0u,position / TEST_BLOCK);
	FillPage(page,seed);
	PageBytes(page,bytes);
	assert(SparkStageKvBindingRecurrentCapture(&BINDING,&step.slot,1u,(SparkDeviceQueue *)(uintptr_t)0x51u) == SPARK_STATUS_OK);
	assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
}

static uint32_t SnapshotHolds(uint8_t seed,uint32_t tokens,uint32_t file_kind)
{
	SparkModelDriverCacheIdentity identity;
	SparkKvSnapshotKey key;
	Identity(&identity,seed);
	memset(&key,0,sizeof(key));
	memcpy(key.layout_sha256,BINDING.layout_sha256,sizeof(key.layout_sha256));
	memcpy(key.identity_sha256,identity.sha256,sizeof(key.identity_sha256));
	key.token_count = tokens;
	key.file_kind = file_kind;
	return(SparkKvSnapshotContains(&BINDING.snapshot_store,&key));
}

static void TestSnapshotStatelessChain(void)
{
	SparkStageKvConfiguration configuration;
	SparkModelDriverKvStoreCounters counters;
	uint8_t pages[2][TEST_PAGE_BYTES];
	MakeDirectories();
	ConfigureRecurrent(&configuration);
	assert(OpenWith(&configuration) == SPARK_STATUS_OK);
	PublishRecurrentStep(1u,0u,4u,0x70u,0x31u,1u,pages[0]);
	PublishRecurrentStep(1u,4u,8u,0x71u,0x32u,0u,pages[1]);
	ReleaseSequence(1u,0u);
	WaitSavesIdle();
	assert(SparkKvSnapshotFlush(&BINDING.snapshot_store) == SPARK_STATUS_OK);
	SparkStageKvBindingKvStoreCounters(&BINDING,&counters);
	assert(counters.save_failure_count == 0u && counters.store_file_count == 0u && counters.write_bytes == 0u);
	Unload();
	TestKvServerFinish();
	TestKvServerStart(64ull << 20);
	assert(OpenWith(&configuration) == SPARK_STATUS_OK);
	assert(BINDING.kv_pool.reattached == 0u && BINDING.kv_pool_adopted_pages == 0u);
	SparkStageKvBindingKvStoreCounters(&BINDING,&counters);
	assert(counters.store_file_count == 3u);
	assert(SnapshotHolds(0x70u,4u,SPARK_KV_SNAPSHOT_FILE_PAGES) == 1u && SnapshotHolds(0x70u,4u,SPARK_KV_SNAPSHOT_FILE_STATE) == 0u);
	assert(SnapshotHolds(0x71u,8u,SPARK_KV_SNAPSHOT_FILE_PAGES) == 1u && SnapshotHolds(0x71u,8u,SPARK_KV_SNAPSHOT_FILE_STATE) == 1u);
	assert(RestorePrefix(2u,1u,8u,0x71u,pages,2u) == SPARK_STATUS_OK);
	SparkStageKvBindingKvStoreCounters(&BINDING,&counters);
	assert(counters.restore_page_count == 2u && counters.restore_failure_count == 0u);
	Close();
	printf("snapshot of a sparse checkpoint chain: a chain no request has read writes nothing while the engine serves, the engine's close saves its pages and the released sequence's newest state off the anchor stride, a stateless page saves no state, and the chain restores after a restart with a fresh pool: ok\n");
}

static void TestStatelessBoundaryProbeKeepsChain(void)
{
	SparkStageKvConfiguration configuration;
	SparkModelDriverKvStoreCounters counters;
	uint8_t pages[2][TEST_PAGE_BYTES];
	uint64_t restored;
	MakeDirectories();
	ConfigureRecurrent(&configuration);
	assert(OpenWith(&configuration) == SPARK_STATUS_OK);
	PublishRecurrentStep(1u,0u,4u,0x70u,0x31u,1u,pages[0]);
	PublishRecurrentStep(1u,4u,8u,0x71u,0x32u,0u,pages[1]);
	ReleaseSequence(1u,0u);
	WaitSavesIdle();
	assert(SparkKvSnapshotFlush(&BINDING.snapshot_store) == SPARK_STATUS_OK);
	Unload();
	TestKvServerFinish();
	TestKvServerStart(64ull << 20);
	assert(OpenWith(&configuration) == SPARK_STATUS_OK);
	assert(RestorePrefix(2u,1u,4u,0x70u,pages,1u) != SPARK_STATUS_OK);
	SparkStageKvBindingKvStoreCounters(&BINDING,&counters);
	assert(counters.store_file_count == 3u);
	restored = counters.restore_page_count;
	assert(RestorePrefix(3u,1u,8u,0x71u,pages,2u) == SPARK_STATUS_OK);
	SparkStageKvBindingKvStoreCounters(&BINDING,&counters);
	assert(counters.restore_page_count == restored + 2u && counters.store_file_count == 3u);
	Close();
	printf("snapshot probe at a stateless boundary: the restore that cannot resume there removes no file, and the longer chain through that page still restores: ok\n");
}

static void PublishStagedStep(uint64_t sequence,uint32_t position,uint32_t context,uint8_t identity,uint8_t fill)
{
	TestStep step;
	TestFinished finished = {0};
	uint32_t index;
	StepInit(&step,sequence,0u,position,context);
	StepPublish(&step,context,identity);
	step.lane.flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS | SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STAGED;
	StepStart(&step);
	for (index=0u; index<TEST_RECURRENT_BYTES; index++)
		RECURRENT.lanes[0][index] = (uint8_t)(fill + index);
	assert(SparkStageKvBindingRecurrentCapture(&BINDING,&step.slot,1u,(SparkDeviceQueue *)(uintptr_t)0x51u) == SPARK_STATUS_OK);
	assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
}

static SparkStatus ResumeAt(uint64_t sequence,uint32_t tokens,uint8_t identity,uint8_t fill)
{
	TestStep step;
	TestFinished finished = {0};
	SparkStatus status;
	uint32_t attempt,index;
	StepInit(&step,sequence,1u,tokens,tokens + 1u);
	StepPrefix(&step,tokens,identity);
	status = StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE);
	for (attempt=0u; (status == SPARK_STATUS_PENDING || status == SPARK_STATUS_BUSY) && attempt<1000u; attempt++)
	{
		SleepMs(2u);
		status = StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE);
	}
	if ( status != SPARK_STATUS_OK )
		return(status);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT) == SPARK_STATUS_OK);
	assert(StepClaim(&step) == SPARK_STATUS_OK);
	memset(RECURRENT.lanes[1],0,TEST_RECURRENT_BYTES);
	assert(SparkStageKvBindingRecurrentRestore(&BINDING,&step.slot,1u,(SparkDeviceQueue *)(uintptr_t)0x51u) == SPARK_STATUS_OK);
	for (index=0u; index<TEST_RECURRENT_BYTES; index++)
		assert(RECURRENT.lanes[1][index] == (uint8_t)(fill + index));
	assert(StepFinish(&step,SPARK_STATUS_IO_ERROR,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	ReleaseSequence(sequence,1u);
	return(SPARK_STATUS_OK);
}

static void TestStagedReplyCheckpoint(void)
{
	SparkStageKvConfiguration configuration;
	uint8_t page[TEST_PAGE_BYTES];
	MakeDirectories();
	ConfigureRecurrent(&configuration);
	assert(OpenWith(&configuration) == SPARK_STATUS_OK);
	PublishStagedStep(1u,0u,4u,0x71u,0xa0u);
	assert(atomic_load(&BINDING.recurrent_staged_commits) == 0u && BINDING.lane_staged_pages[0] != SPARK_KV_CACHE_NO_BLOCK);
	assert(ResumeAt(2u,4u,0x71u,0xa0u) == SPARK_STATUS_NOT_FOUND);
	ReleaseSequence(1u,0u);
	assert(atomic_load(&BINDING.recurrent_staged_commits) == 1u && atomic_load(&BINDING.recurrent_staged_drops) == 0u);
	assert(BINDING.lane_staged_pages[0] == SPARK_KV_CACHE_NO_BLOCK && BINDING.page_cache.state_promoted_count == 1u);
	assert(ResumeAt(3u,4u,0x71u,0xa0u) == SPARK_STATUS_OK);
	PublishStagedStep(4u,0u,4u,0x80u,0x10u);
	PublishRecurrentStep(4u,4u,8u,0x81u,0x32u,0u,page);
	assert(BINDING.lane_staged_pages[0] == SPARK_KV_CACHE_NO_BLOCK);
	ReleaseSequence(4u,0u);
	assert(atomic_load(&BINDING.recurrent_staged_commits) == 1u);
	assert(ResumeAt(5u,4u,0x80u,0x10u) == SPARK_STATUS_NOT_FOUND);
	Close();
	printf("staged reply checkpoint: a stateless reply page keeps its state staged on the lane, is no resume point while the lane lives, becomes one with exactly that state when the lane is released, and a later stateful publish drops the stage: ok\n");
}

static void TestWeightdOwnsPool(void)
{
	uint64_t generation,committed,lane_bytes;
	Open();
	generation = BINDING.kv_pool.pool_generation;
	committed = SparkWeightdServerKvCommittedBytes(TestKvServer);
	lane_bytes = (uint64_t)TEST_LANES * BINDING.pages_per_sequence * sizeof(uint32_t);
	assert(generation != 0u && BINDING.kv_pool.reattached == 0u && BINDING.kv_pool.client != 0);
	assert((uint8_t *)BINDING.page_table == (uint8_t *)BINDING.kv_pool.device_base && BINDING.region_base[0] >= (uint8_t *)BINDING.page_table + lane_bytes);
	assert(BINDING.region_base[1] >= BINDING.region_base[0] + (uint64_t)TEST_PHYSICAL * BINDING.region_packed_page_bytes[0]);
	assert(BINDING.region_base[1] + (uint64_t)TEST_PHYSICAL * BINDING.region_packed_page_bytes[1] <= (uint8_t *)BINDING.kv_pool.device_base + BINDING.kv_pool.device_bytes);
	assert(BINDING.kv_pool.mapped_count == BINDING.kv_pool.chunk_capacity && BINDING.kv_pool_minimum_chunks == BINDING.kv_pool.chunk_capacity && BINDING.arena.resident_block_capacity == TEST_PHYSICAL);
	assert(committed >= BINDING.kv_pool.device_bytes && SparkWeightdServerKvPoolCount(TestKvServer) >= 1u);
	Unload();
	assert(OpenWith(&CONFIGURATION) == SPARK_STATUS_OK);
	assert(BINDING.kv_pool.reattached == 1u && BINDING.kv_pool.pool_generation == generation);
	Unload();
	CONFIGURATION.weightd_socket_path = 0;
	assert(OpenWith(&CONFIGURATION) == SPARK_STATUS_INVALID_ARGUMENT && BINDING.kv_pool.client == 0);
	Unload();
	CONFIGURATION.weightd_socket_path = "/tmp/spark-kv-weightd-absent.sock";
	assert(OpenWith(&CONFIGURATION) != SPARK_STATUS_OK && BINDING.kv_pool.client == 0);
	Unload();
	CONFIGURATION.weightd_socket_path = TestKvServerSocket;
	RemoveDirectories();
	printf("weightd owns the KV pool: regions and page table carved from it, reattach keeps the generation, no weightd refuses\n");
}

static void TestDevicePoolNeedsNoWeightd(void)
{
	SparkModelDriverKvStoreCounters counters;
	uint64_t lane_bytes;
	Open();
	lane_bytes = (uint64_t)TEST_LANES * BINDING.pages_per_sequence * sizeof(uint32_t);
	assert(BINDING.pool.space == SPARK_DEVICE_SPACE_DEVICE_PRIVATE && BINDING.kv_pool.client == 0 && BINDING.kv_pool.chunk_capacity == 0u && BINDING.kv_shared.client == 0);
	assert(BINDING.pool_started == 0u && BINDING.shared_page_count == 0u && BINDING.arena.resident_block_capacity == TEST_PHYSICAL);
	assert((uint8_t *)BINDING.page_table == (uint8_t *)(uintptr_t)BINDING.pool.device && BINDING.region_base[0] >= (uint8_t *)BINDING.page_table + lane_bytes);
	assert(BINDING.region_base[1] >= BINDING.region_base[0] + (uint64_t)TEST_PHYSICAL * BINDING.region_packed_page_bytes[0]);
	assert(BINDING.region_base[1] + (uint64_t)TEST_PHYSICAL * BINDING.region_packed_page_bytes[1] <= (uint8_t *)(uintptr_t)BINDING.pool.device + BINDING.pool.bytes);
	SparkStageKvBindingKvStoreCounters(&BINDING,&counters);
	assert(counters.pool_device_bytes == BINDING.pool.bytes && counters.pool_reattached == 0u && counters.pool_generation == 0u && counters.pool_adopted_pages == 0u);
	Unload();
	CONFIGURATION.pool_source = 0u;
	ExpectRefused(&CONFIGURATION,SPARK_STATUS_INVALID_ARGUMENT);
	CONFIGURATION.pool_source = SPARK_STAGE_KV_POOL_SOURCE_DEVICE;
	CONFIGURATION.weightd_socket_path = TestKvServerSocket;
	ExpectRefused(&CONFIGURATION,SPARK_STATUS_INVALID_ARGUMENT);
	CONFIGURATION.weightd_socket_path = 0;
	RemoveDirectories();
	printf("device pool needs no weightd: one device-private buffer carries the page table and every region at full capacity, with no pool thread, no shared window and no reattach; an unnamed pool source refuses\n");
}

static void TestHighConcurrencyLanes(uint32_t lanes)
{
	SparkStageKvConfiguration high;
	SparkModelDriverCacheLane cache_lanes[64];
	SparkModelDriverAdmissionRequest request;
	SparkModelDriverAdmissionDecision decision;
	SparkModelDriverFrame frame;
	SparkStageKvBindingCompletion completion;
	TestFinished finished;
	uint32_t slots[64];
	uint64_t sequences[64],positions[64],next[64];
	uint8_t bound[64];
	uint32_t index;
	assert(lanes <= 64u);
	MakeDirectories();
	Configure(&high);
	high.resident_sequence_capacity = lanes;
	high.logical_page_count = lanes * (TEST_POSITIONS / TEST_BLOCK);
	high.physical_page_count = lanes * (TEST_POSITIONS / TEST_BLOCK);
	high.max_input_row_count = lanes > TEST_POSITIONS ? lanes : TEST_POSITIONS;
	high.backing_maximum_bytes = (uint64_t)(high.logical_page_count - TEST_POSITIONS / TEST_BLOCK + 2u) * TEST_PAGE_BYTES;
	assert(OpenWith(&high) == SPARK_STATUS_OK);
	assert(BINDING.resident_sequence_capacity == lanes);
	memset(cache_lanes,0,sizeof(cache_lanes));
	for (index=0u; index<lanes; index++)
	{
		slots[index] = index;
		sequences[index] = 1000u + index;
		positions[index] = 0u;
		next[index] = 1u;
		bound[index] = 1u;
		cache_lanes[index].sequence_id = sequences[index];
		cache_lanes[index].request_generation = 1u;
		cache_lanes[index].step_generation = 1u;
		cache_lanes[index].resident_sequence_slot = index;
		cache_lanes[index].sequence_position = 0u;
		cache_lanes[index].context_token_count = 1u;
	}
	memset(&request,0,sizeof(request));
	request.descriptor_bytes = sizeof(request);
	request.program_id = 1u;
	request.request_id = request.submission_id = request.transaction_id = NEXT_ID++;
	request.control_generation = request.request_generation = request.step_generation = 1u;
	request.active_slot_count = lanes;
	request.new_token_count = lanes;
	request.cache_lane_count = lanes;
	request.cache_lanes = cache_lanes;
	request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE;
	assert(SparkStageKvBindingAdmit(&BINDING,&request,&decision) == SPARK_STATUS_OK);
	request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT;
	assert(SparkStageKvBindingAdmit(&BINDING,&request,&decision) == SPARK_STATUS_OK);
	memset(&frame,0,sizeof(frame));
	frame.program_id = request.program_id;
	frame.request_id = request.request_id;
	frame.active_slot_count = lanes;
	frame.new_token_count = lanes;
	frame.cache_lane_count = lanes;
	frame.cache_lanes = cache_lanes;
	frame.driver_dispatch_slot = decision.driver_dispatch_slot;
	frame.driver_dispatch_generation = request.control_generation;
	frame.driver_dispatch_cookie0 = request.transaction_id;
	frame.driver_dispatch_cookie1 = request.submission_id;
	frame.flags = SPARK_MODEL_DRIVER_FRAME_FLAG_DRIVER_DISPATCH_SLOT_VALID;
	assert(SparkStageKvBindingClaim(&BINDING,&frame,lanes,slots,sequences,positions,next) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingUploadPageTables(&BINDING,slots,lanes,BINDING.copy_queue) == SPARK_STATUS_OK);
	memset(&finished,0,sizeof(finished));
	memset(&completion,0,sizeof(completion));
	completion.lane_count = lanes;
	completion.status = SPARK_STATUS_OK;
	completion.resident_slots = slots;
	completion.bound = bound;
	completion.sequence_ids = sequences;
	completion.next_positions = next;
	completion.finished_function = Finished;
	completion.finished_context = &finished;
	assert(SparkStageKvBindingFinishAsync(&BINDING,frame.driver_dispatch_slot,&completion) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,5000000000ull) == SPARK_STATUS_OK);
	assert(atomic_load(&finished.count) == 1u && finished.status == SPARK_STATUS_OK);
	assert(SparkStageKvBindingResidentCount(&BINDING) == lanes);
	Close();
	if ( lanes == SPARK_STAGE_KV_RESTORE_SLOTS )
	{
		MakeDirectories();
		high.resident_sequence_capacity = SPARK_STAGE_KV_RESTORE_SLOTS + 1u;
		high.logical_page_count = high.resident_sequence_capacity * (TEST_POSITIONS / TEST_BLOCK);
		high.physical_page_count = high.logical_page_count;
		ExpectRefused(&high,SPARK_STATUS_CAPACITY_EXCEEDED);
		RemoveDirectories();
	}
	printf("high concurrency kv binding: %u concurrent resident lanes admit, claim, upload, finish and quiesce cleanly\n",lanes);
}

static SparkStatus TestLazyRecurrentCopy(void *context,uint32_t direction,uint32_t slot,void *buffer,uint64_t bytes,SparkDeviceQueue *queue)
{
	uint8_t *store = (uint8_t *)context;
	assert(store != 0 && slot < SPARK_STAGE_KV_LANE_STATE_WARM_SLOTS + 2u && bytes == TEST_RECURRENT_BYTES && buffer != 0);
	(void)queue;
	if ( direction == SPARK_STAGE_KV_RECURRENT_TO_BUFFER )
		memcpy(buffer,store + (size_t)slot * TEST_RECURRENT_BYTES,TEST_RECURRENT_BYTES);
	else
		memcpy(store + (size_t)slot * TEST_RECURRENT_BYTES,buffer,TEST_RECURRENT_BYTES);
	return(SPARK_STATUS_OK);
}

static void TestRecurrentLaneStateLazyAndTrim(void)
{
	SparkStageKvConfiguration configuration;
	uint8_t lanes_data[(SPARK_STAGE_KV_LANE_STATE_WARM_SLOTS + 2u) * TEST_RECURRENT_BYTES];
	const uint32_t lanes = SPARK_STAGE_KV_LANE_STATE_WARM_SLOTS + 2u;
	uint32_t slot,index;
	TestStep step;
	TestFinished finished;
	SparkDeviceQueue *queue = (SparkDeviceQueue *)(uintptr_t)0x54u;
	MakeDirectories();
	ConfigureRecurrent(&configuration);
	configuration.resident_sequence_capacity = lanes;
	configuration.logical_page_count = lanes * (TEST_POSITIONS / TEST_BLOCK) * 2u;
	configuration.physical_page_count = lanes * (TEST_POSITIONS / TEST_BLOCK);
	configuration.backing_maximum_bytes = (uint64_t)(configuration.logical_page_count + 2u) * TEST_PAGE_BYTES;
	configuration.recurrent.copy = TestLazyRecurrentCopy;
	configuration.recurrent.context = lanes_data;
	configuration.recurrent.memory_bytes = (uint64_t)(2u * lanes + 2u) * TEST_RECURRENT_BYTES;
	memset(lanes_data,0,sizeof(lanes_data));
	assert(OpenWith(&configuration) == SPARK_STATUS_OK);
	assert(BINDING.lane_state_allocated_count == 0u);
	for (slot=0u; slot<lanes; slot++)
	{
		memset(&finished,0,sizeof(finished));
		StepInit(&step,100u + slot,slot,0u,4u);
		StepPublish(&step,4u,(uint8_t)(0x20u + slot));
		StepStart(&step);
		for (index=0u; index<TEST_RECURRENT_BYTES; index++)
			lanes_data[slot * TEST_RECURRENT_BYTES + index] = (uint8_t)(0x40u + slot + index);
		assert(SparkStageKvBindingRecurrentCapture(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK);
		assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
		assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
		assert(BINDING.lane_state_allocated_count == slot + 1u);
	}
	for (slot=0u; slot<lanes; slot++)
		ReleaseSequence(100u + slot,slot);
	assert(BINDING.lane_state_allocated_count == SPARK_STAGE_KV_LANE_STATE_WARM_SLOTS);
	{
		SparkStatus reset;
		uint32_t attempt = 0u;
		while ( (reset = SparkStageKvBindingReset(&BINDING,2u)) == SPARK_STATUS_BUSY && attempt++ < 1000u )
			SleepMs(1u);
		assert(reset == SPARK_STATUS_OK);
	}
	assert(BINDING.lane_state_allocated_count == 0u);
	memset(&finished,0,sizeof(finished));
	StepInit(&step,200u,0u,4u,5u);
	StepPrefix(&step,4u,0x20u);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK);
	assert(BINDING.lane_state_allocated_count == 1u);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT) == SPARK_STATUS_OK && StepClaim(&step) == SPARK_STATUS_OK);
	memset(lanes_data,0,TEST_RECURRENT_BYTES);
	assert(SparkStageKvBindingRecurrentRestore(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK);
	for (index=0u; index<TEST_RECURRENT_BYTES; index++)
		assert(lanes_data[index] == (uint8_t)(0x40u + index));
	assert(StepFinish(&step,SPARK_STATUS_IO_ERROR,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	Close();
	printf("A11 lazy lane_state: 0 slots at init, allocated per-slot on demand, trimmed to warm watermark on release, trimmed to 0 on reset, and restores cleanly after trim: ok\n");
}

static SparkStatus TestLargeRecurrentCopy(void *context,uint32_t direction,uint32_t slot,void *buffer,uint64_t bytes,SparkDeviceQueue *queue)
{
	uint8_t *store = (uint8_t *)context;
	(void)queue;
	if ( direction == SPARK_STAGE_KV_RECURRENT_TO_BUFFER )
		memcpy(buffer,store + (size_t)slot * (size_t)bytes,(size_t)bytes);
	else
		memcpy(store + (size_t)slot * (size_t)bytes,buffer,(size_t)bytes);
	return(SPARK_STATUS_OK);
}

static void TestRecurrentStagedBounceAndStateTrim(void)
{
	SparkStageKvConfiguration configuration;
	const uint64_t lane_bytes = 1024u * 1024u;
	const uint32_t lanes = SPARK_STAGE_KV_STATE_STORE_WARM_SLOTS + 2u;
	uint8_t *lanes_data;
	uint32_t slot,slots[SPARK_STAGE_KV_STATE_STORE_WARM_SLOTS + 2u];
	TestStep steps[SPARK_STAGE_KV_STATE_STORE_WARM_SLOTS + 2u],restore;
	TestFinished finished;
	SparkDeviceQueue *queue = 0;
	lanes_data = (uint8_t *)calloc((size_t)lanes,(size_t)lane_bytes);
	assert(lanes_data != 0);
	assert(SparkDeviceQueueCreate(&queue,"kvtest staged") == SPARK_STATUS_OK);
	MakeDirectories();
	ConfigureRecurrent(&configuration);
	configuration.resident_sequence_capacity = lanes;
	configuration.logical_page_count = lanes * (TEST_POSITIONS / TEST_BLOCK) * 2u;
	configuration.physical_page_count = lanes * (TEST_POSITIONS / TEST_BLOCK);
	configuration.backing_maximum_bytes = (uint64_t)(configuration.logical_page_count + 2u) * TEST_PAGE_BYTES;
	configuration.recurrent.lane_bytes = lane_bytes;
	configuration.recurrent.copy = TestLargeRecurrentCopy;
	configuration.recurrent.context = lanes_data;
	configuration.recurrent.memory_bytes = (uint64_t)(2u * lanes + 2u) * lane_bytes;
	assert(OpenWith(&configuration) == SPARK_STATUS_OK);
	assert(BINDING.staged_map != 0 && BINDING.lane_state_allocated_count == 0u);
	for (slot=0u; slot<lanes; slot++)
	{
		slots[slot] = slot;
		memset(lanes_data + (size_t)slot * (size_t)lane_bytes,(int)(0x30u + slot),(size_t)lane_bytes);
		StepInit(&steps[slot],300u + slot,slot,0u,4u);
		StepPublish(&steps[slot],4u,(uint8_t)(0x50u + slot));
		steps[slot].lane.flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS | SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STAGED;
		StepStart(&steps[slot]);
	}
	assert(SparkStageKvBindingRecurrentCapture(&BINDING,slots,lanes,queue) == SPARK_STATUS_OK);
	assert(BINDING.lane_state_allocated_count == 0u && BINDING.staged_bounce[0].host != 0);
	for (slot=0u; slot<lanes; slot++)
	{
		assert(BINDING.lane_staged_in_map[slot] == 1u);
		memset(&finished,0,sizeof(finished));
		assert(StepFinish(&steps[slot],SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
		assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
	}
	for (slot=0u; slot<lanes; slot++)
		ReleaseSequence(300u + slot,slot);
	assert(atomic_load(&BINDING.recurrent_staged_commits) == lanes);
	assert(BINDING.staged_bounce[0].host == 0 && BINDING.staged_bounce[1].host == 0);
	assert(BINDING.state_store.backing_page_count <= SPARK_STAGE_KV_STATE_STORE_WARM_SLOTS);
	for (slot=0u; slot<lanes; slot++)
		assert(BINDING.lane_staged_in_map[slot] == 0u);
	memset(&finished,0,sizeof(finished));
	StepInit(&restore,400u,0u,4u,5u);
	StepPrefix(&restore,4u,(uint8_t)(0x50u + lanes - 1u));
	assert(StepAdmit(&restore,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK);
	assert(StepAdmit(&restore,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT) == SPARK_STATUS_OK && StepClaim(&restore) == SPARK_STATUS_OK);
	memset(lanes_data,0,(size_t)lane_bytes);
	assert(SparkStageKvBindingRecurrentRestore(&BINDING,&restore.slot,1u,queue) == SPARK_STATUS_OK);
	assert(lanes_data[0] == (uint8_t)(0x30u + lanes - 1u) && lanes_data[lane_bytes - 1u] == (uint8_t)(0x30u + lanes - 1u));
	assert(StepFinish(&restore,SPARK_STATUS_IO_ERROR,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	ReleaseSequence(400u,0u);
	Close();
	SparkDeviceQueueDestroy(queue);
	free(lanes_data);
	printf("staged bounce and state store trim: large staged captures bounce without per-slot pinned allocs, commit cleanly, trim state store to warm slots, and restore exact bytes: ok\n");
}

static void TestRecurrentWarmBatchReuseAndFastMiss(void)
{
	SparkStageKvConfiguration configuration;
	const uint64_t lane_bytes = 1024u * 1024u;
	const uint32_t lanes = 8u;
	uint8_t *lanes_data;
	uint32_t slot,slots[8];
	TestStep step,miss;
	TestFinished finished;
	SparkStageKvRecurrentCounters counters;
	SparkModelDriverCacheLane shared_lanes[2];
	SparkDeviceQueue *queue = 0;
	lanes_data = (uint8_t *)calloc((size_t)lanes,(size_t)lane_bytes);
	assert(lanes_data != 0);
	assert(SparkDeviceQueueCreate(&queue,"kvtest warm batch") == SPARK_STATUS_OK);
	MakeDirectories();
	ConfigureRecurrent(&configuration);
	configuration.resident_sequence_capacity = lanes;
	configuration.logical_page_count = lanes * (TEST_POSITIONS / TEST_BLOCK) * 4u;
	configuration.physical_page_count = lanes * (TEST_POSITIONS / TEST_BLOCK) * 2u;
	configuration.backing_maximum_bytes = (uint64_t)(configuration.logical_page_count + 2u) * TEST_PAGE_BYTES;
	configuration.recurrent.lane_bytes = lane_bytes;
	configuration.recurrent.copy = TestLargeRecurrentCopy;
	configuration.recurrent.context = lanes_data;
	configuration.recurrent.memory_bytes = (uint64_t)(SPARK_STAGE_KV_STATE_STORE_WARM_SLOTS + 4u) * lane_bytes;
	assert(OpenWith(&configuration) == SPARK_STATUS_OK);
	for (slot=0u; slot<lanes; slot++)
	{
		memset(&finished,0,sizeof(finished));
		memset(lanes_data + (size_t)slot * (size_t)lane_bytes,(int)(0x10u + slot),(size_t)lane_bytes);
		StepInit(&step,500u + slot,slot,0u,4u);
		StepPublish(&step,4u,(uint8_t)(0x70u + slot));
		StepStart(&step);
		assert(SparkStageKvBindingRecurrentCapture(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK);
		assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
		assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
		memset(&finished,0,sizeof(finished));
		memset(lanes_data + (size_t)slot * (size_t)lane_bytes,(int)(0x90u + slot),(size_t)lane_bytes);
		StepInit(&step,500u + slot,slot,4u,8u);
		StepPublish(&step,8u,(uint8_t)(0x80u + slot));
		step.lane.flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS | SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STAGED;
		StepStart(&step);
		assert(SparkStageKvBindingRecurrentCapture(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK);
		assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
		assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
	}
	for (slot=0u; slot<lanes; slot++)
		ReleaseSequence(500u + slot,slot);
	assert(BINDING.state_store.backing_page_count == 2u * lanes);
	assert(BINDING.lane_state_allocated_count == SPARK_STAGE_KV_LANE_STATE_WARM_SLOTS);
	SparkStageKvBindingTakeRecurrentCounters(&BINDING,&counters);
	for (slot=0u; slot<lanes; slot++)
	{
		uint32_t target_slot = (slot + 3u) % lanes;
		memset(&finished,0,sizeof(finished));
		StepInit(&step,600u + slot,target_slot,4u,5u);
		StepPrefix(&step,4u,(uint8_t)(0x70u + slot));
		assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK);
		assert(BINDING.restore_pending_answers == 0u);
		assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT) == SPARK_STATUS_OK && StepClaim(&step) == SPARK_STATUS_OK);
		memset(lanes_data + (size_t)target_slot * (size_t)lane_bytes,0,(size_t)lane_bytes);
		assert(SparkStageKvBindingRecurrentRestore(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK);
		assert(lanes_data[(size_t)target_slot * (size_t)lane_bytes] == (uint8_t)(0x10u + slot));
		assert(StepFinish(&step,SPARK_STATUS_IO_ERROR,&finished) == SPARK_STATUS_OK);
		assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
		ReleaseSequence(600u + slot,target_slot);
	}
	SparkStageKvBindingTakeRecurrentCounters(&BINDING,&counters);
	assert(counters.restores == lanes);
	memset(&finished,0,sizeof(finished));
	StepInit(&step,700u,0u,4u,5u);
	StepPrefix(&step,4u,0x70u);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) == SPARK_STATUS_OK);
	SparkStageKvBindingTakeRecurrentCounters(&BINDING,&counters);
	StepInit(&step,701u,1u,4u,5u);
	StepPrefix(&step,4u,0x70u);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK);
	SparkStageKvBindingTakeRecurrentCounters(&BINDING,&counters);
	assert(counters.restores == 1u && counters.restore_skips == 1u);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) == SPARK_STATUS_OK);
	StepInit(&step,702u,0u,4u,5u);
	StepPrefix(&step,4u,0x71u);
	StepInit(&miss,703u,2u,4u,5u);
	StepPrefix(&miss,4u,0x71u);
	shared_lanes[0] = step.lane;
	shared_lanes[1] = miss.lane;
	step.request.cache_lanes = shared_lanes;
	step.request.cache_lane_count = step.request.active_slot_count = step.request.new_token_count = 2u;
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT) == SPARK_STATUS_OK);
	slots[0] = 0u;
	slots[1] = 2u;
	memset(lanes_data,0,(size_t)lanes * (size_t)lane_bytes);
	assert(SparkStageKvBindingRecurrentRestore(&BINDING,slots,2u,queue) == SPARK_STATUS_OK);
	assert(lanes_data[0] == 0x11u && lanes_data[2u * (size_t)lane_bytes] == 0x11u);
	assert(StepAdmit(&step,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) == SPARK_STATUS_OK);
	StepInit(&miss,704u,0u,4u,5u);
	StepPrefix(&miss,4u,0xeeu);
	assert(StepAdmit(&miss,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_NOT_FOUND);
	assert(BINDING.restore_pending_answers == 0u && BINDING.restore_jobs == 0u);
	Close();
	SparkDeviceQueueDestroy(queue);
	free(lanes_data);
	printf("warm B8 batch reuse and fast miss: all 8 prompt checkpoints survive staged release, cross-slot restore skips state_store read, shared batch dedups reads, and unsaved miss returns NOT_FOUND without PENDING: ok\n");
}

static void TestMidBlockCowMultiPageRestore(void)
{
	TestStep a,reader,fill1,fill2,resume;
	TestFinished finished = {0};
	uint8_t expected[TEST_PAGE_BYTES],got[TEST_PAGE_BYTES];
	uint32_t source,attempt;
	SparkStatus status;
	Open();
	StepInit(&a,801u,0u,0u,3u);
	StepPublish(&a,3u,0x91u);
	StepStart(&a);
	source = LanePage(0u,0u);
	FillPage(source,0x6au);
	PageBytes(source,expected);
	assert(StepFinish(&a,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	StepInit(&reader,805u,1u,3u,4u);
	StepPrefix(&reader,3u,0x91u);
	assert(StepAdmit(&reader,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK);
	assert(StepAdmit(&reader,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) == SPARK_STATUS_OK);
	ReleaseSequence(801u,0u);
	WaitSavesIdle();
	StepInit(&fill1,802u,0u,0u,8u);
	StepRun(&fill1);
	StepInit(&fill2,803u,1u,0u,8u);
	while ( (status = StepAdmit(&fill2,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE)) == SPARK_STATUS_BUSY )
		(void)SparkKvPageStoreWaitForTransfers(&BINDING.page_store);
	assert(status == SPARK_STATUS_OK);
	assert(StepAdmit(&fill2,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT) == SPARK_STATUS_OK && StepClaim(&fill2) == SPARK_STATUS_OK);
	memset(&finished,0,sizeof(finished));
	assert(StepFinish(&fill2,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	assert(SparkKvPageStoreWaitForTransfers(&BINDING.page_store) == SPARK_STATUS_OK);
	ReleaseSequence(802u,0u);
	ReleaseSequence(803u,1u);
	assert((BINDING.blocks[source].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u);
	StepInit(&resume,804u,0u,3u,6u);
	StepPrefix(&resume,3u,0x91u);
	status = SPARK_STATUS_PENDING;
	for (attempt=0u; attempt<1000u && (status == SPARK_STATUS_PENDING || status == SPARK_STATUS_BUSY); attempt++)
	{
		status = StepAdmit(&resume,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE);
		if ( status == SPARK_STATUS_BUSY )
			(void)SparkKvPageStoreWaitForTransfers(&BINDING.page_store);
		else if ( status == SPARK_STATUS_PENDING )
			SleepMs(1u);
	}
	assert(status == SPARK_STATUS_OK);
	assert(StepAdmit(&resume,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT) == SPARK_STATUS_OK && StepClaim(&resume) == SPARK_STATUS_OK);
	assert(LanePage(0u,0u) != source);
	assert(LanePage(0u,1u) != LanePage(0u,0u));
	PageBytes(LanePage(0u,0u),got);
	assert(memcmp(got,expected,sizeof(got)) == 0);
	memset(&finished,0,sizeof(finished));
	assert(StepFinish(&resume,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	ReleaseSequence(804u,0u);
	Close();
	printf("mid-block CoW multi-page restore: evicted sub-block prefix spanning two mutable pages restores cleanly without false CoW validation failure: ok\n");
}

static void TestRecurrentRestoreSurvivesAbortAndActiveTrim(void)
{
	SparkStageKvConfiguration configuration;
	const uint64_t lane_bytes = 1024u * 1024u;
	const uint32_t warm = SPARK_STAGE_KV_STATE_STORE_WARM_SLOTS;
	const uint32_t lanes = warm + 2u;
	uint8_t *lanes_data;
	uint32_t slot,attempt;
	uint64_t jobs;
	TestStep step,reader,probe,other;
	TestFinished finished;
	SparkStatus status;
	SparkDeviceQueue *queue = 0;
	lanes_data = (uint8_t *)calloc((size_t)lanes,(size_t)lane_bytes);
	assert(lanes_data != 0);
	assert(SparkDeviceQueueCreate(&queue,"kvtest abort restore") == SPARK_STATUS_OK);
	MakeDirectories();
	ConfigureRecurrent(&configuration);
	configuration.resident_sequence_capacity = lanes;
	configuration.logical_page_count = lanes * (TEST_POSITIONS / TEST_BLOCK) * 4u;
	configuration.physical_page_count = lanes * (TEST_POSITIONS / TEST_BLOCK) * 2u;
	configuration.backing_maximum_bytes = (uint64_t)(configuration.logical_page_count + 2u) * TEST_PAGE_BYTES;
	configuration.recurrent.lane_bytes = lane_bytes;
	configuration.recurrent.copy = TestLargeRecurrentCopy;
	configuration.recurrent.context = lanes_data;
	configuration.recurrent.memory_bytes = (uint64_t)(2u * lanes + 2u) * lane_bytes;
	assert(OpenWith(&configuration) == SPARK_STATUS_OK);
	memset(&finished,0,sizeof(finished));
	memset(lanes_data,0x5au,(size_t)lane_bytes);
	StepInit(&step,900u,0u,0u,4u);
	StepPublish(&step,4u,0xa1u);
	StepStart(&step);
	assert(SparkStageKvBindingRecurrentCapture(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK);
	assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
	ReleaseSequence(900u,0u);
	StepInit(&reader,901u,1u,4u,5u);
	StepPrefix(&reader,4u,0xa1u);
	assert(StepAdmit(&reader,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK);
	assert(StepAdmit(&reader,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) == SPARK_STATUS_OK);
	WaitSavesIdle();
	for (slot=0u; slot<warm; slot++)
	{
		memset(&finished,0,sizeof(finished));
		memset(lanes_data + (size_t)slot * (size_t)lane_bytes,(int)(0x20u + slot),(size_t)lane_bytes);
		StepInit(&step,910u + slot,slot,0u,4u);
		StepPublish(&step,4u,(uint8_t)(0xb0u + slot));
		StepStart(&step);
		assert(SparkStageKvBindingRecurrentCapture(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK);
		assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
		assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
		ReleaseSequence(910u + slot,slot);
	}
	StepInit(&probe,950u,0u,4u,5u);
	StepPrefix(&probe,4u,0xa1u);
	assert(SparkKvPageCachePrefixReady(&BINDING.page_cache,&probe.lane.prefix_identity,4u) == 0u);
	status = SPARK_STATUS_PENDING;
	for (attempt=0u; attempt<1000u && status == SPARK_STATUS_PENDING; attempt++)
	{
		status = StepAdmit(&probe,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE);
		if ( status == SPARK_STATUS_PENDING )
			SleepMs(1u);
	}
	assert(status == SPARK_STATUS_OK);
	jobs = BINDING.restore_jobs;
	assert(StepAdmit(&probe,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) == SPARK_STATUS_OK);
	assert(SparkKvPageCachePrefixReady(&BINDING.page_cache,&probe.lane.prefix_identity,4u) == 1u);
	assert(StepAdmit(&probe,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK);
	assert(BINDING.restore_jobs == jobs);
	assert(StepAdmit(&probe,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) == SPARK_STATUS_OK);
	StepInit(&other,960u,1u,4u,5u);
	StepPrefix(&other,4u,0xc2u);
	SetRestoreSlot(0u,&other.lane,SPARK_STAGE_KV_RESTORE_RUNNING);
	memset(&finished,0,sizeof(finished));
	StepInit(&step,961u,2u,0u,4u);
	StepPublish(&step,4u,0xc3u);
	StepStart(&step);
	assert(SparkStageKvBindingRecurrentCapture(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK);
	assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
	ReleaseSequence(961u,2u);
	assert(SparkKvPageCachePrefixReady(&BINDING.page_cache,&probe.lane.prefix_identity,4u) == 1u);
	SetRestoreSlot(0u,&other.lane,SPARK_STAGE_KV_RESTORE_FREE);
	Close();
	SparkDeviceQueueDestroy(queue);
	free(lanes_data);
	printf("recurrent restore survives abort and active trim: CACHE_ABORT and active restore slots never demote just-restored states into a status=18 livelock: ok\n");
}

static void RemoveSnapshotFile(uint8_t seed,uint32_t tokens,uint32_t file_kind)
{
	SparkModelDriverCacheIdentity identity;
	SparkKvSnapshotKey key;
	Identity(&identity,seed);
	memset(&key,0,sizeof(key));
	memcpy(key.layout_sha256,BINDING.layout_sha256,sizeof(key.layout_sha256));
	memcpy(key.identity_sha256,identity.sha256,sizeof(key.identity_sha256));
	key.token_count = tokens;
	key.file_kind = file_kind;
	assert(SparkKvSnapshotRemove(&BINDING.snapshot_store,&key) == SPARK_STATUS_OK);
}

static void TestRecurrentHighConcurrencyKeepAndStateOnlyRestore(void)
{
	SparkStageKvConfiguration configuration;
	const uint64_t lane_bytes = 1024u * 1024u;
	const uint32_t burst = 20u,lanes = burst + 1u;
	uint8_t *lanes_data;
	uint32_t slot,attempt,saved = 0u,unsaved = 0u,ineligible = 0u;
	uint64_t jobs,imported;
	TestStep step,reader,probe,staged;
	TestFinished finished;
	SparkStatus status;
	SparkDeviceQueue *queue = 0;
	lanes_data = (uint8_t *)calloc((size_t)lanes,(size_t)lane_bytes);
	assert(lanes_data != 0);
	assert(SparkDeviceQueueCreate(&queue,"kvtest burst state restore") == SPARK_STATUS_OK);
	MakeDirectories();
	ConfigureRecurrent(&configuration);
	configuration.resident_sequence_capacity = lanes;
	configuration.logical_page_count = lanes * (TEST_POSITIONS / TEST_BLOCK) * 4u;
	configuration.physical_page_count = lanes * (TEST_POSITIONS / TEST_BLOCK) * 2u;
	configuration.backing_maximum_bytes = (uint64_t)(configuration.logical_page_count + 2u) * TEST_PAGE_BYTES;
	configuration.recurrent.lane_bytes = lane_bytes;
	configuration.recurrent.copy = TestLargeRecurrentCopy;
	configuration.recurrent.context = lanes_data;
	configuration.recurrent.memory_bytes = (uint64_t)(2u * lanes + 2u) * lane_bytes;
	assert(OpenWith(&configuration) == SPARK_STATUS_OK);
	memset(&finished,0,sizeof(finished));
	StepInit(&step,1100u,0u,0u,4u);
	StepPublish(&step,4u,0xd0u);
	step.lane.flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS;
	StepStart(&step);
	assert(SparkStageKvBindingRecurrentCapture(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK);
	assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
	memset(&finished,0,sizeof(finished));
	memset(lanes_data,0x62u,(size_t)lane_bytes);
	StepInit(&step,1100u,0u,4u,6u);
	StepPublish(&step,6u,0xd1u);
	StepStart(&step);
	assert(SparkStageKvBindingRecurrentCapture(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK);
	assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
	ReleaseSequence(1100u,0u);
	StepInit(&reader,1101u,1u,6u,7u);
	StepPrefix(&reader,6u,0xd1u);
	assert(StepAdmit(&reader,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK);
	assert(StepAdmit(&reader,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingSaveAll(&BINDING,NowNs() + 5000000000ull,&saved,&unsaved,&ineligible) == SPARK_STATUS_OK && unsaved == 0u);
	assert(SnapshotHolds(0xd0u,4u,SPARK_KV_SNAPSHOT_FILE_PAGES) == 1u && SnapshotHolds(0xd1u,6u,SPARK_KV_SNAPSHOT_FILE_PAGES) == 1u &&
		SnapshotHolds(0xd1u,6u,SPARK_KV_SNAPSHOT_FILE_STATE) == 1u);
	assert(SparkKvPageCacheDemoteState(&BINDING.page_cache,0,0u) == SPARK_STATUS_OK && BINDING.state_store.backing_page_count == 0u);
	for (attempt=0u; (status = SparkStageKvBindingReset(&BINDING,2u)) == SPARK_STATUS_BUSY && attempt<1000u; attempt++)
		SleepMs(1u);
	assert(status == SPARK_STATUS_OK && BINDING.lane_state_allocated_count == 0u);
	RemoveSnapshotFile(0xd0u,4u,SPARK_KV_SNAPSHOT_FILE_PAGES);
	RemoveSnapshotFile(0xd1u,6u,SPARK_KV_SNAPSHOT_FILE_PAGES);
	assert(SnapshotHolds(0xd0u,4u,SPARK_KV_SNAPSHOT_FILE_PAGES) == 0u && SnapshotHolds(0xd1u,6u,SPARK_KV_SNAPSHOT_FILE_PAGES) == 0u);
	StepInit(&probe,1102u,1u,6u,7u);
	StepPrefix(&probe,6u,0xd1u);
	assert(SparkKvPageCachePrefixReady(&BINDING.page_cache,&probe.lane.prefix_identity,6u) == 0u);
	jobs = BINDING.restore_jobs;
	imported = BINDING.restore_imported_pages;
	status = SPARK_STATUS_PENDING;
	for (attempt=0u; attempt<1000u && status == SPARK_STATUS_PENDING; attempt++)
	{
		status = StepAdmit(&probe,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE);
		if ( status == SPARK_STATUS_PENDING )
			SleepMs(1u);
	}
	assert(status == SPARK_STATUS_OK && BINDING.restore_jobs == jobs + 1u && BINDING.restore_imported_pages == imported);
	assert(SparkKvPageCachePrefixReady(&BINDING.page_cache,&probe.lane.prefix_identity,6u) == 1u);
	assert(StepAdmit(&probe,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT) == SPARK_STATUS_OK && StepClaim(&probe) == SPARK_STATUS_OK);
	memset(lanes_data + (size_t)lane_bytes,0,(size_t)lane_bytes);
	assert(SparkStageKvBindingRecurrentRestore(&BINDING,&probe.slot,1u,queue) == SPARK_STATUS_OK);
	assert(lanes_data[lane_bytes] == 0x62u && lanes_data[2u * lane_bytes - 1u] == 0x62u);
	memset(&finished,0,sizeof(finished));
	assert(StepFinish(&probe,SPARK_STATUS_IO_ERROR,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK);
	ReleaseSequence(1102u,1u);
	while ( SparkKvPageCacheEvictUnused(&BINDING.page_cache) == SPARK_STATUS_OK )
		;
	assert(BINDING.state_store.backing_page_count == 0u && SnapshotHolds(0xd1u,6u,SPARK_KV_SNAPSHOT_FILE_STATE) == 1u);
	jobs = BINDING.restore_jobs;
	StepInit(&probe,1103u,1u,6u,7u);
	StepPrefix(&probe,6u,0xd1u);
	assert(StepAdmit(&probe,SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_NOT_FOUND && BINDING.restore_jobs == jobs);
	for (attempt=0u; (status = SparkStageKvBindingReset(&BINDING,3u)) == SPARK_STATUS_BUSY && attempt<1000u; attempt++)
		SleepMs(1u);
	assert(status == SPARK_STATUS_OK && BINDING.lane_state_allocated_count == 0u);
	for (slot=0u; slot<burst; slot++)
	{
		memset(&finished,0,sizeof(finished));
		memset(lanes_data + (size_t)slot * (size_t)lane_bytes,(int)(0x20u + slot),(size_t)lane_bytes);
		StepInit(&step,1200u + slot,slot,0u,4u);
		StepPublish(&step,4u,(uint8_t)(0xe0u + slot));
		StepStart(&step);
		assert(SparkStageKvBindingRecurrentCapture(&BINDING,&step.slot,1u,queue) == SPARK_STATUS_OK);
		assert(StepFinish(&step,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
		assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
	}
	assert(SparkStageKvBindingResidentCount(&BINDING) == burst && BINDING.state_store.backing_page_count >= burst);
	memset(&finished,0,sizeof(finished));
	memset(lanes_data + (size_t)burst * (size_t)lane_bytes,0x77,(size_t)lane_bytes);
	StepInit(&staged,1200u + burst,burst,0u,4u);
	StepPublish(&staged,4u,0xfau);
	staged.lane.flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS | SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STAGED;
	StepStart(&staged);
	assert(BINDING.lane_state_slots[burst].host == 0);
	assert(SparkStageKvBindingRecurrentCapture(&BINDING,&staged.slot,1u,queue) == SPARK_STATUS_OK);
	assert(BINDING.state_store.backing_page_count >= burst);
	assert(StepFinish(&staged,SPARK_STATUS_OK,&finished) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING,1000000000ull) == SPARK_STATUS_OK && finished.status == SPARK_STATUS_OK);
	ReleaseSequence(1200u + burst,burst);
	assert(BINDING.state_store.backing_page_count >= burst);
	for (slot=0u; slot<burst; slot++)
		ReleaseSequence(1200u + slot,slot);
	assert(SparkStageKvBindingResidentCount(&BINDING) == 0u && BINDING.state_store.backing_page_count <= SPARK_STAGE_KV_STATE_STORE_WARM_SLOTS);
	Close();
	SparkDeviceQueueDestroy(queue);
	free(lanes_data);
	printf("high-concurrency keep limit and fast state-only restore: 20 active bound lanes keep every checkpoint across writes and staged bounce then trim to <= 16 on release, state-only restore skips .pages chain, and orphan .state fails fast: ok\n");
}

typedef struct Sd13IdleWaiter {
	atomic_uint ready;
	atomic_uint done;
	int32_t rc;
} Sd13IdleWaiter;

static void *Sd13WaitSaveIdleMain(void *arg)
{
	Sd13IdleWaiter *w = (Sd13IdleWaiter *)arg;
	struct timespec ts;
#if defined(__APPLE__)
	assert(clock_gettime(CLOCK_REALTIME, &ts) == 0);
#else
	assert(clock_gettime(CLOCK_MONOTONIC, &ts) == 0);
#endif
	ts.tv_nsec += 150000000L;
	if ( ts.tv_nsec >= 1000000000L ) {
		ts.tv_sec += 1;
		ts.tv_nsec -= 1000000000L;
	}
	assert(pthread_mutex_lock(&BINDING.mutex) == 0);
	atomic_store(&w->ready, 1u);
	w->rc = (int32_t)pthread_cond_timedwait(&BINDING.save_idle, &BINDING.mutex, &ts);
	assert(pthread_mutex_unlock(&BINDING.mutex) == 0);
	atomic_store(&w->done, 1u);
	return 0;
}

static void TestSd13MonotonicCondAndSaveIdleBroadcast(void)
{
	TestStep a, b, rd, rel_a, rel_b;
	TestFinished fin_a = {0}, fin_b = {0};
	Sd13IdleWaiter waiter = {0};
	pthread_t th;
	Open();
	assert(SparkStageKvBindingHoldSaves(&BINDING, 1u) == SPARK_STATUS_OK);
	StepInit(&a, 1u, 0u, 0u, 3u);
	StepPublish(&a, 3u, 0x71u);
	StepStart(&a);
	FillPage(LanePage(0u, 0u), 0x51u);
	assert(StepFinish(&a, SPARK_STATUS_OK, &fin_a) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING, 1000000000ull) == SPARK_STATUS_OK);
	StepInit(&rd, 3u, 1u, 3u, 4u);
	StepPrefix(&rd, 3u, 0x71u);
	assert(StepAdmit(&rd, SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK);
	assert(StepAdmit(&rd, SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) == SPARK_STATUS_OK);
	StepRelease(&rel_a, 1u, 0u);
	assert(StepAdmit(&rel_a, 0u) == SPARK_STATUS_OK);
	StepInit(&b, 2u, 1u, 0u, 3u);
	StepPublish(&b, 3u, 0x72u);
	StepStart(&b);
	FillPage(LanePage(1u, 0u), 0x52u);
	assert(StepFinish(&b, SPARK_STATUS_OK, &fin_b) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING, 1000000000ull) == SPARK_STATUS_OK);
	StepInit(&rd, 4u, 0u, 3u, 4u);
	StepPrefix(&rd, 3u, 0x72u);
	assert(StepAdmit(&rd, SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) == SPARK_STATUS_OK);
	assert(StepAdmit(&rd, SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) == SPARK_STATUS_OK);
	StepRelease(&rel_b, 2u, 1u);
	assert(StepAdmit(&rel_b, 0u) == SPARK_STATUS_OK);
	assert(SparkKvPageCacheSavePending(&BINDING.page_cache) == 2u);
	HookReset();
	assert(pthread_mutex_lock(&HOOK.mutex) == 0);
	HOOK.save_thread = BINDING.save_thread;
	HOOK.track_threads = 1u;
	HOOK.block_kind_mask = KindBit(cudaMemcpyDeviceToHost);
	assert(pthread_mutex_unlock(&HOOK.mutex) == 0);
	assert(SparkStageKvBindingHoldSaves(&BINDING, 0u) == SPARK_STATUS_OK);
	HookWaitActive();
	assert(SparkStageKvBindingQuiesce(&BINDING, 5000000ull) == SPARK_STATUS_BUSY);
	assert(pthread_mutex_lock(&HOOK.mutex) == 0);
	HOOK.sleep_second_save = 1u;
	assert(pthread_mutex_unlock(&HOOK.mutex) == 0);
	assert(pthread_create(&th, 0, Sd13WaitSaveIdleMain, &waiter) == 0);
	while ( atomic_load(&waiter.ready) == 0u )
		SleepMs(1u);
	assert(pthread_mutex_lock(&BINDING.mutex) == 0);
	assert(pthread_mutex_unlock(&BINDING.mutex) == 0);
	SleepMs(10u);
	assert(atomic_load(&waiter.done) == 0u);
	HookRelease();
	assert(pthread_join(th, 0) == 0);
	assert(waiter.rc == 0);
	assert(SparkStageKvBindingQuiesce(&BINDING, 2000000000ull) == SPARK_STATUS_OK);
	HookReset();
	Close();
	printf("T-SD13 monotonic cond deadlines and save_idle broadcast: ok\n");
}

static void RunScenarios(void)
{
	if ( POOL_SOURCE == SPARK_STAGE_KV_POOL_SOURCE_WEIGHTD )
		TestWeightdOwnsPool();
	else
		TestDevicePoolNeedsNoWeightd();
	TestHighConcurrencyLanes(32u);
	TestHighConcurrencyLanes(64u);
	TestCompletionEntryNeverWaits();
	TestCopyOnWriteIsOneDeviceCopyPerRegionLayer();
	TestCopyOnWriteDuringAPark();
	TestFinishAndReleaseOnlyMark();
	TestVerifyCommitsKept();
	TestTreeContinuity();
	TestParkCopiesAreAsync();
	TestLockSitesMeasured();
	TestQuiesceOrderStop();
	TestCopierContract();
	TestSnapshotRefusals();
	TestSnapshotRestartRestore();
	TestRestoreGateWaitsForEveryLane();
	if ( POOL_SOURCE == SPARK_STAGE_KV_POOL_SOURCE_WEIGHTD )
	{
		TestRestartAdoptsDevicePages();
		TestAdoptedPagesKeepTheirAge();
	}
	TestRestoreHintStartsEarly();
	TestProbeNeverOverstates();
	TestWriteMeterCountsAndAlerts();
	TestParkedPrefixSaves();
	TestSnapshotLayoutSeparation();
	TestSnapshotDestroySavesAll();
	TestRecurrentRoundTrip();
	TestRecurrentResumeOnTheSameLane();
	TestRecurrentStateSurvivesRestart();
	TestPromptCheckpointPersists();
	TestRecurrentRefusals();
	TestRecurrentCheckpoints();
	TestSnapshotStatelessChain();
	TestStatelessBoundaryProbeKeepsChain();
	TestStagedReplyCheckpoint();
	TestRecurrentLaneStateLazyAndTrim();
	TestRecurrentStagedBounceAndStateTrim();
	TestRecurrentWarmBatchReuseAndFastMiss();
	TestMidBlockCowMultiPageRestore();
	TestRecurrentRestoreSurvivesAbortAndActiveTrim();
	TestRecurrentHighConcurrencyKeepAndStateOnlyRestore();
	TestReleaseAfterFailedRun();
	TestSd13MonotonicCondAndSaveIdleBroadcast();
}

int main(void)
{
	setvbuf(stdout,0,_IONBF,0);
	assert(SparkDeviceInitialize(0) == SPARK_STATUS_OK);
	(void)snprintf(LEDGER_PATH,sizeof(LEDGER_PATH),"/tmp/sparkpipe-kv-binding-ledger-%d",(int)getpid());
	(void)unlink(LEDGER_PATH);
	TestKvServerStart(64ull << 20);
	RunScenarios();
	POOL_SOURCE = SPARK_STAGE_KV_POOL_SOURCE_DEVICE;
	RunScenarios();
	TestKvServerFinish();
	assert(SparkDeviceShutdown() == SPARK_STATUS_OK);
	printf("PASS stage kv binding: on a weightd pool and on a device pool, completion entry never waits, device copy-on-write on the copy stream with pins held until the event, copy-on-write during a park, finish and release only mark saves, async park copies, measured lock sites, FIFO quiesce and stop, copier contract; every device buffer and queue is released\n");
	(void)unlink(LEDGER_PATH);
	return(0);
}
