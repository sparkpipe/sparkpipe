#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE

#include <assert.h>
#include <ftw.h>
#include <sys/stat.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "runtime/device/device_backend.h"
#include "sparkpipe/spark_model_driver_support.h"
#include "sparkpipe/spark_model_serving_adapter.h"
#include "sparkpipe/spark_stage_kv_binding.h"
#include "sparkpipe/spark_stage_module_claims.h"
#include "sparkpipe/spark_weight_codec.h"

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
#define TEST_RECURRENT_BYTES 48u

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

typedef struct TestRecurrent
{
	uint8_t lanes[TEST_LANES][TEST_RECURRENT_BYTES];
	uint32_t to_buffer;
	uint32_t from_buffer;
} TestRecurrent;

static SparkStageKvBinding BINDING;
static SparkStageKvConfiguration CONFIGURATION;
static TestRecurrent RECURRENT;
static char DIRECTORY[64];
static char SNAPSHOT_DIRECTORY[64];
static char LEDGER_PATH[96];
static uint64_t NEXT_ID = 1u;

static int RemoveEntry(const char *path, const struct stat *info, int flag, struct FTW *walk)
{
	(void)info;
	(void)flag;
	(void)walk;
	return remove(path);
}

static SparkStatus TestRecurrentCopy(void *context, uint32_t direction, uint32_t slot, void *buffer, uint64_t bytes, SparkDeviceQueue *queue)
{
	TestRecurrent *recurrent = (TestRecurrent *)context;
	(void)queue;
	assert(recurrent == &RECURRENT && slot < TEST_LANES && bytes == TEST_RECURRENT_BYTES && buffer != 0);
	if ( direction == SPARK_STAGE_KV_RECURRENT_TO_BUFFER )
	{
		recurrent->to_buffer++;
		memcpy(buffer, recurrent->lanes[slot], sizeof(recurrent->lanes[slot]));
	}
	else
	{
		assert(direction == SPARK_STAGE_KV_RECURRENT_FROM_BUFFER);
		recurrent->from_buffer++;
		memcpy(recurrent->lanes[slot], buffer, sizeof(recurrent->lanes[slot]));
	}
	return SPARK_STATUS_OK;
}

static void Identity(SparkModelDriverCacheIdentity *identity, uint8_t seed)
{
	for ( size_t i = 0u; i < sizeof(identity->sha256); ++i )
		identity->sha256[i] = (uint8_t)(seed + (uint8_t)i);
}

static void StepInit(TestStep *step, uint64_t sequence, uint32_t slot, uint32_t position, uint32_t context)
{
	const uint64_t id = NEXT_ID++;
	memset(step, 0, sizeof(*step));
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
	step->request.request_id = id;
	step->request.submission_id = id;
	step->request.transaction_id = id;
	step->request.control_generation = 1u;
	step->request.request_generation = 1u;
	step->request.step_generation = 1u;
	step->request.active_slot_count = 1u;
	step->request.new_token_count = 1u;
	step->request.cache_lane_count = 1u;
	step->request.cache_lanes = &step->lane;
}

static void Finished(void *context, SparkStatus status)
{
	SparkStatus *out_status = (SparkStatus *)context;
	*out_status = status;
}

static void NoCompletion(void *context, const SparkModelDriverCompletion *completion)
{
	uint32_t *done = (uint32_t *)context;
	assert(completion != 0 && completion->status == SPARK_STATUS_OK);
	*done += 1u;
}

static uint32_t SelectPublishResetSlots(uint32_t work_kind, const atomic_uint *lane_bound, const uint32_t *slots, uint32_t count, uint32_t *out)
{
	uint32_t n = 0u;
	const uint32_t rel = work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE ? 1u : 0u;
	for ( uint32_t i = 0u; i < count; ++i )
		if ( rel != 0u || atomic_load_explicit(&lane_bound[slots[i]], memory_order_acquire) == 0u )
			out[n++] = slots[i];
	return n;
}

static uint32_t SelectFreshResetSlots(const uint32_t *slots, const uint8_t *bound, uint32_t active, uint32_t *out)
{
	uint32_t n = 0u;
	for ( uint32_t i = 0u; i < active; ++i )
		if ( bound[i] == 0u )
			out[n++] = slots[i];
	return n;
}

static void TestPublishFrameZeroesStagingAndIsolatesSlots(void)
{
	TestStep run_step, publish, restore_step;
	SparkStageKvBindingCompletion fin;
	SparkStatus fin_status = SPARK_STATUS_INTERNAL_ERROR;
	atomic_uint lane_states[TEST_LANES];
	uint32_t publish_done = 0u;
	SparkDeviceQueue *queue = (SparkDeviceQueue *)(uintptr_t)0x51u;

	strcpy(DIRECTORY, "/tmp/sparkpipe-kv-pubrst-XXXXXX");
	assert(mkdtemp(DIRECTORY) != 0);
	strcpy(SNAPSHOT_DIRECTORY, "/tmp/sparkpipe-kv-pubsnap-XXXXXX");
	assert(mkdtemp(SNAPSHOT_DIRECTORY) != 0);

	memset(&CONFIGURATION, 0, sizeof(CONFIGURATION));
	CONFIGURATION.module_tag = "kv_pub_reset";
	CONFIGURATION.block_token_count = TEST_BLOCK;
	CONFIGURATION.region_count = 2u;
	CONFIGURATION.regions[0].layout = SPARK_STAGE_KV_REGION_PAGE_MAJOR;
	CONFIGURATION.regions[0].layer_count = TEST_LAYERS;
	CONFIGURATION.regions[0].layer_page_bytes = TEST_REGION0_LAYER;
	CONFIGURATION.regions[1].layout = SPARK_STAGE_KV_REGION_LAYER_MAJOR;
	CONFIGURATION.regions[1].layer_count = TEST_LAYERS;
	CONFIGURATION.regions[1].layer_page_bytes = TEST_REGION1_LAYER;
	CONFIGURATION.arena_kv_head_count = 1u;
	CONFIGURATION.arena_head_dim = TEST_REGION0_LAYER / TEST_BLOCK;
	CONFIGURATION.arena_bytes_per_scalar = 1u;
	CONFIGURATION.capacity_request.abi_version = SPARK_KV_CACHE_ABI_VERSION;
	CONFIGURATION.capacity_request.descriptor_bytes = SPARK_KV_CACHE_CAPACITY_REQUEST_DESCRIPTOR_BYTES;
	CONFIGURATION.model_id = "kv_pub_reset";
	CONFIGURATION.model_revision = "r1";
	CONFIGURATION.resident_sequence_capacity = TEST_LANES;
	CONFIGURATION.max_sequence_positions = TEST_POSITIONS;
	CONFIGURATION.max_input_row_count = TEST_POSITIONS;
	CONFIGURATION.logical_page_count = TEST_LOGICAL;
	CONFIGURATION.physical_page_count = TEST_PHYSICAL;
	CONFIGURATION.pipeline_slot_count = TEST_SLOTS;
	CONFIGURATION.pool_source = SPARK_STAGE_KV_POOL_SOURCE_DEVICE;
	CONFIGURATION.backing_directory = DIRECTORY;
	CONFIGURATION.backing_maximum_bytes = (uint64_t)TEST_LOGICAL * TEST_PAGE_BYTES;
	CONFIGURATION.snapshot_directory = SNAPSHOT_DIRECTORY;
	CONFIGURATION.ledger_path = LEDGER_PATH;
	memset(CONFIGURATION.pack_sha256, 0x11, sizeof(CONFIGURATION.pack_sha256));
	memset(CONFIGURATION.contract_sha256, 0x22, sizeof(CONFIGURATION.contract_sha256));
	CONFIGURATION.expert_codec = SPARK_WEIGHT_CODEC_FP8_E4M3;
	CONFIGURATION.kv_codec = SPARK_WEIGHT_CODEC_BF16;
	CONFIGURATION.driver_symbol = (const void *)&TestPublishFrameZeroesStagingAndIsolatesSlots;
	CONFIGURATION.recurrent.lane_bytes = TEST_RECURRENT_BYTES;
	CONFIGURATION.recurrent.checkpoint_token_count = TEST_BLOCK;
	CONFIGURATION.recurrent.copy = TestRecurrentCopy;
	CONFIGURATION.recurrent.context = &RECURRENT;
	CONFIGURATION.recurrent.memory_bytes = (uint64_t)TEST_LOGICAL * TEST_RECURRENT_BYTES;

	memset(&RECURRENT, 0, sizeof(RECURRENT));
	for ( uint32_t i = 0u; i < TEST_RECURRENT_BYTES; ++i )
		RECURRENT.lanes[0][i] = (uint8_t)(0xA0u + i);

	assert(SparkStageKvBindingInitialize(&BINDING, &CONFIGURATION) == SPARK_STATUS_OK);
	assert(BINDING.recurrent.lane_bytes == TEST_RECURRENT_BYTES);

	StepInit(&run_step, 1u, 0u, 0u, 4u);
	run_step.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE;
	assert(SparkStageKvBindingAdmit(&BINDING, &run_step.request, &run_step.decision) == SPARK_STATUS_OK);
	run_step.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT;
	assert(SparkStageKvBindingAdmit(&BINDING, &run_step.request, &run_step.decision) == SPARK_STATUS_OK);
	memset(&run_step.frame, 0, sizeof(run_step.frame));
	run_step.frame.program_id = run_step.request.program_id;
	run_step.frame.request_id = run_step.request.request_id;
	run_step.frame.active_slot_count = 1u;
	run_step.frame.new_token_count = 1u;
	run_step.frame.cache_lane_count = 1u;
	run_step.frame.cache_lanes = &run_step.lane;
	run_step.frame.driver_dispatch_slot = run_step.decision.driver_dispatch_slot;
	run_step.frame.driver_dispatch_generation = run_step.request.control_generation;
	run_step.frame.driver_dispatch_cookie0 = run_step.request.transaction_id;
	run_step.frame.driver_dispatch_cookie1 = run_step.request.submission_id;
	run_step.frame.flags = SPARK_MODEL_DRIVER_FRAME_FLAG_DRIVER_DISPATCH_SLOT_VALID;
	assert(SparkStageKvBindingClaim(&BINDING, &run_step.frame, 1u, &run_step.slot, &run_step.sequence, &run_step.position, &run_step.next) == SPARK_STATUS_OK);

	memset(&fin, 0, sizeof(fin));
	fin.lane_count = 1u;
	fin.status = SPARK_STATUS_OK;
	fin.resident_slots = &run_step.slot;
	fin.bound = &run_step.bound;
	fin.sequence_ids = &run_step.sequence;
	fin.next_positions = &run_step.next;
	fin.finished_function = Finished;
	fin.finished_context = &fin_status;
	assert(SparkStageKvBindingFinishAsync(&BINDING, run_step.decision.driver_dispatch_slot, &fin) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING, 1000000000ull) == SPARK_STATUS_OK);
	assert(fin_status == SPARK_STATUS_OK);

	StepInit(&publish, 1u, 0u, 4u, 4u);
	publish.lane.flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH;
	publish.lane.publish_token_count = 4u;
	Identity(&publish.lane.publish_identity, 0x61u);
	publish.request.frame_flags = SPARK_MODEL_DRIVER_FRAME_FLAG_CACHE_PUBLISH;
	publish.request.new_token_count = 0u;
	publish.request.sequence_position = 4u;
	publish.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE;
	assert(SparkStageKvBindingAdmit(&BINDING, &publish.request, &publish.decision) == SPARK_STATUS_OK);
	publish.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT;
	assert(SparkStageKvBindingAdmit(&BINDING, &publish.request, &publish.decision) == SPARK_STATUS_OK);

	memset(&publish.frame, 0, sizeof(publish.frame));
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
	publish.frame.completion_context = &publish_done;
	SparkStageModuleAtomicStateArrayInitialize(lane_states, TEST_LANES);

	assert(SparkStageKvBindingPublishFrame(&BINDING, &publish.frame, lane_states) == SPARK_STATUS_OK);
	assert(publish_done == 1u);
	assert(RECURRENT.to_buffer == 1u);

	assert(BINDING.lane_state_slots != 0 && BINDING.lane_state_slots[0].host != 0);
	const uint8_t *staging0 = (const uint8_t *)BINDING.lane_state_slots[0].host;
	for ( size_t i = 0u; i < TEST_RECURRENT_BYTES; ++i )
		assert(staging0[i] == 0u);

	StepInit(&restore_step, 2u, 1u, 4u, 5u);
	restore_step.lane.flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX;
	restore_step.lane.prefix_token_count = 4u;
	Identity(&restore_step.lane.prefix_identity, 0x61u);
	restore_step.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE;
	assert(SparkStageKvBindingAdmit(&BINDING, &restore_step.request, &restore_step.decision) == SPARK_STATUS_OK);
	restore_step.request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT;
	assert(SparkStageKvBindingAdmit(&BINDING, &restore_step.request, &restore_step.decision) == SPARK_STATUS_OK);
	memset(&restore_step.frame, 0, sizeof(restore_step.frame));
	restore_step.frame.program_id = restore_step.request.program_id;
	restore_step.frame.request_id = restore_step.request.request_id;
	restore_step.frame.active_slot_count = 1u;
	restore_step.frame.new_token_count = 1u;
	restore_step.frame.cache_lane_count = 1u;
	restore_step.frame.cache_lanes = &restore_step.lane;
	restore_step.frame.driver_dispatch_slot = restore_step.decision.driver_dispatch_slot;
	restore_step.frame.driver_dispatch_generation = restore_step.request.control_generation;
	restore_step.frame.driver_dispatch_cookie0 = restore_step.request.transaction_id;
	restore_step.frame.driver_dispatch_cookie1 = restore_step.request.submission_id;
	restore_step.frame.flags = SPARK_MODEL_DRIVER_FRAME_FLAG_DRIVER_DISPATCH_SLOT_VALID;
	assert(SparkStageKvBindingClaim(&BINDING, &restore_step.frame, 1u, &restore_step.slot, &restore_step.sequence, &restore_step.position, &restore_step.next) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingRecurrentRestore(&BINDING, &restore_step.slot, 1u, queue) == SPARK_STATUS_OK);
	assert(RECURRENT.from_buffer == 1u);
	for ( uint32_t i = 0u; i < TEST_RECURRENT_BYTES; ++i )
		assert(RECURRENT.lanes[1][i] == (uint8_t)(0xA0u + i));

	fin_status = SPARK_STATUS_INTERNAL_ERROR;
	memset(&fin, 0, sizeof(fin));
	fin.lane_count = 1u;
	fin.status = SPARK_STATUS_OK;
	fin.resident_slots = &restore_step.slot;
	fin.bound = &restore_step.bound;
	fin.sequence_ids = &restore_step.sequence;
	fin.next_positions = &restore_step.next;
	fin.finished_function = Finished;
	fin.finished_context = &fin_status;
	assert(SparkStageKvBindingFinishAsync(&BINDING, restore_step.decision.driver_dispatch_slot, &fin) == SPARK_STATUS_OK);
	assert(SparkStageKvBindingQuiesce(&BINDING, 1000000000ull) == SPARK_STATUS_OK);
	assert(fin_status == SPARK_STATUS_OK);

	SparkStageKvBindingDestroy(&BINDING);
	assert(rmdir(DIRECTORY) == 0);
	assert(nftw(SNAPSHOT_DIRECTORY, RemoveEntry, 16, FTW_DEPTH | FTW_PHYS) == 0);
}

static void TestSlotResetSelectionPredicates(void)
{
	atomic_uint bound_atomic[4];
	const uint32_t slots[3] = { 0u, 1u, 2u };
	const uint8_t prior_bound[3] = { 1u, 0u, 0u };
	uint32_t out[3] = { 0u, 0u, 0u };

	atomic_init(&bound_atomic[0], 1u);
	atomic_init(&bound_atomic[1], 0u);
	atomic_init(&bound_atomic[2], 0u);
	atomic_init(&bound_atomic[3], 1u);

	assert(SelectPublishResetSlots(SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH, bound_atomic, slots, 3u, out) == 2u);
	assert(out[0] == 1u && out[1] == 2u);
	assert(SelectPublishResetSlots(SPARK_MODEL_SERVING_WORK_KIND_RELEASE, bound_atomic, slots, 3u, out) == 3u);
	assert(SelectFreshResetSlots(slots, prior_bound, 3u, out) == 2u);
	assert(out[0] == 1u && out[1] == 2u);
}

int main(void)
{
	setvbuf(stdout, 0, _IONBF, 0);
	assert(SparkDeviceInitialize(0) == SPARK_STATUS_OK);
	(void)snprintf(LEDGER_PATH, sizeof(LEDGER_PATH), "/tmp/sparkpipe-kv-pubrst-ledger-%d", (int)getpid());
	(void)unlink(LEDGER_PATH);
	TestPublishFrameZeroesStagingAndIsolatesSlots();
	TestSlotResetSelectionPredicates();
	assert(SparkDeviceShutdown() == SPARK_STATUS_OK);
	(void)unlink(LEDGER_PATH);
	printf("PASS test_stage_serving_publish_reset: staging buffer zeroed after publish and recycled/unbound slots reset cleanly\n");
	return 0;
}
