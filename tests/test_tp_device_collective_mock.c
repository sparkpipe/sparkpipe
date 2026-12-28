#include <assert.h>
#include <errno.h>
#include <sys/mman.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "sparkpipe/spark_tp_device_collective.h"
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_tp_mesh_round_control.h"

#define _GNU_SOURCE 1
#include <cuda_runtime.h>

static uint32_t test_failures;
static uint32_t test_checks;

#define CHECK(cond, name) do { \
		test_checks++; \
		if ( !(cond) ) { \
			test_failures++; \
			fprintf(stderr,"FAIL %s:%d %s\n",__FILE__,__LINE__,name); \
		} \
	} while (0)



extern uint32_t cuda_stub_mesh_publish_calls;
extern uint32_t cuda_stub_mesh_tree_calls;
extern uint64_t cuda_stub_mesh_tree_elements;
extern uint32_t cuda_stub_mesh_publish_null_seq_cell;
extern uint32_t cuda_stub_mesh_publish_null_epoch_cell;

extern uint32_t cuda_stub_mesh_hardware_calls;
extern uint64_t cuda_stub_mesh_hardware_timeout_ns;
extern int cuda_stub_mesh_hardware_prepare_result;
extern int cuda_stub_mesh_hardware_launch_result;
extern void *cuda_stub_mesh_hardware_alias;
extern void *cuda_stub_mesh_hardware_band;
extern void *cuda_stub_mesh_hardware_gate;
extern void *cuda_stub_mesh_hardware_control;
extern cudaError_t cuda_stub_stream_query_result;
extern uint64_t cuda_stub_mesh_hardware_elements;
extern uint32_t cuda_stub_mesh_hardware_operation;
extern uint32_t cuda_stub_mesh_hardware_logical_rows;
extern uint32_t cuda_stub_mesh_hardware_slice_routes;
extern void *cuda_stub_mesh_hardware_staging;
extern uint32_t cuda_stub_stream_sync_calls;
extern cudaError_t (*cuda_stub_mesh_hardware_hook)(uint32_t rank,uint32_t degree,const void *local,void *output,uint64_t elements,
    uint32_t operation,uint32_t slice_routes);

static uint64_t mock_client_alive = 1u;
static uint32_t mock_server;
static uint64_t mock_lane_mask[16];
static uint32_t mock_clients_live;
static SparkStatus mock_lane_status = SPARK_STATUS_OK;

SparkStatus SparkWeightdClientConnect(const char *socket_path, SparkWeightdClient **client, SparkWeightdHelloResult *hello_out)
{
	(void)socket_path; (void)hello_out;
	*client = (SparkWeightdClient *)calloc(1u, 64u+sizeof(SparkWeightdMeshTopology));
	((uint64_t *)*client)[2] = SPARK_WEIGHTD_LANE_NONE;
	((uint64_t *)*client)[4] = mock_server;
	mock_clients_live++;
	return(SPARK_STATUS_OK);
}

void SparkWeightdClientClose(SparkWeightdClient *client)
{
    uint64_t *state = (uint64_t *)client;
    assert(state[3] == 0u);
    if (state[2] < SPARK_WEIGHTD_MESH_MAX_LANES)
        mock_lane_mask[state[4]] &= ~(UINT64_C(1) << state[2]);
    mock_clients_live--;
	free(client);
}

static SparkStatus mock_mesh_map_status = SPARK_STATUS_OK;
static void *mock_owned_mapping;

SparkStatus SparkWeightdClientMeshMap(SparkWeightdClient *client,void **mapping,uint64_t timeout)
{
    (void)client; (void)timeout;
    *mapping = 0;
    if (mock_mesh_map_status != SPARK_STATUS_OK) return mock_mesh_map_status;
    *mapping = mmap(0,SPARK_WEIGHTD_MESH_REGION_BYTES,PROT_READ | PROT_WRITE,MAP_PRIVATE | MAP_ANONYMOUS,-1,0);
    assert(*mapping != MAP_FAILED);
    mock_owned_mapping = *mapping;
    return SPARK_STATUS_OK;
}

static SparkStatus mock_staging_map_status = SPARK_STATUS_OK;
static void *mock_staging_mapping;
static uint32_t mock_staging_map_calls;

SparkStatus SparkWeightdClientMeshStagingMap(SparkWeightdClient *client,void **mapping,uint64_t timeout)
{
    (void)client; (void)timeout;
    *mapping = 0;
    mock_staging_map_calls++;
    if (mock_staging_map_status != SPARK_STATUS_OK) return mock_staging_map_status;
    *mapping = mmap(0,SPARK_WEIGHTD_MESH_STAGING_BYTES,PROT_READ | PROT_WRITE,MAP_PRIVATE | MAP_ANONYMOUS,-1,0);
    assert(*mapping != MAP_FAILED);
    mock_staging_mapping = *mapping;
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdClientLaneAcquire(SparkWeightdClient *client,
    uint32_t requested,const SparkWeightdMeshTopology *topology,uint32_t *out,uint64_t timeout)
{
    uint64_t *state = (uint64_t *)client;
    (void)timeout;
    if (mock_lane_status != SPARK_STATUS_OK) return mock_lane_status;
    if (state[2] != SPARK_WEIGHTD_LANE_NONE) return SPARK_STATUS_DUPLICATE;
    for (uint32_t lane=0u; lane<SPARK_WEIGHTD_MESH_MAX_LANES; lane++)
        if ((requested == SPARK_WEIGHTD_LANE_NONE || requested == lane) &&
            (mock_lane_mask[state[4]] & (UINT64_C(1) << lane)) == 0u)
        {
            mock_lane_mask[state[4]] |= UINT64_C(1) << lane;
            state[2] = lane;
            if (topology != 0) memcpy(state+8,topology,sizeof(*topology));
            *out = lane;
            return SPARK_STATUS_OK;
        }
    return SPARK_STATUS_NO_LANE;
}

SparkStatus SparkWeightdClientLaneBind(SparkWeightdClient *owner,
    SparkWeightdClient *peer,uint32_t band,const SparkWeightdMeshTopology *topology,uint32_t *out)
{
    uint64_t *state = (uint64_t *)owner;
    if (topology == 0 || memcmp(state+8,topology,sizeof(*topology)) != 0 ||
        state[4] != ((const uint64_t *)peer)[4] || state[2] >= SPARK_WEIGHTD_MESH_MAX_LANES || band >= 2u)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if ((state[3] & (1u << band)) != 0u) return SPARK_STATUS_DUPLICATE;
    state[3] |= 1u << band;
    *out = (uint32_t)state[2];
    return SPARK_STATUS_OK;
}

static uint32_t mock_lane_unbind_fail;
SparkStatus SparkWeightdClientLaneUnbind(SparkWeightdClient *owner,uint32_t band)
{
    uint64_t *state = (uint64_t *)owner;
    assert(band < 2u && (state[3] & (1u << band)) != 0u);
    if ( mock_lane_unbind_fail != 0u ) return SPARK_STATUS_IO_ERROR;
    state[3] &= ~(1u << band);
    return SPARK_STATUS_OK;
}

uint32_t SparkWeightdClientAlive(const SparkWeightdClient *client)
{
	(void)client;
	return((uint32_t)mock_client_alive);
}

SparkStatus SparkWeightdClientMeshActivity(SparkWeightdClient *client,
    uint64_t generation,uint32_t active,uint64_t timeout_nanoseconds)
{
    uint64_t *state = (uint64_t *)client;
    (void)timeout_nanoseconds;
    if ( active != 0u )
    {
        if ( state[1] != 0u || generation <= state[0] )
            return SPARK_STATUS_INVALID_ARGUMENT;
        state[0] = generation;
        state[1] = 1u;
    }
    else
    {
        if ( state[1] == 0u || generation != state[0] )
            return SPARK_STATUS_INVALID_ARGUMENT;
        state[1] = 0u;
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdClientMeshBroadcast(SparkWeightdClient *client, uint32_t peer_mask, uint64_t source_offset, uint64_t remote_offset, uint32_t length, uint64_t seq_value, uint64_t seq_remote_offset, uint64_t timeout_nanoseconds)
{
	(void)client; (void)peer_mask; (void)source_offset; (void)remote_offset;
	(void)length; (void)seq_value; (void)seq_remote_offset; (void)timeout_nanoseconds;
	return(SPARK_STATUS_OK);
}

static uint32_t mock_combine_calls;

static SparkStatus TestCombineFusedBf16(void *combine_context, void *destination_device, const void *const *source_devices, uint32_t source_count, uint32_t active_sequence_count, uint32_t hidden_dimension, SparkDeviceQueue *cuda_stream)
{
	(void)combine_context; (void)destination_device; (void)source_devices;
	(void)source_count; (void)active_sequence_count; (void)hidden_dimension; (void)cuda_stream;
	mock_combine_calls++;
	return(SPARK_STATUS_OK);
}

static SparkStatus TestCombineBf16(void *combine_context, void *destination_device, const void *source_device, uint32_t active_sequence_count, uint32_t hidden_dimension, SparkDeviceQueue *cuda_stream)
{
	(void)source_device;
	return(TestCombineFusedBf16(combine_context,destination_device,0,0,active_sequence_count,hidden_dimension,cuda_stream));
}

static SparkStatus TestCombineU64Max(void *combine_context, uint64_t *destination_device, const uint64_t *source_device, uint32_t element_count, SparkDeviceQueue *cuda_stream)
{
	(void)combine_context; (void)destination_device; (void)source_device; (void)element_count; (void)cuda_stream;
	mock_combine_calls++;
	return(SPARK_STATUS_OK);
}

static void TestComplete(void *context, const SparkTpDeviceCollectiveCompletion *completion)
{
	(void)context; (void)completion;
}

static uint64_t TestNowNs(void)
{
	struct timespec now;
	if ( clock_gettime(CLOCK_MONOTONIC,&now) != 0 )
		return(0ull);
	return((uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec);
}

typedef struct TestEpochPublish
{
    volatile uint64_t *cell;
    uint64_t epoch;
} TestEpochPublish;

static void *TestPublishNewEpoch(void *context)
{
    TestEpochPublish *publish = context;
    usleep(100000);
    __atomic_store_n(publish->cell,publish->epoch,__ATOMIC_RELEASE);
    return 0;
}

static void TestRestartEpoch(SparkTpDeviceCollectiveConfig config,void *mesh)
{
    config.wait_mode = SPARK_TP_DEVICE_COLLECTIVE_WAIT_HARDWARE;
    config.tp_rank = 1u;
    config.operation_timeout_milli = 1000u;
    mock_server = 1u;
    for (uint32_t delayed = 0u; delayed < 2u; delayed++)
    {
        SparkTpDeviceCollective collective = {0};
        SparkTpDeviceCollectiveSubmission submission = {0};
        uint16_t values[128] = {0};
        pthread_t thread;
        memset(mesh,0,SPARK_WEIGHTD_MESH_REGION_BYTES);
        volatile uint64_t *cell = (volatile uint64_t *)((uint8_t *)mesh + SPARK_WEIGHTD_MESH_DOORBELL_OFFSET + SPARK_WEIGHTD_MESH_DOORBELL_CELL_BASE * SPARK_WEIGHTD_MESH_DOORBELL_ENTRY_BYTES);
        cell[0] = 1024u;
        cell[1] = 0x10u;
        cell[2] = 2u;
        *(uint64_t *)((uint8_t *)mesh + SPARK_WEIGHTD_MESH_DOORBELL_ENTRY(0u,1u)) = 1268u;
        ((SparkWeightdMeshWaitRequest *)((uint8_t *)mesh + SPARK_WEIGHTD_MESH_WAIT_ENTRY(0u,1u)))->capabilities = SPARK_WEIGHTD_MESH_CAPABILITIES;
        CHECK(SparkTpDeviceCollectiveCreate(&config,&collective) == SPARK_STATUS_OK,"restart peer create");
        CHECK(SparkTpDeviceCollectivePrepareReceiveBf16(&collective,mesh,1u,64u,0u,0) == SPARK_STATUS_OK,"restart maps old epoch before all-rank ready");
        TestEpochPublish publish = {cell,2048u};
        if (delayed) pthread_create(&thread,0,TestPublishNewEpoch,&publish);
        else cell[0] = 2048u;
        submission.abi_version = SPARK_TP_DEVICE_COLLECTIVE_ABI_VERSION;
        submission.descriptor_bytes = sizeof(submission);
        submission.active_sequence_count = submission.logical_sequence_count = 1u;
        submission.local_device = submission.full_device = values;
        submission.cuda_stream = (void *)1;
        submission.completion_function = TestComplete;
        cuda_stub_mesh_hardware_launch_result = cudaErrorUnknown;
        uint64_t start = TestNowNs();
        CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16) == SPARK_STATUS_IO_ERROR,"restart reaches test hardware launch");
        uint64_t elapsed = TestNowNs() - start;
        CHECK(!delayed || elapsed >= 50000000u,"restart waits for the new root epoch rather than using the stale nonzero cell");
        if (delayed) pthread_join(thread,0);
        SparkTpMeshRoundControl *control = cuda_stub_mesh_hardware_control;
        CHECK(control != 0 && control->seq >= 2048u,"restart dispatch uses current epoch for either rank order");
        SparkTpDeviceCollectiveDestroy(&collective);
    }
    mock_server = 0u;
    cuda_stub_mesh_hardware_launch_result = 0;
    config.wait_mode = SPARK_TP_DEVICE_COLLECTIVE_WAIT_SPIN;
}

static void TestTopologySlice(void)
{
	SparkTpDeviceCollectiveTopology source,sliced,before;
	uint32_t rank,peer,rail,first;
	char expected[64];
	memset(&source,0,sizeof(source));
	source.abi_version = SPARK_TP_DEVICE_COLLECTIVE_TOPOLOGY_ABI_VERSION;
	source.descriptor_bytes = sizeof(source);
	source.rank_count = 16u;
	source.rail_count = 2u;
	source.algorithm_mask = SPARK_TP_DEVICE_COLLECTIVE_KNOWN_ALGORITHMS;
	source.direct_all_to_all_max_payload_bytes = 81920u;
	source.split_ring_min_payload_bytes = 655360u;
	source.step_rail_indices[1] = 1u;
	for (rank=0u; rank<16u; rank++)
	{
		(void)snprintf(source.rank_hosts[rank],64u,"host%u",rank);
		for (rail=0u; rail<2u; rail++)
			(void)snprintf(source.rail_rank_hosts[rail][rank],64u,
			    "rail%u-host%u",rail,rank);
		for (peer=0u; peer<16u; peer++)
			source.session_ports[rank][peer] = rank == peer ? 0u :
			    (uint16_t)(60000u + rank * 16u + peer);
	}
	before = source;
	for (first=0u; first<16u; first+=4u)
	{
		CHECK(SparkTpDeviceCollectiveSliceTopology(&source,first,4u,&sliced) ==
		    SPARK_STATUS_OK,"each PP stage slices its TP rank group");
		CHECK(sliced.rank_count == 4u && sliced.rail_count == 2u &&
		    sliced.algorithm_mask == source.algorithm_mask &&
		    sliced.direct_all_to_all_max_payload_bytes == 81920u &&
		    sliced.split_ring_min_payload_bytes == 655360u &&
		    sliced.step_rail_indices[1] == 1u,"slice preserves algorithm policy");
		for (rank=0u; rank<4u; rank++)
		{
			(void)snprintf(expected,sizeof(expected),"host%u",first + rank);
			CHECK(strcmp(sliced.rank_hosts[rank],expected) == 0,"slice selects rank host");
			for (rail=0u; rail<2u; rail++)
			{
				(void)snprintf(expected,sizeof(expected),"rail%u-host%u",rail,first + rank);
				CHECK(strcmp(sliced.rail_rank_hosts[rail][rank],expected) == 0,
				    "slice selects each rail host");
			}
			for (peer=0u; peer<4u; peer++)
				CHECK(sliced.session_ports[rank][peer] == (rank == peer ? 0u :
				    60000u + (first + rank) * 16u + first + peer),
				    "slice selects source and destination session port");
		}
		CHECK(sliced.rank_hosts[4][0] == 0 && sliced.rail_rank_hosts[0][4][0] == 0 &&
		    sliced.session_ports[4][0] == 0 && sliced.session_ports[0][4] == 0,
		    "slice clears ranks outside selected group");
	}
	CHECK(memcmp(&source,&before,sizeof(source)) == 0,"slice preserves source");
	CHECK(SparkTpDeviceCollectiveSliceTopology(&source,12u,4u,&source) == SPARK_STATUS_OK &&
	    memcmp(&source,&sliced,sizeof(source)) == 0,"slice supports in-place destination");
	before = sliced;
	CHECK(SparkTpDeviceCollectiveSliceTopology(&source,3u,2u,&sliced) == SPARK_STATUS_INVALID_ARGUMENT &&
	    memcmp(&sliced,&before,sizeof(sliced)) == 0,"invalid slice preserves destination");
	CHECK(SparkTpDeviceCollectiveSliceTopology(&source,UINT32_MAX,1u,&sliced) == SPARK_STATUS_INVALID_ARGUMENT,
	    "slice rejects overflowed first rank");
}

static void TestHardwareDispatch(SparkTpDeviceCollectiveConfig config,void *mesh)
{
    SparkTpDeviceCollective collective = {0};
    SparkTpDeviceCollectiveSubmission submission = {0};
    uint16_t local[256] = {0},output[512] = {0};
    uint32_t logical,operation;
    uint32_t old_publish = cuda_stub_mesh_publish_calls;
    SparkWeightdMeshWaitRequest *request = (SparkWeightdMeshWaitRequest *)
        ((uint8_t *)mesh + SPARK_WEIGHTD_MESH_WAIT_ENTRY(0u,0u));
    config.combine_bf16_function = 0;
    config.combine_u64_max_function = 0;
    config.combine_gather_bf16_function = 0;
    config.max_active_sequence_count = 16400u;
    config.wait_mode = 7u;
    CHECK(SparkTpDeviceCollectiveCreate(&config,&collective) == SPARK_STATUS_INVALID_ARGUMENT,
        "unknown wait mode fails instead of silently selecting spin");
    config.wait_mode = SPARK_TP_DEVICE_COLLECTIVE_WAIT_HARDWARE;
    CHECK(SparkTpDeviceCollectiveCreate(&config,&collective) == SPARK_STATUS_OK,"hardware create");
    request->capabilities = SPARK_WEIGHTD_MESH_CAPABILITIES | SPARK_WEIGHTD_MESH_CAPABILITY_PAIR_LINK;
    CHECK(SparkTpDeviceCollectiveAllToAllSupported(&collective) == 0u,
        "a created collective reports all-to-all unsupported until its mesh region is attached, even when weightd advertises slice routes");
    request->capabilities = 0u;
    cuda_stub_mesh_hardware_prepare_result = cudaErrorUnknown;
    CHECK(SparkTpDeviceCollectivePrepareReceiveBf16(&collective,mesh,2u,64u,0u,0) == SPARK_STATUS_IO_ERROR,
        "unsupported hardware wait preparation fails explicitly");
    cuda_stub_mesh_hardware_prepare_result = 0;
    request->version = SPARK_WEIGHTD_MESH_WAIT_VERSION + 1u;
    CHECK(SparkTpDeviceCollectivePrepareReceiveBf16(&collective,mesh,2u,64u,0u,0) == SPARK_STATUS_ABI_MISMATCH,
        "hardware gate rejects unsupported record version");
    request->version = 0u;
    request->request_id = UINT64_MAX;
    CHECK(SparkTpDeviceCollectivePrepareReceiveBf16(&collective,mesh,2u,64u,0u,0) == SPARK_STATUS_CAPACITY_EXCEEDED,
        "hardware gate rejects exhausted request IDs");
    request->request_id = 1u;
    CHECK(SparkTpDeviceCollectivePrepareReceiveBf16(&collective,mesh,2u,64u,0u,0) == SPARK_STATUS_BUSY,
        "hardware gate refuses a previous owner's pending request");
    memset(request,0,sizeof(*request));
    cuda_stub_mesh_hardware_alias = (uint8_t *)mesh + 64u;
    CHECK(SparkTpDeviceCollectivePrepareReceiveBf16(&collective,mesh,2u,64u,0u,0) == SPARK_STATUS_UNSUPPORTED,
        "a weightd that advertises no routes fails attach instead of running a different algorithm");
    request->capabilities = SPARK_WEIGHTD_MESH_CAPABILITY_SLICE_ROUTES;
    CHECK(SparkTpDeviceCollectivePrepareReceiveBf16(&collective,mesh,2u,64u,0u,0) == SPARK_STATUS_UNSUPPORTED,
        "a weightd missing one route the regimes use fails attach");
    request->capabilities = SPARK_WEIGHTD_MESH_CAPABILITIES | SPARK_WEIGHTD_MESH_CAPABILITY_PAIR_LINK;
    CHECK(SparkTpDeviceCollectivePrepareReceiveBf16(&collective,mesh,2u,64u,0u,0) == SPARK_STATUS_OK,
        "failed hardware preparation retains ownership for retry");
    CHECK(SparkTpDeviceCollectiveChainKey(&collective,777u) == SPARK_STATUS_OK,"hardware chain key");
    CHECK(SparkTpDeviceCollectiveArmCapture(&collective) == SPARK_STATUS_OK,"hardware arm capture");
    submission.abi_version = SPARK_TP_DEVICE_COLLECTIVE_ABI_VERSION;
    submission.descriptor_bytes = sizeof(submission);
    submission.active_sequence_count = 2u;
    submission.local_device = local;
    submission.full_device = output;
    submission.cuda_stream = (void *)1;
    submission.completion_function = TestComplete;
    cuda_stub_mesh_hardware_launch_result = 0;
    cuda_stub_mesh_hardware_calls = 0u;
    for ( logical = 1u; logical <= 2u; logical++ )
    {
        submission.logical_sequence_count = logical;
        for ( operation = 0u; operation < 3u; operation++ )
        {
            uint64_t expected_elements = operation == 2u ? 2u : operation == 0u ? 256u : 128u;
            CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,operation) == SPARK_STATUS_OK,
                "captured B1 and B2 operations select hardware launcher");
            CHECK(cuda_stub_mesh_hardware_logical_rows == 1u &&
                cuda_stub_mesh_hardware_operation == operation &&
                cuda_stub_mesh_hardware_elements == expected_elements,
                "a batch that fits one slot runs as one direct hardware round with exact payload geometry");
            CHECK(cuda_stub_mesh_hardware_band == cuda_stub_mesh_hardware_alias &&
                cuda_stub_mesh_hardware_gate == (uint8_t *)cuda_stub_mesh_hardware_alias +
                    SPARK_WEIGHTD_MESH_WAIT_ENTRY(0u,0u),
                "hardware kernels use actual mapped device alias");
        }
    }
    {
        uint32_t previous = 0u, calls = cuda_stub_mesh_hardware_calls;
        CHECK(SparkTpDeviceCollectiveSetOperationTimeout(&collective,0u,&previous) == SPARK_STATUS_INVALID_ARGUMENT &&
            SparkTpDeviceCollectiveSetOperationTimeout(&collective,120000u,0) == SPARK_STATUS_INVALID_ARGUMENT,
            "a zero round budget and a missing previous budget are refused");
        CHECK(cuda_stub_mesh_hardware_timeout_ns == (uint64_t)config.operation_timeout_milli * 1000000ull,
            "a round waits the configured budget");
        CHECK(SparkTpDeviceCollectiveSetOperationTimeout(&collective,120000u,&previous) == SPARK_STATUS_OK &&
            previous == config.operation_timeout_milli && collective.operation_timeout_milli == 120000u,
            "a new round budget reports the one it replaces");
        CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,0u) == SPARK_STATUS_OK &&
            cuda_stub_mesh_hardware_timeout_ns == 120000ull * 1000000ull,
            "the next round waits the new budget");
        CHECK(SparkTpDeviceCollectiveSetOperationTimeout(&collective,previous,&previous) == SPARK_STATUS_OK && previous == 120000u &&
            SparkTpDeviceCollectiveEnqueue(&collective,&submission,0u) == SPARK_STATUS_OK &&
            cuda_stub_mesh_hardware_timeout_ns == (uint64_t)config.operation_timeout_milli * 1000000ull,
            "restoring the budget restores the rounds' wait");
        cuda_stub_mesh_hardware_calls = calls;
    }
    submission.logical_sequence_count = 1u;
    submission.row_elements = 24u;
    for ( operation = 0u; operation < 3u; operation++ )
    {
        uint64_t expected_elements = operation == 2u ? 2u : operation == 0u ? 96u : 48u;
        CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,operation) == SPARK_STATUS_OK &&
            cuda_stub_mesh_hardware_operation == operation &&
            cuda_stub_mesh_hardware_elements == expected_elements,
            "a submission row width narrower than the collective's carries rows times that width per rank");
    }
    submission.row_elements = 65u;
    CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,0u) == SPARK_STATUS_INVALID_ARGUMENT,
        "a submission row width wider than the collective's is refused");
    submission.row_elements = 0u;
    submission.active_sequence_count = 16384u;
    CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,1u) == SPARK_STATUS_OK &&
        cuda_stub_mesh_hardware_logical_rows == 1u && cuda_stub_mesh_hardware_elements == 1048576u,
        "a single-sequence wave larger than one slot runs as chunked direct hardware rounds");
    CHECK(SparkTpMeshDirectChunks(1048576u,2u,1u,SPARK_WEIGHTD_MESH_SLOT_BYTES) == 2u &&
        SparkTpMeshDirectChunks(524288u,16u,1u,SPARK_WEIGHTD_MESH_SLOT_BYTES) == 1u &&
        SparkTpMeshDirectChunks(4194304u,16u,1u,SPARK_WEIGHTD_MESH_SLOT_BYTES) == 8u &&
        SparkTpMeshDirectChunks(4096u,16u,1u,SPARK_WEIGHTD_MESH_SLOT_BYTES) == 1u &&
        SparkTpMeshDirectChunks(262144u,16u,0u,SPARK_WEIGHTD_MESH_SLOT_BYTES) == 1u &&
        SparkTpMeshDirectChunks(262144u,16u,2u,SPARK_WEIGHTD_MESH_SLOT_BYTES) == 2u,
        "direct chunk geometry: thirty-two 16384-wide BF16 rows fit one slot, larger payloads split into slot-sized chunks");
    CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,1u) == SPARK_STATUS_OK &&
        cuda_stub_mesh_hardware_slice_routes == (SPARK_TP_MESH_ROUTES_SLICE | SPARK_TP_MESH_ROUTES_PEER),
        "an attached collective launches with the slice and peer routes fixed at attach");
    request->capabilities = 0u;
    CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,1u) == SPARK_STATUS_OK &&
        cuda_stub_mesh_hardware_slice_routes == (SPARK_TP_MESH_ROUTES_SLICE | SPARK_TP_MESH_ROUTES_PEER),
        "a later change of the wait cell's capability word cannot change the algorithm");
    request->capabilities = SPARK_WEIGHTD_MESH_CAPABILITIES | SPARK_WEIGHTD_MESH_CAPABILITY_PAIR_LINK;
    {
        char path_log[] = "/tmp/spark-tp-path-XXXXXX";
        int fd = mkstemp(path_log),saved = dup(2);
        char line[512];
        uint32_t paths = 0u,captured = 0u;
        FILE *file;
        CHECK(fd >= 0 && saved >= 0 && dup2(fd,2) == 2,"path log capture opens");
        (void)SparkTpDeviceCollectiveEnqueue(&collective,&submission,1u);
        (void)SparkTpDeviceCollectiveArmCapture(&collective);
        (void)SparkTpDeviceCollectiveEnqueue(&collective,&submission,1u);
        (void)SparkTpDeviceCollectiveEnqueue(&collective,&submission,1u);
        fflush(stderr);
        (void)dup2(saved,2);
        (void)close(saved);
        (void)close(fd);
        file = fopen(path_log,"r");
        while ( file != 0 && fgets(line,sizeof(line),file) != 0 )
            if ( strstr(line,"MESH-PATH ") != 0 && strstr(line,"operation=1 path=direct") != 0 )
            {
                paths++;
                captured += strstr(line,"capture=1") != 0 ? 1u : 0u;
            }
        if ( file != 0 )
            (void)fclose(file);
        (void)unlink(path_log);
        CHECK(paths == 1u && captured == 1u,
            "each capture logs the path of every collective regime once, and a repeated regime logs nothing");
    }
    CHECK(SparkTpMeshDirectPhasesPerChunk(262144u,16u,1u,1u) == 2u &&
        SparkTpMeshDirectPhasesPerChunk(262144u,16u,1u,0u) == 1u &&
        SparkTpMeshDirectPhasesPerChunk(262144u,2u,1u,1u) == 1u &&
        SparkTpMeshDirectPhasesPerChunk(10240u,16u,1u,1u) == 2u &&
        SparkTpMeshDirectPhasesPerChunk(10239u,16u,1u,1u) == 1u &&
        SparkTpMeshDirectPhasesPerChunk(32768u,8u,1u,1u) == 1u &&
        SparkTpMeshDirectPhasesPerChunk(49152u,8u,1u,1u) == 2u &&
        SparkTpMeshDirectPhasesPerChunk(49151u,4u,1u,1u) == 1u &&
        SparkTpMeshDirectPhasesPerChunk(262144u,16u,2u,1u) == 1u &&
        SparkTpMeshDirectPhasesPerChunk(262144u,16u,0u,1u) == 1u,
        "reduce-scatter + all-gather only for BF16 sums over 4+ ranks of at least 10240 elements at 16+ ranks, 49152 below");
    CHECK(SparkTpMeshRsagSlice(131068u,16u) == 8192u && SparkTpMeshRsagSlice(513u,16u) == 36u &&
        SparkTpMeshRsagSlice(49152u,3u) == 16384u && SparkTpMeshRsagSlice(49153u,4u) % 4u == 0u,
        "slices are whole 8-byte words and cover the chunk");
    CHECK(SparkTpMeshDirectPipelined(16u * 524312u,16u,0u,SPARK_WEIGHTD_MESH_SLOT_BYTES) == 0u &&
        SparkTpMeshDirectPipelined(16u * 524316u,16u,0u,SPARK_WEIGHTD_MESH_SLOT_BYTES) == 1u &&
        SparkTpMeshDirectPipelined(16u * 524316u,16u,1u,SPARK_WEIGHTD_MESH_SLOT_BYTES) == 0u &&
        SparkTpMeshDirectPipelined(16u * 524316u,16u,2u,SPARK_WEIGHTD_MESH_SLOT_BYTES) == 0u &&
        SparkTpMeshPipelineChunks(524313u,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 3u &&
        SparkTpMeshPipelineChunks(786432u,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 3u &&
        SparkTpMeshPipelineChunks(786433u,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 4u &&
        SparkTpMeshPipelineChunks(26u * 262144u,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 26u,
        "only all-gathers whose local part exceeds one whole slot pipeline, in 262144-element half chunks");
    CHECK(SparkTpMeshGatherPairFirst(16u * 524316u,16u,SPARK_WEIGHTD_MESH_SLOT_BYTES,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 1u &&
        SparkTpMeshGatherPairFirst(16u * 1835008u,16u,SPARK_WEIGHTD_MESH_SLOT_BYTES,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 1u &&
        SparkTpMeshGatherPairFirst(6u * 524316u,6u,SPARK_WEIGHTD_MESH_SLOT_BYTES,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 1u &&
        SparkTpMeshGatherPairFirst(16u * 524312u,16u,SPARK_WEIGHTD_MESH_SLOT_BYTES,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 0u &&
        SparkTpMeshGatherPairFirst(2u * 1048576u,2u,SPARK_WEIGHTD_MESH_SLOT_BYTES,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 0u &&
        SparkTpMeshGatherPairFirst(5u * 524316u,5u,SPARK_WEIGHTD_MESH_SLOT_BYTES,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 0u &&
        SparkTpMeshGatherPairFirst(16u * 524318u,16u,SPARK_WEIGHTD_MESH_SLOT_BYTES,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 0u,
        "a pipelined all-gather goes pair-first over an even degree of 4 or more when each rank's part is whole 8-byte words");
    {
        char path_log[] = "/tmp/spark-tp-pipe-XXXXXX";
        int fd = mkstemp(path_log),saved = dup(2);
        char line[512];
        uint32_t pipelined = 0u;
        SparkStatus status;
        FILE *file;
        submission.logical_sequence_count = 1u;
        submission.active_sequence_count = 16384u;
        CHECK(fd >= 0 && saved >= 0 && dup2(fd,2) == 2,"pipelined path log capture opens");
        status = SparkTpDeviceCollectiveEnqueue(&collective,&submission,0u);
        fflush(stderr);
        (void)dup2(saved,2);
        (void)close(saved);
        (void)close(fd);
        file = fopen(path_log,"r");
        while ( file != 0 && fgets(line,sizeof(line),file) != 0 )
            pipelined += strstr(line,"MESH-PATH ") != 0 && strstr(line,"operation=0 path=direct-pipelined phases=5 elements=2097152 ") != 0 ? 1u : 0u;
        if ( file != 0 )
            (void)fclose(file);
        (void)unlink(path_log);
        CHECK(status == SPARK_STATUS_OK && pipelined == 1u && cuda_stub_mesh_hardware_operation == 0u &&
            cuda_stub_mesh_hardware_elements == 2097152u && cuda_stub_mesh_hardware_logical_rows == 1u,
            "an all-gather of 1048576 local elements runs pipelined as four half-slot chunks and a closing marker, and says so");
    }
    {
        uint32_t calls_before = cuda_stub_mesh_hardware_calls;
        submission.active_sequence_count = 2u;
        submission.logical_sequence_count = 2u;
        CHECK(SparkTpDeviceCollectiveAllToAllSupported(&collective) == (SPARK_TP_MESH_ROUTES_SLICE | SPARK_TP_MESH_ROUTES_PEER) &&
            SparkTpDeviceCollectiveAllToAllSupported(0) == 0u,
            "an attached hardware collective reports the all-to-all routes fixed at attach");
        submission.full_device = local;
        CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL) == SPARK_STATUS_INVALID_ARGUMENT,
            "an all-to-all needs separate send and receive buffers");
        submission.full_device = output;
        CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL) == SPARK_STATUS_OK &&
            cuda_stub_mesh_hardware_operation == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL &&
            cuda_stub_mesh_hardware_elements == 128u &&
            cuda_stub_mesh_hardware_slice_routes == (SPARK_TP_MESH_ROUTES_SLICE | SPARK_TP_MESH_ROUTES_PEER),
            "an all-to-all runs on the hardware path with the per-peer payload");
        CHECK(SparkTpDeviceCollectiveSupportsReduceScatter(&collective) == 1u &&
            SparkTpDeviceCollectiveSupportsReduceScatter(0) == 0u,
            "an attached hardware collective with peer routes reports reduce-scatter");
        submission.full_device = local;
        CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16) == SPARK_STATUS_INVALID_ARGUMENT,
            "a reduce-scatter needs separate input and output buffers");
        submission.full_device = output;
        CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16) == SPARK_STATUS_OK &&
            cuda_stub_mesh_hardware_operation == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16 &&
            cuda_stub_mesh_hardware_elements == 128u &&
            cuda_stub_mesh_hardware_slice_routes == (SPARK_TP_MESH_ROUTES_SLICE | SPARK_TP_MESH_ROUTES_PEER),
            "a reduce-scatter runs on the hardware path over the whole input of every rank");
        submission.active_sequence_count = 1u;
        submission.row_elements = 6u;
        CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16) == SPARK_STATUS_INVALID_ARGUMENT,
            "a reduce-scatter input must split into equal 8-byte aligned rank segments");
        submission.row_elements = 0u;
        submission.active_sequence_count = 2u;
        CHECK(SparkTpMeshScatterChunks(16u * 524288u,16u,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES) == 1u &&
            SparkTpMeshScatterChunks(16u * 524292u,16u,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES) == 2u &&
            SparkTpMeshScatterChunks(16u * 7168u * 256u,16u,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES) == 4u,
            "a reduce-scatter carries one staging slot of each rank segment per round");
        CHECK(SparkTpMeshScatterPipelined(16u * 524288u,16u,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 0u &&
            SparkTpMeshScatterPipelined(16u * 524292u,16u,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 1u &&
            SparkTpMeshScatterPipelined(16u * 524292u,0u,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 0u &&
            SparkTpMeshPipelineChunks(7168u * 256u,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 7u,
            "a reduce-scatter pipelines in 262144-element half chunks once each rank segment needs three of them");
        {
            char path_log[] = "/tmp/spark-tp-rs-XXXXXX";
            int fd = mkstemp(path_log),saved = dup(2);
            char line[512];
            uint32_t pipelined = 0u;
            SparkStatus status;
            FILE *file;
            submission.active_sequence_count = 16400u;
            CHECK(fd >= 0 && saved >= 0 && dup2(fd,2) == 2,"pipelined reduce-scatter path log capture opens");
            status = SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16);
            fflush(stderr);
            (void)dup2(saved,2);
            (void)close(saved);
            (void)close(fd);
            file = fopen(path_log,"r");
            while ( file != 0 && fgets(line,sizeof(line),file) != 0 )
                pipelined += strstr(line,"MESH-PATH ") != 0 && strstr(line,"operation=4 path=reduce-scatter-pipelined phases=4 elements=1049600 ") != 0 ? 1u : 0u;
            if ( file != 0 )
                (void)fclose(file);
            (void)unlink(path_log);
            CHECK(status == SPARK_STATUS_OK && pipelined == 1u && cuda_stub_mesh_hardware_operation == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16 &&
                cuda_stub_mesh_hardware_elements == 1049600u && (cuda_stub_mesh_hardware_slice_routes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) == 0u,
                "a reduce-scatter of 524800-element rank segments runs pipelined as three half-slot chunks and a closing marker, and says so");
            CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_REDUCE_SCATTER_SUM_BF16) == SPARK_STATUS_OK &&
                cuda_stub_mesh_hardware_operation == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16 &&
                (cuda_stub_mesh_hardware_slice_routes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) == 0u,
                "a pair-first reduce-scatter over two ranks has no parity groups and runs as the pipelined reduce-scatter");
            submission.active_sequence_count = 2u;
        }
        cuda_stub_mesh_hardware_calls = calls_before;
    }
    CHECK(SparkTpMeshAllToAllSliceElements(SPARK_WEIGHTD_MESH_SLOT_BYTES,16u) == 32768u &&
        SparkTpMeshAllToAllSliceElements(SPARK_WEIGHTD_MESH_SLOT_BYTES,2u) == 262152u &&
        SparkTpMeshAllToAllChunks(4112u,16u,SPARK_WEIGHTD_MESH_SLOT_BYTES) == 1u &&
        SparkTpMeshAllToAllChunks(32896u,16u,SPARK_WEIGHTD_MESH_SLOT_BYTES) == 2u &&
        SparkTpMeshAllToAllChunks(263168u,16u,SPARK_WEIGHTD_MESH_SLOT_BYTES) == 9u &&
        SparkTpMeshAllToAllChunks(0u,16u,SPARK_WEIGHTD_MESH_SLOT_BYTES) == 0u,
        "all-to-all slices are 16-byte aligned 1/degree shares of a slot; partials of 1/8/64 rows take 1/2/9 rounds");
    submission.active_sequence_count = 2u;
    CHECK(cuda_stub_mesh_hardware_calls == 16u && cuda_stub_mesh_publish_calls == old_publish,
        "hardware capture never dispatches spinning publish or wait path");
    CHECK(SparkTpDeviceCollectiveDisarmCapture(&collective) == SPARK_STATUS_OK,"hardware disarm capture");
    cuda_stub_mesh_hardware_launch_result = cudaErrorUnknown;
    for (logical = 1u; logical <= 2u; logical++)
    {
        submission.logical_sequence_count = logical;
        for (operation = 0u; operation < 3u; operation++)
        {
            uint32_t calls = cuda_stub_mesh_hardware_calls;
            CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,operation) == SPARK_STATUS_IO_ERROR &&
                cuda_stub_mesh_hardware_calls == calls + 1u &&
                cuda_stub_mesh_hardware_operation == operation,
                "eager native operation reaches hardware and propagates launch error without legacy callbacks");
        }
        uint32_t calls = cuda_stub_mesh_hardware_calls;
        CHECK(SparkTpDeviceCollectiveEnqueueRounds(&collective,&submission,3u) == SPARK_STATUS_IO_ERROR &&
            cuda_stub_mesh_hardware_calls == calls + 1u,
            "native round loop reaches hardware without a legacy BF16 callback");
    }
    cuda_stub_mesh_hardware_launch_result = 0;
    CHECK(SparkTpDeviceCollectiveSubmitBf16(&collective,&submission) == SPARK_STATUS_IO_ERROR,
        "completed launch with missing rounds is terminal, not retryable pressure");
    ((SparkTpMeshRoundControl *)cuda_stub_mesh_hardware_control)->error_word = 123u;
    CHECK(SparkTpDeviceCollectiveSubmitBf16(&collective,&submission) == SPARK_STATUS_IO_ERROR,
        "failed device round is terminal, not retryable pressure");
    ((SparkTpMeshRoundControl *)cuda_stub_mesh_hardware_control)->error_word = 0u;
    CHECK(cuda_stub_mesh_publish_calls == old_publish,"failed hardware launch never selects spin path");
    CHECK(cuda_stub_mesh_hardware_control != 0,"native dispatch provides a control record");
    if (cuda_stub_mesh_hardware_control != 0)
    {
        SparkTpMeshRoundControl *control = cuda_stub_mesh_hardware_control;
        SparkTpDeviceCollectiveHardwareTiming timing = {0};
        control->source_wait_ns = 100u;
        control->peer_wait_ns = 200u;
        control->copy_ns = 300u;
        control->combine_ns = 400u;
        cuda_stub_stream_query_result = cudaErrorNotReady;
        CHECK(SparkTpDeviceCollectiveHardwareStats(&collective,&timing) == SPARK_STATUS_BUSY,
            "hardware metrics cannot synchronize or read an active stream");
        cuda_stub_stream_query_result = cudaSuccess;
        CHECK(SparkTpDeviceCollectiveHardwareStats(&collective,&timing) == SPARK_STATUS_OK &&
            timing.source_wait_ns == 100u && timing.peer_wait_ns == 200u &&
            timing.copy_ns == 300u && timing.combine_ns == 400u,
            "terminal hardware metric readback preserves each measured phase");
        request->request_id = UINT64_MAX;
        CHECK(SparkTpDeviceCollectiveChainKey(&collective,778u) == SPARK_STATUS_CAPACITY_EXCEEDED,
            "cached mapped alias still validates request IDs before new chain");
        request->request_id = 0u;
        CHECK(SparkTpDeviceCollectiveChainKey(&collective,778u) == SPARK_STATUS_OK &&
            SparkTpDeviceCollectiveHardwareStats(&collective,&timing) == SPARK_STATUS_OK &&
            timing.source_wait_ns == 0u && timing.peer_wait_ns == 0u &&
            timing.copy_ns == 0u && timing.combine_ns == 0u,
            "new chain resets timing without erasing gate generation");
    }
    SparkTpDeviceCollectiveDestroy(&collective);
    CHECK(collective.implementation == 0,"hardware mapping owner destroys after terminal stream");
    cuda_stub_mesh_hardware_alias = 0;
    config.wait_mode = SPARK_TP_DEVICE_COLLECTIVE_WAIT_SPIN;
    CHECK(SparkTpDeviceCollectiveCreate(&config,&collective) == SPARK_STATUS_OK &&
        SparkTpDeviceCollectivePrepareReceiveBf16(&collective,mesh,2u,64u,0u,0) == SPARK_STATUS_OK,
        "legacy route fixture has no registered callbacks");
    submission.logical_sequence_count = 1u;
    for (operation = 0u; operation < 3u; operation++)
        CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,operation) == SPARK_STATUS_UNSUPPORTED &&
            SparkTpDeviceCollectiveRoundIndex(&collective) == 0u,
            "legacy B1 still rejects its missing operation callback before consuming a round");
    CHECK(SparkTpDeviceCollectiveSupportsReduceScatter(&collective) == 0u &&
        SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16) == SPARK_STATUS_UNSUPPORTED &&
        SparkTpDeviceCollectiveRoundIndex(&collective) == 0u,
        "a spinning collective refuses reduce-scatter loudly before consuming a round");
    CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_GATHER) == SPARK_STATUS_UNSUPPORTED &&
        SparkTpDeviceCollectiveRoundIndex(&collective) == 0u,
        "a pair gather without hardware waits takes the all-gather path and its refusal");
    CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_REDUCE_SCATTER_SUM_BF16) == SPARK_STATUS_UNSUPPORTED &&
        SparkTpDeviceCollectiveRoundIndex(&collective) == 0u,
        "a pair-first reduce-scatter without hardware waits takes the reduce-scatter path and its refusal");
    CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_ALL_REDUCE_SUM_BF16 + 1u) == SPARK_STATUS_INVALID_ARGUMENT,
        "an unknown collective operation is refused");
    CHECK(SparkTpDeviceCollectiveEnqueueRounds(&collective,&submission,3u) == SPARK_STATUS_UNSUPPORTED,
        "legacy B1 round loop retains its missing callback rejection");
    CHECK(cuda_stub_mesh_publish_calls == old_publish,
        "missing legacy callbacks never publish data");
    SparkTpDeviceCollectiveDestroy(&collective);
}

typedef struct PairMesh
{
    uint32_t degree,rank,calls,scatter_routes;
    uint32_t operation[4],routes[4];
    uint64_t elements[4];
    const void *local[4];
    void *output[4];
    const uint16_t *inputs;
    uint64_t total;
} PairMesh;

static PairMesh pair_mesh;
static uint64_t pair_mesh_capabilities = SPARK_WEIGHTD_MESH_CAPABILITIES | SPARK_WEIGHTD_MESH_CAPABILITY_PAIR_LINK;

static float PairFloat(uint16_t bits)
{
    uint32_t word = (uint32_t)bits << 16u;
    float value;
    memcpy(&value,&word,sizeof(value));
    return(value);
}

static uint16_t PairBf16(float value)
{
    uint32_t bits;
    memcpy(&bits,&value,sizeof(bits));
    bits += 0x7fffu + ((bits >> 16u) & 1u);
    return((uint16_t)(bits >> 16u));
}

static const uint16_t *PairInput(uint32_t rank,const uint16_t *local)
{
    return local != 0 && rank == pair_mesh.rank ? local : pair_mesh.inputs + (uint64_t)rank * pair_mesh.total;
}

static uint16_t PairScatterElement(uint32_t owner,uint64_t index,const uint16_t *local,uint32_t routes)
{
    const uint64_t element = (uint64_t)owner * (pair_mesh.total / pair_mesh.degree) + index;
    float sum = 0.0f;
    uint32_t peer;
    if ( (routes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) != 0u )
        for ( peer = owner & 1u; peer < pair_mesh.degree; peer += 2u )
            sum += PairFloat(PairBf16(PairFloat(PairInput(peer,local)[element]) + PairFloat(PairInput(peer ^ 1u,local)[element])));
    else
        for ( peer = 0u; peer < pair_mesh.degree; peer++ )
            sum += PairFloat(PairInput(peer,local)[element]);
    return(PairBf16(sum));
}

static cudaError_t PairMeshLaunch(uint32_t rank,uint32_t degree,const void *local,void *output,uint64_t elements,uint32_t operation,uint32_t slice_routes)
{
    const uint64_t segment = pair_mesh.total / pair_mesh.degree;
    uint64_t i;
    uint32_t peer;
    if ( pair_mesh.calls < 4u )
    {
        pair_mesh.operation[pair_mesh.calls] = operation;
        pair_mesh.routes[pair_mesh.calls] = slice_routes;
        pair_mesh.elements[pair_mesh.calls] = elements;
        pair_mesh.local[pair_mesh.calls] = local;
        pair_mesh.output[pair_mesh.calls] = output;
    }
    pair_mesh.calls++;
    if ( rank != pair_mesh.rank || degree != pair_mesh.degree || elements != pair_mesh.total )
        return cudaErrorInvalidValue;
    if ( operation == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16 )
    {
        pair_mesh.scatter_routes = slice_routes;
        for ( i = 0u; i < segment; i++ )
            ((uint16_t *)output)[i] = PairScatterElement(rank,i,(const uint16_t *)local,slice_routes);
        return cudaSuccess;
    }
    if ( operation == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER && pair_mesh.calls > 1u )
    {
        for ( peer = 0u; peer < degree; peer++ )
            for ( i = 0u; i < segment; i++ )
                ((uint16_t *)output)[(uint64_t)peer * segment + i] = peer == rank ? ((const uint16_t *)local)[i] :
                    PairScatterElement(peer,i,0,pair_mesh.scatter_routes);
        return cudaSuccess;
    }
    if ( operation == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16 )
    {
        for ( i = 0u; i < elements; i++ )
        {
            float sum = 0.0f;
            for ( peer = 0u; peer < degree; peer++ )
                sum += PairFloat(PairInput(peer,(const uint16_t *)local)[i]);
            ((uint16_t *)output)[i] = PairBf16(sum);
        }
        return cudaSuccess;
    }
    return cudaErrorInvalidValue;
}

static void PairSubmission(SparkTpDeviceCollectiveSubmission *submission,uint32_t rows,uint32_t row_elements,void *local,void *full)
{
    memset(submission,0,sizeof(*submission));
    submission->abi_version = SPARK_TP_DEVICE_COLLECTIVE_ABI_VERSION;
    submission->descriptor_bytes = sizeof(*submission);
    submission->active_sequence_count = rows;
    submission->logical_sequence_count = 1u;
    submission->row_elements = row_elements;
    submission->flags = SPARK_TP_DEVICE_COLLECTIVE_SUBMISSION_STREAM_ORDERED_COMPLETION;
    submission->local_device = local;
    submission->full_device = full;
    submission->cuda_stream = (void *)1;
}

static uint32_t PairCollective(SparkTpDeviceCollectiveConfig config,void *mesh,uint32_t degree,uint32_t rank,uint32_t rows,uint32_t width,
    uint32_t wait_mode,SparkTpDeviceCollective *collective)
{
    volatile uint64_t *base = (volatile uint64_t *)((uint8_t *)mesh + SPARK_WEIGHTD_MESH_DOORBELL_OFFSET +
        SPARK_WEIGHTD_MESH_DOORBELL_CELL_BASE * SPARK_WEIGHTD_MESH_DOORBELL_ENTRY_BYTES);
    SparkWeightdMeshWaitRequest *request = (SparkWeightdMeshWaitRequest *)((uint8_t *)mesh + SPARK_WEIGHTD_MESH_WAIT_ENTRY(0u,rank));
    uint64_t packed = 0u;
    uint32_t ready;
    for ( uint32_t i = 0u; i < degree; i++ )
        packed |= (uint64_t)i << (4u * i);
    config.tp_degree = degree;
    config.tp_rank = rank;
    config.local_hidden_dimension = width;
    config.max_active_sequence_count = rows;
    config.wait_mode = wait_mode;
    config.combine_bf16_function = 0;
    config.combine_u64_max_function = 0;
    config.combine_gather_bf16_function = 0;
    config.combine_fused_bf16_function = 0;
    memset(request,0,sizeof(*request));
    request->capabilities = pair_mesh_capabilities;
    base[0] = 1024u;
    base[1] = packed;
    base[2] = degree;
    memset(collective,0,sizeof(*collective));
    ready = SparkTpDeviceCollectiveCreate(&config,collective) == SPARK_STATUS_OK &&
        SparkTpDeviceCollectivePrepareReceiveBf16(collective,mesh,rows,width,0u,0) == SPARK_STATUS_OK ? 1u : 0u;
    base[0] = 2048u;
    if ( ready != 0u && rank == 0u )
        ready = SparkTpDeviceCollectiveChainKey(collective,900u + degree) == SPARK_STATUS_OK ? 1u : 0u;
    return(ready);
}

static void PairLinkAbsent(SparkTpDeviceCollectiveConfig config,void *mesh,uint32_t degree,uint32_t rows,uint32_t width)
{
    SparkTpDeviceCollective collective;
    pair_mesh_capabilities = SPARK_WEIGHTD_MESH_CAPABILITIES;
    CHECK(PairCollective(config,mesh,degree,0u,rows,width,SPARK_TP_DEVICE_COLLECTIVE_WAIT_HARDWARE,&collective) != 0u,
        "a hardware collective attaches to a weightd without a pair link");
    CHECK(SparkTpDeviceCollectiveSupportsPairAllReduce(&collective,rows,0u) == 0u,
        "without a pair link, as on two switched rails, a sum takes the flat routes");
    SparkTpDeviceCollectiveDestroy(&collective);
    pair_mesh_capabilities = SPARK_WEIGHTD_MESH_CAPABILITIES | SPARK_WEIGHTD_MESH_CAPABILITY_PAIR_LINK;
}

static void PairRefusal(SparkTpDeviceCollective *collective,uint32_t rows,uint32_t row_elements,uint16_t *buffer,const char *name)
{
    SparkTpDeviceCollectiveSubmission submission;
    uint64_t round = SparkTpDeviceCollectiveRoundIndex(collective);
    uint32_t calls = pair_mesh.calls;
    PairSubmission(&submission,rows,row_elements,buffer,buffer);
    CHECK(SparkTpDeviceCollectiveSupportsPairAllReduce(collective,rows,row_elements) == 0u &&
        SparkTpDeviceCollectiveEnqueue(collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_ALL_REDUCE_SUM_BF16) == SPARK_STATUS_INVALID_ARGUMENT &&
        pair_mesh.calls == calls && SparkTpDeviceCollectiveRoundIndex(collective) == round,name);
}

static void TestPairAllReduce(SparkTpDeviceCollectiveConfig config,void *mesh)
{
    static const uint32_t degrees[3] = {4u,8u,16u};
    const uint32_t width = 2048u;
    for ( uint32_t which = 0u; which < 3u; which++ )
    {
        const uint32_t degree = degrees[which],rows = ((uint32_t)(SparkTpMeshDirectCapacity(SPARK_WEIGHTD_MESH_SLOT_BYTES,1u) / width) + 1u) * degree;
        const uint64_t total = (uint64_t)rows * width;
        uint16_t *inputs = malloc((size_t)(degree * total * sizeof(uint16_t)));
        uint16_t *pair = malloc((size_t)(total * sizeof(uint16_t))),*plain = malloc((size_t)(total * sizeof(uint16_t)));
        uint16_t *buffer = malloc((size_t)(total * sizeof(uint16_t))),*output = malloc((size_t)(total * sizeof(uint16_t)));
        uint64_t i,differ = 0u;
        uint32_t rank,peer,pass;
        CHECK(inputs != 0 && pair != 0 && plain != 0 && buffer != 0 && output != 0,"pair all-reduce buffers");
        for ( rank = 0u; rank < degree; rank++ )
            for ( i = 0u; i < total; i++ )
            {
                float value = rank == 0u ? 1.0f + (float)((i * 7u) % 13u) / 16.0f : (float)((rank * 5u + i * 3u) % 11u + 1u) / 512.0f;
                inputs[(uint64_t)rank * total + i] = PairBf16((i + rank) % 3u == 0u ? -value : value);
            }
        for ( i = 0u; i < total; i++ )
        {
            float pair_sum = 0.0f,plain_sum = 0.0f;
            for ( peer = 0u; peer < degree; peer += 2u )
                pair_sum += PairFloat(PairBf16(PairFloat(inputs[(uint64_t)peer * total + i]) + PairFloat(inputs[(uint64_t)(peer + 1u) * total + i])));
            for ( peer = 0u; peer < degree; peer++ )
                plain_sum += PairFloat(inputs[(uint64_t)peer * total + i]);
            pair[i] = PairBf16(pair_sum);
            plain[i] = PairBf16(plain_sum);
            differ += pair[i] != plain[i] ? 1u : 0u;
        }
        CHECK(differ != 0u,"the pair-first reference rounds each pair sum, so it differs from the plain sum on these inputs");
        cuda_stub_mesh_hardware_alias = 0;
        cuda_stub_mesh_hardware_prepare_result = 0;
        cuda_stub_mesh_hardware_launch_result = 0;
        cuda_stub_mesh_hardware_hook = PairMeshLaunch;
        PairLinkAbsent(config,mesh,degree,rows,width);
        for ( pass = 0u; pass < 2u; pass++ )
        {
            SparkTpDeviceCollective collective;
            SparkTpDeviceCollectiveSubmission submission;
            rank = pass == 0u ? 0u : degree - 1u;
            memset(&pair_mesh,0,sizeof(pair_mesh));
            pair_mesh.degree = degree;
            pair_mesh.rank = rank;
            pair_mesh.inputs = inputs;
            pair_mesh.total = total;
            CHECK(PairCollective(config,mesh,degree,rank,rows,width,SPARK_TP_DEVICE_COLLECTIVE_WAIT_HARDWARE,&collective) != 0u,
                "a hardware collective with peer routes over an even degree attaches");
            CHECK(SparkTpDeviceCollectiveSupportsPairAllReduce(&collective,rows,0u) == 1u &&
                SparkTpDeviceCollectiveSupportsPairAllReduce(&collective,rows,width) == 1u,
                "the collective reports the pair-first all-reduce for a size both pair-first phases take");
            memcpy(buffer,inputs + (uint64_t)rank * total,(size_t)(total * sizeof(uint16_t)));
            PairSubmission(&submission,rows,0u,buffer,buffer);
            CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_ALL_REDUCE_SUM_BF16) == SPARK_STATUS_OK &&
                pair_mesh.calls == 2u,"an in-place pair-first all-reduce runs as two hardware launches");
            CHECK(pair_mesh.operation[0] == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16 &&
                (pair_mesh.routes[0] & SPARK_TP_MESH_ROUTES_PAIR_FIRST) != 0u && pair_mesh.local[0] == buffer && pair_mesh.output[0] != buffer &&
                pair_mesh.operation[1] == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER && (pair_mesh.routes[1] & SPARK_TP_MESH_ROUTES_PAIR_FIRST) != 0u &&
                pair_mesh.local[1] == pair_mesh.output[0] && pair_mesh.output[1] == buffer && pair_mesh.elements[0] == total && pair_mesh.elements[1] == total,
                "the pair-first reduce-scatter lands this rank's share in the collective's own buffer and the pair-first all-gather spreads it into the output");
            CHECK(memcmp(buffer,pair,(size_t)(total * sizeof(uint16_t))) == 0,
                "the pair-first all-reduce equals the pair sums rounded to bf16, summed in fp32 and rounded once, element for element");
            pair_mesh.calls = 0u;
            memcpy(buffer,inputs + (uint64_t)rank * total,(size_t)(total * sizeof(uint16_t)));
            memset(output,0xcd,(size_t)(total * sizeof(uint16_t)));
            PairSubmission(&submission,rows,width,buffer,output);
            CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_ALL_REDUCE_SUM_BF16) == SPARK_STATUS_OK &&
                memcmp(output,pair,(size_t)(total * sizeof(uint16_t))) == 0 &&
                memcmp(buffer,inputs + (uint64_t)rank * total,(size_t)(total * sizeof(uint16_t))) == 0,
                "an out-of-place pair-first all-reduce fills the output and leaves the input untouched");
            pair_mesh.calls = 0u;
            memcpy(buffer,inputs + (uint64_t)rank * total,(size_t)(total * sizeof(uint16_t)));
            PairSubmission(&submission,rows,0u,buffer,buffer);
            CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16) == SPARK_STATUS_OK &&
                pair_mesh.calls == 1u && pair_mesh.operation[0] == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16 &&
                (pair_mesh.routes[0] & SPARK_TP_MESH_ROUTES_PAIR_FIRST) == 0u && memcmp(buffer,plain,(size_t)(total * sizeof(uint16_t))) == 0,
                "the plain all-reduce of the same size keeps its one-launch fixed-order sum");
            if ( rank == 0u )
            {
                PairRefusal(&collective,rows - degree,0u,buffer,"a size one row step below the pair-first threshold is refused before any round");
                PairRefusal(&collective,rows,width - 2u,buffer,"a size that does not split into whole 8-byte rank segments is refused before any round");
                PairSubmission(&submission,rows,0u,buffer,buffer);
                CHECK(SparkTpDeviceCollectiveBegin(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_ALL_REDUCE_SUM_BF16) == SPARK_STATUS_INVALID_ARGUMENT,
                    "a pair-first all-reduce cannot be split into begin and finish");
            }
            SparkTpDeviceCollectiveDestroy(&collective);
        }
        free(inputs);free(pair);free(plain);free(buffer);free(output);
    }
    {
        static const uint32_t unpaired[3][2] = {{2u,SPARK_TP_DEVICE_COLLECTIVE_WAIT_HARDWARE},{5u,SPARK_TP_DEVICE_COLLECTIVE_WAIT_HARDWARE},
            {16u,SPARK_TP_DEVICE_COLLECTIVE_WAIT_SPIN}};
        static const char *const names[3] = {"two ranks have no parity groups: the pair-first all-reduce is refused",
            "an odd degree has an unpaired rank: the pair-first all-reduce is refused",
            "a spinning collective has no pair-first routes: the pair-first all-reduce is refused"};
        for ( uint32_t which = 0u; which < 3u; which++ )
        {
            const uint32_t degree = unpaired[which][0],rows = ((uint32_t)(SparkTpMeshDirectCapacity(SPARK_WEIGHTD_MESH_SLOT_BYTES,1u) / 2048u) + 1u) * (degree < 4u ? 4u : degree);
            uint16_t *buffer = calloc((size_t)rows * 2048u,sizeof(uint16_t));
            SparkTpDeviceCollective collective;
            memset(&pair_mesh,0,sizeof(pair_mesh));
            CHECK(buffer != 0 && PairCollective(config,mesh,degree,0u,rows,2048u,unpaired[which][1],&collective) != 0u,"unpaired collective attaches");
            PairRefusal(&collective,rows,0u,buffer,names[which]);
            SparkTpDeviceCollectiveDestroy(&collective);
            free(buffer);
        }
    }
    cuda_stub_mesh_hardware_hook = 0;
}

static void TestPeerRoutes(SparkTpDeviceCollectiveConfig config,void *mesh)
{
    SparkTpDeviceCollective collective = {0};
    SparkTpDeviceCollectiveSubmission submission = {0};
    static uint16_t local[64u * 1024u],output[64u * 1024u];
    SparkWeightdMeshWaitRequest *request = (SparkWeightdMeshWaitRequest *)
        ((uint8_t *)mesh + SPARK_WEIGHTD_MESH_WAIT_ENTRY(0u,0u));
    uint32_t calls;
    config.combine_bf16_function = 0;
    config.combine_u64_max_function = 0;
    config.combine_gather_bf16_function = 0;
    config.wait_mode = SPARK_TP_DEVICE_COLLECTIVE_WAIT_HARDWARE;
    cuda_stub_mesh_hardware_alias = 0;
    cuda_stub_mesh_hardware_prepare_result = 0;
    cuda_stub_mesh_hardware_launch_result = 0;
    memset(request,0,sizeof(*request));
    request->capabilities = SPARK_WEIGHTD_MESH_CAPABILITIES | SPARK_WEIGHTD_MESH_CAPABILITY_PAIR_LINK;
    CHECK(SparkTpDeviceCollectiveCreate(&config,&collective) == SPARK_STATUS_OK,"peer-route collective create");
    mock_staging_map_status = SPARK_STATUS_IO_ERROR;
    calls = mock_staging_map_calls;
    CHECK(SparkTpDeviceCollectivePrepareReceiveBf16(&collective,mesh,2u,64u,0u,0) == SPARK_STATUS_IO_ERROR &&
        mock_staging_map_calls == calls + 1u,
        "a weightd that advertises peer routes but cannot export its staging fails preparation loudly");
    mock_staging_map_status = SPARK_STATUS_OK;
    CHECK(SparkTpDeviceCollectivePrepareReceiveBf16(&collective,mesh,2u,64u,0u,0) == SPARK_STATUS_OK &&
        mock_staging_map_calls == calls + 2u && mock_staging_mapping != 0,
        "an advertised peer route maps the staging export once");
    CHECK(SparkTpDeviceCollectivePrepareReceiveBf16(&collective,mesh,2u,64u,0u,0) == SPARK_STATUS_OK &&
        mock_staging_map_calls == calls + 2u,"a prepared collective does not map the staging export again");
    CHECK(SparkTpDeviceCollectiveAllToAllSupported(&collective) == (SPARK_TP_MESH_ROUTES_SLICE | SPARK_TP_MESH_ROUTES_PEER),
        "all-to-all reports slice and peer routes once staging is mapped");
    CHECK(SparkTpDeviceCollectiveChainKey(&collective,779u) == SPARK_STATUS_OK &&
        SparkTpDeviceCollectiveArmCapture(&collective) == SPARK_STATUS_OK,"peer-route capture armed");
    submission.abi_version = SPARK_TP_DEVICE_COLLECTIVE_ABI_VERSION;
    submission.descriptor_bytes = sizeof(submission);
    submission.local_device = local;
    submission.full_device = output;
    submission.cuda_stream = (void *)1;
    submission.completion_function = TestComplete;
    submission.active_sequence_count = 128u;
    submission.logical_sequence_count = 2u;
    CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL) == SPARK_STATUS_OK &&
        cuda_stub_mesh_hardware_slice_routes == (SPARK_TP_MESH_ROUTES_SLICE | SPARK_TP_MESH_ROUTES_PEER) &&
        cuda_stub_mesh_hardware_staging == mock_staging_mapping && cuda_stub_mesh_hardware_elements == 128u * 64u,
        "an all-to-all with peer routes launches with this band's staging slots");
    submission.active_sequence_count = 1024u;
    submission.logical_sequence_count = 1u;
    CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,1u) == SPARK_STATUS_OK &&
        cuda_stub_mesh_hardware_slice_routes == (SPARK_TP_MESH_ROUTES_SLICE | SPARK_TP_MESH_ROUTES_PEER) &&
        cuda_stub_mesh_hardware_staging == mock_staging_mapping && cuda_stub_mesh_hardware_elements == 1024u * 64u,
        "a large sum launches with peer routes and this band's staging");
    CHECK(SparkTpMeshDirectPeerCapacity(16u,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES) == 8388608u &&
        SparkTpMeshDirectPeerCapacity(4u,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES) == 2097152u &&
        SparkTpMeshDirectCapacity(SPARK_WEIGHTD_MESH_SLOT_BYTES,1u) == 524312u,
        "a peer reduce-scatter chunk carries one staging slot per peer: 8,388,608 BF16 values at TP16, 16x the slot chunk");
    submission.active_sequence_count = 128u;
    submission.logical_sequence_count = 2u;
    request->capabilities = SPARK_WEIGHTD_MESH_CAPABILITY_SLICE_ROUTES;
    CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL) == SPARK_STATUS_OK &&
        cuda_stub_mesh_hardware_slice_routes == (SPARK_TP_MESH_ROUTES_SLICE | SPARK_TP_MESH_ROUTES_PEER) &&
        cuda_stub_mesh_hardware_staging == mock_staging_mapping,
        "a lane whose capability word changes after attach keeps the routes and staging fixed at attach");
    request->capabilities = SPARK_WEIGHTD_MESH_CAPABILITIES | SPARK_WEIGHTD_MESH_CAPABILITY_PAIR_LINK;
    CHECK(SparkTpMeshAllToAllPeerChunks(4112u,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES) == 1u &&
        SparkTpMeshAllToAllPeerChunks(32896u,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES) == 1u &&
        SparkTpMeshAllToAllPeerChunks(526336u,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES) == 2u &&
        SparkTpMeshAllToAllPeerChunks(530448u,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES) == 2u &&
        SparkTpMeshAllToAllPeerChunks(2105344u,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES) == 5u &&
        SparkTpMeshAllToAllPeerChunks(4210688u,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES) == 9u &&
        SparkTpMeshAllToAllPeerChunks(0u,SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES) == 0u &&
        SparkTpMeshAllToAllChunks(526336u,16u,SPARK_WEIGHTD_MESH_SLOT_BYTES) == 17u &&
        SparkTpMeshAllToAllChunks(4210688u,16u,SPARK_WEIGHTD_MESH_SLOT_BYTES) == 129u,
        "peer all-to-all rounds for 1/8/128/129/512/1024 kv_shard rows are 1/1/2/2/5/9 (slice routes 17 at 128 rows, 129 at 1024)");
    CHECK(SparkTpMeshAllToAllPipelined(524288u,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 0u &&
        SparkTpMeshAllToAllPipelined(524289u,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 1u &&
        SparkTpMeshPipelineChunks(524289u,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 3u &&
        SparkTpMeshPipelineChunks(8421376u,SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) == 33u,
        "an all-to-all of three half-slot chunks or more runs pipelined, and it takes one round per half slot");
    memset(request,0,sizeof(*request));
    SparkTpDeviceCollectiveDestroy(&collective);
    CHECK(collective.implementation == 0,"peer-route collective destroys");
    config.wait_mode = SPARK_TP_DEVICE_COLLECTIVE_WAIT_SPIN;
}

static void TestSpinSingleSequenceWave(SparkTpDeviceCollectiveConfig config,void *mesh)
{
    static const uint32_t rows[4] = {1u,32u,33u,128u};
    void *local = 0,*output = 0;
    uint32_t index;
    config.local_hidden_dimension = 16384u;
    config.operation_timeout_milli = 20u;
    config.wait_mode = SPARK_TP_DEVICE_COLLECTIVE_WAIT_SPIN;
    CHECK(cudaMalloc(&local,128u * 16384u * 2u) == cudaSuccess &&
        cudaMalloc(&output,128u * 16384u * 2u) == cudaSuccess,"spin wave buffers");
    for ( index = 0u; index < 4u; index++ )
    {
        SparkTpDeviceCollective collective = {0};
        SparkTpDeviceCollectiveSubmission submission = {0};
        uint32_t tree_calls = cuda_stub_mesh_tree_calls;
        SparkStatus status;
        CHECK(SparkTpDeviceCollectiveCreate(&config,&collective) == SPARK_STATUS_OK &&
            SparkTpDeviceCollectivePrepareReceiveBf16(&collective,mesh,128u,16384u,0u,0) == SPARK_STATUS_OK,
            "spin collective at the GLM hyper-connection width");
        submission.abi_version = SPARK_TP_DEVICE_COLLECTIVE_ABI_VERSION;
        submission.descriptor_bytes = sizeof(submission);
        submission.active_sequence_count = rows[index];
        submission.logical_sequence_count = 1u;
        submission.ordinal = 1u;
        submission.local_device = local;
        submission.full_device = output;
        submission.cuda_stream = (void *)1;
        submission.completion_function = TestComplete;
        status = SparkTpDeviceCollectiveEnqueue(&collective,&submission,
            SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16);
        if ( rows[index] <= 32u )
            CHECK(status == SPARK_STATUS_BUSY && cuda_stub_mesh_tree_calls == tree_calls,
                "a single-sequence spin wave that fits one slot keeps the host round and waits for its absent peer");
        else
            CHECK(status == SPARK_STATUS_IO_ERROR && cuda_stub_mesh_tree_calls == tree_calls + 1u &&
                cuda_stub_mesh_tree_elements == (uint64_t)rows[index] * 16384u,
                "a single-sequence spin prefill wave larger than one slot runs as chunked device rounds");
        SparkTpDeviceCollectiveDestroy(&collective);
    }
    cudaFree(local);
    cudaFree(output);
}

static void TestDeferredSubmission(SparkTpDeviceCollectiveSubmission *submission,uint16_t *local,uint16_t *output)
{
    memset(submission,0,sizeof(*submission));
    submission->abi_version = SPARK_TP_DEVICE_COLLECTIVE_ABI_VERSION;
    submission->descriptor_bytes = sizeof(*submission);
    submission->active_sequence_count = 2u;
    submission->logical_sequence_count = 2u;
    submission->local_device = local;
    submission->full_device = output;
    submission->cuda_stream = (void *)1;
    submission->flags = SPARK_TP_DEVICE_COLLECTIVE_SUBMISSION_STREAM_ORDERED_COMPLETION;
}

static void TestDeferredVerify(SparkTpDeviceCollective *collective,SparkTpMeshRoundControl *control)
{
    uint32_t syncs,round;
    SparkTpDeviceCollectiveSubmission submission;
    uint16_t local[256] = {0},output[512] = {0};
    TestDeferredSubmission(&submission,local,output);
    for (round=1u; round<=3u; round++)
    {
        CHECK(SparkTpDeviceCollectiveEnqueue(collective,&submission,1u) == SPARK_STATUS_OK,"a stream-ordered round enqueues without a completion");
        control->rounds_done = round;
    }
    control->rounds_done = 3u;
    syncs = cuda_stub_stream_sync_calls;
    CHECK(SparkTpDeviceCollectiveVerifyDeferred(collective,(void *)1) == SPARK_STATUS_OK && cuda_stub_stream_sync_calls == syncs + 1u,"one read-back checks three deferred rounds");
    CHECK(SparkTpDeviceCollectiveVerifyDeferred(collective,(void *)1) == SPARK_STATUS_OK && cuda_stub_stream_sync_calls == syncs + 1u,"nothing deferred means nothing to read");
    CHECK(SparkTpDeviceCollectiveEnqueue(collective,&submission,1u) == SPARK_STATUS_OK && SparkTpDeviceCollectiveEnqueue(collective,&submission,1u) == SPARK_STATUS_OK,"two more deferred rounds");
    control->rounds_done = 1u;
    CHECK(SparkTpDeviceCollectiveVerifyDeferred(collective,(void *)1) == SPARK_STATUS_IO_ERROR,"a round that never finished fails the chain");
    CHECK(SparkTpDeviceCollectiveVerifyDeferred(collective,(void *)1) == SPARK_STATUS_OK,"a failed check clears the deferred count");
    CHECK(SparkTpDeviceCollectiveEnqueue(collective,&submission,1u) == SPARK_STATUS_OK,"one more deferred round");
    control->rounds_done = 1u;
    control->error_word = 7u;
    CHECK(SparkTpDeviceCollectiveVerifyDeferred(collective,(void *)1) == SPARK_STATUS_IO_ERROR,"a device error fails the chain even when every round finished");
    control->error_word = 0u;
}

static void TestGraphSettle(SparkTpDeviceCollective *collective,SparkTpMeshRoundControl *control)
{
    SparkTpDeviceCollectiveSubmission submission;
    uint16_t local[256] = {0},output[512] = {0};
    uint64_t graph_error = 5u;
    uint32_t syncs;
    TestDeferredSubmission(&submission,local,output);
    CHECK(SparkTpDeviceCollectiveGraphSettle(collective,(void *)1,0) == SPARK_STATUS_INVALID_ARGUMENT,"settle needs somewhere to put the error word");
    CHECK(SparkTpDeviceCollectiveGraphSettle(collective,0,&graph_error) == SPARK_STATUS_INVALID_ARGUMENT && graph_error == 0u,"settle needs the replay stream");
    CHECK(SparkTpDeviceCollectiveArmCapture(collective) == SPARK_STATUS_OK && SparkTpDeviceCollectiveEnqueue(collective,&submission,1u) == SPARK_STATUS_OK,"a captured round before a graph step");
    control->seq = 41u;
    control->error_word = 0u;
    syncs = cuda_stub_stream_sync_calls;
    CHECK(SparkTpDeviceCollectiveGraphSettle(collective,(void *)1,&graph_error) == SPARK_STATUS_OK && graph_error == 0u && cuda_stub_stream_sync_calls == syncs + 1u,"one read-back settles both the capture state and the error word");
    CHECK(SparkTpDeviceCollectiveEnqueue(collective,&submission,1u) == SPARK_STATUS_OK && cuda_stub_stream_sync_calls == syncs + 1u,"after settling, a stream-ordered round runs without a read-back");
    control->rounds_done = 0u;
    CHECK(SparkTpDeviceCollectiveVerifyDeferred(collective,(void *)1) == SPARK_STATUS_IO_ERROR,"after settling, the round is deferred, not captured: verify expects its completion");
    CHECK(SparkTpDeviceCollectiveEnqueue(collective,&submission,1u) == SPARK_STATUS_OK,"a second deferred round after settling");
    control->rounds_done = 1u;
    CHECK(SparkTpDeviceCollectiveVerifyDeferred(collective,(void *)1) == SPARK_STATUS_OK,"the deferred round after settling verifies");
    control->error_word = 9u;
    CHECK(SparkTpDeviceCollectiveGraphSettle(collective,(void *)1,&graph_error) == SPARK_STATUS_OK && graph_error == 9u,"settle reports the device error word");
    control->error_word = 0u;
}

static void TestDeferredRounds(SparkTpDeviceCollectiveConfig config,void *mesh)
{
    SparkTpDeviceCollective collective = {0};
    SparkTpDeviceCollectiveSubmission submission;
    uint16_t local[256] = {0},output[512] = {0};
    uint32_t syncs,launches,copies;
    SparkTpMeshRoundControl *control;
    memset((uint8_t *)mesh + SPARK_WEIGHTD_MESH_WAIT_ENTRY(0u,0u),0,sizeof(SparkWeightdMeshWaitRequest));
    ((SparkWeightdMeshWaitRequest *)((uint8_t *)mesh + SPARK_WEIGHTD_MESH_WAIT_ENTRY(0u,0u)))->capabilities = SPARK_WEIGHTD_MESH_CAPABILITIES;
    cuda_stub_mesh_hardware_alias = (uint8_t *)mesh + 64u;
    cuda_stub_mesh_hardware_launch_result = 0;
    config.wait_mode = SPARK_TP_DEVICE_COLLECTIVE_WAIT_HARDWARE;
    CHECK(SparkTpDeviceCollectiveCreate(&config,&collective) == SPARK_STATUS_OK && SparkTpDeviceCollectivePrepareReceiveBf16(&collective,mesh,2u,64u,0u,0) == SPARK_STATUS_OK && SparkTpDeviceCollectiveChainKey(&collective,901u) == SPARK_STATUS_OK,"deferred fixture");
    CHECK(SparkTpDeviceCollectiveStreamOrdered(&collective) == 1u,"hardware waits can run stream-ordered rounds");
    TestDeferredSubmission(&submission,local,output);
    submission.flags = 0u;
    CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,1u) == SPARK_STATUS_INVALID_ARGUMENT,"a round without a completion must be stream-ordered");
    submission.flags = SPARK_TP_DEVICE_COLLECTIVE_SUBMISSION_STREAM_ORDERED_COMPLETION;
    submission.completion_function = TestComplete;
    syncs = cuda_stub_stream_sync_calls;
    CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,1u) == SPARK_STATUS_IO_ERROR && cuda_stub_stream_sync_calls == syncs + 1u,"a round with a completion is still read back and checked on the spot");
    submission.completion_function = 0;
    syncs = cuda_stub_stream_sync_calls;
    launches = cuda_stub_mesh_hardware_calls;
    CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,1u) == SPARK_STATUS_OK && cuda_stub_mesh_hardware_calls == launches + 1u && cuda_stub_stream_sync_calls == syncs,"a stream-ordered round launches without synchronizing the stream");
    control = cuda_stub_mesh_hardware_control;
    CHECK(control != 0 && control->rounds_done == 0u,"the first deferred round of a chain resets the round counter");
    if ( control == 0 )
        return;
    control->rounds_done = 1u;
    CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,1u) == SPARK_STATUS_OK && control->rounds_done == 1u,"later deferred rounds keep counting");
    copies = spark_stub_cuda_sync_copy_calls();
    CHECK(SparkTpDeviceCollectiveChainKey(&collective,902u) == SPARK_STATUS_OK && SparkTpDeviceCollectiveVerifyDeferred(&collective,(void *)1) == SPARK_STATUS_OK && cuda_stub_stream_sync_calls == syncs,"a new chain drops the previous chain's deferred count");
    CHECK(spark_stub_cuda_sync_copy_calls() == copies,"a new chain seeds its epoch with copies ordered on the active stream, not synchronous copies that wait for the device");
    TestDeferredVerify(&collective,control);
    CHECK(SparkTpDeviceCollectiveArmCapture(&collective) == SPARK_STATUS_OK && SparkTpDeviceCollectiveEnqueue(&collective,&submission,1u) == SPARK_STATUS_OK && SparkTpDeviceCollectiveDisarmCapture(&collective) == SPARK_STATUS_OK,"a captured round records as before");
    syncs = cuda_stub_stream_sync_calls;
    CHECK(SparkTpDeviceCollectiveVerifyDeferred(&collective,(void *)1) == SPARK_STATUS_OK && cuda_stub_stream_sync_calls == syncs,"captured rounds are not deferred rounds");
    CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,1u) == SPARK_STATUS_OK,"a deferred round is pending");
    control->rounds_done = 5u;
    CHECK(SparkTpDeviceCollectiveArmCapture(&collective) == SPARK_STATUS_OK && SparkTpDeviceCollectiveEnqueue(&collective,&submission,1u) == SPARK_STATUS_OK && control->rounds_done == 5u && SparkTpDeviceCollectiveDisarmCapture(&collective) == SPARK_STATUS_OK,"a captured hardware round records no counter reset: graph replays are checked through the error word");
    control->rounds_done = 1u;
    CHECK(SparkTpDeviceCollectiveVerifyDeferred(&collective,(void *)1) == SPARK_STATUS_OK,"the pending deferred round still verifies");
    TestGraphSettle(&collective,control);
    SparkTpDeviceCollectiveDestroy(&collective);
    config.wait_mode = SPARK_TP_DEVICE_COLLECTIVE_WAIT_SPIN;
    CHECK(SparkTpDeviceCollectiveCreate(&config,&collective) == SPARK_STATUS_OK && SparkTpDeviceCollectivePrepareReceiveBf16(&collective,mesh,2u,64u,0u,0) == SPARK_STATUS_OK,"spin fixture");
    CHECK(SparkTpDeviceCollectiveStreamOrdered(&collective) == 0u && SparkTpDeviceCollectiveEnqueue(&collective,&submission,1u) == SPARK_STATUS_INVALID_ARGUMENT,"spin waits need a completion for every round");
    SparkTpDeviceCollectiveDestroy(&collective);
    cuda_stub_mesh_hardware_alias = 0;
}

static void TestOwnedMesh(SparkTpDeviceCollectiveConfig config)
{
    SparkTpDeviceCollective collective = {0};
    uint32_t before = mock_clients_live;
    CHECK(SparkTpDeviceCollectiveCreate(&config,&collective) == SPARK_STATUS_OK,"dense collective create");
    mock_mesh_map_status = SPARK_STATUS_BUSY;
    CHECK(SparkTpDeviceCollectiveAttachMesh(&collective) == SPARK_STATUS_BUSY,"unwired mesh fails explicitly");
    mock_mesh_map_status = SPARK_STATUS_OK;
    CHECK(SparkTpDeviceCollectiveAttachMesh(&collective) == SPARK_STATUS_OK,"dense collective maps mesh without a weight pack");
    CHECK(SparkTpDeviceCollectiveAttachMesh(&collective) == SPARK_STATUS_DUPLICATE,"duplicate mapping is rejected");
    CHECK(SparkTpDeviceCollectiveChainKey(&collective,42u) == SPARK_STATUS_OK,"fresh dense mesh can start a chain");
    CHECK(SparkTpDeviceCollectiveEndChain(&collective,0) == SPARK_STATUS_OK,"dense mesh chain ends");
    {
        const uint64_t first = SparkTpDeviceCollectiveChainEpoch(&collective);
        const uint64_t past_chain_id = SPARK_TP_DEVICE_COLLECTIVE_CHAIN_ID_MASK + 6u;
        CHECK(first != 0u && SparkTpDeviceCollectiveChainKey(&collective,42u) == SPARK_STATUS_OK &&
            SparkTpDeviceCollectiveChainEpoch(&collective) == first,"the same request keeps its epoch");
        CHECK(SparkTpDeviceCollectiveChainKey(&collective,5000u) == SPARK_STATUS_OK &&
            SparkTpDeviceCollectiveChainEpoch(&collective) == first + 4958u,"a later request's epoch rises by the distance between the requests");
        CHECK(SparkTpDeviceCollectiveChainKey(&collective,4999u) == SPARK_STATUS_INVALID_ARGUMENT &&
            SparkTpDeviceCollectiveChainKey(&collective,42u) == SPARK_STATUS_INVALID_ARGUMENT &&
            SparkTpDeviceCollectiveChainEpoch(&collective) == first + 4958u,"an earlier request is refused and the epoch stays, as when a client restarts its numbering");
        CHECK(SparkTpDeviceCollectiveChainKey(&collective,5001u) == SPARK_STATUS_OK &&
            SparkTpDeviceCollectiveChainEpoch(&collective) == first + 4959u,"the collective serves the next rising request after a refusal");
        CHECK(SparkTpDeviceCollectiveChainKey(&collective,past_chain_id) == SPARK_STATUS_OK &&
            SparkTpDeviceCollectiveChainEpoch(&collective) == first + past_chain_id - 42u,"the epoch keeps rising past the 24 bits of a chain identity");
        CHECK(SparkTpDeviceCollectiveChainKey(&collective,SPARK_TP_DEVICE_COLLECTIVE_REQUEST_ID_MAX + 1u) == SPARK_STATUS_INVALID_ARGUMENT &&
            SparkTpDeviceCollectiveChainEpoch(&collective) == first + past_chain_id - 42u,"a request past the epoch range is refused");
        CHECK(SparkTpDeviceCollectiveChainKey(&collective,SPARK_TP_DEVICE_COLLECTIVE_REQUEST_ID_MAX) == SPARK_STATUS_OK &&
            SparkTpDeviceCollectiveChainEpoch(&collective) <= UINT64_C(0xffffffff) &&
            SparkTpDeviceCollectiveChainEpoch(&collective) > first + past_chain_id - 42u,"the last request of the range maps to an epoch of 32 bits");
        CHECK(SparkTpDeviceCollectiveEndChain(&collective,0) == SPARK_STATUS_OK,"dense mesh chain ends after the range checks");
    }
    SparkTpDeviceCollectiveDestroy(&collective);
    CHECK(collective.implementation == 0 && mock_clients_live == before,"mapping owner and lane released");
    errno = 0;
    CHECK(msync(mock_owned_mapping,(size_t)sysconf(_SC_PAGESIZE),MS_SYNC) == -1 && errno == ENOMEM,"owned mesh mapping unmapped after destroy");
}

static void TestSharedLanes(SparkTpDeviceCollectiveConfig config,void *mesh)
{
    SparkTpDeviceCollective first = {0},second = {0},rejected = {0};
    SparkWeightdClient *owner = 0;
    uint32_t lane,live = mock_clients_live;
    SparkWeightdMeshTopology topology;
    CHECK(SparkTpDeviceCollectiveMeshTopology(config.tp_rank,config.tp_degree,config.mesh_ranks,&topology) == SPARK_STATUS_OK,"paired topology");
    uint64_t bands = mock_lane_mask[0];
    config.collective_identifier = 1u;
    CHECK(SparkTpDeviceCollectiveCreate(&config,&first) == SPARK_STATUS_OK,
        "first model reserves a common lane");
    config.collective_identifier = 17u;
    CHECK(SparkTpDeviceCollectiveCreate(&config,&second) == SPARK_STATUS_OK,
        "second model with modulo-colliding identifier reserves separate lane");
    CHECK(__builtin_popcountll(mock_lane_mask[0] ^ bands) == 2,
        "logical identifiers do not choose or alias physical bands");
    SparkTpDeviceCollectiveDestroy(&first);
    SparkTpDeviceCollectiveDestroy(&second);
    CHECK(mock_clients_live == live && mock_lane_mask[0] == bands,
        "owned collective teardown releases exactly its reservations");
    mock_lane_status = SPARK_STATUS_NO_LANE;
    CHECK(SparkTpDeviceCollectiveCreate(&config,&rejected) == SPARK_STATUS_NO_LANE &&
        rejected.implementation == 0 && mock_clients_live == live,
        "reservation rejection rolls back common create client");
    mock_lane_status = SPARK_STATUS_OK;
    config.mesh_lane = SPARK_WEIGHTD_MESH_MAX_LANES;
    CHECK(SparkTpDeviceCollectiveCreate(&config,&rejected) == SPARK_STATUS_INVALID_ARGUMENT &&
        rejected.implementation == 0 && mock_clients_live == live,
        "a configured lane beyond the mesh fails without a leaked client");
    config.mesh_lane = SPARK_WEIGHTD_LANE_NONE;
    config.weightd_socket_path = 0;
    CHECK(SparkTpDeviceCollectiveCreate(&config,&rejected) == SPARK_STATUS_INVALID_ARGUMENT &&
        rejected.implementation == 0 && mock_clients_live == live,
        "a configuration without a weightd socket is refused");
    config.weightd_socket_path = "/tmp/tp_collective_mock.sock";
    config.mesh_ranks[1] = config.mesh_ranks[0];
    CHECK(SparkTpDeviceCollectiveCreate(&config,&rejected) == SPARK_STATUS_INVALID_ARGUMENT &&
        rejected.implementation == 0 && mock_clients_live == live,
        "a rank map naming one physical rank twice is refused");
    config.mesh_ranks[1] = 1u;
    CHECK(SparkWeightdClientConnect("fixture",&owner,0) == SPARK_STATUS_OK &&
        SparkWeightdClientLaneAcquire(owner,SPARK_WEIGHTD_MESH_MAX_LANES - 1u,&topology,&lane,1u) == SPARK_STATUS_OK,
        "paired owner reserves explicit lane");
    config.mesh_lane_client = owner;
    config.mesh_band_index = 0u;
    CHECK(SparkTpDeviceCollectiveCreate(&config,&first) == SPARK_STATUS_OK,
        "borrowed main band binds owner reservation");
    CHECK(SparkTpDeviceCollectiveCreate(&config,&rejected) == SPARK_STATUS_DUPLICATE &&
        rejected.implementation == 0 && ((uint64_t *)owner)[3] == 1u,
        "borrowed duplicate band cannot overwrite main ownership");
    config.mesh_band_index = 1u;
    CHECK(SparkTpDeviceCollectiveCreate(&config,&second) == SPARK_STATUS_OK &&
        ((uint64_t *)owner)[3] == 3u,"borrowed HC uses the other band");
    CHECK(SparkTpDeviceCollectivePrepareReceiveBf16(&first,mesh,0u,0u,0u,0) == SPARK_STATUS_OK &&
        SparkTpDeviceCollectiveChainKey(&first,912u) == SPARK_STATUS_OK,
        "borrowed owner begins a stream interval");
    CHECK(SparkTpDeviceCollectiveArmCapture(&first) == SPARK_STATUS_OK &&
        SparkTpDeviceCollectiveGraphPreLaunch(&first,(void *)1) == SPARK_STATUS_OK,
        "borrowed stream ownership is recorded");
    cuda_stub_stream_query_result = cudaErrorNotReady;
    SparkTpDeviceCollectiveDestroy(&first);
    CHECK(first.implementation == 0 && ((uint64_t *)owner)[3] == 2u,
        "busy destroy synchronizes stream and releases destroyed band claim");
    cuda_stub_stream_query_result = cudaSuccess;
    SparkTpDeviceCollectiveDestroy(&first);
    CHECK(first.implementation == 0 && ((uint64_t *)owner)[3] == 2u &&
        (mock_lane_mask[0] & (UINT64_C(1) << (SPARK_WEIGHTD_MESH_MAX_LANES - 1u))) != 0u,
        "main destroy leaves HC and parent lane reservation alive");
    mock_lane_unbind_fail = 1u;
    SparkTpDeviceCollectiveDestroy(&second);
    mock_lane_unbind_fail = 0u;
    CHECK(second.implementation == 0,
        "failed lane unbind still completes unconditional collective teardown");
    (void)SparkWeightdClientLaneUnbind(owner,1u);
    CHECK(((uint64_t *)owner)[3] == 0u && (mock_lane_mask[0] & (UINT64_C(1) << (SPARK_WEIGHTD_MESH_MAX_LANES - 1u))) != 0u,
        "last borrowed destroy leaves reservation with its explicit owner");
    mock_server = 1u;
    CHECK(SparkTpDeviceCollectiveCreate(&config,&rejected) == SPARK_STATUS_INVALID_ARGUMENT &&
        rejected.implementation == 0,"borrowed lane from another daemon is rejected");
    mock_server = 0u;
    SparkWeightdClientClose(owner);
    CHECK(mock_clients_live == live && mock_lane_mask[0] == bands,
        "paired owner closes after both borrowed collectives release");
}

static void TestFastB1CollectiveHostPaths(SparkTpDeviceCollectiveConfig config,void *mesh)
{
    SparkTpDeviceCollective collective;
    SparkTpDeviceCollectiveSubmission submission;
    SparkTpDeviceCollectiveHardwareTiming timing;
    SparkTpMeshRoundControl *control;
    uint16_t local[256] = {0},output[512] = {0};
    uint64_t graph_error = 5u;
    uint32_t syncs;
    if ( PairCollective(config,mesh,4u,0u,2u,64u,SPARK_TP_DEVICE_COLLECTIVE_WAIT_HARDWARE,&collective) == 0u )
    {
        CHECK(0,"fast B1 collective setup");
        return;
    }
    TestDeferredSubmission(&submission,local,output);
    submission.active_sequence_count = 1u;
    submission.logical_sequence_count = 1u;
    submission.row_elements = 64u;
    CHECK(SparkTpDeviceCollectiveChainKeyQueue(&collective,8800u,(void *)1) == SPARK_STATUS_OK,
        "chain key queue seeds epoch on the execution stream");
    CHECK(SparkTpDeviceCollectiveArmCapture(&collective) == SPARK_STATUS_OK,
        "arm capture for pair-only streak checks");
    CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_GATHER) == SPARK_STATUS_OK &&
        (cuda_stub_mesh_hardware_slice_routes & SPARK_TP_MESH_ROUTES_PAIR) != 0u &&
        (cuda_stub_mesh_hardware_slice_routes & SPARK_TP_MESH_ROUTES_PAIR_ONLY) != 0u,
        "first pair gather sets pair-only route");
    CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_GATHER) == SPARK_STATUS_OK &&
        (cuda_stub_mesh_hardware_slice_routes & SPARK_TP_MESH_ROUTES_PAIR) != 0u &&
        (cuda_stub_mesh_hardware_slice_routes & SPARK_TP_MESH_ROUTES_PAIR_ONLY) == 0u,
        "second consecutive pair gather falls back to full-cluster barrier");
    CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_GATHER) == SPARK_STATUS_OK &&
        (cuda_stub_mesh_hardware_slice_routes & SPARK_TP_MESH_ROUTES_PAIR_ONLY) != 0u,
        "third pair gather re-enables pair-only after full-cluster sync");
    CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16) == SPARK_STATUS_OK,
        "full-cluster allreduce resets pair-only streak");
    CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_GATHER) == SPARK_STATUS_OK &&
        (cuda_stub_mesh_hardware_slice_routes & SPARK_TP_MESH_ROUTES_PAIR_ONLY) != 0u,
        "pair gather after allreduce gets pair-only route");
    control = (SparkTpMeshRoundControl *)cuda_stub_mesh_hardware_control;
    CHECK(control != 0,"fast B1 collective has control record");
    if ( control != 0 )
    {
        control->cancel_expected = 999u;
        CHECK(SparkTpDeviceCollectiveGraphCancelSeed(&collective,(void *)1) == SPARK_STATUS_OK &&
            control->cancel_expected == 999u,
            "unchanged cancel state skips redundant cancel seed copy");
        SparkTpDeviceCollectiveBroadcastCancel(&collective);
        CHECK(SparkTpDeviceCollectiveGraphCancelSeed(&collective,(void *)1) == SPARK_STATUS_OK &&
            control->cancel_expected != 999u,
            "cancel epoch change re-seeds device cancel expected word");
        control->seq = 77u;
        control->error_word = 0u;
        control->source_wait_ns = 11u;
        control->peer_wait_ns = 22u;
        control->copy_ns = 33u;
        control->combine_ns = 44u;
        control->first_arrival_ns = 55u;
        syncs = cuda_stub_stream_sync_calls;
        CHECK(SparkTpDeviceCollectiveGraphSettleBegin(&collective,(void *)1) == SPARK_STATUS_OK &&
            SparkTpDeviceCollectiveGraphSettleFinish(&collective,&graph_error) == SPARK_STATUS_OK &&
            graph_error == 0u && cuda_stub_stream_sync_calls == syncs,
            "split graph settle reads control without adding a second stream sync");
        control->combine_ns = 9999u;
        cuda_stub_stream_query_result = cudaErrorNotReady;
        CHECK(SparkTpDeviceCollectiveHardwareStats(&collective,&timing) == SPARK_STATUS_BUSY,
            "cached hardware stats still refuse an active stream");
        cuda_stub_stream_query_result = cudaSuccess;
        memset(&timing,0,sizeof(timing));
        CHECK(SparkTpDeviceCollectiveHardwareStats(&collective,&timing) == SPARK_STATUS_OK &&
            timing.source_wait_ns == 11u && timing.peer_wait_ns == 22u &&
            timing.copy_ns == 33u && timing.combine_ns == 44u && timing.first_arrival_ns == 55u,
            "hardware stats after graph settle reuse cached round control snapshot");
    }
    SparkTpDeviceCollectiveDestroy(&collective);
    if ( PairCollective(config,mesh,4u,0u,2u,64u,SPARK_TP_DEVICE_COLLECTIVE_WAIT_HARDWARE,&collective) != 0u )
    {
        TestDeferredSubmission(&submission,local,output);
        submission.active_sequence_count = 1u;
        submission.logical_sequence_count = 1u;
        submission.row_elements = 64u;
        submission.cuda_stream = (void *)2;
        CHECK(SparkTpDeviceCollectiveChainKeyQueue(&collective,8801u,(void *)1) == SPARK_STATUS_OK,
            "fresh collective queues chain seed on stream 1");
        syncs = cuda_stub_stream_sync_calls;
        cuda_stub_stream_query_result = cudaErrorNotReady;
        CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER) == SPARK_STATUS_OK &&
            cuda_stub_stream_sync_calls == syncs + 1u &&
            cuda_stub_mesh_hardware_control != 0 &&
            ((const SparkTpMeshRoundControl *)cuda_stub_mesh_hardware_control)->epoch == SparkTpDeviceCollectiveChainEpoch(&collective),
            "first gather on stream 2 synchronizes queued chain seed on stream 1 and observes seeded epoch");
        cuda_stub_stream_query_result = cudaSuccess;
        CHECK(SparkTpDeviceCollectiveEndChain(&collective,(void *)2) == SPARK_STATUS_OK,
            "end chain clears active stream");
        CHECK(SparkTpDeviceCollectiveChainKeyQueue(&collective,8802u,(void *)1) == SPARK_STATUS_OK,
            "post-EndChain queued seed sets active stream 1");
        submission.cuda_stream = (void *)1;
        syncs = cuda_stub_stream_sync_calls;
        cuda_stub_stream_query_result = cudaErrorNotReady;
        CHECK(SparkTpDeviceCollectiveEnqueue(&collective,&submission,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER) == SPARK_STATUS_OK &&
            cuda_stub_stream_sync_calls == syncs,
            "same-stream gather after queued seed adds no stream sync");
        cuda_stub_stream_query_result = cudaSuccess;
        SparkTpDeviceCollectiveDestroy(&collective);
    }
}

int main(void)
{
	SparkTpDeviceCollectiveConfig config;
	TestTopologySlice();
	SparkTpDeviceCollective collective;
	SparkStatus status;
	void *mesh_buffer;
	void *device_scratch;
	uint8_t *peer_tails;

	cuda_stub_mesh_publish_calls = 0u;
	cuda_stub_mesh_publish_null_seq_cell = 0u;
	cuda_stub_mesh_publish_null_epoch_cell = 0u;
	mock_combine_calls = 0u;

	mesh_buffer = calloc(1u, (size_t)SPARK_WEIGHTD_MESH_REGION_BYTES);
	if ( mesh_buffer == 0 )
	{
		fprintf(stderr,"mesh buffer alloc failed\n");
		return(1);
	}

	memset(&config,0,sizeof(config));
	config.abi_version = SPARK_TP_DEVICE_COLLECTIVE_ABI_VERSION;
	config.backend_kind = SPARK_TP_DEVICE_COLLECTIVE_BACKEND_HIDDEN_TRANSPORT;
	config.tp_degree = 2u;
	config.tp_rank = 0u;
	config.local_hidden_dimension = 64u;
	config.max_active_sequence_count = 4096u;
	config.connect_timeout_milli = 1000u;
	config.operation_timeout_milli = 2000u;
	config.weightd_socket_path = "/tmp/tp_collective_mock.sock";
	config.mesh_lane = SPARK_WEIGHTD_LANE_NONE;
	for ( uint32_t rank = 0u; rank < SPARK_TP_DEVICE_COLLECTIVE_MAX_DEGREE; rank++ )
		config.mesh_ranks[rank] = rank;
	config.combine_bf16_function = TestCombineBf16;
	config.combine_fused_bf16_function = TestCombineFusedBf16;
	config.combine_u64_max_function = TestCombineU64Max;

	memset(&collective,0,sizeof(collective));
	status = SparkTpDeviceCollectiveCreate(&config, &collective);
	CHECK(status == SPARK_STATUS_OK, "create");

	cudaMalloc(&device_scratch, 4096u);
	status = SparkTpDeviceCollectivePrepareReceiveBf16(&collective, mesh_buffer, 2u, 64u, 0u, 0);
	if ( status != SPARK_STATUS_OK )
		fprintf(stderr,"prepare status=%d\n",(int)status);
	CHECK(status == SPARK_STATUS_OK, "prepare receive");

	peer_tails = (uint8_t *)mesh_buffer + (1u * SPARK_WEIGHTD_MESH_SLOTS_PER_RANK) * SPARK_WEIGHTD_MESH_SLOT_BYTES;

	{
		SparkTpDeviceCollectiveSubmission submission;
		memset(&submission,0,sizeof(submission));
		submission.abi_version = SPARK_TP_DEVICE_COLLECTIVE_ABI_VERSION;
		submission.descriptor_bytes = sizeof(submission);
		submission.slot_index = 0u;
		submission.active_sequence_count = 2u;
		submission.logical_sequence_count = 1u;
		submission.ordinal = 1u;
		submission.local_device = device_scratch;
		submission.full_device = device_scratch;
		submission.cuda_stream = (void *)0x1;
		submission.completion_function = TestComplete;

		status = SparkTpDeviceCollectiveEnqueue(&collective, &submission,
			SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16);
		CHECK( cuda_stub_mesh_publish_calls >= 1u, "eager round publishes (kernel publish ran)");
		CHECK( cuda_stub_mesh_publish_null_seq_cell == 0u, "eager publish had a live seq_cell (no NULL atomic)");
		CHECK( cuda_stub_mesh_publish_null_epoch_cell == 0u, "eager publish had a live epoch_cell");
	}

	(void)peer_tails;

	{
		SparkTpDeviceCollective peer;
		SparkTpDeviceCollectiveConfig peer_config = config;
		peer_config.tp_rank = 1u;
		peer_config.operation_timeout_milli = 10000u;
		memset(&peer,0,sizeof(peer));
		mock_server = 1u;
		status = SparkTpDeviceCollectiveCreate(&peer_config, &peer);
		mock_server = 0u;
		CHECK(status == SPARK_STATUS_OK, "peer create");
		if ( status == SPARK_STATUS_OK )
		{
			uint64_t started;
			status = SparkTpDeviceCollectivePrepareReceiveBf16(&peer, mesh_buffer, 2u, 64u, 0u, 0);
			CHECK(status == SPARK_STATUS_OK, "peer prepare receive");
			started = TestNowNs();
			CHECK(SparkTpDeviceCollectiveChainKey(&peer, 4242u) == SPARK_STATUS_OK &&
				TestNowNs() - started < 1000000000ull,
				"a peer keys its chain at once, without waiting for rank 0");
			CHECK(SparkTpDeviceCollectiveChainKey(&collective, 4242u) == SPARK_STATUS_OK &&
				SparkTpDeviceCollectiveChainEpoch(&peer) == SparkTpDeviceCollectiveChainEpoch(&collective),
				"rank 0 and a peer derive one epoch from one request");
			CHECK(SparkTpDeviceCollectiveChainKey(&peer, 4243u) == SPARK_STATUS_OK &&
				SparkTpDeviceCollectiveChainEpoch(&peer) != SparkTpDeviceCollectiveChainEpoch(&collective),
				"the next request derives a new epoch");
			SparkTpDeviceCollectiveDestroy(&peer);
		}
	}

	SparkTpDeviceCollectiveDestroy(&collective);
	TestHardwareDispatch(config,mesh_buffer);
	TestPeerRoutes(config,mesh_buffer);
	TestPairAllReduce(config,mesh_buffer);
	TestSpinSingleSequenceWave(config,mesh_buffer);
	TestDeferredRounds(config,mesh_buffer);
	TestFastB1CollectiveHostPaths(config,mesh_buffer);
	TestSharedLanes(config,mesh_buffer);
	TestOwnedMesh(config);
	TestRestartEpoch(config,mesh_buffer);
	free(mesh_buffer);

	fprintf(stderr,"%s: %u checks, %u failures (publish=%u combine=%u)\n",
		"test_tp_device_collective_mock", test_checks, test_failures,
		cuda_stub_mesh_publish_calls, mock_combine_calls);
	return( test_failures != 0u ? 1 : 0 );
}
