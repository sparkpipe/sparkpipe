#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "fixtures/model_resident_deployment_fixture.h"
#include "mock_model_resident_client.h"
#include "sparkpipe/spark_model_pipeline_client.h"
#include "sparkpipe/spark_model_resident_deployment.h"

#ifndef TEST_MODEL_SERVING_ADAPTER_PATH
#define TEST_MODEL_SERVING_ADAPTER_PATH ""
#endif
#ifndef TEST_MODEL_RESIDENT_TRANSPORT_PATH
#define TEST_MODEL_RESIDENT_TRANSPORT_PATH ""
#endif

#define TEST_RANKS 3u
#define TEST_MAX_SEQ 4u
#define TEST_MAX_ROWS 8u

static uint32_t test_failures;
static uint32_t test_checks;

#define CHECK(cond, name) do { \
		test_checks++; \
		if ( !(cond) ) { \
			test_failures++; \
			fprintf(stderr,"FAIL %s:%d %s\n",__FILE__,__LINE__,name); \
		} \
	} while (0)

typedef struct TestCallbackState
{
	uint32_t result_count;
	uint32_t completion_count;
	uint32_t stage_completion_count;
	SparkStatus last_result_status;
	SparkStatus last_completion_status;
	uint64_t last_submission_id;
	uint32_t last_token_count;
} TestCallbackState;

static void TestSubmitResult(void *context, uint64_t submission_id, SparkStatus status)
{
	TestCallbackState *s = (TestCallbackState *)context;
	s->result_count++;
	s->last_result_status = status;
	s->last_submission_id = submission_id;
}

static void TestCompletion(void *context, const SparkModelServingCompletion *completion)
{
	TestCallbackState *s = (TestCallbackState *)context;
	s->completion_count++;
	s->last_completion_status = (SparkStatus)completion->status;
	s->last_token_count = completion->token_count;
}

static void TestStageCompletion(void *context, const SparkModelPipelineStageCompletion *stage_completion)
{
	TestCallbackState *s = (TestCallbackState *)context;
	(void)stage_completion;
	s->stage_completion_count++;
}

static const char *const TestTransportHosts[TEST_RANKS] =
{
	"mock-stage-a","mock-stage-b","mock-stage-c"
};

static void TestBuildDeployment(SparkModelResidentDeployment *deployment, const char *path, const char *runtime_root)
{
	TestModelResidentDeploymentFixture fixture;
	const char *runtime_roots[TEST_RANKS];
	uint32_t stage_indices[TEST_RANKS];
	SparkModelResidentEndpoint endpoints[TEST_RANKS];
	uint32_t rank;
	for (rank=0u; rank<TEST_RANKS; rank++)
	{
		runtime_roots[rank] = runtime_root;
		stage_indices[rank] = rank;
		memset(&endpoints[rank],0,sizeof(endpoints[rank]));
		endpoints[rank].abi_version = SPARK_MODEL_RESIDENT_ENDPOINT_ABI_VERSION;
		endpoints[rank].descriptor_bytes = SPARK_MODEL_RESIDENT_ENDPOINT_BYTES;
		endpoints[rank].kind = SPARK_MODEL_RESIDENT_ENDPOINT_KIND_TCP;
		endpoints[rank].tcp_host = TestTransportHosts[rank];
		endpoints[rank].tcp_port = (uint32_t)(59000u + rank);
	}
	memset(&fixture,0,sizeof(fixture));
	fixture.adapter_shared_object_path = TEST_MODEL_SERVING_ADAPTER_PATH;
	fixture.driver_shared_object_path = TEST_MODEL_SERVING_ADAPTER_PATH;
	fixture.driver_program_name = "resident_decode";
	fixture.transport_shared_object_path = TEST_MODEL_RESIDENT_TRANSPORT_PATH;
	fixture.transport_mode = "host-rdma";
	fixture.node_target = "test.model.serving.target";
	fixture.adapter_configuration_path = "tests/fixtures/model_serving_adapter_config.json";
	fixture.runtime_roots = runtime_roots;
	fixture.transport_hosts = TestTransportHosts;
	fixture.stage_indices = stage_indices;
	fixture.control_endpoints = endpoints;
	fixture.runtime_limits.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	fixture.runtime_limits.descriptor_bytes = SPARK_MODEL_SERVING_RUNTIME_LIMITS_BYTES;
	fixture.runtime_limits.max_inflight_submission_count = 4u;
	fixture.runtime_limits.max_active_sequence_count = 4u;
	fixture.runtime_limits.max_input_row_count = 8u;
	fixture.runtime_limits.resident_sequence_capacity = 32u;
	fixture.runtime_limits.kv_logical_page_capacity = 256u;
	fixture.runtime_limits.kv_physical_page_capacity = 256u;
	fixture.runtime_limits.output_vocabulary = TEST_MODEL_RESIDENT_OUTPUT_VOCABULARY;
	fixture.control_port_base = 59000u;
	fixture.node_count = TEST_RANKS;
	fixture.coordinator_rank_index = 0u;
	assert(TestModelResidentDeploymentWrite(path,&fixture) == 0);
	assert(SparkModelResidentDeploymentLoad(path,deployment) == SPARK_STATUS_OK);
}

static void TestBuildSubmission(SparkModelServingSubmission *submission, SparkModelServingLane *lanes, uint64_t submission_id)
{
	uint32_t slot_base = (uint32_t)((submission_id * 2u) % 28u);
	uint64_t sequence_id = 100u + submission_id;
	static uint32_t token_ids[2];
	static uint32_t row_lane_indices[2];
	static uint64_t row_positions[2];
	static uint64_t row_sequence_ids[2];
	memset(lanes,0,2u * sizeof(lanes[0]));
	lanes[0].request_id = 900u + submission_id;
	lanes[0].request_generation = 1u;
	lanes[0].step_generation = submission_id + 3000u;
	lanes[0].sequence_id = sequence_id;
	lanes[0].resident_sequence_slot = slot_base;
	lanes[0].flags = SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN;
	lanes[1].request_id = 901u + submission_id;
	lanes[1].request_generation = 1u;
	lanes[1].step_generation = submission_id + 3000u;
	lanes[1].sequence_id = sequence_id + 1u;
	lanes[1].resident_sequence_slot = slot_base + 1u;
	lanes[1].flags = SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN;
	token_ids[0] = 11u;
	token_ids[1] = 12u;
	row_lane_indices[0] = 0u;
	row_lane_indices[1] = 1u;
	row_positions[0] = 0u;
	row_positions[1] = 0u;
	row_sequence_ids[0] = sequence_id;
	row_sequence_ids[1] = sequence_id + 1u;
	memset(submission,0,sizeof(*submission));
	submission->abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	submission->descriptor_bytes = SPARK_MODEL_SERVING_SUBMISSION_BYTES;
	submission->work_kind = SPARK_MODEL_SERVING_WORK_KIND_DECODE;
	submission->tokens_per_sequence = 1u;
	submission->submission_id = submission_id;
	submission->request_id = 900u + submission_id;
	submission->sequence_id = sequence_id;
	submission->control_generation = 1u;
	submission->transaction_id = submission_id + 1000u;
	submission->dispatch_generation = 1u;
	submission->request_generation = 1u;
	submission->step_generation = submission_id + 3000u;
	submission->residency.word0 = submission_id;
	submission->residency.word1 = submission_id + 100u;
	submission->residency.generation = submission_id + 200u;
	submission->residency.owner = 1u;
	submission->active_sequence_count = 2u;
	submission->new_token_count = 2u;
	submission->lane_count = 2u;
	submission->row_count = 2u;
	submission->token_count = 2u;
	submission->lanes = lanes;
	submission->token_ids = token_ids;
	submission->row_lane_indices = row_lane_indices;
	submission->row_positions = row_positions;
	submission->row_sequence_ids = row_sequence_ids;
}

static void TestFireAllRanksResult(uint64_t submission_id, SparkStatus status)
{
	uint32_t rank;
	for (rank=0u; rank<TEST_RANKS; rank++)
		MockResidentClientFireResult(rank, submission_id, status);
}

static void TestFireAllRanksDecision(uint64_t submission_id, uint32_t decision_kind)
{
	uint32_t rank;
	for (rank=0u; rank<TEST_RANKS; rank++)
		MockResidentClientFireDecision(rank, submission_id, decision_kind, SPARK_STATUS_OK);
}

static void TestFireAllRanksCompletion(uint64_t submission_id, SparkStatus status, const TestCallbackState *cb)
{
	SparkModelServingCompletion completion;
	uint32_t rank;
	memset(&completion,0,sizeof(completion));
	completion.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	completion.descriptor_bytes = SPARK_MODEL_SERVING_COMPLETION_BYTES;
	completion.status = (uint32_t)status;
	completion.submission_id = submission_id;
	completion.request_id = 900u + submission_id;
	completion.sequence_id = 100u + submission_id;
	completion.control_generation = 1u;
	completion.transaction_id = submission_id + 1000u;
	completion.dispatch_generation = 1u;
	completion.request_generation = 1u;
	completion.step_generation = submission_id + 3000u;
	completion.residency.word0 = submission_id;
	completion.residency.word1 = submission_id + 100u;
	completion.residency.generation = submission_id + 200u;
	completion.residency.owner = 1u;
	(void)cb;
	for (rank=0u; rank<TEST_RANKS; rank++)
	{
		if ( rank == TEST_RANKS - 1u )
		{
			completion.token_count = 2u;
			completion.tokens_per_sequence = 1u;
			completion.completion_flags = SPARK_MODEL_SERVING_COMPLETION_FLAG_TOKEN_IDS;
		}
		MockResidentClientFireCompletion(rank, &completion);
	}
}

static void TestLeaseSubmission(SparkModelServingSubmission *submission, SparkModelServingLane *lanes, uint64_t submission_id, uint64_t position, uint64_t step_generation)
{
	static uint32_t token_ids[2] = {11u,12u};
	static uint32_t row_lane_indices[2] = {0u,1u};
	static uint64_t row_positions[2];
	static uint64_t row_sequence_ids[2] = {700u,701u};
	uint32_t lane;
	memset(lanes,0,2u * sizeof(lanes[0]));
	for (lane=0u; lane<2u; lane++)
	{
		lanes[lane].request_id = 7000u + lane;
		lanes[lane].request_generation = 1u;
		lanes[lane].step_generation = step_generation;
		lanes[lane].sequence_id = 700u + lane;
		lanes[lane].resident_sequence_slot = 20u + lane;
		lanes[lane].sequence_position = position;
		lanes[lane].context_token_count = position + 1u;
		lanes[lane].flags = SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN;
		row_positions[lane] = position;
	}
	memset(submission,0,sizeof(*submission));
	submission->abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	submission->descriptor_bytes = SPARK_MODEL_SERVING_SUBMISSION_BYTES;
	submission->work_kind = SPARK_MODEL_SERVING_WORK_KIND_DECODE;
	submission->tokens_per_sequence = 1u;
	submission->submission_id = submission_id;
	submission->request_id = 7000u;
	submission->sequence_id = 700u;
	submission->sequence_position = position;
	submission->control_generation = 1u;
	submission->transaction_id = submission_id + 1000u;
	submission->dispatch_generation = 1u;
	submission->request_generation = 1u;
	submission->step_generation = step_generation;
	submission->residency.word0 = submission_id;
	submission->residency.word1 = submission_id + 100u;
	submission->residency.generation = submission_id + 200u;
	submission->residency.owner = 1u;
	submission->active_sequence_count = 2u;
	submission->new_token_count = 2u;
	submission->lane_count = 2u;
	submission->row_count = 2u;
	submission->token_count = 2u;
	submission->lanes = lanes;
	submission->token_ids = token_ids;
	submission->row_lane_indices = row_lane_indices;
	submission->row_positions = row_positions;
	submission->row_sequence_ids = row_sequence_ids;
}

static void TestLeaseCompletion(const SparkModelServingSubmission *submission, SparkStatus status)
{
	SparkModelServingCompletion completion;
	uint32_t rank;
	memset(&completion,0,sizeof(completion));
	completion.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	completion.descriptor_bytes = SPARK_MODEL_SERVING_COMPLETION_BYTES;
	completion.status = (uint32_t)status;
	completion.submission_id = submission->submission_id;
	completion.request_id = submission->request_id;
	completion.sequence_id = submission->sequence_id;
	completion.sequence_position = submission->sequence_position;
	completion.control_generation = submission->control_generation;
	completion.transaction_id = submission->transaction_id;
	completion.dispatch_generation = submission->dispatch_generation;
	completion.request_generation = submission->request_generation;
	completion.step_generation = submission->step_generation;
	completion.residency = submission->residency;
	for (rank=0u; rank<TEST_RANKS; rank++)
	{
		if ( rank == TEST_RANKS - 1u && status == SPARK_STATUS_OK )
		{
			completion.token_count = 2u;
			completion.tokens_per_sequence = 1u;
			completion.completion_flags = SPARK_MODEL_SERVING_COMPLETION_FLAG_TOKEN_IDS;
		}
		MockResidentClientFireCompletion(rank, &completion);
	}
}

static void TestFailedStepDropsLeases(SparkModelPipelineClient *pipeline, const TestCallbackState *cb)
{
	SparkModelServingSubmission submission;
	SparkModelServingLane lanes[2];
	uint32_t prepares,continues,completions;
	TestLeaseSubmission(&submission,lanes,50u,5u,6000u);
	prepares = MockResidentClientCalls(0u,MOCK_CALL_PREPARE);
	CHECK(SparkModelPipelineClientSubmit(pipeline,&submission) == SPARK_STATUS_OK &&
		MockResidentClientCalls(0u,MOCK_CALL_PREPARE) == prepares + 1u,"leases: the first step prepares");
	TestFireAllRanksResult(50u,SPARK_STATUS_OK);
	TestFireAllRanksDecision(50u,SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT);
	completions = cb->completion_count;
	TestLeaseCompletion(&submission,SPARK_STATUS_OK);
	CHECK(cb->completion_count == completions + 1u && cb->last_completion_status == SPARK_STATUS_OK,"leases: the first step completes and leases its lanes");
	TestLeaseSubmission(&submission,lanes,51u,6u,6001u);
	continues = MockResidentClientCalls(0u,MOCK_CALL_CONTINUE);
	CHECK(SparkModelPipelineClientSubmit(pipeline,&submission) == SPARK_STATUS_OK &&
		MockResidentClientCalls(0u,MOCK_CALL_CONTINUE) == continues + 1u,"leases: the next step continues on the lease");
	TestFireAllRanksResult(51u,SPARK_STATUS_OK);
	completions = cb->completion_count;
	TestLeaseCompletion(&submission,SPARK_STATUS_IO_ERROR);
	CHECK(cb->completion_count == completions + 1u && cb->last_completion_status == SPARK_STATUS_IO_ERROR,"leases: the continued step fails");
	TestLeaseSubmission(&submission,lanes,52u,6u,6002u);
	prepares = MockResidentClientCalls(0u,MOCK_CALL_PREPARE);
	continues = MockResidentClientCalls(0u,MOCK_CALL_CONTINUE);
	CHECK(SparkModelPipelineClientSubmit(pipeline,&submission) == SPARK_STATUS_OK,"leases: the retry is accepted");
	CHECK(MockResidentClientCalls(0u,MOCK_CALL_CONTINUE) == continues && MockResidentClientCalls(0u,MOCK_CALL_PREPARE) == prepares + 1u,
		"leases: the retry of a failed step prepares instead of continuing on state the failure may have changed");
	TestFireAllRanksResult(52u,SPARK_STATUS_OK);
	TestFireAllRanksDecision(52u,SPARK_MODEL_RESIDENT_IPC_DECISION_ABORT);
}

static void TestLeaseLanes(SparkModelPipelineClient *pipeline, const TestCallbackState *cb, uint64_t submission_id, uint64_t position, uint64_t step_generation)
{
	SparkModelServingSubmission submission;
	SparkModelServingLane lanes[2];
	uint32_t completions;
	TestLeaseSubmission(&submission,lanes,submission_id,position,step_generation);
	CHECK(SparkModelPipelineClientSubmit(pipeline,&submission) == SPARK_STATUS_OK,"refused continuation: the leasing step is accepted");
	TestFireAllRanksResult(submission_id,SPARK_STATUS_OK);
	TestFireAllRanksDecision(submission_id,SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT);
	completions = cb->completion_count;
	TestLeaseCompletion(&submission,SPARK_STATUS_OK);
	CHECK(cb->completion_count == completions + 1u && cb->last_completion_status == SPARK_STATUS_OK,"refused continuation: the leasing step completes");
}

static void TestRefusedContinuationIsContained(SparkModelPipelineClient *pipeline, const TestCallbackState *cb)
{
	SparkModelServingSubmission submission,other;
	SparkModelServingLane lanes[2],other_lanes[2];
	SparkModelPipelineClientView view;
	uint32_t prepares,continues,completions,results,rank,active;
	TestLeaseLanes(pipeline,cb,60u,10u,6100u);
	TestBuildSubmission(&other,other_lanes,61u);
	CHECK(SparkModelPipelineClientSubmit(pipeline,&other) == SPARK_STATUS_OK,"refused continuation: an unrelated step is in flight");
	TestFireAllRanksResult(61u,SPARK_STATUS_OK);
	TestFireAllRanksDecision(61u,SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT);
	CHECK(SparkModelPipelineClientGetView(pipeline,&view) == SPARK_STATUS_OK && view.active_transaction_count != 0u,"refused continuation: the unrelated step is held");
	active = view.active_transaction_count;
	TestLeaseSubmission(&submission,lanes,62u,11u,6101u);
	continues = MockResidentClientCalls(0u,MOCK_CALL_CONTINUE);
	CHECK(SparkModelPipelineClientSubmit(pipeline,&submission) == SPARK_STATUS_OK &&
		MockResidentClientCalls(0u,MOCK_CALL_CONTINUE) == continues + 1u,"refused continuation: the step continues on the lease");
	results = cb->result_count;
	completions = cb->completion_count;
	TestFireAllRanksResult(62u,SPARK_STATUS_CAPACITY_EXCEEDED);
	(void)SparkModelPipelineClientProgress(pipeline,8u);
	CHECK(SparkModelPipelineClientGetView(pipeline,&view) == SPARK_STATUS_OK && view.failed_status == SPARK_STATUS_OK &&
		view.connected_rank_count == TEST_RANKS && view.active_transaction_count == active,
		"refused continuation: every rank refusing a continued step leaves the pipeline and the other step in flight up");
	CHECK(cb->result_count == results + 1u && cb->last_submission_id == 62u && cb->last_result_status == SPARK_STATUS_CAPACITY_EXCEEDED,
		"refused continuation: the refusal is the step's result");
	CHECK(cb->completion_count == completions + 1u && cb->last_completion_status == SPARK_STATUS_CAPACITY_EXCEEDED,
		"refused continuation: the refused step completes once with the ranks' status");
	completions = cb->completion_count;
	TestFireAllRanksCompletion(61u,SPARK_STATUS_OK,cb);
	CHECK(cb->completion_count == completions + 1u && cb->last_completion_status == SPARK_STATUS_OK,
		"refused continuation: the other step still completes");
	TestLeaseSubmission(&submission,lanes,63u,11u,6102u);
	prepares = MockResidentClientCalls(0u,MOCK_CALL_PREPARE);
	continues = MockResidentClientCalls(0u,MOCK_CALL_CONTINUE);
	CHECK(SparkModelPipelineClientSubmit(pipeline,&submission) == SPARK_STATUS_OK &&
		MockResidentClientCalls(0u,MOCK_CALL_CONTINUE) == continues && MockResidentClientCalls(0u,MOCK_CALL_PREPARE) == prepares + 1u,
		"refused continuation: the retry prepares, since the refusal dropped the lanes' leases");
	TestFireAllRanksResult(63u,SPARK_STATUS_OK);
	TestFireAllRanksDecision(63u,SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT);
	completions = cb->completion_count;
	TestLeaseCompletion(&submission,SPARK_STATUS_OK);
	CHECK(cb->completion_count == completions + 1u && cb->last_completion_status == SPARK_STATUS_OK,"refused continuation: the retried step completes and leases again");
	TestLeaseSubmission(&submission,lanes,64u,12u,6103u);
	continues = MockResidentClientCalls(0u,MOCK_CALL_CONTINUE);
	CHECK(SparkModelPipelineClientSubmit(pipeline,&submission) == SPARK_STATUS_OK &&
		MockResidentClientCalls(0u,MOCK_CALL_CONTINUE) == continues + 1u,"split continuation: the step continues on the lease");
	MockResidentClientFireResult(0u,64u,SPARK_STATUS_CAPACITY_EXCEEDED);
	for (rank=1u; rank<TEST_RANKS; rank++)
		MockResidentClientFireResult(rank,64u,SPARK_STATUS_OK);
	CHECK(SparkModelPipelineClientGetView(pipeline,&view) == SPARK_STATUS_OK && view.failed_status == SPARK_STATUS_CAPACITY_EXCEEDED,
		"split continuation: ranks that accepted a step another rank refused fail the pipeline");
}

static void TestTokenStepSubmission(SparkModelServingSubmission *submission, SparkModelServingLane *lanes, uint64_t submission_id, uint64_t position, uint64_t step_generation)
{
	static uint32_t token_ids[2];
	uint32_t lane;
	TestLeaseSubmission(submission,lanes,submission_id,position,step_generation);
	for (lane=0u; lane<2u; lane++)
	{
		token_ids[lane] = 300u + (uint32_t)position + lane;
		lanes[lane].input_token_id = token_ids[lane];
		lanes[lane].state_target_token_count = lanes[lane].context_token_count;
		lanes[lane].sampling = SparkSamplingRule(0.0f,0u);
	}
	submission->token_ids = token_ids;
}

static void TestTokenStep(const TestCallbackState *cb, SparkModelServingSubmission *submission)
{
	uint32_t completions = cb->completion_count;
	TestFireAllRanksResult(submission->submission_id,SPARK_STATUS_OK);
	TestLeaseCompletion(submission,SPARK_STATUS_OK);
	CHECK(cb->completion_count == completions + 1u && cb->last_completion_status == SPARK_STATUS_OK,"token continuation: the continued step completes");
}

static void TestContinuationsCarryOnlyTokens(SparkModelPipelineClient *pipeline, const TestCallbackState *cb)
{
	SparkModelServingSubmission submission;
	SparkModelServingLane lanes[2];
	uint32_t continues,tokens,rank;
	TestTokenStepSubmission(&submission,lanes,53u,30u,8000u);
	CHECK(SparkModelPipelineClientSubmit(pipeline,&submission) == SPARK_STATUS_OK,"token continuation: the leasing step is accepted");
	TestFireAllRanksResult(53u,SPARK_STATUS_OK);
	TestFireAllRanksDecision(53u,SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT);
	TestLeaseCompletion(&submission,SPARK_STATUS_OK);
	TestTokenStepSubmission(&submission,lanes,54u,31u,8001u);
	continues = MockResidentClientCalls(0u,MOCK_CALL_CONTINUE);
	tokens = MockResidentClientTokenContinuations(0u);
	CHECK(SparkModelPipelineClientSubmit(pipeline,&submission) == SPARK_STATUS_OK &&
		MockResidentClientCalls(0u,MOCK_CALL_CONTINUE) == continues + 1u && MockResidentClientTokenContinuations(0u) == tokens + 1u,
		"token continuation: a lane that only advances on its lease sends its token alone");
	for (rank=1u; rank<TEST_RANKS; rank++)
		CHECK(MockResidentClientTokenContinuations(rank) == MockResidentClientTokenContinuations(0u),"token continuation: every rank gets the same form");
	TestTokenStep(cb,&submission);
	TestTokenStepSubmission(&submission,lanes,55u,32u,8002u);
	lanes[1].sampling = SparkSamplingRule(0.7f,9u);
	continues = MockResidentClientCalls(0u,MOCK_CALL_CONTINUE);
	tokens = MockResidentClientTokenContinuations(0u);
	CHECK(SparkModelPipelineClientSubmit(pipeline,&submission) == SPARK_STATUS_OK &&
		MockResidentClientCalls(0u,MOCK_CALL_CONTINUE) == continues + 1u && MockResidentClientTokenContinuations(0u) == tokens,
		"token continuation: a lane whose state changed is sent whole");
	TestTokenStep(cb,&submission);
	TestTokenStepSubmission(&submission,lanes,56u,33u,8003u);
	lanes[1].sampling = SparkSamplingRule(0.7f,9u);
	tokens = MockResidentClientTokenContinuations(0u);
	CHECK(SparkModelPipelineClientSubmit(pipeline,&submission) == SPARK_STATUS_OK && MockResidentClientTokenContinuations(0u) == tokens + 1u,
		"token continuation: the step after a whole send compares against the state that send carried");
	TestTokenStep(cb,&submission);
	TestTokenStepSubmission(&submission,lanes,57u,34u,8004u);
	lanes[1].sampling = SparkSamplingRule(0.7f,9u);
	submission.token_ids = (const uint32_t[]){334u,999u};
	tokens = MockResidentClientTokenContinuations(0u);
	CHECK(SparkModelPipelineClientSubmit(pipeline,&submission) == SPARK_STATUS_OK && MockResidentClientTokenContinuations(0u) == tokens,
		"token continuation: rows that are not the lanes' input tokens are sent whole");
	TestTokenStep(cb,&submission);
}

static void TestSpanStepSubmission(SparkModelServingSubmission *submission, SparkModelServingLane *lanes, uint64_t submission_id, uint64_t position, uint64_t step_generation, uint32_t interleaved)
{
	static uint32_t token_ids[6];
	static uint32_t row_lane_indices[6];
	static uint64_t row_positions[6];
	static uint64_t row_sequence_ids[6];
	uint32_t lane,row,step;
	memset(lanes,0,2u * sizeof(lanes[0]));
	for (lane=0u; lane<2u; lane++)
	{
		lanes[lane].request_id = 8000u + lane;
		lanes[lane].request_generation = 1u;
		lanes[lane].step_generation = step_generation;
		lanes[lane].sequence_id = 800u + lane;
		lanes[lane].resident_sequence_slot = 24u + lane;
		lanes[lane].sequence_position = position;
		lanes[lane].context_token_count = position + 3u;
		lanes[lane].state_target_token_count = position + 3u;
		lanes[lane].input_token_id = 60u + (uint32_t)position + lane;
	}
	for (row=0u; row<6u; row++)
	{
		lane = interleaved != 0u ? row % 2u : row / 3u;
		step = interleaved != 0u ? row / 2u : row % 3u;
		token_ids[row] = 60u + (uint32_t)position + row;
		row_lane_indices[row] = lane;
		row_positions[row] = position + step;
		row_sequence_ids[row] = 800u + lane;
	}
	memset(submission,0,sizeof(*submission));
	submission->abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	submission->descriptor_bytes = SPARK_MODEL_SERVING_SUBMISSION_BYTES;
	submission->work_kind = SPARK_MODEL_SERVING_WORK_KIND_PREFILL;
	submission->tokens_per_sequence = 1u;
	submission->submission_id = submission_id;
	submission->request_id = 8000u;
	submission->sequence_id = 800u;
	submission->sequence_position = position;
	submission->control_generation = 1u;
	submission->transaction_id = submission_id + 1000u;
	submission->dispatch_generation = 1u;
	submission->request_generation = 1u;
	submission->step_generation = step_generation;
	submission->residency.word0 = submission_id;
	submission->residency.word1 = submission_id + 100u;
	submission->residency.generation = submission_id + 200u;
	submission->residency.owner = 1u;
	submission->active_sequence_count = 2u;
	submission->new_token_count = 6u;
	submission->lane_count = 2u;
	submission->row_count = 6u;
	submission->token_count = 6u;
	submission->lanes = lanes;
	submission->token_ids = token_ids;
	submission->row_lane_indices = row_lane_indices;
	submission->row_positions = row_positions;
	submission->row_sequence_ids = row_sequence_ids;
}

static void TestSpanStepCompletes(const TestCallbackState *cb, const SparkModelServingSubmission *submission, const char *name)
{
	uint32_t completions = cb->completion_count;
	TestLeaseCompletion(submission,SPARK_STATUS_OK);
	CHECK(cb->completion_count == completions + 1u && cb->last_completion_status == SPARK_STATUS_OK,name);
}

static void TestPrefillRowsTravelAsSpans(SparkModelPipelineClient *pipeline, const TestCallbackState *cb)
{
	SparkModelServingSubmission submission;
	SparkModelServingLane lanes[2];
	uint32_t continues,prepares,rank,spans;
	TestSpanStepSubmission(&submission,lanes,40u,0u,5000u,0u);
	prepares = MockResidentClientCalls(0u,MOCK_CALL_PREPARE);
	spans = MockResidentClientSpanSubmissions(0u);
	CHECK(SparkModelPipelineClientSubmit(pipeline,&submission) == SPARK_STATUS_OK &&
		MockResidentClientCalls(0u,MOCK_CALL_PREPARE) == prepares + 1u && MockResidentClientSpanSubmissions(0u) == spans + 1u,
		"spans: a prefill whose rows follow its lanes prepares with their tokens alone");
	for (rank=1u; rank<TEST_RANKS; rank++)
		CHECK(MockResidentClientSpanSubmissions(rank) == MockResidentClientSpanSubmissions(0u),"spans: every rank gets the same form");
	TestFireAllRanksResult(40u,SPARK_STATUS_OK);
	TestFireAllRanksDecision(40u,SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT);
	TestSpanStepCompletes(cb,&submission,"spans: the prepared chunk completes and leases its lanes");
	TestSpanStepSubmission(&submission,lanes,41u,3u,5001u,0u);
	continues = MockResidentClientCalls(0u,MOCK_CALL_CONTINUE);
	spans = MockResidentClientSpanSubmissions(0u);
	CHECK(SparkModelPipelineClientSubmit(pipeline,&submission) == SPARK_STATUS_OK &&
		MockResidentClientCalls(0u,MOCK_CALL_CONTINUE) == continues + 1u && MockResidentClientSpanSubmissions(0u) == spans + 1u,
		"spans: the next chunk continues on the lease with its tokens alone");
	TestFireAllRanksResult(41u,SPARK_STATUS_OK);
	TestSpanStepCompletes(cb,&submission,"spans: the continued chunk completes");
	TestSpanStepSubmission(&submission,lanes,42u,6u,5002u,1u);
	continues = MockResidentClientCalls(0u,MOCK_CALL_CONTINUE);
	spans = MockResidentClientSpanSubmissions(0u);
	CHECK(SparkModelPipelineClientSubmit(pipeline,&submission) == SPARK_STATUS_OK &&
		MockResidentClientCalls(0u,MOCK_CALL_CONTINUE) == continues + 1u && MockResidentClientSpanSubmissions(0u) == spans,
		"spans: rows that interleave their lanes are sent whole");
	TestFireAllRanksResult(42u,SPARK_STATUS_OK);
	TestSpanStepCompletes(cb,&submission,"spans: the whole chunk completes");
}

static void TestMidPipelineQueueErrors(SparkModelPipelineClient *pipeline, const TestCallbackState *cb)
{
	SparkModelServingSubmission submission;
	SparkModelServingLane lanes[2];
	SparkModelPipelineClientView view;
	CHECK(SparkModelPipelineClientRecover(pipeline) == SPARK_STATUS_OK,
		"rw02 preflight: pipeline recovers after split continuation test");
	uint32_t completions = cb->completion_count;
	uint32_t results = cb->result_count;
	MockResidentClientScriptCallStatus(1u, MOCK_CALL_PREPARE, SPARK_STATUS_BUSY);
	TestBuildSubmission(&submission, lanes, 70u);
	CHECK(SparkModelPipelineClientSubmit(pipeline, &submission) == SPARK_STATUS_OK,
		"rw02 busy: mid-pipeline synchronous BUSY queues abort cleanly");
	MockResidentClientScriptCallStatus(1u, MOCK_CALL_PREPARE, SPARK_STATUS_OK);
	MockResidentClientFireResult(0u, 70u, SPARK_STATUS_OK);
	(void)SparkModelPipelineClientProgress(pipeline, 8u);
	MockResidentClientFireDecision(0u, 70u, SPARK_MODEL_RESIDENT_IPC_DECISION_ABORT, SPARK_STATUS_OK);
	(void)SparkModelPipelineClientProgress(pipeline, 8u);
	CHECK(SparkModelPipelineClientGetView(pipeline, &view) == SPARK_STATUS_OK &&
		view.failed_status == SPARK_STATUS_OK && view.active_transaction_count == 0u &&
		cb->result_count == results + 1u && cb->last_result_status == SPARK_STATUS_BUSY &&
		cb->completion_count == completions + 1u && cb->last_completion_status == SPARK_STATUS_BUSY,
		"rw02 busy: mid-pipeline synchronous BUSY resolves admission and completes once");
	for (uint32_t iter = 0u; iter < 20u; iter++) {
		MockResidentClientScriptCallStatus(1u, MOCK_CALL_PREPARE, SPARK_STATUS_IO_ERROR);
		TestBuildSubmission(&submission, lanes, 200u + iter);
		CHECK(SparkModelPipelineClientSubmit(pipeline, &submission) == SPARK_STATUS_IO_ERROR,
			"rw02 fatal: mid-pipeline fatal rank error propagates non-OK status");
		MockResidentClientScriptCallStatus(1u, MOCK_CALL_PREPARE, SPARK_STATUS_OK);
		MockResidentClientFireResult(0u, 200u + iter, SPARK_STATUS_OK);
		(void)SparkModelPipelineClientProgress(pipeline, 8u);
		MockResidentClientFireDecision(0u, 200u + iter, SPARK_MODEL_RESIDENT_IPC_DECISION_ABORT, SPARK_STATUS_OK);
		(void)SparkModelPipelineClientProgress(pipeline, 8u);
		CHECK(SparkModelPipelineClientGetView(pipeline, &view) == SPARK_STATUS_OK &&
			view.active_transaction_count == 0u,
			"rw02 fatal: aborted transaction slot is released across >16 iterations");
		CHECK(SparkModelPipelineClientRecover(pipeline) == SPARK_STATUS_OK,
			"rw02 fatal: pipeline recovers cleanly after rank queue error");
	}
}

int main(void)
{
	SparkModelResidentDeployment deployment;
	SparkModelPipelineClientConfiguration configuration;
	SparkModelPipelineClient *pipeline;
	SparkModelServingSubmission submission;
	SparkModelServingLane lanes[2];
	TestCallbackState cb;
	SparkModelPipelineClientView view;
	SparkStatus status;
	uint64_t fingerprint_a, fingerprint_b;

	MockResidentClientReset();
	{
		char deploy_path[512];
		char runtime_root[256];
		assert(getcwd(runtime_root,sizeof(runtime_root)) != 0);
		(void)snprintf(deploy_path,sizeof(deploy_path),"%s/build/mock-pipeline-deployment.json",runtime_root);
		TestBuildDeployment(&deployment, deploy_path, runtime_root);
		memset(&configuration,0,sizeof(configuration));
		configuration.abi_version = SPARK_MODEL_PIPELINE_CLIENT_ABI_VERSION;
		configuration.descriptor_bytes = SPARK_MODEL_PIPELINE_CLIENT_CONFIGURATION_BYTES;
		configuration.connect_timeout_ms = 1000u;
		configuration.deployment = &deployment;
		configuration.runtime_root = runtime_root;
		memset(&cb,0,sizeof(cb));
		configuration.submit_result_function = TestSubmitResult;
		configuration.submit_result_context = &cb;
		configuration.completion_function = TestCompletion;
		configuration.completion_context = &cb;
		configuration.stage_completion_function = TestStageCompletion;
		configuration.stage_completion_context = &cb;

		pipeline = 0;
		status = SparkModelPipelineClientConnect(&configuration, &pipeline);
		CHECK(status == SPARK_STATUS_OK, "connect");
		if ( status != SPARK_STATUS_OK )
		{
			fprintf(stderr,"connect failed: %u\n",(unsigned)status);
			return(1);
		}
	}

	TestBuildSubmission(&submission, lanes, 99u);
	submission.submission_id = 0u;
	CHECK( SparkModelPipelineClientSubmit(pipeline, &submission) == SPARK_STATUS_INVALID_ARGUMENT, "zero submission id rejected");

	TestBuildSubmission(&submission, lanes, 1u);
	status = SparkModelPipelineClientSubmit(pipeline, &submission);
	CHECK(status == SPARK_STATUS_OK, "submit 1");
	CHECK( MockResidentClientCalls(0, MOCK_CALL_PREPARE) == 1u, "rank 0 prepared");
	CHECK( MockResidentClientCalls(2, MOCK_CALL_PREPARE) == 1u, "rank 2 prepared");

	TestFireAllRanksResult(1u, SPARK_STATUS_OK);
	(void)SparkModelPipelineClientProgress(pipeline, 8u);
	TestFireAllRanksDecision(1u, SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT);
	(void)SparkModelPipelineClientProgress(pipeline, 8u);

	fingerprint_a = SparkModelPipelineClientSessionFingerprint(pipeline);

	TestFireAllRanksCompletion(1u, SPARK_STATUS_OK, &cb);
	(void)SparkModelPipelineClientProgress(pipeline, 8u);
	CHECK( cb.completion_count == 1u, "completion fired once");
	CHECK( cb.last_token_count == 2u, "two tokens for two lanes");

	TestBuildSubmission(&submission, lanes, 2u);
	status = SparkModelPipelineClientSubmit(pipeline, &submission);
	CHECK(status == SPARK_STATUS_OK, "submit 2");

	MockResidentClientFireResult(0u, 2u, SPARK_STATUS_OK);
	MockResidentClientFireResult(0u, 2u, SPARK_STATUS_OK);
	(void)SparkModelPipelineClientProgress(pipeline, 8u);
	CHECK( SparkModelPipelineClientGetView(pipeline, &view) == SPARK_STATUS_OK &&
		view.failed_status == SPARK_STATUS_OK &&
		view.active_transaction_count == 1u,
		"duplicate result is not fatal");

	TestFireAllRanksResult(2u, SPARK_STATUS_OK);
	(void)SparkModelPipelineClientProgress(pipeline, 8u);
	TestFireAllRanksDecision(2u, SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT);
	(void)SparkModelPipelineClientProgress(pipeline, 8u);
	TestFireAllRanksCompletion(2u, SPARK_STATUS_OK, &cb);
	MockResidentClientFireCompletion(1u, &(const SparkModelServingCompletion){
		.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION,
		.descriptor_bytes = SPARK_MODEL_SERVING_COMPLETION_BYTES,
		.submission_id = 999u,
	});
	(void)SparkModelPipelineClientProgress(pipeline, 8u);
	CHECK( cb.completion_count == 2u && cb.last_completion_status == SPARK_STATUS_OK,
		"submission 2 completes once");
	CHECK( SparkModelPipelineClientGetView(pipeline, &view) == SPARK_STATUS_OK &&
		view.failed_status == SPARK_STATUS_OK &&
		view.active_transaction_count == 0u &&
		view.completed_count == 2u,
		"unknown-submission completion is not fatal");

	MockResidentClientFireResult(0u, 3u, SPARK_STATUS_OK);
	(void)SparkModelPipelineClientProgress(pipeline, 8u);
	CHECK( SparkModelPipelineClientGetView(pipeline, &view) == SPARK_STATUS_OK &&
		view.failed_status == SPARK_STATUS_OK &&
		view.active_transaction_count == 0u &&
		cb.result_count == 2u,
		"result for a never-submitted id is dropped and not fatal");

	TestBuildSubmission(&submission, lanes, 3u);
	CHECK( SparkModelPipelineClientSubmit(pipeline, &submission) == SPARK_STATUS_OK, "submit 3");
	MockResidentClientFireResult(0u, 3u, SPARK_STATUS_OK);
	MockResidentClientFireResult(1u, 3u, SPARK_STATUS_BUSY);
	MockResidentClientFireResult(2u, 3u, SPARK_STATUS_OK);
	(void)SparkModelPipelineClientProgress(pipeline, 8u);
	MockResidentClientFireDecision(0u, 3u, SPARK_MODEL_RESIDENT_IPC_DECISION_ABORT, SPARK_STATUS_OK);
	MockResidentClientFireDecision(2u, 3u, SPARK_MODEL_RESIDENT_IPC_DECISION_ABORT, SPARK_STATUS_OK);
	(void)SparkModelPipelineClientProgress(pipeline, 8u);
	CHECK( SparkModelPipelineClientGetView(pipeline, &view) == SPARK_STATUS_OK &&
		view.rejected_count == 1u && view.failed_status == SPARK_STATUS_OK &&
		view.active_transaction_count == 0u,
		"a rank's BUSY rejects the submission without failing the pipeline");
	CHECK( cb.result_count == 3u && cb.last_submission_id == 3u &&
		cb.last_result_status == SPARK_STATUS_BUSY,
		"a rank's BUSY surfaces as the submission result");
	CHECK( cb.completion_count == 3u && cb.last_completion_status == SPARK_STATUS_BUSY,
		"the aborted submission completes once with the rank's status");

	MockResidentClientFireResult(1u, 3u, SPARK_STATUS_OK);
	MockResidentClientFireDecision(1u, 3u, SPARK_MODEL_RESIDENT_IPC_DECISION_ABORT, SPARK_STATUS_OK);
	(void)SparkModelPipelineClientProgress(pipeline, 8u);
	CHECK( SparkModelPipelineClientGetView(pipeline, &view) == SPARK_STATUS_OK &&
		view.failed_status == SPARK_STATUS_OK && view.rejected_count == 1u &&
		cb.result_count == 3u && cb.completion_count == 3u,
		"late result and decision after invalidation are dropped and not fatal");

	fingerprint_b = SparkModelPipelineClientSessionFingerprint(pipeline);
	CHECK( fingerprint_a == fingerprint_b, "fingerprint stable without disconnects");
	TestBuildSubmission(&submission,lanes,4u);
	CHECK(SparkModelPipelineClientSubmit(pipeline,&submission) == SPARK_STATUS_OK,
		"submit before transport loss");
	uint32_t completions_before = cb.completion_count;
	MockResidentClientKill(1u);
	CHECK(SparkModelPipelineClientSessionFingerprint(pipeline) == fingerprint_b,
		"disconnect does not publish a partial session");
	CHECK(SparkModelPipelineClientRecover(pipeline) == SPARK_STATUS_IO_ERROR,
		"recovery stays failed while a rank is unavailable");
	CHECK(cb.completion_count == completions_before + 1u &&
		cb.last_completion_status == SPARK_STATUS_IO_ERROR,
		"lost submission completes with failure exactly once");
	CHECK(SparkModelPipelineClientSessionFingerprint(pipeline) == fingerprint_b &&
		SparkModelPipelineClientAllRanksReady(pipeline) == 0u,
		"partial reconnection retains old fingerprint and closed admission");
	CHECK(SparkModelPipelineClientGetView(pipeline,&view) == SPARK_STATUS_OK &&
		view.active_transaction_count == 0u,
		"failed transaction accounting is released");
	(void)SparkModelPipelineClientRecover(pipeline);
	CHECK(cb.completion_count == completions_before + 1u,
		"retry does not duplicate completion");
	MockResidentClientRevive(1u);
	CHECK(SparkModelPipelineClientRecover(pipeline) == SPARK_STATUS_OK,
		"all ranks recover");
	CHECK(SparkModelPipelineClientSessionFingerprint(pipeline) != fingerprint_b &&
		SparkModelPipelineClientAllRanksReady(pipeline) != 0u,
		"complete new session publishes one fingerprint");

	TestPrefillRowsTravelAsSpans(pipeline,&cb);
	TestFailedStepDropsLeases(pipeline,&cb);
	TestContinuationsCarryOnlyTokens(pipeline,&cb);
	TestRefusedContinuationIsContained(pipeline,&cb);
	TestMidPipelineQueueErrors(pipeline,&cb);
	SparkModelPipelineClientDestroy(pipeline);
	MockResidentClientReset();

	fprintf(stderr,"%s: %u checks, %u failures\n",
		"test_model_pipeline_client_mock", test_checks, test_failures);
	return( test_failures != 0u ? 1 : 0 );
}
