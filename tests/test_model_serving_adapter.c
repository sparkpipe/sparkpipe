#include <assert.h>
#include <string.h>

#include "sparkpipe/spark_model_driver_support.h"
#include "sparkpipe/spark_model_serving_adapter.h"
#include "sparkpipe/spark_row_layout.h"

#ifndef TEST_MODEL_SERVING_ADAPTER_MODULE_PATH
#define TEST_MODEL_SERVING_ADAPTER_MODULE_PATH ""
#endif

_Static_assert(SPARK_MODEL_DRIVER_ABI_VERSION == 21u,
	"resident decode chaining, verify frames and the cache probe's own decision member require model-driver ABI 21");

static SparkStatus TestInitialize(
	const SparkModelServingAdapterConfiguration *configuration,
	void **adapter_state)
{
	(void)configuration;
	(void)adapter_state;
	return(SPARK_STATUS_OK);
}

static void TestDestroy(void *adapter_state)
{
	(void)adapter_state;
}

static SparkStatus TestValidateSubmission(
	void *adapter_state,
	const SparkModelServingSubmission *submission)
{
	(void)adapter_state;
	(void)submission;
	return(SPARK_STATUS_OK);
}

static SparkStatus TestSubmit(
	void *adapter_state,
	const SparkModelServingSubmission *submission)
{
	(void)adapter_state;
	(void)submission;
	return(SPARK_STATUS_OK);
}

static uint32_t TestPrefetchCallCount;
static SparkStatus TestPrefetchStatus;
static uint32_t TestResolveCallCount;
static uint32_t TestLastResolution;
static SparkStatus TestResolveStatus;

static SparkStatus TestPrefetch(
	void *adapter_state,
	const SparkModelServingSubmission *submissions,
	uint32_t submission_count)
{
	assert(adapter_state != 0);
	assert(submissions != 0);
	assert(submission_count == 1u);
	TestPrefetchCallCount++;
	return(TestPrefetchStatus);
}

static SparkStatus TestResolvePrefetch(
	void *adapter_state,
	const SparkModelServingSubmission *submission,
	uint32_t resolution)
{
	assert(adapter_state != 0);
	assert(submission != 0);
	TestResolveCallCount++;
	TestLastResolution = resolution;
	return(TestResolveStatus);
}

static SparkStatus TestProgress(void *adapter_state,uint32_t maximum_step_count)
{
	(void)adapter_state;
	(void)maximum_step_count;
	return(SPARK_STATUS_OK);
}

static SparkStatus TestQuiesce(void *adapter_state,uint64_t deadline_time_ns)
{
	(void)adapter_state;
	return(deadline_time_ns != 0u ? SPARK_STATUS_OK : SPARK_STATUS_INVALID_ARGUMENT);
}

static SparkStatus TestSnapshot(
	void *adapter_state,
	SparkModelServingAdapterSnapshot *snapshot)
{
	(void)adapter_state;
	(void)snapshot;
	return(SPARK_STATUS_OK);
}

static SparkStatus TestReset(void *adapter_state,uint64_t control_generation)
{
	if ( adapter_state == 0 || control_generation == 0u )
		return(SPARK_STATUS_INVALID_ARGUMENT);
	return(SPARK_STATUS_OK);
}

static void TestBuildDescriptor(SparkModelServingAdapterDescriptor *descriptor)
{
	static const uint32_t layer_counts[13] = {3u,3u,3u,3u,3u,3u,3u,4u,4u,4u,4u,4u,2u};
	uint32_t index;
	memset(descriptor,0,sizeof(*descriptor));
	descriptor->abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	descriptor->descriptor_bytes = SPARK_MODEL_SERVING_ADAPTER_DESCRIPTOR_BYTES;
	descriptor->capability_flags = SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_ASYNC_COMPLETION | SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HIDDEN_TRANSPORT | SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PREFIX_REUSE | SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH;
	descriptor->cache_block_token_count = 4u;
	descriptor->stage_count = 13u;
	descriptor->layer_count = 43u;
	descriptor->boundary_format = SPARK_MODEL_SERVING_BOUNDARY_FORMAT_BF16;
	descriptor->boundary_element_count = 16384u;
	descriptor->boundary_element_bytes = 2u;
	descriptor->linear_weight_codec = SPARK_WEIGHT_CODEC_BF16;
	descriptor->expert_weight_codec = SPARK_WEIGHT_CODEC_INT8;
	descriptor->kv_cache_codec = SPARK_WEIGHT_CODEC_BF16;
	descriptor->max_inflight_submission_count = 4u;
	descriptor->max_active_sequence_count = 128u;
	descriptor->max_input_row_count = 256u;
	descriptor->max_resident_sequence_count = 512u;
	descriptor->max_output_token_count = 1u;
	descriptor->minimum_efficient_submission_row_count = 16u;
	descriptor->adapter_id = "spark.dsv4.flash.serving.v1";
	descriptor->model_id = "deepseek-ai/DeepSeek-V4-Flash-0731";
	descriptor->model_revision = "fixture";
	descriptor->driver_program_name = "resident_decode";
	descriptor->artifact_sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
	for (index=0u; index<13u; index++)
		descriptor->stage_layer_counts[index] = layer_counts[index];
}

static void TestDescriptor(void)
{
	SparkModelServingAdapterDescriptor descriptor;
	TestBuildDescriptor(&descriptor);
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) == SPARK_STATUS_OK);
	descriptor.minimum_efficient_submission_row_count = descriptor.max_input_row_count + 1u;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) == SPARK_STATUS_INVALID_ARGUMENT);
	TestBuildDescriptor(&descriptor);
	descriptor.stage_layer_counts[12] = 1u;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) == SPARK_STATUS_INVALID_ARGUMENT);
	TestBuildDescriptor(&descriptor);
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) == SPARK_STATUS_OK);
	TestBuildDescriptor(&descriptor);
	descriptor.capability_flags |=
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CONTINUE_LEASE;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) == SPARK_STATUS_OK);
	descriptor.abi_version = 21u;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) ==
		SPARK_STATUS_ABI_MISMATCH);
}

static void TestHybridDescriptor(void)
{
	SparkModelServingAdapterDescriptor descriptor;
	uint32_t index;
	TestBuildDescriptor(&descriptor);
	descriptor.capability_flags |=
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT |
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP;
	descriptor.stage_count = 16u;
	descriptor.layer_count = 8u;
	descriptor.parallel_group_size = 4u;
	memset(descriptor.stage_layer_counts,0,
		sizeof(descriptor.stage_layer_counts));
	for (index=0u; index<descriptor.stage_count; index++)
		descriptor.stage_layer_counts[index] = 2u;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) ==
		SPARK_STATUS_OK);
	descriptor.stage_layer_counts[5] = 3u;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) ==
		SPARK_STATUS_INVALID_ARGUMENT);
	descriptor.stage_layer_counts[5] = 2u;
	descriptor.parallel_group_size = 0u;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) ==
		SPARK_STATUS_INVALID_ARGUMENT);
}

static void TestRuntimeLimits(void)
{
	SparkModelServingAdapterDescriptor descriptor;
	SparkModelServingRuntimeLimits limits;
	TestBuildDescriptor(&descriptor);
	memset(&limits,0,sizeof(limits));
	limits.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	limits.descriptor_bytes = SPARK_MODEL_SERVING_RUNTIME_LIMITS_BYTES;
	limits.max_inflight_submission_count = 2u;
	limits.max_active_sequence_count = 32u;
	limits.max_input_row_count = 128u;
	limits.resident_sequence_capacity = 256u;
	limits.kv_logical_page_capacity = 1024u;
	limits.kv_physical_page_capacity = 64u;
	limits.output_vocabulary = 32000u;
	assert(SparkModelServingAdapterValidateRuntimeLimits(&descriptor,&limits) == SPARK_STATUS_OK);
	limits.max_inflight_submission_count = 5u;
	assert(SparkModelServingAdapterValidateRuntimeLimits(&descriptor,&limits) == SPARK_STATUS_INVALID_ARGUMENT);
	limits.max_inflight_submission_count = 2u;
	limits.max_input_row_count = 16u;
	assert(SparkModelServingAdapterValidateRuntimeLimits(&descriptor,&limits) == SPARK_STATUS_INVALID_ARGUMENT);
}

static void TestIndependentPrefillCapacity(void)
{
	SparkModelServingAdapterDescriptor descriptor;
	SparkModelServingRuntimeLimits limits;
	TestBuildDescriptor(&descriptor);
	descriptor.max_input_row_count = SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) == SPARK_STATUS_OK);
	descriptor.max_input_row_count++;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) == SPARK_STATUS_INVALID_ARGUMENT);
	descriptor.max_input_row_count = SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT;
	memset(&limits,0,sizeof(limits));
	limits.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	limits.descriptor_bytes = SPARK_MODEL_SERVING_RUNTIME_LIMITS_BYTES;
	limits.max_inflight_submission_count = 1u;
	limits.max_active_sequence_count = 128u;
	limits.max_input_row_count = 32768u;
	limits.resident_sequence_capacity = 128u;
	limits.kv_logical_page_capacity = 512u;
	limits.kv_physical_page_capacity = 128u;
	limits.output_vocabulary = 32000u;
	assert(SparkModelServingAdapterValidateRuntimeLimits(&descriptor,&limits) == SPARK_STATUS_OK);
}

static void TestJitKvRuntimeLimits(void)
{
	SparkModelServingAdapterDescriptor descriptor;
	SparkModelServingRuntimeLimits limits;
	TestBuildDescriptor(&descriptor);
	descriptor.cache_block_token_count = 128u;
	memset(&limits,0,sizeof(limits));
	limits.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	limits.descriptor_bytes = SPARK_MODEL_SERVING_RUNTIME_LIMITS_BYTES;
	limits.max_inflight_submission_count = 2u;
	limits.max_active_sequence_count = 32u;
	limits.max_input_row_count = 128u;
	limits.resident_sequence_capacity = 256u;
	limits.kv_logical_page_capacity = 1024u;
	limits.kv_physical_page_capacity = 64u;
	limits.output_vocabulary = 32000u;
	limits.kv_logical_page_capacity = 1024u;
	limits.kv_physical_page_capacity = 64u;
	limits.output_vocabulary = 32000u;
	assert(SparkModelServingAdapterValidateRuntimeLimits(&descriptor,&limits) ==
		SPARK_STATUS_OK);
	limits.kv_physical_page_capacity = 31u;
	limits.output_vocabulary = 32000u;
	assert(SparkModelServingAdapterValidateRuntimeLimits(&descriptor,&limits) ==
		SPARK_STATUS_INVALID_ARGUMENT);
	limits.kv_physical_page_capacity = 64u;
	limits.output_vocabulary = 32000u;
	limits.kv_logical_page_capacity = 255u;
	assert(SparkModelServingAdapterValidateRuntimeLimits(&descriptor,&limits) ==
		SPARK_STATUS_INVALID_ARGUMENT);
	limits.kv_logical_page_capacity = 1024u;
	descriptor.cache_block_token_count = 0u;
	assert(SparkModelServingAdapterValidateRuntimeLimits(&descriptor,&limits) ==
		SPARK_STATUS_INVALID_ARGUMENT);
}

static void TestInterfaceValidation(void)
{
	static const uint32_t retired_bits[7] = {1u,2u,4u,32u,64u,128u,256u};
	uint32_t index;
	SparkModelServingAdapterDescriptor descriptor;
	SparkModelServingAdapterInterface adapter_interface,missing;
	TestBuildDescriptor(&descriptor);
	descriptor.capability_flags = SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PREFIX_REUSE;
	memset(&adapter_interface,0,sizeof(adapter_interface));
	adapter_interface.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	adapter_interface.interface_bytes = SPARK_MODEL_SERVING_ADAPTER_INTERFACE_BYTES;
	adapter_interface.descriptor = &descriptor;
	adapter_interface.initialize = TestInitialize;
	adapter_interface.destroy = TestDestroy;
	adapter_interface.validate_submission = TestValidateSubmission;
	adapter_interface.submit = TestSubmit;
	adapter_interface.prefetch = TestPrefetch;
	adapter_interface.resolve_prefetch = TestResolvePrefetch;
	adapter_interface.progress = TestProgress;
	adapter_interface.quiesce = TestQuiesce;
	adapter_interface.snapshot = TestSnapshot;
	adapter_interface.reset = TestReset;
	assert(SparkModelServingAdapterValidateInterface(&adapter_interface,0u) == SPARK_STATUS_UNSUPPORTED);
	descriptor.capability_flags |= SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH;
	assert(SparkModelServingAdapterValidateInterface(&adapter_interface,0u) == SPARK_STATUS_OK);
	descriptor.capability_flags = SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH;
	assert(SparkModelServingAdapterValidateInterface(&adapter_interface,0u) == SPARK_STATUS_UNSUPPORTED);
	descriptor.capability_flags = 0u;
	assert(SparkModelServingAdapterValidateInterface(&adapter_interface,0u) == SPARK_STATUS_UNSUPPORTED);
	descriptor.capability_flags = SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PREFIX_REUSE | SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_RESIDENT_DECODE_CHAIN | SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CONTINUE_LEASE;
	descriptor.max_output_token_count = 2u;
	assert(SparkModelServingAdapterValidateInterface(&adapter_interface,0u) == SPARK_STATUS_UNSUPPORTED);
	descriptor.capability_flags |= SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH;
	assert(SparkModelServingAdapterValidateInterface(&adapter_interface,0u) == SPARK_STATUS_OK);
	descriptor.max_output_token_count = 1u;
	descriptor.capability_flags = SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PREFIX_REUSE | SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH;
#define TEST_MISSING_OPERATION(member) \
	missing = adapter_interface; \
	missing.member = 0; \
	assert(SparkModelServingAdapterValidateInterface(&missing,0u) == SPARK_STATUS_INVALID_ARGUMENT);
	TEST_MISSING_OPERATION(initialize)
	TEST_MISSING_OPERATION(destroy)
	TEST_MISSING_OPERATION(validate_submission)
	TEST_MISSING_OPERATION(submit)
	TEST_MISSING_OPERATION(prefetch)
	TEST_MISSING_OPERATION(resolve_prefetch)
	TEST_MISSING_OPERATION(progress)
	TEST_MISSING_OPERATION(quiesce)
	TEST_MISSING_OPERATION(snapshot)
	TEST_MISSING_OPERATION(reset)
#undef TEST_MISSING_OPERATION
	adapter_interface.abi_version--;
	assert(SparkModelServingAdapterValidateInterface(&adapter_interface,0u) == SPARK_STATUS_ABI_MISMATCH);
	adapter_interface.abi_version++;
	for (index=0u; index<7u; index++)
	{
		descriptor.capability_flags = retired_bits[index];
		assert(SparkModelServingAdapterValidateInterface(&adapter_interface,0u) != SPARK_STATUS_OK);
	}
}

static void TestPreparedResolution(void)
{
	SparkModelServingAdapterDescriptor descriptor;
	SparkModelServingAdapterInterface adapter_interface;
	SparkModelServingSubmission submission;
	uint32_t adapter_state;
	TestBuildDescriptor(&descriptor);
	descriptor.cache_block_token_count = 4u;
	memset(&adapter_interface,0,sizeof(adapter_interface));
	adapter_interface.descriptor = &descriptor;
	adapter_interface.resolve_prefetch = TestResolvePrefetch;
	memset(&submission,0,sizeof(submission));
	adapter_state = 1u;
	TestResolveCallCount = 0u;
	TestResolveStatus = SPARK_STATUS_OK;
	assert(SparkModelServingAdapterResolvePrefetch(&adapter_interface,
		&adapter_state,&submission,
		SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_COMMIT) == SPARK_STATUS_OK);
	assert(TestResolveCallCount == 1u);
	assert(TestLastResolution ==
		SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_COMMIT);
	adapter_interface.resolve_prefetch = 0;
	descriptor.capability_flags = 0u;
	assert(SparkModelServingAdapterResolvePrefetch(&adapter_interface,&adapter_state,&submission,SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT) == SPARK_STATUS_ABI_MISMATCH);
	adapter_interface.resolve_prefetch = TestResolvePrefetch;
	TestResolveStatus = SPARK_STATUS_BUSY;
	assert(SparkModelServingAdapterResolvePrefetch(&adapter_interface,
		&adapter_state,&submission,
		SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT) ==
		SPARK_STATUS_INTERNAL_ERROR);
	assert(SparkModelServingAdapterResolvePrefetch(&adapter_interface,
		&adapter_state,&submission,0u) == SPARK_STATUS_INVALID_ARGUMENT);
}

static void TestSubmissionValidation(void)
{
	SparkModelServingAdapterDescriptor descriptor;
	SparkModelServingSubmission submission;
	SparkModelServingLane lane;
	uint32_t token_id,row_lane;
	uint64_t row_position,row_sequence;
	TestBuildDescriptor(&descriptor);
	memset(&submission,0,sizeof(submission));
	memset(&lane,0,sizeof(lane));
	lane.request_id = 6u;
	lane.request_generation = 1u;
	lane.step_generation = 1u;
	lane.sequence_id = 7u;
	lane.resident_sequence_slot = 9u;
	token_id = 10397u;
	row_lane = 0u;
	row_position = 0u;
	row_sequence = 7u;
	submission.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	submission.descriptor_bytes = SPARK_MODEL_SERVING_SUBMISSION_BYTES;
	submission.work_kind = SPARK_MODEL_SERVING_WORK_KIND_PREFILL;
	submission.tokens_per_sequence = 1u;
	submission.submission_id = 9u;
	submission.request_id = 6u;
	submission.sequence_id = 7u;
	submission.control_generation = 1u;
	submission.transaction_id = 2u;
	submission.dispatch_generation = 3u;
	submission.request_generation = 1u;
	submission.step_generation = 4u;
	submission.active_sequence_count = 1u;
	submission.new_token_count = 1u;
	submission.lane_count = 1u;
	submission.row_count = 1u;
	submission.token_count = 1u;
	submission.lanes = &lane;
	submission.token_ids = &token_id;
	submission.row_lane_indices = &row_lane;
	submission.row_positions = &row_position;
	submission.row_sequence_ids = &row_sequence;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_OK);
	lane.sampling = SparkSamplingRule(0.7f,5u);
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_UNSUPPORTED);
	descriptor.capability_flags |= SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SAMPLING;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_OK);
	lane.sampling.nucleus = 1.0f;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	lane.sampling.nucleus = -0.5f;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	lane.sampling = SparkSamplingRule(0.7f,5u);
	lane.sampling.nucleus = 1.5f;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	lane.sampling = SparkSamplingRuleWith(0.7f,5u,1.0f,SPARK_SAMPLING_MAX_TOP_K + 1u,0u);
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	lane.sampling = SparkSamplingRuleWith(0.7f,5u,1.0f,0u,SPARK_SAMPLING_MAX_LOGPROBS + 1u);
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	lane.sampling = SparkSamplingRule(0.7f,5u);
	lane.sampling.inverse_temperature = SPARK_SAMPLING_MAX_INVERSE_TEMPERATURE * 2.0f;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	lane.sampling = SparkSamplingRule(0.0f,0u);
	lane.sampling.seed = 3u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	lane.sampling = SparkSamplingRule(0.0f,0u);
	lane.sampling.top_k = 4u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	lane.sampling = SparkSamplingRuleWith(0.7f,5u,0.9f,0u,0u);
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_UNSUPPORTED);
	lane.sampling = SparkSamplingRuleWith(0.7f,5u,1.0f,40u,0u);
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_UNSUPPORTED);
	descriptor.capability_flags |= SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SAMPLING_TRUNCATION;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_OK);
	lane.sampling = SparkSamplingRuleWith(0.0f,0u,1.0f,0u,3u);
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_UNSUPPORTED);
	descriptor.capability_flags |= SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_LOGPROBS;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_OK);
	lane.sampling = SparkSamplingRule(0.0f,0u);
	descriptor.capability_flags &= ~(SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SAMPLING | SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SAMPLING_TRUNCATION | SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_LOGPROBS);
	lane.sequence_position = row_position = 63u;
	lane.context_token_count = 64u;
	lane.cache_prefix_token_count = 63u;
	lane.cache_publish_token_count = 64u;
	lane.cache_prefix_identity.sha256[0] = 1u;
	lane.cache_publish_identity.sha256[0] = 2u;
	lane.flags = SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX | SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH;
	descriptor.capability_flags &= ~SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PREFIX_REUSE;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_UNSUPPORTED);
	descriptor.capability_flags |= SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PREFIX_REUSE;
	lane.flags = SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH;
	lane.cache_prefix_token_count = 0u;
	memset(&lane.cache_prefix_identity,0,sizeof(lane.cache_prefix_identity));
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_OK);
	lane.cache_prefix_token_count = 63u;
	lane.cache_prefix_identity.sha256[0] = 1u;
	lane.flags = SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX | SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_OK);
	lane.sequence_position = row_position = 64u;
	lane.context_token_count = lane.cache_publish_token_count = 65u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_OK);
	{
		SparkModelServingCacheIdentity identities[3];
		memset(identities,0,sizeof(identities));
		lane.context_token_count = lane.cache_publish_token_count = 76u;
		assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
		lane.cache_block_identity_count = 2u;
		submission.cache_block_identity_count = 2u;
		submission.cache_block_identities = identities;
		assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_OK);
		lane.cache_block_identity_first = 1u;
		assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
		lane.cache_block_identity_first = 0u;
		submission.cache_block_identity_count = 3u;
		assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
		submission.cache_block_identity_count = 2u;
		submission.cache_block_identities = 0;
		assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
		lane.context_token_count = lane.cache_publish_token_count = 65u;
		lane.cache_block_identity_count = 0u;
		submission.cache_block_identity_count = 0u;
		assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_OK);
	}
	lane.cache_prefix_token_count = 65u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	lane.cache_prefix_token_count = 63u;
	lane.cache_publish_token_count = 66u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	lane.cache_publish_token_count = 65u;
	row_sequence = 8u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	row_sequence = 7u;
	row_lane = 1u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	row_lane = 0u;
	lane.flags = 0u;
	lane.cache_prefix_token_count = lane.cache_publish_token_count = 0u;
	memset(&lane.cache_prefix_identity,0,sizeof(lane.cache_prefix_identity));
	memset(&lane.cache_publish_identity,0,sizeof(lane.cache_publish_identity));
	submission.work_kind = SPARK_MODEL_SERVING_WORK_KIND_RELEASE;
	submission.tokens_per_sequence = 0u;
	submission.row_count = 0u;
	submission.token_count = 0u;
	submission.new_token_count = 0u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_OK);
	submission.work_kind = SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH;
	lane.flags = SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH;
	lane.sequence_position = lane.context_token_count = lane.cache_publish_token_count = 65u;
	lane.cache_publish_identity.sha256[0] = 9u;
	descriptor.capability_flags &= ~SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_UNSUPPORTED);
	descriptor.capability_flags |= SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_OK);
	lane.sequence_position--;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	lane.sequence_position++;
	lane.cache_publish_token_count--;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	lane.cache_publish_token_count++;
	lane.flags |= SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	lane.flags = SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH;
	submission.tokens_per_sequence = 1u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	submission.tokens_per_sequence = 0u;
	submission.row_count = submission.token_count = submission.new_token_count = 1u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	submission.row_count = submission.token_count = submission.new_token_count = 0u;
	submission.hidden_output_address = &token_id;
	submission.hidden_output_bytes = sizeof(token_id);
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	submission.hidden_output_address = 0;
	submission.hidden_output_bytes = 0u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_OK);

}

static void TestPreparationRequiresPrefetch(void)
{
	SparkModelServingAdapterDescriptor descriptor;
	SparkModelServingAdapterInterface adapter_interface;
	SparkModelServingSubmission submission;
	uint32_t adapter_state;
	TestBuildDescriptor(&descriptor);
	memset(&adapter_interface,0,sizeof(adapter_interface));
	memset(&submission,0,sizeof(submission));
	adapter_interface.descriptor = &descriptor;
	adapter_interface.validate_submission = TestValidateSubmission;
	adapter_interface.prefetch = TestPrefetch;
	adapter_state = 1u;
	TestPrefetchCallCount = 0u;
	TestPrefetchStatus = SPARK_STATUS_OK;
	assert(SparkModelServingAdapterPrepareSubmission(&adapter_interface,&adapter_state,&submission) == SPARK_STATUS_OK);
	assert(TestPrefetchCallCount == 1u);
	TestPrefetchStatus = SPARK_STATUS_BUSY;
	assert(SparkModelServingAdapterPrepareSubmission(&adapter_interface,&adapter_state,&submission) == SPARK_STATUS_BUSY);
	assert(TestPrefetchCallCount == 2u);
	adapter_interface.prefetch = 0;
	assert(SparkModelServingAdapterPrepareSubmission(&adapter_interface,&adapter_state,&submission) == SPARK_STATUS_ABI_MISMATCH);
}

static void TestDriverCacheLaneMapping(void)
{
	SparkModelServingSubmission submission;
	SparkModelServingLane serving_lanes[2];
	SparkModelDriverCacheLane driver_lanes[2];
	uint32_t lane_count;
	memset(&submission,0,sizeof(submission));
	memset(serving_lanes,0,sizeof(serving_lanes));
	serving_lanes[0].sequence_id = 101u;
	serving_lanes[0].sequence_position = 128u;
	serving_lanes[0].request_generation = 1001u;
	serving_lanes[0].step_generation = 2001u;
	serving_lanes[0].resident_sequence_slot = 7u;
	serving_lanes[0].context_token_count = 256u;
	serving_lanes[0].cache_prefix_token_count = 128u;
	serving_lanes[0].cache_publish_token_count = 256u;
	serving_lanes[0].cache_prefix_identity.sha256[0] = 1u;
	serving_lanes[0].cache_publish_identity.sha256[0] = 2u;
	serving_lanes[0].flags = SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX |
		SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH;
	serving_lanes[1].sequence_id = 102u;
	serving_lanes[1].sequence_position = 5u;
	serving_lanes[1].request_generation = 1002u;
	serving_lanes[1].step_generation = 2002u;
	serving_lanes[1].resident_sequence_slot = 8u;
	serving_lanes[1].context_token_count = 6u;
	submission.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	submission.descriptor_bytes = SPARK_MODEL_SERVING_SUBMISSION_BYTES;
	submission.work_kind = SPARK_MODEL_SERVING_WORK_KIND_DECODE;
	submission.tokens_per_sequence = 1u;
	submission.active_sequence_count = 2u;
	submission.lane_count = 2u;
	submission.lanes = serving_lanes;
	assert(SparkModelServingAdapterBuildDriverCacheLanes(&submission,driver_lanes,2u,&lane_count) == SPARK_STATUS_OK);
	assert(lane_count == 2u);
	assert(driver_lanes[0].flags == (SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX | SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH));
	assert(driver_lanes[0].request_generation == 1001u);
	assert(driver_lanes[0].step_generation == 2001u);
	assert(driver_lanes[0].prefix_token_count == 128u);
	assert(driver_lanes[0].publish_identity.sha256[0] == 2u);
	assert(driver_lanes[0].block_identity_count == 0u && driver_lanes[0].block_identities == 0);
	assert(driver_lanes[1].flags == 0u);
	assert(driver_lanes[1].request_generation == 1002u);
	assert(driver_lanes[1].step_generation == 2002u);
	{
		SparkModelServingCacheIdentity identities[2];
		memset(identities,0,sizeof(identities));
		identities[1].sha256[0] = 5u;
		serving_lanes[0].cache_block_identity_first = 1u;
		serving_lanes[0].cache_block_identity_count = 1u;
		submission.cache_block_identity_count = 2u;
		submission.cache_block_identities = identities;
		assert(SparkModelServingAdapterBuildDriverCacheLanes(&submission,driver_lanes,2u,&lane_count) == SPARK_STATUS_OK);
		assert(driver_lanes[0].block_identity_count == 1u && driver_lanes[0].block_identities != 0 && driver_lanes[0].block_identities[0].sha256[0] == 5u);
		serving_lanes[0].cache_block_identity_first = serving_lanes[0].cache_block_identity_count = 0u;
		submission.cache_block_identity_count = 0u;
		submission.cache_block_identities = 0;
	}
	submission.work_kind = SPARK_MODEL_SERVING_WORK_KIND_RELEASE;
	assert(SparkModelServingAdapterBuildDriverCacheLanes(&submission,driver_lanes,2u,&lane_count) == SPARK_STATUS_OK);
	assert(driver_lanes[0].flags == SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_RELEASE);
	assert(driver_lanes[0].block_identity_count == 0u && driver_lanes[0].block_identities == 0);
	assert(driver_lanes[0].prefix_token_count == 0u);
	assert(SparkModelServingAdapterBuildDriverCacheLanes(&submission,driver_lanes,1u,&lane_count) == SPARK_STATUS_INVALID_ARGUMENT);
}

static void TestDriverCacheAdmissionIdentity(void)
{
	SparkModelDriverAdmissionRequest request;
	SparkModelDriverCacheLane lane;
	memset(&request,0,sizeof(request));
	memset(&lane,0,sizeof(lane));
	request.descriptor_bytes = sizeof(request);
	request.program_id = 1u;
	request.submission_id = 10u;
	request.control_generation = 11u;
	request.transaction_id = 12u;
	request.request_generation = 13u;
	request.step_generation = 14u;
	request.active_slot_count = 1u;
	request.admission_flags =
		SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE;
	request.cache_lane_count = 1u;
	request.cache_lanes = &lane;
	lane.sequence_id = 20u;
	lane.request_generation = request.request_generation;
	lane.step_generation = request.step_generation;
	lane.resident_sequence_slot = 0u;
	lane.context_token_count = 1u;
	assert(SparkModelDriverAdmissionRequestIsValid(&request) != 0u);
	request.submission_id = 0u;
	assert(SparkModelDriverAdmissionRequestIsValid(&request) == 0u);
	request.submission_id = 10u;
	lane.request_generation++;
	assert(SparkModelDriverAdmissionRequestIsValid(&request) != 0u);
	lane.request_generation = 0u;
	assert(SparkModelDriverAdmissionRequestIsValid(&request) == 0u);
	lane.request_generation = request.request_generation + 1u;
	request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT;
	assert(SparkModelDriverAdmissionRequestIsValid(&request) != 0u);
	request.admission_flags = SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT;
	assert(SparkModelDriverAdmissionRequestIsValid(&request) != 0u);
	request.admission_flags = 0u;
	assert(SparkModelDriverAdmissionRequestIsValid(&request) != 0u);
	request.transaction_id = 0u;
	assert(SparkModelDriverAdmissionRequestIsValid(&request) == 0u);
	request.transaction_id = 12u;
	request.frame_flags = SPARK_MODEL_DRIVER_FRAME_FLAG_CACHE_PUBLISH;
	lane.flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH;
	lane.sequence_position = lane.context_token_count = lane.publish_token_count = 8u;
	lane.publish_identity.sha256[0] = 9u;
	assert(SparkModelDriverAdmissionRequestIsValid(&request) != 0u);
	request.new_token_count = 1u;
	assert(SparkModelDriverAdmissionRequestIsValid(&request) == 0u);
	request.new_token_count = 0u;
	request.frame_flags |= SPARK_MODEL_DRIVER_FRAME_FLAG_CACHE_RELEASE;
	assert(SparkModelDriverAdmissionRequestIsValid(&request) == 0u);
	request.frame_flags = SPARK_MODEL_DRIVER_FRAME_FLAG_CACHE_PUBLISH;
	lane.sequence_position--;
	assert(SparkModelDriverAdmissionRequestIsValid(&request) == 0u);
	lane.sequence_position++;
	lane.flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH | SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS;
	assert(SparkModelDriverAdmissionRequestIsValid(&request) != 0u);
	lane.flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS;
	assert(SparkModelDriverAdmissionRequestIsValid(&request) == 0u);
	lane.flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH | SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS | SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STAGED;
	assert(SparkModelDriverCacheLaneIsValid(&lane) != 0u && SparkModelDriverAdmissionRequestIsValid(&request) != 0u);
	lane.flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH | SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STAGED;
	assert(SparkModelDriverCacheLaneIsValid(&lane) == 0u && SparkModelDriverAdmissionRequestIsValid(&request) == 0u);
	lane.flags = 0u;
	assert(SparkModelDriverAdmissionRequestIsValid(&request) == 0u);

}

static void TestRuntimeSubmissionValidation(void)
{
	SparkModelServingAdapterDescriptor descriptor;
	SparkModelServingRuntimeLimits limits;
	SparkModelServingSubmission submission;
	SparkModelServingLane lanes[2];
	uint32_t token_ids[2],row_lanes[2];
	uint64_t row_positions[2],row_sequences[2];
	TestBuildDescriptor(&descriptor);
	descriptor.max_output_token_count = 2u;
	memset(&limits,0,sizeof(limits));
	limits.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	limits.descriptor_bytes = SPARK_MODEL_SERVING_RUNTIME_LIMITS_BYTES;
	limits.max_inflight_submission_count = 2u;
	limits.max_active_sequence_count = 2u;
	limits.max_input_row_count = 2u;
	limits.resident_sequence_capacity = 8u;
	limits.kv_logical_page_capacity = 32u;
	limits.kv_physical_page_capacity = 8u;
	limits.output_vocabulary = 32000u;
	memset(lanes,0,sizeof(lanes));
	lanes[0].request_id = 10u;
	lanes[0].request_generation = 1u;
	lanes[0].step_generation = 1u;
	lanes[0].sequence_id = 100u;
	lanes[0].resident_sequence_slot = 7u;
	lanes[0].flags = SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN;
	lanes[1].request_id = 11u;
	lanes[1].request_generation = 1u;
	lanes[1].step_generation = 1u;
	lanes[1].sequence_id = 101u;
	lanes[1].resident_sequence_slot = 3u;
	lanes[1].flags = SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN;
	token_ids[0] = 20u;
	token_ids[1] = 21u;
	row_lanes[0] = 0u;
	row_lanes[1] = 1u;
	row_positions[0] = 0u;
	row_positions[1] = 0u;
	row_sequences[0] = 100u;
	row_sequences[1] = 101u;
	memset(&submission,0,sizeof(submission));
	submission.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	submission.descriptor_bytes = SPARK_MODEL_SERVING_SUBMISSION_BYTES;
	submission.work_kind = SPARK_MODEL_SERVING_WORK_KIND_DECODE;
	submission.tokens_per_sequence = 1u;
	submission.submission_id = 10u;
	submission.request_id = 10u;
	submission.sequence_id = 100u;
	submission.control_generation = 1u;
	submission.transaction_id = 2u;
	submission.dispatch_generation = 3u;
	submission.request_generation = 1u;
	submission.step_generation = 4u;
	submission.active_sequence_count = 2u;
	submission.new_token_count = 2u;
	submission.lane_count = 2u;
	submission.row_count = 2u;
	submission.token_count = 2u;
	submission.lanes = lanes;
	submission.token_ids = token_ids;
	submission.row_lane_indices = row_lanes;
	submission.row_positions = row_positions;
	submission.row_sequence_ids = row_sequences;
	assert(SparkModelServingAdapterValidateRuntimeSubmission(&descriptor,&limits,&submission) == SPARK_STATUS_OK);
	lanes[1].flags = 0u;
	assert(SparkModelServingAdapterValidateRuntimeSubmission(&descriptor,&limits,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	lanes[1].flags = SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN;
	lanes[1].resident_sequence_slot = 7u;
	assert(SparkModelServingAdapterValidateRuntimeSubmission(&descriptor,&limits,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	lanes[1].resident_sequence_slot = 3u;
	limits.resident_sequence_capacity = 4u;
	assert(SparkModelServingAdapterValidateRuntimeSubmission(&descriptor,&limits,&submission) == SPARK_STATUS_CAPACITY_EXCEEDED);
	limits.resident_sequence_capacity = 8u;
	memset(&lanes[1],0,sizeof(lanes[1]));
	lanes[1].resident_sequence_slot = SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT;
	submission.active_sequence_count = 1u;
	submission.new_token_count = 1u;
	submission.row_count = 1u;
	submission.token_count = 1u;
	assert(SparkModelServingAdapterValidateRuntimeSubmission(&descriptor,&limits,&submission) == SPARK_STATUS_OK);
	lanes[1].resident_sequence_slot = 0u;
	assert(SparkModelServingAdapterValidateRuntimeSubmission(&descriptor,&limits,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
}

typedef struct TestPrevalidatedCase
{
	SparkModelServingSubmission submission;
	SparkModelServingLane lanes[3];
	SparkModelServingCacheIdentity identities[1];
	uint32_t token_ids[3];
	uint32_t row_lanes[3];
	uint64_t row_positions[3];
	uint64_t row_sequences[3];
} TestPrevalidatedCase;

static void TestPrevalidatedCaseBuild(TestPrevalidatedCase *test)
{
	uint32_t lane;
	memset(test,0,sizeof(*test));
	for (lane=0u; lane<2u; lane++)
	{
		test->lanes[lane].request_id = 10u + lane;
		test->lanes[lane].request_generation = 1u;
		test->lanes[lane].step_generation = 1u;
		test->lanes[lane].sequence_id = 100u + lane;
		test->lanes[lane].sequence_position = 5u;
		test->lanes[lane].context_token_count = 6u;
		test->lanes[lane].resident_sequence_slot = lane == 0u ? 63u : 64u;
		test->lanes[lane].flags = SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN;
		test->token_ids[lane] = 20u + lane;
		test->row_lanes[lane] = lane;
		test->row_positions[lane] = 5u;
		test->row_sequences[lane] = 100u + lane;
	}
	test->lanes[2].resident_sequence_slot = SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT;
	test->submission.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	test->submission.descriptor_bytes = SPARK_MODEL_SERVING_SUBMISSION_BYTES;
	test->submission.work_kind = SPARK_MODEL_SERVING_WORK_KIND_DECODE;
	test->submission.tokens_per_sequence = 1u;
	test->submission.submission_id = 10u;
	test->submission.request_id = 10u;
	test->submission.sequence_id = 100u;
	test->submission.control_generation = 1u;
	test->submission.transaction_id = 2u;
	test->submission.dispatch_generation = 3u;
	test->submission.request_generation = 1u;
	test->submission.step_generation = 4u;
	test->submission.active_sequence_count = 2u;
	test->submission.new_token_count = 2u;
	test->submission.lane_count = 3u;
	test->submission.row_count = 2u;
	test->submission.token_count = 2u;
	test->submission.lanes = test->lanes;
	test->submission.token_ids = test->token_ids;
	test->submission.row_lane_indices = test->row_lanes;
	test->submission.row_positions = test->row_positions;
	test->submission.row_sequence_ids = test->row_sequences;
}

static void TestPrevalidatedAgrees(const SparkModelServingAdapterDescriptor *descriptor,const SparkModelServingRuntimeLimits *limits,const TestPrevalidatedCase *test,SparkStatus expected)
{
	assert(SparkModelServingAdapterValidateRuntimeSubmission(descriptor,limits,&test->submission) == expected);
	assert(SparkModelServingAdapterValidateRuntimeSubmissionPrevalidated(descriptor,limits,&test->submission) == expected);
}

static void TestPrevalidatedRefusesWhatRuntimeValidationRefuses(void)
{
	SparkModelServingAdapterDescriptor descriptor;
	SparkModelServingRuntimeLimits limits;
	TestPrevalidatedCase test;
	TestBuildDescriptor(&descriptor);
	descriptor.max_output_token_count = 4u;
	memset(&limits,0,sizeof(limits));
	limits.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	limits.descriptor_bytes = SPARK_MODEL_SERVING_RUNTIME_LIMITS_BYTES;
	limits.max_inflight_submission_count = 2u;
	limits.max_active_sequence_count = 3u;
	limits.max_input_row_count = 3u;
	limits.resident_sequence_capacity = 128u;
	limits.kv_logical_page_capacity = 256u;
	limits.kv_physical_page_capacity = 128u;
	limits.output_vocabulary = 32000u;
	TestPrevalidatedCaseBuild(&test);
	TestPrevalidatedAgrees(&descriptor,&limits,&test,SPARK_STATUS_OK);
	test.lanes[1].resident_sequence_slot = 63u;
	TestPrevalidatedAgrees(&descriptor,&limits,&test,SPARK_STATUS_INVALID_ARGUMENT);
	TestPrevalidatedCaseBuild(&test);
	test.lanes[0].resident_sequence_slot = 64u;
	TestPrevalidatedAgrees(&descriptor,&limits,&test,SPARK_STATUS_INVALID_ARGUMENT);
	TestPrevalidatedCaseBuild(&test);
	test.lanes[1].resident_sequence_slot = 200u;
	TestPrevalidatedAgrees(&descriptor,&limits,&test,SPARK_STATUS_CAPACITY_EXCEEDED);
	TestPrevalidatedCaseBuild(&test);
	test.lanes[1].resident_sequence_slot = 600u;
	TestPrevalidatedAgrees(&descriptor,&limits,&test,SPARK_STATUS_INVALID_ARGUMENT);
	TestPrevalidatedCaseBuild(&test);
	test.lanes[1].flags = 0u;
	TestPrevalidatedAgrees(&descriptor,&limits,&test,SPARK_STATUS_INVALID_ARGUMENT);
	TestPrevalidatedCaseBuild(&test);
	test.lanes[2].request_id = 9u;
	TestPrevalidatedAgrees(&descriptor,&limits,&test,SPARK_STATUS_INVALID_ARGUMENT);
	TestPrevalidatedCaseBuild(&test);
	test.row_lanes[1] = 2u;
	TestPrevalidatedAgrees(&descriptor,&limits,&test,SPARK_STATUS_INVALID_ARGUMENT);
	TestPrevalidatedCaseBuild(&test);
	test.row_sequences[1] = 100u;
	TestPrevalidatedAgrees(&descriptor,&limits,&test,SPARK_STATUS_INVALID_ARGUMENT);
	TestPrevalidatedCaseBuild(&test);
	test.row_lanes[1] = 0u;
	test.row_sequences[1] = 100u;
	TestPrevalidatedAgrees(&descriptor,&limits,&test,SPARK_STATUS_INVALID_ARGUMENT);
	TestPrevalidatedCaseBuild(&test);
	test.lanes[0].flags |= SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX;
	TestPrevalidatedAgrees(&descriptor,&limits,&test,SPARK_STATUS_INVALID_ARGUMENT);
	TestPrevalidatedCaseBuild(&test);
	test.lanes[0].cache_block_identity_count = 1u;
	test.submission.cache_block_identity_count = 1u;
	test.submission.cache_block_identities = test.identities;
	TestPrevalidatedAgrees(&descriptor,&limits,&test,SPARK_STATUS_INVALID_ARGUMENT);
	TestPrevalidatedCaseBuild(&test);
	test.submission.submission_id = 0u;
	TestPrevalidatedAgrees(&descriptor,&limits,&test,SPARK_STATUS_INVALID_ARGUMENT);
	TestPrevalidatedCaseBuild(&test);
	test.submission.descriptor_bytes = 1u;
	TestPrevalidatedAgrees(&descriptor,&limits,&test,SPARK_STATUS_ABI_MISMATCH);
	TestPrevalidatedCaseBuild(&test);
	test.submission.tokens_per_sequence = 2u;
	TestPrevalidatedAgrees(&descriptor,&limits,&test,SPARK_STATUS_UNSUPPORTED);
	TestPrevalidatedCaseBuild(&test);
	limits.max_active_sequence_count = 2u;
	limits.max_input_row_count = 2u;
	TestPrevalidatedAgrees(&descriptor,&limits,&test,SPARK_STATUS_CAPACITY_EXCEEDED);
	test.submission.lane_count = 2u;
	TestPrevalidatedAgrees(&descriptor,&limits,&test,SPARK_STATUS_OK);
	limits.max_input_row_count = 1u;
	limits.max_active_sequence_count = 1u;
	TestPrevalidatedAgrees(&descriptor,&limits,&test,SPARK_STATUS_CAPACITY_EXCEEDED);
}

static void TestCompletionFill(SparkModelServingCompletion *completion,uint32_t tokens,uint32_t stride,uint32_t extension_bytes,uint32_t seed)
{
	uint32_t index;
	memset(completion,0,sizeof(*completion));
	completion->abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	completion->descriptor_bytes = SPARK_MODEL_SERVING_COMPLETION_BYTES;
	completion->status = SPARK_STATUS_OK;
	completion->completion_flags = SPARK_MODEL_SERVING_COMPLETION_FLAG_TOKEN_IDS | (extension_bytes != 0u ? SPARK_MODEL_SERVING_COMPLETION_FLAG_MODEL_EXTENSION : 0u);
	completion->submission_id = seed;
	completion->request_id = seed + 1u;
	completion->step_generation = seed + 2u;
	completion->residency.word0 = seed + 3u;
	completion->accepted_token_count = tokens;
	completion->token_count = tokens;
	completion->tokens_per_sequence = 1u;
	for (index=0u; index<tokens; index++)
		completion->token_ids[index] = seed * 1000u + index;
	completion->logprob_stride = stride;
	completion->logprob_entry_count = tokens * stride;
	for (index=0u; index<tokens * stride; index++)
	{
		completion->logprobs[index].token = seed + index;
		completion->logprobs[index].logprob = -0.5f * (float)(index + 1u);
	}
	completion->model_extension_kind = extension_bytes != 0u ? 7u : 0u;
	completion->model_extension_bytes = extension_bytes;
	for (index=0u; index<extension_bytes; index++)
		completion->model_extension[index] = (uint8_t)(seed + index);
	completion->queue_delay_ns = seed + 4u;
	completion->service_time_ns = seed + 5u;
	completion->device_memcpy_bytes = seed + 6u;
	completion->host_staging_bytes = seed + 7u;
}

static void TestCompletionCopyTouchesOnlyUsedRanges(void)
{
	static SparkModelServingCompletion large,small,copy,zero;
	TestCompletionFill(&large,300u,4u,100u,3u);
	TestCompletionFill(&small,2u,1u,1u,9u);
	memset(&copy,0,sizeof(copy));
	memset(&zero,0,sizeof(zero));
	SparkModelServingCompletionCopy(&copy,&large);
	assert(memcmp(&copy,&large,sizeof(copy)) == 0);
	SparkModelServingCompletionCopy(&copy,&small);
	assert(memcmp(&copy,&small,sizeof(copy)) == 0);
	SparkModelServingCompletionCopy(&copy,&large);
	SparkModelServingCompletionReset(&copy);
	assert(memcmp(&copy,&zero,sizeof(copy)) == 0);
	SparkModelServingCompletionCopy(&copy,&copy);
	assert(memcmp(&copy,&zero,sizeof(copy)) == 0);
}

static void TestEmitRowSelection(void)
{
	static SparkModelServingLane lanes[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT];
	static uint32_t row_lanes[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT * 2u];
	static uint32_t emit_rows[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT];
	static uint32_t emit_lanes[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT];
	static uint64_t row_positions[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT * 2u];
	static uint64_t row_sequences[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT * 2u];
	SparkModelServingSubmission submission;
	uint32_t emit_count,lane,row;
	memset(&submission,0,sizeof(submission));
	memset(lanes,0,sizeof(lanes));
	for (lane=0u; lane<SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT; lane++)
	{
		lanes[lane].sequence_id = 1000u + lane;
		lanes[lane].context_token_count = lane == 0u ? 1u : 2u;
		row_lanes[lane] = lane;
		row_positions[lane] = 0u;
		row_sequences[lane] = lanes[lane].sequence_id;
	}
	lanes[0].flags = SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN;
	row = SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT;
	for (lane=1u; lane<SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT; lane++)
	{
		row_lanes[row] = lane;
		row_positions[row] = 1u;
		row_sequences[row] = lanes[lane].sequence_id;
		row++;
	}
	submission.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	submission.descriptor_bytes = SPARK_MODEL_SERVING_SUBMISSION_BYTES;
	submission.work_kind = SPARK_MODEL_SERVING_WORK_KIND_PREFILL;
	submission.active_sequence_count = SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT;
	submission.lane_count = SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT;
	submission.row_count = row;
	submission.lanes = lanes;
	submission.row_lane_indices = row_lanes;
	submission.row_positions = row_positions;
	submission.row_sequence_ids = row_sequences;
	assert(SparkModelServingAdapterSelectEmitRows(&submission,emit_rows,emit_lanes,SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT,&emit_count) == SPARK_STATUS_OK);
	assert(emit_count == 1u);
	assert(emit_rows[0] == 0u);
	assert(emit_lanes[0] == 0u);
	for (lane=0u; lane<SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT; lane++)
		lanes[lane].flags = SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN;
	assert(SparkModelServingAdapterSelectEmitRows(&submission,emit_rows,emit_lanes,SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT - 1u,&emit_count) == SPARK_STATUS_CAPACITY_EXCEEDED);
	assert(emit_count == 0u);
	assert(SparkModelServingAdapterSelectEmitRows(&submission,emit_rows,emit_lanes,SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT,&emit_count) == SPARK_STATUS_OK);
	assert(emit_count == SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT);
	assert(emit_rows[0] == 0u && emit_lanes[0] == 0u);
	assert(emit_rows[1] == SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT && emit_lanes[1] == 1u);
	assert(emit_rows[emit_count - 1u] == row - 1u);
	assert(SparkModelServingAdapterSelectEmitRows(&submission,0,0,0u,&emit_count) == SPARK_STATUS_OK);
	assert(emit_count == SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT);
	lanes[7].flags |= UINT32_C(0x80000000);
	assert(SparkModelServingAdapterSelectEmitRows(&submission,emit_rows,emit_lanes,SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT,&emit_count) == SPARK_STATUS_INVALID_ARGUMENT);
	lanes[7].flags = SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN;
	row_positions[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT + 6u] = 2u;
	assert(SparkModelServingAdapterSelectEmitRows(&submission,emit_rows,emit_lanes,SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT,&emit_count) == SPARK_STATUS_INVALID_ARGUMENT);
}

static void TestMaximumRoundMajorRowLayout(void)
{
	static uint32_t row_lanes[SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT];
	static uint32_t occurrences[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT];
	static uint32_t last_rows[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT];
	SparkRowLayoutDenseLaneContext dense;
	uint32_t lane,row;
	dense.lane_count = SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT;
	for (lane=0u; lane<dense.lane_count; lane++)
		row_lanes[lane] = lane;
	for (row=dense.lane_count; row<SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT; row++)
		row_lanes[row] = 0u;
	assert(SparkRowLayoutValidateRoundMajor(SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT,dense.lane_count,row_lanes,SparkRowLayoutDenseLaneOrdinal,&dense,occurrences,last_rows) == SPARK_STATUS_OK);
	assert(occurrences[0] == SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT - dense.lane_count + 1u);
	assert(last_rows[0] == SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT - 1u);
	assert(last_rows[dense.lane_count - 1u] == dense.lane_count - 1u);
	assert(SparkRowLayoutRoundMajorWaveRowCount(0u,SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT,row_lanes,SparkRowLayoutDenseLaneOrdinal,&dense) == dense.lane_count);
	assert(SparkRowLayoutRoundMajorWaveRowCount(dense.lane_count,SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT,row_lanes,SparkRowLayoutDenseLaneOrdinal,&dense) == 1u);
	row_lanes[0] = 1u;
	assert(SparkRowLayoutValidateRoundMajor(SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT,dense.lane_count,row_lanes,SparkRowLayoutDenseLaneOrdinal,&dense,occurrences,last_rows) == SPARK_STATUS_INVALID_ARGUMENT);
}

static void TestCompletionValidation(void)
{
	SparkModelServingAdapterDescriptor descriptor;
	SparkModelServingCompletion completion;
	SparkModelDriverResidencyToken residency;
	TestBuildDescriptor(&descriptor);
	memset(&completion,0,sizeof(completion));
	memset(&residency,0,sizeof(residency));
	completion.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	completion.descriptor_bytes = SPARK_MODEL_SERVING_COMPLETION_BYTES;
	completion.status = SPARK_STATUS_OK;
	completion.submission_id = 9u;
	completion.control_generation = 1u;
	completion.transaction_id = 2u;
	completion.dispatch_generation = 3u;
	completion.request_generation = 1u;
	completion.step_generation = 4u;
	completion.completion_flags = SPARK_MODEL_SERVING_COMPLETION_FLAG_TOKEN_IDS;
	completion.tokens_per_sequence = 1u;
	completion.token_count = 1u;
	assert(SparkModelServingAdapterValidateCompletion(&descriptor,&completion) == SPARK_STATUS_OK);
	completion.completion_flags = 0u;
	assert(SparkModelServingAdapterValidateCompletion(&descriptor,&completion) == SPARK_STATUS_INVALID_ARGUMENT);
	completion.completion_flags = SPARK_MODEL_SERVING_COMPLETION_FLAG_TOKEN_IDS;
	completion.token_count = 2u;
	assert(SparkModelServingAdapterValidateCompletion(&descriptor,&completion) == SPARK_STATUS_INVALID_ARGUMENT);
	completion.token_count = 1u;
	completion.logprob_stride = 2u;
	completion.logprob_entry_count = 2u;
	assert(SparkModelServingAdapterValidateCompletion(&descriptor,&completion) == SPARK_STATUS_INVALID_ARGUMENT);
	descriptor.capability_flags |= SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_LOGPROBS;
	assert(SparkModelServingAdapterValidateCompletion(&descriptor,&completion) == SPARK_STATUS_OK);
	completion.logprob_entry_count = 3u;
	assert(SparkModelServingAdapterValidateCompletion(&descriptor,&completion) == SPARK_STATUS_INVALID_ARGUMENT);
	completion.logprob_stride = completion.logprob_entry_count = SPARK_SAMPLING_MAX_LOGPROBS + 1u;
	assert(SparkModelServingAdapterValidateCompletion(&descriptor,&completion) == SPARK_STATUS_INVALID_ARGUMENT);
	completion.logprob_stride = completion.logprob_entry_count = 0u;
	descriptor.capability_flags &= ~SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_LOGPROBS;
	assert(SparkModelServingAdapterValidateStageCompletion(&descriptor,12u,
		SPARK_MODEL_SERVING_WORK_KIND_DECODE,1u,1u,&residency,
		&completion) == SPARK_STATUS_OK);
	assert(SparkModelServingAdapterValidateStageCompletion(&descriptor,12u,
		SPARK_MODEL_SERVING_WORK_KIND_DECODE,1u,0u,&residency,
		&completion) == SPARK_STATUS_INVALID_ARGUMENT);
	descriptor.capability_flags |= SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH;
	completion.completion_flags = 0u;
	completion.token_count = completion.tokens_per_sequence = 0u;
	assert(SparkModelServingAdapterValidateStageCompletion(&descriptor,0u,
		SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH,1u,0u,&residency,&completion) == SPARK_STATUS_OK);
	completion.accepted_token_count = 1u;
	assert(SparkModelServingAdapterValidateStageCompletion(&descriptor,0u,
		SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH,1u,0u,&residency,&completion) == SPARK_STATUS_SCHEMA_ERROR);

}

static void TestHybridCompletionGroups(void)
{
    SparkModelServingAdapterDescriptor descriptor;
    SparkModelServingCompletion completion = {0};
    SparkModelDriverResidencyToken residency = {0};
    completion.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
    completion.descriptor_bytes = SPARK_MODEL_SERVING_COMPLETION_BYTES;
    completion.submission_id = completion.control_generation = completion.transaction_id = 1u;
    completion.dispatch_generation = completion.request_generation = completion.step_generation = 1u;
    for (uint32_t group = 2u; group <= 16u; group *= 2u)
    {
        TestBuildDescriptor(&descriptor);
        descriptor.capability_flags |= SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT | SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP;
        descriptor.stage_count = 16u;
        descriptor.layer_count = 16u / group;
        descriptor.parallel_group_size = group;
        for (uint32_t rank = 0u; rank < 16u; rank++) descriptor.stage_layer_counts[rank] = 1u;
        for (uint32_t rank = 0u; rank < 16u; rank++)
        {
            completion.completion_flags = SPARK_MODEL_SERVING_COMPLETION_FLAG_TOKEN_IDS;
            completion.tokens_per_sequence = completion.token_count = 1u;
            SparkStatus expected = rank >= 16u - group ? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR;
            assert(SparkModelServingAdapterValidateStageCompletion(&descriptor,rank,SPARK_MODEL_SERVING_WORK_KIND_DECODE,1u,1u,&residency,&completion) == expected);
            completion.completion_flags = completion.tokens_per_sequence = completion.token_count = 0u;
            expected = rank == 15u ? SPARK_STATUS_SCHEMA_ERROR : SPARK_STATUS_OK;
            assert(SparkModelServingAdapterValidateStageCompletion(&descriptor,rank,SPARK_MODEL_SERVING_WORK_KIND_DECODE,1u,1u,&residency,&completion) == expected);
        }
    }
}

static void TestDynamicAdapterCompletion(void *context,const SparkModelServingCompletion *completion)
{
	uint32_t *count = (uint32_t *)context;
	assert(count != 0 && completion != 0 && completion->status == SPARK_STATUS_OK);
	(*count)++;
}

static void TestDynamicAdapterResetAbortsPrepared(void)
{
	SparkModelServingAdapterDynamicLibrary library;
	SparkModelServingAdapterConfiguration config;
	SparkModelServingSubmission submission;
	SparkModelServingLane lane;
	uint32_t token_id = 11u,row_lane = 0u,completed = 0u,dummy_stream = 1u;
	uint64_t row_pos = 0u,row_seq = 7u;
	uint8_t hidden_out[128],sideband_out[16];
	void *state = 0;
	assert(SparkModelServingAdapterLoadInterfaceFromSharedObject(TEST_MODEL_SERVING_ADAPTER_MODULE_PATH,0u,&library) == SPARK_STATUS_OK);
	memset(&config,0,sizeof(config));
	config.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	config.descriptor_bytes = SPARK_MODEL_SERVING_ADAPTER_CONFIGURATION_BYTES;
	config.runtime_limits.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	config.runtime_limits.descriptor_bytes = SPARK_MODEL_SERVING_RUNTIME_LIMITS_BYTES;
	config.runtime_limits.max_inflight_submission_count = 2u;
	config.runtime_limits.max_active_sequence_count = 16u;
	config.runtime_limits.max_input_row_count = 32u;
	config.runtime_limits.resident_sequence_capacity = 32u;
	config.runtime_limits.kv_logical_page_capacity = 256u;
	config.runtime_limits.kv_physical_page_capacity = 32u;
	config.runtime_limits.output_vocabulary = 32000u;
	config.stage_index = 0u;
	config.runtime_root = ".";
	config.node_id = "node0";
	config.node_target = "local";
	config.adapter_configuration_path = "tests/fixtures/model_serving_adapter_config.json";
	config.driver_shared_object_path = TEST_MODEL_SERVING_ADAPTER_MODULE_PATH;
	config.driver_program_name = library.adapter_interface.descriptor->driver_program_name;
	config.execution_stream = (SparkDeviceQueue *)&dummy_stream;
	config.completion_function = TestDynamicAdapterCompletion;
	config.completion_context = &completed;
	assert(library.adapter_interface.initialize(&config,&state) == SPARK_STATUS_OK && state != 0);
	memset(&lane,0,sizeof(lane));
	lane.request_id = 1u;
	lane.request_generation = 1u;
	lane.step_generation = 1u;
	lane.sequence_id = 7u;
	lane.resident_sequence_slot = 0u;
	lane.flags = SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN;
	lane.sequence_position = 0u;
	lane.context_token_count = 1u;
	lane.input_token_id = 11u;
	memset(&submission,0,sizeof(submission));
	submission.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	submission.descriptor_bytes = SPARK_MODEL_SERVING_SUBMISSION_BYTES;
	submission.work_kind = SPARK_MODEL_SERVING_WORK_KIND_PREFILL;
	submission.tokens_per_sequence = 1u;
	submission.submission_id = 1u;
	submission.request_id = 1u;
	submission.sequence_id = 7u;
	submission.control_generation = 1u;
	submission.transaction_id = 1u;
	submission.dispatch_generation = 1u;
	submission.request_generation = 1u;
	submission.step_generation = 1u;
	submission.active_sequence_count = 1u;
	submission.lane_count = 1u;
	submission.row_count = submission.token_count = submission.new_token_count = 1u;
	submission.lanes = &lane;
	submission.token_ids = &token_id;
	submission.row_lane_indices = &row_lane;
	submission.row_positions = &row_pos;
	submission.row_sequence_ids = &row_seq;
	submission.hidden_output_address = hidden_out;
	submission.hidden_output_bytes = sizeof(hidden_out);
	submission.boundary_sideband_output_address = sideband_out;
	submission.boundary_sideband_output_bytes = sizeof(sideband_out);
	assert(library.adapter_interface.prefetch(state,&submission,1u) == SPARK_STATUS_OK);
	assert(library.adapter_interface.reset(state,2u) == SPARK_STATUS_OK);
	submission.submission_id = 2u;
	submission.transaction_id = 2u;
	submission.control_generation = 2u;
	assert(library.adapter_interface.prefetch(state,&submission,1u) == SPARK_STATUS_OK);
	assert(library.adapter_interface.resolve_prefetch(state,&submission,SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_COMMIT) == SPARK_STATUS_OK);
	assert(library.adapter_interface.reset(state,3u) == SPARK_STATUS_OK);
	submission.control_generation = 3u;
	assert(library.adapter_interface.prefetch(state,&submission,1u) == SPARK_STATUS_OK);
	assert(library.adapter_interface.resolve_prefetch(state,&submission,SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_COMMIT) == SPARK_STATUS_OK);
	assert(library.adapter_interface.submit(state,&submission) == SPARK_STATUS_OK);
	assert(completed == 1u);
	library.adapter_interface.destroy(state);
	SparkModelServingAdapterUnloadInterface(&library);
}

static void TestDynamicLoader(void)
{
	SparkModelServingAdapterDynamicLibrary library;
	assert(SparkModelServingAdapterLoadInterfaceFromSharedObject(TEST_MODEL_SERVING_ADAPTER_MODULE_PATH,0u,&library) == SPARK_STATUS_OK);
	assert(strcmp(library.adapter_interface.descriptor->model_id,"test/model") == 0);
	SparkModelServingAdapterUnloadInterface(&library);
	assert(library.dynamic_library == 0);
	TestDynamicAdapterResetAbortsPrepared();
}

static void TestVerifySubmission(void)
{
	SparkModelServingAdapterDescriptor descriptor;
	SparkModelServingSubmission submission;
	SparkModelServingLane lanes[2];
	uint32_t token_ids[5] = {500u,700u,501u,502u,503u},row_lanes[5] = {0u,1u,0u,0u,0u};
	uint64_t row_positions[5] = {40u,9u,41u,42u,43u},row_sequences[5] = {7u,8u,7u,7u,7u};
	SparkModelDriverCacheLane cache_lanes[2];
	SparkModelServingCacheIdentity verify_identity;
	uint32_t cache_lane_count;
	uint32_t lane;
	TestBuildDescriptor(&descriptor);
	descriptor.max_output_token_count = 16u;
	descriptor.max_verify_row_count = 256u;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) == SPARK_STATUS_INVALID_ARGUMENT);
	descriptor.capability_flags |= SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATIVE_VERIFY;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) == SPARK_STATUS_INVALID_ARGUMENT);
	descriptor.capability_flags |= SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATION;
	descriptor.max_speculative_token_count = 3u;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) == SPARK_STATUS_OK);
	descriptor.max_verify_row_count = 257u;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) == SPARK_STATUS_INVALID_ARGUMENT);
	descriptor.max_verify_row_count = 3u;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) == SPARK_STATUS_INVALID_ARGUMENT);
	descriptor.max_verify_row_count = 256u;
	descriptor.max_output_token_count = 3u;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) == SPARK_STATUS_OK);
	descriptor.max_speculative_token_count = 255u;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) == SPARK_STATUS_OK);
	descriptor.max_speculative_token_count = 256u;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) == SPARK_STATUS_INVALID_ARGUMENT);
	descriptor.max_speculative_token_count = 255u;
	descriptor.max_input_row_count = 255u;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) == SPARK_STATUS_INVALID_ARGUMENT);
	descriptor.max_input_row_count = 256u;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) == SPARK_STATUS_OK);
	descriptor.max_speculative_token_count = 3u;
	descriptor.max_output_token_count = 16u;
	memset(lanes,0,sizeof(lanes));
	for (lane=0u; lane<2u; lane++)
	{
		lanes[lane].request_id = 6u + lane;
		lanes[lane].request_generation = 1u;
		lanes[lane].step_generation = 1u;
		lanes[lane].sequence_id = 7u + lane;
		lanes[lane].resident_sequence_slot = 9u + lane;
		lanes[lane].flags = SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN;
	}
	lanes[0].sequence_position = 40u;
	lanes[0].context_token_count = 44u;
	lanes[0].input_token_id = 500u;
	lanes[0].cache_block_identity_count = 1u;
	lanes[1].sequence_position = 9u;
	lanes[1].context_token_count = 10u;
	lanes[1].input_token_id = 700u;
	lanes[1].cache_block_identity_first = 1u;
	memset(&submission,0,sizeof(submission));
	submission.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	submission.descriptor_bytes = SPARK_MODEL_SERVING_SUBMISSION_BYTES;
	submission.work_kind = SPARK_MODEL_SERVING_WORK_KIND_DECODE;
	submission.flags = SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY;
	submission.tokens_per_sequence = 4u;
	submission.submission_id = 9u;
	submission.request_id = 6u;
	submission.sequence_id = 7u;
	submission.control_generation = 1u;
	submission.transaction_id = 2u;
	submission.dispatch_generation = 3u;
	submission.request_generation = 1u;
	submission.step_generation = 4u;
	submission.active_sequence_count = 2u;
	submission.lane_count = 2u;
	submission.row_count = 5u;
	submission.token_count = 5u;
	submission.new_token_count = 5u;
	submission.lanes = lanes;
	submission.token_ids = token_ids;
	submission.row_lane_indices = row_lanes;
	submission.row_positions = row_positions;
	submission.row_sequence_ids = row_sequences;
	submission.cache_block_identity_count = 1u;
	submission.cache_block_identities = &verify_identity;
	memset(&verify_identity,0x42,sizeof(verify_identity));
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_OK);
	lanes[1].flags |= SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH;
	lanes[1].cache_publish_token_count = 10u;
	memset(&lanes[1].cache_publish_identity,0x24,sizeof(lanes[1].cache_publish_identity));
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	lanes[1].flags |= SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS | SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STAGED;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	lanes[1].flags = SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN;
	lanes[1].cache_publish_token_count = 0u;
	memset(&lanes[1].cache_publish_identity,0,sizeof(lanes[1].cache_publish_identity));
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_OK);
	lanes[0].cache_block_identity_count = 0u;
	lanes[1].cache_block_identity_first = 0u;
	submission.cache_block_identity_count = 0u;
	submission.cache_block_identities = 0;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	lanes[0].cache_block_identity_count = 1u;
	lanes[1].cache_block_identity_first = 1u;
	submission.cache_block_identity_count = 1u;
	submission.cache_block_identities = &verify_identity;
	assert(SparkModelServingAdapterBuildDriverCacheLanes(&submission,cache_lanes,2u,&cache_lane_count) == SPARK_STATUS_OK && cache_lane_count == 2u);
	assert(cache_lanes[0].block_identity_count == 1u && cache_lanes[1].block_identity_count == 0u);
	assert((cache_lanes[0].flags & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_VERIFY) != 0u && (cache_lanes[1].flags & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_VERIFY) != 0u);
	assert(cache_lanes[0].context_token_count == 44u && cache_lanes[1].context_token_count == 10u);
	lanes[0].context_token_count = 41u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	lanes[0].context_token_count = 44u;
	row_lanes[0] = 1u;
	row_lanes[1] = 0u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	row_lanes[0] = 0u;
	row_lanes[1] = 1u;
	submission.flags = UINT32_C(0x80000000);
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	submission.flags = SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY;
	submission.tokens_per_sequence = 5u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_UNSUPPORTED);
	submission.tokens_per_sequence = 3u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	submission.tokens_per_sequence = 4u;
	row_positions[3] = 43u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	row_positions[3] = 42u;
	token_ids[0] = 499u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	token_ids[0] = 500u;
	token_ids[4] = SPARK_MODEL_SERVING_NO_TOKEN;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	token_ids[4] = 503u;
	submission.row_count = submission.token_count = submission.new_token_count = 4u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	submission.row_count = submission.token_count = submission.new_token_count = 5u;
	submission.work_kind = SPARK_MODEL_SERVING_WORK_KIND_PREFILL;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	submission.work_kind = SPARK_MODEL_SERVING_WORK_KIND_DECODE;
	descriptor.capability_flags &= ~SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATIVE_VERIFY;
	descriptor.max_verify_row_count = 0u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_UNSUPPORTED);
}

static void TestLongVerifySubmission(void)
{
	enum { LANES = 5u, STRIDE = 256u, ROWS = LANES * STRIDE };
	static uint32_t token_ids[ROWS],row_lanes[ROWS];
	static uint64_t row_positions[ROWS],row_sequences[ROWS];
	SparkModelServingAdapterDescriptor descriptor;
	SparkModelServingSubmission submission;
	SparkModelServingCompletion completion;
	SparkModelServingLane lanes[LANES];
	SparkModelServingCacheIdentity identities[LANES];
	uint32_t lane,row,wave;
	TestBuildDescriptor(&descriptor);
	descriptor.cache_block_token_count = 256u;
	memset(identities,0x24,sizeof(identities));
	descriptor.capability_flags |= SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATION | SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATIVE_VERIFY |
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_RESIDENT_DECODE_CHAIN | SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CONTINUE_LEASE;
	descriptor.max_speculative_token_count = STRIDE - 1u;
	descriptor.max_output_token_count = 16u;
	descriptor.max_input_row_count = ROWS;
	descriptor.max_verify_row_count = ROWS;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) == SPARK_STATUS_OK);
	assert(SparkModelServingAdapterCompletionTokenCapacity(&descriptor) == SPARK_MODEL_SERVING_ADAPTER_MAX_OUTPUT_TOKEN_COUNT);
	memset(lanes,0,sizeof(lanes));
	for (lane=0u; lane<LANES; lane++)
	{
		lanes[lane].request_id = 20u + lane;
		lanes[lane].request_generation = 1u;
		lanes[lane].step_generation = 1u;
		lanes[lane].sequence_id = 30u + lane;
		lanes[lane].resident_sequence_slot = 40u + lane;
		lanes[lane].flags = SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN;
		lanes[lane].sequence_position = 512u * (lane + 1u) + 8u;
		lanes[lane].context_token_count = 512u * (lane + 1u) + 8u + STRIDE;
		lanes[lane].input_token_id = 600u + lane;
		lanes[lane].cache_block_identity_first = lane;
		lanes[lane].cache_block_identity_count = 1u;
	}
	row = 0u;
	for (wave=0u; wave<STRIDE; wave++)
		for (lane=0u; lane<LANES; lane++)
		{
			token_ids[row] = wave == 0u ? 600u + lane : 7000u + wave;
			row_lanes[row] = lane;
			row_positions[row] = lanes[lane].sequence_position + wave;
			row_sequences[row] = lanes[lane].sequence_id;
			row++;
		}
	memset(&submission,0,sizeof(submission));
	submission.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	submission.descriptor_bytes = SPARK_MODEL_SERVING_SUBMISSION_BYTES;
	submission.work_kind = SPARK_MODEL_SERVING_WORK_KIND_DECODE;
	submission.flags = SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY;
	submission.tokens_per_sequence = STRIDE;
	submission.submission_id = 9u;
	submission.request_id = 20u;
	submission.sequence_id = 30u;
	submission.control_generation = 1u;
	submission.transaction_id = 2u;
	submission.dispatch_generation = 3u;
	submission.request_generation = 1u;
	submission.step_generation = 4u;
	submission.active_sequence_count = LANES;
	submission.lane_count = LANES;
	submission.row_count = submission.token_count = submission.new_token_count = ROWS;
	submission.lanes = lanes;
	submission.token_ids = token_ids;
	submission.row_lane_indices = row_lanes;
	submission.row_positions = row_positions;
	submission.row_sequence_ids = row_sequences;
	submission.cache_block_identity_count = LANES;
	submission.cache_block_identities = identities;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_CAPACITY_EXCEEDED);
	submission.active_sequence_count = submission.lane_count = 4u;
	submission.cache_block_identity_count = 4u;
	submission.row_count = submission.token_count = submission.new_token_count = 4u * STRIDE;
	row = 0u;
	for (wave=0u; wave<STRIDE; wave++)
		for (lane=0u; lane<4u; lane++)
		{
			token_ids[row] = wave == 0u ? 600u + lane : 7000u + wave;
			row_lanes[row] = lane;
			row_positions[row] = lanes[lane].sequence_position + wave;
			row_sequences[row] = lanes[lane].sequence_id;
			row++;
		}
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_OK);
	descriptor.max_verify_row_count = 4u * STRIDE - 1u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_CAPACITY_EXCEEDED);
	descriptor.max_verify_row_count = ROWS;
	submission.active_sequence_count = submission.lane_count = 1u;
	submission.tokens_per_sequence = 64u;
	submission.row_count = submission.token_count = submission.new_token_count = 64u;
	lanes[0].context_token_count = lanes[0].sequence_position + 64u;
	lanes[0].cache_block_identity_count = 0u;
	submission.cache_block_identity_count = 0u;
	submission.cache_block_identities = 0;
	for (row=0u; row<64u; row++)
	{
		token_ids[row] = row == 0u ? 600u : 7000u + row;
		row_lanes[row] = 0u;
		row_positions[row] = lanes[0].sequence_position + row;
		row_sequences[row] = lanes[0].sequence_id;
	}
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_OK);
	submission.flags = 0u;
	submission.tokens_per_sequence = SPARK_MODEL_SERVING_ADAPTER_MAX_TOKENS_PER_SEQUENCE + 1u;
	submission.row_count = submission.token_count = submission.new_token_count = 1u;
	lanes[0].context_token_count = lanes[0].sequence_position + 1u;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_INVALID_ARGUMENT);
	submission.tokens_per_sequence = SPARK_MODEL_SERVING_ADAPTER_MAX_TOKENS_PER_SEQUENCE;
	assert(SparkModelServingAdapterValidateSubmission(&descriptor,&submission) == SPARK_STATUS_OK);
	memset(&completion,0,sizeof(completion));
	completion.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	completion.descriptor_bytes = SPARK_MODEL_SERVING_COMPLETION_BYTES;
	completion.submission_id = 9u;
	completion.control_generation = 1u;
	completion.transaction_id = 2u;
	completion.dispatch_generation = 3u;
	completion.request_generation = 1u;
	completion.step_generation = 4u;
	completion.completion_flags = SPARK_MODEL_SERVING_COMPLETION_FLAG_TOKEN_IDS;
	completion.tokens_per_sequence = STRIDE;
	completion.token_count = 4u * STRIDE;
	assert(SparkModelServingAdapterValidateCompletion(&descriptor,&completion) == SPARK_STATUS_OK);
	completion.tokens_per_sequence = STRIDE + 1u;
	completion.token_count = 3u * (STRIDE + 1u);
	assert(SparkModelServingAdapterValidateCompletion(&descriptor,&completion) == SPARK_STATUS_INVALID_ARGUMENT);
	descriptor.capability_flags &= ~SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATIVE_VERIFY;
	descriptor.max_speculative_token_count = 7u;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) == SPARK_STATUS_INVALID_ARGUMENT);
	descriptor.max_verify_row_count = 0u;
	completion.tokens_per_sequence = SPARK_MODEL_SERVING_ADAPTER_MAX_TOKENS_PER_SEQUENCE + 1u;
	completion.token_count = SPARK_MODEL_SERVING_ADAPTER_MAX_TOKENS_PER_SEQUENCE + 1u;
	assert(SparkModelServingAdapterValidateDescriptor(&descriptor) == SPARK_STATUS_OK);
	assert(SparkModelServingAdapterCompletionTokenCapacity(&descriptor) == 16u);
	assert(SparkModelServingAdapterValidateCompletion(&descriptor,&completion) == SPARK_STATUS_INVALID_ARGUMENT);
	completion.tokens_per_sequence = 8u;
	completion.token_count = 16u;
	assert(SparkModelServingAdapterValidateCompletion(&descriptor,&completion) == SPARK_STATUS_OK);
	completion.token_count = 24u;
	assert(SparkModelServingAdapterValidateCompletion(&descriptor,&completion) == SPARK_STATUS_INVALID_ARGUMENT);
}

static void TestVerifyKeptRows(void)
{
	const uint32_t begin[3] = {0u,4u,6u},order[6] = {0u,2u,4u,5u,1u,3u};
	uint32_t inputs[6] = {10u,20u,11u,21u,12u,13u},outputs[6] = {11u,21u,12u,22u,13u,14u};
	SparkModelServingCompletion completion;
	assert(SparkModelServingVerifyKeptRows(begin,order,outputs,inputs,0u) == 4u);
	assert(SparkModelServingVerifyKeptRows(begin,order,outputs,inputs,1u) == 2u);
	outputs[2] = 99u;
	assert(SparkModelServingVerifyKeptRows(begin,order,outputs,inputs,0u) == 2u);
	outputs[0] = 98u;
	assert(SparkModelServingVerifyKeptRows(begin,order,outputs,inputs,0u) == 1u);
	outputs[1] = 97u;
	assert(SparkModelServingVerifyKeptRows(begin,order,outputs,inputs,1u) == 1u);
	memset(&completion,0,sizeof(completion));
	completion.completion_flags = SPARK_MODEL_SERVING_COMPLETION_FLAG_TOKEN_IDS;
	completion.tokens_per_sequence = 4u;
	completion.token_count = 8u;
	completion.token_ids[0] = 11u;
	completion.token_ids[1] = 12u;
	completion.token_ids[2] = SPARK_MODEL_SERVING_NO_TOKEN;
	completion.token_ids[3] = SPARK_MODEL_SERVING_NO_TOKEN;
	completion.token_ids[4] = 21u;
	completion.token_ids[5] = SPARK_MODEL_SERVING_NO_TOKEN;
	completion.token_ids[6] = SPARK_MODEL_SERVING_NO_TOKEN;
	completion.token_ids[7] = SPARK_MODEL_SERVING_NO_TOKEN;
	assert(SparkModelServingCompletionKeptRows(&completion,0u) == 2u);
	assert(SparkModelServingCompletionKeptRows(&completion,1u) == 1u);
	assert(SparkModelServingCompletionKeptRows(&completion,2u) == 0u);
	completion.token_ids[7] = 23u;
	assert(SparkModelServingCompletionKeptRows(&completion,1u) == 0u);
	completion.token_ids[4] = SPARK_MODEL_SERVING_NO_TOKEN;
	completion.token_ids[7] = SPARK_MODEL_SERVING_NO_TOKEN;
	assert(SparkModelServingCompletionKeptRows(&completion,1u) == 0u);
}

int main(void)
{
	TestDescriptor();
	TestVerifySubmission();
	TestLongVerifySubmission();
	TestVerifyKeptRows();
	TestHybridDescriptor();
	TestRuntimeLimits();
	TestIndependentPrefillCapacity();
	TestJitKvRuntimeLimits();
	TestInterfaceValidation();
	TestPreparedResolution();
	TestSubmissionValidation();
	TestPreparationRequiresPrefetch();
	TestDriverCacheLaneMapping();
	TestDriverCacheAdmissionIdentity();
	TestRuntimeSubmissionValidation();
	TestPrevalidatedRefusesWhatRuntimeValidationRefuses();
	TestCompletionCopyTouchesOnlyUsedRanges();
	TestEmitRowSelection();
	TestMaximumRoundMajorRowLayout();
	TestCompletionValidation();
	TestHybridCompletionGroups();
	TestDynamicLoader();
	return(0);
}
