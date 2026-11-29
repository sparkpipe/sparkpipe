#include "inference/runner/stage_runner.c"

#include <stdio.h>

#define LONE_HIDDEN 256u
#define LONE_VOCAB 256u
#define LONE_ROWS 2u
#define LONE_INPUT_WIDTH (3u * LONE_HIDDEN)

static int failures;
static uint32_t lone_steps;
static uint64_t lone_digest = 1469598103934665603ull;
static uint16_t lone_seen[LONE_ROWS * LONE_INPUT_WIDTH];

extern "C" {

void SparkTpDeviceCollectiveRegisterLaunchers(const SparkTpMeshLaunchers *launchers)
{
	(void)launchers;
}

SparkStatus SparkTpDeviceCollectiveCreate(const SparkTpDeviceCollectiveConfig *config, SparkTpDeviceCollective *collective_out)
{
	(void)config; (void)collective_out;
	return SPARK_STATUS_UNSUPPORTED;
}

void SparkTpDeviceCollectiveDestroy(SparkTpDeviceCollective *collective)
{
	(void)collective;
}

SparkStatus SparkTpDeviceCollectivePrepareReceiveBf16(SparkTpDeviceCollective *collective, void *receive_device,
	uint32_t active_sequence_count, uint32_t hidden_dimension, uint32_t step_index, void *cuda_stream)
{
	(void)collective; (void)receive_device; (void)active_sequence_count; (void)hidden_dimension; (void)step_index; (void)cuda_stream;
	return SPARK_STATUS_UNSUPPORTED;
}

SparkStatus SparkTpDeviceCollectiveEnqueue(SparkTpDeviceCollective *collective, const SparkTpDeviceCollectiveSubmission *submission,
	uint32_t operation_kind)
{
	(void)collective; (void)submission; (void)operation_kind;
	return SPARK_STATUS_OK;
}

SparkStatus SparkTpDeviceCollectiveBegin(SparkTpDeviceCollective *collective, const SparkTpDeviceCollectiveSubmission *submission,
	uint32_t operation_kind)
{
	(void)collective; (void)submission; (void)operation_kind;
	return SPARK_STATUS_OK;
}

SparkStatus SparkTpDeviceCollectiveFinish(SparkTpDeviceCollective *collective)
{
	(void)collective;
	return SPARK_STATUS_OK;
}

uint32_t SparkTpDeviceCollectiveSupportsPairAllReduce(const SparkTpDeviceCollective *collective, uint32_t rows, uint32_t row_elements)
{
	(void)collective; (void)rows; (void)row_elements;
	return 0u;
}

uint32_t SparkTpDeviceCollectivePublished(const SparkTpDeviceCollective *collective)
{
	(void)collective;
	return 0u;
}

SparkStatus SparkTpDeviceCollectiveVerifyDeferred(SparkTpDeviceCollective *collective, void *stream)
{
	(void)collective; (void)stream;
	return SPARK_STATUS_OK;
}

SparkStatus SparkTpDeviceCollectiveHardwareStats(SparkTpDeviceCollective *collective, SparkTpDeviceCollectiveHardwareTiming *timing_out)
{
	(void)collective; (void)timing_out;
	return SPARK_STATUS_UNSUPPORTED;
}

SparkStatus SparkTpDeviceCollectiveGraphSettle(SparkTpDeviceCollective *collective, void *stream, uint64_t *error_out)
{
	(void)collective; (void)stream; (void)error_out;
	return SPARK_STATUS_UNSUPPORTED;
}

SparkStatus SparkTpDeviceCollectiveGraphSettleBegin(SparkTpDeviceCollective *collective, void *queue)
{
	(void)collective; (void)queue;
	return SPARK_STATUS_UNSUPPORTED;
}

SparkStatus SparkTpDeviceCollectiveGraphSettleFinish(SparkTpDeviceCollective *collective, uint64_t *error_out)
{
	(void)collective; (void)error_out;
	return SPARK_STATUS_UNSUPPORTED;
}

SparkStatus SparkTpDeviceCollectiveGraphPreLaunch(SparkTpDeviceCollective *collective, void *stream)
{
	(void)collective; (void)stream;
	return SPARK_STATUS_UNSUPPORTED;
}

SparkStatus SparkTpDeviceCollectiveGraphCancelSeed(SparkTpDeviceCollective *collective, void *stream)
{
	(void)collective; (void)stream;
	return SPARK_STATUS_UNSUPPORTED;
}

SparkStatus SparkTpDeviceCollectiveEndChain(SparkTpDeviceCollective *collective, void *cuda_stream)
{
	(void)collective; (void)cuda_stream;
	return SPARK_STATUS_OK;
}

SparkStatus SparkTpDeviceCollectiveChainKey(SparkTpDeviceCollective *collective, uint64_t request_id)
{
	(void)collective; (void)request_id;
	return SPARK_STATUS_OK;
}

SparkStatus SparkTpDeviceCollectiveChainKeyQueue(SparkTpDeviceCollective *collective, uint64_t request_id, void *queue)
{
	(void)collective; (void)request_id; (void)queue;
	return SPARK_STATUS_OK;
}

SparkStatus SparkTpDeviceCollectiveArmCapture(SparkTpDeviceCollective *collective)
{
	(void)collective;
	return SPARK_STATUS_UNSUPPORTED;
}

SparkStatus SparkTpDeviceCollectiveDisarmCapture(SparkTpDeviceCollective *collective)
{
	(void)collective;
	return SPARK_STATUS_OK;
}

SparkStatus SparkTpDeviceCollectiveSetOperationTimeout(SparkTpDeviceCollective *collective, uint32_t timeout_milli, uint32_t *previous_milli)
{
	(void)collective; (void)timeout_milli;
	if ( previous_milli != 0 )
		*previous_milli = 0u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkTpDeviceCollectiveReady(SparkTpDeviceCollective *collective)
{
	(void)collective;
	return SPARK_STATUS_OK;
}

}

static SparkStatus LoneIdentityStep(void *model, const SparkStageRunnerStep *step, void *stream)
{
	(void)model;
	(void)step;
	(void)stream;
	lone_steps++;
	return SPARK_STATUS_OK;
}

static SparkStatus LoneInputStep(void *model, const SparkStageRunnerStep *step, void *stream)
{
	(void)model;
	lone_steps++;
	if ( SparkGpuMemcpyAsync(lone_seen, step->hidden_bf16, (size_t)step->rows * LONE_INPUT_WIDTH * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_HOST,
			(SparkGpuStream)stream) != SPARK_GPU_SUCCESS || SparkGpuStreamSynchronize((SparkGpuStream)stream) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_IO_ERROR;
	return SPARK_STATUS_OK;
}

static void LoneDigest(const void *data, size_t bytes)
{
	const uint8_t *byte = (const uint8_t *)data;
	for ( size_t index = 0u; index < bytes; ++index )
		lone_digest = (lone_digest ^ byte[index]) * 1099511628211ull;
}

static void Expect(int condition, const char *name)
{
	if ( condition )
		return;
	printf("FAIL %s\n", name);
	failures++;
}

typedef struct LoneCompletion
{
	uint32_t calls;
	uint32_t tokens[LONE_ROWS];
} LoneCompletion;

static void LoneComplete(void *context, const SparkModelDriverCompletion *completion)
{
	LoneCompletion *seen = (LoneCompletion *)context;
	seen->calls++;
	for ( uint32_t row = 0u; row < LONE_ROWS && row < completion->token_count; ++row )
		seen->tokens[row] = completion->token_ids[row];
}

static uint16_t *LoneUpload(const uint16_t *host, size_t count)
{
	uint16_t *device = 0;
	if ( SparkGpuMalloc((void **)&device, count * sizeof(uint16_t)) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(device, host, count * sizeof(uint16_t), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
		return 0;
	return device;
}

static SparkStatus LoneHead(SparkStageRunnerState *state)
{
	static uint16_t embed[LONE_VOCAB * LONE_HIDDEN], head[LONE_VOCAB * LONE_HIDDEN], norm[LONE_HIDDEN];
	const uint64_t rows = LONE_VOCAB, dim = LONE_HIDDEN;
	memset(embed, 0, sizeof(embed));
	memset(head, 0, sizeof(head));
	for ( uint32_t token = 0u; token < LONE_VOCAB; ++token )
	{
		embed[(size_t)token * LONE_HIDDEN + token] = 0x3f80u;
		head[(size_t)token * LONE_HIDDEN + (token + LONE_VOCAB - 1u) % LONE_VOCAB] = 0x3f80u;
	}
	for ( uint32_t index = 0u; index < LONE_HIDDEN; ++index )
		norm[index] = 0x3f80u;
	state->embed_weight = LoneUpload(embed, LONE_VOCAB * LONE_HIDDEN);
	state->head_weight = LoneUpload(head, LONE_VOCAB * LONE_HIDDEN);
	state->head_norm_weight = LoneUpload(norm, LONE_HIDDEN);
	if ( state->embed_weight == 0 || state->head_weight == 0 || state->head_norm_weight == 0 ||
		SparkGpuMalloc(&state->head_certified_fp8_payload, rows * dim) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc(&state->head_certified_fp8_scale_f32, rows * (dim / 32u) * sizeof(float)) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc(&state->head_certified_fp8_norm_f32, rows * (dim / 32u) * sizeof(float)) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc(&state->head_certified_scratch, SparkHeadCertifiedFp8ScratchBytes(rows, dim) * state->head_capacity) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc(&state->head_certified_candidates, SparkHeadCertifiedFp8CandidateBytes(rows) * state->head_capacity) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc(&state->head_screened_count, sizeof(uint32_t) * state->head_capacity) != SPARK_GPU_SUCCESS ||
		SparkLmHostLaunchHeadCertifiedFp8Quantize(0, state->head_weight, state->head_certified_fp8_payload, state->head_certified_fp8_scale_f32,
			state->head_certified_fp8_norm_f32, (uint32_t)rows, (uint32_t)dim) != SPARK_GPU_SUCCESS || SparkGpuDeviceSynchronize() != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	return SPARK_STATUS_OK;
}

static SparkStageRunnerState *LoneStateRows(SparkStageRunnerModelInterface *model_interface, SparkStageRunner *runner, uint32_t input_width, uint32_t max_rows)
{
	SparkStageRunnerState *state = new SparkStageRunnerState;
	SparkStageRunnerConfiguration configuration;
	memset(state, 0, sizeof(*state));
	memset(&configuration, 0, sizeof(configuration));
	configuration.max_input_row_count = max_rows;
	configuration.max_active_sequence_count = max_rows;
	configuration.resident_sequence_capacity = max_rows;
	state->model_interface = model_interface;
	state->tp_degree = 1u;
	state->max_rows = max_rows;
	state->head_capacity = max_rows;
	state->vocab = LONE_VOCAB;
	state->output_vocab = LONE_VOCAB;
	state->vocab_slice_rows = LONE_VOCAB;
	state->head_output_rows = LONE_VOCAB;
	state->sequence_capacity = max_rows;
	state->tap_final_entry = UINT32_MAX;
	state->geometry.hidden = LONE_HIDDEN;
	state->geometry.vocab = LONE_VOCAB;
	state->geometry.rms_epsilon = 1e-6f;
	state->geometry.input_width = input_width;
	state->graph_max_active = StageRunnerGraphMaxActive();
	runner->private_state = state;
	runner->tp_degree = 1u;
	if ( SparkGpuStreamCreateWithFlags(&state->stream, SPARK_GPU_STREAM_NON_BLOCKING) != SPARK_GPU_SUCCESS ||
		(runner->owns_final_head != 0u && LoneHead(state) != SPARK_STATUS_OK) ||
		StageRunnerCreateBuffers(state, runner, &configuration) != SPARK_STATUS_OK || StageRunnerAdoptQueue(state) != SPARK_STATUS_OK )
		return 0;
	return state;
}

static SparkStageRunnerState *LoneState(SparkStageRunnerModelInterface *model_interface, SparkStageRunner *runner, uint32_t input_width)
{
	return LoneStateRows(model_interface, runner, input_width, LONE_ROWS);
}

static SparkStatus LoneDecode(SparkStageRunner *runner, const uint32_t *tokens, uint32_t *positions_device, uint32_t *context_device,
	uint32_t *sequence_device, LoneCompletion *completion)
{
	SparkStageRunnerDispatch dispatch;
	memset(&dispatch, 0, sizeof(dispatch));
	dispatch.row_count = LONE_ROWS;
	dispatch.active_sequence_count = LONE_ROWS;
	dispatch.token_ids = tokens;
	dispatch.positions = positions_device;
	dispatch.context_length = context_device;
	dispatch.sequence_of_row = sequence_device;
	dispatch.completion_function = LoneComplete;
	dispatch.completion_context = completion;
	return SparkStageRunnerSubmit(runner, &dispatch);
}

static void LoneGraphs(void)
{
	SparkStageRunnerModelInterface model_interface;
	SparkStageRunner runner;
	SparkStageRunnerState *state;
	LoneCompletion completion;
	const uint32_t first[LONE_ROWS] = {5u, 9u}, second[LONE_ROWS] = {20u, 255u}, positions[LONE_ROWS] = {3u, 7u}, sequences[LONE_ROWS] = {0u, 1u};
	const uint32_t contexts[LONE_ROWS] = {4u, 8u};
	uint32_t *positions_device = 0, *context_device = 0, *sequence_device = 0, slot;
	SparkDeviceProgram *captured;
	memset(&model_interface, 0, sizeof(model_interface));
	memset(&runner, 0, sizeof(runner));
	memset(&completion, 0, sizeof(completion));
	model_interface.tag = "lone-gpu";
	model_interface.step = LoneIdentityStep;
	runner.owns_embedding = 1u;
	runner.owns_final_head = 1u;
	state = LoneState(&model_interface, &runner, 0u);
	Expect(state != 0, "a single-GPU runner with its own embedding and head is set up without a collective");
	if ( state == 0 )
		return;
	if ( SparkGpuMalloc((void **)&positions_device, sizeof(positions)) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc((void **)&context_device, sizeof(contexts)) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc((void **)&sequence_device, sizeof(sequences)) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(positions_device, positions, sizeof(positions), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(context_device, contexts, sizeof(contexts), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(sequence_device, sequences, sizeof(sequences), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
	{
		Expect(0, "the decode rows are uploaded");
		return;
	}
	slot = StageRunnerGraphSlot(1u, LONE_ROWS, 0u, 0u);
	Expect(StageRunnerGraphEligible(state, &runner, 1u, LONE_ROWS, LONE_ROWS, 1u, 0u) != 0u, "a TP1 decode step without a collective is eligible for a graph");
	Expect(LoneDecode(&runner, first, positions_device, context_device, sequence_device, &completion) == SPARK_STATUS_OK && completion.calls == 1u &&
		completion.tokens[0] == 6u && completion.tokens[1] == 10u, "the first decode embeds, runs the model and takes the head's argmax");
	LoneDigest(completion.tokens, sizeof(completion.tokens));
	LoneDigest(state->output_score_host, LONE_ROWS * sizeof(float));
	captured = state->graph_program[slot];
	Expect(captured != 0 && state->graph_launches == 1u && lone_steps == 1u, "the first decode recorded its program and ran it once");
	Expect(LoneDecode(&runner, second, positions_device, context_device, sequence_device, &completion) == SPARK_STATUS_OK && completion.calls == 2u &&
		completion.tokens[0] == 21u && completion.tokens[1] == 0u, "the second decode runs the program on new tokens");
	Expect(state->graph_program[slot] == captured && state->graph_launches == 2u && lone_steps == 1u,
		"the second decode reused the recorded program without running the model on the host again");
	LoneDigest(completion.tokens, sizeof(completion.tokens));
	LoneDigest(state->output_score_host, LONE_ROWS * sizeof(float));
	SparkGpuFree(positions_device);
	SparkGpuFree(context_device);
	SparkGpuFree(sequence_device);
}

static void LoneWideInput(void)
{
	static uint16_t input[LONE_ROWS * LONE_INPUT_WIDTH];
	SparkStageRunnerModelInterface model_interface;
	SparkStageRunnerDispatch dispatch;
	SparkStageRunner runner;
	SparkStageRunnerState *state;
	uint32_t same = 1u;
	memset(&model_interface, 0, sizeof(model_interface));
	memset(&runner, 0, sizeof(runner));
	model_interface.tag = "lone-input";
	model_interface.step = LoneInputStep;
	state = LoneState(&model_interface, &runner, LONE_INPUT_WIDTH);
	Expect(state != 0, "a runner whose rows are wider than its hidden width is set up");
	if ( state == 0 )
		return;
	for ( uint32_t index = 0u; index < LONE_ROWS * LONE_INPUT_WIDTH; ++index )
		input[index] = (uint16_t)(index * 7u + 3u);
	memset(&dispatch, 0, sizeof(dispatch));
	dispatch.row_count = LONE_ROWS;
	dispatch.active_sequence_count = LONE_ROWS;
	dispatch.hidden_input_bf16 = input;
	dispatch.hidden_input_bytes = sizeof(input);
	lone_steps = 0u;
	Expect(SparkStageRunnerSubmit(&runner, &dispatch) == SPARK_STATUS_OK && lone_steps == 1u, "a dispatch of wide input rows runs the model");
	for ( uint32_t index = 0u; index < LONE_ROWS * LONE_INPUT_WIDTH; ++index )
		same &= lone_seen[index] == input[index] ? 1u : 0u;
	Expect(same != 0u, "the model sees every element of the input rows, past the hidden width");
	LoneDigest(lone_seen, sizeof(lone_seen));
	dispatch.hidden_input_bytes = sizeof(input) - 2u;
	Expect(SparkStageRunnerSubmit(&runner, &dispatch) == SPARK_STATUS_INVALID_ARGUMENT, "input rows shorter than the input width are refused");
}

static void LoneHighConcurrencyGraphs(uint32_t rows)
{
	SparkStageRunnerModelInterface model_interface;
	SparkStageRunner runner;
	SparkStageRunnerState *state;
	SparkStageRunnerDispatch dispatch;
	uint32_t first[64], second[64], positions[64], contexts[64], sequences[64], output_host[64];
	uint32_t *positions_device = 0, *context_device = 0, *sequence_device = 0, *output_device = 0, slot, ok_first = 1u, ok_second = 1u;
	SparkDeviceProgram *captured;
	memset(&model_interface, 0, sizeof(model_interface));
	memset(&runner, 0, sizeof(runner));
	model_interface.tag = "lone-gpu-batch";
	model_interface.step = LoneIdentityStep;
	runner.owns_embedding = 1u;
	runner.owns_final_head = 1u;
	lone_steps = 0u;
	state = LoneStateRows(&model_interface, &runner, 0u, rows);
	Expect(state != 0, "a single-GPU runner supports high-concurrency decode rows");
	if ( state == 0 )
		return;
	for ( uint32_t index = 0u; index < rows; ++index )
	{
		first[index] = (index * 3u + 1u) % LONE_VOCAB;
		second[index] = (index * 5u + 17u) % LONE_VOCAB;
		positions[index] = index + 2u;
		contexts[index] = index + 3u;
		sequences[index] = index;
	}
	if ( SparkGpuMalloc((void **)&positions_device, (size_t)rows * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc((void **)&context_device, (size_t)rows * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc((void **)&sequence_device, (size_t)rows * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc((void **)&output_device, (size_t)rows * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(positions_device, positions, (size_t)rows * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(context_device, contexts, (size_t)rows * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(sequence_device, sequences, (size_t)rows * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
	{
		Expect(0, "high-concurrency decode buffers are allocated and uploaded");
		return;
	}
	slot = StageRunnerGraphSlot(1u, rows, 0u, 0u);
	Expect(StageRunnerGraphEligible(state, &runner, 1u, rows, rows, 1u, 0u) != 0u, "high-concurrency decode step is eligible for CUDA graph capture");
	memset(&dispatch, 0, sizeof(dispatch));
	dispatch.row_count = rows;
	dispatch.active_sequence_count = rows;
	dispatch.token_ids = first;
	dispatch.positions = positions_device;
	dispatch.context_length = context_device;
	dispatch.sequence_of_row = sequence_device;
	dispatch.output_token_ids = output_device;
	Expect(SparkStageRunnerSubmit(&runner, &dispatch) == SPARK_STATUS_OK, "high-concurrency first decode wave succeeds");
	Expect(SparkGpuMemcpy(output_host, output_device, (size_t)rows * sizeof(uint32_t), SPARK_GPU_COPY_DEVICE_TO_HOST) == SPARK_GPU_SUCCESS,
		"high-concurrency first decode tokens copied back");
	for ( uint32_t index = 0u; index < rows; ++index )
		if ( output_host[index] != (first[index] + 1u) % LONE_VOCAB )
			ok_first = 0u;
	captured = state->graph_program[slot];
	Expect(ok_first != 0u && captured != 0 && state->graph_launches == 1u && lone_steps == 1u,
		"high-concurrency first decode wave captures graph and outputs all rows");
	dispatch.token_ids = second;
	Expect(SparkStageRunnerSubmit(&runner, &dispatch) == SPARK_STATUS_OK, "high-concurrency second decode wave succeeds");
	Expect(SparkGpuMemcpy(output_host, output_device, (size_t)rows * sizeof(uint32_t), SPARK_GPU_COPY_DEVICE_TO_HOST) == SPARK_GPU_SUCCESS,
		"high-concurrency second decode tokens copied back");
	for ( uint32_t index = 0u; index < rows; ++index )
		if ( output_host[index] != (second[index] + 1u) % LONE_VOCAB )
			ok_second = 0u;
	Expect(ok_second != 0u && state->graph_program[slot] == captured && state->graph_launches == 2u && lone_steps == 1u,
		"high-concurrency second decode wave replays captured graph and outputs all rows");
	SparkGpuFree(positions_device);
	SparkGpuFree(context_device);
	SparkGpuFree(sequence_device);
	SparkGpuFree(output_device);
}

static uint32_t lone_keep_calls = 0u;
static uint32_t *lone_keep_out_device = 0;

__global__ static void LoneKeepKernel(const uint32_t *kept, uint32_t lanes, uint32_t *out)
{
	uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x;
	if ( lane < lanes )
		out[lane] = kept[lane] * 17u + lane + 3u;
}

static SparkStatus LoneKeepRowsKernel(void *model_state, const SparkStageRunnerStep *step, const uint32_t *kept_rows, void *stream)
{
	(void)model_state;
	lone_keep_calls++;
	LoneKeepKernel<<<1, 32, 0, (SparkGpuStream)stream>>>(kept_rows, step->sequences, lone_keep_out_device);
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static SparkStatus LoneKeepRowsNoop(void *model_state, const SparkStageRunnerStep *step, const uint32_t *kept_rows, void *stream)
{
	(void)model_state;
	(void)step;
	(void)kept_rows;
	(void)stream;
	lone_keep_calls++;
	return SPARK_STATUS_OK;
}

static void LoneVerifyKeepGraphs(void)
{
	SparkStageRunnerModelInterface model_interface;
	SparkStageRunner runner;
	SparkStageRunnerState *state;
	SparkStageRunnerDispatch dispatch;
	uint32_t tokens[64], positions[64], contexts[16], sequences[64], runs[17], order[64], seqslot[16];
	uint32_t *pos_d = 0, *ctx_d = 0, *seq_d = 0, *runs_d = 0, *ord_d = 0, *slot_d = 0, *out_d = 0;
	uint32_t kept_a[8] = { 2u, 4u, 1u, 6u, 3u, 5u, 2u, 4u };
	uint32_t kept_b[8] = { 6u, 1u, 5u, 2u, 4u, 3u, 6u, 1u };
	uint32_t got[8] = { 0u };
	uint32_t ok_a = 1u, ok_b = 1u, lane, row;
	memset(&model_interface, 0, sizeof(model_interface));
	memset(&runner, 0, sizeof(runner));
	model_interface.step = LoneIdentityStep;
	model_interface.keep_rows = LoneKeepRowsKernel;
	runner.owns_embedding = 1u;
	runner.owns_final_head = 1u;
	state = LoneStateRows(&model_interface, &runner, LONE_HIDDEN, 64u);
	Expect(state != 0, "verify keep-graph runner initializes");
	if ( state == 0 )
		return;
	{
		SparkStageRunnerStep s9, s16;
		memset(&s9, 0, sizeof(s9));
		memset(&s16, 0, sizeof(s16));
		s9.graph_key = 1u; s9.rows = 48u; s9.sequences = 9u; s9.commit = 0u;
		s16.graph_key = 1u; s16.rows = 48u; s16.sequences = 16u; s16.commit = 0u;
		Expect(StageRunnerGraphSlotKey(&s9) != StageRunnerGraphSlotKey(&s16), "verify graph slots separate 9..16 lanes");
	}
	for ( lane = 0u; lane < 8u; ++lane )
	{
		contexts[lane] = 16u;
		seqslot[lane] = lane;
		runs[lane] = lane * 6u;
		for ( row = 0u; row < 6u; ++row )
		{
			const uint32_t idx = lane * 6u + row;
			tokens[idx] = (idx * 7u + 3u) % LONE_VOCAB;
			positions[idx] = 10u + row;
			sequences[idx] = lane;
			order[idx] = idx;
		}
	}
	runs[8] = 48u;
	if ( SparkGpuMalloc((void **)&pos_d, 48u * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc((void **)&ctx_d, 8u * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc((void **)&seq_d, 48u * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc((void **)&runs_d, 9u * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc((void **)&ord_d, 48u * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc((void **)&slot_d, 8u * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc((void **)&out_d, 48u * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc((void **)&lone_keep_out_device, 8u * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(pos_d, positions, 48u * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(ctx_d, contexts, 8u * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(seq_d, sequences, 48u * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(runs_d, runs, 9u * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(ord_d, order, 48u * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(slot_d, seqslot, 8u * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
	{
		Expect(0, "verify keep-graph buffers allocated");
		return;
	}
	memset(&dispatch, 0, sizeof(dispatch));
	dispatch.flags = SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY;
	dispatch.row_count = 48u;
	dispatch.active_sequence_count = 8u;
	dispatch.token_ids = tokens;
	dispatch.positions = pos_d;
	dispatch.context_length = ctx_d;
	dispatch.sequence_of_row = seq_d;
	dispatch.sequence_row_begin = runs_d;
	dispatch.sequence_row_indices = ord_d;
	dispatch.recurrent_index = slot_d;
	dispatch.output_token_ids = out_d;
	lone_keep_calls = 0u;
	Expect(SparkStageRunnerSubmit(&runner, &dispatch) == SPARK_STATUS_OK, "verify wave 1 succeeds");
	Expect(SparkStageRunnerKeepRows(&runner, kept_a, 8u) == SPARK_STATUS_OK, "verify keep wave 1 captures graph");
	Expect(SparkGpuStreamSynchronize(state->stream) == SPARK_GPU_SUCCESS &&
		SparkGpuMemcpy(got, lone_keep_out_device, 8u * sizeof(uint32_t), SPARK_GPU_COPY_DEVICE_TO_HOST) == SPARK_GPU_SUCCESS,
		"verify keep wave 1 readback succeeds");
	for ( lane = 0u; lane < 8u; ++lane )
		if ( got[lane] != kept_a[lane] * 17u + lane + 3u )
			ok_a = 0u;
	Expect(ok_a != 0u && lone_keep_calls == 1u && state->keep_graph_active_count == 1u, "verify keep wave 1 captured graph with exact outputs");
	Expect(state->graph_total_bytes >= 8u * 16384ull && state->keep_graph_total_bytes >= 16384ull, "main and keep graph_total_bytes honor deterministic per-node byte floor");
	Expect(SparkStageRunnerSubmit(&runner, &dispatch) == SPARK_STATUS_OK, "verify wave 2 succeeds");
	Expect(SparkStageRunnerKeepRows(&runner, kept_b, 8u) == SPARK_STATUS_OK, "verify keep wave 2 replays graph");
	Expect(SparkGpuStreamSynchronize(state->stream) == SPARK_GPU_SUCCESS &&
		SparkGpuMemcpy(got, lone_keep_out_device, 8u * sizeof(uint32_t), SPARK_GPU_COPY_DEVICE_TO_HOST) == SPARK_GPU_SUCCESS,
		"verify keep wave 2 readback succeeds");
	for ( lane = 0u; lane < 8u; ++lane )
		if ( got[lane] != kept_b[lane] * 17u + lane + 3u )
			ok_b = 0u;
	Expect(ok_b != 0u && lone_keep_calls == 1u, "verify keep wave 2 replayed graph with updated kept values");
	state->graph_max_bytes = 1024u;
	state->graph_total_bytes = 2048u;
	state->keep_graph_total_bytes = 512u;
	Expect(StageRunnerGraphMemPressure(state) != 0u, "byte budget triggers graph memory pressure");
	state->graph_max_bytes = STAGE_RUNNER_GRAPH_MAX_BYTES_DEFAULT;
	state->graph_total_bytes = 0u;
	state->keep_graph_total_bytes = 0u;
	StageRunnerGraphDrop(state);
	Expect(state->keep_graph_active_count == 0u && state->keep_graph_total_bytes == 0u, "graph drop clears keep graph count and bytes");
	model_interface.keep_rows = LoneKeepRowsNoop;
	lone_keep_calls = 0u;
	Expect(SparkStageRunnerSubmit(&runner, &dispatch) == SPARK_STATUS_OK, "noop keep wave 1 succeeds");
	Expect(SparkStageRunnerKeepRows(&runner, kept_a, 8u) == SPARK_STATUS_OK, "noop keep wave 1 detects 0-node keep");
	Expect(SparkStageRunnerSubmit(&runner, &dispatch) == SPARK_STATUS_OK, "noop keep wave 2 succeeds");
	Expect(SparkStageRunnerKeepRows(&runner, kept_b, 8u) == SPARK_STATUS_OK, "noop keep wave 2 hits noop fast path");
	Expect(lone_keep_calls == 1u && state->keep_graph_active_count == 0u, "noop keep skips redundant host invocations and holds 0 graphs");
	SparkGpuFree(pos_d);
	SparkGpuFree(ctx_d);
	SparkGpuFree(seq_d);
	SparkGpuFree(runs_d);
	SparkGpuFree(ord_d);
	SparkGpuFree(slot_d);
	SparkGpuFree(out_d);
	SparkGpuFree(lone_keep_out_device);
	lone_keep_out_device = 0;
}

int main(void)
{
	LoneGraphs();
	LoneWideInput();
	LoneHighConcurrencyGraphs(32u);
	LoneHighConcurrencyGraphs(64u);
	LoneVerifyKeepGraphs();
	if ( failures != 0 )
	{
		printf("FAIL stage_runner_single_gpu_cuda: %d failures\n", failures);
		return 1;
	}
	printf("digest stage runner %016llx\n", (unsigned long long)lone_digest);
	printf("PASS stage_runner_single_gpu_cuda: a TP1 runner without a collective records a decode program once and runs it again, and its input rows may be wider than its hidden width\n");
	return 0;
}
