#include "sparkpipe/spark_device_stage_common.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_device.h"
#include "sparkpipe/spark_sampling.h"
#include "sparkpipe/spark_speculation_tree_frame.h"
#include "sparkpipe/spark_stage_runner.h"
#include "sparkpipe/spark_stage_runner_model.h"

#define TEST_ROWS 64u
#define TEST_SLOT 2u
#define TEST_TOKEN_BASE 1000u
#define TEST_SAMPLE_BASE 5000u

struct SparkDeviceStageRunner
{
	SparkDeviceQueue *queue;
	SparkStageRunnerModelGeometry geometry;
	SparkDeviceStageRunnerInfo info;
	uint32_t external_kv;
	uint32_t sequences;
	uint32_t head_cap;
	uint32_t argmax[TEST_ROWS];
	float logprob[4u * TEST_ROWS];
	uint32_t steps;
	uint32_t rows;
	uint32_t verify;
	uint32_t tree;
	uint32_t parents[TEST_ROWS];
	uint32_t positions[TEST_ROWS];
	uint32_t tokens[TEST_ROWS];
	uint32_t sequence_of_row[TEST_ROWS];
	uint32_t head_rows;
	uint32_t keep_paths;
	uint32_t path_rows[TEST_ROWS];
	uint32_t path_begin[2];
	uint32_t path_sequences;
	uint32_t resets;
	uint32_t last_reset_slot;
	uint32_t samples_called;
	uint32_t sampled_count;
	SparkSampleRow sampled_rules[TEST_ROWS];
	uint32_t sample_tokens[TEST_ROWS];
	float sample_logits[TEST_ROWS];
	SparkSampleLogprob sample_logprobs[TEST_ROWS * SPARK_SAMPLE_MAX_LOGPROBS];
};

static uint32_t failures;
static uint32_t checks;
static uint32_t device_tree_verify;
static uint64_t device_recurrent_bytes;

static void Check(int condition, const char *what)
{
	checks++;
	if ( condition )
		return;
	failures++;
	fprintf(stderr, "FAIL %s\n", what);
}

SparkStatus SparkDeviceStageRunnerOpen(SparkDeviceStageRunner **runner, const SparkDeviceStageRunnerConfig *config)
{
	SparkDeviceStageRunner *fake = (SparkDeviceStageRunner *)calloc(1u, sizeof(*fake));
	if ( fake == 0 )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	if ( SparkDeviceQueueCreate(&fake->queue, "test device serving runner") != SPARK_STATUS_OK )
	{
		free(fake);
		return SPARK_STATUS_IO_ERROR;
	}
	fake->external_kv = config->external_kv;
	fake->sequences = config->sequences;
	fake->head_cap = config->head_rows;
	fake->geometry.recurrent_bytes = device_recurrent_bytes;
	fake->info.tree_verify = device_tree_verify;
	*runner = fake;
	return SPARK_STATUS_OK;
}

void SparkDeviceStageRunnerClose(SparkDeviceStageRunner *runner)
{
	(void)SparkDeviceQueueDestroy(runner->queue);
	free(runner);
}

SparkStatus SparkDeviceStageRunnerStep(SparkDeviceStageRunner *runner, const SparkDeviceStageRunnerBatch *batch, SparkDeviceStageRunnerResult *result)
{
	runner->steps++;
	runner->rows = batch->rows;
	runner->verify = batch->verify;
	runner->tree = batch->parent_rows != 0 ? 1u : 0u;
	runner->head_rows = batch->head_rows;
	for ( uint32_t row = 0u; row < batch->rows; row++ )
	{
		runner->parents[row] = batch->parent_rows != 0 ? batch->parent_rows[row] : SPARK_SPECULATION_TREE_FRAME_NO_ROW;
		runner->positions[row] = batch->positions[row];
		runner->tokens[row] = batch->token_ids[row];
		runner->sequence_of_row[row] = batch->sequence_of_row[row];
	}
	for ( uint32_t head = 0u; head < batch->head_rows; head++ )
		runner->argmax[head] = TEST_TOKEN_BASE + batch->head_row_index[head];
	memset(result, 0, sizeof(*result));
	result->argmax = runner->argmax;
	result->logprob = runner->logprob;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceStageRunnerKeepRows(SparkDeviceStageRunner *runner, const uint32_t *kept, uint32_t sequences)
{
	(void)runner;
	(void)kept;
	(void)sequences;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceStageRunnerKeepPath(SparkDeviceStageRunner *runner, const uint32_t *path_rows, const uint32_t *path_begin, uint32_t sequences)
{
	runner->keep_paths++;
	runner->path_sequences = sequences;
	runner->path_begin[0] = path_begin[0];
	runner->path_begin[1] = path_begin[1];
	memcpy(runner->path_rows, path_rows, (size_t)path_begin[sequences] * sizeof(uint32_t));
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceStageRunnerResetSequence(SparkDeviceStageRunner *runner, uint32_t sequence)
{
	if ( sequence >= runner->sequences )
		return SPARK_STATUS_INVALID_ARGUMENT;
	runner->resets++;
	runner->last_reset_slot = sequence;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceStageRunnerSample(SparkDeviceStageRunner *runner, uint32_t rows, const SparkSampleRow *rules, SparkDeviceStageRunnerSamples *samples)
{
	runner->samples_called++;
	runner->sampled_count = rows;
	if ( rows == 0u || rows > runner->head_cap || rules == 0 || samples == 0 )
		return SPARK_STATUS_INVALID_ARGUMENT;
	for ( uint32_t r = 0u; r < rows; r++ )
	{
		if ( rules[r].head_row >= runner->head_rows || rules[r].logprobs > SPARK_SAMPLE_MAX_LOGPROBS )
			return SPARK_STATUS_INVALID_ARGUMENT;
		runner->sampled_rules[r] = rules[r];
		runner->sample_tokens[r] = TEST_SAMPLE_BASE + rules[r].head_row * 100u + (uint32_t)rules[r].position;
		runner->sample_logits[r] = -0.25f * (float)(r + 1u);
		for ( uint32_t k = 0u; k < SPARK_SAMPLE_MAX_LOGPROBS; k++ )
		{
			runner->sample_logprobs[r * SPARK_SAMPLE_MAX_LOGPROBS + k] = (SparkSampleLogprob){
				.token = 700u + r * 32u + k,
				.logprob = -0.125f * (float)(k + 1u)
			};
		}
	}
	samples->tokens = runner->sample_tokens;
	samples->logits = runner->sample_logits;
	samples->logprobs = runner->sample_logprobs;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceStageRunnerAttachKv(SparkDeviceStageRunner *runner, const SparkStageRunnerKv *kv)
{
	(void)runner;
	(void)kv;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceStageRunnerRecurrentCopy(SparkDeviceStageRunner *runner, uint32_t to_buffer, uint32_t sequence, SparkDeviceAddress buffer,
	uint64_t bytes)
{
	(void)runner;
	(void)to_buffer;
	(void)sequence;
	(void)buffer;
	(void)bytes;
	return SPARK_STATUS_OK;
}

SparkDeviceQueue *SparkDeviceStageRunnerQueue(const SparkDeviceStageRunner *runner)
{
	return runner->queue;
}

const SparkStageRunnerModelGeometry *SparkDeviceStageRunnerGeometry(const SparkDeviceStageRunner *runner)
{
	return &runner->geometry;
}

SparkStatus SparkDeviceStageRunnerInfoGet(const SparkDeviceStageRunner *runner, SparkDeviceStageRunnerInfo *info)
{
	*info = runner->info;
	return SPARK_STATUS_OK;
}

void *SparkDeviceStageRunnerModel(const SparkDeviceStageRunner *runner)
{
	return (void *)runner;
}

static SparkStatus TestKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream)
{
	(void)model;
	(void)step;
	(void)kept;
	(void)stream;
	return SPARK_STATUS_OK;
}

static SparkStageRunnerModelInterface keeping_model;
static SparkStageRunnerModelInterface plain_model;

static SparkDeviceStageRunner *Fake(const SparkStageRunner *runner)
{
	return (SparkDeviceStageRunner *)SparkStageRunnerModel(runner);
}

static SparkStatus OpenWithHeadCap(SparkStageRunner *runner, const SparkStageRunnerModelInterface *model, uint32_t tree_verify, uint64_t recurrent_bytes,
	uint32_t head_cap)
{
	SparkStageRunnerConfiguration configuration;
	memset(&configuration, 0, sizeof(configuration));
	configuration.abi_version = SPARK_STAGE_RUNNER_ABI_VERSION;
	configuration.stage_count = 1u;
	configuration.tp_degree = 1u;
	configuration.max_input_row_count = TEST_ROWS;
	configuration.resident_sequence_capacity = 4u;
	configuration.kv_pages_per_sequence = 8u;
	configuration.head_row_capacity = head_cap;
	configuration.rank_pack_path = "test.pack";
	device_tree_verify = tree_verify;
	device_recurrent_bytes = recurrent_bytes;
	return SparkStageRunnerInitialize(runner, &configuration, model);
}

static SparkStatus Open(SparkStageRunner *runner, const SparkStageRunnerModelInterface *model, uint32_t tree_verify, uint64_t recurrent_bytes)
{
	return OpenWithHeadCap(runner, model, tree_verify, recurrent_bytes, TEST_ROWS);
}

static void TestCapability(void)
{
	SparkStageRunner runner;
	Check(Open(&runner, &keeping_model, 1u, 4096u) == SPARK_STATUS_OK, "a device stage that verifies trees opens");
	Check(Fake(&runner)->external_kv == 1u, "serving opens the device runner on the binding's external KV");
	Check(SparkStageRunnerVerifyCapable(&runner) == 1u, "a recurrent model that keeps rows verifies");
	Check(SparkStageRunnerTreeVerifyCapable(&runner) == 1u, "a device stage whose runner verifies trees reports the tree capability");
	Check(SparkStageRunnerTreeSlotGrain(&runner) == SPARK_DEVICE_RUNNER_TREE_SLOT_GRAIN, "the tree slot grain is the device runner's");
	SparkStageRunnerDestroy(&runner);
	Check(Open(&runner, &keeping_model, 0u, 4096u) == SPARK_STATUS_OK, "a device stage without tree frames opens");
	Check(SparkStageRunnerTreeVerifyCapable(&runner) == 0u && SparkStageRunnerTreeSlotGrain(&runner) == 0u,
		"a runner without tree frames reports neither the capability nor a grain");
	SparkStageRunnerDestroy(&runner);
	Check(Open(&runner, &plain_model, 1u, 4096u) == SPARK_STATUS_OK, "a recurrent model without keep_rows opens");
	Check(SparkStageRunnerVerifyCapable(&runner) == 0u && SparkStageRunnerTreeVerifyCapable(&runner) == 0u && SparkStageRunnerTreeSlotGrain(&runner) == 0u,
		"a model that cannot keep verified rows verifies neither chains nor trees");
	SparkStageRunnerDestroy(&runner);
}

typedef struct TestFrame
{
	SparkDeviceBuffer lane_slots;
	SparkDeviceBuffer output_tokens;
	uint32_t tokens[TEST_ROWS];
	uint32_t positions[TEST_ROWS];
	uint32_t sequence_of_row[TEST_ROWS];
	uint32_t parents[TEST_ROWS];
	SparkStageRunnerDispatch dispatch;
} TestFrame;

static const uint32_t tree_parents[6] = { SPARK_SPECULATION_TREE_FRAME_NO_ROW, 0u, 1u, 0u, 3u, 1u };
static const uint32_t tree_depths[6] = { 0u, 1u, 2u, 1u, 2u, 2u };
static const uint32_t tree_tokens[6] = { 10u, 11u, 12u, 21u, 22u, 31u };

static void FrameOpen(TestFrame *frame)
{
	memset(frame, 0, sizeof(*frame));
	if ( SparkDeviceAllocate(&frame->lane_slots, SPARK_DEVICE_SPACE_SHARED_COHERENT, 8u * sizeof(uint32_t), "test lane slots") != SPARK_STATUS_OK ||
			SparkDeviceAllocate(&frame->output_tokens, SPARK_DEVICE_SPACE_SHARED_COHERENT, TEST_ROWS * sizeof(uint32_t), "test output tokens") != SPARK_STATUS_OK )
	{
		fprintf(stderr, "FAIL the host device backend allocates the test buffers\n");
		exit(1);
	}
	((uint32_t *)frame->lane_slots.host)[0] = TEST_SLOT;
	((uint32_t *)frame->lane_slots.host)[1] = TEST_SLOT + 1u;
	for ( uint32_t row = 0u; row < 6u; row++ )
	{
		frame->tokens[row] = tree_tokens[row];
		frame->positions[row] = 100u + tree_depths[row];
		frame->sequence_of_row[row] = TEST_SLOT;
		frame->parents[row] = tree_parents[row];
	}
	frame->dispatch.abi_version = SPARK_STAGE_RUNNER_ABI_VERSION;
	frame->dispatch.descriptor_bytes = (uint32_t)sizeof(frame->dispatch);
	frame->dispatch.flags = SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY;
	frame->dispatch.row_count = 6u;
	frame->dispatch.active_sequence_count = 1u;
	frame->dispatch.chain_steps = 1u;
	frame->dispatch.token_ids = frame->tokens;
	frame->dispatch.host_positions = frame->positions;
	frame->dispatch.host_sequence_of_row = frame->sequence_of_row;
	frame->dispatch.recurrent_index = (const uint32_t *)(uintptr_t)frame->lane_slots.device;
	frame->dispatch.output_token_ids = (uint32_t *)(uintptr_t)frame->output_tokens.device;
	frame->dispatch.tree = 1u;
	frame->dispatch.host_parent_rows = frame->parents;
}

static void FrameClose(TestFrame *frame)
{
	(void)SparkDeviceFree(&frame->lane_slots);
	(void)SparkDeviceFree(&frame->output_tokens);
}

static void TestTreeFrame(void)
{
	SparkStageRunner runner;
	TestFrame frame;
	SparkDeviceStageRunner *fake;
	uint32_t row, same = 1u;
	if ( Open(&runner, &keeping_model, 1u, 4096u) != SPARK_STATUS_OK )
	{
		Check(0, "the tree-frame runner opens");
		return;
	}
	fake = Fake(&runner);
	FrameOpen(&frame);
	Check(SparkStageRunnerSubmit(&runner, &frame.dispatch) == SPARK_STATUS_OK, "a tree verify frame of one sequence is served");
	Check(fake->steps == 1u && fake->verify == 1u && fake->tree == 1u && fake->rows == 6u,
		"the tree frame reaches the device runner as one verify step with parent rows");
	for ( row = 0u; row < 6u; row++ )
		same &= fake->parents[row] == tree_parents[row] && fake->positions[row] == 100u + tree_depths[row] && fake->tokens[row] == tree_tokens[row] &&
			fake->sequence_of_row[row] == TEST_SLOT;
	Check(same != 0u, "every row keeps its parent, semantic position, token and sequence slot in dispatch order");
	Check(fake->head_rows == 6u, "every row of a tree frame is a head row");
	Check(SparkDeviceQueueWait(SparkStageRunnerQueue(&runner), SPARK_DEVICE_WAIT_FOREVER) == SPARK_STATUS_OK, "the token copy completes");
	for ( row = 0u, same = 1u; row < 6u; row++ )
		same &= ((const uint32_t *)frame.output_tokens.host)[row] == TEST_TOKEN_BASE + row;
	Check(same != 0u, "each row's verified token returns at that row");
	{
		const uint32_t path_rows[3] = { 0u, 3u, 4u }, path_begin[2] = { 0u, 3u }, kept[1] = { 3u }, short_kept[1] = { 2u };
		const uint32_t backwards[2] = { 3u, 0u };
		Check(SparkStageRunnerKeepPath(&runner, path_rows, path_begin, short_kept, 1u) == SPARK_STATUS_INVALID_ARGUMENT && fake->keep_paths == 0u,
			"a kept count that is not its path's length is refused before the device runner");
		Check(SparkStageRunnerKeepPath(&runner, path_rows, backwards, kept, 1u) == SPARK_STATUS_INVALID_ARGUMENT && fake->keep_paths == 0u,
			"a path range that runs backwards is refused");
		Check(SparkStageRunnerKeepPath(&runner, path_rows, path_begin, kept, 1u) == SPARK_STATUS_OK, "the accepted root path is kept");
		Check(fake->keep_paths == 1u && fake->path_sequences == 1u && fake->path_begin[0] == 0u && fake->path_begin[1] == 3u &&
			fake->path_rows[0] == 0u && fake->path_rows[1] == 3u && fake->path_rows[2] == 4u, "the device runner receives the path rows and their ranges");
	}
	FrameClose(&frame);
	SparkStageRunnerDestroy(&runner);
}

static void TestTreeRefusals(void)
{
	SparkStageRunner runner;
	TestFrame frame;
	SparkDeviceStageRunner *fake;
	if ( Open(&runner, &keeping_model, 1u, 4096u) != SPARK_STATUS_OK )
	{
		Check(0, "the refusal runner opens");
		return;
	}
	fake = Fake(&runner);
	FrameOpen(&frame);
	frame.dispatch.flags = 0u;
	Check(SparkStageRunnerSubmit(&runner, &frame.dispatch) == SPARK_STATUS_INVALID_ARGUMENT, "a tree frame that is not a verify step is refused");
	frame.dispatch.flags = SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY | SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL;
	Check(SparkStageRunnerSubmit(&runner, &frame.dispatch) == SPARK_STATUS_INVALID_ARGUMENT, "a tree frame that prefills is refused");
	frame.dispatch.flags = SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY;
	frame.dispatch.host_parent_rows = 0;
	Check(SparkStageRunnerSubmit(&runner, &frame.dispatch) == SPARK_STATUS_INVALID_ARGUMENT, "a tree frame without parent rows is refused");
	frame.dispatch.host_parent_rows = frame.parents;
	frame.sequence_of_row[5] = TEST_SLOT + 1u;
	frame.dispatch.active_sequence_count = 2u;
	Check(SparkStageRunnerSubmit(&runner, &frame.dispatch) == SPARK_STATUS_INVALID_ARGUMENT, "a tree frame over two sequences is refused");
	Check(fake->steps == 0u, "no refused tree frame reaches the device runner");
	frame.dispatch.tree = 0u;
	frame.dispatch.host_parent_rows = 0;
	Check(SparkStageRunnerSubmit(&runner, &frame.dispatch) == SPARK_STATUS_OK, "a chain verify frame over two sequences is served");
	Check(fake->steps == 1u && fake->tree == 0u && fake->verify == 1u, "a chain verify frame carries no parent rows");
	FrameClose(&frame);
	SparkStageRunnerDestroy(&runner);
}

static void TestIt02SlotAndHeadBounds(void)
{
	SparkStageRunner runner;
	TestFrame frame;
	SparkDeviceStageRunner *fake;
	uint32_t *lanes;
	const uint32_t bad_reset[1] = { 4u };
	const uint32_t ok_reset[1] = { 3u };
	Check(OpenWithHeadCap(&runner, &keeping_model, 1u, 4096u, TEST_ROWS + 1u) == SPARK_STATUS_INVALID_ARGUMENT,
		"IT-02: head_row_capacity exceeding max_input_row_count is refused at initialize");
	if ( Open(&runner, &keeping_model, 1u, 4096u) != SPARK_STATUS_OK )
	{
		Check(0, "IT-02 runner opens");
		return;
	}
	fake = Fake(&runner);
	FrameOpen(&frame);
	lanes = (uint32_t *)frame.lane_slots.host;
	frame.dispatch.tree = 0u;
	frame.dispatch.host_parent_rows = 0;
	frame.dispatch.flags = 0u;
	frame.dispatch.row_count = TEST_ROWS;
	frame.dispatch.active_sequence_count = 2u;
	for ( uint32_t r = 0u; r < TEST_ROWS; r++ )
	{
		frame.tokens[r] = 50u + r;
		frame.positions[r] = 10u + r;
		frame.sequence_of_row[r] = TEST_SLOT;
	}
	lanes[0] = TEST_SLOT;
	lanes[1] = TEST_SLOT;
	Check(SparkStageRunnerSubmit(&runner, &frame.dispatch) == SPARK_STATUS_INVALID_ARGUMENT && fake->steps == 0u,
		"IT-02: full-capacity duplicate lane_slots are refused without overflowing scratch arrays");
	frame.dispatch.row_count = 3u;
	frame.dispatch.active_sequence_count = 3u;
	frame.sequence_of_row[0] = 1u;
	frame.sequence_of_row[1] = 3u;
	frame.sequence_of_row[2] = 1u;
	lanes[0] = 1u;
	lanes[1] = 3u;
	lanes[2] = 1u;
	Check(SparkStageRunnerSubmit(&runner, &frame.dispatch) == SPARK_STATUS_INVALID_ARGUMENT && fake->steps == 0u,
		"IT-02: non-adjacent duplicate lane_slots are refused");
	frame.dispatch.row_count = 1u;
	frame.dispatch.active_sequence_count = 1u;
	frame.sequence_of_row[0] = 4u;
	lanes[0] = 4u;
	Check(SparkStageRunnerSubmit(&runner, &frame.dispatch) == SPARK_STATUS_INVALID_ARGUMENT && fake->steps == 0u,
		"IT-02: lane slot >= resident_sequence_capacity is refused");
	frame.dispatch.row_count = 5u;
	frame.dispatch.active_sequence_count = 5u;
	Check(SparkStageRunnerSubmit(&runner, &frame.dispatch) == SPARK_STATUS_INVALID_ARGUMENT && fake->steps == 0u,
		"IT-02: active_sequence_count > resident_sequence_capacity is refused");
	Check(SparkStageRunnerResetSlots(&runner, bad_reset, 1u) == SPARK_STATUS_INVALID_ARGUMENT && fake->resets == 0u,
		"IT-02: reset slot >= resident_sequence_capacity is refused");
	Check(SparkStageRunnerResetSlots(&runner, ok_reset, 1u) == SPARK_STATUS_OK && fake->resets == 1u && fake->last_reset_slot == 3u,
		"IT-02: reset slot within resident_sequence_capacity succeeds");
	FrameClose(&frame);
	SparkStageRunnerDestroy(&runner);
	if ( OpenWithHeadCap(&runner, &keeping_model, 1u, 4096u, 2u) != SPARK_STATUS_OK )
	{
		Check(0, "IT-02 capped-head runner opens");
		return;
	}
	fake = Fake(&runner);
	FrameOpen(&frame);
	lanes = (uint32_t *)frame.lane_slots.host;
	frame.dispatch.tree = 0u;
	frame.dispatch.host_parent_rows = 0;
	frame.dispatch.flags = 0u;
	frame.dispatch.row_count = 3u;
	frame.dispatch.active_sequence_count = 3u;
	for ( uint32_t r = 0u; r < 3u; r++ )
	{
		frame.sequence_of_row[r] = r;
		lanes[r] = r;
	}
	Check(SparkStageRunnerSubmit(&runner, &frame.dispatch) == SPARK_STATUS_CAPACITY_EXCEEDED && fake->steps == 0u,
		"IT-02: decode head rows exceeding head_row_capacity are refused before overflowing heads scratch");
	FrameClose(&frame);
	SparkStageRunnerDestroy(&runner);
}

static SparkStatus OpenTp2(SparkStageRunner *runner)
{
	SparkStageRunnerConfiguration c;
	memset(&c, 0, sizeof(c));
	c.abi_version = SPARK_STAGE_RUNNER_ABI_VERSION;
	c.stage_count = 1u;
	c.tp_degree = 2u;
	c.tp_rank = 0u;
	c.max_input_row_count = TEST_ROWS;
	c.resident_sequence_capacity = 4u;
	c.kv_pages_per_sequence = 8u;
	c.head_row_capacity = TEST_ROWS;
	c.rank_pack_path = "test.pack";
	return SparkStageRunnerInitialize(runner, &c, &keeping_model);
}

static void TestIt10TpCollectiveEnv(void)
{
	SparkStageRunner runner;
	const char *bad_hosts[] = { "", "127.0.0.1", "127.0.0.1,", ",127.0.0.2", "127.0.0.1,127.0.0.2,127.0.0.3" };
	const char *bad_ports[] = { "0", "65501", "19700bad" };
	unsetenv("SPARK_TB5_HOSTS");
	unsetenv("SPARK_TB5_BASE_PORT");
	Check(OpenTp2(&runner) == SPARK_STATUS_INVALID_ARGUMENT,
		"IT-10: TP>1 without SPARK_TB5_HOSTS refuses instead of falling back to local file-group mode");
	for ( uint32_t i = 0u; i < sizeof(bad_hosts) / sizeof(bad_hosts[0]); i++ )
	{
		setenv("SPARK_TB5_HOSTS", bad_hosts[i], 1);
		Check(OpenTp2(&runner) == SPARK_STATUS_INVALID_ARGUMENT,
			"IT-10: TP>1 with malformed or mismatched SPARK_TB5_HOSTS refuses");
	}
	setenv("SPARK_TB5_HOSTS", "127.0.0.1,127.0.0.2", 1);
	for ( uint32_t i = 0u; i < sizeof(bad_ports) / sizeof(bad_ports[0]); i++ )
	{
		setenv("SPARK_TB5_BASE_PORT", bad_ports[i], 1);
		Check(OpenTp2(&runner) == SPARK_STATUS_INVALID_ARGUMENT,
			"IT-10: TP>1 with out-of-range or non-numeric SPARK_TB5_BASE_PORT refuses");
	}
	unsetenv("SPARK_TB5_HOSTS");
	unsetenv("SPARK_TB5_BASE_PORT");
}

static void TestIt10SamplingAndLogprobs(void)
{
	SparkStageRunner runner;
	TestFrame frame;
	SparkDeviceStageRunner *fake;
	uint32_t *lanes;
	uint32_t dist_rows[2] = { 0u, 1u };
	uint32_t dist_pos[2] = { 41u, 77u };
	SparkRowSampling rules[2];
	SparkSamplingLogprob out_lp[2u * SPARK_SAMPLING_MAX_LOGPROBS + 1u];
	const SparkSamplingLogprob canary = { .token = 0xdeadbeefu, .logprob = -999.0f };
	uint32_t same = 1u;
	if ( Open(&runner, &keeping_model, 1u, 4096u) != SPARK_STATUS_OK )
	{
		Check(0, "IT-10 sampling runner opens");
		return;
	}
	fake = Fake(&runner);
	FrameOpen(&frame);
	lanes = (uint32_t *)frame.lane_slots.host;
	frame.dispatch.tree = 0u;
	frame.dispatch.host_parent_rows = 0;
	frame.dispatch.flags = 0u;
	frame.dispatch.row_count = 2u;
	frame.dispatch.active_sequence_count = 2u;
	lanes[0] = 0u;
	lanes[1] = 2u;
	frame.sequence_of_row[0] = 2u;
	frame.sequence_of_row[1] = 0u;
	frame.positions[0] = 77u;
	frame.positions[1] = 41u;
	dist_pos[0] = 77u;
	dist_pos[1] = 41u;
	rules[0] = SparkSamplingRuleWith(0.8f, 11u, 0.9f, 32u, SPARK_SAMPLING_MAX_LOGPROBS + 1u);
	rules[1] = SparkSamplingRuleWith(0.5f, 22u, 0.95f, 16u, 4u);
	memset(out_lp, 0, sizeof(out_lp));
	out_lp[2u * SPARK_SAMPLING_MAX_LOGPROBS] = canary;
	frame.dispatch.distribution_count = 2u;
	frame.dispatch.distribution_rows = dist_rows;
	frame.dispatch.distribution_positions = dist_pos;
	frame.dispatch.distribution_rules = rules;
	frame.dispatch.distribution_logprobs = out_lp;
	Check(SparkStageRunnerSubmit(&runner, &frame.dispatch) == SPARK_STATUS_INVALID_ARGUMENT && fake->steps == 0u && fake->samples_called == 0u,
		"IT-10: rule.logprobs > SPARK_SAMPLING_MAX_LOGPROBS is refused before device execution");
	rules[0] = SparkSamplingRuleWith(0.8f, 11u, 0.9f, 32u, SPARK_SAMPLING_MAX_LOGPROBS);
	frame.dispatch.distribution_logprobs = 0;
	Check(SparkStageRunnerSubmit(&runner, &frame.dispatch) == SPARK_STATUS_INVALID_ARGUMENT && fake->steps == 0u,
		"IT-10: nonzero rule.logprobs without distribution_logprobs buffer is refused");
	frame.dispatch.distribution_logprobs = out_lp;
	dist_rows[1] = 0u;
	Check(SparkStageRunnerSubmit(&runner, &frame.dispatch) == SPARK_STATUS_INVALID_ARGUMENT && fake->steps == 0u,
		"IT-10: duplicate distribution_rows are refused");
	dist_rows[1] = 1u;
	rules[1].inverse_temperature = NAN;
	Check(SparkStageRunnerSubmit(&runner, &frame.dispatch) == SPARK_STATUS_INVALID_ARGUMENT && fake->steps == 0u,
		"IT-10: NaN sampling inverse_temperature is refused");
	rules[1] = SparkSamplingRuleWith(0.5f, 22u, 0.95f, 16u, SPARK_SAMPLING_MAX_LOGPROBS);
	Check(SparkStageRunnerSubmit(&runner, &frame.dispatch) == SPARK_STATUS_OK && fake->steps == 1u && fake->samples_called == 1u,
		"IT-10: boundary rule.logprobs == SPARK_SAMPLING_MAX_LOGPROBS succeeds");
	Check(((const uint32_t *)frame.output_tokens.host)[0] == TEST_SAMPLE_BASE + 100u + 77u &&
		((const uint32_t *)frame.output_tokens.host)[1] == TEST_SAMPLE_BASE + 0u + 41u,
		"IT-10: sampled tokens scatter back to their dispatch rows across reordered lanes");
	for ( uint32_t i = 0u; i < 2u * SPARK_SAMPLING_MAX_LOGPROBS; i++ )
		same &= out_lp[i].token == fake->sample_logprobs[i].token && out_lp[i].logprob == fake->sample_logprobs[i].logprob;
	Check(same != 0u && out_lp[2u * SPARK_SAMPLING_MAX_LOGPROBS].token == canary.token &&
		out_lp[2u * SPARK_SAMPLING_MAX_LOGPROBS].logprob == canary.logprob,
		"IT-10: all 21 logprobs per sampled row copy accurately without touching trailing canary");
	frame.dispatch.flags = SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL;
	frame.dispatch.active_sequence_count = 1u;
	lanes[0] = TEST_SLOT;
	frame.sequence_of_row[0] = TEST_SLOT;
	frame.sequence_of_row[1] = TEST_SLOT;
	frame.positions[0] = 0u;
	frame.positions[1] = 1u;
	frame.dispatch.distribution_count = 1u;
	dist_rows[0] = 0u;
	Check(SparkStageRunnerSubmit(&runner, &frame.dispatch) == SPARK_STATUS_INVALID_ARGUMENT,
		"IT-10: sampling a non-head prefill row is refused");
	FrameClose(&frame);
	SparkStageRunnerDestroy(&runner);
}

static uint32_t fm06_lin_calls;
static uint32_t fm06_seen_gu_stride;

static uint32_t fm06_gated_calls;
static uint32_t fm06_seen_silu_in_stride;

SparkTensor SparkTensorSlice(SparkTensor tensor, uint64_t offset, uint64_t bytes)
{
	SparkTensor slice = tensor;
	slice.range.offset += offset;
	slice.bytes = offset <= tensor.bytes && bytes <= tensor.bytes - offset ? bytes : 0u;
	return slice;
}

SparkStatus SparkOpsGatedMul(
	SparkDeviceOps *ops,
	SparkDeviceQueue *queue,
	SparkTensor input,
	SparkTensor output,
	const SparkSiluMulParams *params,
	uint32_t activation)
{
	(void)ops;
	(void)queue;
	(void)input;
	(void)output;
	(void)activation;
	fm06_gated_calls++;
	fm06_seen_silu_in_stride = params->input_stride;
	return SPARK_STATUS_OK;
}

static SparkStatus Fm06CaptureOkLin(
	const SdsSplitMlpPlan *plan,
	const void *weight,
	SparkTensor input,
	SparkTensor output,
	const uint32_t dims[3])
{
	(void)plan;
	(void)weight;
	(void)input;
	(void)output;
	if ( fm06_lin_calls == 0u )
		fm06_seen_gu_stride = dims[2];
	fm06_lin_calls++;
	return SPARK_STATUS_OK;
}

static SparkStatus Fm06CaptureStopLin(
	const SdsSplitMlpPlan *plan,
	const void *weight,
	SparkTensor input,
	SparkTensor output,
	const uint32_t dims[3])
{
	(void)plan;
	(void)weight;
	(void)input;
	(void)output;
	fm06_lin_calls++;
	fm06_seen_gu_stride = dims[2];
	return SPARK_STATUS_UNSUPPORTED;
}

static void TestFm06DeviceStageCommonBounds(void)
{
	float freq[SPARK_KERNEL_ROPE_PAIRS];
	SparkHeadRopeParams rp;
	SparkDeviceStage stg;
	SparkDeviceFrame frm;
	SdsSplitMlpPlan plan;
	uint32_t dummy_w = 1u;

	for ( uint32_t i = 0u; i < SPARK_KERNEL_ROPE_PAIRS; i++ )
		freq[i] = (float)(i + 1u) * 0.25f;

	SdsTailRopeSpec ok_spec = { 8u, 128u, 64u, freq, -1.0f };
	Check(SdsTailRopeChecked(&ok_spec, &rp) == SPARK_STATUS_OK &&
		rp.rope_dimension == 64u && rp.input_offset == 64u &&
		rp.input_stride == 1024u && rp.inverse_frequency[31] == -8.0f,
		"FM-06: valid SdsTailRope populates strides, offset, and inverse_frequency");

	SdsTailRopeSpec narrow_spec = { 8u, 32u, 64u, freq, 1.0f };
	Check(SdsTailRopeChecked(&narrow_spec, &rp) == SPARK_STATUS_INVALID_ARGUMENT &&
		SdsTailRope(&narrow_spec).rope_dimension == 0u,
		"FM-06: SdsTailRope refuses width < rope_dim without unsigned offset wrap");

	SdsTailRopeSpec wide_spec = { 8u, 4096u, SPARK_KERNEL_ROPE_PAIRS * 2u + 2u, freq, 1.0f };
	Check(SdsTailRopeChecked(&wide_spec, &rp) == SPARK_STATUS_INVALID_ARGUMENT &&
		SdsTailRope(&wide_spec).rope_dimension == 0u,
		"FM-06: SdsTailRope refuses rope_dim exceeding SPARK_KERNEL_ROPE_PAIRS stack array");

	SdsTailRopeSpec odd_spec = { 8u, 128u, 63u, freq, 1.0f };
	SdsTailRopeSpec null_tbl = { 8u, 128u, 64u, 0, 1.0f };
	SdsTailRopeSpec wrap_stride = { 65536u, 131072u, 64u, freq, 1.0f };
	Check(SdsTailRopeChecked(0, &rp) == SPARK_STATUS_INVALID_ARGUMENT &&
		SdsTailRopeChecked(&odd_spec, &rp) == SPARK_STATUS_INVALID_ARGUMENT &&
		SdsTailRopeChecked(&null_tbl, &rp) == SPARK_STATUS_INVALID_ARGUMENT &&
		SdsTailRopeChecked(&wrap_stride, &rp) == SPARK_STATUS_INVALID_ARGUMENT,
		"FM-06: SdsTailRope refuses NULL spec/table, odd rope_dim, and 32-bit stride wrap");

	memset(&stg, 0, sizeof(stg));
	memset(&frm, 0, sizeof(frm));
	memset(&plan, 0, sizeof(plan));
	plan.stage = &stg;
	plan.frame = &frm;
	plan.hidden = 64u;
	plan.inter = 128u;
	frm.t.rows = 0u;
	fm06_lin_calls = 0u;
	Check(SdsSplitMlpRun(&plan, &dummy_w, &dummy_w, &dummy_w, Fm06CaptureStopLin) == SPARK_STATUS_OK &&
		fm06_lin_calls == 0u,
		"FM-06: SdsSplitMlpRun returns OK immediately on rows == 0 without slice underflow");

	Check(SdsSplitMlpRun(0, &dummy_w, &dummy_w, &dummy_w, Fm06CaptureStopLin) == SPARK_STATUS_INVALID_ARGUMENT &&
		SdsSplitMlpRun(&plan, 0, &dummy_w, &dummy_w, Fm06CaptureStopLin) == SPARK_STATUS_INVALID_ARGUMENT,
		"FM-06: SdsSplitMlpRun refuses NULL plan or weight/linear pointers");

	frm.t.rows = 2u;
	plan.normed.bytes = 256u;
	plan.out.bytes = 256u;
	plan.act_buf.bytes = 512u;
	plan.gate_buf.bytes = 512u;
	Check(SdsSplitMlpRun(&plan, &dummy_w, &dummy_w, &dummy_w, Fm06CaptureStopLin) == SPARK_STATUS_INVALID_ARGUMENT,
		"FM-06: SdsSplitMlpRun refuses multi-row gate_buf smaller than rows * 4 * inter bytes");

	plan.inter = (UINT32_MAX / 2u) + 1u;
	plan.gate_buf.bytes = UINT64_C(1) << 40;
	plan.act_buf.bytes = UINT64_C(1) << 39;
	Check(SdsSplitMlpRun(&plan, &dummy_w, &dummy_w, &dummy_w, Fm06CaptureStopLin) == SPARK_STATUS_INVALID_ARGUMENT,
		"FM-06: SdsSplitMlpRun refuses 2 * inter 32-bit stride overflow");

	frm.t.rows = 1u;
	plan.inter = 600000u;
	plan.normed.bytes = 128u;
	plan.out.bytes = 128u;
	plan.act_buf.bytes = (uint64_t)plan.inter * 2u;
	plan.gate_buf.bytes = (uint64_t)plan.inter * 4u;
	fm06_lin_calls = 0u;
	fm06_gated_calls = 0u;
	fm06_seen_gu_stride = 0u;
	fm06_seen_silu_in_stride = 0u;
	Check(SdsSplitMlpRun(&plan, &dummy_w, &dummy_w, &dummy_w, Fm06CaptureOkLin) == SPARK_STATUS_OK &&
		fm06_lin_calls == 3u && fm06_gated_calls == 1u &&
		fm06_seen_gu_stride == 1200000u && fm06_seen_silu_in_stride == 1200000u,
		"FM-06: SdsSplitMlpRun executes full gate/up/silu/down pipeline with 32-bit 2 * inter >= 2^20 stride intact");
}

int main(void)
{
	keeping_model.keep_rows = TestKeepRows;
	if ( SparkDeviceInitialize(0) != SPARK_STATUS_OK )
	{
		fprintf(stderr, "FAIL the host device backend initializes\n");
		return 1;
	}
	TestCapability();
	TestTreeFrame();
	TestTreeRefusals();
	TestIt02SlotAndHeadBounds();
	TestIt10TpCollectiveEnv();
	TestIt10SamplingAndLogprobs();
	TestFm06DeviceStageCommonBounds();
	(void)SparkDeviceShutdown();
	printf("test_device_serving_runner: %u checks, %u failures\n", checks, failures);
	if ( failures != 0u )
		return 1;
	printf("PASS device serving runner: tree capability, IT-02 slot/head bounds, and IT-10 TP collective/sampling bounds verified\n");
	return 0;
}
