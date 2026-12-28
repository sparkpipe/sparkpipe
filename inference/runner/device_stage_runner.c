#include "inference/runner/device_stage_runner_group.h"

static uint32_t RunnerModelCallbacksOk(const SparkStageRunnerModelInterface *m)
{
	if (m == 0 || m->abi_version != SPARK_STAGE_RUNNER_MODEL_ABI_VERSION)
		return 0u;
	if (m->open == 0 || m->bind_device == 0 || m->close == 0)
		return 0u;
	if (m->step == 0 || m->attach_kv == 0 || m->reset_slot == 0)
		return 0u;
	return 1u;
}

static uint32_t RunnerOpenDimsOk(const SparkDeviceStageRunnerConfig *c)
{
	if (c == 0 || c->pack_path == 0 || c->output_vocabulary == 0u)
		return 0u;
	if (c->max_rows == 0u || c->sequences == 0u || c->max_context == 0u)
		return 0u;
	if (c->head_rows == 0u || c->head_rows > c->max_rows)
		return 0u;
	return 1u;
}

static uint32_t RunnerTpConfigOk(const SparkDeviceStageRunnerConfig *c)
{
	if (c->tp_degree > SPARK_DEVICE_COLLECTIVE_MAX_RANKS)
		return 0u;
	if (c->tp_degree <= 1u || c->collective == 0)
		return 1u;
	if (c->tp_rank >= c->tp_degree || c->collective->degree != c->tp_degree)
		return 0u;
	return c->collective->exchange != 0 ? 1u : 0u;
}

SparkStatus SparkDeviceStageRunnerOpen(SparkDeviceStageRunner **out,
	const SparkDeviceStageRunnerConfig *config)
{
	const SparkStageRunnerModelInterface *model = config != 0 ? config->model : 0;
	*out = 0;
	if (RunnerOpenDimsOk(config) == 0u || RunnerModelCallbacksOk(model) == 0u) {
		fprintf(stderr,
			"device_stage_runner: needs a valid model interface, pack, rows, sequences, context and head rows\n");
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (RunnerTpConfigOk(config) == 0u) {
		fprintf(stderr,
			"device_stage_runner: a TP rank names its rank below degree (<= %u) and matching collective\n",
			SPARK_DEVICE_COLLECTIVE_MAX_RANKS);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (config->tp_degree > 1u && config->collective == 0 && config->external_kv != 0u) {
		fprintf(stderr, "device_stage_runner: an external-KV TP runner requires an explicit collective\n");
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return (config->tp_degree > 1u && config->collective == 0)
		? RunnerGroupOpen(out, config)
		: RunnerOpenRank(out, config, 1u);
}

uint64_t SparkDeviceRunnerDecodeBytes(const SparkDeviceStageRunner *runner, uint32_t context)
{
	uint64_t total = 0u;
	if (runner->group == 0) {
		return runner->info.streamed_bytes_per_token +
			SparkDeviceStageStateBytes((const SparkDeviceStage *)runner->model, context);
	}
	for (uint32_t rank = 0u; rank < runner->group->degree; ++rank)
		total += SparkDeviceRunnerDecodeBytes(runner->group->ranks[rank], context);
	return total;
}

static SparkStatus RunnerValidateTree(SparkDeviceStageRunner *runner,
	const SparkDeviceStageRunnerBatch *batch)
{
	const uint32_t slot = batch->sequence_of_row[0];
	if (batch->verify == 0u || runner->geometry.tree_verify == 0u ||
		runner->config.model->keep_rows == 0) {
		return RunnerFail(SPARK_STATUS_UNSUPPORTED,
			"a tree frame is a verify step on a model that verifies trees and keeps a path");
	}
	if (slot >= runner->config.sequences || batch->rows > SPARK_SPECULATION_TREE_FRAME_MAX_ROWS)
		return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT, "a tree frame names one sequence and <= 256 rows");
	for (uint32_t row = 0u; row < batch->rows; ++row) {
		if (batch->sequence_of_row[row] != slot || batch->token_ids[row] >= runner->geometry.vocab) {
			return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT,
				"a tree frame's rows belong to one sequence and name tokens in vocabulary");
		}
	}
	if (runner->config.external_kv != 0u)
		runner->next_position[slot] = batch->positions[0];
	if (SparkSpeculationTreeLayoutBuild(batch->parent_rows, batch->token_ids, batch->rows,
		runner->next_position[slot], SPARK_DEVICE_RUNNER_TREE_SLOT_GRAIN,
		&runner->tree_layout) != SPARK_STATUS_OK) {
		return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT,
			"a tree frame lists its trunk, then whole branches with distinct sibling tokens");
	}
	for (uint32_t row = 0u; row < batch->rows; ++row) {
		uint32_t expected = runner->tree_layout.anchor_position + runner->tree_layout.row[row].depth;
		if (batch->positions[row] != expected)
			return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT, "tree row position mismatches anchor + depth");
	}
	if (runner->tree_layout.context > runner->config.max_context)
		return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT, "tree frame slots exceed sequence context");
	return SPARK_STATUS_OK;
}

static SparkStatus RunnerCheckChainRow(SparkDeviceStageRunner *runner,
	const SparkDeviceStageRunnerBatch *batch, uint32_t row, uint32_t *count)
{
	const uint32_t slot = batch->sequence_of_row[row];
	const uint32_t first = (row == 0u || batch->sequence_of_row[row - 1u] != slot) ? 1u : 0u;
	uint32_t expected_pos;
	if (slot >= runner->config.sequences || batch->token_ids[row] >= runner->geometry.vocab ||
		batch->positions[row] >= runner->config.max_context) {
		return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT,
			"a row names a sequence, token or position outside the runner");
	}
	if (first != 0u) {
		if (runner->seen[slot] != 0u)
			return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT, "sequence rows must be contiguous");
		runner->seen[slot] = 1u;
		(*count)++;
		if (runner->config.external_kv != 0u)
			runner->next_position[slot] = batch->positions[row];
	}
	expected_pos = first != 0u ? runner->next_position[slot] : batch->positions[row - 1u] + 1u;
	if (batch->positions[row] != expected_pos)
		return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT, "rows must continue each sequence in order");
	return SPARK_STATUS_OK;
}

static SparkStatus RunnerValidateChainRows(SparkDeviceStageRunner *runner,
	const SparkDeviceStageRunnerBatch *batch, uint32_t *count_out)
{
	uint32_t count = 0u;
	for (uint32_t row = 0u; row < batch->rows; ++row) {
		SparkStatus st = RunnerCheckChainRow(runner, batch, row, &count);
		if (st != SPARK_STATUS_OK)
			return st;
	}
	*count_out = count;
	return SPARK_STATUS_OK;
}

static uint32_t RunnerBatchBuffersOk(const SparkDeviceStageRunner *r,
	const SparkDeviceStageRunnerBatch *b)
{
	if (b == 0 || b->rows == 0u || b->rows > r->config.max_rows)
		return 0u;
	if (b->head_rows == 0u || b->head_rows > r->config.head_rows)
		return 0u;
	if (b->token_ids == 0 || b->positions == 0)
		return 0u;
	return (b->sequence_of_row != 0 && b->head_row_index != 0) ? 1u : 0u;
}

static SparkStatus RunnerValidate(SparkDeviceStageRunner *runner,
	const SparkDeviceStageRunnerBatch *batch, uint32_t *sequences)
{
	uint32_t count = 0u;
	SparkStatus status;
	if (RunnerBatchBuffersOk(runner, batch) == 0u) {
		return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT,
			"a step needs rows and head rows within runner capacities");
	}
	if (batch->verify != 0u && runner->geometry.recurrent_bytes != 0u &&
		runner->config.model->keep_rows == 0) {
		return RunnerFail(SPARK_STATUS_UNSUPPORTED,
			"a verify step needs a model that keeps verified recurrent rows");
	}
	memset(runner->seen, 0, runner->config.sequences);
	if (batch->parent_rows != 0) {
		status = RunnerValidateTree(runner, batch);
		count = 1u;
	} else {
		status = RunnerValidateChainRows(runner, batch, &count);
	}
	if (status != SPARK_STATUS_OK)
		return status;
	for (uint32_t row = 0u; row < batch->head_rows; ++row) {
		if (batch->head_row_index[row] >= batch->rows ||
			(batch->targets != 0 && batch->targets[row] >= runner->geometry.vocab)) {
			return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT, "a head row or target lies outside the step");
		}
	}
	*sequences = count;
	return SPARK_STATUS_OK;
}

static void RunnerWriteTreeTables(SparkDeviceStageRunner *runner,
	const SparkDeviceStageRunnerBatch *batch)
{
	RunnerTables *t = &runner->table;
	const SparkSpeculationTreeLayout *layout = &runner->tree_layout;
	for (uint32_t row = 0u; row < batch->rows; ++row) {
		const uint32_t parent = batch->parent_rows[row];
		t->slots[row] = layout->row[row].slot;
		t->fork_positions[row] = layout->row[row].fork_position;
		t->slot_offsets[row] = layout->row[row].slot_offset;
		t->parent_rows[row] = parent;
		t->state_loads[row] =
			(row != 0u && layout->row[row].branch != layout->row[parent].branch)
			? layout->row[row].branch : 0u;
		t->state_saves[row] = 0u;
	}
	for (uint32_t row = 1u; row < batch->rows; ++row) {
		if (t->state_loads[row] != 0u)
			t->state_saves[batch->parent_rows[row]] |= 1u << (t->state_loads[row] - 1u);
	}
	t->context_length[batch->sequence_of_row[0]] = layout->context;
}

static void RunnerWriteTables(SparkDeviceStageRunner *runner,
	const SparkDeviceStageRunnerBatch *batch, uint32_t sequences)
{
	RunnerTables *t = &runner->table;
	uint32_t lane = 0u;
	const SparkStageRunnerModelGeometry *g = &runner->geometry;
	memcpy(t->token_ids, batch->token_ids, (size_t)batch->rows * sizeof(*t->token_ids));
	memcpy(t->positions, batch->positions, (size_t)batch->rows * sizeof(*t->positions));
	memcpy(t->sequence_of_row, batch->sequence_of_row,
		(size_t)batch->rows * sizeof(*t->sequence_of_row));
	for (uint32_t row = 0u; row < batch->rows; ++row) {
		const uint32_t tok = batch->token_ids[row];
		t->row_indices[row] = row;
		t->embed_rows[row] =
			(tok - g->embed_alias_first < g->embed_alias_count) ? g->embed_alias_row : tok;
		if (row == 0u || batch->sequence_of_row[row] != batch->sequence_of_row[row - 1u]) {
			t->row_begin[lane] = row;
			t->recurrent_index[lane] = batch->sequence_of_row[row];
			lane++;
		}
		t->context_length[batch->sequence_of_row[row]] = batch->positions[row] + 1u;
	}
	t->row_begin[sequences] = batch->rows;
	memcpy(t->head_rows, batch->head_row_index, (size_t)batch->head_rows * sizeof(*t->head_rows));
	for (uint32_t row = 0u; row < batch->head_rows; ++row)
		t->targets[row] = batch->targets != 0 ? batch->targets[row] : 0xffffffffu;
	if (batch->parent_rows != 0)
		RunnerWriteTreeTables(runner, batch);
}

static const uint32_t *RunnerDeviceTable(const SparkDeviceStageRunner *runner, uint32_t index)
{
	return (const uint32_t *)(uintptr_t)(runner->tables.device + runner->table.offsets[index]);
}

static SparkTensor RunnerTable(const SparkDeviceStageRunner *runner, uint32_t index, uint64_t count)
{
	return SparkTensorAt(&runner->tables, runner->table.offsets[index], count * sizeof(uint32_t));
}

static SparkStatus RunnerHeadGather(SparkDeviceStageRunner *runner, uint32_t rows,
	uint32_t logit_stride)
{
	SparkStatus status = RunnerRound(runner, runner->queue,
		SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, SPARK_STAGE_RUNNER_ROUND_ALL,
		rows, 2u * runner->vocab_slice,
		(const void *)(uintptr_t)runner->logits_local.device,
		(void *)(uintptr_t)runner->logits_gathered.device);
	if (status == SPARK_STATUS_OK) {
		const uint64_t bytes = (uint64_t)rows * logit_stride * sizeof(float);
		status = SparkOpsRankRows(runner->ops, runner->queue,
			SparkTensorAt(&runner->logits_gathered, 0u, bytes),
			SparkTensorAt(&runner->logits, 0u, bytes),
			runner->tp_degree, rows, 2u * runner->vocab_slice);
	}
	return status;
}

static SparkStatus RunnerHeadFinish(SparkDeviceStageRunner *runner, uint32_t rows,
	uint32_t logit_stride)
{
	const SparkStageRunnerModelGeometry *g = &runner->geometry;
	const uint64_t logit_bytes = (uint64_t)rows * logit_stride * sizeof(float);
	const SparkLogprobParams logprob = {
		.rows = rows, .vocabulary = runner->config.output_vocabulary, .logit_stride = logit_stride
	};
	SparkStatus status = SPARK_STATUS_OK;
	if (runner->tp_degree > 1u)
		status = RunnerHeadGather(runner, rows, logit_stride);
	if (status == SPARK_STATUS_OK && (g->logit_softcap != 0.0f || g->logit_scale != 0.0f)) {
		status = SparkOpsSoftcap(runner->ops, runner->queue,
			SparkTensorAt(&runner->logits, 0u, logit_bytes),
			(uint64_t)rows * logit_stride, g->logit_softcap, g->logit_scale);
	}
	if (status == SPARK_STATUS_OK) {
		status = SparkOpsLogprob(runner->ops, runner->queue,
			SparkTensorAt(&runner->logits, 0u, logit_bytes), RunnerTable(runner, 8u, rows),
			SparkTensorAt(&runner->logprob, 0u, (uint64_t)rows * 4u * sizeof(float)),
			SparkTensorAt(&runner->argmax, 0u, (uint64_t)rows * sizeof(uint32_t)), &logprob);
	}
	return status;
}

static SparkStatus RunnerHead(SparkDeviceStageRunner *runner,
	const SparkDeviceStageRunnerBatch *batch)
{
	const SparkStageRunnerModelGeometry *g = &runner->geometry;
	const uint32_t rows = batch->head_rows;
	const uint32_t logit_stride = runner->tp_degree * runner->vocab_slice;
	const uint64_t hid_bytes = (uint64_t)rows * g->hidden * sizeof(uint16_t);
	const SparkNormParams norm = {
		.rows = rows, .dimension = g->hidden, .input_stride = g->hidden,
		.output_stride = g->hidden, .epsilon = g->rms_epsilon, .round_first = g->head_norm_round_first
	};
	const SparkGemvParams head = {
		.rows = rows, .input_dimension = g->hidden, .output_dimension = runner->vocab_slice,
		.input_stride = g->hidden, .output_stride = runner->vocab_slice, .output_f32 = 1u,
		.projection = ((const SparkDeviceStage *)runner->model)->shape->projection,
		.row_exact = batch->verify
	};
	SparkDeviceBuffer *norm_src = g->head_prenormed != 0u ? &runner->head_hidden : &runner->head_normed;
	SparkDeviceBuffer *lin_dst = runner->tp_degree > 1u ? &runner->logits_local : &runner->logits;
	SparkStatus status = SparkOpsGather(runner->ops, runner->queue,
		SparkTensorAt(&runner->hidden, 0u, (uint64_t)batch->rows * g->hidden * sizeof(uint16_t)),
		RunnerTable(runner, 7u, rows), SparkTensorAt(&runner->head_hidden, 0u, hid_bytes),
		rows, g->hidden, batch->rows);
	if (status == SPARK_STATUS_OK && g->head_prenormed == 0u) {
		status = SparkOpsRmsNormResidual(runner->ops, runner->queue,
			SparkTensorAt(&runner->head_hidden, 0u, hid_bytes), 0,
			SparkTensorAt(&runner->weights, g->head_norm_offset, g->head_norm_bytes),
			SparkTensorAt(&runner->head_normed, 0u, hid_bytes), &norm);
	}
	if (status == SPARK_STATUS_OK) {
		status = SparkOpsLinear(runner->ops, runner->queue, SparkTensorAt(norm_src, 0u, hid_bytes),
			SparkTensorAt(&runner->weights, g->head_offset, g->head_bytes),
			SparkTensorAt(lin_dst, 0u, (uint64_t)rows * runner->vocab_slice * sizeof(float)), &head);
	}
	return status == SPARK_STATUS_OK ? RunnerHeadFinish(runner, rows, logit_stride) : status;
}

static SparkStatus RunnerStepEmbed(SparkDeviceStageRunner *runner, uint32_t rows)
{
	const SparkStageRunnerModelGeometry *g = &runner->geometry;
	const SparkTensor weights = SparkTensorAt(&runner->weights, g->embed_offset, g->embed_bytes);
	const SparkTensor hidden =
		SparkTensorAt(&runner->hidden, 0u, (uint64_t)rows * g->hidden * sizeof(uint16_t));
	SparkStatus status;
	if (runner->tp_degree <= 1u) {
		return SparkOpsGather(runner->ops, runner->queue, weights, RunnerTable(runner, 10u, rows),
			hidden, rows, g->hidden, g->embed_rows);
	}
	status = SparkOpsGatherSlice(runner->ops, runner->queue, weights, RunnerTable(runner, 10u, rows),
		hidden, rows, g->hidden, g->embed_rows, runner->tp_rank * g->embed_rows);
	if (status == SPARK_STATUS_OK) {
		status = RunnerRound(runner, runner->queue,
			SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16,
			SPARK_STAGE_RUNNER_ROUND_ALL, rows, 0u,
			(const void *)(uintptr_t)runner->hidden.device,
			(void *)(uintptr_t)runner->hidden.device);
	}
	return status;
}

static void RunnerBuildStep(const SparkDeviceStageRunner *runner,
	const SparkDeviceStageRunnerBatch *batch, uint32_t sequences, SparkStageRunnerStep *step)
{
	*step = (SparkStageRunnerStep){
		.hidden_bf16 = (uint16_t *)(uintptr_t)runner->hidden.device,
		.positions = RunnerDeviceTable(runner, 1u),
		.sequence_of_row = RunnerDeviceTable(runner, 2u),
		.sequence_row_indices = RunnerDeviceTable(runner, 3u),
		.sequence_row_begin = RunnerDeviceTable(runner, 4u),
		.recurrent_index = RunnerDeviceTable(runner, 5u),
		.context_length = RunnerDeviceTable(runner, 6u),
		.token_ids = RunnerDeviceTable(runner, 0u),
		.rows = batch->rows, .sequences = sequences,
		.commit = batch->verify != 0u ? 0u : 1u,
		.host_positions = runner->table.positions,
		.host_sequence_of_row = runner->table.sequence_of_row,
		.route_override = batch->route_override,
		.route_override_width = batch->route_override != 0 ? batch->route_override_width : 0u
	};
	if (batch->parent_rows != 0) {
		step->tree = 1u;
		step->slots = RunnerDeviceTable(runner, RUNNER_TABLE_SLOTS);
		step->fork_positions = RunnerDeviceTable(runner, RUNNER_TABLE_SLOTS + 1u);
		step->slot_offsets = RunnerDeviceTable(runner, RUNNER_TABLE_SLOTS + 2u);
		step->parent_rows = RunnerDeviceTable(runner, RUNNER_TABLE_SLOTS + 3u);
		step->state_loads = RunnerDeviceTable(runner, RUNNER_TABLE_SLOTS + 4u);
		step->state_saves = RunnerDeviceTable(runner, RUNNER_TABLE_SLOTS + 5u);
		step->host_slots = runner->table.slots;
		step->host_parent_rows = runner->table.parent_rows;
	}
}

SparkStatus SparkDeviceStageRunnerStep(SparkDeviceStageRunner *runner,
	const SparkDeviceStageRunnerBatch *batch, SparkDeviceStageRunnerResult *result)
{
	uint32_t sequences = 0u, error = 0u;
	const uint64_t start = SparkMonotonicNs();
	SparkStageRunnerStep step;
	SparkStatus status;
	if (runner->group != 0) {
		runner->group->batch = batch;
		status = RunnerGroupDispatch(runner->group, RUNNER_GROUP_STEP);
		if (status == SPARK_STATUS_OK) {
			*result = runner->group->results[0];
			result->step_ns = SparkMonotonicNs() - start;
		}
		return status;
	}
	status = RunnerValidate(runner, batch, &sequences);
	if (status != SPARK_STATUS_OK)
		return status;
	RunnerWriteTables(runner, batch, sequences);
	status = RunnerStepEmbed(runner, batch->rows);
	RunnerBuildStep(runner, batch, sequences, &step);
	if (status == SPARK_STATUS_OK)
		status = runner->config.model->step(runner->model, &step, runner->queue);
	if (status == SPARK_STATUS_OK)
		status = RunnerHead(runner, batch);
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceQueueWait(runner->queue, SPARK_DEVICE_WAIT_FOREVER);
	if (status == SPARK_STATUS_OK && SparkDeviceOpsTakeError(runner->ops, &error) != SPARK_STATUS_OK) {
		fprintf(stderr, "device_stage_runner: kernel raised device error word (row %u)\n", error - 1u);
		status = SPARK_STATUS_IO_ERROR;
	}
	if (status != SPARK_STATUS_OK) {
		(void)SparkDeviceQueueWait(runner->queue, SPARK_DEVICE_WAIT_FOREVER);
		return RunnerFail(status, "the step failed");
	}
	runner->verify_pending = batch->verify;
	runner->verify_step = step;
	runner->head_rows_written = batch->head_rows;
	for (uint32_t row = 0u; batch->verify == 0u && row < batch->rows; ++row)
		runner->next_position[batch->sequence_of_row[row]] = batch->positions[row] + 1u;
	*result = (SparkDeviceStageRunnerResult){
		.argmax = (const uint32_t *)runner->argmax.host,
		.logprob = (const float *)runner->logprob.host,
		.logits = (const float *)runner->logits.host,
		.logit_stride = runner->tp_degree * runner->vocab_slice,
		.step_ns = SparkMonotonicNs() - start
	};
	return SPARK_STATUS_OK;
}

static SparkStatus RunnerFinishKeep(SparkDeviceStageRunner *runner,
	const SparkStageRunnerStep *step, uint32_t sequences, const char *what)
{
	const RunnerTables *t = &runner->table;
	uint32_t error = 0u;
	if (runner->config.model->keep_rows != 0) {
		SparkStatus status = runner->config.model->keep_rows(runner->model, step,
			RunnerDeviceTable(runner, 9u), runner->queue);
		if (status == SPARK_STATUS_OK)
			status = SparkDeviceQueueWait(runner->queue, SPARK_DEVICE_WAIT_FOREVER);
		if (status == SPARK_STATUS_OK && SparkDeviceOpsTakeError(runner->ops, &error) != SPARK_STATUS_OK)
			status = SPARK_STATUS_IO_ERROR;
		if (status != SPARK_STATUS_OK)
			return RunnerFail(status, what);
	}
	for (uint32_t seq = 0u; seq < sequences; ++seq)
		runner->next_position[t->recurrent_index[seq]] = t->positions[t->row_begin[seq]] + t->kept[seq];
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceRunnerKeepRows(SparkDeviceStageRunner *runner, const uint32_t *kept,
	uint32_t sequences)
{
	const RunnerTables *t = &runner->table;
	if (runner->group != 0) {
		runner->group->kept = kept;
		runner->group->sequences = sequences;
		return RunnerGroupDispatch(runner->group, RUNNER_GROUP_KEEP);
	}
	if (runner->verify_pending == 0u || kept == 0 ||
		sequences != runner->verify_step.sequences || runner->verify_step.tree != 0u) {
		return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT,
			"keep_rows follows a chain verify step and names a count per sequence");
	}
	for (uint32_t seq = 0u; seq < sequences; ++seq) {
		if (kept[seq] > t->row_begin[seq + 1u] - t->row_begin[seq])
			return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT, "sequence keeps more rows than verified");
	}
	if (runner->config.model->keep_rows == 0 && runner->geometry.recurrent_bytes != 0u)
		return RunnerFail(SPARK_STATUS_UNSUPPORTED, "the model keeps no verified rows");
	runner->verify_pending = 0u;
	memcpy(t->kept, kept, (size_t)sequences * sizeof(*t->kept));
	return RunnerFinishKeep(runner, &runner->verify_step, sequences, "keep_rows failed");
}

static uint32_t RunnerKeepPathPrecheck(const SparkDeviceStageRunner *r, const uint32_t *path_rows,
	const uint32_t *path_begin, uint32_t sequences)
{
	if (r->verify_pending == 0u || r->verify_step.tree == 0u || r->config.model->keep_rows == 0)
		return 0u;
	if (path_rows == 0 || path_begin == 0 || sequences != r->verify_step.sequences)
		return 0u;
	return (path_begin[0] == 0u && path_begin[sequences] <= r->verify_step.rows) ? 1u : 0u;
}

static SparkStatus RunnerValidatePathSeq(const SparkDeviceStageRunner *runner,
	const uint32_t *path_rows, uint32_t begin, uint32_t end, uint32_t seq)
{
	const RunnerTables *t = &runner->table;
	if (end <= begin)
		return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT, "a kept path holds at least the anchor");
	for (uint32_t idx = begin; idx < end; ++idx) {
		const uint32_t cur = path_rows[idx];
		const uint32_t expected = idx == begin ? t->row_begin[seq] : path_rows[idx - 1u];
		const uint32_t actual = idx == begin ? cur : t->parent_rows[cur];
		if (cur >= runner->verify_step.rows || actual != expected) {
			return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT,
				"a kept path runs from the sequence's anchor along parent rows");
		}
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceRunnerKeepPath(SparkDeviceStageRunner *runner, const uint32_t *path_rows,
	const uint32_t *path_begin, uint32_t sequences)
{
	RunnerTables *t = &runner->table;
	SparkStageRunnerStep keep_step;
	if (runner->group != 0) {
		runner->group->path_rows = path_rows;
		runner->group->path_begin = path_begin;
		runner->group->sequences = sequences;
		return RunnerGroupDispatch(runner->group, RUNNER_GROUP_KEEP_PATH);
	}
	if (RunnerKeepPathPrecheck(runner, path_rows, path_begin, sequences) == 0u) {
		return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT,
			"keep_path follows a tree verify step and names each sequence's root path");
	}
	for (uint32_t seq = 0u; seq < sequences; ++seq) {
		SparkStatus st = RunnerValidatePathSeq(runner, path_rows,
			path_begin[seq], path_begin[seq + 1u], seq);
		if (st != SPARK_STATUS_OK)
			return st;
		t->kept[seq] = path_begin[seq + 1u] - path_begin[seq];
	}
	memcpy(t->path_rows, path_rows, (size_t)path_begin[sequences] * sizeof(*t->path_rows));
	memcpy(t->path_begin, path_begin, ((size_t)sequences + 1u) * sizeof(*t->path_begin));
	runner->verify_pending = 0u;
	keep_step = runner->verify_step;
	keep_step.sequence_row_indices = RunnerDeviceTable(runner, RUNNER_TABLE_PATH_ROWS);
	keep_step.sequence_row_begin = RunnerDeviceTable(runner, RUNNER_TABLE_PATH_BEGIN);
	return RunnerFinishKeep(runner, &keep_step, sequences, "keep_path failed");
}

SparkStatus SparkDeviceRunnerResetSeq(SparkDeviceStageRunner *runner, uint32_t sequence)
{
	SparkStatus status;
	if (runner->group != 0) {
		runner->group->sequence = sequence;
		return RunnerGroupDispatch(runner->group, RUNNER_GROUP_RESET);
	}
	if (sequence >= runner->config.sequences)
		return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT, "reset names a sequence outside the runner");
	status = runner->config.model->reset_slot(runner->model, sequence, runner->queue);
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceQueueWait(runner->queue, SPARK_DEVICE_WAIT_FOREVER);
	if (status == SPARK_STATUS_OK)
		runner->next_position[sequence] = 0u;
	return status == SPARK_STATUS_OK ? SPARK_STATUS_OK : RunnerFail(status, "model could not reset sequence");
}

static uint32_t RunnerSampleRowValid(const SparkSampleRow *row, uint32_t head_rows_written)
{
	SparkRowSampling sr;
	if (row->head_row >= head_rows_written || row->logprobs > SPARK_SAMPLE_MAX_LOGPROBS)
		return 0u;
	if (row->inverse_temperature != row->inverse_temperature || row->nucleus != row->nucleus)
		return 0u;
	sr = (SparkRowSampling){
		.seed = row->seed, .inverse_temperature = row->inverse_temperature,
		.nucleus = row->nucleus, .top_k = row->top_k, .logprobs = row->logprobs
	};
	return SparkSamplingRuleValid(&sr);
}

SparkStatus SparkDeviceStageRunnerSample(SparkDeviceStageRunner *runner, uint32_t rows,
	const SparkSampleRow *rules, SparkDeviceStageRunnerSamples *samples)
{
	uint32_t logit_stride;
	SparkStatus status;
	if (runner == 0 || runner->group != 0 || rules == 0 || samples == 0)
		return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT, "sampling names head rows of a single-rank runner");
	if (rows == 0u || rows > runner->config.head_rows)
		return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT, "sampling names head rows within capacity");
	for (uint32_t row = 0u; row < rows; ++row) {
		if (RunnerSampleRowValid(&rules[row], runner->head_rows_written) == 0u) {
			return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT,
				"a sampled row names an invalid head row or sampling rule");
		}
	}
	memcpy(runner->sample_rows.host, rules, (size_t)rows * sizeof(*rules));
	logit_stride = runner->tp_degree * runner->vocab_slice;
	{
		const SparkSampleParams params = {
			.rows = rows, .vocabulary = runner->config.output_vocabulary,
			.logit_stride = logit_stride, .logit_rows = runner->head_rows_written
		};
		status = SparkOpsSampleRows(runner->ops, runner->queue,
			SparkTensorAt(&runner->logits, 0u, (uint64_t)runner->head_rows_written * logit_stride * sizeof(float)),
			SparkTensorAt(&runner->sample_rows, 0u, (uint64_t)rows * sizeof(SparkSampleRow)),
			SparkTensorAt(&runner->sample_tokens, 0u, (uint64_t)rows * sizeof(uint32_t)),
			SparkTensorAt(&runner->sample_logits, 0u, (uint64_t)rows * sizeof(float)),
			SparkTensorAt(&runner->sample_logprobs, 0u,
				(uint64_t)rows * SPARK_SAMPLE_MAX_LOGPROBS * sizeof(SparkSampleLogprob)),
			&params);
	}
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceQueueWait(runner->queue, SPARK_DEVICE_WAIT_FOREVER);
	if (status != SPARK_STATUS_OK)
		return RunnerFail(status, "sampling failed");
	*samples = (SparkDeviceStageRunnerSamples){
		.tokens = (const uint32_t *)runner->sample_tokens.host,
		.logits = (const float *)runner->sample_logits.host,
		.logprobs = (const SparkSampleLogprob *)runner->sample_logprobs.host
	};
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceRunnerAttachKv(SparkDeviceStageRunner *runner, const SparkStageRunnerKv *kv)
{
	SparkStatus status;
	if (runner == 0 || runner->group != 0 || runner->config.external_kv == 0u || kv == 0) {
		return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT,
			"a KV binding attaches its pool to a single-rank runner opened for external KV");
	}
	status = runner->config.model->attach_kv(runner->model, kv);
	return status == SPARK_STATUS_OK ? SPARK_STATUS_OK : RunnerFail(status, "model refused KV pool");
}

SparkStatus SparkDeviceRunnerStateCopy(SparkDeviceStageRunner *runner, uint32_t to_buffer,
	uint32_t sequence, SparkDeviceAddress buffer, uint64_t bytes)
{
	if (runner == 0 || runner->group != 0 ||
		runner->config.model->recurrent_copy == 0 || sequence >= runner->config.sequences) {
		return RunnerFail(SPARK_STATUS_INVALID_ARGUMENT,
			"a recurrent copy names a sequence of a single-rank runner whose model copies state");
	}
	return runner->config.model->recurrent_copy(runner->model, to_buffer, sequence,
		(void *)(uintptr_t)buffer, bytes, runner->queue);
}

SparkDeviceQueue *SparkDeviceStageRunnerQueue(const SparkDeviceStageRunner *runner)
{
	return runner->group != 0 ? runner->group->ranks[0]->queue : runner->queue;
}

const SparkStageRunnerModelGeometry *SparkDeviceStageRunnerGeometry(
	const SparkDeviceStageRunner *runner)
{
	return &runner->geometry;
}

SparkStatus SparkDeviceRunnerInfoGet(const SparkDeviceStageRunner *runner,
	SparkDeviceStageRunnerInfo *info)
{
	*info = runner->info;
	return SPARK_STATUS_OK;
}

void *SparkDeviceStageRunnerModel(const SparkDeviceStageRunner *runner)
{
	return runner->model;
}

static void RunnerCloseBuffers(SparkDeviceStageRunner *runner)
{
	SparkDeviceBuffer *buffers[] = {
		&runner->tables, &runner->hidden, &runner->head_hidden, &runner->head_normed,
		&runner->logits, &runner->logprob, &runner->argmax, &runner->kv_pool,
		&runner->second_pool, &runner->page_table, &runner->lanes, &runner->logits_local,
		&runner->logits_gathered, &runner->sample_rows, &runner->sample_tokens,
		&runner->sample_logits, &runner->sample_logprobs, &runner->weights
	};
	for (uint32_t i = 0u; i < sizeof(buffers) / sizeof(buffers[0]); ++i) {
		if (buffers[i]->handle != 0u)
			(void)SparkDeviceFree(buffers[i]);
	}
}

void SparkDeviceStageRunnerClose(SparkDeviceStageRunner *runner)
{
	if (runner == 0)
		return;
	if (runner->group != 0) {
		RunnerGroupClose(runner);
		return;
	}
	if (runner->queue != 0)
		(void)SparkDeviceQueueWait(runner->queue, SPARK_DEVICE_WAIT_FOREVER);
	if (runner->model != 0)
		runner->config.model->close(runner->model);
	RunnerCloseBuffers(runner);
	if (runner->pack_fd >= 0)
		close(runner->pack_fd);
	if (runner->ops != 0)
		SparkDeviceOpsRelease(runner->ops);
	if (runner->queue != 0)
		(void)SparkDeviceQueueDestroy(runner->queue);
	if (runner->device_open != 0u)
		(void)SparkDeviceShutdown();
	runner_close_free(runner->next_position);
	runner_close_free(runner->seen);
	runner_close_free(runner);
}
