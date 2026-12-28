#include <errno.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_device.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_sampling.h"
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_stage_runner.h"
#include "sparkpipe/spark_stage_runner_model.h"

_Static_assert(sizeof(float) == sizeof(uint32_t), "float scratch stride");
_Static_assert(SPARK_SAMPLE_MAX_LOGPROBS == SPARK_SAMPLING_MAX_LOGPROBS, "sample logprob stride");

typedef struct {
	SparkDeviceStageRunner *device;
	const SparkStageRunnerModelInterface *model;
	SparkDeviceCollective collective;
	uint32_t max_rows;
	uint32_t head_rows;
	uint32_t sequences;
	uint32_t has_collective;
	SparkDeviceBuffer scratch;
	uint32_t *lane_slots;
	uint32_t *row_of;
	uint32_t *tokens;
	uint32_t *positions;
	uint32_t *slots;
	uint32_t *heads;
	uint32_t *head_of;
	uint32_t *dist_rows;
	uint32_t *output_tokens;
	float *output_scores;
	SparkSampleRow *rules;
} DeviceServing;

typedef struct {
	uint32_t prefill;
	uint32_t grouped;
	uint32_t head_count;
} DsrGroupState;

static void *dsr_alloc_zero(size_t count, size_t elem_size)
{
	return calloc(count, elem_size);
}

static void dsr_free(void *ptr)
{
	free(ptr);
}

static SparkStatus dsr_refuse(SparkStatus status, const char *what)
{
	fprintf(stderr, "device_serving_runner: %s\n", what);
	return status;
}

static DeviceServing *dsr_of(const SparkStageRunner *runner)
{
	return runner != 0 ? (DeviceServing *)runner->private_state : 0;
}

uint32_t SparkStageRunnerImplementationFlags(void)
{
	return SPARK_STAGE_RUNNER_FLAG_OWN_PACK;
}

static SparkStatus dsr_alloc_scratch(DeviceServing *s)
{
	const uint64_t rows = s->max_rows;
	SparkStatus status = SparkDeviceAllocate(&s->scratch, SPARK_DEVICE_SPACE_SHARED_COHERENT,
		rows * 10u * sizeof(uint32_t), "device serving rows");
	uint32_t *base;
	if (status != SPARK_STATUS_OK)
		return status;
	base = (uint32_t *)s->scratch.host;
	s->lane_slots = base;
	s->row_of = base + rows;
	s->tokens = base + 2u * rows;
	s->positions = base + 3u * rows;
	s->slots = base + 4u * rows;
	s->heads = base + 5u * rows;
	s->output_tokens = base + 6u * rows;
	s->output_scores = (float *)(base + 7u * rows);
	s->head_of = base + 8u * rows;
	s->dist_rows = base + 9u * rows;
	s->rules = (SparkSampleRow *)dsr_alloc_zero(s->head_rows, sizeof(*s->rules));
	if (s->rules == 0) {
		(void)SparkDeviceFree(&s->scratch);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus dsr_split_hosts(char *copy, uint32_t tp_degree,
	const char *ptrs[SPARK_DEVICE_COLLECTIVE_MAX_RANKS])
{
	uint32_t count = 0u;
	char *p = copy;
	for (;;) {
		char *comma = strchr(p, ',');
		if (comma != 0)
			*comma = '\0';
		if (p[0] == '\0' || count >= tp_degree) {
			return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT,
				"SPARK_TB5_HOSTS must name one host per TP rank");
		}
		ptrs[count++] = p;
		if (comma == 0)
			break;
		p = comma + 1;
	}
	if (count != tp_degree) {
		return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT,
			"SPARK_TB5_HOSTS must name one host per TP rank");
	}
	return SPARK_STATUS_OK;
}

static SparkStatus dsr_parse_port(const char *port_env, uint32_t *port_out)
{
	char *end = 0;
	uint64_t parsed;
	*port_out = 19700u;
	if (port_env == 0 || port_env[0] == '\0')
		return SPARK_STATUS_OK;
	errno = 0;
	parsed = (uint64_t)strtoull(port_env, &end, 10);
	if (errno != 0 || end == port_env || *end != '\0') {
		return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT, "SPARK_TB5_BASE_PORT out of range");
	}
	if (parsed == 0u || parsed > 65500u) {
		return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT, "SPARK_TB5_BASE_PORT out of range");
	}
	*port_out = (uint32_t)parsed;
	return SPARK_STATUS_OK;
}

static SparkStatus dsr_open_collective(DeviceServing *s, uint32_t tp_degree, uint32_t tp_rank)
{
	const char *hosts_env = getenv("SPARK_TB5_HOSTS");
	const char *port_env = getenv("SPARK_TB5_BASE_PORT");
	const char *ptrs[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	char copy[1024];
	uint32_t port = 19700u;
	size_t len;
	SparkStatus status;
	if (tp_degree <= 1u)
		return SPARK_STATUS_OK;
	if (hosts_env == 0 || hosts_env[0] == '\0') {
		return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT,
			"SPARK_TB5_HOSTS must name one host per TP rank");
	}
	len = strlen(hosts_env);
	if (len >= sizeof(copy)) {
		return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT, "SPARK_TB5_HOSTS exceeds 1023 bytes");
	}
	memcpy(copy, hosts_env, len + 1u);
	status = dsr_split_hosts(copy, tp_degree, ptrs);
	if (status == SPARK_STATUS_OK)
		status = dsr_parse_port(port_env, &port);
	if (status != SPARK_STATUS_OK)
		return status;
	status = SparkDeviceCollectiveTb5Create(&s->collective, tp_degree, tp_rank, ptrs, (uint16_t)port);
	if (status == SPARK_STATUS_OK)
		s->has_collective = 1u;
	return status;
}

static SparkStatus dsr_validate_init(const SparkStageRunner *runner,
	const SparkStageRunnerConfiguration *c, const SparkStageRunnerModelInterface *model)
{
	uint32_t tp_degree;
	uint32_t tp_rank;
	if (runner == 0 || c == 0 || model == 0) {
		return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT,
			"a device stage serves one pack with rows, resident sequences and KV pages");
	}
	if (c->abi_version != SPARK_STAGE_RUNNER_ABI_VERSION || c->rank_pack_path == 0 ||
		c->max_input_row_count == 0u) {
		return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT,
			"a device stage serves one pack with rows, resident sequences and KV pages");
	}
	if (c->resident_sequence_capacity == 0u || c->kv_pages_per_sequence == 0u) {
		return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT,
			"a device stage serves one pack with rows, resident sequences and KV pages");
	}
	if (c->kv_pages_per_sequence > UINT32_MAX / SPARK_DEVICE_RUNNER_PAGE_SLOTS ||
		c->head_row_capacity > c->max_input_row_count) {
		return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT,
			"a device stage serves one pack with rows, resident sequences and KV pages");
	}
	tp_degree = c->tp_degree > 1u ? c->tp_degree : 1u;
	tp_rank = tp_degree > 1u ? c->tp_rank : 0u;
	if (c->stage_count > 1u || tp_degree > SPARK_DEVICE_COLLECTIVE_MAX_RANKS || tp_rank >= tp_degree) {
		return dsr_refuse(SPARK_STATUS_UNSUPPORTED,
			"a device stage serves one pipeline stage within the collective rank limit");
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkStageRunnerInitialize(SparkStageRunner *runner,
	const SparkStageRunnerConfiguration *c, const SparkStageRunnerModelInterface *model)
{
	DeviceServing *s;
	SparkStatus status = dsr_validate_init(runner, c, model);
	uint32_t tp_degree;
	uint32_t tp_rank;
	SparkDeviceStageRunnerConfig cfg;
	if (status != SPARK_STATUS_OK)
		return status;
	tp_degree = c->tp_degree > 1u ? c->tp_degree : 1u;
	tp_rank = tp_degree > 1u ? c->tp_rank : 0u;
	s = (DeviceServing *)dsr_alloc_zero(1u, sizeof(*s));
	if (s == 0)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	status = dsr_open_collective(s, tp_degree, tp_rank);
	cfg = (SparkDeviceStageRunnerConfig){
		.pack_path = c->rank_pack_path, .model = model, .max_rows = c->max_input_row_count,
		.sequences = c->resident_sequence_capacity,
		.max_context = c->kv_pages_per_sequence * SPARK_DEVICE_RUNNER_PAGE_SLOTS,
		.head_rows = c->head_row_capacity != 0u ? c->head_row_capacity : c->max_input_row_count,
		.state_budget_bytes = c->state_budget_bytes, .linear_weight_codec = c->linear_weight_codec,
		.output_vocabulary = c->output_vocabulary, .external_kv = 1u,
		.tp_degree = tp_degree, .tp_rank = tp_rank,
		.collective = s->has_collective != 0u ? &s->collective : 0
	};
	s->model = model;
	s->max_rows = cfg.max_rows;
	s->head_rows = cfg.head_rows;
	s->sequences = cfg.sequences;
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceStageRunnerOpen(&s->device, &cfg);
	if (status == SPARK_STATUS_OK)
		status = dsr_alloc_scratch(s);
	if (status != SPARK_STATUS_OK) {
		if (s->device != 0)
			SparkDeviceStageRunnerClose(s->device);
		if (s->has_collective != 0u)
			SparkDeviceCollectiveTb5Destroy(&s->collective);
		dsr_free(s);
		return status;
	}
	*runner = (SparkStageRunner){
		.abi_version = SPARK_STAGE_RUNNER_ABI_VERSION, .descriptor_bytes = SPARK_STAGE_RUNNER_BYTES,
		.flags = SparkStageRunnerImplementationFlags(), .stage_count = 1u,
		.tp_degree = tp_degree, .tp_rank = tp_rank, .owns_embedding = 1u, .owns_final_head = 1u,
		.private_state = s
	};
	return SPARK_STATUS_OK;
}

static SparkStatus dsr_read_buf(SparkDeviceQueue *queue, uint32_t *host_view,
	const SparkDeviceBuffer *scratch, const void *address, uint64_t bytes)
{
	SparkDeviceRange src;
	SparkDeviceRange dst = { scratch, (uint64_t)((uint8_t *)host_view - (uint8_t *)scratch->host) };
	SparkStatus status = SparkDeviceResolve((SparkDeviceAddress)(uintptr_t)address, bytes, &src);
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceCopy(queue, dst, src, bytes);
	return status == SPARK_STATUS_OK ? SparkDeviceQueueWait(queue, SPARK_DEVICE_WAIT_FOREVER) : status;
}

static SparkStatus dsr_write_buf(SparkDeviceQueue *queue, void *address,
	const SparkDeviceBuffer *scratch, const void *host_view, uint64_t bytes)
{
	SparkDeviceRange dst;
	SparkDeviceRange src = {
		scratch,
		(uint64_t)((const uint8_t *)host_view - (const uint8_t *)scratch->host)
	};
	SparkStatus status;
	if (address == 0)
		return SPARK_STATUS_OK;
	status = SparkDeviceResolve((SparkDeviceAddress)(uintptr_t)address, bytes, &dst);
	return status == SPARK_STATUS_OK ? SparkDeviceCopy(queue, dst, src, bytes) : status;
}

static uint32_t dsr_slot_unique(const uint32_t *slots, uint32_t lane, uint32_t slot, uint32_t cap)
{
	if (slot >= cap)
		return 0u;
	for (uint32_t prev = 0u; prev < lane; ++prev) {
		if (slots[prev] == slot)
			return 0u;
	}
	return 1u;
}

static SparkStatus dsr_push_head(DeviceServing *s, uint32_t head_row, uint32_t *head_count)
{
	if (*head_count >= s->head_rows) {
		return dsr_refuse(SPARK_STATUS_CAPACITY_EXCEEDED,
			"the dispatch needs more head rows than the device stage holds");
	}
	s->heads[(*head_count)++] = head_row;
	return SPARK_STATUS_OK;
}

static SparkStatus dsr_group_lane(DeviceServing *s, const SparkStageRunnerDispatch *d,
	uint32_t slot, DsrGroupState *st)
{
	const uint32_t rows = d->row_count;
	const uint32_t first = st->grouped;
	SparkStatus status;
	for (uint32_t row = 0u; row < rows; ++row) {
		if (d->host_sequence_of_row[row] != slot)
			continue;
		if (st->grouped >= rows) {
			return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT,
				"dispatch row grouping exceeded row count");
		}
		s->row_of[st->grouped] = row;
		s->tokens[st->grouped] = d->token_ids[row];
		s->positions[st->grouped] = d->host_positions[row];
		s->slots[st->grouped] = slot;
		if (st->prefill == 0u) {
			status = dsr_push_head(s, st->grouped, &st->head_count);
			if (status != SPARK_STATUS_OK)
				return status;
		}
		st->grouped++;
	}
	if (st->grouped == first) {
		return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT,
			"an active sequence has no row in the dispatch");
	}
	return st->prefill != 0u ? dsr_push_head(s, st->grouped - 1u, &st->head_count) : SPARK_STATUS_OK;
}

static SparkStatus dsr_group_rows(DeviceServing *s, const SparkStageRunnerDispatch *d,
	uint32_t prefill, uint32_t *head_count)
{
	const uint32_t lanes = d->active_sequence_count;
	DsrGroupState st = { .prefill = prefill, .grouped = 0u, .head_count = 0u };
	SparkStatus status;
	for (uint32_t lane = 0u; lane < lanes; ++lane) {
		const uint32_t slot = s->lane_slots[lane];
		s->lane_slots[lane] = slot;
		if (dsr_slot_unique(s->lane_slots, lane, slot, s->sequences) == 0u) {
			return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT,
				"active sequences must name distinct slots within capacity");
		}
		status = dsr_group_lane(s, d, slot, &st);
		if (status != SPARK_STATUS_OK)
			return status;
	}
	*head_count = st.head_count;
	return st.grouped == d->row_count
		? SPARK_STATUS_OK
		: dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT, "a row belongs to no active sequence");
}

static uint32_t dsr_rule_valid(const SparkRowSampling *r)
{
	if (r->inverse_temperature != r->inverse_temperature || r->nucleus != r->nucleus)
		return 0u;
	return SparkSamplingRuleValid(r);
}

static SparkStatus dsr_build_rules(DeviceServing *s, const SparkStageRunnerDispatch *d,
	uint32_t head_count)
{
	for (uint32_t i = 0u; i < d->row_count; ++i)
		s->head_of[i] = UINT32_MAX;
	for (uint32_t h = 0u; h < head_count; ++h)
		s->head_of[s->row_of[s->heads[h]]] = h;
	for (uint32_t e = 0u; e < d->distribution_count; ++e) {
		const SparkRowSampling rule = d->distribution_rules[e];
		const uint32_t row = d->distribution_rows[e];
		uint32_t head;
		if (dsr_rule_valid(&rule) == 0u ||
			(rule.logprobs != 0u && d->distribution_logprobs == 0)) {
			return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT,
				"a sampled row carries an invalid sampling rule or logprob destination");
		}
		if (row >= d->row_count || s->head_of[row] == UINT32_MAX) {
			return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT,
				"a sampled row is not a distinct head row of the dispatch");
		}
		head = s->head_of[row];
		s->head_of[row] = UINT32_MAX;
		s->dist_rows[e] = row;
		s->rules[e] = (SparkSampleRow){
			.seed = rule.seed, .inverse_temperature = rule.inverse_temperature,
			.nucleus = rule.nucleus, .top_k = rule.top_k, .logprobs = rule.logprobs,
			.head_row = head
		};
	}
	return SPARK_STATUS_OK;
}

static SparkStatus dsr_sample_step(DeviceServing *s, const SparkStageRunnerDispatch *d,
	uint32_t step, uint32_t *tokens)
{
	SparkDeviceStageRunnerSamples samples = { 0, 0, 0 };
	SparkStatus status;
	for (uint32_t e = 0u; e < d->distribution_count; ++e)
		s->rules[e].position = d->distribution_positions[e] + step;
	status = SparkDeviceStageRunnerSample(s->device, d->distribution_count, s->rules, &samples);
	if (status != SPARK_STATUS_OK)
		return status;
	if (d->distribution_count != 0u && samples.tokens == 0)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for (uint32_t e = 0u; e < d->distribution_count; ++e) {
		const uint32_t lp = s->rules[e].logprobs;
		tokens[s->dist_rows[e]] = samples.tokens[e];
		if (lp != 0u) {
			if (d->distribution_logprobs == 0 || samples.logprobs == 0 ||
				lp > SPARK_SAMPLING_MAX_LOGPROBS) {
				SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
			}
			memcpy(&d->distribution_logprobs[(uint64_t)e * SPARK_SAMPLING_MAX_LOGPROBS],
				&samples.logprobs[(uint64_t)e * SPARK_SAMPLE_MAX_LOGPROBS],
				(size_t)lp * sizeof(SparkSamplingLogprob));
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus dsr_check_tree(const SparkStageRunnerDispatch *d, uint32_t verify,
	uint32_t prefill, const uint32_t **parents)
{
	*parents = 0;
	if (d->tree == 0u)
		return SPARK_STATUS_OK;
	if (verify == 0u || prefill != 0u || d->active_sequence_count != 1u || d->host_parent_rows == 0) {
		return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT,
			"a tree frame is one sequence's verify step with its parent rows");
	}
	*parents = d->host_parent_rows;
	return SPARK_STATUS_OK;
}

static void dsr_emit_done(const SparkStageRunnerDispatch *d, const uint32_t *tokens,
	uint32_t rows, uint32_t steps)
{
	uint32_t count = rows * steps;
	SparkModelDriverCompletion c;
	if (d->completion_function == 0)
		return;
	c = (SparkModelDriverCompletion){
		.request_id = d->request_id, .sequence_id = d->sequence_id,
		.sequence_position = d->sequence_position, .accepted_token_count = count,
		.token_count = count, .tokens_per_sequence = steps, .status = SPARK_STATUS_OK
	};
	for (uint32_t i = 0u; i < count && i < SPARK_MODEL_DRIVER_COMPLETION_TOKEN_CAPACITY; ++i)
		c.token_ids[i] = tokens[i];
	d->completion_function(d->completion_context, &c);
}

static SparkStatus dsr_validate_dist(const DeviceServing *s, const SparkStageRunnerDispatch *d)
{
	if (d->distribution_count == 0u)
		return SPARK_STATUS_OK;
	if (d->distribution_rows == 0 || d->distribution_positions == 0 || d->distribution_rules == 0) {
		return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT,
			"sampled rows name their rows, positions and rules, within the head capacity");
	}
	if (d->distribution_count > s->head_rows || d->distribution_count > d->row_count) {
		return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT,
			"sampled rows name their rows, positions and rules, within the head capacity");
	}
	return SPARK_STATUS_OK;
}

static SparkStatus dsr_validate_dispatch(const DeviceServing *s, const SparkStageRunnerDispatch *d,
	uint32_t steps, uint32_t verify, uint32_t prefill)
{
	const uint32_t rows = d->row_count;
	SparkStatus status;
	if ((d->flags & ~SPARK_STAGE_RUNNER_DISPATCH_KNOWN_FLAGS) != 0u ||
		(d->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_DEFER) != 0u || d->hidden_input_bf16 != 0) {
		return dsr_refuse(SPARK_STATUS_UNSUPPORTED,
			"a device stage runs whole-model rows; deferred prefill and boundary input are not served");
	}
	status = dsr_validate_dist(s, d);
	if (status != SPARK_STATUS_OK)
		return status;
	if (rows == 0u || d->active_sequence_count == 0u || d->active_sequence_count > rows) {
		return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT,
			"a dispatch names rows and active sequences within capacity");
	}
	if (d->active_sequence_count > s->sequences || (uint64_t)rows * steps > s->max_rows) {
		return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT,
			"a dispatch names rows and active sequences within capacity");
	}
	if (d->token_ids == 0 || d->host_positions == 0 ||
		d->host_sequence_of_row == 0 || d->recurrent_index == 0) {
		return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT,
			"a dispatch names rows within capacity and its host row tables");
	}
	if (steps > 1u && (rows != d->active_sequence_count || verify != 0u || prefill != 0u)) {
		return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT,
			"a chain decodes one row per sequence without verify or prefill");
	}
	return SPARK_STATUS_OK;
}

static SparkStatus dsr_run_steps(DeviceServing *s, const SparkStageRunnerDispatch *d,
	const SparkDeviceStageRunnerBatch *batch, uint32_t steps)
{
	SparkDeviceStageRunnerResult result;
	SparkStatus status = SPARK_STATUS_OK;
	const uint32_t rows = d->row_count;
	for (uint32_t step = 0u; status == SPARK_STATUS_OK && step < steps; ++step) {
		uint32_t *tokens = s->output_tokens + (uint64_t)step * rows;
		float *scores = s->output_scores + (uint64_t)step * rows;
		const uint32_t *prev = step != 0u ? tokens - rows : tokens;
		for (uint32_t row = 0u; step != 0u && row < rows; ++row) {
			s->tokens[row] = prev[s->row_of[row]];
			s->positions[row]++;
		}
		status = SparkDeviceStageRunnerStep(s->device, batch, &result);
		for (uint32_t h = 0u; status == SPARK_STATUS_OK && h < batch->head_rows; ++h) {
			tokens[s->row_of[s->heads[h]]] = result.argmax[h];
			scores[s->row_of[s->heads[h]]] = result.logprob[4u * h];
		}
		if (status == SPARK_STATUS_OK && d->distribution_count != 0u)
			status = dsr_sample_step(s, d, step, tokens);
	}
	return status;
}

static SparkStatus dsr_copy_outputs(DeviceServing *s, SparkDeviceQueue *queue,
	const SparkStageRunnerDispatch *d, uint32_t rows, uint32_t steps)
{
	const uint64_t count = (uint64_t)rows * steps;
	SparkStatus status = dsr_write_buf(queue, d->output_token_ids, &s->scratch,
		s->output_tokens, count * sizeof(uint32_t));
	if (status == SPARK_STATUS_OK) {
		status = dsr_write_buf(queue, d->output_scores, &s->scratch,
			s->output_scores, count * sizeof(float));
	}
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceQueueWait(queue, SPARK_DEVICE_WAIT_FOREVER);
	return status;
}

SparkStatus SparkStageRunnerSubmit(SparkStageRunner *runner,
	const SparkStageRunnerDispatch *dispatch)
{
	DeviceServing *s = dsr_of(runner);
	SparkDeviceQueue *queue;
	const uint32_t *parents;
	uint32_t rows, steps, verify, prefill, head_count = 0u;
	SparkDeviceStageRunnerBatch batch;
	SparkStatus status;
	if (s == 0 || dispatch == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	rows = dispatch->row_count;
	steps = dispatch->chain_steps > 1u ? dispatch->chain_steps : 1u;
	verify = (dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY) != 0u ? 1u : 0u;
	prefill = (dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL) != 0u ? 1u : 0u;
	status = dsr_validate_dispatch(s, dispatch, steps, verify, prefill);
	if (status == SPARK_STATUS_OK)
		status = dsr_check_tree(dispatch, verify, prefill, &parents);
	if (status != SPARK_STATUS_OK)
		return status;
	queue = SparkDeviceStageRunnerQueue(s->device);
	status = dsr_read_buf(queue, s->lane_slots, &s->scratch, dispatch->recurrent_index,
		(uint64_t)dispatch->active_sequence_count * sizeof(uint32_t));
	if (status == SPARK_STATUS_OK)
		status = dsr_group_rows(s, dispatch, prefill, &head_count);
	if (status == SPARK_STATUS_OK)
		status = dsr_build_rules(s, dispatch, head_count);
	if (status != SPARK_STATUS_OK)
		return status;
	memset(s->output_tokens, 0, (size_t)rows * steps * sizeof(uint32_t));
	memset(s->output_scores, 0, (size_t)rows * steps * sizeof(float));
	batch = (SparkDeviceStageRunnerBatch){
		.rows = rows, .token_ids = s->tokens, .positions = s->positions,
		.sequence_of_row = s->slots, .head_rows = head_count,
		.head_row_index = s->heads, .verify = verify, .parent_rows = parents
	};
	status = dsr_run_steps(s, dispatch, &batch, steps);
	if (status == SPARK_STATUS_OK)
		status = dsr_copy_outputs(s, queue, dispatch, rows, steps);
	runner->stats.submitted_count++;
	if (status != SPARK_STATUS_OK) {
		runner->stats.failed_count++;
		runner->stats.last_status = (uint32_t)status;
		return status;
	}
	runner->stats.completed_count++;
	dsr_emit_done(dispatch, s->output_tokens, rows, steps);
	return SPARK_STATUS_OK;
}

SparkStatus SparkStageRunnerResetSlots(SparkStageRunner *runner, const uint32_t *slots,
	uint32_t count)
{
	DeviceServing *s = dsr_of(runner);
	SparkStatus status = SPARK_STATUS_OK;
	if (s == 0 || (count != 0u && slots == 0))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (uint32_t i = 0u; status == SPARK_STATUS_OK && i < count; ++i) {
		if (slots[i] >= s->sequences)
			return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT, "reset slot exceeds capacity");
		status = SparkDeviceRunnerResetSeq(s->device, slots[i]);
	}
	return status;
}

SparkStatus SparkStageRunnerGetStats(const SparkStageRunner *runner,
	SparkStageRunnerStats *stats_out)
{
	if (runner == 0 || stats_out == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*stats_out = runner->stats;
	return SPARK_STATUS_OK;
}

void SparkStageRunnerDestroy(SparkStageRunner *runner)
{
	DeviceServing *s = dsr_of(runner);
	if (s == 0)
		return;
	if (s->scratch.handle != 0u)
		(void)SparkDeviceFree(&s->scratch);
	dsr_free(s->rules);
	if (s->device != 0)
		SparkDeviceStageRunnerClose(s->device);
	if (s->has_collective != 0u)
		SparkDeviceCollectiveTb5Destroy(&s->collective);
	dsr_free(s);
	runner->private_state = 0;
}

uint32_t SparkStageKvLayers(const SparkStageRunner *r)
{
	const DeviceServing *s = dsr_of(r);
	return s != 0 ? SparkDeviceStageRunnerGeometry(s->device)->kv_layer_count : 0u;
}

SparkStatus SparkStageRunnerAttachKv(SparkStageRunner *r, const SparkStageRunnerKv *kv)
{
	DeviceServing *s = dsr_of(r);
	if (s == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SparkDeviceRunnerAttachKv(s->device, kv);
}

uint64_t SparkStageRunnerRecurrentBytes(const SparkStageRunner *r)
{
	const DeviceServing *s = dsr_of(r);
	return s != 0 ? SparkDeviceStageRunnerGeometry(s->device)->recurrent_bytes : 0u;
}

uint32_t SparkStageRunnerVerifyCapable(const SparkStageRunner *r)
{
	const DeviceServing *s = dsr_of(r);
	if (s == 0)
		return 0u;
	return (SparkDeviceStageRunnerGeometry(s->device)->recurrent_bytes == 0u ||
		s->model->keep_rows != 0) ? 1u : 0u;
}

uint64_t SparkStageCaptureNs(SparkStageRunner *r)
{
	(void)r;
	return 0u;
}

SparkStatus SparkStageRunnerKeepRows(SparkStageRunner *r, const uint32_t *kept,
	uint32_t sequences)
{
	DeviceServing *s = dsr_of(r);
	if (s == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SparkDeviceRunnerKeepRows(s->device, kept, sequences);
}

uint32_t SparkStageTreeCapable(const SparkStageRunner *runner)
{
	const DeviceServing *s = dsr_of(runner);
	SparkDeviceStageRunnerInfo info;
	if (s == 0 || SparkStageRunnerVerifyCapable(runner) == 0u ||
		SparkDeviceRunnerInfoGet(s->device, &info) != SPARK_STATUS_OK) {
		return 0u;
	}
	return info.tree_verify != 0u ? 1u : 0u;
}

uint32_t SparkStageTreeGrain(const SparkStageRunner *r)
{
	return SparkStageTreeCapable(r) != 0u ? SPARK_DEVICE_RUNNER_TREE_SLOT_GRAIN : 0u;
}

SparkStatus SparkStageRunnerKeepPath(SparkStageRunner *runner, const uint32_t *path_rows,
	const uint32_t *path_begin, const uint32_t *kept, uint32_t sequences)
{
	DeviceServing *s = dsr_of(runner);
	if (s == 0 || path_rows == 0 || path_begin == 0 || kept == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (uint32_t seq = 0u; seq < sequences; ++seq) {
		if (path_begin[seq + 1u] < path_begin[seq] ||
			kept[seq] != path_begin[seq + 1u] - path_begin[seq]) {
			return dsr_refuse(SPARK_STATUS_INVALID_ARGUMENT,
				"each sequence keeps the rows of its path");
		}
	}
	return SparkDeviceRunnerKeepPath(s->device, path_rows, path_begin, sequences);
}

SparkStatus SparkStageRunnerCheck(SparkStageRunner *r)
{
	if (dsr_of(r) == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

SparkStatus SparkStageRunnerSetTaps(SparkStageRunner *r, const SparkStageRunnerTapEntry *e,
	uint32_t n, uint32_t c)
{
	(void)r;
	(void)e;
	(void)c;
	return n == 0u ? SPARK_STATUS_OK
		: dsr_refuse(SPARK_STATUS_UNSUPPORTED, "a device stage has no hidden-state taps");
}

SparkStatus SparkStageRunnerTapShape(const SparkStageRunner *r, uint32_t *h, uint32_t *l)
{
	(void)r;
	(void)h;
	(void)l;
	SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
}

const uint16_t *SparkStageRunnerTapRows(const SparkStageRunner *r, uint32_t s, uint32_t rows,
	uint64_t *stride)
{
	(void)r;
	(void)s;
	(void)rows;
	(void)stride;
	return 0;
}

uint32_t SparkStageTapRow(const SparkStageRunner *r)
{
	(void)r;
	return 0u;
}

SparkStatus SparkStageRunnerRecurrentCopy(SPARK_STAGE_RECURRENT_COPY_PARAMS)
{
	DeviceServing *s = dsr_of(runner);
	SparkStatus status;
	if (s == 0 || (queue != 0 && queue != SparkDeviceStageRunnerQueue(s->device)))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = SparkDeviceRunnerStateCopy(s->device, to_buffer, slot,
		(SparkDeviceAddress)(uintptr_t)buffer, bytes);
	if (status == SPARK_STATUS_OK && queue == 0) {
		status = SparkDeviceQueueWait(SparkDeviceStageRunnerQueue(s->device),
			SPARK_DEVICE_WAIT_FOREVER);
	}
	return status;
}

SparkStatus SparkStageRunnerPackIdentity(const SparkStageRunner *runner, uint8_t *digest,
	uint32_t digest_bytes)
{
	const DeviceServing *s = dsr_of(runner);
	SparkDeviceStageRunnerInfo info;
	if (s == 0 || digest == 0 || digest_bytes < SPARK_SHA256_DIGEST_BYTES ||
		SparkDeviceRunnerInfoGet(s->device, &info) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SparkSha256HexToDigest(info.pack_sha256, digest);
}

const void *SparkStageRunnerProbeBuffers(const SparkStageRunner *r)
{
	(void)r;
	return 0;
}

void *SparkStageRunnerModel(const SparkStageRunner *r)
{
	const DeviceServing *s = dsr_of(r);
	return s != 0 ? SparkDeviceStageRunnerModel(s->device) : 0;
}

SparkDeviceQueue *SparkStageRunnerQueue(const SparkStageRunner *r)
{
	const DeviceServing *s = dsr_of(r);
	return s != 0 ? SparkDeviceStageRunnerQueue(s->device) : 0;
}
