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

typedef struct DeviceServing
{
	SparkDeviceStageRunner *device;
	const SparkStageRunnerModelInterface *model;
	SparkDeviceCollective collective;
	uint32_t max_rows, head_rows, has_collective;
	SparkDeviceBuffer scratch;
	uint32_t *lane_slots, *row_of, *tokens, *positions, *slots, *heads, *head_of, *output_tokens;
	float *output_scores;
	SparkSampleRow *rules;
} DeviceServing;

static SparkStatus ServingRefuse(SparkStatus status, const char *what) { fprintf(stderr,"device_serving_runner: %s\n",what); return(status); }
static DeviceServing *ServingOf(const SparkStageRunner *runner) { return(runner != 0 ? (DeviceServing *)runner->private_state : 0); }
uint32_t SparkStageRunnerImplementationFlags(void) { return(SPARK_STAGE_RUNNER_FLAG_OWN_PACK); }

static SparkStatus ServingScratch(DeviceServing *serving)
{
	const uint64_t rows = serving->max_rows;
	SparkStatus status = SparkDeviceAllocate(&serving->scratch,SPARK_DEVICE_SPACE_SHARED_COHERENT,rows * 9u * sizeof(uint32_t),"device serving rows");
	if ( status != SPARK_STATUS_OK ) return(status);
	uint32_t *base = (uint32_t *)serving->scratch.host;
	serving->lane_slots = base; serving->row_of = base + rows; serving->tokens = base + 2u * rows;
	serving->positions = base + 3u * rows; serving->slots = base + 4u * rows; serving->heads = base + 5u * rows;
	serving->output_tokens = base + 6u * rows; serving->output_scores = (float *)(base + 7u * rows); serving->head_of = base + 8u * rows;
	serving->rules = (SparkSampleRow *)calloc(serving->head_rows,sizeof(*serving->rules));
	if ( serving->rules == 0 ) { (void)SparkDeviceFree(&serving->scratch); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	return(SPARK_STATUS_OK);
}

static SparkStatus ServingOpenCollective(DeviceServing *serving, uint32_t tp_degree, uint32_t tp_rank)
{
	const char *hosts_env = getenv("SPARK_TB5_HOSTS"), *port_env = getenv("SPARK_TB5_BASE_PORT");
	const char *ptrs[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	char copy[1024];
	uint32_t count = 0u;
	unsigned port = 19700u;
	if ( tp_degree <= 1u || hosts_env == 0 || hosts_env[0] == '\0' ) return(SPARK_STATUS_OK);
	if ( strlen(hosts_env) >= sizeof(copy) ) return(ServingRefuse(SPARK_STATUS_INVALID_ARGUMENT,"SPARK_TB5_HOSTS exceeds 1023 bytes"));
	memcpy(copy,hosts_env,strlen(hosts_env) + 1u);
	for ( char *p = copy; *p != '\0' && count < SPARK_DEVICE_COLLECTIVE_MAX_RANKS; )
	{
		char *comma = strchr(p,',');
		if ( comma != 0 ) *comma = '\0';
		ptrs[count++] = p;
		if ( comma == 0 ) break;
		p = comma + 1;
	}
	if ( count != tp_degree ) return(ServingRefuse(SPARK_STATUS_INVALID_ARGUMENT,"SPARK_TB5_HOSTS must name one host per TP rank"));
	if ( port_env != 0 && port_env[0] != '\0' ) port = (unsigned)strtoul(port_env,0,10);
	if ( port == 0u || port > 65500u ) return(ServingRefuse(SPARK_STATUS_INVALID_ARGUMENT,"SPARK_TB5_BASE_PORT out of range"));
	const SparkStatus status = SparkDeviceCollectiveTb5Create(&serving->collective,tp_degree,tp_rank,ptrs,(uint16_t)port);
	if ( status == SPARK_STATUS_OK ) serving->has_collective = 1u;
	return(status);
}

SparkStatus SparkStageRunnerInitialize(SparkStageRunner *runner, const SparkStageRunnerConfiguration *c, const SparkStageRunnerModelInterface *model)
{
	DeviceServing *serving;
	SparkStatus status;
	const uint32_t tp_degree = c != 0 && c->tp_degree > 1u ? c->tp_degree : 1u;
	const uint32_t tp_rank = tp_degree > 1u ? c->tp_rank : 0u;
	if ( runner == 0 || c == 0 || model == 0 || c->abi_version != SPARK_STAGE_RUNNER_ABI_VERSION || c->rank_pack_path == 0 ||
		c->max_input_row_count == 0u || c->resident_sequence_capacity == 0u || c->kv_pages_per_sequence == 0u )
		return(ServingRefuse(SPARK_STATUS_INVALID_ARGUMENT,"a device stage serves one pack with rows, resident sequences and KV pages"));
	if ( c->stage_count > 1u || tp_degree > SPARK_DEVICE_COLLECTIVE_MAX_RANKS || tp_rank >= tp_degree )
		return(ServingRefuse(SPARK_STATUS_UNSUPPORTED,"a device stage serves one pipeline stage within the collective rank limit"));
	if ( (serving = (DeviceServing *)calloc(1u,sizeof(*serving))) == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	status = ServingOpenCollective(serving,tp_degree,tp_rank);
	const SparkDeviceStageRunnerConfig config = { .pack_path = c->rank_pack_path, .model = model, .max_rows = c->max_input_row_count,
		.sequences = c->resident_sequence_capacity, .max_context = c->kv_pages_per_sequence * SPARK_DEVICE_RUNNER_PAGE_SLOTS,
		.head_rows = c->head_row_capacity != 0u ? c->head_row_capacity : c->max_input_row_count,
		.state_budget_bytes = c->state_budget_bytes, .linear_weight_codec = c->linear_weight_codec,
		.output_vocabulary = c->output_vocabulary, .external_kv = 1u, .tp_degree = tp_degree, .tp_rank = tp_rank,
		.collective = serving->has_collective != 0u ? &serving->collective : 0 };
	serving->model = model; serving->max_rows = config.max_rows; serving->head_rows = config.head_rows;
	if ( status == SPARK_STATUS_OK ) status = SparkDeviceStageRunnerOpen(&serving->device,&config);
	if ( status == SPARK_STATUS_OK ) status = ServingScratch(serving);
	if ( status != SPARK_STATUS_OK )
	{
		if ( serving->device != 0 ) SparkDeviceStageRunnerClose(serving->device);
		if ( serving->has_collective != 0u ) SparkDeviceCollectiveTb5Destroy(&serving->collective);
		free(serving); return(status);
	}
	*runner = (SparkStageRunner){ .abi_version = SPARK_STAGE_RUNNER_ABI_VERSION, .descriptor_bytes = SPARK_STAGE_RUNNER_BYTES,
		.flags = SparkStageRunnerImplementationFlags(), .stage_count = 1u, .tp_degree = tp_degree, .tp_rank = tp_rank,
		.owns_embedding = 1u, .owns_final_head = 1u, .private_state = serving };
	return(SPARK_STATUS_OK);
}

static SparkStatus ServingRead(SparkDeviceQueue *queue, uint32_t *host_view, const SparkDeviceBuffer *scratch, const void *address, uint64_t bytes)
{
	SparkDeviceRange source, destination = { scratch,(uint64_t)((uint8_t *)host_view - (uint8_t *)scratch->host) };
	SparkStatus status = SparkDeviceResolve((SparkDeviceAddress)(uintptr_t)address,bytes,&source);
	if ( status == SPARK_STATUS_OK ) status = SparkDeviceCopy(queue,destination,source,bytes);
	return(status == SPARK_STATUS_OK ? SparkDeviceQueueWait(queue,SPARK_DEVICE_WAIT_FOREVER) : status);
}

static SparkStatus ServingWrite(SparkDeviceQueue *queue, void *address, const SparkDeviceBuffer *scratch, const void *host_view, uint64_t bytes)
{
	SparkDeviceRange destination, source = { scratch,(uint64_t)((const uint8_t *)host_view - (const uint8_t *)scratch->host) };
	if ( address == 0 ) return(SPARK_STATUS_OK);
	const SparkStatus status = SparkDeviceResolve((SparkDeviceAddress)(uintptr_t)address,bytes,&destination);
	return(status == SPARK_STATUS_OK ? SparkDeviceCopy(queue,destination,source,bytes) : status);
}

static SparkStatus ServingGroup(DeviceServing *serving, const SparkStageRunnerDispatch *dispatch, uint32_t prefill, uint32_t *head_count)
{
	const uint32_t rows = dispatch->row_count, lanes = dispatch->active_sequence_count;
	uint32_t lane, row, grouped = 0u;
	*head_count = 0u;
	for ( lane = 0u; lane < lanes; lane++ )
	{
		const uint32_t first = grouped;
		for ( row = 0u; row < rows; row++ )
			if ( dispatch->host_sequence_of_row[row] == serving->lane_slots[lane] )
			{
				serving->row_of[grouped] = row; serving->tokens[grouped] = dispatch->token_ids[row];
				serving->positions[grouped] = dispatch->host_positions[row]; serving->slots[grouped] = serving->lane_slots[lane];
				if ( prefill == 0u ) serving->heads[(*head_count)++] = grouped;
				grouped++;
			}
		if ( grouped == first ) return(ServingRefuse(SPARK_STATUS_INVALID_ARGUMENT,"an active sequence has no row in the dispatch"));
		if ( prefill != 0u ) serving->heads[(*head_count)++] = grouped - 1u;
	}
	return(grouped == rows ? SPARK_STATUS_OK : ServingRefuse(SPARK_STATUS_INVALID_ARGUMENT,"a row belongs to no active sequence"));
}

static SparkStatus ServingRules(DeviceServing *serving, const SparkStageRunnerDispatch *dispatch, uint32_t head_count)
{
	uint32_t head, entry;
	for ( head = 0u; head < dispatch->row_count; head++ ) serving->head_of[head] = UINT32_MAX;
	for ( head = 0u; head < head_count; head++ ) serving->head_of[serving->row_of[serving->heads[head]]] = head;
	for ( entry = 0u; entry < dispatch->distribution_count; entry++ )
	{
		const SparkRowSampling *rule = &dispatch->distribution_rules[entry];
		const uint32_t row = dispatch->distribution_rows[entry];
		if ( row >= dispatch->row_count || serving->head_of[row] == UINT32_MAX )
			return(ServingRefuse(SPARK_STATUS_INVALID_ARGUMENT,"a sampled row is not a head row of the dispatch"));
		serving->rules[entry] = (SparkSampleRow){ .seed = rule->seed, .inverse_temperature = rule->inverse_temperature, .nucleus = rule->nucleus,
			.top_k = rule->top_k, .logprobs = rule->logprobs, .head_row = serving->head_of[row] };
	}
	return(SPARK_STATUS_OK);
}

static SparkStatus ServingSample(DeviceServing *serving, const SparkStageRunnerDispatch *dispatch, uint32_t step, uint32_t *tokens)
{
	SparkDeviceStageRunnerSamples samples;
	uint32_t entry;
	SparkStatus status;
	for ( entry = 0u; entry < dispatch->distribution_count; entry++ ) serving->rules[entry].position = dispatch->distribution_positions[entry] + step;
	status = SparkDeviceStageRunnerSample(serving->device,dispatch->distribution_count,serving->rules,&samples);
	for ( entry = 0u; status == SPARK_STATUS_OK && entry < dispatch->distribution_count; entry++ )
	{
		tokens[dispatch->distribution_rows[entry]] = samples.tokens[entry];
		if ( dispatch->distribution_logprobs != 0 && dispatch->distribution_rules[entry].logprobs != 0u )
			memcpy(&dispatch->distribution_logprobs[(uint64_t)entry * SPARK_SAMPLING_MAX_LOGPROBS],&samples.logprobs[(uint64_t)entry * SPARK_SAMPLE_MAX_LOGPROBS],
				(size_t)dispatch->distribution_rules[entry].logprobs * sizeof(SparkSamplingLogprob));
	}
	return(status);
}

static SparkStatus ServingTree(const SparkStageRunnerDispatch *dispatch, uint32_t verify, uint32_t prefill, const uint32_t **parents)
{
	*parents = 0;
	if ( dispatch->tree == 0u ) return(SPARK_STATUS_OK);
	if ( verify == 0u || prefill != 0u || dispatch->active_sequence_count != 1u || dispatch->host_parent_rows == 0 )
		return(ServingRefuse(SPARK_STATUS_INVALID_ARGUMENT,"a tree frame is one sequence's verify step with its parent rows"));
	*parents = dispatch->host_parent_rows;
	return(SPARK_STATUS_OK);
}

static void ServingCompletion(const SparkStageRunnerDispatch *dispatch, const uint32_t *tokens, uint32_t rows, uint32_t steps)
{
	uint32_t index, count = rows * steps;
	if ( dispatch->completion_function == 0 ) return;
	SparkModelDriverCompletion completion = { .request_id = dispatch->request_id, .sequence_id = dispatch->sequence_id,
		.sequence_position = dispatch->sequence_position, .accepted_token_count = count, .token_count = count,
		.tokens_per_sequence = steps, .status = SPARK_STATUS_OK };
	for ( index = 0u; index < count && index < SPARK_MODEL_DRIVER_COMPLETION_TOKEN_CAPACITY; index++ ) completion.token_ids[index] = tokens[index];
	dispatch->completion_function(dispatch->completion_context,&completion);
}

SparkStatus SparkStageRunnerSubmit(SparkStageRunner *runner, const SparkStageRunnerDispatch *dispatch)
{
	DeviceServing *serving = ServingOf(runner);
	SparkDeviceStageRunnerResult result;
	SparkDeviceQueue *queue;
	const uint32_t *parents;
	uint32_t rows, steps, step, row, head, head_count = 0u, verify, prefill;
	SparkStatus status;
	if ( serving == 0 || dispatch == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	rows = dispatch->row_count; steps = dispatch->chain_steps > 1u ? dispatch->chain_steps : 1u;
	verify = (dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY) != 0u ? 1u : 0u;
	prefill = (dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL) != 0u ? 1u : 0u;
	if ( (dispatch->flags & ~SPARK_STAGE_RUNNER_DISPATCH_KNOWN_FLAGS) != 0u || (dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_DEFER) != 0u ||
		dispatch->hidden_input_bf16 != 0 )
		return(ServingRefuse(SPARK_STATUS_UNSUPPORTED,"a device stage runs whole-model rows; deferred prefill and boundary input are not served"));
	if ( dispatch->distribution_count != 0u && (dispatch->distribution_rows == 0 || dispatch->distribution_positions == 0 ||
		dispatch->distribution_rules == 0 || dispatch->distribution_count > serving->head_rows) )
		return(ServingRefuse(SPARK_STATUS_INVALID_ARGUMENT,"sampled rows name their rows, positions and rules, within the head capacity"));
	if ( rows == 0u || dispatch->active_sequence_count == 0u || dispatch->active_sequence_count > rows || (uint64_t)rows * steps > serving->max_rows ||
		dispatch->token_ids == 0 || dispatch->host_positions == 0 || dispatch->host_sequence_of_row == 0 || dispatch->recurrent_index == 0 ||
		(steps > 1u && (rows != dispatch->active_sequence_count || verify != 0u || prefill != 0u)) )
		return(ServingRefuse(SPARK_STATUS_INVALID_ARGUMENT,"a dispatch names rows within capacity, its host row tables and its sequences; a chain decodes one row per sequence"));
	queue = SparkDeviceStageRunnerQueue(serving->device);
	status = ServingTree(dispatch,verify,prefill,&parents);
	if ( status == SPARK_STATUS_OK ) status = ServingRead(queue,serving->lane_slots,&serving->scratch,dispatch->recurrent_index,(uint64_t)dispatch->active_sequence_count * sizeof(uint32_t));
	if ( status == SPARK_STATUS_OK ) status = ServingGroup(serving,dispatch,prefill,&head_count);
	if ( status != SPARK_STATUS_OK ) return(status);
	if ( head_count > serving->head_rows ) return(ServingRefuse(SPARK_STATUS_CAPACITY_EXCEEDED,"the dispatch needs more head rows than the device stage holds"));
	if ( (status = ServingRules(serving,dispatch,head_count)) != SPARK_STATUS_OK ) return(status);
	memset(serving->output_tokens,0,(size_t)rows * steps * sizeof(uint32_t));
	memset(serving->output_scores,0,(size_t)rows * steps * sizeof(float));
	const SparkDeviceStageRunnerBatch batch = { .rows = rows, .token_ids = serving->tokens, .positions = serving->positions,
		.sequence_of_row = serving->slots, .head_rows = head_count, .head_row_index = serving->heads, .verify = verify, .parent_rows = parents };
	for ( step = 0u; status == SPARK_STATUS_OK && step < steps; step++ )
	{
		uint32_t *tokens = serving->output_tokens + (uint64_t)step * rows;
		float *scores = serving->output_scores + (uint64_t)step * rows;
		const uint32_t *previous = step != 0u ? tokens - rows : tokens;
		for ( row = 0u; step != 0u && row < rows; row++ ) { serving->tokens[row] = previous[serving->row_of[row]]; serving->positions[row]++; }
		status = SparkDeviceStageRunnerStep(serving->device,&batch,&result);
		for ( head = 0u; status == SPARK_STATUS_OK && head < head_count; head++ )
		{
			tokens[serving->row_of[serving->heads[head]]] = result.argmax[head];
			scores[serving->row_of[serving->heads[head]]] = result.logprob[4u * head];
		}
		if ( status == SPARK_STATUS_OK && dispatch->distribution_count != 0u ) status = ServingSample(serving,dispatch,step,tokens);
	}
	if ( status == SPARK_STATUS_OK ) status = ServingWrite(queue,dispatch->output_token_ids,&serving->scratch,serving->output_tokens,(uint64_t)rows * steps * sizeof(uint32_t));
	if ( status == SPARK_STATUS_OK ) status = ServingWrite(queue,dispatch->output_scores,&serving->scratch,serving->output_scores,(uint64_t)rows * steps * sizeof(float));
	if ( status == SPARK_STATUS_OK ) status = SparkDeviceQueueWait(queue,SPARK_DEVICE_WAIT_FOREVER);
	runner->stats.submitted_count++;
	if ( status != SPARK_STATUS_OK ) { runner->stats.failed_count++; runner->stats.last_status = (uint32_t)status; return(status); }
	runner->stats.completed_count++;
	ServingCompletion(dispatch,serving->output_tokens,rows,steps);
	return(SPARK_STATUS_OK);
}

SparkStatus SparkStageRunnerResetSlots(SparkStageRunner *runner, const uint32_t *slots, uint32_t count)
{
	DeviceServing *serving = ServingOf(runner);
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t index;
	if ( serving == 0 || (count != 0u && slots == 0) ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( index = 0u; status == SPARK_STATUS_OK && index < count; index++ ) status = SparkDeviceStageRunnerResetSequence(serving->device,slots[index]);
	return(status);
}

SparkStatus SparkStageRunnerGetStats(const SparkStageRunner *runner, SparkStageRunnerStats *stats_out)
{
	if ( runner == 0 || stats_out == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*stats_out = runner->stats;
	return(SPARK_STATUS_OK);
}

void SparkStageRunnerDestroy(SparkStageRunner *runner)
{
	DeviceServing *serving = ServingOf(runner);
	if ( serving == 0 ) return;
	if ( serving->scratch.handle != 0u ) (void)SparkDeviceFree(&serving->scratch);
	free(serving->rules);
	if ( serving->device != 0 ) SparkDeviceStageRunnerClose(serving->device);
	if ( serving->has_collective != 0u ) SparkDeviceCollectiveTb5Destroy(&serving->collective);
	free(serving);
	runner->private_state = 0;
}

uint32_t SparkStageRunnerKvLayerCount(const SparkStageRunner *r) { const DeviceServing *s = ServingOf(r); return(s != 0 ? SparkDeviceStageRunnerGeometry(s->device)->kv_layer_count : 0u); }
SparkStatus SparkStageRunnerAttachKv(SparkStageRunner *r, const SparkStageRunnerKv *kv) { DeviceServing *s = ServingOf(r); if ( s == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); return(SparkDeviceStageRunnerAttachKv(s->device,kv)); }
uint64_t SparkStageRunnerRecurrentBytes(const SparkStageRunner *r) { const DeviceServing *s = ServingOf(r); return(s != 0 ? SparkDeviceStageRunnerGeometry(s->device)->recurrent_bytes : 0u); }
uint32_t SparkStageRunnerVerifyCapable(const SparkStageRunner *r) { const DeviceServing *s = ServingOf(r); return(s != 0 && (SparkDeviceStageRunnerGeometry(s->device)->recurrent_bytes == 0u || s->model->keep_rows != 0) ? 1u : 0u); }
uint64_t SparkStageRunnerTakeCaptureNs(SparkStageRunner *r) { (void)r; return(0u); }
SparkStatus SparkStageRunnerKeepRows(SparkStageRunner *r, const uint32_t *kept, uint32_t sequences) { DeviceServing *s = ServingOf(r); if ( s == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); return(SparkDeviceStageRunnerKeepRows(s->device,kept,sequences)); }

uint32_t SparkStageRunnerTreeVerifyCapable(const SparkStageRunner *runner)
{
	const DeviceServing *serving = ServingOf(runner);
	SparkDeviceStageRunnerInfo info;
	if ( serving == 0 || SparkStageRunnerVerifyCapable(runner) == 0u || SparkDeviceStageRunnerInfoGet(serving->device,&info) != SPARK_STATUS_OK ) return(0u);
	return(info.tree_verify != 0u ? 1u : 0u);
}

uint32_t SparkStageRunnerTreeSlotGrain(const SparkStageRunner *r) { return(SparkStageRunnerTreeVerifyCapable(r) != 0u ? SPARK_DEVICE_RUNNER_TREE_SLOT_GRAIN : 0u); }

SparkStatus SparkStageRunnerKeepPath(SparkStageRunner *runner, const uint32_t *path_rows, const uint32_t *path_begin, const uint32_t *kept, uint32_t sequences)
{
	DeviceServing *serving = ServingOf(runner);
	uint32_t sequence;
	if ( serving == 0 || path_rows == 0 || path_begin == 0 || kept == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( sequence = 0u; sequence < sequences; sequence++ )
		if ( path_begin[sequence + 1u] < path_begin[sequence] || kept[sequence] != path_begin[sequence + 1u] - path_begin[sequence] )
			return(ServingRefuse(SPARK_STATUS_INVALID_ARGUMENT,"each sequence keeps the rows of its path"));
	return(SparkDeviceStageRunnerKeepPath(serving->device,path_rows,path_begin,sequences));
}

SparkStatus SparkStageRunnerCheck(SparkStageRunner *r) { if ( ServingOf(r) == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); return(SPARK_STATUS_OK); }
SparkStatus SparkStageRunnerSetTaps(SparkStageRunner *r, const SparkStageRunnerTapEntry *e, uint32_t n, uint32_t c) { (void)r; (void)e; (void)c; return(n == 0u ? SPARK_STATUS_OK : ServingRefuse(SPARK_STATUS_UNSUPPORTED,"a device stage has no hidden-state taps")); }
SparkStatus SparkStageRunnerTapShape(const SparkStageRunner *r, uint32_t *h, uint32_t *l) { (void)r; (void)h; (void)l; SPARK_FAIL(SPARK_STATUS_UNSUPPORTED); }
const uint16_t *SparkStageRunnerTapRows(const SparkStageRunner *r, uint32_t s, uint32_t rows, uint64_t *stride) { (void)r; (void)s; (void)rows; (void)stride; return(0); }
uint32_t SparkStageRunnerTapFirstRow(const SparkStageRunner *r) { (void)r; return(0u); }

SparkStatus SparkStageRunnerRecurrentCopy(SparkStageRunner *runner, uint32_t to_buffer, uint32_t slot, void *buffer, uint64_t bytes, SparkDeviceQueue *queue)
{
	DeviceServing *serving = ServingOf(runner);
	SparkStatus status;
	if ( serving == 0 || (queue != 0 && queue != SparkDeviceStageRunnerQueue(serving->device)) ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = SparkDeviceStageRunnerRecurrentCopy(serving->device,to_buffer,slot,(SparkDeviceAddress)(uintptr_t)buffer,bytes);
	if ( status == SPARK_STATUS_OK && queue == 0 ) status = SparkDeviceQueueWait(SparkDeviceStageRunnerQueue(serving->device),SPARK_DEVICE_WAIT_FOREVER);
	return(status);
}

SparkStatus SparkStageRunnerPackIdentity(const SparkStageRunner *runner, uint8_t *digest, uint32_t digest_bytes)
{
	const DeviceServing *serving = ServingOf(runner);
	SparkDeviceStageRunnerInfo info;
	if ( serving == 0 || digest == 0 || digest_bytes < SPARK_SHA256_DIGEST_BYTES || SparkDeviceStageRunnerInfoGet(serving->device,&info) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return(SparkSha256HexToDigest(info.pack_sha256,digest));
}

const void *SparkStageRunnerProbeBuffers(const SparkStageRunner *r) { (void)r; return(0); }
void *SparkStageRunnerModel(const SparkStageRunner *r) { const DeviceServing *s = ServingOf(r); return(s != 0 ? SparkDeviceStageRunnerModel(s->device) : 0); }
SparkDeviceQueue *SparkStageRunnerQueue(const SparkStageRunner *r) { const DeviceServing *s = ServingOf(r); return(s != 0 ? SparkDeviceStageRunnerQueue(s->device) : 0); }
