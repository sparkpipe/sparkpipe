#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_model_batch_engine.h"
#include "sparkpipe/spark_model_resident_deployment.h"
#include "sparkpipe/spark_quant_arm.h"

#define SPARK_MODEL_BATCH_FILE_SCHEMA_VERSION 1u
#define SPARK_MODEL_BATCH_STAGE_PROFILE_EVENT_CAPACITY_MAX 1048576u

typedef struct BatchFileRequest {
	SparkModelBatchSubmitRequest request;
	uint32_t *prompt_token_ids;
	uint8_t submitted;
} BatchFileRequest;

typedef struct BatchFile {
	SparkModelBatchEngineConfiguration engine;
	uint32_t maximum_new_submissions_per_progress;
	uint32_t sequential_submissions;
	uint32_t request_count;
	BatchFileRequest *requests;
	uint32_t *token_arena;
	size_t token_arena_cap;
	size_t token_arena_used;
	uint64_t *id_scratch;
} BatchFile;

typedef struct BatchOutput {
	uint32_t terminal_count;
	uint32_t error_count;
	uint32_t write_failed;
	uint32_t stage_completion_count;
	uint32_t stage_completion_capacity;
	uint32_t dropped_stage_completion_count;
	SparkModelPipelineStageCompletion *stage_completions;
	uint8_t *pending_output;
	size_t pending_output_bytes;
	size_t pending_output_capacity;
} BatchOutput;

typedef struct BatchArgs {
	const char *deployment_path;
	const char *runtime_root;
	const char *batch_path;
	const char *quant_arm_path;
	uint32_t profile_stages;
} BatchArgs;

static const char *const kBatchFileMembers[] = {
	"schema_version", "connect_timeout_ms", "request_capacity",
	"max_context_tokens", "max_prefill_rows_per_submission",
	"maximum_messages_per_rank_per_progress",
	"maximum_new_submissions_per_progress", "stop_token_ids", "requests"
};

static const char *const kBatchRequestMembers[] = {
	"request_id", "sequence_id", "priority", "output_token_budget",
	"prompt_token_ids"
};

static int32_t json_member(const SparkJsonDocument *doc, int32_t obj,
	const char *name)
{
	return SparkJsonFindObjectMember(doc, obj, name);
}

static SparkStatus json_read_uint(const SparkJsonDocument *doc, int32_t obj,
	const char *name, uint32_t *value)
{
	int32_t tok = json_member(doc, obj, name);
	if (tok < 0)
		return SPARK_STATUS_SCHEMA_ERROR;
	return SparkJsonGetUInt32(doc, tok, value);
}

static SparkStatus json_read_wide(const SparkJsonDocument *doc, int32_t obj,
	const char *name, uint64_t *value)
{
	int32_t tok = json_member(doc, obj, name);
	if (tok < 0)
		return SPARK_STATUS_SCHEMA_ERROR;
	return SparkJsonGetUInt64(doc, tok, value);
}

static int32_t cmp_u64(const void *left, const void *right)
{
	uint64_t a = *(const uint64_t *)left;
	uint64_t b = *(const uint64_t *)right;
	if (a < b)
		return -1;
	return a > b ? 1 : 0;
}

static void file_destroy(BatchFile *file)
{
	if (file == 0)
		return;
	free(file->token_arena);
	free(file->id_scratch);
	free(file->requests);
	memset(file, 0, sizeof(*file));
}

static size_t sum_batch_tokens(const SparkJsonDocument *doc, int32_t arr,
	uint32_t max_ctx)
{
	size_t total = 0u;
	int32_t elem = SparkJsonGetArrayElementFirst(doc, arr);
	while (elem >= 0) {
		if (SparkJsonTokenIsType(doc, elem, SPARK_JSON_TOKEN_OBJECT)) {
			int32_t tok = json_member(doc, elem, "prompt_token_ids");
			if (tok >= 0 && SparkJsonTokenIsType(doc, tok, SPARK_JSON_TOKEN_ARRAY)) {
				uint32_t n = SparkJsonGetArrayElementCount(doc, tok);
				if (n <= max_ctx)
					total += (size_t)n;
			}
		}
		elem = SparkJsonGetArrayElementNext(doc, arr, elem);
	}
	return total > 0u ? total : 1u;
}

static SparkStatus init_batch_requests(const SparkJsonDocument *doc, int32_t arr,
	BatchFile *file)
{
	uint32_t count;
	size_t tok_cap;
	if (!SparkJsonTokenIsType(doc, arr, SPARK_JSON_TOKEN_ARRAY))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	count = SparkJsonGetArrayElementCount(doc, arr);
	if (count == 0u || count > file->engine.request_capacity) {
		fprintf(stderr,
			"sparkpipe_model_batch refused: the batch has %u requests and "
			"request_capacity is %u; every request must fit the engine's "
			"request_capacity\n", count, file->engine.request_capacity);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	const size_t id_cap = (size_t)count + (size_t)count;
	tok_cap = sum_batch_tokens(doc, arr, file->engine.max_context_tokens);
	file->requests = (BatchFileRequest *)calloc(count, sizeof(BatchFileRequest));
	file->token_arena = (uint32_t *)calloc(tok_cap, sizeof(uint32_t));
	file->id_scratch = (uint64_t *)calloc(id_cap, sizeof(*file->id_scratch));
	if (file->requests == 0 || file->token_arena == 0 || file->id_scratch == 0)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	file->request_count = count;
	file->token_arena_cap = tok_cap;
	file->token_arena_used = 0u;
	return SPARK_STATUS_OK;
}

static SparkStatus parse_tokens(const SparkJsonDocument *doc, int32_t arr,
	BatchFile *file, uint32_t **tokens_out, uint32_t *count_out)
{
	uint32_t *tokens;
	uint32_t count, i;
	int32_t elem;
	SparkStatus status = SPARK_STATUS_OK;
	if (!SparkJsonTokenIsType(doc, arr, SPARK_JSON_TOKEN_ARRAY))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	count = SparkJsonGetArrayElementCount(doc, arr);
	if (count == 0u || count > file->engine.max_context_tokens ||
		(size_t)count > file->token_arena_cap - file->token_arena_used)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	tokens = file->token_arena + file->token_arena_used;
	elem = SparkJsonGetArrayElementFirst(doc, arr);
	for (i = 0u; status == SPARK_STATUS_OK && i < count; i++) {
		if (elem < 0)
			status = SPARK_STATUS_SCHEMA_ERROR;
		else
			status = SparkJsonGetUInt32(doc, elem, &tokens[i]);
		elem = SparkJsonGetArrayElementNext(doc, arr, elem);
	}
	if (status == SPARK_STATUS_OK) {
		file->token_arena_used += (size_t)count;
		*tokens_out = tokens;
		*count_out = count;
	}
	SPARK_RETURN(status);
}

static SparkStatus validate_request(const SparkModelBatchSubmitRequest *req,
	uint32_t max_ctx)
{
	if (req->request_id == 0u || req->sequence_id == 0u)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (req->output_token_budget == 0u)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (req->output_token_budget > max_ctx - req->prompt_token_count)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}

static SparkStatus parse_request(const SparkJsonDocument *doc, int32_t obj,
	BatchFile *file, BatchFileRequest *freq)
{
	SparkModelBatchSubmitRequest *req = &freq->request;
	uint32_t member_n = (uint32_t)(sizeof(kBatchRequestMembers) /
		sizeof(kBatchRequestMembers[0]));
	int32_t tok;
	SparkStatus status;
	if (!SparkJsonTokenIsType(doc, obj, SPARK_JSON_TOKEN_OBJECT))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	status = SparkJsonValidateObjectMembersExact(doc, obj,
		kBatchRequestMembers, member_n);
	memset(req, 0, sizeof(*req));
	req->abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
	req->descriptor_bytes = SPARK_MODEL_BATCH_SUBMIT_REQUEST_BYTES;
	req->top_p = 1.0f;
	if (status == SPARK_STATUS_OK)
		status = json_read_wide(doc, obj, "request_id", &req->request_id);
	if (status == SPARK_STATUS_OK)
		status = json_read_wide(doc, obj, "sequence_id", &req->sequence_id);
	if (status == SPARK_STATUS_OK)
		status = json_read_uint(doc, obj, "priority", &req->priority);
	if (status == SPARK_STATUS_OK)
		status = json_read_uint(doc, obj, "output_token_budget",
			&req->output_token_budget);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	tok = json_member(doc, obj, "prompt_token_ids");
	if (tok < 0)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	status = parse_tokens(doc, tok, file, &freq->prompt_token_ids,
		&req->prompt_token_count);
	req->prompt_token_ids = freq->prompt_token_ids;
	if (status == SPARK_STATUS_OK)
		status = validate_request(req, file->engine.max_context_tokens);
	SPARK_RETURN(status);
}

static SparkStatus check_unique_ids(const BatchFile *file)
{
	uint64_t *req_ids = file->id_scratch;
	uint64_t *seq_ids = file->id_scratch + file->request_count;
	uint32_t i;
	for (i = 0u; i < file->request_count; i++) {
		req_ids[i] = file->requests[i].request.request_id;
		seq_ids[i] = file->requests[i].request.sequence_id;
	}
	qsort(req_ids, file->request_count, sizeof(*req_ids), cmp_u64);
	qsort(seq_ids, file->request_count, sizeof(*seq_ids), cmp_u64);
	for (i = 1u; i < file->request_count; i++) {
		if (req_ids[i] == req_ids[i - 1u] || seq_ids[i] == seq_ids[i - 1u])
			SPARK_FAIL(SPARK_STATUS_DUPLICATE);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus parse_requests(const SparkJsonDocument *doc, int32_t arr,
	BatchFile *file)
{
	uint32_t i;
	int32_t elem;
	SparkStatus status = init_batch_requests(doc, arr, file);
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	elem = SparkJsonGetArrayElementFirst(doc, arr);
	for (i = 0u; status == SPARK_STATUS_OK && i < file->request_count; i++) {
		if (elem < 0)
			status = SPARK_STATUS_SCHEMA_ERROR;
		else
			status = parse_request(doc, elem, file, &file->requests[i]);
		elem = SparkJsonGetArrayElementNext(doc, arr, elem);
	}
	if (status != SPARK_STATUS_OK)
		SPARK_RETURN(status);
	return check_unique_ids(file);
}

static SparkStatus check_stop_dups(const uint32_t *ids, uint32_t count)
{
	uint32_t i, left;
	for (i = 0u; i < count; i++) {
		for (left = 0u; left < i; left++) {
			if (ids[left] == ids[i])
				SPARK_FAIL(SPARK_STATUS_DUPLICATE);
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus parse_stop_tokens(const SparkJsonDocument *doc, int32_t arr,
	BatchFile *file)
{
	uint32_t i;
	int32_t elem;
	SparkStatus status = SPARK_STATUS_OK;
	if (!SparkJsonTokenIsType(doc, arr, SPARK_JSON_TOKEN_ARRAY))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	file->engine.stop_token_count = SparkJsonGetArrayElementCount(doc, arr);
	if (file->engine.stop_token_count >
		SPARK_MODEL_BATCH_ENGINE_MAX_STOP_TOKEN_COUNT)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	elem = SparkJsonGetArrayElementFirst(doc, arr);
	for (i = 0u; status == SPARK_STATUS_OK &&
		i < file->engine.stop_token_count; i++) {
		if (elem < 0)
			status = SPARK_STATUS_SCHEMA_ERROR;
		else
			status = SparkJsonGetUInt32(doc, elem,
				&file->engine.stop_token_ids[i]);
		elem = SparkJsonGetArrayElementNext(doc, arr, elem);
	}
	if (status == SPARK_STATUS_OK)
		status = check_stop_dups(file->engine.stop_token_ids,
			file->engine.stop_token_count);
	SPARK_RETURN(status);
}

static SparkStatus parse_file_fields(const SparkJsonDocument *doc, int32_t root,
	BatchFile *file)
{
	uint32_t schema_ver = 0u;
	uint32_t member_n = (uint32_t)(sizeof(kBatchFileMembers) /
		sizeof(kBatchFileMembers[0]));
	SparkStatus status;
	if (!SparkJsonTokenIsType(doc, root, SPARK_JSON_TOKEN_OBJECT))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	status = SparkJsonValidateObjectMembersExact(doc, root, kBatchFileMembers,
		member_n);
	if (status == SPARK_STATUS_OK)
		status = json_read_uint(doc, root, "schema_version", &schema_ver);
	if (status == SPARK_STATUS_OK &&
		schema_ver != SPARK_MODEL_BATCH_FILE_SCHEMA_VERSION)
		status = SPARK_STATUS_SCHEMA_ERROR;
	if (status == SPARK_STATUS_OK)
		status = json_read_uint(doc, root, "connect_timeout_ms",
			&file->engine.connect_timeout_ms);
	if (status == SPARK_STATUS_OK)
		status = json_read_uint(doc, root, "request_capacity",
			&file->engine.request_capacity);
	if (status == SPARK_STATUS_OK)
		status = json_read_uint(doc, root, "max_context_tokens",
			&file->engine.max_context_tokens);
	if (status == SPARK_STATUS_OK)
		status = json_read_uint(doc, root, "max_prefill_rows_per_submission",
			&file->engine.max_prefill_rows_per_submission);
	if (status == SPARK_STATUS_OK)
		status = json_read_uint(doc, root, "maximum_messages_per_rank_per_progress",
			&file->engine.maximum_messages_per_rank_per_progress);
	if (status == SPARK_STATUS_OK)
		status = json_read_uint(doc, root, "maximum_new_submissions_per_progress",
			&file->maximum_new_submissions_per_progress);
	SPARK_RETURN(status);
}

static SparkStatus load_batch_file(const char *path, BatchFile *file)
{
	SparkJsonDocument doc;
	int32_t root, stop_tok, req_tok;
	SparkStatus status;
	memset(file, 0, sizeof(*file));
	SparkJsonDocumentReset(&doc);
	status = SparkJsonLoadFile(path, &doc);
	root = status == SPARK_STATUS_OK ? SparkJsonGetRootToken(&doc) : -1;
	if (status == SPARK_STATUS_OK)
		status = parse_file_fields(&doc, root, file);
	stop_tok = status == SPARK_STATUS_OK ?
		json_member(&doc, root, "stop_token_ids") : -1;
	if (status == SPARK_STATUS_OK) {
		status = stop_tok < 0 ? SPARK_STATUS_SCHEMA_ERROR :
			parse_stop_tokens(&doc, stop_tok, file);
	}
	req_tok = status == SPARK_STATUS_OK ?
		json_member(&doc, root, "requests") : -1;
	if (status == SPARK_STATUS_OK) {
		status = req_tok < 0 ? SPARK_STATUS_SCHEMA_ERROR :
			parse_requests(&doc, req_tok, file);
	}
	SparkJsonDocumentDestroy(&doc);
	if (status != SPARK_STATUS_OK)
		file_destroy(file);
	SPARK_RETURN(status);
}

static const char *event_name(uint32_t kind)
{
	switch (kind) {
	case SPARK_MODEL_BATCH_EVENT_REQUEST_ACCEPTED:
		return "accepted";
	case SPARK_MODEL_BATCH_EVENT_TOKEN:
		return "token";
	case SPARK_MODEL_BATCH_EVENT_REQUEST_COMPLETED:
		return "completed";
	case SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED:
		return "cancelled";
	case SPARK_MODEL_BATCH_EVENT_ERROR:
		return "error";
	default:
		return "unknown";
	}
}

static SparkStatus init_output_arena(const BatchFile *file, BatchOutput *output)
{
	uint64_t total_ev = 4u;
	size_t cap;
	for (uint32_t i = 0u; i < file->request_count; i++)
		total_ev += (uint64_t)file->requests[i].request.output_token_budget + 4u;
	if (total_ev > 131072u)
		total_ev = 131072u;
	cap = (size_t)total_ev * 512u;
	if (cap < 262144u)
		cap = 262144u;
	output->pending_output = (uint8_t *)calloc(cap, 1u);
	if (output->pending_output == 0)
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	output->pending_output_capacity = cap;
	return SPARK_STATUS_OK;
}

static void flush_output(BatchOutput *output)
{
	ssize_t written;
	if (output->write_failed != 0u)
		return;
	while (output->pending_output_bytes != 0u) {
		written = write(STDOUT_FILENO, output->pending_output,
			output->pending_output_bytes);
		if (written > 0) {
			memmove(output->pending_output, output->pending_output + written,
				output->pending_output_bytes - (size_t)written);
			output->pending_output_bytes -= (size_t)written;
			continue;
		}
		if (written < 0 && errno == EINTR)
			continue;
		if (written < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
			return;
		output->write_failed = 1u;
		return;
	}
}

static int32_t format_event(const SparkModelBatchEvent *ev, char *buf,
	size_t cap)
{
	const char *stop = (ev->flags & SPARK_MODEL_BATCH_EVENT_FLAG_STOP_TOKEN)
		!= 0u ? "true" : "false";
	int32_t len = snprintf(buf, cap,
		"{\"schema_version\":1,\"event\":\"%s\",\"status\":%u,"
		"\"request_id\":%" PRIu64 ",\"sequence_id\":%" PRIu64 ","
		"\"request_handle\":%" PRIu64 ",\"token_id\":%u,\"token_index\":%u,"
		"\"generated_token_count\":%u,\"stop_token\":%s",
		event_name(ev->kind), ev->status, ev->request_id, ev->sequence_id,
		ev->request_handle, ev->token_id, ev->token_index,
		ev->generated_token_count, stop);
	if (len >= 0 && (size_t)len < cap) {
		len += snprintf(buf + len, cap - (size_t)len,
			",\"monotonic_ns\":%" PRIu64 ",\"cached_prompt_tokens\":%u}\n",
			ev->monotonic_ns, ev->cached_prompt_token_count);
	}
	if (len < 0 || (size_t)len >= cap)
		return -1;
	return len;
}

static void write_event(void *event_context, const SparkModelBatchEvent *ev)
{
	BatchOutput *output = (BatchOutput *)event_context;
	char line[768];
	int32_t len = format_event(ev, line, sizeof(line));
	if (output->pending_output_bytes != 0u)
		flush_output(output);
	if (len < 0 || (size_t)len > output->pending_output_capacity - output->pending_output_bytes)
		output->write_failed = 1u;
	else {
		memcpy(output->pending_output + output->pending_output_bytes, line,
			(size_t)len);
		output->pending_output_bytes += (size_t)len;
		flush_output(output);
	}
	if (ev->kind == SPARK_MODEL_BATCH_EVENT_REQUEST_COMPLETED ||
		ev->kind == SPARK_MODEL_BATCH_EVENT_REQUEST_CANCELLED ||
		ev->kind == SPARK_MODEL_BATCH_EVENT_ERROR)
		output->terminal_count++;
	if (ev->kind == SPARK_MODEL_BATCH_EVENT_ERROR)
		output->error_count++;
}

static void record_stage(void *completion_context,
	const SparkModelPipelineStageCompletion *completion)
{
	BatchOutput *output = (BatchOutput *)completion_context;
	if (output->stage_completion_count == output->stage_completion_capacity) {
		output->dropped_stage_completion_count++;
		return;
	}
	output->stage_completions[output->stage_completion_count++] = *completion;
}

static SparkStatus init_stage_profile(const BatchFile *file,
	uint32_t stage_count, BatchOutput *output)
{
	uint64_t event_cap, sub_cap = 0u;
	uint32_t i;
	for (i = 0u; i < file->request_count; i++) {
		sub_cap += (uint64_t)file->requests[i].request.prompt_token_count +
			file->requests[i].request.output_token_budget + 1u;
	}
	event_cap = sub_cap * stage_count;
	if (event_cap > SPARK_MODEL_BATCH_STAGE_PROFILE_EVENT_CAPACITY_MAX)
		event_cap = SPARK_MODEL_BATCH_STAGE_PROFILE_EVENT_CAPACITY_MAX;
	if (event_cap == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	output->stage_completion_capacity = (uint32_t)event_cap;
	output->stage_completions = (SparkModelPipelineStageCompletion *)calloc(
		output->stage_completion_capacity,
		sizeof(output->stage_completions[0]));
	if (output->stage_completions == 0)
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	return SPARK_STATUS_OK;
}

static int32_t write_stage_profile(const BatchOutput *output)
{
	const SparkModelPipelineStageCompletion *c;
	uint32_t i;
	for (i = 0u; i < output->stage_completion_count; i++) {
		c = &output->stage_completions[i];
		if (fprintf(stderr,
			"sparkpipe_stage_profile submission=%" PRIu64 " stage=%u kind=%u "
			"lanes=%u rows=%u status=%u flags=%u queue_ns=%" PRIu64
			" service_ns=%" PRIu64 " elapsed_ns=%" PRIu64
			" completion_ns=%" PRIu64 " device_bytes=%" PRIu64
			" host_bytes=%" PRIu64 "\n",
			c->submission_id, c->stage_index, c->work_kind,
			c->active_sequence_count, c->row_count, c->status, c->flags,
			c->queue_delay_ns, c->service_time_ns, c->client_elapsed_ns,
			c->client_completion_time_ns, c->device_memcpy_bytes,
			c->host_staging_bytes) < 0)
			return -1;
	}
	if (fprintf(stderr,
		"sparkpipe_stage_profile_summary events=%u dropped=%u\n",
		output->stage_completion_count,
		output->dropped_stage_completion_count) < 0)
		return -2;
	return fflush(stderr) == 0 ? 0 : -3;
}

static int32_t write_json_str(const char *text)
{
	char escaped[8192];
	size_t len = 0u;
	if (text == 0 || !SparkJsonAppendEscaped(escaped, sizeof(escaped), &len,
		text, strlen(text)))
		return -1;
	if (fputc('"', stdout) == EOF || fputs(escaped, stdout) == EOF ||
		fputc('"', stdout) == EOF)
		return -2;
	return 0;
}

static int32_t write_quant_arm(const SparkQuantArm *arm)
{
	uint32_t rank;
	if (fprintf(stdout,
		",\"arm_id\":\"%s\",\"arm_digest\":\"%s\",\"arm_kv\":\"%s\","
		"\"pack_set_sha256\":\"%s\",\"pack_sha256\":[",
		arm->arm_id, arm->arm_digest, arm->kv_text, arm->pack_set_sha256) < 0)
		return -1;
	for (rank = 0u; rank < arm->rank_count; rank++) {
		const char *sep = rank == 0u ? "" : ",";
		if (fprintf(stdout, "%s\"%s\"", sep, arm->pack_sha256[rank]) < 0)
			return -2;
	}
	return fputc(']', stdout) == EOF ? -3 : 0;
}

static int32_t write_ready(const SparkModelServingAdapterDescriptor *desc,
	const SparkQuantArm *arm)
{
	if (fputs("{\"schema_version\":1,\"event\":\"ready\",\"adapter_id\":",
		stdout) == EOF || write_json_str(desc->adapter_id) < 0)
		return -1;
	if (fputs(",\"model_id\":", stdout) == EOF ||
		write_json_str(desc->model_id) < 0)
		return -1;
	if (fputs(",\"model_revision\":", stdout) == EOF ||
		write_json_str(desc->model_revision) < 0)
		return -1;
	if (fprintf(stdout,
		",\"stage_count\":%u,\"linear_weight_codec\":%u,"
		"\"expert_weight_codec\":%u,\"kv_cache_codec\":%u",
		desc->stage_count, desc->linear_weight_codec,
		desc->expert_weight_codec, desc->kv_cache_codec) < 0)
		return -2;
	if (arm != 0 && write_quant_arm(arm) < 0)
		return -3;
	if (fputs("}\n", stdout) == EOF)
		return -4;
	return fflush(stdout) == 0 ? 0 : -5;
}

static SparkStatus submit_batch(SparkModelBatchEngine *engine,
	const BatchFile *file, uint32_t first, uint32_t count)
{
	SparkModelBatchRequestHandle handle;
	uint32_t i;
	SparkStatus status = SPARK_STATUS_OK;
	for (i = first; status == SPARK_STATUS_OK && i < first + count; i++)
		status = SparkModelBatchEngineSubmit(engine, &file->requests[i].request,
			&handle);
	SPARK_RETURN(status);
}

static int32_t poll_engine(
	const SparkModelResidentClientPollDescriptor *descs,
	uint32_t desc_count, uint64_t deadline_ns)
{
	struct pollfd fds[SPARK_MODEL_BATCH_ENGINE_MAX_POLL_DESCRIPTORS];
	uint32_t i;
	int32_t status, timeout_ms = -1;
	struct timespec now;
	for (i = 0u; i < desc_count; i++) {
		fds[i].fd = descs[i].fd;
		fds[i].events = 0;
		fds[i].revents = 0;
		if ((descs[i].events & SPARK_MODEL_RESIDENT_CLIENT_POLL_READ) != 0u)
			fds[i].events |= POLLIN;
		if ((descs[i].events & SPARK_MODEL_RESIDENT_CLIENT_POLL_WRITE) != 0u)
			fds[i].events |= POLLOUT;
	}
	if (deadline_ns != 0u) {
		uint64_t now_ns, rem_ms;
		if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
			return -1;
		now_ns = (uint64_t)now.tv_sec * UINT64_C(1000000000) +
			(uint64_t)now.tv_nsec;
		rem_ms = deadline_ns > now_ns ?
			(deadline_ns - now_ns + 999999u) / 1000000u : 0u;
		timeout_ms = rem_ms > INT32_MAX ? INT32_MAX : (int32_t)rem_ms;
	}
	status = poll(fds, desc_count, timeout_ms);
	return status >= 0 || errno == EINTR ? 0 : -1;
}

static SparkStatus step_sequential(SparkModelBatchEngine *engine,
	const BatchFile *file, const BatchOutput *output, uint32_t *submitted,
	uint32_t *closed)
{
	SparkStatus status = SPARK_STATUS_OK;
	if (file->sequential_submissions == 0u)
		return SPARK_STATUS_OK;
	while (*submitted < file->request_count &&
		output->terminal_count == *submitted) {
		status = submit_batch(engine, file, *submitted, 1u);
		if (status != SPARK_STATUS_OK)
			SPARK_RETURN(status);
		(*submitted)++;
	}
	if (*submitted == file->request_count && *closed == 0u) {
		status = SparkModelBatchEngineCloseAdmission(engine);
		*closed = 1u;
	}
	SPARK_RETURN(status);
}

static SparkStatus wait_batch_poll(SparkModelBatchEngine *engine)
{
	SparkModelResidentClientPollDescriptor
		descs[SPARK_MODEL_BATCH_ENGINE_MAX_POLL_DESCRIPTORS];
	uint32_t desc_count = 0u;
	SparkStatus status = SparkModelBatchEngineGetPollDescriptors(engine, descs,
		SPARK_MODEL_BATCH_ENGINE_MAX_POLL_DESCRIPTORS, &desc_count);
	if (status == SPARK_STATUS_OK && poll_engine(descs, desc_count,
		SparkModelBatchEngineNextProgressNs(engine)) < 0)
		return SPARK_STATUS_IO_ERROR;
	return status;
}

static SparkStatus check_batch_idle(SparkModelBatchEngine *engine)
{
	SparkModelBatchEngineView view;
	SparkStatus status = SparkModelBatchEngineGetView(engine, &view);
	if (status == SPARK_STATUS_OK &&
		(view.live_request_count != 0u || view.inflight_submission_count != 0u))
		return SPARK_STATUS_BUSY;
	return status;
}

static uint32_t batch_done(const BatchFile *file, const BatchOutput *output)
{
	return (output->terminal_count >= file->request_count ||
		output->write_failed != 0u) ? 1u : 0u;
}

static SparkStatus run_batch(SparkModelBatchEngine *engine, BatchFile *file,
	BatchOutput *output, uint32_t *submitted_count, uint32_t admission_closed)
{
	uint32_t submitted = *submitted_count;
	SparkStatus status = SPARK_STATUS_OK;
	while (status == SPARK_STATUS_OK && batch_done(file, output) == 0u) {
		status = step_sequential(engine, file, output, &submitted,
			&admission_closed);
		if (status != SPARK_STATUS_OK)
			break;
		flush_output(output);
		status = SparkModelBatchEngineProgress(engine,
			file->maximum_new_submissions_per_progress);
		flush_output(output);
		if (status != SPARK_STATUS_OK || batch_done(file, output) != 0u)
			break;
		if (file->sequential_submissions != 0u &&
			output->terminal_count == submitted)
			continue;
		status = wait_batch_poll(engine);
	}
	if (status == SPARK_STATUS_OK)
		status = check_batch_idle(engine);
	SPARK_RETURN(status);
}

static int32_t parse_args(int32_t argc, char **argv, BatchArgs *args)
{
	int32_t i;
	memset(args, 0, sizeof(*args));
	for (i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--deployment") == 0 && i + 1 < argc)
			args->deployment_path = argv[++i];
		else if (strcmp(argv[i], "--runtime-root") == 0 && i + 1 < argc)
			args->runtime_root = argv[++i];
		else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc)
			args->batch_path = argv[++i];
		else if (strcmp(argv[i], "--quant-arm") == 0 && i + 1 < argc)
			args->quant_arm_path = argv[++i];
		else if (strcmp(argv[i], "--profile-stages") == 0)
			args->profile_stages = 1u;
		else
			return -1;
	}
	if (args->deployment_path == 0 || args->runtime_root == 0 ||
		args->batch_path == 0)
		return -2;
	return 0;
}

static SparkStatus apply_env_flags(BatchFile *file)
{
	if (getenv("SPARK_MODEL_BATCH_SEQUENTIAL") != 0)
		file->sequential_submissions = 1u;
#ifdef DEBUG
	if (getenv("SPARK_MODEL_BATCH_DECODE_AFTER_PREFILL") != 0)
		file->engine.flags |= SPARK_MODEL_BATCH_ENGINE_FLAG_DECODE_AFTER_PREFILL;
#else
	if (getenv("SPARK_MODEL_BATCH_DECODE_AFTER_PREFILL") != 0) {
		fprintf(stderr,
			"sparkpipe_model_batch refused: "
			"SPARK_MODEL_BATCH_DECODE_AFTER_PREFILL is a DEBUG measurement "
			"switch; use build/debug/sparkpipe_model_batch\n");
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
#endif
	return SPARK_STATUS_OK;
}

static SparkStatus connect_engine(const BatchArgs *args,
	SparkModelResidentDeployment *dep, BatchFile *file, BatchOutput *output,
	SparkModelBatchEngine **engine_out)
{
	static char index_path[4200];
	(void)snprintf(index_path, sizeof(index_path),
		"%s/prefix_index_batch.spi", args->runtime_root);
	file->engine.abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
	file->engine.descriptor_bytes = SPARK_MODEL_BATCH_ENGINE_CONFIGURATION_BYTES;
	file->engine.inflight_budget_ns =
		SPARK_MODEL_BATCH_ENGINE_DEFAULT_INFLIGHT_BUDGET_NS;
	file->engine.deployment = dep;
	file->engine.runtime_root = args->runtime_root;
	file->engine.prefix_index_path = index_path;
	file->engine.event_function = write_event;
	file->engine.event_context = output;
	if (args->profile_stages != 0u) {
		file->engine.stage_completion_function = record_stage;
		file->engine.stage_completion_context = output;
	}
	return SparkModelBatchEngineConnect(&file->engine, engine_out);
}

static SparkStatus execute_batch(SparkModelBatchEngine *engine,
	BatchFile *file, BatchOutput *output, const SparkQuantArm *arm)
{
	const SparkModelServingAdapterDescriptor *desc;
	uint32_t admission_closed = 0u, submitted_count = 0u;
	uint32_t initial_count;
	SparkStatus status = SPARK_STATUS_OK;
	desc = SparkModelBatchEngineGetAdapterDescriptor(engine);
	if (desc == 0 || write_ready(desc, arm) < 0)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	initial_count = file->sequential_submissions != 0u ?
		0u : file->request_count;
	status = submit_batch(engine, file, 0u, initial_count);
	if (status == SPARK_STATUS_OK && file->sequential_submissions == 0u) {
		status = SparkModelBatchEngineCloseAdmission(engine);
		admission_closed = 1u;
	}
	if (status == SPARK_STATUS_OK) {
		int32_t fl = fcntl(STDOUT_FILENO, F_GETFL, 0);
		(void)fcntl(STDOUT_FILENO, F_SETFL, fl | O_NONBLOCK);
		status = run_batch(engine, file, output, &submitted_count,
			admission_closed);
		fl = fcntl(STDOUT_FILENO, F_GETFL, 0);
		(void)fcntl(STDOUT_FILENO, F_SETFL, fl & ~O_NONBLOCK);
	}
	flush_output(output);
	if (status == SPARK_STATUS_OK &&
		(output->write_failed != 0u || output->pending_output_bytes != 0u))
		status = SPARK_STATUS_IO_ERROR;
	SPARK_RETURN(status);
}

static SparkStatus finish_batch(SparkModelBatchEngine *engine,
	const BatchFile *file, const BatchOutput *output, uint32_t profile_stages,
	SparkStatus status)
{
	SparkModelBatchEngineView view;
	SparkStatus destroy_status;
	uint32_t failed_stage = SPARK_MODEL_PIPELINE_CLIENT_INVALID_STAGE_INDEX;
	uint32_t view_valid = 0u;
	if (engine != 0 &&
		SparkModelBatchEngineGetView(engine, &view) == SPARK_STATUS_OK) {
		view_valid = 1u;
		if (status != SPARK_STATUS_OK)
			failed_stage = view.pipeline.failed_stage_index;
	}
	destroy_status = SparkModelBatchEngineDestroy(engine);
	if (status == SPARK_STATUS_OK && destroy_status != SPARK_STATUS_OK)
		status = destroy_status;
	if (profile_stages != 0u && output->stage_completions != 0 &&
		write_stage_profile(output) < 0 && status == SPARK_STATUS_OK)
		status = SPARK_STATUS_IO_ERROR;
	if (status == SPARK_STATUS_OK && output->error_count != 0u)
		status = SPARK_STATUS_INVALID_ARGUMENT;
	if (status != SPARK_STATUS_OK &&
		failed_stage != SPARK_MODEL_PIPELINE_CLIENT_INVALID_STAGE_INDEX)
		fprintf(stderr, "sparkpipe_model_batch_failure status=%u stage=%u\n",
			status, failed_stage);
	if (view_valid != 0u) {
		fprintf(stderr,
			"sparkpipe_model_batch_pipeline submitted=%" PRIu64
			" continued=%" PRIu64 " admitted=%" PRIu64
			" rejected=%" PRIu64 " leases=%u\n",
			view.pipeline.submitted_count, view.pipeline.continued_count,
			view.pipeline.admitted_count, view.pipeline.rejected_count,
			view.pipeline.active_continue_lease_count);
	}
	fprintf(stderr,
		"sparkpipe_model_batch_status=%u terminal=%u requests=%u\n",
		status, output->terminal_count, file->request_count);
	return status;
}

int main(int argc, char **argv)
{
	static SparkQuantArm quant_arm;
	static char resolved_root[4096];
	SparkModelResidentDeployment dep;
	SparkModelBatchEngine *engine = 0;
	BatchFile file;
	BatchOutput output;
	BatchArgs args;
	char arm_err[512];
	SparkStatus status;
	if (parse_args(argc, argv, &args) < 0) {
		fprintf(stderr,
			"usage: sparkpipe_model_batch --deployment PATH "
			"--runtime-root PATH --batch PATH [--quant-arm ARM_JSON] "
			"[--profile-stages]\n");
		return 2;
	}
	if (realpath(args.runtime_root, resolved_root) == 0) {
		fprintf(stderr,
			"sparkpipe_model_batch: --runtime-root %s cannot be resolved "
			"errno=%d\n", args.runtime_root, errno);
		return 1;
	}
	args.runtime_root = resolved_root;
	if (args.quant_arm_path != 0 && SparkQuantArmLoadFile(args.quant_arm_path,
		&quant_arm, arm_err, (uint32_t)sizeof(arm_err)) != SPARK_STATUS_OK) {
		fprintf(stderr, "sparkpipe_model_batch: --quant-arm %s REFUSED: %s\n",
			args.quant_arm_path, arm_err);
		return 2;
	}
	memset(&output, 0, sizeof(output));
	memset(&file, 0, sizeof(file));
	SparkModelResidentDeploymentReset(&dep);
	status = SparkModelResidentDeploymentLoad(args.deployment_path, &dep);
	if (status == SPARK_STATUS_OK)
		status = load_batch_file(args.batch_path, &file);
	if (status == SPARK_STATUS_OK)
		status = apply_env_flags(&file);
	if (status == SPARK_STATUS_OK)
		status = init_output_arena(&file, &output);
	if (status == SPARK_STATUS_OK && args.profile_stages != 0u)
		status = init_stage_profile(&file, dep.node_count, &output);
	if (status == SPARK_STATUS_OK)
		status = connect_engine(&args, &dep, &file, &output, &engine);
	if (status == SPARK_STATUS_OK) {
		const SparkQuantArm *arm = args.quant_arm_path != 0 ? &quant_arm : 0;
		status = execute_batch(engine, &file, &output, arm);
	}
	status = finish_batch(engine, &file, &output, args.profile_stages, status);
	file_destroy(&file);
	SparkModelResidentDeploymentDestroy(&dep);
	free(output.stage_completions);
	free(output.pending_output);
	return status == SPARK_STATUS_OK ? 0 : 1;
}
