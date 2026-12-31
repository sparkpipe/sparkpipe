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

static SparkStatus json_word(const SparkJsonDocument *doc, int32_t obj,
	const char *name, uint32_t *value)
{
	int32_t tok = SparkJsonFindObjectMember(doc, obj, name);
	return tok < 0 ? SPARK_STATUS_SCHEMA_ERROR : SparkJsonGetUInt32(doc, tok, value);
}

static SparkStatus json_wide(const SparkJsonDocument *doc, int32_t obj,
	const char *name, uint64_t *value)
{
	int32_t tok = SparkJsonFindObjectMember(doc, obj, name);
	return tok < 0 ? SPARK_STATUS_SCHEMA_ERROR : SparkJsonGetUInt64(doc, tok, value);
}

static int32_t cmp_u64(const void *left, const void *right)
{
	uint64_t a = *(const uint64_t *)left, b = *(const uint64_t *)right;
	return (a > b) - (a < b);
}

static void *batch_alloc(size_t count, size_t elem)
{
	return calloc(count, elem);
}

static void batch_free(void *ptr)
{
	free(ptr);
}

static void file_destroy(BatchFile *file)
{
	uint32_t i;
	if (file == 0)
		return;
	for (i = 0u; file->requests != 0 && i < file->request_count; i++)
		free(file->requests[i].prompt_token_ids);
	free(file->requests);
	memset(file, 0, sizeof(*file));
}

static SparkStatus parse_tokens(const SparkJsonDocument *doc, int32_t arr,
	uint32_t max_count, uint32_t **tokens_out, uint32_t *count_out)
{
	uint32_t *tokens;
	uint32_t count, i;
	int32_t elem;
	SparkStatus status = SPARK_STATUS_OK;
	if (!SparkJsonTokenIsType(doc, arr, SPARK_JSON_TOKEN_ARRAY))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	count = SparkJsonGetArrayElementCount(doc, arr);
	if (count == 0 || count > max_count)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	tokens = (uint32_t *)batch_alloc(count, sizeof(uint32_t));
	if (tokens == 0)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	elem = SparkJsonGetArrayElementFirst(doc, arr);
	for (i = 0u; status == 0 && i < count; i++) {
		if (elem < 0)
			status = SPARK_STATUS_SCHEMA_ERROR;
		else
			status = SparkJsonGetUInt32(doc, elem, &tokens[i]);
		elem = SparkJsonGetArrayElementNext(doc, arr, elem);
	}
	if (status != 0)
		batch_free(tokens);
	else {
		*tokens_out = tokens;
		*count_out = count;
	}
	SPARK_RETURN(status);
}

static SparkStatus validate_request(const SparkModelBatchSubmitRequest *req,
	uint32_t max_ctx)
{
	if (req->request_id == 0 || req->sequence_id == 0)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (req->output_token_budget == 0)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (req->output_token_budget > max_ctx - req->prompt_token_count)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}

static SparkStatus parse_request(const SparkJsonDocument *doc, int32_t obj,
	uint32_t max_ctx, BatchFileRequest *freq)
{
	SparkModelBatchSubmitRequest *req = &freq->request;
	if (!SparkJsonTokenIsType(doc, obj, SPARK_JSON_TOKEN_OBJECT))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	SparkStatus st = SparkJsonValidateObjectMembersExact(doc, obj, kBatchRequestMembers, 5u);
	*req = (SparkModelBatchSubmitRequest){
		.abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION,
		.descriptor_bytes = SPARK_MODEL_BATCH_SUBMIT_REQUEST_BYTES,
		.top_p = 1.0f
	};
	if (!st) st = json_wide(doc, obj, "request_id", &req->request_id);
	if (!st) st = json_wide(doc, obj, "sequence_id", &req->sequence_id);
	if (!st) st = json_word(doc, obj, "priority", &req->priority);
	if (!st) st = json_word(doc, obj, "output_token_budget", &req->output_token_budget);
	if (st) SPARK_RETURN(st);
	int32_t tok = SparkJsonFindObjectMember(doc, obj, "prompt_token_ids");
	if (tok < 0) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	st = parse_tokens(doc, tok, max_ctx, &freq->prompt_token_ids, &req->prompt_token_count);
	req->prompt_token_ids = freq->prompt_token_ids;
	return st ? st : validate_request(req, max_ctx);
}

static SparkStatus check_unique_ids(const BatchFile *file)
{
	uint64_t *req_ids = (uint64_t *)batch_alloc(file->request_count, sizeof(uint64_t));
	uint64_t *seq_ids = (uint64_t *)batch_alloc(file->request_count, sizeof(uint64_t));
	uint32_t i;
	SparkStatus status = SPARK_STATUS_OK;
	if (req_ids == 0 || seq_ids == 0) {
		batch_free(seq_ids);
		batch_free(req_ids);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	for (i = 0u; i < file->request_count; i++) {
		req_ids[i] = file->requests[i].request.request_id;
		seq_ids[i] = file->requests[i].request.sequence_id;
	}
	qsort(req_ids, file->request_count, sizeof(*req_ids), cmp_u64);
	qsort(seq_ids, file->request_count, sizeof(*seq_ids), cmp_u64);
	for (i = 1u; status == 0 && i < file->request_count; i++) {
		if (req_ids[i] == req_ids[i - 1u] || seq_ids[i] == seq_ids[i - 1u])
			status = SPARK_STATUS_DUPLICATE;
	}
	batch_free(seq_ids);
	batch_free(req_ids);
	SPARK_RETURN(status);
}

static SparkStatus parse_requests(const SparkJsonDocument *doc, int32_t arr,
	BatchFile *file)
{
	uint32_t count, i;
	int32_t elem;
	SparkStatus status = SPARK_STATUS_OK;
	if (!SparkJsonTokenIsType(doc, arr, SPARK_JSON_TOKEN_ARRAY))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	count = SparkJsonGetArrayElementCount(doc, arr);
	if (count == 0 || count > file->engine.request_capacity) {
		fprintf(stderr,
			"sparkpipe_model_batch refused: the batch has %u requests and "
			"request_capacity is %u; every request must fit the engine's "
			"request_capacity\n", count, file->engine.request_capacity);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	file->requests = (BatchFileRequest *)batch_alloc(count, sizeof(BatchFileRequest));
	if (file->requests == 0)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	file->request_count = count;
	elem = SparkJsonGetArrayElementFirst(doc, arr);
	for (i = 0u; status == 0 && i < file->request_count; i++) {
		if (elem < 0)
			status = SPARK_STATUS_SCHEMA_ERROR;
		else
			status = parse_request(doc, elem,
				file->engine.max_context_tokens, &file->requests[i]);
		elem = SparkJsonGetArrayElementNext(doc, arr, elem);
	}
	if (status != 0)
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
	for (i = 0u; status == 0 &&
		i < file->engine.stop_token_count; i++) {
		if (elem < 0)
			status = SPARK_STATUS_SCHEMA_ERROR;
		else
			status = SparkJsonGetUInt32(doc, elem,
				&file->engine.stop_token_ids[i]);
		elem = SparkJsonGetArrayElementNext(doc, arr, elem);
	}
	if (status == 0)
		status = check_stop_dups(file->engine.stop_token_ids,
			file->engine.stop_token_count);
	SPARK_RETURN(status);
}

static SparkStatus parse_file_fields(const SparkJsonDocument *doc, int32_t root,
	BatchFile *file)
{
	uint32_t schema_ver = 0u;
	const struct {
		const char *key;
		uint32_t *dst;
	} fields[] = {
		{"connect_timeout_ms", &file->engine.connect_timeout_ms},
		{"request_capacity", &file->engine.request_capacity},
		{"max_context_tokens", &file->engine.max_context_tokens},
		{"max_prefill_rows_per_submission", &file->engine.max_prefill_rows_per_submission},
		{"maximum_messages_per_rank_per_progress", &file->engine.maximum_messages_per_rank_per_progress},
		{"maximum_new_submissions_per_progress", &file->maximum_new_submissions_per_progress},
	};
	if (!SparkJsonTokenIsType(doc, root, SPARK_JSON_TOKEN_OBJECT))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	SparkStatus st = SparkJsonValidateObjectMembersExact(doc, root, kBatchFileMembers, 9u);
	if (!st) st = json_word(doc, root, "schema_version", &schema_ver);
	if (!st && schema_ver != SPARK_MODEL_BATCH_FILE_SCHEMA_VERSION) st = SPARK_STATUS_SCHEMA_ERROR;
	for (uint32_t idx = 0u; !st && idx < 6u; ++idx)
		st = json_word(doc, root, fields[idx].key, fields[idx].dst);
	SPARK_RETURN(st);
}

static SparkStatus load_batch_file(const char *path, BatchFile *file)
{
	SparkJsonDocument doc;
	int32_t root, stop_tok, req_tok;
	SparkStatus status;
	memset(file, 0, sizeof(*file));
	SparkJsonDocumentReset(&doc);
	status = SparkJsonLoadFile(path, &doc);
	root = status == 0 ? SparkJsonGetRootToken(&doc) : -1;
	if (status == 0)
		status = parse_file_fields(&doc, root, file);
	stop_tok = status == 0 ?
		SparkJsonFindObjectMember(&doc, root, "stop_token_ids") : -1;
	if (status == 0) {
		status = stop_tok < 0 ? SPARK_STATUS_SCHEMA_ERROR :
			parse_stop_tokens(&doc, stop_tok, file);
	}
	req_tok = status == 0 ?
		SparkJsonFindObjectMember(&doc, root, "requests") : -1;
	if (status == 0) {
		status = req_tok < 0 ? SPARK_STATUS_SCHEMA_ERROR :
			parse_requests(&doc, req_tok, file);
	}
	SparkJsonDocumentDestroy(&doc);
	if (status != 0)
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

static int32_t alloc_output_buf(BatchOutput *output, size_t bytes)
{
	size_t cap, req;
	uint8_t *grown;
	if (bytes <= output->pending_output_capacity - output->pending_output_bytes)
		return 0;
	if (bytes > SIZE_MAX - output->pending_output_bytes)
		return -1;
	req = output->pending_output_bytes + bytes;
	cap = output->pending_output_capacity ?
		output->pending_output_capacity : 4096u;
	while (cap < req)
		cap = cap > SIZE_MAX / 2u ? req : cap * 2u;
	grown = (uint8_t *)realloc(output->pending_output, cap);
	if (grown == 0)
		return -1;
	output->pending_output = grown;
	output->pending_output_capacity = cap;
	return 0;
}

static void flush_output(BatchOutput *output)
{
	ssize_t written;
	if (output->write_failed)
		return;
	while (output->pending_output_bytes) {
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

static int32_t format_event(const SparkModelBatchEvent *ev, char *buf, size_t cap)
{
	const char *stop = (ev->flags & SPARK_MODEL_BATCH_EVENT_FLAG_STOP_TOKEN) ? "true" : "false";
	int32_t len = snprintf(buf, cap,
		"{\"schema_version\":1,\"event\":\"%s\",\"status\":%u,"
		"\"request_id\":%" PRIu64 ",\"sequence_id\":%" PRIu64 ","
		"\"request_handle\":%" PRIu64 ",\"token_id\":%u,\"token_index\":%u,"
		"\"generated_token_count\":%u,\"stop_token\":%s,"
		"\"monotonic_ns\":%" PRIu64 ",\"cached_prompt_tokens\":%u}\n",
		event_name(ev->kind), ev->status, ev->request_id, ev->sequence_id,
		ev->request_handle, ev->token_id, ev->token_index,
		ev->generated_token_count, stop, ev->monotonic_ns, ev->cached_prompt_token_count);
	return (len < 0 || (size_t)len >= cap) ? -1 : len;
}

static void write_event(void *event_context, const SparkModelBatchEvent *ev)
{
	BatchOutput *output = (BatchOutput *)event_context;
	char line[768];
	int32_t len = format_event(ev, line, sizeof(line));
	if (len < 0 || alloc_output_buf(output, (size_t)len) != 0)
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
	if (event_cap == 0)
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
	char *escaped = SparkJsonEscapeString(text);
	int32_t result = 0;
	if (escaped == 0)
		return -1;
	if (fputc('"', stdout) == EOF || fputs(escaped, stdout) == EOF ||
		fputc('"', stdout) == EOF)
		result = -2;
	batch_free(escaped);
	return result;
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
		const char *sep = rank == 0 ? "" : ",";
		if (fprintf(stdout, "%s\"%s\"", sep, arm->pack_sha256[rank]) < 0)
			return -2;
	}
	return fputc(']', stdout) == EOF ? -3 : 0;
}

static int32_t write_ready(const SparkModelServingAdapterDescriptor *d, const SparkQuantArm *arm)
{
	if (fputs("{\"schema_version\":1,\"event\":\"ready\",\"adapter_id\":", stdout) == EOF ||
		write_json_str(d->adapter_id) < 0)
		return -1;
	if (fputs(",\"model_id\":", stdout) == EOF || write_json_str(d->model_id) < 0) return -1;
	if (fputs(",\"model_revision\":", stdout) == EOF || write_json_str(d->model_revision) < 0) return -1;
	if (fprintf(stdout, ",\"stage_count\":%u,\"linear_weight_codec\":%u,"
		"\"expert_weight_codec\":%u,\"kv_cache_codec\":%u",
		d->stage_count, d->linear_weight_codec, d->expert_weight_codec, d->kv_cache_codec) < 0) return -2;
	if (arm && write_quant_arm(arm) < 0) return -3;
	return (fputs("}\n", stdout) == EOF || fflush(stdout)) ? -4 : 0;
}

static SparkStatus submit_batch(SparkModelBatchEngine *engine,
	const BatchFile *file, uint32_t first, uint32_t count)
{
	SparkModelBatchRequestHandle handle;
	uint32_t i;
	SparkStatus status = SPARK_STATUS_OK;
	for (i = first; status == 0 && i < first + count; i++)
		status = SparkModelBatchEngineSubmit(engine, &file->requests[i].request,
			&handle);
	SPARK_RETURN(status);
}

static int32_t poll_engine(
	const SparkModelResidentClientPollDescriptor *descs, uint32_t n, uint64_t dl_ns)
{
	struct pollfd fds[SPARK_MODEL_BATCH_ENGINE_MAX_POLL_DESCRIPTORS];
	int32_t tms = -1;
	for (uint32_t i = 0u; i < n; i++) {
		int16_t ev = (descs[i].events & SPARK_MODEL_RESIDENT_CLIENT_POLL_READ) ? POLLIN : 0;
		if (descs[i].events & SPARK_MODEL_RESIDENT_CLIENT_POLL_WRITE) ev |= POLLOUT;
		fds[i] = (struct pollfd){descs[i].fd, ev, 0};
	}
	if (dl_ns) {
		struct timespec now;
		if (clock_gettime(CLOCK_MONOTONIC, &now)) return -1;
		uint64_t ns = (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
		uint64_t rem = dl_ns > ns ? (dl_ns - ns + 999999u) / 1000000u : 0u;
		tms = rem > INT32_MAX ? INT32_MAX : (int32_t)rem;
	}
	return (poll(fds, n, tms) >= 0 || errno == EINTR) ? 0 : -1;
}

static SparkStatus step_sequential(SparkModelBatchEngine *engine,
	const BatchFile *file, const BatchOutput *output, uint32_t *submitted,
	uint32_t *closed)
{
	SparkStatus status = SPARK_STATUS_OK;
	if (file->sequential_submissions == 0)
		return SPARK_STATUS_OK;
	while (*submitted < file->request_count &&
		output->terminal_count == *submitted) {
		status = submit_batch(engine, file, *submitted, 1u);
		if (status != 0)
			SPARK_RETURN(status);
		(*submitted)++;
	}
	if (*submitted == file->request_count && *closed == 0) {
		status = SparkModelBatchEngineCloseAdmission(engine);
		*closed = 1u;
	}
	SPARK_RETURN(status);
}

static SparkStatus wait_batch_poll(SparkModelBatchEngine *engine)
{
	SparkModelResidentClientPollDescriptor descs[SPARK_MODEL_BATCH_ENGINE_MAX_POLL_DESCRIPTORS];
	uint32_t desc_count = 0u;
	SparkStatus st = SparkModelBatchEngineGetPollDescriptors(
		engine, descs, SPARK_MODEL_BATCH_ENGINE_MAX_POLL_DESCRIPTORS, &desc_count);
	if (st == 0 &&
		poll_engine(descs, desc_count, SparkModelBatchEngineNextProgressNs(engine)) < 0)
		return SPARK_STATUS_IO_ERROR;
	return st;
}

static SparkStatus run_batch(SparkModelBatchEngine *engine, BatchFile *file,
	BatchOutput *output, uint32_t *submitted_count, uint32_t admission_closed)
{
	SparkModelBatchEngineView view;
	uint32_t submitted = *submitted_count;
	SparkStatus status = SPARK_STATUS_OK;
	while (status == 0 &&
		output->terminal_count < file->request_count &&
		output->write_failed == 0) {
		status = step_sequential(engine, file, output, &submitted,
			&admission_closed);
		if (status != 0)
			break;
		flush_output(output);
		status = SparkModelBatchEngineProgress(engine,
			file->maximum_new_submissions_per_progress);
		flush_output(output);
		if (status != 0 ||
			output->terminal_count == file->request_count ||
			output->write_failed)
			break;
		if (file->sequential_submissions &&
			submitted < file->request_count &&
			output->terminal_count == submitted)
			continue;
		status = wait_batch_poll(engine);
	}
	if (status == 0)
		status = SparkModelBatchEngineGetView(engine, &view);
	if (status == 0 &&
		(view.live_request_count || view.inflight_submission_count))
		status = SPARK_STATUS_BUSY;
	SPARK_RETURN(status);
}

static int32_t parse_args(int32_t argc, char **argv, BatchArgs *args)
{
	*args = (BatchArgs){0};
	for (int32_t i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--deployment") && i + 1 < argc) args->deployment_path = argv[++i];
		else if (!strcmp(argv[i], "--runtime-root") && i + 1 < argc) args->runtime_root = argv[++i];
		else if (!strcmp(argv[i], "--batch") && i + 1 < argc) args->batch_path = argv[++i];
		else if (!strcmp(argv[i], "--quant-arm") && i + 1 < argc) args->quant_arm_path = argv[++i];
		else if (!strcmp(argv[i], "--profile-stages")) args->profile_stages = 1u;
		else return -1;
	}
	return (!args->deployment_path || !args->runtime_root || !args->batch_path) ? -2 : 0;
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
	static char idx_path[4200];
	snprintf(idx_path, sizeof(idx_path), "%s/prefix_index_batch.spi", args->runtime_root);
	SparkModelBatchEngineConfiguration *ec = &file->engine;
	ec->abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
	ec->descriptor_bytes = SPARK_MODEL_BATCH_ENGINE_CONFIGURATION_BYTES;
	ec->inflight_budget_ns = SPARK_MODEL_BATCH_ENGINE_DEFAULT_INFLIGHT_BUDGET_NS;
	ec->deployment = dep;
	ec->runtime_root = args->runtime_root;
	ec->prefix_index_path = idx_path;
	ec->event_function = write_event;
	ec->event_context = output;
	if (args->profile_stages) {
		ec->stage_completion_function = record_stage;
		ec->stage_completion_context = output;
	}
	return SparkModelBatchEngineConnect(ec, engine_out);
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
	initial_count = file->sequential_submissions ?
		0u : file->request_count;
	status = submit_batch(engine, file, 0u, initial_count);
	if (status == 0 && file->sequential_submissions == 0) {
		status = SparkModelBatchEngineCloseAdmission(engine);
		admission_closed = 1u;
	}
	if (status == 0) {
		int32_t fl = fcntl(STDOUT_FILENO, F_GETFL, 0);
		(void)fcntl(STDOUT_FILENO, F_SETFL, fl | O_NONBLOCK);
		status = run_batch(engine, file, output, &submitted_count,
			admission_closed);
		fl = fcntl(STDOUT_FILENO, F_GETFL, 0);
		(void)fcntl(STDOUT_FILENO, F_SETFL, fl & ~O_NONBLOCK);
	}
	flush_output(output);
	if (status == 0 &&
		(output->write_failed || output->pending_output_bytes))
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
		SparkModelBatchEngineGetView(engine, &view) == 0) {
		view_valid = 1u;
		if (status != 0)
			failed_stage = view.pipeline.failed_stage_index;
	}
	destroy_status = SparkModelBatchEngineDestroy(engine);
	if (status == 0 && destroy_status != 0)
		status = destroy_status;
	if (profile_stages && output->stage_completions != 0 &&
		write_stage_profile(output) < 0 && status == 0)
		status = SPARK_STATUS_IO_ERROR;
	if (status == 0 && output->error_count)
		status = SPARK_STATUS_INVALID_ARGUMENT;
	if (status != 0 &&
		failed_stage != SPARK_MODEL_PIPELINE_CLIENT_INVALID_STAGE_INDEX)
		fprintf(stderr, "sparkpipe_model_batch_failure status=%u stage=%u\n",
			status, failed_stage);
	if (view_valid) {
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
		&quant_arm, arm_err, (uint32_t)sizeof(arm_err)) != 0) {
		fprintf(stderr, "sparkpipe_model_batch: --quant-arm %s REFUSED: %s\n",
			args.quant_arm_path, arm_err);
		return 2;
	}
	output = (BatchOutput){0};
	file = (BatchFile){0};
	SparkModelResidentDeploymentReset(&dep);
	status = SparkModelResidentDeploymentLoad(args.deployment_path, &dep);
	if (status == 0)
		status = load_batch_file(args.batch_path, &file);
	if (status == 0)
		status = apply_env_flags(&file);
	if (status == 0 && args.profile_stages)
		status = init_stage_profile(&file, dep.node_count, &output);
	if (status == 0)
		status = connect_engine(&args, &dep, &file, &output, &engine);
	if (status == 0) {
		const SparkQuantArm *arm = args.quant_arm_path != 0 ? &quant_arm : 0;
		status = execute_batch(engine, &file, &output, arm);
	}
	status = finish_batch(engine, &file, &output, args.profile_stages, status);
	file_destroy(&file);
	SparkModelResidentDeploymentDestroy(&dep);
	free(output.stage_completions);
	free(output.pending_output);
	return status == 0 ? 0 : 1;
}
