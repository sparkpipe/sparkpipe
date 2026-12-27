#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>

#include "spark_filesystem.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_model_resident_deployment.h"
#include "sparkpipe/spark_sha256.h"

#define MRD_ROOT_REQUIRED_COUNT 7u
#define MRD_MAX_OBJ_MEMBERS 16u
#define MRD_RUNTIME_REQUIRED_COUNT 7u
#define MRD_NODE_REQUIRED_COUNT 10u

typedef struct MrdArena {
	char *base;
	size_t cap;
	size_t used;
} MrdArena;

typedef struct MrdCtx {
	const SparkJsonDocument *doc;
	MrdArena arena;
} MrdCtx;

typedef struct MrdU32Field {
	const char *name;
	uint32_t *target;
} MrdU32Field;

typedef struct MrdStrField {
	const char *name;
	char **target;
	uint8_t kind;
} MrdStrField;

static const char *const MrdRootMembers[] = {
	"schema_version", "coordinator_rank_index", "adapter", "driver", "transport",
	"runtime_limits", "nodes", "tokenizer", "weightd", "eos_token_ids",
	"chat_template", "draft_server", "request_inflight_budget_ms"
};

static const char *const MrdTokenizerMembers[] = {
	"path", "vocabulary_size", "sha256"
};

static const char *const MrdChatMembers[] = {
	"prefix", "thinking_prefix", "system", "system_thinking", "user", "observation",
	"assistant", "assistant_thinking", "turn_suffix", "generation",
	"generation_thinking", "stop_markers", "assistant_suffix", "control_markers",
	"plain_prefix", "system_suffix", "system_suffix_thinking", "user_suffix",
	"system_turn_suffix", "observation_suffix"
};

static const char *const MrdAdapterMembers[] = {
	"shared_object_path"
};

static const char *const MrdDriverMembers[] = {
	"shared_object_path", "program_name"
};

static const char *const MrdTransportMembers[] = {
	"shared_object_path", "mode", "control_port_base"
};

static const char *const MrdRuntimeMembers[] = {
	"max_inflight_submissions", "max_active_sequences", "max_input_rows",
	"resident_sequence_capacity", "kv_logical_page_capacity",
	"kv_physical_page_capacity", "output_vocabulary", "max_sequence_positions",
	"max_shared_input_rows", "streamed_prefill_min_tokens"
};

static const char *const MrdNodeMembers[] = {
	"rank_index", "stage_index", "runtime_root", "node_target", "transport_host",
	"adapter_configuration_path", "kv_backing_directory",
	"kv_backing_maximum_bytes", "control_endpoint", "kv_partition",
	"kv_snapshot_directory"
};

static const char *const MrdUnixMembers[] = {
	"kind", "path"
};

static const char *const MrdTcpMembers[] = {
	"kind", "host", "port"
};

static SparkStatus mrd_arena_open(MrdArena *arena, size_t min_bytes)
{
	size_t aligned;
	void *mapped;
	aligned = (min_bytes + 4095u) & ~(size_t)4095u;
	if (aligned == 0u) {
		aligned = 4096u;
	}
	mapped = mmap(0, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (mapped == MAP_FAILED) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	arena->base = (char *)mapped;
	arena->cap = aligned;
	arena->used = 0u;
	return SPARK_STATUS_OK;
}

static uint32_t mrd_hex_nibble(char ch)
{
	if (ch >= '0' && ch <= '9') {
		return (uint32_t)(ch - '0');
	}
	if (ch >= 'a' && ch <= 'f') {
		return (uint32_t)(ch - 'a') + 10u;
	}
	if (ch >= 'A' && ch <= 'F') {
		return (uint32_t)(ch - 'A') + 10u;
	}
	return 0x100u;
}

static bool mrd_hex_quad(const char *src, uint32_t *out_code)
{
	uint32_t acc = 0u;
	for (uint32_t idx = 0u; idx < 4u; idx++) {
		uint32_t nib = mrd_hex_nibble(src[idx]);
		if (nib > 0xfu) {
			return false;
		}
		acc = (acc << 4u) | nib;
	}
	*out_code = acc;
	return true;
}

static size_t mrd_write_utf8(char *dst, size_t off, uint32_t cp)
{
	if (cp <= 0x7fu) {
		dst[off++] = (char)cp;
	} else if (cp <= 0x7ffu) {
		dst[off++] = (char)(0xc0u | (cp >> 6u));
		dst[off++] = (char)(0x80u | (cp & 0x3fu));
	} else if (cp <= 0xffffu) {
		dst[off++] = (char)(0xe0u | (cp >> 12u));
		dst[off++] = (char)(0x80u | ((cp >> 6u) & 0x3fu));
		dst[off++] = (char)(0x80u | (cp & 0x3fu));
	} else {
		dst[off++] = (char)(0xf0u | (cp >> 18u));
		dst[off++] = (char)(0x80u | ((cp >> 12u) & 0x3fu));
		dst[off++] = (char)(0x80u | ((cp >> 6u) & 0x3fu));
		dst[off++] = (char)(0x80u | (cp & 0x3fu));
	}
	return off;
}

static SparkStatus mrd_decode_unicode(
	const char *src,
	size_t src_len,
	size_t *pos,
	uint32_t *cp_out)
{
	uint32_t cp = 0u;
	if (*pos + 4u > src_len || !mrd_hex_quad(src + *pos, &cp)) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	*pos += 4u;
	if (cp >= 0xdc00u && cp <= 0xdfffu) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	if (cp >= 0xd800u && cp <= 0xdbffu) {
		uint32_t low = 0u;
		if (*pos + 6u > src_len || src[*pos] != '\\' || src[*pos + 1u] != 'u') {
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
		if (!mrd_hex_quad(src + *pos + 2u, &low)) {
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
		if (low < 0xdc00u || low > 0xdfffu) {
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
		*pos += 6u;
		cp = 0x10000u + (((cp - 0xd800u) << 10u) | (low - 0xdc00u));
	}
	*cp_out = cp;
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_step_escape(
	const char *src,
	size_t src_len,
	size_t *pos,
	char *dst,
	size_t *out_len)
{
	char esc;
	if (*pos >= src_len) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	esc = src[(*pos)++];
	if (esc == '"' || esc == '\\' || esc == '/') {
		dst[(*out_len)++] = esc;
		return SPARK_STATUS_OK;
	}
	if (esc == 'b') {
		dst[(*out_len)++] = '\b';
		return SPARK_STATUS_OK;
	}
	if (esc == 'f') {
		dst[(*out_len)++] = '\f';
		return SPARK_STATUS_OK;
	}
	if (esc == 'n') {
		dst[(*out_len)++] = '\n';
		return SPARK_STATUS_OK;
	}
	if (esc == 'r') {
		dst[(*out_len)++] = '\r';
		return SPARK_STATUS_OK;
	}
	if (esc == 't') {
		dst[(*out_len)++] = '\t';
		return SPARK_STATUS_OK;
	}
	if (esc == 'u') {
		uint32_t cp = 0u;
		SparkStatus st = mrd_decode_unicode(src, src_len, pos, &cp);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
		*out_len = mrd_write_utf8(dst, *out_len, cp);
		return SPARK_STATUS_OK;
	}
	SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
}

static SparkStatus mrd_unescape_into(
	const SparkJsonDocument *doc,
	int32_t tok_idx,
	char *dst,
	size_t dst_cap,
	size_t *len_out)
{
	const SparkJsonToken *tok;
	const char *src;
	size_t src_len;
	size_t pos = 0u;
	size_t out_len = 0u;
	if (!SparkJsonTokenIsType(doc, tok_idx, SPARK_JSON_TOKEN_STRING)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	tok = &doc->tokens[tok_idx];
	src = doc->text + tok->start;
	src_len = (size_t)(tok->end - tok->start);
	if (src_len + 1u > dst_cap) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	while (pos < src_len) {
		char ch = src[pos++];
		if (ch != '\\') {
			dst[out_len++] = ch;
		} else {
			SparkStatus st = mrd_step_escape(src, src_len, &pos, dst, &out_len);
			if (st != SPARK_STATUS_OK) {
				return st;
			}
		}
	}
	dst[out_len] = '\0';
	if (strlen(dst) != out_len) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	*len_out = out_len;
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_alloc_token_str(MrdCtx *ctx, int32_t tok_idx, char **value_out)
{
	char *dst;
	size_t rem;
	size_t len = 0u;
	SparkStatus st;
	if (value_out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*value_out = 0;
	if (!SparkJsonTokenIsType(ctx->doc, tok_idx, SPARK_JSON_TOKEN_STRING)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	rem = ctx->arena.cap - ctx->arena.used;
	dst = ctx->arena.base + ctx->arena.used;
	st = mrd_unescape_into(ctx->doc, tok_idx, dst, rem, &len);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	ctx->arena.used += len + 1u;
	*value_out = dst;
	return SPARK_STATUS_OK;
}

static int32_t mrd_find_key(const SparkJsonDocument *doc, int32_t obj, const char *name)
{
	return SparkJsonFindObjectMember(doc, obj, name);
}

static SparkStatus mrd_get_obj(
	const SparkJsonDocument *doc,
	int32_t parent,
	const char *name,
	int32_t *obj_out)
{
	*obj_out = mrd_find_key(doc, parent, name);
	if (*obj_out >= 0 && SparkJsonTokenIsType(doc, *obj_out, SPARK_JSON_TOKEN_OBJECT)) {
		return SPARK_STATUS_OK;
	}
	SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static SparkStatus mrd_copy_member_str(
	MrdCtx *ctx,
	int32_t obj,
	const char *name,
	char **value_out)
{
	int32_t tok = mrd_find_key(ctx->doc, obj, name);
	if (tok < 0 || !SparkJsonTokenIsType(ctx->doc, tok, SPARK_JSON_TOKEN_STRING)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return mrd_alloc_token_str(ctx, tok, value_out);
}

static SparkStatus mrd_copy_nullable(
	MrdCtx *ctx,
	int32_t obj,
	const char *name,
	char **value_out)
{
	const SparkJsonToken *tok_ptr;
	int32_t tok;
	if (value_out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*value_out = 0;
	tok = mrd_find_key(ctx->doc, obj, name);
	if (tok < 0) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (SparkJsonTokenIsType(ctx->doc, tok, SPARK_JSON_TOKEN_STRING)) {
		return mrd_alloc_token_str(ctx, tok, value_out);
	}
	if (!SparkJsonTokenIsType(ctx->doc, tok, SPARK_JSON_TOKEN_PRIMITIVE)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	tok_ptr = &ctx->doc->tokens[tok];
	if (tok_ptr->end - tok_ptr->start == 4 &&
		memcmp(ctx->doc->text + tok_ptr->start, "null", sizeof("null") - 1u) == 0) {
		return SPARK_STATUS_OK;
	}
	SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static SparkStatus mrd_read_u32(
	const SparkJsonDocument *doc,
	int32_t obj,
	const char *name,
	uint32_t *value_out)
{
	int32_t tok = mrd_find_key(doc, obj, name);
	if (tok < 0) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SparkJsonGetUInt32(doc, tok, value_out);
}

static SparkStatus mrd_fetch_wide_uint(
	const SparkJsonDocument *doc,
	int32_t obj,
	const char *name,
	uint64_t *value_out)
{
	int32_t tok = mrd_find_key(doc, obj, name);
	if (tok < 0) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SparkJsonGetUInt64(doc, tok, value_out);
}

static SparkStatus mrd_read_u32_table(
	const SparkJsonDocument *doc,
	int32_t obj,
	const MrdU32Field *fields,
	size_t count)
{
	for (size_t idx = 0u; idx < count; idx++) {
		SparkStatus st = mrd_read_u32(doc, obj, fields[idx].name, fields[idx].target);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_read_str_table(
	MrdCtx *ctx,
	int32_t obj,
	const MrdStrField *fields,
	size_t count)
{
	for (size_t idx = 0u; idx < count; idx++) {
		SparkStatus st = SPARK_STATUS_OK;
		if (fields[idx].kind == 2u) {
			st = mrd_copy_nullable(ctx, obj, fields[idx].name, fields[idx].target);
		} else if (fields[idx].kind == 3u) {
			if (mrd_find_key(ctx->doc, obj, fields[idx].name) >= 0) {
				st = mrd_copy_member_str(ctx, obj, fields[idx].name, fields[idx].target);
			}
		} else {
			st = mrd_copy_member_str(ctx, obj, fields[idx].name, fields[idx].target);
		}
		if (st != SPARK_STATUS_OK) {
			return st;
		}
	}
	return SPARK_STATUS_OK;
}

static int32_t mrd_next_child(const SparkJsonDocument *doc, int32_t parent, int32_t prev)
{
	int32_t cur = prev + 1;
	while (cur >= 0 && (uint32_t)cur < doc->token_count) {
		if (doc->tokens[cur].parent == parent) {
			return cur;
		}
		cur++;
	}
	return -1;
}

static bool mrd_key_equals(const SparkJsonDocument *doc, int32_t tok_idx, const char *want)
{
	char buf[128];
	size_t len = 0u;
	if (mrd_unescape_into(doc, tok_idx, buf, sizeof(buf), &len) != SPARK_STATUS_OK) {
		return false;
	}
	return strcmp(buf, want) == 0;
}

static SparkStatus mrd_match_key(
	const SparkJsonDocument *doc,
	int32_t key_tok,
	const char *const *names,
	uint32_t count,
	uint32_t *idx_out)
{
	uint32_t hits = 0u;
	if (!SparkJsonTokenIsType(doc, key_tok, SPARK_JSON_TOKEN_STRING)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	for (uint32_t idx = 0u; idx < count; idx++) {
		if (mrd_key_equals(doc, key_tok, names[idx])) {
			hits++;
			*idx_out = idx;
		}
	}
	if (hits != 1u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_mark_seen_slot(
	uint8_t *seen,
	uint32_t idx,
	uint32_t req_count,
	uint32_t *req_seen)
{
	if (seen[idx] != 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	seen[idx] = 1u;
	if (idx < req_count) {
		(*req_seen)++;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_check_keys(
	const SparkJsonDocument *doc,
	int32_t obj,
	const char *const *names,
	uint32_t count,
	uint32_t req_count)
{
	uint8_t seen[MRD_MAX_OBJ_MEMBERS];
	uint32_t child_no = 0u;
	uint32_t req_seen = 0u;
	int32_t key_tok;
	if (!SparkJsonTokenIsType(doc, obj, SPARK_JSON_TOKEN_OBJECT)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (count > MRD_MAX_OBJ_MEMBERS || req_count > count) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	memset(seen, 0, sizeof(seen));
	for (key_tok = mrd_next_child(doc, obj, obj); key_tok >= 0; key_tok = mrd_next_child(doc, obj, key_tok)) {
		if ((child_no++ & 1u) == 0u) {
			uint32_t idx = 0u;
			SparkStatus st = mrd_match_key(doc, key_tok, names, count, &idx);
			if (st == SPARK_STATUS_OK) {
				st = mrd_mark_seen_slot(seen, idx, req_count, &req_seen);
			}
			if (st != SPARK_STATUS_OK) {
				SPARK_RETURN(st);
			}
		}
	}
	if (req_seen != req_count) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_parse_endpoint(
	MrdCtx *ctx,
	int32_t obj,
	SparkModelResidentEndpoint *ep)
{
	char kind_buf[16];
	char *val = 0;
	size_t kind_len = 0u;
	int32_t kind_tok;
	SparkStatus st;
	memset(ep, 0, sizeof(*ep));
	ep->abi_version = SPARK_MODEL_RESIDENT_ENDPOINT_ABI_VERSION;
	ep->descriptor_bytes = SPARK_MODEL_RESIDENT_ENDPOINT_BYTES;
	kind_tok = mrd_find_key(ctx->doc, obj, "kind");
	if (kind_tok < 0) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	st = mrd_unescape_into(ctx->doc, kind_tok, kind_buf, sizeof(kind_buf), &kind_len);
	if (st != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (strcmp(kind_buf, "unix") == 0) {
		ep->kind = SPARK_MODEL_RESIDENT_ENDPOINT_KIND_UNIX;
		st = SparkJsonValidateObjectMembersExact(ctx->doc, obj, MrdUnixMembers, 2u);
		if (st == SPARK_STATUS_OK) {
			st = mrd_copy_member_str(ctx, obj, "path", &val);
		}
		ep->unix_socket_path = val;
	} else if (strcmp(kind_buf, "tcp") == 0) {
		ep->kind = SPARK_MODEL_RESIDENT_ENDPOINT_KIND_TCP;
		st = SparkJsonValidateObjectMembersExact(ctx->doc, obj, MrdTcpMembers, 3u);
		if (st == SPARK_STATUS_OK) {
			st = mrd_copy_member_str(ctx, obj, "host", &val);
		}
		ep->tcp_host = val;
		if (st == SPARK_STATUS_OK) {
			st = mrd_read_u32(ctx->doc, obj, "port", &ep->tcp_port);
		}
	} else {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	return SparkModelResidentEndpointValidate(ep);
}

static SparkStatus mrd_parse_rank_item(
	MrdCtx *ctx,
	int32_t obj,
	SparkModelResidentDeploymentNode *node)
{
	int32_t ep_tok;
	SparkStatus st;
	const MrdU32Field u32_tbl[] = {
		{"rank_index", &node->rank_index},
		{"stage_index", &node->stage_index}
	};
	const MrdStrField str_tbl[] = {
		{"runtime_root", &node->runtime_root, 0u},
		{"node_target", &node->node_target, 0u},
		{"transport_host", &node->transport_host, 0u},
		{"adapter_configuration_path", &node->adapter_configuration_path, 0u},
		{"kv_backing_directory", &node->kv_backing_directory, 0u},
		{"kv_partition", &node->kv_partition, 0u}
	};
	if (!SparkJsonTokenIsType(ctx->doc, obj, SPARK_JSON_TOKEN_OBJECT)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	st = mrd_check_keys(ctx->doc, obj, MrdNodeMembers, 11u, MRD_NODE_REQUIRED_COUNT);
	if (st == SPARK_STATUS_OK) {
		st = mrd_read_u32_table(ctx->doc, obj, u32_tbl, 2u);
	}
	if (st == SPARK_STATUS_OK) {
		st = mrd_read_str_table(ctx, obj, str_tbl, 6u);
	}
	if (st == SPARK_STATUS_OK) {
		st = mrd_fetch_wide_uint(ctx->doc, obj, "kv_backing_maximum_bytes", &node->kv_backing_maximum_bytes);
	}
	node->kv_snapshot_directory = 0;
	if (st == SPARK_STATUS_OK && mrd_find_key(ctx->doc, obj, "kv_snapshot_directory") >= 0) {
		st = mrd_copy_nullable(ctx, obj, "kv_snapshot_directory", &node->kv_snapshot_directory);
	}
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	ep_tok = mrd_find_key(ctx->doc, obj, "control_endpoint");
	if (!SparkJsonTokenIsType(ctx->doc, ep_tok, SPARK_JSON_TOKEN_OBJECT)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return mrd_parse_endpoint(ctx, ep_tok, &node->control_endpoint);
}
