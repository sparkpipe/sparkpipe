#include "sparkpipe/spark_quant_arm.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_json.h"

typedef struct SparkQuantArmWriter {
	char *buffer;
	uint32_t capacity;
	uint32_t length;
	uint32_t overflow;
} SparkQuantArmWriter;

typedef struct QuantArmParser {
	const SparkJsonDocument *document;
	char *error_buffer;
	uint32_t error_bytes;
} QuantArmParser;

typedef struct QuantArmListSpec {
	const char *name;
	const char *const *values;
	uint32_t count;
} QuantArmListSpec;

static const char *const arm_root_members[] = {
	"format", "arm_id", "model", "revision", "topology",
	"spine", "expert", "kv", "drafter", "pack_sha256", "artifacts"
};
static const char *const arm_topology_members[] = { "tp", "pp", "kv_shard" };
static const char *const arm_spine_members[] = { "frame", "source", "spine_digest" };
static const char *const arm_expert_members[] = {
	"codec", "label", "producer", "source", "recipe_sha256"
};
static const char *const arm_kv_members[] = { "latent", "index", "state", "group", "mode" };
static const char *const arm_drafter_members[] = {
	"kind", "label", "codec", "head", "sidecar_sha256"
};
static const char *const arm_artifact_members[] = {
	"module_archive_sha256", "driver_sha256", "adapter_sha256"
};
static const char *const arm_expert_codecs[] = {
	"bf16", "fp8", "nvfp4", "mxfp4", "int8", "int7", "int6"
};
static const char *const arm_producers[] = { "publisher", "community", "experiment" };
static const char *const arm_kv_latent_codecs[] = { "bf16", "fp8", "mxfp4" };
static const char *const arm_kv_index_codecs[] = { "bf16", "fp8" };
static const char *const arm_kv_state_codecs[] = { "fp32", "bf16" };
static const char *const arm_kv_modes[] = { "sim", "store" };
static const char *const arm_drafter_kinds[] = {
	"none", "lookup", "mtp", "dflash", "oracle", "adversary", "random"
};
static const char *const arm_drafter_heads[] = { "bf16", "fp8" };

#define SPARK_QUANT_ARM_COUNT(values) ((uint32_t)(sizeof(values) / sizeof((values)[0])))

static char *arm_alloc_text(size_t bytes)
{
	return (char *)malloc(bytes);
}

static void arm_free_text(char *text)
{
	free(text);
}

static SparkStatus arm_refuse(
	const QuantArmParser *parser, SparkStatus status, const char *format, ...)
{
	va_list arguments;
	if ( parser->error_buffer != 0 && parser->error_bytes != 0u ) {
		va_start(arguments, format);
		(void)vsnprintf(parser->error_buffer, parser->error_bytes, format, arguments);
		va_end(arguments);
	}
	SPARK_FAIL(status);
}

static int32_t arm_text_is_plain(const char *text)
{
	for ( const uint8_t *cursor = (const uint8_t *)text; *cursor != 0u; cursor++ ) {
		if ( *cursor < 0x20u || *cursor > 0x7eu ) {
			return 0;
		}
		if ( *cursor == '"' || *cursor == '\\' ) {
			return 0;
		}
	}
	return 1;
}

static int32_t arm_text_is_label(const char *text, uint32_t allow_dash)
{
	if ( text[0] == '\0' ) {
		return 0;
	}
	for ( const char *cursor = text; *cursor != '\0'; cursor++ ) {
		const int32_t is_lower = (*cursor >= 'a' && *cursor <= 'z');
		const int32_t is_digit = (*cursor >= '0' && *cursor <= '9');
		if ( is_lower || is_digit ) {
			continue;
		}
		if ( allow_dash != 0u && (*cursor == '-' || *cursor == '_') ) {
			continue;
		}
		return 0;
	}
	return 1;
}

static int32_t arm_text_is_hex(const char *text)
{
	for ( uint32_t index = 0u; index < 64u; index++ ) {
		const int32_t is_digit = (text[index] >= '0' && text[index] <= '9');
		const int32_t is_hex = (text[index] >= 'a' && text[index] <= 'f');
		if ( !is_digit && !is_hex ) {
			return 0;
		}
	}
	return text[64] == '\0';
}

static int32_t arm_text_is_source(const char *text)
{
	const char *at = strchr(text, '@');
	if ( at == 0 || at == text || at[1] == '\0' ) {
		return 0;
	}
	return strchr(at + 1, '@') == 0;
}

static int32_t arm_token_in(const char *text, const char *const *values, uint32_t count)
{
	for ( uint32_t index = 0u; index < count; index++ ) {
		if ( strcmp(text, values[index]) == 0 ) {
			return 1;
		}
	}
	return 0;
}

static SparkStatus arm_parse_object(
	const QuantArmParser *parser, int32_t parent, QuantArmListSpec spec, int32_t *object)
{
	*object = parent < 0 ? SparkJsonGetRootToken(parser->document) :
		SparkJsonFindObjectMember(parser->document, parent, spec.name);
	if ( *object < 0 || !SparkJsonTokenIsType(parser->document, *object, SPARK_JSON_TOKEN_OBJECT) ) {
		return arm_refuse(parser, SPARK_STATUS_SCHEMA_ERROR, "arm: %s must be an object", spec.name);
	}
	if ( SparkJsonValidateObjectMembersExact(parser->document, *object, spec.values, spec.count) !=
		SPARK_STATUS_OK ) {
		return arm_refuse(
			parser,
			SPARK_STATUS_SCHEMA_ERROR,
			"arm: %s members are not exactly the %s set",
			spec.name,
			SPARK_QUANT_ARM_FORMAT);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus arm_copy_token_text(
	const QuantArmParser *parser, int32_t token, const char *name, char *output, uint32_t output_bytes)
{
	char *text = 0;
	if ( token < 0 || !SparkJsonTokenIsType(parser->document, token, SPARK_JSON_TOKEN_STRING) ) {
		return arm_refuse(parser, SPARK_STATUS_SCHEMA_ERROR, "arm: %s must be a string", name);
	}
	if ( SparkJsonCopyString(parser->document, token, &text) != SPARK_STATUS_OK ) {
		return arm_refuse(parser, SPARK_STATUS_PARSE_ERROR, "arm: %s is not a valid string", name);
	}
	const size_t length = strlen(text);
	if ( length == 0u || length >= output_bytes || arm_text_is_plain(text) == 0 ) {
		arm_free_text(text);
		return arm_refuse(
			parser,
			SPARK_STATUS_SCHEMA_ERROR,
			"arm: %s must be 1-%u printable ASCII characters without quote or backslash",
			name,
			output_bytes - 1u);
	}
	memcpy(output, text, length + 1u);
	arm_free_text(text);
	return SPARK_STATUS_OK;
}

static SparkStatus arm_parse_string(
	const QuantArmParser *parser, int32_t object, const char *name, char *output, uint32_t output_bytes)
{
	const int32_t token = SparkJsonFindObjectMember(parser->document, object, name);
	return arm_copy_token_text(parser, token, name, output, output_bytes);
}

static SparkStatus arm_parse_enum(
	const QuantArmParser *parser, int32_t object, QuantArmListSpec spec, char *output)
{
	const SparkStatus status =
		arm_parse_string(parser, object, spec.name, output, SPARK_QUANT_ARM_TOKEN_BYTES);
	if ( status != SPARK_STATUS_OK ) {
		return status;
	}
	if ( arm_token_in(output, spec.values, spec.count) == 0 ) {
		return arm_refuse(
			parser, SPARK_STATUS_SCHEMA_ERROR, "arm: %s value %s is not a known token", spec.name, output);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus arm_parse_hex(
	const QuantArmParser *parser, int32_t token, const char *name, char *output)
{
	const SparkStatus status = arm_copy_token_text(parser, token, name, output, SPARK_SHA256_HEX_BYTES);
	if ( status != SPARK_STATUS_OK ) {
		return status;
	}
	if ( arm_text_is_hex(output) == 0 ) {
		return arm_refuse(
			parser, SPARK_STATUS_SCHEMA_ERROR, "arm: %s must be 64 lowercase hex digits", name);
	}
	return SPARK_STATUS_OK;
}

static int32_t arm_raw_is_canonical_uint(const char *raw, uint32_t raw_bytes)
{
	for ( uint32_t index = 0u; index < raw_bytes; index++ ) {
		if ( raw[index] < '0' || raw[index] > '9' ) {
			return 0;
		}
		if ( index == 0u && raw[index] == '0' && raw_bytes > 1u ) {
			return 0;
		}
	}
	return 1;
}

static SparkStatus arm_parse_unsigned(
	const QuantArmParser *parser, int32_t object, const char *name, uint32_t *value)
{
	const int32_t token = SparkJsonFindObjectMember(parser->document, object, name);
	char *raw = 0;
	uint32_t raw_bytes = 0u;
	if ( token < 0 || !SparkJsonTokenIsType(parser->document, token, SPARK_JSON_TOKEN_PRIMITIVE) ||
		SparkJsonCopyRawValue(parser->document, token, &raw, &raw_bytes) != SPARK_STATUS_OK ) {
		return arm_refuse(parser, SPARK_STATUS_SCHEMA_ERROR, "arm: %s must be an unsigned integer", name);
	}
	const int32_t valid = arm_raw_is_canonical_uint(raw, raw_bytes);
	arm_free_text(raw);
	if ( valid == 0 ) {
		return arm_refuse(
			parser, SPARK_STATUS_SCHEMA_ERROR, "arm: %s must be a canonical unsigned integer", name);
	}
	if ( raw_bytes == 0u || raw_bytes > 9u || SparkJsonGetUInt32(parser->document, token, value) != SPARK_STATUS_OK ) {
		return arm_refuse(parser, SPARK_STATUS_SCHEMA_ERROR, "arm: %s is out of range", name);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus arm_parse_hex_array(
	const QuantArmParser *parser,
	int32_t object,
	const char *name,
	uint32_t expected_count,
	char output[][SPARK_SHA256_HEX_BYTES])
{
	const int32_t array = SparkJsonFindObjectMember(parser->document, object, name);
	if ( array < 0 || !SparkJsonTokenIsType(parser->document, array, SPARK_JSON_TOKEN_ARRAY) ) {
		return arm_refuse(parser, SPARK_STATUS_SCHEMA_ERROR, "arm: %s must be an array", name);
	}
	const uint32_t actual = SparkJsonGetArrayElementCount(parser->document, array);
	if ( actual != expected_count ) {
		return arm_refuse(
			parser,
			SPARK_STATUS_SCHEMA_ERROR,
			"arm: %s has %u entries, expected %u",
			name,
			actual,
			expected_count);
	}
	for ( uint32_t index = 0u; index < expected_count; index++ ) {
		const int32_t elem = SparkJsonGetArrayElement(parser->document, array, index);
		const SparkStatus status = arm_parse_hex(parser, elem, name, output[index]);
		if ( status != SPARK_STATUS_OK ) {
			return status;
		}
	}
	return SPARK_STATUS_OK;
}

static int32_t arm_token_is_null(const SparkJsonDocument *document, int32_t token)
{
	char *raw = 0;
	uint32_t raw_bytes = 0u;
	if ( token < 0 || !SparkJsonTokenIsType(document, token, SPARK_JSON_TOKEN_PRIMITIVE) ||
		SparkJsonCopyRawValue(document, token, &raw, &raw_bytes) != SPARK_STATUS_OK ) {
		return 0;
	}
	const int32_t result = strcmp(raw, "null") == 0 ? 1 : 0;
	arm_free_text(raw);
	return result;
}

static void arm_writer_append(SparkQuantArmWriter *writer, const char *format, ...)
{
	va_list arguments;
	if ( writer->overflow != 0u ) {
		return;
	}
	const uint32_t room = writer->capacity - writer->length;
	va_start(arguments, format);
	const int32_t written = vsnprintf(writer->buffer + writer->length, room, format, arguments);
	va_end(arguments);
	if ( written < 0 || (uint32_t)written >= room ) {
		writer->overflow = 1u;
		return;
	}
	writer->length += (uint32_t)written;
}

static void arm_writer_append_hex_array(
	SparkQuantArmWriter *writer, const char values[][SPARK_SHA256_HEX_BYTES], uint32_t count)
{
	arm_writer_append(writer, "[");
	for ( uint32_t index = 0u; index < count; index++ ) {
		arm_writer_append(writer, "%s\"%s\"", index == 0u ? "" : ",", values[index]);
	}
	arm_writer_append(writer, "]");
}

static void arm_format_kv_token(
	const SparkQuantArm *arm, const char *codec, char *output, uint32_t output_bytes)
{
	if ( strcmp(codec, "bf16") == 0 ) {
		(void)snprintf(output, output_bytes, "%s", codec);
	} else {
		(void)snprintf(output, output_bytes, "%sg%u", codec, arm->kv_group);
	}
}

SparkStatus SparkQuantArmExpectedId(const SparkQuantArm *arm, char *buffer, uint32_t buffer_bytes)
{
	char latent[SPARK_QUANT_ARM_TOKEN_BYTES + 16u];
	char index[SPARK_QUANT_ARM_TOKEN_BYTES + 16u];
	if ( arm == 0 || buffer == 0 || buffer_bytes == 0u ) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	arm_format_kv_token(arm, arm->kv_latent, latent, (uint32_t)sizeof(latent));
	arm_format_kv_token(arm, arm->kv_index, index, (uint32_t)sizeof(index));
	const int32_t written = snprintf(
		buffer,
		buffer_bytes,
		"%s.%s.e-%s.k-%s/%s/%s.d-%s",
		arm->model,
		arm->spine_frame,
		arm->expert_label,
		latent,
		index,
		arm->kv_state,
		arm->drafter_label);
	if ( written < 0 || (uint32_t)written >= buffer_bytes ) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

static void arm_append_canonical_head(SparkQuantArmWriter *writer, const SparkQuantArm *arm)
{
	arm_writer_append(
		writer,
		"{\"arm_id\":\"%s\",\"artifacts\":{\"adapter_sha256\":\"%s\","
		"\"driver_sha256\":\"%s\",\"module_archive_sha256\":\"%s\"}",
		arm->arm_id,
		arm->adapter_sha256,
		arm->driver_sha256,
		arm->module_archive_sha256);
	arm_writer_append(
		writer,
		",\"drafter\":{\"codec\":\"%s\",\"head\":\"%s\",\"kind\":\"%s\","
		"\"label\":\"%s\",\"sidecar_sha256\":",
		arm->drafter_codec,
		arm->drafter_head,
		arm->drafter_kind,
		arm->drafter_label);
	arm_writer_append_hex_array(
		writer,
		(const char (*)[SPARK_SHA256_HEX_BYTES])arm->drafter_sidecar_sha256,
		arm->drafter_sidecar_count);
	arm_writer_append(
		writer,
		"},\"expert\":{\"codec\":\"%s\",\"label\":\"%s\",\"producer\":\"%s\",\"recipe_sha256\":",
		arm->expert_codec,
		arm->expert_label,
		arm->expert_producer);
	if ( arm->expert_recipe_present != 0u ) {
		arm_writer_append(writer, "\"%s\"", arm->expert_recipe_sha256);
	} else {
		arm_writer_append(writer, "null");
	}
}

static void arm_append_canonical_tail(SparkQuantArmWriter *writer, const SparkQuantArm *arm)
{
	arm_writer_append(
		writer, ",\"source\":\"%s\"},\"format\":\"%s\"", arm->expert_source, SPARK_QUANT_ARM_FORMAT);
	arm_writer_append(
		writer,
		",\"kv\":{\"group\":%u,\"index\":\"%s\",\"latent\":\"%s\",\"mode\":\"%s\",\"state\":\"%s\"}",
		arm->kv_group,
		arm->kv_index,
		arm->kv_latent,
		arm->kv_mode,
		arm->kv_state);
	arm_writer_append(writer, ",\"model\":\"%s\",\"pack_sha256\":", arm->model);
	arm_writer_append_hex_array(
		writer, (const char (*)[SPARK_SHA256_HEX_BYTES])arm->pack_sha256, arm->rank_count);
	arm_writer_append(
		writer,
		",\"revision\":\"%s\",\"spine\":{\"frame\":\"%s\",\"source\":\"%s\",\"spine_digest\":",
		arm->revision,
		arm->spine_frame,
		arm->spine_source);
	arm_writer_append_hex_array(
		writer, (const char (*)[SPARK_SHA256_HEX_BYTES])arm->spine_digest, arm->rank_count);
	arm_writer_append(
		writer,
		"},\"topology\":{\"kv_shard\":%u,\"pp\":%u,\"tp\":%u}}",
		arm->kv_shard,
		arm->pipeline_parallel,
		arm->tensor_parallel);
}

SparkStatus SparkQuantArmCanonicalize(
	const SparkQuantArm *arm, char *buffer, uint32_t buffer_bytes, uint32_t *written_bytes)
{
	SparkQuantArmWriter writer = { buffer, buffer_bytes, 0u, 0u };
	if ( arm == 0 || buffer == 0 || buffer_bytes == 0u ) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	buffer[0] = '\0';
	arm_append_canonical_head(&writer, arm);
	arm_append_canonical_tail(&writer, arm);
	if ( writer.overflow != 0u ) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ( written_bytes != 0 ) {
		*written_bytes = writer.length;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus arm_validate_identity_axes(const QuantArmParser *parser, const SparkQuantArm *arm)
{
	if ( arm->kv_shard > 1u ) {
		return arm_refuse(parser, SPARK_STATUS_SCHEMA_ERROR, "arm: topology kv_shard must be 0 or 1");
	}
	if ( arm_text_is_label(arm->model, 1u) == 0 ) {
		return arm_refuse(
			parser,
			SPARK_STATUS_SCHEMA_ERROR,
			"arm: model must be lowercase letters, digits, dash or underscore");
	}
	if ( arm->spine_frame[0] != 'S' || arm->spine_frame[1] == '\0' ||
		strspn(arm->spine_frame + 1, "0123456789") != strlen(arm->spine_frame + 1) ) {
		return arm_refuse(
			parser, SPARK_STATUS_SCHEMA_ERROR, "arm: spine frame must be S followed by digits");
	}
	if ( arm_text_is_source(arm->spine_source) == 0 || arm_text_is_source(arm->expert_source) == 0 ) {
		return arm_refuse(
			parser, SPARK_STATUS_SCHEMA_ERROR, "arm: spine and expert sources must be repo@revision");
	}
	if ( arm_text_is_label(arm->expert_label, 0u) == 0 ||
		strncmp(arm->expert_label, arm->expert_codec, strlen(arm->expert_codec)) != 0 ) {
		return arm_refuse(
			parser,
			SPARK_STATUS_SCHEMA_ERROR,
			"arm: expert label %s must be lowercase alphanumeric and start with the codec %s",
			arm->expert_label,
			arm->expert_codec);
	}
	if ( strcmp(arm->expert_producer, "experiment") == 0 && arm->expert_recipe_present == 0u ) {
		return arm_refuse(
			parser,
			SPARK_STATUS_SCHEMA_ERROR,
			"arm: an experiment expert codec needs its recipe_sha256");
	}
	return SPARK_STATUS_OK;
}

static SparkStatus arm_validate_kv_axes(const QuantArmParser *parser, const SparkQuantArm *arm)
{
	const uint32_t bf16_kv =
		(strcmp(arm->kv_latent, "bf16") == 0 && strcmp(arm->kv_index, "bf16") == 0) ? 1u : 0u;
	if ( bf16_kv != 0u && arm->kv_group != 0u ) {
		return arm_refuse(
			parser, SPARK_STATUS_SCHEMA_ERROR, "arm: kv group must be 0 when latent and index are bf16");
	}
	const uint32_t valid_quant_group =
		(arm->kv_group == 32u || arm->kv_group == 64u || arm->kv_group == 128u) ? 1u : 0u;
	if ( bf16_kv == 0u && valid_quant_group == 0u ) {
		return arm_refuse(
			parser,
			SPARK_STATUS_SCHEMA_ERROR,
			"arm: kv group %u must be 32, 64 or 128 for a quantized latent or index",
			arm->kv_group);
	}
	if ( strcmp(arm->kv_latent, "mxfp4") == 0 && arm->kv_group != 32u ) {
		return arm_refuse(parser, SPARK_STATUS_SCHEMA_ERROR, "arm: an mxfp4 latent needs group 32");
	}
	if ( bf16_kv != 0u && strcmp(arm->kv_state, "fp32") == 0 && strcmp(arm->kv_mode, "store") != 0 ) {
		return arm_refuse(
			parser, SPARK_STATUS_SCHEMA_ERROR, "arm: the unquantized kv reference must use mode store");
	}
	return SPARK_STATUS_OK;
}

static SparkStatus arm_validate_drafter_axes(const QuantArmParser *parser, const SparkQuantArm *arm)
{
	const uint32_t weightless =
		(strcmp(arm->drafter_kind, "mtp") != 0 && strcmp(arm->drafter_kind, "dflash") != 0) ? 1u : 0u;
	const uint32_t empty_weights =
		(strcmp(arm->drafter_codec, "none") == 0 && strcmp(arm->drafter_head, "none") == 0 &&
		arm->drafter_sidecar_count == 0u) ? 1u : 0u;
	if ( weightless != 0u && empty_weights == 0u ) {
		return arm_refuse(
			parser,
			SPARK_STATUS_SCHEMA_ERROR,
			"arm: drafter %s carries no weights, so codec and head must be none and sidecar_sha256 empty",
			arm->drafter_kind);
	}
	const int32_t codec_ok =
		arm_token_in(arm->drafter_codec, arm_expert_codecs, SPARK_QUANT_ARM_COUNT(arm_expert_codecs));
	const int32_t head_ok =
		arm_token_in(arm->drafter_head, arm_drafter_heads, SPARK_QUANT_ARM_COUNT(arm_drafter_heads));
	if ( weightless == 0u && (codec_ok == 0 || head_ok == 0 || arm->drafter_sidecar_count != arm->rank_count) ) {
		return arm_refuse(
			parser,
			SPARK_STATUS_SCHEMA_ERROR,
			"arm: drafter %s needs a weight codec, a bf16 or fp8 head and one sidecar sha256 per rank",
			arm->drafter_kind);
	}
	if ( arm_text_is_label(arm->drafter_label, 0u) == 0 ||
		strncmp(arm->drafter_label, arm->drafter_kind, strlen(arm->drafter_kind)) != 0 ) {
		return arm_refuse(
			parser,
			SPARK_STATUS_SCHEMA_ERROR,
			"arm: drafter label %s must be lowercase alphanumeric and start with the kind %s",
			arm->drafter_label,
			arm->drafter_kind);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus arm_validate_axes(const QuantArmParser *parser, const SparkQuantArm *arm)
{
	SparkStatus status = arm_validate_identity_axes(parser, arm);
	if ( status == SPARK_STATUS_OK ) {
		status = arm_validate_kv_axes(parser, arm);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_validate_drafter_axes(parser, arm);
	}
	return status;
}

static SparkStatus arm_parse_drafter(const QuantArmParser *parser, int32_t root, SparkQuantArm *arm)
{
	int32_t object = -1;
	const QuantArmListSpec obj_spec = {
		"drafter", arm_drafter_members, SPARK_QUANT_ARM_COUNT(arm_drafter_members)
	};
	const QuantArmListSpec kind_spec = {
		"kind", arm_drafter_kinds, SPARK_QUANT_ARM_COUNT(arm_drafter_kinds)
	};
	SparkStatus status = arm_parse_object(parser, root, obj_spec, &object);
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_enum(parser, object, kind_spec, arm->drafter_kind);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_string(parser, object, "label", arm->drafter_label, SPARK_QUANT_ARM_TOKEN_BYTES);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_string(parser, object, "codec", arm->drafter_codec, SPARK_QUANT_ARM_TOKEN_BYTES);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_string(parser, object, "head", arm->drafter_head, SPARK_QUANT_ARM_TOKEN_BYTES);
	}
	if ( status != SPARK_STATUS_OK ) {
		return status;
	}
	const int32_t array = SparkJsonFindObjectMember(parser->document, object, "sidecar_sha256");
	if ( array < 0 || !SparkJsonTokenIsType(parser->document, array, SPARK_JSON_TOKEN_ARRAY) ) {
		return arm_refuse(parser, SPARK_STATUS_SCHEMA_ERROR, "arm: sidecar_sha256 must be an array");
	}
	const uint32_t count = SparkJsonGetArrayElementCount(parser->document, array);
	if ( count > SPARK_QUANT_ARM_MAX_RANKS ) {
		return arm_refuse(
			parser,
			SPARK_STATUS_SCHEMA_ERROR,
			"arm: sidecar_sha256 has more than %u entries",
			SPARK_QUANT_ARM_MAX_RANKS);
	}
	for ( uint32_t index = 0u; status == SPARK_STATUS_OK && index < count; index++ ) {
		const int32_t elem = SparkJsonGetArrayElement(parser->document, array, index);
		status = arm_parse_hex(parser, elem, "sidecar_sha256", arm->drafter_sidecar_sha256[index]);
	}
	arm->drafter_sidecar_count = count;
	return status;
}

static SparkStatus arm_parse_topology(const QuantArmParser *parser, int32_t root, SparkQuantArm *arm)
{
	int32_t object = -1;
	const QuantArmListSpec spec = {
		"topology", arm_topology_members, SPARK_QUANT_ARM_COUNT(arm_topology_members)
	};
	SparkStatus status = arm_parse_object(parser, root, spec, &object);
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_unsigned(parser, object, "tp", &arm->tensor_parallel);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_unsigned(parser, object, "pp", &arm->pipeline_parallel);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_unsigned(parser, object, "kv_shard", &arm->kv_shard);
	}
	if ( status != SPARK_STATUS_OK ) {
		return status;
	}
	const uint32_t tp = arm->tensor_parallel;
	const uint32_t pp = arm->pipeline_parallel;
	if ( tp == 0u || pp == 0u || tp > SPARK_QUANT_ARM_MAX_RANKS || pp > SPARK_QUANT_ARM_MAX_RANKS ) {
		return arm_refuse(
			parser,
			SPARK_STATUS_SCHEMA_ERROR,
			"arm: topology tp=%u pp=%u is outside 1..%u ranks",
			tp,
			pp,
			SPARK_QUANT_ARM_MAX_RANKS);
	}
	if ( tp * pp > SPARK_QUANT_ARM_MAX_RANKS ) {
		return arm_refuse(
			parser,
			SPARK_STATUS_SCHEMA_ERROR,
			"arm: topology tp=%u pp=%u is outside 1..%u ranks",
			tp,
			pp,
			SPARK_QUANT_ARM_MAX_RANKS);
	}
	arm->rank_count = tp * pp;
	return SPARK_STATUS_OK;
}

static SparkStatus arm_parse_spine(const QuantArmParser *parser, int32_t root, SparkQuantArm *arm)
{
	int32_t object = -1;
	const QuantArmListSpec spec = {
		"spine", arm_spine_members, SPARK_QUANT_ARM_COUNT(arm_spine_members)
	};
	SparkStatus status = arm_parse_object(parser, root, spec, &object);
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_string(parser, object, "frame", arm->spine_frame, SPARK_QUANT_ARM_TOKEN_BYTES);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_string(parser, object, "source", arm->spine_source, SPARK_QUANT_ARM_TEXT_BYTES);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_hex_array(parser, object, "spine_digest", arm->rank_count, arm->spine_digest);
	}
	return status;
}

static SparkStatus arm_parse_expert(const QuantArmParser *parser, int32_t root, SparkQuantArm *arm)
{
	int32_t object = -1;
	const QuantArmListSpec obj_spec = {
		"expert", arm_expert_members, SPARK_QUANT_ARM_COUNT(arm_expert_members)
	};
	const QuantArmListSpec codec_spec = {
		"codec", arm_expert_codecs, SPARK_QUANT_ARM_COUNT(arm_expert_codecs)
	};
	const QuantArmListSpec prod_spec = {
		"producer", arm_producers, SPARK_QUANT_ARM_COUNT(arm_producers)
	};
	SparkStatus status = arm_parse_object(parser, root, obj_spec, &object);
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_enum(parser, object, codec_spec, arm->expert_codec);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_string(parser, object, "label", arm->expert_label, SPARK_QUANT_ARM_TOKEN_BYTES);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_enum(parser, object, prod_spec, arm->expert_producer);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_string(parser, object, "source", arm->expert_source, SPARK_QUANT_ARM_TEXT_BYTES);
	}
	if ( status == SPARK_STATUS_OK ) {
		const int32_t token = SparkJsonFindObjectMember(parser->document, object, "recipe_sha256");
		arm->expert_recipe_present = arm_token_is_null(parser->document, token) != 0 ? 0u : 1u;
		if ( arm->expert_recipe_present != 0u ) {
			status = arm_parse_hex(parser, token, "recipe_sha256", arm->expert_recipe_sha256);
		}
	}
	return status;
}

static SparkStatus arm_parse_kv(const QuantArmParser *parser, int32_t root, SparkQuantArm *arm)
{
	int32_t object = -1;
	const QuantArmListSpec obj_spec = { "kv", arm_kv_members, SPARK_QUANT_ARM_COUNT(arm_kv_members) };
	const QuantArmListSpec latent_spec = {
		"latent", arm_kv_latent_codecs, SPARK_QUANT_ARM_COUNT(arm_kv_latent_codecs)
	};
	const QuantArmListSpec index_spec = {
		"index", arm_kv_index_codecs, SPARK_QUANT_ARM_COUNT(arm_kv_index_codecs)
	};
	const QuantArmListSpec state_spec = {
		"state", arm_kv_state_codecs, SPARK_QUANT_ARM_COUNT(arm_kv_state_codecs)
	};
	const QuantArmListSpec mode_spec = {
		"mode", arm_kv_modes, SPARK_QUANT_ARM_COUNT(arm_kv_modes)
	};
	SparkStatus status = arm_parse_object(parser, root, obj_spec, &object);
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_enum(parser, object, latent_spec, arm->kv_latent);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_enum(parser, object, index_spec, arm->kv_index);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_enum(parser, object, state_spec, arm->kv_state);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_unsigned(parser, object, "group", &arm->kv_group);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_enum(parser, object, mode_spec, arm->kv_mode);
	}
	return status;
}

static SparkStatus arm_parse_artifacts(const QuantArmParser *parser, int32_t root, SparkQuantArm *arm)
{
	int32_t object = -1;
	const QuantArmListSpec spec = {
		"artifacts", arm_artifact_members, SPARK_QUANT_ARM_COUNT(arm_artifact_members)
	};
	SparkStatus status = arm_parse_object(parser, root, spec, &object);
	if ( status == SPARK_STATUS_OK ) {
		const int32_t tok = SparkJsonFindObjectMember(parser->document, object, "module_archive_sha256");
		status = arm_parse_hex(parser, tok, "module_archive_sha256", arm->module_archive_sha256);
	}
	if ( status == SPARK_STATUS_OK ) {
		const int32_t tok = SparkJsonFindObjectMember(parser->document, object, "driver_sha256");
		status = arm_parse_hex(parser, tok, "driver_sha256", arm->driver_sha256);
	}
	if ( status == SPARK_STATUS_OK ) {
		const int32_t tok = SparkJsonFindObjectMember(parser->document, object, "adapter_sha256");
		status = arm_parse_hex(parser, tok, "adapter_sha256", arm->adapter_sha256);
	}
	return status;
}

static SparkStatus arm_parse_root_fields(const QuantArmParser *parser, int32_t *root_out, SparkQuantArm *arm)
{
	char format[SPARK_QUANT_ARM_TOKEN_BYTES];
	const QuantArmListSpec spec = {
		"root", arm_root_members, SPARK_QUANT_ARM_COUNT(arm_root_members)
	};
	SparkStatus status = arm_parse_object(parser, -1, spec, root_out);
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_string(parser, *root_out, "format", format, (uint32_t)sizeof(format));
	}
	if ( status == SPARK_STATUS_OK && strcmp(format, SPARK_QUANT_ARM_FORMAT) != 0 ) {
		return arm_refuse(
			parser,
			SPARK_STATUS_ABI_MISMATCH,
			"arm: format %s is not %s",
			format,
			SPARK_QUANT_ARM_FORMAT);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_string(parser, *root_out, "arm_id", arm->arm_id, SPARK_QUANT_ARM_ID_BYTES);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_string(parser, *root_out, "model", arm->model, SPARK_QUANT_ARM_TOKEN_BYTES);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_string(parser, *root_out, "revision", arm->revision, SPARK_QUANT_ARM_TEXT_BYTES);
	}
	return status;
}

static SparkStatus arm_parse_document(const QuantArmParser *parser, SparkQuantArm *arm)
{
	int32_t root = -1;
	SparkStatus status = arm_parse_root_fields(parser, &root, arm);
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_topology(parser, root, arm);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_spine(parser, root, arm);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_expert(parser, root, arm);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_kv(parser, root, arm);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_drafter(parser, root, arm);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_hex_array(parser, root, "pack_sha256", arm->rank_count, arm->pack_sha256);
	}
	if ( status == SPARK_STATUS_OK ) {
		status = arm_parse_artifacts(parser, root, arm);
	}
	return status;
}

void SparkQuantArmReset(SparkQuantArm *arm)
{
	if ( arm != 0 ) {
		memset(arm, 0, sizeof(*arm));
	}
}

static SparkStatus arm_finish_parse(const QuantArmParser *parser, SparkQuantArm *arm)
{
	char expected[SPARK_QUANT_ARM_ID_BYTES];
	uint32_t canonical_bytes = 0u;
	SparkStatus status = arm_validate_axes(parser, arm);
	if ( status != SPARK_STATUS_OK ) {
		return status;
	}
	if ( SparkQuantArmExpectedId(arm, expected, (uint32_t)sizeof(expected)) != SPARK_STATUS_OK ||
		strcmp(expected, arm->arm_id) != 0 ) {
		return arm_refuse(
			parser,
			SPARK_STATUS_SCHEMA_ERROR,
			"arm: arm_id %s does not match its fields (expected %s)",
			arm->arm_id,
			expected);
	}
	char *canonical = arm_alloc_text(SPARK_QUANT_ARM_CANONICAL_BYTES);
	if ( canonical == 0 ) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	status = SparkQuantArmCanonicalize(arm, canonical, SPARK_QUANT_ARM_CANONICAL_BYTES, &canonical_bytes);
	if ( status == SPARK_STATUS_OK ) {
		status = SparkSha256Bytes(canonical, canonical_bytes, arm->arm_digest);
	}
	if ( status == SPARK_STATUS_OK ) {
		SparkQuantArmWriter writer = { canonical, SPARK_QUANT_ARM_CANONICAL_BYTES, 0u, 0u };
		arm_writer_append_hex_array(
			&writer, (const char (*)[SPARK_SHA256_HEX_BYTES])arm->pack_sha256, arm->rank_count);
		status = writer.overflow != 0u ? SPARK_STATUS_CAPACITY_EXCEEDED :
			SparkSha256Bytes(canonical, writer.length, arm->pack_set_sha256);
	}
	arm_free_text(canonical);
	if ( status != SPARK_STATUS_OK ) {
		SPARK_FAIL(status);
	}
	(void)snprintf(
		arm->kv_text,
		sizeof(arm->kv_text),
		"%s/%s/%s/%u/%s",
		arm->kv_latent,
		arm->kv_index,
		arm->kv_state,
		arm->kv_group,
		arm->kv_mode);
	return SPARK_STATUS_OK;
}

SparkStatus SparkQuantArmParseText(
	const char *text, size_t text_bytes, SparkQuantArm *arm, char *error_buffer, uint32_t error_buffer_bytes)
{
	SparkJsonDocument document;
	const QuantArmParser parser = { &document, error_buffer, error_buffer_bytes };
	if ( error_buffer != 0 && error_buffer_bytes != 0u ) {
		error_buffer[0] = '\0';
	}
	if ( text == 0 || arm == 0 ) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	SparkQuantArmReset(arm);
	if ( text_bytes > SPARK_QUANT_ARM_MAX_FILE_BYTES ) {
		return arm_refuse(
			&parser,
			SPARK_STATUS_CAPACITY_EXCEEDED,
			"arm: %zu bytes exceeds the %u byte limit",
			text_bytes,
			SPARK_QUANT_ARM_MAX_FILE_BYTES);
	}
	SparkJsonDocumentReset(&document);
	if ( SparkJsonParseText(text, text_bytes, &document) != SPARK_STATUS_OK ) {
		SparkJsonDocumentDestroy(&document);
		return arm_refuse(
			&parser,
			SPARK_STATUS_PARSE_ERROR,
			"arm: not valid JSON (duplicate members are refused)");
	}
	SparkStatus status = arm_parse_document(&parser, arm);
	SparkJsonDocumentDestroy(&document);
	if ( status == SPARK_STATUS_OK ) {
		status = arm_finish_parse(&parser, arm);
	}
	if ( status != SPARK_STATUS_OK ) {
		SparkQuantArmReset(arm);
	}
	return status;
}

SparkStatus SparkQuantArmLoadFile(
	const char *path, SparkQuantArm *arm, char *error_buffer, uint32_t error_buffer_bytes)
{
	const QuantArmParser parser = { 0, error_buffer, error_buffer_bytes };
	if ( path == 0 || arm == 0 ) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	FILE *file = fopen(path, "rb");
	if ( file == 0 ) {
		return arm_refuse(&parser, SPARK_STATUS_IO_ERROR, "arm: cannot open %s", path);
	}
	if ( fseek(file, 0, SEEK_END) != 0 ) {
		fclose(file);
		return arm_refuse(&parser, SPARK_STATUS_IO_ERROR, "arm: cannot size %s", path);
	}
	const int64_t length = (int64_t)ftell(file);
	if ( length < 0 || fseek(file, 0, SEEK_SET) != 0 ) {
		fclose(file);
		return arm_refuse(&parser, SPARK_STATUS_IO_ERROR, "arm: cannot size %s", path);
	}
	if ( (uint64_t)length > SPARK_QUANT_ARM_MAX_FILE_BYTES ) {
		fclose(file);
		return arm_refuse(
			&parser,
			SPARK_STATUS_CAPACITY_EXCEEDED,
			"arm: %s exceeds the %u byte limit",
			path,
			SPARK_QUANT_ARM_MAX_FILE_BYTES);
	}
	char *text = arm_alloc_text((size_t)length + 1u);
	if ( text == 0 ) {
		fclose(file);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	const size_t read_bytes = fread(text, 1u, (size_t)length, file);
	fclose(file);
	if ( read_bytes != (size_t)length ) {
		arm_free_text(text);
		return arm_refuse(&parser, SPARK_STATUS_IO_ERROR, "arm: short read of %s", path);
	}
	text[length] = '\0';
	const SparkStatus status =
		SparkQuantArmParseText(text, (size_t)length, arm, error_buffer, error_buffer_bytes);
	arm_free_text(text);
	return status;
}
