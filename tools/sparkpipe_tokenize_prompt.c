#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_glm52_model.h"
#include "sparkpipe/spark_tokenizer.h"
#include "tools/sparkpipe_tool_file.h"

#define SPARK_TOKENIZE_PROMPT_DEFAULT_TOKEN_CAPACITY \
	SPARK_GLM52_MODEL_MAXIMUM_CONTEXT_TOKENS
#define SPARK_TOKENIZE_PROMPT_MAX_TEXT_BYTES 0xffffffffull

typedef struct PromptCliArgs {
	const char *tokenizer_json_path;
	const char *tokenizer_compiled_path;
	const char *save_compiled_path;
	const char *prompt_text;
	const char *prompt_file_path;
	const char *decode_ids;
	const char *output_path;
	uint32_t encode_flags;
} PromptCliArgs;

static int32_t PromptUsage(const char *program)
{
	fprintf(
		stderr,
		"usage: %s (--tokenizer-json path | --tokenizer-compiled path)"
		" (--prompt text | --prompt-file path | --text text | --text-file path)"
		" [--output path] [--save-compiled-tokenizer path]"
		" [--disable-special | --disable-special-token-match]"
		" [--add-prefix-space] [--disable-regex-pretokenization]\n",
		program);
	return 2;
}

static int32_t PromptWriteTokens(
	const char *path,
	const uint32_t *token_ids,
	uint32_t token_count)
{
	FILE *file = stdout;
	uint32_t idx;
	if (token_ids == 0 && token_count != 0u) {
		return -1;
	}
	if (path != 0) {
		file = fopen(path, "wb");
		if (file == 0) {
			return -1;
		}
	}
	for (idx = 0u; idx < token_count; ++idx) {
		if (fprintf(file, "%u\n", token_ids[idx]) < 0) {
			if (path != 0) {
				fclose(file);
			}
			return -1;
		}
	}
	if (path != 0 && fclose(file) != 0) {
		return -1;
	}
	return 0;
}

static uint32_t PromptMatchFlag(const char *arg, uint32_t *encode_flags)
{
	if (strcmp(arg, "--disable-special") == 0 ||
		strcmp(arg, "--disable-special-token-match") == 0) {
		*encode_flags |= SPARK_TOKENIZER_ENCODE_FLAG_DISABLE_SPECIAL_TOKEN_MATCH;
		return 1u;
	}
	if (strcmp(arg, "--add-prefix-space") == 0) {
		*encode_flags |= SPARK_TOKENIZER_ENCODE_FLAG_ADD_PREFIX_SPACE;
		return 1u;
	}
	if (strcmp(arg, "--disable-regex-pretokenization") == 0) {
		*encode_flags |= SPARK_TOKENIZER_ENCODE_FLAG_DISABLE_REGEX_PRETOKENIZATION;
		return 1u;
	}
	return 0u;
}

static uint32_t PromptMatchValueOption(
	const char *arg,
	const char *val,
	PromptCliArgs *args)
{
	if (strcmp(arg, "--tokenizer-json") == 0) {
		args->tokenizer_json_path = val;
		return 1u;
	}
	if (strcmp(arg, "--tokenizer-compiled") == 0) {
		args->tokenizer_compiled_path = val;
		return 1u;
	}
	if (strcmp(arg, "--save-compiled-tokenizer") == 0) {
		args->save_compiled_path = val;
		return 1u;
	}
	if (strcmp(arg, "--prompt") == 0 || strcmp(arg, "--text") == 0) {
		args->prompt_text = val;
		return 1u;
	}
	if (strcmp(arg, "--prompt-file") == 0 || strcmp(arg, "--text-file") == 0) {
		args->prompt_file_path = val;
		return 1u;
	}
	if (strcmp(arg, "--decode-ids") == 0) {
		args->decode_ids = val;
		return 1u;
	}
	if (strcmp(arg, "--output") == 0) {
		args->output_path = val;
		return 1u;
	}
	return 0u;
}

static SparkStatus PromptParseArgs(int32_t argc, char **argv, PromptCliArgs *args)
{
	int32_t idx;
	memset(args, 0, sizeof(*args));
	for (idx = 1; idx < argc; ++idx) {
		if (PromptMatchFlag(argv[idx], &args->encode_flags) != 0u) {
			continue;
		}
		if (idx + 1 < argc &&
			PromptMatchValueOption(argv[idx], argv[idx + 1], args) != 0u) {
			++idx;
			continue;
		}
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (args->decode_ids == 0 &&
		((args->prompt_text == 0) == (args->prompt_file_path == 0))) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	if ((args->tokenizer_json_path == 0) == (args->tokenizer_compiled_path == 0)) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	return SPARK_STATUS_OK;
}

static int32_t PromptLoadInput(
	const PromptCliArgs *args,
	char **owned_out,
	const char **text_out,
	uint32_t *bytes_out)
{
	*owned_out = 0;
	*text_out = args->prompt_text;
	*bytes_out = 0u;
	if (args->prompt_file_path != 0) {
		*owned_out = SparkToolReadWholeFile(args->prompt_file_path, bytes_out);
		if (*owned_out == 0) {
			fprintf(stderr, "sparkpipe_tokenize_prompt_error=failed_to_read_prompt_file\n");
			return -1;
		}
		*text_out = *owned_out;
		return 0;
	}
	if (args->prompt_text != 0) {
		size_t text_len = strlen(args->prompt_text);
		if (text_len > SPARK_TOKENIZE_PROMPT_MAX_TEXT_BYTES) {
			fprintf(stderr, "sparkpipe_tokenize_prompt_error=prompt_too_large\n");
			return -1;
		}
		*bytes_out = (uint32_t)text_len;
	}
	return 0;
}

static SparkStatus PromptLoadTokenizer(const PromptCliArgs *args, SparkTokenizer *tokenizer)
{
	SparkTokenizerHuggingFaceJsonConfiguration hf_cfg;
	SparkTokenizerCompiledFileConfiguration comp_cfg;
	SparkStatus status;
	SparkTokenizerReset(tokenizer);
	if (args->tokenizer_compiled_path != 0) {
		memset(&comp_cfg, 0, sizeof(comp_cfg));
		comp_cfg.abi_version = SPARK_TOKENIZER_ABI_VERSION;
		comp_cfg.descriptor_bytes =
			SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES;
		comp_cfg.compiled_tokenizer_path = args->tokenizer_compiled_path;
		return SparkTokenizerLoadCompiledFile(tokenizer, &comp_cfg);
	}
	memset(&hf_cfg, 0, sizeof(hf_cfg));
	hf_cfg.abi_version = SPARK_TOKENIZER_ABI_VERSION;
	hf_cfg.descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
	hf_cfg.tokenizer_json_path = args->tokenizer_json_path;
	status = SparkTokenizerLoadHuggingFaceJson(tokenizer, &hf_cfg);
	if (status == SPARK_STATUS_OK && args->save_compiled_path != 0) {
		memset(&comp_cfg, 0, sizeof(comp_cfg));
		comp_cfg.abi_version = SPARK_TOKENIZER_ABI_VERSION;
		comp_cfg.descriptor_bytes =
			SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES;
		comp_cfg.compiled_tokenizer_path = args->save_compiled_path;
		status = SparkTokenizerSaveCompiledFile(tokenizer, &comp_cfg);
	}
	return status;
}

static uint32_t PromptParseDecodeIds(
	const char *decode_ids,
	uint32_t parsed_ids[4096],
	uint32_t *count_out)
{
	const char *cursor = decode_ids;
	*count_out = 0u;
	while (*cursor == ',' || *cursor == ' ') {
		++cursor;
	}
	while (*cursor != '\0') {
		char *end = 0;
		uint64_t value;
		if (*count_out >= 4096u || *cursor < '0' || *cursor > '9') {
			return 0u;
		}
		errno = 0;
		value = (uint64_t)strtoull(cursor, &end, 10);
		if (end == cursor || errno == ERANGE || value > UINT32_MAX) {
			return 0u;
		}
		if (*end != '\0' && *end != ',' && *end != ' ') {
			return 0u;
		}
		parsed_ids[(*count_out)++] = (uint32_t)value;
		cursor = end;
		while (*cursor == ',' || *cursor == ' ') {
			++cursor;
		}
	}
	return 1u;
}

static int32_t PromptRunDecode(
	SparkTokenizer *tokenizer,
	const char *decode_ids,
	const char *output_path)
{
	static char decode_out[65536u];
	uint32_t parsed_ids[4096u];
	uint32_t parsed_count = 0u;
	uint32_t decode_bytes = 0u;
	SparkStatus status;
	if (PromptParseDecodeIds(decode_ids, parsed_ids, &parsed_count) == 0u) {
		fprintf(stderr, "sparkpipe_tokenize_prompt_error=invalid_decode_id\n");
		return 1;
	}
	status = SparkTokenizerDecodeTokenIds(
		tokenizer,
		parsed_ids,
		parsed_count,
		0u,
		decode_out,
		sizeof(decode_out) - 1u,
		&decode_bytes);
	if (status != SPARK_STATUS_OK) {
		fprintf(
			stderr,
			"sparkpipe_tokenize_prompt_error=decode_failed status=%s\n",
			SparkStatusToString(status));
		return 1;
	}
	if (output_path != 0) {
		FILE *out = fopen(output_path, "wb");
		if (out == 0 ||
			fwrite(decode_out, 1u, decode_bytes, out) != decode_bytes ||
			fclose(out) != 0) {
			fprintf(stderr, "sparkpipe_tokenize_prompt_error=write_failed\n");
			return 1;
		}
	} else {
		fwrite(decode_out, 1u, decode_bytes, stdout);
	}
	return 0;
}

static int32_t PromptRunEncode(
	SparkTokenizer *tokenizer,
	const PromptCliArgs *args,
	const char *prompt_text,
	uint32_t prompt_bytes,
	uint32_t *token_ids)
{
	SparkTokenizerEncoding encoding;
	SparkStatus status;
	memset(&encoding, 0, sizeof(encoding));
	encoding.abi_version = SPARK_TOKENIZER_ABI_VERSION;
	encoding.descriptor_bytes = SPARK_TOKENIZER_ENCODING_DESCRIPTOR_BYTES;
	encoding.token_capacity = SPARK_TOKENIZE_PROMPT_DEFAULT_TOKEN_CAPACITY;
	encoding.token_ids = token_ids;
	status = SparkTokenizerEncodeUtf8(
		tokenizer, prompt_text, prompt_bytes, args->encode_flags, &encoding);
	if (status != SPARK_STATUS_OK || encoding.overflow_token_count != 0u) {
		fprintf(
			stderr,
			"sparkpipe_tokenize_prompt_error=encode_failed status=%s"
			" overflow=%u invalid_segments=%u\n",
			SparkStatusToString(status),
			encoding.overflow_token_count,
			encoding.invalid_segment_count);
		return 1;
	}
	if (PromptWriteTokens(args->output_path, token_ids, encoding.token_count) != 0) {
		fprintf(stderr, "sparkpipe_tokenize_prompt_error=write_failed\n");
		return 1;
	}
	return 0;
}

int main(int argc, char **argv)
{
	PromptCliArgs args;
	SparkTokenizer tokenizer;
	char *owned_prompt = 0;
	const char *prompt_text = 0;
	uint32_t prompt_bytes = 0u;
	uint32_t *token_ids = 0;
	SparkStatus status;
	int32_t rc;
	if (PromptParseArgs((int32_t)argc, argv, &args) != SPARK_STATUS_OK) {
		return PromptUsage(argv[0]);
	}
	if (PromptLoadInput(&args, &owned_prompt, &prompt_text, &prompt_bytes) != 0) {
		return 1;
	}
	if (args.decode_ids == 0) {
		token_ids = (uint32_t *)malloc(
			(uint64_t)SPARK_TOKENIZE_PROMPT_DEFAULT_TOKEN_CAPACITY * sizeof(*token_ids));
		if (token_ids == 0) {
			free(owned_prompt);
			fprintf(stderr, "sparkpipe_tokenize_prompt_error=allocation_failed\n");
			return 1;
		}
	}
	status = PromptLoadTokenizer(&args, &tokenizer);
	if (status != SPARK_STATUS_OK) {
		free(token_ids);
		free(owned_prompt);
		fprintf(
			stderr,
			"sparkpipe_tokenize_prompt_error=tokenizer_load_failed status=%s\n",
			SparkStatusToString(status));
		return 1;
	}
	if (args.decode_ids != 0) {
		rc = PromptRunDecode(&tokenizer, args.decode_ids, args.output_path);
	} else {
		rc = PromptRunEncode(&tokenizer, &args, prompt_text, prompt_bytes, token_ids);
	}
	SparkTokenizerDestroy(&tokenizer);
	free(token_ids);
	free(owned_prompt);
	return rc;
}
