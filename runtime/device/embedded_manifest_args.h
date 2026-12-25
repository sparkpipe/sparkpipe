#ifndef SPARKPIPE_EMBEDDED_MANIFEST_ARGS_H
#define SPARKPIPE_EMBEDDED_MANIFEST_ARGS_H

#include "sparkpipe/spark_gpu.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define SPARK_EMBEDDED_MAX_PARAMS 64u

typedef struct SparkEmbeddedParamSpec {
	uint16_t offset;
	uint16_t bytes;
	uint16_t align;
} SparkEmbeddedParamSpec;

typedef struct SparkEmbeddedKernelLayout {
	uint32_t param_count;
	uint32_t param_bytes;
	uint8_t valid;
	SparkEmbeddedParamSpec params[SPARK_EMBEDDED_MAX_PARAMS];
} SparkEmbeddedKernelLayout;

static inline const char *EmbeddedNextLine(
	const char *cursor,
	const char *end,
	char *line,
	size_t line_cap)
{
	const char *newline = (const char *)memchr(cursor, '\n', (size_t)(end - cursor));
	size_t full = newline != 0 ? (size_t)(newline - cursor) : (size_t)(end - cursor);
	size_t copy = full < line_cap - 1u ? full : line_cap - 1u;
	while (copy > 0u && cursor[copy - 1u] == '\r') {
		copy--;
	}
	memcpy(line, cursor, copy);
	line[copy] = '\0';
	return newline != 0 ? newline + 1 : end;
}

static inline int32_t EmbeddedMatchKernel(
	const char *tok,
	const char *const *names,
	uint32_t kernel_count,
	SparkEmbeddedKernelLayout *layouts)
{
	size_t tlen = strcspn(tok, " \t");
	uint32_t i;
	for (i = 0u; i < kernel_count; i++) {
		if (names[i] != 0 && strlen(names[i]) == tlen && memcmp(tok, names[i], tlen) == 0) {
			layouts[i].param_count = 0u;
			layouts[i].param_bytes = 0u;
			layouts[i].valid = 1u;
			return (int32_t)i;
		}
	}
	return -1;
}

static inline uint32_t EmbeddedParamBoundsOk(
	const SparkEmbeddedKernelLayout *layout,
	uint32_t idx,
	uint32_t al,
	uint32_t sz,
	uint32_t off)
{
	if (idx != layout->param_count || idx >= SPARK_EMBEDDED_MAX_PARAMS) {
		return 0u;
	}
	if (al == 0u || al > UINT16_MAX || (al & (al - 1u)) != 0u) {
		return 0u;
	}
	if (sz == 0u || sz > UINT16_MAX) {
		return 0u;
	}
	if ((off % al) != 0u || off < layout->param_bytes || off > UINT16_MAX - sz) {
		return 0u;
	}
	return 1u;
}

static inline uint32_t EmbeddedParseParam(
	const char *tok,
	const char *kernel_name,
	SparkEmbeddedKernelLayout *layout)
{
	size_t tlen = strcspn(tok, " \t");
	char kind[16];
	uint32_t idx = 0u;
	uint32_t al = 0u;
	uint32_t sz = 0u;
	uint32_t off = 0u;
	int32_t matched;
	if (strlen(kernel_name) != tlen || memcmp(tok, kernel_name, tlen) != 0) {
		return 1u;
	}
	if (strchr(tok + tlen, '-') != 0) {
		layout->valid = 0u;
		return 0u;
	}
	matched = sscanf(
		tok + tlen,
		" %" SCNu32 " %15s align %" SCNu32 " bytes %" SCNu32 " offset %" SCNu32,
		&idx,
		kind,
		&al,
		&sz,
		&off);
	if (matched != 5 || EmbeddedParamBoundsOk(layout, idx, al, sz, off) == 0u) {
		layout->valid = 0u;
		return 0u;
	}
	layout->params[idx].offset = (uint16_t)off;
	layout->params[idx].bytes = (uint16_t)sz;
	layout->params[idx].align = (uint16_t)al;
	layout->param_count = idx + 1u;
	layout->param_bytes = off + sz;
	return 1u;
}

static inline uint32_t EmbeddedCheckValid(
	const char *const *names,
	uint32_t kernel_count,
	const SparkEmbeddedKernelLayout *layouts)
{
	uint32_t i;
	for (i = 0u; i < kernel_count; i++) {
		if (layouts[i].valid == 0u) {
			fprintf(
				stderr,
				"sparkpipe cuda launch: %s: kernel missing from embedded manifest\n",
				names[i] != 0 ? names[i] : "<null>");
			return 0u;
		}
	}
	return 1u;
}

static inline uint32_t EmbeddedParseLine(
	const char *line,
	const char *const *names,
	uint32_t kernel_count,
	SparkEmbeddedKernelLayout *layouts,
	int32_t *cur)
{
	if (strncmp(line, "kernel ", sizeof("kernel ") - 1u) == 0) {
		*cur = EmbeddedMatchKernel(
			line + (sizeof("kernel ") - 1u), names, kernel_count, layouts);
		return 1u;
	}
	if (strncmp(line, "param ", sizeof("param ") - 1u) == 0 && *cur >= 0) {
		return EmbeddedParseParam(
			line + (sizeof("param ") - 1u), names[*cur], &layouts[*cur]);
	}
	return 1u;
}

static inline uint32_t SparkEmbeddedManifestParse(
	const char *manifest,
	uint64_t manifest_bytes,
	const char *const *names,
	uint32_t kernel_count,
	SparkEmbeddedKernelLayout *layouts)
{
	const char *cursor;
	const char *end;
	int32_t cur = -1;
	if (layouts == 0 || kernel_count == 0u) {
		return 0u;
	}
	memset(layouts, 0, (size_t)kernel_count * sizeof(*layouts));
	if (manifest == 0 || manifest_bytes == 0u || names == 0) {
		return 0u;
	}
	cursor = manifest;
	end = manifest + manifest_bytes;
	while (cursor < end) {
		char line[512];
		cursor = EmbeddedNextLine(cursor, end, line, sizeof(line));
		if (EmbeddedParseLine(line, names, kernel_count, layouts, &cur) == 0u) {
			return 0u;
		}
	}
	return EmbeddedCheckValid(names, kernel_count, layouts);
}

static inline uint32_t SparkEmbeddedArgsValidate(
	const SparkEmbeddedKernelLayout *layout,
	const char *kernel_name,
	const SparkGpuArg *args,
	uint32_t arg_count)
{
	const char *kname = kernel_name != 0 ? kernel_name : "<unknown>";
	uint32_t offset = 0u;
	uint32_t i;
	if (layout == 0 || layout->valid == 0u) {
		fprintf(
			stderr,
			"sparkpipe cuda launch: %s: missing or invalid embedded manifest layout\n",
			kname);
		return 0u;
	}
	if (arg_count != layout->param_count) {
		fprintf(
			stderr,
			"sparkpipe cuda launch: %s: argument count mismatch"
			" (host passes %u, kernel expects %u)\n",
			kname,
			arg_count,
			layout->param_count);
		return 0u;
	}
	for (i = 0u; i < arg_count; i++) {
		uint32_t al = args[i].align != 0u ? (uint32_t)args[i].align : 1u;
		const SparkEmbeddedParamSpec *exp = &layout->params[i];
		offset = (offset + al - 1u) / al * al;
		if (args[i].bytes != exp->bytes || offset != exp->offset) {
			fprintf(
				stderr,
				"sparkpipe cuda launch: %s: param %u mismatch"
				" (host %" PRIu32 " bytes align %u at offset %u,"
				" kernel expects %" PRIu32 " bytes align %" PRIu32 " at offset %" PRIu32 ")\n",
				kname,
				i,
				(uint32_t)args[i].bytes,
				al,
				offset,
				(uint32_t)exp->bytes,
				(uint32_t)exp->align,
				(uint32_t)exp->offset);
			return 0u;
		}
		offset += args[i].bytes;
	}
	return 1u;
}

#endif
