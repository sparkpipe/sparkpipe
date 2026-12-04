#ifndef SPARKPIPE_EMBEDDED_MANIFEST_ARGS_H
#define SPARKPIPE_EMBEDDED_MANIFEST_ARGS_H
#include "sparkpipe/spark_gpu.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define SPARK_EMBEDDED_MAX_PARAMS 64u

typedef struct SparkEmbeddedParamSpec { uint16_t offset, bytes, align; } SparkEmbeddedParamSpec;
typedef struct SparkEmbeddedKernelLayout {
	uint32_t param_count, param_bytes;
	uint8_t valid;
	SparkEmbeddedParamSpec params[SPARK_EMBEDDED_MAX_PARAMS];
} SparkEmbeddedKernelLayout;

static inline uint32_t SparkEmbeddedManifestParse(const char *manifest, uint64_t manifest_bytes,
	const char *const *names, uint32_t kernel_count, SparkEmbeddedKernelLayout *layouts)
{
	const char *p, *end;
	int32_t cur = -1;
	if ( layouts == 0 || kernel_count == 0u ) return 0u;
	memset(layouts, 0, (size_t)kernel_count * sizeof(*layouts));
	if ( manifest == 0 || manifest_bytes == 0u || names == 0 ) return 0u;
	p = manifest;
	end = manifest + manifest_bytes;
	while ( p < end ) {
		char line[512];
		const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
		size_t full = nl != 0 ? (size_t)(nl - p) : (size_t)(end - p);
		size_t copy = full < sizeof(line) - 1u ? full : sizeof(line) - 1u;
		while ( copy > 0u && p[copy - 1u] == '\r' ) copy--;
		memcpy(line, p, copy);
		line[copy] = '\0';
		p = nl != 0 ? nl + 1 : end;
		if ( strncmp(line, "kernel ", sizeof("kernel ") - 1u) == 0 ) {
			const char *tok = line + (sizeof("kernel ") - 1u);
			size_t tlen = strcspn(tok, " \t");
			cur = -1;
			for ( uint32_t i = 0u; i < kernel_count; i++ )
				if ( names[i] != 0 && strlen(names[i]) == tlen && memcmp(tok, names[i], tlen) == 0 ) {
					cur = (int32_t)i;
					layouts[i].param_count = 0u; layouts[i].param_bytes = 0u; layouts[i].valid = 1u;
					break;
				}
		} else if ( strncmp(line, "param ", sizeof("param ") - 1u) == 0 && cur >= 0 ) {
			const char *tok = line + (sizeof("param ") - 1u);
			size_t tlen = strcspn(tok, " \t");
			char kind[16];
			unsigned idx = 0u, al = 0u, sz = 0u, off = 0u;
			if ( strlen(names[cur]) != tlen || memcmp(tok, names[cur], tlen) != 0 ) continue;
			if ( strchr(tok + tlen, '-') != 0 || sscanf(tok + tlen, " %u %15s align %u bytes %u offset %u", &idx, kind, &al, &sz, &off) != 5 ||
				idx != layouts[cur].param_count || idx >= SPARK_EMBEDDED_MAX_PARAMS || al > UINT16_MAX || sz > UINT16_MAX ||
				al == 0u || (al & (al - 1u)) != 0u || sz == 0u || (off % al) != 0u || off < layouts[cur].param_bytes || off > UINT16_MAX - sz )
			{ layouts[cur].valid = 0u; return 0u; }
			layouts[cur].params[idx].offset = (uint16_t)off;
			layouts[cur].params[idx].bytes = (uint16_t)sz;
			layouts[cur].params[idx].align = (uint16_t)al;
			layouts[cur].param_count = idx + 1u;
			layouts[cur].param_bytes = off + sz;
		}
	}
	for ( uint32_t i = 0u; i < kernel_count; i++ )
		if ( layouts[i].valid == 0u ) {
			fprintf(stderr, "sparkpipe cuda launch: %s: kernel missing from embedded manifest\n", names[i] != 0 ? names[i] : "<null>");
			return 0u;
		}
	return 1u;
}

static inline uint32_t SparkEmbeddedArgsValidate(const SparkEmbeddedKernelLayout *layout, const char *kernel_name,
	const SparkGpuArg *args, uint32_t arg_count)
{
	const char *kname = kernel_name != 0 ? kernel_name : "<unknown>";
	uint32_t offset = 0u;
	if ( layout == 0 || layout->valid == 0u )
	{ fprintf(stderr, "sparkpipe cuda launch: %s: missing or invalid embedded manifest layout\n", kname); return 0u; }
	if ( arg_count != layout->param_count ) {
		fprintf(stderr, "sparkpipe cuda launch: %s: argument count mismatch (host passes %u, kernel expects %u)\n",
			kname, arg_count, layout->param_count);
		return 0u;
	}
	for ( uint32_t i = 0u; i < arg_count; i++ ) {
		const uint32_t al = args[i].align != 0u ? (uint32_t)args[i].align : 1u;
		const SparkEmbeddedParamSpec *exp = &layout->params[i];
		offset = (offset + al - 1u) / al * al;
		if ( args[i].bytes != exp->bytes || offset != exp->offset ) {
			fprintf(stderr, "sparkpipe cuda launch: %s: param %u mismatch (host %u bytes align %u at offset %u, kernel expects %u bytes align %u at offset %u)\n",
				kname, i, (unsigned)args[i].bytes, al, offset, (unsigned)exp->bytes, (unsigned)exp->align, (unsigned)exp->offset);
			return 0u;
		}
		offset += args[i].bytes;
	}
	return 1u;
}
#endif
