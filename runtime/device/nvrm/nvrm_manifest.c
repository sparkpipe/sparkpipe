#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_sha256.h"
#include "runtime/device/device_backend.h"
#include "runtime/device/nvrm/nvrm_manifest.h"

#define MANIFEST_SYMBOL_BYTES 4096u
#define MANIFEST_LINE_BYTES (MANIFEST_SYMBOL_BYTES + 1024u)
#define MANIFEST_TABLE 16u
#define MANIFEST_AXES 3u

#define MANIFEST_TRY(call) \
	do { \
		const SparkStatus manifest_status = (call); \
		if (manifest_status != SPARK_STATUS_OK) \
			SPARK_FAIL(manifest_status); \
	} while (0)

typedef struct ManifestParsedName {
	const char *name;
	size_t length;
	char short_name[SPARK_NVRM_SHORT_NAME_BYTES];
} ManifestParsedName;

static SparkStatus ManifestRefuse(SparkStatus code, const char *owner, const char *line, const char *what)
{
	char text[SPARK_DEVICE_ERROR_TEXT_BYTES];
	const char *safe_line = line != 0 ? line : "";
	const char *safe_what = what != 0 ? what : "";
	SparkStatus status;
	snprintf(text, sizeof(text), "kernel manifest line \"%.40s\": %s", safe_line, safe_what);
	status = SparkDeviceRecordError(code, "library_load", owner, 0, text);
	SPARK_FAIL(status);
}

static SparkStatus manifest_alloc_table(
	void **table,
	uint32_t *capacity,
	uint32_t count,
	size_t element,
	const char *owner)
{
	void *grown;
	uint32_t wanted;
	if (count < *capacity) {
		return SPARK_STATUS_OK;
	}
	if (count == UINT32_MAX || *capacity > UINT32_MAX / 2u) {
		return ManifestRefuse(
			SPARK_STATUS_CAPACITY_EXCEEDED, owner, "", "out of host memory for the kernel manifest");
	}
	wanted = *capacity != 0u ? *capacity * 2u : MANIFEST_TABLE;
	if (element != 0u && (size_t)wanted > SIZE_MAX / element) {
		return ManifestRefuse(
			SPARK_STATUS_CAPACITY_EXCEEDED, owner, "", "out of host memory for the kernel manifest");
	}
	grown = realloc(*table, (size_t)wanted * element);
	if (grown == 0) {
		return ManifestRefuse(
			SPARK_STATUS_CAPACITY_EXCEEDED, owner, "", "out of host memory for the kernel manifest");
	}
	*table = grown;
	*capacity = wanted;
	return SPARK_STATUS_OK;
}

static void manifest_free_ptr(void *ptr)
{
	free(ptr);
}

static SparkStatus ManifestName(
	const char *line,
	const char *keyword,
	const char *owner,
	ManifestParsedName *parsed)
{
	char symbol[MANIFEST_SYMBOL_BYTES + 1u];
	const char *at = line + strlen(keyword);
	const char *end = strchr(at, ' ');
	if (end == 0 || end == at) {
		return ManifestRefuse(SPARK_STATUS_PARSE_ERROR, owner, line, "the line needs a kernel name");
	}
	if ((size_t)(end - at) > MANIFEST_SYMBOL_BYTES) {
		return ManifestRefuse(
			SPARK_STATUS_PARSE_ERROR, owner, line, "the kernel symbol is longer than a manifest takes");
	}
	memcpy(symbol, at, (size_t)(end - at));
	symbol[end - at] = '\0';
	SparkNvrmShortName(symbol, parsed->short_name);
	parsed->name = at;
	parsed->length = (size_t)(end - at);
	return SPARK_STATUS_OK;
}

static SparkStatus ManifestKernelTail(
	const char *tail_text,
	uint32_t stack,
	const char *line,
	const char *owner,
	SparkNvrmManifestKernel *kernel)
{
	uint32_t cumulative = 0u;
	int32_t tail = 0;
	if (tail_text[0] == '\0') {
		return SPARK_STATUS_OK;
	}
	if (sscanf(tail_text, " cumulative %" SCNu32 "%n", &cumulative, &tail) != 1 ||
		tail_text[(size_t)tail] != '\0') {
		return ManifestRefuse(
			SPARK_STATUS_PARSE_ERROR,
			owner,
			line,
			"a kernel line ends with the compiler's cumulative stack or nothing");
	}
	if (cumulative < stack) {
		return ManifestRefuse(
			SPARK_STATUS_PARSE_ERROR, owner, line, "a kernel's cumulative stack is below its own frame");
	}
	kernel->cumulative_bytes = cumulative;
	kernel->cumulative_reported = 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus ManifestKernel(SparkNvrmManifest *manifest, const char *line, const char *owner)
{
	SparkNvrmManifestKernel *kernel;
	ManifestParsedName parsed;
	char listed[SPARK_NVRM_SHORT_NAME_BYTES + 1u];
	uint32_t regs = 0u;
	uint32_t barriers = 0u;
	uint32_t stack = 0u;
	uint32_t stores = 0u;
	uint32_t loads = 0u;
	uint32_t shared = 0u;
	int32_t consumed = 0;
	int32_t named = 0;
	const char *after_name;
	MANIFEST_TRY(ManifestName(line, "kernel ", owner, &parsed));
	after_name = parsed.name + parsed.length;
	if (sscanf(after_name, " short %65s%n", listed, &named) != 1 || strcmp(listed, parsed.short_name) != 0) {
		return ManifestRefuse(
			SPARK_STATUS_PARSE_ERROR, owner, line,
			"a kernel line names its short name, which must be the runtime's for the symbol");
	}
	if (strchr(after_name + named, '-') != 0 ||
		sscanf(
			after_name + named,
			" registers %" SCNu32 " barriers %" SCNu32 " stack %" SCNu32
			" spill_stores %" SCNu32 " spill_loads %" SCNu32 " smem %" SCNu32 "%n",
			&regs, &barriers, &stack, &stores, &loads, &shared, &consumed) != 6) {
		return ManifestRefuse(
			SPARK_STATUS_PARSE_ERROR, owner, line,
			"a kernel line needs its name and the compiler's seven numbers");
	}
	if (SparkNvrmManifestKernelNamed(manifest, parsed.short_name) != 0) {
		return ManifestRefuse(
			SPARK_STATUS_PARSE_ERROR, owner, line, "two kernels of the manifest share one short name");
	}
	MANIFEST_TRY(manifest_alloc_table(
		(void **)&manifest->kernels, &manifest->kernel_capacity,
		manifest->kernel_count, sizeof(*manifest->kernels), owner));
	kernel = &manifest->kernels[manifest->kernel_count];
	memset(kernel, 0, sizeof(*kernel));
	MANIFEST_TRY(ManifestKernelTail(after_name + named + consumed, stack, line, owner, kernel));
	manifest->kernel_count++;
	memcpy(kernel->name, parsed.short_name, sizeof(kernel->name));
	kernel->registers = regs;
	kernel->barriers = barriers;
	kernel->stack_bytes = stack;
	kernel->shared_bytes = shared;
	return SPARK_STATUS_OK;
}

static SparkNvrmManifestKernel *ManifestCurrent(SparkNvrmManifest *manifest, const char *short_name)
{
	SparkNvrmManifestKernel *kernel = 0;
	if (manifest->kernel_count != 0u) {
		kernel = &manifest->kernels[manifest->kernel_count - 1u];
	}
	return kernel != 0 && strcmp(kernel->name, short_name) == 0 ? kernel : 0;
}

static int32_t ManifestParamLayoutBad(
	const SparkNvrmManifestKernel *kernel,
	uint32_t align,
	uint32_t bytes,
	uint32_t offset)
{
	if (align == 0u || (align & (align - 1u)) != 0u || bytes == 0u) {
		return 1;
	}
	if (offset % align != 0u || offset < SparkNvrmManifestParameterEnd(kernel) || offset > UINT32_MAX - bytes) {
		return 1;
	}
	return 0;
}

static SparkStatus ManifestParameter(SparkNvrmManifest *manifest, const char *line, const char *owner)
{
	ManifestParsedName parsed;
	char kind[16];
	SparkNvrmManifestKernel *kernel;
	SparkNvrmParameter *parameter;
	uint32_t index = 0u;
	uint32_t align = 0u;
	uint32_t bytes = 0u;
	uint32_t offset = 0u;
	int32_t consumed = 0;
	const char *tail;
	MANIFEST_TRY(ManifestName(line, "param ", owner, &parsed));
	tail = parsed.name + parsed.length;
	if (strchr(tail, '-') != 0 ||
		sscanf(
			tail,
			" %" SCNu32 " %15s align %" SCNu32 " bytes %" SCNu32 " offset %" SCNu32 "%n",
			&index,
			kind,
			&align,
			&bytes,
			&offset,
			&consumed) != 5 ||
		tail[(size_t)consumed] != '\0') {
		return ManifestRefuse(
			SPARK_STATUS_PARSE_ERROR,
			owner,
			line,
			"a parameter line needs its kernel, index, type, alignment, size and offset");
	}
	kernel = ManifestCurrent(manifest, parsed.short_name);
	if (kernel == 0 || index != kernel->parameter_count) {
		return ManifestRefuse(
			SPARK_STATUS_PARSE_ERROR, owner, line, "parameters follow their kernel's line in declaration order");
	}
	if (ManifestParamLayoutBad(kernel, align, bytes, offset) != 0) {
		return ManifestRefuse(
			SPARK_STATUS_PARSE_ERROR,
			owner,
			line,
			"a parameter needs a power-of-two alignment, a size and an aligned offset past the one before");
	}
	MANIFEST_TRY(manifest_alloc_table(
		(void **)&kernel->parameters,
		&kernel->parameter_capacity,
		kernel->parameter_count,
		sizeof(*kernel->parameters),
		owner));
	parameter = &kernel->parameters[kernel->parameter_count++];
	parameter->align = align;
	parameter->bytes = bytes;
	parameter->offset = offset;
	return SPARK_STATUS_OK;
}

static int32_t ManifestAxesBad(const char *tail, uint32_t values[MANIFEST_AXES])
{
	uint64_t xy;
	if (strchr(tail, '-') != 0 ||
		sscanf(tail, "%" SCNu32 " %" SCNu32 " %" SCNu32, &values[0], &values[1], &values[2]) < 1) {
		return 1;
	}
	if (values[0] == 0u || values[1] == 0u || values[2] == 0u) {
		return 1;
	}
	xy = (uint64_t)values[0] * (uint64_t)values[1];
	return xy > UINT32_MAX || xy * (uint64_t)values[2] > UINT32_MAX ? 1 : 0;
}

static SparkStatus ManifestApplyBound(
	SparkNvrmManifestKernel *kernel,
	const char *directive,
	const char *args,
	const char *line,
	const char *owner)
{
	uint32_t values[MANIFEST_AXES] = {1u, 1u, 1u};
	if (strcmp(directive, "maxntid") == 0 || strcmp(directive, "reqntid") == 0) {
		if (ManifestAxesBad(args, values) != 0) {
			return ManifestRefuse(
				SPARK_STATUS_PARSE_ERROR, owner, line, "a thread bound needs one to three nonzero sizes");
		}
		kernel->max_threads = values[0] * values[1] * values[2];
		return SPARK_STATUS_OK;
	}
	if (strcmp(directive, "reqnctapercluster") == 0) {
		if (ManifestAxesBad(args, values) != 0) {
			return ManifestRefuse(
				SPARK_STATUS_PARSE_ERROR, owner, line, "a cluster shape needs one to three nonzero sizes");
		}
		memcpy(kernel->cluster, values, sizeof(kernel->cluster));
		kernel->clustered = 1u;
		return SPARK_STATUS_OK;
	}
	if (strcmp(directive, "maxclusterrank") == 0) {
		if (strchr(args, '-') != 0 || sscanf(args, "%" SCNu32, &values[0]) != 1 || values[0] == 0u) {
			return ManifestRefuse(
				SPARK_STATUS_PARSE_ERROR, owner, line, "a cluster rank bound needs a nonzero size");
		}
		kernel->cluster_limit = values[0];
		kernel->clustered = 1u;
		return SPARK_STATUS_OK;
	}
	if (strcmp(directive, "explicitcluster") == 0) {
		kernel->clustered = 1u;
		return SPARK_STATUS_OK;
	}
	if (strcmp(directive, "minnctapersm") == 0 || strcmp(directive, "maxnreg") == 0) {
		return SPARK_STATUS_OK;
	}
	return ManifestRefuse(
		SPARK_STATUS_PARSE_ERROR, owner, line, "the bound is not a PTX launch-bound or cluster directive");
}

static SparkStatus ManifestBound(SparkNvrmManifest *manifest, const char *line, const char *owner)
{
	ManifestParsedName parsed;
	char directive[32];
	SparkNvrmManifestKernel *kernel;
	int32_t consumed = 0;
	const char *tail;
	MANIFEST_TRY(ManifestName(line, "bound ", owner, &parsed));
	tail = parsed.name + parsed.length;
	kernel = ManifestCurrent(manifest, parsed.short_name);
	if (sscanf(tail, " %31s%n", directive, &consumed) != 1 || kernel == 0) {
		return ManifestRefuse(SPARK_STATUS_PARSE_ERROR, owner, line, "a bound line follows its kernel's line");
	}
	return ManifestApplyBound(kernel, directive, tail + consumed, line, owner);
}

static uint32_t ManifestStarts(const char *line, const char *prefix)
{
	return strncmp(line, prefix, strlen(prefix)) == 0 ? 1u : 0u;
}

static SparkStatus ManifestLine(SparkNvrmManifest *manifest, const char *line, const char *owner)
{
	uint64_t cubin_bytes = 0u;
	if (line[0] == '\0' || ManifestStarts(line, "nvcc ") ||
		ManifestStarts(line, "flags ") || ManifestStarts(line, "source ")) {
		return SPARK_STATUS_OK;
	}
	if (ManifestStarts(line, "cubin ")) {
		if (sscanf(line, "cubin %64s %" SCNu64, manifest->cubin_digest, &cubin_bytes) != 2 ||
			strlen(manifest->cubin_digest) != SPARK_NVRM_MANIFEST_DIGEST_BYTES - 1u) {
			return ManifestRefuse(
				SPARK_STATUS_PARSE_ERROR, owner, line, "the cubin line needs its sha256 and size");
		}
		manifest->cubin_bytes = cubin_bytes;
		return SPARK_STATUS_OK;
	}
	if (ManifestStarts(line, "kernel ")) {
		return ManifestKernel(manifest, line, owner);
	}
	if (ManifestStarts(line, "param ")) {
		return ManifestParameter(manifest, line, owner);
	}
	if (ManifestStarts(line, "bound ")) {
		return ManifestBound(manifest, line, owner);
	}
	return ManifestRefuse(SPARK_STATUS_PARSE_ERROR, owner, line, "the line is not part of a kernel manifest");
}

SparkStatus SparkNvrmManifestParse(const char *text, uint64_t bytes, const char *owner, SparkNvrmManifest *manifest)
{
	char line[MANIFEST_LINE_BYTES];
	uint64_t at = 0u;
	if (manifest == 0) {
		return ManifestRefuse(SPARK_STATUS_INVALID_ARGUMENT, owner, "", "needs a manifest output");
	}
	memset(manifest, 0, sizeof(*manifest));
	if (text == 0 && bytes != 0u) {
		return ManifestRefuse(SPARK_STATUS_INVALID_ARGUMENT, owner, "", "needs manifest text");
	}
	while (at < bytes) {
		uint64_t end = at;
		SparkStatus status;
		while (end < bytes && text[end] != '\n') {
			end++;
		}
		if (end - at >= sizeof(line)) {
			status = ManifestRefuse(
				SPARK_STATUS_PARSE_ERROR,
				owner,
				text + at,
				"the line is longer than a kernel manifest line can be");
		} else {
			memcpy(line, text + at, (size_t)(end - at));
			line[end - at] = '\0';
			status = ManifestLine(manifest, line, owner);
		}
		if (status != SPARK_STATUS_OK) {
			SparkNvrmManifestRelease(manifest);
			SPARK_FAIL(status);
		}
		at = end + 1u;
	}
	if (manifest->cubin_digest[0] == '\0' || manifest->kernel_count == 0u) {
		const SparkStatus status = ManifestRefuse(
			SPARK_STATUS_PARSE_ERROR, owner, "", "a kernel manifest names its cubin and at least one kernel");
		SparkNvrmManifestRelease(manifest);
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}

const SparkNvrmManifestKernel *SparkNvrmManifestKernelNamed(const SparkNvrmManifest *manifest, const char *name)
{
	char short_name[SPARK_NVRM_SHORT_NAME_BYTES];
	if (manifest == 0 || name == 0) {
		return 0;
	}
	SparkNvrmShortName(name, short_name);
	for (uint32_t index = 0u; index < manifest->kernel_count; index++) {
		if (strcmp(manifest->kernels[index].name, short_name) == 0) {
			return &manifest->kernels[index];
		}
	}
	return 0;
}

uint32_t SparkNvrmManifestStackNeed(const SparkNvrmManifestKernel *kernel)
{
	return kernel->cumulative_reported != 0u ? kernel->cumulative_bytes : kernel->stack_bytes;
}

uint32_t SparkNvrmManifestParameterEnd(const SparkNvrmManifestKernel *kernel)
{
	const SparkNvrmParameter *last = 0;
	if (kernel->parameter_count == 0u) {
		return 0u;
	}
	last = &kernel->parameters[kernel->parameter_count - 1u];
	return last->offset > UINT32_MAX - last->bytes ? UINT32_MAX : last->offset + last->bytes;
}

static int32_t ManifestParametersValid(const SparkNvrmManifestKernel *kernel)
{
	uint32_t end = 0u;
	for (uint32_t i = 0u; i < kernel->parameter_count; i++) {
		const SparkNvrmParameter *p = &kernel->parameters[i];
		if (p->align == 0u || (p->align & (p->align - 1u)) != 0u || p->bytes == 0u) {
			return 0;
		}
		if (p->offset % p->align != 0u || p->offset < end || p->offset > UINT32_MAX - p->bytes) {
			return 0;
		}
		end = p->offset + p->bytes;
	}
	return 1;
}

SparkStatus SparkNvrmManifestCheck(
	const SparkNvrmManifest *manifest,
	const uint8_t *blob,
	uint64_t bytes,
	const SparkNvrmCubin *cubin,
	const char *owner)
{
	char digest[SPARK_SHA256_HEX_BYTES];
	if (manifest == 0 || cubin == 0 || (blob == 0 && bytes != 0u)) {
		return ManifestRefuse(
			SPARK_STATUS_INVALID_ARGUMENT, owner, "", "needs a manifest, cubin and image");
	}
	if (bytes > (uint64_t)SIZE_MAX || SparkSha256Bytes(blob, (size_t)bytes, digest) != SPARK_STATUS_OK ||
		bytes != manifest->cubin_bytes || strcmp(digest, manifest->cubin_digest) != 0) {
		return ManifestRefuse(
			SPARK_STATUS_TARGET_MISMATCH, owner, "", "the manifest describes another cubin than the one loaded");
	}
	if (cubin->kernel_count != manifest->kernel_count) {
		return ManifestRefuse(
			SPARK_STATUS_TARGET_MISMATCH, owner, "", "the manifest and the cubin list different kernels");
	}
	for (uint32_t index = 0u; index < cubin->kernel_count; index++) {
		const SparkNvrmCubinKernel *kernel = &cubin->kernels[index];
		const SparkNvrmManifestKernel *reported = SparkNvrmManifestKernelNamed(manifest, kernel->name);
		if (reported == 0) {
			return ManifestRefuse(
				SPARK_STATUS_TARGET_MISMATCH,
				owner,
				kernel->name,
				"the cubin has a kernel the manifest does not list");
		}
		if (reported->registers != kernel->registers ||
			SparkNvrmManifestStackNeed(reported) != kernel->stack_bytes ||
			!ManifestParametersValid(reported) ||
			SparkNvrmManifestParameterEnd(reported) != kernel->parameter_bytes) {
			return ManifestRefuse(
				SPARK_STATUS_TARGET_MISMATCH,
				owner,
				kernel->name,
				"the compiler's registers, call-chain stack or parameter table disagree with the cubin");
		}
	}
	return SPARK_STATUS_OK;
}

void SparkNvrmManifestRelease(SparkNvrmManifest *manifest)
{
	uint32_t index;
	if (manifest == 0) {
		return;
	}
	if (manifest->kernels != 0) {
		for (index = 0u; index < manifest->kernel_count; index++) {
			manifest_free_ptr(manifest->kernels[index].parameters);
		}
	}
	manifest_free_ptr(manifest->kernels);
	memset(manifest, 0, sizeof(*manifest));
}
