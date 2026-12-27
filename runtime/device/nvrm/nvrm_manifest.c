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
		if ( manifest_status != SPARK_STATUS_OK ) \
			SPARK_FAIL(manifest_status); \
	} while (0)

static SparkStatus ManifestRefuse(SparkStatus code, const char *owner, const char *line, const char *what)
{
	char text[128];
	snprintf(text,sizeof(text),"kernel manifest line \"%.40s\": %s",line,what);
	const SparkStatus status = SparkDeviceRecordError(code,"library_load",owner,0,text);
	SPARK_FAIL(status);
}

static SparkStatus ManifestGrow(void **table, uint32_t *capacity, uint32_t count, size_t element, const char *owner)
{
	void *grown;
	uint32_t wanted;
	if ( count < *capacity ) return(SPARK_STATUS_OK);
	if ( count == UINT32_MAX || *capacity > UINT32_MAX / 2u )
		return(ManifestRefuse(SPARK_STATUS_CAPACITY_EXCEEDED,owner,"","out of host memory for the kernel manifest"));
	wanted = *capacity != 0u ? *capacity * 2u : MANIFEST_TABLE;
	if ( (element != 0u && (size_t)wanted > SIZE_MAX / element) || (grown = realloc(*table,(size_t)wanted * element)) == 0 )
		return(ManifestRefuse(SPARK_STATUS_CAPACITY_EXCEEDED,owner,"","out of host memory for the kernel manifest"));
	*table = grown; *capacity = wanted; return(SPARK_STATUS_OK);
}

static SparkStatus ManifestName(const char *line, const char *keyword, const char *owner, const char **name, size_t *length,
	char short_name[SPARK_NVRM_SHORT_NAME_BYTES])
{
	char symbol[MANIFEST_SYMBOL_BYTES + 1u];
	const char *at = line + strlen(keyword), *end = strchr(at,' ');
	if ( end == 0 || end == at )
		return(ManifestRefuse(SPARK_STATUS_PARSE_ERROR,owner,line,"the line needs a kernel name"));
	if ( (size_t)(end - at) > MANIFEST_SYMBOL_BYTES )
		return(ManifestRefuse(SPARK_STATUS_PARSE_ERROR,owner,line,"the kernel symbol is longer than a manifest takes"));
	memcpy(symbol,at,(size_t)(end - at)); symbol[end - at] = '\0';
	SparkNvrmShortName(symbol,short_name);
	*name = at; *length = (size_t)(end - at); return(SPARK_STATUS_OK);
}

static uint64_t ManifestNameHash(const char *name)
{
	uint64_t hash = UINT64_C(14695981039346656037);
	while ( *name != '\0' ) {
		hash ^= (uint64_t)(uint8_t)(*name++);
		hash *= UINT64_C(1099511628211);
	}
	return(hash);
}

static SparkStatus ManifestHashEnsure(SparkNvrmManifest *manifest, uint32_t needed_count, const char *owner)
{
	uint32_t new_size,mask,index,*slots;
	if ( manifest->name_hash_slots != 0 && (needed_count * 2u) <= (manifest->name_hash_mask + 1u) )
		return(SPARK_STATUS_OK);
	if ( needed_count > (UINT32_MAX / 4u) )
		return(ManifestRefuse(SPARK_STATUS_CAPACITY_EXCEEDED,owner,"","out of host memory for the kernel manifest"));
	new_size = 32u;
	while ( new_size < (needed_count * 2u) ) new_size *= 2u;
	slots = (uint32_t *)malloc((size_t)new_size * sizeof(*slots));
	if ( slots == 0 )
		return(ManifestRefuse(SPARK_STATUS_CAPACITY_EXCEEDED,owner,"","out of host memory for the kernel manifest"));
	memset(slots,0xff,(size_t)new_size * sizeof(*slots));
	mask = new_size - 1u;
	for (index = 0u; index < manifest->kernel_count; index++) {
		uint32_t bucket = (uint32_t)(ManifestNameHash(manifest->kernels[index].name) & mask);
		while ( slots[bucket] != UINT32_MAX ) bucket = (bucket + 1u) & mask;
		slots[bucket] = index;
	}
	free(manifest->name_hash_slots);
	manifest->name_hash_slots = slots;
	manifest->name_hash_mask = mask;
	return(SPARK_STATUS_OK);
}

static void ManifestHashInsert(SparkNvrmManifest *manifest, uint32_t kernel_index)
{
	uint32_t mask = manifest->name_hash_mask;
	uint32_t bucket = (uint32_t)(ManifestNameHash(manifest->kernels[kernel_index].name) & mask);
	while ( manifest->name_hash_slots[bucket] != UINT32_MAX ) bucket = (bucket + 1u) & mask;
	manifest->name_hash_slots[bucket] = kernel_index;
}

static SparkStatus ManifestKernel(SparkNvrmManifest *manifest, const char *line, const char *owner)
{
	SparkNvrmManifestKernel *kernel;
	char short_name[SPARK_NVRM_SHORT_NAME_BYTES],listed[SPARK_NVRM_SHORT_NAME_BYTES + 1u];
	const char *name = 0;
	size_t length = 0u;
	unsigned registers,barriers,stack,stores,loads,shared,cumulative = 0u;
	int consumed = 0,tail = 0,named = 0;
	uint32_t reported = 0u;
	MANIFEST_TRY(ManifestName(line,"kernel ",owner,&name,&length,short_name));
	if ( sscanf(name + length," short %65s%n",listed,&named) != 1 || strcmp(listed,short_name) != 0 )
		return(ManifestRefuse(SPARK_STATUS_PARSE_ERROR,owner,line,"a kernel line names its short name, which must be the runtime's for the symbol"));
	if ( strchr(name + length + named,'-') != 0 || sscanf(name + length + named," registers %u barriers %u stack %u spill_stores %u spill_loads %u smem %u%n",
		&registers,&barriers,&stack,&stores,&loads,&shared,&consumed) != 6 )
		return(ManifestRefuse(SPARK_STATUS_PARSE_ERROR,owner,line,"a kernel line needs its name and the compiler's seven numbers"));
	consumed += named;
	if ( name[length + (size_t)consumed] != '\0' ) {
		if ( sscanf(name + length + consumed," cumulative %u%n",&cumulative,&tail) != 1 || name[length + (size_t)consumed + (size_t)tail] != '\0' )
			return(ManifestRefuse(SPARK_STATUS_PARSE_ERROR,owner,line,"a kernel line ends with the compiler's cumulative stack or nothing"));
		if ( cumulative < stack )
			return(ManifestRefuse(SPARK_STATUS_PARSE_ERROR,owner,line,"a kernel's cumulative stack is below its own frame"));
		reported = 1u;
	}
	if ( SparkNvrmManifestKernelNamed(manifest,short_name) != 0 )
		return(ManifestRefuse(SPARK_STATUS_PARSE_ERROR,owner,line,"two kernels of the manifest share one short name"));
	MANIFEST_TRY(ManifestHashEnsure(manifest,manifest->kernel_count + 1u,owner));
	MANIFEST_TRY(ManifestGrow((void **)&manifest->kernels,&manifest->kernel_capacity,manifest->kernel_count,sizeof(*manifest->kernels),owner));
	kernel = &manifest->kernels[manifest->kernel_count];
	memset(kernel,0,sizeof(*kernel)); memcpy(kernel->name,short_name,sizeof(kernel->name));
	kernel->registers = registers; kernel->barriers = barriers; kernel->stack_bytes = stack;
	kernel->cumulative_bytes = cumulative; kernel->cumulative_reported = reported; kernel->shared_bytes = shared;
	ManifestHashInsert(manifest,manifest->kernel_count++);
	return(SPARK_STATUS_OK);
}

static SparkNvrmManifestKernel *ManifestCurrent(SparkNvrmManifest *manifest, const char *short_name)
{
	SparkNvrmManifestKernel *kernel = manifest->kernel_count != 0u ? &manifest->kernels[manifest->kernel_count - 1u] : 0;
	return(kernel != 0 && strcmp(kernel->name,short_name) == 0 ? kernel : 0);
}

static SparkStatus ManifestParameter(SparkNvrmManifest *manifest, const char *line, const char *owner)
{
	char short_name[SPARK_NVRM_SHORT_NAME_BYTES],kind[16];
	SparkNvrmManifestKernel *kernel;
	SparkNvrmParameter *parameter;
	const char *name = 0;
	size_t length = 0u;
	unsigned index,align,bytes,offset;
	int consumed = 0;
	MANIFEST_TRY(ManifestName(line,"param ",owner,&name,&length,short_name));
	if ( strchr(name + length,'-') != 0 || sscanf(name + length," %u %15s align %u bytes %u offset %u%n",&index,kind,&align,&bytes,&offset,&consumed) != 5 ||
		name[length + (size_t)consumed] != '\0' )
		return(ManifestRefuse(SPARK_STATUS_PARSE_ERROR,owner,line,"a parameter line needs its kernel, index, type, alignment, size and offset"));
	kernel = ManifestCurrent(manifest,short_name);
	if ( kernel == 0 || index != kernel->parameter_count )
		return(ManifestRefuse(SPARK_STATUS_PARSE_ERROR,owner,line,"parameters follow their kernel's line in declaration order"));
	if ( align == 0u || (align & (align - 1u)) != 0u || offset % align != 0u || bytes == 0u ||
		offset < SparkNvrmManifestParameterEnd(kernel) || offset > UINT32_MAX - bytes )
		return(ManifestRefuse(SPARK_STATUS_PARSE_ERROR,owner,line,"a parameter needs a power-of-two alignment, a size and an aligned offset past the one before"));
	MANIFEST_TRY(ManifestGrow((void **)&kernel->parameters,&kernel->parameter_capacity,kernel->parameter_count,sizeof(*kernel->parameters),owner));
	parameter = &kernel->parameters[kernel->parameter_count++];
	parameter->align = align; parameter->bytes = bytes; parameter->offset = offset;
	return(SPARK_STATUS_OK);
}

static int ManifestAxesBad(const char *tail, unsigned values[MANIFEST_AXES])
{
	if ( strchr(tail,'-') != 0 || sscanf(tail,"%u %u %u",&values[0],&values[1],&values[2]) < 1 || values[0] == 0u || values[1] == 0u || values[2] == 0u )
		return(1);
	return((uint64_t)values[0] * (uint64_t)values[1] > UINT32_MAX || (uint64_t)values[0] * (uint64_t)values[1] * (uint64_t)values[2] > UINT32_MAX ? 1 : 0);
}

static SparkStatus ManifestBound(SparkNvrmManifest *manifest, const char *line, const char *owner)
{
	char short_name[SPARK_NVRM_SHORT_NAME_BYTES],directive[32];
	SparkNvrmManifestKernel *kernel;
	const char *name = 0;
	size_t length = 0u;
	unsigned values[MANIFEST_AXES] = {1u, 1u, 1u};
	int consumed = 0;
	MANIFEST_TRY(ManifestName(line,"bound ",owner,&name,&length,short_name));
	if ( sscanf(name + length," %31s%n",directive,&consumed) != 1 || (kernel = ManifestCurrent(manifest,short_name)) == 0 )
		return(ManifestRefuse(SPARK_STATUS_PARSE_ERROR,owner,line,"a bound line follows its kernel's line"));
	if ( strcmp(directive,"maxntid") == 0 || strcmp(directive,"reqntid") == 0 ) {
		if ( ManifestAxesBad(name + length + consumed,values) != 0 )
			return(ManifestRefuse(SPARK_STATUS_PARSE_ERROR,owner,line,"a thread bound needs one to three nonzero sizes"));
		kernel->max_threads = values[0] * values[1] * values[2];
	} else if ( strcmp(directive,"reqnctapercluster") == 0 ) {
		if ( ManifestAxesBad(name + length + consumed,values) != 0 )
			return(ManifestRefuse(SPARK_STATUS_PARSE_ERROR,owner,line,"a cluster shape needs one to three nonzero sizes"));
		memcpy(kernel->cluster,values,sizeof(kernel->cluster));
		kernel->clustered = 1u;
	} else if ( strcmp(directive,"maxclusterrank") == 0 ) {
		if ( strchr(name + length + consumed,'-') != 0 || sscanf(name + length + consumed,"%u",&values[0]) != 1 || values[0] == 0u )
			return(ManifestRefuse(SPARK_STATUS_PARSE_ERROR,owner,line,"a cluster rank bound needs a nonzero size"));
		kernel->cluster_limit = values[0];
		kernel->clustered = 1u;
	} else if ( strcmp(directive,"explicitcluster") == 0 )
		kernel->clustered = 1u;
	else if ( strcmp(directive,"minnctapersm") != 0 && strcmp(directive,"maxnreg") != 0 )
		return(ManifestRefuse(SPARK_STATUS_PARSE_ERROR,owner,line,"the bound is not a PTX launch-bound or cluster directive"));
	return(SPARK_STATUS_OK);
}

static uint32_t ManifestStarts(const char *line, const char *prefix)
{
	return(strncmp(line,prefix,strlen(prefix)) == 0 ? 1u : 0u);
}

static SparkStatus ManifestLine(SparkNvrmManifest *manifest, const char *line, const char *owner)
{
	unsigned long long cubin_bytes = 0u;
	if ( line[0] == '\0' || ManifestStarts(line,"nvcc ") || ManifestStarts(line,"flags ") || ManifestStarts(line,"source ") )
		return(SPARK_STATUS_OK);
	if ( ManifestStarts(line,"cubin ") ) {
		if ( sscanf(line,"cubin %64s %llu",manifest->cubin_digest,&cubin_bytes) != 2 || strlen(manifest->cubin_digest) != SPARK_NVRM_MANIFEST_DIGEST_BYTES - 1u )
			return(ManifestRefuse(SPARK_STATUS_PARSE_ERROR,owner,line,"the cubin line needs its sha256 and size"));
		manifest->cubin_bytes = cubin_bytes;
		return(SPARK_STATUS_OK);
	}
	if ( ManifestStarts(line,"kernel ") ) return(ManifestKernel(manifest,line,owner));
	if ( ManifestStarts(line,"param ") ) return(ManifestParameter(manifest,line,owner));
	if ( ManifestStarts(line,"bound ") ) return(ManifestBound(manifest,line,owner));
	return(ManifestRefuse(SPARK_STATUS_PARSE_ERROR,owner,line,"the line is not part of a kernel manifest"));
}

SparkStatus SparkNvrmManifestParse(const char *text, uint64_t bytes, const char *owner, SparkNvrmManifest *manifest)
{
	char line[MANIFEST_LINE_BYTES];
	uint64_t at = 0u;
	memset(manifest,0,sizeof(*manifest));
	while ( at < bytes ) {
		uint64_t end = at;
		SparkStatus status;
		while ( end < bytes && text[end] != '\n' ) end++;
		if ( end - at >= sizeof(line) )
			status = ManifestRefuse(SPARK_STATUS_PARSE_ERROR,owner,text + at,"the line is longer than a kernel manifest line can be");
		else {
			memcpy(line,text + at,(size_t)(end - at)); line[end - at] = '\0';
			status = ManifestLine(manifest,line,owner);
		}
		if ( status != SPARK_STATUS_OK ) { SparkNvrmManifestRelease(manifest); SPARK_FAIL(status); }
		at = end + 1u;
	}
	if ( manifest->cubin_digest[0] == '\0' || manifest->kernel_count == 0u ) {
		const SparkStatus status = ManifestRefuse(SPARK_STATUS_PARSE_ERROR,owner,"","a kernel manifest names its cubin and at least one kernel");
		SparkNvrmManifestRelease(manifest); SPARK_FAIL(status);
	}
	return(SPARK_STATUS_OK);
}

const SparkNvrmManifestKernel *SparkNvrmManifestKernelNamed(const SparkNvrmManifest *manifest, const char *name)
{
	char short_name[SPARK_NVRM_SHORT_NAME_BYTES];
	SparkNvrmShortName(name,short_name);
	if ( manifest->name_hash_slots != 0 ) {
		uint32_t mask = manifest->name_hash_mask;
		uint32_t bucket = (uint32_t)(ManifestNameHash(short_name) & mask);
		while ( manifest->name_hash_slots[bucket] != UINT32_MAX ) {
			const SparkNvrmManifestKernel *kernel = &manifest->kernels[manifest->name_hash_slots[bucket]];
			if ( strcmp(kernel->name,short_name) == 0 ) return(kernel);
			bucket = (bucket + 1u) & mask;
		}
		return(0);
	}
	for (uint32_t index = 0u; index < manifest->kernel_count; index++)
		if ( strcmp(manifest->kernels[index].name,short_name) == 0 ) return(&manifest->kernels[index]);
	return(0);
}

uint32_t SparkNvrmManifestStackNeed(const SparkNvrmManifestKernel *kernel)
{ return(kernel->cumulative_reported != 0u ? kernel->cumulative_bytes : kernel->stack_bytes); }

uint32_t SparkNvrmManifestParameterEnd(const SparkNvrmManifestKernel *kernel)
{
	const SparkNvrmParameter *last = kernel->parameter_count != 0u ? &kernel->parameters[kernel->parameter_count - 1u] : 0;
	return(last == 0 ? 0u : (last->offset > UINT32_MAX - last->bytes ? UINT32_MAX : last->offset + last->bytes));
}

static int ManifestParametersValid(const SparkNvrmManifestKernel *kernel)
{
	uint32_t end = 0u;
	for (uint32_t i = 0u; i < kernel->parameter_count; i++) {
		const SparkNvrmParameter *p = &kernel->parameters[i];
		if ( p->align == 0u || (p->align & (p->align - 1u)) != 0u || p->bytes == 0u || p->offset % p->align != 0u || p->offset < end || p->offset > UINT32_MAX - p->bytes )
			return(0);
		end = p->offset + p->bytes;
	}
	return(1);
}

SparkStatus SparkNvrmManifestCheck(const SparkNvrmManifest *manifest, const uint8_t *blob, uint64_t bytes, const SparkNvrmCubin *cubin, const char *owner)
{
	char digest[SPARK_SHA256_HEX_BYTES];
	if ( bytes > (uint64_t)SIZE_MAX || SparkSha256Bytes(blob,(size_t)bytes,digest) != SPARK_STATUS_OK || bytes != manifest->cubin_bytes ||
		strcmp(digest,manifest->cubin_digest) != 0 )
		return(ManifestRefuse(SPARK_STATUS_TARGET_MISMATCH,owner,"","the manifest describes another cubin than the one loaded"));
	if ( cubin->kernel_count != manifest->kernel_count )
		return(ManifestRefuse(SPARK_STATUS_TARGET_MISMATCH,owner,"","the manifest and the cubin list different kernels"));
	for (uint32_t index = 0u; index < cubin->kernel_count; index++) {
		const SparkNvrmCubinKernel *kernel = &cubin->kernels[index];
		const SparkNvrmManifestKernel *reported = SparkNvrmManifestKernelNamed(manifest,kernel->name);
		if ( reported == 0 )
			return(ManifestRefuse(SPARK_STATUS_TARGET_MISMATCH,owner,kernel->name,"the cubin has a kernel the manifest does not list"));
		if ( reported->registers != kernel->registers || SparkNvrmManifestStackNeed(reported) != kernel->stack_bytes || !ManifestParametersValid(reported) ||
			SparkNvrmManifestParameterEnd(reported) != kernel->parameter_bytes )
			return(ManifestRefuse(SPARK_STATUS_TARGET_MISMATCH,owner,kernel->name,
				"the compiler's registers, call-chain stack or parameter table disagree with the cubin"));
	}
	return(SPARK_STATUS_OK);
}

void SparkNvrmManifestRelease(SparkNvrmManifest *manifest)
{
	uint32_t index;
	for (index = 0u; index < manifest->kernel_count; index++)
		free(manifest->kernels[index].parameters);
	free(manifest->kernels);
	free(manifest->name_hash_slots);
	memset(manifest,0,sizeof(*manifest));
}
