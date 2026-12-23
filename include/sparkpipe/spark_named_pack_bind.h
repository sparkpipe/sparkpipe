#ifndef SPARKPIPE_SPARK_NAMED_PACK_BIND_H
#define SPARKPIPE_SPARK_NAMED_PACK_BIND_H

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_named_pack.h"
#include "sparkpipe/spark_weightd_lazy_pack.h"

typedef struct SparkNamedPackKey {
	const char *tag;
	const char *name;
	const char *kind;
} SparkNamedPackKey;

typedef struct SparkNamedPackRange {
	uint64_t *offset;
	uint64_t *bytes;
	uint32_t *rows;
} SparkNamedPackRange;

static inline SparkStatus SparkNamedPackTensorRange(const SparkNamedPack *pack, SparkNamedPackKey key,
	SparkNamedPackRange out)
{
	SparkNamedPackEntry entry;
	if ( SparkNamedPackEntryLoad(pack,key.name,&entry) != SPARK_STATUS_OK || strcmp(entry.kind,key.kind) != 0 ||
	    entry.shape_count < 1u ) {
		fprintf(stderr,"%s: pack tensor %s missing or not %s\n",key.tag,key.name,key.kind);
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	*out.offset = pack->payload_base + entry.payload_offset;
	*out.bytes = entry.bytes;
	if ( out.rows != 0 )
		*out.rows = entry.shape[0];
	return(SPARK_STATUS_OK);
}

static inline SparkStatus SparkNamedPackBindSized(const SparkNamedPack *pack, SparkWeightdLazyPack *lazy_pack,
	SparkNamedPackKey key, uint64_t expected_bytes, const void **bound)
{
	uint64_t offset,bytes;
	const void *slice = 0;
	SparkNamedPackRange range = {&offset,&bytes,0};
	if ( SparkNamedPackTensorRange(pack,key,range) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( expected_bytes == 0u || bytes != expected_bytes ) {
		fprintf(stderr,"%s: pack tensor %s is %" PRIu64 " bytes, the stage geometry needs %" PRIu64 "\n",
		    key.tag,key.name,(uint64_t)bytes,(uint64_t)expected_bytes);
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	if ( SparkWeightdLazyPackSlice(lazy_pack,offset,bytes,&slice) != SPARK_STATUS_OK || slice == 0 ) {
		fprintf(stderr,"%s: weightd has no resident bytes for %s\n",key.tag,key.name);
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	*bound = slice;
	return(SPARK_STATUS_OK);
}

#endif
