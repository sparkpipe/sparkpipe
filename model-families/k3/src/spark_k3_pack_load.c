#include "sparkpipe/spark_k3_pack_load.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_named_pack.h"

#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

struct SparkK3PackPrivate
{
	SparkNamedPack named;
};

static SparkStatus K3PackConfig(const SparkNamedPack *named, SparkK3PackConfig *config)
{
	static const char *const names[19] =
	{
		"hidden","layers","first_layer","total_layers","experts","top_k",
		"latent","intermediate","group","vocab","kda_heads","kda_head",
		"heads","kv_lora","rope","v_head","nope","shared","q_lora"
	};
	uint32_t *dst = &config->hidden;
	for ( uint32_t i = 0u; i < 19u; i++ )
	{
		if ( SparkNamedPackConfigU32(named, names[i], &dst[i]) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkK3PackOpen(const char *path, SparkK3Pack *pack)
{
	void *mem;
	SparkNamedPack *np;
	SparkStatus status;
	if ( !pack || !path )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(pack, 0, sizeof(*pack));
	mem = mmap(0, sizeof(*pack->private_state), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if ( mem == MAP_FAILED )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	pack->private_state = mem;
	np = &pack->private_state->named;
	status = SparkNamedPackOpen(path, SPARK_K3_PACK_MAGIC, SPARK_K3_PACK_FORMAT_VERSION, SPARK_K3_PACK_ALIGNMENT, np);
	if ( status == SPARK_STATUS_OK )
		status = K3PackConfig(np, &pack->config);
	if ( status != SPARK_STATUS_OK )
	{
		SparkK3PackClose(pack);
		SPARK_RETURN(status);
	}
	pack->file_bytes = np->file_bytes;
	pack->payload_base = np->payload_base;
	pack->version = np->version;
	return SPARK_STATUS_OK;
}

void SparkK3PackClose(SparkK3Pack *pack)
{
	if ( !pack || !pack->private_state )
		return;
	SparkNamedPackClose(&pack->private_state->named);
	munmap(pack->private_state, sizeof(*pack->private_state));
	pack->private_state = 0;
}

SparkStatus SparkK3Entry(SparkK3Pack *pack, const char *name, SparkK3PackEntry *entry)
{
	SparkNamedPackEntry named;
	SparkStatus status;
	if ( !pack || !pack->private_state || !name || !entry )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(entry, 0, sizeof(*entry));
	snprintf(entry->name, sizeof(entry->name), "%s", name);
	status = SparkNamedPackEntryLoad(&pack->private_state->named, name, &named);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( !strcmp(named.kind, "bf16") )
		entry->kind = SPARK_K3_PACK_KIND_BF16;
	else if ( !strcmp(named.kind, "f32") )
		entry->kind = SPARK_K3_PACK_KIND_F32;
	else if ( !strcmp(named.kind, "mxfp4_ws_interleaved_v1") )
		entry->kind = SPARK_K3_PACK_KIND_MXFP4_WS_INTERLEAVED_V1;
	else
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	entry->payload_offset = named.payload_offset;
	entry->bytes = named.bytes;
	entry->shape_count = named.shape_count;
	memcpy(entry->shape, named.shape, sizeof(entry->shape));
	return SPARK_STATUS_OK;
}

SparkStatus SparkK3TileK(SparkK3Pack *pack, const char *name, uint32_t *tile_k)
{
	if ( !pack || !pack->private_state || !name || !tile_k )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SparkNamedPackTensorFieldU32(&pack->private_state->named, name, "interleave", "tile_k", tile_k);
}
