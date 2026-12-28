#pragma once

#include <stdint.h>

#include "sparkpipe/spark_status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_K3_PACK_MAGIC 0x4B33504Bu
#define SPARK_K3_PACK_FORMAT_VERSION 2u
#define SPARK_K3_PACK_ALIGNMENT 128u
#define SPARK_K3_PACK_MAX_NAME_BYTES 96u

#define SPARK_K3_PACK_KIND_BF16 0u
#define SPARK_K3_PACK_KIND_F32 1u
#define SPARK_K3_PACK_KIND_MXFP4_WS_INTERLEAVED_V1 2u

typedef struct SparkK3PackEntry
{
	char name[SPARK_K3_PACK_MAX_NAME_BYTES];
	uint64_t payload_offset,bytes;
	uint32_t kind,shape_count,shape[4];
} SparkK3PackEntry;

typedef struct SparkK3PackConfig
{
	uint32_t hidden,layers,first_layer;
	uint32_t total_layers,experts,top_k;
	uint32_t latent,intermediate,group;
	uint32_t vocab,kda_heads,kda_head;
	uint32_t heads,kv_lora,rope;
	uint32_t v_head,nope,shared,q_lora;
} SparkK3PackConfig;

typedef struct SparkK3Pack
{
	uint64_t file_bytes,payload_base;
	uint32_t version;
	SparkK3PackConfig config;
	struct SparkK3PackPrivate *private_state;
} SparkK3Pack;

SparkStatus SparkK3PackOpen(const char *path, SparkK3Pack *pack);
void SparkK3PackClose(SparkK3Pack *pack);
SparkStatus SparkK3Entry(SparkK3Pack *pack, const char *name, SparkK3PackEntry *entry);
SparkStatus SparkK3TileK(SparkK3Pack *pack, const char *name, uint32_t *tile_k);
#define SparkK3PackLoadEntry SparkK3Entry
#define SparkK3PackLoadInterleaveTileK SparkK3TileK

#ifdef __cplusplus
}
#endif
