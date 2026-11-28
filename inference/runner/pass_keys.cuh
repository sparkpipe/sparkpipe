#pragma once

#include "runtime/launch.h"
#include "inference/runner/allreduce_skl2.h"
#include "sparkpipe/spark_tp_device_collective.h"
#include "inference/kernels/kv_shard.cuh"
#include "sparkpipe/spark_gpu.h"

typedef void (*LmPassCollective)(void *context, void *stream, uint32_t operation, uint32_t rows, uint32_t row_elements, const void *send, void *receive);

struct LmPassKeys
{
	LmKvShardView store;
	const uint32_t *store_sequence_of_row;
	const uint32_t *pass_positions;
	uint32_t pass_tokens;
	uint32_t first_key;
	const uint32_t *older_sequence;
	const uint32_t *older_offset;
	const uint32_t *older_context;
	uint8_t *older_send;
	uint8_t *older_receive;
	uint64_t older_capacity;
	LmPassCollective collective;
	void *context;
};

template<class Geometry, uint32_t THREADS>
static int32_t LmPassKeysGather(const LmPassKeys *x, uint8_t *latent_keys, SparkGpuStream stream)
{
	static_assert(Geometry::kSlotBytes % 16u == 0u, "a key moves as whole 16-byte words");
	const uint32_t degree = x->store.shard.degree;
	uint32_t older_rows, chunk_rows, first_local;
	if ( degree == 0u )
		return(LM_LAUNCH_OK);
	if ( x->store_sequence_of_row == 0 )
		return(LM_LAUNCH_ERR_SHAPE);
	if ( LmKvShardStoreLaunch<Geometry,THREADS>(
			x->store,(const uint16_t *)(latent_keys + (uint64_t)x->first_key * Geometry::kSlotBytes),x->store_sequence_of_row,x->pass_positions,x->pass_tokens,
			Geometry::kSlotBytes / 2u,stream) != SPARK_GPU_SUCCESS )
		return(LM_LAUNCH_ERR_LAUNCH);
	if ( x->first_key == 0u )
		return(LM_LAUNCH_OK);
	older_rows = SparkKvShardGatherKeys(x->store.shard,x->first_key);
	chunk_rows = (uint32_t)(x->older_capacity / ((uint64_t)degree * Geometry::kSlotBytes));
	chunk_rows = chunk_rows < older_rows ? chunk_rows : older_rows;
	if ( x->older_sequence == 0 || x->older_offset == 0 || x->older_context == 0 || x->older_send == 0 || x->older_receive == 0 || chunk_rows == 0u )
		return(LM_LAUNCH_ERR_SHAPE);
	for (first_local = 0u; first_local < older_rows; first_local += chunk_rows)
	{
		const uint32_t count = older_rows - first_local < chunk_rows ? older_rows - first_local : chunk_rows;
		if ( LmKvShardGatherPackRangeLaunch<Geometry,THREADS>(x->store,x->older_sequence,x->older_offset,x->older_context,1u,first_local,first_local + count,
				x->older_send - (uint64_t)first_local * Geometry::kSlotBytes,stream) != SPARK_GPU_SUCCESS )
			return(LM_LAUNCH_ERR_LAUNCH);
		x->collective(x->context,(void *)(uintptr_t)stream,SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,count,Geometry::kSlotBytes / 2u,x->older_send,x->older_receive);
		if ( SparkTpAllReduceSkl2Launch(ALLREDUCESKL2_runner_pass_older_keys_u128, dim3(LM_KV_SHARD_UNPACK_BLOCKS, degree, 1u), 256u, stream,
				(uint32_t)degree, (uint32_t)x->store.shard.grain, (uint32_t)Geometry::kSlotBytes, (const uint8_t *)x->older_receive,
				(uint32_t)first_local, (uint32_t)count, (uint32_t)x->first_key, latent_keys) != SPARK_GPU_SUCCESS )
			return(LM_LAUNCH_ERR_LAUNCH);
	}
	return(LM_LAUNCH_OK);
}
