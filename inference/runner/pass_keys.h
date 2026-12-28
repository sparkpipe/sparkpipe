#ifndef SPARKPIPE_INFERENCE_RUNNER_PASS_KEYS_H
#define SPARKPIPE_INFERENCE_RUNNER_PASS_KEYS_H

#include "runtime/launch.h"
#include "inference/runner/allreduce_skl2.h"
#include "inference/runner/pass_prefill_round.h"
#include "sparkpipe/spark_tp_device_collective.h"
#include "inference/kernels/kv_shard.h"
#include "sparkpipe/spark_gpu.h"

typedef void (*LmPassCollective)(void *context, const LmPassRoundReq *req);

typedef struct LmPassKeys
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
} LmPassKeys;

typedef struct LmPassKeysLayout
{
	size_t slot_bytes;
	uint32_t page_slots;
	size_t page_bytes;
} LmPassKeysLayout;

static inline int32_t LmPassKeysOlderReady(const LmPassKeys *x, uint32_t chunk_rows)
{
	if ( x->older_sequence == 0 || x->older_offset == 0 || x->older_context == 0 )
		return(0);
	if ( x->older_send == 0 || x->older_receive == 0 || x->collective == 0 )
		return(0);
	return(chunk_rows != 0u ? 1 : 0);
}

static inline int32_t LmPassKeysGatherChunk(
	const LmPassKeysLayout *ly, const LmPassKeys *x, uint32_t first_local,
	uint32_t count, SparkGpuStream stream)
{
	LmPassRoundReq req;
	if ( LmKvShardGatherPackRangeBaseLaunchC(
			x->store, x->older_sequence, x->older_offset, x->older_context, 1u,
			first_local, first_local + count, first_local, count, x->older_send,
			ly->page_slots, ly->page_bytes, ly->slot_bytes, stream) != SPARK_GPU_SUCCESS )
		return(LM_LAUNCH_ERR_LAUNCH);
	req.stream = (void *)(uintptr_t)stream;
	req.op = SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER;
	req.rows = count;
	req.row_elements = ly->slot_bytes / 2u;
	req.send = x->older_send;
	req.receive = x->older_receive;
	x->collective(x->context, &req);
	return(LM_LAUNCH_OK);
}

static inline int32_t LmPassKeysGatherOlder(
	const LmPassKeysLayout *ly, const LmPassKeys *x,
	uint8_t *latent_keys, SparkGpuStream stream)
{
	const uint32_t degree = x->store.shard.degree;
	const uint32_t older_rows = SparkKvShardGatherKeys(x->store.shard, x->first_key);
	uint32_t chunk_rows = (uint32_t)(x->older_capacity / ((uint64_t)degree * ly->slot_bytes));
	uint32_t first_local;
	chunk_rows = chunk_rows < older_rows ? chunk_rows : older_rows;
	if ( LmPassKeysOlderReady(x, chunk_rows) == 0 )
		return(LM_LAUNCH_ERR_SHAPE);
	for ( first_local = 0u; first_local < older_rows; first_local += chunk_rows )
	{
		const uint32_t rem = older_rows - first_local;
		const uint32_t count = rem < chunk_rows ? rem : chunk_rows;
		if ( LmPassKeysGatherChunk(ly, x, first_local, count, stream) != LM_LAUNCH_OK )
			return(LM_LAUNCH_ERR_LAUNCH);
		if ( AllReduceSkl2_runner_pass_older_keys_u128(
				LM_KV_SHARD_UNPACK_BLOCKS, degree, 1u, 0u, 1u, stream, degree,
				x->store.shard.grain, ly->slot_bytes, x->older_receive,
				first_local, count, x->first_key, latent_keys) != SPARK_GPU_SUCCESS )
			return(LM_LAUNCH_ERR_LAUNCH);
	}
	return(LM_LAUNCH_OK);
}

static inline int32_t LmPassKeysGatherExec(
	const LmPassKeysLayout *ly, const LmPassKeys *x,
	uint8_t *latent_keys, SparkGpuStream stream)
{
	const uint32_t degree = x->store.shard.degree;
	const uint16_t *src;
	if ( (ly->slot_bytes % 16u) != 0u )
		return(LM_LAUNCH_ERR_SHAPE);
	if ( degree == 0u )
		return(LM_LAUNCH_OK);
	if ( x->store_sequence_of_row == 0 )
		return(LM_LAUNCH_ERR_SHAPE);
	src = (const uint16_t *)(latent_keys + (uint64_t)x->first_key * ly->slot_bytes);
	if ( LmKvShardStoreLaunchC(
			x->store, src, x->store_sequence_of_row, x->pass_positions, x->pass_tokens,
			ly->slot_bytes / 2u, ly->page_slots, ly->page_bytes, ly->slot_bytes, stream) != SPARK_GPU_SUCCESS )
		return(LM_LAUNCH_ERR_LAUNCH);
	if ( x->first_key == 0u )
		return(LM_LAUNCH_OK);
	return(LmPassKeysGatherOlder(ly, x, latent_keys, stream));
}

#define LmPassKeysGatherC(slot_bytes, page_slots, page_bytes, x, latent_keys, stream) \
	LmPassKeysGatherExec( \
		&(const LmPassKeysLayout){(slot_bytes), (page_slots), (page_bytes)}, \
		(x), (latent_keys), (stream))

#endif
