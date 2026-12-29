#ifndef K3_STREAMED_MLA_HELPERS_H
#define K3_STREAMED_MLA_HELPERS_H

typedef struct K3MlaNodeCtx
{
	uint32_t heads;
	K3LayerBuffers *b;
	const K3LayerWeights *shards;
	uint32_t shard_count;
	const K3StreamedMlaExchange *x;
	uint16_t *partial;
	const K3StreamedJoin *join;
	uint32_t boundary;
	uint32_t rows;
	uint32_t mps;
	SparkGpuStream s;
	uint64_t key_pitch;
	uint64_t ve;
	uint64_t record;
	uint32_t groups;
	uint32_t indexed;
	uint64_t key_count;
	uint64_t stride;
	uint64_t block;
	uint64_t blocks;
	uint32_t sparse;
} K3MlaNodeCtx;

static inline int32_t K3MlaPtrsOk(const K3MlaNodeCtx *c)
{
	const K3StreamedMlaExchange *x = c->x;
	const K3StreamedJoin *j = c->join;
	if ( c->shards == 0 || x == 0 || x->collective == 0 ) return LM_LAUNCH_ERR_SHAPE;
	if ( c->partial == 0 || j == 0 || j->weight == 0 || j->activation == 0 ) return LM_LAUNCH_ERR_SHAPE;
	if ( x->q_latents == 0 || x->latent_keys == 0 || x->query == 0 || x->expanded == 0 )
		return LM_LAUNCH_ERR_SHAPE;
	if ( x->partials == 0 || x->merged == 0 || x->value_send == 0 || x->values == 0 )
		return LM_LAUNCH_ERR_SHAPE;
	if ( x->pass_positions == 0 || x->pass_sequence_of_row == 0 || x->pass_row_offset == 0 )
		return LM_LAUNCH_ERR_SHAPE;
	if ( x->pass_tile_prefix == 0 || x->key_offset == 0 || x->key_context == 0 )
		return LM_LAUNCH_ERR_SHAPE;
	if ( c->shards[x->node].mla_kv_b_key_full_weight == 0 ||
		c->shards[x->node].mla_kv_b_value_full_weight == 0 )
		return LM_LAUNCH_ERR_SHAPE;
	return LM_LAUNCH_OK;
}

static inline int32_t K3MlaHelpOk(const K3MlaNodeCtx *c)
{
	const K3StreamedMlaExchange *x = c->x;
	uint32_t a;
	uint32_t n;
	for ( a = 0u; a < x->nodes; a++ )
		for ( n = 0u; n < x->nodes; n++ )
			if ( K3StreamedMlaHelp(x, a, n) > c->rows )
				return LM_LAUNCH_ERR_SHAPE;
	return LM_LAUNCH_OK;
}

static inline int32_t K3MlaShapeOk(const K3MlaNodeCtx *c)
{
	const K3StreamedMlaExchange *x = c->x;
	const K3StreamedJoin *j = c->join;
	if ( x->nodes == 0u || x->node >= x->nodes || c->rows == 0u )
		return LM_LAUNCH_ERR_SHAPE;
	if ( c->shard_count * c->heads != K3_MLA_HEADS || c->shard_count % x->nodes != 0u )
		return LM_LAUNCH_ERR_SHAPE;
	if ( j->weight_capacity < (uint64_t)K3_HIDDEN * K3_MLA_HEADS * K3_V_HEAD_DIM ||
		j->activation_capacity < (uint64_t)c->rows * K3_MLA_HEADS * K3_V_HEAD_DIM )
		return LM_LAUNCH_ERR_SHAPE;
	if ( c->b->tp_sharded == 0u || c->b->kv_shard.degree != 1u )
		return LM_LAUNCH_ERR_SHAPE;
	if ( (uint64_t)c->rows * x->nodes != x->pass_rows || x->pass_tokens == 0u ||
		x->pass_tokens > x->pass_rows )
		return LM_LAUNCH_ERR_SHAPE;
	if ( (uint64_t)x->first_key + x->pass_rows > x->key_capacity )
		return LM_LAUNCH_ERR_SHAPE;
	if ( (x->expanded_keys != 0u && c->block > x->expanded_keys) ||
		(c->blocks > 1u && x->running == 0) )
		return LM_LAUNCH_ERR_SHAPE;
	return K3MlaHelpOk(c);
}

static inline int32_t K3MlaPrepSparse(const K3MlaNodeCtx *c)
{
	const K3StreamedMlaExchange *x = c->x;
	int32_t st;
	if ( x->own_marks != 0 && SparkGpuEventRecord(x->own_marks[0], c->s) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	st = K3StreamMlaSparse(c->heads, c->b, c->shards, c->shard_count, x, c->rows,
		(uint32_t)c->key_count, c->mps, c->s);
	if ( st == LM_LAUNCH_OK && x->own_marks != 0 &&
		SparkGpuEventRecord(x->own_marks[1], c->s) != SPARK_GPU_SUCCESS )
		st = LM_LAUNCH_ERR_LAUNCH;
	return st;
}

static inline int32_t K3MlaPrep(const K3MlaNodeCtx *c)
{
	const K3StreamedMlaExchange *x = c->x;
	const LmPassKeys pkeys = {
		x->store, x->store_sequence_of_row, x->pass_positions, x->pass_tokens, x->first_key,
		x->older_sequence, x->older_offset, x->older_context, x->older_send, x->older_receive,
		x->older_capacity, x->collective, x->context
	};
	int32_t st;
	K3BindLayer(&c->shards[0], c->b);
	st = K3LayerMlaDownC(c->b, c->rows, c->mps, c->s);
	if ( st == LM_LAUNCH_OK )
		st = K3RmsNorm(c->b->latent_bf16, c->b->mla_q_norm_weight, c->b->latent_bf16, c->rows,
			K3_Q_LORA_RANK, K3_Q_LORA_RANK, K3_LORA_RMS_EPSILON, c->s);
	if ( st == LM_LAUNCH_OK )
		st = K3RmsNorm(c->b->kv_slot_bf16, c->b->mla_kv_a_norm_weight, c->b->kv_slot_bf16, c->rows,
			K3_KV_LORA_RANK, K3_MLA_KV_A_DIM, K3_LORA_RMS_EPSILON, c->s);
	if ( st != LM_LAUNCH_OK ) return st;
	K3_COLL(x, c->s, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		c->rows, K3_Q_LORA_RANK, c->b->latent_bf16, x->q_latents);
	K3_COLL(x, c->s, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		c->rows, K3_GLOBAL_KV_SLOT_BYTES / 2u, c->b->kv_slot_bf16,
		x->latent_keys + (uint64_t)x->first_key * K3_GLOBAL_KV_SLOT_BYTES);
	st = LmPassKeysGatherC(K3_GLOBAL_KV_SLOT_BYTES, K3_GLOBAL_KV_PAGE_SLOTS, K3_GLOBAL_KV_PAGE_BYTES,
		&pkeys, x->latent_keys, c->s);
	if ( st == LM_LAUNCH_OK && c->indexed != 0u )
		st = K3StreamIdxKeys(c->b, x, c->rows, c->mps, c->s);
	if ( st == LM_LAUNCH_OK && c->sparse != 0u )
		st = K3StreamIdxSelect(c->b, x, c->rows, (uint32_t)c->key_count, c->mps, c->s);
	if ( st != LM_LAUNCH_OK || c->sparse == 0u ) return st;
	return K3MlaPrepSparse(c);
}

static inline int32_t K3MlaOwnBlk(const K3MlaNodeCtx *c, uint32_t sh, uint64_t kf)
{
	const K3StreamedMlaExchange *x = c->x;
	const uint32_t keys = (uint32_t)(c->key_count - kf < c->block ? c->key_count - kf : c->block);
	int32_t st = K3StreamedExpandLatent(x->latent_keys + kf * K3_GLOBAL_KV_SLOT_BYTES, keys,
		&c->shards[x->node], sh, c->heads, x->expanded, c->s);
	uint32_t n;
	for ( n = 0u; n < x->nodes && st == LM_LAUNCH_OK; n++ )
	{
		const uint64_t first = (uint64_t)n * c->rows;
		const uint64_t count = x->help != 0 ? c->rows - K3StreamedMlaHelp(x, x->node, n) : x->pass_rows;
		if ( count != 0u && K3AttnPartial(x->query + first * c->heads * K3_MHA_QK,
			c->heads, x->pass_positions + first, (uint32_t)count, (const uint16_t *)x->expanded,
			c->key_pitch, (uint32_t)kf, keys, K3_MLA_QK_SCALE, x->partials + first * c->record,
			c->stride, c->s) != SPARK_GPU_SUCCESS )
			st = LM_LAUNCH_ERR_LAUNCH;
		if ( x->help == 0 ) break;
	}
	if ( st == LM_LAUNCH_OK && c->blocks > 1u && K3Skl2_k3_streamed_fold_records_256(x->pass_rows, 1u, 1u,
		0u, 1u, c->s, x->running, x->partials, c->heads, x->pass_rows, kf == 0u ? 1u : 0u,
		(uint32_t)K3_V_HEAD_DIM, (uint32_t)c->record) != SPARK_GPU_SUCCESS )
		st = LM_LAUNCH_ERR_LAUNCH;
	return st;
}

static inline int32_t K3MlaOwnShard(const K3MlaNodeCtx *c, uint32_t sh)
{
	const K3StreamedMlaExchange *x = c->x;
	const bool is_last = sh + x->nodes >= c->shard_count;
	int32_t st = LM_LAUNCH_OK;
	uint64_t kf;
	K3BindLayer(&c->shards[sh], c->b);
	c->b->tp_rank = sh;
	if ( sh == x->node && x->own_marks != 0 &&
		SparkGpuEventRecord(x->own_marks[0], c->s) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	st = K3ProjectC(c->b, x->q_latents, c->b->mla_q_b_weight, 0, x->query, x->pass_rows,
		K3_Q_LORA_RANK, c->heads * K3_MHA_QK, c->mps, c->s);
	for ( kf = 0u; kf < c->key_count && st == LM_LAUNCH_OK; kf += c->block )
		st = K3MlaOwnBlk(c, sh, kf);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( LmGqaShardMergeLaunchC(K3_V_HEAD_DIM, c->blocks > 1u ? x->running : x->partials, c->stride,
		1u, c->heads, 0u, x->merged, x->pass_rows, c->s, 0) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	if ( SparkGpuMemcpy2DAsync(x->value_send + (uint64_t)(sh / x->nodes) * c->rows * c->ve,
		(size_t)c->groups * c->rows * c->ve * sizeof(uint16_t), x->merged,
		(size_t)c->rows * c->ve * sizeof(uint16_t), (size_t)c->rows * c->ve * sizeof(uint16_t),
		x->nodes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, c->s) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	if ( is_last && x->own_marks != 0 &&
		SparkGpuEventRecord(x->own_marks[1], c->s) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	return LM_LAUNCH_OK;
}

static inline int32_t K3MlaOwn(const K3MlaNodeCtx *c)
{
	const K3StreamedMlaExchange *x = c->x;
	const uint32_t *const own_row_offset = c->b->dense_row_offset;
	uint32_t *const own_tile_prefix = c->b->dense_tile_prefix;
	int32_t st = LM_LAUNCH_OK;
	uint32_t sh;
	c->b->dense_row_offset = x->pass_row_offset;
	c->b->dense_tile_prefix = x->pass_tile_prefix;
	for ( sh = x->node; c->sparse == 0u && sh < c->shard_count && st == LM_LAUNCH_OK; sh += x->nodes )
		st = K3MlaOwnShard(c, sh);
	c->b->dense_row_offset = own_row_offset;
	c->b->dense_tile_prefix = own_tile_prefix;
	return st;
}

static inline int32_t K3MlaHelpBlk(const K3MlaNodeCtx *c, uint32_t sh, uint32_t help, uint64_t kf)
{
	const K3StreamedMlaExchange *x = c->x;
	const uint64_t first = (uint64_t)x->node * c->rows + c->rows - help;
	const uint64_t take_keys = first + help + x->first_key < c->key_count
		? first + help + x->first_key : c->key_count;
	const uint64_t take_stride = (uint64_t)help * c->record;
	const uint32_t keys = (uint32_t)(take_keys - kf < c->block ? take_keys - kf : c->block);
	int32_t st = K3StreamedExpandLatent(x->latent_keys + kf * K3_GLOBAL_KV_SLOT_BYTES, keys,
		&c->shards[x->node], sh, c->heads, x->expanded, c->s);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( K3AttnPartial(
		x->query + (uint64_t)(c->rows - help) * c->heads * K3_MHA_QK, c->heads,
		x->pass_positions + first, help, (const uint16_t *)x->expanded, c->key_pitch,
		(uint32_t)kf, keys, K3_MLA_QK_SCALE, x->partials, take_stride, c->s) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	if ( c->blocks <= 1u ) return LM_LAUNCH_OK;
	if ( K3Skl2_k3_streamed_fold_records_256(help, 1u, 1u, 0u, 1u, c->s, x->running, x->partials,
		c->heads, help, kf == 0u ? 1u : 0u, (uint32_t)K3_V_HEAD_DIM, (uint32_t)c->record)
		!= SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	return LM_LAUNCH_OK;
}

static inline int32_t K3MlaHelp(const K3MlaNodeCtx *c, uint32_t sh, uint32_t help, uint64_t *staged)
{
	const K3StreamedMlaExchange *x = c->x;
	const uint64_t first = (uint64_t)x->node * c->rows + c->rows - help;
	const uint64_t take_keys = first + help + x->first_key < c->key_count
		? first + help + x->first_key : c->key_count;
	const uint64_t take_stride = (uint64_t)help * c->record;
	int32_t st;
	uint64_t kf;
	if ( x->help_values == 0 || *staged + help > x->help_capacity )
		return LM_LAUNCH_ERR_SHAPE;
	K3BindLayer(&c->shards[sh], c->b);
	c->b->tp_rank = sh;
	st = K3ProjectC(c->b, x->q_latents + (uint64_t)x->node * c->rows * K3_Q_LORA_RANK,
		c->b->mla_q_b_weight, 0, x->query, c->rows, K3_Q_LORA_RANK, c->heads * K3_MHA_QK, c->mps, c->s);
	for ( kf = 0u; kf < take_keys && st == LM_LAUNCH_OK; kf += c->block )
		st = K3MlaHelpBlk(c, sh, help, kf);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( LmGqaShardMergeLaunchC(K3_V_HEAD_DIM,
		c->blocks > 1u ? x->running : x->partials, take_stride, 1u, c->heads, 0u,
		x->help_values + (*staged) * c->ve, help, c->s, 0) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	*staged += help;
	return LM_LAUNCH_OK;
}

static inline int32_t K3MlaUnpack(const K3MlaNodeCtx *c)
{
	const K3StreamedMlaExchange *x = c->x;
	uint64_t staged = 0u;
	uint32_t n;
	uint32_t sh;
	K3_COLL(x, c->s, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
		c->groups * c->rows, (uint32_t)c->ve, x->value_send, x->values);
	if ( c->sparse != 0u )
	{
		const size_t slice_b = (size_t)(c->rows / x->nodes) * c->ve * sizeof(uint16_t);
		for ( n = 0u; n < x->nodes; n++ )
		{
			if ( SparkGpuMemcpy2DAsync(x->value_send + (uint64_t)n * (c->rows / x->nodes) * c->ve,
				(size_t)c->rows * c->ve * sizeof(uint16_t),
				x->values + (uint64_t)n * c->shard_count * (c->rows / x->nodes) * c->ve,
				slice_b, slice_b, c->shard_count, SPARK_GPU_COPY_DEVICE_TO_DEVICE, c->s)
				!= SPARK_GPU_SUCCESS )
				return LM_LAUNCH_ERR_LAUNCH;
		}
		return LM_LAUNCH_OK;
	}
	for ( n = 0u; n < x->nodes; n++ )
	{
		const uint32_t help = K3StreamedMlaHelp(x, n, x->node);
		if ( help == 0u ) continue;
		for ( sh = n; sh < c->shard_count; sh += x->nodes, staged += help )
		{
			const uint64_t dst_off = (((uint64_t)(sh % x->nodes) * c->groups + sh / x->nodes) *
				c->rows + c->rows - help) * c->ve;
			if ( SparkGpuMemcpyAsync(x->values + dst_off, x->help_values + staged * c->ve,
				(size_t)help * c->ve * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, c->s)
				!= SPARK_GPU_SUCCESS )
				return LM_LAUNCH_ERR_LAUNCH;
		}
	}
	return LM_LAUNCH_OK;
}

static inline int32_t K3MlaJoin(const K3MlaNodeCtx *c)
{
	const K3StreamedMlaExchange *x = c->x;
	uint16_t *const own_value = c->b->value_bf16;
	int32_t st = LM_LAUNCH_OK;
	uint32_t sh;
	c->b->shard_mha = 1u;
	for ( sh = 0u; sh < c->shard_count && st == LM_LAUNCH_OK; sh++ )
	{
		K3BindLayer(&c->shards[sh], c->b);
		c->b->tp_rank = sh;
		c->b->value_bf16 = c->sparse != 0u
			? x->value_send + (uint64_t)sh * c->rows * c->ve
			: x->values + ((uint64_t)(sh % x->nodes) * c->groups + sh / x->nodes) * c->rows * c->ve;
		st = K3LayerMlaGatedC(c->b, c->rows, 0u, c->mps, c->s);
		if ( st == LM_LAUNCH_OK )
			st = K3StreamedJoinColumns(c->join->activation, K3_MLA_HEADS * K3_V_HEAD_DIM,
				sh * (uint32_t)c->ve, c->b->value_bf16, (uint32_t)c->ve, c->rows, c->s);
		if ( st == LM_LAUNCH_OK )
			st = K3StreamedJoinColumns(c->join->weight, K3_MLA_HEADS * K3_V_HEAD_DIM,
				sh * (uint32_t)c->ve, c->b->mla_out_weight, (uint32_t)c->ve, K3_HIDDEN, c->s);
	}
	c->b->shard_mha = 0u;
	c->b->value_bf16 = own_value;
	if ( st == LM_LAUNCH_OK )
		st = K3ProjectC(c->b, c->join->activation, c->join->weight, 0, c->partial, c->rows,
			K3_MLA_HEADS * K3_V_HEAD_DIM, K3_HIDDEN, c->mps, c->s);
	return st != LM_LAUNCH_OK ? st : K3StreamedCommitPartial(c->b, c->partial, c->rows, c->boundary, c->s);
}

static inline int32_t K3MlaRunCtx(K3MlaNodeCtx *c)
{
	const K3StreamedMlaExchange *x = c->x;
	uint64_t staged = 0u;
	int32_t st;
	uint32_t n;
	if ( K3MlaPtrsOk(c) != LM_LAUNCH_OK )
		return LM_LAUNCH_ERR_SHAPE;
	c->key_pitch = (uint64_t)c->heads * (K3_MHA_QK + K3_V_HEAD_DIM);
	c->ve = (uint64_t)c->heads * K3_V_HEAD_DIM;
	c->record = LmGqaShardRecordFloats(c->heads, K3_V_HEAD_DIM, 1u);
	c->groups = c->shard_count / x->nodes;
	c->indexed = c->shards[0].mla_index_key_weight != 0 ? 1u : 0u;
	c->key_count = (uint64_t)x->first_key + x->pass_tokens;
	c->stride = (uint64_t)x->pass_rows * c->record;
	c->block = x->key_block != 0u && x->key_block < c->key_count ? x->key_block : c->key_count;
	c->blocks = (c->key_count + c->block - 1u) / c->block;
	c->sparse = c->indexed != 0u && c->key_count > K3_INDEX_TOPK ? 1u : 0u;
	if ( K3MlaShapeOk(c) != LM_LAUNCH_OK )
		return LM_LAUNCH_ERR_SHAPE;
	st = K3MlaPrep(c);
	if ( st == LM_LAUNCH_OK )
		st = K3MlaOwn(c);
	for ( n = 0u; n < x->nodes && st == LM_LAUNCH_OK; n++ )
	{
		const uint32_t hp = c->sparse != 0u ? 0u : K3StreamedMlaHelp(x, n, x->node);
		uint32_t sh;
		for ( sh = n; hp != 0u && sh < c->shard_count && st == LM_LAUNCH_OK; sh += x->nodes )
			st = K3MlaHelp(c, sh, hp, &staged);
	}
	if ( st == LM_LAUNCH_OK )
		st = K3MlaUnpack(c);
	return st != LM_LAUNCH_OK ? st : K3MlaJoin(c);
}

#endif
