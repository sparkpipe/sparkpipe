#pragma once
#define K3_COMP(h, s, t, r, b, d) \
	K3Skl2_k3_streamed_state_compose_256((h), K3_KDA_KEY_DIM / 64u, K3_KDA_VALUE_DIM / 64u, 0u, 1u, (s), (t), (r), \
		(b), (d))

static inline int32_t K3KdaRecur(const K3LayerBuffers *b, const uint16_t *val,
	uint16_t *out, uint32_t seq_commit, SparkGpuStream s)
{
	uint32_t heads = K3_RANK_DIM(b, kda_heads_rank, K3_KDA_HEADS), seqs = seq_commit >> 1u, commit = seq_commit & 1u;
	const float *ret = b->replay_retention ? b->replay_retention : b->kda_retention;
	const float *wg = b->replay_write_gate ? b->replay_write_gate : b->kda_write_gate_out;
	if ( b->kda_state_bf16 != 0u ) return LM_LAUNCH_ERR_SHAPE;
	return LmDeltaRuleChunkLaunchC(K3_KDA_VALUE_DIM, b->kda_state_pool,
		(uint32_t)K3_KDA_RANK_STATE_SLOT_BYTES(heads, 0u), b->kda_state_index, b->sequence_row_begin,
		0, b->query_bf16, b->key_bf16, val, ret, wg, out, heads, 1u, seqs, commit,
		b->sequence_row_indices, s) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
static inline int32_t K3KdaFold(const K3StreamedKdaExchange *x, const float *starts,
	float *dst, uint32_t heads, SparkGpuStream s)
{
	uint64_t sf = (uint64_t)heads * K3_KDA_KEY_DIM * K3_KDA_VALUE_DIM;
	size_t sb = (size_t)sf * 4ul;
	uint32_t cur = 0u;
	if ( K3_CPY(x->running, starts ? starts : x->transforms, sb, s) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	for ( uint32_t c = 1u; c < x->chunks; c++, cur ^= 1u )
	{
		const float *st_c = starts ? starts + (uint64_t)c * sf : 0;
		if ( K3_COMP(heads, s, x->transforms + (uint64_t)c * sf, x->running + cur * sf,
				st_c, x->running + (cur ^ 1u) * sf) != SPARK_GPU_SUCCESS )
			return LM_LAUNCH_ERR_LAUNCH;
	}
	return K3_CPY(dst, x->running + cur * sf, sb, s) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline uint32_t K3KdaNodeValid(const K3StreamAttnReq *r, uint32_t heads, uint32_t vch)
{
	const K3StreamedKdaExchange *x = r->kda;
	const K3StreamedJoin *j = r->join;
	if ( !r->shards || !r->states || !x || !j ) return 0u;
	const void *const p[] = { (const void *)(uintptr_t)x->collective, r->partial, j->weight, j->activation,
		x->chunk_row_begin, x->chunk_slots, x->tail_send, x->tails, x->summary_send, x->summaries,
		x->ends, x->transforms, x->incoming, x->running, x->zeros, x->scratch,
		x->q_windows, x->k_windows, x->v_windows };
	if ( K3PtrsOk(p, (uint32_t)(sizeof(p) / sizeof(p[0]))) == 0u ) return 0u;
	if ( !x->nodes || x->node >= x->nodes || !x->chunks || !x->pass_tokens ) return 0u;
	if ( (uint64_t)x->pass_tokens > (uint64_t)x->nodes * r->rows ) return 0u;
	if ( r->rows < (uint64_t)x->chunks * K3_KDA_CONV_KERNEL || K3_KDA_KEY_DIM != K3_KDA_VALUE_DIM ) return 0u;
	if ( !r->b->tp_sharded || heads * r->shard_count != K3_KDA_HEADS ) return 0u;
	if ( j->weight_capacity < (uint64_t)K3_HIDDEN * r->shard_count * vch ) return 0u;
	return j->activation_capacity >= (uint64_t)r->rows * r->shard_count * vch ? 1u : 0u;
}
static inline int32_t K3KdaScan(const K3StreamedKdaExchange *x, const K3StreamedKdaState *st,
	uint32_t heads, SparkGpuStream s)
{
	uint64_t sf = (uint64_t)heads * K3_KDA_KEY_DIM * K3_KDA_VALUE_DIM;
	size_t sb = (size_t)sf * 4ul;
	uint32_t cur = 0u;
	K3_AG(x, s, 1u, (uint32_t)sb, x->summary_send, x->summaries);
	if ( K3_CPY(x->running, st->state_pool, sb, s) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	for ( uint32_t n = 0u; n < x->nodes; n++, cur ^= 1u )
	{
		const float *sum = x->summaries + (uint64_t)n * 2u * sf;
		if ( n == x->node && K3_CPY(x->incoming, x->running + cur * sf, sb, s) != SPARK_GPU_SUCCESS )
			return LM_LAUNCH_ERR_LAUNCH;
		if ( K3_COMP(heads, s, sum + sf, x->running + cur * sf, sum, x->running + (cur ^ 1u) * sf) != SPARK_GPU_SUCCESS )
			return LM_LAUNCH_ERR_LAUNCH;
	}
	if ( K3_CPY(st->state_pool, x->running + cur * sf, sb, s) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	for ( uint32_t c = 1u; c < x->chunks; c++ )
		if ( K3_COMP(heads, s,
				x->transforms + (uint64_t)(c - 1u) * sf, x->incoming + (uint64_t)(c - 1u) * sf,
				x->ends + (uint64_t)(c - 1u) * sf, x->incoming + (uint64_t)c * sf) != SPARK_GPU_SUCCESS )
			return LM_LAUNCH_ERR_LAUNCH;
	return LM_LAUNCH_OK;
}

static inline int32_t K3KdaConvEnd(const K3StreamedKdaExchange *x, const K3StreamedKdaState *st,
	uint32_t heads, uint32_t rows, SparkGpuStream s)
{
	uint32_t ch = heads * K3_KDA_KEY_DIM, ws = ch * K3_KDA_CONV_KERNEL;
	uint64_t te = 3ull * ws;
	uint32_t en = (x->pass_tokens - 1u) / rows, er = x->pass_tokens - en * rows;
	uint16_t *const carried[3] = { st->q_window, st->k_window, st->v_window };
	const uint16_t *et = x->tails + (uint64_t)en * te;
	for ( uint32_t w = 0u; w < 3u; w++ )
	{
		const uint16_t *prev = en ? x->tails + (uint64_t)(en - 1u) * te + (uint64_t)w * ws : carried[w];
		if ( K3Skl2_k3_streamed_conv_end_256(K3_1D(ch, s),
				carried[w], et + (uint64_t)w * ws, prev, er, ch) != SPARK_GPU_SUCCESS )
			return LM_LAUNCH_ERR_LAUNCH;
	}
	return LM_LAUNCH_OK;
}
static inline int32_t K3KdaSeed(const K3StreamAttnReq *r, uint32_t sh, uint64_t hr, SparkGpuStream s)
{
	K3LayerBuffers *b = r->b;
	const K3StreamedKdaExchange *x = r->kda;
	const K3StreamedKdaState *st = &r->states[sh];
	uint32_t heads = (uint32_t)(hr >> 32u), rt = (uint32_t)hr, ch = heads * K3_KDA_KEY_DIM, ws = ch * K3_KDA_CONV_KERNEL;
	uint64_t te = 3ull * ws;
	uint16_t *const wins[3] = { x->q_windows, x->k_windows, x->v_windows };
	uint16_t *const car[3] = { st->q_window, st->k_window, st->v_window };
	const uint16_t *const ins[3] = { b->query_bf16, b->key_bf16, b->value_bf16 };
	for ( uint32_t w = 0u; w < 3u; w++ )
		if ( K3Skl2_k3_streamed_conv_tail_256(K3_1D(ch, s), x->tail_send + (uint64_t)w * ws, ins[w], rt,
			ch) != SPARK_GPU_SUCCESS )
			return LM_LAUNCH_ERR_LAUNCH;
	K3_AG(x, s, 1u, (uint32_t)te, x->tail_send, x->tails);
	for ( uint32_t w = 0u; w < 3u; w++ )
	{
		const uint16_t *sd = !x->node ? car[w] : x->tails + (uint64_t)(x->node - 1u) * te + (uint64_t)w * ws;
		if ( K3_CPY(wins[w], sd, (size_t)ws * 2ul, s) != SPARK_GPU_SUCCESS || (x->chunks > 1u &&
			K3Skl2_k3_streamed_conv_seed_256(K3_1D((uint64_t)(x->chunks - 1u) * ch, s), wins[w], ins[w],
				x->chunk_row_begin, ch, x->chunks) != SPARK_GPU_SUCCESS) )
			return LM_LAUNCH_ERR_LAUNCH;
	}
	b->kda_q_window = wins[0];
	b->kda_k_window = wins[1];
	b->kda_v_window = wins[2];
	return LM_LAUNCH_OK;
}
static inline int32_t K3KdaPrep(const K3StreamAttnReq *r, uint32_t sh, uint32_t heads, uint32_t valid_rows,
	SparkGpuStream s)
{
	K3LayerBuffers *b = r->b;
	const K3StreamedKdaExchange *x = r->kda;
	uint32_t rows = r->rows, en = (x->pass_tokens - 1u) / rows, rt = x->node == en ? x->pass_tokens - en * rows : rows;
	K3BindLayer(&r->shards[sh], b);
	b->tp_rank = sh;
	b->sequence_row_begin = x->chunk_row_begin;
	b->kda_state_index = x->chunk_slots;
	int32_t st = K3LayerKdaProjectC(b, rows, r->mps, s, !sh);
	K3_SDO(K3KdaSeed(r, sh, ((uint64_t)heads << 32u) | rt, s));
	K3_SDO(K3LayerKdaPrepareC(b, rows, x->chunks, 1u, r->mps, s));
	if ( st == LM_LAUNCH_OK && valid_rows < rows && K3Skl2_k3_streamed_pad_rows_128(rows - valid_rows, heads,
			1u, 0u, 1u, s, b->kda_retention, b->kda_write_gate_out, valid_rows, rows, heads) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	return st;
}
static inline int32_t K3KdaShard(const K3StreamAttnReq *r, uint32_t sh, uint32_t heads,
	uint32_t valid_rows, SparkGpuStream s)
{
	K3LayerBuffers *b = r->b;
	const K3StreamedKdaExchange *x = r->kda;
	uint32_t rows = r->rows, vch = heads * K3_KDA_VALUE_DIM, sc = r->shard_count;
	uint64_t sf = (uint64_t)heads * K3_KDA_KEY_DIM * K3_KDA_VALUE_DIM;
	int32_t st = K3KdaPrep(r, sh, heads, valid_rows, s);
	if ( st != LM_LAUNCH_OK ) return st;
	if ( SparkGpuMemsetAsync(x->ends, 0, (size_t)(sf * sizeof(float) * x->chunks), s) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	b->kda_state_pool = (uint8_t *)x->ends;
	st = K3KdaRecur(b, b->value_bf16, x->scratch, (x->chunks << 1u) | 1u, s);
	if ( K3Skl2_k3_streamed_state_identity_256(K3_1D(sf * x->chunks, s), x->transforms,
		heads * x->chunks) != SPARK_GPU_SUCCESS )
		return LM_LAUNCH_ERR_LAUNCH;
	b->kda_state_pool = (uint8_t *)x->transforms;
	K3_SDO(K3KdaRecur(b, x->zeros, x->scratch, (x->chunks << 1u) | 1u, s));
	K3_SDO(K3KdaFold(x, x->ends, x->summary_send, heads, s));
	K3_SDO(K3KdaFold(x, 0, x->summary_send + sf, heads, s));
	K3_SDO(K3KdaScan(x, &r->states[sh], heads, s));
	K3_SDO(K3KdaConvEnd(x, &r->states[sh], heads, rows, s));
	b->kda_state_pool = (uint8_t *)x->incoming;
	K3_SDO(K3KdaRecur(b, b->value_bf16, b->attention_out_bf16, x->chunks << 1u, s));
	K3_SDO(K3LayerKdaGate(b, rows, s));
	K3_SDO(K3StreamedJoinColumns(r->join->activation, sc * vch, sh * vch, b->attention_out_bf16, vch, rows, s));
	return st == LM_LAUNCH_OK
		? K3StreamedJoinColumns(r->join->weight, sc * vch, sh * vch, b->kda_out_weight, vch, K3_HIDDEN, s) : st;
}
static inline int32_t K3KdaNodeRun(const K3StreamAttnReq *r, SparkGpuStream s)
{
	K3LayerBuffers *b = r->b;
	const K3StreamedKdaExchange *x = r->kda;
	uint32_t heads = K3_RANK_DIM(b, kda_heads_rank, K3_KDA_HEADS), vch = heads * K3_KDA_VALUE_DIM;
	const uint32_t *row_begin = b->sequence_row_begin, *state_index = b->kda_state_index;
	if ( !K3KdaNodeValid(r, heads, vch) ) return LM_LAUNCH_ERR_SHAPE;
	uint32_t rem = x->pass_tokens > x->node * r->rows ? x->pass_tokens - x->node * r->rows : 0u;
	uint32_t valid_rows = rem < r->rows ? rem : r->rows;
	K3BindLayer(&r->shards[0], b);
	int32_t st = K3_HNORM(b, b->attn_norm_weight, r->rows, s);
	for ( uint32_t sh = 0u; sh < r->shard_count && st == LM_LAUNCH_OK; sh++ )
		st = K3KdaShard(r, sh, heads, valid_rows, s);
	b->sequence_row_begin = row_begin;
	b->kda_state_index = state_index;
	K3_SDO(K3ProjectC(b, r->join->activation, r->join->weight, 0,
			r->partial, r->rows, r->shard_count * vch, K3_HIDDEN, r->mps, s));
	return st != LM_LAUNCH_OK ? st : K3StreamedCommitPartial(b, r->partial, r->rows, r->boundary, s);
}

#undef K3_COMP
