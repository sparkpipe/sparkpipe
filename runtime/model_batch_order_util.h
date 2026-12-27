#ifndef SPARKPIPE_MODEL_BATCH_ORDER_UTIL_H
#define SPARKPIPE_MODEL_BATCH_ORDER_UTIL_H

static uint64_t SparkModelBatchDeadlineKey(const SparkModelBatchRequestState *request)
{
	if ( request->deadline_ns != 0u )
		return request->deadline_ns;
	return UINT64_MAX;
}

static void SpBatchClearSlot(
	SparkModelBatchEngine *engine,
	uint32_t slot,
	uint32_t token_count,
	uint32_t lookup_length,
	uint32_t lookup_bound)
{
	uint32_t tokens_used = token_count;
	uint32_t chain_used;
	if ( tokens_used > engine->max_context_tokens )
		tokens_used = engine->max_context_tokens;
	chain_used = tokens_used;
	if ( lookup_length > tokens_used )
	{
		chain_used = lookup_length;
		if ( chain_used > engine->max_context_tokens )
			chain_used = engine->max_context_tokens;
	}
	if ( tokens_used != 0u )
	{
		memset(
			SparkModelBatchRequestTokens(engine, slot),
			0,
			(size_t)tokens_used * sizeof(engine->request_token_storage[0]));
	}
	if ( engine->lookup_chain != 0 && chain_used != 0u )
	{
		memset(
			&engine->lookup_chain[(uint64_t)slot * engine->max_context_tokens],
			0,
			(size_t)chain_used * sizeof(engine->lookup_chain[0]));
	}
	if ( engine->lookup_heads != 0 && lookup_bound != 0u )
	{
		memset(
			&engine->lookup_heads[(uint64_t)slot * SPARK_MODEL_BATCH_LOOKUP_BUCKETS],
			0,
			(size_t)SPARK_MODEL_BATCH_LOOKUP_BUCKETS * sizeof(engine->lookup_heads[0]));
	}
}

static void SpBatchTreeLinks(
	const uint32_t *parent_rows,
	uint32_t draft_count,
	uint16_t *first_child,
	uint16_t *next_sibling)
{
	uint32_t row;
	for ( row = 0u; row <= draft_count; row++ )
	{
		first_child[row] = UINT16_MAX;
		next_sibling[row] = UINT16_MAX;
	}
	for ( row = draft_count; row >= 1u; row-- )
	{
		const uint32_t parent = parent_rows[row];
		if ( parent <= draft_count )
		{
			next_sibling[row] = first_child[parent];
			first_child[parent] = (uint16_t)row;
		}
	}
}

static void SpBatchInsertSort(
	const SparkModelBatchEngine *engine,
	uint32_t *order,
	uint32_t count)
{
	for ( uint32_t i = 1u; i < count; i++ )
	{
		const uint32_t slot = order[i];
		const uint64_t key = SparkModelBatchDeadlineKey(&engine->requests[slot]);
		uint32_t cur = i;
		while ( cur != 0u && SparkModelBatchDeadlineKey(&engine->requests[order[cur - 1u]]) > key )
		{
			order[cur] = order[cur - 1u];
			cur--;
		}
		order[cur] = slot;
	}
}

static void SpBatchMergeSpan(
	const SparkModelBatchEngine *engine,
	const uint32_t *src,
	uint32_t *dst,
	uint64_t bounds,
	uint32_t mid)
{
	const uint32_t left = (uint32_t)(bounds >> 32);
	const uint32_t right = (uint32_t)(bounds & UINT32_MAX);
	uint32_t a = left;
	uint32_t b = mid;
	uint32_t out = left;
	while ( a < mid && b < right )
	{
		const uint64_t ka = SparkModelBatchDeadlineKey(&engine->requests[src[a]]);
		const uint64_t kb = SparkModelBatchDeadlineKey(&engine->requests[src[b]]);
		if ( ka <= kb )
			dst[out++] = src[a++];
		else
			dst[out++] = src[b++];
	}
	while ( a < mid )
		dst[out++] = src[a++];
	while ( b < right )
		dst[out++] = src[b++];
}

static void SpBatchOrderSort(
	const SparkModelBatchEngine *engine,
	uint32_t *order,
	uint32_t count)
{
	uint32_t stack_buf[2048];
	uint32_t *src = order;
	uint32_t *dst = stack_buf;
	if ( count <= 1u )
		return;
	if ( count > 2048u )
	{
		SpBatchInsertSort(engine, order, count);
		return;
	}
	for ( uint32_t width = 1u; width < count; width <<= 1u )
	{
		const uint32_t step = width << 1u;
		for ( uint32_t left = 0u; left < count; left += step )
		{
			const uint32_t mid = left + width < count ? left + width : count;
			const uint32_t right = left + step < count ? left + step : count;
			const uint64_t bounds = ((uint64_t)left << 32) | (uint64_t)right;
			SpBatchMergeSpan(engine, src, dst, bounds, mid);
		}
		{
			uint32_t *swap = src;
			src = dst;
			dst = swap;
		}
	}
	if ( src != order )
		memcpy(order, src, (size_t)count * sizeof(uint32_t));
}

static uint32_t SpBatchNodeIndex(
	const SparkDraftBridgeNode *nodes,
	uint32_t count,
	uint16_t *first_child,
	uint32_t capacity)
{
	uint32_t idx;
	if ( count == 0u || count > capacity || nodes[0].depth != 0u )
		return 0u;
	for ( idx = 0u; idx < count; idx++ )
		first_child[idx] = UINT16_MAX;
	for ( idx = count; idx-- > 1u; )
	{
		const uint32_t parent = nodes[idx].parent_index;
		if ( parent < idx && nodes[idx].depth == nodes[parent].depth + 1u )
			first_child[parent] = (uint16_t)idx;
	}
	return 1u;
}

static uint32_t SpBatchFirstNode(
	const SparkModelBatchEngine *engine,
	const uint16_t *first_child,
	uint32_t indexed,
	uint32_t parent,
	uint32_t depth)
{
	const SparkDraftBridgeNode *nodes = engine->draft_nodes;
	const uint32_t count = engine->draft_node_count;
	uint32_t child;
	if ( indexed != 0u && parent < count && nodes[parent].depth + 1u == depth )
		return first_child[parent] != UINT16_MAX ? (uint32_t)first_child[parent] : count;
	for ( child = parent + 1u; child < count; child++ )
	{
		if ( nodes[child].parent_index == parent && nodes[child].depth == depth )
			break;
	}
	return child;
}


static uint32_t SpBatchMatchChild(
	const uint32_t *draft_tokens,
	const uint16_t *first_child,
	const uint16_t *next_sibling,
	uint32_t current,
	uint32_t target_tok)
{
	uint32_t child = SPARK_SPECULATION_TREE_FRAME_NO_ROW;
	for ( uint16_t it = first_child[current]; it != UINT16_MAX; it = next_sibling[it] )
	{
		const uint32_t row = (uint32_t)it;
		if ( draft_tokens[row - 1u] == target_tok )
		{
			if ( child != SPARK_SPECULATION_TREE_FRAME_NO_ROW )
				return UINT32_MAX - 1u;
			child = row;
		}
	}
	return child;
}

#endif
