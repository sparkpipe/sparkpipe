#include "tests/host_c/h2_emu.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/topk_exact.h"
#include "inference/kernels/index_shard.h"
#include "inference/kernels/attn_shard.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HOST_PAGE 64u
#define HOST_SELECTED 2048u

static uint32_t host_state = 20261003u;
static int host_failures;

static uint32_t HostNext(void)
{
	host_state = host_state * 1664525u + 1013904223u;
	return host_state;
}

static void HostCheck(int condition, const char *what)
{
	if ( condition != 0 )
		return;
	printf("FAIL %s\n", what);
	host_failures++;
}

static void HostTopk(const float *scores, uint32_t rows, uint32_t n, uint32_t k, uint32_t *selected)
{
	memset(selected, 0xff, (size_t)((uint64_t)rows * k * sizeof(uint32_t)));
	HostCheck(LmTopkExactLaunchC(scores, rows, n, k, n, 0u, 0, 0, 0u, selected, 0, 0, 0, 0, 0u, 1u) == SPARK_GPU_SUCCESS, "exact top-k launch");
}

static void HostMergeCase(uint32_t context, uint32_t degree, uint32_t levels)
{
	const uint32_t rows = 3u;
	SparkKvShard shard = { degree, 0u, 1u };
	const uint32_t stride = SparkKvShardGatherKeys(shard, context);
	const uint32_t keep = stride < HOST_SELECTED ? stride : HOST_SELECTED;
	float *dense = (float *)malloc((size_t)((uint64_t)rows * context * sizeof(float)));
	float *merged = (float *)calloc((size_t)((uint64_t)rows * context), sizeof(float));
	uint32_t *bound = (uint32_t *)malloc(rows * sizeof(uint32_t));
	uint32_t *reference = (uint32_t *)malloc((size_t)((uint64_t)rows * HOST_SELECTED * sizeof(uint32_t)));
	uint32_t *result = (uint32_t *)malloc((size_t)((uint64_t)rows * HOST_SELECTED * sizeof(uint32_t)));
	uint32_t *gathered = (uint32_t *)malloc((size_t)((uint64_t)degree * rows * keep * 2u * sizeof(uint32_t)));
	float *scores = (float *)malloc((size_t)((uint64_t)rows * stride * sizeof(float)));
	uint32_t *local_selected = (uint32_t *)malloc((size_t)((uint64_t)rows * keep * sizeof(uint32_t)));
	uint32_t row, position, rank, local;
	uint64_t index, total_cands = (uint64_t)degree * rows * keep;
	char label[96];
	snprintf(label, sizeof(label), "ctx%u degree%u levels%u", context, degree, levels);
	for ( row = 0u; row < rows; row++ )
		bound[row] = row == 0u ? context : context - 1u - (HostNext() % (context / 3u));
	for ( row = 0u; row < rows; row++ )
		for ( position = 0u; position < context; position++ )
			dense[(uint64_t)row * context + position] = position < bound[row]
				? (levels != 0u ? (float)(HostNext() % levels) : (float)(int32_t)(HostNext() >> 8u) / 8388608.0f)
				: -INFINITY;
	HostTopk(dense, rows, context, HOST_SELECTED, reference);
	for ( rank = 0u; rank < degree; rank++ )
	{
		uint64_t s;
		shard.rank = rank;
		for ( s = 0u; s < (uint64_t)rows * stride; ++s )
			scores[s] = -INFINITY;
		for ( row = 0u; row < rows; row++ )
			for ( local = 0u; local < SparkKvShardLocalKeys(shard, bound[row]); local++ )
				scores[(uint64_t)row * stride + local] = dense[(uint64_t)row * context + SparkKvShardLocalPosition(shard, local)];
		HostTopk(scores, rows, stride, keep, local_selected);
		HostCheck(LmIndexShardCandidatePackLaunchC(shard, scores, stride, local_selected, keep, rows,
			gathered + (uint64_t)rank * rows * keep * 2u, 0) == SPARK_GPU_SUCCESS, "candidate pack launch");
	}
	for ( index = 0u; index < total_cands; index++ )
	{
		const uint32_t pos = gathered[index * 2u + 1u];
		if ( pos != LM_INDEX_SHARD_NO_POSITION && (pos >= context || SparkKvShardOwner(shard, pos) != (uint32_t)(index / ((uint64_t)rows * keep))) )
		{
			HostCheck(0, "a candidate names a position its rank owns");
			break;
		}
	}
	HostCheck(LmIndexShardCandidateScatterLaunchC(gathered, (uint64_t)rows * keep, degree, keep, rows, context, merged, 0) == SPARK_GPU_SUCCESS, "candidate scatter launch");
	HostTopk(merged, rows, context, HOST_SELECTED, result);
	HostCheck(memcmp(reference, result, (size_t)((uint64_t)rows * HOST_SELECTED * sizeof(uint32_t))) == 0, "the merged per-rank candidates select exactly the replicated top-k");
	printf("%s merge %s: keep %u of stride %u\n", host_failures == 0 ? "PASS" : "FAIL", label, keep, stride);
	free(local_selected); free(scores); free(gathered);
	free(result); free(reference); free(bound); free(merged); free(dense);
}

static void HostCandidateTopkCase(uint32_t capacity, uint32_t degree, uint32_t keep, uint32_t k, uint32_t positions, uint32_t rows, uint32_t valid, uint32_t levels, uint32_t fill)
{
	const uint32_t slots = degree * keep, span = positions + positions / 8u + 1u;
	uint32_t *gathered = (uint32_t *)malloc((size_t)((uint64_t)slots * rows * 2u * sizeof(uint32_t)));
	float *dense = (float *)malloc((size_t)((uint64_t)rows * positions * sizeof(float)));
	uint32_t *reference = (uint32_t *)malloc((size_t)((uint64_t)rows * k * sizeof(uint32_t)));
	uint32_t *result = (uint32_t *)calloc((size_t)((uint64_t)rows * k), sizeof(uint32_t));
	uint32_t *pool = (uint32_t *)malloc(span * sizeof(uint32_t));
	uint32_t *order = (uint32_t *)malloc(slots * sizeof(uint32_t));
	uint32_t *expected_row = (uint32_t *)malloc(k * sizeof(uint32_t));
	uint32_t *got_row = (uint32_t *)malloc(k * sizeof(uint32_t));
	uint32_t row, index, pick, swap, matched = 1u;
	char label[128];
	snprintf(label, sizeof(label), "degree%u keep%u k%u positions%u rows%u valid%u levels%u fill%u", degree, keep, k, positions, rows, valid, levels, fill);
	for ( row = 0u; row < rows; row++ )
	{
		for ( index = 0u; index < span; index++ )
			pool[index] = index;
		for ( index = 0u; index < slots; index++ )
			order[index] = index;
		for ( index = 0u; index < slots; index++ )
		{
			const uint64_t off = ((uint64_t)(index / keep) * rows * keep + (uint64_t)row * keep + index % keep) * 2u;
			gathered[off] = SparkMathFloatToBits(-INFINITY);
			gathered[off + 1u] = LM_INDEX_SHARD_NO_POSITION;
		}
		for ( index = 0u; index < valid; index++ )
		{
			const uint32_t position_pick = index + HostNext() % (span - index);
			const uint32_t slot_pick = index + HostNext() % (slots - index);
			float value = levels != 0u ? (float)(HostNext() % levels) : (float)(int32_t)(HostNext() >> 8u) / 8388608.0f;
			uint32_t slot;
			uint64_t off;
			swap = pool[index]; pool[index] = pool[position_pick]; pool[position_pick] = swap;
			swap = order[index]; order[index] = order[slot_pick]; order[slot_pick] = swap;
			slot = order[index];
			if ( index == 0u && row == 1u )
				value = INFINITY;
			off = ((uint64_t)(slot / keep) * rows * keep + (uint64_t)row * keep + slot % keep) * 2u;
			gathered[off] = SparkMathFloatToBits(value);
			gathered[off + 1u] = pool[index];
		}
	}
	HostCheck(LmIndexShardCandidateScatterLaunchC(gathered, (uint64_t)rows * keep, degree, keep, rows, positions, dense, 0) == SPARK_GPU_SUCCESS, "dense candidate scatter launch");
	HostTopk(dense, rows, positions, k, reference);
	HostCheck(LmIndexShardCandidateTopkLaunchC(capacity, gathered, (uint64_t)rows * keep, degree, keep, rows, positions, k, fill, result, 0) == SPARK_GPU_SUCCESS, "candidate top-k launch");
	for ( row = 0u; row < rows; row++ )
	{
		uint32_t ec = 0u, gc = 0u;
		for ( index = 0u; index < k; index++ )
		{
			const uint32_t want = reference[(uint64_t)row * k + index];
			if ( fill != 0u || (want < positions && dense[(uint64_t)row * positions + want] > -INFINITY) )
				expected_row[ec++] = want;
			if ( fill != 0u || result[(uint64_t)row * k + index] != LM_INDEX_SHARD_NO_POSITION )
				got_row[gc++] = result[(uint64_t)row * k + index];
		}
		if ( ec != gc || (ec != 0u && memcmp(expected_row, got_row, ec * sizeof(uint32_t)) != 0) )
			matched = 0u;
	}
	for ( pick = 0u; pick < rows * k && fill == 0u; pick++ )
		matched &= (pick % k == 0u || result[pick] == LM_INDEX_SHARD_NO_POSITION || result[pick - 1u] < result[pick]) ? 1u : 0u;
	HostCheck(matched != 0u, "the compact candidate top-k selects exactly what the dense scatter and exact top-k select");
	printf("%s candidate top-k %s\n", matched != 0u ? "PASS" : "FAIL", label);
	free(got_row); free(expected_row); free(order); free(pool);
	free(result); free(reference); free(dense); free(gathered);
}

static void HostGatherCase(uint32_t width, uint32_t degree, const uint32_t *contexts, uint32_t sequences, uint32_t chunk_slots, uint64_t section)
{
	const uint32_t slot_bytes = width * 2u, page_bytes = slot_bytes * HOST_PAGE;
	SparkKvShard shard = { degree, 0u, 1u };
	uint32_t most = 0u, pages_per_sequence, sequence, position, rank, total = 0u, pages, most_keys = 0u, total_toks = 0u;
	uint32_t *table, *order, *list, *offset, *context, *base, *gathered_table, *token_sequence, *token_position;
	uint8_t *replicated, *gathered_pages, *packed, *keys;
	uint16_t *values, *rows_bf16;
	LmKvAccessError error;
	LmKvView view, gathered_view;
	uint32_t page, index, page_cursor = 0u, tcur = 0u;
	uint64_t rank_bytes, chunk_bytes, chunks, chunk;
	char label[96];
	for ( sequence = 0u; sequence < sequences; sequence++ )
	{
		most = contexts[sequence] > most ? contexts[sequence] : most;
		total_toks += contexts[sequence];
	}
	pages_per_sequence = (most + HOST_PAGE - 1u) / HOST_PAGE;
	pages = pages_per_sequence * sequences;
	table = (uint32_t *)malloc(pages * sizeof(uint32_t));
	order = (uint32_t *)malloc(pages * sizeof(uint32_t));
	list = (uint32_t *)malloc(sequences * sizeof(uint32_t));
	offset = (uint32_t *)malloc(sequences * sizeof(uint32_t));
	context = (uint32_t *)malloc(sequences * sizeof(uint32_t));
	base = (uint32_t *)malloc(sequences * sizeof(uint32_t));
	gathered_table = (uint32_t *)malloc((size_t)((uint64_t)sequences * pages_per_sequence * sizeof(uint32_t)));
	memset(gathered_table, 0xff, (size_t)((uint64_t)sequences * pages_per_sequence * sizeof(uint32_t)));
	replicated = (uint8_t *)calloc(1u, (size_t)((uint64_t)pages * page_bytes));
	gathered_pages = (uint8_t *)calloc(1u, (size_t)((uint64_t)pages * page_bytes));
	values = (uint16_t *)malloc((size_t)((uint64_t)sequences * most * width * sizeof(uint16_t)));
	token_sequence = (uint32_t *)malloc(total_toks * sizeof(uint32_t));
	token_position = (uint32_t *)malloc(total_toks * sizeof(uint32_t));
	rows_bf16 = (uint16_t *)malloc((size_t)((uint64_t)total_toks * width * sizeof(uint16_t)));
	snprintf(label, sizeof(label), "width%u degree%u sequences%u most%u chunk%u section%llu", width, degree, sequences, most, chunk_slots, (unsigned long long)section);
	for ( page = 0u; page < pages; page++ )
		order[page] = page;
	for ( page = pages; page > 1u; page-- )
	{
		uint32_t pick = HostNext() % page, swap = order[page - 1u];
		order[page - 1u] = order[pick];
		order[pick] = swap;
	}
	for ( index = 0u; index < pages; index++ )
		table[index] = order[index];
	for ( index = 0u; index < sequences * most * width; index++ )
		values[index] = (uint16_t)HostNext();
	for ( sequence = 0u; sequence < sequences; sequence++ )
	{
		uint32_t gk = SparkKvShardGatherKeys(shard, contexts[sequence]);
		for ( position = 0u; position < contexts[sequence]; position++ )
		{
			token_sequence[tcur] = sequence;
			token_position[tcur] = position;
			tcur++;
		}
		list[sequence] = sequence;
		offset[sequence] = total;
		context[sequence] = contexts[sequence];
		base[sequence] = page_cursor;
		page_cursor += (contexts[sequence] + HOST_PAGE - 1u) / HOST_PAGE;
		total += gk;
		most_keys = gk > most_keys ? gk : most_keys;
	}
	for ( index = 0u; index < total_toks; index++ )
		memcpy(rows_bf16 + (uint64_t)index * width, values + ((uint64_t)token_sequence[index] * most + token_position[index]) * width, (size_t)width * 2u);
	LmKvAccessErrorReset(&error);
	HostCheck(LmKvViewInitialize(&view, replicated, table, pages_per_sequence, sequences, pages, &error) == 0, "replicated view");
	HostCheck(LmKvStoreLaunchC(view, rows_bf16, token_sequence, token_position, total_toks, width, HOST_PAGE, page_bytes, slot_bytes, 0) == SPARK_GPU_SUCCESS, "replicated store launch");
	rank_bytes = (uint64_t)total * slot_bytes + section;
	chunk_bytes = chunk_slots != 0u ? (uint64_t)chunk_slots * slot_bytes : rank_bytes;
	chunks = (rank_bytes + chunk_bytes - 1u) / chunk_bytes;
	packed = (uint8_t *)malloc((size_t)(chunks * chunk_bytes));
	keys = (uint8_t *)malloc((size_t)((uint64_t)degree * chunks * chunk_bytes));
	memset(packed, 0x5a, (size_t)(chunks * chunk_bytes));
	memset(keys, 0x5a, (size_t)((uint64_t)degree * chunks * chunk_bytes));
	for ( rank = 0u; rank < degree; rank++ )
	{
		uint8_t *pool = (uint8_t *)calloc(1u, (size_t)SparkKvShardPoolBytes(shard, HOST_PAGE, slot_bytes, pages));
		LmKvShardView local;
		shard.rank = rank;
		HostCheck(LmKvShardViewInitC(&local, HOST_PAGE, 1u, pool, table, pages_per_sequence, sequences, pages, &error, shard) == 0, "shard view");
		HostCheck(LmKvShardStoreLaunchC(local, rows_bf16, token_sequence, token_position, total_toks, width, HOST_PAGE, page_bytes, slot_bytes, 0) == SPARK_GPU_SUCCESS, "shard store launch");
		HostCheck(LmKvShardGatherPackRangeLaunchC(local, list, offset, context, sequences, 0u, LM_KV_SHARD_KEYS_ALL, most_keys, packed + section, HOST_PAGE, page_bytes, slot_bytes, 0) == SPARK_GPU_SUCCESS, "gather pack launch");
		for ( chunk = 0u; chunk < chunks; chunk++ )
			memcpy(keys + (chunk * degree + rank) * chunk_bytes, packed + chunk * chunk_bytes, (size_t)chunk_bytes);
		free(pool);
	}
	HostCheck(H2KvShardGatherUnpack(slot_bytes, HOST_PAGE, shard, keys, chunk_bytes, section, list, offset, context, base, sequences, most, pages_per_sequence, gathered_table, gathered_pages) == SPARK_GPU_SUCCESS, "gather unpack launch");
	HostCheck(LmKvViewInitialize(&gathered_view, gathered_pages, gathered_table, pages_per_sequence, sequences, pages, &error) == 0, "gathered view");
	for ( index = 0u; index < total_toks; index++ )
	{
		const uint8_t *full = replicated + (uint64_t)table[token_sequence[index] * pages_per_sequence + token_position[index] / HOST_PAGE] * page_bytes + (uint64_t)(token_position[index] % HOST_PAGE) * slot_bytes;
		const uint8_t *seen = gathered_pages + (uint64_t)gathered_table[token_sequence[index] * pages_per_sequence + token_position[index] / HOST_PAGE] * page_bytes + (uint64_t)(token_position[index] % HOST_PAGE) * slot_bytes;
		if ( memcmp(full, seen, slot_bytes) != 0 )
		{
			HostCheck(0, "every gathered slot holds the replicated bytes");
			break;
		}
	}
	HostCheck(error.error_code == LM_FRAME_ERROR_NONE, "no KV access error in the gather path");
	printf("%s gather %s: %u keys per rank-sequence set\n", host_failures == 0 ? "PASS" : "FAIL", label, total);
	free(keys); free(packed); free(rows_bf16); free(token_position); free(token_sequence);
	free(values); free(gathered_pages); free(replicated); free(gathered_table);
	free(base); free(context); free(offset); free(list); free(order); free(table);
}

static void HostSectionLayouts(void)
{
	const uint32_t caps[] = { 1023u, 1008u, 3u };
	const uint64_t keys[] = { 1u, 31u, 32u, 33u, 4096u, 10912u, 10913u, 16384u, 65536u };
	const uint64_t slots[] = { 1152u, 256u };
	const uint32_t aligns[] = { 3u, 1u };
	uint32_t c, k, s, ok = 1u;
	for ( s = 0u; s < 2u; s++ )
		for ( c = 0u; c < 3u; c++ )
			for ( k = 0u; k < (uint32_t)(sizeof(keys) / sizeof(keys[0])); k++ )
			{
				SparkKvShardSectionLayout layout = SparkKvShardSectionLayoutBuild(keys[k], slots[s], 12288u, aligns[s], caps[c]);
				if ( caps[c] < aligns[s] )
				{
					ok &= layout.chunks == 0u ? 1u : 0u;
					continue;
				}
				ok &= layout.chunks != 0u && layout.chunk_bytes % slots[s] == 0u && layout.chunk_units % aligns[s] == 0u &&
					layout.chunk_units <= caps[c] / aligns[s] * aligns[s] &&
					(uint64_t)layout.chunks * layout.chunk_bytes >= keys[k] * slots[s] &&
					(uint64_t)(layout.chunks - 1u) * layout.chunk_bytes < keys[k] * slots[s] + (uint64_t)aligns[s] * 12288u * layout.chunks ? 1u : 0u;
			}
	HostCheck(ok != 0u, "section layouts: whole slots per chunk, aligned units under the cap, balanced chunks that cover every key");
	HostCheck(SparkKvShardSectionLayoutBuild(10912u, 1152u, 12288u, 3u, 1023u).chunks == 1u &&
		SparkKvShardSectionLayoutBuild(10913u, 1152u, 12288u, 3u, 1023u).chunks == 2u,
		"one 1023-unit chunk holds 10912 latent keys; the next key opens a second chunk");
	for ( k = 0u; k < 3u; k++ )
	{
		SparkKvShard shard = { 16u, 0u, 1u };
		SparkKvShardSectionLayout layout = SparkKvShardSectionLayoutBuild(keys[k + 5u], 1152u, 12288u, 3u, 1023u);
		uint32_t position, bad = 0u;
		for ( position = 0u; position < (uint32_t)(keys[k + 5u] * 16u); position += 37u )
		{
			uint64_t local = position / 16u, byte = local * 1152u, owner = position % 16u;
			uint64_t expect = ((byte / layout.chunk_bytes) * 16u * layout.chunk_bytes + owner * layout.chunk_bytes + byte % layout.chunk_bytes) / 1152u;
			bad += SparkKvShardSectionSlot(shard, layout, position) != expect ? 1u : 0u;
		}
		HostCheck(bad == 0u, "section slot equals the brute-force [chunk][rank][bytes] address");
	}
	printf("%s section layouts\n", host_failures == 0 ? "PASS" : "FAIL");
}

static void HostRemapCase(uint32_t width, uint32_t degree, uint32_t first, uint32_t rows, uint32_t cap_units, uint32_t gap, uint32_t duplicates)
{
	const uint32_t slot_bytes = width * 2u, page_bytes = slot_bytes * HOST_PAGE;
	const uint32_t total_rows = rows + duplicates;
	uint32_t *wave_position = (uint32_t *)malloc(total_rows * sizeof(uint32_t));
	uint32_t index, rank, position, context, old_bound, pages, capacity, align, keys_cnt;
	uint32_t *table, *token_sequence, *token_position, *remap;
	uint32_t list[1] = { 0u }, offset[1] = { 0u }, old_arr[1];
	uint16_t *values, *wave_rows;
	uint8_t *replicated, *packed, *received;
	SparkKvShard shard = { degree, 0u, 1u };
	SparkKvShardSectionLayout layout;
	uint64_t pool_bytes, chunk, received_bytes;
	LmKvAccessError error;
	LmKvView view, remapped;
	char label[128];
	for ( index = 0u; index < rows; index++ )
		wave_position[index] = first + index + (gap != 0u && index >= rows / 2u ? gap : 0u);
	for ( index = 0u; index < duplicates; index++ )
		wave_position[rows + index] = wave_position[rows - 1u];
	context = wave_position[total_rows - 1u] + 1u;
	old_bound = gap == 0u ? first : context;
	pages = (context + HOST_PAGE - 1u) / HOST_PAGE;
	capacity = context + 64u;
	align = slot_bytes % 1152u == 0u ? 3u : 1u;
	old_arr[0] = old_bound;
	table = (uint32_t *)malloc(pages * sizeof(uint32_t));
	token_sequence = (uint32_t *)calloc(context, sizeof(uint32_t));
	token_position = (uint32_t *)malloc(context * sizeof(uint32_t));
	remap = (uint32_t *)calloc(capacity, sizeof(uint32_t));
	values = (uint16_t *)malloc((size_t)((uint64_t)context * width * sizeof(uint16_t)));
	replicated = (uint8_t *)calloc(1u, (size_t)((uint64_t)pages * page_bytes));
	snprintf(label, sizeof(label), "width%u degree%u first%u rows%u gap%u duplicates%u cap%u", width, degree, first, rows, gap, duplicates, cap_units);
	for ( index = 0u; index < pages; index++ )
		table[index] = index;
	for ( index = pages; index > 1u; index-- )
	{
		uint32_t pick = HostNext() % index, swap = table[index - 1u];
		table[index - 1u] = table[pick];
		table[pick] = swap;
	}
	for ( index = 0u; index < context; index++ )
		token_position[index] = index;
	for ( index = 0u; index < context * width; index++ )
		values[index] = (uint16_t)HostNext();
	LmKvAccessErrorReset(&error);
	HostCheck(LmKvViewInitialize(&view, replicated, table, pages, 1u, pages, &error) == 0, "remap replicated view");
	HostCheck(LmKvStoreLaunchC(view, values, token_sequence, token_position, context, width, HOST_PAGE, page_bytes, slot_bytes, 0) == SPARK_GPU_SUCCESS, "remap replicated store");
	keys_cnt = SparkKvShardGatherKeys(shard, old_bound);
	layout = SparkKvShardSectionLayoutBuild(keys_cnt, slot_bytes, 12288u, align, cap_units);
	pool_bytes = (uint64_t)degree * layout.chunks * layout.chunk_bytes;
	received_bytes = pool_bytes + (uint64_t)total_rows * slot_bytes;
	packed = (uint8_t *)malloc((size_t)((uint64_t)layout.chunks * layout.chunk_bytes + slot_bytes));
	received = (uint8_t *)malloc((size_t)received_bytes);
	memset(packed, 0x5a, (size_t)((uint64_t)layout.chunks * layout.chunk_bytes + slot_bytes));
	memset(received, 0xa5, (size_t)received_bytes);
	for ( rank = 0u; rank < degree; rank++ )
	{
		uint8_t *pool = (uint8_t *)calloc(1u, (size_t)SparkKvShardPoolBytes(shard, HOST_PAGE, slot_bytes, pages));
		LmKvShardView local;
		shard.rank = rank;
		HostCheck(LmKvShardViewInitC(&local, HOST_PAGE, 1u, pool, table, pages, 1u, pages, &error, shard) == 0, "remap shard view");
		HostCheck(LmKvShardStoreLaunchC(local, values, token_sequence, token_position, context, width, HOST_PAGE, page_bytes, slot_bytes, 0) == SPARK_GPU_SUCCESS, "remap shard store");
		if ( keys_cnt != 0u )
			HostCheck(LmKvShardGatherPackRangeLaunchC(local, list, offset, old_arr, 1u, 0u, LM_KV_SHARD_KEYS_ALL, keys_cnt, packed, HOST_PAGE, page_bytes, slot_bytes, 0) == SPARK_GPU_SUCCESS, "old-context pack launch");
		for ( chunk = 0u; chunk < layout.chunks; chunk++ )
			memcpy(received + (chunk * degree + rank) * layout.chunk_bytes, packed + chunk * layout.chunk_bytes, (size_t)layout.chunk_bytes);
		free(pool);
	}
	wave_rows = (uint16_t *)malloc((size_t)((uint64_t)total_rows * width * sizeof(uint16_t)));
	for ( index = 0u; index < total_rows; index++ )
		memcpy(wave_rows + (uint64_t)index * width, values + (uint64_t)wave_position[index] * width, (size_t)width * 2u);
	memcpy(received + pool_bytes, wave_rows, (size_t)((uint64_t)total_rows * slot_bytes));
	shard.rank = 0u;
	HostCheck(LmKvShardRemapLaunchC(shard, layout, old_arr, capacity, remap, 0) == SPARK_GPU_SUCCESS, "old-context remap launch");
	HostCheck(LmKvRowsRemapLaunchC(wave_position, total_rows, (uint32_t)(pool_bytes / slot_bytes), capacity, remap, &error, 0) == SPARK_GPU_SUCCESS, "row overlay launch");
	HostCheck(LmKvViewInitialize(&remapped, received, remap, capacity, 1u, (uint32_t)(received_bytes / slot_bytes), &error) == 0, "remap view");
	for ( position = 0u; position < context; position++ )
	{
		const uint8_t *full = replicated + (uint64_t)table[position / HOST_PAGE] * page_bytes + (uint64_t)(position % HOST_PAGE) * slot_bytes;
		const uint8_t *seen = H2KvSlotRequired(remapped, 0u, position, position, (uint32_t)LM_KV_ACCESS_READ, 1u, slot_bytes, slot_bytes);
		if ( seen == 0 || memcmp(full, seen, slot_bytes) != 0 )
		{
			HostCheck(0, "every position read through the remap holds the replicated bytes");
			break;
		}
	}
	HostCheck(error.error_code == LM_FRAME_ERROR_NONE, "no KV access error inside the context");
	HostCheck(H2KvSlotRequired(remapped, 0u, context, context, (uint32_t)LM_KV_ACCESS_READ, 1u, slot_bytes, slot_bytes) == 0 && error.error_code != LM_FRAME_ERROR_NONE,
		"a position past the context fails loudly");
	printf("%s remap %s: %u old keys per rank in %u chunk(s) of %llu bytes\n", host_failures == 0 ? "PASS" : "FAIL", label, keys_cnt, layout.chunks, (unsigned long long)layout.chunk_bytes);
	free(wave_rows); free(received); free(packed); free(replicated); free(values);
	free(remap); free(token_position); free(token_sequence); free(table); free(wave_position);
}

static void HostQueryPack(void)
{
	const uint32_t rows = 3u, heads = 4u;
	uint16_t *latent = (uint16_t *)malloc((size_t)((uint64_t)rows * heads * 512u * sizeof(uint16_t)));
	uint16_t *rope = (uint16_t *)malloc((size_t)((uint64_t)rows * heads * 64u * sizeof(uint16_t)));
	uint16_t *packed = (uint16_t *)malloc((size_t)((uint64_t)rows * heads * 576u * sizeof(uint16_t)));
	uint32_t row, head, element, ok = 1u;
	for ( element = 0u; element < rows * heads * 512u; element++ )
		latent[element] = (uint16_t)HostNext();
	for ( element = 0u; element < rows * heads * 64u; element++ )
		rope[element] = (uint16_t)HostNext();
	HostCheck(H2LatentShardQueryPack(512u, 64u, latent, rope, heads, rows, packed) == SPARK_GPU_SUCCESS, "query pack launch");
	for ( row = 0u; row < rows; row++ )
		for ( head = 0u; head < heads; head++ )
			for ( element = 0u; element < 576u; element++ )
				if ( packed[((uint64_t)row * heads + head) * 576u + element] != (element < 512u ? latent[((uint64_t)row * heads + head) * 512u + element] : rope[((uint64_t)row * heads + head) * 64u + element - 512u]) )
					ok = 0u;
	HostCheck(ok != 0u, "the packed query is each head's latent followed by its rope part");
	free(packed); free(rope); free(latent);
}

int main(void)
{
	static const uint32_t ctx_a[2] = { 777u, 3000u };
	static const uint32_t ctx_b[3] = { 5000u, 64u, 1u };
	static const uint32_t ctx_c[1] = { 130u };
	static const uint32_t ctx_d[2] = { 9000u, 1300u };
	H2EmuInstall();
	HostMergeCase(2100u, 16u, 0u);
	HostMergeCase(9000u, 16u, 0u);
	HostMergeCase(9000u, 16u, 5u);
	HostMergeCase(36000u, 16u, 0u);
	HostMergeCase(36000u, 16u, 3u);
	HostMergeCase(36000u, 4u, 7u);
	HostCandidateTopkCase(512u, 16u, 512u, 512u, 65536u, 3u, 8192u, 64u, 1u);
	HostCandidateTopkCase(512u, 16u, 512u, 512u, 65536u, 3u, 8192u, 0u, 1u);
	HostCandidateTopkCase(512u, 16u, 512u, 512u, 65536u, 2u, 300u, 0u, 1u);
	HostCandidateTopkCase(512u, 16u, 512u, 512u, 4096u, 3u, 900u, 5u, 1u);
	HostCandidateTopkCase(512u, 16u, 512u, 512u, 65536u, 3u, 511u, 3u, 1u);
	HostCandidateTopkCase(512u, 16u, 512u, 512u, 65536u, 3u, 512u, 3u, 1u);
	HostCandidateTopkCase(512u, 16u, 512u, 512u, 65536u, 3u, 513u, 3u, 1u);
	HostCandidateTopkCase(512u, 16u, 512u, 512u, 300u, 2u, 200u, 0u, 1u);
	HostCandidateTopkCase(512u, 4u, 512u, 512u, 40000u, 3u, 2048u, 2u, 1u);
	HostCandidateTopkCase(2048u, 16u, 2048u, 2048u, 32768u, 2u, 32768u, 16u, 0u);
	HostCandidateTopkCase(2048u, 16u, 2048u, 2048u, 32768u, 2u, 1000u, 0u, 0u);
	HostCandidateTopkCase(2048u, 16u, 2048u, 2048u, 32768u, 2u, 20000u, 0u, 0u);
	HostGatherCase(576u, 16u, ctx_a, 2u, 0u, 0u);
	HostGatherCase(128u, 16u, ctx_b, 3u, 0u, 0u);
	HostGatherCase(576u, 4u, ctx_c, 1u, 0u, 0u);
	HostGatherCase(576u, 16u, ctx_d, 2u, 96u, 0u);
	HostGatherCase(128u, 16u, ctx_d, 2u, 48u, 1024u);
	HostSectionLayouts();
	HostRemapCase(576u, 16u, 8192u, 1024u, 1023u, 0u, 0u);
	HostRemapCase(128u, 16u, 8192u, 1024u, 1023u, 0u, 3u);
	HostRemapCase(576u, 16u, 0u, 700u, 1023u, 0u, 0u);
	HostRemapCase(576u, 4u, 3001u, 777u, 1023u, 0u, 1u);
	HostRemapCase(576u, 16u, 175000u, 64u, 1023u, 0u, 0u);
	HostRemapCase(128u, 16u, 70001u, 1024u, 1008u, 0u, 0u);
	HostRemapCase(576u, 16u, 5000u, 300u, 1023u, 17u, 2u);
	HostQueryPack();
	if ( host_failures != 0 )
	{
		printf("FAIL index shard host: %d failure(s)\n", host_failures);
		return 1;
	}
	printf("PASS index shard host: per-rank top-k candidates merge to exactly the replicated selection (ties included), gathered keys unpack to the replicated bytes, queries pack latent then rope\n");
	return 0;
}
