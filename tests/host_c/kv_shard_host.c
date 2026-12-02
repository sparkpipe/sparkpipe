#include "tests/host_c/h2_emu.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/attn_shard.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HOST_PAGE 64u
#define HOST_LATENT 512u
#define HOST_DENSE_LIMIT 2048u
#define HOST_SELECTED 2051u

static uint32_t host_state = 20260928u;
static int host_failures;

static uint32_t HostNext(void)
{
	host_state = host_state * 1664525u + 1013904223u;
	return host_state;
}

static float HostSigned(void)
{
	return (float)((int32_t)(HostNext() >> 20u) - 2048) / 2048.0f;
}

static uint16_t HostBf16(float value)
{
	uint32_t bits;
	memcpy(&bits, &value, 4u);
	return (uint16_t)((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

static double HostFloat(uint16_t value)
{
	uint32_t bits = (uint32_t)value << 16u;
	float result;
	memcpy(&result, &bits, 4u);
	return (double)result;
}

static void HostCheck(int condition, const char *what)
{
	if ( condition != 0 )
		return;
	printf("FAIL %s\n", what);
	host_failures++;
}

typedef struct HostCase
{
	uint32_t rows, context, degree, heads_per_rank, grain, shared;
} HostCase;

static void HostGatherKeys(
	HostCase test, uint32_t rope, uint8_t *const *shards, const uint32_t *table,
	uint32_t pages_per_sequence, uint32_t pages,
	const uint32_t *sequences, const uint32_t *contexts, const uint32_t *row_position,
	const uint32_t *selected, const uint16_t *query, uint64_t query_stride,
	float scale, const float *receive, size_t receive_floats, uint64_t rank_stride,
	LmKvAccessError *error)
{
	const uint32_t width = HOST_LATENT + rope;
	const uint32_t slot_bytes = width * 2u;
	const uint32_t page_bytes = slot_bytes * HOST_PAGE;
	const uint32_t sequence_count = test.shared != 0u ? 1u : test.rows;
	uint32_t *list = (uint32_t *)calloc(sequence_count, sizeof(uint32_t));
	uint32_t *offset = (uint32_t *)calloc(test.rows, sizeof(uint32_t));
	uint32_t *context = (uint32_t *)calloc(test.rows, sizeof(uint32_t));
	float *gathered_receive = (float *)malloc(receive_floats * sizeof(float));
	uint8_t *keys;
	LmKvView pages_view;
	SparkKvShard shard = { test.degree, 0u, test.grain };
	uint32_t index, rank, source, total = 0u, most = 0u;
	size_t f;
	for ( f = 0u; f < receive_floats; ++f )
		gathered_receive[f] = -1.0f;
	for ( index = 0u; index < sequence_count; index++ )
	{
		uint32_t count = SparkKvShardGatherKeys(shard, contexts[index]);
		list[index] = index;
		offset[index] = total;
		context[index] = contexts[index];
		total += count;
		most = count > most ? count : most;
	}
	keys = (uint8_t *)malloc((size_t)((uint64_t)test.degree * total * slot_bytes));
	memset(keys, 0xa5, (size_t)((uint64_t)test.degree * total * slot_bytes));
	HostCheck(LmKvViewInitialize(&pages_view, shards[0], table, pages_per_sequence, test.rows, pages, error) == 0, "gather pages view");
	for ( rank = 0u; rank < test.degree; rank++ )
	{
		LmKvShardView local;
		shard.rank = rank;
		HostCheck(LmKvShardViewInitC(&local, HOST_PAGE, 1u, shards[rank], table, pages_per_sequence, test.rows, pages, error, shard) == 0, "pack view");
		HostCheck(LmKvShardGatherPackRangeLaunchC(local, list, offset, context, sequence_count, 0u, LM_KV_SHARD_KEYS_ALL, most, keys + (uint64_t)rank * total * slot_bytes, HOST_PAGE, page_bytes, slot_bytes, 0) == SPARK_GPU_SUCCESS, "pack launch");
	}
	for ( rank = 0u; rank < test.degree; rank++ )
		for ( source = 0u; source < test.degree; source++ )
		{
			LmKvShardGatherView view;
			shard.rank = source;
			HostCheck(LmKvShardGatherViewInitC(&view, HOST_PAGE, 1u, pages_view, shard, keys + (uint64_t)source * total * slot_bytes, offset, context) == 0, "gather view");
			HostCheck(LmLatentShardPartialHeadsLaunchC(HOST_PAGE, page_bytes, slot_bytes, HOST_LATENT, rope, LmKvShardGatherToAnyView(view),
				query + (uint64_t)rank * query_stride, (uint64_t)test.rows * test.heads_per_rank * width, test.heads_per_rank, test.heads_per_rank,
				sequences, contexts, row_position, selected, HOST_SELECTED, HOST_DENSE_LIMIT, scale,
				gathered_receive + ((uint64_t)rank * test.degree + source) * rank_stride,
				(uint64_t)test.rows * test.heads_per_rank * LM_LATENT_SHARD_RECORD_FLOATS(HOST_LATENT), test.heads_per_rank, 1u, test.rows, 0,
				0, 0, 4u, 0, 0) == SPARK_GPU_SUCCESS, "own-heads partial launch");
		}
	HostCheck(error->error_code == LM_FRAME_ERROR_NONE, "no KV access error in the gathered-key path");
	HostCheck(memcmp(gathered_receive, receive, receive_floats * sizeof(float)) == 0, "partials over gathered keys equal the all-to-all partials bit for bit");
	free(keys);
	free(gathered_receive);
	free(context);
	free(offset);
	free(list);
}

static void HostRunCase(HostCase test, uint32_t rope)
{
	const uint32_t width = HOST_LATENT + rope, record = HOST_LATENT + 2u;
	const uint32_t slot_bytes = width * 2u, page_bytes = slot_bytes * HOST_PAGE;
	const uint32_t heads = test.heads_per_rank * test.degree;
	const uint32_t pages_per_sequence = (test.context + HOST_PAGE - 1u) / HOST_PAGE;
	const uint32_t pages = pages_per_sequence * test.rows;
	const uint64_t tokens = (uint64_t)test.rows * test.context;
	const float scale = 1.0f / sqrtf((float)width);
	const uint64_t rank_stride = (uint64_t)test.rows * test.heads_per_rank * record;
	const uint64_t query_stride = (uint64_t)test.rows * test.heads_per_rank * width;
	const size_t send_floats = (size_t)((uint64_t)test.degree * test.degree * rank_stride);
	const size_t out_u16s = (size_t)((uint64_t)test.degree * test.rows * test.heads_per_rank * HOST_LATENT);
	const size_t rep_bytes = (size_t)((uint64_t)pages * page_bytes);
	uint32_t *table = (uint32_t *)malloc(pages * sizeof(uint32_t));
	uint32_t *order = (uint32_t *)malloc(pages * sizeof(uint32_t));
	uint32_t *contexts = (uint32_t *)malloc(test.rows * sizeof(uint32_t));
	uint32_t *row_position = (uint32_t *)malloc(test.rows * sizeof(uint32_t));
	uint32_t *sequences = (uint32_t *)malloc(test.rows * sizeof(uint32_t));
	uint32_t *token_sequence = (uint32_t *)malloc((size_t)tokens * sizeof(uint32_t));
	uint32_t *token_position = (uint32_t *)malloc((size_t)tokens * sizeof(uint32_t));
	uint32_t *selected = (uint32_t *)malloc((size_t)((uint64_t)test.rows * HOST_SELECTED * sizeof(uint32_t)));
	uint16_t *values = (uint16_t *)malloc((size_t)(tokens * width * sizeof(uint16_t)));
	uint16_t *query = (uint16_t *)malloc((size_t)((uint64_t)heads * test.rows * width * sizeof(uint16_t)));
	uint8_t *replicated = (uint8_t *)calloc(1u, rep_bytes);
	uint8_t *shards[SPARK_KV_SHARD_MAX_DEGREE];
	size_t shard_sizes[SPARK_KV_SHARD_MAX_DEGREE];
	float *oracle_send = (float *)calloc(send_floats, sizeof(float));
	float *shard_send = (float *)calloc(send_floats, sizeof(float));
	float *receive = (float *)calloc(send_floats, sizeof(float));
	uint16_t *oracle_out = (uint16_t *)calloc(out_u16s, sizeof(uint16_t));
	uint16_t *shard_out = (uint16_t *)calloc(out_u16s, sizeof(uint16_t));
	uint16_t *gather_out = (uint16_t *)calloc(out_u16s, sizeof(uint16_t));
	LmKvAccessError error;
	LmKvView view;
	SparkKvShard shard;
	uint64_t shard_bytes = 0u, owned_tokens = 0u, idx64;
	uint32_t row, page, rank, index, listed = 0u;
	double worst = 0.0;
	char label[160];

	snprintf(label, sizeof(label), "B%u ctx%u degree%u heads%u grain%u rope%u%s",
		test.rows, test.context, test.degree, heads, test.grain, rope, test.shared != 0u ? " one-sequence" : "");
	memset(selected, 0xff, (size_t)((uint64_t)test.rows * HOST_SELECTED * sizeof(uint32_t)));
	for ( page = 0u; page < pages; page++ )
		order[page] = page;
	for ( page = pages; page > 1u; page-- )
	{
		uint32_t pick = HostNext() % page, swap = order[page - 1u];
		order[page - 1u] = order[pick];
		order[pick] = swap;
	}
	for ( row = 0u; row < test.rows; row++ )
	{
		sequences[row] = row;
		contexts[row] = test.context - (row * 37u) % (test.context / 4u);
		row_position[row] = contexts[row] - 1u;
		for ( page = 0u; page < pages_per_sequence; page++ )
			table[row * pages_per_sequence + page] = order[row * pages_per_sequence + page];
		for ( index = 0u; index < test.context; index++ )
		{
			token_sequence[(uint64_t)row * test.context + index] = row;
			token_position[(uint64_t)row * test.context + index] = index;
		}
		if ( contexts[row] > HOST_DENSE_LIMIT )
		{
			uint32_t pools = contexts[row] / 4u, chosen = 0u, start = HostNext() % pools;
			listed++;
			for ( index = 0u; index < pools && chosen < HOST_SELECTED / 4u; index++ )
			{
				uint32_t pool = (start + index * 7919u) % pools, token;
				for ( token = 0u; token < 4u; token++ )
					selected[(uint64_t)row * HOST_SELECTED + chosen * 4u + token] = pool * 4u + token;
				chosen++;
			}
			for ( index = 0u; index < contexts[row] % 4u; index++ )
				selected[(uint64_t)row * HOST_SELECTED + chosen * 4u + index] = pools * 4u + index;
		}
	}
	if ( test.shared != 0u )
	{
		for ( row = 0u; row < test.rows; row++ )
		{
			sequences[row] = 0u;
			row_position[row] = test.context - test.rows + row;
			if ( row != 0u )
				contexts[row] = 0u;
		}
		contexts[0] = test.context;
	}
	for ( idx64 = 0u; idx64 < tokens * width; idx64++ )
		values[idx64] = HostBf16(HostSigned());
	for ( idx64 = 0u; idx64 < (uint64_t)heads * test.rows * width; idx64++ )
		query[idx64] = HostBf16(HostSigned());
	LmKvAccessErrorReset(&error);
	HostCheck(LmKvViewInitialize(&view, replicated, table, pages_per_sequence, test.rows, pages, &error) == 0, "replicated view");
	HostCheck(LmKvStoreLaunchC(view, values, token_sequence, token_position, (uint32_t)tokens, width, HOST_PAGE, page_bytes, slot_bytes, 0) == SPARK_GPU_SUCCESS, "replicated store launch");
	for ( rank = 0u; rank < test.degree; rank++ )
	{
		LmKvShardView local;
		LmKvShardReplicaView replica;
		shard.degree = test.degree;
		shard.rank = rank;
		shard.grain = test.grain;
		shard_sizes[rank] = (size_t)SparkKvShardPoolBytes(shard, HOST_PAGE, slot_bytes, pages);
		shards[rank] = (uint8_t *)calloc(1u, shard_sizes[rank]);
		shard_bytes += shard_sizes[rank];
		HostCheck((uint64_t)shard_sizes[rank] * test.degree == rep_bytes, "per-rank KV bytes are total / degree");
		HostCheck(LmKvShardViewInitC(&local, HOST_PAGE, 1u, shards[rank], table, pages_per_sequence, test.rows, pages, &error, shard) == 0, "shard view");
		HostCheck(H2KvShardReplicaViewInit(&replica, HOST_PAGE, 1u, view, shard) == 0, "replica view");
		HostCheck(LmKvShardStoreLaunchC(local, values, token_sequence, token_position, (uint32_t)tokens, width, HOST_PAGE, page_bytes, slot_bytes, 0) == SPARK_GPU_SUCCESS, "shard store launch");
		for ( idx64 = 0u; idx64 < tokens; idx64++ )
		{
			uint32_t pos = token_position[idx64], seq_row = token_sequence[idx64];
			const uint8_t *full = replicated + (uint64_t)table[seq_row * pages_per_sequence + pos / HOST_PAGE] * page_bytes + (uint64_t)(pos % HOST_PAGE) * slot_bytes;
			const uint8_t *part = shards[rank] + (uint64_t)table[seq_row * pages_per_sequence + pos / HOST_PAGE] * SparkKvShardPageBytes(shard, HOST_PAGE, slot_bytes) + (uint64_t)SparkKvShardSlotInPage(shard, HOST_PAGE, pos) * slot_bytes;
			if ( SparkKvShardOwns(shard, pos) == 0u )
				continue;
			owned_tokens++;
			if ( memcmp(full, part, slot_bytes) != 0 )
			{
				HostCheck(0, "an owned slot holds the replicated bytes");
				break;
			}
		}
		HostCheck(LmLatentShardPartialHeadsLaunchC(HOST_PAGE, page_bytes, slot_bytes, HOST_LATENT, rope, H2KvShardReplicaToAnyView(replica),
			query, query_stride, test.heads_per_rank, heads, sequences, contexts, row_position, selected, HOST_SELECTED, HOST_DENSE_LIMIT, scale,
			oracle_send + (uint64_t)rank * test.degree * rank_stride, rank_stride, test.heads_per_rank, 1u, test.rows, 0, 0, 0, 4u, 0, 0) == SPARK_GPU_SUCCESS, "oracle partial launch");
		HostCheck(LmLatentShardPartialHeadsLaunchC(HOST_PAGE, page_bytes, slot_bytes, HOST_LATENT, rope, LmKvShardToAnyView(local),
			query, query_stride, test.heads_per_rank, heads, sequences, contexts, row_position, selected, HOST_SELECTED, HOST_DENSE_LIMIT, scale,
			shard_send + (uint64_t)rank * test.degree * rank_stride, rank_stride, test.heads_per_rank, 1u, test.rows, 0, 0, 0, 4u, 0, 0) == SPARK_GPU_SUCCESS, "shard partial launch");
	}
	HostCheck(error.error_code == LM_FRAME_ERROR_NONE, "no KV access error");
	HostCheck(owned_tokens == tokens && shard_bytes == rep_bytes, "every token is stored on exactly one rank");
	HostCheck(memcmp(oracle_send, shard_send, send_floats * sizeof(float)) == 0, "sharded partials equal the replicated-storage oracle bit for bit");
	for ( rank = 0u; rank < test.degree; rank++ )
	{
		uint32_t source;
		for ( source = 0u; source < test.degree; source++ )
			memcpy(receive + ((uint64_t)rank * test.degree + source) * rank_stride, shard_send + ((uint64_t)source * test.degree + rank) * rank_stride, (size_t)rank_stride * sizeof(float));
	}
	HostGatherKeys(test, rope, shards, table, pages_per_sequence, pages, sequences, contexts, row_position, selected, query, query_stride, scale, receive, send_floats, rank_stride, &error);
	for ( rank = 0u; rank < test.degree; rank++ )
	{
		uint32_t source;
		for ( source = 0u; source < test.degree; source++ )
			memcpy(receive + ((uint64_t)rank * test.degree + source) * rank_stride, shard_send + ((uint64_t)source * test.degree + rank) * rank_stride, (size_t)rank_stride * sizeof(float));
		HostCheck(LmLatentShardMergeLaunchC(HOST_LATENT, receive + (uint64_t)rank * test.degree * rank_stride, rank_stride, test.degree, test.heads_per_rank, shard_out + (uint64_t)rank * test.rows * test.heads_per_rank * HOST_LATENT, test.rows, 0, 0) == SPARK_GPU_SUCCESS, "merge after all-to-all");
		HostCheck(LmLatentShardMergeLaunchC(HOST_LATENT, shard_send + (uint64_t)rank * rank_stride, (uint64_t)test.degree * rank_stride, test.degree, test.heads_per_rank, gather_out + (uint64_t)rank * test.rows * test.heads_per_rank * HOST_LATENT, test.rows, 0, 0) == SPARK_GPU_SUCCESS, "merge after all-gather");
		for ( source = 0u; source < test.degree; source++ )
			memcpy(receive + ((uint64_t)rank * test.degree + source) * rank_stride, oracle_send + ((uint64_t)source * test.degree + rank) * rank_stride, (size_t)rank_stride * sizeof(float));
		HostCheck(LmLatentShardMergeLaunchC(HOST_LATENT, receive + (uint64_t)rank * test.degree * rank_stride, rank_stride, test.degree, test.heads_per_rank, oracle_out + (uint64_t)rank * test.rows * test.heads_per_rank * HOST_LATENT, test.rows, 0, 0) == SPARK_GPU_SUCCESS, "oracle merge");
	}
	HostCheck(memcmp(oracle_out, shard_out, out_u16s * 2u) == 0, "merged output equals the oracle bit for bit");
	HostCheck(memcmp(gather_out, shard_out, out_u16s * 2u) == 0, "all-gather and all-to-all layouts merge to the same bits");
	for ( row = 0u; row < test.rows && test.shared == 0u; row++ )
	{
		uint32_t head, key_count = 0u;
		uint32_t *keys = (uint32_t *)malloc((size_t)(contexts[row] > HOST_SELECTED ? contexts[row] : HOST_SELECTED) * sizeof(uint32_t));
		double *scores;
		double result[HOST_LATENT];
		if ( contexts[row] > HOST_DENSE_LIMIT )
		{
			for ( index = 0u; index < HOST_SELECTED; index++ )
				if ( selected[(uint64_t)row * HOST_SELECTED + index] <= row_position[row] )
					keys[key_count++] = selected[(uint64_t)row * HOST_SELECTED + index];
		}
		else
		{
			for ( index = 0u; index < contexts[row]; index++ )
				keys[key_count++] = index;
		}
		scores = (double *)malloc((size_t)(key_count != 0u ? key_count : 1u) * sizeof(double));
		for ( head = 0u; head < heads; head++ )
		{
			const uint16_t *q = query + (uint64_t)(head / test.heads_per_rank) * query_stride + ((uint64_t)row * test.heads_per_rank + head % test.heads_per_rank) * width;
			const uint16_t *out = shard_out + (uint64_t)(head / test.heads_per_rank) * test.rows * test.heads_per_rank * HOST_LATENT + ((uint64_t)row * test.heads_per_rank + head % test.heads_per_rank) * HOST_LATENT;
			double top = -1.0e300, total = 0.0;
			uint32_t key, element;
			for ( element = 0u; element < HOST_LATENT; element++ )
				result[element] = 0.0;
			for ( key = 0u; key < key_count; key++ )
			{
				const uint16_t *k = values + ((uint64_t)row * test.context + keys[key]) * width;
				double dot = 0.0;
				for ( element = 0u; element < width; element++ )
					dot += HostFloat(q[element]) * HostFloat(k[element]);
				scores[key] = dot * scale;
				top = scores[key] > top ? scores[key] : top;
			}
			for ( key = 0u; key < key_count; key++ )
			{
				const uint16_t *k = values + ((uint64_t)row * test.context + keys[key]) * width;
				double weight = exp(scores[key] - top);
				total += weight;
				for ( element = 0u; element < HOST_LATENT; element++ )
					result[element] += weight * HostFloat(k[element]);
			}
			for ( element = 0u; element < HOST_LATENT; element++ )
			{
				double difference = fabs(result[element] / total - HostFloat(out[element]));
				worst = difference > worst ? difference : worst;
			}
		}
		free(scores);
		free(keys);
	}
	HostCheck(worst < 2.0e-3, "merged output matches the f64 attention reference");
	printf("%s %s: listed rows %u, per-rank KV %llu of %llu bytes, worst |out-f64| %.2e\n",
		host_failures == 0 ? "PASS" : "FAIL", label, listed, (unsigned long long)shard_sizes[0], (unsigned long long)rep_bytes, worst);
	for ( rank = 0u; rank < test.degree; rank++ )
		free(shards[rank]);
	free(gather_out); free(shard_out); free(oracle_out);
	free(receive); free(shard_send); free(oracle_send);
	free(replicated); free(query); free(values);
	free(selected); free(token_position); free(token_sequence);
	free(sequences); free(row_position); free(contexts);
	free(order); free(table);
}

static void HostRejects(void)
{
	SparkKvShard shard;
	uint32_t degree, grain, valid = 1u;
	for ( degree = 1u; degree <= 16u; degree++ )
		for ( grain = 1u; grain <= 4u; grain++ )
		{
			shard.degree = degree;
			shard.rank = degree - 1u;
			shard.grain = grain;
			if ( SparkKvShardValid(shard, HOST_PAGE) != (HOST_PAGE % (degree * grain) == 0u ? 1u : 0u) )
				valid = 0u;
		}
	shard.degree = 32u;
	shard.rank = 0u;
	shard.grain = 1u;
	HostCheck(valid != 0u && SparkKvShardValid(shard, HOST_PAGE) == 0u, "a shard that cannot split a page is refused");
	shard.degree = 16u;
	shard.rank = 16u;
	HostCheck(SparkKvShardValid(shard, HOST_PAGE) == 0u, "a rank outside the degree is refused");
	for ( degree = 1u; degree <= 16u; degree *= 2u )
		for ( grain = 1u; grain <= 4u; grain *= 2u )
		{
			uint32_t keys, rank, local, total;
			shard.degree = degree;
			shard.grain = grain;
			for ( keys = 0u; keys < 300u; keys++ )
			{
				total = 0u;
				for ( rank = 0u; rank < degree; rank++ )
				{
					shard.rank = rank;
					for ( local = 0u; local < SparkKvShardLocalKeys(shard, keys); local++ )
						if ( SparkKvShardOwner(shard, SparkKvShardLocalPosition(shard, local)) != rank || SparkKvShardLocalPosition(shard, local) >= keys )
							valid = 0u;
					total += SparkKvShardLocalKeys(shard, keys);
				}
				if ( total != keys )
					valid = 0u;
			}
		}
	HostCheck(valid != 0u, "local key enumeration covers every position once, on its owner");
}

static void HostForeign(uint32_t rope)
{
	const uint32_t width = HOST_LATENT + rope;
	const uint32_t slot_bytes = width * 2u, page_bytes = slot_bytes * HOST_PAGE;
	uint8_t *pool = (uint8_t *)calloc(1u, page_bytes);
	uint32_t table = 0u, sequence = 0u, context = 64u, position = 1u;
	uint16_t *query = (uint16_t *)calloc(width, sizeof(uint16_t));
	float *partials = (float *)calloc((size_t)LM_LATENT_SHARD_RECORD_FLOATS(HOST_LATENT) * 2u, sizeof(float));
	uint32_t list[1] = { 1u };
	LmKvAccessError error;
	LmKvShardView view;
	SparkKvShard shard = { 2u, 0u, 1u };
	LmKvAccessErrorReset(&error);
	HostCheck(LmKvShardViewInitC(&view, HOST_PAGE, 1u, pool, &table, 1u, 1u, 1u, &error, shard) == 0, "foreign view");
	HostCheck(LmKvShardStoreLaunchC(view, query, &sequence, &position, 1u, width, HOST_PAGE, page_bytes, slot_bytes, 0) == SPARK_GPU_SUCCESS, "foreign store launch");
	HostCheck(error.error_code == LM_FRAME_ERROR_NONE, "a store of a foreign position is skipped, not written");
	HostCheck(LmLatentShardPartialHeadsLaunchC(HOST_PAGE, page_bytes, slot_bytes, HOST_LATENT, rope, LmKvShardToAnyView(view),
		query, (uint64_t)width, 1u, 2u, &sequence, &context, &position, list, 1u, 0u, 1.0f,
		partials, (uint64_t)LM_LATENT_SHARD_RECORD_FLOATS(HOST_LATENT), 1u, 1u, 1u, 0, 0, 0, 1u, 0, 0) == SPARK_GPU_SUCCESS, "foreign partial launch");
	HostCheck(error.error_code == LM_FRAME_ERROR_NONE, "a selected foreign position is left to its owner");
	(void)H2KvShardSlot(view, sequence, position, 0u, (uint32_t)LM_KV_ACCESS_READ, HOST_PAGE, page_bytes, slot_bytes, 0u);
	HostCheck(error.error_code == LM_FRAME_ERROR_SHARD_NOT_OWNED && error.position == position, "reading a foreign position reports SHARD_NOT_OWNED");
	free(partials);
	free(query);
	free(pool);
}

int main(int argc, char **argv)
{
	H2EmuInstall();
	HostRejects();
	HostForeign(0u);
	if ( argc > 1 && strcmp(argv[1], "--full") == 0 )
	{
		HostRunCase((HostCase){ 1u, 1024u, 16u, 4u, 1u, 0u }, 0u);
		HostRunCase((HostCase){ 8u, 1024u, 16u, 4u, 1u, 0u }, 0u);
		HostRunCase((HostCase){ 1u, 8192u, 16u, 4u, 1u, 0u }, 0u);
		HostRunCase((HostCase){ 8u, 8192u, 16u, 4u, 1u, 0u }, 0u);
		HostRunCase((HostCase){ 4u, 1024u, 16u, 2u, 1u, 0u }, 64u);
		HostRunCase((HostCase){ 64u, 1024u, 16u, 4u, 1u, 0u }, 0u);
		HostRunCase((HostCase){ 16u, 742u, 16u, 4u, 1u, 1u }, 0u);
		HostRunCase((HostCase){ 4u, 1024u, 16u, 6u, 1u, 0u }, 64u);
		HostRunCase((HostCase){ 8u, 2300u, 16u, 4u, 1u, 1u }, 0u);
	}
	else
	{
		HostRunCase((HostCase){ 1u, 300u, 16u, 1u, 1u, 0u }, 0u);
		HostRunCase((HostCase){ 1u, 2200u, 16u, 1u, 1u, 0u }, 0u);
		HostRunCase((HostCase){ 1u, 200u, 16u, 1u, 1u, 0u }, 64u);
		HostRunCase((HostCase){ 2u, 2100u, 4u, 1u, 1u, 0u }, 0u);
		HostRunCase((HostCase){ 1u, 500u, 2u, 2u, 4u, 0u }, 0u);
		HostRunCase((HostCase){ 4u, 300u, 16u, 1u, 1u, 1u }, 0u);
		HostRunCase((HostCase){ 3u, 2100u, 4u, 1u, 1u, 1u }, 0u);
		HostRunCase((HostCase){ 3u, 300u, 4u, 2u, 2u, 0u }, 0u);
		HostRunCase((HostCase){ 2u, 300u, 16u, 6u, 1u, 0u }, 64u);
	}
	if ( host_failures != 0 )
	{
		printf("FAIL %d checks\n", host_failures);
		return 1;
	}
	printf("PASS latent KV shard: per-rank bytes are total / degree, sharded store and attention equal the replicated oracle bit for bit, partials over gathered keys equal the all-to-all partials bit for bit, merged output matches f64\n");
	return 0;
}
