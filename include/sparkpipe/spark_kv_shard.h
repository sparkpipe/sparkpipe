#pragma once

#include <stdint.h>

#define SPARK_KV_SHARD_MAX_DEGREE 16u
#define SPARK_KV_SHARD_SLICE_ALIGN 16u
#define SPARK_KV_SHARD_ROUND_NS 40000u
#define SPARK_KV_SHARD_WIRE_BYTES_PER_US 25000u

typedef struct SparkKvShard {
	uint32_t degree;
	uint32_t rank;
	uint32_t grain;
} SparkKvShard;

typedef struct SparkKvShardExchangePlan {
	uint64_t query_bytes_per_rank;
	uint64_t query_wire_bytes_per_rank;
	uint32_t query_rounds;
	uint64_t partial_bytes_per_peer;
	uint64_t partial_slice_bytes;
	uint32_t partial_slice_rounds;
	uint64_t partial_slice_wire_bytes_per_rank;
	uint32_t partial_gather_rounds;
	uint64_t partial_gather_wire_bytes_per_rank;
} SparkKvShardExchangePlan;

typedef struct SparkKvShardGatherReq {
	SparkKvShard shard;
	const uint32_t *row_sequence;
	const uint32_t *row_position;
	uint32_t rows;
	uint32_t *list;
	uint32_t *key_offset;
	uint32_t *key_context;
	uint64_t *total_keys;
	uint32_t *most_keys;
} SparkKvShardGatherReq;

typedef struct SparkKvShardExchReq {
	uint32_t rows;
	uint32_t heads_per_rank;
	uint32_t query_width;
	uint32_t value_width;
	uint32_t degree;
	uint64_t slot_payload_bytes;
	SparkKvShardExchangePlan *plan;
} SparkKvShardExchReq;

static inline uint32_t SparkKvShardValid(SparkKvShard shard, uint32_t page_slots)
{
	uint32_t span;
	if (shard.degree == 0u || shard.degree > SPARK_KV_SHARD_MAX_DEGREE || shard.rank >= shard.degree) {
		return 0u;
	}
	if (shard.grain == 0u || page_slots == 0u || shard.grain > page_slots / shard.degree) {
		return 0u;
	}
	span = shard.grain * shard.degree;
	return page_slots % span == 0u ? 1u : 0u;
}

static inline uint32_t SparkKvShardOwner(SparkKvShard shard, uint32_t position)
{
	return (position / shard.grain) % shard.degree;
}

static inline uint32_t SparkKvShardOwns(SparkKvShard shard, uint32_t position)
{
	return SparkKvShardOwner(shard, position) == shard.rank ? 1u : 0u;
}

static inline uint32_t SparkKvShardPageSlots(SparkKvShard shard, uint32_t page_slots)
{
	return page_slots / shard.degree;
}

static inline uint32_t SparkKvShardPageSlot(SparkKvShard shard, uint32_t page_slots, uint32_t position)
{
	uint32_t in_page = position % page_slots;
	return (in_page / (shard.grain * shard.degree)) * shard.grain + in_page % shard.grain;
}
#define SparkKvShardSlotInPage SparkKvShardPageSlot

static inline uint64_t SparkKvShardPageBytes(SparkKvShard shard, uint32_t page_slots, uint64_t slot_bytes)
{
	return (uint64_t)SparkKvShardPageSlots(shard, page_slots) * slot_bytes;
}

static inline uint64_t SparkKvShardPoolBytes(
	SparkKvShard shard,
	uint32_t page_slots,
	uint64_t slot_bytes,
	uint64_t pages)
{
	return pages * SparkKvShardPageBytes(shard, page_slots, slot_bytes);
}

static inline uint32_t SparkKvShardLocalKeys(SparkKvShard shard, uint32_t keys)
{
	uint32_t span = shard.grain * shard.degree;
	uint32_t rest = keys % span;
	uint32_t first = shard.rank * shard.grain;
	uint32_t tail = 0u;
	if (rest > first) {
		tail = (rest - first < shard.grain) ? (rest - first) : shard.grain;
	}
	return (keys / span) * shard.grain + tail;
}

static inline uint32_t SparkKvShardLocalPosition(SparkKvShard shard, uint32_t local)
{
	if (shard.degree == 1u) {
		return local;
	}
	return ((local / shard.grain) * shard.degree + shard.rank) * shard.grain + local % shard.grain;
}

static inline uint32_t SparkKvShardLocalIndex(SparkKvShard shard, uint32_t position)
{
	return (position / (shard.grain * shard.degree)) * shard.grain + position % shard.grain;
}

static inline uint32_t SparkKvShardGatherKeys(SparkKvShard shard, uint32_t keys)
{
	uint32_t span = shard.grain * shard.degree;
	return span == 0u ? 0u : (uint32_t)(((uint64_t)keys + span - 1u) / span) * shard.grain;
}

typedef struct SparkKvShardSectionLayout {
	uint64_t keys;
	uint64_t slot_bytes;
	uint64_t chunk_bytes;
	uint32_t chunk_units;
	uint32_t chunks;
} SparkKvShardSectionLayout;

static inline SparkKvShardSectionLayout SparkKvShardSecBuild(
	uint64_t keys,
	uint64_t slot_bytes,
	uint64_t unit_bytes,
	uint32_t align_units,
	uint32_t cap_units)
{
	SparkKvShardSectionLayout layout = {keys, slot_bytes, 0u, 0u, 0u};
	uint64_t units;
	uint64_t cap;
	uint64_t per;
	if (keys == 0u || slot_bytes == 0u || unit_bytes == 0u) {
		return layout;
	}
	if (align_units == 0u || cap_units < align_units ||
		((uint64_t)align_units * unit_bytes) % slot_bytes != 0u) {
		return layout;
	}
	cap = (uint64_t)cap_units / align_units * align_units;
	units = (keys * slot_bytes + unit_bytes - 1u) / unit_bytes;
	units = (units + align_units - 1u) / align_units * align_units;
	layout.chunks = (uint32_t)((units + cap - 1u) / cap);
	per = (units + layout.chunks - 1u) / layout.chunks;
	layout.chunk_units = (uint32_t)((per + align_units - 1u) / align_units * align_units);
	layout.chunk_bytes = (uint64_t)layout.chunk_units * unit_bytes;
	return layout;
}
#define SparkKvShardSectionLayoutBuild SparkKvShardSecBuild

static inline uint64_t SparkKvShardSectionSlot(
	SparkKvShard shard,
	SparkKvShardSectionLayout layout,
	uint32_t position)
{
	uint64_t byte = (uint64_t)SparkKvShardLocalIndex(shard, position) * layout.slot_bytes;
	return ((byte / layout.chunk_bytes) * shard.degree + SparkKvShardOwner(shard, position)) *
		(layout.chunk_bytes / layout.slot_bytes) +
		(byte % layout.chunk_bytes) / layout.slot_bytes;
}

static inline uint32_t sks_row_first(const uint32_t *row_sequence, uint32_t row)
{
	uint32_t other;
	uint32_t seq = row_sequence[row];
	for (other = 0u; other < row; other++) {
		if (row_sequence[other] == seq) {
			return 0u;
		}
	}
	return 1u;
}

static inline uint32_t sks_row_ctx(
	const uint32_t *row_sequence,
	const uint32_t *row_position,
	uint32_t row,
	uint32_t rows)
{
	uint32_t other;
	uint32_t seq = row_sequence[row];
	uint32_t context = 0u;
	for (other = row; other < rows; other++) {
		if (row_sequence[other] == seq && row_position[other] + 1u > context) {
			context = row_position[other] + 1u;
		}
	}
	return context;
}

static inline uint32_t SparkKvShardGather(const SparkKvShardGatherReq *req)
{
	uint32_t row;
	uint32_t count = 0u;
	uint32_t most = 0u;
	uint64_t total = 0u;
	for (row = 0u; row < req->rows; row++) {
		uint32_t seq = req->row_sequence[row];
		uint32_t context;
		uint32_t keys;
		if (sks_row_first(req->row_sequence, row) == 0u) {
			continue;
		}
		context = sks_row_ctx(req->row_sequence, req->row_position, row, req->rows);
		keys = SparkKvShardGatherKeys(req->shard, context);
		if (req->list != 0 && req->key_offset != 0 && req->key_context != 0) {
			req->list[count] = seq;
			req->key_offset[seq] = (uint32_t)total;
			req->key_context[seq] = context;
		}
		total += keys;
		most = keys > most ? keys : most;
		count++;
	}
	*req->total_keys = total;
	*req->most_keys = most;
	return count;
}
#define SparkKvShardGatherPlan(sh, rseq, rpos, rows, lst, koff, kctx, tkeys, mkeys) \
	SparkKvShardGather(&(const SparkKvShardGatherReq){ \
		(sh), (rseq), (rpos), (rows), (lst), (koff), (kctx), (tkeys), (mkeys)})

static inline uint64_t SparkKvShardCostNs(uint64_t rounds, uint64_t wire_bytes)
{
	return rounds * SPARK_KV_SHARD_ROUND_NS + wire_bytes * 1000u / SPARK_KV_SHARD_WIRE_BYTES_PER_US;
}
#define SparkKvShardExchangeCostNs SparkKvShardCostNs

static inline uint64_t SparkKvShardCeil(uint64_t value, uint64_t unit)
{
	return unit == 0u ? 0u : (value + unit - 1u) / unit;
}

static inline uint32_t SparkKvShardExchBuild(const SparkKvShardExchReq *req)
{
	uint64_t slice;
	SparkKvShardExchangePlan *plan = req != 0 ? req->plan : 0;
	if (plan == 0 || req->rows == 0u || req->heads_per_rank == 0u) {
		return 0u;
	}
	if (req->query_width == 0u || req->value_width == 0u) {
		return 0u;
	}
	if (req->degree < 2u || req->degree > SPARK_KV_SHARD_MAX_DEGREE) {
		return 0u;
	}
	slice = (req->slot_payload_bytes / req->degree) / SPARK_KV_SHARD_SLICE_ALIGN * SPARK_KV_SHARD_SLICE_ALIGN;
	if (slice == 0u) {
		return 0u;
	}
	plan->query_bytes_per_rank = (uint64_t)req->rows * req->heads_per_rank * req->query_width * 2u;
	plan->query_wire_bytes_per_rank = plan->query_bytes_per_rank * (req->degree - 1u);
	plan->query_rounds = (uint32_t)SparkKvShardCeil(plan->query_bytes_per_rank, req->slot_payload_bytes);
	plan->partial_bytes_per_peer = (uint64_t)req->rows * req->heads_per_rank * (req->value_width + 2u) * 4u;
	plan->partial_slice_bytes = slice;
	plan->partial_slice_rounds = (uint32_t)SparkKvShardCeil(plan->partial_bytes_per_peer, slice);
	plan->partial_slice_wire_bytes_per_rank = plan->partial_bytes_per_peer * (req->degree - 1u);
	plan->partial_gather_rounds =
		(uint32_t)SparkKvShardCeil(plan->partial_bytes_per_peer * req->degree, req->slot_payload_bytes);
	plan->partial_gather_wire_bytes_per_rank = plan->partial_bytes_per_peer * req->degree * (req->degree - 1u);
	return 1u;
}
#define SparkKvShardExchangePlanBuild(rows, hpr, qw, vw, deg, spb, plan) \
	SparkKvShardExchBuild(&(const SparkKvShardExchReq){ \
		(rows), (hpr), (qw), (vw), (deg), (spb), (plan)})
