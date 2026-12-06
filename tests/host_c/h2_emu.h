#ifndef SPARKPIPE_TESTS_HOST_C_H2_EMU_H
#define SPARKPIPE_TESTS_HOST_C_H2_EMU_H

#include "tests/host_c/lm_host_c.h"
#include "inference/kernels/frame_error.h"
#include "inference/kernels/kv.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/topk.h"
#include "inference/kernels/scale.h"
#include "include/sparkpipe/spark_sampling.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline void H2FrameErrorReport(
	LmFrameError *error, uint32_t error_code, uint32_t access_kind,
	uint32_t row, uint32_t sequence, uint32_t position, uint32_t page)
{
	if ( error == 0 || error_code == (uint32_t)LM_FRAME_ERROR_NONE )
		return;
	if ( __sync_bool_compare_and_swap(&error->error_code, (uint32_t)LM_FRAME_ERROR_NONE, (uint32_t)LM_FRAME_ERROR_RECORDING) )
	{
		error->access_kind = access_kind;
		error->row = row;
		error->sequence = sequence;
		error->position = position;
		error->page = page;
		__sync_synchronize();
		error->error_code = error_code;
	}
}

static inline uint32_t H2KvCheckSeq(LmKvView v, uint32_t row, uint32_t seq)
{
	if ( v.pool == 0 || v.page_table == 0 || v.page_table_stride == 0u ||
		v.sequence_count == 0u || v.pool_page_count == 0u || v.access_error == 0 )
	{
		H2FrameErrorReport(v.access_error, (uint32_t)LM_FRAME_ERROR_INVALID_VIEW, 1u, row, seq, 0xffffffffu, 0xffffffffu);
		return 0u;
	}
	if ( seq >= v.sequence_count )
	{
		H2FrameErrorReport(v.access_error, (uint32_t)LM_FRAME_ERROR_SEQUENCE_OUT_OF_RANGE, 1u, row, seq, 0xffffffffu, 0xffffffffu);
		return 0u;
	}
	return 1u;
}

static inline uint8_t *H2KvShardSlot(
	LmKvShardView v, uint32_t seq, uint32_t pos, uint32_t row, uint32_t kind,
	uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, uint32_t replica)
{
	const uint32_t page = pos / page_slots;
	const uint32_t sip = pos % page_slots;
	uint32_t phys, pstr, lsip;
	if ( v.pages.pool == 0 || v.pages.page_table == 0 || v.pages.page_table_stride == 0u ||
		v.pages.sequence_count == 0u || v.pages.pool_page_count == 0u || v.pages.access_error == 0 )
	{
		H2FrameErrorReport(v.pages.access_error, (uint32_t)LM_FRAME_ERROR_INVALID_VIEW, kind, row, seq, pos, page);
		return 0;
	}
	if ( v.shard.degree > 1u && SparkKvShardOwns(v.shard, pos) == 0u )
	{
		H2FrameErrorReport(v.pages.access_error, (uint32_t)LM_FRAME_ERROR_SHARD_NOT_OWNED, kind, row, seq, pos, page);
		return 0;
	}
	if ( seq >= v.pages.sequence_count )
	{
		H2FrameErrorReport(v.pages.access_error, (uint32_t)LM_FRAME_ERROR_SEQUENCE_OUT_OF_RANGE, kind, row, seq, pos, 0xffffffffu);
		return 0;
	}
	if ( page >= v.pages.page_table_stride )
	{
		H2FrameErrorReport(v.pages.access_error, (uint32_t)LM_FRAME_ERROR_PAGE_TABLE_OUT_OF_RANGE, kind, row, seq, pos, page);
		return 0;
	}
	phys = v.pages.page_table[(uint64_t)seq * v.pages.page_table_stride + page];
	if ( phys == LM_KV_PAGE_UNMAPPED )
	{
		H2FrameErrorReport(v.pages.access_error, (uint32_t)LM_FRAME_ERROR_PAGE_UNMAPPED, kind, row, seq, pos, page);
		return 0;
	}
	if ( phys >= v.pages.pool_page_count )
	{
		H2FrameErrorReport(v.pages.access_error, (uint32_t)LM_FRAME_ERROR_POOL_PAGE_OUT_OF_RANGE, kind, row, seq, pos, phys);
		return 0;
	}
	pstr = (replica == 0u && v.shard.degree > 1u) ? (page_bytes / v.shard.degree) : page_bytes;
	lsip = (replica == 0u && v.shard.degree > 1u) ? SparkKvShardLocalIndex(v.shard, sip) : sip;
	return v.pages.pool + (uint64_t)phys * pstr + (uint64_t)lsip * slot_bytes;
}

static inline const uint8_t *H2KvSlotRequired(
	LmKvView v, uint32_t seq, uint32_t pos, uint32_t row, uint32_t kind,
	uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes)
{
	LmKvShardView sv;
	sv.pages = v;
	sv.shard.degree = 1u;
	sv.shard.rank = 0u;
	sv.shard.grain = 1u;
	return H2KvShardSlot(sv, seq, pos, row, kind, page_slots, page_bytes, slot_bytes, 0u);
}

static inline const uint8_t *H2KvAnySlot(
	LmKvAnyView v, uint32_t seq, uint32_t pos, uint32_t row, uint32_t kind,
	uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes)
{
	SparkKvShard sh;
	uint32_t own, loc, own_ok;
	const uint8_t *base;
	if ( v.mode == 0u || v.mode == 3u )
	{
		LmKvShardView s;
		s.pages = v.pages;
		s.shard = v.shard;
		return H2KvShardSlot(s, seq, pos, row, kind, page_slots, page_bytes, slot_bytes, v.mode == 3u ? 1u : 0u);
	}
	sh = v.mode == 2u ? v.owner_shard : v.shard;
	own = sh.degree > 1u ? SparkKvShardOwner(sh, pos) : 0u;
	loc = sh.degree > 1u ? SparkKvShardLocalIndex(sh, pos) : pos;
	own_ok = (v.mode == 2u || v.shard.degree <= 1u || own == v.shard.rank) ? 1u : 0u;
	if ( own_ok == 0u || seq >= v.pages.sequence_count || pos >= v.key_context[seq] || loc < v.key_begin || loc >= v.key_end )
	{
		const uint32_t ec = own_ok == 0u ? (uint32_t)LM_FRAME_ERROR_SHARD_NOT_OWNED
			: (seq >= v.pages.sequence_count ? (uint32_t)LM_FRAME_ERROR_SEQUENCE_OUT_OF_RANGE : (uint32_t)LM_FRAME_ERROR_PAGE_TABLE_OUT_OF_RANGE);
		H2FrameErrorReport(v.pages.access_error, ec, kind, row, seq, pos, pos / page_slots);
		return 0;
	}
	base = v.mode == 2u ? (v.keys + (uint64_t)own * v.rank_stride) : v.keys;
	return base + ((uint64_t)v.key_offset[seq] + loc - v.key_begin) * slot_bytes;
}

static inline int32_t H2KvShardReplicaViewInit(LmKvShardReplicaView *v, uint32_t page_slots, uint32_t grows, LmKvView p, SparkKvShard sh)
{
	if ( v == 0 || grows == 0u || SparkKvShardValid(sh, page_slots) == 0u || LmKvViewIsConfigured(p) == 0 )
		return -1;
	v->pages = p;
	v->shard = sh;
	return 0;
}

static inline LmKvAnyView H2KvShardReplicaToAnyView(LmKvShardReplicaView v)
{
	LmKvAnyView out = { v.pages, v.shard, v.shard, 3u, 0, 0u, 0, 0, 0u, LM_KV_SHARD_KEYS_ALL };
	return out;
}

static inline SparkGpuError H2KvShardGatherUnpack(
	uint32_t slot_bytes, uint32_t page_slots, SparkKvShard shard,
	const uint8_t *gathered, uint64_t chunk_bytes, uint64_t section_offset,
	const uint32_t *sequences, const uint32_t *key_offset, const uint32_t *key_context,
	const uint32_t *page_base, uint32_t sequence_count, uint32_t most_context,
	uint32_t page_table_stride, uint32_t *page_table, uint8_t *pages)
{
	uint64_t chunk_slots;
	uint32_t entry;
	if ( gathered == 0 || sequences == 0 || key_offset == 0 || key_context == 0 || page_base == 0 || pages == 0 ||
		sequence_count == 0u || most_context == 0u || page_table_stride == 0u || SparkKvShardValid(shard, page_slots) == 0u ||
		chunk_bytes == 0u || chunk_bytes % slot_bytes != 0u || section_offset % slot_bytes != 0u )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	chunk_slots = chunk_bytes / slot_bytes;
	for ( entry = 0u; entry < sequence_count; ++entry )
	{
		const uint32_t seq = sequences[entry], ctx = key_context[seq];
		const uint64_t seq_off = key_offset[seq], base = page_base[seq];
		const uint64_t base_slot = section_offset / slot_bytes + seq_off;
		uint32_t pos;
		if ( page_table != 0 )
		{
			const uint32_t np = (ctx + page_slots - 1u) / page_slots;
			uint32_t p;
			for ( p = 0u; p < np && p < page_table_stride; ++p )
				page_table[(uint64_t)seq * page_table_stride + p] = (uint32_t)base + p;
		}
		for ( pos = 0u; pos < ctx; ++pos )
		{
			const uint64_t slot_idx = base_slot + SparkKvShardLocalIndex(shard, pos);
			const uint64_t chunk = slot_idx / chunk_slots;
			const uint64_t rem = slot_idx - chunk * chunk_slots;
			const uint8_t *src = gathered + (chunk * shard.degree + SparkKvShardOwner(shard, pos)) * chunk_bytes + rem * slot_bytes;
			uint8_t *dst = pages + ((base + pos / page_slots) * page_slots + pos % page_slots) * slot_bytes;
			memcpy(dst, src, slot_bytes);
		}
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H2LatentShardQueryPack(
	uint32_t latent, uint32_t rope, const uint16_t *latent_bf16, const uint16_t *rope_bf16,
	uint32_t heads, uint32_t rows, uint16_t *query_bf16)
{
	uint32_t r, h;
	if ( latent_bf16 == 0 || rope_bf16 == 0 || query_bf16 == 0 || heads == 0u || rows == 0u )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	for ( r = 0u; r < rows; ++r )
		for ( h = 0u; h < heads; ++h )
		{
			const uint64_t p = (uint64_t)r * heads + h;
			memcpy(query_bf16 + p * (latent + rope), latent_bf16 + p * latent, (size_t)latent * 2u);
			memcpy(query_bf16 + p * (latent + rope) + latent, rope_bf16 + p * rope, (size_t)rope * 2u);
		}
	return SPARK_GPU_SUCCESS;
}

typedef struct H2ScoreIdxPair
{
	uint32_t key;
	uint32_t pos;
	float val;
} H2ScoreIdxPair;

static int H2CmpScoreIdxDesc(const void *pa, const void *pb)
{
	const H2ScoreIdxPair *a = (const H2ScoreIdxPair *)pa;
	const H2ScoreIdxPair *b = (const H2ScoreIdxPair *)pb;
	if ( a->key != b->key )
		return a->key > b->key ? -1 : 1;
	return a->pos < b->pos ? -1 : (a->pos > b->pos ? 1 : 0);
}

static int H2CmpU32Asc(const void *pa, const void *pb)
{
	const uint32_t a = *(const uint32_t *)pa;
	const uint32_t b = *(const uint32_t *)pb;
	return a < b ? -1 : (a > b ? 1 : 0);
}

typedef struct H2SampleItem
{
	uint64_t key;
	float logit;
	uint32_t token;
} H2SampleItem;

static int H2CmpSampleDesc(const void *pa, const void *pb)
{
	const H2SampleItem *a = (const H2SampleItem *)pa;
	const H2SampleItem *b = (const H2SampleItem *)pb;
	return a->key > b->key ? -1 : (a->key < b->key ? 1 : 0);
}

static inline uint32_t H2TopkRouteKey(float value)
{
	const uint32_t bits = SparkMathFloatToBits(value);
	return (bits & 0x7f800000u) != 0x7f800000u ? SparkMathTopkKey(value) : 0u;
}

static inline float H2TopkKeyToFloat(uint32_t key)
{
	return SparkMathBitsToFloat(key ^ ((key >> 31u) != 0u ? 0x80000000u : 0xffffffffu));
}

static inline SparkGpuError H2EmuKvShardStore(const SparkGpuArg *a)
{
	LmKvShardView v;
	const uint16_t *rows_bf16 = (const uint16_t *)a[1].v.p;
	const uint32_t *seq_of_row = (const uint32_t *)a[2].v.p;
	const uint32_t *pos_of_row = (const uint32_t *)a[3].v.p;
	const uint32_t row_count = a[4].v.u32;
	const uint32_t elements = a[5].v.u32;
	const uint32_t page_slots = a[6].v.u32;
	const uint32_t page_bytes = a[7].v.u32;
	const uint32_t slot_bytes = a[8].v.u32;
	uint32_t row;
	memcpy(&v, a[0].ext, sizeof(v));
	for ( row = 0u; row < row_count; ++row )
	{
		const uint32_t pos = pos_of_row[row];
		uint8_t *slot;
		if ( v.shard.degree > 1u && SparkKvShardOwns(v.shard, pos) == 0u )
			continue;
		slot = H2KvShardSlot(v, seq_of_row[row], pos, row, (uint32_t)LM_KV_ACCESS_WRITE, page_slots, page_bytes, slot_bytes, 0u);
		if ( slot == 0 )
			continue;
		memcpy(slot, rows_bf16 + (uint64_t)row * elements, (size_t)elements * 2u);
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H2EmuKvShardGatherPack(uint32_t gy, const SparkGpuArg *a)
{
	LmKvShardView v;
	const uint32_t *sequences = (const uint32_t *)a[1].v.p;
	const uint32_t *key_offset = (const uint32_t *)a[2].v.p;
	const uint32_t *key_context = (const uint32_t *)a[3].v.p;
	const uint32_t key_begin = a[4].v.u32;
	const uint32_t key_end = a[5].v.u32;
	const uint32_t out_base = a[6].v.u32;
	uint8_t *keys = (uint8_t *)a[7].v.p;
	const uint32_t page_slots = a[8].v.u32;
	const uint32_t page_bytes = a[9].v.u32;
	const uint32_t slot_bytes = a[10].v.u32;
	uint32_t entry;
	memcpy(&v, a[0].ext, sizeof(v));
	for ( entry = 0u; entry < gy; ++entry )
	{
		const uint32_t seq = sequences[entry], ctx = key_context[seq], off = key_offset[seq];
		uint32_t cnt = SparkKvShardGatherKeys(v.shard, ctx);
		uint32_t loc;
		if ( key_end < cnt )
			cnt = key_end;
		for ( loc = key_begin; loc < cnt; ++loc )
		{
			const uint32_t pos = SparkKvShardLocalPosition(v.shard, loc);
			const uint8_t *slot = pos < ctx ? H2KvShardSlot(v, seq, pos, entry, (uint32_t)LM_KV_ACCESS_READ, page_slots, page_bytes, slot_bytes, 0u) : 0;
			uint8_t *dst = keys + ((uint64_t)off + (loc - out_base)) * slot_bytes;
			if ( slot != 0 )
				memcpy(dst, slot, slot_bytes);
			else
				memset(dst, 0, slot_bytes);
		}
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H2EmuKvShardRemap(const SparkGpuArg *a)
{
	const uint32_t degree = a[0].v.u32, grain = a[1].v.u32, chunk_slots = a[2].v.u32;
	const uint32_t old = *(const uint32_t *)a[3].v.p;
	const uint32_t capacity = a[4].v.u32;
	uint32_t *table = (uint32_t *)a[5].v.p;
	const SparkKvShard sh = { degree, 0u, grain };
	uint32_t pos;
	for ( pos = 0u; pos < capacity; ++pos )
	{
		uint32_t own, loc, chunk, rem;
		if ( pos >= old )
		{
			table[pos] = 0xffffffffu;
			continue;
		}
		own = SparkKvShardOwner(sh, pos);
		loc = SparkKvShardLocalIndex(sh, pos);
		chunk = loc / chunk_slots;
		rem = loc - chunk * chunk_slots;
		table[pos] = (chunk * degree + own) * chunk_slots + rem;
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H2EmuKvRowsRemap(const SparkGpuArg *a)
{
	const uint32_t *pos_of_row = (const uint32_t *)a[0].v.p;
	const uint32_t row_count = a[1].v.u32, tail_slot = a[2].v.u32, capacity = a[3].v.u32;
	uint32_t *table = (uint32_t *)a[4].v.p;
	LmFrameError *error = (LmFrameError *)a[5].v.p;
	uint32_t row;
	for ( row = 0u; row < row_count; ++row )
	{
		const uint32_t pos = pos_of_row[row];
		if ( pos >= capacity )
		{
			H2FrameErrorReport(error, (uint32_t)LM_FRAME_ERROR_PAGE_TABLE_OUT_OF_RANGE, 2u, row, 0u, pos, capacity);
			continue;
		}
		if ( row == 0u || pos_of_row[row - 1u] != pos )
			table[pos] = tail_slot + row;
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H2EmuAttnDecode(uint32_t gx, uint32_t gy, const SparkGpuArg *a)
{
	const uint16_t *query_bf16 = (const uint16_t *)a[0].v.p;
	LmKvShardView v;
	const uint32_t *sequence_of_row = (const uint32_t *)a[2].v.p;
	const uint32_t *context_length = (const uint32_t *)a[3].v.p;
	const uint32_t *selected_positions = (const uint32_t *)a[4].v.p;
	const uint32_t selected_count = a[5].v.u32;
	const uint32_t heads = a[6].v.u32;
	const float qk_scale = a[7].v.f32;
	uint16_t *output_bf16 = (uint16_t *)a[8].v.p;
	const uint32_t *row_position = (const uint32_t *)a[9].v.p;
	const uint32_t *fork_positions = (const uint32_t *)a[10].v.p;
	const uint32_t *slot_offsets = (const uint32_t *)a[11].v.p;
	const uint32_t page_slots = a[12].v.u32;
	const uint32_t page_bytes = a[13].v.u32;
	const uint32_t slot_bytes = a[14].v.u32;
	const uint32_t dim = slot_bytes / 2u;
	const uint32_t latent = dim >= 512u ? 512u : (dim > 4u ? dim - 4u : dim);
	float *acc = (float *)malloc(sizeof(float) * latent);
	uint32_t row, head, step, i;
	if ( acc == 0 )
		return SPARK_GPU_ERROR_MEMORY_ALLOCATION;
	memcpy(&v, a[1].ext, sizeof(v));
	for ( row = 0u; row < gx; ++row )
	{
		const uint32_t seq = sequence_of_row[row];
		uint32_t fk, soff, maxp, positions;
		if ( H2KvCheckSeq(v.pages, row, seq) == 0u )
			continue;
		fk = fork_positions != 0 ? fork_positions[row] : 0xffffffffu;
		soff = slot_offsets != 0 ? slot_offsets[row] : 0u;
		maxp = row_position != 0 ? row_position[row] : 0xffffffffu;
		positions = selected_positions != 0 ? selected_count : context_length[seq];
		for ( head = 0u; head < gy; ++head )
		{
			const uint16_t *q = query_bf16 + ((uint64_t)row * heads + head) * dim;
			float rmax = -INFINITY, rsum = 0.0f, den;
			uint32_t failed = 0u;
			uint16_t *out;
			for ( i = 0u; i < latent; ++i )
				acc[i] = 0.0f;
			for ( step = 0u; step < positions; ++step )
			{
				uint32_t pos = selected_positions != 0 ? selected_positions[(uint64_t)row * selected_count + step] : step;
				const uint16_t *slot;
				float s = 0.0f, prev, sc, pr, vw;
				if ( pos == LM_KV_POSITION_UNUSED || (row_position != 0 && pos > maxp) )
					continue;
				if ( pos >= fk )
					pos += soff;
				slot = (const uint16_t *)H2KvShardSlot(v, seq, pos, row, (uint32_t)LM_KV_ACCESS_READ, page_slots, page_bytes, slot_bytes, 0u);
				if ( slot == 0 )
				{
					failed = 1u;
					break;
				}
				for ( i = 0u; i < dim; ++i )
					s += LmBf16ToFloat(q[i]) * LmBf16ToFloat(slot[i]);
				s *= qk_scale;
				prev = rmax;
				rmax = fmaxf(rmax, s);
				sc = prev == -INFINITY ? 0.0f : expf(prev - rmax);
				pr = expf(s - rmax);
				rsum = rsum * sc + pr;
				vw = SparkMathAttentionValueWeight(pr);
				for ( i = 0u; i < latent; ++i )
					acc[i] = acc[i] * sc + vw * LmBf16ToFloat(slot[i]);
			}
			if ( failed != 0u )
				continue;
			den = fmaxf(rsum, 1.0e-20f);
			out = output_bf16 + ((uint64_t)row * heads + head) * latent;
			for ( i = 0u; i < latent; ++i )
				out[i] = LmFloatToBf16(acc[i] / den);
		}
	}
	free(acc);
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H2EmuLatentPartial(const char *name, uint32_t gx, uint32_t gy, const SparkGpuArg *a)
{
	LmKvAnyView c;
	const uint16_t *query_bf16 = (const uint16_t *)a[1].v.p;
	const uint64_t query_rank_stride = a[2].v.u64;
	const uint32_t heads_per_rank = a[3].v.u32;
	const uint32_t *sequence_of_row = (const uint32_t *)a[4].v.p;
	const uint32_t *context_length = (const uint32_t *)a[5].v.p;
	const uint32_t *row_position = (const uint32_t *)a[6].v.p;
	const uint32_t *selected_positions = (const uint32_t *)a[7].v.p;
	const uint32_t selected_count = a[8].v.u32;
	const uint32_t dense_limit = a[9].v.u32;
	const float qk_scale = a[10].v.f32;
	float *partials = (float *)a[11].v.p;
	const uint64_t partial_rank_stride = a[12].v.u64;
	const uint32_t record_heads = a[13].v.u32;
	const uint32_t record_copies = a[14].v.u32;
	const uint32_t *split_positions = (const uint32_t *)a[15].v.p;
	const uint32_t *split_offsets = (const uint32_t *)a[16].v.p;
	const uint32_t *fork_positions = (const uint32_t *)a[17].v.p;
	const uint32_t *slot_offsets = (const uint32_t *)a[18].v.p;
	const uint32_t page_slots = a[19].v.u32;
	const uint32_t page_bytes = a[20].v.u32;
	const uint32_t slot_bytes = a[21].v.u32;
	const uint32_t rope = strstr(name, "_512_64_") != 0 ? 64u : 0u;
	const uint32_t hpb = strstr(name, "_h2") != 0 ? 2u : 1u;
	const uint32_t latent = 512u, width = latent + rope;
	const uint32_t total_heads = gx * hpb, rows = gy;
	uint32_t row;
	float acc[512];
	memcpy(&c, a[0].ext, sizeof(c));
	for ( row = 0u; row < rows; ++row )
	{
		const uint32_t seq = sequence_of_row[row];
		uint32_t dense, rpos = 0xffffffffu, listed, fk, soff, key_count = 0u, key_cap, gh, i;
		uint32_t *keys;
		if ( H2KvCheckSeq(c.pages, row, seq) == 0u )
			continue;
		dense = context_length[seq];
		if ( row_position != 0 )
		{
			rpos = row_position[row];
			if ( rpos == 0xffffffffu )
				dense = 0u;
			else if ( rpos < dense )
				dense = rpos + 1u;
		}
		listed = (selected_positions != 0 && dense > dense_limit) ? 1u : 0u;
		key_cap = listed != 0u ? selected_count : SparkKvShardLocalKeys(c.shard, dense);
		keys = (uint32_t *)malloc(sizeof(uint32_t) * (key_cap != 0u ? key_cap : 1u));
		if ( keys == 0 )
			return SPARK_GPU_ERROR_MEMORY_ALLOCATION;
		if ( listed != 0u && split_positions != 0 )
		{
			const uint32_t f0 = split_offsets[(uint64_t)row * (c.shard.degree + 1u) + c.shard.rank];
			const uint32_t f1 = split_offsets[(uint64_t)row * (c.shard.degree + 1u) + c.shard.rank + 1u];
			for ( i = f0; i < f1; ++i )
				keys[key_count++] = split_positions[(uint64_t)row * selected_count + i];
		}
		else if ( listed != 0u )
		{
			for ( i = 0u; i < selected_count; ++i )
			{
				const uint32_t p = selected_positions[(uint64_t)row * selected_count + i];
				if ( (row_position == 0 || p <= rpos) && (c.shard.degree <= 1u || SparkKvShardOwns(c.shard, p) != 0u) )
					keys[key_count++] = p;
			}
		}
		else
		{
			for ( i = 0u; i < key_cap; ++i )
				keys[key_count++] = SparkKvShardLocalPosition(c.shard, i);
		}
		fk = fork_positions != 0 ? fork_positions[row] : 0xffffffffu;
		soff = slot_offsets != 0 ? slot_offsets[row] : 0u;
		for ( gh = 0u; gh < total_heads; ++gh )
		{
			const uint32_t rq = gh / heads_per_rank, hr = gh % heads_per_rank;
			const uint16_t *q = query_bf16 + (uint64_t)rq * query_rank_stride + ((uint64_t)row * heads_per_rank + hr) * width;
			float rmax = -INFINITY, rsum = 0.0f;
			uint32_t k_idx, cp;
			const uint32_t rhq = gh / record_heads, rhr = gh % record_heads;
			for ( i = 0u; i < latent; ++i )
				acc[i] = 0.0f;
			for ( k_idx = 0u; k_idx < key_count; ++k_idx )
			{
				uint32_t pos = keys[k_idx];
				const uint16_t *slot;
				float dot = 0.0f, sc, prev, alpha, pr, vw;
				if ( pos >= fk )
					pos += soff;
				slot = (const uint16_t *)H2KvAnySlot(c, seq, pos, row, (uint32_t)LM_KV_ACCESS_READ, page_slots, page_bytes, slot_bytes);
				if ( slot == 0 )
					break;
				for ( i = 0u; i < width; ++i )
					dot += LmBf16ToFloat(q[i]) * LmBf16ToFloat(slot[i]);
				sc = dot * qk_scale;
				prev = rmax;
				rmax = fmaxf(rmax, sc);
				alpha = prev == -INFINITY ? 0.0f : expf(prev - rmax);
				pr = expf(sc - rmax);
				rsum = rsum * alpha + pr;
				vw = SparkMathAttentionValueWeight(pr);
				for ( i = 0u; i < latent; ++i )
					acc[i] = acc[i] * alpha + vw * LmBf16ToFloat(slot[i]);
			}
			for ( cp = 0u; cp < record_copies; ++cp )
			{
				float *dst = partials + ((uint64_t)rhq * record_copies + cp) * partial_rank_stride + ((uint64_t)row * record_heads + rhr) * 514u;
				dst[0] = rmax;
				dst[1] = rsum;
				for ( i = 0u; i < latent; ++i )
					dst[2u + i] = acc[i];
			}
		}
		free(keys);
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H2EmuLatentMerge(uint32_t gx, uint32_t gy, const SparkGpuArg *a)
{
	const float *partials = (const float *)a[0].v.p;
	const uint64_t source_stride = a[1].v.u64;
	const uint32_t sources = a[2].v.u32;
	const uint32_t heads_per_rank = a[3].v.u32;
	uint16_t *output_bf16 = (uint16_t *)a[4].v.p;
	const uint32_t latent = a[5].v.u32;
	const float *sinks = (const float *)a[6].v.p;
	float sc[SPARK_KV_SHARD_MAX_DEGREE];
	uint32_t row, head, s, e;
	for ( row = 0u; row < gx; ++row )
		for ( head = 0u; head < gy; ++head )
		{
			const uint64_t base = ((uint64_t)row * heads_per_rank + head) * (latent + 2u);
			float gm = -INFINITY, den = 0.0f;
			uint16_t *out;
			for ( s = 0u; s < sources; ++s )
				gm = fmaxf(gm, partials[base + (uint64_t)s * source_stride]);
			for ( s = 0u; s < sources; ++s )
			{
				const float lm = partials[base + (uint64_t)s * source_stride];
				sc[s] = (lm > -INFINITY && gm > -INFINITY) ? expf(lm - gm) : 0.0f;
				den += partials[base + (uint64_t)s * source_stride + 1u] * sc[s];
			}
			if ( sinks != 0 )
				den += gm == -INFINITY ? expf(sinks[head]) : expf(sinks[head] - gm);
			den = fmaxf(den, 1.0e-20f);
			out = output_bf16 + ((uint64_t)row * heads_per_rank + head) * latent;
			for ( e = 0u; e < latent; ++e )
			{
				float tot = 0.0f;
				for ( s = 0u; s < sources; ++s )
					tot += partials[base + 2u + (uint64_t)s * source_stride + e] * sc[s];
				out[e] = LmFloatToBf16(tot / den);
			}
		}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H2EmuLatentFold(uint32_t gx, uint32_t gy, const SparkGpuArg *a)
{
	const float *partials = (const float *)a[0].v.p;
	const uint64_t source_stride = a[1].v.u64;
	const uint32_t sources = a[2].v.u32;
	const uint32_t heads_per_rank = a[3].v.u32;
	float *running = (float *)a[4].v.p;
	const uint32_t latent = a[5].v.u32;
	const uint32_t first = a[6].v.u32;
	float sc[SPARK_KV_SHARD_MAX_DEGREE];
	uint32_t row, head, s, e;
	for ( row = 0u; row < gx; ++row )
		for ( head = 0u; head < gy; ++head )
		{
			const uint64_t base = ((uint64_t)row * heads_per_rank + head) * (latent + 2u);
			const float rm = first != 0u ? -INFINITY : running[base];
			const float rd = first != 0u ? 0.0f : running[base + 1u];
			float gm = rm, den = 0.0f, rs;
			for ( s = 0u; s < sources; ++s )
				gm = fmaxf(gm, partials[base + (uint64_t)s * source_stride]);
			for ( s = 0u; s < sources; ++s )
			{
				const float lm = partials[base + (uint64_t)s * source_stride];
				sc[s] = (lm > -INFINITY && gm > -INFINITY) ? expf(lm - gm) : 0.0f;
				den += partials[base + (uint64_t)s * source_stride + 1u] * sc[s];
			}
			rs = (rm > -INFINITY && gm > -INFINITY) ? expf(rm - gm) : 0.0f;
			den += rd * rs;
			running[base] = gm;
			running[base + 1u] = den;
			for ( e = 0u; e < latent; ++e )
			{
				float tot = first != 0u ? 0.0f : running[base + 2u + e] * rs;
				for ( s = 0u; s < sources; ++s )
					tot += partials[base + 2u + (uint64_t)s * source_stride + e] * sc[s];
				running[base + 2u + e] = tot;
			}
		}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H2EmuHeadCandidate(uint32_t gx, uint32_t gy, const SparkGpuArg *a)
{
	const uint16_t *normed = (const uint16_t *)a[0].v.p;
	const uint16_t *weight = (const uint16_t *)a[1].v.p;
	const uint32_t *token_ids = (const uint32_t *)a[2].v.p;
	float *cand_score = (float *)a[3].v.p;
	uint32_t *cand_token = (uint32_t *)a[4].v.p;
	const uint32_t rows = a[5].v.u32 != 0u ? a[5].v.u32 : gy;
	const uint32_t hidden = a[6].v.u32;
	const uint32_t vocab = a[7].v.u32;
	uint32_t row, tile, idx, h;
	for ( row = 0u; row < rows; ++row )
	{
		for ( tile = 0u; tile < gx; ++tile )
		{
			const uint32_t beg = tile * 1024u;
			const uint32_t end = (beg + 1024u) < vocab ? (beg + 1024u) : vocab;
			float best = -INFINITY;
			uint32_t best_tok = 0xffffffffu;
			for ( idx = beg; idx < end; ++idx )
			{
				const uint32_t tok = token_ids != 0 ? token_ids[idx] : idx;
				float tot = 0.0f;
				for ( h = 0u; h < hidden; ++h )
					tot += LmBf16ToFloat(normed[(uint64_t)row * hidden + h]) * LmBf16ToFloat(weight[(uint64_t)tok * hidden + h]);
				if ( tot > best || (tot == best && tok < best_tok) )
				{
					best = tot;
					best_tok = tok;
				}
			}
			cand_score[(uint64_t)row * gx + tile] = best;
			cand_token[(uint64_t)row * gx + tile] = best_tok;
		}
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H2EmuHeadCommit(uint32_t gx, const SparkGpuArg *a)
{
	const float *cand_score = (const float *)a[0].v.p;
	const uint32_t *cand_token = (const uint32_t *)a[1].v.p;
	const uint32_t tiles = a[2].v.u32;
	uint32_t *token_out = (uint32_t *)a[3].v.p;
	float *score_out = (float *)a[4].v.p;
	const uint32_t rows = a[5].v.u32 != 0u ? a[5].v.u32 : gx;
	uint32_t row, t;
	for ( row = 0u; row < rows; ++row )
	{
		float best = -INFINITY;
		uint32_t best_tok = 0xffffffffu;
		for ( t = 0u; t < tiles; ++t )
		{
			const float sc = cand_score[(uint64_t)row * tiles + t];
			const uint32_t tk = cand_token[(uint64_t)row * tiles + t];
			if ( sc > best || (sc == best && tk < best_tok) )
			{
				best = sc;
				best_tok = tk;
			}
		}
		token_out[row] = best_tok;
		if ( score_out != 0 )
			score_out[row] = best;
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H2EmuHeadLogitsRows(uint32_t gy, const SparkGpuArg *a)
{
	const uint16_t *normed = (const uint16_t *)a[0].v.p;
	const uint16_t *weight = (const uint16_t *)a[1].v.p;
	float *logits = (float *)a[2].v.p;
	const uint32_t rows = a[3].v.u32 != 0u ? a[3].v.u32 : gy;
	const uint32_t hidden = a[4].v.u32;
	const uint32_t vocab = a[5].v.u32;
	const uint32_t stride = a[6].v.u32;
	uint32_t row, tok, h;
	for ( row = 0u; row < rows; ++row )
		for ( tok = 0u; tok < vocab; ++tok )
		{
			float tot = 0.0f;
			for ( h = 0u; h < hidden; ++h )
				tot += LmBf16ToFloat(normed[(uint64_t)row * hidden + h]) * LmBf16ToFloat(weight[(uint64_t)tok * hidden + h]);
			logits[(uint64_t)row * stride + tok] = tot;
		}
	return SPARK_GPU_SUCCESS;
}

static inline float H2SampleReadLogit(const float *logits, uint64_t shard_stride, uint32_t row_stride, uint32_t shard_tokens, uint32_t row, uint32_t tok)
{
	const uint32_t shard = tok / shard_tokens;
	return logits[shard * shard_stride + (uint64_t)row * row_stride + (tok - shard * shard_tokens)];
}

static inline SparkGpuError H2EmuSampleRows(const SparkGpuArg *a)
{
	const float *logits = (const float *)a[0].v.p;
	const uint64_t shard_stride = a[1].v.u64;
	const uint32_t row_stride = a[2].v.u32;
	const uint32_t shard_tokens = a[3].v.u32;
	const uint32_t vocabulary = a[4].v.u32;
	const SparkRowSampling *rules = (const SparkRowSampling *)a[5].v.p;
	const uint32_t *positions = (const uint32_t *)a[6].v.p;
	const uint32_t *source_rows = (const uint32_t *)a[7].v.p;
	const uint32_t *greedy_tokens = (const uint32_t *)a[8].v.p;
	const uint32_t *logprob_rows = (const uint32_t *)a[9].v.p;
	uint32_t *token_out = (uint32_t *)a[10].v.p;
	float *logit_out = (float *)a[11].v.p;
	SparkSamplingLogprob *logprobs_out = (SparkSamplingLogprob *)a[12].v.p;
	const uint32_t rows = a[13].v.u32;
	H2SampleItem *items = (H2SampleItem *)malloc(sizeof(H2SampleItem) * (vocabulary != 0u ? vocabulary : 1u));
	uint32_t row, tok, i;
	if ( items == 0 )
		return SPARK_GPU_ERROR_MEMORY_ALLOCATION;
	for ( row = 0u; row < rows; ++row )
	{
		const SparkRowSampling rule = rules[row];
		const uint32_t need_logprobs = (logprobs_out != 0 && rule.logprobs != 0u) ? 1u : 0u;
		const uint32_t need_sort = (need_logprobs != 0u || (rule.inverse_temperature != 0.0f && (rule.top_k != 0u || rule.nucleus != 0.0f))) ? 1u : 0u;
		float maximum = -INFINITY, sum = 0.0f, lse;
		uint32_t chosen, target_row;
		uint64_t lp_base;
		for ( tok = 0u; tok < vocabulary; ++tok )
		{
			const float v = H2SampleReadLogit(logits, shard_stride, row_stride, shard_tokens, row, tok);
			items[tok].logit = v;
			items[tok].token = tok;
			items[tok].key = SparkMathSampleKey(v, tok);
			if ( v > maximum )
				maximum = v;
		}
		if ( need_sort != 0u )
			qsort(items, vocabulary, sizeof(H2SampleItem), H2CmpSampleDesc);
		lse = maximum;
		if ( need_logprobs != 0u )
		{
			for ( tok = 0u; tok < vocabulary; ++tok )
				sum += expf(H2SampleReadLogit(logits, shard_stride, row_stride, shard_tokens, row, tok) - maximum);
			lse = maximum + logf(sum);
		}
		if ( rule.inverse_temperature == 0.0f && greedy_tokens != 0 )
		{
			chosen = greedy_tokens[source_rows != 0 ? source_rows[row] : row];
		}
		else if ( rule.inverse_temperature == 0.0f )
		{
			uint64_t best = 0u;
			for ( tok = 0u; tok < vocabulary; ++tok )
				if ( items[tok].key > best )
					best = items[tok].key;
			chosen = SparkMathSampleKeyToken(best);
		}
		else
		{
			uint64_t floor_key = 0u, best = 0u;
			const uint32_t pos = positions[row];
			if ( rule.top_k != 0u && rule.top_k < vocabulary )
				floor_key = items[rule.top_k - 1u].key;
			if ( rule.nucleus != 0.0f )
			{
				uint64_t total = 0u, running = 0u, target, nuc_key = 0u;
				uint32_t found = 0u;
				for ( i = 0u; i < vocabulary; ++i )
				{
					if ( items[i].key < floor_key )
						break;
					total += SparkMathSampleMass(items[i].logit, maximum, rule.inverse_temperature);
				}
				target = (uint64_t)((double)total * (double)rule.nucleus);
				if ( target == 0u )
					target = 1u;
				for ( i = 0u; i < vocabulary; ++i )
				{
					uint64_t m;
					if ( items[i].key < floor_key )
						break;
					m = SparkMathSampleMass(items[i].logit, maximum, rule.inverse_temperature);
					if ( m == 0u )
						continue;
					running += m;
					nuc_key = items[i].key;
					if ( running >= target )
					{
						found = 1u;
						break;
					}
				}
				if ( found != 0u || nuc_key != 0u )
					if ( nuc_key > floor_key )
						floor_key = nuc_key;
			}
			for ( i = 0u; i < vocabulary; ++i )
			{
				uint64_t gk;
				if ( items[i].key < floor_key )
					continue;
				gk = SparkMathSampleKey(fmaf(items[i].logit, rule.inverse_temperature, SparkMathGumbelNoise(rule.seed, pos, items[i].token)), items[i].token);
				if ( gk > best )
					best = gk;
			}
			chosen = SparkMathSampleKeyToken(best);
		}
		target_row = source_rows != 0 ? source_rows[row] : row;
		token_out[target_row] = chosen;
		if ( logit_out != 0 )
			logit_out[target_row] = H2SampleReadLogit(logits, shard_stride, row_stride, shard_tokens, row, chosen);
		lp_base = (uint64_t)(logprob_rows != 0 ? logprob_rows[row] : row) * SPARK_SAMPLING_MAX_LOGPROBS;
		if ( need_logprobs != 0u )
		{
			logprobs_out[lp_base].token = chosen;
			logprobs_out[lp_base].logprob = H2SampleReadLogit(logits, shard_stride, row_stride, shard_tokens, row, chosen) - lse;
			for ( i = 1u; i < rule.logprobs; ++i )
			{
				if ( i - 1u < vocabulary )
				{
					logprobs_out[lp_base + i].token = items[i - 1u].token;
					logprobs_out[lp_base + i].logprob = items[i - 1u].logit - lse;
				}
				else
				{
					logprobs_out[lp_base + i].token = SPARK_SAMPLING_NO_TOKEN;
					logprobs_out[lp_base + i].logprob = 0.0f;
				}
			}
		}
	}
	free(items);
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H2EmuRouteTopkSelect(uint32_t gx, const SparkGpuArg *a);
static inline SparkGpuError H2EmuRouteTopkWarp(const SparkGpuArg *a)
{
	SparkGpuArg s[13];
	memset(s, 0, sizeof(s));
	s[0] = a[0]; s[1] = a[1]; s[2] = a[2]; s[3] = a[4]; s[4] = a[5];
	s[5].v.u32 = 1u; s[6].v.u32 = 1u;
	s[7] = a[6]; s[8] = a[7]; s[9] = a[8]; s[10] = a[9]; s[11] = a[10]; s[12] = a[11];
	return H2EmuRouteTopkSelect(a[3].v.u32, s);
}

static inline SparkGpuError H2EmuRouteTopkSelect(uint32_t gx, const SparkGpuArg *a)
{
	const float *scores = (const float *)a[0].v.p;
	const uint16_t *logits_bf16 = (const uint16_t *)a[1].v.p;
	const float *selection_bias = (const float *)a[2].v.p;
	const uint32_t n = a[3].v.u32, k = a[4].v.u32, groups = a[5].v.u32, top_groups = a[6].v.u32;
	const uint32_t score_transform = a[7].v.u32, renormalise = a[8].v.u32;
	const float mixture_scale = a[9].v.f32;
	uint32_t *out_indices = (uint32_t *)a[10].v.p;
	float *out_values = (float *)a[11].v.p;
	uint32_t *fault = (uint32_t *)a[12].v.p;
	float vals[LM_TOPK_SMALL_LIMIT];
	uint32_t keys[LM_TOPK_SMALL_LIMIT];
	uint32_t gkey[LM_TOPK_MAX_GROUPS];
	uint32_t chosen[LM_TOPK_SMALL_LIMIT];
	uint32_t row, e, g, m, o, rnd, i;
	for ( row = 0u; row < gx; ++row )
	{
		const uint64_t base = (uint64_t)row * n;
		float total = 1e-20f;
		for ( e = 0u; e < n; ++e )
		{
			float v = logits_bf16 != 0 ? LmBf16ToFloat(logits_bf16[base + e]) : scores[base + e];
			if ( score_transform == LM_TOPK_SCORE_SIGMOID )
				v = SparkMathSigmoidFast(v);
			else if ( score_transform == LM_TOPK_SCORE_SQRT_SOFTPLUS )
				v = SparkMathSqrtSoftplus(v);
			vals[e] = v;
			keys[e] = H2TopkRouteKey(v + (selection_bias != 0 ? selection_bias[e] : 0.0f));
		}
		if ( groups > 1u && groups > top_groups )
		{
			const uint32_t per_g = n / groups;
			for ( g = 0u; g < groups; ++g )
			{
				uint32_t b0 = 0u, b1 = 0u;
				for ( m = 0u; m < per_g; ++m )
				{
					const uint32_t v = keys[g * per_g + m];
					if ( v > b0 ) { b1 = b0; b0 = v; }
					else if ( v > b1 ) b1 = v;
				}
				gkey[g] = H2TopkRouteKey(H2TopkKeyToFloat(b0) + H2TopkKeyToFloat(b1));
			}
			for ( g = 0u; g < groups; ++g )
			{
				uint32_t better = 0u;
				for ( o = 0u; o < groups; ++o )
					if ( gkey[o] > gkey[g] || (gkey[o] == gkey[g] && o < g) )
						++better;
				if ( better >= top_groups )
					for ( m = 0u; m < per_g; ++m )
						keys[g * per_g + m] = 0u;
			}
		}
		for ( rnd = 0u; rnd < k; ++rnd )
		{
			uint32_t bk = 0u, best = 0u;
			for ( e = 0u; e < n; ++e )
				if ( keys[e] > bk || (e == 0u && bk == 0u) )
				{
					bk = keys[e];
					best = e;
				}
			chosen[rnd] = best;
			keys[best] = 0u;
			if ( bk == 0u && fault != 0 )
				*fault = 1u;
		}
		for ( i = 0u; i < k; ++i )
			total += vals[chosen[i]];
		for ( i = 0u; i < k; ++i )
		{
			out_indices[(uint64_t)row * k + i] = chosen[i];
			if ( out_values != 0 )
				out_values[(uint64_t)row * k + i] = renormalise != 0u ? (vals[chosen[i]] / total) * mixture_scale : vals[chosen[i]] * mixture_scale;
		}
	}
	return SPARK_GPU_SUCCESS;
}

static inline uint32_t H2TopkEffN(uint32_t n, uint32_t row, const uint32_t *seq, const uint32_t *ctx_len, const uint32_t *row_pos, uint32_t dense_limit, uint32_t pool_stride, uint32_t *skip_out)
{
	uint32_t eff_n = n;
	*skip_out = 0u;
	if ( dense_limit != 0u && seq != 0 && ctx_len != 0 )
	{
		uint32_t bound = ctx_len[seq[row]];
		uint32_t active;
		if ( row_pos != 0 && row_pos[row] + 1u < bound )
			bound = row_pos[row] + 1u;
		if ( bound <= dense_limit )
		{
			*skip_out = 1u;
			return 0u;
		}
		active = pool_stride > 1u ? bound / pool_stride : bound;
		eff_n = active < n ? active : n;
	}
	return eff_n;
}

static inline SparkGpuError H2EmuTopkExactFast(uint32_t gx, const SparkGpuArg *a)
{
	const float *scores = (const float *)a[0].v.p;
	const uint32_t n = a[3].v.u32, k = a[4].v.u32;
	uint32_t *out_indices = (uint32_t *)a[7].v.p;
	const uint32_t *seq = (const uint32_t *)a[8].v.p;
	const uint32_t *ctx_len = (const uint32_t *)a[9].v.p;
	const uint32_t *row_pos = (const uint32_t *)a[10].v.p;
	const uint32_t dense_limit = a[11].v.u32, pool_stride = a[12].v.u32;
	H2ScoreIdxPair *pairs = (H2ScoreIdxPair *)malloc(sizeof(H2ScoreIdxPair) * (n != 0u ? n : 1u));
	uint32_t *picked = (uint32_t *)malloc(sizeof(uint32_t) * (k != 0u ? k : 1u));
	uint32_t row, i;
	if ( pairs == 0 || picked == 0 )
	{
		free(pairs);
		free(picked);
		return SPARK_GPU_ERROR_MEMORY_ALLOCATION;
	}
	for ( row = 0u; row < gx; ++row )
	{
		uint32_t skip = 0u;
		const uint32_t eff_n = H2TopkEffN(n, row, seq, ctx_len, row_pos, dense_limit, pool_stride, &skip);
		uint32_t *dst = out_indices + (uint64_t)row * k;
		const float *row_s = scores + (uint64_t)row * n;
		if ( skip != 0u )
			continue;
		if ( eff_n <= k )
		{
			for ( i = 0u; i < k; ++i )
				dst[i] = i < eff_n ? i : 0xffffffffu;
			continue;
		}
		for ( i = 0u; i < eff_n; ++i )
		{
			pairs[i].key = SparkMathTopkKey(row_s[i]);
			pairs[i].pos = i;
			pairs[i].val = row_s[i];
		}
		qsort(pairs, eff_n, sizeof(H2ScoreIdxPair), H2CmpScoreIdxDesc);
		for ( i = 0u; i < k; ++i )
			picked[i] = pairs[i].pos;
		qsort(picked, k, sizeof(uint32_t), H2CmpU32Asc);
		for ( i = 0u; i < k; ++i )
			dst[i] = picked[i];
	}
	free(pairs);
	free(picked);
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H2EmuTopkExactChunk(uint32_t gx, uint32_t gy, const SparkGpuArg *a)
{
	const float *scores = (const float *)a[0].v.p;
	float *scratch_values = (float *)a[1].v.p;
	uint32_t *scratch_positions = (uint32_t *)a[2].v.p;
	const uint32_t n = a[3].v.u32, k = a[4].v.u32, chunk = a[5].v.u32, chunks = a[6].v.u32;
	const uint32_t *seq = (const uint32_t *)a[8].v.p;
	const uint32_t *ctx_len = (const uint32_t *)a[9].v.p;
	const uint32_t *row_pos = (const uint32_t *)a[10].v.p;
	const uint32_t dense_limit = a[11].v.u32, pool_stride = a[12].v.u32;
	H2ScoreIdxPair *pairs = (H2ScoreIdxPair *)malloc(sizeof(H2ScoreIdxPair) * (chunk != 0u ? chunk : 1u));
	uint32_t row, c, i;
	if ( pairs == 0 )
		return SPARK_GPU_ERROR_MEMORY_ALLOCATION;
	for ( row = 0u; row < gy; ++row )
	{
		uint32_t skip = 0u;
		const uint32_t eff_n = H2TopkEffN(n, row, seq, ctx_len, row_pos, dense_limit, pool_stride, &skip);
		const float *row_s = scores + (uint64_t)row * n;
		if ( skip != 0u )
			continue;
		for ( c = 0u; c < gx; ++c )
		{
			const uint32_t beg = c * chunk;
			const uint32_t end = (beg + chunk) < eff_n ? (beg + chunk) : eff_n;
			const uint32_t cnt = end > beg ? (end - beg) : 0u;
			const uint64_t dst_off = ((uint64_t)row * chunks + c) * k;
			for ( i = 0u; i < cnt; ++i )
			{
				pairs[i].key = SparkMathTopkKey(row_s[beg + i]);
				pairs[i].pos = beg + i;
				pairs[i].val = row_s[beg + i];
			}
			if ( cnt > 1u )
				qsort(pairs, cnt, sizeof(H2ScoreIdxPair), H2CmpScoreIdxDesc);
			for ( i = 0u; i < k; ++i )
			{
				if ( i < cnt )
				{
					scratch_values[dst_off + i] = pairs[i].val;
					scratch_positions[dst_off + i] = pairs[i].pos;
				}
				else
				{
					scratch_values[dst_off + i] = -INFINITY;
					scratch_positions[dst_off + i] = 0xffffffffu;
				}
			}
		}
	}
	free(pairs);
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H2EmuTopkExactGather(uint32_t gx, const SparkGpuArg *a)
{
	const float *scratch_values = (const float *)a[1].v.p;
	const uint32_t *scratch_positions = (const uint32_t *)a[2].v.p;
	const uint32_t n = a[3].v.u32, k = a[4].v.u32, chunks = a[6].v.u32;
	uint32_t *out_indices = (uint32_t *)a[7].v.p;
	const uint32_t *seq = (const uint32_t *)a[8].v.p;
	const uint32_t *ctx_len = (const uint32_t *)a[9].v.p;
	const uint32_t *row_pos = (const uint32_t *)a[10].v.p;
	const uint32_t dense_limit = a[11].v.u32, pool_stride = a[12].v.u32;
	const uint32_t total = chunks * k;
	H2ScoreIdxPair *pairs = (H2ScoreIdxPair *)malloc(sizeof(H2ScoreIdxPair) * (total != 0u ? total : 1u));
	uint32_t *picked = (uint32_t *)malloc(sizeof(uint32_t) * (k != 0u ? k : 1u));
	uint32_t row, i;
	if ( pairs == 0 || picked == 0 )
	{
		free(pairs);
		free(picked);
		return SPARK_GPU_ERROR_MEMORY_ALLOCATION;
	}
	for ( row = 0u; row < gx; ++row )
	{
		uint32_t skip = 0u, valid = 0u, take;
		const uint32_t eff_n = H2TopkEffN(n, row, seq, ctx_len, row_pos, dense_limit, pool_stride, &skip);
		const uint64_t src_off = (uint64_t)row * total;
		uint32_t *dst = out_indices + (uint64_t)row * k;
		(void)eff_n;
		if ( skip != 0u )
			continue;
		for ( i = 0u; i < total; ++i )
		{
			if ( scratch_positions[src_off + i] != 0xffffffffu )
			{
				pairs[valid].key = SparkMathTopkKey(scratch_values[src_off + i]);
				pairs[valid].pos = scratch_positions[src_off + i];
				pairs[valid].val = scratch_values[src_off + i];
				valid++;
			}
		}
		if ( valid > 1u )
			qsort(pairs, valid, sizeof(H2ScoreIdxPair), H2CmpScoreIdxDesc);
		take = valid < k ? valid : k;
		for ( i = 0u; i < take; ++i )
			picked[i] = pairs[i].pos;
		if ( take > 1u )
			qsort(picked, take, sizeof(uint32_t), H2CmpU32Asc);
		for ( i = 0u; i < k; ++i )
			dst[i] = i < take ? picked[i] : 0xffffffffu;
	}
	free(pairs);
	free(picked);
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H2EmuIdxShardPack(uint32_t gx, const SparkGpuArg *a)
{
	const float *local_scores = (const float *)a[0].v.p;
	const uint32_t *local_selected = (const uint32_t *)a[1].v.p;
	uint32_t *candidates = (uint32_t *)a[2].v.p;
	const uint32_t score_stride = a[3].v.u32, keep = a[4].v.u32;
	const SparkKvShard shard = { a[5].v.u32, a[6].v.u32, a[7].v.u32 };
	uint32_t row, e;
	for ( row = 0u; row < gx; ++row )
		for ( e = 0u; e < keep; ++e )
		{
			const uint32_t loc = local_selected[(uint64_t)row * keep + e];
			const float sc = loc < score_stride ? local_scores[(uint64_t)row * score_stride + loc] : -INFINITY;
			const uint32_t pos = (loc < score_stride && sc > -INFINITY) ? SparkKvShardLocalPosition(shard, loc) : 0xffffffffu;
			const uint64_t idx = ((uint64_t)row * keep + e) * 2u;
			candidates[idx] = SparkMathFloatToBits(sc);
			candidates[idx + 1u] = pos;
		}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H2EmuIdxShardScatter(uint32_t gx, const SparkGpuArg *a)
{
	const uint32_t *gathered = (const uint32_t *)a[0].v.p;
	float *scores = (float *)a[1].v.p;
	const uint64_t rank_stride = a[2].v.u64;
	const uint32_t degree = a[3].v.u32, keep = a[4].v.u32, score_stride = a[5].v.u32;
	uint32_t row, i, d, j;
	for ( row = 0u; row < gx; ++row )
	{
		for ( i = 0u; i < score_stride; ++i )
			scores[(uint64_t)row * score_stride + i] = -INFINITY;
		for ( d = 0u; d < degree; ++d )
			for ( j = 0u; j < keep; ++j )
			{
				const uint64_t idx = ((uint64_t)d * rank_stride + (uint64_t)row * keep + j) * 2u;
				const uint32_t sbits = gathered[idx], pos = gathered[idx + 1u];
				if ( pos < score_stride )
					scores[(uint64_t)row * score_stride + pos] = SparkMathBitsToFloat(sbits);
			}
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H2EmuIdxShardTopk(uint32_t gx, const SparkGpuArg *a)
{
	const uint32_t *gathered = (const uint32_t *)a[0].v.p;
	uint32_t *selected = (uint32_t *)a[1].v.p;
	const uint64_t rank_stride = a[2].v.u64;
	const uint32_t degree = a[3].v.u32, keep = a[4].v.u32, positions = a[5].v.u32, k = a[6].v.u32, fill = a[7].v.u32;
	const uint32_t max_cands = degree * keep;
	H2ScoreIdxPair *valid = (H2ScoreIdxPair *)malloc(sizeof(H2ScoreIdxPair) * (max_cands != 0u ? max_cands : 1u));
	uint32_t *pos = (uint32_t *)malloc(sizeof(uint32_t) * (k != 0u ? k : 1u));
	uint32_t row, d, j, i;
	if ( valid == 0 || pos == 0 )
	{
		free(valid);
		free(pos);
		return SPARK_GPU_ERROR_MEMORY_ALLOCATION;
	}
	for ( row = 0u; row < gx; ++row )
	{
		uint32_t vn = 0u, pn;
		for ( d = 0u; d < degree; ++d )
			for ( j = 0u; j < keep; ++j )
			{
				const uint64_t idx = ((uint64_t)d * rank_stride + (uint64_t)row * keep + j) * 2u;
				const uint32_t sbits = gathered[idx], p = gathered[idx + 1u];
				if ( p < positions )
				{
					const float sv = SparkMathBitsToFloat(sbits);
					valid[vn].key = SparkMathTopkKey(sv);
					valid[vn].pos = p;
					valid[vn].val = sv;
					vn++;
				}
			}
		if ( vn > 1u )
			qsort(valid, vn, sizeof(H2ScoreIdxPair), H2CmpScoreIdxDesc);
		pn = vn < k ? vn : k;
		for ( i = 0u; i < pn; ++i )
			pos[i] = valid[i].pos;
		if ( pn > 1u )
			qsort(pos, pn, sizeof(uint32_t), H2CmpU32Asc);
		if ( fill != 0u && pn < k )
		{
			uint32_t cur = 0u, orig = pn, v;
			for ( v = 0u; pn < k && v < positions; ++v )
			{
				if ( cur < orig && pos[cur] == v )
					++cur;
				else
					pos[pn++] = v;
			}
			if ( pn > 1u )
				qsort(pos, pn, sizeof(uint32_t), H2CmpU32Asc);
		}
		for ( i = 0u; i < k; ++i )
			selected[(uint64_t)row * k + i] = i < pn ? pos[i] : 0xffffffffu;
	}
	free(valid);
	free(pos);
	return SPARK_GPU_SUCCESS;
}

static inline float H2SkinnyDotRow(
	uint32_t codec, const uint8_t *w_row, const uint8_t *sc_row, float gscale,
	const uint16_t *act_row, uint32_t in_dim)
{
	float acc = 0.0f;
	uint32_t k;
	if ( codec == 0u )
	{
		const uint16_t *w16 = (const uint16_t *)w_row;
		for ( k = 0u; k < in_dim; ++k )
			acc = fmaf(LmBf16ToFloat(w16[k]), LmBf16ToFloat(act_row[k]), acc);
		return acc;
	}
	if ( codec == 1u )
	{
		const float *sf = (const float *)sc_row;
		for ( k = 0u; k < in_dim; ++k )
			acc = fmaf(SparkMathE4m3ToFloat(w_row[k]) * sf[k / 128u], LmBf16ToFloat(act_row[k]), acc);
		return acc;
	}
	if ( codec == 2u )
	{
		for ( k = 0u; k < in_dim; ++k )
			acc = fmaf(SparkMathE4m3ToFloat(w_row[k]) * SparkMathUe8m0ToFloat(sc_row[k / 32u]), LmBf16ToFloat(act_row[k]), acc);
		return acc;
	}
	if ( codec == 3u )
	{
		uint32_t blk;
		for ( blk = 0u; blk < in_dim / 32u; ++blk )
		{
			const float sc = SparkMathUe8m0ToFloat(sc_row[blk]);
			float sub = 0.0f;
			uint32_t j;
			for ( j = 0u; j < 32u; ++j )
			{
				const uint32_t col = blk * 32u + j;
				const uint8_t byte = w_row[col >> 1u];
				const uint32_t nib = (col & 1u) != 0u ? (uint32_t)(byte >> 4u) : (uint32_t)(byte & 15u);
				sub = fmaf(SparkMathE2m1ToFloat(nib), LmBf16ToFloat(act_row[col]), sub);
			}
			acc = fmaf(sc, sub, acc);
		}
		return acc;
	}
	{
		uint32_t blk;
		for ( blk = 0u; blk < in_dim / 16u; ++blk )
		{
			const float sc = SparkMathUe4m3ToFloat(sc_row[blk]) * gscale;
			float sub = 0.0f;
			uint32_t j;
			for ( j = 0u; j < 16u; ++j )
			{
				const uint32_t col = blk * 16u + j;
				const uint8_t byte = w_row[col >> 1u];
				const uint32_t nib = (col & 1u) != 0u ? (uint32_t)(byte >> 4u) : (uint32_t)(byte & 15u);
				sub = fmaf(SparkMathE2m1ToFloat(nib), LmBf16ToFloat(act_row[col]), sub);
			}
			acc = fmaf(sc, sub, acc);
		}
		return acc;
	}
}

static inline uint32_t H2SkinnyCodecOf(const char *name)
{
	if ( strstr(name, "_mxfp4") != 0 ) return 3u;
	if ( strstr(name, "_nvfp4") != 0 ) return 4u;
	if ( strstr(name, "_mxfp8") != 0 ) return 2u;
	if ( strstr(name, "_fp8") != 0 ) return 1u;
	return 0u;
}

static inline SparkGpuError H2EmuSkinnyDense(const char *name, const SparkGpuArg *a)
{
	const uint8_t *weight = (const uint8_t *)a[0].v.p;
	const uint16_t *act = (const uint16_t *)a[1].v.p;
	uint16_t *out_bf16 = (uint16_t *)a[2].v.p;
	float *out_f32 = (float *)a[3].v.p;
	const uint32_t is_split = strncmp(name, "std_linear_skinny_split_bf16_", 29u) == 0 ? 1u : 0u;
	const uint8_t *scale_data = is_split != 0u ? 0 : (const uint8_t *)a[4].v.p;
	const float *scale_global = is_split != 0u ? 0 : (const float *)a[5].v.p;
	const uint32_t base_i = is_split != 0u ? 8u : 10u;
	const uint32_t rows = a[base_i].v.u32;
	const uint32_t in_dim = a[base_i + 1u].v.u32;
	const uint32_t out_dim = a[base_i + 2u].v.u32;
	const uint32_t out_row_stride = a[base_i + 3u].v.u32;
	const uint32_t out_col_off = a[base_i + 4u].v.u32;
	const uint32_t sc_row_stride = is_split != 0u ? 0u : a[15].v.u32;
	const uint32_t codec = H2SkinnyCodecOf(name);
	const uint64_t row_w_bytes = codec == 0u ? (uint64_t)in_dim * 2u : (codec <= 2u ? (uint64_t)in_dim : (uint64_t)in_dim / 2u);
	const float gscale = (codec == 4u && scale_global != 0) ? scale_global[0] : 1.0f;
	uint32_t r, col;
	for ( r = 0u; r < rows; ++r )
		for ( col = 0u; col < out_dim; ++col )
		{
			const uint8_t *w_row = weight + (uint64_t)col * row_w_bytes;
			const uint8_t *sc_row = 0;
			float v;
			if ( scale_data != 0 )
				sc_row = codec == 1u ? (scale_data + (uint64_t)col * sc_row_stride * 4u) : (scale_data + (uint64_t)col * sc_row_stride);
			v = H2SkinnyDotRow(codec, w_row, sc_row, gscale, act + (uint64_t)r * in_dim, in_dim);
			if ( out_f32 != 0 )
				out_f32[(uint64_t)r * out_row_stride + out_col_off + col] = v;
			else
				out_bf16[(uint64_t)r * out_row_stride + out_col_off + col] = LmFloatToBf16(v);
		}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H2EmuSkinnyMulti(const char *name, const SparkGpuArg *a)
{
	const uint8_t *desc = (const uint8_t *)a[0].ext;
	const uint16_t *act = (const uint16_t *)a[1].v.p;
	const uint32_t rows = a[6].v.u32, in_dim = a[7].v.u32, codec = H2SkinnyCodecOf(name);
	const uint64_t row_w_bytes = codec == 0u ? (uint64_t)in_dim * 2u : (uint64_t)in_dim;
	uint32_t count = 0u, p;
	memcpy(&count, desc + 208u, 4u);
	for ( p = 0u; p < count; ++p )
	{
		uint64_t wp = 0u, obp = 0u, ofp = 0u, scp = 0u;
		uint32_t od = 0u, os = 0u, oc = 0u, scs = 0u, r, col;
		memcpy(&wp, desc + p * 8u, 8u); memcpy(&obp, desc + 32u + p * 8u, 8u);
		memcpy(&ofp, desc + 64u + p * 8u, 8u); memcpy(&scp, desc + 96u + p * 8u, 8u);
		memcpy(&od, desc + 128u + p * 4u, 4u); memcpy(&os, desc + 144u + p * 4u, 4u);
		memcpy(&oc, desc + 160u + p * 4u, 4u); memcpy(&scs, desc + 176u + p * 4u, 4u);
		for ( r = 0u; r < rows; ++r )
			for ( col = 0u; col < od; ++col )
			{
				const uint8_t *w_row = (const uint8_t *)(uintptr_t)wp + (uint64_t)col * row_w_bytes;
				const uint8_t *sc_row = scp != 0u ? ((const uint8_t *)(uintptr_t)scp + (uint64_t)col * scs * 4u) : 0;
				const float v = H2SkinnyDotRow(codec, w_row, sc_row, 1.0f, act + (uint64_t)r * in_dim, in_dim);
				if ( ofp != 0u ) ((float *)(uintptr_t)ofp)[(uint64_t)r * os + oc + col] = v;
				else ((uint16_t *)(uintptr_t)obp)[(uint64_t)r * os + oc + col] = LmFloatToBf16(v);
			}
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H2EmuSkinnyGrouped(const char *name, const SparkGpuArg *a)
{
	const uint8_t *weight = (const uint8_t *)a[0].v.p;
	const uint16_t *act = (const uint16_t *)a[1].v.p;
	uint16_t *out_bf16 = (uint16_t *)a[2].v.p;
	float *out_f32 = (float *)a[3].v.p;
	const uint8_t *scale_data = (const uint8_t *)a[4].v.p;
	const float *scale_global = (const float *)a[5].v.p;
	const uint32_t *idx0 = (const uint32_t *)a[6].v.p;
	const uint32_t *idx1 = (const uint32_t *)a[7].v.p;
	const uint64_t w_grp_bytes = (uint64_t)a[8].v.u32 << 4u;
	const uint32_t mode_flags = a[9].v.u32;
	const uint32_t gy = a[10].v.u32;
	const uint32_t top_k = a[11].v.u32;
	const uint32_t in_dim = a[12].v.u32;
	const uint32_t out_dim = a[13].v.u32;
	const uint32_t out_row_stride = a[14].v.u32;
	const uint32_t out_col_off = a[15].v.u32;
	const uint32_t sc_grp_stride = a[16].v.u32;
	const uint32_t sc_row_stride = a[17].v.u32;
	const uint32_t is_grp = mode_flags & 1u;
	const uint32_t act_pk = (mode_flags >> 1u) & 1u;
	const uint32_t codec = H2SkinnyCodecOf(name);
	const uint64_t row_w_bytes = codec == 0u ? (uint64_t)in_dim * 2u : (codec <= 2u ? (uint64_t)in_dim : (uint64_t)in_dim / 2u);
	uint32_t iy, col;
	for ( iy = 0u; iy < gy; ++iy )
	{
		const uint32_t grp = is_grp != 0u ? iy : idx0[iy];
		const uint32_t r_beg = is_grp != 0u ? idx0[grp] : 0u;
		const uint32_t r_end = is_grp != 0u ? idx0[grp + 1u] : 1u;
		const float gscale = (codec == 4u && scale_global != 0) ? scale_global[grp] : 1.0f;
		const uint8_t *w_grp = weight + (uint64_t)grp * w_grp_bytes;
		const uint8_t *sc_grp = 0;
		if ( scale_data != 0 )
			sc_grp = codec == 1u ? (scale_data + (uint64_t)grp * sc_grp_stride * 4u) : (scale_data + (uint64_t)grp * sc_grp_stride);
		if ( r_beg >= r_end )
			continue;
		for ( col = 0u; col < out_dim; ++col )
		{
			const uint8_t *w_row = w_grp + (uint64_t)col * row_w_bytes;
			const uint8_t *sc_row = 0;
			if ( sc_grp != 0 )
				sc_row = codec == 1u ? (sc_grp + (uint64_t)col * sc_row_stride * 4u) : (sc_grp + (uint64_t)col * sc_row_stride);
			if ( is_grp == 0u )
			{
				const uint32_t dst_r = idx1 != 0 ? idx1[iy] : iy;
				const uint32_t src_r = act_pk != 0u ? dst_r : (iy / top_k);
				const float v = H2SkinnyDotRow(codec, w_row, sc_row, gscale, act + (uint64_t)src_r * in_dim, in_dim);
				if ( out_f32 != 0 )
					out_f32[(uint64_t)dst_r * out_row_stride + out_col_off + col] = v;
				else
					out_bf16[(uint64_t)dst_r * out_row_stride + out_col_off + col] = LmFloatToBf16(v);
			}
			else
			{
				uint32_t r;
				for ( r = r_beg; r < r_end; ++r )
				{
					const uint32_t src_r = act_pk != 0u ? r : idx1[r];
					const float v = H2SkinnyDotRow(codec, w_row, sc_row, gscale, act + (uint64_t)src_r * in_dim, in_dim);
					if ( out_f32 != 0 )
						out_f32[(uint64_t)r * out_row_stride + out_col_off + col] = v;
					else
						out_bf16[(uint64_t)r * out_row_stride + out_col_off + col] = LmFloatToBf16(v);
				}
			}
		}
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError H2EmuProjHeadGemv(const SparkGpuArg *a)
{
	const uint16_t *in_bf16 = (const uint16_t *)a[0].v.p;
	const uint16_t *w_bf16 = (const uint16_t *)a[1].v.p;
	uint16_t *out_bf16 = (uint16_t *)a[2].v.p;
	const uint32_t heads = a[3].v.u32, rows = a[4].v.u32, in_dim = a[5].v.u32, out_dim = a[6].v.u32;
	const uint32_t in_head_dim = a[7].v.u32, in_off = a[8].v.u32, out_head_stride = a[9].v.u32;
	uint32_t row, head, col, k;
	for ( row = 0u; row < rows; ++row )
		for ( head = 0u; head < heads; ++head )
		{
			const uint16_t *ap = in_bf16 + ((uint64_t)row * heads + head) * in_head_dim + in_off;
			uint16_t *op = out_bf16 + ((uint64_t)row * heads + head) * out_head_stride;
			for ( col = 0u; col < out_dim; ++col )
			{
				const uint16_t *wp = w_bf16 + ((uint64_t)head * out_dim + col) * in_dim;
				float acc = 0.0f;
				for ( k = 0u; k < in_dim; ++k )
					acc = fmaf(LmBf16ToFloat(ap[k]), LmBf16ToFloat(wp[k]), acc);
				op[col] = LmFloatToBf16(acc);
			}
		}
	return SPARK_GPU_SUCCESS;
}

static int H2EmuLaunchHook(
	const char *name, uint32_t gx, uint32_t gy, uint32_t gz,
	uint32_t bx, uint32_t by, uint32_t bz, size_t shared_bytes,
	const SparkGpuArg *args, uint32_t arg_count, SparkGpuError *out_err)
{
	(void)gz; (void)bx; (void)by; (void)bz; (void)shared_bytes; (void)arg_count;
	if ( strcmp(name, "sh_kv_shard_store_256") == 0 ) { *out_err = H2EmuKvShardStore(args); return 1; }
	if ( strcmp(name, "sh_kv_shard_gather_pack_256") == 0 ) { *out_err = H2EmuKvShardGatherPack(gy, args); return 1; }
	if ( strcmp(name, "sh_kv_shard_remap_256") == 0 ) { *out_err = H2EmuKvShardRemap(args); return 1; }
	if ( strcmp(name, "sh_kv_rows_remap_256") == 0 ) { *out_err = H2EmuKvRowsRemap(args); return 1; }
	if ( strcmp(name, "sh_attn_decode_256") == 0 ) { *out_err = H2EmuAttnDecode(gx, gy, args); return 1; }
	if ( strncmp(name, "sh_attn_latent_partial_", 23u) == 0 ) { *out_err = H2EmuLatentPartial(name, gx, gy, args); return 1; }
	if ( strcmp(name, "sh_attn_latent_merge_256") == 0 ) { *out_err = H2EmuLatentMerge(gx, gy, args); return 1; }
	if ( strcmp(name, "sh_attn_latent_fold_256") == 0 ) { *out_err = H2EmuLatentFold(gx, gy, args); return 1; }
	if ( strcmp(name, "head_candidate_256_1024_pdl_bf16") == 0 ) { *out_err = H2EmuHeadCandidate(gx, gy, args); return 1; }
	if ( strcmp(name, "head_commit_argmax_pdl_f32") == 0 ) { *out_err = H2EmuHeadCommit(gx, args); return 1; }
	if ( strcmp(name, "head_logits_rows_pdl_bf16") == 0 ) { *out_err = H2EmuHeadLogitsRows(gy, args); return 1; }
	if ( strcmp(name, "sample_rows_pdl_1") == 0 || strcmp(name, "sample_rows_pdl_256") == 0 ) { *out_err = H2EmuSampleRows(args); return 1; }
	if ( strcmp(name, "route_topk_select_256") == 0 ) { *out_err = H2EmuRouteTopkSelect(gx, args); return 1; }
	if ( strcmp(name, "route_topk_warp_256") == 0 ) { *out_err = H2EmuRouteTopkWarp(args); return 1; }
	if ( strcmp(name, "d41_topk_exact_fast_256") == 0 ) { *out_err = H2EmuTopkExactFast(gx, args); return 1; }
	if ( strcmp(name, "d41_topk_exact_chunk_reg_256") == 0 ) { *out_err = H2EmuTopkExactChunk(gx, gy, args); return 1; }
	if ( strcmp(name, "d41_topk_exact_gather_reg_256") == 0 ) { *out_err = H2EmuTopkExactGather(gx, args); return 1; }
	if ( strcmp(name, "idx_shard_pack_256") == 0 ) { *out_err = H2EmuIdxShardPack(gx, args); return 1; }
	if ( strcmp(name, "idx_shard_scatter_256") == 0 ) { *out_err = H2EmuIdxShardScatter(gx, args); return 1; }
	if ( strcmp(name, "idx_shard_topk_256") == 0 ) { *out_err = H2EmuIdxShardTopk(gx, args); return 1; }
	if ( strncmp(name, "std_linear_skinny_dense_", 24u) == 0 || strncmp(name, "std_linear_skinny_split_bf16_", 29u) == 0 ) { *out_err = H2EmuSkinnyDense(name, args); return 1; }
	if ( strncmp(name, "std_linear_skinny_multi_", 24u) == 0 ) { *out_err = H2EmuSkinnyMulti(name, args); return 1; }
	if ( strncmp(name, "std_linear_skinny_grouped_", 26u) == 0 ) { *out_err = H2EmuSkinnyGrouped(name, args); return 1; }
	if ( strcmp(name, "std_proj_head_gemv_128") == 0 ) { *out_err = H2EmuProjHeadGemv(args); return 1; }
	return 0;
}

static inline void H2EmuInstall(void)
{
	LmHostSetLaunchHook(H2EmuLaunchHook);
}

#endif
