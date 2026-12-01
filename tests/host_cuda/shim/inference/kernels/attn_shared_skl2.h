#pragma once

#include <cmath>
#include <cstring>
#include <stdint.h>
#include <vector>

#include "inference/kernels/dtype.cuh"
#include "inference/kernels/frame_error.h"
#include "inference/kernels/kernel_math.cuh"
#include "sparkpipe/spark_gpu.h"
#include "include/sparkpipe/spark_kv_shard.h"

enum AttnSharedSkl2Id
{
	ATTNSHAREDSKL2_gqa_split_reduce_sigmoid_gate_pdl_exact_bf16 = 0,
	ATTNSHAREDSKL2_sh_attn_latent_merge_256 = 1,
	ATTNSHAREDSKL2_sh_attn_latent_fold_256 = 2,
	ATTNSHAREDSKL2_sh_attn_latent_partial_512_64_h1 = 3,
	ATTNSHAREDSKL2_sh_attn_latent_partial_512_64_h2 = 4,
	ATTNSHAREDSKL2_sh_attn_latent_partial_512_0_h1 = 5,
	ATTNSHAREDSKL2_sh_attn_latent_partial_512_0_h2 = 6,
	ATTNSHAREDSKL2_sh_attn_latent_prefill_512_64 = 7,
	ATTNSHAREDSKL2_sh_attn_latent_prefill_512_0 = 8,
	ATTNSHAREDSKL2_sh_attn_latent_prefill_q16_dense = 9,
	ATTNSHAREDSKL2_sh_attn_latent_prefill_q16_sparse = 10,
	ATTNSHAREDSKL2_sh_gqa_shard_tiled_128_128_d = 11,
	ATTNSHAREDSKL2_sh_gqa_shard_tiled_128_128_p = 12,
	ATTNSHAREDSKL2_sh_gqa_shard_tiled_192_128_d = 13,
	ATTNSHAREDSKL2_sh_gqa_shard_tiled_192_128_p = 14,
	ATTNSHAREDSKL2_sh_gqa_shard_tiled_256_256_d = 15,
	ATTNSHAREDSKL2_sh_gqa_shard_tiled_256_256_p = 16,
	ATTNSHAREDSKL2_sh_gqa_shard_tiled_512_512_d = 17,
	ATTNSHAREDSKL2_sh_gqa_shard_tiled_512_512_p = 18,
	ATTNSHAREDSKL2_causal_conv_tiled_4_swish_bf16_pdl = 19,
	ATTNSHAREDSKL2_sh_causal_conv_tiled_4_swish_f32 = 20,
	ATTNSHAREDSKL2_sh_causal_conv_tiled_4_d3_swish_bf16 = 21,
	ATTNSHAREDSKL2_causal_conv_serial_256_4_swish_bf16_pdl = 22,
	ATTNSHAREDSKL2_sh_causal_conv_serial_4_swish_f32 = 23,
	ATTNSHAREDSKL2_sh_causal_conv_serial_4_d3_swish_bf16 = 24,
	ATTNSHAREDSKL2_sh_delta_rule_chunk_16 = 25,
	ATTNSHAREDSKL2_sh_delta_rule_chunk_32 = 26,
	ATTNSHAREDSKL2_sh_delta_rule_chunk_64 = 27,
	ATTNSHAREDSKL2_sh_delta_rule_chunk_128 = 28,
	ATTNSHAREDSKL2_latent_attn_decode_512_64 = 29,
	ATTNSHAREDSKL2_sh_attn_decode_256 = 30,
	ATTNSHAREDSKL2_sh_attn_latent_split_merge_256 = 31,
	ATTNSHAREDSKL2_sh_attn_prefill_block_table_32 = 32,
	ATTNSHAREDSKL2_sh_attn_prefill_sparse_union_256 = 33,
	ATTNSHAREDSKL2_sh_gqa_shard_merge_256 = 34,
	ATTNSHAREDSKL2_sh_attn_latent_shard_split_256 = 35,
	ATTNSHAREDSKL2_sh_attn_rope_row_256 = 36,
	ATTNSHAREDSKL2_delta_rule_decode1_256_128_128_4_pdl = 37,
	ATTNSHAREDSKL2_sh_delta_rule_column_128 = 38,
	ATTNSHAREDSKL2_sh_kv_shard_store_256 = 39,
	ATTNSHAREDSKL2_sh_kv_shard_path_move_256 = 40,
	ATTNSHAREDSKL2_sh_kv_shard_gather_pack_256 = 41,
	ATTNSHAREDSKL2_sh_kv_shard_remap_256 = 42,
	ATTNSHAREDSKL2_sh_kv_rows_remap_256 = 43,
	ATTNSHAREDSKL2_COUNT = 44
};

struct HostKvViewRaw
{
	uint8_t *pool;
	const uint32_t *page_table;
	uint32_t page_table_stride;
	uint32_t sequence_count;
	uint32_t pool_page_count;
	LmFrameError *access_error;
};

struct HostKvShardViewRaw
{
	HostKvViewRaw pages;
	SparkKvShard shard;
};

struct HostKvAnyViewRaw
{
	HostKvViewRaw pages;
	SparkKvShard shard;
	SparkKvShard owner_shard;
	uint32_t mode;
	const uint8_t *keys;
	uint64_t rank_stride;
	const uint32_t *key_offset;
	const uint32_t *key_context;
	uint32_t key_begin;
	uint32_t key_end;
};

static inline bool HostKvCheckSeq(const HostKvViewRaw &v, uint32_t row, uint32_t seq)
{
	if (v.pool == 0 || v.page_table == 0 || v.page_table_stride == 0u || v.sequence_count == 0u || v.pool_page_count == 0u || v.access_error == 0)
	{
		LmFrameErrorReport(v.access_error, LM_FRAME_ERROR_INVALID_VIEW, 1u, row, seq, 0xffffffffu, 0xffffffffu);
		return false;
	}
	if (seq >= v.sequence_count)
	{
		LmFrameErrorReport(v.access_error, LM_FRAME_ERROR_SEQUENCE_OUT_OF_RANGE, 1u, row, seq, 0xffffffffu, 0xffffffffu);
		return false;
	}
	return true;
}

static inline uint8_t *HostKvShardSlot(const HostKvShardViewRaw &v, uint32_t seq, uint32_t pos, uint32_t row, uint32_t kind, uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes, bool replica = false)
{
	const uint32_t page = pos / page_slots, sip = pos % page_slots;
	if (v.shard.degree > 1u && SparkKvShardOwns(v.shard, pos) == 0u)
	{
		LmFrameErrorReport(v.pages.access_error, LM_FRAME_ERROR_SHARD_NOT_OWNED, kind, row, seq, pos, page);
		return 0;
	}
	if (seq >= v.pages.sequence_count)
	{
		LmFrameErrorReport(v.pages.access_error, LM_FRAME_ERROR_SEQUENCE_OUT_OF_RANGE, kind, row, seq, pos, 0xffffffffu);
		return 0;
	}
	if (page >= v.pages.page_table_stride)
	{
		LmFrameErrorReport(v.pages.access_error, LM_FRAME_ERROR_PAGE_TABLE_OUT_OF_RANGE, kind, row, seq, pos, page);
		return 0;
	}
	const uint32_t phys = v.pages.page_table[(uint64_t)seq * v.pages.page_table_stride + page];
	if (phys == 0xffffffffu)
	{
		LmFrameErrorReport(v.pages.access_error, LM_FRAME_ERROR_PAGE_UNMAPPED, kind, row, seq, pos, page);
		return 0;
	}
	if (phys >= v.pages.pool_page_count)
	{
		LmFrameErrorReport(v.pages.access_error, LM_FRAME_ERROR_POOL_PAGE_OUT_OF_RANGE, kind, row, seq, pos, phys);
		return 0;
	}
	const uint32_t pstr = (!replica && v.shard.degree > 1u) ? (page_bytes / v.shard.degree) : page_bytes;
	const uint32_t lsip = (!replica && v.shard.degree > 1u) ? SparkKvShardLocalIndex(v.shard, sip) : sip;
	return v.pages.pool + (uint64_t)phys * pstr + (uint64_t)lsip * slot_bytes;
}

static inline const uint8_t *HostKvAnySlot(const HostKvAnyViewRaw &v, uint32_t seq, uint32_t pos, uint32_t row, uint32_t kind, uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes)
{
	if (v.mode == 0u || v.mode == 3u)
	{
		HostKvShardViewRaw s = { v.pages, v.shard };
		return HostKvShardSlot(s, seq, pos, row, kind, page_slots, page_bytes, slot_bytes, v.mode == 3u);
	}
	const SparkKvShard sh = v.mode == 2u ? v.owner_shard : v.shard;
	const uint32_t own = sh.degree > 1u ? SparkKvShardOwner(sh, pos) : 0u;
	const uint32_t loc = sh.degree > 1u ? SparkKvShardLocalIndex(sh, pos) : pos;
	const bool own_ok = v.mode == 2u || (v.shard.degree <= 1u || own == v.shard.rank);
	if (!own_ok || seq >= v.pages.sequence_count || pos >= v.key_context[seq] || loc < v.key_begin || loc >= v.key_end)
	{
		const uint32_t ec = !own_ok ? (uint32_t)LM_FRAME_ERROR_SHARD_NOT_OWNED
			: (seq >= v.pages.sequence_count ? (uint32_t)LM_FRAME_ERROR_SEQUENCE_OUT_OF_RANGE : (uint32_t)LM_FRAME_ERROR_PAGE_TABLE_OUT_OF_RANGE);
		LmFrameErrorReport(v.pages.access_error, ec, kind, row, seq, pos, pos / page_slots);
		return 0;
	}
	const uint8_t *base = v.mode == 2u ? (v.keys + (uint64_t)own * v.rank_stride) : v.keys;
	return base + ((uint64_t)v.key_offset[seq] + loc - v.key_begin) * slot_bytes;
}

template<bool Dependent = true, typename... Args>
static inline SparkGpuError AttnSharedSkl2Launch(uint32_t, dim3, uint32_t, uint32_t, SparkGpuStream, Args...)
{
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
}

template<bool Dependent = true, class ViewT>
static inline SparkGpuError AttnSharedSkl2Launch(
	uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	ViewT view_in, const uint16_t *rows_bf16, const uint32_t *seq_of_row, const uint32_t *pos_of_row,
	uint32_t row_count, uint32_t elements, uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	HostKvShardViewRaw v;
	memcpy(&v, &view_in, sizeof(v));
	for (uint32_t row = 0u; row < row_count; ++row)
	{
		const uint32_t pos = pos_of_row[row];
		if (v.shard.degree > 1u && SparkKvShardOwns(v.shard, pos) == 0u)
			continue;
		uint8_t *slot = HostKvShardSlot(v, seq_of_row[row], pos, row, 2u, page_slots, page_bytes, slot_bytes);
		if (slot == 0)
			continue;
		memcpy(slot, rows_bf16 + (uint64_t)row * elements, (size_t)elements * 2u);
	}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true, class ViewT>
static inline SparkGpuError AttnSharedSkl2Launch(
	uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	ViewT view_in, const uint32_t *seq_of_row, const uint32_t *path_rows, const uint32_t *path_count,
	const uint32_t *slots, uint32_t elements, uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes)
{
	(void)id; (void)block; (void)shared; (void)stream;
	HostKvShardViewRaw v;
	memcpy(&v, &view_in, sizeof(v));
	const uint32_t n = path_count[0] < grid.x ? path_count[0] : grid.x;
	for (uint32_t idx = 1u; idx < n; ++idx)
	{
		const uint32_t src = slots[path_rows[idx]], dst = slots[path_rows[0]] + idx;
		if (src == dst || (v.shard.degree > 1u && SparkKvShardOwns(v.shard, dst) == 0u))
			continue;
		uint8_t *from = HostKvShardSlot(v, seq_of_row[path_rows[idx]], src, path_rows[idx], 1u, page_slots, page_bytes, slot_bytes);
		uint8_t *to = HostKvShardSlot(v, seq_of_row[path_rows[0]], dst, path_rows[0], 2u, page_slots, page_bytes, slot_bytes);
		if (from != 0 && to != 0)
			memcpy(to, from, (size_t)elements * 2u);
	}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true, class ViewT>
static inline SparkGpuError AttnSharedSkl2Launch(
	uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	ViewT view_in, const uint32_t *sequences, const uint32_t *key_offset, const uint32_t *key_context,
	uint32_t key_begin, uint32_t key_end, uint32_t out_base, uint8_t *keys, uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes)
{
	(void)id; (void)block; (void)shared; (void)stream;
	HostKvShardViewRaw v;
	memcpy(&v, &view_in, sizeof(v));
	for (uint32_t entry = 0u; entry < grid.y; ++entry)
	{
		const uint32_t seq = sequences[entry], ctx = key_context[seq], off = key_offset[seq];
		uint32_t cnt = SparkKvShardGatherKeys(v.shard, ctx);
		if (key_end < cnt) cnt = key_end;
		for (uint32_t loc = key_begin; loc < cnt; ++loc)
		{
			const uint32_t pos = SparkKvShardLocalPosition(v.shard, loc);
			const uint8_t *slot = pos < ctx ? HostKvShardSlot(v, seq, pos, entry, 1u, page_slots, page_bytes, slot_bytes) : 0;
			uint8_t *dst = keys + ((uint64_t)off + (loc - out_base)) * slot_bytes;
			if (slot != 0) memcpy(dst, slot, slot_bytes); else memset(dst, 0, slot_bytes);
		}
	}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true, class ViewT>
static inline SparkGpuError AttnSharedSkl2Launch(
	uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint16_t *query_bf16, ViewT view_in, const uint32_t *sequence_of_row, const uint32_t *context_length,
	const uint32_t *selected_positions, uint32_t selected_count, uint32_t heads, float qk_scale,
	uint16_t *output_bf16, const uint32_t *row_position, const uint32_t *fork_positions, const uint32_t *slot_offsets,
	uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes)
{
	(void)id; (void)block; (void)shared; (void)stream;
	HostKvShardViewRaw v;
	memcpy(&v, &view_in, sizeof(v));
	const uint32_t latent = 512u, rope = 64u, dim = latent + rope;
	for (uint32_t row = 0u; row < grid.x; ++row)
	{
		const uint32_t seq = sequence_of_row[row];
		if (!HostKvCheckSeq(v.pages, row, seq)) continue;
		const uint32_t fk = fork_positions != 0 ? fork_positions[row] : 0xffffffffu;
		const uint32_t soff = slot_offsets != 0 ? slot_offsets[row] : 0u;
		const uint32_t maxp = row_position != 0 ? row_position[row] : 0xffffffffu;
		const uint32_t positions = selected_positions != 0 ? selected_count : context_length[seq];
		for (uint32_t head = 0u; head < grid.y; ++head)
		{
			std::vector<float> acc(latent, 0.0f);
			float rmax = -INFINITY, rsum = 0.0f;
			const uint16_t *q = query_bf16 + ((uint64_t)row * heads + head) * dim;
			bool failed = false;
			for (uint32_t step = 0u; step < positions; ++step)
			{
				uint32_t pos = selected_positions != 0 ? selected_positions[(uint64_t)row * selected_count + step] : step;
				if (row_position != 0 && pos > maxp) continue;
				if (pos >= fk) pos += soff;
				const uint16_t *slot = (const uint16_t *)HostKvShardSlot(v, seq, pos, row, 1u, page_slots, page_bytes, slot_bytes);
				if (slot == 0) { failed = true; break; }
				float s = 0.0f;
				for (uint32_t i = 0u; i < dim; ++i) s += LmBf16ToFloat(q[i]) * LmBf16ToFloat(slot[i]);
				s *= qk_scale;
				const float prev = rmax; rmax = fmaxf(rmax, s);
				const float sc = prev == -INFINITY ? 0.0f : expf(prev - rmax);
				const float pr = expf(s - rmax);
				rsum = rsum * sc + pr;
				const float vw = SparkMathAttentionValueWeight(pr);
				for (uint32_t i = 0u; i < latent; ++i) acc[i] = acc[i] * sc + vw * LmBf16ToFloat(slot[i]);
			}
			if (failed) continue;
			const float den = fmaxf(rsum, 1.0e-20f);
			uint16_t *out = output_bf16 + ((uint64_t)row * heads + head) * latent;
			for (uint32_t i = 0u; i < latent; ++i) out[i] = LmFloatToBf16(acc[i] / den);
		}
	}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true, class ViewT>
static inline SparkGpuError AttnSharedSkl2Launch(
	uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	ViewT cache_in, const uint16_t *query_bf16, uint64_t query_rank_stride, uint32_t heads_per_rank,
	const uint32_t *sequence_of_row, const uint32_t *context_length, const uint32_t *row_position,
	const uint32_t *selected_positions, uint32_t selected_count, uint32_t dense_limit, float qk_scale,
	float *partials, uint64_t partial_rank_stride, uint32_t record_heads, uint32_t record_copies,
	const uint32_t *split_positions, const uint32_t *split_offsets,
	const uint32_t *fork_positions, const uint32_t *slot_offsets, uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes)
{
	(void)block; (void)shared; (void)stream;
	HostKvAnyViewRaw c;
	memcpy(&c, &cache_in, sizeof(c));
	const uint32_t rope = (id == ATTNSHAREDSKL2_sh_attn_latent_partial_512_64_h1 || id == ATTNSHAREDSKL2_sh_attn_latent_partial_512_64_h2) ? 64u : 0u;
	const uint32_t hpb = (id == ATTNSHAREDSKL2_sh_attn_latent_partial_512_64_h2 || id == ATTNSHAREDSKL2_sh_attn_latent_partial_512_0_h2) ? 2u : 1u;
	const uint32_t latent = 512u, width = latent + rope;
	const uint32_t total_heads = grid.x * hpb, rows = grid.y;
	for (uint32_t row = 0u; row < rows; ++row)
	{
		const uint32_t seq = sequence_of_row[row];
		if (!HostKvCheckSeq(c.pages, row, seq)) continue;
		uint32_t dense = context_length[seq];
		uint32_t rpos = 0xffffffffu;
		if (row_position != 0)
		{
			rpos = row_position[row];
			if (rpos == 0xffffffffu) dense = 0u;
			else if (rpos < dense) dense = rpos + 1u;
		}
		const bool listed = selected_positions != 0 && dense > dense_limit;
		std::vector<uint32_t> keys;
		if (listed && split_positions != 0)
		{
			const uint32_t f0 = split_offsets[(uint64_t)row * (c.shard.degree + 1u) + c.shard.rank];
			const uint32_t f1 = split_offsets[(uint64_t)row * (c.shard.degree + 1u) + c.shard.rank + 1u];
			for (uint32_t i = f0; i < f1; ++i) keys.push_back(split_positions[(uint64_t)row * selected_count + i]);
		}
		else if (listed)
		{
			for (uint32_t i = 0u; i < selected_count; ++i)
			{
				const uint32_t p = selected_positions[(uint64_t)row * selected_count + i];
				if ((row_position == 0 || p <= rpos) && (c.shard.degree <= 1u || SparkKvShardOwns(c.shard, p) != 0u))
					keys.push_back(p);
			}
		}
		else
		{
			const uint32_t cnt = SparkKvShardLocalKeys(c.shard, dense);
			for (uint32_t i = 0u; i < cnt; ++i) keys.push_back(SparkKvShardLocalPosition(c.shard, i));
		}
		const uint32_t fk = fork_positions != 0 ? fork_positions[row] : 0xffffffffu;
		const uint32_t soff = slot_offsets != 0 ? slot_offsets[row] : 0u;
		for (uint32_t gh = 0u; gh < total_heads; ++gh)
		{
			const uint32_t rq = gh / heads_per_rank, hr = gh % heads_per_rank;
			const uint16_t *q = query_bf16 + (uint64_t)rq * query_rank_stride + ((uint64_t)row * heads_per_rank + hr) * width;
			std::vector<float> acc(latent, 0.0f);
			float rmax = -INFINITY, rsum = 0.0f;
			for (uint32_t pos : keys)
			{
				if (pos >= fk) pos += soff;
				const uint16_t *slot = (const uint16_t *)HostKvAnySlot(c, seq, pos, row, 1u, page_slots, page_bytes, slot_bytes);
				if (slot == 0) break;
				float dot = 0.0f;
				for (uint32_t i = 0u; i < width; ++i) dot += LmBf16ToFloat(q[i]) * LmBf16ToFloat(slot[i]);
				const float sc = dot * qk_scale;
				const float prev = rmax; rmax = fmaxf(rmax, sc);
				const float alpha = prev == -INFINITY ? 0.0f : expf(prev - rmax);
				const float pr = expf(sc - rmax);
				rsum = rsum * alpha + pr;
				const float vw = SparkMathAttentionValueWeight(pr);
				for (uint32_t i = 0u; i < latent; ++i) acc[i] = acc[i] * alpha + vw * LmBf16ToFloat(slot[i]);
			}
			const uint32_t rhq = gh / record_heads, rhr = gh % record_heads;
			for (uint32_t cp = 0u; cp < record_copies; ++cp)
			{
				float *dst = partials + ((uint64_t)rhq * record_copies + cp) * partial_rank_stride + ((uint64_t)row * record_heads + rhr) * 514u;
				dst[0] = rmax; dst[1] = rsum;
				for (uint32_t i = 0u; i < latent; ++i) dst[2u + i] = acc[i];
			}
		}
	}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError AttnSharedSkl2Launch(
	uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const float *partials, uint64_t source_stride, uint32_t sources, uint32_t heads_per_rank,
	uint16_t *output_bf16, uint32_t latent, const float *sinks)
{
	(void)id; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < grid.x; ++row)
		for (uint32_t head = 0u; head < grid.y; ++head)
		{
			const uint64_t base = ((uint64_t)row * heads_per_rank + head) * (latent + 2u);
			float gm = -INFINITY, den = 0.0f;
			for (uint32_t s = 0u; s < sources; ++s) gm = fmaxf(gm, partials[base + (uint64_t)s * source_stride]);
			std::vector<float> sc(sources, 0.0f);
			for (uint32_t s = 0u; s < sources; ++s)
			{
				const float lm = partials[base + (uint64_t)s * source_stride];
				if (lm > -INFINITY && gm > -INFINITY) sc[s] = expf(lm - gm);
				den += partials[base + (uint64_t)s * source_stride + 1u] * sc[s];
			}
			if (sinks != 0) den += gm == -INFINITY ? expf(sinks[head]) : expf(sinks[head] - gm);
			den = fmaxf(den, 1.0e-20f);
			uint16_t *out = output_bf16 + ((uint64_t)row * heads_per_rank + head) * latent;
			for (uint32_t e = 0u; e < latent; ++e)
			{
				float tot = 0.0f;
				for (uint32_t s = 0u; s < sources; ++s) tot += partials[base + 2u + (uint64_t)s * source_stride + e] * sc[s];
				out[e] = LmFloatToBf16(tot / den);
			}
		}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError AttnSharedSkl2Launch(
	uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const float *partials, uint64_t source_stride, uint32_t sources, uint32_t heads_per_rank,
	float *running, uint32_t latent, uint32_t first)
{
	(void)id; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < grid.x; ++row)
		for (uint32_t head = 0u; head < grid.y; ++head)
		{
			const uint64_t base = ((uint64_t)row * heads_per_rank + head) * (latent + 2u);
			const float rm = first != 0u ? -INFINITY : running[base];
			const float rd = first != 0u ? 0.0f : running[base + 1u];
			float gm = rm;
			for (uint32_t s = 0u; s < sources; ++s) gm = fmaxf(gm, partials[base + (uint64_t)s * source_stride]);
			std::vector<float> sc(sources, 0.0f);
			float den = 0.0f;
			for (uint32_t s = 0u; s < sources; ++s)
			{
				const float lm = partials[base + (uint64_t)s * source_stride];
				if (lm > -INFINITY && gm > -INFINITY) sc[s] = expf(lm - gm);
				den += partials[base + (uint64_t)s * source_stride + 1u] * sc[s];
			}
			const float rs = (rm > -INFINITY && gm > -INFINITY) ? expf(rm - gm) : 0.0f;
			den += rd * rs;
			running[base] = gm; running[base + 1u] = den;
			for (uint32_t e = 0u; e < latent; ++e)
			{
				float tot = first != 0u ? 0.0f : running[base + 2u + e] * rs;
				for (uint32_t s = 0u; s < sources; ++s) tot += partials[base + 2u + (uint64_t)s * source_stride + e] * sc[s];
				running[base + 2u + e] = tot;
			}
		}
	return SPARK_GPU_SUCCESS;
}

static inline void HostDeltaRuleRun(
	uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index,
	const uint32_t *seq_row_begin, const uint32_t *seq_row_count,
	const uint16_t *query_bf16, const uint16_t *key_bf16, const uint16_t *value_bf16,
	const float *forget_gate, const float *write_gate, uint16_t *output_bf16,
	uint32_t key_heads, uint32_t value_heads_per_key, uint32_t sequences, uint32_t commit,
	const uint32_t *seq_row_indices, const uint32_t *state_loads, const uint32_t *state_saves, float *snapshots)
{
	const float q_scale = 1.0f / sqrtf(128.0f);
	for (uint32_t seq = 0u; seq < sequences; ++seq)
	{
		const uint32_t beg = seq_row_begin != 0 ? seq_row_begin[seq] : seq;
		uint32_t end = seq_row_begin != 0 ? seq_row_begin[seq + 1u] : (seq + 1u);
		if (seq_row_count != 0) end = beg + seq_row_count[seq];
		for (uint32_t head = 0u; head < key_heads; ++head)
		{
			float *state = (float *)(state_pool + (uint64_t)state_index[seq] * slot_bytes) + (uint64_t)head * 128u * 128u;
			std::vector<float> cur(state, state + 128u * 128u);
			for (uint32_t ord = beg; ord < end; ++ord)
			{
				const uint32_t row = seq_row_indices != 0 ? seq_row_indices[ord] : ord;
				if (state_loads != 0 && state_loads[row] != 0xffffffffu)
				{
					const float *snap = snapshots + (((uint64_t)state_loads[row] * key_heads) + head) * 128u * 128u;
					cur.assign(snap, snap + 128u * 128u);
				}
				const uint64_t rh = (uint64_t)row * key_heads + head;
				float k[128], q[128], ks = 0.0f, qs = 0.0f;
				for (uint32_t i = 0u; i < 128u; ++i)
				{
					k[i] = LmBf16ToFloat(key_bf16[rh * 128u + i]); ks += k[i] * k[i];
					q[i] = LmBf16ToFloat(query_bf16[rh * 128u + i]); qs += q[i] * q[i];
				}
				const float ki = 1.0f / sqrtf(ks + 1.0e-6f), qi = q_scale / sqrtf(qs + 1.0e-6f);
				for (uint32_t i = 0u; i < 128u; ++i) { k[i] *= ki; q[i] *= qi; }
				const float beta = write_gate[rh];
				const float *fg = forget_gate + rh * 128u;
				const uint16_t *val = value_bf16 + rh * value_heads_per_key * 128u;
				uint16_t *out = output_bf16 + rh * 128u;
				for (uint32_t c = 0u; c < 128u; ++c)
				{
					float pred = 0.0f;
					for (uint32_t r = 0u; r < 128u; ++r) pred += cur[r * 128u + c] * fg[r] * k[r];
					const float coeff = beta * (LmBf16ToFloat(val[c]) - pred);
					float tot = 0.0f;
					for (uint32_t r = 0u; r < 128u; ++r)
					{
						cur[r * 128u + c] = fg[r] * cur[r * 128u + c] + coeff * k[r];
						tot += cur[r * 128u + c] * q[r];
					}
					out[c] = LmFloatToBf16(tot);
				}
				if (state_saves != 0 && state_saves[row] != 0xffffffffu)
				{
					float *snap = snapshots + (((uint64_t)state_saves[row] * key_heads) + head) * 128u * 128u;
					memcpy(snap, cur.data(), 128u * 128u * sizeof(float));
				}
			}
			if (commit != 0u) memcpy(state, cur.data(), 128u * 128u * sizeof(float));
		}
	}
}

template<bool Dependent = true>
static inline SparkGpuError AttnSharedSkl2Launch(
	uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index,
	const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count,
	const uint16_t *query_bf16, const uint16_t *key_bf16, const uint16_t *value_bf16,
	const float *forget_gate, const float *write_gate, uint16_t *output_bf16,
	uint32_t key_heads, uint32_t value_heads_per_key, uint32_t sequences, uint32_t commit,
	const uint32_t *sequence_row_indices, const uint32_t *state_loads, const uint32_t *state_saves, float *snapshots)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	HostDeltaRuleRun(state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count, query_bf16, key_bf16, value_bf16,
		forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key, sequences, commit, sequence_row_indices, state_loads, state_saves, snapshots);
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError AttnSharedSkl2Launch(
	uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index,
	const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count,
	const uint16_t *query_bf16, const uint16_t *key_bf16, const uint16_t *value_bf16,
	const float *forget_gate, const float *write_gate, uint16_t *output_bf16,
	uint32_t key_heads, uint32_t value_heads_per_key, uint32_t sequences, uint32_t commit,
	const uint32_t *sequence_row_indices)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	HostDeltaRuleRun(state_pool, slot_bytes, state_index, sequence_row_begin, sequence_row_count, query_bf16, key_bf16, value_bf16,
		forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key, sequences, commit, sequence_row_indices, 0, 0, 0);
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError AttnSharedSkl2Launch(
	uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	uint8_t *state_pool, uint32_t slot_bytes, const uint32_t *state_index,
	const uint32_t *sequence_row_begin,
	const uint16_t *query_bf16, const uint16_t *key_bf16, const uint16_t *value_bf16,
	const float *forget_gate, const float *write_gate, uint16_t *output_bf16,
	uint32_t key_heads, uint32_t value_heads_per_key, uint32_t sequences, uint32_t commit,
	const uint32_t *sequence_row_indices)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	HostDeltaRuleRun(state_pool, slot_bytes, state_index, sequence_row_begin, 0, query_bf16, key_bf16, value_bf16,
		forget_gate, write_gate, output_bf16, key_heads, value_heads_per_key, sequences, commit, sequence_row_indices, 0, 0, 0);
	return SPARK_GPU_SUCCESS;
}

template<class Weight>
static inline void HostCausalConvRun(
	uint32_t dilation, uint16_t *window, const uint32_t *state_index,
	const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count,
	const uint16_t *input_bf16, const Weight *weight, uint16_t *output_bf16,
	uint32_t channels, uint32_t sequences, uint32_t commit,
	const uint32_t *sequence_row_indices, const uint32_t *parent_rows)
{
	const uint32_t span = 3u * dilation + 1u;
	for (uint32_t seq = 0u; seq < sequences; ++seq)
	{
		const uint32_t beg = sequence_row_begin != 0 ? sequence_row_begin[seq] : seq;
		uint32_t end = sequence_row_begin != 0 ? sequence_row_begin[seq + 1u] : (seq + 1u);
		if (sequence_row_count != 0) end = beg + sequence_row_count[seq];
		uint16_t *slot = window + (uint64_t)state_index[seq] * channels * span;
		for (uint32_t ch = 0u; ch < channels; ++ch)
		{
			float tw[4];
			for (uint32_t t = 0u; t < 4u; ++t)
				tw[t] = sizeof(Weight) == 2u ? LmBf16ToFloat((uint16_t)weight[(uint64_t)ch * 4u + t]) : (float)weight[(uint64_t)ch * 4u + t];
			std::vector<uint16_t> taps(span);
			for (uint32_t t = 0u; t < span; ++t) taps[t] = slot[(uint64_t)ch * span + t];
			for (uint32_t ord = beg; ord < end; ++ord)
			{
				const uint32_t row = sequence_row_indices != 0 ? sequence_row_indices[ord] : ord;
				if (parent_rows != 0)
				{
					uint32_t anc = row, miss = span;
					for (uint32_t k = 0u; k < span; ++k)
					{
						if (anc != 0xffffffffu)
						{
							taps[span - 1u - k] = input_bf16[(uint64_t)anc * channels + ch];
							if (k + 1u < span) anc = parent_rows[anc];
						}
						else
						{
							if (miss == span) miss = k;
							taps[span - 1u - k] = slot[(uint64_t)ch * span + (span - 1u - k) + miss];
						}
					}
				}
				else
				{
					for (uint32_t k = 0u; k + 1u < span; ++k) taps[k] = taps[k + 1u];
					taps[span - 1u] = input_bf16[(uint64_t)row * channels + ch];
				}
				float tot = 0.0f;
				for (uint32_t t = 0u; t < 4u; ++t) tot += LmBf16ToFloat(taps[t * dilation]) * tw[t];
				if (sizeof(Weight) == 2u) tot = LmBf16ToFloat(LmFloatToBf16(tot));
				output_bf16[(uint64_t)row * channels + ch] = LmFloatToBf16(SparkMathSwishFast(tot));
			}
			if (commit != 0u && parent_rows == 0)
				for (uint32_t t = 0u; t < span; ++t) slot[(uint64_t)ch * span + t] = taps[t];
		}
	}
}

template<bool Dependent = true, class Weight>
static inline SparkGpuError AttnSharedSkl2Launch(
	uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	uint16_t *window, const uint32_t *state_index, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count,
	const uint16_t *input_bf16, const Weight *weight, uint16_t *output_bf16,
	uint32_t channels, uint32_t sequences, uint32_t commit, const uint32_t *sequence_row_indices, const uint32_t *parent_rows)
{
	(void)grid; (void)block; (void)shared; (void)stream;
	const uint32_t dil = (id == ATTNSHAREDSKL2_sh_causal_conv_serial_4_d3_swish_bf16 || id == ATTNSHAREDSKL2_sh_causal_conv_tiled_4_d3_swish_bf16) ? 3u : 1u;
	HostCausalConvRun(dil, window, state_index, sequence_row_begin, sequence_row_count, input_bf16, weight, output_bf16,
		channels, sequences, commit, sequence_row_indices, parent_rows);
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true, class Weight>
static inline SparkGpuError AttnSharedSkl2Launch(
	uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	uint16_t *window, const uint32_t *state_index, const uint32_t *sequence_row_begin, const uint32_t *sequence_row_count,
	const uint16_t *input_bf16, const Weight *weight, uint16_t *output_bf16,
	uint32_t channels, uint32_t sequences, uint32_t commit, const uint32_t *sequence_row_indices)
{
	return AttnSharedSkl2Launch<Dependent>(id, grid, block, shared, stream, window, state_index, sequence_row_begin, sequence_row_count,
		input_bf16, weight, output_bf16, channels, sequences, commit, sequence_row_indices, (const uint32_t *)0);
}

template<bool Dependent = true>
static inline SparkGpuError AttnSharedSkl2Launch(
	uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	uint32_t degree, uint32_t grain, uint32_t chunk_slots, const uint32_t *old_bound,
	uint32_t capacity, uint32_t *table)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	const uint32_t old = *old_bound;
	const SparkKvShard sh = { degree, 0u, grain };
	for (uint32_t pos = 0u; pos < capacity; ++pos)
	{
		if (pos >= old)
		{
			table[pos] = 0xffffffffu;
			continue;
		}
		const uint32_t own = SparkKvShardOwner(sh, pos);
		const uint32_t loc = SparkKvShardLocalIndex(sh, pos);
		const uint32_t chunk = loc / chunk_slots;
		const uint32_t rem = loc - chunk * chunk_slots;
		table[pos] = (chunk * degree + own) * chunk_slots + rem;
	}
	return SPARK_GPU_SUCCESS;
}

template<bool Dependent = true>
static inline SparkGpuError AttnSharedSkl2Launch(
	uint32_t id, dim3 grid, uint32_t block, uint32_t shared, SparkGpuStream stream,
	const uint32_t *position_of_row, uint32_t row_count, uint32_t tail_slot,
	uint32_t capacity, uint32_t *table, LmFrameError *error)
{
	(void)id; (void)grid; (void)block; (void)shared; (void)stream;
	for (uint32_t row = 0u; row < row_count; ++row)
	{
		const uint32_t pos = position_of_row[row];
		if (pos >= capacity)
		{
			LmFrameErrorReport(error, LM_FRAME_ERROR_PAGE_TABLE_OUT_OF_RANGE, 2u, row, 0u, pos, capacity);
			continue;
		}
		if (row == 0u || position_of_row[row - 1u] != pos)
			table[pos] = tail_slot + row;
	}
	return SPARK_GPU_SUCCESS;
}

static inline SparkGpuError AttnSharedSkl2_sh_kv_shard_store_256(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *v, const void *rows_bf16, const void *seq, const void *pos, uint32_t row_count, uint32_t elements, uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes)
{ (void)dep; HostKvShardViewRaw raw; memcpy(&raw, v, sizeof(raw)); return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_kv_shard_store_256, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, raw, (const uint16_t *)rows_bf16, (const uint32_t *)seq, (const uint32_t *)pos, row_count, elements, page_slots, page_bytes, slot_bytes); }
static inline SparkGpuError AttnSharedSkl2_sh_kv_shard_path_move_256(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *v, const void *seq, const void *pr, const void *pc, const void *slots, uint32_t elements, uint32_t page_slots, uint32_t page_bytes, uint32_t slot_bytes)
{ (void)dep; HostKvShardViewRaw raw; memcpy(&raw, v, sizeof(raw)); return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_kv_shard_path_move_256, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, raw, (const uint32_t *)seq, (const uint32_t *)pr, (const uint32_t *)pc, (const uint32_t *)slots, elements, page_slots, page_bytes, slot_bytes); }
static inline SparkGpuError AttnSharedSkl2_sh_kv_shard_gather_pack_256(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *v, const void *seqs, const void *koff, const void *kctx, uint32_t kb, uint32_t ke, uint32_t ob, const void *keys, uint32_t ps, uint32_t pb, uint32_t sb)
{ (void)dep; HostKvShardViewRaw raw; memcpy(&raw, v, sizeof(raw)); return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_kv_shard_gather_pack_256, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, raw, (const uint32_t *)seqs, (const uint32_t *)koff, (const uint32_t *)kctx, kb, ke, ob, (uint8_t *)keys, ps, pb, sb); }
static inline SparkGpuError AttnSharedSkl2_sh_kv_shard_remap_256(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, uint32_t deg, uint32_t grain, uint32_t cs, const void *ob, uint32_t cap, const void *tbl)
{ (void)dep; return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_kv_shard_remap_256, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, deg, grain, cs, (const uint32_t *)ob, cap, (uint32_t *)tbl); }
static inline SparkGpuError AttnSharedSkl2_sh_kv_rows_remap_256(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *pos, uint32_t rc, uint32_t ts, uint32_t cap, const void *tbl, const void *err)
{ (void)dep; return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_kv_rows_remap_256, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint32_t *)pos, rc, ts, cap, (uint32_t *)tbl, (LmFrameError *)err); }
static inline SparkGpuError AttnSharedSkl2_sh_attn_rope_row_256(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *rows, const void *pos, uint32_t rs, uint32_t ro, uint32_t rd, float l2t, float n2d, const void *ift, uint32_t flags)
{ (void)gx; (void)gy; (void)gz; (void)sh; (void)dep; (void)s; (void)rows; (void)pos; (void)rs; (void)ro; (void)rd; (void)l2t; (void)n2d; (void)ift; (void)flags; return SPARK_GPU_SUCCESS; }
static inline SparkGpuError AttnSharedSkl2_sh_attn_decode_256(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *q, const void *v, const void *seq, const void *ctx, const void *sel, uint32_t sc, uint32_t heads, float qks, const void *out, const void *rp, const void *fp, const void *so, uint32_t ps, uint32_t pb, uint32_t sb)
{ (void)dep; HostKvShardViewRaw raw; memcpy(&raw, v, sizeof(raw)); return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_attn_decode_256, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const uint16_t *)q, raw, (const uint32_t *)seq, (const uint32_t *)ctx, (const uint32_t *)sel, sc, heads, qks, (uint16_t *)out, (const uint32_t *)rp, (const uint32_t *)fp, (const uint32_t *)so, ps, pb, sb); }
static inline SparkGpuError AttnSharedSkl2_sh_attn_latent_shard_split_256(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, uint32_t deg, uint32_t rk, uint32_t grain, const void *sel, uint32_t sc, const void *rp, const void *sp, const void *so)
{ (void)gx; (void)gy; (void)gz; (void)sh; (void)dep; (void)s; (void)deg; (void)rk; (void)grain; (void)sel; (void)sc; (void)rp; (void)sp; (void)so; return SPARK_GPU_SUCCESS; }
#define HOST_LATENT_PARTIAL_WRAP(NAME, ID) \
static inline SparkGpuError NAME(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *c, const void *q, uint64_t qrs, uint32_t hpr, const void *seq, const void *ctx, const void *rp, const void *sel, uint32_t sc, uint32_t dl, float qks, const void *part, uint64_t prs, uint32_t rh, uint32_t rc, const void *sp, const void *so, const void *fp, const void *slo, uint32_t ps, uint32_t pb, uint32_t sb) \
{ (void)dep; HostKvAnyViewRaw raw; memcpy(&raw, c, sizeof(raw)); return AttnSharedSkl2Launch((ID), dim3(gx, gy, gz), 256u, (uint32_t)sh, s, raw, (const uint16_t *)q, qrs, hpr, (const uint32_t *)seq, (const uint32_t *)ctx, (const uint32_t *)rp, (const uint32_t *)sel, sc, dl, qks, (float *)part, prs, rh, rc, (const uint32_t *)sp, (const uint32_t *)so, (const uint32_t *)fp, (const uint32_t *)slo, ps, pb, sb); }
HOST_LATENT_PARTIAL_WRAP(AttnSharedSkl2_sh_attn_latent_partial_512_64_h1, ATTNSHAREDSKL2_sh_attn_latent_partial_512_64_h1)
HOST_LATENT_PARTIAL_WRAP(AttnSharedSkl2_sh_attn_latent_partial_512_64_h2, ATTNSHAREDSKL2_sh_attn_latent_partial_512_64_h2)
HOST_LATENT_PARTIAL_WRAP(AttnSharedSkl2_sh_attn_latent_partial_512_0_h1, ATTNSHAREDSKL2_sh_attn_latent_partial_512_0_h1)
HOST_LATENT_PARTIAL_WRAP(AttnSharedSkl2_sh_attn_latent_partial_512_0_h2, ATTNSHAREDSKL2_sh_attn_latent_partial_512_0_h2)
#undef HOST_LATENT_PARTIAL_WRAP
static inline SparkGpuError AttnSharedSkl2_sh_attn_latent_fold_256(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *part, uint64_t ss, uint32_t srcs, uint32_t hpr, const void *run, uint32_t lat, uint32_t first)
{ (void)dep; return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_attn_latent_fold_256, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const float *)part, ss, srcs, hpr, (float *)run, lat, first); }
static inline SparkGpuError AttnSharedSkl2_sh_attn_latent_merge_256(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *part, uint64_t ss, uint32_t srcs, uint32_t hpr, const void *out, uint32_t lat, const void *sinks)
{ (void)dep; return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_attn_latent_merge_256, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (const float *)part, ss, srcs, hpr, (uint16_t *)out, lat, (const float *)sinks); }
#define HOST_DELTA_CHUNK_WRAP(NAME, ID) \
static inline SparkGpuError NAME(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *sp, uint32_t sb, const void *si, const void *srb, const void *src, const void *q, const void *k, const void *v, const void *fg, const void *wg, const void *out, uint32_t kh, uint32_t vhpk, uint32_t seqs, uint32_t commit, const void *sri) \
{ (void)dep; return AttnSharedSkl2Launch((ID), dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (uint8_t *)sp, sb, (const uint32_t *)si, (const uint32_t *)srb, (const uint32_t *)src, (const uint16_t *)q, (const uint16_t *)k, (const uint16_t *)v, (const float *)fg, (const float *)wg, (uint16_t *)out, kh, vhpk, seqs, commit, (const uint32_t *)sri); }
HOST_DELTA_CHUNK_WRAP(AttnSharedSkl2_sh_delta_rule_chunk_16, ATTNSHAREDSKL2_sh_delta_rule_chunk_16)
HOST_DELTA_CHUNK_WRAP(AttnSharedSkl2_sh_delta_rule_chunk_32, ATTNSHAREDSKL2_sh_delta_rule_chunk_32)
HOST_DELTA_CHUNK_WRAP(AttnSharedSkl2_sh_delta_rule_chunk_64, ATTNSHAREDSKL2_sh_delta_rule_chunk_64)
HOST_DELTA_CHUNK_WRAP(AttnSharedSkl2_sh_delta_rule_chunk_128, ATTNSHAREDSKL2_sh_delta_rule_chunk_128)
#undef HOST_DELTA_CHUNK_WRAP
static inline SparkGpuError AttnSharedSkl2_sh_delta_rule_column_128(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *sp, uint32_t sb, const void *si, const void *srb, const void *src, const void *q, const void *k, const void *v, const void *fg, const void *wg, const void *out, uint32_t kh, uint32_t vhpk, uint32_t seqs, uint32_t commit, const void *sri, const void *sl, const void *ss, const void *snaps)
{ (void)dep; return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_delta_rule_column_128, dim3(gx, gy, gz), 128u, (uint32_t)sh, s, (uint8_t *)sp, sb, (const uint32_t *)si, (const uint32_t *)srb, (const uint32_t *)src, (const uint16_t *)q, (const uint16_t *)k, (const uint16_t *)v, (const float *)fg, (const float *)wg, (uint16_t *)out, kh, vhpk, seqs, commit, (const uint32_t *)sri, (const uint32_t *)sl, (const uint32_t *)ss, (float *)snaps); }
static inline SparkGpuError AttnSharedSkl2_delta_rule_decode1_256_128_128_4_pdl(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *sp, uint32_t sb, const void *si, const void *srb, const void *q, const void *k, const void *v, const void *fg, const void *wg, const void *out, uint32_t kh, uint32_t vhpk, uint32_t seqs, uint32_t commit, const void *sri)
{ (void)dep; return AttnSharedSkl2Launch(ATTNSHAREDSKL2_delta_rule_decode1_256_128_128_4_pdl, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (uint8_t *)sp, sb, (const uint32_t *)si, (const uint32_t *)srb, (const uint16_t *)q, (const uint16_t *)k, (const uint16_t *)v, (const float *)fg, (const float *)wg, (uint16_t *)out, kh, vhpk, seqs, commit, (const uint32_t *)sri); }
static inline SparkGpuError AttnSharedSkl2_sh_causal_conv_serial_4_swish_f32(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *w, const void *si, const void *srb, const void *src, const void *in, const void *wt, const void *out, uint32_t ch, uint32_t seqs, uint32_t commit, const void *sri, const void *pr)
{ (void)dep; return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_causal_conv_serial_4_swish_f32, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (uint16_t *)w, (const uint32_t *)si, (const uint32_t *)srb, (const uint32_t *)src, (const uint16_t *)in, (const float *)wt, (uint16_t *)out, ch, seqs, commit, (const uint32_t *)sri, (const uint32_t *)pr); }
static inline SparkGpuError AttnSharedSkl2_sh_causal_conv_serial_4_d3_swish_bf16(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *w, const void *si, const void *srb, const void *src, const void *in, const void *wt, const void *out, uint32_t ch, uint32_t seqs, uint32_t commit, const void *sri, const void *pr)
{ (void)dep; return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_causal_conv_serial_4_d3_swish_bf16, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (uint16_t *)w, (const uint32_t *)si, (const uint32_t *)srb, (const uint32_t *)src, (const uint16_t *)in, (const uint16_t *)wt, (uint16_t *)out, ch, seqs, commit, (const uint32_t *)sri, (const uint32_t *)pr); }
static inline SparkGpuError AttnSharedSkl2_causal_conv_serial_256_4_swish_bf16_pdl(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *w, const void *si, const void *srb, const void *src, const void *in, const void *wt, const void *out, uint32_t ch, uint32_t seqs, uint32_t commit, const void *sri, const void *pr)
{ (void)dep; return AttnSharedSkl2Launch(ATTNSHAREDSKL2_causal_conv_serial_256_4_swish_bf16_pdl, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (uint16_t *)w, (const uint32_t *)si, (const uint32_t *)srb, (const uint32_t *)src, (const uint16_t *)in, (const uint16_t *)wt, (uint16_t *)out, ch, seqs, commit, (const uint32_t *)sri, (const uint32_t *)pr); }
static inline SparkGpuError AttnSharedSkl2_sh_causal_conv_tiled_4_swish_f32(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *w, const void *si, const void *srb, const void *src, const void *in, const void *wt, const void *out, uint32_t ch, uint32_t seqs, uint32_t commit, const void *sri)
{ (void)dep; return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_causal_conv_tiled_4_swish_f32, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (uint16_t *)w, (const uint32_t *)si, (const uint32_t *)srb, (const uint32_t *)src, (const uint16_t *)in, (const float *)wt, (uint16_t *)out, ch, seqs, commit, (const uint32_t *)sri); }
static inline SparkGpuError AttnSharedSkl2_sh_causal_conv_tiled_4_d3_swish_bf16(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *w, const void *si, const void *srb, const void *src, const void *in, const void *wt, const void *out, uint32_t ch, uint32_t seqs, uint32_t commit, const void *sri)
{ (void)dep; return AttnSharedSkl2Launch(ATTNSHAREDSKL2_sh_causal_conv_tiled_4_d3_swish_bf16, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (uint16_t *)w, (const uint32_t *)si, (const uint32_t *)srb, (const uint32_t *)src, (const uint16_t *)in, (const uint16_t *)wt, (uint16_t *)out, ch, seqs, commit, (const uint32_t *)sri); }
static inline SparkGpuError AttnSharedSkl2_causal_conv_tiled_4_swish_bf16_pdl(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *w, const void *si, const void *srb, const void *src, const void *in, const void *wt, const void *out, uint32_t ch, uint32_t seqs, uint32_t commit, const void *sri)
{ (void)dep; return AttnSharedSkl2Launch(ATTNSHAREDSKL2_causal_conv_tiled_4_swish_bf16_pdl, dim3(gx, gy, gz), 256u, (uint32_t)sh, s, (uint16_t *)w, (const uint32_t *)si, (const uint32_t *)srb, (const uint32_t *)src, (const uint16_t *)in, (const uint16_t *)wt, (uint16_t *)out, ch, seqs, commit, (const uint32_t *)sri); }
static inline SparkGpuError AttnSharedSkl2_sh_gqa_shard_merge_256(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *p, uint64_t ss, uint32_t srcs, uint32_t h, uint32_t vd, const void *out, const void *sinks)
{ (void)gx; (void)gy; (void)gz; (void)sh; (void)dep; (void)s; (void)p; (void)ss; (void)srcs; (void)h; (void)vd; (void)out; (void)sinks; return SPARK_GPU_SUCCESS; }
#define HOST_GQA_STUB(NAME) \
static inline SparkGpuError NAME(uint32_t gx, uint32_t gy, uint32_t gz, size_t sh, uint32_t dep, SparkGpuStream s, const void *c, const void *q, uint32_t h, uint32_t kh, const void *seq, const void *ctx, const void *rp, float qks, const void *send, uint64_t ds, uint32_t r, const void *bm, uint32_t mw, uint32_t bt, uint32_t w, const void *fp, const void *so, uint32_t ps, uint32_t pb, uint32_t sb) \
{ (void)gx; (void)gy; (void)gz; (void)sh; (void)dep; (void)s; (void)c; (void)q; (void)h; (void)kh; (void)seq; (void)ctx; (void)rp; (void)qks; (void)send; (void)ds; (void)r; (void)bm; (void)mw; (void)bt; (void)w; (void)fp; (void)so; (void)ps; (void)pb; (void)sb; return SPARK_GPU_SUCCESS; }
HOST_GQA_STUB(AttnSharedSkl2_sh_gqa_shard_tiled_128_128_d)
HOST_GQA_STUB(AttnSharedSkl2_sh_gqa_shard_tiled_128_128_p)
HOST_GQA_STUB(AttnSharedSkl2_sh_gqa_shard_tiled_192_128_d)
HOST_GQA_STUB(AttnSharedSkl2_sh_gqa_shard_tiled_192_128_p)
HOST_GQA_STUB(AttnSharedSkl2_sh_gqa_shard_tiled_256_256_d)
HOST_GQA_STUB(AttnSharedSkl2_sh_gqa_shard_tiled_256_256_p)
HOST_GQA_STUB(AttnSharedSkl2_sh_gqa_shard_tiled_512_512_d)
HOST_GQA_STUB(AttnSharedSkl2_sh_gqa_shard_tiled_512_512_p)
#undef HOST_GQA_STUB
