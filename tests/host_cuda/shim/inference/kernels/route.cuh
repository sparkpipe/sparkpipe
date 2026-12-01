#pragma once
#include_next "inference/kernels/route.cuh"
#include <vector>

template<uint32_t THREADS, uint32_t EXPERTS>
static inline int32_t LmRouteBuild(
	const uint32_t *route_expert,
	uint32_t rows,
	uint32_t packed_rows,
	uint32_t top_k,
	uint32_t *group_row_offset,
	uint32_t *route_packed_row,
	uint32_t *route_source_token,
	uint32_t output_dimension_up,
	uint32_t output_dimension_down,
	uint32_t tile_n_up,
	uint32_t tile_n_down,
	uint32_t *tile_prefix_up,
	uint32_t *tile_prefix_down,
	SparkGpuStream stream)
{
	(void)THREADS; (void)stream;
	if ( route_expert == 0 || rows == 0u || top_k == 0u || rows > UINT32_MAX / top_k ||
		group_row_offset == 0 || route_packed_row == 0 || route_source_token == 0 ||
		output_dimension_up == 0u || output_dimension_down == 0u || tile_n_up == 0u || tile_n_down == 0u ||
		tile_prefix_up == 0 || tile_prefix_down == 0 || packed_rows != rows * top_k )
		return(LM_LAUNCH_ERR_SHAPE);
	std::vector<uint32_t> counts(EXPERTS, 0u), cursor(EXPERTS, 0u);
	for (uint32_t i = 0u; i < packed_rows; ++i)
		if ( route_expert[i] < EXPERTS ) counts[route_expert[i]]++;
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, top_k, EXPERTS);
	const uint32_t nt_up = (output_dimension_up + tile_n_up - 1u) / tile_n_up;
	const uint32_t nt_dn = (output_dimension_down + tile_n_down - 1u) / tile_n_down;
	uint32_t off = 0u, pu = 0u, pd = 0u;
	group_row_offset[0] = 0u; tile_prefix_up[0] = 0u; tile_prefix_down[0] = 0u;
	for (uint32_t e = 0u; e < EXPERTS; ++e)
	{
		cursor[e] = off;
		off += counts[e];
		const uint32_t mt = counts[e] == 0u ? 0u : (counts[e] + tile_m - 1u) / tile_m;
		pu += mt * nt_up; pd += mt * nt_dn;
		group_row_offset[e + 1u] = off;
		tile_prefix_up[e + 1u] = pu;
		tile_prefix_down[e + 1u] = pd;
	}
	for (uint32_t i = 0u; i < packed_rows; ++i)
	{
		const uint32_t e = route_expert[i];
		const uint32_t dst = e < EXPERTS ? cursor[e]++ : 0u;
		route_packed_row[i] = dst;
		if ( dst < packed_rows ) route_source_token[dst] = i / top_k;
	}
	return(LM_LAUNCH_OK);
}

template<uint32_t THREADS, uint32_t EXPERTS>
static inline int32_t LmRouteBuild(
	const uint32_t *route_expert, uint32_t rows, uint32_t packed_rows, uint32_t top_k,
	uint32_t *group_row_offset, uint32_t *route_packed_row, uint32_t *route_source_token,
	uint32_t output_dimension_up, uint32_t output_dimension_down, uint32_t tile_n,
	uint32_t *tile_prefix_up, uint32_t *tile_prefix_down, SparkGpuStream stream)
{
	return(LmRouteBuild<THREADS, EXPERTS>(route_expert, rows, packed_rows, top_k,
		group_row_offset, route_packed_row, route_source_token,
		output_dimension_up, output_dimension_down, tile_n, tile_n,
		tile_prefix_up, tile_prefix_down, stream));
}

static inline SparkGpuError LmDenseRowOffsetsLaunch(uint32_t *offsets, uint32_t rows, SparkGpuStream stream)
{
	(void)stream;
	offsets[0] = 0u; offsets[1] = rows;
	return(SPARK_GPU_SUCCESS);
}

static inline int32_t LmRouteBuildC(
	uint32_t experts, const uint32_t *route_expert, uint32_t rows, uint32_t packed_rows, uint32_t top_k,
	uint32_t *group_row_offset, uint32_t *route_packed_row, uint32_t *route_source_token,
	uint32_t output_dimension_up, uint32_t output_dimension_down, uint32_t tile_n_up, uint32_t tile_n_down,
	uint32_t *tile_prefix_up, uint32_t *tile_prefix_down, SparkGpuStream stream)
{
	(void)stream;
	if ( route_expert == 0 || rows == 0u || top_k == 0u || rows > UINT32_MAX / top_k ||
		group_row_offset == 0 || route_packed_row == 0 || route_source_token == 0 ||
		output_dimension_up == 0u || output_dimension_down == 0u || tile_n_up == 0u || tile_n_down == 0u ||
		tile_prefix_up == 0 || tile_prefix_down == 0 || packed_rows != rows * top_k )
		return LM_LAUNCH_ERR_SHAPE;
	std::vector<uint32_t> counts(experts, 0u), cursor(experts, 0u);
	for (uint32_t i = 0u; i < packed_rows; ++i)
		if ( route_expert[i] < experts ) counts[route_expert[i]]++;
	const uint32_t tile_m = LmLaunchGroupedTileM(rows, top_k, experts);
	const uint32_t nt_up = (output_dimension_up + tile_n_up - 1u) / tile_n_up;
	const uint32_t nt_dn = (output_dimension_down + tile_n_down - 1u) / tile_n_down;
	uint32_t off = 0u, pu = 0u, pd = 0u;
	group_row_offset[0] = 0u; tile_prefix_up[0] = 0u; tile_prefix_down[0] = 0u;
	for (uint32_t e = 0u; e < experts; ++e)
	{
		cursor[e] = off;
		off += counts[e];
		const uint32_t mt = counts[e] == 0u ? 0u : (counts[e] + tile_m - 1u) / tile_m;
		pu += mt * nt_up; pd += mt * nt_dn;
		group_row_offset[e + 1u] = off;
		tile_prefix_up[e + 1u] = pu;
		tile_prefix_down[e + 1u] = pd;
	}
	for (uint32_t i = 0u; i < packed_rows; ++i)
	{
		const uint32_t e = route_expert[i];
		const uint32_t dst = e < experts ? cursor[e]++ : 0u;
		route_packed_row[i] = dst;
		if ( dst < packed_rows ) route_source_token[dst] = i / top_k;
	}
	return LM_LAUNCH_OK;
}
