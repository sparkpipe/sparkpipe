#include "runtime/device/nvrm/nvrm_occupancy.h"

static uint64_t OccupancyRound(uint64_t value, uint32_t unit)
{
	return(unit != 0u ? ((value + unit - 1u) / unit) * unit : value);
}

static uint32_t OccupancyLeast(uint32_t first, uint32_t second)
{
	return(first < second ? first : second);
}

uint32_t SparkNvrmOccupancy(const SparkNvrmOccupancyLimits *limits, uint32_t threads,
	uint32_t registers_per_thread, uint32_t shared_bytes)
{
	const uint64_t warps = ((uint64_t)threads + SPARK_NVRM_WARP_THREADS - 1u) / SPARK_NVRM_WARP_THREADS;
	uint32_t blocks;
	if ( limits == 0 || threads == 0u || warps == 0u || warps > limits->warps_per_sm ) return(0u);
	blocks = OccupancyLeast(limits->blocks_per_sm,limits->warps_per_sm / (uint32_t)warps);
	if ( registers_per_thread != 0u ) {
		const uint64_t regs = (uint64_t)registers_per_thread * SPARK_NVRM_WARP_THREADS;
		const uint64_t per_warp = OccupancyRound(regs,limits->register_unit);
		if ( per_warp == 0u || per_warp > limits->registers_per_sm ) return(0u);
		blocks = OccupancyLeast(blocks,limits->registers_per_sm / (uint32_t)per_warp / (uint32_t)warps);
	}
	if ( shared_bytes != 0u ) {
		const uint64_t per_block = OccupancyRound(shared_bytes,limits->shared_unit);
		const uint32_t shared_blocks = (per_block != 0u && per_block <= limits->shared_per_sm)
			? limits->shared_per_sm / (uint32_t)per_block : 0u;
		blocks = OccupancyLeast(blocks,shared_blocks);
	}
	return(blocks);
}
