#ifndef SPARKPIPE_INFERENCE_RUNNER_PASS_PREFILL_INIT_H
#define SPARKPIPE_INFERENCE_RUNNER_PASS_PREFILL_INIT_H
#include <inttypes.h>

#include "inference/runner/pass_prefill_io.h"

static inline int32_t LmPassOnHugePages(
	const LmPass *p, const void *reg, uint64_t bytes, const char *name)
{
	const uint64_t held = SparkHugePageBytes(reg, bytes);
	fprintf(stderr, "%s: the %" PRIu64 "-byte streamed %s holds %" PRIu64 " bytes of huge pages\n",
		p->tag, (uint64_t)bytes, name, (uint64_t)held);
	if ( held * 2u >= bytes )
		return(1);
	fprintf(stderr,
		"%s: the streamed %s got only %" PRIu64 " of %" PRIu64 " bytes on huge pages, and streaming on 4 KB pages "
		"is slower through the IOMMU; free memory on this node is too fragmented\n",
		p->tag, name, (uint64_t)held, (uint64_t)bytes);
	return(0);
}

static inline void LmPassDestroyEvents(SparkGpuEvent *ev, uint32_t n)
{
	uint32_t i;
	for ( i = 0u; i < n; i++ )
	{
		if ( ev[i] != 0 )
			(void)SparkGpuEventDestroy(ev[i]);
	}
}

static inline void lm_pass_free_regions_destroy(LmPass *p)
{
	if ( p->region != 0 )
	{
		(void)SparkGpuHostUnregister(p->region);
		free(p->region);
		p->region = 0;
	}
	if ( p->rows_region != 0 )
	{
		(void)SparkGpuHostUnregister(p->rows_region);
		free(p->rows_region);
		p->rows_region = 0;
	}
	free(p->bounce);
	free(p->stage_bounce);
	free(p->tensors);
	p->bounce = 0;
	p->stage_bounce = 0;
	p->tensors = 0;
}

static inline void LmPassCloseFds(LmPass *p)
{
	if ( p->partner_fd >= 0 )
		close(p->partner_fd);
	if ( p->own_fd >= 0 )
		close(p->own_fd);
	if ( p->partner_direct_fd >= 0 )
		close(p->partner_direct_fd);
	if ( p->own_direct_fd >= 0 )
		close(p->own_direct_fd);
	p->partner_fd = -1;
	p->own_fd = -1;
	p->partner_direct_fd = -1;
	p->own_direct_fd = -1;
}

static inline void LmPassDestroy(LmPass *p)
{
	uint32_t i;
	if ( p == 0 )
		return;
	if ( p->stream != 0 )
		SparkWeightStreamClose(p->stream);
	if ( p->rows_stream != 0 )
		SparkWeightStreamClose(p->rows_stream);
	lm_pass_free_regions_destroy(p);
	LmPassCloseFds(p);
	LmPassDestroyEvents(p->slot_done, SPARK_PACK_WINDOW_MAX_EXPERT_SLOTS);
	LmPassDestroyEvents(p->dense_done, SPARK_PACK_WINDOW_MAX_DENSE_BUFFERS);
	LmPassDestroyEvents(&p->marks[0][0], LM_PASS_MAX_LAYERS * 3u);
	LmPassDestroyEvents(&p->own_marks[0][0], LM_PASS_MAX_LAYERS * 2u);
	if ( p->copy_stream != 0 )
		(void)SparkGpuStreamDestroy(p->copy_stream);
	if ( p->synchronization != 0u )
	{
		(void)pthread_cond_destroy(&p->changed);
		(void)pthread_mutex_destroy(&p->lock);
	}
	if ( p->gather_stream != 0 )
		(void)SparkGpuStreamDestroy(p->gather_stream);
	SparkGpuFreeHost(p->host_staging);
	SparkGpuFreeHost(p->health);
	SparkGpuFreeHost(p->round.sums_host);
	for ( i = 0u; i < p->allocation_count; i++ )
		SparkGpuFree(p->allocations[i]);
	p->allocation_count = 0u;
}

static inline SparkStatus LmPassHostBuffers(LmPass *p, uint64_t pass)
{
	const size_t sum_b = (size_t)(2u * LM_PASS_RANKS + LM_PASS_RANKS * LM_PASS_RANKS) * sizeof(uint64_t);
	const size_t stg_b = (size_t)(pass + 64u) * sizeof(uint32_t);
	const size_t hlt_b = (size_t)(p->layers + 1u) * 2u * sizeof(uint32_t);
	if ( SparkGpuMallocHost((void **)&p->round.sums_host, sum_b) != SPARK_GPU_SUCCESS )
		p->round.sums_host = 0;
	if ( SparkGpuMallocHost((void **)&p->host_staging, stg_b) != SPARK_GPU_SUCCESS )
		p->host_staging = 0;
	if ( SparkGpuHostAlloc(
			(void **)&p->health, hlt_b, SPARK_GPU_HOST_ALLOC_MAPPED) != SPARK_GPU_SUCCESS )
		p->health = 0;
	if ( p->round.sums_host == 0 || p->host_staging == 0 || p->health == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return(SPARK_STATUS_OK);
}

static inline SparkStatus LmPassBuffers(LmPass *p)
{
	const uint64_t pass = (uint64_t)LM_PASS_RANKS * p->node_rows;
	uint32_t s;
	p->tokens = LM_PASS_ALLOC(p, uint32_t, p->node_rows);
	p->positions = LM_PASS_ALLOC(p, uint32_t, p->node_rows);
	p->pass_positions = LM_PASS_ALLOC(p, uint32_t, pass);
	p->gather_device = LM_PASS_ALLOC(p, uint8_t, (uint64_t)(LM_PASS_RANKS + 1u) * LM_PASS_GATHER_BYTES);
	for ( s = 0u; s < LM_PASS_ROUND_RING; s++ )
	{
		p->round.send_stage[s] = LM_PASS_ALLOC(p, uint8_t, (uint64_t)LM_PASS_RANKS * LM_PASS_ROUND_BLOCK_BYTES);
		p->round.receive_stage[s] = LM_PASS_ALLOC(
			p, uint8_t, (uint64_t)LM_PASS_RANKS * LM_PASS_ROUND_BLOCK_BYTES);
		if ( p->round.send_stage[s] == 0 || p->round.receive_stage[s] == 0 )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	p->round.rank = p->rank;
	p->round.tag = p->tag;
	p->round.sums = LM_PASS_ALLOC(p, uint64_t, 2u * LM_PASS_RANKS + LM_PASS_RANKS * LM_PASS_RANKS);
	p->balance_device = LM_PASS_ALLOC(p, float, 4u + 4u * LM_PASS_RANKS);
	p->pass_rows_max = pass;
	if ( p->tokens == 0 || p->positions == 0 || p->pass_positions == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( p->gather_device == 0 || p->round.sums == 0 || p->balance_device == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return(LmPassHostBuffers(p, pass));
}

static inline int32_t LmPassLayoutValid(
	const SparkStageRunnerStreamedPrefillConfig *cfg, const LmPassModelLayout *ly)
{
	if ( ly->layers == 0u || ly->layers > LM_PASS_MAX_LAYERS || ly->row_align == 0u )
		return(0);
	if ( cfg->node_rows == 0u || (cfg->node_rows % ly->row_align) != 0u || ly->hidden == 0u )
		return(0);
	if ( ly->row_elements == 0u || ly->round_rows == 0u || ly->vocab_bytes == 0u )
		return(0);
	return((ly->vocab_rows != 0u && ly->tensors != 0 && ly->tensor_first != 0) ? 1 : 0);
}

static inline SparkStatus lm_pass_alloc_tensors_init(
	LmPass *p, const LmPassModelLayout *ly, uint64_t *dcap, uint64_t *ecap)
{
	const uint32_t tc = ly->tensor_first[ly->layers];
	uint32_t l;
	p->tensors = (LmPassTensor *)calloc((size_t)tc + 1u, sizeof(LmPassTensor));
	if ( p->tensors == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memcpy(p->tensors, ly->tensors, (size_t)tc * sizeof(LmPassTensor));
	memcpy(p->tensor_first, ly->tensor_first, (size_t)(ly->layers + 1u) * sizeof(uint32_t));
	*dcap = ly->vocab_bytes;
	*ecap = 0u;
	for ( l = 0u; l < p->layers; l++ )
	{
		uint64_t db;
		p->experts_per_layer[l] = ly->experts_per_layer[l];
		p->balances[l] = ly->balances[l];
		if ( LmPassLayerRanges(
				p->tensors + p->tensor_first[l], p->tensor_first[l + 1u] - p->tensor_first[l], &p->ranges[l]) != 0 )
		{
			fprintf(stderr, "%s: streamed prefill cannot place layer %u of the pack in window ranges\n", p->tag, l);
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
		if ( p->experts_per_layer[l] != 0u && (p->ranges[l].experts.bytes == 0u || (p->ranges[l].experts.bytes % 2u) != 0u) )
		{
			fprintf(stderr, "%s: streamed prefill cannot place layer %u of the pack in window ranges\n", p->tag, l);
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
		db = SparkPackWindowDenseBytes(&p->ranges[l]);
		*dcap = db > *dcap ? db : *dcap;
		if ( p->experts_per_layer[l] != 0u )
		{
			*ecap = p->ranges[l].experts.bytes > *ecap ? p->ranges[l].experts.bytes : *ecap;
			p->streams_experts = 1u;
		}
	}
	return(SPARK_STATUS_OK);
}

static inline uint8_t *lm_pass_register_huge_init(
	const LmPass *p, uint64_t bytes, const char *label)
{
	uint8_t *mem = (uint8_t *)aligned_alloc(2ull << 20, (size_t)bytes);
	if ( mem != 0 )
		#ifdef MADV_HUGEPAGE
		(void)madvise(mem, (size_t)bytes, MADV_HUGEPAGE);
#endif
	if ( mem == 0 ||
		SparkGpuHostRegister(mem, (size_t)bytes, SPARK_GPU_HOST_REGISTER_DEFAULT) != SPARK_GPU_SUCCESS )
	{
		fprintf(stderr, "%s: the %" PRIu64 "-byte streamed %s could not be allocated and registered\n",
			p->tag, (uint64_t)bytes, label);
		free(mem);
		return(0);
	}
	return(mem);
}

static inline SparkStatus lm_pass_alloc_regions_init(
	LmPass *p, const LmPassModelLayout *ly, uint64_t dcap, uint64_t ecap)
{
	const uint32_t exp_slots = p->streams_experts != 0u ? p->config.expert_slots : 0u;
	if ( ly->rows_block_bytes != 0u )
	{
		p->rows_block_bytes = (ly->rows_block_bytes + (2ull << 20) - 1u) & ~((2ull << 20) - 1u);
		p->rows_region_bytes = 2u * (uint64_t)LM_PASS_RANKS * p->rows_block_bytes;
		p->rows_region = lm_pass_register_huge_init(p, p->rows_region_bytes, "row exchange region");
		if ( p->rows_region == 0 )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	p->region_bytes = SparkPackWindowRegionBytes(
		LM_PASS_RANKS, p->config.dense_buffers, dcap, exp_slots, ecap);
	p->region_bytes = (p->region_bytes + (2ull << 20) - 1u) & ~((2ull << 20) - 1u);
	p->region = lm_pass_register_huge_init(p, p->region_bytes, "weight window");
	if ( p->region == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( LmPassOnHugePages(p, p->region, p->region_bytes, "weight window") == 0 ||
		(p->rows_region != 0 && LmPassOnHugePages(p, p->rows_region, p->rows_region_bytes, "row exchange region") == 0) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	p->window.config.dense_capacity = dcap;
	p->window.config.expert_capacity = ecap;
	return(SPARK_STATUS_OK);
}

static inline SparkStatus lm_pass_open_fds_init(
	LmPass *p, const SparkStageRunnerStreamedPrefillConfig *cfg, const LmPassModelLayout *ly)
{
	const size_t bnc_b = (size_t)(LM_PASS_DIRECT_CHUNK + LM_PASS_DIRECT_ALIGN);
	p->partner_fd = cfg->partner_pack_path != 0 ? open(cfg->partner_pack_path, O_RDONLY | O_CLOEXEC) : -1;
	p->own_fd = ly->own_pack_path != 0 ? open(ly->own_pack_path, O_RDONLY | O_CLOEXEC) : -1;
	p->partner_direct_fd = cfg->partner_pack_path != 0
		? open(cfg->partner_pack_path, O_RDONLY | O_CLOEXEC | O_DIRECT) : -1;
	p->own_direct_fd = ly->own_pack_path != 0 ? open(ly->own_pack_path, O_RDONLY | O_CLOEXEC | O_DIRECT) : -1;
	if ( p->own_direct_fd >= 0 && (p->partner_direct_fd >= 0 || p->streams_experts == 0u) )
		p->bounce = (uint8_t *)aligned_alloc(LM_PASS_DIRECT_ALIGN, bnc_b);
	if ( p->bounce != 0 )
		p->stage_bounce = (uint8_t *)aligned_alloc(LM_PASS_DIRECT_ALIGN, bnc_b);
	if ( (p->partner_fd < 0 && p->streams_experts != 0u) || p->own_fd < 0 )
		return(SPARK_STATUS_IO_ERROR);
	return(LmPassBuffers(p));
}

static inline SparkStatus LmPassCreateEventArray(SparkGpuEvent *ev, uint32_t n, uint32_t untimed)
{
	uint32_t i;
	for ( i = 0u; i < n; i++ )
	{
		SparkGpuError err = untimed != 0u
			? SparkGpuEventCreateWithFlags(&ev[i], SPARK_GPU_EVENT_DISABLE_TIMING)
			: SparkGpuEventCreate(&ev[i]);
		if ( err != SPARK_GPU_SUCCESS )
			return(SPARK_STATUS_IO_ERROR);
	}
	return(SPARK_STATUS_OK);
}

static inline SparkStatus LmPassCreateGpuSync(LmPass *p)
{
	SparkStatus st;
	if ( SparkGpuStreamCreateWithFlags(&p->gather_stream, SPARK_GPU_STREAM_NON_BLOCKING) != SPARK_GPU_SUCCESS ||
		SparkGpuStreamCreateWithFlags(&p->copy_stream, SPARK_GPU_STREAM_NON_BLOCKING) != SPARK_GPU_SUCCESS )
		return(SPARK_STATUS_IO_ERROR);
	st = LmPassCreateEventArray(p->dense_done, p->config.dense_buffers, 1u);
	if ( st == SPARK_STATUS_OK )
		st = LmPassCreateEventArray(p->slot_done, p->config.expert_slots, 1u);
	if ( st == SPARK_STATUS_OK )
		st = LmPassCreateEventArray(&p->marks[0][0], p->layers * 3u, 0u);
	if ( st == SPARK_STATUS_OK )
		st = LmPassCreateEventArray(&p->own_marks[0][0], p->layers * 2u, 0u);
	if ( st != SPARK_STATUS_OK )
		return(st);
	if ( pthread_mutex_init(&p->lock, 0) != 0 )
		return(SPARK_STATUS_INTERNAL_ERROR);
	if ( pthread_cond_init(&p->changed, 0) != 0 )
	{
		(void)pthread_mutex_destroy(&p->lock);
		return(SPARK_STATUS_INTERNAL_ERROR);
	}
	p->synchronization = 1u;
	return(SPARK_STATUS_OK);
}

static inline void LmPassAssignMeta(
	LmPass *p, const SparkStageRunnerStreamedPrefillConfig *cfg, const LmPassModelLayout *ly)
{
	p->config = *cfg;
	p->lazy_pack = ly->lazy_pack;
	p->pack_file_bytes = ly->pack_file_bytes;
	p->device = ly->device;
	p->rank = ly->rank;
	p->layers = ly->layers;
	p->node_rows = cfg->node_rows;
	p->row_align = ly->row_align;
	p->hidden = ly->hidden;
	p->round.row_elements = ly->row_elements;
	p->round.max_rows = ly->round_rows;
	p->vocab_rows = ly->vocab_rows;
	p->vocab.dense_count = 1u;
	p->vocab.dense[0].offset = ly->vocab_offset;
	p->vocab.dense[0].bytes = ly->vocab_bytes;
	p->balance.ranks = LM_PASS_RANKS;
}

static inline SparkStatus LmPassCheckConfig(
	const SparkStageRunnerStreamedPrefillConfig *cfg, const LmPassModelLayout *ly)
{
	int32_t usable = 0;
	if ( LmPassLayoutValid(cfg, ly) == 0 )
	{
		fprintf(stderr,
			"%s: streamed prefill needs node rows in multiples of %u, at most %u layers and a vocab slice per rank\n",
			ly->tag, ly->row_align, LM_PASS_MAX_LAYERS);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( cfg->dense_buffers == 0u || cfg->dense_buffers > SPARK_PACK_WINDOW_MAX_DENSE_BUFFERS ||
		cfg->expert_slots > SPARK_PACK_WINDOW_MAX_EXPERT_SLOTS )
	{
		fprintf(stderr,
			"%s: streamed prefill takes 1..%u dense buffers and up to %u expert slots (got %u and %u)\n",
			ly->tag, SPARK_PACK_WINDOW_MAX_DENSE_BUFFERS, SPARK_PACK_WINDOW_MAX_EXPERT_SLOTS,
			cfg->dense_buffers, cfg->expert_slots);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( SparkGpuDeviceGetAttribute(
			&usable, SPARK_GPU_ATTRIBUTE_HOST_POINTER_FOR_REGISTERED_MEMORY, ly->device) != SPARK_GPU_SUCCESS || usable == 0 )
	{
		fprintf(stderr,
			"%s: streamed prefill needs a device that reads registered host memory at the host address\n",
			ly->tag);
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	return(SPARK_STATUS_OK);
}

static inline SparkStatus LmPassCreate(
	LmPass *p, const SparkStageRunnerStreamedPrefillConfig *cfg, const LmPassModelLayout *ly)
{
	uint64_t dcap = 0u, ecap = 0u;
	SparkStatus st;
	memset(p, 0, sizeof(*p));
	p->partner_fd = -1;
	p->own_fd = -1;
	p->partner_direct_fd = -1;
	p->own_direct_fd = -1;
	p->tag = ly->tag;
	st = LmPassCheckConfig(cfg, ly);
	if ( st != SPARK_STATUS_OK )
		return(st);
	LmPassAssignMeta(p, cfg, ly);
	st = lm_pass_alloc_tensors_init(p, ly, &dcap, &ecap);
	if ( st == SPARK_STATUS_OK && p->streams_experts != 0u && (cfg->partner_pack_path == 0 || cfg->expert_slots < 2u) )
	{
		fprintf(stderr,
			"%s: streamed prefill streams expert blocks, so it needs the partner's pack and at least 2 expert slots\n",
			p->tag);
		st = SPARK_STATUS_INVALID_ARGUMENT;
	}
	if ( st == SPARK_STATUS_OK )
		st = lm_pass_alloc_regions_init(p, ly, dcap, ecap);
	if ( st == SPARK_STATUS_OK )
		st = lm_pass_open_fds_init(p, cfg, ly);
	if ( st == SPARK_STATUS_OK )
		st = LmPassCreateGpuSync(p);
	if ( st != SPARK_STATUS_OK )
	{
		fprintf(stderr, "%s: streamed prefill resources failed status=%d (own pack %s, partner pack %s)\n",
			p->tag, st, ly->own_pack_path != 0 ? ly->own_pack_path : "(none)",
			cfg->partner_pack_path != 0 ? cfg->partner_pack_path : "(none)");
		LmPassDestroy(p);
	}
	return(st);
}

static inline SparkStatus LmPassResolvePool(LmPass *p)
{
	const void *pool = 0;
	uint32_t res = 0u;
	SparkStatus st = (p->lazy_pack != 0 && p->lazy_pack->map != 0)
		? SparkWeightdMapResident(p->lazy_pack->map, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS, &res)
		: SPARK_STATUS_INVALID_ARGUMENT;
	if ( st == SPARK_STATUS_OK && res != 0u )
		st = SparkWeightdMapPool(p->lazy_pack->map, &pool);
	if ( st != SPARK_STATUS_OK )
	{
		fprintf(stderr,
			"%s: streamed prefill cannot ask weightd whether the own shard is resident (status=%d)\n",
			p->tag, st);
		return(st);
	}
	p->pool = res != 0u ? (const uint8_t *)pool : 0;
	fprintf(stderr, "%s: streamed prefill reads the own shard's experts from %s\n",
		p->tag, p->pool != 0 ? "the resident pool" : "the own pack on local NVMe");
	return(SPARK_STATUS_OK);
}

static inline SparkStatus LmPassOpenStreams(LmPass *p)
{
	SparkWeightStreamConfig sc;
	SparkPackWindowConfig wc;
	SparkStatus st;
	memset(&sc, 0, sizeof(sc));
	sc.rank = p->rank;
	sc.ranks = LM_PASS_RANKS;
	sc.chunk_bytes = LM_PASS_STREAM_CHUNK;
	sc.depth = LM_PASS_STREAM_DEPTH;
	sc.fabric_gid_index = p->config.gid_index;
	sc.pair_gid_index = p->config.pair_gid_index;
	sc.traffic_class = p->config.traffic_class;
	sc.fabric_device = p->config.fabric_device;
	sc.pair_device = p->config.pair_device;
	sc.region = p->region;
	sc.region_bytes = p->region_bytes;
	sc.gather = LmPassGather;
	sc.gather_context = p;
	st = SparkWeightStreamOpen(&sc, &p->stream);
	if ( st != SPARK_STATUS_OK )
	{
		fprintf(stderr, "%s: the streamed weight stream did not open status=%d (fabric %s, pair %s)\n",
			p->tag, st, p->config.fabric_device, p->config.pair_device);
		p->stream = 0;
		return(st);
	}
	memset(&wc, 0, sizeof(wc));
	wc.stream = p->stream;
	wc.region = p->region;
	wc.region_bytes = p->region_bytes;
	wc.rank = p->rank;
	wc.ranks = LM_PASS_RANKS;
	wc.dense_buffers = p->config.dense_buffers;
	wc.expert_slots = p->streams_experts != 0u ? p->config.expert_slots : 0u;
	wc.dense_capacity = p->window.config.dense_capacity;
	wc.expert_capacity = p->window.config.expert_capacity;
	wc.read_own = LmPassReadOwn;
	wc.own_context = p;
	wc.read_partner = p->streams_experts != 0u ? LmPassReadPartner : 0;
	wc.partner_context = p;
	st = SparkPackWindowInitialize(&p->window, &wc);
	if ( st != SPARK_STATUS_OK || p->rows_region == 0 )
		return(st);
	sc.region = p->rows_region;
	sc.region_bytes = p->rows_region_bytes;
	st = SparkWeightStreamOpen(&sc, &p->rows_stream);
	if ( st != SPARK_STATUS_OK )
	{
		fprintf(stderr, "%s: the streamed row exchange did not open status=%d (fabric %s, pair %s)\n",
			p->tag, st, p->config.fabric_device, p->config.pair_device);
		p->rows_stream = 0;
	}
	return(st);
}

static inline SparkStatus LmPassOpen(LmPass *p, const SparkStageRunnerServices *sv)
{
	SparkStatus st;
	p->round.services = sv;
	p->round.status = SPARK_STATUS_OK;
	if ( p->opened != 0u )
		return(SPARK_STATUS_OK);
	st = LmPassResolvePool(p);
	if ( st == SPARK_STATUS_OK )
		st = LmPassOpenStreams(p);
	if ( st == SPARK_STATUS_OK )
		p->opened = 1u;
	return(st);
}

#endif
