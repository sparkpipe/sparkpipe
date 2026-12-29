#pragma once

#include <fcntl.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "sparkpipe/spark_weightd_mesh_hybrid.h"
#ifdef SKL2_ALLREDUCE_POLICY_HEADER
#include SKL2_ALLREDUCE_POLICY_HEADER
#else
#include "build/skl2_allreduce_policy.h"
#endif
#include "inference/runner/allreduce_skl2.h"

#define SPARK_TP_MESH_FAST_STREAM_REDUCE_MAX_ELEMENTS SKL2_ALLREDUCE_STREAM_REDUCE_MAX_ELEMENTS
#define SPARK_TP_MESH_FAST_RSAG_STREAM_SPAN_MAX SKL2_ALLREDUCE_RSAG_STREAM_SPAN_MAX
#define SPARK_TP_MESH_FAST_RSAG_FUSED_MAX_ELEMENTS SKL2_ALLREDUCE_RSAG_FUSED_MAX_ELEMENTS
#define SPARK_TP_MESH_FAST_GATHER_FUSED_MAX_LOCAL SKL2_ALLREDUCE_GATHER_FUSED_MAX_LOCAL
#define SPARK_TP_MESH_FAST_A2A_FUSED_MAX_ELEMENTS SKL2_ALLREDUCE_A2A_FUSED_MAX_ELEMENTS
#define SPARK_TP_MESH_FAST_MAX_U64_FUSED_MAX_ELEMENTS SKL2_ALLREDUCE_MAX_U64_FUSED_MAX_ELEMENTS
#define SPARK_TP_MESH_FAST_2D_MIN_ELEMENTS SKL2_ALLREDUCE_TWO_D_MIN_ELEMENTS
#define SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS 128u
#define SPARK_TP_MESH_FAST_FUSED_THREADS 512u
#define SPARK_TP_MESH_FAST_WIDE_GATHER_MIN_ELEMENTS SKL2_ALLREDUCE_WIDE_GATHER_MIN_ELEMENTS
#define SPARK_TP_MESH_FAST_WIDE_PUBLISH_BYTES SKL2_ALLREDUCE_WIDE_PUBLISH_BYTES
#define SPARK_TP_MESH_FAST_WIDE_STAGE_BYTES SKL2_ALLREDUCE_WIDE_STAGE_BYTES
#define SPARK_TP_MESH_FAST_2D_CAP_ELEMENTS \
	(16u * ((((SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES - 8u) / sizeof(uint16_t)) / 4u) & ~UINT64_C(15)))

#define SPARK_TP_MESH_WIRE_CODEC_BF16 0u
#define SPARK_TP_MESH_WIRE_CODEC_MXFP8_B32 1u
#define SPARK_TP_MESH_WIRE_CODEC_FP8_B32 2u
#define SPARK_TP_MESH_WIRE_CODEC_FP8_B16 3u
#define SPARK_TP_MESH_WIRE_CODEC_MXFP8_B32_AG 4u
#define SPARK_TP_MESH_WIRE_CODEC_FP8_B32_AG 5u
#define SPARK_TP_MESH_WIRE_CODEC_FP8_B16_AG 6u
#define SPARK_TP_MESH_WIRE_MIN_ELEMENTS 512u

static uint32_t SparkTpMeshWireCodecState = UINT32_MAX;
static __thread uint32_t SparkTpMeshWireCodecAllowedTls = 0u;
static __thread uint32_t SparkTpMeshTwoDAllowedTls = 1u;

static inline uint32_t TpFastParseCodec(const char *v)
{
	static const char *const kA[7] = {
		"bf16", "mxfp8", "fp8_b32", "fp8_b16", "mxfp8_ag", "fp8_b32_ag", "fp8_b16_ag"
	};
	static const char *const kB[7] = {
		"0", "mxfp8_b32", "mxfp8_bf16", "fp8_f16", "mxfp8_b32_ag", "mxfp8_bf16_ag", "fp8_f16_ag"
	};
	if (!v || !v[0])
		return SPARK_TP_MESH_WIRE_CODEC_FP8_B16;
	for (uint32_t i = 0u; i < 7u; ++i)
		if (!strcmp(v, kA[i]) || !strcmp(v, kB[i]))
			return i;
	return SPARK_TP_MESH_WIRE_CODEC_BF16;
}

static inline uint32_t TpFastWireCodec(void)
{
	uint32_t c = __atomic_load_n(&SparkTpMeshWireCodecState, __ATOMIC_ACQUIRE);
	if (c == UINT32_MAX) {
		c = TpFastParseCodec(getenv("SPARK_MESH_WIRE_CODEC"));
		__atomic_store_n(&SparkTpMeshWireCodecState, c, __ATOMIC_RELEASE);
	}
	return c;
}

static inline void TpFastSetCodec(uint32_t c)
{
	uint32_t v = c <= SPARK_TP_MESH_WIRE_CODEC_FP8_B16_AG ? c : SPARK_TP_MESH_WIRE_CODEC_BF16;
	__atomic_store_n(&SparkTpMeshWireCodecState, v, __ATOMIC_RELEASE);
}

static inline uint32_t TpFastAllowCodec(uint32_t a)
{
	uint32_t p = SparkTpMeshWireCodecAllowedTls;
	SparkTpMeshWireCodecAllowedTls = a & 3u;
	return p;
}

static inline uint32_t TpFastCodecMask(void) { return SparkTpMeshWireCodecAllowedTls; }

static inline uint32_t TpFastAllowTwoD(uint32_t a)
{
	uint32_t p = SparkTpMeshTwoDAllowedTls;
	SparkTpMeshTwoDAllowedTls = a ? 1u : 0u;
	return p;
}

static inline uint32_t TpFastTwoDState(void) { return SparkTpMeshTwoDAllowedTls; }

typedef struct SparkTpMeshHybridRegion {
	void *host, *device;
} SparkTpMeshHybridRegion;

typedef struct SparkTpMeshHybridOverride {
	const void *gate_dev;
	SparkWeightdMeshHybridCtrl *ctrl_dev;
	uint8_t *shm_dev;
	uint32_t band;
} SparkTpMeshHybridOverride;

typedef struct SparkTpMeshHybridHostState {
	uint32_t disabled_init, disabled, host_page_tables, region_count, override_count, shm_registered;
	SparkTpMeshHybridRegion regions[4u];
	SparkTpMeshHybridOverride overrides[4u];
	uint64_t shm_generation, shm_failed_generation, shm_bytes;
	void *shm_host;
	uint8_t *shm_dev;
	char shm_path[SPARK_WEIGHTD_MESH_HYBRID_SHM_PATH_BYTES];
} SparkTpMeshHybridHostState;

static SparkTpMeshHybridHostState SparkTpMeshFastHybridHost;

typedef struct __attribute__((aligned(16))) SparkTpMeshHybridGpuCache {
	const SparkWeightdMeshHybridCtrl *ctrl;
	uint64_t last_hyb_seq;
	uint32_t gen, owner_band, owner_rank, degree, peer_count, all_peers_mask;
	uint32_t min_max_inline, dbrec_in_shm, rem_sq, rem_wr, pad[2u];
	uint32_t pi[SPARK_WEIGHTD_MESH_HYBRID_PEER_SLOTS], wrs[SPARK_WEIGHTD_MESH_HYBRID_PEER_SLOTS];
	SparkWeightdMeshHybridPeer peers[SPARK_WEIGHTD_MESH_HYBRID_PEER_SLOTS];
} SparkTpMeshHybridGpuCache;

typedef char SparkTpMeshFastLayoutCheck[
	(sizeof(SparkTpMeshHybridGpuCache) == 1216u && offsetof(SparkTpMeshHybridGpuCache, last_hyb_seq) == 8u &&
	 offsetof(SparkTpMeshHybridGpuCache, pi) == 64u && offsetof(SparkTpMeshHybridGpuCache, wrs) == 128u &&
	 offsetof(SparkTpMeshHybridGpuCache, peers) == 192u && SPARK_WEIGHTD_MESH_BANDS == 8u &&
	 SPARK_WEIGHTD_MESH_SLOTS_PER_BAND == 64u && SPARK_WEIGHTD_MESH_SLOT_BYTES == 1048640u &&
	 SPARK_WEIGHTD_MESH_DOORBELL_ALT_WORDS * sizeof(uint64_t) == 22016u &&
	 offsetof(SparkTpMeshRoundControl, round_seq_prior) == 312u &&
	 offsetof(SparkWeightdMeshWaitRequest, capabilities) == 88u &&
	 offsetof(SparkWeightdMeshHybridCtrl, cpu_issued_seq) == 1792u &&
	 offsetof(LmWeightPrefetchGroup, progress) == 104u) ? 1 : -1];

static inline void *TpFastDevCache(void)
{
	static const uint8_t k = 0u;
	return SparkGpuContextZeroBuffer(&k, sizeof(SparkTpMeshHybridGpuCache) * (size_t)SPARK_WEIGHTD_MESH_BANDS);
}

static inline SparkTpMeshArEpilogue TpFastEpZero(void)
{
	return (SparkTpMeshArEpilogue){ 0u, 0u, 0, 0, 0 };
}

static inline uint32_t TpFastHybOff(void)
{
	SparkTpMeshHybridHostState *st = &SparkTpMeshFastHybridHost;
	if (!__atomic_load_n(&st->disabled_init, __ATOMIC_ACQUIRE)) {
		const char *e = getenv("SPARK_MESH_HYBRID_DISABLE");
		__atomic_store_n(&st->disabled, (e && e[0] && strcmp(e, "0")) ? 1u : 0u, __ATOMIC_RELAXED);
		__atomic_store_n(&st->disabled_init, 1u, __ATOMIC_RELEASE);
	}
	return __atomic_load_n(&st->disabled, __ATOMIC_ACQUIRE);
}

static inline void TpFastRecRegion(void *host, void *dev_ptr)
{
	SparkTpMeshHybridHostState *st = &SparkTpMeshFastHybridHost;
	int32_t dev = 0, pg = 0, ht = 0;
	if (SparkGpuGetDevice(&dev) == SPARK_GPU_SUCCESS &&
			SparkGpuDeviceGetAttribute(&pg,
				SPARK_GPU_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS, dev) == SPARK_GPU_SUCCESS &&
			SparkGpuDeviceGetAttribute(&ht,
				SPARK_GPU_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,
				dev) == SPARK_GPU_SUCCESS) {
		if (pg == 1 && ht == 1)
			st->host_page_tables = 1u;
	}
	if (!host || !dev_ptr)
		return;
	for (uint32_t i = 0u; i < st->region_count; ++i)
		if (st->regions[i].device == dev_ptr) {
			st->regions[i].host = host;
			return;
		}
	uint32_t sl = st->region_count < 4u ? st->region_count++ : 3u;
	st->regions[sl] = (SparkTpMeshHybridRegion){ host, dev_ptr };
}

static inline void TpFastBindOvr(const void *g, SparkWeightdMeshHybridCtrl *c, uint8_t *s, uint32_t b)
{
	SparkTpMeshHybridHostState *st = &SparkTpMeshFastHybridHost;
	if (!g)
		return;
	for (uint32_t i = 0u; i < st->override_count; ++i)
		if (st->overrides[i].gate_dev == g) {
			st->overrides[i] = (SparkTpMeshHybridOverride){ g, c, s, b };
			return;
		}
	uint32_t sl = st->override_count < 4u ? st->override_count++ : 3u;
	st->overrides[sl] = (SparkTpMeshHybridOverride){ g, c, s, b };
}

static inline void TpFastClearOvr(const void *g)
{
	SparkTpMeshHybridHostState *st = &SparkTpMeshFastHybridHost;
	for (uint32_t i = 0u; i < st->override_count; ++i)
		if (st->overrides[i].gate_dev == g) {
			st->overrides[i].ctrl_dev = 0;
			st->overrides[i].shm_dev = 0;
			return;
		}
}

static inline void TpFastDropShm(SparkTpMeshHybridHostState *st, SparkGpuCaptureStatus cap)
{
	if (!st->shm_host)
		return;
	if (st->shm_registered && cap == SPARK_GPU_CAPTURE_STATUS_NONE)
		(void)SparkGpuHostUnregister(st->shm_host);
	(void)munmap(st->shm_host, (size_t)st->shm_bytes);
	st->shm_host = 0;
	st->shm_dev = 0;
	st->shm_bytes = 0u;
	st->shm_registered = 0u;
	st->shm_generation = 0u;
	st->shm_path[0] = '\0';
}

static inline void *TpFastPinShm(void *mapped, uint64_t bytes, SparkGpuCaptureStatus cap,
	uint32_t host_pt, uint32_t *reg)
{
	void *dp = 0;
	*reg = 0u;
	if (cap == SPARK_GPU_CAPTURE_STATUS_NONE) {
		uint32_t fl = SPARK_GPU_HOST_REGISTER_PORTABLE | SPARK_GPU_HOST_REGISTER_MAPPED;
		if (SparkGpuHostRegister(mapped, (size_t)bytes, fl) == SPARK_GPU_SUCCESS) {
			*reg = 1u;
			if (SparkGpuHostGetDevicePointer(&dp, mapped, 0u) != SPARK_GPU_SUCCESS) {
				(void)SparkGpuGetLastError();
				dp = 0;
			}
		} else {
			(void)SparkGpuGetLastError();
		}
	}
	if (!dp && host_pt) {
		volatile uint8_t *pgs = (volatile uint8_t *)mapped;
		for (uint64_t o = 0u; o < bytes; o += 4096u)
			(void)pgs[o];
		dp = mapped;
	}
	return dp;
}

static inline uint8_t *TpFastMapShm(SparkGpuStream stream, const SparkWeightdMeshHybridCtrl *ch)
{
	SparkTpMeshHybridHostState *st = &SparkTpMeshFastHybridHost;
	SparkGpuCaptureStatus cap = SPARK_GPU_CAPTURE_STATUS_NONE;
	uint64_t gen = __atomic_load_n(&ch->shm_generation, __ATOMIC_ACQUIRE), bytes = ch->shm_bytes;
	if (!gen || !bytes || bytes > (uint64_t)SPARK_WEIGHTD_MESH_HYBRID_SHM_BYTES * 4u)
		return 0;
	char path[SPARK_WEIGHTD_MESH_HYBRID_SHM_PATH_BYTES];
	memcpy(path, ch->shm_path, sizeof(path));
	path[sizeof(path) - 1u] = '\0';
	if (!path[0])
		return 0;
	if (st->shm_dev && st->shm_generation == gen && !strcmp(st->shm_path, path))
		return st->shm_dev;
	if (st->shm_failed_generation == gen)
		return 0;
	(void)SparkGpuStreamIsCapturing(stream, &cap);
	if (cap != SPARK_GPU_CAPTURE_STATUS_NONE && !st->host_page_tables)
		return 0;
	TpFastDropShm(st, cap);
	int32_t fd = open(path, O_RDWR | O_CLOEXEC);
	if (fd < 0) {
		st->shm_failed_generation = gen;
		return 0;
	}
	void *mapped = mmap(0, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	(void)close(fd);
	if (mapped == MAP_FAILED) {
		st->shm_failed_generation = gen;
		return 0;
	}
	uint32_t reg = 0u;
	void *dp = TpFastPinShm(mapped, bytes, cap, st->host_page_tables, &reg);
	if (!dp) {
		if (reg)
			(void)SparkGpuHostUnregister(mapped);
		(void)munmap(mapped, (size_t)bytes);
		return 0;
	}
	st->shm_host = mapped;
	st->shm_dev = (uint8_t *)dp;
	st->shm_bytes = bytes;
	st->shm_registered = reg;
	st->shm_generation = gen;
	memcpy(st->shm_path, path, sizeof(st->shm_path));
	return st->shm_dev;
}

static inline void TpFastHybPreMap(SparkGpuStream stream)
{
	if (TpFastHybOff())
		return;
	for (uint32_t i = 0u; i < SparkTpMeshFastHybridHost.region_count; ++i) {
		const uint8_t *hb = (const uint8_t *)SparkTpMeshFastHybridHost.regions[i].host;
		if (!hb)
			continue;
		const SparkWeightdMeshHybridCtrl *ch = (const SparkWeightdMeshHybridCtrl *)(
			hb + SPARK_WEIGHTD_MESH_DOORBELL_OFFSET + SPARK_WEIGHTD_MESH_HYBRID_OFFSET);
		if (ch->magic == SPARK_WEIGHTD_MESH_HYBRID_MAGIC && ch->version == SPARK_WEIGHTD_MESH_HYBRID_VERSION)
			(void)TpFastMapShm(stream, ch);
	}
}

typedef struct SparkTpFastHyb {
	SparkWeightdMeshHybridCtrl *ctrl;
	uint8_t *shm;
	void *cache;
	uint32_t band;
} SparkTpFastHyb;

static inline bool TpFastHybRegion(SparkGpuStream stream, uintptr_t ea, uintptr_t ga,
	const SparkTpMeshHybridRegion *rg, SparkTpFastHyb *h)
{
	uint64_t ds = (uint64_t)SPARK_WEIGHTD_MESH_BANDS * SPARK_WEIGHTD_MESH_RANKS_PER_BAND *
		SPARK_WEIGHTD_MESH_DOORBELL_ENTRY_BYTES;
	uint64_t ws = (uint64_t)SPARK_WEIGHTD_MESH_DOORBELL_RANK_CELLS * SPARK_WEIGHTD_MESH_WAIT_ENTRY_BYTES;
	uintptr_t db0 = (uintptr_t)rg->device, db = db0 + SPARK_WEIGHTD_MESH_DOORBELL_OFFSET;
	uintptr_t wb = db0 + SPARK_WEIGHTD_MESH_WAIT_OFFSET;
	if (ea < db || ea >= db + ds || ga < wb || ga >= wb + ws)
		return false;
	uint64_t idx = (ea - db) / SPARK_WEIGHTD_MESH_DOORBELL_ENTRY_BYTES;
	const uint8_t *hb = (const uint8_t *)rg->host;
	const SparkWeightdMeshWaitRequest *gh = (const SparkWeightdMeshWaitRequest *)(
		hb + SPARK_WEIGHTD_MESH_WAIT_OFFSET + idx * SPARK_WEIGHTD_MESH_WAIT_ENTRY_BYTES);
	if (!(__atomic_load_n(&gh->capabilities, __ATOMIC_ACQUIRE) & SPARK_WEIGHTD_MESH_CAPABILITY_HYBRID_SQ))
		return true;
	const SparkWeightdMeshHybridCtrl *ch = (const SparkWeightdMeshHybridCtrl *)(
		hb + SPARK_WEIGHTD_MESH_DOORBELL_OFFSET + SPARK_WEIGHTD_MESH_HYBRID_OFFSET);
	if (ch->magic != SPARK_WEIGHTD_MESH_HYBRID_MAGIC || ch->version != SPARK_WEIGHTD_MESH_HYBRID_VERSION)
		return true;
	uint8_t *sd = TpFastMapShm(stream, ch);
	if (sd) {
		h->ctrl = (SparkWeightdMeshHybridCtrl *)(
			(uint8_t *)db0 + SPARK_WEIGHTD_MESH_DOORBELL_OFFSET + SPARK_WEIGHTD_MESH_HYBRID_OFFSET);
		h->shm = sd;
		h->band = (uint32_t)(idx / SPARK_WEIGHTD_MESH_RANKS_PER_BAND);
	}
	return true;
}

static inline SparkTpFastHyb TpFastHybGet(const SparkTpHwCtx *hw)
{
	SparkTpMeshHybridHostState *st = &SparkTpMeshFastHybridHost;
	SparkTpFastHyb h = { 0, 0, TpFastDevCache(), 0u };
	if (TpFastHybOff() || hw->slot_bytes != SPARK_WEIGHTD_MESH_SLOT_BYTES)
		return h;
	for (uint32_t i = 0u; i < st->override_count; ++i) {
		const SparkTpMeshHybridOverride *ov = &st->overrides[i];
		if (ov->gate_dev == (const void *)hw->req && ov->ctrl_dev && ov->shm_dev)
			return (SparkTpFastHyb){ ov->ctrl_dev, ov->shm_dev, h.cache, ov->band };
	}
	for (uint32_t i = 0u; i < st->region_count; ++i)
		if (TpFastHybRegion(hw->stream, (uintptr_t)hw->entry, (uintptr_t)hw->req, &st->regions[i], &h))
			return h;
	return h;
}

static inline uint32_t TpFastStripes(uint64_t sl, uint32_t deg)
{
	uint32_t m = SparkTpMeshMultiprocessors() / deg, w = sl > 16384u ? 2u : 1u;
	if (sl > 65536u)
		w = 4u;
	if (m < 1u)
		return 1u;
	return w < m ? w : m;
}

static inline uint32_t TpFastCanStream(uint64_t e, uint32_t w256, uint32_t pf)
{
	uint32_t v = (uint32_t)(e / (w256 ? 16u : 8u));
	uint32_t blk = (v + SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS - 1u) / SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS;
	return blk + pf <= SparkTpMeshMultiprocessors() ? 1u : 0u;
}

static inline uint32_t TpFastAlign16(const SparkTpHwCtx *hw, uint64_t n, const void *out, const void *loc)
{
	if (!n || (n & 7u) || (hw->slot_bytes & 15u))
		return 0u;
	return (((uintptr_t)hw->band | (uintptr_t)out | (uintptr_t)loc) & 15u) ? 0u : 1u;
}

static inline uint32_t TpFastWide256(const SparkTpHwCtx *hw, uint64_t n, const void *out, const void *loc)
{
	if (hw->degree > 4u || (n & 15u) || (hw->slot_bytes & 31u))
		return 0u;
	return (((uintptr_t)hw->band | (uintptr_t)out | (uintptr_t)loc) & 31u) ? 0u : 1u;
}


typedef struct SparkTpFastCtx {
	SparkTpHwCtx hw;
	volatile uint64_t *mbox;
} SparkTpFastCtx;

#define TP_P SG_P
#define TP_4 SG_U32
#define TP_8 SG_U64
#define TPF_B(c) TP_P((c)->hw.band), TP_8((c)->hw.slot_bytes), TP_8((c)->hw.slots_per_rank)
#define TPF_EC(c) TPF_B(c), TP_P((void *)(c)->hw.entry), TP_P((c)->hw.ctrl)
#define TPF_ERC(c) TPF_B(c), TP_P((void *)(c)->hw.entry), TP_P((c)->hw.req), TP_P((c)->hw.ctrl)
#define TPF_ERCD(c) TPF_ERC(c), TP_4((c)->hw.rank), TP_4((c)->hw.degree), TP_8((c)->hw.timeout_ns)
#define TPF_RCD(c) TPF_B(c), TP_P((c)->hw.req), TP_P((c)->hw.ctrl), \
	TP_4((c)->hw.rank), TP_4((c)->hw.degree), TP_8((c)->hw.timeout_ns)
#define TPF_HEP(h, ep) TP_P((h).ctrl), TP_P((h).shm), TP_P((h).cache), \
	TP_4((ep).width), TP_P((ep).dst), TP_P((ep).hc_post), TP_P((ep).hc_comb)
#define TPF_H(h) TP_P((h).ctrl), TP_P((h).shm), TP_P((h).cache), TP_4((h).band)
#define TPF_L(id, gx, gy, th, s, ...) ALLREDUCE_SKL2_LAUNCH(id, 1, gx, gy, 1u, th, s, __VA_ARGS__)
#define TPF_LT(id, gx, gy, c, ...) TPF_L(id, gx, gy, SPARK_TP_MESH_THREADS, (c)->hw.stream, __VA_ARGS__)
#define TPF_LD(id, gx, gy, c, ...) TPF_L(id, gx, gy, SPARK_TP_MESH_DIRECT_THREADS, (c)->hw.stream, __VA_ARGS__)

static inline SparkGpuError TpFastPublish(const SparkTpFastCtx *c, const void *src,
	uint64_t bytes, uint64_t route, uint32_t copy_self)
{
	SparkTpFastHyb h = TpFastHybGet(&c->hw);
	if (bytes <= SPARK_TP_MESH_FAST_WIDE_PUBLISH_BYTES)
		return TPF_LT(ALLREDUCESKL2_mesh_fast_publish, 1u, 1u, c, TPF_EC(c),
			TP_4(c->hw.rank), TP_4(c->hw.degree), TP_P(src), TP_8(bytes), TP_8(route),
			TP_P(c->hw.req), TP_8(c->hw.timeout_ns), TP_4(copy_self), TPF_H(h));
	uint32_t sm = SparkTpMeshMultiprocessors(), cap = sm < 32u ? sm : 32u;
	uint64_t b = (bytes + 8191u) / 8192u;
	uint32_t gx = (uint32_t)(b < 2u ? 2u : SparkTpMin64(b, cap));
	return TPF_LT(ALLREDUCESKL2_mesh_fast_publish_wide, gx, 1u, c, TPF_EC(c),
		TP_4(c->hw.rank), TP_4(c->hw.degree), TP_P(src), TP_8(bytes), TP_8(route),
		TP_P(c->hw.req), TP_8(c->hw.timeout_ns), TPF_H(h));
}

static inline uint64_t TpFastRoute(uint32_t mask, uint32_t mode, uint64_t sb)
{
	SparkWeightdMeshRoute r = { 0 };
	r.fields.peer_mask = mask;
	r.fields.mode = mode;
	r.fields.slice_bytes = sb;
	return r.word;
}

static inline SparkGpuError TpFastPeerStage(const SparkTpFastCtx *c, const uint16_t *loc,
	const uint64_t g[6], const uint32_t m[3])
{
	SparkTpFastHyb h = TpFastHybGet(&c->hw);
	uint32_t sm = SparkTpMeshMultiprocessors(), ms = sm >= c->hw.degree ? sm / c->hw.degree : 1u;
	uint64_t st = (g[3] * sizeof(uint16_t) + 16383u) / 16384u;
	uint32_t gx = (uint32_t)(st < 1u ? 1u : SparkTpMin64(st, ms));
	return TPF_LT(ALLREDUCESKL2_mesh_fast_peer_stage_wide, gx, c->hw.degree, c, TPF_ERC(c),
		TP_P((uint16_t *)c->hw.staging), TP_8(g[0]), TP_P(loc), TP_P((void *)c->mbox),
		TP_4(c->hw.degree), TP_4(c->hw.rank), TP_8(g[1]), TP_8(g[2]), TP_8(g[3]),
		TP_8(g[4]), TP_8(g[5]), TP_8(c->hw.timeout_ns), TP_4(m[0]), TP_4(m[1]), TP_4(m[2]), TPF_H(h));
}

static inline SparkGpuError TpFastWideGather(const SparkTpFastCtx *c, const uint16_t *loc,
	uint16_t *out, const uint64_t g[3], const uint32_t f[3])
{
	uint32_t res = 0u;
	LmWeightPrefetchGroup *pf = LmWeightPrefetchSlot(c->hw.stream, &res);
	return TPF_LT(ALLREDUCESKL2_mesh_fast_wide_stream_gather, TpFastStripes(g[2], c->hw.degree),
		c->hw.degree, c, TPF_RCD(c), TP_P(pf), TP_4(res), TP_P(loc), TP_P(out), TP_P((void *)c->mbox),
		TP_8(g[0]), TP_8(g[1]), TP_8(g[2]), TP_4(f[0]), TP_4(f[1]), TP_4(f[2]));
}

static inline uint32_t TpFastClampBlk(uint64_t num, uint64_t den, uint32_t cap)
{
	uint64_t v = (num + den - 1u) / den;
	return (uint32_t)(v < 1u ? 1u : SparkTpMin64(v, cap));
}

static inline uint64_t TpFastDb8(uint64_t elems)
{
	uint64_t g = (elems * sizeof(uint16_t) + 7u) & ~UINT64_C(7);
	return g ? g : 8u;
}


static inline SparkGpuError TpFastStreamCore(const SparkTpFastCtx *c, const void *loc,
	uint16_t *out, const uint64_t g[5], uint32_t is_rsag)
{
	uint64_t span = g[0], off = g[1], in_b = g[2], db = g[3], fr = g[4];
	uint32_t res = 0u, w256 = TpFastWide256(&c->hw, span, out + off, loc);
	LmWeightPrefetchGroup *pf = LmWeightPrefetchSlot(c->hw.stream, &res);
	uint32_t vecs = (uint32_t)(span / (w256 ? 16u : 8u));
	uint32_t cb = (vecs + SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS - 1u) / SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS;
	static const uint32_t kIds[2][3] = {
		{ ALLREDUCESKL2_mesh_fast_stream_ar_d16_w0, ALLREDUCESKL2_mesh_fast_stream_ar_d4_w0,
		  ALLREDUCESKL2_mesh_fast_stream_ar_d4_w1 },
		{ ALLREDUCESKL2_mesh_fast_rsag_stream_d16_w0, ALLREDUCESKL2_mesh_fast_rsag_stream_d4_w0,
		  ALLREDUCESKL2_mesh_fast_rsag_stream_d4_w1 }
	};
	uint32_t vi = 0u;
	if (c->hw.degree <= 4u)
		vi = w256 ? 2u : 1u;
	SparkTpFastHyb h = is_rsag ? TpFastHybGet(&c->hw) : (SparkTpFastHyb){ 0, 0, 0, 0u };
	return TPF_L(kIds[is_rsag][vi], cb + (pf ? 1u : 0u), 1u, SPARK_TP_MESH_FAST_STREAM_REDUCE_THREADS, c->hw.stream,
		TPF_B(c), TP_P(is_rsag ? (void *)c->hw.entry : 0), TP_P(c->hw.req), TP_P(c->hw.ctrl),
		TP_4(c->hw.rank), TP_4(c->hw.degree), TP_8(c->hw.timeout_ns), TP_P(pf), TP_4(res),
		TP_P(loc), TP_P(out), TP_8(off), TP_P((void *)c->mbox), TP_4(vecs), TP_4(cb),
		TP_8(in_b), TP_8(db), TP_8(fr), TPF_H(h));
}

static inline SparkGpuError TpFastStreamRed(const SparkTpFastCtx *c, const uint16_t *loc,
	uint16_t *out, uint64_t elems, uint64_t comp_b)
{
	return TpFastStreamCore(c, loc, out, (const uint64_t[5]){ elems, 0u, comp_b, 0u, 0u }, 0u);
}

static inline SparkGpuError TpFastGatherFused(const SparkTpFastCtx *c, const uint16_t *loc,
	uint16_t *out, const uint64_t g[3], uint32_t fop)
{
	uint64_t se = g[0], loc_e = g[1], route = g[2];
	uint32_t res = 0u;
	SparkTpFastHyb h = TpFastHybGet(&c->hw);
	bool ok = !fop && c->hw.degree && !(((uintptr_t)loc | (uintptr_t)c->hw.band | c->hw.slot_bytes) & 15u);
	SparkTpMeshArEpilogue ep = ok ?
		SparkTpMeshArEpilogueTake(c->hw.stream, loc_e * c->hw.degree, loc_e, c->hw.degree) : TpFastEpZero();
	LmWeightPrefetchGroup *pf = LmWeightPrefetchSlot(c->hw.stream, &res);
	uint32_t fl = (c->hw.degree & 0xffu) | ((c->hw.rank & 0xffu) << 8u) | ((h.band & 0xffu) << 16u) |
		((res & 1u) << 24u) | ((fop & 7u) << 26u) | ((ep.kind & 7u) << 29u);
	return TPF_L(ALLREDUCESKL2_mesh_fast_gather_fused, 1u, 1u, SPARK_TP_MESH_FAST_FUSED_THREADS, c->hw.stream,
		TPF_ERC(c), TP_P(se ? (uint16_t *)c->hw.staging : 0), TP_8(se), TP_4(fl),
		TP_P(loc), TP_P(out), TP_8(loc_e), TP_8(route), TP_8(c->hw.timeout_ns),
		TP_P(pf), TPF_HEP(h, ep));
}


#include "inference/runner/mesh_fast_rsag.h"

typedef struct TpFastJob {
	SparkTpFastCtx c;
	const uint8_t *loc;
	void *out;
	uint64_t elems;
	uint32_t op, routes, stage, sm_ok, wc, wa, wa_ag;
} TpFastJob;

static inline bool TpFastValidOp(const TpFastJob *j)
{
	const SparkTpHwCtx *h = &j->c.hw;
	if (!j->op && ((j->elems % h->degree) || j->loc == j->out))
		return false;
	if (j->op == SPARK_TP_MESH_OPERATION_ALL_TO_ALL && (j->loc == j->out || !j->routes))
		return false;
	if ((j->routes & SPARK_TP_MESH_ROUTES_PEER) && !h->staging)
		return false;
	if (j->op != SPARK_TP_MESH_OPERATION_REDUCE_SCATTER)
		return true;
	if (j->loc == j->out || !(j->routes & SPARK_TP_MESH_ROUTES_PEER))
		return false;
	return !(j->elems % (4u * h->degree)) && j->stage == SPARK_TP_MESH_STAGE_ALL;
}

static inline bool TpFastValid(const TpFastJob *j, uint32_t rounds, uint32_t lrows)
{
	const SparkTpHwCtx *h = &j->c.hw;
	if (!h->band || !h->entry || !h->req || !h->ctrl)
		return false;
	if (!j->loc || !j->out || !j->c.mbox || !j->elems)
		return false;
	if (!rounds || !lrows || h->degree < 2u || h->degree > 16u)
		return false;
	if (h->rank >= h->degree || j->op > SPARK_TP_MESH_OPERATION_REDUCE_SCATTER || h->slot_bytes <= 16u)
		return false;
	if (h->slots_per_rank != SPARK_WEIGHTD_MESH_SLOTS_PER_RANK || !h->timeout_ns)
		return false;
	if (j->stage > SPARK_TP_MESH_STAGE_COMPLETE || !TpFastValidOp(j))
		return false;
	return j->stage != SPARK_TP_MESH_STAGE_COMPLETE || SparkTpMeshDirectStaged(h->slot_bytes,
		SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES, h->degree, j->elems, j->op, rounds, lrows, j->routes);
}

static inline bool TpFastTryPair(const TpFastJob *j, SparkGpuError *st)
{
	const SparkTpHwCtx *h = &j->c.hw;
	if (j->stage != SPARK_TP_MESH_STAGE_ALL || j->op != SPARK_TP_MESH_OPERATION_ALL_GATHER)
		return false;
	if (!(j->routes & SPARK_TP_MESH_ROUTES_PAIR) || (j->routes & SPARK_TP_MESH_ROUTES_PAIR_FIRST))
		return false;
	uint64_t le = j->elems / h->degree;
	if (le > SparkTpMeshDirectCapacity(h->slot_bytes, 0u))
		return false;
	uint32_t po = ((j->routes & SPARK_TP_MESH_ROUTES_PAIR_ONLY) && !(h->degree & 1u)) ? 1u : 0u;
	SparkWeightdMeshRoute rt = { 0 };
	rt.fields.peer_mask = po ? (1u << (h->rank ^ 1u)) : SparkTpPeerMask(h->degree, h->rank);
	rt.fields.pair = po ? 0u : 1u;
	if (po && le * 2u <= 65536u) {
		*st = TpFastGatherFused(&j->c, (const uint16_t *)j->loc, (uint16_t *)j->out,
			(const uint64_t[3]){ 0u, le, rt.word }, 1u);
		return true;
	}
	uint32_t res = 0u;
	LmWeightPrefetchGroup *pf = LmWeightPrefetchSlot(h->stream, &res);
	*st = TpFastPublish(&j->c, j->loc, le * 2u, rt.word, 0u);
	if (*st == SPARK_GPU_SUCCESS)
		*st = TPF_LT(ALLREDUCESKL2_mesh_fast_pair_gather, 1u, 1u, &j->c, TPF_RCD(&j->c),
			TP_P(pf), TP_4(res), TP_P((const uint16_t *)j->loc), TP_P((uint16_t *)j->out), TP_8(le), TP_4(po));
	return true;
}

static inline bool TpFastTryMax(const TpFastJob *j, SparkGpuError *st)
{
	const SparkTpHwCtx *h = &j->c.hw;
	if (j->stage != SPARK_TP_MESH_STAGE_ALL || j->op != 2u)
		return false;
	if (j->elems > SPARK_TP_MESH_FAST_MAX_U64_FUSED_MAX_ELEMENTS || j->elems * 8u > h->slot_bytes - 16u)
		return false;
	uint64_t rw = TpFastRoute(SparkTpPeerMask(h->degree, h->rank), 0u, 0u);
	*st = TpFastGatherFused(&j->c, (const uint16_t *)j->loc, (uint16_t *)j->out,
		(const uint64_t[3]){ 0u, j->elems, rw }, 3u);
	return true;
}

static inline bool TpFastAllToAll(const TpFastJob *j, SparkGpuError *st)
{
	const SparkTpHwCtx *h = &j->c.hw;
	if (j->stage != SPARK_TP_MESH_STAGE_ALL || j->op != SPARK_TP_MESH_OPERATION_ALL_TO_ALL)
		return false;
	if (!(j->routes & SPARK_TP_MESH_ROUTES_PEER) || !h->staging || !j->sm_ok)
		return false;
	uint64_t sl = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / 2u, el = j->elems;
	if (el > (SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES - 8u) / 2u ||
			sl * 2u > h->slot_bytes - SPARK_WEIGHTD_MESH_SLOT_TRAILER_BYTES ||
			SparkTpMeshAllToAllPipelined(el, SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES))
		return false;
	uint64_t sb = (el * 2u + 7u) & ~UINT64_C(7);
	uint64_t rw = TpFastRoute(SparkTpPeerMask(h->degree, h->rank), SPARK_WEIGHTD_MESH_ROUTE_PEER, sb);
	if (el <= SPARK_TP_MESH_FAST_A2A_FUSED_MAX_ELEMENTS) {
		*st = TpFastGatherFused(&j->c, (const uint16_t *)j->loc, (uint16_t *)j->out,
			(const uint64_t[3]){ sl, el, rw }, 2u);
		return true;
	}
	*st = TpFastPeerStage(&j->c, (const uint16_t *)j->loc,
		(const uint64_t[6]){ sl, el * h->degree, el, el, sb, rw }, (const uint32_t[3]){ 0u, 0u, 1u });
	if (*st == SPARK_GPU_SUCCESS)
		*st = TpFastWideGather(&j->c, (const uint16_t *)j->loc + (uint64_t)h->rank * el,
			(uint16_t *)j->out, (const uint64_t[3]){ 0u, el * h->degree, el },
			(const uint32_t[3]){ 0u, 0u, 1u });
	return true;
}

static inline bool TpFastTryHyb16(const TpFastJob *j, SparkGpuError *st)
{
	const SparkTpHwCtx *h = &j->c.hw;
	if (h->degree != 16u || j->stage != SPARK_TP_MESH_STAGE_ALL || !(j->routes & SPARK_TP_MESH_ROUTES_PEER) || !j->sm_ok)
		return false;
	if (j->elems < 1024u || j->elems >= SPARK_TP_MESH_RSAG_MIN_ELEMENTS_WIDE || (j->elems & 127u))
		return false;
	SparkTpFastHyb hb = TpFastHybGet(h);
	if (!hb.ctrl || !hb.shm)
		return false;
	*st = TpFastPeerRsag(&j->c, j->loc, j->out, (const uint64_t[3]){ j->elems, 0u, j->elems }, j->stage);
	return true;
}

static inline bool TpFastTryArOne(const TpFastJob *j, SparkGpuError *st)
{
	const SparkTpHwCtx *h = &j->c.hw;
	uint64_t el = j->elems;
	if (j->op != 1u)
		return false;
	if (j->wa && (j->routes & SPARK_TP_MESH_ROUTES_PEER) && !(el & 31u) && !((uintptr_t)h->staging & 15u)) {
		*st = TpFastMxRsag(&j->c, j->wc, j->loc, j->out, el);
		return true;
	}
	if (SparkTpMeshDirectPhasesPerChunk(el, h->degree, 1u, j->routes) != 1u)
		return false;
	if (TpFastTryHyb16(j, st))
		return true;
	if (el > SPARK_TP_MESH_FAST_STREAM_REDUCE_MAX_ELEMENTS || el > SparkTpMeshDirectCapacity(h->slot_bytes, 1u) ||
			!TpFastAlign16(h, el, j->out, j->loc))
		return false;
	uint32_t rp = 0u, pf = (uint32_t)(j->stage != SPARK_TP_MESH_STAGE_ALL || LmWeightPrefetchSlot(h->stream, &rp) != 0);
	const uint16_t *cl = j->stage == SPARK_TP_MESH_STAGE_ALL ? (const uint16_t *)j->loc : 0;
	if (!TpFastCanStream(el, TpFastWide256(h, el, j->out, cl), pf))
		return false;
	if (j->stage != SPARK_TP_MESH_STAGE_COMPLETE) {
		uint64_t rw = TpFastRoute(SparkTpPeerMask(h->degree, h->rank), 0u, 0u);
		*st = TpFastPublish(&j->c, j->loc, el * 2u, rw, (uint32_t)(j->stage != SPARK_TP_MESH_STAGE_ALL));
		if (*st != SPARK_GPU_SUCCESS || j->stage == SPARK_TP_MESH_STAGE_PUBLISH)
			return true;
	}
	*st = TpFastStreamRed(&j->c, cl, (uint16_t *)j->out, el, el * 2u);
	return true;
}

static inline bool TpFastTryArTwo(const TpFastJob *j, SparkGpuError *st)
{
	const SparkTpHwCtx *h = &j->c.hw;
	uint64_t el = j->elems;
	if (j->op != 1u || !j->sm_ok || !(j->routes & SPARK_TP_MESH_ROUTES_PEER))
		return false;
	if (SparkTpMeshDirectPhasesPerChunk(el, h->degree, 1u, j->routes) != 2u)
		return false;
	if (TpFastTwoDState() && h->degree == 16u && j->stage == SPARK_TP_MESH_STAGE_ALL) {
		if (el >= SPARK_TP_MESH_FAST_2D_MIN_ELEMENTS && el <= SPARK_TP_MESH_FAST_2D_CAP_ELEMENTS &&
				TpFastAlign16(h, el, j->out, j->loc) && !((uintptr_t)h->staging & 15u)) {
			*st = TpFast2dChunk(&j->c, j->loc, j->out, (const uint64_t[3]){ el, 0u, el });
			return true;
		}
	}
	uint64_t cap = SparkTpMeshDirectPeerCapacity(h->degree, SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES);
	if (j->stage != SPARK_TP_MESH_STAGE_ALL) {
		if (el > cap)
			return false;
		*st = TpFastPeerRsag(&j->c, j->loc, j->out, (const uint64_t[3]){ el, 0u, el }, j->stage);
		return true;
	}
	*st = SPARK_GPU_SUCCESS;
	for (uint64_t beg = 0u, cnt = 0u; beg < el && *st == SPARK_GPU_SUCCESS; beg += cnt) {
		cnt = SparkTpMin64(el - beg, cap);
		*st = TpFastPeerRsag(&j->c, j->loc, j->out, (const uint64_t[3]){ el, beg, cnt }, j->stage);
	}
	return true;
}

static inline bool TpFastTryAg(const TpFastJob *j, SparkGpuError *st)
{
	const SparkTpHwCtx *h = &j->c.hw;
	if (j->op != SPARK_TP_MESH_OPERATION_ALL_GATHER || (j->routes & SPARK_TP_MESH_ROUTES_PAIR))
		return false;
	uint64_t le = j->elems / h->degree;
	if (j->wa_ag && j->elems >= 524288u && !(le & 31u) && h->slot_bytes == SPARK_WEIGHTD_MESH_SLOT_BYTES) {
		*st = TpFastMxGatScat(&j->c, j->loc, j->out, j->elems, (const uint32_t[2]){ j->wc, 0u });
		return true;
	}
	if ((j->routes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) || !j->sm_ok ||
			SparkTpMeshDirectPipelined(j->elems, h->degree, 0u, h->slot_bytes) ||
			le > SparkTpMeshDirectCapacity(h->slot_bytes, 0u))
		return false;
	uint64_t rw = TpFastRoute(SparkTpPeerMask(h->degree, h->rank), 0u, 0u);
	if (j->stage == SPARK_TP_MESH_STAGE_ALL && le <= SPARK_TP_MESH_FAST_GATHER_FUSED_MAX_LOCAL) {
		*st = TpFastGatherFused(&j->c, (const uint16_t *)j->loc, (uint16_t *)j->out,
			(const uint64_t[3]){ 0u, le, rw }, 0u);
		return true;
	}
	if (j->stage != SPARK_TP_MESH_STAGE_COMPLETE) {
		*st = TpFastPublish(&j->c, j->loc, le * 2u, rw, j->stage == SPARK_TP_MESH_STAGE_ALL ? 0u : 1u);
		if (*st != SPARK_GPU_SUCCESS || j->stage == SPARK_TP_MESH_STAGE_PUBLISH)
			return true;
	}
	*st = TpFastWideGather(&j->c, j->stage == SPARK_TP_MESH_STAGE_ALL ? (const uint16_t *)j->loc : 0,
		(uint16_t *)j->out, (const uint64_t[3]){ 0u, j->elems, le }, (const uint32_t[3]){ 0u, 0u, 1u });
	return true;
}

static inline bool TpFastTryRs(const TpFastJob *j, SparkGpuError *st)
{
	const SparkTpHwCtx *h = &j->c.hw;
	if (j->op != SPARK_TP_MESH_OPERATION_REDUCE_SCATTER || !(j->routes & SPARK_TP_MESH_ROUTES_PEER))
		return false;
	uint64_t seg = j->elems / h->degree, se = SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES / 2u;
	if (j->wa && j->elems >= 524288u && j->wc <= SPARK_TP_MESH_WIRE_CODEC_FP8_B16) {
		if (!((uintptr_t)h->staging & 15u) && h->slot_bytes == SPARK_WEIGHTD_MESH_SLOT_BYTES && !(seg & 31u)) {
			*st = TpFastMxGatScat(&j->c, j->loc, j->out, j->elems, (const uint32_t[2]){ j->wc, 1u });
			return true;
		}
	}
	const uint16_t *ol = (const uint16_t *)j->loc + (uint64_t)h->rank * seg;
	if ((j->routes & SPARK_TP_MESH_ROUTES_PAIR_FIRST) || seg > SPARK_TP_MESH_FAST_STREAM_REDUCE_MAX_ELEMENTS ||
			seg > se || seg * 2u > h->slot_bytes - SPARK_WEIGHTD_MESH_SLOT_TRAILER_BYTES)
		return false;
	if (SparkTpMeshScatterPipelined(j->elems, h->degree, SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) ||
			!TpFastAlign16(h, seg, j->out, ol))
		return false;
	uint32_t rp = 0u, pf = LmWeightPrefetchSlot(h->stream, &rp) ? 1u : 0u;
	if (!TpFastCanStream(seg, TpFastWide256(h, seg, j->out, ol), pf))
		return false;
	uint64_t sb = (seg * 2u + 7u) & ~UINT64_C(7);
	uint64_t rw = TpFastRoute(SparkTpPeerMask(h->degree, h->rank), SPARK_WEIGHTD_MESH_ROUTE_PEER, sb);
	*st = TpFastPeerStage(&j->c, (const uint16_t *)j->loc,
		(const uint64_t[6]){ se, j->elems, seg, seg, sb, rw }, (const uint32_t[3]){ 2u, 0u, 1u });
	if (*st == SPARK_GPU_SUCCESS)
		*st = TpFastStreamRed(&j->c, ol, (uint16_t *)j->out, seg,
			sb + 8u <= SPARK_WEIGHTD_MESH_STAGING_SLOT_BYTES ? sb : 0u);
	return true;
}

static inline bool TpFastDispatch(const TpFastJob *j, SparkGpuError *st)
{
	if (TpFastTryPair(j, st) || TpFastTryMax(j, st) || TpFastAllToAll(j, st) || TpFastTryArOne(j, st))
		return true;
	return TpFastTryArTwo(j, st) || TpFastTryAg(j, st) || TpFastTryRs(j, st);
}

#ifdef __cplusplus
extern "C" {
#endif

SparkGpuError TpFastHwPrep(void *host, void **device_out)
{
	if (!TpFastDevCache())
		return SPARK_GPU_ERROR_INVALID_VALUE;
	SparkGpuError p = SparkTpMeshHardwarePrepare(host, device_out);
	if (p == SPARK_GPU_SUCCESS && device_out) {
		TpFastRecRegion(host, *device_out);
		TpFastHybPreMap(0);
	}
	return p;
}

SparkGpuError TpFastHwRun(SparkGpuStream stream, void *band, uint64_t slot_bytes, uint64_t slots_per_rank,
	volatile void *entry, void *gate, void *round_control, uint32_t rank, uint32_t degree,
	const void *local, void *output, void *scratch, uint64_t elements, uint32_t operation,
	uint32_t rounds, uint32_t logical_rows, uint32_t slice_routes, void *staging,
	uint64_t timeout_ns, uint32_t stage)
{
	uint32_t wb = stage == SPARK_TP_MESH_STAGE_ALL ? TpFastCodecMask() : 0u;
	uint32_t wc = wb ? TpFastWireCodec() : SPARK_TP_MESH_WIRE_CODEC_BF16;
	uint32_t wa = (wc != SPARK_TP_MESH_WIRE_CODEC_BF16 && elements >= SPARK_TP_MESH_WIRE_MIN_ELEMENTS &&
		!(((uintptr_t)local | (uintptr_t)output) & 31u)) ? 1u : 0u;
	if (wa && (((uintptr_t)band & 15u) || (slot_bytes & 15u)))
		wa = 0u;
	TpFastJob j = {
		{ { stream, (uint8_t *)band, (uint8_t *)staging, slot_bytes, slots_per_rank, timeout_ns,
		    (volatile uint64_t *)entry, (SparkWeightdMeshWaitRequest *)gate,
		    (SparkTpMeshRoundControl *)round_control, rank, degree }, (volatile uint64_t *)scratch },
		(const uint8_t *)local, output, elements, operation, slice_routes, stage,
		SparkTpMeshMultiprocessors() >= degree ? 1u : 0u, wc, wa,
		(wa && ((wb & 2u) || wc >= SPARK_TP_MESH_WIRE_CODEC_MXFP8_B32_AG)) ? 1u : 0u
	};
	if (!TpFastValid(&j, rounds, logical_rows))
		return SPARK_GPU_ERROR_INVALID_VALUE;
	SparkGpuError st = SPARK_GPU_SUCCESS;
	if (rounds == 1u && logical_rows == 1u && TpFastDispatch(&j, &st))
		return st;
	return SparkTpLaunchMeshHardware(stream, band, slot_bytes, slots_per_rank, entry, gate, round_control,
		rank, degree, local, output, scratch, elements, operation, rounds, logical_rows,
		slice_routes, staging, timeout_ns, stage);
}

#ifdef __cplusplus
}
#endif

static const SparkTpMeshLaunchers SparkTpMeshFastLaunchers = {
	SPARK_TP_MESH_LAUNCHERS_ABI_VERSION, (uint32_t)sizeof(SparkTpMeshLaunchers),
	(SparkTpMeshCopyDownFunction)SparkTpLaunchMeshCopyDown, (SparkTpMeshPublishFunction)SparkTpLaunchMeshPublish,
	(SparkTpMeshTreeFunction)SparkTpLaunchMeshTree, (SparkTpMeshHardwarePrepareFunction)TpFastHwPrep,
	(SparkTpMeshHardwareFunction)TpFastHwRun, (SparkTpMeshSeqPadFunction)SparkTpLaunchMeshSeqPad,
	(SparkTpMeshGuardFunction)SparkTpLaunchMeshGuard, (SparkTpMeshWaitFunction)SparkTpLaunchMeshWait,
	(SparkTpMeshRoundLoopFunction)SparkTpLaunchMeshRoundLoop
};

static inline int32_t TpFastDisabled(void)
{
	const char *v = getenv("SPARK_MESH_FAST_DISABLE");
	return (v && v[0] && strcmp(v, "0")) ? 1 : 0;
}

static inline void TpFastInstall(void)
{
	if (!TpFastDisabled() && SparkTpDeviceCollectiveRegisterLaunchers)
		SparkTpDeviceCollectiveRegisterLaunchers(&SparkTpMeshFastLaunchers);
}

__attribute__((constructor)) static void TpFastInit(void) { TpFastInstall(); }

#undef TP_P
#undef TP_4
#undef TP_8
#undef TPF_B
#undef TPF_EC
#undef TPF_ERC
#undef TPF_ERCD
#undef TPF_RCD
#undef TPF_H
#undef TPF_HEP
#undef TPF_L
#undef TPF_LT
#undef TPF_LD

#define SparkTpMeshFastWireCodec TpFastWireCodec
#define SparkTpMeshFastSetWireCodec TpFastSetCodec
#define SparkTpMeshFastSetWireCodecAllowed TpFastAllowCodec
#define SparkTpMeshFastWireCodecAllowed TpFastCodecMask
#define SparkTpMeshFastSetTwoDAllowed TpFastAllowTwoD
#define SparkTpMeshFastTwoDAllowed TpFastTwoDState
#define SparkTpMeshFastHybridPreMap TpFastHybPreMap
#define SparkTpMeshFastHybridRecordRegion TpFastRecRegion
#define SparkTpMeshFastHybridBindOverride TpFastBindOvr
#define SparkTpMeshFastHybridClearOverride TpFastClearOvr
#define SparkTpMeshHardwarePrepareFast TpFastHwPrep
#define SparkTpLaunchMeshHardwareFast TpFastHwRun
#define SparkTpMeshFastLaunchersInstall TpFastInstall
