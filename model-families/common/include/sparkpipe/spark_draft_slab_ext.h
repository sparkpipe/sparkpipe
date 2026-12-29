#pragma once

#include "inference/runner/draft_stage.h"

typedef struct SdmSlice
{
	void **slot;
	size_t bytes;
} SdmSlice;

typedef struct SdmSlabReq
{
	const SdmSlice *host;
	uint32_t host_count;
	uint8_t **host_slab;
	const SdmSlice *dev;
	uint32_t dev_count;
	uint8_t **dev_slab;
	uint32_t *mps_out;
	const SdmSlice *dev_tail;
	uint32_t dev_tail_count;
} SdmSlabReq;

typedef struct SdmCloseSlabReq
{
	void *state;
	SparkGpuStream stream;
	SparkDrafterGraphCache *graphs;
	SparkDrafterTopkBf16Workspace *topk;
	void *const *dev_bufs;
	uint32_t dev_count;
	void *host_slab;
	SparkWeightdLazyPack *pack;
	DsparkRingPool *ring;
	DsparkPagedPool *paged;
} SdmCloseSlabReq;

typedef struct SdmDiagReq
{
	uint64_t id;
	uint32_t anchor;
	uint64_t pos;
	uint32_t layers;
} SdmDiagReq;

typedef struct SdmVanillaReq
{
	int32_t mht_obj;
	const char *mht_key;
	int32_t taps_tok;
	uint32_t taps_exp;
	int32_t mask_obj;
	const char *mask_key;
	uint32_t vocab;
	int32_t eps_obj;
	bool eps_pos;
	int32_t rope_obj;
	uint32_t head_dim;
} SdmVanillaReq;

static inline void *sdm_alloc_zero(size_t bytes)
{
	return calloc(1u, bytes);
}

static inline size_t SdmCarveAt(const SdmSlice *items, uint32_t count, uint8_t *base, size_t off)
{
	for ( uint32_t i = 0u; i < count; ++i )
	{
		*items[i].slot = (base != 0 && items[i].bytes != 0u) ? (void *)(base + off) : 0;
		off += (items[i].bytes + 255u) & ~(size_t)255u;
	}
	return off;
}

static inline size_t SdmCarveSlices(const SdmSlice *items, uint32_t count, uint8_t *base)
{
	return SdmCarveAt(items, count, base, 0u);
}

static inline SparkStatus sdm_alloc_slabs(const SdmSlabReq *r)
{
	int32_t mps = 0;
	const size_t hb = SdmCarveAt(r->host, r->host_count, 0, 0u);
	const size_t d0 = SdmCarveAt(r->dev, r->dev_count, 0, 0u);
	const size_t db = SdmCarveAt(r->dev_tail, r->dev_tail_count, 0, d0);
	if ( SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( !DsparkAllocHost((void **)r->host_slab, hb) ||
	     SparkGpuMalloc((void **)r->dev_slab, db) != SPARK_GPU_SUCCESS )
	{
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	(void)SdmCarveAt(r->host, r->host_count, *r->host_slab, 0u);
	const size_t p0 = SdmCarveAt(r->dev, r->dev_count, *r->dev_slab, 0u);
	(void)SdmCarveAt(r->dev_tail, r->dev_tail_count, *r->dev_slab, p0);
	*r->mps_out = (uint32_t)mps;
	return SPARK_STATUS_OK;
}

static inline SparkStatus SdmCloseSlabs(const SdmCloseSlabReq *r)
{
	void *hbufs[1] = { r->host_slab };
	return SparkDraftStageClose(
		r->state, r->stream, r->graphs, r->topk,
		r->dev_bufs, r->dev_count, hbufs, 1u, r->pack, r->ring, r->paged);
}

#ifdef SPARKPIPE_DSPARK_STANDARD_TRANSFORMER_H
static inline SparkStatus SdmFinishVanilla(
	DsparkStandardState *st,
	const SparkJsonDocument *doc,
	const SdmVanillaReq *r)
{
	float theta = 0.0f;
	const int32_t mht = DsparkMember(doc, r->mht_obj, r->mht_key);
	if ( mht < 0 || !SparkJsonStringEquals(doc, mht, "vanilla") ||
	     r->taps_tok < 0 || SparkJsonGetArrayElementCount(doc, r->taps_tok) != r->taps_exp )
	{
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	SparkStatus s = DsparkGetU32Bound(doc, r->mask_obj, r->mask_key, r->vocab, &st->mask_token);
	if ( s == SPARK_STATUS_OK )
		s = DsparkGetFloatReq(doc, r->eps_obj, "rms_norm_eps", &st->epsilon, r->eps_pos);
	if ( s == SPARK_STATUS_OK )
		s = DsparkGetFloatReq(doc, r->rope_obj, "rope_theta", &theta, true);
	if ( s != SPARK_STATUS_OK )
		return s;
	st->softmax_scale = (float)(1.0 / sqrt((double)r->head_dim));
	if ( !DSPARK_DEVICE(st->rope_inverse, r->head_dim / 2u) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return DsparkUploadRopeTable(st->rope_inverse, r->head_dim / 2u, r->head_dim, theta, st->stream);
}
#endif

#define SDM_SLICE(PTR, CNT) { (void **)&(PTR), (size_t)(CNT) * sizeof(*(PTR)) }

#define SDM_RING_DIAG_EXPORTS(FWD_FN, TRC_FN, STATE_T, LAYERS, BLK, HID, Y_F, H_F, DIAG_FN) \
	__attribute__((visibility("default"))) SparkStatus FWD_FN( \
		void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint16_t *y, uint64_t *ns) \
	{ \
		STATE_T *st = (STATE_T *)o; \
		const uint64_t t0 = SparkMonotonicNs(); \
		const SdmDiagReq dr = { id, anchor, pos, (LAYERS) }; \
		SparkStatus s = DIAG_FN(st, &dr, SPARK_STATUS_NOT_FOUND); \
		if ( ns != 0 ) \
		{ \
			*ns = SparkMonotonicNs() - t0; \
		} \
		return (s == SPARK_STATUS_OK && y != 0) \
			? DsparkReadback(y, st->forward.Y_F, (size_t)(BLK) * (HID) * sizeof(uint16_t)) : s; \
	} \
	__attribute__((visibility("default"))) SparkStatus TRC_FN( \
		void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint32_t layers, float *h) \
	{ \
		STATE_T *st = (STATE_T *)o; \
		if ( st == 0 || h == 0 || layers == 0u || layers > (LAYERS) ) \
		{ \
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); \
		} \
		const SdmDiagReq dr = { id, anchor, pos, layers }; \
		SparkStatus s = DIAG_FN(st, &dr, SPARK_STATUS_INVALID_ARGUMENT); \
		return s == SPARK_STATUS_OK \
			? DsparkReadback(h, st->forward.H_F, (size_t)(BLK) * (HID) * sizeof(float)) : s; \
	}

#define SDM_PAGED_DIAG_EXPORTS(CTX_FN, BLK_FN, TRC_FN, STATE_T, LAYERS, LAT, BLK, HID, Q_N, KVR, ROW_FN, RUN_FN) \
	__attribute__((visibility("default"))) SparkStatus CTX_FN( \
		void *o, uint64_t id, uint32_t l, uint64_t first, uint32_t cnt, uint16_t *host) \
	{ \
		STATE_T *st = (STATE_T *)o; \
		DsparkPagedSequence *seq = st != 0 ? DsparkPagedFind(&st->paged, id, 0u) : 0; \
		if ( cnt != 0u && host == 0 ) \
		{ \
			return SPARK_STATUS_INVALID_ARGUMENT; \
		} \
		if ( seq == 0 || l >= (LAYERS) || !DsparkPagedSpanHeld(&st->paged, seq, first, cnt) ) \
		{ \
			return SPARK_STATUS_NOT_FOUND; \
		} \
		for ( uint32_t r = 0u; r < cnt; ++r ) \
		{ \
			if ( DsparkReadback(host + (uint64_t)r * (LAT), ROW_FN(seq, l, first + r), \
				(LAT) * sizeof(uint16_t)) != SPARK_STATUS_OK ) \
			{ \
				return SPARK_STATUS_IO_ERROR; \
			} \
		} \
		return SPARK_STATUS_OK; \
	} \
	__attribute__((visibility("default"))) SparkStatus BLK_FN( \
		void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint16_t *host, uint64_t *ns) \
	{ \
		STATE_T *st = (STATE_T *)o; \
		const DsparkPagedSequence *seq = st != 0 ? DsparkPagedFind(&st->paged, id, 0u) : 0; \
		const uint64_t t0 = SparkMonotonicNs(); \
		if ( st == 0 ) \
		{ \
			return SPARK_STATUS_INVALID_ARGUMENT; \
		} \
		const SdmDiagReq dr = { id, anchor, pos, (LAYERS) }; \
		SparkStatus s = DsparkSettle(st->stream, RUN_FN(st, seq, &dr)); \
		if ( ns != 0 ) \
		{ \
			*ns = SparkMonotonicNs() - t0; \
		} \
		return (s == SPARK_STATUS_OK && host != 0) \
			? DsparkReadback(host, st->forward.y, (size_t)(BLK) * (HID) * sizeof(uint16_t)) : s; \
	} \
	__attribute__((visibility("default"))) SparkStatus TRC_FN( \
		void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint32_t layers, \
		float *q, float *lat, uint16_t *blk) \
	{ \
		STATE_T *st = (STATE_T *)o; \
		const DsparkPagedSequence *seq = st != 0 ? DsparkPagedFind(&st->paged, id, 0u) : 0; \
		if ( st == 0 || q == 0 || lat == 0 || blk == 0 ) \
		{ \
			return SPARK_STATUS_INVALID_ARGUMENT; \
		} \
		const SdmDiagReq dr = { id, anchor, pos, layers }; \
		SparkStatus s = DsparkSettle(st->stream, RUN_FN(st, seq, &dr)); \
		if ( s == SPARK_STATUS_OK ) \
		{ \
			s = DsparkReadback(q, st->forward.queries_f32, (size_t)(Q_N) * (LAT) * sizeof(float)); \
		} \
		if ( s == SPARK_STATUS_OK ) \
		{ \
			s = DsparkReadback(lat, st->forward.latent, (size_t)(Q_N) * (KVR) * sizeof(float)); \
		} \
		return s == SPARK_STATUS_OK \
			? DsparkReadback(blk, st->forward.block_rows, (size_t)(BLK) * (LAT) * sizeof(uint16_t)) : s; \
	}

#define SDM_DEFINE_RING_CLOSE(FN, STATE_T, ...) \
	static SparkStatus FN(void *o) \
	{ \
		STATE_T *st = (STATE_T *)o; \
		if ( st == 0 ) \
		{ \
			return SPARK_STATUS_OK; \
		} \
		void *bufs[] = { __VA_ARGS__ }; \
		const SdmCloseSlabReq cr = { \
			st, st->stream, &st->graphs, &st->forward.topk_ws, \
			bufs, (uint32_t)(sizeof(bufs) / sizeof(bufs[0])), \
			st->host_slab, st->pack, &st->ring, 0 \
		}; \
		return SdmCloseSlabs(&cr); \
	}

typedef struct SdmPackLoad
{
	void *state;
	SparkWeightdLazyPack *pack;
	const char *path, *tag;
	SparkStatus (*shape_fn)(void *, const SparkJsonDocument *);
	SparkStatus (*body_fn)(void *, const SparkJsonDocument *, uint64_t);
} SdmPackLoad;

static inline SparkStatus SdmLoadManifestPack(const SdmPackLoad *r)
{
	SparkJsonDocument doc;
	uint64_t base = 0u;
	memset(&doc, 0, sizeof(doc));
	SparkStatus s = DsparkLoadManifest(r->path, &doc, &base);
	if ( s == SPARK_STATUS_OK )
		s = r->shape_fn(r->state, &doc);
	if ( s == SPARK_STATUS_OK )
		s = r->body_fn(r->state, &doc, base);
	SparkJsonDocumentDestroy(&doc);
	return s;
}
