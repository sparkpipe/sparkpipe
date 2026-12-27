#include "inference/runner/draft_stage.h"
#include "sparkpipe/spark_mistral4_model.h"

#define M4D_HIDDEN SPARK_MISTRAL4_MODEL_HIDDEN
#define M4D_TAPS SPARK_MISTRAL4_MODEL_MTP_TAPS
#define M4D_TAP_WIDTH (M4D_TAPS * M4D_HIDDEN)
#define M4D_LAYERS SPARK_MISTRAL4_MODEL_MTP_LAYERS
#define M4D_HEADS SPARK_MISTRAL4_MODEL_HEADS
#define M4D_HEAD_DIM SPARK_MISTRAL4_MODEL_HEAD_DIM
#define M4D_Q_WIDTH (M4D_HEADS * M4D_HEAD_DIM)
#define M4D_LATENT SPARK_MISTRAL4_MODEL_LATENT
#define M4D_ROPE SPARK_MISTRAL4_MODEL_QK_ROPE
#define M4D_NOPE SPARK_MISTRAL4_MODEL_QK_NOPE_ROPE
#define M4D_V_DIM SPARK_MISTRAL4_MODEL_V_HEAD_DIM
#define M4D_SLOT SPARK_MISTRAL4_MODEL_SLOT
#define M4D_MLP SPARK_MISTRAL4_MODEL_DENSE_INTER
#define M4D_BLOCK SPARK_MISTRAL4_MODEL_MTP_DEPTH
#define M4D_WINDOW SPARK_MISTRAL4_MODEL_MTP_WINDOW
#define M4D_COLS (M4D_WINDOW + M4D_BLOCK)
#define M4D_VOCAB SPARK_MISTRAL4_MODEL_VOCAB
#define M4D_MARKOV SPARK_MISTRAL4_MODEL_MTP_MARKOV_RANK
#define M4D_RNN_IN (2u * M4D_MARKOV + M4D_HIDDEN)
#define M4D_RNN_OUT (3u * M4D_MARKOV)
#define M4D_CANDS 256u
#define M4D_INGEST_ROWS 128u
#define M4D_SEQ_MAX 256u
#define M4D_LAYER_RING ((uint64_t)M4D_COLS * M4D_SLOT)
#define M4D_RING_ELEMS ((uint64_t)M4D_LAYERS * M4D_LAYER_RING)
#define M4D_RING_BYTES (M4D_RING_ELEMS * sizeof(uint16_t))
#define M4D_ATTN_SCALE 0.08838834764831845f
#define M4G(e) if ((e) != SPARK_GPU_SUCCESS) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR)
#define M4T(e) if ((s = (e)) != SPARK_STATUS_OK) return s

typedef struct M4dLayer {
	const uint16_t *attn_norm, *ffn_norm, *wq, *wkv_a, *kv_a_norm, *uk, *uv, *wo, *w1, *w2, *w3;
} M4dLayer;

typedef struct M4dDraft {
	const uint16_t *ring;
	uint32_t positions[M4D_BLOCK], anchor, start, block_at, masked;
	float inverse_temperature;
	uint8_t valid[M4D_WINDOW];
} M4dDraft;

typedef struct M4dPicks {
	uint32_t tokens[M4D_BLOCK], alt_tokens[M4D_BLOCK];
	float scores[M4D_BLOCK], alt_scores[M4D_BLOCK];
} M4dPicks;

typedef struct M4dState {
	SparkWeightdLazyPack *pack;
	SparkGpuStream stream;
	uint32_t multiprocessors;
	float epsilon, softcap;
	const float *inv_freq;
	const uint16_t *embed, *head, *target_proj, *target_norm, *mask_emb, *final_norm;
	const uint16_t *rnn_emb, *rnn_proj_w, *rnn_proj_b, *rnn_out;
	M4dLayer layers[M4D_LAYERS];
	M4dDraft *host_draft, *draft;
	M4dPicks *host_picks, *picks;
	uint64_t *host_ingest_ring_ptr, *ingest_ring_ptr;
	uint16_t *host_taps, *taps, *main_raw, *main_norm, *kv_raw, *rings;
	uint32_t *host_positions, *positions, *cands;
	uint16_t *x, *normed, *q_raw, *q_abs, *attn_lat, *attn_v, *proj, *gate, *up, *act, *logits, *rnn_z;
	float *rnn_proj_f32, *rnn_state, *rnn_vec, *mrow;
	SparkDrafterTopkBf16Workspace topk_ws;
	SparkDrafterGraphCache graphs;
	DsparkRingPool ring;
	uint64_t frames, rows;
} M4dState;

static M4dState *m4d_alloc_state(void)
{
	return (M4dState *)calloc(1u, sizeof(M4dState));
}

static void m4d_free_state(M4dState *st)
{
	free(st);
}

#define M4B(f, n) { (uint32_t)offsetof(M4dState, f), (size_t)(n) * sizeof(*((M4dState *)0)->f) }

typedef struct MtlSlot {
	uint32_t off;
	size_t bytes;
} MtlSlot;

static bool MtlRunSlots(M4dState *st, const MtlSlot *sp, uint32_t n, bool host, bool alloc)
{
	for (uint32_t i = 0u; i < n; ++i) {
		void *p = 0;
		memcpy(&p, (char *)st + sp[i].off, sizeof(p));
		if (alloc) {
			const bool ok = host ? DsparkAllocHost(&p, sp[i].bytes) : SparkGpuMalloc(&p, sp[i].bytes) == SPARK_GPU_SUCCESS;
			if (!ok) {
				return false;
			}
			memcpy((char *)st + sp[i].off, &p, sizeof(p));
		} else if (host && p != 0) {
			(void)SparkGpuFreeHost(p);
		} else if (!host) {
			(void)SparkGpuFree(p);
		}
	}
	return true;
}

static bool MtlSyncBuffers(M4dState *st, bool alloc)
{
	static const MtlSlot host[] = {
		M4B(host_draft, 1u), M4B(host_picks, 1u), M4B(host_ingest_ring_ptr, 1u),
		M4B(host_taps, (size_t)M4D_INGEST_ROWS * M4D_TAP_WIDTH), M4B(host_positions, M4D_INGEST_ROWS),
	};
	static const MtlSlot dev[] = {
		M4B(draft, 1u), M4B(picks, 1u), M4B(ingest_ring_ptr, 1u),
		M4B(taps, (uint64_t)M4D_INGEST_ROWS * M4D_TAP_WIDTH), M4B(positions, M4D_INGEST_ROWS),
		M4B(main_raw, (uint64_t)M4D_INGEST_ROWS * M4D_HIDDEN), M4B(main_norm, (uint64_t)M4D_INGEST_ROWS * M4D_HIDDEN),
		M4B(kv_raw, (uint64_t)M4D_INGEST_ROWS * M4D_SLOT), M4B(cands, (uint64_t)M4D_BLOCK * M4D_CANDS),
		M4B(x, (uint64_t)M4D_BLOCK * M4D_HIDDEN), M4B(normed, (uint64_t)M4D_BLOCK * M4D_HIDDEN),
		M4B(q_raw, (uint64_t)M4D_BLOCK * M4D_Q_WIDTH), M4B(q_abs, (uint64_t)M4D_BLOCK * M4D_HEADS * M4D_SLOT),
		M4B(attn_lat, (uint64_t)M4D_BLOCK * M4D_HEADS * M4D_LATENT), M4B(attn_v, (uint64_t)M4D_BLOCK * M4D_Q_WIDTH),
		M4B(proj, (uint64_t)M4D_BLOCK * M4D_HIDDEN), M4B(gate, (uint64_t)M4D_BLOCK * M4D_MLP),
		M4B(up, (uint64_t)M4D_BLOCK * M4D_MLP), M4B(act, (uint64_t)M4D_BLOCK * M4D_MLP),
		M4B(logits, (uint64_t)M4D_BLOCK * M4D_VOCAB), M4B(rnn_z, M4D_RNN_IN), M4B(rnn_proj_f32, M4D_RNN_OUT),
		M4B(rnn_state, M4D_MARKOV), M4B(rnn_vec, M4D_MARKOV), M4B(mrow, M4D_CANDS),
	};
	return MtlRunSlots(st, host, (uint32_t)(sizeof(host) / sizeof(host[0])), true, alloc) &&
		MtlRunSlots(st, dev, (uint32_t)(sizeof(dev) / sizeof(dev[0])), false, alloc);
}

static SparkStatus MtlClose(void *o)
{
	M4dState *st = (M4dState *)o;
	if (st == 0) {
		return SPARK_STATUS_OK;
	}
	SparkDrafterGraphCacheDestroy(&st->graphs);
	SparkDrafterTopkBf16Free(&st->topk_ws);
	DsparkRingPoolDestroy(&st->ring);
	(void)SparkGpuFree(st->rings);
	(void)MtlSyncBuffers(st, false);
	if (st->stream != 0) {
		(void)SparkGpuStreamDestroy(st->stream);
	}
	if (st->pack != 0) {
		(void)SparkWeightdLazyPackDestroy(st->pack);
	}
	m4d_free_state(st);
	return SPARK_STATUS_OK;
}

static SparkStatus MtlCheckShape(M4dState *st, const SparkJsonDocument *doc)
{
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config");
	const int32_t ckpt = DsparkMember(doc, cfg, "checkpoint_config");
	const DsparkExpectedU64 exp[] = {
		{ ckpt, "dim", M4D_HIDDEN }, { ckpt, "vocab_size", M4D_VOCAB },
		{ ckpt, "n_heads", M4D_HEADS }, { ckpt, "head_dim", M4D_HEAD_DIM },
		{ ckpt, "kv_lora_rank", M4D_LATENT }, { ckpt, "qk_nope_head_dim", M4D_NOPE },
		{ ckpt, "qk_rope_head_dim", M4D_ROPE }, { ckpt, "v_head_dim", M4D_V_DIM },
		{ ckpt, "hidden_dim", M4D_MLP }, { ckpt, "n_layers", M4D_LAYERS },
		{ ckpt, "depth", M4D_BLOCK }, { ckpt, "window", M4D_WINDOW },
		{ ckpt, "markov_rank", M4D_MARKOV }, { ckpt, "taps", M4D_TAPS },
	};
	SparkStatus s = DsparkCheckU64Table(
		doc, "mistral4 dspark", exp, 14u);
	if (s == SPARK_STATUS_OK) {
		s = DsparkGetFloatReq(doc, ckpt, "norm_eps", &st->epsilon, true);
	}
	st->softcap = DsparkGetFloatOpt(doc, ckpt, "softcap", SPARK_MISTRAL4_MODEL_LOGIT_SOFTCAP);
	return s;
}

static SparkStatus MtlLoadLayers(M4dState *st, const SparkJsonDocument *doc, uint64_t base)
{
	SparkStatus s = SPARK_STATUS_OK;
	for (uint32_t l = 0u; l < M4D_LAYERS && s == SPARK_STATUS_OK; ++l) {
		M4dLayer *L = &st->layers[l];
		const DsparkBf16Spec sp[] = {
			{ "attention_norm.weight", M4D_HIDDEN, &L->attn_norm },
			{ "ffn_norm.weight", M4D_HIDDEN, &L->ffn_norm },
			{ "attention.wq.weight", (uint64_t)M4D_Q_WIDTH * M4D_HIDDEN, &L->wq },
			{ "attention.wkv_a.weight", (uint64_t)M4D_SLOT * M4D_HIDDEN, &L->wkv_a },
			{ "attention.kv_a_norm.weight", M4D_LATENT, &L->kv_a_norm },
			{ "attention.uk.weight", (uint64_t)M4D_HEADS * M4D_LATENT * M4D_NOPE, &L->uk },
			{ "attention.uv.weight", (uint64_t)M4D_HEADS * M4D_V_DIM * M4D_LATENT, &L->uv },
			{ "attention.wo.weight", (uint64_t)M4D_HIDDEN * M4D_Q_WIDTH, &L->wo },
			{ "feed_forward.w1.weight", (uint64_t)M4D_MLP * M4D_HIDDEN, &L->w1 },
			{ "feed_forward.w2.weight", (uint64_t)M4D_HIDDEN * M4D_MLP, &L->w2 },
			{ "feed_forward.w3.weight", (uint64_t)M4D_MLP * M4D_HIDDEN, &L->w3 },
		};
		s = DsparkLoadPrefixedBf16Table(
			st->pack, doc, base, "mistral4 dspark", "layers.%u.%s", l,
			sp, 11u);
	}
	return s;
}

static SparkStatus MtlLoadWeights(M4dState *st, const char *path)
{
	SparkJsonDocument doc;
	uint64_t base = 0u;
	memset(&doc, 0, sizeof(doc));
	SparkStatus s = DsparkLoadManifest(path, &doc, &base);
	if (s == SPARK_STATUS_OK) {
		s = MtlCheckShape(st, &doc);
	}
	if (s == SPARK_STATUS_OK) {
		const void *inv = 0;
		s = DsparkTensorBytes(
			st->pack, &doc, base, "mistral4 dspark", "lerope_inv_freq",
			(uint64_t)(M4D_ROPE / 2u) * sizeof(float), &inv);
		st->inv_freq = (const float *)inv;
	}
	if (s == SPARK_STATUS_OK) {
		const DsparkBf16Spec top[] = {
			{ "target.embed", (uint64_t)M4D_VOCAB * M4D_HIDDEN, &st->embed },
			{ "target.head", (uint64_t)M4D_VOCAB * M4D_HIDDEN, &st->head },
			{ "backbone.target_projection.weight", (uint64_t)M4D_HIDDEN * M4D_TAP_WIDTH, &st->target_proj },
			{ "backbone.target_norm.weight", M4D_HIDDEN, &st->target_norm },
			{ "backbone.mask_embedding", (uint64_t)(M4D_BLOCK - 1u) * M4D_HIDDEN, &st->mask_emb },
			{ "backbone.final_norm.weight", M4D_HIDDEN, &st->final_norm },
			{ "head.embedding.weight", (uint64_t)M4D_VOCAB * M4D_MARKOV, &st->rnn_emb },
			{ "head.joint_proj.weight", (uint64_t)M4D_RNN_OUT * M4D_RNN_IN, &st->rnn_proj_w },
			{ "head.joint_proj.bias", M4D_RNN_OUT, &st->rnn_proj_b },
			{ "head.output.weight", (uint64_t)M4D_VOCAB * M4D_MARKOV, &st->rnn_out },
		};
		s = DsparkLoadBf16Table(
			st->pack, &doc, base, "mistral4 dspark", top, 10u);
	}
	if (s == SPARK_STATUS_OK) {
		s = MtlLoadLayers(st, &doc, base);
	}
	SparkJsonDocumentDestroy(&doc);
	return s;
}

static SparkStatus MtlInit(void *o, const SparkDrafterModuleLane *lane)
{
	M4dState *st = (M4dState *)o;
	int32_t mps = 0;
	SparkStatus s;
	M4T(MtlLoadWeights(st, lane->pack_path));
	if (!DsparkRingPoolInit(&st->ring, M4D_WINDOW, M4D_SEQ_MAX, lane->context_bytes, M4D_RING_ELEMS, &st->rings) ||
			SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS ||
			!MtlSyncBuffers(st, true)) {
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	st->multiprocessors = (uint32_t)mps;
	return SparkDrafterTopkBf16Alloc(&st->topk_ws, M4D_BLOCK);
}

static uint32_t MtlCap(const void *o)
{
	return ((const M4dState *)o)->ring.capacity;
}

static SparkStatus MtlOpen(const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind)
{
	M4dState *st = m4d_alloc_state();
	return DsparkDrafterOpen(
		lane, M4D_RING_BYTES,
		"lane %s context cap is below one Mistral Large 4 DSpark ring window",
		"lane %s: the pack %s is not a Mistral Large 4 DSpark pack this module reads",
		true, state_out, bind, st,
		st != 0 ? &st->pack : 0, st != 0 ? &st->stream : 0,
		MtlClose, MtlInit, MtlCap);
}

static SparkStatus MtlIngestStep(M4dState *st, uint32_t part)
{
	SparkStatus s;
	if (SparkGpuMemcpyAsync(st->ingest_ring_ptr, st->host_ingest_ring_ptr, sizeof(uint64_t),
			SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS) {
		return SPARK_STATUS_IO_ERROR;
	}
	M4T(DsparkGemm(st->target_proj, st->taps, st->main_raw, part, M4D_TAP_WIDTH, M4D_HIDDEN,
		st->multiprocessors, st->stream));
	M4G(DsparkLaunchRmsBf16(false, st->main_raw, st->target_norm, st->main_norm, part, M4D_HIDDEN,
		st->epsilon, st->stream));
	for (uint32_t l = 0u; l < M4D_LAYERS; ++l) {
		const M4dLayer *L = &st->layers[l];
		M4T(DsparkGemm(L->wkv_a, st->main_norm, st->kv_raw, part, M4D_HIDDEN, M4D_SLOT, st->multiprocessors, st->stream));
		M4G(DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_kv_ring_store_256, part, 1u, DSPARK_THREADS, 0u, st->stream,
			DA_P(st->kv_raw), DA_P(L->kv_a_norm), DA_P(st->inv_freq), DA_P(st->positions),
			DA_P(st->ingest_ring_ptr), DA_P(0), DA_U64((uint64_t)l * M4D_LAYER_RING),
			DA_U32(part), DA_U32(M4D_WINDOW), DA_U32(1u), DA_F32(st->epsilon)));
	}
	M4G(SparkGpuGetLastError());
	return SPARK_STATUS_OK;
}

static SparkStatus MtlIngestRows(DsparkRingSequence *seq, uint32_t part, void *ctx)
{
	M4dState *st = (M4dState *)ctx;
	*st->host_ingest_ring_ptr = (uint64_t)(uintptr_t)seq->cache;
	return DsparkSettle(st->stream, MtlIngestStep(st, part));
}

static SparkStatus MtlIngest(void *o, const SparkTapStreamReaderFrame *fr)
{
	M4dState *st = (M4dState *)o;
	return DsparkRingIngestFrame(
		&st->ring, M4D_TAPS, M4D_HIDDEN, M4D_INGEST_ROWS, fr,
		st->host_taps, st->host_positions, st->taps, st->positions,
		st->stream, &st->frames, &st->rows, MtlIngestRows, st);
}

static SparkStatus MtlCopySlots(
	DsparkRingSequence *dst, const DsparkRingSequence *src, uint32_t slot, uint32_t count, void *ctx)
{
	M4dState *st = (M4dState *)ctx;
	const size_t bytes = (size_t)count * M4D_SLOT * sizeof(uint16_t);
	for (uint32_t l = 0u; l < M4D_LAYERS; ++l) {
		const uint64_t off = (uint64_t)l * M4D_LAYER_RING + (uint64_t)slot * M4D_SLOT;
		if (SparkGpuMemcpyAsync(
				dst->cache + off, src->cache + off, bytes,
				SPARK_GPU_COPY_DEVICE_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus MtlAttnPrep(M4dState *st, const M4dLayer *L, uint64_t loff)
{
	SparkGpuStream sm = st->stream;
	M4dDraft *d = st->draft;
	SparkStatus s;
	M4G(DsparkLaunchRmsBf16(false, st->x, L->attn_norm, st->normed, M4D_BLOCK, M4D_HIDDEN, st->epsilon, sm));
	M4T(DsparkGemm(L->wq, st->normed, st->q_raw, M4D_BLOCK, M4D_HIDDEN, M4D_Q_WIDTH, st->multiprocessors, sm));
	M4T(DsparkGemm(L->wkv_a, st->normed, st->kv_raw, M4D_BLOCK, M4D_HIDDEN, M4D_SLOT, st->multiprocessors, sm));
	M4G(DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_kv_ring_store_256, M4D_BLOCK, 1u, DSPARK_THREADS, 0u, sm,
		DA_P(st->kv_raw), DA_P(L->kv_a_norm), DA_P(st->inv_freq), DA_P(&d->positions[0]),
		DA_P(&d->ring), DA_P(&d->block_at), DA_U64(loff), DA_U32(M4D_BLOCK),
		DA_U32(M4D_WINDOW), DA_U32(0u), DA_F32(st->epsilon)));
	return SPARK_STATUS_OK;
}

static SparkStatus MtlReplayAttn(M4dState *st, const M4dLayer *L, uint64_t loff)
{
	SparkGpuStream sm = st->stream;
	M4dDraft *d = st->draft;
	SparkStatus s;
	M4T(MtlAttnPrep(st, L, loff));
	M4G(DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_head_proj_128, M4D_LATENT / 4u, M4D_HEADS, 128u, 0u, sm,
		DA_P(st->q_raw), DA_P(L->uk), DA_P(st->q_abs), DA_U32(M4D_BLOCK), DA_U32(M4D_HEADS),
		DA_U32(M4D_NOPE), DA_U32(M4D_LATENT), DA_U32(M4D_HEAD_DIM), DA_U32(M4D_SLOT)));
	M4G(DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_q_rope_32, M4D_HEADS, M4D_BLOCK, 32u, 0u, sm,
		DA_P(st->q_raw), DA_P(st->q_abs), DA_P(st->inv_freq), DA_P(&d->positions[0]),
		DA_U32(M4D_BLOCK), DA_U32(M4D_HEADS)));
	M4G(DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_mla_attn_256, M4D_HEADS, M4D_BLOCK, DSPARK_THREADS, 0u, sm,
		DA_P(st->q_abs), DA_P(&d->ring), DA_P(&d->start), DA_P(&d->block_at),
		DA_P(&d->masked), DA_P(&d->valid[0]), DA_P(st->attn_lat), DA_U64(loff),
		DA_U32(M4D_BLOCK), DA_U32(M4D_HEADS), DA_F32(M4D_ATTN_SCALE)));
	M4G(DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_head_proj_128, M4D_V_DIM / 4u, M4D_HEADS, 128u, 0u, sm,
		DA_P(st->attn_lat), DA_P(L->uv), DA_P(st->attn_v), DA_U32(M4D_BLOCK), DA_U32(M4D_HEADS),
		DA_U32(M4D_LATENT), DA_U32(M4D_V_DIM), DA_U32(M4D_LATENT), DA_U32(M4D_V_DIM)));
	return DsparkGemm(L->wo, st->attn_v, st->proj, M4D_BLOCK, M4D_Q_WIDTH, M4D_HIDDEN, st->multiprocessors, sm);
}

static SparkStatus MtlReplayFfn(M4dState *st, const M4dLayer *L)
{
	SparkGpuStream sm = st->stream;
	SparkStatus s;
	M4G(DsparkLaunchResidualRmsBf16(
		false, st->x, st->proj, L->ffn_norm, st->x, st->normed, M4D_BLOCK, M4D_HIDDEN, st->epsilon, sm));
	M4T(DsparkGemm(L->w1, st->normed, st->gate, M4D_BLOCK, M4D_HIDDEN, M4D_MLP, st->multiprocessors, sm));
	M4T(DsparkGemm(L->w3, st->normed, st->up, M4D_BLOCK, M4D_HIDDEN, M4D_MLP, st->multiprocessors, sm));
	M4G(DsparkLaunchSwiglu(
		st->gate, st->up, st->act, (M4D_BLOCK * M4D_MLP + DSPARK_THREADS - 1u) / DSPARK_THREADS, M4D_BLOCK * M4D_MLP, sm));
	M4T(DsparkGemm(L->w2, st->act, st->proj, M4D_BLOCK, M4D_MLP, M4D_HIDDEN, st->multiprocessors, sm));
	M4G(DsparkLaunchResidual(
		st->x, st->proj, st->x, (M4D_BLOCK * M4D_HIDDEN + DSPARK_THREADS - 1u) / DSPARK_THREADS,
			M4D_BLOCK * M4D_HIDDEN, sm));
	return SPARK_STATUS_OK;
}

static SparkStatus MtlReplayRnnStep(M4dState *st, uint32_t step)
{
	SparkGpuStream sm = st->stream;
	M4dDraft *d = st->draft;
	M4dPicks *pk = st->picks;
	SparkStatus s;
	M4G(DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_rnn_concat_256, 1u, 1u, DSPARK_THREADS, 0u, sm,
		DA_P(st->rnn_state), DA_P(st->rnn_emb), DA_P(st->normed), DA_P(&d->anchor),
		DA_P(pk->tokens), DA_P(st->rnn_z), DA_U32(step), DA_U32(M4D_HIDDEN), DA_U32(M4D_MARKOV)));
	M4T(DsparkGemmF32(st->rnn_proj_w, st->rnn_z, st->rnn_proj_f32, 1u, M4D_RNN_IN, M4D_RNN_OUT,
		st->multiprocessors, sm));
	M4G(DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_rnn_update_256, M4D_MARKOV / DSPARK_THREADS, 1u, DSPARK_THREADS, 0u, sm,
		DA_P(st->rnn_proj_f32), DA_P(st->rnn_proj_b), DA_P(st->rnn_state),
		DA_P(st->rnn_vec), DA_U32(step), DA_U32(M4D_MARKOV)));
	M4G(DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_markov_row_256, M4D_CANDS / DSPARK_WARPS, 1u, DSPARK_THREADS, 0u, sm,
		DA_P(st->cands), DA_P(st->logits), DA_P(st->rnn_vec), DA_P(st->rnn_out), DA_P(st->mrow),
		DA_U32(step), DA_U32(M4D_VOCAB), DA_U32(M4D_MARKOV), DA_U32(M4D_CANDS), DA_F32(st->softcap)));
	M4G(DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_pick_256, 1u, 1u, DSPARK_THREADS, 0u, sm,
		DA_P(st->mrow), DA_P(st->cands), DA_P(&d->inverse_temperature), DA_P(pk->tokens),
		DA_P(pk->scores), DA_P(pk->alt_tokens), DA_P(pk->alt_scores), DA_U32(step), DA_U32(M4D_CANDS)));
	return SPARK_STATUS_OK;
}

static SparkStatus MtlReplay(void *ctx)
{
	M4dState *st = (M4dState *)ctx;
	SparkGpuStream sm = st->stream;
	SparkStatus s;
	if (SparkGpuMemcpyAsync(st->draft, st->host_draft, sizeof(*st->draft), SPARK_GPU_COPY_HOST_TO_DEVICE,
		sm) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	M4G(DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_embed_256, M4D_BLOCK, 1u, DSPARK_THREADS, 0u, sm,
		DA_P(st->embed), DA_P(st->mask_emb), DA_P(&st->draft->anchor), DA_P(st->x), DA_U32(M4D_BLOCK), DA_U32(M4D_HIDDEN)));
	for (uint32_t l = 0u; l < M4D_LAYERS; ++l) {
		M4T(MtlReplayAttn(st, &st->layers[l], (uint64_t)l * M4D_LAYER_RING));
		M4T(MtlReplayFfn(st, &st->layers[l]));
	}
	M4G(DsparkLaunchRmsBf16(false, st->x, st->final_norm, st->normed, M4D_BLOCK, M4D_HIDDEN, st->epsilon, sm));
	M4T(DsparkGemm(st->head, st->normed, st->logits, M4D_BLOCK, M4D_HIDDEN, M4D_VOCAB, st->multiprocessors, sm));
	M4T(SparkDrafterTopkBf16Launch(st->logits, M4D_BLOCK, M4D_VOCAB, M4D_CANDS, &st->topk_ws, st->cands, sm));
	for (uint32_t step = 0u; step < M4D_BLOCK; ++step) {
		M4T(MtlReplayRnnStep(st, step));
	}
	if (SparkGpuMemcpyAsync(st->host_picks, st->picks, sizeof(*st->picks), SPARK_GPU_COPY_DEVICE_TO_HOST,
		sm) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static void MtlFillDraft(
	M4dDraft *hd, DsparkRingSequence *seq, const SparkDraftServerRequest *req, uint64_t checked)
{
	memset(hd, 0, sizeof(*hd));
	hd->ring = seq->cache;
	hd->anchor = req->anchor_token_id;
	hd->inverse_temperature = req->sampling.inverse_temperature;
	for (uint32_t i = 0u; i < M4D_BLOCK; ++i) {
		hd->positions[i] = (uint32_t)(req->position + i);
	}
	DsparkRingSpan(
		M4D_WINDOW, M4D_BLOCK, M4D_WINDOW, true, seq, checked, req->position,
		&hd->start, &hd->block_at, &hd->masked, hd->valid, sizeof(hd->valid));
}

static SparkStatus MtlPropose(
	void *o, const SparkDraftServerRequest *req, SparkDraftBridgeNode *nodes, uint32_t cap, uint32_t *count)
{
	M4dState *st = (M4dState *)o;
	DsparkRingSequence *seq = 0;
	SparkDraftProposePlan plan;
	const uint64_t first = req->position > M4D_WINDOW ? req->position - M4D_WINDOW : 0u;
	SparkStatus s = SparkDraftStageProposeRingBegin(
		&st->ring, req, first, M4D_BLOCK, cap, st->stream, MtlCopySlots, st, &seq, &plan, count);
	if (s != SPARK_STATUS_OK) {
		return s;
	}
	MtlFillDraft(st->host_draft, seq, req, plan.checked);
	s = SparkDrafterGraphRun(&st->graphs, st->stream, 1u, MtlReplay, st);
	s = DsparkSettle(st->stream, s);
	if (s != SPARK_STATUS_OK) {
		return s;
	}
	const M4dPicks *p = st->host_picks;
	*count = DsparkPackMarkovTree(
		req->anchor_token_id, plan.source, p->tokens, p->scores, p->alt_tokens, p->alt_scores,
		0, 0, 0, 0, 0u, 0u, plan.tree, plan.drafts, plan.requested, plan.limit, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

SPARK_DRAFT_STAGE_EXPORT(m4d, "mistral4-dspark", MtlOpen, MtlIngest, MtlPropose, MtlClose)
