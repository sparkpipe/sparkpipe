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

typedef struct M4dLayer
{
	const uint16_t *attn_norm, *ffn_norm, *wq, *wkv_a, *kv_a_norm, *uk, *uv, *wo, *w1, *w2, *w3;
} M4dLayer;

typedef struct M4dDraft
{
	const uint16_t *ring;
	uint32_t positions[M4D_BLOCK], anchor, start, block_at, masked;
	float inverse_temperature;
	uint8_t valid[M4D_WINDOW];
} M4dDraft;

typedef struct M4dPicks
{
	uint32_t tokens[M4D_BLOCK], alt_tokens[M4D_BLOCK];
	float scores[M4D_BLOCK], alt_scores[M4D_BLOCK];
} M4dPicks;

typedef struct M4dState
{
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

static SparkStatus M4dClose(void *o)
{
	M4dState *st = (M4dState *)o;
	if ( st == 0 ) return SPARK_STATUS_OK;
	SparkDrafterGraphCacheDestroy(&st->graphs);
	SparkDrafterTopkBf16Free(&st->topk_ws);
	DsparkRingPoolDestroy(&st->ring);
	void *const dev[] = {
		st->draft, st->picks, st->ingest_ring_ptr, st->taps, st->main_raw, st->main_norm, st->kv_raw, st->rings,
		st->positions, st->cands, st->x, st->normed, st->q_raw, st->q_abs, st->attn_lat, st->attn_v, st->proj,
		st->gate, st->up, st->act, st->logits, st->rnn_z, st->rnn_proj_f32, st->rnn_state, st->rnn_vec, st->mrow
	};
	void *const host[] = { st->host_draft, st->host_picks, st->host_ingest_ring_ptr, st->host_taps, st->host_positions };
	DsparkFreeDeviceBuffers(dev, (uint32_t)(sizeof(dev) / sizeof(dev[0])));
	DsparkFreeHostBuffers(host, (uint32_t)(sizeof(host) / sizeof(host[0])));
	if ( st->stream != 0 ) (void)SparkGpuStreamDestroy(st->stream);
	if ( st->pack != 0 ) (void)SparkWeightdLazyPackDestroy(st->pack);
	free(st);
	return SPARK_STATUS_OK;
}

static SparkStatus M4dLoadWeights(M4dState *st, const char *path)
{
	SparkJsonDocument doc;
	uint64_t base = 0u;
	memset(&doc, 0, sizeof(doc));
	SparkStatus s = DsparkLoadManifest(path, &doc, &base);
	if ( s == SPARK_STATUS_OK )
	{
		const int32_t cfg = DsparkMember(&doc, SparkJsonGetRootToken(&doc), "config");
		const int32_t ckpt = DsparkMember(&doc, cfg, "checkpoint_config");
		const DsparkExpectedU64 exp[] = {
			{ ckpt, "dim", M4D_HIDDEN }, { ckpt, "vocab_size", M4D_VOCAB }, { ckpt, "n_heads", M4D_HEADS },
			{ ckpt, "head_dim", M4D_HEAD_DIM }, { ckpt, "kv_lora_rank", M4D_LATENT }, { ckpt, "qk_nope_head_dim", M4D_NOPE },
			{ ckpt, "qk_rope_head_dim", M4D_ROPE }, { ckpt, "v_head_dim", M4D_V_DIM }, { ckpt, "hidden_dim", M4D_MLP },
			{ ckpt, "n_layers", M4D_LAYERS }, { ckpt, "depth", M4D_BLOCK }, { ckpt, "window", M4D_WINDOW },
			{ ckpt, "markov_rank", M4D_MARKOV }, { ckpt, "taps", M4D_TAPS },
		};
		s = DsparkCheckU64Table(&doc, "mistral4 dspark", exp, (uint32_t)(sizeof(exp) / sizeof(exp[0])));
		if ( s == SPARK_STATUS_OK ) s = DsparkGetFloatReq(&doc, ckpt, "norm_eps", &st->epsilon, true);
		st->softcap = DsparkGetFloatOpt(&doc, ckpt, "softcap", SPARK_MISTRAL4_MODEL_LOGIT_SOFTCAP);
	}
	if ( s == SPARK_STATUS_OK )
	{
		const void *inv = 0;
		s = DsparkTensorBytes(st->pack, &doc, base, "mistral4 dspark", "lerope_inv_freq", (uint64_t)(M4D_ROPE / 2u) * sizeof(float), &inv);
		st->inv_freq = (const float *)inv;
	}
	if ( s == SPARK_STATUS_OK )
	{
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
		s = DsparkLoadBf16Table(st->pack, &doc, base, "mistral4 dspark", top, (uint32_t)(sizeof(top) / sizeof(top[0])));
	}
	for ( uint32_t l = 0u; l < M4D_LAYERS && s == SPARK_STATUS_OK; ++l )
	{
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
		s = DsparkLoadPrefixedBf16Table(st->pack, &doc, base, "mistral4 dspark", "layers.%u.%s", l, sp, (uint32_t)(sizeof(sp) / sizeof(sp[0])));
	}
	SparkJsonDocumentDestroy(&doc);
	return s;
}

static SparkStatus M4dInit(void *o, const SparkDrafterModuleLane *lane)
{
	M4dState *st = (M4dState *)o;
	int mps = 0;
	SparkStatus s = M4dLoadWeights(st, lane->pack_path);
	if ( s != SPARK_STATUS_OK ) return s;
	if ( !DsparkRingPoolInit(&st->ring, M4D_WINDOW, M4D_SEQ_MAX, lane->context_bytes, M4D_RING_ELEMS, &st->rings) ||
		SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS ||
		!DSPARK_HOST(st->host_draft, 1u) || !DSPARK_HOST(st->host_picks, 1u) || !DSPARK_HOST(st->host_ingest_ring_ptr, 1u) ||
		!DSPARK_HOST(st->host_taps, (size_t)M4D_INGEST_ROWS * M4D_TAP_WIDTH) || !DSPARK_HOST(st->host_positions, M4D_INGEST_ROWS) ||
		!DSPARK_DEVICE(st->draft, 1u) || !DSPARK_DEVICE(st->picks, 1u) || !DSPARK_DEVICE(st->ingest_ring_ptr, 1u) ||
		!DSPARK_DEVICE(st->taps, (uint64_t)M4D_INGEST_ROWS * M4D_TAP_WIDTH) || !DSPARK_DEVICE(st->positions, M4D_INGEST_ROWS) ||
		!DSPARK_DEVICE(st->main_raw, (uint64_t)M4D_INGEST_ROWS * M4D_HIDDEN) || !DSPARK_DEVICE(st->main_norm, (uint64_t)M4D_INGEST_ROWS * M4D_HIDDEN) ||
		!DSPARK_DEVICE(st->kv_raw, (uint64_t)M4D_INGEST_ROWS * M4D_SLOT) || !DSPARK_DEVICE(st->cands, (uint64_t)M4D_BLOCK * M4D_CANDS) ||
		!DSPARK_DEVICE(st->x, (uint64_t)M4D_BLOCK * M4D_HIDDEN) || !DSPARK_DEVICE(st->normed, (uint64_t)M4D_BLOCK * M4D_HIDDEN) ||
		!DSPARK_DEVICE(st->q_raw, (uint64_t)M4D_BLOCK * M4D_Q_WIDTH) || !DSPARK_DEVICE(st->q_abs, (uint64_t)M4D_BLOCK * M4D_HEADS * M4D_SLOT) ||
		!DSPARK_DEVICE(st->attn_lat, (uint64_t)M4D_BLOCK * M4D_HEADS * M4D_LATENT) || !DSPARK_DEVICE(st->attn_v, (uint64_t)M4D_BLOCK * M4D_Q_WIDTH) ||
		!DSPARK_DEVICE(st->proj, (uint64_t)M4D_BLOCK * M4D_HIDDEN) || !DSPARK_DEVICE(st->gate, (uint64_t)M4D_BLOCK * M4D_MLP) ||
		!DSPARK_DEVICE(st->up, (uint64_t)M4D_BLOCK * M4D_MLP) || !DSPARK_DEVICE(st->act, (uint64_t)M4D_BLOCK * M4D_MLP) ||
		!DSPARK_DEVICE(st->logits, (uint64_t)M4D_BLOCK * M4D_VOCAB) || !DSPARK_DEVICE(st->rnn_z, M4D_RNN_IN) ||
		!DSPARK_DEVICE(st->rnn_proj_f32, M4D_RNN_OUT) || !DSPARK_DEVICE(st->rnn_state, M4D_MARKOV) ||
		!DSPARK_DEVICE(st->rnn_vec, M4D_MARKOV) || !DSPARK_DEVICE(st->mrow, M4D_CANDS) )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	st->multiprocessors = (uint32_t)mps;
	return SparkDrafterTopkBf16Alloc(&st->topk_ws, M4D_BLOCK);
}

static uint32_t M4dCap(const void *o) { return ((const M4dState *)o)->ring.capacity; }

static SparkStatus M4dOpen(const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind)
{
	M4dState *st = (M4dState *)calloc(1u, sizeof(*st));
	return DsparkDrafterOpen(lane, M4D_RING_BYTES, "lane %s context cap is below one Mistral Large 4 DSpark ring window",
		"lane %s: the pack %s is not a Mistral Large 4 DSpark pack this module reads", true,
		state_out, bind, st, st != 0 ? &st->pack : 0, st != 0 ? &st->stream : 0, M4dClose, M4dInit, M4dCap);
}

static SparkStatus M4dIngestRows(DsparkRingSequence *seq, uint32_t part, void *ctx)
{
	M4dState *st = (M4dState *)ctx;
	*st->host_ingest_ring_ptr = (uint64_t)(uintptr_t)seq->cache;
	SparkStatus s = SparkGpuMemcpyAsync(st->ingest_ring_ptr, st->host_ingest_ring_ptr, sizeof(uint64_t), SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
	if ( s == SPARK_STATUS_OK ) s = DsparkGemm(st->target_proj, st->taps, st->main_raw, part, M4D_TAP_WIDTH, M4D_HIDDEN, st->multiprocessors, st->stream);
	if ( s == SPARK_STATUS_OK && DsparkLaunchRmsBf16(false, st->main_raw, st->target_norm, st->main_norm, part, M4D_HIDDEN, st->epsilon, st->stream) != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t l = 0u; l < M4D_LAYERS && s == SPARK_STATUS_OK; ++l )
	{
		const M4dLayer *L = &st->layers[l];
		s = DsparkGemm(L->wkv_a, st->main_norm, st->kv_raw, part, M4D_HIDDEN, M4D_SLOT, st->multiprocessors, st->stream);
		if ( s == SPARK_STATUS_OK && DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_kv_ring_store_256, part, 1u, DSPARK_THREADS, 0u, st->stream,
				DA_P(st->kv_raw), DA_P(L->kv_a_norm), DA_P(st->inv_freq), DA_P(st->positions), DA_P(st->ingest_ring_ptr), DA_P(0),
				DA_U64((uint64_t)l * M4D_LAYER_RING), DA_U32(part), DA_U32(M4D_WINDOW), DA_U32(1u), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( s == SPARK_STATUS_OK && SparkGpuGetLastError() != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	return DsparkSettle(st->stream, s);
}

static SparkStatus M4dIngest(void *o, const SparkTapStreamReaderFrame *fr)
{
	M4dState *st = (M4dState *)o;
	return DsparkRingIngestFrame(&st->ring, M4D_TAPS, M4D_HIDDEN, M4D_INGEST_ROWS, fr,
		st->host_taps, st->host_positions, st->taps, st->positions, st->stream, &st->frames, &st->rows, M4dIngestRows, st);
}

static SparkStatus M4dCopySlots(DsparkRingSequence *dst, const DsparkRingSequence *src, uint32_t slot, uint32_t count, void *ctx)
{
	M4dState *st = (M4dState *)ctx;
	const size_t bytes = (size_t)count * M4D_SLOT * sizeof(uint16_t);
	for ( uint32_t l = 0u; l < M4D_LAYERS; ++l )
	{
		const uint64_t off = (uint64_t)l * M4D_LAYER_RING + (uint64_t)slot * M4D_SLOT;
		if ( SparkGpuMemcpyAsync(dst->cache + off, src->cache + off, bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus M4dReplay(void *ctx)
{
	M4dState *st = (M4dState *)ctx;
	SparkGpuStream sm = st->stream;
	M4dDraft *d = st->draft;
	M4dPicks *pk = st->picks;
	SparkStatus s;
	if ( SparkGpuMemcpyAsync(d, st->host_draft, sizeof(*d), SPARK_GPU_COPY_HOST_TO_DEVICE, sm) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_embed_256, M4D_BLOCK, 1u, DSPARK_THREADS, 0u, sm,
			DA_P(st->embed), DA_P(st->mask_emb), DA_P(&d->anchor), DA_P(st->x), DA_U32(M4D_BLOCK), DA_U32(M4D_HIDDEN)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t l = 0u; l < M4D_LAYERS; ++l )
	{
		const M4dLayer *L = &st->layers[l];
		const uint64_t loff = (uint64_t)l * M4D_LAYER_RING;
		if ( DsparkLaunchRmsBf16(false, st->x, L->attn_norm, st->normed, M4D_BLOCK, M4D_HIDDEN, st->epsilon, sm) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (s = DsparkGemm(L->wq, st->normed, st->q_raw, M4D_BLOCK, M4D_HIDDEN, M4D_Q_WIDTH, st->multiprocessors, sm)) != SPARK_STATUS_OK ||
			(s = DsparkGemm(L->wkv_a, st->normed, st->kv_raw, M4D_BLOCK, M4D_HIDDEN, M4D_SLOT, st->multiprocessors, sm)) != SPARK_STATUS_OK )
			return s;
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_kv_ring_store_256, M4D_BLOCK, 1u, DSPARK_THREADS, 0u, sm,
				DA_P(st->kv_raw), DA_P(L->kv_a_norm), DA_P(st->inv_freq), DA_P(&d->positions[0]), DA_P(&d->ring), DA_P(&d->block_at),
				DA_U64(loff), DA_U32(M4D_BLOCK), DA_U32(M4D_WINDOW), DA_U32(0u), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS ||
			DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_head_proj_128, M4D_LATENT / 4u, M4D_HEADS, 128u, 0u, sm,
				DA_P(st->q_raw), DA_P(L->uk), DA_P(st->q_abs), DA_U32(M4D_BLOCK), DA_U32(M4D_HEADS), DA_U32(M4D_NOPE), DA_U32(M4D_LATENT), DA_U32(M4D_HEAD_DIM), DA_U32(M4D_SLOT)) != SPARK_GPU_SUCCESS ||
			DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_q_rope_32, M4D_HEADS, M4D_BLOCK, 32u, 0u, sm,
				DA_P(st->q_raw), DA_P(st->q_abs), DA_P(st->inv_freq), DA_P(&d->positions[0]), DA_U32(M4D_BLOCK), DA_U32(M4D_HEADS)) != SPARK_GPU_SUCCESS ||
			DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_mla_attn_256, M4D_HEADS, M4D_BLOCK, DSPARK_THREADS, 0u, sm,
				DA_P(st->q_abs), DA_P(&d->ring), DA_P(&d->start), DA_P(&d->block_at), DA_P(&d->masked), DA_P(&d->valid[0]), DA_P(st->attn_lat),
				DA_U64(loff), DA_U32(M4D_BLOCK), DA_U32(M4D_HEADS), DA_F32(M4D_ATTN_SCALE)) != SPARK_GPU_SUCCESS ||
			DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_head_proj_128, M4D_V_DIM / 4u, M4D_HEADS, 128u, 0u, sm,
				DA_P(st->attn_lat), DA_P(L->uv), DA_P(st->attn_v), DA_U32(M4D_BLOCK), DA_U32(M4D_HEADS), DA_U32(M4D_LATENT), DA_U32(M4D_V_DIM), DA_U32(M4D_LATENT), DA_U32(M4D_V_DIM)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (s = DsparkGemm(L->wo, st->attn_v, st->proj, M4D_BLOCK, M4D_Q_WIDTH, M4D_HIDDEN, st->multiprocessors, sm)) != SPARK_STATUS_OK )
			return s;
		if ( DsparkLaunchResidualRmsBf16(false, st->x, st->proj, L->ffn_norm, st->x, st->normed, M4D_BLOCK, M4D_HIDDEN, st->epsilon, sm) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (s = DsparkGemm(L->w1, st->normed, st->gate, M4D_BLOCK, M4D_HIDDEN, M4D_MLP, st->multiprocessors, sm)) != SPARK_STATUS_OK ||
			(s = DsparkGemm(L->w3, st->normed, st->up, M4D_BLOCK, M4D_HIDDEN, M4D_MLP, st->multiprocessors, sm)) != SPARK_STATUS_OK )
			return s;
		if ( DsparkLaunchSwiglu(st->gate, st->up, st->act, (M4D_BLOCK * M4D_MLP + DSPARK_THREADS - 1u) / DSPARK_THREADS, M4D_BLOCK * M4D_MLP, sm) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (s = DsparkGemm(L->w2, st->act, st->proj, M4D_BLOCK, M4D_MLP, M4D_HIDDEN, st->multiprocessors, sm)) != SPARK_STATUS_OK )
			return s;
		if ( DsparkLaunchResidual(st->x, st->proj, st->x, (M4D_BLOCK * M4D_HIDDEN + DSPARK_THREADS - 1u) / DSPARK_THREADS, M4D_BLOCK * M4D_HIDDEN, sm) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( DsparkLaunchRmsBf16(false, st->x, st->final_norm, st->normed, M4D_BLOCK, M4D_HIDDEN, st->epsilon, sm) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (s = DsparkGemm(st->head, st->normed, st->logits, M4D_BLOCK, M4D_HIDDEN, M4D_VOCAB, st->multiprocessors, sm)) != SPARK_STATUS_OK ||
		(s = SparkDrafterTopkBf16Launch(st->logits, M4D_BLOCK, M4D_VOCAB, M4D_CANDS, &st->topk_ws, st->cands, sm)) != SPARK_STATUS_OK )
		return s;
	for ( uint32_t step = 0u; step < M4D_BLOCK; ++step )
	{
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_rnn_concat_256, 1u, 1u, DSPARK_THREADS, 0u, sm,
				DA_P(st->rnn_state), DA_P(st->rnn_emb), DA_P(st->normed), DA_P(&d->anchor), DA_P(pk->tokens), DA_P(st->rnn_z),
				DA_U32(step), DA_U32(M4D_HIDDEN), DA_U32(M4D_MARKOV)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (s = DsparkGemmF32(st->rnn_proj_w, st->rnn_z, st->rnn_proj_f32, 1u, M4D_RNN_IN, M4D_RNN_OUT, st->multiprocessors, sm)) != SPARK_STATUS_OK )
			return s;
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_rnn_update_256, M4D_MARKOV / DSPARK_THREADS, 1u, DSPARK_THREADS, 0u, sm,
				DA_P(st->rnn_proj_f32), DA_P(st->rnn_proj_b), DA_P(st->rnn_state), DA_P(st->rnn_vec), DA_U32(step), DA_U32(M4D_MARKOV)) != SPARK_GPU_SUCCESS ||
			DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_markov_row_256, M4D_CANDS / DSPARK_WARPS, 1u, DSPARK_THREADS, 0u, sm,
				DA_P(st->cands), DA_P(st->logits), DA_P(st->rnn_vec), DA_P(st->rnn_out), DA_P(st->mrow),
				DA_U32(step), DA_U32(M4D_VOCAB), DA_U32(M4D_MARKOV), DA_U32(M4D_CANDS), DA_F32(st->softcap)) != SPARK_GPU_SUCCESS ||
			DSPARK_DRAFTERS(DRAFTERSSKL2_draft_m4_pick_256, 1u, 1u, DSPARK_THREADS, 0u, sm,
				DA_P(st->mrow), DA_P(st->cands), DA_P(&d->inverse_temperature), DA_P(pk->tokens), DA_P(pk->scores), DA_P(pk->alt_tokens), DA_P(pk->alt_scores),
				DA_U32(step), DA_U32(M4D_CANDS)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( SparkGpuMemcpyAsync(st->host_picks, pk, sizeof(*pk), SPARK_GPU_COPY_DEVICE_TO_HOST, sm) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus M4dPropose(void *o, const SparkDraftServerRequest *req, SparkDraftBridgeNode *nodes, uint32_t cap, uint32_t *count)
{
	M4dState *st = (M4dState *)o;
	DsparkRingSequence *seq = 0;
	SparkDraftProposePlan plan;
	const uint64_t first = req->position > M4D_WINDOW ? req->position - M4D_WINDOW : 0u;
	SparkStatus s = SparkDraftStageProposeRingBegin(&st->ring, req, first, M4D_BLOCK, cap, st->stream, M4dCopySlots, st, &seq, &plan, count);
	if ( s != SPARK_STATUS_OK ) return s;
	M4dDraft *hd = st->host_draft;
	memset(hd, 0, sizeof(*hd));
	hd->ring = seq->cache;
	hd->anchor = req->anchor_token_id;
	hd->inverse_temperature = req->sampling.inverse_temperature;
	for ( uint32_t i = 0u; i < M4D_BLOCK; ++i ) hd->positions[i] = (uint32_t)(req->position + i);
	DsparkRingSpan(M4D_WINDOW, M4D_BLOCK, M4D_WINDOW, true, seq, plan.checked, req->position, &hd->start, &hd->block_at, &hd->masked, hd->valid, sizeof(hd->valid));
	s = SparkDrafterGraphRun(&st->graphs, st->stream, 1u, M4dReplay, st);
	s = DsparkSettle(st->stream, s);
	if ( s != SPARK_STATUS_OK ) return s;
	const M4dPicks *p = st->host_picks;
	*count = DsparkPackMarkovTree(req->anchor_token_id, plan.source, p->tokens, p->scores, p->alt_tokens, p->alt_scores,
		0, 0, 0, 0, 0u, 0u, plan.tree, plan.drafts, plan.requested, plan.limit, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

SPARK_DRAFT_STAGE_EXPORT(m4d, "mistral4-dspark", M4dOpen, M4dIngest, M4dPropose, M4dClose)
