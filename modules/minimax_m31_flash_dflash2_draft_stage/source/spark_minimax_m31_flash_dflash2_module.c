#include "sparkpipe/spark_draft_slab_ext.h"
#include "skl2_minimax_m31_embedded.h"

#define MM3D_HIDDEN (48u * 128u)
#define MM3D_MLP (96u * 128u)
#define MM3D_LAYERS 5u
#define MM3D_HEADS 64u
#define MM3D_HEAD_DIM 128u
#define MM3D_Q_WIDTH (MM3D_HEADS * MM3D_HEAD_DIM)
#define MM3D_BLOCK 8u
#define MM3D_DRAFTS (MM3D_BLOCK - 1u)
#define MM3D_WINDOW_MAX 4096u
#define MM3D_VOCAB 200064u
#define MM3D_CONV_GROUP 16u
#define MM3D_CONV_GROUPS (MM3D_HIDDEN / MM3D_CONV_GROUP)
#define MM3D_CONV_TAPS 2u
#define MM3D_CONV_WIDTH (2u * MM3D_CONV_TAPS * MM3D_CONV_GROUPS)
#define MM3D_SELECTOR_RANK 256u
#define MM3D_TOP_K_MAX 32u
#define MM3D_BRANCH_LEN 4u
#define MM3D_INGEST_ROWS 256u
#define MM3D_SPLIT_KEYS 256u
#define MM3D_ATTN_THREADS (MM3D_BLOCK * DSPARK_WARP)
#define MM3D_SEQUENCES_MAX 256u
#define MM3D_TAPS_MAX 8u
#define MM3D_MIN_SEQ_BYTES ((uint64_t)2u * MM3D_LAYERS * 4u * (2048u + MM3D_BLOCK) * MM3D_HEAD_DIM * sizeof(uint16_t))

typedef struct Mm3DLayer
{
	const uint16_t *input_norm, *post_norm, *attn_conv_base, *attn_conv_proj, *q, *k, *v, *o, *q_norm, *k_norm;
	const uint16_t *mlp_conv_base, *mlp_conv_proj, *gate, *up, *down;
} Mm3DLayer;

DSPARK_GRID_DRAFT_STRUCT(Mm3DDraft, MM3D_BLOCK, MM3D_WINDOW_MAX);
DSPARK_GRID_PICKS_STRUCT(Mm3DPicks, MM3D_DRAFTS, MM3D_BRANCH_LEN);

typedef struct Mm3DForward
{
	Mm3DDraft *host_draft, *draft;
	Mm3DPicks *host_picks, *picks;
	float *hidden, *partials, *unary, *tail, *edges;
	uint16_t *x, *conv_coeff, *prepared, *q, *q_roped, *k, *v, *attended, *projected;
	uint16_t *gate, *up, *act, *mlp, *y, *logits, *sel_hidden;
	SparkDrafterTopkBf16Workspace topk_ws;
	uint32_t *candidates;
} Mm3DForward;

typedef struct Mm3DState
{
	SparkWeightdLazyPack *pack;
	SparkGpuStream stream;
	uint32_t multiprocessors, mask_token, taps_count, tap_width, kv_heads, kv_width, q_groups;
	uint32_t rotary_dim, window, sliding, columns, splits_max, top_k, use_gemma, use_swigluoai;
	uint64_t layer_kv, sequence_elements;
	float epsilon, softmax_scale, act_alpha, act_limit, *rope_inverse, *features_raw;
	const uint16_t *fc, *hidden_norm, *norm, *embed, *head, *selector_hidden, *predecessors, *successors;
	Mm3DLayer layers[MM3D_LAYERS];
	Mm3DForward forward;
	SparkDrafterGraphCache graphs;
	uint8_t *host_slab, *dev_slab;
	uint16_t *host_taps, *taps, *features, *keys_raw, *values_raw, *caches;
	uint32_t *host_positions, *positions;
	DsparkRingPool ring;
	uint64_t frames, rows;
} Mm3DState;

typedef struct Mm3DReplayCtx
{
	Mm3DState *state;
	uint32_t splits;
} Mm3DReplayCtx;

static bool Mm3DValidDims(const Mm3DState *st)
{
	if ( st->kv_heads == 0u || st->sliding == 0u || st->top_k == 0u )
		return false;
	return (MM3D_HEADS % st->kv_heads) == 0u && ((MM3D_HEADS / st->kv_heads) % 4u) == 0u;
}

static SparkStatus Mm3DReadRope(Mm3DState *st, const SparkJsonDocument *doc, int32_t ckpt, int32_t rope)
{
	const int32_t ro = rope >= 0 ? rope : ckpt;
	const float prf = DsparkGetFloatOpt(doc, ro, "partial_rotary_factor",
		DsparkGetFloatOpt(doc, ckpt, "partial_rotary_factor", 1.0f));
	const float theta = DsparkGetFloatOpt(doc, ro, "rope_theta", DsparkGetFloatOpt(doc, ckpt, "rope_theta", 0.0f));
	if ( !isfinite(st->act_alpha) || !isfinite(st->act_limit) || st->act_limit <= 0.0f )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( !isfinite(prf) || prf <= 0.0f || prf > 1.0f )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( !isfinite(theta) || theta <= 0.0f )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	st->rotary_dim = (uint32_t)(prf * (float)MM3D_HEAD_DIM + 0.5f);
	if ( st->rotary_dim == 0u || st->rotary_dim > MM3D_HEAD_DIM || (st->rotary_dim & 1u) != 0u )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	st->softmax_scale = (float)(1.0 / sqrt((double)MM3D_HEAD_DIM));
	if ( !DSPARK_DEVICE(st->rope_inverse, st->rotary_dim / 2u) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return DsparkUploadRopeTable(st->rope_inverse, st->rotary_dim / 2u, st->rotary_dim, theta, st->stream);
}

static SparkStatus Mm3DFinishCfg(Mm3DState *st, const SparkJsonDocument *doc, int32_t ckpt, int32_t rope)
{
	if ( !Mm3DValidDims(st) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	st->kv_width = st->kv_heads * MM3D_HEAD_DIM;
	st->q_groups = (MM3D_HEADS / st->kv_heads) / 4u;
	st->window = st->sliding;
	st->columns = st->window + MM3D_BLOCK;
	st->splits_max = (st->window + MM3D_SPLIT_KEYS - 1u) / MM3D_SPLIT_KEYS;
	st->layer_kv = (uint64_t)st->kv_heads * st->columns * MM3D_HEAD_DIM;
	st->sequence_elements = 2u * MM3D_LAYERS * st->layer_kv;
	bool gemma_flag = false;
	const int32_t gemma_tok = DsparkMember(doc, ckpt, "use_gemma_norm");
	if ( gemma_tok >= 0 && SparkJsonGetBoolean(doc, gemma_tok, &gemma_flag) == SPARK_STATUS_OK )
		st->use_gemma = gemma_flag ? 1u : 0u;
	const int32_t act_tok = DsparkMember(doc, ckpt, "hidden_act");
	st->use_swigluoai = (act_tok >= 0 && SparkJsonStringEquals(doc, act_tok, "swigluoai")) ? 1u : 0u;
	st->act_alpha = DsparkGetFloatOpt(doc, ckpt, "swigluoai_alpha", 1.702f);
	st->act_limit = DsparkGetFloatOpt(doc, ckpt, "swigluoai_limit", 7.0f);
	return Mm3DReadRope(st, doc, ckpt, rope);
}

static SparkStatus Mm3DReadConfig(Mm3DState *st, const SparkJsonDocument *doc)
{
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config");
	const int32_t ckpt = DsparkMember(doc, cfg, "checkpoint_config");
	const int32_t dflash = DsparkMember(doc, ckpt, "dflash_config");
	const int32_t rope = DsparkMember(doc, ckpt, "rope_parameters");
	const DsparkExpectedU64 exp[] = {
		{ ckpt, "hidden_size", MM3D_HIDDEN }, { ckpt, "intermediate_size", MM3D_MLP },
		{ ckpt, "num_hidden_layers", MM3D_LAYERS }, { ckpt, "num_attention_heads", MM3D_HEADS },
		{ ckpt, "head_dim", MM3D_HEAD_DIM }, { ckpt, "vocab_size", MM3D_VOCAB },
		{ dflash, "block_size", MM3D_BLOCK }, { dflash, "conv_group_size", MM3D_CONV_GROUP },
		{ dflash, "conv_kernel_size", MM3D_CONV_TAPS }, { dflash, "selector_rank", MM3D_SELECTOR_RANK }
	};
	const DsparkExpectedBool fl[] = { { ckpt, "is_causal", false } };
	SparkStatus s = DsparkCheckU64Table(doc, "minimax m31 flash dflash2", exp, 10u);
	if ( s == SPARK_STATUS_OK && DsparkMember(doc, ckpt, "is_causal") >= 0 )
		s = DsparkCheckBoolTable(doc, "minimax m31 flash dflash2", fl, 1u);
	if ( s != SPARK_STATUS_OK )
		return s;
	const int32_t tid_tok = DsparkMember(doc, dflash, "target_layer_ids");
	st->taps_count = tid_tok >= 0 ? SparkJsonGetArrayElementCount(doc, tid_tok) : 0u;
	if ( st->taps_count == 0u || st->taps_count > MM3D_TAPS_MAX )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	st->tap_width = st->taps_count * MM3D_HIDDEN;
	s = DsparkGetU32Bound(doc, ckpt, "num_key_value_heads", 17u, &st->kv_heads);
	if ( s == SPARK_STATUS_OK )
		s = DsparkGetU32Bound(doc, ckpt, "sliding_window", MM3D_WINDOW_MAX + 1u, &st->sliding);
	if ( s == SPARK_STATUS_OK )
		s = DsparkGetU32Bound(doc, dflash, "selector_top_k", MM3D_TOP_K_MAX + 1u, &st->top_k);
	if ( s == SPARK_STATUS_OK )
		s = DsparkGetU32Bound(doc, dflash, "mask_token_id", MM3D_VOCAB, &st->mask_token);
	if ( s == SPARK_STATUS_OK )
		s = DsparkGetFloatReq(doc, ckpt, "rms_norm_eps", &st->epsilon, true);
	return s == SPARK_STATUS_OK ? Mm3DFinishCfg(st, doc, ckpt, rope) : s;
}

static SparkStatus Mm3DLoadLayers(Mm3DState *st, const SparkJsonDocument *doc, uint64_t base)
{
	SparkStatus s = SPARK_STATUS_OK;
	const uint64_t cb = (uint64_t)2u * MM3D_CONV_TAPS * MM3D_HIDDEN;
	const uint64_t cp = (uint64_t)MM3D_CONV_WIDTH * MM3D_HIDDEN;
	for ( uint32_t l = 0u; l < MM3D_LAYERS && s == SPARK_STATUS_OK; l++ )
	{
		Mm3DLayer *w = &st->layers[l];
		const DsparkBf16Spec ts[] = {
			{ "input_layernorm.weight", MM3D_HIDDEN, &w->input_norm },
			{ "post_attention_layernorm.weight", MM3D_HIDDEN, &w->post_norm },
			{ "attention_conv.base_kernel", cb, &w->attn_conv_base },
			{ "attention_conv.kernel_projection.weight", cp, &w->attn_conv_proj },
			{ "self_attn.q_proj.weight", (uint64_t)MM3D_Q_WIDTH * MM3D_HIDDEN, &w->q },
			{ "self_attn.k_proj.weight", (uint64_t)st->kv_width * MM3D_HIDDEN, &w->k },
			{ "self_attn.v_proj.weight", (uint64_t)st->kv_width * MM3D_HIDDEN, &w->v },
			{ "self_attn.o_proj.weight", (uint64_t)MM3D_HIDDEN * MM3D_Q_WIDTH, &w->o },
			{ "self_attn.q_norm.weight", MM3D_HEAD_DIM, &w->q_norm },
			{ "self_attn.k_norm.weight", MM3D_HEAD_DIM, &w->k_norm },
			{ "mlp_conv.base_kernel", cb, &w->mlp_conv_base },
			{ "mlp_conv.kernel_projection.weight", cp, &w->mlp_conv_proj },
			{ "mlp.gate_proj.weight", (uint64_t)MM3D_MLP * MM3D_HIDDEN, &w->gate },
			{ "mlp.up_proj.weight", (uint64_t)MM3D_MLP * MM3D_HIDDEN, &w->up },
			{ "mlp.down_proj.weight", (uint64_t)MM3D_HIDDEN * MM3D_MLP, &w->down }
		};
		s = DsparkLoadPrefixedBf16Table(st->pack, doc, base, "minimax m31 flash dflash2", "layers.%u.%s", l, ts, 15u);
	}
	return s;
}

static SparkStatus Mm3DShapeCb(void *raw, const SparkJsonDocument *doc)
{
	return Mm3DReadConfig((Mm3DState *)raw, doc);
}

static SparkStatus Mm3DLoadBody(void *raw, const SparkJsonDocument *doc, uint64_t base)
{
	Mm3DState *st = (Mm3DState *)raw;
	const uint64_t sr = (uint64_t)MM3D_VOCAB * MM3D_SELECTOR_RANK;
	const DsparkBf16Spec plain[] = {
		{ "fc.weight", (uint64_t)MM3D_HIDDEN * st->tap_width, &st->fc },
		{ "hidden_norm.weight", MM3D_HIDDEN, &st->hidden_norm }, { "norm.weight", MM3D_HIDDEN, &st->norm },
		{ "target.embed", (uint64_t)MM3D_VOCAB * MM3D_HIDDEN, &st->embed },
		{ "target.head", (uint64_t)MM3D_VOCAB * MM3D_HIDDEN, &st->head },
		{ "candidate_selector.hidden_projection.weight",
			(uint64_t)MM3D_SELECTOR_RANK * MM3D_HIDDEN, &st->selector_hidden },
		{ "candidate_selector.predecessor_codebook", sr, &st->predecessors },
		{ "candidate_selector.successor_codebook", sr, &st->successors }
	};
	const SparkStatus s = DsparkLoadBf16Table(st->pack, doc, base, "minimax m31 flash dflash2", plain, 8u);
	return s == SPARK_STATUS_OK ? Mm3DLoadLayers(st, doc, base) : s;
}

static SparkStatus Mm3DWeights(Mm3DState *st, const char *path)
{
	const SdmPackLoad req = { st, st->pack, path, "minimax m31 flash dflash2", Mm3DShapeCb, Mm3DLoadBody };
	return SdmLoadManifestPack(&req);
}

static SparkStatus Mm3DAllocFwd(Mm3DState *st, const SdmSlice *hs, const SdmSlice *ing_ds)
{
	Mm3DForward *f = &st->forward;
	const size_t blk = MM3D_BLOCK, dr = MM3D_DRAFTS;
	const size_t bh = blk * MM3D_HIDDEN, bq = blk * MM3D_Q_WIDTH, bkv = blk * st->kv_width, bm = blk * MM3D_MLP;
	const SdmSlice ds[] = {
		SDM_SLICE(f->draft, 1u), SDM_SLICE(f->picks, 1u), SDM_SLICE(f->hidden, bh), SDM_SLICE(f->x, bh),
		SDM_SLICE(f->conv_coeff, blk * MM3D_CONV_WIDTH), SDM_SLICE(f->prepared, bh),
		SDM_SLICE(f->q, bq), SDM_SLICE(f->q_roped, bq), SDM_SLICE(f->k, bkv), SDM_SLICE(f->v, bkv),
		SDM_SLICE(f->partials, (size_t)MM3D_HEADS * st->splits_max * blk * (MM3D_HEAD_DIM + 2u)),
		SDM_SLICE(f->attended, bq), SDM_SLICE(f->projected, bh),
		SDM_SLICE(f->gate, bm), SDM_SLICE(f->up, bm), SDM_SLICE(f->act, bm),
		SDM_SLICE(f->mlp, bh), SDM_SLICE(f->y, bh), SDM_SLICE(f->logits, dr * MM3D_VOCAB),
		SDM_SLICE(f->sel_hidden, dr * MM3D_SELECTOR_RANK), SDM_SLICE(f->candidates, dr * st->top_k),
		SDM_SLICE(f->unary, dr * st->top_k), SDM_SLICE(f->tail, dr),
		SDM_SLICE(f->edges, dr * st->top_k * st->top_k)
	};
	const SdmSlabReq sr = { hs, 4u, &st->host_slab, ing_ds, 6u, &st->dev_slab, &st->multiprocessors, ds, 24u };
	return sdm_alloc_slabs(&sr);
}

static SparkStatus Mm3DScratch(Mm3DState *st, uint64_t ctx_b)
{
	Mm3DForward *f = &st->forward;
	const size_t ing = MM3D_INGEST_ROWS;
	if ( !DsparkRingPoolInit(&st->ring, st->window, MM3D_SEQUENCES_MAX, ctx_b, st->sequence_elements, &st->caches) ||
	     SparkDrafterTopkBf16Alloc(&f->topk_ws, MM3D_DRAFTS) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	const SdmSlice hs[] = {
		SDM_SLICE(st->host_taps, ing * st->tap_width), SDM_SLICE(st->host_positions, ing),
		SDM_SLICE(f->host_draft, 1u), SDM_SLICE(f->host_picks, 1u)
	};
	const SdmSlice ing_ds[] = {
		SDM_SLICE(st->taps, ing * st->tap_width), SDM_SLICE(st->positions, ing),
		SDM_SLICE(st->features_raw, ing * MM3D_HIDDEN), SDM_SLICE(st->features, ing * MM3D_HIDDEN),
		SDM_SLICE(st->keys_raw, ing * st->kv_width), SDM_SLICE(st->values_raw, ing * st->kv_width)
	};
	return Mm3DAllocFwd(st, hs, ing_ds);
}

static SparkStatus Mm3DIngestRows(DsparkRingSequence *seq, uint32_t rows, void *ctx)
{
	Mm3DState *st = (Mm3DState *)ctx;
	SparkStatus s = DsparkGemmF32(st->fc, st->taps, st->features_raw, rows, st->tap_width, MM3D_HIDDEN,
		st->multiprocessors, st->stream);
	if ( s == SPARK_STATUS_OK &&
	     MinimaxM31Skl2_mm3_draft_rms_f32_256(rows, 1u, 1u, 0u, 1u, st->stream, st->features_raw, st->hidden_norm,
			st->features, rows, MM3D_HIDDEN, st->use_gemma, st->epsilon) != SPARK_GPU_SUCCESS )
		s = SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t l = 0u; l < MM3D_LAYERS && s == SPARK_STATUS_OK; l++ )
	{
		s = DsparkGemm(st->layers[l].k, st->features, st->keys_raw, rows, MM3D_HIDDEN, st->kv_width,
			st->multiprocessors, st->stream);
		if ( s == SPARK_STATUS_OK )
			s = DsparkGemm(st->layers[l].v, st->features, st->values_raw, rows, MM3D_HIDDEN, st->kv_width,
				st->multiprocessors, st->stream);
		if ( s != SPARK_STATUS_OK )
			break;
		uint16_t *kc = seq->cache + (uint64_t)(2u * l) * st->layer_kv;
		if ( MinimaxM31Skl2_mm3_draft_head_norm_rope_ring_128(rows * st->kv_heads, 1u, 1u, 0u, 1u, st->stream,
				st->keys_raw, st->layers[l].k_norm, st->rope_inverse, st->positions, 0, kc, 0, 0, 0ull,
				st->kv_heads, MM3D_HEAD_DIM, st->rotary_dim, st->window, st->columns, st->use_gemma, 1u,
				st->epsilon) != SPARK_GPU_SUCCESS ||
		     DsparkLaunchStoreValuesRing(st->kv_width, MM3D_HEAD_DIM, st->window, st->columns, st->values_raw,
				st->positions, 0, 0, 0ull, kc + st->layer_kv, rows, st->stream) != SPARK_GPU_SUCCESS )
			s = SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( s == SPARK_STATUS_OK && SparkGpuGetLastError() != SPARK_GPU_SUCCESS )
		s = SPARK_STATUS_INTERNAL_ERROR;
	return DsparkSettle(st->stream, s);
}

static SparkStatus Mm3DIngest(void *o, const SparkTapStreamReaderFrame *fr)
{
	Mm3DState *st = (Mm3DState *)o;
	return DsparkRingIngestFrame(&st->ring, st->taps_count, MM3D_HIDDEN, MM3D_INGEST_ROWS, fr, st->host_taps,
		st->host_positions, st->taps, st->positions, st->stream, &st->frames, &st->rows, Mm3DIngestRows, st);
}

DSPARK_GRID_PREPARE_RING(Mm3DPrepare, Mm3DState, Mm3DDraft, MM3D_VOCAB, MM3D_BLOCK,
	st->window, st->sliding, true, MM3D_SPLIT_KEYS)

static SparkStatus Mm3DConvPrep(Mm3DState *st, const uint16_t *proj_w, const uint16_t *base_w)
{
	Mm3DForward *f = &st->forward;
	SparkStatus s = DsparkGemm(proj_w, f->x, f->conv_coeff, MM3D_BLOCK, MM3D_HIDDEN, MM3D_CONV_WIDTH,
		st->multiprocessors, st->stream);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( MinimaxM31Skl2_mm3_draft_conv_prep_256(MM3D_BLOCK, 1u, 1u, 0u, 1u, st->stream, f->x, base_w, f->conv_coeff,
			f->prepared, 0, 0, MM3D_HIDDEN, MM3D_CONV_GROUP, MM3D_CONV_WIDTH, st->use_gemma, 0.0f) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus Mm3DAttnPrep(Mm3DState *st, uint32_t l, uint64_t ko, uint64_t vo)
{
	Mm3DForward *f = &st->forward;
	const SparkGpuStream sm = st->stream;
	const Mm3DLayer *w = &st->layers[l];
	const uint64_t *cp = (const uint64_t *)(const void *)&f->draft->cache;
	SparkStatus s = Mm3DConvPrep(st, w->attn_conv_proj, w->attn_conv_base);
	if ( s == SPARK_STATUS_OK )
		s = DsparkGemm(w->q, f->prepared, f->q, MM3D_BLOCK, MM3D_HIDDEN, MM3D_Q_WIDTH, st->multiprocessors, sm);
	if ( s == SPARK_STATUS_OK )
		s = DsparkGemm(w->k, f->prepared, f->k, MM3D_BLOCK, MM3D_HIDDEN, st->kv_width, st->multiprocessors, sm);
	if ( s == SPARK_STATUS_OK )
		s = DsparkGemm(w->v, f->prepared, f->v, MM3D_BLOCK, MM3D_HIDDEN, st->kv_width, st->multiprocessors, sm);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( MinimaxM31Skl2_mm3_draft_head_norm_rope_ring_128(MM3D_BLOCK * MM3D_HEADS, 1u, 1u, 0u, 1u, sm,
			f->q, w->q_norm, st->rope_inverse, f->draft->positions, f->q_roped, 0, cp, &f->draft->block_at, 0ull,
			MM3D_HEADS, MM3D_HEAD_DIM, st->rotary_dim, st->window, st->columns, st->use_gemma, 0u,
			st->epsilon) != SPARK_GPU_SUCCESS ||
	     MinimaxM31Skl2_mm3_draft_head_norm_rope_ring_128(MM3D_BLOCK * st->kv_heads, 1u, 1u, 0u, 1u, sm,
			f->k, w->k_norm, st->rope_inverse, f->draft->positions, 0, 0, cp, &f->draft->block_at, ko,
			st->kv_heads, MM3D_HEAD_DIM, st->rotary_dim, st->window, st->columns, st->use_gemma, 0u,
			st->epsilon) != SPARK_GPU_SUCCESS ||
	     DsparkLaunchStoreValuesRing(st->kv_width, MM3D_HEAD_DIM, st->window, st->columns, f->v, 0, cp,
			&f->draft->block_at, vo, 0, MM3D_BLOCK, sm) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus Mm3DLayerAttn(Mm3DState *st, uint32_t l, uint32_t splits)
{
	Mm3DForward *f = &st->forward;
	const SparkGpuStream sm = st->stream;
	const Mm3DLayer *w = &st->layers[l];
	const uint64_t *cp = (const uint64_t *)(const void *)&f->draft->cache;
	const uint64_t ko = (uint64_t)(2u * l) * st->layer_kv, vo = ko + st->layer_kv;
	SparkStatus s = Mm3DAttnPrep(st, l, ko, vo);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( splits != 0u &&
	     DSPARK_DRAFTERS(DRAFTERSSKL2_draft_split_gqa128_g53f_256, st->kv_heads * st->q_groups, splits,
			MM3D_ATTN_THREADS, 0u, sm, DA_P(f->q_roped), DA_P(cp), DA_P(&f->draft->start),
			DA_P(&f->draft->block_at), DA_P(&f->draft->masked), DA_P(f->draft->valid), DA_P(0), DA_P(f->partials),
			DA_U64(ko), DA_U64(st->layer_kv), DA_U32(MM3D_HEADS), DA_U32(st->kv_heads), DA_U32(st->q_groups),
			DA_U32(MM3D_BLOCK), DA_U32(st->columns), DA_U32(MM3D_SPLIT_KEYS), DA_U32(st->splits_max),
			DA_F32(st->softmax_scale)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( DsparkLaunchAttentionMerge(MM3D_HEADS, st->kv_heads, MM3D_BLOCK, st->columns, MM3D_HEAD_DIM, st->splits_max,
			false, false, false, f->q_roped, 0, 0, ko, vo, cp, &f->draft->block_at, &f->draft->splits,
			st->softmax_scale, f->partials, f->attended, sm) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	s = DsparkGemm(w->o, f->attended, f->projected, MM3D_BLOCK, MM3D_Q_WIDTH, MM3D_HIDDEN, st->multiprocessors, sm);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( MinimaxM31Skl2_mm3_draft_conv_fin_rms_256(MM3D_BLOCK, 1u, 1u, 0u, 1u, sm, f->projected, w->attn_conv_base,
			f->conv_coeff, f->hidden, w->post_norm, f->x, MM3D_HIDDEN, MM3D_CONV_GROUP, MM3D_CONV_WIDTH,
			st->use_gemma, st->epsilon) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus Mm3DLayerMlp(Mm3DState *st, uint32_t l, uint32_t layers)
{
	Mm3DForward *f = &st->forward;
	const SparkGpuStream sm = st->stream;
	const Mm3DLayer *w = &st->layers[l];
	SparkStatus s = Mm3DConvPrep(st, w->mlp_conv_proj, w->mlp_conv_base);
	if ( s == SPARK_STATUS_OK )
		s = DsparkGemm(w->gate, f->prepared, f->gate, MM3D_BLOCK, MM3D_HIDDEN, MM3D_MLP, st->multiprocessors, sm);
	if ( s == SPARK_STATUS_OK )
		s = DsparkGemm(w->up, f->prepared, f->up, MM3D_BLOCK, MM3D_HIDDEN, MM3D_MLP, st->multiprocessors, sm);
	if ( s != SPARK_STATUS_OK )
		return s;
	const uint32_t elems = MM3D_BLOCK * MM3D_MLP;
	const SparkGpuError ae = st->use_swigluoai != 0u
		? MinimaxM31Skl2_mm3_swigluoai_bf16((((elems + 3u) >> 2u) + 255u) / 256u, 1u, 1u, 0u, 1u, sm,
			f->gate, f->up, f->act, elems, st->act_alpha, st->act_limit)
		: DsparkLaunchSwiglu(f->gate, f->up, f->act, 2u * st->multiprocessors, elems, sm);
	if ( ae != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	s = DsparkGemm(w->down, f->act, f->mlp, MM3D_BLOCK, MM3D_MLP, MM3D_HIDDEN, st->multiprocessors, sm);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( l + 1u < layers || layers == MM3D_LAYERS )
	{
		const uint16_t *nw = l + 1u < layers ? st->layers[l + 1u].input_norm : st->norm;
		uint16_t *no = l + 1u < layers ? f->x : f->y;
		if ( MinimaxM31Skl2_mm3_draft_conv_fin_rms_256(MM3D_BLOCK, 1u, 1u, 0u, 1u, sm, f->mlp, w->mlp_conv_base,
				f->conv_coeff, f->hidden, nw, no, MM3D_HIDDEN, MM3D_CONV_GROUP, MM3D_CONV_WIDTH,
				st->use_gemma, st->epsilon) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( MinimaxM31Skl2_mm3_draft_conv_fin_256(MM3D_BLOCK, 1u, 1u, 0u, 1u, sm, f->mlp, w->mlp_conv_base, f->conv_coeff,
			f->hidden, 0, 0, MM3D_HIDDEN, MM3D_CONV_GROUP, MM3D_CONV_WIDTH, st->use_gemma, 0.0f) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus Mm3DRunForward(Mm3DState *st, uint32_t layers, uint32_t splits)
{
	Mm3DForward *f = &st->forward;
	const SparkGpuStream sm = st->stream;
	if ( DsparkLaunchEmbedF32(st->embed, &f->draft->anchor, &f->draft->mask, f->hidden, MM3D_BLOCK, MM3D_HIDDEN,
			sm) != SPARK_GPU_SUCCESS ||
	     MinimaxM31Skl2_mm3_draft_rms_f32_256(MM3D_BLOCK, 1u, 1u, 0u, 1u, sm, f->hidden, st->layers[0].input_norm,
			f->x, MM3D_BLOCK, MM3D_HIDDEN, st->use_gemma, st->epsilon) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus s = SPARK_STATUS_OK;
	for ( uint32_t l = 0u; l < layers && s == SPARK_STATUS_OK; l++ )
	{
		s = Mm3DLayerAttn(st, l, splits);
		if ( s == SPARK_STATUS_OK )
			s = Mm3DLayerMlp(st, l, layers);
	}
	if ( s != SPARK_STATUS_OK )
		return s;
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus Mm3DHeads(Mm3DState *st)
{
	Mm3DForward *f = &st->forward;
	const SparkGpuStream sm = st->stream;
	const uint16_t *rows = f->y + MM3D_HIDDEN;
	SparkStatus s = DsparkGemm(st->head, rows, f->logits, MM3D_DRAFTS, MM3D_HIDDEN, MM3D_VOCAB, st->multiprocessors, sm);
	if ( s == SPARK_STATUS_OK )
		s = DsparkGemm(st->selector_hidden, rows, f->sel_hidden, MM3D_DRAFTS, MM3D_HIDDEN, MM3D_SELECTOR_RANK,
			st->multiprocessors, sm);
	if ( s == SPARK_STATUS_OK )
		s = SparkDrafterTopkBf16Launch(f->logits, MM3D_DRAFTS, MM3D_VOCAB, st->top_k, &f->topk_ws, f->candidates, sm);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( MinimaxM31Skl2_mm3_draft_logits_summary_256(MM3D_DRAFTS, 1u, 1u, 0u, 1u, sm, f->logits, f->candidates,
			f->unary, f->tail, MM3D_VOCAB, st->top_k) != SPARK_GPU_SUCCESS ||
	     MinimaxM31Skl2_mm3_draft_lattice_256(MM3D_DRAFTS * st->top_k, 1u, 1u, 0u, 1u, sm, &f->draft->anchor,
			f->candidates, f->unary, f->sel_hidden, st->predecessors, st->successors, f->edges,
			st->top_k) != SPARK_GPU_SUCCESS ||
	     MinimaxM31Skl2_mm3_draft_walk_32(1u, 1u, 1u, 0u, 1u, sm, &f->draft->seed, f->draft->positions,
			&f->draft->greedy, &f->draft->top_k, &f->draft->inverse_temperature, &f->draft->nucleus,
			&f->draft->tree, f->candidates, f->tail, f->edges, f->picks->tokens, f->picks->scores,
			&f->picks->branch_tokens[0][0], &f->picks->branch_scores[0][0], st->top_k) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( SparkGpuMemcpyAsync(f->host_picks, f->picks, sizeof(Mm3DPicks), SPARK_GPU_COPY_DEVICE_TO_HOST,
			sm) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

SDM_DEFINE_RING_CLOSE(Mm3DClose, Mm3DState, st->dev_slab, st->caches, st->rope_inverse)

static SparkStatus Mm3DInitCb(void *o, const SparkDrafterModuleLane *l)
{
	Mm3DState *st = (Mm3DState *)o;
	SparkStatus s = Mm3DWeights(st, l->pack_path);
	if ( s == SPARK_STATUS_OK )
		s = Mm3DScratch(st, l->context_bytes);
	return s == SPARK_STATUS_OK ? DsparkSettle(st->stream, SPARK_STATUS_OK) : s;
}

SPARK_DRAFT_STAGE_RING_OPEN(Mm3D, Mm3DState, MM3D_MIN_SEQ_BYTES,
	"lane %s: the pack %s is not a MiniMax-M3.1-Flash DFlash2 pack this module reads", Mm3DClose, Mm3DInitCb)

static SparkStatus Mm3DCopyCb(DsparkRingSequence *d, const DsparkRingSequence *s, uint32_t slot, uint32_t n, void *ctx)
{
	Mm3DState *st = (Mm3DState *)ctx;
	return DsparkRingCopyKvRange(MM3D_LAYERS, st->kv_heads, st->columns, MM3D_HEAD_DIM, d, s, slot, n, st->stream);
}

static SparkStatus Mm3DReplayCb(void *o)
{
	Mm3DReplayCtx *rc = (Mm3DReplayCtx *)o;
	SparkStatus s = Mm3DRunForward(rc->state, MM3D_LAYERS, rc->splits);
	return s == SPARK_STATUS_OK ? Mm3DHeads(rc->state) : s;
}

static SparkStatus Mm3DPropose(void *o, const SparkDraftServerRequest *req, SparkDraftBridgeNode *nodes,
	uint32_t cap, uint32_t *count)
{
	Mm3DState *st = (Mm3DState *)o;
	DsparkRingSequence *seq = 0;
	SparkDraftProposePlan plan;
	uint32_t spl = 0u;
	const uint64_t first = req->position > st->sliding - 1u ? req->position - (st->sliding - 1u) : 0u;
	SparkStatus s = SparkDraftStageProposeRingBegin(&st->ring, req, first, MM3D_DRAFTS, cap, st->stream,
		Mm3DCopyCb, st, &seq, &plan, count);
	if ( s != SPARK_STATUS_OK )
		return s;
	s = Mm3DPrepare(st, seq, req->anchor_token_id, req->position, plan.checked, &req->sampling, plan.tree, &spl);
	if ( s == SPARK_STATUS_OK )
	{
		Mm3DReplayCtx rc = { st, spl };
		s = SparkDrafterGraphRun(&st->graphs, st->stream, (uint64_t)spl, Mm3DReplayCb, &rc);
	}
	s = DsparkSettle(st->stream, s);
	if ( s != SPARK_STATUS_OK )
		return s;
	const Mm3DPicks *p = st->forward.host_picks;
	*count = DsparkPackGridTree(req->anchor_token_id, plan.source, p->tokens, p->scores, &p->branch_tokens[0][0],
		&p->branch_scores[0][0], MM3D_BRANCH_LEN, plan.tree, plan.drafts, plan.requested, plan.limit, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

static SparkStatus Mm3DRunDiag(Mm3DState *st, const SdmDiagReq *req, SparkStatus miss)
{
	DsparkRingSequence *seq = st != 0 ? DsparkRingLive(&st->ring, req->id) : 0;
	uint32_t spl = 0u;
	SparkRowSampling greedy;
	if ( seq == 0 )
		SPARK_FAIL(miss);
	memset(&greedy, 0, sizeof(greedy));
	const uint64_t first = req->pos > st->sliding - 1u ? req->pos - (st->sliding - 1u) : 0u;
	SparkStatus s = Mm3DPrepare(st, seq, req->anchor, req->pos,
		DsparkRingCheckedFrom(st->window, seq, first, req->pos), &greedy, 0u, &spl);
	if ( s == SPARK_STATUS_OK )
		s = Mm3DRunForward(st, req->layers, spl);
	return DsparkSettle(st->stream, s);
}

SPARK_DRAFT_STAGE_EXPORT(mm3d, "minimax-m31-flash-dflash2", Mm3DOpen, Mm3DIngest, Mm3DPropose, Mm3DClose)
SPARK_DRAFT_STAGE_RING_CACHE_EXPORT(spark_minimax_m31_flash_dflash2_cache, Mm3DState, MM3D_LAYERS, st->layer_kv)
SDM_RING_DIAG_EXPORTS(spark_minimax_m31_flash_dflash2_forward, spark_minimax_m31_flash_dflash2_trace,
	Mm3DState, MM3D_LAYERS, MM3D_BLOCK, MM3D_HIDDEN, y, hidden, Mm3DRunDiag)
