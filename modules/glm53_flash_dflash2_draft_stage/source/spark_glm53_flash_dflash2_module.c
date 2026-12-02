#include "sparkpipe/spark_glm52_model.h"
#include "inference/runner/draft_stage.h"

#define G53F_HIDDEN 4096u
#define G53F_TAPS 5u
#define G53F_TAP_WIDTH (G53F_TAPS * G53F_HIDDEN)
#define G53F_LAYERS 5u
#define G53F_HEADS 32u
#define G53F_KV_HEADS 8u
#define G53F_HEAD_DIM 128u
#define G53F_HALF (G53F_HEAD_DIM / 2u)
#define G53F_Q_WIDTH (G53F_HEADS * G53F_HEAD_DIM)
#define G53F_KV_WIDTH (G53F_KV_HEADS * G53F_HEAD_DIM)
#define G53F_MLP SPARK_GLM52_MODEL_DENSE_INTERMEDIATE_DIMENSION
#define G53F_BLOCK 8u
#define G53F_DRAFTS (G53F_BLOCK - 1u)
#define G53F_SLIDING 2048u
#define G53F_WINDOW 2048u
#define G53F_COLUMNS (G53F_WINDOW + G53F_BLOCK)
#define G53F_VOCAB SPARK_GLM52_MODEL_OUTPUT_VOCAB_COUNT
#define G53F_CONV_GROUP 16u
#define G53F_CONV_GROUPS (G53F_HIDDEN / G53F_CONV_GROUP)
#define G53F_CONV_TAPS 2u
#define G53F_CONV_WIDTH (2u * G53F_CONV_TAPS * G53F_CONV_GROUPS)
#define G53F_SELECTOR_RANK 256u
#define G53F_TOP_K 16u
#define G53F_BRANCH_LEN 4u
#define G53F_INGEST_ROWS 256u
#define G53F_SPLIT_KEYS 256u
#define G53F_SPLITS ((G53F_WINDOW + G53F_SPLIT_KEYS - 1u) / G53F_SPLIT_KEYS)
#define G53F_ATTN_THREADS (G53F_BLOCK * DSPARK_WARP)
#define G53F_SEQUENCES_MAX 256u
#define G53F_LAYER_KV ((uint64_t)G53F_KV_HEADS * G53F_COLUMNS * G53F_HEAD_DIM)
#define G53F_SEQUENCE_ELEMENTS (2u * G53F_LAYERS * G53F_LAYER_KV)
#define G53F_SEQUENCE_BYTES (G53F_SEQUENCE_ELEMENTS * sizeof(uint16_t))

typedef struct G53FLayer { const uint16_t *input_norm, *post_norm, *attn_conv_base, *attn_conv_proj, *q, *k, *v, *o, *q_norm, *k_norm, *mlp_conv_base, *mlp_conv_proj, *gate, *up, *down; } G53FLayer;
DSPARK_GRID_DRAFT_STRUCT(G53FDraft, G53F_BLOCK, G53F_WINDOW);
DSPARK_GRID_PICKS_STRUCT(G53FPicks, G53F_DRAFTS, G53F_BRANCH_LEN);

typedef struct G53FForward
{
	G53FDraft *host_draft, *draft; G53FPicks *host_picks, *picks;
	float *hidden, *partials, *unary, *tail, *edges;
	uint16_t *x, *conv_coeff, *prepared, *q, *q_roped, *k, *v, *attended, *projected, *gate, *up, *act, *mlp, *y, *logits, *sel_hidden;
	SparkDrafterTopkBf16Workspace topk_ws;
	uint32_t *candidates;
} G53FForward;

typedef struct G53FState
{
	SparkWeightdLazyPack *pack; SparkGpuStream stream;
	uint32_t multiprocessors, mask_token;
	float epsilon, softmax_scale, *rope_inverse, *features_raw;
	const uint16_t *fc, *hidden_norm, *norm, *embed, *head, *selector_hidden, *predecessors, *successors;
	G53FLayer layers[G53F_LAYERS]; G53FForward forward; SparkDrafterGraphCache graphs;
	uint16_t *host_taps, *taps, *features, *keys_raw, *values_raw, *caches;
	uint32_t *host_positions, *positions;
	DsparkRingPool ring; uint64_t frames, rows;
} G53FState;

static SparkStatus G53FShape(G53FState *st, const SparkJsonDocument *doc)
{
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config"), ckpt = DsparkMember(doc, cfg, "checkpoint_config");
	const int32_t dflash = DsparkMember(doc, ckpt, "dflash_config"), rope = DsparkMember(doc, ckpt, "rope_parameters");
	const DsparkExpectedU64 exp[] = {
		{ckpt, "hidden_size", G53F_HIDDEN}, {ckpt, "intermediate_size", G53F_MLP}, {ckpt, "num_hidden_layers", G53F_LAYERS},
		{ckpt, "num_attention_heads", G53F_HEADS}, {ckpt, "num_key_value_heads", G53F_KV_HEADS}, {ckpt, "head_dim", G53F_HEAD_DIM},
		{ckpt, "sliding_window", G53F_SLIDING}, {ckpt, "vocab_size", G53F_VOCAB}, {dflash, "block_size", G53F_BLOCK},
		{dflash, "conv_group_size", G53F_CONV_GROUP}, {dflash, "conv_kernel_size", G53F_CONV_TAPS}, {dflash, "selector_rank", G53F_SELECTOR_RANK},
		{dflash, "selector_top_k", G53F_TOP_K},
	};
	const DsparkExpectedBool fl[] = { {ckpt, "is_causal", false} };
	float theta = 0.0f; int32_t tok;
	SparkStatus s = DsparkCheckU64Table(doc, "glm53 flash dflash2", exp, (uint32_t)(sizeof(exp) / sizeof(exp[0])));
	if ( s == SPARK_STATUS_OK ) s = DsparkCheckBoolTable(doc, "glm53 flash dflash2", fl, 1u);
	if ( s != SPARK_STATUS_OK ) return s;
	if ( DsparkMember(doc, dflash, "target_layer_ids") < 0 || SparkJsonGetArrayElementCount(doc, DsparkMember(doc, dflash, "target_layer_ids")) != G53F_TAPS ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	s = DsparkCheckStrArray(doc, DsparkMember(doc, ckpt, "layer_types"), G53F_LAYERS, "sliding_attention");
	if ( s == SPARK_STATUS_OK ) s = DsparkGetU32Bound(doc, dflash, "mask_token_id", G53F_VOCAB, &st->mask_token);
	if ( s == SPARK_STATUS_OK ) s = DsparkGetFloatReq(doc, ckpt, "rms_norm_eps", &st->epsilon, false);
	if ( s != SPARK_STATUS_OK ) return s;
	tok = DsparkMember(doc, rope, "rope_type");
	if ( tok >= 0 && !SparkJsonStringEquals(doc, tok, "default") ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	s = DsparkGetFloatReq(doc, rope, "rope_theta", &theta, true);
	if ( s != SPARK_STATUS_OK ) return s;
	st->softmax_scale = (float)(1.0 / sqrt((double)G53F_HEAD_DIM));
	if ( !DSPARK_DEVICE(st->rope_inverse, G53F_HALF) ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return DsparkUploadRopeTable(st->rope_inverse, G53F_HALF, G53F_HEAD_DIM, theta, st->stream);
}

static SparkStatus G53FWeights(G53FState *st, const char *path)
{
	SparkJsonDocument doc; uint64_t base = 0u; SparkStatus s; memset(&doc, 0, sizeof(doc));
	s = DsparkLoadManifest(path, &doc, &base);
	if ( s == SPARK_STATUS_OK ) s = G53FShape(st, &doc);
	if ( s == SPARK_STATUS_OK )
	{
		const DsparkBf16Spec plain[] = {
			{"fc.weight", (uint64_t)G53F_HIDDEN * G53F_TAP_WIDTH, &st->fc}, {"hidden_norm.weight", G53F_HIDDEN, &st->hidden_norm},
			{"norm.weight", G53F_HIDDEN, &st->norm}, {"target.embed", (uint64_t)G53F_VOCAB * G53F_HIDDEN, &st->embed},
			{"target.head", (uint64_t)G53F_VOCAB * G53F_HIDDEN, &st->head},
			{"candidate_selector.hidden_projection.weight", (uint64_t)G53F_SELECTOR_RANK * G53F_HIDDEN, &st->selector_hidden},
			{"candidate_selector.predecessor_codebook", (uint64_t)G53F_VOCAB * G53F_SELECTOR_RANK, &st->predecessors},
			{"candidate_selector.successor_codebook", (uint64_t)G53F_VOCAB * G53F_SELECTOR_RANK, &st->successors},
		};
		s = DsparkLoadBf16Table(st->pack, &doc, base, "glm53 flash dflash2", plain, (uint32_t)(sizeof(plain) / sizeof(plain[0])));
	}
	for ( uint32_t l = 0u; l < G53F_LAYERS && s == SPARK_STATUS_OK; l++ )
	{
		G53FLayer *w = &st->layers[l];
		const DsparkBf16Spec ts[] = {
			{"input_layernorm.weight", G53F_HIDDEN, &w->input_norm}, {"post_attention_layernorm.weight", G53F_HIDDEN, &w->post_norm},
			{"attention_conv.base_kernel", (uint64_t)2u * G53F_CONV_TAPS * G53F_HIDDEN, &w->attn_conv_base},
			{"attention_conv.kernel_projection.weight", (uint64_t)G53F_CONV_WIDTH * G53F_HIDDEN, &w->attn_conv_proj},
			{"self_attn.q_proj.weight", (uint64_t)G53F_Q_WIDTH * G53F_HIDDEN, &w->q}, {"self_attn.k_proj.weight", (uint64_t)G53F_KV_WIDTH * G53F_HIDDEN, &w->k},
			{"self_attn.v_proj.weight", (uint64_t)G53F_KV_WIDTH * G53F_HIDDEN, &w->v}, {"self_attn.o_proj.weight", (uint64_t)G53F_HIDDEN * G53F_Q_WIDTH, &w->o},
			{"self_attn.q_norm.weight", G53F_HEAD_DIM, &w->q_norm}, {"self_attn.k_norm.weight", G53F_HEAD_DIM, &w->k_norm},
			{"mlp_conv.base_kernel", (uint64_t)2u * G53F_CONV_TAPS * G53F_HIDDEN, &w->mlp_conv_base},
			{"mlp_conv.kernel_projection.weight", (uint64_t)G53F_CONV_WIDTH * G53F_HIDDEN, &w->mlp_conv_proj},
			{"mlp.gate_proj.weight", (uint64_t)G53F_MLP * G53F_HIDDEN, &w->gate}, {"mlp.up_proj.weight", (uint64_t)G53F_MLP * G53F_HIDDEN, &w->up},
			{"mlp.down_proj.weight", (uint64_t)G53F_HIDDEN * G53F_MLP, &w->down},
		};
		s = DsparkLoadPrefixedBf16Table(st->pack, &doc, base, "glm53 flash dflash2", "layers.%u.%s", l, ts, (uint32_t)(sizeof(ts) / sizeof(ts[0])));
	}
	SparkJsonDocumentDestroy(&doc);
	return s;
}

static SparkStatus G53FScratch(G53FState *st, uint64_t ctx_b)
{
	G53FForward *f = &st->forward; int mps = 0;
	if ( !DsparkRingPoolInit(&st->ring, G53F_WINDOW, G53F_SEQUENCES_MAX, ctx_b, G53F_SEQUENCE_ELEMENTS, &st->caches) ||
		SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS ||
		!DSPARK_HOST(st->host_taps, (size_t)G53F_INGEST_ROWS * G53F_TAP_WIDTH) || !DSPARK_HOST(st->host_positions, G53F_INGEST_ROWS) || !DSPARK_HOST(f->host_draft, 1u) || !DSPARK_HOST(f->host_picks, 1u) ||
		!DSPARK_DEVICE(st->taps, (uint64_t)G53F_INGEST_ROWS * G53F_TAP_WIDTH) || !DSPARK_DEVICE(st->positions, G53F_INGEST_ROWS) || !DSPARK_DEVICE(st->features_raw, (uint64_t)G53F_INGEST_ROWS * G53F_HIDDEN) ||
		!DSPARK_DEVICE(st->features, (uint64_t)G53F_INGEST_ROWS * G53F_HIDDEN) || !DSPARK_DEVICE(st->keys_raw, (uint64_t)G53F_INGEST_ROWS * G53F_KV_WIDTH) || !DSPARK_DEVICE(st->values_raw, (uint64_t)G53F_INGEST_ROWS * G53F_KV_WIDTH) ||
		!DSPARK_DEVICE(f->draft, 1u) || !DSPARK_DEVICE(f->picks, 1u) || !DSPARK_DEVICE(f->hidden, G53F_BLOCK * G53F_HIDDEN) || !DSPARK_DEVICE(f->x, G53F_BLOCK * G53F_HIDDEN) ||
		!DSPARK_DEVICE(f->conv_coeff, G53F_BLOCK * G53F_CONV_WIDTH) || !DSPARK_DEVICE(f->prepared, G53F_BLOCK * G53F_HIDDEN) || !DSPARK_DEVICE(f->q, G53F_BLOCK * G53F_Q_WIDTH) ||
		!DSPARK_DEVICE(f->q_roped, G53F_BLOCK * G53F_Q_WIDTH) || !DSPARK_DEVICE(f->k, G53F_BLOCK * G53F_KV_WIDTH) || !DSPARK_DEVICE(f->v, G53F_BLOCK * G53F_KV_WIDTH) ||
		!DSPARK_DEVICE(f->partials, (uint64_t)G53F_HEADS * G53F_SPLITS * G53F_BLOCK * (G53F_HEAD_DIM + 2u)) || !DSPARK_DEVICE(f->attended, G53F_BLOCK * G53F_Q_WIDTH) ||
		!DSPARK_DEVICE(f->projected, G53F_BLOCK * G53F_HIDDEN) || !DSPARK_DEVICE(f->gate, G53F_BLOCK * G53F_MLP) || !DSPARK_DEVICE(f->up, G53F_BLOCK * G53F_MLP) ||
		!DSPARK_DEVICE(f->act, G53F_BLOCK * G53F_MLP) || !DSPARK_DEVICE(f->mlp, G53F_BLOCK * G53F_HIDDEN) || !DSPARK_DEVICE(f->y, G53F_BLOCK * G53F_HIDDEN) ||
		!DSPARK_DEVICE(f->logits, (uint64_t)G53F_DRAFTS * G53F_VOCAB) || SparkDrafterTopkBf16Alloc(&f->topk_ws, G53F_DRAFTS) != SPARK_STATUS_OK ||
		!DSPARK_DEVICE(f->sel_hidden, G53F_DRAFTS * G53F_SELECTOR_RANK) || !DSPARK_DEVICE(f->candidates, G53F_DRAFTS * G53F_TOP_K) ||
		!DSPARK_DEVICE(f->unary, G53F_DRAFTS * G53F_TOP_K) || !DSPARK_DEVICE(f->tail, G53F_DRAFTS) || !DSPARK_DEVICE(f->edges, G53F_DRAFTS * G53F_TOP_K * G53F_TOP_K) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	st->multiprocessors = (uint32_t)mps;
	return SPARK_STATUS_OK;
}

static SparkStatus G53FIngestRows(DsparkRingSequence *seq, uint32_t rows, void *ctx)
{
	G53FState *st = (G53FState *)ctx;
	SparkStatus s = DsparkGemmF32(st->fc, st->taps, st->features_raw, rows, G53F_TAP_WIDTH, G53F_HIDDEN, st->multiprocessors, st->stream);
	if ( s == SPARK_STATUS_OK && DsparkLaunchRmsF32(st->features_raw, (const uint16_t *)0, st->hidden_norm, st->features, rows, G53F_HIDDEN, st->epsilon, st->stream) != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t l = 0u; l < G53F_LAYERS && s == SPARK_STATUS_OK; l++ )
	{
		s = DsparkGemm(st->layers[l].k, st->features, st->keys_raw, rows, G53F_HIDDEN, G53F_KV_WIDTH, st->multiprocessors, st->stream);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(st->layers[l].v, st->features, st->values_raw, rows, G53F_HIDDEN, G53F_KV_WIDTH, st->multiprocessors, st->stream);
		if ( s != SPARK_STATUS_OK ) break;
		if ( DsparkLaunchHeadNormRopeRing(G53F_HEAD_DIM, G53F_HEAD_DIM, G53F_WINDOW, G53F_COLUMNS, DSPARK_NORM_F32, st->keys_raw, st->layers[l].k_norm, st->rope_inverse, 1.0f, st->positions, rows, G53F_KV_HEADS, st->epsilon, (uint16_t *)0, seq->cache + (uint64_t)(2u * l) * G53F_LAYER_KV, (const uint64_t *)0, (const uint32_t *)0, 0ull, 1u, st->stream) != SPARK_GPU_SUCCESS ||
			DsparkLaunchStoreValuesRing(G53F_KV_WIDTH, G53F_HEAD_DIM, G53F_WINDOW, G53F_COLUMNS, st->values_raw, st->positions, (const uint64_t *)0, (const uint32_t *)0, 0ull, seq->cache + (uint64_t)(2u * l + 1u) * G53F_LAYER_KV, rows, st->stream) != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( s == SPARK_STATUS_OK && SparkGpuGetLastError() != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	return DsparkSettle(st->stream, s);
}

static SparkStatus G53FIngest(void *o, const SparkTapStreamReaderFrame *fr)
{ G53FState *st = (G53FState *)o; return DsparkRingIngestFrame(&st->ring, G53F_TAPS, G53F_HIDDEN, G53F_INGEST_ROWS, fr, st->host_taps, st->host_positions, st->taps, st->positions, st->stream, &st->frames, &st->rows, G53FIngestRows, st); }

DSPARK_GRID_PREPARE_RING(G53FPrepare, G53FState, G53FDraft, G53F_VOCAB, G53F_BLOCK, G53F_WINDOW, G53F_SLIDING, true, G53F_SPLIT_KEYS)

static SparkGpuError G53FLaunchConv(uint32_t id, const uint16_t *in, const uint16_t *base, const uint16_t *coeff, void *oh, const uint16_t *nw, uint16_t *no, float eps, SparkGpuStream sm)
{ return DSPARK_DRAFTERS(id, G53F_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(in), DA_P(base), DA_P(coeff), DA_P(oh), DA_P(nw), DA_P(no), DA_U32(G53F_HIDDEN), DA_U32(G53F_CONV_GROUP), DA_U32(G53F_CONV_WIDTH), DA_F32(eps)); }

static SparkStatus G53FRunForward(G53FState *st, uint32_t layers, uint32_t splits)
{
	G53FForward *f = &st->forward; const SparkGpuStream sm = st->stream;
	const uint64_t *cp = (const uint64_t *)(const void *)&f->draft->cache;
	SparkStatus s = SPARK_STATUS_OK;
	if ( DsparkLaunchEmbedF32(st->embed, &f->draft->anchor, &f->draft->mask, f->hidden, G53F_BLOCK, G53F_HIDDEN, sm) != SPARK_GPU_SUCCESS ||
		DsparkLaunchRmsF32(f->hidden, (const uint16_t *)0, st->layers[0].input_norm, f->x, G53F_BLOCK, G53F_HIDDEN, st->epsilon, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t l = 0u; l < layers && s == SPARK_STATUS_OK; l++ )
	{
		const G53FLayer *w = &st->layers[l]; const uint64_t ko = (uint64_t)(2u * l) * G53F_LAYER_KV, vo = ko + G53F_LAYER_KV;
		if ( (s = DsparkGemm(w->attn_conv_proj, f->x, f->conv_coeff, G53F_BLOCK, G53F_HIDDEN, G53F_CONV_WIDTH, st->multiprocessors, sm)) != SPARK_STATUS_OK ) break;
		if ( G53FLaunchConv(DRAFTERSSKL2_draft_g53f_conv_prep_256, f->x, w->attn_conv_base, f->conv_coeff, f->prepared, (const uint16_t *)0, (uint16_t *)0, 0.0f, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		s = DsparkGemm(w->q, f->prepared, f->q, G53F_BLOCK, G53F_HIDDEN, G53F_Q_WIDTH, st->multiprocessors, sm);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(w->k, f->prepared, f->k, G53F_BLOCK, G53F_HIDDEN, G53F_KV_WIDTH, st->multiprocessors, sm);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(w->v, f->prepared, f->v, G53F_BLOCK, G53F_HIDDEN, G53F_KV_WIDTH, st->multiprocessors, sm);
		if ( s != SPARK_STATUS_OK ) break;
		if ( DsparkLaunchHeadNormRopeRing(G53F_HEAD_DIM, G53F_HEAD_DIM, G53F_WINDOW, G53F_COLUMNS, DSPARK_NORM_F32, f->q, w->q_norm, st->rope_inverse, 1.0f, f->draft->positions, G53F_BLOCK, G53F_HEADS, st->epsilon, f->q_roped, (uint16_t *)0, cp, &f->draft->block_at, 0ull, 0u, sm) != SPARK_GPU_SUCCESS ||
			DsparkLaunchHeadNormRopeRing(G53F_HEAD_DIM, G53F_HEAD_DIM, G53F_WINDOW, G53F_COLUMNS, DSPARK_NORM_F32, f->k, w->k_norm, st->rope_inverse, 1.0f, f->draft->positions, G53F_BLOCK, G53F_KV_HEADS, st->epsilon, (uint16_t *)0, (uint16_t *)0, cp, &f->draft->block_at, ko, 0u, sm) != SPARK_GPU_SUCCESS ||
			DsparkLaunchStoreValuesRing(G53F_KV_WIDTH, G53F_HEAD_DIM, G53F_WINDOW, G53F_COLUMNS, f->v, (const uint32_t *)0, cp, &f->draft->block_at, vo, (uint16_t *)0, G53F_BLOCK, sm) != SPARK_GPU_SUCCESS ||
			(splits != 0u && DSPARK_DRAFTERS(DRAFTERSSKL2_draft_split_gqa128_g53f_256, G53F_KV_HEADS, splits, G53F_ATTN_THREADS, 0u, sm, DA_P(f->q_roped), DA_P(cp), DA_P(&f->draft->start), DA_P(&f->draft->block_at), DA_P(&f->draft->masked), DA_P(f->draft->valid), DA_P(0), DA_P(f->partials), DA_U64(ko), DA_U64(G53F_LAYER_KV), DA_U32(G53F_HEADS), DA_U32(G53F_KV_HEADS), DA_U32(1u), DA_U32(G53F_BLOCK), DA_U32(G53F_COLUMNS), DA_U32(G53F_SPLIT_KEYS), DA_U32(G53F_SPLITS), DA_F32(st->softmax_scale)) != SPARK_GPU_SUCCESS) ||
			DsparkLaunchAttentionMerge(G53F_HEADS, G53F_KV_HEADS, G53F_BLOCK, G53F_COLUMNS, G53F_HEAD_DIM, G53F_SPLITS, false, false, false, f->q_roped, (const uint16_t *)0, (const uint16_t *)0, ko, vo, cp, &f->draft->block_at, &f->draft->splits, st->softmax_scale, f->partials, f->attended, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (s = DsparkGemm(w->o, f->attended, f->projected, G53F_BLOCK, G53F_Q_WIDTH, G53F_HIDDEN, st->multiprocessors, sm)) != SPARK_STATUS_OK ) break;
		if ( G53FLaunchConv(DRAFTERSSKL2_draft_g53f_conv_fin_rms_256, f->projected, w->attn_conv_base, f->conv_coeff, f->hidden, w->post_norm, f->x, st->epsilon, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (s = DsparkGemm(w->mlp_conv_proj, f->x, f->conv_coeff, G53F_BLOCK, G53F_HIDDEN, G53F_CONV_WIDTH, st->multiprocessors, sm)) != SPARK_STATUS_OK ) break;
		if ( G53FLaunchConv(DRAFTERSSKL2_draft_g53f_conv_prep_256, f->x, w->mlp_conv_base, f->conv_coeff, f->prepared, (const uint16_t *)0, (uint16_t *)0, 0.0f, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		s = DsparkGemm(w->gate, f->prepared, f->gate, G53F_BLOCK, G53F_HIDDEN, G53F_MLP, st->multiprocessors, sm);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(w->up, f->prepared, f->up, G53F_BLOCK, G53F_HIDDEN, G53F_MLP, st->multiprocessors, sm);
		if ( s != SPARK_STATUS_OK ) break;
		if ( DsparkLaunchSwiglu(f->gate, f->up, f->act, 2u * st->multiprocessors, G53F_BLOCK * G53F_MLP, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (s = DsparkGemm(w->down, f->act, f->mlp, G53F_BLOCK, G53F_MLP, G53F_HIDDEN, st->multiprocessors, sm)) != SPARK_STATUS_OK ) break;
		if ( l + 1u < layers || layers == G53F_LAYERS )
		{
			if ( G53FLaunchConv(DRAFTERSSKL2_draft_g53f_conv_fin_rms_256, f->mlp, w->mlp_conv_base, f->conv_coeff, f->hidden, l + 1u < layers ? st->layers[l + 1u].input_norm : st->norm, l + 1u < layers ? f->x : f->y, st->epsilon, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( G53FLaunchConv(DRAFTERSSKL2_draft_g53f_conv_fin_256, f->mlp, w->mlp_conv_base, f->conv_coeff, f->hidden, (const uint16_t *)0, (uint16_t *)0, 0.0f, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return s != SPARK_STATUS_OK ? s : (SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR);
}

static SparkStatus G53FHeads(G53FState *st)
{
	G53FForward *f = &st->forward; const SparkGpuStream sm = st->stream; const uint16_t *rows = f->y + G53F_HIDDEN;
	SparkStatus s = DsparkGemm(st->head, rows, f->logits, G53F_DRAFTS, G53F_HIDDEN, G53F_VOCAB, st->multiprocessors, sm);
	if ( s == SPARK_STATUS_OK ) s = DsparkGemm(st->selector_hidden, rows, f->sel_hidden, G53F_DRAFTS, G53F_HIDDEN, G53F_SELECTOR_RANK, st->multiprocessors, sm);
	if ( s == SPARK_STATUS_OK ) s = SparkDrafterTopkBf16Launch(f->logits, G53F_DRAFTS, G53F_VOCAB, G53F_TOP_K, &f->topk_ws, f->candidates, sm);
	if ( s != SPARK_STATUS_OK ) return s;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_g53f_logits_summary_256, G53F_DRAFTS, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->logits), DA_P(f->candidates), DA_P(f->unary), DA_P(f->tail), DA_U32(G53F_VOCAB)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_g53f_lattice_256, G53F_DRAFTS * G53F_TOP_K, 1u, DSPARK_THREADS, 0u, sm, DA_P(&f->draft->anchor), DA_P(f->candidates), DA_P(f->unary), DA_P(f->sel_hidden), DA_P(st->predecessors), DA_P(st->successors), DA_P(f->edges)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_g53f_walk_32, 1u, 1u, DSPARK_WARP, 0u, sm, DA_P(&f->draft->seed), DA_P(f->draft->positions), DA_P(&f->draft->greedy), DA_P(&f->draft->top_k), DA_P(&f->draft->inverse_temperature), DA_P(&f->draft->nucleus), DA_P(&f->draft->tree), DA_P(f->candidates), DA_P(f->tail), DA_P(f->edges), DA_P(f->picks->tokens), DA_P(f->picks->scores), DA_P(&f->picks->branch_tokens[0][0]), DA_P(&f->picks->branch_scores[0][0])) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( SparkGpuMemcpyAsync(f->host_picks, f->picks, sizeof(G53FPicks), SPARK_GPU_COPY_DEVICE_TO_HOST, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus G53FClose(void *o)
{
	G53FState *st = (G53FState *)o; if ( st == 0 ) return SPARK_STATUS_OK;
	G53FForward *f = &st->forward;
	void *bufs[] = { f->draft, f->picks, f->hidden, f->x, f->conv_coeff, f->prepared, f->q, f->q_roped, f->k, f->v, f->partials, f->attended, f->projected, f->gate, f->up, f->act, f->mlp, f->y, f->logits, f->sel_hidden, f->candidates, f->unary, f->tail, f->edges, st->caches, st->taps, st->positions, st->features_raw, st->features, st->keys_raw, st->values_raw, st->rope_inverse };
	void *hbufs[] = { f->host_draft, f->host_picks, st->host_taps, st->host_positions };
	return SparkDraftStageClose(st, st->stream, &st->graphs, &f->topk_ws, bufs, (uint32_t)(sizeof(bufs) / sizeof(bufs[0])), hbufs, (uint32_t)(sizeof(hbufs) / sizeof(hbufs[0])), st->pack, &st->ring, 0);
}

static SparkStatus G53FInitCb(void *o, const SparkDrafterModuleLane *l)
{ G53FState *st = (G53FState *)o; SparkStatus s = G53FWeights(st, l->pack_path); if ( s == SPARK_STATUS_OK ) s = G53FScratch(st, l->context_bytes); return s == SPARK_STATUS_OK ? DsparkSettle(st->stream, SPARK_STATUS_OK) : s; }

SPARK_DRAFT_STAGE_RING_OPEN(G53F, G53FState, G53F_SEQUENCE_BYTES, "lane %s: the pack %s is not a GLM-5.3-Flash DFlash2 pack this module reads", G53FClose, G53FInitCb)

static SparkStatus G53FCopyCb(DsparkRingSequence *d, const DsparkRingSequence *s, uint32_t slot, uint32_t n, void *ctx)
{ return DsparkRingCopyKvRange(G53F_LAYERS, G53F_KV_HEADS, G53F_COLUMNS, G53F_HEAD_DIM, d, s, slot, n, ((G53FState *)ctx)->stream); }

typedef struct G53FReplayCtx { G53FState *state; uint32_t splits; } G53FReplayCtx;
static SparkStatus G53FReplayCb(void *o) { G53FReplayCtx *rc = (G53FReplayCtx *)o; SparkStatus s = G53FRunForward(rc->state, G53F_LAYERS, rc->splits); return s == SPARK_STATUS_OK ? G53FHeads(rc->state) : s; }

static SparkStatus G53FPropose(void *o, const SparkDraftServerRequest *req, SparkDraftBridgeNode *nodes, uint32_t cap, uint32_t *count)
{
	G53FState *st = (G53FState *)o; DsparkRingSequence *seq = 0; SparkDraftProposePlan plan; uint32_t spl = 0u;
	SparkStatus s = SparkDraftStageProposeRingBegin(&st->ring, req, req->position > G53F_SLIDING - 1u ? req->position - (G53F_SLIDING - 1u) : 0u, G53F_DRAFTS, cap, st->stream, G53FCopyCb, st, &seq, &plan, count);
	if ( s != SPARK_STATUS_OK ) return s;
	s = G53FPrepare(st, seq, req->anchor_token_id, req->position, plan.checked, &req->sampling, plan.tree, &spl);
	if ( s == SPARK_STATUS_OK ) { G53FReplayCtx rc = { st, spl }; s = SparkDrafterGraphRun(&st->graphs, st->stream, (uint64_t)spl, G53FReplayCb, &rc); }
	s = DsparkSettle(st->stream, s);
	if ( s != SPARK_STATUS_OK ) return s;
	const G53FPicks *p = st->forward.host_picks;
	*count = DsparkPackGridTree(req->anchor_token_id, plan.source, p->tokens, p->scores, &p->branch_tokens[0][0], &p->branch_scores[0][0], G53F_BRANCH_LEN, plan.tree, plan.drafts, plan.requested, plan.limit, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

SPARK_DRAFT_STAGE_EXPORT(g53f, "glm53-flash-dflash2", G53FOpen, G53FIngest, G53FPropose, G53FClose)
SPARK_DRAFT_STAGE_RING_CACHE_EXPORT(spark_glm53_flash_dflash2_cache, G53FState, G53F_LAYERS, G53F_LAYER_KV)

static SparkStatus G53FRunDiag(G53FState *st, uint64_t id, uint32_t anchor, uint64_t pos, uint32_t layers, SparkStatus miss)
{
	DsparkRingSequence *seq = st != 0 ? DsparkRingLive(&st->ring, id) : 0; uint32_t spl = 0u; SparkRowSampling greedy; SparkStatus s;
	if ( seq == 0 ) SPARK_FAIL(miss);
	memset(&greedy, 0, sizeof(greedy));
	s = G53FPrepare(st, seq, anchor, pos, DsparkRingCheckedFrom(G53F_WINDOW, seq, pos > G53F_SLIDING - 1u ? pos - (G53F_SLIDING - 1u) : 0u, pos), &greedy, 0u, &spl);
	if ( s == SPARK_STATUS_OK ) s = G53FRunForward(st, layers, spl);
	return DsparkSettle(st->stream, s);
}

__attribute__((visibility("default"))) SparkStatus spark_glm53_flash_dflash2_forward(void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint16_t *y, uint64_t *ns)
{
	G53FState *st = (G53FState *)o; const uint64_t t0 = SparkMonotonicNs();
	SparkStatus s = G53FRunDiag(st, id, anchor, pos, G53F_LAYERS, SPARK_STATUS_NOT_FOUND);
	if ( ns != 0 ) *ns = SparkMonotonicNs() - t0;
	return s == SPARK_STATUS_OK && y != 0 ? DsparkReadback(y, st->forward.y, (size_t)G53F_BLOCK * G53F_HIDDEN * sizeof(uint16_t)) : s;
}

__attribute__((visibility("default"))) SparkStatus spark_glm53_flash_dflash2_trace(void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint32_t layers, float *h)
{
	G53FState *st = (G53FState *)o;
	if ( st == 0 || h == 0 || layers == 0u || layers > G53F_LAYERS ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus s = G53FRunDiag(st, id, anchor, pos, layers, SPARK_STATUS_INVALID_ARGUMENT);
	return s == SPARK_STATUS_OK ? DsparkReadback(h, st->forward.hidden, (size_t)G53F_BLOCK * G53F_HIDDEN * sizeof(float)) : s;
}
