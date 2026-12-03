#include "inference/runner/draft_stage.h"

#define MSDF2_HIDDEN 8192u
#define MSDF2_TAPS 5u
#define MSDF2_TAP_WIDTH (MSDF2_TAPS * MSDF2_HIDDEN)
#define MSDF2_LAYERS 5u
#define MSDF2_Q_WIDTH 8192u
#define MSDF2_KV_WIDTH 1024u
#define MSDF2_BLOCK 8u
#define MSDF2_DRAFTS (MSDF2_BLOCK - 1u)
#define MSDF2_SLIDING 2048u
#define MSDF2_WINDOW 2048u
#define MSDF2_COLUMNS (MSDF2_WINDOW + MSDF2_BLOCK)
#define MSDF2_VOCAB 202048u
#define MSDF2_CONV_GROUP 16u
#define MSDF2_CONV_GROUPS (MSDF2_HIDDEN / MSDF2_CONV_GROUP)
#define MSDF2_CONV_TAPS 2u
#define MSDF2_CONV_WIDTH (2u * MSDF2_CONV_TAPS * MSDF2_CONV_GROUPS)
#define MSDF2_SELECTOR_RANK 256u
#define MSDF2_TOP_K 16u
#define MSDF2_BRANCH_LEN 4u
#define MSDF2_INGEST_ROWS 256u
#define MSDF2_SPLIT_KEYS 256u
#define MSDF2_SPLITS ((MSDF2_WINDOW + MSDF2_SPLIT_KEYS - 1u) / MSDF2_SPLIT_KEYS)
#define MSDF2_ATTN_THREADS (MSDF2_BLOCK * DSPARK_WARP)
#define MSDF2_SEQUENCES_MAX 256u
#define MSDF2_LAYER_KV ((uint64_t)MSDF2_KV_WIDTH * MSDF2_COLUMNS)
#define MSDF2_SEQUENCE_ELEMENTS (2u * MSDF2_LAYERS * MSDF2_LAYER_KV)
#define MSDF2_SEQUENCE_BYTES (MSDF2_SEQUENCE_ELEMENTS * sizeof(uint16_t))

typedef struct MsDf2Layer { const uint16_t *input_norm, *post_norm, *attn_conv_base, *attn_conv_proj, *q, *k, *v, *o, *q_norm, *k_norm, *mlp_conv_base, *mlp_conv_proj, *gate, *up, *down; } MsDf2Layer;
DSPARK_GRID_DRAFT_STRUCT(MsDf2Draft, MSDF2_BLOCK, MSDF2_WINDOW);
DSPARK_GRID_PICKS_STRUCT(MsDf2Picks, MSDF2_DRAFTS, MSDF2_BRANCH_LEN);

typedef struct MsDf2Forward
{
	MsDf2Draft *host_draft, *draft; MsDf2Picks *host_picks, *picks;
	float *hidden, *partials, *unary, *tail, *edges;
	uint16_t *x, *conv_coeff, *prepared, *q, *q_roped, *k, *v, *attended, *projected, *gate, *up, *act, *mlp, *y, *logits, *sel_hidden;
	SparkDrafterTopkBf16Workspace topk_ws;
	uint32_t *candidates;
} MsDf2Forward;

typedef struct MsDf2State
{
	SparkWeightdLazyPack *pack; SparkGpuStream stream;
	uint32_t multiprocessors, mask_token, heads, kv_heads, head_dim, mlp;
	float epsilon, softmax_scale, output_multiplier, softcap, *rope_inverse, *features_raw;
	const uint16_t *fc, *hidden_norm, *norm, *embed, *head, *selector_hidden, *predecessors, *successors;
	MsDf2Layer layers[MSDF2_LAYERS]; MsDf2Forward forward; SparkDrafterGraphCache graphs;
	uint16_t *host_taps, *taps, *features, *keys_raw, *values_raw, *caches;
	uint32_t *host_positions, *positions;
	DsparkRingPool ring; uint64_t frames, rows;
} MsDf2State;

static SparkStatus MsDf2Shape(MsDf2State *st, const SparkJsonDocument *doc)
{
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config"), ckpt = DsparkMember(doc, cfg, "checkpoint_config");
	const int32_t dflash = DsparkMember(doc, ckpt, "dflash_config"), rope = DsparkMember(doc, ckpt, "rope_parameters");
	const DsparkExpectedU64 exp[] = {
		{ckpt, "hidden_size", MSDF2_HIDDEN}, {ckpt, "num_hidden_layers", MSDF2_LAYERS},
		{ckpt, "sliding_window", MSDF2_SLIDING}, {ckpt, "vocab_size", MSDF2_VOCAB}, {dflash, "block_size", MSDF2_BLOCK},
		{dflash, "conv_group_size", MSDF2_CONV_GROUP}, {dflash, "conv_kernel_size", MSDF2_CONV_TAPS}, {dflash, "selector_rank", MSDF2_SELECTOR_RANK},
		{dflash, "selector_top_k", MSDF2_TOP_K},
	};
	const DsparkExpectedBool fl[] = { {ckpt, "is_causal", false} };
	uint64_t heads = 0u, kv_heads = 0u, head_dim = 0u, mlp = 0u;
	float theta = 0.0f; int32_t tok;
	SparkStatus s = DsparkCheckU64Table(doc, "muse spark dflash2", exp, (uint32_t)(sizeof(exp) / sizeof(exp[0])));
	if ( s == SPARK_STATUS_OK ) s = DsparkCheckBoolTable(doc, "muse spark dflash2", fl, 1u);
	if ( s != SPARK_STATUS_OK ) return s;
	if ( SparkJsonGetUInt64(doc, DsparkMember(doc, ckpt, "num_attention_heads"), &heads) != SPARK_STATUS_OK ||
		SparkJsonGetUInt64(doc, DsparkMember(doc, ckpt, "num_key_value_heads"), &kv_heads) != SPARK_STATUS_OK ||
		SparkJsonGetUInt64(doc, DsparkMember(doc, ckpt, "head_dim"), &head_dim) != SPARK_STATUS_OK ||
		SparkJsonGetUInt64(doc, DsparkMember(doc, ckpt, "intermediate_size"), &mlp) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( (head_dim != 64u && head_dim != 128u) || heads * head_dim != MSDF2_Q_WIDTH || kv_heads * head_dim != MSDF2_KV_WIDTH || mlp == 0u || (mlp % 64u) != 0u )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	st->heads = (uint32_t)heads; st->kv_heads = (uint32_t)kv_heads; st->head_dim = (uint32_t)head_dim; st->mlp = (uint32_t)mlp;
	if ( DsparkMember(doc, dflash, "target_layer_ids") < 0 || SparkJsonGetArrayElementCount(doc, DsparkMember(doc, dflash, "target_layer_ids")) != MSDF2_TAPS )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	s = DsparkCheckStrArray(doc, DsparkMember(doc, ckpt, "layer_types"), MSDF2_LAYERS, "sliding_attention");
	if ( s == SPARK_STATUS_OK ) s = DsparkGetU32Bound(doc, dflash, "mask_token_id", MSDF2_VOCAB, &st->mask_token);
	if ( s == SPARK_STATUS_OK ) s = DsparkGetFloatReq(doc, ckpt, "rms_norm_eps", &st->epsilon, false);
	if ( s != SPARK_STATUS_OK ) return s;
	st->output_multiplier = 0.17677669529663687f; st->softcap = 20.0f;
	tok = DsparkMember(doc, dflash, "output_multiplier");
	if ( tok >= 0 ) (void)SparkJsonGetFloat(doc, tok, &st->output_multiplier);
	tok = DsparkMember(doc, dflash, "final_logit_softcapping");
	if ( tok >= 0 ) (void)SparkJsonGetFloat(doc, tok, &st->softcap);
	tok = DsparkMember(doc, rope, "rope_type");
	if ( tok >= 0 && !SparkJsonStringEquals(doc, tok, "default") ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	s = rope >= 0 ? DsparkGetFloatReq(doc, rope, "rope_theta", &theta, true) : DsparkGetFloatReq(doc, ckpt, "rope_theta", &theta, true);
	if ( s != SPARK_STATUS_OK ) return s;
	st->softmax_scale = (float)(1.0 / sqrt((double)st->head_dim));
	if ( !DSPARK_DEVICE(st->rope_inverse, st->head_dim / 2u) ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return DsparkUploadRopeTable(st->rope_inverse, st->head_dim / 2u, st->head_dim, theta, st->stream);
}

static SparkStatus MsDf2Weights(MsDf2State *st, const char *path)
{
	SparkJsonDocument doc; uint64_t base = 0u; SparkStatus s; memset(&doc, 0, sizeof(doc));
	s = DsparkLoadManifest(path, &doc, &base);
	if ( s == SPARK_STATUS_OK ) s = MsDf2Shape(st, &doc);
	if ( s == SPARK_STATUS_OK )
	{
		const DsparkBf16Spec plain[] = {
			{"fc.weight", (uint64_t)MSDF2_HIDDEN * MSDF2_TAP_WIDTH, &st->fc}, {"hidden_norm.weight", MSDF2_HIDDEN, &st->hidden_norm},
			{"norm.weight", MSDF2_HIDDEN, &st->norm}, {"target.embed", (uint64_t)MSDF2_VOCAB * MSDF2_HIDDEN, &st->embed},
			{"target.head", (uint64_t)MSDF2_VOCAB * MSDF2_HIDDEN, &st->head},
			{"candidate_selector.hidden_projection.weight", (uint64_t)MSDF2_SELECTOR_RANK * MSDF2_HIDDEN, &st->selector_hidden},
			{"candidate_selector.predecessor_codebook", (uint64_t)MSDF2_VOCAB * MSDF2_SELECTOR_RANK, &st->predecessors},
			{"candidate_selector.successor_codebook", (uint64_t)MSDF2_VOCAB * MSDF2_SELECTOR_RANK, &st->successors},
		};
		s = DsparkLoadBf16Table(st->pack, &doc, base, "muse spark dflash2", plain, (uint32_t)(sizeof(plain) / sizeof(plain[0])));
	}
	for ( uint32_t l = 0u; l < MSDF2_LAYERS && s == SPARK_STATUS_OK; l++ )
	{
		MsDf2Layer *w = &st->layers[l];
		const DsparkBf16Spec ts[] = {
			{"input_layernorm.weight", MSDF2_HIDDEN, &w->input_norm}, {"post_attention_layernorm.weight", MSDF2_HIDDEN, &w->post_norm},
			{"attention_conv.base_kernel", (uint64_t)2u * MSDF2_CONV_TAPS * MSDF2_HIDDEN, &w->attn_conv_base},
			{"attention_conv.kernel_projection.weight", (uint64_t)MSDF2_CONV_WIDTH * MSDF2_HIDDEN, &w->attn_conv_proj},
			{"self_attn.q_proj.weight", (uint64_t)MSDF2_Q_WIDTH * MSDF2_HIDDEN, &w->q}, {"self_attn.k_proj.weight", (uint64_t)MSDF2_KV_WIDTH * MSDF2_HIDDEN, &w->k},
			{"self_attn.v_proj.weight", (uint64_t)MSDF2_KV_WIDTH * MSDF2_HIDDEN, &w->v}, {"self_attn.o_proj.weight", (uint64_t)MSDF2_HIDDEN * MSDF2_Q_WIDTH, &w->o},
			{"self_attn.q_norm.weight", st->head_dim, &w->q_norm}, {"self_attn.k_norm.weight", st->head_dim, &w->k_norm},
			{"mlp_conv.base_kernel", (uint64_t)2u * MSDF2_CONV_TAPS * MSDF2_HIDDEN, &w->mlp_conv_base},
			{"mlp_conv.kernel_projection.weight", (uint64_t)MSDF2_CONV_WIDTH * MSDF2_HIDDEN, &w->mlp_conv_proj},
			{"mlp.gate_proj.weight", (uint64_t)st->mlp * MSDF2_HIDDEN, &w->gate}, {"mlp.up_proj.weight", (uint64_t)st->mlp * MSDF2_HIDDEN, &w->up},
			{"mlp.down_proj.weight", (uint64_t)MSDF2_HIDDEN * st->mlp, &w->down},
		};
		s = DsparkLoadPrefixedBf16Table(st->pack, &doc, base, "muse spark dflash2", "layers.%u.%s", l, ts, (uint32_t)(sizeof(ts) / sizeof(ts[0])));
	}
	SparkJsonDocumentDestroy(&doc);
	return s;
}

static SparkStatus MsDf2Scratch(MsDf2State *st, uint64_t ctx_b)
{
	MsDf2Forward *f = &st->forward; int mps = 0;
	if ( !DsparkRingPoolInit(&st->ring, MSDF2_WINDOW, MSDF2_SEQUENCES_MAX, ctx_b, MSDF2_SEQUENCE_ELEMENTS, &st->caches) ||
		SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS ||
		!DSPARK_HOST(st->host_taps, (size_t)MSDF2_INGEST_ROWS * MSDF2_TAP_WIDTH) || !DSPARK_HOST(st->host_positions, MSDF2_INGEST_ROWS) || !DSPARK_HOST(f->host_draft, 1u) || !DSPARK_HOST(f->host_picks, 1u) ||
		!DSPARK_DEVICE(st->taps, (uint64_t)MSDF2_INGEST_ROWS * MSDF2_TAP_WIDTH) || !DSPARK_DEVICE(st->positions, MSDF2_INGEST_ROWS) || !DSPARK_DEVICE(st->features_raw, (uint64_t)MSDF2_INGEST_ROWS * MSDF2_HIDDEN) ||
		!DSPARK_DEVICE(st->features, (uint64_t)MSDF2_INGEST_ROWS * MSDF2_HIDDEN) || !DSPARK_DEVICE(st->keys_raw, (uint64_t)MSDF2_INGEST_ROWS * MSDF2_KV_WIDTH) || !DSPARK_DEVICE(st->values_raw, (uint64_t)MSDF2_INGEST_ROWS * MSDF2_KV_WIDTH) ||
		!DSPARK_DEVICE(f->draft, 1u) || !DSPARK_DEVICE(f->picks, 1u) || !DSPARK_DEVICE(f->hidden, MSDF2_BLOCK * MSDF2_HIDDEN) || !DSPARK_DEVICE(f->x, MSDF2_BLOCK * MSDF2_HIDDEN) ||
		!DSPARK_DEVICE(f->conv_coeff, MSDF2_BLOCK * MSDF2_CONV_WIDTH) || !DSPARK_DEVICE(f->prepared, MSDF2_BLOCK * MSDF2_HIDDEN) || !DSPARK_DEVICE(f->q, MSDF2_BLOCK * MSDF2_Q_WIDTH) ||
		!DSPARK_DEVICE(f->q_roped, MSDF2_BLOCK * MSDF2_Q_WIDTH) || !DSPARK_DEVICE(f->k, MSDF2_BLOCK * MSDF2_KV_WIDTH) || !DSPARK_DEVICE(f->v, MSDF2_BLOCK * MSDF2_KV_WIDTH) ||
		!DSPARK_DEVICE(f->partials, (uint64_t)st->heads * MSDF2_SPLITS * MSDF2_BLOCK * (st->head_dim + 2u)) || !DSPARK_DEVICE(f->attended, MSDF2_BLOCK * MSDF2_Q_WIDTH) ||
		!DSPARK_DEVICE(f->projected, MSDF2_BLOCK * MSDF2_HIDDEN) || !DSPARK_DEVICE(f->gate, (uint64_t)MSDF2_BLOCK * st->mlp) || !DSPARK_DEVICE(f->up, (uint64_t)MSDF2_BLOCK * st->mlp) ||
		!DSPARK_DEVICE(f->act, (uint64_t)MSDF2_BLOCK * st->mlp) || !DSPARK_DEVICE(f->mlp, MSDF2_BLOCK * MSDF2_HIDDEN) || !DSPARK_DEVICE(f->y, MSDF2_BLOCK * MSDF2_HIDDEN) ||
		!DSPARK_DEVICE(f->logits, (uint64_t)MSDF2_DRAFTS * MSDF2_VOCAB) || SparkDrafterTopkBf16Alloc(&f->topk_ws, MSDF2_DRAFTS) != SPARK_STATUS_OK ||
		!DSPARK_DEVICE(f->sel_hidden, MSDF2_DRAFTS * MSDF2_SELECTOR_RANK) || !DSPARK_DEVICE(f->candidates, MSDF2_DRAFTS * MSDF2_TOP_K) ||
		!DSPARK_DEVICE(f->unary, MSDF2_DRAFTS * MSDF2_TOP_K) || !DSPARK_DEVICE(f->tail, MSDF2_DRAFTS) || !DSPARK_DEVICE(f->edges, MSDF2_DRAFTS * MSDF2_TOP_K * MSDF2_TOP_K) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	st->multiprocessors = (uint32_t)mps;
	return SPARK_STATUS_OK;
}

static SparkStatus MsDf2IngestRows(DsparkRingSequence *seq, uint32_t rows, void *ctx)
{
	MsDf2State *st = (MsDf2State *)ctx;
	SparkStatus s = DsparkGemmF32(st->fc, st->taps, st->features_raw, rows, MSDF2_TAP_WIDTH, MSDF2_HIDDEN, st->multiprocessors, st->stream);
	if ( s == SPARK_STATUS_OK && DsparkLaunchRmsF32(st->features_raw, (const uint16_t *)0, st->hidden_norm, st->features, rows, MSDF2_HIDDEN, st->epsilon, st->stream) != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t l = 0u; l < MSDF2_LAYERS && s == SPARK_STATUS_OK; l++ )
	{
		s = DsparkGemm(st->layers[l].k, st->features, st->keys_raw, rows, MSDF2_HIDDEN, MSDF2_KV_WIDTH, st->multiprocessors, st->stream);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(st->layers[l].v, st->features, st->values_raw, rows, MSDF2_HIDDEN, MSDF2_KV_WIDTH, st->multiprocessors, st->stream);
		if ( s != SPARK_STATUS_OK ) break;
		if ( DsparkLaunchHeadNormRopeRing(st->head_dim, st->head_dim, MSDF2_WINDOW, MSDF2_COLUMNS, DSPARK_NORM_F32, st->keys_raw, st->layers[l].k_norm, st->rope_inverse, 1.0f, st->positions, rows, st->kv_heads, st->epsilon, (uint16_t *)0, seq->cache + (uint64_t)(2u * l) * MSDF2_LAYER_KV, (const uint64_t *)0, (const uint32_t *)0, 0ull, 1u, st->stream) != SPARK_GPU_SUCCESS ||
			DsparkLaunchStoreValuesRing(MSDF2_KV_WIDTH, st->head_dim, MSDF2_WINDOW, MSDF2_COLUMNS, st->values_raw, st->positions, (const uint64_t *)0, (const uint32_t *)0, 0ull, seq->cache + (uint64_t)(2u * l + 1u) * MSDF2_LAYER_KV, rows, st->stream) != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( s == SPARK_STATUS_OK && SparkGpuGetLastError() != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	return DsparkSettle(st->stream, s);
}

static SparkStatus MsDf2Ingest(void *o, const SparkTapStreamReaderFrame *fr)
{ MsDf2State *st = (MsDf2State *)o; return DsparkRingIngestFrame(&st->ring, MSDF2_TAPS, MSDF2_HIDDEN, MSDF2_INGEST_ROWS, fr, st->host_taps, st->host_positions, st->taps, st->positions, st->stream, &st->frames, &st->rows, MsDf2IngestRows, st); }

DSPARK_GRID_PREPARE_RING(MsDf2Prepare, MsDf2State, MsDf2Draft, MSDF2_VOCAB, MSDF2_BLOCK, MSDF2_WINDOW, MSDF2_SLIDING, true, MSDF2_SPLIT_KEYS)

static SparkGpuError MsDf2LaunchConv(uint32_t id, const uint16_t *in, const uint16_t *base, const uint16_t *coeff, void *oh, const uint16_t *nw, uint16_t *no, float eps, SparkGpuStream sm)
{ return DSPARK_DRAFTERS(id, MSDF2_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(in), DA_P(base), DA_P(coeff), DA_P(oh), DA_P(nw), DA_P(no), DA_U32(MSDF2_HIDDEN), DA_U32(MSDF2_CONV_GROUP), DA_U32(MSDF2_CONV_WIDTH), DA_F32(eps)); }

static SparkStatus MsDf2RunForward(MsDf2State *st, uint32_t layers, uint32_t splits)
{
	MsDf2Forward *f = &st->forward; const SparkGpuStream sm = st->stream;
	const uint64_t *cp = (const uint64_t *)(const void *)&f->draft->cache;
	const uint32_t q_groups = (st->heads / st->kv_heads) / 4u;
	const uint32_t split_id = st->head_dim == 64u ? DRAFTERSSKL2_draft_ms_split_gqa64_dflash2_256 : DRAFTERSSKL2_draft_split_gqa128_g53f_256;
	SparkStatus s = SPARK_STATUS_OK;
	if ( DsparkLaunchEmbedF32(st->embed, &f->draft->anchor, &f->draft->mask, f->hidden, MSDF2_BLOCK, MSDF2_HIDDEN, sm) != SPARK_GPU_SUCCESS ||
		DsparkLaunchRmsF32(f->hidden, (const uint16_t *)0, st->layers[0].input_norm, f->x, MSDF2_BLOCK, MSDF2_HIDDEN, st->epsilon, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t l = 0u; l < layers && s == SPARK_STATUS_OK; l++ )
	{
		const MsDf2Layer *w = &st->layers[l]; const uint64_t ko = (uint64_t)(2u * l) * MSDF2_LAYER_KV, vo = ko + MSDF2_LAYER_KV;
		if ( (s = DsparkGemm(w->attn_conv_proj, f->x, f->conv_coeff, MSDF2_BLOCK, MSDF2_HIDDEN, MSDF2_CONV_WIDTH, st->multiprocessors, sm)) != SPARK_STATUS_OK ) break;
		if ( MsDf2LaunchConv(DRAFTERSSKL2_draft_g53f_conv_prep_256, f->x, w->attn_conv_base, f->conv_coeff, f->prepared, (const uint16_t *)0, (uint16_t *)0, 0.0f, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		s = DsparkGemm(w->q, f->prepared, f->q, MSDF2_BLOCK, MSDF2_HIDDEN, MSDF2_Q_WIDTH, st->multiprocessors, sm);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(w->k, f->prepared, f->k, MSDF2_BLOCK, MSDF2_HIDDEN, MSDF2_KV_WIDTH, st->multiprocessors, sm);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(w->v, f->prepared, f->v, MSDF2_BLOCK, MSDF2_HIDDEN, MSDF2_KV_WIDTH, st->multiprocessors, sm);
		if ( s != SPARK_STATUS_OK ) break;
		if ( DsparkLaunchHeadNormRopeRing(st->head_dim, st->head_dim, MSDF2_WINDOW, MSDF2_COLUMNS, DSPARK_NORM_F32, f->q, w->q_norm, st->rope_inverse, 1.0f, f->draft->positions, MSDF2_BLOCK, st->heads, st->epsilon, f->q_roped, (uint16_t *)0, cp, &f->draft->block_at, 0ull, 0u, sm) != SPARK_GPU_SUCCESS ||
			DsparkLaunchHeadNormRopeRing(st->head_dim, st->head_dim, MSDF2_WINDOW, MSDF2_COLUMNS, DSPARK_NORM_F32, f->k, w->k_norm, st->rope_inverse, 1.0f, f->draft->positions, MSDF2_BLOCK, st->kv_heads, st->epsilon, (uint16_t *)0, (uint16_t *)0, cp, &f->draft->block_at, ko, 0u, sm) != SPARK_GPU_SUCCESS ||
			DsparkLaunchStoreValuesRing(MSDF2_KV_WIDTH, st->head_dim, MSDF2_WINDOW, MSDF2_COLUMNS, f->v, (const uint32_t *)0, cp, &f->draft->block_at, vo, (uint16_t *)0, MSDF2_BLOCK, sm) != SPARK_GPU_SUCCESS ||
			(splits != 0u && DSPARK_DRAFTERS(split_id, st->kv_heads * q_groups, splits, MSDF2_ATTN_THREADS, 0u, sm, DA_P(f->q_roped), DA_P(cp), DA_P(&f->draft->start), DA_P(&f->draft->block_at), DA_P(&f->draft->masked), DA_P(f->draft->valid), DA_P(0), DA_P(f->partials), DA_U64(ko), DA_U64(MSDF2_LAYER_KV), DA_U32(st->heads), DA_U32(st->kv_heads), DA_U32(q_groups), DA_U32(MSDF2_BLOCK), DA_U32(MSDF2_COLUMNS), DA_U32(MSDF2_SPLIT_KEYS), DA_U32(MSDF2_SPLITS), DA_F32(st->softmax_scale)) != SPARK_GPU_SUCCESS) ||
			DsparkLaunchAttentionMerge(st->heads, st->kv_heads, MSDF2_BLOCK, MSDF2_COLUMNS, st->head_dim, MSDF2_SPLITS, false, false, false, f->q_roped, (const uint16_t *)0, (const uint16_t *)0, ko, vo, cp, &f->draft->block_at, &f->draft->splits, st->softmax_scale, f->partials, f->attended, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (s = DsparkGemm(w->o, f->attended, f->projected, MSDF2_BLOCK, MSDF2_Q_WIDTH, MSDF2_HIDDEN, st->multiprocessors, sm)) != SPARK_STATUS_OK ) break;
		if ( MsDf2LaunchConv(DRAFTERSSKL2_draft_g53f_conv_fin_rms_256, f->projected, w->attn_conv_base, f->conv_coeff, f->hidden, w->post_norm, f->x, st->epsilon, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (s = DsparkGemm(w->mlp_conv_proj, f->x, f->conv_coeff, MSDF2_BLOCK, MSDF2_HIDDEN, MSDF2_CONV_WIDTH, st->multiprocessors, sm)) != SPARK_STATUS_OK ) break;
		if ( MsDf2LaunchConv(DRAFTERSSKL2_draft_g53f_conv_prep_256, f->x, w->mlp_conv_base, f->conv_coeff, f->prepared, (const uint16_t *)0, (uint16_t *)0, 0.0f, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		s = DsparkGemm(w->gate, f->prepared, f->gate, MSDF2_BLOCK, MSDF2_HIDDEN, st->mlp, st->multiprocessors, sm);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(w->up, f->prepared, f->up, MSDF2_BLOCK, MSDF2_HIDDEN, st->mlp, st->multiprocessors, sm);
		if ( s != SPARK_STATUS_OK ) break;
		if ( DsparkLaunchSwiglu(f->gate, f->up, f->act, 2u * st->multiprocessors, MSDF2_BLOCK * st->mlp, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (s = DsparkGemm(w->down, f->act, f->mlp, MSDF2_BLOCK, st->mlp, MSDF2_HIDDEN, st->multiprocessors, sm)) != SPARK_STATUS_OK ) break;
		if ( l + 1u < layers || layers == MSDF2_LAYERS )
		{
			if ( MsDf2LaunchConv(DRAFTERSSKL2_draft_g53f_conv_fin_rms_256, f->mlp, w->mlp_conv_base, f->conv_coeff, f->hidden, l + 1u < layers ? st->layers[l + 1u].input_norm : st->norm, l + 1u < layers ? f->x : f->y, st->epsilon, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( MsDf2LaunchConv(DRAFTERSSKL2_draft_g53f_conv_fin_256, f->mlp, w->mlp_conv_base, f->conv_coeff, f->hidden, (const uint16_t *)0, (uint16_t *)0, 0.0f, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return s != SPARK_STATUS_OK ? s : (SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR);
}

static SparkStatus MsDf2Heads(MsDf2State *st)
{
	MsDf2Forward *f = &st->forward; const SparkGpuStream sm = st->stream; const uint16_t *rows = f->y + MSDF2_HIDDEN;
	const uint32_t logit_n = MSDF2_DRAFTS * MSDF2_VOCAB;
	SparkStatus s = DsparkGemm(st->head, rows, f->logits, MSDF2_DRAFTS, MSDF2_HIDDEN, MSDF2_VOCAB, st->multiprocessors, sm);
	if ( s == SPARK_STATUS_OK && st->softcap > 0.0f )
	{
		const uint32_t sc_blks = (logit_n + 1023u) / 1024u;
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ms_softcap_bf16_256, sc_blks > 4096u ? 4096u : sc_blks, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->logits), DA_U32(logit_n), DA_F32(st->output_multiplier / st->softcap), DA_F32(st->softcap)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( s == SPARK_STATUS_OK ) s = DsparkGemm(st->selector_hidden, rows, f->sel_hidden, MSDF2_DRAFTS, MSDF2_HIDDEN, MSDF2_SELECTOR_RANK, st->multiprocessors, sm);
	if ( s == SPARK_STATUS_OK ) s = SparkDrafterTopkBf16Launch(f->logits, MSDF2_DRAFTS, MSDF2_VOCAB, MSDF2_TOP_K, &f->topk_ws, f->candidates, sm);
	if ( s != SPARK_STATUS_OK ) return s;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_g53f_logits_summary_256, MSDF2_DRAFTS, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->logits), DA_P(f->candidates), DA_P(f->unary), DA_P(f->tail), DA_U32(MSDF2_VOCAB)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_g53f_lattice_256, MSDF2_DRAFTS * MSDF2_TOP_K, 1u, DSPARK_THREADS, 0u, sm, DA_P(&f->draft->anchor), DA_P(f->candidates), DA_P(f->unary), DA_P(f->sel_hidden), DA_P(st->predecessors), DA_P(st->successors), DA_P(f->edges)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_g53f_walk_32, 1u, 1u, DSPARK_WARP, 0u, sm, DA_P(&f->draft->seed), DA_P(f->draft->positions), DA_P(&f->draft->greedy), DA_P(&f->draft->top_k), DA_P(&f->draft->inverse_temperature), DA_P(&f->draft->nucleus), DA_P(&f->draft->tree), DA_P(f->candidates), DA_P(f->tail), DA_P(f->edges), DA_P(f->picks->tokens), DA_P(f->picks->scores), DA_P(&f->picks->branch_tokens[0][0]), DA_P(&f->picks->branch_scores[0][0])) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( SparkGpuMemcpyAsync(f->host_picks, f->picks, sizeof(MsDf2Picks), SPARK_GPU_COPY_DEVICE_TO_HOST, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus MsDf2Close(void *o)
{
	MsDf2State *st = (MsDf2State *)o; if ( st == 0 ) return SPARK_STATUS_OK;
	MsDf2Forward *f = &st->forward;
	void *bufs[] = { f->draft, f->picks, f->hidden, f->x, f->conv_coeff, f->prepared, f->q, f->q_roped, f->k, f->v, f->partials, f->attended, f->projected, f->gate, f->up, f->act, f->mlp, f->y, f->logits, f->sel_hidden, f->candidates, f->unary, f->tail, f->edges, st->caches, st->taps, st->positions, st->features_raw, st->features, st->keys_raw, st->values_raw, st->rope_inverse };
	void *hbufs[] = { f->host_draft, f->host_picks, st->host_taps, st->host_positions };
	return SparkDraftStageClose(st, st->stream, &st->graphs, &f->topk_ws, bufs, (uint32_t)(sizeof(bufs) / sizeof(bufs[0])), hbufs, (uint32_t)(sizeof(hbufs) / sizeof(hbufs[0])), st->pack, &st->ring, 0);
}

static SparkStatus MsDf2InitCb(void *o, const SparkDrafterModuleLane *l)
{ MsDf2State *st = (MsDf2State *)o; SparkStatus s = MsDf2Weights(st, l->pack_path); if ( s == SPARK_STATUS_OK ) s = MsDf2Scratch(st, l->context_bytes); return s == SPARK_STATUS_OK ? DsparkSettle(st->stream, SPARK_STATUS_OK) : s; }

SPARK_DRAFT_STAGE_RING_OPEN(MsDf2, MsDf2State, MSDF2_SEQUENCE_BYTES, "lane %s: the pack %s is not a Muse Spark DFlash2 pack this module reads", MsDf2Close, MsDf2InitCb)

static SparkStatus MsDf2CopyCb(DsparkRingSequence *d, const DsparkRingSequence *s, uint32_t slot, uint32_t n, void *ctx)
{ MsDf2State *st = (MsDf2State *)ctx; return DsparkRingCopyKvRange(MSDF2_LAYERS, st->kv_heads, MSDF2_COLUMNS, st->head_dim, d, s, slot, n, st->stream); }

typedef struct MsDf2ReplayCtx { MsDf2State *state; uint32_t splits; } MsDf2ReplayCtx;
static SparkStatus MsDf2ReplayCb(void *o) { MsDf2ReplayCtx *rc = (MsDf2ReplayCtx *)o; SparkStatus s = MsDf2RunForward(rc->state, MSDF2_LAYERS, rc->splits); return s == SPARK_STATUS_OK ? MsDf2Heads(rc->state) : s; }

static SparkStatus MsDf2Propose(void *o, const SparkDraftServerRequest *req, SparkDraftBridgeNode *nodes, uint32_t cap, uint32_t *count)
{
	MsDf2State *st = (MsDf2State *)o; DsparkRingSequence *seq = 0; SparkDraftProposePlan plan; uint32_t spl = 0u;
	SparkStatus s = SparkDraftStageProposeRingBegin(&st->ring, req, req->position > MSDF2_SLIDING - 1u ? req->position - (MSDF2_SLIDING - 1u) : 0u, MSDF2_DRAFTS, cap, st->stream, MsDf2CopyCb, st, &seq, &plan, count);
	if ( s != SPARK_STATUS_OK ) return s;
	s = MsDf2Prepare(st, seq, req->anchor_token_id, req->position, plan.checked, &req->sampling, plan.tree, &spl);
	if ( s == SPARK_STATUS_OK ) { MsDf2ReplayCtx rc = { st, spl }; s = SparkDrafterGraphRun(&st->graphs, st->stream, (uint64_t)spl, MsDf2ReplayCb, &rc); }
	s = DsparkSettle(st->stream, s);
	if ( s != SPARK_STATUS_OK ) return s;
	const MsDf2Picks *p = st->forward.host_picks;
	*count = DsparkPackGridTree(req->anchor_token_id, plan.source, p->tokens, p->scores, &p->branch_tokens[0][0], &p->branch_scores[0][0], MSDF2_BRANCH_LEN, plan.tree, plan.drafts, plan.requested, plan.limit, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

SPARK_DRAFT_STAGE_EXPORT(msdf2, "muse-spark-dflash2", MsDf2Open, MsDf2Ingest, MsDf2Propose, MsDf2Close)
SPARK_DRAFT_STAGE_RING_CACHE_EXPORT(spark_muse_spark_dflash2_cache, MsDf2State, MSDF2_LAYERS, MSDF2_LAYER_KV)

static SparkStatus MsDf2RunDiag(MsDf2State *st, uint64_t id, uint32_t anchor, uint64_t pos, uint32_t layers, SparkStatus miss)
{
	DsparkRingSequence *seq = st != 0 ? DsparkRingLive(&st->ring, id) : 0; uint32_t spl = 0u; SparkRowSampling greedy; SparkStatus s;
	if ( seq == 0 ) SPARK_FAIL(miss);
	memset(&greedy, 0, sizeof(greedy));
	s = MsDf2Prepare(st, seq, anchor, pos, DsparkRingCheckedFrom(MSDF2_WINDOW, seq, pos > MSDF2_SLIDING - 1u ? pos - (MSDF2_SLIDING - 1u) : 0u, pos), &greedy, 0u, &spl);
	if ( s == SPARK_STATUS_OK ) s = MsDf2RunForward(st, layers, spl);
	return DsparkSettle(st->stream, s);
}

__attribute__((visibility("default"))) SparkStatus spark_muse_spark_dflash2_forward(void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint16_t *y, uint64_t *ns)
{
	MsDf2State *st = (MsDf2State *)o; const uint64_t t0 = SparkMonotonicNs();
	SparkStatus s = MsDf2RunDiag(st, id, anchor, pos, MSDF2_LAYERS, SPARK_STATUS_NOT_FOUND);
	if ( ns != 0 ) *ns = SparkMonotonicNs() - t0;
	return s == SPARK_STATUS_OK && y != 0 ? DsparkReadback(y, st->forward.y, (size_t)MSDF2_BLOCK * MSDF2_HIDDEN * sizeof(uint16_t)) : s;
}

__attribute__((visibility("default"))) SparkStatus spark_muse_spark_dflash2_trace(void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint32_t layers, float *h)
{
	MsDf2State *st = (MsDf2State *)o;
	if ( st == 0 || h == 0 || layers == 0u || layers > MSDF2_LAYERS ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus s = MsDf2RunDiag(st, id, anchor, pos, layers, SPARK_STATUS_INVALID_ARGUMENT);
	return s == SPARK_STATUS_OK ? DsparkReadback(h, st->forward.hidden, (size_t)MSDF2_BLOCK * MSDF2_HIDDEN * sizeof(float)) : s;
}
