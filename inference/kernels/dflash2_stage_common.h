#ifndef SPARKPIPE_DFLASH2_STAGE_COMMON_H
#define SPARKPIPE_DFLASH2_STAGE_COMMON_H
#include "inference/runner/draft_stage.h"
#define DFLASH2_MAX_LAYERS 8u
#define DFLASH2_BLOCK 8u
#define DFLASH2_DRAFTS (DFLASH2_BLOCK - 1u)
#define DFLASH2_WINDOW 2048u
#define DFLASH2_COLUMNS (DFLASH2_WINDOW + DFLASH2_BLOCK)
#define DFLASH2_CONV_GROUP 16u
#define DFLASH2_CONV_TAPS 2u
#define DFLASH2_SELECTOR_RANK 256u
#define DFLASH2_TOP_K 16u
#define DFLASH2_BRANCH_LEN 4u
#define DFLASH2_INGEST_ROWS 256u
#define DFLASH2_SPLIT_KEYS 256u
#define DFLASH2_SPLITS ((DFLASH2_WINDOW + DFLASH2_SPLIT_KEYS - 1u) / DFLASH2_SPLIT_KEYS)
#define DFLASH2_ATTN_THREADS (DFLASH2_BLOCK * DSPARK_WARP)
#define DFLASH2_SEQUENCES_MAX 256u
typedef struct Dflash2Config
{
	uint32_t hidden, tap_hidden, mlp, layers, taps, heads, kv_heads, head_dim, q_width, kv_width, vocab;
	bool causal, default_softcap_after;
	float default_output_multiplier, default_softcap;
	const char *log_tag, *bad_pack_fmt;
} Dflash2Config;
static inline uint32_t Dflash2TapHidden(const Dflash2Config *c)
{
	return c->tap_hidden != 0u ? c->tap_hidden : c->hidden;
}
typedef struct Dflash2Layer
{
	const uint16_t *input_norm, *post_norm, *attn_conv_base, *attn_conv_proj, *q, *k, *v, *o, *q_norm, *k_norm;
	const uint16_t *mlp_conv_base, *mlp_conv_proj, *gate, *up, *down;
} Dflash2Layer;
DSPARK_GRID_DRAFT_STRUCT(Dflash2Draft, DFLASH2_BLOCK, DFLASH2_WINDOW);
DSPARK_GRID_PICKS_STRUCT(Dflash2Picks, DFLASH2_DRAFTS, DFLASH2_BRANCH_LEN);
typedef struct Dflash2Forward
{
	Dflash2Draft *host_draft;
	Dflash2Picks *host_picks;
	Dflash2Draft *draft;
	Dflash2Picks *picks;
	float *hidden, *partials, *unary, *tail, *edges;
	uint16_t *x, *conv_coeff, *prepared, *q, *q_roped, *k, *v, *attended, *projected;
	uint16_t *gate, *up, *act, *mlp, *y, *logits, *sel_hidden;
	uint32_t *candidates;
	SparkDrafterTopkBf16Workspace topk_ws;
} Dflash2Forward;
typedef struct Dflash2State
{
	const Dflash2Config *cfg;
	SparkWeightdLazyPack *pack;
	SparkGpuStream stream;
	uint32_t multiprocessors, mask_token, heads, kv_heads, head_dim, q_width, kv_width, mlp, conv_width;
	uint64_t layer_kv, sequence_elements;
	bool softcap_after;
	float epsilon, softmax_scale, output_multiplier, softcap;
	const uint16_t *fc, *hidden_norm, *norm, *embed, *head, *selector_hidden, *predecessors, *successors;
	Dflash2Layer layers[DFLASH2_MAX_LAYERS];
	Dflash2Forward forward;
	SparkDrafterGraphCache graphs;
	uint16_t *host_taps;
	uint32_t *host_positions;
	float *rope_inverse, *features_raw;
	uint16_t *taps, *features, *keys_raw, *values_raw, *caches;
	uint32_t *positions;
	DsparkRingPool ring;
	uint64_t frames, rows;
} Dflash2State;
_Static_assert(offsetof(Dflash2Forward, topk_ws) - offsetof(Dflash2Forward, draft) == 24u * sizeof(void *), "df_fwd");
_Static_assert(offsetof(Dflash2State, ring) - offsetof(Dflash2State, rope_inverse) == 8u * sizeof(void *), "df_st");
static inline uint64_t Dflash2MinSeqBytes(const Dflash2Config *c)
{
	const uint32_t kvw = c->kv_width != 0u ? c->kv_width : (c->kv_heads * c->head_dim);
	return (uint64_t)2u * c->layers * kvw * DFLASH2_COLUMNS * sizeof(uint16_t);
}
static inline SparkStatus DfGemmBlk(
	const Dflash2State *st, const uint16_t *w, const uint16_t *x, uint16_t *y, uint32_t out_w)
{
	return DsparkGemm(w, x, y, DFLASH2_BLOCK, st->cfg->hidden, out_w, st->multiprocessors, st->stream);
}
static inline bool DfHeadCfgOk(
	const Dflash2Config *c, uint64_t heads, uint64_t kvh, uint64_t hd, uint64_t mlp)
{
	if ( (c->heads != 0u && heads != c->heads) || (c->kv_heads != 0u && kvh != c->kv_heads) )
		return false;
	if ( (c->head_dim != 0u && hd != c->head_dim) || (c->mlp != 0u && mlp != c->mlp) )
		return false;
	if ( (hd != 64u && hd != 128u) || kvh == 0u )
		return false;
	return (heads % kvh) == 0u && ((heads / kvh) % 4u) == 0u;
}
static inline bool DfHeadBoundsOk(
	const Dflash2Config *c, uint64_t heads, uint64_t kvh, uint64_t hd, uint64_t mlp)
{
	if ( heads > UINT32_MAX / hd || kvh > UINT32_MAX / hd || mlp > UINT32_MAX )
		return false;
	if ( (c->q_width != 0u && heads * hd != c->q_width) || (c->kv_width != 0u && kvh * hd != c->kv_width) )
		return false;
	return mlp != 0u && (mlp % 64u) == 0u;
}
static inline SparkStatus DfParseDims(
	Dflash2State *st, const SparkJsonDocument *doc, int32_t ckpt, int32_t dflash)
{
	const Dflash2Config *c = st->cfg;
	uint64_t heads = 0u, kvh = 0u, hd = 0u, mlp = 0u;
	if ( SparkJsonGetUInt64(doc, DsparkMember(doc, ckpt, "num_attention_heads"), &heads) != SPARK_STATUS_OK ||
		SparkJsonGetUInt64(doc, DsparkMember(doc, ckpt, "num_key_value_heads"), &kvh) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( SparkJsonGetUInt64(doc, DsparkMember(doc, ckpt, "head_dim"), &hd) != SPARK_STATUS_OK ||
		SparkJsonGetUInt64(doc, DsparkMember(doc, ckpt, "intermediate_size"), &mlp) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( !DfHeadCfgOk(c, heads, kvh, hd, mlp) || !DfHeadBoundsOk(c, heads, kvh, hd, mlp) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	st->heads = (uint32_t)heads;
	st->kv_heads = (uint32_t)kvh;
	st->head_dim = (uint32_t)hd;
	st->q_width = (uint32_t)(heads * hd);
	st->kv_width = (uint32_t)(kvh * hd);
	st->mlp = (uint32_t)mlp;
	st->conv_width = 2u * DFLASH2_CONV_TAPS * (c->hidden / DFLASH2_CONV_GROUP);
	st->layer_kv = (uint64_t)st->kv_width * DFLASH2_COLUMNS;
	st->sequence_elements = (uint64_t)2u * c->layers * st->layer_kv;
	const int32_t tids = DsparkMember(doc, dflash, "target_layer_ids");
	if ( tids < 0 || SparkJsonGetArrayElementCount(doc, tids) != c->taps )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( c->tap_hidden != 0u )
	{
		uint64_t th = 0u;
		if ( SparkJsonGetUInt64(doc, DsparkMember(doc, ckpt, "target_hidden_size"), &th) != SPARK_STATUS_OK ||
			th != c->tap_hidden )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}
static inline SparkStatus DfJsonOptFloat(
	const SparkJsonDocument *doc, int32_t dflash, int32_t ckpt, const char *key, float *out)
{
	int32_t tok = DsparkMember(doc, dflash, key);
	if ( tok < 0 )
		tok = DsparkMember(doc, ckpt, key);
	if ( tok < 0 )
		return SPARK_STATUS_OK;
	if ( doc->tokens[tok].type == SPARK_JSON_TOKEN_PRIMITIVE && doc->text[doc->tokens[tok].start] == 'n' )
		return SPARK_STATUS_OK;
	if ( SparkJsonGetFloat(doc, tok, out) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}
static inline SparkStatus DfReadSoftcap(
	Dflash2State *st, const SparkJsonDocument *doc, int32_t ckpt, int32_t dflash)
{
	const Dflash2Config *c = st->cfg;
	st->output_multiplier = c->default_output_multiplier;
	st->softcap = c->default_softcap;
	st->softcap_after = c->default_softcap_after;
	if ( DfJsonOptFloat(doc, dflash, ckpt, "output_multiplier", &st->output_multiplier) != SPARK_STATUS_OK ||
		DfJsonOptFloat(doc, dflash, ckpt, "final_logit_softcapping", &st->softcap) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( !isfinite(st->output_multiplier) || st->output_multiplier <= 0.0f )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( !isfinite(st->softcap) || st->softcap < 0.0f )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( st->softcap > 0.0f && (!isfinite(1.0f / st->softcap) || !isfinite(st->output_multiplier / st->softcap)) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	int32_t tok = DsparkMember(doc, dflash, "selector_softcap_mode");
	if ( tok < 0 )
		tok = DsparkMember(doc, ckpt, "selector_softcap_mode");
	if ( tok >= 0 )
	{
		if ( SparkJsonStringEquals(doc, tok, "after_correction") )
			st->softcap_after = true;
		else if ( SparkJsonStringEquals(doc, tok, "before_correction") )
			st->softcap_after = false;
		else
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}
static inline SparkStatus DfReadRope(
	Dflash2State *st, const SparkJsonDocument *doc, int32_t ckpt, int32_t rope)
{
	const int32_t tok = DsparkMember(doc, rope, "rope_type");
	if ( tok >= 0 && !SparkJsonStringEquals(doc, tok, "default") )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	float theta = 0.0f;
	const int32_t rparent = rope >= 0 ? rope : ckpt;
	const SparkStatus s = DsparkGetFloatReq(doc, rparent, "rope_theta", &theta, true);
	if ( s != SPARK_STATUS_OK )
		return s;
	st->softmax_scale = (float)(1.0 / sqrt((double)st->head_dim));
	if ( !DSPARK_DEVICE(st->rope_inverse, st->head_dim / 2u) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return DsparkUploadRopeTable(st->rope_inverse, st->head_dim / 2u, st->head_dim, theta, st->stream);
}
static inline SparkStatus Dflash2ReadShape(Dflash2State *st, const SparkJsonDocument *doc)
{
	const Dflash2Config *c = st->cfg;
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config");
	const int32_t ckpt = DsparkMember(doc, cfg, "checkpoint_config");
	const int32_t dflash = DsparkMember(doc, ckpt, "dflash_config");
	const int32_t rope = DsparkMember(doc, ckpt, "rope_parameters");
	const DsparkExpectedU64 exp[] = {
		{ckpt, "hidden_size", c->hidden}, {ckpt, "num_hidden_layers", c->layers},
		{ckpt, "sliding_window", DFLASH2_WINDOW}, {ckpt, "vocab_size", c->vocab},
		{dflash, "block_size", DFLASH2_BLOCK}, {dflash, "conv_group_size", DFLASH2_CONV_GROUP},
		{dflash, "conv_kernel_size", DFLASH2_CONV_TAPS}, {dflash, "selector_rank", DFLASH2_SELECTOR_RANK},
		{dflash, "selector_top_k", DFLASH2_TOP_K},
	};
	const DsparkExpectedBool fl[] = { {ckpt, "is_causal", c->causal} };
	SparkStatus s = DsparkCheckU64Table(doc, c->log_tag, exp, (uint32_t)(sizeof(exp) / sizeof(exp[0])));
	if ( s == SPARK_STATUS_OK )
		s = DsparkCheckBoolTable(doc, c->log_tag, fl, 1u);
	if ( s == SPARK_STATUS_OK )
		s = DfParseDims(st, doc, ckpt, dflash);
	if ( s == SPARK_STATUS_OK )
		s = DsparkCheckStrArray(doc, DsparkMember(doc, ckpt, "layer_types"), c->layers, "sliding_attention");
	if ( s == SPARK_STATUS_OK )
		s = DsparkGetU32Bound(doc, dflash, "mask_token_id", c->vocab, &st->mask_token);
	if ( s == SPARK_STATUS_OK )
		s = DsparkGetFloatReq(doc, ckpt, "rms_norm_eps", &st->epsilon, true);
	if ( s == SPARK_STATUS_OK )
		s = DfReadSoftcap(st, doc, ckpt, dflash);
	if ( s != SPARK_STATUS_OK )
		return s;
	return DfReadRope(st, doc, ckpt, rope);
}
static inline SparkStatus DfLoadLayerWeights(
	Dflash2State *st, const SparkJsonDocument *doc, uint64_t base, uint32_t l)
{
	const Dflash2Config *c = st->cfg;
	Dflash2Layer *w = &st->layers[l];
	const uint64_t cb_elems = (uint64_t)2u * DFLASH2_CONV_TAPS * c->hidden;
	const DsparkBf16Spec ts[] = {
		{"input_layernorm.weight", c->hidden, &w->input_norm},
		{"post_attention_layernorm.weight", c->hidden, &w->post_norm},
		{"attention_conv.base_kernel", cb_elems, &w->attn_conv_base},
		{"attention_conv.kernel_projection.weight", (uint64_t)st->conv_width * c->hidden, &w->attn_conv_proj},
		{"self_attn.q_proj.weight", (uint64_t)st->q_width * c->hidden, &w->q},
		{"self_attn.k_proj.weight", (uint64_t)st->kv_width * c->hidden, &w->k},
		{"self_attn.v_proj.weight", (uint64_t)st->kv_width * c->hidden, &w->v},
		{"self_attn.o_proj.weight", (uint64_t)c->hidden * st->q_width, &w->o},
		{"self_attn.q_norm.weight", st->head_dim, &w->q_norm},
		{"self_attn.k_norm.weight", st->head_dim, &w->k_norm},
		{"mlp_conv.base_kernel", cb_elems, &w->mlp_conv_base},
		{"mlp_conv.kernel_projection.weight", (uint64_t)st->conv_width * c->hidden, &w->mlp_conv_proj},
		{"mlp.gate_proj.weight", (uint64_t)st->mlp * c->hidden, &w->gate},
		{"mlp.up_proj.weight", (uint64_t)st->mlp * c->hidden, &w->up},
		{"mlp.down_proj.weight", (uint64_t)c->hidden * st->mlp, &w->down},
	};
	const uint32_t n = (uint32_t)(sizeof(ts) / sizeof(ts[0]));
	return DsparkLoadPrefixedBf16Table(st->pack, doc, base, c->log_tag, "layers.%u.%s", l, ts, n);
}
static inline SparkStatus Dflash2Weights(Dflash2State *st, const char *path)
{
	const Dflash2Config *c = st->cfg;
	SparkJsonDocument doc;
	uint64_t base = 0u;
	memset(&doc, 0, sizeof(doc));
	SparkStatus s = DsparkLoadManifest(path, &doc, &base);
	if ( s == SPARK_STATUS_OK )
		s = Dflash2ReadShape(st, &doc);
	if ( s == SPARK_STATUS_OK )
	{
		const uint64_t vh = (uint64_t)c->vocab * c->hidden;
		const uint64_t vc = (uint64_t)c->vocab * DFLASH2_SELECTOR_RANK;
		const DsparkBf16Spec plain[] = {
			{"fc.weight", (uint64_t)c->hidden * c->taps * Dflash2TapHidden(c), &st->fc},
			{"hidden_norm.weight", c->hidden, &st->hidden_norm},
			{"norm.weight", c->hidden, &st->norm},
			{"target.embed", vh, &st->embed},
			{"target.head", vh, &st->head},
			{"candidate_selector.hidden_projection.weight", (uint64_t)DFLASH2_SELECTOR_RANK * c->hidden, &st->selector_hidden},
			{"candidate_selector.predecessor_codebook", vc, &st->predecessors},
			{"candidate_selector.successor_codebook", vc, &st->successors},
		};
		s = DsparkLoadBf16Table(st->pack, &doc, base, c->log_tag, plain, (uint32_t)(sizeof(plain) / sizeof(plain[0])));
	}
	for ( uint32_t l = 0u; l < c->layers && s == SPARK_STATUS_OK; l++ )
		s = DfLoadLayerWeights(st, &doc, base, l);
	SparkJsonDocumentDestroy(&doc);
	return s;
}
static inline bool DfAllocIngest(Dflash2State *st, uint64_t ctx_b)
{
	const Dflash2Config *c = st->cfg;
	const uint32_t tw = c->taps * Dflash2TapHidden(c);
	const uint64_t ih = (uint64_t)DFLASH2_INGEST_ROWS * c->hidden;
	const uint64_t ikv = (uint64_t)DFLASH2_INGEST_ROWS * st->kv_width;
	Dflash2Forward *f = &st->forward;
	int32_t mps = 0;
	if ( !DsparkRingPoolInit(
		&st->ring, DFLASH2_WINDOW, DFLASH2_SEQUENCES_MAX, ctx_b, st->sequence_elements, &st->caches) ||
		SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS )
		return false;
	st->multiprocessors = (uint32_t)mps;
	if ( !DSPARK_HOST(st->host_taps, (size_t)DFLASH2_INGEST_ROWS * tw) ||
		!DSPARK_HOST(st->host_positions, DFLASH2_INGEST_ROWS) ||
		!DSPARK_HOST(f->host_draft, 1u) || !DSPARK_HOST(f->host_picks, 1u) )
		return false;
	if ( !DSPARK_DEVICE(st->taps, (uint64_t)DFLASH2_INGEST_ROWS * tw) ||
		!DSPARK_DEVICE(st->positions, DFLASH2_INGEST_ROWS) || !DSPARK_DEVICE(st->features_raw, ih) )
		return false;
	return DSPARK_DEVICE(st->features, ih) && DSPARK_DEVICE(st->keys_raw, ikv) && DSPARK_DEVICE(st->values_raw, ikv);
}
static inline bool DfAllocFwdCore(Dflash2State *st)
{
	const uint64_t bh = (uint64_t)DFLASH2_BLOCK * st->cfg->hidden;
	const uint64_t bq = (uint64_t)DFLASH2_BLOCK * st->q_width;
	const uint64_t bkv = (uint64_t)DFLASH2_BLOCK * st->kv_width;
	const uint64_t bm = (uint64_t)DFLASH2_BLOCK * st->mlp;
	Dflash2Forward *f = &st->forward;
	if ( !DSPARK_DEVICE(f->draft, 1u) || !DSPARK_DEVICE(f->picks, 1u) || !DSPARK_DEVICE(f->hidden, bh) )
		return false;
	if ( !DSPARK_DEVICE(f->x, bh) || !DSPARK_DEVICE(f->conv_coeff, (uint64_t)DFLASH2_BLOCK * st->conv_width) ||
		!DSPARK_DEVICE(f->prepared, bh) )
		return false;
	if ( !DSPARK_DEVICE(f->q, bq) || !DSPARK_DEVICE(f->q_roped, bq) ||
		!DSPARK_DEVICE(f->k, bkv) || !DSPARK_DEVICE(f->v, bkv) )
		return false;
	if ( !DSPARK_DEVICE(f->partials, (uint64_t)st->heads * DFLASH2_SPLITS * DFLASH2_BLOCK * (st->head_dim + 2u)) ||
		!DSPARK_DEVICE(f->attended, bq) || !DSPARK_DEVICE(f->projected, bh) )
		return false;
	return DSPARK_DEVICE(f->gate, bm) && DSPARK_DEVICE(f->up, bm) &&
		DSPARK_DEVICE(f->act, bm) && DSPARK_DEVICE(f->mlp, bh);
}
static inline bool DfAllocFwdHead(Dflash2State *st)
{
	Dflash2Forward *f = &st->forward;
	const uint64_t bh = (uint64_t)DFLASH2_BLOCK * st->cfg->hidden;
	const uint64_t dt = (uint64_t)DFLASH2_DRAFTS * DFLASH2_TOP_K;
	if ( !DSPARK_DEVICE(f->y, bh) || !DSPARK_DEVICE(f->logits, (uint64_t)DFLASH2_DRAFTS * st->cfg->vocab) )
		return false;
	if ( SparkDrafterTopkBf16Alloc(&f->topk_ws, DFLASH2_DRAFTS) != SPARK_STATUS_OK )
		return false;
	if ( !DSPARK_DEVICE(f->sel_hidden, (uint64_t)DFLASH2_DRAFTS * DFLASH2_SELECTOR_RANK) ||
		!DSPARK_DEVICE(f->candidates, dt) || !DSPARK_DEVICE(f->unary, dt) )
		return false;
	return DSPARK_DEVICE(f->tail, DFLASH2_DRAFTS) && DSPARK_DEVICE(f->edges, dt * DFLASH2_TOP_K);
}
static inline SparkStatus Dflash2Scratch(Dflash2State *st, uint64_t ctx_b)
{
	if ( !DfAllocIngest(st, ctx_b) || !DfAllocFwdCore(st) || !DfAllocFwdHead(st) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}
static inline SparkStatus DfIngestLayerKv(
	Dflash2State *st, DsparkRingSequence *seq, uint32_t rows, uint32_t l)
{
	SparkStatus s = DsparkGemm(
		st->layers[l].k, st->features, st->keys_raw, rows,
		st->cfg->hidden, st->kv_width, st->multiprocessors, st->stream);
	if ( s == SPARK_STATUS_OK )
		s = DsparkGemm(
			st->layers[l].v, st->features, st->values_raw, rows,
			st->cfg->hidden, st->kv_width, st->multiprocessors, st->stream);
	if ( s != SPARK_STATUS_OK )
		return s;
	uint16_t *kc = seq->cache + (uint64_t)(2u * l) * st->layer_kv;
	uint16_t *vc = seq->cache + (uint64_t)(2u * l + 1u) * st->layer_kv;
	const SparkGpuError ek = DsparkLaunchHeadNormRopeRing(
		st->head_dim, st->head_dim, DFLASH2_WINDOW, DFLASH2_COLUMNS, DSPARK_NORM_F32,
		st->keys_raw, st->layers[l].k_norm, st->rope_inverse, 1.0f, st->positions,
		rows, st->kv_heads, st->epsilon, (uint16_t *)0, kc, (const uint64_t *)0,
		(const uint32_t *)0, 0ull, 1u, st->stream);
	const SparkGpuError ev = DsparkLaunchStoreValuesRing(
		st->kv_width, st->head_dim, DFLASH2_WINDOW, DFLASH2_COLUMNS, st->values_raw,
		st->positions, (const uint64_t *)0, (const uint32_t *)0, 0ull, vc, rows, st->stream);
	return (ek == SPARK_GPU_SUCCESS && ev == SPARK_GPU_SUCCESS) ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}
static inline SparkStatus Dflash2IngestRows(DsparkRingSequence *seq, uint32_t rows, void *ctx)
{
	Dflash2State *st = (Dflash2State *)ctx;
	const Dflash2Config *c = st->cfg;
	SparkStatus s = DsparkGemmF32(
		st->fc, st->taps, st->features_raw, rows,
		c->taps * Dflash2TapHidden(c), c->hidden, st->multiprocessors, st->stream);
	if ( s == SPARK_STATUS_OK )
	{
		const SparkGpuError er = DsparkLaunchRmsF32(
			st->features_raw, (const uint16_t *)0, st->hidden_norm,
			st->features, rows, c->hidden, st->epsilon, st->stream);
		if ( er != SPARK_GPU_SUCCESS )
			s = SPARK_STATUS_INTERNAL_ERROR;
	}
	for ( uint32_t l = 0u; l < c->layers && s == SPARK_STATUS_OK; l++ )
		s = DfIngestLayerKv(st, seq, rows, l);
	if ( s == SPARK_STATUS_OK && SparkGpuGetLastError() != SPARK_GPU_SUCCESS )
		s = SPARK_STATUS_INTERNAL_ERROR;
	return DsparkSettle(st->stream, s);
}
static inline SparkStatus Dflash2Ingest(void *o, const SparkTapStreamReaderFrame *fr)
{
	Dflash2State *st = (Dflash2State *)o;
	return DsparkRingIngestFrame(
		&st->ring, st->cfg->taps, Dflash2TapHidden(st->cfg), DFLASH2_INGEST_ROWS, fr,
		st->host_taps, st->host_positions, st->taps, st->positions, st->stream,
		&st->frames, &st->rows, Dflash2IngestRows, st);
}
typedef struct DfPrepareReq
{
	Dflash2State *st;
	DsparkRingSequence *seq;
	uint32_t anchor;
	uint64_t pos;
	uint64_t chk;
	const SparkRowSampling *samp;
	uint32_t tree;
	uint32_t *spl_out;
} DfPrepareReq;
static inline SparkStatus DfPrepareRun(const DfPrepareReq *q)
{
	Dflash2State *st = q->st;
	Dflash2Draft *d = st->forward.host_draft;
	if ( q->anchor >= st->cfg->vocab || q->pos > UINT32_MAX - DFLASH2_BLOCK )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(d, 0, offsetof(Dflash2Draft, valid));
	d->cache = q->seq->cache;
	for ( uint32_t r = 0u; r < DFLASH2_BLOCK; r++ )
		d->positions[r] = (uint32_t)(q->pos + r);
	d->anchor = q->anchor;
	d->mask = st->mask_token;
	d->greedy = q->samp->inverse_temperature > 0.0f ? 0u : 1u;
	d->seed = q->samp->seed;
	d->inverse_temperature = q->samp->inverse_temperature;
	d->nucleus = q->samp->nucleus < 1.0f ? q->samp->nucleus : 0.0f;
	d->top_k = q->samp->top_k;
	d->tree = q->tree;
	DsparkRingSpan(
		DFLASH2_WINDOW, DFLASH2_BLOCK, DFLASH2_WINDOW, true, q->seq, q->chk, q->pos,
		&d->start, &d->block_at, &d->masked, d->valid, sizeof(d->valid));
	d->splits = (d->block_at - d->start + DFLASH2_SPLIT_KEYS - 1u) / DFLASH2_SPLIT_KEYS;
	if ( q->spl_out != 0 )
		*q->spl_out = d->splits;
	const SparkGpuError ec = SparkGpuMemcpyAsync(
		st->forward.draft, d, sizeof(*d), SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream);
	return ec == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}
#define Dflash2Prepare(st_, seq_, anc_, pos_, chk_, samp_, tree_, spl_) \
	DfPrepareRun(&(const DfPrepareReq){ (st_), (seq_), (anc_), (pos_), (chk_), (samp_), (tree_), (spl_) })
typedef struct DfConvReq
{
	const uint16_t *in;
	const uint16_t *base;
	const uint16_t *coeff;
	void *oh;
	const uint16_t *nw;
	uint16_t *no;
	float eps;
} DfConvReq;
static inline SparkGpuError DfConvRun(const Dflash2State *st, uint32_t id, const DfConvReq *q)
{
	return DSPARK_DRAFTERS(
		id, DFLASH2_BLOCK, 1u, DSPARK_THREADS, 0u, st->stream,
		DA_P(q->in), DA_P(q->base), DA_P(q->coeff), DA_P(q->oh), DA_P(q->nw), DA_P(q->no),
		DA_U32(st->cfg->hidden), DA_U32(DFLASH2_CONV_GROUP), DA_U32(st->conv_width), DA_F32(q->eps));
}
#define Dflash2LaunchConv(st_, id_, in_, base_, coeff_, oh_, nw_, no_, eps_) \
	DfConvRun((st_), (id_), &(const DfConvReq){ (in_), (base_), (coeff_), (oh_), (nw_), (no_), (eps_) })
static inline SparkGpuError DfFwdHeadRope(
	const Dflash2State *st, const uint16_t *in, const uint16_t *nw, uint16_t *out, uint64_t ko)
{
	const Dflash2Forward *f = &st->forward;
	const uint64_t *cp = (const uint64_t *)(const void *)&f->draft->cache;
	const uint32_t hcnt = out != 0 ? st->heads : st->kv_heads;
	return DsparkLaunchHeadNormRopeRing(
		st->head_dim, st->head_dim, DFLASH2_WINDOW, DFLASH2_COLUMNS, DSPARK_NORM_F32,
		in, nw, st->rope_inverse, 1.0f, f->draft->positions, DFLASH2_BLOCK, hcnt,
		st->epsilon, out, (uint16_t *)0, cp, &f->draft->block_at, ko, 0u, st->stream);
}
static inline SparkGpuError DfLaunchSplitAttn(const Dflash2State *st, uint64_t ko, uint32_t splits)
{
	if ( splits == 0u )
		return SPARK_GPU_SUCCESS;
	const Dflash2Forward *f = &st->forward;
	const uint64_t *cp = (const uint64_t *)(const void *)&f->draft->cache;
	const uint32_t q_groups = (st->heads / st->kv_heads) / 4u;
	const uint32_t split_id = st->head_dim == 64u
		? DRAFTERSSKL2_draft_ms_split_gqa64_dflash2_256
		: DRAFTERSSKL2_draft_split_gqa128_g53f_256;
	return DSPARK_DRAFTERS(
		split_id, st->kv_heads * q_groups, splits, DFLASH2_ATTN_THREADS, 0u, st->stream,
		DA_P(f->q_roped), DA_P(cp), DA_P(&f->draft->start), DA_P(&f->draft->block_at),
		DA_P(&f->draft->masked), DA_P(f->draft->valid), DA_P(0), DA_P(f->partials),
		DA_U64(ko), DA_U64(st->layer_kv), DA_U32(st->heads), DA_U32(st->kv_heads),
		DA_U32(q_groups), DA_U32(DFLASH2_BLOCK), DA_U32(DFLASH2_COLUMNS),
		DA_U32(DFLASH2_SPLIT_KEYS), DA_U32(DFLASH2_SPLITS), DA_F32(st->softmax_scale));
}
static inline SparkStatus DfLayerQkv(Dflash2State *st, uint32_t l)
{
	Dflash2Forward *f = &st->forward;
	const Dflash2Layer *w = &st->layers[l];
	SparkStatus s = DfGemmBlk(st, w->attn_conv_proj, f->x, f->conv_coeff, st->conv_width);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( Dflash2LaunchConv(
		st, DRAFTERSSKL2_draft_g53f_conv_prep_256, f->x, w->attn_conv_base,
		f->conv_coeff, f->prepared, (const uint16_t *)0, (uint16_t *)0, 0.0f) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	s = DfGemmBlk(st, w->q, f->prepared, f->q, st->q_width);
	if ( s == SPARK_STATUS_OK )
		s = DfGemmBlk(st, w->k, f->prepared, f->k, st->kv_width);
	if ( s == SPARK_STATUS_OK )
		s = DfGemmBlk(st, w->v, f->prepared, f->v, st->kv_width);
	return s;
}
static inline SparkStatus DfLayerAttn(Dflash2State *st, uint32_t l, uint32_t splits)
{
	SparkStatus s = DfLayerQkv(st, l);
	if ( s != SPARK_STATUS_OK )
		return s;
	Dflash2Forward *f = &st->forward;
	const Dflash2Layer *w = &st->layers[l];
	const uint64_t *cp = (const uint64_t *)(const void *)&f->draft->cache;
	const uint64_t ko = (uint64_t)(2u * l) * st->layer_kv;
	const uint64_t vo = ko + st->layer_kv;
	if ( DfFwdHeadRope(st, f->q, w->q_norm, f->q_roped, 0ull) != SPARK_GPU_SUCCESS ||
		DfFwdHeadRope(st, f->k, w->k_norm, (uint16_t *)0, ko) != SPARK_GPU_SUCCESS ||
		DsparkLaunchStoreValuesRing(
			st->kv_width, st->head_dim, DFLASH2_WINDOW, DFLASH2_COLUMNS, f->v, (const uint32_t *)0,
			cp, &f->draft->block_at, vo, (uint16_t *)0, DFLASH2_BLOCK, st->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( DfLaunchSplitAttn(st, ko, splits) != SPARK_GPU_SUCCESS ||
		DsparkLaunchAttentionMerge(
			st->heads, st->kv_heads, DFLASH2_BLOCK, DFLASH2_COLUMNS, st->head_dim, DFLASH2_SPLITS,
			st->cfg->causal, false, false, f->q_roped, (const uint16_t *)0, (const uint16_t *)0,
			ko, vo, cp, &f->draft->block_at, &f->draft->splits, st->softmax_scale,
			f->partials, f->attended, st->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	s = DsparkGemm(
		w->o, f->attended, f->projected, DFLASH2_BLOCK,
		st->q_width, st->cfg->hidden, st->multiprocessors, st->stream);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( Dflash2LaunchConv(
		st, DRAFTERSSKL2_draft_g53f_conv_fin_rms_256, f->projected, w->attn_conv_base,
		f->conv_coeff, f->hidden, w->post_norm, f->x, st->epsilon) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}
static inline SparkStatus DfLayerMlp(Dflash2State *st, uint32_t l, uint32_t layers)
{
	Dflash2Forward *f = &st->forward;
	const Dflash2Layer *w = &st->layers[l];
	SparkStatus s = DfGemmBlk(st, w->mlp_conv_proj, f->x, f->conv_coeff, st->conv_width);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( Dflash2LaunchConv(
		st, DRAFTERSSKL2_draft_g53f_conv_prep_256, f->x, w->mlp_conv_base,
		f->conv_coeff, f->prepared, (const uint16_t *)0, (uint16_t *)0, 0.0f) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	s = DfGemmBlk(st, w->gate, f->prepared, f->gate, st->mlp);
	if ( s == SPARK_STATUS_OK )
		s = DfGemmBlk(st, w->up, f->prepared, f->up, st->mlp);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( DsparkLaunchSwiglu(
		f->gate, f->up, f->act, 2u * st->multiprocessors, DFLASH2_BLOCK * st->mlp, st->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	s = DsparkGemm(
		w->down, f->act, f->mlp, DFLASH2_BLOCK, st->mlp, st->cfg->hidden, st->multiprocessors, st->stream);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( l + 1u < layers || layers == st->cfg->layers )
	{
		const uint16_t *nw = l + 1u < layers ? st->layers[l + 1u].input_norm : st->norm;
		uint16_t *no = l + 1u < layers ? f->x : f->y;
		if ( Dflash2LaunchConv(
			st, DRAFTERSSKL2_draft_g53f_conv_fin_rms_256, f->mlp, w->mlp_conv_base,
			f->conv_coeff, f->hidden, nw, no, st->epsilon) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else if ( Dflash2LaunchConv(
		st, DRAFTERSSKL2_draft_g53f_conv_fin_256, f->mlp, w->mlp_conv_base,
		f->conv_coeff, f->hidden, (const uint16_t *)0, (uint16_t *)0, 0.0f) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}
static inline SparkStatus Dflash2RunForward(Dflash2State *st, uint32_t layers, uint32_t splits)
{
	const Dflash2Config *c = st->cfg;
	Dflash2Forward *f = &st->forward;
	if ( DsparkLaunchEmbedF32(
		st->embed, &f->draft->anchor, &f->draft->mask,
		f->hidden, DFLASH2_BLOCK, c->hidden, st->stream) != SPARK_GPU_SUCCESS ||
		DsparkLaunchRmsF32(
			f->hidden, (const uint16_t *)0, st->layers[0].input_norm,
			f->x, DFLASH2_BLOCK, c->hidden, st->epsilon, st->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus s = SPARK_STATUS_OK;
	for ( uint32_t l = 0u; l < layers && s == SPARK_STATUS_OK; l++ )
	{
		s = DfLayerAttn(st, l, splits);
		if ( s == SPARK_STATUS_OK )
			s = DfLayerMlp(st, l, layers);
	}
	if ( s != SPARK_STATUS_OK )
		return s;
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}
static inline SparkGpuError DfLaunchSoftcap(
	const Dflash2State *st, uint32_t id, void *buf, uint32_t n, float mult)
{
	const uint32_t blks = (n + 1023u) / 1024u;
	const uint32_t gx = (id == DRAFTERSSKL2_draft_ms_softcap_bf16_256 && blks > 4096u) ? 4096u : blks;
	return DSPARK_DRAFTERS(
		id, gx, 1u, DSPARK_THREADS, 0u, st->stream,
		DA_P(buf), DA_U32(n), DA_F32(mult / st->softcap), DA_F32(st->softcap));
}
static inline SparkGpuError DfLaunchWalk(const Dflash2State *st)
{
	const Dflash2Forward *f = &st->forward;
	return DSPARK_DRAFTERS(
		DRAFTERSSKL2_draft_g53f_walk_32, 1u, 1u, DSPARK_WARP, 0u, st->stream,
		DA_P(&f->draft->seed), DA_P(f->draft->positions), DA_P(&f->draft->greedy), DA_P(&f->draft->top_k),
		DA_P(&f->draft->inverse_temperature), DA_P(&f->draft->nucleus), DA_P(&f->draft->tree),
		DA_P(f->candidates), DA_P(f->tail), DA_P(f->edges), DA_P(f->picks->tokens), DA_P(f->picks->scores),
		DA_P(&f->picks->branch_tokens[0][0]), DA_P(&f->picks->branch_scores[0][0]));
}
static inline SparkStatus Dflash2Heads(Dflash2State *st)
{
	const Dflash2Config *c = st->cfg;
	Dflash2Forward *f = &st->forward;
	const SparkGpuStream sm = st->stream;
	const uint16_t *rows = f->y + c->hidden;
	const uint32_t logit_n = DFLASH2_DRAFTS * c->vocab;
	const uint32_t edge_n = DFLASH2_DRAFTS * DFLASH2_TOP_K * DFLASH2_TOP_K;
	const bool has_sc = isfinite(st->softcap) && st->softcap > 0.0f;
	SparkStatus s = DsparkGemm(st->head, rows, f->logits, DFLASH2_DRAFTS, c->hidden, c->vocab, st->multiprocessors, sm);
	if ( s == SPARK_STATUS_OK && has_sc && !st->softcap_after &&
		DfLaunchSoftcap(st, DRAFTERSSKL2_draft_ms_softcap_bf16_256,
			f->logits, logit_n, st->output_multiplier) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( s == SPARK_STATUS_OK )
		s = DsparkGemm(st->selector_hidden, rows, f->sel_hidden, DFLASH2_DRAFTS,
			c->hidden, DFLASH2_SELECTOR_RANK, st->multiprocessors, sm);
	if ( s == SPARK_STATUS_OK )
		s = SparkDrafterTopkBf16Launch(f->logits, DFLASH2_DRAFTS, c->vocab, DFLASH2_TOP_K, &f->topk_ws, f->candidates, sm);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( DSPARK_DRAFTERS(
		DRAFTERSSKL2_draft_g53f_logits_summary_256, DFLASH2_DRAFTS, 1u, DSPARK_THREADS, 0u, sm,
		DA_P(f->logits), DA_P(f->candidates), DA_P(f->unary), DA_P(f->tail), DA_U32(c->vocab)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(
			DRAFTERSSKL2_draft_g53f_lattice_256, DFLASH2_DRAFTS * DFLASH2_TOP_K, 1u, DSPARK_THREADS, 0u, sm,
			DA_P(&f->draft->anchor), DA_P(f->candidates), DA_P(f->unary), DA_P(f->sel_hidden),
			DA_P(st->predecessors), DA_P(st->successors), DA_P(f->edges)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( has_sc && st->softcap_after &&
		DfLaunchSoftcap(st, DRAFTERSSKL2_draft_ms_softcap_f32_256, f->edges, edge_n, 1.0f) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( DfLaunchWalk(st) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( SparkGpuMemcpyAsync(f->host_picks, f->picks, sizeof(Dflash2Picks),
		SPARK_GPU_COPY_DEVICE_TO_HOST, sm) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}
static inline SparkStatus Dflash2Close(void *o)
{
	Dflash2State *st = (Dflash2State *)o;
	if ( st == 0 )
		return SPARK_STATUS_OK;
	Dflash2Forward *f = &st->forward;
	void *bufs[32], *hbufs[4];
	memcpy(bufs, &f->draft, 24u * sizeof(void *));
	memcpy(bufs + 24, &st->rope_inverse, 8u * sizeof(void *));
	memcpy(hbufs, &f->host_draft, 2u * sizeof(void *));
	memcpy(hbufs + 2, &st->host_taps, 2u * sizeof(void *));
	return SparkDraftStageClose(st, st->stream, &st->graphs, &f->topk_ws, bufs, 32u, hbufs, 4u, st->pack, &st->ring, 0);
}
static inline SparkStatus Dflash2InitCb(void *o, const SparkDrafterModuleLane *l)
{
	Dflash2State *st = (Dflash2State *)o;
	SparkStatus s = Dflash2Weights(st, l->pack_path);
	if ( s == SPARK_STATUS_OK )
		s = Dflash2Scratch(st, l->context_bytes);
	return s == SPARK_STATUS_OK ? DsparkSettle(st->stream, SPARK_STATUS_OK) : s;
}
static inline uint32_t Dflash2CapCb(const void *o)
{
	return ((const Dflash2State *)o)->ring.capacity;
}
static inline Dflash2State *dflash2_open_alloc(const Dflash2Config *cfg)
{
	Dflash2State *st = (Dflash2State *)calloc(1u, sizeof(*st));
	if ( st != 0 )
		st->cfg = cfg;
	return st;
}
static inline SparkStatus Dflash2Open(
	const Dflash2Config *cfg, const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind)
{
	Dflash2State *st = dflash2_open_alloc(cfg);
	SparkWeightdLazyPack **pk = st != 0 ? &st->pack : 0;
	SparkGpuStream *sm = st != 0 ? &st->stream : 0;
	return DsparkDrafterOpen(
		lane, Dflash2MinSeqBytes(cfg), "lane %s has a context cap below one sequence's window",
		cfg->bad_pack_fmt, true, state_out, bind, st, pk, sm, Dflash2Close, Dflash2InitCb, Dflash2CapCb);
}
static inline SparkStatus Dflash2CopyCb(
	DsparkRingSequence *d, const DsparkRingSequence *s, uint32_t slot, uint32_t n, void *ctx)
{
	Dflash2State *st = (Dflash2State *)ctx;
	return DsparkRingCopyKvRange(
		st->cfg->layers, st->kv_heads, DFLASH2_COLUMNS, st->head_dim, d, s, slot, n, st->stream);
}
typedef struct Dflash2ReplayCtx
{
	Dflash2State *state;
	uint32_t splits;
} Dflash2ReplayCtx;
static inline SparkStatus Dflash2ReplayCb(void *o)
{
	Dflash2ReplayCtx *rc = (Dflash2ReplayCtx *)o;
	SparkStatus s = Dflash2RunForward(rc->state, rc->state->cfg->layers, rc->splits);
	return s == SPARK_STATUS_OK ? Dflash2Heads(rc->state) : s;
}
static inline uint64_t DfMinWinPos(uint64_t pos)
{
	return pos > DFLASH2_WINDOW - 1u ? pos - (DFLASH2_WINDOW - 1u) : 0u;
}
static inline SparkStatus DfExecPropose(
	Dflash2State *st, DsparkRingSequence *seq, const SparkDraftServerRequest *req, const SparkDraftProposePlan *plan)
{
	uint32_t spl = 0u;
	SparkStatus s = Dflash2Prepare(
		st, seq, req->anchor_token_id, req->position, plan->checked, &req->sampling, plan->tree, &spl);
	if ( s == SPARK_STATUS_OK )
	{
		Dflash2ReplayCtx rc = { st, spl };
		s = SparkDrafterGraphRun(&st->graphs, st->stream, (uint64_t)spl, Dflash2ReplayCb, &rc);
	}
	return DsparkSettle(st->stream, s);
}
static inline SparkStatus Dflash2Propose(
	void *o, const SparkDraftServerRequest *req, SparkDraftBridgeNode *nodes, uint32_t cap, uint32_t *count)
{
	Dflash2State *st = (Dflash2State *)o;
	DsparkRingSequence *seq = 0;
	SparkDraftProposePlan plan;
	SparkStatus s = SparkDraftStageProposeRingBegin(
		&st->ring, req, DfMinWinPos(req->position), DFLASH2_DRAFTS, cap,
		st->stream, Dflash2CopyCb, st, &seq, &plan, count);
	if ( s == SPARK_STATUS_OK )
		s = DfExecPropose(st, seq, req, &plan);
	if ( s != SPARK_STATUS_OK )
		return s;
	const Dflash2Picks *p = st->forward.host_picks;
	*count = DsparkPackGridTree(
		req->anchor_token_id, plan.source, p->tokens, p->scores, &p->branch_tokens[0][0],
		&p->branch_scores[0][0], DFLASH2_BRANCH_LEN, plan.tree, plan.drafts, plan.requested, plan.limit, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}
typedef struct DfDiagArgs
{
	void *o;
	uint64_t id;
	uint32_t u0;
	uint64_t pos;
	uint32_t layers;
	void *p0;
	void *p1;
	int64_t *ipos;
} DfDiagArgs;
static inline SparkStatus DfRunDiag(const DfDiagArgs *a, SparkStatus miss)
{
	Dflash2State *st = (Dflash2State *)a->o;
	DsparkRingSequence *seq = st != 0 ? DsparkRingLive(&st->ring, a->id) : 0;
	if ( seq == 0 )
		SPARK_FAIL(miss);
	SparkRowSampling greedy;
	memset(&greedy, 0, sizeof(greedy));
	uint32_t spl = 0u;
	const uint64_t min_p = DfMinWinPos(a->pos);
	const uint64_t chk = DsparkRingCheckedFrom(DFLASH2_WINDOW, seq, min_p, a->pos);
	SparkStatus s = Dflash2Prepare(st, seq, a->u0, a->pos, chk, &greedy, 0u, &spl);
	if ( s == SPARK_STATUS_OK )
		s = Dflash2RunForward(st, a->layers, spl);
	return DsparkSettle(st->stream, s);
}
static inline SparkStatus DfCacheDiagRun(const DfDiagArgs *a)
{
	Dflash2State *st = (Dflash2State *)a->o;
	if ( st == 0 )
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	return DsparkRingCacheReadback(
		&st->ring, st->cfg->layers, st->layer_kv, a->id, a->u0, (uint16_t *)a->p0, (uint16_t *)a->p1, a->ipos);
}
static inline SparkStatus DfFwdDiagRun(const DfDiagArgs *a)
{
	Dflash2State *st = (Dflash2State *)a->o;
	const uint64_t t0 = SparkMonotonicNs();
	DfDiagArgs q = *a;
	q.layers = st != 0 ? st->cfg->layers : 0u;
	SparkStatus s = DfRunDiag(&q, SPARK_STATUS_NOT_FOUND);
	if ( a->p1 != 0 )
		*(uint64_t *)a->p1 = SparkMonotonicNs() - t0;
	if ( s == SPARK_STATUS_OK && a->p0 != 0 )
		return DsparkReadback(a->p0, st->forward.y, (size_t)DFLASH2_BLOCK * st->cfg->hidden * sizeof(uint16_t));
	return s;
}
static inline SparkStatus DfTraceDiagRun(const DfDiagArgs *a)
{
	Dflash2State *st = (Dflash2State *)a->o;
	if ( st == 0 || a->p0 == 0 || a->layers == 0u || a->layers > st->cfg->layers )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus s = DfRunDiag(a, SPARK_STATUS_INVALID_ARGUMENT);
	if ( s != SPARK_STATUS_OK )
		return s;
	return DsparkReadback(a->p0, st->forward.hidden, (size_t)DFLASH2_BLOCK * st->cfg->hidden * sizeof(float));
}
#define Dflash2CacheDiag(o_, id_, l_, k_, v_, pos_) \
	DfCacheDiagRun(&(const DfDiagArgs){ (o_), (id_), (l_), 0u, 0u, (k_), (v_), (pos_) })
#define Dflash2ForwardDiag(o_, id_, anc_, pos_, y_, ns_) \
	DfFwdDiagRun(&(const DfDiagArgs){ (o_), (id_), (anc_), (pos_), 0u, (y_), (ns_), 0 })
#define Dflash2TraceDiag(o_, id_, anc_, pos_, lay_, h_) \
	DfTraceDiagRun(&(const DfDiagArgs){ (o_), (id_), (anc_), (pos_), (lay_), (h_), 0, 0 })
#define SPARK_DFLASH2_STAGE_EXPORT(PREFIX, NAME_STR, CFG, EXPORT_SYM) \
	static SparkStatus PREFIX##Open(const SparkDrafterModuleLane *l, void **s, SparkDrafterModuleBind *b) \
	{ \
		return Dflash2Open(&(CFG), l, s, b); \
	} \
	SPARK_DRAFT_STAGE_EXPORT(PREFIX, NAME_STR, PREFIX##Open, Dflash2Ingest, Dflash2Propose, Dflash2Close) \
	__attribute__((visibility("default"))) SparkStatus spark_##EXPORT_SYM##_cache( \
		void *o, uint64_t id, uint32_t l, uint16_t *k, uint16_t *v, int64_t *p) \
	{ \
		return Dflash2CacheDiag(o, id, l, k, v, p); \
	} \
	__attribute__((visibility("default"))) SparkStatus spark_##EXPORT_SYM##_forward( \
		void *o, uint64_t id, uint32_t a, uint64_t p, uint16_t *y, uint64_t *ns) \
	{ \
		return Dflash2ForwardDiag(o, id, a, p, y, ns); \
	} \
	__attribute__((visibility("default"))) SparkStatus spark_##EXPORT_SYM##_trace( \
		void *o, uint64_t id, uint32_t a, uint64_t p, uint32_t l, float *h) \
	{ \
		return Dflash2TraceDiag(o, id, a, p, l, h); \
	}
#endif
