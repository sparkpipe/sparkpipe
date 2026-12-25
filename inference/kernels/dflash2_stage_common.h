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

static inline uint32_t Dflash2TapHidden(const Dflash2Config *c) { return c->tap_hidden != 0u ? c->tap_hidden : c->hidden; }

typedef struct Dflash2Layer
{
	const uint16_t *input_norm, *post_norm, *attn_conv_base, *attn_conv_proj, *q, *k, *v, *o, *q_norm, *k_norm;
	const uint16_t *mlp_conv_base, *mlp_conv_proj, *gate, *up, *down;
} Dflash2Layer;

DSPARK_GRID_DRAFT_STRUCT(Dflash2Draft, DFLASH2_BLOCK, DFLASH2_WINDOW);
DSPARK_GRID_PICKS_STRUCT(Dflash2Picks, DFLASH2_DRAFTS, DFLASH2_BRANCH_LEN);

typedef struct Dflash2Forward
{
	Dflash2Draft *host_draft, *draft;
	Dflash2Picks *host_picks, *picks;
	float *hidden, *partials, *unary, *tail, *edges;
	uint16_t *x, *conv_coeff, *prepared, *q, *q_roped, *k, *v, *attended, *projected, *gate, *up, *act, *mlp, *y, *logits, *sel_hidden;
	SparkDrafterTopkBf16Workspace topk_ws;
	uint32_t *candidates;
} Dflash2Forward;

typedef struct Dflash2State
{
	const Dflash2Config *cfg;
	SparkWeightdLazyPack *pack;
	SparkGpuStream stream;
	uint32_t multiprocessors, mask_token, heads, kv_heads, head_dim, q_width, kv_width, mlp, conv_width;
	uint64_t layer_kv, sequence_elements;
	bool softcap_after;
	float epsilon, softmax_scale, output_multiplier, softcap, *rope_inverse, *features_raw;
	const uint16_t *fc, *hidden_norm, *norm, *embed, *head, *selector_hidden, *predecessors, *successors;
	Dflash2Layer layers[DFLASH2_MAX_LAYERS];
	Dflash2Forward forward;
	SparkDrafterGraphCache graphs;
	uint16_t *host_taps, *taps, *features, *keys_raw, *values_raw, *caches;
	uint32_t *host_positions, *positions;
	DsparkRingPool ring;
	uint64_t frames, rows;
} Dflash2State;

static inline uint64_t Dflash2MinSeqBytes(const Dflash2Config *c)
{
	const uint32_t kvw = c->kv_width != 0u ? c->kv_width : (c->kv_heads * c->head_dim);
	return (uint64_t)2u * c->layers * kvw * DFLASH2_COLUMNS * sizeof(uint16_t);
}

static inline SparkStatus Dflash2ReadShape(Dflash2State *st, const SparkJsonDocument *doc)
{
	const Dflash2Config *c = st->cfg;
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config"), ckpt = DsparkMember(doc, cfg, "checkpoint_config");
	const int32_t dflash = DsparkMember(doc, ckpt, "dflash_config"), rope = DsparkMember(doc, ckpt, "rope_parameters");
	const DsparkExpectedU64 exp[] = {
		{ckpt, "hidden_size", c->hidden}, {ckpt, "num_hidden_layers", c->layers},
		{ckpt, "sliding_window", DFLASH2_WINDOW}, {ckpt, "vocab_size", c->vocab}, {dflash, "block_size", DFLASH2_BLOCK},
		{dflash, "conv_group_size", DFLASH2_CONV_GROUP}, {dflash, "conv_kernel_size", DFLASH2_CONV_TAPS},
		{dflash, "selector_rank", DFLASH2_SELECTOR_RANK}, {dflash, "selector_top_k", DFLASH2_TOP_K},
	};
	const DsparkExpectedBool fl[] = { {ckpt, "is_causal", c->causal} };
	uint64_t heads = 0u, kv_heads = 0u, head_dim = 0u, mlp = 0u;
	float theta = 0.0f;
	int32_t tok;
	SparkStatus s = DsparkCheckU64Table(doc, c->log_tag, exp, (uint32_t)(sizeof(exp) / sizeof(exp[0])));
	if ( s == SPARK_STATUS_OK ) s = DsparkCheckBoolTable(doc, c->log_tag, fl, 1u);
	if ( s != SPARK_STATUS_OK ) return s;
	if ( SparkJsonGetUInt64(doc, DsparkMember(doc, ckpt, "num_attention_heads"), &heads) != SPARK_STATUS_OK ||
		SparkJsonGetUInt64(doc, DsparkMember(doc, ckpt, "num_key_value_heads"), &kv_heads) != SPARK_STATUS_OK ||
		SparkJsonGetUInt64(doc, DsparkMember(doc, ckpt, "head_dim"), &head_dim) != SPARK_STATUS_OK ||
		SparkJsonGetUInt64(doc, DsparkMember(doc, ckpt, "intermediate_size"), &mlp) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( (c->heads != 0u && heads != c->heads) || (c->kv_heads != 0u && kv_heads != c->kv_heads) ||
		(c->head_dim != 0u && head_dim != c->head_dim) || (c->mlp != 0u && mlp != c->mlp) ||
		(head_dim != 64u && head_dim != 128u) || kv_heads == 0u || (heads % kv_heads) != 0u || ((heads / kv_heads) % 4u) != 0u ||
		heads > UINT32_MAX / head_dim || kv_heads > UINT32_MAX / head_dim || mlp > UINT32_MAX ||
		(c->q_width != 0u && heads * head_dim != c->q_width) || (c->kv_width != 0u && kv_heads * head_dim != c->kv_width) ||
		mlp == 0u || (mlp % 64u) != 0u )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	st->heads = (uint32_t)heads; st->kv_heads = (uint32_t)kv_heads; st->head_dim = (uint32_t)head_dim;
	st->q_width = (uint32_t)(heads * head_dim); st->kv_width = (uint32_t)(kv_heads * head_dim); st->mlp = (uint32_t)mlp;
	st->conv_width = 2u * DFLASH2_CONV_TAPS * (c->hidden / DFLASH2_CONV_GROUP);
	st->layer_kv = (uint64_t)st->kv_width * DFLASH2_COLUMNS;
	st->sequence_elements = (uint64_t)2u * c->layers * st->layer_kv;
	if ( DsparkMember(doc, dflash, "target_layer_ids") < 0 || SparkJsonGetArrayElementCount(doc, DsparkMember(doc, dflash, "target_layer_ids")) != c->taps )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( c->tap_hidden != 0u )
	{
		uint64_t th = 0u;
		if ( SparkJsonGetUInt64(doc, DsparkMember(doc, ckpt, "target_hidden_size"), &th) != SPARK_STATUS_OK || th != c->tap_hidden )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	s = DsparkCheckStrArray(doc, DsparkMember(doc, ckpt, "layer_types"), c->layers, "sliding_attention");
	if ( s == SPARK_STATUS_OK ) s = DsparkGetU32Bound(doc, dflash, "mask_token_id", c->vocab, &st->mask_token);
	if ( s == SPARK_STATUS_OK ) s = DsparkGetFloatReq(doc, ckpt, "rms_norm_eps", &st->epsilon, true);
	if ( s != SPARK_STATUS_OK ) return s;
	st->output_multiplier = c->default_output_multiplier; st->softcap = c->default_softcap; st->softcap_after = c->default_softcap_after;
	tok = DsparkMember(doc, dflash, "output_multiplier");
	if ( tok < 0 ) tok = DsparkMember(doc, ckpt, "output_multiplier");
	if ( tok >= 0 && !(doc->tokens[tok].type == SPARK_JSON_TOKEN_PRIMITIVE && doc->text[doc->tokens[tok].start] == 'n') &&
		(SparkJsonGetFloat(doc, tok, &st->output_multiplier) != SPARK_STATUS_OK || !isfinite(st->output_multiplier) || st->output_multiplier <= 0.0f) ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	tok = DsparkMember(doc, dflash, "final_logit_softcapping");
	if ( tok < 0 ) tok = DsparkMember(doc, ckpt, "final_logit_softcapping");
	if ( tok >= 0 && !(doc->tokens[tok].type == SPARK_JSON_TOKEN_PRIMITIVE && doc->text[doc->tokens[tok].start] == 'n') &&
		SparkJsonGetFloat(doc, tok, &st->softcap) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( !isfinite(st->output_multiplier) || st->output_multiplier <= 0.0f || !isfinite(st->softcap) || st->softcap < 0.0f ||
		(st->softcap > 0.0f && (!isfinite(1.0f / st->softcap) || !isfinite(st->output_multiplier / st->softcap))) ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	tok = DsparkMember(doc, dflash, "selector_softcap_mode");
	if ( tok < 0 ) tok = DsparkMember(doc, ckpt, "selector_softcap_mode");
	if ( tok >= 0 )
	{
		if ( SparkJsonStringEquals(doc, tok, "after_correction") ) st->softcap_after = true;
		else if ( SparkJsonStringEquals(doc, tok, "before_correction") ) st->softcap_after = false;
		else SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	tok = DsparkMember(doc, rope, "rope_type");
	if ( tok >= 0 && !SparkJsonStringEquals(doc, tok, "default") ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	s = rope >= 0 ? DsparkGetFloatReq(doc, rope, "rope_theta", &theta, true) : DsparkGetFloatReq(doc, ckpt, "rope_theta", &theta, true);
	if ( s != SPARK_STATUS_OK ) return s;
	st->softmax_scale = (float)(1.0 / sqrt((double)st->head_dim));
	if ( !DSPARK_DEVICE(st->rope_inverse, st->head_dim / 2u) ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return DsparkUploadRopeTable(st->rope_inverse, st->head_dim / 2u, st->head_dim, theta, st->stream);
}

static inline SparkStatus Dflash2Weights(Dflash2State *st, const char *path)
{
	const Dflash2Config *c = st->cfg;
	SparkJsonDocument doc; uint64_t base = 0u; SparkStatus s; memset(&doc, 0, sizeof(doc));
	s = DsparkLoadManifest(path, &doc, &base);
	if ( s == SPARK_STATUS_OK ) s = Dflash2ReadShape(st, &doc);
	if ( s == SPARK_STATUS_OK )
	{
		const DsparkBf16Spec plain[] = {
			{"fc.weight", (uint64_t)c->hidden * c->taps * Dflash2TapHidden(c), &st->fc},
			{"hidden_norm.weight", c->hidden, &st->hidden_norm}, {"norm.weight", c->hidden, &st->norm},
			{"target.embed", (uint64_t)c->vocab * c->hidden, &st->embed}, {"target.head", (uint64_t)c->vocab * c->hidden, &st->head},
			{"candidate_selector.hidden_projection.weight", (uint64_t)DFLASH2_SELECTOR_RANK * c->hidden, &st->selector_hidden},
			{"candidate_selector.predecessor_codebook", (uint64_t)c->vocab * DFLASH2_SELECTOR_RANK, &st->predecessors},
			{"candidate_selector.successor_codebook", (uint64_t)c->vocab * DFLASH2_SELECTOR_RANK, &st->successors},
		};
		s = DsparkLoadBf16Table(st->pack, &doc, base, c->log_tag, plain, (uint32_t)(sizeof(plain) / sizeof(plain[0])));
	}
	for ( uint32_t l = 0u; l < c->layers && s == SPARK_STATUS_OK; l++ )
	{
		Dflash2Layer *w = &st->layers[l];
		const DsparkBf16Spec ts[] = {
			{"input_layernorm.weight", c->hidden, &w->input_norm}, {"post_attention_layernorm.weight", c->hidden, &w->post_norm},
			{"attention_conv.base_kernel", (uint64_t)2u * DFLASH2_CONV_TAPS * c->hidden, &w->attn_conv_base},
			{"attention_conv.kernel_projection.weight", (uint64_t)st->conv_width * c->hidden, &w->attn_conv_proj},
			{"self_attn.q_proj.weight", (uint64_t)st->q_width * c->hidden, &w->q}, {"self_attn.k_proj.weight", (uint64_t)st->kv_width * c->hidden, &w->k},
			{"self_attn.v_proj.weight", (uint64_t)st->kv_width * c->hidden, &w->v}, {"self_attn.o_proj.weight", (uint64_t)c->hidden * st->q_width, &w->o},
			{"self_attn.q_norm.weight", st->head_dim, &w->q_norm}, {"self_attn.k_norm.weight", st->head_dim, &w->k_norm},
			{"mlp_conv.base_kernel", (uint64_t)2u * DFLASH2_CONV_TAPS * c->hidden, &w->mlp_conv_base},
			{"mlp_conv.kernel_projection.weight", (uint64_t)st->conv_width * c->hidden, &w->mlp_conv_proj},
			{"mlp.gate_proj.weight", (uint64_t)st->mlp * c->hidden, &w->gate}, {"mlp.up_proj.weight", (uint64_t)st->mlp * c->hidden, &w->up},
			{"mlp.down_proj.weight", (uint64_t)c->hidden * st->mlp, &w->down},
		};
		s = DsparkLoadPrefixedBf16Table(st->pack, &doc, base, c->log_tag, "layers.%u.%s", l, ts, (uint32_t)(sizeof(ts) / sizeof(ts[0])));
	}
	SparkJsonDocumentDestroy(&doc);
	return s;
}

static inline SparkStatus Dflash2Scratch(Dflash2State *st, uint64_t ctx_b)
{
	const Dflash2Config *c = st->cfg;
	const uint32_t tw = c->taps * Dflash2TapHidden(c);
	Dflash2Forward *f = &st->forward; int mps = 0;
	if ( !DsparkRingPoolInit(&st->ring, DFLASH2_WINDOW, DFLASH2_SEQUENCES_MAX, ctx_b, st->sequence_elements, &st->caches) ||
		SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS ||
		!DSPARK_HOST(st->host_taps, (size_t)DFLASH2_INGEST_ROWS * tw) || !DSPARK_HOST(st->host_positions, DFLASH2_INGEST_ROWS) ||
		!DSPARK_HOST(f->host_draft, 1u) || !DSPARK_HOST(f->host_picks, 1u) ||
		!DSPARK_DEVICE(st->taps, (uint64_t)DFLASH2_INGEST_ROWS * tw) || !DSPARK_DEVICE(st->positions, DFLASH2_INGEST_ROWS) ||
		!DSPARK_DEVICE(st->features_raw, (uint64_t)DFLASH2_INGEST_ROWS * c->hidden) || !DSPARK_DEVICE(st->features, (uint64_t)DFLASH2_INGEST_ROWS * c->hidden) ||
		!DSPARK_DEVICE(st->keys_raw, (uint64_t)DFLASH2_INGEST_ROWS * st->kv_width) || !DSPARK_DEVICE(st->values_raw, (uint64_t)DFLASH2_INGEST_ROWS * st->kv_width) ||
		!DSPARK_DEVICE(f->draft, 1u) || !DSPARK_DEVICE(f->picks, 1u) || !DSPARK_DEVICE(f->hidden, (uint64_t)DFLASH2_BLOCK * c->hidden) ||
		!DSPARK_DEVICE(f->x, (uint64_t)DFLASH2_BLOCK * c->hidden) || !DSPARK_DEVICE(f->conv_coeff, (uint64_t)DFLASH2_BLOCK * st->conv_width) ||
		!DSPARK_DEVICE(f->prepared, (uint64_t)DFLASH2_BLOCK * c->hidden) || !DSPARK_DEVICE(f->q, (uint64_t)DFLASH2_BLOCK * st->q_width) ||
		!DSPARK_DEVICE(f->q_roped, (uint64_t)DFLASH2_BLOCK * st->q_width) || !DSPARK_DEVICE(f->k, (uint64_t)DFLASH2_BLOCK * st->kv_width) ||
		!DSPARK_DEVICE(f->v, (uint64_t)DFLASH2_BLOCK * st->kv_width) || !DSPARK_DEVICE(f->partials, (uint64_t)st->heads * DFLASH2_SPLITS * DFLASH2_BLOCK * (st->head_dim + 2u)) ||
		!DSPARK_DEVICE(f->attended, (uint64_t)DFLASH2_BLOCK * st->q_width) || !DSPARK_DEVICE(f->projected, (uint64_t)DFLASH2_BLOCK * c->hidden) ||
		!DSPARK_DEVICE(f->gate, (uint64_t)DFLASH2_BLOCK * st->mlp) || !DSPARK_DEVICE(f->up, (uint64_t)DFLASH2_BLOCK * st->mlp) ||
		!DSPARK_DEVICE(f->act, (uint64_t)DFLASH2_BLOCK * st->mlp) || !DSPARK_DEVICE(f->mlp, (uint64_t)DFLASH2_BLOCK * c->hidden) ||
		!DSPARK_DEVICE(f->y, (uint64_t)DFLASH2_BLOCK * c->hidden) || !DSPARK_DEVICE(f->logits, (uint64_t)DFLASH2_DRAFTS * c->vocab) ||
		SparkDrafterTopkBf16Alloc(&f->topk_ws, DFLASH2_DRAFTS) != SPARK_STATUS_OK ||
		!DSPARK_DEVICE(f->sel_hidden, (uint64_t)DFLASH2_DRAFTS * DFLASH2_SELECTOR_RANK) || !DSPARK_DEVICE(f->candidates, (uint64_t)DFLASH2_DRAFTS * DFLASH2_TOP_K) ||
		!DSPARK_DEVICE(f->unary, (uint64_t)DFLASH2_DRAFTS * DFLASH2_TOP_K) || !DSPARK_DEVICE(f->tail, DFLASH2_DRAFTS) ||
		!DSPARK_DEVICE(f->edges, (uint64_t)DFLASH2_DRAFTS * DFLASH2_TOP_K * DFLASH2_TOP_K) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	st->multiprocessors = (uint32_t)mps;
	return SPARK_STATUS_OK;
}

static inline SparkStatus Dflash2IngestRows(DsparkRingSequence *seq, uint32_t rows, void *ctx)
{
	Dflash2State *st = (Dflash2State *)ctx; const Dflash2Config *c = st->cfg;
	SparkStatus s = DsparkGemmF32(st->fc, st->taps, st->features_raw, rows, c->taps * Dflash2TapHidden(c), c->hidden, st->multiprocessors, st->stream);
	if ( s == SPARK_STATUS_OK && DsparkLaunchRmsF32(st->features_raw, (const uint16_t *)0, st->hidden_norm, st->features, rows, c->hidden, st->epsilon, st->stream) != SPARK_GPU_SUCCESS )
		s = SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t l = 0u; l < c->layers && s == SPARK_STATUS_OK; l++ )
	{
		s = DsparkGemm(st->layers[l].k, st->features, st->keys_raw, rows, c->hidden, st->kv_width, st->multiprocessors, st->stream);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(st->layers[l].v, st->features, st->values_raw, rows, c->hidden, st->kv_width, st->multiprocessors, st->stream);
		if ( s != SPARK_STATUS_OK ) break;
		if ( DsparkLaunchHeadNormRopeRing(st->head_dim, st->head_dim, DFLASH2_WINDOW, DFLASH2_COLUMNS, DSPARK_NORM_F32, st->keys_raw, st->layers[l].k_norm, st->rope_inverse, 1.0f, st->positions, rows, st->kv_heads, st->epsilon, (uint16_t *)0, seq->cache + (uint64_t)(2u * l) * st->layer_kv, (const uint64_t *)0, (const uint32_t *)0, 0ull, 1u, st->stream) != SPARK_GPU_SUCCESS ||
			DsparkLaunchStoreValuesRing(st->kv_width, st->head_dim, DFLASH2_WINDOW, DFLASH2_COLUMNS, st->values_raw, st->positions, (const uint64_t *)0, (const uint32_t *)0, 0ull, seq->cache + (uint64_t)(2u * l + 1u) * st->layer_kv, rows, st->stream) != SPARK_GPU_SUCCESS )
			s = SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( s == SPARK_STATUS_OK && SparkGpuGetLastError() != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	return DsparkSettle(st->stream, s);
}

static inline SparkStatus Dflash2Ingest(void *o, const SparkTapStreamReaderFrame *fr)
{
	Dflash2State *st = (Dflash2State *)o;
	return DsparkRingIngestFrame(&st->ring, st->cfg->taps, Dflash2TapHidden(st->cfg), DFLASH2_INGEST_ROWS, fr, st->host_taps, st->host_positions, st->taps, st->positions, st->stream, &st->frames, &st->rows, Dflash2IngestRows, st);
}

static inline SparkStatus Dflash2Prepare(Dflash2State *st, DsparkRingSequence *seq, uint32_t anchor, uint64_t pos, uint64_t chk,
	const SparkRowSampling *samp, uint32_t tree, uint32_t *spl_out)
{
	Dflash2Draft *d = st->forward.host_draft;
	if ( anchor >= st->cfg->vocab || pos > UINT32_MAX - DFLASH2_BLOCK ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(d, 0, offsetof(Dflash2Draft, valid)); d->cache = seq->cache;
	for ( uint32_t r = 0u; r < DFLASH2_BLOCK; r++ ) d->positions[r] = (uint32_t)(pos + r);
	d->anchor = anchor; d->mask = st->mask_token; d->greedy = samp->inverse_temperature > 0.0f ? 0u : 1u; d->seed = samp->seed;
	d->inverse_temperature = samp->inverse_temperature; d->nucleus = samp->nucleus < 1.0f ? samp->nucleus : 0.0f; d->top_k = samp->top_k; d->tree = tree;
	DsparkRingSpan(DFLASH2_WINDOW, DFLASH2_BLOCK, DFLASH2_WINDOW, true, seq, chk, pos, &d->start, &d->block_at, &d->masked, d->valid, sizeof(d->valid));
	d->splits = (d->block_at - d->start + DFLASH2_SPLIT_KEYS - 1u) / DFLASH2_SPLIT_KEYS;
	if ( spl_out != 0 ) *spl_out = d->splits;
	if ( SparkGpuMemcpyAsync(st->forward.draft, d, sizeof(*d), SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkGpuError Dflash2LaunchConv(const Dflash2State *st, uint32_t id, const uint16_t *in, const uint16_t *base, const uint16_t *coeff, void *oh, const uint16_t *nw, uint16_t *no, float eps)
{
	return DSPARK_DRAFTERS(id, DFLASH2_BLOCK, 1u, DSPARK_THREADS, 0u, st->stream, DA_P(in), DA_P(base), DA_P(coeff), DA_P(oh), DA_P(nw), DA_P(no),
		DA_U32(st->cfg->hidden), DA_U32(DFLASH2_CONV_GROUP), DA_U32(st->conv_width), DA_F32(eps));
}

static inline SparkStatus Dflash2RunForward(Dflash2State *st, uint32_t layers, uint32_t splits)
{
	const Dflash2Config *c = st->cfg; Dflash2Forward *f = &st->forward; const SparkGpuStream sm = st->stream;
	const uint64_t *cp = (const uint64_t *)(const void *)&f->draft->cache;
	const uint32_t q_groups = (st->heads / st->kv_heads) / 4u;
	const uint32_t split_id = st->head_dim == 64u ? DRAFTERSSKL2_draft_ms_split_gqa64_dflash2_256 : DRAFTERSSKL2_draft_split_gqa128_g53f_256;
	SparkStatus s = SPARK_STATUS_OK;
	if ( DsparkLaunchEmbedF32(st->embed, &f->draft->anchor, &f->draft->mask, f->hidden, DFLASH2_BLOCK, c->hidden, sm) != SPARK_GPU_SUCCESS ||
		DsparkLaunchRmsF32(f->hidden, (const uint16_t *)0, st->layers[0].input_norm, f->x, DFLASH2_BLOCK, c->hidden, st->epsilon, sm) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t l = 0u; l < layers && s == SPARK_STATUS_OK; l++ )
	{
		const Dflash2Layer *w = &st->layers[l]; const uint64_t ko = (uint64_t)(2u * l) * st->layer_kv, vo = ko + st->layer_kv;
		if ( (s = DsparkGemm(w->attn_conv_proj, f->x, f->conv_coeff, DFLASH2_BLOCK, c->hidden, st->conv_width, st->multiprocessors, sm)) != SPARK_STATUS_OK ) break;
		if ( Dflash2LaunchConv(st, DRAFTERSSKL2_draft_g53f_conv_prep_256, f->x, w->attn_conv_base, f->conv_coeff, f->prepared, (const uint16_t *)0, (uint16_t *)0, 0.0f) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		s = DsparkGemm(w->q, f->prepared, f->q, DFLASH2_BLOCK, c->hidden, st->q_width, st->multiprocessors, sm);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(w->k, f->prepared, f->k, DFLASH2_BLOCK, c->hidden, st->kv_width, st->multiprocessors, sm);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(w->v, f->prepared, f->v, DFLASH2_BLOCK, c->hidden, st->kv_width, st->multiprocessors, sm);
		if ( s != SPARK_STATUS_OK ) break;
		if ( DsparkLaunchHeadNormRopeRing(st->head_dim, st->head_dim, DFLASH2_WINDOW, DFLASH2_COLUMNS, DSPARK_NORM_F32, f->q, w->q_norm, st->rope_inverse, 1.0f, f->draft->positions, DFLASH2_BLOCK, st->heads, st->epsilon, f->q_roped, (uint16_t *)0, cp, &f->draft->block_at, 0ull, 0u, sm) != SPARK_GPU_SUCCESS ||
			DsparkLaunchHeadNormRopeRing(st->head_dim, st->head_dim, DFLASH2_WINDOW, DFLASH2_COLUMNS, DSPARK_NORM_F32, f->k, w->k_norm, st->rope_inverse, 1.0f, f->draft->positions, DFLASH2_BLOCK, st->kv_heads, st->epsilon, (uint16_t *)0, (uint16_t *)0, cp, &f->draft->block_at, ko, 0u, sm) != SPARK_GPU_SUCCESS ||
			DsparkLaunchStoreValuesRing(st->kv_width, st->head_dim, DFLASH2_WINDOW, DFLASH2_COLUMNS, f->v, (const uint32_t *)0, cp, &f->draft->block_at, vo, (uint16_t *)0, DFLASH2_BLOCK, sm) != SPARK_GPU_SUCCESS ||
			(splits != 0u && DSPARK_DRAFTERS(split_id, st->kv_heads * q_groups, splits, DFLASH2_ATTN_THREADS, 0u, sm, DA_P(f->q_roped), DA_P(cp), DA_P(&f->draft->start), DA_P(&f->draft->block_at), DA_P(&f->draft->masked), DA_P(f->draft->valid), DA_P(0), DA_P(f->partials), DA_U64(ko), DA_U64(st->layer_kv), DA_U32(st->heads), DA_U32(st->kv_heads), DA_U32(q_groups), DA_U32(DFLASH2_BLOCK), DA_U32(DFLASH2_COLUMNS), DA_U32(DFLASH2_SPLIT_KEYS), DA_U32(DFLASH2_SPLITS), DA_F32(st->softmax_scale)) != SPARK_GPU_SUCCESS) ||
			DsparkLaunchAttentionMerge(st->heads, st->kv_heads, DFLASH2_BLOCK, DFLASH2_COLUMNS, st->head_dim, DFLASH2_SPLITS, c->causal, false, false, f->q_roped, (const uint16_t *)0, (const uint16_t *)0, ko, vo, cp, &f->draft->block_at, &f->draft->splits, st->softmax_scale, f->partials, f->attended, sm) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (s = DsparkGemm(w->o, f->attended, f->projected, DFLASH2_BLOCK, st->q_width, c->hidden, st->multiprocessors, sm)) != SPARK_STATUS_OK ) break;
		if ( Dflash2LaunchConv(st, DRAFTERSSKL2_draft_g53f_conv_fin_rms_256, f->projected, w->attn_conv_base, f->conv_coeff, f->hidden, w->post_norm, f->x, st->epsilon) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (s = DsparkGemm(w->mlp_conv_proj, f->x, f->conv_coeff, DFLASH2_BLOCK, c->hidden, st->conv_width, st->multiprocessors, sm)) != SPARK_STATUS_OK ) break;
		if ( Dflash2LaunchConv(st, DRAFTERSSKL2_draft_g53f_conv_prep_256, f->x, w->mlp_conv_base, f->conv_coeff, f->prepared, (const uint16_t *)0, (uint16_t *)0, 0.0f) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		s = DsparkGemm(w->gate, f->prepared, f->gate, DFLASH2_BLOCK, c->hidden, st->mlp, st->multiprocessors, sm);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(w->up, f->prepared, f->up, DFLASH2_BLOCK, c->hidden, st->mlp, st->multiprocessors, sm);
		if ( s != SPARK_STATUS_OK ) break;
		if ( DsparkLaunchSwiglu(f->gate, f->up, f->act, 2u * st->multiprocessors, DFLASH2_BLOCK * st->mlp, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( (s = DsparkGemm(w->down, f->act, f->mlp, DFLASH2_BLOCK, st->mlp, c->hidden, st->multiprocessors, sm)) != SPARK_STATUS_OK ) break;
		if ( l + 1u < layers || layers == c->layers )
		{
			if ( Dflash2LaunchConv(st, DRAFTERSSKL2_draft_g53f_conv_fin_rms_256, f->mlp, w->mlp_conv_base, f->conv_coeff, f->hidden, l + 1u < layers ? st->layers[l + 1u].input_norm : st->norm, l + 1u < layers ? f->x : f->y, st->epsilon) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( Dflash2LaunchConv(st, DRAFTERSSKL2_draft_g53f_conv_fin_256, f->mlp, w->mlp_conv_base, f->conv_coeff, f->hidden, (const uint16_t *)0, (uint16_t *)0, 0.0f) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return s != SPARK_STATUS_OK ? s : (SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR);
}

static inline SparkStatus Dflash2Heads(Dflash2State *st)
{
	const Dflash2Config *c = st->cfg; Dflash2Forward *f = &st->forward; const SparkGpuStream sm = st->stream;
	const uint16_t *rows = f->y + c->hidden;
	const uint32_t logit_n = DFLASH2_DRAFTS * c->vocab, edge_n = DFLASH2_DRAFTS * DFLASH2_TOP_K * DFLASH2_TOP_K;
	SparkStatus s = DsparkGemm(st->head, rows, f->logits, DFLASH2_DRAFTS, c->hidden, c->vocab, st->multiprocessors, sm);
	if ( s == SPARK_STATUS_OK && isfinite(st->softcap) && st->softcap > 0.0f && !st->softcap_after )
	{
		const uint32_t blks = (logit_n + 1023u) / 1024u;
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ms_softcap_bf16_256, blks > 4096u ? 4096u : blks, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->logits), DA_U32(logit_n), DA_F32(st->output_multiplier / st->softcap), DA_F32(st->softcap)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( s == SPARK_STATUS_OK ) s = DsparkGemm(st->selector_hidden, rows, f->sel_hidden, DFLASH2_DRAFTS, c->hidden, DFLASH2_SELECTOR_RANK, st->multiprocessors, sm);
	if ( s == SPARK_STATUS_OK ) s = SparkDrafterTopkBf16Launch(f->logits, DFLASH2_DRAFTS, c->vocab, DFLASH2_TOP_K, &f->topk_ws, f->candidates, sm);
	if ( s != SPARK_STATUS_OK ) return s;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_g53f_logits_summary_256, DFLASH2_DRAFTS, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->logits), DA_P(f->candidates), DA_P(f->unary), DA_P(f->tail), DA_U32(c->vocab)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_g53f_lattice_256, DFLASH2_DRAFTS * DFLASH2_TOP_K, 1u, DSPARK_THREADS, 0u, sm, DA_P(&f->draft->anchor), DA_P(f->candidates), DA_P(f->unary), DA_P(f->sel_hidden), DA_P(st->predecessors), DA_P(st->successors), DA_P(f->edges)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( isfinite(st->softcap) && st->softcap > 0.0f && st->softcap_after &&
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ms_softcap_f32_256, (edge_n + 1023u) / 1024u, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->edges), DA_U32(edge_n), DA_F32(1.0f / st->softcap), DA_F32(st->softcap)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_g53f_walk_32, 1u, 1u, DSPARK_WARP, 0u, sm, DA_P(&f->draft->seed), DA_P(f->draft->positions), DA_P(&f->draft->greedy), DA_P(&f->draft->top_k), DA_P(&f->draft->inverse_temperature), DA_P(&f->draft->nucleus), DA_P(&f->draft->tree), DA_P(f->candidates), DA_P(f->tail), DA_P(f->edges), DA_P(f->picks->tokens), DA_P(f->picks->scores), DA_P(&f->picks->branch_tokens[0][0]), DA_P(&f->picks->branch_scores[0][0])) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( SparkGpuMemcpyAsync(f->host_picks, f->picks, sizeof(Dflash2Picks), SPARK_GPU_COPY_DEVICE_TO_HOST, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus Dflash2Close(void *o)
{
	Dflash2State *st = (Dflash2State *)o; if ( st == 0 ) return SPARK_STATUS_OK;
	Dflash2Forward *f = &st->forward;
	void *bufs[] = { f->draft, f->picks, f->hidden, f->x, f->conv_coeff, f->prepared, f->q, f->q_roped, f->k, f->v, f->partials, f->attended, f->projected, f->gate, f->up, f->act, f->mlp, f->y, f->logits, f->sel_hidden, f->candidates, f->unary, f->tail, f->edges, st->caches, st->taps, st->positions, st->features_raw, st->features, st->keys_raw, st->values_raw, st->rope_inverse };
	void *hbufs[] = { f->host_draft, f->host_picks, st->host_taps, st->host_positions };
	return SparkDraftStageClose(st, st->stream, &st->graphs, &f->topk_ws, bufs, (uint32_t)(sizeof(bufs) / sizeof(bufs[0])), hbufs, (uint32_t)(sizeof(hbufs) / sizeof(hbufs[0])), st->pack, &st->ring, 0);
}

static inline SparkStatus Dflash2InitCb(void *o, const SparkDrafterModuleLane *l)
{
	Dflash2State *st = (Dflash2State *)o;
	SparkStatus s = Dflash2Weights(st, l->pack_path);
	if ( s == SPARK_STATUS_OK ) s = Dflash2Scratch(st, l->context_bytes);
	return s == SPARK_STATUS_OK ? DsparkSettle(st->stream, SPARK_STATUS_OK) : s;
}

static inline uint32_t Dflash2CapCb(const void *o) { return ((const Dflash2State *)o)->ring.capacity; }

static inline SparkStatus Dflash2Open(const Dflash2Config *cfg, const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind)
{
	Dflash2State *st = (Dflash2State *)calloc(1u, sizeof(*st));
	if ( st != 0 ) st->cfg = cfg;
	return DsparkDrafterOpen(lane, Dflash2MinSeqBytes(cfg), "lane %s has a context cap below one sequence's window", cfg->bad_pack_fmt, true, state_out, bind, st, st != 0 ? &st->pack : 0, st != 0 ? &st->stream : 0, Dflash2Close, Dflash2InitCb, Dflash2CapCb);
}

static inline SparkStatus Dflash2CopyCb(DsparkRingSequence *d, const DsparkRingSequence *s, uint32_t slot, uint32_t n, void *ctx)
{
	Dflash2State *st = (Dflash2State *)ctx;
	return DsparkRingCopyKvRange(st->cfg->layers, st->kv_heads, DFLASH2_COLUMNS, st->head_dim, d, s, slot, n, st->stream);
}

typedef struct Dflash2ReplayCtx { Dflash2State *state; uint32_t splits; } Dflash2ReplayCtx;

static inline SparkStatus Dflash2ReplayCb(void *o)
{
	Dflash2ReplayCtx *rc = (Dflash2ReplayCtx *)o;
	SparkStatus s = Dflash2RunForward(rc->state, rc->state->cfg->layers, rc->splits);
	return s == SPARK_STATUS_OK ? Dflash2Heads(rc->state) : s;
}

static inline SparkStatus Dflash2Propose(void *o, const SparkDraftServerRequest *req, SparkDraftBridgeNode *nodes, uint32_t cap, uint32_t *count)
{
	Dflash2State *st = (Dflash2State *)o; DsparkRingSequence *seq = 0; SparkDraftProposePlan plan; uint32_t spl = 0u;
	SparkStatus s = SparkDraftStageProposeRingBegin(&st->ring, req, req->position > DFLASH2_WINDOW - 1u ? req->position - (DFLASH2_WINDOW - 1u) : 0u, DFLASH2_DRAFTS, cap, st->stream, Dflash2CopyCb, st, &seq, &plan, count);
	if ( s != SPARK_STATUS_OK ) return s;
	s = Dflash2Prepare(st, seq, req->anchor_token_id, req->position, plan.checked, &req->sampling, plan.tree, &spl);
	if ( s == SPARK_STATUS_OK ) { Dflash2ReplayCtx rc = { st, spl }; s = SparkDrafterGraphRun(&st->graphs, st->stream, (uint64_t)spl, Dflash2ReplayCb, &rc); }
	s = DsparkSettle(st->stream, s);
	if ( s != SPARK_STATUS_OK ) return s;
	const Dflash2Picks *p = st->forward.host_picks;
	*count = DsparkPackGridTree(req->anchor_token_id, plan.source, p->tokens, p->scores, &p->branch_tokens[0][0], &p->branch_scores[0][0], DFLASH2_BRANCH_LEN, plan.tree, plan.drafts, plan.requested, plan.limit, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

static inline SparkStatus Dflash2RunDiag(Dflash2State *st, uint64_t id, uint32_t anchor, uint64_t pos, uint32_t layers, SparkStatus miss)
{
	DsparkRingSequence *seq = st != 0 ? DsparkRingLive(&st->ring, id) : 0; uint32_t spl = 0u; SparkRowSampling greedy; SparkStatus s;
	if ( seq == 0 ) SPARK_FAIL(miss);
	memset(&greedy, 0, sizeof(greedy));
	s = Dflash2Prepare(st, seq, anchor, pos, DsparkRingCheckedFrom(DFLASH2_WINDOW, seq, pos > DFLASH2_WINDOW - 1u ? pos - (DFLASH2_WINDOW - 1u) : 0u, pos), &greedy, 0u, &spl);
	if ( s == SPARK_STATUS_OK ) s = Dflash2RunForward(st, layers, spl);
	return DsparkSettle(st->stream, s);
}

static inline SparkStatus Dflash2CacheDiag(void *o, uint64_t id, uint32_t l, uint16_t *k, uint16_t *v, int64_t *pos)
{
	Dflash2State *st = (Dflash2State *)o;
	if ( st == 0 ) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	return DsparkRingCacheReadback(&st->ring, st->cfg->layers, st->layer_kv, id, l, k, v, pos);
}

static inline SparkStatus Dflash2ForwardDiag(void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint16_t *y, uint64_t *ns)
{
	Dflash2State *st = (Dflash2State *)o; const uint64_t t0 = SparkMonotonicNs();
	SparkStatus s = Dflash2RunDiag(st, id, anchor, pos, st != 0 ? st->cfg->layers : 0u, SPARK_STATUS_NOT_FOUND);
	if ( ns != 0 ) *ns = SparkMonotonicNs() - t0;
	return s == SPARK_STATUS_OK && y != 0 ? DsparkReadback(y, st->forward.y, (size_t)DFLASH2_BLOCK * st->cfg->hidden * sizeof(uint16_t)) : s;
}

static inline SparkStatus Dflash2TraceDiag(void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint32_t layers, float *h)
{
	Dflash2State *st = (Dflash2State *)o;
	if ( st == 0 || h == 0 || layers == 0u || layers > st->cfg->layers ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus s = Dflash2RunDiag(st, id, anchor, pos, layers, SPARK_STATUS_INVALID_ARGUMENT);
	return s == SPARK_STATUS_OK ? DsparkReadback(h, st->forward.hidden, (size_t)DFLASH2_BLOCK * st->cfg->hidden * sizeof(float)) : s;
}

#define SPARK_DFLASH2_STAGE_EXPORT(PREFIX, NAME_STR, CFG, EXPORT_SYM) \
	static SparkStatus PREFIX##Open(const SparkDrafterModuleLane *l, void **s, SparkDrafterModuleBind *b) { return Dflash2Open(&(CFG), l, s, b); } \
	SPARK_DRAFT_STAGE_EXPORT(PREFIX, NAME_STR, PREFIX##Open, Dflash2Ingest, Dflash2Propose, Dflash2Close) \
	__attribute__((visibility("default"))) SparkStatus spark_##EXPORT_SYM##_cache(void *o, uint64_t id, uint32_t l, uint16_t *k, uint16_t *v, int64_t *p) { return Dflash2CacheDiag(o, id, l, k, v, p); } \
	__attribute__((visibility("default"))) SparkStatus spark_##EXPORT_SYM##_forward(void *o, uint64_t id, uint32_t a, uint64_t p, uint16_t *y, uint64_t *ns) { return Dflash2ForwardDiag(o, id, a, p, y, ns); } \
	__attribute__((visibility("default"))) SparkStatus spark_##EXPORT_SYM##_trace(void *o, uint64_t id, uint32_t a, uint64_t p, uint32_t l, float *h) { return Dflash2TraceDiag(o, id, a, p, l, h); }

#endif
