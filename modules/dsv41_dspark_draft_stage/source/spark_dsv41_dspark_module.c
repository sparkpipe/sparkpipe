#include "inference/runner/draft_stage.h"
#include "inference/kernels/topk_exact_plan.h"
#include "skl2_norm_embedded.h"
#include "skl2_route_embedded.h"

#define DS41_HIDDEN 5120u
#define DS41_TAPS 3u
#define DS41_TAP_WIDTH (DS41_TAPS * DS41_HIDDEN)
#define DS41_STAGES 3u
#define DS41_LAYERS 40u
#define DS41_HEADS 64u
#define DS41_HEAD_DIM 512u
#define DS41_ROPE 64u
#define DS41_QUERY_RANK 1280u
#define DS41_QUERY_WIDTH (DS41_HEADS * DS41_HEAD_DIM)
#define DS41_GROUPS 8u
#define DS41_GROUP_WIDTH (DS41_QUERY_WIDTH / DS41_GROUPS)
#define DS41_O_RANK 1024u
#define DS41_O_WIDTH (DS41_GROUPS * DS41_O_RANK)
#define DS41_WINDOW 128u
#define DS41_BLOCK 5u
#define DS41_BRANCHES 2u
#define DS41_BRANCH_LEN 3u
#define DS41_VOCAB 129280u
#define DS41_MARKOV 256u
#define DS41_EXPERTS 128u
#define DS41_ACTIVE 3u
#define DS41_PAIRS (DS41_BLOCK * DS41_ACTIVE)
#define DS41_MOE 2304u
#define DS41_HC 4u
#define DS41_HC_MIX ((2u + DS41_HC) * DS41_HC)
#define DS41_HC_TASKS (DS41_HC_MIX + 1u)
#define DS41_HC_PARTIALS (DS41_HC_TASKS * 8u)
#define DS41_HC_FLAT (DS41_HC * DS41_HIDDEN)
#define DS41_SINKHORN 20u
#define DS41_CONFIDENCE (DS41_HIDDEN + DS41_MARKOV)
#define DS41_SAMPLED 64u
#define DS41_QDQ 32u
#define DS41_INGEST_ROWS DS41_WINDOW
#define DS41_LINEAR_ROWS DSPARK_SKINNY_ROWS_WIDE
#define DS41_TOPK_CHUNK 2048u
#define DS41_EXPERT_NEURONS 64u
#define DS41_SEQUENCES_MAX 1024u
#define DS41_RING_ELEMENTS ((uint64_t)DS41_STAGES * DS41_WINDOW * DS41_HEAD_DIM)
#define DS41_RING_BYTES (DS41_RING_ELEMENTS * sizeof(uint16_t))
#define DS41_STAGE_RING (DS41_WINDOW * DS41_HEAD_DIM)
#define DS41_EXPERT_PARTS 6u

typedef char ds41_check_active[(DS41_ACTIVE == 3u) ? 1 : -1];
typedef struct Ds41Matrix { const uint8_t *weight, *scale; uint8_t *rows_scale; uint32_t rows, columns; } Ds41Matrix;
typedef struct Ds41Stage { const float *sink, *gate_bias, *hc_attn_fn, *hc_attn_base, *hc_attn_scale, *hc_ffn_fn, *hc_ffn_base, *hc_ffn_scale; const uint16_t *q_norm, *kv_norm, *attn_norm, *ffn_norm, *gate; Ds41Matrix wq_a, wq_b, wkv, wo_a, wo_b, shared_w1, shared_w2, shared_w3; const uint8_t *const *experts; } Ds41Stage;
typedef struct Ds41Draft { const uint16_t *ring; uint64_t seed; uint32_t positions[DS41_BLOCK], anchor, noise, greedy, tree, drafts, top_k; float inverse_temperature, nucleus; uint8_t valid[DS41_WINDOW]; } Ds41Draft;
typedef struct Ds41RoutePlan { uint32_t expert[DS41_PAIRS], count[DS41_PAIRS], pairs[DS41_PAIRS][DS41_BLOCK]; } Ds41RoutePlan;
typedef struct Ds41Picks { uint64_t keys[DS41_BLOCK], alt_keys[DS41_BLOCK], branch_keys[DS41_BRANCHES]; uint32_t tokens[DS41_BLOCK]; float scores[DS41_BLOCK]; uint32_t alt_tokens[DS41_BLOCK]; float alt_scores[DS41_BLOCK]; uint32_t branch_fork[DS41_BRANCHES], branch_len[DS41_BRANCHES], branch_tokens[DS41_BRANCHES][DS41_BRANCH_LEN]; float branch_scores[DS41_BRANCHES][DS41_BRANCH_LEN]; } Ds41Picks;

typedef struct Ds41Forward
{
	Ds41Draft *host_draft, *draft; Ds41Picks *host_picks, *picks; Ds41RoutePlan *route_plan;
	uint16_t *streams[2], *collapsed, *x, *xq, *q_raw, *q_normed, *q_quant, *q, *kv_raw, *kv, *attended, *grouped, *projected, *projected_quant, *attn_out, *pair_gate, *pair_up, *pair_hidden, *pair_down, *shared_gate, *shared_up, *shared_hidden, *shared_out, *moe_out, *hidden, *normed;
	float *mix_partials, *pre_initial, *attn_pre, *attn_post, *attn_comb, *ffn_pre[2], *ffn_post, *ffn_comb, *route_weight, *gate_scores, *logits, *row, *softmax_partials, *topk_values;
	uint32_t *route_expert, *topk_positions, *candidates;
} Ds41Forward;

typedef struct Ds41State
{
	SparkWeightdLazyPack *pack; SparkGpuStream stream; uint32_t multiprocessors, noise_token;
	float epsilon, hc_epsilon, route_scale, swiglu_limit, rope_theta, softmax_scale, *rope_inverse;
	const uint16_t *embed, *head, *final_norm, *markov_embed, *markov_head, *confidence, *main_norm;
	Ds41Matrix main_proj; Ds41Stage stages[DS41_STAGES]; const uint8_t **expert_table; uint8_t *rows_scales; uint64_t rows_scales_bytes;
	Ds41Forward forward; SparkDrafterGraphCache graphs;
	uint16_t *host_taps, *taps, *taps_quant, *main_raw, *main, *main_quant, *key_raw, *rings;
	uint32_t *host_positions, *positions; DsparkRingPool ring; uint64_t frames, rows;
} Ds41State;

#define DS41_NORM(id, gx, gy, bx, s, ...) SPARK_GPU_LAUNCH(kNormSkl2Cubin, kNormSkl2Cubin, sizeof(kNormSkl2Cubin), (const char *)kNormSkl2Manifest, sizeof(kNormSkl2Manifest) - 1u, kNormSkl2Names, (uint32_t)NORMSKL2_COUNT, (id), (gx), (gy), 1u, (bx), 1u, 1u, 1u, 0u, (s), __VA_ARGS__)
#define DS41_ROUTE(id, gx, gy, bx, s, ...) SPARK_GPU_LAUNCH(kRouteSkl2Cubin, kRouteSkl2Cubin, sizeof(kRouteSkl2Cubin), (const char *)kRouteSkl2Manifest, sizeof(kRouteSkl2Manifest) - 1u, kRouteSkl2Names, (uint32_t)ROUTESKL2_COUNT, (id), (gx), (gy), 1u, (bx), 1u, 1u, 1u, 0u, (s), __VA_ARGS__)

static SparkGpuError Ds41TopkExactLaunch(const float *sc, uint32_t r, uint32_t n, uint32_t k, uint32_t ch, uint32_t chr, float *sv, uint32_t *sp, uint64_t se, uint32_t *out, SparkGpuStream sm)
{
	const uint64_t lvl = LmTopkExactCandidateEntries(n, k, ch);
	if ( r == 0u || k == 0u ) return SPARK_GPU_SUCCESS;
	if ( r <= chr && lvl != 0u )
	{
		if ( sv == 0 || sp == 0 || (uint64_t)r * lvl * 2u > se ) return SPARK_GPU_ERROR_INVALID_VALUE;
		if ( LmTopkExactCandidateEntries((uint32_t)lvl, k, ch) == 0u )
		{
			const uint32_t chunks = (n + ch - 1u) / ch;
			const SparkGpuArg a[] = { DA_P(sc), DA_P(sv), DA_P(sp), DA_U32(n), DA_U32(k), DA_U32(ch), DA_U32(chunks), DA_P(out), DA_P(0), DA_P(0), DA_P(0), DA_U32(0u), DA_U32(1u) };
			SparkGpuError e = SparkGpuLaunchArgs(kRouteSkl2Cubin, kRouteSkl2Cubin, sizeof(kRouteSkl2Cubin), (const char *)kRouteSkl2Manifest, sizeof(kRouteSkl2Manifest) - 1u, kRouteSkl2Names, (uint32_t)ROUTESKL2_COUNT, ROUTESKL2_d41_topk_exact_chunk_reg_256, chunks, r, 1u, DSPARK_THREADS, 1u, 1u, 1u, 0u, sm, a, (uint32_t)(sizeof(a) / sizeof(a[0])));
			return e != SPARK_GPU_SUCCESS ? e : SparkGpuLaunchArgs(kRouteSkl2Cubin, kRouteSkl2Cubin, sizeof(kRouteSkl2Cubin), (const char *)kRouteSkl2Manifest, sizeof(kRouteSkl2Manifest) - 1u, kRouteSkl2Names, (uint32_t)ROUTESKL2_COUNT, ROUTESKL2_d41_topk_exact_gather_reg_256, r, 1u, 1u, DSPARK_THREADS, 1u, 1u, 1u, 0u, sm, a, (uint32_t)(sizeof(a) / sizeof(a[0])));
		}
	}
	return DS41_ROUTE(ROUTESKL2_d41_topk_exact_fast_256, r, 1u, DSPARK_THREADS, sm, DA_P(sc), DA_P(0), DA_P(0), DA_U32(n), DA_U32(k), DA_U32(n), DA_U32(1u), DA_P(out), DA_P(0), DA_P(0), DA_P(0), DA_U32(0u), DA_U32(1u));
}

static SparkStatus Ds41Shape(Ds41State *st, const SparkJsonDocument *doc)
{
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config"), ckpt = DsparkMember(doc, cfg, "checkpoint_config");
	const DsparkExpectedU64 exp[] = {
		{ckpt, "dim", DS41_HIDDEN}, {ckpt, "n_heads", DS41_HEADS}, {ckpt, "head_dim", DS41_HEAD_DIM}, {ckpt, "rope_head_dim", DS41_ROPE},
		{ckpt, "q_lora_rank", DS41_QUERY_RANK}, {ckpt, "o_groups", DS41_GROUPS}, {ckpt, "o_lora_rank", DS41_O_RANK}, {ckpt, "window_size", DS41_WINDOW},
		{ckpt, "dspark_block_size", DS41_BLOCK}, {ckpt, "vocab_size", DS41_VOCAB}, {ckpt, "dspark_markov_rank", DS41_MARKOV},
		{ckpt, "dspark_n_routed_experts", DS41_EXPERTS}, {ckpt, "dspark_n_activated_experts", DS41_ACTIVE}, {ckpt, "moe_inter_dim", DS41_MOE},
		{ckpt, "hc_mult", DS41_HC}, {ckpt, "hc_sinkhorn_iters", DS41_SINKHORN}, {ckpt, "n_mtp_layers", DS41_STAGES}, {ckpt, "n_layers", DS41_LAYERS},
	};
	const struct { const char *n; float *v; } flt[] = {
		{"norm_eps", &st->epsilon}, {"hc_eps", &st->hc_epsilon}, {"route_scale", &st->route_scale}, {"swiglu_limit", &st->swiglu_limit}, {"rope_theta", &st->rope_theta},
	};
	SparkStatus s = DsparkCheckU64Table(doc, "dsv41 dspark", exp, (uint32_t)(sizeof(exp) / sizeof(exp[0])));
	if ( s == SPARK_STATUS_OK ) s = DsparkGetU32Bound(doc, ckpt, "dspark_noise_token_id", DS41_VOCAB, &st->noise_token);
	for ( uint32_t i = 0u; i < 5u && s == SPARK_STATUS_OK; i++ )
		if ( (s = DsparkGetFloatReq(doc, ckpt, flt[i].n, flt[i].v, false)) != SPARK_STATUS_OK ) fprintf(stderr, "dsv41 dspark: checkpoint_config %s is missing\n", flt[i].n);
	st->softmax_scale = (float)(1.0 / sqrt((double)DS41_HEAD_DIM));
	return s;
}

static SparkStatus Ds41Named(const Ds41State *st, const SparkJsonDocument *doc, uint64_t base, uint32_t stage, const char *suf, uint64_t bytes, const void **ptr)
{ char name[160]; snprintf(name, sizeof(name), "mtp.%u.%s", stage, suf); return DsparkTensorBytes(st->pack, doc, base, "dsv41 dspark", name, bytes, ptr); }

static SparkStatus Ds41MatrixLoad(Ds41State *st, const SparkJsonDocument *doc, uint64_t base, uint32_t stage, const char *pfx, uint32_t r, uint32_t c, Ds41Matrix *m)
{
	char w[128], sc[128]; const void *ptr = 0; SparkStatus s;
	snprintf(w, sizeof(w), "%s.weight", pfx); snprintf(sc, sizeof(sc), "%s.scale", pfx);
	m->rows = r; m->columns = c;
	s = Ds41Named(st, doc, base, stage, w, (uint64_t)r * c, &ptr); m->weight = (const uint8_t *)ptr;
	if ( s == SPARK_STATUS_OK ) s = Ds41Named(st, doc, base, stage, sc, (uint64_t)(r / DS41_QDQ) * (c / DS41_QDQ), &ptr);
	m->scale = (const uint8_t *)ptr; st->rows_scales_bytes += (uint64_t)r * (c / DS41_QDQ);
	return s;
}

static SparkStatus Ds41StageLoad(Ds41State *st, const SparkJsonDocument *doc, uint64_t base, uint32_t stage, const uint8_t **tbl)
{
	Ds41Stage *s = &st->stages[stage];
	const struct { const char *suf; uint64_t bytes; const void **ptr; } plain[] = {
		{"attn.attn_sink", DS41_HEADS * sizeof(float), (const void **)&s->sink}, {"attn.q_norm.weight", DS41_QUERY_RANK * sizeof(uint16_t), (const void **)&s->q_norm},
		{"attn.kv_norm.weight", DS41_HEAD_DIM * sizeof(uint16_t), (const void **)&s->kv_norm}, {"attn_norm.weight", DS41_HIDDEN * sizeof(uint16_t), (const void **)&s->attn_norm},
		{"ffn_norm.weight", DS41_HIDDEN * sizeof(uint16_t), (const void **)&s->ffn_norm}, {"ffn.gate.weight", (uint64_t)DS41_EXPERTS * DS41_HIDDEN * sizeof(uint16_t), (const void **)&s->gate},
		{"ffn.gate.bias", DS41_EXPERTS * sizeof(float), (const void **)&s->gate_bias}, {"hc_attn_fn", (uint64_t)DS41_HC_MIX * DS41_HC_FLAT * sizeof(float), (const void **)&s->hc_attn_fn},
		{"hc_attn_base", DS41_HC_MIX * sizeof(float), (const void **)&s->hc_attn_base}, {"hc_attn_scale", 3u * sizeof(float), (const void **)&s->hc_attn_scale},
		{"hc_ffn_fn", (uint64_t)DS41_HC_MIX * DS41_HC_FLAT * sizeof(float), (const void **)&s->hc_ffn_fn}, {"hc_ffn_base", DS41_HC_MIX * sizeof(float), (const void **)&s->hc_ffn_base},
		{"hc_ffn_scale", 3u * sizeof(float), (const void **)&s->hc_ffn_scale},
	};
	const struct { const char *pfx; uint32_t r, c; Ds41Matrix *m; } mats[] = {
		{"attn.wq_a", DS41_QUERY_RANK, DS41_HIDDEN, &s->wq_a}, {"attn.wq_b", DS41_QUERY_WIDTH, DS41_QUERY_RANK, &s->wq_b},
		{"attn.wkv", DS41_HEAD_DIM, DS41_HIDDEN, &s->wkv}, {"attn.wo_a", DS41_O_WIDTH, DS41_GROUP_WIDTH, &s->wo_a},
		{"attn.wo_b", DS41_HIDDEN, DS41_O_WIDTH, &s->wo_b}, {"ffn.shared_experts.w1", DS41_MOE, DS41_HIDDEN, &s->shared_w1},
		{"ffn.shared_experts.w2", DS41_HIDDEN, DS41_MOE, &s->shared_w2}, {"ffn.shared_experts.w3", DS41_MOE, DS41_HIDDEN, &s->shared_w3},
	};
	const struct { const char *n; uint32_t r, c; } parts[3] = {{"w1", DS41_MOE, DS41_HIDDEN}, {"w2", DS41_HIDDEN, DS41_MOE}, {"w3", DS41_MOE, DS41_HIDDEN}};
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < sizeof(plain) / sizeof(plain[0]) && status == SPARK_STATUS_OK; i++ ) status = Ds41Named(st, doc, base, stage, plain[i].suf, plain[i].bytes, plain[i].ptr);
	for ( uint32_t i = 0u; i < sizeof(mats) / sizeof(mats[0]) && status == SPARK_STATUS_OK; i++ ) status = Ds41MatrixLoad(st, doc, base, stage, mats[i].pfx, mats[i].r, mats[i].c, mats[i].m);
	for ( uint32_t e = 0u; e < DS41_EXPERTS && status == SPARK_STATUS_OK; e++ )
		for ( uint32_t p = 0u; p < 3u && status == SPARK_STATUS_OK; p++ )
		{
			char nm[128]; const void *ptr = 0; uint64_t idx = ((uint64_t)stage * DS41_EXPERTS + e) * DS41_EXPERT_PARTS + 2u * p;
			snprintf(nm, sizeof(nm), "ffn.experts.%u.%s.scale", e, parts[p].n);
			status = Ds41Named(st, doc, base, stage, nm, (uint64_t)parts[p].r * (parts[p].c / DS41_QDQ), &ptr); tbl[idx] = (const uint8_t *)ptr;
			snprintf(nm, sizeof(nm), "ffn.experts.%u.%s.weight", e, parts[p].n);
			if ( status == SPARK_STATUS_OK ) status = Ds41Named(st, doc, base, stage, nm, (uint64_t)parts[p].r * (parts[p].c / 2u), &ptr);
			tbl[idx + 1u] = (const uint8_t *)ptr;
		}
	return status;
}

static SparkStatus Ds41Weights(Ds41State *st, const char *path, const uint8_t **tbl)
{
	SparkJsonDocument doc; uint64_t base = 0u; SparkStatus s; memset(&doc, 0, sizeof(doc));
	s = DsparkLoadManifest(path, &doc, &base);
	if ( s == SPARK_STATUS_OK ) s = Ds41Shape(st, &doc);
	if ( s == SPARK_STATUS_OK )
	{
		const DsparkBf16Spec top[] = { {"target.embed", (uint64_t)DS41_VOCAB * DS41_HIDDEN, &st->embed}, {"target.head", (uint64_t)DS41_VOCAB * DS41_HIDDEN, &st->head} };
		s = DsparkLoadBf16Table(st->pack, &doc, base, "dsv41 dspark", top, 2u);
	}
	const struct { uint32_t stg; const char *suf; uint64_t bytes; const void **ptr; } named[] = {
		{DS41_STAGES - 1u, "norm.weight", DS41_HIDDEN * sizeof(uint16_t), (const void **)&st->final_norm},
		{DS41_STAGES - 1u, "markov_head.embed.weight", (uint64_t)DS41_VOCAB * DS41_MARKOV * sizeof(uint16_t), (const void **)&st->markov_embed},
		{DS41_STAGES - 1u, "markov_head.head.weight", (uint64_t)DS41_VOCAB * DS41_MARKOV * sizeof(uint16_t), (const void **)&st->markov_head},
		{DS41_STAGES - 1u, "confidence_head.proj.weight", DS41_CONFIDENCE * sizeof(uint16_t), (const void **)&st->confidence},
		{0u, "main_norm.weight", DS41_HIDDEN * sizeof(uint16_t), (const void **)&st->main_norm},
	};
	for ( uint32_t i = 0u; i < 5u && s == SPARK_STATUS_OK; i++ ) s = Ds41Named(st, &doc, base, named[i].stg, named[i].suf, named[i].bytes, named[i].ptr);
	if ( s == SPARK_STATUS_OK ) s = Ds41MatrixLoad(st, &doc, base, 0u, "main_proj", DS41_HIDDEN, DS41_TAP_WIDTH, &st->main_proj);
	for ( uint32_t stg = 0u; stg < DS41_STAGES && s == SPARK_STATUS_OK; stg++ ) s = Ds41StageLoad(st, &doc, base, stg, tbl);
	SparkJsonDocumentDestroy(&doc);
	return s;
}

static SparkStatus Ds41Expand(Ds41State *st, Ds41Matrix *m, uint64_t *used)
{
	const uint32_t g = m->columns / DS41_QDQ; m->rows_scale = st->rows_scales + *used; *used += (uint64_t)m->rows * g;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_expand_scales_256, st->multiprocessors, 1u, DSPARK_THREADS, 0u, st->stream, DA_P(m->scale), DA_P(0), DA_P(m->rows_scale), DA_U32(m->rows), DA_U32(g), DA_U32(0u), DA_U32(0u)) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus Ds41Tables(Ds41State *st, const uint8_t **tbl)
{
	static const float init[DS41_BLOCK * DS41_HC] = {1.0f,0.0f,0.0f,0.0f,1.0f,0.0f,0.0f,0.0f,1.0f,0.0f,0.0f,0.0f,1.0f,0.0f,0.0f,0.0f,1.0f,0.0f,0.0f,0.0f};
	uint64_t used = 0u; SparkStatus s;
	if ( !DSPARK_DEVICE(st->rows_scales, st->rows_scales_bytes) || !DSPARK_DEVICE(st->expert_table, (uint64_t)DS41_STAGES * DS41_EXPERTS * DS41_EXPERT_PARTS) || !DSPARK_DEVICE(st->rope_inverse, DS41_ROPE / 2u) )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	if ( SparkGpuMemcpy(st->expert_table, tbl, (size_t)DS41_STAGES * DS41_EXPERTS * DS41_EXPERT_PARTS * sizeof(*tbl), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(st->forward.pre_initial, init, sizeof(init), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_IO_ERROR;
	s = Ds41Expand(st, &st->main_proj, &used);
	for ( uint32_t stg = 0u; stg < DS41_STAGES && s == SPARK_STATUS_OK; stg++ )
	{
		Ds41Stage *d = &st->stages[stg];
		Ds41Matrix *ms[] = {&d->wq_a, &d->wq_b, &d->wkv, &d->wo_a, &d->wo_b, &d->shared_w1, &d->shared_w2, &d->shared_w3};
		d->experts = (const uint8_t *const *)(st->expert_table + (uint64_t)stg * DS41_EXPERTS * DS41_EXPERT_PARTS);
		for ( uint32_t i = 0u; i < 8u && s == SPARK_STATUS_OK; i++ ) s = Ds41Expand(st, ms[i], &used);
	}
	if ( s == SPARK_STATUS_OK ) s = DsparkUploadRopeTable(st->rope_inverse, DS41_ROPE / 2u, DS41_ROPE, st->rope_theta, st->stream);
	if ( s == SPARK_STATUS_OK && (SparkGpuGetLastError() != SPARK_GPU_SUCCESS || SparkGpuStreamSynchronize(st->stream) != SPARK_GPU_SUCCESS) ) s = SPARK_STATUS_INTERNAL_ERROR;
	return s;
}

static SparkStatus Ds41Scratch(Ds41State *st, uint64_t ctx_b)
{
	Ds41Forward *f = &st->forward; int mps = 0; const uint64_t topk_n = 2u * LmTopkExactCandidateEntries(DS41_VOCAB, DS41_SAMPLED, DS41_TOPK_CHUNK);
	if ( !DsparkRingPoolInit(&st->ring, DS41_WINDOW, DS41_SEQUENCES_MAX, ctx_b, DS41_RING_ELEMENTS, &st->rings) ||
		SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS ||
		!DSPARK_HOST(st->host_taps, (size_t)DS41_INGEST_ROWS * DS41_TAP_WIDTH) || !DSPARK_HOST(st->host_positions, DS41_INGEST_ROWS) || !DSPARK_HOST(f->host_draft, 1u) || !DSPARK_HOST(f->host_picks, 1u) ||
		!DSPARK_DEVICE(st->taps, (uint64_t)DS41_INGEST_ROWS * DS41_TAP_WIDTH) || !DSPARK_DEVICE(st->taps_quant, (uint64_t)DS41_INGEST_ROWS * DS41_TAP_WIDTH) || !DSPARK_DEVICE(st->positions, DS41_INGEST_ROWS) ||
		!DSPARK_DEVICE(st->main_raw, (uint64_t)DS41_INGEST_ROWS * DS41_HIDDEN) || !DSPARK_DEVICE(st->main, (uint64_t)DS41_INGEST_ROWS * DS41_HIDDEN) || !DSPARK_DEVICE(st->main_quant, (uint64_t)DS41_INGEST_ROWS * DS41_HIDDEN) ||
		!DSPARK_DEVICE(st->key_raw, (uint64_t)DS41_INGEST_ROWS * DS41_HEAD_DIM) || !DSPARK_DEVICE(f->draft, 1u) || !DSPARK_DEVICE(f->picks, 1u) ||
		!DSPARK_DEVICE(f->streams[0], DS41_BLOCK * DS41_HC_FLAT) || !DSPARK_DEVICE(f->streams[1], DS41_BLOCK * DS41_HC_FLAT) || !DSPARK_DEVICE(f->mix_partials, DS41_BLOCK * DS41_HC_PARTIALS) ||
		!DSPARK_DEVICE(f->pre_initial, DS41_BLOCK * DS41_HC) || !DSPARK_DEVICE(f->attn_pre, DS41_BLOCK * DS41_HC) || !DSPARK_DEVICE(f->attn_post, DS41_BLOCK * DS41_HC) || !DSPARK_DEVICE(f->attn_comb, DS41_BLOCK * DS41_HC * DS41_HC) ||
		!DSPARK_DEVICE(f->ffn_pre[0], DS41_BLOCK * DS41_HC) || !DSPARK_DEVICE(f->ffn_pre[1], DS41_BLOCK * DS41_HC) || !DSPARK_DEVICE(f->ffn_post, DS41_BLOCK * DS41_HC) || !DSPARK_DEVICE(f->ffn_comb, DS41_BLOCK * DS41_HC * DS41_HC) ||
		!DSPARK_DEVICE(f->collapsed, DS41_BLOCK * DS41_HIDDEN) || !DSPARK_DEVICE(f->x, DS41_BLOCK * DS41_HIDDEN) || !DSPARK_DEVICE(f->xq, DS41_BLOCK * DS41_HIDDEN) ||
		!DSPARK_DEVICE(f->q_raw, DS41_BLOCK * DS41_QUERY_RANK) || !DSPARK_DEVICE(f->q_normed, DS41_BLOCK * DS41_QUERY_RANK) || !DSPARK_DEVICE(f->q_quant, DS41_BLOCK * DS41_QUERY_RANK) ||
		!DSPARK_DEVICE(f->q, (uint64_t)DS41_BLOCK * DS41_QUERY_WIDTH) || !DSPARK_DEVICE(f->kv_raw, DS41_BLOCK * DS41_HEAD_DIM) || !DSPARK_DEVICE(f->kv, DS41_BLOCK * DS41_HEAD_DIM) ||
		!DSPARK_DEVICE(f->attended, (uint64_t)DS41_BLOCK * DS41_QUERY_WIDTH) || !DSPARK_DEVICE(f->grouped, (uint64_t)DS41_BLOCK * DS41_QUERY_WIDTH) || !DSPARK_DEVICE(f->projected, DS41_BLOCK * DS41_O_WIDTH) ||
		!DSPARK_DEVICE(f->projected_quant, DS41_BLOCK * DS41_O_WIDTH) || !DSPARK_DEVICE(f->attn_out, DS41_BLOCK * DS41_HIDDEN) || !DSPARK_DEVICE(f->route_weight, DS41_PAIRS) ||
		!DSPARK_DEVICE(f->route_expert, DS41_PAIRS) || !DSPARK_DEVICE(f->route_plan, 1u) || !DSPARK_DEVICE(f->gate_scores, DS41_BLOCK * DS41_EXPERTS) || !DSPARK_DEVICE(f->pair_gate, DS41_PAIRS * DS41_MOE) ||
		!DSPARK_DEVICE(f->pair_up, DS41_PAIRS * DS41_MOE) || !DSPARK_DEVICE(f->pair_hidden, DS41_PAIRS * DS41_MOE) || !DSPARK_DEVICE(f->pair_down, DS41_PAIRS * DS41_HIDDEN) ||
		!DSPARK_DEVICE(f->shared_gate, DS41_BLOCK * DS41_MOE) || !DSPARK_DEVICE(f->shared_up, DS41_BLOCK * DS41_MOE) || !DSPARK_DEVICE(f->shared_hidden, DS41_BLOCK * DS41_MOE) ||
		!DSPARK_DEVICE(f->shared_out, DS41_BLOCK * DS41_HIDDEN) || !DSPARK_DEVICE(f->moe_out, DS41_BLOCK * DS41_HIDDEN) || !DSPARK_DEVICE(f->hidden, DS41_BLOCK * DS41_HIDDEN) ||
		!DSPARK_DEVICE(f->normed, DS41_BLOCK * DS41_HIDDEN) || !DSPARK_DEVICE(f->logits, (uint64_t)DS41_BLOCK * DS41_VOCAB) || !DSPARK_DEVICE(f->row, DS41_VOCAB) || !DSPARK_DEVICE(f->candidates, DS41_SAMPLED) ||
		!DSPARK_DEVICE(f->softmax_partials, (uint64_t)DS41_BLOCK * 8u * (uint64_t)mps) || !DSPARK_DEVICE(f->topk_values, topk_n) || !DSPARK_DEVICE(f->topk_positions, topk_n) )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	st->multiprocessors = (uint32_t)mps;
	return SPARK_STATUS_OK;
}

static SparkStatus Ds41Linear(Ds41State *st, const Ds41Matrix *m, uint32_t outs, const uint16_t *in, uint16_t *out, uint32_t rows)
{
	for ( uint32_t f = 0u; f < rows; f += DS41_LINEAR_ROWS )
	{
		const uint32_t part = rows - f < DS41_LINEAR_ROWS ? rows - f : DS41_LINEAR_ROWS;
		if ( DsparkSkinnyMxfp8(m->weight, m->rows_scale, in + (uint64_t)f * m->columns, out + (uint64_t)f * outs, part, m->columns, outs, DS41_QDQ, st->stream) != SPARK_STATUS_OK ) return SPARK_STATUS_INTERNAL_ERROR;
	}
	return SPARK_STATUS_OK;
}

static SparkGpuError Ds41Qdq(Ds41State *st, const uint16_t *in, uint16_t *out, uint32_t r, uint32_t p, uint32_t pw, uint32_t tpm)
{
	const uint64_t blks = ((uint64_t)r * p * pw / DS41_QDQ + DSPARK_WARPS - 1u) / DSPARK_WARPS;
	const uint32_t grid = blks < 4u * st->multiprocessors ? (uint32_t)blks : 4u * st->multiprocessors;
	return DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_qdq_transpose_256, grid, 1u, DSPARK_THREADS, 0u, st->stream, DA_P(in), DA_P(0), DA_P(out), DA_U32(r), DA_U32(p), DA_U32(pw), DA_U32(tpm));
}

static SparkStatus Ds41IngestRows(DsparkRingSequence *seq, uint32_t rows, void *ctx)
{
	Ds41State *st = (Ds41State *)ctx;
	SparkStatus s = Ds41Qdq(st, st->taps, st->taps_quant, rows, 1u, DS41_TAP_WIDTH, 0u) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	if ( s == SPARK_STATUS_OK ) s = Ds41Linear(st, &st->main_proj, DS41_HIDDEN, st->taps_quant, st->main_raw, rows);
	if ( s == SPARK_STATUS_OK && DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_rms_qdq_256, rows, 1u, DSPARK_THREADS, 0u, st->stream, DA_P(st->main_raw), DA_P(0), DA_P(0), DA_P(st->main_norm), DA_P(st->main_quant), DA_P(0), DA_U32(DS41_HIDDEN), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t stg = 0u; stg < DS41_STAGES && s == SPARK_STATUS_OK; stg++ )
	{
		s = Ds41Linear(st, &st->stages[stg].wkv, DS41_HEAD_DIM, st->main_quant, st->key_raw, rows);
		if ( s == SPARK_STATUS_OK && DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_key_rows_256, rows, 1u, DSPARK_THREADS, 0u, st->stream, DA_P(st->key_raw), DA_P(st->stages[stg].kv_norm), DA_P(st->rope_inverse), DA_P(st->positions), DA_P(seq->cache + (uint64_t)stg * DS41_STAGE_RING), DA_P(0), DA_U32(DS41_HEAD_DIM), DA_U32(DS41_ROPE), DA_F32(0.0f), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( s == SPARK_STATUS_OK && SparkGpuGetLastError() != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	return DsparkSettle(st->stream, s);
}

static SparkStatus Ds41Ingest(void *o, const SparkTapStreamReaderFrame *fr)
{ Ds41State *st = (Ds41State *)o; return DsparkRingIngestFrame(&st->ring, DS41_TAPS, DS41_HIDDEN, DS41_INGEST_ROWS, fr, st->host_taps, st->host_positions, st->taps, st->positions, st->stream, &st->frames, &st->rows, Ds41IngestRows, st); }

static SparkStatus Ds41Attention(Ds41State *st, uint32_t stg)
{
	Ds41Forward *f = &st->forward; const Ds41Stage *d = &st->stages[stg]; const SparkGpuStream sm = st->stream;
	const uint32_t rg = (DS41_BLOCK * DS41_HEADS * (DS41_ROPE / 2u) + DSPARK_THREADS - 1u) / DSPARK_THREADS; SparkStatus s;
	if ( (s = Ds41Linear(st, &d->wq_a, DS41_QUERY_RANK, f->xq, f->q_raw, DS41_BLOCK)) != SPARK_STATUS_OK ) return s;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_rms_qdq_256, DS41_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->q_raw), DA_P(0), DA_P(0), DA_P(d->q_norm), DA_P(f->q_quant), DA_P(0), DA_U32(DS41_QUERY_RANK), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	s = Ds41Linear(st, &d->wq_b, DS41_QUERY_WIDTH, f->q_quant, f->q, DS41_BLOCK);
	if ( s == SPARK_STATUS_OK ) s = Ds41Linear(st, &d->wkv, DS41_HEAD_DIM, f->xq, f->kv_raw, DS41_BLOCK);
	if ( s != SPARK_STATUS_OK ) return s;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_rope_256, rg, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->q), DA_P(0), DA_P(st->rope_inverse), DA_P(f->draft->positions), DA_P(0), DA_P(0), DA_U32(DS41_BLOCK), DA_U32(DS41_HEADS), DA_F32(1.0f), DA_F32(0.0f)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_key_rows_256, DS41_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->kv_raw), DA_P(d->kv_norm), DA_P(st->rope_inverse), DA_P(f->draft->positions), DA_P(0), DA_P(f->kv), DA_U32(DS41_HEAD_DIM), DA_U32(DS41_ROPE), DA_F32(0.0f), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_attn_256, DS41_HEADS, DS41_BLOCK, DSPARK_THREADS, 0u, sm, DA_P(f->q), DA_P(f->kv), DA_P((const uint64_t *)(const void *)&f->draft->ring), DA_P(f->draft->valid), DA_P(d->sink), DA_P(f->attended), DA_U32(stg), DA_F32(st->softmax_scale)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_rope_256, rg, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->attended), DA_P(0), DA_P(st->rope_inverse), DA_P(f->draft->positions), DA_P(0), DA_P(0), DA_U32(DS41_BLOCK), DA_U32(DS41_HEADS), DA_F32(-1.0f), DA_F32(0.0f)) != SPARK_GPU_SUCCESS ||
		Ds41Qdq(st, f->attended, f->grouped, DS41_BLOCK, DS41_GROUPS, DS41_GROUP_WIDTH, 1u) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_wo_a_256, DS41_O_RANK / DSPARK_WARPS, DS41_GROUPS, DSPARK_THREADS, 0u, sm, DA_P(d->wo_a.weight), DA_P(d->wo_a.rows_scale), DA_P(f->grouped), DA_P(f->projected)) != SPARK_GPU_SUCCESS ||
		Ds41Qdq(st, f->projected, f->projected_quant, DS41_BLOCK, DS41_GROUPS, DS41_O_RANK, 0u) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	return Ds41Linear(st, &d->wo_b, DS41_HIDDEN, f->projected_quant, f->attn_out, DS41_BLOCK);
}

static SparkStatus Ds41Moe(Ds41State *st, uint32_t stg)
{
	Ds41Forward *f = &st->forward; const Ds41Stage *d = &st->stages[stg]; const SparkGpuStream sm = st->stream; SparkStatus s;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_gate_score_256, DS41_EXPERTS / DSPARK_WARPS, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->x), DA_P(d->gate), DA_P(f->gate_scores)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_gate_top_160, 1u, 1u, DS41_BLOCK * DSPARK_WARP, 0u, sm, DA_P(f->gate_scores), DA_P(d->gate_bias), DA_F32(st->route_scale), DA_P(f->route_expert), DA_P(f->route_weight), DA_P(f->route_plan->expert), DA_P(f->route_plan->count), DA_P(&f->route_plan->pairs[0][0])) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_expert_up_256, DS41_PAIRS, DS41_MOE / DS41_EXPERT_NEURONS, DSPARK_THREADS, 0u, sm, DA_P(f->xq), DA_P(d->experts), DA_P(f->route_plan->expert), DA_P(f->route_plan->count), DA_P(&f->route_plan->pairs[0][0]), DA_P(f->pair_gate), DA_P(f->pair_up)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_swiglu_qdq_256, (DS41_PAIRS * DS41_MOE / DS41_QDQ + DSPARK_WARPS - 1u) / DSPARK_WARPS, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->pair_gate), DA_P(f->pair_up), DA_P(f->route_weight), DA_P(f->pair_hidden), DA_U32(DS41_MOE), DA_U32(DS41_PAIRS), DA_F32(st->swiglu_limit)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_expert_down_256, DS41_PAIRS, DS41_HIDDEN / DS41_EXPERT_NEURONS, DSPARK_THREADS, 0u, sm, DA_P(f->pair_hidden), DA_P(d->experts), DA_P(f->route_plan->expert), DA_P(f->route_plan->count), DA_P(&f->route_plan->pairs[0][0]), DA_P(f->pair_down), DA_P(f->pair_down)) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	s = Ds41Linear(st, &d->shared_w1, DS41_MOE, f->xq, f->shared_gate, DS41_BLOCK);
	if ( s == SPARK_STATUS_OK ) s = Ds41Linear(st, &d->shared_w3, DS41_MOE, f->xq, f->shared_up, DS41_BLOCK);
	if ( s != SPARK_STATUS_OK ) return s;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_swiglu_qdq_256, (DS41_BLOCK * DS41_MOE / DS41_QDQ + DSPARK_WARPS - 1u) / DSPARK_WARPS, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->shared_gate), DA_P(f->shared_up), DA_P(0), DA_P(f->shared_hidden), DA_U32(DS41_MOE), DA_U32(DS41_BLOCK), DA_F32(st->swiglu_limit)) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	if ( (s = Ds41Linear(st, &d->shared_w2, DS41_HIDDEN, f->shared_hidden, f->shared_out, DS41_BLOCK)) != SPARK_STATUS_OK ) return s;
	return DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_moe_sum_256, DS41_HIDDEN / DSPARK_THREADS, DS41_BLOCK, DSPARK_THREADS, 0u, sm, DA_P(f->pair_down), DA_P(f->shared_out), DA_P(f->moe_out), DA_U32(DS41_HIDDEN), DA_U32(0u), DA_U32(0u), DA_U32(0u)) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus Ds41Mixes(Ds41State *st, const uint16_t *streams, const float *fn, const float *sc, const float *base, float *pre, float *post, float *comb)
{
	return DS41_NORM(NORMSKL2_hc_sinkhorn_partial_4_256, DS41_HC_TASKS, DS41_BLOCK, DSPARK_THREADS, st->stream, DA_P(streams), DA_P(fn), DA_P(st->forward.mix_partials), DA_U32(DS41_HIDDEN)) == SPARK_GPU_SUCCESS &&
		DS41_NORM(NORMSKL2_hc_sinkhorn_row_4_32, DS41_BLOCK, 1u, DSPARK_WARP, st->stream, DA_P(st->forward.mix_partials), DA_P(sc), DA_P(base), DA_P(pre), DA_P(post), DA_P(comb), DA_U32(DS41_HIDDEN), DA_F32(st->epsilon), DA_U32(DS41_SINKHORN), DA_F32(st->hc_epsilon)) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus Ds41RunForward(Ds41State *st, uint32_t stages, const uint16_t **s_out, const float **p_out)
{
	Ds41Forward *f = &st->forward; const SparkGpuStream sm = st->stream; const float *pre = f->pre_initial; uint32_t cur_i = 0u; SparkStatus s = SPARK_STATUS_OK;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_embed_hc4_256, DS41_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(st->embed), DA_P(&f->draft->anchor), DA_P(&f->draft->noise), DA_P(f->streams[0]), DA_U32(DS41_HIDDEN)) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t stg = 0u; stg < stages && s == SPARK_STATUS_OK; stg++ )
	{
		const Ds41Stage *d = &st->stages[stg]; uint16_t *cur = f->streams[cur_i], *nxt = f->streams[1u - cur_i];
		if ( (s = Ds41Mixes(st, cur, d->hc_attn_fn, d->hc_attn_scale, d->hc_attn_base, f->attn_pre, f->attn_post, f->attn_comb)) != SPARK_STATUS_OK ) break;
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_collapse_rms_qdq_256, DS41_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(cur), DA_P(pre), DA_P(d->attn_norm), DA_P(0), DA_P(f->xq), DA_U32(DS41_HIDDEN), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS ) { s = SPARK_STATUS_INTERNAL_ERROR; break; }
		if ( (s = Ds41Attention(st, stg)) != SPARK_STATUS_OK ) break;
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_hc_post_256, DS41_HIDDEN / DSPARK_THREADS, DS41_BLOCK, DSPARK_THREADS, 0u, sm, DA_P(f->attn_out), DA_P(cur), DA_P(f->attn_post), DA_P(f->attn_comb), DA_P(nxt), DA_U32(DS41_HIDDEN)) != SPARK_GPU_SUCCESS ) { s = SPARK_STATUS_INTERNAL_ERROR; break; }
		cur_i = 1u - cur_i; cur = f->streams[cur_i]; nxt = f->streams[1u - cur_i];
		if ( (s = Ds41Mixes(st, cur, d->hc_ffn_fn, d->hc_ffn_scale, d->hc_ffn_base, f->ffn_pre[stg % 2u], f->ffn_post, f->ffn_comb)) != SPARK_STATUS_OK ) break;
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_collapse_rms_qdq_256, DS41_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(cur), DA_P(f->attn_pre), DA_P(d->ffn_norm), DA_P(f->x), DA_P(f->xq), DA_U32(DS41_HIDDEN), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS ) { s = SPARK_STATUS_INTERNAL_ERROR; break; }
		if ( (s = Ds41Moe(st, stg)) != SPARK_STATUS_OK ) break;
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_hc_post_256, DS41_HIDDEN / DSPARK_THREADS, DS41_BLOCK, DSPARK_THREADS, 0u, sm, DA_P(f->moe_out), DA_P(cur), DA_P(f->ffn_post), DA_P(f->ffn_comb), DA_P(nxt), DA_U32(DS41_HIDDEN)) != SPARK_GPU_SUCCESS ) { s = SPARK_STATUS_INTERNAL_ERROR; break; }
		cur_i = 1u - cur_i; pre = f->ffn_pre[stg % 2u];
	}
	if ( s != SPARK_STATUS_OK ) return s;
	if ( s_out != 0 ) *s_out = f->streams[cur_i];
	if ( p_out != 0 ) *p_out = pre;
	if ( stages < DS41_STAGES ) return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_collapse_rms_256, DS41_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->streams[cur_i]), DA_P(pre), DA_P(st->final_norm), DA_P(f->hidden), DA_P(f->normed), DA_U32(DS41_HIDDEN), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	s = DsparkGemmF32(st->head, f->normed, f->logits, DS41_BLOCK, DS41_HIDDEN, DS41_VOCAB, st->multiprocessors, sm);
	return s != SPARK_STATUS_OK ? s : (SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR);
}

static SparkStatus Ds41Heads(Ds41State *st, uint32_t greedy, uint32_t drafts, uint32_t tree)
{
	Ds41Forward *f = &st->forward; const SparkGpuStream sm = st->stream; const uint32_t blks = 4u * st->multiprocessors;
	const uint64_t entries = 2u * LmTopkExactCandidateEntries(DS41_VOCAB, DS41_SAMPLED, DS41_TOPK_CHUNK);
	if ( SparkGpuMemsetAsync(f->picks, 0, sizeof(Ds41Picks), sm) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_IO_ERROR;
	for ( uint32_t step = 0u; step < DS41_BLOCK; step++ )
	{
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_markov_row_256, blks, 1u, DSPARK_THREADS, 0u, sm, DA_P(&f->draft->anchor), DA_P(&f->draft->greedy), DA_P(&f->draft->tree), DA_P(&f->draft->inverse_temperature), DA_P(f->picks->keys), DA_P(f->picks->alt_keys), DA_P(f->picks->tokens), DA_P(f->logits), DA_P(st->markov_embed), DA_P(st->markov_head), DA_P(f->row), DA_P(f->softmax_partials), DA_U32(step)) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
		if ( greedy != 0u ) continue;
		if ( Ds41TopkExactLaunch(f->row, 1u, DS41_VOCAB, DS41_SAMPLED, DS41_TOPK_CHUNK, LM_TOPK_EXACT_CHUNKED_ROWS, f->topk_values, f->topk_positions, entries, f->candidates, sm) != SPARK_GPU_SUCCESS ||
			DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_sample_1024, 1u, 1u, DSPARK_PICK_THREADS, 0u, sm, DA_P(&f->draft->seed), DA_P(f->draft->positions), DA_P(&f->draft->top_k), DA_P(&f->draft->inverse_temperature), DA_P(&f->draft->nucleus), DA_P(f->row), DA_P(f->candidates), DA_P(f->softmax_partials + (uint64_t)step * 2u * blks), DA_P(f->picks->tokens), DA_P(f->picks->alt_tokens), DA_P(f->picks->alt_scores), DA_U32(step), DA_U32(blks)) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_confidence_256, DS41_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(&f->draft->anchor), DA_P(&f->draft->greedy), DA_P(&f->draft->tree), DA_P(f->picks->keys), DA_P(f->picks->alt_keys), DA_P(f->picks->tokens), DA_P(f->picks->scores), DA_P(f->picks->alt_tokens), DA_P(f->picks->alt_scores), DA_P(f->hidden), DA_P(st->markov_embed), DA_P(st->confidence), DA_P(f->softmax_partials), DA_U32(blks)) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	if ( tree != 0u && drafts >= 2u )
	{
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_branch_select_32, 1u, 1u, DSPARK_WARP, 0u, sm, DA_P(&f->draft->drafts), DA_P(f->picks->tokens), DA_P(f->picks->alt_tokens), DA_P(f->picks->alt_scores), DA_P(f->picks->branch_fork), DA_P(f->picks->branch_len), DA_P(&f->picks->branch_tokens[0][0]), DA_P(&f->picks->branch_scores[0][0]), DA_U32(DS41_BLOCK), DA_U32(DS41_BRANCHES), DA_U32(DS41_BRANCH_LEN), DA_F32(SPARK_DRAFT_TREE_DEFAULT_MIN_SCORE)) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
		for ( uint32_t off = 1u; off < DS41_BRANCH_LEN && off < drafts; off++ )
			if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_branch_row_256, blks, 1u, DSPARK_THREADS, 0u, sm, DA_P(&f->draft->greedy), DA_P(&f->draft->inverse_temperature), DA_P(f->picks->branch_fork), DA_P(&f->picks->branch_tokens[0][0]), DA_P(f->picks->branch_keys), DA_P(f->logits), DA_P(st->markov_embed), DA_P(st->markov_head), DA_P(f->softmax_partials), DA_U32(off), DA_U32(drafts)) != SPARK_GPU_SUCCESS ||
				DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_branch_reduce_256, DS41_BRANCHES, 1u, DSPARK_THREADS, 0u, sm, DA_P(&f->draft->greedy), DA_P(&f->draft->inverse_temperature), DA_P(f->picks->branch_fork), DA_P(f->picks->branch_len), DA_P(&f->picks->branch_tokens[0][0]), DA_P(&f->picks->branch_scores[0][0]), DA_P(f->picks->branch_keys), DA_P(f->softmax_partials), DA_U32(off), DA_U32(drafts), DA_U32(blks)) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( SparkGpuMemcpyAsync(f->host_picks, f->picks, sizeof(Ds41Picks), SPARK_GPU_COPY_DEVICE_TO_HOST, sm) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_IO_ERROR;
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus Ds41FillDraft(Ds41State *st, const DsparkRingSequence *seq, uint32_t anchor, uint64_t pos, uint32_t tree, uint32_t drafts, const SparkRowSampling *samp)
{
	Ds41Draft *d = st->forward.host_draft;
	if ( anchor >= DS41_VOCAB || pos + DS41_BLOCK > UINT32_MAX ) return SPARK_STATUS_INVALID_ARGUMENT;
	memset(d, 0, sizeof(*d)); d->ring = seq->cache;
	for ( uint32_t r = 0u; r < DS41_BLOCK; r++ ) d->positions[r] = (uint32_t)(pos + r);
	for ( uint32_t sl = 0u; sl < DS41_WINDOW; sl++ ) { int64_t h = seq->positions[sl]; d->valid[sl] = h >= 0 && h < (int64_t)pos && h >= (int64_t)pos - (int64_t)DS41_WINDOW ? 1u : 0u; }
	d->anchor = anchor; d->noise = st->noise_token; d->greedy = samp->inverse_temperature > 0.0f ? 0u : 1u; d->tree = tree; d->drafts = drafts;
	d->seed = samp->seed; d->inverse_temperature = samp->inverse_temperature; d->nucleus = samp->nucleus < 1.0f ? samp->nucleus : 0.0f; d->top_k = samp->top_k;
	return SPARK_STATUS_OK;
}

static SparkStatus Ds41Prepare(Ds41State *st, const DsparkRingSequence *seq, uint32_t anchor, uint64_t pos, const SparkRowSampling *samp)
{
	SparkStatus s = Ds41FillDraft(st, seq, anchor, pos, 1u, DS41_BLOCK, samp);
	return s != SPARK_STATUS_OK ? s : (SparkGpuMemcpyAsync(st->forward.draft, st->forward.host_draft, sizeof(Ds41Draft), SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR);
}

static SparkStatus Ds41Close(void *o)
{
	Ds41State *st = (Ds41State *)o; if ( st == 0 ) return SPARK_STATUS_OK;
	Ds41Forward *f = &st->forward;
	void *bufs[] = { f->draft, f->picks, f->streams[0], f->streams[1], f->mix_partials, f->pre_initial, f->attn_pre, f->attn_post, f->attn_comb, f->ffn_pre[0], f->ffn_pre[1], f->ffn_post, f->ffn_comb, f->collapsed, f->x, f->xq, f->q_raw, f->q_normed, f->q_quant, f->q, f->kv_raw, f->kv, f->attended, f->grouped, f->projected, f->projected_quant, f->attn_out, f->route_weight, f->route_expert, f->route_plan, f->gate_scores, f->pair_gate, f->pair_up, f->pair_hidden, f->pair_down, f->shared_gate, f->shared_up, f->shared_hidden, f->shared_out, f->moe_out, f->hidden, f->normed, f->logits, f->row, f->candidates, f->softmax_partials, f->topk_values, f->topk_positions, st->rings, st->taps, st->taps_quant, st->positions, st->main_raw, st->main, st->main_quant, st->key_raw, st->rows_scales, (void *)st->expert_table, st->rope_inverse };
	void *hbufs[] = { f->host_draft, f->host_picks, st->host_taps, st->host_positions };
	return SparkDraftStageClose(st, st->stream, &st->graphs, 0, bufs, (uint32_t)(sizeof(bufs) / sizeof(bufs[0])), hbufs, (uint32_t)(sizeof(hbufs) / sizeof(hbufs[0])), st->pack, &st->ring, 0);
}

static SparkStatus Ds41InitCb(void *o, const SparkDrafterModuleLane *l)
{
	Ds41State *st = (Ds41State *)o;
	const uint8_t **tbl = (const uint8_t **)calloc((size_t)DS41_STAGES * DS41_EXPERTS * DS41_EXPERT_PARTS, sizeof(*tbl));
	if ( tbl == 0 ) return SPARK_STATUS_CAPACITY_EXCEEDED;
	SparkStatus s = Ds41Weights(st, l->pack_path, tbl);
	if ( s == SPARK_STATUS_OK ) s = Ds41Scratch(st, l->context_bytes);
	if ( s == SPARK_STATUS_OK ) s = Ds41Tables(st, tbl);
	free(tbl);
	return s;
}

SPARK_DRAFT_STAGE_RING_OPEN(Ds41, Ds41State, DS41_RING_BYTES, "lane %s: the pack %s is not a DeepSeek V4.1 Flash DSpark pack this module reads", Ds41Close, Ds41InitCb)

static SparkStatus Ds41CopyCb(DsparkRingSequence *d, const DsparkRingSequence *src, uint32_t slot, uint32_t n, void *ctx)
{
	Ds41State *st = (Ds41State *)ctx; const size_t b = (size_t)n * DS41_HEAD_DIM * sizeof(uint16_t);
	for ( uint32_t stg = 0u; stg < DS41_STAGES; stg++ )
		if ( SparkGpuMemcpyAsync(d->cache + (uint64_t)stg * DS41_STAGE_RING + (uint64_t)slot * DS41_HEAD_DIM, src->cache + (uint64_t)stg * DS41_STAGE_RING + (uint64_t)slot * DS41_HEAD_DIM, b, SPARK_GPU_COPY_DEVICE_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_IO_ERROR;
	return SPARK_STATUS_OK;
}

typedef struct Ds41ReplayCtx { Ds41State *state; uint32_t greedy, drafts, tree; } Ds41ReplayCtx;

static SparkStatus Ds41ReplayCb(void *o)
{
	Ds41ReplayCtx *rc = (Ds41ReplayCtx *)o; Ds41State *st = rc->state;
	if ( SparkGpuMemcpyAsync(st->forward.draft, st->forward.host_draft, sizeof(Ds41Draft), SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_IO_ERROR;
	SparkStatus s = Ds41RunForward(st, DS41_STAGES, (const uint16_t **)0, (const float **)0);
	return s == SPARK_STATUS_OK ? Ds41Heads(st, rc->greedy, rc->drafts, rc->tree) : s;
}

static SparkStatus Ds41Propose(void *o, const SparkDraftServerRequest *req, SparkDraftBridgeNode *nodes, uint32_t cap, uint32_t *count)
{
	Ds41State *st = (Ds41State *)o; DsparkRingSequence *seq = 0; SparkDraftProposePlan plan;
	SparkStatus s = SparkDraftStageProposeRingBegin(&st->ring, req, req->position > DS41_WINDOW ? req->position - DS41_WINDOW : 0u, DS41_BLOCK, cap, st->stream, Ds41CopyCb, st, &seq, &plan, count);
	if ( s != SPARK_STATUS_OK ) return s;
	const uint32_t greedy = req->sampling.inverse_temperature > 0.0f ? 0u : 1u;
	s = Ds41FillDraft(st, seq, req->anchor_token_id, req->position, plan.tree, plan.drafts, &req->sampling);
	if ( s == SPARK_STATUS_OK ) { Ds41ReplayCtx rc = { st, greedy, plan.drafts, plan.tree }; s = SparkDrafterGraphRun(&st->graphs, st->stream, ((uint64_t)greedy << 32u) | ((uint64_t)plan.tree << 16u) | (uint64_t)plan.drafts, Ds41ReplayCb, &rc); }
	s = DsparkSettle(st->stream, s);
	if ( s != SPARK_STATUS_OK ) return s;
	const Ds41Picks *p = st->forward.host_picks;
	*count = DsparkPackMarkovTree(req->anchor_token_id, plan.source, p->tokens, p->scores, p->alt_tokens, p->alt_scores, p->branch_fork, p->branch_len, &p->branch_tokens[0][0], &p->branch_scores[0][0], DS41_BRANCHES, DS41_BRANCH_LEN, plan.tree, plan.drafts, plan.requested, plan.limit, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

SPARK_DRAFT_STAGE_EXPORT(ds41, "dsv41-dspark", Ds41Open, Ds41Ingest, Ds41Propose, Ds41Close)

__attribute__((visibility("default"))) SparkStatus spark_dsv41_dspark_ring(void *o, uint64_t id, uint16_t *k, int64_t *pos)
{
	Ds41State *st = (Ds41State *)o; const DsparkRingSequence *seq = st != 0 ? DsparkRingLive(&st->ring, id) : 0;
	if ( seq == 0 || k == 0 || pos == 0 ) return SPARK_STATUS_NOT_FOUND;
	memcpy(pos, seq->positions, (size_t)DS41_WINDOW * sizeof(int64_t));
	return DsparkReadback(k, seq->cache, DS41_RING_BYTES);
}

__attribute__((visibility("default"))) SparkStatus spark_dsv41_dspark_forward(void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint16_t *h, float *logits, uint64_t *ns)
{
	Ds41State *st = (Ds41State *)o; const DsparkRingSequence *seq = st != 0 ? DsparkRingLive(&st->ring, id) : 0; const uint64_t t0 = SparkMonotonicNs(); SparkRowSampling gr;
	if ( seq == 0 ) return SPARK_STATUS_NOT_FOUND;
	memset(&gr, 0, sizeof(gr));
	SparkStatus s = Ds41Prepare(st, seq, anchor, pos, &gr);
	if ( s == SPARK_STATUS_OK ) s = Ds41RunForward(st, DS41_STAGES, (const uint16_t **)0, (const float **)0);
	s = DsparkSettle(st->stream, s);
	if ( ns != 0 ) *ns = SparkMonotonicNs() - t0;
	if ( s == SPARK_STATUS_OK && h != 0 ) s = DsparkReadback(h, st->forward.hidden, (size_t)DS41_BLOCK * DS41_HIDDEN * sizeof(uint16_t));
	return s == SPARK_STATUS_OK && logits != 0 ? DsparkReadback(logits, st->forward.logits, (size_t)DS41_BLOCK * DS41_VOCAB * sizeof(float)) : s;
}

__attribute__((visibility("default"))) SparkStatus spark_dsv41_dspark_trace(void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint32_t stages, uint16_t *streams, float *pre)
{
	Ds41State *st = (Ds41State *)o; const DsparkRingSequence *seq = st != 0 ? DsparkRingLive(&st->ring, id) : 0; const uint16_t *sa = 0; const float *pa = 0; SparkRowSampling gr;
	if ( seq == 0 || streams == 0 || pre == 0 || stages > DS41_STAGES ) return SPARK_STATUS_INVALID_ARGUMENT;
	memset(&gr, 0, sizeof(gr));
	SparkStatus s = Ds41Prepare(st, seq, anchor, pos, &gr);
	if ( s == SPARK_STATUS_OK ) s = Ds41RunForward(st, stages, &sa, &pa);
	s = DsparkSettle(st->stream, s);
	if ( s == SPARK_STATUS_OK ) s = DsparkReadback(streams, sa, (size_t)DS41_BLOCK * DS41_HC_FLAT * sizeof(uint16_t));
	return s == SPARK_STATUS_OK ? DsparkReadback(pre, pa, (size_t)DS41_BLOCK * DS41_HC * sizeof(float)) : s;
}
