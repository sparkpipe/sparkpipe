#pragma once
#include <stdalign.h>
#include "inference/runner/draft_stage.h"
#include "inference/kernels/topk_exact_plan.h"
#include "skl2_norm_embedded.h"
#include "skl2_route_embedded.h"

#define A256 A256
#define Z0 Z0
#define U0 U0
#define F0 F0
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
#define DS41_EXPERT_SLOTS (DS41_STAGES * DS41_EXPERTS * DS41_EXPERT_PARTS)
_Static_assert(DS41_ACTIVE == 3u, "ds41 active");
#define DS41_TOPK_CAP (2u * ((DS41_VOCAB + DS41_TOPK_CHUNK - 1u) / DS41_TOPK_CHUNK) * DS41_SAMPLED)
typedef struct Ds41Matrix {
	const uint8_t *weight, *scale;
	uint8_t *rows_scale;
	uint32_t rows, columns;
} Ds41Matrix;
typedef struct Ds41Stage {
	const float *sink, *gate_bias, *hc_attn_fn, *hc_attn_base, *hc_attn_scale;
	const float *hc_ffn_fn, *hc_ffn_base, *hc_ffn_scale;
	const uint16_t *q_norm, *kv_norm, *attn_norm, *ffn_norm, *gate;
	Ds41Matrix wq_a, wq_b, wkv, wo_a, wo_b, shared_w1, shared_w2, shared_w3;
	const uint8_t *const *experts;
} Ds41Stage;
typedef struct Ds41Draft {
	const uint16_t *ring;
	uint64_t seed;
	uint32_t positions[DS41_BLOCK], anchor, noise, greedy, tree, drafts, top_k;
	float inverse_temperature, nucleus;
	uint8_t valid[DS41_WINDOW];
} Ds41Draft;
typedef struct Ds41RoutePlan {
	uint32_t expert[DS41_PAIRS], count[DS41_PAIRS], pairs[DS41_PAIRS][DS41_BLOCK];
} Ds41RoutePlan;
typedef struct Ds41Picks {
	uint64_t keys[DS41_BLOCK], alt_keys[DS41_BLOCK], branch_keys[DS41_BRANCHES];
	uint32_t tokens[DS41_BLOCK], alt_tokens[DS41_BLOCK];
	float scores[DS41_BLOCK], alt_scores[DS41_BLOCK];
	uint32_t branch_fork[DS41_BRANCHES], branch_len[DS41_BRANCHES];
	uint32_t branch_tokens[DS41_BRANCHES][DS41_BRANCH_LEN];
	float branch_scores[DS41_BRANCHES][DS41_BRANCH_LEN];
} Ds41Picks;
typedef struct Ds41Host {
	uint16_t taps[(uint64_t)DS41_INGEST_ROWS * DS41_TAP_WIDTH];
	uint32_t positions[DS41_INGEST_ROWS];
	Ds41Draft draft;
	Ds41Picks picks;
} Ds41Host;
typedef struct Ds41Dev {
	A256 Ds41Draft draft;
	A256 Ds41Picks picks;
	A256 Ds41RoutePlan route_plan;
	A256 const uint8_t *expert_table[DS41_EXPERT_SLOTS];
	A256 float rope_inverse[DS41_ROPE / 2u];
	A256 uint16_t taps[(uint64_t)DS41_INGEST_ROWS * DS41_TAP_WIDTH];
	A256 uint16_t taps_quant[(uint64_t)DS41_INGEST_ROWS * DS41_TAP_WIDTH];
	A256 uint32_t positions[DS41_INGEST_ROWS];
	A256 uint16_t main_raw[(uint64_t)DS41_INGEST_ROWS * DS41_HIDDEN];
	A256 uint16_t main[(uint64_t)DS41_INGEST_ROWS * DS41_HIDDEN];
	A256 uint16_t main_quant[(uint64_t)DS41_INGEST_ROWS * DS41_HIDDEN];
	A256 uint16_t key_raw[(uint64_t)DS41_INGEST_ROWS * DS41_HEAD_DIM];
	A256 uint16_t streams[2][DS41_BLOCK * DS41_HC_FLAT];
	A256 float mix_partials[DS41_BLOCK * DS41_HC_PARTIALS];
	A256 float pre_initial[DS41_BLOCK * DS41_HC], attn_pre[DS41_BLOCK * DS41_HC];
	A256 float attn_post[DS41_BLOCK * DS41_HC], attn_comb[DS41_BLOCK * DS41_HC * DS41_HC];
	A256 float ffn_pre[2][DS41_BLOCK * DS41_HC], ffn_post[DS41_BLOCK * DS41_HC];
	A256 float ffn_comb[DS41_BLOCK * DS41_HC * DS41_HC];
	A256 uint16_t collapsed[DS41_BLOCK * DS41_HIDDEN], x[DS41_BLOCK * DS41_HIDDEN], xq[DS41_BLOCK * DS41_HIDDEN];
	A256 uint16_t q_raw[DS41_BLOCK * DS41_QUERY_RANK], q_normed[DS41_BLOCK * DS41_QUERY_RANK];
	A256 uint16_t q_quant[DS41_BLOCK * DS41_QUERY_RANK], q[(uint64_t)DS41_BLOCK * DS41_QUERY_WIDTH];
	A256 uint16_t kv_raw[DS41_BLOCK * DS41_HEAD_DIM], kv[DS41_BLOCK * DS41_HEAD_DIM];
	A256 uint16_t attended[(uint64_t)DS41_BLOCK * DS41_QUERY_WIDTH],
		grouped[(uint64_t)DS41_BLOCK * DS41_QUERY_WIDTH];
	A256 uint16_t projected[DS41_BLOCK * DS41_O_WIDTH], projected_quant[DS41_BLOCK * DS41_O_WIDTH];
	A256 uint16_t attn_out[DS41_BLOCK * DS41_HIDDEN];
	A256 float route_weight[DS41_PAIRS], gate_scores[DS41_BLOCK * DS41_EXPERTS];
	A256 uint32_t route_expert[DS41_PAIRS], candidates[DS41_SAMPLED], topk_positions[DS41_TOPK_CAP];
	A256 uint16_t pair_gate[DS41_PAIRS * DS41_MOE], pair_up[DS41_PAIRS * DS41_MOE];
	A256 uint16_t pair_hidden[DS41_PAIRS * DS41_MOE], pair_down[DS41_PAIRS * DS41_HIDDEN];
	A256 uint16_t shared_gate[DS41_BLOCK * DS41_MOE], shared_up[DS41_BLOCK * DS41_MOE];
	A256 uint16_t shared_hidden[DS41_BLOCK * DS41_MOE], shared_out[DS41_BLOCK * DS41_HIDDEN];
	A256 uint16_t moe_out[DS41_BLOCK * DS41_HIDDEN], hidden[DS41_BLOCK * DS41_HIDDEN],
		normed[DS41_BLOCK * DS41_HIDDEN];
	A256 float logits[(uint64_t)DS41_BLOCK * DS41_VOCAB], row[DS41_VOCAB], topk_values[DS41_TOPK_CAP];
} Ds41Dev;
typedef struct Ds41State {
	SparkWeightdLazyPack *pack;
	SparkGpuStream stream;
	Ds41Host *host;
	Ds41Dev *dev;
	uint8_t *rows_scales;
	float *softmax_partials;
	uint16_t *rings;
	uint32_t multiprocessors, noise_token;
	float epsilon, hc_epsilon, route_scale, swiglu_limit, rope_theta, softmax_scale;
	const uint16_t *embed, *head, *final_norm, *markov_embed, *markov_head, *confidence, *main_norm;
	Ds41Matrix main_proj;
	Ds41Stage stages[DS41_STAGES];
	const uint8_t *host_experts[DS41_EXPERT_SLOTS];
	uint64_t rows_scales_bytes, frames, rows;
	SparkDrafterGraphCache graphs;
	DsparkRingPool ring;
} Ds41State;
#define DS41_DK(k, gx, gy, bx, s, ...) \
	DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_##k, (gx), (gy), (bx), 0u, (s), __VA_ARGS__)
#define DS41_NORM(id, gx, gy, bx, s, ...) NORMSKL2_LAUNCH((id), (gx), (gy), 1u, (bx), 1u, 0u, (s), __VA_ARGS__)
#define DS41_ROUTE(id, gx, gy, bx, s, ...) ROUTESKL2_LAUNCH((id), (gx), (gy), 1u, (bx), 1u, 0u, (s), __VA_ARGS__)
static SparkGpuError Ds41TopkSample(Ds41State *st)
{
	Ds41Dev *f = st->dev;
	const uint64_t lvl = LmTopkExactCandidateEntries(DS41_VOCAB, DS41_SAMPLED, DS41_TOPK_CHUNK);
	if ( 1u <= LM_TOPK_EXACT_CHUNKED_ROWS && lvl != 0u ) {
		if ( 2u * lvl > DS41_TOPK_CAP )
			return SPARK_GPU_ERROR_INVALID_VALUE;
		if ( lvl <= UINT32_MAX && LmTopkExactCandidateEntries((uint32_t)lvl, DS41_SAMPLED, DS41_TOPK_CHUNK) == 0u ) {
			const uint32_t chs = (DS41_VOCAB + DS41_TOPK_CHUNK - 1u) / DS41_TOPK_CHUNK;
			const SparkGpuArg a[] = {
				DA_P(f->row), DA_P(f->topk_values), DA_P(f->topk_positions), DA_U32(DS41_VOCAB),
				DA_U32(DS41_SAMPLED), DA_U32(DS41_TOPK_CHUNK), DA_U32(chs), DA_P(f->candidates),
				Z0, Z0, Z0, U0, DA_U32(1u)
			};
			SparkGpuError e = RouteSkl2LaunchArgs(ROUTESKL2_d41_topk_exact_chunk_reg_256,
				chs, 1u, 1u, DSPARK_THREADS, 1u, 0u, st->stream, a, 13u);
			return e != SPARK_GPU_SUCCESS ? e : RouteSkl2LaunchArgs(ROUTESKL2_d41_topk_exact_gather_reg_256,
				1u, 1u, 1u, DSPARK_THREADS, 1u, 0u, st->stream, a, 13u);
		}
	}
	return DS41_ROUTE(ROUTESKL2_d41_topk_exact_fast_256, 1u, 1u, DSPARK_THREADS, st->stream,
		DA_P(f->row), Z0, Z0, DA_U32(DS41_VOCAB), DA_U32(DS41_SAMPLED),
		DA_U32(DS41_VOCAB), DA_U32(1u), DA_P(f->candidates), Z0, Z0, Z0, U0, DA_U32(1u));
}
static SparkStatus Ds41Shape(Ds41State *st, const SparkJsonDocument *doc)
{
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config");
	const int32_t ckpt = DsparkMember(doc, cfg, "checkpoint_config");
	const DsparkExpectedU64 exp[] = {
		{ ckpt, "dim", DS41_HIDDEN }, { ckpt, "n_heads", DS41_HEADS },
		{ ckpt, "head_dim", DS41_HEAD_DIM }, { ckpt, "rope_head_dim", DS41_ROPE },
		{ ckpt, "q_lora_rank", DS41_QUERY_RANK }, { ckpt, "o_groups", DS41_GROUPS },
		{ ckpt, "o_lora_rank", DS41_O_RANK }, { ckpt, "window_size", DS41_WINDOW },
		{ ckpt, "dspark_block_size", DS41_BLOCK }, { ckpt, "vocab_size", DS41_VOCAB },
		{ ckpt, "dspark_markov_rank", DS41_MARKOV }, { ckpt, "dspark_n_routed_experts", DS41_EXPERTS },
		{ ckpt, "dspark_n_activated_experts", DS41_ACTIVE }, { ckpt, "moe_inter_dim", DS41_MOE },
		{ ckpt, "hc_mult", DS41_HC }, { ckpt, "hc_sinkhorn_iters", DS41_SINKHORN },
		{ ckpt, "n_mtp_layers", DS41_STAGES }, { ckpt, "n_layers", DS41_LAYERS }
	};
	const struct {
		const char *n;
		float *v;
	} flt[] = {
		{ "norm_eps", &st->epsilon }, { "hc_eps", &st->hc_epsilon },
		{ "route_scale", &st->route_scale }, { "swiglu_limit", &st->swiglu_limit },
		{ "rope_theta", &st->rope_theta }
	};
	SparkStatus s = DsparkCheckU64Table(doc, "dsv41 dspark", exp, 18u);
	if ( s == SPARK_STATUS_OK )
		s = DsparkGetU32Bound(doc, ckpt, "dspark_noise_token_id", DS41_VOCAB, &st->noise_token);
	for ( uint32_t i = 0u; i < 5u && s == SPARK_STATUS_OK; i++ ) {
		s = DsparkGetFloatReq(doc, ckpt, flt[i].n, flt[i].v, true);
		if ( s != SPARK_STATUS_OK )
			fprintf(stderr, "dsv41 dspark: checkpoint_config %s is missing or invalid\n", flt[i].n);
	}
	st->softmax_scale = (float)(1.0 / sqrt((double)DS41_HEAD_DIM));
	return s;
}
typedef struct Ds41PackCtx {
	const SparkJsonDocument *doc;
	uint64_t base;
	uint32_t stage;
} Ds41PackCtx;
static SparkStatus Ds41Named(const Ds41State *st, const Ds41PackCtx *c, const char *suf, uint64_t bytes, void *dst)
{
	char name[160];
	const void *ptr = 0;
	snprintf(name, sizeof(name), "mtp.%u.%s", c->stage, suf);
	SparkStatus s = DsparkTensorBytes(st->pack, c->doc, c->base, "dsv41 dspark", name, bytes, &ptr);
	if ( s == SPARK_STATUS_OK )
		memcpy(dst, &ptr, sizeof(ptr));
	return s;
}
static SparkStatus Ds41MatrixLoad(Ds41State *st, const Ds41PackCtx *c, const char *pfx, uint64_t rc, Ds41Matrix *m)
{
	char w[128], sc[128];
	const uint32_t r = (uint32_t)(rc >> 32u), col = (uint32_t)rc;
	snprintf(w, sizeof(w), "%s.weight", pfx);
	snprintf(sc, sizeof(sc), "%s.scale", pfx);
	m->rows = r;
	m->columns = col;
	SparkStatus s = Ds41Named(st, c, w, (uint64_t)r * col, &m->weight);
	if ( s == SPARK_STATUS_OK )
		s = Ds41Named(st, c, sc, (uint64_t)(r / DS41_QDQ) * (col / DS41_QDQ), &m->scale);
	st->rows_scales_bytes += (uint64_t)r * (col / DS41_QDQ);
	return s;
}
#define DS41_RC(r, c) (((uint64_t)(r) << 32u) | (uint64_t)(c))
static SparkStatus Ds41StageMats(Ds41State *st, const Ds41PackCtx *c)
{
	Ds41Stage *s = &st->stages[c->stage];
	const struct {
		const char *pfx;
		uint64_t rc;
		Ds41Matrix *m;
	} mats[] = {
		{ "attn.wq_a", DS41_RC(DS41_QUERY_RANK, DS41_HIDDEN), &s->wq_a },
		{ "attn.wq_b", DS41_RC(DS41_QUERY_WIDTH, DS41_QUERY_RANK), &s->wq_b },
		{ "attn.wkv", DS41_RC(DS41_HEAD_DIM, DS41_HIDDEN), &s->wkv },
		{ "attn.wo_a", DS41_RC(DS41_O_WIDTH, DS41_GROUP_WIDTH), &s->wo_a },
		{ "attn.wo_b", DS41_RC(DS41_HIDDEN, DS41_O_WIDTH), &s->wo_b },
		{ "ffn.shared_experts.w1", DS41_RC(DS41_MOE, DS41_HIDDEN), &s->shared_w1 },
		{ "ffn.shared_experts.w2", DS41_RC(DS41_HIDDEN, DS41_MOE), &s->shared_w2 },
		{ "ffn.shared_experts.w3", DS41_RC(DS41_MOE, DS41_HIDDEN), &s->shared_w3 }
	};
	SparkStatus st_code = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < 8u && st_code == SPARK_STATUS_OK; i++ )
		st_code = Ds41MatrixLoad(st, c, mats[i].pfx, mats[i].rc, mats[i].m);
	return st_code;
}
static SparkStatus Ds41StagePlain(Ds41State *st, const Ds41PackCtx *c)
{
	Ds41Stage *s = &st->stages[c->stage];
	const uint64_t hcf = (uint64_t)DS41_HC_MIX * DS41_HC_FLAT * sizeof(float);
	const struct {
		const char *suf;
		uint64_t bytes;
		void *dst;
	} plain[] = {
		{ "attn.attn_sink", DS41_HEADS * sizeof(float), &s->sink },
		{ "attn.q_norm.weight", DS41_QUERY_RANK * sizeof(uint16_t), &s->q_norm },
		{ "attn.kv_norm.weight", DS41_HEAD_DIM * sizeof(uint16_t), &s->kv_norm },
		{ "attn_norm.weight", DS41_HIDDEN * sizeof(uint16_t), &s->attn_norm },
		{ "ffn_norm.weight", DS41_HIDDEN * sizeof(uint16_t), &s->ffn_norm },
		{ "ffn.gate.weight", (uint64_t)DS41_EXPERTS * DS41_HIDDEN * sizeof(uint16_t), &s->gate },
		{ "ffn.gate.bias", DS41_EXPERTS * sizeof(float), &s->gate_bias },
		{ "hc_attn_fn", hcf, &s->hc_attn_fn },
		{ "hc_attn_base", DS41_HC_MIX * sizeof(float), &s->hc_attn_base },
		{ "hc_attn_scale", 3u * sizeof(float), &s->hc_attn_scale },
		{ "hc_ffn_fn", hcf, &s->hc_ffn_fn },
		{ "hc_ffn_base", DS41_HC_MIX * sizeof(float), &s->hc_ffn_base },
		{ "hc_ffn_scale", 3u * sizeof(float), &s->hc_ffn_scale }
	};
	SparkStatus st_code = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < 13u && st_code == SPARK_STATUS_OK; i++ )
		st_code = Ds41Named(st, c, plain[i].suf, plain[i].bytes, plain[i].dst);
	return st_code == SPARK_STATUS_OK ? Ds41StageMats(st, c) : st_code;
}
static SparkStatus Ds41StageExperts(Ds41State *st, const Ds41PackCtx *c)
{
	const struct {
		const char *n;
		uint32_t r, col;
	} parts[3] = {
		{ "w1", DS41_MOE, DS41_HIDDEN }, { "w2", DS41_HIDDEN, DS41_MOE }, { "w3", DS41_MOE, DS41_HIDDEN }
	};
	SparkStatus s = Ds41StagePlain(st, c);
	for ( uint32_t ep = 0u; ep < DS41_EXPERTS * 3u && s == SPARK_STATUS_OK; ++ep ) {
		const uint32_t e = ep / 3u, p = ep % 3u;
		const uint64_t idx = ((uint64_t)c->stage * DS41_EXPERTS + e) * DS41_EXPERT_PARTS + 2u * p;
		char nm[128];
		snprintf(nm, sizeof(nm), "ffn.experts.%u.%s.scale", e, parts[p].n);
		s = Ds41Named(st, c, nm, (uint64_t)parts[p].r * (parts[p].col / DS41_QDQ), &st->host_experts[idx]);
		snprintf(nm, sizeof(nm), "ffn.experts.%u.%s.weight", e, parts[p].n);
		if ( s == SPARK_STATUS_OK )
			s = Ds41Named(st, c, nm, (uint64_t)parts[p].r * (parts[p].col / 2u), &st->host_experts[idx + 1u]);
	}
	return s;
}
static SparkStatus Ds41Weights(Ds41State *st, const char *path)
{
	SparkJsonDocument doc;
	uint64_t base = 0u;
	memset(&doc, 0, sizeof(doc));
	SparkStatus s = DsparkLoadManifest(path, &doc, &base);
	if ( s == SPARK_STATUS_OK )
		s = Ds41Shape(st, &doc);
	if ( s == SPARK_STATUS_OK ) {
		const DsparkBf16Spec top[] = {
			{ "target.embed", (uint64_t)DS41_VOCAB * DS41_HIDDEN, &st->embed },
			{ "target.head", (uint64_t)DS41_VOCAB * DS41_HIDDEN, &st->head }
		};
		s = DsparkLoadBf16Table(st->pack, &doc, base, "dsv41 dspark", top, 2u);
	}
	const struct {
		uint32_t stg;
		const char *suf;
		uint64_t bytes;
		void *dst;
	} named[] = {
		{ DS41_STAGES - 1u, "norm.weight", DS41_HIDDEN * sizeof(uint16_t), &st->final_norm },
		{ DS41_STAGES - 1u, "markov_head.embed.weight", (uint64_t)DS41_VOCAB * DS41_MARKOV * sizeof(uint16_t),
		&st->markov_embed },
		{ DS41_STAGES - 1u, "markov_head.head.weight", (uint64_t)DS41_VOCAB * DS41_MARKOV * sizeof(uint16_t),
		&st->markov_head },
		{ DS41_STAGES - 1u, "confidence_head.proj.weight", DS41_CONFIDENCE * sizeof(uint16_t), &st->confidence },
		{ 0u, "main_norm.weight", DS41_HIDDEN * sizeof(uint16_t), &st->main_norm }
	};
	for ( uint32_t i = 0u; i < 5u && s == SPARK_STATUS_OK; i++ ) {
		const Ds41PackCtx c = { &doc, base, named[i].stg };
		s = Ds41Named(st, &c, named[i].suf, named[i].bytes, named[i].dst);
	}
	const Ds41PackCtx c0 = { &doc, base, 0u };
	if ( s == SPARK_STATUS_OK )
		s = Ds41MatrixLoad(st, &c0, "main_proj", DS41_RC(DS41_HIDDEN, DS41_TAP_WIDTH), &st->main_proj);
	for ( uint32_t stg = 0u; stg < DS41_STAGES && s == SPARK_STATUS_OK; stg++ ) {
		const Ds41PackCtx cs = { &doc, base, stg };
		s = Ds41StageExperts(st, &cs);
	}
	SparkJsonDocumentDestroy(&doc);
	return s;
}
static SparkStatus Ds41Expand(Ds41State *st, Ds41Matrix *m, uint64_t *used)
{
	const uint32_t g = m->columns / DS41_QDQ;
	m->rows_scale = st->rows_scales + *used;
	*used += (uint64_t)m->rows * g;
	if ( DS41_DK(expand_scales_256, st->multiprocessors, 1u, DSPARK_THREADS, st->stream, DA_P(m->scale), Z0,
		DA_P(m->rows_scale), DA_U32(m->rows), DA_U32(g),
		U0, U0) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}
static SparkStatus Ds41Tables(Ds41State *st)
{
	static const float init[DS41_BLOCK * DS41_HC] = {
		1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f,
		0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f
	};
	uint64_t used = 0u;
	if ( SparkGpuMemcpy(st->dev->expert_table, st->host_experts, sizeof(st->host_experts),
		SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(st->dev->pre_initial, init, sizeof(init), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_IO_ERROR;
	SparkStatus s = Ds41Expand(st, &st->main_proj, &used);
	for ( uint32_t stg = 0u; stg < DS41_STAGES && s == SPARK_STATUS_OK; stg++ ) {
		Ds41Stage *d = &st->stages[stg];
		Ds41Matrix *ms[] = { &d->wq_a, &d->wq_b, &d->wkv, &d->wo_a, &d->wo_b, &d->shared_w1, &d->shared_w2, &d->shared_w3 };
		d->experts = (const uint8_t *const *)(st->dev->expert_table + (uint64_t)stg * DS41_EXPERTS * DS41_EXPERT_PARTS);
		for ( uint32_t i = 0u; i < 8u && s == SPARK_STATUS_OK; i++ )
			s = Ds41Expand(st, ms[i], &used);
	}
	if ( s == SPARK_STATUS_OK )
		s = DsparkUploadRopeTable(st->dev->rope_inverse, DS41_ROPE / 2u, DS41_ROPE, st->rope_theta, st->stream);
	if ( s == SPARK_STATUS_OK && (SparkGpuGetLastError() != SPARK_GPU_SUCCESS ||
		SparkGpuStreamSynchronize(st->stream) != SPARK_GPU_SUCCESS) )
		s = SPARK_STATUS_INTERNAL_ERROR;
	return s;
}
static SparkStatus Ds41Scratch(Ds41State *st, uint64_t ctx_b)
{
	int32_t mps = 0;
	void *hp = 0, *dp = 0;
	if ( !DsparkRingPoolInit(&st->ring, DS41_WINDOW, DS41_SEQUENCES_MAX, ctx_b, DS41_RING_ELEMENTS, &st->rings) ||
		SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	st->multiprocessors = (uint32_t)mps;
	const size_t rsb = ((size_t)st->rows_scales_bytes + 255u) & ~(size_t)255u;
	const size_t spb = (((size_t)DS41_BLOCK * 8u * st->multiprocessors * sizeof(float)) + 255u) & ~(size_t)255u;
	if ( !DsparkAllocHost(&hp, sizeof(*st->host)) ||
		SparkGpuMalloc(&dp, sizeof(*st->dev) + rsb + spb) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	st->host = (Ds41Host *)hp;
	st->dev = (Ds41Dev *)dp;
	st->rows_scales = (uint8_t *)(st->dev + 1);
	st->softmax_partials = (float *)(st->rows_scales + rsb);
	return SPARK_STATUS_OK;
}
