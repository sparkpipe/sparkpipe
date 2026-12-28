#include <math.h>
#include "inference/runner/draft_stage.h"
#include "inference/kernels/dense_rows.h"
#include "inference/kernels/scale.h"
#include "sparkpipe/spark_gigachat4_model.h"
#include "sparkpipe/spark_weight_codec.h"
#include "skl2_gigachat4_embedded.h"

#define GC4M_VOCAB SPARK_GIGACHAT4_MODEL_VOCAB
#define GC4M_Q_LORA SPARK_GIGACHAT4_MODEL_Q_LORA
#define GC4M_KV_LORA SPARK_GIGACHAT4_MODEL_KV_LORA
#define GC4M_QK_NOPE SPARK_GIGACHAT4_MODEL_QK_NOPE
#define GC4M_QK_ROPE SPARK_GIGACHAT4_MODEL_QK_ROPE
#define GC4M_QK_DIM SPARK_GIGACHAT4_MODEL_QK_DIM
#define GC4M_V_DIM SPARK_GIGACHAT4_MODEL_V_DIM
#define GC4M_SLOT SPARK_GIGACHAT4_MODEL_SLOT
#define GC4M_NRANK SPARK_GIGACHAT4_MODEL_NORM_RANK
#define GC4M_WINDOW 2048u
#define GC4M_STEPS 8u
#define GC4M_ING_R 128u
#define GC4M_SEQ_MAX 256u
#define GC4M_RING_EL ((uint64_t)GC4M_WINDOW * GC4M_SLOT)
#define GC4M_GW SPARK_GIGACHAT4_MODEL_NORM_GATE_WEIGHT

#define GIGA_SET_STEP_HOST(st, tok, pos) do { st->host_tokens[0] = tok; st->host_positions[0] = pos; } while (0)

typedef struct Gc4mWeight
{
	const void *weight, *scale;
} Gc4mWeight;

typedef struct Gc4mNorm
{
	const uint16_t *w, *gu, *gd;
} Gc4mNorm;

typedef struct Gc4mPicks
{
	uint32_t tokens[GC4M_STEPS], alt_tokens[GC4M_STEPS];
	float scores[GC4M_STEPS], alt_scores[GC4M_STEPS];
} Gc4mPicks;

typedef struct Gc4mState
{
	SparkWeightdLazyPack *pack;
	SparkGpuStream stream;
	uint32_t multiprocessors, hidden, heads, dense_inter, is_fp8;
	float epsilon, softcap, alpha_q, alpha_kv;
	const float *inv_freq;
	const uint16_t *embed, *head, *eh_proj, *uk, *uv, *o_gate, *ffn_gu, *ffn_down;
	Gc4mNorm enorm, hnorm, in_norm, post_attn_norm, pre_mlp_norm, post_mlp_norm, q_a_norm, kv_a_norm, head_norm;
	Gc4mWeight q_a, q_b, kv_a, o_proj;
	uint8_t *host_slab, *dev_slab;
	uint16_t *host_taps, *taps, *rings, *seq_last_h, *eh_in, *h_cur, *normed, *q_a_buf, *q_c_buf, *q_buf, *q_abs;
	uint16_t *kv_raw, *attn_lat, *attn_v, *o_gate_buf, *proj, *gate_up, *inter, *logits;
	uint32_t *host_positions, *positions, *host_tokens, *tokens_dev, *pos_dev, *top2_tok;
	float *top2_score;
	DsparkRingPool ring;
	int64_t seq_last_pos[GC4M_SEQ_MAX];
	uint64_t frames, rows;
} Gc4mState;

typedef struct GigaLinShape
{
	uint32_t rows, in_d, out_d;
} GigaLinShape;

typedef struct GigaNormSpec
{
	const Gc4mNorm *n;
	uint32_t rows, dim, stride, col;
	float scale;
} GigaNormSpec;

typedef struct GigaLoadCtx
{
	Gc4mState *st;
	const SparkJsonDocument *doc;
	uint64_t base;
} GigaLoadCtx;

typedef struct GigaNormBind
{
	const char *pfx;
	uint32_t dim;
	Gc4mNorm *dst;
} GigaNormBind;

typedef struct GigaStepIn
{
	DsparkRingSequence *seq;
	const uint16_t *prev_h;
	uint32_t tok, pos, start_pos;
} GigaStepIn;

#define GC_B(p, n) \
	((p) = (void *)(base ? base + off : 0), off += (((size_t)(n) * sizeof(*(p)) + 255u) & ~(size_t)255u))
#define GC_SKL(fn, gx, gy, ...) \
	(GigaChat4Skl2_##fn((gx), (gy), 1u, 0u, 1u, st->stream, __VA_ARGS__) == SPARK_GPU_SUCCESS)
#define GC_GEMM(s, w, x, y, r, k, n) \
	do { \
		if ((s) == SPARK_STATUS_OK) \
			(s) = DsparkGemm((w), (x), (y), (r), (k), (n), st->multiprocessors, st->stream); \
	} while (0)
#define GC_LIN(s, w, x, y, r, k, n) \
	do { \
		if ((s) == SPARK_STATUS_OK) \
			(s) = GigaLinear(st, (w), (x), (y), (GigaLinShape){ (r), (k), (n) }); \
	} while (0)
#define GC_NRM(s, nm, r, d, sw, c, sc, x, y) \
	do { \
		if ((s) == SPARK_STATUS_OK) \
			(s) = GigaNormRun(st, &(const GigaNormSpec){ (nm), (r), (d), (sw), (c), (sc) }, (x), (y)); \
	} while (0)
#define GC_H2D(d, s, b) \
	(SparkGpuMemcpyAsync((d), (s), (b), SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) == SPARK_GPU_SUCCESS)
#define GC_D2H(d, s, b) \
	(SparkGpuMemcpyAsync((d), (s), (b), SPARK_GPU_COPY_DEVICE_TO_HOST, st->stream) == SPARK_GPU_SUCCESS)
#define GC_T16(n, e, p) DsparkTensorBf16(lc->st->pack, lc->doc, lc->base, "gigachat4 mtp", (n), (e), (p))
#define GC_TB(n, b, p) DsparkTensorBytes(lc->st->pack, lc->doc, lc->base, "gigachat4 mtp", (n), (b), (p))

static SparkStatus GigaLinear(const Gc4mState *st, const Gc4mWeight *w,
	const uint16_t *src, uint16_t *dst, GigaLinShape sh)
{
	const bool fp8 = w->scale;
	const LmScaleTensor sc = fp8
		? LmScaleTensorBuild(w->scale, LM_SCALE_ENCODING_F32, 1u, sh.out_d, sh.in_d, 1u, 128u)
		: LmScaleTensorNone();
	if (LmDenseRowsC(fp8 ? LM_FMT_FP8 : LM_FMT_BF16, w->weight, sc, src, dst, 0,
			sh.rows, sh.in_d, sh.out_d, 0u, st->multiprocessors, st->stream) != LM_LAUNCH_OK)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus GigaNormRun(const Gc4mState *st, const GigaNormSpec *sp, const uint16_t *src, uint16_t *dst)
{
	if (!GC_SKL(gc4_gated_norm_256, sp->rows, 1u, src, sp->n->w, sp->n->gu, sp->n->gd, dst,
			sp->rows, sp->dim, sp->stride, sp->col, st->epsilon, sp->scale))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus GigaNormAdd(const Gc4mState *st, const Gc4mNorm *n, const uint16_t *src, uint16_t *res)
{
	if (!GC_SKL(gc4_gated_norm_res_add_256, 1u, 1u, src, res, n->w, n->gu, n->gd, res,
			1u, st->hidden, st->hidden, 0u, st->epsilon, GC4M_GW))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus gc4m_close(void *o)
{
	Gc4mState *st = o;
	if (!st) return SPARK_STATUS_OK;
	void *const dev[2] = { st->rings, st->dev_slab }, *const host[1] = { st->host_slab };
	return SparkDraftStageClose(st, st->stream, 0, 0, dev, 2u, host, 1u, st->pack, &st->ring, 0);
}

static SparkStatus GigaLoadNorm(const GigaLoadCtx *lc, const char *pfx, uint32_t dim, Gc4mNorm *n)
{
	char nm[128];
	snprintf(nm, sizeof(nm), "%s.weight", pfx);
	SparkStatus s = GC_T16(nm, dim, &n->w);
	if (s == SPARK_STATUS_OK)
	{
		snprintf(nm, sizeof(nm), "%s.gate_up", pfx);
		s = GC_T16(nm, (uint64_t)GC4M_NRANK * dim, &n->gu);
	}
	if (s == SPARK_STATUS_OK)
	{
		snprintf(nm, sizeof(nm), "%s.gate_down", pfx);
		s = GC_T16(nm, (uint64_t)dim * GC4M_NRANK, &n->gd);
	}
	return s;
}

static SparkStatus GigaLoadLin(const GigaLoadCtx *lc, const char *name, uint32_t r, uint32_t c, Gc4mWeight *w)
{
	char sn[128];
	w->scale = 0;
	if (!lc->st->is_fp8) return GC_TB(name, (uint64_t)r * c * sizeof(uint16_t), &w->weight);
	SparkStatus s = GC_TB(name, (uint64_t)r * c, &w->weight);
	if (s != SPARK_STATUS_OK) return s;
	snprintf(sn, sizeof(sn), "%s.scale", name);
	return GC_TB(sn, (uint64_t)r * ((c + 127u) / 128u) * sizeof(float), &w->scale);
}

static SparkStatus GigaParseCfg(Gc4mState *st, const SparkJsonDocument *doc)
{
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config");
	const int32_t ckpt = DsparkMember(doc, cfg, "checkpoint_config");
	const DsparkExpectedU64 exp[] = {
		{ ckpt, "vocab_size", GC4M_VOCAB }, { ckpt, "q_lora_rank", GC4M_Q_LORA },
		{ ckpt, "kv_lora_rank", GC4M_KV_LORA }, { ckpt, "qk_nope_head_dim", GC4M_QK_NOPE },
		{ ckpt, "qk_rope_head_dim", GC4M_QK_ROPE }, { ckpt, "v_head_dim", GC4M_V_DIM },
	};
	SparkStatus s = DsparkCheckU64Table(doc, "gigachat4 mtp", exp, 6u);
	if (s == SPARK_STATUS_OK) s = DsparkGetU32Bound(doc, ckpt, "hidden_size", 16384u, &st->hidden);
	if (s == SPARK_STATUS_OK) s = DsparkGetU32Bound(doc, ckpt, "num_attention_heads", 128u, &st->heads);
	if (s == SPARK_STATUS_OK) s = DsparkGetU32Bound(doc, ckpt, "intermediate_size", 32768u, &st->dense_inter);
	if (s == SPARK_STATUS_OK) s = DsparkGetU32Bound(doc, ckpt, "is_fp8", 2u, &st->is_fp8);
	if (s == SPARK_STATUS_OK) s = DsparkGetFloatReq(doc, ckpt, "rms_norm_eps", &st->epsilon, true);
	const bool bad =
st->hidden == 0u || (st->hidden & 7u) != 0u || st->heads == 0u || st->dense_inter == 0u || (st->dense_inter & 7u) != 0u
		;
	if (s == SPARK_STATUS_OK && bad) s = SPARK_STATUS_SCHEMA_ERROR;
	st->softcap = DsparkGetFloatOpt(doc, ckpt, "final_logit_softcapping", SPARK_GIGACHAT4_MODEL_LOGIT_SOFTCAP);
	st->alpha_q = (float)sqrt((double)st->hidden / (double)GC4M_Q_LORA);
	st->alpha_kv = (float)sqrt((double)st->hidden / (double)GC4M_KV_LORA);
	return s;
}

static SparkStatus GigaLoadNormsAndLins(const GigaLoadCtx *lc)
{
	Gc4mState *st = lc->st;
	const uint32_t H = st->hidden;
	const GigaNormBind norms[9] = {
		{ "mtp.enorm", H, &st->enorm }, { "mtp.hnorm", H, &st->hnorm },
		{ "mtp.input_norm", H, &st->in_norm }, { "mtp.post_attn_norm", H, &st->post_attn_norm },
		{ "mtp.pre_mlp_norm", H, &st->pre_mlp_norm }, { "mtp.post_mlp_norm", H, &st->post_mlp_norm },
		{ "mtp.attn_q_a_norm", GC4M_Q_LORA, &st->q_a_norm },
		{ "mtp.attn_kv_a_norm", GC4M_KV_LORA, &st->kv_a_norm }, { "mtp.head_norm", H, &st->head_norm },
	};
	SparkStatus s = SPARK_STATUS_OK;
	for (uint32_t i = 0u; i < 9u && s == SPARK_STATUS_OK; ++i)
		s = GigaLoadNorm(lc, norms[i].pfx, norms[i].dim, norms[i].dst);
	if (s == SPARK_STATUS_OK) s = GigaLoadLin(lc, "mtp.attn_q_a", GC4M_Q_LORA, H, &st->q_a);
	if (s == SPARK_STATUS_OK) s = GigaLoadLin(lc, "mtp.attn_q_b", st->heads * GC4M_QK_DIM, GC4M_Q_LORA, &st->q_b);
	if (s == SPARK_STATUS_OK) s = GigaLoadLin(lc, "mtp.attn_kv_a", GC4M_SLOT, H, &st->kv_a);
	if (s == SPARK_STATUS_OK) s = GigaLoadLin(lc, "mtp.attn_out", H, st->heads * GC4M_V_DIM, &st->o_proj);
	return s;
}

static SparkStatus GigaLoadWeights(Gc4mState *st, const char *path)
{
	SparkJsonDocument doc;
	uint64_t base = 0u;
	memset(&doc, 0, sizeof(doc));
	SparkStatus s = DsparkLoadManifest(path, &doc, &base);
	if (s == SPARK_STATUS_OK) s = GigaParseCfg(st, &doc);
	if (s == SPARK_STATUS_OK)
	{
		const void *inv = 0;
		s = DsparkTensorBytes(st->pack, &doc, base, "gigachat4 mtp",
			"yarn_inv_freq", (GC4M_QK_ROPE / 2u) * sizeof(float), &inv);
		st->inv_freq = inv;
	}
	if (s == SPARK_STATUS_OK)
	{
		const uint64_t H = st->hidden, nh = st->heads, di = st->dense_inter;
		const DsparkBf16Spec tbl[] = {
			{ "mtp.embed", GC4M_VOCAB * H, &st->embed },
			{ "mtp.head", GC4M_VOCAB * H, &st->head },
			{ "mtp.eh_proj", H * (2u * H), &st->eh_proj },
			{ "mtp.attn_uk", nh * GC4M_KV_LORA * GC4M_QK_NOPE, &st->uk },
			{ "mtp.attn_uv", nh * GC4M_V_DIM * GC4M_KV_LORA, &st->uv },
			{ "mtp.attn_gate", nh * GC4M_V_DIM * H, &st->o_gate },
			{ "mtp.ffn_gate_up", 2u * di * H, &st->ffn_gu },
			{ "mtp.ffn_down", H * di, &st->ffn_down },
		};
		s = DsparkLoadBf16Table(st->pack, &doc, base, "gigachat4 mtp", tbl, 8u);
	}
	const GigaLoadCtx lc = { st, &doc, base };
	if (s == SPARK_STATUS_OK) s = GigaLoadNormsAndLins(&lc);
	SparkJsonDocumentDestroy(&doc);
	return s;
}

static size_t GigaCarveHost(Gc4mState *st, uint8_t *base)
{
	size_t off = 0u;
	GC_B(st->host_taps, (size_t)GC4M_ING_R * st->hidden);
	GC_B(st->host_positions, GC4M_ING_R);
	GC_B(st->host_tokens, GC4M_ING_R);
	return off;
}

static size_t GigaCarveDev(Gc4mState *st, uint8_t *base)
{
	const size_t H = st->hidden, ih = GC4M_ING_R * H, vw = (size_t)st->heads * GC4M_V_DIM;
	size_t off = 0u;
	GC_B(st->taps, ih);
	GC_B(st->seq_last_h, (size_t)st->ring.capacity * H);
	GC_B(st->eh_in, 2u * ih);
	GC_B(st->h_cur, ih);
	GC_B(st->normed, ih);
	GC_B(st->q_a_buf, GC4M_Q_LORA);
	GC_B(st->q_c_buf, GC4M_Q_LORA);
	GC_B(st->q_buf, (size_t)st->heads * GC4M_QK_DIM);
	GC_B(st->q_abs, (size_t)st->heads * GC4M_SLOT);
	GC_B(st->kv_raw, (size_t)GC4M_ING_R * GC4M_SLOT);
	GC_B(st->attn_lat, (size_t)st->heads * GC4M_KV_LORA);
	GC_B(st->attn_v, vw);
	GC_B(st->o_gate_buf, vw);
	GC_B(st->proj, H);
	GC_B(st->gate_up, (size_t)2u * st->dense_inter);
	GC_B(st->inter, st->dense_inter);
	GC_B(st->logits, GC4M_VOCAB);
	GC_B(st->positions, GC4M_ING_R);
	GC_B(st->tokens_dev, GC4M_ING_R);
	GC_B(st->pos_dev, 1u);
	GC_B(st->top2_tok, 2u);
	GC_B(st->top2_score, 2u);
	return off;
}

static SparkStatus gc4m_init(void *o, const SparkDrafterModuleLane *lane)
{
	Gc4mState *st = (Gc4mState *)o;
	int32_t mps = 0;
	SparkStatus s = GigaLoadWeights(st, lane->pack_path);
	if (s != SPARK_STATUS_OK) return s;
	if (!DsparkRingPoolInit(&st->ring, GC4M_WINDOW, GC4M_SEQ_MAX, lane->context_bytes, GC4M_RING_EL, &st->rings) ||
			SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	const size_t hb = GigaCarveHost(st, 0), db = GigaCarveDev(st, 0);
	if (!DsparkAllocHost((void **)&st->host_slab, hb) ||
			SparkGpuMalloc((void **)&st->dev_slab, db) != SPARK_GPU_SUCCESS ||
			SparkGpuMemset(st->dev_slab, 0, db) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(st->host_slab, 0, hb);
	(void)GigaCarveHost(st, st->host_slab);
	(void)GigaCarveDev(st, st->dev_slab);
	st->multiprocessors = mps > 0 ? (uint32_t)mps : 48u;
	for (uint32_t i = 0u; i < GC4M_SEQ_MAX; ++i) st->seq_last_pos[i] = -1;
	return SPARK_STATUS_OK;
}

static uint32_t GigaCap(const void *o) { return ((const Gc4mState *)o)->ring.capacity; }

static SparkStatus gc4m_open(const SparkDrafterModuleLane *lane, void **out, SparkDrafterModuleBind *bind)
{
	Gc4mState *st = (Gc4mState *)calloc(1u, sizeof(*st));
	return DsparkDrafterOpen(lane, GC4M_RING_EL * sizeof(uint16_t),
		"lane %s context cap is below one GigaChat4 MTP ring window",
		"lane %s: the pack %s is not a GigaChat4 MTP pack this module reads",
		true, out, bind, st, st ? &st->pack : 0, st ? &st->stream : 0,
		gc4m_close, gc4m_init, GigaCap);
}

static SparkStatus Gc4mCopySlots(DsparkRingSequence *dst, const DsparkRingSequence *src,
	uint32_t slot, uint32_t n, void *ctx)
{
	Gc4mState *st = (Gc4mState *)ctx;
	const uint32_t dst_idx = (uint32_t)(dst - st->ring.sequences);
	const uint32_t src_idx = (uint32_t)(src - st->ring.sequences);
	const int64_t sp = st->seq_last_pos[src_idx], dp = st->seq_last_pos[dst_idx];
	const bool dst_ok = dp >= 0 && dst->positions[(uint64_t)dp % GC4M_WINDOW] == dp;
	const uint64_t off = (uint64_t)slot * GC4M_SLOT;
	const size_t bytes = (size_t)((uint64_t)n * GC4M_SLOT * sizeof(uint16_t));
	if (!dst_ok)
		st->seq_last_pos[dst_idx] = -1;
	if (SparkGpuMemcpyAsync(dst->cache + off, src->cache + off, bytes,
			SPARK_GPU_COPY_DEVICE_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if (sp >= 0 && src->positions[(uint64_t)sp % GC4M_WINDOW] == sp)
	{
		const uint32_t sl = (uint32_t)((uint64_t)sp % GC4M_WINDOW);
		if (sl >= slot && sl < slot + n && (!dst_ok || sp > dp))
		{
			const size_t h_bytes = (size_t)st->hidden * sizeof(uint16_t);
			if (SparkGpuMemcpyAsync(st->seq_last_h + (uint64_t)dst_idx * st->hidden,
					st->seq_last_h + (uint64_t)src_idx * st->hidden, h_bytes,
					SPARK_GPU_COPY_DEVICE_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS)
				SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			st->seq_last_pos[dst_idx] = sp;
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus GigaIngestChunk(Gc4mState *st, DsparkRingSequence *seq,
	const SparkTapStreamReaderFrame *fr, uint32_t done, uint32_t part)
{
	const uint32_t H = st->hidden;
	for (uint32_t r = 0u; r < part; ++r) st->host_tokens[r] = fr->tokens ? fr->tokens[done + r] : 0u;
	SparkStatus s = DsparkUploadTapChunk(fr, 1u, H, done, part,
		st->host_taps, st->host_positions, st->taps, st->positions, st->stream);
	if (s == SPARK_STATUS_OK && !GC_H2D(st->tokens_dev, st->host_tokens, (size_t)part * sizeof(uint32_t)))
		s = SPARK_STATUS_IO_ERROR;
	if (s == SPARK_STATUS_OK &&
			DsparkLaunchEmbedBf16(st->embed, st->tokens_dev, st->tokens_dev,
				st->h_cur, part, H, st->stream) != SPARK_GPU_SUCCESS)
		s = SPARK_STATUS_INTERNAL_ERROR;
	GC_NRM(s, &st->enorm, part, H, 2u * H, 0u, GC4M_GW, st->h_cur, st->eh_in);
	GC_NRM(s, &st->hnorm, part, H, 2u * H, H, GC4M_GW, st->taps, st->eh_in);
	GC_GEMM(s, st->eh_proj, st->eh_in, st->h_cur, part, 2u * H, H);
	GC_NRM(s, &st->in_norm, part, H, H, 0u, GC4M_GW, st->h_cur, st->normed);
	GC_LIN(s, &st->kv_a, st->normed, st->kv_raw, part, H, GC4M_SLOT);
	if (s == SPARK_STATUS_OK && !GC_SKL(gc4_mtp_kv_ring_store_256, part, 1u,
			st->kv_raw, st->kv_a_norm.w, st->kv_a_norm.gu, st->kv_a_norm.gd, st->inv_freq,
			seq->cache, st->positions, part, GC4M_WINDOW, st->epsilon, GC4M_GW * st->alpha_kv))
		s = SPARK_STATUS_INTERNAL_ERROR;
	return s;
}

static DsparkRingSequence *GigaBindSeq(Gc4mState *st, const SparkTapStreamReaderFrame *fr, uint32_t *reset_out)
{
	const uint64_t first = fr->header.first_position;
	DsparkRingSequence *seq = DsparkRingLive(&st->ring, fr->header.sequence_id);
	const bool stale = seq && first &&
		(seq->control_generation != fr->header.control_generation || seq->request_id != fr->header.request_id);
	if (stale)
	{
		st->seq_last_pos[(uint32_t)(seq - st->ring.sequences)] = -1;
		seq->retired = 1u;
		seq->last_used = ++st->ring.clock;
		seq = 0;
	}
	*reset_out = (!seq || !first) ? 1u : 0u;
	if (!seq)
	{
		seq = DsparkRingClaim(&st->ring);
		DsparkRingReset(GC4M_WINDOW, seq);
		st->seq_last_pos[(uint32_t)(seq - st->ring.sequences)] = -1;
		seq->live = 1u;
		seq->id = fr->header.sequence_id;
	}
	else if (!first)
	{
		DsparkRingReset(GC4M_WINDOW, seq);
		st->seq_last_pos[(uint32_t)(seq - st->ring.sequences)] = -1;
	}
	seq->control_generation = fr->header.control_generation;
	seq->request_id = fr->header.request_id;
	seq->last_used = ++st->ring.clock;
	return seq;
}

static SparkStatus GigaStreamChunks(Gc4mState *st, DsparkRingSequence *seq,
	const SparkTapStreamReaderFrame *fr, uint32_t skip, uint32_t seq_idx)
{
	const uint32_t H = st->hidden, rows = fr->header.row_count;
	SparkStatus s = SPARK_STATUS_OK;
	for (uint32_t done = skip; done < rows && s == SPARK_STATUS_OK; done += GC4M_ING_R)
	{
		const uint32_t part = rows - done < GC4M_ING_R ? rows - done : GC4M_ING_R;
		s = GigaIngestChunk(st, seq, fr, done, part);
		if (s == SPARK_STATUS_OK && done + part == rows &&
				SparkGpuMemcpyAsync(st->seq_last_h + (uint64_t)seq_idx * H,
					st->taps + (uint64_t)(part - 1u) * H, (size_t)H * sizeof(uint16_t),
					SPARK_GPU_COPY_DEVICE_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS)
			s = SPARK_STATUS_IO_ERROR;
	}
	return s;
}

static void GigaCommitSeq(Gc4mState *st, DsparkRingSequence *seq,
	const SparkTapStreamReaderFrame *fr, uint32_t skip)
{
	const uint64_t first = fr->header.first_position;
	const uint32_t rows = fr->header.row_count;
	for (uint32_t sl = 0u; sl < GC4M_WINDOW; ++sl)
		if (seq->positions[sl] >= (int64_t)first) seq->positions[sl] = -1;
	for (uint32_t r = skip; r < rows; ++r)
	{
		const uint64_t pos = first + r;
		seq->positions[pos % GC4M_WINDOW] = (int64_t)pos;
		seq->tokens[pos % GC4M_WINDOW] = fr->tokens ? fr->tokens[r] : 0u;
	}
	st->seq_last_pos[(uint32_t)(seq - st->ring.sequences)] = (int64_t)(first + rows - 1u);
}

static SparkStatus GigaIngest(void *o, const SparkTapStreamReaderFrame *fr)
{
	Gc4mState *st = o;
	if (!st) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t H = st->hidden, rows = fr ? fr->header.row_count : 0u;
	SparkStatus s = DsparkCheckTapFrame(fr, 1u, H);
	if (s != SPARK_STATUS_OK || !rows) return s;
	s = SparkDraftCheckTapVocab(st, fr, GC4M_VOCAB);
	if (s != SPARK_STATUS_OK) return s;
	const uint64_t first = fr->header.first_position;
	if (first > UINT32_MAX - rows) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t skip = rows > GC4M_WINDOW ? rows - GC4M_WINDOW : 0u;
	uint32_t reset = 0u;
	DsparkRingSequence *seq = GigaBindSeq(st, fr, &reset);
	const uint32_t seq_idx = (uint32_t)(seq - st->ring.sequences);
	if (reset)
	{
		st->seq_last_pos[seq_idx] = -1;
		if (SparkGpuMemsetAsync(st->seq_last_h + (uint64_t)seq_idx * H,
				0, (size_t)H * sizeof(uint16_t), st->stream) != SPARK_GPU_SUCCESS)
			return DsparkSettle(st->stream, SPARK_STATUS_IO_ERROR);
	}
	for (uint32_t r = skip; r < rows; ++r) seq->positions[(first + r) % GC4M_WINDOW] = -1;
	s = GigaStreamChunks(st, seq, fr, skip, seq_idx);
	if (s == SPARK_STATUS_OK) GigaCommitSeq(st, seq, fr, skip);
	else st->seq_last_pos[seq_idx] = -1;
	st->frames++;
	st->rows += rows;
	return DsparkSettle(st->stream, s);
}

static SparkStatus GigaStepProj(Gc4mState *st, const GigaStepIn *in)
{
	const uint32_t H = st->hidden, tok = in->tok, pos = in->pos;
	GIGA_SET_STEP_HOST(st, tok, pos);
	if (!GC_H2D(st->tokens_dev, st->host_tokens, sizeof(uint32_t)) ||
			!GC_H2D(st->pos_dev, st->host_positions, sizeof(uint32_t)) ||
			DsparkLaunchEmbedBf16(st->embed, st->tokens_dev, st->tokens_dev,
				st->normed, 1u, H, st->stream) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus s = SPARK_STATUS_OK;
	GC_NRM(s, &st->enorm, 1u, H, 2u * H, 0u, GC4M_GW, st->normed, st->eh_in);
	GC_NRM(s, &st->hnorm, 1u, H, 2u * H, H, GC4M_GW, in->prev_h, st->eh_in);
	GC_GEMM(s, st->eh_proj, st->eh_in, st->h_cur, 1u, 2u * H, H);
	GC_NRM(s, &st->in_norm, 1u, H, H, 0u, GC4M_GW, st->h_cur, st->normed);
	GC_LIN(s, &st->q_a, st->normed, st->q_a_buf, 1u, H, GC4M_Q_LORA);
	GC_NRM(s, &st->q_a_norm, 1u, GC4M_Q_LORA, GC4M_Q_LORA, 0u, GC4M_GW * st->alpha_q, st->q_a_buf, st->q_c_buf);
	GC_LIN(s, &st->q_b, st->q_c_buf, st->q_buf, 1u, GC4M_Q_LORA, st->heads * GC4M_QK_DIM);
	GC_LIN(s, &st->kv_a, st->normed, st->kv_raw, 1u, H, GC4M_SLOT);
	GC_GEMM(s, st->o_gate, st->normed, st->o_gate_buf, 1u, H, st->heads * GC4M_V_DIM);
	return s;
}

static SparkStatus GigaStepAttend(Gc4mState *st, const GigaStepIn *in)
{
	const uint32_t win_start = in->pos >= GC4M_WINDOW ? in->pos - (GC4M_WINDOW - 1u) : 0u;
	const uint32_t eff_start = in->start_pos > win_start ? in->start_pos : win_start;
	const uint32_t ctx_len = in->pos >= eff_start ? (in->pos - eff_start + 1u) : 1u;
	if (!GC_SKL(gc4_mtp_kv_ring_store_256, 1u, 1u, st->kv_raw, st->kv_a_norm.w, st->kv_a_norm.gu,
				st->kv_a_norm.gd, st->inv_freq, in->seq->cache, st->pos_dev,
				1u, GC4M_WINDOW, st->epsilon, GC4M_GW * st->alpha_kv) ||
			!GC_SKL(glm52_kv_b_key_rope_b1_32, GC4M_KV_LORA / 16u, st->heads, st->q_buf, st->uk,
				st->pos_dev, st->inv_freq, st->q_abs, GC4M_QK_NOPE, GC4M_KV_LORA, GC4M_QK_DIM, 1u, 0u, 0.0f) ||
			!GC_SKL(gc4_mtp_ring_mla_attend_128, st->heads, 1u, st->q_abs, in->seq->cache, st->attn_lat,
				st->heads, eff_start, ctx_len, GC4M_WINDOW, SPARK_GIGACHAT4_MODEL_MLA_QK_SCALE))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if (!GC_SKL(glm52_kv_b_value_b1_gate_32, GC4M_V_DIM / 16u, st->heads, st->attn_lat, st->uv, 0,
				st->attn_v, GC4M_KV_LORA, GC4M_V_DIM, GC4M_V_DIM, 0u, 0u) ||
			!GC_SKL(ling_output_gate_256, 1u, 1u, st->attn_v, st->o_gate_buf, st->heads * GC4M_V_DIM))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus GigaStepFfn(Gc4mState *st)
{
	const uint32_t H = st->hidden;
	SparkStatus s = SPARK_STATUS_OK;
	GC_LIN(s, &st->o_proj, st->attn_v, st->proj, 1u, st->heads * GC4M_V_DIM, H);
	if (s == SPARK_STATUS_OK) s = GigaNormAdd(st, &st->post_attn_norm, st->proj, st->h_cur);
	GC_NRM(s, &st->pre_mlp_norm, 1u, H, H, 0u, GC4M_GW, st->h_cur, st->normed);
	GC_GEMM(s, st->ffn_gu, st->normed, st->gate_up, 1u, H, 2u * st->dense_inter);
	if (s != SPARK_STATUS_OK) return s;
	if (!GC_SKL(ling_silu_mul_limit_256, 1u, 1u, st->gate_up, st->inter, st->dense_inter,
			4u, SPARK_GIGACHAT4_MODEL_SWIGLU_LIMIT))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	GC_GEMM(s, st->ffn_down, st->inter, st->proj, 1u, st->dense_inter, H);
	if (s == SPARK_STATUS_OK) s = GigaNormAdd(st, &st->post_mlp_norm, st->proj, st->h_cur);
	GC_NRM(s, &st->head_norm, 1u, H, H, 0u, GC4M_GW, st->h_cur, st->normed);
	GC_GEMM(s, st->head, st->normed, st->logits, 1u, H, GC4M_VOCAB);
	return s;
}

static SparkStatus GigaRunStep(Gc4mState *st, const GigaStepIn *in, Gc4mPicks *picks, uint32_t k)
{
	uint32_t htok[2];
	float hsc[2];
	SparkStatus s = GigaStepProj(st, in);
	if (s == SPARK_STATUS_OK) s = GigaStepAttend(st, in);
	if (s == SPARK_STATUS_OK) s = GigaStepFfn(st);
	if (s != SPARK_STATUS_OK) return s;
	if (!GC_SKL(gc4_mtp_softcap_top2_256, 1u, 1u, st->logits, st->top2_tok, st->top2_score,
				GC4M_VOCAB, st->softcap) ||
			!GC_D2H(htok, st->top2_tok, sizeof(htok)) ||
			!GC_D2H(hsc, st->top2_score, sizeof(hsc)) ||
			SparkGpuStreamSynchronize(st->stream) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	picks->tokens[k] = htok[0];
	picks->alt_tokens[k] = htok[1];
	picks->scores[k] = hsc[0];
	picks->alt_scores[k] = hsc[1];
	return SPARK_STATUS_OK;
}

static void GigaScrubSeqPos(Gc4mState *st)
{
	for (uint32_t i = 0u; i < st->ring.capacity; ++i)
	{
		const DsparkRingSequence *sq = &st->ring.sequences[i];
		const int64_t p = st->seq_last_pos[i];
		if (!sq->live || sq->retired || (p >= 0 && sq->positions[(uint64_t)p % GC4M_WINDOW] != p))
			st->seq_last_pos[i] = -1;
	}
}

static SparkStatus GigaVerifyAnchorHidden(
	Gc4mState *st, const DsparkRingSequence *seq, uint32_t seq_idx, uint64_t position)
{
	if (position != 0u)
	{
		const int64_t need = (int64_t)(position - 1u);
		if (st->seq_last_pos[seq_idx] != need || seq->positions[(uint64_t)need % GC4M_WINDOW] != need)
			return DsparkSettle(st->stream, SPARK_DRAFTER_MODULE_PROPOSE_AWAIT_TAPS);
		return SPARK_STATUS_OK;
	}
	if (st->seq_last_pos[seq_idx] != -1)
	{
		st->seq_last_pos[seq_idx] = -1;
		if (SparkGpuMemsetAsync(st->seq_last_h + (uint64_t)seq_idx * st->hidden,
				0, (size_t)st->hidden * sizeof(uint16_t), st->stream) != SPARK_GPU_SUCCESS)
			return DsparkSettle(st->stream, SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus GigaPropose(void *o, const SparkDraftServerRequest *req,
	SparkDraftBridgeNode *nodes, uint32_t cap, uint32_t *count)
{
	Gc4mState *st = o;
	DsparkRingSequence *seq = 0;
	SparkDraftProposePlan plan;
	Gc4mPicks picks;
	SparkStatus s = SparkDraftCheckProposeBounds(st, req, nodes, count, (uint64_t)GC4M_VOCAB << 32u);
	if (s != SPARK_STATUS_OK) return s;
	GigaScrubSeqPos(st);
	const uint64_t first = req->position >= GC4M_WINDOW ? req->position - (GC4M_WINDOW - 1u) : 0u;
	s = SparkDraftStageProposeRingBegin(&st->ring, req, first,
		GC4M_STEPS, cap, st->stream, Gc4mCopySlots, st, &seq, &plan, count);
	if (s != SPARK_STATUS_OK) return s;
	const uint32_t seq_idx = (uint32_t)(seq - st->ring.sequences);
	const uint32_t steps = plan.drafts < GC4M_STEPS ? plan.drafts : GC4M_STEPS;
	if (req->position > UINT32_MAX - steps) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	s = GigaVerifyAnchorHidden(st, seq, seq_idx, req->position);
	if (s != SPARK_STATUS_OK) return s;
	uint32_t tok = req->anchor_token_id;
	const uint16_t *prev_h = st->seq_last_h + (uint64_t)seq_idx * st->hidden;
	memset(&picks, 0, sizeof(picks));
	for (uint32_t k = 0u; k < steps; ++k)
	{
		const GigaStepIn in = { seq, prev_h, tok, (uint32_t)(req->position + k), (uint32_t)plan.checked };
		seq->positions[(req->position + k) % GC4M_WINDOW] = -1;
		s = GigaRunStep(st, &in, &picks, k);
		if (s == SPARK_STATUS_OK)
			s = SparkDraftCheckPickedVocab(&picks.tokens[k], &picks.alt_tokens[k], 1u, GC4M_VOCAB);
		if (s != SPARK_STATUS_OK) return DsparkSettle(st->stream, s);
		tok = picks.tokens[k];
		prev_h = st->h_cur;
	}
	*count = DsparkPackMarkovTree(req->anchor_token_id, plan.source, picks.tokens, picks.scores,
		picks.alt_tokens, picks.alt_scores, 0, 0, 0, 0, 0u, 0u,
		plan.tree, steps, plan.requested, plan.limit, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

SPARK_DRAFT_STAGE_EXPORT(gc4m, "gigachat4-mtp", gc4m_open, GigaIngest, GigaPropose, gc4m_close)
