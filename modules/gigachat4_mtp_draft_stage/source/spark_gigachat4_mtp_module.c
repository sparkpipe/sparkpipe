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
#define GC4M_NORM_RANK SPARK_GIGACHAT4_MODEL_NORM_RANK
#define GC4M_FP8_BLOCK 128u
#define GC4M_WINDOW 2048u
#define GC4M_MAX_STEPS 8u
#define GC4M_INGEST_ROWS 128u
#define GC4M_SEQ_MAX 256u
#define GC4M_RING_ELEMS ((uint64_t)GC4M_WINDOW * GC4M_SLOT)
#define GC4M_RING_BYTES (GC4M_RING_ELEMS * sizeof(uint16_t))

typedef struct Gc4mWeight { const void *weight, *scale; } Gc4mWeight;
typedef struct Gc4mNorm { const uint16_t *w, *gu, *gd; } Gc4mNorm;

typedef struct Gc4mPicks
{
	uint32_t tokens[GC4M_MAX_STEPS], alt_tokens[GC4M_MAX_STEPS];
	float scores[GC4M_MAX_STEPS], alt_scores[GC4M_MAX_STEPS];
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
	uint16_t *host_taps, *taps, *rings, *seq_last_h, *eh_in, *h_cur, *normed, *q_a_buf, *q_c_buf, *q_buf, *q_abs;
	uint16_t *kv_raw, *attn_lat, *attn_v, *o_gate_buf, *proj, *gate_up, *inter, *logits;
	uint32_t *host_positions, *positions, *host_tokens, *tokens_dev, *pos_dev, *top2_tok;
	float *top2_score;
	DsparkRingPool ring;
	int64_t seq_last_pos[GC4M_SEQ_MAX];
	uint64_t frames, rows;
} Gc4mState;

static SparkStatus Gc4mLinear(const Gc4mWeight *w, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t in_d, uint32_t out_d, uint32_t mps, SparkGpuStream sm)
{
	const bool fp8 = w->scale != 0;
	const LmScaleTensor sc = fp8 ? LmScaleTensorBuild(w->scale, LM_SCALE_ENCODING_F32, 1u, out_d, in_d, 1u, GC4M_FP8_BLOCK) : LmScaleTensorNone();
	if ( LmDenseRowsC(fp8 ? LM_FMT_FP8 : LM_FMT_BF16, w->weight, sc, src, dst, 0, rows, in_d, out_d, 0u, mps, sm) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus Gc4mNormRun(const Gc4mNorm *n, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t dim, uint32_t stride, uint32_t col, float eps, float scale, SparkGpuStream sm)
{
	if ( GigaChat4Skl2_gc4_gated_norm_256(rows, 1u, 1u, 0u, 1u, sm, src, n->w, n->gu, n->gd, dst, rows, dim, stride, col, eps, scale) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus Gc4mNormResAdd(const Gc4mNorm *n, const uint16_t *src, uint16_t *res, uint32_t rows, uint32_t dim, float eps, SparkGpuStream sm)
{
	if ( GigaChat4Skl2_gc4_gated_norm_res_add_256(rows, 1u, 1u, 0u, 1u, sm, src, res, n->w, n->gu, n->gd, res, rows, dim, dim, 0u, eps, SPARK_GIGACHAT4_MODEL_NORM_GATE_WEIGHT) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus Gc4mClose(void *o)
{
	Gc4mState *st = (Gc4mState *)o;
	if ( st == 0 ) return SPARK_STATUS_OK;
	DsparkRingPoolDestroy(&st->ring);
	void *const dev[] = {
		st->taps, st->rings, st->seq_last_h, st->eh_in, st->h_cur, st->normed, st->q_a_buf, st->q_c_buf, st->q_buf,
		st->q_abs, st->kv_raw, st->attn_lat, st->attn_v, st->o_gate_buf, st->proj, st->gate_up, st->inter,
		st->logits, st->positions, st->tokens_dev, st->pos_dev, st->top2_tok, st->top2_score
	};
	void *const host[] = { st->host_taps, st->host_positions, st->host_tokens };
	DsparkFreeDeviceBuffers(dev, (uint32_t)(sizeof(dev) / sizeof(dev[0])));
	DsparkFreeHostBuffers(host, (uint32_t)(sizeof(host) / sizeof(host[0])));
	if ( st->stream != 0 ) (void)SparkGpuStreamDestroy(st->stream);
	if ( st->pack != 0 ) (void)SparkWeightdLazyPackDestroy(st->pack);
	free(st);
	return SPARK_STATUS_OK;
}

static SparkStatus Gc4mLoadNorm(Gc4mState *st, const SparkJsonDocument *doc, uint64_t base, const char *pfx, uint32_t dim, Gc4mNorm *n)
{
	char nm[128];
	SparkStatus s;
	snprintf(nm, sizeof(nm), "%s.weight", pfx);
	s = DsparkTensorBf16(st->pack, doc, base, "gigachat4 mtp", nm, dim, &n->w);
	if ( s == SPARK_STATUS_OK ) { snprintf(nm, sizeof(nm), "%s.gate_up", pfx); s = DsparkTensorBf16(st->pack, doc, base, "gigachat4 mtp", nm, (uint64_t)GC4M_NORM_RANK * dim, &n->gu); }
	if ( s == SPARK_STATUS_OK ) { snprintf(nm, sizeof(nm), "%s.gate_down", pfx); s = DsparkTensorBf16(st->pack, doc, base, "gigachat4 mtp", nm, (uint64_t)dim * GC4M_NORM_RANK, &n->gd); }
	return s;
}

static SparkStatus Gc4mLoadLin(Gc4mState *st, const SparkJsonDocument *doc, uint64_t base, const char *name, uint32_t r, uint32_t c, Gc4mWeight *w)
{
	char sn[128];
	w->scale = 0;
	if ( st->is_fp8 == 0u )
		return DsparkTensorBytes(st->pack, doc, base, "gigachat4 mtp", name, (uint64_t)r * c * sizeof(uint16_t), &w->weight);
	SparkStatus s = DsparkTensorBytes(st->pack, doc, base, "gigachat4 mtp", name, (uint64_t)r * c, &w->weight);
	if ( s != SPARK_STATUS_OK ) return s;
	snprintf(sn, sizeof(sn), "%s.scale", name);
	return DsparkTensorBytes(st->pack, doc, base, "gigachat4 mtp", sn, (uint64_t)r * ((c + GC4M_FP8_BLOCK - 1u) / GC4M_FP8_BLOCK) * sizeof(float), &w->scale);
}

static SparkStatus Gc4mLoadWeights(Gc4mState *st, const char *path)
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
			{ ckpt, "vocab_size", GC4M_VOCAB }, { ckpt, "q_lora_rank", GC4M_Q_LORA },
			{ ckpt, "kv_lora_rank", GC4M_KV_LORA }, { ckpt, "qk_nope_head_dim", GC4M_QK_NOPE },
			{ ckpt, "qk_rope_head_dim", GC4M_QK_ROPE }, { ckpt, "v_head_dim", GC4M_V_DIM },
		};
		s = DsparkCheckU64Table(&doc, "gigachat4 mtp", exp, (uint32_t)(sizeof(exp) / sizeof(exp[0])));
		if ( s == SPARK_STATUS_OK ) s = DsparkGetU32Bound(&doc, ckpt, "hidden_size", 16384u, &st->hidden);
		if ( s == SPARK_STATUS_OK ) s = DsparkGetU32Bound(&doc, ckpt, "num_attention_heads", 128u, &st->heads);
		if ( s == SPARK_STATUS_OK ) s = DsparkGetU32Bound(&doc, ckpt, "intermediate_size", 32768u, &st->dense_inter);
		if ( s == SPARK_STATUS_OK ) s = DsparkGetU32Bound(&doc, ckpt, "is_fp8", 2u, &st->is_fp8);
		if ( s == SPARK_STATUS_OK ) s = DsparkGetFloatReq(&doc, ckpt, "rms_norm_eps", &st->epsilon, true);
		if ( s == SPARK_STATUS_OK && (st->hidden == 0u || (st->hidden & 7u) != 0u || st->heads == 0u || st->dense_inter == 0u || (st->dense_inter & 7u) != 0u) )
			s = SPARK_STATUS_SCHEMA_ERROR;
		st->softcap = DsparkGetFloatOpt(&doc, ckpt, "final_logit_softcapping", SPARK_GIGACHAT4_MODEL_LOGIT_SOFTCAP);
		st->alpha_q = (float)sqrt((double)st->hidden / (double)GC4M_Q_LORA);
		st->alpha_kv = (float)sqrt((double)st->hidden / (double)GC4M_KV_LORA);
	}
	if ( s == SPARK_STATUS_OK )
	{
		const void *inv = 0;
		s = DsparkTensorBytes(st->pack, &doc, base, "gigachat4 mtp", "yarn_inv_freq", (uint64_t)(GC4M_QK_ROPE / 2u) * sizeof(float), &inv);
		st->inv_freq = (const float *)inv;
	}
	if ( s == SPARK_STATUS_OK )
	{
		const uint64_t H = st->hidden;
		const DsparkBf16Spec tbl[] = {
			{ "mtp.embed", (uint64_t)GC4M_VOCAB * H, &st->embed },
			{ "mtp.head", (uint64_t)GC4M_VOCAB * H, &st->head },
			{ "mtp.eh_proj", H * (2u * H), &st->eh_proj },
			{ "mtp.attn_uk", (uint64_t)st->heads * GC4M_KV_LORA * GC4M_QK_NOPE, &st->uk },
			{ "mtp.attn_uv", (uint64_t)st->heads * GC4M_V_DIM * GC4M_KV_LORA, &st->uv },
			{ "mtp.attn_gate", (uint64_t)st->heads * GC4M_V_DIM * H, &st->o_gate },
			{ "mtp.ffn_gate_up", (uint64_t)2u * st->dense_inter * H, &st->ffn_gu },
			{ "mtp.ffn_down", H * st->dense_inter, &st->ffn_down },
		};
		s = DsparkLoadBf16Table(st->pack, &doc, base, "gigachat4 mtp", tbl, (uint32_t)(sizeof(tbl) / sizeof(tbl[0])));
	}
	if ( s == SPARK_STATUS_OK ) s = Gc4mLoadNorm(st, &doc, base, "mtp.enorm", st->hidden, &st->enorm);
	if ( s == SPARK_STATUS_OK ) s = Gc4mLoadNorm(st, &doc, base, "mtp.hnorm", st->hidden, &st->hnorm);
	if ( s == SPARK_STATUS_OK ) s = Gc4mLoadNorm(st, &doc, base, "mtp.input_norm", st->hidden, &st->in_norm);
	if ( s == SPARK_STATUS_OK ) s = Gc4mLoadNorm(st, &doc, base, "mtp.post_attn_norm", st->hidden, &st->post_attn_norm);
	if ( s == SPARK_STATUS_OK ) s = Gc4mLoadNorm(st, &doc, base, "mtp.pre_mlp_norm", st->hidden, &st->pre_mlp_norm);
	if ( s == SPARK_STATUS_OK ) s = Gc4mLoadNorm(st, &doc, base, "mtp.post_mlp_norm", st->hidden, &st->post_mlp_norm);
	if ( s == SPARK_STATUS_OK ) s = Gc4mLoadNorm(st, &doc, base, "mtp.attn_q_a_norm", GC4M_Q_LORA, &st->q_a_norm);
	if ( s == SPARK_STATUS_OK ) s = Gc4mLoadNorm(st, &doc, base, "mtp.attn_kv_a_norm", GC4M_KV_LORA, &st->kv_a_norm);
	if ( s == SPARK_STATUS_OK ) s = Gc4mLoadNorm(st, &doc, base, "mtp.head_norm", st->hidden, &st->head_norm);
	if ( s == SPARK_STATUS_OK ) s = Gc4mLoadLin(st, &doc, base, "mtp.attn_q_a", GC4M_Q_LORA, st->hidden, &st->q_a);
	if ( s == SPARK_STATUS_OK ) s = Gc4mLoadLin(st, &doc, base, "mtp.attn_q_b", st->heads * GC4M_QK_DIM, GC4M_Q_LORA, &st->q_b);
	if ( s == SPARK_STATUS_OK ) s = Gc4mLoadLin(st, &doc, base, "mtp.attn_kv_a", GC4M_SLOT, st->hidden, &st->kv_a);
	if ( s == SPARK_STATUS_OK ) s = Gc4mLoadLin(st, &doc, base, "mtp.attn_out", st->hidden, st->heads * GC4M_V_DIM, &st->o_proj);
	SparkJsonDocumentDestroy(&doc);
	return s;
}

static SparkStatus Gc4mInit(void *o, const SparkDrafterModuleLane *lane)
{
	Gc4mState *st = (Gc4mState *)o;
	int mps = 0;
	SparkStatus s = Gc4mLoadWeights(st, lane->pack_path);
	if ( s != SPARK_STATUS_OK ) return s;
	const uint64_t H = st->hidden;
	if ( !DsparkRingPoolInit(&st->ring, GC4M_WINDOW, GC4M_SEQ_MAX, lane->context_bytes, GC4M_RING_ELEMS, &st->rings) ||
		SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS ||
		!DSPARK_HOST(st->host_taps, (size_t)GC4M_INGEST_ROWS * H) ||
		!DSPARK_HOST(st->host_positions, GC4M_INGEST_ROWS) ||
		!DSPARK_HOST(st->host_tokens, GC4M_INGEST_ROWS) ||
		!DSPARK_DEVICE(st->taps, (uint64_t)GC4M_INGEST_ROWS * H) ||
		!DSPARK_DEVICE(st->seq_last_h, (uint64_t)st->ring.capacity * H) ||
		!DSPARK_DEVICE(st->eh_in, (uint64_t)GC4M_INGEST_ROWS * 2u * H) ||
		!DSPARK_DEVICE(st->h_cur, (uint64_t)GC4M_INGEST_ROWS * H) ||
		!DSPARK_DEVICE(st->normed, (uint64_t)GC4M_INGEST_ROWS * H) ||
		!DSPARK_DEVICE(st->q_a_buf, GC4M_Q_LORA) ||
		!DSPARK_DEVICE(st->q_c_buf, GC4M_Q_LORA) ||
		!DSPARK_DEVICE(st->q_buf, (uint64_t)st->heads * GC4M_QK_DIM) ||
		!DSPARK_DEVICE(st->q_abs, (uint64_t)st->heads * GC4M_SLOT) ||
		!DSPARK_DEVICE(st->kv_raw, (uint64_t)GC4M_INGEST_ROWS * GC4M_SLOT) ||
		!DSPARK_DEVICE(st->attn_lat, (uint64_t)st->heads * GC4M_KV_LORA) ||
		!DSPARK_DEVICE(st->attn_v, (uint64_t)st->heads * GC4M_V_DIM) ||
		!DSPARK_DEVICE(st->o_gate_buf, (uint64_t)st->heads * GC4M_V_DIM) ||
		!DSPARK_DEVICE(st->proj, H) ||
		!DSPARK_DEVICE(st->gate_up, (uint64_t)2u * st->dense_inter) ||
		!DSPARK_DEVICE(st->inter, st->dense_inter) ||
		!DSPARK_DEVICE(st->logits, GC4M_VOCAB) ||
		!DSPARK_DEVICE(st->positions, GC4M_INGEST_ROWS) ||
		!DSPARK_DEVICE(st->tokens_dev, GC4M_INGEST_ROWS) ||
		!DSPARK_DEVICE(st->pos_dev, 1u) ||
		!DSPARK_DEVICE(st->top2_tok, 2u) ||
		!DSPARK_DEVICE(st->top2_score, 2u) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	st->multiprocessors = mps > 0 ? (uint32_t)mps : 48u;
	for ( uint32_t i = 0u; i < GC4M_SEQ_MAX; ++i ) st->seq_last_pos[i] = -1;
	return SPARK_STATUS_OK;
}

static uint32_t Gc4mCap(const void *o) { return ((const Gc4mState *)o)->ring.capacity; }

static SparkStatus Gc4mOpen(const SparkDrafterModuleLane *lane, void **out, SparkDrafterModuleBind *bind)
{
	Gc4mState *st = (Gc4mState *)calloc(1u, sizeof(*st));
	return DsparkDrafterOpen(lane, GC4M_RING_BYTES, "lane %s context cap is below one GigaChat4 MTP ring window",
		"lane %s: the pack %s is not a GigaChat4 MTP pack this module reads", true,
		out, bind, st, st != 0 ? &st->pack : 0, st != 0 ? &st->stream : 0, Gc4mClose, Gc4mInit, Gc4mCap);
}

static SparkStatus Gc4mCopySlots(DsparkRingSequence *dst, const DsparkRingSequence *src, uint32_t slot, uint32_t n, void *ctx)
{
	Gc4mState *st = (Gc4mState *)ctx;
	const uint32_t dst_idx = (uint32_t)(dst - st->ring.sequences), src_idx = (uint32_t)(src - st->ring.sequences);
	const int64_t sp = st->seq_last_pos[src_idx];
	const uint64_t off = (uint64_t)slot * GC4M_SLOT, bytes = (uint64_t)n * GC4M_SLOT * sizeof(uint16_t);
	if ( SparkGpuMemcpyAsync(dst->cache + off, src->cache + off, (size_t)bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( sp >= 0 && src->positions[(uint64_t)sp % GC4M_WINDOW] == sp )
	{
		const uint32_t sl = (uint32_t)((uint64_t)sp % GC4M_WINDOW);
		if ( sl >= slot && sl < slot + n && sp > st->seq_last_pos[dst_idx] )
		{
			if ( SparkGpuMemcpyAsync(st->seq_last_h + (uint64_t)dst_idx * st->hidden, st->seq_last_h + (uint64_t)src_idx * st->hidden,
					(size_t)st->hidden * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			st->seq_last_pos[dst_idx] = sp;
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus Gc4mIngest(void *o, const SparkTapStreamReaderFrame *fr)
{
	Gc4mState *st = (Gc4mState *)o;
	const uint32_t H = st->hidden;
	SparkStatus s = DsparkCheckTapFrame(fr, 1u, H);
	if ( s != SPARK_STATUS_OK ) return s;
	const uint32_t rows = fr->header.row_count;
	if ( rows == 0u ) return SPARK_STATUS_OK;
	const uint64_t first = fr->header.first_position;
	if ( first > UINT32_MAX - rows ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t skip = rows > GC4M_WINDOW ? rows - GC4M_WINDOW : 0u;
	DsparkRingSequence *seq = DsparkRingLive(&st->ring, fr->header.sequence_id);
	if ( seq != 0 && first != 0u && (seq->control_generation != fr->header.control_generation || seq->request_id != fr->header.request_id) )
		{ seq->retired = 1u; seq->last_used = ++st->ring.clock; seq = 0; }
	const uint32_t reset = (seq == 0 || first == 0u) ? 1u : 0u;
	if ( seq == 0 ) { seq = DsparkRingClaim(&st->ring); DsparkRingReset(GC4M_WINDOW, seq); seq->live = 1u; seq->id = fr->header.sequence_id; }
	else if ( first == 0u ) DsparkRingReset(GC4M_WINDOW, seq);
	seq->control_generation = fr->header.control_generation; seq->request_id = fr->header.request_id; seq->last_used = ++st->ring.clock;
	const uint32_t seq_idx = (uint32_t)(seq - st->ring.sequences);
	if ( reset != 0u )
	{
		st->seq_last_pos[seq_idx] = -1;
		if ( SparkGpuMemsetAsync(st->seq_last_h + (uint64_t)seq_idx * H, 0, (size_t)H * sizeof(uint16_t), st->stream) != SPARK_GPU_SUCCESS )
			return DsparkSettle(st->stream, SPARK_STATUS_IO_ERROR);
	}
	for ( uint32_t r = skip; r < rows; ++r ) seq->positions[(first + r) % GC4M_WINDOW] = -1;
	for ( uint32_t done = skip; done < rows && s == SPARK_STATUS_OK; done += GC4M_INGEST_ROWS )
	{
		const uint32_t part = rows - done < GC4M_INGEST_ROWS ? rows - done : GC4M_INGEST_ROWS;
		for ( uint32_t r = 0u; r < part; ++r ) st->host_tokens[r] = fr->tokens != 0 ? fr->tokens[done + r] : 0u;
		s = DsparkUploadTapChunk(fr, 1u, H, done, part, st->host_taps, st->host_positions, st->taps, st->positions, st->stream);
		if ( s == SPARK_STATUS_OK && SparkGpuMemcpyAsync(st->tokens_dev, st->host_tokens, (size_t)part * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS )
			s = SPARK_STATUS_IO_ERROR;
		if ( s == SPARK_STATUS_OK && DsparkLaunchEmbedBf16(st->embed, st->tokens_dev, st->tokens_dev, st->h_cur, part, H, st->stream) != SPARK_GPU_SUCCESS )
			s = SPARK_STATUS_INTERNAL_ERROR;
		if ( s == SPARK_STATUS_OK ) s = Gc4mNormRun(&st->enorm, st->h_cur, st->eh_in, part, H, 2u * H, 0u, st->epsilon, SPARK_GIGACHAT4_MODEL_NORM_GATE_WEIGHT, st->stream);
		if ( s == SPARK_STATUS_OK ) s = Gc4mNormRun(&st->hnorm, st->taps, st->eh_in, part, H, 2u * H, H, st->epsilon, SPARK_GIGACHAT4_MODEL_NORM_GATE_WEIGHT, st->stream);
		if ( s == SPARK_STATUS_OK ) s = DsparkGemm(st->eh_proj, st->eh_in, st->h_cur, part, 2u * H, H, st->multiprocessors, st->stream);
		if ( s == SPARK_STATUS_OK ) s = Gc4mNormRun(&st->in_norm, st->h_cur, st->normed, part, H, H, 0u, st->epsilon, SPARK_GIGACHAT4_MODEL_NORM_GATE_WEIGHT, st->stream);
		if ( s == SPARK_STATUS_OK ) s = Gc4mLinear(&st->kv_a, st->normed, st->kv_raw, part, H, GC4M_SLOT, st->multiprocessors, st->stream);
		if ( s == SPARK_STATUS_OK && GigaChat4Skl2_gc4_mtp_kv_ring_store_256(part, 1u, 1u, 0u, 1u, st->stream,
				st->kv_raw, st->kv_a_norm.w, st->kv_a_norm.gu, st->kv_a_norm.gd, st->inv_freq,
				seq->cache, st->positions, part, GC4M_WINDOW, st->epsilon, SPARK_GIGACHAT4_MODEL_NORM_GATE_WEIGHT * st->alpha_kv) != SPARK_GPU_SUCCESS )
			s = SPARK_STATUS_INTERNAL_ERROR;
		if ( s == SPARK_STATUS_OK && done + part == rows &&
			SparkGpuMemcpyAsync(st->seq_last_h + (uint64_t)seq_idx * H, st->taps + (uint64_t)(part - 1u) * H, (size_t)H * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS )
			s = SPARK_STATUS_IO_ERROR;
	}
	if ( s == SPARK_STATUS_OK )
	{
		for ( uint32_t sl = 0u; sl < GC4M_WINDOW; sl++ ) if ( seq->positions[sl] >= (int64_t)first ) seq->positions[sl] = -1;
		for ( uint32_t r = skip; r < rows; r++ ) { const uint64_t pos = first + r; seq->positions[pos % GC4M_WINDOW] = (int64_t)pos; seq->tokens[pos % GC4M_WINDOW] = fr->tokens != 0 ? fr->tokens[r] : 0u; }
		st->seq_last_pos[seq_idx] = (int64_t)(first + rows - 1u);
	}
	st->frames++; st->rows += rows;
	return DsparkSettle(st->stream, s);
}

static SparkStatus Gc4mRunStep(Gc4mState *st, DsparkRingSequence *seq, const uint16_t *prev_h, uint32_t tok, uint32_t pos, uint32_t start_pos, uint32_t *out_t0, float *out_s0, uint32_t *out_t1, float *out_s1)
{
	const uint32_t H = st->hidden, mps = st->multiprocessors;
	const uint32_t win_start = pos >= GC4M_WINDOW ? pos - (GC4M_WINDOW - 1u) : 0u, eff_start = start_pos > win_start ? start_pos : win_start;
	const uint32_t ctx_len = pos >= eff_start ? (pos - eff_start + 1u) : 1u;
	SparkGpuStream sm = st->stream;
	uint32_t htok[2];
	float hsc[2];
	SparkStatus s;
	st->host_tokens[0] = tok; st->host_positions[0] = pos;
	if ( SparkGpuMemcpyAsync(st->tokens_dev, st->host_tokens, sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, sm) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpyAsync(st->pos_dev, st->host_positions, sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, sm) != SPARK_GPU_SUCCESS ||
		DsparkLaunchEmbedBf16(st->embed, st->tokens_dev, st->tokens_dev, st->normed, 1u, H, sm) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (s = Gc4mNormRun(&st->enorm, st->normed, st->eh_in, 1u, H, 2u * H, 0u, st->epsilon, SPARK_GIGACHAT4_MODEL_NORM_GATE_WEIGHT, sm)) != SPARK_STATUS_OK ||
		(s = Gc4mNormRun(&st->hnorm, prev_h, st->eh_in, 1u, H, 2u * H, H, st->epsilon, SPARK_GIGACHAT4_MODEL_NORM_GATE_WEIGHT, sm)) != SPARK_STATUS_OK ||
		(s = DsparkGemm(st->eh_proj, st->eh_in, st->h_cur, 1u, 2u * H, H, mps, sm)) != SPARK_STATUS_OK ||
		(s = Gc4mNormRun(&st->in_norm, st->h_cur, st->normed, 1u, H, H, 0u, st->epsilon, SPARK_GIGACHAT4_MODEL_NORM_GATE_WEIGHT, sm)) != SPARK_STATUS_OK ||
		(s = Gc4mLinear(&st->q_a, st->normed, st->q_a_buf, 1u, H, GC4M_Q_LORA, mps, sm)) != SPARK_STATUS_OK ||
		(s = Gc4mNormRun(&st->q_a_norm, st->q_a_buf, st->q_c_buf, 1u, GC4M_Q_LORA, GC4M_Q_LORA, 0u, st->epsilon, SPARK_GIGACHAT4_MODEL_NORM_GATE_WEIGHT * st->alpha_q, sm)) != SPARK_STATUS_OK ||
		(s = Gc4mLinear(&st->q_b, st->q_c_buf, st->q_buf, 1u, GC4M_Q_LORA, st->heads * GC4M_QK_DIM, mps, sm)) != SPARK_STATUS_OK ||
		(s = Gc4mLinear(&st->kv_a, st->normed, st->kv_raw, 1u, H, GC4M_SLOT, mps, sm)) != SPARK_STATUS_OK ||
		(s = DsparkGemm(st->o_gate, st->normed, st->o_gate_buf, 1u, H, st->heads * GC4M_V_DIM, mps, sm)) != SPARK_STATUS_OK )
		return s;
	if ( GigaChat4Skl2_gc4_mtp_kv_ring_store_256(1u, 1u, 1u, 0u, 1u, sm, st->kv_raw, st->kv_a_norm.w, st->kv_a_norm.gu, st->kv_a_norm.gd,
			st->inv_freq, seq->cache, st->pos_dev, 1u, GC4M_WINDOW, st->epsilon, SPARK_GIGACHAT4_MODEL_NORM_GATE_WEIGHT * st->alpha_kv) != SPARK_GPU_SUCCESS ||
		GigaChat4Skl2_glm52_kv_b_key_rope_b1_32(GC4M_KV_LORA / 16u, st->heads, 1u, 0u, 1u, sm, st->q_buf, st->uk, st->pos_dev, st->inv_freq, st->q_abs, GC4M_QK_NOPE, GC4M_KV_LORA, GC4M_QK_DIM, 1u, 0u, 0.0f) != SPARK_GPU_SUCCESS ||
		GigaChat4Skl2_gc4_mtp_ring_mla_attend_128(st->heads, 1u, 1u, 0u, 1u, sm, st->q_abs, seq->cache, st->attn_lat, st->heads, eff_start, ctx_len, GC4M_WINDOW, SPARK_GIGACHAT4_MODEL_MLA_QK_SCALE) != SPARK_GPU_SUCCESS ||
		GigaChat4Skl2_glm52_kv_b_value_b1_gate_32(GC4M_V_DIM / 16u, st->heads, 1u, 0u, 1u, sm, st->attn_lat, st->uv, 0, st->attn_v, GC4M_KV_LORA, GC4M_V_DIM, GC4M_V_DIM, 0u, 0u) != SPARK_GPU_SUCCESS ||
		GigaChat4Skl2_ling_output_gate_256(1u, 1u, 1u, 0u, 1u, sm, st->attn_v, st->o_gate_buf, st->heads * GC4M_V_DIM) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (s = Gc4mLinear(&st->o_proj, st->attn_v, st->proj, 1u, st->heads * GC4M_V_DIM, H, mps, sm)) != SPARK_STATUS_OK ||
		(s = Gc4mNormResAdd(&st->post_attn_norm, st->proj, st->h_cur, 1u, H, st->epsilon, sm)) != SPARK_STATUS_OK ||
		(s = Gc4mNormRun(&st->pre_mlp_norm, st->h_cur, st->normed, 1u, H, H, 0u, st->epsilon, SPARK_GIGACHAT4_MODEL_NORM_GATE_WEIGHT, sm)) != SPARK_STATUS_OK ||
		(s = DsparkGemm(st->ffn_gu, st->normed, st->gate_up, 1u, H, 2u * st->dense_inter, mps, sm)) != SPARK_STATUS_OK )
		return s;
	if ( GigaChat4Skl2_ling_silu_mul_limit_256(1u, 1u, 1u, 0u, 1u, sm, st->gate_up, st->inter, st->dense_inter, 4u, SPARK_GIGACHAT4_MODEL_SWIGLU_LIMIT) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( (s = DsparkGemm(st->ffn_down, st->inter, st->proj, 1u, st->dense_inter, H, mps, sm)) != SPARK_STATUS_OK ||
		(s = Gc4mNormResAdd(&st->post_mlp_norm, st->proj, st->h_cur, 1u, H, st->epsilon, sm)) != SPARK_STATUS_OK ||
		(s = Gc4mNormRun(&st->head_norm, st->h_cur, st->normed, 1u, H, H, 0u, st->epsilon, SPARK_GIGACHAT4_MODEL_NORM_GATE_WEIGHT, sm)) != SPARK_STATUS_OK ||
		(s = DsparkGemm(st->head, st->normed, st->logits, 1u, H, GC4M_VOCAB, mps, sm)) != SPARK_STATUS_OK )
		return s;
	if ( GigaChat4Skl2_gc4_mtp_softcap_top2_256(1u, 1u, 1u, 0u, 1u, sm, st->logits, st->top2_tok, st->top2_score, GC4M_VOCAB, st->softcap) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpyAsync(htok, st->top2_tok, sizeof(htok), SPARK_GPU_COPY_DEVICE_TO_HOST, sm) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpyAsync(hsc, st->top2_score, sizeof(hsc), SPARK_GPU_COPY_DEVICE_TO_HOST, sm) != SPARK_GPU_SUCCESS ||
		SparkGpuStreamSynchronize(sm) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	*out_t0 = htok[0]; *out_s0 = hsc[0]; *out_t1 = htok[1]; *out_s1 = hsc[1];
	return SPARK_STATUS_OK;
}

static SparkStatus Gc4mPropose(void *o, const SparkDraftServerRequest *req, SparkDraftBridgeNode *nodes, uint32_t cap, uint32_t *count)
{
	Gc4mState *st = (Gc4mState *)o;
	DsparkRingSequence *seq = 0;
	SparkDraftProposePlan plan;
	Gc4mPicks picks;
	const uint64_t first = req->position >= GC4M_WINDOW ? req->position - (GC4M_WINDOW - 1u) : 0u;
	SparkStatus s = SparkDraftStageProposeRingBegin(&st->ring, req, first, GC4M_MAX_STEPS, cap, st->stream, Gc4mCopySlots, st, &seq, &plan, count);
	if ( s != SPARK_STATUS_OK ) return s;
	const uint32_t seq_idx = (uint32_t)(seq - st->ring.sequences);
	const uint32_t steps = plan.drafts < GC4M_MAX_STEPS ? plan.drafts : GC4M_MAX_STEPS;
	if ( req->position > UINT32_MAX - steps ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( req->position != 0u && st->seq_last_pos[seq_idx] < 0 ) return DsparkSettle(st->stream, SPARK_DRAFTER_MODULE_PROPOSE_AWAIT_TAPS);
	const uint32_t start_pos = (uint32_t)plan.checked;
	uint32_t tok = req->anchor_token_id;
	const uint16_t *prev_h = st->seq_last_h + (uint64_t)seq_idx * st->hidden;
	memset(&picks, 0, sizeof(picks));
	for ( uint32_t k = 0u; k < steps; ++k )
	{
		seq->positions[(req->position + k) % GC4M_WINDOW] = -1;
		s = Gc4mRunStep(st, seq, prev_h, tok, (uint32_t)(req->position + k), start_pos,
			&picks.tokens[k], &picks.scores[k], &picks.alt_tokens[k], &picks.alt_scores[k]);
		if ( s != SPARK_STATUS_OK ) return DsparkSettle(st->stream, s);
		tok = picks.tokens[k];
		prev_h = st->h_cur;
	}
	*count = DsparkPackMarkovTree(req->anchor_token_id, plan.source, picks.tokens, picks.scores, picks.alt_tokens, picks.alt_scores,
		0, 0, 0, 0, 0u, 0u, plan.tree, steps, plan.requested, plan.limit, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

SPARK_DRAFT_STAGE_EXPORT(gc4m, "gigachat4-mtp", Gc4mOpen, Gc4mIngest, Gc4mPropose, Gc4mClose)
