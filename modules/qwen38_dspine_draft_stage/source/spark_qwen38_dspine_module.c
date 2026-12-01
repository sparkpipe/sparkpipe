#include "inference/runner/draft_stage.h"

#define Q38_HIDDEN 5120u
#define Q38_TAPS 5u
#define Q38_TAP_WIDTH (Q38_TAPS * Q38_HIDDEN)
#define Q38_LAYERS 5u
#define Q38_HEADS 32u
#define Q38_KV_HEADS 8u
#define Q38_HEAD_DIM 128u
#define Q38_HALF (Q38_HEAD_DIM / 2u)
#define Q38_GROUP (Q38_HEADS / Q38_KV_HEADS)
#define Q38_Q_WIDTH (Q38_HEADS * Q38_HEAD_DIM)
#define Q38_KV_WIDTH (Q38_KV_HEADS * Q38_HEAD_DIM)
#define Q38_MLP 17408u
#define Q38_BLOCK 16u
#define Q38_DRAFTS (Q38_BLOCK - 1u)
#define Q38_SLIDING 8192u
#define Q38_WINDOW (Q38_SLIDING - Q38_BLOCK)
#define Q38_COLUMNS (Q38_WINDOW + Q38_BLOCK)
#define Q38_VOCAB 248320u
#define Q38_CODE 1024u
#define Q38_RANK 512u
#define Q38_PACKED (3u * Q38_RANK)
#define Q38_LANES 16u
#define Q38_BRANCH_LEN 4u
#define Q38_POOL 64u
#define Q38_EARLY (Q38_LAYERS - 1u)
#define Q38_INGEST_ROWS 256u
#define Q38_SPLIT_KEYS 256u
#define Q38_SPLITS ((Q38_WINDOW + Q38_SPLIT_KEYS - 1u) / Q38_SPLIT_KEYS)
#define Q38_QUERIES (Q38_GROUP * Q38_BLOCK)
#define Q38_STREAM_OUTPUTS 4096u
#define Q38_ATTENTION_THREADS (Q38_GROUP * DSPARK_WARP)
#define Q38_SEQUENCES_MAX 256u
#define Q38_LAYER_KV ((uint64_t)Q38_KV_HEADS * Q38_COLUMNS * Q38_HEAD_DIM)
#define Q38_SEQUENCE_ELEMENTS (2u * Q38_LAYERS * Q38_LAYER_KV)
#define Q38_SEQUENCE_BYTES (Q38_SEQUENCE_ELEMENTS * sizeof(uint16_t))

typedef struct Q38Layer { const uint16_t *input_norm, *post_norm, *q, *k, *v, *o, *q_norm, *k_norm, *gate, *up, *down, *read, *write; } Q38Layer;
DSPARK_GRID_DRAFT_STRUCT(Q38Draft, Q38_BLOCK, Q38_WINDOW);
DSPARK_GRID_PICKS_STRUCT(Q38Picks, Q38_DRAFTS, Q38_BRANCH_LEN);

typedef struct Q38Forward
{
	Q38Draft *host_draft, *draft; Q38Picks *host_picks, *picks;
	float *hidden_f32, *partials, *rms, *confidence, *alt_confidence, *refined_table;
	uint16_t *hidden, *x, *q, *q_roped, *k, *v, *attended, *projected, *residual, *gate, *up, *act, *mlp, *raw, *bridge_normed, *codes_projected, *codes, *packed, *message, *delta, *normed, *y, *base;
	SparkDrafterTopkBf16Workspace topk_ws;
	uint32_t *pooled, *candidates, *table, *alt_table;
} Q38Forward;

typedef struct Q38State
{
	SparkWeightdLazyPack *pack; SparkGpuStream stream;
	uint32_t multiprocessors, mask_token;
	float epsilon, bridge_epsilon, softmax_scale, *rope_inverse;
	const uint16_t *fc, *hidden_norm, *norm, *embed, *head, *codebook, *gate_bias, *bridge_gate, *bridge_sender, *bridge_value;
	Q38Layer layers[Q38_LAYERS];
	uint16_t *packed_weight, *write_transposed, *tg, *tsv, *host_taps, *taps, *features_raw, *features, *keys_raw, *values_raw, *caches;
	uint32_t *host_positions, *positions;
	Q38Forward forward; SparkDrafterGraphCache graphs; DsparkRingPool ring;
	uint64_t frames, rows;
} Q38State;

static SparkStatus Q38Shape(Q38State *st, const SparkJsonDocument *doc)
{
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config"), ckpt = DsparkMember(doc, cfg, "checkpoint_config");
	const int32_t dflash = DsparkMember(doc, ckpt, "dflash_config"), br = DsparkMember(doc, dflash, "selected_prefix_code_bridge");
	const int32_t sec = DsparkMember(doc, ckpt, "code_bridge_second_pass"), rope = DsparkMember(doc, ckpt, "rope_parameters");
	const DsparkExpectedU64 exp[] = {
		{ckpt, "hidden_size", Q38_HIDDEN}, {ckpt, "num_hidden_layers", Q38_LAYERS}, {ckpt, "num_attention_heads", Q38_HEADS},
		{ckpt, "num_key_value_heads", Q38_KV_HEADS}, {ckpt, "head_dim", Q38_HEAD_DIM}, {ckpt, "intermediate_size", Q38_MLP},
		{ckpt, "block_size", Q38_BLOCK}, {ckpt, "sliding_window", Q38_SLIDING}, {ckpt, "vocab_size", Q38_VOCAB},
		{br, "code_size", Q38_CODE}, {br, "rank", Q38_RANK}, {sec, "head_topk", Q38_LANES}, {sec, "first_exact", Q38_LAYERS - 1u},
	};
	float theta = 0.0f;
	SparkStatus s = DsparkCheckU64Table(doc, "qwen38 dspine", exp, (uint32_t)(sizeof(exp) / sizeof(exp[0])));
	if ( s == SPARK_STATUS_OK ) s = DsparkGetU32Bound(doc, dflash, "mask_token_id", Q38_VOCAB, &st->mask_token);
	if ( s == SPARK_STATUS_OK ) s = DsparkGetFloatReq(doc, ckpt, "rms_norm_eps", &st->epsilon, false);
	if ( s == SPARK_STATUS_OK ) s = DsparkGetFloatReq(doc, br, "eps", &st->bridge_epsilon, false);
	if ( s == SPARK_STATUS_OK ) s = DsparkGetFloatReq(doc, rope, "rope_theta", &theta, false);
	if ( s != SPARK_STATUS_OK ) return s;
	st->softmax_scale = (float)(1.0 / sqrt((double)Q38_HEAD_DIM));
	if ( !DSPARK_DEVICE(st->rope_inverse, Q38_HALF) ) return SPARK_STATUS_CAPACITY_EXCEEDED;
	return DsparkUploadRopeTable(st->rope_inverse, Q38_HALF, Q38_HEAD_DIM, theta, st->stream);
}

static SparkStatus Q38Weights(Q38State *st, const char *path)
{
	SparkJsonDocument doc; uint64_t base = 0u; const uint16_t *early = 0, *last_read = 0, *writes = 0; SparkStatus s;
	memset(&doc, 0, sizeof(doc));
	s = DsparkLoadManifest(path, &doc, &base);
	if ( s == SPARK_STATUS_OK ) s = Q38Shape(st, &doc);
	if ( s == SPARK_STATUS_OK )
	{
		const DsparkBf16Spec plain[] = {
			{"fc.weight", (uint64_t)Q38_HIDDEN * Q38_TAP_WIDTH, &st->fc}, {"hidden_norm.weight", Q38_HIDDEN, &st->hidden_norm},
			{"norm.weight", Q38_HIDDEN, &st->norm}, {"target.embed", (uint64_t)Q38_VOCAB * Q38_HIDDEN, &st->embed},
			{"target.head", (uint64_t)Q38_VOCAB * Q38_HIDDEN, &st->head}, {"selected_prefix_bridge.codebook", (uint64_t)Q38_VOCAB * Q38_CODE, &st->codebook},
			{"selected_prefix_bridge.early_read_weights", (uint64_t)Q38_EARLY * Q38_CODE * Q38_HIDDEN, &early},
			{"selected_prefix_bridge.read_weight", (uint64_t)Q38_CODE * Q38_HIDDEN, &last_read},
			{"selected_prefix_bridge.feature_write_weights", (uint64_t)Q38_LAYERS * Q38_HIDDEN * Q38_RANK, &writes},
			{"selected_prefix_bridge.gate.weight", (uint64_t)Q38_RANK * Q38_CODE, &st->bridge_gate},
			{"selected_prefix_bridge.gate.bias", Q38_RANK, &st->gate_bias},
			{"selected_prefix_bridge.predecessor_gate.weight", (uint64_t)Q38_RANK * Q38_CODE, &st->bridge_sender},
			{"selected_prefix_bridge.prev.weight", (uint64_t)Q38_RANK * Q38_CODE, &st->bridge_value},
		};
		s = DsparkLoadBf16Table(st->pack, &doc, base, "qwen38 dspine", plain, (uint32_t)(sizeof(plain) / sizeof(plain[0])));
	}
	for ( uint32_t l = 0u; l < Q38_LAYERS && s == SPARK_STATUS_OK; l++ )
	{
		Q38Layer *w = &st->layers[l];
		const DsparkBf16Spec ts[] = {
			{"input_layernorm.weight", Q38_HIDDEN, &w->input_norm}, {"post_attention_layernorm.weight", Q38_HIDDEN, &w->post_norm},
			{"self_attn.q_proj.weight", (uint64_t)Q38_Q_WIDTH * Q38_HIDDEN, &w->q}, {"self_attn.k_proj.weight", (uint64_t)Q38_KV_WIDTH * Q38_HIDDEN, &w->k},
			{"self_attn.v_proj.weight", (uint64_t)Q38_KV_WIDTH * Q38_HIDDEN, &w->v}, {"self_attn.o_proj.weight", (uint64_t)Q38_HIDDEN * Q38_Q_WIDTH, &w->o},
			{"self_attn.q_norm.weight", Q38_HEAD_DIM, &w->q_norm}, {"self_attn.k_norm.weight", Q38_HEAD_DIM, &w->k_norm},
			{"mlp.gate_proj.weight", (uint64_t)Q38_MLP * Q38_HIDDEN, &w->gate}, {"mlp.up_proj.weight", (uint64_t)Q38_MLP * Q38_HIDDEN, &w->up},
			{"mlp.down_proj.weight", (uint64_t)Q38_HIDDEN * Q38_MLP, &w->down},
		};
		s = DsparkLoadPrefixedBf16Table(st->pack, &doc, base, "qwen38 dspine", "layers.%u.%s", l, ts, (uint32_t)(sizeof(ts) / sizeof(ts[0])));
		if ( s == SPARK_STATUS_OK ) { w->read = l < Q38_EARLY ? early + (uint64_t)l * Q38_CODE * Q38_HIDDEN : last_read; w->write = writes + (uint64_t)l * Q38_HIDDEN * Q38_RANK; }
	}
	SparkJsonDocumentDestroy(&doc);
	return s;
}

static SparkStatus Q38Gemm(Q38State *st, const uint16_t *w, const uint16_t *in, uint16_t *out, uint32_t r, uint32_t id, uint32_t od)
{
	return (r == Q38_BLOCK && od >= Q38_STREAM_OUTPUTS)
		? DsparkStreamGemmBf16(w, in, out, (float *)0, r, id, od, st->multiprocessors, st->stream)
		: DsparkGemm(w, in, out, r, id, od, st->multiprocessors, st->stream);
}

static SparkStatus Q38Tables(Q38State *st)
{
	const uint32_t chunk = 8192u; uint16_t *scaled = 0; SparkStatus s = SPARK_STATUS_OK;
	const size_t part_bytes = (size_t)Q38_RANK * Q38_CODE * sizeof(uint16_t);
	if ( !DSPARK_DEVICE(st->packed_weight, (uint64_t)Q38_PACKED * Q38_CODE) || !DSPARK_DEVICE(st->write_transposed, (uint64_t)Q38_RANK * Q38_HIDDEN) ||
		!DSPARK_DEVICE(st->tg, (uint64_t)Q38_VOCAB * Q38_RANK) || !DSPARK_DEVICE(st->tsv, (uint64_t)Q38_VOCAB * 2u * Q38_RANK) || !DSPARK_DEVICE(scaled, (uint64_t)chunk * Q38_HIDDEN) )
		{ (void)SparkGpuFree(scaled); return SPARK_STATUS_CAPACITY_EXCEEDED; }
	if ( SparkGpuMemcpyAsync(st->packed_weight, st->bridge_gate, part_bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpyAsync(st->packed_weight + (uint64_t)Q38_RANK * Q38_CODE, st->bridge_sender, part_bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpyAsync(st->packed_weight + 2u * (uint64_t)Q38_RANK * Q38_CODE, st->bridge_value, part_bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_IO_ERROR;
	if ( s == SPARK_STATUS_OK && DSPARK_DRAFTERS(DRAFTERSSKL2_draft_q38_transpose_256, 4u * st->multiprocessors, 1u, DSPARK_THREADS, 0u, st->stream, DA_P(st->layers[Q38_LAYERS - 1u].write), DA_P(0), DA_P(st->write_transposed), DA_U32(Q38_HIDDEN), DA_U32(Q38_RANK), DA_U64(0ull), DA_F32(0.0f)) != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t first = 0u; first < Q38_VOCAB && s == SPARK_STATUS_OK; first += chunk )
	{
		const uint32_t rows = Q38_VOCAB - first < chunk ? Q38_VOCAB - first : chunk;
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_q38_scaled_rows_256, 4u * st->multiprocessors, 1u, DSPARK_THREADS, 0u, st->stream, DA_P(st->head + (uint64_t)first * Q38_HIDDEN), DA_P(st->norm), DA_P(scaled), DA_U32(Q38_HIDDEN), DA_U32(0u), DA_U64((uint64_t)rows * Q38_HIDDEN), DA_F32(1.0f)) != SPARK_GPU_SUCCESS ) { s = SPARK_STATUS_INTERNAL_ERROR; break; }
		s = Q38Gemm(st, st->write_transposed, scaled, st->tg + (uint64_t)first * Q38_RANK, rows, Q38_HIDDEN, Q38_RANK);
		if ( s != SPARK_STATUS_OK ) break;
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_q38_scaled_rows_256, 4u * st->multiprocessors, 1u, DSPARK_THREADS, 0u, st->stream, DA_P(st->codebook + (uint64_t)first * Q38_CODE), DA_P(0), DA_P(scaled), DA_U32(Q38_CODE), DA_U32(0u), DA_U64((uint64_t)rows * Q38_CODE), DA_F32(sqrtf((float)Q38_CODE))) != SPARK_GPU_SUCCESS ) { s = SPARK_STATUS_INTERNAL_ERROR; break; }
		s = Q38Gemm(st, st->packed_weight + (uint64_t)Q38_RANK * Q38_CODE, scaled, st->tsv + (uint64_t)first * 2u * Q38_RANK, rows, Q38_CODE, 2u * Q38_RANK);
	}
	s = DsparkSettle(st->stream, s);
	(void)SparkGpuFree(scaled);
	return s;
}

static SparkStatus Q38Scratch(Q38State *st, uint64_t ctx_b)
{
	Q38Forward *f = &st->forward; int mps = 0;
	if ( !DsparkRingPoolInit(&st->ring, Q38_WINDOW, Q38_SEQUENCES_MAX, ctx_b, Q38_SEQUENCE_ELEMENTS, &st->caches) ||
		SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS ||
		!DSPARK_HOST(st->host_taps, (size_t)Q38_INGEST_ROWS * Q38_TAP_WIDTH) || !DSPARK_HOST(st->host_positions, Q38_INGEST_ROWS) || !DSPARK_HOST(f->host_draft, 1u) || !DSPARK_HOST(f->host_picks, 1u) ||
		!DSPARK_DEVICE(st->taps, (uint64_t)Q38_INGEST_ROWS * Q38_TAP_WIDTH) || !DSPARK_DEVICE(st->positions, Q38_INGEST_ROWS) || !DSPARK_DEVICE(st->features_raw, (uint64_t)Q38_INGEST_ROWS * Q38_HIDDEN) ||
		!DSPARK_DEVICE(st->features, (uint64_t)Q38_INGEST_ROWS * Q38_HIDDEN) || !DSPARK_DEVICE(st->keys_raw, (uint64_t)Q38_INGEST_ROWS * Q38_KV_WIDTH) || !DSPARK_DEVICE(st->values_raw, (uint64_t)Q38_INGEST_ROWS * Q38_KV_WIDTH) ||
		!DSPARK_DEVICE(f->draft, 1u) || !DSPARK_DEVICE(f->picks, 1u) || !DSPARK_DEVICE(f->hidden_f32, Q38_BLOCK * Q38_HIDDEN) || !DSPARK_DEVICE(f->hidden, Q38_BLOCK * Q38_HIDDEN) ||
		!DSPARK_DEVICE(f->x, Q38_BLOCK * Q38_HIDDEN) || !DSPARK_DEVICE(f->q, Q38_BLOCK * Q38_Q_WIDTH) || !DSPARK_DEVICE(f->q_roped, Q38_BLOCK * Q38_Q_WIDTH) || !DSPARK_DEVICE(f->k, Q38_BLOCK * Q38_KV_WIDTH) ||
		!DSPARK_DEVICE(f->v, Q38_BLOCK * Q38_KV_WIDTH) || !DSPARK_DEVICE(f->partials, (uint64_t)Q38_KV_HEADS * Q38_SPLITS * Q38_QUERIES * (Q38_HEAD_DIM + 2u)) || !DSPARK_DEVICE(f->attended, Q38_BLOCK * Q38_Q_WIDTH) ||
		!DSPARK_DEVICE(f->projected, Q38_BLOCK * Q38_HIDDEN) || !DSPARK_DEVICE(f->residual, Q38_BLOCK * Q38_HIDDEN) || !DSPARK_DEVICE(f->gate, Q38_BLOCK * Q38_MLP) || !DSPARK_DEVICE(f->up, Q38_BLOCK * Q38_MLP) ||
		!DSPARK_DEVICE(f->act, Q38_BLOCK * Q38_MLP) || !DSPARK_DEVICE(f->mlp, Q38_BLOCK * Q38_HIDDEN) || !DSPARK_DEVICE(f->raw, Q38_BLOCK * Q38_HIDDEN) || !DSPARK_DEVICE(f->rms, Q38_BLOCK) ||
		!DSPARK_DEVICE(f->bridge_normed, Q38_BLOCK * Q38_HIDDEN) || !DSPARK_DEVICE(f->codes_projected, Q38_BLOCK * Q38_CODE) || !DSPARK_DEVICE(f->codes, Q38_BLOCK * Q38_CODE) || !DSPARK_DEVICE(f->packed, Q38_BLOCK * Q38_PACKED) ||
		!DSPARK_DEVICE(f->message, Q38_BLOCK * Q38_RANK) || !DSPARK_DEVICE(f->delta, Q38_BLOCK * Q38_HIDDEN) || !DSPARK_DEVICE(f->normed, Q38_BLOCK * Q38_HIDDEN) || !DSPARK_DEVICE(f->y, Q38_BLOCK * Q38_HIDDEN) ||
		!DSPARK_DEVICE(f->base, (uint64_t)Q38_BLOCK * Q38_VOCAB) || SparkDrafterTopkBf16Alloc(&f->topk_ws, Q38_DRAFTS) != SPARK_STATUS_OK || !DSPARK_DEVICE(f->pooled, Q38_DRAFTS * Q38_POOL) ||
		!DSPARK_DEVICE(f->candidates, Q38_DRAFTS * Q38_LANES) || !DSPARK_DEVICE(f->table, Q38_DRAFTS * Q38_LANES) || !DSPARK_DEVICE(f->alt_table, Q38_DRAFTS * Q38_LANES) ||
		!DSPARK_DEVICE(f->confidence, Q38_DRAFTS * Q38_LANES) || !DSPARK_DEVICE(f->alt_confidence, Q38_DRAFTS * Q38_LANES) || !DSPARK_DEVICE(f->refined_table, Q38_DRAFTS * Q38_LANES * Q38_LANES) )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	st->multiprocessors = (uint32_t)mps;
	return SPARK_STATUS_OK;
}

static SparkStatus Q38IngestRows(DsparkRingSequence *seq, uint32_t rows, void *ctx)
{
	Q38State *st = (Q38State *)ctx;
	SparkStatus s = Q38Gemm(st, st->fc, st->taps, st->features_raw, rows, Q38_TAP_WIDTH, Q38_HIDDEN);
	if ( s == SPARK_STATUS_OK && DsparkLaunchRmsBf16(false, st->features_raw, st->hidden_norm, st->features, rows, Q38_HIDDEN, st->epsilon, st->stream) != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t l = 0u; l < Q38_LAYERS && s == SPARK_STATUS_OK; l++ )
	{
		s = Q38Gemm(st, st->layers[l].k, st->features, st->keys_raw, rows, Q38_HIDDEN, Q38_KV_WIDTH);
		if ( s == SPARK_STATUS_OK ) s = Q38Gemm(st, st->layers[l].v, st->features, st->values_raw, rows, Q38_HIDDEN, Q38_KV_WIDTH);
		if ( s != SPARK_STATUS_OK ) break;
		if ( DsparkLaunchHeadNormRopeRing(Q38_HEAD_DIM, Q38_HEAD_DIM, Q38_WINDOW, Q38_COLUMNS, DSPARK_NORM_BF16_OUT, st->keys_raw, st->layers[l].k_norm, st->rope_inverse, 1.0f, st->positions, rows, Q38_KV_HEADS, st->epsilon, (uint16_t *)0, seq->cache + (uint64_t)(2u * l) * Q38_LAYER_KV, (const uint64_t *)0, (const uint32_t *)0, 0ull, 1u, st->stream) != SPARK_GPU_SUCCESS ||
			DsparkLaunchStoreValuesRing(Q38_KV_WIDTH, Q38_HEAD_DIM, Q38_WINDOW, Q38_COLUMNS, st->values_raw, st->positions, (const uint64_t *)0, (const uint32_t *)0, 0ull, seq->cache + (uint64_t)(2u * l + 1u) * Q38_LAYER_KV, rows, st->stream) != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( s == SPARK_STATUS_OK && SparkGpuGetLastError() != SPARK_GPU_SUCCESS ) s = SPARK_STATUS_INTERNAL_ERROR;
	return DsparkSettle(st->stream, s);
}

static SparkStatus Q38Ingest(void *o, const SparkTapStreamReaderFrame *fr)
{ Q38State *st = (Q38State *)o; return DsparkRingIngestFrame(&st->ring, Q38_TAPS, Q38_HIDDEN, Q38_INGEST_ROWS, fr, st->host_taps, st->host_positions, st->taps, st->positions, st->stream, &st->frames, &st->rows, Q38IngestRows, st); }

DSPARK_GRID_PREPARE_RING(Q38Prepare, Q38State, Q38Draft, Q38_VOCAB, Q38_BLOCK, Q38_WINDOW, Q38_SLIDING, false, Q38_SPLIT_KEYS)

static SparkStatus Q38Bridge(Q38State *st, uint32_t l, uint16_t *out)
{
	Q38Forward *f = &st->forward; const SparkGpuStream sm = st->stream; SparkStatus s;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_q38_res_bridge_scale_256, Q38_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->residual), DA_P(f->mlp), DA_P(0), DA_P(f->rms), DA_P(f->raw), DA_P(f->bridge_normed), DA_U32(Q38_HIDDEN), DA_F32(st->bridge_epsilon)) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	if ( (s = Q38Gemm(st, st->layers[l].read, f->bridge_normed, f->codes_projected, Q38_BLOCK, Q38_HIDDEN, Q38_CODE)) != SPARK_STATUS_OK ) return s;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_q38_bridge_codes_256, Q38_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->codes_projected), DA_P(st->codebook), DA_P(0), DA_P(&f->draft->anchor), DA_P(f->codes), DA_P(0), DA_U32(Q38_CODE), DA_U32(0u), DA_F32(0.0f), DA_F32(st->bridge_epsilon)) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	if ( (s = Q38Gemm(st, st->packed_weight, f->codes, f->packed, Q38_BLOCK, Q38_CODE, Q38_PACKED)) != SPARK_STATUS_OK ) return s;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_q38_bridge_msg_256, Q38_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->packed), DA_P(st->gate_bias), DA_P(0), DA_P(f->message), DA_U32(Q38_RANK), DA_U32(0u), DA_F32(0.0f)) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	if ( (s = Q38Gemm(st, st->layers[l].write, f->message, f->delta, Q38_BLOCK, Q38_RANK, Q38_HIDDEN)) != SPARK_STATUS_OK ) return s;
	return DSPARK_DRAFTERS(DRAFTERSSKL2_draft_q38_bridge_out_256, Q38_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->raw), DA_P(f->rms), DA_P(f->delta), DA_P(out), DA_U32(Q38_HIDDEN), DA_U32(0u), DA_F32(0.0f)) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus Q38RunForward(Q38State *st, uint32_t layers, uint32_t splits)
{
	Q38Forward *f = &st->forward; const SparkGpuStream sm = st->stream;
	const uint64_t *cp = (const uint64_t *)(const void *)&f->draft->cache;
	SparkStatus s = SPARK_STATUS_OK;
	if ( DsparkLaunchEmbedF32(st->embed, &f->draft->anchor, &f->draft->mask, f->hidden_f32, Q38_BLOCK, Q38_HIDDEN, sm) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t l = 0u; l < layers && s == SPARK_STATUS_OK; l++ )
	{
		const Q38Layer *w = &st->layers[l]; const uint64_t ko = (uint64_t)(2u * l) * Q38_LAYER_KV, vo = ko + Q38_LAYER_KV;
		if ( (l == 0u ? DsparkLaunchRmsF32(f->hidden_f32, (const uint16_t *)0, w->input_norm, f->x, Q38_BLOCK, Q38_HIDDEN, st->epsilon, sm)
				: DsparkLaunchRmsBf16(true, f->hidden, w->input_norm, f->x, Q38_BLOCK, Q38_HIDDEN, st->epsilon, sm)) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
		s = Q38Gemm(st, w->q, f->x, f->q, Q38_BLOCK, Q38_HIDDEN, Q38_Q_WIDTH);
		if ( s == SPARK_STATUS_OK ) s = Q38Gemm(st, w->k, f->x, f->k, Q38_BLOCK, Q38_HIDDEN, Q38_KV_WIDTH);
		if ( s == SPARK_STATUS_OK ) s = Q38Gemm(st, w->v, f->x, f->v, Q38_BLOCK, Q38_HIDDEN, Q38_KV_WIDTH);
		if ( s != SPARK_STATUS_OK ) break;
		if ( DsparkLaunchHeadNormRopeRing(Q38_HEAD_DIM, Q38_HEAD_DIM, Q38_WINDOW, Q38_COLUMNS, DSPARK_NORM_BF16_OUT, f->q, w->q_norm, st->rope_inverse, 1.0f, f->draft->positions, Q38_BLOCK, Q38_HEADS, st->epsilon, f->q_roped, (uint16_t *)0, cp, &f->draft->block_at, 0ull, 0u, sm) != SPARK_GPU_SUCCESS ||
			DsparkLaunchHeadNormRopeRing(Q38_HEAD_DIM, Q38_HEAD_DIM, Q38_WINDOW, Q38_COLUMNS, DSPARK_NORM_BF16_OUT, f->k, w->k_norm, st->rope_inverse, 1.0f, f->draft->positions, Q38_BLOCK, Q38_KV_HEADS, st->epsilon, (uint16_t *)0, (uint16_t *)0, cp, &f->draft->block_at, ko, 0u, sm) != SPARK_GPU_SUCCESS ||
			DsparkLaunchStoreValuesRing(Q38_KV_WIDTH, Q38_HEAD_DIM, Q38_WINDOW, Q38_COLUMNS, f->v, (const uint32_t *)0, cp, &f->draft->block_at, vo, (uint16_t *)0, Q38_BLOCK, sm) != SPARK_GPU_SUCCESS ||
			(splits != 0u && DSPARK_DRAFTERS(DRAFTERSSKL2_draft_q38_attn_split_128, Q38_KV_HEADS, splits, Q38_ATTENTION_THREADS, 0u, sm, DA_P(f->q_roped), DA_P(cp), DA_P(&f->draft->start), DA_P(&f->draft->block_at), DA_P(&f->draft->masked), DA_P(f->draft->valid), DA_P(f->partials), DA_U64(ko), DA_U64(vo), DA_F32(st->softmax_scale)) != SPARK_GPU_SUCCESS) ||
			DsparkLaunchAttentionMerge(Q38_HEADS, Q38_KV_HEADS, Q38_BLOCK, Q38_COLUMNS, Q38_HEAD_DIM, Q38_SPLITS, true, false, true, f->q_roped, (const uint16_t *)0, (const uint16_t *)0, ko, vo, cp, &f->draft->block_at, &f->draft->splits, st->softmax_scale, f->partials, f->attended, sm) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
		if ( (s = Q38Gemm(st, w->o, f->attended, f->projected, Q38_BLOCK, Q38_Q_WIDTH, Q38_HIDDEN)) != SPARK_STATUS_OK ) break;
		if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_q38_res_rms_256, Q38_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->hidden), DA_P(l == 0u ? f->hidden_f32 : (const float *)0), DA_P(f->projected), DA_P(w->post_norm), DA_P(f->residual), DA_P(f->x), DA_U32(Q38_HIDDEN), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
		s = Q38Gemm(st, w->gate, f->x, f->gate, Q38_BLOCK, Q38_HIDDEN, Q38_MLP);
		if ( s == SPARK_STATUS_OK ) s = Q38Gemm(st, w->up, f->x, f->up, Q38_BLOCK, Q38_HIDDEN, Q38_MLP);
		if ( s != SPARK_STATUS_OK ) break;
		if ( DsparkLaunchSwiglu(f->gate, f->up, f->act, 2u * st->multiprocessors, Q38_BLOCK * Q38_MLP, sm) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
		if ( (s = Q38Gemm(st, w->down, f->act, f->mlp, Q38_BLOCK, Q38_MLP, Q38_HIDDEN)) != SPARK_STATUS_OK ) break;
		s = Q38Bridge(st, l, f->hidden);
	}
	if ( s != SPARK_STATUS_OK || layers < Q38_LAYERS ) return s;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_dual_rms_256, Q38_BLOCK, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->hidden), DA_P(0), DA_P(0), DA_P(st->norm), DA_P(f->normed), DA_P(f->y), DA_U32(Q38_HIDDEN), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	s = Q38Gemm(st, st->head, f->y, f->base, Q38_BLOCK, Q38_HIDDEN, Q38_VOCAB);
	return s != SPARK_STATUS_OK ? s : (SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR);
}

static SparkStatus Q38Heads(Q38State *st, uint32_t greedy)
{
	Q38Forward *f = &st->forward; const SparkGpuStream sm = st->stream;
	SparkStatus s = SparkDrafterTopkBf16Launch(f->base + Q38_VOCAB, Q38_DRAFTS, Q38_VOCAB, Q38_POOL, &f->topk_ws, f->pooled, sm);
	if ( s != SPARK_STATUS_OK ) return s;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_q38_pool_256, Q38_DRAFTS, 1u, DSPARK_THREADS, 0u, sm, DA_P(f->pooled), DA_P(f->normed), DA_P(st->head), DA_P(f->candidates)) != SPARK_GPU_SUCCESS ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_q38_greedy_table_256, Q38_DRAFTS, 1u, DSPARK_THREADS, 0u, sm, DA_P(&f->draft->anchor), DA_P(f->candidates), DA_P(f->raw), DA_P(f->rms), DA_P(f->packed), DA_P(st->norm), DA_P(st->head), DA_P(st->tg), DA_P(st->tsv), DA_P(st->gate_bias), DA_P(f->table), DA_P(f->alt_table), DA_P(f->confidence), DA_P(f->alt_confidence)) != SPARK_GPU_SUCCESS ||
		(greedy == 0u && DSPARK_DRAFTERS(DRAFTERSSKL2_draft_q38_refined_256, Q38_DRAFTS * Q38_LANES, 1u, DSPARK_THREADS, 0u, sm, DA_P(&f->draft->anchor), DA_P(f->candidates), DA_P(f->raw), DA_P(f->rms), DA_P(f->packed), DA_P(st->codebook), DA_P(st->bridge_sender), DA_P(st->bridge_value), DA_P(st->gate_bias), DA_P(st->layers[Q38_LAYERS - 1u].write), DA_P(st->norm), DA_P(st->head), DA_P(f->refined_table), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS) ||
		DSPARK_DRAFTERS(DRAFTERSSKL2_draft_q38_chain_32, 1u, 1u, DSPARK_WARP, 0u, sm, DA_P(&f->draft->seed), DA_P(f->draft->positions), DA_P(&f->draft->greedy), DA_P(&f->draft->top_k), DA_P(&f->draft->inverse_temperature), DA_P(&f->draft->nucleus), DA_P(&f->draft->tree), DA_P(f->candidates), DA_P(f->table), DA_P(f->alt_table), DA_P(f->confidence), DA_P(f->alt_confidence), DA_P(f->refined_table), DA_P(f->picks->tokens), DA_P(f->picks->scores), DA_P(&f->picks->branch_tokens[0][0]), DA_P(&f->picks->branch_scores[0][0])) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_INTERNAL_ERROR;
	if ( SparkGpuMemcpyAsync(f->host_picks, f->picks, sizeof(Q38Picks), SPARK_GPU_COPY_DEVICE_TO_HOST, sm) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_IO_ERROR;
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus Q38Close(void *o)
{
	Q38State *st = (Q38State *)o; if ( st == 0 ) return SPARK_STATUS_OK;
	Q38Forward *f = &st->forward;
	void *bufs[] = { f->draft, f->picks, f->hidden_f32, f->hidden, f->x, f->q, f->q_roped, f->k, f->v, f->partials, f->attended, f->projected, f->residual, f->gate, f->up, f->act, f->mlp, f->raw, f->rms, f->bridge_normed, f->codes_projected, f->codes, f->packed, f->message, f->delta, f->normed, f->y, f->base, f->pooled, f->candidates, f->table, f->alt_table, f->confidence, f->alt_confidence, f->refined_table, st->caches, st->taps, st->positions, st->features_raw, st->features, st->keys_raw, st->values_raw, st->packed_weight, st->write_transposed, st->tg, st->tsv, st->rope_inverse };
	void *hbufs[] = { f->host_draft, f->host_picks, st->host_taps, st->host_positions };
	return SparkDraftStageClose(st, st->stream, &st->graphs, &f->topk_ws, bufs, (uint32_t)(sizeof(bufs) / sizeof(bufs[0])), hbufs, (uint32_t)(sizeof(hbufs) / sizeof(hbufs[0])), st->pack, &st->ring, 0);
}

static SparkStatus Q38InitCb(void *o, const SparkDrafterModuleLane *l)
{ Q38State *st = (Q38State *)o; SparkStatus s = Q38Weights(st, l->pack_path); if ( s == SPARK_STATUS_OK ) s = Q38Scratch(st, l->context_bytes); return s == SPARK_STATUS_OK ? Q38Tables(st) : s; }

SPARK_DRAFT_STAGE_RING_OPEN(Q38, Q38State, Q38_SEQUENCE_BYTES, "lane %s: the pack %s is not a Qwen3.8-27B DSpine pack this module reads", Q38Close, Q38InitCb)

static SparkStatus Q38CopyCb(DsparkRingSequence *d, const DsparkRingSequence *s, uint32_t slot, uint32_t n, void *ctx)
{ return DsparkRingCopyKvRange(Q38_LAYERS, Q38_KV_HEADS, Q38_COLUMNS, Q38_HEAD_DIM, d, s, slot, n, ((Q38State *)ctx)->stream); }

typedef struct Q38ReplayCtx { Q38State *state; uint32_t splits, greedy; } Q38ReplayCtx;
static SparkStatus Q38ReplayCb(void *o) { Q38ReplayCtx *rc = (Q38ReplayCtx *)o; SparkStatus s = Q38RunForward(rc->state, Q38_LAYERS, rc->splits); return s == SPARK_STATUS_OK ? Q38Heads(rc->state, rc->greedy) : s; }

static SparkStatus Q38Propose(void *o, const SparkDraftServerRequest *req, SparkDraftBridgeNode *nodes, uint32_t cap, uint32_t *count)
{
	Q38State *st = (Q38State *)o; DsparkRingSequence *seq = 0; SparkDraftProposePlan plan; uint32_t spl = 0u;
	SparkStatus s = SparkDraftStageProposeRingBegin(&st->ring, req, req->position > Q38_WINDOW ? req->position - Q38_WINDOW : 0u, Q38_DRAFTS, cap, st->stream, Q38CopyCb, st, &seq, &plan, count);
	if ( s != SPARK_STATUS_OK ) return s;
	const uint32_t greedy = req->sampling.inverse_temperature > 0.0f ? 0u : 1u;
	s = Q38Prepare(st, seq, req->anchor_token_id, req->position, plan.checked, &req->sampling, plan.tree, &spl);
	if ( s == SPARK_STATUS_OK ) { Q38ReplayCtx rc = { st, spl, greedy }; s = SparkDrafterGraphRun(&st->graphs, st->stream, ((uint64_t)spl << 1u) | (uint64_t)greedy, Q38ReplayCb, &rc); }
	s = DsparkSettle(st->stream, s);
	if ( s != SPARK_STATUS_OK ) return s;
	const Q38Picks *p = st->forward.host_picks;
	*count = DsparkPackGridTree(req->anchor_token_id, plan.source, p->tokens, p->scores, &p->branch_tokens[0][0], &p->branch_scores[0][0], Q38_BRANCH_LEN, plan.tree, plan.drafts, plan.requested, plan.limit, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

SPARK_DRAFT_STAGE_EXPORT(q38, "qwen38-dspine", Q38Open, Q38Ingest, Q38Propose, Q38Close)
SPARK_DRAFT_STAGE_RING_CACHE_EXPORT(spark_qwen38_dspine_cache, Q38State, Q38_LAYERS, Q38_LAYER_KV)

static SparkStatus Q38RunDiag(Q38State *st, uint64_t id, uint32_t anchor, uint64_t pos, uint32_t layers, uint32_t heads, SparkStatus miss)
{
	DsparkRingSequence *seq = st != 0 ? DsparkRingLive(&st->ring, id) : 0; uint32_t spl = 0u; SparkRowSampling greedy; SparkStatus s;
	if ( seq == 0 ) return miss;
	memset(&greedy, 0, sizeof(greedy));
	s = Q38Prepare(st, seq, anchor, pos, DsparkRingCheckedFrom(Q38_WINDOW, seq, pos > Q38_WINDOW ? pos - Q38_WINDOW : 0u, pos), &greedy, 0u, &spl);
	if ( s == SPARK_STATUS_OK ) s = Q38RunForward(st, layers, spl);
	if ( s == SPARK_STATUS_OK && heads != 0u ) s = Q38Heads(st, 1u);
	return DsparkSettle(st->stream, s);
}

__attribute__((visibility("default"))) SparkStatus spark_qwen38_dspine_forward(void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint16_t *y, uint16_t *normed, uint32_t *cands, uint64_t *ns)
{
	Q38State *st = (Q38State *)o; const uint64_t t0 = SparkMonotonicNs();
	SparkStatus s = Q38RunDiag(st, id, anchor, pos, Q38_LAYERS, 1u, SPARK_STATUS_NOT_FOUND);
	if ( ns != 0 ) *ns = SparkMonotonicNs() - t0;
	if ( s == SPARK_STATUS_OK && y != 0 ) s = DsparkReadback(y, st->forward.y, (size_t)Q38_BLOCK * Q38_HIDDEN * sizeof(uint16_t));
	if ( s == SPARK_STATUS_OK && normed != 0 ) s = DsparkReadback(normed, st->forward.normed, (size_t)Q38_BLOCK * Q38_HIDDEN * sizeof(uint16_t));
	if ( s == SPARK_STATUS_OK && cands != 0 ) s = DsparkReadback(cands, st->forward.candidates, (size_t)Q38_DRAFTS * Q38_LANES * sizeof(uint32_t));
	return s;
}

__attribute__((visibility("default"))) SparkStatus spark_qwen38_dspine_trace(void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint32_t layers, uint16_t *h)
{
	Q38State *st = (Q38State *)o;
	if ( st == 0 || h == 0 || layers == 0u || layers > Q38_LAYERS ) return SPARK_STATUS_INVALID_ARGUMENT;
	SparkStatus s = Q38RunDiag(st, id, anchor, pos, layers, 0u, SPARK_STATUS_INVALID_ARGUMENT);
	return s == SPARK_STATUS_OK ? DsparkReadback(h, st->forward.hidden, (size_t)Q38_BLOCK * Q38_HIDDEN * sizeof(uint16_t)) : s;
}
