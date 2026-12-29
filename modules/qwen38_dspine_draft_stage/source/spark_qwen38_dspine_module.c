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

typedef struct Q38Layer {
	const uint16_t *input_norm, *post_norm, *q, *k, *v, *o;
	const uint16_t *q_norm, *k_norm, *gate, *up, *down, *read, *write;
} Q38Layer;
DSPARK_GRID_DRAFT_STRUCT(Q38Draft, Q38_BLOCK, Q38_WINDOW);
DSPARK_GRID_PICKS_STRUCT(Q38Picks, Q38_DRAFTS, Q38_BRANCH_LEN);
DSPARK_HOST_STAGE_STRUCT(Q38Host, Q38_INGEST_ROWS, Q38_TAP_WIDTH, Q38Draft, Q38Picks);
typedef struct Q38Dev {
	DSPARK_A256 Q38Draft draft;
	DSPARK_A256 Q38Picks picks;
	DSPARK_A256 float rope_inverse[Q38_HALF], hidden_f32[Q38_BLOCK * Q38_HIDDEN], rms[Q38_BLOCK];
	DSPARK_A256 float partials[(uint64_t)Q38_KV_HEADS * Q38_SPLITS * Q38_QUERIES * (Q38_HEAD_DIM + 2u)];
	DSPARK_A256 float confidence[Q38_DRAFTS * Q38_LANES], alt_confidence[Q38_DRAFTS * Q38_LANES];
	DSPARK_A256 float refined_table[Q38_DRAFTS * Q38_LANES * Q38_LANES];
	DSPARK_A256 uint16_t packed_weight[(uint64_t)Q38_PACKED * Q38_CODE];
	DSPARK_A256 uint16_t write_transposed[(uint64_t)Q38_RANK * Q38_HIDDEN];
	DSPARK_A256 uint16_t tg[(uint64_t)Q38_VOCAB * Q38_RANK], tsv[(uint64_t)Q38_VOCAB * 2u * Q38_RANK];
	DSPARK_A256 uint16_t taps[(uint64_t)Q38_INGEST_ROWS * Q38_TAP_WIDTH];
	DSPARK_A256 uint16_t features_raw[(uint64_t)Q38_INGEST_ROWS * Q38_HIDDEN];
	DSPARK_A256 uint16_t features[(uint64_t)Q38_INGEST_ROWS * Q38_HIDDEN];
	DSPARK_A256 uint16_t keys_raw[(uint64_t)Q38_INGEST_ROWS * Q38_KV_WIDTH];
	DSPARK_A256 uint16_t values_raw[(uint64_t)Q38_INGEST_ROWS * Q38_KV_WIDTH];
	DSPARK_A256 uint16_t hidden[Q38_BLOCK * Q38_HIDDEN], x[Q38_BLOCK * Q38_HIDDEN];
	DSPARK_A256 uint16_t q[Q38_BLOCK * Q38_Q_WIDTH], q_roped[Q38_BLOCK * Q38_Q_WIDTH];
	DSPARK_A256 uint16_t k[Q38_BLOCK * Q38_KV_WIDTH], v[Q38_BLOCK * Q38_KV_WIDTH];
	DSPARK_A256 uint16_t attended[Q38_BLOCK * Q38_Q_WIDTH], projected[Q38_BLOCK * Q38_HIDDEN];
	DSPARK_A256 uint16_t residual[Q38_BLOCK * Q38_HIDDEN], mlp[Q38_BLOCK * Q38_HIDDEN], raw[Q38_BLOCK * Q38_HIDDEN];
	DSPARK_A256 uint16_t gate[Q38_BLOCK * Q38_MLP], up[Q38_BLOCK * Q38_MLP], act[Q38_BLOCK * Q38_MLP];
	DSPARK_A256 uint16_t bridge_normed[Q38_BLOCK * Q38_HIDDEN], delta[Q38_BLOCK * Q38_HIDDEN];
	DSPARK_A256 uint16_t codes_projected[Q38_BLOCK * Q38_CODE], codes[Q38_BLOCK * Q38_CODE];
	DSPARK_A256 uint16_t packed[Q38_BLOCK * Q38_PACKED], message[Q38_BLOCK * Q38_RANK];
	DSPARK_A256 uint16_t normed[Q38_BLOCK * Q38_HIDDEN], y[Q38_BLOCK * Q38_HIDDEN];
	DSPARK_A256 uint16_t base[(uint64_t)Q38_BLOCK * Q38_VOCAB];
	DSPARK_A256 uint32_t positions[Q38_INGEST_ROWS], pooled[Q38_DRAFTS * Q38_POOL];
	DSPARK_A256 uint32_t candidates[Q38_DRAFTS * Q38_LANES], table[Q38_DRAFTS * Q38_LANES],
		alt_table[Q38_DRAFTS * Q38_LANES];
} Q38Dev;
typedef struct Q38Forward {
	Q38Draft *host_draft, *draft;
	SparkDrafterTopkBf16Workspace topk_ws;
} Q38Forward;
typedef struct Q38State {
	SparkWeightdLazyPack *pack;
	SparkGpuStream stream;
	Q38Host *host;
	Q38Dev *dev;
	uint16_t *caches;
	uint32_t multiprocessors, mask_token;
	float epsilon, bridge_epsilon, rope_theta, softmax_scale;
	const uint16_t *fc, *hidden_norm, *norm, *embed, *head, *codebook;
	const uint16_t *gate_bias, *bridge_gate, *bridge_sender, *bridge_value;
	Q38Layer layers[Q38_LAYERS];
	Q38Forward forward;
	SparkDrafterGraphCache graphs;
	DsparkRingPool ring;
	uint64_t frames, rows;
} Q38State;
#define Q38_DK(k, gx, gy, bx, s, ...) \
	DSPARK_DRAFTERS(DRAFTERSSKL2_draft_##k, (gx), (gy), (bx), 0u, (s), __VA_ARGS__)
static SparkStatus Q38Shape(Q38State *st, const SparkJsonDocument *doc)
{
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config");
	const int32_t ck = DsparkMember(doc, cfg, "checkpoint_config");
	const int32_t df = DsparkMember(doc, ck, "dflash_config");
	const int32_t br = DsparkMember(doc, df, "selected_prefix_code_bridge");
	const int32_t sc = DsparkMember(doc, ck, "code_bridge_second_pass");
	const int32_t rp = DsparkMember(doc, ck, "rope_parameters");
	const DsparkExpectedU64 exp[] = {
		{ ck, "hidden_size", Q38_HIDDEN }, { ck, "num_hidden_layers", Q38_LAYERS },
		{ ck, "num_attention_heads", Q38_HEADS }, { ck, "num_key_value_heads", Q38_KV_HEADS },
		{ ck, "head_dim", Q38_HEAD_DIM }, { ck, "intermediate_size", Q38_MLP },
		{ ck, "block_size", Q38_BLOCK }, { ck, "sliding_window", Q38_SLIDING },
		{ ck, "vocab_size", Q38_VOCAB }, { br, "code_size", Q38_CODE },
		{ br, "rank", Q38_RANK }, { sc, "head_topk", Q38_LANES }, { sc, "first_exact", Q38_EARLY }
	};
	SparkStatus s = DsparkCheckU64Table(doc, "qwen38 dspine", exp, 13u);
	if ( s == SPARK_STATUS_OK )
		s = DsparkGetU32Bound(doc, df, "mask_token_id", Q38_VOCAB, &st->mask_token);
	if ( s == SPARK_STATUS_OK )
		s = DsparkGetFloatReq(doc, ck, "rms_norm_eps", &st->epsilon, true);
	if ( s == SPARK_STATUS_OK )
		s = DsparkGetFloatReq(doc, br, "eps", &st->bridge_epsilon, true);
	if ( s == SPARK_STATUS_OK )
		s = DsparkGetFloatReq(doc, rp, "rope_theta", &st->rope_theta, true);
	st->softmax_scale = (float)(1.0 / sqrt((double)Q38_HEAD_DIM));
	return s;
}
static SparkStatus Q38BindLayers(
	Q38State *st, const SparkJsonDocument *doc, uint64_t base, const uint16_t *early, const uint16_t *const *lrw)
{
	SparkStatus s = SPARK_STATUS_OK;
	for ( uint32_t l = 0u; l < Q38_LAYERS && s == SPARK_STATUS_OK; l++ ) {
		Q38Layer *w = &st->layers[l];
		const DsparkBf16Spec ts[] = {
			{ "input_layernorm.weight", Q38_HIDDEN, &w->input_norm },
			{ "post_attention_layernorm.weight", Q38_HIDDEN, &w->post_norm },
			{ "self_attn.q_proj.weight", (uint64_t)Q38_Q_WIDTH * Q38_HIDDEN, &w->q },
			{ "self_attn.k_proj.weight", (uint64_t)Q38_KV_WIDTH * Q38_HIDDEN, &w->k },
			{ "self_attn.v_proj.weight", (uint64_t)Q38_KV_WIDTH * Q38_HIDDEN, &w->v },
			{ "self_attn.o_proj.weight", (uint64_t)Q38_HIDDEN * Q38_Q_WIDTH, &w->o },
			{ "self_attn.q_norm.weight", Q38_HEAD_DIM, &w->q_norm },
			{ "self_attn.k_norm.weight", Q38_HEAD_DIM, &w->k_norm },
			{ "mlp.gate_proj.weight", (uint64_t)Q38_MLP * Q38_HIDDEN, &w->gate },
			{ "mlp.up_proj.weight", (uint64_t)Q38_MLP * Q38_HIDDEN, &w->up },
			{ "mlp.down_proj.weight", (uint64_t)Q38_HIDDEN * Q38_MLP, &w->down }
		};
		s = DsparkLoadPrefixedBf16Table(st->pack, doc, base, "qwen38 dspine", "layers.%u.%s", l, ts, 11u);
		if ( s != SPARK_STATUS_OK )
			break;
		w->read = l < Q38_EARLY ? early + (uint64_t)l * Q38_CODE * Q38_HIDDEN : lrw[0];
		w->write = lrw[1] + (uint64_t)l * Q38_HIDDEN * Q38_RANK;
	}
	return s;
}
static SparkStatus Q38Weights(Q38State *st, const char *path)
{
	SparkJsonDocument doc;
	uint64_t base = 0u;
	const uint16_t *early = 0, *last_r = 0, *writes = 0;
	memset(&doc, 0, sizeof(doc));
	SparkStatus s = DsparkLoadManifest(path, &doc, &base);
	if ( s == SPARK_STATUS_OK )
		s = Q38Shape(st, &doc);
	if ( s == SPARK_STATUS_OK ) {
		const DsparkBf16Spec top[] = {
			{ "fc.weight", (uint64_t)Q38_HIDDEN * Q38_TAP_WIDTH, &st->fc },
			{ "hidden_norm.weight", Q38_HIDDEN, &st->hidden_norm }, { "norm.weight", Q38_HIDDEN, &st->norm },
			{ "target.embed", (uint64_t)Q38_VOCAB * Q38_HIDDEN, &st->embed },
			{ "target.head", (uint64_t)Q38_VOCAB * Q38_HIDDEN, &st->head },
			{ "selected_prefix_bridge.codebook", (uint64_t)Q38_VOCAB * Q38_CODE, &st->codebook },
			{ "selected_prefix_bridge.early_read_weights", (uint64_t)Q38_EARLY * Q38_CODE * Q38_HIDDEN, &early },
			{ "selected_prefix_bridge.read_weight", (uint64_t)Q38_CODE * Q38_HIDDEN, &last_r },
			{ "selected_prefix_bridge.feature_write_weights", (uint64_t)Q38_LAYERS * Q38_HIDDEN * Q38_RANK, &writes },
			{ "selected_prefix_bridge.gate.weight", (uint64_t)Q38_RANK * Q38_CODE, &st->bridge_gate },
			{ "selected_prefix_bridge.gate.bias", Q38_RANK, &st->gate_bias },
			{ "selected_prefix_bridge.predecessor_gate.weight", (uint64_t)Q38_RANK * Q38_CODE, &st->bridge_sender },
			{ "selected_prefix_bridge.prev.weight", (uint64_t)Q38_RANK * Q38_CODE, &st->bridge_value }
		};
		s = DsparkLoadBf16Table(st->pack, &doc, base, "qwen38 dspine", top, 13u);
	}
	if ( s == SPARK_STATUS_OK ) {
		const uint16_t *lrw[2] = { last_r, writes };
		s = Q38BindLayers(st, &doc, base, early, lrw);
	}
	SparkJsonDocumentDestroy(&doc);
	return s;
}
static SparkStatus Q38Gemm(Q38State *st, const uint16_t *w, const uint16_t *in, uint16_t *out, uint64_t sh)
{
	const uint32_t r = (uint32_t)(sh >> 40u), id = (uint32_t)((sh >> 20u) & 0xFFFFFu), od = (uint32_t)(sh & 0xFFFFFu);
	return (r == Q38_BLOCK && od >= Q38_STREAM_OUTPUTS)
		? DsparkStreamGemmBf16(w, in, out, (float *)0, r, id, od, st->multiprocessors, st->stream)
		: DsparkGemm(w, in, out, r, id, od, st->multiprocessors, st->stream);
}
#define Q38_MM(st, w, in, out, r, id, od) \
	Q38Gemm((st), (w), (in), (out), ((uint64_t)(r) << 40u) | ((uint64_t)(id) << 20u) | (uint64_t)(od))
static SparkStatus Q38ScaleChunk(Q38State *st, uint16_t *sc, uint32_t first, uint32_t rows)
{
	const uint32_t gx = 4u * st->multiprocessors;
	if ( Q38_DK(q38_scaled_rows_256, gx, 1u, DSPARK_THREADS, st->stream,
		DA_P(st->head + (uint64_t)first * Q38_HIDDEN), DA_P(st->norm), DA_P(sc), DA_U32(Q38_HIDDEN),
		DSPARK_U0, DA_U64((uint64_t)rows * Q38_HIDDEN), DA_F32(1.0f)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	SparkStatus s = Q38_MM(st, st->dev->write_transposed, sc, st->dev->tg + (uint64_t)first * Q38_RANK, rows,
		Q38_HIDDEN, Q38_RANK);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( Q38_DK(q38_scaled_rows_256, gx, 1u, DSPARK_THREADS, st->stream,
		DA_P(st->codebook + (uint64_t)first * Q38_CODE), DSPARK_Z0, DA_P(sc), DA_U32(Q38_CODE),
		DSPARK_U0, DA_U64((uint64_t)rows * Q38_CODE), DA_F32(sqrtf((float)Q38_CODE))) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	return Q38_MM(st, st->dev->packed_weight + (uint64_t)Q38_RANK * Q38_CODE, sc,
		st->dev->tsv + (uint64_t)first * 2u * Q38_RANK, rows, Q38_CODE, 2u * Q38_RANK);
}
static SparkStatus Q38Tables(Q38State *st)
{
	const uint32_t chunk = 8192u;
	const size_t pb = (size_t)Q38_RANK * Q38_CODE * sizeof(uint16_t);
	void *sc_p = 0;
	SparkStatus s = DsparkUploadRopeTable(st->dev->rope_inverse, Q38_HALF, Q38_HEAD_DIM, st->rope_theta, st->stream);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( SparkGpuMalloc(&sc_p, (size_t)chunk * Q38_HIDDEN * sizeof(uint16_t)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	const uint16_t *srcs[3] = { st->bridge_gate, st->bridge_sender, st->bridge_value };
	for ( uint32_t i = 0u; i < 3u && s == SPARK_STATUS_OK; ++i ) {
		if ( SparkGpuMemcpyAsync(st->dev->packed_weight + (uint64_t)i * Q38_RANK * Q38_CODE, srcs[i],
			pb, SPARK_GPU_COPY_DEVICE_TO_DEVICE, st->stream) != SPARK_GPU_SUCCESS )
			s = SPARK_STATUS_IO_ERROR;
	}
	if ( s == SPARK_STATUS_OK && Q38_DK(q38_transpose_256, 4u * st->multiprocessors, 1u, DSPARK_THREADS, st->stream,
		DA_P(st->layers[Q38_EARLY].write),
		DSPARK_Z0, DSPARK_SDP(write_transposed), DA_U32(Q38_HIDDEN), DA_U32(Q38_RANK), DA_U64(0ull),
		DSPARK_F0) != SPARK_GPU_SUCCESS )
		s = SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t f = 0u; f < Q38_VOCAB && s == SPARK_STATUS_OK; f += chunk )
		s = Q38ScaleChunk(st, (uint16_t *)sc_p, f, Q38_VOCAB - f < chunk ? Q38_VOCAB - f : chunk);
	s = DsparkSettle(st->stream, s);
	(void)SparkGpuFree(sc_p);
	return s;
}
static SparkStatus Q38Scratch(Q38State *st, uint64_t ctx_b)
{
	int32_t mps = 0;
	void *hp = 0, *dp = 0;
	if ( !DsparkRingPoolInit(&st->ring, Q38_WINDOW, Q38_SEQUENCES_MAX, ctx_b, Q38_SEQUENCE_ELEMENTS, &st->caches) ||
		SparkGpuDeviceGetAttribute(&mps, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	if ( !DsparkAllocHost(&hp, sizeof(*st->host)) || SparkGpuMalloc(&dp, sizeof(*st->dev)) != SPARK_GPU_SUCCESS ||
		SparkDrafterTopkBf16Alloc(&st->forward.topk_ws, Q38_DRAFTS) != SPARK_STATUS_OK )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	st->host = (Q38Host *)hp;
	st->dev = (Q38Dev *)dp;
	st->multiprocessors = (uint32_t)mps;
	st->forward.host_draft = &st->host->draft;
	st->forward.draft = &st->dev->draft;
	return SPARK_STATUS_OK;
}
static SparkStatus Q38IngestRows(DsparkRingSequence *seq, uint32_t rows, void *ctx)
{
	Q38State *st = (Q38State *)ctx;
	SparkStatus s = Q38_MM(st, st->fc, st->dev->taps, st->dev->features_raw, rows, Q38_TAP_WIDTH, Q38_HIDDEN);
	if ( s == SPARK_STATUS_OK && DsparkLaunchRmsBf16(false, st->dev->features_raw, st->hidden_norm,
		st->dev->features, rows, Q38_HIDDEN, st->epsilon, st->stream) != SPARK_GPU_SUCCESS )
		s = SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t l = 0u; l < Q38_LAYERS && s == SPARK_STATUS_OK; l++ ) {
		s = Q38_MM(st, st->layers[l].k, st->dev->features, st->dev->keys_raw, rows, Q38_HIDDEN, Q38_KV_WIDTH);
		if ( s == SPARK_STATUS_OK )
			s = Q38_MM(st, st->layers[l].v, st->dev->features, st->dev->values_raw, rows, Q38_HIDDEN, Q38_KV_WIDTH);
		if ( s != SPARK_STATUS_OK )
			break;
		if ( DsparkLaunchHeadNormRopeRing(Q38_HEAD_DIM, Q38_HEAD_DIM, Q38_WINDOW, Q38_COLUMNS, DSPARK_NORM_BF16_OUT,
			st->dev->keys_raw, st->layers[l].k_norm, st->dev->rope_inverse, 1.0f, st->dev->positions, rows, Q38_KV_HEADS,
		st->epsilon,
			(uint16_t *)0, seq->cache + (uint64_t)(2u * l) * Q38_LAYER_KV, (const uint64_t *)0, (const uint32_t *)0,
			0ull, 1u, st->stream) != SPARK_GPU_SUCCESS ||
			DsparkLaunchStoreValuesRing(Q38_KV_WIDTH, Q38_HEAD_DIM, Q38_WINDOW, Q38_COLUMNS, st->dev->values_raw,
		st->dev->positions,
			(const uint64_t *)0, (const uint32_t *)0, 0ull, seq->cache + (uint64_t)(2u * l + 1u) * Q38_LAYER_KV, rows,
			st->stream) != SPARK_GPU_SUCCESS )
			s = SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( s == SPARK_STATUS_OK && SparkGpuGetLastError() != SPARK_GPU_SUCCESS )
		s = SPARK_STATUS_INTERNAL_ERROR;
	return DsparkSettle(st->stream, s);
}
static SparkStatus Q38Ingest(void *o, const SparkTapStreamReaderFrame *fr)
{
	Q38State *st = (Q38State *)o;
	return DsparkRingIngestFrame(&st->ring, Q38_TAPS, Q38_HIDDEN, Q38_INGEST_ROWS, fr, st->host->taps,
		st->host->positions, st->dev->taps, st->dev->positions, st->stream, &st->frames, &st->rows, Q38IngestRows, st);
}
DSPARK_GRID_PREPARE_RING(Q38Prepare, Q38State, Q38Draft,
	Q38_VOCAB, Q38_BLOCK, Q38_WINDOW, Q38_SLIDING, false, Q38_SPLIT_KEYS)
static SparkStatus Q38Bridge(Q38State *st, uint32_t l, uint16_t *out)
{
	Q38Dev *f = st->dev;
	const SparkGpuStream sm = st->stream;
	SparkStatus s;
	if ( Q38_DK(q38_res_bridge_scale_256, Q38_BLOCK, 1u, DSPARK_THREADS, sm,
		DSPARK_FP(residual), DSPARK_FP(mlp), DSPARK_Z0, DSPARK_FP(rms), DSPARK_FP(raw), DSPARK_FP(bridge_normed),
		DA_U32(Q38_HIDDEN), DA_F32(st->bridge_epsilon)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	s = Q38_MM(st, st->layers[l].read, f->bridge_normed, f->codes_projected, Q38_BLOCK, Q38_HIDDEN, Q38_CODE);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( Q38_DK(q38_bridge_codes_256, Q38_BLOCK, 1u, DSPARK_THREADS, sm,
		DSPARK_FP(codes_projected), DA_P(st->codebook), DSPARK_Z0, DA_P(&f->draft.anchor), DSPARK_FP(codes), DSPARK_Z0,
		DA_U32(Q38_CODE), DSPARK_U0, DSPARK_F0, DA_F32(st->bridge_epsilon)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	s = Q38_MM(st, st->dev->packed_weight, f->codes, f->packed, Q38_BLOCK, Q38_CODE, Q38_PACKED);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( Q38_DK(q38_bridge_msg_256, Q38_BLOCK, 1u, DSPARK_THREADS, sm,
		DSPARK_FP(packed), DA_P(st->gate_bias), DSPARK_Z0, DSPARK_FP(message), DA_U32(Q38_RANK), DSPARK_U0,
		DSPARK_F0) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	s = Q38_MM(st, st->layers[l].write, f->message, f->delta, Q38_BLOCK, Q38_RANK, Q38_HIDDEN);
	if ( s != SPARK_STATUS_OK )
		return s;
	return Q38_DK(q38_bridge_out_256, Q38_BLOCK, 1u, DSPARK_THREADS, sm,
		DSPARK_FP(raw), DSPARK_FP(rms), DSPARK_FP(delta), DA_P(out), DA_U32(Q38_HIDDEN), DSPARK_U0,
		DSPARK_F0) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}
static SparkStatus Q38AttnTail(Q38State *st, uint32_t l, uint32_t splits)
{
	Q38Dev *f = st->dev;
	const SparkGpuStream sm = st->stream;
	const Q38Layer *w = &st->layers[l];
	const uint64_t *cp = DsparkDevPtrAddr(&f->draft.cache);
	const uint64_t ko = (uint64_t)(2u * l) * Q38_LAYER_KV, vo = ko + Q38_LAYER_KV;
	if ( (splits != 0u && Q38_DK(q38_attn_split_128, Q38_KV_HEADS, splits, Q38_ATTENTION_THREADS, sm,
		DSPARK_FP(q_roped), DA_P(cp), DA_P(&f->draft.start), DA_P(&f->draft.block_at),
		DA_P(&f->draft.masked), DSPARK_FP(draft.valid), DSPARK_FP(partials), DA_U64(ko), DA_U64(vo),
		DA_F32(st->softmax_scale)) != SPARK_GPU_SUCCESS) ||
		DsparkLaunchAttentionMerge(Q38_HEADS, Q38_KV_HEADS, Q38_BLOCK, Q38_COLUMNS, Q38_HEAD_DIM, Q38_SPLITS,
		true, false, true, f->q_roped, (const uint16_t *)0, (const uint16_t *)0, ko, vo, cp, &f->draft.block_at,
		&f->draft.splits, st->softmax_scale, f->partials, f->attended, sm) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	return Q38_MM(st, w->o, f->attended, f->projected, Q38_BLOCK, Q38_Q_WIDTH, Q38_HIDDEN);
}
static SparkStatus Q38RunLayer(Q38State *st, uint32_t l, uint32_t splits)
{
	Q38Dev *f = st->dev;
	const SparkGpuStream sm = st->stream;
	const Q38Layer *w = &st->layers[l];
	const uint64_t *cp = DsparkDevPtrAddr(&f->draft.cache);
	const uint64_t ko = (uint64_t)(2u * l) * Q38_LAYER_KV, vo = ko + Q38_LAYER_KV;
	const SparkGpuError nr = l == 0u
		? DsparkLaunchRmsF32(f->hidden_f32, (const uint16_t *)0, w->input_norm, f->x, Q38_BLOCK, Q38_HIDDEN, st->epsilon, sm)
		: DsparkLaunchRmsBf16(true, f->hidden, w->input_norm, f->x, Q38_BLOCK, Q38_HIDDEN, st->epsilon, sm);
	if ( nr != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	SparkStatus s = Q38_MM(st, w->q, f->x, f->q, Q38_BLOCK, Q38_HIDDEN, Q38_Q_WIDTH);
	if ( s == SPARK_STATUS_OK )
		s = Q38_MM(st, w->k, f->x, f->k, Q38_BLOCK, Q38_HIDDEN, Q38_KV_WIDTH);
	if ( s == SPARK_STATUS_OK )
		s = Q38_MM(st, w->v, f->x, f->v, Q38_BLOCK, Q38_HIDDEN, Q38_KV_WIDTH);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( DsparkLaunchHeadNormRopeRing(Q38_HEAD_DIM, Q38_HEAD_DIM, Q38_WINDOW, Q38_COLUMNS, DSPARK_NORM_BF16_OUT,
		f->q, w->q_norm, st->dev->rope_inverse, 1.0f, f->draft.positions, Q38_BLOCK, Q38_HEADS, st->epsilon,
		f->q_roped, (uint16_t *)0, cp, &f->draft.block_at, 0ull, 0u, sm) != SPARK_GPU_SUCCESS ||
		DsparkLaunchHeadNormRopeRing(Q38_HEAD_DIM, Q38_HEAD_DIM, Q38_WINDOW, Q38_COLUMNS, DSPARK_NORM_BF16_OUT,
		f->k, w->k_norm, st->dev->rope_inverse, 1.0f, f->draft.positions, Q38_BLOCK, Q38_KV_HEADS, st->epsilon,
		(uint16_t *)0, (uint16_t *)0, cp, &f->draft.block_at, ko, 0u, sm) != SPARK_GPU_SUCCESS ||
		DsparkLaunchStoreValuesRing(Q38_KV_WIDTH, Q38_HEAD_DIM, Q38_WINDOW, Q38_COLUMNS, f->v, (const uint32_t *)0,
		cp, &f->draft.block_at, vo, (uint16_t *)0, Q38_BLOCK, sm) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	return Q38AttnTail(st, l, splits);
}
static SparkStatus Q38RunMlp(Q38State *st, uint32_t l)
{
	Q38Dev *f = st->dev;
	const Q38Layer *w = &st->layers[l];
	const SparkGpuStream sm = st->stream;
	if ( Q38_DK(q38_res_rms_256, Q38_BLOCK, 1u, DSPARK_THREADS, sm,
		DSPARK_FP(hidden), DA_P(l == 0u ? f->hidden_f32 : (const float *)0), DSPARK_FP(projected), DA_P(w->post_norm),
		DSPARK_FP(residual), DSPARK_FP(x), DA_U32(Q38_HIDDEN), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	SparkStatus s = Q38_MM(st, w->gate, f->x, f->gate, Q38_BLOCK, Q38_HIDDEN, Q38_MLP);
	if ( s == SPARK_STATUS_OK )
		s = Q38_MM(st, w->up, f->x, f->up, Q38_BLOCK, Q38_HIDDEN, Q38_MLP);
	if ( s == SPARK_STATUS_OK && DsparkLaunchSwiglu(f->gate, f->up, f->act, 2u * st->multiprocessors,
		Q38_BLOCK * Q38_MLP, sm) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	if ( s == SPARK_STATUS_OK )
		s = Q38_MM(st, w->down, f->act, f->mlp, Q38_BLOCK, Q38_MLP, Q38_HIDDEN);
	return s == SPARK_STATUS_OK ? Q38Bridge(st, l, f->hidden) : s;
}
static SparkStatus Q38RunForward(Q38State *st, uint32_t layers, uint32_t splits)
{
	Q38Dev *f = st->dev;
	const SparkGpuStream sm = st->stream;
	SparkStatus s = SPARK_STATUS_OK;
	if ( DsparkLaunchEmbedF32(st->embed, &f->draft.anchor, &f->draft.mask, f->hidden_f32, Q38_BLOCK, Q38_HIDDEN,
		sm) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	for ( uint32_t l = 0u; l < layers && s == SPARK_STATUS_OK; l++ ) {
		s = Q38RunLayer(st, l, splits);
		if ( s == SPARK_STATUS_OK )
			s = Q38RunMlp(st, l);
	}
	if ( s != SPARK_STATUS_OK || layers < Q38_LAYERS )
		return s;
	if ( Q38_DK(dual_rms_256, Q38_BLOCK, 1u, DSPARK_THREADS, sm,
		DSPARK_FP(hidden), DSPARK_Z0, DSPARK_Z0, DA_P(st->norm), DSPARK_FP(normed), DSPARK_FP(y),
		DA_U32(Q38_HIDDEN), DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	s = Q38_MM(st, st->head, f->y, f->base, Q38_BLOCK, Q38_HIDDEN, Q38_VOCAB);
	if ( s != SPARK_STATUS_OK )
		return s;
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}
static SparkStatus Q38HeadsChain(Q38State *st, uint32_t greedy)
{
	Q38Dev *f = st->dev;
	const SparkGpuStream sm = st->stream;
	if ( (greedy == 0u && Q38_DK(q38_refined_256, Q38_DRAFTS * Q38_LANES, 1u, DSPARK_THREADS, sm,
		DA_P(&f->draft.anchor), DSPARK_FP(candidates), DSPARK_FP(raw), DSPARK_FP(rms),
		DSPARK_FP(packed), DA_P(st->codebook), DA_P(st->bridge_sender), DA_P(st->bridge_value), DA_P(st->gate_bias),
		DA_P(st->layers[Q38_EARLY].write), DA_P(st->norm), DA_P(st->head), DSPARK_FP(refined_table),
		DA_F32(st->epsilon)) != SPARK_GPU_SUCCESS) ||
		Q38_DK(q38_chain_32, 1u, 1u, DSPARK_WARP, sm, DA_P(&f->draft.seed),
		DSPARK_FP(draft.positions), DA_P(&f->draft.greedy), DA_P(&f->draft.top_k),
		DA_P(&f->draft.inverse_temperature), DA_P(&f->draft.nucleus), DA_P(&f->draft.tree),
		DSPARK_FP(candidates), DSPARK_FP(table), DSPARK_FP(alt_table), DSPARK_FP(confidence), DSPARK_FP(alt_confidence),
		DSPARK_FP(refined_table), DSPARK_FP(picks.tokens), DSPARK_FP(picks.scores),
		DA_P(&f->picks.branch_tokens[0][0]), DA_P(&f->picks.branch_scores[0][0])) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	if ( SparkGpuMemcpyAsync(&st->host->picks, &f->picks, sizeof(Q38Picks), SPARK_GPU_COPY_DEVICE_TO_HOST,
		sm) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_IO_ERROR;
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}
static SparkStatus Q38Heads(Q38State *st, uint32_t greedy)
{
	Q38Dev *f = st->dev;
	const SparkGpuStream sm = st->stream;
	SparkStatus s = SparkDrafterTopkBf16Launch(f->base + Q38_VOCAB, Q38_DRAFTS, Q38_VOCAB, Q38_POOL, &st->forward.topk_ws,
		f->pooled, sm);
	if ( s != SPARK_STATUS_OK )
		return s;
	if ( Q38_DK(q38_pool_256, Q38_DRAFTS, 1u, DSPARK_THREADS, sm,
		DSPARK_FP(pooled), DSPARK_FP(normed), DA_P(st->head), DSPARK_FP(candidates)) != SPARK_GPU_SUCCESS ||
		Q38_DK(q38_greedy_table_256, Q38_DRAFTS, 1u, DSPARK_THREADS, sm,
		DA_P(&f->draft.anchor), DSPARK_FP(candidates), DSPARK_FP(raw), DSPARK_FP(rms), DSPARK_FP(packed), DA_P(st->norm),
		DA_P(st->head), DSPARK_SDP(tg), DSPARK_SDP(tsv), DA_P(st->gate_bias), DSPARK_FP(table), DSPARK_FP(alt_table),
		DSPARK_FP(confidence), DSPARK_FP(alt_confidence)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	return Q38HeadsChain(st, greedy);
}
static SparkStatus Q38Close(void *o)
{
	Q38State *st = (Q38State *)o;
	if ( st == 0 )
		return SPARK_STATUS_OK;
	void *bufs[] = { st->dev, st->caches };
	void *hbufs[] = { st->host };
	return SparkDraftStageClose(st, st->stream, &st->graphs, &st->forward.topk_ws,
		bufs, 2u, hbufs, 1u, st->pack, &st->ring, 0);
}
static SparkStatus Q38InitCb(void *o, const SparkDrafterModuleLane *l)
{
	Q38State *st = (Q38State *)o;
	SparkStatus s = Q38Weights(st, l->pack_path);
	if ( s == SPARK_STATUS_OK )
		s = Q38Scratch(st, l->context_bytes);
	return s == SPARK_STATUS_OK ? Q38Tables(st) : s;
}
SPARK_DRAFT_STAGE_RING_OPEN(Q38, Q38State, Q38_SEQUENCE_BYTES,
	"lane %s: the pack %s is not a Qwen3.8-27B DSpine pack this module reads", Q38Close, Q38InitCb)
static SparkStatus Q38CopyCb(DsparkRingSequence *d, const DsparkRingSequence *s, uint32_t slot, uint32_t n, void *ctx)
{
	return DsparkRingCopyKvRange(Q38_LAYERS, Q38_KV_HEADS, Q38_COLUMNS, Q38_HEAD_DIM,
		d, s, slot, n, ((Q38State *)ctx)->stream);
}
typedef struct Q38ReplayCtx {
	Q38State *state;
	uint32_t splits, greedy;
} Q38ReplayCtx;
static SparkStatus Q38ReplayCb(void *o)
{
	Q38ReplayCtx *rc = (Q38ReplayCtx *)o;
	SparkStatus s = Q38RunForward(rc->state, Q38_LAYERS, rc->splits);
	return s == SPARK_STATUS_OK ? Q38Heads(rc->state, rc->greedy) : s;
}
static SparkStatus Q38Propose(
	void *o, const SparkDraftServerRequest *req, SparkDraftBridgeNode *nodes, uint32_t cap, uint32_t *count)
{
	Q38State *st = (Q38State *)o;
	DsparkRingSequence *seq = 0;
	SparkDraftProposePlan plan;
	uint32_t spl = 0u;
	const uint64_t first = req->position > Q38_WINDOW ? req->position - Q38_WINDOW : 0u;
	SparkStatus s = SparkDraftStageProposeRingBegin(&st->ring, req, first, Q38_DRAFTS, cap,
		st->stream, Q38CopyCb, st, &seq, &plan, count);
	if ( s != SPARK_STATUS_OK )
		return s;
	const uint32_t greedy = req->sampling.inverse_temperature > 0.0f ? 0u : 1u;
	s = Q38Prepare(st, seq, req->anchor_token_id, req->position, plan.checked, &req->sampling, plan.tree, &spl);
	if ( s == SPARK_STATUS_OK ) {
		Q38ReplayCtx rc = { st, spl, greedy };
		s = SparkDrafterGraphRun(&st->graphs, st->stream, ((uint64_t)spl << 1u) | (uint64_t)greedy, Q38ReplayCb, &rc);
	}
	s = DsparkSettle(st->stream, s);
	if ( s != SPARK_STATUS_OK )
		return s;
	const Q38Picks *p = (&st->host->picks);
	*count = DsparkPackGridTree(req->anchor_token_id, plan.source, p->tokens, p->scores,
		&p->branch_tokens[0][0], &p->branch_scores[0][0], Q38_BRANCH_LEN,
		plan.tree, plan.drafts, plan.requested, plan.limit, nodes);
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}
SPARK_DRAFT_STAGE_EXPORT(q38, "qwen38-dspine", Q38Open, Q38Ingest, Q38Propose, Q38Close)
SPARK_DRAFT_STAGE_RING_CACHE_EXPORT(spark_qwen38_dspine_cache, Q38State, Q38_LAYERS, Q38_LAYER_KV)
typedef struct Q38DiagReq {
	uint64_t id, pos;
	uint32_t anchor, layers, heads;
} Q38DiagReq;
static SparkStatus Q38RunDiag(Q38State *st, const Q38DiagReq *r, SparkStatus miss)
{
	DsparkRingSequence *seq = st != 0 ? DsparkRingLive(&st->ring, r->id) : 0;
	uint32_t spl = 0u;
	SparkRowSampling greedy;
	if ( seq == 0 )
		return miss;
	memset(&greedy, 0, sizeof(greedy));
	const uint64_t chk = DsparkRingCheckedFrom(Q38_WINDOW, seq, r->pos > Q38_WINDOW ? r->pos - Q38_WINDOW : 0u, r->pos);
	SparkStatus s = Q38Prepare(st, seq, r->anchor, r->pos, chk, &greedy, 0u, &spl);
	if ( s == SPARK_STATUS_OK )
		s = Q38RunForward(st, r->layers, spl);
	if ( s == SPARK_STATUS_OK && r->heads != 0u )
		s = Q38Heads(st, 1u);
	return DsparkSettle(st->stream, s);
}
#define Q38_DIAG_EXPORTS(FWD_FN, TRC_FN) \
	__attribute__((visibility("default"))) SparkStatus FWD_FN( \
		void *o, uint64_t id, uint32_t anchor, uint64_t pos, \
		uint16_t *y, uint16_t *normed, uint32_t *cands, uint64_t *ns) \
	{ \
		Q38State *st = (Q38State *)o; \
		const uint64_t t0 = SparkMonotonicNs(); \
		const Q38DiagReq dr = { id, pos, anchor, Q38_LAYERS, 1u }; \
		SparkStatus s = Q38RunDiag(st, &dr, SPARK_STATUS_NOT_FOUND); \
		const size_t hb = (size_t)Q38_BLOCK * Q38_HIDDEN * sizeof(uint16_t); \
		if ( ns != 0 ) \
			*ns = SparkMonotonicNs() - t0; \
		if ( s == SPARK_STATUS_OK && y != 0 ) \
			s = DsparkReadback(y, st->dev->y, hb); \
		if ( s == SPARK_STATUS_OK && normed != 0 ) \
			s = DsparkReadback(normed, st->dev->normed, hb); \
		if ( s == SPARK_STATUS_OK && cands != 0 ) \
			s = DsparkReadback(cands, st->dev->candidates, (size_t)Q38_DRAFTS * Q38_LANES * sizeof(uint32_t)); \
		return s; \
	} \
	__attribute__((visibility("default"))) SparkStatus TRC_FN( \
		void *o, uint64_t id, uint32_t anchor, uint64_t pos, uint32_t layers, uint16_t *h) \
	{ \
		Q38State *st = (Q38State *)o; \
		if ( st == 0 || h == 0 || layers == 0u || layers > Q38_LAYERS ) \
			return SPARK_STATUS_INVALID_ARGUMENT; \
		const Q38DiagReq dr = { id, pos, anchor, layers, 0u }; \
		SparkStatus s = Q38RunDiag(st, &dr, SPARK_STATUS_INVALID_ARGUMENT); \
		return s == SPARK_STATUS_OK \
			? DsparkReadback(h, st->dev->hidden, (size_t)Q38_BLOCK * Q38_HIDDEN * sizeof(uint16_t)) : s; \
	}
Q38_DIAG_EXPORTS(spark_qwen38_dspine_forward, spark_qwen38_dspine_trace)
