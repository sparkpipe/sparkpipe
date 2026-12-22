#ifndef GEMMA4_STAGE_ATTN_HELPERS_H
#define GEMMA4_STAGE_ATTN_HELPERS_H

typedef struct GemmaAttnCtx
{
	GemmaState *state;
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
	const GemmaLayer *layer;
	const GemmaConfig *c;
	const CudaStageState *base;
	const LmKvShardView *view;
	const float *inv_freq;
	uint64_t units;
	uint64_t stride;
	uint32_t hd;
	uint32_t kvh;
	uint32_t heads;
	uint32_t rows;
	uint32_t degree;
	uint32_t local_rows;
	uint32_t width;
	uint32_t exact;
	uint32_t local_v;
	uint32_t prep_flags;
	uint32_t gate_out;
	uint32_t rank_heads;
	uint32_t group;
	uint32_t q_first;
	uint32_t kv_first;
	uint32_t local_kvh;
	uint32_t window;
	bool full;
	bool prefill_wave;
	bool has_gate;
	bool gate_done;
	bool gate_applied;
} GemmaAttnCtx;

static inline uint32_t GemmaAttnPrepFlags(const GemmaConfig *c, bool full)
{
	uint32_t flags = 0u;
	if ( c->qk_norm_weighted != 0u ) flags |= 1u;
	if ( c->norm_round_first != 0u ) flags |= 2u;
	if ( c->value_norm != 0u ) flags |= 4u;
	if ( full && c->key_is_value != 0u ) flags |= 8u;
	if ( !full || c->full_rope != 0u ) flags |= 16u;
	return flags;
}

static inline void GemmaAttnInitHeads(GemmaAttnCtx *x)
{
	const GemmaConfig *c = x->c;
	const CudaStageState *base = x->base;
	x->view = x->full ? &x->state->full_views[x->layer->kv_index]
		: &x->state->sliding_views[x->layer->kv_index];
	x->has_gate = c->output_gate != 0u || c->head_gate != 0u;
	x->gate_out = c->output_gate != 0u ? x->width : GemmaGateRows(c, x->full);
	x->rank_heads = x->heads / x->degree;
	x->group = x->heads / x->kvh;
	x->q_first = base->tp_rank * x->rank_heads;
	x->kv_first = x->q_first / x->group;
	x->local_kvh = (x->q_first + x->rank_heads - 1u) / x->group - x->kv_first + 1u;
	x->window = x->full ? 0u : x->layer->window;
	x->inv_freq = x->full ? x->state->full_inv_freq : x->state->full_inv_freq + (c->full_dim / 2u);
}

static inline SparkStatus GemmaAttnInitCtx(GemmaAttnCtx *x, GemmaState *state,
	const SparkStageRunnerStep *step, const GemmaLayer *layer, bool full)
{
	const GemmaConfig *c = GemmaCfg(state);
	const CudaStageState *base = GemmaBaseC(state);
	const uint32_t qw = full ? GemmaFullQ(c) : GemmaSlidingQ(c);
	const uint32_t fused = full ? GemmaFullFused(c) : GemmaSlidingFused(c);
	const uint64_t hidden_bytes = (uint64_t)c->hidden * sizeof(uint16_t);
	uint64_t rec_bytes;
	memset(x, 0, sizeof(*x));
	x->state = state;
	x->step = step;
	x->layer = layer;
	x->c = c;
	x->base = base;
	x->full = full;
	x->hd = full ? c->full_dim : c->sliding_dim;
	x->kvh = full ? c->full_kv_heads : c->sliding_kv_heads;
	x->heads = full ? c->full_heads : c->sliding_heads;
	x->rows = step->rows;
	x->degree = base->tp_degree;
	x->local_rows = fused / x->degree;
	x->width = qw / x->degree;
	x->exact = step->commit == 0u ? 1u : 0u;
	x->local_v = x->local_rows >> 3u;
	x->prep_flags = GemmaAttnPrepFlags(c, full);
	x->prefill_wave = CudaStagePrefillWave(step);
	rec_bytes = (uint64_t)x->rows * LmGqaShardRecordFloats(x->heads, x->hd, x->degree) * sizeof(float);
	x->units = (rec_bytes + hidden_bytes - 1u) / hidden_bytes;
	x->stride = x->units * hidden_bytes / sizeof(float);
	GemmaAttnInitHeads(x);
	if ( base->kv_attached == 0u || x->stride > state->record_stride )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static inline bool GemmaExactSplitGate(const GemmaAttnCtx *x)
{
	const GemmaConfig *c = x->c;
	SparkGpuError err;
	if ( x->rows <= 8u )
		err = Gemma4Skl2_g4_exact_split_dense_r8_b4((x->local_rows + 3u) / 4u + (x->gate_out + 3u) / 4u,
			1u, 1u, 0u, 1u, x->stream, x->layer->qkv, x->layer->gate, x->state->normed,
			x->state->attn_local, 0, x->state->gate_logits, 0, x->rows, c->hidden,
			x->local_rows, x->gate_out);
	else
		err = Gemma4Skl2_g4_exact_split_dense_r16_b2((x->local_rows + 1u) / 2u + (x->gate_out + 1u) / 2u,
			(x->rows + 15u) / 16u, 1u, 0u, 1u, x->stream, x->layer->qkv, x->layer->gate, x->state->normed,
			x->state->attn_local, 0, x->state->gate_logits, 0, x->rows, c->hidden,
			x->local_rows, x->gate_out);
	return err == SPARK_GPU_SUCCESS;
}

static inline bool GemmaAttnTryFusedGate(const GemmaAttnCtx *x)
{
	const GemmaConfig *c = x->c;
	const bool both_split = x->local_rows <= LM_SKINNY_SPLIT_MAX_OUTPUTS &&
		x->gate_out <= LM_SKINNY_SPLIT_MAX_OUTPUTS;
	const bool both_large = x->local_rows > LM_SKINNY_SPLIT_MAX_OUTPUTS &&
		x->gate_out > LM_SKINNY_SPLIT_MAX_OUTPUTS;
	const bool dual_n_ok = (x->local_rows & 1u) == 0u && (x->gate_out & 1u) == 0u &&
		(c->head_gate == 0u || x->rows <= 128u || x->local_rows < 640u);
	const bool use_mma = (x->prefill_wave || (x->exact == 0u && x->rows > 8u)) &&
		(c->hidden & 63u) == 0u && dual_n_ok;
	const bool decode_small = !x->prefill_wave && (x->rows <= 8u || x->exact != 0u);
	const bool split_ok = decode_small && both_split && x->rows >= 2u;
	const bool h_ok = c->hidden >= 2048u && (c->hidden & 7u) == 0u;
	if ( !x->has_gate ) return false;
	if ( use_mma )
		return GemmaDualDenseMma(x->layer->qkv, x->layer->gate, x->state->normed, x->state->attn_local,
			x->state->gate_logits, x->rows, c->hidden, x->local_rows, x->gate_out, x->stream) == LM_LAUNCH_OK;
	if ( split_ok && h_ok ) return GemmaExactSplitGate(x);
	if ( decode_small && (both_split || both_large) )
	{
		const LmSkinnyDenseTarget t[2] = {
			{ x->layer->qkv, x->state->attn_local, 0, x->local_rows, x->local_rows, 0u, LmScaleTensorNone() },
			{ x->layer->gate, x->state->gate_logits, 0, x->gate_out, x->gate_out, 0u, LmScaleTensorNone() }
		};
		return LmSkinnyDenseMultiC(LM_FMT_BF16, t, 2u, x->state->normed, x->rows, c->hidden, x->stream,
			x->exact, both_split ? 2u : 0u, LM_SKINNY_MULTI_MAX, 0, 0, 0, 0u) == LM_LAUNCH_OK;
	}
	return false;
}

static inline SparkStatus GemmaAttnGatherPriorKv(const GemmaAttnCtx *x, const GemmaPrefillSeqPlan *plan,
	const GemmaPrefillScanCtx *scan, uint32_t a2a_units, uint64_t a2a_stride)
{
	uint16_t *kv_prior = (uint16_t *)x->state->send;
	SparkStatus status;
	if ( plan->total_prior == 0u ) return SPARK_STATUS_OK;
	if ( x->degree == 1u )
	{
		if ( Gemma4Skl2_g4_prior_kv_direct_256((scan->max_seq_prior + 7u) / 8u, x->local_kvh, plan->count,
			0u, 1u, x->stream, x->view, x->step->sequence_of_row, plan, x->kv_first, x->local_kvh, x->kvh,
			x->hd >> 3u, kv_prior) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( Gemma4Skl2_g4_prior_kv_pack_256((scan->max_seq_peer + 7u) / 8u, x->degree, plan->count, 0u, 1u,
		x->stream, x->view, x->step->sequence_of_row, plan, x->rank_heads, x->group, x->local_kvh, x->kvh,
		x->hd >> 3u, a2a_stride, x->state->send) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	status = CudaStageRound(x->base, x->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
		a2a_units, 0u, x->state->send, x->state->received);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( Gemma4Skl2_g4_prior_kv_unpack_256((scan->max_seq_peer + 7u) / 8u, x->degree, plan->count, 0u, 1u,
		x->stream, x->view->shard.degree, x->view->shard.grain, x->state->received, a2a_stride, plan,
		x->local_kvh, x->hd >> 3u, kv_prior) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaLocalPrep(const GemmaAttnCtx *x)
{
	static const uint32_t kPrepLocal[3] = {
		GEMMA4SKL2_g4_attn_prep_store_local_128,
		GEMMA4SKL2_g4_attn_prep_store_local_256,
		GEMMA4SKL2_g4_attn_prep_store_local_512
	};
	const GemmaConfig *c = x->c;
	const void *qn = c->qk_norm_weighted ? x->layer->q_norm : 0;
	const void *kn = c->qk_norm_weighted ? x->layer->k_norm : 0;
	const uint32_t rw = x->full ? GemmaFullRopeWidth(c) : x->hd;
	const uint32_t rp = x->full ? c->full_rope_pairs : 0u;
	const float rs = x->full ? c->full_rope_scale : 1.0f;
	const SparkGpuArg pa[25] = {
		SparkGpuArgP(x->state->attn_gathered), SparkGpuArgP(qn),
		SparkGpuArgP(kn), SparkGpuArgP(x->step->positions),
		SparkGpuArgP(x->step->positions), SparkGpuArgP(x->step->sequence_of_row), SparkGpuArgP(x->inv_freq),
		SparkGpuArgBuf(x->view, 56u, 8u), SparkGpuArgP(x->state->query), SparkGpuArgP(x->state->slot),
		SparkGpuArgU32(x->rows), SparkGpuArgU32(x->heads), SparkGpuArgU32(x->kvh),
		SparkGpuArgU32(c->tp_degree), SparkGpuArgU32(x->local_v), SparkGpuArgU32(x->q_first),
		SparkGpuArgU32(x->rank_heads), SparkGpuArgU32(x->kv_first), SparkGpuArgU32(x->local_kvh),
		SparkGpuArgU32(rw), SparkGpuArgU32(rp), SparkGpuArgF32(c->norm_epsilon),
		SparkGpuArgF32(c->query_multiply), SparkGpuArgF32(rs), SparkGpuArgU32(x->prep_flags)
	};
	SparkGpuError pe;
	CudaStageRowState(x->base, x->layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	pe = Gemma4Skl2LaunchArgs(kPrepLocal[GemmaHdIdx(x->hd)], x->rows, 1u, 1u, 128u, 1u, 0u, x->stream, pa, 25u);
	CudaStageRowState(x->base, x->layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( pe != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaAttnRunLocalPrefill(GemmaAttnCtx *x, const GemmaPrefillSeqPlan *plan,
	const GemmaPrefillScanCtx *scan, uint32_t a2a_units, uint64_t a2a_stride)
{
	const uint64_t buf_cap_bytes = (uint64_t)x->degree * x->state->record_stride * sizeof(float);
	SparkStatus status = GemmaLocalPrep(x);
	if ( status != SPARK_STATUS_OK ) return status;
	status = GemmaAttnGatherPriorKv(x, plan, scan, a2a_units, a2a_stride);
	if ( status != SPARK_STATUS_OK ) return status;
	x->gate_applied = x->has_gate && x->gate_done;
	if ( GemmaLaunchLocalPrefill(x->state, x->step, x->stream, x->full, (uint16_t *)x->state->send,
		x->state->slot, plan, scan->max_seq_rows, x->rank_heads, x->q_first, x->group, x->kv_first,
		x->window, x->gate_applied, buf_cap_bytes) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaShardedPrep(const GemmaAttnCtx *x)
{
	static const uint32_t kPrep[3] = {
		GEMMA4SKL2_g4_attn_prep_store_128,
		GEMMA4SKL2_g4_attn_prep_store_256,
		GEMMA4SKL2_g4_attn_prep_store_512
	};
	const GemmaConfig *c = x->c;
	const uint32_t warps = GM_THREADS / LM_WARP_LANES;
	const SparkGpuArg pa[20] = {
		SparkGpuArgP(x->state->attn_gathered), SparkGpuArgP(c->qk_norm_weighted ? x->layer->q_norm : 0),
		SparkGpuArgP(c->qk_norm_weighted ? x->layer->k_norm : 0), SparkGpuArgP(x->step->positions),
		SparkGpuArgP(x->step->tree != 0u ? x->step->slots : x->step->positions),
		SparkGpuArgP(x->step->sequence_of_row), SparkGpuArgP(x->inv_freq), SparkGpuArgBuf(x->view, 56u, 8u),
		SparkGpuArgP(x->state->query), SparkGpuArgU32(x->rows), SparkGpuArgU32(x->heads),
		SparkGpuArgU32(x->kvh), SparkGpuArgU32(c->tp_degree), SparkGpuArgU32(x->local_v),
		SparkGpuArgU32(x->full ? GemmaFullRopeWidth(c) : x->hd),
		SparkGpuArgU32(x->full ? c->full_rope_pairs : 0u), SparkGpuArgF32(c->norm_epsilon),
		SparkGpuArgF32(c->query_multiply), SparkGpuArgF32(x->full ? c->full_rope_scale : 1.0f),
		SparkGpuArgU32(x->prep_flags)
	};
	SparkGpuError pe;
	CudaStageRowState(x->base, x->layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	pe = Gemma4Skl2LaunchArgs(kPrep[GemmaHdIdx(x->hd)], (x->heads + 2u * x->kvh + warps - 1u) / warps,
		x->rows, 1u, GM_THREADS, 1u, 0u, x->stream, pa, 20u);
	CudaStageRowState(x->base, x->layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	if ( pe != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaShardedFast(const GemmaAttnCtx *x, uint32_t fast_id)
{
	const GemmaConfig *c = x->c;
	const SparkGpuArg da[14] = {
		SparkGpuArgBuf(x->view, 56u, 8u), SparkGpuArgP(x->state->query),
		SparkGpuArgP(x->step->sequence_of_row), SparkGpuArgP(x->step->context_length),
		SparkGpuArgP(x->step->positions), SparkGpuArgF32(c->attention_scale), SparkGpuArgP(x->state->send),
		SparkGpuArgU64(x->stride), SparkGpuArgU32(x->rows), SparkGpuArgU32(x->window),
		SparkGpuArgU32(x->kvh), SparkGpuArgU32(x->heads),
		SparkGpuArgU32(LmGqaShardWidth(x->heads, x->hd, x->degree)),
		SparkGpuArgU32(LmGqaShardRecordFloats(x->heads, x->hd, x->degree))
	};
	if ( Gemma4Skl2LaunchArgs(fast_id, x->rows, x->kvh, 1u, x->group * 32u, 1u, 0u, x->stream, da, 14u)
		!= SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaShardedAttend(const GemmaAttnCtx *x)
{
	const GemmaConfig *c = x->c;
	const uint32_t fast_id = (x->heads % x->kvh == 0u) ? GemmaGqaDecodeId(x->hd, x->group)
		: (uint32_t)GEMMA4SKL2_COUNT;
	const bool row_ok = x->rows >= 16u && x->rows <= 64u && x->rows * x->kvh >= 64u;
	const bool use_fast = fast_id != (uint32_t)GEMMA4SKL2_COUNT && x->exact == 0u &&
		x->step->tree == 0u && row_ok;
	if ( use_fast ) return GemmaShardedFast(x, fast_id);
	if ( LmGqaShardPartialLaunchC(c->page_slots,
		c->page_slots * 2u * x->kvh * x->hd * (uint32_t)sizeof(uint16_t),
		2u * x->kvh * x->hd * (uint32_t)sizeof(uint16_t), x->kvh, x->hd, x->hd, LmKvShardToAnyView(*x->view),
		x->state->query, x->heads, x->step->sequence_of_row, x->step->context_length, x->step->positions,
		c->attention_scale, x->state->send, x->stride, x->rows, x->stream, 0, 0u, 1u, x->window,
		x->step->tree ? x->step->fork_positions : 0, x->step->tree ? x->step->slot_offsets : 0)
		!= SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaAttnRunSharded(const GemmaAttnCtx *x)
{
	SparkStatus status = GemmaShardedPrep(x);
	if ( status != SPARK_STATUS_OK ) return status;
	status = GemmaShardedAttend(x);
	if ( status != SPARK_STATUS_OK ) return status;
	status = CudaStageRound(x->base, x->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL,
		(uint32_t)x->units, 0u, x->state->send, x->state->received);
	if ( status != SPARK_STATUS_OK ) return status;
	if ( LmGqaShardMergeLaunchC(x->hd, x->state->received, x->stride, x->degree, x->heads,
		x->base->tp_rank, x->state->merged, x->rows, x->stream, 0) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaExactGateOut(const GemmaAttnCtx *x)
{
	const GemmaConfig *c = x->c;
	uint32_t kid = (uint32_t)GEMMA4SKL2_g4_exact_gate_out_r8;
	const uint32_t gy = x->rows <= 4u ? 1u : (x->rows + 7u) / 8u;
	const SparkGpuArg a[10] = {
		SparkGpuArgP(x->state->merged), SparkGpuArgP(x->state->gate_logits),
		SparkGpuArgP(x->layer->out), SparkGpuArgP(x->state->partial),
		SparkGpuArgU32(x->rows), SparkGpuArgU32(x->width), SparkGpuArgU32(c->hidden),
		SparkGpuArgU32(x->hd), SparkGpuArgU32(x->gate_out),
		SparkGpuArgU32(c->head_gate != 0u ? 1u : 0u)
	};
	if ( x->rows == 1u ) kid = (uint32_t)GEMMA4SKL2_g4_exact_gate_out_r1;
	else if ( x->rows <= 4u ) kid = (uint32_t)GEMMA4SKL2_g4_exact_gate_out_r4;
	if ( Gemma4Skl2LaunchArgs(kid, (c->hidden + 15u) / 16u, gy, 1u, 128u, 1u, 0u, x->stream, a, 10u)
		!= SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus GemmaAttnGateOut(const GemmaAttnCtx *x)
{
	const GemmaConfig *c = x->c;
	if ( x->has_gate && !x->gate_applied )
	{
		const bool width_ok = x->width >= 256u && x->width <= 1024u && (x->width & 7u) == 0u;
		const bool exact_ok = !x->prefill_wave && (x->rows <= 8u || x->exact != 0u);
		SparkGpuError ge;
		if ( !x->gate_done && GemmaProject(x->layer->gate, x->state->normed, x->state->gate_logits, 0,
			x->rows, c->hidden, x->gate_out, x->step, x->stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( exact_ok && width_ok ) return GemmaExactGateOut(x);
		if ( c->output_gate != 0u )
			ge = Gemma4Skl2_g4_output_gate_round_256(x->rows, 1u, 1u, 0u, 1u, x->stream,
				x->state->merged, x->state->gate_logits, x->width);
		else
			ge = Gemma4Skl2_g4_head_gate_bcast_128(x->rows, 1u, 1u, 0u, 1u, x->stream,
				x->state->merged, x->state->gate_logits, x->width / x->hd, x->hd, x->gate_out);
		if ( ge != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( GemmaProject(x->layer->out, x->state->merged, x->state->partial, 0, x->rows, x->width,
		c->hidden, x->step, x->stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

#endif
