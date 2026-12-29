#pragma once

#include "nemotron_h_setup.h"

static inline bool NemValidStepPtrs(const NemState *s, const SparkStageRunnerStep *step, const NemFrame *f)
{
	if (!s || !step || !f || !step->hidden_bf16) {
		return false;
	}
	return step->positions != 0 && step->context_length != 0 && step->sequence_of_row != 0;
}

static inline bool NemValidStepDims(const NemState *s, const SparkStageRunnerStep *step)
{
	const CudaStageState *b = NemBaseC(s);
	if (step->rows == 0u || step->rows > b->max_rows || step->rows > NEM_MAX_STEP_ROWS) {
		return false;
	}
	if (step->sequences == 0u || step->sequences > b->slots) {
		return false;
	}
	return s->cfg.attn_layers == 0u || b->kv_attached != 0u;
}

static inline SparkStatus NemStepBegin(
	void *model, const SparkStageRunnerStep *step, void *frame_ptr, void *stream_ptr)
{
	NemState *s = (NemState *)model;
	NemFrame *f = (NemFrame *)frame_ptr;
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if (!NemValidStepPtrs(s, step, f) || !NemValidStepDims(s, step)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (CudaStageCheckTreeBeginC(step, s->cfg.mamba_layers > 0u, s->ssm_snapshots) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	if (s->cfg.use_rope != 0u && s->rope_uploaded == 0u) {
		const size_t rb = (size_t)(s->cfg.rotary_dim / 2u) * sizeof(float);
		if (SparkGpuMemcpyAsync(
				s->inv_freq, s->h_inv_freq, rb, SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		s->rope_uploaded = 1u;
	}
	f->step = step;
	const size_t hb = (size_t)((uint64_t)step->rows * s->cfg.hidden * sizeof(uint16_t));
	if (SparkGpuMemcpyAsync(
			s->hidden_bf16, step->hidden_bf16, hb, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemStepLayer(void *model, void *frame_ptr, uint32_t layer, void *stream_ptr)
{
	NemState *s = (NemState *)model;
	const SparkStageRunnerStep *step = ((NemFrame *)frame_ptr)->step;
	const NemLayer *L = &s->layers[layer];
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	const uint32_t rows = step->rows, H = s->cfg.hidden, elems = rows * H;
	if (NemotronHSkl2_nem_rmsnorm_256(
			rows, 1u, 1u, 0u, 1u, stream, s->hidden_bf16, L->norm,
			s->norm_bf16, rows, H, s->cfg.eps) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	SparkStatus st = SPARK_STATUS_OK;
	if (L->block_type == NEM_BLK_MAMBA) {
		st = NemRunMamba(s, L, step, stream);
	} else if (L->block_type == NEM_BLK_ATTN) {
		const NemAttnCall ac = {
			&s->kv_views[L->type_index],
			step->sequence_of_row,
			step->context_length,
			step->positions,
			step->tree != 0u ? step->slots : step->positions,
			step->tree != 0u ? step->fork_positions : 0,
			step->tree != 0u ? step->slot_offsets : 0,
			rows,
			step->multiprocessors,
		};
		st = NemRunAttn(s, L, &ac, stream);
	} else if (L->block_type == NEM_BLK_MLP) {
		st = NemRunDenseMlp(s, L, rows, step->multiprocessors, stream);
	} else {
		st = NemRunMoe(s, L, rows, step->multiprocessors, stream);
	}
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	if (NemotronHSkl2_nem_add_bf16_256(
			(elems + 255u) / 256u, 1u, 1u, 0u, 1u, stream,
			s->hidden_bf16, s->proj_bf16, elems) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemScatterSlotAnchors(
	NemState *s, const uint16_t *src_bf16, const uint32_t *row_seq, uint32_t rows, SparkGpuStream stream)
{
	uint8_t seen[NEM_MAX_SLOTS];
	const uint32_t slots = NemBaseC(s)->slots;
	const uint32_t H = s->cfg.hidden;
	const size_t row_b = (size_t)H * sizeof(uint16_t);
	memset(seen, 0, sizeof(seen));
	for (uint32_t rev = rows; rev > 0u; --rev) {
		const uint32_t r = rev - 1u;
		const uint32_t sl = row_seq[r];
		if (sl >= slots || sl >= NEM_MAX_SLOTS || seen[sl] != 0u) {
			continue;
		}
		seen[sl] = 1u;
		if (SparkGpuMemcpyAsync(
				s->mtp_slot_anchor_bf16 + (uint64_t)sl * H,
				src_bf16 + (uint64_t)r * H,
				row_b, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS) {
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		s->mtp_slot_valid[sl] = 1u;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemFlushPendingAnchors(NemState *s, SparkGpuStream stream)
{
	const uint32_t n = s->mtp_anchor_pending;
	if (n == 0u) {
		return SPARK_STATUS_OK;
	}
	if (SparkGpuMemcpyAsync(
			s->h_mtp_row_seq, s->mtp_anchor_seq_u32, (size_t)n * sizeof(uint32_t),
			SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS ||
		SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	s->mtp_anchor_pending = 0u;
	return NemScatterSlotAnchors(s, s->mtp_anchor_bf16, s->h_mtp_row_seq, n, stream);
}

static inline SparkStatus NemStepEnd(void *model, void *frame_ptr, SparkStatus status, void *stream_ptr)
{
	NemState *s = (NemState *)model;
	const SparkStageRunnerStep *step = ((NemFrame *)frame_ptr)->step;
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	if (s->cfg.mtp_layers > 0u) {
		s->mtp_anchor_rows = step->rows;
		if (step->host_sequence_of_row != 0) {
			s->mtp_anchor_pending = 0u;
			status = NemScatterSlotAnchors(
				s, s->hidden_bf16, step->host_sequence_of_row, step->rows, stream);
			if (status != SPARK_STATUS_OK) {
				return status;
			}
		} else {
			const size_t hb = (size_t)((uint64_t)step->rows * s->cfg.hidden * sizeof(uint16_t));
			const size_t sb = (size_t)step->rows * sizeof(uint32_t);
			if (SparkGpuMemcpyAsync(s->mtp_anchor_bf16, s->hidden_bf16, hb,
					SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
				SparkGpuMemcpyAsync(s->mtp_anchor_seq_u32, step->sequence_of_row, sb,
					SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS) {
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			s->mtp_anchor_pending = step->rows;
		}
	}
	if (NemotronHSkl2_nem_rmsnorm_256(
			step->rows, 1u, 1u, 0u, 1u, stream, s->hidden_bf16, s->norm_f,
			step->hidden_bf16, step->rows, s->cfg.hidden, s->cfg.eps) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return CudaStageLaunched();
}

static inline SparkStatus NemStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *stream_ptr)
{
	NemFrame frame;
	const NemState *s = (const NemState *)model;
	SparkStatus st = NemStepBegin(model, step, &frame, stream_ptr);
	for (uint32_t l = 0u; st == SPARK_STATUS_OK && l < s->cfg.layers; ++l) {
		st = NemStepLayer(model, &frame, l, stream_ptr);
	}
	return NemStepEnd(model, &frame, st, stream_ptr);
}

static inline SparkStatus NemReplayMambaLayer(
	NemState *s, const NemLayer *L, const SparkStageRunnerStep *step,
	const uint32_t *kept, SparkGpuStream stream)
{
	const NemConfig *c = &s->cfg;
	const CudaStageState *b = NemBaseC(s);
	const uint32_t m_idx = L->type_index;
	const uint64_t c_stride = (uint64_t)b->slots * c->local_conv_dim * c->conv_kernel;
	const uint64_t s_stride = (uint64_t)b->slots * c->local_mamba_heads * c->mamba_head_dim * c->ssm_state_size;
	const uint16_t *rep_p = s->replay_proj + (uint64_t)m_idx * NEM_VERIFY_ROWS * c->local_proj_dim;
	if (NemotronHSkl2_nem_mamba_conv1d_step(
			(c->local_conv_dim + 255u) / 256u, step->sequences, 1u, 0u, 1u, stream,
			rep_p, L->conv_w, L->conv_b, s->conv_state + (uint64_t)m_idx * c_stride, s->mamba_xbc_bf16,
			step->sequence_of_row, step->sequence_row_begin, step->sequence_row_indices, kept,
			(const uint32_t *)0, (const uint32_t *)0, (uint16_t *)0,
			step->sequences, c->local_conv_dim, c->local_proj_dim, c->local_d_inner, 1u) != SPARK_GPU_SUCCESS ||
		NemotronHSkl2_nem_mamba_ssm_scan(
			c->local_mamba_heads, step->sequences, 1u, 0u, 1u, stream,
			s->mamba_xbc_bf16, rep_p, L->a_log, L->d_skip, L->dt_bias,
			s->ssm_state + (uint64_t)m_idx * s_stride, (float *)0,
			step->sequence_of_row, step->sequence_row_begin, step->sequence_row_indices, kept,
			(const uint32_t *)0, (const uint32_t *)0, (float *)0,
			step->sequences, c->local_mamba_heads, c->mamba_head_dim, c->ssm_state_size,
			c->local_groups, c->local_conv_dim, c->local_proj_dim, c->local_d_inner + c->local_conv_dim,
			1u, c->dt_min, c->dt_max) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemKeepRows(
	void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_ptr)
{
	NemState *s = (NemState *)model;
	const NemConfig *c = &s->cfg;
	const CudaStageState *b = NemBaseC(s);
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	const SparkStatus st = CudaStageKeepRowsCheck(b, step, kept);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	if (step->rows > NEM_VERIFY_ROWS) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	for (uint32_t l = 0u; l < c->layers; ++l) {
		if (s->layers[l].block_type != NEM_BLK_MAMBA) {
			continue;
		}
		if (NemReplayMambaLayer(s, &s->layers[l], step, kept, stream) != SPARK_STATUS_OK) {
			return SPARK_STATUS_INTERNAL_ERROR;
		}
	}
	if (step->tree != 0u && c->attn_layers > 0u) {
		return CudaStageKeepMoveViewsC(
			NEM_PAGE_SLOTS, s->kv_page_bytes, s->kv_slot_bytes, b, s->kv_views,
			c->attn_layers, 2u * c->kv_width, NEM_VERIFY_ROWS, step, kept, stream, false);
	}
	return CudaStageLaunched();
}

static inline SparkStatus NemUploadMtpTable(NemState *s, SparkGpuStream stream)
{
	uint32_t chunk[256];
	const uint32_t total = NemBaseC(s)->slots * (NEM_MTP_KV_WINDOW / NEM_PAGE_SLOTS);
	if (s->mtp_pt_uploaded != 0u || s->mtp_attn_count == 0u) {
		return SPARK_STATUS_OK;
	}
	for (uint32_t base = 0u; base < total; base += 256u) {
		const uint32_t n = total - base < 256u ? total - base : 256u;
		for (uint32_t i = 0u; i < n; ++i) {
			chunk[i] = base + i;
		}
		if (SparkGpuMemcpyAsync(
				s->mtp_kv_pt + base, chunk, (size_t)n * sizeof(uint32_t),
				SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	}
	if (SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	s->mtp_pt_uploaded = 1u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemMtpDispatchSub(
	NemState *s, const NemMtpSub *sub, uint32_t sms, SparkGpuStream stream)
{
	const NemLayer *L = &sub->blk;
	if (L->block_type == NEM_BLK_ATTN) {
		const NemAttnCall ac = {
			&s->mtp_kv_views[sub->attn_slot],
			s->mtp_seq_u32, s->mtp_ctx_u32, s->mtp_pos_u32, s->mtp_store_u32,
			0, 0, 1u, sms,
		};
		return NemRunAttn(s, L, &ac, stream);
	}
	if (L->block_type == NEM_BLK_MLP) {
		return NemRunDenseMlp(s, L, 1u, sms, stream);
	}
	if (L->block_type == NEM_BLK_MOE) {
		return NemRunMoe(s, L, 1u, sms, stream);
	}
	SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
}

static inline SparkStatus NemMtpRunSublayers(
	NemState *s, uint32_t base_sub, uint32_t sms, SparkGpuStream stream)
{
	const NemConfig *c = &s->cfg;
	for (uint32_t j = 0u; j < c->mtp_sublayers; ++j) {
		const NemMtpSub *sub = &s->mtp[base_sub + j];
		if (NemotronHSkl2_nem_rmsnorm_256(
				1u, 1u, 1u, 0u, 1u, stream, s->mtp_h_bf16, sub->blk.norm,
				s->norm_bf16, 1u, c->hidden, c->eps) != SPARK_GPU_SUCCESS) {
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		const SparkStatus bst = NemMtpDispatchSub(s, sub, sms, stream);
		if (bst != SPARK_STATUS_OK) {
			return bst;
		}
		if (NemotronHSkl2_nem_add_bf16_256(
				(c->hidden + 255u) / 256u, 1u, 1u, 0u, 1u, stream,
				s->mtp_h_bf16, s->proj_bf16, c->hidden) != SPARK_GPU_SUCCESS) {
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemMtpArgmaxReduce(NemState *s, uint32_t sms, SparkGpuStream stream)
{
	const NemConfig *c = &s->cfg;
	const CudaStageState *b = NemBaseC(s);
	const uint32_t vocab_off = b->tp_rank * c->local_vocab;
	const NemLinCall head_c = { s->norm_bf16, 0, s->mtp_logits_f32, 1u, c->hidden, c->local_vocab, sms };
	if (NemRunLinear(&s->lm_head, &head_c, stream) != SPARK_STATUS_OK ||
		NemotronHSkl2_nem_argmax_f32_256(
			1u, 1u, 1u, 0u, 1u, stream, s->mtp_logits_f32, s->mtp_tok_u32,
			s->mtp_val_f32, 1u, c->local_vocab, vocab_off) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if (NEM_TP <= 1u) {
		return SPARK_STATUS_OK;
	}
	if (HEAD_SKL2_LAUNCH(
			1u, HEADSKL2_stage_maxloc_pack_pdl_f32_u32, 1u, 1u, 256u, 0u, stream,
			SG_P(s->mtp_val_f32), SG_P(s->mtp_tok_u32), SG_P(s->mtp_maxloc_u64), SG_U32(1u)) != SPARK_GPU_SUCCESS ||
		CudaStageRound(
			b, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_MAX_U64,
			1u, 0u, s->mtp_maxloc_u64, s->mtp_maxloc_u64) != SPARK_STATUS_OK ||
		HEAD_SKL2_LAUNCH(
			1u, HEADSKL2_stage_maxloc_unpack_pdl_u64, 1u, 1u, 256u, 0u, stream,
			SG_P(s->mtp_maxloc_u64), SG_P(s->mtp_tok_u32), SG_P(s->mtp_val_f32), SG_U32(1u)) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemMtpUploadStepMeta(NemState *s, uint32_t seq_slot, SparkGpuStream stream)
{
	if (SparkGpuMemcpyAsync(
			s->mtp_tok_u32, &s->h_mtp_tok, sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpyAsync(
			s->mtp_pos_u32, &s->h_mtp_pos, sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if (SparkGpuMemcpyAsync(
			s->mtp_store_u32, &s->h_mtp_store, sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpyAsync(
			s->mtp_ctx_u32 + seq_slot, &s->h_mtp_ctx, sizeof(uint32_t),
			SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemMtpStepOne(
	NemState *s, const SparkNemotronHMtpDraftRequest *req, const uint16_t *prev_h,
	uint32_t m, SparkGpuStream stream)
{
	const NemConfig *c = &s->cfg;
	const CudaStageState *b = NemBaseC(s);
	const uint32_t vocab_off = b->tp_rank * c->local_vocab;
	const uint32_t m_phys = c->mtp_use_repeated != 0u ? 0u : m;
	const uint32_t base_sub = m_phys * c->mtp_sublayers;
	const NemMtpSub *first = &s->mtp[base_sub];
	const NemMtpSub *last = &s->mtp[base_sub + c->mtp_sublayers - 1u];
	const uint16_t *fn_w = last->final_norm != 0 ? last->final_norm : s->norm_f;
	if (NemMtpUploadStepMeta(s, req->sequence_slot, stream) != SPARK_STATUS_OK) {
		return SPARK_STATUS_INTERNAL_ERROR;
	}
	const NemLinCall eh_c = { s->mtp_eh_bf16, s->mtp_h_bf16, 0, 1u, 2u * c->hidden, c->hidden, req->multiprocessors };
	if (NemotronHSkl2_nem_embed_gather_256(
			1u, 1u, 1u, 0u, 1u, stream, s->embed_tokens, s->mtp_tok_u32,
			s->mtp_emb_bf16, 1u, c->hidden, vocab_off, c->local_vocab) != SPARK_GPU_SUCCESS ||
		NemMaybeAllReduce(b, s->mtp_emb_bf16, 1u, stream) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if (NemotronHSkl2_nem_mtp_fuse_256(
			1u, 1u, 1u, 0u, 1u, stream, s->mtp_emb_bf16, prev_h, first->enorm, first->hnorm,
			s->mtp_eh_bf16, 1u, c->hidden, c->eps) != SPARK_GPU_SUCCESS ||
		NemRunLinear(&first->eh_proj, &eh_c, stream) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	SparkStatus st = NemMtpRunSublayers(s, base_sub, req->multiprocessors, stream);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	if (NemotronHSkl2_nem_rmsnorm_256(
			1u, 1u, 1u, 0u, 1u, stream, s->mtp_h_bf16, fn_w,
			s->norm_bf16, 1u, c->hidden, c->eps) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return NemMtpArgmaxReduce(s, req->multiprocessors, stream);
}

static inline SparkStatus NemMtpReadStepOut(
	NemState *s, SparkNemotronHMtpDraftResult *out, uint32_t m, SparkGpuStream stream)
{
	if (SparkGpuMemcpyAsync(
			&out->draft_tokens[m], s->mtp_tok_u32, sizeof(uint32_t),
			SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpyAsync(
			&out->draft_scores[m], s->mtp_val_f32, sizeof(float),
			SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS ||
		SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS) {
		(void)SparkGpuStreamSynchronize(stream);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if (out->draft_tokens[m] >= s->cfg.vocab) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	out->drafted_count = m + 1u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemMtpPrepareDraft(
	NemState *s, const SparkNemotronHMtpDraftRequest *req,
	SparkGpuStream stream, const uint16_t **anchor_out)
{
	const NemConfig *c = &s->cfg;
	if (NemUploadMtpTable(s, stream) != SPARK_STATUS_OK || NemFlushPendingAnchors(s, stream) != SPARK_STATUS_OK) {
		return SPARK_STATUS_IO_ERROR;
	}
	if (req->anchor_hidden_bf16 == 0 && s->mtp_slot_valid[req->sequence_slot] == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*anchor_out = req->anchor_hidden_bf16 != 0
		? req->anchor_hidden_bf16
		: (s->mtp_slot_anchor_bf16 + (uint64_t)req->sequence_slot * c->hidden);
	s->h_mtp_seq = req->sequence_slot;
	if (SparkGpuMemcpyAsync(
			s->mtp_seq_u32, &s->h_mtp_seq, sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemMtpCheckDraftReq(
	const NemState *s, const SparkNemotronHMtpDraftRequest *req, const SparkNemotronHMtpDraftResult *out)
{
	if (!s || !req || !out) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	const NemConfig *c = &s->cfg;
	if (c->mtp_layers == 0u || req->sequence_slot >= NemBaseC(s)->slots || req->anchor_token >= c->vocab) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemMtpDraftImpl(
	void *model, const SparkNemotronHMtpDraftRequest *req, SparkNemotronHMtpDraftResult *out, void *stream_ptr)
{
	NemState *s = (NemState *)model;
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	SparkStatus st = NemMtpCheckDraftReq(s, req, out);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	memset(out, 0, sizeof(*out));
	const NemConfig *c = &s->cfg;
	const uint32_t max_d = c->mtp_use_repeated != 0u ? NEM_MAX_MTP_DEPTH : c->mtp_layers;
	const uint32_t count = req->draft_count < max_d ? req->draft_count : max_d;
	if ( count == 0u ) return SPARK_STATUS_OK;
	if (req->anchor_position >= UINT32_MAX - count) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	const uint16_t *prev_h = 0;
	st = NemMtpPrepareDraft(s, req, stream, &prev_h);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	uint32_t cur_tok = req->anchor_token, cur_pos = req->anchor_position;
	for (uint32_t m = 0u; m < count; ++m) {
		s->h_mtp_tok = cur_tok;
		s->h_mtp_pos = cur_pos;
		s->h_mtp_store = cur_pos % NEM_MTP_KV_WINDOW;
		s->h_mtp_ctx = cur_pos < NEM_MTP_KV_WINDOW ? (cur_pos + 1u) : NEM_MTP_KV_WINDOW;
		st = NemMtpStepOne(s, req, prev_h, m, stream);
		if (st != SPARK_STATUS_OK) {
			(void)SparkGpuStreamSynchronize(stream);
			return st;
		}
		st = NemMtpReadStepOut(s, out, m, stream);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
		cur_tok = out->draft_tokens[m];
		cur_pos += 1u;
		prev_h = s->mtp_h_bf16;
	}
	out->next_position = cur_pos;
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemMtpVerifyCheckArgs(
	const NemState *s, const SparkNemotronHMtpVerifyRequest *req, const SparkNemotronHMtpVerifyResult *out)
{
	if (!s || !req || !out) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (!req->draft_tokens || !req->target_tokens) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	const NemConfig *c = &s->cfg;
	if (c->mtp_layers == 0u || req->sequence_slot >= NemBaseC(s)->slots) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	const uint32_t max_d = c->mtp_use_repeated != 0u ? NEM_MAX_MTP_DEPTH : c->mtp_layers;
	if (req->draft_count == 0u || req->draft_count > max_d || req->target_count <= req->draft_count) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (req->anchor_position > UINT32_MAX - req->draft_count - 1u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemMtpVerifyImpl(
	void *model, const SparkNemotronHMtpVerifyRequest *req, SparkNemotronHMtpVerifyResult *out)
{
	const NemState *s = (const NemState *)model;
	SparkStatus st = NemMtpVerifyCheckArgs(s, req, out);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	const uint32_t vocab = s->cfg.vocab;
	for (uint32_t i = 0u; i < req->draft_count; ++i) {
		if (req->draft_tokens[i] >= vocab || req->target_tokens[i] >= vocab) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
	}
	uint32_t accepted = 0u;
	while (accepted < req->draft_count && req->draft_tokens[accepted] == req->target_tokens[accepted]) {
		++accepted;
	}
	if (req->target_tokens[accepted] >= vocab) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	out->accepted_count = accepted;
	out->bonus_token = req->target_tokens[accepted];
	out->next_position = (uint64_t)req->anchor_position + accepted + 1u;
	out->all_accepted = accepted == req->draft_count ? 1u : 0u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemClearMtpSlotMeta(NemState *s, uint32_t seq_slot, SparkGpuStream stream)
{
	s->mtp_slot_valid[seq_slot] = 0u;
	if (s->mtp_slot_anchor_bf16 != 0) {
		const size_t hb = (size_t)s->cfg.hidden * sizeof(uint16_t);
		if (SparkGpuMemsetAsync(
				s->mtp_slot_anchor_bf16 + (uint64_t)seq_slot * s->cfg.hidden, 0, hb, stream) != SPARK_GPU_SUCCESS) {
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	if (s->mtp_ctx_u32 != 0 &&
		SparkGpuMemsetAsync(s->mtp_ctx_u32 + seq_slot, 0, sizeof(uint32_t), stream) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemMtpResetImpl(void *model, uint32_t seq_slot, void *stream_ptr)
{
	NemState *s = (NemState *)model;
	if (!s || seq_slot >= NemBaseC(s)->slots || seq_slot >= NEM_MAX_SLOTS) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if (NemClearMtpSlotMeta(s, seq_slot, stream) != SPARK_STATUS_OK) {
		return SPARK_STATUS_INTERNAL_ERROR;
	}
	const CudaStageState *b = NemBaseC(s);
	if (s->mtp_attn_count == 0u || !s->mtp_kv_pool) {
		return SPARK_STATUS_OK;
	}
	const uint64_t slot_bytes = (uint64_t)NEM_MTP_KV_WINDOW * s->kv_slot_bytes;
	const uint64_t layer_bytes = (uint64_t)b->slots * slot_bytes;
	for (uint32_t a = 0u; a < s->mtp_attn_count; ++a) {
		uint8_t *dst = (uint8_t *)s->mtp_kv_pool + (uint64_t)a * layer_bytes + (uint64_t)seq_slot * slot_bytes;
		if (SparkGpuMemsetAsync(dst, 0, (size_t)slot_bytes, stream) != SPARK_GPU_SUCCESS) {
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemResetSlot(void *model, uint32_t slot, SparkDeviceQueue *stream)
{
	SparkStatus st = SparkGpuStageResetSlot(model, slot, stream);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	return NemMtpResetImpl(model, slot, stream);
}
