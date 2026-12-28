#ifndef SPARKPIPE_INFERENCE_RUNNER_DEVICE_LAYERS_ATTN_H
#define SPARKPIPE_INFERENCE_RUNNER_DEVICE_LAYERS_ATTN_H

static uint32_t AttnValOff(const SparkDeviceAttentionShape *s)
{
	return SparkDeviceAttentionKeyOff(s) + (s->key_is_value ? 0u : SparkDeviceAttentionKvWidth(s));
}

typedef struct AttnRopeSpec
{
	uint32_t heads, dim, off, hstride, rot, weighted, plain;
	float mul;
} AttnRopeSpec;

static void AttnRopeFill(const SparkDeviceAttentionShape *s, SparkHeadRopeParams *p, const AttnRopeSpec *r)
{
	const uint32_t pairs = s->rope_pairs ? s->rope_pairs : s->rope_dimension / 2u;
	*p = (SparkHeadRopeParams){
		.heads = r->heads, .head_dimension = r->dim, .input_stride = SparkDeviceAttentionFusedWidth(s),
		.input_offset = r->off, .input_head_stride = r->hstride, .output_stride = r->heads * r->dim,
		.plain = r->plain, .rope_dimension = r->rot ? s->rope_dimension : 0u, .epsilon = s->epsilon,
		.has_weight = r->weighted, .round_first = s->norm_round_first, .rope_rounding = s->rope_rounding,
		.multiply = r->mul, .scale = s->rope_scale != 0.0f ? s->rope_scale : 1.0f
	};
	if (!r->rot)
		return;
	if (s->yarn_factor > 1.0f)
	{
		const SparkRopePlanDomain yarn = {(float)s->rope_theta, s->yarn_factor, s->yarn_original,
			s->yarn_beta_fast, s->yarn_beta_slow, p->scale, s->rope_dimension};
		SparkRopePlanBuildYarnInvFrequency(&yarn, p->inverse_frequency);
		return;
	}
	for (uint32_t i = 0u; i < pairs && i < SPARK_KERNEL_ROPE_PAIRS; i++)
		p->inverse_frequency[i] = (float)(1.0 / pow(s->rope_theta, (double)(2u * i) / (double)s->rope_dimension));
}

void SparkDeviceAttentionRopePrepare(const SparkDeviceAttentionShape *s, SparkDeviceAttentionRope *rope)
{
	const uint32_t qhs = (s->output_gate && !s->gate_projection ? 2u : 1u) * s->head_dimension;
	const uint32_t wt = !s->qk_weightless && !s->qk_plain, vd = SparkDeviceAttentionValDim(s);
	const AttnRopeSpec q = {s->heads, s->head_dimension, 0u, qhs, 1u, wt, s->qk_plain, s->query_multiply};
	const AttnRopeSpec k = {s->kv_heads, s->head_dimension, SparkDeviceAttentionKeyOff(s),
		s->head_dimension, 1u, wt, s->qk_plain, 0.0f};
	const AttnRopeSpec v = {s->kv_heads, vd, AttnValOff(s), vd, 0u, 0u, !s->value_norm, s->value_scale};
	AttnRopeFill(s, &rope->query, &q);
	AttnRopeFill(s, &rope->key, &k);
	AttnRopeFill(s, &rope->value, &v);
}

static uint32_t AttnBindGeomOk(const SparkDeviceStage *st, const SparkDeviceAttentionShape *s)
{
	const uint32_t pairs = s->rope_pairs ? s->rope_pairs : s->rope_dimension / 2u;
	if ((s->rope_dimension & 1u) || s->rope_dimension > s->head_dimension)
		return 0u;
	if (pairs > s->rope_dimension / 2u || pairs > SPARK_KERNEL_ROPE_PAIRS)
		return 0u;
	if (s->key_is_value && (!s->value_norm || s->value_dimension))
		return 0u;
	const uint64_t kv_cap = 2ULL * st->shape->kv_heads * st->shape->kv_head_dimension;
	return 1ULL * s->kv_heads * (s->head_dimension + SparkDeviceAttentionValDim(s)) <= kv_cap;
}

static SparkStatus LayerAttnBind(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	(void)q;
	const SparkDeviceAttentionShape *s = c->shape;
	SparkDeviceAttentionWeights *b = c->out;
	const uint64_t hid = st->shape->hidden;
	const uint32_t deg = st->tp_degree, fused = SparkDeviceAttentionFusedWidth(s);
	const char *pfx = s->tensor_prefix ? s->tensor_prefix : "attn";
	char nm[64];
	if (!AttnBindGeomOk(st, s))
		return SparkDeviceStageRefuse(st, SPARK_STATUS_UNSUPPORTED, "invalid device attention rope or KV slot");
	if (fused % deg != 0u || s->heads % deg != 0u)
		return SparkDeviceStageRefuse(st, SPARK_STATUS_UNSUPPORTED, "attention heads/fused width must divide TP");
	SparkStatus status = SPARK_STATUS_OK;
	snprintf(nm, sizeof(nm), "%s_qkv", pfx);
	LBW(nm, fused / deg, hid, &b->qkv);
	snprintf(nm, sizeof(nm), "%s_out", pfx);
	LBW(nm, hid, SparkDeviceAttentionOutputWidth(s) / deg, &b->out);
	snprintf(nm, sizeof(nm), "%s_gate", pfx);
	if (s->gate_projection)
		LBW(nm, SparkDeviceAttentionQueryWidth(s) / deg, hid, &b->gate);
	if (s->head_gate)
		LBW(nm, SparkDeviceAttentionHeadGateRows(s, deg), hid, &b->gate);
	if (!s->qk_weightless && !s->qk_plain)
	{
		SparkNamedPackEntry e;
		snprintf(nm, sizeof(nm), "layers.%u.%s_q_norm", c->u[0], pfx);
		const int32_t fb = SparkNamedPackEntryLoad(&st->pack, nm, &e) != SPARK_STATUS_OK;
		snprintf(nm, sizeof(nm), "%s_q_norm", pfx);
		LBT(fb ? "q_norm" : nm, "f32", 4ULL * s->head_dimension, &b->q_norm);
		snprintf(nm, sizeof(nm), "%s_k_norm", pfx);
		LBT(fb ? "k_norm" : nm, "f32", 4ULL * s->head_dimension, &b->k_norm);
	}
	if (s->sinks)
		LBT("sinks", "f32", 4ULL * s->heads, &b->sinks);
	LAY_OK(SparkDeviceStageNoteKvRead(st, s->window,
		2ULL * (SparkDeviceAttentionKvWidth(s) + SparkDeviceAttentionValueWidth(s))));
	return status;
}

static SparkStatus AttnPostGate(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkAttentionParams *a,
	const SparkLayerCall *c, SparkTensor g_in)
{
	const SparkDeviceAttentionShape *s = c->shape;
	const SparkDeviceAttentionWeights *w = c->weights;
	const SparkDeviceAttentionScratch *sc = c->scratch;
	SparkStatus status = SPARK_STATUS_OK;
	if (w->gate_bias.bytes && s->output_gate)
	{
		const uint32_t act = s->output_gate == SPARK_ATTENTION_GATE_SIGMOID_BF16
			? SPARK_HEAD_GATE_SIGMOID_BF16 : SPARK_HEAD_GATE_SIGMOID;
		const SparkHeadGateParams bg = {.rows = a->rows, .heads = a->heads,
			.head_dimension = SparkDeviceAttentionValDim(s), .gate_stride = a->gate_stride,
			.gate_head_stride = a->gate_head_stride, .gate_offset = a->gate_offset, .activation = act};
		status = SparkOpsHeadGateBiased(st->ops, q, sc->gated, g_in, &w->gate_bias, &bg);
	}
	if (status == SPARK_STATUS_OK && s->head_gate)
	{
		const uint32_t gr = SparkDeviceAttentionHeadGateRows(s, st->tp_degree);
		const SparkHeadGateParams hg = {.rows = a->rows, .heads = a->heads,
			.head_dimension = SparkDeviceAttentionValDim(s), .gate_stride = gr};
		status = LPROJ(st, q, c->t[0], sc->gate, &w->gate, a->rows, st->shape->hidden, gr);
		LAY_OK(SparkOpsHeadGate(st->ops, q, sc->gated, sc->gate, &hg));
	}
	return status;
}

static SparkStatus AttnQkvRope(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c, uint32_t sep_v)
{
	const SparkDeviceAttentionShape *s = c->shape;
	const SparkDeviceAttentionRope *rp = c->rope;
	const SparkDeviceAttentionWeights *w = c->weights;
	const SparkDeviceAttentionScratch *sc = c->scratch;
	const uint32_t hid = st->shape->hidden, rows = c->step->rows, deg = st->tp_degree;
	const uint32_t fused = SparkDeviceAttentionFusedWidth(s);
	SparkStatus status;
	if (deg > 1u)
	{
		status = LPROJ(st, q, c->t[0], sc->qkv_local, &w->qkv, rows, hid, fused / deg);
		LAY_OK(SparkDeviceStageGatherRows(st, q, sc->qkv_local, sc->qkv_gathered, sc->qkv, rows, fused / deg));
	}
	else
		status = LPROJ(st, q, c->t[0], sc->qkv, &w->qkv, rows, hid, fused);
	if (s->gate_projection)
		LAY_OK(LPROJ(st, q, c->t[0], sc->gate, &w->gate, rows, hid, SparkDeviceAttentionQueryWidth(s) / deg));
	SparkHeadRopeParams qr = rp->query, kr = rp->key, vr = rp->value;
	qr.rows = kr.rows = vr.rows = rows;
	LAY_OK(SparkOpsHeadRmsNormRope(st->ops, q, sc->qkv, w->q_norm, c->step->positions, sc->query, &qr));
	LAY_OK(SparkOpsHeadRmsNormRope(st->ops, q, sc->qkv, w->k_norm, c->step->positions, sc->key, &kr));
	if (sep_v)
		LAY_OK(SparkOpsHeadRmsNormRope(st->ops, q, sc->qkv, w->k_norm, c->step->positions, sc->value, &vr));
	return status;
}

static SparkStatus AttnQkvAndStore(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c,
	SparkOpsPaged *pg)
{
	const SparkDeviceAttentionShape *s = c->shape;
	const SparkDeviceAttentionScratch *sc = c->scratch;
	const uint32_t sep_v = s->value_norm || s->value_scale != 0.0f;
	SparkStatus status = AttnQkvRope(st, q, c, sep_v);
	*pg = SparkDeviceStagePaged(st, c->step, c->u[0]);
	pg->kv_heads = s->kv_heads;
	const SparkKvParams store = {.rows = c->step->rows, .kv_heads = s->kv_heads, .head_dimension = s->head_dimension,
		.value_dimension = s->value_dimension, .page_slots = SPARK_DEVICE_RUNNER_PAGE_SLOTS,
		.pages_per_sequence = st->pages_per_sequence, .key_stride = SparkDeviceAttentionKvWidth(s),
		.value_stride = sep_v ? SparkDeviceAttentionValueWidth(s) : SparkDeviceAttentionFusedWidth(s),
		.value_offset = sep_v ? 0u : AttnValOff(s), .pool_pages = st->pool_pages};
	LAY_OK(SparkOpsKvStore(st->ops, q, pg, sc->key, sep_v ? sc->value : sc->qkv, &store));
	return status;
}

static SparkAttentionParams AttnBuildParams(const SparkDeviceStage *st, const SparkDeviceAttentionShape *s,
	const SparkDeviceAttentionWeights *w, uint32_t rows)
{
	const uint32_t deg = st->tp_degree, q_w = SparkDeviceAttentionQueryWidth(s);
	const uint32_t lh = s->heads / deg, fh = st->tp_rank * lh, ghs = (s->gate_projection ? 1u : 2u) * s->head_dimension;
	return (SparkAttentionParams){.rows = rows, .heads = lh, .first_head = fh, .group = s->heads / s->kv_heads,
		.kv_heads = s->kv_heads, .head_dimension = s->head_dimension, .value_dimension = s->value_dimension,
		.has_sinks = s->sinks, .page_slots = SPARK_DEVICE_RUNNER_PAGE_SLOTS,
		.pages_per_sequence = st->pages_per_sequence, .pool_pages = st->pool_pages, .query_stride = q_w,
		.gate_stride = s->gate_projection ? q_w / deg : SparkDeviceAttentionFusedWidth(s), .gate_head_stride = ghs,
		.gate_offset = s->gate_projection ? 0u : s->head_dimension + fh * ghs,
		.output_stride = SparkDeviceAttentionOutputWidth(s) / deg, .scale = s->scale, .row_exact = st->step_exact,
		.window = s->window, .output_gate = w->gate_bias.bytes ? 0u : s->output_gate};
}

static SparkStatus LayerAttnRun(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const SparkDeviceAttentionShape *s = c->shape;
	const SparkDeviceAttentionWeights *w = c->weights;
	const SparkDeviceAttentionScratch *sc = c->scratch;
	const SparkDeviceAttentionSelection *sel = c->extra;
	const uint32_t rows = c->step->rows, lh = s->heads / st->tp_degree, fh = st->tp_rank * lh;
	const SparkAttentionParams att = AttnBuildParams(st, s, w, rows);
	const uint32_t hout = att.output_stride;
	SparkOpsPaged pg;
	SparkStatus status = AttnQkvAndStore(st, q, c, &pg);
	const SparkTensor sk = SparkTensorSlice(w->sinks, 4ULL * fh, 4ULL * lh);
	const SparkTensor *sk_p = s->sinks ? &sk : 0;
	const uint64_t qoff = 2ULL * fh * s->head_dimension;
	const SparkTensor qs = SparkTensorSlice(sc->query, qoff, sc->query.bytes - qoff);
	const SparkTensor gin = s->gate_projection ? sc->gate : sc->qkv;
	if (sel)
		LAY_OK(SparkIndexerAttention(st->ops, q, &pg, qs, gin, sk_p,
			sel->selected, sel->topk, sel->key_ratio, sc->records, sc->gated, &att));
	else
		LAY_OK(SparkOpsAttention(st->ops, q, &pg, qs, gin, sk_p, sc->records, sc->gated,
			&att, c->step->host_positions, c->step->host_sequence_of_row));
	LAY_OK(AttnPostGate(st, q, &att, c, gin));
	LAY_OK(LOUT(st, q, sc->gated, c->t[1], &w->out, rows, hout, st->shape->hidden, s->output_f32));
	return status;
}

static SparkStatus LayerAttnSel(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const SparkDeviceAttentionShape *s = c->shape;
	const SparkDeviceAttentionSelection *sel = c->extra;
	if (!sel || !sel->topk || sel->topk > SPARK_INDEXER_MAX_TOPK + SPARK_INDEXER_MAX_RATIO)
		return SparkDeviceStageRefuse(st, SPARK_STATUS_UNSUPPORTED, "invalid selected-key attention topk");
	if (!sel->key_ratio || s->window)
		return SparkDeviceStageRefuse(st, SPARK_STATUS_UNSUPPORTED, "invalid selected-key attention window or ratio");
	return LayerAttnRun(st, q, c);
}

typedef struct LatentDims
{
	uint32_t hidden, heads, qk, slot, values, qhead, q_in, gate_w, groups, signal, lambdas, signals, out_w;
} LatentDims;

static LatentDims LatentGeom(const SparkDeviceStage *st, const SparkDeviceLatentAttentionShape *s)
{
	const uint32_t heads = s->heads / st->tp_degree, qk = s->nope + s->rope, slot = s->latent + s->rope;
	const uint32_t values = heads * s->value_dimension;
	const uint32_t groups = s->differential ? heads / s->differential : 0u;
	const uint32_t signal = s->differential ? s->differential - 1u : 0u, sigs = groups * signal;
	return (LatentDims){
		st->shape->hidden, heads, qk, slot, values, qk + s->query_gate,
		(s->query_concat ? 2u : 1u) * s->query_lora,
		s->head_gate == SPARK_LATENT_GATE_ELEMENT ? values : heads, groups, signal,
		s->differential ? s->heads / s->differential * signal : 0u,
		sigs, s->differential ? sigs * s->value_dimension : values
	};
}

static void LatentRopeFill(const SparkDeviceLatentAttentionShape *s, SparkHeadRopeParams *p, const uint32_t *g)
{
	*p = (SparkHeadRopeParams){
		.heads = g[0], .head_dimension = s->rope, .input_stride = g[1], .input_offset = g[2],
		.input_head_stride = g[3], .output_stride = g[4], .output_head_stride = g[5], .rope_dimension = s->rope,
		.plain = 1u, .interleaved = !s->rope_half, .rope_rounding = s->rope_rounding, .scale = 1.0f
	};
	if (s->rope_unrotated)
		return;
	if (s->rope_factor > 0.0f && s->rope / 2u <= SPARK_KERNEL_ROPE_PAIRS)
	{
		SparkRopeYarnRampTable(p->inverse_frequency, s->rope, (float)s->rope_theta, s->rope_factor,
			s->rope_beta_fast, s->rope_beta_slow, s->rope_original);
		return;
	}
	for (uint32_t i = 0u; i < s->rope / 2u && i < SPARK_KERNEL_ROPE_PAIRS; i++)
		p->inverse_frequency[i] = (float)(1.0 / pow(s->rope_theta, (double)(2u * i) / (double)s->rope));
}

void SparkDeviceLatentRopeInit(const SparkDeviceLatentAttentionShape *s, uint32_t lh,
	SparkDeviceLatentAttentionRope *rope)
{
	const uint32_t qh = s->nope + s->rope + s->query_gate, sl = s->latent + s->rope;
	LatentRopeFill(s, &rope->query, (const uint32_t[]){lh, lh * qh, s->nope, qh, lh * sl, sl});
	LatentRopeFill(s, &rope->key, (const uint32_t[]){1u, sl, s->latent, s->rope, sl, s->rope});
}

static const char *LatentName(char *buf, const SparkDeviceLatentAttentionShape *s, const char *sfx)
{
	snprintf(buf, 48u, "%s%s", s->tensor_prefix ? s->tensor_prefix : "mla_", sfx);
	return buf;
}

static uint32_t LatentDiffBad(const SparkDeviceLatentAttentionShape *s, uint32_t heads)
{
	if (!s->differential)
		return 0u;
	if (s->differential < 2u || heads % s->differential != 0u || !s->query_lora)
		return 1u;
	return s->query_concat || s->head_gate || s->query_gate;
}

static uint32_t LatentBindOk(const SparkDeviceStage *st, const SparkDeviceLatentAttentionShape *s,
	const LatentDims *d)
{
	if (s->heads % st->tp_degree != 0u || (s->rope & 1u) || s->rope > 2u * SPARK_KERNEL_ROPE_PAIRS)
		return 0u;
	const uint32_t want = s->rope ? SPARK_OPS_ATTENTION_LATENT_KEY_DIM : SPARK_OPS_ATTENTION_WIDE_HEAD_DIM;
	if (d->slot != want || s->latent != SPARK_OPS_ATTENTION_LATENT_VALUE_DIM)
		return 0u;
	if (1ULL * d->slot + s->latent > 2ULL * st->shape->kv_heads * st->shape->kv_head_dimension)
		return 0u;
	if (s->query_concat && !s->query_lora)
		return 0u;
	return !s->query_gate || (s->query_gate == s->value_dimension && !s->head_gate);
}

static SparkStatus LatentBindTail(SparkDeviceStage *st, const SparkLayerCall *c,
	const SparkDeviceLatentAttentionShape *s, const LatentDims *d, SparkDeviceLatentAttentionWeights *b)
{
	char nm[48];
	SparkStatus status = SPARK_STATUS_OK;
	if (s->head_gate)
		LBW(LatentName(nm, s, "gate"), d->gate_w, d->hidden, &b->gate);
	if (s->differential)
	{
		LBW(LatentName(nm, s, "gate"), d->out_w, s->query_lora, &b->gate);
		LBW(LatentName(nm, s, "lambda"), d->lambdas, d->hidden, &b->lambda);
	}
	const uint32_t oh = s->differential ? d->signals : d->heads;
	LBW(LatentName(nm, s, "out"), d->hidden, 1ULL * oh * s->value_dimension, &b->out);
	if (s->sinks)
		LBT(LatentName(nm, s, "sinks"), "f32", 4ULL * s->heads, &b->sinks);
	LAY_OK(SparkDeviceStageNoteKvRead(st, s->window, 2ULL * (d->slot + s->latent)));
	return status;
}

static SparkStatus LayerLatentBind(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	(void)q;
	const SparkDeviceLatentAttentionShape *s = c->shape;
	SparkDeviceLatentAttentionWeights *b = c->out;
	const LatentDims d = LatentGeom(st, s);
	if (LatentDiffBad(s, d.heads))
		return SparkDeviceStageRefuse(st, SPARK_STATUS_UNSUPPORTED, "invalid differential latent attention");
	if (!LatentBindOk(st, s, &d))
		return SparkDeviceStageRefuse(st, SPARK_STATUS_UNSUPPORTED, "invalid latent attention geometry");
	char nm[48];
	const char *nt = s->norm_bf16 ? "bf16" : "f32";
	const uint64_t nb = s->norm_bf16 ? 2ULL : 4ULL;
	SparkStatus status = SPARK_STATUS_OK;
	if (s->query_lora)
	{
		LBW(LatentName(nm, s, "q_a"), s->query_lora, d.hidden, &b->query_down);
		LBT(LatentName(nm, s, s->norm_a_name ? "q_a_norm" : "q_norm"), nt, s->query_lora * nb, &b->query_norm);
		LBW(LatentName(nm, s, "q_b"), 1ULL * d.heads * d.qhead, d.q_in, &b->query);
	}
	else
		LBW(LatentName(nm, s, "q"), 1ULL * d.heads * d.qhead, d.hidden, &b->query);
	LBW(LatentName(nm, s, "kv_a"), d.slot, d.hidden, &b->kv);
	LBT(LatentName(nm, s, s->norm_a_name ? "kv_a_norm" : "kv_norm"), nt, s->latent * nb, &b->kv_norm);
	LBT(LatentName(nm, s, "uk"), "bf16", 2ULL * d.heads * s->latent * s->nope, &b->key_up);
	LBT(LatentName(nm, s, "uv"), "bf16", 2ULL * d.values * s->latent, &b->value_up);
	LAY_OK(LatentBindTail(st, c, s, &d, b));
	return status;
}

typedef struct LatentHeadJob
{
	SparkTensor in, w, out;
	uint32_t ihs, ohs, heads, rows, in_d, out_d;
} LatentHeadJob;

static SparkStatus LatentHeads(SparkDeviceStage *st, SparkDeviceQueue *q, const LatentHeadJob *j)
{
	const uint64_t wb = 2ULL * j->in_d * j->out_d;
	SparkStatus status = SPARK_STATUS_OK;
	for (uint32_t h = 0u; status == SPARK_STATUS_OK && h < j->heads; h++)
	{
		const uint64_t ia = 2ULL * h * j->ihs, oa = 2ULL * h * j->ohs;
		status = SparkDeviceLinear(st, q, SparkTensorSlice(j->in, ia, j->in.bytes - ia), j->heads * j->ihs,
			SparkTensorSlice(j->w, h * wb, wb), SparkTensorSlice(j->out, oa, j->out.bytes - oa),
			j->heads * j->ohs, j->rows, j->in_d, j->out_d);
	}
	return status;
}

static SparkStatus LatentRms(SparkDeviceStage *st, SparkDeviceQueue *q, uint32_t bf16,
	const SparkTensor *io_w, const SparkNormParams *p)
{
	return bf16 ? SparkOpsRmsNormBf16(st->ops, q, io_w[0], io_w[1], io_w[2], p)
		: SparkOpsRmsNormResidual(st->ops, q, io_w[0], 0, io_w[1], io_w[2], p);
}

static SparkStatus LatentKvWrite(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c,
	SparkHeadRopeParams *key, uint32_t slot)
{
	const SparkDeviceLatentAttentionShape *s = c->shape;
	const SparkDeviceLatentAttentionWeights *w = c->weights;
	const SparkDeviceLatentAttentionScratch *sc = c->scratch;
	const uint32_t rows = c->step->rows;
	const SparkNormParams kvn = {.rows = rows, .dimension = s->latent, .input_stride = slot,
		.output_stride = slot, .epsilon = s->epsilon, .round_first = st->shape->norm_round_first};
	SparkStatus status = LatentRms(st, q, s->norm_bf16, (const SparkTensor[]){sc->kv, w->kv_norm, sc->kv}, &kvn);
	const uint64_t loff = 2ULL * s->latent;
	if (s->rope)
		LAY_OK(SparkOpsHeadRmsNormRope(st->ops, q, sc->kv, sc->kv, c->step->positions,
			SparkTensorSlice(sc->kv, loff, sc->kv.bytes - loff), key));
	SparkOpsPaged pg = SparkDeviceStagePaged(st, c->step, c->u[0]);
	pg.kv_heads = 1u;
	const SparkKvParams store = {.rows = rows, .kv_heads = 1u, .head_dimension = slot, .value_dimension = s->latent,
		.page_slots = SPARK_DEVICE_RUNNER_PAGE_SLOTS, .pages_per_sequence = st->pages_per_sequence,
		.key_stride = slot, .value_stride = slot, .pool_pages = st->pool_pages};
	LAY_OK(SparkOpsKvStore(st->ops, q, &pg, sc->kv, sc->kv, &store));
	return status;
}

static SparkStatus LatentQueryProj(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c,
	const LatentDims *d)
{
	const SparkDeviceLatentAttentionShape *s = c->shape;
	const SparkDeviceLatentAttentionWeights *w = c->weights;
	const SparkDeviceLatentAttentionScratch *sc = c->scratch;
	const uint32_t rows = c->step->rows, qw = d->heads * d->qhead;
	SparkStatus status;
	if (s->query_lora)
	{
		const uint64_t raw_at = s->query_concat ? 2ULL * s->query_lora : 0u;
		const SparkTensor raw = SparkTensorSlice(sc->query_lora, raw_at, sc->query_lora.bytes - raw_at);
		const SparkNormParams qn = {.rows = rows, .dimension = s->query_lora, .input_stride = d->q_in,
			.output_stride = d->q_in, .epsilon = s->epsilon,
			.round_first = s->query_norm_once ? 0u : st->shape->norm_round_first};
		status = SparkDeviceLinearWeight(st, q, c->t[0], d->hidden, &w->query_down, raw,
			d->q_in, rows, d->hidden, s->query_lora);
		LAY_OK(LatentRms(st, q, s->norm_bf16, (const SparkTensor[]){raw, w->query_norm, sc->query_lora}, &qn));
		LAY_OK(LPROJ(st, q, sc->query_lora, sc->query, &w->query, rows, d->q_in, qw));
	}
	else
		status = LPROJ(st, q, c->t[0], sc->query, &w->query, rows, d->hidden, qw);
	if (w->query_pos_scale.bytes)
	{
		const SparkPosHeadScaleParams sp = {.rows = rows, d->heads, d->qhead, qw};
		LAY_OK(SparkOpsHeadScale(st->ops, q, sc->query, w->query_pos_scale,
			w->query_pos_bias.bytes ? &w->query_pos_bias : 0, c->step->positions, &sp));
	}
	return status;
}

static SparkStatus LayerLatentProj(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const SparkDeviceLatentAttentionShape *s = c->shape;
	const SparkDeviceLatentAttentionRope *rp = c->rope;
	const SparkDeviceLatentAttentionWeights *w = c->weights;
	const SparkDeviceLatentAttentionScratch *sc = c->scratch;
	const LatentDims d = LatentGeom(st, s);
	const uint32_t rows = c->step->rows;
	SparkStatus status = LatentQueryProj(st, q, c, &d);
	if (w->kv.values.bytes)
		LAY_OK(LPROJ(st, q, c->t[0], sc->kv, &w->kv, rows, d.hidden, d.slot));
	if (s->head_gate)
		LAY_OK(LPROJ(st, q, s->gate_query_lora ? sc->query_lora : c->t[0], sc->gate, &w->gate,
			rows, s->gate_query_lora ? d.q_in : d.hidden, d.gate_w));
	if (s->differential)
	{
		LAY_OK(SparkDeviceLinearWeight(st, q, sc->query_lora, d.q_in, &w->gate, sc->gate,
			d.out_w, rows, s->query_lora, d.out_w));
		LAY_OK(LPROJ(st, q, c->t[0], sc->lambda, &w->lambda, rows, d.hidden, d.lambdas));
	}
	LAY_OK(LatentHeads(st, q, &(const LatentHeadJob){sc->query, w->key_up, sc->packed,
		d.qhead, d.slot, d.heads, rows, s->nope, s->latent}));
	SparkHeadRopeParams qr = rp->query, kr = rp->key;
	qr.rows = kr.rows = rows;
	const uint64_t loff = 2ULL * s->latent;
	if (s->rope)
		LAY_OK(SparkOpsHeadRmsNormRope(st->ops, q, sc->query, sc->query, c->step->positions,
			SparkTensorSlice(sc->packed, loff, sc->packed.bytes - loff), &qr));
	if (w->kv.values.bytes)
		LAY_OK(LatentKvWrite(st, q, c, &kr, d.slot));
	return status;
}

void SparkDeviceLatentAttentionParams(const SparkDeviceStage *st, const SparkDeviceLatentAttentionShape *s,
	uint32_t rows, SparkAttentionParams *att)
{
	const uint32_t heads = s->heads / st->tp_degree, slot = s->latent + s->rope;
	*att = (SparkAttentionParams){
		.rows = rows, .heads = heads, .first_head = st->tp_rank * heads, .group = s->heads, .kv_heads = 1u,
		.head_dimension = slot, .value_dimension = s->latent, .page_slots = SPARK_DEVICE_RUNNER_PAGE_SLOTS,
		.pages_per_sequence = st->pages_per_sequence, .pool_pages = st->pool_pages, .query_stride = heads * slot,
		.output_stride = heads * s->latent, .scale = s->scale, .row_exact = st->step_exact,
		.has_sinks = s->sinks, .window = s->window
	};
}

typedef struct LatentRun
{
	SparkOpsPaged paged;
	SparkTensor query, output, sinks;
	SparkAttentionParams att;
} LatentRun;

static SparkStatus LatentRunPrep(SparkDeviceStage *st, const SparkLayerCall *c, LatentRun *run)
{
	const SparkDeviceLatentAttentionShape *s = c->shape;
	const SparkDeviceLatentAttentionWeights *w = c->weights;
	const SparkDeviceLatentAttentionScratch *sc = c->scratch;
	const uint32_t fr = c->u[1], rows = c->u[2], heads = s->heads / st->tp_degree, slot = s->latent + s->rope;
	const uint64_t qr = 2ULL * heads * slot, orw = 2ULL * heads * s->latent;
	if (!rows || 1ULL * fr + rows > c->step->rows || (fr && c->step->tree))
		return SparkDeviceStageRefuse(st, SPARK_STATUS_INVALID_ARGUMENT, "invalid latent attention row slice");
	run->paged = SparkDeviceStagePaged(st, c->step, c->u[0]);
	run->paged.kv_heads = 1u;
	run->paged.sequence_of_row = SparkTensorSlice(c->step->sequence_of_row, 4ULL * fr, 4ULL * rows);
	run->paged.positions = SparkTensorSlice(c->step->positions, 4ULL * fr, 4ULL * rows);
	if (!c->step->tree)
		run->paged.slots = run->paged.positions;
	run->query = SparkTensorSlice(sc->packed, fr * qr, rows * qr);
	run->output = SparkTensorSlice(sc->latent, fr * orw, rows * orw);
	SparkDeviceLatentAttentionParams(st, s, rows, &run->att);
	run->sinks = (s->sinks && w->sinks.bytes > 4ULL * heads)
		? SparkTensorSlice(w->sinks, 4ULL * run->att.first_head, 4ULL * heads) : w->sinks;
	return SPARK_STATUS_OK;
}

static SparkStatus LayerLatentAttend(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const SparkDeviceLatentAttentionShape *s = c->shape;
	const SparkDeviceLatentAttentionScratch *sc = c->scratch;
	const uint32_t fr = c->u[1];
	LatentRun run;
	SparkStatus status = LatentRunPrep(st, c, &run);
	LAY_OK(SparkOpsAttention(st->ops, q, &run.paged, run.query, run.query, s->sinks ? &run.sinks : 0,
		sc->records, run.output, &run.att, c->step->host_positions ? c->step->host_positions + fr : 0,
		c->step->host_sequence_of_row ? c->step->host_sequence_of_row + fr : 0));
	return status;
}

static SparkStatus LayerLatentAttendSel(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const SparkDeviceLatentAttentionShape *s = c->shape;
	const SparkDeviceLatentSelection *sel = c->extra;
	const uint64_t srow = 4ULL * sel->topk;
	LatentRun run;
	SparkStatus status = LatentRunPrep(st, c, &run);
	if (status == SPARK_STATUS_OK && (s->window || !sel->topk || !sel->key_ratio))
		status = SparkDeviceStageRefuse(st, SPARK_STATUS_UNSUPPORTED, "invalid selected latent attention");
	LAY_OK(SparkIndexerAttention(st->ops, q, &run.paged, run.query, run.query, s->sinks ? &run.sinks : 0,
		SparkTensorSlice(sel->selected, c->u[1] * srow, c->u[2] * srow), sel->topk, sel->key_ratio,
		c->t[0], run.output, &run.att));
	return status;
}

static SparkStatus LayerLatentOut(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const SparkDeviceLatentAttentionShape *s = c->shape;
	const SparkDeviceLatentAttentionWeights *w = c->weights;
	const SparkDeviceLatentAttentionScratch *sc = c->scratch;
	const LatentDims d = LatentGeom(st, s);
	const uint32_t rows = c->step->rows, elem_g = s->head_gate == SPARK_LATENT_GATE_ELEMENT;
	SparkStatus status = LatentHeads(st, q, &(const LatentHeadJob){sc->latent, w->value_up, sc->value,
		s->latent, s->value_dimension, d.heads, rows, s->latent, s->value_dimension});
	if (s->head_gate)
	{
		const SparkHeadGateParams hg = {.rows = rows, .heads = elem_g ? d.values : d.heads,
			.head_dimension = elem_g ? 1u : s->value_dimension, .gate_stride = d.gate_w,
			.activation = s->gate_unrounded ? SPARK_HEAD_GATE_SIGMOID : SPARK_HEAD_GATE_SIGMOID_BF16};
		LAY_OK(SparkOpsHeadGate(st->ops, q, sc->value, sc->gate, &hg));
	}
	if (s->query_gate)
	{
		const SparkHeadGateParams qg = {.rows = rows, .heads = d.heads, .head_dimension = s->value_dimension,
			.gate_stride = d.heads * d.qhead, .gate_head_stride = d.qhead, .gate_offset = d.qk,
			.activation = SPARK_HEAD_GATE_SIGMOID};
		LAY_OK(SparkOpsHeadGate(st->ops, q, sc->value, sc->query, &qg));
	}
	if (s->differential)
	{
		const SparkDifferentialGateParams dg = {.rows = rows, d.groups, d.signal, s->value_dimension,
			d.values, d.lambdas, st->tp_rank * d.signals, d.out_w, d.out_w};
		LAY_OK(SparkOpsDifferentialGate(st->ops, q, sc->value, sc->lambda, sc->gate, sc->differential, &dg));
	}
	LAY_OK(LPROJ(st, q, s->differential ? sc->differential : sc->value, c->t[0], &w->out, rows, d.out_w, d.hidden));
	return status;
}

static SparkStatus LayerLatentRun(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const SparkDeviceLatentAttentionShape *s = c->shape;
	const SparkDeviceLatentAttentionScratch *sc = c->scratch;
	const SparkDeviceLatentSelection *sel = c->extra;
	const LatentDims d = LatentGeom(st, s);
	SparkStatus status = LayerLatentProj(st, q, c);
	const uint32_t bad_sel = sel && (s->window || !sel->topk || !sel->key_ratio);
	if (status == SPARK_STATUS_OK && bad_sel)
		status = SparkDeviceStageRefuse(st, SPARK_STATUS_UNSUPPORTED, "invalid selected latent attention");
	if (sel && sel->select)
		LAY_OK(sel->select(sel->context, q, s->query_lora ? sc->query_lora : c->t[0],
			s->query_lora ? d.q_in : d.hidden));
	SparkLayerCall ac = *c;
	ac.u[1] = 0u;
	ac.u[2] = c->step->rows;
	ac.t[0] = sc->records;
	LAY_OK((sel && sel->sparse) ? LayerLatentAttendSel(st, q, &ac) : LayerLatentAttend(st, q, &ac));
	SparkLayerCall oc = *c;
	oc.t[0] = c->t[1];
	LAY_OK(LayerLatentOut(st, q, &oc));
	return status;
}

#endif
