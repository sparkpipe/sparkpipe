#ifndef SPARKPIPE_INFERENCE_RUNNER_DEVICE_LAYERS_MOE_H
#define SPARKPIPE_INFERENCE_RUNNER_DEVICE_LAYERS_MOE_H

static SparkStatus LayerLowRankBind(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	(void)q;
	SparkDeviceLowRankGateWeights *b = c->out;
	char nm[48];
	SparkStatus status = SPARK_STATUS_OK;
	snprintf(nm, sizeof(nm), "%s_down", c->str[0]);
	LBW(nm, c->u[1], st->shape->hidden, &b->down);
	snprintf(nm, sizeof(nm), "%s_up", c->str[0]);
	LBW(nm, st->shape->hidden, c->u[1], &b->up);
	return status;
}

static SparkStatus LayerLowRankRun(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const SparkDeviceLowRankGateWeights *w = c->weights;
	const SparkDeviceLowRankGateScratch *sc = c->scratch;
	const uint32_t hid = st->shape->hidden, rows = c->u[0], rank = c->u[1];
	SparkHeadGateParams g = {.rows = rows, .heads = 1u, .head_dimension = rank,
		.gate_stride = rank, .gate_head_stride = rank, .activation = SPARK_HEAD_GATE_SIGMOID};
	SparkStatus status = LPROJ(st, q, c->t[0], sc->bottleneck, &w->down, rows, hid, rank);
	LAY_OK(SparkOpsHeadGate(st->ops, q, sc->bottleneck, sc->bottleneck, &g));
	LAY_OK(LPROJ(st, q, sc->bottleneck, sc->gate, &w->up, rows, rank, hid));
	g.head_dimension = g.gate_stride = g.gate_head_stride = hid;
	LAY_OK(SparkOpsHeadGate(st->ops, q, c->t[0], sc->gate, &g));
	return status;
}

static SparkStatus LayerFfnBindNamed(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	(void)q;
	SparkDeviceFfnWeights *b = c->out;
	const uint64_t hid = st->shape->hidden, ffn = c->u[1];
	SparkStatus status = SPARK_STATUS_OK;
	LBW(c->str[0], 2u * ffn, hid, &b->gate_up);
	LBW(c->str[1], hid, ffn, &b->down);
	return status;
}

static SparkStatus LayerGatedFfn(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const SparkDeviceFfnWeights *w = c->weights;
	const SparkDeviceFfnScratch *sc = c->scratch;
	const uint32_t hid = st->shape->hidden, rows = c->step->rows, ffn = c->u[0];
	const SparkSiluMulParams silu = {.rows = rows, ffn, 2u * ffn, ffn, c->f[0], c->f[1]};
	SparkStatus status = LPROJ(st, q, c->t[0], sc->gate_up, &w->gate_up, rows, hid, 2u * ffn);
	LAY_OK(SparkOpsGatedMul(st->ops, q, sc->gate_up, sc->act, &silu, c->u[1]));
	LAY_OK(LOUT(st, q, sc->act, c->t[1], &w->down, rows, ffn, hid, c->u[2]));
	return status;
}

uint64_t SparkDeviceExpertsScratchBytes(const SparkDeviceStage *st, const SparkDeviceExpertsShape *s, uint32_t part)
{
	const uint64_t rows = st->max_rows, rts = rows * s->top_k, hid = st->shape->hidden;
	const uint64_t elem = s->output_f32 ? 4ULL : 2ULL;
	const uint64_t sz[9] = {2ULL * rows * hid, 4ULL * rows * s->experts, 4ULL * rts, 4ULL * rts, 2ULL * rows * hid,
		4ULL * rts * s->intermediate, 2ULL * rts * s->intermediate, rts * hid * elem, (rts + 1u) * hid * elem};
	return part < 9u ? sz[part] : 0u;
}

static SparkStatus ExpertsBindMat(SparkDeviceStage *st, const SparkLayerCall *c, const char *name,
	const uint64_t *spec, SparkDeviceExpertMatrix *out)
{
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES], sc[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	SparkNamedPackEntry e;
	const uint32_t layer = c->u[0], local = (uint32_t)spec[0], top_k = (uint32_t)spec[1];
	const uint64_t rows = spec[2], cols = spec[3], n = 1ULL * local * rows;
	uint64_t vb = 2ULL * n * cols, sb = 0u;
	const char *vk = "bf16", *sk = 0;
	memset(out, 0, sizeof(*out));
	out->codec = SPARK_WEIGHT_CODEC_BF16;
	snprintf(key, sizeof(key), "layers.%u.%s", layer, name);
	snprintf(sc, sizeof(sc), "%s.scale", name);
	const uint32_t loaded = SparkNamedPackEntryLoad(&st->pack, key, &e) == SPARK_STATUS_OK;
	if (loaded && strcmp(e.kind, "fp8_e4m3") == 0)
	{
		vk = "fp8_e4m3";
		sk = "f32";
		out->codec = SPARK_WEIGHT_CODEC_FP8_E4M3;
		vb = n * cols;
		sb = 4ULL * n * ((cols + SPARK_FP8_SCALE_K - 1u) / SPARK_FP8_SCALE_K);
	}
	else if (loaded && strcmp(e.kind, "mxfp4_e2m1") == 0)
	{
		vk = "mxfp4_e2m1";
		sk = "e8m0";
		out->codec = SPARK_WEIGHT_CODEC_MXFP4_E2M1;
		vb = n * (cols / 2u);
		sb = n * (cols / SPARK_MXFP4_GROUP);
	}
	SparkStatus status = SPARK_STATUS_OK;
	LBT(name, vk, vb, &out->values);
	if (sk)
		LBT(sc, sk, sb, &out->scale);
	if (status == SPARK_STATUS_OK)
		SparkDeviceStageNoteRouted(st, vb + sb, local, top_k);
	return status;
}

static SparkStatus ExpertsLocalBind(SparkDeviceStage *st, const SparkLayerCall *c)
{
	const SparkDeviceExpertsShape *s = c->shape;
	SparkDeviceExpertsWeights *b = c->out;
	const uint32_t local = s->tensor_parallel ? s->experts : s->experts / st->tp_degree;
	const uint64_t gu[4] = {local, s->top_k, s->intermediate, st->shape->hidden};
	const uint64_t dn[4] = {local, s->top_k, st->shape->hidden, s->intermediate};
	SparkStatus status = ExpertsBindMat(st, c, "moe_w1", gu, &b->gate);
	LAY_OK(ExpertsBindMat(st, c, "moe_w3", gu, &b->up));
	LAY_OK(ExpertsBindMat(st, c, "moe_w2", dn, &b->down));
	return status;
}

static SparkStatus ExpertsCheck(SparkDeviceStage *st, uint32_t exp, uint32_t tk, uint32_t inter, uint32_t tp_chk)
{
	if (!exp || !tk || tk > SPARK_ROUTE_MAX_TOP_K || exp > SPARK_ROUTE_MAX_EXPERTS)
		return SparkDeviceStageRefuse(st, SPARK_STATUS_UNSUPPORTED, "invalid expert or top_k count");
	if ((inter & 7u) || (tp_chk && exp % st->tp_degree != 0u))
		return SparkDeviceStageRefuse(st, SPARK_STATUS_UNSUPPORTED, "expert width or TP split unsupported");
	return SPARK_STATUS_OK;
}

static SparkStatus LayerExpertsBind(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	(void)q;
	const SparkDeviceExpertsShape *s = c->shape;
	SparkDeviceExpertsWeights *b = c->out;
	const uint64_t hid = st->shape->hidden;
	SparkStatus status = ExpertsCheck(st, s->experts, s->top_k, s->intermediate, 1u);
	LBT("router_proj", "bf16", 2ULL * s->experts * hid, &b->router);
	LBT("router_scale", "f32", 4ULL * hid, &b->router_scale);
	LBT("expert_scale", "f32", 4ULL * s->experts, &b->expert_scale);
	LBT("pre_ff_norm_2", "f32", 4ULL * hid, &b->input_norm);
	LAY_OK(ExpertsLocalBind(st, c));
	return status;
}

static SparkStatus LayerSigExpertsBind(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	(void)q;
	const SparkDeviceExpertsShape *s = c->shape;
	SparkDeviceExpertsWeights *b = c->out;
	SparkStatus status = ExpertsCheck(st, s->experts, s->top_k, s->intermediate, 1u);
	LBT(s->router ? s->router : "router_proj", "bf16", 2ULL * s->experts * st->shape->hidden, &b->router);
	LBT("expert_bias", "f32", 4ULL * s->experts, &b->bias);
	LAY_OK(ExpertsLocalBind(st, c));
	return status;
}

static SparkStatus ExpertsOverride(SparkDeviceStage *st, const SparkDeviceExpertsShape *s,
	const SparkDeviceStepTensors *tn, uint32_t layer, SparkTensor *pinned)
{
	const uint64_t cnt = 1ULL * tn->rows * s->top_k, bytes = 4ULL * cnt;
	const uint32_t *ex = 0;
	if (tn->route_override_width != s->top_k || layer >= st->shape->layers)
		return SparkDeviceStageRefuse(st, SPARK_STATUS_INVALID_ARGUMENT, "invalid route override width or layer");
	*pinned = SparkTensorSlice(tn->route_override, layer * bytes, bytes);
	const SparkStatus status = SparkDeviceHostOf(pinned->range, bytes, (void **)&ex);
	if (status != SPARK_STATUS_OK)
		return SparkDeviceStageRefuse(st, status, "route override must be host-visible");
	for (uint64_t i = 0u; i < cnt; i++)
	{
		if (ex[i] >= s->experts)
			return SparkDeviceStageRefuse(st, SPARK_STATUS_INVALID_ARGUMENT, "route override expert out of range");
		for (uint64_t j = i - i % s->top_k; j < i; j++)
			if (ex[j] == ex[i])
				return SparkDeviceStageRefuse(st, SPARK_STATUS_INVALID_ARGUMENT, "duplicate expert in route override");
	}
	return SPARK_STATUS_OK;
}

static uint64_t ExpertsZerosAt(const SparkDeviceStage *st)
{
	return (5ULL * st->max_rows * SPARK_ROUTE_MAX_TOP_K + SPARK_ROUTE_MAX_EXPERTS + 1u) * sizeof(uint32_t);
}

typedef struct MoeGroupPlan
{
	const SparkDeviceExpertMatrix *gate, *up, *down;
	const SparkDeviceExpertsScratch *sc;
	const SparkDeviceRoutedPoly *poly;
	SparkTensor input;
	SparkGemvParams base_proj;
	uint32_t rows, top_k, local, hidden, inter, act, weighted, act_qdq, out_f32;
	float limit, up_limit;
} MoeGroupPlan;

static void ExpertsBucket(const uint32_t *ex, const float *wr, uint32_t routes, uint32_t tk, uint32_t local)
{
	uint32_t *ids = (uint32_t *)(wr + routes);
	float *ws = (float *)(ids + routes);
	uint32_t *inv = (uint32_t *)(ws + routes), *off = inv + routes;
	memset(off, 0, (size_t)(local + 1u) * sizeof(uint32_t));
	for (uint32_t i = 0u; i < routes; i++)
		if (ex[i] < local)
			off[ex[i] + 1u]++;
	for (uint32_t e = 0u; e < local; e++)
		off[e + 1u] += off[e];
	const uint32_t total = off[local];
	for (uint32_t i = 0u; i < routes; i++)
	{
		inv[i] = total;
		if (ex[i] < local)
		{
			const uint32_t slot = off[ex[i]]++;
			ids[slot] = i / tk;
			ws[slot] = wr[i];
			inv[i] = slot;
		}
	}
	for (uint32_t e = local; e > 0u; e--)
		off[e] = off[e - 1u];
	off[0] = 0u;
}

static SparkStatus ExpertsSort(SparkDeviceStage *st, SparkDeviceQueue *q, const MoeGroupPlan *m,
	uint32_t **off_out, uint32_t *tot_out)
{
	const uint32_t rts = m->rows * m->top_k;
	const uint64_t tbl = 1ULL * rts * sizeof(uint32_t);
	const uint64_t zb = 1ULL * st->max_rows * SPARK_ROUTE_MAX_TOP_K * sizeof(uint32_t);
	SparkStatus status = SPARK_STATUS_OK;
	if (!st->route_tables.handle)
	{
		status = SparkDeviceAllocate(&st->route_tables, SPARK_DEVICE_SPACE_SHARED_COHERENT,
			ExpertsZerosAt(st) + zb, "grouped expert routes");
		if (status == SPARK_STATUS_OK)
			memset((uint8_t *)st->route_tables.host + ExpertsZerosAt(st), 0, (size_t)zb);
	}
	LAY_OK(SparkDeviceCopy(q, SparkTensorAt(&st->route_tables, 0u, tbl).range, m->sc->experts.range, tbl));
	LAY_OK(SparkDeviceCopy(q, SparkTensorAt(&st->route_tables, tbl, tbl).range, m->sc->weights.range, tbl));
	LAY_OK(SparkDeviceQueueWait(q, SPARK_DEVICE_WAIT_FOREVER));
	if (status != SPARK_STATUS_OK)
		return SparkDeviceStageRefuse(st, status, "cannot read grouped expert routes");
	uint32_t *ex = (uint32_t *)st->route_tables.host;
	ExpertsBucket(ex, (const float *)(ex + rts), rts, m->top_k, m->local);
	uint32_t *off = ex + 5u * rts;
	const uint32_t tot = off[m->local];
	if (tot)
		status = SparkOpsGather(st->ops, q, m->input,
			SparkTensorAt(&st->route_tables, 2u * tbl, 4ULL * tot), m->sc->sorted, tot, m->hidden, m->rows);
	*off_out = off;
	*tot_out = tot;
	return status;
}

typedef struct RoutedCall
{
	const SparkDeviceExpertMatrix *m;
	const SparkGemvParams *p;
	uint32_t cnt;
} RoutedCall;

#define RLIN(st, q, m, cnt, p, x, y, ex) \
	RoutedLinear(st, q, &(const RoutedCall){m, p, cnt}, (const SparkTensor[]){x, y, ex})

static SparkStatus RoutedLinear(SparkDeviceStage *st, SparkDeviceQueue *q, const RoutedCall *rc,
	const SparkTensor *io)
{
	const SparkDeviceExpertMatrix *m = rc->m;
	if (m->codec == SPARK_WEIGHT_CODEC_MXFP4_E2M1)
		return SparkOpsLinearRoutedMxfp4(st->ops, q, io[0], m->values, m->scale, io[1], io[2], rc->cnt, rc->p);
	if (m->codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1)
		return SparkOpsLinearRoutedNvfp4(st->ops, q, io[0], m->values, m->scale, m->global,
			io[1], io[2], rc->cnt, rc->p);
	if (m->codec == SPARK_WEIGHT_CODEC_BF16)
		return SparkOpsLinearRouted(st->ops, q, io[0], m->values, io[1], io[2], rc->cnt, rc->p);
	if (m->codec == SPARK_WEIGHT_CODEC_FP8_E4M3)
	{
		SparkGemvParams lp = *rc->p;
		lp.scale_group = m->scale_group;
		return SparkOpsLinearRoutedFp8(st->ops, q, io[0], m->values, m->scale, io[1], io[2], rc->cnt, &lp);
	}
	return SparkDeviceStageRefuse(st, SPARK_STATUS_UNSUPPORTED, "unsupported routed expert weight codec");
}

static SparkTensor ExpertSlice(SparkTensor t, uint32_t experts, uint32_t e)
{
	const uint64_t b = t.bytes / experts;
	return t.bytes ? SparkTensorSlice(t, e * b, b) : t;
}

static SparkDeviceExpertMatrix ExpertMatSlice(const SparkDeviceExpertMatrix *m, uint32_t experts, uint32_t e)
{
	return (SparkDeviceExpertMatrix){m->codec, m->scale_group,
		ExpertSlice(m->values, experts, e), ExpertSlice(m->scale, experts, e), ExpertSlice(m->global, experts, e)};
}

static SparkStatus MoeActGated(SparkDeviceStage *st, SparkDeviceQueue *q, const MoeGroupPlan *m,
	SparkTensor weights, uint32_t rows)
{
	const SparkSiluMulParams g = {.rows = rows, m->inter, 2u * m->inter, m->inter, m->limit, m->up_limit};
	const SparkStatus status = m->weighted
		? SparkOpsGatedMulRouted(st->ops, q, m->sc->gate_up, weights, m->sc->act, &g, m->act)
		: SparkOpsGatedMul(st->ops, q, m->sc->gate_up, m->sc->act, &g, m->act);
	if (status != SPARK_STATUS_OK || !m->act_qdq)
		return status;
	const SparkQdqParams qdq = {.rows = rows, m->inter, m->inter, m->inter, SPARK_QDQ_FP8};
	return SparkOpsBlockQdq(st->ops, q, m->sc->act, m->sc->act, &qdq);
}

static SparkStatus MoeActPoly(SparkDeviceStage *st, SparkDeviceQueue *q, const MoeGroupPlan *m,
	const SparkTensor *idx, const uint32_t *e_f_c)
{
	const uint64_t ib = 2ULL * m->inter;
	const uint32_t f = e_f_c[1], rows = e_f_c[2];
	const SparkTensor prm = idx ? m->poly->params : ExpertSlice(m->poly->params, m->local, e_f_c[0]);
	const SparkTensor gu = idx ? m->sc->gate_up : SparkTensorSlice(m->sc->gate_up, 2u * f * ib, 2u * rows * ib);
	const SparkTensor act = idx ? m->sc->act : SparkTensorSlice(m->sc->act, f * ib, rows * ib);
	const SparkPolyNormParams py = {.rows = rows, .width = m->inter, .input_stride = 2u * m->inter,
		.output_stride = m->inter, .param_count = idx ? m->local : 1u, .indexed = !!idx, .routed = 1u,
		.clamp = m->poly->clamp, .bias_clamp = m->poly->bias_clamp,
		.output_scale = m->poly->scale, .epsilon = m->poly->epsilon};
	return SparkOpsPolyNormMul(st->ops, q, gu, prm, idx, act, &py);
}

static SparkStatus MoeGroupGateUp(SparkDeviceStage *st, SparkDeviceQueue *q, const MoeGroupPlan *m,
	const uint32_t *off)
{
	const uint64_t hb = 2ULL * m->hidden, ib = 2ULL * m->inter;
	SparkGemvParams pr = m->base_proj;
	pr.input_dimension = pr.input_stride = m->hidden;
	pr.output_dimension = m->up ? m->inter : 2u * m->inter;
	pr.output_stride = 2u * m->inter;
	SparkStatus status = SPARK_STATUS_OK;
	for (uint32_t e = 0u; status == SPARK_STATUS_OK && e < m->local; e++)
	{
		const uint32_t f = off[e], cnt = off[e + 1u] - f;
		if (!cnt)
			continue;
		pr.rows = cnt;
		const SparkTensor zs = SparkTensorAt(&st->route_tables, ExpertsZerosAt(st), 4ULL * cnt);
		const SparkTensor x = SparkTensorSlice(m->sc->sorted, f * hb, cnt * hb);
		SparkDeviceExpertMatrix pt = ExpertMatSlice(m->gate, m->local, e);
		const SparkTensor y0 = SparkTensorSlice(m->sc->gate_up, 2u * f * ib, 2u * cnt * ib);
		status = RLIN(st, q, &pt, 1u, &pr, x, y0, zs);
		if (!m->up)
			continue;
		pt = ExpertMatSlice(m->up, m->local, e);
		const SparkTensor y1 = SparkTensorSlice(m->sc->gate_up, (2u * f + 1u) * ib, (2u * cnt - 1u) * ib);
		LAY_OK(RLIN(st, q, &pt, 1u, &pr, x, y1, zs));
	}
	return status;
}

static SparkStatus MoeGroupDown(SparkDeviceStage *st, SparkDeviceQueue *q, const MoeGroupPlan *m,
	const uint32_t *off, uint32_t tot)
{
	const uint64_t ib = 2ULL * m->inter, ob = (m->out_f32 ? 4ULL : 2ULL) * m->hidden;
	SparkStatus status = SparkDeviceFill(q, SparkTensorSlice(m->sc->sorted, tot * ob, ob).range, 0u, ob);
	SparkGemvParams pr = m->base_proj;
	pr.output_f32 = m->out_f32;
	pr.input_dimension = pr.input_stride = m->inter;
	pr.output_dimension = pr.output_stride = m->hidden;
	for (uint32_t e = 0u; status == SPARK_STATUS_OK && e < m->local; e++)
	{
		const uint32_t f = off[e], cnt = off[e + 1u] - f;
		if (!cnt)
			continue;
		pr.rows = cnt;
		const SparkTensor zs = SparkTensorAt(&st->route_tables, ExpertsZerosAt(st), 4ULL * cnt);
		const SparkDeviceExpertMatrix pt = ExpertMatSlice(m->down, m->local, e);
		status = RLIN(st, q, &pt, 1u, &pr, SparkTensorSlice(m->sc->act, f * ib, cnt * ib),
			SparkTensorSlice(m->sc->sorted, f * ob, cnt * ob), zs);
	}
	return status;
}

static SparkStatus MoeGroupedRun(SparkDeviceStage *st, SparkDeviceQueue *q, const MoeGroupPlan *m)
{
	const uint32_t rts = m->rows * m->top_k;
	const uint64_t tbl = 4ULL * rts;
	uint32_t *off = 0, tot = 0u;
	SparkStatus status = ExpertsSort(st, q, m, &off, &tot);
	LAY_OK(MoeGroupGateUp(st, q, m, off));
	if (tot && !m->poly)
		LAY_OK(MoeActGated(st, q, m, SparkTensorAt(&st->route_tables, 3u * tbl, 4ULL * tot), tot));
	for (uint32_t e = 0u; status == SPARK_STATUS_OK && m->poly && e < m->local; e++)
		if (off[e + 1u] > off[e])
			status = MoeActPoly(st, q, m, 0, (const uint32_t[]){e, off[e], off[e + 1u] - off[e]});
	LAY_OK(MoeGroupDown(st, q, m, off, tot));
	LAY_OK(SparkOpsGather(st->ops, q, m->sc->sorted, SparkTensorAt(&st->route_tables, 4u * tbl, tbl),
		m->sc->out, rts, m->hidden * (m->out_f32 ? 2u : 1u), tot + 1u));
	return status;
}

static SparkStatus MoeRun(SparkDeviceStage *st, SparkDeviceQueue *q, const MoeGroupPlan *m)
{
	if (m->sc->sorted.bytes && ((m->rows > SPARK_OPS_DECODE_MAX_ROWS && !st->step_exact)
			|| SparkDeviceSegmented(m->gate->values.range)))
		return MoeGroupedRun(st, q, m);
	const uint32_t rts = m->rows * m->top_k, inter = m->inter, hid = m->hidden;
	const SparkGemvParams p1 = {.rows = rts, .input_dimension = hid, .output_dimension = m->up ? inter : 2u * inter,
		.input_stride = hid, .output_stride = 2u * inter, .route_divisor = m->top_k};
	const SparkGemvParams p2 = {.rows = rts, .input_dimension = inter, .output_dimension = hid,
		.input_stride = inter, .output_stride = hid, .route_divisor = 1u, .output_f32 = m->out_f32};
	const uint64_t ib = 2ULL * inter;
	SparkStatus status = RLIN(st, q, m->gate, m->local, &p1, m->input, m->sc->gate_up, m->sc->experts);
	if (m->up)
		LAY_OK(RLIN(st, q, m->up, m->local, &p1, m->input,
			SparkTensorSlice(m->sc->gate_up, ib, m->sc->gate_up.bytes - ib), m->sc->experts));
	LAY_OK(m->poly ? MoeActPoly(st, q, m, &m->sc->experts, (const uint32_t[]){0u, 0u, rts})
		: MoeActGated(st, q, m, m->sc->weights, rts));
	LAY_OK(RLIN(st, q, m->down, m->local, &p2, m->sc->act, m->sc->out, m->sc->experts));
	return status;
}

static SparkStatus ExpertsRoutedRun(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c,
	SparkTensor input, SparkRouteParams *rt)
{
	const SparkDeviceExpertsShape *s = c->shape;
	const SparkDeviceExpertsWeights *w = c->weights;
	const uint32_t rows = c->step->rows, ex = rows <= SPARK_OPS_DECODE_MAX_ROWS || st->step_exact;
	rt->local_experts = s->tensor_parallel ? s->experts : s->experts / st->tp_degree;
	rt->first_expert = s->tensor_parallel ? 0u : st->tp_rank * rt->local_experts;
	if (st->tp_degree > 1u && !s->tensor_parallel)
	{
		const SparkDeviceExpertsScratch *sc = c->scratch;
		const SparkStatus st_loc = SparkOpsRouteLocal(st->ops, q, sc->experts, rt);
		if (st_loc != SPARK_STATUS_OK)
			return st_loc;
	}
	const MoeGroupPlan gp = {.gate = &w->gate, .up = &w->up, .down = &w->down, .sc = c->scratch, .input = input,
		.base_proj = {.row_exact = ex, .route_divisor = 1u,
			.projection = ex ? SPARK_PROJECTION_GEMV : st->shape->projection},
		.rows = rows, .top_k = s->top_k, .local = rt->local_experts, .hidden = st->shape->hidden,
		.inter = s->intermediate, .act = s->activation, .weighted = !s->weight_after_down,
		.out_f32 = s->output_f32, .limit = s->limit};
	return MoeRun(st, q, &gp);
}

static SparkStatus LayerRoutedFfn(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const SparkDeviceRoutedFfnShape *s = c->shape;
	const uint32_t rows = c->u[0];
	const SparkStatus status = ExpertsCheck(st, s->experts, s->top_k, s->intermediate, 0u);
	if (status != SPARK_STATUS_OK)
		return status;
	if (rows > st->max_rows)
		return SparkDeviceStageRefuse(st, SPARK_STATUS_CAPACITY_EXCEEDED, "routed FFN rows exceed max_rows");
	const MoeGroupPlan gp = {.gate = c->mat[0], .up = c->mat[1], .down = c->mat[2], .sc = c->scratch, .poly = c->extra,
		.input = c->t[0], .base_proj = {.route_divisor = 1u}, .rows = rows, .top_k = s->top_k, .local = s->experts,
		.hidden = s->width ? s->width : st->shape->hidden, .inter = s->intermediate, .act = s->activation,
		.weighted = s->weighted, .act_qdq = c->u[1], .limit = s->limit, .up_limit = s->up_limit};
	return MoeRun(st, q, &gp);
}

static SparkStatus LayerRoutedPoly(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const SparkDeviceRoutedFfnShape *s = c->shape;
	const SparkDeviceRoutedPoly *py = c->extra;
	if (!py || s->weighted || py->params.bytes < 16ULL * s->experts)
		return SparkDeviceStageRefuse(st, SPARK_STATUS_UNSUPPORTED, "invalid PolyNorm routed FFN parameters");
	return LayerRoutedFfn(st, q, c);
}

static SparkStatus LayerExperts(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const SparkDeviceExpertsShape *s = c->shape;
	const SparkDeviceExpertsWeights *w = c->weights;
	const SparkDeviceExpertsScratch *sc = c->scratch;
	const SparkDeviceStepTensors *tn = c->step;
	const uint32_t hid = st->shape->hidden, rows = tn->rows;
	if (s->output_f32)
		return SparkDeviceStageRefuse(st, SPARK_STATUS_UNSUPPORTED, "softmax-routed experts combine BF16 outputs");
	const SparkBranchNormParams rn = {.rows = rows, .dimension = hid, .branch_stride = hid, .hidden_stride = hid,
		.epsilon = s->epsilon, .output_scale = (float)(1.0 / sqrt((double)hid))};
	SparkRouteParams rt = {.rows = rows, .experts = s->experts, .top_k = s->top_k,
		.width = hid, .logit_stride = s->experts};
	const SparkNormParams nm = {.rows = rows, .dimension = hid, .input_stride = hid, .output_stride = hid,
		.epsilon = s->epsilon, .round_first = st->shape->norm_round_first};
	SparkTensor pin;
	SparkStatus status = SparkOpsRmsNormScaled(st->ops, q, tn->hidden, w->router_scale, sc->routed, &rn);
	LAY_OK(SparkDeviceLinear(st, q, sc->routed, hid, w->router, sc->logits, s->experts, rows, hid, s->experts));
	if (tn->route_override_width)
		LAY_OK(ExpertsOverride(st, s, tn, c->u[0], &pin));
	LAY_OK(SparkOpsRouteTopk(st->ops, q, sc->logits, w->expert_scale,
		tn->route_override_width ? &pin : 0, sc->experts, sc->weights, &rt));
	LAY_OK(SparkOpsRmsNormResidual(st->ops, q, tn->hidden, 0, w->input_norm, sc->normed, &nm));
	LAY_OK(ExpertsRoutedRun(st, q, c, sc->normed, &rt));
	LAY_OK(s->weight_after_down ? SparkOpsRouteCombineWeighted(st->ops, q, sc->out, sc->weights, c->t[0], &rt)
		: SparkOpsRouteCombine(st->ops, q, sc->out, c->t[0], &rt));
	return status;
}

static SparkStatus LayerSigExperts(SparkDeviceStage *st, SparkDeviceQueue *q, const SparkLayerCall *c)
{
	const SparkDeviceExpertsShape *s = c->shape;
	const SparkDeviceExpertsWeights *w = c->weights;
	const SparkDeviceExpertsScratch *sc = c->scratch;
	const SparkDeviceStepTensors *tn = c->step;
	const uint32_t hid = st->shape->hidden, rows = tn->rows;
	const SparkGemvParams rp = {.rows = rows, .input_dimension = hid, .output_dimension = s->experts,
		.input_stride = hid, .output_stride = s->experts, .output_f32 = 1u,
		.projection = st->shape->projection, .row_exact = st->step_exact};
	SparkRouteParams rt = {.rows = rows, .experts = s->experts, .top_k = s->top_k, .width = hid,
		.logit_stride = s->experts, .scale = s->routed_scale, .round_logits = s->round_logits,
		.groups = s->groups, .topk_groups = s->topk_groups};
	SparkTensor pin;
	SparkStatus status = SparkOpsLinear(st->ops, q, c->t[0], w->router, sc->logits, &rp);
	if (tn->route_override_width)
		LAY_OK(ExpertsOverride(st, s, tn, c->u[0], &pin));
	LAY_OK(tn->route_override_width
		? SparkOpsRouteSigmoidPinned(st->ops, q, sc->logits, w->bias, pin, sc->experts, sc->weights, &rt)
		: SparkOpsRouteSigmoid(st->ops, q, sc->logits, w->bias, sc->experts, sc->weights, &rt));
	LAY_OK(ExpertsRoutedRun(st, q, c, c->t[0], &rt));
	if (s->output_f32 && !s->weight_after_down)
		return SparkDeviceStageRefuse(st, SPARK_STATUS_UNSUPPORTED, "FP32 partials require weight_after_down");
	const uint32_t cm = (s->output_f32 ? 7u : 2u) | !!s->weight_after_down;
	LAY_OK(SPARK_OM(st->ops, q, 30, cm, &rt, sc->out, c->t[2], s->weight_after_down ? sc->weights : c->t[1], c->t[1]));
	return status;
}


SparkStatus SparkDeviceExpertsBind(SparkDeviceStage *st, const SparkStageRunnerDeviceWeights *w, uint32_t layer,
	const SparkDeviceExpertsShape *s, SparkDeviceExpertsWeights *b)
{
	return SPARK_LB(27, st, w, layer, s, b);
}

SparkStatus SparkDeviceSigmoidExpertsBind(SparkDeviceStage *st, const SparkStageRunnerDeviceWeights *w, uint32_t layer,
	const SparkDeviceExpertsShape *s, SparkDeviceExpertsWeights *b)
{
	return SPARK_LB(28, st, w, layer, s, b);
}

#endif
