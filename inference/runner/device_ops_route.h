#ifndef SPARKPIPE_INFERENCE_RUNNER_DEVICE_OPS_ROUTE_H
#define SPARKPIPE_INFERENCE_RUNNER_DEVICE_OPS_ROUTE_H

static SparkStatus OpsAddRows(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const uint32_t *u = c->u;
	if (!u[0] || !u[1] || u[2] < u[1] || u[3] < u[1])
		return OpsRefuse("add_rows", "rows and covering strides required");
	const SparkSiluMulParams p = {.rows = u[0], .dimension = u[1], .input_stride = u[2], .output_stride = u[3]};
	const OpsGrid g = {SPARK_OPS_ADD_ROWS, OpsVecGrid(u[1], 8u), u[0], 1u, 256u, sizeof(p), &p};
	return OPS_RUN(o, q, g, {c->t[0], OpsRowsBytes(u[0], u[2], u[1], 2u), OPS_RW},
		{c->t[1], OpsRowsBytes(u[0], u[3], u[1], 2u), OPS_R});
}

static uint32_t OpsGatedKern(uint32_t act, uint32_t routed, float limit, SparkOpsKernel *out)
{
	static const SparkOpsKernel dense_k[7] = {
		SPARK_OPS_SILU_MUL, SPARK_OPS_GELU_TANH_MUL, SPARK_OPS_SILU_ROUNDED_MUL, SPARK_OPS_SILU_CLAMP_MUL,
		SPARK_OPS_SILU_GATE_LIMIT_MUL, SPARK_OPS_SITU_MUL, SPARK_OPS_SILU_ROUNDED_CLAMP_MUL};
	static const SparkOpsKernel route_k[6] = {
		SPARK_OPS_SILU_MUL_ROUTED, SPARK_OPS_GELU_TANH_MUL_ROUTED, SPARK_OPS_KERNEL_COUNT,
		SPARK_OPS_SILU_CLAMP_MUL_ROUTED, SPARK_OPS_SILU_GATE_LIMIT_MUL_ROUTED, SPARK_OPS_KERNEL_COUNT};
	static const uint8_t acts[7] = {
		SPARK_GATED_SILU, SPARK_GATED_GELU_TANH, SPARK_GATED_SILU_ROUNDED, SPARK_GATED_SILU_CLAMP,
		SPARK_GATED_SILU_GATE_LIMIT, SPARK_GATED_SITU, SPARK_GATED_SILU_ROUNDED_CLAMP};
	const uint32_t max_i = routed ? 5u : 7u;
	for (uint32_t i = 0u; i < max_i; i++)
	{
		if (act != acts[i])
			continue;
		const SparkOpsKernel k = routed ? route_k[i] : dense_k[i];
		if (k == SPARK_OPS_KERNEL_COUNT || (i >= 3u && !(limit > 0.0f)))
			return 0u;
		*out = k;
		return 1u;
	}
	return 0u;
}

static SparkStatus OpsGated(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkSiluMulParams *p = c->p;
	const uint32_t act = c->u[0], routed = c->u[1];
	SparkOpsKernel k = SPARK_OPS_SILU_MUL;
	if (!p->rows || !p->dimension || p->input_stride < 2u * p->dimension || !OpsGatedKern(act, routed, p->limit, &k))
		return OpsRefuse("gated_mul", "invalid gated_mul geometry or activation");
	const OpsGrid g = {k, OpsVecGrid(p->dimension, 8u), p->rows, 1u, 256u, sizeof(*p), p};
	const uint64_t ib = OpsRowsBytes(p->rows, p->input_stride, 2u * p->dimension, 2u);
	const uint64_t ob = OpsRowsBytes(p->rows, p->output_stride, p->dimension, 2u);
	if (routed)
		return OPS_RUN(o, q, g, {c->t[0], ib, OPS_R}, {c->t[1], 4ULL * p->rows, OPS_R}, {c->t[2], ob, OPS_W});
	const OpsSlot slots[2] = {{c->t[0], ib, OPS_R}, {c->t[1], ob, OPS_W}};
	const SparkStatus st = OpsCheckSlots("gated_mul", slots, 2u);
	if (st != SPARK_STATUS_OK)
		return st;
	const uint32_t fast = act == SPARK_GATED_SILU && p->input_stride == 2u * p->dimension
		&& p->output_stride == p->dimension && o->skl2_kernels[SPARK_OPS_SKL2_SWIGLU];
	if (fast && OpsSkl2Direct(c->t[0]) && OpsSkl2Direct(c->t[1]))
	{
		const uint64_t ai = OpsSkl2Addr(c->t[0]), ao = OpsSkl2Addr(c->t[1]);
		const uint8_t gf = 1u;
		const void *vals[4] = {&ai, &ao, &p->dimension, &gf};
		const OpsGrid sg = {(SparkOpsKernel)SPARK_OPS_SKL2_SWIGLU, p->rows, 1u, 1u, 256u, 0u, 0};
		if (OpsSkl2Launch(o, q, &sg, vals, 4u) == SPARK_STATUS_OK) return SPARK_STATUS_OK;
	}
	return OpsExec(o, q, &g, slots, 2u);
}

static SparkStatus OpsRmsBranches(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkBranchNormParams *p = c->p;
	const uint64_t wb = 4ULL * p->dimension, bb = OpsRowsBytes(p->rows, p->branch_stride, p->dimension, 2u);
	if (!p->rows || !p->dimension || p->dimension > SPARK_BRANCH_NORM_MAX_DIMENSION)
		return OpsRefuse("rmsnorm_branches", "invalid rows or dimension");
	if ((p->branches != 1u && p->branches != 2u) || (!!p->has_scalar != !!c->opt[3]))
		return OpsRefuse("rmsnorm_branches", "invalid branch count or scalar flag");
	if (p->branches == 2u && (!c->opt[0] || !c->opt[1] || !c->opt[2]))
		return OpsRefuse("rmsnorm_branches", "two branches require branch and weights");
	const OpsGrid g = {SPARK_OPS_RMSNORM_BRANCHES, p->rows, 1u, 1u, OpsThreads(p->dimension, 1024u), sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], OpsRowsBytes(p->rows, p->hidden_stride, p->dimension, 2u), OPS_RW},
		{c->t[1], bb, OPS_R}, OPS_OPT(c->opt[0], c->t[1], bb, OPS_R), OPS_OPT(c->opt[1], c->t[2], wb, OPS_R),
		OPS_OPT(c->opt[2], c->t[2], wb, OPS_R), {c->t[2], wb, OPS_R},
		OPS_OPT(c->opt[3], c->t[2], p->has_scalar == 2u ? wb : 4u, OPS_R));
}

static SparkStatus OpsRmsScaled(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkBranchNormParams *p = c->p;
	if (!p->rows || !p->dimension)
		return OpsRefuse("rmsnorm_scaled", "rows and dimension required");
	const OpsGrid g = {SPARK_OPS_RMSNORM_SCALED, p->rows, 1u, 1u, OpsThreads(p->dimension, 1024u), sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], OpsRowsBytes(p->rows, p->branch_stride, p->dimension, 2u), OPS_R},
		{c->t[1], 4ULL * p->dimension, OPS_R},
		{c->t[2], OpsRowsBytes(p->rows, p->hidden_stride, p->dimension, 2u), OPS_W});
}

static SparkStatus OpsScale(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const uint32_t elem = c->u[0];
	if (!c->u64)
		return OpsRefuse("scale", "count required");
	const SparkScaleParams p = {.count = c->u64, c->f[0], c->f[1]};
	const OpsGrid g = {elem == 2u ? SPARK_OPS_SCALE_ROWS : SPARK_OPS_SOFTCAP_ROWS,
		OpsVecGrid(c->u64, elem == 2u ? 8u : 4u), 1u, 1u, 256u, sizeof(p), &p};
	return OPS_RUN(o, q, g, {c->t[0], c->u64 * elem, OPS_RW});
}

static uint32_t OpsRouteShapeOk(const SparkRouteParams *p)
{
	if (!p->rows || !p->experts || p->experts > SPARK_ROUTE_MAX_EXPERTS)
		return 0u;
	if (!p->top_k || p->top_k > SPARK_ROUTE_MAX_TOP_K || p->top_k > p->experts)
		return 0u;
	return p->logit_stride >= p->experts;
}

static SparkStatus OpsRouteTopk(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkRouteParams *p = c->p;
	const SparkTensor *pn = c->opt[0];
	if (!OpsRouteShapeOk(p))
		return OpsRefuse("route_topk", "invalid route_topk geometry");
	const uint64_t r4 = 4ULL * p->rows * p->top_k;
	const OpsGrid g = {pn ? SPARK_OPS_ROUTE_PINNED : SPARK_OPS_ROUTE_TOPK,
		p->rows, 1u, 1u, OpsThreads(p->experts, 256u), sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], OpsRowsBytes(p->rows, p->logit_stride, p->experts, 2u), OPS_R},
		{c->t[1], 4ULL * p->experts, OPS_R}, {c->t[2], r4, OPS_W}, {c->t[3], r4, OPS_W},
		{pn ? *pn : c->t[2], r4, pn ? OPS_R : OPS_SKIP}, OPS_BND(OpsErrorWord(o), OPS_RW));
}

static SparkStatus OpsCombine(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	static const SparkOpsKernel ks[4] = {SPARK_OPS_ROUTE_COMBINE, SPARK_OPS_ROUTE_COMBINE_WEIGHTED,
		SPARK_OPS_ROUTE_COMBINE_SHARED, SPARK_OPS_ROUTE_COMBINE_WEIGHTED_SHARED};
	const SparkRouteParams *p = c->p;
	const uint32_t mode = c->u[0];
	if (!p->rows || !p->top_k || p->top_k > SPARK_ROUTE_MAX_TOP_K || !p->width)
		return OpsRefuse("route_combine", "invalid route_combine geometry");
	const uint32_t elem = (mode & 4u) ? 4u : 2u, hw = mode & 1u, hs = (mode >> 1) & 1u;
	const SparkOpsKernel k = mode == 7u ? SPARK_OPS_ROUTE_COMBINE_WEIGHTED_SHARED_F32 : ks[mode & 3u];
	const uint64_t ob = 1ULL * p->rows * p->width * elem;
	const OpsGrid g = {k, OpsVecGrid(p->width, 16u / elem), p->rows, 1u, 256u, sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], ob * p->top_k, OPS_R},
		{hw ? c->t[2] : c->t[1], 4ULL * p->rows * p->top_k, hw ? OPS_R : OPS_SKIP},
		{hs ? c->t[2u + hw] : c->t[1], ob, hs ? OPS_R : OPS_SKIP}, {c->t[1], ob, OPS_W});
}

static SparkStatus OpsSigmoidRows(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkRouteParams *p = c->p;
	if (!p->rows || !p->width || !p->logit_stride)
		return OpsRefuse("sigmoid_gate_rows", "rows, width and logit_stride required");
	const OpsGrid g = {SPARK_OPS_SIGMOID_GATE_ROWS, OpsVecGrid(p->width, 8u), p->rows, 1u, 256u, sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], 2ULL * p->rows * p->width, OPS_RW},
		{c->t[1], OpsRowsBytes(p->rows, p->logit_stride, 1u, 2u), OPS_R});
}

static uint32_t OpsRouteGroupsOk(const SparkRouteParams *p)
{
	if (p->groups <= 1u)
		return 1u;
	if (p->groups > SPARK_ROUTE_MAX_GROUPS || p->experts % p->groups != 0u || p->experts / p->groups < 2u)
		return 0u;
	return p->topk_groups && p->topk_groups <= p->groups && p->top_k <= p->topk_groups * (p->experts / p->groups);
}

static SparkStatus OpsRouteScore(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkRouteParams *p = c->p;
	const uint32_t pin = c->u[0];
	if (!OpsRouteShapeOk(p) || !OpsRouteGroupsOk(p))
		return OpsRefuse("route_sigmoid", "invalid route_sigmoid geometry");
	SparkRouteParams lp = *p;
	if (lp.scale == 0.0f)
		lp.scale = 1.0f;
	const uint64_t r4 = 4ULL * p->rows * p->top_k;
	const OpsSlot slots[5] = {{c->t[0], OpsRowsBytes(p->rows, p->logit_stride, p->experts, 4u), OPS_R},
		{c->t[1], 4ULL * p->experts, OPS_R}, {c->t[2], r4, OPS_W}, {c->t[3], r4, OPS_W},
		{pin ? c->t[4] : c->t[2], r4, pin ? OPS_R : OPS_SKIP}};
	const SparkStatus st = OpsCheckSlots("route_sigmoid", slots, 5u);
	if (st != SPARK_STATUS_OK)
		return st;
	if (p->score > SPARK_ROUTE_SCORE_SOFTMAX)
		return OpsRefuse("route_sigmoid", "unsupported score mode");
	static const SparkOpsKernel ks[4] = {SPARK_OPS_ROUTE_SIGMOID, SPARK_OPS_ROUTE_SQRT_SOFTPLUS,
		SPARK_OPS_ROUTE_SIGMOID_PINNED, SPARK_OPS_ROUTE_SQRT_SOFTPLUS_PINNED};
	const OpsGrid g = {ks[(pin ? 2u : 0u) + (p->score == SPARK_ROUTE_SCORE_SQRT_SOFTPLUS)],
		p->rows, 1u, 1u, 256u, sizeof(lp), &lp};
	return OpsExec(o, q, &g, slots, 5u);
}

static SparkStatus OpsRmsBf16(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkNormParams *p = c->p;
	if (!p->rows || !p->dimension || p->has_addend)
		return OpsRefuse("rmsnorm_bf16", "rows, dimension and no residual required");
	const OpsSlot slots[3] = {{c->t[0], OpsRowsBytes(p->rows, p->input_stride, p->dimension, 2u), OPS_R},
		{c->t[1], 2ULL * p->dimension, OPS_R},
		{c->t[2], OpsRowsBytes(p->rows, p->output_stride, p->dimension, 2u), OPS_W}};
	const SparkStatus st = OpsCheckSlots("rmsnorm_bf16", slots, 3u);
	if (st != SPARK_STATUS_OK)
		return st;
	const uint32_t skl2 = o->skl2_kernels[SPARK_OPS_SKL2_RMS_BF16] && p->input_stride == p->output_stride;
	if (skl2 && OpsSkl2Direct(c->t[0]) && OpsSkl2Direct(c->t[1]) && OpsSkl2Direct(c->t[2]))
	{
		const uint64_t ai = OpsSkl2Addr(c->t[0]), aw = OpsSkl2Addr(c->t[1]), ao = OpsSkl2Addr(c->t[2]);
		const void *vals[6] = {&ai, &aw, &ao, &p->dimension, &p->input_stride, &p->epsilon};
		const OpsGrid sg = {(SparkOpsKernel)SPARK_OPS_SKL2_RMS_BF16, p->rows, 1u, 1u, 256u, 0u, 0};
		if (OpsSkl2Launch(o, q, &sg, vals, 6u) == SPARK_STATUS_OK) return SPARK_STATUS_OK;
	}
	const OpsGrid g = {SPARK_OPS_RMSNORM_BF16, p->rows, 1u, 1u, OpsThreads(p->dimension, 1024u), sizeof(*p), p};
	return OpsExec(o, q, &g, slots, 3u);
}

static SparkStatus OpsAttnRes(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkAttnResParams *p = c->p;
	const uint32_t mix = c->u[0];
	const uint32_t bad_src = !p->sources || p->sources > SPARK_ATTNRES_MAX_SOURCES || p->score_stride < p->sources;
	if (!p->rows || !p->dimension || bad_src)
		return OpsRefuse("attnres", "invalid attnres dimensions");
	const uint64_t rb = 2ULL * p->rows * p->dimension, sb = 4ULL * p->rows * p->score_stride;
	OpsGrid g = {SPARK_OPS_ATTNRES_SCORE, p->rows, p->sources, 1u, OpsThreads(p->dimension, 1024u), sizeof(*p), p};
	if (mix)
		g = (OpsGrid){SPARK_OPS_ATTNRES_MIX, OpsVecGrid(p->dimension, 8u), p->rows, 1u, 256u, sizeof(*p), p};
	return OPS_RUN(o, q, g,
		{p->sources > 1u ? c->t[0] : c->t[1], (p->sources - 1u) * rb, OPS_R | (p->sources > 1u ? 0u : OPS_SKIP)},
		{c->t[1], rb, OPS_R}, {c->t[3u - mix], mix ? sb : 2ULL * p->dimension, OPS_R},
		{c->t[2u + mix], mix ? rb : sb, OPS_W});
}

static uint32_t OpsRoutedKind(const SparkGemvParams *p, uint32_t raw_c, uint32_t ec, uint32_t *kind_out)
{
	static const uint8_t grps[5] = {8, SPARK_FP8_SCALE_K, SPARK_MXFP8_GROUP, SPARK_MXFP4_GROUP, SPARK_NVFP4_CHUNK};
	const uint32_t mx = p->scale_group == SPARK_MXFP8_GROUP;
	const uint32_t kind = !raw_c ? 0u : (raw_c == 1u ? 1u + mx : raw_c + 1u);
	*kind_out = kind;
	if (!p->rows || !p->input_dimension || !p->output_dimension)
		return 0u;
	if (!p->route_divisor || !ec || p->input_dimension % grps[kind] != 0u)
		return 0u;
	if ((p->input_stride & 7u) || p->input_stride < p->input_dimension)
		return 0u;
	return (!kind || !p->output_f32) && (raw_c != 1u || !p->scale_group || mx);
}

static SparkStatus OpsRoutedLaunch(SparkDeviceOps *o, SparkDeviceQueue *q, uint32_t kd, uint32_t raw_c,
	const SparkOpsCall *c)
{
	static const uint8_t sg[5] = {1, SPARK_FP8_SCALE_K, SPARK_MXFP8_GROUP, SPARK_MXFP4_GROUP, SPARK_NVFP4_GROUP};
	static const uint8_t sk[5] = {SPARK_OPS_SKL2_GRP_BF16, SPARK_OPS_SKL2_GRP_FP8, SPARK_OPS_SKL2_GRP_MXFP8, 99, 99};
	static const uint8_t ks[5] = {SPARK_OPS_GEMV_ROUTED, SPARK_OPS_GEMV_FP8_ROUTED,
		SPARK_OPS_GEMV_MXFP8_ROUTED, SPARK_OPS_GEMV_MXFP4_ROUTED, SPARK_OPS_GEMV_NVFP4_ROUTED};
	const SparkGemvParams *p = c->p;
	const SparkTensor *t = c->t;
	SparkGemvParams lp = *p;
	if (raw_c == 1u)
		lp.scale_stride = p->input_dimension / sg[kd];
	const SparkStatus ast = OpsSkl2AgxMoe(o, q, kd, c);
	if (ast != SPARK_STATUS_UNSUPPORTED)
		return ast;
	const SparkTensor *ts[5] = {&t[0], &t[1], raw_c == 1u ? &t[4] : 0, &t[2], &t[3]};
	if (sk[kd] < SPARK_OPS_SKL2_COUNT && OpsSkl2Linear(o, q, sk[kd], &lp, ts) == SPARK_STATUS_OK)
		return SPARK_STATUS_OK;
	const uint32_t tile = kd == 4u ? 128u / SPARK_NVFP4_LANES(p->input_dimension / SPARK_NVFP4_CHUNK)
		: SPARK_GEMV_OUTPUTS;
	const OpsSlot binds[6] = {OPS_BND(t[0], OPS_R), OPS_BND(t[1], OPS_R),
		{t[4], 0u, (kd ? OPS_R : 0u) | OPS_SKIP}, {t[5], 0u, (kd == 4u ? OPS_R : 0u) | OPS_SKIP},
		OPS_BND(t[2], OPS_W), OPS_BND(t[3], OPS_R)};
	const OpsGrid g = {(SparkOpsKernel)(p->output_f32 ? SPARK_OPS_GEMV_ROUTED_F32 : ks[kd]),
		(p->output_dimension + tile - 1u) / tile, p->rows, 1u, 128u, sizeof(lp), &lp};
	return OpsExec(o, q, &g, binds, 6u);
}

static SparkStatus OpsRouted(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	static const uint8_t sg[5] = {1, SPARK_FP8_SCALE_K, SPARK_MXFP8_GROUP, SPARK_MXFP4_GROUP, SPARK_NVFP4_GROUP};
	static const uint8_t sb[5] = {0, 4, 1, 1, 1}, ws[5] = {0, 1, 1, 2, 2};
	const SparkGemvParams *p = c->p;
	const SparkTensor *t = c->t;
	uint32_t kd = 0u;
	if (!OpsRoutedKind(p, c->u[0], c->u[1], &kd))
		return OpsRefuse("linear_routed", "invalid routed linear geometry");
	const uint32_t K = p->input_dimension, N = p->output_dimension;
	const uint32_t srcs = (p->rows + p->route_divisor - 1u) / p->route_divisor;
	const uint64_t nk = 1ULL * c->u[1] * N * K;
	const OpsSlot slots[6] = {{t[0], OpsRowsBytes(srcs, p->input_stride, K, 2u), 0u},
		{t[1], (2ULL * nk) >> ws[kd], 0u}, {t[4], (nk / sg[kd]) * sb[kd], kd ? 0u : OPS_SKIP},
		{t[5], 4ULL * c->u[1], kd == 4u ? 0u : OPS_SKIP},
		{t[2], OpsRowsBytes(p->rows, p->output_stride, N, p->output_f32 ? 4u : 2u), 0u},
		{t[3], 4ULL * p->rows, 0u}};
	const SparkStatus chk = OpsCheckSlots("linear_routed", slots, 6u);
	return chk != SPARK_STATUS_OK ? chk : OpsRoutedLaunch(o, q, kd, c->u[0], c);
}

#endif
