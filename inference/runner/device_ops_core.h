#ifndef SPARKPIPE_INFERENCE_RUNNER_DEVICE_OPS_CORE_H
#define SPARKPIPE_INFERENCE_RUNNER_DEVICE_OPS_CORE_H

#define OPS_DECODE_ROWS_PER_SEQUENCE 8u
#define OPS_GEMM_ROWS 128u
#define OPS_GEMM_OUTPUTS 64u
#define OPS_LIBRARY_NAME "sparkpipe_kernels.metallib"
#define OPS_SKL2_SEG_BASE 0x6000000000000000ull
#define OPS_R SPARK_DEVICE_BIND_READ
#define OPS_W SPARK_DEVICE_BIND_WRITE
#define OPS_RW (SPARK_DEVICE_BIND_READ | SPARK_DEVICE_BIND_WRITE)
#define OPS_SKIP 8u
#define OPS_BND(t, m) {t, 0u, (m) | OPS_SKIP}
#define OPS_OPT(p, fb, nb, m) {(p) ? *(p) : (fb), nb, (m) | ((p) ? 0u : OPS_SKIP)}
#define OPS_CHK_IF(c, t, nb) {t, nb, (c) ? 0u : OPS_SKIP}
#define OPS_SEQ_SLOTS(seq, tree) ((tree) ? 1ULL : 1ULL * (seq))

static const char *const ops_skl2_files[3] = {"NormSkl2.skl2bin", "LinearSkl2.skl2bin", "AgxMoeSkl2.skl2bin"};
static const struct
{
	uint32_t lib;
	const char *name;
} ops_skl2_specs[SPARK_OPS_SKL2_COUNT] = {
	{0u, "fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8"},
	{0u, "fused_residual_rmsnorm_f32_round_pdl_bf16x8"},
	{0u, "bf16_rmsnorm_pdl_bf16x8"}, {0u, "lm_silu_mul_pdl_bf16x8"},
	{1u, "std_linear_skinny_dense_bf16"}, {1u, "std_linear_skinny_dense_fp8"},
	{1u, "std_linear_skinny_dense_fp8_r1"}, {1u, "std_linear_skinny_dense_mxfp8"},
	{1u, "std_linear_skinny_dense_mxfp8_r1"}, {1u, "std_linear_skinny_grouped_bf16"},
	{1u, "std_linear_skinny_grouped_fp8"}, {1u, "std_linear_skinny_grouped_mxfp8"},
	{2u, "agx_moe_bfloat_tile"}, {2u, "agx_moe_fp8_b128_tile"},
	{2u, "agx_moe_e4m3_tile"}, {2u, "agx_moe_mxfp4_tile"}
};

static const char *const ops_kernel_names[SPARK_OPS_KERNEL_COUNT] = {
	"spark_gather_rows", "spark_rmsnorm_residual", "spark_rmsnorm_gate", "spark_head_rmsnorm_rope",
	"spark_gemv_r1", "spark_gemv_r2", "spark_gemv_r4", "spark_gemv_r8",
	"spark_gemv_f32_r1", "spark_gemv_f32_r2", "spark_gemv_f32_r4", "spark_gemv_f32_r8",
	"spark_gemv_fp8_r1", "spark_gemv_fp8_r2", "spark_gemv_fp8_r4", "spark_gemv_fp8_r8",
	"spark_dequant_fp8", "spark_gemm", "spark_gemm_f32", "spark_gemm_rows16", "spark_gemm_rows32",
	"spark_gemm_reduce", "spark_causal_conv_silu", "spark_gated_delta_prepare", "spark_gated_delta_rule",
	"spark_kv_store_paged", "spark_attention_decode_d256", "spark_attention_decode_d512",
	"spark_attention_decode_d128", "spark_attention_decode_d192v128", "spark_attention_decode_d576v512",
	"spark_attention_decode_d64", "spark_attention_decode_d192",
	"spark_attention_prefill_blocks_d256", "spark_attention_prefill_blocks_d512",
	"spark_attention_prefill_blocks_d128", "spark_attention_prefill_blocks_d192v128",
	"spark_attention_prefill_blocks_d576v512", "spark_attention_prefill_blocks_d64",
	"spark_attention_prefill_blocks_d192",
	"spark_attention_combine_d256", "spark_attention_combine_d512", "spark_attention_combine_d128",
	"spark_attention_combine_d192v128", "spark_attention_combine_d576v512", "spark_attention_combine_d64",
	"spark_attention_combine_d192",
	"spark_silu_mul", "spark_gelu_tanh_mul", "spark_silu_mul_routed", "spark_gelu_tanh_mul_routed",
	"spark_rmsnorm_branches", "spark_rmsnorm_scaled", "spark_scale_rows", "spark_softcap_rows",
	"spark_route_topk", "spark_route_pinned", "spark_route_combine", "spark_gemv_routed",
	"spark_gemv_mxfp4_routed", "spark_add_rows", "spark_logprob_rows", "spark_stream_read",
	"spark_silu_rounded_mul", "spark_route_combine_weighted", "spark_route_sigmoid_topk", "spark_rmsnorm_bf16",
	"spark_hyper_expand", "spark_group_rmsnorm", "spark_hyper_gate", "spark_hyper_mix",
	"spark_hyper_inject_weights", "spark_hyper_inject", "spark_hyper_key_gate", "spark_hyper_add",
	"spark_gemv_nvfp4_routed", "spark_route_combine_shared", "spark_sigmoid_gate_rows",
	"spark_ngram_hash", "spark_ngram_gather_fp8", "spark_ngram_history",
	"spark_route_local", "spark_rank_sum_bf16", "spark_rank_max_u64", "spark_rank_rows", "spark_head_gate",
	"spark_channel_delta_prepare", "spark_silu_clamp_mul", "spark_silu_clamp_mul_routed",
	"spark_silu_gate_limit_mul", "spark_silu_gate_limit_mul_routed",
	"spark_gemv_mxfp8_r1", "spark_gemv_mxfp8_r2", "spark_gemv_mxfp8_r4", "spark_gemv_mxfp8_r8",
	"spark_dequant_mxfp8", "spark_gemv_mxfp8_routed",
	"spark_hc_mix8", "spark_hc_mix4", "spark_hc_post", "spark_hc_site", "spark_hc_post_comb",
	"spark_stream_mean", "spark_gemv_fp8_routed", "spark_situ_mul", "spark_attnres_score", "spark_attnres_mix",
	"spark_gemm_fp8_blocks", "spark_gemm_mxfp8_blocks", "spark_route_sqrt_softplus_topk", "spark_block_qdq",
	"spark_kv_compress", "spark_kv_compress_save", "spark_compressed_positions", "spark_hc_site_lagged",
	"spark_hc_post_comb_f32", "spark_hc_collapse", "spark_stream_key_gate", "spark_kv_store_paged_skip",
	"spark_attention_decode_extra_d512", "spark_attention_combine_extra_d512",
	"spark_ngram_hash_mapped", "spark_ngram_gather_e8m0", "spark_ngram_history_mapped", "spark_poly_norm_mul",
	"spark_differential_gate", "spark_hc_site_clamped", "spark_route_combine_weighted_shared", "spark_kv_move_paged",
	"spark_route_sigmoid_pinned", "spark_route_sqrt_softplus_pinned", "spark_silu_rounded_clamp_mul",
	"spark_rank_sum_f32", "spark_gemv_routed_f32", "spark_route_combine_weighted_shared_f32", "spark_sample_rows",
	"spark_indexer_store_keys", "spark_indexer_score", "spark_indexer_topk",
	"spark_attention_decode_gather_d256", "spark_attention_decode_gather_d512",
	"spark_attention_decode_gather_d128", "spark_attention_decode_gather_d192v128",
	"spark_attention_decode_gather_d576v512", "spark_attention_decode_gather_d64",
	"spark_attention_decode_gather_d192",
	"spark_attention_combine_gather_d256", "spark_attention_combine_gather_d512",
	"spark_attention_combine_gather_d128", "spark_attention_combine_gather_d192v128",
	"spark_attention_combine_gather_d576v512", "spark_attention_combine_gather_d64",
	"spark_attention_combine_gather_d192",
	"spark_indexer_score_pooled", "spark_indexer_expand_pools", "spark_indexer_pool_keys",
	"spark_attention_decode_extra_gather_d512", "spark_indexer_block_max", "spark_indexer_candidate_mask",
	"spark_gemm_rows64", "spark_attention_decode_gqa4_d256", "spark_attention_decode_gqa6_d256",
	"spark_attention_decode_gqa4_d128", "spark_attention_decode_gqa4_d512", "spark_attention_decode_gqa4_d576v512",
	"spark_attention_decode_gather_gqa4_d576v512", "spark_ssm_scan", "spark_ssm_norm_gate", "spark_pos_head_scale",
	"spark_layernorm_bf16", "spark_rmsnorm_affine", "spark_kv_compress_window", "spark_hadamard_128",
	"spark_moe_group_meta"
};

typedef struct OpsSlot
{
	SparkTensor t;
	uint64_t need, acc;
} OpsSlot;

typedef struct OpsGrid
{
	SparkOpsKernel kernel;
	uint32_t gx, gy, gz, threads, param_bytes;
	const void *params;
} OpsGrid;

static SparkStatus OpsRefuse(const char *op, const char *reason)
{
	fprintf(stderr, "device_ops: %s refused: %s\n", op, reason);
	return SPARK_STATUS_INVALID_ARGUMENT;
}

static uint32_t OpsCapSlots(SparkTensor t, uint64_t slot_bytes)
{
	const uint64_t n = slot_bytes ? t.bytes / slot_bytes : 0u;
	return n > UINT32_MAX ? UINT32_MAX : (uint32_t)n;
}

static uint64_t OpsRowsBytes(uint32_t rows, uint32_t stride, uint32_t width, uint32_t elem)
{
	return (1ULL * (rows - 1u) * stride + width) * elem;
}

static uint32_t OpsVecGrid(uint64_t elems, uint32_t vec)
{
	return (uint32_t)(((elems + vec - 1u) / vec + 255u) / 256u);
}

static uint32_t OpsThreads(uint32_t width, uint32_t limit)
{
	const uint32_t aligned = (width + 31u) & ~31u;
	return aligned > limit ? limit : aligned;
}

static SparkDeviceBinding OpsBind(SparkTensor t, uint32_t acc)
{
	return (SparkDeviceBinding){t.range, t.bytes, acc};
}

static SparkTensor OpsErrorWord(SparkDeviceOps *ops)
{
	return SparkTensorAt(&ops->error, 0u, 4u);
}

SparkTensor SparkTensorAt(const SparkDeviceBuffer *buffer, uint64_t offset, uint64_t bytes)
{
	return (SparkTensor){{buffer, offset}, bytes};
}

SparkTensor SparkTensorSlice(SparkTensor tensor, uint64_t offset, uint64_t bytes)
{
	SparkTensor slice = tensor;
	slice.range.offset += offset;
	slice.bytes = (offset <= tensor.bytes && bytes <= tensor.bytes - offset) ? bytes : 0u;
	return slice;
}

static SparkStatus OpsLaunchGrid(SparkDeviceOps *ops, SparkDeviceQueue *q, const OpsGrid *g,
	const SparkDeviceBinding *binds, uint32_t count)
{
	SparkDeviceLaunch launch = {.groups = {g->gx, g->gy, g->gz ? g->gz : 1u}, .threads = {g->threads, 1u, 1u},
		.constants = g->params, .constant_bytes = g->param_bytes,
		.bindings = binds, .binding_count = count};
	const SparkStatus st = SparkDeviceKernelLaunch(q, ops->kernels[g->kernel], &launch);
	if (st != SPARK_STATUS_OK)
		fprintf(stderr, "device_ops: %s launch failed: %s\n",
			ops_kernel_names[g->kernel], SparkDeviceLastError()->text);
	return st;
}

static SparkStatus OpsCheckSlots(const char *op, const OpsSlot *slots, uint32_t n)
{
	for (uint32_t i = 0u; i < n; i++)
	{
		if (slots[i].acc & OPS_SKIP)
			continue;
		if (!slots[i].t.range.buffer || slots[i].t.bytes < slots[i].need || !slots[i].need)
		{
			fprintf(stderr, "device_ops: %s refused: tensor #%u holds %" PRIu64 " bytes, needs %" PRIu64 "\n",
				op, i, slots[i].t.bytes, slots[i].need);
			return SPARK_STATUS_INVALID_ARGUMENT;
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus OpsExec(SparkDeviceOps *ops, SparkDeviceQueue *q, const OpsGrid *g,
	const OpsSlot *slots, uint32_t n)
{
	SparkDeviceBinding binds[16];
	uint32_t count = 0u;
	const SparkStatus st = OpsCheckSlots(ops_kernel_names[g->kernel], slots, n);
	if (st != SPARK_STATUS_OK)
		return st;
	for (uint32_t i = 0u; i < n; i++)
		if (slots[i].acc & 3u)
		{
			if (count >= sizeof(binds) / sizeof(binds[0]))
				return SPARK_STATUS_INVALID_ARGUMENT;
			binds[count++] = OpsBind(slots[i].t, (uint32_t)(slots[i].acc & 3u));
		}
	return OpsLaunchGrid(ops, q, g, binds, count);
}

#define OPS_RUN(o, q, g, ...) \
	OpsExec(o, q, &(g), (const OpsSlot[]){__VA_ARGS__}, \
		(uint32_t)(sizeof((const OpsSlot[]){__VA_ARGS__}) / sizeof(OpsSlot)))

static SparkStatus OpsLaunchRaw(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	SparkCompressParams cw;
	const void *pv = c->p;
	if (c->u[0] == SPARK_OPS_KV_COMPRESS_WINDOW && c->p && c->u[6] >= 7u)
	{
		cw = *(const SparkCompressParams *)c->p;
		const uint64_t sb = 4ULL * cw.state_stride;
		if (!sb || c->binds[3].bytes < cw.sequences * sb || c->binds[4].bytes < 4ULL * cw.rows)
			return OpsRefuse("kv_compress_window", "undersized state or positions");
		if (c->binds[5].bytes < 4ULL * (cw.sequences + 1u) || c->binds[6].bytes < 4ULL * cw.sequences)
			return OpsRefuse("kv_compress_window", "undersized sequence tables");
		cw.state_slots = (uint32_t)(c->binds[3].bytes / sb > UINT32_MAX ? UINT32_MAX : c->binds[3].bytes / sb);
		pv = &cw;
	}
	const OpsGrid g = {(SparkOpsKernel)c->u[0], c->u[1], c->u[2], c->u[3], c->u[4], c->u[5], pv};
	return OpsLaunchGrid(o, q, &g, c->binds, c->u[6]);
}

static uint32_t OpsSkl2Direct(SparkTensor t)
{
	return t.range.buffer && t.range.buffer->device && t.range.buffer->device < OPS_SKL2_SEG_BASE;
}

static uint64_t OpsSkl2Addr(SparkTensor t)
{
	return t.range.buffer->device + t.range.offset;
}

static SparkStatus OpsSkl2Launch(SparkDeviceOps *ops, SparkDeviceQueue *q, const OpsGrid *g,
	const void *const *vals, uint32_t count)
{
	SparkDeviceKernel *k = ops->skl2_kernels[g->kernel];
	SparkDeviceKernelInfo info;
	uint8_t buf[512];
	if (!k || SparkDeviceKernelGetInfo(k, &info) != SPARK_STATUS_OK)
		return SPARK_STATUS_UNSUPPORTED;
	if (info.parameter_count != count || info.parameter_bytes > sizeof(buf))
		return SPARK_STATUS_UNSUPPORTED;
	memset(buf, 0, sizeof(buf));
	for (uint32_t i = 0u; i < count; i++)
		memcpy(buf + info.parameters[i].offset, vals[i], info.parameters[i].bytes);
	SparkDeviceLaunch launch = {.groups = {g->gx, g->gy, g->gz ? g->gz : 1u}, .threads = {g->threads, 1u, 1u},
		.constants = buf, .constant_bytes = info.parameter_bytes};
	const SparkStatus st = SparkDeviceKernelLaunch(q, k, &launch);
	if (st == SPARK_STATUS_OK)
		ops->skl2_launches++;
	return st;
}

static void OpsSkl2Open(SparkDeviceOps *ops, const char *library_path)
{
	const char *env = getenv("SPARK_METAL_NO_SKL2"), *slash = strrchr(library_path, '/');
	char path[PATH_MAX];
	if ((env && strcmp(env, "1") == 0) || !slash)
		return;
	for (uint32_t i = 0u; i < 3u; i++)
		if (snprintf(path, sizeof(path), "%.*s/%s", (int32_t)(slash - library_path),
				library_path, ops_skl2_files[i]) < (int32_t)sizeof(path))
			(void)SparkDeviceLibraryLoad(&ops->skl2_libs[i], path, "device ops skl2");
	for (uint32_t i = 0u; i < SPARK_OPS_SKL2_COUNT; i++)
		if (ops->skl2_libs[ops_skl2_specs[i].lib])
			(void)SparkDeviceKernelCreate(&ops->skl2_kernels[i],
				ops->skl2_libs[ops_skl2_specs[i].lib], ops_skl2_specs[i].name);
}

SparkStatus SparkDeviceOpsOpen(SparkDeviceOps *ops, const char *library_path)
{
	memset(ops, 0, sizeof(*ops));
	SparkStatus st = SparkDeviceLibraryLoad(&ops->library, library_path, "device ops");
	for (uint32_t i = 0u; st == SPARK_STATUS_OK && i < SPARK_OPS_KERNEL_COUNT; i++)
		st = SparkDeviceKernelCreate(&ops->kernels[i], ops->library, ops_kernel_names[i]);
	if (st == SPARK_STATUS_OK)
		st = SparkDeviceAllocate(&ops->error, SPARK_DEVICE_SPACE_SHARED_COHERENT, 16u, "device ops error word");
	if (st == SPARK_STATUS_OK)
		st = SparkDeviceAllocate(&ops->partial, SPARK_DEVICE_SPACE_DEVICE_PRIVATE,
			SPARK_OPS_PARTIAL_BYTES, "device ops split partials");
	if (st == SPARK_STATUS_OK)
	{
		ops->compute_units = SparkDeviceGetProperties() ? SparkDeviceGetProperties()->compute_units : 0u;
		OpsSkl2Open(ops, library_path);
		return SPARK_STATUS_OK;
	}
	fprintf(stderr, "device_ops: cannot open %s: %s %s\n", library_path,
		SparkDeviceLastError()->operation, SparkDeviceLastError()->text);
	SparkDeviceOpsClose(ops);
	return st;
}

static void OpsLaneFree(SparkDeviceOps *lane)
{
	if (lane->error.handle)
		(void)SparkDeviceFree(&lane->error);
	if (lane->partial.handle)
		(void)SparkDeviceFree(&lane->partial);
	memset(lane, 0, sizeof(*lane));
}

void SparkDeviceOpsClose(SparkDeviceOps *ops)
{
	if (ops->skl2_launches && getenv("SPARK_SKL2_METAL_STATS"))
		fprintf(stderr, "skl2_metal: dispatched %" PRIu64 " skl2 kernel launches\n", ops->skl2_launches);
	for (uint32_t i = 0u; i < SPARK_OPS_SKL2_COUNT; i++)
		if (ops->skl2_kernels[i])
			(void)SparkDeviceKernelDestroy(ops->skl2_kernels[i]);
	for (uint32_t i = 0u; i < 3u; i++)
		if (ops->skl2_libs[i])
			(void)SparkDeviceLibraryUnload(ops->skl2_libs[i]);
	for (uint32_t i = 0u; i < SPARK_OPS_KERNEL_COUNT; i++)
		if (ops->kernels[i])
			(void)SparkDeviceKernelDestroy(ops->kernels[i]);
	if (ops->library)
		(void)SparkDeviceLibraryUnload(ops->library);
	OpsLaneFree(ops);
}

static pthread_mutex_t ops_shared_mutex = PTHREAD_MUTEX_INITIALIZER;
static SparkDeviceOps ops_shared;
static uint32_t ops_shared_users;
static SparkDeviceOps ops_lanes[SPARK_OPS_MAX_LANES];
static uint32_t ops_lane_users[SPARK_OPS_MAX_LANES];

static SparkStatus OpsSharedAcquireLocked(void)
{
	char path[PATH_MAX];
	Dl_info info;
	if (ops_shared_users)
	{
		ops_shared_users++;
		return SPARK_STATUS_OK;
	}
	const int32_t ok = dladdr((const void *)SparkDeviceInitialize, &info);
	const char *slash = (ok && info.dli_fname) ? strrchr(info.dli_fname, '/') : 0;
	if (!slash || (size_t)(slash - info.dli_fname) + sizeof(OPS_LIBRARY_NAME) + 1u >= sizeof(path))
		return OpsRefuse("acquire", "device library directory not found");
	const size_t dir_len = (size_t)(slash - info.dli_fname) + 1u;
	memcpy(path, info.dli_fname, dir_len);
	memcpy(path + dir_len, OPS_LIBRARY_NAME, sizeof(OPS_LIBRARY_NAME));
	const SparkStatus st = SparkDeviceOpsOpen(&ops_shared, path);
	if (st == SPARK_STATUS_OK)
		ops_shared_users++;
	return st;
}

static void OpsSharedReleaseLocked(void)
{
	if (ops_shared_users && --ops_shared_users == 0u)
		SparkDeviceOpsClose(&ops_shared);
}

static SparkStatus OpsLaneInitLocked(SparkDeviceOps *inst, uint32_t lane)
{
	*inst = ops_shared;
	memset(&inst->error, 0, sizeof(inst->error));
	memset(&inst->partial, 0, sizeof(inst->partial));
	inst->partial_queue = 0;
	inst->lane = lane;
	inst->skl2_launches = 0u;
	SparkStatus st = SparkDeviceAllocate(&inst->error, SPARK_DEVICE_SPACE_SHARED_COHERENT, 16u, "ops lane err");
	if (st == SPARK_STATUS_OK)
		st = SparkDeviceAllocate(&inst->partial, SPARK_DEVICE_SPACE_DEVICE_PRIVATE,
			SPARK_OPS_PARTIAL_BYTES, "ops lane partial");
	if (st == SPARK_STATUS_OK)
		ops_lane_users[lane] = 1u;
	else
	{
		OpsLaneFree(inst);
		OpsSharedReleaseLocked();
	}
	return st;
}

SparkStatus SparkDeviceOpsAcquire(SparkDeviceOps **ops)
{
	return SparkDeviceOpsAcquireLane(ops, 0u);
}

SparkStatus SparkDeviceOpsAcquireLane(SparkDeviceOps **ops, uint32_t lane)
{
	*ops = 0;
	if (lane >= SPARK_OPS_MAX_LANES)
		return OpsRefuse("acquire", "ops lane >= SPARK_OPS_MAX_LANES");
	pthread_mutex_lock(&ops_shared_mutex);
	SparkStatus st = OpsSharedAcquireLocked();
	if (st == SPARK_STATUS_OK && !lane)
		*ops = &ops_shared;
	else if (st == SPARK_STATUS_OK && ops_lane_users[lane])
	{
		ops_lane_users[lane]++;
		*ops = &ops_lanes[lane];
	}
	else if (st == SPARK_STATUS_OK)
	{
		st = OpsLaneInitLocked(&ops_lanes[lane], lane);
		if (st == SPARK_STATUS_OK)
			*ops = &ops_lanes[lane];
	}
	pthread_mutex_unlock(&ops_shared_mutex);
	return st;
}

void SparkDeviceOpsRelease(SparkDeviceOps *ops)
{
	if (!ops)
		return;
	pthread_mutex_lock(&ops_shared_mutex);
	const uint32_t in_lanes = ops >= ops_lanes && ops < ops_lanes + SPARK_OPS_MAX_LANES;
	if (in_lanes && ops != &ops_shared && ops_lane_users[ops->lane] && --ops_lane_users[ops->lane] == 0u)
		OpsLaneFree(ops);
	if (ops == &ops_shared || in_lanes)
		OpsSharedReleaseLocked();
	pthread_mutex_unlock(&ops_shared_mutex);
}

SparkStatus SparkDeviceOpsTakeError(SparkDeviceOps *ops, uint32_t *error)
{
	*error = __atomic_exchange_n((uint32_t *)ops->error.host, 0u, __ATOMIC_SEQ_CST);
	return *error ? SPARK_STATUS_IO_ERROR : SPARK_STATUS_OK;
}

static SparkStatus OpsGather(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const uint32_t *u = c->u;
	if (!u[0] || !u[1])
		return OpsRefuse("gather", "rows and width required");
	const SparkGatherParams p = {.rows = u[0], u[1], u[2], u[3], u[4]};
	const OpsGrid g = {SPARK_OPS_GATHER, (u[1] + 2047u) / 2048u, u[0], 1u, 256u, sizeof(p), &p};
	return OPS_RUN(o, q, g, {c->t[0], 2ULL * u[2] * u[1], OPS_R}, {c->t[1], 4ULL * u[0], OPS_R},
		{c->t[2], 2ULL * u[0] * u[1], OPS_W}, OPS_BND(OpsErrorWord(o), OPS_RW));
}

static SparkStatus OpsRouteLocal(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkRouteParams *p = c->p;
	const uint64_t routes = 1ULL * p->rows * p->top_k;
	if (!p->rows || !p->top_k || !p->local_experts || p->first_expert + p->local_experts > p->experts)
		return OpsRefuse("route_local", "invalid local expert range");
	const OpsGrid g = {SPARK_OPS_ROUTE_LOCAL, (uint32_t)((routes + 255u) / 256u), 1u, 1u, 256u, sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], 4ULL * routes, OPS_RW});
}

static SparkStatus OpsRankCombine(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	static const SparkOpsKernel ks[3] = {SPARK_OPS_RANK_SUM_BF16, SPARK_OPS_RANK_SUM_F32, SPARK_OPS_RANK_MAX_U64};
	static const uint8_t lb[3] = {2, 4, 8}, fb[3] = {2, 2, 8};
	const uint32_t ranks = c->u[0], kind = c->u[1];
	if (!ranks || !c->u64 || c->u64 > UINT32_MAX)
		return OpsRefuse("rank_combine", "ranks and <=2^32 elements required");
	const SparkRankParams p = {.elements = c->u64, .ranks = ranks};
	const OpsGrid g = {ks[kind], OpsVecGrid(c->u64, 16u / lb[kind]), 1u, 1u, 256u, sizeof(p), &p};
	return OPS_RUN(o, q, g, {c->t[0], 1ULL * ranks * c->u64 * lb[kind], OPS_R}, {c->t[1], c->u64 * fb[kind], OPS_W});
}

static SparkStatus OpsRankRows(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const uint32_t *u = c->u;
	const uint64_t rw = 1ULL * u[0] * u[2], bytes = 2ULL * rw * u[1];
	if (!u[0] || !u[1] || !u[2] || rw > UINT32_MAX)
		return OpsRefuse("rank_rows", "ranks, rows and width required");
	const SparkRankParams p = {.elements = 1ULL * u[1] * u[2], u[0], u[1], u[2]};
	const OpsGrid g = {SPARK_OPS_RANK_ROWS, OpsVecGrid(rw, 8u), u[1], 1u, 256u, sizeof(p), &p};
	return OPS_RUN(o, q, g, {c->t[0], bytes, OPS_R}, {c->t[1], bytes, OPS_W});
}

static SparkStatus OpsHeadGate(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkHeadGateParams *p = c->p;
	const SparkTensor *bias = c->opt[0];
	SparkHeadGateParams lp = *p;
	const uint64_t gw = p->gate_head_stride
		? 1ULL * (p->heads - 1u) * p->gate_head_stride + p->gate_offset + p->head_dimension : p->heads;
	if (!p->rows || !p->heads || !p->head_dimension || p->gate_stride < gw)
		return OpsRefuse("head_gate", "invalid head_gate geometry");
	if ((p->gate_head_stride && p->gate_head_stride < p->head_dimension) || p->activation > SPARK_HEAD_GATE_RELU)
		return OpsRefuse("head_gate", "invalid head_gate stride or activation");
	lp.has_bias = !!bias;
	const OpsGrid g = {SPARK_OPS_HEAD_GATE, p->heads, p->rows, 1u,
		OpsThreads((p->head_dimension + 7u) / 8u, 256u), sizeof(lp), &lp};
	return OPS_RUN(o, q, g, {c->t[0], 2ULL * p->rows * p->heads * p->head_dimension, OPS_RW},
		{c->t[1], OpsRowsBytes(p->rows, p->gate_stride, (uint32_t)gw, 2u), OPS_R},
		OPS_OPT(bias, c->t[1], 4ULL * p->heads, OPS_R));
}

static SparkStatus OpsRmsSkl2(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkNormParams *p,
	const SparkTensor *t, const SparkTensor *addend)
{
	const SparkOpsSkl2Kernel sk = p->round_first ? SPARK_OPS_SKL2_RMS_F32_RND : SPARK_OPS_SKL2_RMS_F32;
	if (!o->skl2_kernels[sk] || p->weightless || p->input_stride != p->output_stride)
		return SPARK_STATUS_UNSUPPORTED;
	if (!OpsSkl2Direct(t[0]) || !OpsSkl2Direct(t[1]) || !OpsSkl2Direct(t[2]))
		return SPARK_STATUS_UNSUPPORTED;
	if (addend && !OpsSkl2Direct(*addend))
		return SPARK_STATUS_UNSUPPORTED;
	const uint64_t ai = OpsSkl2Addr(t[0]), ar = addend ? OpsSkl2Addr(*addend) : 0u, aw = OpsSkl2Addr(t[1]);
	const uint64_t aro = p->write_sum ? ai : 0u, ao = OpsSkl2Addr(t[2]);
	const void *vals[8] = {&ai, &ar, &aw, &aro, &ao, &p->dimension, &p->input_stride, &p->epsilon};
	const OpsGrid sg = {(SparkOpsKernel)sk, p->rows, 1u, 1u, 256u, 0u, 0};
	return OpsSkl2Launch(o, q, &sg, vals, 8u);
}

static SparkStatus OpsRmsResidual(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkNormParams *p = c->p;
	const SparkTensor *ad = c->opt[0], *t = c->t;
	const uint32_t bad_ad = (!!ad != !!p->has_addend) || (p->write_sum && !p->has_addend);
	if (!p->rows || !p->dimension || bad_ad)
		return OpsRefuse("rmsnorm_residual", "invalid rows/dimension/addend");
	const uint32_t wl = p->weightless, rw = (p->write_sum && wl != 2u) ? OPS_RW : OPS_R;
	const uint64_t rb = OpsRowsBytes(p->rows, p->input_stride, p->dimension, 2u);
	const uint64_t wb = 4ULL * (wl == 2u ? p->write_sum : 1u) * p->dimension;
	const OpsSlot slots[4] = {{t[0], rb, rw}, OPS_OPT(ad, t[0], wl == 2u ? 4ULL * p->rows : rb, OPS_R),
		{t[wl != 1u], wb, OPS_R | (wl == 1u ? OPS_SKIP : 0u)},
		{t[2], OpsRowsBytes(p->rows, p->output_stride, p->dimension, 2u), OPS_W}};
	const SparkStatus st = OpsCheckSlots("rmsnorm_residual", slots, 4u);
	if (st != SPARK_STATUS_OK || OpsRmsSkl2(o, q, p, t, ad) == SPARK_STATUS_OK)
		return st;
	const OpsGrid g = {SPARK_OPS_RMSNORM_RESIDUAL, p->rows, 1u, 1u, OpsThreads(p->dimension, 1024u), sizeof(*p), p};
	return OpsExec(o, q, &g, slots, 4u);
}

static SparkStatus OpsRmsGate(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkGatedNormParams *p = c->p;
	const uint32_t w = p->heads * p->head_dimension;
	if (!p->rows || !w)
		return OpsRefuse("rmsnorm_gate", "rows, heads and head_dimension required");
	const OpsGrid g = {SPARK_OPS_RMSNORM_GATE, p->heads, p->rows, 1u, OpsThreads(p->head_dimension, 1024u), sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], OpsRowsBytes(p->rows, p->input_stride, w, 2u), OPS_R},
		{c->t[1], OpsRowsBytes(p->rows, p->gate_stride, p->gate_offset + w, 2u), OPS_R},
		{c->t[2], 1ULL * p->head_dimension * (p->weight_f32 ? 4u : 2u), OPS_R},
		{c->t[3], OpsRowsBytes(p->rows, p->output_stride, w, 2u), OPS_W});
}

static SparkStatus OpsHeadRope(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkHeadRopeParams *p = c->p;
	SparkHeadRopeParams lp = *p;
	if (!p->rows || !p->heads || !p->head_dimension || p->head_dimension > 1024u)
		return OpsRefuse("head_rmsnorm_rope", "invalid head dimensions");
	if ((p->rope_dimension & 1u) || p->rope_dimension > p->head_dimension
			|| p->rope_dimension > 2u * SPARK_KERNEL_ROPE_PAIRS)
		return OpsRefuse("head_rmsnorm_rope", "invalid rope_dimension");
	if (p->output_head_stride && p->output_head_stride < p->head_dimension)
		return OpsRefuse("head_rmsnorm_rope", "overlapping output_head_stride");
	if (lp.scale == 0.0f)
		lp.scale = 1.0f;
	const uint32_t ohs = p->output_head_stride ? p->output_head_stride : p->head_dimension;
	const uint32_t iw = p->input_offset + (p->heads - 1u) * p->input_head_stride + p->head_dimension;
	const uint32_t ow = (p->heads - 1u) * ohs + p->head_dimension;
	const OpsGrid g = {SPARK_OPS_HEAD_RMSNORM_ROPE, p->heads, p->rows, 1u,
		OpsThreads(p->head_dimension, 1024u), sizeof(lp), &lp};
	return OPS_RUN(o, q, g, {c->t[0], OpsRowsBytes(p->rows, p->input_stride, iw, 2u), OPS_R},
		{p->has_weight ? c->t[1] : c->t[2], 4ULL * p->head_dimension, OPS_R | (p->has_weight ? 0u : OPS_SKIP)},
		{c->t[2], 4ULL * p->rows, OPS_R}, {c->t[3], OpsRowsBytes(p->rows, p->output_stride, ow, 2u), OPS_W});
}

static uint32_t OpsGemvSlot(uint32_t rows)
{
	return rows == 8u ? 3u : (rows == 4u ? 2u : (rows == 2u ? 1u : 0u));
}

static uint32_t OpsGemvChunk(uint32_t left, uint32_t exact)
{
	if (!exact && left >= SPARK_OPS_GEMV_PASS_ROWS)
		return SPARK_OPS_GEMV_PASS_ROWS;
	if (!exact && left >= 4u)
		return 4u;
	return left >= 2u ? 2u : 1u;
}

static SparkStatus OpsLinearRows(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkTensor *t, const SparkGemvParams *p)
{
	const uint32_t K = p->input_dimension, N = p->output_dimension, depth = SPARK_GEMM_ROWS_DEPTH;
	const uint32_t tiles = (N + SPARK_GEMM_ROWS_OUTPUTS - 1u) / SPARK_GEMM_ROWS_OUTPUTS;
	const uint32_t tr = p->rows <= 16u ? 16u : (p->rows <= 32u ? 32u : 64u);
	const SparkOpsKernel kern = tr == 16u ? SPARK_OPS_GEMM_ROWS16
		: (tr == 32u ? SPARK_OPS_GEMM_ROWS32 : SPARK_OPS_GEMM_ROWS64);
	SparkGemvParams lp = *p;
	uint32_t splits = (SPARK_OPS_SPLIT_TARGET_GROUPS + tiles - 1u) / tiles;
	if (splits > K / depth)
		splits = K / depth;
	lp.split_span = (K / depth + splits - 1u) / splits * depth;
	lp.splits = (K + lp.split_span - 1u) / lp.split_span;
	SparkTensor out_t = t[2];
	const uint64_t pbytes = 4ULL * lp.splits * p->rows * N;
	if (lp.splits > 1u)
	{
		if (pbytes > o->partial.bytes || (o->partial_queue && o->partial_queue != q))
			return OpsRefuse("linear", "split partials unavailable on queue");
		o->partial_queue = q;
		out_t = SparkTensorAt(&o->partial, 0u, pbytes);
	}
	const SparkDeviceBinding b3[3] = {OpsBind(t[0], OPS_R), OpsBind(t[1], OPS_R), OpsBind(out_t, OPS_W)};
	const OpsGrid g1 = {kern, (p->rows + tr - 1u) / tr, tiles, lp.splits, SPARK_GEMM_ROWS_THREADS, sizeof(lp), &lp};
	const SparkStatus st = OpsLaunchGrid(o, q, &g1, b3, 3u);
	if (st != SPARK_STATUS_OK || lp.splits == 1u)
		return st;
	const SparkDeviceBinding b2[2] = {OpsBind(out_t, OPS_R), OpsBind(t[2], OPS_W)};
	const OpsGrid g2 = {SPARK_OPS_GEMM_REDUCE, OpsVecGrid(N, 8u), p->rows, 1u, 256u, sizeof(lp), &lp};
	return OpsLaunchGrid(o, q, &g2, b2, 2u);
}

static uint32_t OpsSkl2LinearOk(const SparkDeviceOps *o, uint32_t kid, const SparkGemvParams *p,
	const SparkTensor *const *ts)
{
	if (!o->skl2_kernels[kid] || p->input_stride != p->input_dimension)
		return 0u;
	if (!OpsSkl2Direct(*ts[0]) || !OpsSkl2Direct(*ts[1]) || !OpsSkl2Direct(*ts[3]))
		return 0u;
	if ((ts[2] && !OpsSkl2Direct(*ts[2])) || (ts[4] && !OpsSkl2Direct(*ts[4])))
		return 0u;
	return ((OpsSkl2Addr(*ts[1]) | OpsSkl2Addr(*ts[0])) & 15u) == 0u;
}

static SparkStatus OpsSkl2Linear(SparkDeviceOps *o, SparkDeviceQueue *q, uint32_t kid, const SparkGemvParams *p,
	const SparkTensor *const *ts)
{
	if (!OpsSkl2LinearOk(o, kid, p, ts))
		return SPARK_STATUS_UNSUPPORTED;
	const uint32_t K = p->input_dimension, N = p->output_dimension, z = 0u;
	const uint64_t z8 = 0u, aw = OpsSkl2Addr(*ts[1]), ax = OpsSkl2Addr(*ts[0]), ay = OpsSkl2Addr(*ts[3]);
	const uint64_t asc = ts[2] ? OpsSkl2Addr(*ts[2]) : 0u, ob = p->output_f32 ? 0u : ay, of = ay ^ ob;
	const uint64_t wgc64 = 1ULL * N * (K >> (ts[2] ? 4 : 3)), sgs64 = 1ULL * N * p->scale_stride;
	if (ts[4] && (wgc64 > UINT32_MAX || sgs64 > UINT32_MAX))
		return SPARK_STATUS_UNSUPPORTED;
	const uint32_t r1 = (kid == SPARK_OPS_SKL2_DENSE_FP8_R1 || kid == SPARK_OPS_SKL2_DENSE_MXFP8_R1) ? 1u : 4u;
	const uint32_t wgc = (uint32_t)wgc64, sgs = (uint32_t)sgs64;
	const OpsGrid g = {(SparkOpsKernel)kid, (N + 7u) / 8u, ts[4] ? p->rows : (p->rows + r1 - 1u) / r1, 1u, 256u, 0, 0};
	if (!ts[4])
	{
		const void *vd[16] = {&aw, &ax, &ob, &of, &asc, &z8, &z8, &z8, &z8, &z,
			&p->rows, &K, &N, &p->output_stride, &z, &p->scale_stride};
		return OpsSkl2Launch(o, q, &g, vd, 16u);
	}
	const uint64_t ar = OpsSkl2Addr(*ts[4]);
	const void *vr[18] = {&aw, &ax, &ob, &of, &asc, &z8, &ar, &z8, &wgc, &z,
		&p->rows, &p->route_divisor, &K, &N, &p->output_stride, &z, &sgs, &p->scale_stride};
	return OpsSkl2Launch(o, q, &g, vr, 18u);
}

static uint32_t OpsSkl2AgxMoeOk(const SparkDeviceOps *o, uint32_t kd, const SparkOpsCall *c,
	uint32_t *kid_out, SparkTensor *mt_out)
{
	static const uint8_t ak[4] = {SPARK_OPS_SKL2_AGX_MOE_BF16, SPARK_OPS_SKL2_AGX_MOE_FP8,
		SPARK_OPS_SKL2_AGX_MOE_MXFP8, SPARK_OPS_SKL2_AGX_MOE_MXFP4};
	const SparkGemvParams *p = c->p;
	const uint32_t ec = c->u[1], max_g = (p->rows >> 2) + ec;
	const uint64_t mbytes = (3ULL * max_g + p->rows) * 4ULL;
	if (kd > 3u || !ec || ec > SPARK_ROUTE_MAX_EXPERTS)
		return 0u;
	if (p->rows <= 1u || max_g >= p->rows || (kd && p->input_dimension > 2048u))
		return 0u;
	if (!o->skl2_kernels[ak[kd]] || mbytes > o->partial.bytes)
		return 0u;
	const SparkTensor mt = SparkTensorAt(&o->partial, 0u, mbytes);
	const SparkTensor *t = c->t;
	if (!OpsSkl2Direct(t[0]) || !OpsSkl2Direct(t[1]))
		return 0u;
	if (!OpsSkl2Direct(t[2]) || !OpsSkl2Direct(mt))
		return 0u;
	if ((kd && !OpsSkl2Direct(t[4])) || ((OpsSkl2Addr(t[1]) | OpsSkl2Addr(t[0])) & 15u))
		return 0u;
	*kid_out = ak[kd];
	*mt_out = mt;
	return max_g;
}

static SparkStatus OpsSkl2AgxMoe(SparkDeviceOps *o, SparkDeviceQueue *q, uint32_t kd, const SparkOpsCall *c)
{
	uint32_t kid = 0u;
	SparkTensor mt;
	const SparkGemvParams *p = c->p;
	const SparkTensor *t = c->t;
	const uint32_t sh = p->output_f32 != 0u, max_g = OpsSkl2AgxMoeOk(o, kd, c, &kid, &mt);
	if (!max_g || (o->partial_queue && o->partial_queue != q))
		return SPARK_STATUS_UNSUPPORTED;
	if (p->output_stride < p->output_dimension
		|| OpsRowsBytes(p->rows, p->output_stride, p->output_dimension, 2u << sh) > t[2].bytes)
		return SPARK_STATUS_UNSUPPORTED;
	o->partial_queue = q;
	const SparkRouteParams rp = {.rows = p->rows, .experts = c->u[1], .top_k = p->output_dimension << sh,
		.width = max_g, .logit_stride = p->output_stride << sh};
	const SparkDeviceBinding mb[3] = {OpsBind(t[3], OPS_R), OpsBind(mt, OPS_W), OpsBind(t[2], OPS_W)};
	const OpsGrid mg = {SPARK_OPS_MOE_GROUP_META, 1u, 1u, 1u, 256u, sizeof(rp), &rp};
	const SparkStatus mst = OpsLaunchGrid(o, q, &mg, mb, 3u);
	if (mst != SPARK_STATUS_OK)
		return mst;
	const uint64_t ao = OpsSkl2Addr(t[2]), ax = OpsSkl2Addr(t[0]), aw = OpsSkl2Addr(t[1]);
	const uint64_t asc = kd ? OpsSkl2Addr(t[4]) : 0u, am = OpsSkl2Addr(mt);
	const uint32_t dims[8] = {0u, p->output_dimension, p->input_dimension >> 3, max_g * 3u,
		p->route_divisor, p->input_stride >> 3, p->output_stride, p->output_f32 ? 0u : 1u};
	const void *va[6] = {&ao, &ax, &aw, &asc, &am, dims};
	const OpsGrid ag = {(SparkOpsKernel)kid, (p->output_dimension + 3u) / 4u, max_g, 1u, 128u, 0u, 0};
	return OpsSkl2Launch(o, q, &ag, va, 6u);
}

static SparkStatus OpsGemvChunks(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkGemvParams *p,
	uint32_t base_k, const SparkTensor *t)
{
	const uint32_t K = p->input_dimension, N = p->output_dimension, elem = p->output_f32 ? 4u : 2u;
	const uint32_t has_sc = base_k == SPARK_OPS_GEMV_FP8_R1 || base_k == SPARK_OPS_GEMV_MXFP8_R1;
	SparkDeviceBinding b[4];
	b[1] = OpsBind(t[1], OPS_R);
	if (has_sc)
		b[2] = OpsBind(t[2], OPS_R);
	SparkStatus st = SPARK_STATUS_OK;
	for (uint32_t done = 0u; st == SPARK_STATUS_OK && done < p->rows;)
	{
		SparkGemvParams ch = *p;
		ch.rows = OpsGemvChunk(p->rows - done, p->row_exact);
		b[0] = OpsBind(SparkTensorSlice(t[0], 2ULL * done * p->input_stride,
			OpsRowsBytes(ch.rows, p->input_stride, K, 2u)), OPS_R);
		b[2u + has_sc] = OpsBind(SparkTensorSlice(t[has_sc ? 4u : 2u], 1ULL * done * p->output_stride * elem,
			OpsRowsBytes(ch.rows, p->output_stride, N, elem)), OPS_W);
		const uint32_t outs = SPARK_GEMV_ROW_OUTPUTS(ch.rows);
		const OpsGrid g = {(SparkOpsKernel)(base_k + OpsGemvSlot(ch.rows)), (N + outs - 1u) / outs,
			1u, 1u, 128u, sizeof(ch), &ch};
		st = OpsLaunchGrid(o, q, &g, b, 3u + has_sc);
		done += ch.rows;
	}
	return st;
}

static uint32_t OpsLinearOk(const SparkGemvParams *p)
{
	const uint32_t K = p->input_dimension;
	if (!p->rows || !K || !p->output_dimension || ((K | p->input_stride) & 7u))
		return 0u;
	if (p->input_stride < K || (p->projection != SPARK_PROJECTION_GEMV && p->projection != SPARK_PROJECTION_ROW_TILES))
		return 0u;
	return p->projection == SPARK_PROJECTION_GEMV || !p->row_exact || p->rows <= SPARK_OPS_DECODE_MAX_ROWS;
}

static SparkStatus OpsLinear(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkGemvParams *p = c->p;
	const uint32_t K = p->input_dimension, N = p->output_dimension, elem = p->output_f32 ? 4u : 2u;
	if (!OpsLinearOk(p))
		return OpsRefuse("linear", "invalid linear geometry");
	const OpsSlot slots[3] = {{c->t[0], OpsRowsBytes(p->rows, p->input_stride, K, 2u), OPS_R},
		{c->t[1], 2ULL * N * K, OPS_R}, {c->t[2], OpsRowsBytes(p->rows, p->output_stride, N, elem), OPS_W}};
	const SparkStatus chk = OpsCheckSlots("linear", slots, 3u);
	if (chk != SPARK_STATUS_OK)
		return chk;
	const uint32_t gemv_proj = p->projection == SPARK_PROJECTION_GEMV
		&& (p->rows <= SPARK_OPS_GEMV_MAX_ROWS || p->row_exact);
	if (!gemv_proj && K % SPARK_GEMM_ROWS_DEPTH == 0u)
	{
		if (p->rows <= SPARK_OPS_DECODE_MAX_ROWS)
			return OpsLinearRows(o, q, c->t, p);
		const OpsGrid g = {p->output_f32 ? SPARK_OPS_GEMM_F32 : SPARK_OPS_GEMM,
			(p->rows + OPS_GEMM_ROWS - 1u) / OPS_GEMM_ROWS, (N + OPS_GEMM_OUTPUTS - 1u) / OPS_GEMM_OUTPUTS,
			1u, 128u, sizeof(*p), p};
		return OpsExec(o, q, &g, slots, 3u);
	}
	const SparkTensor *ts[5] = {&c->t[0], &c->t[1], 0, &c->t[2], 0};
	if (OpsSkl2Linear(o, q, SPARK_OPS_SKL2_DENSE_BF16, p, ts) == SPARK_STATUS_OK)
		return SPARK_STATUS_OK;
	return OpsGemvChunks(o, q, p, p->output_f32 ? SPARK_OPS_GEMV_F32_R1 : SPARK_OPS_GEMV_R1, c->t);
}

static SparkStatus OpsLinearScaleBlocks(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkGemvParams *p,
	uint32_t mx, const SparkTensor *t)
{
	const uint32_t K = p->input_dimension, N = p->output_dimension;
	const uint32_t mr = mx ? OPS_GEMM_ROWS : 64u, bn = mx ? OPS_GEMM_OUTPUTS : 128u;
	const OpsGrid dg = {mx ? SPARK_OPS_DEQUANT_MXFP8 : SPARK_OPS_DEQUANT_FP8,
		(K / 8u + 255u) / 256u, N, 1u, 256u, sizeof(*p), p};
	const SparkStatus st = OPS_RUN(o, q, dg, OPS_BND(t[1], OPS_R), OPS_BND(t[2], OPS_R), {t[3], 2ULL * N * K, OPS_W});
	if (st != SPARK_STATUS_OK)
		return st;
	const OpsGrid mg = {mx ? SPARK_OPS_GEMM_MXFP8_BLOCKS : SPARK_OPS_GEMM_FP8_BLOCKS,
		(p->rows + mr - 1u) / mr, (N + bn - 1u) / bn, 1u, 128u, sizeof(*p), p};
	return OPS_RUN(o, q, mg, OPS_BND(t[0], OPS_R), OPS_BND(t[3], OPS_R), OPS_BND(t[2], OPS_R), OPS_BND(t[4], OPS_W));
}
static uint32_t OpsLinearScaleOk(const SparkGemvParams *p, uint32_t mx)
{
	const uint32_t K = p->input_dimension, N = p->output_dimension;
	const uint32_t scol = mx ? K / SPARK_MXFP8_GROUP : (K + SPARK_FP8_SCALE_K - 1u) / SPARK_FP8_SCALE_K;
	if (!p->rows || !K || !N || K % (mx ? SPARK_MXFP8_GROUP : SPARK_FP8_CHUNK) != 0u)
		return 0u;
	if ((p->input_stride & 7u) || p->input_stride < K || p->output_f32)
		return 0u;
	return p->scale_stride >= scol && (!p->scale_group || mx);
}

static SparkStatus OpsLinearScale(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkGemvParams *p = c->p;
	const uint32_t K = p->input_dimension, N = p->output_dimension, mx = p->scale_group == SPARK_MXFP8_GROUP;
	if (!OpsLinearScaleOk(p, mx))
		return OpsRefuse("linear_fp8", "invalid linear_fp8 geometry");
	const OpsSlot slots[4] = {{c->t[0], OpsRowsBytes(p->rows, p->input_stride, K, 2u), 0u},
		{c->t[1], 1ULL * N * K, 0u}, {c->t[2], 1ULL * N * p->scale_stride * (mx ? 1u : 4u), 0u},
		{c->t[4], OpsRowsBytes(p->rows, p->output_stride, N, 2u), 0u}};
	const SparkStatus chk = OpsCheckSlots("linear_fp8", slots, 4u);
	if (chk != SPARK_STATUS_OK)
		return chk;
	const uint32_t blk_grp = mx ? SPARK_MXFP8_GROUP : SPARK_FP8_SCALE_K;
	if (p->rows > SPARK_OPS_FP8_GEMV_ROWS && !p->row_exact && K % blk_grp == 0u)
		return OpsLinearScaleBlocks(o, q, p, mx, c->t);
	const uint32_t sk = (mx ? SPARK_OPS_SKL2_DENSE_MXFP8 : SPARK_OPS_SKL2_DENSE_FP8) + (p->rows == 1u);
	const SparkTensor *ts[5] = {&c->t[0], &c->t[1], &c->t[2], &c->t[4], 0};
	if (OpsSkl2Linear(o, q, sk, p, ts) == SPARK_STATUS_OK)
		return SPARK_STATUS_OK;
	return OpsGemvChunks(o, q, p, mx ? SPARK_OPS_GEMV_MXFP8_R1 : SPARK_OPS_GEMV_FP8_R1, c->t);
}

#endif
