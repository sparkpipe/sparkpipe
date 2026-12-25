#pragma once

static inline SparkStatus Gc4DenseFfn(
	Gc4State *s, const Gc4Frame *f, const Gc4Layer *L)
{
	const Gc4Variant *v = Gc4Var(s);
	const bool fused = f->step->rows == 1u && Gc4RowExact(f->step) == 0u &&
		!CudaStagePrefillWave(f->step) && (v->hidden & 7u) == 0u &&
		GigaChat4Skl2_gc4_shgu_b1(s->dense_rows, 1u, 1u, 0u, 1u,
			f->stream, L->ffn_gate_up, s->normed, s->inter, v->hidden,
			s->dense_rows, GC4_SWIGLU_LIMIT) == SPARK_GPU_SUCCESS;
	const bool bad =
		(!fused && (Gc4Bf16Linear(L->ffn_gate_up, s->normed, s->gate_up, 0, f->step->rows,
			v->hidden, 2u * s->dense_rows, f->step, f->stream) != LM_LAUNCH_OK ||
		GigaChat4Skl2_ling_silu_mul_limit_256(f->step->rows, 1u, 1u, 0u, 1u,
			f->stream, s->gate_up, s->inter, s->dense_rows, 4u,
			GC4_SWIGLU_LIMIT) != SPARK_GPU_SUCCESS)) ||
		Gc4Bf16Linear(L->ffn_down, s->inter, s->partial, 0, f->step->rows,
			s->dense_rows, v->hidden, f->step, f->stream) != LM_LAUNCH_OK;
	if ( bad )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline int32_t Gc4MoeNvfpUp(
	const Gc4State *s, const Gc4Layer *L, SparkGpuStream stream)
{
	const Gc4Variant *v = Gc4Var(s);
	const uint64_t gs_off = (uint64_t)s->local_experts * sizeof(float);
	struct {
		const void *w1;
		const void *w3;
		const void *s1;
		const void *s3;
		const void *gs1;
		const void *gs3;
		const uint32_t *re;
		const uint16_t *act;
		const float *rw;
		uint16_t *out;
		uint32_t k_dim;
		uint32_t n_dim;
		uint32_t loc_e;
		uint32_t act_mode;
		float limit;
		uint32_t pad;
	} d1 = {
		L->moe_w1.weight, L->moe_w3.weight,
		(const uint8_t *)L->moe_w1.scale + gs_off,
		(const uint8_t *)L->moe_w3.scale + gs_off,
		L->moe_w1.scale, L->moe_w3.scale,
		s->route_expert, s->normed, s->route_weight, s->expert_act,
		v->hidden, v->moe_inter, s->local_experts, 2u, GC4_SWIGLU_LIMIT, 0u
	};
	return GigaChat4Skl2_moe_up_nvfp((v->moe_inter + 7u) >> 3u, GC4_TOP_K,
		1u, 0u, 1u, stream, &d1) == SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline int32_t Gc4MoeNvfpDown(
	const Gc4State *s, const Gc4Layer *L, SparkGpuStream stream)
{
	const Gc4Variant *v = Gc4Var(s);
	const uint64_t gs_off = (uint64_t)s->local_experts * sizeof(float);
	struct {
		const void *w2;
		const void *s2;
		const void *gs2;
		const uint16_t *act;
		const uint32_t *re;
		const float *rw;
		const uint16_t *sh;
		uint16_t *out;
		uint32_t top_k;
		uint32_t loc_e;
		uint32_t inter;
		uint32_t hid;
		uint32_t flags;
		uint32_t pad;
	} d2 = {
		L->moe_w2.weight, (const uint8_t *)L->moe_w2.scale + gs_off,
		L->moe_w2.scale, s->expert_act, s->route_expert, s->route_weight,
		s->shared_out, s->partial, GC4_TOP_K, s->local_experts,
		v->moe_inter, v->hidden, 3u, 0u
	};
	return GigaChat4Skl2_moe_dn_nvfp(v->hidden, 1u, 1u, 0u, 1u,
		stream, &d2) == SPARK_GPU_SUCCESS ? 1 : 0;
}

static inline int32_t Gc4MoeNvfpDecode(
	Gc4State *s, const Gc4Frame *f, const Gc4Layer *L)
{
	const Gc4Variant *v = Gc4Var(s);
	const SparkStageRunnerStep *step = f->step;
	SparkGpuStream stream = f->stream;
	if ( step->rows != 1u || Gc4RowExact(step) != 0u || CudaStagePrefillWave(step) )
		return -1;
	if ( s->expert_codec != SPARK_WEIGHT_CODEC_NVFP4_E2M1 || v->experts > 256u )
		return -1;
	if ( (v->hidden & 31u) != 0u || (v->moe_inter & 31u) != 0u )
		return -1;
	const bool r_bad =
		Gc4Bf16Linear(L->router, s->normed, 0, s->router_f32, 1u, v->hidden,
			v->experts, step, stream) != LM_LAUNCH_OK ||
		GigaChat4Skl2_gc4_route_b1(1u, 1u, 1u, 0u, 1u, stream, s->router_f32,
			L->router_bias, v->experts, s->expert_first, s->local_experts,
			GC4_ROUTED_SCALE, step->route_fault, s->route_expert,
			s->route_weight) != SPARK_GPU_SUCCESS;
	const bool sh_bad =
		GigaChat4Skl2_gc4_shgu_b1(s->shared_rows, 1u, 1u, 0u, 1u,
			stream, L->shared_gu, s->normed, s->shared_act, v->hidden,
			s->shared_rows, GC4_SWIGLU_LIMIT) != SPARK_GPU_SUCCESS ||
		Gc4Bf16Linear(L->shared_down, s->shared_act, s->shared_out, 0, 1u,
			s->shared_rows, v->hidden, step, stream) != LM_LAUNCH_OK;
	if ( r_bad || sh_bad || Gc4MoeNvfpUp(s, L, stream) == 0 ||
		Gc4MoeNvfpDown(s, L, stream) == 0 )
		return 0;
	return 1;
}

static inline int32_t Gc4MoeFusedUp(
	const Gc4State *s, const Gc4Layer *L, uint32_t routes_n,
	uint32_t exact, SparkGpuStream stream)
{
	const Gc4Variant *v = Gc4Var(s);
	if ( s->expert_codec != SPARK_WEIGHT_CODEC_NVFP4_E2M1 || exact != 0u )
		return -1;
	if ( routes_n <= LM_SKINNY_GROUPED_MAX_MEAN_ROWS * s->local_experts )
		return -1;
	if ( (v->hidden & 63u) != 0u || (v->moe_inter & 1u) != 0u || v->moe_inter == 0u )
		return -1;
	const uintptr_t al = (uintptr_t)L->moe_w1.weight | (uintptr_t)L->moe_w3.weight
		| (uintptr_t)s->normed | (uintptr_t)s->expert_act;
	if ( (al & 15u) != 0u )
		return -1;
	const uint64_t gs_off = (uint64_t)s->local_experts * sizeof(float);
	const uint32_t slots = LmCellMmaRowSlots(routes_n, s->local_experts);
	struct {
		const void *w1, *w3, *s1, *s3, *gs1, *gs3;
		const uint16_t *act;
		const float *pw;
		const uint32_t *gro, *rsrc;
		uint16_t *out;
		uint32_t groups, in_dim, out_dim, slots, act_mode;
		float limit;
	} d = {
		L->moe_w1.weight, L->moe_w3.weight,
		(const uint8_t *)L->moe_w1.scale + gs_off,
		(const uint8_t *)L->moe_w3.scale + gs_off,
		L->moe_w1.scale, L->moe_w3.scale,
		s->normed, s->packed_weight, s->group_row_offset, s->route_source_token,
		s->expert_act, s->local_experts, v->hidden, v->moe_inter,
		slots, 2u, GC4_SWIGLU_LIMIT
	};
	const SparkGpuArg ga[1] = { SparkGpuArgBuf(&d, 112u, 8u) };
	return GigaChat4Skl2LaunchArgs(
		GIGACHAT4SKL2_moe_gu_nvfp, (v->moe_inter + 63u) >> 6u, s->local_experts, slots,
		256u, 1u, 0u, stream, ga, 1u) == SPARK_GPU_SUCCESS ? 1 : 0;
}
