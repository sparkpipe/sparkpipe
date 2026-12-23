#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "inference/runner/device_ops.h"
#include "sparkpipe/spark_sampling.h"

_Static_assert(SPARK_SAMPLE_MAX_LOGPROBS == SPARK_SAMPLING_MAX_LOGPROBS && SPARK_SAMPLE_NO_TOKEN == SPARK_SAMPLING_NO_TOKEN &&
	sizeof(SparkSampleLogprob) == sizeof(SparkSamplingLogprob),"the Metal sampler writes the sampling ABI's logprob rows");
#define OPS_DECODE_ROWS_PER_SEQUENCE 8u
#define OPS_GEMM_ROWS 128u
#define OPS_GEMM_OUTPUTS 64u
#define OPS_LIBRARY_NAME "sparkpipe_kernels.metallib"
#define OPS_SKL2_SEG_BASE 0x6000000000000000ull
#define OPS_R SPARK_DEVICE_BIND_READ
#define OPS_W SPARK_DEVICE_BIND_WRITE
#define OPS_RW (SPARK_DEVICE_BIND_READ | SPARK_DEVICE_BIND_WRITE)
static const char *const ops_skl2_files[2] = { "NormSkl2.skl2bin", "LinearSkl2.skl2bin" };
static const struct { uint32_t lib; const char *name; } ops_skl2_specs[SPARK_OPS_SKL2_COUNT] = {
	{ 0u, "fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8" }, { 0u, "fused_residual_rmsnorm_f32_round_pdl_bf16x8" },
	{ 0u, "bf16_rmsnorm_pdl_bf16x8" }, { 0u, "lm_silu_mul_pdl_bf16x8" }, { 1u, "std_linear_skinny_dense_bf16" },
	{ 1u, "std_linear_skinny_dense_fp8" }, { 1u, "std_linear_skinny_dense_fp8_r1" }, { 1u, "std_linear_skinny_dense_mxfp8" },
	{ 1u, "std_linear_skinny_dense_mxfp8_r1" }, { 1u, "std_linear_skinny_grouped_bf16" }, { 1u, "std_linear_skinny_grouped_fp8" },
	{ 1u, "std_linear_skinny_grouped_mxfp8" } };
static const char *const ops_kernel_names[SPARK_OPS_KERNEL_COUNT] =
{
	"spark_gather_rows","spark_rmsnorm_residual","spark_rmsnorm_gate","spark_head_rmsnorm_rope",
	"spark_gemv_r1","spark_gemv_r2","spark_gemv_r4","spark_gemv_r8",
	"spark_gemv_f32_r1","spark_gemv_f32_r2","spark_gemv_f32_r4","spark_gemv_f32_r8",
	"spark_gemv_fp8_r1","spark_gemv_fp8_r2","spark_gemv_fp8_r4","spark_gemv_fp8_r8",
	"spark_dequant_fp8","spark_gemm","spark_gemm_f32","spark_gemm_rows16","spark_gemm_rows32","spark_gemm_reduce",
	"spark_causal_conv_silu","spark_gated_delta_prepare","spark_gated_delta_rule","spark_kv_store_paged",
	"spark_attention_decode_d256","spark_attention_decode_d512","spark_attention_decode_d128",
	"spark_attention_decode_d192v128","spark_attention_decode_d576v512",
	"spark_attention_decode_d64","spark_attention_decode_d192",
	"spark_attention_prefill_blocks_d256","spark_attention_prefill_blocks_d512",
	"spark_attention_prefill_blocks_d128","spark_attention_prefill_blocks_d192v128",
	"spark_attention_prefill_blocks_d576v512","spark_attention_prefill_blocks_d64",
	"spark_attention_prefill_blocks_d192",
	"spark_attention_combine_d256","spark_attention_combine_d512","spark_attention_combine_d128",
	"spark_attention_combine_d192v128","spark_attention_combine_d576v512",
	"spark_attention_combine_d64","spark_attention_combine_d192",
	"spark_silu_mul","spark_gelu_tanh_mul","spark_silu_mul_routed","spark_gelu_tanh_mul_routed",
	"spark_rmsnorm_branches","spark_rmsnorm_scaled","spark_scale_rows","spark_softcap_rows",
	"spark_route_topk","spark_route_pinned","spark_route_combine","spark_gemv_routed","spark_gemv_mxfp4_routed",
	"spark_add_rows","spark_logprob_rows","spark_stream_read","spark_silu_rounded_mul","spark_route_combine_weighted",
	"spark_route_sigmoid_topk","spark_rmsnorm_bf16","spark_hyper_expand","spark_group_rmsnorm","spark_hyper_gate",
	"spark_hyper_mix","spark_hyper_inject_weights","spark_hyper_inject","spark_hyper_key_gate","spark_hyper_add",
	"spark_gemv_nvfp4_routed","spark_route_combine_shared","spark_sigmoid_gate_rows",
	"spark_ngram_hash","spark_ngram_gather_fp8","spark_ngram_history",
	"spark_route_local","spark_rank_sum_bf16","spark_rank_max_u64","spark_rank_rows","spark_head_gate","spark_channel_delta_prepare",
	"spark_silu_clamp_mul","spark_silu_clamp_mul_routed","spark_silu_gate_limit_mul","spark_silu_gate_limit_mul_routed",
	"spark_gemv_mxfp8_r1","spark_gemv_mxfp8_r2","spark_gemv_mxfp8_r4","spark_gemv_mxfp8_r8","spark_dequant_mxfp8","spark_gemv_mxfp8_routed",
	"spark_hc_mix8","spark_hc_mix4","spark_hc_post","spark_hc_site","spark_hc_post_comb","spark_stream_mean",
	"spark_gemv_fp8_routed","spark_situ_mul","spark_attnres_score","spark_attnres_mix",
	"spark_gemm_fp8_blocks","spark_gemm_mxfp8_blocks","spark_route_sqrt_softplus_topk","spark_block_qdq",
	"spark_kv_compress","spark_kv_compress_save","spark_compressed_positions","spark_hc_site_lagged","spark_hc_post_comb_f32",
	"spark_hc_collapse","spark_stream_key_gate","spark_kv_store_paged_skip","spark_attention_decode_extra_d512","spark_attention_combine_extra_d512",
	"spark_ngram_hash_mapped","spark_ngram_gather_e8m0","spark_ngram_history_mapped","spark_poly_norm_mul","spark_differential_gate",
	"spark_hc_site_clamped","spark_route_combine_weighted_shared","spark_kv_move_paged","spark_route_sigmoid_pinned","spark_route_sqrt_softplus_pinned",
	"spark_silu_rounded_clamp_mul","spark_rank_sum_f32","spark_gemv_routed_f32","spark_route_combine_weighted_shared_f32","spark_sample_rows",
	"spark_indexer_store_keys","spark_indexer_score","spark_indexer_topk",
	"spark_attention_decode_gather_d256","spark_attention_decode_gather_d512",
	"spark_attention_decode_gather_d128","spark_attention_decode_gather_d192v128",
	"spark_attention_decode_gather_d576v512","spark_attention_decode_gather_d64",
	"spark_attention_decode_gather_d192",
	"spark_attention_combine_gather_d256","spark_attention_combine_gather_d512",
	"spark_attention_combine_gather_d128","spark_attention_combine_gather_d192v128",
	"spark_attention_combine_gather_d576v512","spark_attention_combine_gather_d64",
	"spark_attention_combine_gather_d192",
	"spark_indexer_score_pooled","spark_indexer_expand_pools","spark_indexer_pool_keys","spark_attention_decode_extra_gather_d512",
	"spark_indexer_block_max","spark_indexer_candidate_mask","spark_gemm_rows64",
	"spark_attention_decode_gqa4_d256","spark_attention_decode_gqa6_d256","spark_attention_decode_gqa4_d128",
	"spark_attention_decode_gqa4_d512","spark_attention_decode_gqa4_d576v512","spark_attention_decode_gather_gqa4_d576v512",
	"spark_ssm_scan","spark_ssm_norm_gate","spark_pos_head_scale","spark_layernorm_bf16","spark_rmsnorm_affine",
	"spark_kv_compress_window","spark_hadamard_128"
};
typedef struct OpsNeedSpec
{
	const char *name;
	SparkTensor tensor;
	uint64_t bytes;
} OpsNeedSpec;
static SparkStatus OpsRefuse(const char *operation, const char *reason)
{
	fprintf(stderr,"device_ops: %s refused: %s\n",operation,reason);
	return SPARK_STATUS_INVALID_ARGUMENT;
}
static SparkStatus OpsNeed(const char *operation, const char *name, SparkTensor tensor, uint64_t bytes)
{
	if ( tensor.range.buffer == 0 || tensor.bytes < bytes || bytes == 0u )
	{
		fprintf(stderr,"device_ops: %s refused: tensor %s holds %llu bytes, the shape needs %llu\n",operation,name,
			(unsigned long long)tensor.bytes,(unsigned long long)bytes);
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	return SPARK_STATUS_OK;
}
static SparkStatus OpsNeeds(const char *operation, const OpsNeedSpec *specs, uint32_t count)
{
	for ( uint32_t i = 0u; i < count; i++ )
		if ( specs[i].name != 0 )
		{
			const SparkStatus status = OpsNeed(operation,specs[i].name,specs[i].tensor,specs[i].bytes);
			if ( status != SPARK_STATUS_OK ) return status;
		}
	return SPARK_STATUS_OK;
}
#define OPS_CHECK(op, ...) do { const OpsNeedSpec _ns[] = { __VA_ARGS__ }; \
	const SparkStatus _st = OpsNeeds((op),_ns,(uint32_t)(sizeof(_ns) / sizeof(_ns[0]))); \
	if ( _st != SPARK_STATUS_OK ) return _st; } while ( 0 )
static uint64_t OpsRowsBytes(uint32_t rows, uint32_t stride, uint32_t width, uint32_t element)
{ return ((uint64_t)(rows - 1u) * stride + width) * element; }
SparkTensor SparkTensorAt(const SparkDeviceBuffer *buffer, uint64_t offset, uint64_t bytes)
{
	SparkTensor t = { { buffer, offset }, bytes };
	return t;
}
SparkTensor SparkTensorSlice(SparkTensor tensor, uint64_t offset, uint64_t bytes)
{
	SparkTensor slice = tensor;
	slice.range.offset += offset;
	slice.bytes = offset <= tensor.bytes && bytes <= tensor.bytes - offset ? bytes : 0u;
	return slice;
}
static SparkDeviceBinding OpsBind(SparkTensor tensor, uint32_t access)
{
	SparkDeviceBinding b = { tensor.range, tensor.bytes, access };
	return b;
}
static SparkStatus OpsLaunch(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkOpsKernel kernel, uint32_t gx, uint32_t gy, uint32_t gz,
	uint32_t threads, const void *params, uint32_t params_bytes, const SparkDeviceBinding *bindings, uint32_t count)
{
	SparkDeviceLaunch launch;
	SparkStatus status;
	memset(&launch,0,sizeof(launch));
	launch.groups.x = gx;
	launch.groups.y = gy;
	launch.groups.z = gz;
	launch.threads.x = threads;
	launch.threads.y = launch.threads.z = 1u;
	launch.constants = params;
	launch.constant_bytes = params_bytes;
	launch.bindings = bindings;
	launch.binding_count = count;
	status = SparkDeviceKernelLaunch(queue,ops->kernels[kernel],&launch);
	if ( status != SPARK_STATUS_OK )
		fprintf(stderr,"device_ops: %s launch failed: %s\n",ops_kernel_names[kernel],SparkDeviceLastError()->text);
	return status;
}
SparkStatus SparkOpsLaunch(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkOpsKernel kernel, uint32_t gx, uint32_t gy, uint32_t gz,
	uint32_t threads, const void *params, uint32_t params_bytes, const SparkDeviceBinding *bindings, uint32_t count)
{
	return OpsLaunch(ops,queue,kernel,gx,gy,gz,threads,params,params_bytes,bindings,count);
}
static uint32_t OpsSkl2Direct(SparkTensor t)
{ return t.range.buffer != 0 && t.range.buffer->device != 0u && t.range.buffer->device < OPS_SKL2_SEG_BASE ? 1u : 0u; }
static uint64_t OpsSkl2Addr(SparkTensor t) { return t.range.buffer->device + t.range.offset; }
static SparkStatus OpsSkl2Launch(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkOpsSkl2Kernel kid, uint32_t gx, uint32_t gy, uint32_t gz,
	uint32_t threads, const void *const *vals, uint32_t count)
{
	SparkDeviceKernel *k = ops->skl2_kernels[kid];
	SparkDeviceKernelInfo info;
	SparkDeviceLaunch launch;
	uint8_t buf[512];
	if ( k == 0 || SparkDeviceKernelGetInfo(k,&info) != SPARK_STATUS_OK || info.parameter_count != count || info.parameter_bytes > sizeof(buf) )
		return SPARK_STATUS_UNSUPPORTED;
	memset(buf,0,sizeof(buf));
	for ( uint32_t i = 0u; i < count; i++ ) memcpy(buf + info.parameters[i].offset,vals[i],info.parameters[i].bytes);
	memset(&launch,0,sizeof(launch));
	launch.groups.x = gx; launch.groups.y = gy; launch.groups.z = gz; launch.threads.x = threads; launch.threads.y = launch.threads.z = 1u;
	launch.constants = buf; launch.constant_bytes = info.parameter_bytes;
	const SparkStatus status = SparkDeviceKernelLaunch(queue,k,&launch);
	if ( status == SPARK_STATUS_OK ) ops->skl2_launches++;
	return status;
}
static void OpsSkl2Open(SparkDeviceOps *ops, const char *library_path)
{
	const char *env = getenv("SPARK_METAL_NO_SKL2"), *slash = strrchr(library_path,'/');
	char path[PATH_MAX];
	if ( (env != 0 && strcmp(env,"1") == 0) || slash == 0 ) return;
	for ( uint32_t i = 0u; i < 2u; i++ )
		if ( snprintf(path,sizeof(path),"%.*s/%s",(int)(slash - library_path),library_path,ops_skl2_files[i]) < (int)sizeof(path) )
			(void)SparkDeviceLibraryLoad(&ops->skl2_libs[i],path,"device ops skl2");
	for ( uint32_t i = 0u; i < SPARK_OPS_SKL2_COUNT; i++ )
		if ( ops->skl2_libs[ops_skl2_specs[i].lib] != 0 )
			(void)SparkDeviceKernelCreate(&ops->skl2_kernels[i],ops->skl2_libs[ops_skl2_specs[i].lib],ops_skl2_specs[i].name);
}
SparkStatus SparkDeviceOpsOpen(SparkDeviceOps *ops, const char *library_path)
{
	SparkStatus status;
	uint32_t index;
	memset(ops,0,sizeof(*ops));
	status = SparkDeviceLibraryLoad(&ops->library,library_path,"device ops");
	for ( index = 0u; status == SPARK_STATUS_OK && index < SPARK_OPS_KERNEL_COUNT; index++ )
		status = SparkDeviceKernelCreate(&ops->kernels[index],ops->library,ops_kernel_names[index]);
	if ( status == SPARK_STATUS_OK ) status = SparkDeviceAllocate(&ops->error,SPARK_DEVICE_SPACE_SHARED_COHERENT,16u,"device ops error word");
	if ( status == SPARK_STATUS_OK ) status = SparkDeviceAllocate(&ops->partial,SPARK_DEVICE_SPACE_DEVICE_PRIVATE,SPARK_OPS_PARTIAL_BYTES,"device ops split partials");
	if ( status == SPARK_STATUS_OK ) { ops->compute_units = SparkDeviceGetProperties() != 0 ? SparkDeviceGetProperties()->compute_units : 0u; OpsSkl2Open(ops,library_path); }
	if ( status != SPARK_STATUS_OK ) { fprintf(stderr,"device_ops: cannot open %s: %s %s\n",library_path,SparkDeviceLastError()->operation,SparkDeviceLastError()->text); SparkDeviceOpsClose(ops); }
	return status;
}
void SparkDeviceOpsClose(SparkDeviceOps *ops)
{
	if ( ops->skl2_launches != 0u && getenv("SPARK_SKL2_METAL_STATS") != 0 )
		fprintf(stderr,"skl2_metal: dispatched %llu skl2 kernel launches\n",(unsigned long long)ops->skl2_launches);
	if ( ops->error.handle != 0u ) (void)SparkDeviceFree(&ops->error);
	if ( ops->partial.handle != 0u ) (void)SparkDeviceFree(&ops->partial);
	for ( uint32_t i = 0u; i < SPARK_OPS_SKL2_COUNT; i++ ) if ( ops->skl2_kernels[i] != 0 ) (void)SparkDeviceKernelDestroy(ops->skl2_kernels[i]);
	for ( uint32_t i = 0u; i < 2u; i++ ) if ( ops->skl2_libs[i] != 0 ) (void)SparkDeviceLibraryUnload(ops->skl2_libs[i]);
	for ( uint32_t i = 0u; i < SPARK_OPS_KERNEL_COUNT; i++ ) if ( ops->kernels[i] != 0 ) (void)SparkDeviceKernelDestroy(ops->kernels[i]);
	if ( ops->library != 0 ) (void)SparkDeviceLibraryUnload(ops->library);
	memset(ops,0,sizeof(*ops));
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
	const char *slash;
	SparkStatus status = SPARK_STATUS_OK;
	if ( ops_shared_users == 0u )
	{
		if ( dladdr((const void *)SparkDeviceInitialize,&info) == 0 || info.dli_fname == 0 || (slash = strrchr(info.dli_fname,'/')) == 0 ||
			(size_t)(slash - info.dli_fname) + sizeof(OPS_LIBRARY_NAME) + 1u >= sizeof(path) )
			status = OpsRefuse("acquire","the device library's directory cannot be found, so its kernel library cannot be located");
		else
		{
			memcpy(path,info.dli_fname,(size_t)(slash - info.dli_fname) + 1u);
			memcpy(path + (slash - info.dli_fname) + 1,OPS_LIBRARY_NAME,sizeof(OPS_LIBRARY_NAME));
			status = SparkDeviceOpsOpen(&ops_shared,path);
		}
	}
	if ( status == SPARK_STATUS_OK )
		ops_shared_users++;
	return status;
}
static void OpsSharedReleaseLocked(void)
{
	if ( ops_shared_users != 0u && --ops_shared_users == 0u )
		SparkDeviceOpsClose(&ops_shared);
}
static void OpsLaneFree(SparkDeviceOps *lane)
{
	if ( lane->error.handle != 0u )
		(void)SparkDeviceFree(&lane->error);
	if ( lane->partial.handle != 0u )
		(void)SparkDeviceFree(&lane->partial);
	memset(lane,0,sizeof(*lane));
}
SparkStatus SparkDeviceOpsAcquire(SparkDeviceOps **ops)
{
	return SparkDeviceOpsAcquireLane(ops,0u);
}
SparkStatus SparkDeviceOpsAcquireLane(SparkDeviceOps **ops, uint32_t lane)
{
	SparkDeviceOps *instance = lane < SPARK_OPS_MAX_LANES ? &ops_lanes[lane] : 0;
	SparkStatus status;
	*ops = 0;
	if ( instance == 0 )
		return OpsRefuse("acquire","an ops lane is below SPARK_OPS_MAX_LANES");
	pthread_mutex_lock(&ops_shared_mutex);
	status = OpsSharedAcquireLocked();
	if ( status == SPARK_STATUS_OK && lane == 0u )
		*ops = &ops_shared;
	else if ( status == SPARK_STATUS_OK && ops_lane_users[lane] != 0u )
	{
		ops_lane_users[lane]++;
		*ops = instance;
	}
	else if ( status == SPARK_STATUS_OK )
	{
		memset(instance,0,sizeof(*instance));
		instance->library = ops_shared.library;
		memcpy(instance->skl2_libs,ops_shared.skl2_libs,sizeof(instance->skl2_libs));
		memcpy(instance->kernels,ops_shared.kernels,sizeof(instance->kernels));
		memcpy(instance->skl2_kernels,ops_shared.skl2_kernels,sizeof(instance->skl2_kernels));
		instance->compute_units = ops_shared.compute_units;
		instance->lane = lane;
		status = SparkDeviceAllocate(&instance->error,SPARK_DEVICE_SPACE_SHARED_COHERENT,16u,"device ops lane error word");
		if ( status == SPARK_STATUS_OK )
			status = SparkDeviceAllocate(&instance->partial,SPARK_DEVICE_SPACE_DEVICE_PRIVATE,SPARK_OPS_PARTIAL_BYTES,"device ops lane split partials");
		if ( status == SPARK_STATUS_OK )
		{
			ops_lane_users[lane] = 1u;
			*ops = instance;
		}
		else
		{
			OpsLaneFree(instance);
			OpsSharedReleaseLocked();
		}
	}
	pthread_mutex_unlock(&ops_shared_mutex);
	return status;
}
void SparkDeviceOpsRelease(SparkDeviceOps *ops)
{
	pthread_mutex_lock(&ops_shared_mutex);
	if ( ops != 0 && ops != &ops_shared && ops >= ops_lanes && ops < ops_lanes + SPARK_OPS_MAX_LANES && ops_lane_users[ops->lane] != 0u &&
		--ops_lane_users[ops->lane] == 0u )
		OpsLaneFree(ops);
	if ( ops == &ops_shared || (ops >= ops_lanes && ops < ops_lanes + SPARK_OPS_MAX_LANES) )
		OpsSharedReleaseLocked();
	pthread_mutex_unlock(&ops_shared_mutex);
}
SparkStatus SparkDeviceOpsTakeError(SparkDeviceOps *ops, uint32_t *error)
{
	uint32_t *word = (uint32_t *)ops->error.host;
	*error = __atomic_exchange_n(word,0u,__ATOMIC_SEQ_CST);
	return *error == 0u ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}
static SparkTensor OpsErrorWord(SparkDeviceOps *ops) { return SparkTensorAt(&ops->error,0u,4u); }
static uint32_t OpsThreads(uint32_t width, uint32_t limit)
{ return ((width + 31u) & ~31u) > limit ? limit : ((width + 31u) & ~31u); }
static SparkStatus OpsGather(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor table, SparkTensor ids, SparkTensor output,
	uint32_t rows, uint32_t width, uint32_t table_rows, uint32_t first_row, uint32_t sliced)
{
	const SparkGatherParams params = { .rows = rows, .width = width, .table_rows = table_rows, .first_row = first_row, .sliced = sliced };
	if ( rows == 0u || width == 0u ) return OpsRefuse("gather","rows and width are required");
	OPS_CHECK("gather",{"table",table,(uint64_t)table_rows * width * 2u},{"ids",ids,(uint64_t)rows * 4u},{"output",output,(uint64_t)rows * width * 2u});
	const SparkDeviceBinding bindings[4] = { OpsBind(table,OPS_R),OpsBind(ids,OPS_R),OpsBind(output,OPS_W),OpsBind(OpsErrorWord(ops),OPS_RW) };
	return OpsLaunch(ops,queue,SPARK_OPS_GATHER,(width + 2047u) / 2048u,rows,1u,256u,&params,sizeof(params),bindings,4u);
}
SparkStatus SparkOpsGather(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor table, SparkTensor ids, SparkTensor output,
	uint32_t rows, uint32_t width, uint32_t table_rows)
{ return OpsGather(ops,queue,table,ids,output,rows,width,table_rows,0u,0u); }
SparkStatus SparkOpsGatherSlice(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor table, SparkTensor ids, SparkTensor output,
	uint32_t rows, uint32_t width, uint32_t table_rows, uint32_t first_row)
{ return OpsGather(ops,queue,table,ids,output,rows,width,table_rows,first_row,1u); }
SparkStatus SparkOpsRouteLocal(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor experts, const SparkRouteParams *params)
{
	const uint64_t routes = (uint64_t)params->rows * params->top_k;
	if ( params->rows == 0u || params->top_k == 0u || params->local_experts == 0u || params->first_expert + params->local_experts > params->experts )
		return OpsRefuse("route_local","rows, a top-k and a local expert range inside the layer's experts are required");
	OPS_CHECK("route_local",{"experts",experts,routes * 4u});
	const SparkDeviceBinding binding = OpsBind(experts,OPS_RW);
	return OpsLaunch(ops,queue,SPARK_OPS_ROUTE_LOCAL,(uint32_t)((routes + 255u) / 256u),1u,1u,256u,params,sizeof(*params),&binding,1u);
}
static SparkStatus OpsRankCombine(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkOpsKernel kernel, const char *operation, SparkTensor lanes,
	SparkTensor full, uint32_t ranks, uint64_t elements, uint32_t lane_bytes, uint32_t full_bytes)
{
	SparkRankParams params;
	if ( ranks == 0u || elements == 0u || elements > UINT32_MAX )
		return OpsRefuse(operation,"ranks and at most 2^32 elements are required");
	OPS_CHECK(operation,{"lanes",lanes,(uint64_t)ranks * elements * lane_bytes},{"full",full,elements * full_bytes});
	memset(&params,0,sizeof(params));
	params.elements = elements; params.ranks = ranks;
	const SparkDeviceBinding bindings[2] = { OpsBind(lanes,OPS_R),OpsBind(full,OPS_W) };
	return OpsLaunch(ops,queue,kernel,(uint32_t)(((elements + 16u / lane_bytes - 1u) / (16u / lane_bytes) + 255u) / 256u),1u,1u,256u,&params,sizeof(params),bindings,2u);
}
SparkStatus SparkOpsRankSumBf16(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor lanes, SparkTensor full, uint32_t ranks, uint64_t elements)
{ return OpsRankCombine(ops,queue,SPARK_OPS_RANK_SUM_BF16,"rank_sum_bf16",lanes,full,ranks,elements,2u,2u); }
SparkStatus SparkOpsRankSumF32(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor lanes, SparkTensor full, uint32_t ranks, uint64_t elements)
{ return OpsRankCombine(ops,queue,SPARK_OPS_RANK_SUM_F32,"rank_sum_f32",lanes,full,ranks,elements,4u,2u); }
SparkStatus SparkOpsRankMaxU64(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor lanes, SparkTensor full, uint32_t ranks, uint64_t elements)
{ return OpsRankCombine(ops,queue,SPARK_OPS_RANK_MAX_U64,"rank_max_u64",lanes,full,ranks,elements,8u,8u); }
SparkStatus SparkOpsRankRows(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor gathered, SparkTensor rows, uint32_t ranks, uint32_t row_count,
	uint32_t width)
{
	const uint64_t bytes = (uint64_t)ranks * row_count * width * 2u;
	SparkRankParams params;
	if ( ranks == 0u || row_count == 0u || width == 0u || (uint64_t)ranks * width > UINT32_MAX )
		return OpsRefuse("rank_rows","ranks, rows and a width are required");
	OPS_CHECK("rank_rows",{"gathered",gathered,bytes},{"rows",rows,bytes});
	memset(&params,0,sizeof(params));
	params.elements = (uint64_t)row_count * width; params.ranks = ranks; params.rows = row_count; params.width = width;
	const SparkDeviceBinding bindings[2] = { OpsBind(gathered,OPS_R),OpsBind(rows,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_RANK_ROWS,(((ranks * width + 7u) / 8u) + 255u) / 256u,row_count,1u,256u,&params,sizeof(params),bindings,2u);
}
SparkStatus SparkOpsHeadGateBiased(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor values, SparkTensor logits,
	const SparkTensor *bias, const SparkHeadGateParams *params)
{
	SparkHeadGateParams launch = *params;
	const uint64_t gw = params->gate_head_stride != 0u ? (uint64_t)(params->heads - 1u) * params->gate_head_stride + params->gate_offset + params->head_dimension : params->heads;
	if ( params->rows == 0u || params->heads == 0u || params->head_dimension == 0u || params->gate_stride < gw ||
		(params->gate_head_stride != 0u && params->gate_head_stride < params->head_dimension) || params->activation > SPARK_HEAD_GATE_RELU )
		return OpsRefuse("head_gate","rows, heads, head width, gate stride and known activation are required");
	launch.has_bias = bias != 0 ? 1u : 0u;
	OPS_CHECK("head_gate",{"values",values,(uint64_t)params->rows * params->heads * params->head_dimension * 2u},
		{"logits",logits,OpsRowsBytes(params->rows,params->gate_stride,(uint32_t)gw,2u)},
		{bias != 0 ? "bias" : 0,bias != 0 ? *bias : logits,(uint64_t)params->heads * 4u});
	const SparkDeviceBinding bindings[3] = { OpsBind(values,OPS_RW),OpsBind(logits,OPS_R),OpsBind(bias != 0 ? *bias : logits,OPS_R) };
	return OpsLaunch(ops,queue,SPARK_OPS_HEAD_GATE,params->heads,params->rows,1u,OpsThreads((params->head_dimension + 7u) / 8u,256u),&launch,sizeof(launch),bindings,3u);
}
SparkStatus SparkOpsHeadGate(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor values, SparkTensor logits, const SparkHeadGateParams *params)
{ return SparkOpsHeadGateBiased(ops,queue,values,logits,0,params); }
SparkStatus SparkOpsRmsNormResidual(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor hidden, const SparkTensor *addend,
	SparkTensor weight, SparkTensor output, const SparkNormParams *params)
{
	if ( params->rows == 0u || params->dimension == 0u || (addend != 0) != (params->has_addend != 0u) ||
		(params->write_sum != 0u && params->has_addend == 0u) )
		return OpsRefuse("rmsnorm_residual","rows, a dimension and a residual whenever the sum is written are required");
	const uint32_t wl = params->weightless;
	const uint64_t rb = OpsRowsBytes(params->rows,params->input_stride,params->dimension,2u);
	OPS_CHECK("rmsnorm_residual",{"hidden",hidden,rb},
		{addend != 0 ? "addend" : 0,addend != 0 ? *addend : hidden,wl == 2u ? (uint64_t)params->rows * 4u : rb},
		{wl != 1u ? "weight" : 0,weight,(uint64_t)(wl == 2u ? params->write_sum : 1u) * params->dimension * 4u},
		{"output",output,OpsRowsBytes(params->rows,params->output_stride,params->dimension,2u)});
	const SparkOpsSkl2Kernel sk = params->round_first != 0u ? SPARK_OPS_SKL2_RMS_F32_RND : SPARK_OPS_SKL2_RMS_F32;
	if ( ops->skl2_kernels[sk] != 0 && wl == 0u && params->input_stride == params->output_stride &&
		OpsSkl2Direct(hidden) && OpsSkl2Direct(weight) && OpsSkl2Direct(output) && (addend == 0 || OpsSkl2Direct(*addend)) )
	{
		const uint64_t a_in = OpsSkl2Addr(hidden), a_res = addend != 0 ? OpsSkl2Addr(*addend) : 0u, a_wt = OpsSkl2Addr(weight);
		const uint64_t a_ro = params->write_sum != 0u ? a_in : 0u, a_out = OpsSkl2Addr(output);
		const void *vals[8] = { &a_in,&a_res,&a_wt,&a_ro,&a_out,&params->dimension,&params->input_stride,&params->epsilon };
		return OpsSkl2Launch(ops,queue,sk,params->rows,1u,1u,256u,vals,8u);
	}
	const SparkDeviceBinding bindings[4] = { OpsBind(hidden,params->write_sum != 0u && wl != 2u ? OPS_RW : OPS_R),
		OpsBind(addend != 0 ? *addend : hidden,OPS_R),OpsBind(wl == 1u ? hidden : weight,OPS_R),OpsBind(output,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_RMSNORM_RESIDUAL,params->rows,1u,1u,OpsThreads(params->dimension,1024u),params,sizeof(*params),bindings,4u);
}
SparkStatus SparkOpsRmsNormGate(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor input, SparkTensor gate, SparkTensor weight,
	SparkTensor output, const SparkGatedNormParams *params)
{
	const uint32_t width = params->heads * params->head_dimension;
	if ( params->rows == 0u || params->heads == 0u || params->head_dimension == 0u )
		return OpsRefuse("rmsnorm_gate","rows, heads and a head dimension are required");
	OPS_CHECK("rmsnorm_gate",{"input",input,OpsRowsBytes(params->rows,params->input_stride,width,2u)},
		{"gate",gate,OpsRowsBytes(params->rows,params->gate_stride,params->gate_offset + width,2u)},
		{"weight",weight,(uint64_t)params->head_dimension * (params->weight_f32 != 0u ? 4u : 2u)},
		{"output",output,OpsRowsBytes(params->rows,params->output_stride,width,2u)});
	const SparkDeviceBinding bindings[4] = { OpsBind(input,OPS_R),OpsBind(gate,OPS_R),OpsBind(weight,OPS_R),OpsBind(output,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_RMSNORM_GATE,params->heads,params->rows,1u,OpsThreads(params->head_dimension,1024u),params,sizeof(*params),bindings,4u);
}
SparkStatus SparkOpsHeadRmsNormRope(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor input, SparkTensor weight, SparkTensor positions,
	SparkTensor output, const SparkHeadRopeParams *params)
{
	SparkHeadRopeParams launch = *params;
	if ( params->rows == 0u || params->heads == 0u || params->head_dimension == 0u || params->head_dimension > 1024u ||
		params->rope_dimension % 2u != 0u || params->rope_dimension > params->head_dimension ||
		params->rope_dimension / 2u > SPARK_KERNEL_ROPE_PAIRS || (params->output_head_stride != 0u && params->output_head_stride < params->head_dimension) )
		return OpsRefuse("head_rmsnorm_rope","heads of at most 1024 dimensions, an even rotary width inside the head and output heads that do not overlap are required");
	if ( launch.scale == 0.0f ) launch.scale = 1.0f;
	OPS_CHECK("head_rmsnorm_rope",
		{"input",input,OpsRowsBytes(params->rows,params->input_stride,params->input_offset + (params->heads - 1u) * params->input_head_stride + params->head_dimension,2u)},
		{params->has_weight != 0u ? "weight" : 0,weight,(uint64_t)params->head_dimension * 4u},
		{"positions",positions,(uint64_t)params->rows * 4u},
		{"output",output,OpsRowsBytes(params->rows,params->output_stride,(params->heads - 1u) * (params->output_head_stride != 0u ? params->output_head_stride : params->head_dimension) + params->head_dimension,2u)});
	const SparkDeviceBinding bindings[4] = { OpsBind(input,OPS_R),OpsBind(params->has_weight != 0u ? weight : positions,OPS_R),OpsBind(positions,OPS_R),OpsBind(output,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_HEAD_RMSNORM_ROPE,params->heads,params->rows,1u,OpsThreads(params->head_dimension,1024u),&launch,sizeof(launch),bindings,4u);
}
static SparkOpsKernel OpsGemvKernel(const SparkGemvParams *params, uint32_t rows)
{
	const uint32_t slot = rows == 8u ? 3u : rows == 4u ? 2u : rows == 2u ? 1u : 0u;
	return (SparkOpsKernel)((params->output_f32 != 0u ? SPARK_OPS_GEMV_F32_R1 : SPARK_OPS_GEMV_R1) + slot);
}
static SparkStatus OpsLinearRows(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkDeviceBinding *bindings, const SparkGemvParams *params)
{
	const uint32_t K = params->input_dimension, N = params->output_dimension, depth = SPARK_GEMM_ROWS_DEPTH;
	const uint32_t tiles = (N + SPARK_GEMM_ROWS_OUTPUTS - 1u) / SPARK_GEMM_ROWS_OUTPUTS;
	const uint32_t tile_rows = params->rows <= 16u ? 16u : params->rows <= 32u ? 32u : 64u;
	const SparkOpsKernel kernel = tile_rows == 16u ? SPARK_OPS_GEMM_ROWS16 : tile_rows == 32u ? SPARK_OPS_GEMM_ROWS32 : SPARK_OPS_GEMM_ROWS64;
	SparkGemvParams launch = *params;
	SparkDeviceBinding staged[3] = { bindings[0],bindings[1],bindings[2] };
	uint32_t splits = (SPARK_OPS_SPLIT_TARGET_GROUPS + tiles - 1u) / tiles;
	SparkStatus status;
	if ( splits > K / depth )
		splits = K / depth;
	launch.split_span = (K / depth + splits - 1u) / splits * depth;
	launch.splits = (K + launch.split_span - 1u) / launch.split_span;
	if ( launch.splits > 1u )
	{
		const uint64_t bytes = (uint64_t)launch.splits * params->rows * N * 4u;
		if ( bytes > ops->partial.bytes )
			return OpsRefuse("linear","the split partials of this shape do not fit the ops partial buffer");
		if ( ops->partial_queue != 0 && ops->partial_queue != queue )
			return(OpsRefuse("linear","the split partials belong to another queue; split projections run on one queue per ops instance"));
		ops->partial_queue = queue;
		staged[2] = OpsBind(SparkTensorAt(&ops->partial,0u,bytes),OPS_W);
	}
	status = OpsLaunch(ops,queue,kernel,(params->rows + tile_rows - 1u) / tile_rows,tiles,launch.splits,SPARK_GEMM_ROWS_THREADS,&launch,sizeof(launch),staged,3u);
	if ( status != SPARK_STATUS_OK || launch.splits == 1u )
		return status;
	staged[0] = OpsBind(SparkTensorAt(&ops->partial,0u,(uint64_t)launch.splits * params->rows * N * 4u),OPS_R);
	staged[1] = bindings[2];
	return OpsLaunch(ops,queue,SPARK_OPS_GEMM_REDUCE,((N + 7u) / 8u + 255u) / 256u,params->rows,1u,256u,&launch,sizeof(launch),staged,2u);
}
static SparkStatus OpsSkl2Linear(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkOpsSkl2Kernel kid, SparkTensor x, SparkTensor w,
	const SparkTensor *scale, SparkTensor y, const SparkTensor *experts, const SparkGemvParams *params)
{
	const uint32_t K = params->input_dimension, N = params->output_dimension, routed = experts != 0 ? 1u : 0u, z32 = 0u;
	const uint32_t chunks = scale != 0 ? K >> 4 : K >> 3;
	const uint64_t z64 = 0u, aw = OpsSkl2Addr(w), ax = OpsSkl2Addr(x), ay = OpsSkl2Addr(y), asc = scale != 0 ? OpsSkl2Addr(*scale) : 0u;
	const uint64_t ob = params->output_f32 == 0u ? ay : 0u, of = params->output_f32 != 0u ? ay : 0u, ar = routed != 0u ? OpsSkl2Addr(*experts) : 0u;
	const uint64_t wgc64 = (uint64_t)N * chunks, sgs64 = (uint64_t)N * params->scale_stride;
	if ( ops->skl2_kernels[kid] == 0 || params->input_stride != K || !OpsSkl2Direct(x) || !OpsSkl2Direct(w) || !OpsSkl2Direct(y) ||
		(scale != 0 && !OpsSkl2Direct(*scale)) || (routed != 0u && (!OpsSkl2Direct(*experts) || wgc64 > UINT32_MAX || sgs64 > UINT32_MAX)) ||
		(aw & 15u) != 0u || (ax & 15u) != 0u )
		return SPARK_STATUS_UNSUPPORTED;
	if ( routed == 0u )
	{
		const uint32_t r1 = kid == SPARK_OPS_SKL2_DENSE_FP8_R1 || kid == SPARK_OPS_SKL2_DENSE_MXFP8_R1 ? 1u : 4u;
		const void *vals[16] = { &aw,&ax,&ob,&of,&asc,&z64,&z64,&z64,&z64,&z32,&params->rows,&K,&N,&params->output_stride,&z32,&params->scale_stride };
		return OpsSkl2Launch(ops,queue,kid,(N + 7u) / 8u,(params->rows + r1 - 1u) / r1,1u,256u,vals,16u);
	}
	const uint32_t wgc = (uint32_t)wgc64, sgs = (uint32_t)sgs64;
	const void *vals[18] = { &aw,&ax,&ob,&of,&asc,&z64,&ar,&z64,&wgc,&z32,&params->rows,&params->route_divisor,&K,&N,&params->output_stride,&z32,&sgs,&params->scale_stride };
	return OpsSkl2Launch(ops,queue,kid,(N + 7u) / 8u,params->rows,1u,256u,vals,18u);
}
SparkStatus SparkOpsLinear(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor x, SparkTensor w, SparkTensor y, const SparkGemvParams *params)
{
	const uint32_t K = params->input_dimension, N = params->output_dimension;
	const uint32_t element = params->output_f32 != 0u ? 4u : 2u;
	SparkGemvParams chunk;
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t done;
	const uint32_t gemv = (params->projection == SPARK_PROJECTION_GEMV && (params->rows <= SPARK_OPS_GEMV_MAX_ROWS || params->row_exact != 0u)) ||
		K % SPARK_GEMM_ROWS_DEPTH != 0u ? 1u : 0u;
	if ( params->rows == 0u || K == 0u || N == 0u || K % 8u != 0u || params->input_stride % 8u != 0u || params->input_stride < K ||
		(params->projection != SPARK_PROJECTION_GEMV && params->projection != SPARK_PROJECTION_ROW_TILES) ||
		(params->projection == SPARK_PROJECTION_ROW_TILES && params->row_exact != 0u && params->rows > SPARK_OPS_DECODE_MAX_ROWS) )
		return OpsRefuse("linear","a known projection family, an input width that is a multiple of 8, a stride that covers it, "
			"and row-exact frames of at most the decode rows on row tiles");
	OPS_CHECK("linear",{"input",x,OpsRowsBytes(params->rows,params->input_stride,K,2u)},
		{"weight",w,(uint64_t)N * K * 2u},{"output",y,OpsRowsBytes(params->rows,params->output_stride,N,element)});
	SparkDeviceBinding bindings[3] = { OpsBind(x,OPS_R),OpsBind(w,OPS_R),OpsBind(y,OPS_W) };
	if ( gemv == 0u && params->rows > SPARK_OPS_DECODE_MAX_ROWS )
		return OpsLaunch(ops,queue,params->output_f32 != 0u ? SPARK_OPS_GEMM_F32 : SPARK_OPS_GEMM,(N + OPS_GEMM_OUTPUTS - 1u) / OPS_GEMM_OUTPUTS,
			(params->rows + OPS_GEMM_ROWS - 1u) / OPS_GEMM_ROWS,1u,128u,params,sizeof(*params),bindings,3u);
	if ( gemv == 0u )
		return OpsLinearRows(ops,queue,bindings,params);
	if ( OpsSkl2Linear(ops,queue,SPARK_OPS_SKL2_DENSE_BF16,x,w,0,y,0,params) == SPARK_STATUS_OK )
		return SPARK_STATUS_OK;
	for ( done = 0u; status == SPARK_STATUS_OK && done < params->rows; done += chunk.rows )
	{
		const uint32_t left = params->rows - done;
		chunk = *params;
		chunk.rows = params->row_exact != 0u ? (left >= 2u ? 2u : 1u) : left >= SPARK_OPS_GEMV_PASS_ROWS ? SPARK_OPS_GEMV_PASS_ROWS : left >= 4u ? 4u : left >= 2u ? 2u : 1u;
		bindings[0] = OpsBind(SparkTensorSlice(x,(uint64_t)done * params->input_stride * 2u,OpsRowsBytes(chunk.rows,params->input_stride,K,2u)),OPS_R);
		bindings[2] = OpsBind(SparkTensorSlice(y,(uint64_t)done * params->output_stride * element,OpsRowsBytes(chunk.rows,params->output_stride,N,element)),OPS_W);
		const uint32_t outputs = SPARK_GEMV_ROW_OUTPUTS(chunk.rows);
		status = OpsLaunch(ops,queue,OpsGemvKernel(params,chunk.rows),(N + outputs - 1u) / outputs,1u,1u,128u,&chunk,sizeof(chunk),bindings,3u);
	}
	return status;
}
SparkStatus SparkOpsLinearFp8(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor x, SparkTensor w, SparkTensor scale, SparkTensor dequant,
	SparkTensor y, const SparkGemvParams *params)
{
	const uint32_t K = params->input_dimension, N = params->output_dimension, mx = params->scale_group == SPARK_MXFP8_GROUP ? 1u : 0u;
	const uint32_t scale_columns = mx != 0u ? K / SPARK_MXFP8_GROUP : (K + SPARK_FP8_SCALE_K - 1u) / SPARK_FP8_SCALE_K;
	SparkDeviceBinding bindings[4];
	SparkGemvParams chunk;
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t done;
	if ( params->rows == 0u || K == 0u || N == 0u || K % (mx != 0u ? SPARK_MXFP8_GROUP : SPARK_FP8_CHUNK) != 0u || params->input_stride % 8u != 0u ||
		params->input_stride < K || params->output_f32 != 0u || params->scale_stride < scale_columns || (params->scale_group != 0u && mx == 0u) )
		return OpsRefuse("linear_fp8","an input width that is a multiple of 16 (32 for MX scales), a stride that covers it, BF16 output and a scale row "
			"per 128 inputs in f32 or per 32 inputs in UE8M0");
	OPS_CHECK("linear_fp8",{"input",x,OpsRowsBytes(params->rows,params->input_stride,K,2u)},{"weight",w,(uint64_t)N * K},
		{"scale",scale,(uint64_t)N * params->scale_stride * (mx != 0u ? 1u : 4u)},{"output",y,OpsRowsBytes(params->rows,params->output_stride,N,2u)});
	if ( params->rows > SPARK_OPS_FP8_GEMV_ROWS && params->row_exact == 0u && K % (mx != 0u ? SPARK_MXFP8_GROUP : SPARK_FP8_SCALE_K) == 0u )
	{
		OPS_CHECK("linear_fp8",{"dequant",dequant,(uint64_t)N * K * 2u});
		bindings[0] = OpsBind(w,OPS_R); bindings[1] = OpsBind(scale,OPS_R); bindings[2] = OpsBind(dequant,OPS_W);
		status = OpsLaunch(ops,queue,mx != 0u ? SPARK_OPS_DEQUANT_MXFP8 : SPARK_OPS_DEQUANT_FP8,(K / 8u + 255u) / 256u,N,1u,256u,params,sizeof(*params),bindings,3u);
		if ( status != SPARK_STATUS_OK )
			return status;
		bindings[0] = OpsBind(x,OPS_R); bindings[1] = OpsBind(dequant,OPS_R); bindings[2] = OpsBind(scale,OPS_R); bindings[3] = OpsBind(y,OPS_W);
		return OpsLaunch(ops,queue,mx != 0u ? SPARK_OPS_GEMM_MXFP8_BLOCKS : SPARK_OPS_GEMM_FP8_BLOCKS,(N + OPS_GEMM_OUTPUTS - 1u) / OPS_GEMM_OUTPUTS,
			(params->rows + (mx != 0u ? OPS_GEMM_ROWS : 64u) - 1u) / (mx != 0u ? OPS_GEMM_ROWS : 64u),1u,128u,params,sizeof(*params),bindings,4u);
	}
	bindings[1] = OpsBind(w,OPS_R); bindings[2] = OpsBind(scale,OPS_R);
	if ( OpsSkl2Linear(ops,queue,mx != 0u ? (params->rows == 1u ? SPARK_OPS_SKL2_DENSE_MXFP8_R1 : SPARK_OPS_SKL2_DENSE_MXFP8) :
		(params->rows == 1u ? SPARK_OPS_SKL2_DENSE_FP8_R1 : SPARK_OPS_SKL2_DENSE_FP8),x,w,&scale,y,0,params) == SPARK_STATUS_OK )
		return SPARK_STATUS_OK;
	for ( done = 0u; status == SPARK_STATUS_OK && done < params->rows; done += chunk.rows )
	{
		const uint32_t left = params->rows - done;
		chunk = *params;
		chunk.rows = params->row_exact != 0u ? (left >= 2u ? 2u : 1u) : left >= SPARK_OPS_GEMV_PASS_ROWS ? SPARK_OPS_GEMV_PASS_ROWS : left >= 4u ? 4u : left >= 2u ? 2u : 1u;
		bindings[0] = OpsBind(SparkTensorSlice(x,(uint64_t)done * params->input_stride * 2u,OpsRowsBytes(chunk.rows,params->input_stride,K,2u)),OPS_R);
		bindings[3] = OpsBind(SparkTensorSlice(y,(uint64_t)done * params->output_stride * 2u,OpsRowsBytes(chunk.rows,params->output_stride,N,2u)),OPS_W);
		const uint32_t outputs = SPARK_GEMV_ROW_OUTPUTS(chunk.rows), slot = chunk.rows == 8u ? 3u : chunk.rows == 4u ? 2u : chunk.rows == 2u ? 1u : 0u;
		status = OpsLaunch(ops,queue,(SparkOpsKernel)((mx != 0u ? SPARK_OPS_GEMV_MXFP8_R1 : SPARK_OPS_GEMV_FP8_R1) + slot),(N + outputs - 1u) / outputs,1u,1u,128u,&chunk,sizeof(chunk),bindings,4u);
	}
	return status;
}
SparkStatus SparkOpsCausalConvBiased(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor window, const SparkOpsSequences *sequences,
	SparkTensor input, SparkTensor weight, const SparkTensor *bias, SparkTensor output, const SparkConvParams *params)
{
	SparkConvParams launch = *params;
	if ( params->channels == 0u || params->sequences == 0u || params->kernel_taps == 0u || params->kernel_taps > 8u ||
		SPARK_CONV_SPAN(params->kernel_taps,params->dilation) > SPARK_CONV_SPAN_MAX || params->sequences != sequences->sequences ||
		params->commit != sequences->commit )
		return OpsRefuse("causal_conv","channels, one to eight taps spanning at most 16 entries and matching sequence tables are required");
	launch.has_bias = bias != 0 ? 1u : 0u;
	OPS_CHECK("causal_conv",{"state_index",sequences->state_index,(uint64_t)params->sequences * 4u},
		{"row_begin",sequences->row_begin,((uint64_t)params->sequences + 1u) * 4u},
		{"weight",weight,(uint64_t)params->channels * params->kernel_taps * (params->weight_f32 != 0u ? 4u : 2u)},
		{"window",window,(uint64_t)params->channels * SPARK_CONV_SPAN(params->kernel_taps,params->dilation) * 2u},
		{bias != 0 ? "bias" : 0,bias != 0 ? *bias : weight,(uint64_t)params->channels * 2u});
	if ( params->tree != sequences->tree || (params->tree != 0u && (params->commit != 0u || sequences->parent_rows.range.buffer == 0)) )
		return OpsRefuse("causal_conv","a tree step carries its parent rows and never commits");
	if ( params->tree != 0u && input.range.buffer == output.range.buffer && input.range.offset == output.range.offset )
		return OpsRefuse("causal_conv","a tree step reads its ancestors' inputs, so its input cannot be its output");
	const SparkDeviceBinding bindings[8] = { OpsBind(window,OPS_RW),OpsBind(sequences->state_index,OPS_R),OpsBind(sequences->row_begin,OPS_R),
		OpsBind(input,OPS_R),OpsBind(weight,OPS_R),OpsBind(output,OPS_W),OpsBind(params->tree != 0u ? sequences->parent_rows : sequences->row_begin,OPS_R),
		OpsBind(bias != 0 ? *bias : weight,OPS_R) };
	return OpsLaunch(ops,queue,SPARK_OPS_CAUSAL_CONV,(params->channels + 63u) / 64u,params->sequences,1u,64u,&launch,sizeof(launch),bindings,8u);
}
SparkStatus SparkOpsCausalConv(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor window, const SparkOpsSequences *sequences,
	SparkTensor input, SparkTensor weight, SparkTensor output, const SparkConvParams *params)
{ return SparkOpsCausalConvBiased(ops,queue,window,sequences,input,weight,0,output,params); }
SparkStatus SparkOpsSsmScan(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor state, const SparkOpsSequences *sequences,
	SparkTensor xbc, SparkTensor proj, SparkTensor a_log, SparkTensor d_skip, SparkTensor dt_bias, SparkTensor out_y, const SparkSsmParams *params)
{
	const uint64_t d_in = (uint64_t)params->heads * params->head_dimension, st_b = d_in * params->state_dimension * 4u;
	if ( params->rows == 0u || params->sequences == 0u || params->heads == 0u || params->head_dimension == 0u ||
		params->state_dimension == 0u || params->state_dimension > 128u || params->groups == 0u || params->heads % params->groups != 0u ||
		params->sequences != sequences->sequences || params->commit != sequences->commit || params->tree != sequences->tree )
		return OpsRefuse("ssm_scan","valid ssm geometry and matching sequence tables are required");
	OPS_CHECK("ssm_scan",{"state",state,st_b},{"a_log",a_log,(uint64_t)params->heads * 4u},{"d_skip",d_skip,(uint64_t)params->heads * 4u},
		{"dt_bias",dt_bias,(uint64_t)params->heads * 4u},{"out_y",out_y,(uint64_t)params->rows * d_in * 4u});
	const SparkDeviceBinding b[12] = { OpsBind(state,OPS_RW),OpsBind(sequences->state_index,OPS_R),OpsBind(sequences->row_begin,OPS_R),
		OpsBind(xbc,OPS_R),OpsBind(proj,OPS_R),OpsBind(a_log,OPS_R),OpsBind(d_skip,OPS_R),OpsBind(dt_bias,OPS_R),OpsBind(out_y,OPS_W),
		OpsBind(params->tree != 0u ? sequences->state_loads : sequences->row_begin,OPS_R),
		OpsBind(params->tree != 0u ? sequences->state_saves : sequences->row_begin,OPS_R),
		OpsBind(params->tree != 0u ? sequences->snapshots : state,OPS_RW) };
	return OpsLaunch(ops,queue,SPARK_OPS_SSM_SCAN,params->heads,params->sequences,1u,128u,params,sizeof(*params),b,12u);
}
SparkStatus SparkOpsSsmNormGate(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor y, SparkTensor proj, SparkTensor weight,
	SparkTensor output, const SparkSsmParams *params)
{
	const uint64_t d_in = (uint64_t)params->heads * params->head_dimension;
	if ( params->rows == 0u || params->heads == 0u || params->head_dimension == 0u || params->groups == 0u || d_in % params->groups != 0u )
		return OpsRefuse("ssm_norm_gate","rows, heads, head dimension and group count are required");
	OPS_CHECK("ssm_norm_gate",{"y",y,(uint64_t)params->rows * d_in * 4u},{"weight",weight,d_in * 2u},{"output",output,(uint64_t)params->rows * d_in * 2u});
	const SparkDeviceBinding b[4] = { OpsBind(y,OPS_R),OpsBind(proj,OPS_R),OpsBind(weight,OPS_R),OpsBind(output,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_SSM_NORM_GATE,params->rows,params->groups,1u,256u,params,sizeof(*params),b,4u);
}
uint64_t SparkOpsDeltaScratchBytes(uint32_t rows, uint32_t key_heads, uint32_t value_heads, uint32_t key_dimension)
{ return ((uint64_t)rows * key_heads * key_dimension * 2u + (uint64_t)rows * value_heads * 2u) * 4u; }
SparkStatus SparkOpsGatedDelta(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor state, const SparkOpsSequences *sequences,
	SparkTensor mix, SparkTensor gates, SparkTensor log_scale, SparkTensor bias, SparkTensor scratch, SparkTensor output,
	const SparkDeltaParams *params)
{
	const uint64_t vectors = (uint64_t)params->rows * params->key_heads * params->key_dimension * 4u;
	const uint64_t scalars = (uint64_t)params->rows * params->value_heads * 4u;
	if ( params->rows == 0u || params->key_heads == 0u || params->value_heads % params->key_heads != 0u ||
		params->key_dimension != SPARK_OPS_DELTA_KEY_DIM || params->value_dimension % 4u != 0u || params->value_dimension == 0u ||
		params->sequences != sequences->sequences || params->commit != sequences->commit || params->value_heads / params->key_heads > 128u )
		return OpsRefuse("gated_delta","128-dimensional keys, value heads in whole groups per key head and matching sequence tables are required");
	if ( params->tree != sequences->tree || (params->tree != 0u && (params->commit != 0u || sequences->state_loads.range.buffer == 0 ||
		sequences->state_saves.range.buffer == 0 || sequences->snapshots.range.buffer == 0)) )
		return OpsRefuse("gated_delta","a tree step carries its state loads, saves and snapshots and never commits");
	OPS_CHECK("gated_delta",
		{"scratch",scratch,SparkOpsDeltaScratchBytes(params->rows,params->key_heads,params->value_heads,params->key_dimension)},
		{"state",state,(uint64_t)params->value_heads * params->key_dimension * params->value_dimension * 4u},
		{"log_scale",log_scale,(uint64_t)params->value_heads * 4u},{"bias",bias,(uint64_t)params->value_heads * 4u},
		{"output",output,OpsRowsBytes(params->rows,params->output_stride,params->value_heads * params->value_dimension,2u)},
		{params->tree != 0u ? "state_loads" : 0,sequences->state_loads,(uint64_t)params->rows * 4u},
		{params->tree != 0u ? "state_saves" : 0,sequences->state_saves,(uint64_t)params->rows * 4u},
		{params->tree != 0u ? "snapshots" : 0,sequences->snapshots,(uint64_t)SPARK_DELTA_SNAPSHOT_MAX * params->value_heads * params->key_dimension * params->value_dimension * 4u});
	const SparkTensor query = SparkTensorSlice(scratch,0u,vectors), key = SparkTensorSlice(scratch,vectors,vectors);
	const SparkTensor decay = SparkTensorSlice(scratch,2u * vectors,scalars), beta = SparkTensorSlice(scratch,2u * vectors + scalars,scalars);
	const SparkDeviceBinding prep[8] = { OpsBind(mix,OPS_R),OpsBind(gates,OPS_R),OpsBind(log_scale,OPS_R),OpsBind(bias,OPS_R),
		OpsBind(query,OPS_W),OpsBind(key,OPS_W),OpsBind(decay,OPS_W),OpsBind(beta,OPS_W) };
	const SparkStatus status = OpsLaunch(ops,queue,SPARK_OPS_DELTA_PREPARE,params->key_heads,params->rows,1u,params->key_dimension,params,sizeof(*params),prep,8u);
	if ( status != SPARK_STATUS_OK )
		return status;
	const SparkDeviceBinding rule[12] = { OpsBind(state,OPS_RW),OpsBind(sequences->state_index,OPS_R),OpsBind(sequences->row_begin,OPS_R),
		OpsBind(query,OPS_R),OpsBind(key,OPS_R),OpsBind(decay,OPS_R),OpsBind(beta,OPS_R),OpsBind(mix,OPS_R),OpsBind(output,OPS_W),
		OpsBind(params->tree != 0u ? sequences->state_loads : sequences->row_begin,OPS_R),
		OpsBind(params->tree != 0u ? sequences->state_saves : sequences->row_begin,OPS_R),
		OpsBind(params->tree != 0u ? sequences->snapshots : state,OPS_RW) };
	return OpsLaunch(ops,queue,SPARK_OPS_DELTA_RULE,(params->value_dimension + 15u) / 16u,params->value_heads,params->sequences,128u,params,sizeof(*params),rule,12u);
}
uint64_t SparkOpsChannelDeltaScratchBytes(uint32_t rows, uint32_t heads, uint32_t key_dimension)
{ return ((uint64_t)rows * heads * key_dimension * 3u + (uint64_t)rows * heads) * 4u; }
SparkStatus SparkOpsChannelDelta(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor state, const SparkOpsSequences *sequences,
	SparkTensor mix, SparkTensor decay_logits, SparkTensor beta_logits, SparkTensor log_scale, SparkTensor bias, SparkTensor scratch, SparkTensor output,
	const SparkDeltaParams *params)
{
	const uint64_t vectors = (uint64_t)params->rows * params->key_heads * params->key_dimension * 4u;
	SparkDeltaParams launch = *params;
	if ( params->rows == 0u || params->key_heads == 0u || params->value_heads != params->key_heads || params->key_dimension != SPARK_OPS_DELTA_KEY_DIM ||
		params->value_dimension % 4u != 0u || params->value_dimension == 0u || params->sequences != sequences->sequences ||
		params->commit != sequences->commit || params->gate_stride < params->key_heads * params->key_dimension || params->beta_stride < params->key_heads )
		return OpsRefuse("channel_delta","128-dimensional keys, one value head per key head, per-channel decay rows and matching sequence tables are required");
	launch.channel_decay = 1u;
	OPS_CHECK("channel_delta",
		{"scratch",scratch,SparkOpsChannelDeltaScratchBytes(params->rows,params->key_heads,params->key_dimension)},
		{"state",state,(uint64_t)params->value_heads * params->key_dimension * params->value_dimension * 4u},
		{"decay_logits",decay_logits,OpsRowsBytes(params->rows,params->gate_stride,params->key_heads * params->key_dimension,2u)},
		{"beta_logits",beta_logits,OpsRowsBytes(params->rows,params->beta_stride,params->key_heads,2u)},
		{"log_scale",log_scale,(uint64_t)params->key_heads * 4u},{"bias",bias,(uint64_t)params->key_heads * params->key_dimension * 4u},
		{"output",output,OpsRowsBytes(params->rows,params->output_stride,params->value_heads * params->value_dimension,2u)});
	const SparkTensor query = SparkTensorSlice(scratch,0u,vectors), key = SparkTensorSlice(scratch,vectors,vectors);
	const SparkTensor decay = SparkTensorSlice(scratch,2u * vectors,vectors), beta = SparkTensorSlice(scratch,3u * vectors,(uint64_t)params->rows * params->key_heads * 4u);
	const SparkDeviceBinding prep[9] = { OpsBind(mix,OPS_R),OpsBind(decay_logits,OPS_R),OpsBind(beta_logits,OPS_R),OpsBind(log_scale,OPS_R),OpsBind(bias,OPS_R),
		OpsBind(query,OPS_W),OpsBind(key,OPS_W),OpsBind(decay,OPS_W),OpsBind(beta,OPS_W) };
	const SparkStatus status = OpsLaunch(ops,queue,SPARK_OPS_CHANNEL_DELTA_PREPARE,params->key_heads,params->rows,1u,params->key_dimension,&launch,sizeof(launch),prep,9u);
	if ( status != SPARK_STATUS_OK )
		return status;
	const SparkDeviceBinding rule[9] = { OpsBind(state,OPS_RW),OpsBind(sequences->state_index,OPS_R),OpsBind(sequences->row_begin,OPS_R),
		OpsBind(query,OPS_R),OpsBind(key,OPS_R),OpsBind(decay,OPS_R),OpsBind(beta,OPS_R),OpsBind(mix,OPS_R),OpsBind(output,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_DELTA_RULE,(params->value_dimension + 15u) / 16u,params->value_heads,params->sequences,128u,&launch,sizeof(launch),rule,9u);
}
SparkStatus SparkOpsKvStore(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsPaged *paged, SparkTensor key, SparkTensor value,
	const SparkKvParams *params)
{
	if ( params->rows == 0u || params->kv_heads != paged->kv_heads || params->page_slots != paged->page_slots ||
		params->pages_per_sequence != paged->pages_per_sequence || params->pool_pages != paged->pool_pages || params->head_dimension == 0u )
		return OpsRefuse("kv_store","the store geometry must match the paged pool");
	const uint32_t values = params->value_dimension != 0u ? params->value_dimension : params->head_dimension;
	OPS_CHECK("kv_store",
		{"pool",paged->pool,(uint64_t)paged->pool_pages * paged->page_slots * paged->kv_heads * (params->head_dimension + values) * 2u},
		{"key",key,OpsRowsBytes(params->rows,params->key_stride,params->kv_heads * params->head_dimension,2u)},
		{"value",value,OpsRowsBytes(params->rows,params->value_stride,params->value_offset + params->kv_heads * values,2u)});
	const SparkDeviceBinding bindings[7] = { OpsBind(key,OPS_R),OpsBind(value,OPS_R),OpsBind(paged->sequence_of_row,OPS_R),
		OpsBind(paged->tree != 0u ? paged->slots : paged->positions,OPS_R),OpsBind(paged->page_table,OPS_R),OpsBind(paged->pool,OPS_RW),OpsBind(OpsErrorWord(ops),OPS_RW) };
	return OpsLaunch(ops,queue,params->skip != 0u ? SPARK_OPS_KV_STORE_SKIP : SPARK_OPS_KV_STORE,params->rows,params->kv_heads,1u,
		OpsThreads((params->head_dimension + 7u) / 8u,256u),params,sizeof(*params),bindings,7u);
}
SparkStatus SparkOpsKvMove(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsPaged *paged, SparkTensor sources, SparkTensor destinations,
	const SparkKvParams *params)
{
	if ( params->rows == 0u || params->kv_heads != paged->kv_heads || params->page_slots != paged->page_slots ||
		params->pages_per_sequence != paged->pages_per_sequence || params->pool_pages != paged->pool_pages || params->head_dimension == 0u )
		return OpsRefuse("kv_move","the move geometry must match the paged pool");
	OPS_CHECK("kv_move",{"sources",sources,(uint64_t)params->rows * 4u},{"destinations",destinations,(uint64_t)params->rows * 4u});
	const SparkDeviceBinding bindings[6] = { OpsBind(paged->sequence_of_row,OPS_R),OpsBind(sources,OPS_R),OpsBind(destinations,OPS_R),
		OpsBind(paged->page_table,OPS_R),OpsBind(paged->pool,OPS_RW),OpsBind(OpsErrorWord(ops),OPS_RW) };
	return OpsLaunch(ops,queue,SPARK_OPS_KV_MOVE,params->rows,params->kv_heads,1u,OpsThreads((params->head_dimension + 7u) / 8u,256u),params,sizeof(*params),bindings,6u);
}
static uint32_t OpsAttentionValueDimension(const SparkAttentionParams *params)
{ return params->value_dimension != 0u ? params->value_dimension : params->head_dimension; }
static uint32_t OpsAttentionWidth(const SparkAttentionParams *params)
{
	const uint32_t d = params->head_dimension, vd = OpsAttentionValueDimension(params);
	return d == SPARK_OPS_ATTENTION_WIDE_HEAD_DIM ? 1u : d == SPARK_OPS_ATTENTION_NARROW_HEAD_DIM ? 2u :
		d == SPARK_OPS_ATTENTION_SPLIT_KEY_DIM ? (vd == SPARK_OPS_ATTENTION_SPLIT_VALUE_DIM ? 3u : 6u) :
		d == SPARK_OPS_ATTENTION_LATENT_KEY_DIM ? 4u : d == SPARK_OPS_ATTENTION_TINY_HEAD_DIM ? 5u : 0u;
}
static uint32_t OpsAttentionShapeKnown(const SparkAttentionParams *params)
{
	const uint32_t key = params->head_dimension, value = OpsAttentionValueDimension(params);
	if ( key == SPARK_OPS_ATTENTION_SPLIT_KEY_DIM )
		return value == SPARK_OPS_ATTENTION_SPLIT_VALUE_DIM || value == key ? 1u : 0u;
	if ( key == SPARK_OPS_ATTENTION_LATENT_KEY_DIM )
		return value == SPARK_OPS_ATTENTION_LATENT_VALUE_DIM ? 1u : 0u;
	return value == key && (key == SPARK_OPS_ATTENTION_HEAD_DIM || key == SPARK_OPS_ATTENTION_WIDE_HEAD_DIM ||
		key == SPARK_OPS_ATTENTION_NARROW_HEAD_DIM || key == SPARK_OPS_ATTENTION_TINY_HEAD_DIM) ? 1u : 0u;
}
static uint32_t OpsAttentionFillsDevice(const SparkDeviceOps *ops, const SparkAttentionParams *params, const uint32_t *host_sequence_of_row)
{
	const uint32_t block_rows = SPARK_ATTENTION_BLOCK_ROWS(params->head_dimension);
	uint64_t blocks = 0u;
	uint32_t begin, end;
	for ( begin = 0u; begin < params->rows; begin = end )
	{
		for ( end = begin + 1u; end < params->rows && host_sequence_of_row[end] == host_sequence_of_row[begin]; end++ )
			continue;
		blocks += (end - begin + block_rows - 1u) / block_rows;
	}
	return blocks * params->heads * 5u >= (uint64_t)ops->compute_units * 8u ? 1u : 0u;
}
static SparkStatus OpsAttentionPrefill(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkDeviceBinding *bindings,
	const SparkAttentionParams *params, const uint32_t *host_sequence_of_row)
{
	SparkAttentionParams segment = *params;
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t begin, end;
	for ( begin = 0u; status == SPARK_STATUS_OK && begin < params->rows; begin = end )
	{
		for ( end = begin + 1u; end < params->rows && host_sequence_of_row[end] == host_sequence_of_row[begin]; end++ )
			continue;
		const uint32_t block_rows = SPARK_ATTENTION_BLOCK_ROWS(params->head_dimension);
		segment.row_offset = begin; segment.rows = end;
		status = OpsLaunch(ops,queue,(SparkOpsKernel)(SPARK_OPS_ATTENTION_PREFILL + OpsAttentionWidth(params)),params->partitions,params->heads,
			(end - begin + block_rows - 1u) / block_rows,params->head_dimension > 256u ? 256u : 128u,&segment,sizeof(segment),bindings,7u);
	}
	return status;
}
static uint32_t OpsAttentionWindowPartitions(uint32_t longest, uint32_t window)
{
	const uint32_t all = (longest + SPARK_ATTENTION_DECODE_PARTITION_KEYS - 1u) / SPARK_ATTENTION_DECODE_PARTITION_KEYS;
	const uint32_t spanned = (uint32_t)(((uint64_t)window + 2u * SPARK_ATTENTION_DECODE_PARTITION_KEYS - 2u) / SPARK_ATTENTION_DECODE_PARTITION_KEYS);
	return window != 0u && spanned < all ? spanned : all;
}
uint64_t SparkOpsAttentionScratchBytes(uint32_t rows, uint32_t heads, uint32_t head_dimension, uint32_t positions)
{
	const uint64_t decode = (uint64_t)rows * ((positions + SPARK_ATTENTION_DECODE_PARTITION_KEYS - 1u) / SPARK_ATTENTION_DECODE_PARTITION_KEYS);
	const uint64_t prefill = (uint64_t)rows * ((positions + SPARK_ATTENTION_PREFILL_PARTITION_KEYS - 1u) / SPARK_ATTENTION_PREFILL_PARTITION_KEYS);
	return (decode > prefill ? decode : prefill) * heads * (head_dimension + 2u) * 4u;
}
static SparkOpsKernel OpsAttentionDecodeKernel(const SparkAttentionParams *p, uint32_t g, uint32_t gather, uint32_t *heads)
{
	const uint32_t d = p->head_dimension, vd = OpsAttentionValueDimension(p), a4 = g % 4u == 0u && p->first_head % 4u == 0u && p->heads % 4u == 0u;
	if ( !gather && d == SPARK_OPS_ATTENTION_HEAD_DIM && vd == d && g % 6u == 0u && p->first_head % 6u == 0u && p->heads % 6u == 0u ) { *heads = p->heads / 6u; return SPARK_OPS_ATTENTION_DECODE_GQA6; }
	if ( a4 && d == SPARK_OPS_ATTENTION_LATENT_KEY_DIM && vd == SPARK_OPS_ATTENTION_LATENT_VALUE_DIM ) { *heads = p->heads / 4u; return gather ? SPARK_OPS_ATTENTION_DECODE_GATHER_GQA4_LATENT : SPARK_OPS_ATTENTION_DECODE_GQA4_LATENT; }
	if ( !gather && a4 && d == vd && (d == SPARK_OPS_ATTENTION_HEAD_DIM || d == SPARK_OPS_ATTENTION_NARROW_HEAD_DIM || d == SPARK_OPS_ATTENTION_WIDE_HEAD_DIM) )
	{ *heads = p->heads / 4u; return d == SPARK_OPS_ATTENTION_HEAD_DIM ? SPARK_OPS_ATTENTION_DECODE_GQA4 : d == SPARK_OPS_ATTENTION_NARROW_HEAD_DIM ? SPARK_OPS_ATTENTION_DECODE_GQA4_NARROW : SPARK_OPS_ATTENTION_DECODE_GQA4_WIDE; }
	*heads = p->heads; return (SparkOpsKernel)((gather ? SPARK_OPS_ATTENTION_DECODE_GATHER : SPARK_OPS_ATTENTION_DECODE) + OpsAttentionWidth(p));
}
static SparkStatus OpsAttentionCombineLaunch(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkOpsKernel kernel, const SparkOpsPaged *paged,
	const SparkOpsPaged *extra, SparkTensor partial, SparkTensor gate_or_query, SparkTensor output, const SparkTensor *sinks, const SparkAttentionParams *launch)
{
	const SparkDeviceBinding bindings[6] = { OpsBind(partial,OPS_R),OpsBind(gate_or_query,OPS_R),OpsBind(paged->positions,OPS_R),
		OpsBind(output,OPS_W),OpsBind(sinks != 0 ? *sinks : partial,OPS_R),OpsBind(extra != 0 ? extra->positions : paged->positions,OPS_R) };
	return OpsLaunch(ops,queue,kernel,launch->heads,launch->rows,1u,256u,launch,sizeof(*launch),bindings,extra != 0 ? 6u : 5u);
}
SparkStatus SparkOpsAttention(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsPaged *paged, SparkTensor query, SparkTensor gate,
	const SparkTensor *sinks, SparkTensor partial, SparkTensor output, const SparkAttentionParams *params, const uint32_t *host_positions,
	const uint32_t *host_sequence_of_row)
{
	SparkAttentionParams launch = *params;
	SparkStatus status;
	uint32_t row, longest = 0u, run = 0u, widest = 0u, decode;
	if ( launch.group == 0u && params->kv_heads != 0u && params->heads % params->kv_heads == 0u )
		launch.group = params->heads / params->kv_heads;
	if ( params->rows == 0u || params->heads == 0u || params->kv_heads != paged->kv_heads || launch.group == 0u ||
		(uint64_t)params->first_head + params->heads > (uint64_t)launch.group * params->kv_heads || OpsAttentionShapeKnown(params) == 0u || (sinks != 0) != (params->has_sinks != 0u) ||
		params->page_slots != paged->page_slots || params->pages_per_sequence != paged->pages_per_sequence || params->pool_pages != paged->pool_pages ||
		host_positions == 0 || host_sequence_of_row == 0 )
		return OpsRefuse("attention","128-, 256- or 512-dimensional heads (or 192-wide keys with 128-wide values, or 576-wide latent keys with 512-wide values), whole query groups per key head, "
			"a sink tensor exactly when the parameters ask for sinks and the host row tables are required");
	for ( row = 0u; row < params->rows; row++ )
	{
		run = row != 0u && host_sequence_of_row[row] == host_sequence_of_row[row - 1u] ? run + 1u : 1u;
		if ( run > widest ) widest = run;
		if ( host_positions[row] + 1u > longest ) longest = host_positions[row] + 1u;
	}
	if ( (uint64_t)longest > (uint64_t)params->pages_per_sequence * params->page_slots )
		return OpsRefuse("attention","every row's position must lie inside its sequence's pages");
	decode = widest <= OPS_DECODE_ROWS_PER_SEQUENCE || params->row_exact != 0u || paged->tree != 0u ? 1u : 0u;
	if ( paged->tree != 0u && (decode == 0u || paged->fork_positions.range.buffer == 0 || paged->slot_offsets.range.buffer == 0) )
		return OpsRefuse("attention","a tree frame takes the decode kernel with its fork positions and slot offsets");
	launch.tree = paged->tree;
	launch.partition_keys = decode != 0u ? SPARK_ATTENTION_DECODE_PARTITION_KEYS :
		OpsAttentionFillsDevice(ops,params,host_sequence_of_row) != 0u ? (longest + SPARK_ATTENTION_BLOCK_KEYS - 1u) / SPARK_ATTENTION_BLOCK_KEYS * SPARK_ATTENTION_BLOCK_KEYS :
		SPARK_ATTENTION_PREFILL_PARTITION_KEYS;
	launch.window_partitions = decode != 0u && params->window != 0u ? 1u : 0u;
	launch.partitions = launch.window_partitions != 0u ? OpsAttentionWindowPartitions(longest,params->window) : (longest + launch.partition_keys - 1u) / launch.partition_keys;
	launch.row_offset = 0u;
	OPS_CHECK("attention",
		{"partial",partial,(uint64_t)params->rows * params->heads * launch.partitions * (OpsAttentionValueDimension(params) + 2u) * 4u},
		{"query",query,OpsRowsBytes(params->rows,params->query_stride,params->heads * params->head_dimension,2u)},
		{params->output_gate != 0u ? "gate" : 0,gate,OpsRowsBytes(params->rows,params->gate_stride,params->gate_offset + (params->heads - 1u) * params->gate_head_stride + params->head_dimension,2u)},
		{"output",output,OpsRowsBytes(params->rows,params->output_stride,params->heads * OpsAttentionValueDimension(params),2u)},
		{sinks != 0 ? "sinks" : 0,sinks != 0 ? *sinks : partial,(uint64_t)params->heads * 4u});
	const SparkDeviceBinding bindings[9] = { OpsBind(query,OPS_R),OpsBind(paged->pool,OPS_R),OpsBind(paged->page_table,OPS_R),
		OpsBind(paged->sequence_of_row,OPS_R),OpsBind(paged->positions,OPS_R),OpsBind(partial,OPS_W),OpsBind(OpsErrorWord(ops),OPS_RW),
		OpsBind(paged->tree != 0u ? paged->fork_positions : paged->positions,OPS_R),OpsBind(paged->tree != 0u ? paged->slot_offsets : paged->positions,OPS_R) };
	if ( decode != 0u )
	{
		uint32_t grid_heads;
		const SparkOpsKernel k = OpsAttentionDecodeKernel(params,launch.group,0u,&grid_heads);
		status = OpsLaunch(ops,queue,k,launch.partitions,grid_heads,params->rows,256u,&launch,sizeof(launch),bindings,9u);
	}
	else
		status = OpsAttentionPrefill(ops,queue,bindings,&launch,host_sequence_of_row);
	if ( status != SPARK_STATUS_OK )
		return status;
	return OpsAttentionCombineLaunch(ops,queue,(SparkOpsKernel)(SPARK_OPS_ATTENTION_COMBINE + OpsAttentionWidth(params)),paged,0,partial,
		params->output_gate != 0u ? gate : query,output,sinks,&launch);
}
static SparkStatus OpsAttentionExtraRun(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsPaged *paged, const SparkOpsPaged *extra,
	SparkTensor query, const SparkTensor *sinks, const SparkTensor *selected, SparkTensor partial, SparkTensor output, const SparkAttentionParams *params,
	const uint32_t *host_positions, const uint32_t *host_extra_positions)
{
	const char *op = selected != 0 ? "attention_extra_gather" : "attention_extra";
	SparkAttentionParams launch = *params;
	SparkStatus status;
	uint32_t row, longest = 0u, extra_longest = 0u, primary;
	if ( launch.group == 0u && params->kv_heads != 0u && params->heads % params->kv_heads == 0u )
		launch.group = params->heads / params->kv_heads;
	if ( params->rows == 0u || params->heads == 0u || params->head_dimension != SPARK_OPS_ATTENTION_WIDE_HEAD_DIM ||
		OpsAttentionValueDimension(params) != SPARK_OPS_ATTENTION_WIDE_HEAD_DIM || params->output_gate != 0u || launch.group == 0u ||
		(uint64_t)params->first_head + params->heads > (uint64_t)launch.group * params->kv_heads || (sinks != 0) != (params->has_sinks != 0u) ||
		params->kv_heads != paged->kv_heads || extra->kv_heads != paged->kv_heads || params->page_slots != paged->page_slots ||
		extra->page_slots != paged->page_slots || params->pages_per_sequence != paged->pages_per_sequence || extra->pages_per_sequence != paged->pages_per_sequence ||
		params->pool_pages != paged->pool_pages || extra->pool_pages != paged->pool_pages || host_positions == 0 ||
		(selected == 0 && host_extra_positions == 0) ||
		(selected != 0 && (paged->tree != 0u || extra->tree != 0u || params->gather_keys == 0u || params->gather_keys > SPARK_INDEXER_KERNEL_MAX_TOPK)) )
		return OpsRefuse(op,selected != 0 ?
			"512-dimensional heads without an output gate, whole query groups, one page geometry for both key ranges, no tree frame, a sink tensor exactly when the parameters ask for sinks, the host window positions and between 1 and 2048 gathered keys" :
			"512-dimensional heads without an output gate, whole query groups, one page geometry for both key ranges, a sink tensor exactly when the parameters ask for sinks and the host row tables of both ranges");
	for ( row = 0u; row < params->rows; row++ )
	{
		if ( host_positions[row] + 1u > longest ) longest = host_positions[row] + 1u;
		if ( selected == 0 && host_extra_positions[row] != SPARK_KV_SKIP && host_extra_positions[row] + 1u > extra_longest )
			extra_longest = host_extra_positions[row] + 1u;
	}
	if ( (uint64_t)longest > (uint64_t)params->pages_per_sequence * params->page_slots ||
		(selected == 0 && (uint64_t)extra_longest > (uint64_t)params->pages_per_sequence * params->page_slots) )
		return OpsRefuse(op,selected != 0 ? "every row's window keys must lie inside its sequence's pages" : "every row's keys must lie inside its sequence's pages");
	if ( selected == 0 && (paged->tree != 0u || extra->tree != 0u) )
		return OpsRefuse(op,"tree frames take the single-range attention path");
	launch.partition_keys = SPARK_ATTENTION_DECODE_PARTITION_KEYS;
	launch.window_partitions = params->window != 0u ? 1u : 0u;
	primary = OpsAttentionWindowPartitions(longest,params->window);
	launch.extra_partitions = ((selected != 0 ? params->gather_keys : extra_longest) + launch.partition_keys - 1u) / launch.partition_keys;
	launch.partitions = primary + launch.extra_partitions;
	launch.partition_base = 0u; launch.row_offset = 0u;
	if ( selected != 0 ) { launch.tree = 0u; launch.gather_ratio = 1u; }
	OPS_CHECK(op,
		{"partial",partial,(uint64_t)params->rows * params->heads * launch.partitions * (SPARK_OPS_ATTENTION_WIDE_HEAD_DIM + 2u) * 4u},
		{"query",query,OpsRowsBytes(params->rows,params->query_stride,params->heads * params->head_dimension,2u)},
		{"output",output,OpsRowsBytes(params->rows,params->output_stride,params->heads * params->head_dimension,2u)},
		{sinks != 0 ? "sinks" : 0,sinks != 0 ? *sinks : partial,(uint64_t)params->heads * 4u},
		{selected != 0 ? "selected" : 0,selected != 0 ? *selected : partial,(uint64_t)params->rows * params->gather_keys * 4u});
	SparkDeviceBinding bindings[9] = { OpsBind(query,OPS_R),OpsBind(paged->pool,OPS_R),OpsBind(paged->page_table,OPS_R),
		OpsBind(paged->sequence_of_row,OPS_R),OpsBind(paged->positions,OPS_R),OpsBind(partial,OPS_W),OpsBind(OpsErrorWord(ops),OPS_RW),
		OpsBind(paged->positions,OPS_R),OpsBind(paged->positions,OPS_R) };
	status = OpsLaunch(ops,queue,SPARK_OPS_ATTENTION_DECODE_EXTRA,primary,params->heads,params->rows,256u,&launch,sizeof(launch),bindings,9u);
	if ( status == SPARK_STATUS_OK && (selected != 0 || launch.extra_partitions != 0u) )
	{
		SparkAttentionParams second = launch;
		second.partition_base = primary; second.window = 0u;
		bindings[1] = OpsBind(extra->pool,OPS_R);
		bindings[4] = OpsBind(extra->positions,OPS_R);
		if ( selected != 0 ) bindings[7] = OpsBind(*selected,OPS_R);
		status = OpsLaunch(ops,queue,selected != 0 ? SPARK_OPS_ATTENTION_DECODE_EXTRA_GATHER : SPARK_OPS_ATTENTION_DECODE_EXTRA,
			launch.extra_partitions,params->heads,params->rows,256u,&second,sizeof(second),bindings,9u);
	}
	if ( status != SPARK_STATUS_OK )
		return status;
	return OpsAttentionCombineLaunch(ops,queue,SPARK_OPS_ATTENTION_COMBINE_EXTRA,paged,extra,partial,query,output,sinks,&launch);
}
SparkStatus SparkOpsAttentionExtra(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsPaged *paged, const SparkOpsPaged *extra, SparkTensor query,
	const SparkTensor *sinks, SparkTensor partial, SparkTensor output, const SparkAttentionParams *params, const uint32_t *host_positions,
	const uint32_t *host_extra_positions)
{ return OpsAttentionExtraRun(ops,queue,paged,extra,query,sinks,0,partial,output,params,host_positions,host_extra_positions); }
uint64_t SparkOpsAttentionExtraGatherScratchBytes(uint32_t rows, uint32_t heads, uint32_t positions, uint32_t window, uint32_t gather_keys)
{
	const uint64_t partitions = OpsAttentionWindowPartitions(positions,window) + (gather_keys + SPARK_ATTENTION_DECODE_PARTITION_KEYS - 1u) / SPARK_ATTENTION_DECODE_PARTITION_KEYS;
	return (uint64_t)rows * heads * partitions * (SPARK_OPS_ATTENTION_WIDE_HEAD_DIM + 2u) * 4u;
}
SparkStatus SparkOpsAttentionExtraGather(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsPaged *paged, const SparkOpsPaged *extra,
	SparkTensor query, const SparkTensor *sinks, SparkTensor selected, SparkTensor partial, SparkTensor output, const SparkAttentionParams *params,
	const uint32_t *host_positions)
{ return OpsAttentionExtraRun(ops,queue,paged,extra,query,sinks,&selected,partial,output,params,host_positions,0); }
static uint32_t OpsIndexerPagesKnown(const SparkIndexerParams *params, uint32_t width)
{
	return params->page_slots != 0u && params->pages_per_sequence != 0u && params->pool_pages != 0u && params->slot_pitch >= width &&
		(uint64_t)params->page_pitch >= (uint64_t)(params->page_slots - 1u) * params->slot_pitch + width ? 1u : 0u;
}
static uint64_t OpsIndexerWeightBytes(const SparkIndexerParams *params)
{
	const uint32_t element = params->weight_f32 != 0u ? 4u : 2u;
	return params->weight_stride == 0u ? (uint64_t)params->heads * element : OpsRowsBytes(params->rows,params->weight_stride,params->heads,element);
}
static uint64_t OpsIndexerPoolBytes(const SparkIndexerParams *params)
{ return (uint64_t)params->pool_pages * params->page_pitch * 2u; }
SparkStatus SparkOpsIndexerStoreKeys(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor keys, const SparkTensor *gates, const SparkTensor *norm_weight,
	const SparkTensor *norm_bias, SparkTensor sequence_of_row, SparkTensor rope_positions, SparkTensor store_positions, SparkTensor page_table,
	SparkTensor pool, const SparkIndexerParams *params)
{
	if ( params->rows == 0u || params->head_dimension == 0u || params->head_dimension > SPARK_INDEXER_KERNEL_MAX_DIM ||
		(gates != 0) != (params->has_gate != 0u) || (gates != 0 && params->gate_stride < params->head_dimension) ||
		params->key_norm > SPARK_INDEXER_NORM_KERNEL_LAYER || (norm_weight != 0) != (params->has_weight != 0u) ||
		(norm_bias != 0) != (params->has_bias != 0u) || (params->has_bias != 0u && params->key_norm != SPARK_INDEXER_NORM_KERNEL_LAYER) ||
		(params->has_weight != 0u && params->key_norm == SPARK_INDEXER_NORM_KERNEL_NONE) || params->rope_dimension > params->head_dimension ||
		params->rope_dimension % 2u != 0u || params->rope_dimension > 2u * SPARK_KERNEL_ROPE_PAIRS || params->key_stride < params->head_dimension ||
		OpsIndexerPagesKnown(params,params->head_dimension * (gates != 0 ? 2u : 1u)) == 0u )
		return OpsRefuse("indexer_store_keys","index keys up to 256 wide, a known key norm whose weight and bias tensors match the flags, an even rope part "
			"inside the key and a configured page geometry");
	OPS_CHECK("indexer_store_keys",
		{"keys",keys,OpsRowsBytes(params->rows,params->key_stride,params->head_dimension,2u)},
		{gates != 0 ? "gates" : 0,gates != 0 ? *gates : keys,OpsRowsBytes(params->rows,params->gate_stride,params->head_dimension,2u)},
		{norm_weight != 0 ? "norm_weight" : 0,norm_weight != 0 ? *norm_weight : keys,(uint64_t)params->head_dimension * 4u},
		{norm_bias != 0 ? "norm_bias" : 0,norm_bias != 0 ? *norm_bias : keys,(uint64_t)params->head_dimension * 4u},
		{"sequence_of_row",sequence_of_row,(uint64_t)params->rows * 4u},
		{"rope_positions",rope_positions,(uint64_t)params->rows * 4u},
		{"store_positions",store_positions,(uint64_t)params->rows * 4u},
		{"page_table",page_table,(uint64_t)params->pages_per_sequence * 4u},
		{"pool",pool,OpsIndexerPoolBytes(params)});
	const SparkDeviceBinding bindings[10] = { OpsBind(keys,OPS_R),OpsBind(norm_weight != 0 ? *norm_weight : keys,OPS_R),
		OpsBind(norm_bias != 0 ? *norm_bias : keys,OPS_R),OpsBind(sequence_of_row,OPS_R),OpsBind(rope_positions,OPS_R),
		OpsBind(store_positions,OPS_R),OpsBind(page_table,OPS_R),OpsBind(pool,OPS_RW),OpsBind(OpsErrorWord(ops),OPS_RW),
		OpsBind(gates != 0 ? *gates : keys,OPS_R) };
	return OpsLaunch(ops,queue,SPARK_OPS_INDEXER_STORE_KEYS,params->rows,1u,1u,OpsThreads(params->head_dimension,256u),params,sizeof(*params),bindings,10u);
}
SparkStatus SparkOpsIndexerScore(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor query, SparkTensor head_weight, SparkTensor pool,
	SparkTensor page_table, SparkTensor sequence_of_row, SparkTensor row_positions, SparkTensor scores, const SparkIndexerParams *params)
{
	if ( params->rows == 0u || params->heads == 0u || params->heads > SPARK_INDEXER_KERNEL_MAX_HEADS ||
		(params->heads_in_order == 0u && params->weight_scale == 0.0f && params->heads % 16u != 0u) ||
		params->head_dimension == 0u || params->head_dimension > SPARK_INDEXER_KERNEL_MAX_DIM ||
		(uint64_t)params->heads * params->head_dimension > SPARK_INDEXER_KERNEL_MAX_QUERY || params->score_stride == 0u ||
		params->query_stride < params->heads * params->head_dimension || (params->weight_stride != 0u && params->weight_stride < params->heads) ||
		OpsIndexerPagesKnown(params,params->head_dimension) == 0u )
		return OpsRefuse("indexer_score","up to 128 heads, in whole 16-head groups unless the heads sum in order or take a weight scale, keys up to 256 wide with at most 8192 query values per row, "
			"a score stride and a configured page geometry");
	OPS_CHECK("indexer_score",
		{"query",query,OpsRowsBytes(params->rows,params->query_stride,params->heads * params->head_dimension,2u)},
		{"head_weight",head_weight,OpsIndexerWeightBytes(params)},{"pool",pool,OpsIndexerPoolBytes(params)},
		{"page_table",page_table,(uint64_t)params->pages_per_sequence * 4u},
		{"sequence_of_row",sequence_of_row,(uint64_t)params->rows * 4u},
		{"row_positions",row_positions,(uint64_t)params->rows * 4u},
		{"scores",scores,(uint64_t)params->rows * params->score_stride * 4u});
	const SparkDeviceBinding bindings[8] = { OpsBind(query,OPS_R),OpsBind(head_weight,OPS_R),OpsBind(pool,OPS_R),OpsBind(page_table,OPS_R),
		OpsBind(sequence_of_row,OPS_R),OpsBind(row_positions,OPS_R),OpsBind(scores,OPS_W),OpsBind(OpsErrorWord(ops),OPS_RW) };
	return OpsLaunch(ops,queue,SPARK_OPS_INDEXER_SCORE,(params->score_stride + SPARK_INDEXER_SCORE_BLOCK_POSITIONS - 1u) / SPARK_INDEXER_SCORE_BLOCK_POSITIONS,
		params->rows,1u,SPARK_INDEXER_SCORE_THREADS,params,sizeof(*params),bindings,8u);
}
SparkStatus SparkOpsIndexerScorePooled(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor query, SparkTensor head_weight, SparkTensor ape,
	SparkTensor pool, SparkTensor page_table, SparkTensor sequence_of_row, SparkTensor row_positions, SparkTensor scores, const SparkIndexerParams *params)
{
	if ( params->rows == 0u || params->heads == 0u || params->heads > SPARK_INDEXER_KERNEL_MAX_HEADS || params->head_dimension == 0u ||
		params->head_dimension > SPARK_INDEXER_KERNEL_MAX_DIM || params->key_ratio < 2u || params->key_ratio > SPARK_INDEXER_KERNEL_MAX_RATIO ||
		params->score_stride == 0u || params->weight_scale == 0.0f || params->query_stride < params->heads * params->head_dimension ||
		(params->weight_stride != 0u && params->weight_stride < params->heads) || OpsIndexerPagesKnown(params,2u * params->head_dimension) == 0u )
		return OpsRefuse("indexer_score_pooled","heads up to 128, keys up to 256 wide stored with their gates, 2 to 16 positions per pool, a head-weight scale, "
			"a score stride and a configured page geometry");
	OPS_CHECK("indexer_score_pooled",
		{"query",query,OpsRowsBytes(params->rows,params->query_stride,params->heads * params->head_dimension,2u)},
		{"head_weight",head_weight,OpsIndexerWeightBytes(params)},{"ape",ape,(uint64_t)params->key_ratio * params->head_dimension * 4u},
		{"pool",pool,OpsIndexerPoolBytes(params)},{"page_table",page_table,(uint64_t)params->pages_per_sequence * 4u},
		{"sequence_of_row",sequence_of_row,(uint64_t)params->rows * 4u},
		{"row_positions",row_positions,(uint64_t)params->rows * 4u},
		{"scores",scores,(uint64_t)params->rows * params->score_stride * 4u});
	const SparkDeviceBinding bindings[9] = { OpsBind(query,OPS_R),OpsBind(head_weight,OPS_R),OpsBind(pool,OPS_R),OpsBind(page_table,OPS_R),
		OpsBind(sequence_of_row,OPS_R),OpsBind(row_positions,OPS_R),OpsBind(scores,OPS_W),OpsBind(OpsErrorWord(ops),OPS_RW),OpsBind(ape,OPS_R) };
	return OpsLaunch(ops,queue,SPARK_OPS_INDEXER_SCORE_POOLED,params->score_stride,params->rows,1u,OpsThreads(params->head_dimension,256u),params,sizeof(*params),bindings,9u);
}
SparkStatus SparkOpsIndexerExpandPools(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor selected_pools, SparkTensor row_positions,
	SparkTensor selected, const SparkIndexerParams *params)
{
	if ( params->rows == 0u || params->topk == 0u || params->key_ratio == 0u || params->expand_width == 0u ||
		(uint64_t)params->topk * params->key_ratio > params->expand_width || params->expand_width > SPARK_INDEXER_KERNEL_MAX_TOPK + SPARK_INDEXER_KERNEL_MAX_RATIO )
		return OpsRefuse("indexer_expand_pools","rows, selected pools and an expanded width that holds every selected pool's positions");
	OPS_CHECK("indexer_expand_pools",{"selected_pools",selected_pools,(uint64_t)params->rows * params->topk * 4u},
		{"row_positions",row_positions,(uint64_t)params->rows * 4u},{"selected",selected,(uint64_t)params->rows * params->expand_width * 4u});
	const SparkDeviceBinding bindings[3] = { OpsBind(selected_pools,OPS_R),OpsBind(row_positions,OPS_R),OpsBind(selected,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_INDEXER_EXPAND_POOLS,params->rows,1u,1u,256u,params,sizeof(*params),bindings,3u);
}
SparkStatus SparkOpsIndexerPoolKeys(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor window, const SparkOpsSequences *sequences, SparkTensor keys,
	SparkTensor pooled, const SparkIndexerParams *params)
{
	SparkIndexerParams launch = *params;
	if ( sequences == 0 || sequences->sequences == 0u || sequences->tree != 0u || params->rows == 0u || params->head_dimension == 0u ||
		params->key_ratio < 2u || params->key_ratio > SPARK_INDEXER_KERNEL_MAX_RATIO || params->key_stride < params->head_dimension )
		return OpsRefuse("indexer_pool_keys","sequences without a tree frame, rows, a key width and 2 to 16 keys per pool");
	launch.sequences = sequences->sequences; launch.commit = sequences->commit;
	OPS_CHECK("indexer_pool_keys",
		{"window",window,(uint64_t)(params->key_ratio - 1u) * params->head_dimension * 2u},
		{"state_index",sequences->state_index,(uint64_t)sequences->sequences * 4u},
		{"row_begin",sequences->row_begin,((uint64_t)sequences->sequences + 1u) * 4u},
		{"keys",keys,OpsRowsBytes(params->rows,params->key_stride,params->head_dimension,2u)},
		{"pooled",pooled,(uint64_t)params->rows * params->head_dimension * 2u});
	const SparkDeviceBinding bindings[5] = { OpsBind(window,OPS_RW),OpsBind(sequences->state_index,OPS_R),OpsBind(sequences->row_begin,OPS_R),OpsBind(keys,OPS_R),OpsBind(pooled,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_INDEXER_POOL_KEYS,(params->head_dimension + 255u) / 256u,sequences->sequences,1u,OpsThreads(params->head_dimension,256u),&launch,sizeof(launch),bindings,5u);
}
SparkStatus SparkOpsIndexerTopk(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor scores, SparkTensor selected, const SparkIndexerParams *params)
{
	if ( params->rows == 0u || params->score_stride == 0u || params->topk == 0u || params->topk > SPARK_INDEXER_KERNEL_MAX_TOPK )
		return OpsRefuse("indexer_topk","rows, a score stride and between 1 and 2048 selected keys per row");
	OPS_CHECK("indexer_topk",{"scores",scores,(uint64_t)params->rows * params->score_stride * 4u},
		{"selected",selected,(uint64_t)params->rows * params->topk * 4u});
	const SparkDeviceBinding bindings[2] = { OpsBind(scores,OPS_R),OpsBind(selected,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_INDEXER_TOPK,params->rows,1u,1u,SPARK_INDEXER_TOPK_THREADS,params,sizeof(*params),bindings,2u);
}
SparkStatus SparkOpsIndexerBlockMax(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor scores, SparkTensor row_positions, SparkTensor blocks,
	const SparkIndexerParams *params)
{
	if ( params->rows == 0u || params->score_stride == 0u || params->key_ratio == 0u || params->candidate_block == 0u ||
		(uint64_t)params->block_stride * params->candidate_block < params->score_stride )
		return OpsRefuse("indexer_block_max","rows, a score stride, a key ratio and a block stride whose blocks cover every score");
	OPS_CHECK("indexer_block_max",{"scores",scores,(uint64_t)params->rows * params->score_stride * 4u},
		{"row_positions",row_positions,(uint64_t)params->rows * 4u},{"blocks",blocks,(uint64_t)params->rows * params->block_stride * 4u});
	const SparkDeviceBinding bindings[3] = { OpsBind(scores,OPS_R),OpsBind(row_positions,OPS_R),OpsBind(blocks,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_INDEXER_BLOCK_MAX,params->rows,1u,1u,256u,params,sizeof(*params),bindings,3u);
}
SparkStatus SparkOpsIndexerCandidateMask(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor scores, SparkTensor row_positions, SparkTensor candidates,
	const SparkIndexerParams *params)
{
	if ( params->rows == 0u || params->score_stride == 0u || params->key_ratio == 0u || params->candidate_block == 0u || params->topk == 0u )
		return OpsRefuse("indexer_candidate_mask","rows, a score stride, a key ratio, a block size and a candidate count");
	OPS_CHECK("indexer_candidate_mask",{"scores",scores,(uint64_t)params->rows * params->score_stride * 4u},
		{"row_positions",row_positions,(uint64_t)params->rows * 4u},{"candidates",candidates,(uint64_t)params->rows * params->topk * 4u});
	const SparkDeviceBinding bindings[3] = { OpsBind(scores,OPS_RW),OpsBind(row_positions,OPS_R),OpsBind(candidates,OPS_R) };
	return OpsLaunch(ops,queue,SPARK_OPS_INDEXER_CANDIDATE_MASK,params->rows,1u,1u,256u,params,sizeof(*params),bindings,3u);
}
uint64_t SparkOpsAttentionGatherScratchBytes(uint32_t rows, uint32_t heads, uint32_t value_dimension, uint32_t gather_keys)
{
	const uint64_t partitions = (gather_keys + SPARK_ATTENTION_DECODE_PARTITION_KEYS - 1u) / SPARK_ATTENTION_DECODE_PARTITION_KEYS;
	return (uint64_t)rows * heads * partitions * (value_dimension + 2u) * 4u;
}
SparkStatus SparkOpsAttentionGather(SparkDeviceOps *ops, SparkDeviceQueue *queue, const SparkOpsPaged *paged, SparkTensor query, SparkTensor gate,
	const SparkTensor *sinks, SparkTensor selected, SparkTensor partial, SparkTensor output, const SparkAttentionParams *params)
{
	SparkAttentionParams launch = *params;
	SparkStatus status;
	if ( launch.group == 0u && params->kv_heads != 0u && params->heads % params->kv_heads == 0u )
		launch.group = params->heads / params->kv_heads;
	if ( params->rows == 0u || params->heads == 0u || params->kv_heads != paged->kv_heads || launch.group == 0u ||
		(uint64_t)params->first_head + params->heads > (uint64_t)launch.group * params->kv_heads || OpsAttentionShapeKnown(params) == 0u ||
		(sinks != 0) != (params->has_sinks != 0u) || params->page_slots != paged->page_slots || params->pages_per_sequence != paged->pages_per_sequence ||
		params->pool_pages != paged->pool_pages || paged->tree != 0u || params->gather_keys == 0u ||
		params->gather_keys > SPARK_INDEXER_KERNEL_MAX_TOPK + SPARK_INDEXER_KERNEL_MAX_RATIO )
		return OpsRefuse("attention_gather","the dense attention head shapes, whole query groups per key head, one page geometry, no tree frame, "
			"a sink tensor exactly when the parameters ask for sinks and between 1 and 2048 gathered keys per row");
	launch.tree = 0u; launch.row_offset = 0u; launch.partition_base = 0u; launch.extra_partitions = 0u; launch.window_partitions = 0u;
	launch.partition_keys = SPARK_ATTENTION_DECODE_PARTITION_KEYS;
	launch.partitions = (params->gather_keys + launch.partition_keys - 1u) / launch.partition_keys;
	OPS_CHECK("attention_gather",
		{"partial",partial,SparkOpsAttentionGatherScratchBytes(params->rows,params->heads,OpsAttentionValueDimension(params),params->gather_keys)},
		{"query",query,OpsRowsBytes(params->rows,params->query_stride,params->heads * params->head_dimension,2u)},
		{params->output_gate != 0u ? "gate" : 0,gate,OpsRowsBytes(params->rows,params->gate_stride,params->gate_offset + (params->heads - 1u) * params->gate_head_stride + OpsAttentionValueDimension(params),2u)},
		{"output",output,OpsRowsBytes(params->rows,params->output_stride,params->heads * OpsAttentionValueDimension(params),2u)},
		{sinks != 0 ? "sinks" : 0,sinks != 0 ? *sinks : partial,(uint64_t)params->heads * 4u},
		{"selected",selected,(uint64_t)params->rows * params->gather_keys * 4u},
		{"positions",paged->positions,(uint64_t)params->rows * 4u});
	const SparkDeviceBinding bindings[9] = { OpsBind(query,OPS_R),OpsBind(paged->pool,OPS_R),OpsBind(paged->page_table,OPS_R),
		OpsBind(paged->sequence_of_row,OPS_R),OpsBind(paged->positions,OPS_R),OpsBind(partial,OPS_W),OpsBind(OpsErrorWord(ops),OPS_RW),
		OpsBind(selected,OPS_R),OpsBind(paged->positions,OPS_R) };
	uint32_t grid_heads;
	status = OpsLaunch(ops,queue,OpsAttentionDecodeKernel(params,launch.group,1u,&grid_heads),launch.partitions,grid_heads,params->rows,SPARK_ATTENTION_SIMDS * 32u,&launch,sizeof(launch),bindings,9u);
	if ( status != SPARK_STATUS_OK )
		return status;
	return OpsAttentionCombineLaunch(ops,queue,(SparkOpsKernel)(SPARK_OPS_ATTENTION_COMBINE_GATHER + OpsAttentionWidth(params)),paged,0,partial,
		params->output_gate != 0u ? gate : query,output,sinks,&launch);
}
SparkStatus SparkOpsAddRows(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor hidden, SparkTensor addend, uint32_t rows,
	uint32_t dimension, uint32_t hidden_stride, uint32_t addend_stride)
{
	SparkSiluMulParams params;
	if ( rows == 0u || dimension == 0u || hidden_stride < dimension || addend_stride < dimension )
		return OpsRefuse("add_rows","rows and strides that hold the dimension are required");
	OPS_CHECK("add_rows",{"hidden",hidden,OpsRowsBytes(rows,hidden_stride,dimension,2u)},{"addend",addend,OpsRowsBytes(rows,addend_stride,dimension,2u)});
	params.rows = rows; params.dimension = dimension; params.input_stride = hidden_stride; params.output_stride = addend_stride;
	const SparkDeviceBinding bindings[2] = { OpsBind(hidden,OPS_RW),OpsBind(addend,OPS_R) };
	return OpsLaunch(ops,queue,SPARK_OPS_ADD_ROWS,((dimension + 7u) / 8u + 255u) / 256u,rows,1u,256u,&params,sizeof(params),bindings,2u);
}
SparkStatus SparkOpsGatedMul(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor input, SparkTensor output, const SparkSiluMulParams *params,
	uint32_t activation)
{
	if ( params->rows == 0u || params->dimension == 0u || params->input_stride < 2u * params->dimension ||
		(activation != SPARK_GATED_SILU && activation != SPARK_GATED_GELU_TANH && activation != SPARK_GATED_SILU_ROUNDED && activation != SPARK_GATED_SILU_CLAMP &&
		activation != SPARK_GATED_SILU_GATE_LIMIT && activation != SPARK_GATED_SITU && activation != SPARK_GATED_SILU_ROUNDED_CLAMP) ||
		((activation == SPARK_GATED_SILU_CLAMP || activation == SPARK_GATED_SILU_GATE_LIMIT || activation == SPARK_GATED_SITU ||
		activation == SPARK_GATED_SILU_ROUNDED_CLAMP) && !(params->limit > 0.0f)) )
		return OpsRefuse("gated_mul","rows, an input stride that holds the gate and up halves, a known activation and its positive limit are required");
	OPS_CHECK("gated_mul",{"input",input,OpsRowsBytes(params->rows,params->input_stride,2u * params->dimension,2u)},
		{"output",output,OpsRowsBytes(params->rows,params->output_stride,params->dimension,2u)});
	if ( activation == SPARK_GATED_SILU && params->input_stride == 2u * params->dimension && params->output_stride == params->dimension &&
		ops->skl2_kernels[SPARK_OPS_SKL2_SWIGLU] != 0 && OpsSkl2Direct(input) && OpsSkl2Direct(output) )
	{
		const uint64_t ai = OpsSkl2Addr(input), ao = OpsSkl2Addr(output);
		const uint8_t gf = 1u;
		const void *vals[4] = { &ai,&ao,&params->dimension,&gf };
		return OpsSkl2Launch(ops,queue,SPARK_OPS_SKL2_SWIGLU,params->rows,1u,1u,256u,vals,4u);
	}
	const SparkDeviceBinding bindings[2] = { OpsBind(input,OPS_R),OpsBind(output,OPS_W) };
	return OpsLaunch(ops,queue,activation == SPARK_GATED_GELU_TANH ? SPARK_OPS_GELU_TANH_MUL : activation == SPARK_GATED_SILU_ROUNDED ? SPARK_OPS_SILU_ROUNDED_MUL :
		activation == SPARK_GATED_SILU_CLAMP ? SPARK_OPS_SILU_CLAMP_MUL : activation == SPARK_GATED_SILU_GATE_LIMIT ? SPARK_OPS_SILU_GATE_LIMIT_MUL :
		activation == SPARK_GATED_SITU ? SPARK_OPS_SITU_MUL : activation == SPARK_GATED_SILU_ROUNDED_CLAMP ? SPARK_OPS_SILU_ROUNDED_CLAMP_MUL : SPARK_OPS_SILU_MUL,
		((params->dimension + 7u) / 8u + 255u) / 256u,params->rows,1u,256u,params,sizeof(*params),bindings,2u);
}
SparkStatus SparkOpsGatedMulRouted(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor input, SparkTensor weights, SparkTensor output,
	const SparkSiluMulParams *params, uint32_t activation)
{
	if ( params->rows == 0u || params->dimension == 0u || params->input_stride < 2u * params->dimension ||
		(activation != SPARK_GATED_SILU && activation != SPARK_GATED_GELU_TANH && activation != SPARK_GATED_SILU_CLAMP && activation != SPARK_GATED_SILU_GATE_LIMIT) ||
		((activation == SPARK_GATED_SILU_CLAMP || activation == SPARK_GATED_SILU_GATE_LIMIT) && !(params->limit > 0.0f)) )
		return OpsRefuse("gated_mul_routed","routes, an input stride that holds the gate and up halves and a known activation are required");
	OPS_CHECK("gated_mul_routed",{"input",input,OpsRowsBytes(params->rows,params->input_stride,2u * params->dimension,2u)},
		{"weights",weights,(uint64_t)params->rows * 4u},{"output",output,OpsRowsBytes(params->rows,params->output_stride,params->dimension,2u)});
	const SparkDeviceBinding bindings[3] = { OpsBind(input,OPS_R),OpsBind(weights,OPS_R),OpsBind(output,OPS_W) };
	return OpsLaunch(ops,queue,activation == SPARK_GATED_GELU_TANH ? SPARK_OPS_GELU_TANH_MUL_ROUTED : activation == SPARK_GATED_SILU_CLAMP ? SPARK_OPS_SILU_CLAMP_MUL_ROUTED :
		activation == SPARK_GATED_SILU_GATE_LIMIT ? SPARK_OPS_SILU_GATE_LIMIT_MUL_ROUTED : SPARK_OPS_SILU_MUL_ROUTED,
		((params->dimension + 7u) / 8u + 255u) / 256u,params->rows,1u,256u,params,sizeof(*params),bindings,3u);
}
SparkStatus SparkOpsRmsNormBranches(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor hidden, SparkTensor first, const SparkTensor *second,
	const SparkTensor *first_weight, const SparkTensor *second_weight, SparkTensor output_weight, const SparkTensor *scalar, const SparkBranchNormParams *params)
{
	const uint64_t weight_bytes = (uint64_t)params->dimension * 4u;
	if ( params->rows == 0u || params->dimension == 0u || params->dimension > SPARK_BRANCH_NORM_MAX_DIMENSION ||
		(params->branches != 1u && params->branches != 2u) || (params->branches == 2u && (second == 0 || first_weight == 0 || second_weight == 0)) ||
		(params->has_scalar != 0u) != (scalar != 0) )
		return OpsRefuse("rmsnorm_branches","one branch, or two with their weights, a dimension within the kernel and a scalar exactly when it is applied");
	OPS_CHECK("rmsnorm_branches",
		{"hidden",hidden,OpsRowsBytes(params->rows,params->hidden_stride,params->dimension,2u)},
		{"first",first,OpsRowsBytes(params->rows,params->branch_stride,params->dimension,2u)},
		{second != 0 ? "second" : 0,second != 0 ? *second : first,OpsRowsBytes(params->rows,params->branch_stride,params->dimension,2u)},
		{first_weight != 0 ? "first weight" : 0,first_weight != 0 ? *first_weight : output_weight,weight_bytes},
		{second_weight != 0 ? "second weight" : 0,second_weight != 0 ? *second_weight : output_weight,weight_bytes},
		{"output weight",output_weight,weight_bytes},
		{scalar != 0 ? "scalar" : 0,scalar != 0 ? *scalar : output_weight,params->has_scalar == 2u ? weight_bytes : 4u});
	const SparkDeviceBinding bindings[7] = { OpsBind(hidden,OPS_RW),OpsBind(first,OPS_R),OpsBind(second != 0 ? *second : first,OPS_R),
		OpsBind(first_weight != 0 ? *first_weight : output_weight,OPS_R),OpsBind(second_weight != 0 ? *second_weight : output_weight,OPS_R),
		OpsBind(output_weight,OPS_R),OpsBind(scalar != 0 ? *scalar : output_weight,OPS_R) };
	return OpsLaunch(ops,queue,SPARK_OPS_RMSNORM_BRANCHES,params->rows,1u,1u,OpsThreads(params->dimension,1024u),params,sizeof(*params),bindings,7u);
}
SparkStatus SparkOpsRmsNormScaled(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor input, SparkTensor scale, SparkTensor output,
	const SparkBranchNormParams *params)
{
	if ( params->rows == 0u || params->dimension == 0u )
		return OpsRefuse("rmsnorm_scaled","rows and a dimension are required");
	OPS_CHECK("rmsnorm_scaled",{"input",input,OpsRowsBytes(params->rows,params->branch_stride,params->dimension,2u)},
		{"scale",scale,(uint64_t)params->dimension * 4u},{"output",output,OpsRowsBytes(params->rows,params->hidden_stride,params->dimension,2u)});
	const SparkDeviceBinding bindings[3] = { OpsBind(input,OPS_R),OpsBind(scale,OPS_R),OpsBind(output,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_RMSNORM_SCALED,params->rows,1u,1u,OpsThreads(params->dimension,1024u),params,sizeof(*params),bindings,3u);
}
static SparkStatus OpsScale(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkOpsKernel kernel, SparkTensor values, uint64_t count, uint32_t element,
	float scale, float multiply, const char *operation)
{
	SparkScaleParams params;
	const SparkStatus status = count != 0u ? OpsNeed(operation,"values",values,count * element) : OpsRefuse(operation,"a count is required");
	if ( status != SPARK_STATUS_OK )
		return status;
	memset(&params,0,sizeof(params));
	params.count = count; params.scale = scale; params.multiply = multiply;
	const SparkDeviceBinding binding = OpsBind(values,OPS_RW);
	return OpsLaunch(ops,queue,kernel,(uint32_t)(((count + (element == 2u ? 7u : 3u)) / (element == 2u ? 8u : 4u) + 255u) / 256u),1u,1u,256u,&params,sizeof(params),&binding,1u);
}
SparkStatus SparkOpsScaleRows(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor values, uint64_t count, float scale)
{ return OpsScale(ops,queue,SPARK_OPS_SCALE_ROWS,values,count,2u,scale,0.0f,"scale_rows"); }
SparkStatus SparkOpsSoftcap(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor values, uint64_t count, float cap, float multiply)
{ return OpsScale(ops,queue,SPARK_OPS_SOFTCAP_ROWS,values,count,4u,cap,multiply,"softcap"); }
SparkStatus SparkOpsRouteTopk(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor logits, SparkTensor expert_scale, const SparkTensor *pinned,
	SparkTensor experts, SparkTensor weights, const SparkRouteParams *params)
{
	if ( params->rows == 0u || params->experts == 0u || params->experts > SPARK_ROUTE_MAX_EXPERTS || params->top_k == 0u ||
		params->top_k > SPARK_ROUTE_MAX_TOP_K || params->top_k > params->experts || params->logit_stride < params->experts )
		return OpsRefuse("route_topk","rows, at most 1,024 experts, a top-k of at most 16 within them and a logit stride that holds them");
	OPS_CHECK("route_topk",{"logits",logits,OpsRowsBytes(params->rows,params->logit_stride,params->experts,2u)},
		{"expert scale",expert_scale,(uint64_t)params->experts * 4u},
		{"experts",experts,(uint64_t)params->rows * params->top_k * 4u},
		{"weights",weights,(uint64_t)params->rows * params->top_k * 4u},
		{pinned != 0 ? "pinned experts" : 0,pinned != 0 ? *pinned : experts,(uint64_t)params->rows * params->top_k * 4u});
	SparkDeviceBinding bindings[6] = { OpsBind(logits,OPS_R),OpsBind(expert_scale,OPS_R),OpsBind(experts,OPS_W),OpsBind(weights,OPS_W) };
	if ( pinned != 0 ) bindings[4] = OpsBind(*pinned,OPS_R);
	bindings[pinned != 0 ? 5u : 4u] = OpsBind(OpsErrorWord(ops),OPS_RW);
	return OpsLaunch(ops,queue,pinned != 0 ? SPARK_OPS_ROUTE_PINNED : SPARK_OPS_ROUTE_TOPK,params->rows,1u,1u,OpsThreads(params->experts,256u),params,sizeof(*params),bindings,pinned != 0 ? 6u : 5u);
}
static SparkStatus OpsRouteCombine(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkOpsKernel kernel, const char *operation, SparkTensor expert_out,
	const SparkTensor *weights, const SparkTensor *shared, SparkTensor output, uint32_t elem_bytes, const SparkRouteParams *params)
{
	SparkDeviceBinding bindings[4];
	uint32_t n = 0u;
	if ( params->rows == 0u || params->top_k == 0u || params->top_k > SPARK_ROUTE_MAX_TOP_K || params->width == 0u )
		return OpsRefuse(operation,"rows, a top-k of at most 16 and a width are required");
	OPS_CHECK(operation,
		{"expert outputs",expert_out,(uint64_t)params->rows * params->top_k * params->width * elem_bytes},
		{weights != 0 ? "weights" : 0,weights != 0 ? *weights : output,(uint64_t)params->rows * params->top_k * 4u},
		{shared != 0 ? "shared" : 0,shared != 0 ? *shared : output,(uint64_t)params->rows * params->width * elem_bytes},
		{"output",output,(uint64_t)params->rows * params->width * elem_bytes});
	bindings[n++] = OpsBind(expert_out,OPS_R);
	if ( weights != 0 ) bindings[n++] = OpsBind(*weights,OPS_R);
	if ( shared != 0 ) bindings[n++] = OpsBind(*shared,OPS_R);
	bindings[n++] = OpsBind(output,OPS_W);
	return OpsLaunch(ops,queue,kernel,((params->width + 16u / elem_bytes - 1u) / (16u / elem_bytes) + 255u) / 256u,params->rows,1u,256u,params,sizeof(*params),bindings,n);
}
SparkStatus SparkOpsRouteCombineWeighted(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor expert_out, SparkTensor weights, SparkTensor output, const SparkRouteParams *params)
{ return OpsRouteCombine(ops,queue,SPARK_OPS_ROUTE_COMBINE_WEIGHTED,"route_combine_weighted",expert_out,&weights,0,output,2u,params); }
SparkStatus SparkOpsRouteCombineWeightedShared(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor expert_out, SparkTensor weights, SparkTensor shared, SparkTensor output, const SparkRouteParams *params)
{ return OpsRouteCombine(ops,queue,SPARK_OPS_ROUTE_COMBINE_WEIGHTED_SHARED,"route_combine_weighted_shared",expert_out,&weights,&shared,output,2u,params); }
SparkStatus SparkOpsRouteCombineWeightedSharedF32(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor expert_out, SparkTensor weights, SparkTensor shared, SparkTensor output, const SparkRouteParams *params)
{ return OpsRouteCombine(ops,queue,SPARK_OPS_ROUTE_COMBINE_WEIGHTED_SHARED_F32,"route_combine_weighted_shared_f32",expert_out,&weights,&shared,output,4u,params); }
SparkStatus SparkOpsRouteCombineShared(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor expert_out, SparkTensor shared, SparkTensor output, const SparkRouteParams *params)
{ return OpsRouteCombine(ops,queue,SPARK_OPS_ROUTE_COMBINE_SHARED,"route_combine_shared",expert_out,0,&shared,output,2u,params); }
SparkStatus SparkOpsRouteCombine(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor expert_out, SparkTensor output, const SparkRouteParams *params)
{ return OpsRouteCombine(ops,queue,SPARK_OPS_ROUTE_COMBINE,"route_combine",expert_out,0,0,output,2u,params); }
SparkStatus SparkOpsSigmoidGateRows(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor values, SparkTensor logits, const SparkRouteParams *params)
{
	if ( params->rows == 0u || params->width == 0u || params->logit_stride == 0u )
		return OpsRefuse("sigmoid_gate_rows","rows, a width and a logit stride are required");
	OPS_CHECK("sigmoid_gate_rows",{"values",values,(uint64_t)params->rows * params->width * 2u},{"logits",logits,OpsRowsBytes(params->rows,params->logit_stride,1u,2u)});
	const SparkDeviceBinding bindings[2] = { OpsBind(values,OPS_RW),OpsBind(logits,OPS_R) };
	return OpsLaunch(ops,queue,SPARK_OPS_SIGMOID_GATE_ROWS,((params->width + 7u) / 8u + 255u) / 256u,params->rows,1u,256u,params,sizeof(*params),bindings,2u);
}
static SparkStatus OpsRouteScored(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor logits, SparkTensor bias, const SparkTensor *pinned,
	SparkTensor experts, SparkTensor weights, const SparkRouteParams *params)
{
	SparkRouteParams launch = *params;
	if ( params->rows == 0u || params->experts == 0u || params->experts > SPARK_ROUTE_MAX_EXPERTS || params->top_k == 0u ||
		params->top_k > SPARK_ROUTE_MAX_TOP_K || params->top_k > params->experts || params->logit_stride < params->experts ||
		(params->groups > 1u && (params->groups > SPARK_ROUTE_MAX_GROUPS || params->experts % params->groups != 0u || params->experts / params->groups < 2u ||
		params->topk_groups == 0u || params->topk_groups > params->groups || params->top_k > params->topk_groups * (params->experts / params->groups))) )
		return OpsRefuse("route_sigmoid","rows, at most 1,024 experts, a top-k of at most 16 within them, a logit stride that holds them, and expert groups "
			"of at least two that tile the experts and leave the open groups enough candidates");
	if ( launch.scale == 0.0f ) launch.scale = 1.0f;
	OPS_CHECK("route_sigmoid",
		{"logits",logits,OpsRowsBytes(params->rows,params->logit_stride,params->experts,4u)},
		{"bias",bias,(uint64_t)params->experts * 4u},
		{"experts",experts,(uint64_t)params->rows * params->top_k * 4u},
		{"weights",weights,(uint64_t)params->rows * params->top_k * 4u},
		{pinned != 0 ? "pinned experts" : 0,pinned != 0 ? *pinned : experts,(uint64_t)params->rows * params->top_k * 4u});
	if ( params->score != SPARK_ROUTE_SCORE_SIGMOID && params->score != SPARK_ROUTE_SCORE_SQRT_SOFTPLUS )
		return OpsRefuse("route_sigmoid","the expert score is a sigmoid or the square root of a softplus");
	const SparkDeviceBinding bindings[5] = { OpsBind(logits,OPS_R),OpsBind(bias,OPS_R),OpsBind(experts,OPS_W),OpsBind(weights,OPS_W),
		OpsBind(pinned != 0 ? *pinned : experts,OPS_R) };
	const SparkOpsKernel kernel = pinned != 0 ?
		(params->score == SPARK_ROUTE_SCORE_SQRT_SOFTPLUS ? SPARK_OPS_ROUTE_SQRT_SOFTPLUS_PINNED : SPARK_OPS_ROUTE_SIGMOID_PINNED) :
		(params->score == SPARK_ROUTE_SCORE_SQRT_SOFTPLUS ? SPARK_OPS_ROUTE_SQRT_SOFTPLUS : SPARK_OPS_ROUTE_SIGMOID);
	return OpsLaunch(ops,queue,kernel,params->rows,1u,1u,256u,&launch,sizeof(launch),bindings,pinned != 0 ? 5u : 4u);
}
SparkStatus SparkOpsRouteSigmoid(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor logits, SparkTensor bias, SparkTensor experts, SparkTensor weights, const SparkRouteParams *params)
{ return OpsRouteScored(ops,queue,logits,bias,0,experts,weights,params); }
SparkStatus SparkOpsRouteSigmoidPinned(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor logits, SparkTensor bias, SparkTensor pinned, SparkTensor experts, SparkTensor weights, const SparkRouteParams *params)
{ return OpsRouteScored(ops,queue,logits,bias,&pinned,experts,weights,params); }
SparkStatus SparkOpsRmsNormBf16(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor input, SparkTensor weight, SparkTensor output, const SparkNormParams *params)
{
	if ( params->rows == 0u || params->dimension == 0u || params->has_addend != 0u )
		return OpsRefuse("rmsnorm_bf16","rows and a dimension, and no residual, are required");
	OPS_CHECK("rmsnorm_bf16",{"input",input,OpsRowsBytes(params->rows,params->input_stride,params->dimension,2u)},
		{"weight",weight,(uint64_t)params->dimension * 2u},{"output",output,OpsRowsBytes(params->rows,params->output_stride,params->dimension,2u)});
	if ( ops->skl2_kernels[SPARK_OPS_SKL2_RMS_BF16] != 0 && params->input_stride == params->output_stride &&
		OpsSkl2Direct(input) && OpsSkl2Direct(weight) && OpsSkl2Direct(output) )
	{
		const uint64_t a_in = OpsSkl2Addr(input), a_wt = OpsSkl2Addr(weight), a_out = OpsSkl2Addr(output);
		const void *vals[6] = { &a_in,&a_wt,&a_out,&params->dimension,&params->input_stride,&params->epsilon };
		return OpsSkl2Launch(ops,queue,SPARK_OPS_SKL2_RMS_BF16,params->rows,1u,1u,256u,vals,6u);
	}
	const SparkDeviceBinding bindings[3] = { OpsBind(input,OPS_R),OpsBind(weight,OPS_R),OpsBind(output,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_RMSNORM_BF16,params->rows,1u,1u,OpsThreads(params->dimension,1024u),params,sizeof(*params),bindings,3u);
}
static SparkStatus OpsAttnResShape(const char *operation, const SparkAttnResParams *params, SparkTensor bank, SparkTensor partial, SparkTensor scores)
{
	if ( params->rows == 0u || params->dimension == 0u || params->sources == 0u || params->sources > SPARK_ATTNRES_MAX_SOURCES || params->score_stride < params->sources )
		return OpsRefuse(operation,"rows, a width and one to sixteen sources with a score row that holds them are required");
	OPS_CHECK(operation,
		{params->sources > 1u ? "bank" : 0,bank,(uint64_t)(params->sources - 1u) * params->rows * params->dimension * 2u},
		{"partial",partial,(uint64_t)params->rows * params->dimension * 2u},
		{"scores",scores,(uint64_t)params->rows * params->score_stride * 4u});
	return SPARK_STATUS_OK;
}
SparkStatus SparkOpsAttnResScore(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor bank, SparkTensor partial, SparkTensor weight, SparkTensor scores, const SparkAttnResParams *params)
{
	const SparkStatus status = OpsAttnResShape("attnres_score",params,bank,partial,scores);
	if ( status != SPARK_STATUS_OK ) return status;
	OPS_CHECK("attnres_score",{"weight",weight,(uint64_t)params->dimension * 2u});
	const SparkDeviceBinding bindings[4] = { OpsBind(params->sources > 1u ? bank : partial,OPS_R),OpsBind(partial,OPS_R),OpsBind(weight,OPS_R),OpsBind(scores,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_ATTNRES_SCORE,params->rows,params->sources,1u,OpsThreads(params->dimension,1024u),params,sizeof(*params),bindings,4u);
}
SparkStatus SparkOpsAttnResMix(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor bank, SparkTensor partial, SparkTensor scores, SparkTensor output, const SparkAttnResParams *params)
{
	const SparkStatus status = OpsAttnResShape("attnres_mix",params,bank,partial,scores);
	if ( status != SPARK_STATUS_OK ) return status;
	OPS_CHECK("attnres_mix",{"output",output,(uint64_t)params->rows * params->dimension * 2u});
	const SparkDeviceBinding bindings[4] = { OpsBind(params->sources > 1u ? bank : partial,OPS_R),OpsBind(partial,OPS_R),OpsBind(scores,OPS_R),OpsBind(output,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_ATTNRES_MIX,((params->dimension + 7u) / 8u + 255u) / 256u,params->rows,1u,256u,params,sizeof(*params),bindings,4u);
}
static SparkStatus OpsHyperShape(const char *operation, const SparkHyperParams *params)
{
	return params->rows == 0u || params->streams == 0u || params->streams > SPARK_HYPER_MAX_STREAMS || params->width == 0u ?
		OpsRefuse(operation,"rows, one to eight streams and a width are required") : SPARK_STATUS_OK;
}
static uint64_t OpsHyperBytes(const SparkHyperParams *params, uint32_t streams, uint32_t element)
{ return (uint64_t)params->rows * streams * params->width * element; }
SparkStatus SparkOpsHyperExpand(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor hidden, SparkTensor streams, const SparkHyperParams *params)
{
	const SparkStatus st = OpsHyperShape("hyper_expand",params);
	if ( st != SPARK_STATUS_OK ) return st;
	OPS_CHECK("hyper_expand",{"hidden",hidden,OpsHyperBytes(params,1u,2u)},{"streams",streams,OpsHyperBytes(params,params->streams,2u)});
	const SparkDeviceBinding bindings[2] = { OpsBind(hidden,OPS_R),OpsBind(streams,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_HYPER_EXPAND,((params->streams * params->width + 7u) / 8u + 255u) / 256u,params->rows,1u,256u,params,sizeof(*params),bindings,2u);
}
SparkStatus SparkOpsGroupRmsNorm(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor input, SparkTensor weight, SparkTensor output, const SparkHyperParams *params)
{
	const SparkStatus st = OpsHyperShape("group_rmsnorm",params);
	if ( st != SPARK_STATUS_OK ) return st;
	OPS_CHECK("group_rmsnorm",{"input",input,OpsHyperBytes(params,params->streams,2u)},{"weight",weight,(uint64_t)params->streams * params->width * 4u},
		{"output",output,OpsHyperBytes(params,params->streams,2u)});
	const SparkDeviceBinding bindings[3] = { OpsBind(input,OPS_R),OpsBind(weight,OPS_R),OpsBind(output,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_GROUP_RMSNORM,params->streams,params->rows,1u,OpsThreads(params->width,1024u),params,sizeof(*params),bindings,3u);
}
SparkStatus SparkOpsHyperGate(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor values, const SparkHyperParams *params)
{
	const SparkStatus st = OpsHyperShape("hyper_gate",params);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( params->divisor == 0.0f ) return OpsRefuse("hyper_gate","a nonzero divisor is required");
	OPS_CHECK("hyper_gate",{"values",values,OpsHyperBytes(params,1u,2u)});
	const SparkDeviceBinding binding = OpsBind(values,OPS_RW);
	return OpsLaunch(ops,queue,SPARK_OPS_HYPER_GATE,((params->width + 7u) / 8u + 255u) / 256u,params->rows,1u,256u,params,sizeof(*params),&binding,1u);
}
SparkStatus SparkOpsHyperMix(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor up, SparkTensor normed, SparkTensor mixed, const SparkHyperParams *params)
{
	const SparkStatus st = OpsHyperShape("hyper_mix",params);
	if ( st != SPARK_STATUS_OK ) return st;
	OPS_CHECK("hyper_mix",{"up",up,OpsHyperBytes(params,params->streams,2u)},{"normed",normed,OpsHyperBytes(params,params->streams,2u)},{"mixed",mixed,OpsHyperBytes(params,1u,2u)});
	const SparkDeviceBinding bindings[3] = { OpsBind(up,OPS_R),OpsBind(normed,OPS_R),OpsBind(mixed,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_HYPER_MIX,((params->width + 7u) / 8u + 255u) / 256u,params->rows,1u,256u,params,sizeof(*params),bindings,3u);
}
SparkStatus SparkOpsHcMix(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor streams, SparkTensor fn, SparkTensor base, SparkTensor scale,
	SparkTensor post, SparkTensor mixed, const SparkHcParams *params)
{
	const uint64_t flat = (uint64_t)params->streams * params->width;
	if ( params->rows == 0u || params->width == 0u || params->streams == 0u || params->streams > SPARK_HC_MAX_STREAMS ||
		(params->mixes != 2u * params->streams && params->mixes != params->streams) || (params->mixes != 8u && params->mixes != 4u) )
		return OpsRefuse("hc_mix","rows, a width and up to four streams with one mix per stream, or two (pre and post), eight or four in all");
	OPS_CHECK("hc_mix",
		{"streams",streams,(uint64_t)params->rows * flat * 2u},{"fn",fn,(uint64_t)params->mixes * flat * 4u},
		{"base",base,(uint64_t)params->mixes * 4u},{"scale",scale,(params->mixes > params->streams ? 2u : 1u) * 4u},
		{params->mixes > params->streams ? "post" : 0,post,(uint64_t)params->rows * params->streams * 4u},
		{"mixed",mixed,(uint64_t)params->rows * params->width * 2u});
	const SparkDeviceBinding bindings[6] = { OpsBind(streams,OPS_R),OpsBind(fn,OPS_R),OpsBind(base,OPS_R),OpsBind(scale,OPS_R),
		OpsBind(params->mixes > params->streams ? post : base,params->mixes > params->streams ? OPS_W : OPS_R),OpsBind(mixed,OPS_W) };
	return OpsLaunch(ops,queue,params->mixes == 8u ? SPARK_OPS_HC_MIX8 : SPARK_OPS_HC_MIX4,params->rows,1u,1u,256u,params,sizeof(*params),bindings,6u);
}
SparkStatus SparkOpsHcPost(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor streams, SparkTensor post, SparkTensor output, const SparkHcParams *params)
{
	const uint64_t flat = (uint64_t)params->streams * params->width;
	if ( params->rows == 0u || params->width == 0u || params->streams == 0u || params->streams > SPARK_HC_MAX_STREAMS )
		return OpsRefuse("hc_post","rows, a width and up to four streams");
	OPS_CHECK("hc_post",{"streams",streams,(uint64_t)params->rows * flat * 2u},
		{"post",post,(uint64_t)params->rows * params->streams * 4u},{"output",output,(uint64_t)params->rows * params->width * 2u});
	const SparkDeviceBinding bindings[3] = { OpsBind(streams,OPS_RW),OpsBind(post,OPS_R),OpsBind(output,OPS_R) };
	return OpsLaunch(ops,queue,SPARK_OPS_HC_POST,(uint32_t)(((flat + 7u) / 8u + 255u) / 256u),params->rows,1u,256u,params,sizeof(*params),bindings,3u);
}
static SparkStatus OpsHcSite(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkOpsKernel kernel, SparkTensor streams, SparkTensor fn, SparkTensor base,
	SparkTensor scale, const SparkTensor *pre, SparkTensor post, SparkTensor comb, SparkTensor mixed, const SparkHcParams *params)
{
	const uint64_t flat = (uint64_t)SPARK_HC_MAX_STREAMS * params->width;
	if ( params->rows == 0u || params->width == 0u || params->streams != SPARK_HC_MAX_STREAMS || params->mixes != SPARK_HC_COMB_MIXES )
		return OpsRefuse("hc_site","rows, a width and four streams with 24 mixes (pre, post and the 4 x 4 comb)");
	OPS_CHECK("hc_site",
		{"streams",streams,(uint64_t)params->rows * flat * 2u},{"fn",fn,(uint64_t)SPARK_HC_COMB_MIXES * flat * 4u},
		{"base",base,SPARK_HC_COMB_MIXES * 4u},{"scale",scale,3u * 4u},
		{"post",post,(uint64_t)params->rows * SPARK_HC_MAX_STREAMS * 4u},
		{"comb",comb,(uint64_t)params->rows * SPARK_HC_MAX_STREAMS * SPARK_HC_MAX_STREAMS * 4u},
		{"mixed",mixed,(uint64_t)params->rows * params->width * 2u},
		{pre != 0 ? "pre" : 0,pre != 0 ? *pre : post,(uint64_t)params->rows * SPARK_HC_MAX_STREAMS * 4u});
	const SparkDeviceBinding bindings[8] = { OpsBind(streams,OPS_R),OpsBind(fn,OPS_R),OpsBind(base,OPS_R),OpsBind(scale,OPS_R),
		OpsBind(post,OPS_W),OpsBind(comb,OPS_W),OpsBind(mixed,OPS_W),OpsBind(pre != 0 ? *pre : post,OPS_RW) };
	return OpsLaunch(ops,queue,kernel,params->rows,1u,1u,256u,params,sizeof(*params),bindings,pre != 0 ? 8u : 7u);
}
SparkStatus SparkOpsHcSite(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor streams, SparkTensor fn, SparkTensor base, SparkTensor scale,
	SparkTensor post, SparkTensor comb, SparkTensor mixed, const SparkHcParams *params)
{ return OpsHcSite(ops,queue,SPARK_OPS_HC_SITE,streams,fn,base,scale,0,post,comb,mixed,params); }
SparkStatus SparkOpsHcSiteLagged(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor streams, SparkTensor fn, SparkTensor base, SparkTensor scale,
	SparkTensor pre, SparkTensor post, SparkTensor comb, SparkTensor mixed, const SparkHcParams *params)
{ return OpsHcSite(ops,queue,SPARK_OPS_HC_SITE_LAGGED,streams,fn,base,scale,&pre,post,comb,mixed,params); }
SparkStatus SparkOpsHcSiteClamped(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor streams, SparkTensor fn, SparkTensor base, SparkTensor scale,
	SparkTensor post, SparkTensor comb, SparkTensor mixed, const SparkHcParams *params)
{
	if ( params->iterations == 0u || !(params->gate_clamp > 0.0f) || !(params->residual_clamp > 0.0f) || !(params->sum_floor > 0.0f) )
		return OpsRefuse("hc_site_clamped","Sinkhorn passes, positive gate and residual clamps and a positive sum floor");
	return OpsHcSite(ops,queue,SPARK_OPS_HC_SITE_CLAMPED,streams,fn,base,scale,0,post,comb,mixed,params);
}
static SparkStatus OpsHcPostComb(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkOpsKernel kernel, SparkTensor streams, SparkTensor post, SparkTensor comb,
	SparkTensor output, const SparkHcParams *params)
{
	if ( params->rows == 0u || params->width == 0u || params->streams != SPARK_HC_MAX_STREAMS )
		return OpsRefuse("hc_post_comb","rows, a width and four streams");
	OPS_CHECK("hc_post_comb",
		{"streams",streams,(uint64_t)params->rows * SPARK_HC_MAX_STREAMS * params->width * 2u},
		{"post",post,(uint64_t)params->rows * SPARK_HC_MAX_STREAMS * 4u},
		{"comb",comb,(uint64_t)params->rows * SPARK_HC_MAX_STREAMS * SPARK_HC_MAX_STREAMS * 4u},
		{"output",output,(uint64_t)params->rows * params->width * 2u});
	const SparkDeviceBinding bindings[4] = { OpsBind(streams,OPS_RW),OpsBind(post,OPS_R),OpsBind(comb,OPS_R),OpsBind(output,OPS_R) };
	return OpsLaunch(ops,queue,kernel,((params->width + 7u) / 8u + 255u) / 256u,params->rows,1u,256u,params,sizeof(*params),bindings,4u);
}
SparkStatus SparkOpsHcPostComb(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor streams, SparkTensor post, SparkTensor comb, SparkTensor output, const SparkHcParams *params)
{ return OpsHcPostComb(ops,queue,SPARK_OPS_HC_POST_COMB,streams,post,comb,output,params); }
SparkStatus SparkOpsHcPostCombF32(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor streams, SparkTensor post, SparkTensor comb, SparkTensor output, const SparkHcParams *params)
{ return OpsHcPostComb(ops,queue,SPARK_OPS_HC_POST_COMB_F32,streams,post,comb,output,params); }
static SparkStatus OpsHcReduce(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkOpsKernel kernel, const char *op,
	SparkTensor streams, const SparkTensor *pre, SparkTensor output, const SparkHcParams *params)
{
	if ( params->rows == 0u || params->width == 0u || params->streams == 0u || params->streams > SPARK_HC_MAX_STREAMS )
		return OpsRefuse(op,"rows, a width and up to four streams");
	OPS_CHECK(op,{"streams",streams,(uint64_t)params->rows * params->streams * params->width * 2u},
		{pre != 0 ? "pre" : 0,pre != 0 ? *pre : streams,(uint64_t)params->rows * params->streams * 4u},
		{"output",output,(uint64_t)params->rows * params->width * 2u});
	const SparkDeviceBinding bindings[3] = { OpsBind(streams,OPS_R),
		OpsBind(pre != 0 ? *pre : output,pre != 0 ? OPS_R : OPS_W),OpsBind(output,OPS_W) };
	return OpsLaunch(ops,queue,kernel,((params->width + 7u) / 8u + 255u) / 256u,params->rows,1u,256u,params,sizeof(*params),bindings,pre != 0 ? 3u : 2u);
}
SparkStatus SparkOpsHcCollapse(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor streams, SparkTensor pre, SparkTensor output, const SparkHcParams *params)
{ return OpsHcReduce(ops,queue,SPARK_OPS_HC_COLLAPSE,"hc_collapse",streams,&pre,output,params); }
SparkStatus SparkOpsStreamKeyGate(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor streams, SparkTensor kv, SparkTensor query_weight,
	SparkTensor key_weight, const SparkGateParams *params)
{
	const uint64_t width = params->width;
	if ( params->rows == 0u || params->width == 0u || params->streams == 0u || params->streams > SPARK_HYPER_MAX_STREAMS )
		return OpsRefuse("stream_key_gate","rows, a width and up to eight streams");
	OPS_CHECK("stream_key_gate",
		{"streams",streams,(uint64_t)params->rows * params->streams * width * 2u},
		{"kv",kv,(uint64_t)params->rows * (params->streams + 1u) * width * 2u},
		{"query weight",query_weight,(uint64_t)params->streams * width * 2u},
		{"key weight",key_weight,(uint64_t)params->streams * width * 2u});
	const SparkDeviceBinding bindings[4] = { OpsBind(streams,OPS_RW),OpsBind(kv,OPS_R),OpsBind(query_weight,OPS_R),OpsBind(key_weight,OPS_R) };
	return OpsLaunch(ops,queue,SPARK_OPS_STREAM_KEY_GATE,params->streams,params->rows,1u,OpsThreads(params->width,1024u),params,sizeof(*params),bindings,4u);
}
SparkStatus SparkOpsBlockQdq(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor input, SparkTensor output, const SparkQdqParams *params)
{
	const uint32_t block = SPARK_QDQ_BLOCK(params->format), blocks = params->width / block;
	if ( params->rows == 0u || params->width == 0u || params->width % block != 0u || params->input_stride < params->width ||
		params->output_stride < params->width || params->format > SPARK_QDQ_FP4_POW2 )
		return OpsRefuse("block_qdq","rows of whole blocks (32 values for FP8 and power-of-two FP4, 16 for FP4 with an E4M3 scale) inside their strides");
	OPS_CHECK("block_qdq",{"input",input,OpsRowsBytes(params->rows,params->input_stride,params->width,2u)},{"output",output,OpsRowsBytes(params->rows,params->output_stride,params->width,2u)});
	const SparkDeviceBinding bindings[2] = { OpsBind(input,OPS_R),OpsBind(output,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_BLOCK_QDQ,(blocks + 63u) / 64u,params->rows,1u,64u,params,sizeof(*params),bindings,2u);
}
SparkStatus SparkOpsKvCompressSave(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor kv, SparkTensor score, SparkTensor state, const SparkOpsSequences *sequences,
	SparkTensor positions, const SparkTensor *row_map, const SparkCompressParams *params)
{
	SparkCompressParams launch = *params;
	if ( params->rows == 0u || params->width == 0u || params->sequences == 0u || params->sequences != sequences->sequences ||
		params->ratio != 2u || params->state_stride < 2u * params->width )
		return OpsRefuse("kv_compress_save","rows, a width, the step's sequences and a ratio-2 carried state holding two rows");
	OPS_CHECK("kv_compress_save",{"state",state,(uint64_t)params->state_stride * 4u},
		{row_map == 0 ? "kv" : 0,kv,(uint64_t)params->rows * params->width * 4u},
		{row_map == 0 ? "score" : 0,score,(uint64_t)params->rows * params->width * 4u},
		{row_map == 0 ? "positions" : 0,positions,(uint64_t)params->rows * 4u},
		{row_map != 0 ? "row_map" : 0,row_map != 0 ? *row_map : positions,(uint64_t)params->rows * 4u},
		{"row_begin",sequences->row_begin,((uint64_t)params->sequences + 1u) * 4u},
		{"state_index",sequences->state_index,(uint64_t)params->sequences * 4u});
	launch.mapped = row_map != 0 ? 1u : 0u;
	const SparkDeviceBinding bindings[7] = { OpsBind(kv,OPS_R),OpsBind(score,OPS_R),OpsBind(state,OPS_RW),OpsBind(positions,OPS_R),
		OpsBind(sequences->row_begin,OPS_R),OpsBind(sequences->state_index,OPS_R),OpsBind(row_map != 0 ? *row_map : positions,OPS_R) };
	return OpsLaunch(ops,queue,SPARK_OPS_KV_COMPRESS_SAVE,((params->width + 3u) / 4u + 255u) / 256u,params->sequences,1u,256u,&launch,sizeof(launch),bindings,7u);
}

SparkStatus SparkOpsKvCompress(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor kv, SparkTensor score, SparkTensor state, const SparkOpsSequences *sequences,
	SparkTensor positions, SparkTensor pooled, const SparkCompressParams *params)
{
	if ( params->rows == 0u || params->width == 0u || params->sequences == 0u || params->sequences != sequences->sequences ||
		(params->ratio != 1u && params->ratio != 2u) || (params->ratio == 2u && params->state_stride < 2u * params->width) )
		return OpsRefuse("kv_compress","rows, a width, the step's sequences and a ratio of one or two, a pair's carried state holding two rows");
	OPS_CHECK("kv_compress",{"kv",kv,(uint64_t)params->rows * params->width * 4u},
		{params->ratio == 2u ? "score" : 0,score,(uint64_t)params->rows * params->width * 4u},
		{params->ratio == 2u ? "state" : 0,state,(uint64_t)params->state_stride * 4u},
		{"positions",positions,(uint64_t)params->rows * 4u},{"row_begin",sequences->row_begin,((uint64_t)params->sequences + 1u) * 4u},
		{"state_index",sequences->state_index,(uint64_t)params->sequences * 4u},{"pooled",pooled,(uint64_t)params->rows * params->width * 2u});
	const SparkDeviceBinding bindings[7] = { OpsBind(kv,OPS_R),OpsBind(params->ratio == 2u ? score : kv,OPS_R),OpsBind(params->ratio == 2u ? state : kv,OPS_R),
		OpsBind(positions,OPS_R),OpsBind(sequences->row_begin,OPS_R),OpsBind(sequences->state_index,OPS_R),OpsBind(pooled,OPS_W) };
	const SparkStatus status = OpsLaunch(ops,queue,SPARK_OPS_KV_COMPRESS,((params->width + 3u) / 4u + 255u) / 256u,params->rows,1u,256u,params,sizeof(*params),bindings,7u);
	return status != SPARK_STATUS_OK || params->ratio == 1u || params->commit == 0u ? status : SparkOpsKvCompressSave(ops,queue,kv,score,state,sequences,positions,0,params);
}

SparkStatus SparkOpsCompressedPositions(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor positions, SparkTensor store, SparkTensor rope, SparkTensor last,
	const SparkCompressParams *params)
{
	const uint64_t bytes = (uint64_t)params->rows * 4u;
	if ( params->rows == 0u || params->ratio == 0u ) return OpsRefuse("compressed_positions","rows and a compression ratio");
	OPS_CHECK("compressed_positions",{"positions",positions,bytes},{"store",store,bytes},{"rope",rope,bytes},{"last",last,bytes});
	const SparkDeviceBinding bindings[4] = { OpsBind(positions,OPS_R),OpsBind(store,OPS_W),OpsBind(rope,OPS_W),OpsBind(last,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_COMPRESSED_POSITIONS,(params->rows + 63u) / 64u,1u,1u,64u,params,sizeof(*params),bindings,4u);
}
SparkStatus SparkOpsStreamMean(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor streams, SparkTensor output, const SparkHcParams *params)
{ return OpsHcReduce(ops,queue,SPARK_OPS_STREAM_MEAN,"stream_mean",streams,0,output,params); }
SparkStatus SparkOpsHyperInjectWeights(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor normed, SparkTensor weight, SparkTensor inject, const SparkHyperParams *params)
{
	const SparkStatus st = OpsHyperShape("hyper_inject_weights",params);
	if ( st != SPARK_STATUS_OK ) return st;
	OPS_CHECK("hyper_inject_weights",{"normed",normed,OpsHyperBytes(params,params->streams,2u)},
		{"weight",weight,(uint64_t)params->streams * params->streams * params->width * 2u},{"inject",inject,(uint64_t)params->rows * params->streams * 4u});
	const SparkDeviceBinding bindings[3] = { OpsBind(normed,OPS_R),OpsBind(weight,OPS_R),OpsBind(inject,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_HYPER_INJECT_WEIGHTS,params->rows,1u,1u,256u,params,sizeof(*params),bindings,3u);
}
SparkStatus SparkOpsHyperInject(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor streams, SparkTensor output, SparkTensor inject, const SparkHyperParams *params)
{
	const SparkStatus st = OpsHyperShape("hyper_inject",params);
	if ( st != SPARK_STATUS_OK ) return st;
	OPS_CHECK("hyper_inject",{"streams",streams,OpsHyperBytes(params,params->streams,2u)},{"output",output,OpsHyperBytes(params,1u,2u)},
		{"inject",inject,(uint64_t)params->rows * params->streams * 4u});
	const SparkDeviceBinding bindings[3] = { OpsBind(streams,OPS_RW),OpsBind(output,OPS_R),OpsBind(inject,OPS_R) };
	return OpsLaunch(ops,queue,SPARK_OPS_HYPER_INJECT,((params->streams * params->width + 7u) / 8u + 255u) / 256u,params->rows,1u,256u,params,sizeof(*params),bindings,3u);
}
SparkStatus SparkOpsHyperKeyGate(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor key, SparkTensor query, SparkTensor value, SparkTensor gated, const SparkHyperParams *params)
{
	const SparkStatus st = OpsHyperShape("hyper_key_gate",params);
	if ( st != SPARK_STATUS_OK ) return st;
	OPS_CHECK("hyper_key_gate",{"key",key,OpsHyperBytes(params,params->streams,2u)},{"query",query,OpsHyperBytes(params,params->streams,2u)},
		{"value",value,OpsHyperBytes(params,1u,2u)},{"gated",gated,OpsHyperBytes(params,params->streams,2u)});
	const SparkDeviceBinding bindings[4] = { OpsBind(key,OPS_R),OpsBind(query,OPS_R),OpsBind(value,OPS_R),OpsBind(gated,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_HYPER_KEY_GATE,params->streams,params->rows,1u,OpsThreads(params->width,1024u),params,sizeof(*params),bindings,4u);
}
SparkStatus SparkOpsHyperAdd(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor streams, SparkTensor gated, SparkTensor conv, const SparkHyperParams *params)
{
	const SparkStatus st = OpsHyperShape("hyper_add",params);
	if ( st != SPARK_STATUS_OK ) return st;
	OPS_CHECK("hyper_add",{"streams",streams,OpsHyperBytes(params,params->streams,2u)},{"gated",gated,OpsHyperBytes(params,params->streams,2u)},
		{"conv",conv,OpsHyperBytes(params,params->streams,2u)});
	const SparkDeviceBinding bindings[3] = { OpsBind(streams,OPS_RW),OpsBind(gated,OPS_R),OpsBind(conv,OPS_R) };
	return OpsLaunch(ops,queue,SPARK_OPS_HYPER_ADD,((params->streams * params->width + 7u) / 8u + 255u) / 256u,params->rows,1u,256u,params,sizeof(*params),bindings,3u);
}
SparkStatus SparkOpsLinearRouted(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor x, SparkTensor w, SparkTensor y, SparkTensor experts,
	uint32_t expert_count, const SparkGemvParams *params)
{
	const uint32_t K = params->input_dimension, N = params->output_dimension;
	const uint32_t sources = (params->rows + params->route_divisor - 1u) / (params->route_divisor != 0u ? params->route_divisor : 1u);
	if ( params->rows == 0u || K == 0u || N == 0u || K % 8u != 0u || params->input_stride % 8u != 0u || params->input_stride < K ||
		params->route_divisor == 0u || expert_count == 0u )
		return OpsRefuse("linear_routed","routes, an input width that is a multiple of 8 and a source row per route divisor are required");
	OPS_CHECK("linear_routed",{"input",x,OpsRowsBytes(sources,params->input_stride,K,2u)},{"weight",w,(uint64_t)expert_count * N * K * 2u},
		{"output",y,OpsRowsBytes(params->rows,params->output_stride,N,params->output_f32 != 0u ? 4u : 2u)},{"experts",experts,(uint64_t)params->rows * 4u});
	if ( OpsSkl2Linear(ops,queue,SPARK_OPS_SKL2_GRP_BF16,x,w,0,y,&experts,params) == SPARK_STATUS_OK )
		return SPARK_STATUS_OK;
	const SparkDeviceBinding bindings[4] = { OpsBind(x,OPS_R),OpsBind(w,OPS_R),OpsBind(y,OPS_W),OpsBind(experts,OPS_R) };
	return OpsLaunch(ops,queue,params->output_f32 != 0u ? SPARK_OPS_GEMV_ROUTED_F32 : SPARK_OPS_GEMV_ROUTED,(N + SPARK_GEMV_OUTPUTS - 1u) / SPARK_GEMV_OUTPUTS,
		params->rows,1u,128u,params,sizeof(*params),bindings,4u);
}
SparkStatus SparkOpsLinearRoutedFp8(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor x, SparkTensor w, SparkTensor scale, SparkTensor y,
	SparkTensor experts, uint32_t expert_count, const SparkGemvParams *params)
{
	const uint32_t K = params->input_dimension, N = params->output_dimension, mx = params->scale_group == SPARK_MXFP8_GROUP ? 1u : 0u;
	const uint32_t sources = (params->rows + params->route_divisor - 1u) / (params->route_divisor != 0u ? params->route_divisor : 1u);
	const uint32_t group = mx != 0u ? SPARK_MXFP8_GROUP : SPARK_FP8_SCALE_K;
	SparkGemvParams launch;
	if ( params->rows == 0u || K == 0u || N == 0u || K % group != 0u || params->input_stride % 8u != 0u || params->input_stride < K ||
		params->route_divisor == 0u || params->output_f32 != 0u || expert_count == 0u || (params->scale_group != 0u && mx == 0u) )
		return OpsRefuse("linear_routed_fp8","routes, an input width of whole scale groups (32 for MXFP8, 128 for FP8), a source row per route divisor and BF16 output are required");
	OPS_CHECK("linear_routed_fp8",{"input",x,OpsRowsBytes(sources,params->input_stride,K,2u)},{"weight",w,(uint64_t)expert_count * N * K},
		{"scale",scale,(uint64_t)expert_count * N * (K / group) * (mx != 0u ? 1u : 4u)},{"output",y,OpsRowsBytes(params->rows,params->output_stride,N,2u)},
		{"experts",experts,(uint64_t)params->rows * 4u});
	launch = *params; launch.scale_stride = K / group;
	if ( OpsSkl2Linear(ops,queue,mx != 0u ? SPARK_OPS_SKL2_GRP_MXFP8 : SPARK_OPS_SKL2_GRP_FP8,x,w,&scale,y,&experts,&launch) == SPARK_STATUS_OK )
		return SPARK_STATUS_OK;
	const SparkDeviceBinding bindings[5] = { OpsBind(x,OPS_R),OpsBind(w,OPS_R),OpsBind(scale,OPS_R),OpsBind(y,OPS_W),OpsBind(experts,OPS_R) };
	return OpsLaunch(ops,queue,mx != 0u ? SPARK_OPS_GEMV_MXFP8_ROUTED : SPARK_OPS_GEMV_FP8_ROUTED,(N + SPARK_GEMV_OUTPUTS - 1u) / SPARK_GEMV_OUTPUTS,
		params->rows,1u,128u,&launch,sizeof(launch),bindings,5u);
}
SparkStatus SparkOpsLinearRoutedMxfp4(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor x, SparkTensor w, SparkTensor scale, SparkTensor y,
	SparkTensor experts, uint32_t expert_count, const SparkGemvParams *params)
{
	const uint32_t K = params->input_dimension, N = params->output_dimension;
	const uint32_t sources = (params->rows + params->route_divisor - 1u) / (params->route_divisor != 0u ? params->route_divisor : 1u);
	if ( params->rows == 0u || K == 0u || N == 0u || K % SPARK_MXFP4_GROUP != 0u || params->input_stride % 8u != 0u || params->input_stride < K ||
		params->route_divisor == 0u || params->output_f32 != 0u || expert_count == 0u )
		return OpsRefuse("linear_routed_mxfp4","routes, an input width that is a multiple of 32, a source row per route divisor and BF16 output are required");
	OPS_CHECK("linear_routed_mxfp4",{"input",x,OpsRowsBytes(sources,params->input_stride,K,2u)},{"weight",w,(uint64_t)expert_count * N * (K / 2u)},
		{"scale",scale,(uint64_t)expert_count * N * (K / SPARK_MXFP4_GROUP)},{"output",y,OpsRowsBytes(params->rows,params->output_stride,N,2u)},
		{"experts",experts,(uint64_t)params->rows * 4u});
	const SparkDeviceBinding bindings[5] = { OpsBind(x,OPS_R),OpsBind(w,OPS_R),OpsBind(scale,OPS_R),OpsBind(y,OPS_W),OpsBind(experts,OPS_R) };
	return OpsLaunch(ops,queue,SPARK_OPS_GEMV_MXFP4_ROUTED,(N + SPARK_GEMV_OUTPUTS - 1u) / SPARK_GEMV_OUTPUTS,params->rows,1u,128u,params,sizeof(*params),bindings,5u);
}
SparkStatus SparkOpsLinearRoutedNvfp4(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor x, SparkTensor w, SparkTensor scale, SparkTensor global_scale,
	SparkTensor y, SparkTensor experts, uint32_t expert_count, const SparkGemvParams *params)
{
	const uint32_t K = params->input_dimension, N = params->output_dimension;
	const uint32_t sources = (params->rows + params->route_divisor - 1u) / (params->route_divisor != 0u ? params->route_divisor : 1u);
	const uint32_t neurons = 4u * (32u / SPARK_NVFP4_LANES(K / SPARK_NVFP4_CHUNK));
	if ( params->rows == 0u || K == 0u || N == 0u || K % SPARK_NVFP4_CHUNK != 0u || params->input_stride % 8u != 0u || params->input_stride < K ||
		params->route_divisor == 0u || params->output_f32 != 0u || expert_count == 0u )
		return OpsRefuse("linear_routed_nvfp4","routes, an input width that is a multiple of 32, a source row per route divisor and BF16 output are required");
	OPS_CHECK("linear_routed_nvfp4",{"input",x,OpsRowsBytes(sources,params->input_stride,K,2u)},{"weight",w,(uint64_t)expert_count * N * (K / 2u)},
		{"scale",scale,(uint64_t)expert_count * N * (K / SPARK_NVFP4_GROUP)},{"global scale",global_scale,(uint64_t)expert_count * 4u},
		{"output",y,OpsRowsBytes(params->rows,params->output_stride,N,2u)},{"experts",experts,(uint64_t)params->rows * 4u});
	const SparkDeviceBinding bindings[6] = { OpsBind(x,OPS_R),OpsBind(w,OPS_R),OpsBind(scale,OPS_R),OpsBind(global_scale,OPS_R),OpsBind(y,OPS_W),OpsBind(experts,OPS_R) };
	return OpsLaunch(ops,queue,SPARK_OPS_GEMV_NVFP4_ROUTED,(N + neurons - 1u) / neurons,params->rows,1u,128u,params,sizeof(*params),bindings,6u);
}
static SparkStatus OpsNgramShape(const char *operation, const SparkNgramParams *params, const SparkOpsSequences *sequences)
{
	return params->sequences == 0u || params->orders == 0u || params->orders > SPARK_NGRAM_MAX_ORDERS || params->heads == 0u ||
		params->history_stride < params->orders || (sequences != 0 && (params->sequences != sequences->sequences || params->commit != sequences->commit)) ?
		OpsRefuse(operation,"sequences, one to three orders, heads, a history that holds them and matching sequence tables are required") : SPARK_STATUS_OK;
}
static SparkStatus OpsNgramHash(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor token_ids, const SparkTensor *token_map, SparkTensor positions,
	const SparkOpsSequences *sequences, SparkTensor history, SparkTensor multipliers, SparkTensor primes, SparkTensor offsets, SparkTensor ids,
	const SparkNgramParams *params)
{
	const uint64_t columns = (uint64_t)params->orders * params->heads;
	const SparkStatus st = OpsNgramShape("ngram_hash",params,sequences);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( params->rows == 0u ) return OpsRefuse("ngram_hash","rows are required");
	OPS_CHECK("ngram_hash",{"token ids",token_ids,(uint64_t)params->rows * 4u},{"positions",positions,(uint64_t)params->rows * 4u},
		{"row_begin",sequences->row_begin,((uint64_t)params->sequences + 1u) * 4u},{"state_index",sequences->state_index,(uint64_t)params->sequences * 4u},
		{"multipliers",multipliers,((uint64_t)params->orders + 1u) * 8u},{"primes",primes,columns * 8u},{"offsets",offsets,columns * 8u},
		{"ids",ids,(uint64_t)params->rows * columns * 8u});
	const SparkDeviceBinding bindings[10] = { OpsBind(token_ids,OPS_R),OpsBind(positions,OPS_R),OpsBind(sequences->row_begin,OPS_R),
		OpsBind(sequences->state_index,OPS_R),OpsBind(history,OPS_R),OpsBind(multipliers,OPS_R),OpsBind(primes,OPS_R),OpsBind(offsets,OPS_R),
		OpsBind(ids,OPS_W),OpsBind(token_map != 0 ? *token_map : token_ids,OPS_R) };
	return OpsLaunch(ops,queue,token_map != 0 ? SPARK_OPS_NGRAM_HASH_MAPPED : SPARK_OPS_NGRAM_HASH,(params->rows + 63u) / 64u,1u,1u,64u,params,sizeof(*params),bindings,token_map != 0 ? 10u : 9u);
}
SparkStatus SparkOpsNgramHash(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor token_ids, SparkTensor positions, const SparkOpsSequences *sequences,
	SparkTensor history, SparkTensor multipliers, SparkTensor primes, SparkTensor offsets, SparkTensor ids, const SparkNgramParams *params)
{ return OpsNgramHash(ops,queue,token_ids,0,positions,sequences,history,multipliers,primes,offsets,ids,params); }
SparkStatus SparkOpsNgramHashMapped(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor token_ids, SparkTensor token_map, SparkTensor positions,
	const SparkOpsSequences *sequences, SparkTensor history, SparkTensor multipliers, SparkTensor primes, SparkTensor offsets, SparkTensor ids, const SparkNgramParams *params)
{ return OpsNgramHash(ops,queue,token_ids,&token_map,positions,sequences,history,multipliers,primes,offsets,ids,params); }
static SparkStatus OpsNgramGather(SparkDeviceOps *ops, SparkDeviceQueue *queue, uint32_t block_scaled, SparkTensor ids, SparkTensor payload, SparkTensor scale,
	SparkTensor embed, const SparkNgramParams *params)
{
	const uint64_t columns = (uint64_t)params->orders * params->heads;
	const SparkStatus st = OpsNgramShape("ngram_gather_fp8",params,0);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( params->rows == 0u || params->head_dimension == 0u || params->table_rows == 0u )
		return OpsRefuse("ngram_gather_fp8","rows, a head dimension and table rows are required");
	if ( block_scaled != 0u && params->head_dimension % SPARK_MXFP8_GROUP != 0u )
		return OpsRefuse("ngram_gather_fp8","block scales cover whole 32-wide groups of a head");
	OPS_CHECK("ngram_gather_fp8",{"ids",ids,(uint64_t)params->rows * columns * 8u},{"payload",payload,params->table_rows * params->head_dimension},
		{"scale",scale,block_scaled != 0u ? params->table_rows * (params->head_dimension / SPARK_MXFP8_GROUP) : 4u},
		{"embed",embed,(uint64_t)params->rows * columns * params->head_dimension * 2u});
	const SparkDeviceBinding bindings[4] = { OpsBind(ids,OPS_R),OpsBind(payload,OPS_R),OpsBind(scale,OPS_R),OpsBind(embed,OPS_W) };
	return OpsLaunch(ops,queue,block_scaled != 0u ? SPARK_OPS_NGRAM_GATHER_E8M0 : SPARK_OPS_NGRAM_GATHER_FP8,params->rows,(uint32_t)columns,1u,
		OpsThreads(params->head_dimension,256u),params,sizeof(*params),bindings,4u);
}
SparkStatus SparkOpsNgramGatherFp8(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor ids, SparkTensor payload, SparkTensor scale, SparkTensor embed, const SparkNgramParams *params)
{ return OpsNgramGather(ops,queue,0u,ids,payload,scale,embed,params); }
SparkStatus SparkOpsNgramGatherE8m0(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor ids, SparkTensor payload, SparkTensor scale, SparkTensor embed, const SparkNgramParams *params)
{ return OpsNgramGather(ops,queue,1u,ids,payload,scale,embed,params); }
static SparkStatus OpsNgramHistory(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor token_ids, const SparkTensor *row_map, const SparkTensor *token_map,
	const SparkOpsSequences *sequences, SparkTensor history, const SparkNgramParams *params)
{
	SparkNgramParams mapped = *params;
	const SparkStatus st = OpsNgramShape("ngram_history",params,sequences);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( params->rows == 0u ) return OpsRefuse("ngram_history","rows are required");
	OPS_CHECK("ngram_history",
		{row_map == 0 ? "token ids" : 0,token_ids,(uint64_t)params->rows * 4u},
		{row_map != 0 ? "row map" : 0,row_map != 0 ? *row_map : token_ids,(uint64_t)params->rows * 4u},
		{"row_begin",sequences->row_begin,((uint64_t)params->sequences + 1u) * 4u},
		{"state_index",sequences->state_index,(uint64_t)params->sequences * 4u});
	mapped.mapped = row_map != 0 ? 1u : 0u;
	const SparkDeviceBinding bindings[6] = { OpsBind(token_ids,OPS_R),OpsBind(sequences->row_begin,OPS_R),OpsBind(sequences->state_index,OPS_R),
		OpsBind(history,OPS_RW),OpsBind(row_map != 0 ? *row_map : token_ids,OPS_R),OpsBind(token_map != 0 ? *token_map : token_ids,OPS_R) };
	return OpsLaunch(ops,queue,token_map != 0 ? SPARK_OPS_NGRAM_HISTORY_MAPPED : SPARK_OPS_NGRAM_HISTORY,(params->sequences + 63u) / 64u,1u,1u,64u,&mapped,sizeof(mapped),bindings,token_map != 0 ? 6u : 5u);
}
SparkStatus SparkOpsNgramHistory(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor token_ids, const SparkTensor *row_map, const SparkOpsSequences *sequences, SparkTensor history, const SparkNgramParams *params)
{ return OpsNgramHistory(ops,queue,token_ids,row_map,0,sequences,history,params); }
SparkStatus SparkOpsNgramHistoryMapped(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor token_ids, const SparkTensor *row_map, SparkTensor token_map, const SparkOpsSequences *sequences, SparkTensor history, const SparkNgramParams *params)
{ return OpsNgramHistory(ops,queue,token_ids,row_map,&token_map,sequences,history,params); }
SparkStatus SparkOpsLogprob(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor logits, SparkTensor targets, SparkTensor result, SparkTensor argmax, const SparkLogprobParams *params)
{
	if ( params->rows == 0u || params->vocabulary == 0u || params->logit_stride < params->vocabulary )
		return OpsRefuse("logprob","rows and a logit stride that holds the vocabulary are required");
	OPS_CHECK("logprob",{"logits",logits,OpsRowsBytes(params->rows,params->logit_stride,params->vocabulary,4u)},
		{"targets",targets,(uint64_t)params->rows * 4u},{"result",result,(uint64_t)params->rows * 16u},{"argmax",argmax,(uint64_t)params->rows * 4u});
	const SparkDeviceBinding bindings[4] = { OpsBind(logits,OPS_R),OpsBind(targets,OPS_R),OpsBind(result,OPS_W),OpsBind(argmax,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_LOGPROB,params->rows,1u,1u,1024u,params,sizeof(*params),bindings,4u);
}
SparkStatus SparkOpsSampleRows(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor logits, SparkTensor rows, SparkTensor tokens,
	SparkTensor chosen_logits, SparkTensor logprobs, const SparkSampleParams *params)
{
	if ( params->rows == 0u || params->vocabulary == 0u || params->logit_rows == 0u || params->logit_stride < params->vocabulary )
		return OpsRefuse("sample","rows, logit rows and a logit stride that holds the vocabulary are required");
	OPS_CHECK("sample",{"logits",logits,OpsRowsBytes(params->logit_rows,params->logit_stride,params->vocabulary,4u)},
		{"rows",rows,(uint64_t)params->rows * sizeof(SparkSampleRow)},{"tokens",tokens,(uint64_t)params->rows * 4u},
		{"chosen logits",chosen_logits,(uint64_t)params->rows * 4u},{"logprobs",logprobs,(uint64_t)params->rows * SPARK_SAMPLE_MAX_LOGPROBS * sizeof(SparkSampleLogprob)});
	const SparkDeviceBinding bindings[5] = { OpsBind(logits,OPS_R),OpsBind(rows,OPS_R),OpsBind(tokens,OPS_W),OpsBind(chosen_logits,OPS_W),OpsBind(logprobs,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_SAMPLE_ROWS,params->rows,1u,1u,SPARK_SAMPLE_THREADS,params,sizeof(*params),bindings,5u);
}
SparkStatus SparkOpsStreamRead(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor words, SparkTensor sink, uint32_t groups)
{
	SparkStreamParams params;
	if ( groups == 0u || words.bytes < 16u )
		return OpsRefuse("stream_read","groups and at least one 16-byte word are required");
	OPS_CHECK("stream_read",{"sink",sink,(uint64_t)groups * 4u});
	memset(&params,0,sizeof(params));
	params.words = words.bytes / 16u; params.groups = groups;
	const SparkDeviceBinding bindings[2] = { OpsBind(words,OPS_R),OpsBind(sink,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_STREAM_READ,groups,1u,1u,1024u,&params,sizeof(params),bindings,2u);
}
SparkStatus SparkOpsPolyNormMul(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor gate_up, SparkTensor params_f32, const SparkTensor *param_of_row,
	SparkTensor output, const SparkPolyNormParams *params)
{
	if ( params->rows == 0u || params->width == 0u || params->input_stride < 2u * params->width || params->output_stride < params->width ||
		params->param_count == 0u || (params->indexed != 0u) != (param_of_row != 0) || !(params->clamp > 0.0f) || !(params->epsilon > 0.0f) ||
		(params->routed != 0u && !(params->bias_clamp > 0.0f)) )
		return OpsRefuse("poly_norm_mul","rows, a width, strides that hold the gate and up halves, parameter sets, a row index exactly when indexed, "
			"positive clamps and a positive epsilon");
	OPS_CHECK("poly_norm_mul",{"gate_up",gate_up,OpsRowsBytes(params->rows,params->input_stride,2u * params->width,2u)},
		{"params",params_f32,(uint64_t)params->param_count * 4u * 4u},
		{param_of_row != 0 ? "param_of_row" : 0,param_of_row != 0 ? *param_of_row : params_f32,(uint64_t)params->rows * 4u},
		{"output",output,OpsRowsBytes(params->rows,params->output_stride,params->width,2u)});
	const SparkDeviceBinding bindings[4] = { OpsBind(gate_up,OPS_R),OpsBind(params_f32,OPS_R),OpsBind(param_of_row != 0 ? *param_of_row : params_f32,OPS_R),OpsBind(output,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_POLY_NORM_MUL,params->rows,1u,1u,256u,params,sizeof(*params),bindings,4u);
}
SparkStatus SparkOpsDifferentialGate(SparkDeviceOps *ops, SparkDeviceQueue *queue, SparkTensor heads, SparkTensor lambda, SparkTensor gate, SparkTensor output,
	const SparkDifferentialGateParams *params)
{
	const uint32_t width = params->groups * params->signal * params->dimension, signals = params->groups * params->signal;
	if ( params->rows == 0u || params->groups == 0u || params->signal == 0u || params->dimension == 0u ||
		params->heads_stride < params->groups * (params->signal + 1u) * params->dimension || params->lambda_stride < params->lambda_offset + signals ||
		params->gate_stride < width || params->output_stride < width )
		return OpsRefuse("differential_gate","rows, groups of signal heads and one noise head, and strides that hold every head, lambda and gate");
	OPS_CHECK("differential_gate",
		{"heads",heads,OpsRowsBytes(params->rows,params->heads_stride,params->groups * (params->signal + 1u) * params->dimension,2u)},
		{"lambda",lambda,OpsRowsBytes(params->rows,params->lambda_stride,params->lambda_offset + signals,2u)},
		{"gate",gate,OpsRowsBytes(params->rows,params->gate_stride,width,2u)},
		{"output",output,OpsRowsBytes(params->rows,params->output_stride,width,2u)});
	const SparkDeviceBinding bindings[4] = { OpsBind(heads,OPS_R),OpsBind(lambda,OPS_R),OpsBind(gate,OPS_R),OpsBind(output,OPS_W) };
	return OpsLaunch(ops,queue,SPARK_OPS_DIFFERENTIAL_GATE,((width + 7u) / 8u + 255u) / 256u,params->rows,1u,256u,params,sizeof(*params),bindings,4u);
}
