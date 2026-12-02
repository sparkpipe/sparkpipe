#include "tests/host_c/lm_host_c.h"

#include <pthread.h>
#include <stdio.h>

LmRecordedGemm lm_recorded_gemms[LM_HOST_RECORDED_GEMMS_MAX];
uint32_t lm_recorded_gemm_count = 0u;

static int g_gemm_record_only = 0;
static LmHostLaunchHookFn g_launch_hook = 0;
static uint64_t g_launch_count = 0u;
static uint8_t *g_zero_buf = 0;
static size_t g_zero_buf_bytes = 0u;

void LmHostGemmReset(void)
{
	lm_recorded_gemm_count = 0u;
}

void LmHostGemmPush(LmRecordedGemm record)
{
	if ( lm_recorded_gemm_count < LM_HOST_RECORDED_GEMMS_MAX )
		lm_recorded_gemms[lm_recorded_gemm_count++] = record;
}

void LmHostGemmSetRecordOnly(int enable)
{
	g_gemm_record_only = enable != 0 ? 1 : 0;
}

int LmHostGemmIsRecordOnly(void)
{
	return g_gemm_record_only;
}

void LmHostSetLaunchHook(LmHostLaunchHookFn hook)
{
	g_launch_hook = hook;
}

uint64_t LmHostLaunchCount(void)
{
	return g_launch_count;
}

void LmHostResetLaunchCount(void)
{
	g_launch_count = 0u;
}

SparkGpuError SparkGpuGetLastError(void) { return SPARK_GPU_SUCCESS; }
SparkGpuError SparkGpuPeekAtLastError(void) { return SPARK_GPU_SUCCESS; }
const char *SparkGpuGetErrorString(SparkGpuError error) { return error == SPARK_GPU_SUCCESS ? "ok" : "error"; }
SparkGpuError SparkGpuGetDeviceCount(int *count) { if ( count != 0 ) *count = 1; return SPARK_GPU_SUCCESS; }
SparkGpuError SparkGpuGetDevice(int *device) { if ( device != 0 ) *device = 0; return SPARK_GPU_SUCCESS; }
SparkGpuError SparkGpuSetDevice(int device) { (void)device; return SPARK_GPU_SUCCESS; }
SparkGpuError SparkGpuDeviceSynchronize(void) { return SPARK_GPU_SUCCESS; }
SparkGpuError SparkGpuStreamSynchronize(SparkGpuStream stream) { (void)stream; return SPARK_GPU_SUCCESS; }
SparkGpuError SparkGpuStreamQuery(SparkGpuStream stream) { (void)stream; return SPARK_GPU_SUCCESS; }
SparkGpuError SparkGpuEventRecord(SparkGpuEvent event, SparkGpuStream stream) { (void)event; (void)stream; return SPARK_GPU_SUCCESS; }
SparkGpuError SparkGpuStreamWaitEvent(SparkGpuStream stream, SparkGpuEvent event, unsigned int flags) { (void)stream; (void)event; (void)flags; return SPARK_GPU_SUCCESS; }
SparkGpuError SparkGpuFuncSetAttribute(const void *function, SparkGpuFunctionAttribute attribute, int value) { (void)function; (void)attribute; (void)value; return SPARK_GPU_SUCCESS; }

SparkGpuError SparkGpuDeviceGetAttribute(int *value, SparkGpuDeviceAttribute attribute, int device)
{
	(void)device;
	if ( value != 0 )
		*value = attribute == SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT ? (int)LM_HOST_MULTIPROCESSORS : 0;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuOccupancyMaxActiveBlocksPerMultiprocessor(int *blocks, const void *function, int block_threads, size_t shared_bytes)
{
	(void)function; (void)block_threads; (void)shared_bytes;
	if ( blocks != 0 )
		*blocks = 1;
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuMalloc(void **pointer, size_t bytes)
{
	if ( pointer == 0 ) return SPARK_GPU_ERROR_INVALID_VALUE;
	*pointer = malloc(bytes != 0u ? bytes : 1u);
	return *pointer != 0 ? SPARK_GPU_SUCCESS : SPARK_GPU_ERROR_MEMORY_ALLOCATION;
}

SparkGpuError SparkGpuFree(void *pointer)
{
	free(pointer);
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuMemcpy(void *destination, const void *source, size_t bytes, SparkGpuCopyKind kind)
{
	(void)kind;
	if ( bytes != 0u )
		memcpy(destination, source, bytes);
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuMemcpyAsync(void *destination, const void *source, size_t bytes, SparkGpuCopyKind kind, SparkGpuStream stream)
{
	(void)stream;
	return SparkGpuMemcpy(destination, source, bytes, kind);
}

SparkGpuError SparkGpuMemset(void *destination, int value, size_t bytes)
{
	if ( bytes != 0u )
		memset(destination, value, bytes);
	return SPARK_GPU_SUCCESS;
}

SparkGpuError SparkGpuMemsetAsync(void *destination, int value, size_t bytes, SparkGpuStream stream)
{
	(void)stream;
	return SparkGpuMemset(destination, value, bytes);
}

void *SparkGpuContextZeroBuffer(const void *key, size_t bytes)
{
	(void)key;
	if ( bytes > g_zero_buf_bytes )
	{
		uint8_t *next = (uint8_t *)calloc(1u, bytes);
		if ( next == 0 )
			return 0;
		free(g_zero_buf);
		g_zero_buf = next;
		g_zero_buf_bytes = bytes;
	}
	return g_zero_buf;
}

typedef struct LmHostThreadCtx
{
	uint32_t gx, gy, gz, tx, ntx;
	LmHostThreadKernelFn fn;
	void *user;
}
LmHostThreadCtx;

static void *LmHostThreadWorker(void *arg)
{
	LmHostThreadCtx *ctx = (LmHostThreadCtx *)arg;
	uint32_t z, y, x;
	for ( z = 0u; z < ctx->gz; ++z )
		for ( y = 0u; y < ctx->gy; ++y )
			for ( x = 0u; x < ctx->gx; ++x )
				ctx->fn(x, y, z, ctx->tx, ctx->ntx, ctx->user);
	return 0;
}

void LmHostThreadsRun(uint32_t gx, uint32_t gy, uint32_t gz, uint32_t threads, LmHostThreadKernelFn fn, void *ctx)
{
	pthread_t *handles;
	LmHostThreadCtx *tasks;
	uint32_t t;
	if ( threads <= 1u )
	{
		LmHostThreadCtx single;
		single.gx = gx; single.gy = gy; single.gz = gz; single.tx = 0u; single.ntx = 1u; single.fn = fn; single.user = ctx;
		LmHostThreadWorker(&single);
		return;
	}
	handles = (pthread_t *)malloc(sizeof(pthread_t) * threads);
	tasks = (LmHostThreadCtx *)malloc(sizeof(LmHostThreadCtx) * threads);
	for ( t = 0u; t < threads; ++t )
	{
		tasks[t].gx = gx; tasks[t].gy = gy; tasks[t].gz = gz;
		tasks[t].tx = t; tasks[t].ntx = threads; tasks[t].fn = fn; tasks[t].user = ctx;
		pthread_create(&handles[t], 0, LmHostThreadWorker, &tasks[t]);
	}
	for ( t = 0u; t < threads; ++t )
		pthread_join(handles[t], 0);
	free(tasks);
	free(handles);
}

static SparkGpuError EmuHcPostBf16_4(uint32_t gx, const SparkGpuArg *a)
{
	const uint16_t *out_bf16 = (const uint16_t *)a[0].v.p;
	const uint16_t *snap_bf16 = (const uint16_t *)a[1].v.p;
	const float *post_f32 = (const float *)a[2].v.p;
	const float *comb_f32 = (const float *)a[3].v.p;
	uint16_t *dst_bf16 = (uint16_t *)a[4].v.p;
	const uint32_t rows = a[5].v.u32 != 0u ? a[5].v.u32 : gx;
	const uint32_t width = a[6].v.u32;
	uint32_t r, i, s, t;
	for ( r = 0u; r < rows; ++r )
	{
		for ( i = 0u; i < width; ++i )
		{
			const float o = LmBf16ToFloat(out_bf16[(uint64_t)r * width + i]);
			float sn[4];
			for ( s = 0u; s < 4u; ++s )
				sn[s] = LmBf16ToFloat(snap_bf16[((uint64_t)r * 4u + s) * width + i]);
			for ( t = 0u; t < 4u; ++t )
			{
				const float pw = LmBf16ToFloat(LmFloatToBf16(post_f32[(uint64_t)r * 4u + t]));
				const float contrib = LmBf16ToFloat(LmFloatToBf16(pw * o));
				float res = 0.0f;
				for ( s = 0u; s < 4u; ++s )
				{
					const float cw = LmBf16ToFloat(LmFloatToBf16(comb_f32[(uint64_t)r * 16u + s * 4u + t]));
					res += cw * sn[s];
				}
				dst_bf16[((uint64_t)r * 4u + t) * width + i] = LmFloatToBf16(contrib + LmBf16ToFloat(LmFloatToBf16(res)));
			}
		}
	}
	return SPARK_GPU_SUCCESS;
}

static SparkGpuError EmuBf16RmsNorm(uint32_t gx, const SparkGpuArg *a)
{
	const uint16_t *in_bf16 = (const uint16_t *)a[0].v.p;
	const uint16_t *w_bf16 = (const uint16_t *)a[1].v.p;
	uint16_t *out_bf16 = (uint16_t *)a[2].v.p;
	const uint32_t dim = a[3].v.u32, stride = a[4].v.u32;
	const float eps = a[5].v.f32;
	float *vals = (float *)malloc(sizeof(float) * dim);
	uint32_t r, i;
	if ( vals == 0 ) return SPARK_GPU_ERROR_MEMORY_ALLOCATION;
	for ( r = 0u; r < gx; ++r )
	{
		const uint64_t base = (uint64_t)r * stride;
		float sum_sq = 0.0f;
		float scale;
		for ( i = 0u; i < dim; ++i )
		{
			vals[i] = LmBf16ToFloat(in_bf16[base + i]);
			sum_sq += vals[i] * vals[i];
		}
		scale = SparkMathRmsScale(sum_sq, (float)dim, eps);
		for ( i = 0u; i < dim; ++i )
		{
			const float n = LmBf16ToFloat(LmFloatToBf16(vals[i] * scale));
			out_bf16[base + i] = LmFloatToBf16(n * LmBf16ToFloat(w_bf16[i]));
		}
	}
	free(vals);
	return SPARK_GPU_SUCCESS;
}

static SparkGpuError EmuFusedResidualRmsNorm(const char *name, uint32_t gx, const SparkGpuArg *a)
{
	const uint16_t *in_bf16 = (const uint16_t *)a[0].v.p;
	const uint16_t *res_bf16 = (const uint16_t *)a[1].v.p;
	const void *w_ptr = a[2].v.p;
	uint16_t *res_out = (uint16_t *)a[3].v.p;
	uint16_t *out_bf16 = (uint16_t *)a[4].v.p;
	const uint32_t dim = a[5].v.u32, stride = a[6].v.u32;
	const float eps = a[7].v.f32;
	const int w_is_f32 = strstr(name, "_f32_") != 0;
	const int round_first = strstr(name, "_round_") != 0;
	float *vals = (float *)malloc(sizeof(float) * dim);
	uint32_t r, i;
	if ( vals == 0 ) return SPARK_GPU_ERROR_MEMORY_ALLOCATION;
	for ( r = 0u; r < gx; ++r )
	{
		const uint64_t base = (uint64_t)r * stride;
		float sum_sq = 0.0f;
		float scale;
		for ( i = 0u; i < dim; ++i )
		{
			float v = LmBf16ToFloat(in_bf16[base + i]);
			if ( res_bf16 != 0 )
				v = LmBf16ToFloat(LmFloatToBf16(v + LmBf16ToFloat(res_bf16[base + i])));
			if ( res_out != 0 )
				res_out[base + i] = LmFloatToBf16(v);
			vals[i] = v;
			sum_sq += v * v;
		}
		scale = SparkMathRmsScale(sum_sq, (float)dim, eps);
		for ( i = 0u; i < dim; ++i )
		{
			const float w = w_is_f32 ? ((const float *)w_ptr)[i] : LmBf16ToFloat(((const uint16_t *)w_ptr)[i]);
			const float norm = round_first ? SparkMathNormGainRounded(vals[i] * scale, w) : (vals[i] * scale * w);
			out_bf16[base + i] = LmFloatToBf16(norm);
		}
	}
	free(vals);
	return SPARK_GPU_SUCCESS;
}

static SparkGpuError EmuSigmoidRows(uint32_t gx, const SparkGpuArg *a)
{
	const uint16_t *in_bf16 = (const uint16_t *)a[0].v.p;
	float *out_f32 = (float *)a[1].v.p;
	const uint32_t width = a[2].v.u32;
	uint32_t r, i;
	for ( r = 0u; r < gx; ++r )
		for ( i = 0u; i < width; ++i )
			out_f32[(uint64_t)r * width + i] = SparkMathSigmoid(LmBf16ToFloat(in_bf16[(uint64_t)r * width + i]));
	return SPARK_GPU_SUCCESS;
}

static SparkGpuError EmuClampedUpGate(uint32_t gx, const SparkGpuArg *a)
{
	const uint16_t *in_bf16 = (const uint16_t *)a[0].v.p;
	uint16_t *out_bf16 = (uint16_t *)a[1].v.p;
	const uint32_t inter = a[2].v.u32;
	const float limit = a[3].v.f32;
	uint32_t r, i;
	for ( r = 0u; r < gx; ++r )
	{
		const uint16_t *src = in_bf16 + (uint64_t)r * inter * 2u;
		uint16_t *dst = out_bf16 + (uint64_t)r * inter;
		for ( i = 0u; i < inter; ++i )
			dst[i] = LmFloatToBf16(SparkMathGateLimitedGlu(LmBf16ToFloat(src[i]), LmBf16ToFloat(src[inter + i]), limit));
	}
	return SPARK_GPU_SUCCESS;
}

static SparkGpuError EmuSituMul(uint32_t gx, const SparkGpuArg *a)
{
	const uint16_t *in_bf16 = (const uint16_t *)a[0].v.p;
	uint16_t *out_bf16 = (uint16_t *)a[1].v.p;
	const uint32_t inter = a[2].v.u32;
	const uint64_t in_stride = a[3].v.u64;
	const float beta = a[4].v.f32, linear_beta = a[5].v.f32;
	const uint32_t gate_first = a[6].v.u32;
	uint32_t r, i;
	for ( r = 0u; r < gx; ++r )
	{
		const uint16_t *src = in_bf16 + (uint64_t)r * in_stride;
		uint16_t *dst = out_bf16 + (uint64_t)r * inter;
		for ( i = 0u; i < inter; ++i )
		{
			const float g = LmBf16ToFloat(src[gate_first != 0u ? i : (inter + i)]);
			const float u = LmBf16ToFloat(src[gate_first != 0u ? (inter + i) : i]);
			dst[i] = LmFloatToBf16(SparkMathSitu(g, u, beta, linear_beta));
		}
	}
	return SPARK_GPU_SUCCESS;
}

static SparkGpuError EmuSiluMul(uint32_t gx, const SparkGpuArg *a)
{
	const uint16_t *in_bf16 = (const uint16_t *)a[0].v.p;
	uint16_t *out_bf16 = (uint16_t *)a[1].v.p;
	const uint32_t inter = a[2].v.u32;
	const uint8_t round_gate = a[3].v.u8;
	uint32_t r, i;
	for ( r = 0u; r < gx; ++r )
	{
		const uint16_t *src = in_bf16 + (uint64_t)r * inter * 2u;
		uint16_t *dst = out_bf16 + (uint64_t)r * inter;
		for ( i = 0u; i < inter; ++i )
		{
			float g = SparkMathSilu(LmBf16ToFloat(src[i]));
			if ( round_gate != 0u )
				g = LmBf16ToFloat(LmFloatToBf16(g));
			dst[i] = LmFloatToBf16(g * LmBf16ToFloat(src[inter + i]));
		}
	}
	return SPARK_GPU_SUCCESS;
}

static SparkGpuError EmuCausalConv(const char *name, const SparkGpuArg *a)
{
	uint16_t *window = (uint16_t *)a[0].v.p;
	const uint32_t *slot_idx = (const uint32_t *)a[1].v.p;
	const uint32_t *seq_begin = (const uint32_t *)a[2].v.p;
	const uint32_t *seq_count = (const uint32_t *)a[3].v.p;
	const uint16_t *in_bf16 = (const uint16_t *)a[4].v.p;
	const void *w_ptr = a[5].v.p;
	uint16_t *out_bf16 = (uint16_t *)a[6].v.p;
	const uint32_t channels = a[7].v.u32, seqs = a[8].v.u32, commit = a[9].v.u32;
	const uint32_t *seq_rows = (const uint32_t *)a[10].v.p;
	const int w_f32 = strstr(name, "_f32") != 0;
	const int is_swish = strstr(name, "swish") != 0;
	const int swish_once = strstr(name, "swish_once") != 0;
	uint32_t s, c, ord, k;
	for ( s = 0u; s < seqs; ++s )
	{
		const uint32_t beg = seq_begin != 0 ? seq_begin[s] : s;
		const uint32_t end = seq_count != 0 ? (beg + seq_count[s]) : (seq_begin != 0 ? seq_begin[s + 1u] : (s + 1u));
		uint16_t *slot = window + (uint64_t)slot_idx[s] * channels * 4u;
		for ( c = 0u; c < channels; ++c )
		{
			uint16_t h[4];
			for ( k = 0u; k < 4u; ++k )
				h[k] = slot[(uint64_t)c * 4u + k];
			for ( ord = beg; ord < end; ++ord )
			{
				const uint32_t row = seq_rows != 0 ? seq_rows[ord] : ord;
				float acc = 0.0f;
				h[0] = h[1]; h[1] = h[2]; h[2] = h[3];
				h[3] = in_bf16[(uint64_t)row * channels + c];
				for ( k = 0u; k < 4u; ++k )
				{
					const float wv = w_f32 ? ((const float *)w_ptr)[(uint64_t)c * 4u + k] : LmBf16ToFloat(((const uint16_t *)w_ptr)[(uint64_t)c * 4u + k]);
					acc += LmBf16ToFloat(h[k]) * wv;
				}
				if ( is_swish )
				{
					const float conv_val = (w_f32 || swish_once) ? acc : LmBf16ToFloat(LmFloatToBf16(acc));
					acc = SparkMathSilu(conv_val);
				}
				out_bf16[(uint64_t)row * channels + c] = LmFloatToBf16(acc);
			}
			if ( commit != 0u )
				for ( k = 0u; k < 4u; ++k )
					slot[(uint64_t)c * 4u + k] = h[k];
		}
	}
	return SPARK_GPU_SUCCESS;
}

static SparkGpuError EmuAddCopyGatherScatter(const char *name, uint32_t gx, const SparkGpuArg *a)
{
	if ( strcmp(name, "lm_add_rows_pdl_bf16x8") == 0 )
	{
		const uint16_t *x = (const uint16_t *)a[0].v.p, *y = (const uint16_t *)a[1].v.p;
		uint16_t *o = (uint16_t *)a[2].v.p;
		const uint32_t dim = a[3].v.u32, rows = a[4].v.u32 != 0u ? a[4].v.u32 : gx;
		uint64_t i, n = (uint64_t)rows * dim;
		for ( i = 0u; i < n; ++i ) o[i] = LmFloatToBf16(LmBf16ToFloat(x[i]) + LmBf16ToFloat(y[i]));
		return SPARK_GPU_SUCCESS;
	}
	if ( strcmp(name, "lm_copy_rows_pdl_bf16x8") == 0 )
	{
		const uint16_t *x = (const uint16_t *)a[0].v.p;
		uint16_t *o = (uint16_t *)a[1].v.p;
		const uint32_t dim = a[2].v.u32, rows = a[3].v.u32 != 0u ? a[3].v.u32 : gx;
		memcpy(o, x, (size_t)((uint64_t)rows * dim * sizeof(uint16_t)));
		return SPARK_GPU_SUCCESS;
	}
	if ( strcmp(name, "lm_gather_rows_pdl_bf16x8") == 0 )
	{
		const uint16_t *src = (const uint16_t *)a[0].v.p;
		const uint32_t *idx = (const uint32_t *)a[1].v.p;
		uint16_t *dst = (uint16_t *)a[2].v.p;
		const uint32_t dim = a[3].v.u32, rows = a[4].v.u32 != 0u ? a[4].v.u32 : gx;
		uint32_t r;
		for ( r = 0u; r < rows; ++r )
			memcpy(dst + (uint64_t)r * dim, src + (uint64_t)idx[r] * dim, (size_t)dim * sizeof(uint16_t));
		return SPARK_GPU_SUCCESS;
	}
	if ( strcmp(name, "lm_scatter_rows_pdl_bf16x8") == 0 )
	{
		const uint16_t *src = (const uint16_t *)a[0].v.p;
		const uint32_t *idx = (const uint32_t *)a[1].v.p;
		uint16_t *dst = (uint16_t *)a[2].v.p;
		const uint32_t dim = a[3].v.u32, rows = a[4].v.u32 != 0u ? a[4].v.u32 : gx;
		uint32_t r;
		for ( r = 0u; r < rows; ++r )
			memcpy(dst + (uint64_t)idx[r] * dim, src + (uint64_t)r * dim, (size_t)dim * sizeof(uint16_t));
		return SPARK_GPU_SUCCESS;
	}
	if ( strcmp(name, "add_elements_pdl_exact_bf16x8") == 0 )
	{
		const uint16_t *src = (const uint16_t *)a[0].v.p;
		uint16_t *dst = (uint16_t *)a[1].v.p;
		const uint64_t n = a[2].v.u64;
		uint64_t i;
		for ( i = 0u; i < n; ++i ) dst[i] = LmFloatToBf16(LmBf16ToFloat(dst[i]) + LmBf16ToFloat(src[i]));
		return SPARK_GPU_SUCCESS;
	}
	if ( strcmp(name, "lm_widen_bf16_to_f32_pdl") == 0 )
	{
		const uint16_t *src = (const uint16_t *)a[0].v.p;
		float *dst = (float *)a[1].v.p;
		const uint64_t n = a[2].v.u64;
		uint64_t i;
		for ( i = 0u; i < n; ++i ) dst[i] = LmBf16ToFloat(src[i]);
		return SPARK_GPU_SUCCESS;
	}
	if ( strcmp(name, "lm_scale_elements_bf16_pdl") == 0 )
	{
		uint16_t *dst = (uint16_t *)a[0].v.p;
		const uint64_t n = a[1].v.u64;
		const float s = a[2].v.f32;
		uint64_t i;
		for ( i = 0u; i < n; ++i ) dst[i] = LmFloatToBf16(LmBf16ToFloat(dst[i]) * s);
		return SPARK_GPU_SUCCESS;
	}
	if ( strcmp(name, "lm_scale_elements_f32_pdl") == 0 )
	{
		float *dst = (float *)a[0].v.p;
		const uint64_t n = a[1].v.u64;
		const float s = a[2].v.f32;
		uint64_t i;
		for ( i = 0u; i < n; ++i ) dst[i] *= s;
		return SPARK_GPU_SUCCESS;
	}
	if ( strcmp(name, "stage_head_rank_token_pdl_u32") == 0 )
	{
		uint32_t *tokens = (uint32_t *)a[0].v.p;
		const uint32_t rows = a[1].v.u32, rank_offset = a[2].v.u32;
		uint32_t r;
		for ( r = 0u; r < rows; ++r )
			if ( tokens[r] != 0xFFFFFFFFu ) tokens[r] += rank_offset;
		return SPARK_GPU_SUCCESS;
	}
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
}

SparkGpuError SparkGpuLaunchArgs(
	const void *bundle_key, const uint8_t *cubin, uint64_t cubin_bytes,
	const char *manifest, uint64_t manifest_bytes, const char *const *names, uint32_t kernel_count,
	uint32_t kernel_index, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz,
	uint32_t dependent, size_t shared_bytes, SparkGpuStream stream, const SparkGpuArg *args, uint32_t arg_count)
{
	const char *name = (names != 0 && kernel_index < kernel_count && names[kernel_index] != 0) ? names[kernel_index] : "";
	SparkGpuError status;
	(void)bundle_key; (void)cubin; (void)cubin_bytes; (void)manifest; (void)manifest_bytes; (void)dependent; (void)stream;
	g_launch_count++;
	if ( g_launch_hook != 0 )
	{
		SparkGpuError hook_err = SPARK_GPU_SUCCESS;
		if ( g_launch_hook(name, gx, gy, gz, bx, by, bz, shared_bytes, args, arg_count, &hook_err) != 0 )
			return hook_err;
	}
	if ( strcmp(name, "hc_post_bf16_4_256") == 0 ) return EmuHcPostBf16_4(gx, args);
	if ( strcmp(name, "bf16_rmsnorm_pdl_bf16x8") == 0 ) return EmuBf16RmsNorm(gx, args);
	if ( strncmp(name, "fused_residual_rmsnorm_", 23u) == 0 && arg_count >= 8u ) return EmuFusedResidualRmsNorm(name, gx, args);
	if ( strcmp(name, "lm_sigmoid_rows_pdl_bf16x8") == 0 ) return EmuSigmoidRows(gx, args);
	if ( strcmp(name, "lm_clamped_up_gate_pdl") == 0 ) return EmuClampedUpGate(gx, args);
	if ( strcmp(name, "lm_situ_mul_pdl") == 0 ) return EmuSituMul(gx, args);
	if ( strcmp(name, "lm_silu_mul_pdl_bf16x8") == 0 ) return EmuSiluMul(gx, args);
	if ( strncmp(name, "sh_causal_conv_", 15u) == 0 && arg_count >= 11u ) return EmuCausalConv(name, args);
	status = EmuAddCopyGatherScatter(name, gx, args);
	if ( status != SPARK_GPU_ERROR_NOT_SUPPORTED )
		return status;
	fprintf(stderr, "lm_host_skl2_emu: unhandled kernel '%s' (grid=%ux%ux%u block=%ux%ux%u args=%u)\n",
		name, gx, gy, gz, bx, by, bz, arg_count);
	return SPARK_GPU_ERROR_NOT_SUPPORTED;
}
