#include "inference/kernels/metal/common.metal"

#define SPARK_GEMV_SIMDS 4u
#define SPARK_GEMV_SPAN (SPARK_GEMV_SIMDS * 256u)

constant float kSparkE2m1[16] = {
	0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
	-0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float SparkE2m1Fma8(uint word, float4 x0, float4 x1, float acc)
{
	acc = fma(kSparkE2m1[word & 15u], x0.x, acc);
	acc = fma(kSparkE2m1[(word >> 4u) & 15u], x0.y, acc);
	acc = fma(kSparkE2m1[(word >> 8u) & 15u], x0.z, acc);
	acc = fma(kSparkE2m1[(word >> 12u) & 15u], x0.w, acc);
	acc = fma(kSparkE2m1[(word >> 16u) & 15u], x1.x, acc);
	acc = fma(kSparkE2m1[(word >> 20u) & 15u], x1.y, acc);
	acc = fma(kSparkE2m1[(word >> 24u) & 15u], x1.z, acc);
	return fma(kSparkE2m1[word >> 28u], x1.w, acc);
}

template <uint R>
static inline void SparkSimdSumRows(thread const float (&acc)[R], thread float (&out)[R])
{
	if constexpr ( R == 1u )
		out[0] = simd_sum(acc[0]);
	else if constexpr ( R == 2u )
	{
		const float2 t = simd_sum(float2(acc[0], acc[1]));
		out[0] = t.x;
		out[1] = t.y;
	}
	else if constexpr ( R == 4u )
	{
		const float4 t = simd_sum(float4(acc[0], acc[1], acc[2], acc[3]));
		out[0] = t.x;
		out[1] = t.y;
		out[2] = t.z;
		out[3] = t.w;
	}
	else if constexpr ( R == 8u )
	{
		const float4 t0 = simd_sum(float4(acc[0], acc[1], acc[2], acc[3]));
		const float4 t1 = simd_sum(float4(acc[4], acc[5], acc[6], acc[7]));
		out[0] = t0.x;
		out[1] = t0.y;
		out[2] = t0.z;
		out[3] = t0.w;
		out[4] = t1.x;
		out[5] = t1.y;
		out[6] = t1.z;
		out[7] = t1.w;
	}
	else
		for ( uint r = 0u; r < R; r++ )
			out[r] = simd_sum(acc[r]);
}

template <uint R, uint O>
static inline void SparkSimdSumCoop(thread const float (&acc)[O][R], threadgroup float *partial, uint simd, uint lane)
{
	if constexpr ( R == 1u && O == 4u )
	{
		const float4 t = simd_sum(float4(acc[0][0], acc[1][0], acc[2][0], acc[3][0]));
		if ( lane == 0u )
		{
			partial[simd * 4u + 0u] = t.x;
			partial[simd * 4u + 1u] = t.y;
			partial[simd * 4u + 2u] = t.z;
			partial[simd * 4u + 3u] = t.w;
		}
		return;
	}
	if constexpr ( R == 2u && O == 2u )
	{
		const float4 t = simd_sum(float4(acc[0][0], acc[0][1], acc[1][0], acc[1][1]));
		if ( lane == 0u )
		{
			partial[simd * 4u + 0u] = t.x;
			partial[simd * 4u + 1u] = t.y;
			partial[simd * 4u + 2u] = t.z;
			partial[simd * 4u + 3u] = t.w;
		}
		return;
	}
#pragma clang loop unroll(full)
	for ( uint i = 0u; i < O; i++ )
	{
		float totals[R];
		SparkSimdSumRows<R>(acc[i], totals);
		if ( lane == 0u )
#pragma clang loop unroll(full)
			for ( uint r = 0u; r < R; r++ )
				partial[(simd * O + i) * R + r] = totals[r];
	}
}

template <uint R, bool F32>
static inline void SparkGemvSimdRow(constant SparkGemvParams &p, device const ushort *x, device const ushort *w, device void *out, uint out_row, uint lane)
{
	const uint K = p.input_dimension;
	if ( out_row >= p.output_dimension )
		return;
	device const ushort *row = w + (ulong)out_row * K;
	float acc[R];
#pragma clang loop unroll(full)
	for ( uint r = 0u; r < R; r++ )
		acc[r] = 0.0f;
	for ( uint k = lane * 8u; k < K; k += 256u )
	{
		float4 wl, wh;
		SparkUnpack8(*(device const uint4 *)(row + k), wl, wh);
#pragma clang loop unroll(full)
		for ( uint r = 0u; r < R; r++ )
		{
			float4 xl, xh;
			SparkUnpack8(*(device const uint4 *)(x + (ulong)r * p.input_stride + k), xl, xh);
			acc[r] += dot(wl, xl) + dot(wh, xh);
		}
	}
	float totals[R];
	SparkSimdSumRows<R>(acc, totals);
	if ( lane == 0u )
#pragma clang loop unroll(full)
		for ( uint r = 0u; r < R; r++ )
		{
			const ulong at = (ulong)r * p.output_stride + out_row;
			if ( F32 )
				((device float *)out)[at] = totals[r];
			else
				((device ushort *)out)[at] = SparkMathFloatToBf16(totals[r]);
		}
}

template <uint R, uint O, bool F32>
static inline void SparkGemvCoopRows(constant SparkGemvParams &p, device const ushort *x, device const ushort *w, device void *out, uint first,
	uint lane, uint simd, threadgroup float *partial)
{
	const uint K = p.input_dimension, N = p.output_dimension;
	float acc[O][R];
	device const ushort *rows[O];
	for ( uint i = 0u; i < O; i++ )
	{
		rows[i] = w + (ulong)min(first + i, N - 1u) * K;
		for ( uint r = 0u; r < R; r++ )
			acc[i][r] = 0.0f;
	}
	for ( uint k = (simd * 32u + lane) * 8u; k < K; k += SPARK_GEMV_SPAN )
	{
		float4 xl[R], xh[R];
		for ( uint r = 0u; r < R; r++ )
			SparkUnpack8(*(device const uint4 *)(x + (ulong)r * p.input_stride + k), xl[r], xh[r]);
		for ( uint i = 0u; i < O; i++ )
		{
			float4 wl, wh;
			SparkUnpack8(*(device const uint4 *)(rows[i] + k), wl, wh);
			for ( uint r = 0u; r < R; r++ )
				acc[i][r] += dot(wl, xl[r]) + dot(wh, xh[r]);
		}
	}
	SparkSimdSumCoop<R, O>(acc, partial, simd, lane);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if ( simd != 0u || lane >= O * R )
		return;
	const uint i = lane / R, r = lane % R;
	float total = partial[i * R + r];
	for ( uint s = 1u; s < SPARK_GEMV_SIMDS; s++ )
		total += partial[(s * O + i) * R + r];
	if ( first + i < N )
	{
		const ulong at = (ulong)r * p.output_stride + first + i;
		if ( F32 )
			((device float *)out)[at] = total;
		else
			((device ushort *)out)[at] = SparkMathFloatToBf16(total);
	}
}

template <uint R, uint O, bool F32>
kernel void spark_gemv(constant SparkGemvParams &p [[buffer(0)]], device const ushort *x [[buffer(1)]], device const ushort *w [[buffer(2)]],
	device void *out [[buffer(3)]], uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
	uint simd [[simdgroup_index_in_threadgroup]])
{
	if constexpr ( O == SPARK_GEMV_SIMDS )
	{
		if ( p.input_dimension < SPARK_GEMV_SPAN )
		{
			SparkGemvSimdRow<R, F32>(p, x, w, out, group * O + simd, lane);
			return;
		}
		threadgroup float partial[SPARK_GEMV_SIMDS * O * R];
		SparkGemvCoopRows<R, O, F32>(p, x, w, out, group * O, lane, simd, partial);
		return;
	}
	if constexpr ( O > 1u )
	{
		threadgroup float partial[SPARK_GEMV_SIMDS * O * R];
		SparkGemvCoopRows<R, O, F32>(p, x, w, out, group * O, lane, simd, partial);
		return;
	}
	constexpr uint SIMDS_PER_ROW = SPARK_GEMV_SIMDS / O;
	constexpr uint STEP = SIMDS_PER_ROW * 256u;
	threadgroup float partial[SPARK_GEMV_SIMDS * R];
	const uint K = p.input_dimension, N = p.output_dimension;
	const uint row_in_group = simd / SIMDS_PER_ROW, sub_simd = simd % SIMDS_PER_ROW;
	const uint out_row = group * O + row_in_group;
	if ( out_row < N )
	{
		device const ushort *row = w + (ulong)out_row * K;
		float acc[R];
		for ( uint r = 0u; r < R; r++ )
			acc[r] = 0.0f;
		for ( uint k = (sub_simd * 32u + lane) * 8u; k < K; k += STEP )
		{
			float4 wl, wh;
			SparkUnpack8(*(device const uint4 *)(row + k), wl, wh);
			for ( uint r = 0u; r < R; r++ )
			{
				float4 xl, xh;
				SparkUnpack8(*(device const uint4 *)(x + (ulong)r * p.input_stride + k), xl, xh);
				acc[r] += dot(wl, xl) + dot(wh, xh);
			}
		}
		float totals[R];
		SparkSimdSumRows<R>(acc, totals);
		if ( lane == 0u )
#pragma clang loop unroll(full)
			for ( uint r = 0u; r < R; r++ )
				partial[simd * R + r] = totals[r];
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if ( sub_simd != 0u || lane >= R || out_row >= N )
		return;
	const uint base = row_in_group * SIMDS_PER_ROW * R + lane;
	float total = partial[base];
	for ( uint s = 1u; s < SIMDS_PER_ROW; s++ )
		total += partial[base + s * R];
	const ulong at = (ulong)lane * p.output_stride + out_row;
	if ( F32 )
		((device float *)out)[at] = total;
	else
		((device ushort *)out)[at] = SparkMathFloatToBf16(total);
}

template <uint R, bool MX>
static inline void SparkFp8SimdRow(constant SparkGemvParams &p, device const ushort *x, device const uchar *w, device const uchar *scale,
	device ushort *out, uint out_row, uint lane)
{
	const uint K = p.input_dimension;
	if ( out_row >= p.output_dimension )
		return;
	device const uchar *row = w + (ulong)out_row * K;
	float acc[R];
	for ( uint r = 0u; r < R; r++ )
		acc[r] = 0.0f;
	for ( uint k = lane * SPARK_FP8_CHUNK; k < K; k += 32u * SPARK_FP8_CHUNK )
	{
		const float block = SparkFp8Block<MX>(p, scale, ulong(out_row), k);
		const uint4 bits = *(device const uint4 *)(row + k);
		const float4 w0 = SparkFp8Word(bits.x), w1 = SparkFp8Word(bits.y), w2 = SparkFp8Word(bits.z), w3 = SparkFp8Word(bits.w);
		for ( uint r = 0u; r < R; r++ )
		{
			device const ushort *xr = x + (ulong)r * p.input_stride + k;
			float4 x0, x1, x2, x3;
			SparkUnpack8(*(device const uint4 *)xr, x0, x1);
			SparkUnpack8(*(device const uint4 *)(xr + 8u), x2, x3);
			acc[r] = fma(block, (dot(w0, x0) + dot(w1, x1)) + (dot(w2, x2) + dot(w3, x3)), acc[r]);
		}
	}
	float totals[R];
	SparkSimdSumRows<R>(acc, totals);
	if ( lane == 0u )
#pragma clang loop unroll(full)
		for ( uint r = 0u; r < R; r++ )
			out[(ulong)r * p.output_stride + out_row] = SparkMathFloatToBf16(totals[r]);
}

template <uint R, uint O, bool MX>
static inline void SparkFp8Coop(constant SparkGemvParams &p, device const ushort *x, device const uchar *w, device const uchar *scale,
	device ushort *out, uint first, uint lane, uint simd, threadgroup float *partial)
{
	const uint K = p.input_dimension, N = p.output_dimension;
	float acc[O][R];
	ulong rows[O];
	for ( uint i = 0u; i < O; i++ )
	{
		rows[i] = min(first + i, N - 1u);
		for ( uint r = 0u; r < R; r++ )
			acc[i][r] = 0.0f;
	}
	for ( uint k = (simd * 32u + lane) * SPARK_FP8_CHUNK; k < K; k += SPARK_GEMV_SIMDS * 32u * SPARK_FP8_CHUNK )
	{
		float4 x0[R], x1[R], x2[R], x3[R];
		for ( uint r = 0u; r < R; r++ )
		{
			device const ushort *xr = x + (ulong)r * p.input_stride + k;
			SparkUnpack8(*(device const uint4 *)xr, x0[r], x1[r]);
			SparkUnpack8(*(device const uint4 *)(xr + 8u), x2[r], x3[r]);
		}
		for ( uint i = 0u; i < O; i++ )
		{
			const float block = SparkFp8Block<MX>(p, scale, rows[i], k);
			const uint4 bits = *(device const uint4 *)(w + rows[i] * K + k);
			const float4 w0 = SparkFp8Word(bits.x), w1 = SparkFp8Word(bits.y), w2 = SparkFp8Word(bits.z), w3 = SparkFp8Word(bits.w);
			for ( uint r = 0u; r < R; r++ )
				acc[i][r] = fma(block, (dot(w0, x0[r]) + dot(w1, x1[r])) + (dot(w2, x2[r]) + dot(w3, x3[r])), acc[i][r]);
		}
	}
	SparkSimdSumCoop<R, O>(acc, partial, simd, lane);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if ( simd != 0u || lane >= O * R )
		return;
	const uint i = lane / R, r = lane % R;
	float total = partial[i * R + r];
	for ( uint s = 1u; s < SPARK_GEMV_SIMDS; s++ )
		total += partial[(s * O + i) * R + r];
	if ( first + i < N )
		out[(ulong)r * p.output_stride + first + i] = SparkMathFloatToBf16(total);
}

template <uint R, uint O, bool MX>
kernel void spark_gemv_fp8(constant SparkGemvParams &p [[buffer(0)]], device const ushort *x [[buffer(1)]], device const uchar *w [[buffer(2)]],
	device const uchar *scale [[buffer(3)]], device ushort *out [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
	uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]])
{
	if constexpr ( O == SPARK_GEMV_SIMDS )
	{
		if ( p.input_dimension <= 2048u )
		{
			SparkFp8SimdRow<R, MX>(p, x, w, scale, out, group * O + simd, lane);
			return;
		}
		threadgroup float partial[SPARK_GEMV_SIMDS * O * R];
		SparkFp8Coop<R, O, MX>(p, x, w, scale, out, group * O, lane, simd, partial);
		return;
	}
	if constexpr ( R > 2u && O > 1u )
	{
		threadgroup float partial[SPARK_GEMV_SIMDS * O * R];
		const uint K = p.input_dimension, N = p.output_dimension, first = group * O;
		float acc[O][R];
		ulong rows[O];
		for ( uint i = 0u; i < O; i++ )
		{
			rows[i] = min(first + i, N - 1u);
			for ( uint r = 0u; r < R; r++ )
				acc[i][r] = 0.0f;
		}
		for ( uint k = (simd * 32u + lane) * SPARK_FP8_CHUNK; k < K; k += SPARK_GEMV_SIMDS * 32u * SPARK_FP8_CHUNK )
		{
			float4 w0[O], w1[O], w2[O], w3[O];
			float block[O];
			for ( uint i = 0u; i < O; i++ )
			{
				block[i] = SparkFp8Block<MX>(p, scale, rows[i], k);
				const uint4 bits = *(device const uint4 *)(w + rows[i] * K + k);
				w0[i] = SparkFp8Word(bits.x);
				w1[i] = SparkFp8Word(bits.y);
				w2[i] = SparkFp8Word(bits.z);
				w3[i] = SparkFp8Word(bits.w);
			}
			for ( uint r = 0u; r < R; r++ )
			{
				float4 x0, x1, x2, x3;
				device const ushort *xr = x + (ulong)r * p.input_stride + k;
				SparkUnpack8(*(device const uint4 *)xr, x0, x1);
				SparkUnpack8(*(device const uint4 *)(xr + 8u), x2, x3);
				for ( uint i = 0u; i < O; i++ )
					acc[i][r] = fma(block[i], (dot(w0[i], x0) + dot(w1[i], x1)) + (dot(w2[i], x2) + dot(w3[i], x3)), acc[i][r]);
			}
		}
		SparkSimdSumCoop<R, O>(acc, partial, simd, lane);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if ( simd != 0u || lane >= O * R )
			return;
		const uint i = lane / R, r = lane % R;
		float total = partial[i * R + r];
		for ( uint s = 1u; s < SPARK_GEMV_SIMDS; s++ )
			total += partial[(s * O + i) * R + r];
		if ( first + i < N )
			out[(ulong)r * p.output_stride + first + i] = SparkMathFloatToBf16(total);
		return;
	}
	constexpr uint SIMDS_PER_ROW = SPARK_GEMV_SIMDS / O;
	threadgroup float partial[SPARK_GEMV_SIMDS * R];
	const uint K = p.input_dimension, N = p.output_dimension;
	const uint row_in_group = simd / SIMDS_PER_ROW, sub_simd = simd % SIMDS_PER_ROW;
	const uint out_row = group * O + row_in_group;
	if ( out_row < N )
	{
		device const uchar *row = w + (ulong)out_row * K;
		float acc[R];
		for ( uint r = 0u; r < R; r++ )
			acc[r] = 0.0f;
		for ( uint k = (sub_simd * 32u + lane) * SPARK_FP8_CHUNK; k < K; k += SIMDS_PER_ROW * 32u * SPARK_FP8_CHUNK )
		{
			const float block = SparkFp8Block<MX>(p, scale, ulong(out_row), k);
			const uint4 bits = *(device const uint4 *)(row + k);
			const float4 w0 = SparkFp8Word(bits.x), w1 = SparkFp8Word(bits.y), w2 = SparkFp8Word(bits.z), w3 = SparkFp8Word(bits.w);
			for ( uint r = 0u; r < R; r++ )
			{
				device const ushort *xr = x + (ulong)r * p.input_stride + k;
				float4 x0, x1, x2, x3;
				SparkUnpack8(*(device const uint4 *)xr, x0, x1);
				SparkUnpack8(*(device const uint4 *)(xr + 8u), x2, x3);
				acc[r] = fma(block, (dot(w0, x0) + dot(w1, x1)) + (dot(w2, x2) + dot(w3, x3)), acc[r]);
			}
		}
		float totals[R];
		SparkSimdSumRows<R>(acc, totals);
		if ( lane == 0u )
#pragma clang loop unroll(full)
			for ( uint r = 0u; r < R; r++ )
				partial[simd * R + r] = totals[r];
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if ( sub_simd != 0u || lane >= R || out_row >= N )
		return;
	const uint base = row_in_group * SIMDS_PER_ROW * R + lane;
	float total = partial[base];
	for ( uint s = 1u; s < SIMDS_PER_ROW; s++ )
		total += partial[base + s * R];
	out[(ulong)lane * p.output_stride + out_row] = SparkMathFloatToBf16(total);
}

template <bool MX>
kernel void spark_gemv_fp8_routed(constant SparkGemvParams &p [[buffer(0)]], device const ushort *x [[buffer(1)]], device const uchar *w [[buffer(2)]],
	device const uchar *scale [[buffer(3)]], device ushort *out [[buffer(4)]], device const uint *experts [[buffer(5)]],
	uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]])
{
	const uint K = p.input_dimension, N = p.output_dimension, route = group.y, first = group.x * SPARK_GEMV_OUTPUTS;
	if ( experts[route] == SPARK_ROUTE_SKIP )
	{
		if ( simd == 0u && lane < SPARK_GEMV_OUTPUTS && first + lane < N )
			out[(ulong)route * p.output_stride + first + lane] = 0u;
		return;
	}
	const ulong expert = experts[route];
	device const ushort *xr = x + (ulong)(route / p.route_divisor) * p.input_stride;
	device const uchar *wr = w + expert * N * K;
	device const uchar *sr = scale + expert * N * p.scale_stride * (MX ? 1u : 4u);
	device ushort *yr = out + (ulong)route * p.output_stride;
	if ( K <= 2048u )
	{
		SparkFp8SimdRow<1u, MX>(p, xr, wr, sr, yr, first + simd, lane);
		return;
	}
	threadgroup float partial[SPARK_GEMV_SIMDS * SPARK_GEMV_OUTPUTS];
	SparkFp8Coop<1u, SPARK_GEMV_OUTPUTS, MX>(p, xr, wr, sr, yr, first, lane, simd, partial);
}

template [[host_name("spark_gemv_fp8_routed")]] kernel void spark_gemv_fp8_routed<false>(constant SparkGemvParams &p [[buffer(0)]],
	device const ushort *x [[buffer(1)]], device const uchar *w [[buffer(2)]], device const uchar *scale [[buffer(3)]], device ushort *out [[buffer(4)]],
	device const uint *experts [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
	uint simd [[simdgroup_index_in_threadgroup]]);
template [[host_name("spark_gemv_mxfp8_routed")]] kernel void spark_gemv_fp8_routed<true>(constant SparkGemvParams &p [[buffer(0)]],
	device const ushort *x [[buffer(1)]], device const uchar *w [[buffer(2)]], device const uchar *scale [[buffer(3)]], device ushort *out [[buffer(4)]],
	device const uint *experts [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
	uint simd [[simdgroup_index_in_threadgroup]]);

template <bool MX>
kernel void spark_dequant_fp8(constant SparkGemvParams &p [[buffer(0)]], device const uchar *w [[buffer(1)]], device const uchar *scale [[buffer(2)]],
	device ushort *out [[buffer(3)]], uint2 index [[thread_position_in_grid]])
{
	const uint k = index.x * 8u, row = index.y;
	if ( row >= p.output_dimension || k >= p.input_dimension )
		return;
	(void)scale;
	const uint2 bits = *(device const uint2 *)(w + (ulong)row * p.input_dimension + k);
	device ushort *y = out + (ulong)row * p.input_dimension + k;
	const uint2 lo = SparkFp8Bf16Word(bits.x), hi = SparkFp8Bf16Word(bits.y);
	if ( ((ulong)y & 15ul) == 0ul )
		*(device uint4 *)y = uint4(lo.x, lo.y, hi.x, hi.y);
	else
	{
		*(device uint2 *)y = lo;
		*(device uint2 *)(y + 4u) = hi;
	}
}

template [[host_name("spark_dequant_fp8")]] kernel void spark_dequant_fp8<false>(constant SparkGemvParams &p [[buffer(0)]],
	device const uchar *w [[buffer(1)]], device const uchar *scale [[buffer(2)]], device ushort *out [[buffer(3)]], uint2 index [[thread_position_in_grid]]);
template [[host_name("spark_dequant_mxfp8")]] kernel void spark_dequant_fp8<true>(constant SparkGemvParams &p [[buffer(0)]],
	device const uchar *w [[buffer(1)]], device const uchar *scale [[buffer(2)]], device ushort *out [[buffer(3)]], uint2 index [[thread_position_in_grid]]);

union SparkBf16BitsMetal
{
	ushort raw;
	struct
	{
		ushort low : 8;
		ushort pair : 7;
		ushort sign : 1;
	} fields;
};

union SparkF8c12NibblePairMetal
{
	uchar raw;
	struct
	{
		uchar lo_delta : 3;
		uchar lo_sign : 1;
		uchar hi_delta : 3;
		uchar hi_sign : 1;
	} fields;
};

union SparkF8c12LeU16Metal
{
	ushort value;
	uchar bytes[2];
};

union SparkF8c12LeU32Metal
{
	uint value;
	uchar bytes[4];
};

static inline ushort SparkF8c12ReadU16Metal(device const uchar *src)
{
	SparkF8c12LeU16Metal u;
	u.bytes[0] = src[0];
	u.bytes[1] = src[1];
	return u.value;
}

static inline uint SparkF8c12ReadU32Metal(device const uchar *src)
{
	SparkF8c12LeU32Metal u;
	u.bytes[0] = src[0];
	u.bytes[1] = src[1];
	u.bytes[2] = src[2];
	u.bytes[3] = src[3];
	return u.value;
}

static inline ushort SparkF8c12UnpackElemMetal(device const uchar *low_src, device const uchar *nibble_src, uint col, uint high_base)
{
	SparkF8c12NibblePairMetal pair_byte;
	SparkBf16BitsMetal out_bits;
	pair_byte.raw = nibble_src[col / 2u];
	out_bits.raw = 0u;
	out_bits.fields.low = low_src[col];
	if ( (col % 2u) == 0u )
	{
		out_bits.fields.pair = ushort(high_base + pair_byte.fields.lo_delta);
		out_bits.fields.sign = pair_byte.fields.lo_sign;
	}
	else
	{
		out_bits.fields.pair = ushort(high_base + pair_byte.fields.hi_delta);
		out_bits.fields.sign = pair_byte.fields.hi_sign;
	}
	return out_bits.raw;
}

kernel void spark_decode_f8c12_dense(constant SparkF8c12Params &p [[buffer(0)]], device const uchar *encoded [[buffer(1)]],
	device ushort *out [[buffer(2)]], uint index [[thread_position_in_grid]])
{
	if ( index >= p.element_count )
		return;
	const ulong count = (ulong)p.element_count;
	device const uchar *low_src = encoded + 32ul;
	device const uchar *nibble_src = low_src + count;
	out[index] = SparkF8c12UnpackElemMetal(low_src, nibble_src, index, p.high_base);
}

kernel void spark_decode_f8c12_escapes(constant SparkF8c12Params &p [[buffer(0)]], device const uchar *encoded [[buffer(1)]],
	device ushort *out [[buffer(2)]], uint index [[thread_position_in_grid]])
{
	if ( index >= p.escape_count )
		return;
	const ulong count = (ulong)p.element_count;
	const ulong nibble_bytes = (count + 1ul) / 2ul;
	device const uchar *esc_idx_src = encoded + 32ul + count + nibble_bytes + (ulong)index * 4ul;
	device const uchar *esc_val_src = encoded + 32ul + count + nibble_bytes + (ulong)p.escape_count * 4ul + (ulong)index * 2ul;
	const uint dst = SparkF8c12ReadU32Metal(esc_idx_src);
	if ( dst >= p.element_count )
		return;
	out[dst] = SparkF8c12ReadU16Metal(esc_val_src);
}

kernel void spark_gather_f8c12_rows(constant SparkF8c12StripedParams &p [[buffer(0)]], device const uchar *encoded [[buffer(1)]],
	device const uint *row_indices [[buffer(2)]], device ushort *out [[buffer(3)]], uint out_row [[threadgroup_position_in_grid]],
	uint tid [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]])
{
	if ( out_row >= p.out_rows )
		return;
	const uint src_row = row_indices[out_row];
	if ( src_row >= p.row_count )
		return;
	device const uchar *desc_base = encoded + 32ul;
	device const uchar *rdesc = desc_base + (ulong)src_row * 16ul;
	const uint hb = SparkF8c12ReadU32Metal(rdesc + 0ul);
	const uint esc_off = SparkF8c12ReadU32Metal(rdesc + 4ul);
	const uint esc_cnt = SparkF8c12ReadU32Metal(rdesc + 8ul);
	if ( hb > 120u )
		return;
	device const uchar *low_base = desc_base + (ulong)p.row_count * 16ul;
	device const uchar *nib_base = low_base + (ulong)p.row_count * (ulong)p.row_elements;
	device const uchar *esc_idx_base = nib_base + (ulong)p.row_count * (ulong)p.row_nibble_bytes;
	device const uchar *esc_val_base = esc_idx_base + (ulong)p.total_escapes * 4ul;
	device const uchar *row_low = low_base + (ulong)src_row * (ulong)p.row_elements;
	device const uchar *row_nib = nib_base + (ulong)src_row * (ulong)p.row_nibble_bytes;
	device ushort *dst_row = out + (ulong)out_row * (ulong)p.row_elements;
	for ( uint c = tid; c < p.row_elements; c += threads )
		dst_row[c] = SparkF8c12UnpackElemMetal(row_low, row_nib, c, hb);
	threadgroup_barrier(mem_flags::mem_device);
	if ( esc_off <= p.total_escapes && esc_cnt <= p.total_escapes - esc_off )
	{
		for ( uint e = tid; e < esc_cnt; e += threads )
		{
			const uint col = SparkF8c12ReadU32Metal(esc_idx_base + (ulong)(esc_off + e) * 4ul);
			if ( col < p.row_elements )
				dst_row[col] = SparkF8c12ReadU16Metal(esc_val_base + (ulong)(esc_off + e) * 2ul);
		}
	}
}

kernel void spark_gemv_f8c12_r1(constant SparkF8c12StripedParams &p [[buffer(0)]], device const uchar *encoded [[buffer(1)]],
	device const ushort *x [[buffer(2)]], device ushort *out [[buffer(3)]], uint group [[threadgroup_position_in_grid]],
	uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]])
{
	const uint row = group * SPARK_GEMV_OUTPUTS + simd;
	if ( row >= p.row_count )
		return;
	device const uchar *desc_base = encoded + 32ul;
	device const uchar *rdesc = desc_base + (ulong)row * 16ul;
	const uint hb = SparkF8c12ReadU32Metal(rdesc + 0ul);
	const uint esc_off = SparkF8c12ReadU32Metal(rdesc + 4ul);
	const uint esc_cnt = SparkF8c12ReadU32Metal(rdesc + 8ul);
	if ( hb > 120u )
		return;
	device const uchar *low_base = desc_base + (ulong)p.row_count * 16ul;
	device const uchar *nib_base = low_base + (ulong)p.row_count * (ulong)p.row_elements;
	device const uchar *esc_idx_base = nib_base + (ulong)p.row_count * (ulong)p.row_nibble_bytes;
	device const uchar *esc_val_base = esc_idx_base + (ulong)p.total_escapes * 4ul;
	device const uchar *row_low = low_base + (ulong)row * (ulong)p.row_elements;
	device const uchar *row_nib = nib_base + (ulong)row * (ulong)p.row_nibble_bytes;
	float acc = 0.0f;
	for ( uint c = lane; c < p.row_elements; c += 32u )
	{
		const ushort wbits = SparkF8c12UnpackElemMetal(row_low, row_nib, c, hb);
		acc = fma(float(as_type<bfloat>(wbits)), float(as_type<bfloat>(x[c])), acc);
	}
	if ( esc_cnt != 0u && esc_off <= p.total_escapes && esc_cnt <= p.total_escapes - esc_off )
	{
		for ( uint e = lane; e < esc_cnt; e += 32u )
		{
			const uint col = SparkF8c12ReadU32Metal(esc_idx_base + (ulong)(esc_off + e) * 4ul);
			if ( col < p.row_elements )
			{
				const ushort base_bits = SparkF8c12UnpackElemMetal(row_low, row_nib, col, hb);
				const float base_w = float(as_type<bfloat>(base_bits));
				const ushort exact_bits = SparkF8c12ReadU16Metal(esc_val_base + (ulong)(esc_off + e) * 2ul);
				const float exact_w = float(as_type<bfloat>(exact_bits));
				acc = fma(exact_w - base_w, float(as_type<bfloat>(x[col])), acc);
			}
		}
	}
	acc = simd_sum(acc);
	if ( lane == 0u )
		out[row] = SparkMathFloatToBf16(acc);
}

kernel void spark_gemv_mxfp4_routed(constant SparkGemvParams &p [[buffer(0)]], device const ushort *x [[buffer(1)]], device const uchar *w [[buffer(2)]],
	device const uchar *scale [[buffer(3)]], device ushort *out [[buffer(4)]], device const uint *experts [[buffer(5)]],
	uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]])
{
	const uint K = p.input_dimension, N = p.output_dimension, route = group.y, first = group.x * SPARK_GEMV_OUTPUTS;
	if ( experts[route] == SPARK_ROUTE_SKIP )
	{
		if ( simd == 0u && lane < SPARK_GEMV_OUTPUTS && first + lane < N )
			out[(ulong)route * p.output_stride + first + lane] = 0u;
		return;
	}
	device const ushort *row = x + (ulong)(route / p.route_divisor) * p.input_stride;
	const ulong expert_base = (ulong)experts[route] * N;
	if ( K < 2048u )
	{
		const uint out_row = first + simd;
		if ( out_row >= N )
			return;
		const ulong neuron = expert_base + out_row;
		device const uchar *weights = w + neuron * (K / 2u);
		device const uchar *scales = scale + neuron * (K / SPARK_MXFP4_GROUP);
		float acc = 0.0f;
		for ( uint k = lane * SPARK_MXFP4_GROUP; k < K; k += 32u * SPARK_MXFP4_GROUP )
		{
			const uint4 bits = *(device const uint4 *)(weights + k / 2u);
			const float sc = SparkMathUe8m0ToFloat(scales[k / SPARK_MXFP4_GROUP]);
			device const ushort *xr = row + k;
			float4 x0, x1;
			SparkUnpack8(*(device const uint4 *)xr, x0, x1);
			float sum0 = SparkE2m1Fma8(bits.x, x0, x1, 0.0f);
			SparkUnpack8(*(device const uint4 *)(xr + 8u), x0, x1);
			sum0 = SparkE2m1Fma8(bits.y, x0, x1, sum0);
			SparkUnpack8(*(device const uint4 *)(xr + 16u), x0, x1);
			float sum1 = SparkE2m1Fma8(bits.z, x0, x1, 0.0f);
			SparkUnpack8(*(device const uint4 *)(xr + 24u), x0, x1);
			sum1 = SparkE2m1Fma8(bits.w, x0, x1, sum1);
			acc = fma(sc, sum0 + sum1, acc);
		}
		const float total = simd_sum(acc);
		if ( lane == 0u )
			out[(ulong)route * p.output_stride + out_row] = SparkMathFloatToBf16(total);
		return;
	}
	threadgroup float partial[SPARK_GEMV_SIMDS * SPARK_GEMV_OUTPUTS];
	device const uchar *wrows[SPARK_GEMV_OUTPUTS], *srows[SPARK_GEMV_OUTPUTS];
	float acc[SPARK_GEMV_OUTPUTS];
	for ( uint i = 0u; i < SPARK_GEMV_OUTPUTS; i++ )
	{
		const ulong neuron = expert_base + min(first + i, N - 1u);
		wrows[i] = w + neuron * (K / 2u);
		srows[i] = scale + neuron * (K / SPARK_MXFP4_GROUP);
		acc[i] = 0.0f;
	}
	for ( uint k = (simd * 32u + lane) * SPARK_MXFP4_GROUP; k < K; k += SPARK_GEMV_SIMDS * 32u * SPARK_MXFP4_GROUP )
	{
		device const ushort *xr = row + k;
		float4 x00, x01, x10, x11, x20, x21, x30, x31;
		SparkUnpack8(*(device const uint4 *)xr, x00, x01);
		SparkUnpack8(*(device const uint4 *)(xr + 8u), x10, x11);
		SparkUnpack8(*(device const uint4 *)(xr + 16u), x20, x21);
		SparkUnpack8(*(device const uint4 *)(xr + 24u), x30, x31);
		for ( uint i = 0u; i < SPARK_GEMV_OUTPUTS; i++ )
		{
			const uint4 bits = *(device const uint4 *)(wrows[i] + k / 2u);
			const float sc = SparkMathUe8m0ToFloat(srows[i][k / SPARK_MXFP4_GROUP]);
			const float sum0 = SparkE2m1Fma8(bits.y, x10, x11, SparkE2m1Fma8(bits.x, x00, x01, 0.0f));
			const float sum1 = SparkE2m1Fma8(bits.w, x30, x31, SparkE2m1Fma8(bits.z, x20, x21, 0.0f));
			acc[i] = fma(sc, sum0 + sum1, acc[i]);
		}
	}
	const float4 t4 = simd_sum(float4(acc[0], acc[1], acc[2], acc[3]));
	if ( lane == 0u )
	{
		partial[simd * 4u + 0u] = t4.x;
		partial[simd * 4u + 1u] = t4.y;
		partial[simd * 4u + 2u] = t4.z;
		partial[simd * 4u + 3u] = t4.w;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if ( simd != 0u || lane >= SPARK_GEMV_OUTPUTS )
		return;
	float total = partial[lane];
	for ( uint s = 1u; s < SPARK_GEMV_SIMDS; s++ )
		total += partial[s * SPARK_GEMV_OUTPUTS + lane];
	if ( first + lane < N )
		out[(ulong)route * p.output_stride + first + lane] = SparkMathFloatToBf16(total);
}

template <bool F32>
kernel void spark_gemv_routed(constant SparkGemvParams &p [[buffer(0)]], device const ushort *x [[buffer(1)]], device const ushort *w [[buffer(2)]],
	device void *out [[buffer(3)]], device const uint *experts [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
	uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]])
{
	const uint route = group.y, first = group.x * SPARK_GEMV_OUTPUTS;
	const ulong at = (ulong)route * p.output_stride;
	if ( experts[route] == SPARK_ROUTE_SKIP )
	{
		if ( simd == 0u && lane < SPARK_GEMV_OUTPUTS && first + lane < p.output_dimension )
		{
			if ( F32 )
				((device float *)out)[at + first + lane] = 0.0f;
			else
				((device ushort *)out)[at + first + lane] = 0u;
		}
		return;
	}
	device const ushort *row = x + (ulong)(route / p.route_divisor) * p.input_stride;
	device const ushort *weights = w + (ulong)experts[route] * p.output_dimension * p.input_dimension;
	device void *target = F32 ? (device void *)((device float *)out + at) : (device void *)((device ushort *)out + at);
	if ( p.input_dimension < SPARK_GEMV_SPAN )
	{
		SparkGemvSimdRow<1u, F32>(p, row, weights, target, first + simd, lane);
		return;
	}
	threadgroup float partial[SPARK_GEMV_SIMDS * SPARK_GEMV_OUTPUTS];
	SparkGemvCoopRows<1u, SPARK_GEMV_OUTPUTS, F32>(p, row, weights, target, first, lane, simd, partial);
}

template [[host_name("spark_gemv_routed")]] kernel void spark_gemv_routed<false>(constant SparkGemvParams &p [[buffer(0)]],
	device const ushort *x [[buffer(1)]], device const ushort *w [[buffer(2)]], device void *out [[buffer(3)]], device const uint *experts [[buffer(4)]],
	uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]);
template [[host_name("spark_gemv_routed_f32")]] kernel void spark_gemv_routed<true>(constant SparkGemvParams &p [[buffer(0)]],
	device const ushort *x [[buffer(1)]], device const ushort *w [[buffer(2)]], device void *out [[buffer(3)]], device const uint *experts [[buffer(4)]],
	uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]);

#define SPARK_GEMV_INSTANCE(rows, f32, name) \
	template [[host_name(name)]] kernel void spark_gemv<rows, SPARK_GEMV_ROW_OUTPUTS(rows), f32>(constant SparkGemvParams &p [[buffer(0)]], \
		device const ushort *x [[buffer(1)]], device const ushort *w [[buffer(2)]], device void *out [[buffer(3)]], \
		uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]);

SPARK_GEMV_INSTANCE(1u, false, "spark_gemv_r1")
SPARK_GEMV_INSTANCE(2u, false, "spark_gemv_r2")
SPARK_GEMV_INSTANCE(4u, false, "spark_gemv_r4")
SPARK_GEMV_INSTANCE(8u, false, "spark_gemv_r8")
SPARK_GEMV_INSTANCE(1u, true, "spark_gemv_f32_r1")
SPARK_GEMV_INSTANCE(2u, true, "spark_gemv_f32_r2")
SPARK_GEMV_INSTANCE(4u, true, "spark_gemv_f32_r4")
SPARK_GEMV_INSTANCE(8u, true, "spark_gemv_f32_r8")

#define SPARK_GEMV_FP8_INSTANCE(rows, mx, name) \
	template [[host_name(name)]] kernel void spark_gemv_fp8<rows, SPARK_GEMV_ROW_OUTPUTS(rows), mx>(constant SparkGemvParams &p [[buffer(0)]], \
		device const ushort *x [[buffer(1)]], device const uchar *w [[buffer(2)]], device const uchar *scale [[buffer(3)]], device ushort *out [[buffer(4)]], \
		uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]);

SPARK_GEMV_FP8_INSTANCE(1u, false, "spark_gemv_fp8_r1")
SPARK_GEMV_FP8_INSTANCE(2u, false, "spark_gemv_fp8_r2")
SPARK_GEMV_FP8_INSTANCE(4u, false, "spark_gemv_fp8_r4")
SPARK_GEMV_FP8_INSTANCE(8u, false, "spark_gemv_fp8_r8")
SPARK_GEMV_FP8_INSTANCE(1u, true, "spark_gemv_mxfp8_r1")
SPARK_GEMV_FP8_INSTANCE(2u, true, "spark_gemv_mxfp8_r2")
SPARK_GEMV_FP8_INSTANCE(4u, true, "spark_gemv_mxfp8_r4")
SPARK_GEMV_FP8_INSTANCE(8u, true, "spark_gemv_mxfp8_r8")

kernel void spark_gemv_nvfp4_routed(constant SparkGemvParams &p [[buffer(0)]], device const ushort *x [[buffer(1)]], device const uchar *w [[buffer(2)]],
	device const uchar *scale [[buffer(3)]], device const float *global_scale [[buffer(4)]], device ushort *out [[buffer(5)]],
	device const uint *experts [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
	uint simd [[simdgroup_index_in_threadgroup]], uint simds [[simdgroups_per_threadgroup]])
{
	const uint K = p.input_dimension, N = p.output_dimension, route = group.y, chunks = K / SPARK_NVFP4_CHUNK;
	const uint lanes = SPARK_NVFP4_LANES(chunks), sub = lane % lanes;
	const uint neuron = (group.x * simds + simd) * (32u / lanes) + lane / lanes;
	if ( experts[route] == SPARK_ROUTE_SKIP )
	{
		if ( sub == 0u && neuron < N )
			out[(ulong)route * p.output_stride + neuron] = 0u;
		return;
	}
	const ulong expert = experts[route], at = expert * N + min(neuron, N - 1u);
	device const ushort *row = x + (ulong)(route / p.route_divisor) * p.input_stride;
	device const uint4 *weights = (device const uint4 *)(w + at * (K / 2u));
	device const ushort *scales = (device const ushort *)(scale + at * (K / SPARK_NVFP4_GROUP));
	const float global = global_scale[expert];
	float acc = 0.0f;
	for ( uint c = sub; c < chunks; c += lanes )
	{
		const uint4 bits = weights[c];
		const ushort sc_pair = scales[c];
		device const uint4 *xr = (device const uint4 *)(row + c * SPARK_NVFP4_CHUNK);
		const uint4 bx0 = xr[0], bx1 = xr[1], bx2 = xr[2], bx3 = xr[3];
		float4 x0, x1;
		SparkUnpack8(bx0, x0, x1);
		float low = SparkE2m1Fma8(bits.x, x0, x1, 0.0f);
		SparkUnpack8(bx1, x0, x1);
		low = SparkE2m1Fma8(bits.y, x0, x1, low);
		SparkUnpack8(bx2, x0, x1);
		float high = SparkE2m1Fma8(bits.z, x0, x1, 0.0f);
		SparkUnpack8(bx3, x0, x1);
		high = SparkE2m1Fma8(bits.w, x0, x1, high);
		const float low_scale = SparkMathUe4m3ToFloat(uchar(sc_pair & 0xffu)) * global;
		const float high_scale = SparkMathUe4m3ToFloat(uchar(sc_pair >> 8u)) * global;
		acc = fma(high_scale, high, fma(low_scale, low, acc));
	}
	for ( uint step = lanes / 2u; step > 0u; step >>= 1u )
		acc += simd_shuffle_xor(acc, step);
	if ( sub == 0u && neuron < N )
		out[(ulong)route * p.output_stride + neuron] = SparkMathFloatToBf16(acc);
}
