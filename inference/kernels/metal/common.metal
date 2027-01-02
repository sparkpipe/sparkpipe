#include <metal_stdlib>
#include "inference/kernels/metal/kernel_params.h"
#include "inference/kernels/kernel_math.h"

using namespace metal;

static inline float4 SparkBf16x4(ushort4 bits)
{
	return float4(as_type<bfloat4>(bits));
}

static inline float4 SparkUnpack4(uint2 bits)
{
	return float4(as_type<bfloat4>(bits));
}

static inline void SparkUnpack8(uint4 bits, thread float4 &low, thread float4 &high)
{
	low = float4(as_type<bfloat4>(bits.xy));
	high = float4(as_type<bfloat4>(bits.zw));
}

static inline uint SparkPack2(float a, float b)
{
	return uint(SparkMathFloatToBf16(a)) | (uint(SparkMathFloatToBf16(b)) << 16u);
}

static inline uint2 SparkPack4(float4 v)
{
	return uint2(SparkPack2(v.x, v.y), SparkPack2(v.z, v.w));
}

static inline uint4 SparkPack8(float4 low, float4 high)
{
	return uint4(SparkPack2(low.x, low.y), SparkPack2(low.z, low.w), SparkPack2(high.x, high.y), SparkPack2(high.z, high.w));
}

static inline float4 SparkRoundBf16x4(float4 v)
{
	return float4(SparkMathRoundBf16(v.x), SparkMathRoundBf16(v.y), SparkMathRoundBf16(v.z), SparkMathRoundBf16(v.w));
}

static inline float4 SparkResidualSum4(float4 x, float4 a)
{
	return SparkRoundBf16x4(x + a);
}

static inline float4 SparkNormGainRounded4(float4 v, float4 w)
{
	return SparkRoundBf16x4(v) * w;
}

static inline ulong SparkSimdShuffleXorU64(ulong value, ushort mask)
{
	const uint2 bits = as_type<uint2>(value);
	return as_type<ulong>(uint2(simd_shuffle_xor(bits.x, mask), simd_shuffle_xor(bits.y, mask)));
}

static inline ulong SparkSimdMaxU64(ulong value)
{
	for ( ushort mask = 16u; mask > 0u; mask >>= 1u )
	{
		const ulong other = SparkSimdShuffleXorU64(value, mask);
		value = other > value ? other : value;
	}
	return value;
}

static inline ulong SparkSimdSumU64(ulong value)
{
	for ( ushort mask = 16u; mask > 0u; mask >>= 1u )
		value += SparkSimdShuffleXorU64(value, mask);
	return value;
}

template <typename T>
static inline T SparkGroupSum(T value, threadgroup T *scratch, uint lane, uint simd, uint simds)
{
	value = simd_sum(value);
	if ( lane == 0u )
		scratch[simd] = value;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	T total = lane < simds ? scratch[lane] : T(0.0f);
	total = simd_sum(total);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return total;
}

static inline float SparkGroupMax(float value, threadgroup float *scratch, uint lane, uint simd, uint simds)
{
	value = simd_max(value);
	if ( lane == 0u )
		scratch[simd] = value;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	float total = lane < simds ? scratch[lane] : -INFINITY;
	total = simd_max(total);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return total;
}

static inline ulong SparkGroupMaxU64(ulong value, threadgroup ulong *scratch, uint lane, uint simd, uint simds)
{
	value = SparkSimdMaxU64(value);
	if ( lane == 0u )
		scratch[simd] = value;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const ulong total = SparkSimdMaxU64(lane < simds ? scratch[lane] : 0ul);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return total;
}

static inline ulong SparkGroupSumU64(ulong value, threadgroup ulong *scratch, uint lane, uint simd, uint simds)
{
	value = SparkSimdSumU64(value);
	if ( lane == 0u )
		scratch[simd] = value;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const ulong total = SparkSimdSumU64(lane < simds ? scratch[lane] : 0ul);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return total;
}

template <bool MX>
static inline float SparkFp8Block(constant SparkGemvParams &p, device const uchar *scale, ulong row, uint k)
{
	return(MX ? SparkMathUe8m0ToFloat(scale[row * p.scale_stride + k / SPARK_MXFP8_GROUP]) :
		((device const float *)scale)[row * p.scale_stride + k / SPARK_FP8_SCALE_K]);
}

static constant ushort kSparkE4m3SubBf16[8] = {
	0x0000u, 0x3b00u, 0x3b80u, 0x3bc0u, 0x3c00u, 0x3c20u, 0x3c40u, 0x3c60u
};

static inline uint SparkE4m3Bf16(uint b)
{
	const uint m = b & 0x7fu;
	if ( m == 0x7fu )
		return 0x7fffu;
	const uint s = (b & 0x80u) << 8u;
	return s | (m < 8u ? uint(kSparkE4m3SubBf16[m]) : ((m + 0x3c0u) << 4u));
}

static inline uint2 SparkFp8Bf16Word(uint word)
{
	return uint2(SparkE4m3Bf16(word & 0xffu) | (SparkE4m3Bf16((word >> 8u) & 0xffu) << 16u),
			SparkE4m3Bf16((word >> 16u) & 0xffu) | (SparkE4m3Bf16(word >> 24u) << 16u));
}

static inline float SparkE4m3Float(uint b)
{
	const uint bits = (b & 0x7fu) == 0x7fu ? (((b & 0x80u) << 24u) | 0x7fc00000u) : (SparkE4m3Bf16(b) << 16u);
	return as_type<float>(bits);
}

static inline float4 SparkFp8Word(uint word)
{
	return float4(SparkE4m3Float(word & 0xffu), SparkE4m3Float((word >> 8u) & 0xffu),
			SparkE4m3Float((word >> 16u) & 0xffu), SparkE4m3Float(word >> 24u));
}
