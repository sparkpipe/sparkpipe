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

static inline float SparkGroupSum(float value, threadgroup float *scratch, uint lane, uint simd, uint simds)
{
	value = simd_sum(value);
	if ( lane == 0u )
		scratch[simd] = value;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	float total = lane < simds ? scratch[lane] : 0.0f;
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

template <bool MX>
static inline float SparkFp8Block(constant SparkGemvParams &p, device const uchar *scale, ulong row, uint k)
{
	return(MX ? SparkMathUe8m0ToFloat(scale[row * p.scale_stride + k / SPARK_MXFP8_GROUP]) :
		((device const float *)scale)[row * p.scale_stride + k / SPARK_FP8_SCALE_K]);
}

union SparkF32BitsMetal
{
	float value;
	uint raw;
	struct
	{
		uint mantissa : 23;
		uint exponent : 8;
		uint sign : 1;
	} fields;
};

union SparkKeyIndex64Metal
{
	ulong raw;
	struct
	{
		uint inv_idx;
		uint ord_key;
	} fields;
};

static inline uint SparkF32ToOrderedMetal(float value)
{
	SparkF32BitsMetal bits;
	bits.value = value;
	if ( bits.fields.exponent == 0xFFu && bits.fields.mantissa != 0u )
		return 1u;
	if ( bits.fields.exponent == 0u && bits.fields.mantissa == 0u )
		bits.fields.sign = 0u;
	if ( bits.fields.sign != 0u )
		return ~bits.raw;
	bits.fields.sign = 1u;
	return bits.raw;
}

static inline ulong SparkPackScoreIndex64(float value, uint index)
{
	SparkKeyIndex64Metal packed;
	packed.fields.ord_key = SparkF32ToOrderedMetal(value);
	packed.fields.inv_idx = 0xFFFFFFFFu - index;
	return packed.raw;
}

static inline uint SparkUnpackIndex64(ulong packed_raw)
{
	SparkKeyIndex64Metal packed;
	packed.raw = packed_raw;
	return 0xFFFFFFFFu - packed.fields.inv_idx;
}

static inline ulong SparkSimdMaxU64(ulong value)
{
	for ( uint offset = 16u; offset > 0u; offset /= 2u )
	{
		const ulong other = simd_shuffle_xor(value, offset);
		if ( other > value )
			value = other;
	}
	return value;
}

static inline ulong SparkSimdSumU64(ulong value)
{
	for ( uint offset = 16u; offset > 0u; offset /= 2u )
		value += simd_shuffle_xor(value, offset);
	return value;
}

static inline bool SparkBitsetTest(threadgroup const uint *words, uint index)
{
	return (words[index / 32u] & (1u << (index % 32u))) != 0u;
}

static inline void SparkBitsetSet(threadgroup uint *words, uint index)
{
	words[index / 32u] |= (1u << (index % 32u));
}
