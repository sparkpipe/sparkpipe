#ifndef SPARKPIPE_INFERENCE_KERNELS_KERNEL_MATH_H
#define SPARKPIPE_INFERENCE_KERNELS_KERNEL_MATH_H

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#define SPARK_MATH_FN static inline
typedef ulong SparkMathU64;
typedef uint SparkMathU32;
typedef ushort SparkMathU16;
typedef uchar SparkMathU8;
#define SPARK_MATH_U64(literal) literal##ul
#define SPARK_MATH_AS_FLOAT(bits) as_type<float>(bits)
#define SPARK_MATH_AS_BITS(value) as_type<uint>(value)
#define SPARK_MATH_EXP(x) metal::exp(x)
#define SPARK_MATH_EXP_FAST(x) metal::exp(x)
#define SPARK_MATH_LOG(x) metal::log(x)
#define SPARK_MATH_LOG_FAST(x) metal::log(x)
#define SPARK_MATH_COS_FAST(x) metal::cos(x)
#define SPARK_MATH_SIN_FAST(x) metal::sin(x)
static inline float SparkMetalTanh(float x)
{
	if ( x > 20.0f )
		return 1.0f;
	return x < -20.0f ? -1.0f : metal::tanh(x);
}
#define SPARK_MATH_TANH(x) SparkMetalTanh(x)
#define SPARK_MATH_LDEXP(x, e) metal::ldexp(x, e)
#define SPARK_MATH_SQRT(x) metal::sqrt(x)
#define SPARK_MATH_RSQRT(x) metal::rsqrt(x)
#define SPARK_MATH_FABS(x) metal::fabs(x)
#define SPARK_MATH_FMAX(a, b) metal::fmax(a, b)
#define SPARK_MATH_FMIN(a, b) metal::fmin(a, b)
#define SPARK_MATH_RINT(x) metal::rint(x)
#define SPARK_MATH_COPYSIGN(x, y) metal::copysign(x, y)
#else
#include <math.h>
#include <stdint.h>
#include <string.h>
#define SPARK_MATH_FN static inline
typedef uint64_t SparkMathU64;
typedef uint32_t SparkMathU32;
typedef uint16_t SparkMathU16;
typedef uint8_t SparkMathU8;
#define SPARK_MATH_U64(literal) literal##ull
static inline float SparkMathBitsToFloat(uint32_t bits)
{
	float value;
	memcpy(&value, &bits, sizeof(value));
	return value;
}
static inline uint32_t SparkMathFloatToBits(float value)
{
	uint32_t bits;
	memcpy(&bits, &value, sizeof(bits));
	return bits;
}
static inline float SparkMathRsqrt(float value)
{
	return 1.0f / sqrtf(value);
}
#define SPARK_MATH_AS_FLOAT(bits) SparkMathBitsToFloat(bits)
#define SPARK_MATH_AS_BITS(value) SparkMathFloatToBits(value)
#define SPARK_MATH_EXP(x) expf(x)
#define SPARK_MATH_EXP_FAST(x) expf(x)
#define SPARK_MATH_LOG(x) logf(x)
#define SPARK_MATH_LOG_FAST(x) logf(x)
#define SPARK_MATH_COS_FAST(x) cosf(x)
#define SPARK_MATH_SIN_FAST(x) sinf(x)
#define SPARK_MATH_TANH(x) tanhf(x)
#define SPARK_MATH_LDEXP(x, e) ldexpf(x, e)
#define SPARK_MATH_SQRT(x) sqrtf(x)
#define SPARK_MATH_RSQRT(x) SparkMathRsqrt(x)
#define SPARK_MATH_FABS(x) fabsf(x)
#define SPARK_MATH_FMAX(a, b) fmaxf(a, b)
#define SPARK_MATH_FMIN(a, b) fminf(a, b)
#define SPARK_MATH_RINT(x) rintf(x)
#define SPARK_MATH_COPYSIGN(x, y) copysignf(x, y)
#endif

SPARK_MATH_FN float SmBf16Float(SparkMathU16 bits)
{
	return SPARK_MATH_AS_FLOAT((SparkMathU32)bits << 16u);
}
#define SparkMathBf16ToFloat SmBf16Float

SPARK_MATH_FN SparkMathU16 SmFloatBf16(float value)
{
	const SparkMathU32 bits = SPARK_MATH_AS_BITS(value);
	if ( (bits & 0x7fffffffu) > 0x7f800000u )
		return (SparkMathU16)0x7fffu;
	return (SparkMathU16)((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}
#define SparkMathFloatToBf16 SmFloatBf16

SPARK_MATH_FN float SparkMathRoundBf16(float value)
{
	return SmBf16Float(SmFloatBf16(value));
}

SPARK_MATH_FN float SparkMathRmsScale(float total, float count, float epsilon)
{
	return SPARK_MATH_RSQRT(total / count + epsilon);
}

SPARK_MATH_FN float SparkMathLayerNormInverse(float total, float total_squared, float count, float epsilon)
{
	const float mean = total / count;
	return SPARK_MATH_RSQRT(SPARK_MATH_FMAX((total_squared / count) - (mean * mean), 0.0f) + epsilon);
}

SPARK_MATH_FN float SparkMathLayerNormValue(float value, float mean, float inverse, float weight, float bias)
{
	return ((value - mean) * inverse * weight) + bias;
}

SPARK_MATH_FN SparkMathU32 SparkMathTopkKey(float value)
{
	const SparkMathU32 bits = SPARK_MATH_AS_BITS(value);
	return bits ^ ((bits >> 31u) != 0u ? 0xffffffffu : 0x80000000u);
}

SPARK_MATH_FN float SparkMathResidualSum(float hidden, float branch)
{
	return SparkMathRoundBf16(hidden + branch);
}

SPARK_MATH_FN float SparkMathNormGainRounded(float normed, float gain)
{
	return SparkMathRoundBf16(normed) * gain;
}

SPARK_MATH_FN float SmRmsGateOnce(float value, float scale, float gain, float activation)
{
	return value * scale * gain * activation;
}
#define SparkMathRmsNormGateOnce SmRmsGateOnce

SPARK_MATH_FN float SparkMathAttentionValueWeight(float weight)
{
	return SparkMathRoundBf16(weight);
}

#define SPARK_MATH_FLASH_KEY_TILE 64u

SPARK_MATH_FN SparkMathU32 SparkMathFlashTiles(SparkMathU32 begin, SparkMathU32 end)
{
	if ( end <= begin )
		return 0u;
	return (end - 1u) / SPARK_MATH_FLASH_KEY_TILE - begin / SPARK_MATH_FLASH_KEY_TILE + 1u;
}

SPARK_MATH_FN SparkMathU32 SparkMathFlashTile(SparkMathU32 end, SparkMathU32 step)
{
	return ((end - 1u) / SPARK_MATH_FLASH_KEY_TILE - step) * SPARK_MATH_FLASH_KEY_TILE;
}

SPARK_MATH_FN float SparkMathScaledSigmoid(float scale, float value)
{
	return scale / (1.0f + SPARK_MATH_EXP(-value));
}

SPARK_MATH_FN float SparkMathScaledSigmoidFast(float scale, float value)
{
	return scale / (1.0f + SPARK_MATH_EXP_FAST(-value));
}

SPARK_MATH_FN float SparkMathSigmoid(float value)
{
	return SparkMathScaledSigmoid(1.0f, value);
}

SPARK_MATH_FN float SparkMathSigmoidFast(float value)
{
	return SparkMathScaledSigmoidFast(1.0f, value);
}

SPARK_MATH_FN float SparkMathSilu(float value)
{
	return SparkMathScaledSigmoid(value, value);
}

SPARK_MATH_FN float SparkMathSiluFast(float value)
{
	return SparkMathScaledSigmoidFast(value, value);
}

SPARK_MATH_FN float SparkMathSwishFast(float value)
{
	return value * SparkMathSigmoidFast(value);
}

SPARK_MATH_FN float SparkMathRopeCos(float angle, float scale)
{
	return SPARK_MATH_COS_FAST(angle) * scale;
}

SPARK_MATH_FN float SparkMathRopeSin(float angle, float scale)
{
	return SPARK_MATH_SIN_FAST(angle) * scale;
}

SPARK_MATH_FN float SparkMathRopeLow(float low, float high, float cosine, float sine)
{
	return (low * cosine) - (high * sine);
}

SPARK_MATH_FN float SparkMathRopeHigh(float low, float high, float cosine, float sine)
{
	return (low * sine) + (high * cosine);
}

SPARK_MATH_FN float SparkMathRopeRoundedTerm(float own, float partner, float cosine, float sine)
{
	const float a = SparkMathRoundBf16(own * SparkMathRoundBf16(cosine));
	const float b = SparkMathRoundBf16(partner * SparkMathRoundBf16(sine));
	return SparkMathRoundBf16(a + b);
}

SPARK_MATH_FN float SparkMathLog1p(float value)
{
#if defined(__METAL_VERSION__)
	const float shifted = 1.0f + value;
	return shifted == 1.0f ? value : metal::log(shifted) * (value / (shifted - 1.0f));
#else
	return log1pf(value);
#endif
}

SPARK_MATH_FN float SparkMathSoftplus(float value)
{
	return value > 20.0f ? value : SparkMathLog1p(SPARK_MATH_EXP(value));
}

SPARK_MATH_FN float SparkMathSoftplusGate(float logit)
{
	return SparkMathRoundBf16(SparkMathSoftplus(logit));
}

SPARK_MATH_FN float SparkMathGatedDeltaDecay(float log_scale, float shifted)
{
	return SPARK_MATH_EXP(-SPARK_MATH_EXP(log_scale) * SparkMathSoftplus(shifted));
}

SPARK_MATH_FN float SparkMathBoundedDecay(float logit, float bias, float log_scale, float minimum_log_decay)
{
	const float inner = SPARK_MATH_EXP_FAST(log_scale) * (logit + bias);
	return SPARK_MATH_EXP_FAST(minimum_log_decay * SparkMathSigmoidFast(inner));
}

SPARK_MATH_FN float SparkMathClampedGlu(float activated, float up, float limit)
{
	return SPARK_MATH_FMIN(activated, limit) * SPARK_MATH_FMIN(SPARK_MATH_FMAX(up, -limit), limit);
}

SPARK_MATH_FN float SparkMathGateLimitedGlu(float gate, float up, float limit)
{
	return SparkMathSilu(SPARK_MATH_FMIN(gate, limit)) * SPARK_MATH_FMIN(SPARK_MATH_FMAX(up, -limit), limit);
}

SPARK_MATH_FN float SparkMathGeluTanh(float value)
{
	const float c = value * value * value;
	return 0.5f * value * (1.0f + SPARK_MATH_TANH(0.7978845608028654f * (value + 0.044715f * c)));
}

SPARK_MATH_FN float SmGeluScaleFirst(float value)
{
	const float t = 0.7978845608028654f * (value + 0.044715f * value * value * value);
	return 0.5f * value * (1.0f + SPARK_MATH_TANH(t));
}
#define SparkMathGeluTanhScaleFirst SmGeluScaleFirst

SPARK_MATH_FN float SparkMathSitu(float gate, float up, float beta, float linear_beta)
{
	const float g = beta * SPARK_MATH_TANH(gate / beta) * SparkMathSigmoidFast(gate);
	const float u = linear_beta > 0.0f ? linear_beta * SPARK_MATH_TANH(up / linear_beta) : up;
	return g * u;
}

SPARK_MATH_FN float SparkMathSoftcap(float value, float cap)
{
	return cap * SPARK_MATH_TANH(value / cap);
}

SPARK_MATH_FN float SparkMathHyperGate(float value, float divisor)
{
	const float s = SparkMathRoundBf16(value / divisor);
	return s * SparkMathSigmoid(s);
}

SPARK_MATH_FN float SparkMathHyperMixGate(float up)
{
	return SparkMathRoundBf16(SparkMathSigmoid(up));
}

SPARK_MATH_FN float SparkMathHyperMixTerm(float gate, float normed)
{
	return SparkMathRoundBf16(gate * normed);
}

SPARK_MATH_FN float SparkMathHyperInjectWeight(float logit, float streams)
{
	const float sig = SparkMathSigmoid(SparkMathRoundBf16(logit / streams));
	return SparkMathRoundBf16(2.0f * SparkMathRoundBf16(sig));
}

SPARK_MATH_FN float SparkMathHyperInjected(float output, float weight)
{
	return SparkMathRoundBf16(output * weight);
}

SPARK_MATH_FN float SparkMathHyperKeyGate(float total, SparkMathU32 width)
{
	const float score = SparkMathRoundBf16(SparkMathRoundBf16(total) / SPARK_MATH_SQRT((float)width));
	const float mag = SparkMathRoundBf16(SPARK_MATH_SQRT(SPARK_MATH_FMAX(SPARK_MATH_FABS(score), 1e-6f)));
	const float pos = score > 0.0f ? mag : 0.0f;
	return SparkMathRoundBf16(SparkMathSigmoid(score < 0.0f ? -mag : pos));
}

SPARK_MATH_FN float SparkMathHyperAddend(float gated, float conv)
{
	return SparkMathRoundBf16(gated + conv);
}

SPARK_MATH_FN float SmFpByteFloat(SparkMathU32 value)
{
	const SparkMathU32 sign = (value & 0x80u) << 24u;
	const SparkMathU32 exponent = (value >> 3u) & 15u;
	const SparkMathU32 mantissa = value & 7u;
	if ( (value & 0x7fu) == 0x7fu )
		return SPARK_MATH_AS_FLOAT(sign | 0x7fc00000u);
	if ( exponent == 0u )
		return SPARK_MATH_AS_FLOAT(sign | SPARK_MATH_AS_BITS((float)mantissa * 0.001953125f));
	return SPARK_MATH_AS_FLOAT(sign | ((exponent + 120u) << 23u) | (mantissa << 20u));
}
#define SparkMathE4m3ToFloat SmFpByteFloat

SPARK_MATH_FN float SmFpNibFloat(SparkMathU32 nibble)
{
	const SparkMathU32 exponent = (nibble >> 1u) & 3u;
	const SparkMathU32 sign = (nibble & 8u) << 28u;
	const SparkMathU32 sub = (nibble & 1u) != 0u ? 0x3f000000u : 0u;
	const SparkMathU32 mag = exponent != 0u ? (((exponent + 126u) << 23u) | ((nibble & 1u) << 22u)) : sub;
	return SPARK_MATH_AS_FLOAT(sign | mag);
}
#define SparkMathE2m1ToFloat SmFpNibFloat

SPARK_MATH_FN float SmExpScaleFloat(SparkMathU8 value)
{
	if ( value == 0u )
		return SPARK_MATH_AS_FLOAT(0x00400000u);
	return SPARK_MATH_AS_FLOAT(value == 0xffu ? 0x7fffffffu : ((SparkMathU32)value << 23u));
}
#define SparkMathUe8m0ToFloat SmExpScaleFloat

SPARK_MATH_FN float SmUfpFloat(SparkMathU8 value)
{
	const SparkMathU32 bits = (SparkMathU32)value & 0x7fu;
	const SparkMathU32 biased = bits >> 3u;
	const SparkMathU32 mantissa = bits & 7u;
	if ( biased == 0u )
		return (float)mantissa * 0.001953125f;
	if ( bits == 0x7fu )
		return 448.0f;
	return SPARK_MATH_AS_FLOAT(((biased + 120u) << 23u) | (mantissa << 20u));
}
#define SparkMathUe4m3ToFloat SmUfpFloat

SPARK_MATH_FN float SparkMathSqrtSoftplus(float value)
{
	const float sp = SparkMathSoftplus(value);
	return SPARK_MATH_SQRT(sp > 0.0f ? sp : 0.0f);
}

SPARK_MATH_FN float SparkMathNormDot(
	float dot, float left_square, float right_square, SparkMathU32 dimension, float epsilon)
{
	const float fd = (float)dimension;
	const float r0 = 1.0f / SPARK_MATH_SQRT(left_square / fd + epsilon);
	const float r1 = 1.0f / SPARK_MATH_SQRT(right_square / fd + epsilon);
	return dot * (r0 * r1) * (1.0f / SPARK_MATH_SQRT(fd));
}

SPARK_MATH_FN float SparkMathSqrtGate(float scaled, float floor)
{
	const float mag = SPARK_MATH_SQRT(SPARK_MATH_FMAX(SPARK_MATH_FABS(scaled), floor));
	return SparkMathSigmoid(SPARK_MATH_COPYSIGN(mag, scaled));
}

#define SparkMathSignedSqrtGate(dt_, ls_, rs_, dm_, ep_, fl_) \
	SparkMathSqrtGate(SparkMathNormDot((dt_), (ls_), (rs_), (dm_), (ep_)), (fl_))

SPARK_MATH_FN float SparkMathSoftmaxPool2(float first, float first_score, float second, float second_score)
{
	const float top = SPARK_MATH_FMAX(first_score, second_score);
	const float e0 = SPARK_MATH_EXP(first_score - top);
	const float e1 = SPARK_MATH_EXP(second_score - top);
	return (first * e0 + second * e1) / (e0 + e1);
}

SPARK_MATH_FN float SmPowCeilScale(float amax, float inverse_max)
{
	const SparkMathU32 bits = SPARK_MATH_AS_BITS(amax * inverse_max);
	const int32_t exponent = (int32_t)((bits >> 23u) & 0xffu) - 127 + ((bits & 0x7fffffu) != 0u ? 1 : 0);
	return SPARK_MATH_AS_FLOAT((SparkMathU32)(exponent + 127) << 23u);
}
#define SparkMathPow2CeilScale SmPowCeilScale

SPARK_MATH_FN float SparkMathRoundMinifloat(
	float value, int32_t mantissa_bits, int32_t minimum_exponent, float maximum)
{
	int32_t exponent = (int32_t)((SPARK_MATH_AS_BITS(value) >> 23u) & 0xffu) - 127;
	exponent = exponent < minimum_exponent ? minimum_exponent : exponent;
	const float step = SPARK_MATH_AS_FLOAT((SparkMathU32)(exponent - mantissa_bits + 127) << 23u);
	const float inverse = SPARK_MATH_AS_FLOAT((SparkMathU32)(mantissa_bits - exponent + 127) << 23u);
	return SPARK_MATH_FMIN(SPARK_MATH_FMAX(SPARK_MATH_RINT(value * inverse) * step, -maximum), maximum);
}

SPARK_MATH_FN float SmRoundFpByte(float value)
{
	return SparkMathRoundMinifloat(value, 3, -6, 448.0f);
}
#define SparkMathRoundE4m3 SmRoundFpByte

SPARK_MATH_FN float SmRoundFpNib(float value)
{
	return SparkMathRoundMinifloat(value, 1, 0, 6.0f);
}
#define SparkMathRoundE2m1 SmRoundFpNib

SPARK_MATH_FN float SmByteQdqScale(float amax)
{
	return SmPowCeilScale(SPARK_MATH_FMAX(amax, 1e-4f), 1.0f / 448.0f);
}
#define SparkMathFp8QdqScale SmByteQdqScale

SPARK_MATH_FN float SparkMathFp8Qdq(float value, float scale)
{
	return SmRoundFpByte(SPARK_MATH_FMIN(SPARK_MATH_FMAX(value / scale, -448.0f), 448.0f)) * scale;
}

SPARK_MATH_FN float SmNibQdqScale(float amax)
{
	return SmRoundFpByte(SPARK_MATH_FMAX(amax, 6.0f * 0.001953125f) / 6.0f);
}
#define SparkMathFp4QdqScale SmNibQdqScale

SPARK_MATH_FN float SmNibPowScale(float amax)
{
	return SmPowCeilScale(SPARK_MATH_FMAX(amax, 6.0f * 1.1754943508222875e-38f), 1.0f / 6.0f);
}
#define SparkMathFp4Pow2QdqScale SmNibPowScale

SPARK_MATH_FN float SparkMathFp4Qdq(float value, float scale)
{
	return SmRoundFpNib(SPARK_MATH_FMIN(SPARK_MATH_FMAX(value / scale, -6.0f), 6.0f)) * scale;
}

SPARK_MATH_FN float SparkMathClamp(float value, float limit)
{
	return SPARK_MATH_FMIN(SPARK_MATH_FMAX(value, -limit), limit);
}

SPARK_MATH_FN float SparkMathPolyHigh(float gate, float d2, float d3, float w0, float w1)
{
	return w0 * (gate * gate * gate / d3) + w1 * (gate * gate / d2);
}

SPARK_MATH_FN float SparkMathPolyTail(float gate, float high, float d1, float w2, float bias)
{
	return high + w2 * (gate / d1) + bias;
}

#define SparkMathPolyNorm(g_, d1_, d2_, d3_, w0_, w1_, w2_, b_) \
	SparkMathPolyTail((g_), SparkMathPolyHigh((g_), (d2_), (d3_), (w0_), (w1_)), (d1_), (w2_), (b_))

SPARK_MATH_FN float SparkMathDifferentialCombine(float signal, float noise, float lambda)
{
	const float lam = SparkMathRoundBf16(SparkMathSigmoid(lambda));
	return SparkMathRoundBf16(signal - SparkMathRoundBf16(lam * noise));
}

SPARK_MATH_FN float SparkMathDifferentialGate(float signal, float noise, float lambda, float gate)
{
	return SparkMathDifferentialCombine(signal, noise, lambda) * SparkMathRoundBf16(SparkMathSigmoid(gate));
}

#define SPARK_MATH_SAMPLE_MASS_ONE 4294967296.0f
#define SPARK_MATH_SAMPLE_MASS_FLOOR (-30.0f)
#define SPARK_MATH_GUMBEL_UNIFORM_BITS 23u

SPARK_MATH_FN SparkMathU32 SparkMathSampleOrdered(float value)
{
	if ( value != value )
		return 0u;
	const SparkMathU32 bits = SPARK_MATH_AS_BITS(value);
	return bits ^ ((bits & 0x80000000u) != 0u ? 0xffffffffu : 0x80000000u);
}

SPARK_MATH_FN SparkMathU64 SparkMathSampleKey(float value, SparkMathU32 token)
{
	return ((SparkMathU64)SparkMathSampleOrdered(value) << 32u) | (SparkMathU64)(0xffffffffu - token);
}

SPARK_MATH_FN SparkMathU32 SparkMathSampleKeyToken(SparkMathU64 key)
{
	return 0xffffffffu - (SparkMathU32)key;
}

SPARK_MATH_FN SparkMathU64 SparkMathSampleMass(float logit, float maximum, float inverse_temperature)
{
	const float s = (logit - maximum) * inverse_temperature;
	if ( s < SPARK_MATH_SAMPLE_MASS_FLOOR )
		return 0u;
	return (SparkMathU64)(SPARK_MATH_EXP(s) * SPARK_MATH_SAMPLE_MASS_ONE);
}

SPARK_MATH_FN SparkMathU64 SparkMathSplitMix64(SparkMathU64 value)
{
	value += SPARK_MATH_U64(0x9e3779b97f4a7c15);
	value = (value ^ (value >> 30u)) * SPARK_MATH_U64(0xbf58476d1ce4e5b9);
	value = (value ^ (value >> 27u)) * SPARK_MATH_U64(0x94d049bb133111eb);
	return value ^ (value >> 31u);
}

SPARK_MATH_FN float SparkMathGumbelNoise(SparkMathU64 seed, SparkMathU32 position, SparkMathU32 token)
{
	const SparkMathU64 mixed = SparkMathSplitMix64(((SparkMathU64)position << 32u) | token);
	const SparkMathU64 bits = SparkMathSplitMix64(seed ^ mixed);
	const SparkMathU32 top = (SparkMathU32)(bits >> (64u - SPARK_MATH_GUMBEL_UNIFORM_BITS));
	const float uniform = ((float)top + 0.5f) / (float)(1u << SPARK_MATH_GUMBEL_UNIFORM_BITS);
	return -SPARK_MATH_LOG(-SPARK_MATH_LOG(uniform));
}

#endif
