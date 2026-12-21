#include "inference/kernels/metal/common.metal"

static_assert(SPARK_SAMPLE_THREADS <= 32u * 32u, "one reduction slot per simdgroup");

#define SPARK_SAMPLE_DIGIT_BITS 8u
#define SPARK_SAMPLE_DIGITS (1u << SPARK_SAMPLE_DIGIT_BITS)
#define SPARK_SAMPLE_PASSES (64u / SPARK_SAMPLE_DIGIT_BITS)

struct SparkSampleScratch
{
	threadgroup float *values;
	threadgroup ulong *keys;
	threadgroup atomic_uint *low;
	threadgroup atomic_uint *high;
	threadgroup ulong *choice;
	threadgroup ulong *picked;
	threadgroup ulong *unique_key;
	threadgroup atomic_uint *unique_count;
	threadgroup uint *unique_weighted;
	threadgroup atomic_uint *picked_count;
	uint tid;
	uint lane;
	uint simd;
	uint simds;
};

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

static inline float SparkSampleMax(thread const SparkSampleScratch &s, float value)
{
	value = simd_max(value);
	if ( s.lane == 0u )
		s.values[s.simd] = value;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const float result = simd_max(s.lane < s.simds ? s.values[s.lane] : -INFINITY);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return result;
}

static inline float SparkSampleSum(thread const SparkSampleScratch &s, float value)
{
	value = simd_sum(value);
	if ( s.lane == 0u )
		s.values[s.simd] = value;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const float result = simd_sum(s.lane < s.simds ? s.values[s.lane] : 0.0f);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return result;
}

static inline ulong SparkSampleMaxKey(thread const SparkSampleScratch &s, ulong key)
{
	key = SparkSimdMaxU64(key);
	if ( s.lane == 0u )
		s.keys[s.simd] = key;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const ulong result = SparkSimdMaxU64(s.lane < s.simds ? s.keys[s.lane] : 0ul);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return result;
}

static inline ulong SparkSampleSumKey(thread const SparkSampleScratch &s, ulong value)
{
	value = SparkSimdSumU64(value);
	if ( s.lane == 0u )
		s.keys[s.simd] = value;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const ulong result = SparkSimdSumU64(s.lane < s.simds ? s.keys[s.lane] : 0ul);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return result;
}

static inline ulong SparkSampleBest4(ulong best, float4 x, uint base)
{
	const ulong a = SparkMathSampleKey(x.x, base);
	const ulong b = SparkMathSampleKey(x.y, base + 1u);
	const ulong c = SparkMathSampleKey(x.z, base + 2u);
	const ulong d = SparkMathSampleKey(x.w, base + 3u);
	best = a > best ? a : best;
	best = b > best ? b : best;
	best = c > best ? c : best;
	return d > best ? d : best;
}

static inline void SparkSampleCount(thread const SparkSampleScratch &s, uint digit, ulong weight)
{
	const uint low = (uint)weight;
	const uint before = atomic_fetch_add_explicit(&s.low[digit],low,memory_order_relaxed);
	const uint high = (uint)(weight >> 32u) + (before + low < before ? 1u : 0u);
	if ( high != 0u )
		atomic_fetch_add_explicit(&s.high[digit],high,memory_order_relaxed);
}

static inline ulong SparkSampleCounted(thread const SparkSampleScratch &s, uint digit)
{
	return(((ulong)atomic_load_explicit(&s.high[digit],memory_order_relaxed) << 32u) |
		(ulong)atomic_load_explicit(&s.low[digit],memory_order_relaxed));
}

static inline void SparkSampleSelectVisit(thread const SparkSampleScratch &s, float logit, uint token, ulong floor_key, uint pass, uint shift,
	ulong prefix, bool by_mass, float maximum, float inverse_temperature, thread uint &matches, thread ulong &match_key, thread uint &match_weighted)
{
	const ulong key = SparkMathSampleKey(logit,token);
	if ( key < floor_key || (pass != 0u && (key >> (shift + SPARK_SAMPLE_DIGIT_BITS)) != (prefix >> (shift + SPARK_SAMPLE_DIGIT_BITS))) )
		return;
	const ulong weight = by_mass ? SparkMathSampleMass(logit,maximum,inverse_temperature) : 1ul;
	matches++;
	match_key = key;
	match_weighted = weight != 0ul ? 1u : 0u;
	if ( weight != 0ul )
		SparkSampleCount(s,(uint)((key >> shift) & (SPARK_SAMPLE_DIGITS - 1u)),weight);
}

static inline void SparkSamplePickLogprob(thread const SparkSampleScratch &s, float logit, uint token, ulong threshold, uint count)
{
	const ulong key = SparkMathSampleKey(logit,token);
	if ( key >= threshold )
	{
		const uint slot = atomic_fetch_add_explicit(s.picked_count,1u,memory_order_relaxed);
		if ( slot < count )
			s.picked[slot] = key;
	}
}

static inline ulong SparkSampleMassItem(float logit, uint token, ulong floor_key, float maximum, float inverse_temperature)
{
	return SparkMathSampleKey(logit, token) >= floor_key ? SparkMathSampleMass(logit, maximum, inverse_temperature) : 0ul;
}

static inline ulong SparkSampleGumbelItem(ulong best, float logit, uint token, ulong floor_key, float inverse_temperature, ulong seed, uint position)
{
	if ( SparkMathSampleKey(logit, token) < floor_key )
		return best;
	const ulong key = SparkMathSampleKey(fma(logit, inverse_temperature, SparkMathGumbelNoise(seed, position, token)), token);
	return key > best ? key : best;
}

static inline ulong SparkSampleSelect(thread const SparkSampleScratch &s, device const float *logits, uint vocabulary, ulong floor_key,
	ulong target, bool by_mass, float maximum, float inverse_temperature)
{
	const bool vec4 = ((ulong)logits & 15ul) == 0ul;
	const uint n4 = vocabulary & ~3u;
	ulong prefix = 0ul, above = 0ul;
	for ( uint pass = 0u; pass < SPARK_SAMPLE_PASSES; pass++ )
	{
		const uint shift = 64u - SPARK_SAMPLE_DIGIT_BITS * (pass + 1u);
		uint matches = 0u, match_weighted = 0u;
		ulong match_key = 0ul;
		for ( uint digit = s.tid; digit < SPARK_SAMPLE_DIGITS; digit += SPARK_SAMPLE_THREADS )
		{
			atomic_store_explicit(&s.low[digit],0u,memory_order_relaxed);
			atomic_store_explicit(&s.high[digit],0u,memory_order_relaxed);
		}
		if ( s.tid == 0u )
			atomic_store_explicit(s.unique_count,0u,memory_order_relaxed);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if ( vec4 )
		{
			for ( uint token = s.tid * 4u; token < n4; token += SPARK_SAMPLE_THREADS * 4u )
			{
				const float4 x = *(device const float4 *)(logits + token);
				SparkSampleSelectVisit(s,x.x,token,floor_key,pass,shift,prefix,by_mass,maximum,inverse_temperature,matches,match_key,match_weighted);
				SparkSampleSelectVisit(s,x.y,token + 1u,floor_key,pass,shift,prefix,by_mass,maximum,inverse_temperature,matches,match_key,match_weighted);
				SparkSampleSelectVisit(s,x.z,token + 2u,floor_key,pass,shift,prefix,by_mass,maximum,inverse_temperature,matches,match_key,match_weighted);
				SparkSampleSelectVisit(s,x.w,token + 3u,floor_key,pass,shift,prefix,by_mass,maximum,inverse_temperature,matches,match_key,match_weighted);
			}
			if ( n4 + s.tid < vocabulary )
				SparkSampleSelectVisit(s,logits[n4 + s.tid],n4 + s.tid,floor_key,pass,shift,prefix,by_mass,maximum,inverse_temperature,matches,match_key,match_weighted);
		}
		else
			for ( uint token = s.tid; token < vocabulary; token += SPARK_SAMPLE_THREADS )
				SparkSampleSelectVisit(s,logits[token],token,floor_key,pass,shift,prefix,by_mass,maximum,inverse_temperature,matches,match_key,match_weighted);
		if ( matches != 0u )
			atomic_fetch_add_explicit(s.unique_count,matches,memory_order_relaxed);
		if ( matches == 1u )
		{
			*s.unique_key = match_key;
			*s.unique_weighted = match_weighted;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if ( atomic_load_explicit(s.unique_count,memory_order_relaxed) == 1u && *s.unique_weighted != 0u )
		{
			const ulong key = *s.unique_key;
			threadgroup_barrier(mem_flags::mem_threadgroup);
			return key;
		}
		if ( s.tid == 0u )
		{
			ulong running = above;
			uint chosen = 0u;
			bool found = false;
			for ( uint digit = SPARK_SAMPLE_DIGITS; digit-- > 0u; )
			{
				const ulong count = SparkSampleCounted(s,digit);
				if ( count == 0ul )
					continue;
				if ( running + count >= target )
				{
					chosen = digit;
					found = true;
					break;
				}
				running += count;
			}
			for ( uint digit = 0u; !found && digit < SPARK_SAMPLE_DIGITS; digit++ )
				if ( SparkSampleCounted(s,digit) != 0ul )
				{
					chosen = digit;
					found = true;
				}
			s.choice[0] = prefix | ((ulong)chosen << shift);
			s.choice[1] = running;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		prefix = s.choice[0];
		above = s.choice[1];
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	return prefix;
}

static inline ulong SparkSampleNucleusTarget(ulong total, float nucleus)
{
	const uint bits = as_type<uint>(nucleus), biased = (bits >> 23u) & 0xffu;
	const ulong mantissa = biased != 0u ? (ulong)((bits & 0x7fffffu) | 0x800000u) : (ulong)(bits & 0x7fffffu);
	const uint shift = biased != 0u ? 150u - biased : 149u;
	ulong high = mulhi(total,mantissa), low = total * mantissa;
	const uint length = high != 0ul ? 128u - (uint)clz(high) : 64u - (uint)clz(low);
	if ( length > 53u )
	{
		const uint drop = length - 53u;
		const ulong unit = 1ul << drop, rest = low & (unit - 1ul), midpoint = unit >> 1u;
		low -= rest;
		if ( rest > midpoint || (rest == midpoint && (low & unit) != 0ul) )
		{
			low += unit;
			high += low < unit ? 1ul : 0ul;
		}
	}
	return(shift >= 128u ? 0ul : shift >= 64u ? high >> (shift - 64u) : (low >> shift) | (high << (64u - shift)));
}

static inline void SparkSampleTopLogprobs(thread const SparkSampleScratch &s, device const float *logits, uint vocabulary, uint count, float lse,
	device SparkSampleLogprob *out)
{
	const ulong threshold = SparkSampleSelect(s,logits,vocabulary,0ul,count,false,0.0f,0.0f);
	const bool vec4 = ((ulong)logits & 15ul) == 0ul;
	const uint n4 = vocabulary & ~3u;
	if ( s.tid == 0u )
		atomic_store_explicit(s.picked_count,0u,memory_order_relaxed);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if ( vec4 )
	{
		for ( uint token = s.tid * 4u; token < n4; token += SPARK_SAMPLE_THREADS * 4u )
		{
			const float4 x = *(device const float4 *)(logits + token);
			SparkSamplePickLogprob(s,x.x,token,threshold,count);
			SparkSamplePickLogprob(s,x.y,token + 1u,threshold,count);
			SparkSamplePickLogprob(s,x.z,token + 2u,threshold,count);
			SparkSamplePickLogprob(s,x.w,token + 3u,threshold,count);
		}
		if ( n4 + s.tid < vocabulary )
			SparkSamplePickLogprob(s,logits[n4 + s.tid],n4 + s.tid,threshold,count);
	}
	else
		for ( uint token = s.tid; token < vocabulary; token += SPARK_SAMPLE_THREADS )
			SparkSamplePickLogprob(s,logits[token],token,threshold,count);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if ( s.tid == 0u )
	{
		const uint total = atomic_load_explicit(s.picked_count,memory_order_relaxed);
		const uint picked = total < count ? total : count;
		for ( uint index = 1u; index < picked; index++ )
			for ( uint other = index; other > 0u && s.picked[other] > s.picked[other - 1u]; other-- )
			{
				const ulong key = s.picked[other];
				s.picked[other] = s.picked[other - 1u];
				s.picked[other - 1u] = key;
			}
		for ( uint index = 0u; index < count; index++ )
		{
			const uint token = index < picked ? SparkMathSampleKeyToken(s.picked[index]) : SPARK_SAMPLE_NO_TOKEN;
			out[index].token = token;
			out[index].logprob = index < picked ? logits[token] - lse : 0.0f;
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void spark_sample_rows(constant SparkSampleParams &p [[buffer(0)]], device const float *logits [[buffer(1)]],
	device const SparkSampleRow *rows [[buffer(2)]], device uint *tokens [[buffer(3)]], device float *chosen_logits [[buffer(4)]],
	device SparkSampleLogprob *logprobs [[buffer(5)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
	uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]], uint simds [[simdgroups_per_threadgroup]])
{
	threadgroup float values[32];
	threadgroup ulong keys[32];
	threadgroup atomic_uint low[SPARK_SAMPLE_DIGITS];
	threadgroup atomic_uint high[SPARK_SAMPLE_DIGITS];
	threadgroup ulong choice[2];
	threadgroup ulong picked[SPARK_SAMPLE_MAX_LOGPROBS];
	threadgroup ulong unique_key[1];
	threadgroup atomic_uint unique_count[1];
	threadgroup uint unique_weighted[1];
	threadgroup atomic_uint picked_count[1];
	const SparkSampleScratch s = { values, keys, low, high, choice, picked, unique_key, unique_count, unique_weighted, picked_count, tid, lane, simd, simds };
	if ( row >= p.rows )
		return;
	const SparkSampleRow rule = rows[row];
	device const float *v = logits + (ulong)rule.head_row * p.logit_stride;
	device SparkSampleLogprob *out = logprobs + (ulong)row * SPARK_SAMPLE_MAX_LOGPROBS;
	const bool vec4 = ((ulong)v & 15ul) == 0ul;
	const uint n4 = p.vocabulary & ~3u;
	float maximum = -INFINITY, lse = -INFINITY;
	ulong best = 0ul;
	if ( rule.inverse_temperature == 0.0f )
	{
		if ( vec4 )
		{
			float4 m4 = float4(-INFINITY);
			for ( uint token = tid * 4u; token < n4; token += SPARK_SAMPLE_THREADS * 4u )
			{
				const float4 x = *(device const float4 *)(v + token);
				best = SparkSampleBest4(best, x, token);
				if ( rule.logprobs != 0u )
					m4 = fmax(m4, x);
			}
			if ( rule.logprobs != 0u )
				maximum = fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w));
			if ( n4 + tid < p.vocabulary )
			{
				const float logit = v[n4 + tid];
				const ulong key = SparkMathSampleKey(logit, n4 + tid);
				best = key > best ? key : best;
				if ( rule.logprobs != 0u )
					maximum = fmax(maximum, logit);
			}
		}
		else
			for ( uint token = tid; token < p.vocabulary; token += SPARK_SAMPLE_THREADS )
			{
				const float logit = v[token];
				const ulong key = SparkMathSampleKey(logit, token);
				best = key > best ? key : best;
				if ( rule.logprobs != 0u )
					maximum = fmax(maximum, logit);
			}
		if ( rule.logprobs != 0u )
		{
			maximum = SparkSampleMax(s, maximum);
			lse = maximum;
		}
	}
	else
	{
		if ( vec4 )
		{
			float4 m4 = float4(-INFINITY);
			for ( uint token = tid * 4u; token < n4; token += SPARK_SAMPLE_THREADS * 4u )
				m4 = fmax(m4, *(device const float4 *)(v + token));
			maximum = fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w));
			if ( n4 + tid < p.vocabulary )
				maximum = fmax(maximum, v[n4 + tid]);
		}
		else
			for ( uint token = tid; token < p.vocabulary; token += SPARK_SAMPLE_THREADS )
				maximum = fmax(maximum, v[token]);
		maximum = SparkSampleMax(s, maximum);
		lse = maximum;
	}
	if ( rule.logprobs != 0u )
	{
		float sum = 0.0f;
		if ( vec4 )
		{
			for ( uint token = tid * 4u; token < n4; token += SPARK_SAMPLE_THREADS * 4u )
			{
				const float4 x = *(device const float4 *)(v + token) - maximum;
				sum += SPARK_MATH_EXP(x.x) + SPARK_MATH_EXP(x.y) + SPARK_MATH_EXP(x.z) + SPARK_MATH_EXP(x.w);
			}
			if ( n4 + tid < p.vocabulary )
				sum += SPARK_MATH_EXP(v[n4 + tid] - maximum);
		}
		else
			for ( uint token = tid; token < p.vocabulary; token += SPARK_SAMPLE_THREADS )
				sum += SPARK_MATH_EXP(v[token] - maximum);
		lse = maximum + SPARK_MATH_LOG(SparkSampleSum(s, sum));
	}
	if ( rule.inverse_temperature != 0.0f )
	{
		ulong floor_key = 0ul;
		if ( rule.top_k != 0u && rule.top_k < p.vocabulary )
			floor_key = SparkSampleSelect(s, v, p.vocabulary, 0ul, rule.top_k, false, 0.0f, 0.0f);
		if ( rule.nucleus != 0.0f )
		{
			ulong total = 0ul;
			if ( vec4 )
			{
				for ( uint token = tid * 4u; token < n4; token += SPARK_SAMPLE_THREADS * 4u )
				{
					const float4 x = *(device const float4 *)(v + token);
					total += SparkSampleMassItem(x.x, token, floor_key, maximum, rule.inverse_temperature) +
						SparkSampleMassItem(x.y, token + 1u, floor_key, maximum, rule.inverse_temperature) +
						SparkSampleMassItem(x.z, token + 2u, floor_key, maximum, rule.inverse_temperature) +
						SparkSampleMassItem(x.w, token + 3u, floor_key, maximum, rule.inverse_temperature);
				}
				if ( n4 + tid < p.vocabulary )
					total += SparkSampleMassItem(v[n4 + tid], n4 + tid, floor_key, maximum, rule.inverse_temperature);
			}
			else
				for ( uint token = tid; token < p.vocabulary; token += SPARK_SAMPLE_THREADS )
					total += SparkSampleMassItem(v[token], token, floor_key, maximum, rule.inverse_temperature);
			total = SparkSampleSumKey(s, total);
			ulong target = SparkSampleNucleusTarget(total, rule.nucleus);
			target = target != 0ul ? target : 1ul;
			const ulong key = SparkSampleSelect(s, v, p.vocabulary, floor_key, target, true, maximum, rule.inverse_temperature);
			floor_key = key > floor_key ? key : floor_key;
		}
		if ( vec4 )
		{
			for ( uint token = tid * 4u; token < n4; token += SPARK_SAMPLE_THREADS * 4u )
			{
				const float4 x = *(device const float4 *)(v + token);
				best = SparkSampleGumbelItem(best, x.x, token, floor_key, rule.inverse_temperature, rule.seed, rule.position);
				best = SparkSampleGumbelItem(best, x.y, token + 1u, floor_key, rule.inverse_temperature, rule.seed, rule.position);
				best = SparkSampleGumbelItem(best, x.z, token + 2u, floor_key, rule.inverse_temperature, rule.seed, rule.position);
				best = SparkSampleGumbelItem(best, x.w, token + 3u, floor_key, rule.inverse_temperature, rule.seed, rule.position);
			}
			if ( n4 + tid < p.vocabulary )
				best = SparkSampleGumbelItem(best, v[n4 + tid], n4 + tid, floor_key, rule.inverse_temperature, rule.seed, rule.position);
		}
		else
			for ( uint token = tid; token < p.vocabulary; token += SPARK_SAMPLE_THREADS )
				best = SparkSampleGumbelItem(best, v[token], token, floor_key, rule.inverse_temperature, rule.seed, rule.position);
	}
	best = SparkSampleMaxKey(s, best);
	const uint chosen = SparkMathSampleKeyToken(best);
	if ( tid == 0u )
	{
		tokens[row] = chosen;
		chosen_logits[row] = v[chosen];
		if ( rule.logprobs != 0u )
		{
			out[0].token = chosen;
			out[0].logprob = v[chosen] - lse;
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if ( rule.logprobs > 1u )
		SparkSampleTopLogprobs(s, v, p.vocabulary, rule.logprobs - 1u, lse, out + 1u);
}
