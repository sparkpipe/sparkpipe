#include "tests/host_c/h1_emu.h"
#include "inference/kernels/linear_attn.h"
#include "build/skl2_k3_embedded.h"

#include <stdio.h>
#include <stdlib.h>

#define HEADS 2u
#define KEY_DIM 128u
#define VALUE_DIM 128u
#define STEPS 6u
#define SLOT_BYTES (HEADS * KEY_DIM * VALUE_DIM * 4u)

static uint16_t bf16(float value) { return LmFloatToBf16(value); }
static float f32(uint16_t value) { return LmBf16ToFloat(value); }

static float NextRandom(uint32_t *state)
{
	*state = (*state * 1664525u) + 1013904223u;
	return (float)((*state >> 8) & 0xffffu) / 32768.0f - 1.0f;
}

static int32_t TestGatedNorm(void)
{
	uint16_t input[4], gate[4], output[4], expected;
	float values[4] = { 0.001f, 0.002f, -0.003f, 0.004f };
	float gates[4] = { 1.0f, -1.0f, 10.0f, -10.0f };
	float weight[4] = { 1.0f, 2.0f, 0.5f, -1.0f };
	uint32_t index;
	double sum = 0.0, value;
	for ( index = 0u; index < 4u; ++index )
	{
		input[index] = bf16(values[index]);
		gate[index] = bf16(gates[index]);
		value = f32(input[index]);
		sum += value * value;
	}
	if ( NormSkl2_lm_rms_norm_sigmoid_gate_f32_pdl(1u, 1u, 1u, 0u, 1u, 0,
			input, gate, weight, output, 1u, 1u, 4u, 1e-5f) != SPARK_GPU_SUCCESS )
		return(-1);
	for ( index = 0u; index < 4u; ++index )
	{
		value = f32(input[index]) / sqrt(sum / 4.0 + 1e-5);
		value = value * weight[index] / (1.0 + exp(-(double)f32(gate[index])));
		expected = bf16((float)value);
		if ( output[index] != expected )
			return(-1);
	}
	return(0);
}

static int32_t ComputeRetention(
	const uint16_t *decay_logit, const float *channel_bias, const float *head_log_scale,
	float *retention)
{
	static uint16_t dummy_q[HEADS * KEY_DIM];
	static uint16_t dummy_k[HEADS * KEY_DIM];
	static uint16_t dummy_beta[HEADS];
	static float dummy_wg[HEADS];
	return K3Skl2_k3_kda_prep_finish_128((HEADS + 3u) / 4u, 1u, 1u, 0u, 1u, 0,
		dummy_q, dummy_k, decay_logit, channel_bias, head_log_scale, dummy_beta,
		retention, dummy_wg, HEADS, -5.0f, 1e-6f, 1u) == SPARK_GPU_SUCCESS ? 0 : -1;
}

int main(void)
{
	static uint16_t query[STEPS][HEADS * KEY_DIM];
	static uint16_t key[STEPS][HEADS * KEY_DIM];
	static uint16_t value[STEPS][HEADS * VALUE_DIM];
	static uint16_t decay_logit[STEPS][HEADS * KEY_DIM];
	static uint16_t output[STEPS][HEADS * VALUE_DIM];
	static float retention[HEADS * KEY_DIM];
	static float write_gate[HEADS];
	static float channel_bias[HEADS * KEY_DIM];
	static float head_log_scale[HEADS];
	static uint8_t state_pool[SLOT_BYTES];
	static uint32_t state_index[1] = { 0u };
	uint32_t seed = 12345u, step, index, head;
	H1EmuInit();
	if ( TestGatedNorm() != 0 )
		return(1);

	memset(state_pool, 0, sizeof(state_pool));
	for ( index = 0u; index < HEADS * KEY_DIM; ++index )
		channel_bias[index] = NextRandom(&seed) * 0.5f;
	for ( head = 0u; head < HEADS; ++head )
		head_log_scale[head] = NextRandom(&seed) * 0.3f;
	for ( step = 0u; step < STEPS; ++step )
	{
		for ( index = 0u; index < HEADS * KEY_DIM; ++index )
		{
			query[step][index] = bf16(NextRandom(&seed));
			key[step][index] = bf16(NextRandom(&seed));
			decay_logit[step][index] = bf16(NextRandom(&seed) * 2.0f);
		}
		for ( index = 0u; index < HEADS * VALUE_DIM; ++index )
			value[step][index] = bf16(NextRandom(&seed));
		for ( head = 0u; head < HEADS; ++head )
			write_gate[head] = 0.5f + 0.25f * NextRandom(&seed);
	}

	printf("HEADS %u KEY_DIM %u VALUE_DIM %u STEPS %u GMIN %.9g\n",
		HEADS, KEY_DIM, VALUE_DIM, STEPS, (double)-5.0f);
	for ( index = 0u; index < HEADS * KEY_DIM; ++index )
		printf("bias %.9g\n", (double)channel_bias[index]);
	for ( head = 0u; head < HEADS; ++head )
		printf("scale %.9g\n", (double)head_log_scale[head]);
	for ( step = 0u; step < STEPS; ++step )
	{
		for ( index = 0u; index < HEADS * KEY_DIM; ++index )
			printf("q %.9g\nk %.9g\nz %.9g\n",
				(double)f32(query[step][index]), (double)f32(key[step][index]),
				(double)f32(decay_logit[step][index]));
		for ( index = 0u; index < HEADS * VALUE_DIM; ++index )
			printf("v %.9g\n", (double)f32(value[step][index]));
		for ( head = 0u; head < HEADS; ++head )
			printf("beta %.9g\n", (double)write_gate[head]);
	}

	for ( step = 0u; step < STEPS; ++step )
	{
		if ( ComputeRetention(decay_logit[step], channel_bias, head_log_scale, retention) != 0 )
			return(2);
		if ( LmDeltaRuleLaunchC(VALUE_DIM, 1u, state_pool, SLOT_BYTES, state_index, 0, 0,
				query[step], key[step], value[step], retention, write_gate, output[step],
				HEADS, 1u, 1u, 1u, 0, 0, 0, 0, 0) != SPARK_GPU_SUCCESS )
			return(3);
		for ( index = 0u; index < HEADS * VALUE_DIM; ++index )
			printf("out %.9g\n", (double)f32(output[step][index]));
		for ( index = 0u; index < HEADS * KEY_DIM; ++index )
			printf("ret %.9g\n", (double)retention[index]);
	}

	{
		static uint8_t replay_pool[sizeof(state_pool)];
		static uint16_t replay_output[STEPS][HEADS * VALUE_DIM];
		static float replay_retention[STEPS][HEADS * KEY_DIM];
		static float replay_beta[STEPS][HEADS];
		static uint32_t replay_begin[2] = { 0u, STEPS };
		static uint32_t accepted[1] = { STEPS };
		uint32_t mismatch = 0u;
		memset(replay_pool, 0, sizeof(replay_pool));
		for ( step = 0u; step < STEPS; ++step )
		{
			if ( ComputeRetention(decay_logit[step], channel_bias, head_log_scale, replay_retention[step]) != 0 )
				return(4);
			memcpy(replay_beta[step], write_gate, sizeof(replay_beta[step]));
		}
		if ( LmDeltaRuleColumnLaunchC(VALUE_DIM, replay_pool, SLOT_BYTES, state_index, replay_begin, accepted,
				query[0], key[0], value[0], replay_retention[0], replay_beta[0], replay_output[0],
				HEADS, 1u, 1u, 1u, 0, 0, 0, 0, 0) != SPARK_GPU_SUCCESS )
			return(5);
		for ( index = 0u; index < sizeof(state_pool); ++index )
			if ( replay_pool[index] != state_pool[index] )
				++mismatch;
		printf("replay_mismatch %u of %u bytes\n", mismatch, (unsigned)sizeof(state_pool));
	}

	{
		static uint8_t run_pool[sizeof(state_pool)];
		static uint16_t run_output[STEPS][HEADS * VALUE_DIM];
		static float run_retention[STEPS][HEADS * KEY_DIM];
		static float run_beta[STEPS][HEADS];
		static uint32_t run_begin[2] = { 0u, STEPS };
		uint32_t mismatch = 0u;
		memset(run_pool, 0, sizeof(run_pool));
		for ( step = 0u; step < STEPS; ++step )
		{
			memcpy(run_beta[step], write_gate, sizeof(run_beta[step]));
			if ( ComputeRetention(decay_logit[step], channel_bias, head_log_scale, run_retention[step]) != 0 )
				return(6);
		}
		if ( LmDeltaRuleLaunchC(VALUE_DIM, STEPS, run_pool, SLOT_BYTES, state_index, run_begin, 0,
				query[0], key[0], value[0], run_retention[0], run_beta[0], run_output[0],
				HEADS, 1u, 1u, 1u, 0, 0, 0, 0, 0) != SPARK_GPU_SUCCESS )
			return(7);
		for ( step = 0u; step < STEPS; ++step )
			for ( index = 0u; index < HEADS * VALUE_DIM; ++index )
				if ( run_output[step][index] != output[step][index] )
					++mismatch;
		for ( index = 0u; index < sizeof(state_pool); ++index )
			if ( run_pool[index] != state_pool[index] )
				++mismatch;
		printf("run_mismatch %u\n", mismatch);
		memset(run_pool, 0, sizeof(run_pool));
		if ( LmDeltaRuleLaunchC(VALUE_DIM, STEPS, run_pool, SLOT_BYTES, state_index, run_begin, 0,
				query[0], key[0], value[0], run_retention[0], run_beta[0], run_output[0],
				HEADS, 1u, 1u, 0u, 0, 0, 0, 0, 0) != SPARK_GPU_SUCCESS )
			return(8);
		mismatch = 0u;
		for ( index = 0u; index < sizeof(run_pool); ++index )
			if ( run_pool[index] != 0u )
				++mismatch;
		for ( step = 0u; step < STEPS; ++step )
			for ( index = 0u; index < HEADS * VALUE_DIM; ++index )
				if ( run_output[step][index] != output[step][index] )
					++mismatch;
		printf("verify_mismatch %u\n", mismatch);
	}
	return 0;
}
