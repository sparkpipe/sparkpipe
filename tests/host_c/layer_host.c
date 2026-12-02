#include "tests/host_c/h1_emu.h"
#include "inference/kernels/norm.h"
#include "inference/kernels/linear_attn.h"
#include "build/skl2_k3_embedded.h"

#include <stdio.h>

#define ROWS 3u
#define HEADS 2u
#define HEAD_DIM 128u
#define CHANNELS (HEADS * HEAD_DIM)
#define CONV_KERNEL 4u
#define INTERMEDIATE 5u
#define TOP_K 2u
#define SOURCES 4u
#define EXPERT_ROWS (ROWS * TOP_K)

static uint32_t seed = 24680u;
static float NextRandom(void)
{
	seed = (seed * 1664525u) + 1013904223u;
	return (float)((seed >> 8) & 0xffffu) / 32768.0f - 1.0f;
}

static void Emit(const char *tag, const uint16_t *values, uint32_t count)
{
	uint32_t index;
	for ( index = 0u; index < count; ++index )
		printf("%s %.9g\n", tag, (double)LmBf16ToFloat(values[index]));
}

static void EmitF32(const char *tag, const float *values, uint32_t count)
{
	uint32_t index;
	for ( index = 0u; index < count; ++index )
		printf("%s %.9g\n", tag, (double)values[index]);
}

int main(void)
{
	static uint16_t window[CHANNELS * CONV_KERNEL];
	static uint16_t conv_in[ROWS * CHANNELS];
	static float conv_w[CHANNELS * CONV_KERNEL];
	static uint16_t conv_out[ROWS * CHANNELS];
	static uint16_t l2_in[ROWS * CHANNELS];
	static uint16_t l2_dummy[ROWS * CHANNELS];
	static uint16_t gate_up[ROWS * INTERMEDIATE * 2u], situ_out[ROWS * INTERMEDIATE];
	static uint16_t norm_in[ROWS * CHANNELS], norm_res[ROWS * CHANNELS];
	static float norm_w[CHANNELS];
	static uint16_t norm_res_out[ROWS * CHANNELS];
	static uint16_t norm_out[ROWS * CHANNELS];
	static uint16_t gate_val[ROWS * CHANNELS], gated[ROWS * CHANNELS];
	static uint16_t expert_out[EXPERT_ROWS * CHANNELS], finalized[ROWS * CHANNELS];
	static uint16_t bank[ROWS * (SOURCES - 1u) * CHANNELS];
	static uint16_t partial[ROWS * CHANNELS], attnres_w[CHANNELS];
	static uint16_t attnres_out[ROWS * CHANNELS];
	static uint32_t state_index[1] = { 0u };
	static uint32_t conv_run_begin[2] = { 0u, ROWS };
	static uint32_t packed_row[ROWS * TOP_K];
	static float route_weight[ROWS * TOP_K];
	uint32_t index, row, slot;

	H1EmuInit();
	printf("ROWS %u HEADS %u HEAD_DIM %u CHANNELS %u CONV %u INTER %u TOPK %u\n",
		ROWS, HEADS, HEAD_DIM, CHANNELS, CONV_KERNEL, INTERMEDIATE, TOP_K);

	for ( index = 0u; index < CHANNELS * CONV_KERNEL; ++index )
	{
		window[index] = LmFloatToBf16(NextRandom());
		conv_w[index] = NextRandom() * 0.5f;
	}
	for ( index = 0u; index < ROWS * CHANNELS; ++index )
	{
		conv_in[index] = LmFloatToBf16(NextRandom());
		l2_in[index] = LmFloatToBf16(NextRandom());
		l2_dummy[index] = l2_in[index];
		norm_in[index] = LmFloatToBf16(NextRandom());
		norm_res[index] = LmFloatToBf16(NextRandom());
		gate_val[index] = LmFloatToBf16(NextRandom());
		gated[index] = LmFloatToBf16(NextRandom());
	}
	for ( index = 0u; index < CHANNELS; ++index )
		norm_w[index] = 1.0f + 0.2f * NextRandom();
	for ( index = 0u; index < ROWS * INTERMEDIATE * 2u; ++index )
		gate_up[index] = LmFloatToBf16(NextRandom() * 4.0f);
	for ( index = 0u; index < EXPERT_ROWS * CHANNELS; ++index )
		expert_out[index] = LmFloatToBf16(NextRandom());
	for ( row = 0u; row < ROWS; ++row )
		for ( slot = 0u; slot < TOP_K; ++slot )
		{
			packed_row[(row * TOP_K) + slot] = (row * TOP_K) + slot;
			route_weight[(row * TOP_K) + slot] = 0.3f + 0.2f * NextRandom();
		}

	Emit("window", window, CHANNELS * CONV_KERNEL);
	EmitF32("convw", conv_w, CHANNELS * CONV_KERNEL);
	Emit("convin", conv_in, ROWS * CHANNELS);
	Emit("l2in", l2_in, ROWS * CHANNELS);
	Emit("gateup", gate_up, ROWS * INTERMEDIATE * 2u);
	Emit("normin", norm_in, ROWS * CHANNELS);
	Emit("normres", norm_res, ROWS * CHANNELS);
	EmitF32("normw", norm_w, CHANNELS);
	Emit("gateval", gate_val, ROWS * CHANNELS);
	Emit("gated", gated, ROWS * CHANNELS);
	for ( index = 0u; index < ROWS * (SOURCES - 1u) * CHANNELS; ++index )
		bank[index] = LmFloatToBf16(NextRandom() * 2.0f);
	for ( index = 0u; index < ROWS * CHANNELS; ++index )
		partial[index] = LmFloatToBf16(NextRandom());
	for ( index = 0u; index < CHANNELS; ++index )
		attnres_w[index] = LmFloatToBf16(NextRandom());
	Emit("bank", bank, ROWS * (SOURCES - 1u) * CHANNELS);
	Emit("partial", partial, ROWS * CHANNELS);
	Emit("attnresw", attnres_w, CHANNELS);
	Emit("expert", expert_out, EXPERT_ROWS * CHANNELS);
	for ( index = 0u; index < ROWS * TOP_K; ++index )
		printf("rweight %.9g\n", (double)route_weight[index]);

	if ( LmCausalConvLaunchC(4u, LM_CONV_SWISH, 1u, 1u, window, state_index, conv_run_begin, 0,
			conv_in, conv_w, conv_out, CHANNELS, 1u, 1u, 0, ROWS, 0, 0) != SPARK_GPU_SUCCESS )
		return 1;
	Emit("convout", conv_out, ROWS * CHANNELS);

	if ( K3Skl2_k3_fold_l2_norm_128(ROWS, HEADS, 1u, 0u, 1u, 0, l2_in, l2_dummy, HEADS, ROWS, 1e-6f) != SPARK_GPU_SUCCESS )
		return 2;
	Emit("l2out", l2_in, ROWS * CHANNELS);

	if ( NormSkl2_lm_situ_mul_pdl(ROWS, 1u, 1u, 0u, 1u, 0, gate_up, situ_out, INTERMEDIATE, INTERMEDIATE, 4.0f, 25.0f, 1u) != SPARK_GPU_SUCCESS )
		return 3;
	Emit("situout", situ_out, ROWS * INTERMEDIATE);

	if ( NormSkl2_fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8(ROWS, 1u, 1u, 0u, 1u, 0,
			norm_in, norm_res, norm_w, norm_res_out, norm_out, CHANNELS, CHANNELS, 1e-5f) != SPARK_GPU_SUCCESS )
		return 4;
	Emit("normout", norm_out, ROWS * CHANNELS);
	Emit("normresout", norm_res_out, ROWS * CHANNELS);

	if ( NormSkl2_lm_output_gate_pdl_exact_bf16x8(ROWS, 1u, 1u, 0u, 1u, 0, gated, gate_val, CHANNELS) != SPARK_GPU_SUCCESS )
		return 5;
	Emit("gateout", gated, ROWS * CHANNELS);

	if ( NormSkl2_lm_moe_finalize_pdl((CHANNELS + 255u) / 256u, ROWS, 1u, 0u, 1u, 0,
			expert_out, packed_row, route_weight, finalized, ROWS, TOP_K, CHANNELS) != SPARK_GPU_SUCCESS )
		return 6;
	Emit("finalout", finalized, ROWS * CHANNELS);

	if ( K3Skl2_k3_partial_add_attnres_norm_256(ROWS, 1u, 1u, 0u, 1u, 0,
			bank, partial, 0, attnres_w, 0, attnres_out, 0, SOURCES, ROWS, CHANNELS, 1e-5f) != SPARK_GPU_SUCCESS )
		return 7;
	Emit("attnresout", attnres_out, ROWS * CHANNELS);
	return 0;
}
