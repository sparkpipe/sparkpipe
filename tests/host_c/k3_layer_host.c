#include "tests/host_c/h1_emu.h"
#include "runtime/gemm.h"
#undef LmGemmLaunchAsymmetricC
#undef LmGemmWeightOnlyLaunchModeC
#define LmGemmLaunchAsymmetricC H1RecordGemmLaunchAsymmetricC
#define LmGemmWeightOnlyLaunchModeC H1RecordGemmWeightOnlyLaunchModeC
#include "model-families/k3/source/layer.h"

#include <stdalign.h>
#include <stdio.h>

#define ROWS 2u
#define ROUTES (ROWS * K3_TOP_K)

alignas(16) static uint16_t hidden[ROWS * K3_HIDDEN];
alignas(16) static uint16_t normed[ROWS * K3_HIDDEN];
alignas(16) static uint16_t attention_out[ROWS * K3_HIDDEN];
alignas(16) static uint16_t shared_out[ROWS * K3_HIDDEN];
alignas(16) static uint16_t latent[ROUTES * K3_ROUTED_EXPERT_HIDDEN];
alignas(16) static uint16_t gate_up[ROUTES * K3_SHARED_INTERMEDIATE * 2u];
alignas(16) static uint16_t intermediate[ROUTES * K3_SHARED_INTERMEDIATE];
alignas(16) static uint16_t norm_weight[K3_HIDDEN];
alignas(16) static uint16_t projection_weight[8];
alignas(16) static float router_logits[ROWS * K3_EXPERTS];
static float router_bias[K3_EXPERTS];
static float route_weight[ROUTES];
static uint32_t route_expert[ROUTES], route_packed[ROUTES], route_source[ROUTES], route_fault;
static uint32_t group_offsets[K3_EXPERTS + 1u], group_tiles[K3_EXPERTS + 1u];
static uint32_t group_tiles_down[K3_EXPERTS + 1u];
static uint32_t dense_offsets[2], dense_tiles[2];

static void K3LayerHostRun(K3LayerBuffers *b, uint32_t interleave, uint32_t tile_k)
{
	uint32_t index, i;
	for ( index = 0u; index < ROWS * K3_HIDDEN; ++index )
		hidden[index] = LmFloatToBf16(0.01f * (float)(index % 17u));
	memset(shared_out, 0, sizeof(shared_out));
	LmHostGemmReset();
	b->expert_interleave = interleave;
	b->expert_tile_k = tile_k;
	printf("config interleave %u tile_k %u\n", interleave, tile_k);
	fflush(stdout);
	if ( K3LayerLatentMoeC(b, ROWS, ROUTES, 1u, 0, 0u) != LM_LAUNCH_OK ||
		K3LayerLatentMoeC(b, ROWS, ROUTES, 1u, 0, 1u) != LM_LAUNCH_OK )
	{
		printf("launch refused\n");
		return;
	}
	for ( i = 0u; i < lm_recorded_gemm_count; ++i )
	{
		const LmRecordedGemm *g = &lm_recorded_gemms[i];
		const char *name = g->output == (void *)hidden ? "hidden"
			: g->output == (void *)shared_out ? "shared_out"
			: g->output == (void *)latent ? "latent"
			: g->output == (void *)gate_up ? "gate_up"
			: g->output == (void *)router_logits ? "router_logits" : "other";
		printf("gemm %u dest %s in %u out %u rows %u grouped %d ind %d il %d tk %u abits %u wbits %u\n",
			i, name, g->input_dimension, g->output_dimension,
			g->packed_rows, g->grouped != 0u ? 1 : 0, g->indirect != 0u ? 1 : 0,
			g->interleaved != 0u ? 1 : 0, g->tile_k, g->activation_stored_bits,
			g->weight_stored_bits);
	}
	printf("hidden[0] %.6f\n", (double)LmBf16ToFloat(hidden[0]));
	printf("shared_out[0] %.6f\n", (double)LmBf16ToFloat(shared_out[0]));
}

int main(void)
{
	static K3LayerBuffers b;
	uint32_t index;
	H1EmuInit();
	LmHostGemmSetRecordOnly(1);
	memset(&b, 0, sizeof(b));
	for ( index = 0u; index < K3_HIDDEN; ++index )
		norm_weight[index] = LmFloatToBf16(1.0f);
	for ( index = 0u; index < ROUTES; ++index )
		route_weight[index] = 1.0f / (float)K3_TOP_K;
	b.hidden_bf16 = hidden; b.normed_bf16 = normed;
	b.attention_out_bf16 = attention_out; b.shared_out_bf16 = shared_out;
	b.latent_bf16 = latent; b.gate_up_bf16 = gate_up;
	b.intermediate_bf16 = intermediate;
	b.mlp_norm_weight = norm_weight; b.routed_norm_weight = norm_weight;
	b.router_weight = projection_weight; b.routed_down_weight = projection_weight; b.routed_up_weight = projection_weight;
	b.shared_w1_weight = projection_weight; b.shared_w2_weight = projection_weight;
	b.router_logits = router_logits; b.router_bias = router_bias;
	b.route_expert = route_expert; b.route_weight = route_weight; b.route_fault = &route_fault;
	b.route_packed_row = route_packed; b.route_source_token = route_source;
	b.group_row_offset = group_offsets; b.group_tile_prefix_w1 = group_tiles;
	b.group_tile_prefix_w2 = group_tiles_down;
	dense_offsets[0] = 0u; dense_offsets[1] = ROWS;
	b.dense_row_offset = dense_offsets; b.dense_tile_prefix = dense_tiles;

	K3LayerHostRun(&b, 0u, 128u);
	K3LayerHostRun(&b, 1u, 128u);
	K3LayerHostRun(&b, 1u, 32u);
	printf("survived\n");
	return 0;
}
