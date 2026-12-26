#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "sparkpipe/spark_skl2_nvfp4_swa.h"

static float bits_to_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void prove_nvfp_gemv_planner(void) {
    SparkNvfp4GemvReq req = {6144u, 2048u, 1u, 0u, 0.25f, 0.5f};
    SparkNvfp4SwaPlan plan;
    memset(&plan, 0, sizeof(plan));

    assert(skl2_nvfp_plan_gemv(NULL, &plan) == -1);
    assert(skl2_nvfp_plan_gemv(&req, NULL) == -1);

    req.n_in = 0u;
    assert(skl2_nvfp_plan_gemv(&req, &plan) == -1);
    req.n_in = 32u;
    assert(skl2_nvfp_plan_gemv(&req, &plan) == 0);
    req.n_in = 33u;
    assert(skl2_nvfp_plan_gemv(&req, &plan) == -1);
    req.n_in = 65504u;
    assert(skl2_nvfp_plan_gemv(&req, &plan) == 0);
    assert((plan.cfg0 & 0x7FFu) == 2047u);
    req.n_in = 65536u;
    assert(skl2_nvfp_plan_gemv(&req, &plan) == -1);
    req.n_in = 6144u;

    req.n_out = 0u;
    assert(skl2_nvfp_plan_gemv(&req, &plan) == -1);
    req.n_out = 1u;
    assert(skl2_nvfp_plan_gemv(&req, &plan) == 0);
    assert(plan.grid_x == 1u);
    req.n_out = 4u;
    assert(skl2_nvfp_plan_gemv(&req, &plan) == 0);
    assert(plan.grid_x == 1u);
    req.n_out = 5u;
    assert(skl2_nvfp_plan_gemv(&req, &plan) == 0);
    assert(plan.grid_x == 2u);
    req.n_out = 131071u;
    assert(skl2_nvfp_plan_gemv(&req, &plan) == 0);
    assert(((plan.cfg0 >> 11u) & 0x1FFFFu) == 131071u);
    req.n_out = 131072u;
    assert(skl2_nvfp_plan_gemv(&req, &plan) == -1);
    req.n_out = 2048u;

    req.k_active = 0u;
    assert(skl2_nvfp_plan_gemv(&req, &plan) == -1);
    req.k_active = 7u;
    assert(skl2_nvfp_plan_gemv(&req, &plan) == -1);

    req.k_active = 1u;
    req.has_rgate = 0u;
    req.g_scale = 0.375f;
    req.rgate = 0.5f;
    assert(skl2_nvfp_plan_gemv(&req, &plan) == 0);
    assert(plan.grid_x == 512u);
    assert(plan.block_x == 128u);
    assert(plan.smem_bytes == 2048u);
    assert(plan.win_lo == 0u && plan.win_hi == 1u);
    assert((plan.cfg0 & 0x7FFu) == 192u);
    assert(((plan.cfg0 >> 11u) & 0x1FFFFu) == 2048u);
    assert(((plan.cfg0 >> 28u) & 0xFu) == 1u);
    assert(bits_to_f32((uint32_t)(plan.cfg0 >> 32u)) == 0.375f);
    assert(bits_to_f32((uint32_t)(plan.cfg1 & 0xFFFFFFFFu)) == 0.375f);
    assert(bits_to_f32((uint32_t)(plan.cfg1 >> 32u)) == 0.5f);
    assert(plan.loop_gate_slots[0] == 0u);

    req.k_active = 2u;
    assert(skl2_nvfp_plan_gemv(&req, &plan) == 0);
    assert(plan.smem_bytes == 12288u);

    req.k_active = 6u;
    req.has_rgate = 2u;
    assert(skl2_nvfp_plan_gemv(&req, &plan) == 0);
    assert(plan.smem_bytes == 12288u);
    assert(plan.win_hi == 6u);
    assert(((plan.cfg0 >> 28u) & 0xFu) == 6u);
    assert(bits_to_f32((uint32_t)(plan.cfg0 >> 32u)) == 0.1875f);
    assert(plan.loop_gate_slots[0] == 1u);
}

static void prove_swa_planner(void) {
    SparkSwaMlaReq req = {200u, 64u, 6u, 128u, 1u, 0x3D800000u, 0x3F000000u};
    SparkNvfp4SwaPlan plan;
    memset(&plan, 0, sizeof(plan));

    assert(skl2_swa_plan_mla(NULL, &plan) == -1);
    assert(skl2_swa_plan_mla(&req, NULL) == -1);

    req.n_heads = 0u;
    assert(skl2_swa_plan_mla(&req, &plan) == -1);
    req.n_heads = 1u;
    req.k_active = 1u;
    assert(skl2_swa_plan_mla(&req, &plan) == 0);
    assert(plan.grid_x == 1u);
    req.n_heads = 8u;
    assert(skl2_swa_plan_mla(&req, &plan) == 0);
    assert(plan.grid_x == 1u);
    req.n_heads = 9u;
    assert(skl2_swa_plan_mla(&req, &plan) == 0);
    assert(plan.grid_x == 2u);
    req.n_heads = 0xFFFu;
    assert(skl2_swa_plan_mla(&req, &plan) == 0);
    assert(((plan.cfg0 >> 32u) & 0xFFFu) == 0xFFFu);
    req.n_heads = 0x1000u;
    assert(skl2_swa_plan_mla(&req, &plan) == -1);
    req.n_heads = 64u;

    req.k_active = 0u;
    assert(skl2_swa_plan_mla(&req, &plan) == -1);
    req.k_active = 7u;
    assert(skl2_swa_plan_mla(&req, &plan) == -1);
    req.k_active = 6u;

    req.swa_win = 0u;
    assert(skl2_swa_plan_mla(&req, &plan) == -1);
    req.swa_win = 0x8000u;
    assert(skl2_swa_plan_mla(&req, &plan) == -1);
    req.is_ring = 0u;
    req.swa_win = 0x7FFFu;
    assert(skl2_swa_plan_mla(&req, &plan) == 0);
    req.is_ring = 1u;
    assert(skl2_swa_plan_mla(&req, &plan) == -1);
    req.swa_win = 100u;
    assert(skl2_swa_plan_mla(&req, &plan) == -1);
    req.is_ring = 0u;
    assert(skl2_swa_plan_mla(&req, &plan) == 0);
    assert(plan.loop_gate_slots[0] == 0u);
    assert(((plan.cfg0 >> 63u) & 1u) == 0u);

    req.swa_win = 128u;
    req.is_ring = 3u;
    req.anchor_pos = 127u;
    assert(skl2_swa_plan_mla(&req, &plan) == 0);
    assert(plan.win_lo == 0u);
    assert(plan.win_hi == 133u);

    req.anchor_pos = 128u;
    assert(skl2_swa_plan_mla(&req, &plan) == 0);
    assert(plan.win_lo == 1u);
    assert(plan.win_hi == 134u);

    req.anchor_pos = 200u;
    assert(skl2_swa_plan_mla(&req, &plan) == 0);
    assert(plan.grid_x == 48u);
    assert(plan.block_x == 256u);
    assert(plan.smem_bytes == 18432u);
    assert(plan.win_lo == 73u);
    assert(plan.win_hi == 206u);
    assert((uint32_t)(plan.cfg0 & 0xFFFFFFFFu) == 200u);
    assert(((plan.cfg0 >> 32u) & 0xFFFu) == 64u);
    assert(((plan.cfg0 >> 44u) & 0xFu) == 6u);
    assert(((plan.cfg0 >> 48u) & 0x7FFFu) == 128u);
    assert(((plan.cfg0 >> 63u) & 1u) == 1u);
    assert((uint32_t)(plan.cfg1 & 0xFFFFFFFFu) == 0x3D800000u);
    assert((uint32_t)(plan.cfg1 >> 32u) == 0x3F000000u);
    assert(plan.loop_gate_slots[0] == 1u);
}

int main(void) {
    prove_nvfp_gemv_planner();
    prove_swa_planner();
    printf("PROOF_SKL2_NVFP4_SWA_OK invariants=2\n");
    return 0;
}
