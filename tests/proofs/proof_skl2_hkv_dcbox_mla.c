#include "sparkpipe/spark_skl2_hkv_mla.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static const char *const k_cited_hkv_family_k[] = {
    "K1", "K2", "K5", "K14"
};

static uint32_t hkv_f32_bits(float val) {
    uint32_t bits = 0u;
    memcpy(&bits, &val, sizeof(bits));
    return bits;
}

static uint16_t hkv_f32_bf16(float val) {
    uint32_t bits = hkv_f32_bits(val);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)(((bits >> 16u) | 0x0040u) & 0xFFFFu);
    }
    return (uint16_t)((bits + 0x7FFFu + ((bits >> 16u) & 1u)) >> 16u);
}

static int32_t prove_hkv_plan_guards_and_cfg(uint32_t scale_bits) {
    SparkHkvSplitReq req_ok = { 1u, 1u, 1u, 0u, scale_bits };
    SparkHkvSplitReq req_zq = { 0u, 8u, 80u, 1u, scale_bits };
    SparkHkvSplitReq req_zb = { 8u, 0u, 80u, 1u, scale_bits };
    SparkHkvSplitPlan plan;
    uint64_t exp_cfg0 = 1u | (1ULL << 16u) | ((uint64_t)scale_bits << 32u);
    if (sizeof(SparkSkl2HkvBox) != SPARK_HKV_BOX_BYTES || sizeof(SparkSkl2HkvBlockDirect) != SPARK_HKV_BLOCK_DIRECT_BYTES) {
        return 1;
    }
    if (hkv_mla_plan_splitk(NULL, &plan) != -1 || hkv_mla_plan_splitk(&req_ok, NULL) != -1) {
        return 2;
    }
    if (hkv_mla_plan_splitk(&req_zq, &plan) != -1 || hkv_mla_plan_splitk(&req_zb, &plan) != -1) {
        return 3;
    }
    if (hkv_mla_plan_splitk(&req_ok, &plan) != 0 || plan.cfg_packed != exp_cfg0) {
        return 4;
    }
    if (plan.grid_x != 1u || plan.grid_y_splits != 1u || plan.reduce_grid_x != 1u || plan.total_part_u32 != 516u) {
        return 5;
    }
    return 0;
}

static int32_t check_one_plan(
    const SparkHkvSplitReq *req, uint32_t gx, uint32_t sp, uint32_t dir_bit) {
    SparkHkvSplitPlan plan;
    uint64_t exp_cfg = (uint64_t)(req->n_cand_blocks & 0xFFFFu)
        | ((uint64_t)(req->n_queries & 0xFFFu) << 16u)
        | ((uint64_t)dir_bit << 28u)
        | ((uint64_t)req->sm_scale_bits << 32u);
    if (hkv_mla_plan_splitk(req, &plan) != 0) {
        return -1;
    }
    if (plan.grid_x != gx || plan.grid_y_splits != sp || plan.reduce_grid_x != req->n_queries) {
        return -1;
    }
    if (plan.total_part_u32 != req->n_queries * sp * SPARK_HKV_PART_STRIDE_U32 || plan.cfg_packed != exp_cfg) {
        return -1;
    }
    return 0;
}

static int32_t prove_hkv_agx_plan_boundaries(void) {
    uint32_t sb = hkv_f32_bits(1.0f / 24.0f);
    SparkHkvSplitReq cases[8] = {
        { 8u, 256u, 1u, 0u, sb },
        { 9u, 256u, 2u, 3u, sb },
        { 16u, 256u, 3u, 1u, sb },
        { 16u, 256u, 80u, 1u, sb },
        { 96u, 256u, 80u, 0u, sb },
        { 8u, 12u, 12u, 1u, sb },
        { 8u, 11u, 12u, 0u, sb },
        { 8u, 256u, 64u, 1u, sb }
    };
    uint32_t exp_gx[8] = { 1u, 2u, 2u, 2u, 12u, 1u, 1u, 1u };
    uint32_t exp_sp[8] = { 1u, 1u, 2u, 40u, 7u, 12u, 11u, 64u };
    uint32_t exp_db[8] = { 0u, 1u, 1u, 1u, 0u, 1u, 0u, 1u };
    SparkHkvSplitReq req_c65 = { 8u, 256u, 65u, 1u, sb };
    SparkHkvSplitReq req_zcore = { 16u, 256u, 0u, 1u, sb };
    if (prove_hkv_plan_guards_and_cfg(sb) != 0 || check_one_plan(&req_c65, 1u, 64u, 1u) != 0
        || check_one_plan(&req_zcore, 2u, 1u, 1u) != 0) {
        return 6;
    }
    for (uint32_t idx = 0u; idx < 8u; ++idx) {
        if (check_one_plan(&cases[idx], exp_gx[idx], exp_sp[idx], exp_db[idx]) != 0) {
            return (int32_t)(10u + idx);
        }
    }
    return 0;
}

static float hkv_box_col_term(const int8_t tok_v[4][8], uint32_t col, float q_val, float scale) {
    int8_t mn = tok_v[0][col];
    int8_t mx = tok_v[0][col];
    for (uint32_t row = 1u; row < 4u; ++row) {
        mn = (tok_v[row][col] < mn) ? tok_v[row][col] : mn;
        mx = (tok_v[row][col] > mx) ? tok_v[row][col] : mx;
    }
    return q_val * (float)((q_val >= 0.0f) ? mx : mn) * scale;
}

static int32_t prove_hkv_dcbox_bound(void) {
    int8_t tok_v[4][8] = {
        { -40, 15, 92, -100, 3, -12, 77, -5 },
        { 12, -80, 14, -20, 61, 44, -30, 19 },
        { -15, 33, -55, 85, -9, 5, 11, 90 },
        { 50, -10, 28, 4, 18, -63, 40, -70 }
    };
    float q_vec[8] = { 0.35f, -0.50f, 0.25f, -0.75f, 0.40f, 0.125f, -0.60f, 0.80f };
    float scale = 0.03125f;
    float ub = 0.0f;
    for (uint32_t col = 0u; col < 8u; ++col) {
        ub += hkv_box_col_term(tok_v, col, q_vec[col], scale);
    }
    for (uint32_t row = 0u; row < 4u; ++row) {
        float dot = 0.0f;
        for (uint32_t col = 0u; col < 8u; ++col) {
            dot += q_vec[col] * (float)tok_v[row][col] * scale;
        }
        if (dot > ub + 1.0e-6f) {
            return 20;
        }
    }
    return 0;
}

static void hkv_lse_step(float sc, float val, float state[3]) {
    float nm = (state[0] > sc) ? state[0] : sc;
    float rf = (state[1] == 0.0f) ? 0.0f : exp2f((state[0] - nm) * 1.4426950408889634f);
    float wt = exp2f((sc - nm) * 1.4426950408889634f);
    state[0] = nm;
    state[1] = state[1] * rf + wt;
    state[2] = state[2] * rf + wt * val;
}

static int32_t prove_hkv_splitk_merge(void) {
    const float scores[16] = {
        1.2f, -0.4f, 2.7f, 0.3f, -1.5f, 3.1f, 0.9f, -0.2f,
        2.4f, 1.8f, -0.9f, 0.5f, 2.9f, -1.1f, 1.4f, 0.7f
    };
    const float vals[16] = {
        0.5f, -1.2f, 0.8f, 1.5f, -0.3f, 2.1f, -0.7f, 0.4f,
        1.1f, -0.9f, 1.7f, -0.5f, 0.6f, 1.9f, -1.4f, 0.2f
    };
    float seq_st[3] = { -1.0e30f, 0.0f, 0.0f };
    for (uint32_t idx = 0u; idx < 16u; ++idx) {
        hkv_lse_step(scores[idx], vals[idx], seq_st);
    }
    uint16_t bf_seq = hkv_f32_bf16(seq_st[2] / seq_st[1]);

    float red_st[3] = { -1.0e30f, 0.0f, 0.0f };
    for (uint32_t sp = 0u; sp < 4u; ++sp) {
        float sp_st[3] = { -1.0e30f, 0.0f, 0.0f };
        for (uint32_t idx = sp; idx < 16u; idx += 4u) {
            hkv_lse_step(scores[idx], vals[idx], sp_st);
        }
        float nm = (red_st[0] > sp_st[0]) ? red_st[0] : sp_st[0];
        float rf = (red_st[1] == 0.0f) ? 0.0f : exp2f((red_st[0] - nm) * 1.4426950408889634f);
        float wf = exp2f((sp_st[0] - nm) * 1.4426950408889634f);
        red_st[0] = nm;
        red_st[1] = red_st[1] * rf + sp_st[1] * wf;
        red_st[2] = red_st[2] * rf + wf * sp_st[2];
    }
    if (hkv_f32_bf16(red_st[2] / red_st[1]) != bf_seq) {
        return 21;
    }
    return 0;
}

int32_t main(void) {
    int32_t rc = 0;
    (void)k_cited_hkv_family_k;
    rc = prove_hkv_agx_plan_boundaries();
    if (rc != 0) {
        return rc;
    }
    rc = prove_hkv_dcbox_bound();
    if (rc != 0) {
        return rc;
    }
    rc = prove_hkv_splitk_merge();
    if (rc != 0) {
        return rc;
    }
    printf("PROOF_SKL2_HKV_DCBOX_MLA_OK invariants=4\n");
    return 0;
}
