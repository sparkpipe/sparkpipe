#ifndef SPARKPIPE_SPARK_SKL2_NVFP4_SWA_H
#define SPARKPIPE_SPARK_SKL2_NVFP4_SWA_H

#include <stddef.h>
#include <stdint.h>

typedef struct SparkNvfp4GemvReq {
    uint32_t n_in, n_out, k_active, has_rgate;
    float g_scale, rgate;
} SparkNvfp4GemvReq;

typedef struct SparkSwaMlaReq {
    uint32_t anchor_pos, n_heads, k_active, swa_win, is_ring;
    uint32_t sm_scale_bits, rgate_bits;
} SparkSwaMlaReq;

typedef struct SparkNvfp4SwaPlan {
    uint32_t grid_x, block_x, smem_bytes, win_lo, win_hi;
    uint64_t cfg0, cfg1;
    uint32_t loop_gate_slots[6];
} SparkNvfp4SwaPlan;

static inline uint32_t skl2_f32_bits(float val) {
    union {
        float f;
        uint32_t u;
    } cv;
    cv.f = val;
    return cv.u;
}

static inline int32_t skl2_nvfp_plan_gemv(
    const SparkNvfp4GemvReq *req, SparkNvfp4SwaPlan *out) {
    uint32_t nch = 0u;
    float eff = 0.0f;
    if (!req || !out) {
        return -1;
    }
    if (req->n_in == 0u || (req->n_in & 31u) != 0u || req->n_in > 65504u) {
        return -1;
    }
    if (req->n_out == 0u || req->n_out > 131071u) {
        return -1;
    }
    if (req->k_active == 0u || req->k_active > 6u) {
        return -1;
    }
    nch = req->n_in >> 5u;
    eff = (req->has_rgate != 0u) ? (req->g_scale * req->rgate) : req->g_scale;
    out->grid_x = (req->n_out + 3u) >> 2u;
    out->block_x = 128u;
    out->smem_bytes = (req->k_active > 1u ? 6u : 1u) * 2048u;
    out->win_lo = 0u;
    out->win_hi = req->k_active;
    out->cfg0 = (uint64_t)(nch & 0x7FFu)
        | ((uint64_t)(req->n_out & 0x1FFFFu) << 11u)
        | ((uint64_t)(req->k_active & 0xFu) << 28u)
        | ((uint64_t)skl2_f32_bits(eff) << 32u);
    out->cfg1 = (uint64_t)skl2_f32_bits(req->g_scale)
        | ((uint64_t)skl2_f32_bits(req->rgate) << 32u);
    out->loop_gate_slots[0] = (req->has_rgate != 0u) ? 1u : 0u;
    return 0;
}

static inline int32_t skl2_swa_plan_mla(
    const SparkSwaMlaReq *req, SparkNvfp4SwaPlan *out) {
    uint32_t nq = 0u, wlo = 0u;
    if (!req || !out) {
        return -1;
    }
    if (req->n_heads == 0u || req->n_heads > 0xFFFu) {
        return -1;
    }
    if (req->k_active == 0u || req->k_active > 6u) {
        return -1;
    }
    if (req->swa_win == 0u || req->swa_win > 0x7FFFu) {
        return -1;
    }
    if (req->is_ring != 0u && (req->swa_win & (req->swa_win - 1u)) != 0u) {
        return -1;
    }
    nq = req->n_heads * req->k_active;
    if (req->anchor_pos + 1u > req->swa_win) {
        wlo = req->anchor_pos + 1u - req->swa_win;
    }
    out->grid_x = (nq + 7u) >> 3u;
    out->block_x = 256u;
    out->smem_bytes = 18432u;
    out->win_lo = wlo;
    out->win_hi = req->anchor_pos + req->k_active;
    out->cfg0 = (uint64_t)req->anchor_pos
        | ((uint64_t)req->n_heads << 32u)
        | ((uint64_t)req->k_active << 44u)
        | ((uint64_t)req->swa_win << 48u)
        | ((uint64_t)(req->is_ring != 0u ? 1u : 0u) << 63u);
    out->cfg1 = (uint64_t)req->sm_scale_bits
        | ((uint64_t)req->rgate_bits << 32u);
    out->loop_gate_slots[0] = (req->is_ring != 0u) ? 1u : 0u;
    return 0;
}

#endif
