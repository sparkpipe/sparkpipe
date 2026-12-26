#include "sparkpipe/spark_skl2_pillars.h"

#include <math.h>
#include <stdio.h>

static const char *const k_cited_family_t[] = {
    "T1", "T2", "T3", "T4"
};

static int32_t prove_t1_all_32_slots(void)
{
    uint32_t kid = 0u;
    for (kid = 0u; kid < 32u; ++kid)
    {
        Skl2TrainDispatchSpec ds = { 0x200000ULL, { kid, 128u, 4096u, 128u, 0u, 0x100u }, 0u, 1ULL };
        uint32_t gx = 0u;
        if (spark_megatron_skl2_dispatch(&ds, &gx) != SKL2_PILLAR_OK || gx != 128u)
        {
            return 1;
        }
    }
    return 0;
}

static int32_t prove_t2_adjoint_identities(void)
{
    double x[4] = { 0.75, -1.25, -0.40, 2.10 };
    double dx[4] = { 0.30, -0.50, 0.80, 0.15 };
    double dy[4] = { -0.90, 0.60, 0.25, -0.70 };
    double err0 = 1.0;
    double err1 = 1.0;
    Skl2AdjointProbe p0 = { 0u, 4u, x, dx, dy, 1.0e-12 };
    Skl2AdjointProbe p1 = { 1u, 4u, x, dx, dy, 1.0e-12 };
    if (skl2_train_verify_backward_adjoint(&p0, &err0) != SKL2_PILLAR_OK || err0 > 1.0e-12)
    {
        return 2;
    }
    if (skl2_train_verify_backward_adjoint(&p1, &err1) != SKL2_PILLAR_OK || err1 > 1.0e-12)
    {
        return 3;
    }
    return 0;
}

static int32_t prove_t3_step0_zero_drift(void)
{
    float base[4] = { 1.25f, -0.75f, 3.50f, 0.125f };
    float deltas[16] = {
        9.0f, -4.0f, 2.0f, 7.0f,
        -3.0f, 5.0f, 8.0f, -1.0f,
        6.0f, 1.0f, -9.0f, 4.0f,
        -2.0f, 3.0f, 11.0f, -6.0f
    };
    float alpha[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    float out[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    double kl = 1.0;
    Kllm6UpcycleBank bank = { base, deltas, alpha, out, 4u, 4u };
    if (kllm6_upcycle_init_zero_drift(&bank, &kl) != SKL2_PILLAR_OK || kl != 0.0)
    {
        return 4;
    }
    return 0;
}

static int32_t prove_t4_online_flash_kl(void)
{
    float z_a[4] = { 2.0f, 0.5f, -1.0f, 1.2f };
    float z_b[4] = { 102.0f, 100.5f, 99.0f, 101.2f };
    uint32_t tidx[2] = { 0u, 3u };
    float tprob[2] = { 0.7f, 0.3f };
    float dl_a[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float dl_b[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float loss_a = 0.0f;
    float loss_b = 0.0f;
    float gsum = 0.0f;
    uint32_t j = 0u;
    Skl2FlashKlSpec sa = { z_a, tidx, tprob, dl_a, { 4u, 0u, 2u }, { 1.0f, 0.5f, 1.0f } };
    Skl2FlashKlSpec sb = { z_b, tidx, tprob, dl_b, { 4u, 0u, 2u }, { 1.0f, 0.5f, 1.0f } };
    if (skl2_flash_kl_forward_backward(&sa, &loss_a) != SKL2_PILLAR_OK
        || skl2_flash_kl_forward_backward(&sb, &loss_b) != SKL2_PILLAR_OK)
    {
        return 5;
    }
    if (fabsf(loss_a - loss_b) > 1.0e-5f)
    {
        return 6;
    }
    for (j = 0u; j < 4u; ++j)
    {
        gsum += dl_a[j];
        if (fabsf(dl_a[j] - dl_b[j]) > 1.0e-5f)
        {
            return 7;
        }
    }
    if (fabsf(gsum) > 1.0e-5f)
    {
        return 8;
    }
    return 0;
}

int32_t main(void)
{
    int32_t rc = 0;
    (void)k_cited_family_t;
    rc = prove_t1_all_32_slots();
    if (rc != 0)
    {
        return rc;
    }
    rc = prove_t2_adjoint_identities();
    if (rc != 0)
    {
        return rc;
    }
    rc = prove_t3_step0_zero_drift();
    if (rc != 0)
    {
        return rc;
    }
    rc = prove_t4_online_flash_kl();
    if (rc != 0)
    {
        return rc;
    }
    printf("PROOF_SKL2_FAMILY_T_OK invariants=4\n");
    return 0;
}
