#include "spark_megatron_skl2_bridge.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

struct SparkDeviceLibrary { int32_t tag; };
struct SparkDeviceKernel { char name[64]; };
struct SparkDeviceQueue { int32_t q; };
static struct SparkDeviceLibrary g_lib = { 1 };
static struct SparkDeviceKernel g_kerns[64];
static uint32_t g_kern_n = 0u;
static int32_t g_quiet = 1;
static SparkDeviceGrid g_last_grid;

SparkStatus SparkDeviceLibraryLoad(SparkDeviceLibrary **lib, const char *path, const char *owner) {
    (void)owner;
    if (!lib || !path || !path[0]) return SPARK_STATUS_INVALID_ARGUMENT;
    *lib = &g_lib;
    g_kern_n = 0u;
    return SPARK_STATUS_OK;
}
SparkStatus SparkDeviceLibraryUnload(SparkDeviceLibrary *lib) {
    assert(lib == &g_lib);
    return SPARK_STATUS_OK;
}
SparkStatus SparkDeviceKernelCreate(SparkDeviceKernel **k, SparkDeviceLibrary *lib, const char *name) {
    assert(lib == &g_lib && g_kern_n < 64u);
    snprintf(g_kerns[g_kern_n].name, sizeof(g_kerns[g_kern_n].name), "%s", name);
    *k = &g_kerns[g_kern_n++];
    return SPARK_STATUS_OK;
}
SparkStatus SparkDeviceKernelDestroy(SparkDeviceKernel *k) {
    assert(k != NULL);
    return SPARK_STATUS_OK;
}
SparkStatus SparkDeviceKernelLaunch(SparkDeviceQueue *q, const SparkDeviceKernel *k, const SparkDeviceLaunch *l) {
    assert(q != NULL && k != NULL && l != NULL && l->constants != NULL && l->dependent == 1u);
    assert(l->groups.x > 0u && l->groups.x <= 0x7FFFFFFFu);
    assert(l->groups.y > 0u && l->groups.y <= 65535u);
    assert(l->groups.z > 0u && l->groups.z <= 65535u);
    g_last_grid = l->groups;
    if (!g_quiet) {
        printf("%s %u %u %u %u %u\n", k->name, l->threads.x, l->groups.x, l->groups.y, l->groups.z, l->constant_bytes);
    }
    return SPARK_STATUS_OK;
}

int main(void) {
    Skl2TrainBridge br;
    struct SparkDeviceQueue q = { 7 };
    assert(Skl2TrainBridgeOpen(&br, "mock_skl2_train_sm121a.cubin") == SPARK_STATUS_OK);

    Skl2SwigluBwdArgs sw = { 0x1000u, 0x2000u, 0x3000u, 4u, 512u };
    assert(Skl2TrainLaunchSwigluBwd(&br, &q, &sw) == SPARK_STATUS_OK);
    Skl2RopeBwdArgs rp = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 8u, 16u, 64u };
    assert(Skl2TrainLaunchRopeBwd(&br, &q, &rp) == SPARK_STATUS_OK);
    Skl2RmsnormBwdArgs rn = { 0x1000u, 0x2000u, 0x3000u, 0u, 0x5000u, 0x6000u, 12u, 1024u, 1e-6f };
    assert(Skl2TrainLaunchRmsnormBwd(&br, &q, &rn) == SPARK_STATUS_OK);
    Skl2VocabCeKlArgs vc = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, 0x6000u, 6u, 32000u, 8u, 1.0f, 0.5f, 1.0f };
    assert(Skl2TrainLaunchVocabCeKlBwd(&br, &q, &vc) == SPARK_STATUS_OK);
    Skl2AdamwStepArgs ad = { { 0x1000u, 0x2000u, 0x3000u, 1024ull, SPARK_WEIGHTD_ARENA_TRAINABLE, SKL2_TRAIN_REPACK_MXFP8_E4M3 },
                             0x4000u, 0x5000u, 0x6000u, 1e-4f, 0.9f, 0.95f, 1.1f, 1.05f, 1e-8f, 0.01f, 1.0f };
    assert(Skl2TrainLaunchAdamwRepack(&br, &q, &ad) == SPARK_STATUS_OK);
    Skl2MoeCombineBwdArgs mc = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, 0x6000u, 10u, 8u, 2048u };
    assert(Skl2TrainLaunchMoeCombineBwdBounded(&br, &q, &mc, 80u) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchMoeCombineBwd(&br, &q, &mc) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchMoeExpertHist(&br, &q, 0x1000u, 0x2000u, 600u, 256u) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchMoeRouterBiasAuxfree(&br, &q, 0x2000u, 0x3000u, 600u, 256u, 1e-3f, 0.1f) == SPARK_STATUS_OK);
    Skl2FlashMlaBwdArgs fm = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, 0x6000u, 0x7000u, 0x8000u, 0x9000u, 16u, 16u, 8u, 2u, 0.125f, 1u };
    assert(Skl2TrainLaunchFlashMlaFwd(&br, &q, &fm) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchFlashMlaBwd(&br, &q, &fm) == SPARK_STATUS_OK);
    Skl2GdnKdaBwdArgs gd = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, 0x6000u, 0x7000u, 0x8000u, 0x9000u, 0xA000u, 4u, 32u, 64u };
    assert(Skl2TrainLaunchGdnKdaBwd(&br, &q, &gd) == SPARK_STATUS_OK);
    Skl2Mxfp8TransposeQuantArgs tq = { 0x1000u, 0x2000u, 0x3000u, 64u, 96u, 11u, 22u };
    assert(Skl2TrainLaunchMxfp8TransposeQuant(&br, &q, &tq) == SPARK_STATUS_OK);
    Skl2GroupedMmaDesc gm = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, 0x6000u, 8u, 64u, 128u, 64u, 2u };
    assert(Skl2TrainLaunchGroupedMoeBwdDx(&br, &q, &gm) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchGroupedMoeBwdDw(&br, &q, &gm) == SPARK_STATUS_OK);
    SparkDeviceAddress peers[2] = { 0x1000u, 0x2000u };
    assert(Skl2TrainLaunchDeterministicAllreduceF32(&br, &q, peers, 2u, 0x3000u, 512u) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchDeterministicReduceScatterF32(&br, &q, peers, 2u, 1u, 0x3000u, 256u) == SPARK_STATUS_OK);
    Skl2EmbedKtokEngramArgs ek = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, 0x6000u, 16u, 512u, 255u, 4095u, 0.5f, 0.25f };
    assert(Skl2TrainLaunchEmbedKtokEngramVocabFwd(&br, &q, &ek, 32000u) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchEmbedKtokEngramVocabBwd(&br, &q, &ek, 32000u) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchEmbedKtokEngramFwd(&br, &q, &ek) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchEmbedKtokEngramBwd(&br, &q, &ek) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchGradNormSqF32(&br, &q, 0x1000u, 0x2000u, 2048u) == SPARK_STATUS_OK);
    Skl2AdamwBf16ShadowArgs abf = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, 2048u, 1e-4f, 0.9f, 0.95f, 1.1f, 1.05f, 1e-8f, 0.01f, 1.0f };
    assert(Skl2TrainLaunchAdamwBf16Shadow(&br, &q, &abf) == SPARK_STATUS_OK);
    Skl2GqaSpectreeArgs gs = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, 0x6000u, 0x7000u, 0x8000u, 0x9000u, 0xA000u, 0xB000u, 2u, 16u, 24u, 8u, 2u, 2u, 8u, 1u, 0.125f };
    assert(Skl2TrainLaunchGqaSpectreeFwd(&br, &q, &gs) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchGqaSpectreeBwdDq(&br, &q, &gs) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchGqaSpectreeBwdDkv(&br, &q, &gs) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchBf16PackPad64(&br, &q, 0x1000u, 0x2000u, 32u, 96u, 64u) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchF32TransPad64Bf16(&br, &q, 0x1000u, 0x2000u, 96u, 32u, 64u) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchBf16TransPad64(&br, &q, 0x1000u, 0x2000u, 96u, 32u, 64u) == SPARK_STATUS_OK);
    Skl2QmmaBf16GemmArgs qm = { 0x1000u, 0x2000u, 0x3000u, 64u, 64u, 128u, 1.0f, 0.0f };
    assert(Skl2TrainLaunchQmmaNtBf16F32(&br, &q, &qm) == SPARK_STATUS_OK);
    Skl2GraftGemmArgs gf = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 32u, 64u, 128u, 5u, 0u, 8.0f, 1.0f, 0.0f };
    assert(Skl2TrainLaunchGraftGemmFp8NtFwd(&br, &q, &gf) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchGraftGemmInt4NtFwd(&br, &q, &gf) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchArPackF32ToBf16Sys(&br, &q, 0x1000u, 0x2000u, 1000u, 1024u) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchArAccumBf16Sys(&br, &q, 0x1000u, 0x2000u, 128u) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchArUnpackBf16SysToF32(&br, &q, 0x1000u, 0x2000u, 1000u, 0.25f) == SPARK_STATUS_OK);

    g_quiet = 1;
    Skl2AdamwStepArgs ad_ovf = ad;
    ad_ovf.arena.numel = UINT32_MAX;
    assert(Skl2TrainLaunchAdamwRepack(&br, &q, &ad_ovf) == SPARK_STATUS_INVALID_ARGUMENT);
    ad_ovf.arena.numel = (uint64_t)(UINT32_MAX - 30u);
    assert(Skl2TrainLaunchAdamwRepack(&br, &q, &ad_ovf) == SPARK_STATUS_INVALID_ARGUMENT);
    ad_ovf.arena.numel = (uint64_t)(UINT32_MAX - 31u);
    assert(Skl2TrainLaunchAdamwRepack(&br, &q, &ad_ovf) == SPARK_STATUS_OK);
    assert(g_last_grid.x == 16777216u);

    Skl2AdamwStepArgs ad_null = ad; ad_null.grad_f32 = 0u;
    assert(Skl2TrainLaunchAdamwRepack(&br, &q, &ad_null) == SPARK_STATUS_INVALID_ARGUMENT);
    ad_null = ad; ad_null.exp_avg = 0u;
    assert(Skl2TrainLaunchAdamwRepack(&br, &q, &ad_null) == SPARK_STATUS_INVALID_ARGUMENT);
    ad_null = ad; ad_null.exp_avg_sq = 0u;
    assert(Skl2TrainLaunchAdamwRepack(&br, &q, &ad_null) == SPARK_STATUS_INVALID_ARGUMENT);

    Skl2VocabCeKlArgs vc_bad = vc; vc_bad.logits_f32 = 0u;
    assert(Skl2TrainLaunchVocabCeKlBwd(&br, &q, &vc_bad) == SPARK_STATUS_INVALID_ARGUMENT);
    vc_bad = vc; vc_bad.teacher_prob = 0u;
    assert(Skl2TrainLaunchVocabCeKlBwd(&br, &q, &vc_bad) == SPARK_STATUS_INVALID_ARGUMENT);

    Skl2FlashMlaBwdArgs fm_bad = fm; fm_bad.q_f32 = 0u;
    assert(Skl2TrainLaunchFlashMlaFwd(&br, &q, &fm_bad) == SPARK_STATUS_INVALID_ARGUMENT);
    fm_bad = fm; fm_bad.dv_f32 = 0u;
    assert(Skl2TrainLaunchFlashMlaBwd(&br, &q, &fm_bad) == SPARK_STATUS_INVALID_ARGUMENT);

    Skl2GroupedMmaDesc gm_bad = gm; gm_bad.experts = 65536u;
    assert(Skl2TrainLaunchGroupedMoeBwdDx(&br, &q, &gm_bad) == SPARK_STATUS_INVALID_ARGUMENT);
    gm_bad = gm; gm_bad.experts = 256u; gm_bad.split_k = 256u;
    assert(Skl2TrainLaunchGroupedMoeBwdDw(&br, &q, &gm_bad) == SPARK_STATUS_INVALID_ARGUMENT);
    gm_bad = gm; gm_bad.experts = 65537u; gm_bad.split_k = 65537u;
    assert(Skl2TrainLaunchGroupedMoeBwdDw(&br, &q, &gm_bad) == SPARK_STATUS_INVALID_ARGUMENT);
    gm_bad = gm; gm_bad.experts = 255u; gm_bad.split_k = 257u;
    assert(Skl2TrainLaunchGroupedMoeBwdDw(&br, &q, &gm_bad) == SPARK_STATUS_OK);
    assert(g_last_grid.z == 65535u);
    gm_bad = gm; gm_bad.out_f32 = 0u;
    assert(Skl2TrainLaunchGroupedMoeBwdDx(&br, &q, &gm_bad) == SPARK_STATUS_INVALID_ARGUMENT);
    assert(Skl2TrainLaunchGroupedMoeBwdDw(&br, &q, &gm_bad) == SPARK_STATUS_INVALID_ARGUMENT);

    SparkDeviceAddress bad_peers[2] = { 0x1000u, 0u };
    assert(Skl2TrainLaunchDeterministicAllreduceF32(&br, &q, bad_peers, 2u, 0x3000u, 512u) == SPARK_STATUS_INVALID_ARGUMENT);
    assert(Skl2TrainLaunchDeterministicReduceScatterF32(&br, &q, bad_peers, 2u, 1u, 0x3000u, 256u) == SPARK_STATUS_INVALID_ARGUMENT);
    assert(Skl2TrainLaunchDeterministicReduceScatterF32(&br, &q, peers, 2u, 1u, 0x3000u, 0x90000000u) == SPARK_STATUS_INVALID_ARGUMENT);

    Skl2EmbedKtokEngramArgs ek_bad = ek;
    ek_bad.tab_ktok = 0u;
    assert(Skl2TrainLaunchEmbedKtokEngramFwd(&br, &q, &ek_bad) == SPARK_STATUS_INVALID_ARGUMENT);
    ek_bad = ek;
    ek_bad.tab_engram = 0u;
    assert(Skl2TrainLaunchEmbedKtokEngramBwd(&br, &q, &ek_bad) == SPARK_STATUS_INVALID_ARGUMENT);
    assert(Skl2TrainLaunchEmbedKtokEngramVocabFwd(&br, &q, &ek, 0u) == SPARK_STATUS_INVALID_ARGUMENT);
    assert(Skl2TrainLaunchEmbedKtokEngramVocabBwd(&br, &q, &ek, 0u) == SPARK_STATUS_INVALID_ARGUMENT);
    ek_bad = ek;
    ek_bad.k_half_mask = 0xFFFFFFFFu;
    assert(Skl2TrainLaunchEmbedKtokEngramFwd(&br, &q, &ek_bad) == SPARK_STATUS_INVALID_ARGUMENT);
    ek_bad = ek;
    ek_bad.k_half_mask = 0x55555555u;
    assert(Skl2TrainLaunchEmbedKtokEngramBwd(&br, &q, &ek_bad) == SPARK_STATUS_INVALID_ARGUMENT);

    assert(Skl2TrainLaunchMoeCombineBwdBounded(&br, &q, &mc, 0u) == SPARK_STATUS_INVALID_ARGUMENT);

    fm_bad = fm;
    fm_bad.heads = 2u;
    fm_bad.kv_heads = 8u;
    assert(Skl2TrainLaunchFlashMlaFwd(&br, &q, &fm_bad) == SPARK_STATUS_INVALID_ARGUMENT);
    fm_bad = fm;
    fm_bad.heads = 7u;
    fm_bad.kv_heads = 2u;
    assert(Skl2TrainLaunchFlashMlaBwd(&br, &q, &fm_bad) == SPARK_STATUS_INVALID_ARGUMENT);

    Skl2GqaSpectreeArgs gs_bad = gs;
    gs_bad.gqa_shift = 32u;
    assert(Skl2TrainLaunchGqaSpectreeFwd(&br, &q, &gs_bad) == SPARK_STATUS_INVALID_ARGUMENT);
    gs_bad = gs;
    gs_bad.kv_heads = 4u;
    assert(Skl2TrainLaunchGqaSpectreeBwdDkv(&br, &q, &gs_bad) == SPARK_STATUS_INVALID_ARGUMENT);

    Skl2AdamwBf16ShadowArgs abf_bad = abf;
    abf_bad.live_bf16x2 = 0x5001u;
    assert(Skl2TrainLaunchAdamwBf16Shadow(&br, &q, &abf_bad) == SPARK_STATUS_INVALID_ARGUMENT);
    abf_bad.live_bf16x2 = 0x5004u;
    assert(Skl2TrainLaunchAdamwBf16Shadow(&br, &q, &abf_bad) == SPARK_STATUS_OK);

    assert(Skl2TrainLaunchArPackF32ToBf16Sys(&br, &q, 0x1000u, 0x2000u, 0xFFFFFFFCu, 0xFFFFFFFFu) == SPARK_STATUS_OK);
    assert(Skl2TrainLaunchArUnpackBf16SysToF32(&br, &q, 0x1000u, 0x2000u, 0xFFFFFFFFu, 0.5f) == SPARK_STATUS_OK);

    Skl2TrainBridgeClose(&br);
    return 0;
}
