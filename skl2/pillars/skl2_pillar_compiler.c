#include "sparkpipe/spark_skl2_pillars.h"

#include <string.h>

static int32_t has_subslice(
    const uint8_t *hay,
    size_t hay_len,
    const char *needle,
    size_t needle_len)
{
    size_t i = 0u;
    if (needle_len == 0u || hay_len < needle_len)
    {
        return 0;
    }
    for (i = 0u; i <= hay_len - needle_len; ++i)
    {
        if (memcmp(hay + i, needle, needle_len) == 0)
        {
            return 1;
        }
    }
    return 0;
}

static int32_t valid_binary_magic(const uint8_t *img, size_t n)
{
    if (n < 8u)
    {
        return 0;
    }
    if (img[0] == 0x7Fu && img[1] == 'E' && img[2] == 'L' && img[3] == 'F')
    {
        return 1;
    }
    if (img[0] == 'S' && img[1] == 'K' && img[2] == 'L' && img[3] == '2')
    {
        return 1;
    }
    if (img[0] == 0xCFu && img[1] == 0xFAu && img[2] == 0xEDu && img[3] == 0xFEu)
    {
        return 1;
    }
    return 0;
}

int32_t skl2_zero_cuda_elf(const uint8_t *image, size_t image_bytes)
{
    static const char *const k_banned[] = {
        "libcuda",
        "libcudart",
        "libcublas",
        "libnvrtc",
        "libnccl",
        ".nv_fatbin",
        "cudaLaunchKernel",
        "cuLaunchKernel"
    };
    size_t k = 0u;
    if (image == NULL || !valid_binary_magic(image, image_bytes))
    {
        return SKL2_PILLAR_ERR_ARG;
    }
    for (k = 0u; k < sizeof(k_banned) / sizeof(k_banned[0]); ++k)
    {
        if (has_subslice(image, image_bytes, k_banned[k], strlen(k_banned[k])))
        {
            return SKL2_PILLAR_ERR_CUDA_TAINT;
        }
    }
    return SKL2_PILLAR_OK;
}

int32_t skl2_zero_spill_check(const Skl2RegallocBudget *b)
{
    if (b == NULL || b->gpr_budget[1] == 0u || b->gpr_budget[1] > 255u)
    {
        return SKL2_PILLAR_ERR_ARG;
    }
    if (b->lmem_bytes != 0u || b->spill_rw[0] != 0u || b->spill_rw[1] != 0u)
    {
        return SKL2_PILLAR_ERR_SPILL;
    }
    if (b->metal_smem_spills != 0u)
    {
        return SKL2_PILLAR_ERR_SPILL;
    }
    if (b->gpr_budget[0] == 0u || b->gpr_budget[0] > b->gpr_budget[1])
    {
        return SKL2_PILLAR_ERR_SPILL;
    }
    if (b->smem_budget[0] > b->smem_budget[1])
    {
        return SKL2_PILLAR_ERR_SPILL;
    }
    return SKL2_PILLAR_OK;
}

static int32_t check_one_ssa_use(const Skl2CfgGraph *cfg, const Skl2SsaUseSite *u)
{
    uint64_t rbit = 0ULL;
    uint32_t dbit = 0u;
    if (u->reg_id >= cfg->num_regs || u->reg_id >= 64u)
    {
        return 0;
    }
    if (u->def_site[0] >= cfg->num_blocks || u->use_site[0] >= cfg->num_blocks)
    {
        return 0;
    }
    rbit = 1ULL << u->reg_id;
    if ((cfg->def_mask[u->def_site[0]] & rbit) == 0ULL)
    {
        return 0;
    }
    if (u->def_site[0] == u->use_site[0])
    {
        return u->def_site[1] < u->use_site[1] ? 1 : 0;
    }
    dbit = 1u << u->def_site[0];
    return (cfg->dom_mask[u->use_site[0]] & dbit) != 0u ? 1 : 0;
}

int32_t skl2_ssa_dom_check(
    const Skl2CfgGraph *cfg,
    const Skl2SsaUseSite *uses,
    size_t use_count)
{
    uint32_t b = 0u;
    size_t i = 0u;
    if (cfg == NULL || cfg->dom_mask == NULL || cfg->def_mask == NULL)
    {
        return SKL2_PILLAR_ERR_ARG;
    }
    if (cfg->num_blocks == 0u || cfg->num_blocks > 32u || cfg->num_regs > 64u)
    {
        return SKL2_PILLAR_ERR_ARG;
    }
    if (use_count > 0u && uses == NULL)
    {
        return SKL2_PILLAR_ERR_ARG;
    }
    for (b = 0u; b < cfg->num_blocks; ++b)
    {
        if ((cfg->dom_mask[b] & (1u << b)) == 0u)
        {
            return SKL2_PILLAR_ERR_SSA;
        }
    }
    for (i = 0u; i < use_count; ++i)
    {
        if (!check_one_ssa_use(cfg, &uses[i]))
        {
            return SKL2_PILLAR_ERR_SSA;
        }
    }
    return SKL2_PILLAR_OK;
}

static uint64_t union_succ_live_in(
    uint32_t succ_mask,
    uint32_t num_blocks,
    const uint64_t *live_in)
{
    uint64_t acc = 0ULL;
    uint32_t s = 0u;
    for (s = 0u; s < num_blocks; ++s)
    {
        if ((succ_mask & (1u << s)) != 0u)
        {
            acc |= live_in[s];
        }
    }
    return acc;
}

static int32_t liveness_sweep_once(
    const Skl2CfgGraph *cfg,
    uint64_t *live_in,
    uint64_t *live_out)
{
    uint32_t b = 0u;
    int32_t changed = 0;
    for (b = 0u; b < cfg->num_blocks; ++b)
    {
        uint64_t nout = union_succ_live_in(cfg->succ_mask[b], cfg->num_blocks, live_in);
        uint64_t nin = cfg->use_mask[b] | (nout & (~cfg->def_mask[b]));
        if (nout != live_out[b] || nin != live_in[b])
        {
            live_out[b] = nout;
            live_in[b] = nin;
            changed = 1;
        }
    }
    return changed;
}

static int32_t liveness_args_valid(
    const Skl2CfgGraph *cfg,
    const uint64_t *live_in,
    const uint64_t *live_out)
{
    if (cfg == NULL || live_in == NULL || live_out == NULL)
    {
        return 0;
    }
    if (cfg->use_mask == NULL || cfg->def_mask == NULL || cfg->succ_mask == NULL)
    {
        return 0;
    }
    if (cfg->num_blocks == 0u || cfg->num_blocks > 32u || cfg->num_regs > 64u)
    {
        return 0;
    }
    return 1;
}

int32_t skl2c_liveness_analyze(
    const Skl2CfgGraph *cfg,
    uint64_t *live_in,
    uint64_t *live_out)
{
    uint32_t b = 0u;
    uint32_t step = 0u;
    uint32_t limit = 0u;
    if (!liveness_args_valid(cfg, live_in, live_out))
    {
        return SKL2_PILLAR_ERR_ARG;
    }
    for (b = 0u; b < cfg->num_blocks; ++b)
    {
        live_in[b] = 0ULL;
        live_out[b] = 0ULL;
    }
    limit = cfg->num_blocks * (cfg->num_regs + 1u) + 2u;
    while (step < limit && liveness_sweep_once(cfg, live_in, live_out) != 0)
    {
        step++;
    }
    if ((live_in[0] & (~cfg->def_mask[0])) != 0ULL)
    {
        return SKL2_PILLAR_ERR_SSA;
    }
    return SKL2_PILLAR_OK;
}

int32_t skl2c_isel_lower(const Skl2IrInsn *ir, uint32_t *out_hw_opc)
{
    static const uint32_t k_opc_map[6] = {
        0x918u, 0x210u, 0x223u, 0x381u, 0x386u, 0xB1Du
    };
    if (ir == NULL || out_hw_opc == NULL || ir->ir_op > SKL2_IR_BAR_SYNC)
    {
        return SKL2_PILLAR_ERR_ISA;
    }
    if (ir->regs[0] > 255u || ir->regs[1] > 255u || ir->regs[2] > 255u)
    {
        return SKL2_PILLAR_ERR_ISA;
    }
    if (ir->pred[0] >= 8u || ir->pred[1] > 1u)
    {
        return SKL2_PILLAR_ERR_ISA;
    }
    *out_hw_opc = k_opc_map[ir->ir_op];
    return SKL2_PILLAR_OK;
}

int32_t skl2c_encode_insn(const Skl2IrInsn *ir, Skl2SassWord128 *out_word)
{
    uint32_t opc = 0u;
    uint64_t pbits = 0ULL;
    uint64_t ybit = 1ULL;
    int32_t rc = 0;
    if (ir == NULL || out_word == NULL)
    {
        return SKL2_PILLAR_ERR_ISA;
    }
    rc = skl2c_isel_lower(ir, &opc);
    if (rc != SKL2_PILLAR_OK)
    {
        return rc;
    }
    if (ir->sched[0] >= 16u || ir->sched[1] >= 8u || ir->sched[2] >= 8u)
    {
        return SKL2_PILLAR_ERR_ISA;
    }
    if (ir->sched[3] >= 64u || ir->sched[4] >= 16u)
    {
        return SKL2_PILLAR_ERR_ISA;
    }
    pbits = (((uint64_t)ir->pred[1]) << 3u) | ((uint64_t)ir->pred[0]);
    if (ir->sched[0] == 0u || ir->sched[0] > 11u)
    {
        ybit = 0ULL;
    }
    out_word->lo = ((uint64_t)opc)
        | (pbits << 12u)
        | (((uint64_t)ir->regs[0]) << 16u)
        | (((uint64_t)ir->regs[1]) << 24u)
        | (((uint64_t)ir->regs[2]) << 32u);
    out_word->hi = (((uint64_t)ir->sched[0]) << 41u)
        | (ybit << 45u)
        | (((uint64_t)ir->sched[1]) << 46u)
        | (((uint64_t)ir->sched[2]) << 49u)
        | (((uint64_t)ir->sched[3]) << 52u)
        | (((uint64_t)ir->sched[4]) << 58u);
    out_word->sm_arch = 120u;
    out_word->stall_cycles = (uint8_t)ir->sched[0];
    out_word->yield_flag = (uint8_t)ybit;
    return SKL2_PILLAR_OK;
}

int32_t skl2_ast_mdl_score(const Skl2AstMdlInput *inp, uint64_t *out_mdl_score)
{
    uint64_t score = 0ULL;
    size_t i = 0u;
    if (inp == NULL || out_mdl_score == NULL || inp->canon_node_kinds == NULL)
    {
        return SKL2_PILLAR_ERR_ARG;
    }
    if (inp->node_count == 0u || inp->comment_count != 0u || inp->dup_window_hits != 0u)
    {
        return SKL2_PILLAR_ERR_MDL;
    }
    for (i = 0u; i < inp->node_count; ++i)
    {
        score += (uint64_t)(inp->canon_node_kinds[i] & 0xFFu) + 1ULL;
    }
    (void)inp->removed_dead_bytes;
    *out_mdl_score = score;
    return SKL2_PILLAR_OK;
}
