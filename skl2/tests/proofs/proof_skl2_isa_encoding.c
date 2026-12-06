#include "sklc_isa_sm121.h"
#include "sparkpipe/spark_skl2_bundle.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static void prove_skl2_i24_hardware_sentinels(void) {
    assert(ISA_RZ == 0xFFu && ISA_URZ == 0xFFu && ISA_PT == 7u && SKL2_REG_LIMIT == 248u);
    assert(SKL2_UREG_LIMIT == 64u && SKL2_PRED_LIMIT == 8u);
    Skl2Arena a; Skl2Err e;
    skl2_arena_init(&a); memset(&e, 0, sizeof(e)); e.has_jmp = 1;
    if (setjmp(e.jmp) != 0) assert(0);
    const char *src = "kernel[32, 32] k(global u32* d, global u32* s) { reg u32 x = ldg32_stream(ptr_add(s, tid_x(), 4)); stg32(ptr_add(d, tid_x(), 4), x + 1); }";
    Skl2Unit *u = skl2_parse_file(&a, &e, src, "t.skl2");
    Skl2LoweredProg *p = skl2_lower_unit(&a, &e, u, NULL, NULL, 0);
    size_t n = 0u; Skl2KernelImage **img = sklc_compile_program(&a, &e, p, 1, &n);
    assert(n == 1u && img[0]->registers <= SKL2_REG_LIMIT);
    skl2_arena_free(&a);
}

static void prove_skl2_i25_bitfield_disjointness(void) {
    for (uint32_t r = 0u; r < 256u; r++) {
        Skl2Insn i;
        i = isa_encode_iadd3_r(r, 1u, 2u, 3u, 0, 0, 0u, 0, 0u, 0u, 0u);
        assert((i.lo & 0xFFFull) == 0x210ull && ((i.lo >> 16) & 0xFFu) == r && ((i.lo >> 24) & 0xFFu) == 1u && ((i.lo >> 32) & 0xFFu) == 2u && (i.hi & 0xFFu) == 3u);
        i = isa_encode_ffma_r(r, 1u, 2u, 3u, 0u, 0, 0u, 0u, 0u);
        assert((i.lo & 0xFFFull) == 0x223ull && ((i.lo >> 16) & 0xFFu) == r && ((i.lo >> 24) & 0xFFu) == 1u && ((i.lo >> 32) & 0xFFu) == 2u && (i.hi & 0xFFu) == 3u);
        i = isa_encode_ldg(r, 1u, 2u, ISA_LDG_W_32, ISA_CACHE_DEFAULT, 0, 0u, 0, 3u, 4u, 5u, 0u);
        assert((i.lo & 0xFFFull) == 0x981ull && ((i.lo >> 16) & 0xFFu) == r && ((i.lo >> 24) & 0xFFu) == 1u && ((i.lo >> 32) & 0xFFu) == 2u);
        i = isa_encode_stg(1u, r, 2u, ISA_STG_W_32, ISA_STG_CACHE_DEFAULT, 0, 0u, 0, 4u, 5u, 0u);
        assert((i.lo & 0xFFFull) == 0x986ull && ((i.lo >> 24) & 0xFFu) == 1u && ((i.lo >> 32) & 0xFFu) == r && (i.hi & 0xFFu) == 2u);
        i = isa_encode_lds_w(r, 1u, 2u, 0, 0x0800u, 3u, 4u, 5u, 0u);
        assert((i.lo & 0xFFFFull) == 0x7984ull && ((i.lo >> 16) & 0xFFu) == r && ((i.lo >> 24) & 0xFFu) == 1u && ((i.lo >> 32) & 0xFFu) == 2u);
        i = isa_encode_sts(1u, r, 0, 0u, 0, 0, 0, 2u, 4u, 5u, 0u);
        assert((i.lo & 0xFFFull) == 0x988ull && ((i.lo >> 24) & 0xFFu) == 1u && ((i.lo >> 32) & 0xFFu) == r && (i.hi & 0xFFu) == 2u);
        i = isa_encode_ldsm_x4(r, 1u, 0, 0, 3u, 4u, 5u, 0u);
        assert((i.lo & 0xFFFFull) == 0x783Bull && ((i.lo >> 16) & 0xFFu) == r && ((i.lo >> 24) & 0xFFu) == 1u);
        i = isa_encode_hmma_16816_f32_bf16(r, 1u, 2u, 3u, 0, 5u, 0u);
        assert((i.lo & 0xFFFFull) == 0x723Cull && ((i.lo >> 16) & 0xFFu) == r && ((i.lo >> 24) & 0xFFu) == 1u && ((i.lo >> 32) & 0xFFu) == 2u && (i.hi & 0xFFu) == 3u);
    }
}

static void prove_skl2_i26_yield_flag_normalization(void) {
    for (uint32_t st = 0u; st < 16u; st++) for (int yf = 0; yf < 2; yf++) for (uint32_t wr = 0u; wr < 8u; wr++)
        for (uint32_t rd = 0u; rd < 8u; rd++) for (uint32_t wt = 0u; wt < 64u; wt++) for (uint32_t ru = 0u; ru < 16u; ru++) {
            uint64_t c = isa_ctrl_bits(st, yf, wr, rd, wt, ru);
            assert((c & ~0x3FFFFE0000000000ull) == 0ull);
            assert(((c >> 45u) & 1ull) == ((st == 0u || st > 11u || yf) ? 0ull : 1ull));
            assert(((c >> 41u) & 0xFull) == st && ((c >> 46u) & 7ull) == wr && ((c >> 49u) & 7ull) == rd && ((c >> 52u) & 0x3Full) == wt && ((c >> 58u) & 0xFull) == ru);
        }
}

static void prove_skl2_i27_scoreboard_write_wait_closure(void) {
    for (uint32_t wr = 0u; wr < 6u; wr++) {
        Skl2Insn i;
        i = isa_encode_ldg(1u, 2u, 3u, ISA_LDG_W_32, ISA_CACHE_DEFAULT, 0, 0u, 0, wr, 7u, 0u, 0u); assert(((i.hi >> 46u) & 7u) == wr);
        i = isa_encode_lds_w(1u, 2u, 3u, 0, 0x0800u, wr, 7u, 0u, 0u); assert(((i.hi >> 46u) & 7u) == wr);
        i = isa_encode_ldc(1u, 2u, 0x380u, 32u, wr, 7u, 0u, 0u); assert(((i.hi >> 46u) & 7u) == wr);
        i = isa_encode_ldcu(1u, 0x380u, 32u, wr, 0u, 0u); assert(((i.hi >> 46u) & 7u) == wr);
        i = isa_encode_s2r(1u, 2u, wr, 0u, 0u); assert(((i.hi >> 46u) & 7u) == wr);
        i = isa_encode_mufu(1u, 2u, ISA_MUFU_EX2, wr, 0u, 0u); assert(((i.hi >> 46u) & 7u) == wr);
        i = isa_encode_shfl_bfly(1u, 2u, 3u, 31u, wr, 0u, 0u); assert(((i.hi >> 46u) & 7u) == wr);
        i = isa_encode_popc(1u, 2u, wr, 0u, 0u); assert(((i.hi >> 46u) & 7u) == wr);
        i = isa_encode_atomg_u32(1u, 2u, 3u, 4u, ISA_ATOMG_ADD_GPU, 0u, 0, wr, 7u, 0u, 0u); assert(((i.hi >> 46u) & 7u) == wr);
        i = isa_encode_ldgdepbar(wr, 0u, 0u); assert(((i.hi >> 46u) & 7u) == wr);
    }
    Skl2Arena a; Skl2Err e;
    skl2_arena_init(&a); memset(&e, 0, sizeof(e)); e.has_jmp = 1;
    if (setjmp(e.jmp) != 0) assert(0);
    const char *src = "kernel[32, 32] k(global u32* d, global u32* s) { reg u32 x = ldg32_stream(ptr_add(s, tid_x(), 4)); stg32(ptr_add(d, tid_x(), 4), x + 7); }";
    Skl2Unit *u = skl2_parse_file(&a, &e, src, "t.skl2");
    Skl2LoweredProg *p = skl2_lower_unit(&a, &e, u, NULL, NULL, 0);
    size_t n = 0u; Skl2KernelImage **img = sklc_compile_program(&a, &e, p, 1, &n);
    int found_ldg = 0, found_wait = 0; uint32_t ldg_wr = 7u;
    for (size_t j = 0u; j < img[0]->insn_count; j++) {
        Skl2Insn *ins = &img[0]->insns[j];
        if ((ins->lo & 0xFFFull) == 0x981ull) { found_ldg = 1; ldg_wr = (uint32_t)((ins->hi >> 46u) & 7ull); assert(ldg_wr < 6u); }
        else if (found_ldg && (((ins->hi >> 52u) & 0x3Full) & (1ull << ldg_wr)) != 0ull) found_wait = 1;
    }
    assert(found_ldg && found_wait);
    skl2_arena_free(&a);
}

static void prove_skl2_i28_fixed_latency_stalls(void) {
    Skl2Arena a; Skl2Err e;
    skl2_arena_init(&a); memset(&e, 0, sizeof(e)); e.has_jmp = 1;
    if (setjmp(e.jmp) != 0) assert(0);
    const char *src = "kernel[32, 32] k(global u32* d, f32 a, u32 n) { reg f32 x = fma(a, 2.0, 3.0); if (tid_x() < n) { x = fma(x, 1.5, 1.0); stg32(d, f32_as_u32(x)); } }";
    Skl2Unit *u = skl2_parse_file(&a, &e, src, "t.skl2");
    Skl2LoweredProg *p = skl2_lower_unit(&a, &e, u, NULL, NULL, 0);
    size_t n = 0u; Skl2KernelImage **img = sklc_compile_program(&a, &e, p, 1, &n);
    for (size_t j = 0u; j < img[0]->insn_count; j++) {
        Skl2Insn *ins = &img[0]->insns[j];
        uint32_t stall = (uint32_t)((ins->hi >> 41u) & 0xFull);
        if (stall == 0u || stall > 11u) assert(((ins->hi >> 45u) & 1ull) == 0ull);
    }
    skl2_arena_free(&a);
}

static void prove_skl2_i29_branch_and_bssy_displacements(void) {
    static const int64_t deltas[] = { -16, -4, 0, 16, -65536, 65536, -(1LL << 30), (1LL << 30) };
    for (size_t i = 0u; i < sizeof(deltas) / sizeof(deltas[0]); i++) {
        Skl2Insn b = isa_encode_bra(deltas[i], ISA_PT, 0, 5u, 0, 0u);
        uint64_t off4 = ((b.lo >> 16u) & 0xFFull) | (((b.lo >> 34u) & 0x3FFFFFFFull) << 8u) | ((b.hi & 0x3FFFFull) << 38u);
        if ((off4 & (1ull << 55u)) != 0ull) off4 |= ~((1ull << 56u) - 1ull);
        assert((int64_t)off4 * 4 == deltas[i]);
        Skl2Insn s = isa_encode_bssy(deltas[i], 3u, 5u, 0u);
        assert((int32_t)(s.lo >> 32u) == (int32_t)deltas[i] && ((s.lo >> 16u) & 0xFull) == 3ull);
    }
}

static void prove_skl2_i30_lop3_truth_table_equivalence(void) {
    for (uint32_t lut = 0u; lut < 256u; lut++) {
        Skl2Insn i = isa_encode_lop3_r(1u, 2u, 3u, 4u, lut, ISA_PT, 1u, 0u, 0u);
        assert(((i.hi >> 8u) & 0xFFull) == lut);
        i = isa_encode_lop3_i(1u, 2u, 0x12345678u, 4u, lut, ISA_PT, 1u, 0u, 0u);
        assert(((i.hi >> 8u) & 0xFFull) == lut);
    }
    static const uint32_t luts[] = { 0x80u, 0xFEu, 0x96u, 0xCAu };
    for (int l = 0; l < 4; l++) for (uint32_t a = 0u; a < 2u; a++) for (uint32_t b = 0u; b < 2u; b++) for (uint32_t c = 0u; c < 2u; c++) {
        uint32_t lut = luts[l], idx = (a << 2u) | (b << 1u) | c, bit = (lut >> idx) & 1u;
        uint32_t exp = (lut == 0x80u) ? (a & b & c) : (lut == 0xFEu) ? (a | b | c) : (lut == 0x96u) ? (a ^ b ^ c) : (a ? b : c);
        assert(bit == exp);
    }
}

int main(void) {
    prove_skl2_i24_hardware_sentinels();
    prove_skl2_i25_bitfield_disjointness();
    prove_skl2_i26_yield_flag_normalization();
    prove_skl2_i27_scoreboard_write_wait_closure();
    prove_skl2_i28_fixed_latency_stalls();
    prove_skl2_i29_branch_and_bssy_displacements();
    prove_skl2_i30_lop3_truth_table_equivalence();
    printf("PASS proof_skl2_isa_encoding\n");
    return 0;
}
