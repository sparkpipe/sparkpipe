static Skl2Insn isa_mk_charlie(const SklcIsaArgs *in)
{
    uint64_t lo = 0x7816ull | B8(U_(0), 16) | B8(U_(1), 24) | (((uint64_t)(U_(2) & 0xFFFFu)) << 32u);
    return mk(lo, B8(U_(3), 0) | CR(U_(4), U_(5), U_(6)));
}

static Skl2Insn isa_mk_delta(const SklcIsaArgs *in)
{
    return enc_isetp(0x720Cull, U_(0), U_(1), U_(2) & 0xFFu, U_(3), I_(4), U_(5), U_(6), U_(7));
}

static Skl2Insn isa_mk_echo(const SklcIsaArgs *in)
{
    return enc_isetp(0x780Cull, U_(0), U_(1), U_(2), U_(3), I_(4), U_(5), U_(6), U_(7));
}

static Skl2Insn isa_mk_foxtrot(const SklcIsaArgs *in)
{
    return enc_fsetp(0x720Bull, U_(0), U_(1), U_(2) & 0xFFu, U_(3), U_(4), U_(5), U_(6));
}

static Skl2Insn isa_mk_golf(const SklcIsaArgs *in)
{
    return enc_fsetp(0x780Bull, U_(0), U_(1), isa_f32_bits(in->f), U_(3), U_(4), U_(5), U_(6));
}

static Skl2Insn isa_mk_hotel(const SklcIsaArgs *in)
{
    return enc_sel(0x7807ull, U_(0), U_(1), U_(2), U_(3), I_(4), U_(5), U_(6), U_(7));
}

static Skl2Insn isa_mk_india(const SklcIsaArgs *in)
{
    return enc_sel(0x7207ull, U_(0), U_(1), U_(2) & 0xFFu, U_(3), I_(4), U_(5), U_(6), U_(7));
}

static Skl2Insn isa_mk_juliet(const SklcIsaArgs *in)
{
    return enc_rr(0x7245ull, 0x00201000ull, U_(0), U_(1), 7u, U_(2), U_(3));
}

static Skl2Insn isa_mk_kilo(const SklcIsaArgs *in)
{
    return enc_ffma(0x223ull, U_(0), U_(1), U_(2) & 0xFFu, U_(3), U_(4), I_(5), U_(6), U_(7), U_(8));
}

static Skl2Insn isa_mk_lima(const SklcIsaArgs *in)
{
    return enc_ffma(0x823ull, U_(0), U_(1), isa_f32_bits(in->f), U_(3), U_(4), I_(5), U_(6), U_(7), U_(8));
}

static Skl2Insn isa_ix_alpha(const SklcIsaArgs *in)
{
    uint64_t lo = 0x221ull | PRED(U_(6), I_(7)) | B8(U_(0), 16) | B8(U_(1), 24) | B8(U_(2), 32) | (I_(4)
        ? (1ull << 63u) : 0ull);
    uint64_t hi = (I_(3) ? (1ull << 8u) : 0ull) | (I_(5) ? (1ull << 9u) : 0ull) | CR(U_(8), U_(9), U_(10));
    return mk(lo, hi);
}

static Skl2Insn isa_ix_bravo(const SklcIsaArgs *in)
{
    uint64_t lo = 0x421ull | PRED(U_(4), I_(5)) | B8(U_(0), 16) | B8(U_(1), 24)
        | (((uint64_t)isa_f32_bits(in->f)) << 32u);
    return mk(lo, (I_(3) ? (1ull << 9u) : 0ull) | CR(U_(6), U_(7), U_(8)));
}

static Skl2Insn isa_ix_charlie(const SklcIsaArgs *in)
{
    return enc_fmul(0x220ull, U_(0), U_(1), U_(2) & 0xFFu, 0x00400000ull, U_(3), I_(4), U_(5), U_(6), U_(7));
}

static Skl2Insn isa_ix_delta(const SklcIsaArgs *in)
{
    return enc_fmul(0x820ull, U_(0), U_(1), isa_f32_bits(in->f), I_(5) ? 0x0040C000ull : 0x00400000ull, U_(3),
        I_(4), U_(6), U_(7), U_(8));
}

static Skl2Insn isa_ix_echo(const SklcIsaArgs *in)
{
    uint64_t lo = 0x7209ull | B8(U_(0), 16) | B8(U_(1), 24) | B8(U_(2), 32) | (I_(5) ? (1ull << 62u) : 0ull);
    uint64_t hi = (I_(3) ? 0x07800000ull : 0x03800000ull) | (I_(4) ? (1ull << 9u) : 0ull) | CR(U_(6), U_(7),
        U_(8));
    return mk(lo, hi);
}

static Skl2Insn isa_ix_foxtrot(const SklcIsaArgs *in)
{
    return enc_rr(0x7308ull, (uint64_t)U_(2), U_(0), U_(1), U_(3), U_(4), U_(5));
}

static Skl2Insn isa_ix_golf(const SklcIsaArgs *in)
{
    return enc_f2fp(U_(0), U_(1), U_(2), 0x000010FFull, U_(3), U_(4), U_(5));
}

static Skl2Insn isa_ix_hotel(const SklcIsaArgs *in)
{
    return enc_f2fp(U_(0), U_(1), U_(2), 0x048070FFull, U_(3), U_(4), U_(5));
}

static Skl2Insn isa_ix_india(const SklcIsaArgs *in)
{
    return enc_f2fp(U_(0), U_(1), U_(2), 0x042070FFull, U_(3), U_(4), U_(5));
}

static Skl2Insn isa_ix_juliet(const SklcIsaArgs *in)
{
    return enc_f2fp(U_(0), 0xFFu, U_(1), 0x020402FFull, U_(2), U_(3), U_(4));
}

static Skl2Insn isa_ix_kilo(const SklcIsaArgs *in)
{
    return enc_f2fp(U_(0), 0xFFu, U_(1), I_(2) ? 0x030006FFull : 0x020006FFull, U_(3), U_(4), U_(5));
}

static Skl2Insn isa_ix_lima(const SklcIsaArgs *in)
{
    uint64_t lo = 0x7230ull | B8(U_(0), 16) | (0xFFull << 24u) | B8(U_(1), 32) | ((I_(2) ? 0x30ull
        : 0x20ull) << 56u);
    return mk(lo, 0x00004100ull | CR(U_(3), U_(4), U_(5)));
}

static Skl2Insn isa_kx_alpha(const SklcIsaArgs *in)
{
    return mk(0x7832ull | B8(U_(0), 16) | B8(U_(1), 24) | (((uint64_t)U_(2)) << 32u), 0x00200000ull | CR(U_(3),
        U_(4), U_(5)));
}

static Skl2Insn isa_kx_bravo(const SklcIsaArgs *in)
{
    return mk(0x7232ull | B8(U_(0), 16) | B8(U_(1), 24) | B8(U_(2), 32), 0x00200000ull | CR(U_(3), U_(4), U_(5)));
}

static Skl2Insn isa_kx_charlie(const SklcIsaArgs *in)
{
    return enc_shfl(U_(0), U_(1), U_(2), U_(3), 0x3ull, U_(4), U_(5), U_(6));
}

static Skl2Insn isa_kx_delta(const SklcIsaArgs *in)
{
    return enc_shfl(U_(0), U_(1), U_(2), U_(3), 0x2ull, U_(4), U_(5), U_(6));
}

static Skl2Insn isa_kx_echo(const SklcIsaArgs *in)
{
    return enc_shfl(U_(0), U_(1), U_(2), U_(3), 0x1ull, U_(4), U_(5), U_(6));
}

static Skl2Insn isa_kx_foxtrot(const SklcIsaArgs *in)
{
    uint64_t lo = 0x7589ull | B8(U_(0), 16) | B8(U_(1), 24) | B8(U_(2), 32)
        | (((uint64_t)(U_(3) & 0x1Fu)) << 40u);
    return mk(lo, 0x000E0000ull | CTRL(U_(5), U_(4), 7u, U_(6)));
}

static Skl2Insn isa_kx_golf(const SklcIsaArgs *in)
{
    uint64_t lo = 0x981ull | PRED(U_(6), I_(7)) | B8(U_(0), 16) | B8(U_(1), 24) | B8(U_(2), 32) | B24(I_(5), 40);
    return mk(lo, (uint64_t)U_(4) | (uint64_t)U_(3) | CTRL(U_(10), U_(8), U_(9), U_(11)));
}

static Skl2Insn isa_pack_mem_quad(uint64_t opc_hi, uint32_t r24, uint32_t r32, uint32_t r0, const SklcIsaArgs *in)
{
    uint64_t lo = opc_hi | PRED(U_(5), I_(6)) | B8(U_(0), 16) | B8(r24, 24) | B8(r32, 32);
    return mk(lo, (uint64_t)U_(4) | B8(r0, 0) | CTRL(U_(9), U_(7), U_(8), U_(10)));
}

static Skl2Insn isa_kx_hotel(const SklcIsaArgs *in)
{
    return isa_pack_mem_quad(0x97Eull | (0xFEull << 56u), U_(2), U_(3), U_(1), in);
}

static Skl2Insn isa_kx_india(const SklcIsaArgs *in)
{
    uint64_t lo = 0x986ull | PRED(U_(6), I_(7)) | B8(U_(0), 24) | B8(U_(1), 32) | B24(I_(5), 40);
    return mk(lo, (uint64_t)U_(4) | (uint64_t)U_(3) | B8(U_(2), 0) | CTRL(U_(9), 7u, U_(8), U_(10)));
}

static Skl2Insn isa_kx_juliet(const SklcIsaArgs *in)
{
    uint64_t lo = 0x97Full | PRED(U_(5), I_(6)) | B8(U_(2), 16) | B8(U_(0), 24) | B8(U_(1), 32)
        | (0xF8ull << 56u);
    uint64_t hi = (I_(4) ? 0x0F135800ull : 0x0F121800ull) | B8(U_(3), 0) | CTRL(U_(8), 7u, U_(7), U_(9));
    return mk(lo, hi);
}

static Skl2Insn isa_kx_kilo(const SklcIsaArgs *in)
{
    uint64_t lo = 0x7984ull | B8(U_(0), 16) | B8(U_(1), 24) | B8(U_(2), 32) | B24(I_(3), 40);
    return mk(lo, (uint64_t)U_(4) | CTRL(U_(7), U_(5), U_(6), U_(8)));
}

static Skl2Insn isa_kx_lima(const SklcIsaArgs *in)
{
    uint64_t sz = 0x00000800ull;
    if (I_(5)) { sz = 0x00000C00ull;
    } else if (I_(6)) { sz = 0x00000A00ull;
    } uint64_t opc = U_(7) != ISA_URZ ? 0x988ull : 0x388ull;
    uint64_t hi_u = U_(7) != ISA_URZ ? (0x08000000ull | B8(U_(7), 0)) : 0ull;
    return mk(opc | PRED(U_(3), I_(4)) | B8(U_(0), 24) | B8(U_(1), 32) | B24(I_(2), 40), hi_u | sz
        | CTRL(U_(9), 7u, U_(8), U_(10)));
}

static Skl2Insn isa_rx_alpha(const SklcIsaArgs *in)
{
    return enc_ldsm(U_(0), U_(1), I_(3), I_(2) ? 0x00004200ull : 0x00000200ull, U_(4), U_(5), U_(6), U_(7));
}

static Skl2Insn isa_rx_bravo(const SklcIsaArgs *in)
{
    return enc_ldsm(U_(0), U_(1), I_(2), 0x00000100ull, U_(3), U_(4), U_(5), U_(6));
}

static Skl2Insn isa_rx_charlie(const SklcIsaArgs *in)
{
    uint64_t hi = (I_(4) ? 0x00081000ull : 0x00041800ull) | B8(U_(3), 0) | C0(U_(5), U_(6));
    return mk(0x723Cull | B8(U_(0), 16) | B8(U_(1), 24) | B8(U_(2), 32), hi);
}

static Skl2Insn isa_rx_delta(const SklcIsaArgs *in)
{
    return enc_mma_sf(0x747Aull, I_(7) ? 0x00208000ull : 0ull, U_(0), U_(1), U_(2), U_(3), U_(4), U_(5), U_(6),
        U_(8), U_(9));
}

static Skl2Insn isa_rx_echo(const SklcIsaArgs *in)
{
    return enc_mma_sf(0x747Full, 0x00080000ull, U_(0), U_(1), U_(2), U_(3), U_(4), U_(5), U_(6), U_(7), U_(8));
}

static Skl2Insn isa_rx_foxtrot(const SklcIsaArgs *in)
{
    return enc_ldgsts(0x08181800ull, U_(0), U_(1), U_(2), I_(3), U_(4), I_(5), U_(6), U_(7), U_(8), U_(9));
}

static Skl2Insn isa_rx_golf(const SklcIsaArgs *in)
{
    return enc_ldgsts(0x081A1000ull, U_(0), U_(1), U_(2), I_(3), U_(4), I_(5), U_(6), U_(7), U_(8), U_(9));
}

static Skl2Insn isa_rx_hotel(const SklcIsaArgs *in)
{
    return mk(0x79AFull, CTRL(U_(1), U_(0), 7u, U_(2)));
}

static Skl2Insn isa_rx_india(const SklcIsaArgs *in)
{
    return mk(0x791Aull | (0x8000ull << 32u) | (((uint64_t)(U_(0) & 0x3Fu)) << 38u), C0(U_(1), U_(2)));
}

static Skl2Insn isa_rx_juliet(const SklcIsaArgs *in)
{
    return mk(0x7992ull, (uint64_t)U_(0) | C0(U_(1), U_(2)));
}

static Skl2Insn isa_rx_kilo(const SklcIsaArgs *in)
{
    return mk(0x79ABull, C0(U_(0), U_(1)));
}

static Skl2Insn isa_rx_lima(const SklcIsaArgs *in)
{
    return mk(0x75ABull, C0(U_(0), U_(1)));
}

static Skl2Insn isa_tx_alpha(const SklcIsaArgs *in)
{
    return mk(0x79C7ull, 0x08000000ull | C0(U_(0), U_(1)));
}

static Skl2Insn isa_tx_bravo(const SklcIsaArgs *in)
{
    return mk(0x7DC7ull, 0x08000000ull | C0(U_(0), U_(1)));
}

static Skl2Insn isa_tx_charlie(const SklcIsaArgs *in)
{
    return mk(0x7980ull | B8(U_(0), 16) | B8(U_(1), 24) | B8(U_(2), 32), 0x0C101900ull | CTRL(U_(5), U_(3),
        U_(4), U_(6)));
}

static Skl2Insn isa_tx_delta(const SklcIsaArgs *in)
{
    return mk(0x00000000FF00798Full, 0x02000000ull | C0(U_(0), U_(1)));
}

static Skl2Insn isa_tx_echo(const SklcIsaArgs *in)
{
    return isa_pack_mem_quad(0x9A8ull | (1ull << 63u), U_(1), U_(2), U_(3), in);
}

static Skl2Insn isa_tx_foxtrot(const SklcIsaArgs *in)
{
    uint64_t lo = 0x03A9ull | PRED(U_(5), I_(6)) | B8(U_(0), 16) | B8(U_(1), 24) | B8(U_(2), 32) | B16(I_(4), 40);
    return mk(lo, 0x001EE500ull | B8(U_(3), 0) | CTRL(U_(9), U_(7), U_(8), U_(10)));
}

static Skl2Insn isa_tx_golf(const SklcIsaArgs *in)
{
    uint64_t lo = 0x9A3ull | PRED(U_(5), I_(6)) | B8(U_(0), 16) | B8(U_(1), 24) | B8(U_(2), 32) | (1ull << 63u);
    uint64_t hi = (I_(4) ? 0x0C1EE700ull : 0x0C1EF300ull) | B8(U_(3), 0) | CTRL(U_(9), U_(7), U_(8), U_(10));
    return mk(lo, hi);
}

static Skl2Insn isa_tx_hotel(const SklcIsaArgs *in)
{
    uint64_t lo = 0x9A6ull | PRED(U_(4), I_(5)) | B8(U_(0), 24) | B8(U_(1), 32);
    uint64_t hi = (I_(3) ? 0x0C12E700ull : 0x0C12F300ull) | B8(U_(2), 0) | CTRL(U_(7), 7u, U_(6), U_(8));
    return mk(lo, hi);
}

static Skl2Insn isa_tx_india(const SklcIsaArgs *in)
{
    return mk(0x5B4ull | PRED(U_(2), I_(3)) | B8(U_(1), 24) | B8(U_(0), 32), 0x08008000ull | CTRL(U_(5), 7u,
        U_(4), U_(6)));
}

static Skl2Insn isa_tx_juliet(const SklcIsaArgs *in)
{
    uint64_t lo = 0x75B2ull | (0xFFull << 16u) | B8(U_(0), 24) | B8(U_(1), 32);
    return mk(lo, 0x08000100ull | CTRL(U_(3), 7u, U_(2), U_(4)));
}

static Skl2Insn isa_tx_kilo(const SklcIsaArgs *in)
{
    uint64_t lo = 0x9A7ull | PRED(U_(2), I_(3)) | (0xFFull << 16u) | (0xFFull << 24u) | B8(U_(1), 32);
    return mk(lo, 0x08000000ull | B8(U_(0), 0) | CTRL(U_(5), 7u, U_(4), U_(6)));
}

static Skl2Insn isa_tx_lima(const SklcIsaArgs *in)
{
    uint64_t lo = 0x75A7ull | B8(U_(0) & 7u, 16) | (0xFFull << 24u) | B8(U_(2), 32);
    return mk(lo, 0x08001100ull | B8(U_(1), 0) | CTRL(U_(5), U_(3), U_(4), U_(6)));
}
