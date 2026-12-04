#!/usr/bin/env python3
"""Synthetic round-trip pack + verify + C11 stage loader & adapter tests for:
  1. LingSante-3.1-Flash (MXFP4 & FP8)
  2. LingSante-3.1-Air-VL (MXFP4 & BF16)
  3. DaisyRose-27B (FP8 with BF16 scales & BF16, uneven block-aligned TP sharding)
  4. Intern-S2-397B (BF16 MoE with F32 linear_attn.norm.weight)
"""
import hashlib
import json
import os
import pathlib
import struct
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACK = ROOT / "build" / "sparkpipe_pack"
CC = os.environ.get("CC", "cc")
EXT = "dylib" if os.uname().sysname == "Darwin" else "so"


def f32_to_bf16_u16(val: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", val))[0]
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF


def bf16_u16_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u << 16))[0]


def e4m3_to_f32(b: int) -> float:
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0xF
    man = b & 0x7
    if exp == 0:
        return sign * (man / 8.0) * (2.0 ** -6)
    if exp == 15 and man == 7:
        return float("nan")
    return sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))


def bf16_bytes(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}H", *(f32_to_bf16_u16(v) for v in vals))


def f32_bytes(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def write_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header = {}
    chunks = []
    off = 0
    for name in sorted(tensors):
        dtype, shape, raw = tensors[name]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hb) % 8)) % 8
    hb += b" " * pad
    with open(path, "wb") as fp:
        fp.write(struct.pack("<Q", len(hb)))
        fp.write(hb)
        for ch in chunks:
            fp.write(ch)


def read_sp_pack(path: pathlib.Path) -> tuple[dict, dict[str, dict], bytes]:
    raw = path.read_bytes()
    magic, ver, hlen = struct.unpack_from("<4sIQ", raw, 0)
    assert magic == b"SPNP" and ver == 1 and hlen > 0, (magic, ver, hlen)
    hdr = json.loads(raw[16 : 16 + hlen].decode("utf-8"))
    pstart = (16 + hlen + 127) & ~127
    return hdr["config"], hdr["tensors"], raw[pstart:]


def make_fp8_block128(rows: int, cols: int, seed: int) -> tuple[bytes, list[float], list[int]]:
    blk = 128
    sr = (rows + blk - 1) // blk
    sc = (cols + blk - 1) // blk
    palette = bytes([0x38, 0x3A, 0x3C, 0x40, 0xB8, 0xBA, 0xBC, 0xC0])
    row_pats = [bytes(palette[(seed + r * 3 + c * 5) & 7] for c in range(cols)) for r in range(8)]
    w_bytes = b"".join(row_pats[r & 7] for r in range(rows))
    scales = [0.0625 * (1 + ((seed + rb * 7 + cb * 11) % 13)) for rb in range(sr) for cb in range(sc)]
    return w_bytes, scales, [sr, sc]


def make_mxfp4_i8(rows: int, cols: int, seed: int) -> tuple[bytes, bytes]:
    wb = bytes(((seed + r * 13 + c * 7) & 0xFF) for r in range(rows) for c in range(cols // 2))
    sb = bytes((120 + ((seed + r * 5 + g * 3) % 15)) for r in range(rows) for g in range(cols // 32))
    return wb, sb


def make_synthetic_ling(
    src_dir: pathlib.Path,
    *,
    is_vl: bool,
    expert_mode: str,
    linear_fp8: bool,
    mixed_mla_bf16: bool = False,
) -> dict:
    H = 256
    V = 256
    L = 6 if is_vl else 8
    PERIOD = 6 if is_vl else 8
    PHASE = PERIOD - 1
    DENSE_L = 1
    HEADS = 4 if is_vl else 8
    KDA_DIM = 128
    CONV = 4
    Q_LORA = 0 if is_vl else 128
    KV_LORA = 512
    QK_NOPE = 128
    QK_ROPE = 64
    QK_DIM = QK_NOPE + QK_ROPE
    V_DIM = 128
    SLOT = KV_LORA + QK_ROPE
    DENSE_I = 512
    MOE_I = 256
    SHARED_I = 192 if is_vl else 256
    EXPERTS = 16
    TOP_K = 8

    tc = {
        "hidden_size": H,
        "num_hidden_layers": L,
        "first_k_dense_replace": DENSE_L,
        "vocab_size": V,
        "layer_group_size": PERIOD,
        "num_attention_heads": HEADS,
        "head_dim": KDA_DIM,
        "short_conv_kernel_size": CONV,
        "q_lora_rank": Q_LORA if Q_LORA else None,
        "kv_lora_rank": KV_LORA,
        "qk_nope_head_dim": QK_NOPE,
        "qk_rope_head_dim": QK_ROPE,
        "v_head_dim": V_DIM,
        "intermediate_size": DENSE_I,
        "moe_intermediate_size": MOE_I,
        "moe_shared_expert_intermediate_size": SHARED_I,
        "num_experts": EXPERTS,
        "num_experts_per_tok": TOP_K,
    }
    if is_vl:
        cfg = {"architectures": ["BailingMoeV3VLForConditionalGeneration"], "model_type": "bailing_moe_v3_vl", "text_config": tc}
    else:
        cfg = {"architectures": ["BailingMoeV3ForCausalLM"], "model_type": "bailing_hybrid", **tc}
    (src_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    if is_vl:
        tensors["model.visual.patch_embed.proj.weight"] = ("BF16", [16, 16], bytes(16 * 16 * 2))
        tensors["linear_proj.0.weight"] = ("BF16", [16, 16], bytes(16 * 16 * 2))
    else:
        tensors[f"model.layers.{L}.input_layernorm.weight"] = ("BF16", [H], bytes(H * 2))

    tensors["model.word_embeddings.weight"] = ("BF16", [V, H], bf16_bytes([((r * 7 + c) % 19 - 9) * 0.0625 for r in range(V) for c in range(H)]))
    tensors["lm_head.weight"] = ("BF16", [V, H], bf16_bytes([((r * 5 + c * 3) % 17 - 8) * 0.0625 for r in range(V) for c in range(H)]))
    head_norm_vals = [1.0 + (c % 13) * 0.0625 for c in range(H)]
    tensors["model.norm.weight"] = ("BF16", [H], bf16_bytes(head_norm_vals))

    def add_lin(pfx: str, rows: int, cols: int, seed: int, fp8: bool) -> tuple:
        if fp8:
            wb, sc, sc_sh = make_fp8_block128(rows, cols, seed)
            tensors[f"{pfx}.weight"] = ("F8_E4M3", [rows, cols], wb)
            tensors[f"{pfx}.weight_scale_inv"] = ("F32", sc_sh, f32_bytes(sc))
            return (wb, sc)
        vals = [((seed + r * 3 + c * 5) % 23 - 11) * 0.0625 for r in range(rows) for c in range(cols)]
        raw = bf16_bytes(vals)
        tensors[f"{pfx}.weight"] = ("BF16", [rows, cols], raw)
        return (raw, None)

    saved = {"tc": tc, "head_norm": [bf16_u16_to_f32(f32_to_bf16_u16(v)) for v in head_norm_vals]}
    for l in range(L):
        lp = f"model.layers.{l}"
        tensors[f"{lp}.input_layernorm.weight"] = ("BF16", [H], bf16_bytes([1.0 + 0.0625 * l] * H))
        tensors[f"{lp}.post_attention_layernorm.weight"] = ("BF16", [H], bf16_bytes([0.875 + 0.0625 * l] * H))
        if (l % PERIOD) == PHASE:
            if Q_LORA:
                add_lin(f"{lp}.attention.q_a_proj", Q_LORA, H, 10 + l, linear_fp8)
                tensors[f"{lp}.attention.q_a_layernorm.weight"] = ("BF16", [Q_LORA], bf16_bytes([1.125] * Q_LORA))
                add_lin(f"{lp}.attention.q_b_proj", HEADS * QK_DIM, Q_LORA, 11 + l, linear_fp8)
            else:
                add_lin(f"{lp}.attention.q_proj", HEADS * QK_DIM, H, 12 + l, linear_fp8)
            kva_fp8 = linear_fp8 and not mixed_mla_bf16
            add_lin(f"{lp}.attention.kv_a_proj_with_mqa", SLOT, H, 13 + l, kva_fp8)
            tensors[f"{lp}.attention.kv_a_layernorm.weight"] = ("BF16", [KV_LORA], bf16_bytes([1.25] * KV_LORA))
            kvb = add_lin(f"{lp}.attention.kv_b_proj", HEADS * (QK_NOPE + V_DIM), KV_LORA, 14 + l, kva_fp8)
            saved["mla_layer"] = l
            saved["kvb"] = kvb
            saved["kvb_fp8"] = kva_fp8
            add_lin(f"{lp}.attention.g_proj", HEADS, H, 15 + l, False)
            add_lin(f"{lp}.attention.dense", H, HEADS * V_DIM, 16 + l, linear_fp8)
        else:
            kda_tot = HEADS * KDA_DIM
            for nm, sd in (("q_proj", 20), ("k_proj", 21), ("v_proj", 22), ("f_proj", 23), ("g_proj", 24)):
                add_lin(f"{lp}.attention.{nm}", kda_tot, H, sd + l, linear_fp8)
            add_lin(f"{lp}.attention.b_proj", HEADS, H, 25 + l, False)
            for nm in ("q_conv1d", "k_conv1d", "v_conv1d"):
                tensors[f"{lp}.attention.{nm}.weight"] = ("BF16", [kda_tot, 1, CONV], bf16_bytes([0.25] * (kda_tot * CONV)))
            tensors[f"{lp}.attention.A_log"] = ("F32", [HEADS], f32_bytes([0.5 + 0.1 * h for h in range(HEADS)]))
            tensors[f"{lp}.attention.dt_bias"] = ("F32", [kda_tot], f32_bytes([0.125] * kda_tot))
            tensors[f"{lp}.attention.o_norm.weight"] = ("BF16", [KDA_DIM], bf16_bytes([1.0] * KDA_DIM))
            add_lin(f"{lp}.attention.o_proj", H, kda_tot, 26 + l, linear_fp8)
        if l < DENSE_L:
            add_lin(f"{lp}.mlp.gate_proj", DENSE_I, H, 30 + l, linear_fp8)
            add_lin(f"{lp}.mlp.up_proj", DENSE_I, H, 31 + l, linear_fp8)
            add_lin(f"{lp}.mlp.down_proj", H, DENSE_I, 32 + l, linear_fp8)
        else:
            add_lin(f"{lp}.mlp.gate", EXPERTS, H, 40 + l, False)
            tensors[f"{lp}.mlp.gate.expert_bias"] = ("F32", [EXPERTS], f32_bytes([-0.25 + 0.0625 * e for e in range(EXPERTS)]))
            add_lin(f"{lp}.mlp.shared_experts.gate_proj", SHARED_I, H, 41 + l, linear_fp8)
            add_lin(f"{lp}.mlp.shared_experts.up_proj", SHARED_I, H, 42 + l, linear_fp8)
            add_lin(f"{lp}.mlp.shared_experts.down_proj", H, SHARED_I, 43 + l, linear_fp8)
            for e in range(EXPERTS):
                for part, out_d, in_d, sd in (
                    ("gate_proj", MOE_I, H, 100),
                    ("up_proj", MOE_I, H, 200),
                    ("down_proj", H, MOE_I, 300),
                ):
                    epfx = f"{lp}.mlp.experts.{e}.{part}"
                    if expert_mode == "mxfp4":
                        wb, sb = make_mxfp4_i8(out_d, in_d, sd + l * 32 + e)
                        tensors[f"{epfx}.weight"] = ("I8", [out_d, in_d // 2], wb)
                        tensors[f"{epfx}.weight_scale_inv"] = ("F8_E8M0", [out_d, in_d // 32], sb)
                        if l == DENSE_L and e == 0 and part == "gate_proj":
                            saved["mxfp4_e0_w"] = wb
                            saved["mxfp4_e0_s"] = sb
                    elif expert_mode == "fp8":
                        add_lin(epfx, out_d, in_d, sd + l * 32 + e, True)
                    else:
                        add_lin(epfx, out_d, in_d, sd + l * 32 + e, False)

    write_safetensors(src_dir / "model.safetensors", tensors)
    return saved


def make_synthetic_qwen35(src_dir: pathlib.Path, *, has_moe: bool, is_fp8: bool) -> dict:
    H = 256
    V = 256
    L = 4
    PERIOD = 4
    PHASE = 3
    HEADS = 8
    KV_HEADS = 4
    HD = 256
    GDN_KH = 4
    GDN_VH = 8
    GDN_KD = 128
    GDN_VD = 128
    DENSE_I = 768  # 6 blocks of 128 -> uneven across TP=4 (ranks 0,1: 256; ranks 2,3: 128 + 128 pad)
    EXPERTS = 16
    TOP_K = 4
    MOE_I = 128
    SHARED_I = 128

    tc = {
        "hidden_size": H,
        "num_hidden_layers": L,
        "vocab_size": V,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HD,
        "full_attention_interval": PERIOD,
        "linear_num_key_heads": GDN_KH,
        "linear_num_value_heads": GDN_VH,
        "linear_key_head_dim": GDN_KD,
        "linear_value_head_dim": GDN_VD,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    }
    if has_moe:
        tc.update({"num_experts": EXPERTS, "num_experts_per_tok": TOP_K, "moe_intermediate_size": MOE_I, "shared_expert_intermediate_size": SHARED_I})
        arch = "Qwen3_5MoeForConditionalGeneration"
    else:
        tc["intermediate_size"] = DENSE_I
        arch = "Qwen3_5ForConditionalGeneration"
    cfg = {"architectures": [arch], "text_config": tc}
    (src_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    pfx = "model.language_model."
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    tensors["model.visual.patch_embed.proj.weight"] = ("BF16", [16, 16], bytes(16 * 16 * 2))
    tensors["mtp.fc.weight"] = ("BF16", [16, 16], bytes(16 * 16 * 2))
    tensors[f"{pfx}embed_tokens.weight"] = ("BF16", [V, H], bf16_bytes([((r * 3 + c) % 15 - 7) * 0.0625 for r in range(V) for c in range(H)]))
    tensors["lm_head.weight"] = ("BF16", [V, H], bf16_bytes([((r * 7 + c) % 13 - 6) * 0.0625 for r in range(V) for c in range(H)]))
    raw_hnorm = [0.125 + (c % 9) * 0.0625 for c in range(H)]
    tensors[f"{pfx}norm.weight"] = ("BF16", [H], bf16_bytes(raw_hnorm))

    def add_lin(name: str, rows: int, cols: int, seed: int, fp8: bool) -> None:
        if fp8:
            wb, sc, sc_sh = make_fp8_block128(rows, cols, seed)
            tensors[f"{name}.weight"] = ("F8_E4M3", [rows, cols], wb)
            # DaisyRose-27B FP8 stores weight_scale_inv as BF16!
            tensors[f"{name}.weight_scale_inv"] = ("BF16", sc_sh, bf16_bytes(sc))
        else:
            vals = [((seed + r * 3 + c * 5) % 19 - 9) * 0.0625 for r in range(rows) for c in range(cols)]
            tensors[f"{name}.weight"] = ("BF16", [rows, cols], bf16_bytes(vals))

    gdn_norm_vals = [0.75 + 0.0625 * (i % 8) for i in range(GDN_VD)]
    a_log_vals = [0.25 + 0.125 * h for h in range(GDN_VH)]
    for l in range(L):
        lp = f"{pfx}layers.{l}"
        tensors[f"{lp}.input_layernorm.weight"] = ("BF16", [H], bf16_bytes([0.25 + 0.0625 * l] * H))
        tensors[f"{lp}.post_attention_layernorm.weight"] = ("BF16", [H], bf16_bytes([0.5 + 0.0625 * l] * H))
        if (l % PERIOD) == PHASE:
            add_lin(f"{lp}.self_attn.q_proj", 2 * HEADS * HD, H, 10 + l, is_fp8)
            add_lin(f"{lp}.self_attn.k_proj", KV_HEADS * HD, H, 11 + l, is_fp8)
            add_lin(f"{lp}.self_attn.v_proj", KV_HEADS * HD, H, 12 + l, is_fp8)
            add_lin(f"{lp}.self_attn.o_proj", H, HEADS * HD, 13 + l, is_fp8)
            tensors[f"{lp}.self_attn.q_norm.weight"] = ("BF16", [HD], bf16_bytes([0.125] * HD))
            tensors[f"{lp}.self_attn.k_norm.weight"] = ("BF16", [HD], bf16_bytes([0.25] * HD))
        else:
            tot_qk = GDN_KH * GDN_KD
            tot_v = GDN_VH * GDN_VD
            add_lin(f"{lp}.linear_attn.in_proj_qkv", 2 * tot_qk + tot_v, H, 20 + l, is_fp8)
            add_lin(f"{lp}.linear_attn.in_proj_z", tot_v, H, 21 + l, is_fp8)
            add_lin(f"{lp}.linear_attn.out_proj", H, tot_v, 22 + l, is_fp8)
            add_lin(f"{lp}.linear_attn.in_proj_b", GDN_VH, H, 23 + l, False)
            add_lin(f"{lp}.linear_attn.in_proj_a", GDN_VH, H, 24 + l, False)
            tensors[f"{lp}.linear_attn.conv1d.weight"] = ("BF16", [2 * tot_qk + tot_v, 1, 4], bf16_bytes([0.25] * ((2 * tot_qk + tot_v) * 4)))
            # Intern-S2-397B stores linear_attn.norm.weight as F32; DaisyRose-27B FP8 stores A_log as BF16!
            if has_moe:
                tensors[f"{lp}.linear_attn.norm.weight"] = ("F32", [GDN_VD], f32_bytes(gdn_norm_vals))
                tensors[f"{lp}.linear_attn.A_log"] = ("F32", [GDN_VH], f32_bytes(a_log_vals))
            else:
                tensors[f"{lp}.linear_attn.norm.weight"] = ("BF16", [GDN_VD], bf16_bytes(gdn_norm_vals))
                tensors[f"{lp}.linear_attn.A_log"] = ("BF16" if is_fp8 else "F32", [GDN_VH], bf16_bytes(a_log_vals) if is_fp8 else f32_bytes(a_log_vals))
            tensors[f"{lp}.linear_attn.dt_bias"] = ("BF16", [GDN_VH], bf16_bytes([0.5] * GDN_VH))
        if has_moe:
            add_lin(f"{lp}.mlp.gate", EXPERTS, H, 30 + l, False)
            add_lin(f"{lp}.mlp.shared_expert_gate", 1, H, 31 + l, False)
            add_lin(f"{lp}.mlp.shared_expert.gate_proj", SHARED_I, H, 32 + l, False)
            add_lin(f"{lp}.mlp.shared_expert.up_proj", SHARED_I, H, 33 + l, False)
            add_lin(f"{lp}.mlp.shared_expert.down_proj", H, SHARED_I, 34 + l, False)
            for e in range(EXPERTS):
                add_lin(f"{lp}.mlp.experts.{e}.gate_proj", MOE_I, H, 100 + l * 32 + e, False)
                add_lin(f"{lp}.mlp.experts.{e}.up_proj", MOE_I, H, 200 + l * 32 + e, False)
                add_lin(f"{lp}.mlp.experts.{e}.down_proj", H, MOE_I, 300 + l * 32 + e, False)
        else:
            add_lin(f"{lp}.mlp.gate_proj", DENSE_I, H, 40 + l, is_fp8)
            add_lin(f"{lp}.mlp.up_proj", DENSE_I, H, 41 + l, is_fp8)
            add_lin(f"{lp}.mlp.down_proj", H, DENSE_I, 42 + l, is_fp8)

    write_safetensors(src_dir / "model.safetensors", tensors)
    return {
        "tc": tc,
        "head_norm_expect": [1.0 + bf16_u16_to_f32(f32_to_bf16_u16(v)) for v in raw_hnorm],
        "gdn_norm_expect": [f32_to_bf16_u16(v) for v in gdn_norm_vals],
        "a_log_expect": [bf16_u16_to_f32(f32_to_bf16_u16(v)) for v in a_log_vals],
    }


LING_LOADER_CHECK_C = r"""
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_model_serving_adapter.h"
#include "sparkpipe/spark_named_pack.h"
#include "sparkpipe/spark_weight_codec.h"
#include "ling_stage.h"

static int verify_pack_with_ling(const char *pack_path, uint32_t is_vl, uint32_t tp, uint32_t rank, uint32_t lin_codec)
{
    static LingState state;
    LingConfig cfg;
    SparkGpuStageSpec spec;
    SparkStageRunnerConfiguration conf;
    SparkStageRunnerModelGeometry geom;
    CudaStageTensors tensors;
    uint32_t l, i;

    memset(&state, 0, sizeof(state));
    memset(&cfg, 0, sizeof(cfg));
    memset(&spec, 0, sizeof(spec));
    memset(&conf, 0, sizeof(conf));
    memset(&geom, 0, sizeof(geom));

    cfg.tp_degree = tp; cfg.hidden = 256u; cfg.layers = is_vl ? 6u : 8u; cfg.vocab = 256u;
    cfg.period = is_vl ? 6u : 8u; cfg.phase = cfg.period - 1u; cfg.dense_layers = 1u;
    cfg.kda_heads = is_vl ? 4u : 8u; cfg.kda_dim = 128u; cfg.conv = 4u;
    cfg.mla_heads = is_vl ? 4u : 8u; cfg.nope = 128u; cfg.rope = 64u; cfg.value_dim = 128u;
    cfg.latent = 512u; cfg.q_lora = is_vl ? 0u : 128u;
    cfg.experts = 16u; cfg.local_experts = 16u / tp; cfg.top_k = 8u; cfg.groups = 8u; cfg.topk_groups = 4u;
    cfg.moe_inter = 256u; cfg.shared_rows = 64u; cfg.verify_rows = 256u; cfg.page_slots = 64u;
    cfg.attention = LING_ATTENTION_MLA; cfg.norm_epsilon = LG_EPSILON;
    cfg.tag = "test_ling"; cfg.name = "test_ling"; cfg.report_tag = "TEST-LING";

    spec.cfg = &cfg;
    state.pack.base.spec = &spec;
    state.pack.base.tp_degree = tp; state.pack.base.tp_rank = rank;
    state.pack.base.max_rows = 32u; state.pack.base.slots = 4u;
    conf.tp_degree = tp; conf.tp_rank = rank; conf.linear_weight_codec = lin_codec;

    if (LingAccepts(&conf) != 1u) { fprintf(stderr, "FAIL LingAccepts\n"); return 1; }
    if (SparkNamedPackOpen(pack_path, SPARK_NAMED_PACK_MAGIC, SPARK_NAMED_PACK_VERSION, SPARK_NAMED_PACK_ALIGNMENT, &state.pack.pack) != SPARK_STATUS_OK)
        { fprintf(stderr, "FAIL open %s\n", pack_path); return 1; }
    if (LingConfigFn(&state, &conf) != SPARK_STATUS_OK) { fprintf(stderr, "FAIL LingConfigFn %s\n", pack_path); return 1; }
    if (LingShapeFn(&state) != SPARK_STATUS_OK) { fprintf(stderr, "FAIL LingShapeFn\n"); return 1; }
    if (LingPlan(&state, 0, 0u) == 0u) { fprintf(stderr, "FAIL LingPlan\n"); return 1; }
    if (LingHeadFn(&state, &geom) != SPARK_STATUS_OK) { fprintf(stderr, "FAIL LingHeadFn %s\n", pack_path); return 1; }
    for (l = 0u; l < cfg.layers; ++l)
    {
        memset(&tensors, 0, sizeof(tensors));
        if (LingLayerTensorsFn(&state, l, &tensors) != SPARK_STATUS_OK || tensors.overflow != 0u)
        {
            fprintf(stderr, "FAIL LingLayerTensorsFn %s layer %u\n", pack_path, l);
            return 1;
        }
        for (i = 0u; i < tensors.count; ++i)
        {
            char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
            SparkNamedPackEntry e;
            snprintf(key, sizeof(key), "layers.%u.%s", l, tensors.entries[i].name);
            if (SparkNamedPackEntryLoad(&state.pack.pack, key, &e) != SPARK_STATUS_OK ||
                strcmp(e.kind, tensors.entries[i].kind) != 0 ||
                e.bytes != tensors.entries[i].bytes)
            {
                fprintf(stderr, "FAIL tensor mismatch %s key=%s want=(%s,%llu) got=(%s,%llu)\n",
                    pack_path, key, tensors.entries[i].kind, (unsigned long long)tensors.entries[i].bytes,
                    e.kind, (unsigned long long)e.bytes);
                SparkNamedPackClose(&state.pack.pack);
                return 1;
            }
        }
    }
    SparkNamedPackClose(&state.pack.pack);
    return 0;
}

static int check_adapter(const char *so_path, const char *want_id, const char *want_model, const char *want_sha,
    uint32_t want_layers, uint32_t want_hidden, uint32_t want_lin, uint32_t want_exp)
{
    void *h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    SparkModelServingAdapterGetInterfaceFunction fn;
    const SparkModelServingAdapterInterface *iface;
    const SparkModelServingAdapterDescriptor *d;
    if (!h) { fprintf(stderr, "FAIL dlopen %s: %s\n", so_path, dlerror()); return 1; }
    fn = (SparkModelServingAdapterGetInterfaceFunction)dlsym(h, "SparkModelServingAdapterGetInterface");
    if (!fn) { fprintf(stderr, "FAIL dlsym %s\n", so_path); dlclose(h); return 1; }
    iface = fn(); d = iface ? iface->descriptor : 0;
    if (!d || strcmp(d->adapter_id, want_id) != 0 || strcmp(d->model_id, want_model) != 0 ||
        strcmp(d->artifact_sha256, want_sha) != 0 || d->stage_count != 16u ||
        d->layer_count != want_layers || d->boundary_element_count != want_hidden ||
        d->linear_weight_codec != want_lin || d->expert_weight_codec != want_exp ||
        d->tree_slot_grain != 16u)
    {
        fprintf(stderr, "FAIL adapter descriptor %s: id=%s model=%s layers=%u H=%u lin=%u exp=%u grain=%u\n",
            so_path, d ? d->adapter_id : "?", d ? d->model_id : "?",
            d ? d->layer_count : 0u, d ? d->boundary_element_count : 0u,
            d ? d->linear_weight_codec : 0u, d ? d->expert_weight_codec : 0u, d ? d->tree_slot_grain : 0u);
        dlclose(h);
        return 1;
    }
    dlclose(h);
    return 0;
}

static uint32_t parse_codec(const char *s)
{
    if (strcmp(s, "bf16") == 0) return SPARK_WEIGHT_CODEC_BF16;
    if (strcmp(s, "fp8") == 0) return SPARK_WEIGHT_CODEC_FP8_E4M3;
    if (strcmp(s, "mxfp4") == 0) return SPARK_WEIGHT_CODEC_MXFP4_E2M1;
    return 0xffffffffu;
}

int main(int argc, char **argv)
{
    if (argc < 2) return 2;
    if (strcmp(argv[1], "pack") == 0)
        return verify_pack_with_ling(argv[2], (uint32_t)atoi(argv[3]), (uint32_t)atoi(argv[4]), (uint32_t)atoi(argv[5]), parse_codec(argv[6]));
    if (strcmp(argv[1], "adapter") == 0)
        return check_adapter(argv[2], argv[3], argv[4], argv[5], (uint32_t)atoi(argv[6]), (uint32_t)atoi(argv[7]), parse_codec(argv[8]), parse_codec(argv[9]));
    return 2;
}
"""


QWEN_LOADER_CHECK_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_named_pack.h"
#include "sparkpipe/spark_weight_codec.h"
#include "qwen38_hybrid_stage.h"

int main(int argc, char **argv)
{
    static QwenHybridState state;
    QwenHybridConfig cfg;
    SparkGpuStageSpec spec;
    SparkStageRunnerConfiguration conf;
    SparkStageRunnerModelGeometry geom;
    CudaStageTensors tensors;
    uint32_t l, i, has_moe, is_fp8, tp, rank;

    if (argc != 6) return 2;
    has_moe = (uint32_t)atoi(argv[2]);
    is_fp8 = (uint32_t)atoi(argv[3]);
    tp = (uint32_t)atoi(argv[4]);
    rank = (uint32_t)atoi(argv[5]);

    memset(&state, 0, sizeof(state));
    memset(&cfg, 0, sizeof(cfg));
    memset(&spec, 0, sizeof(spec));
    memset(&conf, 0, sizeof(conf));
    memset(&geom, 0, sizeof(geom));

    cfg.tp_degree = tp; cfg.hidden = 256u; cfg.layers = 4u; cfg.vocab = 256u;
    cfg.period = 4u; cfg.phase = 3u;
    cfg.gdn_key_heads = 4u; cfg.gdn_value_heads = 8u;
    cfg.heads = 8u; cfg.kv_heads = 4u; cfg.head_dim = 256u; cfg.rope_dim = 64u;
    cfg.page_slots = 64u; cfg.verify_rows = 256u;
    cfg.streams = 1u; cfg.ple_layer = 0xffffffffu; cfg.ple_conv = 1u; cfg.ple_dilation = 1u; cfg.index_ratio = 1u;
    cfg.moe = has_moe;
    if (has_moe)
    {
        cfg.experts = 16u; cfg.local_experts = 16u / tp; cfg.top_k = 4u;
        cfg.moe_inter = 128u; cfg.shared_rows = 32u; cfg.expert_codec = SPARK_WEIGHT_CODEC_BF16;
    }
    cfg.rope_theta = 10000000.0f;
    cfg.tag = "test_qwen"; cfg.name = "test_qwen"; cfg.report_tag = "TEST-QWEN";

    spec.cfg = &cfg;
    state.pack.base.spec = &spec;
    state.pack.base.tp_degree = tp; state.pack.base.tp_rank = rank;
    state.pack.base.max_rows = 32u; state.pack.base.slots = 4u;
    conf.tp_degree = tp; conf.tp_rank = rank; conf.kv_pages_per_sequence = 16u;
    conf.linear_weight_codec = is_fp8 ? SPARK_WEIGHT_CODEC_FP8_E4M3 : SPARK_WEIGHT_CODEC_BF16;

    if (SparkNamedPackOpen(argv[1], SPARK_NAMED_PACK_MAGIC, SPARK_NAMED_PACK_VERSION, SPARK_NAMED_PACK_ALIGNMENT, &state.pack.pack) != SPARK_STATUS_OK)
        { fprintf(stderr, "FAIL open %s\n", argv[1]); return 1; }
    if (QwenPrepareFn(&state, &conf) != SPARK_STATUS_OK) { fprintf(stderr, "FAIL QwenPrepareFn\n"); return 1; }
    if (QwenConfigFn(&state, &conf) != SPARK_STATUS_OK) { fprintf(stderr, "FAIL QwenConfigFn %s\n", argv[1]); return 1; }
    if (QwenShapeFn(&state) != SPARK_STATUS_OK) { fprintf(stderr, "FAIL QwenShapeFn\n"); return 1; }
    if (QwenPlan(&state, 0, 0u) == 0u) { fprintf(stderr, "FAIL QwenPlan\n"); return 1; }
    if (QwenHeadFn(&state, &geom) != SPARK_STATUS_OK) { fprintf(stderr, "FAIL QwenHeadFn %s\n", argv[1]); return 1; }
    for (l = 0u; l < cfg.layers; ++l)
    {
        memset(&tensors, 0, sizeof(tensors));
        if (QwenLayerTensorsFn(&state, l, &tensors) != SPARK_STATUS_OK || tensors.overflow != 0u)
        {
            fprintf(stderr, "FAIL QwenLayerTensorsFn %s layer %u\n", argv[1], l);
            return 1;
        }
        for (i = 0u; i < tensors.count; ++i)
        {
            char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
            SparkNamedPackEntry e;
            snprintf(key, sizeof(key), "layers.%u.%s", l, tensors.entries[i].name);
            if (SparkNamedPackEntryLoad(&state.pack.pack, key, &e) != SPARK_STATUS_OK ||
                strcmp(e.kind, tensors.entries[i].kind) != 0 ||
                e.bytes != tensors.entries[i].bytes)
            {
                fprintf(stderr, "FAIL qwen tensor mismatch %s key=%s want=(%s,%llu) got=(%s,%llu)\n",
                    argv[1], key, tensors.entries[i].kind, (unsigned long long)tensors.entries[i].bytes,
                    e.kind, (unsigned long long)e.bytes);
                SparkNamedPackClose(&state.pack.pack);
                return 1;
            }
        }
    }
    SparkNamedPackClose(&state.pack.pack);
    return 0;
}
"""


def compile_c_checker(src_code: str, tmp: pathlib.Path, name: str, extra_inc: list[str]) -> pathlib.Path:
    c_path = tmp / f"{name}.c"
    bin_path = tmp / name
    c_path.write_text(src_code, encoding="utf-8")
    subprocess.run(
        [
            CC, "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-DSPARKPIPE_SKL2_HOST_LAUNCH",
            f"-I{ROOT}", f"-I{ROOT / 'build'}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}",
            f"-I{ROOT / 'model-families' / 'common' / 'include'}",
            *[f"-I{ROOT / p}" for p in extra_inc],
            str(c_path),
            str(ROOT / "build" / "libsparkpipe_runtime.a"),
            str(ROOT / "build" / "libsparkpipe_core.a"),
            "-ldl", "-lm", "-pthread",
            "-o", str(bin_path),
        ],
        check=True,
    )
    return bin_path


def main() -> None:
    assert PACK.exists(), f"missing {PACK}"

    # 1. Verify all 4 authoritative contracts
    contracts = {
        "flash": ROOT / "model_contracts" / "lingsante_3_1_flash_authoritative.json",
        "air": ROOT / "model_contracts" / "lingsante_3_1_air_vl_authoritative.json",
        "daisy": ROOT / "model_contracts" / "daisyrose_27b_authoritative.json",
        "intern": ROOT / "model_contracts" / "intern_s2_397b_authoritative.json",
    }
    shas = {}
    for k, p in contracts.items():
        assert p.exists(), f"missing contract {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert "model_id" in data and "model" in data and "variants" in data
        for v in data["variants"].values():
            assert len(v["config_sha256"]) == 64 and len(v["index_sha256"]) == 64
        shas[k] = hashlib.sha256(p.read_bytes()).hexdigest()

    CODEC_BF16, CODEC_FP8, CODEC_MXFP4 = "bf16", "fp8", "mxfp4"

    with tempfile.TemporaryDirectory(prefix="lingsante_dropins_") as tmp_s:
        tmp = pathlib.Path(tmp_s)
        ling_bin = compile_c_checker(
            LING_LOADER_CHECK_C, tmp, "check_ling_load",
            ["model-families/ling/include", "model-families/ling/source"],
        )
        qwen_bin = compile_c_checker(
            QWEN_LOADER_CHECK_C, tmp, "check_qwen_load",
            ["model-families/qwen38/include", "model-families/qwen38/source"],
        )

        # 2. Verify dlopen + descriptor for all 7 new TP16 serving adapters
        adapter_specs = [
            ("liblingsante31_flash_mxfp4_tp16_serving_adapter", "lingsante31_flash_mxfp4-tp16", "lingsante-3.1-flash-mxfp4", shas["flash"], 72, 4096, CODEC_FP8, CODEC_MXFP4),
            ("liblingsante31_flash_tp16_serving_adapter", "lingsante31_flash-tp16", "lingsante-3.1-flash", shas["flash"], 72, 4096, CODEC_FP8, CODEC_FP8),
            ("liblingsante31_air_mxfp4_tp16_serving_adapter", "lingsante31_air_mxfp4-tp16", "lingsante-3.1-air-vl-mxfp4", shas["air"], 42, 2560, CODEC_FP8, CODEC_MXFP4),
            ("liblingsante31_air_bf16_tp16_serving_adapter", "lingsante31_air_bf16-tp16", "lingsante-3.1-air-vl", shas["air"], 42, 2560, CODEC_BF16, CODEC_BF16),
            ("libdaisyrose_27b_fp8_tp16_serving_adapter", "daisyrose_27b_fp8-tp16", "daisyrose-27b", shas["daisy"], 64, 5120, CODEC_FP8, CODEC_FP8),
            ("libdaisyrose_27b_bf16_tp16_serving_adapter", "daisyrose_27b_bf16-tp16", "daisyrose-27b", shas["daisy"], 64, 5120, CODEC_BF16, CODEC_BF16),
            ("libintern_s2_397b_bf16_tp16_serving_adapter", "intern_s2_397b_bf16-tp16", "intern-s2-397b-bf16", shas["intern"], 60, 4096, CODEC_BF16, CODEC_BF16),
        ]
        for lib_stem, aid, mid, sha, layers, hid, lc, ec in adapter_specs:
            so_path = ROOT / "build" / f"{lib_stem}.{EXT}"
            assert so_path.exists(), f"missing {so_path}"
            subprocess.run([str(ling_bin), "adapter", str(so_path), aid, mid, sha, str(layers), str(hid), str(lc), str(ec)], check=True)

        # 3a. LingSante-3.1-Flash MXFP4 + FP8 linears
        src_fm = tmp / "flash_mxfp4_src"
        out_fm = tmp / "flash_mxfp4_out"
        src_fm.mkdir()
        saved_fm = make_synthetic_ling(src_fm, is_vl=False, expert_mode="mxfp4", linear_fp8=True)
        for rk in (0, 3):
            subprocess.run([str(PACK), "pack-ling", "--source", str(src_fm), "--out", str(out_fm), "--tp", "4", "--rank", str(rk), "--name", "flash"], check=True)
            sp = out_fm / f"flash.mxfp4.tp4.rank{rk}.sp"
            subprocess.run([str(PACK), "verify", str(sp)], check=True)
            subprocess.run([str(ling_bin), "pack", str(sp), "0", "4", str(rk), str(CODEC_FP8)], check=True)
        cfg, tens, payload = read_sp_pack(out_fm / "flash.mxfp4.tp4.rank0.sp")
        assert not any(k.startswith("layers.8.") for k in tens), "MTP layer leaked!"
        assert tens["layers.1.moe_w1"]["kind"] == "mxfp4_e2m1"
        assert tens["layers.1.moe_w1.scale"]["kind"] == "e8m0"
        w0_off = tens["layers.1.moe_w1"]["offset"]
        s0_off = tens["layers.1.moe_w1.scale"]["offset"]
        assert payload[w0_off : w0_off + len(saved_fm["mxfp4_e0_w"])] == saved_fm["mxfp4_e0_w"]
        assert payload[s0_off : s0_off + len(saved_fm["mxfp4_e0_s"])] == saved_fm["mxfp4_e0_s"]
        # Verify 1-centered head_norm (no +1.0f shift on Ling)
        hn = struct.unpack_from("<256f", payload, tens["head_norm"]["offset"])
        for i in (0, 7, 255):
            assert abs(hn[i] - saved_fm["head_norm"][i]) < 1e-6

        # 3b. LingSante-3.1-Flash FP8
        src_ff = tmp / "flash_fp8_src"
        out_ff = tmp / "flash_fp8_out"
        src_ff.mkdir()
        make_synthetic_ling(src_ff, is_vl=False, expert_mode="fp8", linear_fp8=True)
        subprocess.run([str(PACK), "pack-ling", "--source", str(src_ff), "--out", str(out_ff), "--tp", "4", "--rank", "0", "--name", "flash"], check=True)
        sp_ff = out_ff / "flash.fp8.tp4.rank0.sp"
        subprocess.run([str(PACK), "verify", str(sp_ff)], check=True)
        subprocess.run([str(ling_bin), "pack", str(sp_ff), "0", "4", "0", str(CODEC_FP8)], check=True)

        # 4a. LingSante-3.1-Air-VL MXFP4 (mixed FP8 + BF16 kv_a/kv_b + vision stripping + shared_rows padding 48->64)
        src_am = tmp / "air_mxfp4_src"
        out_am = tmp / "air_mxfp4_out"
        src_am.mkdir()
        make_synthetic_ling(src_am, is_vl=True, expert_mode="mxfp4", linear_fp8=True, mixed_mla_bf16=True)
        for rk in (0, 3):
            subprocess.run([str(PACK), "pack-ling", "--source", str(src_am), "--out", str(out_am), "--tp", "4", "--rank", str(rk), "--name", "air"], check=True)
            sp = out_am / f"air.mxfp4.tp4.rank{rk}.sp"
            subprocess.run([str(PACK), "verify", str(sp)], check=True)
            subprocess.run([str(ling_bin), "pack", str(sp), "1", "4", str(rk), str(CODEC_FP8)], check=True)
        cfg, tens, payload = read_sp_pack(out_am / "air.mxfp4.tp4.rank0.sp")
        assert not any("visual" in k or "linear_proj" in k for k in tens)
        assert tens["layers.5.mla_q"]["kind"] == "fp8_e4m3"
        assert tens["layers.5.mla_kv_a"]["kind"] == "bf16"
        assert tens["layers.1.shared_gate_up"]["shape"] == [128, 256]
        sgu = struct.unpack_from("<32768H", payload, tens["layers.1.shared_gate_up"]["offset"])
        assert all(v == 0 for v in sgu[48 * 256 : 64 * 256]), "shared gate zero-pad broken"
        assert all(v == 0 for v in sgu[112 * 256 : 128 * 256]), "shared up zero-pad broken"

        # 4b. LingSante-3.1-Air-VL BF16
        src_ab = tmp / "air_bf16_src"
        out_ab = tmp / "air_bf16_out"
        src_ab.mkdir()
        make_synthetic_ling(src_ab, is_vl=True, expert_mode="bf16", linear_fp8=False)
        subprocess.run([str(PACK), "pack-ling", "--source", str(src_ab), "--out", str(out_ab), "--tp", "4", "--rank", "0", "--name", "air"], check=True)
        sp_ab = out_ab / "air.bf16.tp4.rank0.sp"
        subprocess.run([str(PACK), "verify", str(sp_ab)], check=True)
        subprocess.run([str(ling_bin), "pack", str(sp_ab), "1", "4", "0", str(CODEC_BF16)], check=True)

        # 5a. DaisyRose-27B FP8 (BF16 weight_scale_inv + BF16 A_log + uneven 128-block TP sharding + vision/MTP strip)
        src_df = tmp / "daisy_fp8_src"
        out_df = tmp / "daisy_fp8_out"
        src_df.mkdir()
        saved_df = make_synthetic_qwen35(src_df, has_moe=False, is_fp8=True)
        for rk in (0, 3):
            subprocess.run([str(PACK), "pack-qwen38", "--source", str(src_df), "--out", str(out_df), "--tp", "4", "--rank", str(rk), "--name", "daisy"], check=True)
            sp = out_df / f"daisy.tp4.rank0{rk}.pack"
            subprocess.run([str(PACK), "verify", str(sp)], check=True)
            subprocess.run([str(qwen_bin), str(sp), "0", "1", "4", str(rk)], check=True)
        cfg, tens, payload = read_sp_pack(out_df / "daisy.tp4.rank03.pack")
        assert cfg["ffn_rows"] == 256
        assert not any("visual" in k or "mtp" in k for k in tens)
        # Verify +1.0f shift on head_norm
        hn = struct.unpack_from("<256f", payload, tens["head_norm"]["offset"])
        for i in (0, 5, 255):
            assert abs(hn[i] - saved_df["head_norm_expect"][i]) < 1e-5
        # Verify rank 3 zero-padding in ffn_gate_up (rows 128..255 and 384..511 must be 0)
        gu_off = tens["layers.0.ffn_gate_up"]["offset"]
        assert all(b == 0 for b in payload[gu_off + 128 * 256 : gu_off + 256 * 256])
        assert all(b == 0 for b in payload[gu_off + 384 * 256 : gu_off + 512 * 256])
        # Verify BF16 A_log widened cleanly to F32
        alog = struct.unpack_from("<2f", payload, tens["layers.0.gdn_a_log"]["offset"])
        assert abs(alog[0] - saved_df["a_log_expect"][6]) < 1e-6 and abs(alog[1] - saved_df["a_log_expect"][7]) < 1e-6

        # 5b. DaisyRose-27B BF16
        src_db = tmp / "daisy_bf16_src"
        out_db = tmp / "daisy_bf16_out"
        src_db.mkdir()
        make_synthetic_qwen35(src_db, has_moe=False, is_fp8=False)
        for rk in (0, 3):
            subprocess.run([str(PACK), "pack-qwen38", "--source", str(src_db), "--out", str(out_db), "--tp", "4", "--rank", str(rk), "--name", "daisy_bf16"], check=True)
            sp = out_db / f"daisy_bf16.tp4.rank0{rk}.pack"
            subprocess.run([str(PACK), "verify", str(sp)], check=True)
            subprocess.run([str(qwen_bin), str(sp), "0", "0", "4", str(rk)], check=True)

        # 6. Intern-S2-397B BF16 MoE (F32 linear_attn.norm.weight -> bf16 gdn_norm + vision/MTP strip)
        src_in = tmp / "intern_src"
        out_in = tmp / "intern_out"
        src_in.mkdir()
        saved_in = make_synthetic_qwen35(src_in, has_moe=True, is_fp8=False)
        for rk in (0, 3):
            subprocess.run([str(PACK), "pack-qwen38", "--source", str(src_in), "--out", str(out_in), "--tp", "4", "--rank", str(rk), "--name", "intern"], check=True)
            sp = out_in / f"intern.tp4.rank0{rk}.pack"
            subprocess.run([str(PACK), "verify", str(sp)], check=True)
            subprocess.run([str(qwen_bin), str(sp), "1", "0", "4", str(rk)], check=True)
        cfg, tens, payload = read_sp_pack(out_in / "intern.tp4.rank00.pack")
        assert tens["layers.0.gdn_norm"]["kind"] == "bf16" and tens["layers.0.gdn_norm"]["shape"] == [128]
        gn = struct.unpack_from("<128H", payload, tens["layers.0.gdn_norm"]["offset"])
        assert list(gn) == saved_in["gdn_norm_expect"]
        assert tens["layers.0.moe_w1"]["kind"] == "bf16"
        assert tens["layers.0.moe_shared_gate_up"]["kind"] == "bf16"

    print("PASS test_lingsante_dropins_pack: verified all 4 models (7 variants), C11 loaders, and 7 TP16 serving adapters")


if __name__ == "__main__":
    main()
