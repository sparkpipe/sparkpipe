#!/usr/bin/env python3
"""Synthetic round-trip pack + verify + stage-contract test for HY4-Flash (FP8 & BF16)."""
import json
import math
import os
import pathlib
import struct
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACK = ROOT / "build" / "sparkpipe_pack"
CC = os.environ.get("CC", "cc")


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


def py_numpy_default_rng_multipliers(seed: int, compressed_vocab: int) -> list[int]:
    """Pure-Python replica of NumPy SeedSequence + PCG64 + Lemire bounded uint64."""
    MASK32 = 0xFFFFFFFF
    MASK64 = 0xFFFFFFFFFFFFFFFF
    MASK128 = (1 << 128) - 1
    INIT_A, MULT_A = 0x43B0D7E5, 0x931E8875
    INIT_B, MULT_B = 0x8B51F9DD, 0x58F38DED
    MIX_L, MIX_R = 0xCA01F9DD, 0x4973F715
    ent = [seed & MASK32] + ([seed >> 32] if (seed >> 32) else [])
    hc = INIT_A

    def hashmix(v: int) -> int:
        nonlocal hc
        v = (v ^ hc) & MASK32
        hc = (hc * MULT_A) & MASK32
        v = (v * hc) & MASK32
        return (v ^ (v >> 16)) & MASK32

    def mix(x: int, y: int) -> int:
        r = (MIX_L * x - MIX_R * y) & MASK32
        return (r ^ (r >> 16)) & MASK32

    pool = [hashmix(ent[i] if i < len(ent) else 0) for i in range(4)]
    for i_src in range(4):
        for i_dst in range(4):
            if i_src != i_dst:
                pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src]))
    hc = INIT_B
    words = []
    for i in range(8):
        d = (pool[i & 3] ^ hc) & MASK32
        hc = (hc * MULT_B) & MASK32
        d = (d * hc) & MASK32
        words.append((d ^ (d >> 16)) & MASK32)
    u64 = [words[2 * i] | (words[2 * i + 1] << 32) for i in range(4)]
    init_st = (u64[0] << 64) | u64[1]
    init_seq = (u64[2] << 64) | u64[3]
    mult = (2549297995355413924 << 64) | 4865540595714422341
    inc = ((init_seq << 1) | 1) & MASK128
    st = 0
    st = (st * mult + inc) & MASK128
    st = (st + init_st) & MASK128
    st = (st * mult + inc) & MASK128

    def next64() -> int:
        nonlocal st
        st = (st * mult + inc) & MASK128
        x = ((st >> 64) ^ st) & MASK64
        rot = (st >> 122) & 63
        return ((x >> rot) | ((x << ((64 - rot) & 63)) & MASK64)) & MASK64

    half_bound = max(1, ((1 << 63) - 1) // compressed_vocab // 2)
    out = []
    for _ in range(3):
        m = next64() * half_bound
        lo = m & MASK64
        if lo < half_bound:
            thr = (MASK64 - (half_bound - 1)) % half_bound
            while lo < thr:
                m = next64() * half_bound
                lo = m & MASK64
        out.append(((m >> 64) * 2) + 1)
    return out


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
    data = path.read_bytes()
    magic, version, manifest_bytes = struct.unpack_from("<IIQ", data, 0)
    assert version == 1 and manifest_bytes > 0, (hex(magic), version, manifest_bytes)
    manifest = json.loads(data[16 : 16 + manifest_bytes].decode("utf-8"))
    payload_base = (16 + manifest_bytes + 127) & ~127
    return manifest["config"], manifest["tensors"], data[payload_base:]


def make_synthetic_hy4_flash(root: pathlib.Path, *, fp8: bool, vl_wrapped: bool) -> dict:
    # Compact dims that satisfy all block-128 & TP16 divisibility rules
    H = 256
    layers = 3  # layer 0 (dense, sparse), layer 1 (MoE, sparse, Engram), layer 2 (MoE, SWA)
    vocab = 256
    heads = 16       # 1/rank at TP16
    swa_heads = 32   # 2/rank at TP16
    q_lora = 128
    kv_lora = 128
    qk_nope = 64
    qk_rope = 64
    qk = qk_nope + qk_rope  # 128
    v_dim = 128
    idx_heads = 16
    idx_dim = 128
    idx_kpool = 4
    hc = 4
    dense_inter = 512   # 32/rank at TP16
    moe_inter = 512     # 32/rank at TP16 (also shared_rows = 32)
    moe_hidden = 128
    experts = 16        # 1/rank at TP16
    top_k = 16
    engram_hpo = 8      # 16 heads total -> 1/rank at TP16
    engram_hd = 16      # 16 * 16 = 256 engram width
    engram_pad_id = 200
    lookup_len = 240
    # 16 primes for layer 1 (1-based id 2)
    primes_2 = [
        [7, 11, 13, 17, 19, 23, 29, 31],
        [37, 41, 43, 47, 53, 59, 61, 67],
    ]
    flat_primes = primes_2[0] + primes_2[1]
    tot_engram_rows = sum(flat_primes)

    text_cfg = {
        "architectures": ["HYV4FlashForCausalLM"],
        "hidden_size": H,
        "num_hidden_layers": layers,
        "vocab_size": vocab,
        "num_attention_heads": heads,
        "swa_num_attention_heads": swa_heads,
        "first_k_dense_replace": 1,
        "intermediate_size": dense_inter,
        "moe_intermediate_size": moe_inter,
        "routed_expert_hidden_size": moe_hidden,
        "n_routed_experts": experts,
        "num_experts_per_tok": top_k,
        "q_lora_rank": q_lora,
        "kv_lora_rank": kv_lora,
        "qk_nope_head_dim": qk_nope,
        "qk_rope_head_dim": qk_rope,
        "v_head_dim": v_dim,
        "compressed_indexer_num_attention_heads": idx_heads,
        "compressed_indexer_head_dim": idx_dim,
        "compressed_indexer_compress_ratio": idx_kpool,
        "hc_mult": hc,
        "engram_seed": 0,
        "engram_pad_id": engram_pad_id,
        "engram_n_head_per_ngram": engram_hpo,
        "engram_n_embed_per_ngram": engram_hpo * engram_hd,
        "engram_fp8_embedding": fp8,
        "engram_layer_ids": [2],
        "engram_layer_head_vocab_sizes": {"2": primes_2},
    }
    full_cfg = {"architectures": ["HYV4FlashForConditionalGeneration"], "text_config": text_cfg} if vl_wrapped else text_cfg
    (root / "config.json").write_text(json.dumps(full_cfg, indent=2), encoding="utf-8")

    pfx = "language_model.model." if vl_wrapped else "model."
    head_k = "language_model.lm_head.weight" if vl_wrapped else "lm_head.weight"
    t: dict[str, tuple[str, list[int], bytes]] = {}

    def bf16(shape, val=0.25):
        n = math.prod(shape)
        return ("BF16", list(shape), struct.pack("<H", f32_to_bf16_u16(val)) * n)

    def f32(shape, val=0.5):
        n = math.prod(shape)
        return ("F32", list(shape), struct.pack("<f", val) * n)

    def fp8_mat(shape, byte_val=0x38, scale_val=0.5):
        n = math.prod(shape)
        sc_shape = list(shape[:-2]) + [shape[-2] // 128, shape[-1] // 128]
        return (
            ("F8_E4M3", list(shape), bytes([byte_val]) * n),
            ("BF16", sc_shape, struct.pack("<H", f32_to_bf16_u16(scale_val)) * math.prod(sc_shape)),
        )

    t[f"{pfx}embed_tokens.weight"] = bf16([vocab, H], 0.125)
    t[f"{pfx}norm.weight"] = bf16([H], 1.0)
    t[head_k] = bf16([vocab, H], 0.25)
    t[f"{pfx}hc_head.hc_head_fn"] = f32([hc, hc * H], 0.01)
    t[f"{pfx}hc_head.hc_head_base"] = f32([hc], 0.0)
    t[f"{pfx}hc_head.hc_head_scale"] = f32([1], 1.0)

    # Distinct lookup_table with compressed_vocab = 180, pad maps to 77
    lookup = [i % 180 for i in range(lookup_len)]
    lookup[engram_pad_id] = 77
    engram_table_vals = [((r * 7 + d * 3) % 23 - 11) * 0.25 for r in range(tot_engram_rows) for d in range(engram_hd)]

    for l in range(layers):
        is_sparse = (l == 0 or (l % 4) == 1)
        lh = heads if is_sparse else swa_heads
        lp = f"{pfx}layers.{l}."
        for sub in ("hc_attn_layer", "hc_mlp_layer"):
            t[f"{lp}{sub}.hc_pre.hc_fn"] = f32([2 * hc, hc * H], 0.01)
            t[f"{lp}{sub}.hc_pre.hc_base"] = f32([2 * hc], 0.0)
            t[f"{lp}{sub}.hc_pre.hc_scale"] = f32([2], 1.0)
        t[f"{lp}input_layernorm.weight"] = bf16([H], 1.0)
        t[f"{lp}post_attention_layernorm.weight"] = bf16([H], 1.0)
        t[f"{lp}self_attn.post_proj_norm.weight"] = bf16([H], 1.0)
        t[f"{lp}self_attn.q_a_proj.weight"] = bf16([q_lora, H])
        t[f"{lp}self_attn.q_a_layernorm.weight"] = bf16([q_lora], 1.0)
        t[f"{lp}self_attn.kv_a_proj_with_mqa.weight"] = bf16([kv_lora + qk_rope, H])
        t[f"{lp}self_attn.kv_a_layernorm.weight"] = bf16([kv_lora], 1.0)
        t[f"{lp}self_attn.kv_b_proj.weight"] = bf16([lh * (qk_nope + v_dim), kv_lora])
        t[f"{lp}self_attn.learnable_sink_param"] = f32([lh], 0.0)
        if fp8 and l >= 1:
            t[f"{lp}self_attn.q_b_proj.weight"], t[f"{lp}self_attn.q_b_proj.weight_scale_inv"] = fp8_mat([lh * qk, q_lora], 0x38, 0.25)
            t[f"{lp}self_attn.linear_gate.weight"], t[f"{lp}self_attn.linear_gate.weight_scale_inv"] = fp8_mat([lh * v_dim, H], 0x38, 0.5)
            t[f"{lp}self_attn.o_proj.weight"], t[f"{lp}self_attn.o_proj.weight_scale_inv"] = fp8_mat([H, lh * v_dim], 0x38, 0.75)
        else:
            t[f"{lp}self_attn.q_b_proj.weight"] = bf16([lh * qk, q_lora])
            t[f"{lp}self_attn.linear_gate.weight"] = bf16([lh * v_dim, H])
            t[f"{lp}self_attn.o_proj.weight"] = bf16([H, lh * v_dim])
        if is_sparse:
            ip = f"{lp}self_attn.compressed_indexer."
            t[f"{ip}query_projection.weight"] = bf16([idx_heads * idx_dim, q_lora])
            t[f"{ip}token_key_projection.weight"] = bf16([idx_dim, H])
            t[f"{ip}token_key_norm.weight"] = bf16([idx_dim], 1.0)
            t[f"{ip}key_norm.weight"] = f32([idx_dim], 1.0)
            t[f"{ip}key_value_projection.weight"] = f32([idx_dim, idx_dim], 0.05)
            t[f"{ip}key_gate_projection.weight"] = f32([idx_dim, idx_dim], 0.05)
            t[f"{ip}intra_group_ape"] = f32([idx_kpool, idx_dim], 0.0)
            t[f"{ip}head_weight_projection.weight"] = bf16([idx_heads, H])
        if l == 0:
            t[f"{lp}mlp.post_fc2_norm.weight"] = bf16([H], 1.0)
            t[f"{lp}mlp.gate_proj.weight"] = bf16([dense_inter, H])
            t[f"{lp}mlp.up_proj.weight"] = bf16([dense_inter, H])
            t[f"{lp}mlp.down_proj.weight"] = bf16([H, dense_inter])
        else:
            t[f"{lp}mlp.combine_output_norm.weight"] = bf16([H], 1.0)
            t[f"{lp}mlp.gate.weight"] = bf16([experts, H])
            t[f"{lp}mlp.gate.e_score_correction_bias"] = f32([experts], 0.0)
            t[f"{lp}mlp.routed_expert_down_proj.weight"] = bf16([moe_hidden, H])
            t[f"{lp}mlp.routed_expert_up_proj.weight"] = bf16([H, moe_hidden])
            t[f"{lp}mlp.shared_experts.gate_proj.weight"] = bf16([moe_inter, H])
            t[f"{lp}mlp.shared_experts.up_proj.weight"] = bf16([moe_inter, H])
            t[f"{lp}mlp.shared_experts.down_proj.weight"] = bf16([H, moe_inter])
            if fp8:
                t[f"{lp}mlp.experts.gate_up_proj"], t[f"{lp}mlp.experts.gate_up_proj_scale_inv"] = fp8_mat([experts, 2 * moe_inter, moe_hidden], 0x38, 0.125)
                t[f"{lp}mlp.experts.down_proj"], t[f"{lp}mlp.experts.down_proj_scale_inv"] = fp8_mat([experts, moe_hidden, moe_inter], 0x38, 0.25)
            else:
                t[f"{lp}mlp.experts.gate_up_proj"] = bf16([experts, 2 * moe_inter, moe_hidden])
                t[f"{lp}mlp.experts.down_proj"] = bf16([experts, moe_hidden, moe_inter])
        if l == 1:
            ep = f"{lp}engram_layer."
            t[f"{ep}lookup_table"] = ("I32", [lookup_len], struct.pack(f"<{lookup_len}i", *lookup))
            t[f"{ep}multi_head_embedding.embedding.weight"] = (
                "BF16",
                [tot_engram_rows, engram_hd],
                struct.pack(f"<{len(engram_table_vals)}H", *(f32_to_bf16_u16(v) for v in engram_table_vals)),
            )
            for h in range(2 * engram_hpo):
                t[f"{ep}lookup_per_head_norms.{h}.weight"] = bf16([engram_hd], 1.0)
            for k in range(hc):
                t[f"{ep}key_projs.{k}.weight"] = bf16([H, 2 * engram_hpo * engram_hd])
                t[f"{ep}key_projs.{k}.bias"] = bf16([H], 0.0)
                t[f"{ep}norm_key.{k}.weight"] = bf16([H], 1.0)
                t[f"{ep}norm_query.{k}.weight"] = bf16([H], 1.0)
                t[f"{ep}unified_per_hc_scales.{k}"] = bf16([H], 0.125)
            t[f"{ep}value_proj.weight"] = bf16([H, 2 * engram_hpo * engram_hd])
            t[f"{ep}value_proj.bias"] = bf16([H], 0.0)
            t[f"{ep}unified_pre_gamma"] = bf16([H], 1.0)

    write_safetensors(root / "model.safetensors", t)
    return {
        "flat_primes": flat_primes,
        "engram_hd": engram_hd,
        "engram_table_vals": engram_table_vals,
        "compressed_vocab": 180,
        "pad_compressed": 77,
    }


STAGE_CHECK_C = r"""
#include <stdio.h>
#include <string.h>
#include "hy4_stage.h"

static int check_tensors(const SparkNamedPack *pack, const char *prefix, const CudaStageTensors *t)
{
    uint32_t i;
    if (t->overflow) { fprintf(stderr, "FAIL: tensor list overflow\n"); return 1; }
    for (i = 0u; i < t->count; ++i)
    {
        char full[SPARK_NAMED_PACK_MAX_NAME_BYTES];
        SparkNamedPackEntry e;
        if (prefix != 0) snprintf(full, sizeof(full), "%s%s", prefix, t->entries[i].name);
        else snprintf(full, sizeof(full), "%s", t->entries[i].name);
        if (SparkNamedPackEntryLoad(pack, full, &e) != SPARK_STATUS_OK)
        {
            fprintf(stderr, "FAIL: missing pack tensor %s\n", full);
            return 1;
        }
        if (strcmp(e.kind, t->entries[i].kind) != 0)
        {
            fprintf(stderr, "FAIL: %s kind=%s expected=%s\n", full, e.kind, t->entries[i].kind);
            return 1;
        }
        if (e.bytes != t->entries[i].bytes)
        {
            fprintf(stderr, "FAIL: %s bytes=%llu expected=%llu\n", full, (unsigned long long)e.bytes, (unsigned long long)t->entries[i].bytes);
            return 1;
        }
    }
    return 0;
}

int main(int argc, char **argv)
{
    const char *path = argv[1];
    uint32_t tp = (uint32_t)strtoul(argv[2], 0, 10);
    uint32_t rank = (uint32_t)strtoul(argv[3], 0, 10);
    (void)argc;
    HyConfig cfg = {
        "hy4f_test", "hy4-flash-test", "HY4F-TEST",
        tp, 256u, 3u, 256u, 4u, 16u,
        64u, 64u, 128u, 128u, 128u, 10000000.0f,
        16u, 128u, 2048u, 2u, 1u,
        16u, 16u / tp, 16u, 512u, 3.998f, 10.0f, 1e-5f, 1e-6f, 1e-6f, 2.0f,
        64u, 32u, 512u, 4u, 128u, 1u, 10000.0f,
        1u, 8u, 16u, 200u
    };
    CudaStageKvViewDesc kv[2];
    SparkGpuStageSpec spec;
    HyState state;
    SparkStageRunnerConfiguration conf;
    SparkStageRunnerModelGeometry geom;
    CudaStageTensors tensors;
    CudaStageRecurrent rec[4];
    uint32_t l;
    memset(&state, 0, sizeof(state));
    memset(&conf, 0, sizeof(conf));
    memset(&geom, 0, sizeof(geom));
    HyInitSpec(kv, &spec, &cfg);
    state.pack.base.spec = &spec;
    state.pack.base.tp_degree = tp;
    state.pack.base.tp_rank = rank;
    state.pack.base.slots = 4u;
    state.pack.base.max_rows = 32u;
    conf.tp_degree = tp;
    conf.tp_rank = rank;
    conf.kv_pages_per_sequence = 8u;
    if (SparkNamedPackOpen(path, SPARK_NAMED_PACK_MAGIC, SPARK_NAMED_PACK_VERSION, HY_PACK_ALIGNMENT, &state.pack.pack) != SPARK_STATUS_OK)
    {
        fprintf(stderr, "FAIL: SparkNamedPackOpen %s\n", path);
        return 1;
    }
    if (HyAccepts(&conf) != 1u || HyPrepare(&state, &conf) != SPARK_STATUS_OK ||
        HyConfigCheck(&state, &conf) != SPARK_STATUS_OK || HyHead(&state, &geom) != SPARK_STATUS_OK ||
        HyArrange(&state) != SPARK_STATUS_OK || HyShapeFn(&state) != SPARK_STATUS_OK)
    {
        fprintf(stderr, "FAIL: stage init checks failed on %s\n", path);
        SparkNamedPackClose(&state.pack.pack);
        return 1;
    }
    if (geom.tree_verify != 1u || geom.tree_slot_grain != tp * 4u)
    {
        fprintf(stderr, "FAIL: bad tree geometry verify=%u grain=%u\n", geom.tree_verify, geom.tree_slot_grain);
        SparkNamedPackClose(&state.pack.pack);
        return 1;
    }
    if (HyPlan(&state, 0, 0u) == 0u || HyRecurrentParts(&state, rec) != 1u || kv[1].layers != 4u || kv[1].shard_of == 0)
    {
        fprintf(stderr, "FAIL: plan/recurrent/kv_view check failed\n");
        SparkNamedPackClose(&state.pack.pack);
        return 1;
    }
    memset(&tensors, 0, sizeof(tensors));
    if (HyGlobalTensors(&state, &tensors) != SPARK_STATUS_OK || check_tensors(&state.pack.pack, 0, &tensors) != 0)
    {
        SparkNamedPackClose(&state.pack.pack);
        return 1;
    }
    for (l = 0u; l < cfg.layers; ++l)
    {
        char pfx[32];
        memset(&tensors, 0, sizeof(tensors));
        snprintf(pfx, sizeof(pfx), "layers.%u.", l);
        if (HyLayerTensors(&state, l, &tensors) != SPARK_STATUS_OK || check_tensors(&state.pack.pack, pfx, &tensors) != 0)
        {
            SparkNamedPackClose(&state.pack.pack);
            return 1;
        }
    }
    SparkNamedPackClose(&state.pack.pack);
    return 0;
}
"""


def build_stage_checker(td: pathlib.Path) -> pathlib.Path:
    src = td / "stage_check.c"
    bin_path = td / "stage_check"
    src.write_text(STAGE_CHECK_C, encoding="utf-8")
    cmd = [
        CC, "-std=c11", "-Wall", "-Wextra", "-Werror", "-DSPARKPIPE_SKL2_HOST_LAUNCH", "-DSPARKPIPE_DEVICE_NVRM=1",
        "-I.", "-Ibuild", "-Iinclude", "-Isrc",
        "-Imodel-families/hy4/source", "-Imodel-families/hy4/include", "-Imodel-families/common/include",
        str(src), "build/libsparkpipe_runtime.a", "build/libsparkpipe_model_common.a", "build/libsparkpipe_core.a",
        "-Lbuild/runtime_libs", "-lsparkpipe_device_nvrm", "-Wl,-rpath," + str(ROOT / "build" / "runtime_libs"),
        "-ldl", "-pthread", "-lm", "-o", str(bin_path),
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)
    return bin_path


def verify_roundtrip(stage_checker: pathlib.Path, fp8: bool, vl_wrapped: bool, tp: int, rank: int) -> None:
    with tempfile.TemporaryDirectory(prefix="spark-hy4f-") as td:
        src = pathlib.Path(td) / "src"
        out = pathlib.Path(td) / "out"
        src.mkdir()
        meta = make_synthetic_hy4_flash(src, fp8=fp8, vl_wrapped=vl_wrapped)
        cmd = [str(PACK), "pack-hy4-flash", "--source", str(src), "--out", str(out), "--tp", str(tp), "--rank", str(rank), "--name", "hy4f"]
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.PIPE)
        codec_tag = "fp8" if fp8 else "bf16"
        sp_path = out / f"hy4f.{codec_tag}.tp{tp}.rank{rank:02d}.sp"
        assert sp_path.exists(), sp_path
        subprocess.run([str(PACK), "verify", str(sp_path)], cwd=ROOT, check=True, stdout=subprocess.PIPE)

        cfg, entries, payload = read_sp_pack(sp_path)
        assert cfg["tp_degree"] == tp and cfg["tp_rank"] == rank
        assert cfg["hidden"] == 256 and cfg["layers"] == 3 and cfg["vocab_rows"] == 256 // tp
        assert cfg["experts"] == 16 and cfg["local_experts"] == 16 // tp and cfg["top_k"] == 16
        assert cfg["engram_pad_compressed"] == meta["pad_compressed"]

        # Verify engram_lookup_table padding
        lut_e = entries["engram_lookup_table"]
        assert lut_e["kind"] == "u32" and lut_e["shape"] == [256]
        lut = struct.unpack_from("<256I", payload, lut_e["offset"])
        assert lut[200] == 77 and all(lut[i] == 77 for i in range(240, 256))

        # Verify PCG64 multipliers match NumPy bit-for-bit!
        expected_mult = py_numpy_default_rng_multipliers(0 + 10007 * 2, meta["compressed_vocab"])
        mult_e = entries["layers.1.engram_mult"]
        got_mult = list(struct.unpack_from("<3q", payload, mult_e["offset"]))
        assert got_mult == expected_mult, f"mult mismatch: {got_mult} != {expected_mult}"

        # Verify Engram head slicing & FP8/BF16 table accuracy
        loc_h = 16 // tp
        h0 = rank * loc_h
        exp_rows = sum(meta["flat_primes"][h0 : h0 + loc_h])
        assert cfg["engram_table_rows_0"] == exp_rows
        tbl_e = entries["layers.1.engram_table"]
        assert tbl_e["shape"] == [exp_rows, meta["engram_hd"]]
        row_start = sum(meta["flat_primes"][:h0])
        if fp8:
            assert tbl_e["kind"] == "fp8"
            sc_e = entries["layers.1.engram_table_scale"]
            assert sc_e["kind"] == "f32" and sc_e["shape"] == [exp_rows]
            raw_fp8 = payload[tbl_e["offset"] : tbl_e["offset"] + exp_rows * meta["engram_hd"]]
            raw_sc = struct.unpack_from(f"<{exp_rows}f", payload, sc_e["offset"])
            max_err = 0.0
            for r in range(min(exp_rows, 32)):
                for d in range(meta["engram_hd"]):
                    ref = meta["engram_table_vals"][(row_start + r) * meta["engram_hd"] + d]
                    got = e4m3_to_f32(raw_fp8[r * meta["engram_hd"] + d]) * raw_sc[r]
                    max_err = max(max_err, abs(got - ref) / max(abs(ref), 0.25))
            assert max_err < 0.04, f"engram fp8 round-trip rel error too large: {max_err}"
            # Verify layer 1 MoE FP8 weights + expanded F32 scales
            assert entries["layers.1.moe_w1"]["kind"] == "fp8_e4m3"
            assert entries["layers.1.moe_w1.scale"]["kind"] == "f32"
            assert entries["layers.1.moe_w1.scale"]["shape"] == [16 // tp, 512, 1]
            s1_vals = struct.unpack_from("<4f", payload, entries["layers.1.moe_w1.scale"]["offset"])
            assert all(abs(v - 0.125) < 1e-6 for v in s1_vals), s1_vals
            # Layer 0 remains BF16
            assert entries["layers.0.q_b"]["kind"] == "bf16"
            assert entries["layers.1.q_b"]["kind"] == "fp8_e4m3"
        else:
            assert tbl_e["kind"] == "bf16"
            assert "layers.1.engram_table_scale" not in entries
            assert entries["layers.1.moe_w1"]["kind"] == "bf16"
            assert entries["layers.1.q_b"]["kind"] == "bf16"

        # Verify sandwich norm, compressed indexer, LatentMoE, and SWA/Sparse head shapes
        assert entries["layers.0.attn_post_norm"]["shape"] == [256]
        assert entries["layers.0.mlp_post_norm"]["shape"] == [256]
        assert entries["layers.1.mlp_post_norm"]["shape"] == [256]
        assert entries["layers.0.sinks"]["shape"] == [16]
        assert entries["layers.2.sinks"]["shape"] == [32]
        assert entries["layers.0.index_k_val"]["kind"] == "f32"
        assert entries["layers.0.index_ape"]["kind"] == "f32"
        assert "layers.2.index_q" not in entries
        assert entries["layers.1.moe_down_proj"]["shape"] == [128, 256]
        assert entries["layers.1.moe_up_proj"]["shape"] == [256, 128]
        subprocess.run([str(stage_checker), str(sp_path), str(tp), str(rank)], cwd=ROOT, check=True)


def main() -> None:
    assert PACK.exists(), f"missing {PACK}; run make build/sparkpipe_pack"
    with tempfile.TemporaryDirectory(prefix="spark-hy4f-bin-") as bin_td:
        stage_checker = build_stage_checker(pathlib.Path(bin_td))
        verify_roundtrip(stage_checker, fp8=True, vl_wrapped=True, tp=1, rank=0)
        verify_roundtrip(stage_checker, fp8=True, vl_wrapped=True, tp=16, rank=0)
        verify_roundtrip(stage_checker, fp8=True, vl_wrapped=False, tp=16, rank=15)
        verify_roundtrip(stage_checker, fp8=False, vl_wrapped=False, tp=1, rank=0)
        verify_roundtrip(stage_checker, fp8=False, vl_wrapped=True, tp=16, rank=7)
    print("PASS test_hy4_flash_pack: verified FP8/BF16 VL/flat TP1/TP16 round-trip, Engram PCG64 multipliers, pack integrity, and hy4_stage.h loader init")


if __name__ == "__main__":
    main()
