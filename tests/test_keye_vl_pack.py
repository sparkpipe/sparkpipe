#!/usr/bin/env python3
"""Synthetic round-trip pack + verify + C11 stage loader & adapter test for Keye-VL-671B-A37B."""
import hashlib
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
CONTRACT_PATH = ROOT / "model_contracts" / "keye_vl_671b_authoritative.json"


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


def bf16_bytes(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}H", *(f32_to_bf16_u16(v) for v in vals))


def f32_bytes(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def make_fp8_block128(rows: int, cols: int, seed: int) -> tuple[bytes, list[float], list[int]]:
    blk = 128
    sr = (rows + blk - 1) // blk
    sc = (cols + blk - 1) // blk
    # Valid non-NaN FP8 E4M3 codes (0x38 = 1.0, 0x3C = 1.5, 0x40 = 2.0, 0xB8 = -1.0, etc.)
    palette = bytes([0x38, 0x3A, 0x3C, 0x40, 0xB8, 0xBA, 0xBC, 0xC0])
    row_pats = [bytes(palette[(seed + r * 3 + c * 5) & 7] for c in range(cols)) for r in range(8)]
    w_bytes = b"".join(row_pats[r & 7] for r in range(rows))
    scales = [0.0625 * (1 + ((seed + rb * 7 + cb * 11) % 13)) for rb in range(sr) for cb in range(sc)]
    return w_bytes, scales, [sr, sc]


def make_synthetic_keye_vl(src_dir: pathlib.Path) -> dict:
    H = 256
    V = 256
    L = 2
    DENSE_L = 1
    HEADS = 16
    Q_LORA = 128
    KV_LORA = 512
    QK_NOPE = 128
    QK_ROPE = 64
    QK_DIM = QK_NOPE + QK_ROPE
    V_DIM = 128
    SLOT = KV_LORA + QK_ROPE
    DENSE_I = 2048
    MOE_I = 2048
    EXPERTS = 16
    TOP_K = 8

    cfg = {
        "architectures": ["KeyeVLMoeForConditionalGeneration"],
        "model_type": "KeyeVL",
        "vocab_size": V,
        "hidden_size": H,
        "intermediate_size": DENSE_I,
        "moe_intermediate_size": MOE_I,
        "num_hidden_layers": L,
        "first_k_dense_replace": DENSE_L,
        "num_attention_heads": HEADS,
        "num_key_value_heads": HEADS,
        "q_lora_rank": Q_LORA,
        "kv_lora_rank": KV_LORA,
        "qk_nope_head_dim": QK_NOPE,
        "qk_rope_head_dim": QK_ROPE,
        "v_head_dim": V_DIM,
        "n_routed_experts": EXPERTS,
        "n_shared_experts": 1,
        "num_experts_per_tok": TOP_K,
        "n_group": 8,
        "topk_group": 4,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000,
        "rope_scaling": {
            "type": "yarn",
            "factor": 40,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
        },
    }
    (src_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    # Distractor vision & projector tensors that must be cleanly stripped
    tensors["visual.vision_model.embeddings.patch_embedding.weight"] = ("BF16", [16, 16], bytes(16 * 16 * 2))
    tensors["mlp_AR.linear_fc1.weight"] = ("BF16", [16, 16], bytes(16 * 16 * 2))

    embed_vals = [((r * 7 + c * 3) % 31 - 15) * 0.0625 for r in range(V) for c in range(H)]
    head_vals = [((r * 5 + c * 11) % 29 - 14) * 0.0625 for r in range(V) for c in range(H)]
    norm_vals = [1.0 + (c % 17) * 0.0625 for c in range(H)]
    tensors["model.embed_tokens.weight"] = ("BF16", [V, H], bf16_bytes(embed_vals))
    tensors["lm_head.weight"] = ("BF16", [V, H], bf16_bytes(head_vals))
    tensors["model.norm.weight"] = ("BF16", [H], bf16_bytes(norm_vals))

    def add_fp8(pfx: str, rows: int, cols: int, seed: int) -> tuple[bytes, list[float]]:
        wb, sc, sc_sh = make_fp8_block128(rows, cols, seed)
        tensors[f"{pfx}.weight"] = ("F8_E4M3", [rows, cols], wb)
        tensors[f"{pfx}.weight_scale_inv"] = ("F32", sc_sh, f32_bytes(sc))
        return wb, sc

    saved = {}
    for l in range(L):
        lp = f"model.layers.{l}"
        tensors[f"{lp}.input_layernorm.weight"] = ("BF16", [H], bf16_bytes([1.0 + 0.01 * l] * H))
        tensors[f"{lp}.post_attention_layernorm.weight"] = ("BF16", [H], bf16_bytes([0.75 + 0.01 * l] * H))
        add_fp8(f"{lp}.self_attn.q_a_proj", Q_LORA, H, 10 + l)
        tensors[f"{lp}.self_attn.q_a_layernorm.weight"] = ("BF16", [Q_LORA], bf16_bytes([1.125] * Q_LORA))
        qb_w, qb_s = add_fp8(f"{lp}.self_attn.q_b_proj", HEADS * QK_DIM, Q_LORA, 20 + l)
        kva_w, kva_s = add_fp8(f"{lp}.self_attn.kv_a_proj_with_mqa", SLOT, H, 30 + l)
        tensors[f"{lp}.self_attn.kv_a_layernorm.weight"] = ("BF16", [KV_LORA], bf16_bytes([1.25] * KV_LORA))
        kvb_w, kvb_s = add_fp8(f"{lp}.self_attn.kv_b_proj", HEADS * (QK_NOPE + V_DIM), KV_LORA, 40 + l)
        o_w, o_s = add_fp8(f"{lp}.self_attn.o_proj", H, HEADS * V_DIM, 50 + l)
        if l == 0:
            saved.update({
                "qb_w": qb_w, "qb_s": qb_s,
                "kva_w": kva_w, "kva_s": kva_s,
                "kvb_w": kvb_w, "kvb_s": kvb_s,
                "o_w": o_w, "o_s": o_s,
            })
        if l < DENSE_L:
            add_fp8(f"{lp}.mlp.gate_proj", DENSE_I, H, 60 + l)
            add_fp8(f"{lp}.mlp.up_proj", DENSE_I, H, 70 + l)
            add_fp8(f"{lp}.mlp.down_proj", H, DENSE_I, 80 + l)
        else:
            router_vals = [math.sin(e * 13.0 + c * 0.17) * 0.125 for e in range(EXPERTS) for c in range(H)]
            rbias_vals = [-0.5 + 0.125 * e for e in range(EXPERTS)]
            tensors[f"{lp}.mlp.gate.weight"] = ("BF16", [EXPERTS, H], bf16_bytes(router_vals))
            tensors[f"{lp}.mlp.gate.e_score_correction_bias"] = ("BF16", [EXPERTS], bf16_bytes(rbias_vals))
            if l == DENSE_L:
                saved["rbias"] = [bf16_u16_to_f32(f32_to_bf16_u16(x)) for x in rbias_vals]
            add_fp8(f"{lp}.mlp.shared_experts.gate_proj", MOE_I, H, 90 + l)
            add_fp8(f"{lp}.mlp.shared_experts.up_proj", MOE_I, H, 100 + l)
            add_fp8(f"{lp}.mlp.shared_experts.down_proj", H, MOE_I, 110 + l)
            for e in range(EXPERTS):
                add_fp8(f"{lp}.mlp.experts.{e}.gate_proj", MOE_I, H, 200 + l * 32 + e)
                add_fp8(f"{lp}.mlp.experts.{e}.up_proj", MOE_I, H, 300 + l * 32 + e)
                add_fp8(f"{lp}.mlp.experts.{e}.down_proj", H, MOE_I, 400 + l * 32 + e)

    write_safetensors(src_dir / "model.safetensors", tensors)
    saved["cfg"] = cfg
    return saved


STAGE_CHECK_C = r"""
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KEYE_VL_TP_DEGREE 16u
#include "sparkpipe/spark_keye_vl_tp16_stage_model.h"
#include "sparkpipe/spark_model_serving_adapter.h"
#include "keye_vl_stage.h"

static int check_adapter(const char *so_path, const char *want_sha)
{
    void *h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    SparkModelServingAdapterGetInterfaceFunction get_fn;
    const SparkModelServingAdapterInterface *iface;
    const SparkModelServingAdapterDescriptor *d;
    if (!h) { fprintf(stderr, "FAIL: dlopen %s: %s\n", so_path, dlerror()); return 1; }
    get_fn = (SparkModelServingAdapterGetInterfaceFunction)dlsym(h, "SparkModelServingAdapterGetInterface");
    if (!get_fn) { fprintf(stderr, "FAIL: missing SparkModelServingAdapterGetInterface in %s\n", so_path); dlclose(h); return 1; }
    iface = get_fn();
    d = iface ? iface->descriptor : 0;
    if (!d || strcmp(d->adapter_id, "keye_vl-tp16") != 0 ||
        strcmp(d->model_id, "Kwai-Keye/Keye-VL-671B-A37B") != 0 ||
        strcmp(d->model_revision, "dfbf86e7942f") != 0 ||
        strcmp(d->artifact_sha256, want_sha) != 0 ||
        d->stage_count != 16u || d->boundary_element_count != 7168u ||
        d->tree_slot_grain != 16u || d->cache_block_token_count != 64u)
    {
        fprintf(stderr, "FAIL: descriptor mismatch for %s (id=%s rev=%s stages=%u hidden=%u grain=%u)\n",
            so_path, d ? d->adapter_id : "?", d ? d->model_revision : "?",
            d ? d->stage_count : 0u, d ? d->boundary_element_count : 0u, d ? d->tree_slot_grain : 0u);
        dlclose(h);
        return 1;
    }
    dlclose(h);
    return 0;
}

static int check_stage_driver(uint32_t tp, uint32_t is_fp8)
{
    static KeyeState state;
    SparkStageRunnerConfiguration conf;
    CudaStageTensors tensors;
    uint32_t l;
    memset(&state, 0, sizeof(state));
    memset(&conf, 0, sizeof(conf));
    state.pack.base.tp_degree = tp;
    state.pack.base.tp_rank = 0u;
    state.pack.base.max_rows = 64u;
    state.pack.base.slots = 4u;
    conf.tp_degree = tp;
    conf.tp_rank = 0u;
    conf.kv_pages_per_sequence = 64u;
    conf.linear_weight_codec = is_fp8 ? SPARK_WEIGHT_CODEC_FP8_E4M3 : SPARK_WEIGHT_CODEC_BF16;
    if (KeyeAccepts(&conf) != 1u) { fprintf(stderr, "FAIL: KeyeAccepts rejected codec\n"); return 1; }
    if (KeyePrepare(&state, &conf) != SPARK_STATUS_OK) { fprintf(stderr, "FAIL: KeyePrepare\n"); return 1; }
    state.local_heads = KEYE_HEADS / tp;
    state.local_experts = KEYE_EXPERTS / tp;
    state.expert_first = 0u;
    state.dense_rows = KEYE_DENSE_INTER / tp;
    state.shared_rows = KEYE_MOE_INTER / tp;
    if (KeyeShapeFn(&state) != SPARK_STATUS_OK) { fprintf(stderr, "FAIL: KeyeShapeFn\n"); return 1; }
    if (KeyeArrange(&state) != SPARK_STATUS_OK) { fprintf(stderr, "FAIL: KeyeArrange\n"); return 1; }
    if (KeyePlan(&state, 0, 0u) == 0u) { fprintf(stderr, "FAIL: KeyePlan returned 0\n"); return 1; }
    memset(&tensors, 0, sizeof(tensors));
    if (KeyeGlobalTensors(&state, &tensors) != SPARK_STATUS_OK || tensors.count != 2u)
    {
        fprintf(stderr, "FAIL: KeyeGlobalTensors count=%u\n", tensors.count);
        return 1;
    }
    for (l = 0u; l < KEYE_LAYERS; ++l)
    {
        const uint32_t expect_cnt = (l < KEYE_DENSE_LAYERS)
            ? (is_fp8 ? 18u : 12u)
            : (is_fp8 ? 26u : 17u);
        memset(&tensors, 0, sizeof(tensors));
        if (KeyeLayerTensors(&state, l, &tensors) != SPARK_STATUS_OK || tensors.count != expect_cnt)
        {
            fprintf(stderr, "FAIL: KeyeLayerTensors layer %u count=%u expect=%u\n", l, tensors.count, expect_cnt);
            return 1;
        }
    }
    if (fabsf(KEYE_MLA_SCALE - 0.13523377886088009f) > 1e-7f)
    {
        fprintf(stderr, "FAIL: KEYE_MLA_SCALE mismatch %.9f\n", KEYE_MLA_SCALE);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 3) { fprintf(stderr, "usage: %s <adapter.dylib> <contract_sha>\n", argv[0]); return 2; }
    if (check_adapter(argv[1], argv[2]) != 0) return 1;
    if (check_stage_driver(16u, 1u) != 0) return 1;
    if (check_stage_driver(16u, 0u) != 0) return 1;
    if (check_stage_driver(1u, 1u) != 0) return 1;
    printf("PASS keye_vl C11 stage + adapter check\n");
    return 0;
}
"""


def verify_pack_math(sp_path: pathlib.Path, saved: dict, tp: int, rank: int) -> None:
    cfg, tensors, payload = read_sp_pack(sp_path)
    src_cfg = saved["cfg"]
    H = src_cfg["hidden_size"]
    HEADS = src_cfg["num_attention_heads"]
    LH = HEADS // tp
    KV_LORA = src_cfg["kv_lora_rank"]
    QK_NOPE = src_cfg["qk_nope_head_dim"]
    QK_ROPE = src_cfg["qk_rope_head_dim"]
    V_DIM = src_cfg["v_head_dim"]
    SLOT = KV_LORA + QK_ROPE

    assert cfg["tp_degree"] == tp and cfg["tp_rank"] == rank
    assert cfg["hidden"] == H and cfg["layers"] == src_cfg["num_hidden_layers"]
    assert cfg["dense_layers"] == src_cfg["first_k_dense_replace"]
    assert cfg["heads"] == HEADS and cfg["is_fp8"] == 1
    assert cfg["local_experts"] == src_cfg["n_routed_experts"] // tp
    assert cfg["expert_first"] == rank * (src_cfg["n_routed_experts"] // tp)

    for name in tensors:
        assert not name.startswith("visual.") and not name.startswith("mlp_AR."), f"vision leaked: {name}"

    # Verify YARN inv_freq exact values
    meta_yf = tensors["yarn_inv_freq"]
    assert meta_yf["kind"] == "f32" and meta_yf["shape"] == [QK_ROPE // 2]
    yf = struct.unpack_from(f"<{QK_ROPE // 2}f", payload, meta_yf["offset"])
    d, base, orig, fac, bfast, bslow = 64.0, 10000.0, 4096.0, 40.0, 32.0, 1.0
    lo = max(0.0, math.floor(d * math.log(orig / (bfast * 2.0 * math.pi)) / (2.0 * math.log(base))))
    hi = min(d - 1.0, math.ceil(d * math.log(orig / (bslow * 2.0 * math.pi)) / (2.0 * math.log(base))))
    for p in range(QK_ROPE // 2):
        inv = 1.0 / (base ** (2.0 * p / d))
        ramp = min(1.0, max(0.0, (p - lo) / (hi - lo)))
        expect = (inv / fac) * ramp + inv * (1.0 - ramp)
        assert abs(yf[p] - expect) <= 1e-6 * max(1.0, abs(expect)), (p, yf[p], expect)

    # Verify kv_a_proj_with_mqa (576 rows = non-multiple of 128) expanded per-row FP8 scales
    meta_kva_s = tensors["layers.0.attn_kv_a.scale"]
    sc_c = H // 128
    assert meta_kva_s["kind"] == "f32" and meta_kva_s["shape"] == [SLOT, sc_c]
    kva_s_got = struct.unpack_from(f"<{SLOT * sc_c}f", payload, meta_kva_s["offset"])
    for r in (0, 127, 128, 511, 512, 575):
        rb = r // 128
        for cb in range(sc_c):
            assert kva_s_got[r * sc_c + cb] == saved["kva_s"][rb * sc_c + cb], (r, cb)

    # Verify kv_b_proj FP8->BF16 dequantization and per-head uk / uv split
    meta_uk = tensors["layers.0.attn_uk"]
    meta_uv = tensors["layers.0.attn_uv"]
    assert meta_uk["kind"] == "bf16" and meta_uk["shape"] == [LH, KV_LORA, QK_NOPE]
    assert meta_uv["kind"] == "bf16" and meta_uv["shape"] == [LH, V_DIM, KV_LORA]
    uk_u16 = struct.unpack_from(f"<{LH * KV_LORA * QK_NOPE}H", payload, meta_uk["offset"])
    uv_u16 = struct.unpack_from(f"<{LH * V_DIM * KV_LORA}H", payload, meta_uv["offset"])
    kvb_w = saved["kvb_w"]
    kvb_s = saved["kvb_s"]
    sc_lat = KV_LORA // 128
    h0 = rank * LH
    per_h = QK_NOPE + V_DIM
    for h in range(LH):
        rb = (h0 + h) * per_h
        for i in (0, 17, 127):
            for j in (0, 127, 128, 511):
                raw_k = e4m3_to_f32(kvb_w[(rb + i) * KV_LORA + j])
                sc_k = kvb_s[((rb + i) // 128) * sc_lat + (j // 128)]
                want_k = f32_to_bf16_u16(raw_k * sc_k)
                got_k = uk_u16[(h * KV_LORA + j) * QK_NOPE + i]
                assert got_k == want_k, (rank, h, i, j, got_k, want_k)
                raw_v = e4m3_to_f32(kvb_w[(rb + QK_NOPE + i) * KV_LORA + j])
                sc_v = kvb_s[((rb + QK_NOPE + i) // 128) * sc_lat + (j // 128)]
                want_v = f32_to_bf16_u16(raw_v * sc_v)
                got_v = uv_u16[(h * V_DIM + i) * KV_LORA + j]
                assert got_v == want_v, (rank, h, i, j, got_v, want_v)

    # Verify e_score_correction_bias BF16 -> F32 widening on MoE layer 1
    meta_rb = tensors["layers.1.router_bias"]
    assert meta_rb["kind"] == "f32" and meta_rb["shape"] == [src_cfg["n_routed_experts"]]
    rb_got = struct.unpack_from(f"<{src_cfg['n_routed_experts']}f", payload, meta_rb["offset"])
    for e, want in enumerate(saved["rbias"]):
        assert abs(rb_got[e] - want) <= 1e-7, (e, rb_got[e], want)


def main() -> None:
    assert PACK.exists(), f"missing {PACK}"
    assert CONTRACT_PATH.exists(), f"missing {CONTRACT_PATH}"
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    assert contract["family"] == "keye_vl"
    assert contract["model_id"] == "Kwai-Keye/Keye-VL-671B-A37B"
    assert contract["source_revision"] == "dfbf86e7942f"
    assert contract["source"]["mtp_weights_present"] is False
    assert contract["model"]["layer_count"] == 61
    assert contract["model"]["first_k_dense_replace"] == 3
    assert abs(contract["attention"]["softmax_scale"] - ((0.1 * math.log(40.0) + 1.0) ** 2) / math.sqrt(192.0)) < 1e-12
    contract_sha = hashlib.sha256(CONTRACT_PATH.read_bytes()).hexdigest()

    ext = "dylib" if os.uname().sysname == "Darwin" else "so"
    adapter_so = ROOT / "build" / f"libkeye_vl_tp16_serving_adapter.{ext}"
    assert adapter_so.exists(), f"missing {adapter_so}"

    with tempfile.TemporaryDirectory(prefix="keye_vl_test_") as tmp:
        tmp_path = pathlib.Path(tmp)
        src_dir = tmp_path / "src"
        out_tp1 = tmp_path / "out_tp1"
        out_tp16 = tmp_path / "out_tp16"
        src_dir.mkdir()
        saved = make_synthetic_keye_vl(src_dir)

        subprocess.run(
            [str(PACK), "pack-keye-vl", "--source", str(src_dir), "--out", str(out_tp1), "--tp", "1", "--name", "keye_vl"],
            check=True,
        )
        sp_tp1 = out_tp1 / "keye_vl.fp8.tp1.rank0.sp"
        subprocess.run([str(PACK), "verify", str(sp_tp1)], check=True)
        verify_pack_math(sp_tp1, saved, 1, 0)

        for rk in (0, 7, 15):
            subprocess.run(
                [str(PACK), "pack-keye-vl", "--source", str(src_dir), "--out", str(out_tp16),
                 "--tp", "16", "--rank", str(rk), "--name", "keye_vl"],
                check=True,
            )
            sp_rk = out_tp16 / f"keye_vl.fp8.tp16.rank{rk}.sp"
            subprocess.run([str(PACK), "verify", str(sp_rk)], check=True)
            verify_pack_math(sp_rk, saved, 16, rk)

        c_path = tmp_path / "check_keye_vl.c"
        bin_path = tmp_path / "check_keye_vl"
        c_path.write_text(STAGE_CHECK_C, encoding="utf-8")
        subprocess.run(
            [
                CC, "-std=c11", "-Wall", "-Wextra", "-Werror",
                "-DSPARKPIPE_SKL2_HOST_LAUNCH",
                f"-I{ROOT}", f"-I{ROOT / 'build'}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}",
                f"-I{ROOT / 'modules' / 'keye_vl_tp16_resident_decode_stage' / 'include'}",
                f"-I{ROOT / 'model-families' / 'keye_vl' / 'include'}",
                f"-I{ROOT / 'model-families' / 'keye_vl' / 'source'}",
                f"-I{ROOT / 'model-families' / 'common' / 'include'}",
                str(c_path),
                str(ROOT / "build" / "libsparkpipe_runtime.a"),
                str(ROOT / "build" / "libsparkpipe_core.a"),
                "-ldl", "-lm", "-pthread",
                "-o", str(bin_path),
            ],
            check=True,
        )
        subprocess.run([str(bin_path), str(adapter_so), contract_sha], check=True)

    print("PASS test_keye_vl_pack")


if __name__ == "__main__":
    main()
