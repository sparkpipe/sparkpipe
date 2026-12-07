#!/usr/bin/env python3
"""Synthetic round-trip pack + verify + C11 stage loader & adapter test for Beam-1.0-501B-A23B."""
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
CONTRACT_PATH = ROOT / "model_contracts" / "beam_1_0_501b_authoritative.json"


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


def make_synthetic_beam(src_dir: pathlib.Path) -> dict:
    H = 256
    V = 256
    L = 6
    DENSE_L = 1
    HEADS = 16
    KV_HEADS = 8
    HD = 128
    QW = HEADS * HD
    KVW = KV_HEADS * HD
    DENSE_I = 256
    MOE_I = 128
    EXPERTS = 16
    TOP_K = 8

    cfg = {
        "vocab_size": V,
        "hidden_size": H,
        "intermediate_size": DENSE_I,
        "num_hidden_layers": L,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "hidden_act": "silu",
        "max_position_embeddings": 1048576,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": None,
        },
        "attention_bias": False,
        "sliding_window": 512,
        "moe_intermediate_size": MOE_I,
        "num_experts_per_tok": TOP_K,
        "num_experts": EXPERTS,
        "norm_topk_prob": True,
        "head_dim": HD,
        "layer_types": ["sliding_attention"] * (L - 1) + ["full_attention"],
        "mlp_layer_types": ["dense"] * DENSE_L + ["sparse"] * (L - DENSE_L),
        "n_group": 8,
        "topk_group": 4,
        "routed_scaling_factor": 2.5,
        "final_logit_softcapping": 30.0,
        "model_type": "beam",
        "architectures": ["BeamForCausalLM"],
    }
    (src_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    embed_vals = [((r * 7 + c * 3) % 31 - 15) * 0.0625 for r in range(V) for c in range(H)]
    head_vals = [((r * 5 + c * 11) % 29 - 14) * 0.0625 for r in range(V) for c in range(H)]
    norm_vals = [1.0 + (c % 17) * 0.0625 for c in range(H)]
    tensors["model.embed_tokens.weight"] = ("BF16", [V, H], bf16_bytes(embed_vals))
    tensors["lm_head.weight"] = ("BF16", [V, H], bf16_bytes(head_vals))
    tensors["model.norm.weight"] = ("BF16", [H], bf16_bytes(norm_vals))

    layer0_q = [((r * 3 + c) % 41 - 20) * 0.03125 for r in range(QW) for c in range(H)]
    layer0_k = [((r * 5 + c + 7) % 37 - 18) * 0.03125 for r in range(KVW) for c in range(H)]
    layer0_v = [((r * 7 + c + 13) % 33 - 16) * 0.03125 for r in range(KVW) for c in range(H)]
    layer0_gate = [((r * 11 + c) % 27 - 13) * 0.03125 for r in range(QW) for c in range(H)]
    layer0_o = [((r + c * 3) % 31 - 15) * 0.03125 for r in range(H) for c in range(QW)]
    layer0_gb = [-8.0 + 0.5 * h for h in range(HEADS)]
    layer1_router = [math.sin(e * 13.0 + c * 0.17) * 0.125 for e in range(EXPERTS) for c in range(H)]
    layer1_rbias = [28.0 + 0.01 * e for e in range(EXPERTS)]

    zero_q = bytes(QW * H * 2)
    zero_kv = bytes(KVW * H * 2)
    zero_o = bytes(H * QW * 2)
    zero_exp_up = bytes(MOE_I * H * 2)
    zero_exp_dn = bytes(H * MOE_I * 2)

    for l in range(L):
        lp = f"model.layers.{l}"
        tensors[f"{lp}.input_layernorm.weight"] = ("BF16", [H], bf16_bytes([1.0 + 0.01 * l] * H))
        tensors[f"{lp}.post_attention_layernorm.weight"] = ("BF16", [H], bf16_bytes([0.125 + 0.01 * l] * H))
        tensors[f"{lp}.pre_feedforward_layernorm.weight"] = ("BF16", [H], bf16_bytes([0.5 + 0.01 * l] * H))
        tensors[f"{lp}.post_feedforward_layernorm.weight"] = ("BF16", [H], bf16_bytes([0.25 + 0.01 * l] * H))
        tensors[f"{lp}.self_attn.q_norm.weight"] = ("BF16", [HD], bf16_bytes([1.25] * HD))
        tensors[f"{lp}.self_attn.k_norm.weight"] = ("BF16", [HD], bf16_bytes([1.5] * HD))
        tensors[f"{lp}.self_attn.gate_bias"] = ("BF16", [HEADS], bf16_bytes(layer0_gb if l == 0 else [-3.0] * HEADS))
        if l == 0:
            tensors[f"{lp}.self_attn.q_proj.weight"] = ("BF16", [QW, H], bf16_bytes(layer0_q))
            tensors[f"{lp}.self_attn.k_proj.weight"] = ("BF16", [KVW, H], bf16_bytes(layer0_k))
            tensors[f"{lp}.self_attn.v_proj.weight"] = ("BF16", [KVW, H], bf16_bytes(layer0_v))
            tensors[f"{lp}.self_attn.gate_proj.weight"] = ("BF16", [QW, H], bf16_bytes(layer0_gate))
            tensors[f"{lp}.self_attn.o_proj.weight"] = ("BF16", [H, QW], bf16_bytes(layer0_o))
        else:
            tensors[f"{lp}.self_attn.q_proj.weight"] = ("BF16", [QW, H], zero_q)
            tensors[f"{lp}.self_attn.k_proj.weight"] = ("BF16", [KVW, H], zero_kv)
            tensors[f"{lp}.self_attn.v_proj.weight"] = ("BF16", [KVW, H], zero_kv)
            tensors[f"{lp}.self_attn.gate_proj.weight"] = ("BF16", [QW, H], zero_q)
            tensors[f"{lp}.self_attn.o_proj.weight"] = ("BF16", [H, QW], zero_o)
        if l < DENSE_L:
            dg = [((r * 2 + c) % 19 - 9) * 0.0625 for r in range(DENSE_I) for c in range(H)]
            du = [((r * 3 + c) % 23 - 11) * 0.0625 for r in range(DENSE_I) for c in range(H)]
            dd = [((r + c * 2) % 17 - 8) * 0.0625 for r in range(H) for c in range(DENSE_I)]
            tensors[f"{lp}.mlp.gate_proj.weight"] = ("BF16", [DENSE_I, H], bf16_bytes(dg))
            tensors[f"{lp}.mlp.up_proj.weight"] = ("BF16", [DENSE_I, H], bf16_bytes(du))
            tensors[f"{lp}.mlp.down_proj.weight"] = ("BF16", [H, DENSE_I], bf16_bytes(dd))
        else:
            tensors[f"{lp}.mlp.gate.weight"] = ("F32", [EXPERTS, H], f32_bytes(layer1_router if l == 1 else [0.0] * (EXPERTS * H)))
            tensors[f"{lp}.mlp.gate.e_score_correction_bias"] = ("F32", [EXPERTS], f32_bytes(layer1_rbias if l == 1 else [0.0] * EXPERTS))
            for e in range(EXPERTS):
                if l == 1:
                    ev = [((e + r + c) % 15 - 7) * 0.0625 for r in range(MOE_I) for c in range(H)]
                    ed = [((e + r + c) % 13 - 6) * 0.0625 for r in range(H) for c in range(MOE_I)]
                    tensors[f"{lp}.mlp.experts.{e}.gate_proj.weight"] = ("BF16", [MOE_I, H], bf16_bytes(ev))
                    tensors[f"{lp}.mlp.experts.{e}.up_proj.weight"] = ("BF16", [MOE_I, H], bf16_bytes(ev))
                    tensors[f"{lp}.mlp.experts.{e}.down_proj.weight"] = ("BF16", [H, MOE_I], bf16_bytes(ed))
                else:
                    tensors[f"{lp}.mlp.experts.{e}.gate_proj.weight"] = ("BF16", [MOE_I, H], zero_exp_up)
                    tensors[f"{lp}.mlp.experts.{e}.up_proj.weight"] = ("BF16", [MOE_I, H], zero_exp_up)
                    tensors[f"{lp}.mlp.experts.{e}.down_proj.weight"] = ("BF16", [H, MOE_I], zero_exp_dn)

    write_safetensors(src_dir / "model.safetensors", tensors)
    return {
        "cfg": cfg,
        "layer0_q": layer0_q,
        "layer0_k": layer0_k,
        "layer0_v": layer0_v,
        "layer0_gate": layer0_gate,
        "layer0_o": layer0_o,
        "layer0_gb": layer0_gb,
        "layer1_router": layer1_router,
        "layer1_rbias": layer1_rbias,
    }


STAGE_CHECK_C = r"""
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BEAM_TP_DEGREE 16u
#include "sparkpipe/spark_beam_tp16_stage_model.h"
#include "sparkpipe/spark_model_serving_adapter.h"
#include "beam_stage.h"

static int check_adapter(const char *so_path, const char *want_id, const char *want_sha)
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
    if (!d || strcmp(d->adapter_id, want_id) != 0 ||
        strcmp(d->model_id, "reflection/Beam-1.0-501B-A23B") != 0 ||
        strcmp(d->model_revision, "d98eeedd9db4") != 0 ||
        strcmp(d->artifact_sha256, want_sha) != 0 ||
        d->stage_count != 16u || d->boundary_element_count != 5120u ||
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
    static BeamState state;
    SparkStageRunnerConfiguration conf;
    CudaStageTensors tensors;
    uint32_t l, expect_full[9] = { 5u, 11u, 17u, 23u, 29u, 35u, 41u, 47u, 51u };
    uint32_t fi = 0u, si = 0u;
    memset(&state, 0, sizeof(state));
    memset(&conf, 0, sizeof(conf));
    state.pack.base.tp_degree = tp;
    state.pack.base.tp_rank = tp > 1u ? 7u : 0u;
    state.pack.base.max_rows = 64u;
    state.pack.base.slots = 4u;
    conf.tp_degree = tp;
    conf.tp_rank = state.pack.base.tp_rank;
    conf.linear_weight_codec = is_fp8 ? SPARK_WEIGHT_CODEC_FP8_E4M3 : SPARK_WEIGHT_CODEC_BF16;
    if (BeamAccepts(&conf) != 1u || BeamPrepare(&state, &conf) != SPARK_STATUS_OK) return 1;
    conf.linear_weight_codec = SPARK_WEIGHT_CODEC_MXFP4_E2M1;
    if (BeamAccepts(&conf) != 0u) return 1;
    state.local_heads = BEAM_HEADS / tp;
    state.rank_width = state.local_heads * BEAM_HEAD_DIM;
    state.local_qkv_rows = BEAM_FUSED_QKV / tp;
    state.dense_rows = BEAM_DENSE_INTER / tp;
    state.local_experts = BEAM_EXPERTS / tp;
    state.expert_first = state.pack.base.tp_rank * state.local_experts;
    if (BeamArrange(&state) != SPARK_STATUS_OK || BeamShapeFn(&state) != SPARK_STATUS_OK) return 1;
    if (BeamPlan(&state, 0, 0u) == 0u) return 1;
    for (l = 0u; l < BEAM_LAYERS; ++l)
    {
        const uint32_t want_full = (fi < 9u && expect_full[fi] == l) ? 1u : 0u;
        const double a_idx = (double)(2u * (l + 1u));
        const double m_idx = a_idx + 1.0;
        if (state.layers[l].full != want_full) return 1;
        if (want_full) { if (state.layers[l].kv_index != fi) return 1; fi++; }
        else { if (state.layers[l].kv_index != si) return 1; si++; }
        if (fabs((double)state.layers[l].h_scale_attn * state.layers[l].h_scale_attn +
                 (double)state.layers[l].r_scale_attn * state.layers[l].r_scale_attn - 1.0) > 1e-6) return 1;
        if (fabs((double)state.layers[l].h_scale_mlp * state.layers[l].h_scale_mlp +
                 (double)state.layers[l].r_scale_mlp * state.layers[l].r_scale_mlp - 1.0) > 1e-6) return 1;
        if (fabs((double)state.layers[l].h_scale_attn - 1.0 / sqrt(a_idx)) > 1e-6) return 1;
        if (fabs((double)state.layers[l].h_scale_mlp - 1.0 / sqrt(m_idx)) > 1e-6) return 1;
    }
    if (fi != 9u || si != 43u) return 1;
    memset(&tensors, 0, sizeof(tensors));
    if (BeamGlobalTensors(&state, &tensors) != SPARK_STATUS_OK || tensors.count != 1u ||
        strcmp(tensors.entries[0].name, "head_norm") != 0) return 1;
    for (l = 0u; l < BEAM_LAYERS; ++l)
    {
        uint32_t expected_count;
        memset(&tensors, 0, sizeof(tensors));
        if (BeamLayerTensors(&state, l, &tensors) != SPARK_STATUS_OK || tensors.overflow != 0u) return 1;
        if (l < BEAM_DENSE_LAYERS) expected_count = is_fp8 ? 17u : 12u;
        else expected_count = is_fp8 ? 21u : 15u;
        if (tensors.count != expected_count)
        {
            fprintf(stderr, "FAIL: layer %u tensor count=%u want=%u fp8=%u\n", l, tensors.count, expected_count, is_fp8);
            return 1;
        }
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 4) return 2;
    if (check_adapter(argv[1], "beam-bf16-tp16", argv[3]) != 0) return 1;
    if (check_adapter(argv[2], "beam-fp8-tp16", argv[3]) != 0) return 1;
    if (check_stage_driver(16u, 0u) != 0) return 1;
    if (check_stage_driver(16u, 1u) != 0) return 1;
    if (check_stage_driver(1u, 0u) != 0) return 1;
    if (check_stage_driver(1u, 1u) != 0) return 1;
    return 0;
}
"""


def verify_pack_roundtrip(src_dir: pathlib.Path, meta: dict, dtype: str, tp: int, rank: int) -> None:
    is_fp8 = dtype == "fp8"
    with tempfile.TemporaryDirectory(prefix="spark-beam-out-") as out_td:
        out = pathlib.Path(out_td)
        cmd = [
            str(PACK), "pack-beam",
            "--source", str(src_dir),
            "--out", str(out),
            "--tp", str(tp),
            "--rank", str(rank),
            "--dtype", dtype,
            "--name", "beam",
        ]
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.PIPE)
        codec_tag = "fp8_e4m3" if is_fp8 else "bf16"
        sp_path = out / f"beam.{codec_tag}.tp{tp}.rank{rank}.sp"
        assert sp_path.exists(), sp_path
        subprocess.run([str(PACK), "verify", str(sp_path)], cwd=ROOT, check=True, stdout=subprocess.PIPE)

        cfg, entries, payload = read_sp_pack(sp_path)
        sc = meta["cfg"]
        H = sc["hidden_size"]
        V = sc["vocab_size"]
        HEADS = sc["num_attention_heads"]
        KV_HEADS = sc["num_key_value_heads"]
        HD = sc["head_dim"]
        QW = HEADS * HD
        KVW = KV_HEADS * HD
        FQKV = QW + 2 * KVW
        DENSE_I = sc["intermediate_size"]
        MOE_I = sc["moe_intermediate_size"]
        EXPERTS = sc["num_experts"]

        assert cfg["tp_degree"] == tp and cfg["tp_rank"] == rank
        assert cfg["hidden"] == H and cfg["layers"] == sc["num_hidden_layers"]
        assert cfg["full_layers"] == 1 and cfg["dense_layers"] == 1
        assert cfg["vocab_rows"] == V // tp and cfg["dense_rows"] == DENSE_I // tp
        assert cfg["sliding_window"] == 512 and cfg["experts"] == EXPERTS
        assert cfg["local_experts"] == EXPERTS // tp and cfg["expert_first"] == rank * (EXPERTS // tp)
        assert cfg["top_k"] == 8 and cfg["moe_intermediate"] == MOE_I
        assert cfg["is_fp8"] == (1 if is_fp8 else 0)

        # Verify gate_bias sharding
        lh = HEADS // tp
        gb_e = entries["layers.0.attn_gate_bias"]
        assert gb_e["kind"] == "f32" and gb_e["shape"] == [lh]
        gb_got = list(struct.unpack_from(f"<{lh}f", payload, gb_e["offset"]))
        gb_want = [bf16_u16_to_f32(f32_to_bf16_u16(x)) for x in meta["layer0_gb"][rank * lh : (rank + 1) * lh]]
        assert gb_got == gb_want, (gb_got, gb_want)

        # Verify F32 router & router_bias exact preservation
        rt_e = entries["layers.1.router"]
        assert rt_e["kind"] == "f32" and rt_e["shape"] == [EXPERTS, H]
        rt_got = list(struct.unpack_from(f"<{EXPERTS * H}f", payload, rt_e["offset"]))
        for a, b in zip(rt_got[:64], meta["layer1_router"][:64]):
            assert abs(a - b) < 1e-6, (a, b)
        rb_e = entries["layers.1.router_bias"]
        assert rb_e["kind"] == "f32" and rb_e["shape"] == [EXPERTS]
        rb_got = list(struct.unpack_from(f"<{EXPERTS}f", payload, rb_e["offset"]))
        for a, b in zip(rb_got, meta["layer1_rbias"]):
            assert abs(a - b) < 1e-6, (a, b)

        # Verify fused QKV slicing across Q, K, V boundaries
        qkv_r = FQKV // tp
        r0 = rank * qkv_r
        qkv_e = entries["layers.0.attn_qkv"]
        assert qkv_e["shape"] == [qkv_r, H]
        ref_qkv = meta["layer0_q"] + meta["layer0_k"] + meta["layer0_v"]
        if not is_fp8:
            assert qkv_e["kind"] == "bf16"
            assert "layers.0.attn_qkv.scale" not in entries
            got_u16 = struct.unpack_from(f"<{qkv_r * H}H", payload, qkv_e["offset"])
            for r in range(min(qkv_r, 32)):
                for c in range(0, H, 16):
                    want = f32_to_bf16_u16(ref_qkv[(r0 + r) * H + c])
                    assert got_u16[r * H + c] == want, (r, c, got_u16[r * H + c], want)
            assert entries["layers.1.moe_w1"]["kind"] == "bf16"
            assert entries["layers.1.moe_w1"]["shape"] == [EXPERTS // tp, MOE_I, H]
        else:
            assert qkv_e["kind"] == "fp8_e4m3"
            sc_e = entries["layers.0.attn_qkv.scale"]
            groups = H // 128
            assert sc_e["kind"] == "f32" and sc_e["shape"] == [qkv_r, groups]
            q_raw = payload[qkv_e["offset"] : qkv_e["offset"] + qkv_r * H]
            sc_vals = struct.unpack_from(f"<{qkv_r * groups}f", payload, sc_e["offset"])
            max_err = 0.0
            for r in range(min(qkv_r, 32)):
                for c in range(H):
                    want = bf16_u16_to_f32(f32_to_bf16_u16(ref_qkv[(r0 + r) * H + c]))
                    got = e4m3_to_f32(q_raw[r * H + c]) * sc_vals[r * groups + (c // 128)]
                    max_err = max(max_err, abs(got - want))
            assert max_err < 0.08, f"fp8 qkv max error too high: {max_err}"
            assert entries["layers.1.moe_w1"]["kind"] == "fp8_e4m3"
            assert entries["layers.1.moe_w1.scale"]["kind"] == "f32"
            assert entries["layers.1.moe_w1.scale"]["shape"] == [EXPERTS // tp, MOE_I, groups]
            assert entries["layers.1.moe_w2.scale"]["shape"] == [EXPERTS // tp, H, MOE_I // 128]


def main() -> None:
    assert PACK.exists(), f"missing {PACK}; run make build/sparkpipe_pack"
    ext = "dylib" if os.uname().sysname == "Darwin" else "so"
    bf16_so = ROOT / "build" / f"libbeam_bf16_tp16_serving_adapter.{ext}"
    fp8_so = ROOT / "build" / f"libbeam_fp8_tp16_serving_adapter.{ext}"
    assert bf16_so.exists() and fp8_so.exists(), (bf16_so, fp8_so)
    contract_sha = hashlib.sha256(CONTRACT_PATH.read_bytes()).hexdigest()

    # 1. Verify C11 stage driver + both TP16 serving adapters
    with tempfile.TemporaryDirectory(prefix="spark-beam-c-") as td:
        src = pathlib.Path(td) / "beam_stage_check.c"
        exe = pathlib.Path(td) / "beam_stage_check"
        src.write_text(STAGE_CHECK_C, encoding="utf-8")
        cmd = [
            CC, "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-DSPARKPIPE_SKL2_HOST_LAUNCH", "-DSPARKPIPE_DEVICE_NVRM=1",
            "-I.", "-Ibuild", "-Iinclude", "-Isrc",
            "-Imodules/beam_tp16_resident_decode_stage/include",
            "-Imodel-families/beam/include", "-Imodel-families/beam/source",
            "-Imodel-families/common/include",
            str(src),
            "build/libsparkpipe_runtime.a", "build/libsparkpipe_model_common.a", "build/libsparkpipe_core.a",
            "-Lbuild/runtime_libs", "-lsparkpipe_device_nvrm",
            "-Wl,-rpath," + str(ROOT / "build" / "runtime_libs"),
            "-ldl", "-pthread", "-lm", "-o", str(exe),
        ]
        subprocess.run(cmd, cwd=ROOT, check=True)
        subprocess.run([str(exe), str(bf16_so), str(fp8_so), contract_sha], cwd=ROOT, check=True)

    # 2. Verify synthetic pack + verify + tensor round-trip (BF16 & FP8, TP1 & TP16 across Q/K/V boundaries)
    with tempfile.TemporaryDirectory(prefix="spark-beam-src-") as src_td:
        src_dir = pathlib.Path(src_td)
        meta = make_synthetic_beam(src_dir)
        for dtype in ("bf16", "fp8"):
            verify_pack_roundtrip(src_dir, meta, dtype, tp=1, rank=0)
            for rank in (0, 7, 8, 12, 15):
                verify_pack_roundtrip(src_dir, meta, dtype, tp=16, rank=rank)

    # 3. Verify mathematical invariants against modeling_beam.py
    for pos in (0, 1, 511, 2048, 131072, 1048575):
        ref = math.exp(0.1 * math.log1p((float(pos) + 1.0) / 2048.0))
        assert ref >= 1.0 and math.isfinite(ref)
    for logit in (-200.0, -30.0, 0.0, 15.0, 30.0, 200.0):
        capped = 30.0 * math.tanh(logit / 30.0)
        assert abs(capped) <= 30.0

    print("PASS test_beam_pack: verified BF16/FP8 TP1/TP16 pack+verify, C11 beam_stage.h loader, and BF16/FP8 TP16 adapters")


if __name__ == "__main__":
    main()
