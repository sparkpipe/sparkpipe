#!/usr/bin/env python3
import ctypes
import hashlib
import json
import os
import platform
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
SHLIB_EXT = "dylib" if platform.system() == "Darwin" else "so"

CODEC_BF16 = 1
CODEC_FP8_E4M3 = 5
CODEC_NVFP4 = 6


class SparkModelServingAdapterDescriptor(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("descriptor_bytes", ctypes.c_uint32),
        ("capability_flags", ctypes.c_uint32),
        ("stage_count", ctypes.c_uint32),
        ("layer_count", ctypes.c_uint32),
        ("boundary_format", ctypes.c_uint32),
        ("boundary_element_count", ctypes.c_uint32),
        ("boundary_element_bytes", ctypes.c_uint32),
        ("linear_weight_codec", ctypes.c_uint32),
        ("expert_weight_codec", ctypes.c_uint32),
        ("kv_cache_codec", ctypes.c_uint32),
        ("max_inflight_submission_count", ctypes.c_uint32),
        ("max_active_sequence_count", ctypes.c_uint32),
        ("max_input_row_count", ctypes.c_uint32),
        ("max_resident_sequence_count", ctypes.c_uint32),
        ("max_output_token_count", ctypes.c_uint32),
        ("max_speculative_token_count", ctypes.c_uint32),
        ("adapter_id", ctypes.c_char_p),
        ("model_id", ctypes.c_char_p),
        ("model_revision", ctypes.c_char_p),
        ("driver_program_name", ctypes.c_char_p),
        ("artifact_sha256", ctypes.c_char_p),
        ("stage_layer_counts", ctypes.c_uint32 * 16),
        ("boundary_sideband_kinds", ctypes.c_uint32 * 16),
        ("boundary_sideband_bytes_per_sequence", ctypes.c_uint32 * 16),
        ("minimum_efficient_submission_row_count", ctypes.c_uint32),
        ("cache_block_token_count", ctypes.c_uint32),
        ("parallel_group_size", ctypes.c_uint32),
        ("cache_checkpoint_token_count", ctypes.c_uint32),
        ("max_verify_row_count", ctypes.c_uint32),
        ("tree_slot_grain", ctypes.c_uint32),
    ]


class SparkModelServingAdapterInterface(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("interface_bytes", ctypes.c_uint32),
        ("descriptor", ctypes.POINTER(SparkModelServingAdapterDescriptor)),
    ]


def parse_elf64_sections(blob: bytes):
    assert blob[:4] == b"\x7fELF" and blob[4] == 2, "not ELF64"
    e_shoff = struct.unpack_from("<Q", blob, 40)[0]
    e_flags = struct.unpack_from("<I", blob, 48)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", blob, 58)
    shstr_hdr = e_shoff + e_shstrndx * e_shentsize
    shstr_off = struct.unpack_from("<Q", blob, shstr_hdr + 24)[0]
    shstr_sz = struct.unpack_from("<Q", blob, shstr_hdr + 32)[0]
    shstr = blob[shstr_off : shstr_off + shstr_sz]
    secs = {}
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, sh_type = struct.unpack_from("<II", blob, off)
        sh_offset, sh_size = struct.unpack_from("<QQ", blob, off + 24)
        end = shstr.index(b"\x00", sh_name)
        name = shstr[sh_name:end].decode("ascii", errors="replace")
        secs[name] = (sh_type, blob[sh_offset : sh_offset + sh_size])
    return e_flags, secs


def extract_nv_compat_attr_0b(compat_bytes: bytes):
    pos = 0
    while pos + 4 <= len(compat_bytes):
        fmt, attr = compat_bytes[pos], compat_bytes[pos + 1]
        if fmt == 0x04:
            val_len = struct.unpack_from("<H", compat_bytes, pos + 2)[0]
            payload = compat_bytes[pos + 4 : pos + 4 + val_len]
            if attr == 0x0B:
                return struct.unpack_from("<Q", payload, 0)[0]
            pos += 4 + val_len
        elif fmt in (0x01, 0x02, 0x03):
            pos += 4
        else:
            break
    return None


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_sm120_elf_compat_parity():
    skl2c = BUILD / "skl2c"
    assert skl2c.is_file(), f"missing {skl2c}"
    fix120 = (ROOT / "tests/fixtures/nvrm/fixture_kernels.sm_120a.cubin").read_bytes()
    fix121 = (ROOT / "tests/fixtures/nvrm/fixture_kernels.sm_121a.cubin").read_bytes()
    f120_flags, f120_secs = parse_elf64_sections(fix120)
    f121_flags, f121_secs = parse_elf64_sections(fix121)
    assert extract_nv_compat_attr_0b(f120_secs[".nv.compat"][1]) == 0x50
    assert extract_nv_compat_attr_0b(f121_secs[".nv.compat"][1]) == 0x00

    with tempfile.TemporaryDirectory() as td:
        for arch, want_flags, want_compat, want_sm in [
            ("sm_120a", f120_flags, 0x50, 120),
            ("sm_121a", f121_flags, 0x00, 121),
        ]:
            out = Path(td) / f"g4_{arch}.cubin"
            subprocess.run(
                [
                    str(skl2c),
                    "--arch", arch,
                    "--only", "g4_attn_prep_store_128",
                    "-o", str(out),
                    str(ROOT / "skl2/kernels/attention.skl2"),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            e_flags, secs = parse_elf64_sections(out.read_bytes())
            assert e_flags == want_flags, f"{arch}: e_flags {e_flags:#x} != {want_flags:#x}"
            got_compat = extract_nv_compat_attr_0b(secs[".nv.compat"][1])
            assert got_compat == want_compat, f"{arch}: .nv.compat[0x0B]={got_compat:#x} != {want_compat:#x}"
            assert arch.encode("ascii") in secs[".note.nv.tkinfo"][1]
            cuinfo = secs[".note.nv.cuinfo"][1]
            assert struct.pack("<HHI", 2, want_sm, 130) in cuinfo
    print("PASS sm120_elf_compat_parity: sm_120a (.nv.compat 0x50, e_flags 0x06007802) & sm_121a (.nv.compat 0x00) match nvcc fixtures")


def test_skl2_bundles_sm120():
    arch_stamp = BUILD / "cuda_arch"
    assert arch_stamp.is_file() and arch_stamp.read_text().strip() == "sm_120a", "build/cuda_arch must be sm_120a"
    bundle_dir = BUILD / "bundles"
    bundles = sorted(bundle_dir.glob("*.skl2bin"))
    assert len(bundles) >= 30, f"expected >= 30 SM120 bundles, found {len(bundles)}"
    assert (bundle_dir / "GigaChat4Skl2.skl2bin").is_file(), "missing GigaChat4Skl2.skl2bin"
    total_kernels = 0
    for path in bundles:
        raw = path.read_bytes()
        magic, version, hdr_bytes = struct.unpack_from("<8sII", raw, 0)
        assert magic == b"SKL2BIN\x00", f"{path.name}: bad magic"
        assert version == 2 and hdr_bytes == 168, f"{path.name}: version={version} hdr={hdr_bytes}"
        arch = raw[16:32].split(b"\x00", 1)[0].decode("ascii")
        assert arch == "sm_120a", f"{path.name}: arch={arch} != sm_120a"
        sha = raw[112:144]
        h = hashlib.sha256()
        h.update(raw[:112])
        h.update(b"\x00" * 32)
        h.update(raw[144:])
        assert h.digest() == sha, f"{path.name}: sha256 mismatch"
        kcount, kt_bytes, man_bytes, cubin_bytes = struct.unpack_from("<IIQQ", raw, 144)
        total_kernels += kcount
        cubin = raw[hdr_bytes + kt_bytes + man_bytes :]
        assert len(cubin) == cubin_bytes
        e_flags, secs = parse_elf64_sections(cubin)
        assert e_flags == 0x06007802, f"{path.name}: e_flags={e_flags:#x}"
        assert extract_nv_compat_attr_0b(secs[".nv.compat"][1]) == 0x50, f"{path.name}: .nv.compat != 0x50"
    print(f"PASS skl2_bundles_sm120: {len(bundles)} bundles ({total_kernels} kernels) verified for sm_120a")


def test_rtx5090_tp1_adapters_dlopen():
    expected = [
        ("raon1_nano", "raon1_nano", 24, 1536, CODEC_BF16, CODEC_BF16, "model_contracts/raon1_nano_authoritative.json"),
        ("inkling2_mini", "inkling2_mini", 24, 2304, CODEC_BF16, CODEC_NVFP4, "model_contracts/inkling2_mini_authoritative.json"),
        ("qwen4_35b", "qwen4_35b", 40, 2048, CODEC_BF16, CODEC_NVFP4, "model_contracts/qwen4_35b_authoritative.json"),
        ("qwen38_27b", "qwen38_27b", 64, 5120, CODEC_FP8_E4M3, CODEC_FP8_E4M3, "model_contracts/qwen38_27b_authoritative.json"),
        ("daisyrose_27b_fp8", "daisyrose_27b", 64, 5120, CODEC_FP8_E4M3, CODEC_FP8_E4M3, "model_contracts/daisyrose_27b_authoritative.json"),
        ("raon1_mini", "raon1_mini", 25, 2560, CODEC_BF16, CODEC_FP8_E4M3, "model_contracts/raon1_mini_authoritative.json"),
        ("qwen35_2b_bf16", "qwen35_2b", 24, 2048, CODEC_BF16, CODEC_BF16, "model_contracts/qwen35_2b_authoritative.json"),
        ("qwen35_4b_bf16", "qwen35_4b", 32, 2560, CODEC_BF16, CODEC_BF16, "model_contracts/qwen35_4b_authoritative.json"),
        ("mimo26_distill_qwen_9b", "mimo26_distill_qwen_9b", 32, 4096, CODEC_BF16, CODEC_BF16, "model_contracts/mimo26_distill_qwen_9b_authoritative.json"),
        ("gemma4_12b", "gemma4_12b", 48, 3840, CODEC_BF16, CODEC_BF16, "model_contracts/gemma4_12b_authoritative.json"),
        ("deepseek_prover_v2_7b", "deepseek_prover_v2_7b", 30, 4096, CODEC_BF16, CODEC_BF16, "model_contracts/deepseek_prover_v2_7b_authoritative.json"),
        ("joyai_vl", "joyai_vl", 36, 4096, CODEC_BF16, CODEC_BF16, "model_contracts/joyai_vl_interaction_authoritative.json"),
    ]
    for stem, prog, layers, hidden, lin_c, exp_c, contract_rel in expected:
        lib_path = BUILD / f"lib{stem}_tp1_serving_adapter.{SHLIB_EXT}"
        assert lib_path.is_file(), f"missing {lib_path}"
        lib = ctypes.CDLL(str(lib_path))
        fn = lib.SparkModelServingAdapterGetInterface
        fn.restype = ctypes.POINTER(SparkModelServingAdapterInterface)
        iface = fn().contents
        assert iface.abi_version == 40, f"{stem}: abi {iface.abi_version}"
        desc = iface.descriptor.contents
        assert desc.abi_version == 40, f"{stem}: desc abi {desc.abi_version}"
        assert desc.stage_count == 1, f"{stem}: tp={desc.stage_count}"
        assert desc.stage_layer_counts[0] == layers, f"{stem}: stage0 layers={desc.stage_layer_counts[0]} != {layers}"
        assert desc.tree_slot_grain in (0, 1), f"{stem}: tree_slot_grain={desc.tree_slot_grain}"
        assert desc.layer_count == layers, f"{stem}: layers={desc.layer_count} != {layers}"
        assert desc.boundary_element_count == hidden, f"{stem}: hidden={desc.boundary_element_count} != {hidden}"
        assert desc.linear_weight_codec == lin_c, f"{stem}: lin={desc.linear_weight_codec} != {lin_c}"
        assert desc.expert_weight_codec == exp_c, f"{stem}: exp={desc.expert_weight_codec} != {exp_c}"
        assert desc.driver_program_name.decode() == prog, f"{stem}: prog={desc.driver_program_name}"
        want_sha = file_sha256(ROOT / contract_rel)
        assert desc.artifact_sha256.decode() == want_sha, f"{stem}: contract sha mismatch"
    print(f"PASS rtx5090_tp1_adapters_dlopen: all {len(expected)} RTX 5090 TP=1 NVRM+SKL2 adapters loaded and verified")


def write_safetensors(path: Path, tensors: dict):
    header = {}
    chunks = []
    off = 0
    for name, (dtype, shape, payload) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(payload)]}
        chunks.append(payload)
        off += len(payload)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for c in chunks:
            f.write(c)


def bf16_buf(count: int, val: float = 0.25) -> bytes:
    u32 = struct.unpack("<I", struct.pack("<f", val))[0]
    u16 = (u32 >> 16) & 0xFFFF
    return struct.pack("<H", u16) * count


def f32_buf(count: int, val: float = 1.0) -> bytes:
    return struct.pack("<f", val) * count


def read_pack_header(pack_path: Path):
    data = pack_path.read_bytes()
    assert data[:4] == b"SPK2" or data[:4] == b"SPPK" or b'"tensors"' in data[:65536]
    jstart = data.index(b"{")
    depth = 0
    end = jstart
    for i in range(jstart, len(data)):
        ch = data[i]
        if ch == ord("{"):
            depth += 1
        elif ch == ord("}"):
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    return json.loads(data[jstart:end].decode("utf-8"))


def test_pack_gemma4_and_qwen38_tp1():
    pack_bin = BUILD / "sparkpipe_pack"
    assert pack_bin.is_file(), f"missing {pack_bin}"
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        g4_src = root / "gemma4_src"
        g4_out = root / "gemma4_out"
        g4_src.mkdir()
        H, V, I, Q, SKV, SD, FKV, FD = 64, 128, 128, 4, 2, 16, 1, 32
        (g4_src / "config.json").write_text(json.dumps({
            "text_config": {
                "hidden_size": H, "num_hidden_layers": 2, "vocab_size": V, "intermediate_size": I,
                "num_attention_heads": Q, "num_key_value_heads": SKV, "head_dim": SD,
                "num_global_key_value_heads": FKV, "global_head_dim": FD,
                "sliding_window": 1024, "attention_k_eq_v": True,
                "layer_types": ["sliding_attention", "full_attention"],
            }
        }))
        pfx = "model.language_model."
        t = {
            f"{pfx}embed_tokens.weight": ("BF16", [V, H], bf16_buf(V * H, 0.5)),
            f"{pfx}norm.weight": ("BF16", [H], bf16_buf(H, 1.0)),
        }
        for l, (full, hd, kvh) in enumerate([(False, SD, SKV), (True, FD, FKV)]):
            lp = f"{pfx}layers.{l}."
            t[f"{lp}input_layernorm.weight"] = ("BF16", [H], bf16_buf(H, 1.0))
            t[f"{lp}post_attention_layernorm.weight"] = ("BF16", [H], bf16_buf(H, 1.0))
            t[f"{lp}pre_feedforward_layernorm.weight"] = ("BF16", [H], bf16_buf(H, 1.0))
            t[f"{lp}post_feedforward_layernorm.weight"] = ("BF16", [H], bf16_buf(H, 1.0))
            t[f"{lp}layer_scalar"] = ("F32", [1], f32_buf(1, 0.75))
            t[f"{lp}self_attn.q_norm.weight"] = ("BF16", [hd], bf16_buf(hd, 1.0))
            t[f"{lp}self_attn.k_norm.weight"] = ("BF16", [hd], bf16_buf(hd, 1.0))
            t[f"{lp}self_attn.q_proj.weight"] = ("BF16", [Q * hd, H], bf16_buf(Q * hd * H, 0.25))
            t[f"{lp}self_attn.k_proj.weight"] = ("BF16", [kvh * hd, H], bf16_buf(kvh * hd * H, 0.25))
            if not full:
                t[f"{lp}self_attn.v_proj.weight"] = ("BF16", [kvh * hd, H], bf16_buf(kvh * hd * H, 0.25))
            t[f"{lp}self_attn.o_proj.weight"] = ("BF16", [H, Q * hd], bf16_buf(H * Q * hd, 0.25))
            t[f"{lp}mlp.gate_proj.weight"] = ("BF16", [I, H], bf16_buf(I * H, 0.25))
            t[f"{lp}mlp.up_proj.weight"] = ("BF16", [I, H], bf16_buf(I * H, 0.25))
            t[f"{lp}mlp.down_proj.weight"] = ("BF16", [H, I], bf16_buf(H * I, 0.25))
        write_safetensors(g4_src / "model.safetensors", t)
        subprocess.run([str(pack_bin), "pack-gemma4", "--source", str(g4_src), "--out", str(g4_out), "--tp", "1", "--name", "g4_12b"], check=True, capture_output=True)
        p = g4_out / "g4_12b.tp1.rank00.pack"
        hdr = read_pack_header(p)
        tmap = hdr["tensors"]
        assert hdr["config"]["tp_degree"] == 1 and hdr["config"]["sliding_window"] == 1024 and hdr["config"]["ffn_rows"] == I
        assert "embed" in tmap and "head" not in tmap and "head_norm" in tmap
        assert tmap["layers.0.attn_qkv"]["shape"] == [(Q + 2 * SKV) * SD, H]
        assert tmap["layers.1.attn_qkv"]["shape"] == [(Q + FKV) * FD, H]
        assert "layers.0.post_attn_norm" in tmap and "layers.0.layer_scalar" in tmap and "layers.1.attn_q_norm" in tmap

        ll_src = root / "llama_src"
        ll_out = root / "llama_out"
        ll_src.mkdir()
        (ll_src / "config.json").write_text(json.dumps({
            "hidden_size": H, "num_hidden_layers": 1, "vocab_size": V, "intermediate_size": I,
            "num_attention_heads": 4, "num_key_value_heads": 4, "sliding_window": None,
        }))
        lt = {
            "model.embed_tokens.weight": ("BF16", [V, H], bf16_buf(V * H, 0.5)),
            "lm_head.weight": ("BF16", [V, H], bf16_buf(V * H, 0.25)),
            "model.norm.weight": ("BF16", [H], bf16_buf(H, 1.0)),
            "model.layers.0.input_layernorm.weight": ("BF16", [H], bf16_buf(H, 1.0)),
            "model.layers.0.post_attention_layernorm.weight": ("BF16", [H], bf16_buf(H, 1.0)),
            "model.layers.0.self_attn.q_proj.weight": ("BF16", [H, H], bf16_buf(H * H, 0.25)),
            "model.layers.0.self_attn.k_proj.weight": ("BF16", [H, H], bf16_buf(H * H, 0.25)),
            "model.layers.0.self_attn.v_proj.weight": ("BF16", [H, H], bf16_buf(H * H, 0.25)),
            "model.layers.0.self_attn.o_proj.weight": ("BF16", [H, H], bf16_buf(H * H, 0.25)),
            "model.layers.0.mlp.gate_proj.weight": ("BF16", [I, H], bf16_buf(I * H, 0.25)),
            "model.layers.0.mlp.up_proj.weight": ("BF16", [I, H], bf16_buf(I * H, 0.25)),
            "model.layers.0.mlp.down_proj.weight": ("BF16", [H, I], bf16_buf(H * I, 0.25)),
        }
        write_safetensors(ll_src / "model.safetensors", lt)
        subprocess.run([str(pack_bin), "pack-gemma4", "--source", str(ll_src), "--out", str(ll_out), "--tp", "1", "--name", "dsprover7b"], check=True, capture_output=True)
        lhdr = read_pack_header(ll_out / "dsprover7b.tp1.rank00.pack")
        ltmap = lhdr["tensors"]
        assert lhdr["config"]["sliding_window"] == 0 and lhdr["config"]["ffn_rows"] == I
        assert "head" in ltmap and "layers.0.pre_ff_norm" in ltmap and "layers.0.post_attn_norm" not in ltmap and "layers.0.attn_q_norm" not in ltmap
        assert ltmap["layers.0.attn_qkv"]["shape"] == [3 * H, H]

        jv_src = root / "joyai_src"
        jv_out = root / "joyai_out"
        jv_src.mkdir()
        (jv_src / "config.json").write_text(json.dumps({
            "text_config": {
                "hidden_size": H, "num_hidden_layers": 1, "vocab_size": V, "intermediate_size": I,
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "sliding_window": None,
            }
        }))
        jt = {
            f"{pfx}embed_tokens.weight": ("BF16", [V, H], bf16_buf(V * H, 0.5)),
            "lm_head.weight": ("BF16", [V, H], bf16_buf(V * H, 0.25)),
            f"{pfx}norm.weight": ("BF16", [H], bf16_buf(H, 1.0)),
            f"{pfx}layers.0.input_layernorm.weight": ("BF16", [H], bf16_buf(H, 1.0)),
            f"{pfx}layers.0.post_attention_layernorm.weight": ("BF16", [H], bf16_buf(H, 1.0)),
            f"{pfx}layers.0.self_attn.q_norm.weight": ("BF16", [16], bf16_buf(16, 1.0)),
            f"{pfx}layers.0.self_attn.k_norm.weight": ("BF16", [16], bf16_buf(16, 1.0)),
            f"{pfx}layers.0.self_attn.q_proj.weight": ("BF16", [64, H], bf16_buf(64 * H, 0.25)),
            f"{pfx}layers.0.self_attn.k_proj.weight": ("BF16", [32, H], bf16_buf(32 * H, 0.25)),
            f"{pfx}layers.0.self_attn.v_proj.weight": ("BF16", [32, H], bf16_buf(32 * H, 0.25)),
            f"{pfx}layers.0.self_attn.o_proj.weight": ("BF16", [H, 64], bf16_buf(H * 64, 0.25)),
            f"{pfx}layers.0.mlp.gate_proj.weight": ("BF16", [I, H], bf16_buf(I * H, 0.25)),
            f"{pfx}layers.0.mlp.up_proj.weight": ("BF16", [I, H], bf16_buf(I * H, 0.25)),
            f"{pfx}layers.0.mlp.down_proj.weight": ("BF16", [H, I], bf16_buf(H * I, 0.25)),
        }
        write_safetensors(jv_src / "model.safetensors", jt)
        subprocess.run([str(pack_bin), "pack-gemma4", "--source", str(jv_src), "--out", str(jv_out), "--tp", "1", "--name", "joyai_vl"], check=True, capture_output=True)
        jhdr = read_pack_header(jv_out / "joyai_vl.tp1.rank00.pack")
        jtmap = jhdr["tensors"]
        assert jhdr["config"]["sliding_window"] == 0 and "layers.0.attn_q_norm" in jtmap and "layers.0.pre_ff_norm" in jtmap and "head" in jtmap
        assert jtmap["layers.0.attn_qkv"]["shape"] == [128, H]

        for tag, tied, gdn_vh in [("qwen35_2b", True, 2), ("mimo26_9b", False, 4)]:
            q_src = root / f"{tag}_src"
            q_out = root / f"{tag}_out"
            q_src.mkdir()
            (q_src / "config.json").write_text(json.dumps({
                "text_config": {
                    "hidden_size": 128, "num_hidden_layers": 2, "vocab_size": 128, "intermediate_size": 256,
                    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
                    "full_attention_interval": 2, "linear_num_key_heads": 2, "linear_num_value_heads": gdn_vh,
                    "linear_key_head_dim": 16, "linear_value_head_dim": 16,
                }
            }))
            qt = {
                f"{pfx}embed_tokens.weight": ("BF16", [128, 128], bf16_buf(128 * 128, 0.5)),
                f"{pfx}norm.weight": ("BF16", [128], bf16_buf(128, 1.0)),
            }
            if not tied:
                qt["lm_head.weight"] = ("BF16", [128, 128], bf16_buf(128 * 128, 0.25))
            qk = 2 * 16
            vdim = gdn_vh * 16
            qt[f"{pfx}layers.0.input_layernorm.weight"] = ("BF16", [128], bf16_buf(128, 1.0))
            qt[f"{pfx}layers.0.post_attention_layernorm.weight"] = ("BF16", [128], bf16_buf(128, 1.0))
            qt[f"{pfx}layers.0.linear_attn.in_proj_qkv.weight"] = ("BF16", [2 * qk + vdim, 128], bf16_buf((2 * qk + vdim) * 128, 0.25))
            qt[f"{pfx}layers.0.linear_attn.in_proj_z.weight"] = ("BF16", [vdim, 128], bf16_buf(vdim * 128, 0.25))
            qt[f"{pfx}layers.0.linear_attn.in_proj_a.weight"] = ("BF16", [gdn_vh, 128], bf16_buf(gdn_vh * 128, 0.25))
            qt[f"{pfx}layers.0.linear_attn.in_proj_b.weight"] = ("BF16", [gdn_vh, 128], bf16_buf(gdn_vh * 128, 0.25))
            qt[f"{pfx}layers.0.linear_attn.conv1d.weight"] = ("BF16", [2 * qk + vdim, 1, 4], bf16_buf((2 * qk + vdim) * 4, 0.25))
            qt[f"{pfx}layers.0.linear_attn.A_log"] = ("F32", [gdn_vh], f32_buf(gdn_vh, 0.1))
            qt[f"{pfx}layers.0.linear_attn.dt_bias"] = ("F32", [gdn_vh], f32_buf(gdn_vh, 0.1))
            qt[f"{pfx}layers.0.linear_attn.norm.weight"] = ("F32", [16], f32_buf(16, 1.0))
            qt[f"{pfx}layers.0.linear_attn.out_proj.weight"] = ("BF16", [128, vdim], bf16_buf(128 * vdim, 0.25))
            qt[f"{pfx}layers.0.mlp.gate_proj.weight"] = ("BF16", [256, 128], bf16_buf(256 * 128, 0.25))
            qt[f"{pfx}layers.0.mlp.up_proj.weight"] = ("BF16", [256, 128], bf16_buf(256 * 128, 0.25))
            qt[f"{pfx}layers.0.mlp.down_proj.weight"] = ("BF16", [128, 256], bf16_buf(128 * 256, 0.25))
            qt[f"{pfx}layers.1.input_layernorm.weight"] = ("BF16", [128], bf16_buf(128, 1.0))
            qt[f"{pfx}layers.1.post_attention_layernorm.weight"] = ("BF16", [128], bf16_buf(128, 1.0))
            qt[f"{pfx}layers.1.self_attn.q_proj.weight"] = ("BF16", [2 * 4 * 32, 128], bf16_buf(256 * 128, 0.25))
            qt[f"{pfx}layers.1.self_attn.k_proj.weight"] = ("BF16", [2 * 32, 128], bf16_buf(64 * 128, 0.25))
            qt[f"{pfx}layers.1.self_attn.v_proj.weight"] = ("BF16", [2 * 32, 128], bf16_buf(64 * 128, 0.25))
            qt[f"{pfx}layers.1.self_attn.o_proj.weight"] = ("BF16", [128, 4 * 32], bf16_buf(128 * 128, 0.25))
            qt[f"{pfx}layers.1.self_attn.q_norm.weight"] = ("BF16", [32], bf16_buf(32, 1.0))
            qt[f"{pfx}layers.1.self_attn.k_norm.weight"] = ("BF16", [32], bf16_buf(32, 1.0))
            qt[f"{pfx}layers.1.mlp.gate_proj.weight"] = ("BF16", [256, 128], bf16_buf(256 * 128, 0.25))
            qt[f"{pfx}layers.1.mlp.up_proj.weight"] = ("BF16", [256, 128], bf16_buf(256 * 128, 0.25))
            qt[f"{pfx}layers.1.mlp.down_proj.weight"] = ("BF16", [128, 256], bf16_buf(128 * 256, 0.25))
            write_safetensors(q_src / "model.safetensors", qt)
            subprocess.run([str(pack_bin), "pack-qwen38", "--source", str(q_src), "--out", str(q_out), "--tp", "1", "--name", tag], check=True, capture_output=True)
            qhdr = read_pack_header(q_out / f"{tag}.tp1.rank00.pack")
            assert qhdr["config"]["tp_degree"] == 1 and qhdr["config"]["ffn_rows"] == 256
    print("PASS pack_gemma4_and_qwen38_tp1: Gemma4 dense, Llama (DeepSeek-Prover), Qwen3-VL (JoyAI-VL), Qwen3.5-2B, MiMo-9B packed cleanly at TP=1")


def main():
    test_sm120_elf_compat_parity()
    test_skl2_bundles_sm120()
    test_rtx5090_tp1_adapters_dlopen()
    test_pack_gemma4_and_qwen38_tp1()
    print("ALL RTX 5090 SM120 SKL2 CHECKS PASSED")


if __name__ == "__main__":
    main()
